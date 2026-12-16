import argparse
import functools
import hashlib
import json
import operator
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark import MODELS, TASKS


def prompt(tok, task, text):
    opts = "\n".join(f"{chr(65 + i)}. {x}" for i, x in enumerate(TASKS[task]))
    msg = f"Classify the {task} of this text. Reply with one letter only.\n{opts}\nText: {text}\nAnswer:"
    if tok.chat_template:
        return tok.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
    return tok.encode(msg)


@torch.inference_mode()
def score(model, items, choices, pad, device):
    width = max(len(ids) for _, ids in items)
    tokens = torch.tensor(
        [ids + [pad] * (width - len(ids)) for _, ids in items], device=device
    )
    ends = torch.tensor([len(ids) - 1 for _, ids in items], device=device)
    mask = torch.arange(width, device=device)[None, :] <= ends[:, None]
    hidden = model.base_model(
        input_ids=tokens, attention_mask=mask.long(), use_cache=False
    ).last_hidden_state
    logits = model.get_output_embeddings()(
        hidden[torch.arange(len(items), device=device), ends]
    ).float()
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    return logits[:, choices].cpu().tolist(), logits.argmax(-1).cpu().tolist()


def main(data, out, model, batch, one):
    start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        (
            torch.bfloat16
            if torch.cuda.is_bf16_supported(including_emulation=False)
            else torch.float16
        )
        if device == "cuda"
        else torch.float32
    )
    name = MODELS[model]
    tok = AutoTokenizer.from_pretrained(name)
    net = (
        AutoModelForCausalLM.from_pretrained(
            name, dtype=dtype, attn_implementation="sdpa"
        )
        .eval()
        .to(device)
    )
    choices = []
    for c in "ABCD":
        variants = [tok.encode(v, add_special_tokens=False) for v in (c, " " + c)]
        ids = sorted(
            {v[0] for v in variants if len(v) == 1 and tok.decode(v).strip() == c}
        )
        assert ids, c
        choices.append(ids)
    flat = functools.reduce(operator.iadd, choices, [])
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    raw = Path(data).read_bytes()
    meta = {
        "name": name,
        "revision": net.config._commit_hash,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "one": one,
        "dtype": str(dtype),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "choices": choices,
        "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    info = out / f"{model}.json"
    if info.exists() and json.loads(info.read_text()) != meta:
        sys.exit("Configuration changed. Choose a new output directory.")
    info.write_text(json.dumps(meta, indent=2))
    cache = out / f"{model}.cache"
    done = {}
    if cache.exists():
        with cache.open("rb+") as f:
            while line := f.readline():
                if not line.endswith(b"\n"):
                    f.truncate(f.tell() - len(line))
                    break
                key, value = json.loads(line)
                done[key] = value
    rows, unique = [], {}
    for line in raw.splitlines():
        r = json.loads(line)
        if one and r["k"] > 1:
            continue
        key = (r["task"], r.pop("text"))
        if key not in unique:
            unique[key] = len(unique)
        rows.append((r, unique[key]))
    ids = [prompt(tok, *key) for key in unique]
    assert max(map(len, ids)) <= net.config.max_position_embeddings
    todo = sorted(
        [(i, x) for i, x in enumerate(ids) if i not in done], key=lambda z: len(z[1])
    )
    print(name, len(todo), "unique prompts remaining", flush=True)
    pos = 0
    with cache.open("a", encoding="ascii") as f:
        while pos < len(todo):
            items = todo[pos : pos + batch]
            try:
                scores, tops = score(
                    net, items, flat, tok.pad_token_id or tok.eos_token_id, device
                )
            except torch.cuda.OutOfMemoryError:
                if batch <= 1:
                    raise
                batch //= 2
                torch.cuda.empty_cache()
                continue
            for (i, _), values, top in zip(items, scores, tops):
                vals = dict(zip(flat, values))
                done[i] = [[max(vals[t] for t in group) for group in choices], top]
                print(json.dumps([i, done[i]]), file=f)
            f.flush()
            pos += len(items)
            if pos % (batch * 20) == 0 or pos == len(todo):
                print(
                    pos,
                    len(todo),
                    round(time.monotonic() - start, 1),
                    "seconds",
                    flush=True,
                )
    clean = {}
    with (out / f"{model}.jsonl.tmp").open("w") as f:
        for r, i in rows:
            if r["family"] == "clean" and r["policy"] == "raw":
                clean[r["uid"]] = ids[i]
            ref = clean[r["uid"]]
            logits, top = done[i]
            n = len(TASKS[r["task"]])
            pred = max(range(n), key=logits.__getitem__)
            r.pop("edits")
            print(
                json.dumps(
                    dict(
                        **r,
                        model=model,
                        pred=pred,
                        invalid=top
                        not in functools.reduce(operator.iadd, choices[:n], []),
                        tokens=len(ids[i]),
                        delta=len(ids[i]) - len(ref),
                        different=ids[i] != ref,
                        scores=logits[:n],
                    )
                ),
                file=f,
            )
    (out / f"{model}.jsonl.tmp").replace(out / f"{model}.jsonl")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("model", choices=MODELS)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--one", action="store_true")
    main(**vars(p.parse_args()))
