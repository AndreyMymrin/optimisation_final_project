"""Build paired data with inspectable Unicode edits. No GPU needed."""

import json
import random
import re
import unicodedata as ud
from collections import Counter
from pathlib import Path

MODELS = {
    "smoke": "EleutherAI/pythia-160m",
    "q3": "Qwen/Qwen2.5-3B-Instruct",
    "q7": "Qwen/Qwen2.5-7B-Instruct",
    "mini": "microsoft/Phi-3-mini-4k-instruct",
    "medium": "microsoft/Phi-3-medium-4k-instruct",
}
TASKS = {
    "sentiment": ["negative", "positive"],
    "news": ["world", "sports", "business", "science and technology"],
}
NLI = "inference (first line premise, second line hypothesis)"
TASKS[NLI] = ["entailment", "neutral", "contradiction"]
# Matched negative and positive mini-reviews, plus natural typographic controls.
PAIRS = {
    "en": (
        "The acting was terrible and the film was dull.",
        "Great film! I loved watching it with my family 👩‍👩‍👧.",
    ),
    "fr": (
        "Ce film est ennuyeux et mal joué.",
        "Quel chef-d’œuvre\u202f! J’ai adoré ce film.",
    ),
    "fa": (
        "این فیلم خسته‌کننده و ضعیف بود.",
        "این فیلم فوق‌العاده بود و آن را دوست داشتم.",
    ),
    "hi": ("यह फ़िल्म बहुत बुरी और उबाऊ थी।", "यह फ़िल्म शानदार थी और मुझे बहुत पसंद आई।"),
    "ar": ("كان الفيلم مملاً وسيئاً للغاية.", "أحببت هذا الفيلم الرائع كثيراً."),
    "ru": ("Фильм скучный, актёры играют ужасно.", "Прекрасный фильм, я в восторге!"),
    "vi": ("Phim này thật tệ và nhàm chán.", "Tôi rất thích bộ phim tuyệt vời này."),
}
CONF = str.maketrans("aceopxy", "асеорху")
FAMILIES = ["zero", "space", "bidi", "lookalike"]
DEF = ["raw", "nfkc", "selective"]


def defend(s, policy):
    if policy == "raw":
        return s
    if policy == "nfkc":
        return ud.normalize("NFKC", s)
    assert policy == "selective"
    s = re.sub(r"(?<=[A-Za-z])\u200b(?=[A-Za-z])", "", s)
    s = re.sub("\u2066([A-Za-z]+)\u2069", r"\1", s)
    return s.replace("\u00a0", " ")


def change(s, family, count, rng):
    pattern = {
        "zero": "(?<=\\w)(?=\\w)",
        "space": " ",
        "bidi": r"\b[A-Za-z]+\b",
        "lookalike": "[aceopxy]",
    }[family]
    matches = list(re.finditer(pattern, s))
    rng.shuffle(matches)
    edits = []
    for m in sorted(matches[:count], key=lambda v: -v.start()):
        x = m.group()
        y = {
            "zero": "\u200b",
            "space": "\u00a0",
            "bidi": "\u2066" + x + "\u2069",
            "lookalike": x.translate(CONF),
        }[family]
        edits.append([m.start(), x, y, [f"U+{ord(c):04X}" for c in y]])
        s = s[: m.start()] + y + s[m.end() :]
    return s, edits


def fetch(repo, split, config, n):
    import hashlib
    import subprocess

    import pyarrow.parquet as pq

    folder = Path("pages")
    folder.mkdir(exist_ok=True)
    file = folder / (repo.split("/")[-1] + "-" + config + "-" + split + ".parquet")
    if not file.exists():
        url = f"https://huggingface.co/datasets/{repo}/resolve/refs%2Fconvert%2Fparquet/{config}/{split}/0000.parquet"
        temp = file.with_suffix(".tmp")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "5",
                "--max-time",
                "120",
                "-o",
                str(temp),
                url,
            ],
            check=True,
        )
        pq.read_metadata(temp)
        temp.replace(file)
    table = pq.read_table(file)
    assert len(table) >= n
    return table.slice(0, n).to_pylist(), hashlib.sha256(file.read_bytes()).hexdigest()


def sources(full, seed, limit):
    for lang, pair in PAIRS.items():
        for label, s in enumerate(pair):
            yield "controls", lang, label, label, s, "manual-v1"
    if full:
        ds, version = fetch(
            "facebook/xnli", "validation", "all_languages", min(limit or 2490, 2490)
        )
        for i in random.Random(seed).sample(range(len(ds)), min(100, len(ds))):
            row = ds[i]
            h = row["hypothesis"]
            hyp = dict(zip(h["language"], h["translation"]))
            for lang in ("en", "fr", "ru", "ar", "hi", "vi"):
                yield (
                    "xnli",
                    lang,
                    i,
                    row["label"],
                    row["premise"][lang] + "\n" + hyp[lang],
                    version,
                )
        for name, repo, split, field in [
            ("sst2", "stanfordnlp/sst2", "validation", "sentence"),
            ("ag", "fancyzhx/ag_news", "test", "text"),
        ]:
            size = 872 if name == "sst2" else 7600
            ds, version = fetch(repo, split, "default", min(limit or size, size))
            ids = list(range(len(ds)))
            random.Random(seed).shuffle(ids)
            counts = Counter()
            for i in ids:
                row = ds[i]
                label = row["label"]
                if name == "ag" and counts[label] >= 250:
                    continue
                counts[label] += 1
                yield name, "en", i, label, row[field], version
                if sum(counts.values()) >= (limit or len(ds)):
                    break


def build(path, full=False, seed=42, limit=0):
    temp = Path(str(path) + ".tmp")
    with temp.open("w", encoding="ascii") as f:
        for ds, lang, i, gold, s, version in sources(full, seed, limit):
            uid = f"{ds}-{lang}-{i}"
            base = {
                "uid": uid,
                "dataset": ds,
                "lang": lang,
                "gold": gold,
                "version": version,
                "task": NLI if ds == "xnli" else "news" if ds == "ag" else "sentiment",
                "seed": seed,
            }
            for family in ["clean"] + FAMILIES:
                for k in [0] if family == "clean" else [1, 3]:
                    t, edits = (
                        (s, [])
                        if not k
                        else change(
                            s, family, k, random.Random(f"{seed}/{uid}/{family}")
                        )
                    )
                    if len(edits) != k:
                        continue
                    for policy in DEF:
                        value = defend(t, policy)
                        print(
                            json.dumps(
                                dict(
                                    **base,
                                    family=family,
                                    k=k,
                                    policy=policy,
                                    text=value,
                                    edits=edits,
                                    changed=value != t,
                                    restored=value == s,
                                )
                            ),
                            file=f,
                        )
    temp.replace(path)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--full", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    build(**vars(p.parse_args()))
