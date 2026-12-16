import json
import random

import pandas as pd

from analyze import analyze
from benchmark import FAMILIES, build, change, defend


def test_reproduction(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    build(a)
    build(b)
    assert a.read_bytes() == b.read_bytes()
    originals = {}
    for line in a.read_text().splitlines():
        r = json.loads(line)
        if r["policy"] != "raw":
            continue
        if not r["k"]:
            originals[r["uid"]] = r["text"]
        text = originals[r["uid"]]
        assert len(r["edits"]) == r["k"]
        for pos, src, dst, codes in r["edits"]:
            assert text[pos : pos + len(src)] == src
            text = text[:pos] + dst + text[pos + len(src) :]
        assert text == r["text"]


def test_defense():
    s = "a cool comedy with great actors"
    for family in FAMILIES:
        t, edits = change(s, family, 3, random.Random(42))
        assert len(edits) == 3
        assert (defend(t, "selective") == s) == (family != "lookalike")
    assert defend("x\u00a0y", "nfkc") == "x y"
    legitimate = "می‌روم 👩‍👩‍👧 Café हिन्दी"
    assert defend(legitimate, "selective") == legitimate


def test_pairs(tmp_path):
    for model in ["a", "b"]:
        rows = []
        for uid in range(4):
            for family, policy in [("clean", "raw"), ("zero", "raw"), ("zero", "nfkc")]:
                wrong = (
                    model == "a" and uid < 2 and family == "zero" and policy == "raw"
                )
                rows.append(
                    {
                        "uid": uid,
                        "model": model,
                        "dataset": "toy",
                        "lang": "en",
                        "family": family,
                        "policy": policy,
                        "k": int(family != "clean"),
                        "gold": 0,
                        "pred": int(wrong),
                        "changed": False,
                        "restored": False,
                        "invalid": False,
                        "different": True,
                        "delta": 1,
                    }
                )
        (tmp_path / f"{model}.json").write_text(
            json.dumps({"sha256": "test", "one": False, "code": "v"})
        )
        pd.DataFrame(rows).to_json(
            tmp_path / f"{model}.jsonl", orient="records", lines=True
        )
    analyze(tmp_path)
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    assert metrics.recovery.max() == 1
    assert metrics.failure.max() == 0.5
    assert pd.read_csv(tmp_path / "pairs.csv").drop_x_minus_y.max() == 0.5
