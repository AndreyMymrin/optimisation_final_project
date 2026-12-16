"""Paired estimates. Each group uses only examples eligible in that cell."""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

GROUP = ["dataset", "lang", "family", "k", "policy"]


def interval(x):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(42)
    return np.quantile(rng.choice(x, (1000, len(x))).mean(axis=1), [0.025, 0.975])


def prepare(d):
    d = d.copy()
    d["ok"] = d.pred == d.gold
    raw = d[d.policy == "raw"]
    clean = raw[raw.family == "clean"].set_index(["model", "uid"])
    d = d.join(
        clean[["pred", "ok"]].add_prefix("base_"),
        on=["model", "uid"],
        validate="many_to_one",
    )
    key = ["model", "uid", "family", "k"]
    d = d.join(raw.set_index(key).ok.rename("raw_ok"), on=key, validate="many_to_one")
    assert not d[["raw_ok", "base_ok"]].isna().any().any()
    d["flip"] = d.pred != d.base_pred
    d["loss"] = d.base_ok.astype(int) - d.ok.astype(int)
    return d


def summarize(g):
    lo, hi = interval(g.loss)
    lost = int((g.loss == 1).sum())
    gained = int((g.loss == -1).sum())
    return {
        "n": len(g),
        "baseline": g.base_ok.mean(),
        "accuracy": g.ok.mean(),
        "drop": g.loss.mean(),
        "low": lo,
        "high": hi,
        "mcnemar": binomtest(lost, lost + gained).pvalue if lost + gained else 1.0,
        "flip": g.flip.mean(),
        "failure": 1 - g[g.base_ok].ok.mean(),
        "recovery": g[g.base_ok & ~g.raw_ok].ok.mean(),
        "invalid": g.invalid.mean(),
        "modified": g.changed.mean(),
        "restored": g.restored.mean(),
        "token_change": g.different.mean(),
        "extra_tokens": g.delta.mean(),
        "flip_token_growth": g[g.delta > 0].flip.mean(),
        "flip_no_growth": g[g.delta <= 0].flip.mean(),
        "growth_n": int((g.delta > 0).sum()),
    }


def analyze(folder):
    folder = Path(folder)
    files = sorted(folder.glob("*.jsonl"))
    assert files, "No completed model runs"
    configs = [json.loads(p.with_suffix(".json").read_text()) for p in files]
    assert len({(c["sha256"], c["one"], c["code"]) for c in configs}) == 1
    d = prepare(
        pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
    )
    summary, pairs = [], []
    for key, g in d.groupby(GROUP):
        condition = dict(zip(GROUP, key))
        models = {}
        for m, a in g.groupby("model"):
            models[m] = a.set_index("uid").sort_index()
            summary.append(dict(**condition, model=m, **summarize(a)))
        for x, y in combinations(models, 2):
            a, b = models[x], models[y]
            assert a.index.equals(b.index)
            diff = a.loss - b.loss
            low, high = interval(diff)
            pairs.append(
                dict(
                    **condition,
                    x=x,
                    y=y,
                    n=len(a),
                    drop_x_minus_y=diff.mean(),
                    low=low,
                    high=high,
                    both_flip=(a.flip & b.flip).mean(),
                    disagreement=(a.pred != b.pred).mean(),
                )
            )
    pd.DataFrame(summary).to_csv(
        folder / "metrics.csv", index=False, float_format="%.6f"
    )
    if pairs:
        pd.DataFrame(pairs).to_csv(
            folder / "pairs.csv", index=False, float_format="%.6f"
        )
    print(len(summary), "conditions,", len(pairs), "paired comparisons")


if __name__ == "__main__":
    analyze(sys.argv[1])
