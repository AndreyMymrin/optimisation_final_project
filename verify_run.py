"""Validate the full four-model design and summarize matched outcomes."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from analyze import GROUP, interval, prepare


def verify(folder):
    root = Path(folder)
    source = root.parent / "main.jsonl.gz"
    import gzip

    if not source.exists():
        source = root.parent.parent / "main.jsonl"
    raw = (
        gzip.decompress(source.read_bytes())
        if source.suffix == ".gz"
        else source.read_bytes()
    )
    base = pd.read_json(source, lines=True)
    key = ["uid", "family", "k", "policy"]
    assert len(base) == 63549 and not base.duplicated(key).any()
    frames = []
    for model in ["q3", "q7", "mini", "medium"]:
        meta = json.loads((root / f"{model}.json").read_text())
        assert meta["sha256"] == hashlib.sha256(raw).hexdigest() and not meta["one"]
        a = pd.read_json(root / f"{model}.jsonl", lines=True)
        assert a.model.eq(model).all()
        assert a.pred.eq(a.scores.map(lambda v: v.index(max(v)))).all()
        with (root / f"{model}.cache").open() as cache:
            ids = [json.loads(line)[0] for line in cache]
        assert sorted(ids) == list(range(21331))
        cols = key + ["gold", "dataset", "lang", "restored", "changed"]
        pd.testing.assert_frame_equal(a[cols], base[cols])
        frames.append(a)
    d = prepare(pd.concat(frames, ignore_index=True))
    assert not d.loc[d.restored, "flip"].any()
    clean = d[(d.family == "clean") & (d.policy == "raw")]
    clean.groupby(["model", "dataset", "lang", "gold", "pred"]).size().rename(
        "count"
    ).to_csv(root / "confusion.csv")
    print(
        clean.groupby(["model", "dataset"]).agg(
            accuracy=("ok", "mean"), invalid=("invalid", "mean")
        )
    )
    # Keep language strata separate. Rates here weight each eligible variant equally.
    d.groupby(["model", "dataset", "lang", "k", "policy"]).agg(
        n=("uid", "size"),
        accuracy=("ok", "mean"),
        drop=("loss", "mean"),
        flips=("flip", "mean"),
        invalid=("invalid", "mean"),
        token_change=("different", "mean"),
        restored=("restored", "mean"),
        modified=("changed", "mean"),
    ).to_csv(root / "policies.csv", float_format="%.6f")
    tokens = d[(d.policy == "raw") & (d.k > 0)].copy()
    tokens["growth"] = tokens.delta > 0
    tokens.groupby(["model", "dataset", "lang", "family", "k", "growth"]).agg(
        n=("uid", "size"),
        flips=("flip", "mean"),
        drop=("loss", "mean"),
        mean_delta=("delta", "mean"),
    ).to_csv(root / "growth.csv", float_format="%.6f")
    # Each source item receives equal weight across its eligible one-edit variants.
    single = d[(d.k == 1) & (d.policy == "raw") & d.dataset.isin(["sst2", "ag"])]
    results = []
    for ds, g in single.groupby("dataset"):
        wide = g.groupby(["uid", "model"]).loss.mean().unstack()
        for small, large in [("q3", "q7"), ("mini", "medium")]:
            diff = wide[small] - wide[large]
            lo, hi = interval(diff)
            results.append(
                {
                    "dataset": ds,
                    "small": small,
                    "large": large,
                    "n": len(diff),
                    "small_loss": wide[small].mean(),
                    "large_loss": wide[large].mean(),
                    "difference": diff.mean(),
                    "low": lo,
                    "high": hi,
                }
            )
    scale = pd.DataFrame(results)
    print(scale.to_string(index=False))
    scale.to_csv(root / "scaling.csv", index=False)
    assert len(pd.read_csv(root / "metrics.csv")) == 4 * d.groupby(GROUP).ngroups
    assert len(pd.read_csv(root / "pairs.csv")) == 6 * d.groupby(GROUP).ngroups


if __name__ == "__main__":
    import sys

    verify(sys.argv[1])
