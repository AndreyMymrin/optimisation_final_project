"""Run python figures.py findings charts from repository root."""

import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

src, out = map(Path, sys.argv[1:3])
for ext in ["png", "svg", "pdf"]:
    (out / ext).mkdir(parents=True, exist_ok=True)
metrics, policies, counts, scaling, pairs = [
    pd.read_csv(src / (key + ".csv"))
    for key in ["metrics", "policies", "confusion", "scaling", "pairs"]
]
raw = metrics[metrics.policy == "raw"]
models = ["q3", "q7", "mini", "medium"]
names = [
    "Qwen2.5 3B (Small)",
    "Qwen2.5 7B (Large)",
    "Phi-3 Mini 3.8B (Small)",
    "Phi-3 Medium 14B (Large)",
]
colors = ["tab:blue", "tab:blue", "tab:orange", "tab:orange"]
datasets = {"sst2": "SST-2", "ag": "AG News", "xnli": "XNLI"}
markers = {"sst2": "o", "ag": "s", "xnli": "^"}
families = ["zero", "space", "bidi", "lookalike"]
labels = ["Zero width", "NBSP", "Isolates", "Confusables"]
lang = ["ar", "en", "fr", "hi", "ru", "vi"]
languages = ["Arabic", "English", "French", "Hindi", "Russian", "Vietnamese"]
plt.style.use("default")
plt.rcParams.update(
    {"font.size": 13, "lines.linewidth": 2, "lines.markersize": 8, "pdf.fonttype": 42}
)
atlas = PdfPages(out / "Atlas.pdf")
index = []


def style(i):
    return dict(
        color=colors[i],
        linestyle="--" if i % 2 == 0 else "-",
        markerfacecolor="white" if i % 2 == 0 else colors[i],
        markeredgewidth=1.6,
    )


def start(title, ylabel, ds=("sst2", "ag"), lines=False, paired=False, bars=False):
    fig, ax = plt.subplots(figsize=(12, 6.6))
    plt.title(title, pad=12)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    if paired:
        handles = [
            Line2D([], [], color=colors[i], lw=3, label=names[i] + " / " + names[i + 1])
            for i in [0, 2]
        ]
    elif bars:
        handles = [
            matplotlib.patches.Patch(
                facecolor=colors[i], alpha=0.5 if i % 2 == 0 else 1, label=names[i]
            )
            for i in range(4)
        ]
    else:
        handles = [
            Line2D(
                [],
                [],
                marker=markers[ds[0]] if len(ds) == 1 else "o",
                label=names[i],
                **{**style(i), "linestyle": style(i)["linestyle"] if lines else "None"},
            )
            for i in range(4)
        ]
    if len(ds) > 1:
        handles.extend(
            Line2D([], [], color="black", ls="", marker=markers[d], label=datasets[d])
            for d in ds
        )
    fig.legend(
        handles=handles,
        ncol=2 if paired else 3 if len(ds) == 2 else 4,
        loc="lower center",
        fontsize=12,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.subplots_adjust(
        left=0.1, right=0.97, top=0.9, bottom=0.265 if len(handles) > 4 else 0.205
    )
    return ax


def save(slug):
    tag = f"{len(index) + 1:02}_{slug}"
    index.append((tag, plt.gca().get_title()))
    atlas.savefig()
    for ext in ["png", "pdf", "svg"]:
        plt.savefig(out / ext / (tag + "." + ext), dpi=180)
    plt.close()


# Horizontal offsets keep equal measurements visible, even at zero.
def dots(
    slug,
    title,
    ylabel,
    data,
    category,
    order,
    ticks,
    value,
    ds=("sst2", "ag"),
    factor=100,
    interval=False,
):
    start(title, ylabel, ds)
    x = np.arange(len(order))
    for j, d in enumerate(ds):
        for i, key in enumerate(models):
            rows = (
                data[(data.dataset == d) & (data.model == key)]
                .set_index(category)
                .loc[order]
            )
            y = rows[value].to_numpy() * factor
            pos = x + (j - (len(ds) - 1) / 2) * 0.34 + (i - 1.5) * 0.074
            if interval:
                plt.errorbar(
                    pos,
                    y,
                    yerr=[
                        y - rows.low.to_numpy() * 100,
                        rows.high.to_numpy() * 100 - y,
                    ],
                    fmt="none",
                    ecolor=colors[i],
                    capsize=3,
                    elinewidth=1.4,
                )
            plt.plot(pos, y, marker=markers[d], **{**style(i), "linestyle": "None"})
    plt.xticks(x, ticks)
    plt.xlim(-0.5, len(order) - 0.5)
    if interval:
        plt.axhline(0, color="gray", lw=1)
    plt.margins(y=0.12)
    save(slug)


clean = raw[raw.k == 0].groupby(["dataset", "model"]).accuracy.mean()
start("Clean accuracy by dataset", "Accuracy (%)", tuple(datasets))
for j, d in enumerate(datasets):
    for i, key in enumerate(models):
        plt.plot(
            j + (i - 1.5) * 0.14,
            clean[d, key] * 100,
            marker=markers[d],
            **{**style(i), "linestyle": "None"},
        )
plt.xticks(range(3), datasets.values())
plt.xlim(-0.5, 2.5)
plt.ylim(30, 100)
save("baseline")

ag = counts[counts.dataset == "ag"].groupby(["model", "pred"])["count"].sum()
start("AG News: predicted class distribution", "Predictions (%)", ["ag"], bars=True)
for i, key in enumerate(models):
    values = ag[key].reindex(range(4), fill_value=0) / 10
    plt.bar(
        np.arange(4) + (i - 1.5) * 0.19,
        values,
        width=0.18,
        color=colors[i],
        alpha=0.5 if i % 2 == 0 else 1,
    )
plt.axhline(25, ls=":", color="black", label="True class share (25%)")
plt.legend()
plt.xticks(range(4), ["World", "Sports", "Business", "Science & technology"])
save("class_bias")

for k in (1, 3):
    for metric, title, unit in [
        ("drop", "Accuracy drop with 95% bootstrap intervals", "Accuracy drop (pp)"),
        ("flip", "Prediction changes", "Flip rate (%)"),
        ("failure", "Errors among originally correct predictions", "Failure rate (%)"),
    ]:
        dots(
            metric + str(k),
            f"{title}, k = {k}",
            unit,
            raw[raw.k == k],
            "family",
            families,
            labels,
            metric,
            interval=metric == "drop",
        )


def intensity(slug, title, value, ylabel):
    start(title, ylabel, lines=True)
    for d in ["sst2", "ag"]:
        for i, key in enumerate(models):
            rows = policies[
                (policies.dataset == d)
                & (policies.model == key)
                & (policies.policy == "raw")
            ].sort_values("k")
            plt.plot(rows.k, 100 * rows[value], marker=markers[d], **style(i))
    plt.xticks([0, 1, 3])
    plt.xlabel("Number of edits")
    if value == "invalid":
        plt.text(0.12, 0.25, "Qwen 3B and both Phi models overlap at 0%")
    save(slug)


intensity(
    "dose_flips", "Prediction stability vs. number of edits", "flips", "Flip rate (%)"
)
intensity(
    "dose_drop", "Accuracy drop vs. number of edits", "drop", "Accuracy drop (pp)"
)

start(
    "Model size comparison with 95% paired bootstrap intervals",
    "Accuracy drop: Small − Large (pp)",
    paired=True,
)
for i, key in enumerate(["q3", "mini"]):
    for j, d in enumerate(["sst2", "ag"]):
        r = scaling[(scaling.small == key) & (scaling.dataset == d)].iloc[0]
        plt.errorbar(
            i + (j - 0.5) * 0.23,
            100 * r.difference,
            yerr=[[100 * (r.difference - r.low)], [100 * (r.high - r.difference)]],
            fmt=markers[d],
            color=colors[2 * i],
            capsize=6,
        )
plt.axhline(0, color="black", lw=1)
plt.xticks([0, 1], ["Qwen2.5", "Phi-3"])
plt.xlim(-0.5, 1.5)
save("scaling")


def defense(slug, k, value, ylabel):
    dots(
        slug,
        f"Preprocessing comparison, k = {k}",
        ylabel,
        policies[policies.k == k],
        "policy",
        ["raw", "nfkc", "selective"],
        ["No defense", "NFKC", "Selective"],
        value,
    )


for k in [1, 3]:
    defense("defense" + str(k), k, "flips", "Flip rate (%)")
for policy in ["nfkc", "selective"]:
    dots(
        "residual_" + policy,
        "Prediction changes after "
        + ("NFKC" if policy == "nfkc" else "selective preprocessing")
        + ", k = 1",
        "Flip rate (%)",
        metrics[(metrics.policy == policy) & (metrics.k == 1)],
        "family",
        families,
        labels,
        "flip",
    )
single = raw[raw.k == 1].copy()
dots(
    "tokens",
    "Token count change by perturbation, k = 1",
    "Mean extra tokens",
    single,
    "family",
    families,
    labels,
    "extra_tokens",
    factor=1,
)
single["growth"] = single.growth_n / single.n
dots(
    "growth",
    "Prompts with increased token count, k = 1",
    "Prompts (%)",
    single,
    "family",
    families,
    labels,
    "growth",
)

for f, title in [
    ("clean", "Clean accuracy"),
    ("space", "Flip rate after one nonbreaking space"),
    ("zero", "Flip rate after one zero-width space"),
]:
    rows = raw[(raw.family == f) & (raw.k <= 1)]
    dots(
        "xnli_" + f,
        "XNLI: " + title,
        "Accuracy (%)" if f == "clean" else "Flip rate (%)",
        rows,
        "lang",
        lang,
        languages,
        "accuracy" if f == "clean" else "flip",
        ["xnli"],
    )
dots(
    "clean_cost",
    "XNLI: prediction changes after NFKC on clean inputs",
    "Flip rate (%)",
    metrics[(metrics.k == 0) & (metrics.policy == "nfkc")],
    "lang",
    lang,
    languages,
    "flip",
    ["xnli"],
)

start(
    "Both sizes change their prediction on the same item, k = 1",
    "Joint flip rate (%)",
    paired=True,
)
for j, d in enumerate(["sst2", "ag"]):
    for i, group in enumerate([models[:2], models[2:]]):
        rows = pairs[
            (pairs.dataset == d)
            & (pairs.k == 1)
            & (pairs.policy == "raw")
            & pairs.x.isin(group)
            & pairs.y.isin(group)
        ]
        plt.plot(
            np.arange(4) + (j - 0.5) * 0.28 + (i - 0.5) * 0.11,
            100 * rows.set_index("family").loc[families, "both_flip"],
            marker=markers[d],
            ls="",
            color=colors[2 * i],
        )
plt.xticks(range(4), labels)
save("joint")
defense("accuracy_defense", 1, "accuracy", "Accuracy (%)")
intensity(
    "invalid",
    "Invalid first tokens vs. number of edits",
    "invalid",
    "Invalid first tokens (%)",
)
# Plot the measured endpoints separately for each perturbation family.
for family, name in zip(
    families,
    ["Zero-width space", "Nonbreaking space", "Directional isolates", "Confusables"],
):
    start(name + ": flip rate vs. number of edits", "Flip rate (%)", lines=True)
    for d in ["sst2", "ag"]:
        for i, key in enumerate(models):
            rows = raw[
                (raw.dataset == d) & (raw.model == key) & (raw.family == family)
            ].sort_values("k")
            assert rows.k.tolist() == [1, 3]
            plt.plot([1, 3], 100 * rows.flip, marker=markers[d], **style(i))
    plt.xticks([1, 3])
    plt.xlabel("Number of edits")
    plt.ylim(-0.5, 12)
    save("intensity_" + family)
atlas.close()
(out / "Index.md").write_text(
    "# Matplotlib figures\n\nBlue = Qwen2.5, orange = Phi-3. Open markers = Small, filled = Large. Circles = SST-2, squares = AG News, triangles = XNLI. Figures 11 and 22 compare both sizes together. NBSP means nonbreaking space.\n\n"
    + "\n".join(f"- [{tag}](pdf/{tag}.pdf) — {title}" for tag, title in index),
    encoding="utf8",
)
