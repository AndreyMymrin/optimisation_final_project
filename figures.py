"""Run python figures.py findings charts from repository root."""

import sys
from decimal import Decimal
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


def save(slug, title=None):
    tag = f"{len(index) + 1:02}_{slug}"
    index.append((tag, title or plt.gca().get_title()))
    atlas.savefig()
    for ext in ["png", "pdf", "svg"]:
        plt.savefig(out / ext / (tag + "." + ext), dpi=180)
    plt.close()


(out / "tables").mkdir(exist_ok=True)
headers = [
    "Qwen2.5 3B\nSmall",
    "Qwen2.5 7B\nLarge",
    "Phi-3 Mini 3.8B\nSmall",
    "Phi-3 Medium 14B\nLarge",
]


def table(slug, title, unit, rows, first, heads=headers, interval=False):
    tag = f"{len(index) + 1:02}_{slug}"
    columns = first + heads
    df = pd.DataFrame(rows, columns=[v.replace("\n", " ") for v in columns])
    df.to_csv(out / "tables" / (tag + ".csv"), index=False)
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.axis("off")
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.02, top=0.98)
    ax.text(0.5, 0.925, title, ha="center", size=19)
    ax.text(
        0.5,
        0.855,
        unit
        + ("   •   95% paired bootstrap intervals in brackets" if interval else ""),
        ha="center",
        size=14,
    )
    height = min(0.76, 0.116 * (1 + len(rows)))
    left = [0.105, 0.145] if len(first) == 2 else [0.19]
    widths = left + [(1 - sum(left)) / len(heads)] * len(heads)
    tab = ax.table(
        cellText=rows,
        colLabels=columns,
        cellLoc="center",
        colWidths=widths,
        bbox=[0, 0.425 - height / 2, 1, height],
    )
    tab.auto_set_font_size(False)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor("#c4cbd2")
        cell.set_linewidth(0.65)
        cell.set_fontsize(12 if interval or r == 0 else 15)
        if r == 0:
            cell.set_facecolor("#edf0f3")
            cell.set_text_props(weight="bold")
            if c >= len(first):
                cell.get_text().set_color(
                    ["#155a8a", "#9d4700"][(c - len(first)) * 2 // len(heads)]
                )
        elif len(first) == 2 and rows[r - 1][0] == "AG News":
            cell.set_facecolor("#f4f6f8")
        if r and c < len(first):
            cell.set_fontsize(12.5)
    save(slug, title)


def matrix(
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
    rows = []
    for d in ds:
        for key, label in zip(order, ticks):
            subset = (
                data[(data.dataset == d) & (data[category] == key)]
                .set_index("model")
                .loc[models]
            )
            vals = []
            for _, r in subset.iterrows():
                text = f"{Decimal(str(r[value])) * factor:.2f}"
                if interval:
                    text += f" [{100 * r.low:.2f}, {100 * r.high:.2f}]"
                vals.append(text)
            rows.append(([datasets[d]] if len(ds) > 1 else []) + [label] + vals)
    first = (["Dataset"] if len(ds) > 1 else []) + [
        {"family": "Perturbation", "policy": "Defense", "lang": "Language"}[category]
    ]
    table(slug, title, ylabel, rows, first, interval=interval)


clean = raw[raw.k == 0].groupby(["dataset", "model"]).accuracy.mean()
table(
    "baseline",
    "Clean accuracy by dataset",
    "Accuracy (%)",
    [
        [datasets[d]] + [f"{100 * clean[d, key]:.2f}" for key in models]
        for d in datasets
    ],
    ["Dataset"],
)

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
        ("drop", "Accuracy drop by perturbation", "Accuracy drop (pp)"),
        ("flip", "Prediction changes", "Flip rate (%)"),
        ("failure", "Errors among originally correct predictions", "Failure rate (%)"),
    ]:
        matrix(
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


def intensity(slug, title, value, ylabel, family=None):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12, 6.6))
    fig.suptitle(title, fontsize=18, y=0.955)
    fig.subplots_adjust(left=0.09, right=0.975, top=0.82, bottom=0.24, wspace=0.10)
    for ax, d in zip(axes, ["sst2", "ag"]):
        for i, key in enumerate(models):
            data = (
                policies[policies.policy == "raw"]
                if family is None
                else raw[raw.family == family]
            )
            rows = data[(data.dataset == d) & (data.model == key)].sort_values("k")
            ticks = [0, 1, 3] if family is None else [1, 3]
            assert rows.k.tolist() == ticks
            ax.plot(
                rows.k,
                100 * rows[value],
                marker=markers[d],
                alpha=0.85,
                label=names[i],
                **style(i),
            )
        ax.set_title(datasets[d])
        ax.set_xticks(ticks)
        ax.set_xlabel("Number of edits")
        ax.grid(alpha=0.3)
        ax.margins(x=0.08, y=0.1)
        if family is not None:
            ax.set_ylim(-0.5, 12)
        if value == "invalid":
            ax.text(
                0.5,
                0.2,
                "Three models overlap at 0%",
                transform=ax.transAxes,
                ha="center",
                fontsize=11,
            )
    axes[0].set_ylabel(ylabel)
    handles = [Line2D([], [], **style(i), alpha=0.85, label=names[i]) for i in range(4)]
    fig.legend(
        handles=handles,
        ncol=4,
        loc="lower center",
        fontsize=11.5,
        bbox_to_anchor=(0.5, 0.025),
    )
    save(slug, title)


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
    matrix(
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
    matrix(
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
matrix(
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
matrix(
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
    matrix(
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
matrix(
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

joint = []
for d in ["sst2", "ag"]:
    sub = pairs[(pairs.dataset == d) & (pairs.k == 1) & (pairs.policy == "raw")]
    columns = []
    for group in [models[:2], models[2:]]:
        rows = sub[sub.x.isin(group) & sub.y.isin(group)]
        columns.append(100 * rows.set_index("family").loc[families, "both_flip"])
    for label, q, phi in zip(labels, *columns):
        joint.append([datasets[d], label, f"{q:.2f}", f"{phi:.2f}"])
table(
    "joint",
    "Both sizes change their prediction on the same item, k = 1",
    "Joint flip rate (%)",
    joint,
    ["Dataset", "Perturbation"],
    [
        "Qwen2.5\n3B (Small) and 7B (Large)",
        "Phi-3 Mini / Medium\n3.8B (Small) and 14B (Large)",
    ],
)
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
    intensity(
        "intensity_" + family,
        name + ": flip rate vs. number of edits",
        "flip",
        "Flip rate (%)",
        family,
    )
atlas.close()
(out / "Index.md").write_text(
    "# Tables and plots\\n\\nBlue = Qwen2.5, orange = Phi-3. Dashed = Small, solid = Large. Circles = SST-2, squares = AG News. NBSP = nonbreaking space. The 19 editable tables in tables/ use the units in the corresponding PDF.\\n\\n"
    + "\n".join(f"- [{tag}](pdf/{tag}.pdf) — {title}" for tag, title in index),
    encoding="utf8",
)
