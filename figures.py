"""Run python figures.py findings charts from repository root."""

from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

src, out = map(Path, sys.argv[1:3])
for ext in ["png", "svg", "pdf"]:
    (out / ext).mkdir(parents=True, exist_ok=True)
m, p, c, s, b = [
    pd.read_csv(src / (x + ".csv"))
    for x in ["metrics", "policies", "confusion", "scaling", "pairs"]
]
keys = ["q3", "q7", "mini", "medium"]
names = [
    "Qwen2.5 3B · Small",
    "Qwen2.5 7B · Large",
    "Phi-3 Mini 3.8B · Small",
    "Phi-3 Medium 14B · Large",
]
blue, red, ink, muted = "#006BB0", "#BB4B13", "#122E45", "#445E70"
colors = [blue, blue, red, red]
ds = ["sst2", "ag"]
fam = ["zero", "space", "bidi", "lookalike"]
labels = ["Zero width", "NBSP", "Isolates", "Confusables"]
langs = ["ar", "en", "fr", "hi", "ru", "vi"]
ln = ["Arabic", "English", "French", "Hindi", "Russian", "Vietnamese"]
plt.rcParams.update(
    {
        "font.size": 15,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
    }
)
pdf = PdfPages(out / "Atlas.pdf")
index = []


def style(i):
    return dict(
        color=colors[i],
        marker="o" if i % 2 == 0 else "s",
        mfc="white" if i % 2 == 0 else colors[i],
        mew=2,
        ms=9,
        ls="--" if i % 2 == 0 else "-",
        lw=2.6,
    )


def start(slug, section, title, note, n=2):
    global fig, tag
    tag = f"{len(index) + 1:02}_{slug}"
    index.append((tag, title))
    fig, ax = plt.subplots(1, n, figsize=(16, 9), squeeze=False)
    fig.subplots_adjust(left=0.133, right=0.956, top=0.712, bottom=0.165, wspace=0.14)
    fig.text(0.045, 0.93, section.upper(), color=blue, weight="bold", size=14)
    fig.text(
        0.955,
        0.93,
        f"UNICODE ROBUSTNESS     /     {len(index):02}",
        ha="right",
        size=13,
        color=muted,
    )
    fig.text(0.045, 0.845, title, size=26, weight="bold")
    fig.legend(
        [Line2D([], [], **style(i)) for i in range(4)],
        names,
        loc="center left",
        bbox_to_anchor=(0.034, 0.784),
        frameon=False,
        ncol=4,
        fontsize=15,
        columnspacing=1.6,
    )
    fig.text(0.045, 0.048, note, color=muted, size=13)
    for a in ax.flat:
        a.tick_params(length=0, pad=9)
        a.set_axisbelow(True)
    return ax[0]


def save():
    fig.canvas.draw()
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text():
            r = t.get_window_extent()
            if r.x1 > 1601 or r.x0 < 0 or r.y0 < 0:
                print(tag, "check", t.get_text())
    pdf.savefig(fig)
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(out / ext / (tag + "." + ext), dpi=150)
    plt.close(fig)


def block(df, col, order, val):
    return df.pivot(index=col, columns="model", values=val).loc[order, keys].values


def bars(
    slug,
    sec,
    title,
    note,
    data,
    rows,
    captions,
    unit="%",
    digits=1,
    ci=None,
    reference=None,
):
    axes = start(slug, sec, title, note, len(data))
    vals = np.array(data if ci is None else ci)
    lo = min(0, vals.min())
    hi = vals.max()
    span = hi - lo or 1
    for j, (a, x) in enumerate(zip(axes, data)):
        a.set_title(captions[j], loc="left", size=17, weight="bold", pad=12)
        a.set_xlim(lo - 0.09 * span, hi + 0.19 * span)
        a.grid(axis="x", color="#dfe8ed")
        a.axvline(0, color="#9ab1bf")
        if reference:
            a.axvline(reference, color=muted, ls=":")
        a.set_yticks(range(len(rows)), rows if j == 0 else [""] * len(rows))
        a.set_ylim(len(rows) - 0.49, -0.51)
        for i in range(4):
            y = np.arange(len(rows)) + (i - 1.5) * 0.198
            val = x[:, i]
            if ci is None:
                a.barh(
                    y,
                    val,
                    height=0.146,
                    facecolor=colors[i] if i % 2 else "white",
                    edgecolor=colors[i],
                    linewidth=1.4,
                    hatch=None if i % 2 else "////",
                )
                end = val
            else:
                left, right = ci[0, j, :, i], ci[1, j, :, i]
                a.hlines(y, left, right, colors[i], lw=2, ls="-" if i % 2 else "--")
                end = right
            a.plot(val, y, **{**style(i), "ls": "", "ms": 7})
            for u, v, w in zip(y, val, end):
                a.text(
                    max(0, w) + 0.02 * span,
                    u,
                    f"{v:.{digits}f}",
                    va="center",
                    color=colors[i],
                    size=13 if len(rows) < 5 else 11,
                )
        a.set_xlabel(unit, labelpad=6)
    save()


raw = m[m.policy == "raw"]
clean = raw[raw.k == 0].groupby(["dataset", "model"], as_index=False).accuracy.mean()
bars(
    "baseline",
    "Baseline",
    "Clean accuracy varies most on AG News",
    "XNLI averages six languages. Each task uses constrained letter predictions.",
    [100 * block(clean, "dataset", ds + ["xnli"], "accuracy")],
    ["SST-2", "AG News", "XNLI"],
    ["Clean accuracy (%)"],
)
ag = c[c.dataset == "ag"].groupby(["pred", "model"], as_index=False)["count"].sum()
bars(
    "class_bias",
    "Baseline",
    "Smaller models favor the World label",
    "Dotted line = true class share (25%). Qwen 3B never selected Science & Technology.",
    [np.nan_to_num(block(ag, "pred", range(4), "count")) / 10],
    ["World", "Sports", "Business", "Science & tech"],
    ["Share of 1,000 clean AG News predictions (%)"],
    reference=25,
)


def family(k, val, factor=100, policy="raw"):
    return np.array(
        [
            block(
                m[(m.k == k) & (m.dataset == d) & (m.policy == policy)],
                "family",
                fam,
                val,
            )
            * factor
            for d in ds
        ]
    )


for k in [1, 3]:
    for val, metric, unit in [
        ("drop", "Accuracy loss", "percentage points"),
        ("flip", "Prediction flips", "% of eligible examples"),
        (
            "failure",
            "Failures among clean-correct answers",
            "% of originally correct predictions",
        ),
    ]:
        note = (
            "Matched clean baseline. Lines show paired 95% bootstrap intervals. Negative loss indicates a gain."
            if val == "drop"
            else "NBSP = nonbreaking space. Each estimate uses only eligible originals. No preprocessing."
        )
        bars(
            val + str(k),
            "Perturbations",
            metric + (" after one edit" if k == 1 else " after three edits"),
            note,
            family(k, val),
            labels,
            ["SST-2", "AG News"],
            unit,
            2,
            np.array([family(k, v) for v in ["low", "high"]])
            if val == "drop"
            else None,
        )
for val, title, unit in [
    ("flips", "Three edits change more predictions than one", "Flip rate (%)"),
    ("drop", "Accuracy loss depends on the task and edit budget", "Accuracy loss (pp)"),
]:
    axes = start(
        "dose_" + val,
        "Edit intensity",
        title,
        "Each eligible variant has equal weight within a task. At three edits, up to five SST-2 items per family are ineligible.",
    )
    for a, d, t in zip(axes, ds, ["SST-2", "AG News"]):
        x = block(p[(p.dataset == d) & (p.policy == "raw")], "k", [0, 1, 3], val) * 100
        a.set_title(t, weight="bold")
        a.grid(axis="y", color="#dfe8ed")
        for i in range(4):
            a.plot([0, 1, 3], x[:, i], **style(i))
        a.set_xticks([0, 1, 3], ["Clean", "1 edit", "3 edits"])
        a.set_ylabel(unit)
        a.set_ylim((-0.4, 9) if val == "flips" else (-0.5, 3.5))
    save()
a = start(
    "scaling",
    "Paired inference",
    "Two of four size comparisons exclude zero",
    "Positive values favor the larger model. Each item contributes its mean loss across four single edits. No multiplicity adjustment.",
    1,
)[0]
a.axvline(0, color=ink, lw=1.5)
a.grid(axis="x", color="#dfe8ed")
order = [("sst2", "q3"), ("sst2", "mini"), ("ag", "q3"), ("ag", "mini")]
for i, (d, key) in enumerate(order):
    r = s[(s.dataset == d) & (s.small == key)].iloc[0]
    col = [blue, red][i % 2]
    a.hlines(i, r.low * 100, r.high * 100, color=col, lw=3)
    a.plot(r.difference * 100, i, "D", color=col, ms=10)
    a.text(
        3.95,
        i,
        f"{100 * r.difference + 1e-10:+.2f}   [{100 * r.low:+.2f}, {100 * r.high + 1e-10:+.2f}]",
        va="center",
        color=col,
        size=15,
    )
a.set_xlim(-1.3, 5.9)
a.set_xticks(range(-1, 4))
a.set_yticks(range(4), ["SST-2 · Qwen", "SST-2 · Phi", "News · Qwen", "News · Phi"])
a.set_ylim(3.5, -0.5)
a.set_xlabel(
    "Accuracy loss of small model minus large model (pp)    •    Diamond = difference, line = 95% paired interval"
)
save()
for k in [1, 3]:
    bars(
        "defense" + str(k),
        "Defense",
        "Selective preprocessing yields the fewest flips"
        + (" at one edit" if k == 1 else " at three edits"),
        "Rates pool eligible variants from all four families. NFKC = Unicode compatibility normalization.",
        [
            100
            * block(
                p[(p.dataset == d) & (p.k == k)],
                "policy",
                ["raw", "nfkc", "selective"],
                "flips",
            )
            for d in ds
        ],
        ["Untreated", "NFKC", "Selective"],
        ["SST-2", "AG News"],
        "Prediction flips (%)",
        2,
    )
for policy in ["nfkc", "selective"]:
    bars(
        "residual_" + policy,
        "Defense",
        "Residual flips after "
        + ("NFKC normalization" if policy == "nfkc" else "selective preprocessing"),
        "One edit compared with the clean prediction. Zero flips can occur even if the original string was not restored.",
        family(1, "flip", 100, policy),
        labels,
        ["SST-2", "AG News"],
        "Prediction flips (%)",
        2,
    )
bars(
    "tokens",
    "Tokenizer",
    "Directional isolates add the most tokens on average",
    "One untreated edit. Token counts include the complete prompt and native chat template.",
    family(1, "extra_tokens", 1),
    labels,
    ["SST-2", "AG News"],
    "Mean additional tokens",
    2,
)
bars(
    "growth",
    "Tokenizer",
    "Token counts increase for nearly every single edit",
    "All one-edit English variants changed token IDs, including those without an increase in sequence length.",
    [
        block(
            raw[(raw.k == 1) & (raw.dataset == d)].assign(
                rate=lambda a: 100 * a.growth_n / a.n
            ),
            "family",
            fam,
            "rate",
        )
        for d in ds
    ],
    labels,
    ["SST-2", "AG News"],
    "Prompts with more tokens (%)",
    1,
)
for f, k, title, val in [
    ("clean", 0, "Clean inference accuracy by language", "accuracy"),
    ("space", 1, "One nonbreaking space can change an inference", "flip"),
    ("zero", 1, "One zero-width space across six languages", "flip"),
]:
    df = raw[(raw.dataset == "xnli") & (raw.k == k) & (raw.family == f)]
    x = block(df, "lang", langs, val).T * 100
    a = start(
        "xnli_" + f,
        "Multilingual evaluation",
        title,
        "XNLI  •  "
        + ("Clean accuracy" if not k else "Prediction flips")
        + " (%) across the same 100 source IDs per language. Shading uses a common scale within this figure.",
        1,
    )[0]
    a.set_position([0.202, 0.185, 0.747, 0.505])
    a.imshow(x, cmap="Greys", vmin=0, vmax=x.max() * 1.28, aspect="auto")
    a.set_xticks(range(6), ln)
    a.xaxis.tick_top()
    a.set_yticks(range(4), ["Qwen 3B  ○", "Qwen 7B  ■", "Phi Mini  ○", "Phi Medium  ■"])
    for t, col in zip(a.get_yticklabels(), colors):
        t.set_color(col)
        t.set_weight("bold")
    for i in range(4):
        for j in range(6):
            a.text(
                j,
                i,
                f"{x[i, j]:.0f}%",
                ha="center",
                va="center",
                size=21,
                weight="bold",
                color="white" if x[i, j] > x.max() * 0.65 else ink,
            )
    save()
bars(
    "clean_cost",
    "Defense checks",
    "NFKC changed one clean Hindi decision",
    "100 aligned XNLI examples per language. Selective preprocessing left every clean string unchanged.",
    [
        100
        * block(
            m[(m.dataset == "xnli") & (m.k == 0) & (m.policy == "nfkc")],
            "lang",
            langs,
            "flip",
        )
    ],
    ln,
    ["Prediction flips after NFKC (%)"],
    digits=0,
)
a = start(
    "joint",
    "Cross-model comparison",
    "How often do both sizes change their answers?",
    "One untreated edit. Joint flips count the same source item changing prediction in both checkpoints of a family.",
)[0]
for ax, d, title in zip(fig.axes, ds, ["SST-2", "AG News"]):
    for i, (l, h) in enumerate([("q3", "q7"), ("mini", "medium")]):
        sub = b[
            (b.dataset == d)
            & (b.k == 1)
            & (b.policy == "raw")
            & (b.x.isin([l, h]))
            & (b.y.isin([l, h]))
        ].set_index("family")
        v = sub.loc[fam, "both_flip"].values * 100
        y = np.arange(4) + (0.16 if i else -0.16)
        ax.barh(y, v, color=colors[2 * i], height=0.23)
        for yy, vv in zip(y, v):
            ax.text(vv + 0.03, yy, f"{vv:.2f}", va="center", size=14)
    ax.set_xlim(0, 1.3)
    ax.set_ylim(3.55, -0.55)
    ax.set_yticks(range(4), labels if d == "sst2" else [""] * 4)
    ax.set_title(title, weight="bold")
    ax.set_xlabel("Joint flip rate (%)  •  Small and Large together")
    ax.grid(axis="x", color="#dfe8ed")
save()
bars(
    "accuracy_defense",
    "Defense",
    "Accuracy before and after preprocessing",
    "One edit, averaged over four families. These values include decisions that changed from wrong to correct.",
    [
        100
        * block(
            p[(p.dataset == d) & (p.k == 1)],
            "policy",
            ["raw", "nfkc", "selective"],
            "accuracy",
        )
        for d in ds
    ],
    ["Untreated", "NFKC", "Selective"],
    ["SST-2", "AG News"],
    "Accuracy (%)",
    2,
)
bars(
    "invalid",
    "Scoring",
    "Only Qwen 7B chose an invalid first token on clean text",
    "The constrained classifier always returns a class. This check uses the unrestricted top token before applying the constraint.",
    [
        100
        * block(p[(p.dataset == d) & (p.policy == "raw")], "k", [0, 1, 3], "invalid")
        for d in ds
    ],
    ["Clean", "One edit", "Three edits"],
    ["SST-2", "AG News"],
    "Invalid first token (%)",
    2,
)
pdf.close()
(out / "Index.md").write_text(
    "# Unicode robustness figures\n\nBlue = Qwen2.5. Orange = Phi-3. Open circles and dashed lines mark the smaller checkpoint. Filled squares and solid lines mark the larger checkpoint. Pairwise figures combine both sizes.\n\n"
    + "\n".join(f"- [{tag}](pdf/{tag}.pdf) — {title}" for tag, title in index),
    encoding="utf8",
)
