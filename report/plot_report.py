"""Run with python plot_report.py from report/."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

base = Path(__file__).resolve().parent
data = pd.read_csv(base / "policies.csv")
plt.rcParams.update({"font.family":"serif","font.size":11,"pdf.fonttype":42})
fig, axes = plt.subplots(2, 2, figsize=(8.4,5.75), sharex=True, sharey="row")
for col,(ds,title) in enumerate([("sst2","SST-2"),("ag","AG News")]):
    axes[0,col].set_title(title)
    for i,(key,label) in enumerate([("q3","Qwen 3B (Small)"),("q7","Qwen 7B (Large)"),("mini","Phi Mini (Small)"),("medium","Phi Medium (Large)")]):
        rows = data[(data.model==key)&(data.dataset==ds)&(data.policy=="raw")].sort_values("k")
        assert list(rows.k)==[0,1,3]
        for ax,metric in zip(axes[:,col],["flips","drop"]):
            ax.plot(rows.k,100*rows[metric], color="tab:blue" if i<2 else "tab:orange",
                    marker="o" if i<2 else "s",markerfacecolor="white" if i%2==0 else None,
                    alpha=.9,ls="--" if i%2==0 else "-",lw=1.6,ms=5,label=label)
    axes[1,col].set_xlabel("Number of edits")
    for ax in axes[:,col]:
        ax.set_xticks([0,1,3])
        ax.grid(axis="y",color="0.88",lw=.6)
        ax.margins(x=.08,y=.12)
axes[0,0].set_ylabel("Flip rate (%)")
axes[1,0].set_ylabel("Accuracy drop (pp)")
fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
fig.subplots_adjust(left=.1,right=.98,top=.93,bottom=.22,wspace=.10,hspace=.16)
fig.savefig(base/"stability.pdf")


