"""Figures for docs/RESULTS.md from the run outputs (history.json, report/results_{val,test}.json).

Usage:
    python scripts/08_plot_results.py          # writes docs/figures/pfn_training.png and docs/figures/p1_vs_k.png

Colours: the categorical slots 1-6 of the dataviz reference palette, in fixed order (validated: CVD and
normal-vision separation pass for adjacent pairs; four slots are below 3:1 contrast on white, so every series is
named in a legend or label, and the exact numbers are in the tables of docs/RESULTS.md).

Written by a Claude agent (Claude Code), 2026-12-08.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eo_pfn.config import REPO_ROOT, load_data_config  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
SERIES = [  # (key in results, label, slot)
    ("pfn_decoder", "decoder PFN (exp 3)", 0),
    ("pfn_decoder_shuffle", "decoder PFN, shuffled features (exp 4)", 1),
    ("pfn_tabular", "tabular PFN (reference)", 2),
    ("knn", "kNN (k = 10)", 3),
    ("logreg", "logistic regression", 4),
    ("majority", "majority class", 5),
]


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.label.set_color(TEXT2)
    ax.xaxis.label.set_color(TEXT2)


def main() -> None:
    runs = load_data_config().data_root / "runs"
    out = REPO_ROOT / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": TEXT})

    # 1. in-training validation curves (P1, k = 4, seed 0) with same-task references
    ref = json.loads((runs / "smoke_eval_quick" / "results_val.json").read_text())["P1"]["k=4"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    for key, label, slot in SERIES[:3]:
        h = json.loads((runs / key / "history.json").read_text())
        ax.plot([e["step"] / 1000 for e in h], [e["val_mIoU"] for e in h], color=SLOTS[slot], linewidth=2,
                label=label, solid_capstyle="round")
    refs = {k: ref[k]["mIoU_mean"] for k in ("linear_probe", "logreg", "knn", "majority")}
    for y in refs.values():
        ax.axhline(y, color=REF, linewidth=1, linestyle=(0, (4, 3)))
    labels = [(refs["linear_probe"], f"linear probe (all train labels) {refs['linear_probe']:.2f}"),
              ((refs["knn"] + refs["logreg"]) / 2,  # the two are 0.003 apart: one label
               f"kNN {refs['knn']:.2f}, logistic regression {refs['logreg']:.2f}"),
              (refs["majority"], f"majority class {refs['majority']:.2f}")]
    for y, text in labels:
        ax.text(50.5, y, text, color=TEXT2, fontsize=8, va="center", ha="left")
    ax.set_xlim(0, 50)
    ax.set_ylim(0.25, 0.8)
    ax.set_xlabel("training step (thousands)")
    ax.set_ylabel("val mIoU (P1, k = 4 support patches)")
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=9, labelcolor=TEXT)
    ax.set_title("PFN validation during training; dashed: baselines on the same tasks", fontsize=10, color=TEXT,
                 loc="left")
    fig.tight_layout()
    fig.savefig(out / "pfn_training.png", bbox_inches="tight")
    plt.close(fig)

    # 2. P1 mIoU vs number of support patches, val and test
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150, sharey=True)
    for ax, split in zip(axes, ("val", "test")):
        r = json.loads((runs / "report" / f"results_{split}.json").read_text())
        ks = [1, 4, 16]
        for i, (key, label, slot) in enumerate(SERIES):
            x = [k * (1 + 0.035 * (i - 2.5)) for k in ks]  # small dodge so overlapping series stay visible
            m = [r["P1"][f"k={k}"][key]["mIoU_mean"] for k in ks]
            sd = [r["P1"][f"k={k}"][key]["mIoU_std"] for k in ks]
            ax.vlines(x, [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)], color=SLOTS[slot],
                      linewidth=1.5, alpha=0.6)
            ax.plot(x, m, color=SLOTS[slot], linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                    markeredgewidth=1.5, label=label, zorder=3)
        lp = r["P1"]["k=4"]["linear_probe"]["mIoU_mean"]
        ax.axhline(lp, color=REF, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1,
                   label="linear probe, all train labels (P1 targets)")
        sup = r.get("supervised", {}).get("seg_frozen")
        if sup:
            ax.axhline(sup["mIoU"], color=REF, linewidth=1.2, linestyle=(0, (1, 2)), zorder=1,
                       label="exp 1a frozen TerraMind + UNet (whole split)")
        ax.set_xscale("log")
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.minorticks_off()
        ax.set_xlim(0.8, 19)
        ax.set_xlabel("support patches from the target's scene (k)")
        ax.set_title(f"P1 few-shot in-scene, {split}", fontsize=10, color=TEXT, loc="left")
        style(ax)
    axes[0].set_ylabel("pixel mIoU (mean ± std over 5 seeds)")
    axes[0].set_ylim(0.1, 0.82)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=TEXT,
               bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(out / "p1_vs_k.png", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}/pfn_training.png, {out}/p1_vs_k.png")


if __name__ == "__main__":
    main()
