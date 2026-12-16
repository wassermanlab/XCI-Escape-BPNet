#!/usr/bin/env python

import click
import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd

from utils import ROOT_DIR

# Globals
# Escape from XCI measured for each construct (% of the active X; from the
# main text), and positions of intron 1 that are shuffled
escape = {"WT": "16%", "XEC10": "22.9%", "XEC16": "9.4%", "XEC8": "3.1%",
    "XEC15": "2%"}
shuffled = {"XEC10": "471–948", "XEC16": "209–470",
    "XEC8": "11–948", "XEC15": "11–208"}
colors = {"E": "#D55E00", "S": "#0072B2", "A": "#7A7A7A"}
x_max = 230  # positions of intron 1 shown in panel A

CONTEXT_SETTINGS = {
    "help_option_names": ["-h", "--help"],
}

@click.command(context_settings=CONTEXT_SETTINGS)
@click.option(
    "-o", "--output-dir",
    help="Output directory.",
    type=click.Path(resolve_path=True),
    default=os.path.join(ROOT_DIR, "figure"),
    show_default=True,
)
@click.option(
    "--root-dir",
    help="Directory with ./summary and ./stats.",
    type=click.Path(exists=True, resolve_path=True),
    default=ROOT_DIR,
    show_default=True,
)

def main(**params):
    """
    Makes Supplementary Fig. SX (PDF): (A) per-base importance in the first
    230 bp of RPS4X intron 1, for the wild-type intron and for the shuffled
    intron of XEC15; (B) change in predicted binding in each construct; and
    (C) proportion of genes of each class in which predicted binding depends
    on the first 210 bp of intron 1.
    """

    # Create output directory
    if not os.path.exists(params["output_dir"]):
        os.makedirs(params["output_dir"])

    # Make figure
    fig = make_figure(params["root_dir"])
    fig.savefig(os.path.join(params["output_dir"],
        "Supplementary_Figure_SX.pdf"))

def make_figure(root_dir):

    # Style (7.5 in wide; text of 8 and 7 pt; fonts embedded as text)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Arimo",
            "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.direction": "out",
        "ytick.direction": "out", "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400,
    })
    base, small, mono = 8, 7, "DejaVu Sans Mono"

    # Get data
    sites = pd.read_csv(os.path.join(root_dir, "summary",
        "sites_wildtype_vs_XEC15.tsv"), sep="\t")
    imp = pd.read_csv(os.path.join(root_dir, "summary",
        "per_base_importance.tsv"), sep="\t")
    xv = pd.read_csv(os.path.join(root_dir, "summary",
        "xec_variants_per_tf.tsv"), sep="\t").set_index("tf")
    props = pd.read_csv(os.path.join(root_dir, "stats",
        "site_tf_dependence_by_class.tsv"), sep="\t")
    genes = pd.read_csv(os.path.join(root_dir, "sequences", "genes.tsv"),
        sep="\t", usecols=["status"]).status.value_counts()
    n_genes = {"E": genes["E"] - 1, "S": genes["S"], "A": genes["A"]}
    site_tfs = list(sites.tf[sites.group == "wild-type site"])
    gain_tfs = list(sites.tf[sites.group == "gain"])
    n_models = sites.set_index("tf").n_models
    label = lambda tf, sep=" ": f"{tf}{sep}({int(n_models[tf])})"

    # Initialize (all positions in inches from the top-left corner)
    fw, fh = 7.5, 10.0
    fig = plt.figure(figsize=(fw, fh))
    axes = lambda x, y, w, h: fig.add_axes([x / fw, 1 - (y + h) / fh, w / fw,
        h / fh])
    text = lambda x, y, s, **kwargs: fig.text(x / fw, 1 - y / fh, s, **kwargs)
    letter = lambda y, s: text(0.10, y, s, fontsize=11, fontweight="bold",
        va="center", ha="left")

    #-------------#
    # Panel A     #
    #-------------#

    x0, w, rh = 1.12, 4.42, 0.105
    tfs = site_tfs + gain_tfs
    n_s, n_g = len(site_tfs), len(gain_tfs)
    h = (n_s + n_g + 0.5) * rh
    rows = np.r_[np.arange(n_s), n_s + 0.5 + np.arange(n_g)]
    norm = TwoSlopeNorm(0, -0.5, 0.5)
    imp = imp[imp.intron_position <= x_max]
    wt = imp[(imp.sequence == "wild_type") & (imp.tf == tfs[0])]
    x15 = imp[(imp.sequence == "XEC15") & (imp.tf == tfs[0])]
    changed = wt.intron_position.values[wt.base.values != x15.base.values]

    def heatmap(y, sequence, annotations):
        ax = axes(x0, y, w, h)
        for i, tf in enumerate(tfs):
            v = imp[(imp.sequence == sequence) & (imp.tf == tf)]
            im = ax.imshow(v.importance.values[None], cmap="RdBu_r",
                norm=norm, aspect="auto", interpolation="nearest",
                extent=(0.5, x_max + 0.5, rows[i] + 1, rows[i]))
        ax.set_xlim(0.5, x_max + 0.5)
        ax.set_ylim(n_s + n_g + 0.5, 0)
        ax.set_yticks(rows + 0.5)
        ax.set_yticklabels([label(tf) for tf in tfs])
        ax.tick_params(axis="y", length=0, pad=2)
        for r in list(rows[1:]) + [n_s]:
            ax.axhline(r, color="white", lw=0.5)
        ax.add_patch(Rectangle((0.5, n_s), x_max, 0.5, fc="white", ec="none",
            zorder=3))
        for spine in ax.spines.values():
            spine.set_visible(False)
        for r, n in ((0, n_s), (n_s + 0.5, n_g)):
            ax.add_patch(Rectangle((0.5, r), x_max, n, fill=False, ec="0.6",
                lw=0.4, zorder=4))
        for i, annotation in enumerate(annotations):
            if annotation is None:
                continue
            seq, start = annotation
            yy = y + (rows[i] + 0.5) * rh
            text(x0 + w + 0.08, yy, seq, family=mono, fontsize=small,
                va="center", ha="left")
            text(x0 + w + 1.02, yy, f"{start}–{start + 9}",
                fontsize=small, va="center", ha="left")
        text(0.17, y + n_s * rh / 2,
            f"{n_s} TFs with sites in\nthe wild-type intron", rotation=90,
            ha="center", va="center", fontsize=small, linespacing=1.1)
        text(0.17, y + (n_s + 0.5 + n_g / 2) * rh,
            f"{n_g} largest\ngains", rotation=90, ha="center", va="center",
            fontsize=small, linespacing=1.1)
        return(ax, im)

    # Wild-type intron
    y = 0.42
    letter(0.20, "A")
    text(x0, y - 0.06, f"Wild-type intron 1 (escape {escape['WT']})",
        fontsize=base, va="bottom", ha="left")
    text(x0 + w + 0.08, y - 0.06, "strongest 10-bp site\nin the wild type",
        fontsize=small, va="bottom", ha="left", linespacing=1.1)
    text(0.70, y - 0.06, "TF (models)", fontsize=small, va="bottom",
        ha="center")
    ax, im = heatmap(y, "wild_type", [(r.wt_best_seq, int(r.wt_best_start)) \
        if r.group == "wild-type site" else None for r in sites.itertuples()])
    ax.set_xticks([])

    # Bases changed by the shuffle
    y += h + 0.13
    ax = axes(x0, y, w, 0.085)
    ax.set_xlim(0.5, x_max + 0.5)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(Rectangle((10.5, 0), 198, 1, fc="0.80", ec="none"))
    for p in changed:
        ax.add_patch(Rectangle((p - 0.5, 0), 1, 1, fc="0.15", ec="none"))
    text(x0 + w + 0.08, y + 0.0425, "shuffled in XEC15: positions "
        f"11–208\n(black: the {len(changed)} bases changed)",
        fontsize=small, va="center", ha="left", linespacing=1.1)

    # Shuffled intron of XEC15 (sites with a summed importance > 0.5)
    y += 0.085 + 0.40
    text(x0, y - 0.06, "XEC15 intron 1, positions 11–208 shuffled "
        f"(escape {escape['XEC15']})", fontsize=base, va="bottom", ha="left")
    text(x0 + w + 0.08, y - 0.06, "strongest 10-bp site\nin XEC15",
        fontsize=small, va="bottom", ha="left", linespacing=1.1)
    ax, im = heatmap(y, "XEC15", [(r.xec15_best_seq, int(r.xec15_best_start)) \
        if r.xec15_best_sum > 0.5 else None for r in sites.itertuples()])
    ax.set_xticks([1, 50, 100, 150, 200])
    ax.tick_params(axis="x", length=2.5)
    ax.set_xlabel("position in RPS4X intron 1 (bp)")
    cax = axes(x0 + w + 0.25, y + h + 0.20, 1.15, 0.08)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([-0.5, 0, 0.5])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=2)
    text(x0 + w + 0.25, y + h + 0.17, "importance of each base",
        fontsize=small, va="bottom", ha="left")

    #-------------#
    # Panel B     #
    #-------------#

    # TFs whose predicted binding follows escape (lost in XEC15 and XEC8,
    # retained in XEC10), and TFs with the largest gains in XEC15
    follows = xv.loc[site_tfs]
    follows = follows[(follows.int1_XEC15 < -0.15) & \
        (follows.int1_XEC8 < -0.15) & (follows.int1_XEC10 > -0.10)]
    lose_tfs = list(follows.sort_values("int1_XEC15").index)
    y += h + 1.25
    cw, ch = 0.42, 0.235
    xl = 2.02
    xg = xl + len(lose_tfs) * cw + 0.30
    norm = TwoSlopeNorm(0, -1.1, 1.1)
    letter(y - 0.56, "B")

    def fmt(v):
        if abs(v) < 0.005:
            return("0.00")
        s = f"{v:+.1f}" if abs(v) >= 0.995 else f"{v:+.2f}"
        return(s.replace("-", "−"))

    for x, s in ((0.55, "construct"), (1.18, "positions\nshuffled"),
        (1.70, "measured\nescape")):
        text(x, y - 0.05, s, fontsize=small, va="bottom", ha="center",
            linespacing=1.05)
    for i, construct in enumerate(shuffled):
        yy = y + (i + 0.5) * ch
        text(0.55, yy, construct, fontsize=base, fontweight="bold",
            va="center", ha="center")
        text(1.18, yy, shuffled[construct], fontsize=small, va="center",
            ha="center")
        text(1.70, yy, escape[construct], fontsize=small, va="center",
            ha="center")
    for x, tfs_b, title in (
        (xl, lose_tfs, "predicted binding lost when escape is lost"),
        (xg, gain_tfs, "predicted binding created by the shuffle")):
        ax = axes(x, y, len(tfs_b) * cw, len(shuffled) * ch)
        M = np.array([[xv.loc[tf, f"int1_{c}"] for tf in tfs_b] \
            for c in shuffled])
        im = ax.imshow(M, cmap="RdBu_r", norm=norm, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, fmt(M[i, j]), ha="center", va="center",
                    fontsize=small,
                    color="white" if abs(M[i, j]) > 0.62 else "0.1")
        ax.set_xticks(np.arange(len(tfs_b)))
        ax.set_xticklabels([label(tf, "\n") for tf in tfs_b])
        ax.xaxis.tick_top()
        ax.set_yticks([])
        ax.tick_params(axis="both", length=0, pad=2)
        ax.set_xticks(np.arange(-.5, len(tfs_b)), minor=True)
        ax.set_yticks(np.arange(-.5, len(shuffled)), minor=True)
        ax.grid(which="minor", color="white", lw=0.8)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        text(x + len(tfs_b) * cw / 2, y - 0.42, title, fontsize=base,
            va="bottom", ha="center")
    cax = axes(xl, y + len(shuffled) * ch + 0.12, 1.6, 0.08)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([-1.1, 0, 1.1])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=2)
    text(xl + 1.72, y + len(shuffled) * ch + 0.16,
        "change in predicted binding relative to the wild-type intron",
        fontsize=small, va="center", ha="left")

    #-------------#
    # Panel C     #
    #-------------#

    y += len(shuffled) * ch + 0.85
    hc = 1.45
    letter(y - 0.12, "C")
    ax = axes(0.78, y, 6.55, hc)
    props = props.sort_values("E_pct", ascending=False, kind="stable")
    x = np.arange(len(props))
    handles = []
    for c, name, dx, marker, ms in (
        ("E", "other escape genes", -0.22, "o", 4.5),
        ("S", "genes subject to XCI", 0, "s", 3.8),
        ("A", "autosomal genes", 0.22, "D", 3.6)):
        pct = props[f"{c}_pct"].values
        lo, hi = props[f"{c}_ci95_lo"].values, props[f"{c}_ci95_hi"].values
        ax.errorbar(x + dx, pct, yerr=[pct - lo, hi - pct], fmt=marker,
            color=colors[c], ms=ms, lw=1.0, capsize=1.5, capthick=0.8,
            mec="white", mew=0.3, zorder=3)
        handles.append(Line2D([], [], marker=marker, color=colors[c], ms=ms,
            lw=1, label=f"{name} (n = {n_genes[c]})"))
    ax.set_xticks(x)
    ax.set_xticklabels([label(tf, "\n") for tf in props.tf])
    ax.set_xlim(-0.6, len(props) - 0.4)
    ax.set_ylim(0, 60)
    ax.set_yticks([0, 20, 40, 60])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("genes in which predicted\nbinding depends on the first\n"
        "210 bp of intron 1 (%)")
    ax.legend(handles=handles, loc="upper right", handlelength=1.6,
        borderaxespad=0.1, title="proportion and 95% confidence interval",
        title_fontsize=small, alignment="left")

    return(fig)

if __name__ == "__main__":
    main()
