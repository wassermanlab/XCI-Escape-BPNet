#!/usr/bin/env python

import click
import numpy as np
import os
import pandas as pd
from scipy.stats import (fisher_exact, mannwhitneyu, percentileofscore,
    spearmanr)
import statsmodels.api as sm
import warnings

from utils import (HALF_IN, INT1_CENTRE, ROOT_DIR, auroc, benjamini_hochberg,
    revcomp, wilson)

# Globals
features = ["logc_tss", "logc_int1", "ko_delta"]
min_dependence = 0.1           # on intron 1 positions 11-210
min_promoter_dependence = 0.2  # on the promoter fragment or on exon 1
# Core sequences of the sites predicted in the first 210 bp of RPS4X intron 1
# (read from the per-base importance of the 13 TFs): sequence, positions in
# intron 1, and TF models that read the site. The last one is the ZFX family
# motif (Rhie et al. 2018), which RPS4X does not have in full.
cores = [
    ("CCGCCTCC", "36-43", "EGR2, TFCP2"),
    ("CCTCCCCC", "46-53", "ZNF263"),
    ("AGGGATCA", "110-117", "ZBTB48"),
    ("GGCCTCCG", "119-126", "ZNF770"),
    ("GTAGGCC", "129-135", "ZFY"),
    ("AGGGCGA", "148-154 and 155-161", "HNF4A, HNF4G"),
    ("GGCCTAG", "167-173", "ZFY"),
    ("AGGCCTAG", "not present in RPS4X (ZFX family motif)", ""),
]

CONTEXT_SETTINGS = {
    "help_option_names": ["-h", "--help"],
}

@click.command(context_settings=CONTEXT_SETTINGS)
@click.option(
    "-i", "--input-dir",
    help="Input directory (i.e. output of 6_summarize_predictions.py).",
    type=click.Path(exists=True, resolve_path=True),
    default=os.path.join(ROOT_DIR, "summary"),
    show_default=True,
)
@click.option(
    "-o", "--output-dir",
    help="Output directory.",
    type=click.Path(resolve_path=True),
    default=os.path.join(ROOT_DIR, "stats"),
    show_default=True,
)
@click.option(
    "-s", "--sequences-dir",
    help="Sequences directory (i.e. output of 3_get_sequences.py).",
    type=click.Path(exists=True, resolve_path=True),
    default=os.path.join(ROOT_DIR, "sequences"),
    show_default=True,
)

def main(**params):
    """
    Compares escape (E), subject (S) and autosomal (A) genes: (1) each of the
    414 TFs, (2) the TFs with sites in RPS4X intron 1, (3) the core sequences
    of those sites and the 8-mers shared with RPS4X, and (4) the promoters of
    RPS4X, KDM5C and PGK1.
    """

    # Initialize
    input_dir = params["input_dir"]
    output_dir = params["output_dir"]
    genes = pd.read_csv(os.path.join(params["sequences_dir"], "genes.tsv"),
        sep="\t")
    F = np.load(os.path.join(input_dir, "features_per_tf.npz"))
    assert (genes.gene_id.values == F["gene_id"]).all()
    z = np.load(os.path.join(params["sequences_dir"], "gene_seqs.npz"))
    idx = {str(l): i for i, l in enumerate(z["labels"])}
    i0 = HALF_IN - INT1_CENTRE
    first210 = np.array([str(z["seqs"][idx[f"{g}|int1"]])[i0:i0 + 210] \
        for g in genes.gene_id])

    # Create output directory
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Compare TFs
    compare_tfs(genes, F, output_dir)

    # Compare site TFs
    compare_site_tfs(genes, F, input_dir, output_dir)

    # Compare sequences
    compare_core_sequences(genes, first210, output_dir)
    compare_shared_kmers(genes, first210, output_dir)

    # Compare promoters
    compare_promoters(genes, F, input_dir, output_dir)

def compare_tfs(genes, F, output_dir):
    """
    For each TF and measure (predicted binding in the promoter window, in the
    intron 1 window, and dependence on intron 1 positions 11-210): AUROC and
    two-sided Mann-Whitney test, E vs. S genes, with Benjamini-Hochberg
    correction across TFs; and the same comparison adjusted for the GC
    content and CpG o/e of the window (logistic regression of the class on
    the standardized measure, with both as covariates).
    """

    # Initialize
    rows, n_failed = [], 0
    tfs = [str(t) for t in F["tf"]]
    status = genes.status.values
    E, S, A = status == "E", status == "S", status == "A"
    ES = E | S
    y = E[ES].astype(float)
    zscore = lambda v: (v - v.mean()) / v.std()

    # For each measure...
    for feature in features:

        X = F[feature].astype(np.float64)
        window = "tss" if feature == "logc_tss" else "int1"
        gc = genes[f"gc_{window}"].values
        cpg = genes[f"cpg_oe_{window}"].values
        cov = np.column_stack([zscore(gc[ES]), zscore(cpg[ES])])

        # Unadjusted
        au = auroc(X[E], X[S])
        p = mannwhitneyu(X[E], X[S], axis=0, alternative="two-sided").pvalue
        au_EA, au_SA = auroc(X[E], X[A]), auroc(X[S], X[A])
        rho_gc = [spearmanr(X[:, j], gc)[0] for j in range(len(tfs))]

        # Adjusted for GC content and CpG o/e
        coef = np.full(len(tfs), np.nan)
        p_adj = np.full(len(tfs), np.nan)
        for j in range(len(tfs)):
            x = X[ES, j]
            if x.std() == 0:
                n_failed += 1
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    exog = sm.add_constant(np.column_stack([zscore(x), cov]))
                    m = sm.Logit(y, exog).fit(disp=0, maxiter=200)
                coef[j], p_adj[j] = m.params[1], m.pvalues[1]
            except Exception:
                n_failed += 1

        for j, tf in enumerate(tfs):
            rows.append(dict(feature=feature, tf=tf, n_sets=F["n_sets"][j],
                auroc_E_vs_S=au[j], mw_p=p[j], adj_coef=coef[j],
                adj_p=p_adj[j], auroc_E_vs_A=au_EA[j], auroc_S_vs_A=au_SA[j],
                median_E=np.median(X[E, j]), median_S=np.median(X[S, j]),
                median_A=np.median(X[A, j]),
                spearman_feature_vs_gc=rho_gc[j]))

    # Correct for multiple testing (per measure, across TFs)
    df = pd.DataFrame(rows)
    df["mw_q"] = df.groupby("feature").mw_p.transform(benjamini_hochberg)
    df["adj_q"] = df.groupby("feature").adj_p.transform(benjamini_hochberg)
    df = df[["feature", "tf", "n_sets", "auroc_E_vs_S", "mw_p", "mw_q",
        "adj_coef", "adj_p", "adj_q", "auroc_E_vs_A", "auroc_S_vs_A",
        "median_E", "median_S", "median_A", "spearman_feature_vs_gc"]]

    # Write
    df.to_csv(os.path.join(output_dir, "stats_per_tf.tsv"), sep="\t",
        index=False, float_format="%.5g")
    print(f"genes: E = {E.sum()}, S = {S.sum()}, A = {A.sum()} | "
        f"logistic fits failed: {n_failed}")
    for feature in features:
        d = df[df.feature == feature]
        print(f"{feature}: TFs with q < 0.05 = {(d.mw_q < .05).sum()} "
            f"({((d.mw_q < .05) & (d.auroc_E_vs_S > .5)).sum()} higher in "
            f"E); adjusted = {(d.adj_q < .05).sum()} "
            f"({((d.adj_q < .05) & (d.adj_coef > 0)).sum()} higher in E)")

def compare_site_tfs(genes, F, input_dir, output_dir):
    """
    For each TF with a site in the first 210 bp of RPS4X intron 1: number and
    proportion of other escape genes (i.e. without RPS4X), subject genes and
    autosomal genes in which predicted binding depends on intron 1 positions
    11-210, with Wilson 95% confidence intervals.
    """

    # Initialize
    rows = []
    tfs = [str(t) for t in F["tf"]]
    status = genes.status.values
    masks = {
        "E": (status == "E") & (genes.symbol.values != "RPS4X"),
        "S": status == "S",
        "A": status == "A",
    }
    sites_file = os.path.join(input_dir, "sites_wildtype_vs_XEC15.tsv")
    sites = pd.read_csv(sites_file, sep="\t")
    sites = sites[sites.group == "wild-type site"]
    sites = sites.sort_values("ko_delta", ascending=False, kind="stable")

    # For each TF (from the highest to the lowest dependence in RPS4X)...
    for tf in sites.tf:
        j = tfs.index(tf)
        row = dict(tf=tf, n=int(F["n_sets"][j]))
        for c, mask in masks.items():
            row[f"{c}_k"] = int((F["ko_delta"][mask, j] > min_dependence).sum())
        for c, mask in masks.items():
            row[f"{c}_pct"] = 100 * row[f"{c}_k"] / mask.sum()
        row["fisher_p_E_vs_S"] = fisher_exact([
            [row["E_k"], masks["E"].sum() - row["E_k"]],
            [row["S_k"], masks["S"].sum() - row["S_k"]],
        ])[1]
        for c, mask in masks.items():
            lo, hi = wilson(row[f"{c}_k"], mask.sum())
            row[f"{c}_ci95_lo"], row[f"{c}_ci95_hi"] = lo, hi
        rows.append(row)

    # Write
    df = pd.DataFrame(rows)
    df.round(4).to_csv(os.path.join(output_dir,
        "site_tf_dependence_by_class.tsv"), sep="\t", index=False)

def compare_core_sequences(genes, first210, output_dir):
    """
    Occurrence (either strand) of the core sequences of the RPS4X sites in the
    first 210 bp of intron 1 of other escape genes, subject genes and
    autosomal genes; two-sided Fisher's exact test, E vs. S (uncorrected).
    """

    # Initialize
    rows = []
    status = genes.status.values
    E = (status == "E") & (genes.symbol.values != "RPS4X")
    S, A = status == "S", status == "A"
    rps4x = first210[(genes.symbol == "RPS4X").values][0]

    # For each core sequence...
    for core, positions, models in cores:
        if not positions.startswith("not present"):
            assert core in rps4x, core
        has = np.array([(core in s) or (revcomp(core) in s) \
            for s in first210])
        e, s, a = int(has[E].sum()), int(has[S].sum()), int(has[A].sum())
        p = fisher_exact([[e, E.sum() - e], [s, S.sum() - s]])[1]
        rows.append(dict(core=core, positions_in_RPS4X_intron1=positions,
            tf_models=models, E_k=e, S_k=s, A_k=a, E_n=E.sum(), S_n=S.sum(),
            A_n=A.sum(), fisher_p_E_vs_S=p,
            E_genes=", ".join(sorted(genes.symbol[has & E]))))

    # Write
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "site_core_recurrence.tsv"), sep="\t",
        index=False, float_format="%.4f")

def compare_shared_kmers(genes, first210, output_dir, k=8):
    """
    Number of 8-mers that the first 210 bp of intron 1 of each gene shares
    with that of RPS4X (either strand); two-sided Mann-Whitney test of other
    escape genes vs. subject (and autosomal) genes, before and after
    regressing out the GC content of the region (residuals of a linear fit on
    all genes but RPS4X).
    """

    # Initialize
    rows = []
    status = genes.status.values
    other = genes.symbol.values != "RPS4X"
    E, S, A = (status == "E") & other, status == "S", status == "A"
    rps4x = first210[~other][0]
    get_kmers = lambda s: {s[i:i + k] for i in range(len(s) - k + 1) \
        if "N" not in s[i:i + k]}

    # Shared k-mers and GC content
    kmers = get_kmers(rps4x) | {revcomp(x) for x in get_kmers(rps4x)}
    shared = np.array([len(get_kmers(s) & kmers) for s in first210])
    gc = np.array([(s.count("G") + s.count("C")) / 210 for s in first210])
    residuals = shared - np.polyval(np.polyfit(gc[other], shared[other], 1),
        gc)

    # Compare
    for name, v in (("shared 8-mers", shared), ("GC-adjusted", residuals)):
        rows.append(dict(measure=name, median_E=np.median(v[E]),
            median_S=np.median(v[S]), median_A=np.median(v[A]),
            auroc_E_vs_S=float(auroc(v[E], v[S])),
            mw_p_E_vs_S=mannwhitneyu(v[E], v[S]).pvalue,
            auroc_E_vs_A=float(auroc(v[E], v[A])),
            mw_p_E_vs_A=mannwhitneyu(v[E], v[A]).pvalue))

    # Write
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "shared_8mers.tsv"), sep="\t",
        index=False, float_format="%.4g")

def compare_promoters(genes, F, input_dir, output_dir):
    """
    For each TF: dependence of predicted binding on the promoter fragment and
    on exon 1 of the RPS4X and KDM5C constructs, and percentile of predicted
    promoter binding of RPS4X, KDM5C and PGK1 among escape and subject genes.
    """

    # Initialize
    tfs = [str(t) for t in F["tf"]]
    status, symbol = genes.status.values, genes.symbol.values
    ES = np.isin(status, ["E", "S"])
    T = pd.read_csv(os.path.join(input_dir, "per_tf_segment.tsv"), sep="\t")
    T = T[T.locus.isin(["hRPS4X", "hKDM5C"])]
    T = T[T.segment.isin(["upstream", "exon1"])]
    df = T.pivot_table(index="tf", columns=["locus", "segment"],
        values="ko_delta")
    df.columns = [f"{l[1:]}_{s}" for l, s in df.columns]
    df = df[["RPS4X_upstream", "RPS4X_exon1", "KDM5C_upstream",
        "KDM5C_exon1"]]

    # Depends on the promoter (fragment or exon 1)?
    for gene in ("RPS4X", "KDM5C"):
        df[f"depends_on_{gene}_promoter"] = \
            (df[f"{gene}_upstream"] > min_promoter_dependence) | \
            (df[f"{gene}_exon1"] > min_promoter_dependence)

    # Percentiles
    for gene in ("RPS4X", "KDM5C", "PGK1"):
        df[f"{gene}_promoter_pct"] = [round(percentileofscore(
            F["logc_tss"][ES, tfs.index(tf)],
            F["logc_tss"][symbol == gene, tfs.index(tf)][0], kind="mean"
        ), 1) for tf in df.index]

    # Write
    df.insert(0, "n_sets", [int(F["n_sets"][tfs.index(tf)]) \
        for tf in df.index])
    df = df.sort_values("RPS4X_upstream", ascending=False)
    df.to_csv(os.path.join(output_dir, "promoter_dependence.tsv"), sep="\t",
        float_format="%.4f")
    both = df.depends_on_RPS4X_promoter & df.depends_on_KDM5C_promoter
    print(f"TFs that depend on the RPS4X promoter: "
        f"{df.depends_on_RPS4X_promoter.sum()}; KDM5C: "
        f"{df.depends_on_KDM5C_promoter.sum()}; both: {both.sum()}")

if __name__ == "__main__":
    main()
