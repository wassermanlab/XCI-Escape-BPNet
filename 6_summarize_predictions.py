#!/usr/bin/env python

import click
from glob import glob
import numpy as np
import os
import pandas as pd

from utils import HALF_IN, HALF_OUT, INT1_CENTRE, ROOT_DIR, load_loci

# Globals
constructs = ["XEC15", "XEC16", "XEC10", "XEC8"]
min_dependence = 0.1  # predicted binding "depends" on intron 1 pos. 11-210
n_gains = 6           # TFs with the largest gain in XEC15 to report

CONTEXT_SETTINGS = {
    "help_option_names": ["-h", "--help"],
}

@click.command(context_settings=CONTEXT_SETTINGS)
@click.option(
    "-o", "--output-dir",
    help="Output directory.",
    type=click.Path(resolve_path=True),
    default=os.path.join(ROOT_DIR, "summary"),
    show_default=True,
)
@click.option(
    "-p", "--predictions-dir",
    help="Predictions directory (i.e. output of scripts 4 and 5).",
    type=click.Path(exists=True, resolve_path=True),
    default=os.path.join(ROOT_DIR, "predictions"),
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
    Collects the predictions of all model sets into tables. All values are
    predicted natural-log counts averaged over the five folds of a model set;
    a TF is summarized by the median over its model sets.

    \b
    dependence  wild type - mean of the shuffles of a segment (> 0 means that
                the segment supports predicted binding)
    importance  per base: -(mean effect of the three substitutions) (> 0
                means that the base supports predicted binding)
    change      construct variant - wild type
    """

    # Initialize
    predictions_dir = params["predictions_dir"]
    sequences_dir = params["sequences_dir"]
    output_dir = params["output_dir"]
    meta = pd.read_csv(os.path.join(ROOT_DIR, "data", "model_sets.tsv"),
        sep="\t").set_index("annotation")

    # Create output directory
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Summarize loci
    summarize_loci(predictions_dir, sequences_dir, output_dir, meta)

    # Summarize constructs
    summarize_constructs(predictions_dir, sequences_dir, output_dir, meta)

    # Summarize sites
    summarize_sites(predictions_dir, sequences_dir, output_dir)

    # Summarize genes
    summarize_genes(predictions_dir, sequences_dir, output_dir, meta)

def summarize_loci(predictions_dir, sequences_dir, output_dir, meta):
    """
    RPS4X and KDM5C loci: per model set and window, predicted binding of the
    wild type; per model set and segment (promoter fragment, exon 1, pieces
    of intron 1), dependence and importance; per-base importance of every
    window; and the medians per TF.
    """

    # Initialize
    seg_rows, W, S, accessions, importances = [], [], [], [], []
    loci = load_loci(os.path.join(sequences_dir, "loci.json"))
    loci_dir = os.path.join(predictions_dir, "loci")
    bi = pd.read_csv(os.path.join(loci_dir, "base_index.tsv"), sep="\t",
        keep_default_na=False)
    ix = np.load(os.path.join(loci_dir, "ism_index.npz"))
    windows = [tuple(w.split("|")) for w in ix["windows"]]
    prof_idx = list(ix["prof_idx"])

    # Assign each segment to the window that covers most of it, and get its
    # coordinates in that window's 1,000-bp output
    for locus, L in loci.items():
        for segment, (s, e) in L["segments"].items():
            best = None
            for window, c in L["windows"].items():
                o0, o1 = max(s, c - HALF_OUT), min(e, c + HALF_OUT)
                frac = max(0, o1 - o0) / (e - s)
                key = (frac, -abs((s + e) / 2 - c))
                if best is None or key > best[0]:
                    best = (key, window, c, o0, o1, frac)
            _, window, c, o0, o1, frac = best
            if L["strand"] == -1:
                ga, gb = sorted([L["genomic_end"] - s,
                    L["genomic_end"] - (e - 1)])
            else:
                ga, gb = sorted([L["genomic_start"] + s,
                    L["genomic_start"] + (e - 1)])
            seg_rows.append(dict(locus=locus, segment=segment, window=window,
                frac_in_window=round(frac, 3), out_start=o0 - (c - HALF_OUT),
                out_end=o1 - (c - HALF_OUT), seg_offset=o0 - s,
                seg_len=e - s, chrom=L["chrom"], genomic_start=ga,
                genomic_end=gb, strand=L["strand"], assembly=L["assembly"]))
    segs = pd.DataFrame(seg_rows)
    segs.to_csv(os.path.join(output_dir, "window_segments.tsv"), sep="\t",
        index=False)

    # For each model set...
    for npz_file in sorted(glob(os.path.join(loci_dir, "ENCSR*.npz"))):

        accession = os.path.basename(npz_file)[:-4]
        if accession not in meta.index:
            continue
        z = np.load(npz_file)
        lc = z["logc"].mean(0)
        imp = -z["ism"].mean(-1)  # windows x 1,000 positions
        accessions.append(accession)
        importances.append(imp.astype(np.float32))
        base = dict(annotation=accession, tf=meta.at[accession, "tf"],
            biosample=meta.at[accession, "biosample"])
        wstat = {}

        # For each window...
        for wi, (locus, window) in enumerate(windows):
            sel = bi[(bi.locus == locus) & (bi.window == window)]
            iw = sel.index[sel.kind == "wt"][0]
            bg = lc[sel.index[sel.kind == "bg"]]
            row = dict(base, locus=locus, window=window, logc_wt=lc[iw],
                logc_wt_fold_sd=z["logc"][:, iw].std(ddof=1),
                bg_mean=bg.mean(), bg_sd=bg.std(ddof=1),
                z_bg=(lc[iw] - bg.mean()) / bg.std(ddof=1))
            for _, v in sel[sel.kind == "variant"].iterrows():
                row["d_" + v.detail] = lc[v.name] - lc[iw]
            W.append(row)
            wstat[(locus, window)] = (wi, iw, sel, row["z_bg"])

        # For each segment...
        for _, sg in segs.iterrows():
            wi, iw, sel, z_bg = wstat[(sg.locus, sg.window)]
            ko = lc[sel.index[(sel.kind == "ko") & (sel.detail == sg.segment)]]
            seg_imp = imp[wi, sg.out_start:sg.out_end]
            pr = z["prof"][prof_idx.index(iw)]
            S.append(dict(base, locus=sg.locus, segment=sg.segment,
                window=sg.window, frac_in_window=sg.frac_in_window,
                z_bg=z_bg, ko_delta=lc[iw] - ko.mean(), ko_sd=ko.std(ddof=1),
                ism_sum=seg_imp.sum(), ism_max=seg_imp.max(),
                ism_max_pos=int(seg_imp.argmax()) + 1 + sg.seg_offset,
                prof_frac=pr[sg.out_start:sg.out_end].sum() / pr.sum()))

    # Write
    W, S = pd.DataFrame(W), pd.DataFrame(S)
    W.to_csv(os.path.join(output_dir, "per_set_window.tsv"), sep="\t",
        index=False, float_format="%.4f")
    S.to_csv(os.path.join(output_dir, "per_set_segment.tsv"), sep="\t",
        index=False, float_format="%.4f")
    np.savez_compressed(os.path.join(output_dir, "ism_importance.npz"),
        imp=np.stack(importances), annotation=np.array(accessions),
        tf=np.array([meta.at[a, "tf"] for a in accessions]),
        windows=ix["windows"], ref=ix["ref"])

    # Median per TF
    T = S.groupby(["tf", "locus", "segment"]).agg(
        n_sets=("annotation", "size"), z_bg=("z_bg", "median"),
        ko_delta=("ko_delta", "median"), ism_max=("ism_max", "median"),
        ism_sum=("ism_sum", "median"), prof_frac=("prof_frac", "median")
    ).reset_index()
    T.to_csv(os.path.join(output_dir, "per_tf_segment.tsv"), sep="\t",
        index=False, float_format="%.4f")
    print(f"loci: {len(accessions)} model sets, {S.tf.nunique()} TFs")

def summarize_constructs(predictions_dir, sequences_dir, output_dir, meta):
    """
    RPS4X constructs: change in predicted binding of each intron 1 shuffle
    variant relative to the wild type, for both windows, per model set and
    per TF.
    """

    # Initialize
    rows = []
    z = np.load(os.path.join(sequences_dir, "xec_seqs.npz"))
    labels = [str(l) for l in z["labels"]]

    # For each model set...
    xec_dir = os.path.join(predictions_dir, "xec")
    for npy_file in sorted(glob(os.path.join(xec_dir, "ENCSR*.npy"))):
        accession = os.path.basename(npy_file)[:-4]
        lc = np.load(npy_file).mean(0)
        row = dict(annotation=accession, tf=meta.at[accession, "tf"],
            biosample=meta.at[accession, "biosample"])
        for label, v in zip(labels, lc):
            window, variant = label.split("|")
            row[f"logc_{window}_{variant}"] = v
        for window in ("int1", "tss"):
            for variant in constructs:
                row[f"d_{window}_{variant}"] = \
                    row[f"logc_{window}_{variant}"] - row[f"logc_{window}_WT"]
        rows.append(row)

    # Write
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(output_dir, "xec_variants_per_set.tsv"), sep="\t",
        index=False, float_format="%.4f")

    # Median per TF
    T = S.groupby("tf").agg(n_sets=("annotation", "size"),
        **{f"{w}_{v}": (f"d_{w}_{v}", "median") for w in ("int1", "tss") \
            for v in constructs})
    W = pd.read_csv(os.path.join(output_dir, "per_set_window.tsv"), sep="\t")
    W = W[(W.locus == "hRPS4X") & (W.window == "int1")]
    T["z_bg"] = W.groupby("tf").z_bg.median()
    T.to_csv(os.path.join(output_dir, "xec_variants_per_tf.tsv"), sep="\t",
        float_format="%.4f")
    print(f"constructs: {len(S)} model sets, {S.tf.nunique()} TFs")

def summarize_sites(predictions_dir, sequences_dir, output_dir):
    """
    Sites in the first 210 bp of RPS4X intron 1: for the TFs whose predicted
    binding depends on positions 11-210 (and for the TFs with the largest
    gain in XEC15), the strongest 10-bp site (i.e. highest summed importance)
    in the wild-type intron and in the shuffled intron of XEC15, and the
    per-base importance of both.
    """

    # Initialize
    by_tf, rows, lines = {}, [], []
    npz_files = sorted(glob(os.path.join(predictions_dir, "xec15_ism",
        "ENCSR*.npz")))
    if len(npz_files) == 0:
        print("sites: no XEC15 ISM predictions found; skipped")
        return

    # TFs that depend on intron 1 positions 11-210, and largest gains
    T = pd.read_csv(os.path.join(output_dir, "per_tf_segment.tsv"), sep="\t")
    T = T[(T.locus == "hRPS4X") & (T.segment == "int1_001_210")]
    dependence = T.set_index("tf").ko_delta
    site_tfs = list(dependence[dependence > min_dependence].index)
    xv = pd.read_csv(os.path.join(output_dir, "xec_variants_per_tf.tsv"),
        sep="\t").set_index("tf")
    gain_tfs = list(xv.int1_XEC15.sort_values(ascending=False).index[:n_gains])

    # Per-base importance per TF (median over model sets): array of
    # 2 sequences (wild type, XEC15) x 240 positions (-4 to 235)
    for npz_file in npz_files:
        z = np.load(npz_file)
        pos = z["pos"]
        imp = -z["ism"].mean(0).mean(-1)
        by_tf.setdefault(str(z["tf"]), []).append(imp)
    importance = {tf: np.median(np.stack(by_tf[tf]), 0) \
        for tf in site_tfs + gain_tfs}

    # Wild-type and XEC15 intron 1 (first 235 bp)
    z = np.load(os.path.join(sequences_dir, "xec_seqs.npz"))
    xec = dict(zip([str(l) for l in z["labels"]], [str(s) for s in z["seqs"]]))
    i0 = HALF_IN - INT1_CENTRE
    wt, x15 = xec["int1|WT"][i0:i0 + 235], xec["int1|XEC15"][i0:i0 + 235]

    def get_best_site(w, lo=1, hi=226):
        return(max((w[(pos >= p) & (pos <= p + 9)].sum(), p) \
            for p in range(lo, hi + 1)))

    # For each TF...
    for tf in site_tfs + gain_tfs:
        w, x = importance[tf]
        wt_sum, wt_start = get_best_site(w)
        x15_sum, x15_start = get_best_site(x)
        at_site = np.nan
        if tf in site_tfs:
            at_site = x[(pos >= wt_start) & (pos <= wt_start + 9)].sum()
        rows.append(dict(tf=tf, n_models=int(xv.loc[tf, "n_sets"]),
            group="wild-type site" if tf in site_tfs else "gain",
            ko_delta=dependence[tf], wt_best_sum=wt_sum,
            wt_best_start=wt_start, wt_best_seq=wt[wt_start - 1:wt_start + 9],
            xec15_sum_at_wt_site=at_site, xec15_best_sum=x15_sum,
            xec15_best_start=x15_start,
            xec15_best_seq=x15[x15_start - 1:x15_start + 9],
            d_logc_XEC15=xv.loc[tf, "int1_XEC15"]))
        keep = (pos >= 1) & (pos <= 230)
        for k, (name, seq) in enumerate((("wild_type", wt), ("XEC15", x15))):
            for p, b, v in zip(pos[keep], seq[:230], importance[tf][k][keep]):
                lines.append((tf, name, int(p), b, round(float(v), 5)))

    # Write (sites sorted by position in the wild-type intron; gains by
    # size)
    df = pd.DataFrame(rows)
    sites = df[df.group == "wild-type site"].sort_values(["wt_best_start",
        "tf"])
    df = pd.concat([sites, df[df.group == "gain"]]).reset_index(drop=True)
    df.round(4).to_csv(os.path.join(output_dir,
        "sites_wildtype_vs_XEC15.tsv"), sep="\t", index=False)
    lines = pd.DataFrame(lines, columns=["tf", "sequence", "intron_position",
        "base", "importance"])
    order = {tf: i for i, tf in enumerate(df.tf)}
    lines = lines.sort_values("tf", key=lambda x: x.map(order), kind="stable")
    lines.to_csv(os.path.join(output_dir, "per_base_importance.tsv"),
        sep="\t", index=False)
    print(f"sites: {len(site_tfs)} TFs depend on intron 1 positions 11-210")

def summarize_genes(predictions_dir, sequences_dir, output_dir, meta):
    """
    Escape, subject and autosomal genes: per gene and TF, predicted binding
    in the promoter window (logc_tss) and in the intron 1 window (logc_int1),
    and dependence on intron 1 positions 11-210 (ko_delta).
    """

    # Initialize
    accessions, F = [], []
    genes = pd.read_csv(os.path.join(sequences_dir, "genes.tsv"), sep="\t")
    labels = np.load(os.path.join(sequences_dir, "gene_seqs.npz"))["labels"]
    n = len(genes)
    assert len(labels) == 7 * n
    assert all(str(labels[7 * i]).split("|")[0] == genes.gene_id[i] \
        for i in range(n))

    # For each model set...
    genes_dir = os.path.join(predictions_dir, "genes")
    for npy_file in sorted(glob(os.path.join(genes_dir, "ENCSR*.npy"))):
        lc = np.load(npy_file).mean(0).reshape(n, 7)
        accessions.append(os.path.basename(npy_file)[:-4])
        F.append(np.stack([lc[:, 0], lc[:, 1], lc[:, 1] - lc[:, 2:].mean(1)],
            -1))
    F = np.stack(F)  # model sets x genes x 3

    # Median per TF
    tfs_set = np.array([meta.at[a, "tf"] for a in accessions])
    tfs = sorted(set(tfs_set))
    n_sets = np.array([(tfs_set == t).sum() for t in tfs])
    P = np.stack([np.median(F[tfs_set == t], 0) for t in tfs], 1)

    # Write
    np.savez_compressed(os.path.join(output_dir, "features_per_tf.npz"),
        logc_tss=P[..., 0].astype(np.float32),
        logc_int1=P[..., 1].astype(np.float32),
        ko_delta=P[..., 2].astype(np.float32),
        gene_id=np.array(list(genes.gene_id), dtype="U"),
        symbol=np.array(list(genes.symbol), dtype="U"),
        status=np.array(list(genes.status), dtype="U"),
        tf=np.array(tfs, dtype="U"), n_sets=n_sets)
    print(f"genes: {len(accessions)} model sets, {len(tfs)} TFs, {n} genes")

if __name__ == "__main__":
    main()
