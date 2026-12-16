#!/usr/bin/env python

import click
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import os
import pandas as pd

from utils import ROOT_DIR, wilson

# Globals
titles = {
    "SX1": "Predicted transcription factor binding sites in the first 210 bp of RPS4X intron 1, in the wild-type intron and in the shuffled intron of XEC15, and change in predicted binding in each construct relative to the wild-type intron.",
    "SX2A": "Occurrence of the core sequences of the TF binding sites predicted in RPS4X intron 1 in the first 210 bp of intron 1 of other escape genes, subject genes and autosomal genes (either strand).",
    "SX2B": "For each of the 13 TFs, number and percentage of genes in each class in which predicted binding depends on the first 210 bp of intron 1 (reduction of more than 0.1 when positions 11 to 210 are shuffled), with Wilson 95% confidence intervals. Values plotted in Supplementary Fig. SXC.",
    "SX3": "Statistics for each of the 414 TFs, escape (46) against subject (412) genes, for three measures: predicted binding in the promoter window, predicted binding in the intron 1 window, and dependence of predicted binding on intron 1 positions 11 to 210.",
    "SX4A": "ENCODE accessions of the 1,602 BPNet model sets used (414 TFs).",
    "SX4B": "The 1,158 genes scored, with transcript, coordinates (GRCh38), class and sequence composition of the two scored windows.",
    "SX5": "Predicted binding at the RPS4X and KDM5C promoters for each of the 414 TFs: dependence on the upstream fragment and on exon 1 (wild type minus shuffled), and percentile of predicted promoter binding for RPS4X, KDM5C and PGK1.",
}
notes = [
    "All predicted-binding values are natural-log predicted read counts from ENCODE BPNet models (mean of five folds per model set, median over the model sets of a TF). Differences are therefore in natural-log units.",
    "Dependence = prediction for the wild-type sequence minus the mean prediction when the stated segment is replaced by dinucleotide-preserving shuffles (10 shuffles for RPS4X and KDM5C; 5 per gene in the gene comparison).",
    "Importance = mean decrease in predicted binding over the three possible substitutions of a base; a site's summed importance is the sum over its 10 bp.",
    "Positions in RPS4X intron 1 are numbered from the first base of the intron (ENST00000316084; intron 1 = chrX:72,276,235-72,277,192, GRCh38, minus strand).",
    "Change in a construct = predicted binding of the variant minus the wild type, in the 1,000 bp window centred 235 bp into intron 1. 'Follows escape' = change below -0.15 in both XEC15 and XEC8 and above -0.10 in XEC10.",
    "Classes: escape = 'E' or 'Mostly E', subject = 'S' or 'Mostly S' in the consensus calls of Balaton et al. 2015; autosomal = 600 randomly selected autosomal protein-coding genes. 'Other escape genes' excludes RPS4X (45 genes).",
    "AUROC: 0.5 = no difference; above 0.5 = higher in the first-named class. q = Benjamini-Hochberg correction across the 414 TFs. Adjusted values: logistic regression of class on standardized predicted binding with GC content and CpG observed/expected ratio of the window as covariates.",
    "SX5: a TF is taken to depend on a promoter when the dependence on the upstream fragment or on exon 1 exceeds 0.2 (RPS4X: 627 bp upstream and 56 bp exon 1; KDM5C: 348 bp upstream and 683 bp exon 1 of the construct sequence). Percentiles are relative to the 458 escape and subject genes.",
]
measures = {
    "logc_tss": "Predicted binding, promoter window",
    "logc_int1": "Predicted binding, intron 1 window",
    "ko_delta": "Dependence on intron 1 positions 11-210",
}
classes = {
    "E": "escape", "S": "subject", "A": "autosomal",
    "other": "variable or discordant (not used)",
    "PAR": "pseudoautosomal (not used)",
}

CONTEXT_SETTINGS = {
    "help_option_names": ["-h", "--help"],
}

@click.command(context_settings=CONTEXT_SETTINGS)
@click.option(
    "-o", "--output-dir",
    help="Output directory.",
    type=click.Path(resolve_path=True),
    default=os.path.join(ROOT_DIR, "tables"),
    show_default=True,
)
@click.option(
    "--root-dir",
    help="Directory with ./data, ./sequences, ./summary and ./stats.",
    type=click.Path(exists=True, resolve_path=True),
    default=ROOT_DIR,
    show_default=True,
)

def main(**params):
    """
    Makes the supplementary tables (SX1 to SX5; one sheet per table, plus a
    README sheet) from the outputs of scripts 3, 6 and 7.
    """

    # Create output directory
    if not os.path.exists(params["output_dir"]):
        os.makedirs(params["output_dir"])

    # Make tables
    make_tables(params["root_dir"], params["output_dir"])

def make_tables(root_dir, output_dir):

    # Initialize
    tables = {
        "SX1": _get_sites(root_dir),
        "SX2A": _get_core_sequences(root_dir),
        "SX2B": _get_proportions(root_dir),
        "SX3": _get_statistics(root_dir),
        "SX4A": _get_model_sets(root_dir),
        "SX4B": _get_genes(root_dir),
        "SX5": _get_promoters(root_dir),
    }
    wb = Workbook()

    # README
    ws = wb.active
    ws.title = "README"
    ws["A1"] = "Supplementary tables for the sequence analysis " + \
        "(Supplementary Fig. SX)"
    ws["A1"].font = Font(bold=True, size=13)
    r = 3
    for name, df in tables.items():
        ws.cell(r, 1, f"Table {name}").font = Font(bold=True)
        ws.cell(r, 2, titles[name])
        ws.cell(r, 3, f"{len(df)} rows")
        r += 1
    r += 1
    ws.cell(r, 1, "Notes").font = Font(bold=True)
    r += 1
    for note in notes:
        ws.cell(r, 2, note)
        r += 1
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 150
    ws.column_dimensions["C"].width = 12
    for row in ws.iter_rows(min_row=3, max_row=r):
        row[1].alignment = Alignment(wrap_text=True, vertical="top")

    # For each table...
    for name, df in tables.items():
        ws = wb.create_sheet(name)
        ws.cell(1, 1, f"Table {name}. {titles[name]}").font = Font(bold=True)
        for j, col in enumerate(df.columns, 1):
            cell = ws.cell(3, j, col)
            cell.font = Font(bold=True)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.fill = PatternFill("solid", fgColor="E5E7EB")
            width = max(10, min(34, max(len(str(col)) * 0.55,
                df[col].astype(str).str.len().max() + 2)))
            ws.column_dimensions[get_column_letter(j)].width = width
        for i, row in enumerate(df.itertuples(index=False), 4):
            for j, v in enumerate(row, 1):
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    continue
                ws.cell(i, j, v.item() if isinstance(v, np.generic) else v)
        ws.row_dimensions[3].height = 62
        ws.freeze_panes = "B4"

    # Write
    wb.save(os.path.join(output_dir, "Supplementary_Tables_SX1-SX5.xlsx"))
    print({name: df.shape for name, df in tables.items()})

def _get_sites(root_dir):

    # Initialize
    rows = []
    T = pd.read_csv(os.path.join(root_dir, "summary",
        "sites_wildtype_vs_XEC15.tsv"), sep="\t")
    xv = pd.read_csv(os.path.join(root_dir, "summary",
        "xec_variants_per_tf.tsv"), sep="\t").set_index("tf")

    for r in T.itertuples():
        site = r.group == "wild-type site"
        x = xv.loc[r.tf]
        follows = (x.int1_XEC15 < -0.15) and (x.int1_XEC8 < -0.15) and \
            (x.int1_XEC10 > -0.10)
        rows.append({
            "TF": r.tf,
            "Group": "depends on intron 1 positions 11-210 (wild type)" \
                if site else "largest gain in XEC15",
            "ENCODE model sets (n)": int(r.n_models),
            "Dependence on positions 11-210 (wild type minus shuffled)": \
                round(float(r.ko_delta), 3),
            "Wild type: strongest 10-bp site, start": int(r.wt_best_start),
            "Wild type: strongest 10-bp site, end": int(r.wt_best_start) + 9,
            "Wild type: site sequence": r.wt_best_seq,
            "Wild type: summed importance of the site": \
                round(r.wt_best_sum, 3),
            "XEC15: summed importance at the wild-type site": \
                round(r.xec15_sum_at_wt_site, 3) if site else None,
            "XEC15: strongest 10-bp site, start": int(r.xec15_best_start),
            "XEC15: strongest 10-bp site, end": int(r.xec15_best_start) + 9,
            "XEC15: site sequence": r.xec15_best_seq,
            "XEC15: summed importance of the site": \
                round(r.xec15_best_sum, 3),
            "Change in XEC15 (11-208 shuffled)": round(x.int1_XEC15, 3),
            "Change in XEC16 (209-470 shuffled)": round(x.int1_XEC16, 3),
            "Change in XEC10 (471-948 shuffled)": round(x.int1_XEC10, 3),
            "Change in XEC8 (11-948 shuffled)": round(x.int1_XEC8, 3),
            "Follows escape": "yes" if follows else "no",
        })

    return(pd.DataFrame(rows))

def _get_core_sequences(root_dir):

    # Initialize
    rows = []
    df = pd.read_csv(os.path.join(root_dir, "stats",
        "site_core_recurrence.tsv"), sep="\t", keep_default_na=False)

    for r in df.itertuples():
        rows.append({
            "Core sequence": r.core,
            "Positions in RPS4X intron 1": r.positions_in_RPS4X_intron1,
            "TF models reading the site in RPS4X": r.tf_models or None,
            f"Other escape genes with the sequence (of {r.E_n})": r.E_k,
            f"Subject genes with the sequence (of {r.S_n})": r.S_k,
            f"Autosomal genes with the sequence (of {r.A_n})": r.A_k,
            "Other escape genes (%)": round(100 * r.E_k / r.E_n, 1),
            "Subject genes (%)": round(100 * r.S_k / r.S_n, 1),
            "Autosomal genes (%)": round(100 * r.A_k / r.A_n, 1),
            "Fisher exact p, escape vs subject (two-sided, uncorrected)": \
                round(r.fisher_p_E_vs_S, 4),
            "Escape genes with the sequence": r.E_genes or None,
        })

    return(pd.DataFrame(rows))

def _get_proportions(root_dir):

    # Initialize
    rows = []
    genes = pd.read_csv(os.path.join(root_dir, "sequences", "genes.tsv"),
        sep="\t")
    n = genes.status.value_counts()
    n = {"E": int(n["E"]) - 1, "S": int(n["S"]), "A": int(n["A"])}
    df = pd.read_csv(os.path.join(root_dir, "stats",
        "site_tf_dependence_by_class.tsv"), sep="\t")

    for r in df.sort_values("E_pct", ascending=False,
        kind="stable").itertuples():
        row = {"TF": r.tf, "ENCODE model sets (n)": int(r.n)}
        for c, name in (("E", "Other escape genes"), ("S", "Subject genes"),
            ("A", "Autosomal genes")):
            k = getattr(r, f"{c}_k")
            row[f"{name}: n with dependence > 0.1"] = int(k)
            row[f"{name}: n genes"] = n[c]
            row[f"{name}: %"] = round(100 * k / n[c], 1)
            lo, hi = wilson(k, n[c])
            row[f"{name}: 95% CI low"] = round(lo, 1)
            row[f"{name}: 95% CI high"] = round(hi, 1)
        row["Fisher exact p, escape vs subject (two-sided, uncorrected)"] = \
            round(r.fisher_p_E_vs_S, 4)
        rows.append(row)

    return(pd.DataFrame(rows))

def _get_statistics(root_dir):

    df = pd.read_csv(os.path.join(root_dir, "stats", "stats_per_tf.tsv"),
        sep="\t")
    df["feature"] = df.feature.map(measures)

    return(df.rename(columns={
        "feature": "Measure",
        "tf": "TF",
        "n_sets": "ENCODE model sets (n)",
        "auroc_E_vs_S": "AUROC, escape vs subject",
        "mw_p": "Mann-Whitney p (two-sided)",
        "mw_q": "q (Benjamini-Hochberg, 414 TFs)",
        "adj_coef": "Adjusted for GC and CpG o/e: coefficient",
        "adj_p": "Adjusted for GC and CpG o/e: p",
        "adj_q": "Adjusted for GC and CpG o/e: q",
        "auroc_E_vs_A": "AUROC, escape vs autosomal",
        "auroc_S_vs_A": "AUROC, subject vs autosomal",
        "median_E": "Median, escape genes",
        "median_S": "Median, subject genes",
        "median_A": "Median, autosomal genes",
        "spearman_feature_vs_gc": \
            "Spearman correlation with GC content of the window",
    }))

def _get_model_sets(root_dir):

    df = pd.read_csv(os.path.join(root_dir, "data", "model_sets.tsv"),
        sep="\t")
    df = df[["tf", "annotation", "experiment", "biosample", "models_file"]]
    df = df.rename(columns={
        "tf": "TF",
        "annotation": "ENCODE annotation (BPNet model set)",
        "experiment": "ENCODE ChIP-seq experiment",
        "biosample": "Biosample",
        "models_file": "ENCODE models file",
    })

    return(df.sort_values(["TF", "ENCODE annotation (BPNet model set)"]))

def _get_genes(root_dir):

    df = pd.read_csv(os.path.join(root_dir, "sequences", "genes.tsv"),
        sep="\t")
    df["class"] = df.status.map(classes)
    df = df[["symbol", "gene_id", "transcript_id", "source", "chrom",
        "strand", "tss", "exon1_len", "intron1_len", "class", "balaton_call",
        "table_gene", "gc_tss", "cpg_oe_tss", "gc_int1", "cpg_oe_int1"]]

    return(df.rename(columns={
        "symbol": "Gene",
        "gene_id": "Ensembl gene",
        "transcript_id": "Transcript",
        "source": "Transcript choice",
        "chrom": "Chromosome",
        "strand": "Strand",
        "tss": "TSS (GRCh38)",
        "exon1_len": "Exon 1 length (bp)",
        "intron1_len": "Intron 1 length (bp)",
        "class": "Class in this study",
        "balaton_call": "Balaton et al. 2015 consensus call",
        "table_gene": "Gene symbol in Balaton et al. 2015",
        "gc_tss": "GC content, promoter window",
        "cpg_oe_tss": "CpG o/e, promoter window",
        "gc_int1": "GC content, intron 1 window",
        "cpg_oe_int1": "CpG o/e, intron 1 window",
    }))

def _get_promoters(root_dir):

    df = pd.read_csv(os.path.join(root_dir, "stats",
        "promoter_dependence.tsv"), sep="\t")
    for gene in ("RPS4X", "KDM5C"):
        col = f"depends_on_{gene}_promoter"
        df[col] = np.where(df[col], "yes", "no")
        for segment in ("upstream", "exon1"):
            df[f"{gene}_{segment}"] = df[f"{gene}_{segment}"].round(3)
    df = df[["tf", "n_sets", "RPS4X_upstream", "RPS4X_exon1",
        "KDM5C_upstream", "KDM5C_exon1", "depends_on_RPS4X_promoter",
        "depends_on_KDM5C_promoter", "RPS4X_promoter_pct",
        "KDM5C_promoter_pct", "PGK1_promoter_pct"]]

    return(df.rename(columns={
        "tf": "TF",
        "n_sets": "ENCODE model sets (n)",
        "RPS4X_upstream": "RPS4X: dependence on the upstream fragment",
        "RPS4X_exon1": "RPS4X: dependence on exon 1",
        "KDM5C_upstream": "KDM5C: dependence on the upstream fragment",
        "KDM5C_exon1": "KDM5C: dependence on exon 1",
        "depends_on_RPS4X_promoter": "Depends on the RPS4X promoter (> 0.2)",
        "depends_on_KDM5C_promoter": "Depends on the KDM5C promoter (> 0.2)",
        "RPS4X_promoter_pct": "RPS4X: predicted promoter binding, " + \
            "percentile among the 458 escape and subject genes",
        "KDM5C_promoter_pct": "KDM5C: predicted promoter binding, percentile",
        "PGK1_promoter_pct": "PGK1: predicted promoter binding, percentile",
    }))

if __name__ == "__main__":
    main()
