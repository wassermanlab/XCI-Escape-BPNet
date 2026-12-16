#!/usr/bin/env python

import click
import json
import numpy as np
import os
import pandas as pd

from utils import (ROOT_DIR, HALF_IN, HALF_OUT, INT1_CENTRE, Fasta,
    dinuc_shuffle, gc_cpg, get_sense_sequence, get_window, parse_gtf,
    read_fasta)

# Globals
flank = 2500
# tss = TSS (Ensembl canonical) on which the "tss" window is centred;
# seg_tss = TSS used to delimit the promoter fragment of the constructs;
# up_len, exon1_len = lengths of that fragment and of exon 1 from seg_tss
loci = {
    "hRPS4X": dict(species="human", assembly="GRCh38", chrom="X", strand=-1,
        tss=72277248, seg_tss=72277248, up_len=627, exon1_len=56),
    "mRps4x": dict(species="mouse", assembly="GRCm39", chrom="X", strand=-1,
        tss=101233014, seg_tss=101233014, up_len=191, exon1_len=111),
    "hKDM5C": dict(species="human", assembly="GRCh38", chrom="X", strand=-1,
        tss=53225207, seg_tss=53225422, up_len=348, exon1_len=683),
    "mKdm5c": dict(species="mouse", assembly="GRCm39", chrom="X", strand=1,
        tss=151016016, seg_tss=151016016, up_len=451, exon1_len=691),
}
# Positions of RPS4X intron 1 (1-based, inclusive) shuffled in each construct
constructs = {
    "XEC15": (11, 208),
    "XEC16": (209, 470),
    "XEC10": (471, 948),
    "XEC8": (11, 948),
}
# Consensus call of Balaton et al. 2015 -> class
classes = {
    "E": "E", "Mostly E": "E", "S": "S", "Mostly S": "S", "VE": "other",
    "Mostly VE": "other", "Discordant": "other", "PAR": "PAR",
    "No call": "no_call", "": "no_call",
}
n_shuffles = 5     # shuffles of intron 1 positions 11-210 per gene
n_autosomal = 600  # autosomal genes

CONTEXT_SETTINGS = {
    "help_option_names": ["-h", "--help"],
}

@click.command(context_settings=CONTEXT_SETTINGS)
@click.option(
    "-d", "--data-dir",
    help="Data directory.",
    type=click.Path(exists=True, resolve_path=True),
    default=os.path.join(ROOT_DIR, "data"),
    show_default=True,
)
@click.option(
    "-o", "--output-dir",
    help="Output directory.",
    type=click.Path(resolve_path=True),
    default=os.path.join(ROOT_DIR, "sequences"),
    show_default=True,
)
@click.option(
    "--fasta-file",
    help="Genome (GRCh38), faidx-indexed.  [default: DATA_DIR/GRCh38.fa]",
    type=click.Path(exists=True, resolve_path=True),
)
@click.option(
    "--gtf-file",
    help="GENCODE v50 annotation.  [default: DATA_DIR/gencode.v50.annotation.gtf.gz]",
    type=click.Path(exists=True, resolve_path=True),
)

def main(**params):
    """
    Builds the sequences to score with the BPNet models: (1) the RPS4X and
    KDM5C loci, (2) the intron 1 shuffle variants of the constructs, and
    (3) the promoter and intron 1 windows of escape, subject and autosomal
    genes.
    """

    # Initialize
    data_dir = params["data_dir"]
    output_dir = params["output_dir"]
    fasta_file = params["fasta_file"]
    if fasta_file is None:
        fasta_file = os.path.join(data_dir, "GRCh38.fa")
    gtf_file = params["gtf_file"]
    if gtf_file is None:
        gtf_file = os.path.join(data_dir, "gencode.v50.annotation.gtf.gz")

    # Create output directory
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Get loci
    get_loci(data_dir, output_dir)

    # Get construct variants
    get_construct_variants(data_dir, output_dir)

    # Get XCI status
    get_xci_status(data_dir, output_dir)

    # Get genes
    get_genes(data_dir, output_dir, fasta_file, gtf_file)

def get_loci(data_dir, output_dir):
    """
    Writes loci.json: for each locus, the gene-sense reference sequence, the
    segments (promoter fragment, exon 1, three pieces of intron 1) and the two
    scored windows, as indices in that sequence. The sequences of the
    constructs (./data/constructs.fa) are checked against the reference.
    """

    # Initialize
    out = {}
    con = read_fasta(os.path.join(data_dir, "constructs.fa"))

    # For each locus...
    for name, L in loci.items():

        # Sense offsets (from seg_tss) of the sequence start/end and of the
        # first base of intron 1
        lo = -L["up_len"] - flank
        i0_off = L["exon1_len"]
        hi = i0_off + 730 + flank
        genomic = lambda off: L["seg_tss"] + L["strand"] * off
        a, b = sorted([genomic(lo), genomic(hi - 1)])

        # Get sequence
        with open(os.path.join(data_dir, "loci", f"{name}.json")) as handle:
            seq = json.load(handle)["seq"].upper()
        assert len(seq) == b - a + 1, (name, len(seq), a, b)

        # Sense offset -> index in sequence
        idx = lambda off: off - lo
        t, i0 = idx(0), idx(i0_off)
        tss_idx = idx(L["strand"] * (L["tss"] - L["seg_tss"]))
        segments = {
            "upstream": [idx(-L["up_len"]), t],
            "exon1": [t, i0],
            "int1_001_210": [i0, i0 + 210],
            "int1_211_470": [i0 + 210, i0 + 470],
            "int1_471_730": [i0 + 470, i0 + 730],
        }
        out[name] = dict(species=L["species"], assembly=L["assembly"],
            chrom="chr" + L["chrom"], strand=L["strand"], genomic_start=a,
            genomic_end=b, seq=seq, tss_idx=tss_idx, seg_tss_idx=t,
            intron1_idx=i0, segments=segments,
            windows={"tss": tss_idx, "int1": i0 + INT1_CENTRE}, variants={})

    # Human RPS4X: wild-type construct = reference; XEC8 (intron 1 positions
    # 11-948 shuffled) as a variant
    L = out["hRPS4X"]
    s0 = L["segments"]["upstream"][0]
    wt, x8 = con["hRPS4X_WT_doc_1641"], con["hRPS4X_XEC8_doc_1641"]
    assert L["seq"][s0:s0 + 1641] == wt
    assert wt[:693] == x8[:693] and wt[1631:] == x8[1631:]
    L["variants"]["XEC8"] = dict(start=s0 + 693, seq=x8[693:1631],
        note="intron shuffle, intron positions 11-948")

    # Human KDM5C: the mini-promoter construct differs from the reference at
    # the two mutated ATGs only
    L = out["hKDM5C"]
    s0 = L["segments"]["upstream"][0]
    mp = con["hKDM5C_miniP_doc_2656"]
    assert sum(x != y for x, y in zip(L["seq"][s0:s0 + 2656], mp)) == 4
    L["variants"]["ATGmut"] = dict(start=s0, seq=mp,
        note="miniP construct: ATG>TAG at construct positions 824-825 " + \
            "and 882-883")

    # Mouse loci (scored, but not used in the paper)
    L = out["mKdm5c"]
    s0 = L["segments"]["upstream"][0]
    assert L["seq"][s0:s0 + 2845] == con["mKdm5c_doc_2845"]
    L = out["mRps4x"]
    s0 = L["segments"]["upstream"][0]
    md = con["mRps4x_doc_1230"]
    assert L["seq"][s0:s0 + 1228] == md[:193] + md[195:]

    # Intron 1 starts with a splice donor
    for name, L in out.items():
        i0 = L["intron1_idx"]
        assert L["seq"][i0:i0 + 2] == "GT", name

    # Write
    with open(os.path.join(output_dir, "loci.json"), "w") as handle:
        json.dump(out, handle)

def get_construct_variants(data_dir, output_dir):
    """
    Writes xec_seqs.npz: wild type and the four intron 1 shuffle variants
    (XEC15, XEC16, XEC10 and XEC8) of human RPS4X, in the genomic sequence
    context, for the "int1" and "tss" windows.

    All four constructs carry pieces of the same shuffled intron: the
    shuffled sequence of each is taken from XEC8.
    """

    # Initialize
    seqs, labels = [], []
    con = read_fasta(os.path.join(data_dir, "constructs.fa"))
    with open(os.path.join(output_dir, "loci.json")) as handle:
        L = json.load(handle)["hRPS4X"]
    seq, i0 = L["seq"], L["intron1_idx"]

    # Wild-type and shuffled intron 1 (958 bp)
    wt = con["hRPS4X_WT_doc_1641"][683:]
    x8 = con["hRPS4X_XEC8_doc_1641"][683:]
    assert len(wt) == len(x8) == 958 and set(wt + x8) <= set("ACGT")
    assert wt[:10] == x8[:10] and wt[948:] == x8[948:]
    assert seq[i0:i0 + 958] == wt

    # For each construct...
    variants = {"WT": seq}
    for name, (a, b) in constructs.items():
        intron = wt[:a - 1] + x8[a - 1:b] + wt[b:]
        assert len(intron) == 958
        variants[name] = seq[:i0] + intron + seq[i0 + 958:]
        print(f"{name}: intron 1 positions {a}-{b}; bases differing from "
            f"the wild type: {sum(x != y for x, y in zip(intron, wt))}")

    # For each window...
    for window in ("int1", "tss"):
        for name, s in variants.items():
            seqs.append(get_window(s, L["windows"][window]))
            labels.append(f"{window}|{name}")

    # Write
    np.savez(os.path.join(output_dir, "xec_seqs.npz"), seqs=np.array(seqs),
        labels=np.array(labels))

def get_xci_status(data_dir, output_dir):
    """
    Writes xci_status.tsv: the consensus XCI status call of each gene from
    Additional file 1 of Balaton et al. 2015 (sheet "List"), and its class:
    E (E, Mostly E), S (S, Mostly S), other (VE, Mostly VE, Discordant), PAR
    or no_call.
    """

    # Get table
    xlsx_file = os.path.join(data_dir, "balaton2015_additional_file_1.xlsx")
    df = pd.read_excel(xlsx_file, sheet_name="List")
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    call = df["Balaton consensus calls"].astype(str).str.strip()
    call = call.replace({"nan": ""})
    df = pd.DataFrame({
        "gene": df["Gene Name"],
        "balaton_consensus_call": call.replace({"": "No call"}),
        "class_suggested": call.map(classes),
        "transcript_type": df["Transcript Type"],
        "hg19_start": df["Transcript Start"].astype("Int64"),
        "hg19_end": df["Transcript Stop"].astype("Int64"),
        "alternate_gene_names": df["alternate gene names"],
    })

    # The table has a row that marks the centromere
    df = df[df.gene != "Centromere"]

    # Write
    df.to_csv(os.path.join(output_dir, "xci_status.tsv"), sep="\t",
        index=False)

def get_genes(data_dir, output_dir, fasta_file, gtf_file):
    """
    Writes genes.tsv and gene_seqs.npz.

    X-linked genes: protein-coding chrX genes (GENCODE; MANE Select, else
    Ensembl canonical transcript) with >= 2 exons and an XCI status call.
    Autosomal genes: 600 protein-coding genes with >= 2 exons, at random.

    For each gene, seven 2,114-bp sequences (gene sense): the window centred
    on the TSS, the window centred 235 bp into intron 1, and five copies of
    the latter with positions 11-210 of intron 1 dinucleotide-shuffled.
    """

    # Initialize
    rows, unmatched, seqs, labels, extra = [], [], [], [], []
    prev, alias = {}, {}

    # Get transcripts (cached; parsing the GTF takes a few minutes)
    json_file = os.path.join(output_dir, "transcripts.json")
    if not os.path.exists(json_file):
        with open(json_file, "w") as handle:
            json.dump(parse_gtf(gtf_file), handle)
    with open(json_file) as handle:
        G = pd.DataFrame(json.load(handle))

    # Get XCI status calls
    T = pd.read_csv(os.path.join(output_dir, "xci_status.tsv"), sep="\t")
    T["status"] = T.class_suggested.where(T.class_suggested != "no_call")
    T = T[T.status.notna()]

    # chrX genes by symbol
    X = G[G.chrom == "chrX"]
    sym = {s: i for i, s in zip(X.index, X.symbol)}
    assert len(sym) == len(X), "duplicate chrX symbols"

    # Symbols of 2015 -> current symbols, through the HGNC previous symbols
    # and aliases (chrX genes only)
    H = pd.read_csv(os.path.join(data_dir, "hgnc_complete_set.txt"),
        sep="\t", dtype=str,
        usecols=["symbol", "prev_symbol", "alias_symbol", "location"])
    H = H[H.symbol.isin(sym)]
    for _, h in H.iterrows():
        for col, d in (("prev_symbol", prev), ("alias_symbol", alias)):
            if isinstance(h[col], str):
                for x in h[col].split("|"):
                    d.setdefault(x.strip().upper(), set()).add(h.symbol)

    # For each gene with an XCI status call...
    for _, t in T.iterrows():

        # Match by symbol, else by the table's alternate names, else by HGNC
        # previous symbol, else by HGNC alias (unique hits only)
        hit, via = sym.get(t.gene), "symbol"
        if hit is None and isinstance(t.alternate_gene_names, str):
            alts = [x.strip() for x in t.alternate_gene_names.split(",") \
                if x.strip() in sym]
            if len(alts) == 1:
                hit, via = sym[alts[0]], "alternate_name"
        for d, name in ((prev, "hgnc_prev_symbol"), (alias, "hgnc_alias")):
            c = d.get(str(t.gene).upper(), set())
            if hit is None and len(c) == 1:
                hit, via = sym[next(iter(c))], name
        if hit is None:
            unmatched.append((t.gene, t.status, t.transcript_type))
            continue
        rows.append((hit, t.status, t.balaton_consensus_call, t.gene, via))

    # If two rows of the table match the same gene, keep the direct symbol
    # match
    m = pd.DataFrame(rows, columns=["idx", "status", "balaton_call",
        "table_gene", "matched_via"])
    m["rank"] = m.matched_via.map({"symbol": 0, "hgnc_prev_symbol": 1,
        "alternate_name": 2, "hgnc_alias": 3})
    m = m.sort_values("rank", kind="stable").drop_duplicates("idx")
    m = m.sort_index()
    print("genes matched:", len(m), m.matched_via.value_counts().to_dict())
    unmatched = pd.DataFrame(unmatched, columns=["gene", "status",
        "transcript_type"])
    unmatched.to_csv(os.path.join(output_dir, "xci_status_unmatched.tsv"),
        sep="\t", index=False)

    # X-linked genes
    Xs = X.loc[m.idx].assign(status=m.status.values,
        balaton_call=m.balaton_call.values, table_gene=m.table_gene.values,
        matched_via=m.matched_via.values)
    Xs = Xs[Xs.n_exons >= 2]

    # Autosomal genes
    A = G[(G.chrom != "chrX") & (G.n_exons >= 2)].sort_values("gene_id")
    rng = np.random.default_rng(1)
    A = A.iloc[np.sort(rng.choice(len(A), n_autosomal, replace=False))]
    A = A.assign(status="A", balaton_call="", table_gene="", matched_via="")
    genes = pd.concat([Xs, A]).reset_index(drop=True)

    # For each gene...
    fasta = Fasta(fasta_file)
    for gi, g in genes.iterrows():

        # Windows (i0 = sense offset of the first base of intron 1)
        i0 = g.exon1_len
        tss_w = get_sense_sequence(fasta, g.chrom, g.strand, g.tss, -HALF_IN,
            HALF_IN)
        c = i0 + INT1_CENTRE
        int_w = get_sense_sequence(fasta, g.chrom, g.strand, g.tss,
            c - HALF_IN, c + HALF_IN)

        # Shuffles of intron 1 positions 11-210
        k0 = HALF_IN - INT1_CENTRE + 10
        k1 = HALF_IN - INT1_CENTRE + 210
        shuffles = []
        for r in range(n_shuffles):
            rng = np.random.default_rng([20261117, gi, r])
            shuffles.append(int_w[:k0] + dinuc_shuffle(int_w[k0:k1], rng) + \
                int_w[k1:])

        seqs += [tss_w, int_w] + shuffles
        labels += [f"{g.gene_id}|{k}" for k in ["tss", "int1"] + \
            [f"ko{r}" for r in range(n_shuffles)]]

        # GC content and CpG o/e of the central 1,000 bp of each window
        o = HALF_IN - HALF_OUT
        gc_tss, cpg_tss = gc_cpg(tss_w[o:o + 2 * HALF_OUT])
        gc_int1, cpg_int1 = gc_cpg(int_w[o:o + 2 * HALF_OUT])
        donor = int_w[HALF_IN - INT1_CENTRE:HALF_IN - INT1_CENTRE + 2]
        extra.append(dict(gc_tss=gc_tss, cpg_oe_tss=cpg_tss,
            gc_int1=gc_int1, cpg_oe_int1=cpg_int1, donor=donor,
            n_N=tss_w.count("N") + int_w.count("N"),
            short_intron1=int(g.intron1_len < 470)))

    # Write
    genes = pd.concat([genes, pd.DataFrame(extra)], axis=1)
    cols = ["gene_id", "symbol", "chrom", "strand", "tss", "exon1_len",
        "intron1_len", "status", "balaton_call", "short_intron1", "gc_tss",
        "cpg_oe_tss", "gc_int1", "cpg_oe_int1", "transcript_id", "source",
        "n_exons", "donor", "n_N", "table_gene", "matched_via"]
    genes[cols].to_csv(os.path.join(output_dir, "genes.tsv"), sep="\t",
        index=False, float_format="%.4f")
    np.savez_compressed(os.path.join(output_dir, "gene_seqs.npz"),
        seqs=np.array(seqs), labels=np.array(labels))
    print("genes:", genes.status.value_counts().to_dict(), "| sequences:",
        len(seqs))

if __name__ == "__main__":
    main()
