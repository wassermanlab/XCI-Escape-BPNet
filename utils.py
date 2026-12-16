"""
Functions shared by the numbered scripts: sequence handling, BPNet model
loading/prediction, and small statistics helpers.
"""

import gzip
import json
import os
import re
import shutil
import tarfile
import tempfile

import numpy as np

# Globals
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
IN_LEN, OUT_LEN = 2114, 1000   # BPNet input / output window (bp)
HALF_IN, HALF_OUT = IN_LEN // 2, OUT_LEN // 2
N_FOLDS = 5                    # models (cross-validation folds) per model set
INT1_CENTRE = 235              # "int1" window = centred 235 bp into intron 1
ALPHABET = b"ACGT"
COMP = str.maketrans("ACGTN", "TGCAN")

#-------------#
# Sequences   #
#-------------#

def read_fasta(fasta_file):
    """
    Returns a {dict} of name -> sequence (upper case). A header is a line
    whose FIRST character is ">" (two headers of constructs.fa contain a
    second ">").
    """

    # Initialize
    seqs, name = {}, None

    with open(fasta_file) as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith(">"):
                name = line[1:].split()[0]
                seqs[name] = []
            elif line.strip():
                seqs[name].append(line.strip().upper())

    return({k: "".join(v) for k, v in seqs.items()})

def revcomp(seq):
    return(seq.translate(COMP)[::-1])

def onehot(seqs):
    """
    List of equal-length ACGT strings -> float32 array (N, L, 4).
    Non-ACGT characters are encoded as zeros.
    """

    arr = np.frombuffer("".join(seqs).encode(), dtype=np.uint8)
    arr = arr.reshape(len(seqs), -1)
    x = np.zeros(arr.shape + (4,), dtype=np.float32)
    for k, c in enumerate(ALPHABET):
        x[..., k] = arr == c

    return(x)

def dinuc_shuffle(seq, rng):
    """
    Shuffles a sequence preserving its exact dinucleotide counts
    (Euler-path method). `rng` is a {numpy.random.Generator}.
    """

    arr = np.frombuffer(seq.encode(), dtype=np.uint8)
    chars, tokens = np.unique(arr, return_inverse=True)

    # For each character, the (shuffled) positions that follow it
    nxt = []
    for t in range(len(chars)):
        inds = np.where(tokens[:-1] == t)[0] + 1
        if len(inds) > 1:
            order = np.arange(len(inds))
            order[:-1] = rng.permutation(len(inds) - 1)
            inds = inds[order]
        nxt.append(inds)

    # Walk the path
    counters = [0] * len(chars)
    res = np.empty_like(tokens)
    ind = 0
    res[0] = tokens[0]
    for j in range(1, len(tokens)):
        t = tokens[ind]
        ind = nxt[t][counters[t]]
        counters[t] += 1
        res[j] = tokens[ind]

    return(chars[res].tobytes().decode())

def get_window(seq, centre):
    """
    2,114-bp model input centred on index `centre` of `seq`.
    """

    s = seq[centre - HALF_IN:centre + HALF_IN]
    assert len(s) == IN_LEN, (len(s), centre)

    return(s)

def gc_cpg(seq):
    """
    Returns the GC content and the CpG observed/expected ratio
    (Gardiner-Garden and Frommer, 1987) of a sequence.
    """

    n, c, g, cg = len(seq), seq.count("C"), seq.count("G"), seq.count("CG")

    return((c + g) / n, (cg * n / (c * g) if c and g else float("nan")))

#-------------#
# Loci        #
#-------------#

def load_loci(json_file=None):
    if json_file is None:
        json_file = os.path.join(ROOT_DIR, "sequences", "loci.json")
    with open(json_file) as handle:
        return(json.load(handle))

def shuffle_range(segment, start, end):
    """
    Region shuffled for a segment; for the first 210 bp of intron 1, the
    first 10 intronic bp (splice donor) are kept.
    """

    return((start + 10, end) if segment == "int1_001_210" else (start, end))

def get_locus_sequences(loci, n_shuffles=10, n_background=50):
    """
    Deterministic list of (metadata {dict}, 2,114-bp sequence) for each locus
    and window: wild type ("wt"), construct variants ("variant"), segment
    shuffles ("ko"; `n_shuffles` per segment) and shuffles of the whole
    window ("bg"; `n_background` per window).

    The random seeds depend on the order of the loci in loci.json and on the
    segment coordinates: do not change either if the published numbers are
    to be reproduced.
    """

    # Initialize
    items = []

    # For each locus...
    for li, (locus, L) in enumerate(loci.items()):

        seq = L["seq"]

        # For each window...
        for window, c in L["windows"].items():

            # Wild type
            meta = dict(locus=locus, window=window, kind="wt", detail="",
                rep=0)
            items.append((meta, get_window(seq, c)))

            # Construct variants
            for variant, V in L.get("variants", {}).items():
                s = seq[:V["start"]] + V["seq"] + \
                    seq[V["start"] + len(V["seq"]):]
                meta = dict(locus=locus, window=window, kind="variant",
                    detail=variant, rep=0)
                items.append((meta, get_window(s, c)))

            # Segment shuffles
            for segment, (a, b) in L["segments"].items():
                a2, b2 = shuffle_range(segment, a, b)
                for r in range(n_shuffles):
                    rng = np.random.default_rng([li, a2, b2, r])
                    s = seq[:a2] + dinuc_shuffle(seq[a2:b2], rng) + seq[b2:]
                    meta = dict(locus=locus, window=window, kind="ko",
                        detail=segment, rep=r)
                    items.append((meta, get_window(s, c)))

            # Background (whole-window shuffles)
            w = get_window(seq, c)
            for r in range(n_background):
                rng = np.random.default_rng([li, c, 7, r])
                meta = dict(locus=locus, window=window, kind="bg",
                    detail="", rep=r)
                items.append((meta, dinuc_shuffle(w, rng)))

    return(items)

def get_ism_sequences(seq, positions=None):
    """
    All single-base substitutions of a 2,114-bp sequence at `positions`
    (indices in the sequence; default = the central 1,000 bp).
    Returns a uint8 array (3 x n positions, 2114, 4), ordered by position,
    and the substituted position and base (0-3 = ACGT) of each row.
    """

    if positions is None:
        positions = np.arange(HALF_IN - HALF_OUT, HALF_IN + HALF_OUT)
    ref = onehot([seq])[0]
    ref_idx = ref.argmax(-1)
    pos = np.repeat(positions, 3)
    alt = np.concatenate(
        [[k for k in range(4) if k != ref_idx[p]] for p in positions]
    )
    x = np.repeat(ref[None], len(pos), 0)
    x[np.arange(len(pos)), pos] = 0
    x[np.arange(len(pos)), pos, alt] = 1

    return(x.astype(np.uint8), pos, alt)

#-------------#
# Genome      #
#-------------#

class Fasta:
    """
    Minimal reader of a faidx-indexed FASTA file.
    """

    def __init__(self, fasta_file):
        self.handle = open(fasta_file, "rb")
        self.index = {}
        with open(fasta_file + ".fai") as handle:
            for line in handle:
                name, length, offset, lbases, lwidth = line.split("\t")[:5]
                self.index[name] = (int(length), int(offset), int(lbases),
                    int(lwidth))

    def fetch(self, chrom, start, end):
        """
        0-based, half-open, plus strand, upper case.
        """

        length, offset, lb, lw = self.index[chrom]
        assert 0 <= start < end <= length, (chrom, start, end)
        a = offset + start // lb * lw + start % lb
        b = offset + (end - 1) // lb * lw + (end - 1) % lb + 1
        self.handle.seek(a)
        s = self.handle.read(b - a).replace(b"\n", b"").decode().upper()
        assert len(s) == end - start

        return(s)

def get_sense_sequence(fasta, chrom, strand, anchor, lo, hi):
    """
    Gene-sense sequence for the sense offsets [lo, hi) relative to the
    1-based genomic position `anchor` (e.g. the TSS).
    """

    if strand == 1:
        return(fasta.fetch(chrom, anchor - 1 + lo, anchor - 1 + hi))

    return(revcomp(fasta.fetch(chrom, anchor - hi, anchor - lo)))

def parse_gtf(gtf_file):
    """
    Returns one record per protein-coding gene on chr1-22 and chrX, with the
    chosen transcript (MANE Select, else Ensembl canonical), its TSS, and the
    lengths of exon 1 and intron 1.
    """

    # Initialize
    transcripts, exons, genes = {}, {}, {}
    get = lambda s, k: (re.search(k + r' "([^"]+)"', s) or [None, None])[1]

    with gzip.open(gtf_file, "rt") as handle:
        for line in handle:
            if line[0] == "#":
                continue
            f = line.rstrip("\n").split("\t")
            if f[2] not in ("transcript", "exon"):
                continue
            if 'gene_type "protein_coding"' not in f[8]:
                continue
            if not re.fullmatch(r"chr(\d+|X)", f[0]):
                continue
            tid = get(f[8], "transcript_id")
            if f[2] == "transcript":
                tags = set(re.findall(r'tag "([^"]+)"', f[8]))
                if not ({"MANE_Select", "Ensembl_canonical"} & tags):
                    continue
                source = "Ensembl_canonical"
                if "MANE_Select" in tags:
                    source = "MANE_Select"
                transcripts[tid] = dict(gene_id=get(f[8], "gene_id"),
                    symbol=get(f[8], "gene_name"), chrom=f[0],
                    strand=1 if f[6] == "+" else -1, transcript_id=tid,
                    transcript_type=get(f[8], "transcript_type"),
                    source=source)
            elif tid in transcripts:
                exons.setdefault(tid, []).append((int(f[3]), int(f[4])))

    # For each transcript...
    for tid, t in transcripts.items():
        g = genes.get(t["gene_id"])
        if g is None or (t["source"] == "MANE_Select" and \
            g["source"] != "MANE_Select"):
            ex = sorted(exons[tid], reverse=(t["strand"] == -1))
            t = dict(t, n_exons=len(ex))
            t["tss"] = ex[0][0] if t["strand"] == 1 else ex[0][1]
            t["exon1_len"] = ex[0][1] - ex[0][0] + 1
            t["intron1_len"] = 0
            if len(ex) > 1:
                if t["strand"] == 1:
                    t["intron1_len"] = ex[1][0] - ex[0][1] - 1
                else:
                    t["intron1_len"] = ex[0][0] - ex[1][1] - 1
            genes[t["gene_id"]] = t

    return(list(genes.values()))

#-------------#
# Models      #
#-------------#

def load_model_sets(shard=0, nshards=1, tfs=None):
    """
    Returns the rows of data/model_sets.tsv (one per ENCODE BPNet model set),
    sorted by accession; optionally one shard of them, or those of some TFs.
    """

    import csv

    with open(os.path.join(ROOT_DIR, "data", "model_sets.tsv")) as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if tfs is not None:
        rows = [r for r in rows if r["tf"] in tfs]

    return(sorted(rows, key=lambda r: r["annotation"])[shard::nshards])

def init_tensorflow():
    """
    The ENCODE SavedModels were written with Keras 2: TensorFlow >= 2.16 only
    loads them with tf-keras installed and TF_USE_LEGACY_KERAS=1.
    """

    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    import tf_keras  # noqa: F401 (registers the Keras-2 objects)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    print("tensorflow", tf.__version__, "| GPUs:",
        len(tf.config.list_physical_devices("GPU")), flush=True)

    return(tf)

def iter_folds(tf, models_dir, accession, dummy_dir):
    """
    Yields (fold, serving signature) for the five models of a model set.
    """

    tmp = tempfile.mkdtemp(prefix=accession + "_", dir=dummy_dir)
    try:
        for fold in range(N_FOLDS):
            fold_dir = os.path.join(tmp, str(fold))
            tar_file = os.path.join(models_dir, accession, f"fold_{fold}.tar")
            with tarfile.open(tar_file) as tar:
                tar.extractall(fold_dir)
            model = tf.saved_model.load(
                os.path.join(fold_dir, os.listdir(fold_dir)[0])
            )
            yield(fold, model.signatures["serving_default"])
            del model
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        tf.keras.backend.clear_session()

def predict(tf, signature, x, batch_size=512, profile=False):
    """
    Predicted natural-log total counts (and, optionally, profile logits) for
    one-hot sequences `x`. The control ("bias") inputs are set to zero.
    """

    # Initialize
    logcounts, profiles = [], []

    for i in range(0, len(x), batch_size):
        xx = tf.constant(x[i:i + batch_size], dtype=tf.float32)
        n = xx.shape[0]
        out = signature(sequence=xx,
            profile_bias_input_0=tf.zeros((n, OUT_LEN, 2)),
            counts_bias_input_0=tf.zeros((n, 2)))
        logcounts.append(out["logcounts_predictions"].numpy()[:, 0])
        if profile:
            profiles.append(out["profile_predictions"].numpy())

    if profile:
        return(np.concatenate(logcounts), np.concatenate(profiles))

    return(np.concatenate(logcounts))

#-------------#
# Statistics  #
#-------------#

def benjamini_hochberg(p):
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    q = np.full(p.shape, np.nan)
    pp = p[ok]
    o = np.argsort(pp)
    r = pp[o] * len(pp) / np.arange(1, len(pp) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    qq = np.empty_like(pp)
    qq[o] = np.minimum(r, 1)
    q[ok] = qq

    return(q)

def auroc(x, y):
    """
    P(x > y) + 0.5 P(tie), computed column-wise (columns = TFs).
    """

    from scipy.stats import rankdata

    r = rankdata(np.concatenate([x, y]), axis=0)

    return((r[:len(x)].sum(0) - len(x) * (len(x) + 1) / 2) / \
        (len(x) * len(y)))

def wilson(k, n, z=1.959964):
    """
    Wilson 95% confidence interval of a proportion, in %.
    """

    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d

    return(100 * (c - h), 100 * (c + h))
