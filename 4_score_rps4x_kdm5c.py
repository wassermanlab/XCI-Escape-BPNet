#!/usr/bin/env python

import click
import numpy as np
import os
import tempfile
import time

from utils import (ROOT_DIR, HALF_IN, HALF_OUT, INT1_CENTRE, N_FOLDS,
    OUT_LEN, get_ism_sequences, get_locus_sequences, init_tensorflow,
    iter_folds, load_loci, load_model_sets, onehot, predict)

CONTEXT_SETTINGS = {
    "help_option_names": ["-h", "--help"],
}

@click.command(context_settings=CONTEXT_SETTINGS)
@click.option(
    "-b", "--batch-size",
    help="Batch size.",
    type=int,
    default=512,
    show_default=True,
)
@click.option(
    "-d", "--dummy-dir",
    help="Dummy directory.",
    type=click.Path(exists=True, resolve_path=True),
    default=os.environ.get("SLURM_TMPDIR", tempfile.gettempdir()),
    show_default=True,
)
@click.option(
    "-m", "--models-dir",
    help="Models directory.",
    type=click.Path(exists=True, resolve_path=True),
    default=os.path.join(ROOT_DIR, "data", "models"),
    show_default=True,
)
@click.option(
    "-o", "--output-dir",
    help="Output directory.",
    type=click.Path(resolve_path=True),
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
@click.option(
    "--limit",
    help="Stop after this many model sets (for testing).",
    type=int,
    default=0,
)
@click.option(
    "--shard",
    help="Shard (0-based) and number of shards, to split the model sets across jobs.",
    type=int,
    nargs=2,
    default=(0, 1),
    show_default=True,
)
@click.option(
    "--tf", "tfs",
    help="TF(s) whose model sets to score.  [default: all]",
    multiple=True,
)

def main(**params):
    """
    Scores the RPS4X and KDM5C loci and the RPS4X constructs with every ENCODE
    BPNet model set (five folds each). Finished model sets are skipped, so the
    script can be re-run (or run as a job array; see --shard).
    """

    # Score
    score(params["sequences_dir"], params["models_dir"],
        params["output_dir"], params["dummy_dir"], params["batch_size"],
        params["shard"], set(params["tfs"]) or None, params["limit"])

def score(sequences_dir, models_dir, output_dir, dummy_dir, batch_size=512,
    shard=(0, 1), tfs=None, limit=0):

    # Initialize
    done = 0
    tf = init_tensorflow()
    rows = load_model_sets(shard[0], shard[1], tfs)

    # Create output directories
    for d in ("loci", "xec", "xec15_ism"):
        if not os.path.exists(os.path.join(output_dir, d)):
            os.makedirs(os.path.join(output_dir, d), exist_ok=True)

    # (1) Loci: wild type, variants, segment shuffles and background
    # shuffles of every window, plus all single-base substitutions (ISM) in
    # the central 1,000 bp of every wild-type window
    loci = load_loci(os.path.join(sequences_dir, "loci.json"))
    items = get_locus_sequences(loci)
    x_base = onehot([s for _, s in items]).astype(np.uint8)
    wt_idx = {(m["locus"], m["window"]): i for i, (m, _) in enumerate(items) \
        if m["kind"] == "wt"}
    prof_idx = [i for i, (m, _) in enumerate(items) \
        if m["kind"] in ("wt", "variant")]
    windows = list(wt_idx)
    ism = [get_ism_sequences(items[wt_idx[w]][1]) for w in windows]
    x_ism = np.concatenate([x for x, _, _ in ism])
    if shard[0] == 0:
        _write_index(output_dir, items, windows, ism, wt_idx, prof_idx)

    # (2) Constructs: RPS4X wild type and intron 1 shuffle variants
    z = np.load(os.path.join(sequences_dir, "xec_seqs.npz"))
    xec = dict(zip([str(l) for l in z["labels"]], [str(s) for s in z["seqs"]]))
    x_xec = onehot(list(xec.values())).astype(np.uint8)

    # (3) ISM of intron 1 positions -4 to 235 of RPS4X, for the wild-type
    # intron and for the shuffled intron of XEC15
    i0 = HALF_IN - INT1_CENTRE  # index of intron position 1 in the window
    assert xec["int1|WT"][i0:i0 + 2] == "GT"
    positions = np.arange(i0 - 5, i0 + 235)
    names = ["WT", "XEC15"]
    x_x15 = np.concatenate(
        [onehot([xec["int1|" + n] for n in names]).astype(np.uint8)] + \
        [get_ism_sequences(xec["int1|" + n], positions)[0] for n in names]
    )

    print(f"{len(rows)} model sets; sequences per fold: {len(x_base)} + "
        f"{len(x_ism)} (loci), {len(x_xec)} (constructs), {len(x_x15)} "
        "(XEC15 ISM)", flush=True)

    # For each model set...
    for row in rows:

        accession = row["annotation"]
        out_files = [
            os.path.join(output_dir, "loci", accession + ".npz"),
            os.path.join(output_dir, "xec", accession + ".npy"),
            os.path.join(output_dir, "xec15_ism", accession + ".npz"),
        ]
        if all(os.path.exists(f) for f in out_files):
            continue
        if not os.path.exists(os.path.join(models_dir, accession, "DONE")):
            print("MISSING model", accession, flush=True)
            continue

        # Initialize
        t0 = time.time()
        logc = np.zeros((N_FOLDS, len(x_base)), np.float32)
        prof = np.zeros((len(prof_idx), OUT_LEN, 2), np.float64)
        ism_d = np.zeros((N_FOLDS, len(x_ism)), np.float32)
        logc_xec = np.zeros((N_FOLDS, len(x_xec)), np.float32)
        logc_x15 = np.zeros((N_FOLDS, len(x_x15)), np.float32)

        # For each fold...
        for f, sig in iter_folds(tf, models_dir, accession, dummy_dir):

            # (1) Loci: counts; profiles (as predicted counts per position
            # and strand) of wild type and variants; ISM (substitution minus
            # wild type)
            logc[f] = predict(tf, sig, x_base, batch_size)
            lc, pp = predict(tf, sig, x_base[prof_idx], batch_size, True)
            flat = pp.reshape(len(pp), -1).astype(np.float64)
            flat -= flat.max(1, keepdims=True)
            p = np.exp(flat)
            p /= p.sum(1, keepdims=True)
            prof += (np.exp(lc)[:, None] * p).reshape(pp.shape) / N_FOLDS
            ism_d[f] = predict(tf, sig, x_ism, batch_size) - np.repeat(
                [logc[f, wt_idx[w]] for w in windows], 3 * OUT_LEN
            )

            # (2) Constructs
            logc_xec[f] = predict(tf, sig, x_xec, batch_size)

            # (3) XEC15 ISM
            logc_x15[f] = predict(tf, sig, x_x15, batch_size)

        # Write
        tmp_file = out_files[0] + ".tmp.npz"
        np.savez_compressed(tmp_file, logc=logc,
            prof=prof.astype(np.float32),
            ism=ism_d.mean(0).reshape(len(windows), OUT_LEN, 3),
            ism_fold_sd=ism_d.std(0).reshape(len(windows), OUT_LEN,
                3).astype(np.float16))
        os.replace(tmp_file, out_files[0])
        tmp_file = out_files[1] + ".tmp.npy"
        np.save(tmp_file, logc_xec)
        os.replace(tmp_file, out_files[1])
        tmp_file = out_files[2] + ".tmp.npz"
        ism_x15 = logc_x15[:, 2:] - np.repeat(logc_x15[:, :2],
            3 * len(positions), 1)
        np.savez_compressed(tmp_file, logc=logc_x15[:, :2],
            ism=ism_x15.reshape(N_FOLDS, 2, len(positions), 3),
            pos=positions - i0 + 1, tf=row["tf"], names=names)
        os.replace(tmp_file, out_files[2])

        done += 1
        print(f"{accession} {row['tf']} {row['biosample']} "
            f"{time.time() - t0:.0f}s", flush=True)
        if limit and done >= limit:
            break

def _write_index(output_dir, items, windows, ism, wt_idx, prof_idx):
    """
    Index files shared by all model sets: what each scored sequence is.
    """

    with open(os.path.join(output_dir, "loci", "base_index.tsv"), "w") as h:
        h.write("i\tlocus\twindow\tkind\tdetail\trep\n")
        for i, (m, _) in enumerate(items):
            h.write(f"{i}\t{m['locus']}\t{m['window']}\t{m['kind']}\t"
                f"{m['detail']}\t{m['rep']}\n")
    o = HALF_IN - HALF_OUT
    np.savez(os.path.join(output_dir, "loci", "ism_index.npz"),
        windows=np.array(["|".join(w) for w in windows]),
        pos=ism[0][1] - o, alt=np.stack([alt for _, _, alt in ism]),
        prof_idx=np.array(prof_idx),
        ref=np.array([items[wt_idx[w]][1][o:o + OUT_LEN] for w in windows]))

if __name__ == "__main__":
    main()
