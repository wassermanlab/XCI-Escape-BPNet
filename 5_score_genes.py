#!/usr/bin/env python

import click
import numpy as np
import os
import tempfile
import time

from utils import (ROOT_DIR, IN_LEN, N_FOLDS, init_tensorflow, iter_folds,
    load_model_sets, onehot, predict)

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
    Scores the promoter and intron 1 windows of escape, subject and autosomal
    genes (seven sequences per gene) with every ENCODE BPNet model set (five
    folds each). Finished model sets are skipped, so the script can be re-run
    (or run as a job array; see --shard).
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

    # Create output directory
    output_dir = os.path.join(output_dir, "genes")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Get sequences
    z = np.load(os.path.join(sequences_dir, "gene_seqs.npz"))
    seqs = [str(s) for s in z["seqs"]]
    assert all(len(s) == IN_LEN for s in seqs)
    x = onehot(seqs).astype(np.uint8)
    print(f"{len(rows)} model sets; sequences per fold: {len(x)}", flush=True)

    # For each model set...
    for row in rows:

        accession = row["annotation"]
        out_file = os.path.join(output_dir, accession + ".npy")
        if os.path.exists(out_file):
            continue
        if not os.path.exists(os.path.join(models_dir, accession, "DONE")):
            print("MISSING model", accession, flush=True)
            continue

        # Predicted natural-log counts (folds x sequences)
        t0 = time.time()
        logc = np.zeros((N_FOLDS, len(x)), np.float32)
        for f, sig in iter_folds(tf, models_dir, accession, dummy_dir):
            logc[f] = predict(tf, sig, x, batch_size)

        # Write
        np.save(out_file + ".tmp.npy", logc)
        os.replace(out_file + ".tmp.npy", out_file)

        done += 1
        print(f"{accession} {row['tf']} {time.time() - t0:.0f}s", flush=True)
        if limit and done >= limit:
            break

if __name__ == "__main__":
    main()
