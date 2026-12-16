#!/usr/bin/env python

import click
from collections import defaultdict
import csv
import json
import os
import re

from utils import ROOT_DIR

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

def main(**params):
    """
    Builds ./data/model_sets.tsv, the list of ENCODE BPNet model sets used in
    the analysis, from the ENCODE portal metadata downloaded by
    1_download_data.sh.

    NOTE: the table shipped with this repository was built on 2026-11-16
    (1,602 model sets, 414 TFs). Re-running this script overwrites it with
    the model sets that are released today, which may differ.
    """

    # Get model sets
    get_model_sets(params["data_dir"])

def get_model_sets(data_dir):

    # Initialize
    rows = []
    files = defaultdict(list)

    # Get annotations (one per model set) and model files
    with open(os.path.join(data_dir, "encode", "annotations.json")) as handle:
        annotations = json.load(handle)["@graph"]
    with open(os.path.join(data_dir, "encode", "files.json")) as handle:
        for f in json.load(handle)["@graph"]:
            files[f["dataset"].strip("/").split("/")[-1]].append(f)

    # For each model set...
    for a in annotations:

        # Keep model sets that passed the ENCODE quality control and for
        # which a direct motif was found
        desc = a.get("description", "")
        m = re.search(r"\(status:([^)]+)\)", desc)
        if not (m and m.group(1) == "passed" and "found direct motif" in desc):
            continue

        # Skip model sets without exactly one models file
        f = files.get(a["accession"], [])
        if len(f) != 1:
            print("skip (models files != 1):", a["accession"], len(f))
            continue

        m = re.search(r"\((ENCSR\w+)\)", desc)
        rows.append(dict(
            annotation=a["accession"],
            tf=";".join(t["label"] for t in a.get("targets", [])),
            biosample=a["biosample_ontology"]["term_name"],
            experiment=m.group(1) if m else "",
            models_file=f[0]["accession"],
            size_bytes=f[0]["file_size"],
            md5sum=f[0]["md5sum"],
        ))

    # Write
    rows.sort(key=lambda r: (r["tf"], r["annotation"]))
    tsv_file = os.path.join(data_dir, "model_sets.tsv")
    with open(tsv_file, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]),
            delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("model sets: %s | TFs: %s | download: %.1f Gb" % (len(rows),
        len(set(r["tf"] for r in rows)),
        sum(r["size_bytes"] for r in rows) / 1e9))

if __name__ == "__main__":
    main()
