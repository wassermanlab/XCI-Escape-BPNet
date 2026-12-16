# Predicted TF binding sites in the *RPS4X* escape elements
This repository contains the data and code used for the sequence analysis of the *RPS4X* and *KDM5C* elements that support escape from X-chromosome inactivation (XCI): Supplementary Fig. SX and Tables SX1 to SX5 of the manuscript (Results subsection "Predicted transcription factor binding sites in the RPS4X escape elements").

Briefly, we use the [BPNet](https://doi.org/10.1038/s41588-021-00782-6) models of TF binding released by the [ENCODE consortium](https://doi.org/10.64898/2026.07.06.731365) (1,602 model sets representing 414 TFs) to score (1) the wild-type *RPS4X* and *KDM5C* promoters and start of intron 1, (2) the intron 1 shuffle variants of the *RPS4X* constructs (XEC8, XEC10, XEC15 and XEC16), and (3) the promoter and start of intron 1 of X-linked genes that escape from or are subject to XCI ([Balaton *et al.* 2015](https://doi.org/10.1186/s13293-015-0053-7)) and of 600 autosomal genes.

## Content
* The script [`1_download_data.sh`](./1_download_data.sh) downloads everything that the other scripts need: the ENCODE portal metadata and models, the XCI status calls, the GENCODE v50 annotation, the GRCh38 genome, the HGNC gene symbols, and the *RPS4X* and *KDM5C* loci
* The script [`2_get_model_sets.py`](./2_get_model_sets.py) builds the list of ENCODE BPNet model sets to use (*i.e.* those that passed the ENCODE quality control and for which a direct motif was found)
* The script [`3_get_sequences.py`](./3_get_sequences.py) builds all the sequences to score: the loci, the construct variants, and the windows of escape, subject and autosomal genes
* The script [`4_score_rps4x_kdm5c.py`](./4_score_rps4x_kdm5c.py) scores the *RPS4X* and *KDM5C* loci (wild type, segment shuffles and *in silico* mutagenesis) and the *RPS4X* constructs with every model set
* The script [`5_score_genes.py`](./5_score_genes.py) scores the escape, subject and autosomal genes with every model set
* The script [`6_summarize_predictions.py`](./6_summarize_predictions.py) collects the predictions of all model sets into tables (one value per TF)
* The script [`7_compare_genes.py`](./7_compare_genes.py) compares escape, subject and autosomal genes (all statistical tests)
* The script [`8_make_tables.py`](./8_make_tables.py) makes Tables SX1 to SX5, and the script [`9_make_figure.py`](./9_make_figure.py) makes Supplementary Fig. SX
* The file [`utils.py`](./utils.py) contains the functions shared by the scripts above
* The `data` folder contains the sequences of the constructs ([`constructs.fa`](./data/constructs.fa)), the list of model sets used in the manuscript ([`model_sets.tsv`](./data/model_sets.tsv); built on 16/11/2026), and the snapshots of the HGNC gene symbols and of Additional file 1 of Balaton *et al.* 2015 that were used
* The `sequences`, `summary` and `stats` folders contain the outputs of scripts `3`, `6` and `7` from the run reported in the manuscript, so that the tables and the figure can be re-made without scoring anything (see Usage)
* The `tables` and `figure` folders contain the supplementary tables ([`Supplementary_Tables_SX1-SX5.xlsx`](./tables/Supplementary_Tables_SX1-SX5.xlsx)) and figure ([`Supplementary_Figure_SX.pdf`](./figure/Supplementary_Figure_SX.pdf))
* The `slurm` folder contains the job arrays used to run scripts `4` and `5` on a cluster, and the `environment` folder the [conda](https://docs.conda.io/en/latest/) environment

The raw predictions (*i.e.* the outputs of scripts `4` and `5`; ~600 Mb) are not included (see Usage).

## Dependencies
* [Python 3.11](https://www.python.org/downloads/release/python-3110/) with the following libraries: [click](https://click.palletsprojects.com), [matplotlib](https://matplotlib.org) (3.11.2), [NumPy](https://numpy.org) (2.4.6), [openpyxl](https://openpyxl.readthedocs.io), [pandas](https://pandas.pydata.org) (3.1.1), [SciPy](https://scipy.org) (1.17.1), [statsmodels](https://www.statsmodels.org) (0.15.0), [TensorFlow](https://www.tensorflow.org) (2.21.0) and [tf-keras](https://github.com/keras-team/tf-keras) (2.21.0)
* [SAMtools](http://www.htslib.org) (to index the genome), and `curl` and `md5sum` (for the downloads)

Note that TensorFlow and tf-keras are only required for scripts `4` and `5`. The ENCODE models were saved with Keras 2: TensorFlow only loads them if tf-keras is installed and the environment variable `TF_USE_LEGACY_KERAS` is set to `1` (the scripts set it).

## Installation
```
conda env create -f ./environment/environment.yml
conda activate xci-escape-bpnet
```

## Usage
All scripts are run from the root of the repository, in order, and write to a folder of their own; `--help` lists the options of each Python script.

* Download the data (~18 Gb for the models and ~4 Gb for the genome and annotation; steps that are already done are skipped)
```
./1_download_data.sh 8
```
* **Optional:** re-build the list of model sets. The list used in the manuscript is provided; re-building it overwrites it with the model sets that are released today, which may differ (in that case, re-run the previous step to download the new models)
```
./2_get_model_sets.py
```
* Build the sequences
```
./3_get_sequences.py
```
For each locus (*i.e.* human *RPS4X* and *KDM5C*, and their mouse orthologs, which are scored but not used in the manuscript), the script defines the promoter fragment and exon 1 of the constructs, three segments of intron 1, and two 1,000-bp windows to score: one centred on the TSS (`tss`) and one centred 235 bp into intron 1 (`int1`). For each gene, it gets the same two windows plus five copies of the `int1` window in which positions 11 to 210 of intron 1 are dinucleotide-shuffled (the first 10 bp are kept to preserve the splice donor site).
* Score the sequences. Each model set (five models, one per cross-validation fold) takes ~8 minutes on 32 CPU cores for the loci and ~1.5 minutes for the genes, so we ran both as job arrays (edit the `#SBATCH` lines for your cluster):
```
mkdir -p logs
sbatch -A <allocation> slurm/4_score_rps4x_kdm5c.sbatch
sbatch -A <allocation> slurm/5_score_genes.sbatch
```
Without a cluster, or to score the model sets of one TF only:
```
./4_score_rps4x_kdm5c.py --tf ZFY
./5_score_genes.py --tf ZFY
```
Models take 2,114 bp of sequence and predict the ChIP-seq profile and the total counts over the central 1,000 bp. We use the predicted natural-log counts, with the control ("bias") inputs set to zero.
* Summarize the predictions (mean over the five folds of a model set, then median over the model sets of a TF), compare the genes, and make the tables and the figure
```
./6_summarize_predictions.py
./7_compare_genes.py
./8_make_tables.py
./9_make_figure.py
```

### Re-making the tables and the figure only
The `sequences`, `summary` and `stats` folders already hold the results reported in the manuscript, so the last three scripts can be run directly (`7_compare_genes.py` takes ~2 minutes; the other two, a few seconds).

### Re-using the raw predictions
The predictions reported in the manuscript are archived in `xci_escape_raw_predictions.tar.gz` (not in this repository). To summarize them again:
```
tar -xzf xci_escape_raw_predictions.tar.gz
mkdir -p predictions
mv xci_escape_raw/results predictions/loci
mv xci_escape_raw/stage2/xec predictions/xec
mv xci_escape_raw/stage2/genes predictions/genes
./6_summarize_predictions.py
```
The archive does not include the *in silico* mutagenesis of the XEC15 intron (`predictions/xec15_ism`). Without it, `6_summarize_predictions.py` skips the two files that depend on it (`summary/sites_wildtype_vs_XEC15.tsv` and `summary/per_base_importance.tsv`) and the provided ones are kept.

## Definitions
All values are predicted natural-log counts, so differences are in natural-log units (0.1 is about 10%).
* **Dependence** (`ko_delta`): prediction for the wild-type sequence minus the mean prediction after shuffling a segment (10 shuffles for the loci, 5 for the genes). Predicted binding of a TF *depends* on positions 11 to 210 of intron 1 if the dependence is > 0.1, and on a promoter if the dependence on the promoter fragment or on exon 1 is > 0.2.
* **Importance**: for each base, the mean decrease in predicted counts over the three possible substitutions. The *site* of a TF is the 10-bp window with the highest summed importance.
* **Change** in a construct: prediction for the variant minus the wild type, in the `int1` window (which covers 209 bp upstream of the TSS, exon 1, and positions 1 to 735 of intron 1). Predicted binding of a TF *follows escape* if the change is < −0.15 in both XEC8 and XEC15 and > −0.10 in XEC10.
* **Classes**: escape (E) = "E" or "Mostly E", and subject (S) = "S" or "Mostly S", in the consensus calls of Balaton *et al.* 2015 (46 and 412 protein-coding genes with ≥ 2 exons, respectively); autosomal (A) = 600 protein-coding genes with ≥ 2 exons selected at random. *RPS4X* is left out of the escape genes (*i.e.* 45 "other" escape genes) when testing the sites identified in *RPS4X*.

## Outputs
| Manuscript | File | Made from |
|---|---|---|
| Fig. SXA | `figure/Supplementary_Figure_SX.pdf` | `summary/per_base_importance.tsv`, `summary/sites_wildtype_vs_XEC15.tsv` |
| Fig. SXB | | `summary/xec_variants_per_tf.tsv` |
| Fig. SXC | | `stats/site_tf_dependence_by_class.tsv` |
| Table SX1 | `tables/Supplementary_Tables_SX1-SX5.xlsx` | `summary/sites_wildtype_vs_XEC15.tsv`, `summary/xec_variants_per_tf.tsv` |
| Table SX2A | | `stats/site_core_recurrence.tsv` |
| Table SX2B | | `stats/site_tf_dependence_by_class.tsv` |
| Table SX3 | | `stats/stats_per_tf.tsv` |
| Table SX4A | | `data/model_sets.tsv` |
| Table SX4B | | `sequences/genes.tsv` |
| Table SX5 | | `stats/promoter_dependence.tsv` |

The 8-mers shared with *RPS4X* (response to reviewers) are in `stats/shared_8mers.tsv`.

## Notes
* **Origin of the code.** The analysis was originally run as a series of smaller scripts on [Sockeye](https://arc.ubc.ca/compute-storage/ubc-arc-sockeye) (UBC ARC), plus interactive steps for the statistics, tables and figure. The scripts here are a re-organization of that code: the computations are the same, but the names of files and options are not.
* **What was checked.** Using the inputs and raw predictions of the original run: `3_get_sequences.py` reproduces the original sequences and gene table exactly; `6_summarize_predictions.py` reproduces the original summary tables exactly; `7_compare_genes.py` reproduces the original statistics to four significant digits (and every count of significant TFs); `8_make_tables.py` reproduces every value of the original tables. Scripts `4` and `5` build the same sequences and call the models in the same way as the original scripts, and were tested with dummy models of the same format, but they have **not** been re-run with the ENCODE models. `1_download_data.sh` was tested with a local copy of the ENCODE file layout only, and `2_get_model_sets.py` has not been re-run against the ENCODE portal. To check an installation, the predicted change for the ZFY model set (ENCSR132EJY) should be −0.305 (XEC15), −0.504 (XEC16), +0.166 (XEC10) and −0.596 (XEC8):
```
./4_score_rps4x_kdm5c.py --tf ZFY
python -c "import numpy as np; x = np.load('predictions/xec/ENCSR132EJY.npy').mean(0); print((x[1:5] - x[0]).round(3))"
```
* **Genome.** The original run used a copy of GRCh38 (no ALT contigs, plus decoys) that was already installed on Sockeye; `1_download_data.sh` downloads the equivalent analysis set from NCBI. The sequences of chr1-22 and chrX are the same.
* **XEC15 *in silico* mutagenesis.** In the original run, this was done for the 34 model sets of the 19 TFs shown in Fig. SXA only; `4_score_rps4x_kdm5c.py` does it for every model set, which does not change the values of those TFs.
* **Constructs.** All four constructs carry pieces of the same shuffled intron, so the variants are built from the sequence of XEC8 (`data/constructs.fa`).
* **Random numbers.** The shuffles are seeded: the seeds depend on the order of the loci and genes and on the coordinates of the segments, so changing any of these changes the shuffles (and, slightly, the values).
* **Figure.** The fonts are embedded as text. If Arial is not installed, matplotlib falls back to Liberation Sans (as in the provided PDF).
