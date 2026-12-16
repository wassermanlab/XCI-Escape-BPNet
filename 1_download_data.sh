#!/usr/bin/env bash

# Downloads all the data required by the other scripts into ./data:
#   1) ENCODE BPNet model set annotations (portal metadata, JSON)
#   2) XCI status calls from Balaton et al. 2015 (Additional file 1)
#   3) GENCODE v50 annotation, GRCh38 genome and HGNC gene symbols
#   4) RPS4X and KDM5C loci (human and mouse) from the Ensembl REST API
#   5) ENCODE BPNet models listed in ./data/model_sets.tsv (~18 Gb to
#      download; ~17 Gb kept)
#
# Usage: ./1_download_data.sh [threads]
#
# Every step is skipped if its output already exists, so the script can be
# re-run after a failure. Run it on a node with internet access (e.g. a login
# node).

set -euo pipefail

THREADS=${1:-4}
DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/data"
ENCODE_URL=${ENCODE_URL:-https://www.encodeproject.org}
ENSEMBL_URL=https://rest.ensembl.org
GENCODE_URL=https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50
GENOME_URL=https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/001/405/GCA_000001405.15_GRCh38/seqs_for_alignment_pipelines.ucsc_ids
HGNC_URL=https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv
BALATON_URL=https://static-content.springer.com/esm/art%3A10.1186%2Fs13293-015-0053-7/MediaObjects

mkdir -p ${DATA_DIR}/encode ${DATA_DIR}/loci ${DATA_DIR}/models

#-------------#
# 1) ENCODE   #
#-------------#

# Released BPNet model set annotations, and their model files (used by
# 2_get_model_sets.py to build ./data/model_sets.tsv)
if ! [ -f ${DATA_DIR}/encode/annotations.json ]; then
    curl -sSL --retry 3 -H "accept: application/json" -o ${DATA_DIR}/encode/annotations.json \
        "${ENCODE_URL}/search/?type=Annotation&annotation_type=BPNet-model&status=released&format=json&limit=all&field=accession&field=description&field=targets.label&field=biosample_ontology.term_name"
fi
if ! [ -f ${DATA_DIR}/encode/files.json ]; then
    curl -sSL --retry 3 -H "accept: application/json" -o ${DATA_DIR}/encode/files.json \
        "${ENCODE_URL}/search/?type=File&output_type=models&file_format=tar&status=released&format=json&limit=all&field=accession&field=dataset&field=file_size&field=md5sum"
fi

#-------------#
# 2) Balaton  #
#-------------#

# Consensus XCI status calls (Balaton et al. 2015, Biol Sex Differ 6:35)
if ! [ -f ${DATA_DIR}/balaton2015_additional_file_1.xlsx ]; then
    curl -sSL --retry 3 -o ${DATA_DIR}/balaton2015_additional_file_1.xlsx \
        ${BALATON_URL}/13293_2015_53_MOESM1_ESM.xlsx
fi

#-------------#
# 3) Genome   #
#-------------#

# GENCODE v50 (Ensembl 116) comprehensive annotation
if ! [ -f ${DATA_DIR}/gencode.v50.annotation.gtf.gz ]; then
    curl -sSL --retry 3 -o ${DATA_DIR}/gencode.v50.annotation.gtf.gz \
        ${GENCODE_URL}/gencode.v50.annotation.gtf.gz
fi

# GRCh38 (no ALT contigs, plus decoys), indexed
if ! [ -f ${DATA_DIR}/GRCh38.fa.fai ]; then
    curl -sSL --retry 3 ${GENOME_URL}/GCA_000001405.15_GRCh38_no_alt_plus_hs38d1_analysis_set.fna.gz \
        | gunzip -c > ${DATA_DIR}/GRCh38.fa
    samtools faidx ${DATA_DIR}/GRCh38.fa
fi

# HGNC symbols (to map the gene symbols of 2015 to the current ones).
# NOTE: the snapshot used in the paper is shipped with this repository
# (HGNC is updated continuously); delete it to download the current one.
if ! [ -f ${DATA_DIR}/hgnc_complete_set.txt ]; then
    curl -sSL --retry 3 -o ${DATA_DIR}/hgnc_complete_set.txt \
        ${HGNC_URL}/hgnc_complete_set.txt
fi

#-------------#
# 4) Loci     #
#-------------#

# Gene-sense reference sequence of each locus: from 2,500 bp upstream of the
# promoter fragment tested in the constructs to 2,500 bp downstream of
# position 730 of intron 1
while read -r LOCUS SPECIES REGION; do
    if ! [ -f ${DATA_DIR}/loci/${LOCUS}.json ]; then
        curl -sSL --retry 3 -H "Content-Type: application/json" -o ${DATA_DIR}/loci/${LOCUS}.json \
            ${ENSEMBL_URL}/sequence/region/${SPECIES}/${REGION}
    fi
done << EOF
hRPS4X human X:72273963..72280375:-1
mRps4x mouse X:101229674..101235705:-1
hKDM5C human X:53221510..53228270:-1
mKdm5c mouse X:151013065..151019936:1
EOF

#-------------#
# 5) Models   #
#-------------#

# For each model set, download the models (tar.gz), check the md5sum, and
# keep the five per-fold SavedModels (fold_0.tar ... fold_4.tar)
get_models() {
    ACCESSION=$(cut -f 1 <<< "$1")
    FILE=$(cut -f 5 <<< "$1")
    MD5=$(cut -f 7 <<< "$1")
    MODELS_DIR=${DATA_DIR}/models/${ACCESSION}
    if [ -f ${MODELS_DIR}/DONE ]; then
        return 0
    fi
    mkdir -p ${MODELS_DIR}
    TAR_FILE=${MODELS_DIR}/${FILE}.tar.gz
    if ! curl -sSL --retry 3 -o ${TAR_FILE} ${ENCODE_URL}/files/${FILE}/@@download/${FILE}.tar.gz; then
        echo "FAILED ${ACCESSION}: download"; rm -f ${TAR_FILE}; return 0
    fi
    if [ "$(md5sum ${TAR_FILE} | cut -d " " -f 1)" != "${MD5}" ]; then
        echo "FAILED ${ACCESSION}: md5sum"; rm -f ${TAR_FILE}; return 0
    fi
    for MEMBER in $(tar -tzf ${TAR_FILE} | grep -E "fold_[0-9]/model\.fold_[0-9]\.[^/]+\.tar$"); do
        FOLD=$(echo ${MEMBER} | sed -E "s#.*fold_([0-9])/model\.fold_[0-9]\.[^/]+\.tar\$#\1#")
        tar -xzOf ${TAR_FILE} ${MEMBER} > ${MODELS_DIR}/fold_${FOLD}.tar
    done
    rm -f ${TAR_FILE}
    if [ "$(ls ${MODELS_DIR}/fold_?.tar 2> /dev/null | wc -l)" -ne 5 ]; then
        echo "FAILED ${ACCESSION}: expected 5 folds"; return 0
    fi
    echo ${FILE} > ${MODELS_DIR}/DONE
}
export -f get_models
export DATA_DIR ENCODE_URL

if [ -f ${DATA_DIR}/model_sets.tsv ]; then
    tail -n +2 ${DATA_DIR}/model_sets.tsv | tr "\n" "\0" \
        | xargs -0 -P ${THREADS} -I {} bash -c 'get_models "$@"' _ {}
    echo "model sets downloaded: $(ls ${DATA_DIR}/models/*/DONE 2> /dev/null | wc -l) of $(($(wc -l < ${DATA_DIR}/model_sets.tsv) - 1))"
else
    echo "./data/model_sets.tsv not found: run 2_get_model_sets.py, then re-run this script"
fi
