#!/bin/bash
#SBATCH --job-name=score_rps4x_kdm5c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-39
#SBATCH --output=logs/%x_%A_%a.out

# Submit from the root of the repository (logs/ must exist):
#   mkdir -p logs
#   sbatch -A <allocation> slurm/4_score_rps4x_kdm5c.sbatch
# Finished model sets are skipped, so the array can be re-submitted.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export TF_USE_LEGACY_KERAS=1 TF_CPP_MIN_LOG_LEVEL=2
export TF_NUM_INTRAOP_THREADS="${SLURM_CPUS_PER_TASK}" TF_NUM_INTEROP_THREADS=2
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

./4_score_rps4x_kdm5c.py --shard "${SLURM_ARRAY_TASK_ID}" "${SLURM_ARRAY_TASK_COUNT}"
