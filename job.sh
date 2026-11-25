#!/usr/bin/env bash
#SBATCH --job-name=comp6704
#SBATCH --partition=gpu
#SBATCH --qos=preemptible
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --output=/data/beichen/slurm-logs/comp6704-%j.out
#SBATCH --error=/data/beichen/slurm-logs/comp6704-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$PWD/.venv/bin:$PATH"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${PREFOPT_ARTIFACTS:-/data/beichen/20261126_comp6704/artifacts}/.matplotlib"
mkdir -p "$MPLCONFIGDIR"
if [[ "${1:-}" == preflight ]]; then
    python -m prefopt reference
    exec python -m prefopt smoke
fi
if [[ "$#" == 0 || "$1" == all ]]; then
    if [[ "$#" -gt 0 ]]; then shift; fi
    exec bash run_all.sh "$@"
fi
exec python -m prefopt "$@"
