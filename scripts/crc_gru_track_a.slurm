#!/bin/bash
# Track A GRU training on the CS CRC (crc-login1.cs.arizona.edu).
#
# Conda:   /mnt/models/miniforge3
# Scratch: /mnt/scratch
#
# Adjust --partition / --account / --gres to Claire's allocation before
# submitting. This script does not assume a GPU partition; uncomment the
# GPU lines if one is available. The repo, venv, and the large dataset live
# on the Mac; copy the clone (including data/interim/msis_prior.parquet and
# data/interim/omni2_timeline.parquet, plus density/OMNI2 under data/) onto
# scratch first.
#
#   sbatch scripts/crc_gru_track_a.slurm
#
#SBATCH --job-name=storm-gru-a
#SBATCH --output=/mnt/scratch/%u/storm-ai/logs/gru_track_a_%j.out
#SBATCH --error=/mnt/scratch/%u/storm-ai/logs/gru_track_a_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# #SBATCH --partition=gpu
# #SBATCH --gres=gpu:1

set -euo pipefail

SCRATCH="${STORM_AI_SCRATCH:-/mnt/scratch/${USER}/storm-ai}"
ROOT="${STORM_AI_ROOT:-${SCRATCH}/STORM-AI-devkit-2025}"
CONDA_ROOT="${CONDA_ROOT:-/mnt/models/miniforge3}"
ENV_NAME="${STORM_AI_ENV:-storm-ai-gru}"

mkdir -p "${SCRATCH}/logs"
if [ ! -d "${ROOT}" ]; then
  echo "STORM_AI_ROOT not found at ${ROOT}. Copy the repo (with data/) to scratch and retarget STORM_AI_ROOT."
  exit 1
fi
cd "${ROOT}"

# shellcheck disable=SC1091
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -y -n "${ENV_NAME}" python=3.13
fi
conda activate "${ENV_NAME}"
python -m pip install -U pip
# Linux CUDA wheel if a GPU is visible; otherwise the CPU wheel.
if ! python -c "import torch" 2>/dev/null; then
  python -m pip install 'torch>=2.6,<2.10'
fi
python -m pip install pandas numpy pyarrow lightgbm pymsis

export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
echo "host=$(hostname)  python=$(which python)  torch=$(python -c 'import torch; print(torch.__version__, torch.cuda.is_available())')"

# Force a full early-stopping run on CRC even if the epoch-time estimate is large.
python -u -m src.models.gru_track_a --force-full \
  --config "${ROOT}/configs/gru_track_a.json" \
  --cache "${ROOT}/data/interim/msis_prior.parquet" \
  --out "${ROOT}/results/baselines.csv" \
  --model "${SCRATCH}/models/gru_track_a.pt"
