#!/bin/bash
# TDC ADMET few-shot transfer grid (all 22 tasks LOO, shared-trunk MLP).
# Non-agent methods only (floor/all/random/heuristic) -- no Aitta token needed.
# Container/venv/bind logic mirrors slurm/lumi_submit.sh. Reads data/tdc/ (pushed
# from laptop) + descriptions.json; needs no PyTDC at runtime.
#
#   sbatch slurm/lumi_tdc_grid.sh
#
#SBATCH --job-name=orion-tdc-grid
#SBATCH --account=project_XXXXXXXXX
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

PROJECT="${PROJECT:-project_XXXXXXXXX}"
TEAM="${TEAM:-myteam}"
SCRATCH="$(readlink -f /scratch/${PROJECT}/${TEAM})"
PFS_ROOT="$(echo "$SCRATCH" | cut -d/ -f1-3)"
W="${SCRATCH}/orion-hackathon"
OUT="${W}/results"
VENV="${SCRATCH}/venv-orion"
CONTAINER=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif

mkdir -p "${OUT}"
srun singularity exec --bind "${PFS_ROOT}" "${CONTAINER}" bash -c '
  set -euo pipefail
  source "'"${VENV}"'/bin/activate"
  cd "'"${W}"'"
  python -c "import torch; print(\"visible GPUs:\", torch.cuda.device_count())"
  python scripts/run_tdc_grid.py '"${COLD:+--cold-start}"'
'
echo "done (cold=${COLD:-0}) -> ${OUT}/grid_mlp_tdc*.csv"
