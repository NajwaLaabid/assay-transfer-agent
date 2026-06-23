#!/bin/bash
# TDC grid SMOKE on dev-g: 2 targets (one clf, one reg), full epochs, 1 seed.
# Confirms the bench runs on the real GPU + venv before the full 22-target grid.
#
#   sbatch slurm/lumi_tdc_smoke.sh
#
#SBATCH --job-name=orion-tdc-smoke
#SBATCH --account=project_XXXXXXXXX
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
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
  python scripts/run_tdc_grid.py --targets herg clearance_hepatocyte_az \
    --n-shots 10 25 --seeds 0 --out "'"${OUT}"'/_smoke_tdc.csv"
'
echo "done -> ${OUT}/_smoke_tdc.csv"
