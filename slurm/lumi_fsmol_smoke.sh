#!/bin/bash
# FS-Mol bench SMOKE on dev-g: 4 test targets, 12-task pool, validate the binary
# shared-trunk mechanism + dAUPRC on the real GPU before any larger run.
#
#   sbatch slurm/lumi_fsmol_smoke.sh
#
#SBATCH --job-name=orion-fsmol-smoke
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

PROJECT="${PROJECT:-project_XXXXXXXXX}"; TEAM="${TEAM:-myteam}"
SCRATCH="$(readlink -f /scratch/${PROJECT}/${TEAM})"
PFS_ROOT="$(echo "$SCRATCH" | cut -d/ -f1-3)"
W="${SCRATCH}/orion-hackathon"; VENV="${SCRATCH}/venv-orion"
CONTAINER=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif

srun singularity exec --bind "${PFS_ROOT}" "${CONTAINER}" bash -c '
  set -euo pipefail
  source "'"${VENV}"'/bin/activate"; cd "'"${W}"'"
  python -c "import torch; print(\"GPUs:\", torch.cuda.device_count())"
  python scripts/run_fsmol_grid.py --n-targets 4 --n-pool 12 --n-shots 16 32 --seeds 0 \
    --out "'"${W}"'/results/_smoke_fsmol.csv"
'
echo "done -> ${W}/results/_smoke_fsmol.csv"
