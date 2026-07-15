#!/bin/bash
# Cold-start acquisition BASELINES on OpenADMET (label-free: random / kmedoids /
# farthest_first / doptimal). Recomputed on the SAME cached trunks as the sandbox agent run,
# so every method sits on the same footing. Pure GPU, no Aitta.
# Writes results/coldstart_acq_baselines_pf -- the left panel of the cold-start figure.
#
#   sbatch slurm/lumi_coldstart_acq_baselines.sh
#   sbatch --partition=dev-g --time=00:30:00 --export=ALL,SMOKE=1 slurm/lumi_coldstart_acq_baselines.sh
#
#SBATCH --job-name=orion-coldstart-baselines
#SBATCH --account=project_XXXXXXXXX
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

PROJECT="${PROJECT:-project_XXXXXXXXX}"
TEAM="${TEAM:-myteam}"
SCRATCH="$(readlink -f /scratch/${PROJECT}/${TEAM})"
PFS_ROOT="$(echo "$SCRATCH" | cut -d/ -f1-3)"
W="${SCRATCH}/orion-hackathon"
VENV="${SCRATCH}/venv-orion"
CONTAINER=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif
CKPT="${W}/checkpoints/openadmet_pf"
FEAT="${W}/data/_feat_cache"

if [ "${SMOKE:-0}" = "1" ]; then
  ARGS="--baselines-only --smoke"
else
  ARGS="--baselines-only --out-dir ${W}/results/coldstart_acq_baselines_pf --n-shots 5 10 25 50 --seeds 0 1 2"
fi

srun singularity exec --bind "${PFS_ROOT}" "${CONTAINER}" bash -c '
  set -euo pipefail; source "'"${VENV}"'/bin/activate"; cd "'"${W}"'"
  python scripts/run_coldstart_acquisition.py '"${ARGS}"' \
    --ckpt-dir "'"${CKPT}"'" --feat-cache-dir "'"${FEAT}"'"
'
