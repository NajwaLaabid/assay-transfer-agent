#!/bin/bash
# Cold-start molecule acquisition on TDC (all 22 ADMET tasks): pick which molecules to MEASURE
# for a target task with ZERO target labels, from the other tasks + chemistry. All-other-tasks
# trunk (label-free). Baselines (random/kmedoids/farthest_first/doptimal) + sandbox agent.
# Writes results/coldstart_acq_tdc -- the right panel of the cold-start figure.
# API-bound (Aitta) -- chain behind other agent jobs. Trunks pretrained per target in-process.
#
#   sbatch slurm/lumi_coldstart_acq_tdc.sh
#   sbatch --partition=dev-g --time=00:30:00 --export=ALL,SMOKE=1 slurm/lumi_coldstart_acq_tdc.sh
#
# The sandbox agent here runs the k-medoids-anchored prompt (the default); pass --even to
# scripts/run_coldstart_acquisition_tdc.py for the even-handed variant.
#
#SBATCH --job-name=orion-coldstart-acq-tdc
#SBATCH --account=project_XXXXXXXXX
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

PROJECT="${PROJECT:-project_XXXXXXXXX}"
TEAM="${TEAM:-myteam}"
SCRATCH="$(readlink -f /scratch/${PROJECT}/${TEAM})"
PFS_ROOT="$(echo "$SCRATCH" | cut -d/ -f1-3)"
W="${SCRATCH}/orion-hackathon"
VENV="${SCRATCH}/venv-orion"
TOKEN="${SCRATCH}/aitta_token.sh"
CONTAINER=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif

if [ "${SMOKE:-0}" = "1" ]; then
  ARGS="--smoke"
else
  ARGS="--out-dir ${W}/results/coldstart_acq_tdc --n-shots 5 10 25 50 --seeds 0 1 2"
fi

srun singularity exec --bind "${PFS_ROOT}" "${CONTAINER}" bash -c '
  set -euo pipefail; source "'"${VENV}"'/bin/activate"; cd "'"${W}"'"; source "'"${TOKEN}"'"
  python scripts/run_coldstart_acquisition_tdc.py '"${ARGS}"' \
    --model "'"${MODEL:-meta-llama/Llama-3.3-70B-Instruct}"'"
'
