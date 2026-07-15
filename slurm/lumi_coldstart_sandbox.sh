#!/bin/bash
# Cold-start SANDBOX-agent acquisition: agent gets the full pool embedding (kmedoids' own input)
# + chemistry + baseline fns in a python REPL, selects molecules with ZERO target labels.
# API-bound (Aitta) + multi-step ReAct -- heavier than the one-shot agents. Reuses checkpoints.
#   sbatch slurm/lumi_coldstart_sandbox.sh
#   sbatch --partition=dev-g --time=00:30:00 --export=ALL,SMOKE=1 slurm/lumi_coldstart_sandbox.sh
#SBATCH --job-name=orion-coldstart-sandbox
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
PROJECT="${PROJECT:-project_XXXXXXXXX}"; TEAM="${TEAM:-myteam}"
SCRATCH="$(readlink -f /scratch/${PROJECT}/${TEAM})"; PFS_ROOT="$(echo "$SCRATCH" | cut -d/ -f1-3)"
W="${SCRATCH}/orion-hackathon"; VENV="${SCRATCH}/venv-orion"; TOKEN="${SCRATCH}/aitta_token.sh"
CONTAINER=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif
CKPT="${W}/checkpoints/openadmet_pf"; FEAT="${W}/data/_feat_cache"
if [ "${SMOKE:-0}" = "1" ]; then ARGS="--smoke"; else
  ARGS="--out-dir ${W}/results/coldstart_sandbox --n-shots 5 10 25 50 --seeds 0 1 2"
fi
srun singularity exec --bind "${PFS_ROOT}" "${CONTAINER}" bash -c '
  set -euo pipefail; source "'"${VENV}"'/bin/activate"; cd "'"${W}"'"; source "'"${TOKEN}"'"
  python scripts/run_coldstart_sandbox.py '"${ARGS}"' --ckpt-dir "'"${CKPT}"'" --feat-cache-dir "'"${FEAT}"'" \
    --model "'"${MODEL:-meta-llama/Llama-3.3-70B-Instruct}"'"
'
