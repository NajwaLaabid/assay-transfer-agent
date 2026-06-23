#!/bin/bash
# Agent acquisition: MODE=agent (Phase B, agent allocates label budget over clusters) or
# MODE=coupled (Phase C, agent picks sources THEN molecules). API-bound (Aitta) -- chain
# behind other agent jobs. Reuses oracle checkpoints.
#   MODE=agent   sbatch slurm/lumi_acq_agent.sh
#   MODE=coupled sbatch slurm/lumi_acq_agent.sh
#   MODE=agent sbatch --partition=dev-g --time=00:30:00 --export=ALL,SMOKE=1,MODE=agent slurm/lumi_acq_agent.sh
#SBATCH --job-name=orion-acq-agent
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
MODE="${MODE:-agent}"
if [ "${SMOKE:-0}" = "1" ]; then ARGS="--smoke --mode ${MODE}"; else
  ARGS="--mode ${MODE} --out-dir ${W}/results/acq_agent_${MODE} --n-shots 5 10 25 50 --seeds 0 1 2 \
    --oracle-summary ${W}/results/oracle_pf/summary_clipped.csv --source-sets ${W}/results/oracle_pf/source_sets.csv"
fi
srun singularity exec --bind "${PFS_ROOT}" "${CONTAINER}" bash -c '
  set -euo pipefail; source "'"${VENV}"'/bin/activate"; cd "'"${W}"'"; source "'"${TOKEN}"'"
  python scripts/run_acquisition_agent.py '"${ARGS}"' --ckpt-dir "'"${CKPT}"'" --feat-cache-dir "'"${FEAT}"'" \
    --model "'"${MODEL:-meta-llama/Llama-3.3-70B-Instruct}"'"
'
