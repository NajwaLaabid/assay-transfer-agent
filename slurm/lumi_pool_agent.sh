#!/bin/bash
# Expanded-pool AGENT re-selection over OpenADMET+ASAP+Biogen. Runs both external-stat
# variants (predictive corr / cold-start metadata-only) x {full, corr_only, meta_only}.
# API-bound (Aitta) -- do NOT run concurrently with another big agent job. Reuses oracle
# checkpoints for internal-only sets; external sets pretrain anew (cached).
#   STAT=predictive sbatch slurm/lumi_pool_agent.sh
#   STAT=coldstart  sbatch slurm/lumi_pool_agent.sh
#   sbatch --partition=dev-g --time=00:30:00 --export=ALL,SMOKE=1 slurm/lumi_pool_agent.sh
#SBATCH --job-name=orion-pool-agent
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
PROJECT="${PROJECT:-project_XXXXXXXXX}"; TEAM="${TEAM:-myteam}"
SCRATCH="$(readlink -f /scratch/${PROJECT}/${TEAM})"; PFS_ROOT="$(echo "$SCRATCH" | cut -d/ -f1-3)"
W="${SCRATCH}/orion-hackathon"; VENV="${SCRATCH}/venv-orion"; TOKEN="${SCRATCH}/aitta_token.sh"
CONTAINER=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif
CKPT="${W}/checkpoints/openadmet_pf"; FEAT="${W}/data/_feat_cache"
STAT="${STAT:-predictive}"
if [ "${SMOKE:-0}" = "1" ]; then
  ARGS="--smoke --pool --external-stat ${STAT} --out-dir ${W}/results/_smoke_pool_agent"
else
  ARGS="--pool --external-stat ${STAT} --out-dir ${W}/results/pool_agent_pf \
    --info ${INFO:-full corr_only meta_only} --n-shots 5 10 25 50 --seeds 0 1 2 3 4"
fi
srun singularity exec --bind "${PFS_ROOT}" "${CONTAINER}" bash -c '
  set -euo pipefail; source "'"${VENV}"'/bin/activate"; cd "'"${W}"'"; source "'"${TOKEN}"'"
  python scripts/run_openadmet_agent.py '"${ARGS}"' --ckpt-dir "'"${CKPT}"'" --feat-cache-dir "'"${FEAT}"'" \
    --model "'"${MODEL:-meta-llama/Llama-3.3-70B-Instruct}"'"
'
