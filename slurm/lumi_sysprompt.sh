#!/bin/bash
# System-prompt ablation: flat agent x info=full x {terse,persona} head (default already
# = agent_full from the tier-1 run). API-bound -- chain behind other agent jobs.
#   sbatch slurm/lumi_sysprompt.sh
#   sbatch --partition=dev-g --time=00:30:00 --export=ALL,SMOKE=1 slurm/lumi_sysprompt.sh
#SBATCH --job-name=orion-sysprompt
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
OUT="${W}/results/sysprompt_pf"
if [ "${SMOKE:-0}" = "1" ]; then
  COMMON="--smoke --info full --out-dir ${W}/results/_smoke_sysprompt"
  VARIANTS="terse"
else
  COMMON="--info full --out-dir ${OUT} --n-shots 5 10 25 50 --seeds 0 1 2"
  VARIANTS="${VARIANTS:-terse persona}"
fi
srun singularity exec --bind "${PFS_ROOT}" "${CONTAINER}" bash -c '
  set -euo pipefail; source "'"${VENV}"'/bin/activate"; cd "'"${W}"'"; source "'"${TOKEN}"'"
  for V in '"${VARIANTS}"'; do
    python scripts/run_openadmet_agent.py '"${COMMON}"' --system-variant "$V" \
      --ckpt-dir "'"${CKPT}"'" --feat-cache-dir "'"${FEAT}"'" --model "'"${MODEL:-meta-llama/Llama-3.3-70B-Instruct}"'"
  done
'
