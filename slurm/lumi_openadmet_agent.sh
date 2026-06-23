#!/bin/bash
# OpenADMET agent (flat loop) x metadata conditions {full, corr_only, meta_only} under
# the pretrain->finetune bench. Reuses trunk checkpoints from lumi_oracle_pf.sh (same
# --ckpt-dir), so each evaluate is a cheap probe. Needs the Aitta token.
# Best submitted with --dependency=afterok:<oracle_jobid> so checkpoints exist.
#
#   sbatch --dependency=afterok:JOBID slurm/lumi_openadmet_agent.sh           # full
#   sbatch --partition=dev-g --time=00:30:00 --export=ALL,SMOKE=1 slurm/lumi_openadmet_agent.sh
#
#SBATCH --job-name=orion-openadmet-agent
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
TOKEN="${SCRATCH}/aitta_token.sh"
CONTAINER=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif

OUT="${W}/results/agent_pf"
CKPT="${W}/checkpoints/openadmet_pf"
FEAT="${W}/data/_feat_cache"
mkdir -p "${OUT}" "${CKPT}" "${FEAT}"

if [ "${SMOKE:-0}" = "1" ]; then
  ARGS="--smoke --out-dir ${W}/results/_smoke_agent_pf"
else
  ARGS="--out-dir ${OUT} --info ${INFO:-full corr_only meta_only} --n-shots 5 10 25 50 --seeds 0 1 2 3 4"
fi

srun singularity exec --bind "${PFS_ROOT}" "${CONTAINER}" bash -c '
  set -euo pipefail
  source "'"${VENV}"'/bin/activate"
  cd "'"${W}"'"
  source "'"${TOKEN}"'"
  python scripts/run_openadmet_agent.py '"${ARGS}"' --ckpt-dir "'"${CKPT}"'" --feat-cache-dir "'"${FEAT}"'" \
    --model "'"${MODEL:-meta-llama/Llama-3.3-70B-Instruct}"'"
'
echo "done -> ${OUT}"
