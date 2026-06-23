#!/bin/bash
# TDC ADMET few-shot transfer grid -- AGENT row (all 22 tasks LOO, shared-trunk MLP).
# Needs the Aitta token (chmod-600 file on scratch). The agent reads each source
# task's metadata (stage/unit/type/description) and selects sources to pretrain on.
#
#   sbatch slurm/lumi_tdc_agent.sh                                   # full (default)
#   sbatch --export=ALL,INFO=meta_only slurm/lumi_tdc_agent.sh       # ablation: metadata only
#   sbatch --export=ALL,INFO=corr_only slurm/lumi_tdc_agent.sh       # ablation: correlation only
# Output auto-tagged results/agent_mlp_tdc[_<info>].csv
#
#SBATCH --job-name=orion-tdc-agent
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
OUT="${W}/results"
VENV="${SCRATCH}/venv-orion"
TOKEN="${SCRATCH}/aitta_token.sh"
CONTAINER=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif

mkdir -p "${OUT}"
srun singularity exec --bind "${PFS_ROOT}" "${CONTAINER}" bash -c '
  set -euo pipefail
  source "'"${VENV}"'/bin/activate"
  cd "'"${W}"'"
  source "'"${TOKEN}"'"
  python -c "import torch; print(\"visible GPUs:\", torch.cuda.device_count())"
  python scripts/run_tdc_agent_grid.py --info "'"${INFO:-full}"'" '"${COLD:+--cold-start}"'
'
echo "done (info=${INFO:-full} cold=${COLD:-0}) -> ${OUT}/agent_mlp_tdc*.csv"
