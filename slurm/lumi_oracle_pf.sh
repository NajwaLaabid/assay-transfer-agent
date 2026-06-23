#!/bin/bash
# OpenADMET pretrain->finetune HEAVY run: full powerset oracle + floor/ceiling/all/
# random/greedy. Emits raw predictions + cached trunk checkpoints (shared with the
# agent job). No Aitta token needed.
#
#   sbatch slurm/lumi_oracle_pf.sh                                  # full
#   sbatch --partition=dev-g --time=00:30:00 --export=ALL,SMOKE=1 slurm/lumi_oracle_pf.sh   # smoke
#
#SBATCH --job-name=orion-oracle-pf
#SBATCH --account=project_XXXXXXXXX
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

PROJECT="${PROJECT:-project_XXXXXXXXX}"
TEAM="${TEAM:-myteam}"
SCRATCH="$(readlink -f /scratch/${PROJECT}/${TEAM})"
PFS_ROOT="$(echo "$SCRATCH" | cut -d/ -f1-3)"
W="${SCRATCH}/orion-hackathon"
VENV="${SCRATCH}/venv-orion"
CONTAINER=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif

OUT="${W}/results/oracle_pf"
CKPT="${W}/checkpoints/openadmet_pf"
FEAT="${W}/data/_feat_cache"
mkdir -p "${OUT}" "${CKPT}" "${FEAT}"

if [ "${SMOKE:-0}" = "1" ]; then
  ARGS="--smoke --oracle --max-oracle-sets 8 --pretrain-epochs 200 --out-dir ${W}/results/_smoke_pf"
else
  ARGS="--oracle --out-dir ${OUT} --n-shots 5 10 25 50 --seeds 0 1 2 3 4 --oracle-seeds ${ORACLE_SEEDS:-0 1 2}"
fi

srun singularity exec --bind "${PFS_ROOT}" "${CONTAINER}" bash -c '
  set -euo pipefail
  source "'"${VENV}"'/bin/activate"
  cd "'"${W}"'"
  python -c "import torch; print(\"GPUs:\", torch.cuda.device_count())"
  python scripts/run_oracle_pf.py '"${ARGS}"' --ckpt-dir "'"${CKPT}"'" --feat-cache-dir "'"${FEAT}"'"
'
echo "done -> ${OUT}"
