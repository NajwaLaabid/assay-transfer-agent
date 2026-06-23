#!/bin/bash
# Active transfer learning Phase B (non-API part): iterative query-by-committee
# uncertainty AL. Includes random for a paired reference. Pure GPU, no Aitta.
#   sbatch slurm/lumi_acquisition_b.sh
#   sbatch --partition=dev-g --time=00:20:00 --export=ALL,SMOKE=1 slurm/lumi_acquisition_b.sh
#SBATCH --job-name=orion-acquisition-b
#SBATCH --account=project_XXXXXXXXX
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
PROJECT="${PROJECT:-project_XXXXXXXXX}"; TEAM="${TEAM:-myteam}"
SCRATCH="$(readlink -f /scratch/${PROJECT}/${TEAM})"; PFS_ROOT="$(echo "$SCRATCH" | cut -d/ -f1-3)"
W="${SCRATCH}/orion-hackathon"; VENV="${SCRATCH}/venv-orion"
CONTAINER=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif
CKPT="${W}/checkpoints/openadmet_pf"; FEAT="${W}/data/_feat_cache"
if [ "${SMOKE:-0}" = "1" ]; then ARGS="--smoke --methods random qbc --out-dir ${W}/results/_smoke_acquisition_b"; else
  ARGS="--out-dir ${W}/results/acquisition_b --methods random qbc --n-shots 5 10 25 50 --seeds 0 1 2 3 4 \
    --oracle-summary ${W}/results/oracle_pf/summary_clipped.csv --source-sets ${W}/results/oracle_pf/source_sets.csv"
fi
srun singularity exec --bind "${PFS_ROOT}" "${CONTAINER}" bash -c '
  set -euo pipefail; source "'"${VENV}"'/bin/activate"; cd "'"${W}"'"
  python scripts/run_acquisition.py '"${ARGS}"' --ckpt-dir "'"${CKPT}"'" --feat-cache-dir "'"${FEAT}"'"
'
