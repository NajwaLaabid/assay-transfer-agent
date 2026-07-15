#!/bin/bash
# EVEN-HANDED sandbox acquisition agent on OpenADMET.
# The agent's prompt presents kmedoids / farthest_first / doptimal as equal options (no
# "baseline to beat"), with `seed` in the REPL namespace so calling a heuristic reproduces
# the baseline exactly. Logs the agent's decision per cell (matched_method / self_reported /
# tools_called) -- this is what shows the agent adopting one tool's picks wholesale.
# Writes results/coldstart_sandbox_even -- the agent line in the left panel of the
# cold-start figure. Runs on the same cached trunks as lumi_coldstart_acq_baselines.sh.
# API-bound (Aitta) -- chain behind other agent jobs.
#
#   sbatch slurm/lumi_coldstart_sandbox_even.sh
#   sbatch --partition=dev-g --time=00:30:00 --export=ALL,SMOKE=1 slurm/lumi_coldstart_sandbox_even.sh
#
# Drop --even (see scripts/run_coldstart_sandbox.py) for the k-medoids-anchored prompt,
# which names k-medoids as the baseline to beat.
#
#SBATCH --job-name=orion-coldstart-sandbox-even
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
TOKEN="${W}/aitta_token.sh"
CONTAINER=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif
CKPT="${W}/checkpoints/openadmet_pf"
FEAT="${W}/data/_feat_cache"

if [ "${SMOKE:-0}" = "1" ]; then
  ARGS="--even --smoke"
else
  ARGS="--even --out-dir ${W}/results/coldstart_sandbox_even --n-shots 5 10 25 50 --seeds 0 1 2"
fi

srun singularity exec --bind "${PFS_ROOT}" "${CONTAINER}" bash -c '
  set -euo pipefail; source "'"${VENV}"'/bin/activate"; cd "'"${W}"'"; source "'"${TOKEN}"'"
  python scripts/run_coldstart_sandbox.py '"${ARGS}"' \
    --ckpt-dir "'"${CKPT}"'" --feat-cache-dir "'"${FEAT}"'" \
    --model "'"${MODEL:-meta-llama/Llama-3.3-70B-Instruct}"'"
'
