#!/bin/bash
# One-time LUMI setup: build a Python venv ON TOP of the prebuilt ROCm PyTorch
# container (extras: rdkit, xgboost, sklearn, openai, aitta-client). Run ONCE on a
# LUMI login node. The MLP/stack grids need NO Aitta token; only run_agent*.py does
# (set AITTA_API_KEY yourself for agent runs).
#
# The private repo can't `git clone` from LUMI and data/ is gitignored, so PUSH
# code+data from your laptop FIRST via tar-over-ssh, then run this on LUMI:
#
#   # on laptop, from the repo root:
#   tar czf - --exclude=.git --exclude=__pycache__ --exclude=.DS_Store . \
#     | ssh lumi 'mkdir -p /scratch/project_XXXXXXXXX/myuser/orion-hackathon \
#                       && tar xzf - -C /scratch/project_XXXXXXXXX/myuser/orion-hackathon'
#   # then on LUMI:
#   ssh lumi
#   bash /scratch/project_XXXXXXXXX/myuser/orion-hackathon/slurm/lumi_setup.sh
set -euo pipefail

PROJECT="${PROJECT:-project_XXXXXXXXX}"             # hackathon; PhD fallback = project_YYYYYYYYY
USER_LUMI="${USER_LUMI:-myuser}"

# resolve the Lustre symlink so singularity can --bind the real /pfs root
SCRATCH="$(readlink -f /scratch/${PROJECT}/${USER_LUMI})"   # -> /pfs/lustrepN/scratch/...
PFS_ROOT="$(echo "$SCRATCH" | cut -d/ -f1-3)"               # -> /pfs/lustrepN
WORKDIR="${SCRATCH}/orion-hackathon"
VENV="${SCRATCH}/venv-orion"
CONTAINER="/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif"

[ -f "${WORKDIR}/data/openadmet/expansion_data_train.csv" ] || {
  echo "ERROR: ${WORKDIR}/data missing -- push code+data via tar-over-ssh first (see header)."; exit 1; }

# --bind PFS_ROOT makes /scratch WRITABLE inside the container, so the venv builds on
# scratch (without the bind /scratch is read-only in-container and venv creation fails).
# --system-site-packages keeps the container's ROCm torch + numpy visible.
singularity exec --bind "${PFS_ROOT}" "${CONTAINER}" bash -c "
  set -e
  python -m venv --system-site-packages '${VENV}'
  source '${VENV}/bin/activate'
  python -m pip install --upgrade pip
  python -m pip install rdkit xgboost scikit-learn scipy pandas openai aitta-client
  python -c 'import torch,rdkit,xgboost,sklearn,scipy,pandas,numpy,openai,aitta_client; print(\"imports OK; torch\", torch.__version__)'
"
echo "setup done. workdir=${WORKDIR} venv=${VENV}"
echo "next: sbatch slurm/lumi_smoke.sh   (GPU smoke via Slurm, NOT the login node)"
