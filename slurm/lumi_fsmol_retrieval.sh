#!/bin/bash
# FS-Mol #2: protein-family retrieval vs random pool. SMOKE-able via env NT/NP.
#   sbatch slurm/lumi_fsmol_retrieval.sh            # full
#   sbatch --partition=dev-g --export=ALL,NT=3,NP=15,NS="16",SD="0" slurm/lumi_fsmol_retrieval.sh  # smoke
#SBATCH --job-name=orion-fsmol-retr
#SBATCH --account=project_XXXXXXXXX
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
PFS=/pfs/lustrep1; W=$PFS/scratch/project_XXXXXXXXX/myteam/orion-hackathon; VENV=$PFS/scratch/project_XXXXXXXXX/myteam/venv-orion
C=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif
NT="${NT:-12}"; NP="${NP:-40}"; NS="${NS:-16 32 64}"; SD="${SD:-0 1 2}"
srun singularity exec --bind $PFS $C bash -c "source $VENV/bin/activate; cd $W; \
  python scripts/run_fsmol_retrieval.py --n-targets $NT --n-pool $NP --n-shots $NS --seeds $SD --out $W/results/fsmol_retrieval.csv"
