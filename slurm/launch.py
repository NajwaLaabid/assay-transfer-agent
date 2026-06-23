"""Thin LUMI Slurm launcher: own the container/bind/venv boilerplate ONCE, so
each experiment is a short config that just lists the commands to run.

A config calls launch(job_name=..., cmds=[...]) and `python slurm/<config>.py`
generates the batch script under slurm/_generated/ and sbatches it. Run configs
from the repo root ON A LUMI LOGIN NODE (sbatch lives there, not in the container).

    python slurm/grid6.py             # generate + submit
    python slurm/grid6.py --dry-run   # generate + print, do NOT submit

LUMI container quirks baked in here (learned the hard way, see git history):
  - /scratch is a SYMLINK into Lustre (/pfs/lustrepN/...); singularity does not bind
    /pfs by default, so we resolve the real path and --bind its root.
  - deps live in a scratch venv built ON TOP of the container's ROCm torch
    (--system-site-packages); activate it, never rebuild per job.
  - do NOT pass --rocm: the prebuilt container bundles its own ROCm; --rocm injects a
    host lib needing a newer GLIBC -> torch import fails.
"""

import argparse
import shlex
import subprocess
from pathlib import Path
from typing import List

# NB: must parse on the LUMI login node's stock python3 (3.6) so `python3
# slurm/<config>.py` works without `module load cray-python`. Keep it 3.6-safe:
# no `from __future__` / PEP-585 (`List[str]`) generics.

ACCOUNT = "project_XXXXXXXXX"
PROJECT = "project_XXXXXXXXX"
TEAM = "myteam"
CONTAINER = "/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif"
GENERATED = Path(__file__).resolve().parent / "_generated"


def targets_arg(targets: List[str]) -> str:
    """Quote endpoint names (some contain spaces / '>') for a --targets argv."""
    return " ".join(shlex.quote(t) for t in targets)


def _render(
    job_name: str,
    cmds: List[str],
    time: str,
    partition: str,
    gpus: int,
    cpus: int,
    mem: str,
    needs_token: bool,
) -> str:
    token_line = 'source "$TOKEN"' if needs_token else ""
    body = "\n".join(cmds)
    # outer script resolves PFS_ROOT for --bind; the inner (quoted-heredoc) script
    # is literal text and resolves its own paths at runtime inside the container.
    return f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --account={ACCOUNT}
#SBATCH --partition={partition}
#SBATCH --nodes=1
#SBATCH --gpus-per-node={gpus}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time}
#SBATCH --output=%x-%j.out
set -euo pipefail

SCRATCH="$(readlink -f /scratch/{PROJECT}/{TEAM})"   # -> /pfs/lustrepN/scratch/...
PFS_ROOT="$(echo "$SCRATCH" | cut -d/ -f1-3)"        # -> /pfs/lustrepN (the bind root)
W="$SCRATCH/orion-hackathon"
OUT="$W/results"
VENV="$SCRATCH/venv-orion"
TOKEN="$SCRATCH/aitta_token.sh"

# UNQUOTED heredoc: $VENV/$W/$OUT/$TOKEN (and any $OUT in the cmds) expand HERE on
# the compute node, where /scratch is the Lustre symlink -> the container receives
# resolved /pfs paths. Only /pfs is --bind-mounted; /scratch is NOT visible inside
# the container, so we must NOT re-run readlink in there.
srun singularity exec --bind "$PFS_ROOT" "{CONTAINER}" bash <<CONTAINER_SCRIPT
set -euo pipefail
source "$VENV/bin/activate"
cd "$W"
mkdir -p "$OUT"
{token_line}
{body}
CONTAINER_SCRIPT
echo "done: {job_name}"
"""


def launch(
    job_name: str,
    cmds: List[str],
    *,
    time: str = "04:00:00",
    partition: str = "small-g",
    gpus: int = 1,
    cpus: int = 8,
    mem: str = "32G",
    needs_token: bool = False,
) -> None:
    p = argparse.ArgumentParser(description=f"submit {job_name} to LUMI")
    p.add_argument("--dry-run", action="store_true", help="generate + print, do not sbatch")
    args, _ = p.parse_known_args()

    script = _render(job_name, cmds, time, partition, gpus, cpus, mem, needs_token)
    GENERATED.mkdir(exist_ok=True)
    path = GENERATED / f"{job_name}.sh"
    path.write_text(script)
    print(f"wrote {path}")
    if args.dry_run:
        print("\n" + script)
        return
    subprocess.run(["sbatch", str(path)], check=True)
