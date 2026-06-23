"""19-pool MLP grid + oracle ceiling on the 3 sparse targets (default
SPARSE_TARGETS). Replaces the old lumi_submit.sh. Run from repo root on a LUMI
login node."""

from launch import launch

if __name__ == "__main__":
    launch(
        job_name="orion-poolmlp",
        time="04:00:00",
        cmds=[
            'python scripts/run_grid.py   --mechanism poolmlp --out "$OUT/grid_mlp19_openadmet.csv"',
            'python scripts/run_oracle.py --mechanism poolmlp --max-k 3 --out "$OUT/oracle_mlp19_openadmet.csv"',
        ],
    )
