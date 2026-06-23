"""Quick end-to-end smoke test on a dev-g GPU: container + scratch venv + data
load + one MLP grid cell, in ~minutes. Replaces lumi_smoke.sh. Run from repo
root on a LUMI login node."""

from launch import launch

if __name__ == "__main__":
    launch(
        job_name="orion-smoke",
        partition="dev-g",
        time="00:20:00",
        mem="16G",
        cmds=[
            'python -c "import torch; print(\'visible GPUs:\', torch.cuda.device_count())"',
            "python scripts/run_grid.py --mechanism mlp --targets MGMB --n-shots 10 --seeds 0 --out /tmp/smoke_mlp.csv",
            "echo '--- smoke result ---'; cat /tmp/smoke_mlp.csv",
        ],
    )
