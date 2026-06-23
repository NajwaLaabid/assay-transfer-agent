"""Backfill the missing agent row: 19-pool MLP agent on the 3 sparse targets
(MGMB/MBPB/MPPB, run_agent_grid defaults) -> agent_mlp19_openadmet.csv. Completes
the mlp19 agent comparison (previously rich-targets-only). Run from repo root on a
LUMI login node."""

from launch import launch

if __name__ == "__main__":
    launch(
        job_name="orion-agent-mlp19-sparse",
        time="04:00:00",
        needs_token=True,
        cmds=[
            'python scripts/run_agent_grid.py --mechanism poolmlp --out "$OUT/agent_mlp19_openadmet.csv"',
        ],
    )
