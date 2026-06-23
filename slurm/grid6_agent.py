"""Agent rows for the 6-target rich grid, mlp8 + mlp19. Needs the Aitta token
(sourced via needs_token). The agent warms the worker before its loop, so the
cold-start 504 is handled. Run from repo root on a LUMI login node."""

from launch import launch, targets_arg

RICH6 = ["LogD", "KSOL", "HLM CLint", "MLM CLint",
         "Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux"]
T = targets_arg(RICH6)

if __name__ == "__main__":
    launch(
        job_name="orion-grid6-agent",
        time="04:00:00",
        needs_token=True,
        cmds=[
            f'python scripts/run_agent_grid.py --mechanism mlp     --targets {T} --out "$OUT/agent_mlp8_rich6_openadmet.csv"',
            f'python scripts/run_agent_grid.py --mechanism poolmlp --targets {T} --out "$OUT/agent_mlp19_rich6_openadmet.csv"',
        ],
    )
