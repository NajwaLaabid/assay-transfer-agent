"""Non-agent few-shot grid (floor/all/random/heuristic) on the 6 data-rich
OpenADMET endpoints, mlp8 + mlp19. Writes *_rich6_* so the 3-target sparse
results are untouched. Run from repo root on a LUMI login node."""

from launch import launch, targets_arg

RICH6 = ["LogD", "KSOL", "HLM CLint", "MLM CLint",
         "Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux"]
T = targets_arg(RICH6)

if __name__ == "__main__":
    launch(
        job_name="orion-grid6",
        time="06:00:00",
        cmds=[
            f'python scripts/run_grid.py --mechanism mlp     --targets {T} --out "$OUT/grid_mlp8_rich6_openadmet.csv"',
            f'python scripts/run_grid.py --mechanism poolmlp --targets {T} --out "$OUT/grid_mlp19_rich6_openadmet.csv"',
        ],
    )
