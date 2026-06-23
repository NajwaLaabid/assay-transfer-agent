"""Re-run the 8-pool MLP grid (sparse + rich6 targets) now that run_grid emits the
`combined{k}` selector (|rho| + MI + Jaccard). Reuses cached trunks, so this is
cheap; overwrites grid_mlp8[_rich6] with the extra method column. Run from repo
root on a LUMI login node."""

from launch import launch, targets_arg

RICH6 = ["LogD", "KSOL", "HLM CLint", "MLM CLint",
         "Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux"]
T = targets_arg(RICH6)

if __name__ == "__main__":
    launch(
        job_name="orion-grid-combined",
        time="04:00:00",
        cmds=[
            'python scripts/run_grid.py --mechanism mlp --out "$OUT/grid_mlp8_openadmet.csv"',
            f'python scripts/run_grid.py --mechanism mlp --targets {T} --out "$OUT/grid_mlp8_rich6_openadmet.csv"',
        ],
    )
