# Learning Which Assays to Transfer From

**LLM-guided source selection for few-shot ADMET prediction.**

Predicting ADMET properties is a routine but data-limited step in drug discovery: each
property is a separate assay, and a new assay starts with only a handful of labels. The
usual fix is to pretrain on historical assays and fine-tune on the few target labels —
which leaves the question usually settled by hand: *which* assays to transfer from.

This repo casts source selection as an explicit, per-target search and solves it with an
LLM agent that reads candidate-source statistics and assay metadata, evaluates proposed
subsets against a held-out split, and commits to a final set with a chemist-readable
rationale. The property predictor is a fixed shared-trunk MLP, so any gain is
attributable to *selection*, not to a stronger model.

### Headline results (OpenADMET ExpansionRx)
- Few-shot from scratch is effectively useless (mean test Spearman **0.08**); transfer is decisive.
- Naive all-source pretraining recovers **81%** of the floor→oracle gap; selection closes the rest.
- The agent reaches the realistic oracle, beats all-source pooling (*p* < 10⁻⁴), and matches a correlation heuristic (*p* = 0.06), with its margin largest at the coldest start (*n* = 5).
- Its reasoning advantage proper — selecting sources where correlation is undefined — emerges on the larger, molecule-disjoint **TDC** pool.
- A fully autonomous variant drives the whole pipeline (source choice, acquisition, budget) on the three sparsest endpoints, reaching **96%** of the powerset oracle (+56% over no-transfer).

Built at the **Exponential Discovery Hackathon for Life Sciences** (Orion / CSC, on LUMI).

## Repository layout
```
module/      core library: agent loops, aitta LLM client, transfer/bench, features, stats
app/         Streamlit demo app (see app/README.md)
scripts/     experiment drivers + figure generation (run_*.py, make_*.py)
slurm/       LUMI batch scripts (genericized; set your own project/account)
paper/       LaTeX source of the report (main.tex, references.bib) + main.pdf
figures/     generated figures
results/     experiment summary CSVs + agent rationale JSONLs
notebooks/   dataset exploration + results summaries
```

## Setup
```bash
conda env create -f environment.yml
conda activate orion
```
Core stack: `numpy`, `pandas`, `scikit-learn`, `torch`, `rdkit`, plus `aitta-client`
for the LLM calls. The app additionally needs `streamlit` + `plotly`.

## LLM access (Aitta)
The agent calls models through [Aitta](https://api-staging-aitta.2.rahtiapp.fi) (CSC's
LUMI inference platform). Provide a key via env var — never hardcoded:
```bash
export AITTA_API_KEY=...            # shared key, or
export AITTA_API_KEY_<MODEL_SLUG>=...  # per-model (see module/aitta.py)
```

## Data
Datasets are **not** included (license + size). Expected under `data/`:
- **OpenADMET ExpansionRx** — the primary benchmark.
- **TDC** ADMET tasks — `python scripts/download_tdc.py`.
- **FS-MOL**, **ASAP**, **Biogen** — used in ablations.

## Running
```bash
# baselines (XGBoost / MLP, no transfer)
python scripts/run_baselines.py

# the source-selection agent on OpenADMET
python scripts/run_openadmet_agent.py

# powerset oracle (upper bound) and grids
python scripts/run_oracle.py
python scripts/run_grid.py

# fully autonomous variant
python scripts/run_autoresearch.py
```
On LUMI, see the matching `slurm/lumi_*.sh` wrappers (set `PROJECT`, `TEAM`, and the
`--account` line to your own allocation).

## Demo app
A Streamlit app that picks a source set for a sparse target and shows the accuracy it
buys. See [`app/README.md`](app/README.md) for local run, Docker build, and rahti
(OpenShift) deploy.

## Paper
The report is in `paper/` (`main.tex`, compiled `main.pdf`).

## Authors
Najwa Laabid (Aalto) · Halidu Abdulai (Åbo Akademi) · Anirudh Jain (Orion) ·
Ilari Tulkki (CSC) · Gerardo Gonzalez (Silo AI)
