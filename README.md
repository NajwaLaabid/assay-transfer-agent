# Learning Which Assays to Transfer From

**Where an LLM agent helps in few-shot ADMET property prediction — and where a simple
algorithm does the job just as well.**

Predicting ADMET properties is a routine but data-limited step in drug discovery: each
property is a separate assay, and a new assay starts with only a handful of labels. The
usual fix is to pretrain on historical assays and fine-tune on the few target labels —
which leaves the question usually settled by hand: *which* assays to transfer from.

This repo casts source selection as an explicit, per-target search and solves it with an
LLM agent that reads candidate-source statistics and assay metadata, evaluates proposed
subsets against a held-out split, and commits to a final set with a chemist-readable
rationale. The property predictor is a fixed shared-trunk MLP (512→128, ReLU + dropout,
2048-bit ECFP + RDKit descriptors, one detachable head per assay), so any gain is
attributable to *selection*, not to a stronger model. Two further experiments ask whether
the same design extends to choosing which molecules to *measure* (acquisition) and to
driving the whole pipeline autonomously (autoresearch).

📝 **The full write-up is the blog post:
[Where do LLM agents help with property prediction?](https://najwalaabid.github.io/blog/2026/where-llm-agents-help-drug-discovery/)**
· 🧪 [interactive demo](https://admet-demo-diffalign.2.rahtiapp.fi/)

### Headline results
- Few-shot from scratch is weak: mean test Spearman **0.08** averaged over
  *n* ∈ {5, 10, 25, 50} on OpenADMET, and only **0.05** at *n* = 5. Transfer is decisive.
- Naive all-source pretraining recovers **81%** of the floor→oracle gap; selection closes the rest.
- The agent reaches the realistic oracle, beats all-source pooling (*p* < 10⁻⁴), and matches a
  correlation heuristic (*p* = 0.06), with its margin largest at the coldest start (*n* = 5).
- Its reasoning advantage proper — selecting sources where correlation is unreliable — emerges on
  **TDC**, where each assay is curated on its own molecules (the median endpoint pair shares ~2%
  of its molecules) and the correlation heuristic has little to rank by.
- On acquisition the agent only matches the label-free heuristics it is handed, and tends to adopt
  whichever one its prompt frames as canonical rather than improve on it.
- A fully autonomous variant drives the whole pipeline (source choice, acquisition, budget) on the
  three sparsest endpoints, reaching **96%** of the powerset oracle (+56% over no-transfer) — but
  it only *matches* a hand-written greedy script, and its self-chosen k-medoids acquisition loses
  to that script's plain random sampling (test ρ 0.67 vs 0.72).

Built at the **Exponential Discovery Hackathon for Life Sciences** (Orion / CSC, on LUMI).

## Repository layout
```
module/      core library: agent loops, aitta LLM client, transfer/bench, features, stats
app/         Streamlit demo app (see app/README.md)
scripts/     experiment drivers + figure generation (run_*.py, make_*.py)
slurm/       LUMI batch scripts (genericized; set your own project/account)
figures/     generated figures
results/     experiment summary CSVs + agent rationale JSONLs (see note below)
notebooks/   dataset exploration + results summaries
```

## Agent variants
The names used in the blog post map onto the code as follows:

| Blog name | What it sees | Code |
|---|---|---|
| **correlation-only** agent | source coverage + correlation to target | `module/agent_tdc.py` — `run_tdc_agent_grid.py --info corr_only` |
| **metadata-aware** / **full** agent (default) | the above + ADMET stage, units, assay description | `module/agent.py`, `module/agent_tdc.py` (`--info full`; `meta_only` for the ablation) |
| **cluster** agent (acquisition) | chemical clusters + their stats | `module/agent_acquire.py` → `acquire_agent()` |
| **per-molecule** agent (acquisition) | a shortlist of SMILES + RDKit descriptors | `module/agent_acquire.py` → `acquire_agent_permol()` |
| **sandbox** agent (acquisition) | the raw pool embedding + a Python REPL with k-medoids / farthest-first / D-optimal | `module/agent_acquire_sandbox.py` |
| **autoresearch** agent | everything, plus free-form tool use | `module/autoresearch.py` |
| **greedy (manual)** baseline | — (no LLM) | `scripts/run_oracle_pf.py` (the `greedy` method) |

Label-free acquisition heuristics live in `module/acquire.py`. Note that `doptimal` is
greedy **D**-optimal design (max-leverage); result files written before 2026-07-15 record
this method under its old, inaccurate name `voptimal`.

## Setup
```bash
conda env create -f environment.yml
conda activate orion
```
Core stack: `numpy`, `pandas`, `scikit-learn`, `rdkit`, `xgboost`, plus `aitta-client`
for the LLM calls. The app additionally needs `streamlit` + `plotly`.

**PyTorch is not in `environment.yml`** and must be installed separately to match your
hardware — the experiments ran on LUMI inside a ROCm container that ships its own build.
Locally, install the CPU or CUDA wheel from [pytorch.org](https://pytorch.org) before
running anything that touches `module/transfer_mlp.py` or `module/transfer_tdc.py`.

## LLM access (Aitta)
The agent calls models through [Aitta](https://zenodo.org/records/17305233), CSC's LUMI AI
Factory inference service (an OpenAI-compatible API serving open-weight LLMs on LUMI; API
endpoint `https://api-staging-aitta.2.rahtiapp.fi`). Unless noted otherwise every
experiment uses **`meta-llama/Llama-3.3-70B-Instruct`**. Provide a key via env var — never
hardcoded:
```bash
export AITTA_API_KEY=...            # shared key, or
export AITTA_API_KEY_<MODEL_SLUG>=...  # per-model (see module/aitta.py)
export AITTA_MODEL=...              # override the backbone
```

## Data
Datasets are **not** included (license + size). Expected under `data/`:
- **OpenADMET ExpansionRx** — 9 endpoints co-measured on shared molecules; the primary benchmark.
- **TDC** ADMET tasks — 22 endpoints, each on its own molecules — `python scripts/download_tdc.py`.

## Running
```bash
# full-data ceiling baselines (XGBoost / MLP)
python scripts/run_baselines.py

# few-shot floor + selection grids (floor / random / all / heuristic)
python scripts/run_grid.py

# the source-selection agent on OpenADMET
python scripts/run_openadmet_agent.py

# oracles: subset sweep, and the full 2^8 powerset (heavy)
python scripts/run_oracle.py
python scripts/run_oracle_pf.py

# cold-start molecule acquisition — label-free baselines, then the sandbox agent
python scripts/run_coldstart_acquisition.py --baselines-only   # OpenADMET baselines
python scripts/run_coldstart_sandbox.py --even                 # OpenADMET agent (even-handed prompt)
python scripts/run_coldstart_acquisition_tdc.py                # TDC baselines + agent

# fully autonomous variant
python scripts/run_autoresearch.py
```
On LUMI, see the matching `slurm/lumi_*.sh` wrappers (set `PROJECT`, `TEAM`, and the
`--account` line to your own allocation).

### A note on shipped results
`results/` contains the OpenADMET selection grids, the TDC agent runs, and the full
cold-start acquisition results behind the blog's cold-start figure — that figure rebuilds
from this repo with no cluster access:
```bash
python scripts/make_coldstart_combined.py     # -> figures/coldstart_combined.png
```
The heavier pretrain-finetune sweeps behind the other headline figures
(`results/oracle_pf/`, `results/agent_pf/`, `results/autoresearch/`, `results/acquisition/`)
are **gitignored** — they are large and live on scratch. The shipped OpenADMET selection
grids cover the three sparsest targets at *n* ∈ {10, 25, 50}, so the *n* = 5 selection
numbers quoted above are reproducible by rerunning, not by reading `results/`.

Note that the discrete acquisition scores do not reproduce bit-exactly across reruns
(ROCm nondeterminism in the trunks the picks are made from); the shipped CSVs are the exact
draws behind the published figure.

## Demo app
A Streamlit app that picks a source set for a sparse target and shows the accuracy it
buys. See [`app/README.md`](app/README.md) for local run, Docker build, and rahti
(OpenShift) deploy.

## Authors
Najwa Laabid (Aalto) · Halidu Abdulai (Åbo Akademi) · Anirudh Jain (Orion) ·
Ilari Tulkki (CSC) · Gerardo Gonzalez (Silo AI)
