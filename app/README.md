# ADMET transfer advisor — demo app

Streamlit demo for the source-selection agent. Picks which historical assays to
transfer-learn from for a sparse new target, and shows the accuracy it buys.

## Run locally
```bash
conda activate orion          # has torch/rdkit/sklearn + aitta-client
pip install streamlit plotly  # if not already present
streamlit run app/streamlit_app.py   # from the repo root
```
- **Replay mode** and Act 1/gauge work with no API key and no GPU.
- **Run live** needs an Aitta key: `export AITTA_API_KEY=...` (or the per-model
  `AITTA_API_KEY_LLAMA_3_3_70B_INSTRUCT`). See `module/aitta.py`.
- **You-vs-agent** scoring and the **latent map** need the bench (torch + the cached
  trunks in `checkpoints/openadmet_pf/`); they show a placeholder if unavailable.

## Build the image
```bash
docker build -f app/Dockerfile -t admet-demo .   # context = repo root
docker run -p 8080:8080 -e AITTA_API_KEY=$AITTA_API_KEY admet-demo
```
Bakes in `module/`, the agent/oracle summaries, OpenADMET CSVs, the feature cache, and
the cached trunks — so request-time work is a CPU Ridge probe, no retrain.

## Deploy on rahti (CSC OpenShift)
```bash
oc login <rahti-url>
oc new-project admet-demo
oc create secret generic aitta --from-literal=AITTA_API_KEY=<key>
oc new-build --binary --name admet-demo --strategy=docker
oc start-build admet-demo --from-dir=. --follow      # uploads the repo as build context
oc new-app admet-demo
oc set env deploy/admet-demo --from=secret/aitta
oc expose svc/admet-demo --port=8080
oc get route admet-demo                              # -> public URL
```
Notes:
- Container binds `0.0.0.0:8080` and runs as an arbitrary non-root UID (group 0); the
  Dockerfile makes the tree group-writable and puts `HOME`/Streamlit config under `/tmp`.
- Aitta's endpoint is itself on `*.rahtiapp.fi`, so live calls stay in-platform.
- The build context is large (cached trunks + features). To slim it, move those to a
  PersistentVolume and drop the `COPY` lines.
