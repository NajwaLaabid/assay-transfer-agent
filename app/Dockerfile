# Build context = repo root:  oc start-build admet-demo --from-dir=.
# Lean, torch-free image: the request path is pure pandas/plotly over precomputed assets.
FROM python:3.11-slim

ENV HOME=/tmp \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_PORT=8080 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_ENABLE_CORS=false \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# code (module/ only for the torch-free module.aitta used in live mode) + precomputed data
COPY .streamlit/ ./.streamlit/
COPY module/ ./module/
COPY app/ ./app/
COPY results/agent_pf/summary.csv results/agent_pf/selections.jsonl ./results/agent_pf/
COPY results/oracle_pf/summary.csv results/oracle_pf/source_sets.csv ./results/oracle_pf/

# OpenShift runs as an arbitrary non-root UID in group 0 -> make tree group-writable
RUN chgrp -R 0 /app /tmp && chmod -R g=u /app /tmp

EXPOSE 8080
CMD ["streamlit", "run", "app/streamlit_app.py"]
