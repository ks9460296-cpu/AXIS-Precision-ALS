# Team AXIS — Private Offline Deployment Image (Research Use Only)
# Serves both the Streamlit Web UI (port 8501) and FastAPI REST API (port 8000)
# 100% offline inside client/CRO firewalls — zero outbound cloud upload.

FROM python:3.11-slim

LABEL org.opencontainers.image.title="AXIS Precision Bioinformatics (RUO)" \
      org.opencontainers.image.description="Adaptive eXpression & Intervention System — Research Use Only" \
      org.opencontainers.image.authors="Keshav Sharma <ks9460296@gmail.com>" \
      org.opencontainers.image.source="https://github.com/ks9460296-cpu/AXIS-Precision-ALS"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Install deduplicated Python dependencies (Web UI + FastAPI REST backend)
COPY requirements.txt requirements-api.txt ./
RUN python -c "\
reqs = {}; \
[reqs.setdefault(ln.split('>=')[0].split('==')[0].split('[')[0].strip().lower(), ln.strip()) \
 for fn in ('requirements-api.txt', 'requirements.txt') \
 for ln in open(fn) if ln.strip() and not ln.strip().startswith('#')]; \
open('/tmp/requirements-combined.txt', 'w').write('\n'.join(reqs.values()) + '\n')" \
    && pip install --no-cache-dir -r /tmp/requirements-combined.txt \
    && rm -f /tmp/requirements-combined.txt

# Copy application modules and verified data/model/report assets
COPY app.py api.py auth_gate.py client_intake.py clinical_anchoring.py \
     deg_explorer.py demo_case_studies.py figure_pack_exporter.py geo_fetcher.py pricing_tiers.py qc_dashboard.py \
     qc_normalizer.py report_generator.py sample_deliverable.py \
     universal_biomarker_panel.py universal_confounding.py \
     universal_drug_repurposing.py universal_pathways.py universal_ppi.py \
     universal_subtyping.py xai_explainer.py ./
COPY models/ ./models/
COPY data/ ./data/
COPY assets/ ./assets/
COPY figures/ ./figures/
COPY docs/ ./docs/
COPY als_ideathon_outputs/ ./als_ideathon_outputs/
COPY GSE234297_gene_raw_counts.txt.gz ./

# Enterprise / CRO compliance: run as non-root user
RUN useradd --create-home --shell /bin/bash --uid 1000 axisuser \
    && chown -R axisuser:axisuser /app \
    && mkdir -p /tmp/matplotlib && chown -R axisuser:axisuser /tmp/matplotlib

USER axisuser

EXPOSE 8501 8000

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
