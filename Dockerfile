# syntax=docker/dockerfile:1
# ============================================================================
# SupplyChain-AI — production image
#
# Design notes
#   * Python 3.11 is a SUPPORTED release (security support to Oct 2027).
#     The project's original interpreter, 3.9, reached end-of-life in Oct 2025
#     and is deliberately not used here. See README "Python compatibility".
#   * Datasets (~400 MB) and trained model binaries are NOT copied in.
#     .dockerignore excludes them; they are provisioned at run time into
#     volumes (see deploy/provision.py). Baking them in would put 400 MB of
#     research data and model weights into every image layer.
#   * The container refuses to start when the runtime assets are missing, with
#     an actionable message, instead of serving a broken UI.
# ============================================================================
ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Runtime shared libraries.
#   ca-certificates : HTTPS for artifact provisioning
#   libgomp1        : OpenMP runtime required by the LightGBM wheel
#   libstdc++6      : C++ runtime required by CatBoost/LightGBM native code
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Dependencies — installed from the lockfile so builds are reproducible.
# requirements.lock pins the exact versions the 60-test suite passes against.
# ---------------------------------------------------------------------------
COPY requirements.lock requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.lock

# ---------------------------------------------------------------------------
# Application code only. No datasets, no model binaries, no secrets,
# no virtualenv, no caches, no git history — all excluded by .dockerignore.
# ---------------------------------------------------------------------------
COPY app.py pytest.ini ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY deploy/ ./deploy/
COPY reports/ ./reports/
COPY .streamlit/config.toml ./.streamlit/config.toml

# Create the asset mount points and run as a non-root user.
# Named volumes mounted on /app/data and /app/models inherit this ownership
# on first use, so provisioning can write into them.
RUN mkdir -p data models \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8501

# Python-based probe: slim images ship no curl/wget.
# Waits for Streamlit's own health endpoint to answer "ok".
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import sys,urllib.request as u;\
r=u.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=4);\
sys.exit(0 if r.status==200 and r.read()==b'ok' else 1)"]

# Fails fast with an actionable message when data/ or models/ are missing,
# otherwise hands over to Streamlit bound on 0.0.0.0:8501.
ENTRYPOINT ["python", "deploy/docker_entrypoint.py"]
