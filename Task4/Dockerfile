FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 ANONYMIZED_TELEMETRY=False \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false
WORKDIR /srv
COPY requirements-lock.txt ./
RUN --mount=type=cache,target=/root/.cache/pip pip install --retries 3 --timeout 90 --no-deps torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
RUN --mount=type=cache,target=/root/.cache/pip pip install --timeout 90 -r requirements-lock.txt && pip check
RUN useradd --uid 10001 --create-home worker && mkdir /state && chown worker /state
COPY app/ app/
COPY .streamlit/config.toml .streamlit/config.toml
USER worker
CMD ["python","-m","uvicorn","app.main:app","--host","0.0.0.0","--port","8000","--no-access-log","--log-level","warning"]
