# syntax=docker/dockerfile:1
# Satu Dockerfile untuk tiga image:
#   api   FastAPI, port 8000          (dipakai compose.yaml)
#   ui    Streamlit, port 8501        (dipakai compose.yaml, tanpa TensorFlow)
#   demo  Gradio, port 7860           (bawaan: docker build -t rps-demo .)
# Versi library diatur di requirements.txt.

FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
RUN useradd --create-home --uid 1001 appuser

# ---------------------------------------------------------------------------
FROM base AS api
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=requirements.txt,target=/tmp/constraints.txt \
    --mount=type=bind,source=api/requirements.txt,target=/tmp/requirements.txt \
    pip install -r /tmp/requirements.txt -c /tmp/constraints.txt
COPY app/ app/
COPY api/ api/
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --retries=3 --start-period=120s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ---------------------------------------------------------------------------
FROM base AS ui
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=requirements.txt,target=/tmp/constraints.txt \
    --mount=type=bind,source=ui/requirements.txt,target=/tmp/requirements.txt \
    pip install -r /tmp/requirements.txt -c /tmp/constraints.txt
COPY .streamlit/ .streamlit/
COPY ui/ ui/
USER appuser
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --retries=3 --start-period=30s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]
CMD ["streamlit", "run", "ui/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

# ---------------------------------------------------------------------------
# Tetap paling akhir supaya "docker build ." menghasilkan demo Gradio.
FROM base AS demo
ENV GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=requirements.txt,target=/tmp/constraints.txt \
    pip install -c /tmp/constraints.txt tensorflow-cpu keras numpy pillow gradio
COPY app/ app/
USER appuser
EXPOSE 7860
CMD ["python", "app/app.py"]
