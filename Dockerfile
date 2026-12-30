# Image untuk demo Gradio (bukan untuk training)
#   docker build -t rps-demo .
#   docker run --rm -p 7860:7860 rps-demo
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False

WORKDIR /srv

# Hanya library yang dipakai app.py. Versi sama dengan yang dipakai saat training,
# supaya file model .keras bisa dimuat.
RUN pip install \
    "tensorflow-cpu==2.22.1" \
    "keras==3.16.0" \
    "gradio==6.34.0" \
    "numpy==2.4.6" \
    "pillow==13.0.0"

COPY app/app.py app/classifier.py app/
COPY app/models/rps_mobilenetv2.keras app/models/config.json app/models/

RUN useradd --create-home appuser
USER appuser

EXPOSE 7860
CMD ["python", "app/app.py"]
