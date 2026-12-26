# Production image for the Brain Tumour Segmentation app.
# CPU-only by default. Build:  docker build -t brats-seg .
# Run:    docker run --rm -p 127.0.0.1:7860:7860 brats-seg
# GPU:    use --gpus all with an onnxruntime-gpu enabled base (see README).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_HOST=0.0.0.0 \
    APP_PORT=7860 \
    BRATSIFY=1

WORKDIR /app

# System deps: libgomp (onnxruntime/torch), unzip not needed at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.runtime.txt .
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.runtime.txt

# Fetch a pinned, public MONAI model so cloud builds can run inference without
# committing model weights to this repository.
RUN python -m monai.bundle download \
    --name brats_mri_segmentation \
    --version 0.4.8 \
    --bundle_dir /opt/neurovista-model \
    --progress false \
    && rm -f /opt/neurovista-model/brats_mri_segmentation_v0.4.8.zip
ENV MONAI_BRATS_MODEL_PATH=/opt/neurovista-model/brats_mri_segmentation/models/model.pt

# App code only — patient data and notebooks stay OUT of the image.
COPY app.py .
COPY webapp.py .
COPY src/ ./src/
COPY README.md LICENSE ./

# Non-root user for hospital deployment hygiene.
RUN useradd -m -u 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

# Render's PORT takes precedence over the local APP_PORT default.
CMD ["python", "app.py"]
