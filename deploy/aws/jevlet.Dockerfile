# syntax=docker/dockerfile:1
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch>=2.3,<3'
COPY pyproject.toml config.yaml ./
COPY src/ ./src/
COPY deploy/aws/serve.py /app/serve.py
RUN pip install --no-cache-dir '.[demo]' && mkdir /app/results
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/huggingface \
    MPLCONFIGDIR=/tmp/matplotlib \
    OPENBLAS_NUM_THREADS=1
USER 10001:10001
CMD ["python", "/app/serve.py"]
