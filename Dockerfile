# Inference service. ONNX Runtime on CPU, no PyTorch, so the image stays small
# and the same model file runs here and on an edge box.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY app/__init__.py app/demo.py app/image.py app/grading.py app/postprocess.py app/predictor.py app/rle.py app/main.py app/
COPY ops/__init__.py ops/registry.py ops/drift.py ops/
COPY models/drift_reference.json models/

RUN useradd --system --uid 10001 steel && chown -R steel /srv
USER steel

# the registry is mounted at runtime, so a new model never needs a new image
ENV MODEL_REGISTRY=/srv/registry DRIFT_REFERENCE=/srv/models/drift_reference.json
EXPOSE 8020
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8020/health', timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8020"]
