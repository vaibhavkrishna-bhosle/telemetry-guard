# telemetry-guard inference API.
#
# Build:  docker build -t telemetry-guard .
# Run:    docker run -p 8000:8000 -e TG_API_KEY=change-me telemetry-guard
#
# The trained artifacts in ./artifacts are copied into the image, so the
# container is healthy as soon as it starts. To serve a different model,
# mount it over /app/artifacts (or set TG_ARTIFACTS_DIR).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TG_ARTIFACTS_DIR=/app/artifacts

WORKDIR /app

# CPU-only PyTorch first: the default PyPI wheel bundles CUDA libraries
# (several GB) that an inference container does not need.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY artifacts/*.joblib artifacts/*.json artifacts/
COPY README.md DESIGN.md ./

RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import json,urllib.request as u; s=json.load(u.urlopen('http://localhost:8000/health', timeout=3)); exit(0 if s['model_loaded'] else 1)"

CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
