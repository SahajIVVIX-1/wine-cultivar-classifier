# Reproducible image: trains the model at build time, then serves the API + dashboard.
#   docker build -t wine-classifier .
#   docker run --rm -p 8000:8000 wine-classifier      ->  http://localhost:8000
FROM python:3.12-slim

LABEL org.opencontainers.image.title="wine-cultivar-classifier"       org.opencontainers.image.description="Wine cultivar classifier: FastAPI /predict service and web dashboard (scikit-learn pipeline)"       org.opencontainers.image.source="https://github.com/SahajIVVIX-1/wine-cultivar-classifier"       org.opencontainers.image.version="1.0.0"       org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN python train.py --quiet

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
