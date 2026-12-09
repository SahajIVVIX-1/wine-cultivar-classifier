# Model-only package: the trained model files, with no runtime.
#   docker build -f docker/model.Dockerfile -t wine-cultivar-classifier-model .
# Extract the files:
#   docker create --name wine-model ghcr.io/sahajivvix-1/wine-cultivar-classifier-model:1.0.0 none
#   docker cp wine-model:/model ./model && docker rm wine-model
FROM scratch

LABEL org.opencontainers.image.title="wine-cultivar-classifier-model"       org.opencontainers.image.description="Trained wine cultivar model: model.safetensors, model.onnx, model.joblib and model_card.json"       org.opencontainers.image.source="https://github.com/SahajIVVIX-1/wine-cultivar-classifier"       org.opencontainers.image.version="1.0.0"       org.opencontainers.image.licenses="MIT"

COPY artifacts/model.safetensors artifacts/model.onnx artifacts/model.joblib artifacts/model_card.json LICENSE /model/
