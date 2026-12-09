# Convenience targets (Linux/macOS). Windows users: run the commands in README.md directly.
PY ?= python

.PHONY: install train export predict serve test lint notebook all
install:   ## install runtime + dev dependencies
	$(PY) -m pip install -r requirements-dev.txt
train:     ## run EDA, CV, evaluation and save artifacts/model.joblib
	$(PY) train.py
export:    ## export the model to model.safetensors and model.onnx (verified)
	$(PY) scripts/export_model.py
predict:   ## predict the bundled example
	$(PY) predict.py --json examples/sample_cultivar_0.json
serve:     ## start the API + dashboard on http://127.0.0.1:8000
	uvicorn api.main:app --reload
test:      ## run the test suite
	$(PY) -m pytest
lint:      ## static checks
	ruff check . && ruff format --check .
notebook:  ## regenerate the executed notebook
	$(PY) scripts/build_notebook.py
all: train test lint
