# Security Policy

## Scope

This repository is an educational machine-learning project. It contains a model trained on a
public benchmark (the UCI Wine data set), a command-line predictor and a small FastAPI service with
a static dashboard. It stores no personal, financial or medical data, and it uses no secrets,
API keys or credentials.

## Supported versions

| Version | Supported |
|---|---|
| 1.0.x (`main`) | ✅ |
| older commits | ❌ |

## Reporting a vulnerability

Please **do not open a public issue** for security problems.

Report privately through GitHub's
[**Report a vulnerability**](https://github.com/SahajIVVIX-1/wine-cultivar-classifier/security/advisories/new)
form (Security tab → Advisories). Include:

- a description of the issue and its impact;
- steps to reproduce, or a proof of concept;
- the commit hash or version affected.

You can expect an acknowledgement within **7 days**, and an assessment and plan within **30 days**.
Please allow time for a fix before disclosing the issue publicly.

## Security considerations for users

- **Only load model files you trust.** `artifacts/model.joblib` is a pickle. Loading a joblib or pickle
  file can execute arbitrary code, so never replace it with a file from an untrusted source.
  Regenerate it locally with `python train.py` instead.
- **The API is a development server.** `uvicorn api.main:app` has no authentication, rate
  limiting or TLS. Run it on `127.0.0.1` for local use. Before exposing it on a network, put it behind
  a reverse proxy that provides HTTPS, authentication and request limits.
- **Inputs are validated.** `/predict` and `predict.py` reject missing, extra, non-numeric, non-finite
  and negative values, and `/predict/batch` accepts at most 1,000 samples per request. Out-of-range
  values return a warning instead of failing silently.
- **Dependencies are pinned** in `requirements.txt`. Update them regularly and check them with a tool
  such as `pip-audit`.
- **The Docker image runs as a non-root user.**
