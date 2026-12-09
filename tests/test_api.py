"""FastAPI /predict endpoint (bonus task)."""

from __future__ import annotations

import pytest

from wine_classifier.config import MODEL_PATH

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run python train.py first")

SAMPLE = {
    "alcohol": 13.05,
    "malic_acid": 1.77,
    "ash": 2.10,
    "alcalinity_of_ash": 17.0,
    "magnesium": 107,
    "total_phenols": 3.00,
    "flavanoids": 3.00,
    "nonflavanoid_phenols": 0.28,
    "proanthocyanins": 2.03,
    "color_intensity": 5.04,
    "hue": 0.88,
    "od280/od315_of_diluted_wines": 3.35,
    "proline": 885,
}


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_predict_ok(client):
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["cultivar_id"] in (0, 1, 2)
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-5


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.pop("proline"),
        lambda s: s.update(proline=-1),
        lambda s: s.update(proline="lots"),
        lambda s: s.update(unexpected=1.0),
    ],
)
def test_predict_validation_errors(client, mutate):
    body = dict(SAMPLE)
    mutate(body)
    assert client.post("/predict", json=body).status_code == 422


def test_batch_and_metadata(client):
    r = client.post("/predict/batch", json={"samples": [SAMPLE, SAMPLE]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2
    feats = client.get("/features").json()
    assert [f["position"] for f in feats] == list(range(1, 14))
    assert client.get("/model").json()["feature_order"][0] == "alcohol"
    assert client.get("/").status_code == 200


def test_out_of_range_input_returns_warning(client):
    body = dict(SAMPLE, color_intensity=5040.0)
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    assert any("color_intensity" in w for w in r.json()["warnings"])
