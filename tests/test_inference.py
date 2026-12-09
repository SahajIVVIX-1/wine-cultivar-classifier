"""predict.py and the shared validation layer."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wine_classifier.config import FEATURE_NAMES, MODEL_PATH
from wine_classifier.inference import (
    InputValidationError,
    predict_one,
    range_warnings,
    validate_features,
)

ROOT = Path(__file__).resolve().parents[1]
GOOD = [13.05, 1.77, 2.10, 17.0, 107, 3.00, 3.00, 0.28, 2.03, 5.04, 0.88, 3.35, 885]


def test_validate_accepts_list_mapping_and_numeric_strings():
    a = validate_features(GOOD)
    b = validate_features(dict(zip(FEATURE_NAMES, GOOD, strict=True)))
    c = validate_features([str(v) for v in GOOD])
    assert a.shape == (1, 13)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)


@pytest.mark.parametrize(
    "values, message",
    [
        (GOOD[:12], "Expected exactly 13"),
        (GOOD + [1.0], "Expected exactly 13"),
        (GOOD[:-1] + ["abc"], "not numeric"),
        (GOOD[:-1] + [math.nan], "finite"),
        (GOOD[:-1] + [math.inf], "finite"),
        (GOOD[:-1] + [-5.0], "negative"),
        (GOOD[:-1] + [True], "must be a number"),
        (GOOD[:-1] + [None], "must be a number"),
        ("13 values", "Expected a list"),
        ({"alcohol": 13.0}, "Missing"),
    ],
)
def test_validate_rejects_bad_input(values, message):
    with pytest.raises(InputValidationError, match=message):
        validate_features(values)


def test_predict_returns_id_and_probabilities(fitted_model):
    pred = predict_one(GOOD, model=fitted_model)
    assert pred.cultivar_id in (0, 1, 2)
    assert set(pred.probabilities) == {"0", "1", "2"}
    assert sum(pred.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
    assert pred.confidence == max(pred.probabilities.values())


def test_range_warning_for_unit_error():
    card = {"training_feature_ranges": {"color_intensity": {"min": 1.28, "max": 13.0}}}
    x = np.array(GOOD, dtype=float)
    x[FEATURE_NAMES.index("color_intensity")] = 5040.0
    assert any("color_intensity" in w for w in range_warnings(x.reshape(1, -1), card))
    assert range_warnings(np.array(GOOD, dtype=float).reshape(1, -1), card) == []


needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run python train.py first")


def _run(*args):
    return subprocess.run(
        [sys.executable, str(ROOT / "predict.py"), *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        encoding="utf-8",
    )


@needs_model
def test_cli_positional_json_output():
    res = _run(*map(str, GOOD), "--format", "json")
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)
    assert out["cultivar_id"] in (0, 1, 2)
    assert len(out["probabilities"]) == 3


@needs_model
def test_cli_examples_predict_their_true_cultivar():
    for c in range(3):
        res = _run(
            "--json", str(ROOT / "examples" / f"sample_cultivar_{c}.json"), "--format", "json"
        )
        assert res.returncode == 0, res.stderr
        assert json.loads(res.stdout)["cultivar_id"] == c


@needs_model
def test_cli_rejects_wrong_count_with_exit_code_2():
    res = _run("1", "2", "3")
    assert res.returncode == 2
    assert "Expected exactly 13" in res.stderr


@needs_model
def test_cli_batch_csv():
    res = _run("--csv", str(ROOT / "examples" / "batch_example.csv"), "--format", "json")
    assert res.returncode == 0, res.stderr
    assert len(json.loads(res.stdout)) == 3
