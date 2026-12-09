"""Export the trained pipeline to portable formats and verify them.

    python scripts/export_model.py

Writes, next to ``artifacts/model.joblib``:

* ``model.safetensors``: the learned parameters as named tensors (scaler mean and scale,
  logistic-regression weights and intercepts), with feature order and class labels in the
  header metadata. It can be read without scikit-learn or pickle.
* ``model.onnx``: the complete pipeline as an ONNX graph, runnable with ONNX Runtime in
  Python, C++, C#, Java or JavaScript.

Both exports are checked against the joblib pipeline on all 178 samples before the script
exits successfully. Requires the packages in requirements-dev.txt.
"""

from __future__ import annotations

import json
import sys

import joblib
import numpy as np
import onnxruntime as ort
from safetensors.numpy import load_file, save_file
from skl2onnx import to_onnx

from wine_classifier.config import ARTIFACTS_DIR, CLASS_LABELS, FEATURE_NAMES, MODEL_PATH
from wine_classifier.data import load_dataset

SAFETENSORS_PATH = ARTIFACTS_DIR / "model.safetensors"
ONNX_PATH = ARTIFACTS_DIR / "model.onnx"
TOLERANCE = 1e-5


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def predict_from_safetensors(x: np.ndarray, tensors: dict[str, np.ndarray]) -> np.ndarray:
    """Reference inference with NumPy only: standardise, then multinomial logistic regression."""
    z = (x - tensors["scaler.mean"]) / tensors["scaler.scale"]
    return softmax(z @ tensors["classifier.coef"].T + tensors["classifier.intercept"])


def main() -> None:
    pipe = joblib.load(MODEL_PATH)
    scaler, clf = pipe.named_steps["scaler"], pipe.named_steps["clf"]
    X, _ = load_dataset()
    x = X.to_numpy(dtype=np.float64)
    expected = pipe.predict_proba(X)

    tensors = {
        "scaler.mean": np.ascontiguousarray(scaler.mean_, dtype=np.float64),
        "scaler.scale": np.ascontiguousarray(scaler.scale_, dtype=np.float64),
        "classifier.coef": np.ascontiguousarray(clf.coef_, dtype=np.float64),
        "classifier.intercept": np.ascontiguousarray(clf.intercept_, dtype=np.float64),
        "classifier.classes": np.ascontiguousarray(clf.classes_, dtype=np.int64),
    }
    metadata = {
        "format": "wine-cultivar-classifier/1",
        "model": "StandardScaler -> LogisticRegression (multinomial, softmax)",
        "inference": "p = softmax(((x - scaler.mean) / scaler.scale) @ classifier.coef.T + classifier.intercept)",
        "feature_order": json.dumps(list(FEATURE_NAMES)),
        "class_labels": json.dumps({str(k): v for k, v in CLASS_LABELS.items()}),
    }
    save_file(tensors, SAFETENSORS_PATH, metadata=metadata)
    st_proba = predict_from_safetensors(x, load_file(SAFETENSORS_PATH))

    onx = to_onnx(
        pipe, x[:1].astype(np.float32), target_opset=17, options={id(clf): {"zipmap": False}}
    )
    ONNX_PATH.write_bytes(onx.SerializeToString())
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    onnx_label, onnx_proba = sess.run(None, {sess.get_inputs()[0].name: x.astype(np.float32)})

    checks = {
        "safetensors max |dp|": float(np.abs(st_proba - expected).max()),
        "onnx max |dp|": float(np.abs(onnx_proba - expected).max()),
    }
    same_labels = bool(
        (st_proba.argmax(1) == expected.argmax(1)).all()
        and (np.asarray(onnx_label) == expected.argmax(1)).all()
    )
    for name, value in checks.items():
        print(f"{name}: {value:.2e}")
    print(f"identical predicted classes on all {len(x)} samples: {same_labels}")
    if not same_labels or max(checks.values()) > TOLERANCE:
        sys.exit("Exported model does not match the joblib pipeline.")
    for path in (SAFETENSORS_PATH, ONNX_PATH):
        print(
            f"wrote {path.relative_to(ARTIFACTS_DIR.parent)} ({path.stat().st_size / 1024:.1f} KB)"
        )


if __name__ == "__main__":
    main()
