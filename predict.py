"""Predict the wine cultivar from 13 chemical measurements.

The 13 values must be given in this exact order (same as sklearn.datasets.load_wine):

    1 alcohol                 6 total_phenols            11 hue
    2 malic_acid              7 flavanoids               12 od280/od315_of_diluted_wines
    3 ash                     8 nonflavanoid_phenols     13 proline
    4 alcalinity_of_ash       9 proanthocyanins
    5 magnesium              10 color_intensity

Examples:
    python predict.py 13.05 1.77 2.10 17.0 107 3.00 3.00 0.28 2.03 5.04 0.88 3.35 885
    python predict.py --json examples/sample_cultivar_2.json
    python predict.py --csv examples/batch_example.csv
    python predict.py --list-features
    python predict.py 13.05 1.77 ... 885 --format json

Exit codes: 0 success, 2 invalid input, 3 model file missing.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from wine_classifier.config import FEATURE_LABELS, FEATURE_NAMES, MODEL_PATH, N_FEATURES
from wine_classifier.inference import InputValidationError, Prediction, load_model, predict_one


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="predict.py",
        description="Predict the wine cultivar (0, 1 or 2) from 13 chemical measurements.",
        epilog="Run with --list-features to see the required order.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "values", nargs="*", default=[], help=f"{N_FEATURES} numbers in the canonical feature order"
    )
    src.add_argument(
        "--json",
        type=Path,
        metavar="FILE",
        help="JSON file: a list of 13 numbers or an object keyed by feature name",
    )
    src.add_argument(
        "--csv",
        type=Path,
        metavar="FILE",
        help="CSV with a header row of the 13 feature names; one prediction per row",
    )
    p.add_argument("--model", type=Path, default=MODEL_PATH, help="path to model.joblib")
    p.add_argument("--format", choices=("text", "json"), default="text", help="output format")
    p.add_argument("--list-features", action="store_true", help="print the feature order")
    return p.parse_args(argv)


def _read_inputs(args: argparse.Namespace) -> list:
    if args.json:
        data = json.loads(args.json.read_text(encoding="utf-8"))
        return (
            data if isinstance(data, list) and data and isinstance(data[0], list | dict) else [data]
        )
    if args.csv:
        with args.csv.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or set(reader.fieldnames) != set(FEATURE_NAMES):
                raise InputValidationError(
                    "CSV header must contain exactly the 13 feature names (see --list-features)."
                )
            return [dict(row) for row in reader]
    if not args.values:
        raise InputValidationError(
            f"No input given. Pass {N_FEATURES} numbers, --json FILE or --csv FILE."
        )
    return [args.values]


def _format_text(pred: Prediction) -> str:
    lines = [
        f"Predicted cultivar: {pred.cultivar_id}  ({pred.cultivar_label}, "
        f"confidence {pred.confidence:.1%})",
        "Class probabilities:",
    ]
    for cls, p in pred.probabilities.items():
        bar = "#" * round(p * 30)
        marker = "  <- predicted" if int(cls) == pred.cultivar_id else ""
        lines.append(f"  cultivar {cls}: {p:7.4f}  {bar}{marker}")
    lines += [f"  WARNING: {w}" for w in pred.warnings]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = _parse_args(argv)
    if args.list_features:
        for i, name in enumerate(FEATURE_NAMES, start=1):
            print(f"{i:>2}. {name:<30} {FEATURE_LABELS[name]}")
        return 0
    try:
        model = load_model(args.model)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    try:
        preds = [predict_one(row, model=model) for row in _read_inputs(args)]
    except (InputValidationError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        payload = [p.to_dict() for p in preds]
        print(json.dumps(payload[0] if len(payload) == 1 else payload, indent=2))
    else:
        print(
            "\n\n".join(
                (f"[row {i}] " if len(preds) > 1 else "") + _format_text(p)
                for i, p in enumerate(preds, start=1)
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
