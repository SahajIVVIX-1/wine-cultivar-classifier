"""Train, evaluate and serialise the wine cultivar classifier.

Usage:
    python train.py            # full run: EDA, CV, selection, test, figures, model.joblib
    python train.py --quiet    # same, minimal logging

Everything is deterministic (random_state=42); re-running reproduces every artifact.
"""

from __future__ import annotations

import argparse
import sys

from wine_classifier.training import run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quiet", action="store_true", help="only print warnings")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    summary = run(verbose=not args.quiet)
    print(f"\nSelected model: {summary['selected_model']}")
    print("Artifacts: artifacts/model.joblib, artifacts/metrics/, artifacts/figures/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
