#!/usr/bin/env python
"""Recompute every metric, table and figure from the saved outputs (CPU only)."""
import argparse
import _paths

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--margin-pp", type=float, default=None)
_paths.add_common(ap)
a = ap.parse_args()

from src.common.config import load_yaml
from src.analysis import report

margins = a.margin_pp or load_yaml("eval_suites.yaml")["equivalence_margins"]
print(report.build_all(a.results, margins))
