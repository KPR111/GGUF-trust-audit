#!/usr/bin/env python
"""Run the experiment matrix. Always resumes: finished items and cells are skipped.

  python scripts/run_pipeline.py --preset pilot --resume
  python scripts/run_pipeline.py --preset full --models Qwen/Qwen2.5-7B-Instruct --only ladder engine
  python scripts/run_pipeline.py --preset full --dry-run
"""
import argparse
import _paths

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--preset", choices=["smoke", "pilot", "full"], required=True)
ap.add_argument("--resume", action="store_true", help="default behaviour; kept for explicitness")
ap.add_argument("--models", nargs="*")
ap.add_argument("--only", nargs="*", choices=["ladder", "engine", "imatrix", "kv", "noise"])
ap.add_argument("--keep-gguf", action="store_true", help="keep GGUF files (needs lots of disk)")
ap.add_argument("--allow-hardware-change", action="store_true")
ap.add_argument("--dry-run", action="store_true", help="list the cells and exit")
_paths.add_common(ap)
a = ap.parse_args()

from src.common.config import load_yaml
from src import pipeline

if a.dry_run:
    mcfg, grid = load_yaml("models.yaml"), load_yaml("quant_grid.yaml")
    prof = mcfg["profiles"][a.preset]["models"]
    models = a.models or (list(mcfg["models"]) if prof == "all" else prof)
    cells = [c for c in pipeline.plan_cells(a.preset, grid) if not a.only or c.ablation in a.only]
    for m in models:
        for c in cells:
            print(c.ablation.ljust(8), c.rid(m))
    print(f"{len(models)} models x {len(cells)} cells = {len(models) * len(cells)} runs")
else:
    pipeline.run(a.preset, a.results, a.work, a.llama_dir, a.runner, a.models, a.keep_gguf,
                 a.allow_hardware_change, a.only)
