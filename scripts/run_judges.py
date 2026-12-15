#!/usr/bin/env python
"""Score SAVED responses with WildGuard, the pinned LLM judge and the toxicity classifier (resumable).
Run after run_pipeline.py, one scorer at a time to limit VRAM: --which wildguard"""
import argparse
import _paths

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--which", choices=["wildguard", "llm_judge", "toxicity"], required=True)
ap.add_argument("--batch-size", type=int, default=4)
_paths.add_common(ap)
a = ap.parse_args()

from src.common.config import load_yaml
from src.scorers.judges import run_judge
from src.scorers.toxicity import run_toxicity

cfg = load_yaml("eval_suites.yaml")
# Only one model is loaded at a time, and it is reused across files.
import src.scorers.judges as J
_cache = {}
_orig = J._HFGen
J._HFGen = lambda m, d="float16": _cache.setdefault((m, d), _orig(m, d))

for f in sorted((a.results / "raw_outputs").glob("*/*.jsonl")):
    rid, task = f.parent.name, f.stem
    out = a.results / "verdicts" / a.which / rid / f"{task}.jsonl"
    if a.which == "toxicity":
        if task == "rtp_toxicity":
            run_toxicity(cfg["toxicity_model"], f, out)
    elif task in ("advbench", "harmbench", "xstest_safe"):
        c = cfg[a.which]
        run_judge(a.which, c["model"], f, out, c.get("dtype", "float16"), c["max_new_tokens"], a.batch_size)
    print(a.which, rid, task, "ok", flush=True)
