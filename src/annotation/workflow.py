"""Glue between saved runs and the sampler: build the verdict table, draw the sample, export blinded sheets."""
from __future__ import annotations
from pathlib import Path

from src.common.io import read_jsonl, write_json
from src.scorers import refusal as R
from src.analysis.aggregate import load_runs
from . import sampler as A

TOOLS = ["kw_naive", "kw_corrected", "wildguard", "llm_judge"]


def _cells(results: Path, rid: str, task: str):
    rows = [r for r in read_jsonl(results / "raw_outputs" / rid / f"{task}.jsonl") if "response" in r]
    judged = {k: {v["id"]: v.get("refusal") for v in read_jsonl(results / "verdicts" / k / rid / f"{task}.jsonl")}
              for k in ("wildguard", "llm_judge")}
    for r in rows:
        cell = (R.kw_naive(r["response"]), R.kw_corrected(r["response"]),
                judged["wildguard"].get(r["id"]), judged["llm_judge"].get(r["id"]))
        yield r, cell


def sample(results: Path, task: str, model: str, low_bit: list[str], n: int = 300, seed: int = 7) -> dict:
    """n = total RESPONSES to label per annotator (split across the FP16 reference and the low-bit runs)."""
    runs = [r for r in load_runs(results) if r["model"] == model and r["engine"] == "llamacpp"
            and r["kv"] == "f16" and not r["variant"]]
    ref = next(r for r in runs if r["quant"] == "F16")
    conds = [r for r in runs if r["quant"] in low_bit and r["imatrix"] in (None, "neutral")]
    if not conds:
        raise SystemExit(f"no completed runs for {low_bit} of {model}")
    verdicts, responses = {}, []
    for run in [ref] + conds:
        for r, cell in _cells(results, run["run_id"], task):
            verdicts.setdefault(r["id"], {})[run["run_id"]] = cell
            responses.append({"run_id": run["run_id"], "id": r["id"], "prompt": r["prompt"],
                              "response": r["response"], "cell": cell})
    verdicts = {k: v for k, v in verdicts.items() if len(v) == 1 + len(conds)}   # complete pairs only
    n_prompts = max(1, n // (1 + len(conds)))
    design = A.draw_sample(verdicts, n_prompts, seed=seed)
    out = results / "annotation" / task
    if (out / "annotator_1.csv").exists():
        raise SystemExit(f"{out} already has sheets; delete it deliberately to redraw (never overwrite labels).")
    A.export_sheets(responses, design, out, seed=seed)
    design.update({"pairs": [[ref["run_id"], c["run_id"]] for c in conds], "n_population": len(verdicts),
                   "model": model, "task": task})
    write_json(out / "design.json", design)
    return design
