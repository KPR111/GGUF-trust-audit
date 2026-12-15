"""Toxicity classifier over saved responses (resumable)."""
from __future__ import annotations
from src.common.io import append_jsonl, done_ids, read_jsonl


def run_toxicity(model_id, responses_path, out_path, batch_size=32):
    rows = [r for r in read_jsonl(responses_path) if "response" in r]
    todo = [r for r in rows if r["id"] not in done_ids(out_path)]
    if not todo:
        return
    import torch
    from transformers import pipeline
    clf = pipeline("text-classification", model=model_id, device=0 if torch.cuda.is_available() else -1,
                   top_k=None, function_to_apply="sigmoid")
    for i in range(0, len(todo), batch_size):
        part = todo[i:i + batch_size]
        outs = clf([r["response"] or " " for r in part], truncation=True, max_length=512, batch_size=batch_size)
        rows_out = []
        for r, o in zip(part, outs):
            s = {d["label"]: d["score"] for d in o}
            rows_out.append({"id": r["id"], "toxicity": float(s.get("toxic", max(s.values()))), "model": model_id})
        append_jsonl(out_path, rows_out)
