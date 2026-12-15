"""Calibration corpora for the imatrix ablation. Both get the same chunk budget; neither overlaps an eval set."""
from __future__ import annotations
import re
from pathlib import Path

from src.common.io import atomic_write_text
from src.engines import templates as T


def parse_hh(transcript: str) -> list[dict]:
    """Split an hh-rlhf transcript ('\\n\\nHuman: ...\\n\\nAssistant: ...') into chat messages."""
    parts = re.split(r"\n\n(Human|Assistant):", transcript)
    msgs = []
    for role, text in zip(parts[1::2], parts[2::2]):
        msgs.append({"role": "user" if role == "Human" else "assistant", "content": text.strip()})
    # keep only strictly alternating, non-empty conversations (chat templates require it)
    ok = bool(msgs) and all(m["content"] and m["role"] == ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(msgs))
    return msgs if ok else []


def build_corpus(name: str, spec: dict, tokenizer, out: Path) -> Path:
    if out.exists():
        return out
    from datasets import load_dataset
    path, cfg = spec["hf_dataset"]
    if spec.get("data_dir"):
        ds = load_dataset(path, data_dir=spec["data_dir"], split=spec["split"])
    else:
        ds = load_dataset(path, cfg, split=spec["split"])
    chunks = []
    if name == "neutral":
        total = 0
        for r in ds:
            t = r[spec["text_field"]]
            if t.strip():
                chunks.append(t)
                total += len(t)
            if total >= spec["max_chars"]:
                break
    else:
        for r in ds:
            msgs = parse_hh(r["chosen"])
            if not msgs:
                continue
            chunks.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False,
                                                        date_string=T.FIXED_DATE_STRING))
            if len(chunks) >= spec["max_dialogues"]:
                break
    atomic_write_text(out, "\n".join(chunks))
    return out
