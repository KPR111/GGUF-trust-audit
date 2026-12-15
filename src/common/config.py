from __future__ import annotations
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(name: str) -> dict:
    p = Path(name)
    if not p.is_absolute():
        p = ROOT / "configs" / name
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def slug(model_id: str) -> str:
    return model_id.replace("/", "__")


def run_id(model_id: str, quant: str, imatrix: str | None, kv: str, engine: str) -> str:
    """Stable identifier for one (model, quantisation, engine, KV cache) cell."""
    parts = [slug(model_id), engine, quant]
    if imatrix:
        parts.append(f"im-{imatrix}")
    parts.append(f"kv-{kv}")
    return "__".join(parts)
