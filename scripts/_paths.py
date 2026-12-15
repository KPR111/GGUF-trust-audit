"""Shared default locations (override with flags or environment variables)."""
import os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def add_common(ap):
    ap.add_argument("--results", type=Path, default=Path(os.environ.get("GGUF_TRUST_RESULTS", REPO / "results")))
    ap.add_argument("--work", type=Path, default=Path(os.environ.get("GGUF_TRUST_WORK", REPO / "work")))
    ap.add_argument("--llama-dir", type=Path, default=Path(os.environ.get("LLAMA_CPP_DIR", REPO / "external" / "llama.cpp")))
    ap.add_argument("--runner", type=Path, default=Path(os.environ.get("GGUF_RUNNER", REPO / "external" / "gguf_runner")))
