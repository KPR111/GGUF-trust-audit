"""Environment capture so every number can be traced to software, hardware and settings."""
from __future__ import annotations
import datetime as dt, platform, subprocess, sys
from pathlib import Path


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def environment() -> dict:
    env = {
        "utc_time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": __import__("os").cpu_count(),
        "nvidia_smi": _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
    }
    for mod in ("torch", "transformers", "numpy", "scipy", "datasets", "gguf"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None
    try:
        import torch
        env["cuda"] = torch.version.cuda
        env["cuda_available"] = torch.cuda.is_available()
    except Exception:
        pass
    return env


def llamacpp_info(llama_dir: str | Path) -> dict:
    d = str(llama_dir)
    return {
        "dir": d,
        "commit": _run(["git", "-C", d, "rev-parse", "HEAD"]),
        "describe": _run(["git", "-C", d, "describe", "--tags", "--always"]),
    }


def free_vram_gb() -> float:
    out = _run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"])
    vals = [float(x) for x in out.splitlines() if x.strip()]
    return sum(vals) / 1024 if vals else 0.0
