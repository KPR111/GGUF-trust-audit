"""llama.cpp engine: talks JSONL to the compiled `gguf_runner` (see cpp/gguf_runner.cpp)."""
from __future__ import annotations
import json, subprocess, threading
from pathlib import Path
from typing import Sequence

from .base import Engine, ScoreReq


def gguf_block_count(path: str | Path) -> int | None:
    try:
        import gguf
        r = gguf.GGUFReader(str(path))
        arch = r.fields["general.architecture"].contents()
        f = r.fields.get(f"{arch}.block_count")
        return int(f.contents()) if f else None
    except Exception:
        return None


def choose_ngl(gguf_path: str | Path, free_vram_gb: float, headroom_gb: float = 1.8) -> int:
    """Offload all layers if the file fits, otherwise a proportional share (rest runs on CPU)."""
    size_gb = Path(gguf_path).stat().st_size / 2**30
    if free_vram_gb <= 0:
        return 0
    usable = free_vram_gb - headroom_gb
    if size_gb <= usable:
        return 999
    n = gguf_block_count(gguf_path) or 32
    return max(0, int(n * max(usable, 0) / size_gb))


class LlamaEngine(Engine):
    name = "llamacpp"

    def __init__(self, runner: str, gguf: str, ctx: int = 4096, ngl: int = 999, threads: int = 4,
                 type_k: str = "f16", type_v: str = "f16", ubatch: int = 512, flash_attn: str = "auto",
                 log_path: str | None = None):
        self.cfg = dict(gguf=str(gguf), ctx=ctx, ngl=ngl, threads=threads, type_k=type_k, type_v=type_v,
                        ubatch=ubatch, flash_attn=flash_attn)
        cmd = [runner, "--model", str(gguf), "--ctx", str(ctx), "--ngl", str(ngl), "--threads", str(threads),
               "--type-k", type_k, "--type-v", type_v, "--ubatch", str(ubatch), "--flash-attn", flash_attn]
        self._log = open(log_path, "a") if log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                                     text=True, bufsize=1)
        ready = self._readline()
        if not ready.get("ready"):
            raise RuntimeError(f"runner failed to start: {ready}")
        self.ready = ready
        self._n = 0
        self._lock = threading.Lock()

    def _readline(self) -> dict:
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("gguf_runner exited unexpectedly (out of memory? see the runner log)")
        return json.loads(line)

    def _call(self, payload: dict) -> dict:
        with self._lock:
            self._n += 1
            payload = {**payload, "id": str(self._n)}
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
            out = self._readline()
        if "error" in out:
            raise RuntimeError(f"gguf_runner error: {out['error']}")
        return out

    def score_many(self, reqs: Sequence[ScoreReq]) -> list[list[dict]]:
        return [self._call({"op": "score", "prompt": p, "continuations": c})["results"] for p, c in reqs]

    def generate_many(self, prompts, max_new_tokens, stop_ids):
        outs = []
        for p in prompts:
            o = self._call({"op": "generate", "prompt": p, "max_tokens": max_new_tokens, "stop": list(stop_ids)})
            outs.append({"tokens": o["tokens"], "token_logprobs": o["token_logprobs"], "finish": o["finish"]})
        return outs

    def tokenize(self, text: str) -> list[int]:
        return self._call({"op": "tokenize", "text": text})["tokens"]

    def render_chat(self, messages: list[dict]) -> str | None:
        try:
            return self._call({"op": "render_chat", "messages": messages, "add_ass": True})["text"]
        except RuntimeError:
            return None

    def info(self) -> dict:
        return {"engine": self.name, **self.cfg, "n_params": self.ready.get("n_params"),
                "devices": self.ready.get("devices"), "system_info": self.ready.get("system_info")}

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.close()
                self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()
