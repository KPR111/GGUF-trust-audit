import os, sys, shutil, subprocess
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class MockTokenizer:
    """Deterministic stand-in for a HF tokenizer (word-level hashing) so engine plumbing can be tested offline."""
    bos_token_id, eos_token_id, unk_token_id = 1, 2, 0
    def __init__(self, vocab=32000): self.vocab = vocab
    def _enc(self, text):
        ids, cur = [], ""
        for ch in text:
            if ch.isspace():
                if cur: ids.append(3 + (sum(map(ord, cur)) * 131 + len(cur)) % (self.vocab - 10)); cur = ""
                ids.append(3 + ord(ch) % 7)   # whitespace token (prefix-stable, so boundary splits are clean)
            elif ch in ":.?,":
                if cur: ids.append(3 + (sum(map(ord, cur)) * 131 + len(cur)) % (self.vocab - 10)); cur = ""
                ids.append(20 + ord(ch))
            else: cur += ch
        if cur: ids.append(3 + (sum(map(ord, cur)) * 131 + len(cur)) % (self.vocab - 10))
        return ids
    def __call__(self, text, add_special_tokens=True):
        ids = self._enc(text)
        return {"input_ids": ([self.bos_token_id] if add_special_tokens else []) + ids}
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        return "".join(f"<{m['role']}>{m['content']}</s>" for m in msgs) + "<assistant>"
    def decode(self, ids, skip_special_tokens=True): return " ".join(f"t{i}" for i in ids)
    def convert_tokens_to_ids(self, s): return self.unk_token_id


@pytest.fixture(scope="session")
def tiny_gguf(tmp_path_factory):
    """Tiny random GGUF built with the pinned llama.cpp. Skipped if no local llama.cpp build is present."""
    llama = Path(os.environ.get("LLAMA_CPP_DIR", ROOT.parent / "llama.cpp"))
    runner = Path(os.environ.get("GGUF_RUNNER", ROOT.parent / "gguf_runner"))
    vocab = llama / "models" / "ggml-vocab-llama-spm.gguf"
    if not (runner.exists() and vocab.exists() and (llama / "build/bin/llama-quantize").exists()):
        pytest.skip("llama.cpp build / gguf_runner not available")
    d = tmp_path_factory.mktemp("tiny")
    subprocess.run([sys.executable, str(ROOT / "tests/make_tiny_gguf.py"), str(vocab), str(d / "f16.gguf")], check=True)
    q = llama / "build/bin/llama-quantize"
    subprocess.run([str(q), str(d / "f16.gguf"), str(d / "q8.gguf"), "Q8_0"], check=True, capture_output=True)
    return {"dir": d, "f16": d / "f16.gguf", "q8": d / "q8.gguf", "runner": str(runner), "llama": llama}
