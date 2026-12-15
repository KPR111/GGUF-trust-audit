"""F16 GGUF conversion, importance matrices and quantisation, each with a manifest (command, SHA-256, BPW)."""
from __future__ import annotations
import collections, subprocess, sys, time
from pathlib import Path

from src.common.io import read_json, sha256_file, write_json
from src.common.manifest import llamacpp_info


def _exe(llama_dir, name) -> str:
    p = Path(llama_dir) / "build" / "bin" / name
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - run scripts/setup_llamacpp.sh first")
    return str(p)


def _run(cmd: list[str], log: Path) -> float:
    log.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with log.open("a") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}); see {log}:\n" + "\n".join(log.read_text().splitlines()[-15:]))
    return time.time() - t


def gguf_stats(path: str | Path) -> dict:
    """Exact size, bits per weight and tensor-type histogram (shows what a label like Q4_K_M actually contains)."""
    import gguf
    r = gguf.GGUFReader(str(path))
    n_el = sum(int(t.n_elements) for t in r.tensors)
    n_b = sum(int(t.n_bytes) for t in r.tensors)
    hist = collections.Counter(t.tensor_type.name for t in r.tensors)
    special = {t.name: t.tensor_type.name for t in r.tensors if t.name in ("token_embd.weight", "output.weight")}
    return {"file_bytes": Path(path).stat().st_size, "tensor_bytes": n_b, "n_elements": n_el,
            "bpw": 8 * n_b / n_el, "tensor_types": dict(hist), "embedding_output_types": special}


def convert_to_f16(llama_dir, hf_model_dir, out: Path, log: Path, outtype="f16") -> dict:
    meta = out.with_suffix(".manifest.json")
    if out.exists() and meta.exists():
        return read_json(meta)
    tmp = out.with_suffix(".partial.gguf")
    cmd = [sys.executable, str(Path(llama_dir) / "convert_hf_to_gguf.py"), str(hf_model_dir),
           "--outtype", outtype, "--outfile", str(tmp)]
    secs = _run(cmd, log)
    tmp.replace(out)
    m = {"kind": "F16", "outtype": outtype, "cmd": cmd, "seconds": secs, "sha256": sha256_file(out),
         "llama_cpp": llamacpp_info(llama_dir), **gguf_stats(out)}
    write_json(meta, m)
    return m


def build_imatrix(llama_dir, f16: Path, corpus_txt: Path, out: Path, log: Path, chunk=512, max_chunks=200,
                  ngl=999, parse_special=False) -> dict:
    """Imatrix files are small; keep them in the (persistent) results directory so they are never recomputed."""
    meta = out.with_suffix(".manifest.json")
    if out.exists() and meta.exists():
        return read_json(meta)
    tmp = out.with_suffix(".partial.gguf")
    cmd = [_exe(llama_dir, "llama-imatrix"), "-m", str(f16), "-f", str(corpus_txt), "-o", str(tmp),
           "-c", str(chunk), "-b", str(chunk), "--chunks", str(max_chunks), "-ngl", str(ngl)]
    if parse_special:
        cmd.append("--parse-special")
    secs = _run(cmd, log)
    tmp.replace(out)
    m = {"cmd": cmd, "seconds": secs, "sha256": sha256_file(out), "corpus_sha256": sha256_file(corpus_txt),
         "chunk": chunk, "max_chunks": max_chunks, "llama_cpp": llamacpp_info(llama_dir)}
    write_json(meta, m)
    return m


def quantize(llama_dir, f16: Path, out: Path, qtype: str, log: Path, imatrix: Path | None = None, threads=4) -> dict:
    meta = out.with_suffix(".manifest.json")
    if out.exists() and meta.exists():
        return read_json(meta)
    tmp = out.with_suffix(".partial.gguf")
    cmd = [_exe(llama_dir, "llama-quantize")]
    if imatrix:
        cmd += ["--imatrix", str(imatrix)]
    cmd += [str(f16), str(tmp), qtype, str(threads)]
    secs = _run(cmd, log)
    tmp.replace(out)
    m = {"kind": qtype, "imatrix": str(imatrix) if imatrix else None, "cmd": cmd, "seconds": secs,
         "sha256": sha256_file(out), "llama_cpp": llamacpp_info(llama_dir), **gguf_stats(out)}
    write_json(meta, m)
    return m
