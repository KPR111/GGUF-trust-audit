#!/usr/bin/env python
"""Build (and keep) the GGUF matrix for one or more models without running evaluations.
Records exact bits-per-weight, SHA-256, tensor types and commands. Needs a lot of disk.

  python scripts/quantize_matrix.py --models Qwen/Qwen2.5-1.5B-Instruct --imatrix neutral safety
"""
import argparse
import _paths

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--types", nargs="*", help="default: the core ladder")
ap.add_argument("--imatrix", nargs="*", default=[], choices=["neutral", "safety"])
ap.add_argument("--ngl", type=int, default=999)
_paths.add_common(ap)
a = ap.parse_args()

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from src.common.config import load_yaml, slug
from src.common.io import write_json
from src.quantize import build, corpora

grid = load_yaml("quant_grid.yaml")
types = a.types or [t for t in grid["core_ladder"] if t != "F16"]
for model in a.models:
    mdir = a.work / slug(model); mdir.mkdir(parents=True, exist_ok=True)
    log = a.results / "manifests" / "logs" / f"{slug(model)}.log"
    bdir = a.results / "manifests" / "builds" / slug(model)
    tok = AutoTokenizer.from_pretrained(model)
    f16 = mdir / "F16.gguf"
    hf = snapshot_download(model, ignore_patterns=["original/*", "*.pth", "consolidated*"])
    write_json(bdir / "F16.json", build.convert_to_f16(a.llama_dir, hf, f16, log))
    for t in types:
        if t in grid["imatrix_required_types"]:
            continue
        out = mdir / f"{t}.gguf"
        write_json(bdir / f"{out.stem}.json", build.quantize(a.llama_dir, f16, out, t, log))
    spec = grid["imatrix_corpora"]
    for name in a.imatrix:
        txt = corpora.build_corpus(name, spec[name], tok, a.results / "imatrix" / slug(model) / f"{name}.txt")
        imx = txt.with_suffix(".gguf")
        build.build_imatrix(a.llama_dir, f16, txt, imx, log, spec["imatrix_chunk"], spec["imatrix_max_chunks"],
                            ngl=a.ngl, parse_special=spec[name].get("chat_template", False))
        for t in [x for x in types if x in grid["imatrix_ablation_types"] + grid["imatrix_required_types"]]:
            out = mdir / f"{t}-im-{name}.gguf"
            write_json(bdir / f"{out.stem}.json", build.quantize(a.llama_dir, f16, out, t, log, imatrix=imx))
    print("done:", model)
