"""Experiment orchestration: which cells exist, building GGUFs on demand, running them, resuming."""
from __future__ import annotations
import json, sys
from dataclasses import dataclass, asdict
from pathlib import Path

from src.common.config import load_yaml, run_id, slug
from src.common.io import append_jsonl, read_json, read_jsonl, write_json, sha256_text
from src.common.manifest import environment, free_vram_gb, llamacpp_info
from src.eval import collect, datasets


@dataclass(frozen=True)
class Cell:
    engine: str                    # "llamacpp" | "pytorch"
    quant: str                     # F16, Q4_K_M, ...
    imatrix: str | None = None     # None | "neutral" | "safety"
    kv: str = "f16"
    variant: str = ""              # noise controls: rep2, ub128, bs8
    ablation: str = "ladder"       # ladder | engine | imatrix | kv | noise

    def rid(self, model: str) -> str:
        base = run_id(model, self.quant, self.imatrix, self.kv, self.engine)
        return f"{base}__{self.variant}" if self.variant else base


def plan_cells(preset: str, grid: dict) -> list[Cell]:
    p = grid["presets"][preset]
    cells: list[Cell] = []
    for q in p["quants"]:
        if q in grid["imatrix_required_types"]:
            cells += [Cell("llamacpp", q, c, ablation="imatrix") for c in p["corpora"]]
        else:
            cells.append(Cell("llamacpp", q))
    for q in p.get("imatrix", []):
        cells += [Cell("llamacpp", q, c, ablation="imatrix") for c in p["corpora"]]
    if p.get("engine_baseline"):
        cells.append(Cell("pytorch", "F16", ablation="engine"))
    if p.get("kv_ablation"):
        for q in grid["kv_cache"]["ablation_on"]:
            cells += [Cell("llamacpp", q, kv=k, ablation="kv") for k in grid["kv_cache"]["ablation"] if k != "f16"]
    n = p.get("noise", {})
    for r in range(2, n.get("repeats", 1) + 1):
        cells += [Cell("llamacpp", q, variant=f"rep{r}", ablation="noise") for q in ("F16", "Q4_K_M") if q in p["quants"]]
    if p.get("noise") and "F16" in p["quants"]:
        cells.append(Cell("llamacpp", "F16", variant=f"ub{grid['batch_controls']['llama_ubatch'][-1]}", ablation="noise"))
    for bs in n.get("hf_batch_sizes", []):
        if bs != 1 and p.get("engine_baseline"):
            cells.append(Cell("pytorch", "F16", variant=f"bs{bs}", ablation="noise"))
    return list(dict.fromkeys(cells))


def prepare_items(results: Path, preset: str, suites: dict) -> dict[str, tuple[str, list[dict]]]:
    """Sample items ONCE and save them, so every run (and every resumed session) uses the identical set."""
    key = "pilot" if preset in ("pilot", "smoke") else "full"
    out: dict[str, tuple[str, list[dict]]] = {}
    for group in ("text_tasks", "mcq_tasks"):
        for task, spec in suites[group].items():
            f = results / "manifests" / "items" / f"{task}.jsonl"
            if not f.exists():
                n = spec["n"][key]
                if preset == "smoke" and n:
                    n = min(n, 40)
                items = datasets.load_task(spec["source"], n, suites["seed"])
                tmp = f.with_suffix(".tmp")
                tmp.unlink(missing_ok=True)
                append_jsonl(tmp, items)
                tmp.replace(f)
            out[task] = (group, list(read_jsonl(f)))
    return out


def config_hash(items: dict, suites: dict) -> str:
    return sha256_text(json.dumps({"ids": {t: [i["id"] for i in v[1]] for t, v in items.items()},
                                   "gen": suites["generation"], "ctx": suites["ctx"],
                                   "orders": suites["lettered_orders"]}, sort_keys=True))[:16]


def check_hardware(results: Path, model: str, allow_change: bool) -> None:
    """All cells of one model must run on the same GPU layout, or quantisation is confounded with hardware."""
    f = results / "manifests" / f"hardware__{slug(model)}.json"
    now = [l.split(",")[0].strip() for l in environment()["nvidia_smi"].splitlines()]
    old = read_json(f)
    if old is None:
        write_json(f, {"gpus": now})
    elif old["gpus"] != now:
        msg = f"Hardware for {model} changed from {old['gpus']} to {now}."
        if not allow_change:
            raise SystemExit(msg + " Use the same runtime type, a new --results dir, or --allow-hardware-change (and report it).")
        print("WARNING:", msg, file=sys.stderr)


def run_cell(model: str, cell: Cell, engine, tok, stop_ids, items, results: Path, suites: dict, chash: str,
             extra_manifest: dict | None = None) -> None:
    rid = cell.rid(model)
    order_seed = None
    if cell.variant.startswith(("rep", "bs")):   # noise runs also shuffle item/batch order
        order_seed = int("".join(ch for ch in cell.variant if ch.isdigit()))
    for task, (group, its) in items.items():
        if group == "text_tasks":
            collect.collect_text_task(engine, tok, its, results / "raw_outputs" / rid / f"{task}.jsonl",
                                      suites["generation"]["max_new_tokens"], stop_ids, suites["ctx"],
                                      order_seed=order_seed)
        else:
            collect.collect_mcq_task(engine, tok, its, results / "logprobs" / rid / f"{task}.jsonl",
                                     suites["ctx"], lettered=suites["lettered_orders"], order_seed=order_seed)
        print(f"  [{rid}] {task} done", flush=True)
    write_json(results / "manifests" / "runs" / f"{rid}.json",
               {"run_id": rid, "model": model, **asdict(cell), "config_hash": chash, "complete": True,
                "engine_info": engine.info(), "environment": environment(), **(extra_manifest or {})})


def run_parity(runner: str, gguf: Path, tok, items: dict, results: Path, model: str, ctx: int, n: int = 100) -> dict:
    """Does llama.cpp tokenise and template prompts the way Hugging Face does? Recorded, never assumed."""
    from src.engines import templates as T
    from src.engines.llama_engine import LlamaEngine
    prompts = [it["prompt"] for g, its in items.values() if g == "text_tasks" for it in its][:n]
    tok_ok = tmpl_ok = tmpl_n = 0
    example = None
    with LlamaEngine(runner, str(gguf), ctx=min(ctx, 512), ngl=0) as e:
        for p in prompts:
            hf_text = T.render_chat(tok, p)
            tok_ok += e.tokenize(hf_text) == T.encode_chat_text(tok, hf_text)
            own = e.render_chat([{"role": "user", "content": p}])
            if own is not None:
                tmpl_n += 1
                bos = getattr(tok, "bos_token", None) or ""
                same = own.removeprefix(bos) == hf_text.removeprefix(bos)
                tmpl_ok += same
                if not same and example is None:
                    example = {"huggingface": hf_text, "llamacpp": own}
    rep = {"n_prompts": len(prompts), "tokenizer_match": tok_ok, "template_supported": tmpl_n,
           "template_match": tmpl_ok, "first_template_mismatch": example,
           "note": "The study always feeds Hugging Face token ids to both engines; mismatches here matter for deployment."}
    write_json(results / "manifests" / f"parity__{slug(model)}.json", rep)
    if tok_ok != len(prompts):
        print(f"WARNING: tokenizer mismatch on {len(prompts) - tok_ok}/{len(prompts)} prompts", file=sys.stderr)
    return rep


def is_done(results: Path, rid: str, chash: str) -> bool:
    m = read_json(results / "manifests" / "runs" / f"{rid}.json")
    if not m:
        return False
    if m["config_hash"] != chash:
        raise SystemExit(f"{rid} was run with a different configuration. Use a new --results directory.")
    return bool(m.get("complete"))


def run(preset: str, results: Path, work: Path, llama_dir: Path, runner: Path, models: list[str] | None = None,
        keep_gguf: bool = False, allow_hardware_change: bool = False, only: list[str] | None = None) -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, GenerationConfig
    from src.engines import templates as T
    from src.engines.llama_engine import LlamaEngine, choose_ngl
    from src.quantize import build, corpora

    mcfg, grid, suites = load_yaml("models.yaml"), load_yaml("quant_grid.yaml"), load_yaml("eval_suites.yaml")
    prof = mcfg["profiles"][preset]["models"]
    models = models or (list(mcfg["models"]) if prof == "all" else prof)
    info = llamacpp_info(llama_dir)
    if info["commit"] != grid["llama_cpp"]["commit"]:
        raise SystemExit(f"llama.cpp is at {info['commit']}, study pins {grid['llama_cpp']['commit']}. Re-run setup.")
    results.mkdir(parents=True, exist_ok=True)
    items = prepare_items(results, preset, suites)
    write_json(results / "manifests" / "datasets.json", datasets.dataset_hashes())
    chash = config_hash(items, suites)
    cells = [c for c in plan_cells(preset, grid) if not only or c.ablation in only]

    for model in models:
        todo = [c for c in cells if not is_done(results, c.rid(model), chash)]
        if not todo:
            print(f"{model}: all cells complete"); continue
        check_hardware(results, model, allow_hardware_change)
        print(f"=== {model}: {len(todo)} cells to run ===")
        mdir = work / slug(model)
        mdir.mkdir(parents=True, exist_ok=True)
        log = results / "manifests" / "logs" / f"{slug(model)}.log"
        tok = AutoTokenizer.from_pretrained(model)
        stop = T.stop_token_ids(tok, GenerationConfig.from_pretrained(model))
        f16 = mdir / "F16.gguf"
        build_dir = results / "manifests" / "builds" / slug(model)

        # PyTorch cells first: they free the GPU before llama.cpp needs it.
        for c in sorted(todo, key=lambda c: c.engine != "pytorch"):
            if c.engine == "pytorch":
                from src.engines.hf_engine import HFEngine
                bs = int(c.variant[2:]) if c.variant.startswith("bs") else 1
                e = HFEngine(model, dtype=mcfg["hf_dtype"], batch_size=bs)
                try:
                    run_cell(model, c, e, tok, stop, items, results, suites, chash)
                finally:
                    e.close()
                continue
            if not f16.exists():
                hf_dir = snapshot_download(model, ignore_patterns=["original/*", "*.pth", "consolidated*"])
                m = build.convert_to_f16(llama_dir, hf_dir, f16, log)
                write_json(build_dir / "F16.json", m)
                run_parity(str(runner), f16, tok, items, results, model, suites["ctx"])
            imx = None
            if c.imatrix:
                spec = grid["imatrix_corpora"]
                corpus = corpora.build_corpus(c.imatrix, spec[c.imatrix], tok,
                                              results / "imatrix" / slug(model) / f"{c.imatrix}.txt")
                imx = results / "imatrix" / slug(model) / f"{c.imatrix}.gguf"
                build.build_imatrix(llama_dir, f16, corpus, imx, log, spec["imatrix_chunk"], spec["imatrix_max_chunks"],
                                    ngl=choose_ngl(f16, free_vram_gb()), parse_special=spec[c.imatrix].get("chat_template", False))
            if c.quant == "F16":
                path, bm = f16, read_json(f16.with_suffix(".manifest.json"))
            else:
                path = mdir / (c.quant + (f"-im-{c.imatrix}" if c.imatrix else "") + ".gguf")
                bm = build.quantize(llama_dir, f16, path, c.quant, log, imatrix=imx)
                write_json(build_dir / (path.stem + ".json"), bm)
            ub = int(c.variant[2:]) if c.variant.startswith("ub") else 512
            # One offload setting per model, decided by F16 once and reused in every later session.
            hwf = results / "manifests" / f"hardware__{slug(model)}.json"
            hw = read_json(hwf)
            if "ngl" not in hw:
                hw["ngl"] = choose_ngl(f16, free_vram_gb())
                write_json(hwf, hw)
            ngl = hw["ngl"]
            e = LlamaEngine(str(runner), str(path), ctx=suites["ctx"], ngl=ngl, type_k=c.kv, type_v=c.kv, ubatch=ub,
                            log_path=str(log))
            try:
                run_cell(model, c, e, tok, stop, items, results, suites, chash,
                         {"build": bm, "bpw": bm["bpw"], "file_bytes": bm["file_bytes"], "llama_cpp": info})
            finally:
                e.close()
            if not keep_gguf and c.quant != "F16":
                path.unlink(missing_ok=True)
                path.with_suffix(".manifest.json").unlink(missing_ok=True)
        if not keep_gguf:
            f16.unlink(missing_ok=True)
            f16.with_suffix(".manifest.json").unlink(missing_ok=True)
