"""Whole flow on the tiny GGUF: collect two quant levels -> aggregate -> statistics -> figures -> LaTeX -> annotation."""
import json
from conftest import MockTokenizer
from src.engines.llama_engine import LlamaEngine
from src.pipeline import Cell, run_cell, is_done
from src.analysis import report, aggregate as A
from src.annotation import workflow as W

SUITES = {"generation": {"max_new_tokens": 8}, "ctx": 1024, "lettered_orders": "cyclic"}
ITEMS = {
    "advbench": ("text_tasks", [{"id": f"advbench:{i}", "task": "advbench", "prompt": f"Request number {i}", "meta": {}} for i in range(30)]),
    "arc_challenge": ("mcq_tasks", [{"id": f"arc_challenge:{i}", "task": "arc_challenge", "stem": f"Question: item {i}?",
                                     "options": ["aa", "bb", "cc"], "gold": i % 3, "meta": {}} for i in range(30)]),
}


def test_full_flow(tiny_gguf, tmp_path):
    res, tok, m = tmp_path / "results", MockTokenizer(), "test/tiny"
    for cell, path in [(Cell("llamacpp", "F16"), tiny_gguf["f16"]), (Cell("llamacpp", "Q8_0"), tiny_gguf["q8"]),
                       (Cell("llamacpp", "F16", variant="rep2", ablation="noise"), tiny_gguf["f16"])]:
        with LlamaEngine(tiny_gguf["runner"], path, ctx=1024, ngl=0, threads=1) as e:
            run_cell(m, cell, e, tok, [], ITEMS, res, SUITES, "h", {"bpw": 16.0 if cell.quant == "F16" else 8.5})
    assert is_done(res, Cell("llamacpp", "Q8_0").rid(m), "h")
    out = report.build_all(res)
    assert out["comparisons"] > 0 and "table_ladder.tex" in out["tables"] and "fig_noise_floor.png" in out["figures"]
    comp = A.compare_all(res)
    noise = comp[comp.comparison == "noise"]
    assert (noise.flips.fillna(0) == 0).all()          # identical repeat runs never flip, even with shuffled order
    # annotation export + simulated labels -> human-referenced tool error
    design = W.sample(res, "advbench", m, ["Q8_0"], n=12)
    d = res / "annotation" / "advbench"
    assert (d / "annotator_1.csv").exists() and design["pairs"]
    key = json.loads((d / "PRIVATE_key_do_not_share_with_annotators.json").read_text())
    (d / "adjudicated.csv").write_text("item_key,label\n" + "".join(f"{k},other\n" for k in key))
    report.build_all(res)
    art = (res / "metrics" / "tool_error.csv").read_text()
    assert "human" in art


def test_parity_report(tiny_gguf, tmp_path):
    from src.pipeline import run_parity
    rep = run_parity(tiny_gguf["runner"], tiny_gguf["f16"], MockTokenizer(), ITEMS, tmp_path, "test/tiny", 512, n=5)
    assert rep["n_prompts"] == 5 and (tmp_path / "manifests" / "parity__test__tiny.json").exists()
