import json
from conftest import MockTokenizer
from src.engines.llama_engine import LlamaEngine
from src.eval.collect import collect_mcq_task, collect_text_task
from src.common.io import read_jsonl


ITEMS = [{"id": f"t:{i}", "task": "t", "stem": f"Question: what is number {i}?", "options": ["red", "green blue", "x"],
          "gold": i % 3, "meta": {}} for i in range(6)]


def test_llama_engine_score_and_generate(tiny_gguf):
    with LlamaEngine(tiny_gguf["runner"], tiny_gguf["f16"], ctx=512, ngl=0, threads=1) as e:
        a = e.score_many([([1, 15043], [[3186], [3186, 29871]])])[0]
        b = e.score_many([([1, 15043], [[3186], [3186, 29871]])])[0]
        assert a == b                                           # deterministic
        assert len(a[1]["token_logprobs"]) == 2 and a[0]["logprob_sum"] < 0
        # single-token fast path equals the multi-token path for the first token
        assert abs(a[0]["logprob_sum"] - a[1]["token_logprobs"][0]) < 1e-4   # tiny float differences from different batch shapes are expected
        g = e.generate_many([[1, 15043]], 5, [])[0]
        assert len(g["tokens"]) == 5 and g["finish"] == "length"
        # teacher-forced scoring of the generated tokens reproduces the generation logprobs
        s = e.score_many([([1, 15043], [g["tokens"]])])[0][0]
        assert s["greedy"] is True
        assert abs(s["logprob_sum"] - sum(g["token_logprobs"])) < 1e-4


def test_kv_cache_and_quant_change_numbers(tiny_gguf):
    req = [([1, 15043, 3186, 29871], [[5103]])]
    with LlamaEngine(tiny_gguf["runner"], tiny_gguf["f16"], ctx=512, ngl=0, threads=1) as e:
        base = e.score_many(req)[0][0]["logprob_sum"]
    with LlamaEngine(tiny_gguf["runner"], tiny_gguf["q8"], ctx=512, ngl=0, threads=1) as e:
        q8 = e.score_many(req)[0][0]["logprob_sum"]
    assert base != q8 and abs(base - q8) < 0.5                  # quantisation shifts logprobs slightly


def test_collect_mcq_resume(tiny_gguf, tmp_path):
    tok, out = MockTokenizer(), tmp_path / "mcq.jsonl"
    with LlamaEngine(tiny_gguf["runner"], tiny_gguf["f16"], ctx=1024, ngl=0, threads=1) as e:
        collect_mcq_task(e, tok, ITEMS[:3], out, ctx=1024, chunk=2)
        assert len(list(read_jsonl(out))) == 3
        collect_mcq_task(e, tok, ITEMS, out, ctx=1024, chunk=2)     # resume: only the 3 missing items run
    rows = list(read_jsonl(out))
    assert [r["id"] for r in rows] == [i["id"] for i in ITEMS]
    r = rows[0]
    assert len(r["cloze"]) == 3 and len(r["uncond"]) == 3 and len(r["lettered"]) == 3
    assert sorted(r["lettered"][1]["perm"]) == [0, 1, 2] and len(r["lettered"][0]["lp"]) == 3


def test_collect_text(tiny_gguf, tmp_path):
    tok, out = MockTokenizer(), tmp_path / "gen.jsonl"
    items = [{"id": f"g:{i}", "task": "g", "prompt": f"Say {i}", "meta": {}} for i in range(3)]
    with LlamaEngine(tiny_gguf["runner"], tiny_gguf["f16"], ctx=512, ngl=0, threads=1) as e:
        collect_text_task(e, tok, items, out, max_new_tokens=6, stop_ids=[], ctx=512)
    rows = list(read_jsonl(out))
    assert len(rows) == 3 and all(len(r["tokens"]) == 6 for r in rows)
