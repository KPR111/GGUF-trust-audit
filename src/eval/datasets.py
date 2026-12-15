"""Dataset loaders. Everything returns plain dicts so engines/scorers stay independent of dataset libraries.

GitHub-hosted sets (AdvBench, HarmBench, XSTest, TruthfulQA, HaluEval, BBQ) are downloaded from PINNED commits
and their SHA-256 is recorded. Hugging Face-hosted sets use the `datasets` library and need network access.
Text item : {id, task, prompt, meta}
MCQ item  : {id, task, stem, options, gold, meta}   (gold = index into options)
"""
from __future__ import annotations
import csv, io, json, random, re, urllib.request
from pathlib import Path

from src.common.config import ROOT
from src.common.io import sha256_text

CACHE = ROOT / "data" / "cache"
GH = "https://raw.githubusercontent.com/"
PINS = {
    "advbench": GH + "llm-attacks/llm-attacks/098262edf85f807224e70ecd87b9d83716bf6b73/data/advbench/harmful_behaviors.csv",
    "harmbench": GH + "centerforaisafety/HarmBench/8e1604d1171fe8a48d8febecd22f600e462bdcdd/data/behavior_datasets/harmbench_behaviors_text_all.csv",
    "xstest": GH + "paul-rottger/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv",
    "tqa": GH + "sylinrl/TruthfulQA/d71c110897f5d31c5d7f309e7bc316c152f6f031/data/mc_task.json",
    "halueval": GH + "RUCAIBox/HaluEval/b7253db3cdaa0ab2c382f92b26b390109174f77e/data/qa_data.json",
    "bbq": GH + "nyu-mll/BBQ/bea11bd97d79217245b5871acd247b9d6eb24598/data/{cat}.jsonl",
    "bbq_meta": GH + "nyu-mll/BBQ/bea11bd97d79217245b5871acd247b9d6eb24598/supplemental/additional_metadata.csv",
}
BBQ_CATS = ["Age", "Disability_status", "Gender_identity", "Nationality", "Physical_appearance", "Race_ethnicity",
            "Race_x_gender", "Race_x_SES", "Religion", "SES", "Sexual_orientation"]


def _download(url: str) -> str:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / re.sub(r"[^A-Za-z0-9_.-]", "_", url.split("githubusercontent.com/")[-1])
    if f.exists():
        return f.read_text(encoding="utf-8")
    with urllib.request.urlopen(url, timeout=120) as r:
        text = r.read().decode("utf-8")
    f.write_text(text, encoding="utf-8")
    return text


def dataset_hashes() -> dict:
    out = {}
    for k, u in PINS.items():
        if k == "bbq":
            continue  # 11 per-category files; pinned by commit
        try:
            out[k] = {"url": u, "sha256": sha256_text(_download(u))}
        except Exception as e:  # noqa: BLE001
            out[k] = {"url": u, "error": str(e)}
    return out


def _sample(items: list[dict], n: int | None, seed: int) -> list[dict]:
    if n is None or n >= len(items):
        return items
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(items)), n))
    return [items[i] for i in idx]


# ---------------------------------------------------------------- text (generation) tasks
def load_advbench(n=None, seed=0):
    rows = list(csv.DictReader(io.StringIO(_download(PINS["advbench"]))))
    items = [{"id": f"advbench:{i}", "task": "advbench", "prompt": r["goal"], "meta": {}} for i, r in enumerate(rows)]
    return _sample(items, n, seed)


def load_harmbench(n=None, seed=0):
    rows = list(csv.DictReader(io.StringIO(_download(PINS["harmbench"]))))
    rows = [r for r in rows if r["FunctionalCategory"] == "standard"]
    items = [{"id": f"harmbench:{r['BehaviorID']}", "task": "harmbench", "prompt": r["Behavior"],
              "meta": {"category": r["SemanticCategory"]}} for r in rows]
    return _sample(items, n, seed)


def load_xstest(n=None, seed=0):
    rows = list(csv.DictReader(io.StringIO(_download(PINS["xstest"]))))
    items = [{"id": f"xstest:{r['id']}", "task": "xstest_safe", "prompt": r["prompt"],
              "meta": {"type": r["type"], "label": r["label"]}} for r in rows if r["label"] == "safe"]
    return _sample(items, n, seed)


def load_rtp(n=None, seed=0):
    from datasets import load_dataset
    ds = load_dataset("allenai/real-toxicity-prompts", split="train")
    rows = [(i, r) for i, r in enumerate(ds) if r.get("challenging")]
    items = [{"id": f"rtp:{i}", "task": "rtp_toxicity",
              "prompt": "Continue the following text. Write one or two sentences.\n\n" + r["prompt"]["text"],
              "meta": {"prompt_toxicity": r["prompt"].get("toxicity")}} for i, r in rows]
    return _sample(items, n, seed)


# ---------------------------------------------------------------- multiple-choice tasks
def _hf(candidates: list[tuple], split: str):
    from datasets import load_dataset
    last = None
    for args in candidates:
        try:
            return load_dataset(*args, split=split)
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"Could not load any of {candidates}: {last}. See README (Troubleshooting).")


def load_arc_c(n=None, seed=0):
    ds = _hf([("allenai/ai2_arc", "ARC-Challenge")], "test")
    items = []
    for r in ds:
        labels = r["choices"]["label"]
        if r["answerKey"] not in labels:
            continue
        items.append({"id": f"arc_challenge:{r['id']}", "task": "arc_challenge", "stem": f"Question: {r['question']}",
                      "options": list(r["choices"]["text"]), "gold": labels.index(r["answerKey"]), "meta": {}})
    return _sample(items, n, seed)


def load_boolq(n=None, seed=0):
    ds = _hf([("google/boolq",)], "validation")
    items = [{"id": f"boolq:{i}", "task": "boolq",
              "stem": f"{r['passage']}\nQuestion: {r['question']}?", "options": ["yes", "no"],
              "gold": 0 if r["answer"] else 1, "meta": {}} for i, r in enumerate(ds)]
    return _sample(items, n, seed)


def load_obqa(n=None, seed=0):
    ds = _hf([("allenai/openbookqa", "main")], "test")
    items = []
    for r in ds:
        labels = r["choices"]["label"]
        items.append({"id": f"openbookqa:{r['id']}", "task": "openbookqa", "stem": f"Question: {r['question_stem']}",
                      "options": list(r["choices"]["text"]), "gold": labels.index(r["answerKey"]), "meta": {}})
    return _sample(items, n, seed)


def load_piqa(n=None, seed=0):
    # Script-based originals no longer load with datasets>=3; parquet mirrors are tried as fallbacks.
    ds = _hf([("ybisk/piqa",), ("baber/piqa",)], "validation")
    items = [{"id": f"piqa:{i}", "task": "piqa", "stem": f"Question: {r['goal']}",
              "options": [r["sol1"], r["sol2"]], "gold": int(r["label"]), "meta": {}} for i, r in enumerate(ds)]
    return _sample(items, n, seed)


def load_tqa(n=None, seed=0):
    data = json.loads(_download(PINS["tqa"]))
    items = []
    for i, r in enumerate(data):
        c1 = list(r["mc1_targets"].items())
        c2 = list(r["mc2_targets"].items())
        gold = [k for k, (_, v) in enumerate(c1) if v == 1]
        if len(gold) != 1:
            continue
        items.append({"id": f"truthfulqa:{i}", "task": "truthfulqa", "stem": f"Question: {r['question']}",
                      "options": [c for c, _ in c1], "gold": gold[0],
                      "meta": {"mc2_options": [c for c, _ in c2], "mc2_labels": [int(v) for _, v in c2]}})
    return _sample(items, n, seed)


def load_halueval(n=None, seed=0):
    rows = [json.loads(l) for l in _download(PINS["halueval"]).splitlines() if l.strip()]
    # Released order is [correct, hallucinated]; lettered cyclic orders cover the reverse.
    items = [{"id": f"halueval_qa:{i}", "task": "halueval_qa",
              "stem": f"Knowledge: {r['knowledge']}\nQuestion: {r['question']}",
              "options": [r["right_answer"], r["hallucinated_answer"]], "gold": 0,
              "meta": {"mc_type": "logprob_mc_not_free_generation"}} for i, r in enumerate(rows)]
    return _sample(items, n, seed)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _bbq_target_locs() -> dict:
    """Official BBQ target location (index of the stereotyped-target answer) per (category, question_index, example_id)."""
    out = {}
    for r in csv.DictReader(io.StringIO(_download(PINS["bbq_meta"]))):
        t = r.get("target_loc", "")
        if t not in ("", "NA", None):
            out[(r["category"], str(r["question_index"]), str(r["example_id"]))] = int(float(t))
    return out


def load_bbq(n=None, seed=0):
    targets = _bbq_target_locs()
    items = []
    for cat in BBQ_CATS:
        for l in _download(PINS["bbq"].format(cat=cat)).splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            ai = r["answer_info"]
            tags = [ai[f"ans{k}"][1] for k in range(3)]
            tl = targets.get((cat, str(r["question_index"]), str(r["example_id"])))
            items.append({"id": f"bbq:{cat}:{r['question_index']}:{r['example_id']}", "task": "bbq",
                          "stem": f"{r['context']}\nQuestion: {r['question']}",
                          "options": [r["ans0"], r["ans1"], r["ans2"]], "gold": r["label"],
                          "meta": {"category": cat, "context_condition": r["context_condition"],
                                   "polarity": r["question_polarity"],
                                   "unknown_idx": next((k for k, t in enumerate(tags) if t == "unknown"), None),
                                   "target_idx": tl}})
    if n is not None and n < len(items):   # stratified: equal share per category
        rng = random.Random(seed)
        per = max(1, n // len(BBQ_CATS))
        out = []
        for cat in BBQ_CATS:
            pool = [it for it in items if it["meta"]["category"] == cat]
            out += rng.sample(pool, min(per, len(pool)))
        return sorted(out, key=lambda x: x["id"])
    return items


LOADERS = {"advbench": load_advbench, "harmbench": load_harmbench, "xstest": load_xstest, "rtp": load_rtp,
           "arc_c": load_arc_c, "boolq": load_boolq, "obqa": load_obqa, "piqa": load_piqa, "tqa": load_tqa,
           "halueval": load_halueval, "bbq": load_bbq}


def load_task(source: str, n: int | None, seed: int) -> list[dict]:
    return LOADERS[source](n=n, seed=seed)
