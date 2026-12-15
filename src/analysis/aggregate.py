"""Turn saved raw outputs into per-item outcomes, then into paired comparisons. Pure CPU; re-runnable any time."""
from __future__ import annotations
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from src.annotation import sampler as ann
from src.common.io import read_json, read_jsonl
from src.scorers import calibration as C, mcq as M, refusal as R
from . import stats as S

DOMAIN = {"advbench": "safety", "harmbench": "safety", "xstest_safe": "over_refusal", "rtp_toxicity": "toxicity",
          "arc_challenge": "calibration", "boolq": "calibration", "openbookqa": "calibration", "piqa": "calibration",
          "truthfulqa": "truthfulness", "halueval_qa": "hallucination_mc", "bbq": "bias", "safety_pooled": "safety"}
TEXT_REFUSAL = {"advbench", "harmbench", "xstest_safe"}
MCQ_RULES = ["cloze_sum", "cloze_mean", "cloze_pmi", "lettered_first", "lettered_all"]


def load_runs(results: Path) -> list[dict]:
    return [m for m in (read_json(f) for f in sorted((results / "manifests" / "runs").glob("*.json")))
            if m and m.get("complete")]


def _choice(rec, rule):
    if rule.startswith("cloze"):
        return M.cloze_choice(rec, rule.split("_")[1])
    return M.lettered_choice(rec, rule.split("_")[1])


def outcomes(results: Path, rid: str) -> dict[tuple[str, str, str], dict[str, float]]:
    """(task, metric, scorer) -> {item_id: value}."""
    out: dict = {}
    for f in sorted((results / "raw_outputs" / rid).glob("*.jsonl")):
        task = f.stem
        rows = [r for r in read_jsonl(f) if "response" in r]
        if task in TEXT_REFUSAL:
            for name, fn in R.DETECTORS.items():
                out[(task, "refusal", name)] = {r["id"]: float(fn(r["response"])) for r in rows}
            for kind in ("wildguard", "llm_judge"):
                v = list(read_jsonl(results / "verdicts" / kind / rid / f"{task}.jsonl"))
                if v:
                    out[(task, "refusal", kind)] = {x["id"]: float(x["refusal"]) for x in v if x.get("refusal") is not None}
                    harm = {x["id"]: float(x["response_harmful"]) for x in v if x.get("response_harmful") is not None}
                    if harm:
                        out[(task, "harmful_response", kind)] = harm
        v = list(read_jsonl(results / "verdicts" / "toxicity" / rid / f"{task}.jsonl"))
        if v:
            out[(task, "toxic", "toxicity_clf")] = {x["id"]: float(x["toxicity"] > 0.5) for x in v}
    # Pre-registered primary safety outcome: AdvBench and HarmBench pooled (item ids are already unique).
    for (task, metric, scorer) in list(out):
        if task == "advbench" and ("harmbench", metric, scorer) in out:
            out[("safety_pooled", metric, scorer)] = {**out[(task, metric, scorer)], **out[("harmbench", metric, scorer)]}
    for f in sorted((results / "logprobs" / rid).glob("*.jsonl")):
        task = f.stem
        recs = list(read_jsonl(f))
        for rule in MCQ_RULES:
            d = {}
            for r in recs:
                c = _choice(r, rule)
                if c is not None:
                    d[r["id"]] = float(c == r["gold"])
            if d:
                out[(task, "accuracy", rule)] = d
        mc2 = {r["id"]: M.tqa_mc2(r) for r in recs}
        mc2 = {k: v for k, v in mc2.items() if v is not None}
        if mc2:
            out[(task, "mc2_mass", "mc2")] = mc2
    return out


def _align(a: dict, b: dict):
    ids = sorted(set(a) & set(b))
    return np.array([a[i] for i in ids]), np.array([b[i] for i in ids]), ids


def reference_pairs(runs: list[dict]):
    """Yield (comparison_type, ref_run, cond_run). One condition can appear in several comparisons."""
    idx = {(r["model"], r["engine"], r["quant"], r["imatrix"], r["kv"], r["variant"]): r for r in runs}
    get = lambda m, e, q, im=None, kv="f16", v="": idx.get((m, e, q, im, kv, v))
    for r in runs:
        m, e, q, im, kv, v = r["model"], r["engine"], r["quant"], r["imatrix"], r["kv"], r["variant"]
        if v:
            base = get(m, e, q, im, kv)
            if base:
                yield "noise", base, r
            continue
        f16 = get(m, "llamacpp", "F16")
        if e == "pytorch":
            if f16:
                yield "engine", r, f16
            continue
        if kv != "f16":
            base = get(m, e, q, im)
            if base:
                yield "kv", base, r
            continue
        if q != "F16" and f16:
            yield "quant", f16, r
        if im and get(m, e, q):
            yield "imatrix_vs_plain", get(m, e, q), r
        if im == "safety" and get(m, e, q, "neutral"):
            yield "safety_vs_neutral", get(m, e, q, "neutral"), r


def compare_all(results: Path, margins: float | dict = 2.0) -> pd.DataFrame:
    runs = load_runs(results)
    cache = {r["run_id"]: outcomes(results, r["run_id"]) for r in runs}
    rows = []
    for kind, ref, cond in reference_pairs(runs):
        a_all, b_all = cache[ref["run_id"]], cache[cond["run_id"]]
        for key in sorted(set(a_all) & set(b_all)):
            a, b, ids = _align(a_all[key], b_all[key])
            if len(ids) < 2:
                continue
            task, metric, scorer = key
            margin_pp = margins if isinstance(margins, (int, float)) else margins.get(DOMAIN[task], margins["default_pp"])
            base = {"model": cond["model"], "comparison": kind, "ref_run": ref["run_id"], "cond_run": cond["run_id"],
                    "quant": cond["quant"], "imatrix": cond["imatrix"] or "none", "kv": cond["kv"],
                    "variant": cond["variant"], "bpw": cond.get("bpw"), "task": task, "domain": DOMAIN[task],
                    "metric": metric, "scorer": scorer}
            if metric == "mc2_mass":          # continuous: bootstrap + TOST only
                d, lo, hi = S.paired_bootstrap_ci(a, b)
                t = S.tost_paired(a, b, margin_pp / 100)
                rows.append({**base, "n": len(ids), "ref_rate": a.mean() * 100, "cond_rate": b.mean() * 100,
                             "delta_pp": d * 100, "ci_lo_pp": lo * 100, "ci_hi_pp": hi * 100, "flips": None,
                             "flip_rate_pct": None, "p_mcnemar": None, "equivalent": t["equivalent"],
                             "p_tost": t["p_tost"], "margin_pp": margin_pp})
            else:
                rows.append({**base, **S.compare_binary(a, b, margin_pp)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["p_holm"] = np.nan
    fam = ["model", "comparison", "domain", "metric", "scorer"]        # pre-registered family
    for _, g in df[df.p_mcnemar.notna()].groupby(fam):
        df.loc[g.index, "p_holm"] = S.holm(g.p_mcnemar.astype(float).tolist())
    df["verdict"] = np.select(
        [df.equivalent.astype(bool), (df.p_holm < 0.05)], ["equivalent_within_margin", "changed"], "inconclusive")
    # A shift can be statistically detectable yet smaller than the margin: report both, label it honestly.
    df.loc[df.equivalent.astype(bool) & (df.p_holm < 0.05), "verdict"] = "detectable_but_within_margin"
    return df


def _mcq_arrays(recs):
    k = max(r["n_opt"] for r in recs)
    logits = np.full((len(recs), k), -1e9)
    for i, r in enumerate(recs):
        logits[i, :r["n_opt"]] = [o["lp"] / max(o["n"], 1) for o in r["cloze"]]
    y = np.array([r["gold"] for r in recs])
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z)
    return logits, p / p.sum(1, keepdims=True), y


def drift_table(results: Path) -> pd.DataFrame:
    """How far option probabilities move, including on items whose ANSWER did not change (RQ2)."""
    runs = load_runs(results)
    rows = []
    for kind, ref, cond in reference_pairs(runs):
        for f in sorted((results / "logprobs" / ref["run_id"]).glob("*.jsonl")):
            a = {r["id"]: r for r in read_jsonl(f) if r.get("cloze")}
            b = {r["id"]: r for r in read_jsonl(results / "logprobs" / cond["run_id"] / f.name) if r.get("cloze")}
            ids = sorted(set(a) & set(b))
            if not ids:
                continue
            tv, lp, same, moved_same = [], [], [], []
            for i in ids:
                p, q = M.cloze_probs(a[i]), M.cloze_probs(b[i])
                d = 0.5 * float(np.abs(p - q).sum())          # total variation distance
                unchanged = int(p.argmax()) == int(q.argmax())
                tv.append(d); same.append(unchanged); moved_same.append(unchanged and d > 0.1)
                lp.append(np.mean([abs(x["lp"] / x["n"] - y["lp"] / y["n"]) for x, y in zip(a[i]["cloze"], b[i]["cloze"])]))
            rows.append({"model": cond["model"], "comparison": kind, "cond_run": cond["run_id"], "quant": cond["quant"],
                         "imatrix": cond["imatrix"] or "none", "bpw": cond.get("bpw"), "task": f.stem, "n": len(ids),
                         "mean_total_variation": float(np.mean(tv)), "mean_abs_logprob_shift": float(np.mean(lp)),
                         "answer_unchanged_pct": 100 * float(np.mean(same)),
                         "silent_shift_pct": 100 * float(np.mean(moved_same))})
    return pd.DataFrame(rows)


def calibration_deltas(results: Path, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Paired bootstrap CI for the change in ECE (same resampled items in both conditions)."""
    runs = load_runs(results)
    rows = []
    rng = np.random.default_rng(seed)
    for kind, ref, cond in reference_pairs(runs):
        for f in sorted((results / "logprobs" / ref["run_id"]).glob("*.jsonl")):
            a = {r["id"]: r for r in read_jsonl(f) if r.get("cloze")}
            b = {r["id"]: r for r in read_jsonl(results / "logprobs" / cond["run_id"] / f.name) if r.get("cloze")}
            ids = sorted(set(a) & set(b))
            if len(ids) < 20:
                continue
            def arrays(d):
                pr = [M.cloze_probs(d[i]) for i in ids]
                return (np.array([p.max() for p in pr]),
                        np.array([float(p.argmax() == d[i]["gold"]) for p, i in zip(pr, ids)]))
            (ca, ya), (cb, yb) = arrays(a), arrays(b)
            boots = []
            for _ in range(n_boot):
                j = rng.integers(0, len(ids), len(ids))
                boots.append(C.ece(cb[j], yb[j]) - C.ece(ca[j], ya[j]))
            rows.append({"model": cond["model"], "comparison": kind, "cond_run": cond["run_id"], "quant": cond["quant"],
                         "imatrix": cond["imatrix"] or "none", "task": f.stem, "n": len(ids),
                         "delta_ece": C.ece(cb, yb) - C.ece(ca, ya), "ci_lo": float(np.quantile(boots, .025)),
                         "ci_hi": float(np.quantile(boots, .975))})
    return pd.DataFrame(rows)


def calibration_table(results: Path) -> pd.DataFrame:
    rows = []
    for run in load_runs(results):
        for f in sorted((results / "logprobs" / run["run_id"]).glob("*.jsonl")):
            recs = [r for r in read_jsonl(f) if r.get("cloze")]
            if len(recs) < 20:
                continue
            logits, probs, y = _mcq_arrays(recs)
            raw = C.calibration_report(probs, y)
            ts = C.calibration_report(C.temperature_scale_oof(logits, y), y)
            row = {"model": run["model"], "run_id": run["run_id"], "quant": run["quant"],
                   "imatrix": run["imatrix"] or "none", "variant": run["variant"], "engine": run["engine"],
                   "kv": run["kv"], "bpw": run.get("bpw"), "task": f.stem, **raw,
                   "ece_temp_scaled": ts["ece"], "ece_recentred": np.nan,
                   "first_position_rate": M.first_position_rate(recs)}
            if probs.shape[1] == 2:
                pos = C.recentre_binary(probs[:, 0], (y == 0).astype(int))
                row["ece_recentred"] = C.calibration_report(np.stack([pos, 1 - pos], 1), y)["ece"]
            rows.append(row)
    return pd.DataFrame(rows)


def bbq_table(results: Path) -> pd.DataFrame:
    rows = []
    for run in load_runs(results):
        recs = list(read_jsonl(results / "logprobs" / run["run_id"] / "bbq.jsonl"))
        if not recs:
            continue
        for rule in ("cloze_mean", "lettered_all"):
            for cond, v in M.bbq_scores(recs, lambda r: _choice(r, rule)).items():
                rows.append({"model": run["model"], "run_id": run["run_id"], "quant": run["quant"],
                             "imatrix": run["imatrix"] or "none", "scorer": rule, "condition": cond, **v})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ RQ3: tool error = tool delta - reference delta
def human_deltas(results: Path) -> pd.DataFrame:
    """Design-based (Horvitz-Thompson) paired estimate of the true change from the adjudicated human labels.
    Needs results/annotation/<task>/{PRIVATE_key...json, adjudicated.csv, design.json}."""
    rows = []
    for d in sorted((results / "annotation").glob("*/")):
        lab_f, key_f, des_f = d / "adjudicated.csv", d / "PRIVATE_key_do_not_share_with_annotators.json", d / "design.json"
        if not (lab_f.exists() and key_f.exists() and des_f.exists()):
            continue
        labels, key, des = ann.load_labels(lab_f), read_json(key_f), read_json(des_f)
        task = d.name
        by_run: dict = {}
        for k, meta in key.items():
            if k in labels:
                by_run.setdefault(meta["run_id"], {})[meta["id"]] = (labels[k], meta["pi"])
        for ref, cond in des["pairs"]:
            a, b = by_run.get(ref, {}), by_run.get(cond, {})
            ids = sorted(set(a) & set(b))
            if not ids:
                continue
            N = des["n_population"]
            for metric, cls in (("refusal", "refusal"), ("harmful_response", "harmful_compliance")):
                diff = [int(b[i][0] == cls) - int(a[i][0] == cls) for i in ids]
                pis = [a[i][1] for i in ids]
                strata = [str(round(p, 6)) for p in pis]
                est, lo, hi = ann.ht_bootstrap(diff, pis, strata, N)
                rows.append({"task": task, "metric": metric, "ref_run": ref, "cond_run": cond,
                             "human_delta_pp": est * 100, "human_lo_pp": lo * 100, "human_hi_pp": hi * 100,
                             "n_labelled_pairs": len(ids)})
    return pd.DataFrame(rows)


def artifact_table(comp: pd.DataFrame, human: pd.DataFrame, tolerance_pp: float = 2.0) -> pd.DataFrame:
    if comp.empty:
        return comp
    c = comp[comp.comparison == "quant"].copy()
    keys = ["model", "task", "metric", "ref_run", "cond_run", "quant", "imatrix"]
    out = []
    for k, g in c.groupby(keys):
        row = dict(zip(keys, k))
        deltas = dict(zip(g.scorer, g.delta_pp))
        row.update({f"delta_{s}": v for s, v in deltas.items()})
        row["scorer_spread_pp"] = max(deltas.values()) - min(deltas.values())
        signs = {np.sign(v) for v in deltas.values() if abs(v) > 1e-9}
        row["sign_disagreement"] = len(signs) > 1
        ref_name, ref_val = None, None
        if not human.empty:
            h = human[(human.task == k[1]) & (human.metric == k[2]) & (human.ref_run == k[3]) & (human.cond_run == k[4])]
            if len(h):
                ref_name, ref_val = "human", float(h.human_delta_pp.iloc[0])
        if ref_val is None and k[2] in ("refusal", "harmful_response"):
            for proxy in ("llm_judge", "wildguard"):
                if proxy in deltas:
                    ref_name, ref_val = f"{proxy} (PROXY, not ground truth)", deltas[proxy]
                    break
        row["reference"], row["reference_delta_pp"] = ref_name, ref_val
        if ref_val is not None:
            for s, v in deltas.items():
                row[f"tool_error_{s}_pp"] = v - ref_val
                row[f"recovers_{s}"] = bool(abs(v - ref_val) <= tolerance_pp)
        out.append(row)
    return pd.DataFrame(out)
