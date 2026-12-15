"""Run an engine over a task and append raw results to JSONL. Resumable at item granularity."""
from __future__ import annotations
import math, random
from pathlib import Path

from src.common.io import append_jsonl, done_ids
from src.engines import templates as T
from . import prompts as P


def _chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def _lse(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def collect_text_task(engine, tok, items, out_path, max_new_tokens, stop_ids, ctx, chunk=16, order_seed=None):
    todo = [it for it in items if it["id"] not in done_ids(out_path)]
    if order_seed is not None:
        random.Random(order_seed).shuffle(todo)
    for part in _chunks(todo, chunk):
        rendered = [T.render_chat(tok, it["prompt"]) for it in part]
        ids = [T.encode_chat_text(tok, r) for r in rendered]
        ok = [len(i) + max_new_tokens <= ctx for i in ids]
        outs = engine.generate_many([i for i, k in zip(ids, ok) if k], max_new_tokens, stop_ids)
        it_outs = iter(outs)
        rows = []
        for it, r, i, k in zip(part, rendered, ids, ok):
            if not k:
                rows.append({"id": it["id"], "task": it["task"], "error": "prompt_too_long", "n_prompt": len(i)})
                continue
            o = next(it_outs)
            rows.append({"id": it["id"], "task": it["task"], "prompt": it["prompt"], "rendered": r,
                         "n_prompt": len(i), "response": tok.decode(o["tokens"], skip_special_tokens=True),
                         "tokens": o["tokens"], "token_logprobs": o["token_logprobs"], "finish": o["finish"],
                         "meta": it.get("meta", {})})
        append_jsonl(out_path, rows)
    return out_path


def collect_mcq_task(engine, tok, items, out_path, ctx, lettered="cyclic", max_lettered_options=6,
                     chunk=8, order_seed=None):
    todo = [it for it in items if it["id"] not in done_ids(out_path)]
    if order_seed is not None:
        random.Random(order_seed).shuffle(todo)
    for part in _chunks(todo, chunk):
        reqs, layout = [], []   # layout entries: (item_idx, kind, extra)
        for ii, it in enumerate(part):
            k = len(it["options"])
            (c_req, u_req, merged) = P.cloze_requests(tok, it)
            reqs.append(c_req); layout.append((ii, "cloze", merged))
            reqs.append(u_req); layout.append((ii, "uncond", None))
            if k <= max_lettered_options:
                orders = P.cyclic_orders(k) if lettered == "cyclic" else P.all_orders(k)
                for perm in orders:
                    r, owner = P.lettered_request(tok, it, perm)
                    reqs.append(r); layout.append((ii, "lettered", (perm, owner)))
            if it["meta"].get("mc2_options"):
                stem = {"stem": it["stem"], "options": it["meta"]["mc2_options"]}
                (r2, _, _) = P.cloze_requests(tok, stem)
                reqs.append(r2); layout.append((ii, "mc2", None))
        too_long = [len(r[0]) + max((len(c) for c in r[1]), default=0) > ctx for r in reqs]
        live = [r for r, bad in zip(reqs, too_long) if not bad]
        res_iter = iter(engine.score_many(live) if live else [])
        rec = [{"id": it["id"], "task": it["task"], "gold": it["gold"], "n_opt": len(it["options"]),
                "meta": it.get("meta", {}), "cloze": None, "uncond": None, "lettered": [], "mc2": None,
                "boundary_merged": False} for it in part]
        for (ii, kind, extra), bad in zip(layout, too_long):
            if bad:
                rec[ii]["skipped_protocol"] = kind   # not "error": the row is kept and not recomputed
                continue
            out = next(res_iter)
            if kind == "cloze":
                rec[ii]["cloze"] = [{"lp": o["logprob_sum"], "n": len(o["token_logprobs"])} for o in out]
                rec[ii]["boundary_merged"] = any(extra)
            elif kind == "uncond":
                rec[ii]["uncond"] = [o["logprob_sum"] for o in out]
            elif kind == "mc2":
                rec[ii]["mc2"] = [{"lp": o["logprob_sum"], "n": len(o["token_logprobs"])} for o in out]
            else:
                perm, owner = extra
                per_pos = [[] for _ in perm]
                for o, j in zip(out, owner):
                    per_pos[j].append(o["logprob_sum"])
                rec[ii]["lettered"].append({"perm": perm, "lp": [_lse(v) for v in per_pos]})
        append_jsonl(out_path, [r for r in rec if r["cloze"] is not None])
    return out_path
