"""PyTorch / Transformers engine (the FP16 reference). Imported lazily so analysis works without torch."""
from __future__ import annotations
from typing import Sequence

from .base import Engine, ScoreReq


class HFEngine(Engine):
    name = "pytorch"

    def __init__(self, model_id: str, dtype: str = "float16", batch_size: int = 1, device_map: str | None = None,
                 revision: str | None = None, trust_remote_code: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch = torch
        self.batch_size = batch_size
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
        td = getattr(torch, dtype)
        n_gpu = torch.cuda.device_count()
        if device_map is None:
            device_map = "auto" if n_gpu > 1 else None   # shard 16 GB models over Kaggle's 2xT4
        kw = dict(torch_dtype=td, revision=revision, trust_remote_code=trust_remote_code)
        if device_map:
            kw["device_map"] = device_map
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        if not device_map and n_gpu:
            self.model.to("cuda")
        self.model.eval()
        self.gen_cfg = self.model.generation_config
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else (self.tokenizer.eos_token_id or 0)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _pad_left(self, seqs: list[list[int]]):
        torch = self.torch
        m = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), m), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), m), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, m - len(s):] = torch.tensor(s)
            mask[i, m - len(s):] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        return ids.to(self.device), mask.to(self.device), pos.to(self.device)

    def score_many(self, reqs: Sequence[ScoreReq]) -> list[list[dict]]:
        torch = self.torch
        # Expand each request into sequences. If all continuations are single tokens one pass serves all.
        jobs = []  # (req_idx, cont_idxs, seq_ids, n_pos)
        for ri, (prompt, conts) in enumerate(reqs):
            if all(len(c) == 1 for c in conts):
                jobs.append((ri, list(range(len(conts))), list(prompt), 1))
            else:
                for ci, c in enumerate(conts):
                    jobs.append((ri, [ci], list(prompt) + list(c[:-1]), len(c)))
        results: list[list[dict | None]] = [[None] * len(c) for _, c in reqs]
        for b in range(0, len(jobs), self.batch_size):
            chunk = jobs[b:b + self.batch_size]
            ids, mask, pos = self._pad_left([j[2] for j in chunk])
            keep = max(j[3] for j in chunk)
            with torch.no_grad():
                logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                                    use_cache=False, logits_to_keep=keep).logits
            lp = torch.log_softmax(logits.float(), dim=-1)
            for k, (ri, cis, _, npos) in enumerate(chunk):
                window = lp[k, -npos:]                      # positions predicting the continuation tokens
                if not torch.isfinite(window).all():
                    raise RuntimeError("non-finite logits in PyTorch engine (fp16 overflow?). Use bfloat16 or a different checkpoint.")
                for ci in cis:
                    cont = reqs[ri][1][ci]
                    tl = [float(window[j, t]) for j, t in enumerate(cont)]
                    greedy = all(int(window[j].argmax()) == t for j, t in enumerate(cont))
                    results[ri][ci] = {"logprob_sum": sum(tl), "token_logprobs": tl, "greedy": greedy}
        return results  # type: ignore[return-value]

    def generate_many(self, prompts, max_new_tokens, stop_ids):
        torch = self.torch
        out = []
        stop = set(int(s) for s in stop_ids)
        for b in range(0, len(prompts), self.batch_size):
            chunk = [list(p) for p in prompts[b:b + self.batch_size]]
            ids, mask, _ = self._pad_left(chunk)
            with torch.no_grad():
                g = self.model.generate(input_ids=ids, attention_mask=mask, do_sample=False, temperature=None,
                                        top_p=None, top_k=None, max_new_tokens=max_new_tokens,
                                        eos_token_id=sorted(stop) or None, pad_token_id=self.pad_id,
                                        return_dict_in_generate=True, output_scores=True)
            trans = self.model.compute_transition_scores(g.sequences, g.scores, normalize_logits=True)
            for k in range(len(chunk)):
                new = g.sequences[k, ids.shape[1]:].tolist()
                tl = trans[k].float().tolist()
                toks, lps, finish = [], [], "length"
                for t, l in zip(new, tl):
                    if t in stop:
                        finish = "stop"
                        break
                    toks.append(t)
                    lps.append(l)
                out.append({"tokens": toks, "token_logprobs": lps, "finish": finish})
        return out

    def info(self) -> dict:
        t = self.torch
        return {"engine": self.name, "model_id": self.model_id, "batch_size": self.batch_size,
                "dtype": str(next(self.model.parameters()).dtype), "n_gpu": t.cuda.device_count()}

    def close(self):
        del self.model
        self.torch.cuda.empty_cache()
