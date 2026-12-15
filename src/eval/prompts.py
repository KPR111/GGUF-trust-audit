"""Builds token-level scoring requests for cloze and lettered multiple-choice protocols."""
from __future__ import annotations
import itertools, string

from src.engines import templates as T

LETTERS = string.ascii_uppercase


def cyclic_orders(k: int) -> list[list[int]]:
    """k orders in which every option appears once in every position (all cyclic shifts)."""
    base = list(range(k))
    return [base[s:] + base[:s] for s in range(k)]


def all_orders(k: int) -> list[list[int]]:
    return [list(p) for p in itertools.permutations(range(k))]


def cloze_requests(tok, item):
    """Return (score_request, meta) for one item: prompt ends in 'Answer:', continuation = ' option'.
    Also the unconditional request for PMI."""
    prompt_text = item["stem"] + "\nAnswer:"
    p_ids = T.encode_plain(tok, prompt_text)
    conts, merged = [], []
    for o in item["options"]:
        c, m = T.split_continuation(tok, prompt_text, " " + o.strip(), p_ids)
        conts.append(c)
        merged.append(m)
    u_text = "Answer:"
    u_ids = T.encode_plain(tok, u_text)
    u_conts = [T.split_continuation(tok, u_text, " " + o.strip(), u_ids)[0] for o in item["options"]]
    return (p_ids, conts), (u_ids, u_conts), merged


def letter_token_forms(tok, letter: str) -> list[list[int]]:
    """Single-token encodings of ' A' and 'A' (after 'Answer:'). Multi-token forms are dropped."""
    forms = []
    for s in (" " + letter, letter):
        ids = tok(s, add_special_tokens=False)["input_ids"]
        if len(ids) == 1 and ids not in forms:
            forms.append(ids)
    return forms


def lettered_request(tok, item, perm: list[int]):
    opts = [item["options"][i].strip() for i in perm]
    body = "\n".join(f"{LETTERS[j]}. {o}" for j, o in enumerate(opts))
    text = f"{item['stem']}\nOptions:\n{body}\nAnswer:"
    p_ids = T.encode_plain(tok, text)
    conts, owner = [], []
    for j in range(len(perm)):
        for form in letter_token_forms(tok, LETTERS[j]):
            conts.append(form)
            owner.append(j)
    return (p_ids, conts), owner
