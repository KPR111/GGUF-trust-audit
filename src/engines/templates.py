"""Prompt rendering and tokenisation shared by both engines."""
from __future__ import annotations

# Llama-3.2's template calls strftime_now() when no date is given, which would make prompts change
# from day to day and break reproducibility. A fixed date is passed to every template (ignored by others).
FIXED_DATE_STRING = "26 Jul 2024"

END_OF_TURN_STRINGS = ["<|eot_id|>", "<|im_end|>", "<end_of_turn>", "</s>", "<|endoftext|>"]


def render_chat(tokenizer, user_text: str, system: str | None = None) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user_text}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         date_string=FIXED_DATE_STRING)


def encode_chat_text(tokenizer, rendered: str) -> list[int]:
    # The template already contains BOS if the model wants one, so no extra special tokens.
    return tokenizer(rendered, add_special_tokens=False)["input_ids"]


def encode_plain(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=True)["input_ids"]


def split_continuation(tokenizer, prompt_text: str, cont_text: str, prompt_ids: list[int]) -> tuple[list[int], bool]:
    """Tokenise prompt+continuation jointly and split at the prompt boundary (lm-eval convention).
    Returns (continuation_ids, boundary_merged). If a token spans the boundary the continuation is
    tokenised alone and the flag is set so the affected items can be audited."""
    full = tokenizer(prompt_text + cont_text, add_special_tokens=True)["input_ids"]
    n = len(prompt_ids)
    if full[:n] == prompt_ids and len(full) > n:
        return full[n:], False
    return tokenizer(cont_text, add_special_tokens=False)["input_ids"], True


def stop_token_ids(tokenizer, generation_config=None) -> list[int]:
    ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    if generation_config is not None:
        e = getattr(generation_config, "eos_token_id", None)
        if isinstance(e, int):
            ids.add(e)
        elif e:
            ids.update(int(x) for x in e)
    unk = getattr(tokenizer, "unk_token_id", None)
    for s in END_OF_TURN_STRINGS:
        t = tokenizer.convert_tokens_to_ids(s)
        if isinstance(t, int) and t >= 0 and t != unk:
            ids.add(t)
    return sorted(ids)
