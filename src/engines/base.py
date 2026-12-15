from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Sequence

ScoreReq = tuple[list[int], list[list[int]]]  # (prompt_ids, [continuation_ids, ...])


class Engine(ABC):
    """Common interface. Both engines receive TOKEN IDS produced once by the Hugging Face tokenizer,
    so any difference between them is numerical, never tokenisation."""
    name: str = "base"

    @abstractmethod
    def score_many(self, reqs: Sequence[ScoreReq]) -> list[list[dict]]:
        """For each request, per continuation: {logprob_sum, token_logprobs, greedy}."""

    @abstractmethod
    def generate_many(self, prompts: Sequence[list[int]], max_new_tokens: int, stop_ids: Sequence[int]) -> list[dict]:
        """Greedy decoding. Each result: {tokens, token_logprobs, finish}."""

    def info(self) -> dict:
        return {"engine": self.name}

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
