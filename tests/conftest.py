"""Shared fixtures: a scripted fake Ollama client and sample data."""

from __future__ import annotations

import json

import pytest

from mamh.aggregator import ItemPriors
from mamh.config import OllamaSettings
from mamh.data import Gold, Interview
from mamh.llm.ollama_client import ChatResult

TRANSCRIPT = (
    "Me siento muy triste casi todos los días y no puedo dormir bien. "
    "Estoy preocupado por todo lo que pasa en mi casa."
)


def make_items(n_items: int, scored: dict[int, tuple[int, list[str]]]):
    """Build the items list of a scripted specialist reply."""
    items = []
    for number in range(1, n_items + 1):
        score, quotes = scored.get(number, (0, []))
        items.append(
            {
                "item": number,
                "evidence_quotes": quotes,
                "rationale": "scripted",
                "score": score,
                "confidence": "high" if quotes else "none",
            }
        )
    return {"items": items}


class FakeClient:
    """Replies to each agent according to the content of its system prompt.

    Args:
        overrides: Mapping from agent key to a payload (dict) or an exception
            to raise, replacing the default reply.
    """

    def __init__(self, overrides: dict | None = None) -> None:
        self.settings = OllamaSettings()
        self.overrides = overrides or {}
        self.calls: list[str] = []

    @staticmethod
    def _key(system: str) -> str:
        head = system[:400]
        if "annotator" in head:
            return "evidence"
        if "PHQ-9 (Patient Health" in head:
            return "phq9"
        if "GAD-7 (Generalized" in head:
            return "gad7"
        if "clinical supervisor" in head:
            return "coherence"
        return "safety"

    def _default(self, key: str) -> dict:
        if key == "evidence":
            return {
                "evidence": [
                    {
                        "symptom": "phq2",
                        "question": "Q01",
                        "quote": "muy triste casi todos los días",
                        "temporality": "recent",
                        "polarity": "present",
                    }
                ]
            }
        if key == "phq9":
            return make_items(
                9, {2: (3, ["me siento muy triste casi todos los días"])}
            )
        if key == "gad7":
            return make_items(
                7, {3: (2, ["Estoy preocupado por todo lo que pasa"])}
            )
        if key == "coherence":
            return {
                "adjustments": [
                    {
                        "instrument": "phq9",
                        "item": 2,
                        "new_score": 2,
                        "evidence_quote": "muy triste casi todos los días",
                        "reason": "scripted",
                    },
                    {
                        "instrument": "gad7",
                        "item": 3,
                        "new_score": 3,
                        "evidence_quote": "this quote is not in the text",
                        "reason": "scripted",
                    },
                ],
                "summary": "scripted",
            }
        return {
            "risk_detected": False,
            "evidence_quotes": [],
            "rationale": "ok",
        }

    def chat(self, model, system, user, schema=None) -> ChatResult:
        key = self._key(system)
        self.calls.append(key)
        payload = self.overrides.get(key, self._default(key))
        if isinstance(payload, Exception):
            raise payload
        return ChatResult(
            content=payload
            if isinstance(payload, str)
            else json.dumps(payload),
            thinking="",
            prompt_tokens=10,
            completion_tokens=5,
            duration_s=0.01,
            attempts=1,
        )


@pytest.fixture
def interview() -> Interview:
    return Interview("UTB_TEST", {"Q01": TRANSCRIPT})


@pytest.fixture
def priors() -> ItemPriors:
    gold = Gold((1,) * 9, (1,) * 7, 9.0, 7.0)
    return ItemPriors.from_gold([gold, gold])
