"""Structured outputs of the LLM agents.

Each model below is both the JSON schema sent to Ollama (``format``) and the
validator applied to the reply. Field order matters: evidence and rationale
come before the score so that the model commits to its reasoning first.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

SymptomId = Literal[
    "phq1",
    "phq2",
    "phq3",
    "phq4",
    "phq5",
    "phq6",
    "phq7",
    "phq8",
    "phq9",
    "gad1",
    "gad2",
    "gad3",
    "gad4",
    "gad5",
    "gad6",
    "gad7",
]
QuestionId = Literal["Q01", "Q02", "Q03", "Q04"]
Instrument = Literal["phq9", "gad7"]
Confidence = Literal["high", "medium", "low", "none"]


class EvidenceItem(BaseModel):
    """One verbatim quote that bears on a symptom."""

    symptom: SymptomId
    question: QuestionId
    quote: str = Field(description="Verbatim text copied from the answer.")
    temporality: Literal["recent", "past", "unspecified"]
    polarity: Literal["present", "denied", "ambiguous"]


class EvidenceReport(BaseModel):
    """Output of the evidence extractor."""

    evidence: list[EvidenceItem]


class ItemAssessment(BaseModel):
    """Assessment of a single questionnaire item."""

    item: int = Field(ge=1)
    evidence_quotes: list[str] = Field(
        description="Verbatim quotes supporting the score."
    )
    rationale: str = Field(description="At most 25 words, in English.")
    score: int = Field(ge=0, le=3)
    confidence: Confidence


class _InstrumentAssessment(BaseModel):
    """Shared validation for the PHQ-9 and GAD-7 outputs."""

    items: list[ItemAssessment]

    @model_validator(mode="after")
    def _items_are_numbered_in_order(self) -> _InstrumentAssessment:
        """Require items numbered 1..n in order, without gaps or repeats."""
        numbers = [entry.item for entry in self.items]
        if numbers != list(range(1, len(numbers) + 1)):
            raise ValueError(f"items must be numbered 1..n, got {numbers}")
        return self


class PHQ9Assessment(_InstrumentAssessment):
    """Output of the PHQ-9 agent: exactly nine items."""

    items: list[ItemAssessment] = Field(min_length=9, max_length=9)


class GAD7Assessment(_InstrumentAssessment):
    """Output of the GAD-7 agent: exactly seven items."""

    items: list[ItemAssessment] = Field(min_length=7, max_length=7)


class ScoreAdjustment(BaseModel):
    """A change proposed by the coherence reviewer."""

    instrument: Instrument
    item: int = Field(ge=1)
    new_score: int = Field(ge=0, le=3)
    evidence_quote: str = Field(description="Verbatim supporting quote.")
    reason: str = Field(description="At most 25 words, in English.")


class CoherenceReview(BaseModel):
    """Output of the coherence reviewer."""

    adjustments: list[ScoreAdjustment]
    summary: str = Field(description="At most 40 words, in English.")


class SafetyAssessment(BaseModel):
    """Output of the safety agent."""

    risk_detected: bool
    evidence_quotes: list[str]
    rationale: str = Field(description="At most 40 words, in English.")
