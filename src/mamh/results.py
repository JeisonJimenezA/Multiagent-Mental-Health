"""Records produced by the supervisor and stored as run traces."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from mamh.schemas import (
    CoherenceReview,
    EvidenceReport,
    GAD7Assessment,
    PHQ9Assessment,
    SafetyAssessment,
)

ItemSource = Literal["agent", "reviewed", "imputed"]


class CallMeta(BaseModel):
    """Cost and latency of one agent call (all attempts included)."""

    model: str
    duration_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 1
    repaired: bool = False


class ItemResult(BaseModel):
    """Final value of one questionnaire item and how it was obtained."""

    item: int
    agent_score: int | None = None
    pre_review_score: float
    final_score: float
    source: ItemSource
    verified_quotes: list[str] = Field(default_factory=list)
    rejected_quotes: list[str] = Field(default_factory=list)


class ParticipantResult(BaseModel):
    """Complete trace of the processing of one participant."""

    participant_id: str
    model: str
    stages: list[str] = Field(default_factory=list)
    calls: dict[str, CallMeta] = Field(default_factory=dict)
    errors: dict[str, str] = Field(default_factory=dict)
    evidence: EvidenceReport | None = None
    phq9: PHQ9Assessment | None = None
    gad7: GAD7Assessment | None = None
    review: CoherenceReview | None = None
    safety: SafetyAssessment | None = None
    review_applied: list[dict] = Field(default_factory=list)
    review_rejected: list[dict] = Field(default_factory=list)
    items: dict[str, list[ItemResult]] = Field(default_factory=dict)
    totals_pre_review: dict[str, float] = Field(default_factory=dict)
    totals: dict[str, float] = Field(default_factory=dict)
    needs_human_review: bool = False
    human_review_reasons: list[str] = Field(default_factory=list)
    degraded: bool = False
    wall_s: float = 0.0

    def save(self, directory: Path) -> Path:
        """Write the trace as ``<participant_id>.json``.

        Args:
            directory: Folder that holds the traces of one run.

        Returns:
            The file written.
        """
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.participant_id}.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path


def load_traces(directory: Path) -> dict[str, ParticipantResult]:
    """Read every trace of a run.

    Args:
        directory: Folder holding ``<participant_id>.json`` files.

    Returns:
        Results keyed by participant id.
    """
    results = {}
    for path in sorted(directory.glob("*.json")):
        result = ParticipantResult.model_validate_json(
            path.read_text(encoding="utf-8")
        )
        results[result.participant_id] = result
    return results
