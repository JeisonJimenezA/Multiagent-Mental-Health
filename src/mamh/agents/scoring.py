"""Specialist agents that score one questionnaire each."""

from __future__ import annotations

from mamh.agents.base import Agent
from mamh.agents.formatting import format_evidence, format_interview
from mamh.data import Interview
from mamh.schemas import EvidenceReport, GAD7Assessment, PHQ9Assessment


def _scoring_prompt(
    interview: Interview,
    evidence: EvidenceReport | None,
    instrument_label: str,
    n_items: int,
) -> str:
    """Build the user message shared by both scoring agents.

    Args:
        interview: The interview to analyse.
        evidence: Output of the evidence extractor, or ``None``.
        instrument_label: Human-readable instrument name.
        n_items: Number of items the agent must return.

    Returns:
        The user prompt.
    """
    return (
        f"Estimate the {n_items} {instrument_label} items for this "
        "participant.\n\n"
        f"{format_interview(interview)}\n\n"
        f"{format_evidence(evidence)}\n\n"
        f"Return exactly {n_items} entries numbered 1 to {n_items}."
    )


class PHQ9Agent(Agent[PHQ9Assessment]):
    """Scores the nine PHQ-9 items."""

    name = "phq9"
    prompt_name = "phq9_agent"
    output_model = PHQ9Assessment

    def build_user_prompt(
        self,
        interview: Interview,
        evidence: EvidenceReport | None = None,
        **context: object,
    ) -> str:
        """Build the user message.

        Args:
            interview: The interview to analyse.
            evidence: Output of the evidence extractor, or ``None``.
            **context: Unused.

        Returns:
            The user prompt.
        """
        return _scoring_prompt(interview, evidence, "PHQ-9", 9)


class GAD7Agent(Agent[GAD7Assessment]):
    """Scores the seven GAD-7 items."""

    name = "gad7"
    prompt_name = "gad7_agent"
    output_model = GAD7Assessment

    def build_user_prompt(
        self,
        interview: Interview,
        evidence: EvidenceReport | None = None,
        **context: object,
    ) -> str:
        """Build the user message.

        Args:
            interview: The interview to analyse.
            evidence: Output of the evidence extractor, or ``None``.
            **context: Unused.

        Returns:
            The user prompt.
        """
        return _scoring_prompt(interview, evidence, "GAD-7", 7)
