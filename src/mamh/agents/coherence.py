"""Coherence reviewer agent."""

from __future__ import annotations

from mamh.agents.base import Agent
from mamh.agents.formatting import format_assessment, format_interview
from mamh.data import Interview
from mamh.schemas import CoherenceReview, GAD7Assessment, PHQ9Assessment


class CoherenceReviewer(Agent[CoherenceReview]):
    """Reviews both questionnaires together and may nudge scores by one."""

    name = "coherence"
    prompt_name = "coherence_reviewer"
    output_model = CoherenceReview

    def build_user_prompt(
        self,
        interview: Interview,
        phq9: PHQ9Assessment | None = None,
        gad7: GAD7Assessment | None = None,
        **context: object,
    ) -> str:
        """Build the user message.

        Args:
            interview: The interview to analyse.
            phq9: Output of the PHQ-9 agent.
            gad7: Output of the GAD-7 agent.
            **context: Unused.

        Returns:
            The user prompt.

        Raises:
            ValueError: If either assessment is missing.
        """
        if phq9 is None or gad7 is None:
            raise ValueError("The reviewer needs both assessments.")
        return (
            "Review the two assessments below against the interview.\n\n"
            f"{format_interview(interview)}\n\n"
            f"{format_assessment('phq9', phq9.items)}\n\n"
            f"{format_assessment('gad7', gad7.items)}\n\n"
            "Propose adjustments only when the rules allow them."
        )
