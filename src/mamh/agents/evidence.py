"""Evidence extractor agent."""

from __future__ import annotations

from mamh.agents.base import Agent
from mamh.agents.formatting import format_interview
from mamh.data import Interview
from mamh.schemas import EvidenceReport


class EvidenceExtractor(Agent[EvidenceReport]):
    """Extracts verbatim quotes per symptom, without scoring."""

    name = "evidence"
    prompt_name = "evidence_extractor"
    output_model = EvidenceReport

    def build_user_prompt(
        self, interview: Interview, **context: object
    ) -> str:
        """Build the user message.

        Args:
            interview: The interview to analyse.
            **context: Unused.

        Returns:
            The user prompt.
        """
        return (
            "Extract the evidence for the PHQ-9 and GAD-7 symptoms from this "
            "interview.\n\n"
            f"{format_interview(interview)}"
        )
