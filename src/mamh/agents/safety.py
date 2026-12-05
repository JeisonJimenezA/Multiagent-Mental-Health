"""Safety agent."""

from __future__ import annotations

from mamh.agents.base import Agent
from mamh.agents.formatting import format_interview
from mamh.data import Interview
from mamh.schemas import SafetyAssessment


class SafetyAgent(Agent[SafetyAssessment]):
    """Flags expressions of death wishes or self-harm for human review.

    The agent never changes a questionnaire score; it only raises a flag.
    """

    name = "safety"
    prompt_name = "safety_agent"
    output_model = SafetyAssessment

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
            "Decide whether this participant expresses thoughts of death, "
            "suicidal ideation or self-harm.\n\n"
            f"{format_interview(interview)}"
        )
