"""Base class shared by every LLM agent."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from mamh.data import Interview
from mamh.llm.ollama_client import OllamaClient, OllamaError
from mamh.llm.structured import (
    coerce_payload,
    extract_json,
    json_schema_for,
)
from mamh.prompts import load_prompt
from mamh.results import CallMeta

OutputT = TypeVar("OutputT", bound=BaseModel)

MAX_REPAIRS = 1


class AgentError(RuntimeError):
    """Raised when an agent cannot produce a valid output.

    Attributes:
        agent: Name of the agent that failed.
        meta: Cost accumulated before the failure.
    """

    def __init__(self, agent: str, message: str, meta: CallMeta) -> None:
        super().__init__(f"{agent}: {message}")
        self.agent = agent
        self.meta = meta


def _summarize(error: ValidationError) -> str:
    """Condense a validation error into one short line.

    Args:
        error: The pydantic validation error.

    Returns:
        Up to five ``location: message`` pairs joined by semicolons.
    """
    parts = [
        f"{'.'.join(str(p) for p in item['loc'])}: {item['msg']}"
        for item in error.errors()[:5]
    ]
    return "; ".join(parts)


class Agent(ABC, Generic[OutputT]):
    """An LLM agent with a fixed prompt and a validated output schema.

    Subclasses set ``name``, ``prompt_name`` and ``output_model`` and
    implement :meth:`build_user_prompt`.

    Args:
        client: Ollama client used for every call.
        model: Ollama model name.
    """

    name: str
    prompt_name: str
    output_model: type[OutputT]

    def __init__(self, client: OllamaClient, model: str) -> None:
        self.client = client
        self.model = model

    @abstractmethod
    def build_user_prompt(
        self, interview: Interview, **context: object
    ) -> str:
        """Build the user message for one participant.

        Args:
            interview: The interview to analyse.
            **context: Outputs of earlier agents, when the agent needs them.

        Returns:
            The user prompt.
        """

    def run(
        self, interview: Interview, **context: object
    ) -> tuple[OutputT, CallMeta]:
        """Call the model and return a validated output.

        A reply that is not valid JSON, or that fails schema validation, is
        sent back once with the error message (one repair attempt).

        Args:
            interview: The interview to analyse.
            **context: Outputs of earlier agents.

        Returns:
            The validated output and the cost of the call.

        Raises:
            AgentError: If the model is unreachable or never produces a
                valid output.
        """
        system = load_prompt(self.prompt_name)
        user = self.build_user_prompt(interview, **context)
        schema = json_schema_for(self.output_model)
        meta = CallMeta(model=self.model, llm_calls=0)
        error: str | None = None

        for attempt in range(MAX_REPAIRS + 1):
            prompt = user
            if error is not None:
                prompt = (
                    f"{user}\n\nYour previous reply was rejected: {error}\n"
                    "Return a corrected JSON object that follows the schema."
                )
            try:
                reply = self.client.chat(self.model, system, prompt, schema)
            except OllamaError as exc:
                raise AgentError(self.name, str(exc), meta) from exc
            meta.llm_calls += 1
            meta.duration_s += reply.duration_s
            meta.prompt_tokens += reply.prompt_tokens
            meta.completion_tokens += reply.completion_tokens

            payload = extract_json(reply.content)
            if payload is None:
                error = "the reply did not contain a JSON object"
                continue
            try:
                output = self.output_model.model_validate(
                    coerce_payload(self.output_model, payload)
                )
            except ValidationError as exc:
                error = _summarize(exc)
                continue
            meta.repaired = attempt > 0
            return output, meta

        raise AgentError(
            self.name, f"invalid output after repair: {error}", meta
        )
