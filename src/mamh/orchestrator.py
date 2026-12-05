"""Supervisor: runs the agents in order and applies the deterministic rules.

Workflow of one participant::

    received -> evidence -> scoring (PHQ-9 | GAD-7 | safety, in parallel)
             -> review -> aggregated

Every stage is recorded in the trace. A failing agent never stops the run:
the supervisor degrades in a defined way (see :meth:`Supervisor.process`).
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel

from mamh.agents import (
    Agent,
    AgentError,
    CoherenceReviewer,
    EvidenceExtractor,
    GAD7Agent,
    PHQ9Agent,
    SafetyAgent,
)
from mamh.aggregator import (
    Grounder,
    ItemPriors,
    apply_adjustments,
    compute_total,
    decide_human_review,
    score_instrument,
)
from mamh.data import Interview
from mamh.llm.ollama_client import OllamaClient
from mamh.results import ParticipantResult

logger = logging.getLogger(__name__)


class Supervisor:
    """Coordinates the five agents for one model.

    Args:
        client: Ollama client shared by the agents.
        model: Ollama model name used by every agent.
        priors: Training item means used to impute items without evidence.
    """

    def __init__(
        self, client: OllamaClient, model: str, priors: ItemPriors
    ) -> None:
        self.model = model
        self.priors = priors
        self.extractor = EvidenceExtractor(client, model)
        self.phq9_agent = PHQ9Agent(client, model)
        self.gad7_agent = GAD7Agent(client, model)
        self.reviewer = CoherenceReviewer(client, model)
        self.safety_agent = SafetyAgent(client, model)

    def _call(
        self,
        result: ParticipantResult,
        agent: Agent,
        interview: Interview,
        **context: object,
    ) -> BaseModel | None:
        """Run one agent and record its cost or its failure.

        Args:
            result: Trace being built.
            agent: Agent to run.
            interview: Interview of the participant.
            **context: Outputs of earlier agents.

        Returns:
            The agent output, or ``None`` if the agent failed.
        """
        try:
            output, meta = agent.run(interview, **context)
        except AgentError as exc:
            logger.warning(
                "%s failed for %s: %s",
                agent.name,
                interview.participant_id,
                exc,
            )
            result.calls[agent.name] = exc.meta
            result.errors[agent.name] = str(exc)
            result.degraded = True
            return None
        result.calls[agent.name] = meta
        return output

    def process(self, interview: Interview) -> ParticipantResult:
        """Estimate PHQ-9 and GAD-7 items and totals for one participant.

        Degradation rules when an agent fails:

        * evidence extractor: scoring agents run without extracted evidence;
        * a scoring agent: all its items take the training mean;
        * coherence reviewer or missing specialist: the review is skipped;
        * safety agent: the participant is flagged for human review.

        Args:
            interview: What the agents may see about the participant.

        Returns:
            The complete trace, including the final totals.
        """
        started = time.monotonic()
        result = ParticipantResult(
            participant_id=interview.participant_id, model=self.model
        )
        grounder = Grounder(interview.full_text())
        result.stages.append("received")

        result.evidence = self._call(result, self.extractor, interview)
        result.stages.append("evidence")

        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                "phq9": pool.submit(
                    self._call,
                    result,
                    self.phq9_agent,
                    interview,
                    evidence=result.evidence,
                ),
                "gad7": pool.submit(
                    self._call,
                    result,
                    self.gad7_agent,
                    interview,
                    evidence=result.evidence,
                ),
                "safety": pool.submit(
                    self._call, result, self.safety_agent, interview
                ),
            }
        result.phq9 = futures["phq9"].result()
        result.gad7 = futures["gad7"].result()
        result.safety = futures["safety"].result()
        result.stages.append("scoring")

        items = {
            "phq9": score_instrument(
                "phq9", result.phq9, grounder, self.priors
            ),
            "gad7": score_instrument(
                "gad7", result.gad7, grounder, self.priors
            ),
        }
        result.totals_pre_review = {
            key: compute_total(rows, key, final=False)
            for key, rows in items.items()
        }

        if result.phq9 is not None and result.gad7 is not None:
            result.review = self._call(
                result,
                self.reviewer,
                interview,
                phq9=result.phq9,
                gad7=result.gad7,
            )
            if result.review is not None:
                result.review_applied, result.review_rejected = (
                    apply_adjustments(items, result.review, grounder)
                )
            result.stages.append("review")
        else:
            result.stages.append("review_skipped")

        result.items = items
        result.totals = {
            key: compute_total(rows, key, final=True)
            for key, rows in items.items()
        }
        result.needs_human_review, result.human_review_reasons = (
            decide_human_review(result.safety, items["phq9"], grounder)
        )
        result.stages.append("aggregated")
        result.wall_s = time.monotonic() - started
        return result
