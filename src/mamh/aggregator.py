"""Deterministic post-processing of the agents' outputs.

Everything here is plain code, not a model decision: verifying that quotes
exist in the transcript, imputing items that have no evidence, validating the
reviewer's adjustments, summing, clipping and deciding on human review.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mamh import config
from mamh.data import Gold
from mamh.results import ItemResult
from mamh.schemas import (
    CoherenceReview,
    GAD7Assessment,
    PHQ9Assessment,
    SafetyAssessment,
)

MAX_ADJUSTMENTS = 4
_ELLIPSIS = re.compile(r"\[\.\.\.\]|\.\.\.|…")
_NON_WORD = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Normalize text for quote matching.

    Lower-cases, removes punctuation and collapses whitespace, so that a
    quote copied with different punctuation still matches the transcript.

    Args:
        text: Any string.

    Returns:
        The normalized string.
    """
    folded = unicodedata.normalize("NFC", text).casefold()
    return " ".join(_NON_WORD.sub(" ", folded).split())


class Grounder:
    """Checks that a quote appears in the participant's own words.

    Args:
        transcript: The concatenated answers of one participant.
    """

    def __init__(self, transcript: str) -> None:
        self._text = f" {normalize_text(transcript)} "

    def is_grounded(self, quote: str) -> bool:
        """Tell whether a quote is a verbatim span of the transcript.

        A quote with ellipses is split into fragments and every fragment of
        at least :data:`mamh.config.MIN_QUOTE_TOKENS` words must be found.

        Args:
            quote: The quote proposed by an agent.

        Returns:
            ``True`` when the quote can be verified.
        """
        fragments = [normalize_text(part) for part in _ELLIPSIS.split(quote)]
        usable = [
            fragment
            for fragment in fragments
            if len(fragment.split()) >= config.MIN_QUOTE_TOKENS
        ]
        if not usable:
            return False
        return all(f" {fragment} " in self._text for fragment in usable)


@dataclass(frozen=True)
class ItemPriors:
    """Population value used when an item has no evidence.

    Attributes:
        means: Mean item score on the training participants, per instrument.
    """

    means: dict[str, tuple[float, ...]]

    @classmethod
    def from_gold(cls, golds: Sequence[Gold]) -> ItemPriors:
        """Compute item means from training participants only.

        Args:
            golds: Reference scores of the training participants.

        Returns:
            The priors.

        Raises:
            ValueError: If no participant is given.
        """
        if not golds:
            raise ValueError("At least one training participant is required.")
        means = {
            instrument: tuple(
                float(v)
                for v in np.mean([g.items(instrument) for g in golds], axis=0)
            )
            for instrument in config.INSTRUMENTS
        }
        return cls(means)


def score_instrument(
    instrument: str,
    assessment: PHQ9Assessment | GAD7Assessment | None,
    grounder: Grounder,
    priors: ItemPriors,
) -> list[ItemResult]:
    """Turn an agent output into final item values.

    An item keeps the agent's score only when at least one of its quotes is
    verified in the transcript. Any other item takes the training mean.

    Args:
        instrument: ``"phq9"`` or ``"gad7"``.
        assessment: The agent output, or ``None`` if the agent failed.
        grounder: Quote verifier for this participant.
        priors: Training item means.

    Returns:
        One result per item, in item order.
    """
    by_number = {}
    if assessment is not None:
        by_number = {entry.item: entry for entry in assessment.items}
    results = []
    for number in range(1, config.N_ITEMS[instrument] + 1):
        entry = by_number.get(number)
        verified: list[str] = []
        rejected: list[str] = []
        if entry is not None:
            for quote in entry.evidence_quotes:
                target = verified if grounder.is_grounded(quote) else rejected
                target.append(quote)
        if entry is not None and verified:
            value, source = float(entry.score), "agent"
        else:
            value, source = priors.means[instrument][number - 1], "imputed"
        results.append(
            ItemResult(
                item=number,
                agent_score=entry.score if entry is not None else None,
                pre_review_score=value,
                final_score=value,
                source=source,
                verified_quotes=verified,
                rejected_quotes=rejected,
            )
        )
    return results


def _adjustment_problem(
    adjustment,
    items: dict[str, list[ItemResult]],
    grounder: Grounder,
    touched: set[tuple[str, int]],
    position: int,
) -> str | None:
    """Check one proposed adjustment against the guard rules.

    Args:
        adjustment: A :class:`mamh.schemas.ScoreAdjustment`.
        items: Current item results per instrument.
        grounder: Quote verifier.
        touched: Items already adjusted.
        position: Zero-based position of the adjustment in the proposal.

    Returns:
        A description of the problem, or ``None`` if the change is allowed.
    """
    if position >= MAX_ADJUSTMENTS:
        return "more than the allowed number of adjustments"
    rows = items.get(adjustment.instrument)
    if rows is None or not 1 <= adjustment.item <= len(rows):
        return "unknown instrument or item"
    key = (adjustment.instrument, adjustment.item)
    if key in touched:
        return "item already adjusted"
    entry = rows[adjustment.item - 1]
    if entry.source != "agent" or entry.agent_score is None:
        return "item has no verified evidence"
    if abs(adjustment.new_score - entry.agent_score) != 1:
        return "change must be exactly one level"
    if not grounder.is_grounded(adjustment.evidence_quote):
        return "quote not found in the transcript"
    return None


def apply_adjustments(
    items: dict[str, list[ItemResult]],
    review: CoherenceReview,
    grounder: Grounder,
) -> tuple[list[dict], list[dict]]:
    """Apply the reviewer's adjustments that pass the guard rules.

    The ``items`` mapping is updated in place.

    Args:
        items: Item results per instrument, before review.
        review: Output of the coherence reviewer.
        grounder: Quote verifier.

    Returns:
        Two lists of records: the adjustments applied and the ones rejected
        (each rejected record carries the reason).
    """
    applied: list[dict] = []
    rejected: list[dict] = []
    touched: set[tuple[str, int]] = set()
    for position, adjustment in enumerate(review.adjustments):
        record = adjustment.model_dump()
        problem = _adjustment_problem(
            adjustment, items, grounder, touched, position
        )
        if problem is not None:
            record["rejected_because"] = problem
            rejected.append(record)
            continue
        rows = items[adjustment.instrument]
        rows[adjustment.item - 1] = rows[adjustment.item - 1].model_copy(
            update={
                "final_score": float(adjustment.new_score),
                "source": "reviewed",
            }
        )
        touched.add((adjustment.instrument, adjustment.item))
        applied.append(record)
    return applied, rejected


def compute_total(
    rows: Sequence[ItemResult], instrument: str, final: bool
) -> float:
    """Sum item values and clip the total to the questionnaire range.

    Args:
        rows: Item results of one instrument.
        instrument: ``"phq9"`` or ``"gad7"``.
        final: Use final scores when ``True``, pre-review scores otherwise.

    Returns:
        The clipped total.
    """
    values = [r.final_score if final else r.pre_review_score for r in rows]
    low, high = config.SCORE_RANGE[instrument]
    return float(np.clip(sum(values), low, high))


def decide_human_review(
    safety: SafetyAssessment | None,
    phq9_rows: Sequence[ItemResult],
    grounder: Grounder,
) -> tuple[bool, list[str]]:
    """Apply the escalation rules. The rules are fail-safe.

    Args:
        safety: Output of the safety agent, or ``None`` if it failed.
        phq9_rows: Final PHQ-9 item results.
        grounder: Quote verifier.

    Returns:
        A flag and the list of reasons that triggered it.
    """
    reasons: list[str] = []
    if safety is None:
        reasons.append("safety agent unavailable")
    elif safety.risk_detected:
        reasons.append("safety agent detected possible risk")
        if not any(grounder.is_grounded(q) for q in safety.evidence_quotes):
            reasons.append("risk quote could not be verified")
    item9 = phq9_rows[8]
    if item9.source != "imputed" and item9.final_score >= 1:
        reasons.append("PHQ-9 item 9 scored above 0")
    return bool(reasons), reasons
