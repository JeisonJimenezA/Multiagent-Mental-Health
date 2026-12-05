"""Rendering of interviews and agent outputs as prompt text."""

from __future__ import annotations

from mamh import config
from mamh.data import Interview
from mamh.schemas import EvidenceReport, ItemAssessment


def format_interview(interview: Interview) -> str:
    """Render the interview inside delimiters.

    The delimiters mark the transcript as data, which the prompts rely on to
    resist instructions embedded in the participant's words.

    Args:
        interview: The interview to render.

    Returns:
        Text with one ``<answer>`` block per answered question.
    """
    blocks = ["<interview>"]
    for question in config.QUESTIONS:
        if question not in interview.answers:
            continue
        topic = config.QUESTION_TOPICS[question]
        blocks.append(
            f'<answer id="{question}" topic="{topic}">\n'
            f"Question asked: {config.QUESTION_TEXTS[question]}\n"
            f"Participant's answer: {interview.answers[question]}\n"
            "</answer>"
        )
    blocks.append("</interview>")
    return "\n".join(blocks)


def format_evidence(report: EvidenceReport | None) -> str:
    """Render the extracted evidence.

    Args:
        report: Output of the evidence extractor, or ``None`` if it failed.

    Returns:
        Text with one line per quote.
    """
    lines = ["<extracted_evidence>"]
    if report is None or not report.evidence:
        lines.append("(none)")
    else:
        for entry in report.evidence:
            lines.append(
                f"[{entry.symptom} | {entry.question} | "
                f'{entry.temporality} | {entry.polarity}] "{entry.quote}"'
            )
    lines.append("</extracted_evidence>")
    return "\n".join(lines)


def format_assessment(label: str, items: list[ItemAssessment]) -> str:
    """Render the item scores of one specialist agent.

    Args:
        label: Instrument name shown in the heading.
        items: Item assessments in item order.

    Returns:
        Text with one block per item.
    """
    lines = [f"<{label}_assessment>"]
    for entry in items:
        quotes = (
            " | ".join(f'"{q}"' for q in entry.evidence_quotes) or "(none)"
        )
        lines.append(
            f"Item {entry.item}: score={entry.score} "
            f"confidence={entry.confidence}\n"
            f"  quotes: {quotes}\n"
            f"  rationale: {entry.rationale}"
        )
    lines.append(f"</{label}_assessment>")
    return "\n".join(lines)
