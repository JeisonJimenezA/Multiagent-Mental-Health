"""Loading of interview transcripts and PHQ-9 / GAD-7 reference scores.

The agents only ever receive an :class:`Interview`. The reference scores live
in a separate :class:`Gold` object so that an agent cannot be handed them by
accident.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mamh import config

logger = logging.getLogger(__name__)

OMITTED_MARKER = "OMITIDA"


@dataclass(frozen=True)
class Interview:
    """Transcribed answers of one participant.

    Attributes:
        participant_id: Session folder name, for example ``UTB_001_...``.
        answers: Mapping from question id to transcript. Omitted answers are
            not included.
    """

    participant_id: str
    answers: dict[str, str]

    def full_text(self) -> str:
        """Concatenate every answer into one string.

        Returns:
            All answers separated by a blank line, in question order.
        """
        return "\n\n".join(
            self.answers[q] for q in config.QUESTIONS if q in self.answers
        )


@dataclass(frozen=True)
class Gold:
    """Self-reported questionnaire scores of one participant.

    Attributes:
        phq9_items: The nine PHQ-9 item scores, each from 0 to 3.
        gad7_items: The seven GAD-7 item scores, each from 0 to 3.
        phq9_total: PHQ-9 total score.
        gad7_total: GAD-7 total score.
    """

    phq9_items: tuple[int, ...]
    gad7_items: tuple[int, ...]
    phq9_total: float
    gad7_total: float

    def items(self, instrument: str) -> tuple[int, ...]:
        """Return the item scores of one instrument.

        Args:
            instrument: ``"phq9"`` or ``"gad7"``.

        Returns:
            Item scores in item order.
        """
        return self.phq9_items if instrument == "phq9" else self.gad7_items

    def total(self, instrument: str) -> float:
        """Return the total score of one instrument.

        Args:
            instrument: ``"phq9"`` or ``"gad7"``.

        Returns:
            The questionnaire total.
        """
        return self.phq9_total if instrument == "phq9" else self.gad7_total


@dataclass(frozen=True)
class Participant:
    """A participant: model input plus reference scores.

    Attributes:
        interview: What the agents are allowed to see.
        gold: What the evaluation compares against.
    """

    interview: Interview
    gold: Gold

    @property
    def participant_id(self) -> str:
        """Identifier shared by the interview and the reference scores."""
        return self.interview.participant_id


def _read_transcripts(session_dir: Path) -> dict[str, str]:
    """Read the usable transcripts of one session.

    Args:
        session_dir: Folder of one participant.

    Returns:
        Mapping from question id to transcript text.
    """
    folder = session_dir / "features" / "transcription"
    answers: dict[str, str] = {}
    for question in config.QUESTIONS:
        path = folder / f"audio_{question}_transcription.txt"
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if text and text.upper() != OMITTED_MARKER:
            answers[question] = text
    return answers


def _read_gold(session_dir: Path) -> Gold | None:
    """Read the reference scores of one session.

    Args:
        session_dir: Folder of one participant.

    Returns:
        The scores, or ``None`` when the workbook is missing or malformed.
    """
    workbooks = sorted(session_dir.glob("datos_experimento_*.xlsx"))
    if not workbooks:
        return None
    try:
        sheets = pd.read_excel(
            workbooks[0],
            sheet_name=[
                "PHQ9_Respuestas",
                "GAD7_Respuestas",
                "Puntajes_Totales",
            ],
        )
        items = {}
        for key, sheet in (
            ("phq9", "PHQ9_Respuestas"),
            ("gad7", "GAD7_Respuestas"),
        ):
            frame = sheets[sheet].sort_values("Numero_Pregunta")
            items[key] = tuple(int(v) for v in frame["Valor_Respuesta"])
            if len(items[key]) != config.N_ITEMS[key]:
                raise ValueError(f"{key} has {len(items[key])} items")
        totals = sheets["Puntajes_Totales"].iloc[0]
        return Gold(
            phq9_items=items["phq9"],
            gad7_items=items["gad7"],
            phq9_total=float(totals["PHQ9_Total"]),
            gad7_total=float(totals["GAD7_Total"]),
        )
    except Exception as exc:  # noqa: BLE001 - one bad workbook must not stop the load
        logger.warning("Skipping %s: %s", session_dir.name, exc)
        return None


def load_participants(
    data_dir: Path | None = None,
) -> dict[str, Participant]:
    """Load every participant with at least one transcript and full scores.

    Args:
        data_dir: Folder holding one ``UTB_*`` folder per session. Defaults to
            :data:`mamh.config.DATA_DIR`.

    Returns:
        Participants keyed by id, sorted by id.

    Raises:
        FileNotFoundError: If the data folder does not exist.
    """
    root = Path(data_dir or config.DATA_DIR)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Data directory not found: {root}. Set MAMH_DATA_DIR."
        )
    participants: dict[str, Participant] = {}
    for session_dir in sorted(root.glob("UTB_*")):
        answers = _read_transcripts(session_dir)
        if not answers:
            continue
        gold = _read_gold(session_dir)
        if gold is None:
            continue
        interview = Interview(session_dir.name, answers)
        participants[session_dir.name] = Participant(interview, gold)
    logger.info("Loaded %d participants from %s", len(participants), root)
    return participants
