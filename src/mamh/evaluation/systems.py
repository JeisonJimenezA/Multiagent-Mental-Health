"""Predictions of every system in the comparison.

A "prediction table" is a mapping ``instrument -> {participant_id: total}``
restricted to the test participants.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mamh import config
from mamh.aggregator import ItemPriors
from mamh.data import Participant
from mamh.results import ParticipantResult, load_traces
from mamh.splits import Split, e5_prediction_path

PredictionTable = dict[str, dict[str, float]]


def gold_totals(
    participants: dict[str, Participant], split: Split
) -> PredictionTable:
    """Reference totals of the test participants.

    Args:
        participants: All loaded participants.
        split: The train/test split.

    Returns:
        Reference totals per instrument.
    """
    return {
        instrument: {
            pid: participants[pid].gold.total(instrument) for pid in split.test
        }
        for instrument in config.INSTRUMENTS
    }


def training_mean_totals(
    participants: dict[str, Participant], split: Split
) -> PredictionTable:
    """Baseline: every test participant gets the training mean total.

    Args:
        participants: All loaded participants.
        split: The train/test split.

    Returns:
        Predicted totals per instrument.
    """
    table: PredictionTable = {}
    for instrument in config.INSTRUMENTS:
        mean = sum(participants[p].gold.total(instrument) for p in split.train)
        mean /= len(split.train)
        table[instrument] = {pid: mean for pid in split.test}
    return table


def training_mean_items(
    priors: ItemPriors, instrument: str, n_participants: int
) -> list[list[float]]:
    """Baseline at item level: every participant gets the item means.

    Args:
        priors: Training item means.
        instrument: ``"phq9"`` or ``"gad7"``.
        n_participants: Number of rows to produce.

    Returns:
        One row of item means per participant.
    """
    return [list(priors.means[instrument]) for _ in range(n_participants)]


def e5_totals(split: Split) -> PredictionTable:
    """Reference system: E5-large fine-tuned, read from its saved files.

    Args:
        split: The train/test split.

    Returns:
        Predicted totals per instrument.

    Raises:
        ValueError: If a file does not cover exactly the test participants.
    """
    table: PredictionTable = {}
    for instrument in config.INSTRUMENTS:
        frame = pd.read_csv(e5_prediction_path(instrument))
        predictions = dict(
            zip(frame["participant"], frame["y_pred"], strict=True)
        )
        if set(predictions) != set(split.test):
            raise ValueError(
                f"E5 {instrument} predictions do not match the test split."
            )
        table[instrument] = {
            pid: float(predictions[pid]) for pid in split.test
        }
    return table


def run_totals(
    results: dict[str, ParticipantResult], split: Split
) -> PredictionTable:
    """Predictions of one multi-agent run.

    Args:
        results: Traces of the run, keyed by participant id.
        split: The train/test split.

    Returns:
        Predicted totals per instrument.

    Raises:
        ValueError: If the run does not cover every test participant.
    """
    missing = set(split.test) - set(results)
    if missing:
        raise ValueError(f"Run is missing {len(missing)} test participants.")
    return {
        instrument: {
            pid: results[pid].totals[instrument] for pid in split.test
        }
        for instrument in config.INSTRUMENTS
    }


def load_run(directory: Path) -> dict[str, ParticipantResult]:
    """Load the traces of a run folder.

    Args:
        directory: Run folder; traces are in its ``traces`` subfolder.

    Returns:
        Results keyed by participant id.
    """
    return load_traces(directory / "traces")
