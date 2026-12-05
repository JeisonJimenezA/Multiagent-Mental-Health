"""Train/test split shared with the text-channel study.

The test participants are read from the predictions of the reference model
(E5-large), which were produced on the original hold-out. Reading them avoids
re-deriving the split and guarantees that every system in the comparison is
scored on exactly the same people. The split is stored in a small JSON file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mamh import config
from mamh.data import Participant


@dataclass(frozen=True)
class Split:
    """Train and test participant ids.

    Attributes:
        train: Ids used to compute training statistics (item means).
        test: Ids used for the single confirmatory evaluation.
    """

    train: tuple[str, ...]
    test: tuple[str, ...]


def e5_prediction_path(instrument: str) -> Path:
    """Locate the reference E5 prediction file of one instrument.

    Args:
        instrument: ``"phq9"`` or ``"gad7"``.

    Returns:
        Path to the CSV with columns ``participant, y_true, y_pred``.
    """
    tag = config.E5_TARGET_TAGS[instrument]
    name = f"{config.E5_ARM}__{tag}__42__finetuned_cv.csv"
    return config.E5_PREDICTIONS_DIR / name


def build_split(participants: dict[str, Participant]) -> Split:
    """Derive the split from the reference predictions.

    Args:
        participants: All loaded participants.

    Returns:
        The split. Test ids are those of the E5 prediction files; train ids
        are every other loaded participant.

    Raises:
        FileNotFoundError: If a reference prediction file is missing.
        ValueError: If the files disagree, an id is unknown, or the sizes do
            not match the study (110 train, 48 test).
    """
    test_sets = []
    for instrument in config.INSTRUMENTS:
        path = e5_prediction_path(instrument)
        if not path.is_file():
            raise FileNotFoundError(f"Reference predictions not found: {path}")
        test_sets.append(set(pd.read_csv(path)["participant"]))
    if test_sets[0] != test_sets[1]:
        raise ValueError("PHQ-9 and GAD-7 reference files list different ids")
    test = sorted(test_sets[0])
    unknown = set(test) - set(participants)
    if unknown:
        raise ValueError(f"Test ids missing from the data: {sorted(unknown)}")
    train = sorted(set(participants) - set(test))
    if (
        len(train) != config.EXPECTED_TRAIN_SIZE
        or len(test) != config.EXPECTED_TEST_SIZE
    ):
        raise ValueError(
            f"Unexpected split sizes: train={len(train)} test={len(test)}"
        )
    return Split(tuple(train), tuple(test))


def save_split(split: Split, path: Path | None = None) -> Path:
    """Write the split to JSON.

    Args:
        split: The split to store.
        path: Destination. Defaults to :data:`mamh.config.SPLIT_PATH`.

    Returns:
        The path written.
    """
    target = Path(path or config.SPLIT_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": f"{config.E5_ARM} prediction files (test ids)",
        "train": list(split.train),
        "test": list(split.test),
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def load_split(path: Path | None = None) -> Split:
    """Read the split from JSON.

    Args:
        path: Source file. Defaults to :data:`mamh.config.SPLIT_PATH`.

    Returns:
        The stored split.

    Raises:
        FileNotFoundError: If the file does not exist; run ``build-split``.
    """
    source = Path(path or config.SPLIT_PATH)
    if not source.is_file():
        raise FileNotFoundError(
            f"Split file not found: {source}. Run 'python -m mamh "
            "build-split' first."
        )
    payload = json.loads(source.read_text(encoding="utf-8"))
    return Split(tuple(payload["train"]), tuple(payload["test"]))
