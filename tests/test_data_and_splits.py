import pandas as pd
import pytest

from mamh import config, splits
from mamh.data import load_participants


def make_session(root, name, answers, phq9, gad7):
    folder = root / name
    transcripts = folder / "features" / "transcription"
    transcripts.mkdir(parents=True)
    for question, text in answers.items():
        (transcripts / f"audio_{question}_transcription.txt").write_text(
            text, encoding="utf-8"
        )
    with pd.ExcelWriter(folder / f"datos_experimento_{name}.xlsx") as writer:
        for sheet, values in (
            ("PHQ9_Respuestas", phq9),
            ("GAD7_Respuestas", gad7),
        ):
            pd.DataFrame(
                {
                    "Numero_Pregunta": range(1, len(values) + 1),
                    "Valor_Respuesta": values,
                }
            ).to_excel(writer, sheet_name=sheet, index=False)
        pd.DataFrame(
            {"PHQ9_Total": [sum(phq9)], "GAD7_Total": [sum(gad7)]}
        ).to_excel(writer, sheet_name="Puntajes_Totales", index=False)


@pytest.fixture
def data_dir(tmp_path):
    make_session(
        tmp_path,
        "UTB_001",
        {"Q01": "Estoy bien.", "Q04": "OMITIDA"},
        [1] * 9,
        [0] * 7,
    )
    make_session(
        tmp_path,
        "UTB_002",
        {"Q01": "Estoy mal.", "Q02": "Muy mal."},
        [2] * 9,
        [1] * 7,
    )
    make_session(tmp_path, "UTB_003", {}, [0] * 9, [0] * 7)  # no transcript
    return tmp_path


def test_loader_skips_omitted_answers_and_incomplete_sessions(data_dir):
    participants = load_participants(data_dir)
    assert sorted(participants) == ["UTB_001", "UTB_002"]
    first = participants["UTB_001"]
    assert first.interview.answers == {"Q01": "Estoy bien."}
    assert first.gold.phq9_total == 9 and first.gold.gad7_items == (0,) * 7
    assert "Estoy mal." in participants["UTB_002"].interview.full_text()


def test_missing_data_dir_has_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="MAMH_DATA_DIR"):
        load_participants(tmp_path / "nope")


def test_split_comes_from_reference_predictions(
    data_dir, tmp_path, monkeypatch
):
    participants = load_participants(data_dir)
    reference = tmp_path / "e5"
    reference.mkdir()
    for tag in ("PHQ9", "GAD7"):
        pd.DataFrame(
            {"participant": ["UTB_002"], "y_true": [1.0], "y_pred": [1.0]}
        ).to_csv(
            reference / f"{config.E5_ARM}__{tag}__42__finetuned_cv.csv",
            index=False,
        )
    monkeypatch.setattr(config, "E5_PREDICTIONS_DIR", reference)
    monkeypatch.setattr(config, "EXPECTED_TRAIN_SIZE", 1)
    monkeypatch.setattr(config, "EXPECTED_TEST_SIZE", 1)

    split = splits.build_split(participants)
    assert split.test == ("UTB_002",) and split.train == ("UTB_001",)

    path = splits.save_split(split, tmp_path / "split.json")
    assert splits.load_split(path) == split


def test_split_sizes_are_checked(data_dir, tmp_path, monkeypatch):
    participants = load_participants(data_dir)
    reference = tmp_path / "e5"
    reference.mkdir()
    for tag in ("PHQ9", "GAD7"):
        pd.DataFrame(
            {"participant": ["UTB_002"], "y_true": [1.0], "y_pred": [1.0]}
        ).to_csv(
            reference / f"{config.E5_ARM}__{tag}__42__finetuned_cv.csv",
            index=False,
        )
    monkeypatch.setattr(config, "E5_PREDICTIONS_DIR", reference)
    with pytest.raises(ValueError, match="Unexpected split sizes"):
        splits.build_split(participants)
