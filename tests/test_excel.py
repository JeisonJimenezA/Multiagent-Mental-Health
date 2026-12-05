import pandas as pd
from openpyxl import load_workbook

from conftest import FakeClient
from mamh.aggregator import ItemPriors
from mamh.data import Gold, Interview, Participant
from mamh.evaluation.excel import build_sheets, retry_notes, write_workbook
from mamh.evaluation.report import BASELINE_NAME, E5_NAME
from mamh.orchestrator import Supervisor
from mamh.splits import Split


def test_workbook_has_the_expected_sheets_and_values(tmp_path):
    gold = Gold((1,) * 9, (1,) * 7, 9.0, 7.0)
    text = "Me siento muy triste casi todos los días y no puedo dormir bien."
    participants = {
        pid: Participant(Interview(pid, {"Q01": text}), gold)
        for pid in ("UTB_1", "UTB_2", "UTB_3")
    }
    split = Split(train=("UTB_1",), test=("UTB_2", "UTB_3"))
    priors = ItemPriors.from_gold([gold])
    supervisor = Supervisor(FakeClient(), "fake:cloud", priors)
    results = {
        pid: supervisor.process(participants[pid].interview)
        for pid in split.test
    }
    flat = {
        i: {pid: 9.0 if i == "phq9" else 7.0 for pid in split.test}
        for i in ("phq9", "gad7")
    }
    systems = {
        BASELINE_NAME: flat,
        E5_NAME: flat,
        "fake:cloud": {
            i: {pid: results[pid].totals[i] for pid in split.test}
            for i in ("phq9", "gad7")
        },
    }
    sheets = build_sheets(
        systems, {"fake:cloud": results}, participants, split
    )
    path = write_workbook(sheets, tmp_path / "out.xlsx")

    book = load_workbook(path)
    assert book.sheetnames == list(sheets)
    assert "Summary" in book.sheetnames and "Item_Detail" in book.sheetnames
    summary = pd.read_excel(path, sheet_name="Summary")
    assert summary["System"].tolist() == [
        "Training mean",
        "E5-large fine-tuned",
        "fake",
    ]
    assert summary.loc[2, "PHQ-9 RMSE"] == 1.0
    assert book["Summary"].freeze_panes == "A2"
    detail = pd.read_excel(path, sheet_name="Item_Detail")
    assert len(detail) == 2 * (9 + 7)
    adjustments = pd.read_excel(path, sheet_name="Review_Adjustments")
    assert set(adjustments["Status"]) == {"applied", "rejected"}


def test_retry_notes_report_only_runs_with_a_backup_folder(tmp_path):
    retried = tmp_path / "a"
    (retried / "traces_attempt1").mkdir(parents=True)
    (retried / "traces_attempt1" / "UTB_1.json").write_text("{}")
    clean = tmp_path / "b"
    clean.mkdir()
    notes = retry_notes({"m1:cloud": retried, "m2:cloud": clean})
    assert len(notes) == 1
    assert notes[0][0] == "Retry: m1"
    assert "1 participants" in notes[0][1]
