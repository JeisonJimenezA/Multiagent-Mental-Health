import json

import pandas as pd
import pytest

from conftest import FakeClient
from mamh import config, runner
from mamh.aggregator import ItemPriors
from mamh.data import Gold, Interview, Participant
from mamh.evaluation.report import (
    check_reference,
    comparison_table,
    markdown_table,
)

TEXT = "Me siento muy triste casi todos los días y no puedo dormir bien."


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    gold = Gold((1,) * 9, (1,) * 7, 9.0, 7.0)
    participants = {
        pid: Participant(Interview(pid, {"Q01": TEXT}), gold)
        for pid in ("UTB_1", "UTB_2", "UTB_3")
    }
    return participants, ItemPriors.from_gold([gold]), FakeClient()


def test_run_model_writes_traces_and_metadata(setup):
    participants, priors, client = setup
    ids = ("UTB_1", "UTB_2")
    run_dir = runner.create_run_dir("fake:cloud", "test")
    runner.run_model(
        "fake:cloud",
        participants,
        ids,
        priors,
        client,
        run_dir,
        mode="test",
        workers=2,
    )
    assert sorted(p.stem for p in (run_dir / "traces").glob("*.json")) == [
        "UTB_1",
        "UTB_2",
    ]
    meta = json.loads((run_dir / runner.RUN_FILE).read_text("utf-8"))
    assert meta["finished_at"] and meta["mode"] == "test"
    assert "api_key" not in meta["settings"]


def test_resume_skips_participants_that_already_have_a_trace(setup):
    participants, priors, client = setup
    run_dir = runner.create_run_dir("fake:cloud", "test")
    ids = ("UTB_1", "UTB_2")
    runner.run_model(
        "fake:cloud",
        participants,
        ids[:1],
        priors,
        client,
        run_dir,
        mode="test",
        workers=1,
    )
    first_calls = len(client.calls)
    runner.run_model(
        "fake:cloud",
        participants,
        ids,
        priors,
        client,
        run_dir,
        mode="test",
        workers=1,
        resume=True,
    )
    assert len(client.calls) - first_calls == 5  # only UTB_2, five agents


def test_find_latest_runs_ignores_smoke_and_unfinished(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)

    def make(name, **meta):
        folder = tmp_path / name
        folder.mkdir()
        (folder / runner.RUN_FILE).write_text(json.dumps(meta))

    make("a", model="m1", mode="test", finished_at="2026-01-01T00:00:00")
    make("b", model="m1", mode="test", finished_at="2026-02-01T00:00:00")
    make("c", model="m1", mode="smoke", finished_at="2026-03-01T00:00:00")
    make("d", model="m2", mode="test", finished_at=None)
    found = runner.find_latest_runs(("m1", "m2"))
    assert found == {"m1": tmp_path / "b"}


def test_comparison_table_and_reference_check():
    truth = {"phq9": {"a": 10.0, "b": 20.0}, "gad7": {"a": 5.0, "b": 15.0}}
    perfect = {k: dict(v) for k, v in truth.items()}
    table = comparison_table({"Training mean": perfect}, truth)
    assert table["rmse"].tolist() == [0.0, 0.0]
    # a perfect "training mean" cannot match the published reference values
    assert any("Training mean phq9 rmse" in w for w in check_reference(table))


def test_markdown_table_formats_floats():
    frame = pd.DataFrame({"system": ["a"], "rmse": [1.23456]})
    assert markdown_table(frame).splitlines()[2] == "| a | 1.235 |"
