import pytest

from conftest import FakeClient
from mamh.llm.ollama_client import OllamaError
from mamh.orchestrator import Supervisor
from mamh.results import ParticipantResult


def run(interview, priors, overrides=None):
    client = FakeClient(overrides)
    return Supervisor(client, "fake:cloud", priors).process(interview), client


def test_full_workflow_totals_and_trace(interview, priors):
    result, client = run(interview, priors)
    assert result.stages == [
        "received",
        "evidence",
        "scoring",
        "review",
        "aggregated",
    ]
    assert sorted(client.calls) == [
        "coherence",
        "evidence",
        "gad7",
        "phq9",
        "safety",
    ]
    # PHQ-9: item 2 scored 3, lowered to 2 by the reviewer; the rest imputed.
    assert result.totals_pre_review["phq9"] == pytest.approx(3 + 8)
    assert result.totals["phq9"] == pytest.approx(2 + 8)
    # GAD-7: item 3 scored 2, the reviewer's invalid quote is rejected.
    assert result.totals["gad7"] == pytest.approx(2 + 6)
    assert len(result.review_applied) == 1
    assert result.review_rejected[0]["rejected_because"] == (
        "quote not found in the transcript"
    )
    assert not result.needs_human_review and not result.degraded
    assert result.calls["phq9"].prompt_tokens == 10


def test_trace_round_trips_through_json(interview, priors, tmp_path):
    result, _ = run(interview, priors)
    path = result.save(tmp_path)
    loaded = ParticipantResult.model_validate_json(path.read_text("utf-8"))
    assert loaded == result


def test_failed_specialist_is_imputed_and_review_skipped(interview, priors):
    result, client = run(interview, priors, {"phq9": OllamaError("down")})
    assert result.degraded and "phq9" in result.errors
    assert "coherence" not in client.calls
    assert "review_skipped" in result.stages
    assert result.totals["phq9"] == pytest.approx(9.0)
    assert all(r.source == "imputed" for r in result.items["phq9"])


def test_failed_extractor_does_not_stop_scoring(interview, priors):
    result, _ = run(interview, priors, {"evidence": OllamaError("down")})
    assert result.evidence is None and "evidence" in result.errors
    assert result.totals["phq9"] == pytest.approx(2 + 8)


def test_failed_safety_agent_flags_human_review(interview, priors):
    result, _ = run(interview, priors, {"safety": OllamaError("down")})
    assert result.needs_human_review
    assert "safety agent unavailable" in result.human_review_reasons


def test_invalid_json_is_repaired_once(interview, priors):
    client = FakeClient({"safety": "this is not json"})
    original = client.chat
    seen = {"safety": 0}

    def chat(model, system, user, schema=None):
        if client._key(system) == "safety":
            seen["safety"] += 1
            if seen["safety"] == 2:
                client.overrides.pop("safety")
        return original(model, system, user, schema)

    client.chat = chat
    result = Supervisor(client, "fake:cloud", priors).process(interview)
    assert result.safety is not None
    assert result.calls["safety"].repaired
    assert result.calls["safety"].llm_calls == 2


def test_unrepairable_reply_degrades_instead_of_crashing(interview, priors):
    result, _ = run(interview, priors, {"safety": "still not json"})
    assert result.safety is None and "safety" in result.errors
    assert result.needs_human_review
