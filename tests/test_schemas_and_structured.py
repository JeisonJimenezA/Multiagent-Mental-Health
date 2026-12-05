import pytest
from pydantic import ValidationError

from conftest import make_items
from mamh.llm.structured import coerce_payload, extract_json, json_schema_for
from mamh.schemas import (
    CoherenceReview,
    EvidenceReport,
    GAD7Assessment,
    PHQ9Assessment,
)


def test_phq9_requires_exactly_nine_numbered_items():
    PHQ9Assessment.model_validate(make_items(9, {}))
    with pytest.raises(ValidationError):
        PHQ9Assessment.model_validate(make_items(8, {}))
    shuffled = make_items(9, {})
    shuffled["items"].reverse()
    with pytest.raises(ValidationError):
        PHQ9Assessment.model_validate(shuffled)


def test_gad7_requires_exactly_seven_items():
    GAD7Assessment.model_validate(make_items(7, {}))
    with pytest.raises(ValidationError):
        GAD7Assessment.model_validate(make_items(9, {}))


def test_score_out_of_range_is_rejected():
    payload = make_items(7, {1: (4, [])})
    with pytest.raises(ValidationError):
        GAD7Assessment.model_validate(payload)


def test_exported_schema_has_no_references():
    schema = json_schema_for(PHQ9Assessment)
    assert "$ref" not in str(schema) and "$defs" not in schema
    item = schema["properties"]["items"]["items"]
    assert item["properties"]["score"]["maximum"] == 3


def test_extract_json_handles_fences_and_prefix():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Reasoning first. {"a": 1} trailing') == {"a": 1}
    assert extract_json("no json here") is None
    assert extract_json("") is None


def test_extract_json_accepts_a_bare_array():
    assert extract_json('Here: [{"a": 1}, {"a": 2}]') == [{"a": 1}, {"a": 2}]


def test_bare_list_is_wrapped_into_the_single_field():
    entry = {
        "symptom": "phq2",
        "question": "Q01",
        "quote": "me siento mal",
        "temporality": "recent",
        "polarity": "present",
    }
    wrapped = coerce_payload(EvidenceReport, [entry])
    assert EvidenceReport.model_validate(wrapped).evidence[0].symptom == "phq2"
    assert coerce_payload(EvidenceReport, {"evidence": []}) == {"evidence": []}
    assert coerce_payload(CoherenceReview, [1]) == [1]
