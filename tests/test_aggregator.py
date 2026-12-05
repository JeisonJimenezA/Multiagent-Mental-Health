import pytest

from conftest import TRANSCRIPT, make_items
from mamh.aggregator import (
    Grounder,
    ItemPriors,
    apply_adjustments,
    compute_total,
    decide_human_review,
    normalize_text,
    score_instrument,
)
from mamh.data import Gold
from mamh.schemas import (
    CoherenceReview,
    PHQ9Assessment,
    SafetyAssessment,
    ScoreAdjustment,
)


def test_normalize_text_removes_punctuation_and_case():
    assert normalize_text("¡Hola,  MUNDO!") == "hola mundo"


def test_grounder_accepts_verbatim_quote_with_other_punctuation():
    grounder = Grounder(TRANSCRIPT)
    assert grounder.is_grounded("muy triste casi todos los días")
    assert grounder.is_grounded(
        "Me siento muy TRISTE, casi todos los dias".replace("dias", "días")
    )


def test_grounder_rejects_invented_or_too_short_quotes():
    grounder = Grounder(TRANSCRIPT)
    assert not grounder.is_grounded("nunca duermo nada")
    assert not grounder.is_grounded("triste")
    assert not grounder.is_grounded("")


def test_grounder_checks_each_fragment_around_an_ellipsis():
    grounder = Grounder(TRANSCRIPT)
    assert grounder.is_grounded("muy triste ... no puedo dormir")
    assert not grounder.is_grounded("muy triste ... nunca duermo nada")


def test_priors_are_item_means():
    golds = [Gold((0,) * 9, (2,) * 7, 0, 14), Gold((2,) * 9, (0,) * 7, 18, 0)]
    priors = ItemPriors.from_gold(golds)
    assert priors.means["phq9"] == (1.0,) * 9
    with pytest.raises(ValueError):
        ItemPriors.from_gold([])


def test_items_without_verified_quote_are_imputed(priors):
    assessment = PHQ9Assessment.model_validate(
        make_items(
            9,
            {
                1: (3, ["una frase inventada por el modelo"]),
                2: (3, ["muy triste casi todos los días"]),
            },
        )
    )
    rows = score_instrument("phq9", assessment, Grounder(TRANSCRIPT), priors)
    assert rows[0].source == "imputed" and rows[0].final_score == 1.0
    assert rows[0].rejected_quotes
    assert rows[1].source == "agent" and rows[1].final_score == 3.0
    assert compute_total(rows, "phq9", final=True) == 3.0 + 8.0


def test_missing_assessment_imputes_everything(priors):
    rows = score_instrument("gad7", None, Grounder(TRANSCRIPT), priors)
    assert all(r.source == "imputed" for r in rows)
    assert compute_total(rows, "gad7", final=True) == 7.0


def _rows(priors):
    assessment = PHQ9Assessment.model_validate(
        make_items(9, {2: (3, ["muy triste casi todos los días"])})
    )
    return {
        "phq9": score_instrument(
            "phq9", assessment, Grounder(TRANSCRIPT), priors
        )
    }


def _review(**kwargs):
    base = {
        "instrument": "phq9",
        "item": 2,
        "new_score": 2,
        "evidence_quote": "muy triste casi todos los días",
        "reason": "r",
    }
    base.update(kwargs)
    return CoherenceReview(adjustments=[ScoreAdjustment(**base)], summary="s")


def test_valid_adjustment_is_applied(priors):
    rows = _rows(priors)
    applied, rejected = apply_adjustments(
        rows, _review(), Grounder(TRANSCRIPT)
    )
    assert len(applied) == 1 and not rejected
    assert rows["phq9"][1].final_score == 2.0
    assert rows["phq9"][1].source == "reviewed"
    assert rows["phq9"][1].pre_review_score == 3.0


@pytest.mark.parametrize(
    "change",
    [
        {"new_score": 0},  # more than one level
        {"new_score": 3},  # no change
        {"evidence_quote": "frase que no existe en el texto"},
        {"item": 5},  # item without evidence
        {"item": 12},  # unknown item
    ],
)
def test_invalid_adjustments_are_rejected(priors, change):
    rows = _rows(priors)
    applied, rejected = apply_adjustments(
        rows, _review(**change), Grounder(TRANSCRIPT)
    )
    assert not applied and len(rejected) == 1
    assert rejected[0]["rejected_because"]
    assert rows["phq9"][1].final_score == 3.0


def test_human_review_rules(priors):
    grounder = Grounder(TRANSCRIPT)
    rows = _rows(priors)["phq9"]
    quiet = SafetyAssessment(
        risk_detected=False, evidence_quotes=[], rationale=""
    )
    assert decide_human_review(quiet, rows, grounder) == (False, [])

    flagged, reasons = decide_human_review(None, rows, grounder)
    assert flagged and "safety agent unavailable" in reasons

    risky = SafetyAssessment(
        risk_detected=True,
        evidence_quotes=["no existe en el texto"],
        rationale="",
    )
    flagged, reasons = decide_human_review(risky, rows, grounder)
    assert flagged and "risk quote could not be verified" in reasons


def test_item9_above_zero_escalates(priors):
    assessment = PHQ9Assessment.model_validate(
        make_items(9, {9: (1, ["no puedo dormir bien"])})
    )
    rows = score_instrument("phq9", assessment, Grounder(TRANSCRIPT), priors)
    quiet = SafetyAssessment(
        risk_detected=False, evidence_quotes=[], rationale=""
    )
    flagged, reasons = decide_human_review(quiet, rows, Grounder(TRANSCRIPT))
    assert flagged and reasons == ["PHQ-9 item 9 scored above 0"]
