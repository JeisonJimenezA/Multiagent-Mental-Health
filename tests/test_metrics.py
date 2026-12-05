import numpy as np
import pytest

from mamh.evaluation.metrics import clip_total, item_mae, regression_metrics


def test_regression_metrics_known_values():
    truth = np.array([0.0, 2.0, 4.0])
    pred = np.array([1.0, 2.0, 5.0])
    metrics = regression_metrics(truth, pred)
    assert metrics["rmse"] == pytest.approx(np.sqrt(2 / 3))
    assert metrics["mae"] == pytest.approx(2 / 3)
    assert metrics["r2"] == pytest.approx(1 - 2 / 8)


def test_mean_prediction_gives_zero_r2():
    truth = np.array([1.0, 2.0, 6.0])
    metrics = regression_metrics(truth, np.full(3, truth.mean()))
    assert metrics["r2"] == pytest.approx(0.0)


def test_metrics_reject_misaligned_input():
    with pytest.raises(ValueError):
        regression_metrics(np.array([1.0]), np.array([1.0, 2.0]))


def test_clip_and_item_mae():
    assert clip_total(np.array([-3, 5, 40]), "phq9").tolist() == [0, 5, 27]
    assert clip_total(np.array([30]), "gad7").tolist() == [21]
    assert item_mae(np.array([[1, 2]]), np.array([[0, 4]])) == pytest.approx(
        1.5
    )
