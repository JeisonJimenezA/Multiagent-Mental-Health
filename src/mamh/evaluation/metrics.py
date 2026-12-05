"""Regression metrics used to compare systems."""

from __future__ import annotations

import numpy as np

from mamh import config


def regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute RMSE, MAE and R-squared.

    The definitions match the text-channel study: R-squared is one minus the
    ratio of the residual to the total sum of squares of the test scores, so
    a prediction equal to the test mean would give 0.

    Args:
        y_true: Reference scores.
        y_pred: Predicted scores, same length.

    Returns:
        Dictionary with ``rmse``, ``mae`` and ``r2``.

    Raises:
        ValueError: If the arrays differ in length or are empty.
    """
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if truth.shape != pred.shape or truth.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and aligned.")
    residual = truth - pred
    total = float(np.sum((truth - truth.mean()) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(1.0 - np.sum(residual**2) / total)
        if total
        else float("nan"),
    }


def clip_total(values: np.ndarray, instrument: str) -> np.ndarray:
    """Clip predicted totals to the questionnaire range.

    Args:
        values: Predicted totals.
        instrument: ``"phq9"`` or ``"gad7"``.

    Returns:
        The clipped array.
    """
    low, high = config.SCORE_RANGE[instrument]
    return np.clip(np.asarray(values, dtype=float), low, high)


def item_mae(pred_items: np.ndarray, true_items: np.ndarray) -> float:
    """Mean absolute error over every participant and item.

    Args:
        pred_items: Array of shape ``(participants, items)``.
        true_items: Array of the same shape.

    Returns:
        The mean absolute error.
    """
    return float(
        np.mean(np.abs(np.asarray(pred_items) - np.asarray(true_items)))
    )
