"""Comparison tables and the written report."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from mamh import config
from mamh.aggregator import ItemPriors
from mamh.data import Participant
from mamh.evaluation.metrics import clip_total, item_mae, regression_metrics
from mamh.evaluation.systems import (
    PredictionTable,
    e5_totals,
    gold_totals,
    load_run,
    run_totals,
    training_mean_items,
    training_mean_totals,
)
from mamh.results import ParticipantResult
from mamh.splits import Split

BASELINE_NAME = "Training mean"
E5_NAME = "E5-large fine-tuned"
REFERENCE_TOLERANCE = 0.0006


@dataclass
class Report:
    """All tables of one comparison.

    Attributes:
        metrics: RMSE, MAE and R2 per system and instrument.
        review_effect: Metrics of each run before and after the reviewer.
        items: Item-level MAE per system and instrument.
        operations: Cost, latency and reliability per run.
        warnings: Differences with the reference values of the README.
    """

    metrics: pd.DataFrame
    review_effect: pd.DataFrame
    items: pd.DataFrame
    operations: pd.DataFrame
    warnings: list[str]


def _metrics_row(
    system: str,
    instrument: str,
    truth: dict[str, float],
    pred: dict[str, float],
) -> dict:
    """Compute one row of the metrics table.

    Args:
        system: System name.
        instrument: ``"phq9"`` or ``"gad7"``.
        truth: Reference totals by participant.
        pred: Predicted totals by participant.

    Returns:
        A dictionary with system, instrument and the three metrics.
    """
    ids = sorted(truth)
    values = regression_metrics(
        np.array([truth[i] for i in ids]),
        clip_total(np.array([pred[i] for i in ids]), instrument),
    )
    return {"system": system, "instrument": instrument, **values}


def comparison_table(
    systems: dict[str, PredictionTable], truth: PredictionTable
) -> pd.DataFrame:
    """Metrics of every system on the test participants.

    Args:
        systems: Predicted totals per system name.
        truth: Reference totals.

    Returns:
        One row per system and instrument.
    """
    rows = [
        _metrics_row(name, instrument, truth[instrument], table[instrument])
        for name, table in systems.items()
        for instrument in config.INSTRUMENTS
    ]
    return pd.DataFrame(rows)


def check_reference(table: pd.DataFrame) -> list[str]:
    """Compare reproduced reference systems with the published values.

    Args:
        table: Output of :func:`comparison_table`.

    Returns:
        One warning per metric that differs from the text-channel study.
    """
    warnings = []
    for (system, instrument), expected in config.REFERENCE_METRICS.items():
        row = table[
            (table["system"] == system) & (table["instrument"] == instrument)
        ]
        if row.empty:
            continue
        observed = row.iloc[0][["rmse", "mae", "r2"]].to_numpy(dtype=float)
        for name, want, got in zip(
            ("rmse", "mae", "r2"), expected, observed, strict=True
        ):
            if abs(want - got) > REFERENCE_TOLERANCE:
                warnings.append(
                    f"{system} {instrument} {name}: expected {want:.3f}, "
                    f"got {got:.3f}"
                )
    return warnings


def review_effect_table(
    runs: dict[str, dict[str, ParticipantResult]],
    truth: PredictionTable,
    split: Split,
) -> pd.DataFrame:
    """Metrics before and after the coherence review, per run.

    Args:
        runs: Traces per model.
        truth: Reference totals.
        split: The train/test split.

    Returns:
        One row per model, stage and instrument.
    """
    rows = []
    for model, results in runs.items():
        for stage, attribute in (
            ("before review", "totals_pre_review"),
            ("after review", "totals"),
        ):
            for instrument in config.INSTRUMENTS:
                pred = {
                    pid: getattr(results[pid], attribute)[instrument]
                    for pid in split.test
                }
                row = _metrics_row(model, instrument, truth[instrument], pred)
                row["stage"] = stage
                rows.append(row)
    return pd.DataFrame(rows)


def item_level_table(
    runs: dict[str, dict[str, ParticipantResult]],
    participants: dict[str, Participant],
    split: Split,
    priors: ItemPriors,
) -> pd.DataFrame:
    """Item-level MAE of each run and of the item-mean baseline.

    Args:
        runs: Traces per model.
        participants: All loaded participants.
        split: The train/test split.
        priors: Training item means.

    Returns:
        One row per system and instrument.
    """
    rows = []
    for instrument in config.INSTRUMENTS:
        true_items = np.array(
            [participants[p].gold.items(instrument) for p in split.test]
        )
        baseline = np.array(
            training_mean_items(priors, instrument, len(split.test))
        )
        rows.append(
            {
                "system": BASELINE_NAME,
                "instrument": instrument,
                "item_mae": item_mae(baseline, true_items),
            }
        )
        for model, results in runs.items():
            predicted = np.array(
                [
                    [r.final_score for r in results[p].items[instrument]]
                    for p in split.test
                ]
            )
            rows.append(
                {
                    "system": model,
                    "instrument": instrument,
                    "item_mae": item_mae(predicted, true_items),
                }
            )
    return pd.DataFrame(rows)


def operations_table(
    runs: dict[str, dict[str, ParticipantResult]], split: Split
) -> pd.DataFrame:
    """Cost, latency and reliability of each run.

    Args:
        runs: Traces per model.
        split: The train/test split.

    Returns:
        One row per model.
    """
    rows = []
    for model, results in runs.items():
        subset = [results[pid] for pid in split.test]
        n_items = sum(len(r.items[i]) for r in subset for i in r.items)
        imputed = sum(
            1
            for r in subset
            for rows_ in r.items.values()
            for x in rows_
            if x.source == "imputed"
        )
        calls = [c for r in subset for c in r.calls.values()]
        rows.append(
            {
                "system": model,
                "participants": len(subset),
                "degraded": sum(r.degraded for r in subset),
                "agent_failures": sum(len(r.errors) for r in subset),
                "repaired_calls": sum(c.repaired for c in calls),
                "imputed_items_pct": 100.0 * imputed / max(n_items, 1),
                "human_review_flags": sum(
                    r.needs_human_review for r in subset
                ),
                "wall_s_per_participant": float(
                    np.mean([r.wall_s for r in subset])
                ),
                "llm_calls": sum(c.llm_calls for c in calls),
                "prompt_tokens": sum(c.prompt_tokens for c in calls),
                "completion_tokens": sum(c.completion_tokens for c in calls),
            }
        )
    return pd.DataFrame(rows)


def build_report(
    run_dirs: dict[str, Path],
    participants: dict[str, Participant],
    split: Split,
) -> Report:
    """Build every table of the comparison.

    Args:
        run_dirs: Run folder per model name.
        participants: All loaded participants.
        split: The train/test split.

    Returns:
        The tables and the reference-check warnings.
    """
    truth = gold_totals(participants, split)
    runs = {model: load_run(path) for model, path in run_dirs.items()}
    systems: dict[str, PredictionTable] = {
        BASELINE_NAME: training_mean_totals(participants, split),
        E5_NAME: e5_totals(split),
    }
    for model, results in runs.items():
        systems[model] = run_totals(results, split)
    metrics = comparison_table(systems, truth)
    priors = ItemPriors.from_gold([participants[p].gold for p in split.train])
    return Report(
        metrics=metrics,
        review_effect=review_effect_table(runs, truth, split),
        items=item_level_table(runs, participants, split, priors),
        operations=operations_table(runs, split),
        warnings=check_reference(metrics),
    )


def markdown_table(frame: pd.DataFrame, digits: int = 3) -> str:
    """Render a data frame as a GitHub-style Markdown table.

    Args:
        frame: Data to render.
        digits: Decimals for float columns.

    Returns:
        The Markdown text.
    """

    def cell(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    header = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = [
        "| " + " | ".join(cell(v) for v in row) + " |"
        for row in frame.itertuples(index=False)
    ]
    return "\n".join([header, rule, *body])


def _wide_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Pivot the metrics so each system has one row.

    Args:
        metrics: Long table from :func:`comparison_table`.

    Returns:
        A table with RMSE, MAE and R2 columns for each instrument.
    """
    wide = metrics.pivot(index="system", columns="instrument")
    wide.columns = [
        f"{inst.upper()} {name.upper()}" for name, inst in wide.columns
    ]
    order = [
        f"{i.upper()} {m}"
        for i in config.INSTRUMENTS
        for m in ("RMSE", "MAE", "R2")
    ]
    order_index = [BASELINE_NAME, E5_NAME] + [
        s for s in wide.index if s not in (BASELINE_NAME, E5_NAME)
    ]
    return wide.loc[order_index, order].reset_index()


def render_markdown(report: Report, models: list[str]) -> str:
    """Compose the Markdown report.

    Args:
        report: Tables to include.
        models: Models evaluated, in display order.

    Returns:
        The Markdown document.
    """
    review = report.review_effect.copy()
    review = review.pivot_table(
        index=["system", "stage"], columns="instrument", values="rmse"
    ).reset_index()
    review = review[["system", "stage", "phq9", "gad7"]]
    review.columns = ["system", "stage", "PHQ9 RMSE", "GAD7 RMSE"]
    sections = [
        "# Comparison on the 48 test participants",
        f"Models: {', '.join(models)}",
        "## Totals: RMSE, MAE and R2\n"
        + markdown_table(_wide_metrics(report.metrics)),
        "## RMSE before and after the coherence review\n"
        + markdown_table(review),
        "## Item-level MAE\n" + markdown_table(report.items),
        "## Cost and reliability\n"
        + markdown_table(report.operations, digits=1),
    ]
    if report.warnings:
        sections.append(
            "## Reference check\n"
            + "\n".join(f"- {line}" for line in report.warnings)
        )
    else:
        sections.append(
            "## Reference check\nThe training mean and E5-large reproduce the "
            "values of the text-channel study."
        )
    return "\n\n".join(sections) + "\n"


def write_report(report: Report, models: list[str]) -> Path:
    """Write the Markdown report and the CSV tables.

    Args:
        report: Tables to write.
        models: Models evaluated, in display order.

    Returns:
        Path of the Markdown file.
    """
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = config.REPORTS_DIR / f"comparison_{stamp}"
    report.metrics.to_csv(f"{base}_metrics.csv", index=False)
    report.review_effect.to_csv(f"{base}_review_effect.csv", index=False)
    report.items.to_csv(f"{base}_items.csv", index=False)
    report.operations.to_csv(f"{base}_operations.csv", index=False)
    markdown_path = Path(f"{base}.md")
    markdown_path.write_text(render_markdown(report, models), encoding="utf-8")
    return markdown_path
