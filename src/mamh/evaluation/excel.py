"""Excel workbook with the results of the test runs.

The layout follows the workbook of the MentalriskES analysis: one sheet per
table, a blue header row, frozen first row and automatic column widths.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from mamh import config
from mamh.aggregator import ItemPriors
from mamh.data import Participant
from mamh.evaluation.metrics import clip_total
from mamh.evaluation.report import (
    BASELINE_NAME,
    E5_NAME,
    check_reference,
    comparison_table,
    item_level_table,
    operations_table,
    review_effect_table,
)
from mamh.evaluation.systems import (
    PredictionTable,
    e5_totals,
    gold_totals,
    load_run,
    run_totals,
    training_mean_totals,
)
from mamh.results import ParticipantResult
from mamh.splits import Split

HEADER_FILL = PatternFill("solid", fgColor="2E75B6")
HEADER_FONT = Font(bold=True, color="FFFFFF", size=11)
THIN = Side(style="thin")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
MAX_WIDTH = 40

# Severity bands as (label, lower bound, upper bound), inclusive.
BANDS = {
    "phq9": (
        ("Minimal (0-4)", 0, 4),
        ("Mild (5-9)", 5, 9),
        ("Moderate (10-14)", 10, 14),
        ("Moderately severe (15-19)", 15, 19),
        ("Severe (20-27)", 20, 27),
    ),
    "gad7": (
        ("Minimal (0-4)", 0, 4),
        ("Mild (5-9)", 5, 9),
        ("Moderate (10-14)", 10, 14),
        ("Severe (15-21)", 15, 21),
    ),
}
INSTRUMENT_LABEL = {"phq9": "PHQ-9", "gad7": "GAD-7"}


def short_name(system: str) -> str:
    """Shorten a model name for use as a column prefix.

    Args:
        system: System or model name, for example ``glm-5.3:cloud``.

    Returns:
        The name without the ``:cloud`` suffix.
    """
    return system.split(":")[0]


def summary_sheet(metrics: pd.DataFrame) -> pd.DataFrame:
    """One row per system with RMSE, MAE and R2 of both questionnaires.

    Args:
        metrics: Long table from :func:`comparison_table`.

    Returns:
        The wide summary table.
    """
    rows = []
    for system, group in metrics.groupby("system", sort=False):
        row: dict = {"System": short_name(system)}
        for instrument in config.INSTRUMENTS:
            values = group[group["instrument"] == instrument].iloc[0]
            label = INSTRUMENT_LABEL[instrument]
            row[f"{label} RMSE"] = values["rmse"]
            row[f"{label} MAE"] = values["mae"]
            row[f"{label} R2"] = values["r2"]
        rows.append(row)
    return pd.DataFrame(rows)


def item_mae_sheet(
    runs: dict[str, dict[str, ParticipantResult]],
    participants: dict[str, Participant],
    split: Split,
    priors: ItemPriors,
) -> pd.DataFrame:
    """MAE and RMSE per questionnaire item, for the baseline and each run.

    Args:
        runs: Traces per model.
        participants: All loaded participants.
        split: The train/test split.
        priors: Training item means.

    Returns:
        One row per item.
    """
    rows = []
    for instrument in config.INSTRUMENTS:
        truth = np.array(
            [participants[p].gold.items(instrument) for p in split.test],
            dtype=float,
        )
        predictions = {
            BASELINE_NAME: np.tile(priors.means[instrument], (len(truth), 1))
        }
        for model, results in runs.items():
            predictions[model] = np.array(
                [
                    [r.final_score for r in results[p].items[instrument]]
                    for p in split.test
                ]
            )
        for index in range(config.N_ITEMS[instrument]):
            row: dict = {
                "Item": f"{INSTRUMENT_LABEL[instrument]} item {index + 1}",
                "Scale": INSTRUMENT_LABEL[instrument],
            }
            for system, matrix in predictions.items():
                error = matrix[:, index] - truth[:, index]
                row[f"{short_name(system)} MAE"] = float(
                    np.mean(np.abs(error))
                )
                row[f"{short_name(system)} RMSE"] = float(
                    np.sqrt(np.mean(error**2))
                )
            rows.append(row)
    return pd.DataFrame(rows)


def severity_sheet(
    systems: dict[str, PredictionTable],
    truth: PredictionTable,
) -> pd.DataFrame:
    """Total-score error by severity band of the reference score.

    Args:
        systems: Predicted totals per system.
        truth: Reference totals.

    Returns:
        MAE and mean signed error per band and system.
    """
    rows = []
    for instrument in config.INSTRUMENTS:
        for label, low, high in BANDS[instrument]:
            ids = [
                pid
                for pid, score in truth[instrument].items()
                if low <= score <= high
            ]
            if not ids:
                continue
            row: dict = {
                "Scale": INSTRUMENT_LABEL[instrument],
                "Band": label,
                "N": len(ids),
            }
            reference = np.array([truth[instrument][p] for p in ids])
            for system, table in systems.items():
                predicted = clip_total(
                    np.array([table[instrument][p] for p in ids]), instrument
                )
                row[f"{short_name(system)} MAE"] = float(
                    np.mean(np.abs(predicted - reference))
                )
                row[f"{short_name(system)} bias"] = float(
                    np.mean(predicted - reference)
                )
            rows.append(row)
    return pd.DataFrame(rows)


def predictions_sheet(
    systems: dict[str, PredictionTable],
    runs: dict[str, dict[str, ParticipantResult]],
    truth: PredictionTable,
    split: Split,
) -> pd.DataFrame:
    """Totals of every system for every test participant.

    Args:
        systems: Predicted totals per system.
        runs: Traces per model.
        truth: Reference totals.
        split: The train/test split.

    Returns:
        One row per test participant.
    """
    rows = []
    for pid in split.test:
        row: dict = {
            "Participant": pid,
            "PHQ-9 gold": truth["phq9"][pid],
            "GAD-7 gold": truth["gad7"][pid],
        }
        for system in (BASELINE_NAME, E5_NAME):
            row[f"{system} PHQ-9"] = systems[system]["phq9"][pid]
            row[f"{system} GAD-7"] = systems[system]["gad7"][pid]
        for model, results in runs.items():
            result = results[pid]
            name = short_name(model)
            row[f"{name} PHQ-9 before review"] = result.totals_pre_review[
                "phq9"
            ]
            row[f"{name} PHQ-9"] = result.totals["phq9"]
            row[f"{name} GAD-7 before review"] = result.totals_pre_review[
                "gad7"
            ]
            row[f"{name} GAD-7"] = result.totals["gad7"]
            row[f"{name} human review"] = result.needs_human_review
        rows.append(row)
    return pd.DataFrame(rows)


def item_detail_sheet(
    runs: dict[str, dict[str, ParticipantResult]],
    participants: dict[str, Participant],
    split: Split,
) -> pd.DataFrame:
    """Gold and predicted value of every item of every test participant.

    Args:
        runs: Traces per model.
        participants: All loaded participants.
        split: The train/test split.

    Returns:
        One row per participant and item.
    """
    rows = []
    for pid in split.test:
        for instrument in config.INSTRUMENTS:
            gold = participants[pid].gold.items(instrument)
            for index, value in enumerate(gold):
                row: dict = {
                    "Participant": pid,
                    "Scale": INSTRUMENT_LABEL[instrument],
                    "Item": index + 1,
                    "Gold": value,
                }
                for model, results in runs.items():
                    entry = results[pid].items[instrument][index]
                    name = short_name(model)
                    row[f"{name} score"] = entry.final_score
                    row[f"{name} source"] = entry.source
                    row[f"{name} quotes"] = len(entry.verified_quotes)
                rows.append(row)
    return pd.DataFrame(rows)


def imputation_sheet(
    runs: dict[str, dict[str, ParticipantResult]], split: Split
) -> pd.DataFrame:
    """Share of test participants whose item was imputed, per item.

    Args:
        runs: Traces per model.
        split: The train/test split.

    Returns:
        One row per item.
    """
    rows = []
    for instrument in config.INSTRUMENTS:
        for index in range(config.N_ITEMS[instrument]):
            row: dict = {
                "Item": f"{INSTRUMENT_LABEL[instrument]} item {index + 1}"
            }
            for model, results in runs.items():
                imputed = sum(
                    results[p].items[instrument][index].source == "imputed"
                    for p in split.test
                )
                row[f"{short_name(model)} % imputed"] = (
                    100.0 * imputed / len(split.test)
                )
            rows.append(row)
    return pd.DataFrame(rows)


def human_review_sheet(
    runs: dict[str, dict[str, ParticipantResult]], split: Split
) -> pd.DataFrame:
    """Participants flagged for human review.

    Args:
        runs: Traces per model.
        split: The train/test split.

    Returns:
        One row per flagged participant and model.
    """
    rows = []
    for model, results in runs.items():
        for pid in split.test:
            result = results[pid]
            if not result.needs_human_review:
                continue
            safety = result.safety
            rows.append(
                {
                    "Model": short_name(model),
                    "Participant": pid,
                    "Reasons": "; ".join(result.human_review_reasons),
                    "Safety risk detected": (
                        safety.risk_detected if safety else None
                    ),
                    "Safety quotes": (
                        " | ".join(safety.evidence_quotes) if safety else ""
                    ),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "Model",
            "Participant",
            "Reasons",
            "Safety risk detected",
            "Safety quotes",
        ],
    )


def adjustments_sheet(
    runs: dict[str, dict[str, ParticipantResult]], split: Split
) -> pd.DataFrame:
    """Every adjustment proposed by the coherence reviewer.

    Args:
        runs: Traces per model.
        split: The train/test split.

    Returns:
        One row per proposed adjustment, marked applied or rejected.
    """
    rows = []
    for model, results in runs.items():
        for pid in split.test:
            result = results[pid]
            for status, records in (
                ("applied", result.review_applied),
                ("rejected", result.review_rejected),
            ):
                for record in records:
                    rows.append(
                        {
                            "Model": short_name(model),
                            "Participant": pid,
                            "Status": status,
                            "Scale": INSTRUMENT_LABEL[record["instrument"]],
                            "Item": record["item"],
                            "New score": record["new_score"],
                            "Rejected because": record.get(
                                "rejected_because", ""
                            ),
                            "Reason": record["reason"],
                            "Quote": record["evidence_quote"],
                        }
                    )
    return pd.DataFrame(
        rows,
        columns=[
            "Model",
            "Participant",
            "Status",
            "Scale",
            "Item",
            "New score",
            "Rejected because",
            "Reason",
            "Quote",
        ],
    )


def notes_sheet(models: list[str], warnings: list[str]) -> pd.DataFrame:
    """Describe the protocol and its limits next to the numbers.

    Args:
        models: Models evaluated.
        warnings: Differences with the reference values, if any.

    Returns:
        A two-column table of topic and note.
    """
    reference = (
        "Training mean and E5-large reproduce the text-channel study."
        if not warnings
        else "; ".join(warnings)
    )
    notes = [
        ("Generated", datetime.now().isoformat(timespec="seconds")),
        ("Models", ", ".join(models)),
        (
            "Split",
            "110 training and 48 test participants, same as the text-channel "
            "study (test ids read from the E5-large predictions).",
        ),
        (
            "Protocol",
            "Prompts were fixed before seeing test data and not iterated. "
            "Each model was evaluated once on the 48 test participants. "
            "Training participants only provide the item means.",
        ),
        (
            "Prompts",
            "Short version (one task per agent). The LIWC, valence and "
            "temporal-orientation framework of MentalriskES is condensed.",
        ),
        (
            "Item without verified quote",
            "Takes the training mean of that item (see Imputation sheet).",
        ),
        ("Reference check", reference),
        (
            "Caveats",
            "Three models on the same 48 participants are three evaluations; "
            "the best one is optimistic. No significance tests were run. "
            "In the text-channel study, repeating one fine-tuning moved the "
            "RMSE by up to 0.18.",
        ),
    ]
    return pd.DataFrame(notes, columns=["Topic", "Note"])


def retry_notes(run_dirs: dict[str, Path]) -> list[tuple[str, str]]:
    """Describe participants that were run a second time after a failure.

    A run folder holding ``traces_attempt1`` had some participants repeated
    because an agent failed; the first traces are kept there.

    Args:
        run_dirs: Run folder per model name.

    Returns:
        One ``(topic, note)`` pair per model with retried participants.
    """
    notes = []
    for model, folder in run_dirs.items():
        backup = folder / "traces_attempt1"
        if not backup.is_dir():
            continue
        retried = sorted(path.stem for path in backup.glob("*.json"))
        notes.append(
            (
                f"Retry: {short_name(model)}",
                f"{len(retried)} participants were run a second time because "
                "an agent failed (selected by the failure, not by the score). "
                "The tables use the second attempt; the first traces are in "
                "traces_attempt1.",
            )
        )
    return notes


def build_sheets(
    systems: dict[str, PredictionTable],
    runs: dict[str, dict[str, ParticipantResult]],
    participants: dict[str, Participant],
    split: Split,
) -> dict[str, pd.DataFrame]:
    """Assemble every sheet of the workbook.

    Args:
        systems: Predicted totals per system (references first).
        runs: Traces per model.
        participants: All loaded participants.
        split: The train/test split.

    Returns:
        Data frames keyed by sheet name, in display order.
    """
    truth = gold_totals(participants, split)
    metrics = comparison_table(systems, truth)
    priors = ItemPriors.from_gold([participants[p].gold for p in split.train])
    review = review_effect_table(runs, truth, split).rename(
        columns={
            "system": "System",
            "instrument": "Scale",
            "stage": "Stage",
            "rmse": "RMSE",
            "mae": "MAE",
            "r2": "R2",
        }
    )
    review["System"] = review["System"].map(short_name)
    review["Scale"] = review["Scale"].map(INSTRUMENT_LABEL)
    operations = operations_table(runs, split)
    operations["system"] = operations["system"].map(short_name)
    items_overall = item_level_table(runs, participants, split, priors)
    items_overall["system"] = items_overall["system"].map(short_name)
    return {
        "Summary": summary_sheet(metrics),
        "Item_MAE": item_mae_sheet(runs, participants, split, priors),
        "Item_MAE_Overall": items_overall.rename(
            columns={
                "system": "System",
                "instrument": "Scale",
                "item_mae": "Item MAE",
            }
        ),
        "Severity_Errors": severity_sheet(systems, truth),
        "Review_Effect": review[
            ["System", "Stage", "Scale", "RMSE", "MAE", "R2"]
        ],
        "Predictions": predictions_sheet(systems, runs, truth, split),
        "Item_Detail": item_detail_sheet(runs, participants, split),
        "Imputation": imputation_sheet(runs, split),
        "Human_Review": human_review_sheet(runs, split),
        "Review_Adjustments": adjustments_sheet(runs, split),
        "Operations": operations,
        "Notes": notes_sheet(list(runs), check_reference(metrics)),
    }


def _style_sheet(sheet) -> None:
    """Format the header, freeze the first row and fit column widths.

    Args:
        sheet: An openpyxl worksheet.
    """
    for cell in sheet[1]:
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(
            horizontal="center", vertical="center", wrap_text=True
        )
        cell.border = BORDER
    sheet.freeze_panes = "A2"
    sheet.row_dimensions[1].height = 30
    for index, column in enumerate(sheet.columns, start=1):
        longest = max(
            (len(str(c.value)) for c in column if c.value is not None),
            default=10,
        )
        sheet.column_dimensions[get_column_letter(index)].width = min(
            longest + 4, MAX_WIDTH
        )
        if isinstance(column[1].value if len(column) > 1 else None, float):
            for cell in column[1:]:
                cell.number_format = "0.000"


def write_workbook(sheets: dict[str, pd.DataFrame], path: Path) -> Path:
    """Write the sheets to an ``.xlsx`` file with the shared formatting.

    Args:
        sheets: Data frames keyed by sheet name.
        path: Destination file.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    workbook = load_workbook(path)
    for sheet in workbook.worksheets:
        _style_sheet(sheet)
    notes = workbook["Notes"]
    notes.column_dimensions["B"].width = 110
    for row in notes.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
    workbook.save(path)
    return path


def export_excel(
    run_dirs: dict[str, Path],
    participants: dict[str, Participant],
    split: Split,
    path: Path | None = None,
) -> Path:
    """Load the runs, compute every table and write the workbook.

    Args:
        run_dirs: Run folder per model name.
        participants: All loaded participants.
        split: The train/test split.
        path: Destination. Defaults to a file in the reports folder.

    Returns:
        The path of the workbook.
    """
    runs = {model: load_run(folder) for model, folder in run_dirs.items()}
    systems: dict[str, PredictionTable] = {
        BASELINE_NAME: training_mean_totals(participants, split),
        E5_NAME: e5_totals(split),
    }
    for model, results in runs.items():
        systems[model] = run_totals(results, split)
    sheets = build_sheets(systems, runs, participants, split)
    extra = retry_notes(run_dirs)
    if extra:
        notes = sheets["Notes"]
        sheets["Notes"] = pd.concat(
            [notes, pd.DataFrame(extra, columns=notes.columns)],
            ignore_index=True,
        )
    target = path or config.REPORTS_DIR / "analysis_phq9_gad7.xlsx"
    return write_workbook(sheets, target)
