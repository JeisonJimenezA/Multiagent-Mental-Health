"""Command-line interface.

Commands:
    build-split   Store the 110/48 split derived from the E5 predictions.
    baseline      Reproduce the training-mean and E5 metrics (no LLM calls).
    models        Check that the Ollama models are available.
    smoke         Plumbing check on a few training participants.
    run           Evaluate the models once on the 48 test participants.
    compare       Build the comparison report from finished runs.
    export-excel  Write the results of the finished runs to an .xlsx file.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from mamh import config
from mamh.aggregator import ItemPriors
from mamh.data import load_participants
from mamh.evaluation.excel import export_excel
from mamh.evaluation.report import (
    BASELINE_NAME,
    E5_NAME,
    build_report,
    check_reference,
    comparison_table,
    markdown_table,
    write_report,
)
from mamh.evaluation.systems import (
    e5_totals,
    gold_totals,
    training_mean_totals,
)
from mamh.llm.ollama_client import OllamaClient, OllamaError
from mamh.results import load_traces
from mamh.runner import create_run_dir, find_latest_runs, run_model
from mamh.splits import build_split, load_split, save_split

logger = logging.getLogger("mamh")


def _models(args: argparse.Namespace) -> tuple[str, ...]:
    """Resolve the models from the arguments or the configuration.

    Args:
        args: Parsed arguments.

    Returns:
        The model names to use.
    """
    return tuple(args.models) if args.models else config.configured_models()


def cmd_build_split(args: argparse.Namespace) -> int:
    """Create ``splits/split_v1.json``.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    participants = load_participants()
    split = build_split(participants)
    path = save_split(split)
    print(
        f"Split written to {path}: {len(split.train)} train, "
        f"{len(split.test)} test."
    )
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    """Print the reference systems and check them against the README.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code (1 if a reference value is not reproduced).
    """
    participants = load_participants()
    split = load_split()
    table = comparison_table(
        {
            BASELINE_NAME: training_mean_totals(participants, split),
            E5_NAME: e5_totals(split),
        },
        gold_totals(participants, split),
    )
    print(markdown_table(table))
    warnings = check_reference(table)
    for line in warnings:
        print(f"MISMATCH: {line}")
    if not warnings:
        print("Reference values reproduced.")
    return 1 if warnings else 0


def cmd_models(args: argparse.Namespace) -> int:
    """Make sure every model is registered in the local Ollama.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    client = OllamaClient()
    for model in _models(args):
        present = client.ensure_model(model)
        print(f"{model}: {'available' if present else 'pulled'}")
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    """Check the plumbing on training participants, without reading scores.

    The output reports validity, grounding and cost only. Scores are never
    shown, and the prompts are not edited based on this run.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    participants = load_participants()
    split = load_split()
    priors = ItemPriors.from_gold([participants[p].gold for p in split.train])
    ids = split.train[: args.n]
    client = OllamaClient()
    status = 0
    for model in _models(args):
        client.ensure_model(model)
        run_dir = run_model(
            model,
            participants,
            ids,
            priors,
            client,
            create_run_dir(model, "smoke"),
            mode="smoke",
            workers=1,
        )
        print(f"\n{model}")
        for pid, result in load_traces(run_dir / "traces").items():
            rows = [r for items in result.items.values() for r in items]
            verified = sum(len(r.verified_quotes) for r in rows)
            rejected = sum(len(r.rejected_quotes) for r in rows)
            failed = sorted(result.errors) or "none"
            print(
                f"  {pid[:7]} failed_agents={failed} "
                f"quotes_verified={verified} "
                f"quotes_rejected={rejected} wall_s={result.wall_s:.0f}"
            )
            status |= int(bool(result.errors))
    return status


def cmd_run(args: argparse.Namespace) -> int:
    """Evaluate each model once on the test participants.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    participants = load_participants()
    split = load_split()
    priors = ItemPriors.from_gold([participants[p].gold for p in split.train])
    client = OllamaClient()
    for model in _models(args):
        client.ensure_model(model)
        run_dir = (
            Path(args.resume) if args.resume else create_run_dir(model, "test")
        )
        run_model(
            model,
            participants,
            split.test,
            priors,
            client,
            run_dir,
            mode="test",
            workers=args.workers,
            resume=bool(args.resume),
        )
        print(f"{model}: run stored in {run_dir}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Build the comparison report.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    participants = load_participants()
    split = load_split()
    models = _models(args)
    run_dirs = find_latest_runs(models)
    if not run_dirs:
        print("No finished test runs found.", file=sys.stderr)
        return 1
    report = build_report(run_dirs, participants, split)
    path = write_report(report, list(run_dirs))
    print(path.read_text(encoding="utf-8"))
    print(f"Report written to {path}")
    return 0


def cmd_export_excel(args: argparse.Namespace) -> int:
    """Write the results of the finished runs to an Excel workbook.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    participants = load_participants()
    split = load_split()
    run_dirs = find_latest_runs(_models(args))
    if not run_dirs:
        print("No finished test runs found.", file=sys.stderr)
        return 1
    path = export_excel(
        run_dirs,
        participants,
        split,
        Path(args.output) if args.output else None,
    )
    print(f"Workbook written to {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="mamh",
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, func, help_text: str, models: bool = True):
        command = sub.add_parser(name, help=help_text)
        command.set_defaults(func=func)
        if models:
            command.add_argument("--models", nargs="+", help="Ollama models.")
        return command

    add(
        "build-split",
        cmd_build_split,
        "Create the 110/48 split.",
        models=False,
    )
    add(
        "baseline",
        cmd_baseline,
        "Reproduce the reference systems.",
        models=False,
    )
    add("models", cmd_models, "Check or pull the Ollama models.")
    smoke = add("smoke", cmd_smoke, "Plumbing check on training participants.")
    smoke.add_argument("-n", type=int, default=3, help="Participants to run.")
    run = add("run", cmd_run, "Single evaluation on the test participants.")
    run.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Participants processed in parallel.",
    )
    run.add_argument("--resume", help="Run folder to continue (one model).")
    add("compare", cmd_compare, "Build the comparison report.")
    excel = add("export-excel", cmd_export_excel, "Write results to Excel.")
    excel.add_argument("--output", help="Destination .xlsx file.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: Arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    try:
        return args.func(args)
    except (OllamaError, FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
