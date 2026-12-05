"""Execution of a model over a set of participants, with checkpoints.

Each participant is written to ``<run>/traces/<id>.json`` as soon as it is
done. Re-running with ``resume=True`` skips the participants already stored,
so an interrupted run continues where it stopped.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from mamh import config
from mamh.aggregator import ItemPriors
from mamh.data import Participant
from mamh.llm.ollama_client import OllamaClient
from mamh.orchestrator import Supervisor

logger = logging.getLogger(__name__)

RUN_FILE = "run.json"


def create_run_dir(model: str, mode: str) -> Path:
    """Create a new run folder.

    Args:
        model: Ollama model name.
        mode: ``"test"`` or ``"smoke"``.

    Returns:
        The folder path, containing an empty ``traces`` directory.
    """
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = config.RUNS_DIR / f"{mode}_{config.model_tag(model)}_{stamp}"
    (path / "traces").mkdir(parents=True, exist_ok=True)
    return path


def _write_metadata(path: Path, payload: dict) -> None:
    """Write the run metadata file.

    Args:
        path: Run folder.
        payload: JSON-serializable metadata.
    """
    (path / RUN_FILE).write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )


def run_model(
    model: str,
    participants: dict[str, Participant],
    ids: tuple[str, ...],
    priors: ItemPriors,
    client: OllamaClient,
    run_dir: Path,
    mode: str,
    workers: int = 2,
    resume: bool = False,
) -> Path:
    """Process the given participants with one model.

    Args:
        model: Ollama model name.
        participants: All loaded participants.
        ids: Participants to process.
        priors: Training item means.
        client: Ollama client.
        run_dir: Output folder from :func:`create_run_dir`.
        mode: ``"test"`` or ``"smoke"``; stored in the metadata.
        workers: Participants processed in parallel.
        resume: Skip participants that already have a trace.

    Returns:
        The run folder.
    """
    traces = run_dir / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": model,
        "mode": mode,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "finished_at": None,
        "settings": client.settings.public_dict(),
        "participants": list(ids),
        "unexpected_failures": [],
    }
    _write_metadata(run_dir, metadata)

    pending = [
        pid
        for pid in ids
        if not (resume and (traces / f"{pid}.json").is_file())
    ]
    supervisor = Supervisor(client, model, priors)
    logger.info(
        "%s: %d participants to process (%d already done)",
        model,
        len(pending),
        len(ids) - len(pending),
    )

    def work(pid: str) -> str:
        result = supervisor.process(participants[pid].interview)
        result.save(traces)
        return pid

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(work, pid): pid for pid in pending}
        for done, future in enumerate(as_completed(futures), start=1):
            pid = futures[future]
            try:
                future.result()
                logger.info(
                    "%s: %d/%d done (%s)", model, done, len(pending), pid
                )
            except Exception as exc:  # noqa: BLE001 - keep the run going
                logger.exception("Unexpected failure for %s", pid)
                metadata["unexpected_failures"].append(f"{pid}: {exc}")

    metadata["finished_at"] = datetime.now().isoformat(timespec="seconds")
    _write_metadata(run_dir, metadata)
    return run_dir


def find_latest_runs(
    models: tuple[str, ...], mode: str = "test"
) -> dict[str, Path]:
    """Find the most recent finished run of each model.

    Args:
        models: Model names to look for.
        mode: Run mode to match.

    Returns:
        Run folder per model, only for models that have a finished run.
    """
    found: dict[str, tuple[str, Path]] = {}
    for meta_path in config.RUNS_DIR.glob(f"*/{RUN_FILE}"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("mode") != mode or not meta.get("finished_at"):
            continue
        model = meta["model"]
        if model not in models:
            continue
        if model not in found or meta["finished_at"] > found[model][0]:
            found[model] = (meta["finished_at"], meta_path.parent)
    return {model: found[model][1] for model in models if model in found}
