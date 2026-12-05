"""Central configuration.

Constants fixed by the study design live at module level. Everything that
depends on the machine or on the Ollama deployment is read from environment
variables (optionally from a ``.env`` file at the repository root), so that no
credential or absolute path is hard-coded.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent


def _load_dotenv(path: Path) -> None:
    """Load ``KEY=VALUE`` lines from ``path`` without overriding the env.

    Args:
        path: Location of the optional ``.env`` file.
    """
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv(ROOT / ".env")

# --- Paths --------------------------------------------------------------
DATA_DIR = Path(
    os.environ.get("MAMH_DATA_DIR", WORKSPACE / "Multimodal-Modeling" / "data")
)
TEXT_EXPERIMENT_DIR = Path(
    os.environ.get(
        "MAMH_TEXT_EXPERIMENT_DIR",
        WORKSPACE / "Multimodal-Modeling" / "text_experiment",
    )
)
SPLIT_PATH = ROOT / "splits" / "split_v1.json"
RUNS_DIR = ROOT / "experiments" / "runs"
REPORTS_DIR = ROOT / "experiments" / "reports"

# Reference system: best encoder of the text-channel study (read-only).
E5_ARM = "E5_E5LARGE_FT"
E5_PREDICTIONS_DIR = (
    TEXT_EXPERIMENT_DIR
    / "results"
    / "fine-tuning-cv"
    / "no_augmentation"
    / "question"
    / "predictions"
)

# --- Study design -------------------------------------------------------
INSTRUMENTS = ("phq9", "gad7")
N_ITEMS = {"phq9": 9, "gad7": 7}
ITEM_MIN = 0
ITEM_MAX = 3
SCORE_RANGE = {"phq9": (0, 27), "gad7": (0, 21)}
TOTAL_COLUMNS = {"phq9": "PHQ9_Total", "gad7": "GAD7_Total"}
E5_TARGET_TAGS = {"phq9": "PHQ9", "gad7": "GAD7"}
EXPECTED_TRAIN_SIZE = 110
EXPECTED_TEST_SIZE = 48

QUESTIONS = ("Q01", "Q02", "Q03", "Q04")
QUESTION_TOPICS = {
    "Q01": "mood and emotions during the last two weeks",
    "Q02": "anxiety and worry, and how situations were handled",
    "Q03": "changes in sleep, appetite and energy",
    "Q04": "optional free comment about well-being",
}
QUESTION_TEXTS = {
    "Q01": (
        "¿Cómo te has sentido en general durante las últimas dos "
        "semanas? ¿Has notado cambios en tu estado de ánimo o en tus "
        "emociones?"
    ),
    "Q02": (
        "¿En qué momentos específicos te has sentido ansioso/a o "
        "preocupado/a recientemente? ¿Cómo has manejado esas "
        "situaciones?"
    ),
    "Q03": (
        "Reflexiona sobre cualquier cambio en tus patrones de sueño, "
        "apetito o niveles de energía. ¿Has notado algo diferente?"
    ),
    "Q04": (
        "Si hay algo más que quieras compartir sobre tu bienestar "
        "emocional o mental, este es tu espacio."
    ),
}

# Quotes shorter than this many words cannot be verified reliably.
MIN_QUOTE_TOKENS = 2

# Reference results of the text-channel study on the same 48 participants,
# used only to check that this repository reproduces them (rmse, mae, r2).
REFERENCE_METRICS = {
    ("Training mean", "phq9"): (5.495, 4.395, 0.000),
    ("Training mean", "gad7"): (5.047, 4.098, -0.006),
    ("E5-large fine-tuned", "phq9"): (4.419, 3.603, 0.353),
    ("E5-large fine-tuned", "gad7"): (4.082, 2.945, 0.342),
}

DEFAULT_MODELS = (
    "deepseek-v4.1-flash:cloud",
    "glm-5.3:cloud",
    "mistral-large-4:cloud",
    "kimi-k3.1-pro:cloud",
    "nemotron-3-ultra:cloud",
)


def configured_models() -> tuple[str, ...]:
    """Return the models to evaluate, honouring ``MAMH_MODELS``.

    Returns:
        Tuple of Ollama model names.
    """
    raw = os.environ.get("MAMH_MODELS", "")
    names = tuple(name.strip() for name in raw.split(",") if name.strip())
    return names or DEFAULT_MODELS


def model_tag(model: str) -> str:
    """Convert a model name into a string that is safe for a folder name.

    Args:
        model: Ollama model name, for example ``glm-5.3:cloud``.

    Returns:
        The name with ``:`` and ``/`` replaced by underscores.
    """
    return model.replace(":", "_").replace("/", "_")


def _parse_think(raw: str) -> bool | str | None:
    """Parse the ``MAMH_THINK`` setting.

    Args:
        raw: Raw environment value.

    Returns:
        ``None`` to omit the parameter, a bool, or a level string.
    """
    value = raw.strip().lower()
    if value in ("default", "none", ""):
        return None
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    return value


@dataclass(frozen=True)
class OllamaSettings:
    """Connection and generation settings for the Ollama API.

    Attributes:
        host: Base URL of the Ollama server.
        timeout_s: Per-request timeout in seconds.
        max_retries: Attempts per request before giving up.
        backoff_s: Seconds to wait before each retry.
        temperature: Sampling temperature.
        seed: Sampling seed, fixed for reproducibility.
        num_ctx: Context window requested from the server.
        num_predict: Maximum number of generated tokens.
        think: Reasoning mode sent to the server, or ``None`` to omit it.
        use_schema: Whether to constrain output with a JSON schema.
        api_key: Bearer token for the hosted API (never logged or stored).
    """

    host: str = "http://localhost:11434"
    timeout_s: float = 600.0
    max_retries: int = 5
    backoff_s: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0, 32.0)
    temperature: float = 0.0
    seed: int = 42
    num_ctx: int = 32768
    num_predict: int = 16384
    think: bool | str | None = False
    use_schema: bool = True
    api_key: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls) -> OllamaSettings:
        """Build the settings from ``MAMH_*`` environment variables.

        Returns:
            Settings with environment overrides applied.
        """
        env = os.environ
        return cls(
            host=env.get("MAMH_OLLAMA_HOST", cls.host).rstrip("/"),
            timeout_s=float(env.get("MAMH_TIMEOUT_S", cls.timeout_s)),
            max_retries=int(env.get("MAMH_MAX_RETRIES", cls.max_retries)),
            temperature=float(env.get("MAMH_TEMPERATURE", cls.temperature)),
            seed=int(env.get("MAMH_SEED", cls.seed)),
            num_ctx=int(env.get("MAMH_NUM_CTX", cls.num_ctx)),
            num_predict=int(env.get("MAMH_NUM_PREDICT", cls.num_predict)),
            think=_parse_think(env.get("MAMH_THINK", "false")),
            api_key=env.get("MAMH_OLLAMA_API_KEY") or None,
            use_schema=env.get("MAMH_USE_SCHEMA", "true").lower()
            in ("true", "1", "yes"),
        )

    @property
    def is_hosted(self) -> bool:
        """Whether the host is the hosted Ollama API (ollama.com)."""
        return "://ollama.com" in self.host

    def public_dict(self) -> dict:
        """Return the settings without the API key, safe to store.

        Returns:
            A dictionary of the settings with ``api_key`` removed.
        """
        data = asdict(self)
        data.pop("api_key", None)
        return data
