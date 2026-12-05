"""Client for the Ollama ``/api/chat`` endpoint.

The client retries transient failures with exponential backoff, and degrades
gracefully when a model rejects an optional parameter (``format`` or
``think``): the parameter is dropped for that model and the call is repeated.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import requests

from mamh.config import OllamaSettings

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
OPTIONAL_PARAMETERS = ("format", "think")


class OllamaError(RuntimeError):
    """Raised when a request fails after every retry."""


@dataclass(frozen=True)
class ChatResult:
    """Reply of one chat request.

    Attributes:
        content: Assistant message content.
        thinking: Reasoning text returned by thinking models, if any.
        prompt_tokens: Tokens in the prompt.
        completion_tokens: Tokens generated.
        duration_s: Wall-clock time of the successful attempt.
        attempts: Number of HTTP attempts used.
    """

    content: str
    thinking: str
    prompt_tokens: int
    completion_tokens: int
    duration_s: float
    attempts: int


class OllamaClient:
    """Chat client bound to one Ollama server.

    Args:
        settings: Connection and generation settings. Defaults to the values
            read from the environment.
        session: HTTP session, injectable for tests.
        sleep: Sleep function, injectable for tests.
    """

    def __init__(
        self,
        settings: OllamaSettings | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings or OllamaSettings.from_env()
        self._session = session or requests.Session()
        if self.settings.api_key:
            self._session.headers["Authorization"] = (
                f"Bearer {self.settings.api_key}"
            )
        self._sleep = sleep
        self._dropped: dict[str, set[str]] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Server information
    # ------------------------------------------------------------------
    def api_model(self, model: str) -> str:
        """Translate a model name for the configured server.

        The local daemon exposes hosted models as ``name:cloud``; the hosted
        API itself uses the bare name.

        Args:
            model: Model name as written in the configuration.

        Returns:
            The name to send in the request.
        """
        if self.settings.is_hosted and model.endswith(":cloud"):
            return model[: -len(":cloud")]
        return model

    def list_models(self) -> list[str]:
        """List the models known to the server.

        Returns:
            Model names as reported by ``/api/tags``.

        Raises:
            OllamaError: If the server cannot be reached.
        """
        try:
            response = self._session.get(
                f"{self.settings.host}/api/tags", timeout=30
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise OllamaError(f"Cannot reach Ollama: {exc}") from exc
        return [entry["name"] for entry in response.json().get("models", [])]

    def ensure_model(self, model: str) -> bool:
        """Make sure a model is registered locally, pulling it if needed.

        For ``:cloud`` models the pull only registers a small reference.

        Args:
            model: Model name.

        Returns:
            ``True`` if the model was already present, ``False`` if it had to
            be pulled.

        Raises:
            OllamaError: If the pull fails, or if the model is missing on
                the hosted API (where models cannot be pulled).
        """
        if self.settings.is_hosted:
            if self.api_model(model) not in self.list_models():
                raise OllamaError(
                    f"{model} is not available on {self.settings.host}"
                )
            return True
        if model in self.list_models():
            return True
        logger.info("Pulling %s", model)
        try:
            response = self._session.post(
                f"{self.settings.host}/api/pull",
                json={"model": model, "stream": False},
                timeout=self.settings.timeout_s,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise OllamaError(f"Cannot pull {model}: {exc}") from exc
        return False

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------
    def _payload(
        self,
        model: str,
        system: str,
        user: str,
        schema: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Build the request body, omitting parameters the model rejected.

        Args:
            model: Model name.
            system: System prompt.
            user: User prompt.
            schema: JSON schema for constrained output, or ``None``.

        Returns:
            The JSON body of the chat request.
        """
        cfg = self.settings
        payload: dict[str, Any] = {
            "model": self.api_model(model),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {
                "temperature": cfg.temperature,
                "seed": cfg.seed,
                "num_ctx": cfg.num_ctx,
                "num_predict": cfg.num_predict,
            },
        }
        dropped = self._dropped.get(model, set())
        if schema is not None and cfg.use_schema and "format" not in dropped:
            payload["format"] = schema
        if cfg.think is not None and "think" not in dropped:
            payload["think"] = cfg.think
        return payload

    def _drop_optional(self, model: str, payload: dict[str, Any]) -> bool:
        """Remember that a model rejected an optional parameter.

        Args:
            model: Model name.
            payload: The body that was rejected.

        Returns:
            ``True`` if a parameter was dropped and the call can be repeated.
        """
        for name in OPTIONAL_PARAMETERS:
            if name in payload:
                with self._lock:
                    self._dropped.setdefault(model, set()).add(name)
                logger.warning(
                    "%s rejected '%s'; retrying without it", model, name
                )
                return True
        return False

    def chat(
        self,
        model: str,
        system: str,
        user: str,
        schema: dict[str, Any] | None = None,
    ) -> ChatResult:
        """Send one chat request.

        Args:
            model: Model name, for example ``glm-5.3:cloud``.
            system: System prompt.
            user: User prompt.
            schema: JSON schema that constrains the reply, or ``None``.

        Returns:
            The assistant reply with token counts and latency.

        Raises:
            OllamaError: If every attempt fails or the reply stays empty.
        """
        cfg = self.settings
        last_error = "unknown error"
        attempt = 0
        while attempt < cfg.max_retries:
            attempt += 1
            payload = self._payload(model, system, user, schema)
            started = time.monotonic()
            try:
                response = self._session.post(
                    f"{cfg.host}/api/chat",
                    json=payload,
                    timeout=cfg.timeout_s,
                )
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                self._wait(attempt, model, last_error)
                continue

            if response.status_code == 400 and self._drop_optional(
                model, payload
            ):
                attempt -= 1
                continue
            if response.status_code in RETRYABLE_STATUS:
                last_error = f"HTTP {response.status_code}"
                self._wait(attempt, model, last_error)
                continue
            if response.status_code >= 400:
                raise OllamaError(
                    f"HTTP {response.status_code} from {model}: "
                    f"{response.text[:300]}"
                )

            body = response.json()
            message = body.get("message", {})
            content = (message.get("content") or "").strip()
            if not content:
                last_error = "empty reply"
                self._wait(attempt, model, last_error)
                continue
            return ChatResult(
                content=content,
                thinking=message.get("thinking") or "",
                prompt_tokens=int(body.get("prompt_eval_count", 0)),
                completion_tokens=int(body.get("eval_count", 0)),
                duration_s=time.monotonic() - started,
                attempts=attempt,
            )
        raise OllamaError(
            f"{model} failed after {cfg.max_retries} attempts: {last_error}"
        )

    def _wait(self, attempt: int, model: str, reason: str) -> None:
        """Log a failed attempt and sleep before the next one.

        Args:
            attempt: Attempt number that just failed (1-based).
            model: Model name.
            reason: Short description of the failure.
        """
        delays = self.settings.backoff_s
        delay = delays[min(attempt - 1, len(delays) - 1)]
        logger.warning(
            "%s attempt %d/%d failed (%s); waiting %.0fs",
            model,
            attempt,
            self.settings.max_retries,
            reason,
            delay,
        )
        if attempt < self.settings.max_retries:
            self._sleep(delay)
