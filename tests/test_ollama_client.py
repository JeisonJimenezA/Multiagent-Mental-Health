import pytest
import requests

from mamh.config import OllamaSettings
from mamh.llm.ollama_client import OllamaClient, OllamaError

OK_BODY = {
    "message": {"content": '{"ok": true}', "thinking": "t"},
    "prompt_eval_count": 7,
    "eval_count": 3,
}


class FakeResponse:
    def __init__(self, status=200, body=None, text=""):
        self.status_code = status
        self._body = body if body is not None else OK_BODY
        self.text = text

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeSession:
    def __init__(self, responses, tags=()):
        self.responses = list(responses)
        self.payloads = []
        self.headers = {}
        self.tags = list(tags)

    def get(self, url, timeout=None):
        body = {"models": [{"name": name} for name in self.tags]}
        return FakeResponse(body=body)

    def post(self, url, json=None, timeout=None):
        self.payloads.append(json)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_client(responses, **overrides):
    settings = OllamaSettings(max_retries=3, **overrides)
    session = FakeSession(responses)
    sleeps = []
    client = OllamaClient(settings, session, sleep=sleeps.append)
    return client, session, sleeps


def test_successful_chat_returns_tokens_and_sends_expected_payload():
    client, session, _ = make_client([FakeResponse()], think=False)
    result = client.chat("m:cloud", "sys", "usr", {"type": "object"})
    assert result.content == '{"ok": true}'
    assert (result.prompt_tokens, result.completion_tokens) == (7, 3)
    payload = session.payloads[0]
    assert payload["model"] == "m:cloud"
    assert payload["stream"] is False
    assert payload["format"] == {"type": "object"}
    assert payload["think"] is False
    assert payload["options"]["temperature"] == 0.0
    assert payload["options"]["seed"] == 42


def test_transient_errors_are_retried_with_backoff():
    client, session, sleeps = make_client(
        [requests.ConnectionError("down"), FakeResponse(503), FakeResponse()]
    )
    result = client.chat("m", "s", "u")
    assert result.attempts == 3
    assert sleeps == [2.0, 4.0]


def test_error_after_all_retries():
    client, _, _ = make_client([FakeResponse(500)] * 3)
    with pytest.raises(OllamaError):
        client.chat("m", "s", "u")


def test_empty_reply_is_retried():
    empty = FakeResponse(body={"message": {"content": "  "}})
    client, _, _ = make_client([empty, FakeResponse()])
    assert client.chat("m", "s", "u").content == '{"ok": true}'


def test_rejected_optional_parameters_are_dropped_and_remembered():
    client, session, _ = make_client(
        [FakeResponse(400), FakeResponse(400), FakeResponse(), FakeResponse()],
        think=True,
    )
    client.chat("m", "s", "u", {"type": "object"})
    first = session.payloads
    assert "format" in first[0] and "think" in first[0]
    assert "format" not in first[1] and "think" in first[1]
    assert "format" not in first[2] and "think" not in first[2]
    client.chat("m", "s", "u", {"type": "object"})
    assert "format" not in session.payloads[3]
    assert "think" not in session.payloads[3]


def test_client_error_without_optional_parameters_is_raised():
    client, _, _ = make_client(
        [FakeResponse(404, text="model not found")],
        think=None,
        use_schema=False,
    )
    with pytest.raises(OllamaError, match="404"):
        client.chat("m", "s", "u")


def hosted_client(tags, api_key=None):
    settings = OllamaSettings(host="https://ollama.com", api_key=api_key)
    session = FakeSession([], tags=tags)
    return OllamaClient(settings, session, sleep=lambda s: None), session


def test_hosted_api_strips_cloud_suffix_and_sends_bearer_key():
    client, session = hosted_client(["glm-5.3"], api_key="secret")
    assert client.api_model("glm-5.3:cloud") == "glm-5.3"
    assert session.headers["Authorization"] == "Bearer secret"
    assert client.ensure_model("glm-5.3:cloud") is True


def test_hosted_api_rejects_unlisted_models():
    client, _ = hosted_client(["glm-5.3"])
    with pytest.raises(OllamaError, match="not available"):
        client.ensure_model("nope:cloud")


def test_api_key_is_never_part_of_the_stored_settings():
    settings = OllamaSettings(api_key="secret")
    assert "api_key" not in settings.public_dict()
    assert "secret" not in repr(settings)
