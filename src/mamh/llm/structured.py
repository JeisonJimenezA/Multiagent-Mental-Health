"""Helpers for structured output: schema export and JSON recovery."""

from __future__ import annotations

import json
from typing import Any, TypeVar

from pydantic import BaseModel

ModelT = TypeVar("ModelT", bound=BaseModel)

_NOISE_KEYS = ("title", "default")


def _resolve(node: Any, definitions: dict[str, Any]) -> Any:
    """Inline ``$ref`` pointers and drop keys that only add noise.

    Args:
        node: A JSON-schema fragment.
        definitions: The ``$defs`` table of the root schema.

    Returns:
        The fragment without references.
    """
    if isinstance(node, dict):
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            return _resolve(definitions[name], definitions)
        return {
            key: _resolve(value, definitions)
            for key, value in node.items()
            if key not in _NOISE_KEYS and key != "$defs"
        }
    if isinstance(node, list):
        return [_resolve(value, definitions) for value in node]
    return node


def json_schema_for(model: type[BaseModel]) -> dict[str, Any]:
    """Export a self-contained JSON schema for the Ollama ``format`` field.

    Args:
        model: Pydantic model describing the expected reply.

    Returns:
        A schema with every reference inlined.
    """
    schema = model.model_json_schema()
    return _resolve(schema, schema.get("$defs", {}))


def _try_load(text: str) -> Any | None:
    """Decode JSON, returning ``None`` instead of raising.

    Args:
        text: Candidate JSON text.

    Returns:
        The decoded value, or ``None`` if the text is not valid JSON.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def extract_json(text: str) -> Any | None:
    """Recover a JSON object or array from a reply with extra text.

    Handles code fences and text before or after the JSON value.

    Args:
        text: Raw message content.

    Returns:
        The decoded value, or ``None`` when no JSON value is found.
    """
    if not text:
        return None
    candidate = text.strip()
    if "```" in candidate:
        for part in candidate.split("```"):
            part = part.strip()
            if part.lower().startswith("json"):
                part = part[4:].strip()
            if part.startswith(("{", "[")):
                candidate = part
                break
    value = _try_load(candidate)
    if value is not None:
        return value
    for opening, closing in (("{", "}"), ("[", "]")):
        start, end = candidate.find(opening), candidate.rfind(closing)
        if start != -1 and end > start:
            value = _try_load(candidate[start : end + 1])
            if value is not None:
                return value
    return None


def coerce_payload(model: type[BaseModel], payload: Any) -> Any:
    """Wrap a bare list into the model's single list field.

    Some models answer with the array alone instead of the object that the
    schema asks for. When the target model has exactly one field, a list is
    wrapped into it; any other payload is returned unchanged.

    Args:
        model: Expected output model.
        payload: Decoded reply.

    Returns:
        The payload, wrapped if needed.
    """
    if isinstance(payload, list) and len(model.model_fields) == 1:
        (field_name,) = model.model_fields
        return {field_name: payload}
    return payload
