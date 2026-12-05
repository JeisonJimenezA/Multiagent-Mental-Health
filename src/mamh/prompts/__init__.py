"""Prompt files and their loader.

Prompts are plain Markdown files stored next to this module. A line of the
form ``{{include:name}}`` is replaced by the content of ``name.md`` so that
shared rules are written once.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

PROMPT_DIR = Path(__file__).parent
_INCLUDE = re.compile(r"\{\{include:([a-z0-9_]+)\}\}")


@cache
def load_prompt(name: str) -> str:
    """Load a prompt and expand its includes.

    Args:
        name: File name without the ``.md`` extension.

    Returns:
        The final prompt text.

    Raises:
        FileNotFoundError: If the prompt or an included file does not exist.
    """
    text = (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")
    return _INCLUDE.sub(
        lambda match: load_prompt(match.group(1)), text
    ).strip()
