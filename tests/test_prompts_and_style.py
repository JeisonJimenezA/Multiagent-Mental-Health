import re
from pathlib import Path

import pytest

from mamh.prompts import PROMPT_DIR, load_prompt

AGENT_PROMPTS = [
    "evidence_extractor",
    "phq9_agent",
    "gad7_agent",
    "coherence_reviewer",
    "safety_agent",
]
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", AGENT_PROMPTS)
def test_prompts_expand_includes_and_keep_security_rules(name):
    text = load_prompt(name)
    assert "{{" not in text
    assert "untrusted data" in text
    assert "Reply only with the JSON object" in text


def test_scoring_prompts_do_not_mix_instruments():
    phq9, gad7 = load_prompt("phq9_agent"), load_prompt("gad7_agent")
    assert "phq9 / Item 9" in phq9 and "gad7 / Item 1" not in phq9
    assert "gad7 / Item 7" in gad7 and "phq9 / Item 1" not in gad7


def test_prompt_files_exist_for_every_agent():
    names = {path.stem for path in PROMPT_DIR.glob("*.md")}
    assert set(AGENT_PROMPTS) <= names


def test_no_emojis_in_code_prompts_or_docs():
    pattern = re.compile("[\u2190-\u2bff\U0001f000-\U0001faff]")
    files = [
        *ROOT.glob("src/**/*.py"),
        *ROOT.glob("src/**/*.md"),
        *ROOT.glob("tests/*.py"),
        *ROOT.glob("*.md"),
        *ROOT.glob("docs/*.md"),
    ]
    offenders = [
        str(path.relative_to(ROOT))
        for path in files
        if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert not offenders
