"""The language the model writes its steps in, live: the app's, not the course's.

The interface is in English and the course book in Italian, so a model given the
book's text and the thesis's prompts writes Italian. With
`extras.webapp.steps_language: en` the live solver appends one instruction,
`prompts/webapp/write_in_english.yaml`, to what the loop receives; the judge
reads the problem as it was. It is a declared difference of the app from the
arm the thesis measures (`webapp/config/solver.yaml`), and the recorded runs,
written in Italian, are shown as they were.
"""

from __future__ import annotations

from pathlib import Path

import yaml

__all__ = ["STEPS_LANGUAGE_PROMPT", "steps_instruction"]

STEPS_LANGUAGE_PROMPT = Path("prompts/webapp/write_in_english.yaml")


def steps_instruction(config: Path, prompt: Path) -> str:
    """The instruction to append, or "" when the config asks for none (the thesis's arm)."""
    try:
        data = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return ""
    language = ((data.get("extras") or {}).get("webapp") or {}).get("steps_language")
    if language is None:
        return ""
    if language != "en":
        raise ValueError(
            f"{config}: steps_language {language!r}; the app has an instruction for 'en' only"
        )
    text = yaml.safe_load(prompt.read_text(encoding="utf-8"))["instruction"]
    return str(text).strip()
