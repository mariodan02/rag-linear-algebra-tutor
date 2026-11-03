"""Local credentials, read from a file git refuses to track.

An API key is not configuration. `experiments/*/config.yaml` is versioned and
pushed, so it carries the *name* of an environment variable and never a value
--- but "export it in your shell" is a bad answer to "where do I put the key",
because a shell export lives for one terminal and a profile edit lives outside
the project entirely.

So: `.env` at the repository root, one `NAME=value` per line, and this module
reads it. It is listed in `.gitignore`, and **that is checked rather than
assumed**: `load_env_file` asks `safety.is_versioned_path` and refuses to read a
credentials file that git would track. A leaked key cannot be un-leaked by
deleting the file afterwards, so the check runs before the read, not after.

Two rules that follow from what this holds:

* **An existing variable always wins.** A value already in the environment was
  put there deliberately --- by CI, by a one-off export, by a different
  experiment --- and a file quietly overriding it would make a run depend on
  which of two invisible sources answered.
* **Names are reported, values never.** `load_env_file` returns the names it
  set so a runner can log them; nothing here writes a value anywhere.
"""

from __future__ import annotations

import os
from pathlib import Path

from linalg_rag.safety import is_versioned_path, repository_root

__all__ = [
    "DEFAULT_ENV_FILE",
    "EnvFileError",
    "load_env_file",
    "parse_env_file",
]

#: Conventional location, relative to the repository root.
DEFAULT_ENV_FILE = ".env"


class EnvFileError(RuntimeError):
    """The credentials file exists but must not be read as it stands."""


def parse_env_file(text: str) -> dict[str, str]:
    """Parse ``NAME=value`` lines. Blank lines and ``#`` comments are skipped.

    Deliberately not a shell: no interpolation, no `export` semantics, no
    multi-line values. A key is an opaque string, and a parser that expanded
    ``$`` would mangle one and produce an authentication failure nobody could
    read off the file.

    For the same reason a ``#`` after a value is **part of the value**: only a
    line that *starts* with one is a comment. Stripping trailing ones would
    corrupt any key containing a hash, and the trade is one-sided --- a key with
    a hash is an ordinary thing, a comment on a value line is a habit.
    """
    values: dict[str, str] = {}
    # An editor that adds a byte-order mark leaves U+FEFF at the front, and
    # without this the first name becomes `\ufeffNVIDIA_API_KEY`: it matches
    # nothing, while the key sits in plain sight on line 1 and the error says the
    # variable is unset. Stripped here as well as at the read, so text passed in
    # directly gets the same treatment.
    text = text.lstrip("\ufeff")
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        # `export NAME=value` is what a shell user will write out of habit.
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, separator, value = line.partition("=")
        if not separator:
            raise EnvFileError(f"line {number} is not NAME=value: {raw!r}")
        name = name.strip()
        if not name:
            raise EnvFileError(f"line {number} has an empty name: {raw!r}")
        value = value.strip()
        # Quotes are stripped because a shell user will add them; a value that
        # genuinely starts and ends with a quote is not a thing an API key is.
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[name] = value
    return values


def load_env_file(path: Path | str | None = None, *, override: bool = False) -> tuple[str, ...]:
    """Read the credentials file into the environment; return the names set.

    A missing file is not an error: most runs need no credentials, and a
    scripted-stub run needs none at all.
    """
    if path is None:
        root = repository_root()
        if root is None:
            return ()
        path = root / DEFAULT_ENV_FILE
    path = Path(path)
    if not path.is_file():
        return ()

    # Before the read, never after: a key that reaches a tracked file cannot be
    # un-leaked by removing it, because the history keeps it.
    if is_versioned_path(path):
        raise EnvFileError(
            f"{path} holds credentials but git does not ignore it. Add it to .gitignore "
            "before putting a key there; a key committed once must be treated as "
            "compromised even after the file is deleted."
        )

    names = []
    # `utf-8-sig` drops a leading byte-order mark and is identical to `utf-8`
    # when there is none. `parse_env_file` strips one too, for text handed in
    # directly; here it is removed before the string is ever built.
    for name, value in parse_env_file(path.read_text(encoding="utf-8-sig")).items():
        if not override and name in os.environ:
            continue
        os.environ[name] = value
        names.append(name)
    return tuple(names)
