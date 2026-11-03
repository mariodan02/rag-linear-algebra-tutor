"""Reading a source file into the character stream every extractor works on.

One function, shared by every extractor, because the two rules it enforces have
to hold identically everywhere or offsets stop being comparable between
extraction runs:

* **the encoding is never guessed.** A wrong decode produces mojibake and shifts
  every character offset, which silently corrupts every ``ExtractedUnit`` span
  and every ``Chunk`` boundary computed from them --- a failure that shows up as
  wrong numbers, not as an error;
* **line endings are normalised to ``\\n``.** The GAL sources are CRLF; leaving
  them would make offsets differ from an LF copy of the same document for no
  reason a reader could see.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["read_source_text"]


def read_source_text(path: Path, encoding: str) -> str:
    """Decode ``path`` with ``encoding`` and normalise line endings.

    Raises ``UnicodeDecodeError`` with an actionable message rather than falling
    back to another codec.
    """
    try:
        raw = path.read_text(encoding=encoding)
    except UnicodeDecodeError as exc:
        raise UnicodeDecodeError(
            exc.encoding,
            exc.object,
            exc.start,
            exc.end,
            f"{exc.reason} while reading {path} as {encoding!r}. Legacy LaTeX "
            "sources are commonly ISO-8859-1/cp1252; pass the correct encoding "
            "explicitly. This is not guessed on purpose: a wrong decode shifts "
            "every character offset and silently corrupts every chunk boundary "
            "downstream.",
        ) from None
    return raw.replace("\r\n", "\n").replace("\r", "\n")
