"""Structural prevention of corpus leakage into version control.

The sources are versioned in ``data/raw/``; what is *derived* from them is not
(D47), because a derived artefact committed beside its input can stop matching
it without anything failing. An accidental ``git add`` of extracted text is the
failure mode this module exists to make impossible rather than merely
discouraged.

The rule enforced here: **a write that carries corpus-derived content must not
resolve inside a versioned directory.** "Versioned" is decided by asking git
itself (``git check-ignore``) rather than by a hard-coded directory list, so the
guard tracks ``.gitignore`` instead of drifting from it. A static fallback is
used only when git is unavailable, and that fallback is deliberately
conservative: unknown means versioned, which means refused.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

__all__ = [
    "CorpusLeakError",
    "assert_not_versioned",
    "assert_safe_write",
    "carries_corpus_content",
    "is_versioned_path",
    "repository_root",
    "write_text_guarded",
]

# Directories that are versioned even though a fallback check cannot consult
# .gitignore. Used only when git is not available.
_FALLBACK_VERSIONED_DIRS = (
    "src",
    "tests",
    "scripts",
    "thesis",
    "experiments",
    "eval_sets",
    "notebooks",
)

# Paths that are inside the repository but explicitly not versioned. Kept in
# sync with .gitignore; consulted only by the fallback.
_FALLBACK_IGNORED_PREFIXES = (
    "data",
    "results",
    "eval_sets/gal/problems",
    "eval_sets/gal/solutions",
)


class CorpusLeakError(RuntimeError):
    """Raised when corpus-derived content would be written to a versioned path."""


@lru_cache(maxsize=1)
def repository_root(start: Path | None = None) -> Path | None:
    """Locate the repository root, or ``None`` if there is no repository above us.

    Overridable with ``LINALG_RAG_REPO_ROOT`` so that a run whose working
    directory sits outside the checkout still guards the right tree.
    """
    override = os.environ.get("LINALG_RAG_REPO_ROOT")
    if override:
        return Path(override).resolve()

    current = (start or Path(__file__)).resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _git_says_ignored(path: Path, root: Path) -> bool | None:
    """Ask git whether ``path`` is ignored. ``None`` if git could not answer.

    ``--no-index`` makes the answer depend on the ignore rules alone rather than
    on whether the file happens to be tracked right now: a file that is already
    (wrongly) tracked must still be reported as versioned.
    """
    try:
        completed = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", "--", str(path)],
            cwd=root,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode == 0:
        return True
    if completed.returncode == 1:
        return False
    return None  # 128 or other: git could not decide


def _fallback_is_versioned(relative: Path) -> bool:
    posix = relative.as_posix()
    for prefix in _FALLBACK_IGNORED_PREFIXES:
        if posix == prefix or posix.startswith(prefix + "/"):
            # data/MANIFEST.md is the one versioned file under data/, and it
            # holds checksums, never text.
            return posix == "data/MANIFEST.md"
    head = relative.parts[0] if relative.parts else ""
    if head in _FALLBACK_VERSIONED_DIRS:
        return True
    # A file directly at the repository root (README, pyproject, ...) is
    # versioned. Anything unrecognised is treated as versioned on purpose.
    return True


def is_versioned_path(path: str | Path) -> bool:
    """Whether ``path`` would be picked up by version control.

    A path outside the repository is not versioned by definition. Inside it, the
    answer comes from git's own ignore rules; if git cannot answer, the
    conservative fallback applies.
    """
    resolved = Path(path).resolve()
    root = repository_root()
    if root is None:
        return False
    try:
        relative = resolved.relative_to(root)
    except ValueError:
        return False  # outside the checkout entirely

    ignored = _git_says_ignored(resolved, root)
    if ignored is not None:
        return not ignored
    return _fallback_is_versioned(relative)


def carries_corpus_content(payload: Any) -> bool:
    """Whether ``payload`` contains anything marked as corpus-derived.

    Recognises the ``CorpusDerived`` marker (via ``__corpus_derived__``) on
    objects and, one level deep, inside sequences and mappings. Duck-typed on
    purpose so this module stays importable from ``types`` without a cycle.

    DESIGN: shallow inspection rather than a full recursive walk. Deep traversal
    of arbitrary object graphs is slow and easy to fool; the guard's real
    contract is the explicit ``corpus_derived`` flag on ``write_text_guarded``,
    and this function is a convenience for the common container cases. Rejected
    alternative: a recursive walk that would give a false sense of completeness.
    """
    if getattr(payload, "__corpus_derived__", False):
        return True
    if isinstance(payload, str | bytes):
        return False
    if isinstance(payload, dict):
        return any(carries_corpus_content(v) for v in payload.values())
    if isinstance(payload, Iterable):
        return any(getattr(item, "__corpus_derived__", False) for item in payload)
    return False


def assert_not_versioned(path: str | Path, *, reason: str = "corpus-derived content") -> Path:
    """Raise ``CorpusLeakError`` if ``path`` resolves inside version control."""
    resolved = Path(path).resolve()
    if is_versioned_path(resolved):
        root = repository_root()
        shown = resolved.relative_to(root) if root and resolved.is_relative_to(root) else resolved
        raise CorpusLeakError(
            f"refusing to write {reason} to a versioned path: {shown}. "
            "Text derived from the corpus stays outside version control (D47): it is "
            "regenerated from data/raw/, and a committed copy can stop matching it. "
            "Write to a gitignored directory (e.g. data/extracted/ or results/) or "
            "outside the repository."
        )
    return resolved


def assert_safe_write(path: str | Path, payload: Any) -> Path:
    """Guard a write whose payload is inspected for corpus-derived content."""
    if carries_corpus_content(payload):
        return assert_not_versioned(path, reason="corpus-derived content")
    return Path(path).resolve()


def write_text_guarded(
    path: str | Path,
    text: str,
    *,
    corpus_derived: bool,
    encoding: str = "utf-8",
) -> Path:
    """Write ``text`` to ``path``, refusing versioned targets when corpus-derived.

    ``corpus_derived`` is keyword-only and has no default: the caller must state
    what it is writing. A default would make the safe case the silent one and
    the unsafe case the easy one.
    """
    target = Path(path)
    if corpus_derived:
        assert_not_versioned(target, reason="corpus-derived content")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding=encoding)
    return target
