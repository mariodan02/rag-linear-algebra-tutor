"""Run manifests, and the enforcement that results without one are unusable.

Repository convention: *"Results not accompanied by a run manifest do not enter
the thesis."* A convention that lives only in a README is one tired evening away
from being violated, so it is implemented here instead:

* results are written through :class:`ResultsWriter`, which writes the manifest
  **before** it will hand out a single output path;
* results are read through :class:`ResultsReader`, which refuses to open a run
  directory that has no manifest;
* a run against a dirty working tree is refused unless the config explicitly
  opts in, because its code state cannot be reconstructed from a commit.

The manifest embeds the full resolved config, not just its hash: a hash proves
two runs differ, but only the snapshot says how.
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from pydantic import BaseModel, Field

from linalg_rag.config import ExperimentConfig
from linalg_rag.safety import assert_safe_write, repository_root
from linalg_rag.seeding import SeedState
from linalg_rag.types import ComponentProvenance, FrozenModel

__all__ = [
    "MANIFEST_FILENAME",
    "DirtyWorktreeError",
    "EnvironmentInfo",
    "GitState",
    "MissingManifestError",
    "ResultsReader",
    "ResultsWriter",
    "RunManifest",
    "build_run_manifest",
    "capture_git_state",
    "discover_runs",
    "load_run_manifest",
]

MANIFEST_FILENAME = "run_manifest.json"
MANIFEST_SCHEMA_VERSION = 1

# Packages whose versions can change a result. Recorded when installed.
_TRACKED_PACKAGES = ("pydantic", "sympy", "numpy", "torch", "transformers", "pyyaml")


class MissingManifestError(RuntimeError):
    """Raised when a results directory has no run manifest.

    Deliberately an error and not a warning: an unmanifested result set has no
    traceable provenance, and the only safe thing to do with it is to refuse it.
    """


class DirtyWorktreeError(RuntimeError):
    """Raised when a run would be recorded against an uncommitted code state."""


class GitState(FrozenModel):
    commit: str | None = None
    branch: str | None = None
    dirty: bool | None = None  # None = could not be determined
    dirty_paths: tuple[str, ...] = ()
    remote_url: str | None = None


class EnvironmentInfo(FrozenModel):
    python_version: str
    platform: str
    hostname: str | None = None
    packages: Mapping[str, str] = Field(default_factory=dict)


def _git(root: Path, *args: str, strip: bool = True) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    # `strip=False` for `git status`: a porcelain record for an unstaged change
    # begins with a SPACE (" M path"), and stripping the whole output ate the
    # FIRST record's space only --- so `record[3:]` cut a character off that one
    # path and left every other path intact. `dirty_paths[0]` then named a file
    # that does not exist, in the refusal a person reads and in the manifest of
    # every run recorded as non-reproducible. A wrong value that stays plausible.
    return completed.stdout.strip() if strip else completed.stdout


def capture_git_state(root: Path | None = None) -> GitState:
    """Record the code state a run is executing against."""
    repo = root or repository_root()
    if repo is None:
        return GitState()

    commit = _git(repo, "rev-parse", "HEAD")
    branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    # `--porcelain=v1 -z` rather than the default: `_git` strips its output, and
    # a porcelain line for an unstaged change begins with a SPACE (" M path").
    # Stripping ate the first line's space, so `line[3:]` then cut a character
    # off the path and `dirty_paths[0]` named a file that does not exist ---
    # in the refusal message a person reads, and in the manifest of every run
    # recorded as non-reproducible. NUL-separated records have no leading
    # whitespace to lose and no quoting to undo.
    status = _git(repo, "status", "--porcelain=v1", "-z", strip=False)
    remote = _git(repo, "config", "--get", "remote.origin.url")

    dirty: bool | None = None
    dirty_paths: tuple[str, ...] = ()
    if status is not None:
        records = [record for record in status.split("\0") if record.strip()]
        dirty = bool(records)
        dirty_paths = tuple(record[3:] for record in records)

    return GitState(
        commit=commit,
        branch=branch,
        dirty=dirty,
        dirty_paths=dirty_paths,
        remote_url=remote,
    )


def capture_environment() -> EnvironmentInfo:
    packages: dict[str, str] = {}
    for name in _TRACKED_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return EnvironmentInfo(
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        hostname=platform.node() or None,
        packages=packages,
    )


class RunManifest(FrozenModel):
    """Everything needed to attribute and re-derive a set of results."""

    schema_version: int = MANIFEST_SCHEMA_VERSION
    run_id: str
    created_at: str  # ISO-8601, UTC
    experiment_id: str
    research_question: str

    config_hash: str
    config_path: str | None = None
    # Full resolved config. A hash tells you two runs differ; the snapshot tells
    # you how.
    config_snapshot: Mapping[str, Any] = Field(default_factory=dict)
    component_config_hashes: Mapping[str, str] = Field(default_factory=dict)

    git: GitState
    seeds: SeedState
    environment: EnvironmentInfo

    # Populated as components are constructed. Model identifiers live here and
    # nowhere in pipeline logic (RQ5).
    components: tuple[ComponentProvenance, ...] = ()
    notes: str | None = None


def build_run_manifest(
    config: ExperimentConfig,
    seeds: SeedState,
    *,
    components: Sequence[ComponentProvenance] = (),
    notes: str | None = None,
    run_id: str | None = None,
    git_state: GitState | None = None,
) -> RunManifest:
    """Assemble a manifest, refusing a dirty worktree unless opted into."""
    git = git_state if git_state is not None else capture_git_state()

    if git.dirty and not config.allow_dirty_worktree:
        listed = "\n  ".join(git.dirty_paths[:20])
        raise DirtyWorktreeError(
            "refusing to run against a dirty working tree: results could not be "
            "re-derived from a commit.\n  "
            f"{listed}\n"
            "Commit the changes, or set allow_dirty_worktree: true in the config to "
            "record the run as non-reproducible."
        )

    return RunManifest(
        run_id=run_id or uuid.uuid4().hex[:12],
        created_at=datetime.now(UTC).isoformat(),
        experiment_id=config.experiment_id,
        research_question=config.research_question,
        config_hash=config.config_hash(),
        config_path=str(config.source_path) if config.source_path else None,
        config_snapshot=config.snapshot(),
        component_config_hashes=config.component_hashes(),
        git=git,
        seeds=seeds,
        environment=capture_environment(),
        components=tuple(components),
        notes=notes,
    )


def load_run_manifest(run_dir: str | Path) -> RunManifest:
    """Load the manifest of ``run_dir``, or raise ``MissingManifestError``."""
    path = Path(run_dir) / MANIFEST_FILENAME
    if not path.is_file():
        raise MissingManifestError(
            f"no {MANIFEST_FILENAME} in {run_dir}: results without a manifest have no "
            "traceable provenance and must not be used downstream."
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MissingManifestError(f"manifest in {run_dir} is not valid JSON: {exc}") from exc
    return RunManifest(**payload)


class ResultsWriter:
    """Context manager that writes the manifest before any result file.

    Ordering is the enforcement mechanism: :meth:`path` raises until the manifest
    is on disk, so a run cannot produce an output file it would then fail to
    describe.

    Every write goes through the corpus-safety guard, so an output directory
    accidentally pointed at a versioned location fails loudly.
    """

    def __init__(self, run_dir: str | Path, manifest: RunManifest) -> None:
        self.run_dir = Path(run_dir)
        self.manifest = manifest
        self._open = False

    def __enter__(self) -> Self:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = self.run_dir / MANIFEST_FILENAME
        manifest_path.write_text(
            json.dumps(self.manifest.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self._open = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._open = False

    def _require_open(self) -> None:
        if not self._open:
            raise MissingManifestError(
                "ResultsWriter must be used as a context manager: the manifest is "
                "written on entry, before any result file may be created."
            )

    def path(self, filename: str) -> Path:
        """Path for a result file inside the run directory."""
        self._require_open()
        if filename == MANIFEST_FILENAME:
            raise ValueError("the manifest is written by the writer, not by the caller")
        return self.run_dir / filename

    def write_json(self, filename: str, payload: Any) -> Path:
        target = assert_safe_write(self.path(filename), payload)
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        return target

    def write_csv(self, filename: str, records: Iterable[Any], columns: Sequence[str]) -> Path:
        """Write result rows as CSV, for downstream tables and plots.

        ``columns`` is explicit rather than inferred from the first record: a
        column order derived from whichever row happened to come first is not
        stable across runs, and a table regenerated in a different order is a
        needless diff in the thesis.

        Values that are ``None`` are written as the empty string, which in these
        result files means *undecided* --- never zero. Whoever reads the CSV must
        keep that distinction; it is the whole point of the ABSTAINED outcome.
        """
        materialised = list(records)
        target = assert_safe_write(self.path(filename), materialised)
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
            writer.writeheader()
            for record in materialised:
                row = record.model_dump(mode="json") if isinstance(record, BaseModel) else record
                writer.writerow(
                    {key: ("" if row.get(key) is None else row.get(key)) for key in columns}
                )
        return target

    def write_jsonl(self, filename: str, records: Iterable[Any]) -> Path:
        materialised = list(records)
        target = assert_safe_write(self.path(filename), materialised)
        with target.open("w", encoding="utf-8") as handle:
            for record in materialised:
                dumped = record.model_dump(mode="json") if isinstance(record, BaseModel) else record
                handle.write(json.dumps(dumped, ensure_ascii=False, default=str) + "\n")
        return target


class ResultsReader:
    """Read-side counterpart: opening a run without a manifest is an error."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.manifest = load_run_manifest(self.run_dir)  # raises if absent

    def path(self, filename: str) -> Path:
        target = self.run_dir / filename
        if not target.is_file():
            raise FileNotFoundError(f"no such result file: {target}")
        return target

    def read_json(self, filename: str) -> Any:
        return json.loads(self.path(filename).read_text(encoding="utf-8"))

    def read_jsonl(self, filename: str) -> Iterator[Any]:
        with self.path(filename).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def discover_runs(results_root: str | Path, *, strict: bool = True) -> list[ResultsReader]:
    """Open every run under ``results_root``.

    With ``strict=True`` (the default) a directory that holds result files but no
    manifest raises instead of being skipped: silently ignoring it is how an
    unattributable number ends up in a table.
    """
    root = Path(results_root)
    readers: list[ResultsReader] = []
    if not root.is_dir():
        return readers

    for candidate in sorted(p for p in root.iterdir() if p.is_dir()):
        has_manifest = (candidate / MANIFEST_FILENAME).is_file()
        has_results = any(p.is_file() for p in candidate.iterdir())
        if has_manifest:
            readers.append(ResultsReader(candidate))
        elif has_results and strict:
            raise MissingManifestError(
                f"{candidate} contains result files but no {MANIFEST_FILENAME}"
            )
    return readers
