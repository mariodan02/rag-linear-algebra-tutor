"""What an evaluation set *is*, so a run manifest can name the ones it scored (D51).

``ExperimentConfig.evaluation.eval_sets`` holds identifiers; this module says
what they identify. Until it existed the field was `TODO_EVAL_SET_ID` --- a
string nothing validated, in a field the manifest embeds verbatim (`manifest.py`
snapshots the whole resolved config, not just its hash). A placeholder in a
manifest is worse than a missing one: the manifest is what the thesis cites for
"which material produced this number", and a reader has no way to tell an
unfilled field from a real identifier.

**Digests are not repeated here.** Each source is named by its `document_id` in
`data/MANIFEST.md`, which is the single place a checksum lives and the only one
`scripts/verify_manifest.py` checks. Copying a digest into this file would make
two authorities that can silently disagree --- the failure `data/MANIFEST.md`
exists to prevent, reintroduced one level up.

**The scored unit is declared, because every denominator depends on it.** U-MATH
scores one row per item; UGMathBench scores one row per *variant*, three per
item, which is why its stratification has 1,488 keys and not 498. A report that
mixed the two would divide by the wrong number and nothing would say so.

**This does not gate a run.** The stratification files carry the signature and
the loaders that refuse an unsigned one (D49); an eval-set metadata file is
identification, not curation, and adding a second signature would put two
half-answers where one whole one belongs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field

from linalg_rag.config import looks_like_placeholder
from linalg_rag.types import FrozenModel

__all__ = [
    "EvalSetError",
    "EvalSetMetadata",
    "ScoredUnit",
    "UnknownEvalSetError",
    "load_eval_set",
    "load_eval_sets",
    "looks_like_placeholder",
]

#: File name a directory under `eval_sets/` uses to declare itself one.
METADATA_FILENAME = "eval_set.yaml"


class ScoredUnit(StrEnum):
    """What one result row counts.

    Named rather than inferred: it is the denominator of every rate computed
    from the set, and the two benchmarks differ.
    """

    #: One row per evaluation item.
    ITEM = "item"
    #: One row per problem variant --- UGMathBench ships three per item and the
    #: harness scores each separately.
    VARIANT = "variant"


class EvalSetError(ValueError):
    """An eval-set metadata file could not be read as one."""


class UnknownEvalSetError(EvalSetError):
    """No metadata file under the root declares the identifier asked for."""


class EvalSetMetadata(FrozenModel):
    """The record a manifest needs to say which material a run scored."""

    id: str
    version: int = Field(ge=1)
    description: str
    scored_unit: ScoredUnit
    n_scored_units: int = Field(ge=1)
    #: `document_id`s from `data/MANIFEST.md`. Never paths, never digests.
    sources: tuple[str, ...] = Field(min_length=1)
    #: The stratification this set is reported under, or None while it has none.
    #: A path, because the file carries its own signature and its own loader.
    stratification: str | None = None
    note: str | None = None


def _read(path: Path) -> EvalSetMetadata:
    try:
        payload: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise EvalSetError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise EvalSetError(f"{path} should hold a mapping")
    try:
        meta = EvalSetMetadata.model_validate(payload)
    except Exception as exc:
        raise EvalSetError(f"{path} is not eval-set metadata: {exc}") from exc

    if meta.id != path.parent.name:
        raise EvalSetError(
            f"{path} declares id {meta.id!r} but sits in {path.parent.name!r}. The "
            "directory is how a reader finds the set from its identifier, so the two "
            "must agree."
        )
    if looks_like_placeholder(meta.id):
        raise EvalSetError(f"{path} declares the placeholder identifier {meta.id!r}")
    if meta.stratification is not None and not Path(meta.stratification).is_file():
        raise EvalSetError(
            f"{path} names a stratification at {meta.stratification} and there is no "
            "file there. A set that points at a missing partition would report under "
            "one nobody can read."
        )
    return meta


def load_eval_set(identifier: str, *, root: str | Path = "eval_sets") -> EvalSetMetadata:
    """Resolve one identifier to its metadata, refusing anything ambiguous."""
    base = Path(root)
    if not base.is_dir():
        raise EvalSetError(f"no eval-set root at {base}")
    found = [
        _read(path)
        for path in sorted(base.glob(f"*/{METADATA_FILENAME}"))
        if path.parent.name == identifier
    ]
    if not found:
        known = sorted(p.parent.name for p in base.glob(f"*/{METADATA_FILENAME}"))
        raise UnknownEvalSetError(
            f"no eval set {identifier!r} under {base}. Declared: {', '.join(known) or 'none'}"
        )
    return found[0]


def load_eval_sets(
    identifiers: Iterable[str], *, root: str | Path = "eval_sets"
) -> tuple[EvalSetMetadata, ...]:
    """Resolve every identifier a run declares, or raise naming the whole gap.

    Raising on the first missing one would send a reader round the loop once per
    typo; the same reason `require_stratum` reports all its missing items.
    """
    wanted = list(identifiers)
    resolved: list[EvalSetMetadata] = []
    missing: list[str] = []
    for identifier in wanted:
        try:
            resolved.append(load_eval_set(identifier, root=root))
        except UnknownEvalSetError:
            missing.append(identifier)
    if missing:
        raise UnknownEvalSetError(
            f"{len(missing)} of {len(wanted)} eval set(s) are not declared under "
            f"{root}: {', '.join(missing)}"
        )
    return tuple(resolved)


def declared_sources(sets: Sequence[EvalSetMetadata]) -> tuple[str, ...]:
    """Every `document_id` the run's material comes from, deduplicated."""
    return tuple(sorted({source for meta in sets for source in meta.sources}))
