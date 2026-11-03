"""Experiment configuration: YAML in, validated objects out.

Configs under ``experiments/rq*/`` are versioned; their outputs are not. That
split only holds if the config is the *complete* description of a run, so this
module refuses unknown keys (a typo'd parameter is a silent experiment change),
computes a stable hash over the resolved config (recorded in the run manifest),
and validates at load time that the configured output roots are not versioned
directories.

Components are named by an opaque ``kind`` string resolved through a registry.
No provider or library name appears in any type here: RQ5 requires that the
pipeline be unable to tell an open-source backend from a commercial one.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import Field, field_validator, model_validator

from linalg_rag.safety import assert_not_versioned
from linalg_rag.types import ComponentProvenance, FrozenModel

__all__ = [
    "ComponentConfig",
    "ConfigError",
    "EvaluationConfig",
    "ExperimentConfig",
    "PathsConfig",
    "describe_component",
    "load_experiment_config",
]


# The pipeline stages, in construction order. These are exactly the
# ComponentConfig field names on ExperimentConfig, and the one place they are
# enumerated: linalg_rag.models.registry builds its registries from this list and
# the experiment runner iterates it.
STAGE_FIELDS: tuple[str, ...] = (
    "extractor",
    "chunker",
    "embedding_model",
    "retriever",
    "llm_backend",
    "verifier",
    "validator",
    "agent",
)


#: Identifiers that are obviously an unfilled slot rather than a name. Matched
#: case-insensitively and anchored, so a real name may still contain the letters
#: (`todorov_basis` passes). Lives here rather than beside the eval-set metadata
#: because `config` is the lower layer: `evaluation` may import it, not the
#: reverse.
#: `(\b|_)` rather than `\b` alone: an underscore is a word character, so
#: `\b` never fires between "fixme" and "_later" and the commonest shape of
#: an unfilled slot slipped through. `todorov_basis` still passes --- what
#: follows "todo" there is a letter, which is neither.
_PLACEHOLDER = re.compile(r"^(todo|tbd|fixme|xxx|changeme)(\b|_)|_id$", re.IGNORECASE)


def looks_like_placeholder(identifier: str) -> bool:
    """Whether an identifier is a slot someone left unfilled.

    A *shape* test, never a resolvability test: unit tests name evaluation sets
    that exist on no disk, and a schema depending on a checkout's contents would
    fail for reasons that have nothing to do with the config.
    """
    return not identifier.strip() or bool(_PLACEHOLDER.search(identifier.strip()))


class ConfigError(ValueError):
    """Raised when a configuration file is malformed or internally inconsistent."""


def canonical_hash(payload: Any) -> str:
    """Stable SHA-256 over a JSON-serialisable payload.

    Key order is normalised so that a reformatted YAML file does not read as a
    different experiment.
    """
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def describe_component(
    instance: object,
    parameters: Mapping[str, Any],
    *,
    component: str | None = None,
    implementation: str | None = None,
    config_hash: str | None = None,
    version: str | None = None,
    model_id: str | None = None,
    model_version: str | None = None,
) -> ComponentProvenance:
    """The provenance of one built component, computed one way for all of them.

    Ten components wrote this out by hand, eight of them character for
    character. That is not only repetition: the ``implementation`` string and
    the hashing rule **are** a component's identity, so ten copies were ten
    chances for two components to compute their identity differently --- and two
    runs that hash their configuration differently are two runs nothing can
    compare, with nothing raising to say so.

    Defaults do the common case: ``component`` from the instance's
    ``component_name``, ``implementation`` from its module and qualified name,
    ``config_hash`` from :func:`canonical_hash` over ``parameters``. The two
    components that legitimately differ pass an override rather than keeping a
    copy --- `scripted_stub` names itself by function rather than by class, and
    `SympyVerifier` hashes its budgets once at construction.
    """
    if component is None:
        component = str(getattr(instance, "component_name"))  # noqa: B009
    if implementation is None:
        implementation = f"{type(instance).__module__}.{type(instance).__qualname__}"
    return ComponentProvenance(
        component=component,
        implementation=implementation,
        config_hash=config_hash if config_hash is not None else canonical_hash(dict(parameters)),
        version=version,
        model_id=model_id,
        model_version=model_version,
        parameters=dict(parameters),
    )


class ComponentConfig(FrozenModel):
    """Selection of one pluggable component plus its parameters.

    ``kind`` is a registry key, not an import path: an import path in a config
    would let a run instantiate arbitrary code and would tie the config file to
    a module layout. ``params`` is intentionally untyped here --- each
    implementation validates its own parameters when constructed --- but it is
    included in the config hash, so a parameter change is a different run.
    """

    kind: str
    params: Mapping[str, Any] = Field(default_factory=dict)
    # Optional pin, recorded in the manifest. For model backends this is the
    # snapshot/revision identifier; for a library-backed component, its version.
    version: str | None = None

    def config_hash(self) -> str:
        return canonical_hash(self.model_dump(mode="json"))


class PathsConfig(FrozenModel):
    """Filesystem roots for a run.

    All three default to locations that ``.gitignore`` excludes. They are
    validated at load time, not at first write: discovering that results were
    being written into a versioned directory after a long run is too late.
    """

    data_root: Path = Path("data")
    # Root for gitignored evaluation content (problem statements, reference
    # solutions) referenced by ContentRef.
    content_root: Path = Path("eval_sets/gal")
    output_root: Path = Path("results")

    @model_validator(mode="after")
    def _check_output_not_versioned(self) -> Self:
        assert_not_versioned(self.output_root, reason="experiment outputs")
        return self


class EvaluationConfig(FrozenModel):
    """What to measure and at which cut-offs."""

    #: Identifiers of the evaluation sets this run scores, resolved by
    #: `evaluation.eval_sets.load_eval_sets`. PLURAL, and that is not cosmetic:
    #: RQ3 scores U-MATH, UGMathBench and the GAL set, reports them apart (D1
    #: forbids a figure spanning instruments), and a singular field made the
    #: manifest name one of the three as though it were the material. The
    #: manifest embeds this config verbatim, so the field is the record of what
    #: a number was computed over (D51).
    eval_sets: tuple[str, ...] = Field(min_length=1)
    retrieval_k: tuple[int, ...] = (1, 3, 5, 10)
    # Which strata this run reports on. Correctness is reported per stratum;
    # listing them here does not license aggregating across them.
    strata: tuple[str, ...] = ()
    # Judge-vs-human agreement is reported whenever an LLM judge is the only
    # instrument, so the audit sample size is part of the config, not an
    # afterthought.
    human_audit_sample_size: int | None = Field(default=None, ge=1)

    @field_validator("eval_sets")
    @classmethod
    def _check_eval_sets(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Refuse an unfilled slot, and refuse the same set named twice.

        This field read `TODO_EVAL_SET_ID` in all six configs until the
        eval-set metadata format existed. A placeholder here is worse than an
        empty field: `manifest.py` snapshots the resolved config, so it would be
        recorded as the answer to "which material produced this number" and a
        reader could not tell it from a real name.

        Resolvability is deliberately NOT checked here --- unit tests name sets
        that exist on no disk, and a schema that depended on a checkout's
        contents would fail for reasons unrelated to the config.
        """
        for identifier in value:
            if looks_like_placeholder(identifier):
                raise ValueError(
                    f"eval_sets contains the placeholder {identifier!r}; name the "
                    "evaluation set the run scores (see eval_sets/*/eval_set.yaml)"
                )
        if len(set(value)) != len(value):
            raise ValueError("eval_sets lists the same identifier twice")
        return value

    @field_validator("retrieval_k")
    @classmethod
    def _check_k(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value:
            raise ValueError("retrieval_k must not be empty")
        if any(k < 1 for k in value):
            raise ValueError("retrieval_k values must be >= 1")
        if list(value) != sorted(value):
            raise ValueError("retrieval_k must be ascending")
        return value


#: Retriever kinds that index terms rather than vectors, so a config naming one
#: needs no `embedding_model`. The relaxation this list performs is the one the
#: validator below used to ask for in a comment, and it is a LIST rather than a
#: registry lookup because a config is validated before any component is built.
#: `tests/test_config.py` holds it against the registry's own
#: `REQUIRES_EMBEDDING_MODEL`, so the two cannot drift.
LEXICAL_RETRIEVER_KINDS = frozenset({"bm25"})


class ExperimentConfig(FrozenModel):
    """A complete, self-contained description of one experimental run."""

    experiment_id: str
    research_question: str  # "rq1" ... "rq5"
    description: str | None = None

    seed: int = Field(ge=0)
    # DESIGN: a run against a dirty working tree is refused rather than merely
    # flagged. The manifest records the dirty flag either way, but a result whose
    # code state cannot be reconstructed from a commit is not reproducible, and
    # the repository convention is that such numbers do not enter the thesis.
    # Rejected alternative: warn and continue, which would put the burden of
    # noticing on whoever reads results/ months later.
    allow_dirty_worktree: bool = False

    paths: PathsConfig = Field(default_factory=PathsConfig)
    evaluation: EvaluationConfig

    # Pipeline stages. All optional: an RQ1 chunking sweep needs no verifier, and
    # an RQ3 verification study needs no chunker.
    extractor: ComponentConfig | None = None
    chunker: ComponentConfig | None = None
    embedding_model: ComponentConfig | None = None
    retriever: ComponentConfig | None = None
    llm_backend: ComponentConfig | None = None
    verifier: ComponentConfig | None = None
    validator: ComponentConfig | None = None
    agent: ComponentConfig | None = None

    # The judge's own model, when it is not the generator's (D111). Absent, the
    # validator is handed `llm_backend`, as every run before RQ5 was (D46).
    #
    # Not a stage: it is an `llm_backend` component in a second position, so it
    # is built from that registry and offered to the validator alone. RQ5 needs
    # it because it varies the generator at a fixed judge, and with one backend
    # per run changing the endpoint changed the instrument with the thing
    # measured.
    #
    # Left out of the hash and the snapshot while unset, so that every config
    # written before it keeps the hash its manifest and its checkpoint carry.
    validator_backend: ComponentConfig | None = None

    # Free-form, hashed with everything else. For experiment-specific knobs that
    # do not belong to a single component (e.g. an RQ4 context-length sweep).
    extras: Mapping[str, Any] = Field(default_factory=dict)

    # Populated by the loader; not read from the file.
    source_path: Path | None = None

    @field_validator("research_question")
    @classmethod
    def _check_rq(cls, value: str) -> str:
        allowed = {"rq1", "rq2", "rq3", "rq4", "rq5"}
        if value.lower() not in allowed:
            raise ValueError(f"research_question must be one of {sorted(allowed)}, got {value!r}")
        return value.lower()

    @model_validator(mode="after")
    def _check_agent_prerequisites(self) -> Self:
        if self.agent is not None and self.llm_backend is None:
            raise ValueError("an agent configuration requires an llm_backend")
        if (
            self.retriever is not None
            and self.embedding_model is None
            and self.retriever.kind not in LEXICAL_RETRIEVER_KINDS
        ):
            raise ValueError(
                f"retriever {self.retriever.kind!r} configured without embedding_model. "
                f"Kinds that need none: {', '.join(sorted(LEXICAL_RETRIEVER_KINDS))}. "
                "A dense retriever without an embedder cannot build an index at all."
            )
        if self.validator_backend is not None and self.validator is None:
            raise ValueError(
                "validator_backend is set but no validator is configured: a judge model "
                "nothing uses would still enter the manifest as though it had judged."
            )
        # RQ5 compares generators at a fixed judge (D111), and a judge handed the
        # generator's backend moves with it. Required, not defaulted, in every
        # arm --- the one whose generator is the judge's model included --- so the
        # instrument is named the same way in every file that uses it.
        if (
            self.research_question == "rq5"
            and self.validator is not None
            and self.validator_backend is None
        ):
            raise ValueError(
                "an RQ5 config with a validator must declare validator_backend: without "
                "it the judge is the generator's model, and changing the generator would "
                "change the instrument that measures it (D111)."
            )
        return self

    def snapshot(self) -> dict[str, Any]:
        """Everything that defines the run, as the manifest records and the hash reads it."""
        exclude = {"source_path"}
        if self.validator_backend is None:
            exclude.add("validator_backend")
        return self.model_dump(mode="json", exclude=exclude)

    def config_hash(self) -> str:
        """Hash of everything that defines the run, excluding where it was read from."""
        return canonical_hash(self.snapshot())

    def stage_configs(self) -> dict[str, ComponentConfig | None]:
        """The configured component of each pipeline stage, ``None`` when unused.

        The single place the stage list is enumerated. The registry and the
        experiment runner both read it from here, so adding a stage means adding
        one field and one name --- not remembering three files.
        """
        return {stage: getattr(self, stage) for stage in STAGE_FIELDS}

    def component_hashes(self) -> Mapping[str, str]:
        """Per-stage config hashes, for ``ComponentProvenance.config_hash``."""
        hashes = {
            stage: cfg.config_hash()
            for stage, cfg in self.stage_configs().items()
            if cfg is not None
        }
        if self.validator_backend is not None:
            hashes["validator_backend"] = self.validator_backend.config_hash()
        return hashes


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment config from YAML."""
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if raw is None:
        raise ConfigError(f"config file is empty: {config_path}")
    if not isinstance(raw, dict):
        raise ConfigError(f"config root must be a mapping, got {type(raw).__name__}")
    if "source_path" in raw:
        raise ConfigError("source_path is set by the loader and must not appear in the file")

    try:
        return ExperimentConfig(**raw, source_path=config_path)
    except ValueError as exc:  # pydantic ValidationError subclasses ValueError
        raise ConfigError(f"invalid config {config_path}: {exc}") from exc
