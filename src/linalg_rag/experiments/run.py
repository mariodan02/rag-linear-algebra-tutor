"""Experiment runner: the invariant scaffolding around every experiment.

    python -m linalg_rag.experiments.run experiments/rq1_chunking/config.yaml

The order of operations here is the reproducibility guarantee, and it is not
arbitrary:

1. load and validate the config (unknown keys are errors);
2. seed every stochastic library and record what was actually seeded;
3. capture git state --- and refuse to run against a dirty tree unless the config
   opts in;
4. open a :class:`~linalg_rag.manifest.ResultsWriter`, which writes the manifest
   **before** any output path can be requested;
5. build the configured components and only then run the experiment.

Steps 3-4 are what make "results without a manifest do not enter the thesis" a
property of the code rather than a habit.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from linalg_rag.config import ExperimentConfig, load_experiment_config
from linalg_rag.env_file import load_env_file
from linalg_rag.logging_setup import configure_logging
from linalg_rag.manifest import ResultsWriter, RunManifest, build_run_manifest
from linalg_rag.models.registry import build_component
from linalg_rag.seeding import SeedState, set_global_seeds

__all__ = ["RunContext", "main", "register_experiment", "run_experiment"]


@dataclass(frozen=True)
class RunContext:
    """Everything an experiment procedure is given.

    A dataclass rather than a pydantic model: it holds live component instances,
    not serialisable data, and validating those would mean nothing.
    """

    config: ExperimentConfig
    manifest: RunManifest
    seeds: SeedState
    writer: ResultsWriter
    components: dict[str, Any]

    @property
    def run_dir(self) -> Path:
        return self.writer.run_dir


ExperimentProcedure = Callable[[RunContext], None]

_PROCEDURES: dict[str, ExperimentProcedure] = {}


def register_experiment(
    research_question: str,
) -> Callable[[ExperimentProcedure], ExperimentProcedure]:
    """Register the procedure that runs one research question's experiment."""

    def decorator(procedure: ExperimentProcedure) -> ExperimentProcedure:
        key = research_question.lower()
        if key in _PROCEDURES:
            raise ValueError(f"an experiment procedure for {key!r} is already registered")
        _PROCEDURES[key] = procedure
        return procedure

    return decorator


def _build_components(config: ExperimentConfig) -> dict[str, Any]:
    """Instantiate every configured stage; unused stages are simply absent.

    ``llm_backend`` is built first and offered to every other stage, because a
    component that declares ``REQUIRES_BACKEND`` --- the LLM judge --- must be
    handed *the run's* model rather than construct a second one. A manifest that
    names one backend while a judge quietly used another would attribute a
    number to the wrong model, and nothing downstream could detect it.

    The exception is declared, never implicit: a config naming
    ``validator_backend`` gives the judge a model of its own (D111), built here
    from the same registry and recorded in the manifest beside the generator's.

    ``embedding_model`` is built second and offered on the same terms, for the
    retriever (``REQUIRES_EMBEDDING_MODEL``). Two embedders in one run would be
    worse than two language models: their vectors share no space, so a query
    scored against the wrong one produces a ranking that is not wrong in any
    detectable way, merely meaningless.
    """
    stages = config.stage_configs()
    backend = build_component("llm_backend", stages.get("llm_backend"))
    embedding_model = build_component(
        "embedding_model", stages.get("embedding_model"), backend=backend
    )
    # The judge's model, when the config gives it one of its own (D111). Built
    # from the same registry and handed to the validator alone, so the
    # generator still cannot reach it.
    judge_backend = (
        build_component("llm_backend", config.validator_backend)
        if config.validator_backend is not None
        else backend
    )

    built: dict[str, Any] = {}
    if backend is not None:
        built["llm_backend"] = backend
    if config.validator_backend is not None and judge_backend is not None:
        built["validator_backend"] = judge_backend
    if embedding_model is not None:
        built["embedding_model"] = embedding_model
    for stage, component_config in stages.items():
        if stage in {"llm_backend", "embedding_model"}:
            continue
        instance = build_component(
            stage,
            component_config,
            backend=judge_backend if stage == "validator" else backend,
            embedding_model=embedding_model,
        )
        if instance is not None:
            built[stage] = instance
    return built


def _import_procedures() -> None:
    """Import the modules that register experiment procedures.

    **Late, and inside a function, because the dependency is a cycle**: a
    procedure module imports `RunContext` and `register_experiment` from here, so
    importing it at module scope would import this module while it is still being
    defined. `run_rq3` already imports `gal_harness` this way for the same
    reason.

    Without this the registry was empty for any caller who had not imported a
    procedure module itself, which is every caller reaching the runner through
    `python -m linalg_rag.experiments.run`. The command-line entry point --- the
    one a person actually uses --- could therefore never run RQ3, and said so
    with a message advising the reader to register a procedure that *was*
    registered. Found by the first smoke run, in three seconds; the alternative
    was finding it six hours into a GAL run.

    A new research question adds a line here. That is the cost of not having an
    import side effect do it silently.
    """
    from linalg_rag.evaluation import benchmarks  # noqa: F401


def run_experiment(config: ExperimentConfig, *, run_id: str | None = None) -> RunContext:
    """Prepare a run and hand it to the registered procedure for its RQ."""
    _import_procedures()
    # Looked up before anything is created on disk: a run that cannot execute
    # should not leave a manifest describing results that will never exist.
    procedure = _PROCEDURES.get(config.research_question)
    if procedure is None:
        raise NotImplementedError(
            f"no experiment procedure registered for {config.research_question!r}. "
            "The runner handles config, seeding, manifest and component construction; "
            "the experimental logic itself is not part of the scaffold. Register one "
            "with @register_experiment('rq1') in a module imported before this call."
        )

    seeds = set_global_seeds(config.seed)
    manifest = build_run_manifest(config, seeds, run_id=run_id)
    components = _build_components(config)

    run_dir = config.paths.output_root / config.experiment_id / manifest.run_id

    with ResultsWriter(run_dir, manifest) as writer:
        logger = configure_logging(run_dir=run_dir)
        logger.info(
            "run %s (%s) config_hash=%s",
            manifest.run_id,
            config.experiment_id,
            manifest.config_hash,
        )
        context = RunContext(
            config=config,
            manifest=manifest,
            seeds=seeds,
            writer=writer,
            components=components,
        )
        try:
            procedure(context)
        except Exception:
            logger.exception("run %s failed", manifest.run_id)
            raise
        logger.info("run %s complete", manifest.run_id)

    return context


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a versioned experiment config.")
    parser.add_argument("config", help="path to an experiments/rq*/*.yaml config")
    parser.add_argument("--run-id", default=None, help="override the generated run id")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the config and report the resolved plan; write nothing",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="credentials file to read (default: .env at the repository root)",
    )
    args = parser.parse_args(argv)

    # Before the config is built, because a component may need a key the moment
    # it is constructed. Names are printed, values never: a run that behaves
    # differently because a variable was set somewhere invisible is a run nobody
    # can reproduce.
    loaded = load_env_file(args.env_file)
    if loaded:
        print(f"credenziali lette da .env: {', '.join(loaded)}", file=sys.stderr)

    config = load_experiment_config(args.config)

    if args.dry_run:
        print(f"experiment_id:     {config.experiment_id}")
        print(f"research_question: {config.research_question}")
        print(f"config_hash:       {config.config_hash()}")
        print(f"output_root:       {config.paths.output_root}")
        for stage, digest in config.component_hashes().items():
            print(f"  {stage:<16} {digest[:12]}")
        return 0

    try:
        context = run_experiment(config, run_id=args.run_id)
    except NotImplementedError as exc:
        print(f"NOT IMPLEMENTED: {exc}", file=sys.stderr)
        return 3

    print(f"run complete: {context.run_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    # **Delegated, not called directly, and the reason is a real trap.**
    # `python -m linalg_rag.experiments.run` executes this file under the name
    # `__main__`; when a procedure module then imports
    # `linalg_rag.experiments.run`, Python imports the file a *second* time as a
    # separate module object. `@register_experiment` fills that one's registry,
    # while the `_PROCEDURES` this process is looking at stays empty --- so the
    # runner reported "no experiment procedure registered for 'rq3'" about a
    # procedure that was, in the other copy of itself.
    #
    # Importing the module under its real name and calling *its* `main` gives
    # both the registration and the lookup the same dictionary.
    from linalg_rag.experiments.run import main as entry_point

    raise SystemExit(entry_point())
