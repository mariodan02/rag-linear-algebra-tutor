"""The solver, assembled from a config exactly as RQ2's runner assembles its arm.

**Nothing is chosen here.** The retrieval cell, the prompts, the model, the
judge, the loop's rules and caps all come from the config, and the functions
that turn a config into components are the runner's own
(`scripts/rq2_agentic.py`, which borrows the index and the trio from the RQ1
scripts). The MVP will run whatever configuration the measurements favour; the
app changes by changing its config file, never its code.

**The caps are the thesis's.** The loop refuses a config whose caps still read
`TODO_AFTER_PROBE`. The app's config once set its own, for a person waiting at a
screen; since D117 C fixed RQ2's from the probes, at the same values, it carries
those.

Building takes minutes the first time (the embedder encodes both books); the
page holds the result in `st.cache_resource`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from linalg_rag.agent.loop import (
    DEFAULT_LOOP_NOTES,
    LoopRules,
    VerifyRegenerateLoop,
    load_loop_notes,
)
from linalg_rag.agent.search import SearchTurn
from linalg_rag.agent.verify_turn import VerifyTurn
from linalg_rag.config import load_experiment_config
from linalg_rag.generation.prompted import load_prompt
from linalg_rag.retrieval.tool_face import TOOL_NAME
from linalg_solver.cas_process import ProcessVerifier
from linalg_solver.checker import (
    CheckOutcome,
    Practice,
    PracticeState,
    add_step,
    check_solution,
)
from linalg_solver.embedding_cache import DEFAULT_CACHE_DIR, CachingEmbedder
from linalg_solver.excerpts import Excerpt, excerpts_for
from linalg_solver.progress import ModelCall, ObservedBackend
from linalg_solver.solver import SolveOutcome, solve_problem

__all__ = [
    "DEFAULT_APP_CONFIG",
    "Endpoint",
    "Settings",
    "Solver",
    "build_solver",
    "describe_endpoint",
    "read_settings",
]

DEFAULT_APP_CONFIG = Path("webapp/config/solver.yaml")
SEARCH_PROMPT = Path("prompts/agent/search_turn.yaml")
VERIFY_PROMPT = Path("prompts/agent/verify_turn.yaml")


def _load_script(root: Path, name: str) -> Any:
    """A script under `scripts/`, imported by path, as the runner imports its siblings."""
    path = root / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Endpoint:
    """Where the model is, as the page shows it. The key's value is never shown."""

    base_url: str
    model_id: str
    model_version: str | None
    api_key_env: str | None
    key_present: bool


def describe_endpoint(backend_block: Any) -> Endpoint:
    params: Mapping[str, Any] = backend_block.params if backend_block is not None else {}
    key_env = params.get("api_key_env")
    return Endpoint(
        base_url=str(params.get("base_url", "")),
        model_id=str(params.get("model_id", "")),
        model_version=params.get("model_version"),
        api_key_env=key_env,
        key_present=bool(key_env and os.environ.get(key_env)),
    )


@dataclass(frozen=True)
class Settings:
    """What the config declares, read without building anything."""

    config_path: Path
    rules: LoopRules
    endpoint: Endpoint
    judge_endpoint: Endpoint
    retrieval_cell: Mapping[str, Any]


def read_settings(config_path: Path, *, root: Path = Path()) -> Settings | str:
    """The config's endpoint, caps and cell --- or why the solver could not run on it."""
    config_path = config_path if config_path.is_absolute() else root / config_path
    config = load_experiment_config(config_path)
    if config.agent is None:
        return f"{config_path} configures no generator"
    rules = LoopRules.from_extras(config.extras, search_tool=TOOL_NAME)
    if rules.max_regenerations is None or rules.max_searches is None:
        return (
            f"{config_path}: the caps in `extras.agent_loop` are not set. The app's config "
            "carries the ones the RQ2 probes fixed (D117 C)."
        )
    return Settings(
        config_path=config_path,
        rules=rules,
        endpoint=describe_endpoint(config.llm_backend),
        judge_endpoint=describe_endpoint(config.validator_backend or config.llm_backend),
        retrieval_cell=dict(config.extras["retrieval_tool"]),
    )


@dataclass
class Solver:
    """Every component the two modes need, built once."""

    settings: Settings
    loop: VerifyRegenerateLoop
    generator: Any
    verifier: Any
    judge: Any
    measurer: Any | None
    chunk_text: Mapping[str, str]
    n_chunks: int
    #: Document vectors read from `data/cache/`, out of those the index needed.
    vectors_from_cache: tuple[int, int] = (0, 0)
    #: Every chunk of the index as the page shows it (`excerpts.py`), by id.
    excerpts: Mapping[str, Excerpt] = field(default_factory=dict)
    observed: Sequence[ObservedBackend] = field(default_factory=tuple)
    #: Set by `LiveSolver.run` while a page listens: a job's own progress events
    #: (`methods.py`: the plan, each method's state), beside the model calls.
    progress: Callable[[str, dict[str, Any]], None] | None = None

    def listen(self, listener: Callable[[ModelCall], None] | None) -> None:
        """Send every model call to `listener` (one page run at a time)."""
        for backend in self.observed:
            backend.listener = listener

    def solve(self, problem: str) -> SolveOutcome:
        return solve_problem(problem, loop=self.loop, judge=self.judge, measurer=self.measurer)

    def check(self, problem: str, steps: Sequence[str]) -> CheckOutcome:
        return check_solution(
            problem, steps, formaliser=self.generator, verifier=self.verifier, judge=self.judge
        )

    def practise(self, problem: str, statement: str, previous: PracticeState | None) -> Practice:
        return add_step(
            problem,
            statement,
            previous=previous,
            formaliser=self.generator,
            verifier=self.verifier,
            judge=self.judge,
        )


def _signatures(
    agent: Mapping[str, Any], search: Any, verify: Any | None, judge: Any, root: Path
) -> dict[str, str]:
    """The start of each instrument's system message, from its own prompt file."""
    allow = bool(agent.get("allow_draft_prompts", False))
    signatures = {
        "solve": load_prompt(root / agent["solve_prompt_path"], allow_draft=allow).system.strip(),
        "formalise": load_prompt(
            root / agent["formalise_prompt_path"], allow_draft=allow
        ).system.strip(),
        "search": search.system.strip(),
        "judge": judge.rubric.task.strip(),
    }
    if verify is not None:
        signatures["verify"] = verify.system.strip()
    return signatures


def build_solver(
    config_path: Path = DEFAULT_APP_CONFIG, *, root: Path = Path(), data_dir: Path | None = None
) -> Solver | str:
    """The solver, or the sentence saying why it cannot be built."""
    settings = read_settings(config_path, root=root)
    if isinstance(settings, str):
        return settings
    config_path, rules = settings.config_path, settings.rules
    assert rules.max_regenerations is not None and rules.max_searches is not None
    config = load_experiment_config(config_path)
    assert config.agent is not None  # `read_settings` checked
    agent = config.agent.params
    allow_draft = bool(agent.get("allow_draft_prompts", False))
    notes, notes_sha = load_loop_notes(root / DEFAULT_LOOP_NOTES, allow_draft=allow_draft)
    search_prompt = load_prompt(root / SEARCH_PROMPT, allow_draft=allow_draft)

    rq1 = _load_script(root, "rq1_retrieval")
    downstream = _load_script(root, "rq1_downstream")
    rq2 = _load_script(root, "rq2_agentic")
    try:
        corpora = rq1.read_books(data_dir if data_dir is not None else root / "data")
    except FileNotFoundError as missing:
        return str(missing)
    arm = rq1.prepare_arm(config_path)
    if isinstance(arm, str):
        return str(arm)
    # Document vectors survive a restart, filed by the exact text embedded, so a
    # changed chunker or book misses instead of reading a stale vector.
    cache = CachingEmbedder(
        arm.embedder,
        cache_dir=root / DEFAULT_CACHE_DIR,
        identity=config.component_hashes()["embedding_model"],
    )
    arm = arm._replace(embedder=cache)
    cell = config.extras["retrieval_tool"]
    built = rq1.index_for(arm, corpora, cell["size"])
    trio = downstream.build_trio(config, config_path)
    if trio is None:
        return "the generator, the CAS or the judge could not be built (see the log)"
    generator, in_process, judge = trio
    # The page runs on a thread where the CAS's time bound cannot be installed;
    # the same verifier runs on a worker's main thread instead (`cas_process`).
    verifier = ProcessVerifier(in_process)

    params = rq2.turn_params(agent, rules)
    agent_chooses = rules.verification == "agent_chosen"
    verify_prompt = (
        load_prompt(root / VERIFY_PROMPT, allow_draft=allow_draft) if agent_chooses else None
    )
    signatures = _signatures(agent, search_prompt, verify_prompt, judge, root)
    generation = ObservedBackend(generator.backend, signatures=signatures)
    judging = ObservedBackend(judge.backend, signatures=signatures)
    generator.backend = generation
    judge.backend = judging

    chunk_text = {chunk.chunk_id: chunk.text for chunk in built.chunks}
    searcher = SearchTurn(
        backend=generation,
        prompt=search_prompt,
        prompt_sha256=hashlib.sha256((root / SEARCH_PROMPT).read_bytes()).hexdigest(),
        retriever=built.retriever,
        chunk_text=chunk_text,
        k=cell["k"],
        max_searches=rules.max_searches,
        context_characters=cell["context_characters"],
        params=params,
    )
    verify_turn = (
        VerifyTurn(
            backend=generation,
            prompt=verify_prompt,
            prompt_sha256=hashlib.sha256((root / VERIFY_PROMPT).read_bytes()).hexdigest(),
            params=params,
        )
        if verify_prompt is not None
        else None
    )
    loop = VerifyRegenerateLoop(
        generator=generator,
        verifier=verifier,
        notes=notes,
        notes_sha256=notes_sha,
        max_regenerations=rules.max_regenerations,
        searcher=searcher,
        verify_turn=verify_turn,
    )
    return Solver(
        settings=settings,
        loop=loop,
        generator=generator,
        verifier=verifier,
        judge=judge,
        measurer=rq2.Measurer(generator, verifier) if agent_chooses else None,
        chunk_text=chunk_text,
        n_chunks=len(built.chunks),
        vectors_from_cache=(cache.hits, cache.hits + cache.misses),
        excerpts=excerpts_for(
            built.chunks,
            (u for corpus in corpora for u in corpus.units),
            {corpus.document.document_id: corpus.text for corpus in corpora},
        ),
        observed=(generation, judging),
    )
