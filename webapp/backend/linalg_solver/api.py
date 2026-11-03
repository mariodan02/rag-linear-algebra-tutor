"""The web app's HTTP face: FastAPI, thin over the modules beside it.

Nothing is decided here. What a step shows, how outcomes combine, which runs are
reportable: all of it is computed by `views`, `runs` and `catalog`, which are
tested on their own, and this module only serialises what they return. Labels
are left to the page, which speaks Italian and English; the API sends the enums
and the counts, never a sentence meant for a student.

**Replay is the default.** A demo must run anywhere and cost nothing, so unless
`LINALG_SOLVER_MODE=live` is set *and* the config's key is present, the app shows
recorded runs and the course's exercises and calls no model at all. Nothing here
can start a paid call by accident: no route of this module calls a model.

**What "solve" replays.** In replay, solving a course exercise shows what the
arm the app runs live recorded for it: the newest reportable run of the RQ2
experiment the app's config mirrors (`experiments/rq2_agentic/config.yaml`,
held equal to it by `tests/test_config.py`). The page names that run.

**Nothing the app serves is a thesis figure**, and it writes no file. The runs
it reads are the ones under `results/`, named with their commit and with the
reasons a run is not reportable, as `runs.py` reads them.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from linalg_rag.config import load_experiment_config
from linalg_rag.models.chat_backend import BackendError
from linalg_rag.protocols import LLMBackend
from linalg_rag.types import VerifiabilityStratum
from linalg_solver.access import ACCESS_HEADER, admits, hashes
from linalg_solver.build import DEFAULT_APP_CONFIG, Settings, Solver, build_solver, read_settings
from linalg_solver.catalog import (
    DEFAULT_CHECKLIST,
    DEFAULT_ITEMS,
    Exercise,
    load_catalog,
    syllabus_names,
    topics,
)
from linalg_solver.checker import PracticeState, split_steps
from linalg_solver.cluster_models import GENERATORS_ENV, offered
from linalg_solver.cluster_models import backend as cluster_backend
from linalg_solver.excerpts import Excerpt, book_excerpts, retrieved
from linalg_solver.language import STEPS_LANGUAGE_PROMPT, steps_instruction
from linalg_solver.latex_display import plain_text, to_markdown
from linalg_solver.live import Busy, LiveSolver, NotReady, check_job, practice_job, solve_job
from linalg_solver.methods import METHODS_PROMPT, methods_wanted
from linalg_solver.own_models import (
    Fetch,
    ModelCatalog,
    OwnModels,
    Provider,
    credit,
    load_own_models,
    provider_backend,
)
from linalg_solver.own_models import enabled as own_models_enabled
from linalg_solver.providers import commercial_backend, commercial_params
from linalg_solver.relay import Unreachable, Upstream
from linalg_solver.runs import RunInfo, find_runs, item_count, item_ids, latest, load_item
from linalg_solver.theorems import BOOK_CITATION, EXERCISE_BOOK, BookResult, load_results

__all__ = ["API_KEY_ENV", "MODE_ENV", "Library", "create_app", "serve"]

#: The reader's own key for the commercial model, for one question (`providers.py`).
PROVIDER_HEADER = "X-Provider-Key"

#: The one switch that lets the app call a model. Anything else is replay.
MODE_ENV = "LINALG_SOLVER_MODE"

#: When set, every `/api` request must carry it as a bearer token. The live API
#: runs on a GPU node of a project shared with other people, listening on every
#: interface so the tunnel can reach it; without a key anyone on the cluster
#: could use it (`webapp/hpc/serve_nemotron.sbatch` sets it, and checks it).
API_KEY_ENV = "LINALG_SOLVER_API_KEY"

#: The RQ2 arm the app's config mirrors: its runs are what replay shows.
REPLAY_ARM = Path("experiments/rq2_agentic/config.yaml")

Mode = Literal["replay", "live"]


# ---------------------------------------------------------------------------
# What the API returns
# ---------------------------------------------------------------------------


class ModelInfo(BaseModel):
    model_id: str
    #: Whether the config's key variable is set. Its value is never sent.
    key_present: bool


class ProviderInfo(BaseModel):
    """One provider the page offers for the reader's own models; no key, ever."""

    #: The `generator` a question names to use it: `openrouter`, `nvidia`.
    name: str
    #: The judge by default: the thesis's (D111), on this provider.
    judge: str
    #: Model ids the page proposes, the first one chosen.
    suggested: tuple[str, ...]
    #: Whether the provider tells a key what is left on it.
    credit: bool


class OwnModelsInfo(BaseModel):
    """The providers, in the order the page offers them."""

    providers: tuple[ProviderInfo, ...]


class Status(BaseModel):
    mode: Mode
    #: Why the app is in replay, when it is: a sentence for whoever runs it.
    replay_reason: str | None = None
    model: ModelInfo | None = None
    max_regenerations: int | None = None
    max_searches: int | None = None
    exercises: int
    runs: int
    #: The run "solve" replays, or none when this machine has no run of the arm.
    replay_run: str | None = None
    #: The book the statements come from, as its front matter gives it.
    book: str = BOOK_CITATION
    #: Whether asking the model wants a personal access key (`access.py`).
    access_required: bool = False
    #: The commercial model a reader may pay for with their own key (RQ5's).
    commercial_model: str | None = None
    #: The other open models the cluster can serve, and whether one is serving now.
    cluster_models: dict[str, bool] = {}
    #: The reader's own models, when this server takes them (`own_models.py`).
    own_models: OwnModelsInfo | None = None
    #: On a server with its own models and a tunnel: whether a live window is open now.
    cluster_window: bool = False


class Topic(BaseModel):
    slug: str
    exercises: int


class Hint(BaseModel):
    """A result the book's own solution cites, named as the course checklist names it."""

    id: str
    name: str
    #: `theorem`, `definition` or `method`; empty when the checklist lacks the id.
    kind: str
    #: The book's own statement of it, where the exercise book states it.
    statement_md: str | None = None
    #: The book environment (`theorem`, `proposition`, `algorithm`, ...).
    environment: str | None = None
    #: The chapter of the exercise book it sits in; cited with `Status.book`.
    chapter: str | None = None


class ExerciseSummary(BaseModel):
    item_id: str
    topic: str
    #: Curated (D49): every exercise of the course has one.
    stratum: VerifiabilityStratum
    preview: str
    has_solution: bool


class ExerciseDetail(ExerciseSummary):
    #: The book's statement as Markdown with `$`/`$$` maths, for KaTeX.
    statement_md: str
    #: The book's worked solution, same format; the page hides it until asked.
    solution_md: str | None
    hints: tuple[Hint, ...]


class RunSummary(BaseModel):
    key: str
    shape: Literal["gal", "rq2", "downstream"]
    experiment_id: str
    #: The generator's model, from the run's config snapshot.
    model: str | None
    run_id: str
    commit: str
    dirty: bool
    created_at: str | None
    #: Not reportable when either of the next two is set (`RunInfo.reportable`).
    reportable: bool
    #: Started with `--probe`.
    probe: bool
    #: Started with `--limit N`: the N it recorded.
    item_limit: int | None
    items: int
    #: Downstream runs: the cell solved under (budget, `k`, ceiling, query).
    cell: str | None = None
    #: The checkpoint read is the D136 re-judged one.
    rejudged: bool = False


class SolutionSource(BaseModel):
    """A recorded run the solver can show a course exercise's solution from."""

    key: str
    model: str | None
    experiment_id: str
    run_id: str
    #: The arm the app itself runs (and runs live): the default.
    app: bool


class RunItem(BaseModel):
    run: RunSummary
    #: What the run recorded: every attempt, every step, both instruments.
    record: dict[str, Any]
    #: The course's exercise behind the item, when its text is on this machine.
    exercise: ExerciseDetail | None


# ---------------------------------------------------------------------------
# What the API reads, loaded once
# ---------------------------------------------------------------------------


class Library:
    """The catalogue, read once, and the recorded runs, read on every request.

    The book and the catalogue do not change while the server runs. `results/`
    does: runs arrive from the cluster and old ones are cleaned away, and a
    listing cached at start-up answered with files that were no longer there.
    Each request takes one listing and uses only that.
    """

    def __init__(
        self,
        *,
        root: Path,
        results: Path,
        config: Path = DEFAULT_APP_CONFIG,
        arm: Path = REPLAY_ARM,
        environ: Mapping[str, str] | None = None,
        extra_results: Sequence[Path] = (),
    ) -> None:
        self.root = root
        self.results = results
        #: Further roots, read after `results/` (`extras.webapp.extra_results_roots`).
        self.extra_results = tuple(extra_results)
        self.config = config
        self.arm = arm
        self.environ = environ if environ is not None else os.environ

    @cached_property
    def catalogue(self) -> dict[str, Exercise]:
        items = self.root / DEFAULT_ITEMS
        if not items.is_file():
            return {}
        return {e.item_id: e for e in load_catalog(items)}

    @cached_property
    def names(self) -> dict[str, tuple[str, str]]:
        return syllabus_names(self.root / DEFAULT_CHECKLIST)

    @property
    def runs(self) -> dict[str, RunInfo]:
        """Every readable run, newest first, keyed by its directory under its root.

        The directory is the one name that cannot collide: two experiments may
        reuse a run id, never a path. `/` becomes `~` so the key is one URL segment.
        A run found under two roots (a copy of `results/` in the cache) is kept
        once: from the first root, unless a later one has its D136 re-judged
        checkpoint beside it and the first does not.
        """
        found: dict[str, RunInfo] = {}
        for root in (self.results, *self.extra_results):
            if not root.is_dir():
                continue
            for run in find_runs(root):
                key = run.path.relative_to(root).as_posix().replace("/", "~")
                # The same run in two roots: the copy that can be read re-judged wins.
                if key not in found or (run.rejudged and not found[key].rejudged):
                    found[key] = run
        return dict(sorted(found.items(), key=lambda kv: kv[1].created_at or "", reverse=True))

    @cached_property
    def statements(self) -> dict[str, BookResult]:
        return load_results(self.root / EXERCISE_BOOK)

    @cached_property
    def excerpts(self) -> dict[str, Excerpt]:
        """The app's chunks rebuilt from the books, for a recorded run (`excerpts.py`)."""
        config = self.config if self.config.is_absolute() else self.root / self.config
        return book_excerpts(config, root=self.root, data_dir=self.root / "data")

    @property
    def replay_run(self) -> str | None:
        """The newest reportable run of the arm the app mirrors, with its attempts on disk."""
        return self.replay_key(self.runs)

    def replay_key(self, runs: Mapping[str, RunInfo]) -> str | None:
        """`replay_run`, over a listing already taken."""
        try:
            experiment = load_experiment_config(self.root / self.arm).experiment_id
        except (OSError, ValueError):
            return None
        return next(
            (
                key
                for key, run in runs.items()
                if run.shape == "rq2"
                and run.experiment_id == experiment
                and run.reportable
                and run.checkpoint is not None
            ),
            None,
        )

    @cached_property
    def settings(self) -> Settings | str:
        try:
            return read_settings(self.config, root=self.root)
        except (OSError, ValueError) as exc:
            return f"{self.config}: {exc}"

    @property
    def generators_dir(self) -> Path | None:
        """Where `serve_generator.sbatch` leaves the other open models (`cluster_models.py`)."""
        configured = self.environ.get(GENERATORS_ENV, "").strip()
        return Path(configured) if configured else None

    def cluster_models(self) -> dict[str, bool]:
        """Which other open models are running; asked of the node when relaying to it."""
        upstream = self.upstream
        if upstream is None:
            return offered(self.generators_dir)
        try:
            running = upstream.status().get("cluster_models") or {}
        except Unreachable:
            running = {}
        return {name: bool(running.get(name)) for name in offered(None)}

    @property
    def upstream(self) -> Upstream | None:
        """The node's API through a tunnel, on a server that has no model (`relay.py`)."""
        return Upstream.from_environ(self.environ)

    @cached_property
    def own_models(self) -> OwnModels | None:
        """The reader's own models, when switched on and configured (`own_models.py`)."""
        return load_own_models(self.root) if own_models_enabled(self.environ) else None

    def cluster_window(self) -> bool:
        """Whether the node answers through the tunnel right now."""
        upstream = self.upstream
        if upstream is None:
            return False
        try:
            upstream.live_status()
        except Unreachable:
            return False
        return True

    def mode(self) -> tuple[Mode, str | None]:
        """Live only when asked for by name and the key is there; replay otherwise.

        On a relaying server, live exactly while the node's API answers. A server
        that takes the reader's own models is always live: the reader brings the model.
        """
        if self.own_models is not None:
            return "live", None
        upstream = self.upstream
        if upstream is not None:
            try:
                upstream.live_status()
            except Unreachable as exc:
                return "replay", f"no live window: {exc}"
            return "live", None
        if self.environ.get(MODE_ENV) != "live":
            return "replay", f"{MODE_ENV} is not 'live'"
        settings = self.settings
        if isinstance(settings, str):
            return "replay", settings
        if not settings.endpoint.key_present:
            return "replay", f"the variable {settings.endpoint.api_key_env} is not set"
        return "live", None


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def _summary(exercise: Exercise) -> ExerciseSummary:
    flat = plain_text(exercise.text)
    return ExerciseSummary(
        item_id=exercise.item_id,
        topic=exercise.topic,
        stratum=exercise.stratum,
        preview=flat if len(flat) <= 220 else flat[:219].rstrip() + "…",
        has_solution=exercise.solution is not None,
    )


def _hint(ref: str, library: Library) -> Hint:
    name, kind = library.names.get(ref, (ref.replace("_", " "), ""))
    stated = library.statements.get(ref)
    return Hint(
        id=ref,
        name=name,
        kind=kind,
        statement_md=stated.statement_md if stated else None,
        environment=stated.environment if stated else None,
        chapter=stated.chapter if stated else None,
    )


def _detail(exercise: Exercise, library: Library) -> ExerciseDetail:
    return ExerciseDetail(
        **_summary(exercise).model_dump(),
        statement_md=to_markdown(exercise.text),
        solution_md=to_markdown(exercise.solution) if exercise.solution is not None else None,
        hints=tuple(_hint(ref, library) for ref in exercise.syllabus_refs),
    )


def _run_summary(key: str, run: RunInfo) -> RunSummary:
    return RunSummary(
        key=key,
        shape=run.shape,
        experiment_id=run.experiment_id,
        model=run.model,
        run_id=run.run_id,
        commit=run.commit,
        dirty=run.dirty,
        created_at=run.created_at,
        reportable=run.reportable,
        probe=run.probe,
        item_limit=run.item_limit,
        items=item_count(run),
        cell=run.cell,
        rejudged=run.rejudged,
    )


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------


def create_app(
    library: Library,
    *,
    static: Path | None = None,
    builder: Callable[[], Solver | str] | None = None,
    commercial: Callable[[str], LLMBackend] | None = None,
    fetch: Fetch | None = None,
) -> FastAPI:
    """The API over `library`; `static` is the built page, served at `/` if given.

    `builder` builds the live solver; by default `build.build_solver` on the app's
    config. It is only ever called in live mode, and only when the page asks ---
    or at start, on a server that takes the reader's own models, so the first
    reader does not wait for the index. `commercial` turns a reader's key into the
    backend that writes for one question; by default RQ5's OpenRouter endpoint
    (`providers.py`). `fetch` reads OpenRouter's key and model listings
    (`own_models.py`); the tests hand in a stand-in.
    """
    app = FastAPI(
        title="Linear Algebra Solver", docs_url="/api/docs", openapi_url="/api/openapi.json"
    )
    key = library.environ.get(API_KEY_ENV)
    if key:
        _require_key(app, key)
    _catalogue_routes(app, library)
    _run_routes(app, library)
    upstream = library.upstream
    own = library.own_models
    if upstream is not None and own is None:
        _relay_routes(app, library, upstream)
    else:
        live = LiveSolver(
            builder=builder or (lambda: build_solver(library.config, root=library.root))
        )
        paying = commercial or (lambda key: commercial_backend(library.root, key))
        _live_routes(app, library, live, paying, upstream)
        if own is not None:
            _own_model_routes(app, own, fetch)
            live.warm()
    if static is not None and static.is_dir():
        app.mount("/", StaticFiles(directory=static, html=True), name="page")
    return app


def _require_key(app: FastAPI, key: str) -> None:
    """Refuse every `/api` request that does not carry `key`; the page itself is static."""
    expected = f"Bearer {key}"

    @app.middleware("http")
    async def check(request: Request, call_next: Any) -> Response:
        given = request.headers.get("authorization", "")
        if request.url.path.startswith("/api") and not secrets.compare_digest(given, expected):
            return JSONResponse({"detail": "missing or wrong key"}, status_code=401)
        response: Response = await call_next(request)
        return response


def _catalogue_routes(app: FastAPI, library: Library) -> None:
    """What the server is, and the course's exercises."""

    def exercise_or_404(item_id: str) -> Exercise:
        exercise = library.catalogue.get(item_id)
        if exercise is None:
            raise HTTPException(404, f"no exercise {item_id!r} on this machine")
        return exercise

    @app.get("/api/status")
    def status() -> Status:
        mode, reason = library.mode()
        settings = library.settings
        exercises, runs = len(library.catalogue), len(library.runs)
        replay = library.replay_run
        locked = bool(hashes(library.environ))
        paid = commercial_params(library.root)
        commercial = str(paid["model_id"]) if paid else None
        own = library.own_models
        mine = (
            OwnModelsInfo(
                providers=tuple(
                    ProviderInfo(name=p.name, judge=p.judge, suggested=p.suggested, credit=p.credit)
                    for p in own.providers.values()
                )
            )
            if own is not None
            else None
        )
        window = own is not None and library.cluster_window()
        if isinstance(settings, str):
            return Status(
                mode=mode,
                replay_reason=reason,
                exercises=exercises,
                runs=runs,
                replay_run=replay,
                access_required=locked,
                commercial_model=commercial,
                cluster_models=library.cluster_models(),
                own_models=mine,
                cluster_window=window,
            )
        return Status(
            mode=mode,
            replay_reason=reason,
            model=ModelInfo(
                model_id=settings.endpoint.model_id,
                key_present=settings.endpoint.key_present,
            ),
            max_regenerations=settings.rules.max_regenerations,
            max_searches=settings.rules.max_searches,
            exercises=exercises,
            runs=runs,
            replay_run=replay,
            access_required=locked,
            commercial_model=commercial,
            cluster_models=library.cluster_models(),
            own_models=mine,
            cluster_window=window,
        )

    @app.get("/api/topics")
    def list_topics() -> list[Topic]:
        listed = topics(list(library.catalogue.values()))
        return [Topic(slug=slug, exercises=n) for slug, _, n in listed]

    @app.get("/api/exercises")
    def list_exercises(
        topic: str | None = None, stratum: VerifiabilityStratum | None = None
    ) -> list[ExerciseSummary]:
        return [
            _summary(e)
            for e in library.catalogue.values()
            if (topic is None or e.topic == topic) and (stratum is None or e.stratum is stratum)
        ]

    @app.get("/api/exercises/{item_id}")
    def get_exercise(item_id: str) -> ExerciseDetail:
        return _detail(exercise_or_404(item_id), library)


#: The experiments whose solutions the solver offers beside the app's own arm: RQ5
#: (the model swapped, with and without retrieval), RQ2's fixed-pipeline control,
#: and RQ2 on the open models, loop and control (D138). A prefix, so the runs
#: D138 announces appear when they arrive, with no other change.
COMPARED = ("rq5_", "rq2_fixed_pipeline_control", "rq2_open_")


def _source(key: str, run: RunInfo, *, app: bool) -> SolutionSource:
    return SolutionSource(
        key=key, model=run.model, experiment_id=run.experiment_id, run_id=run.run_id, app=app
    )


def _listed_runs(runs: Mapping[str, RunInfo], *, every: bool) -> list[RunSummary]:
    """One listing of `results/`, probes left out, a run that vanished mid-read skipped."""
    keys = {id(run): key for key, run in runs.items()}
    shown = list(runs.values()) if every else latest(runs.values())
    listed = []
    for run in shown:
        if run.probe:
            continue
        try:
            listed.append(_run_summary(keys[id(run)], run))
        except OSError:  # removed from results/ while it was being read
            continue
    return listed


def _run_routes(app: FastAPI, library: Library) -> None:
    """The recorded runs, read back step by step: the replay the demo shows."""

    def run_or_404(key: str) -> RunInfo:
        run = library.runs.get(key)
        if run is None:
            raise HTTPException(404, f"no run {key!r}")
        return run

    @app.get("/api/solutions")
    def solutions() -> list[SolutionSource]:
        """Whose solution the solver can show: the app's own arm first, then RQ5.

        RQ5 runs the same architecture with the generator swapped (D111), so its
        runs are the ones that compare models; each model's newest reportable run
        per experiment, by the same fixed rule as everywhere --- never picked by
        how an exercise came out.
        """
        runs = library.runs  # one listing per request
        keys = {id(run): key for key, run in runs.items()}
        listed: list[SolutionSource] = []
        app_model = None
        app_key = library.replay_key(runs)
        if app_key is not None:
            app_model = runs[app_key].model
            listed.append(_source(app_key, runs[app_key], app=True))
        others = [r for r in latest(runs.values()) if r.experiment_id.startswith(COMPARED)]
        # The app's model in RQ5's configuration first: the like-for-like comparison.
        others.sort(key=lambda r: (r.model != app_model, (r.model or "").lower(), r.experiment_id))
        listed += [_source(keys[id(r)], r, app=False) for r in others]
        return listed

    @app.get("/api/replay/{item_id}")
    def replay(item_id: str) -> RunItem:
        """What the arm the app runs recorded for this exercise: "solve", without a model."""
        key = library.replay_run
        if key is None:
            raise HTTPException(404, "no reportable run of the app's arm on this machine")
        return get_run_item(key, item_id)

    @app.get("/api/runs")
    def list_runs(all: bool = False) -> list[RunSummary]:
        """The newest reportable run per model and experiment; `?all=true` adds the older
        and the partial ones. Probes are never listed: they exist to fix a cost, and a
        solution read from one says nothing a reader should look at (D121).
        """
        return _listed_runs(library.runs, every=all)

    @app.get("/api/runs/{key}/items")
    def list_run_items(key: str) -> list[str]:
        return item_ids(run_or_404(key))

    @app.get("/api/runs/{key}/items/{item_id}")
    def get_run_item(key: str, item_id: str) -> RunItem:
        run = run_or_404(key)
        record = load_item(run, item_id)
        if record is None:
            raise HTTPException(404, f"run {key!r} has no item {item_id!r}")
        exercise = library.catalogue.get(item_id)
        shown = record.model_dump(mode="json")
        for attempt in shown["attempts"]:
            attempt["excerpts"] = retrieved(attempt["context_chunk_ids"], library.excerpts)
        return RunItem(
            run=_run_summary(key, run),
            record=shown,
            exercise=_detail(exercise, library) if exercise is not None else None,
        )


def extra_results_roots(config: Path) -> tuple[Path, ...]:
    """The roots the app's config adds to `results/`, `~` expanded; none if it names none.

    Read from the YAML directly: the roots say where runs are on this machine,
    not anything about the system the solver runs.
    """
    try:
        data = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return ()
    roots = ((data.get("extras") or {}).get("webapp") or {}).get("extra_results_roots") or ()
    return tuple(Path(str(r)).expanduser() for r in roots)


def serve() -> FastAPI:
    """The app uvicorn runs: `uvicorn --factory linalg_solver.api:serve`, from the repo root."""
    root = Path(os.environ.get("LINALG_SOLVER_ROOT", ".")).resolve()
    results = Path(os.environ.get("LINALG_SOLVER_RESULTS", str(root / "results")))
    static = os.environ.get("LINALG_SOLVER_STATIC")
    return create_app(
        Library(
            root=root, results=results, extra_results=extra_results_roots(root / DEFAULT_APP_CONFIG)
        ),
        static=Path(static) if static else root / "webapp/frontend/dist",
    )


# ---------------------------------------------------------------------------
# Live: the model behind the app, only when asked for by name
# ---------------------------------------------------------------------------


class LiveStatus(BaseModel):
    state: Literal["idle", "building", "ready", "failed"]
    #: Why the build failed, in `build_solver`'s own sentence.
    reason: str | None = None


class LiveRequest(BaseModel):
    """A course exercise by id, or the student's own text; never both."""

    item_id: str | None = None
    problem: str | None = None
    #: Check only: the student's solution, one step per line.
    solution: str | None = None
    #: Practice only: the step just written, and the state the last step returned.
    step: str | None = None
    state: dict[str, Any] | None = None
    #: Who writes: the solver's own model, RQ5's commercial one on the reader's key,
    #: or the reader's own (`own_models.py`): any OpenRouter model, on their key.
    generator: Literal["default", "commercial", "qwen3", "llama", "openrouter", "nvidia"] = (
        "default"
    )
    #: The reader's own models only: who writes and who judges.
    model: str | None = Field(default=None, max_length=200)
    judge_model: str | None = Field(default=None, max_length=200)


#: The writers the reader brings; every other one is the server's or the cluster's.
OWN_WRITERS = ("openrouter", "nvidia")


#: How long a question may be. The longest exercise of the course book is well
#: under the first, and a solution the second; past them a text only occupies the
#: model, so it is refused before any call.
MAX_PROBLEM = 4000
MAX_SOLUTION = 8000
#: Practice: one step, and how many a solution may grow to.
MAX_STEP = 1000
MAX_PRACTICE_STEPS = 30


def _within_limits(request: LiveRequest) -> None:
    for text, cap, what in (
        (request.problem, MAX_PROBLEM, "exercise"),
        (request.solution, MAX_SOLUTION, "solution"),
        (request.step, MAX_STEP, "step"),
    ):
        if text is not None and len(text) > cap:
            raise HTTPException(
                422, f"the {what} is {len(text):,} characters; the limit is {cap:,}"
            )


def _practice_state(request: LiveRequest) -> PracticeState | None:
    """The state the page sent back, refused when malformed or past the step cap."""
    if request.state is None:
        return None
    try:
        state = PracticeState.model_validate_json(json.dumps(request.state))
    except ValueError as exc:
        raise HTTPException(422, "the practice state is not one this server returned") from exc
    if len(state.solution.steps) >= MAX_PRACTICE_STEPS:
        raise HTTPException(422, f"a practice solution stops at {MAX_PRACTICE_STEPS} steps")
    return state


class CancelRequest(BaseModel):
    """The job to stop, by the id its stream's first event carried."""

    job: str


def _sse(events: Iterator[tuple[str, dict[str, Any]]]) -> Iterator[str]:
    for name, data in events:
        yield f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _problem_of(library: Library, request: LiveRequest) -> tuple[str, str, ExerciseDetail | None]:
    """What the model reads, the id it is filed under, and the exercise if any."""
    if request.item_id is not None:
        exercise = library.catalogue.get(request.item_id)
        if exercise is None:
            raise HTTPException(404, f"no exercise {request.item_id!r} on this machine")
        # The book's source, as a run gives it --- never the screen's rendering.
        return exercise.text, exercise.item_id, _detail(exercise, library)
    if request.problem is None or not request.problem.strip():
        raise HTTPException(422, "no exercise: give an item_id or write the problem")
    return request.problem.strip(), "solver", None


def _stream(
    live: LiveSolver,
    job: Callable[[Solver], dict[str, Any]],
    problem: str,
    exercise: ExerciseDetail | None,
) -> StreamingResponse:
    """The job's events as SSE; the result carries the problem as the page shows it."""
    try:
        events = live.run(job)
    except NotReady as exc:
        raise HTTPException(409, str(exc)) from exc
    except Busy as exc:
        raise HTTPException(429, str(exc)) from exc
    shown = {"exercise": exercise.model_dump(mode="json") if exercise else None, "problem": problem}

    def with_context() -> Iterator[tuple[str, dict[str, Any]]]:
        for name, data in events:
            yield name, ({**data, **shown} if name == "result" else data)

    return StreamingResponse(_sse(with_context()), media_type="text/event-stream")


def _writer_for(
    request: LiveRequest,
    provider_key: str | None,
    paying: Callable[[str], LLMBackend],
    generators: Path | None,
) -> LLMBackend | None:
    """`None` for the solver's own model; another open model while its job runs; the
    paid backend when the reader asked and paid."""
    if request.generator == "default":
        return None
    if request.generator != "commercial":
        found = cluster_backend(generators, request.generator) if generators else None
        if found is None:
            raise HTTPException(409, f"{request.generator} is not running on the cluster")
        return found
    if not provider_key or not provider_key.strip():
        raise HTTPException(422, "the commercial model needs the reader's own API key")
    return paying(provider_key.strip())


def _only_live(library: Library, configured: frozenset[str], key: str | None) -> None:
    mode, reason = library.mode()
    if mode != "live":
        raise HTTPException(409, f"replay: {reason}")
    if not admits(configured, key):
        raise HTTPException(403, "access key missing or not recognised")


def _admitted(
    library: Library, configured: frozenset[str], request: LiveRequest, key: str | None
) -> None:
    """A provider on the reader's own key is open to anyone; every other writer wants the key.

    The access key exists because a question spends a GPU node of a shared cluster;
    one paid for by whoever asks spends nothing of anyone else's.
    """
    if request.generator in OWN_WRITERS and library.own_models is not None:
        mode, reason = library.mode()
        if mode != "live":
            raise HTTPException(409, f"replay: {reason}")
        return
    _only_live(library, configured, key)


def _server_writer(
    library: Library,
    request: LiveRequest,
    paid: str | None,
    paying: Callable[[str], LLMBackend],
) -> LLMBackend | None:
    """A writer of the server's or the cluster's, as before the reader's own models."""
    if library.own_models is not None:
        settings = library.settings
        if request.generator != "default":
            raise HTTPException(409, f"{request.generator} runs on the cluster, not here")
        if isinstance(settings, str) or not settings.endpoint.key_present:
            raise HTTPException(409, "this server has no model of its own: choose one to ask")
    return _writer_for(request, paid, paying, library.generators_dir)


def _readers_models(own: OwnModels, request: LiveRequest, key: str) -> tuple[LLMBackend, ...]:
    """The reader's writer and judge on their provider, both on their key, or why not."""
    provider = own.providers.get(request.generator)
    if provider is None:
        raise HTTPException(409, f"this server does not offer {request.generator}")
    if not key:
        raise HTTPException(422, f"{provider.name} needs the reader's own API key")
    writes = (request.model or provider.suggested[0]).strip()
    judges = (request.judge_model or provider.judge).strip()
    try:
        return provider_backend(provider, writes, key), provider_backend(provider, judges, key)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _models_for(
    library: Library,
    request: LiveRequest,
    paid: str | None,
    paying: Callable[[str], LLMBackend],
) -> tuple[LLMBackend | None, LLMBackend | None]:
    """The writer and the judge for this question; `None` for the solver's own."""
    if request.generator not in OWN_WRITERS:
        return _server_writer(library, request, paid, paying), None
    own = library.own_models
    if own is None:
        raise HTTPException(409, "this server does not take the reader's own models")
    writer, judge = _readers_models(own, request, (paid or "").strip())
    return writer, judge


def _to_node(node: Upstream | None, path: str, request: LiveRequest, paid: str | None) -> Any:
    """The cluster's question, forwarded, on a server that runs the reader's own here."""
    if node is None or request.generator in OWN_WRITERS:
        return None
    return _forward(node, path, request, paid)


def _gate_or_warm_node(
    library: Library, configured: frozenset[str], node: Upstream | None, key: str | None
) -> None:
    """Warm and cancel: gated as before, unless the server takes the reader's own models.

    There anyone may warm the solver (it is built at start anyway) and cancel a job
    (its id is the secret), and an admitted reader also warms the node's solver,
    for the cluster's models; a window that is closed is no error.
    """
    if library.own_models is None:
        _only_live(library, configured, key)
    elif node is not None and admits(configured, key):
        with contextlib.suppress(HTTPException):
            _relayed(node, "/api/live/warm")


def _cancel_anywhere(
    live: LiveSolver, node: Upstream | None, admitted: bool, job: str
) -> dict[str, bool]:
    """Stop the job here, or else on the node, where a cluster model's question runs."""
    if live.cancel(job):
        return {"cancelled": True}
    if node is None or not admitted:
        return {"cancelled": False}
    with contextlib.suppress(HTTPException):
        body = _relayed(node, "/api/live/cancel", {"job": job})
        return {"cancelled": bool(body.get("cancelled"))}
    return {"cancelled": False}


def _live_routes(
    app: FastAPI,
    library: Library,
    live: LiveSolver,
    paying: Callable[[str], LLMBackend],
    upstream: Upstream | None = None,
) -> None:
    """Solve and check against the model, as server-sent events; 409 unless live.

    On a server that takes the reader's own models, those run here, and a question
    for the cluster's (the default, Qwen3, Llama, RQ5's commercial one) goes to the
    node through `upstream` while a window is open.
    """

    configured = hashes(library.environ)  # read once: a malformed value stops the start
    # The cluster's questions, on a server that runs the reader's own models here.
    node = upstream if library.own_models is not None else None

    @app.get("/api/live")
    def live_status() -> LiveStatus:
        return LiveStatus(state=live.state, reason=live.reason)

    access = Header(default=None, alias=ACCESS_HEADER)
    provider = Header(default=None, alias=PROVIDER_HEADER)

    @app.post("/api/live/warm")
    def warm(key: str | None = access) -> LiveStatus:
        """Start building the solver; the page polls `/api/live` until it is ready."""
        _gate_or_warm_node(library, configured, node, key)
        return LiveStatus(state=live.warm(), reason=live.reason)

    @app.post("/api/live/cancel")
    def live_cancel(request: CancelRequest, key: str | None = access) -> dict[str, bool]:
        """Stop the running job; only who started it has its id."""
        _gate_or_warm_node(library, configured, None, key)
        return _cancel_anywhere(live, node, admits(configured, key), request.job)

    @app.post("/api/live/solve")
    def live_solve(
        request: LiveRequest, key: str | None = access, paid: str | None = provider
    ) -> StreamingResponse:
        _admitted(library, configured, request, key)
        _within_limits(request)
        if (forwarded := _to_node(node, "/api/live/solve", request, paid)) is not None:
            return cast(StreamingResponse, forwarded)
        writer, judge = _models_for(library, request, paid, paying)
        problem, item_id, exercise = _problem_of(library, request)
        job = solve_job(
            problem,
            item_id,
            writer,
            methods=methods_wanted(library.root / library.config),
            methods_prompt=library.root / METHODS_PROMPT,
            language=steps_instruction(
                library.root / library.config, library.root / STEPS_LANGUAGE_PROMPT
            ),
            judge=judge,
        )
        return _stream(live, job, problem, exercise)

    @app.post("/api/live/check")
    def live_check(
        request: LiveRequest, key: str | None = access, paid: str | None = provider
    ) -> StreamingResponse:
        _admitted(library, configured, request, key)
        _within_limits(request)
        if (forwarded := _to_node(node, "/api/live/check", request, paid)) is not None:
            return cast(StreamingResponse, forwarded)
        writer, judge = _models_for(library, request, paid, paying)
        problem, item_id, exercise = _problem_of(library, request)
        steps = split_steps(request.solution or "")
        if not steps:
            raise HTTPException(422, "no step to check: write one step per line")
        return _stream(live, check_job(problem, steps, item_id, writer, judge), problem, exercise)

    @app.post("/api/live/practice")
    def live_practice(
        request: LiveRequest, key: str | None = access, paid: str | None = provider
    ) -> StreamingResponse:
        """One step of the student's, checked as it is written (`checker.add_step`)."""
        _admitted(library, configured, request, key)
        _within_limits(request)
        if request.step is None or not request.step.strip():
            raise HTTPException(422, "an empty step is not a step")
        state = _practice_state(request)
        if (forwarded := _to_node(node, "/api/live/practice", request, paid)) is not None:
            return cast(StreamingResponse, forwarded)
        writer, judge = _models_for(library, request, paid, paying)
        problem, item_id, exercise = _problem_of(library, request)
        job = practice_job(problem, request.step, state, item_id, writer, judge)
        return _stream(live, job, problem, exercise)


class Credit(BaseModel):
    """What the provider says about the reader's key, in USD; `None` where it says nothing."""

    #: The key's own spending limit, and what is left of it.
    limit: float | None
    limit_remaining: float | None
    #: What the key has spent, in all and today.
    usage: float | None
    usage_daily: float | None
    #: The account's credit left, when the key may read it.
    balance: float | None


class ProviderModel(BaseModel):
    id: str
    name: str
    #: USD per million tokens, in and out; `None` where the provider gives no price.
    prompt: float | None
    completion: float | None


def _own_model_routes(app: FastAPI, own: OwnModels, fetch: Fetch | None) -> None:
    """What the page needs to choose a model and keep its spending in sight."""
    catalogs = {
        name: ModelCatalog(p, fetch) if fetch is not None else ModelCatalog(p)
        for name, p in own.providers.items()
    }
    provider = Header(default=None, alias=PROVIDER_HEADER)

    def offered(name: str) -> Provider:
        found = own.providers.get(name)
        if found is None:
            raise HTTPException(404, f"no provider {name!r} on this server")
        return found

    @app.post("/api/providers/{name}/credit")
    def provider_credit(name: str, paid: str | None = provider) -> Credit:
        """The reader's credit, read with their key for this request and then dropped.

        A POST, so the key travels in a header and never in a URL a log would keep.
        """
        chosen = offered(name)
        if not chosen.credit:
            raise HTTPException(404, f"{name} does not report what is left on a key")
        key = (paid or "").strip()
        if not key:
            raise HTTPException(422, f"no {name} key")
        try:
            shown = credit(chosen, key, fetch) if fetch is not None else credit(chosen, key)
            return Credit(**shown)
        except BackendError as exc:
            raise HTTPException(502, f"{name}: {exc}") from exc

    @app.get("/api/providers/{name}/models")
    def provider_models(name: str) -> list[ProviderModel]:
        offered(name)
        return [ProviderModel(**m) for m in catalogs[name].models()]


def _forward(
    upstream: Upstream, path: str, request: LiveRequest, paid: str | None
) -> StreamingResponse:
    """A live job on the node, its stream passed back as it comes; its refusals as refusals.

    The reader's own key for the commercial model travels on to the node, which
    is the only place it is used; this server never keeps it.
    """
    extra = {PROVIDER_HEADER: paid} if paid else None
    try:
        status, detail, chunks = upstream.stream(path, request.model_dump(exclude_none=True), extra)
    except Unreachable as exc:
        raise HTTPException(409, f"replay: no live window: {exc}") from exc
    if status != 200:
        raise HTTPException(status, detail)
    return StreamingResponse(chunks, media_type="text/event-stream")


def _relayed(upstream: Upstream, path: str, body: Mapping[str, Any] | None = None) -> Any:
    """A short POST to the node: its JSON, or its refusal as this server's."""
    try:
        status, answer = upstream.post_json(path, body)
    except Unreachable as exc:
        raise HTTPException(409, f"replay: no live window: {exc}") from exc
    if status != 200:
        raise HTTPException(status, answer.get("detail") if isinstance(answer, dict) else None)
    return answer


def _relay_routes(app: FastAPI, library: Library, upstream: Upstream) -> None:
    """The live routes, forwarded to the node's API after the reader's key is checked."""
    configured = hashes(library.environ)
    access = Header(default=None, alias=ACCESS_HEADER)
    provider = Header(default=None, alias=PROVIDER_HEADER)

    def admitted(key: str | None) -> None:
        if not admits(configured, key):
            raise HTTPException(403, "access key missing or not recognised")

    @app.get("/api/live")
    def live_status() -> LiveStatus:
        try:
            return LiveStatus(**upstream.live_status())
        except Unreachable as exc:
            return LiveStatus(state="failed", reason=f"no live window: {exc}")

    @app.post("/api/live/warm")
    def warm(key: str | None = access) -> LiveStatus:
        admitted(key)
        return LiveStatus(**_relayed(upstream, "/api/live/warm"))

    @app.post("/api/live/solve")
    def relay_solve(
        request: LiveRequest, key: str | None = access, paid: str | None = provider
    ) -> StreamingResponse:
        admitted(key)
        _within_limits(request)
        return _forward(upstream, "/api/live/solve", request, paid)

    @app.post("/api/live/check")
    def relay_check(
        request: LiveRequest, key: str | None = access, paid: str | None = provider
    ) -> StreamingResponse:
        admitted(key)
        _within_limits(request)
        return _forward(upstream, "/api/live/check", request, paid)

    @app.post("/api/live/practice")
    def relay_practice(
        request: LiveRequest, key: str | None = access, paid: str | None = provider
    ) -> StreamingResponse:
        admitted(key)
        _within_limits(request)
        return _forward(upstream, "/api/live/practice", request, paid)

    @app.post("/api/live/cancel")
    def relay_cancel(request: CancelRequest, key: str | None = access) -> dict[str, bool]:
        admitted(key)
        body = _relayed(upstream, "/api/live/cancel", {"job": request.job})
        return {"cancelled": bool(body.get("cancelled"))}
