"""The solver against a real model: built once, one job at a time, every call reported.

**Built once, in the background.** `build.build_solver` encodes both books and
builds the index --- minutes the first time --- so it runs on a thread when the
page first asks, and the page reads its state instead of waiting on a request.
A build that fails says why, in the sentence `build_solver` returns.

**One job at a time.** There is one model behind the app and one listener per
solver (`Solver.listen`), so a second request while one runs is refused with a
reason rather than queued behind it: a student waiting minutes for someone
else's solution would read the page as broken.

**Nothing new is decided here.** Solving is `Solver.solve` (RQ2's loop, the judge
on every attempt), checking is `Solver.check` (phase B, the CAS, the judge, the
student's steps never rewritten). This module only turns their views into the
shape the page already draws for a recorded run, so live and replay are read
with the same components and the same rules. Nothing is written to disk.

**What the model receives is what a run receives.** For a course exercise that
is the book's LaTeX as `load_problem_text` returns it, never the screen's
rendering of it.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue
from typing import Any, Literal, cast

from linalg_rag.protocols import LLMBackend
from linalg_solver.build import Solver
from linalg_solver.checker import CheckOutcome, Practice, PracticeState
from linalg_solver.excerpts import Excerpt, retrieved
from linalg_solver.progress import Cancelled, ModelCall
from linalg_solver.solver import solve_problem
from linalg_solver.trajectory import STOP_LABEL, AttemptView, RunView

__all__ = ["BuildState", "LiveSolver", "check_record", "solve_record"]

BuildState = Literal["idle", "building", "ready", "failed"]


def _attempt(
    view: AttemptView, *, stop_reason: str, excerpts: Mapping[str, Excerpt]
) -> dict[str, Any]:
    """One attempt, in the shape `runs.ItemAttempt` gives a recorded one.

    Plus `excerpts`: the text of what the search retrieved, for display only.
    """
    search = view.search
    return {
        "index": view.index,
        "returned": view.returned,
        "steps": [s.model_dump(mode="json") for s in view.steps],
        "sympy": view.sympy.model_dump(mode="json"),
        "judge": view.judge.model_dump(mode="json"),
        "rewritten_from": view.rewritten_from,
        "reformalised": list(view.reformalised),
        "queries": list(search.queries) if search is not None else [],
        "notes": list(view.notes),
        "context_chunk_ids": list(search.chunk_ids) if search is not None else [],
        "excerpts": retrieved(search.chunk_ids, excerpts) if search is not None else [],
        "stop_reason": stop_reason,
        "error": None,
    }


def solve_record(
    view: RunView, item_id: str, excerpts: Mapping[str, Excerpt] | None = None
) -> dict[str, Any]:
    """A live loop's trajectory as a record: the stop reason on the attempt it ended.

    `excerpts` is the solver's (`Solver.excerpts`); without it the record names the
    chunks and shows none of their text.
    """
    last = len(view.attempts) - 1
    return {
        "item_id": item_id,
        "stratum": "",
        "topic": "",
        "attempts": [
            _attempt(
                a,
                stop_reason=view.stop_reason.value if i == last else "",
                excerpts=excerpts or {},
            )
            for i, a in enumerate(view.attempts)
        ],
        "stop_label": STOP_LABEL[view.stop_reason],
        "failure": view.failure,
    }


def check_record(outcome: CheckOutcome | Practice, item_id: str) -> dict[str, Any]:
    """A checked solution as a record of one attempt: the student's, never rewritten."""
    return {
        "item_id": item_id,
        "stratum": "",
        "topic": "",
        "attempts": [
            {
                "index": 0,
                "returned": True,
                "steps": [s.model_dump(mode="json") for s in outcome.steps],
                "sympy": outcome.sympy.model_dump(mode="json"),
                "judge": outcome.judge.model_dump(mode="json"),
                "rewritten_from": None,
                "reformalised": [],
                "queries": [],
                "notes": [],
                "context_chunk_ids": [],
                "excerpts": [],
                "stop_reason": "",
                "error": None,
            }
        ],
        "emission": dict(outcome.emission),
    }


class Busy(Exception):
    """The model is already working on someone's request."""


class NotReady(Exception):
    """The solver is not built yet, or its build failed; the message says which."""


@dataclass
class LiveSolver:
    """The one solver this server holds, and whether it is free."""

    builder: Callable[[], Solver | str]
    state: BuildState = "idle"
    reason: str | None = None
    solver: Solver | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _working: threading.Lock = field(default_factory=threading.Lock)
    #: The job running: its id (known only to who started it), its stop, its start.
    _job: str | None = None
    _stop: threading.Event | None = None
    _since: float = 0.0

    def warm(self) -> BuildState:
        """Start the build if nothing has started it; return the state either way."""
        with self._lock:
            if self.state in ("idle", "failed"):
                self.state, self.reason = "building", None
                threading.Thread(target=self._build, daemon=True).start()
            return self.state

    def _build(self) -> None:
        try:
            built = self.builder()
        except Exception as exc:  # a build that raises is a build that failed, said once
            built = f"{type(exc).__name__}: {exc}"
        with self._lock:
            if isinstance(built, str):
                self.state, self.reason = "failed", built
            else:
                self.state, self.solver = "ready", built

    def run(self, job: Callable[[Solver], dict[str, Any]]) -> Iterator[tuple[str, dict[str, Any]]]:
        """Run `job` on the solver, yielding `("call", …)` per model call, then `("result", …)`.

        A job may also report its own progress (`solver.progress`): `("plan", …)` and
        `("method", …)` when it solves a question by several methods.

        A failure yields `("error", {"message": …})`: the loop's first pass can
        fail (the harness lets it propagate), and the page must say so.

        Not itself a generator: "not ready" and "busy" are raised here, before a
        response has started, so the API can still answer them with a status code.
        """
        if self.solver is None:
            raise NotReady(self.reason or f"the solver is {self.state}")
        if not self._working.acquire(blocking=False):
            running = int(time.monotonic() - self._since)
            raise Busy(
                f"the model is working on another question (for {running} s); try again shortly"
            )
        solver = self.solver
        events: Queue[tuple[str, dict[str, Any]] | None] = Queue()
        stop = threading.Event()
        self._job, self._stop, self._since = secrets.token_urlsafe(12), stop, time.monotonic()
        for backend in solver.observed:
            backend.stopped = stop
        # The first event: the id the page needs to stop this job, and nobody else has.
        events.put(("job", {"id": self._job}))

        def listen(call: ModelCall) -> None:
            events.put(("call", call.model_dump(mode="json")))

        def work() -> None:
            try:
                solver.listen(listen)
                solver.progress = lambda name, data: events.put((name, data))
                events.put(("result", job(solver)))
            except Cancelled:
                events.put(("cancelled", {"message": "stopped by the reader"}))
            except Exception as exc:
                events.put(("error", {"message": f"{type(exc).__name__}: {exc}"}))
            finally:
                solver.listen(None)
                solver.progress = None
                for backend in solver.observed:
                    backend.stopped = None
                self._job = self._stop = None
                events.put(None)
                self._working.release()

        threading.Thread(target=work, daemon=True).start()
        return _drain(events, stop)

    def cancel(self, job: str) -> bool:
        """Stop the job `job`, if it is the one running; the call under way finishes first."""
        if self._job is None or self._stop is None or not secrets.compare_digest(job, self._job):
            return False
        self._stop.set()
        return True


def _drain(
    events: Queue[tuple[str, dict[str, Any]] | None], stop: threading.Event
) -> Iterator[tuple[str, dict[str, Any]]]:
    """The job's events; a reader who goes away (the stream is closed) stops the job."""
    finished = False
    try:
        while (event := events.get()) is not None:
            yield event
        finished = True
    finally:
        if not finished:
            stop.set()


@contextmanager
def generating_with(solver: Solver, backend: LLMBackend) -> Iterator[None]:
    """For one job, `backend` writes and searches in place of the solver's own model.

    The generator, the search turn and the verify turn all speak through the
    first observed backend (`build.build_solver`), so swapping what it forwards to
    swaps the writer everywhere while the judge, which has its own, stays. One
    job runs at a time (`LiveSolver.run`), and the model is put back even when the
    job fails, so a question can never leave the next one with someone's key.
    """
    generation = solver.observed[0]
    saved = (generation.inner, generation.model_id, generation.model_version)
    generation.inner = backend
    generation.model_id, generation.model_version = backend.model_id, backend.model_version
    try:
        yield
    finally:
        generation.inner, generation.model_id, generation.model_version = saved


@contextmanager
def judging_with(solver: Solver, backend: LLMBackend) -> Iterator[None]:
    """For one job, `backend` judges in place of the solver's own judge.

    The reader's own models (`own_models.py`) name the judge too. The judge speaks
    through the second observed backend, so the page still sees its calls; it is
    put back even when the job fails, as the writer is.
    """
    judging = solver.observed[1]
    saved = (judging.inner, judging.model_id, judging.model_version)
    judging.inner = backend
    judging.model_id, judging.model_version = backend.model_id, backend.model_version
    try:
        yield
    finally:
        judging.inner, judging.model_id, judging.model_version = saved


@contextmanager
def _writer(
    generator: LLMBackend | None, solver: Solver, judge: LLMBackend | None = None
) -> Iterator[None]:
    """The job's writer and judge, each the solver's own unless one is given."""
    with ExitStack() as stack:
        if generator is not None:
            stack.enter_context(generating_with(solver, generator))
        if judge is not None:
            stack.enter_context(judging_with(solver, judge))
        yield


def solve_job(
    problem: str,
    item_id: str,
    generator: LLMBackend | None = None,
    *,
    methods: int = 1,
    methods_prompt: Path | None = None,
    language: str = "",
    judge: LLMBackend | None = None,
) -> Callable[[Solver], dict[str, Any]]:
    """One question, solved once --- or by `methods` different roads (`methods.py`).

    `language` is an instruction appended to what the writer reads (`language.py`);
    the judge reads `problem` as it is. Empty, the job is the thesis's arm.
    """

    def job(solver: Solver) -> dict[str, Any]:
        with _writer(generator, solver, judge):
            if methods <= 1 or methods_prompt is None:
                view = written_by(solver, problem, language).view
                return {"record": solve_record(view, item_id, solver.excerpts)}
            from linalg_solver.methods import solve_methods  # it builds on this module

            return solve_methods(
                solver,
                problem,
                item_id,
                methods=methods,
                prompt_path=methods_prompt,
                language=language,
            )

    return job


def written_by(solver: Solver, problem: str, language: str = "", extra: str = "") -> Any:
    """One solve: the loop reads `problem`, then `extra` and `language`; the judge, `problem`."""
    if not language and not extra:
        return solver.solve(problem)  # the thesis's arm, untouched
    asked = "\n\n".join(part for part in (problem, extra, language) if part)
    with searching_for(solver, problem):
        return solve_problem(
            asked,
            loop=solver.loop,
            judge=solver.judge,
            measurer=solver.measurer,
            judged_problem=problem,
        )


class _SearchesFor:
    """A searcher that is always handed `problem`, whatever the loop passes it."""

    def __init__(self, inner: Any, problem: str) -> None:
        self.inner, self.problem = inner, problem

    def gather(self, _asked: str, **kwargs: Any) -> Any:
        return self.inner.gather(self.problem, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


@contextmanager
def searching_for(solver: Solver, problem: str) -> Iterator[None]:
    """For one solve, the book is searched for `problem` alone.

    The loop hands its searcher the text it was given, so an instruction appended
    to the problem (a second method, the language of the steps) would become part
    of the search: the excerpts would follow the instruction's words, not the
    exercise's. Only the writer is meant to read it.
    """
    loop = solver.loop
    inner = getattr(loop, "searcher", None)
    if inner is None:
        yield
        return
    loop.searcher = cast(Any, _SearchesFor(inner, problem))  # the loop only calls gather
    try:
        yield
    finally:
        loop.searcher = inner


def check_job(
    problem: str,
    steps: Sequence[str],
    item_id: str,
    generator: LLMBackend | None = None,
    judge: LLMBackend | None = None,
) -> Callable[[Solver], dict[str, Any]]:
    def job(solver: Solver) -> dict[str, Any]:
        with _writer(generator, solver, judge):
            return {"record": check_record(solver.check(problem, steps), item_id)}

    return job


def practice_job(
    problem: str,
    statement: str,
    state: PracticeState | None,
    item_id: str,
    generator: LLMBackend | None = None,
    judge: LLMBackend | None = None,
) -> Callable[[Solver], dict[str, Any]]:
    """One more step of the student's: the record so far, and the state for the next one."""

    def job(solver: Solver) -> dict[str, Any]:
        with _writer(generator, solver, judge):
            practice = solver.practise(problem, statement, state)
        kept = PracticeState(solution=practice.solution, verdicts=practice.verdicts)
        return {"record": check_record(practice, item_id), "state": kept.model_dump(mode="json")}

    return job
