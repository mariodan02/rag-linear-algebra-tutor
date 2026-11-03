"""RQ2's agentic arm: the verify-and-regenerate loop over the GAL set (D114, D117, D118).

    # The probe, which fixes the two caps on cost alone (D117). Not reportable.
    python scripts/rq2_agentic.py --probe --limit 10 --max-regenerations 3 --max-searches 3

    # The run, once the caps are in the config.
    python scripts/rq2_agentic.py --config experiments/rq2_agentic/config.yaml

**What it runs.** For each item, `VerifyRegenerateLoop`: a search turn where the
model decides whether to read the book, a solution, the CAS on every step, and
repairs until nothing triggers or the cap is reached. Every attempt is then
scored --- the CAS rows from the verdicts the loop acted on (D118 §5), the judge
on every attempt (D117) --- so one run answers the question for every lower cap.

**What it does not run: the control.** RQ2's control arm is
`experiments/rq2_agentic/control.yaml`, run by `scripts/rq1_downstream.py` at the
D100 cell and at this arm's commit (D117). This script refuses a config without
`extras.agent_loop`, and that one refuses a config with it, so neither can run the
other's arm under the wrong name.

**Everything refusable is refused before the index is built**, which loads the
embedder and takes minutes: an unfixed cap, a probe without its limit, a config
describing a loop this code does not implement.

**The two modes.** `--probe` takes its caps from the command line and requires
`--limit`: it exists to measure cost per item, and its output says it is not
reportable. The run takes its caps from the config only, and refuses while they
read `TODO_AFTER_PROBE` --- a number chosen at the command line of a scored run
would be a parameter no config records.

**Corpus text never reaches a file** (rule 3): chunk ids, queries and counts do.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from pydantic import Field  # noqa: E402

from linalg_rag.agent.loop import (  # noqa: E402
    DEFAULT_LOOP_NOTES,
    Attempt,
    LoopRules,
    LoopRun,
    VerifyRegenerateLoop,
    load_loop_notes,
)
from linalg_rag.agent.search import SearchTurn  # noqa: E402
from linalg_rag.agent.verify_turn import VerifyTurn  # noqa: E402
from linalg_rag.config import load_experiment_config  # noqa: E402
from linalg_rag.evaluation.aggregation import CorrectnessRecord, aggregate_correctness  # noqa: E402
from linalg_rag.evaluation.benchmarks import failed_generation_spend  # noqa: E402
from linalg_rag.evaluation.gal_evalset import load_gal_items  # noqa: E402
from linalg_rag.evaluation.gal_harness import (  # noqa: E402
    GAL_CLAIM_COLUMNS,
    GAL_RESULT_COLUMNS,
    GAL_STEP_COLUMNS,
    GalClaimRow,
    GalResult,
    GalStepRow,
    ItemOutputs,
    collate_verdicts,
    load_problem_text,
    not_scored,
    score_solution,
    summarise_gal,
)
from linalg_rag.generation.prompted import load_prompt  # noqa: E402
from linalg_rag.manifest import ResultsWriter, build_run_manifest  # noqa: E402
from linalg_rag.protocols import GenerationParams  # noqa: E402
from linalg_rag.retrieval.tool_face import TOOL_NAME  # noqa: E402
from linalg_rag.safety import assert_not_versioned  # noqa: E402
from linalg_rag.seeding import SeedState  # noqa: E402
from linalg_rag.types import (  # noqa: E402
    EvaluationItem,
    FrozenModel,
    Solution,
    VerificationOutcome,
    VerificationResult,
    worst_outcome,
)

DEFAULT_CONFIG = Path("experiments/rq2_agentic/config.yaml")
DEFAULT_SEARCH_PROMPT = Path("prompts/agent/search_turn.yaml")
DEFAULT_VERIFY_PROMPT = Path("prompts/agent/verify_turn.yaml")

#: The three numbers of the D100 cell, read from `extras.retrieval_tool`.
_CELL_KEYS = frozenset({"size", "k", "context_characters"})


def _load_script(name: str) -> Any:
    """A sibling script, imported by path for the code it already has (index, trio)."""
    path = _ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--items", type=Path, default=Path("eval_sets/gal/items.yaml"))
    parser.add_argument("--content-root", type=Path, default=Path("eval_sets/gal"))
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument("--notes", type=Path, default=DEFAULT_LOOP_NOTES)
    parser.add_argument("--search-prompt", type=Path, default=DEFAULT_SEARCH_PROMPT)
    parser.add_argument("--verify-prompt", type=Path, default=DEFAULT_VERIFY_PROMPT)
    parser.add_argument("--limit", type=int, default=None, help="score only the first N items")
    parser.add_argument(
        "--probe",
        action="store_true",
        help="measure cost per item with caps from the command line; NOT reportable (D117)",
    )
    parser.add_argument("--max-regenerations", type=int, default=None, help="probe only")
    parser.add_argument("--max-searches", type=int, default=None, help="probe only, per pass")
    parser.add_argument(
        "--check",
        action="store_true",
        help="run every refusal and exit: the job calls this before loading the model",
    )
    return parser


# ---------------------------------------------------------------------------
# Refusals: all of them before the index is built
# ---------------------------------------------------------------------------


def refuse_config(config: Any) -> str | None:
    """What is missing from the config for this arm to run at all, or `None`."""
    if "agent_loop" not in config.extras:
        return (
            f"{config.experiment_id} declares no `extras.agent_loop`. This script runs RQ2's "
            "agentic arm; the single-pass control runs with scripts/rq1_downstream.py (D117)."
        )
    for stage in ("retriever", "embedding_model", "agent", "verifier", "validator"):
        if getattr(config, stage) is None:
            return f"{config.experiment_id} configures no {stage}; the loop needs all five."
    cell = config.extras.get("retrieval_tool")
    if not isinstance(cell, Mapping) or set(cell) != _CELL_KEYS:
        return (
            f"`extras.retrieval_tool` must name exactly {sorted(_CELL_KEYS)} (the D100 cell), "
            f"got {cell!r}"
        )
    return None


def resolve_caps(config: Any, args: argparse.Namespace) -> tuple[int, int] | str:
    """`(max_regenerations, max_searches)` for this invocation, or why there are none.

    The rules in `extras.agent_loop` are checked against the code first, in both
    modes: a probe of a loop the config does not describe measures nothing.
    """
    try:
        rules = LoopRules.from_extras(config.extras, search_tool=TOOL_NAME)
    except ValueError as exc:
        return str(exc)
    given = (args.max_regenerations, args.max_searches)
    if args.probe:
        if args.limit is None:
            return "--probe needs --limit: a probe measures cost on a few items, not a run."
        if None in given:
            return "--probe needs both --max-regenerations and --max-searches."
        if min(given) < 0:
            return "the caps must be non-negative."
        return (args.max_regenerations, args.max_searches)
    if given != (None, None):
        return (
            "a scored run takes its caps from the config only. A cap given on the command "
            "line is a parameter no config records, and the result could not be re-run "
            "from its manifest (D117). Use --probe to measure, then write the caps in."
        )
    if rules.max_regenerations is None or rules.max_searches is None:
        return (
            "the caps in `extras.agent_loop` still read TODO_AFTER_PROBE. Run the probe "
            "(--probe --limit N ...), fix them on cost alone, and record them (D117)."
        )
    return (rules.max_regenerations, rules.max_searches)


def checkpoint_path(
    output_root: Path,
    experiment_id: str,
    config_hash: str,
    *,
    max_regenerations: int,
    max_searches: int,
    probe: bool,
) -> Path:
    """Where one condition's per-item checkpoint lives (D64).

    The caps are in the name because in a probe they are flags, and two probes at
    different caps hash identically; `probe` is in it so a scored run can never
    resume a probe's items and report them as its own.
    """
    name = (
        f".checkpoint-{config_hash[:16]}.regen{max_regenerations}.search{max_searches}"
        + (".probe" if probe else "")
        + ".jsonl"
    )
    return output_root / "rq2_agentic" / experiment_id / name


# ---------------------------------------------------------------------------
# One item, scored attempt by attempt
# ---------------------------------------------------------------------------


class AttemptRow(FrozenModel):
    """One attempt of one item, as `attempts_rq2.csv` carries it.

    Cumulative cost is what the system capped at this attempt would have spent;
    `pass_*` is what this pass alone cost. `stop_reason` is set on the item's
    last attempt only.
    """

    item_id: str
    stratum: str
    attempt: int = Field(ge=0)
    is_last: bool
    stop_reason: str = ""
    failure: str = ""
    rewritten_from: int | None = None
    reformalised_steps: str = ""
    n_notes: int = 0
    coverage: float | None = None
    pass_latency_ms: float | None = None
    pass_prompt_tokens: int | None = None
    pass_completion_tokens: int | None = None
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    searches: int = 0
    queries: str = ""
    malformed_actions: int = 0
    search_stopped_by: str = ""
    context_characters: int = 0
    context_chunks: int = 0
    dropped: int = 0
    duplicates: int = 0
    #: Who chose what the CAS checked: `every_pass_by_loop` or `agent_chosen` (D120).
    verification: str = ""
    #: Only where the agent chooses: what it chose in this pass (0-based), how
    #: its turn ended, and whether its reply was an action at all.
    chosen_steps: str = ""
    verify_stopped_by: str = ""
    verify_malformed: int = 0
    #: Steps the agent never chose in this solution, checked afterwards by the
    #: runner for the score only; how many of them the CAS refuted --- errors
    #: the agent did not look at --- and what measuring them cost. That cost is
    #: the measurement's, never the system's, and is kept out of `latency_ms`
    #: and the token columns above.
    measured_steps: str = ""
    measured_refuted: int = 0
    measurement_prompt_tokens: int | None = None
    measurement_completion_tokens: int | None = None


ATTEMPT_COLUMNS: tuple[str, ...] = tuple(AttemptRow.model_fields)


class ScoredItem(FrozenModel):
    """Everything one item produced: a row and the harness outputs per attempt."""

    item_id: str
    attempts: tuple[AttemptRow, ...]
    results: tuple[GalResult, ...]
    records: tuple[tuple[CorrectnessRecord, ...], ...]
    claims: tuple[tuple[GalClaimRow, ...], ...]
    steps: tuple[tuple[GalStepRow, ...], ...]
    #: What the loop said to the model and searched for, per attempt, for audit:
    #: notes, queries and chunk ids --- no corpus text.
    trajectory: tuple[dict[str, Any], ...] = ()
    #: Per attempt, the steps the runner formalised and checked because the
    #: agent had not chosen them. Empty where the loop verifies every step.
    measured: tuple[tuple[int, ...], ...] = ()
    failed_prompt_tokens: int | None = None
    failed_completion_tokens: int | None = None


def _row(item: EvaluationItem, attempt: Attempt, run: LoopRun) -> AttemptRow:
    search = attempt.search
    last = attempt.index == run.final.index
    return AttemptRow(
        item_id=item.item_id,
        stratum=item.stratum.value if item.stratum is not None else "",
        attempt=attempt.index,
        is_last=last,
        stop_reason=run.stop_reason.value if last else "",
        failure=(run.failure or "") if last else "",
        rewritten_from=attempt.rewritten_from,
        reformalised_steps=",".join(str(i) for i in attempt.reformalised_steps),
        n_notes=len(attempt.notes),
        coverage=attempt.coverage,
        pass_latency_ms=attempt.pass_latency_ms,
        pass_prompt_tokens=attempt.pass_prompt_tokens,
        pass_completion_tokens=attempt.pass_completion_tokens,
        latency_ms=attempt.solution.latency_ms,
        prompt_tokens=attempt.solution.prompt_tokens,
        completion_tokens=attempt.solution.completion_tokens,
        searches=search.searches if search else 0,
        queries=" | ".join(search.queries) if search else "",
        malformed_actions=search.malformed_actions if search else 0,
        search_stopped_by=search.stopped_by if search else "",
        context_characters=search.context_characters if search else 0,
        context_chunks=len(attempt.context_chunk_ids),
        dropped=search.dropped if search else 0,
        duplicates=search.duplicates if search else 0,
        verification="agent_chosen" if attempt.verify is not None else "every_pass_by_loop",
        chosen_steps=",".join(str(i) for i in attempt.verify.chosen) if attempt.verify else "",
        verify_stopped_by=attempt.verify.stopped_by if attempt.verify else "",
        verify_malformed=attempt.verify.malformed_actions if attempt.verify else 0,
    )


class Measurer:
    """Completes the measurement for the steps the agent did not choose (D120).

    In the arm where the agent chooses, a step it did not pick never reaches the
    CAS inside the loop, and a score read from the loop's verdicts alone would
    describe only the steps the agent wanted checked. So each such step is
    formalised (phase B, the same prompt and rules) and checked here, after the
    loop and without the model ever seeing the verdict. One per item: a step
    unchanged from one attempt to the next is measured once and reused, so two
    attempts cannot disagree about it through a second reading.
    """

    def __init__(self, generator: Any, verifier: Any) -> None:
        self.generator = generator
        self.verifier = verifier
        self._cache: dict[tuple[str, ...], tuple[Any, tuple[VerificationResult, ...]]] = {}

    def complete(
        self, attempt: Attempt
    ) -> tuple[Solution, dict[int, tuple[VerificationResult, ...]], tuple[int, ...], Any]:
        """The attempt with every step formalised, its verdicts, the measured steps, the spend."""
        solution = attempt.solution
        verdicts = {i: tuple(v) for i, v in attempt.verdicts.items()}
        measured = attempt.unexamined_steps
        if not measured:
            return solution, verdicts, (), (0, 0)
        statements = [step.statement for step in solution.steps]

        def key(index: int) -> tuple[str, ...]:
            # The step and everything before it: phase B reads the earlier steps.
            return tuple(statements[: index + 1])

        missing = [i for i in measured if key(i) not in self._cache]
        spent: Any = (0, 0)
        if missing:
            formalised = self.generator.formalise_steps(solution, missing)
            spent = (formalised.prompt_tokens, formalised.completion_tokens)
            for index in missing:
                step = formalised.steps[index]
                checked = tuple(self.verifier.verify_step(step)) if step.claims else ()
                self._cache[key(index)] = (step.claims, checked)
        steps = []
        for step in solution.steps:
            if step.step_index in measured:
                claims, checked = self._cache[key(step.step_index)]
                steps.append(step.model_copy(update={"claims": claims}))
                if claims:
                    verdicts[step.step_index] = checked
            else:
                steps.append(step)
        return solution.model_copy(update={"steps": tuple(steps)}), verdicts, measured, spent


def score_run(
    item: EvaluationItem,
    run: LoopRun,
    problem: str,
    verifier_impl: str,
    validator: Any,
    measurer: Measurer | None = None,
) -> ScoredItem:
    """Score every attempt on the verdicts the loop acted on, and the judge's reading.

    Where the agent chooses what is verified, `measurer` first completes each
    attempt with the steps it did not choose, so that the CAS rows cover every
    step in both agentic arms (D120).
    """
    outputs: list[ItemOutputs] = []
    rows: list[AttemptRow] = []
    measured_per_attempt: list[tuple[int, ...]] = []
    for attempt in run.attempts:
        solution, verdicts = attempt.solution, {i: tuple(v) for i, v in attempt.verdicts.items()}
        measured: tuple[int, ...] = ()
        spent: Any = (None, None)
        if measurer is not None:
            solution, verdicts, measured, spent = measurer.complete(attempt)
        outputs.append(
            score_solution(
                item,
                solution,
                collate_verdicts(solution, verdicts, verifier_impl=verifier_impl),
                validator,
                problem=problem,
            )
        )
        refuted = sum(
            1
            for i in measured
            if verdicts.get(i)
            and worst_outcome([v.outcome for v in verdicts[i]]) is VerificationOutcome.REFUTED
        )
        rows.append(
            _row(item, attempt, run).model_copy(
                update={
                    "measured_steps": ",".join(str(i) for i in measured),
                    "measured_refuted": refuted,
                    "measurement_prompt_tokens": spent[0],
                    "measurement_completion_tokens": spent[1],
                }
            )
        )
        measured_per_attempt.append(measured)
    return ScoredItem(
        item_id=item.item_id,
        attempts=tuple(rows),
        measured=tuple(measured_per_attempt),
        results=tuple(o[0] for o in outputs),
        records=tuple(tuple(o[1]) for o in outputs),
        claims=tuple(tuple(o[2]) for o in outputs),
        steps=tuple(tuple(o[3]) for o in outputs),
        trajectory=tuple(
            {
                "attempt": attempt.index,
                "notes": list(attempt.notes),
                "queries": list(attempt.search.queries) if attempt.search else [],
                "context_chunk_ids": list(attempt.context_chunk_ids),
                "reformalised_steps": list(attempt.reformalised_steps),
                "rewritten_from": attempt.rewritten_from,
                "verify_chosen": list(attempt.verify.chosen) if attempt.verify else None,
                "unexamined_steps": list(attempt.unexamined_steps),
            }
            for attempt in run.attempts
        ),
        failed_prompt_tokens=run.failed_prompt_tokens,
        failed_completion_tokens=run.failed_completion_tokens,
    )


def unscored(item: EvaluationItem, reason: str, exc: BaseException | None = None) -> ScoredItem:
    """An item with no solution at all, recorded as the control arm records it."""
    spend = failed_generation_spend(exc) if exc is not None else (None, None, None)
    result, records, claims, steps = not_scored(item, reason, spend)
    row = AttemptRow(
        item_id=item.item_id,
        stratum=item.stratum.value if item.stratum is not None else "",
        attempt=0,
        is_last=True,
        stop_reason="not_scored",
        failure=reason,
        prompt_tokens=spend[0],
        completion_tokens=spend[1],
        latency_ms=spend[2],
    )
    return ScoredItem(
        item_id=item.item_id,
        attempts=(row,),
        results=(result,),
        records=(tuple(records),),
        claims=(tuple(claims),),
        steps=(tuple(steps),),
    )


def records_at_cap(items: Sequence[ScoredItem], cap: int) -> list[CorrectnessRecord]:
    """Every item's records as a run capped at `cap` would have produced them (D117).

    Attempt ``min(cap, last)``: the loop's stopping depends only on its own
    trajectory, so the attempt it had reached at `cap` is exactly what a run with
    that cap returns --- and an item that stopped earlier stays where it stopped.
    """
    if cap < 0:
        raise ValueError(f"a cap is a number of regenerations, got {cap}")
    return [record for item in items for record in item.records[min(cap, len(item.records) - 1)]]


def correctness_by_cap(items: Sequence[ScoredItem], max_cap: int) -> dict[str, Any]:
    """The correctness table at every cap from 0 to `max_cap`, from one pass (D117)."""
    table: dict[str, Any] = {}
    for cap in range(max_cap + 1):
        records = records_at_cap(items, cap)
        table[str(cap)] = aggregate_correctness(records).as_rows() if records else None
    return table


# ---------------------------------------------------------------------------
# Checkpoint and outputs
# ---------------------------------------------------------------------------


def read_checkpoint(path: Path) -> dict[str, ScoredItem]:
    if not path.is_file():
        return {}
    done: dict[str, ScoredItem] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = ScoredItem.model_validate(json.loads(line))
            done[item.item_id] = item
    return done


def write_outputs(
    writer: ResultsWriter, items: Sequence[ScoredItem], scope: Mapping[str, Any], max_cap: int
) -> None:
    def flat(field: str, columns: Sequence[str]) -> list[dict[str, Any]]:
        # `measured`: the runner checked this step because the agent had not
        # chosen it (D120). Always false where the loop verifies every step.
        return [
            {
                "attempt": index,
                "measured": bool(item.measured) and row.step_index in item.measured[index],
                **row.model_dump(mode="json"),
            }
            for item in items
            for index, rows in enumerate(getattr(item, field))
            for row in rows
        ]

    writer.write_csv("attempts_rq2.csv", [a for i in items for a in i.attempts], ATTEMPT_COLUMNS)
    writer.write_csv(
        "results_rq2.csv",
        [
            {"attempt": index, **result.model_dump(mode="json")}
            for item in items
            for index, result in enumerate(item.results)
        ],
        ("attempt", *GAL_RESULT_COLUMNS),
    )
    writer.write_csv(
        "claims_rq2.csv",
        flat("claims", GAL_CLAIM_COLUMNS),
        ("attempt", "measured", *GAL_CLAIM_COLUMNS),
    )
    writer.write_csv(
        "steps_rq2.csv",
        flat("steps", GAL_STEP_COLUMNS),
        ("attempt", "measured", *GAL_STEP_COLUMNS),
    )
    writer.write_jsonl(
        "trajectories_rq2.jsonl",
        [{"item_id": i.item_id, "attempts": list(i.trajectory)} for i in items],
    )
    writer.write_json(
        "correctness_by_cap.json",
        dict(scope) | {"by_cap": correctness_by_cap(items, max_cap)},
    )
    last = [item.attempts[-1] for item in items]
    stops: dict[str, int] = {}
    for row in last:
        stops[row.stop_reason] = stops.get(row.stop_reason, 0) + 1
    writer.write_json(
        "summary_rq2.json",
        dict(scope)
        | summarise_gal([item.results[-1] for item in items])
        | {
            "stop_reasons": stops,
            "attempts_per_item": [len(item.attempts) for item in items],
            "malformed_actions": sum(a.malformed_actions for i in items for a in i.attempts),
            "searches": sum(a.searches for i in items for a in i.attempts),
            "passes_without_a_search": sum(
                1 for i in items for a in i.attempts if a.search_stopped_by and a.searches == 0
            ),
            # The third arm (D120): how the agent used its choice, and what it missed.
            "verify_turns": sum(1 for i in items for a in i.attempts if a.verify_stopped_by),
            "verify_malformed": sum(a.verify_malformed for i in items for a in i.attempts),
            "passes_choosing_nothing": sum(
                1 for i in items for a in i.attempts if a.verify_stopped_by in ("done", "malformed")
            ),
            "measured_refuted": sum(a.measured_refuted for i in items for a in i.attempts),
        },
    )


# ---------------------------------------------------------------------------


class Built(NamedTuple):
    """What `main` needs once the index and the components exist."""

    arm: Any
    built: Any
    loop: VerifyRegenerateLoop
    generator: Any
    verifier: Any
    validator: Any
    #: The arm in which the agent chooses what is verified (D120).
    agent_chooses: bool


def turn_params(agent: Mapping[str, Any], rules: LoopRules) -> GenerationParams:
    """The search and verify turns' parameters: the generator's, but their own cap (D122).

    Temperature and JSON mode are the generator's, since the model that searches
    is the model that writes. The output cap is not: an action is a few dozen
    tokens, and with the generator's 16,384 a runaway reply held the model for
    the whole timeout, three times over with the retries, and ended the item's
    loop as a failure. At the turn's own cap it ends as `length`, which the turn
    counts as a reply that is not an action.
    """
    return GenerationParams(
        temperature=agent.get("temperature"),
        max_output_tokens=rules.turn_max_output_tokens,
        extra={"response_format": {"type": "json_object"}} if agent.get("json_mode") else {},
    )


def build(args: argparse.Namespace, config: Any, caps: tuple[int, int]) -> Built | str:
    """The index, the three components and the loop --- or why they cannot be built."""
    assert config.agent is not None  # `refuse_config` has checked every stage
    agent = config.agent.params
    allow_draft = bool(agent.get("allow_draft_prompts", False))
    notes, notes_sha = load_loop_notes(args.notes, allow_draft=allow_draft)
    search_prompt = load_prompt(args.search_prompt, allow_draft=allow_draft)
    search_sha = hashlib.sha256(args.search_prompt.read_bytes()).hexdigest()

    rq1 = _load_script("rq1_retrieval")
    downstream = _load_script("rq1_downstream")
    try:
        corpora = rq1.read_books(args.data_dir)
    except FileNotFoundError as missing:
        return str(missing)
    arm = rq1.prepare_arm(args.config)
    if isinstance(arm, str):
        return arm
    cell = config.extras["retrieval_tool"]
    built = rq1.index_for(arm, corpora, cell["size"])
    trio = downstream.build_trio(config, args.config)
    if trio is None:
        return "the generator, the CAS or the judge could not be built (see above)"
    inner, verifier, validator = trio
    rules = LoopRules.from_extras(config.extras, search_tool=TOOL_NAME)
    params = turn_params(agent, rules)
    agent_chooses = rules.verification == "agent_chosen"
    verify_turn = (
        VerifyTurn(
            backend=inner.backend,
            prompt=load_prompt(args.verify_prompt, allow_draft=allow_draft),
            prompt_sha256=hashlib.sha256(args.verify_prompt.read_bytes()).hexdigest(),
            params=params,
        )
        if agent_chooses
        else None
    )
    searcher = SearchTurn(
        # The generator's own backend: the model that searches is the model that writes.
        backend=inner.backend,
        prompt=search_prompt,
        prompt_sha256=search_sha,
        retriever=built.retriever,
        chunk_text={chunk.chunk_id: chunk.text for chunk in built.chunks},
        k=cell["k"],
        max_searches=caps[1],
        context_characters=cell["context_characters"],
        params=params,
    )
    loop = VerifyRegenerateLoop(
        generator=inner,
        verifier=verifier,
        notes=notes,
        notes_sha256=notes_sha,
        max_regenerations=caps[0],
        searcher=searcher,
        verify_turn=verify_turn,
    )
    return Built(
        arm=arm,
        built=built,
        loop=loop,
        generator=inner,
        verifier=verifier,
        validator=validator,
        agent_chooses=agent_chooses,
    )


def score_item(item: EvaluationItem, parts: Built, content_root: Path) -> ScoredItem:
    """One item through the loop, or recorded as not scored with the reason."""
    try:
        problem = load_problem_text(item, content_root)
    except OSError as exc:
        return unscored(item, f"problem text unreadable: {exc}")
    try:
        run = parts.loop.run(problem, item_id=item.item_id)
    except Exception as exc:
        return unscored(item, f"{type(exc).__name__}: {exc}", exc)
    measurer = Measurer(parts.generator, parts.verifier) if parts.agent_chooses else None
    return score_run(item, run, problem, type(parts.verifier).__name__, parts.validator, measurer)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_experiment_config(args.config)
    refusal = refuse_config(config)
    caps = resolve_caps(config, args) if refusal is None else refusal
    if isinstance(caps, str):
        print(caps, file=sys.stderr)
        return 2
    if args.check:
        # Before the model is loaded: a refusal found after half an hour of GPU
        # is the most expensive way to find it.
        print(f"ok: caps regen {caps[0]}, searches {caps[1]}/pass", file=sys.stderr)
        return 0
    parts = build(args, config, caps)
    if isinstance(parts, str):
        print(parts, file=sys.stderr)
        return 2

    items = list(load_gal_items(args.items))[: args.limit]
    if args.probe:
        print("--probe: NO FIGURE FROM THIS RUN IS REPORTABLE (D117).", file=sys.stderr)
    checkpoint = checkpoint_path(
        args.output_root,
        config.experiment_id,
        config.config_hash(),
        max_regenerations=caps[0],
        max_searches=caps[1],
        probe=args.probe,
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    assert_not_versioned(checkpoint, reason="RQ2 run checkpoint")
    done = read_checkpoint(checkpoint)

    scored: list[ScoredItem] = []
    for item in items:
        outcome = done.get(item.item_id)
        if outcome is None:
            outcome = score_item(item, parts, args.content_root)
            # Appended and flushed before the next item: a line written after the
            # crash it was meant to survive is no line (D64).
            with checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(outcome.model_dump_json() + "\n")
                handle.flush()
        scored.append(outcome)
        last = outcome.attempts[-1]
        print(
            f"{item.item_id}: {len(outcome.attempts)} attempt(s), {last.stop_reason}",
            file=sys.stderr,
        )

    scope = {
        "arm": config.experiment_id,
        "probe": args.probe,
        "reportable": not args.probe,
        "max_regenerations": caps[0],
        "max_searches_per_pass": caps[1],
        "cell": dict(config.extras["retrieval_tool"]),
        "items": len(scored),
    }
    manifest = build_run_manifest(
        config,
        SeedState(seed=config.seed, caveats=("retrieval is deterministic; generation is not",)),
        components=[*parts.built.components],
        git_state=parts.arm.git_state,
        notes=(
            f"RQ2 agentic arm; caps regen {caps[0]}, searches {caps[1]}/pass; "
            f"{len(scored)} items"
            + ("; PROBE, not reportable" if args.probe else "")
            # The same marker `rq1_downstream.py` writes, which the reports skip.
            + ("; LIMITED RUN, not reportable" if args.limit and not args.probe else "")
        ),
    )
    run_dir: Path = args.output_root / "rq2_agentic" / config.experiment_id / manifest.run_id
    with ResultsWriter(run_dir, manifest) as writer:
        write_outputs(writer, scored, scope, caps[0])
    print(f"\nwrote {run_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
