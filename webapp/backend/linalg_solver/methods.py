"""One question, solved by as many methods as it has: the model decides, up to a cap.

"In algebra there is no single method": the course's exercise book often solves
an exercise twice, by row reduction and by determinants. Live, the solver can do
the same --- but how many methods a question has is the question's business, not
the configuration's, and a student who asks for one method gets that one.

**First a plan.** One short call (`prompts/webapp/methods.yaml`, JSON) lists the
genuinely different methods worth showing, from 1 to the cap
(`extras.webapp.methods`). A question that names a method gets that method only.

**Then each method is the whole pipeline.** One method: the ordinary solve, with
no instruction added, exactly the arm the thesis measures (a student who wrote
"with Cramer's rule" has already said so in the text). Several: each is the same
loop on the same problem with "use this method: <name>" appended, written,
formalised, checked by the CAS, regenerated and judged as any solve is; the judge
and the search in the book read the problem as it was.

**The plan reaches the page before the methods do** (`solver.progress`, events
`plan` and `method`), so a student waiting minutes sees what is coming. Final
answers are compared by SymPy where they are the same kind of object about the
same data (`compare.py`), in the CAS worker.

**With a cap of 1 nothing changes**: no plan is asked, the prompt file is not
opened, and the job returns `{"record": ...}` as the app did before this module.
This is a feature of the interface; no run of the thesis measures it.
"""

from __future__ import annotations

import json
import string
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from linalg_rag.protocols import ChatMessage, GenerationParams, MessageRole
from linalg_rag.types import FrozenModel
from linalg_solver.compare import compare_finals
from linalg_solver.live import solve_record, written_by

__all__ = [
    "METHODS_PROMPT",
    "MethodsPrompt",
    "load_methods_prompt",
    "methods_wanted",
    "plan_methods",
    "solve_methods",
]

METHODS_PROMPT = Path("prompts/webapp/methods.yaml")

#: The plan is a few names, but a model that reasons first spends tokens before
#: them; this bounds the call, not the names.
_PLAN_TOKENS = 2048
_NAME_CHARACTERS = 90


class MethodsPrompt(FrozenModel):
    version: int
    provenance: str
    language: str
    plan_system: str
    plan_user: str
    method_instruction: str


def _fields(template: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


def load_methods_prompt(path: Path) -> MethodsPrompt:
    """The prompt, refused when a placeholder is missing or unknown."""
    prompt = MethodsPrompt.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    expected = {
        "plan_system": {"cap"},
        "plan_user": {"problem"},
        "method_instruction": {"name"},
    }
    for name, wanted in expected.items():
        found = _fields(getattr(prompt, name))
        if found != wanted:
            raise ValueError(
                f"{path}: `{name}` has placeholders {sorted(found)}, not {sorted(wanted)}"
            )
    return prompt


def methods_wanted(config: Path) -> int:
    """`extras.webapp.methods`, the cap on methods per question: 1 when absent or unreadable."""
    try:
        data = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return 1
    value = ((data.get("extras") or {}).get("webapp") or {}).get("methods", 1)
    return value if isinstance(value, int) and value >= 1 else 1


def plan_methods(writer: Any, prompt: MethodsPrompt, problem: str, cap: int) -> list[str]:
    """The methods the model plans, at most `cap`, each named once; [] when unreadable.

    An empty plan is not a failure the student sees: the question is then solved
    once, as the thesis's arm solves it.
    """
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=prompt.plan_system.format(cap=cap)),
        ChatMessage(role=MessageRole.USER, content=prompt.plan_user.format(problem=problem)),
    ]
    params = GenerationParams(
        temperature=0.0,
        max_output_tokens=_PLAN_TOKENS,
        # JSON, as every other reply of the generator: in free text a model that
        # reasons first returns the start of its reasoning.
        extra={"response_format": {"type": "json_object"}},
    )
    try:
        reply = writer.generate(messages, params)
        listed = json.loads(str(reply.text)).get("methods", [])
    except Exception:  # an unreadable plan: one ordinary solve
        return []
    names: list[str] = []
    for item in listed if isinstance(listed, list) else []:
        name = str(item).strip().rstrip(".")[:_NAME_CHARACTERS] if isinstance(item, str) else ""
        if name and name.lower() not in {n.lower() for n in names}:
            names.append(name)
    return names[:cap]


def _returned(record: Mapping[str, Any]) -> Mapping[str, Any]:
    attempt: Mapping[str, Any] = record["attempts"][-1]
    return attempt


def _final_claims(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    steps = _returned(record)["steps"]
    final = [s for s in steps if s.get("is_final")] or steps[-1:]
    return [c for s in final for c in s["claims"]]


def _compare(verifier: Any, first: Any, second: Any) -> dict[str, Any]:
    """In the CAS worker when there is one: SymPy's time limits need a main thread."""
    run: Callable[..., Any] | None = getattr(verifier, "run", None)
    result: dict[str, Any] = (
        run(compare_finals, first, second) if run else compare_finals(first, second)
    )
    return result


def _against_the_first(verifier: Any, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Every later method's final answer against the first's; one disagreement decides."""
    each = [_compare(verifier, _final_claims(records[0]), _final_claims(r)) for r in records[1:]]
    outcomes = [c["outcome"] for c in each]
    overall = next(
        (o for o in ("disagree", "undecided", "agree") if o in outcomes), "not_comparable"
    )
    if overall == "agree" and "not_comparable" in outcomes:
        overall = "undecided"  # one method agrees, another was never compared
    return {"outcome": overall, "against_first": each}


def _excerpts(solver: Any) -> Any:
    """The solver's excerpts (`Solver.excerpts`), or none from a stand-in that has none."""
    return getattr(solver, "excerpts", None)


def _tell(solver: Any, event: str, data: dict[str, Any]) -> None:
    """A progress event for the page, when the page is listening (`LiveSolver.run`)."""
    progress: Callable[[str, dict[str, Any]], None] | None = getattr(solver, "progress", None)
    if progress is not None:
        progress(event, data)


def solve_methods(
    solver: Any,
    problem: str,
    item_id: str,
    *,
    methods: int,
    prompt_path: Path,
    language: str = "",
) -> dict[str, Any]:
    """The plan, then one solve per planned method; named and, where possible, compared."""
    if methods <= 1:
        return {
            "record": solve_record(
                written_by(solver, problem, language).view, item_id, _excerpts(solver)
            )
        }
    prompt = load_methods_prompt(prompt_path)
    writer = solver.observed[0] if solver.observed else None
    names = plan_methods(writer, prompt, problem, methods) if writer is not None else []
    _tell(solver, "plan", {"methods": names})
    if len(names) <= 1:
        # One road (or none readable): the ordinary solve, the thesis's arm.
        record = solve_record(
            written_by(solver, problem, language).view, item_id, _excerpts(solver)
        )
        _tell(solver, "method", {"index": 0, "state": "done"})
        return {"record": record, "methods": [{"title": n, "record": record} for n in names]}
    solved: list[dict[str, Any]] = []
    failures: list[str] = []
    for index, name in enumerate(names):
        _tell(solver, "method", {"index": index, "state": "running"})
        instruction = prompt.method_instruction.format(name=name).strip()
        try:
            outcome = written_by(solver, problem, language, extra=instruction)
        except Exception as exc:  # this method failed; the others stand
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            _tell(solver, "method", {"index": index, "state": "failed"})
            continue
        solved.append(
            {"title": name, "record": solve_record(outcome.view, item_id, _excerpts(solver))}
        )
        _tell(solver, "method", {"index": index, "state": "done"})
    if not solved:
        raise RuntimeError("no planned method could be solved: " + "; ".join(failures))
    records = [m["record"] for m in solved]
    return {
        "record": records[0],
        "methods": solved,
        "method_failure": "; ".join(failures) or None,
        "comparison": _against_the_first(solver.verifier, records) if len(records) > 1 else None,
    }
