"""How wrong is RQ1's relevance proxy? Measured, instead of declared and hoped (D89).

    python scripts/rq1_judgement_bias.py      # from the repository root

**The question.** `eval_sets/gal/relevance.yaml` says *"the results the author
declares this solution uses"* --- the `\\ref` citations in the book's own
solutions. That is a proxy for *"the results this solution needs"*, and D55 says
so beside every figure. What nobody had asked is **how far apart they are**.

**Why the direction matters more than the size.** A result used and not cited is
absent from the gold, so a retriever that surfaces it earns nothing: measured
recall is a **lower bound** on true recall. The reverse --- a citation the
solution does not need --- would inflate it, and is rare, because nobody pads
their own worked solutions. So the proxy costs recall rather than manufacturing
it.

**And RQ1 is a comparison.** The judgements are keyed on `unit_id` and projected
onto every arm's chunks, so a missing unit is missing *identically for every
arm*: a bias common to all of them cancels in the ratio. It contaminates the
absolute level, which D81 already refuses to quote bare. The reading to check
rather than assume is whether under-labelling correlates with structure --- a
result stated inside long prose being both harder to cite and harder to chunk.

**Three measurements, in increasing order of how much they can be trusted.**

1. *Does the author ever cite informally?* If solutions say "per il Teor. 13"
   in plain text, the builder never saw it. Exact: a pattern either matches or
   does not.
2. *Which cited labels does the builder drop, and why?* `build_gal_relevance.py`
   keeps a label only when it names a result **and** a unit owns it, and it
   drops the rest **silently** --- an item with four labels of which two resolve
   keeps two judgements and records no loss. Exact, and it separates a filter
   working correctly from material going missing.
3. *Does a solution name a result it never cites?* Heuristic, and reported as an
   upper bound: the name must appear as a phrase in the solution's prose, with
   `\\ref`, `\\pageref` and inline mathematics stripped first.

**No corpus text is printed.** Result names come from the versioned judgements;
solution prose is read and counted, never shown (rule 3).
"""

from __future__ import annotations

import collections
import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import yaml  # noqa: E402

#: Ways an author cites without `\ref`. Zero matches is the finding this list
#: exists to establish, so it is written wide rather than narrow.
INFORMAL = {
    "Teor. N": r"\bTeor\.?\s*\d",
    "Teorema N": r"\bTeorema\s+\d",
    "Def. N": r"\bDef\.?\s*\d",
    "Prop. N": r"\bProp\.?\s*\d",
    "Cor. N": r"\bCor\.?\s*\d",
    "Osservazione N": r"\bOsservazione\s+\d",
    "pag. N": r"\bpag\.?\s*\d",
}

#: Name lengths at which to count uncited mentions. The threshold is a choice
#: and the sweep is what makes it one: short names are ordinary technical nouns
#: ("Conica", "Omomorfismo") and match prose everywhere, so a single number
#: would look like a measurement while being an artefact of the cut.
THRESHOLDS = (12, 20, 25, 30, 40)

#: Where the reported figure is taken. At 20 characters 87% of the named results
#: are still candidates, and the count has already fallen by an order of
#: magnitude from the noise floor at 12.
REPORTED_THRESHOLD = 20


def _yaml(relative: str) -> Any:
    return yaml.safe_load((_ROOT / relative).read_text(encoding="utf-8"))


def strip_markup(text: str) -> str:
    """Solution prose with citations and inline mathematics removed.

    `\\ref` is stripped because a citation is what this is looking for the
    *absence* of; inline maths because a name can appear inside a formula's
    label without being an invocation.
    """
    text = re.sub(r"\\(page)?ref\{[^}]*\}", " ", text)
    text = re.sub(r"\$[^$]*\$", " ", text)
    return re.sub(r"\s+", " ", text)


def informal_citations(solutions: Path) -> dict[str, int]:
    counts = dict.fromkeys(INFORMAL, 0)
    for path in sorted(solutions.glob("*.tex")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for name, pattern in INFORMAL.items():
            counts[name] += len(re.findall(pattern, text))
    return counts


def label_fates(
    items: list[dict[str, Any]],
) -> tuple[collections.Counter[str], dict[str, list[str]]]:
    """Every cited label, and whether the builder could use it.

    Rebuilt through the builder's own functions rather than re-implemented: the
    question is what *that* code does, and a second implementation would answer
    about itself.
    """
    spec = importlib.util.spec_from_file_location(
        "build_gal_relevance", _ROOT / "scripts" / "build_gal_relevance.py"
    )
    assert spec is not None and spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = builder
    spec.loader.exec_module(builder)

    # RELATIVE, and run from the repository root like every other script here:
    # `SourceDocument` refuses an absolute `relative_path` so that machine
    # layout cannot enter a versioned record, and that guard is right.
    source = Path("data") / "raw" / builder.EXERCISE_BOOK
    if not source.is_file():
        raise SystemExit(f"run this from the repository root: {source} is not there")
    _, units = builder.read_units(source)
    named = {r.label: r.name for r in builder.labelled_results(builder.read_source(source))[0]}
    owners = builder.label_owners(units)

    fates: collections.Counter[str] = collections.Counter()
    examples: dict[str, list[str]] = collections.defaultdict(list)
    for item in items:
        for label in item.get("invoked_labels") or []:
            if label in named and label in owners:
                fates["used"] += 1
            elif label not in named and label not in owners:
                fates["neither named nor owned"] += 1
                examples["neither"].append(label)
            elif label not in named:
                fates["not a named result"] += 1
                examples["not a named result"].append(label)
            else:
                fates["named, but no unit owns it"] += 1
                examples["no owner"].append(label)
    return fates, examples


def uncited_mentions(
    judgements: dict[str, list[dict[str, str]]], solutions: Path, threshold: int
) -> tuple[int, int, collections.Counter[str]]:
    """Items whose solution names a result it does not cite, at one threshold."""
    name_of = {e["unit_id"]: e["name"] for entries in judgements.values() for e in entries}
    candidates = {unit: name for unit, name in name_of.items() if len(name) >= threshold}
    items_hit = 0
    mentions = 0
    which: collections.Counter[str] = collections.Counter()
    for item, entries in judgements.items():
        path = solutions / f"{item}.tex"
        if not path.is_file():
            continue
        text = strip_markup(path.read_text(encoding="utf-8", errors="replace")).lower()
        cited = {e["unit_id"] for e in entries}
        found = [
            name for unit, name in candidates.items() if unit not in cited and name.lower() in text
        ]
        if found:
            items_hit += 1
            mentions += len(found)
            which.update(found)
    return items_hit, mentions, which


def main() -> int:
    solutions = _ROOT / "eval_sets" / "gal" / "solutions"
    if not solutions.is_dir():
        print(f"no solutions under {solutions}", file=sys.stderr)
        return 2
    judgements = _yaml("eval_sets/gal/relevance.yaml")["judgements"]
    items = list(_yaml("eval_sets/gal/items.yaml")["items"])
    n_solutions = len(list(solutions.glob("*.tex")))

    print(f"=== 1. informal citations, over {n_solutions} solutions ===")
    for name, count in informal_citations(solutions).items():
        print(f"  {name:<16} {count:>5}")
    print("  Zero everywhere means the author cites ONLY through \\ref, so nothing")
    print("  was lost to a citation style the builder does not read.\n")

    print("=== 2. what became of every cited label ===")
    fates, examples = label_fates(items)
    total = sum(fates.values())
    for fate, count in fates.most_common():
        print(f"  {fate:<28} {count:>5}  ({count / total:.1%})")
    for kind, labels in examples.items():
        seen = sorted(set(labels))[:6]
        print(f"    dropped as {kind}: {seen}")
    print("  A dropped label is not necessarily a lost result: the author labels")
    print("  equations and formulas too, and only results belong in the gold.\n")

    print("=== 3. results named in a solution that does not cite them ===")
    print(f"  {'threshold':>9}  {'candidates':>10}  {'items':>6}  {'mentions':>8}")
    for threshold in THRESHOLDS:
        hit, mentions, _ = uncited_mentions(judgements, solutions, threshold)
        n_cand = sum(
            1
            for name in {e["name"] for entries in judgements.values() for e in entries}
            if len(name) >= threshold
        )
        mark = "  <- reported" if threshold == REPORTED_THRESHOLD else ""
        print(f"  {threshold:>9}  {n_cand:>10}  {hit:>6}  {mentions:>8}{mark}")
    _, _, which = uncited_mentions(judgements, solutions, REPORTED_THRESHOLD)
    print(f"\n  at {REPORTED_THRESHOLD} characters, the names matched:")
    for name, count in which.most_common():
        print(f"    {count:>2}x  {name}")
    print(
        "\n  AN UPPER BOUND, not a count. Most of these are ordinary technical\n"
        "  phrases --- a solution writing 'il rango di una matrice' matches the\n"
        "  result named 'Rango di una matrice' without invoking it."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
