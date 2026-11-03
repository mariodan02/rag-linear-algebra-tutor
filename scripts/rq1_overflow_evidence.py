"""The evidence behind arm C's `overflow_allowance` (D75), recomputed from source.

python scripts/rq1_overflow_evidence.py

**Why this is a script and not a note.** The allowance is a number in a versioned
config, and the argument for it is a distribution over the real corpus. The
measurement was first taken in a scratchpad, which is exactly the shape this
repository has been wrong about before: a figure whose only witness is a shell
history cannot be rechecked when the corpus, the extractor or the role map moves.

**What it measures.** Arms A and B pack whole units up to a budget and stop
*before* overflowing, so the unit that nearly fits is dropped and windowed
elsewhere. This walks the same packing decision the chunker makes and records,
for every place it stops, how many characters the dropped unit would have
overflowed by.

**The bound that makes the parameter interpretable**: an overflow can never
exceed the budget. A segment longer than the budget is windowed before the
packing rule is consulted, so the allowance is a fraction of the budget with a
natural ceiling at 1.0 --- which is why the recovery rates below are quoted
against fractions and not against absolute character counts.
"""

from __future__ import annotations

import importlib.util
import statistics
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from linalg_rag.chunking.unit_aware import UnitAwareChunker  # noqa: E402

#: The budgets RQ1 sweeps. The allowance is rescaled with the budget, so a
#: recovery rate quoted at one budget alone would not describe the arm.
BUDGETS = (256, 512, 1024, 2048)

#: The fractions the config's comment quotes. 1.0 is included because it is the
#: ceiling, and printing it as 100% is what shows the reader the bound is real
#: rather than asserted.
FRACTIONS = (0.10, 0.25, 0.50, 1.0)


def _rq1() -> object:
    """`scripts/rq1_retrieval.py`, imported for `read_books`.

    Imported by path rather than duplicated: reading the corpus involves the
    extractor, the role maps and D45's regions, and a second copy of that would
    drift from the one the experiment actually runs.
    """
    path = _ROOT / "scripts" / "rq1_retrieval.py"
    spec = importlib.util.spec_from_file_location("rq1_retrieval", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def overflows_at(corpora: object, budget: int) -> list[int]:
    """How far past ``budget`` each dropped unit would have taken its chunk."""
    chunker = UnitAwareChunker(max_characters=budget, overlap=round(budget * 0.2))
    found: list[int] = []
    for corpus in corpora:  # type: ignore[attr-defined]
        for region_start, region_end in corpus.regions:
            segments = chunker._segments(corpus.units, region_start, region_end)
            index, count = 0, len(segments)
            while index < count:
                head = segments[index]
                if head.length > budget:
                    index += 1
                    continue
                start = head.start
                probe = index + 1
                while probe < count:
                    candidate = segments[probe]
                    if candidate.length > budget:
                        break
                    if candidate.end - start > budget:
                        found.append(candidate.end - start - budget)
                        break
                    probe += 1
                index = max(probe, index + 1)
    return found


def main() -> int:
    rq1 = _rq1()
    try:
        corpora = rq1.read_books(_ROOT / "data")  # type: ignore[attr-defined]
    except FileNotFoundError as missing:
        print(missing, file=sys.stderr)
        return 2

    header = "  ".join(f"<={int(f * 100)}%" for f in FRACTIONS)
    print(f"{'budget':>7} {'dropped':>8} {'median':>7} {'max':>7}   {header}")
    for budget in BUDGETS:
        found = overflows_at(corpora, budget)
        if not found:
            print(f"{budget:>7} {0:>8}   --- no packing decision stopped on an overflow")
            continue
        rates = "  ".join(
            f"{sum(1 for x in found if x <= budget * f) / len(found):>5.0%}" for f in FRACTIONS
        )
        print(
            f"{budget:>7} {len(found):>8} {statistics.median(found):>7.0f} "
            f"{max(found):>7}   {rates}"
        )
    print(
        "\nAn overflow never reaches the budget: a unit longer than it is windowed "
        "before the packing rule is consulted."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
