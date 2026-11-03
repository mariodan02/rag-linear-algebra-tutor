"""In what unit does the fixed-size baseline measure? The evidence for P9.

    python scripts/rq1_unit_evidence.py

**The open question.** `FixedSizeChunker` cuts at characters and refuses tokens,
naming P9 rather than implementing one silently. The two coherent readings are a
tokenizer-independent budget (characters, the same for every arm) and a per-arm
budget (the tokens of that arm's embedder). P9 has stayed open because nothing
measured how far apart they are, and **no RQ1 figure may enter the thesis until
it is answered** --- an unstated unit is a threat to validity, not a detail.

**What decides it is the spread, not the mean.** D87 measured 0.458 tokens per
character, the same for all four candidate encoders, which says a token budget
would be *the same budget* for the two models RQ1 crosses. But that is an
average over chunks. If the rate is tight, a character budget is a token budget
rescaled and the unit is a label; if it is wide --- if the formula-dense chunks
tokenise far worse than the prose ones --- then two chunks under one character
budget carry very different amounts of what the model reads, and the choice of
unit changes the experiment.

**What this prints**, per arm and per budget, over the real chunks: the tokens
per chunk (median and the 5th to 95th percentile), the tokens-per-character rate
with its spread, and the token budget the character budget corresponds to. No
GPU and no weights --- the tokenizer alone, which is what decides tokenisation.
"""

from __future__ import annotations

import importlib.util
import statistics
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from linalg_rag.config import load_experiment_config  # noqa: E402

#: The pinned model RQ1 reports under. The rate is a property of the tokenizer,
#: and all four candidates share XLM-R (D87), so one is enough --- and naming the
#: reported one keeps the figure attributable.
TOKENIZER = "BAAI/bge-m3"
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"

#: The budgets RQ1 sweeps, and the arms it compares.
BUDGETS = (256, 512, 1024, 2048)
ARMS = ("config.yaml", "unit_atomic.yaml", "unit_couples.yaml", "unit_overflow.yaml")


def _rq1() -> Any:
    """`scripts/rq1_retrieval.py`, imported for `read_books` and `chunker_for`."""
    path = _ROOT / "scripts" / "rq1_retrieval.py"
    spec = importlib.util.spec_from_file_location("rq1_retrieval", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def percentile(values: list[float], share: float) -> float:
    """The value at ``share`` of the sorted sample, by nearest rank.

    Nearest rank rather than interpolation: the sample is a few hundred chunks
    and the figure is read as "a chunk this long exists", which interpolation
    would soften into a value no chunk has.
    """
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(share * (len(ordered) - 1))))
    return ordered[index]


def main() -> int:
    from transformers import AutoTokenizer

    rq1 = _rq1()
    try:
        corpora = rq1.read_books(_ROOT / "data")
    except FileNotFoundError as missing:
        print(missing, file=sys.stderr)
        return 2
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=REVISION, local_files_only=True)

    print(
        f"tokenizer {TOKENIZER} @ {REVISION[:8]}; chunk reali, per braccio e per budget.\n"
        "'token/char' e' il tasso per chunk: la sua DISPERSIONE decide P9, non la media.\n"
    )
    print(
        f"{'braccio':16} {'budget':>6} {'chunk':>6} {'token mediani':>14} "
        f"{'token p5-p95':>14} {'tok/char p5-p95':>17} {'budget in token':>16}"
    )
    for arm in ARMS:
        config = load_experiment_config(_ROOT / "experiments" / "rq1_chunking" / arm)
        for budget in BUDGETS:
            chunker = rq1.chunker_for(config, budget)
            texts = [
                chunk.text
                for corpus in corpora
                for chunk in chunker.chunk(
                    corpus.document, corpus.text, corpus.units, regions=corpus.regions
                ).chunks
                if chunk.text.strip()
            ]
            lengths = [len(tokenizer.encode(text, add_special_tokens=False)) for text in texts]
            rates = [n / len(text) for n, text in zip(lengths, texts, strict=True)]
            name = arm.removesuffix(".yaml").replace("config", "baseline_fixed")
            print(
                f"{name:16} {budget:>6} {len(texts):>6} "
                f"{statistics.median(lengths):>14.0f} "
                f"{percentile([float(n) for n in lengths], 0.05):>6.0f}-"
                f"{percentile([float(n) for n in lengths], 0.95):<7.0f} "
                f"{percentile(rates, 0.05):>8.3f}-{percentile(rates, 0.95):<8.3f} "
                f"{budget * statistics.mean(rates):>16.0f}"
            )
    print(
        "\nLettura: se l'intervallo tok/char e' stretto, un budget a caratteri e' un budget\n"
        "a token riscalato e l'unita' e' un'etichetta; se e' largo, due chunk sotto lo stesso\n"
        "budget portano quantita' molto diverse di cio' che il modello legge, e la scelta\n"
        "dell'unita' cambia l'esperimento (P9)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
