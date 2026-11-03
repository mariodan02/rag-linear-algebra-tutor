"""Why RQ1's second embedding model is the one it is (D87; D53's criterion, re-applied).

    python scripts/rq1_embedder_evidence.py

**The criterion, not the reputation.** D53 chose `BAAI/bge-m3` on a measurement:
this corpus runs about 0.46 tokens per character, so a 512-token model truncates
almost nothing at a 256-character budget and almost everything at 2,048 --- and
the truncation is *asymmetric across RQ1's arms*, so the sweep would measure how
much of each chunk survived tokenisation and report it as a finding about
chunking. A second model has to clear the same bar or it cannot be compared.

**What this prints.** For each candidate, the tokens-per-character rate on the
real chunks and the fraction of them the model would cut, per budget and per
book. A candidate with a non-zero column is disqualified, and the reason is the
column rather than an opinion.

**It downloads tokenizers, not weights** --- a few megabytes --- because
truncation is a property of the tokenizer and the context length. The choice
between the survivors is not in this table: it is `trust_remote_code`, argued in
`experiments/rq1_embedder/config.yaml`, and no measurement decides it.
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

from linalg_rag.chunking.fixed_size import FixedSizeChunker  # noqa: E402

#: The budgets RQ1 sweeps. A rate quoted at one budget alone would not describe
#: the arm, which is the whole point: the disqualifying figure appears at the
#: large end only.
BUDGETS = (256, 512, 1024, 2048)

#: Candidate, whether it needs `trust_remote_code`, and its context length.
#: The flag is carried here because it is the criterion that separates the
#: survivors, and a reader of this table should see it beside them.
CANDIDATES: tuple[tuple[str, bool, int], ...] = (
    ("BAAI/bge-m3", False, 8192),
    ("intfloat/multilingual-e5-large", False, 512),
    ("Alibaba-NLP/gte-multilingual-base", True, 8192),
    ("Snowflake/snowflake-arctic-embed-l-v2.0", False, 8192),
)


def _rq1() -> Any:
    """`scripts/rq1_retrieval.py`, imported for `read_books`."""
    path = _ROOT / "scripts" / "rq1_retrieval.py"
    spec = importlib.util.spec_from_file_location("rq1_retrieval", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def chunk_texts(corpora: Any, budget: int) -> list[str]:
    """Every chunk the fixed-size baseline makes at this budget, as text.

    The baseline rather than a structure-aware arm: truncation is a property of
    the chunk lengths, and the baseline is the arm that fills its budget, so it
    is the worst case every other arm sits under.
    """
    chunker = FixedSizeChunker(chunk_size=budget, overlap=round(budget * 0.2))
    texts: list[str] = []
    for corpus in corpora:
        output = chunker.chunk(corpus.document, corpus.text, corpus.units, regions=corpus.regions)
        texts.extend(chunk.text for chunk in output.chunks)
    return texts


def main() -> int:
    from transformers import AutoTokenizer

    rq1 = _rq1()
    try:
        corpora = rq1.read_books(_ROOT / "data")
    except FileNotFoundError as missing:
        print(missing, file=sys.stderr)
        return 2

    by_budget = {budget: chunk_texts(corpora, budget) for budget in BUDGETS}
    header = "  ".join(f"{budget:>6}" for budget in BUDGETS)
    print(f"{'model':42} {'ctx':>5} {'tok/char':>9}  {header}   remote-code")
    for name, remote, limit in CANDIDATES:
        try:
            tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=remote)
        except Exception as exc:  # any failure here means "not usable", not a bug
            print(f"{name:42} NOT AVAILABLE: {type(exc).__name__}")
            continue
        cut: list[str] = []
        rates: list[float] = []
        for budget in BUDGETS:
            lengths = [len(tokenizer.encode(t, add_special_tokens=True)) for t in by_budget[budget]]
            rates += [n / len(t) for n, t in zip(lengths, by_budget[budget]) if t]
            cut.append(f"{sum(1 for n in lengths if n > limit) / len(lengths):>5.1%}")
        print(
            f"{name:42} {limit:>5} {statistics.mean(rates):>9.3f}  "
            f"{'  '.join(cut)}   {'YES' if remote else 'no'}"
        )
    print(
        "\nA non-zero column disqualifies: the truncation is asymmetric across RQ1's arms,\n"
        "so the sweep would measure tokenisation and report it as chunking (D53)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
