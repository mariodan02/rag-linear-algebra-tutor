#!/usr/bin/env python3
"""Reproduce the measurement behind D14, as a versioned script.

    python scripts/measure_claim_syntax.py --data-dir data --results-root results

D14 chose the claim IR by running SymPy's LaTeX parser over real claims and
finding that on linear-algebra notation it frequently does not raise but returns
the wrong expression. The figures quoted there came from a throwaway harness, so
by the repository's own convention **none of them may be cited**: a number enters
the thesis only when a versioned script produced it from versioned inputs, with a
run manifest beside it (D13). This script is that rewrite.

It is a *measurement*, not a pipeline stage. D14 explicitly declined to build a
LaTeX comparison arm; nothing here is invoked by the verifier, and the LaTeX
parser is an optional dependency of this script alone.

Three things the throwaway version got wrong, fixed here because D16 named them:

* it read UGMathBench from the stale export whose list columns are numpy reprs,
  splitting them with a regex. This script **refuses** that file instead. A
  measurement taken through a workaround for a known-broken input is not
  reproducible, and the fix is `scripts/prepare_datasets.py --force`, not a
  cleverer regex;
* it reported the danger-signal counts without their coverage limits. The
  detector recognises LaTeX *operator* misparse; it does not recognise "this
  input was never LaTeX", so on natively-infix answers it reports zero and that
  zero means nothing. Every emitted count carries the limit beside it;
* it pinned no versions. SymPy's parsing and simplification both move between
  releases, so the manifest records them.

Output is one run directory under the results root: a manifest, a per-span JSONL,
and a summary CSV. No corpus text is written --- spans are recorded by source,
offset and outcome, never verbatim --- so the output is safe to keep, though
`results/` is gitignored regardless.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import signal
import sys
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from linalg_rag.config import canonical_hash  # noqa: E402
from linalg_rag.manifest import (  # noqa: E402
    MANIFEST_SCHEMA_VERSION,
    ResultsWriter,
    RunManifest,
    capture_environment,
    capture_git_state,
)
from linalg_rag.safety import assert_not_versioned  # noqa: E402
from linalg_rag.seeding import SeedState  # noqa: E402

EXPERIMENT_ID = "claim_syntax_measurement"
RESEARCH_QUESTION = "rq3"

#: Budget for a single parse. An overrun is recorded as a timeout rather than
#: allowed to stall the sweep; it is not evidence about the parser's correctness.
PARSE_TIMEOUT_SECONDS = 5.0

csv.field_size_limit(10_000_000)


# ---------------------------------------------------------------------------
# Harvesting
# ---------------------------------------------------------------------------

_DISPLAY_ENVIRONMENTS = (
    "equation", "equation*", "displaymath", "align", "align*", "eqnarray",
    "eqnarray*", "gather", "gather*", "multline", "multline*",
)  # fmt: skip

_INLINE_RE = re.compile(r"(?<!\$)\$(?!\$)((?:[^$\\]|\\.)+?)(?<!\\)\$(?!\$)", re.DOTALL)


@dataclass(frozen=True)
class Span:
    """One harvested claim. Holds the text only in memory, never in the output."""

    source: str
    origin: str
    mode: str
    span_id: str
    text: str


def _strip_comments(text: str) -> str:
    """Drop LaTeX line comments, honouring ``\\%``."""
    out = []
    for line in text.split("\n"):
        index, cut = 0, None
        while index < len(line):
            if line[index] == "\\":
                index += 2
                continue
            if line[index] == "%":
                cut = index
                break
            index += 1
        out.append(line if cut is None else line[:cut])
    return "\n".join(out)


def harvest_latex(raw_dir: Path) -> list[Span]:
    """Math spans from the GAL sources.

    Decoded as ISO-8859-1 with CRLF, never guessed: a wrong decode shifts every
    offset and corrupts every span boundary (D10).
    """
    spans: list[Span] = []
    for path in sorted(raw_dir.glob("*.tex")):
        body = _strip_comments(path.read_bytes().decode("iso-8859-1").replace("\r\n", "\n"))
        start = body.find(r"\begin{document}")
        if start != -1:
            body = body[start:]
        for index, (mode, text) in enumerate(_iter_math(body)):
            stripped = text.strip()
            if stripped:
                spans.append(
                    Span(path.name, "gal_latex", mode, f"{path.stem}:{mode}:{index}", stripped)
                )
    return spans


def _iter_math(text: str) -> Iterator[tuple[str, str]]:
    for match in re.finditer(r"\\\[(.+?)\\\]", text, re.DOTALL):
        yield "display_bracket", match.group(1)
    for match in re.finditer(r"\$\$(.+?)\$\$", text, re.DOTALL):
        yield "display_dollar", match.group(1)
    for environment in _DISPLAY_ENVIRONMENTS:
        pattern = re.compile(
            r"\\begin\{"
            + re.escape(environment)
            + r"\}(.+?)\\end\{"
            + re.escape(environment)
            + r"\}",
            re.DOTALL,
        )
        for match in pattern.finditer(text):
            yield f"env_{environment}", match.group(1)
    for match in _INLINE_RE.finditer(text):
        yield "inline", match.group(1)


def harvest_umath(raw_dir: Path) -> tuple[list[Span], dict[str, int]]:
    """Inline math spans from the U-MATH golden answers.

    The answers are prose with embedded math, so the span --- not the field --- is
    the parseable unit. The shape counts are returned because they are a finding
    in their own right: claim extraction is needed on the reference side too.
    """
    path = raw_dir / "umath_algebra_test.csv"
    spans: list[Span] = []
    stats = Counter[str]()
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            answer = (row["golden_answer"] or "").strip()
            if not answer:
                continue
            stats["items"] += 1
            inline = _INLINE_RE.findall(answer)
            if re.search(r"[A-Za-z]{3,}", _INLINE_RE.sub(" ", answer)):
                stats["with_prose"] += 1
            if re.search(r"^\s*\d+\.", answer, re.MULTILINE):
                stats["multi_part"] += 1
            if not inline:
                stats["no_math"] += 1
            for index, text in enumerate(inline):
                stripped = text.strip()
                if stripped:
                    spans.append(
                        Span(
                            path.name, "umath_inline", "inline", f"{row['uuid']}:{index}", stripped
                        )
                    )
    stats["spans"] = len(spans)
    return spans, dict(stats)


class StaleExportError(RuntimeError):
    """The UGMathBench export on disk is the pre-fix one and cannot be measured."""


def harvest_ugmath(raw_dir: Path) -> tuple[list[Span], dict[str, int]]:
    """Answer elements from UGMathBench, refusing the stale export.

    The fixed export writes list columns as JSON. The old one wrote numpy reprs,
    which `ast.literal_eval` silently concatenates into a single element --- the
    defect `prepare_datasets.py` documents. Measuring through a regex workaround
    would produce counts nobody could reproduce, so this refuses instead.
    """
    path = raw_dir / "ugmath_linear_algebra_test.csv"
    spans: list[Span] = []
    stats = Counter[str]()
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for variant in ("v1", "v2", "v3"):
                raw = (row.get(f"answer_{variant}") or "").strip()
                if not raw:
                    continue
                try:
                    elements = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise StaleExportError(
                        f"{path} holds numpy reprs, not JSON ({raw[:40]!r}). This is the "
                        "pre-fix export; its list columns do not round-trip. Regenerate "
                        "with `python scripts/prepare_datasets.py --force` and update "
                        "data/MANIFEST.md, then re-run this measurement."
                    ) from exc
                if not isinstance(elements, list):
                    elements = [elements]
                stats["variants"] += 1
                if len(elements) > 1:
                    stats["multi_element"] += 1
                types = row.get(f"answer_type_{variant}") or "[]"
                try:
                    answer_types = json.loads(types)
                except json.JSONDecodeError:
                    answer_types = []
                for index, element in enumerate(elements):
                    text = str(element).strip()
                    if not text:
                        continue
                    kind = answer_types[index] if index < len(answer_types) else ""
                    if kind in {"TF", "MCS", "MCM", "OL", "UOL"}:
                        stats["not_an_expression"] += 1
                    spans.append(
                        Span(
                            path.name,
                            "ugmath_element",
                            f"answer_{variant}",
                            f"{row['id']}:{variant}:{index}",
                            text,
                        )
                    )
    stats["elements"] = len(spans)
    return spans, dict(stats)


# ---------------------------------------------------------------------------
# Parsing and the danger-signal detector
# ---------------------------------------------------------------------------

_OPERATOR_TOKENS = frozenset(
    {
        "det", "dim", "rank", "rk", "ker", "tr", "Im", "im", "adj", "proj", "span",
        "operatorname", "mathrm", "mathbb", "mathcal", "mathbf", "textrm", "text",
        "mbox", "boldsymbol", "vec", "in", "sgn", "diag", "nullity",
    }
)  # fmt: skip

_RELATION_RE = re.compile(r"(?<![<>!=])=(?!=)|\\neq|\\leq|\\geq|\\ne\b|\\le\b|\\ge\b|<|>")
_MATRIX_ENV_RE = re.compile(r"\\begin\{[bpvBV]?matrix\}|\\begin\{array\}")

#: What the detector recognises, and what it does not. Emitted with every count,
#: because a reader who takes the totals as an overall misparse rate would be
#: reading a lower bound as an estimate.
DETECTOR_LIMITS = (
    "Recognises LaTeX operator misparse in a parse that succeeded. Does NOT "
    "recognise that an input was never LaTeX: on natively-infix answers it "
    "reports zero signals, and that zero carries no information. Read the totals "
    "as a lower bound on silent misparse, never as an estimate of it."
)


class _Timeout(Exception):
    pass


def _fire(signum: int, frame: FrameType | None) -> None:
    raise _Timeout


def parse_outcome(text: str, backend: str) -> dict[str, Any]:
    """Parse one span, recording what happened rather than raising."""
    from sympy.parsing.latex import parse_latex

    signal.setitimer(signal.ITIMER_REAL, PARSE_TIMEOUT_SECONDS)
    try:
        expression = parse_latex(text) if backend == "antlr" else parse_latex(text, backend="lark")
        return {"status": "ok", "repr": repr(expression)[:400]}
    except _Timeout:
        return {"status": "timeout", "error": "Timeout"}
    except RecursionError:
        return {"status": "error", "error": "RecursionError"}
    except BaseException as exc:
        return {
            "status": "error",
            "error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}",
        }
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def danger_signals(text: str, rendered: str) -> list[str]:
    """Defects visible in a parse that *succeeded*. See ``DETECTOR_LIMITS``."""
    signals = []
    symbols = set(re.findall(r"Symbol\('([^']+)'\)", rendered)) | set(
        re.findall(r"\b([A-Za-z]{2,})\b", rendered)
    )
    if symbols & _OPERATOR_TOKENS:
        signals.append("operator_as_symbol")
    if rendered.strip() in {"True", "False"} or rendered.startswith(
        ("BooleanTrue", "BooleanFalse")
    ):
        signals.append("relation_collapsed")
    relations_in = len(_RELATION_RE.findall(text))
    relations_out = (
        rendered.count("Eq(") + rendered.count("Equality(") + rendered.count("Unequality(")
    )
    if relations_in >= 2 and relations_out <= 1:
        signals.append("relations_dropped")
    if "^{-1}" in text:
        signals.append("inverse_as_reciprocal")
    if re.search(r"\^\{?T\}?", text):
        signals.append("transpose_as_power")
    if _MATRIX_ENV_RE.search(text) and "Matrix" not in rendered:
        signals.append("matrix_lost")
    return signals


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def working_backends(requested: Sequence[str]) -> tuple[list[str], dict[str, str]]:
    """Which backends can actually parse, checked before the sweep.

    Importing ``parse_latex`` succeeds even when the runtime it needs is absent:
    antlr and lark are separate packages, and the failure only appears per call.
    A sweep run without them records every span as unparsed, which is
    indistinguishable in the output from a parser that read nothing --- a full
    result set of zeros that looks like a measurement. So each backend is smoke
    tested on an expression that must parse, and one that cannot is dropped by
    name rather than silently contributing zeros.
    """
    available, missing = [], {}
    for backend in requested:
        outcome = parse_outcome("x + 1", backend)
        if outcome["status"] == "ok":
            available.append(backend)
        else:
            missing[backend] = str(outcome.get("error", "unknown"))
    return available, missing


def measure(spans: Sequence[Span], backends: Sequence[str]) -> list[dict[str, Any]]:
    records = []
    for span in spans:
        record: dict[str, Any] = {
            "source": span.source,
            "origin": span.origin,
            "mode": span.mode,
            "span_id": span.span_id,
            "n_characters": len(span.text),
        }
        for backend in backends:
            outcome = parse_outcome(span.text, backend)
            record[f"{backend}_status"] = outcome["status"]
            record[f"{backend}_error"] = outcome.get("error")
            record[f"{backend}_signals"] = (
                ";".join(danger_signals(span.text, outcome["repr"]))
                if outcome["status"] == "ok"
                else ""
            )
        records.append(record)
    return records


def summarise(records: Sequence[dict[str, Any]], backends: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    for origin in sorted({r["origin"] for r in records}):
        group = [r for r in records if r["origin"] == origin]
        for backend in backends:
            parsed = [r for r in group if r[f"{backend}_status"] == "ok"]
            flagged = [r for r in parsed if r[f"{backend}_signals"]]
            counts = Counter(
                signal
                for r in parsed
                for signal in (
                    r[f"{backend}_signals"].split(";") if r[f"{backend}_signals"] else []
                )
            )
            rows.append(
                {
                    "origin": origin,
                    "backend": backend,
                    "n_spans": len(group),
                    "n_parsed": len(parsed),
                    "n_parsed_with_signal": len(flagged),
                    "n_parsed_clean": len(parsed) - len(flagged),
                    **{f"signal_{name}": count for name, count in sorted(counts.items())},
                }
            )
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--results-root", default="results")
    parser.add_argument(
        "--backends",
        default="antlr,lark",
        help="comma-separated SymPy LaTeX backends to sweep",
    )
    parser.add_argument("--run-id", default=None)
    return parser


def refuse_before_measuring(data_dir: str, results_root: Path, requested: list[str]) -> str | None:
    """The sentence saying why there is nothing to measure, or ``None``.

    Every refusal is checked before a single span is parsed. The one that
    matters is the last: importing SymPy's LaTeX parser **succeeds without its
    runtime**, so a sweep would record every span as unparsed and write a full
    result set of zeros that reads as a measurement rather than as a broken
    environment. A number that cannot be told apart from a broken environment is
    what this whole script exists to avoid producing.
    """
    try:
        from sympy.parsing.latex import parse_latex  # noqa: F401
    except ImportError as exc:
        return (
            "This measurement needs SymPy's LaTeX parser, which is an optional "
            "dependency of this script alone (D14 declined to build a LaTeX arm in "
            "the pipeline). Install with:\n"
            '    pip install "sympy" "antlr4-python3-runtime==4.11" lark\n'
            f"Underlying error: {exc}"
        )
    if not (Path(data_dir) / "raw").is_dir():
        return f"{Path(data_dir) / 'raw'} does not exist; the corpus is not committed."
    assert_not_versioned(results_root, reason="measurement results")
    _, unavailable = working_backends(requested)
    if len(unavailable) == len(requested):
        return (
            "\nREFUSED: no requested backend can parse. Importing the parser succeeds "
            "without its runtime, so sweeping now would record every span as unparsed "
            "and write a result set of zeros that reads as a measurement. Install:\n"
            '    pip install "antlr4-python3-runtime==4.11" lark'
        )
    return None


def harvest_all(raw_dir: Path) -> tuple[list[Span], dict[str, int], dict[str, int], dict[str, str]]:
    """Every source, with the refusals recorded rather than raised.

    A refused source does not sink the whole measurement: the GAL figures do not
    depend on the benchmark export, and refusing them too would let an unrelated
    dataset block the numbers D14 leans on most. What must not happen is a
    partial run that reads as complete, so the omission is returned here,
    recorded in the manifest, printed, and reflected in the exit status.
    """
    spans = harvest_latex(raw_dir)
    umath_spans, umath_shape = harvest_umath(raw_dir)
    spans += umath_spans

    refusals: dict[str, str] = {}
    ugmath_shape: dict[str, int] = {}
    try:
        ugmath_spans, ugmath_shape = harvest_ugmath(raw_dir)
        spans += ugmath_spans
    except StaleExportError as exc:
        refusals["ugmath_linear_algebra_test.csv"] = str(exc)
        print(f"REFUSED (measurement continues without it): {exc}\n", file=sys.stderr)
    return spans, umath_shape, ugmath_shape, refusals


def build_manifest(
    raw_dir: Path,
    *,
    backends: list[str],
    requested: list[str],
    unavailable: Mapping[str, str],
    data_dir: str,
    run_id: str | None,
    notes: str,
) -> RunManifest:
    """The run's identity, over *these* input files.

    The digests are part of the configuration, not decoration. Without them a
    re-export of a dataset produces the same run id as the run before it and
    silently overwrites it --- which happened once, on the run that regenerated
    UGMathBench. Two different results then share a directory and only the later
    one survives to be cited.
    """
    import sympy

    inputs = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(raw_dir.iterdir())
        if path.is_file()
    }
    config_snapshot = {
        "backends": backends,
        "backends_requested": requested,
        "backends_unavailable": sorted(unavailable),
        "parse_timeout_seconds": PARSE_TIMEOUT_SECONDS,
        "data_dir": data_dir,
        "input_digests": inputs,
    }
    return RunManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        run_id=run_id or f"{EXPERIMENT_ID}-{canonical_hash(config_snapshot)[:12]}",
        created_at=dt.datetime.now(dt.UTC).isoformat(),
        experiment_id=EXPERIMENT_ID,
        research_question=RESEARCH_QUESTION,
        config_hash=canonical_hash(config_snapshot),
        config_snapshot={**config_snapshot, "sympy_version": sympy.__version__},
        git=capture_git_state(),
        # The sweep is deterministic --- it enumerates spans and parses each one
        # --- so nothing is sampled and no seed governs a result. Recorded
        # explicitly rather than omitted, because a manifest without a seed field
        # reads as an oversight.
        seeds=SeedState(
            seed=0,
            caveats=("deterministic sweep: no sampling, so the seed governs nothing",),
            library_versions={"sympy": sympy.__version__},
        ),
        environment=capture_environment(),
        notes=notes,
    )


def write_measurement(
    run_dir: Path,
    manifest: RunManifest,
    records: Sequence[Mapping[str, Any]],
    summary: Sequence[Mapping[str, Any]],
) -> None:
    with ResultsWriter(run_dir, manifest) as writer:
        with writer.path("spans.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        columns = sorted({key for row in summary for key in row})
        with writer.path("summary.csv").open("w", newline="", encoding="utf-8") as handle:
            csv_writer = csv.DictWriter(handle, fieldnames=columns)
            csv_writer.writeheader()
            csv_writer.writerows(summary)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results_root = Path(args.results_root)
    requested = [b.strip() for b in args.backends.split(",") if b.strip()]

    refusal = refuse_before_measuring(args.data_dir, results_root, requested)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 2

    backends, unavailable = working_backends(requested)
    for backend, reason in unavailable.items():
        print(f"backend {backend!r} cannot parse and is skipped: {reason}", file=sys.stderr)

    raw_dir = Path(args.data_dir) / "raw"
    spans, umath_shape, ugmath_shape, refusals = harvest_all(raw_dir)
    print(f"harvested {len(spans)} spans; sweeping backends {backends}", file=sys.stderr)
    records = measure(spans, backends)
    summary = summarise(records, backends)

    manifest = build_manifest(
        raw_dir,
        backends=backends,
        requested=requested,
        unavailable=unavailable,
        data_dir=str(args.data_dir),
        run_id=args.run_id,
        notes=json.dumps(
            {
                "detector_limits": DETECTOR_LIMITS,
                "parse_timeout_seconds": PARSE_TIMEOUT_SECONDS,
                "umath_answer_shape": umath_shape,
                "ugmath_answer_shape": ugmath_shape,
                "sources_measured": sorted({span.origin for span in spans}),
                "sources_refused": refusals,
            },
            ensure_ascii=False,
        ),
    )
    run_dir = results_root / EXPERIMENT_ID / manifest.run_id
    write_measurement(run_dir, manifest, records, summary)

    print(f"wrote {run_dir}", file=sys.stderr)
    for row in summary:
        print(
            f"  {row['origin']:16s} {row['backend']:6s} "
            f"parsed {row['n_parsed']}/{row['n_spans']}  "
            f"clean {row['n_parsed_clean']}/{row['n_spans']}",
            file=sys.stderr,
        )
    print(f"\nDetector limits recorded in the manifest: {DETECTOR_LIMITS}", file=sys.stderr)
    if refusals:
        print(
            "\nINCOMPLETE: "
            + "; ".join(refusals)
            + ". The manifest records which sources were measured; do not cite this "
            "run as covering the refused ones.",
            file=sys.stderr,
        )
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
