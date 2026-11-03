#!/usr/bin/env python3
"""What each precision target costs, for the judge-versus-human audit sample.

    python scripts/audit_sample_size.py
    python scripts/audit_sample_size.py --population 150 --confidence 0.95

`docs/ANNOTATION-PROTOCOL.md` §4 and §5 leave two sizes OPEN, and the reason
given is exact: choosing them needs an expected disagreement rate, and this
repository has measured none --- no stratified run has ever been executed (D35).

**This script does not supply the missing measurement.** It removes the need for
one in the direction that is safe: sized at ``p = 0.5`` a proportion is at its
maximum variance, so the n it returns is an upper bound whatever the true
agreement turns out to be. A person still chooses the precision target and the
annotation budget --- what changes is that the choice now has its cost beside it
instead of being deferred for a number nobody can produce yet.

**What it computes.** The half-width of a Wald interval for a proportion at a
declared confidence, with the finite-population correction: the audit samples
*from* a scored set of known size, so the infinite-population formula overstates
what is needed --- badly, once n approaches N.

    n0 = z^2 p (1 - p) / w^2          n = n0 / (1 + (n0 - 1) / N)

**What it deliberately does not compute.** A sample size for Cohen's kappa. Its
standard error depends on the marginal prevalences of the labels, which is
exactly the quantity nobody has measured, and a table produced under an assumed
prevalence would read as a requirement while being an assumption. The protocol's
double-coded subset is sized against the same agreement proportion, and §5 says
in prose that kappa is what gets reported from it.
"""

from __future__ import annotations

import argparse
import math

#: Two-sided normal quantiles, for the confidences anyone actually reports.
#: A table rather than a call into `scipy`: the dependency is not in this project
#: and three values do not justify adding one.
_Z = {0.90: 1.6449, 0.95: 1.9600, 0.99: 2.5758}

#: The proportion the sample is sized at. 0.5 maximises p(1-p), so every n below
#: is the worst case: the true agreement can only make the interval narrower.
WORST_CASE_PROPORTION = 0.5


def sample_size(half_width: float, *, population: int | None, confidence: float, p: float) -> int:
    """How many coded items an interval of this half-width needs.

    Rounded **up**: a fractional item is a whole item, and rounding down would
    quietly widen the interval the caller asked for.
    """
    if not 0 < half_width < 1:
        raise ValueError(f"a half-width is a proportion strictly between 0 and 1, got {half_width}")
    if confidence not in _Z:
        raise ValueError(f"no quantile recorded for confidence {confidence}; have {sorted(_Z)}")
    z = _Z[confidence]
    unbounded = z**2 * p * (1 - p) / half_width**2
    if population is None:
        return math.ceil(unbounded)
    corrected = unbounded / (1 + (unbounded - 1) / population)
    return min(population, math.ceil(corrected))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--population",
        type=int,
        action="append",
        default=None,
        help="size of the scored set the audit samples from (repeatable)",
    )
    parser.add_argument("--confidence", type=float, default=0.95, choices=sorted(_Z))
    parser.add_argument(
        "--proportion",
        type=float,
        default=WORST_CASE_PROPORTION,
        help="expected agreement; the default is the worst case and needs no measurement",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # The three sets RQ3 scores, plus the unbounded case for reference.
    populations = args.population or [150, 312, 1488]
    print(
        f"agreement sized at p={args.proportion} "
        f"({'worst case' if args.proportion == WORST_CASE_PROPORTION else 'ASSUMED'}), "
        f"confidence {args.confidence:.0%}\n"
    )
    header = "  ±half-width   " + "".join(f"N={n:<8}" for n in populations) + "unbounded"
    print(header)
    print("  " + "-" * (len(header) - 2))

    def needed(half_width: float, population: int | None) -> int:
        return sample_size(
            half_width, population=population, confidence=args.confidence, p=args.proportion
        )

    for half_width in (0.20, 0.15, 0.10, 0.075, 0.05):
        row = "".join(f"{needed(half_width, n):<10}" for n in populations)
        print(f"  ±{half_width:<12.3f} {row}{needed(half_width, None)}")
    print(
        "\nRead a row as: to report the agreement rate to within that half-width, "
        "this many items must be coded.\nThe protocol requires the size to be fixed "
        "BEFORE coding starts (§4), so the row is chosen here and\nwritten into "
        "docs/ANNOTATION-PROTOCOL.md --- never after the run, which would be a size "
        "chosen for its result."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
