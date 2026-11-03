"""Which curated artefact needs which gate, written down once.

`docs/DECISIONS.md` (open-questions index, §12) records the problem this closes:
sixteen loaders, and the gating is inconsistent --- partly for principled reasons and partly because
nobody wrote the table, so **"not needed" and "forgotten" look alike**. A new
loader is then written by imitating whichever neighbour it was copied from.

Two gates, and they answer different questions:

* **draft opt-in** --- may a caller use this artefact while it still declares
  itself provisional? The flag is the point: it puts in the *configuration* the
  fact that the instrument is not validated, so a figure produced under it
  carries that in its manifest rather than in somebody's memory.
* **signature** --- must a person have put their name on it (`validated_by`,
  `validated_on`) before it loads at all? Required where the artefact *is* a
  judgement somebody has to own; absent where the validation was done elsewhere
  and can be cited.

**This table records the state, and the reason for it.** Every entry now cites a
decision: D80 closed the last two, which had said `REVIEW` --- the marker for a
gate nobody had argued. The question underneath was *which artefacts require a
person to put their name, and which need only declare where they came from*, and
the answer is that one signs what someone can actually vouch for: required where
a person can read and answer for the artefact, absent where signing would assert
something nobody knows.

`REVIEW` stays in the vocabulary because the next artefact will arrive without an
argument, and `tests/test_curation_gates.py` keeps the check honest by planting
one --- there is no live case left for it to find.

`tests/test_curation_gates.py` holds the table against the code, so a loader
that grows or loses a gate fails here rather than in six months.
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = ["CURATION_GATES", "CurationGate"]


class CurationGate(NamedTuple):
    """One curated artefact and the two gates its loader applies."""

    #: Dotted module path and the callable that reads it.
    loader: str
    #: The versioned file, as a repository-relative path or a glob.
    artefact: str
    #: Whether a caller may use a provisional/draft copy by passing a flag.
    draft_opt_in: bool
    #: Whether loading refuses an artefact nobody has signed.
    signature_required: bool
    #: Why it is gated that way. A decision id where one argues it; `REVIEW`
    #: where nobody has, which is a question for the author and not a defect.
    rationale: str


#: The gates, as they are --- not as they should be. Reading it top to bottom is
#: the audit §12 asks for.
CURATION_GATES: tuple[CurationGate, ...] = (
    CurationGate(
        loader="evaluation.syllabus.load_checklist",
        artefact="eval_sets/syllabus/checklist.yaml",
        draft_opt_in=True,
        signature_required=True,
        rationale=(
            "D26: harvested from the book's index, so it over-covers the curriculum and "
            "under-matches on wording. Every figure scored against it carries the caveat, "
            "and the instructor's corrected list replaces it."
        ),
    ),
    CurationGate(
        loader="evaluation.didactic.load_didactic_rubric",
        artefact="eval_sets/didactic/rubric.yaml",
        draft_opt_in=True,
        signature_required=True,
        rationale=(
            "D123: the eleven-indicator grid Chapter 2 declares, reconstructed from that "
            "chapter because the baseline study is not in this repository, and extended "
            "to matrix-dense content it never covered. A signature claims someone read "
            "the study and checked the definitions against it."
        ),
    ),
    CurationGate(
        loader="evaluation.notation.load_notation_rubric",
        artefact="eval_sets/notation/rubric.yaml",
        draft_opt_in=True,
        signature_required=True,
        rationale=(
            "D74: adopted and signed. The conventions were measured from the two books "
            "and the course's instructor wrote both of them, so they are hers and the "
            "figure is about the course --- an identity rather than a document, which "
            "is why a person still had to own it. The draft opt-in stays for the next "
            "rubric, not for this one (D50 built it as a draft and D74 closed that)."
        ),
    ),
    CurationGate(
        loader="evaluation.strata.load_stratification",
        artefact="eval_sets/{umath,ugmath}/strata.yaml",
        draft_opt_in=False,
        signature_required=True,
        rationale=(
            "D49: a stratum is a claim about what can be certified (2.7.3), so there is "
            "no honest way to run 'provisionally' --- the partition would move the "
            "instrument. It refuses rather than offering an opt-in."
        ),
    ),
    CurationGate(
        loader="evaluation.gal_evalset.load_gal_items",
        artefact="eval_sets/gal/items.yaml",
        draft_opt_in=False,
        signature_required=True,
        rationale="D30: here the evaluation set *is* the experiment, so a draft run is no run.",
    ),
    CurationGate(
        loader="evaluation.relevance.load_relevance",
        artefact="eval_sets/gal/relevance.yaml",
        draft_opt_in=False,
        signature_required=False,
        rationale=(
            "D55: the judgements are the book author's own citations, so the validation "
            "was done by him and is cited rather than re-performed. The provenance "
            "vocabulary is closed, which is what keeps that claim checkable."
        ),
    ),
    CurationGate(
        loader="evaluation.attribution.load_attribution_rule",
        artefact="eval_sets/attribution/cues_{it,en}.yaml",
        draft_opt_in=True,
        signature_required=False,
        rationale=(
            "D80: no signature, and NOT as a deferral. D37 ships these `provenance: draft` "
            "because the baseline paper is not in this repository and the cues were "
            "written rather than transcribed --- so nobody can vouch that they mirror the "
            "baseline, and a signature would assert something false. The draft flag is "
            "already the honest state. If the paper arrives the provenance becomes "
            "`baseline_mirrored` and the question reopens then."
        ),
    ),
    CurationGate(
        loader="models.llm_judge.load_rubric",
        artefact="eval_sets/judge/rubric.yaml",
        draft_opt_in=True,
        signature_required=False,
        rationale=(
            "D80: a signature IS required here, and is not yet obtainable --- which is a "
            "sequence, not an open question. D24 wants the rubric validated against human "
            "coding, and that coding is the audit that closes RQ3; the signature comes "
            "after it. Until then the draft flag records exactly what is missing. This is "
            "the entry the cues above look identical to and are not: there a signature "
            "could never be given, here it cannot be given YET."
        ),
    ),
    CurationGate(
        loader="generation.prompted.load_prompt",
        artefact="prompts/generation/*.yaml",
        draft_opt_in=True,
        signature_required=False,
        rationale=(
            "D48: a prompt is part of the architecture RQ5 holds fixed, so what matters "
            "is that it is versioned and digested into the config hash. It is an "
            "instrument rather than a judgement, so no signature. The judge's rubric is "
            "unsigned on a different argument and not this one (D80): there a signature "
            "IS required and is not yet obtainable, which is a sequence rather than an "
            "exemption. This cross-reference used to point at a REVIEW entry that D80 "
            "removed."
        ),
    ),
    CurationGate(
        loader="evaluation.eval_sets.load_eval_set",
        artefact="eval_sets/*/eval_set.yaml",
        draft_opt_in=False,
        signature_required=False,
        rationale=(
            "D51: metadata describing what a set is and what one scored row counts. It "
            "asserts nothing a person could be wrong about --- the sets it names carry "
            "their own gates --- and it refuses a placeholder identifier by shape."
        ),
    ),
)
