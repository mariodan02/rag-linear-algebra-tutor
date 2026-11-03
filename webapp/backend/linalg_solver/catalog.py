"""The course's own exercises, offered to the student instead of a blank box.

Typing a 3x3 matrix by hand is the fastest way to stop using a solver, and the
repository already holds 312 exercises from the course's exercise book, each
with its topic and its curated stratum (D30, D49). The app offers those: the
text shown is the book's, read at runtime from `eval_sets/gal/problems/`, which
is derived and gitignored --- so a clone without it simply has no catalogue, and
`scripts/build_gal_evalset.py` rebuilds it.

**The stratum shown is the curated one**, because these items have one; a
problem the student types has none and says so. **The text is shown and never
written**: the app writes no file at all.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from linalg_rag.evaluation.gal_evalset import load_gal_items
from linalg_rag.evaluation.gal_harness import load_problem_text
from linalg_rag.evaluation.syllabus import load_checklist
from linalg_rag.types import FrozenModel, VerifiabilityStratum

__all__ = [
    "DEFAULT_CHECKLIST",
    "DEFAULT_ITEMS",
    "KIND_LABEL",
    "STRATUM_LABEL",
    "TOPIC_LABEL",
    "Exercise",
    "load_catalog",
    "syllabus_names",
    "topics",
]

DEFAULT_ITEMS = Path("eval_sets/gal/items.yaml")
DEFAULT_CHECKLIST = Path("eval_sets/syllabus/checklist.yaml")

#: The three kinds the course's checklist distinguishes.
KIND_LABEL: Mapping[str, str] = {
    "theorem": "teorema",
    "definition": "definizione",
    "method": "metodo",
}

#: The five topic slugs the exercise book's parts carry, as a person reads them.
TOPIC_LABEL: Mapping[str, str] = {
    "matrici_e_sistemi_lineari": "Matrici e sistemi lineari",
    "spazi_vettoriali_ed_euclidei": "Spazi vettoriali ed euclidei",
    "omomorfismi_e_diagonalizzazione": "Omomorfismi e diagonalizzazione",
    "il_piano_cartesiano_rette_e_coniche": "Il piano cartesiano: rette e coniche",
    "lo_spazio_cartesiano_rette_e_piani": "Lo spazio cartesiano: rette e piani",
}

STRATUM_LABEL: Mapping[VerifiabilityStratum, str] = {
    VerifiabilityStratum.FULLY: "pienamente verificabile",
    VerifiabilityStratum.PARTIALLY: "parzialmente verificabile",
    VerifiabilityStratum.NOT: "non verificabile da SymPy",
}


class Exercise(FrozenModel):
    """One exercise of the course, with the text the student reads.

    `syllabus_refs` and `solution` are what the app offers as help, and both are
    the book's own: the results its author cites in the solution (D31, D55) and
    the worked solution itself. Nothing here is generated, so a hint cannot be a
    hallucination --- it is either in the book or absent.
    """

    item_id: str
    topic: str
    stratum: VerifiabilityStratum
    #: The book's own statement, LaTeX as authored. Shown, never stored.
    text: str
    #: Checklist ids the book's solution cites: the results this exercise uses.
    syllabus_refs: tuple[str, ...] = ()
    #: The book's worked solution, where it has one (307 of 312 items).
    solution: str | None = None

    def hints(self, names: Mapping[str, tuple[str, str]]) -> list[str]:
        """The results the book itself invokes here, named as the syllabus names them."""
        listed = []
        for ref in self.syllabus_refs:
            name, kind = names.get(ref, (ref.replace("_", " "), ""))
            listed.append(f"{name} ({KIND_LABEL.get(kind, kind)})" if kind else name)
        return listed

    @property
    def topic_label(self) -> str:
        return TOPIC_LABEL.get(self.topic, self.topic)

    @property
    def stratum_label(self) -> str:
        return STRATUM_LABEL[self.stratum]

    def summary(self, width: int = 90) -> str:
        """A one-line title for a menu: the first real sentence of the statement."""
        from linalg_solver.latex_display import plain_text

        flat = " ".join(plain_text(self.text).split())
        return flat if len(flat) <= width else flat[: width - 1].rstrip() + "…"


def load_catalog(
    items_path: Path = DEFAULT_ITEMS, *, content_root: Path | None = None
) -> list[Exercise]:
    """Every exercise whose text is on this machine, in the set's own order.

    An item whose file is missing is skipped rather than raised on: the texts are
    derived, so a fresh clone has none until the builder runs, and the app must
    still open.
    """
    root = content_root if content_root is not None else items_path.parent
    catalogue = []
    for item in load_gal_items(items_path):
        try:
            text = load_problem_text(item, root)
        except OSError:
            continue
        solution = None
        if item.reference_solution_ref is not None:
            try:
                solution = (root / item.reference_solution_ref.relative_path).read_text(
                    encoding="utf-8"
                )
            except OSError:
                solution = None
        catalogue.append(
            Exercise(
                item_id=item.item_id,
                topic=item.topic,
                stratum=item.stratum,
                text=text,
                syllabus_refs=item.syllabus_refs,
                solution=solution,
            )
        )
    return catalogue


def syllabus_names(path: Path = DEFAULT_CHECKLIST) -> dict[str, tuple[str, str]]:
    """`id -> (name, kind)` from the course's checklist, or nothing if it is absent.

    The checklist is signed by the author against the lecturer's own index (D26),
    which is why it can be shown to a student as "what this exercise uses".
    """
    try:
        checklist = load_checklist(path)
    except (OSError, ValueError):
        return {}
    return {entry.id: (entry.name, entry.kind.value) for entry in checklist.entries}


def topics(catalogue: Sequence[Exercise]) -> list[tuple[str, str, int]]:
    """The topics present, as `(slug, label, how many)`, in the book's order."""
    seen: dict[str, int] = {}
    for exercise in catalogue:
        seen[exercise.topic] = seen.get(exercise.topic, 0) + 1
    return [(slug, TOPIC_LABEL.get(slug, slug), n) for slug, n in seen.items()]
