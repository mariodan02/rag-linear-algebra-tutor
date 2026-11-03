"""The retrieval index never sees a worked solution (D45).

The GAL exercise book is corpus and evaluation source at once. What makes the
exclusion checkable rather than aspirational is that it is stated once, over a
role the extractor already assigns from markup, and that the exercise book's own
role map is pinned here: if `proof` ever stopped mapping to `WORKED_SOLUTION` in
that book, the exclusion would still be "enforced" and would let every solution
through.
"""

from __future__ import annotations

from linalg_rag.ingestion.latex import DEFAULT_ROLE_MAP, EXERCISE_BOOK_ROLE_MAP
from linalg_rag.types import INDEX_EXCLUDED_ROLES, StructuralRole


class TestWhatIsExcluded:
    def test_worked_solutions_are_excluded(self) -> None:
        assert StructuralRole.WORKED_SOLUTION in INDEX_EXCLUDED_ROLES

    def test_the_exercise_book_routes_its_solutions_into_the_exclusion(self) -> None:
        """The book solves in `proof`, so that mapping is what the rule rests on."""
        assert EXERCISE_BOOK_ROLE_MAP["proof"] in INDEX_EXCLUDED_ROLES

    def test_a_theorem_proof_is_not_excluded(self) -> None:
        """D45 excludes answers to exercises, not the material to reason from.

        The theory book's `proof` is a different role by construction; excluding
        it would strip the corpus of exactly what the system is meant to use.
        """
        assert DEFAULT_ROLE_MAP["proof"] is StructuralRole.PROOF
        assert DEFAULT_ROLE_MAP["proof"] not in INDEX_EXCLUDED_ROLES

    def test_nothing_else_is_excluded(self) -> None:
        """Widening this set changes what every retrieval number measures.

        A role added here silently shrinks the corpus for RQ1, RQ2 and RQ4 alike,
        so the set is pinned exactly rather than merely containing what it must.
        """
        assert frozenset({StructuralRole.WORKED_SOLUTION}) == INDEX_EXCLUDED_ROLES

    def test_the_questions_stay_in_the_corpus(self) -> None:
        """Retrieving a problem statement hands the system nothing new."""
        for role in (
            StructuralRole.PROBLEM_STATEMENT,
            StructuralRole.EXERCISE,
            StructuralRole.EXAMPLE,
            StructuralRole.DEFINITION,
            StructuralRole.THEOREM,
        ):
            assert role not in INDEX_EXCLUDED_ROLES
