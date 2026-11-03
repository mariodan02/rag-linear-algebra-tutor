"""Shared fixtures.

**All fixture content is synthetic.** No corpus text, no exercise from the GAL
course, no reference solution appears anywhere in this directory. The synthetic
text below is written to be obviously artificial (placeholder wording, trivial
2x2 matrices) so it cannot be mistaken for extracted material, and no number in
any fixture represents a measurement.
"""

from __future__ import annotations

import pytest

from linalg_rag.types import (
    ComponentProvenance,
    ExtractedUnit,
    SourceDocument,
    StructuralRole,
)

# Synthetic stand-in for extracted text. Deliberately flat and repetitive: this
# is a coordinate system for offset arithmetic, not a sample of the corpus.
SYNTHETIC_TEXT = (
    "SYNTHETIC DEFINITION ONE: a placeholder definition of a placeholder object.\n"
    "\n"
    "SYNTHETIC THEOREM ONE: for the synthetic 2x2 matrix [[1, 0], [0, 1]], the "
    "placeholder property holds.\n"
    "\n"
    "SYNTHETIC PROOF ONE: placeholder proof body, deliberately not a real argument.\n"
)


@pytest.fixture
def provenance() -> ComponentProvenance:
    return ComponentProvenance(
        component="test",
        implementation="tests.conftest",
        config_hash="0" * 64,
    )


@pytest.fixture
def document() -> SourceDocument:
    return SourceDocument(
        document_id="synthetic-doc",
        relative_path="raw/synthetic.txt",
        # Not a checksum of anything: a syntactically valid placeholder digest.
        sha256="0" * 64,
        page_count=1,
        title="Synthetic Fixture Document (not a real source)",
    )


@pytest.fixture
def synthetic_text() -> str:
    return SYNTHETIC_TEXT


@pytest.fixture
def units() -> list[ExtractedUnit]:
    """Three units over ``SYNTHETIC_TEXT``, one per blank-line-separated block.

    Offsets are located in the text rather than typed in, so the fixture cannot
    drift out of sync with the string above and a failing boundary test points at
    the boundary logic.
    """
    roles = (StructuralRole.DEFINITION, StructuralRole.THEOREM, StructuralRole.PROOF)
    blocks = [block for block in SYNTHETIC_TEXT.split("\n\n") if block.strip()]
    assert len(blocks) == len(roles)

    made: list[ExtractedUnit] = []
    cursor = 0
    for index, (block, role) in enumerate(zip(blocks, roles)):
        start = SYNTHETIC_TEXT.index(block, cursor)
        end = start + len(block)
        cursor = end
        made.append(
            ExtractedUnit(
                unit_id=f"synthetic-doc:u{index}",
                document_id="synthetic-doc",
                text=block,
                char_start=start,
                char_end=end,
                page_start=1,
                page_end=1,
                role=role,
                role_confidence=0.5,
                inference_method="fixture:hand-specified",
            )
        )
    return made
