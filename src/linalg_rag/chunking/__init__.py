"""Chunking strategies --- the subject of RQ1.

``FixedSizeChunker`` is the baseline; ``UnitAwareChunker`` is the treatment, in
two arms (``unit_atomic`` and ``unit_couples``) selected by its
``preserve_couples`` flag. All three are implemented here in full.

Any chunker added to this package must populate ``contained_units`` and
``severed_units`` on the chunks it emits (see
:mod:`linalg_rag.chunking.boundaries`): boundary damage is a measurement, not a
diagnostic, and it cannot be reconstructed afterwards from chunk text alone.

It must also honour ``regions`` (see :mod:`linalg_rag.chunking.regions`), which
is how D45 keeps worked solutions out of the index. Excluding them *before*
chunking rather than dropping the chunks afterwards is not a refinement: the
after-the-fact version removed 64% to 91% of chunks depending on the size, so
the exclusion grew with the arm and was confounded with the comparison RQ1
exists to make.
"""

from __future__ import annotations

from linalg_rag.chunking.boundaries import classify_units
from linalg_rag.chunking.couples import Couple, couple_spans
from linalg_rag.chunking.fixed_size import FixedSizeChunker
from linalg_rag.chunking.regions import indexable_regions, merge_spans
from linalg_rag.chunking.unit_aware import UnitAwareChunker

__all__ = [
    "Couple",
    "FixedSizeChunker",
    "UnitAwareChunker",
    "classify_units",
    "couple_spans",
    "indexable_regions",
    "merge_spans",
]
