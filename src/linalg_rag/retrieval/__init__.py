"""Embedding and retrieval: the stage this system is named after.

Until 2026-08-29 this package held nothing, and said so. That was correct while
the embedding model and the index were undecided --- RQ1 asks whether a chunking
ranking *survives a change of embedding model*, so committing the scaffold to
one would have fixed the variable it exists to vary. Both choices have since
been made and argued, and the seams they were reserved for are filled:

* :class:`~linalg_rag.retrieval.embeddings.SentenceTransformerEmbedder` --- a
  pinned multilingual checkpoint, run locally. Chosen over an API because the
  corpus is Italian, because RQ1 re-embeds it once per experimental cell, and
  because a pin returns the same vectors in six months.
* :class:`~linalg_rag.retrieval.exact_index.ExactNumpyRetriever` --- an
  exhaustive cosine search. Chosen over an approximate index on a validity
  argument, not a performance one: an ANN parameter changes *which* chunks come
  back, and which chunks come back is RQ1's dependent variable.
* :mod:`~linalg_rag.retrieval.index_policy` --- D45, finally applied. Worked
  solutions do not enter the index, and what the exclusion costs is counted,
  because on the GAL exercise book it removes most of the book.

**The heavy dependencies are optional and every import of them is lazy.** This
package imports on a machine with no torch and no numpy, both registry kinds
resolve there, and the test suite passes there. That is not a convenience: the
scripted embedder makes the whole path --- chunker, embedder, index, agent tool,
metrics --- exercisable without either, and it is the reason a missing extra
produces an error naming the extra rather than "unknown kind".

The classes are imported here eagerly so registration happens when the package
is imported, while the third-party imports inside them stay deferred.

A ``Retriever`` satisfies :class:`linalg_rag.protocols.AgentInvocable` as well:
retrieval is a tool the agent chooses to call, not a stage that always runs, and
RQ2 measures that choice.
"""

from linalg_rag.retrieval.embeddings import (
    EmbeddingBackendMissingError,
    SentenceTransformerEmbedder,
)
from linalg_rag.retrieval.exact_index import (
    ArrayBackendMissingError,
    ExactNumpyRetriever,
    IndexNotBuiltError,
)
from linalg_rag.retrieval.fusion import HybridRrfRetriever, fuse
from linalg_rag.retrieval.index_policy import (
    ExcludedRoleInIndexError,
    IndexExclusionReport,
    indexable_chunks,
)
from linalg_rag.retrieval.lexical import BM25Retriever, tokenise

__all__ = [
    "ArrayBackendMissingError",
    "BM25Retriever",
    "EmbeddingBackendMissingError",
    "ExactNumpyRetriever",
    "ExcludedRoleInIndexError",
    "HybridRrfRetriever",
    "IndexExclusionReport",
    "IndexNotBuiltError",
    "SentenceTransformerEmbedder",
    "fuse",
    "indexable_chunks",
    "tokenise",
]
