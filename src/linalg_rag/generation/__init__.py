"""Solution generation: prompt construction and response parsing.

`prompted.py` holds the implementation. Two constraints it inherits from the
thesis, and which any replacement inherits too:

* the parser must produce a ``Solution`` whose ``steps`` are individually
  verifiable, since step-level structure is what RQ3 measures against;
* nothing here may branch on which backend is configured. RQ5 compares
  open-source and commercial models at fixed architecture, and a prompt tuned
  per provider is a different architecture.

The formalisation step --- prose to ``FormalClaim`` --- also lives here. Its
intermediate representation is decided: the model emits
:attr:`linalg_rag.types.ClaimSyntax.CLAIM_JSON`, a structured claim declaring its
own operator and symbols, because a LaTeX parser was measured to misread
linear-algebra notation without raising (``docs/DECISIONS.md``, D14). A malformed
emission must therefore fail loudly here rather than reach the CAS. It does:
`PromptedSolutionGenerator` counts every emission it could not use and carries
the tally in the solution's provenance, and never repairs one into a claim.

**This package exports nothing on import**, deliberately. `prompted` pulls in
PyYAML and the verification schema, and `linalg_rag/__init__` imports nothing so
that a machine which only aggregates results needs neither. The registry imports
it on demand, for the `agent` stage alone.
"""

from __future__ import annotations

__all__: list[str] = []
