"""Symbol declarations: the table a claim's leaves are parsed against.

This is the half of the claim grammar that makes the D14 guards expressible. A
claim declares every name it uses, so "the parse produced a symbol nobody
declared" becomes a decidable question. Raw LaTeX carries no such table, which
is why a misparse there stays silent (D14).

Two choices here are load-bearing rather than stylistic:

* **Matrix symbols are never commutative.** A plain ``Symbol`` commutes, so
  ``Ne(A*B, B*A)`` evaluates to ``False`` --- SymPy *refutes* matrix
  non-commutativity, which is both true and one of the first things the course
  teaches. ``MatrixSymbol`` carries a shape and does not commute.
* **Matrices and vectors must declare their dimensions.** An earlier version
  fell back to a shapeless non-commutative ``Symbol``, which preserved
  non-commutativity but broke the shape guard in both directions: the shapeless
  symbol passed a ``SCALAR`` expectation and failed a ``MATRIX`` one, because
  nothing downstream could tell what it was. Requiring the shape removes the
  ambiguity rather than papering over it. A claim about a matrix of unstated
  size is a general statement, and general statements are the NOT-verifiable
  stratum (§2.7.3), not something the CAS was going to decide.
* **The field has no default.** Rank, invertibility and above all
  diagonalisability are field-dependent --- a real matrix can be diagonalisable
  over ``CC`` and not over ``RR``. A default would become a hidden constant
  inside a reported number (D15).
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Self

from pydantic import Field as PydanticField
from pydantic import model_validator
from sympy import MatrixSymbol, Symbol

from linalg_rag.types import FrozenModel

__all__ = [
    "RESERVED_NAMES",
    "AlgebraicField",
    "SymbolDeclaration",
    "SymbolTable",
    "SymbolType",
    "UnsupportedFieldError",
]

# Names the leaf parser needs in scope for the numeric and structural
# constructors its transformations emit. A declared symbol of the same name
# would shadow the constructor -- a claim declaring `Integer` made every number
# in it unparseable -- so the collision is refused at declaration time, where
# the message can say why, rather than surfacing as "'Symbol' object is not
# callable" from inside the parser.
RESERVED_NAMES: frozenset[str] = frozenset(
    {
        # numeric and structural constructors the transformations emit
        "Integer", "Float", "Rational", "Add", "Mul", "Pow",
        "Eq", "Ne", "Lt", "Le", "Gt", "Ge",
        # the functions a leaf may call: reserved so that a declaration cannot
        # shadow one and put something else in a call position
        "sqrt", "Abs", "exp", "log", "sin", "cos", "tan", "asin", "acos", "atan",
        # `pi` is a VALUE rather than a constructor, and it is reserved for the
        # opposite reason to the rest: a declaration shadowing it would turn the
        # constant into a free symbol and an angle of pi/2 into an angle of
        # "some symbol over two" --- silently, which is the failure mode the
        # closed namespace exists to prevent (D59).
        "pi",
    }
)  # fmt: skip


class SymbolType(StrEnum):
    """What kind of object a declared name denotes.

    The geometric types are declared but **not** injected into leaf parsing: a
    line is a claim-level operand described by a descriptor (D15), not something
    that can appear inside a scalar expression. Declaring them anyway keeps one
    symbol table per claim instead of two.
    """

    SCALAR = "scalar"
    VECTOR = "vector"
    MATRIX = "matrix"
    POINT = "point"
    LINE = "line"
    PLANE = "plane"
    CONIC = "conic"


_ALGEBRAIC_TYPES = frozenset({SymbolType.SCALAR, SymbolType.VECTOR, SymbolType.MATRIX})


class AlgebraicField(StrEnum):
    """The field a claim is stated over. Always declared, never defaulted."""

    ZZ = "ZZ"
    QQ = "QQ"
    RR = "RR"
    CC = "CC"
    # Prime fields appear in the course's opening chapter on algebraic
    # structures. They are declarable so an item can say so honestly, but leaf
    # parsing refuses them (see UnsupportedFieldError): SymPy's assumption
    # system cannot express "element of GF(p)", and silently parsing such a
    # claim over QQ would compute the wrong thing without saying so.
    GF = "GF"


# Assumptions attached to a scalar symbol, per field. These reach `simplify`,
# so they change what the CAS can decide: `sqrt(x**2) == x` is decidable when x
# is known non-negative and not otherwise.
_FIELD_ASSUMPTIONS: Mapping[AlgebraicField, Mapping[str, bool]] = {
    AlgebraicField.ZZ: {"integer": True},
    AlgebraicField.QQ: {"rational": True},
    AlgebraicField.RR: {"real": True},
    AlgebraicField.CC: {"complex": True},
}


class UnsupportedFieldError(Exception):
    """Raised when a claim is stated over a field the leaf parser cannot model.

    Callers turn this into ABSTAINED with ``UNSUPPORTED_CLAIM_KIND``. It is not
    an error in the claim: the claim may be perfectly correct and simply outside
    what this instrument can decide.
    """


class SymbolDeclaration(FrozenModel):
    """One declared name, with the shape needed to build it."""

    name: str
    type: SymbolType
    rows: int | None = PydanticField(default=None, ge=1)
    cols: int | None = PydanticField(default=None, ge=1)

    @model_validator(mode="after")
    def _check_shape(self) -> Self:
        if not self.name or not self.name.isidentifier():
            raise ValueError(f"symbol name must be a Python identifier: {self.name!r}")
        if unicodedata.normalize("NFKC", self.name) != self.name:
            # Python normalises identifiers to NFKC when it tokenises, so a name
            # that is not already in that form is *not* the name the parser will
            # look up. Declaring both `fi` and the ligature `ﬁ` produced two
            # distinct declarations that resolved to one and the same symbol,
            # silently conflating two different variables. The duplicate check
            # cannot catch it, because the names differ until the tokeniser sees
            # them.
            raise ValueError(
                f"symbol name {self.name!r} is not in Unicode NFKC form, which is what "
                f"Python's tokeniser will normalise it to "
                f"({unicodedata.normalize('NFKC', self.name)!r}). Two names that differ "
                "only before normalisation would silently become one symbol"
            )
        if self.name in RESERVED_NAMES:
            raise ValueError(
                f"{self.name!r} is reserved: the leaf parser resolves it to a numeric "
                "constructor, and a symbol of that name would shadow it and break "
                "number parsing for the whole claim"
            )
        if self.type is SymbolType.VECTOR and self.cols is not None and self.cols != 1:
            raise ValueError("a vector declares cols=1 or leaves it unset")
        if self.type is SymbolType.SCALAR and (self.rows is not None or self.cols is not None):
            raise ValueError("a scalar has no rows or cols")
        if self.type is SymbolType.MATRIX and (self.rows is None or self.cols is None):
            raise ValueError(
                "a matrix must declare rows and cols. A shapeless matrix symbol cannot "
                "be told from a scalar downstream, so the shape guard would pass a "
                "matrix where a scalar was expected and reject it where a matrix was"
            )
        if self.type is SymbolType.VECTOR and self.rows is None:
            raise ValueError("a vector must declare rows (its length)")
        return self


class SymbolTable:
    """The namespace one claim's leaves are parsed against.

    Built once per claim. ``namespace()`` is deliberately the *only* way in:
    handing the parser anything wider is how ``N``, ``E`` and ``beta`` resolve
    to SymPy built-ins instead of to symbols (D14).
    """

    def __init__(
        self,
        declarations: Sequence[SymbolDeclaration],
        *,
        field: AlgebraicField,
    ) -> None:
        # Refused for the *table*, not per declaration. The check used to sit in
        # `_build`, which only runs once per declared symbol --- so a claim over
        # `field: GF` that declared no symbols, which is every purely numeric
        # one, sailed past it and was decided over the rationals while saying it
        # was over a prime field. That is the silent-wrong-answer the refusal
        # exists to prevent, and it was reachable by the commonest shape of
        # claim.
        if field is AlgebraicField.GF:
            raise UnsupportedFieldError(
                "claims over GF(p) are not supported: SymPy's assumption system cannot "
                "express membership of a prime field, so deciding one over QQ would "
                "compute a different thing without saying so. The claim is not wrong; "
                "this instrument cannot read it"
            )

        names = [d.name for d in declarations]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"duplicate symbol declarations: {duplicates}")

        self.field = field
        self.declarations: tuple[SymbolDeclaration, ...] = tuple(declarations)
        self._namespace: dict[str, Any] = {}
        for declaration in declarations:
            if declaration.type in _ALGEBRAIC_TYPES:
                self._namespace[declaration.name] = self._build(declaration)

    def _build(self, declaration: SymbolDeclaration) -> Any:
        # GF is refused in __init__, before any declaration is built, so nothing
        # reaches here over a prime field.
        if declaration.type is SymbolType.SCALAR:
            return Symbol(declaration.name, **_FIELD_ASSUMPTIONS[self.field])

        # Shapes are guaranteed present by SymbolDeclaration's validator.
        cols = 1 if declaration.type is SymbolType.VECTOR else declaration.cols
        return MatrixSymbol(declaration.name, declaration.rows, cols)

    def namespace(self) -> Mapping[str, Any]:
        """The declared algebraic names, and nothing else."""
        return dict(self._namespace)

    def declared_names(self) -> frozenset[str]:
        return frozenset(self._namespace)

    def scalar_symbols(self) -> tuple[Symbol, ...]:
        """The declared SCALAR names, as SymPy symbols, in declaration order.

        Solving needs to know what to solve *for*, and the claim already says
        it: the unknowns are the scalars it declared. Reading them off the
        expression instead would take whatever survived parsing, which is how a
        constant gets solved for.
        """
        return tuple(value for value in self._namespace.values() if isinstance(value, Symbol))

    def __contains__(self, name: object) -> bool:
        return name in self._namespace
