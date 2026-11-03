"""The leaf parser against hostile input, including the case D14 rests on.

The CLAIM_JSON decision (D14) is argued from a failure *mode*: a LaTeX parser
does not raise on linear-algebra notation, it returns the wrong expression, and a
silent misparse manufactures a VERIFIED that nothing backs. The defence is a
closed namespace --- "never a bare `sympify`, which resolves `N`, `E`, `I`,
`beta` to SymPy built-ins instead of symbols".

**That sentence had no test.** The parser does refuse all four; nothing said so,
and a widened `local_dict` or a switch back to `sympify` would have broken
nothing. Written after an audit found the parser holds against every probe
thrown at it: the value here is not the discovery but the pinning, because this
is the component where a defect produces a false VERIFIED rather than a crash.

The computational bombs are the one class that reaches the guards unrefused, and
that is deliberate: `evaluate=False` leaves them unevaluated so the cost lands in
the bounded simplification, where an overrun is ABSTAINED/TIMEOUT rather than a
hung run. The tests below assert the budget actually binds.
"""

from __future__ import annotations

import pytest

from linalg_rag.verification.guards import (
    check_premature_boolean,
    check_symbol_closure,
)
from linalg_rag.verification.leaves import LeafParseError, parse_leaf
from linalg_rag.verification.numeric import decide_zero
from linalg_rag.verification.symbols import (
    AlgebraicField,
    SymbolDeclaration,
    SymbolTable,
    SymbolType,
)
from linalg_rag.verification.timeouts import TimeLimitExceeded


def table(*names: str) -> SymbolTable:
    return SymbolTable(
        [SymbolDeclaration(name=n, type=SymbolType.SCALAR) for n in names],
        field=AlgebraicField.QQ,
    )


#: Names SymPy's own `sympify` resolves to built-ins rather than to symbols.
#: This is the list D14's argument names, plus the neighbours that behave the
#: same way. A claim saying `E = 2` means the symbol E, not Euler's number.
#:
#: **`pi` was in this list until D59** and is now the single exception: it is
#: named in the namespace on purpose, because `ANGLE_VALUE` could be checked and
#: never written without it. The property that replaces "it is refused" is
#: "a declaration cannot shadow it", pinned just below --- so the constant can
#: never quietly become a free symbol either way round.
SYMPY_BUILTINS = ["N", "E", "I", "beta", "oo", "zoo", "nan", "S", "Q", "gamma"]

#: Constructs that would be code execution, attribute access or indexing.
PYTHON_ESCAPES = [
    "__import__('os')",
    "eval('1')",
    "exec('x=1')",
    "open('/etc/passwd')",
    "globals()",
    "locals()",
    "type(x)",
    "Symbol('z')",
    "x.free_symbols",
    "().__class__",
    "x[0]",
]

#: Shapes that are not a single arithmetic expression.
NOT_AN_EXPRESSION = [
    "[x for x in (1,2)]",
    "1 if x else 2",
    "lambda: x",
    "{1:2}",
    "{1,2}",
    "(1,2)",
    "'testo'",
    "b'x'",
    "...",
    "True",
    "False",
    "None",
    "x == 1",
    "x < 1",
    "not x",
    "x and y",
    "x or y",
]

#: Operators outside the claim vocabulary. `^` is the one that would be silently
#: *wrong* rather than merely unsupported: it is exclusive-or here, so `2^3`
#: would be 1.
WRONG_OPERATORS = ["2^3", "x//2", "x%2", "x@y", "~x", "x<<2"]


class TestTheNamespaceIsClosed:
    @pytest.mark.parametrize("name", SYMPY_BUILTINS)
    def test_a_sympy_builtin_is_not_silently_a_constant(self, name: str) -> None:
        """The sentence D14's argument rests on, asserted.

        Undeclared, these must be refused --- not resolved to `EulerGamma`,
        `ImaginaryUnit`, `Infinity` or `NaN`, which is what a bare `sympify`
        does and what would let a claim mean something other than it says.
        """
        with pytest.raises(LeafParseError, match="undeclared name"):
            parse_leaf(name, table("x"))

    @pytest.mark.parametrize("name", SYMPY_BUILTINS)
    def test_declaring_the_name_makes_it_a_symbol_and_nothing_else(self, name: str) -> None:
        """The other half: a claim may legitimately call a symbol `I` or `N`,
        and when it declares one that is exactly what it gets."""
        parsed = parse_leaf(name, table(name))
        assert {str(s) for s in parsed.free_symbols} == {name}
        assert check_symbol_closure(parsed, table(name)) is None

    def test_pi_is_the_one_exception_and_cannot_be_shadowed(self) -> None:
        """D59, and both halves of it.

        The constant is reachable, because a claim about an angle has no other
        way to state its own answer; and a declaration of the same name is
        refused at declaration time, so the reading can never silently move
        from the number to a symbol.
        """
        parsed = parse_leaf("pi", table("x"))
        assert not parsed.free_symbols
        with pytest.raises(ValueError, match="reserved"):
            table("pi")

    @pytest.mark.parametrize("source", ["z", "A", "det", "rank", "alpha"])
    def test_an_undeclared_symbol_is_refused(self, source: str) -> None:
        """`det` and `rank` above all: an operator name read as a product of
        letters is the misparse class D14 was written about."""
        with pytest.raises(LeafParseError):
            parse_leaf(source, table("x", "y"))


class TestHostileSyntaxIsRefused:
    @pytest.mark.parametrize("source", PYTHON_ESCAPES)
    def test_python_escapes_are_refused(self, source: str) -> None:
        with pytest.raises(LeafParseError):
            parse_leaf(source, table("x", "y"))

    @pytest.mark.parametrize("source", NOT_AN_EXPRESSION)
    def test_a_non_expression_is_refused(self, source: str) -> None:
        with pytest.raises(LeafParseError):
            parse_leaf(source, table("x", "y"))

    @pytest.mark.parametrize("source", WRONG_OPERATORS)
    def test_an_operator_outside_the_vocabulary_is_refused(self, source: str) -> None:
        with pytest.raises(LeafParseError):
            parse_leaf(source, table("x", "y"))

    def test_the_refusal_is_always_a_leaf_parse_error(self) -> None:
        """Every refusal must be the one exception the caller routes to
        ABSTAINED. Any other type escapes as an ERROR about the maths, or
        crashes the run."""
        for source in PYTHON_ESCAPES + NOT_AN_EXPRESSION + WRONG_OPERATORS:
            try:
                parse_leaf(source, table("x", "y"))
            except LeafParseError:
                continue
            except Exception as unexpected:
                pytest.fail(f"{source!r} raised {type(unexpected).__name__}, not LeafParseError")
            else:
                pytest.fail(f"{source!r} was accepted")


class TestComputationalBombsAbstainRatherThanHang:
    """The one class that passes the parser, and why that is the right design."""

    @pytest.mark.parametrize("source", ["9**9**9", "10**10**10"])
    def test_the_bomb_parses_unevaluated(self, source: str) -> None:
        """`evaluate=True` would compute it during parsing, where a SIGALRM
        cannot help: the work happens inside CPython's integer power and no
        signal is delivered until it returns."""
        parsed = parse_leaf(source, table("x"))
        assert check_symbol_closure(parsed, table("x")) is None
        assert check_premature_boolean(parsed) is None

    @pytest.mark.parametrize("source", ["9**9**9", "(x+1)**(2**16)"])
    def test_the_budget_binds_on_the_bomb(self, source: str) -> None:
        """The mitigation, asserted rather than asserted-in-a-docstring: the
        cost lands behind the bounded simplification and overruns as a timeout."""
        with pytest.raises(TimeLimitExceeded):
            decide_zero(parse_leaf(source, table("x")), seconds=0.5)

    def test_a_bomb_that_cancels_is_still_decided(self) -> None:
        """Structural cancellation costs nothing, so the budget never comes into
        it --- the guard must not turn cheap work into an abstention."""
        parsed = parse_leaf("9**9**9 - 9**9**9", table("x"))
        assert decide_zero(parsed, seconds=5.0) is True
