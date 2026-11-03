"""Leaf parser and guards.

Every fixture here is written by hand. No corpus text and no benchmark item
appears in this file: the suite runs in CI, where the corpus cannot exist.

The cases that matter are the ones where a permissive parser *succeeds* with the
wrong meaning. Those are asserted as refusals, because a refusal becomes
ABSTAINED while a wrong success becomes a fabricated VERIFIED.
"""

from __future__ import annotations

import pytest
import sympy
from pydantic import ValidationError
from sympy import Basic, MatrixSymbol, Ne, Rational, Symbol, simplify
from sympy.logic.boolalg import BooleanAtom, BooleanFalse

from linalg_rag.types import AbstentionReason
from linalg_rag.verification.guards import (
    ExpectedShape,
    GuardName,
    abstention_for,
    check_premature_boolean,
    check_relation_arity,
    check_shape_conformity,
    check_symbol_closure,
    run_guards,
)
from linalg_rag.verification.leaves import LeafParseError, parse_leaf, parse_matrix
from linalg_rag.verification.symbols import (
    AlgebraicField,
    SymbolDeclaration,
    SymbolTable,
    SymbolType,
    UnsupportedFieldError,
)


def scalar_table(*names: str, field: AlgebraicField = AlgebraicField.QQ) -> SymbolTable:
    return SymbolTable(
        [SymbolDeclaration(name=n, type=SymbolType.SCALAR) for n in names], field=field
    )


def matrix_table(name: str = "A", rows: int = 2, cols: int = 2) -> SymbolTable:
    return SymbolTable(
        [SymbolDeclaration(name=name, type=SymbolType.MATRIX, rows=rows, cols=cols)],
        field=AlgebraicField.QQ,
    )


class TestSymbolTable:
    def test_scalar_carries_field_assumptions(self) -> None:
        table = SymbolTable(
            [SymbolDeclaration(name="x", type=SymbolType.SCALAR)], field=AlgebraicField.RR
        )
        assert table.namespace()["x"].is_real is True

    def test_matrix_symbols_do_not_commute(self) -> None:
        """The measured failure: commuting symbols refute matrix non-commutativity."""
        table = SymbolTable(
            [
                SymbolDeclaration(name="A", type=SymbolType.MATRIX, rows=2, cols=2),
                SymbolDeclaration(name="B", type=SymbolType.MATRIX, rows=2, cols=2),
            ],
            field=AlgebraicField.QQ,
        )
        A, B = table.namespace()["A"], table.namespace()["B"]
        assert not isinstance(Ne(A * B, B * A), BooleanAtom)
        # The contrast, stated so the reason for MatrixSymbol is visible here:
        # with commutative symbols the CAS refutes a true statement outright.
        a, b = Symbol("a"), Symbol("b")
        assert Ne(a * b, b * a) == BooleanFalse()

    def test_matrix_without_a_shape_is_refused(self) -> None:
        """A shapeless matrix symbol could not be told from a scalar downstream.

        It passed an `ExpectedShape.SCALAR` expectation and failed a `MATRIX`
        one --- wrong in both directions. Requiring the shape removes the
        ambiguity instead of papering over it.
        """
        with pytest.raises(ValidationError, match="rows and cols"):
            SymbolDeclaration(name="A", type=SymbolType.MATRIX)

    def test_vector_without_a_length_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="rows"):
            SymbolDeclaration(name="v", type=SymbolType.VECTOR)

    @pytest.mark.parametrize("name", ["Integer", "Rational", "Add", "Pow", "Eq"])
    def test_names_the_parser_reserves_are_refused(self, name: str) -> None:
        """Declaring `Integer` shadowed the constructor and broke every number."""
        with pytest.raises(ValidationError, match="reserved"):
            SymbolDeclaration(name=name, type=SymbolType.SCALAR)

    def test_geometric_types_are_not_in_the_leaf_namespace(self) -> None:
        table = SymbolTable(
            [
                SymbolDeclaration(name="r", type=SymbolType.LINE),
                SymbolDeclaration(name="x", type=SymbolType.SCALAR),
            ],
            field=AlgebraicField.QQ,
        )
        assert table.declared_names() == frozenset({"x"})

    def test_duplicate_declarations_refused(self) -> None:
        with pytest.raises(ValueError, match="duplicate"):
            SymbolTable(
                [
                    SymbolDeclaration(name="x", type=SymbolType.SCALAR),
                    SymbolDeclaration(name="x", type=SymbolType.SCALAR),
                ],
                field=AlgebraicField.QQ,
            )

    @pytest.mark.parametrize(
        "declaration",
        [
            SymbolDeclaration(name="x", type=SymbolType.SCALAR),
            SymbolDeclaration(name="A", type=SymbolType.MATRIX, rows=2, cols=2),
            SymbolDeclaration(name="v", type=SymbolType.VECTOR, rows=3),
        ],
    )
    def test_prime_field_is_refused_rather_than_parsed_over_the_rationals(
        self, declaration: SymbolDeclaration
    ) -> None:
        """Every declared type, not just scalars.

        A matrix over GF(p) built as an ordinary MatrixSymbol would be computed
        over the rationals while the claim says otherwise --- silently.
        """
        with pytest.raises(UnsupportedFieldError):
            SymbolTable([declaration], field=AlgebraicField.GF)

    def test_name_must_be_an_identifier(self) -> None:
        with pytest.raises(ValueError, match="identifier"):
            SymbolDeclaration(name="x 1", type=SymbolType.SCALAR)


class TestLeafParsing:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("x + 1", Symbol("x", rational=True) + 1),
            ("3/2", Rational(3, 2)),
            ("2*x**2 - 1", 2 * Symbol("x", rational=True) ** 2 - 1),
            ("-x", -Symbol("x", rational=True)),
        ],
    )
    def test_well_formed_leaves_parse(self, text: str, expected: Basic) -> None:
        """Asserted semantically, not as a printed string.

        The parser reads without evaluating, so that `9**9**9` cannot hang it.
        That makes the printed form an implementation detail --- `2*x**2 - 1`
        arrives as `2*x**2 - 1*1`. What must hold is that it *means* the same.
        """
        assert simplify(parse_leaf(text, scalar_table("x")) - expected) == 0

    @pytest.mark.parametrize("text", ["no", "N", "det", "x1", "beta", "E", "I"])
    def test_undeclared_names_are_refused(self, text: str) -> None:
        """Each of these parses to something wrong under a permissive parser.

        `no` becomes n*o, `det` a product of three symbols, `N` and `E` and `I`
        resolve to SymPy built-ins rather than to symbols.
        """
        with pytest.raises(LeafParseError, match="undeclared name"):
            parse_leaf(text, scalar_table("x"))

    def test_declared_name_that_shadows_a_builtin_is_the_symbol(self) -> None:
        parsed = parse_leaf("N", scalar_table("N"))
        assert parsed.free_symbols == {Symbol("N", rational=True)}

    def test_caret_is_refused_rather_than_silently_xored(self) -> None:
        """`2^3` evaluates to 1 in this syntax. Refusing beats guessing."""
        with pytest.raises(LeafParseError, match=r"exclusive-or"):
            parse_leaf("2^3", scalar_table("x"))

    def test_power_uses_double_star(self) -> None:
        assert simplify(parse_leaf("2**3", scalar_table("x"))) == 8

    def test_a_huge_exponent_parses_instead_of_hanging(self) -> None:
        """`9**9**9` evaluated during parsing hangs the process.

        A SIGALRM bound would not save it either: the work happens inside
        CPython's integer power, where signals are not delivered until it
        returns. Reading without evaluating removes the vector entirely.
        """
        parsed = parse_leaf("9**9**9", scalar_table("x"))
        assert parsed.free_symbols == set()

    @pytest.mark.parametrize(
        "text",
        [
            "__import__('os')",
            "().__class__",
            "[c for c in (1,2)]",
            "x if x else 1",
            "lambda: 1",
            "x.func",
        ],
    )
    def test_unsafe_or_meaningless_constructs_are_refused(self, text: str) -> None:
        with pytest.raises(LeafParseError):
            parse_leaf(text, scalar_table("x"))

    def test_string_literal_is_refused(self) -> None:
        with pytest.raises(LeafParseError, match="only numbers"):
            parse_leaf("'yes'", scalar_table("x"))

    def test_tuple_leaf_is_refused(self) -> None:
        with pytest.raises(LeafParseError, match="single expression"):
            parse_leaf("(1, 2)", scalar_table("x"))

    def test_comparison_leaf_is_refused(self) -> None:
        with pytest.raises(LeafParseError, match="single expression"):
            parse_leaf("x == 1", scalar_table("x"))

    def test_empty_leaf_is_refused(self) -> None:
        with pytest.raises(LeafParseError, match="empty"):
            parse_leaf("   ", scalar_table("x"))

    def test_matrix_symbol_leaf_parses(self) -> None:
        assert parse_leaf("A", matrix_table()) == MatrixSymbol("A", 2, 2)


class TestGuards:
    def test_symbol_closure_passes_when_all_declared(self) -> None:
        table = scalar_table("x")
        assert check_symbol_closure(parse_leaf("x + 1", table), table) is None

    def test_symbol_closure_catches_an_operator_read_as_symbols(self) -> None:
        """What `\\det A` becomes under a permissive LaTeX parser: A*det."""
        table = scalar_table("A")
        expr = Symbol("A", rational=True) * Symbol("det")
        violation = check_symbol_closure(expr, table)
        assert violation is not None
        assert violation.guard is GuardName.SYMBOL_CLOSURE
        assert "det" in violation.detail

    def test_relation_arity_zero_for_a_leaf(self) -> None:
        table = scalar_table("x")
        assert check_relation_arity(parse_leaf("x + 1", table), expected=0) is None

    def test_relation_arity_catches_a_dropped_relation(self) -> None:
        from sympy import Eq

        violation = check_relation_arity(Eq(Symbol("x"), 2), expected=2)
        assert violation is not None
        assert violation.guard is GuardName.RELATION_ARITY

    def test_premature_boolean_catches_a_collapsed_relation(self) -> None:
        """The AB != BA case, with commutative symbols standing in for matrices."""
        collapsed = Ne(Symbol("a") * Symbol("b"), Symbol("b") * Symbol("a"))
        violation = check_premature_boolean(collapsed)
        assert violation is not None
        assert violation.guard is GuardName.PREMATURE_BOOLEAN

    def test_premature_boolean_passes_for_non_commuting_matrices(self) -> None:
        A, B = MatrixSymbol("A", 2, 2), MatrixSymbol("B", 2, 2)
        assert check_premature_boolean(Ne(A * B, B * A)) is None

    def test_shape_conformity_catches_a_lost_matrix(self) -> None:
        violation = check_shape_conformity(Symbol("A"), expected=ExpectedShape.MATRIX)
        assert violation is not None
        assert violation.guard is GuardName.SHAPE_CONFORMITY

    def test_shape_conformity_catches_a_matrix_where_a_scalar_belongs(self) -> None:
        violation = check_shape_conformity(MatrixSymbol("A", 2, 2), expected=ExpectedShape.SCALAR)
        assert violation is not None

    def test_shape_conformity_accepts_a_matrix_where_declared(self) -> None:
        assert (
            check_shape_conformity(MatrixSymbol("A", 2, 2), expected=ExpectedShape.MATRIX) is None
        )

    def test_run_guards_clean_expression(self) -> None:
        table = scalar_table("x")
        assert run_guards(parse_leaf("x + 1", table), table) == ()

    def test_run_guards_reports_every_violation_not_only_the_first(self) -> None:
        table = scalar_table("x")
        expr = Symbol("x", rational=True) * Symbol("det")
        violations = run_guards(expr, table, expected_shape=ExpectedShape.MATRIX)
        assert {v.guard for v in violations} == {
            GuardName.SYMBOL_CLOSURE,
            GuardName.SHAPE_CONFORMITY,
        }


class TestAbstentionMapping:
    def test_violations_become_an_unparseable_abstention_naming_the_guard(self) -> None:
        table = scalar_table("x")
        violations = run_guards(Symbol("x") * Symbol("det"), table)
        reason, detail = abstention_for(violations)
        assert reason is AbstentionReason.UNPARSEABLE
        assert GuardName.SYMBOL_CLOSURE.value in detail

    def test_no_violations_is_a_programming_error_not_an_abstention(self) -> None:
        with pytest.raises(ValueError):
            abstention_for([])


class TestAuditRoundTwo:
    """Second audit pass. Each case refuted correct work, crashed, or conflated."""

    def test_a_name_the_tokeniser_would_renormalise_is_refused(self) -> None:
        """`fi` and the ligature `ﬁ` were two declarations and one symbol.

        Python normalises identifiers to NFKC when it tokenises, so the parser
        looked up `fi` for both. The duplicate check could not see it: the names
        differ right up until the tokeniser reads them.
        """
        with pytest.raises(ValidationError, match="NFKC"):
            SymbolDeclaration(name="ﬁ", type=SymbolType.SCALAR)  # ligature fi

    # The Greek letters are the point, so RUF001 is suppressed below rather than
    # avoided. They are ordinary notation in this domain (eigenvalues, angles)
    # and must keep working now that names are checked for NFKC form: the check
    # has to reject the ligature without rejecting the alphabet the course
    # actually writes in.
    @pytest.mark.parametrize("name", ["lambda_1", "λ", "α", "x_2"])  # noqa: RUF001
    def test_ordinary_and_greek_names_still_work(self, name: str) -> None:
        table = SymbolTable(
            [SymbolDeclaration(name=name, type=SymbolType.SCALAR)], field=AlgebraicField.QQ
        )
        assert parse_leaf(name, table).free_symbols == {Symbol(name, rational=True)}

    @pytest.mark.parametrize("text", ["Pow(9,9)", "Add(1,2)", "Integer(5)", "Mul(2,3)"])
    def test_the_parser_constructors_cannot_be_called_from_a_leaf(self, text: str) -> None:
        """`Add`/`Mul`/`Pow` live in the parser's globals for `evaluate=False`.

        They are safe there *only* because the AST whitelist forbids `ast.Call`.
        This test ties the two together: permitting calls would reopen the hole
        without any other test failing.
        """
        with pytest.raises(LeafParseError, match="Call"):
            parse_leaf(text, scalar_table("x"))

    def test_a_parsed_matrix_is_immutable_and_symbolic(self) -> None:
        """SymPy's mutable `Matrix` is not a `Basic`, so it failed every guard."""
        parsed = parse_matrix([["1", "2"]], scalar_table("x"))
        assert isinstance(parsed, Basic)
        assert check_shape_conformity(parsed, expected=ExpectedShape.MATRIX) is None

    @pytest.mark.parametrize("value", [(1, 2), None, 5, "text"])
    def test_guards_report_non_symbolic_input_instead_of_raising(self, value: object) -> None:
        """They reached for `free_symbols` and raised AttributeError instead."""
        violations = run_guards(value, scalar_table("x"))  # type: ignore[arg-type]
        assert violations
        assert violations[0].guard is GuardName.SHAPE_CONFORMITY


class TestMathematicalFunctions:
    """Calls are permitted for a short, fixed list, and for one reason.

    A norm's answer is `sqrt(2)` and an angle's is `acos(...)`. Without these the
    claims could not state their own answers -- a gap found by wiring the
    dispatch, not by reading the parser. Permitting calls at all relaxes the AST
    whitelist, so the relaxation is bounded twice: the callee must be a bare name
    in the table, and those names are reserved so a declaration cannot shadow one.
    """

    @pytest.mark.parametrize("text", ["sqrt(2)", "acos(-1/2)", "sqrt(6)*sqrt(14)", "2*sqrt(x)"])
    def test_the_permitted_functions_parse(self, text: str) -> None:
        assert parse_leaf(text, scalar_table("x")) is not None

    @pytest.mark.parametrize(
        "text",
        ["__import__('os')", "print(1)", "().__class__", "x.func", "open('f')"],
    )
    def test_everything_else_is_still_refused(self, text: str) -> None:
        with pytest.raises(LeafParseError):
            parse_leaf(text, scalar_table("x"))

    def test_keyword_arguments_are_refused(self) -> None:
        """`sqrt(2, evaluate=False)` would smuggle a parser flag into a claim."""
        with pytest.raises(LeafParseError, match="keyword"):
            parse_leaf("sqrt(2, evaluate=False)", scalar_table("x"))

    def test_a_function_name_cannot_be_declared_as_a_symbol(self) -> None:
        with pytest.raises(ValidationError, match="reserved"):
            SymbolDeclaration(name="sqrt", type=SymbolType.SCALAR)


class TestTheOneConstantALeafMayName:
    """D59: `pi`, because `ANGLE_VALUE` could be checked but never written."""

    def _table(self) -> SymbolTable:
        return SymbolTable((), field=AlgebraicField.QQ)

    def test_pi_is_the_constant_and_not_a_symbol(self) -> None:
        # Parsed with `evaluate=False`, so the tree is not structurally equal
        # to the constant; what matters is that it denotes the same number and
        # carries no free symbol.
        parsed = parse_leaf("pi/2", self._table())
        assert simplify(parsed - sympy.pi / 2) == 0
        assert not parsed.free_symbols

    def test_a_declaration_may_not_shadow_it(self) -> None:
        """Shadowing would turn an angle of pi/2 into "some symbol over two",
        silently --- which is what the closed namespace exists to prevent."""
        with pytest.raises(ValueError, match="reserved"):
            SymbolTable(
                (SymbolDeclaration(name="pi", type=SymbolType.SCALAR),),
                field=AlgebraicField.QQ,
            )

    @pytest.mark.parametrize("name", ["E", "I"])
    def test_the_other_two_constants_stay_out(self, name: str) -> None:
        """A model writing `I` for an identity matrix or an index would get the
        imaginary unit, and neither is an answer this corpus asks for."""
        with pytest.raises(LeafParseError, match="undeclared name"):
            parse_leaf(name, self._table())


class TestAKeywordAsADeclaredName:
    """D135. `lambda` is a Python keyword and the name a model gives an eigenvalue.
    The declaration was always legal and the leaf was never readable, so every
    such claim abstained as unparseable; the name is now read, as the declared
    symbol and nothing else."""

    def test_lambda_is_read_as_the_declared_symbol(self) -> None:
        table = scalar_table("lambda")
        parsed = parse_leaf("-1 - lambda", table)
        assert parsed.free_symbols == {table.namespace()["lambda"]}
        assert simplify(parsed - (-1 - table.namespace()["lambda"])) == 0

    def test_the_symbol_keeps_its_name(self) -> None:
        assert str(parse_leaf("lambda**2", scalar_table("lambda"))) == "lambda**2"

    def test_a_longer_name_that_contains_it_is_left_alone(self) -> None:
        table = scalar_table("lambda", "lambda1")
        parsed = parse_leaf("lambda1 + lambda", table)
        assert parsed.free_symbols == {table.namespace()["lambda"], table.namespace()["lambda1"]}

    def test_an_undeclared_lambda_is_still_not_syntax(self) -> None:
        # Only a DECLARED keyword is aliased: the closed namespace is unchanged.
        with pytest.raises(LeafParseError):
            parse_leaf("-1 - lambda", scalar_table("x"))

    def test_a_python_lambda_expression_is_still_refused(self) -> None:
        with pytest.raises(LeafParseError):
            parse_leaf("(lambda: 1)()", scalar_table("x"))
