"""The claim envelope. All fixtures synthetic.

Most of these are refusals. A claim that is malformed must fail at construction,
where the message can say what is wrong, rather than reaching a check and being
decided as if its missing operand were absent on purpose.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from sympy import Matrix, Rational

from linalg_rag.types import ClaimKind
from linalg_rag.verification.schema import (
    REQUIRED_OPERANDS,
    ClaimEnvelope,
    ClaimError,
    ObjectSpec,
    SubspaceForm,
    SubspaceSpec,
    resolve_matrix,
    resolve_object,
    resolve_scalar,
    resolve_subspace,
    resolve_vector,
)
from linalg_rag.verification.symbols import AlgebraicField, SymbolDeclaration, SymbolType


def rank_claim(**overrides: object) -> ClaimEnvelope:
    payload: dict[str, object] = {
        "kind": ClaimKind.RANK,
        "field": AlgebraicField.QQ,
        "matrix": (("1", "2"), ("3", "4")),
        "integer": 2,
    }
    payload.update(overrides)
    return ClaimEnvelope(**payload)  # type: ignore[arg-type]


class TestShapePerKind:
    def test_a_well_formed_claim_constructs(self) -> None:
        assert rank_claim().kind is ClaimKind.RANK

    def test_a_missing_operand_is_refused_with_its_name(self) -> None:
        with pytest.raises(ValidationError, match="integer"):
            ClaimEnvelope(
                kind=ClaimKind.RANK,
                field=AlgebraicField.QQ,
                matrix=(("1", "2"), ("3", "4")),
            )

    def test_an_operand_the_kind_does_not_take_is_refused(self) -> None:
        """A determinant claim carrying a subspace is not a determinant claim."""
        with pytest.raises(ValidationError, match="does not take"):
            rank_claim(
                subspace=SubspaceSpec(form=SubspaceForm.SPAN, ambient_dim=2, vectors=(("1", "0"),))
            )

    def test_a_misspelled_field_is_refused_not_ignored(self) -> None:
        with pytest.raises(ValidationError):
            ClaimEnvelope(
                kind=ClaimKind.RANK,
                field=AlgebraicField.QQ,
                matrix=(("1",),),
                integr=2,  # type: ignore[call-arg]
            )

    def test_an_unsupported_kind_is_constructible_so_it_can_be_counted(self) -> None:
        """Refusing it here would turn a measurable gap into a construction error."""
        assert ClaimKind.OTHER not in REQUIRED_OPERANDS
        claim = ClaimEnvelope(kind=ClaimKind.OTHER, field=AlgebraicField.QQ)
        assert claim.kind is ClaimKind.OTHER

    def test_every_table_entry_names_known_operands(self) -> None:
        """The table and the envelope cannot drift apart unnoticed."""
        fields = set(ClaimEnvelope.model_fields)
        for kind, operands in REQUIRED_OPERANDS.items():
            for operand in operands:
                assert operand.value in fields, f"{kind.value} names {operand.value}"


class TestSubspaceSpec:
    def test_a_span_takes_vectors_alone(self) -> None:
        spec = SubspaceSpec(form=SubspaceForm.SPAN, ambient_dim=3, vectors=(("1", "0", "0"),))
        assert spec.form is SubspaceForm.SPAN

    def test_a_span_with_a_matrix_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="vectors alone"):
            SubspaceSpec(form=SubspaceForm.SPAN, ambient_dim=2, matrix=(("1", "0"),))

    def test_a_kernel_needs_its_matrix(self) -> None:
        with pytest.raises(ValidationError, match="needs the matrix"):
            SubspaceSpec(form=SubspaceForm.KERNEL, ambient_dim=2)

    def test_a_sum_joins_exactly_two(self) -> None:
        line = SubspaceSpec(form=SubspaceForm.SPAN, ambient_dim=3, vectors=(("1", "0", "0"),))
        with pytest.raises(ValidationError, match="exactly two"):
            SubspaceSpec(form=SubspaceForm.SUM, ambient_dim=3, operands=(line,))

    def test_operands_must_share_the_ambient_space(self) -> None:
        in_three = SubspaceSpec(form=SubspaceForm.SPAN, ambient_dim=3, vectors=(("1", "0", "0"),))
        in_two = SubspaceSpec(form=SubspaceForm.SPAN, ambient_dim=2, vectors=(("1", "0"),))
        with pytest.raises(ValidationError, match="same ambient"):
            SubspaceSpec(form=SubspaceForm.SUM, ambient_dim=3, operands=(in_three, in_two))


class TestObjectSpec:
    def test_a_parametric_description(self) -> None:
        spec = ObjectSpec(ambient_dim=3, point=("0", "0", "0"), directions=(("1", "0", "0"),))
        assert spec.point is not None

    def test_a_cartesian_description(self) -> None:
        spec = ObjectSpec(ambient_dim=3, matrix=(("0", "0", "1"),), rhs=("0",))
        assert spec.matrix is not None

    def test_both_descriptions_at_once_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="not both"):
            ObjectSpec(
                ambient_dim=3,
                point=("0", "0", "0"),
                matrix=(("0", "0", "1"),),
                rhs=("0",),
            )

    def test_neither_description_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="not neither"):
            ObjectSpec(ambient_dim=3)

    def test_a_half_cartesian_description_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="both a matrix and a right-hand side"):
            ObjectSpec(ambient_dim=3, matrix=(("0", "0", "1"),))


class TestResolution:
    def table(self, *names: str) -> object:
        return ClaimEnvelope(
            kind=ClaimKind.OTHER,
            field=AlgebraicField.QQ,
            symbols=tuple(SymbolDeclaration(name=n, type=SymbolType.SCALAR) for n in names),
        ).symbol_table()

    def test_a_matrix_resolves_through_the_leaf_parser(self) -> None:
        resolved = resolve_matrix((("1", "2"), ("3", "0.5")), self.table())  # type: ignore[arg-type]
        assert resolved == Matrix([[1, 2], [3, Rational(1, 2)]])

    def test_a_vector_resolves_as_a_column(self) -> None:
        assert resolve_vector(("1", "2", "3"), self.table()).shape == (3, 1)  # type: ignore[arg-type]

    def test_an_undeclared_symbol_is_a_claim_error_not_a_crash(self) -> None:
        with pytest.raises(ClaimError, match="could not be read"):
            resolve_scalar("det", self.table())  # type: ignore[arg-type]

    def test_a_declared_symbol_resolves(self) -> None:
        assert resolve_scalar("k + 1", self.table("k")) is not None  # type: ignore[arg-type]

    def test_an_empty_vector_is_refused(self) -> None:
        with pytest.raises(ClaimError, match="at least one entry"):
            resolve_vector((), self.table())  # type: ignore[arg-type]

    def test_a_kernel_spec_resolves_to_the_kernel(self) -> None:
        spec = SubspaceSpec(
            form=SubspaceForm.KERNEL, ambient_dim=2, matrix=(("1", "1"), ("1", "1"))
        )
        resolved = resolve_subspace(spec, self.table())  # type: ignore[arg-type]
        assert resolved.dimension == 1  # type: ignore[attr-defined]

    def test_a_nested_sum_resolves(self) -> None:
        x_axis = SubspaceSpec(form=SubspaceForm.SPAN, ambient_dim=3, vectors=(("1", "0", "0"),))
        y_axis = SubspaceSpec(form=SubspaceForm.SPAN, ambient_dim=3, vectors=(("0", "1", "0"),))
        combined = SubspaceSpec(form=SubspaceForm.SUM, ambient_dim=3, operands=(x_axis, y_axis))
        resolved = resolve_subspace(combined, self.table())  # type: ignore[arg-type]
        assert resolved.dimension == 2  # type: ignore[attr-defined]

    def test_the_two_object_descriptions_resolve_to_the_same_thing(self) -> None:
        """z = 0, written both ways."""
        from linalg_rag.verification.geometry import check_same_object

        cartesian = resolve_object(
            ObjectSpec(ambient_dim=3, matrix=(("0", "0", "1"),), rhs=("0",)),
            self.table(),  # type: ignore[arg-type]
        )
        parametric = resolve_object(
            ObjectSpec(
                ambient_dim=3,
                point=("0", "0", "0"),
                directions=(("1", "0", "0"), ("0", "1", "0")),
            ),
            self.table(),  # type: ignore[arg-type]
        )
        from linalg_rag.types import VerificationOutcome

        assert (
            check_same_object(cartesian, parametric, seconds=10).outcome  # type: ignore[arg-type]
            is VerificationOutcome.VERIFIED
        )

    def test_an_empty_cartesian_object_is_a_claim_error(self) -> None:
        """x = 1 and x = 2 together describe nothing, which is a defect in the
        claim rather than a false statement about geometry."""
        spec = ObjectSpec(ambient_dim=2, matrix=(("1", "0"), ("1", "0")), rhs=("1", "2"))
        with pytest.raises(ClaimError, match="no solutions"):
            resolve_object(spec, self.table())  # type: ignore[arg-type]


class TestSymbolTable:
    def test_a_prime_field_is_reported_as_a_claim_error(self) -> None:
        claim = ClaimEnvelope(
            kind=ClaimKind.OTHER,
            field=AlgebraicField.GF,
            symbols=(SymbolDeclaration(name="x", type=SymbolType.SCALAR),),
        )
        with pytest.raises(ClaimError, match="unusable"):
            claim.symbol_table()

    def test_duplicate_declarations_are_a_claim_error(self) -> None:
        claim = ClaimEnvelope(
            kind=ClaimKind.OTHER,
            field=AlgebraicField.QQ,
            symbols=(
                SymbolDeclaration(name="x", type=SymbolType.SCALAR),
                SymbolDeclaration(name="x", type=SymbolType.SCALAR),
            ),
        )
        with pytest.raises(ClaimError, match="unusable"):
            claim.symbol_table()


class TestALeafMayBeAnInteger:
    """D58: an integer literal is the same value as its decimal text.

    Measured cost of refusing it: the emission probe found a model writing
    `"integer": 2` and `"matrix": [["1","2"]]` inside one envelope --- it is
    asked to change JSON convention halfway through the form --- and losing
    mathematically correct claims to that.
    """

    def _determinant(self, matrix: object, scalar: object) -> ClaimEnvelope:
        return ClaimEnvelope.model_validate(
            {
                "kind": ClaimKind.DETERMINANT_VALUE.value,
                "field": AlgebraicField.QQ.value,
                "matrix": matrix,
                "scalar": scalar,
            }
        )

    def test_an_integer_reads_as_its_own_decimal_text(self) -> None:
        typed = self._determinant([[1, 2], [3, 4]], -2)
        written = self._determinant([["1", "2"], ["3", "4"]], "-2")
        assert typed == written

    def test_it_holds_for_every_leaf_the_envelope_carries(self) -> None:
        """Uniform on purpose: a coercion applied to half the operands would put
        a new asymmetry where the old one was."""
        claim = ClaimEnvelope.model_validate(
            {
                "kind": ClaimKind.EIGENVALUES.value,
                "field": AlgebraicField.QQ.value,
                "matrix": [[2, 0], [0, 3]],
                "eigenvalues": [{"value": 2, "multiplicity": 1}, {"value": 3, "multiplicity": 1}],
            }
        )
        assert claim.eigenvalues is not None
        assert [e.value for e in claim.eigenvalues] == ["2", "3"]

    def test_a_boolean_is_refused_rather_than_read_as_a_symbol(self) -> None:
        """`bool` subclasses `int`, so it arrives here for free. `True` would
        become a symbol, putting a truth value where a scalar belongs."""
        with pytest.raises(ValidationError, match="may not be a boolean"):
            self._determinant([[True, 2], [3, 4]], "-2")

    def test_a_json_float_is_refused_because_exactness_belongs_to_the_text(self) -> None:
        """`rationalize` reads "0.333" as 333/1000; a JSON float is already
        binary when it arrives, so accepting it would certify a value nobody
        wrote."""
        with pytest.raises(ValidationError, match="may not be a JSON float"):
            self._determinant([[1, 2], [3, 4]], 0.5)

    def test_a_label_is_not_a_leaf_and_takes_no_integer(self) -> None:
        """The closed vocabularies stay text: an integer there would name no
        member, and coercing it would only move the refusal downstream."""
        with pytest.raises(ValidationError):
            ClaimEnvelope.model_validate(
                {
                    "kind": ClaimKind.CONIC_CLASSIFICATION.value,
                    "field": AlgebraicField.QQ.value,
                    "coefficients": [1, 0, 1, 0, 0, -4],
                    "label": 3,
                }
            )


class TestAClaimThatCannotFailIsRefused:
    """D60: a tautology certifies nothing, and a VERIFIED it produced would be
    indistinguishable from a real one."""

    def _matrix_equality(self, second: object) -> ClaimEnvelope:
        return ClaimEnvelope.model_validate(
            {
                "kind": ClaimKind.MATRIX_EQUALITY.value,
                "field": AlgebraicField.QQ.value,
                "matrix": [["1", "0"], ["0", "-1"]],
                "second_matrix": second,
            }
        )

    def test_the_same_operand_twice_is_refused(self) -> None:
        """Measured: this is what the model emitted when it could not name the
        kind it needed, and the CAS answered VERIFIED."""
        with pytest.raises(ValidationError, match="cannot fail"):
            self._matrix_equality([["1", "0"], ["0", "-1"]])

    def test_a_real_assertion_is_untouched(self) -> None:
        assert self._matrix_equality([["1", "0"], ["0", "1"]]).kind is ClaimKind.MATRIX_EQUALITY

    def test_identity_is_syntactic_so_two_spellings_still_pass(self) -> None:
        """Deciding *semantic* triviality would mean running the check to find
        out whether the check was worth running."""
        claim = ClaimEnvelope.model_validate(
            {
                "kind": ClaimKind.EQUALITY.value,
                "field": AlgebraicField.QQ.value,
                "scalar": "2*3",
                "second_scalar": "6",
            }
        )
        assert claim.second_scalar == "6"

    def test_matrix_inverse_is_deliberately_not_guarded(self) -> None:
        """ "A is its own inverse" is a real assertion --- usually false --- and
        refusing it would suppress a legitimate refutation."""
        claim = ClaimEnvelope.model_validate(
            {
                "kind": ClaimKind.MATRIX_INVERSE.value,
                "field": AlgebraicField.QQ.value,
                "matrix": [["1", "0"], ["0", "1"]],
                "second_matrix": [["1", "0"], ["0", "1"]],
            }
        )
        assert claim.kind is ClaimKind.MATRIX_INVERSE


class TestTheEchoesTheHumanAuditFound:
    """D104: three vacuous shapes the D60 guard let through, all found by the
    human audit and all measured on the definitive run."""

    def _map(self, second_vectors: object, second_matrix: object | None = None) -> ClaimEnvelope:
        matrix = [["3", "0"], ["4", "1"]]
        return ClaimEnvelope.model_validate(
            {
                "kind": ClaimKind.LINEAR_MAP_MATRIX.value,
                "field": AlgebraicField.QQ.value,
                "matrix": matrix,
                "vectors": [["1", "0"], ["0", "1"]],
                "second_matrix": matrix if second_matrix is None else second_matrix,
                "second_vectors": second_vectors,
            }
        )

    def test_a_map_equal_to_itself_in_the_standard_bases_is_refused(self) -> None:
        """The run carried 49 of these and reported 32 VERIFIED."""
        with pytest.raises(ValidationError, match="A = A"):
            self._map([["1", "0"], ["0", "1"]])

    def test_integers_spell_the_standard_basis_too(self) -> None:
        """Leaves arrive as text, so `1` and `"1"` are the same basis."""
        with pytest.raises(ValidationError, match="A = A"):
            self._map([[1, 0], [0, 1]])

    def test_a_declared_non_standard_basis_is_a_real_assertion(self) -> None:
        """C^-1 A B = A with B a real basis is usually false, and refusing it would
        suppress a legitimate refutation --- the single pair was never enough."""
        assert self._map([["1", "1"], ["0", "1"]]).kind is ClaimKind.LINEAR_MAP_MATRIX

    def test_a_different_matrix_in_the_standard_bases_is_untouched(self) -> None:
        claim = self._map([["1", "0"], ["0", "1"]], second_matrix=[["3", "0"], ["4", "2"]])
        assert claim.kind is ClaimKind.LINEAR_MAP_MATRIX

    def test_a_conic_as_its_own_canonical_form_is_refused(self) -> None:
        """Four in the audit, every one written for a step that only rewrote the
        conic in matrix form."""
        coefficients = ["2", "1", "2", "0", "-2", "2"]
        with pytest.raises(ValidationError, match="cannot fail"):
            ClaimEnvelope.model_validate(
                {
                    "kind": ClaimKind.CONIC_CANONICAL_FORM.value,
                    "field": AlgebraicField.QQ.value,
                    "coefficients": coefficients,
                    "second_coefficients": list(coefficients),
                }
            )

    def test_an_object_related_to_itself_is_refused(self) -> None:
        line = {"ambient_dim": 3, "point": ["0", "0", "0"], "directions": [["1", "0", "0"]]}
        with pytest.raises(ValidationError, match="cannot fail"):
            ClaimEnvelope.model_validate(
                {
                    "kind": ClaimKind.RELATIVE_POSITION.value,
                    "field": AlgebraicField.QQ.value,
                    "object": line,
                    "second_object": dict(line),
                    "label": "coincident",
                }
            )
