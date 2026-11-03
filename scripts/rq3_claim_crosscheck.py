#!/usr/bin/env python3
"""Il codificatore, controllato: dove non e' d'accordo con il CAS, chi ha ragione? (D94)

    python scripts/rq3_claim_crosscheck.py ~/.rq3_archivio/censimento_asserzioni \\
        --coding codifica_modello_claim.csv

**A cosa serve.** Una codifica a livello di asserzione (D92) produce, per ogni
refutazione, un giudizio: l'asserzione e' vera, falsa, o il passo non la
afferma. Dove il codificatore **concorda** con il CAS non c'e' niente da
decidere qui. Dove **non concorda** --- il CAS ha refutato e il codificatore
dice «vera», oppure il CAS ha verificato e il codificatore dice «falsa» ---
uno dei due sbaglia, e per molti tipi di asserzione si puo' stabilire quale
**rifacendo il conto**: il rango di una matrice, un determinante, se un
vettore e' autovettore.

**Cosa NON e'.** Non e' un arbitro del CAS. Usa SymPy, come il CAS, quindi un
difetto di SymPy stesso sarebbe comune ai due e questo script non lo vedrebbe.
Quello che puo' dire e' piu' stretto e basta allo scopo: **se il codificatore e'
uno strumento affidabile a livello di asserzione**. Sul primo censimento non lo
e' stato --- ogni discordanza decidibile ha dato ragione al CAS --- e da li'
viene D94.

**L'asserzione si controlla COM'E' FORMALIZZATA**, non come il passo la diceva.
E' la distinzione che il codificatore non ha tenuto: il passo puo' essere
vero e il claim falso, perche' la formalizzazione ha perso un peso, una
convenzione, un vettore. Questo script guarda solo i campi del claim.

**Rifiuti.** Nessun totale fra strati (D1). Un tipo che non sa decidere resta
*non deciso* e un controllo che solleva un'eccezione resta *fallito*: nessuno
dei due diventa un verdetto, e sono contati a parte perche' «non lo so» e «ho
sbagliato a controllare» sono due cose diverse.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from sympy import Matrix, Poly, Symbol, eye, gcd, roots, simplify, sqrt, sympify

REPO = Path(__file__).resolve().parent.parent
STRATUM_ORDER = ("fully_verifiable", "partially_verifiable", "not_verifiable")

#: I due verdetti del codificatore che contraddicono il CAS, e cosa dice il
#: controllo quando decide.
CAS_RIGHT = "il CAS aveva ragione"
FALSE_REFUTATION = "REFUTAZIONE FALSA del CAS"
FALSE_CERTIFICATION = "CERTIFICAZIONE FALSA del CAS"
UNDECIDED = "non deciso da questo controllo"
FAILED = "controllo fallito"


def _m(rows: Any) -> Matrix:
    return Matrix([[sympify(str(x)) for x in row] for row in rows])


def _v(entries: Any) -> Matrix:
    return Matrix([sympify(str(x)) for x in entries])


def _is_zero(expr: Any) -> bool | None:
    reduced = simplify(expr)
    if getattr(reduced, "free_symbols", set()):
        return None
    return bool(reduced == 0)


def _is_zero_matrix(matrix: Matrix) -> bool | None:
    reduced = matrix.applyfunc(simplify)
    if reduced.free_symbols:
        return None
    return all(entry == 0 for entry in reduced)


def _asserted(value: bool, claim: Mapping[str, Any]) -> bool:
    """`truth: false` nega l'asserzione (D61). Letto solo per i tipi in cui
    `truth` e' un valore di verita' e non un selettore di modalita'."""
    return value if claim.get("truth", True) is not False else not value


def _parameter_values(claim: Mapping[str, Any]) -> bool | None:
    """Le radici COMUNI a tutte le polinomiali che si annullano, nel campo.

    Comuni e non unite: un parametro "annulla la condizione" se le annulla
    tutte, quindi si prende il massimo comune divisore e se ne cercano le radici.
    Se `roots` non le trova tutte in forma chiusa il controllo non decide.
    """
    name = claim["parameter"]
    parameter = Symbol(name)
    polys = [Poly(sympify(str(p), locals={name: parameter}), parameter) for p in claim["vanishing"]]
    common = polys[0]
    for poly in polys[1:]:
        common = gcd(common, poly)
    if common.degree() <= 0:
        found: set[Any] = set()
    else:
        solved = roots(common)
        if sum(solved.values()) != common.degree():
            return None
        found = set(solved)
    field = claim.get("field", "QQ")
    if field in ("RR", "QQ"):
        found = {r for r in found if r.is_real}
    if field == "QQ":
        found = {r for r in found if r.is_rational}
    claimed = {simplify(sympify(str(x), locals={name: parameter})) for x in claim["parameter_set"]}
    return bool({simplify(r) for r in found} == claimed)


def _solution_set(claim: Mapping[str, Any]) -> bool | None:
    matrix, vector, solution = _m(claim["matrix"]), _v(claim["vector"]), claim["solution"]
    if matrix.free_symbols or vector.free_symbols:
        return None
    if not solution.get("is_consistent", True):
        return bool(matrix.rank() != Matrix.hstack(matrix, vector).rank())
    particular = _v(solution["particular"])
    homogeneous = [_v(h) for h in solution.get("homogeneous", [])]
    if particular.free_symbols or any(h.free_symbols for h in homogeneous):
        return None
    if not _is_zero_matrix(matrix * particular - vector):
        return False
    if not all(_is_zero_matrix(matrix * h) for h in homogeneous):
        return False
    spanned = Matrix.hstack(*homogeneous).rank() if homogeneous else 0
    return bool(spanned == matrix.cols - matrix.rank())


def _rank_or_nullity(claim: Mapping[str, Any]) -> bool | None:
    matrix = _m(claim["matrix"])
    if matrix.free_symbols:
        return None
    rank = matrix.rank()
    return bool((rank if claim["kind"] == "rank" else matrix.cols - rank) == int(claim["integer"]))


def _dimension(claim: Mapping[str, Any]) -> bool | None:
    subspace = claim["subspace"]
    if subspace.get("form") == "span":
        spanning = _m(subspace["vectors"])
    elif subspace.get("form") == "image":
        spanning = _m(subspace["matrix"]).T
    else:
        return None
    return None if spanning.free_symbols else bool(spanning.rank() == int(claim["integer"]))


def _determinant(claim: Mapping[str, Any]) -> bool | None:
    return _is_zero(_m(claim["matrix"]).det() - sympify(str(claim["scalar"])))


def _trace(claim: Mapping[str, Any]) -> bool | None:
    return _is_zero(_m(claim["matrix"]).trace() - sympify(str(claim["scalar"])))


def _matrix_equality(claim: Mapping[str, Any]) -> bool | None:
    first, second = _m(claim["matrix"]), _m(claim["second_matrix"])
    # Due matrici di forma diversa non sono uguali: e' una risposta, non un
    # fallimento (il caso C0097 faceva sollevare `ShapeError`).
    return False if first.shape != second.shape else _is_zero_matrix(first - second)


def _matrix_inverse(claim: Mapping[str, Any]) -> bool | None:
    first, second = _m(claim["matrix"]), _m(claim["second_matrix"])
    if not first.is_square or first.shape != second.shape:
        return False
    return _is_zero_matrix(first * second - eye(first.rows))


def _eigenvectors(claim: Mapping[str, Any]) -> bool | None:
    matrix, value = _m(claim["matrix"]), sympify(str(claim["scalar"]))
    results = []
    for entries in claim["vectors"]:
        vector = _v(entries)
        if all(x == 0 for x in vector):
            return False
        results.append(_is_zero_matrix(matrix * vector - value * vector))
    return None if None in results else all(results)


def _eigenvalues(claim: Mapping[str, Any]) -> bool | None:
    matrix = _m(claim["matrix"])
    if matrix.free_symbols:
        return None
    actual = {simplify(k): m for k, m in matrix.eigenvals().items()}
    entries = claim["eigenvalues"]
    # Molteplicita' confrontate solo se il claim le dichiara tutte: altrimenti
    # l'asserzione e' sull'insieme, "a meno dell'ordine" (Cap. 2, par. 2.7.3).
    counted = all(isinstance(e, dict) and e.get("multiplicity") for e in entries)
    claimed: dict[Any, int] = {}
    for entry in entries:
        value = simplify(sympify(str(entry["value"] if isinstance(entry, dict) else entry)))
        claimed[value] = claimed.get(value, 0) + (int(entry["multiplicity"]) if counted else 1)
    return bool(actual == claimed) if counted else bool(set(actual) == set(claimed))


def _row_equivalence(claim: Mapping[str, Any]) -> bool | None:
    first, second = _m(claim["matrix"]), _m(claim["second_matrix"])
    if first.free_symbols or second.free_symbols:
        return None
    if first.shape != second.shape:
        return False
    return bool(first.rref()[0] == second.rref()[0])


def _norm(claim: Mapping[str, Any]) -> bool | None:
    vector = _v(claim["vector"])
    gram = _m(claim["form"]) if claim.get("form") else eye(vector.rows)
    return _is_zero(sqrt((vector.T * gram * vector)[0]) - sympify(str(claim["scalar"])))


def _inner_product(claim: Mapping[str, Any]) -> bool | None:
    first, second = (_v(v) for v in claim["vectors"][:2])
    gram = _m(claim["form"]) if claim.get("form") else eye(first.rows)
    return _is_zero((first.T * gram * second)[0] - sympify(str(claim["scalar"])))


def _linear_independence(claim: Mapping[str, Any]) -> bool | None:
    vectors = _m(claim["vectors"])
    if vectors.free_symbols:
        return None
    return _asserted(bool(vectors.rank() == vectors.rows), claim)


def _diagonalisability(claim: Mapping[str, Any]) -> bool | None:
    matrix = _m(claim["matrix"])
    if matrix.free_symbols:
        return None
    reals = claim.get("field", "RR") in ("RR", "QQ")
    return _asserted(bool(matrix.is_diagonalizable(reals_only=reals)), claim)


def _equality(claim: Mapping[str, Any]) -> bool | None:
    if "second_scalar" not in claim:
        return None
    equal = _is_zero(sympify(str(claim["scalar"])) - sympify(str(claim["second_scalar"])))
    return None if equal is None else _asserted(equal, claim)


#: Una funzione per tipo, come in `verification/dispatch.py`: ogni tipo e' un
#: caso matematico diverso, e una tabella li tiene separati invece di
#: impilarli in un'unica funzione con trenta rami. Un tipo assente qui non si
#: decide --- `line_equation`, `plane_equation`, le coniche --- e resta tale.
#: `orthogonal_set` e' assente di proposito: li' `truth` e' un selettore di
#: modalita' e non un valore di verita' (D70).
CHECKS: dict[str, Callable[[Mapping[str, Any]], bool | None]] = {
    "rank": _rank_or_nullity,
    "nullity": _rank_or_nullity,
    "dimension": _dimension,
    "determinant_value": _determinant,
    "trace_value": _trace,
    "matrix_equality": _matrix_equality,
    "matrix_inverse": _matrix_inverse,
    "eigenvectors": _eigenvectors,
    "eigenvalues": _eigenvalues,
    "row_equivalence": _row_equivalence,
    "parameter_values": _parameter_values,
    "solution_set": _solution_set,
    "norm_value": _norm,
    "inner_product_value": _inner_product,
    "linear_independence": _linear_independence,
    "diagonalisability": _diagonalisability,
    "equality": _equality,
}


def decide(claim: Mapping[str, Any]) -> bool | None:
    """L'asserzione, com'e' formalizzata, e' vera? `None` se questo tipo non si
    decide qui. Solleva se il claim non ha la forma attesa: il chiamante lo
    conta come controllo fallito, mai come verdetto."""
    check = CHECKS.get(claim["kind"])
    return None if check is None else check(claim)


def classify(cas_outcome: str, coder_verdict: str, decided: bool | None) -> str | None:
    """Cosa dice il controllo su una discordanza. `None` se non e' una discordanza."""
    if cas_outcome == "refuted" and coder_verdict == "vera":
        return UNDECIDED if decided is None else (FALSE_REFUTATION if decided else CAS_RIGHT)
    if cas_outcome == "verified" and coder_verdict == "falsa":
        return UNDECIDED if decided is None else (CAS_RIGHT if decided else FALSE_CERTIFICATION)
    return None


def _rows(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(10**7)
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def tally(
    key: Mapping[str, Mapping[str, str]],
    coding: Mapping[str, Mapping[str, str]],
    claims: Mapping[tuple[str, str], Mapping[str, str]],
) -> tuple[dict[str, Counter[str]], dict[str, list[str]]]:
    """Le discordanze per strato e cella, e i codici da elencare."""
    table: dict[str, Counter[str]] = defaultdict(Counter)
    flagged: dict[str, list[str]] = defaultdict(list)
    for code, row in sorted(key.items()):
        verdict = coding.get(code, {}).get("verdetto", "")
        if classify(row["cas_outcome"], verdict, True) is None:
            continue
        claim_row = claims.get((row["item_id"], row["claim_id"]))
        if claim_row is None:
            raise SystemExit(f"{code}: il claim {row['claim_id']} non e' nei claim della corsa")
        try:
            label = classify(
                row["cas_outcome"], verdict, decide(json.loads(claim_row["expression"]))
            )
        except Exception as exc:  # un controllo che si rompe non e' un verdetto
            label = FAILED
            flagged[FAILED].append(f"{code} {row['kind']}: {type(exc).__name__}")
        cell = f"CAS {row['cas_outcome']} / codificatore «{verdict}»"
        table[f"{row['stratum']}|{cell}"][str(label)] += 1
        if label in (FALSE_REFUTATION, FALSE_CERTIFICATION, UNDECIDED):
            flagged[str(label)].append(f"{code} {row['kind']} ({row['item_id']})")
    return table, flagged


def report(table: Mapping[str, Counter[str]], flagged: Mapping[str, list[str]]) -> None:
    order = (CAS_RIGHT, FALSE_REFUTATION, FALSE_CERTIFICATION, UNDECIDED, FAILED)
    for stratum in STRATUM_ORDER:
        cells = sorted(k for k in table if k.startswith(stratum + "|"))
        if not cells:
            continue
        print(f"\n--- {stratum} ---")
        for cell in cells:
            counts = table[cell]
            parts = ", ".join(f"{label}: {counts[label]}" for label in order if counts[label])
            print(f"  {cell.split('|', 1)[1]:<45} {parts}")
    for label in (FALSE_REFUTATION, FALSE_CERTIFICATION, UNDECIDED, FAILED):
        if flagged.get(label):
            print(f"\n{label} ({len(flagged[label])}):")
            for entry in flagged[label]:
                print(f"  {entry}")
    print("\nNessun totale fra strati (D1). Questo controllo convalida il codificatore,")
    print("non il CAS: condivide SymPy con il verificatore, e un difetto comune ai due")
    print("non si vedrebbe qui.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("--coding", required=True, help="il CSV del codificatore")
    parser.add_argument("--key", default="claim_key.csv")
    parser.add_argument(
        "--claims",
        type=Path,
        default=None,
        help="claims_gal.csv della corsa; per default quello indicato dalla chiave",
    )
    args = parser.parse_args(argv)

    key = {row["blind_code"]: row for row in _rows(args.audit_dir / args.key)}
    coding_path = Path(args.coding)
    coding_file = coding_path if coding_path.is_absolute() else args.audit_dir / coding_path
    coding = {row["blind_code"]: row for row in _rows(coding_file)}
    run_dirs = {row["run_dir"] for row in key.values()}
    if args.claims is None and len(run_dirs) != 1:
        raise SystemExit(f"la chiave nomina {len(run_dirs)} corse: indica --claims")
    claims_path = args.claims or (REPO / next(iter(run_dirs)) / "claims_gal.csv")
    claims = {(row["item_id"], row["claim_id"]): row for row in _rows(claims_path)}
    report(*tally(key, coding, claims))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
