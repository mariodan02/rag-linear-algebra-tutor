"""Il foglio codificato da un modello indipendente (D90).

Non e' l'audit di D24 --- non e' una persona --- ed e' scritto perche' possa
essere **falsificato** da un campione umano. I test qui tengono le tre
proprieta' che rendono quella falsificazione possibile: la codifica e' cieca,
una risposta che non si legge non diventa un verdetto, e un blocco senza
risposta resta assente invece di diventare un «non so».
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    path = REPO / "scripts" / "rq3_audit_model.py"
    spec = importlib.util.spec_from_file_location("rq3_audit_model", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SHEET = """# foglio

## A0001

**Problema**

un enunciato

**Soluzione**

1. un passo

## A0002

**Problema**

un altro enunciato

**Soluzione**

1. un passo
"""


class TestTheReplyMustBeReadable:
    def test_a_well_formed_reply_is_read(self) -> None:
        module = _load()
        verdict, step, note = module.parse_reply(
            '{"verdetto": "sbagliata", "primo_passo_sbagliato": 3, "nota": "il libro dice 2"}'
        )
        assert (verdict, step, note) == ("sbagliata", "3", "il libro dice 2")

    def test_a_fenced_reply_is_read(self) -> None:
        """I modelli incorniciano il JSON anche quando si chiede di non farlo."""
        module = _load()
        verdict, _, _ = module.parse_reply('```json\n{"verdetto": "corretta"}\n```')
        assert verdict == "corretta"

    def test_a_verdict_outside_the_three_is_refused(self) -> None:
        module = _load()
        with pytest.raises(ValueError, match="fuori da quelli ammessi"):
            module.parse_reply('{"verdetto": "quasi corretta"}')

    def test_an_unreadable_reply_never_becomes_a_verdict(self) -> None:
        """La direzione conta: dedurre «corretta» da una risposta malformata
        inventerebbe una codifica proprio dove l'errore favorisce il sistema."""
        module = _load()
        with pytest.raises(ValueError):
            module.parse_reply("direi che va bene")


class TestTheCodingIsBlind:
    def test_a_sheet_carrying_a_verdict_is_refused(self) -> None:
        """Un foglio con dentro l'esito del CAS non produce un audit: produce una
        conferma dello strumento (`ANNOTATION-PROTOCOL.md` §3)."""
        module = _load()
        path = REPO / "tests" / "_tmp_sheet.md"
        path.write_text(SHEET + "\ncas: refutata\n", encoding="utf-8")
        try:
            with pytest.raises(SystemExit, match="verdetto"):
                module.read_blocks(path)
        finally:
            path.unlink()

    def test_the_script_never_reads_the_key(self) -> None:
        source = (REPO / "scripts" / "rq3_audit_model.py").read_text(encoding="utf-8")
        assert "audit_key" not in source
        assert "cas_refuted" not in source


class TestBlocksAndResumption:
    def test_every_block_is_read(self, tmp_path: Path) -> None:
        module = _load()
        sheet = tmp_path / "sheet.md"
        sheet.write_text(SHEET, encoding="utf-8")
        blocks = module.read_blocks(sheet)
        assert [b.code for b in blocks] == ["A0001", "A0002"]
        assert "un enunciato" in blocks[0].body

    def test_a_block_already_coded_is_not_asked_again(self, tmp_path: Path) -> None:
        module = _load()
        out = tmp_path / "coding.csv"
        with out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(module._COLUMNS))
            writer.writeheader()
            writer.writerow(
                {
                    "blind_code": "A0001",
                    "verdetto": "corretta",
                    "primo_passo_sbagliato": "",
                    "libro_consultato": "si",
                    "nota": "",
                }
            )
        assert set(module.already_done(out)) == {"A0001"}

    def test_the_columns_match_the_human_sheet(self) -> None:
        """Le due codifiche si incrociano fra loro, quindi la forma e' la stessa
        di quella che una persona compila."""
        module = _load()
        assert module._COLUMNS == (
            "blind_code",
            "verdetto",
            "primo_passo_sbagliato",
            "libro_consultato",
            "nota",
        )


class TestTheRepliesThatWereLostTheFirstTime:
    """I due difetti che hanno perso 73 blocchi su 160, entrambi nostri.

    Il modello rispondeva; era lo script a non saper leggere la risposta. E'
    la stessa forma che questo repository incontra ogni volta --- la sonda che
    stampava ORDINE SBAGLIATO per un claim mancante, il tasso preso sui casi
    tornati indietro --- e la lezione e' che un fallimento di lettura non va
    contato come un verdetto del modello.
    """

    def test_a_reasoning_block_is_stripped_before_the_json_is_sought(self) -> None:
        """34 fallimenti erano questo: dentro `<think>` c'e' matematica in LaTeX,
        e una ricerca del primo `{` prendeva una graffa di quella."""
        module = _load()
        reply = (
            "<think>\nGuardo la base $\\\\{(1,0),(0,1)\\\\}$ e il sistema "
            "\\\\begin{cases}x=1\\\\end{cases}\n</think>\n"
            '{"verdetto": "corretta", "primo_passo_sbagliato": null, "nota": "coincidono"}'
        )
        assert module.parse_reply(reply) == ("corretta", "", "coincidono")

    def test_an_unclosed_reasoning_block_is_still_not_a_verdict(self) -> None:
        """Gli altri 39: il budget di token finiva dentro il ragionamento, quindi
        il JSON non c'era proprio. Deve restare un blocco senza risposta."""
        module = _load()
        with pytest.raises(ValueError, match="nessun oggetto JSON"):
            module.parse_reply("<think>\nsto ancora ragionando e i token finiscono qui")

    def test_the_last_object_wins(self) -> None:
        """Un modello che si corregge da' la risposta buona per ultima."""
        module = _load()
        reply = (
            '{"verdetto": "corretta"}\n'
            'Rileggendo: {"verdetto": "sbagliata", "primo_passo_sbagliato": 2}'
        )
        verdict, step, _ = module.parse_reply(reply)
        assert (verdict, step) == ("sbagliata", "2")

    def test_an_object_without_a_verdict_is_not_a_reply(self) -> None:
        """Una graffa qualunque nella prosa non e' una codifica."""
        module = _load()
        with pytest.raises(ValueError, match="nessun oggetto JSON"):
            module.parse_reply('la base e\' {"a": 1, "b": 2}')

    def test_the_script_names_no_provider(self) -> None:
        """La manopola che serviva a questo modello arriva da fuori: RQ5 confronta
        modelli ad architettura fissa, e un nome di fornitore nel codice della
        pipeline invaliderebbe il confronto."""
        source = (REPO / "scripts" / "rq3_audit_model.py").read_text(encoding="utf-8").lower()
        for provider in ("qwen", "nvidia", "openai", "nemotron", "enable_thinking"):
            assert provider not in source, provider


class TestTheClaimTask:
    """Il compito a livello di asserzione (D92): stessa lettura, domanda giusta."""

    def test_the_four_claim_verdicts_are_accepted(self) -> None:
        module = _load()
        for verdict in module.CLAIM_VERDICTS:
            got, _, _ = module.parse_reply(
                f'{{"verdetto": "{verdict}", "nota": "x"}}', module.CLAIM_VERDICTS
            )
            assert got == verdict

    def test_a_solution_verdict_is_refused_on_the_claim_task(self) -> None:
        """«corretta» non e' una risposta a *il passo afferma questo ed e' vero?*,
        e accettarla lo farebbe arrivare al lettore come un blocco vuoto."""
        module = _load()
        with pytest.raises(ValueError, match="fuori da quelli ammessi"):
            module.parse_reply('{"verdetto": "corretta"}', module.CLAIM_VERDICTS)

    def test_the_vocabulary_is_the_one_the_reader_expects(self) -> None:
        """Tre script parlano di queste caselle: il codificatore le scrive,
        `rq3_audit_fill.py` le spunta, `rq3_claim_result.py` le rilegge. Se un
        nome divergesse, ogni codifica sarebbe un blocco vuoto al lettore --- e un
        foglio vuoto non produce un errore, produce "nessun tasso"."""
        module = _load()
        spec = importlib.util.spec_from_file_location(
            "rq3_claim_result", REPO / "scripts" / "rq3_claim_result.py"
        )
        assert spec is not None and spec.loader is not None
        reader = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = reader
        spec.loader.exec_module(reader)
        assert set(module.CLAIM_VERDICTS) == set(reader.VERDICTS.values())

        spec = importlib.util.spec_from_file_location(
            "rq3_audit_fill", REPO / "scripts" / "rq3_audit_fill.py"
        )
        assert spec is not None and spec.loader is not None
        filler = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = filler
        spec.loader.exec_module(filler)
        assert set(module.CLAIM_VERDICTS) == set(filler._CLAIM_BOXES)


class TestItReadsTheClaimSheet:
    def test_a_claim_sheet_is_read_by_the_coder_itself(self, tmp_path: Path) -> None:
        """Il giro provato in locale passava da `rq3_audit_fill.py` e dal lettore,
        mai da `read_blocks` del codificatore, che fissava la lettera `A`. Il
        preflight sul cluster lo ha preso: questo test lo prende prima."""
        module = _load()
        sheet = tmp_path / "claim_sheet.md"
        sheet.write_text(
            SHEET.replace("## A0001", "## C0001").replace("## A0002", "## C0002"), encoding="utf-8"
        )
        assert [b.code for b in module.read_blocks(sheet)] == ["C0001", "C0002"]


class TestTheJobPreflightAcceptsBothSheets:
    @pytest.mark.skipif(
        not (REPO / "hpc" / "audit_coder.sbatch").is_file(),
        reason="i job Slurm (hpc/) non sono nel repository pubblico",
    )
    def test_the_sbatch_block_pattern_is_not_pinned_to_a_letter(self) -> None:
        """Terza copia della stessa regex fissata ad `A`, in bash dentro lo sbatch.
        Il job e' fallito in due secondi sul foglio delle asserzioni, dopo che il
        riempitore e il codificatore Python erano gia' stati corretti: un
        preflight che nessun test esegue e' un preflight che nessuno ha provato."""
        import re

        text = (REPO / "hpc" / "audit_coder.sbatch").read_text(encoding="utf-8")
        patterns = re.findall(r"grep -[qc]E '(\^## [^']+)'", text)
        assert patterns, "lo sbatch non ha piu' un preflight sui blocchi"
        for pattern in patterns:
            assert re.search(pattern.replace("^", "(?m)^", 1), "## C0001\n"), pattern
            assert re.search(pattern.replace("^", "(?m)^", 1), "## A0001\n"), pattern
