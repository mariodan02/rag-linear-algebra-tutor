#!/usr/bin/env python3
"""La pagina per codificare a mano l'aderenza al metodo del libro (D142), da aprire nel browser.

    python scripts/method_page.py ~/.cache/linalg-rag/metodo/validazione \\
        --out ~/Scrivania/codifica-metodo/codifica_metodo.html

**Perché esiste.** La scheda in Markdown porta il LaTeX del libro com'è scritto,
con i rimandi (`\\ref`, `\\pageref`) e le macro di Scientific Word: leggerla
vuol dire leggere sorgente, e convertirla a mano in Markdown ha lasciato residui
(un rimando diventato «(eqruot) --»). Qui il LaTeX va a MathJax, che legge da
solo `eqnarray`, `equation*` e `array`; si tolgono soltanto l'apparato dei
rimandi e le poche macro che MathJax non conosce.

**Resta cieca.** La pagina si costruisce da `ingressi_metodo.jsonl`, che porta
codice, problema, soluzione del libro e passi, e nient'altro: né il braccio né
l'item. Un controllo lo verifica prima di scrivere.

**Il lavoro sta nel browser, il risultato in un file.** Ogni scelta si salva in
`localStorage`; il pulsante scarica `codifica_metodo.csv` con le colonne del
foglio vuoto, da mettere al posto di quello nella cartella della codifica.
MathJax si carica dalla rete; il testo del corso non esce dalla macchina.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

#: I campi che un ingresso può portare. Uno in più potrebbe dire il braccio.
FIELDS = {"code", "problem", "book", "steps"}
MATHJAX = "https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-chtml.min.js"

#: Apparato e macro di Scientific Word che MathJax non legge, nell'ordine in cui
#: si applicano: prima i rimandi con la loro pagina, poi quelli soli.
_REWRITES: tuple[tuple[str, str], ...] = (
    (r",?\s*pag\.\s*\\pageref\s*\{[^}]*\}", ""),
    (r"\\pageref\s*\{[^}]*\}", ""),
    (r"\\ref\s*\{[^}]*\}", "[rif.]"),
    (r"\\label\s*\{[^}]*\}", ""),
    (r"\\func\{([^}]*)\}", r"\\operatorname{\1}"),
    (r"\\`\{\\i\}", "ì"),
    (r"\\(?:begin|end)\{proof\}", ""),
    (r"\\(?:begin|end)\{itemize\}", ""),
)
_LARGE = re.compile(r"\{\\Large\s*([^}]*?)\s*\}")
_EMPH = re.compile(r"\\emph\{([^}]*)\}")
_ITEM = re.compile(r"\\item(?:\[([^\]]*)\])?")


def clean(tex: str) -> str:
    """Il LaTeX del libro pronto per MathJax, già sfuggito per l'HTML."""
    for pattern, replacement in _REWRITES:
        tex = re.sub(pattern, replacement, tex)
    text = html.escape(tex, quote=False)
    text = _LARGE.sub(r"<b>\1</b>", text)
    text = _EMPH.sub(r"<i>\1</i>", text)
    text = _ITEM.sub(lambda m: f"<br>{m.group(1) or '•'} ", text)
    # I paragrafi sono le righe vuote del sorgente; gli altri a capo sono impaginazione.
    return re.sub(r"\n[ \t]*\n\s*", "<br><br>", text.strip())


def records(sheet_dir: Path) -> list[dict[str, Any]]:
    # split("\n"), non splitlines(): un testo puo' portare U+2028.
    lines = (sheet_dir / "ingressi_metodo.jsonl").read_text(encoding="utf-8").split("\n")
    found = [json.loads(line) for line in lines if line.strip()]
    for record in found:
        if set(record) != FIELDS:
            raise SystemExit(f"{record.get('code')}: l'ingresso porta {sorted(record)}")
    return found


def payload(found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "code": r["code"],
            "problem": clean(r["problem"]),
            "book": clean(r["book"]),
            "steps": [html.escape(s, quote=False) for s in r["steps"]],
        }
        for r in found
    ]


PAGE = """<!doctype html>
<html lang="it"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Codifica del metodo</title>
<script>
window.MathJax = {tex: {inlineMath: [["$", "$"]], displayMath: [["$$", "$$"]],
  processEnvironments: true}, options: {skipHtmlTags: ["script", "style", "textarea", "input"]}};
</script>
<script src="__MATHJAX__" async></script>
<style>
:root { --bg: #fbfbf9; --fg: #1d1d1b; --muted: #6b6b66; --line: #ddddd6; --accent: #1f5f99; }
body { margin: 0; background: var(--bg); color: var(--fg);
  font: 16px/1.55 Georgia, serif; }
header { position: sticky; top: 0; background: var(--bg); border-bottom: 1px solid var(--line);
  padding: 10px 16px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; z-index: 1; }
main { max-width: 1600px; margin: 0 auto; padding: 16px; }
.side { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; align-items: start; }
.side > div { min-width: 0; background: #fff; border: 1px solid var(--line);
  border-radius: 8px; padding: 0 16px 12px; }
@media (max-width: 900px) { .side { grid-template-columns: 1fr; } }
h2 { font-size: 15px; letter-spacing: .04em; text-transform: uppercase; color: var(--muted);
  margin: 28px 0 8px; font-family: system-ui, sans-serif; }
.box { overflow-x: auto; }
ol li { margin-bottom: 6px; }
button { font: 14px system-ui, sans-serif; padding: 6px 12px; border: 1px solid var(--line);
  background: #fff; border-radius: 6px; cursor: pointer; }
button.on { background: var(--accent); color: #fff; border-color: var(--accent); }
.verdict { display: flex; gap: 8px; flex-wrap: wrap; margin: 8px 0 12px; }
label { display: block; font: 13px system-ui, sans-serif; color: var(--muted); margin-top: 8px; }
input[type=text] { width: 100%; box-sizing: border-box; font: 15px system-ui, sans-serif;
  padding: 6px; border: 1px solid var(--line); border-radius: 6px; }
#status { font: 13px system-ui, sans-serif; color: var(--muted); }
.panel { background: #fff; border: 1px solid var(--line); border-radius: 8px; padding: 12px 16px; }
</style></head>
<body>
<header>
  <button id="prev">&larr;</button><b id="code"></b><button id="next">&rarr;</button>
  <span id="status"></span>
  <button id="save" style="margin-left:auto">Scarica codifica_metodo.csv</button>
</header>
<main>
  <div class="panel">
    <b>Stesso metodo del libro?</b>
    <div class="verdict">
      <button data-v="same">same</button><button data-v="different">different</button>
      <button data-v="not_comparable">not_comparable</button>
    </div>
    <label>Metodo del libro, in poche parole<input type="text" id="book_method"></label>
    <label>Metodo della soluzione, in poche parole<input type="text" id="solution_method"></label>
    <label>Nota<input type="text" id="note"></label>
  </div>
  <h2>Problema</h2><div class="box" id="problem"></div>
  <div class="side">
    <div><h2>Soluzione del libro</h2><div class="box" id="book"></div></div>
    <div><h2>Soluzione generata</h2><ol id="steps"></ol></div>
  </div>
</main>
<script>
const DATA = __DATA__;
const KEY = "codifica-metodo-d142";
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { state = {}; }
let at = 0;
const $ = (id) => document.getElementById(id);
function store() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} }
function row(code) { return state[code] || (state[code] = {verdict: "", book_method: "",
  solution_method: "", note: ""}); }
function show() {
  const item = DATA[at], r = row(item.code);
  $("code").textContent = item.code + "  (" + (at + 1) + " di " + DATA.length + ")";
  $("problem").innerHTML = item.problem;
  $("book").innerHTML = item.book;
  $("steps").innerHTML = item.steps.map((s) => "<li>" + s + "</li>").join("");
  for (const f of ["book_method", "solution_method", "note"]) $(f).value = r[f];
  document.querySelectorAll("[data-v]").forEach((b) =>
    b.classList.toggle("on", b.dataset.v === r.verdict));
  const done = DATA.filter((d) => (state[d.code] || {}).verdict).length;
  $("status").textContent = done + " di " + DATA.length + " codificate";
  window.scrollTo(0, 0);
  if (window.MathJax && MathJax.typesetPromise) {
    MathJax.typesetClear([$("problem"), $("book")]);
    MathJax.typesetPromise([$("problem"), $("book")]);
  }
}
document.querySelectorAll("[data-v]").forEach((b) => b.onclick = () => {
  row(DATA[at].code).verdict = b.dataset.v; store(); show(); });
for (const f of ["book_method", "solution_method", "note"])
  $(f).oninput = () => { row(DATA[at].code)[f] = $(f).value; store(); };
$("prev").onclick = () => { if (at > 0) { at--; show(); } };
$("next").onclick = () => { if (at < DATA.length - 1) { at++; show(); } };
function cell(v) { return /[",\\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
$("save").onclick = () => {
  const lines = ["blind_code,verdict,book_method,solution_method,note"];
  for (const d of DATA) { const r = row(d.code);
    lines.push([d.code, r.verdict, r.book_method, r.solution_method, r.note].map(cell).join(",")); }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], {type: "text/csv"}));
  a.download = "codifica_metodo.csv"; a.click();
};
window.addEventListener("load", show);
</script>
</body></html>
"""


def render(data: list[dict[str, Any]]) -> str:
    # `</` dentro un letterale JSON chiuderebbe lo <script>.
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return PAGE.replace("__MATHJAX__", MATHJAX).replace("__DATA__", blob)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sheet_dir", type=Path, help="method_sheet.py's --out")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    found = records(args.sheet_dir)
    with (args.sheet_dir / "codifica_metodo.csv").open(encoding="utf-8", newline="") as h:
        codes = [row["blind_code"] for row in csv.DictReader(h)]
    if codes != [r["code"] for r in found]:
        raise SystemExit("ingressi e foglio non hanno gli stessi codici, nello stesso ordine")
    args.out.write_text(render(payload(found)), encoding="utf-8")
    print(f"{len(found)} soluzioni in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
