/**
 * The model writes its steps in Italian with the maths in plain ASCII:
 * `det(A) = (3k+1)(k^2+2)`, `2*u2*v2`, `A = [[1,2],[3,4]]`. Read as text, a
 * long formula is hard to follow; this finds the formulas inside the sentence
 * and turns each into LaTeX for KaTeX.
 *
 * It is presentation only, and it errs towards leaving text alone: a span is a
 * formula only if it carries an operator, a matrix, a subscript or a tuple,
 * and a span whose brackets do not balance stays text. The caller renders a
 * formula KaTeX refuses as the text it came from, so nothing the model wrote
 * is ever hidden or changed, only typeset.
 */

export type Segment = { math: false; text: string } | { math: true; text: string; tex: string };

type Kind = "num" | "var" | "func" | "op" | "open" | "close" | "comma" | "matrix" | "space" | "word" | "stop" | "latex";
interface Token {
  kind: Kind;
  raw: string;
  tex: string;
}

const GREEK: Record<string, string> = {
  α: "\\alpha", β: "\\beta", γ: "\\gamma", δ: "\\delta", ε: "\\varepsilon", θ: "\\theta",
  λ: "\\lambda", μ: "\\mu", ν: "\\nu", π: "\\pi", ρ: "\\rho", σ: "\\sigma", τ: "\\tau",
  φ: "\\varphi", ω: "\\omega", Δ: "\\Delta", Σ: "\\Sigma",
};

/** Symbols that stand where a letter would: `(Im f)^⊥`, `t ∈ ℝ`. */
const SYMBOLS: Record<string, string> = {
  "⊥": "\\perp ", "∞": "\\infty ", "ℝ": "\\mathbb{R}", "ℂ": "\\mathbb{C}", "ℕ": "\\mathbb{N}",
  "ℤ": "\\mathbb{Z}", "ℚ": "\\mathbb{Q}", "∅": "\\emptyset ",
};

const FUNCS: Record<string, string> = {
  det: "\\det", dim: "\\dim", ker: "\\ker", Ker: "\\operatorname{Ker}", cos: "\\cos", sin: "\\sin",
  tan: "\\tan", log: "\\log", ln: "\\ln", exp: "\\exp", rank: "\\operatorname{rank}",
  rango: "\\operatorname{rango}", rg: "\\operatorname{rg}", Im: "\\operatorname{Im}",
  tr: "\\operatorname{tr}", proj: "\\operatorname{proj}", span: "\\operatorname{span}",
  adj: "\\operatorname{adj}", rk: "\\operatorname{rk}",
};

const OPS: [string, string][] = [
  ["=>", "\\Rightarrow"], ["<-", "\\leftarrow"], ["<=", "\\leq"], [">=", "\\geq"], ["!=", "\\neq"], ["->", "\\to"],
  ["≠", "\\neq"], ["≥", "\\geq"], ["≤", "\\leq"], ["→", "\\to"], ["⇒", "\\Rightarrow"],
  ["⇔", "\\Leftrightarrow"], ["×", "\\times"], ["·", "\\cdot"], ["*", "\\cdot"], ["∈", "\\in"],
  ["±", "\\pm"], ["√", "\\sqrt"], ["^", "^"],
  ["=", "="], ["+", "+"], ["-", "-"], ["/", "/"], ["<", "<"], [">", ">"], ["'", "'"],
];

/** Operators that make a span a formula; `-` and `'` alone do not. */
const MARKS = new Set(["=", "^", "\\cdot", "/", "\\times", "\\neq", "\\geq", "\\leq", "\\to", "\\Rightarrow",
  "\\Leftrightarrow", "\\sqrt", "\\in", "<", ">", "\\pm"]);

/** Single letters that are Italian words when they stand between spaces. */
const ITALIAN = new Set(["e", "a", "o", "E", "O"]);

function tokenize(text: string): Token[] {
  const out: Token[] = [];
  let i = 0;
  const push = (kind: Kind, raw: string, tex = raw) => out.push({ kind, raw, tex });
  while (i < text.length) {
    const rest = text.slice(i);
    const ch = text[i];
    const matrix = /^\[\s*\[/.test(rest) ? readMatrix(text, i) : null;
    if (matrix) {
      push("matrix", text.slice(i, matrix.end), matrix.tex);
      i = matrix.end;
      continue;
    }
    let m = /^\s+/.exec(rest);
    if (m) { push("space", m[0], " "); i += m[0].length; continue; }
    m = /^\d+(?:\.\d+)?/.exec(rest);
    if (m) { push("num", m[0]); i += m[0].length; continue; }
    if (SYMBOLS[ch]) {
      push("var", ch, SYMBOLS[ch]);
      i += 1;
      continue;
    }
    if (GREEK[ch]) {
      const sub = /^_?(\d+)/.exec(text.slice(i + 1));
      push("var", ch + (sub ? sub[0] : ""), GREEK[ch] + (sub ? `_{${sub[1]}}` : "") + " ");
      i += 1 + (sub ? sub[0].length : 0);
      continue;
    }
    m = /^[A-Za-zÀ-ÖØ-öø-ÿ]+/.exec(rest);
    if (m) {
      const word = m[0];
      let j = i + word.length;
      if (word === "sqrt") {
        push("op", word, "\\sqrt ");
        i = j;
        continue;
      }
      if (FUNCS[word]) {
        const sub = /^_([A-Za-z0-9]+)/.exec(text.slice(j));
        push("func", word + (sub ? sub[0] : ""), FUNCS[word] + (sub ? `_{${sub[1]}}` : "") + " ");
        i = j + (sub ? sub[0].length : 0);
        continue;
      }
      if (word.length === 1 && /[A-Za-z]/.test(word)) {
        const sub = /^(?:_([A-Za-z0-9]+)|(\d+))/.exec(text.slice(j));
        const index = sub ? (sub[1] ?? sub[2]) : "";
        j += sub ? sub[0].length : 0;
        const before = text[i - 1] ?? " ";
        const after = text[j] ?? " ";
        const alone = /\s/.test(before) && /\s/.test(after);
        if (!index && alone && ITALIAN.has(word)) { push("word", word); i = j; continue; }
        if (!index && word === "i" && /^\s+[A-Za-zÀ-ÖØ-öø-ÿ]{2,}/.test(text.slice(j))) { push("word", word); i = j; continue; }
        const base = word === "R" && text[j] === "^" ? "\\mathbb{R}" : word;
        push("var", text.slice(i, j), index ? `${base}_{${index}}` : base);
        i = j;
        continue;
      }
      if (isProduct(word, out, text.slice(j))) {
        push("var", word, word);
        i = j;
        continue;
      }
      push("word", word);
      i = j;
      continue;
    }
    // LaTeX written without delimiters: a command, its brace groups, its indices.
    // `\left` and `\right` stay apart from the bracket after them, which the
    // bracket logic pairs as any other.
    const command = /^\\([a-zA-Z]+)/.exec(rest);
    if (command) {
      let end = i + command[0].length;
      if (command[1] !== "left" && command[1] !== "right") {
        end = latexArguments(text, end);
      }
      push("latex", text.slice(i, end), `${text.slice(i, end)} `);
      i = end;
      continue;
    }
    if (ch === "\\" && (text[i + 1] === "{" || text[i + 1] === "}")) {
      push(text[i + 1] === "{" ? "open" : "close", text.slice(i, i + 2), text[i + 1] === "{" ? "\\{" : "\\}");
      i += 2;
      continue;
    }
    if (ch === "\\" && i + 1 < text.length && /[|,;! ]/.test(text[i + 1])) {
      push("latex", text.slice(i, i + 2), `${text.slice(i, i + 2)} `);
      i += 2;
      continue;
    }
    const op = OPS.find(([o]) => rest.startsWith(o));
    if (op) { push("op", op[0], op[1].startsWith("\\") ? `${op[1]} ` : op[1]); i += op[0].length; continue; }
    if ("([{⟨|".includes(ch)) {
      push("open", ch, ch === "{" ? "\\{" : ch === "⟨" ? "\\langle " : ch === "|" ? "|" : ch);
      i += 1;
      continue;
    }
    if (")]}⟩".includes(ch)) { push("close", ch, ch === "}" ? "\\}" : ch === "⟩" ? "\\rangle " : ch); i += 1; continue; }
    if (ch === ",") { push("comma", ch, ",\\,"); i += 1; continue; }
    push("stop", ch);
    i += 1;
  }
  return out;
}

/** Short words of the courses' languages, never read as a product of variables. */
const STOPWORDS = new Set(
  "di da il la lo le li gli si se in un ed ad al ma ne ci vi ha ho sa so fa va e a o i is it of to be by an as at on or if no we us so do".split(" "),
);

/**
 * `kz`, `ky`: a product of two single-letter variables, written by juxtaposition,
 * only where an operator touches it (`x - ky + z = 0`) and never a short word.
 */
function isProduct(word: string, before: Token[], after: string): boolean {
  if (!/^[a-zA-Z]{2}$/.test(word) || STOPWORDS.has(word.toLowerCase()) || FUNCS[word]) return false;
  const last = before[before.length - 1];
  const previous = [...before].reverse().find((t) => t.kind !== "space");
  // An operator before it, or a coefficient written against it (`2xy`), never a number a space away ("0 per").
  const touchesBefore =
    previous !== undefined && (["op", "open"].includes(previous.kind) || (previous.kind === "num" && last === previous));
  const touchesAfter = /^\s*[=+\-*/^)]/.test(after);
  return touchesBefore || touchesAfter;
}

/** Past a command: its `{...}` groups, then any `_x`, `^x`, `_{...}`, `^{...}`, in one piece. */
function latexArguments(text: string, from: number): number {
  let end = from;
  const group = (at: number): number => {
    let depth = 0;
    for (let k = at; k < text.length; k++) {
      if (text[k] === "{") depth++;
      else if (text[k] === "}" && --depth === 0) return k + 1;
    }
    return -1;
  };
  for (;;) {
    if (text[end] === "{") {
      const closed = group(end);
      if (closed < 0) return end;
      end = closed;
    } else if ((text[end] === "_" || text[end] === "^") && end + 1 < text.length) {
      if (text[end + 1] === "{") {
        const closed = group(end + 1);
        if (closed < 0) return end;
        end = closed;
      } else if (/[A-Za-z0-9]/.test(text[end + 1])) {
        end += 2;
      } else {
        return end;
      }
    } else {
      return end;
    }
  }
}

/** `[[1,2],[3,4]]` as a pmatrix, or null when it is not a well-formed list of rows. */
function readMatrix(text: string, start: number): { end: number; tex: string } | null {
  let depth = 0;
  let end = -1;
  for (let k = start; k < text.length; k++) {
    if (text[k] === "[") depth++;
    else if (text[k] === "]") {
      depth--;
      if (depth === 0) { end = k + 1; break; }
    }
  }
  if (end < 0) return null;
  const inner = text.slice(start + 1, end - 1).trim();
  const rows = inner.match(/\[[^[\]]*\]/g);
  if (!rows || rows.join("").replace(/[\s,]/g, "") !== inner.replace(/[\s,]/g, "")) return null;
  const body = rows
    .map((row) => row.slice(1, -1).split(",").map((cell) => toTex(tokenize(cell.trim()))).join(" & "))
    .join(" \\\\ ");
  return { end, tex: `\\begin{pmatrix} ${body} \\end{pmatrix}` };
}

interface Item {
  tex: string;
  /** An operand: a number, a name, a bracketed group, or what the rules below built from them. */
  atom: boolean;
  /** For a bracketed group, its content without the brackets: a fraction or an exponent drops them. */
  inner?: string;
  num?: boolean;
  op?: string;
}

/** The index of the bracket closing the one at `open`, or -1. */
function matching(tokens: Token[], open: number): number {
  let depth = 0;
  for (let k = open; k < tokens.length; k++) {
    if (tokens[k].kind === "open" && tokens[k].raw !== "|") depth++;
    if (tokens[k].kind === "close" && --depth === 0) return k;
  }
  return -1;
}

const BRACKETS: Record<string, [string, string]> = {
  "(": ["(", ")"], "[": ["[", "]"], "{": ["\\{", "\\}"], "\\{": ["\\{", "\\}"], "⟨": ["\\langle ", "\\rangle "],
};

/** Tokens as operands and operators, each bracketed group already one operand. */
function items(tokens: Token[]): Item[] {
  const out: Item[] = [];
  for (let k = 0; k < tokens.length; k++) {
    const t = tokens[k];
    if (t.kind === "space") continue;
    const end = t.kind === "open" && t.raw !== "|" ? matching(tokens, k) : -1;
    if (end > k) {
      const inner = toTex(tokens.slice(k + 1, end));
      const [l, r] = BRACKETS[t.raw];
      const tall = /\\frac|pmatrix/.test(inner);
      const tex = tall ? `\\left${l.trim()}${inner}\\right${r.trim()}` : `${l}${inner}${r}`;
      // det(A), f(x), 2(3k+1): a name or a number touching its bracket is one operand with it.
      const prev = out[out.length - 1];
      if (prev && t.raw === "(" && ["func", "var", "num"].includes(prev.op ?? "") && tokens[k - 1]?.kind !== "space") {
        out[out.length - 1] = { tex: `${prev.tex}${tex}`, atom: true };
      } else {
        out.push({ tex, atom: true, inner });
      }
      k = end;
      continue;
    }
    const operand = ["num", "var", "matrix"].includes(t.kind) || (t.kind === "latex" && !/^\\(left|right)$/.test(t.raw));
    out.push({ tex: t.tex, atom: operand, num: t.kind === "num", op: t.kind === "op" ? t.raw : t.kind });
  }
  return out;
}

/** Exponents and roots take the operand that follows them. */
function bindPowers(list: Item[]): Item[] {
  const out: Item[] = [];
  for (let i = 0; i < list.length; i++) {
    const it = list[i];
    const next = list[i + 1];
    const signed = next?.op === "-" && list[i + 2]?.atom;
    if ((it.op === "^" || it.op === "√" || it.op === "sqrt") && next && (next.atom || signed)) {
      const arg = signed ? `-${list[i + 2].inner ?? list[i + 2].tex}` : (next.inner ?? next.tex);
      i += signed ? 2 : 1;
      if (it.op === "^") {
        const base = out.pop();
        out.push({ tex: `${base ? base.tex : ""}^{${arg}}`, atom: true });
      } else {
        out.push({ tex: `\\sqrt{${arg}}`, atom: true });
      }
      continue;
    }
    out.push(it);
  }
  return out;
}

/** a/b as a fraction; a*b as juxtaposition, or × between two numbers, as one writes them by hand. */
function bindProducts(list: Item[]): Item[] {
  const out: Item[] = [];
  for (let i = 0; i < list.length; i++) {
    const it = list[i];
    const prev = out[out.length - 1];
    const next = list[i + 1];
    if ((it.op === "/" || it.op === "*") && prev?.atom && next?.atom) {
      i++;
      out.pop();
      if (it.op === "/") {
        out.push({ tex: `\\frac{${prev.inner ?? prev.tex}}{${next.inner ?? next.tex}}`, atom: true });
      } else {
        const sep = /^[\d.]/.test(next.tex) || next.tex.startsWith("-") ? "\\times " : prev.num ? "" : "\\cdot ";
        out.push({ tex: `${prev.tex}${sep}${next.tex}`, atom: true });
      }
      continue;
    }
    out.push(it);
  }
  return out;
}

/** The LaTeX for a run of formula tokens. */
function toTex(tokens: Token[]): string {
  return bindProducts(bindPowers(items(tokens)))
    .map((it) => it.tex)
    .join(" ")
    .replace(/\s+/g, " ")
    .replace(/\s+'/g, "'") // x'' is one double prime; a space between the two is an error in KaTeX
    .trim();
}

const IN_FORMULA: Set<Kind> = new Set(["num", "var", "func", "op", "open", "close", "matrix", "space", "comma", "latex"]);

function qualifies(run: Token[]): boolean {
  if (run.some((t) => t.kind === "latex")) return true; // LaTeX is maths by definition
  if (run.some((t) => t.kind === "matrix" || (t.kind === "op" && MARKS.has(t.tex.trim())))) return true;
  if (run.some((t) => t.kind === "var" && (/[_\d]/.test(t.raw) || GREEK[t.raw[0]]))) {
    return run.some((t) => t.kind === "open" || t.kind === "op" || t.kind === "func") || run.length === 1;
  }
  // A tuple: (1, -2, -1).
  return run.some((t) => t.raw === "(") && run.some((t) => t.kind === "comma") && run.some((t) => t.kind === "num");
}

/** Brackets balance, and no comma sits outside them (a comma there ends a clause, not a formula). */
function balanced(run: Token[]): boolean {
  let depth = 0;
  for (const t of run) {
    if (t.kind === "open" && t.raw !== "|") depth++;
    if (t.kind === "close") depth--;
    if (depth < 0) return false;
    if (t.kind === "comma" && depth === 0) return false;
  }
  return depth === 0;
}

/** Cut a run at every comma that sits outside brackets and is followed by a space. */
function splitClauses(run: Token[]): Token[][] {
  const pieces: Token[][] = [[]];
  let depth = 0;
  for (let k = 0; k < run.length; k++) {
    const t = run[k];
    if (t.kind === "open" && t.raw !== "|") depth++;
    if (t.kind === "close") depth--;
    if (t.kind === "comma" && depth <= 0 && run[k + 1]?.kind === "space") {
      pieces.push([t], []);
      continue;
    }
    pieces[pieces.length - 1].push(t);
  }
  return pieces.filter((p) => p.length);
}

/** The first bracket in [lo, hi) with no partner: a close with no open before it, else the last unclosed open. */
function unmatched(piece: Token[], lo: number, hi: number): number | null {
  const stack: number[] = [];
  for (let k = lo; k < hi; k++) {
    if (piece[k].kind === "open" && piece[k].raw !== "|") stack.push(k);
    else if (piece[k].kind === "close") {
      if (!stack.length) return k;
      stack.pop();
    }
  }
  return stack.length ? stack[stack.length - 1] : null;
}

const RELATIONS = new Set(["=", "\\to", "\\Rightarrow", "\\Leftrightarrow", "\\neq", "\\geq", "\\leq", "<", ">", "\\in"]);

/**
 * The formula inside a piece, as [lo, hi): without the spaces around it, a
 * relation hanging at either end ("dimensione = 1" has no left side), or a
 * bracket the sentence opened or closed around it ("λ = 1 (molteplicità ...").
 */
function trim(piece: Token[]): [number, number] {
  let lo = 0;
  let hi = piece.length;
  for (let changed = true; changed && lo < hi; ) {
    changed = false;
    const first = piece[lo];
    const last = piece[hi - 1];
    if (first.kind === "space" || (first.kind === "op" && (RELATIONS.has(first.tex.trim()) || first.tex === "^"))) { lo++; changed = true; continue; }
    if (last.kind === "space" || (last.kind === "op" && last.raw !== "'")) { hi--; changed = true; continue; }
    const cut = unmatched(piece, lo, hi);
    if (cut === null) break;
    // The formula is the larger side of the stray bracket: "(con v = (1, 2))" keeps what precedes the last ")".
    if (piece[cut].kind === "open" ? cut - lo >= hi - cut - 1 : cut - lo > hi - cut - 1) hi = cut;
    else lo = cut + 1;
    changed = true;
  }
  return [lo, hi];
}

/** A fraction set at full size, as on a page, not squeezed into the line. */
function display(tex: string): string {
  return tex.includes("\\frac") ? `\\displaystyle ${tex}` : tex;
}

/**
 * LaTeX the model wrote without dollars: an environment (`\\begin{array}...\\end{array}`,
 * a `pmatrix`), with the `\\left( ... \\right)` around it and the command before it
 * (`\\det`) when there are. It is
 * already LaTeX, so it is handed to KaTeX as written; the ASCII reading would
 * take it apart.
 */
const RAW_LATEX =
  /(?:\\[a-zA-Z]+\s*)?(?:\\left\s*(?:\(|\[|\\\{|\|)\s*)?\\begin\{([a-zA-Z]+\*?)\}[\s\S]*?\\end\{\1\}(?:\s*\\right\s*(?:\)|\]|\\\}|\||\.))?/g;

/** The text cut into plain spans and formulas, in order; joining every `text` gives the input back. */
export function segments(text: string): Segment[] {
  const out: Segment[] = [];
  let at = 0;
  for (const match of text.matchAll(RAW_LATEX)) {
    out.push(...asciiSegments(text.slice(at, match.index)));
    out.push({ math: true, text: match[0], tex: match[0] });
    at = (match.index ?? 0) + match[0].length;
  }
  out.push(...asciiSegments(text.slice(at)));
  return out.filter((s) => s.text.length);
}

function asciiSegments(text: string): Segment[] {
  const tokens = tokenize(text);
  const out: Segment[] = [];
  const plain = (raw: string) => {
    const last = out[out.length - 1];
    if (last && !last.math) last.text += raw;
    else out.push({ math: false, text: raw });
  };
  const emit = (run: Token[]) => {
    for (const piece of splitClauses(run)) {
      let lo: number;
      let hi: number;
      [lo, hi] = trim(piece);
      const core = piece.slice(lo, hi);
      const lead = piece.slice(0, lo).map((t) => t.raw).join("");
      const trail = piece.slice(hi).map((t) => t.raw).join("");
      if (core.length && balanced(core) && qualifies(core)) {
        plain(lead);
        out.push({ math: true, text: core.map((t) => t.raw).join(""), tex: display(toTex(core)) });
        plain(trail);
      } else {
        plain(piece.map((t) => t.raw).join(""));
      }
    }
  };
  let run: Token[] = [];
  for (const t of tokens) {
    if (IN_FORMULA.has(t.kind)) {
      run.push(t);
      continue;
    }
    emit(run);
    run = [];
    plain(t.raw);
  }
  emit(run);
  return out.filter((s) => s.text.length);
}

/**
 * A backslash the model's JSON swallowed. Writing `\\begin` as `"\begin"` in JSON
 * makes `\b` a backspace, so the step arrives as a control character followed by
 * `egin`; `\f` (`\frac`), `\t` (`\times`, `\text`), `\r` (`\right`) and `\n`
 * (`\neq`) go the same way. About 3% of the recorded steps carry one. Repaired
 * for the screen only, never in the record: the backspace and form feed always
 * (no text means them), the other three only before the rest of a command, so a
 * real line break stays one.
 */
export function repairEscapes(text: string): string {
  return text
    .replace(/\x08/g, "\\b")
    .replace(/\x0c/g, "\\f")
    .replace(/\t(?=(?:imes|ext|heta|au|o\b|riangle|ilde|op|frac)\b)/g, "\\t")
    .replace(/\r(?=(?:ight|ightarrow|ho|m|angle)\b|ight)/g, "\\r")
    .replace(/\n(?=(?:eq|abla|ewline|eg|ot\b)\b)/g, "\\n")
    // `\\end` written as `\end`: what is left is a backslash (or none), a line break, "end{".
    .replace(/\\?\n(?=end\{)/g, "\\");
}

/**
 * What the model wrote in LaTeX's own conventions, as the page reads it:
 * `\( ... \)` and `\[ ... \]` become `$...$` and `$$...$$`; an accent written
 * `\e` or `\a` (Qwen3 writing "è") becomes the letter when no command follows;
 * a `\ref{...}` into the book's numbering, which nobody here can follow, goes,
 * as it goes from the book's own texts. For the screen only.
 */
export function repairLatexText(text: string): string {
  const accents: Record<string, string> = { e: "è", a: "à", o: "ò", u: "ù", i: "ì" };
  return text
    .replace(/\\\(([\s\S]*?)\\\)/g, (_, m: string) => `$${m}$`)
    .replace(/\\\[([\s\S]*?)\\\]/g, (_, m: string) => `$$${m}$$`)
    .replace(/\\([eaoui])(?![a-zA-Z])/g, (_, v: string) => accents[v])
    .replace(/\s*\\(?:page)?ref\s*\{[^}]*\}/g, "")
    // The book's editor writes `\func{Im}` (copied by a model from the retrieved text); `\im` is a model's own.
    .replace(/\\func\{([^}]*)\}/g, "\\operatorname{$1}")
    .replace(/\\im(?![a-zA-Z])/g, "\\operatorname{Im}");
}

/**
 * Environments the model opened and closed wrong, closed as it meant them:
 * `/end{env}` for `\end{env}`; an environment never closed ends where it is
 * reopened (`\begin{env}` again, after a stray `\\` or not), where a `\right)`
 * comes, or at the end of the text; and inside one, rows parted by a single
 * backslash --- `\\` having lost half of itself to the JSON --- get both halves
 * back. For the screen only; an environment written right is left as it is.
 */
export function repairEnvironments(text: string): string {
  // `/end{env}` and `\\-end{env}` (a row break, then a dash where the backslash was): `\end{env}`.
  let out = text.replace(/(?:\\\\)?[/-](begin|end)\{([a-zA-Z]+\*?)\}/g, "\\$1{$2}");
  const opening = /\\begin\{([a-zA-Z]+\*?)\}/g;
  let at = 0;
  let result = "";
  for (let m = opening.exec(out); m !== null; m = opening.exec(out)) {
    const env = m[1];
    const bodyStart = m.index + m[0].length;
    const tail = out.slice(bodyStart);
    const end = tail.indexOf(`\\end{${env}}`);
    const sameReopen = new RegExp(`\\\\*\\\\begin\\{${env.replace("*", "\\*")}\\}`).exec(tail);
    let bodyEnd: number;
    let closeEnd: number;
    if (end >= 0 && (sameReopen === null || sameReopen.index > end)) {
      bodyEnd = bodyStart + end;
      closeEnd = bodyEnd + `\\end{${env}}`.length;
    } else {
      const right = /\\right\s*[).\]]/.exec(tail);
      const stops = [sameReopen, right].filter((x): x is RegExpExecArray => x !== null).sort((a, b) => a.index - b.index);
      const stop = stops[0];
      bodyEnd = bodyStart + (stop ? stop.index : tail.length);
      closeEnd = bodyStart + (stop ? stop.index + stop[0].length : tail.length);
    }
    const body = out.slice(bodyStart, bodyEnd).replace(/(?<!\\)\\(?=\s|$)/g, "\\\\");
    result += out.slice(at, m.index) + `\\begin{${env}}${body.trimEnd()} \\end{${env}}`;
    at = closeEnd;
    opening.lastIndex = closeEnd;
  }
  return result + out.slice(at);
}
