/**
 * Every exercise and worked solution of the course book, as the page receives
 * them, through KaTeX: no formula refused, no LaTeX command left in the prose.
 *
 * The book's own macros (Scientific Word's `\func`, `\FRAME`), environments cut
 * in two by the split into lettered parts, references split by a `%` line
 * continuation: each was found by reading all 619 texts this way, and each
 * showed on the page in red or as source. This keeps the reading from being a
 * one-off. The texts are derived and gitignored, and the conversion is Python's
 * (`webapp/scripts/book_markdown.py`); where either is missing the test skips,
 * saying why.
 */
import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import katex from "katex";
import { describe, expect, it } from "vitest";

const REPO = resolve(__dirname, "../../..");
const PYTHON = resolve(REPO, ".venv/bin/python");

interface Text {
  id: string;
  field: string;
  md: string;
}

function load(): { texts: Text[] } | { skip: string } {
  if (!existsSync(PYTHON)) return { skip: `no Python environment at ${PYTHON}` };
  const out = execFileSync(PYTHON, ["webapp/scripts/book_markdown.py"], {
    cwd: REPO,
    env: { ...process.env, PYTHONPATH: "src:webapp/backend" },
    maxBuffer: 64 * 1024 * 1024,
  });
  return JSON.parse(out.toString("utf-8"));
}

const book = load();

/** The formulas of one text, and its prose with them taken out. */
function split(md: string): { maths: string[]; prose: string } {
  const maths: string[] = [];
  const prose = md
    .replace(/\$\$([\s\S]*?)\$\$/g, (_, m: string) => (maths.push(m), " "))
    .replace(/\$([^$]+)\$/g, (_, m: string) => (maths.push(m), " "));
  return { maths, prose };
}

describe("the course book on screen", () => {
  it.skipIf("skip" in book)(`every formula reads in KaTeX${"skip" in book ? ` (skipped: ${book.skip})` : ""}`, () => {
    const texts = "texts" in book ? book.texts : [];
    expect(texts.length).toBeGreaterThan(0);
    const refused: string[] = [];
    for (const text of texts) {
      for (const formula of split(text.md).maths) {
        try {
          katex.renderToString(formula, { throwOnError: true, displayMode: true, strict: "ignore" });
        } catch (error) {
          refused.push(`${text.id} ${text.field}: ${String((error as Error).message).slice(0, 120)}`);
        }
      }
    }
    expect(refused).toEqual([]);
  });

  it.skipIf("skip" in book)("no LaTeX command is left in the prose, and no stray dollar", () => {
    const texts = "texts" in book ? book.texts : [];
    const left: string[] = [];
    for (const text of texts) {
      const { prose } = split(text.md);
      for (const command of prose.match(/\\[A-Za-z]+\*?/g) ?? []) left.push(`${text.id} ${text.field}: ${command}`);
      if (prose.includes("$")) left.push(`${text.id} ${text.field}: unpaired $`);
    }
    expect(left).toEqual([]);
  });
});
