import katex from "katex";
import { describe, expect, it } from "vitest";
import { repairEnvironments, repairEscapes, repairLatexText, segments } from "./asciiMath";

// Steps as the recorded runs wrote them.
const STEPS = [
  "Calcolo il determinante di A usando la regola di Sarrus per una matrice 3x3: det(A) = (3k+1)(k^2+2)(1) + (2)(3)(2k) - (3k+1)(3)(1).",
  "Verifichiamo la positività: u·u = 2u2^2 + 3u3^2 ≥ 0 per tutti i reali u2, u3, quindi la prima parte della positività è soddisfatta.",
  "Formo la matrice A con i vettori di S come colonne: A = [[1,0,1,2,3],[-1,0,0,-1,-1],[0,2,-2,0,0]].",
  "Gli autovalori sono λ = 1 (molteplicità algebrica 2) e λ = 2 (molteplicità algebrica 1).",
  "Calcolare l'autospazio per λ = 2 risolvendo (A - 2I)v = 0: si ottiene v = t(1, -1, 1), quindi dimensione geometrica = 1.",
  "dobbiamo controllare che g sia lineare: g(u+v)=g(u)+g(v) e g(λu)=λg(u).",
  "Il piano π passante per P(1,0,3) e ortogonale a r (quindi con normale v_r = (1, -2, -1)) ha equazione: x - 2y - z + 2 = 0.",
  "x' = x cos(π/6) - y sin(π/6) = (√3/2)x - (1/2)y",
  "Una base B estratta da S è {(1,-1,0), (0,0,2), (1,0,-2)}.",
  "Calcolare il rango di A^T (o di A) mediante riduzione a scala di righe.",
  "Una base di (Im f)^⊥ è costituita dalle soluzioni, con t ∈ ℝ.",
];

const squeeze = (tex: string) => tex.replace(/\s+/g, "");
const formulas = (text: string) => segments(text).filter((s) => s.math).map((s) => s.text);

describe("asciiMath", () => {
  it("gives every step back unchanged when its pieces are joined", () => {
    for (const step of STEPS) expect(segments(step).map((s) => s.text).join("")).toBe(step);
  });

  it("produces LaTeX KaTeX accepts for every formula it finds", () => {
    for (const step of STEPS)
      for (const s of segments(step)) if (s.math) expect(() => katex.renderToString(s.tex, { throwOnError: true })).not.toThrow();
  });

  it("finds the formula and leaves the sentence around it", () => {
    expect(formulas(STEPS[0])).toEqual(["det(A) = (3k+1)(k^2+2)(1) + (2)(3)(2k) - (3k+1)(3)(1)"]);
    const tex = segments(STEPS[0]).find((s) => s.math);
    expect(tex?.math && tex.tex).toContain("k^{2}");
  });

  it("reads indices and matrices", () => {
    const first = segments(STEPS[1]).find((s) => s.math);
    expect(first?.math && squeeze(first.tex)).toBe(squeeze("u\\cdot u = 2u_{2}^{2} + 3u_{3}^{2} \\geq 0"));
    expect(segments(STEPS[2]).find((s) => s.math)).toMatchObject({ tex: expect.stringContaining("\\begin{pmatrix} 1 & 0 & 1 & 2 & 3 \\\\") });
  });

  it("leaves to the sentence the brackets and the words it opened", () => {
    expect(formulas(STEPS[3])).toEqual(["λ = 1", "λ = 2"]);
    expect(formulas(STEPS[5])).toEqual(["g(u+v)=g(u)+g(v)", "g(λu)=λg(u)"]);
    expect(formulas(STEPS[6])).toContain("v_r = (1, -2, -1)");
    expect(formulas(STEPS[9])).toEqual(["A^T"]);
    expect(formulas(STEPS[10])).toEqual(["(Im f)^⊥", "t ∈ ℝ"]);
  });

  it("reads row operations and inverses as the model writes them", () => {
    const tex = (text: string) => segments(text).filter((s) => s.math).map((s) => (s.math ? s.tex : ""));
    expect(tex("Eseguiamo: R_2 <- -R_2 + 2*R_1").map(squeeze)).toEqual([squeeze("R_{2} \\leftarrow -R_{2} + 2R_{1}")]);
    for (const inverse of ["A^{-1} = adj(A)/det(A)", "A^(-1) = adj(A)/det(A)", "A^-1 = adj(A)/det(A)"])
      expect(squeeze(tex(inverse)[0])).toMatch(/^(\\displaystyle)?A\^\{-1\}=/);
  });

  it("sets fractions, products and roots as one writes them by hand", () => {
    const tex = (text: string) => squeeze(segments(text).find((s) => s.math)?.math ? (segments(text).find((s) => s.math) as { tex: string }).tex : "");
    expect(tex("Il coefficiente è 12/144 = 1/12.")).toBe(squeeze("\\displaystyle \\frac{12}{144} = \\frac{1}{12}"));
    expect(tex("x' = (√3/2)x - (1/2)y")).toContain(squeeze("\\frac{\\sqrt{3}}{2}"));
    expect(tex("A^{-1} = 1/det(A) * adj(A)")).toContain(squeeze("\\frac{1}{\\det (A)}"));
    expect(tex("risulta 2*3 + 4*k = 6 + 4k")).toBe(squeeze("2\\times 3 + 4k = 6 + 4k"));
    expect(tex("Calcolo sqrt(2)*sqrt(2) = 2")).toBe(squeeze("\\sqrt{2}\\cdot\\sqrt{2} = 2"));
  });

  it("hands LaTeX written without dollars to KaTeX as it is", () => {
    // Qwen3, rq2_open_qwen3_loop, exercise 1 a), step 2.
    const step =
      "Calcoliamo il determinante della matrice A: det(A) = \\det\\left( \\begin{array}{ccc} 3k+1 & 2 & 2 \\\\ " +
      "3k+2 & k^2+2 & 3 \\\\ 2k & 1 & 1 \\end{array} \\right).";
    const parts = segments(step);
    expect(parts.map((s) => s.text).join("")).toBe(step);
    const raw = parts.find((s) => s.math && s.text.includes("begin{array}"));
    expect(raw?.math && raw.tex.startsWith("\\det\\left(")).toBe(true);
    expect(raw?.math && raw.tex.endsWith("\\right)")).toBe(true);
    for (const s of parts) if (s.math) expect(() => katex.renderToString(s.tex, { throwOnError: true })).not.toThrow();
    expect(parts.filter((s) => !s.math).map((s) => s.text).join("")).not.toContain("\\");
  });

  it("restores a backslash the model's JSON turned into a control character", () => {
    // What arrives: the control character, then the rest of the command.
    expect(repairEscapes("$\begin{cases} x=1 \\\\ y=2 \\end{cases}$")).toBe(
      String.raw`$\begin{cases} x=1 \\ y=2 \end{cases}$`,
    );
    expect(repairEscapes("$2 \times 3$")).toBe(String.raw`$2 \times 3$`);
    expect(repairEscapes("$" + String.raw`\left( x ` + "\right)$")).toBe(String.raw`$\left( x \right)$`);
    expect(repairEscapes("$\frac{1}{2}$")).toBe(String.raw`$\frac{1}{2}$`);
    // A real line break, or a tab, before ordinary words stays what it is.
    expect(repairEscapes("Quindi:\nquesto vale\tanche")).toBe("Quindi:\nquesto vale\tanche");
  });

  it("closes an environment the model reopened instead of closing, rows and all", () => {
    // Llama 3.3 70B, live, 2026-10-03, as the step arrived: rows parted by one
    // backslash, and `\\begin` where `\end` belongs.
    const step =
      "we get \\begin{pmatrix} 3k+1 & 2 & 2 \\ 1 & k^2 - 2 & 1 \\ 2k & 1 & 1 \\\\begin{pmatrix}. Next, a 1 in the first row.";
    const fixed = repairEnvironments(step);
    expect(fixed).toContain("\\begin{pmatrix} 3k+1 & 2 & 2 \\\\ 1 & k^2 - 2 & 1 \\\\ 2k & 1 & 1 \\end{pmatrix}. Next");
    const raw = segments(fixed).find((s) => s.math && s.text.includes("pmatrix"));
    expect(raw?.math && (() => katex.renderToString(raw.tex, { throwOnError: true }))).not.toThrow();
    // A well-formed environment is left exactly as it is.
    const good = "A = \\begin{pmatrix} 1 & 2 \\\\ 3 & 4 \\end{pmatrix}";
    expect(repairEnvironments(good)).toBe(good);
  });

  it("reads LaTeX's own conventions as the page's, each seen in a recorded run", () => {
    // Qwen3: \( ... \) delimiters, accents as \e, references into the book.
    expect(repairLatexText("Calcoliamo \\(\\cos\\left(\\frac{\\pi}{6}\\right)\\) e B \\e una base")).toBe(
      "Calcoliamo $\\cos\\left(\\frac{\\pi}{6}\\right)$ e B è una base",
    );
    expect(repairLatexText("per la Proposizione \\ref{prop 81} (Limitazioni del rango).")).toBe(
      "per la Proposizione (Limitazioni del rango).",
    );
    // The book's editor macro, copied from the retrieved text, and a model's own \im.
    expect(repairLatexText("$\\func{Im}f$ e $\\im f$")).toBe("$\\operatorname{Im}f$ e $\\operatorname{Im} f$");
  });

  it("puts LaTeX written without delimiters into the formula around it", () => {
    const parts = segments("Calcoliamo il polinomio caratteristico: det(A - \\lambda I) = (1-\\lambda) \\cdot (2-\\lambda).");
    const math = parts.filter((s) => s.math);
    expect(math).toHaveLength(1);
    expect(math[0].math && math[0].tex).toContain("\\lambda");
    for (const s of math) expect(() => katex.renderToString(s.math ? s.tex : "", { throwOnError: true })).not.toThrow();
    expect(parts.filter((s) => !s.math).map((s) => s.text).join("")).not.toContain("\\");
  });

  it("closes environments ended by a slash, a dash or a \\right", () => {
    expect(repairEnvironments("A = \\begin{bmatrix} 1 & 0 \\ 0 & 1 /end{bmatrix}")).toBe("A = \\begin{bmatrix} 1 & 0 \\\\ 0 & 1 \\end{bmatrix}");
    expect(repairEnvironments("A = \\begin{pmatrix} 1 & 0 \\\\ 0 & 1 \\\\-end{pmatrix}")).toBe("A = \\begin{pmatrix} 1 & 0 \\\\ 0 & 1 \\end{pmatrix}");
    expect(repairEnvironments("A = \\begin{pmatrix} 1 & 2 \\ 3 & 4 \\right).")).toBe("A = \\begin{pmatrix} 1 & 2 \\\\ 3 & 4 \\end{pmatrix}.");
  });

  it("reads two letters against an operator as a product, never a short word", () => {
    // Llama 3.3 70B: "x + y - kz = 0".
    expect(segments("Le equazioni sono: x + y - kz = 0 e x - ky + z = 0.").filter((s) => s.math).map((s) => s.text)).toEqual([
      "x + y - kz = 0",
      "x - ky + z = 0",
    ]);
    expect(segments("vale 3 \u2265 0 per tutti i reali").filter((s) => s.math).map((s) => s.text)).not.toContain("per");
  });

  it("keeps a set written with \\{ \\} as one formula", () => {
    const math = segments(repairLatexText("Sia B = \\{(1,1,0), (0,1,1), (0,1,0)\\}. Verifichiamo")).filter((s) => s.math);
    expect(math.map((s) => s.text)).toEqual(["B = \\{(1,1,0), (0,1,1), (0,1,0)\\}"]);
  });

  it("closes a matrix whose \\end lost its backslash to a line break", () => {
    // Llama 3.3 70B: "...1 & -k & 1 \" + line break + "end{pmatrix}".
    const step = "La matrice A è: \x08egin{pmatrix} 1 & 1 & -k \\ 1 & -1 & 1 \\ 1 & -k & 1 \\\nend{pmatrix}";
    const fixed = repairEnvironments(repairEscapes(step));
    expect(fixed).toContain("\\begin{pmatrix} 1 & 1 & -k \\\\ 1 & -1 & 1 \\\\ 1 & -k & 1 \\end{pmatrix}");
  });

  it("writes a double prime as one", () => {
    const tex = segments("Quindi x'' = x' + 1").find((s) => s.math);
    expect(tex?.math && (() => katex.renderToString(tex.tex, { throwOnError: true }))).not.toThrow();
  });

  it("does not make a formula of a hanging relation or a plain sentence", () => {
    expect(formulas(STEPS[4])).not.toContain("= 1");
    expect(formulas("La matrice A ha rango 2, quindi i vettori sono dipendenti.")).toEqual([]);
    expect(formulas("una matrice 3x3")).toEqual([]);
  });
});
