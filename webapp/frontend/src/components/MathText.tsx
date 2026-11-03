import katex from "katex";
import { useMemo } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";
import { repairEnvironments, repairEscapes, repairLatexText, segments } from "../asciiMath";

/**
 * The book's text, which `latex_display.to_markdown` has already turned into
 * Markdown with `$...$` and `$$...$$`. A formula KaTeX cannot read is shown in
 * red by KaTeX itself, not dropped: a wrong screen should look wrong.
 */
export function MathText({ md, className = "", quietErrors = false }: { md: string; className?: string; quietErrors?: boolean }) {
  // The book's text is ours to convert, so a formula we could not convert shows red.
  // A model's broken LaTeX is the model's: it stays as text, in the muted colour.
  const options = quietErrors ? { throwOnError: false, errorColor: "var(--color-muted)" } : { throwOnError: false };
  return (
    <div className={`prose-math ${className}`}>
      <ReactMarkdown remarkPlugins={[remarkMath]} rehypePlugins={[[rehypeKatex, options]]}>
        {md}
      </ReactMarkdown>
    </div>
  );
}

/**
 * A step as the model wrote it. With `$` maths it is Markdown; otherwise the
 * model wrote its formulas in ASCII (`3*k+1`, `k^2`, `[[1,2],[3,4]]`), and
 * `asciiMath` finds them in the sentence for KaTeX. Not Markdown there: it
 * would turn `*` into emphasis. A formula KaTeX refuses stays as written.
 * A step that lists many formulas gets one a line, as one would write it.
 */
export function StepText({ text: recorded }: { text: string }) {
  const text = repairEnvironments(repairLatexText(repairEscapes(recorded)));
  const html = useMemo(() => {
    if (text.includes("$")) return null;
    const parts = segments(text);
    // A step that lists many formulas reads as a list: one formula a line.
    const listed = parts.filter((s) => s.math).length >= 3 && text.length > 160;
    return parts.map((s, i) => {
      const between = i > 0 && i < parts.length - 1 && parts[i - 1].math && parts[i + 1].math;
      const breakAfter =
        listed && !s.math && ((between && /^\s*[,;]\s*$/.test(s.text)) || (parts[i + 1]?.math && /:\s*$/.test(s.text)));
      if (!s.math) return { text: s.text, breakAfter };
      try {
        return { text: s.text, html: katex.renderToString(s.tex, { throwOnError: true }), breakAfter: false };
      } catch {
        return { text: s.text, breakAfter: false };
      }
    });
  }, [text]);
  if (html === null) {
    return <MathText md={text} quietErrors />;
  }
  return (
    <p className="prose-math whitespace-pre-wrap leading-relaxed">
      {html.map((s, i) =>
        s.html ? (
          <span key={i} title={s.text} dangerouslySetInnerHTML={{ __html: s.html }} />
        ) : (
          <span key={i}>
            {s.breakAfter ? s.text.trimEnd() : s.text}
            {s.breakAfter && <br />}
          </span>
        ),
      )}
    </p>
  );
}
