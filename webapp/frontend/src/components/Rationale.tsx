/**
 * The judge's rationale, as the run recorded it: in English, in the judge's
 * own words, never translated or summarised. When the judge abstained the
 * recorded text is the parser's reason ("judge abstained: ..."), which says
 * nothing to a reader: a sentence says what happened, and the reason stays
 * one click away.
 */
import { useI18n } from "../i18n";

const ABSTAINED = "judge abstained: ";

export function Rationale({ text, className = "" }: { text: string; className?: string }) {
  const { t } = useI18n();
  if (text.startsWith(ABSTAINED)) {
    return (
      <div className={className}>
        <p className="leading-relaxed text-muted">{t.judgeAbstained}</p>
        <details className="mt-1 text-faint">
          <summary className="cursor-pointer select-none hover:text-accent">{t.technicalDetail}</summary>
          <p className="mt-1 font-mono">{text.slice(ABSTAINED.length)}</p>
        </details>
      </div>
    );
  }
  return (
    <div className={className}>
      <p className="eyebrow mb-1">{t.judgeOwnWords}</p>
      <p className="leading-relaxed text-muted" lang="en">
        {text}
      </p>
    </div>
  );
}
