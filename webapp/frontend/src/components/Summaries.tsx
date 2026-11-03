/**
 * One panel per instrument, side by side, and never a third panel that joins
 * them. Every figure has its denominator in the same sentence.
 */
import { Scale, Sigma } from "lucide-react";
import type { JudgeSummary, SympySummary } from "../api";
import { useI18n } from "../i18n";
import { Rationale } from "./Rationale";
import { CasPill, CompositionBar } from "./Verdicts";

function Legend({ items }: { items: { dot: string; label: string; count: number }[] }) {
  return (
    <ul className="mt-3 flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-muted">
      {items.map((i) => (
        <li key={i.label} className="inline-flex items-center gap-1.5">
          <span className={`h-2 w-2 rounded-full ${i.dot}`} aria-hidden />
          <span className="tabular-nums font-semibold text-ink">{i.count}</span> {i.label}
        </li>
      ))}
    </ul>
  );
}

export function SympyPanel({ s }: { s: SympySummary }) {
  const { t } = useI18n();
  const by = s.steps_by_outcome;
  const none = s.n_steps - s.steps_with_claims;
  return (
    <section data-testid="sympy-panel" className="card p-5">
      <header className="flex items-center gap-2">
        <span className="grid h-7 w-7 place-items-center rounded-lg bg-ink text-page">
          <Sigma size={15} aria-hidden />
        </span>
        <h3 className="eyebrow">{t.sympyTitle}</h3>
      </header>
      <p className="mt-3 text-sm leading-relaxed">
        {s.steps_with_claims === 0 ? t.sympyNone(s.n_steps) : t.sympyLine(s.steps_with_claims, s.steps_decided, s.n_steps)}
      </p>
      <div className="mt-4">
        <CompositionBar
          total={s.n_steps}
          label={t.compositionLegend}
          segments={[
            { key: "v", count: by.verified, className: "bg-verified", title: t.outcome.verified },
            { key: "r", count: by.refuted, className: "bg-refuted", title: t.outcome.refuted },
            { key: "a", count: by.abstained, className: "bg-abstained/60", title: t.outcome.abstained },
            { key: "e", count: by.error, className: "bg-error", title: t.outcome.error },
          ]}
        />
        <Legend
          items={[
            { dot: "bg-verified", label: t.outcome.verified, count: by.verified },
            { dot: "bg-refuted", label: t.outcome.refuted, count: by.refuted },
            { dot: "bg-abstained/60", label: t.outcome.abstained, count: by.abstained },
            { dot: "bg-error", label: t.outcome.error, count: by.error },
            { dot: "bg-noclaim/40", label: t.noClaim, count: none },
          ]}
        />
      </div>
      <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-line pt-3 text-xs text-muted">
        <span>{t.governs}:</span>
        <CasPill outcome={s.derivation} />
      </div>
    </section>
  );
}

export function JudgePanel({ j }: { j: JudgeSummary }) {
  const { t } = useI18n();
  return (
    <section data-testid="judge-panel" className="card p-5">
      <header className="flex items-center gap-2">
        <span className="grid h-7 w-7 place-items-center rounded-lg border border-line bg-surface text-ink">
          <Scale size={15} aria-hidden />
        </span>
        <h3 className="eyebrow">{t.judgeTitle}</h3>
      </header>
      {!j.judged ? (
        <p className="mt-3 text-sm text-muted">{t.judgeNotAsked}</p>
      ) : (
        <>
          <p className="mt-3 text-sm leading-relaxed">
            {t.judgeLine(j.overall_is_sound)} {t.judgeCounts(j.sound, j.unsound, j.undecided, j.n_steps)}
          </p>
          <div className="mt-4">
            <CompositionBar
              total={j.n_steps}
              label={t.compositionLegend}
              segments={[
                { key: "s", count: j.sound, className: "bg-verified/45", title: t.judge.sound },
                { key: "u", count: j.unsound, className: "bg-refuted/45", title: t.judge.unsound },
                { key: "n", count: j.undecided, className: "bg-abstained/30", title: t.judge.undecided },
              ]}
            />
          </div>
          {j.rationale && <Rationale text={j.rationale} className="mt-4 border-t border-line pt-3 text-xs" />}
        </>
      )}
    </section>
  );
}
