/**
 * The two instruments, drawn in two visual languages so nobody reads them as
 * one scale.
 *
 * SymPy is a filled pill: a certification, with five states. ABSTAINED is
 * slate, neither green nor red, and names its reason; a step with no claim is a
 * dashed grey outline, because SymPy was never asked.
 *
 * The judge is an outlined chip with a scale icon: a judgement, three states.
 */
import { AlertTriangle, Check, CircleHelp, Minus, Scale, X } from "lucide-react";
import type { Outcome, Step } from "../api";
import { useI18n } from "../i18n";

const OUTCOME_STYLE: Record<Outcome, string> = {
  verified: "bg-verified-soft text-verified",
  refuted: "bg-refuted-soft text-refuted",
  abstained: "bg-abstained-soft text-abstained",
  error: "bg-error-soft text-error",
};

const OUTCOME_ICON: Record<Outcome, typeof Check> = {
  verified: Check,
  refuted: X,
  abstained: CircleHelp,
  error: AlertTriangle,
};

export function reasonsOf(step: Step): string[] {
  return [...new Set(step.claims.map((c) => c.abstention_reason).filter(Boolean))].sort();
}

export function CasPill({ outcome, reasons = [] }: { outcome: Outcome | null; reasons?: string[] }) {
  const { t } = useI18n();
  if (outcome === null) {
    return (
      <span
        data-testid="cas-pill"
        data-outcome="none"
        className="inline-flex items-center gap-1.5 rounded-full border border-dashed border-noclaim bg-noclaim-soft px-2.5 py-1 text-xs font-medium text-noclaim"
      >
        <Minus size={13} aria-hidden />
        {t.noClaim}
      </span>
    );
  }
  const Icon = OUTCOME_ICON[outcome];
  const why = outcome === "abstained" && reasons.length > 0 ? reasons.map((r) => t.abstention[r] ?? r).join(", ") : null;
  return (
    <span
      data-testid="cas-pill"
      data-outcome={outcome}
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold ${OUTCOME_STYLE[outcome]}`}
    >
      <Icon size={13} strokeWidth={2.5} aria-hidden />
      {t.outcome[outcome]}
      {why && <span className="font-normal opacity-80">· {why}</span>}
    </span>
  );
}

export function JudgeChip({ judged, sound }: { judged: boolean; sound: boolean | null }) {
  const { t } = useI18n();
  const [label, style] = !judged
    ? [t.judge.notAsked, "border-line text-faint border-dashed"]
    : sound === true
      ? [t.judge.sound, "border-verified/40 text-verified"]
      : sound === false
        ? [t.judge.unsound, "border-refuted/40 text-refuted"]
        : [t.judge.undecided, "border-abstained/40 text-abstained border-dashed"];
  return (
    <span
      data-testid="judge-chip"
      data-sound={!judged ? "not-asked" : String(sound)}
      className={`inline-flex items-center gap-1.5 rounded-md border bg-surface px-2 py-0.5 text-xs font-medium ${style}`}
    >
      <Scale size={13} aria-hidden />
      {label}
    </span>
  );
}

/**
 * How the steps split by outcome, drawn over ALL the steps: the grey share is
 * the steps SymPy never saw, so coverage is visible next to the verdicts. Counts,
 * not a score: the bar has no single number attached to it.
 */
export function CompositionBar({
  segments,
  total,
  label,
}: {
  segments: { key: string; count: number; className: string; title: string }[];
  total: number;
  label: string;
}) {
  return (
    <div role="img" aria-label={label} className="flex h-2 w-full overflow-hidden rounded-full bg-noclaim-soft">
      {segments
        .filter((s) => s.count > 0)
        .map((s) => (
          <div
            key={s.key}
            title={`${s.title}: ${s.count}/${total}`}
            className={s.className}
            style={{ width: `${(100 * s.count) / Math.max(total, 1)}%` }}
          />
        ))}
    </div>
  );
}

/** The five CAS states and the judge's three, each with what it means. */
export function ReadingLegend({ bare = false }: { bare?: boolean }) {
  const { t } = useI18n();
  const cas: (Outcome | null)[] = ["verified", "refuted", "abstained", "error", null];
  return (
    <section className={bare ? "" : "card p-5"}>
      {!bare && <h2 className="eyebrow mb-3">{t.legendTitle}</h2>}
      <p className="eyebrow mb-2 text-ink">{t.laneSympy}</p>
      <ul className="space-y-2.5">
        {cas.map((o) => (
          <li key={o ?? "none"} className="flex flex-col gap-1">
            <span>
              <CasPill outcome={o} />
            </span>
            <span className="text-xs leading-snug text-muted">{t.legendSympy[o ?? "none"]}</span>
          </li>
        ))}
      </ul>
      <p className="mt-3 text-xs leading-snug text-muted">{t.legendWorst}</p>
      <p className="eyebrow mb-2 mt-4 border-t border-line pt-4 text-ink">{t.laneJudge}</p>
      <div className="flex flex-wrap gap-1.5">
        <JudgeChip judged sound />
        <JudgeChip judged sound={false} />
        <JudgeChip judged sound={null} />
      </div>
      <p className="mt-2 text-xs leading-snug text-muted">{t.legendJudge}</p>
    </section>
  );
}
