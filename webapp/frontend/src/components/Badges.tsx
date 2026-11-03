import { BookOpen, GitCommitHorizontal, Layers, ShieldAlert, ShieldCheck } from "lucide-react";
import type { RunSummary, Stratum } from "../api";
import { useI18n } from "../i18n";

export function TopicBadge({ topic }: { topic: string }) {
  const { t } = useI18n();
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-accent-soft px-2.5 py-1 text-xs font-medium text-accent">
      <BookOpen size={12} aria-hidden />
      {t.topics[topic] ?? topic}
    </span>
  );
}

/**
 * The curated stratum, or the plain statement that there is none. A problem a
 * student writes or a model generates was curated by nobody, and saying so is
 * the rule (Chapter 2, §2.7.3).
 */
export function StratumBadge({ stratum }: { stratum: Stratum | null }) {
  const { t } = useI18n();
  return (
    <span
      data-testid="stratum-badge"
      title={t.stratumTitle}
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${
        stratum ? "border-line bg-surface text-ink" : "border-dashed border-noclaim text-noclaim"
      }`}
    >
      <Layers size={12} aria-hidden />
      {stratum ? t.stratum[stratum] : t.noStratum}
    </span>
  );
}

export function ReportableBadge({ run }: { run: RunSummary }) {
  const { t } = useI18n();
  if (run.reportable) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-verified-soft px-2 py-0.5 text-[11px] font-semibold text-verified">
        <ShieldCheck size={12} aria-hidden /> {t.reportable}
      </span>
    );
  }
  const why = [run.probe ? t.probe : null, run.item_limit !== null ? t.limited(run.item_limit) : null].filter(Boolean);
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-error-soft px-2 py-0.5 text-[11px] font-semibold text-error">
      <ShieldAlert size={12} aria-hidden /> {t.notReportable}
      {why.length > 0 && <span className="font-normal">· {why.join(", ")}</span>}
    </span>
  );
}

export function CommitBadge({ run }: { run: RunSummary }) {
  const { t } = useI18n();
  return (
    <span className="inline-flex items-center gap-1 font-mono text-[11px] text-muted">
      <GitCommitHorizontal size={12} aria-hidden />
      {run.commit}
      {run.dirty && <span className="text-error">· {t.dirty}</span>}
    </span>
  );
}
