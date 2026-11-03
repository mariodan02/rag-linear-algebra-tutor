/**
 * One step: its number in a neutral circle, the sentence, and two lanes.
 *
 * The circle is never coloured by a verdict. Colouring it would fold the two
 * readings into one mark, which is the single verdict this app exists to avoid.
 */
import { ChevronDown, EyeOff, Flag, Scale, XCircle } from "lucide-react";
import { useState } from "react";
import type { Claim, Step } from "../api";
import { useI18n } from "../i18n";
import { StepText } from "./MathText";
import { Rationale } from "./Rationale";
import { CasPill, JudgeChip, reasonsOf } from "./Verdicts";

/** The claim as the model emitted it, indented, with each list of plain values on one line: a matrix reads row by row. */
export function prettyClaim(expression: string): string {
  try {
    return JSON.stringify(JSON.parse(expression), null, 2).replace(
      /\[\s+([^[\]{}]*?)\s+\]/g,
      (_, body: string) => `[${body.split(/,\s*/).join(", ")}]`,
    );
  } catch {
    return expression;
  }
}

function ClaimRow({ claim }: { claim: Claim }) {
  const { t } = useI18n();
  return (
    <li className="rounded-lg border border-line bg-page/60 p-3">
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <CasPill outcome={claim.outcome} reasons={claim.abstention_reason ? [claim.abstention_reason] : []} />
        <span className="text-faint">{t.claimKind}</span>
        <code className="font-mono text-ink">{claim.kind}</code>
      </div>
      <pre className="mt-2 max-h-56 overflow-auto rounded-md bg-surface p-2 font-mono text-[11px] leading-snug text-muted">
        {prettyClaim(claim.expression)}
      </pre>
      {claim.detail &&
        (claim.detail_withheld_from_model ? (
          <div data-testid="withheld" className="mt-2 rounded-md border border-withheld/25 bg-withheld-soft p-2.5 text-xs">
            <p className="inline-flex items-center gap-1.5 font-semibold text-withheld">
              <EyeOff size={13} aria-hidden /> {t.withheld}
            </p>
            <p className="mt-1 font-mono text-ink">{claim.detail}</p>
            <p className="mt-1 text-muted">{t.withheldWhy}</p>
          </div>
        ) : (
          <p className="mt-2 text-xs text-muted">
            <span className="font-semibold text-ink">{t.claimDetail}: </span>
            <span className="font-mono">{claim.detail}</span>
          </p>
        ))}
    </li>
  );
}

/**
 * For the final step: the earlier steps SymPy refuted, numbered as the page
 * numbers them. A final answer with no claim of its own still rests on them, and
 * reading it without that would be reading a refuted derivation as a clean one.
 */
export function refutedBefore(steps: Step[], step: Step): number[] {
  if (!step.is_final) return [];
  return steps.filter((s) => s.step_index < step.step_index && s.outcome === "refuted").map((s) => s.step_index + 1);
}

/**
 * For the final step: the steps, itself included, the judge found unsound. A
 * judgement, not a certification (it errs both ways), so it is said beside
 * SymPy's warning and never folded into it.
 */
export function judgedUnsound(steps: Step[], step: Step): number[] {
  if (!step.is_final) return [];
  return steps.filter((s) => s.step_index <= step.step_index && s.judge_is_sound === false).map((s) => s.step_index + 1);
}

/** Whether either instrument flagged a solution: a step SymPy refuted, or one the judge found unsound. */
export function flagged(steps: Step[]): boolean {
  return steps.some((s) => s.outcome === "refuted" || s.judge_is_sound === false);
}

export function StepCard({ step, refuted = [], unsound = [] }: { step: Step; refuted?: number[]; unsound?: number[] }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const hasDetail = step.claims.length > 0 || step.judge_rationale !== "";
  return (
    <li data-testid="step" className="relative flex gap-4 px-4 py-5 sm:px-6">
      <span
        className="grid h-8 w-8 shrink-0 place-items-center rounded-full border border-accent-line bg-accent-soft text-sm font-semibold text-accent tabular-nums"
        aria-label={`${step.step_index + 1}`}
      >
        {step.step_index + 1}
      </span>
      <div className="min-w-0 flex-1">
        {step.is_final ? (
          // The answer, set apart: the accent's soft tint behind body text, which
          // both themes hold at reading contrast (ink on a pale tint, light ink on a dark one).
          <div data-testid="final-answer" className="rounded-xl border border-accent-line bg-accent-soft px-4 py-3">
            <p className="eyebrow mb-1.5 inline-flex items-center gap-1 text-accent">
              <Flag size={11} aria-hidden /> {t.finalStep}
            </p>
            <div className="text-[15px] font-medium text-ink">
              <StepText text={step.statement} />
            </div>
            {refuted.length > 0 && (
              <p data-testid="final-rests-on-refuted" className="mt-2 flex items-start gap-1.5 border-t border-accent-line pt-2 text-sm font-medium text-refuted">
                <XCircle size={15} className="mt-0.5 shrink-0" aria-hidden />
                {t.finalRestsOnRefuted(refuted)}
              </p>
            )}
            {unsound.length > 0 && (
              <p
                data-testid="final-judged-unsound"
                className={`flex items-start gap-1.5 text-sm font-medium text-refuted ${refuted.length > 0 ? "mt-1" : "mt-2 border-t border-accent-line pt-2"}`}
              >
                <Scale size={15} className="mt-0.5 shrink-0" aria-hidden />
                {t.finalJudgedUnsound(unsound)}
              </p>
            )}
          </div>
        ) : (
          <div className="text-[15px] text-ink">
            <StepText text={step.statement} />
          </div>
        )}
        <div className="mt-3 grid gap-2 sm:grid-cols-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="eyebrow w-16 shrink-0">{t.laneSympy}</span>
            <CasPill outcome={step.outcome} reasons={reasonsOf(step)} />
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="eyebrow w-16 shrink-0 sm:w-auto">{t.laneJudge}</span>
            <JudgeChip judged={step.judged} sound={step.judge_is_sound} />
          </div>
        </div>
        {step.measured_after && <p className="mt-2 text-xs text-muted">{t.measuredAfter}</p>}
        {hasDetail && (
          <button
            type="button"
            onClick={() => setOpen(!open)}
            aria-expanded={open}
            className="mt-3 inline-flex items-center gap-1 text-xs font-medium text-accent hover:underline"
          >
            <ChevronDown size={14} className={`transition ${open ? "rotate-180" : ""}`} aria-hidden />
            {open ? t.hide : t.show}:{" "}
            {[step.claims.length > 0 ? t.claims(step.claims.length) : null, step.judge_rationale ? t.judgeRationale.toLowerCase() : null]
              .filter(Boolean)
              .join(" · ")}
          </button>
        )}
        {open && (
          <div className="mt-3 space-y-3">
            {step.outcome === null && <p className="text-xs text-muted">{t.noClaimLong}</p>}
            {step.claims.length > 0 && (
              <ul className="space-y-2">
                {step.claims.map((c) => (
                  <ClaimRow key={c.claim_id} claim={c} />
                ))}
              </ul>
            )}
            {step.judge_rationale && (
              <Rationale text={step.judge_rationale} className="rounded-lg border border-line p-3 text-xs" />
            )}
          </div>
        )}
      </div>
    </li>
  );
}
