/**
 * Help that comes from the course book and never from a model: the results the
 * book's own solution cites, stated as the book states them, and the book's
 * worked solution. Nothing here can be a hallucination: it is in the book or absent.
 */
import { BookOpenCheck, ChevronDown, ScrollText } from "lucide-react";
import { useState, type ReactNode } from "react";
import type { ExerciseDetail, Hint } from "../api";
import { useI18n } from "../i18n";
import { MathText } from "./MathText";

export function Reveal({ icon, title, children, testId }: { icon: ReactNode; title: string; children: ReactNode; testId?: string }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  return (
    <div data-testid={testId} className="rounded-xl border border-line bg-surface">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left text-sm font-medium"
      >
        <span className="inline-flex items-center gap-2">
          {icon}
          {title}
        </span>
        <span className="inline-flex items-center gap-1 text-xs text-accent">
          {open ? t.hide : t.show}
          <ChevronDown size={14} className={`transition ${open ? "rotate-180" : ""}`} aria-hidden />
        </span>
      </button>
      {open && <div className="border-t border-line px-4 py-4 text-sm">{children}</div>}
    </div>
  );
}

function Statement({ hint, book }: { hint: Hint; book: string }) {
  const { t } = useI18n();
  const label = hint.environment ? (t.env[hint.environment] ?? hint.environment) : (t.kind[hint.kind] ?? hint.kind);
  return (
    <li data-testid="book-result" className="rounded-lg border border-line p-4">
      <p className="text-sm">
        <span className="eyebrow mr-2 text-accent">{label}</span>
        <span className="font-semibold">{hint.name}</span>
      </p>
      {hint.statement_md ? (
        <MathText md={hint.statement_md} className="mt-2 text-sm text-ink" />
      ) : (
        <p className="mt-2 text-xs text-muted">{t.noStatement}</p>
      )}
      {hint.chapter && (
        <p className="mt-2 font-mono text-[11px] text-faint">
          {book}, {t.chapter} «{hint.chapter}»
        </p>
      )}
    </li>
  );
}

export function BookHelp({ exercise, book }: { exercise: ExerciseDetail | null; book: string }) {
  const { t } = useI18n();
  return (
    <div className="grid gap-2">
      <Reveal testId="theorems" icon={<ScrollText size={15} className="text-accent" aria-hidden />} title={t.theoremsCited}>
        {exercise && exercise.hints.length > 0 ? (
          <>
            <p className="mb-3 text-xs text-muted">{t.theoremsCitedLead}</p>
            <ul className="space-y-2">
              {exercise.hints.map((h) => (
                <Statement key={h.id} hint={h} book={book} />
              ))}
            </ul>
          </>
        ) : (
          <p className="text-muted">{t.helpNoHints}</p>
        )}
      </Reveal>
      <Reveal icon={<BookOpenCheck size={15} className="text-accent" aria-hidden />} title={t.helpSolution}>
        {exercise?.solution_md ? <MathText md={exercise.solution_md} /> : <p className="text-muted">{t.helpNoSolution}</p>}
      </Reveal>
    </div>
  );
}
