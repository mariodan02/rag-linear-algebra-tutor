/**
 * How the loop got to its answer: every attempt, why the next one ran, what
 * the model searched and what it was told. Shared by the solver (folded, under
 * "how it got there") and the Runs tab (open).
 */
import { BookOpen, FileSearch, MessageSquareText, RotateCcw } from "lucide-react";
import { useState, type ReactNode } from "react";
import type { Attempt, Excerpt } from "../api";
import { useI18n } from "../i18n";
import { Reveal } from "./BookHelp";
import { MathText } from "./MathText";

export function AttemptTabs({ attempts, index, onIndex }: { attempts: Attempt[]; index: number; onIndex: (i: number) => void }) {
  const { t } = useI18n();
  if (attempts.length < 2) {
    // A loop records why it stopped; a fixed pipeline has nothing to record.
    return <p className="text-sm text-muted">{attempts[0]?.stop_reason ? t.singleLoopPass : t.singlePass}</p>;
  }
  return (
    <div role="tablist" aria-label={t.trajectory} className="flex flex-wrap items-center gap-2">
      {attempts.map((a, i) => (
        <button
          key={a.index}
          role="tab"
          type="button"
          aria-selected={i === index}
          onClick={() => onIndex(i)}
          className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-sm font-medium transition ${
            i === index ? "border-accent bg-accent text-page" : "border-line bg-surface text-muted hover:border-accent-line hover:text-ink"
          }`}
        >
          {a.rewritten_from !== null && <RotateCcw size={13} aria-hidden />}
          {t.attempt(i + 1)}
          {a.returned && <span className={i === index ? "text-page/80" : "text-faint"}>· {t.returned}</span>}
        </button>
      ))}
    </div>
  );
}

/** The notes the loop sent, verbatim, folded: they are often one sentence per step. */
function Notes({ notes }: { notes: string[] }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  return (
    <div className="mt-2">
      <button type="button" onClick={() => setOpen(!open)} aria-expanded={open} className="text-xs font-medium text-accent hover:underline">
        {open ? t.hide : t.show}: {t.notes(notes.length)}
      </button>
      {open &&
        notes.map((n, i) => (
          <p key={i} className="mt-2 whitespace-pre-wrap rounded-md bg-page p-2 font-mono text-[11px] leading-snug text-ink">
            {n}
          </p>
        ))}
    </div>
  );
}

/** The passages the search retrieved, as the book states them, with where they sit. */
function Excerpts({ excerpts }: { excerpts: Excerpt[] }) {
  const { t } = useI18n();
  return (
    <Reveal testId="excerpts" icon={<BookOpen size={15} className="text-accent" aria-hidden />} title={t.retrievedFromBook(excerpts.length)}>
      <p className="mb-3 text-xs text-muted">{t.retrievedFromBookLead}</p>
      <ol className="space-y-2">
        {excerpts.map((e) => (
          <li key={e.chunk_id} data-testid="excerpt" className="rounded-lg border border-line p-4">
            <MathText md={e.text_md} className="text-sm text-ink" quietErrors />
            <p className="mt-2 font-mono text-[11px] text-faint">
              {e.book}
              {e.heading && <>, «{e.heading.replaceAll(" --- ", " › ")}»</>}
            </p>
          </li>
        ))}
      </ol>
    </Reveal>
  );
}

export function AttemptMeta({ attempt }: { attempt: Attempt }) {
  const { t } = useI18n();
  const lines: ReactNode[] = [];
  if (attempt.rewritten_from !== null) lines.push(<li key="r">{t.rewrittenFrom(attempt.rewritten_from)}</li>);
  if (attempt.reformalised.length > 0) lines.push(<li key="f">{t.reformalised(attempt.reformalised)}</li>);
  if (attempt.stop_reason) lines.push(<li key="s">{t.stop[attempt.stop_reason] ?? attempt.stop_reason}</li>);
  const searched = attempt.queries.length > 0 || attempt.context_chunk_ids.length > 0;
  const told = attempt.notes.length > 0 || lines.length > 0;
  if (!searched && !told) return null;
  const excerpts = attempt.excerpts ?? [];
  return (
    <div className="grid gap-3">
      <div className="grid items-start gap-3 sm:grid-cols-2">
        {searched && (
          <div className="rounded-xl border border-line bg-surface p-4 text-sm">
            <p className="eyebrow mb-2 inline-flex items-center gap-1.5">
              <FileSearch size={12} aria-hidden /> {t.searched}
            </p>
            <ul className="space-y-1">
              {attempt.queries.map((q, i) => (
                <li key={i} className="font-mono text-xs text-ink">
                  “{q}”
                </li>
              ))}
            </ul>
            <p className="mt-2 text-xs text-muted">{t.excerpts(attempt.context_chunk_ids.length)}</p>
          </div>
        )}
        {told && (
          <div className="rounded-xl border border-line bg-surface p-4 text-sm">
            <p className="eyebrow mb-2 inline-flex items-center gap-1.5">
              <MessageSquareText size={12} aria-hidden /> {t.toldModel}
            </p>
            <ul className="space-y-1 text-xs text-muted">{lines}</ul>
            {attempt.notes.length > 0 && <Notes notes={attempt.notes} />}
          </div>
        )}
      </div>
      {excerpts.length > 0 && <Excerpts excerpts={excerpts} />}
    </div>
  );
}
