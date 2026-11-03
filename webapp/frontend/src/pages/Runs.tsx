/**
 * The recorded runs, opened: for whoever ran the experiments, to see a run's
 * items as the loop left them. Every run names its commit and whether it may be
 * reported. The student-facing page is the solver; this one is the workbench.
 */
import { useEffect, useState } from "react";
import { api, type ExerciseDetail, type RunItem, type RunSummary } from "../api";
import { CommitBadge, ReportableBadge, StratumBadge, TopicBadge } from "../components/Badges";
import { BookHelp } from "../components/BookHelp";
import { Field, selectClass } from "../components/Form";
import { MathText } from "../components/MathText";
import { StepCard, judgedUnsound, refutedBefore } from "../components/StepCard";
import { JudgePanel, SympyPanel } from "../components/Summaries";
import { AttemptMeta, AttemptTabs } from "../components/Trajectory";
import { ReadingLegend } from "../components/Verdicts";
import { useI18n } from "../i18n";
import { modelName } from "../models";

export interface Selection {
  run?: string;
  item?: string;
}

function SourcePicker({
  runs,
  run,
  onRun,
  items,
  item,
  onItem,
  all,
  onAll,
}: {
  runs: RunSummary[];
  run: string;
  onRun: (key: string) => void;
  items: string[];
  item: string;
  onItem: (id: string) => void;
  all: boolean;
  onAll: (all: boolean) => void;
}) {
  const { t } = useI18n();
  return (
    <section className="card space-y-3 p-4">
    <div className="flex flex-col gap-3 sm:flex-row">
      <Field label={t.run}>
        <select aria-label={t.pickRun} className={selectClass} value={run} onChange={(e) => onRun(e.target.value)}>
          {runs.map((r) => (
            <option key={r.key} value={r.key}>
              {modelName(r.model)} · {r.experiment_id}
              {all ? ` · ${r.run_id}` : ""} {r.reportable ? "" : `(${t.notReportable.toLowerCase()})`}
            </option>
          ))}
        </select>
      </Field>
      <Field label={t.item}>
        <select aria-label={t.pickItem} className={selectClass} value={item} onChange={(e) => onItem(e.target.value)}>
          {items.map((id) => (
            <option key={id} value={id}>
              {id}
            </option>
          ))}
        </select>
      </Field>
    </div>
      <label className="inline-flex items-center gap-2 text-xs text-muted">
        <input type="checkbox" checked={all} onChange={(e) => onAll(e.target.checked)} className="accent-[var(--color-accent)]" />
        {t.showAllRuns}
      </label>
    </section>
  );
}

export function ExerciseCard({ id, topic, stratum, exercise }: { id: string; topic: string; stratum: string; exercise: ExerciseDetail | null }) {
  const { t } = useI18n();
  const known = ["fully_verifiable", "partially_verifiable", "not_verifiable"].includes(stratum);
  return (
    <article className="card p-6 sm:p-7">
      <div className="flex flex-wrap gap-2">
        {topic && <TopicBadge topic={topic} />}
        <StratumBadge stratum={known ? (stratum as ExerciseDetail["stratum"]) : null} />
      </div>
      <h1 className="mt-4 text-xl font-semibold tracking-tight">
        {t.exercise} <span className="font-mono text-base font-medium text-muted">{id}</span>
      </h1>
      {exercise ? (
        <MathText md={exercise.statement_md} className="mt-3 text-[15px] text-ink" />
      ) : (
        <p className="mt-3 text-sm text-muted">{t.exerciseMissing}</p>
      )}
    </article>
  );
}

export function RunCard({ run }: { run: RunSummary }) {
  const { t } = useI18n();
  return (
    <section className="card p-5">
      <h2 className="eyebrow mb-3">{t.runCard}</h2>
      <dl className="space-y-2 text-sm">
        <div>
          <dt className="text-xs text-faint">{t.model}</dt>
          <dd className="text-[13px] font-medium">{modelName(run.model)}</dd>
        </div>
        <div>
          <dt className="text-xs text-faint">{t.experiment}</dt>
          <dd className="font-mono text-[13px]">{run.experiment_id}</dd>
        </div>
        <div>
          <dt className="text-xs text-faint">{t.run}</dt>
          <dd className="font-mono text-[13px]">
            {run.run_id} · {t.itemsCount(run.items)}
          </dd>
        </div>
        {run.cell && (
          <div>
            <dt className="text-xs text-faint">{t.cell}</dt>
            <dd className="font-mono text-[13px]">{run.cell}</dd>
            {run.rejudged && <dd className="text-xs text-muted">{t.rejudgedNote}</dd>}
          </div>
        )}
        <div>
          <dt className="text-xs text-faint">{t.commit}</dt>
          <dd>
            <CommitBadge run={run} />
          </dd>
        </div>
      </dl>
      <div className="mt-3">
        <ReportableBadge run={run} />
      </div>
    </section>
  );
}

export function Runs({ initial, book }: { initial?: Selection; book: string }) {
  const { t } = useI18n();
  const [runs, setRuns] = useState<RunSummary[] | null>(null);
  const [runKey, setRunKey] = useState(initial?.run ?? "");
  const [items, setItems] = useState<string[]>([]);
  const [itemId, setItemId] = useState(initial?.item ?? "");
  const [data, setData] = useState<RunItem | null>(null);
  const [attemptIndex, setAttemptIndex] = useState(0);
  const [failed, setFailed] = useState(false);
  const [all, setAll] = useState(false);

  useEffect(() => {
    api
      .runs(all)
      .then((listed) => {
        setRuns(listed);
        setRunKey((current) =>
          listed.some((r) => r.key === current) ? current : ((listed.find((r) => r.shape === "rq2") ?? listed[0])?.key ?? ""),
        );
      })
      .catch(() => setFailed(true));
  }, [all]);

  // Each request answers for the selection that made it: a reply that arrives
  // after the selection moved on is dropped, or it would put back an item, or
  // reset the attempt the reader had just chosen.
  useEffect(() => {
    if (!runKey) return;
    let stale = false;
    api
      .runItems(runKey)
      .then((listed) => !stale && setItems(listed))
      .catch(() => !stale && setFailed(true));
    return () => {
      stale = true;
    };
  }, [runKey]);

  useEffect(() => {
    if (items.length > 0 && !items.includes(itemId)) setItemId(items[0]);
  }, [items, itemId]);

  useEffect(() => {
    if (!runKey || !itemId) return;
    let stale = false;
    setData(null);
    api
      .runItem(runKey, itemId)
      .then((d) => {
        if (stale) return;
        setData(d);
        setAttemptIndex(d.record.attempts.length - 1);
      })
      .catch(() => !stale && setFailed(true));
    return () => {
      stale = true;
    };
  }, [runKey, itemId]);

  if (failed) return <p className="card p-6 text-sm text-refuted">{t.loadError}</p>;
  if (runs === null) return <p className="text-sm text-muted">{t.loading}</p>;
  if (runs.length === 0) return <p className="card p-6 text-sm text-muted">{t.noRuns}</p>;

  const attempt = data?.record.attempts[attemptIndex];
  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
      <div className="min-w-0 space-y-6">
        <SourcePicker runs={runs} run={runKey} onRun={setRunKey} items={items} item={itemId} onItem={setItemId} all={all} onAll={setAll} />
        {!data || !attempt ? (
          <p className="text-sm text-muted">{t.loading}</p>
        ) : (
          <>
            <ExerciseCard id={data.record.item_id} topic={data.record.topic} stratum={data.record.stratum} exercise={data.exercise} />
            <section className="space-y-4">
              <h2 className="eyebrow">{t.trajectory}</h2>
              <AttemptTabs attempts={data.record.attempts} index={attemptIndex} onIndex={setAttemptIndex} />
              <AttemptMeta attempt={attempt} />
            </section>
            {attempt.steps.length === 0 ? (
              <div data-testid="no-solution" className="card space-y-2 p-6 text-sm">
                <p className="leading-relaxed">{t.noSolution(modelName(data.run.model))}</p>
                <p className="font-mono text-xs text-muted">{attempt.error ?? "—"}</p>
              </div>
            ) : (
            <>
            <section className="space-y-3">
              <p className="text-sm text-muted">{t.twoReadings}</p>
              <div className="grid gap-4 md:grid-cols-2">
                <SympyPanel s={attempt.sympy} />
                <JudgePanel j={attempt.judge} />
              </div>
            </section>
            <ol className="card divide-y divide-line overflow-hidden" aria-label={t.stepsOf(attempt.steps.length)}>
              {attempt.steps.map((s) => (
                <StepCard key={s.step_index} step={s} refuted={refutedBefore(attempt.steps, s)} unsound={judgedUnsound(attempt.steps, s)} />
              ))}
            </ol>
            </>
            )}
            <BookHelp exercise={data.exercise} book={book} />
          </>
        )}
      </div>
      <aside className="space-y-6">
        {data && <RunCard run={data.run} />}
        <ReadingLegend />
      </aside>
    </div>
  );
}
