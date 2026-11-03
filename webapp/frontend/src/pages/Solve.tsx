/**
 * The solver: one page, one action, as the earlier theses' tools are --- pick a
 * mode, give an exercise, run --- and one difference, which is the point of
 * this thesis: the validation is not one verdict. Every step of the solution
 * carries SymPy's outcome and the judge's reading side by side, and the
 * summary is two lines, one per instrument, each with its denominator.
 *
 * In replay (no model connected) "solve" on a course exercise shows what the
 * arm the app runs recorded for it, and says so; writing your own exercise or
 * checking your own solution needs the model, and the page says that too.
 *
 * Live, the page builds the solver once, then streams every call to the model
 * while a job runs: phase and seconds, as `progress.py` reports them, and never
 * an estimated bar --- how many passes the loop makes is what it decides.
 */
import { ArrowRight, BookOpen, Check, Info, LoaderCircle, Play, Radio, Route, Shuffle, Square, X } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  AccessRefused,
  MAX_PROBLEM,
  MAX_PRACTICE_STEPS,
  MAX_SOLUTION,
  MAX_STEP,
  Stopped,
  stopLive,
  accessKey,
  api,
  modelChoice,
  providerKey,
  streamLive,
  type ExerciseDetail,
  type ExerciseSummary,
  type LiveStatus,
  type ModelCall,
  type ProviderModel,
  type Shown,
  type SolutionSource,
  type Status,
  type Topic,
  type Writer,
} from "../api";
import { StratumBadge, TopicBadge } from "../components/Badges";
import { BookHelp, Reveal } from "../components/BookHelp";
import { Field, Segmented, selectClass, textareaClass } from "../components/Form";
import { MathText } from "../components/MathText";
import { StepCard, flagged, judgedUnsound, refutedBefore } from "../components/StepCard";
import { JudgePanel, SympyPanel } from "../components/Summaries";
import { refreshCredit, remaining, usd, useCredit } from "../credit";
import { AttemptMeta, AttemptTabs } from "../components/Trajectory";
import { ReadingLegend } from "../components/Verdicts";
import { CHECK_EXAMPLES, EXAMPLES, nextCheckExample, nextExample } from "../examples";
import { exerciseName } from "../exerciseName";
import { useI18n } from "../i18n";
import { CLUSTER_NAMES, modelName } from "../models";

type Mode = "solve" | "check" | "practice";
type Source = "book" | "own";

function Section({ title, children, aside }: { title: string; children: ReactNode; aside?: ReactNode }) {
  return (
    <section className="space-y-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-lg font-semibold tracking-tight">{title}</h3>
        {aside}
      </div>
      {children}
    </section>
  );
}

function HowItGotThere({ result }: { result: Shown }) {
  const { t } = useI18n();
  const attempts = result.record.attempts;
  const [index, setIndex] = useState(attempts.length - 1);
  const attempt = attempts[index];
  return (
    <div className="space-y-4">
      <p className="text-xs text-muted">{t.howItGotThereLead}</p>
      <AttemptTabs attempts={attempts} index={index} onIndex={setIndex} />
      <AttemptMeta attempt={attempt} />
      {attempts.length > 1 && (
        <>
          <div className="grid gap-3 md:grid-cols-2">
            <SympyPanel s={attempt.sympy} />
            <JudgePanel j={attempt.judge} />
          </div>
          <ol className="card divide-y divide-line overflow-hidden">
            {attempt.steps.map((s) => (
              <StepCard key={s.step_index} step={s} refuted={refutedBefore(attempt.steps, s)} unsound={judgedUnsound(attempt.steps, s)} />
            ))}
          </ol>
        </>
      )}
    </div>
  );
}

/**
 * Whose solution to show, one card per model: the app's own arm first, then
 * each model with the configurations its runs recorded, named in words.
 */
function SourcePills({ sources, current, onPick }: { sources: SolutionSource[]; current: string; onPick: (key: string) => void }) {
  const { t } = useI18n();
  const config = (s: SolutionSource) => {
    const repeat = s.experiment_id.endsWith("_repeat");
    const id = repeat ? s.experiment_id.slice(0, -"_repeat".length) : s.experiment_id;
    const name = s.app
      ? t.config.app
      : /^rq2_open_.*_loop$/.test(id)
        ? t.config.rq2OpenLoop
        : /^rq2_open_.*_control$/.test(id)
          ? t.config.rq2OpenControl
          : id === "rq2_fixed_pipeline_control"
            ? t.config.rq2Control
            : id.endsWith("_no_retrieval")
              ? t.config.noRetrieval
              : id.endsWith("_retrieval")
                ? t.config.retrieval
                : s.experiment_id;
    return repeat ? `${name} · ${t.config.repeat}` : name;
  };
  const models: { model: string | null; runs: SolutionSource[] }[] = [];
  for (const s of [...sources].sort((a, b) => Number(b.app) - Number(a.app))) {
    const group = models.find((m) => m.model === s.model);
    if (group) group.runs.push(s);
    else models.push({ model: s.model, runs: [s] });
  }
  return (
    <div className="space-y-2">
      <p className="eyebrow">{t.solutionBy}</p>
      <div data-testid="sources" role="radiogroup" aria-label={t.solutionBy} className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
        {models.map(({ model, runs }) => (
          <div key={model ?? "?"} className={`rounded-xl border p-3 ${runs.some((r) => r.key === current) ? "border-accent-line bg-accent-soft/40" : "border-line bg-surface"}`}>
            <p className="text-sm font-semibold">{modelName(model)}</p>
            <div className="mt-2 flex flex-col gap-1">
              {runs.map((s) => (
                <button
                  key={s.key}
                  type="button"
                  role="radio"
                  aria-checked={s.key === current}
                  onClick={() => onPick(s.key)}
                  className={`flex items-start gap-2 rounded-lg px-2 py-1.5 text-left text-xs transition ${
                    s.key === current ? "bg-accent text-page" : "text-muted hover:bg-accent-soft hover:text-accent"
                  }`}
                >
                  <span
                    className={`mt-0.5 h-3 w-3 shrink-0 rounded-full border ${s.key === current ? "border-page bg-page/30" : "border-line"}`}
                    aria-hidden
                  />
                  <span>{config(s)}</span>
                </button>
              ))}
            </div>
          </div>
        ))}
      </div>
      {sources.length > 1 && <p className="text-xs leading-relaxed text-muted">{t.compareNote}</p>}
    </div>
  );
}

/** Live, more than one method: which one is on screen, and whether their answers coincide. */
/**
 * The methods in the order a student should read them: those neither instrument
 * flagged first, as the book shows first the method that works; the flagged ones
 * after, marked. Stable, so the plan's order holds within each group.
 */
function byReliability(methods: NonNullable<Shown["methods"]>) {
  const steps = (m: (typeof methods)[number]) => m.record.attempts[m.record.attempts.length - 1].steps;
  return [...methods].sort((a, b) => Number(flagged(steps(a))) - Number(flagged(steps(b))));
}

function MethodsBlock({
  result,
  methods,
  index,
  onIndex,
}: {
  result: Shown;
  methods: NonNullable<Shown["methods"]>;
  index: number;
  onIndex: (i: number) => void;
}) {
  const { t } = useI18n();
  const outcome = result.comparison?.outcome;
  const tone =
    outcome === "agree"
      ? "border-verified/40 bg-verified/10 text-verified"
      : outcome === "disagree"
        ? "border-refuted/40 bg-refuted/10 text-refuted"
        : "border-line bg-surface text-muted";
  return (
    <div data-testid="methods" className="space-y-3">
      <p className="eyebrow">{t.methodsHeading}</p>
      <p className="text-xs leading-relaxed text-muted">{t.methodsLead}</p>
      {methods.length > 1 && (
        <div role="tablist" aria-label={t.methodsHeading} className="grid gap-2 sm:grid-cols-2">
          {methods.map((m, i) => {
            const bad = flagged(m.record.attempts[m.record.attempts.length - 1].steps);
            return (
              <button
                key={i}
                type="button"
                role="tab"
                aria-selected={i === index}
                title={bad ? t.methodFlagged : t.methodClean}
                onClick={() => onIndex(i)}
                className={`rounded-xl border px-3 py-2 text-left transition ${
                  i === index ? "border-accent bg-accent-soft text-accent" : "border-line bg-surface text-ink hover:border-accent-line"
                }`}
              >
                <span className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide">
                  <span data-testid="method-dot" data-flagged={bad} className={`h-2.5 w-2.5 rounded-full ${bad ? "bg-refuted" : "bg-verified"}`} aria-hidden />
                  {t.methodLabel(i + 1)}
                </span>
                {m.title && <span className="block text-sm">{m.title}</span>}
                {bad && <span className="mt-0.5 block text-[11px] text-refuted">{t.methodFlagged}</span>}
              </button>
            );
          })}
        </div>
      )}
      {outcome && (
        <p data-testid="agreement" className={`rounded-lg border px-3 py-2.5 text-sm font-medium ${tone}`}>
          {t.agreement[outcome]}
        </p>
      )}
      {result.method_failure && <p className="text-xs text-muted">{t.methodsFailed(result.method_failure)}</p>}
    </div>
  );
}

/** The calls to the model so far, as they start and end: nothing estimated. */
/** The methods the model planned, and where each one is: the reason a student waits longer. */
export interface Plan {
  methods: string[];
  states: Record<number, "running" | "done" | "failed">;
}

function PlanList({ plan }: { plan: Plan }) {
  const { t } = useI18n();
  if (plan.methods.length === 0) return null;
  return (
    <div data-testid="plan" className="mt-4 rounded-lg border border-accent-line bg-accent-soft px-4 py-3">
      <p className="text-sm font-medium text-ink">{plan.methods.length > 1 ? t.planMany(plan.methods.length) : t.planOne}</p>
      <ol className="mt-2 space-y-1.5">
        {plan.methods.map((name, i) => {
          const state = plan.states[i];
          return (
            <li key={i} className="flex items-center gap-2 text-sm text-ink">
              <span className="grid h-5 w-5 shrink-0 place-items-center" aria-hidden>
                {state === "done" ? (
                  <Check size={15} className="text-verified" />
                ) : state === "failed" ? (
                  <X size={15} className="text-refuted" />
                ) : state === "running" ? (
                  <LoaderCircle size={15} className="animate-spin text-accent" />
                ) : (
                  <span className="h-1.5 w-1.5 rounded-full bg-faint" />
                )}
              </span>
              {plan.methods.length > 1 && <span className="text-muted tabular-nums">{i + 1}.</span>}
              <span className={state === "running" ? "font-medium" : ""}>{name}</span>
            </li>
          );
        })}
      </ol>
    </div>
  );
}

/** How long a text is against its limit: shown near the limit, red past it. */
function Length({ text, cap }: { text: string; cap: number }) {
  const { t } = useI18n();
  if (text.length < cap * 0.8) return null;
  const over = text.length > cap;
  return (
    <p data-testid="length" className={`text-xs ${over ? "text-refuted" : "text-muted"}`}>
      {over ? t.tooLong(cap) : t.characters(text.length, cap)}
    </p>
  );
}

function CallFeed({
  calls,
  startedAt,
  plan,
  onStop,
  stopping,
}: {
  calls: ModelCall[];
  startedAt: number;
  plan: Plan;
  onStop: (() => void) | null;
  stopping: boolean;
}) {
  const { t } = useI18n();
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const tick = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(tick);
  }, []);
  const latest = new Map<number, ModelCall>();
  for (const call of calls) latest.set(call.number, call);
  const rows = [...latest.values()].sort((a, b) => b.number - a.number);
  return (
    <section data-testid="call-feed" className="card p-5">
      <p className="flex items-center gap-2 text-sm">
        <LoaderCircle size={15} className="animate-spin text-accent" aria-hidden /> {stopping ? t.stopping : t.running}
        <span data-testid="elapsed" className="ml-auto font-mono text-xs tabular-nums text-accent">
          {t.elapsed(Math.floor((now - startedAt) / 1000))}
        </span>
        {onStop && (
          <button
            type="button"
            data-testid="stop"
            onClick={onStop}
            disabled={stopping}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-xs font-medium text-ink hover:border-refuted hover:text-refuted disabled:opacity-50"
          >
            <Square size={12} aria-hidden />
            {t.stopButton}
          </button>
        )}
      </p>
      <PlanList plan={plan} />
      <h3 className="eyebrow mb-2 mt-4">{t.modelCalls}</h3>
      <ol className="max-h-64 space-y-1 overflow-auto font-mono text-xs">
        {rows.map((c) => (
          <li key={c.number} className="flex justify-between gap-3 text-muted">
            <span>
              #{c.number} · {t.phase[c.phase] ?? c.phase}
            </span>
            <span className={c.seconds === null ? "text-accent" : ""}>{c.seconds === null ? t.inProgress : t.seconds(c.seconds)}</span>
          </li>
        ))}
      </ol>
    </section>
  );
}

function Results({
  result,
  book,
  onOpenRun,
  checked,
  sources,
  current,
  onPick,
  writtenBy,
  seconds,
  problemShown,
}: {
  result: Shown;
  book: string;
  onOpenRun: () => void;
  checked: boolean;
  sources: SolutionSource[];
  current: string;
  onPick: (key: string) => void;
  /** Live: the model that wrote the solution, as the reader chose it. */
  writtenBy: string;
  /** Live: seconds from the click to the result, measured by the browser. */
  seconds: number | null;
  /** The form above already shows this very exercise: the results do not repeat it. */
  problemShown: boolean;
}) {
  const { t } = useI18n();
  const methods = byReliability(result.methods ?? []);
  const [method, setMethod] = useState(0);
  // The record on screen: the chosen method's, or the only one.
  const record = methods[method]?.record ?? result.record;
  const shown: Shown = { ...result, record };
  const returned = record.attempts[record.attempts.length - 1];
  // A run can record an item with no solution at all (a generation that failed): say so, with its reason.
  const empty = returned.steps.length === 0;
  const exercise = result.exercise;
  return (
    <div data-testid="results" className="space-y-8">
      <h2 className="eyebrow">{t.results}</h2>

      {!problemShown && (
      <Section title={t.problemHeading}>
        <article className="card p-6">
          <div className="flex flex-wrap gap-2">
            {record.topic && <TopicBadge topic={record.topic} />}
            <StratumBadge stratum={exercise?.stratum ?? null} />
          </div>
          {exercise ? (
            <MathText md={exercise.statement_md} className="mt-3 text-[15px]" />
          ) : result.problem ? (
            <p className="mt-3 whitespace-pre-wrap text-[15px] leading-relaxed">{result.problem}</p>
          ) : (
            <p className="mt-3 text-sm text-muted">{t.exerciseMissing}</p>
          )}
        </article>
      </Section>
      )}

      <Section
        title={t.solutionHeading}
        aside={
          result.run ? (
            <button type="button" onClick={onOpenRun} className="inline-flex items-center gap-1 text-xs text-muted hover:text-accent">
              <Play size={12} aria-hidden />
              {t.recorded} · <span className="font-mono">{result.run.run_id}</span>
              <ArrowRight size={12} aria-hidden />
            </button>
          ) : (
            <span className="inline-flex items-center gap-1 text-xs text-verified">
              <Radio size={12} aria-hidden />
              {checked ? t.liveCheckResult : t.liveResultBy(writtenBy)}
              {seconds !== null && <span data-testid="solved-in" className="font-mono">· {t.solvedIn(seconds)}</span>}
            </span>
          )
        }
      >
        {result.run && sources.length > 0 && <SourcePills sources={sources} current={current} onPick={onPick} />}
        {methods.length === 1 && methods[0].title && (
          <p data-testid="solved-with" className="text-sm text-muted">
            {t.solvedWith} <span className="font-medium text-ink">{methods[0].title}</span>
          </p>
        )}
        {(methods.length > 1 || result.method_failure) && (
          <MethodsBlock result={result} methods={methods} index={method} onIndex={setMethod} />
        )}
        {empty ? (
          <div data-testid="no-solution" className="card space-y-2 p-6 text-sm">
            <p className="leading-relaxed">{t.noSolution(modelName(result.run?.model ?? null))}</p>
            <p className="font-mono text-xs text-muted">{returned.error ?? "—"}</p>
          </div>
        ) : (
          <ol data-testid="solution" className="card divide-y divide-line overflow-hidden" aria-label={t.stepsOf(returned.steps.length)}>
            {returned.steps.map((s) => (
              <StepCard key={s.step_index} step={s} refuted={refutedBefore(returned.steps, s)} unsound={judgedUnsound(returned.steps, s)} />
            ))}
          </ol>
        )}
      </Section>

      {!empty && (
      <Section title={t.validationHeading}>
        <p className="text-sm text-muted">{t.twoReadings}</p>
        <div className="grid gap-4 md:grid-cols-2">
          <SympyPanel s={returned.sympy} />
          <JudgePanel j={returned.judge} />
        </div>
        <Reveal icon={<Info size={15} className="text-accent" aria-hidden />} title={t.legendTitle}>
          <ReadingLegend bare />
        </Reveal>
      </Section>
      )}

      {!checked && (
        <Reveal testId="how" icon={<Route size={15} className="text-accent" aria-hidden />} title={`${t.howItGotThere} · ${t.attempt(record.attempts.length)}`}>
          <HowItGotThere key={method} result={shown} />
        </Reveal>
      )}

      {exercise && (
        <Section title={t.bookHelp}>
          <BookHelp exercise={exercise} book={book} />
        </Section>
      )}
    </div>
  );
}

/** One live answer's time, kept for this browser tab to compare models. */
interface Timing {
  model: string;
  exercise: string;
  mode: Mode;
  seconds: number;
}

const TIMES_STORAGE = "linalg-solver-times";

function readTimes(): Timing[] {
  try {
    return JSON.parse(window.sessionStorage.getItem(TIMES_STORAGE) ?? "[]") as Timing[];
  } catch {
    return [];
  }
}

function saveTimes(times: Timing[]): Timing[] {
  try {
    window.sessionStorage.setItem(TIMES_STORAGE, JSON.stringify(times));
  } catch {
    /* no storage: the list lasts as long as the page */
  }
  return times;
}

function Times({ times, onClear }: { times: Timing[]; onClear: () => void }) {
  const { t } = useI18n();
  return (
    <section data-testid="times" className="card p-5">
      <div className="flex items-baseline justify-between gap-3">
        <h3 className="eyebrow">{t.timesTitle}</h3>
        <button type="button" onClick={onClear} className="text-xs text-muted hover:text-accent">
          {t.timesClear}
        </button>
      </div>
      <p className="mt-1 text-xs text-muted">{t.timesLead}</p>
      <table className="mt-3 w-full text-left text-sm">
        <thead className="text-xs text-faint">
          <tr>
            <th className="py-1 font-medium">{t.timesModel}</th>
            <th className="py-1 font-medium">{t.timesExercise}</th>
            <th className="py-1 font-medium">{t.timesMode}</th>
            <th className="py-1 text-right font-medium">{t.timesSeconds}</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-line">
          {times.map((row, i) => (
            <tr key={i}>
              <td className="py-1.5">{row.model}</td>
              <td className="max-w-[16rem] truncate py-1.5 font-mono text-xs text-muted">{row.exercise}</td>
              <td className="py-1.5 text-muted">{{ solve: t.modeSolve, check: t.modeCheck, practice: t.modePractice }[row.mode]}</td>
              <td className="py-1.5 text-right font-mono tabular-nums">{row.seconds} s</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

export function Solve({ status, topics, onOpenRun }: { status: Status | null; topics: Topic[]; onOpenRun: (run: string, item: string) => void }) {
  const { t, lang } = useI18n();
  const [mode, setMode] = useState<Mode>("solve");
  const [source, setSource] = useState<Source>("book");
  const [topic, setTopic] = useState("");
  const [exercises, setExercises] = useState<ExerciseSummary[]>([]);
  const [itemId, setItemId] = useState("");
  const [exercise, setExercise] = useState<ExerciseDetail | null>(null);
  const [own, setOwn] = useState("");
  /** The example in the box, while it is still the example as written. */
  const [example, setExample] = useState<string | null>(null);
  const [mine, setMine] = useState("");
  const [result, setResult] = useState<Shown | null>(null);
  const [checked, setChecked] = useState(false);
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const [liveState, setLiveState] = useState<LiveStatus | null>(null);
  const [calls, setCalls] = useState<ModelCall[]>([]);
  const [plan, setPlan] = useState<Plan>({ methods: [], states: {} });
  const [jobError, setJobError] = useState<string | null>(null);
  // The running question's id (its stream's first event), the one thing that can stop it.
  const job = useRef<string | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [stopping, setStopping] = useState(false);
  const [stopped, setStopped] = useState(false);
  // Practice: every step's result, in order; the last one's state goes with the next step.
  const [practice, setPractice] = useState<Shown[]>([]);
  const [step, setStep] = useState("");
  const [sources, setSources] = useState<SolutionSource[]>([]);
  const [sourceKey, setSourceKey] = useState("");

  useEffect(() => {
    api
      .solutions()
      .then((listed) => {
        setSources(listed);
        setSourceKey((current) => current || (listed.find((s) => s.app) ?? listed[0])?.key || "");
      })
      .catch(() => setSources([]));
  }, []);

  // Another model's solution of the same exercise; the one on screen stays until it arrives.
  const openFrom = (key: string) => {
    setSourceKey(key);
    setJobError(null);
    api
      .runItem(key, itemId)
      .then(setResult)
      .catch(() => setJobError(t.notInRun));
  };

  useEffect(() => {
    api
      .exercises(topic || undefined)
      .then((listed) => {
        setExercises(listed);
        setItemId((current) => (listed.some((e) => e.item_id === current) ? current : (listed[0]?.item_id ?? "")));
      })
      .catch(() => setFailed(true));
  }, [topic]);

  useEffect(() => {
    if (!itemId) return;
    let stale = false; // a reply for an exercise the reader has already left is dropped
    api
      .exercise(itemId)
      .then((e) => !stale && setExercise(e))
      .catch(() => !stale && setExercise(null));
    return () => {
      stale = true;
    };
  }, [itemId]);

  // "Write your own" never starts empty: an example, which the student edits.
  // In "check" the example is an exercise and a solution with one deliberate error.
  const fillCheck = (id: string | null) => {
    const next = nextCheckExample(topic, id);
    setExample(next.id);
    setSource("own");
    setOwn(next.problem[lang]);
    setMine(next.solution[lang].join("\n"));
  };
  const showExample = (id: string | null) => {
    if (mode === "check") {
      fillCheck(id);
      return;
    }
    const next = nextExample(topic, id);
    setExample(next.id);
    setOwn(next.text[lang]);
  };
  const chooseSource = (next: Source) => {
    setSource(next);
    if (next === "own" && own.trim() === "") showExample(null);
  };
  const chooseMode = (next: Mode) => {
    setMode(next);
    if (next === "check" && mine.trim() === "") fillCheck(null);
  };
  // A practice belongs to one exercise: another exercise, or another mode, starts afresh.
  useEffect(() => {
    setPractice([]); // the draft in the box stays: it is the student's
    if (mode === "practice") setResult(null);
  }, [mode, source, itemId, own]);
  const undoStep = () => {
    const rest = practice.slice(0, -1);
    setPractice(rest);
    setResult(rest.at(-1) ?? null);
  };
  const plainShown = EXAMPLES.find((e) => e.id === example);
  const checkShown = CHECK_EXAMPLES.find((e) => e.id === example);
  // Whether the box still holds the example as written, in either language.
  const untouched = plainShown
    ? Object.values(plainShown.text).includes(own)
    : checkShown
      ? Object.values(checkShown.problem).includes(own) && Object.values(checkShown.solution).some((s) => s.join("\n") === mine)
      : false;
  // An untouched example follows the language; an edited one is the student's.
  useEffect(() => {
    if (!untouched) return;
    if (plainShown) setOwn(plainShown.text[lang]);
    if (checkShown) {
      setOwn(checkShown.problem[lang]);
      setMine(checkShown.solution[lang].join("\n"));
    }
  }, [lang]);

  const [key, setKey] = useState(accessKey.get());
  // A reader who closes the page, or leaves the solver, stops the question: nobody would read it.
  const keyNow = useRef(key);
  keyNow.current = key;
  useEffect(() => {
    const leave = () => {
      if (job.current) void stopLive(job.current, keyNow.current, true);
    };
    window.addEventListener("pagehide", leave);
    return () => {
      window.removeEventListener("pagehide", leave);
      leave();
    };
  }, []);
  const [draft, setDraft] = useState("");
  const [writer, setWriter] = useState<Writer>("default");
  const [startedAt, setStartedAt] = useState(0);
  const [seconds, setSeconds] = useState<number | null>(null);
  const [times, setTimes] = useState<Timing[]>(readTimes);
  // One key per provider, each kept for this tab only; GPT-5.2 on the cluster pays with OpenRouter's.
  const [paidKeys, setPaidKeys] = useState<Record<string, string>>(() => ({
    openrouter: providerKey.get("openrouter"),
    nvidia: providerKey.get("nvidia"),
  }));
  const [writtenBy, setWrittenBy] = useState("");
  const paidName = modelName(status?.commercial_model ?? null);
  // The key in the box applies only with "Use", which also reads what is left on it.
  const [paidDraft, setPaidDraft] = useState("");
  const credit = useCredit();
  // The reader's own models (`own_models.py`): the providers, and the models chosen last on each.
  const ownModels = status?.own_models ?? null;
  const providers = ownModels?.providers ?? [];
  const [choices, setChoices] = useState(modelChoice.get);
  const [catalogs, setCatalogs] = useState<Record<string, ProviderModel[]>>({});
  useEffect(() => {
    for (const p of providers) {
      api
        .providerModels(p.name)
        .then((models) => setCatalogs((all) => ({ ...all, [p.name]: models })))
        .catch(() => undefined);
    }
  }, [providers.map((p) => p.name).join()]);
  // OpenRouter's key kept from earlier in this tab: its credit, once, when the page knows it can read it.
  useEffect(() => {
    if (providers.some((p) => p.credit) && paidKeys.openrouter) refreshCredit(paidKeys.openrouter);
  }, [!!ownModels]);
  const locked = !!status?.access_required;
  // A question goes to the model only with the model connected and, where the
  // server wants one, a key; without it the page stays a replay of recorded runs.
  // A server that takes the reader's own models is live for anyone with a key of their own.
  const live = status?.mode === "live" && (!locked || key !== "" || !!ownModels);
  const saveKey = (next: string) => {
    setKey(next);
    accessKey.set(next);
  };

  // Live: build the solver once, and follow its state until it is ready or failed.
  useEffect(() => {
    if (!live) return;
    let stop = false;
    const poll = (state: LiveStatus) => {
      setLiveState(state);
      if (!stop && (state.state === "building" || state.state === "idle")) {
        window.setTimeout(() => api.live().then(poll).catch(() => undefined), 2000);
      }
    };
    api
      .warm(key)
      .then(poll)
      .catch((error: Error) => (error instanceof AccessRefused ? (saveKey(""), setJobError(t.accessRefused)) : setFailed(true)));
    return () => {
      stop = true;
    };
  }, [live]); // the key is read when live turns on, not on every keystroke

  const replayable = source === "book" && mode === "solve" && !!status?.replay_run && !!itemId;
  const written = source === "book" ? !!itemId : own.trim() !== "";
  // Both modes offer a writer: solving it writes the steps, checking it formalises the
  // student's own for SymPy (they are never rewritten). The judge stays Nemotron.
  const running = status?.cluster_models ?? {};
  // The cluster's models: always on the laptop and the node; on the public server only
  // while a window is open, and with the access key.
  const cluster = !ownModels || (!!status?.cluster_window && (!locked || key !== ""));
  const providerOf = (w: Writer) => providers.find((p) => p.name === w) ?? null;
  const offered = (w: Writer): boolean =>
    providerOf(w) !== null ||
    (w !== "openrouter" && w !== "nvidia" && cluster && (w === "default" || (w === "commercial" ? !!status?.commercial_model : !!running[w])));
  // A writer only while offered: another open model stops when its job ends.
  const chosen: Writer = offered(writer) ? writer : (providers[0]?.name ?? "default");
  const provider = providerOf(chosen);
  const paying = chosen === "commercial" || provider !== null;
  // Whose key the box holds: the provider's, or OpenRouter's for RQ5's commercial model.
  const keyFor = provider?.name ?? "openrouter";
  const paidKey = paidKeys[keyFor] ?? "";
  useEffect(() => setPaidDraft(paidKey), [keyFor]);
  const applyPaidKey = () => {
    const next = paidDraft.trim();
    setPaidDraft(next);
    setPaidKeys((all) => ({ ...all, [keyFor]: next }));
    providerKey.set(next, keyFor);
    if (keyFor === "openrouter" && ownModels) refreshCredit(next);
  };
  const choice = (provider && choices[provider.name]) || { model: "", judge: "" };
  const choose = (next: Partial<typeof choice>) => {
    if (!provider) return;
    setChoices((all) => {
      const merged = { ...all, [provider.name]: { ...choice, ...next } };
      modelChoice.set(merged);
      return merged;
    });
  };
  const catalog = (provider && catalogs[provider.name]) || [];
  const writesWith = choice.model.trim() || provider?.suggested[0] || "";
  const judgesWith = choice.judge.trim() || provider?.judge || "";
  const price = catalog.find((m) => m.id === writesWith);
  const judgePrice = catalog.find((m) => m.id === judgesWith);
  const tooLong =
    (source !== "book" && own.length > MAX_PROBLEM) ||
    (mode === "check" && mine.length > MAX_SOLUTION) ||
    (mode === "practice" && step.length > MAX_STEP);
  const practiceFull = practice.length >= MAX_PRACTICE_STEPS;
  const liveReady =
    live &&
    liveState?.state === "ready" &&
    written &&
    !tooLong &&
    (mode === "solve" || (mode === "check" ? mine.trim() !== "" : step.trim() !== "" && !practiceFull)) &&
    (!paying || paidKey.trim() !== "");
  // Connected but locked: the key field says what is missing, not "no model".
  const needsModel = !live && !replayable && !(status?.mode === "live" && locked);
  const canRun = !busy && (live ? liveReady : replayable && mode === "solve");

  const stop = () => {
    if (!job.current) return;
    setStopping(true);
    void stopLive(job.current, key);
  };

  const run = () => {
    setBusy(true);
    if (mode !== "practice") setResult(null); // the steps already checked stay on screen
    setJobError(null);
    setStopped(false);
    setCalls([]);
    setPlan({ methods: [], states: {} });
    setChecked(mode !== "solve");
    setSeconds(null);
    if (!live) {
      (sourceKey ? api.runItem(sourceKey, itemId) : api.replay(itemId))
        .then(setResult)
        .catch(() => setJobError(t.notInRun))
        .finally(() => setBusy(false));
      return;
    }
    const body = {
      ...(source === "book" ? { item_id: itemId } : { problem: own }),
      ...(mode === "check" ? { solution: mine } : {}),
      ...(mode === "practice" ? { step, state: practice.at(-1)?.state ?? null } : {}),
      generator: chosen,
      ...(provider ? { model: writesWith, judge_model: judgesWith } : {}),
    };
    const by =
      chosen === "commercial"
        ? paidName
        : chosen === "default"
          ? "Nemotron 3 Super 120B"
          : provider
            ? modelName(writesWith)
            : CLUSTER_NAMES[chosen];
    setWrittenBy(by);
    const started = Date.now();
    setStartedAt(started);
    streamLive(
      ({ solve: "/api/live/solve", check: "/api/live/check", practice: "/api/live/practice" } as const)[mode],
      body,
      (call) => setCalls((all) => [...all, call]),
      key,
      paying ? paidKey.trim() : "",
      (event, data) =>
        setPlan((current) =>
          event === "plan"
            ? { methods: (data.methods as string[]) ?? [], states: {} }
            : { ...current, states: { ...current.states, [data.index as number]: data.state as Plan["states"][number] } },
        ),
      (id) => {
        job.current = id;
        setJobId(id);
      },
    )
      .then((shown) => {
        const took = Math.round((Date.now() - started) / 1000);
        setSeconds(took);
        setResult(shown);
        if (mode === "practice") {
          setPractice((all) => [...all, shown]);
          setStep("");
        }
        const exercise = source === "book" ? exerciseName(itemId, t.exerciseLabel) : own.trim().slice(0, 60);
        setTimes((all) => saveTimes([{ model: by, exercise, mode, seconds: took }, ...all].slice(0, 30)));
      })
      .catch((error: Error) => {
        if (error instanceof Stopped) {
          setStopped(true);
        } else if (error instanceof AccessRefused) {
          saveKey("");
          setJobError(t.accessRefused);
        } else {
          setJobError(error.message);
        }
      })
      .finally(() => {
        job.current = null;
        setJobId(null);
        setStopping(false);
        setBusy(false);
        // The question spent: the top bar shows what is left.
        if (provider?.credit) refreshCredit(paidKey);
      });
  };

  return (
    <div className="mx-auto max-w-4xl space-y-10">
      <header className="space-y-2">
        <h1 className="text-3xl font-semibold tracking-tight">{t.solverTitle}</h1>
        <p className="max-w-2xl text-[15px] leading-relaxed text-muted">{t.solverLead}</p>
      </header>

      <section data-testid="form" className="card space-y-5 p-6">
        <div className="flex flex-wrap items-center gap-3">
          <Segmented
            label={t.mode}
            value={mode}
            onChange={chooseMode}
            options={[
              { value: "solve", label: t.modeSolve, hint: t.modeSolveHint },
              { value: "check", label: t.modeCheck, hint: t.modeCheckHint },
              { value: "practice", label: t.modePractice, hint: t.modePracticeHint },
            ]}
          />
          <span className="text-sm text-muted">{{ solve: t.modeSolveHint, check: t.modeCheckHint, practice: t.modePracticeHint }[mode]}</span>
        </div>

        <div className="space-y-3">
          <Segmented
            label={t.problem}
            value={source}
            onChange={chooseSource}
            options={[
              { value: "book", label: t.fromBook },
              { value: "own", label: t.ownProblem },
            ]}
          />
          {source === "book" ? (
            <>
              <div className="flex flex-col gap-3 sm:flex-row">
                <Field label={t.topic}>
                  <select className={selectClass} value={topic} onChange={(e) => setTopic(e.target.value)}>
                    <option value="">{t.allTopics}</option>
                    {topics.map((tp) => (
                      <option key={tp.slug} value={tp.slug}>
                        {t.topics[tp.slug] ?? tp.slug} ({tp.exercises})
                      </option>
                    ))}
                  </select>
                </Field>
                <Field label={t.problem}>
                  <select aria-label={t.problem} className={selectClass} value={itemId} onChange={(e) => setItemId(e.target.value)}>
                    {exercises.map((e) => (
                      <option key={e.item_id} value={e.item_id}>
                        {exerciseName(e.item_id, t.exerciseLabel)}
                        {topic === "" && e.topic ? ` · ${t.topics[e.topic] ?? e.topic}` : ""}
                      </option>
                    ))}
                  </select>
                </Field>
              </div>
              {exercise && (
                <div data-testid="statement" className="rounded-xl border border-line bg-page/50 p-5">
                  <div className="flex flex-wrap gap-2">
                    <TopicBadge topic={exercise.topic} />
                    <StratumBadge stratum={exercise.stratum} />
                  </div>
                  <MathText md={exercise.statement_md} className="mt-2 text-[15px]" />
                </div>
              )}
            </>
          ) : (
            <div className="space-y-3">
              <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
                <Field label={t.topic}>
                  <select className={selectClass} value={topic} onChange={(e) => setTopic(e.target.value)}>
                    <option value="">{t.allTopics}</option>
                    {topics.map((tp) => (
                      <option key={tp.slug} value={tp.slug}>
                        {t.topics[tp.slug] ?? tp.slug} ({tp.exercises})
                      </option>
                    ))}
                  </select>
                </Field>
                <button
                  type="button"
                  onClick={() => showExample(example)}
                  className="inline-flex h-10 shrink-0 items-center justify-center gap-2 rounded-lg border border-line bg-surface px-3.5 text-sm font-medium text-ink hover:border-accent-line hover:text-accent"
                >
                  <Shuffle size={15} aria-hidden />
                  {t.anotherExample}
                </button>
              </div>
              <textarea
                data-testid="own-problem"
                rows={4}
                className={textareaClass}
                placeholder={t.problemPlaceholder}
                value={own}
                onChange={(e) => setOwn(e.target.value)}
              />
              <Length text={own} cap={MAX_PROBLEM} />
              {mode === "solve" && <p className="text-xs text-muted">{t.methodTip}</p>}
              <div className="flex flex-wrap items-center gap-2">
                <StratumBadge stratum={null} />
                {untouched && <span className="text-xs text-muted">{checkShown ? t.checkExampleHint : t.exampleHint}</span>}
              </div>
            </div>
          )}
        </div>

        {mode === "check" && (
          <Field label={t.yourSolution}>
            <textarea
              data-testid="own-solution"
              rows={6}
              className={textareaClass}
              placeholder={t.yourSolutionPlaceholder}
              value={mine}
              onChange={(e) => setMine(e.target.value)}
            />
            <Length text={mine} cap={MAX_SOLUTION} />
          </Field>
        )}

        {mode === "practice" && (
          <div data-testid="practice" className="space-y-2">
            <Field label={t.nextStep(practice.length + 1)}>
              <textarea
                data-testid="next-step"
                rows={2}
                className={textareaClass}
                placeholder={t.nextStepPlaceholder}
                value={step}
                disabled={practiceFull}
                onChange={(e) => setStep(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    if (canRun) run();
                  }
                }}
              />
              <Length text={step} cap={MAX_STEP} />
            </Field>
            <p className="text-xs text-muted">{practiceFull ? t.practiceFull(practice.length) : t.practiceHint}</p>
            {practice.length > 0 && (
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  data-testid="undo-step"
                  disabled={busy}
                  onClick={undoStep}
                  className="h-9 rounded-lg border border-line px-3 text-xs font-medium hover:border-accent-line hover:text-accent disabled:opacity-40"
                >
                  {t.undoStep}
                </button>
                <button
                  type="button"
                  data-testid="start-over"
                  disabled={busy}
                  onClick={() => {
                    setPractice([]);
                    setResult(null);
                  }}
                  className="h-9 rounded-lg border border-line px-3 text-xs font-medium hover:border-accent-line hover:text-accent disabled:opacity-40"
                >
                  {t.startOver}
                </button>
              </div>
            )}
          </div>
        )}

        {live && (
          <div data-testid="writer" className="space-y-3">
            <p className="eyebrow">{t.writer}</p>
            <Segmented
              label={t.writer}
              value={chosen}
              onChange={setWriter}
              options={[
                ...providers.map((p) => ({ value: p.name as Writer, label: t.providerName[p.name] })),
                ...(cluster ? [{ value: "default" as Writer, label: t.writerOwn }] : []),
                ...(cluster
                  ? Object.keys(CLUSTER_NAMES)
                      .filter((name) => running[name])
                      .map((name) => ({ value: name as Writer, label: t.writerCluster(CLUSTER_NAMES[name]) }))
                  : []),
                ...(cluster && status?.commercial_model ? [{ value: "commercial" as Writer, label: t.writerPaid(paidName) }] : []),
              ]}
            />
            {cluster &&
              !ownModels &&
              Object.keys(CLUSTER_NAMES)
                .filter((name) => !running[name])
                .map((name) => (
                  <p key={name} className="text-xs text-faint">
                    {t.notRunning(CLUSTER_NAMES[name], name)}
                  </p>
                ))}
            {chosen !== "default" && chosen !== "commercial" && chosen !== "openrouter" && (
              <p className="text-xs text-muted">{t.openMeasured}</p>
            )}
            {paying && (
              <>
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    applyPaidKey();
                  }}
                >
                  <Field label={t.providerKeyFor(t.providerName[keyFor as "openrouter" | "nvidia"])}>
                    <div className="flex gap-2">
                      <input
                        type="password"
                        autoComplete="off"
                        data-testid="provider-key"
                        className={`${selectClass} flex-1`}
                        value={paidDraft}
                        onChange={(e) => setPaidDraft(e.target.value)}
                      />
                      <button
                        type="submit"
                        data-testid="use-provider-key"
                        className="h-10 rounded-lg border border-line px-3.5 text-sm font-medium hover:border-accent-line hover:text-accent"
                      >
                        {t.useKey}
                      </button>
                    </div>
                  </Field>
                </form>
                {provider?.credit && paidKey && (
                  <p data-testid="credit-inline" className={`text-xs font-medium ${credit.failed ? "text-refuted" : "text-ink"}`}>
                    {credit.failed
                      ? t.creditFailedHint
                      : credit.loading || !credit.credit
                        ? t.creditChecking
                        : remaining(credit.credit) !== null
                          ? `${t.credit}: ${t.creditLeft(usd(remaining(credit.credit) ?? 0))}`
                          : `${t.credit}: ${t.creditSpent(usd(credit.credit.usage ?? 0))}`}
                  </p>
                )}
                <p className="text-xs text-muted">{provider?.name === "nvidia" ? t.nvidiaKeyHint : t.providerKeyHint}</p>
                {chosen === "commercial" && <p className="text-xs text-muted">{t.paidNotMeasured}</p>}
              </>
            )}
            {provider && (
              <>
                <datalist id="provider-models">
                  {[...provider.suggested, ...catalog.map((m) => m.id).filter((id) => !provider.suggested.includes(id))].map((id) => (
                    <option key={id} value={id} />
                  ))}
                </datalist>
                <div className="flex flex-col gap-3 sm:flex-row">
                  <Field label={t.writesModel}>
                    <input
                      list="provider-models"
                      data-testid="writes-model"
                      autoComplete="off"
                      spellCheck={false}
                      className={selectClass}
                      placeholder={provider.suggested[0]}
                      value={choice.model}
                      onChange={(e) => choose({ model: e.target.value })}
                    />
                  </Field>
                  <Field label={t.judgeModel}>
                    <input
                      list="provider-models"
                      data-testid="judge-model"
                      autoComplete="off"
                      spellCheck={false}
                      className={selectClass}
                      placeholder={provider.judge}
                      value={choice.judge}
                      onChange={(e) => choose({ judge: e.target.value })}
                    />
                  </Field>
                </div>
                {price?.prompt != null && price.completion != null && (
                  <p className="text-xs text-muted">
                    {modelName(price.id)}: {t.modelPrice(usd(price.prompt), usd(price.completion))}
                  </p>
                )}
                {judgePrice?.prompt != null && judgePrice.completion != null && judgePrice.id !== price?.id && (
                  <p className="text-xs text-muted">
                    {modelName(judgePrice.id)}: {t.modelPrice(usd(judgePrice.prompt), usd(judgePrice.completion))}
                  </p>
                )}
                <p className="text-xs text-muted">{t.judgeHint(modelName(provider.judge))}</p>
                <p className="text-xs text-faint">{t.ownNotMeasured}</p>
              </>
            )}
          </div>
        )}

        {status?.mode === "live" && locked && !key && (
          <form
            data-testid="access"
            className="space-y-2"
            onSubmit={(e) => {
              e.preventDefault();
              if (draft.trim()) {
                setJobError(null);
                saveKey(draft.trim());
                setDraft("");
              }
            }}
          >
            <Field label={t.accessKey}>
              <div className="flex gap-2">
                <input
                  type="password"
                  autoComplete="off"
                  className={`${selectClass} flex-1`}
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                />
                <button type="submit" className="h-10 rounded-lg border border-line px-3.5 text-sm font-medium hover:border-accent-line hover:text-accent">
                  {t.useKey}
                </button>
              </div>
            </Field>
            <p className="text-xs text-muted">{ownModels ? t.accessKeyOwnHint : t.accessKeyHint}</p>
          </form>
        )}

        <button
          type="button"
          disabled={!canRun}
          onClick={run}
          className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-accent px-4 py-3 text-sm font-semibold text-page shadow-sm transition hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <BookOpen size={16} aria-hidden />
          {busy ? t.loading : { solve: t.modeSolve, check: t.modeCheck, practice: t.checkStep }[mode]}
        </button>
        {live && liveState && liveState.state !== "ready" && (
          <p data-testid="live-state" className="flex gap-2 rounded-lg bg-accent-soft px-3 py-2.5 text-xs leading-relaxed text-ink">
            {liveState.state === "failed" ? (
              <>
                <Info size={14} className="mt-0.5 shrink-0 text-refuted" aria-hidden />
                {t.liveFailed} {liveState.reason}
              </>
            ) : (
              <>
                <LoaderCircle size={14} className="mt-0.5 shrink-0 animate-spin text-accent" aria-hidden />
                {t.liveBuilding}
              </>
            )}
          </p>
        )}
        {needsModel && (
          <p data-testid="needs-model" className="flex gap-2 rounded-lg bg-accent-soft px-3 py-2.5 text-xs leading-relaxed text-ink">
            <Info size={14} className="mt-0.5 shrink-0 text-accent" aria-hidden />
            {status && !status.replay_run && source === "book" && mode === "solve" ? t.noReplayRun : t.needsModel}
          </p>
        )}
      </section>

      {failed && <p className="card p-6 text-sm text-refuted">{t.loadError}</p>}
      {jobError && <p data-testid="job-error" className="card p-6 text-sm text-refuted">{jobError}</p>}
      {stopped && (
        <p data-testid="stopped" className="card p-6 text-sm text-muted">
          {t.stopped}
        </p>
      )}
      {busy && live && <CallFeed calls={calls} startedAt={startedAt} plan={plan} onStop={jobId ? stop : null} stopping={stopping} />}
      {result && (
        <Results
          result={result}
          checked={checked}
          sources={sources}
          current={result.run?.key ?? sourceKey}
          onPick={openFrom}
          writtenBy={writtenBy}
          seconds={seconds}
          problemShown={source === "book" && result.record.item_id === itemId && !!exercise}
          book={status?.book ?? ""}
          onOpenRun={() => result.run && onOpenRun(result.run.key, result.record.item_id)}
        />
      )}
      {times.length > 0 && <Times times={times} onClear={() => setTimes(saveTimes([]))} />}
    </div>
  );
}
