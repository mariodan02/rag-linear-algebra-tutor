/**
 * The API's shapes, as `linalg_solver/api.py` and the views it serialises send them.
 *
 * Enums and counts only: every sentence a student reads is built by the page,
 * in its language, from these fields. Nothing here computes a score.
 */

export type Outcome = "verified" | "refuted" | "abstained" | "error";
export type Stratum = "fully_verifiable" | "partially_verifiable" | "not_verifiable";

export interface Status {
  mode: "replay" | "live";
  replay_reason: string | null;
  model: { model_id: string; key_present: boolean } | null;
  max_regenerations: number | null;
  max_searches: number | null;
  exercises: number;
  runs: number;
  /** The run "solve" replays: the newest reportable run of the app's own arm. */
  replay_run: string | null;
  /** The book the statements are quoted from. */
  book: string;
  /** Whether asking the model wants a personal access key. */
  access_required: boolean;
  /** The commercial model a reader may pay for with their own key (RQ5's). */
  commercial_model: string | null;
  /** The other open models the cluster can serve, and whether one is serving now. */
  cluster_models: Record<string, boolean>;
  /** The reader's own models, when this server takes them (`own_models.py`). */
  own_models: OwnModels | null;
  /** On a server with its own models: whether a window to the cluster is open now. */
  cluster_window: boolean;
}

/** What the server offers for the reader's own models: the providers, in order. */
export interface OwnModels {
  providers: ProviderInfo[];
}

/** One provider: OpenRouter (paid, with a credit to read) or NVIDIA (free, rate-limited). */
export interface ProviderInfo {
  /** The `generator` a question names to use it. */
  name: "openrouter" | "nvidia";
  /** The judge by default: the thesis's fixed one (D111), on this provider. */
  judge: string;
  /** Model ids the page proposes; the first is chosen. */
  suggested: string[];
  /** Whether the provider tells a key what is left on it. */
  credit: boolean;
}

/** What OpenRouter says about the reader's key, in USD; `null` where it says nothing. */
export interface Credit {
  limit: number | null;
  limit_remaining: number | null;
  usage: number | null;
  usage_daily: number | null;
  /** The account's credit left, when the key may read it. */
  balance: number | null;
}

/** A model a provider serves, priced in USD per million tokens where it says. */
export interface ProviderModel {
  id: string;
  name: string;
  prompt: number | null;
  completion: number | null;
}

/** Who writes a live solution: the server's or the cluster's model, or the reader's own. */
export type Writer = "default" | "commercial" | "qwen3" | "llama" | "openrouter" | "nvidia";

/** Where each provider's key is kept: OpenRouter's under the name it always had. */
const providerStorage = (provider: string) => (provider === "openrouter" ? "linalg-solver-provider" : `linalg-solver-provider-${provider}`);

/** The reader's own API key for a provider, kept for this browser tab only. */
export const providerKey = {
  get(provider = "openrouter"): string {
    try {
      return window.sessionStorage.getItem(providerStorage(provider)) ?? "";
    } catch {
      return "";
    }
  },
  set(key: string, provider = "openrouter"): void {
    try {
      if (key) window.sessionStorage.setItem(providerStorage(provider), key);
      else window.sessionStorage.removeItem(providerStorage(provider));
    } catch {
      /* no storage: the key lasts as long as the page's own state */
    }
  },
};

/** The models the reader last chose, per provider; no key, so it may outlive the tab. */
export type ModelChoice = Record<string, { model: string; judge: string }>;

const CHOICE_STORAGE = "linalg-solver-models-by-provider";

export const modelChoice = {
  get(): ModelChoice {
    try {
      return JSON.parse(window.localStorage.getItem(CHOICE_STORAGE) ?? "{}") as ModelChoice;
    } catch {
      return {};
    }
  },
  set(choice: ModelChoice): void {
    try {
      window.localStorage.setItem(CHOICE_STORAGE, JSON.stringify(choice));
    } catch {
      /* no storage: the choice lasts as long as the page */
    }
  },
};

const ACCESS_STORAGE = "linalg-solver-access";

/** The access key typed in the page, kept for this browser tab only. */
export const accessKey = {
  get(): string {
    try {
      return window.sessionStorage.getItem(ACCESS_STORAGE) ?? "";
    } catch {
      return "";
    }
  },
  set(key: string): void {
    try {
      if (key) window.sessionStorage.setItem(ACCESS_STORAGE, key);
      else window.sessionStorage.removeItem(ACCESS_STORAGE);
    } catch {
      /* no storage: the key lasts as long as the page's own state */
    }
  },
};

/** A refused access key, told apart from every other failure. */
export class AccessRefused extends Error {}
/** The reader stopped the question; the server confirmed it (`/api/live/cancel`). */
export class Stopped extends Error {}

/** The longest exercise and solution the server accepts (`api.py`, MAX_PROBLEM, MAX_SOLUTION). */
export const MAX_PROBLEM = 4000;
export const MAX_SOLUTION = 8000;
/** Practice: one step, and how many a solution may grow to (`MAX_STEP`, `MAX_PRACTICE_STEPS`). */
export const MAX_STEP = 1000;
export const MAX_PRACTICE_STEPS = 30;

/** Stop a running question; `keepalive` lets the request outlive a page being closed. */
export function stopLive(job: string, key = "", keepalive = false): Promise<unknown> {
  return fetch("/api/live/cancel", {
    method: "POST",
    keepalive,
    headers: { "Content-Type": "application/json", ...accessHeaders(key) },
    body: JSON.stringify({ job }),
  }).catch(() => undefined);
}

function accessHeaders(key: string): Record<string, string> {
  return key ? { "X-Access-Key": key } : {};
}

export interface Topic {
  slug: string;
  exercises: number;
}

export interface Hint {
  id: string;
  name: string;
  kind: string;
  /** The book's own statement, where the exercise book states the result. */
  statement_md: string | null;
  environment: string | null;
  chapter: string | null;
}

export interface ExerciseSummary {
  item_id: string;
  topic: string;
  stratum: Stratum;
  preview: string;
  has_solution: boolean;
}

export interface ExerciseDetail extends ExerciseSummary {
  statement_md: string;
  solution_md: string | null;
  hints: Hint[];
}

export interface RunSummary {
  key: string;
  shape: "gal" | "rq2" | "downstream";
  experiment_id: string;
  /** The generator's model, from the run's config snapshot. */
  model: string | null;
  run_id: string;
  commit: string;
  dirty: boolean;
  created_at: string | null;
  reportable: boolean;
  probe: boolean;
  item_limit: number | null;
  items: number;
  /** Downstream runs: the cell solved under, as the checkpoint spells it. */
  cell: string | null;
  /** The checkpoint read is the D136 re-judged one. */
  rejudged: boolean;
}

export interface Claim {
  claim_id: string;
  kind: string;
  expression: string;
  outcome: Outcome;
  abstention_reason: string;
  detail: string;
  /** True when the model that wrote this solution never saw `detail` (D114). */
  detail_withheld_from_model: boolean;
}

export interface Step {
  step_index: number;
  statement: string;
  is_final: boolean;
  claims: Claim[];
  /** The worst outcome over the claims (D3); null when the step produced none. */
  outcome: Outcome | null;
  measured_after: boolean;
  judged: boolean;
  /** null is undecided, never unsound. */
  judge_is_sound: boolean | null;
  judge_rationale: string;
}

export interface SympySummary {
  n_steps: number;
  steps_with_claims: number;
  steps_decided: number;
  steps_by_outcome: Record<Outcome, number>;
  n_claims: number;
  derivation: Outcome | null;
  answer: Outcome | null;
}

export interface JudgeSummary {
  judged: boolean;
  overall_is_sound: boolean | null;
  n_steps: number;
  sound: number;
  unsound: number;
  undecided: number;
  rationale: string;
}

export interface Attempt {
  index: number;
  returned: boolean;
  steps: Step[];
  sympy: SympySummary;
  judge: JudgeSummary;
  /** The step number, from 1, the rewrite started from. */
  rewritten_from: number | null;
  reformalised: number[];
  queries: string[];
  notes: string[];
  context_chunk_ids: string[];
  /** The text of what the search retrieved, live only; a recorded run names the chunks alone. */
  excerpts?: Excerpt[];
  stop_reason: string;
  error: string | null;
}

/** A retrieved chunk as the page shows it: the book, the heading it sits under, the text. */
export interface Excerpt {
  chunk_id: string;
  book: string;
  /** Chapter, then section, from the book's markup; empty when the chunk precedes both. */
  heading: string;
  text_md: string;
}

export interface ItemRecord {
  item_id: string;
  stratum: string;
  topic: string;
  attempts: Attempt[];
}

export interface RunItem {
  run: RunSummary;
  record: ItemRecord;
  exercise: ExerciseDetail | null;
}

/** What the solver shows: a recorded item (replay) or a live answer (`run` is null). */
export interface Shown {
  run: RunSummary | null;
  record: ItemRecord;
  exercise: ExerciseDetail | null;
  /** Live only: the problem as the model received it. */
  problem?: string;
  /** Live, more than one method asked: each one the whole pipeline (`methods.py`). */
  methods?: { title: string; record: ItemRecord }[];
  /** A later method was asked for and its generation failed. */
  method_failure?: string | null;
  /** The final answers compared by SymPy, where they are the same kind of object. */
  comparison?: MethodsComparison | null;
  /** Practice only: what the next step sends back (`checker.PracticeState`), opaque to the page. */
  state?: unknown;
}

export type Agreement = "agree" | "disagree" | "undecided" | "not_comparable";

export interface MethodsComparison {
  outcome: Agreement;
  against_first: { outcome: Agreement; pairs: { kind: string; outcome: Agreement; detail: string }[] }[];
}

/** A recorded run the solver can show a course exercise's solution from. */
export interface SolutionSource {
  key: string;
  model: string | null;
  experiment_id: string;
  run_id: string;
  /** The arm the app itself runs: the default. */
  app: boolean;
}

export interface LiveStatus {
  state: "idle" | "building" | "ready" | "failed";
  reason: string | null;
}

/** One call to the model, as `progress.ModelCall` reports it: started, or ended. */
export interface ModelCall {
  number: number;
  phase: string;
  seconds: number | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  outcome: string | null;
}

export interface LiveRequest {
  item_id?: string;
  problem?: string;
  solution?: string;
  /** Who writes: the solver's own model, or the commercial one on the reader's key. */
  generator?: Writer;
  /** The reader's own models only: who writes and who judges. */
  model?: string;
  judge_model?: string;
}

/**
 * POST a live job and read its server-sent events: every model call as it
 * happens, then the result or the error. `EventSource` only speaks GET.
 */
export async function streamLive(
  path: "/api/live/solve" | "/api/live/check" | "/api/live/practice",
  body: LiveRequest,
  onCall: (call: ModelCall) => void,
  key = "",
  provider = "",
  onProgress: (event: string, data: Record<string, unknown>) => void = () => undefined,
  onJob: (id: string) => void = () => undefined,
): Promise<Shown> {
  const response = await fetch(path, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
      ...accessHeaders(key),
      ...(provider ? { "X-Provider-Key": provider } : {}),
    },
    body: JSON.stringify(body),
  });
  if (response.status === 403) throw new AccessRefused("access key refused");
  if (!response.ok || !response.body) {
    const detail = await response.json().catch(() => ({ detail: `${response.status}` }));
    throw new Error(String(detail.detail ?? response.status));
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut: number;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      const event = /^event: (.*)$/m.exec(block)?.[1];
      const data = JSON.parse(/^data: (.*)$/m.exec(block)?.[1] ?? "null");
      if (event === "job") onJob(data.id as string);
      if (event === "cancelled") throw new Stopped(data.message);
      if (event === "call") onCall(data as ModelCall);
      if (event === "plan" || event === "method") onProgress(event, data);
      if (event === "error") throw new Error(data.message);
      if (event === "result") return { run: null, ...data } as Shown;
    }
  }
  throw new Error("the stream ended without a result");
}

async function get<T>(path: string): Promise<T> {
  const response = await fetch(path, { headers: { Accept: "application/json" } });
  if (!response.ok) {
    throw new Error(`${response.status} ${path}`);
  }
  return (await response.json()) as T;
}

export const api = {
  status: () => get<Status>("/api/status"),
  topics: () => get<Topic[]>("/api/topics"),
  exercises: (topic?: string) =>
    get<ExerciseSummary[]>(topic ? `/api/exercises?topic=${encodeURIComponent(topic)}` : "/api/exercises"),
  exercise: (id: string) => get<ExerciseDetail>(`/api/exercises/${encodeURIComponent(id)}`),
  replay: (id: string) => get<RunItem>(`/api/replay/${encodeURIComponent(id)}`),
  live: () => get<LiveStatus>("/api/live"),
  solutions: () => get<SolutionSource[]>("/api/solutions"),
  warm: (key = "") =>
    fetch("/api/live/warm", { method: "POST", headers: accessHeaders(key) }).then((r) => {
      if (r.status === 403) throw new AccessRefused("access key refused");
      return r.json() as Promise<LiveStatus>;
    }),
  providerModels: (provider: string) => get<ProviderModel[]>(`/api/providers/${encodeURIComponent(provider)}/models`),
  /** OpenRouter's, the one provider that reports it. A POST, so the key travels in a header and never in a URL. */
  credit: (key: string) =>
    fetch("/api/providers/openrouter/credit", { method: "POST", headers: { "X-Provider-Key": key } }).then((r) => {
      if (!r.ok) throw new Error(`${r.status}`);
      return r.json() as Promise<Credit>;
    }),
  runs: (all = false) => get<RunSummary[]>(all ? "/api/runs?all=true" : "/api/runs"),
  runItems: (key: string) => get<string[]>(`/api/runs/${encodeURIComponent(key)}/items`),
  runItem: (key: string, id: string) =>
    get<RunItem>(`/api/runs/${encodeURIComponent(key)}/items/${encodeURIComponent(id)}`),
};
