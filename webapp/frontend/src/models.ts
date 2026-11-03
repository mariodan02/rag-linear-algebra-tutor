/**
 * A model id as a person reads it. Only the ids the runs use are named; any
 * other id is shown as its last path segment, never guessed into a family.
 */
const NAMES: Record<string, string> = {
  "nvidia/nemotron-3-super-120b-a12b": "Nemotron 3 Super 120B",
  "meta-llama/Llama-3.3-70B-Instruct": "Llama 3.3 70B",
  "Qwen/Qwen2.5-72B-Instruct": "Qwen2.5 72B",
  "Qwen/Qwen3-32B": "Qwen3 32B",
  "Qwen/Qwen3-235B-A22B-Instruct-2507-FP8": "Qwen3 235B",
  "openai/gpt-5.2-20251211": "GPT-5.2",
};

/** The open models the cluster can serve besides Nemotron, by the name their job takes. */
export const CLUSTER_NAMES: Record<string, string> = {
  qwen3: "Qwen3 235B",
  llama: "Llama 3.3 70B",
};

export function modelName(id: string | null): string {
  if (!id) return "?";
  return NAMES[id] ?? id.split("/").pop() ?? id;
}
