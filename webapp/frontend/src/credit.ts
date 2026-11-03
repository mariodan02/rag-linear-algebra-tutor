/**
 * The reader's OpenRouter credit, shared between the form that holds the key and
 * the top bar that shows what is left.
 *
 * Read again when the key changes and after every question, never on a timer: a
 * question is the only thing on this page that spends. The key is passed in each
 * time and never kept here.
 */
import { useSyncExternalStore } from "react";
import { api, type Credit } from "./api";

export interface CreditState {
  credit: Credit | null;
  loading: boolean;
  /** The key was refused, or OpenRouter did not answer. */
  failed: boolean;
}

const EMPTY: CreditState = { credit: null, loading: false, failed: false };
let state: CreditState = EMPTY;
let asked = 0;
let lastKey = "";
const listeners = new Set<() => void>();

function set(next: CreditState) {
  state = next;
  listeners.forEach((listener) => listener());
}

/** Read the credit for `key`; an empty key clears it. Only the latest answer is kept. */
export function refreshCredit(key: string): void {
  const ask = ++asked;
  lastKey = key.trim();
  if (!lastKey) {
    set(EMPTY);
    return;
  }
  set({ ...state, loading: true, failed: false });
  api
    .credit(lastKey)
    .then((credit) => ask === asked && set({ credit, loading: false, failed: false }))
    .catch(() => ask === asked && set({ credit: null, loading: false, failed: true }));
}

/** Read it again with the key last given, as the top bar's button does. */
export function refreshLastCredit(): void {
  if (lastKey) refreshCredit(lastKey);
}

export function useCredit(): CreditState {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => state,
  );
}

/** What is left: the account's balance, else the key's own limit; `null` when unknown. */
export function remaining(credit: Credit): number | null {
  return credit.balance ?? credit.limit_remaining;
}

export function usd(value: number): string {
  return `$${value < 1 ? value.toFixed(3) : value.toFixed(2)}`;
}
