import { Moon, Play, Radio, Sigma, Sun, Wallet } from "lucide-react";
import type { Status } from "../api";
import { refreshLastCredit, remaining, usd, useCredit } from "../credit";
import { useI18n, type Lang } from "../i18n";
import { useTheme } from "../theme";

export type Tab = "solver" | "runs";
export const TABS: Tab[] = ["solver", "runs"];

interface Props {
  tab: Tab;
  onTab: (tab: Tab) => void;
  status: Status | null;
}

export function TopBar({ tab, onTab, status }: Props) {
  const { t, lang, setLang } = useI18n();
  const { theme, setTheme } = useTheme();
  const { credit, loading, failed } = useCredit();
  const left = credit ? remaining(credit) : null;
  const details = credit
    ? [
        ...(credit.balance !== null ? [t.creditBalance(usd(credit.balance))] : []),
        ...(credit.limit !== null && credit.limit_remaining !== null ? [t.creditLimit(usd(credit.limit_remaining), usd(credit.limit))] : []),
        ...(credit.usage !== null ? [t.creditUsage(usd(credit.usage), usd(credit.usage_daily ?? 0))] : []),
      ]
    : [];
  return (
    <header className="sticky top-0 z-20 border-b border-line bg-surface/85 backdrop-blur">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-6 gap-y-3 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-2.5">
          <span className="grid h-9 w-9 place-items-center rounded-xl bg-accent text-page shadow-sm">
            <Sigma size={18} strokeWidth={2.5} aria-hidden />
          </span>
          <span className="text-[15px] font-semibold tracking-tight">{t.appName}</span>
        </div>

        <nav aria-label={t.sections}>
          <ul className="flex gap-1 rounded-full bg-page p-1">
            {TABS.map((name) => (
              <li key={name}>
                <button
                  type="button"
                  onClick={() => onTab(name)}
                  aria-current={tab === name ? "page" : undefined}
                  className={`whitespace-nowrap rounded-full px-3.5 py-1.5 text-sm font-medium transition ${
                    tab === name ? "bg-surface text-accent shadow-sm ring-1 ring-line" : "text-muted hover:text-ink"
                  }`}
                >
                  {t.tabs[name]}
                </button>
              </li>
            ))}
          </ul>
        </nav>

        <div className="ml-auto flex items-center gap-2">
          {(credit || loading || failed) && (
            <button
              type="button"
              data-testid="credit"
              onClick={refreshLastCredit}
              aria-label={t.credit}
              title={failed ? t.creditFailedHint : t.creditDetails(details)}
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-semibold tabular-nums ${
                failed ? "border-refuted/40 text-refuted" : left !== null && left < 1 ? "border-abstained/40 text-abstained" : "border-line text-muted hover:text-ink"
              }`}
            >
              <Wallet size={12} aria-hidden />
              {failed
                ? t.creditFailed
                : loading && !credit
                  ? t.creditChecking
                  : left !== null
                    ? t.creditLeft(usd(left))
                    : credit?.usage !== null && credit?.usage !== undefined
                      ? t.creditSpent(usd(credit.usage))
                      : t.credit}
            </button>
          )}
          {status && (
            <span
              title={status.mode === "replay" ? t.replayHint : status.model?.model_id}
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold ${
                status.mode === "live" ? "bg-verified-soft text-verified" : "bg-accent-soft text-accent"
              }`}
            >
              {status.mode === "live" ? <Radio size={12} aria-hidden /> : <Play size={12} aria-hidden />}
              {status.mode === "live" ? t.liveBadge : t.replayBadge}
            </span>
          )}
          <button
            type="button"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            aria-label={`${t.theme}: ${theme === "dark" ? t.dark : t.light}`}
            title={theme === "dark" ? t.light : t.dark}
            className="grid h-7 w-7 place-items-center rounded-full border border-line text-muted hover:text-ink"
          >
            {theme === "dark" ? <Sun size={14} aria-hidden /> : <Moon size={14} aria-hidden />}
          </button>
          <div role="group" aria-label={t.language} className="flex rounded-full border border-line p-0.5 text-xs font-semibold">
            {(["it", "en"] as Lang[]).map((l) => (
              <button
                key={l}
                type="button"
                onClick={() => setLang(l)}
                aria-pressed={lang === l}
                className={`rounded-full px-2 py-0.5 uppercase ${lang === l ? "bg-ink text-page" : "text-muted"}`}
              >
                {l}
              </button>
            ))}
          </div>
        </div>
      </div>
    </header>
  );
}
