import type { ReactNode } from "react";

export const selectClass =
  "h-10 w-full min-w-0 rounded-lg border border-line bg-surface px-2.5 text-sm text-ink focus:outline-2 focus:outline-accent";

export const textareaClass =
  "w-full min-w-0 rounded-lg border border-line bg-surface px-3 py-2.5 text-[15px] leading-relaxed text-ink placeholder:text-faint focus:outline-2 focus:outline-accent disabled:opacity-60";

export function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="flex min-w-0 flex-1 flex-col gap-1.5">
      <span className="eyebrow">{label}</span>
      {children}
    </label>
  );
}

/** Two or three mutually exclusive choices, drawn as one pill with a sliding selection. */
export function Segmented<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: { value: T; label: string; hint?: string }[];
  onChange: (value: T) => void;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex flex-wrap gap-1 rounded-xl bg-page p-1 ring-1 ring-line">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          title={o.hint}
          onClick={() => onChange(o.value)}
          className={`rounded-lg px-3.5 py-1.5 text-sm font-medium transition ${
            value === o.value ? "bg-surface text-accent shadow-sm ring-1 ring-line" : "text-muted hover:text-ink"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
