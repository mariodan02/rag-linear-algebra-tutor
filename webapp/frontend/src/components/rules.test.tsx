/**
 * The rules the page may not break, each pinned where it is drawn.
 *
 * Two instruments, never merged; five CAS states kept apart, ABSTAINED neutral;
 * the worst outcome governs (computed by the backend, shown as sent); every
 * count with its denominator; a detail the model never saw labelled as such.
 */
import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { JudgeSummary, Step, SympySummary } from "../api";
import { I18nProvider, type Lang } from "../i18n";
import { StepCard, prettyClaim } from "./StepCard";
import { JudgePanel, SympyPanel } from "./Summaries";
import { CasPill, JudgeChip } from "./Verdicts";

const wrap = (node: React.ReactNode, lang: Lang = "it") => render(<I18nProvider initial={lang}>{node}</I18nProvider>);

function step(overrides: Partial<Step> = {}): Step {
  return {
    step_index: 0,
    statement: "det(A) = -2",
    is_final: false,
    claims: [],
    outcome: null,
    measured_after: false,
    judged: true,
    judge_is_sound: true,
    judge_rationale: "",
    ...overrides,
  };
}

const refuted = {
  claim_id: "c0",
  kind: "rank",
  expression: '{"kind":"rank","matrix":[["1","2"],["3","4"]],"integer":1}',
  outcome: "refuted" as const,
  abstention_reason: "",
  detail: "the rank is 2",
  detail_withheld_from_model: true,
};

describe("the CAS pill", () => {
  it("keeps ABSTAINED neutral and names its reason", () => {
    wrap(<CasPill outcome="abstained" reasons={["timeout"]} />);
    const pill = screen.getByTestId("cas-pill");
    expect(pill).toHaveAttribute("data-outcome", "abstained");
    expect(pill.className).not.toMatch(/verified|refuted/);
    expect(pill).toHaveTextContent("Non deciso");
    expect(pill).toHaveTextContent("tempo scaduto");
  });

  it("shows a step with no claim as a fifth state, not as unverified", () => {
    wrap(<CasPill outcome={null} />);
    const pill = screen.getByTestId("cas-pill");
    expect(pill).toHaveAttribute("data-outcome", "none");
    expect(pill).toHaveTextContent("Nessuna asserzione");
  });

  it.each(["verified", "refuted", "abstained", "error"] as const)("draws %s in its own colour", (o) => {
    wrap(<CasPill outcome={o} />);
    expect(screen.getByTestId("cas-pill").className).toContain(`text-${o}`);
  });
});

describe("the judge chip", () => {
  it("tells undecided from unsound", () => {
    wrap(
      <>
        <JudgeChip judged sound={null} />
        <JudgeChip judged sound={false} />
      </>,
    );
    const [undecided, unsound] = screen.getAllByTestId("judge-chip");
    expect(undecided).toHaveTextContent("non si è pronunciato");
    expect(unsound).toHaveTextContent("Non corretto");
  });
});

describe("a step", () => {
  it("carries both readings and a number no verdict colours", () => {
    const { container: a } = wrap(<StepCard step={step({ outcome: "refuted", claims: [refuted], judge_is_sound: true })} />);
    const circleA = a.querySelector("[aria-label='1']")?.className;
    const { container: b } = wrap(<StepCard step={step({ outcome: "verified", judge_is_sound: false })} />);
    const circleB = b.querySelector("[aria-label='1']")?.className;
    expect(circleA).toBe(circleB);
    const first = within(a);
    expect(first.getByTestId("cas-pill")).toHaveAttribute("data-outcome", "refuted");
    expect(first.getByTestId("judge-chip")).toHaveAttribute("data-sound", "true");
  });

  it("labels a detail the model never saw", async () => {
    const { container } = wrap(<StepCard step={step({ outcome: "refuted", claims: [refuted] })} />);
    within(container).getByRole("button").click();
    const box = await within(container).findByTestId("withheld");
    expect(box).toHaveTextContent("il modello non ha visto");
    expect(box).toHaveTextContent("the rank is 2");
  });

  it("shows a detail the model did see without that label", async () => {
    const seen = { ...refuted, detail_withheld_from_model: false };
    const { container } = wrap(<StepCard step={step({ outcome: "refuted", claims: [seen] })} />);
    within(container).getByRole("button").click();
    await within(container).findByText("the rank is 2");
    expect(within(container).queryByTestId("withheld")).toBeNull();
  });
});

describe("the two summaries", () => {
  const sympy: SympySummary = {
    n_steps: 14,
    steps_with_claims: 11,
    steps_decided: 5,
    steps_by_outcome: { verified: 5, refuted: 0, abstained: 6, error: 0 },
    n_claims: 11,
    derivation: "abstained",
    answer: "abstained",
  };
  const judge: JudgeSummary = {
    judged: true,
    overall_is_sound: true,
    n_steps: 14,
    sound: 14,
    unsound: 0,
    undecided: 0,
    rationale: "",
  };

  it("give every count its denominator and no percentage", () => {
    wrap(
      <>
        <SympyPanel s={sympy} />
        <JudgePanel j={judge} />
      </>,
    );
    const cas = screen.getByTestId("sympy-panel");
    expect(cas).toHaveTextContent("da 11 passi su 14");
    expect(cas).toHaveTextContent("deciso 5 su 14");
    expect(screen.getByTestId("judge-panel")).toHaveTextContent("Sui 14 passi");
    expect(document.body.textContent).not.toMatch(/%/);
  });

  it("show the governing outcome as sent: verified and abstained is abstained", () => {
    wrap(<SympyPanel s={sympy} />);
    const governing = within(screen.getByTestId("sympy-panel")).getAllByTestId("cas-pill");
    expect(governing[governing.length - 1]).toHaveAttribute("data-outcome", "abstained");
  });

  it("speak English when asked", () => {
    wrap(<SympyPanel s={sympy} />, "en");
    expect(screen.getByTestId("sympy-panel")).toHaveTextContent("decided 5 of 14");
  });
});

describe("a claim on screen", () => {
  it("reads a matrix row by row", () => {
    const shown = prettyClaim(refuted.expression);
    expect(shown).toContain('["1", "2"]');
    expect(shown).toContain('["3", "4"]');
  });

  it("shows what is not JSON as it came", () => {
    expect(prettyClaim("not json")).toBe("not json");
  });
});
