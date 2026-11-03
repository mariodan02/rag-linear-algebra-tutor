import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Attempt } from "../api";
import { I18nProvider } from "../i18n";
import { AttemptMeta, AttemptTabs } from "./Trajectory";

const one = (stop_reason: string) => [{ index: 0, stop_reason, rewritten_from: null } as unknown as Attempt];

describe("a single attempt", () => {
  it("is the fixed pipeline's when nothing recorded why it stopped", () => {
    render(<I18nProvider initial="en"><AttemptTabs attempts={one("")} index={0} onIndex={() => undefined} /></I18nProvider>);
    expect(screen.getByText(/the solution is not corrected/)).toBeTruthy();
  });

  it("is the loop's own when the loop recorded a stop, never the fixed pipeline's", () => {
    render(<I18nProvider initial="en"><AttemptTabs attempts={one("not_scored")} index={0} onIndex={() => undefined} /></I18nProvider>);
    expect(screen.getByText(/the loop stopped here/)).toBeTruthy();
    expect(screen.queryByText(/fixed pipeline/)).toBeNull();
  });
});

describe("what a search retrieved", () => {
  const searched = (excerpts?: Attempt["excerpts"]) =>
    ({ index: 0, stop_reason: "", rewritten_from: null, reformalised: [], notes: [], queries: ["rango"], context_chunk_ids: ["t:c1"], excerpts }) as unknown as Attempt;

  it("shows each excerpt with its book and heading once opened", () => {
    const excerpt = { chunk_id: "t:c1", book: "Algebra lineare", heading: "Matrici --- Rango", text_md: "Il rango di una matrice" };
    render(<I18nProvider initial="en"><AttemptMeta attempt={searched([excerpt])} /></I18nProvider>);
    fireEvent.click(screen.getByText(/From the book: 1 excerpt retrieved/));
    expect(screen.getByText("Il rango di una matrice")).toBeTruthy();
    expect(screen.getByText(/Algebra lineare, «Matrici › Rango»/)).toBeTruthy();
  });

  it("shows no excerpt section for a recorded run, which names the chunks alone", () => {
    render(<I18nProvider initial="en"><AttemptMeta attempt={searched()} /></I18nProvider>);
    expect(screen.getByText(/1 excerpt read/)).toBeTruthy();
    expect(screen.queryByTestId("excerpts")).toBeNull();
  });
});
