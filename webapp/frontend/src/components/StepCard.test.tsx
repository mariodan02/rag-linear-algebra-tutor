import { describe, expect, it } from "vitest";
import type { Step } from "../api";
import { flagged, judgedUnsound, refutedBefore } from "./StepCard";

const step = (i: number, outcome: Step["outcome"], is_final = false, judge_is_sound: boolean | null = true) =>
  ({ step_index: i, outcome, is_final, judge_is_sound }) as Step;

describe("a final answer and the steps it rests on", () => {
  it("names the earlier steps SymPy refuted, as the page numbers them", () => {
    const steps = [step(0, "verified"), step(1, "refuted"), step(2, null, true)];
    expect(refutedBefore(steps, steps[2])).toEqual([2]);
  });

  it("names none for a step that is not the final one, or a clean derivation", () => {
    const steps = [step(0, "refuted"), step(1, "verified"), step(2, "abstained", true)];
    expect(refutedBefore(steps, steps[1])).toEqual([]);
    expect(refutedBefore([step(0, "verified"), step(1, null, true)], step(1, null, true))).toEqual([]);
  });
});

describe("what the judge found, said beside SymPy and never folded into it", () => {
  it("names the steps the judge found unsound, the final one included", () => {
    const steps = [step(0, null), step(1, null, false, false), step(2, null, true, false)];
    expect(judgedUnsound(steps, steps[2])).toEqual([2, 3]);
    expect(judgedUnsound(steps, steps[1])).toEqual([]);
  });

  it("an undecided judgement is not a flag; a refutation or an unsound step is", () => {
    expect(flagged([step(0, "verified"), step(1, "abstained", true, null)])).toBe(false);
    expect(flagged([step(0, "refuted")])).toBe(true);
    expect(flagged([step(0, "verified", true, false)])).toBe(true);
  });
});
