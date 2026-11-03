import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { StepText } from "./MathText";

const LIST =
  "Calcoliamo la matrice degli algebrici complementari C: C11 = (-1)*(-2) - 0*1 = 2, C12 = -(h*(-2) - 0*1) = 2h, " +
  "C13 = h*1 - (-1)*1 = h + 1; C21 = -(3*(-2) - (-h)*1) = 6 - h, C22 = (-2h)*(-2) - (-h)*1 = 5h.";

describe("a step on screen", () => {
  it("puts each formula of a long list on its own line", () => {
    const { container } = render(<StepText text={LIST} />);
    expect(container.querySelectorAll(".katex").length).toBe(5);
    // After "C:" and after each of the four separators between the five formulas.
    expect(container.querySelectorAll("br").length).toBe(5);
    expect(container.textContent).toContain("Calcoliamo la matrice");
  });

  it("leaves a short step on one line", () => {
    const { container } = render(<StepText text="Quindi det(A) = 2, rank(A) = 3, e dim ker A = 0." />);
    expect(container.querySelectorAll("br").length).toBe(0);
  });
});
