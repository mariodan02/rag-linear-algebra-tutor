import { describe, expect, it } from "vitest";
import { EXAMPLES, nextExample } from "./examples";

// The five topic slugs the exercise book's parts carry (`catalog.TOPIC_LABEL`).
const TOPICS = [
  "matrici_e_sistemi_lineari",
  "spazi_vettoriali_ed_euclidei",
  "omomorfismi_e_diagonalizzazione",
  "il_piano_cartesiano_rette_e_coniche",
  "lo_spazio_cartesiano_rette_e_piani",
];

describe("the example pool", () => {
  it("covers every topic of the book, in both languages, with unique ids", () => {
    expect(new Set(EXAMPLES.map((e) => e.id)).size).toBe(EXAMPLES.length);
    expect(new Set(EXAMPLES.map((e) => e.topic))).toEqual(new Set(TOPICS));
    for (const e of EXAMPLES) {
      expect(e.text.it.trim()).not.toBe("");
      expect(e.text.en.trim()).not.toBe("");
    }
  });

  it("gives another example of the same topic, never the one on screen", () => {
    const first = nextExample("omomorfismi_e_diagonalizzazione", null);
    const second = nextExample("omomorfismi_e_diagonalizzazione", first.id);
    expect(first.topic).toBe("omomorfismi_e_diagonalizzazione");
    expect(second.topic).toBe("omomorfismi_e_diagonalizzazione");
    expect(second.id).not.toBe(first.id);
  });

  it("cycles through every example when no topic is chosen", () => {
    const seen = new Set<string>();
    let id: string | null = null;
    for (let i = 0; i < EXAMPLES.length; i++) {
      id = nextExample("", id).id;
      seen.add(id);
    }
    expect(seen.size).toBe(EXAMPLES.length);
  });
});

describe("the check examples", () => {
  it("each has one deliberate error, named by step, in both languages", async () => {
    const { CHECK_EXAMPLES } = await import("./examples");
    for (const e of CHECK_EXAMPLES) {
      expect(e.solution.it.length).toBe(e.solution.en.length);
      expect(e.wrong.length).toBeGreaterThan(0);
      for (const step of e.wrong) {
        expect(step).toBeGreaterThanOrEqual(1);
        expect(step).toBeLessThanOrEqual(e.solution.it.length);
      }
      expect(e.wrong.length).toBeLessThan(e.solution.it.length + 1);
    }
  });
});
