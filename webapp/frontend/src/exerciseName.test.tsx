import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { exerciseName } from "./exerciseName";
import { I18nProvider, useI18n } from "./i18n";

describe("the names a reader sees", () => {
  it("names a course exercise by its number and part", () => {
    expect(exerciseName("gal-p001-a", (n, part) => `Exercise ${n} ${part})`)).toBe("Exercise 1 a)");
    expect(exerciseName("gal-p038-b", (n, part) => `Esercizio ${n} ${part})`)).toBe("Esercizio 38 b)");
  });

  it("shows any other id as it is, never a guessed number", () => {
    expect(exerciseName("umath-17", () => "never")).toBe("umath-17");
  });

  it("opens in English when nobody has chosen a language", () => {
    window.localStorage.removeItem("linalg-solver-lang");
    const Lang = () => <span>{useI18n().lang}</span>;
    render(
      <I18nProvider>
        <Lang />
      </I18nProvider>,
    );
    expect(screen.getByText("en")).toBeTruthy();
  });
});
