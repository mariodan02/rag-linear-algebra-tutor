/**
 * Four scenes for the professors: an exercise solved by Nemotron by two methods,
 * the same exercise by Qwen3 and by Llama, "Check" on a solution with a
 * deliberate error, and the Runs tab. Paced for a viewer: pauses after each
 * action, scrolling a few lines at a time.
 */
import { expect, test, type Page } from "@playwright/test";

const EXERCISE = "gal-p001-a"; // invertibility of A depending on k: determinant, or rank
const LIVE_WAIT = 25 * 60_000;

const pause = (page: Page, ms = 1200) => page.waitForTimeout(ms);

async function scrollThrough(page: Page, steps = 12, by = 220) {
  // Slow enough to read a step as it passes.
  for (let i = 0; i < steps; i++) {
    await page.mouse.wheel(0, by);
    await pause(page, 900);
  }
}

async function start(page: Page) {
  await page.addInitScript(() => {
    localStorage.setItem("linalg-solver-lang", "en");
    localStorage.setItem("linalg-solver-theme", "light");
  });
}

async function liveOrSkip(page: Page, model?: string) {
  const status = await (await page.request.get("/api/status")).json();
  test.skip(status.mode !== "live", "the models are not connected: open the tunnel first");
  if (model) test.skip(!status.cluster_models?.[model], `${model} is not running on the cluster`);
}

async function solveLive(page: Page, writer: string | null) {
  await page.goto("/#/solver");
  await pause(page, 2000);
  await page.getByLabel("Exercise", { exact: true }).last().selectOption(EXERCISE);
  await pause(page, 2500);
  if (writer) {
    await page.getByRole("radio", { name: writer }).click();
    await pause(page);
  }
  const solve = page.getByRole("button", { name: "Solve" }).last();
  await expect(solve).toBeEnabled({ timeout: 10 * 60_000 }); // the solver builds once
  await solve.click();
  await expect(page.getByTestId("call-feed")).toBeVisible();
  await page.getByTestId("call-feed").scrollIntoViewIfNeeded();
  await expect(page.getByTestId("results")).toBeVisible({ timeout: LIVE_WAIT });
  await pause(page, 1500);
}

async function tourResults(page: Page) {
  const methods = page.getByTestId("methods");
  if (await methods.count()) {
    await methods.scrollIntoViewIfNeeded();
    await pause(page, 4000);
    await scrollThrough(page, 9);
    const tabs = methods.getByRole("tab");
    for (let i = 1; i < (await tabs.count()); i++) {
      await methods.scrollIntoViewIfNeeded();
      await pause(page);
      await tabs.nth(i).click();
      await pause(page, 2500);
      await scrollThrough(page, 9);
    }
  } else {
    await page.getByTestId("solution").scrollIntoViewIfNeeded();
    await scrollThrough(page, 10);
  }
  // One step opened: the claim SymPy read and the judge's words.
  const step = page.getByTestId("solution").getByTestId("step").first();
  await step.scrollIntoViewIfNeeded();
  await step.getByRole("button").first().click();
  await pause(page, 3000);
  await page.getByTestId("sympy-panel").scrollIntoViewIfNeeded();
  await pause(page, 4000);
}

test("1 nemotron methods", async ({ page }) => {
  await start(page);
  await liveOrSkip(page);
  await solveLive(page, null);
  await tourResults(page);
});

test("2 qwen3", async ({ page }) => {
  await start(page);
  await liveOrSkip(page, "qwen3");
  await solveLive(page, "Qwen3 235B (cluster)");
  await tourResults(page);
});

test("3 llama", async ({ page }) => {
  await start(page);
  await liveOrSkip(page, "llama");
  await solveLive(page, "Llama 3.3 70B (cluster)");
  await tourResults(page);
});

test("4 check a solution with an error", async ({ page }) => {
  await start(page);
  await liveOrSkip(page);
  await page.goto("/#/solver");
  await pause(page, 1500);
  await page.getByRole("radio", { name: "Check" }).click(); // fills an exercise and a solution with a deliberate error
  await pause(page, 3000);
  await page.getByTestId("own-solution").scrollIntoViewIfNeeded();
  await pause(page, 3000);
  // The model that reads the student's steps can be chosen; Nemotron, the thesis's own, reads them here.
  const writer = page.getByTestId("writer");
  await writer.scrollIntoViewIfNeeded();
  await writer.getByRole("radio").nth(1).hover();
  await pause(page, 1500);
  await writer.getByRole("radio", { name: "Nemotron (cluster)" }).click();
  await pause(page, 2000);
  const check = page.getByRole("button", { name: "Check", exact: true }).last();
  await expect(check).toBeEnabled({ timeout: 10 * 60_000 });
  await check.click();
  await expect(page.getByTestId("results")).toBeVisible({ timeout: LIVE_WAIT });
  await page.getByTestId("solution").scrollIntoViewIfNeeded();
  await pause(page, 2500);
  // The refuted step, opened: the claim SymPy read and why it is false.
  const refuted = page.getByTestId("step").filter({ has: page.locator('[data-testid="cas-pill"][data-outcome="refuted"]') }).first();
  await refuted.scrollIntoViewIfNeeded();
  await pause(page, 2000);
  await refuted.getByRole("button").first().click();
  await pause(page, 5000);
  // The final answer says it rests on that step.
  const final = page.getByTestId("final-answer");
  await final.scrollIntoViewIfNeeded();
  await page.mouse.wheel(0, 120);
  await pause(page, 5000);
  await page.getByTestId("sympy-panel").scrollIntoViewIfNeeded();
  await pause(page, 4000);
});

test("6 one method on request", async ({ page }) => {
  await start(page);
  await liveOrSkip(page);
  await page.goto("/#/solver");
  await pause(page, 1500);
  await page.getByRole("radio", { name: "Write your own" }).click();
  await pause(page, 1500);
  const box = page.getByTestId("own-problem");
  await box.fill("");
  await box.pressSequentially("Solve the linear system x + 2y = 5, 3x - y = 1 using Cramer's rule.", { delay: 35 });
  await pause(page, 2500); // the tip under the box says how to ask for one method
  await page.getByRole("button", { name: "Solve" }).last().click();
  await expect(page.getByTestId("plan")).toBeVisible({ timeout: 120_000 });
  await page.getByTestId("call-feed").scrollIntoViewIfNeeded();
  await pause(page, 4000);
  await expect(page.getByTestId("results")).toBeVisible({ timeout: LIVE_WAIT });
  await page.getByTestId("solved-with").scrollIntoViewIfNeeded();
  await pause(page, 3000);
  await scrollThrough(page, 9);
  await pause(page, 3000);
});

test("5 runs tab", async ({ page }) => {
  await start(page);
  await page.goto("/#/runs?run=rq2_agentic~rq2_open_qwen3_loop~a10b77a9b271&item=gal-p001-a");
  await expect(page.getByRole("tab").first()).toBeVisible({ timeout: 30_000 });
  await pause(page, 3000);
  await page.getByRole("tab").first().click(); // the first attempt
  await pause(page, 2500);
  await scrollThrough(page, 6);
  await page.getByRole("tab").last().scrollIntoViewIfNeeded();
  await page.getByRole("tab").last().click(); // the attempt the loop returned
  await pause(page, 2500);
  await scrollThrough(page, 8);
  await page.mouse.wheel(0, -100000);
  await pause(page);
  await page.locator("select").first().selectOption({ index: 1 }); // another run
  await pause(page, 3000);
  await scrollThrough(page, 6);
});

test("7 practice", async ({ page }) => {
  // One step at a time: a right step, a wrong one the instruments flag, undone and rewritten.
  await start(page);
  await liveOrSkip(page);
  await page.goto("/#/solver");
  await pause(page, 1500);
  await page.getByRole("radio", { name: "Practice" }).click();
  await pause(page, 2500);
  await page.getByRole("radio", { name: "Write your own" }).click();
  await pause(page, 1000);
  const problem = page.getByTestId("own-problem");
  await problem.fill("");
  await problem.pressSequentially("Let A = [[1, 2], [3, 4]]. Compute det(A) and decide whether A is invertible.", { delay: 35 });
  await pause(page, 1500);
  const box = page.getByTestId("next-step");
  const steps = page.getByTestId("solution").getByTestId("step");
  const write = async (text: string, count: number) => {
    await box.scrollIntoViewIfNeeded();
    await box.pressSequentially(text, { delay: 45 });
    await expect(page.getByRole("button", { name: "Check this step" })).toBeEnabled({ timeout: 10 * 60_000 });
    await pause(page, 1200);
    await box.press("Enter");
    await expect(steps).toHaveCount(count, { timeout: LIVE_WAIT });
    await steps.nth(count - 1).scrollIntoViewIfNeeded();
    await pause(page, 2500);
    await steps.nth(count - 1).getByRole("button").first().click(); // the claim SymPy read, the judge's words
    await pause(page, 5000);
  };
  await write("det(A) = 1*4 - 2*3 = -2", 1);
  await write("det(A) = 4 - 6 = 2, so A is invertible", 2);
  await page.getByTestId("undo-step").scrollIntoViewIfNeeded();
  await pause(page, 1500);
  await page.getByTestId("undo-step").click();
  await pause(page, 2500);
  await write("Since det(A) = -2 is not 0, A is invertible", 2);
  await page.getByTestId("sympy-panel").scrollIntoViewIfNeeded();
  await pause(page, 4000);
});
