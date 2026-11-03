/**
 * The solver in replay, driven in a browser over recorded runs.
 *
 * Needs `results/` with a reportable run of the app's arm and the course's
 * exercise texts: it skips where the API has no replay run. Every assertion is
 * a rule the page may not break, checked on real data rather than on fixtures.
 */
import { expect, test, type Page } from "@playwright/test";

const SHOTS = "screenshots";
const ITEM = "gal-p002-c";

async function solve(page: Page, item = ITEM) {
  const status = await (await page.request.get("/api/status")).json();
  test.skip(!status.replay_run, "no reportable run of the app's arm on this machine");
  // Live, "Solve" asks the model and takes minutes: these scenes read recorded runs.
  test.skip(status.mode === "live", "the page is live (tunnel open): close it to run the replay tour");
  // A starting point, not a reset: a reload must find the reader's own choice.
  await page.addInitScript(() => {
    if (!localStorage.getItem("linalg-solver-lang")) localStorage.setItem("linalg-solver-lang", "it");
    if (!localStorage.getItem("linalg-solver-theme")) localStorage.setItem("linalg-solver-theme", "light");
  });
  await page.goto("/#/solver");
  await page.getByLabel("Esercizio", { exact: true }).last().selectOption(item);
  await expect(page.getByTestId("statement")).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/solver-form.png` });
  await page.getByRole("button", { name: "Risolvi" }).last().click();
  await expect(page.getByTestId("results")).toBeVisible();
}

test("solve shows problem, solution and a two-line validation, never one score", async ({ page }) => {
  await solve(page);
  const steps = page.getByTestId("solution").getByTestId("step");
  const n = await steps.count();
  expect(n).toBeGreaterThan(0);
  for (let i = 0; i < n; i++) {
    await expect(steps.nth(i).getByTestId("cas-pill")).toHaveCount(1);
    await expect(steps.nth(i).getByTestId("judge-chip")).toHaveCount(1);
  }
  await expect(page.getByTestId("sympy-panel")).toContainText(/su \d+/);
  await expect(page.getByTestId("judge-panel")).toContainText(/Sui \d+ passi/);
  expect(await page.locator("main").innerText()).not.toMatch(/\d\s?%/);
  await page.screenshot({ path: `${SHOTS}/solver-results.png`, fullPage: true });
});

test("the same exercise, solved by another model, with its configuration named", async ({ page }) => {
  const sources = await (await page.request.get("/api/solutions")).json();
  test.skip(sources.length < 2, "one source only on this machine");
  await solve(page);
  const pills = page.getByTestId("sources").getByRole("radio");
  await expect(pills.first()).toHaveAttribute("aria-checked", "true");
  const before = await page.getByTestId("solution").innerText();
  await pills.nth(1).click();
  await expect(pills.nth(1)).toHaveAttribute("aria-checked", "true");
  await expect(page.getByTestId("solution")).not.toHaveText(before);
  await expect(page.getByTestId("sympy-panel")).toContainText(/su \d+/);
  await page.getByTestId("results").screenshot({ path: `${SHOTS}/solver-models.png` });
});

test("the theorems come from the book, cited", async ({ page }) => {
  await solve(page);
  await page.getByTestId("theorems").getByRole("button").click();
  const first = page.getByTestId("book-result").first();
  await expect(first).toContainText("La prova scritta di geometria");
  await expect(first.locator(".katex-error")).toHaveCount(0);
  await page.getByTestId("theorems").screenshot({ path: `${SHOTS}/solver-theorems.png` });
});

test("how it got there opens every attempt of the loop", async ({ page }) => {
  await solve(page);
  await page.getByTestId("how").getByRole("button").first().click();
  await expect(page.getByTestId("how").getByRole("tab").first()).toBeVisible();
  await page.getByTestId("how").screenshot({ path: `${SHOTS}/solver-how.png` });
});

test("without a model, writing your own or checking says so and runs nothing", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("linalg-solver-lang", "it"));
  await page.goto("/#/solver");
  await page.getByRole("radio", { name: "Controlla" }).click();
  await expect(page.getByTestId("needs-model")).toBeVisible();
  await expect(page.getByRole("button", { name: "Controlla", exact: true }).last()).toBeDisabled();
  await page.getByRole("radio", { name: "Risolvi" }).click();
  await page.getByRole("radio", { name: "Scrivilo tu" }).click();
  await expect(page.getByTestId("stratum-badge")).toContainText("Senza strato");
  await expect(page.getByTestId("needs-model")).toBeVisible();
});

test("writing your own starts from an example, and another is one click away", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("linalg-solver-lang", "it"));
  await page.goto("/#/solver");
  await page.getByRole("radio", { name: "Scrivilo tu" }).click();
  const box = page.getByTestId("own-problem");
  const first = await box.inputValue();
  expect(first.trim()).not.toBe("");
  await page.getByRole("button", { name: "Un altro esempio" }).click();
  await expect(box).not.toHaveValue(first);
  await page.getByTestId("form").screenshot({ path: `${SHOTS}/solver-own.png` });
});

test("check starts from a solution with a deliberate error", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("linalg-solver-lang", "it"));
  await page.goto("/#/solver");
  await page.getByRole("radio", { name: "Controlla" }).click();
  await expect(page.getByTestId("own-problem")).not.toHaveValue("");
  const solution = page.getByTestId("own-solution");
  const first = await solution.inputValue();
  expect(first.split("\n").length).toBeGreaterThan(1);
  await expect(page.getByText("errore voluto")).toBeVisible();
  await page.getByRole("button", { name: "Un altro esempio" }).click();
  await expect(solution).not.toHaveValue(first);
  await page.getByTestId("form").screenshot({ path: `${SHOTS}/solver-check.png` });
});

test("the dark theme is one click away and remembered", async ({ page }) => {
  await solve(page);
  await page.getByRole("button", { name: /Tema/ }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.screenshot({ path: `${SHOTS}/solver-dark.png` });
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
});

test("the Runs tab labels a refutation the model never saw, in both languages", async ({ page }) => {
  const runs: { key: string; shape: string; reportable: boolean }[] = await (await page.request.get("/api/runs")).json();
  const rq2 = runs.find((r) => r.shape === "rq2" && r.reportable);
  test.skip(!rq2, "no reportable RQ2 run");
  const ids: string[] = await (await page.request.get(`/api/runs/${rq2!.key}/items`)).json();
  let found: string | null = null;
  for (const id of ids.slice(0, 150)) {
    const item = await (await page.request.get(`/api/runs/${rq2!.key}/items/${id}`)).json();
    const first = item.record.attempts[0];
    const withheld = first?.steps.some((s: { claims: { detail: string; detail_withheld_from_model: boolean }[] }) =>
      s.claims.some((c) => c.detail_withheld_from_model && c.detail),
    );
    if (item.record.attempts.length > 1 && withheld) {
      found = id;
      break;
    }
  }
  test.skip(found === null, "no repaired refutation in the first items");
  await page.addInitScript(() => localStorage.setItem("linalg-solver-lang", "it"));
  await page.goto(`/#/runs?run=${rq2!.key}&item=${found}`);
  await page.getByRole("tab").first().click();
  const step = page.getByTestId("step").filter({ has: page.locator('[data-testid="cas-pill"][data-outcome="refuted"]') }).first();
  await expect(step).toBeVisible();
  await step.getByRole("button").click();
  await expect(step.getByTestId("withheld")).toContainText("il modello non ha visto");
  await page.getByRole("button", { name: "en", exact: true }).click();
  await expect(step.getByTestId("withheld")).toContainText("the model never saw");
  await page.screenshot({ path: `${SHOTS}/runs-en.png` });
});

test("the solver fits a phone without scrolling sideways", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await solve(page);
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  await page.screenshot({ path: `${SHOTS}/solver-mobile.png` });
});

test("two methods, each with its own steps, and whether their answers agree", async ({ page }) => {
  // The page in live mode with a scripted answer: two methods built from a
  // recorded item, so the block is checked without a model or the cluster.
  const recorded = await page.request.get(`/api/replay/${ITEM}`);
  test.skip(!recorded.ok(), "no reportable run of the app's arm on this machine");
  const { record } = await recorded.json();
  const second = { ...record, attempts: [{ ...record.attempts.at(-1), steps: record.attempts.at(-1).steps.slice(0, 2) }] };
  const result = {
    record,
    methods: [
      { title: "Riduzione a scalini e Rouché-Capelli", record },
      { title: "Determinante, Cramer e minori orlati", record: second },
    ],
    declined: false,
    method_failure: null,
    comparison: { outcome: "disagree", against_first: [] },
  };
  await page.route("**/api/status", async (route) => {
    const status = await (await route.fetch()).json();
    await route.fulfill({ json: { ...status, mode: "live", access_required: false } });
  });
  await page.route("**/api/live/warm", (route) => route.fulfill({ json: { state: "ready", reason: null } }));
  await page.route("**/api/live", (route) => route.fulfill({ json: { state: "ready", reason: null } }));
  await page.route("**/api/live/solve", (route) =>
    route.fulfill({
      headers: { "Content-Type": "text/event-stream" },
      body: `event: result\ndata: ${JSON.stringify({ ...result, problem: "p", exercise: null })}\n\n`,
    }),
  );
  await page.addInitScript(() => localStorage.setItem("linalg-solver-lang", "it"));
  await page.goto("/#/solver");
  await page.getByLabel("Esercizio", { exact: true }).last().selectOption(ITEM);
  await page.getByRole("button", { name: "Risolvi" }).last().click();
  const methods = page.getByTestId("methods");
  await expect(methods.getByRole("tab")).toHaveCount(2);
  await expect(page.getByTestId("agreement")).toContainText("NON concordano");
  const all = record.attempts.at(-1).steps.length;
  await expect(page.getByTestId("solution").getByTestId("step")).toHaveCount(all);
  await methods.getByRole("tab", { name: /Metodo 2/ }).click();
  await expect(page.getByTestId("solution").getByTestId("step")).toHaveCount(2);
  await methods.screenshot({ path: `${SHOTS}/solver-methods.png` });
});

/**
 * The page live with a question that runs until it is stopped: `/api/live/solve`
 * is a stream left open in the page itself (a routed reply arrives whole), and
 * `/api/live/cancel` closes it as the node would, after the call under way.
 */
async function openQuestion(page: Page, answerCancel: boolean) {
  await page.route("**/api/status", async (route) => {
    const status = await (await route.fetch()).json();
    await route.fulfill({ json: { ...status, mode: "live", access_required: false } });
  });
  await page.route("**/api/live/warm", (route) => route.fulfill({ json: { state: "ready", reason: null } }));
  await page.route("**/api/live", (route) => route.fulfill({ json: { state: "ready", reason: null } }));
  await page.addInitScript((answer: boolean) => {
    const real = window.fetch.bind(window);
    const encode = (name: string, data: unknown) => new TextEncoder().encode(`event: ${name}\ndata: ${JSON.stringify(data)}\n\n`);
    let close: () => void = () => undefined;
    window.fetch = async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/live/solve")) {
        const body = new ReadableStream({
          start(stream) {
            stream.enqueue(encode("job", { id: "the-job" }));
            stream.enqueue(encode("call", { number: 1, phase: "write", seconds: null, error: null }));
            close = () => {
              stream.enqueue(encode("cancelled", { message: "stopped by the reader" }));
              stream.close();
            };
          },
        });
        return new Response(body, { headers: { "Content-Type": "text/event-stream" } });
      }
      if (url.endsWith("/api/live/cancel")) {
        const seen = window as unknown as { stopped: string; keepalive: boolean };
        seen.stopped = JSON.parse(String(init?.body)).job;
        seen.keepalive = Boolean(init?.keepalive);
        if (answer) window.setTimeout(close, 500);
        return new Response(JSON.stringify({ cancelled: true }), { headers: { "Content-Type": "application/json" } });
      }
      return real(input, init);
    };
  }, answerCancel);
  await page.goto("/#/solver");
  await page.getByRole("button", { name: "Solve" }).last().click();
  await expect(page.getByTestId("call-feed")).toBeVisible();
}

test("a running question can be stopped, and the page says when it has stopped", async ({ page }) => {
  await openQuestion(page, true);
  await page.getByTestId("stop").click();
  await expect(page.getByTestId("call-feed")).toContainText("Stopping");
  await expect(page.getByTestId("stopped")).toContainText("Stopped");
  await expect(page.getByTestId("call-feed")).toHaveCount(0);
  expect(await page.evaluate(() => (window as unknown as { stopped: string }).stopped)).toBe("the-job");
  await expect(page.getByRole("button", { name: "Solve" }).last()).toBeEnabled();
});

test("closing the page, or leaving the solver, stops the question it was waiting for", async ({ page }) => {
  // The page's own half: on `pagehide` it sends the stop with `keepalive`, which
  // the browser delivers after the page is gone (a closed page cannot be watched).
  const seen = () =>
    page.evaluate(() => {
      const w = window as unknown as { stopped?: string; keepalive?: boolean };
      return [w.stopped ?? null, w.keepalive ?? null];
    });
  await openQuestion(page, false);
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent("pagehide")));
  expect(await seen()).toEqual(["the-job", true]);
  await page.reload();
  await page.getByRole("button", { name: "Solve" }).last().click();
  await expect(page.getByTestId("call-feed")).toBeVisible();
  await page.evaluate(() => (window.location.hash = "#/runs"));
  await expect.poll(seen).toEqual(["the-job", true]);
});

test("too long an exercise is said before it can be sent", async ({ page }) => {
  await page.route("**/api/status", async (route) => {
    const status = await (await route.fetch()).json();
    await route.fulfill({ json: { ...status, mode: "live", access_required: false } });
  });
  await page.route("**/api/live/warm", (route) => route.fulfill({ json: { state: "ready", reason: null } }));
  await page.route("**/api/live", (route) => route.fulfill({ json: { state: "ready", reason: null } }));
  await page.goto("/#/solver");
  await page.getByRole("radio", { name: "Write your own" }).click();
  await page.getByTestId("own-problem").fill("x".repeat(3500));
  await expect(page.getByTestId("length")).toContainText("3,500 / 4,000");
  await expect(page.getByRole("button", { name: "Solve" }).last()).toBeEnabled();
  await page.getByTestId("own-problem").fill("x".repeat(4001));
  await expect(page.getByTestId("length")).toContainText("limit is 4,000");
  await expect(page.getByRole("button", { name: "Solve" }).last()).toBeDisabled();
});

test("practice: one step at a time, each sent with the state the last one returned", async ({ page }) => {
  // A scripted node: each step comes back as one more checked step, and the
  // state it returns is what the page must send with the next one.
  const recorded = await page.request.get(`/api/replay/${ITEM}`);
  test.skip(!recorded.ok(), "no reportable run of the app's arm on this machine");
  const { record } = await recorded.json();
  const attempt = record.attempts.at(-1);
  const template = attempt.steps[0];
  const sentStates: unknown[] = [];
  await page.route("**/api/status", async (route) => {
    const status = await (await route.fetch()).json();
    await route.fulfill({ json: { ...status, mode: "live", access_required: false } });
  });
  await page.route("**/api/live/warm", (route) => route.fulfill({ json: { state: "ready", reason: null } }));
  await page.route("**/api/live", (route) => route.fulfill({ json: { state: "ready", reason: null } }));
  await page.route("**/api/live/practice", (route) => {
    const body = route.request().postDataJSON();
    sentStates.push(body.state);
    const before = (body.state?.steps ?? []) as unknown[];
    const steps = [...before, { ...template, step_index: before.length, statement: body.step }];
    const shown = { record: { ...record, attempts: [{ ...attempt, steps }] }, problem: "p", exercise: null, state: { steps } };
    return route.fulfill({ headers: { "Content-Type": "text/event-stream" }, body: `event: result\ndata: ${JSON.stringify(shown)}\n\n` });
  });
  await page.goto("/#/solver");
  await page.getByRole("radio", { name: "Practice" }).click();
  await expect(page.getByTestId("statement")).toBeVisible(); // the exercise is chosen
  const steps = page.getByTestId("solution").getByTestId("step");
  await page.getByTestId("next-step").fill("det(A) = -2");
  await expect(page.getByRole("button", { name: "Check this step" })).toBeEnabled(); // the solver is ready
  await page.getByTestId("next-step").press("Enter");
  await expect(steps).toHaveCount(1);
  await expect(page.getByTestId("next-step")).toHaveValue("");
  await expect(page.getByText("Step 2", { exact: true })).toBeVisible();
  await page.getByTestId("next-step").fill("so rank(A) = 2");
  await page.getByRole("button", { name: "Check this step" }).click();
  await expect(steps).toHaveCount(2);
  expect(sentStates[0]).toBeNull();
  expect((sentStates[1] as { steps: unknown[] }).steps).toHaveLength(1);
  await page.getByTestId("practice").screenshot({ path: `${SHOTS}/solver-practice.png` });
  await page.getByTestId("undo-step").click();
  await expect(steps).toHaveCount(1);
  await page.getByTestId("start-over").click();
  await expect(steps).toHaveCount(0);
  await expect(page.getByText("Step 1", { exact: true })).toBeVisible();
});
