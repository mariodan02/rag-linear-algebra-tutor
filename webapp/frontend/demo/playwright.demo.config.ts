import { defineConfig } from "@playwright/test";

/**
 * Demo videos of the solver, recorded by driving the page: one `.webm` per
 * scenario under ~/Documenti/demo-solver/ (or $DEMO_OUT). DEMO_URL points it at
 * the page demo.sh serves instead of Vite. The live scenarios need the models on
 * the cluster and the tunnel open; each waits for them and skips otherwise.
 *
 *   npx playwright test -c demo/playwright.demo.config.ts [-g <scenario>]
 */
export default defineConfig({
  testDir: ".",
  outputDir: process.env.DEMO_OUT ?? `${process.env.HOME}/Documenti/demo-solver/raw`,
  timeout: 30 * 60_000,
  workers: 1,
  reporter: "line",
  use: {
    baseURL: process.env.DEMO_URL ?? "http://localhost:5173", // Vite may listen on ::1 only
    viewport: { width: 1440, height: 900 },
    video: { mode: "on", size: { width: 1440, height: 900 } },
    launchOptions: { slowMo: 120 },
    actionTimeout: 30_000,
  },
});
