import { defineConfig } from "@playwright/test";

/**
 * The end-to-end tour runs against the real API over the real `results/` and
 * the course's exercises, so it runs where those are: the author's machine,
 * not CI. Screenshots land in `screenshots/`, which git ignores, because they
 * show the book's text.
 */
export default defineConfig({
  testDir: "e2e",
  timeout: 60_000,
  use: { baseURL: "http://127.0.0.1:5173", viewport: { width: 1440, height: 1000 } },
  webServer: [
    {
      command: ".venv/bin/python -m uvicorn --factory linalg_solver.api:serve --host 127.0.0.1 --port 8765",
      cwd: "../..",
      url: "http://127.0.0.1:8765/api/status",
      reuseExistingServer: true,
    },
    {
      command: "npx vite --host 127.0.0.1 --port 5173 --strictPort",
      url: "http://127.0.0.1:5173",
      reuseExistingServer: true,
    },
  ],
});
