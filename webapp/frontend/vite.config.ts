/// <reference types="vitest/config" />
import { readFileSync } from "node:fs";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The API is `uvicorn --factory linalg_solver.api:serve --port 8765`: locally in
// replay, or on the cluster's GPU node for live, reached through the SSH tunnel
// on the same port (webapp/scripts/tunnel.sh). There the API wants a key; the
// tunnel saves it in a 600 file, and this proxy adds it to every /api request,
// so the key never reaches the page's own code or the browser.
const keyFile = process.env.LINALG_SOLVER_API_KEY_FILE;
const key = keyFile ? readFileSync(keyFile, "utf8").trim() : null;

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      "/api": {
        target: process.env.LINALG_SOLVER_API ?? "http://127.0.0.1:8765",
        headers: key ? { Authorization: `Bearer ${key}` } : {},
      },
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    include: ["src/**/*.test.tsx", "src/**/*.test.ts"],
  },
});
