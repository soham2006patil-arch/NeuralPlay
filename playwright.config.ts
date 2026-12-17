import { defineConfig } from "@playwright/test";
const prod = process.env.TEST_BUILD === "1";
const url = prod ? "http://127.0.0.1:4173" : "http://127.0.0.1:5173";
export default defineConfig({
  testDir: "./e2e",
  timeout: 45000,
  workers: 2,
  fullyParallel: true,
  use: {
    baseURL: url,
    channel: process.env.CHROME_CHANNEL || "chrome",
    reducedMotion: "reduce",
  },
  webServer: {
    command: "npm run " + (prod ? "preview" : "dev") + " -- --host 127.0.0.1",
    url,
    reuseExistingServer: true,
  },
});
