import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./tests/e2e",
  testMatch: "**/*.spec.mjs",
  globalSetup: "./tests/e2e/global-setup.mjs",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 60_000,
  expect: {
    timeout: 10_000,
  },
  reporter: [["list"]],
  outputDir: "test-results",
  use: {
    viewport: { width: 1440, height: 1000 },
    colorScheme: "dark",
    locale: "en-US",
    timezoneId: "UTC",
    serviceWorkers: "block",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    video: "off",
  },
  projects: [
    {
      name: "frontend-1.48.7",
      use: {
        baseURL: "http://127.0.0.1:8214",
      },
      metadata: {
        frontendVersion: "1.48.7",
        capabilityTier: "baseline",
      },
    },
    {
      name: "frontend-1.50.3",
      use: {
        baseURL: "http://127.0.0.1:8216",
      },
      metadata: {
        frontendVersion: "1.50.3",
        capabilityTier: "current",
      },
    },
  ],
});
