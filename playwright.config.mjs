import { defineConfig } from "@playwright/test";

import { hostProjects } from "./tests/e2e/support/host-config.mjs";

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
  projects: hostProjects.map(({ capabilityTier, frontendVersion, name, namedValuesRestore, nativeMuxTargetSlot, port }) => ({
    name,
    use: { baseURL: `http://127.0.0.1:${port}` },
    metadata: { capabilityTier, frontendVersion, namedValuesRestore, nativeMuxTargetSlot },
  })),
});
