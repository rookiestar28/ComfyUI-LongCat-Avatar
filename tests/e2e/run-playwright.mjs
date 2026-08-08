import path from "node:path";
import { spawnSync } from "node:child_process";

import { repoRoot } from "./support/host-config.mjs";

const browserRoot = path.join(repoRoot, ".tmp", "playwright-browsers");
const cli = path.join(repoRoot, "node_modules", "@playwright", "test", "cli.js");
const result = spawnSync(process.execPath, [cli, "test", ...process.argv.slice(2)], {
  cwd: repoRoot,
  env: {
    ...process.env,
    PLAYWRIGHT_BROWSERS_PATH: browserRoot,
  },
  shell: false,
  stdio: "inherit",
  windowsHide: true,
});

if (result.error) {
  console.error(`Unable to start the repository-local Playwright CLI: ${result.error.message}`);
  process.exitCode = 1;
} else {
  process.exitCode = result.status ?? 1;
}
