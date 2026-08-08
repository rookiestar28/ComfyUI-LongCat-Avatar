import { validateEnvironment } from "./support/host-config.mjs";

try {
  const environment = await validateEnvironment();
  const versions = environment.hostProjects
    .map(({ frontendVersion }) => frontendVersion)
    .join(", ");
  console.log(
    `E2E preflight passed: Node ${process.versions.node}, Core 0.31.0, Frontend ${versions}.`,
  );
} catch (error) {
  console.error(`E2E preflight failed: ${error instanceof Error ? error.message : error}`);
  process.exitCode = 1;
}
