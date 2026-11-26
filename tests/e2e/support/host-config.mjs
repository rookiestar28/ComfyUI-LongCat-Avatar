import { existsSync, readFileSync, readdirSync, realpathSync } from "node:fs";
import net from "node:net";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const supportDirectory = path.dirname(fileURLToPath(import.meta.url));
export const repoRoot = path.resolve(supportDirectory, "..", "..", "..");
export const coreVersion = "0.46.0";

function configuredPath(environmentName, relativeDefault) {
  return path.resolve(process.env[environmentName] ?? path.join(repoRoot, relativeDefault));
}

export const coreRoot = configuredPath(
  "COMFY_E2E_CORE_ROOT",
  ".tmp/e2e-hosts/core",
);
export const pythonExecutable = configuredPath(
  "COMFY_E2E_PYTHON",
  ".tmp/e2e-hosts/host-venv/Scripts/python.exe",
);
export const runtimeRoot = configuredPath(
  "COMFY_E2E_RUNTIME_ROOT",
  ".tmp/browser-runtime",
);

export const hostProjects = Object.freeze([
  Object.freeze({
    name: "frontend-1.59.10",
    frontendVersion: "1.59.10",
    capabilityTier: "baseline",
    namedValuesRestore: false,
    nativeMuxTargetSlot: 4,
    frontendRoot: configuredPath(
      "COMFY_E2E_FRONTEND_159_ROOT",
      ".tmp/e2e-hosts/frontend-1.59.10",
    ),
    port: 8214,
  }),
  Object.freeze({
    name: "frontend-1.61.8",
    frontendVersion: "1.61.8",
    capabilityTier: "current",
    namedValuesRestore: true,
    nativeMuxTargetSlot: 16,
    frontendRoot: configuredPath(
      "COMFY_E2E_FRONTEND_161_ROOT",
      ".tmp/e2e-hosts/frontend-1.61.8",
    ),
    port: 8216,
  }),
]);

function isWithin(parent, candidate) {
  const relative = path.relative(parent, candidate);
  return relative !== ".." && !relative.startsWith(`..${path.sep}`) && !path.isAbsolute(relative);
}

function requireExistingPath(label, candidate) {
  if (!existsSync(candidate)) {
    throw new Error(
      `${label} is missing. Provision the exact host artifact described in tests/E2E_TESTING_SOP.md: ${candidate}`,
    );
  }
}

function referenceDirectories() {
  const sharedGit = spawnSync(
    "git", ["rev-parse", "--path-format=absolute", "--git-common-dir"],
    { cwd: repoRoot, encoding: "utf8", shell: false },
  );
  if (sharedGit.status !== 0 || !sharedGit.stdout.trim()) {
    throw new Error("Unable to resolve the shared workspace for E2E path checks.");
  }
  const sharedRoot = path.dirname(realpathSync(sharedGit.stdout.trim()));
  return [path.join(repoRoot, "reference"), path.join(sharedRoot, "reference")];
}

function rejectReferencePath(label, candidate, referenceRoots) {
  const resolved = realpathSync(candidate);
  for (const referenceRoot of referenceRoots) {
    const resolvedReference = existsSync(referenceRoot) ? realpathSync(referenceRoot) : referenceRoot;
    if (isWithin(referenceRoot, candidate) || isWithin(resolvedReference, resolved)) {
      throw new Error(`${label} must not point into the untrusted reference tree.`);
    }
  }
}

function verifyRuntimeRoot() {
  const tmpRoot = path.join(repoRoot, ".tmp");
  const message = "COMFY_E2E_RUNTIME_ROOT must remain under this repository's .tmp directory.";
  if (!isWithin(tmpRoot, runtimeRoot) || !path.relative(tmpRoot, runtimeRoot)) {
    throw new Error(message);
  }
  let ancestor = runtimeRoot;
  while (!existsSync(ancestor)) {
    ancestor = path.dirname(ancestor);
  }
  const realTmpRoot = path.join(realpathSync(repoRoot), ".tmp");
  if (path.relative(repoRoot, ancestor) && !isWithin(realTmpRoot, realpathSync(ancestor))) {
    throw new Error(message);
  }
  verifyIgnored(runtimeRoot);
}

function verifyFrontendMarker(frontendRoot, frontendVersion) {
  const assetsRoot = path.join(frontendRoot, "assets");
  requireExistingPath(`Frontend ${frontendVersion} index`, path.join(frontendRoot, "index.html"));
  requireExistingPath(`Frontend ${frontendVersion} assets`, assetsRoot);
  const expected = `ComfyUI_frontend v${frontendVersion}`;
  const aboutBundles = readdirSync(assetsRoot)
    .filter((name) => /^AboutPanel-.*\.js$/u.test(name))
    .map((name) => path.join(assetsRoot, name));
  if (!aboutBundles.some((file) => readFileSync(file, "utf8").includes(expected))) {
    throw new Error(`Frontend root does not contain the exact ${expected} static marker.`);
  }
}

function verifyIgnored(candidate) {
  const result = spawnSync(
    "git",
    ["check-ignore", "-q", "--no-index", candidate],
    { cwd: repoRoot, shell: false, stdio: "ignore" },
  );
  if (result.status !== 0) {
    throw new Error(`Runtime path must be ignored by Git: ${candidate}`);
  }
}

function assertPortAvailable(port) {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.unref();
    server.once("error", () => {
      reject(
        new Error(
          `Loopback port ${port} is occupied. Stop the owning process; the E2E harness never kills unknown listeners.`,
        ),
      );
    });
    server.listen({ host: "127.0.0.1", port }, () => {
      server.close(resolve);
    });
  });
}

export async function validateEnvironment({ checkPorts = true } = {}) {
  const nodeMajor = Number.parseInt(process.versions.node.split(".")[0], 10);
  if (!Number.isInteger(nodeMajor) || nodeMajor < 18) {
    throw new Error(
      `Node.js 18+ is required; active version is ${process.versions.node}. See tests/E2E_TESTING_SOP.md.`,
    );
  }

  const referenceRoots = referenceDirectories();
  for (const [label, candidate] of [
    ["Core root", coreRoot],
    ["Host Python", pythonExecutable],
    ...hostProjects.map((project) => [`Frontend ${project.frontendVersion}`, project.frontendRoot]),
  ]) {
    requireExistingPath(label, candidate);
    rejectReferencePath(label, candidate, referenceRoots);
  }

  verifyRuntimeRoot();

  const versionFile = readFileSync(path.join(coreRoot, "comfyui_version.py"), "utf8");
  if (!versionFile.split(/\r?\n/u).includes(`__version__ = "${coreVersion}"`)) {
    throw new Error(`The E2E Core export must be exact ComfyUI ${coreVersion}.`);
  }

  for (const project of hostProjects) {
    verifyFrontendMarker(project.frontendRoot, project.frontendVersion);
  }

  if (checkPorts) {
    await Promise.all(hostProjects.map(({ port }) => assertPortAvailable(port)));
  }

  return { coreRoot, coreVersion, hostProjects, pythonExecutable, repoRoot, runtimeRoot };
}
