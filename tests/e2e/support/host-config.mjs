import { existsSync, readFileSync, readdirSync } from "node:fs";
import net from "node:net";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const supportDirectory = path.dirname(fileURLToPath(import.meta.url));
export const repoRoot = path.resolve(supportDirectory, "..", "..", "..");

function configuredPath(environmentName, relativeDefault) {
  return path.resolve(process.env[environmentName] ?? path.join(repoRoot, relativeDefault));
}

export const coreRoot = configuredPath(
  "COMFY_E2E_CORE_ROOT",
  ".tmp/lca101-current-core/core",
);
export const pythonExecutable = configuredPath(
  "COMFY_E2E_PYTHON",
  ".tmp/lca101-current-core/host-venv/Scripts/python.exe",
);
export const runtimeRoot = configuredPath(
  "COMFY_E2E_RUNTIME_ROOT",
  ".tmp/lca104-runtime",
);

export const hostProjects = Object.freeze([
  Object.freeze({
    name: "frontend-1.48.7",
    frontendVersion: "1.48.7",
    frontendRoot: configuredPath(
      "COMFY_E2E_FRONTEND_148_ROOT",
      ".tmp/lca104-hosts/frontend-1.48.7",
    ),
    port: 8214,
  }),
  Object.freeze({
    name: "frontend-1.50.3",
    frontendVersion: "1.50.3",
    frontendRoot: configuredPath(
      "COMFY_E2E_FRONTEND_150_ROOT",
      ".tmp/lca104-hosts/frontend-1.50.3",
    ),
    port: 8216,
  }),
]);

const normalized = (value) => path.resolve(value).toLocaleLowerCase("en-US");

function isWithin(parent, candidate) {
  const relative = path.relative(normalized(parent), normalized(candidate));
  return relative === "" || (!relative.startsWith("..") && !path.isAbsolute(relative));
}

function requireExistingPath(label, candidate) {
  if (!existsSync(candidate)) {
    throw new Error(
      `${label} is missing. Provision the exact host artifact described in tests/E2E_TESTING_SOP.md: ${candidate}`,
    );
  }
}

function rejectReferencePath(label, candidate) {
  const referenceRoot = path.join(repoRoot, "reference");
  if (isWithin(referenceRoot, candidate)) {
    throw new Error(`${label} must not point into the untrusted reference tree.`);
  }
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

  for (const [label, candidate] of [
    ["Core root", coreRoot],
    ["Host Python", pythonExecutable],
    ...hostProjects.map((project) => [`Frontend ${project.frontendVersion}`, project.frontendRoot]),
  ]) {
    requireExistingPath(label, candidate);
    rejectReferencePath(label, candidate);
  }

  if (!isWithin(path.join(repoRoot, ".tmp"), runtimeRoot)) {
    throw new Error("COMFY_E2E_RUNTIME_ROOT must remain under this repository's .tmp directory.");
  }
  verifyIgnored(runtimeRoot);

  const versionFile = readFileSync(path.join(coreRoot, "comfyui_version.py"), "utf8");
  if (!versionFile.includes('__version__ = "0.31.0"')) {
    throw new Error("The E2E Core export must be exact ComfyUI 0.31.0.");
  }

  for (const project of hostProjects) {
    verifyFrontendMarker(project.frontendRoot, project.frontendVersion);
  }

  if (checkPorts) {
    await Promise.all(hostProjects.map(({ port }) => assertPortAvailable(port)));
  }

  return { coreRoot, hostProjects, pythonExecutable, repoRoot, runtimeRoot };
}
