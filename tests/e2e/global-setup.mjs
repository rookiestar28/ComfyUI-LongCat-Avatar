import {
  closeSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  openSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import net from "node:net";
import path from "node:path";
import { execFile, spawn, spawnSync } from "node:child_process";
import { promisify } from "node:util";

import {
  coreRoot,
  hostProjects,
  pythonExecutable,
  repoRoot,
  runtimeRoot,
  validateEnvironment,
} from "./support/host-config.mjs";

const execFileAsync = promisify(execFile);
const requiredLongCatNodes = Object.freeze([
  "LongCat_Video_SM_Audio",
  "LongCat_Video_SM_AudioCrop",
  "LongCat_Video_SM_AudioWindow",
  "LongCat_Video_SM_Encode",
  "LongCat_Video_SM_Model",
  "LongCat_Video_SM_Sampler",
  "LongCat_Video_SM_Vocal",
  "LongCat_Video_SM_VocalModel",
  "LongCat_Video_SM_WhisperModel",
]);

function isWithin(parent, candidate) {
  const relative = path.relative(path.resolve(parent), path.resolve(candidate));
  return relative === "" || (!relative.startsWith("..") && !path.isAbsolute(relative));
}

function resetRuntimeRoot() {
  const tmpRoot = path.join(repoRoot, ".tmp");
  if (!isWithin(tmpRoot, runtimeRoot) || path.resolve(runtimeRoot) === path.resolve(tmpRoot)) {
    throw new Error("Refusing to reset an unsafe E2E runtime path.");
  }
  if (existsSync(runtimeRoot)) {
    rmSync(runtimeRoot, { recursive: true, force: false });
  }
  mkdirSync(runtimeRoot, { recursive: true });
}

function trackedPluginFiles() {
  const result = spawnSync("git", ["ls-files", "-z"], {
    cwd: repoRoot,
    encoding: "utf8",
    shell: false,
  });
  if (result.status !== 0) {
    throw new Error("Unable to enumerate the public tracked plugin delivery set.");
  }
  const rootFiles = new Set([
    "LICENSE",
    "LongCat_Video_node.py",
    "__init__.py",
    "node_list.json",
    "node_utils.py",
    "pyproject.toml",
    "requirements-acceleration.txt",
    "requirements-vocal.txt",
    "requirements.txt",
  ]);
  return result.stdout
    .split("\0")
    .filter(Boolean)
    .filter(
      (relativeFile) =>
        rootFiles.has(relativeFile) ||
        relativeFile.startsWith("LongCat_Video/") ||
        relativeFile.startsWith("js/"),
    );
}

function copyPlugin(targetRoot) {
  for (const relativeFile of trackedPluginFiles()) {
    const source = path.join(repoRoot, relativeFile);
    const destination = path.join(targetRoot, relativeFile);
    if (!isWithin(repoRoot, source) || !isWithin(targetRoot, destination)) {
      throw new Error("Unsafe plugin-copy path detected.");
    }
    mkdirSync(path.dirname(destination), { recursive: true });
    copyFileSync(source, destination);
  }
}

async function waitForHost(project, processHandle) {
  const deadline = Date.now() + 90_000;
  const baseURL = `http://127.0.0.1:${project.port}`;
  let lastReason = "host did not respond";
  while (Date.now() < deadline) {
    if (processHandle.exitCode !== null) {
      throw new Error(`${project.name} host exited early with code ${processHandle.exitCode}.`);
    }
    try {
      const [statsResponse, objectInfoResponse] = await Promise.all([
        fetch(`${baseURL}/system_stats`),
        fetch(`${baseURL}/object_info`),
      ]);
      if (!statsResponse.ok || !objectInfoResponse.ok) {
        lastReason = `HTTP ${statsResponse.status}/${objectInfoResponse.status}`;
      } else {
        const objectInfo = await objectInfoResponse.json();
        const missing = requiredLongCatNodes.filter((name) => !(name in objectInfo));
        if (missing.length > 0) {
          throw new Error(`${project.name} is missing LongCat nodes: ${missing.join(", ")}`);
        }
        return;
      }
    } catch (error) {
      lastReason = error instanceof Error ? error.message : String(error);
    }
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
  throw new Error(`${project.name} startup timed out: ${lastReason}`);
}

function portIsClosed(port) {
  return new Promise((resolve) => {
    const socket = net.createConnection({ host: "127.0.0.1", port });
    socket.setTimeout(500);
    socket.once("connect", () => {
      socket.destroy();
      resolve(false);
    });
    const closed = () => {
      socket.destroy();
      resolve(true);
    };
    socket.once("error", closed);
    socket.once("timeout", closed);
  });
}

async function stopHost(host) {
  if (host.process.exitCode === null) {
    host.process.kill();
    await new Promise((resolve) => setTimeout(resolve, 1_000));
  }
  if (!(await portIsClosed(host.project.port)) && process.platform === "win32") {
    // IMPORTANT: taskkill is restricted to the exact PID spawned by this harness.
    await execFileAsync("taskkill", ["/PID", String(host.process.pid), "/T", "/F"]);
  }
  const deadline = Date.now() + 10_000;
  while (Date.now() < deadline && !(await portIsClosed(host.project.port))) {
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  if (!(await portIsClosed(host.project.port))) {
    throw new Error(`${host.project.name} did not release port ${host.project.port}.`);
  }
}

function startHost(project) {
  const profileRoot = path.join(runtimeRoot, project.name);
  const pluginRoot = path.join(profileRoot, "custom_nodes", "ComfyUI-LongCat-Avatar");
  for (const directory of ["user", "input", "output", "temp", "models", "cache"]) {
    mkdirSync(path.join(profileRoot, directory), { recursive: true });
  }
  mkdirSync(path.join(profileRoot, "user", "default"), { recursive: true });
  copyPlugin(pluginRoot);

  const stdoutPath = path.join(profileRoot, "server.stdout.log");
  const stderrPath = path.join(profileRoot, "server.stderr.log");
  const stdout = openSync(stdoutPath, "w");
  const stderr = openSync(stderrPath, "w");
  const args = [
    path.join(coreRoot, "main.py"),
    "--listen",
    "127.0.0.1",
    "--port",
    String(project.port),
    "--cpu",
    "--disable-auto-launch",
    "--disable-api-nodes",
    "--database-url",
    "sqlite:///:memory:",
    "--front-end-root",
    project.frontendRoot,
    "--base-directory",
    profileRoot,
    "--user-directory",
    path.join(profileRoot, "user"),
    "--input-directory",
    path.join(profileRoot, "input"),
    "--output-directory",
    path.join(profileRoot, "output"),
    "--temp-directory",
    path.join(profileRoot, "temp"),
  ];
  const processHandle = spawn(pythonExecutable, args, {
    cwd: coreRoot,
    detached: false,
    env: {
      ...process.env,
      HF_DATASETS_OFFLINE: "1",
      HF_HOME: path.join(profileRoot, "cache", "huggingface"),
      HF_HUB_OFFLINE: "1",
      PYTHONNOUSERSITE: "1",
      TEMP: path.join(profileRoot, "temp"),
      TMP: path.join(profileRoot, "temp"),
      TRANSFORMERS_OFFLINE: "1",
    },
    shell: false,
    stdio: ["ignore", stdout, stderr],
    windowsHide: true,
  });
  closeSync(stdout);
  closeSync(stderr);
  return { process: processHandle, project, stderrPath, stdoutPath };
}

export default async function globalSetup() {
  await validateEnvironment();
  resetRuntimeRoot();
  const hosts = [];
  try {
    for (const project of hostProjects) {
      const host = startHost(project);
      hosts.push(host);
      await waitForHost(project, host.process);
    }
    writeFileSync(
      path.join(runtimeRoot, "host-manifest.json"),
      `${JSON.stringify(
        {
          coreVersion: "0.31.0",
          hosts: hostProjects.map(({ frontendVersion, name, port }) => ({
            frontendVersion,
            name,
            port,
          })),
        },
        null,
        2,
      )}\n`,
      "utf8",
    );
  } catch (error) {
    await Promise.allSettled(hosts.map(stopHost));
    throw error;
  }

  return async () => {
    const results = await Promise.allSettled(hosts.map(stopHost));
    const failures = results.filter(({ status }) => status === "rejected");
    if (failures.length > 0) {
      throw new Error(`Failed to cleanly stop ${failures.length} E2E host process(es).`);
    }
  };
}
