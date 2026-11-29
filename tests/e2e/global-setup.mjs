import {
  closeSync,
  copyFileSync,
  mkdtempSync,
  mkdirSync,
  openSync,
  realpathSync,
  writeFileSync,
} from "node:fs";
import net from "node:net";
import path from "node:path";
import { execFile, spawn, spawnSync } from "node:child_process";
import { promisify } from "node:util";

import {
  coreRoot,
  coreVersion,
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
    if (!isWithin(realpathSync(repoRoot), realpathSync(source)) || !isWithin(targetRoot, destination)) {
      throw new Error("Unsafe plugin-copy path detected.");
    }
    mkdirSync(path.dirname(destination), { recursive: true });
    copyFileSync(source, destination);
  }
}

async function windowsProcess(action, host) {
  await execFileAsync(
    "powershell.exe",
    [
      "-NoProfile", "-NonInteractive", "-File",
      path.join(repoRoot, "tests", "e2e", "support", "host-process.ps1"),
      "-Action", action,
      "-LauncherId", String(host.process.pid),
      "-HarnessId", String(process.pid),
      "-LaunchAfter", host.launchAfter,
      "-PythonPath", pythonExecutable,
      "-MainPath", path.join(coreRoot, "main.py"),
      "-ProfileRoot", host.profileRoot,
      "-Port", String(host.project.port),
    ],
    { windowsHide: true },
  );
}

async function waitForHost(host) {
  const { project, process: processHandle } = host;
  const deadline = Date.now() + 90_000;
  const baseURL = `http://127.0.0.1:${project.port}`;
  let lastReason = "host did not respond";
  while (Date.now() < deadline) {
    if (host.launchError) {
      throw host.launchError;
    }
    if (processHandle.exitCode !== null) {
      throw new Error(`${project.name} host exited early with code ${processHandle.exitCode}.`);
    }
    if (!(await portIsClosed(project.port))) {
      if (process.platform === "win32") {
        await windowsProcess("AssertListener", host);
      }
      const [statsResponse, objectInfoResponse] = await Promise.all([
        fetch(`${baseURL}/system_stats`),
        fetch(`${baseURL}/object_info`),
      ]);
      if (!statsResponse.ok || !objectInfoResponse.ok) {
        lastReason = `HTTP ${statsResponse.status}/${objectInfoResponse.status}`;
      } else {
        const stats = await statsResponse.json();
        if (stats.system?.comfyui_version !== coreVersion ||
            !stats.devices?.length || stats.devices.some(({ type }) => type !== "cpu")) {
          throw new Error(`${project.name} did not report the exact CPU Core ${coreVersion}.`);
        }
        const objectInfo = await objectInfoResponse.json();
        const missing = requiredLongCatNodes.filter((name) => !(name in objectInfo));
        if (missing.length > 0) {
          throw new Error(`${project.name} is missing LongCat nodes: ${missing.join(", ")}`);
        }
        return;
      }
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
  if (process.platform === "win32" && host.process.pid) {
    await windowsProcess("Stop", host);
  } else if (host.process.pid && host.process.exitCode === null) {
    host.process.kill();
    await new Promise((resolve) => setTimeout(resolve, 1_000));
  }
  const deadline = Date.now() + 10_000;
  while (Date.now() < deadline && !(await portIsClosed(host.project.port))) {
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  if (!(await portIsClosed(host.project.port))) {
    throw new Error(`${host.project.name} did not release port ${host.project.port}.`);
  }
}

function startHost(runRoot, project) {
  const profileRoot = path.join(runRoot, project.name);
  const pluginRoot = path.join(profileRoot, "custom_nodes", "ComfyUI-LongCat-Avatar");
  for (const directory of ["user", "input", "output", "temp", "models", "cache"]) {
    mkdirSync(path.join(profileRoot, directory), { recursive: true });
  }
  mkdirSync(path.join(profileRoot, "user", "default"), { recursive: true });
  // Only the filename is needed to exercise the selector, without loading any model.
  const localDit = path.join(profileRoot, "models", "diffusion_models", "Longcat");
  mkdirSync(localDit, { recursive: true });
  writeFileSync(path.join(localDit, "longcat-avatar-1.6_int8_convrot.safetensors"), "", { flag: "wx" });
  copyPlugin(pluginRoot);

  const stdout = openSync(path.join(profileRoot, "server.stdout.log"), "wx");
  const stderr = openSync(path.join(profileRoot, "server.stderr.log"), "wx");
  const args = [
    "-B",
    path.join(coreRoot, "main.py"),
    "--listen",
    "127.0.0.1",
    "--port",
    String(project.port),
    "--cpu",
    "--disable-auto-launch",
    "--offline",
    "--disable-assets",
    "--disable-all-custom-nodes",
    "--whitelist-custom-nodes",
    "ComfyUI-LongCat-Avatar",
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
  // Windows process creation timestamps use 100 ns ticks since January 1601.
  const launchAfter = String(BigInt(Date.now()) * 10_000n + 116_444_736_000_000_000n);
  try {
    const processHandle = spawn(pythonExecutable, args, {
      cwd: coreRoot,
      detached: false,
      env: {
        ...process.env,
        HF_DATASETS_OFFLINE: "1",
        HF_HOME: path.join(profileRoot, "cache", "huggingface"),
        HF_HUB_OFFLINE: "1",
        PYTHONDONTWRITEBYTECODE: "1",
        PYTHONNOUSERSITE: "1",
        TRANSFORMERS_OFFLINE: "1",
      },
      shell: false,
      stdio: ["ignore", stdout, stderr],
      windowsHide: true,
    });
    const host = { launchAfter, process: processHandle, profileRoot, project };
    processHandle.once("error", (error) => { host.launchError = error; });
    return host;
  } finally {
    closeSync(stdout);
    closeSync(stderr);
  }
}

async function stopHosts(hosts) {
  const results = await Promise.allSettled(hosts.map(stopHost));
  return results.filter(({ status }) => status === "rejected").map(({ reason }) => reason);
}

export default async function globalSetup() {
  await validateEnvironment();
  mkdirSync(runtimeRoot, { recursive: true });
  const runRoot = mkdtempSync(path.join(runtimeRoot, "run-"));
  const hosts = [];
  try {
    for (const project of hostProjects) {
      if (!(await portIsClosed(project.port))) {
        throw new Error(`${project.name} port ${project.port} is occupied.`);
      }
      const host = startHost(runRoot, project);
      hosts.push(host);
      if (process.platform === "win32" && host.process.pid) {
        await windowsProcess("Capture", host);
      }
      await waitForHost(host);
    }
    writeFileSync(
      path.join(runRoot, "host-manifest.json"),
      `${JSON.stringify(
        {
          coreVersion,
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
    const cleanupFailures = await stopHosts(hosts);
    if (cleanupFailures.length > 0) {
      const causes = [error, ...cleanupFailures];
      throw new AggregateError(causes, `E2E startup and host cleanup failed:\n${causes.join("\n")}`);
    }
    throw error;
  }

  return async () => {
    const failures = await stopHosts(hosts);
    if (failures.length > 0) {
      throw new AggregateError(failures, `Failed to cleanly stop E2E hosts:\n${failures.join("\n")}`);
    }
  };
}
