# Browser E2E Testing SOP

Date: 2026-11-27
Status: Canonical browser acceptance procedure

## Purpose And Boundaries

This procedure opens the public example workflows in Chromium against ComfyUI Core 0.46.0 with Frontend 1.59.10 and 1.61.8. The hosts run offline on CPU and loopback, use in-memory SQLite, and intercept prompt submission before model loading.

Two spec files share the harness. `current-frontend.spec.mjs` loads `example_workflows/longcat-avatar1.5.json`. `avatar-v16.spec.mjs` loads `example_workflows/longcat-avatar1.6.json` through the page-load helper in `support/workflow-page.mjs`, and also reads the saved 1.5 workflow on the current node schema. It checks the two Avatar 1.6 model cards, the two LoRA mix widgets, the Audio Encode `model_version` value, the prompt payload, a serialize and load round trip, and the Crop Preview sink. Both run in both projects, and both use the same hosts, ports, and prompt interception. A new example workflow gets its own spec file, which `playwright.config.mjs` discovers by the `*.spec.mjs` pattern.

Generated server state, logs, screenshots, traces, npm cache, browsers, and exact host artifacts are private ignored evidence under `.tmp/`, `test-results/`, or `playwright-report/`. Never stage or publish them.

## Prerequisites

- Windows PowerShell.
- Repository-local `.venv` for Python validation.
- Node.js 18 or newer. Verify with `node -v`.
- Exported Core 0.46.0 and a dedicated CPU Python environment with that Core's requirements and this plugin's default requirements. The harness whitelists this plugin in the exported host.
- Exact frontend static assets listed below. Verify each frontend SHA-256 before extraction and serve only its static root.
- Ports 8214 and 8216 available and outside Windows excluded port ranges on `127.0.0.1`.

| Artifact | Source | SHA-256 |
| --- | --- | --- |
| Core 0.46.0, exported with `git archive --format=zip` | [Core commit `a2103ae69d98d8ef94c150f5a472b89775eed929`](https://github.com/Comfy-Org/ComfyUI/commit/a2103ae69d98d8ef94c150f5a472b89775eed929) | `67e2ecee4cbd469d4028e2df63f19fee2a93244c570fc769ee0e9cbe783a96ac` for the tested export |
| Bundled Frontend 1.59.10, `comfyui_frontend_package/static/` in the wheel | [Official wheel metadata](https://pypi.org/pypi/comfyui-frontend-package/1.59.10/json) | `2c78fcb19915c0f1c80550654ffae2c0e8265f7937b439cc23d3d2f2c0d5ab8b` |
| Frontend 1.61.8, `dist.zip` | [Official release](https://github.com/Comfy-Org/ComfyUI_frontend/releases/tag/v1.61.8) | `36daaecc9581467f9ec40a81b01c53f04ed4d3017404051ece008c81a459f9f0` |

Confirm the full Core commit ID before exporting. The preflight verifies the resolved paths and exact version markers. Keep fixtures outside `reference/` and the runtime root within this worktree's ignored `.tmp/` directory.

| Override | Default |
| --- | --- |
| `COMFY_E2E_CORE_ROOT` | `.tmp/e2e-hosts/core` |
| `COMFY_E2E_PYTHON` | `.tmp/e2e-hosts/host-venv/Scripts/python.exe` |
| `COMFY_E2E_FRONTEND_159_ROOT` | `.tmp/e2e-hosts/frontend-1.59.10` |
| `COMFY_E2E_FRONTEND_161_ROOT` | `.tmp/e2e-hosts/frontend-1.61.8` |
| `COMFY_E2E_RUNTIME_ROOT` | `.tmp/browser-runtime` |

## Windows Procedure

```powershell
$env:REPO_PYTHON = ".venv\Scripts\python.exe"
& $env:REPO_PYTHON --version
node -v
npm.cmd -v

# Keep npm's cache and automatic failure logs inside the ignored workspace.
$env:npm_config_cache = "$pwd\.tmp\npm-cache"
$env:PLAYWRIGHT_BROWSERS_PATH = "$pwd\.tmp\playwright-browsers"
npm.cmd ci
npx.cmd playwright install chromium
npm.cmd test
```

`npm test` validates both fixtures before launch and runs both projects serially. Each run uses fresh host directories under `run-*` and fresh browser contexts. The harness validates the listening process against the launcher or its verified Python worker and checks PID and creation time before stopping either process. Browser tests use the host's profile-scoped temp directory for ComfyUI artifacts and inherit OS temp settings.

## Deterministic Remediation

- For Node below 18, select Node 18+ and rerun `node -v`.
- For missing npm packages, keep `npm_config_cache` repo-local and run `npm.cmd ci`.
- For missing Chromium, set `PLAYWRIGHT_BROWSERS_PATH` to the ignored repo-local path above and run `npx.cmd playwright install chromium` with the same repo-local npm cache.
- For a missing or wrong Core or frontend marker, provision the exact verified artifact again.
- If a port is occupied or excluded, resolve the conflict before rerunning. The harness leaves unknown listeners alone.
- For a host startup failure, inspect `.tmp/browser-runtime/run-*/<project>/server.*.log` for the failed run and repair the fixture.

## Acceptance Evidence

A passing browser gate requires all 42 cases, comparable 1440×1000 screenshots, interaction assertions, and proof that the owned host processes exited and ports 8214 and 8216 closed. The test loads both workflows and verifies native audio links, legacy and named widget values, prompt payloads, and subgraph round trips. It checks the Properties widget action menu and promotes the widget from the Vue node's context menu. Record exact commands, versions, exit codes, and redacted material output in the item command log. Keep screenshots and traces internal and review them for private paths, secrets, and content.
