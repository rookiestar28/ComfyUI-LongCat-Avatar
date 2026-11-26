# Browser E2E Testing SOP

Date: 2026-08-08
Status: Canonical browser acceptance procedure

## Purpose And Boundaries

This procedure runs the public example workflows in real Chromium against exact ComfyUI Core 0.31.0 hosts serving Frontend 1.48.7 and 1.50.3. It is CPU-only, offline, loopback-only, uses a disposable in-memory SQLite database, and intercepts prompt submission; it does not download models, execute inference, use a GPU, or run code from `reference/`.

Two spec files share the harness. `current-frontend.spec.mjs` loads `example_workflows/longcat-avatar1.5.json`. `avatar-v16.spec.mjs` loads `example_workflows/longcat-avatar1.6.json` through the page-load helper in `support/workflow-page.mjs`, and also reads the saved 1.5 workflow on the current node schema. It checks the two Avatar 1.6 model cards, the two LoRA mix widgets, the Audio Encode `model_version` value, the prompt payload, a serialize and load round trip, and the Crop Preview sink. Both run in both projects, and both use the same hosts, ports, and prompt interception. A new example workflow gets its own spec file, which `playwright.config.mjs` discovers by the `*.spec.mjs` pattern.

Generated server state, logs, screenshots, traces, npm cache, browsers, and exact host artifacts are private ignored evidence under `.tmp/`, `test-results/`, or `playwright-report/`. Never stage or publish them.

## Prerequisites

- Windows PowerShell.
- Repository-local `.venv` for Python validation.
- Node.js 18 or newer; verify with `node -v`.
- Exact exported Core 0.31.0 and host Python from the accepted current-host fixture.
- Exact Frontend 1.48.7 static package plus digest-verified official Frontend 1.50.3 release static files, both separately provisioned under `.tmp/lca104-hosts/`.
- Ports 8214 and 8216 available on `127.0.0.1`.

The default paths are validated by `tests/e2e/preflight.mjs`. Maintainers may override only with these variables, and the replacements still must remain outside `reference/`:

- `COMFY_E2E_CORE_ROOT`
- `COMFY_E2E_PYTHON`
- `COMFY_E2E_FRONTEND_148_ROOT`
- `COMFY_E2E_FRONTEND_150_ROOT`
- `COMFY_E2E_RUNTIME_ROOT` (must remain under this repo's ignored `.tmp/`)

## Windows Procedure

```powershell
$env:REPO_PYTHON = ".venv\Scripts\python.exe"
& $env:REPO_PYTHON --version
node -v
npm -v

# Keep npm's cache and automatic failure logs inside the ignored workspace.
$env:npm_config_cache = "$pwd\.tmp\npm-cache"
$env:PLAYWRIGHT_BROWSERS_PATH = "$pwd\.tmp\playwright-browsers"
npm install
npx playwright install chromium
npm test
```

`npm test` performs a fail-fast preflight, launches both exact hosts, runs the two Playwright projects serially, and always stops the PIDs it spawned. It never kills an unknown port owner.

## Deterministic Remediation

- Node below 18: install/select Node 18+ and re-run `node -v`; do not continue silently.
- Missing npm packages: keep `npm_config_cache` repo-local and run `npm install`; do not use a global Playwright install.
- Missing Chromium: set `PLAYWRIGHT_BROWSERS_PATH` to the ignored repo-local path shown above, then run `npx playwright install chromium` with the same repo-local npm cache.
- Missing/wrong Core or frontend marker: re-provision the exact accepted artifact; do not fall back to `reference/`, `latest`, or an unpinned build.
- Port occupied: identify and stop the owning process yourself, then rerun. The harness refuses to terminate unknown listeners.
- Host startup failure: inspect the ignored `.tmp/lca104-runtime/<project>/server.*.log`, repair the exact fixture, and rerun from a clean harness lifecycle.

## Acceptance Evidence

A passing browser gate requires both projects, comparable 1440x1000 screenshots, interaction assertions, and final proof that ports 8214/8216 are closed. Record exact commands, versions, exit codes, and redacted material output in the item command log. Screenshots and traces remain internal and must pass a private-path/secret/content review.
