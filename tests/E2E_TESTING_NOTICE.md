# Browser E2E Testing Notice

Browser evidence is mandatory for frontend interaction changes. Source-string or Python contract tests do not substitute for the real Chromium workflow defined in `tests/E2E_TESTING_SOP.md`.

Before running `npm test`, read these files in order:

1. `tests/TEST_SOP.md`
2. This notice
3. `tests/E2E_TESTING_SOP.md`

Never build, install, import, or execute a checkout under `reference/`. The E2E runner accepts only separately provisioned, exact host artifacts outside that tree and writes runtime state only under ignored repository-local `.tmp/` paths.
