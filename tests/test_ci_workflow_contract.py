"""Guard for the hosted CI workflow, `.github/workflows/ci.yml`.

The workflow runs on a public repository, so its security properties must not drift. `violations()` checks
the workflow text with the standard library only (no YAML parser) and returns one message per broken rule;
each message starts with the rule's identifier. One test asserts that the real file has no violation. The
negative tests mutate a copy of its text in memory, one forbidden property per case, and assert that the
matching rule fires, so a typo in a pattern cannot silently turn the guard into one that passes everything.
"""

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

ALLOWED_ACTIONS = ("actions/checkout", "actions/setup-python")
AUTOCRLF_COMMAND = "git config --global core.autocrlf false"

RULE_PULL_REQUEST_TARGET = "pull-request-target"
RULE_CREDENTIAL_CONTEXT = "secrets-reference"
RULE_WRITE = "write-permission"
RULE_TOP_PERMISSIONS = "top-level-permissions"
RULE_USES = "action-not-pinned-or-allowed"
RULE_TIMEOUT = "job-without-timeout"
RULE_PERSIST = "checkout-keeps-credentials"
RULE_FAIL_FAST = "matrix-without-fail-fast-false"
RULE_AUTOCRLF = "job-without-autocrlf-step-before-checkout"
RULE_SHELL = "default-shell-not-bash"
RULE_CACHE = "setup-python-cache"
RULE_JOBS = "jobs-missing"

ALL_RULES = (
    RULE_PULL_REQUEST_TARGET,
    RULE_CREDENTIAL_CONTEXT,
    RULE_WRITE,
    RULE_TOP_PERMISSIONS,
    RULE_USES,
    RULE_TIMEOUT,
    RULE_PERSIST,
    RULE_FAIL_FAST,
    RULE_AUTOCRLF,
    RULE_SHELL,
    RULE_CACHE,
    RULE_JOBS,
)


def _code(line):
    """The line without its trailing comment. A line that is only a comment becomes empty."""
    return re.sub(r"(^|\s)#.*$", "", line).rstrip()


def _indent(line):
    return len(line) - len(line.lstrip())


def _children(code, index):
    """The non-blank lines that are indented deeper than the key at `index`, up to the next sibling."""
    parent = _indent(code[index])
    collected = []
    for line in code[index + 1:]:
        if not line.strip():
            continue
        if _indent(line) <= parent:
            break
        collected.append(line)
    return collected


def _jobs(code):
    """Return (job name, body lines) pairs. A job is a line under the top-level `jobs:` key with exactly two
    spaces of indentation; its body runs until the next such line or the end of the `jobs:` section."""
    start = next((i for i, line in enumerate(code) if line == "jobs:"), None)
    if start is None:
        return None
    end = len(code)
    for i in range(start + 1, len(code)):
        if code[i].strip() and _indent(code[i]) == 0:
            end = i
            break
    headers = [i for i in range(start + 1, end) if re.fullmatch(r"  [A-Za-z0-9_-]+:\s*", code[i])]
    jobs = []
    for position, header in enumerate(headers):
        stop = headers[position + 1] if position + 1 < len(headers) else end
        jobs.append((code[header].strip().rstrip(":"), code[header + 1:stop]))
    return jobs


def _steps(body):
    """Split a job body into its step blocks (a step starts with `- ` at six spaces of indentation)."""
    steps_key = next((i for i, line in enumerate(body) if re.fullmatch(r"    steps:\s*", line)), None)
    if steps_key is None:
        return []
    starts = [i for i in range(steps_key + 1, len(body)) if body[i].startswith("      - ")]
    blocks = []
    for position, first in enumerate(starts):
        last = starts[position + 1] if position + 1 < len(starts) else len(body)
        blocks.append(body[first:last])
    return blocks


def _runs_autocrlf(step):
    return any(re.fullmatch(r"\s*(?:-\s*)?run:\s*" + re.escape(AUTOCRLF_COMMAND), line) for line in step)


def _uses_action(step, action):
    return any(re.match(r"\s*(?:-\s*)?uses:\s*" + re.escape(action) + "@", line) for line in step)


def violations(text):
    """Return one message per broken rule, each starting with the rule identifier. An empty list is a pass."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    code = [_code(line) for line in lines]
    raw = "\n".join(lines)
    found = []

    if "pull_request_target" in raw:
        found.append(f"{RULE_PULL_REQUEST_TARGET}: the privileged pull-request trigger must not appear")
    # `secrets.NAME`, `secrets['NAME']` and bare `secrets` are all references; a hyphenated tool name
    # such as the credential-scan hook is not.
    if re.search(r"(?<![\w-])secrets(?![\w-])", raw):
        found.append(f"{RULE_CREDENTIAL_CONTEXT}: the workflow must not reference the secrets context")

    for index, line in enumerate(code):
        match = re.match(r"^(\s*)permissions:\s*(.*)$", line)
        if not match:
            continue
        if re.search(r"\bwrite(-all)?\b", match.group(2)):
            found.append(f"{RULE_WRITE}: line {index + 1} grants write access")
        for child in _children(code, index):
            if re.search(r":\s*write(-all)?\s*$", child):
                found.append(f"{RULE_WRITE}: a permission under line {index + 1} is write")

    top = next((i for i, line in enumerate(code) if re.match(r"^permissions:", line)), None)
    if top is None:
        found.append(f"{RULE_TOP_PERMISSIONS}: the top-level permissions block is missing")
    else:
        inline = code[top].split(":", 1)[1].strip()
        grants = [child.strip() for child in _children(code, top)]
        if inline or grants != ["contents: read"]:
            found.append(f"{RULE_TOP_PERMISSIONS}: the top-level block must be exactly `contents: read`")

    for index, line in enumerate(code):
        match = re.match(r"^\s*(?:-\s*)?uses:\s*(.*)$", line)
        if match and not re.fullmatch("(?:" + "|".join(ALLOWED_ACTIONS) + ")@[0-9a-f]{40}", match.group(1).strip()):
            found.append(f"{RULE_USES}: line {index + 1} is not an allowed action pinned to a full commit SHA")

    if not re.search(r"^defaults:\n  run:\n    shell: bash$", "\n".join(code), re.MULTILINE):
        found.append(f"{RULE_SHELL}: the workflow must set `defaults: run: shell: bash`")

    jobs = _jobs(code)
    if not jobs:
        found.append(f"{RULE_JOBS}: no job found under the top-level `jobs:` key")
        return found

    for name, body in jobs:
        if not any(re.fullmatch(r"    timeout-minutes:\s*\d+", line) for line in body):
            found.append(f"{RULE_TIMEOUT}: job {name} has no timeout-minutes")
        if any(re.fullmatch(r"    strategy:\s*", line) for line in body) and any(
            re.fullmatch(r"      matrix:\s*", line) for line in body
        ):
            if not any(re.fullmatch(r"      fail-fast:\s*false", line) for line in body):
                found.append(f"{RULE_FAIL_FAST}: job {name} has a matrix without fail-fast: false")
        steps = _steps(body)
        first_checkout = next((i for i, step in enumerate(steps) if _uses_action(step, "actions/checkout")), len(steps))
        first_autocrlf = next((i for i, step in enumerate(steps) if _runs_autocrlf(step)), None)
        if first_autocrlf is None or first_autocrlf > first_checkout:
            found.append(f"{RULE_AUTOCRLF}: job {name} must run `{AUTOCRLF_COMMAND}` before its first checkout")
        for step in steps:
            if _uses_action(step, "actions/checkout") and not any(
                re.fullmatch(r"\s+persist-credentials:\s*false", line) for line in step
            ):
                found.append(f"{RULE_PERSIST}: a checkout step in job {name} lacks persist-credentials: false")
            if _uses_action(step, "actions/setup-python") and any(re.match(r"\s+cache:", line) for line in step):
                found.append(f"{RULE_CACHE}: a setup-python step in job {name} sets cache")
    return found


def _mutate(text, old, new):
    """Replace the first occurrence of `old`. A mutation that changes nothing would make a negative test vacuous."""
    if old not in text:
        raise AssertionError(f"mutation target not found in the workflow text: {old!r}")
    return text.replace(old, new, 1)


def _mutate_regex(text, pattern, replacement):
    result, count = re.subn(pattern, replacement, text, count=1)
    if count != 1:
        raise AssertionError(f"mutation pattern not found in the workflow text: {pattern!r}")
    return result


class CiWorkflowContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = WORKFLOW.read_text(encoding="utf-8")

    def test_the_workflow_has_no_violation(self):
        self.assertEqual(violations(self.text), [])

    def test_crlf_line_endings_are_tolerated(self):
        self.assertEqual(violations(self.text.replace("\r\n", "\n").replace("\n", "\r\n")), [])

    def test_every_rule_has_a_negative_case(self):
        covered = {rule for rule, _ in self._cases()}
        self.assertEqual(covered, set(ALL_RULES))

    def test_each_forbidden_property_is_reported(self):
        for rule, mutate in self._cases():
            with self.subTest(rule=rule):
                mutated = mutate(self.text)
                self.assertNotEqual(mutated, self.text)
                messages = violations(mutated)
                self.assertTrue(
                    any(message.startswith(rule + ":") for message in messages),
                    f"rule {rule} did not fire; got {messages}",
                )

    def _cases(self):
        sha = "a" * 40
        return (
            (RULE_PULL_REQUEST_TARGET, lambda t: _mutate(t, "  pull_request:\n", "  pull_request_target:\n")),
            (RULE_CREDENTIAL_CONTEXT, lambda t: t + "      - run: echo ${{ secrets.EXAMPLE }}\n"),
            (RULE_CREDENTIAL_CONTEXT, lambda t: t + "      - run: echo ${{ secrets['EXAMPLE'] }}\n"),
            (RULE_WRITE, lambda t: _mutate(t, "permissions:\n  contents: read\n", "permissions:\n  contents: write\n")),
            (RULE_WRITE, lambda t: _mutate(t, "permissions:\n  contents: read\n", "permissions: write-all\n")),
            (
                RULE_WRITE,
                lambda t: _mutate(
                    t, "    timeout-minutes: 20\n", "    timeout-minutes: 20\n    permissions:\n      contents: write\n"
                ),
            ),
            (RULE_TOP_PERMISSIONS, lambda t: _mutate(t, "permissions:\n  contents: read\n\n", "")),
            (RULE_TOP_PERMISSIONS, lambda t: _mutate(t, "  contents: read\n", "  contents: read\n  issues: read\n")),
            (RULE_USES, lambda t: _mutate_regex(t, r"(actions/checkout@)[0-9a-f]{40}", r"\1v7")),
            (RULE_USES, lambda t: _mutate_regex(t, r"actions/setup-python@[0-9a-f]{40}", "actions/cache@" + sha)),
            (RULE_TIMEOUT, lambda t: _mutate(t, "    timeout-minutes: 20\n", "")),
            (RULE_PERSIST, lambda t: _mutate(t, "persist-credentials: false", "persist-credentials: true")),
            (RULE_FAIL_FAST, lambda t: _mutate(t, "fail-fast: false", "fail-fast: true")),
            (RULE_AUTOCRLF, lambda t: _mutate(t, f"run: {AUTOCRLF_COMMAND}", "run: git config --global core.autocrlf true")),
            (RULE_AUTOCRLF, self._autocrlf_after_checkout),
            (RULE_SHELL, lambda t: _mutate(t, "    shell: bash\n", "    shell: pwsh\n")),
            (RULE_CACHE, lambda t: _mutate(t, 'python-version: "3.13"\n', 'python-version: "3.13"\n          cache: pip\n')),
            (RULE_JOBS, lambda t: _mutate(t, "\njobs:\n", "\nbuilds:\n")),
        )

    @staticmethod
    def _autocrlf_after_checkout(text):
        """Swap the first job's first two steps, so its autocrlf step comes after its checkout."""
        pattern = (
            r"(      - name: Keep line endings as stored\n        run: " + re.escape(AUTOCRLF_COMMAND) + r"\n\n)"
            r"(      - name: Check out code\n(?:        .*\n)+?)\n"
        )
        return _mutate_regex(text, pattern, r"\2\n\1")


if __name__ == "__main__":
    unittest.main()
