"""Security regression tests for CI/CD workflows, supply chain, and published dashboard integrity.

Covers audit findings SEC-001, SEC-002, SEC-006, SEC-007, SEC-012, SEC-021, and SEC-022 using
only the Python standard library so tests execute cleanly inside the locked project environment.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import subprocess
import tomllib
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any

import pytest

from elecciones.config import get_repo_root

_SHA_PIN_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")
_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
_STEP_USES_RE = re.compile(r"^\s*(?:-\s+)?uses:\s*([^\s#]+)")
_KEY_VAL_RE = re.compile(r"^(\s*)(?:-\s+)?([A-Za-z0-9_.-]+):\s*(.*)$")
_EXTERNAL_URL_RE = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
_MIN_VER_RE = re.compile(r">=\s*(\d+(?:\.\d+)*)")


@dataclass(frozen=True, slots=True)
class _ParsedStep:
    name: str
    uses: str | None
    with_args: dict[str, str]
    run_block: str


@dataclass(frozen=True, slots=True)
class _ParsedJob:
    job_id: str
    runs_on: str | None
    timeout_minutes: int | None
    permissions: dict[str, str]
    steps: tuple[_ParsedStep, ...]
    raw_text: str


def _strip_quotes(value: str) -> str:
    cleaned = value.split("#", 1)[0].strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
        return cleaned[1:-1]
    return cleaned


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _extract_top_level_block(text: str, key: str) -> list[str]:
    lines = text.splitlines()
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if re.match(rf"^{re.escape(key)}:\s*(?:#.*)?$", line):
            start_idx = idx + 1
            break
    if start_idx is None:
        return []
    out: list[str] = []
    for line in lines[start_idx:]:
        if line.strip() and not line.lstrip().startswith("#") and _indent_of(line) == 0:
            break
        out.append(line)
    return out


def _parse_workflow_jobs(text: str) -> list[_ParsedJob]:
    job_lines = _extract_top_level_block(text, "jobs")
    if not job_lines:
        return []

    job_slices: list[tuple[str, list[str]]] = []
    current_id: str | None = None
    current_buf: list[str] = []
    for line in job_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            if current_id is not None:
                current_buf.append(line)
            continue
        if _indent_of(line) == 2 and stripped.endswith(":"):
            if current_id is not None:
                job_slices.append((current_id, current_buf))
            current_id = stripped[:-1].strip()
            current_buf = []
        elif current_id is not None:
            current_buf.append(line)
    if current_id is not None:
        job_slices.append((current_id, current_buf))

    return [_parse_single_job(jid, lines) for jid, lines in job_slices]


def _parse_single_job(job_id: str, lines: list[str]) -> _ParsedJob:
    runs_on: str | None = None
    timeout_minutes: int | None = None
    permissions: dict[str, str] = {}
    steps_lines: list[str] = []

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        indent = _indent_of(line)
        if indent == 4:
            if stripped.startswith("runs-on:"):
                runs_on = _strip_quotes(stripped.split(":", 1)[1])
            elif stripped.startswith("timeout-minutes:"):
                raw_t = _strip_quotes(stripped.split(":", 1)[1])
                timeout_minutes = int(raw_t) if raw_t.isdigit() else None
            elif stripped.startswith("permissions:"):
                inline = _strip_quotes(stripped.split(":", 1)[1])
                if inline:
                    permissions["__all__"] = inline
                idx += 1
                while idx < len(lines):
                    sub = lines[idx]
                    if sub.strip() and not sub.lstrip().startswith("#") and _indent_of(sub) <= 4:
                        break
                    m = _KEY_VAL_RE.match(sub)
                    if m and _indent_of(sub) == 6:
                        permissions[m.group(2)] = _strip_quotes(m.group(3))
                    idx += 1
                continue
            elif stripped == "steps:":
                idx += 1
                while idx < len(lines):
                    sub = lines[idx]
                    if sub.strip() and not sub.lstrip().startswith("#") and _indent_of(sub) <= 4:
                        break
                    steps_lines.append(sub)
                    idx += 1
                continue
        idx += 1

    return _ParsedJob(
        job_id=job_id,
        runs_on=runs_on,
        timeout_minutes=timeout_minutes,
        permissions=permissions,
        steps=tuple(_parse_steps(steps_lines)),
        raw_text="\n".join(lines),
    )


def _parse_steps(lines: list[str]) -> list[_ParsedStep]:
    chunks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if _indent_of(line) == 6 and line.lstrip().startswith("- "):
            if current:
                chunks.append(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        chunks.append(current)
    return [_parse_single_step(chunk) for chunk in chunks]


def _parse_single_step(chunk: list[str]) -> _ParsedStep:
    name = ""
    uses: str | None = None
    with_args: dict[str, str] = {}
    run_parts: list[str] = []

    idx = 0
    while idx < len(chunk):
        line = chunk[idx]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        m_uses = _STEP_USES_RE.match(line)
        if m_uses and _indent_of(line) in {6, 8}:
            uses = _strip_quotes(m_uses.group(1))
            idx += 1
            continue
        m_kv = _KEY_VAL_RE.match(line)
        if m_kv and _indent_of(line) in {6, 8}:
            key = m_kv.group(2)
            val = m_kv.group(3).strip()
            if key == "name":
                name = _strip_quotes(val)
            elif key == "with":
                idx += 1
                while idx < len(chunk):
                    sub = chunk[idx]
                    if sub.strip() and not sub.lstrip().startswith("#") and _indent_of(sub) <= 8:
                        break
                    sub_m = _KEY_VAL_RE.match(sub)
                    if sub_m and _indent_of(sub) >= 10:
                        with_args[sub_m.group(2)] = _strip_quotes(sub_m.group(3))
                    idx += 1
                continue
            elif key == "run":
                if val and val not in {"|", "|-", ">", ">-"}:
                    run_parts.append(val)
                idx += 1
                while idx < len(chunk):
                    sub = chunk[idx]
                    if sub.strip() and not sub.lstrip().startswith("#") and _indent_of(sub) <= 8:
                        break
                    run_parts.append(sub)
                    idx += 1
                continue
        idx += 1

    return _ParsedStep(
        name=name,
        uses=uses,
        with_args=with_args,
        run_block="\n".join(run_parts),
    )


def validate_workflow_security(workflow_text: str, filename: str) -> list[str]:
    """Validate workflow-level security invariants (SEC-001, SEC-006, SEC-012, SEC-022)."""
    violations: list[str] = []
    jobs = _parse_workflow_jobs(workflow_text)
    if not jobs:
        return [f"{filename}: no jobs discovered"]

    for job in jobs:
        if job.runs_on is None or "latest" in job.runs_on:
            violations.append(
                f"{filename}:{job.job_id}: floating or missing runs-on ({job.runs_on!r})"
            )
        if job.timeout_minutes is None or not (1 <= job.timeout_minutes <= 60):
            violations.append(
                f"{filename}:{job.job_id}: missing or unbounded timeout-minutes "
                f"({job.timeout_minutes!r})"
            )

        has_contents_write = job.permissions.get("contents") == "write" or (
            job.permissions.get("__all__") == "write-all"
        )

        for step in job.steps:
            if step.uses is not None:
                if not _SHA_PIN_RE.match(step.uses):
                    violations.append(
                        f"{filename}:{job.job_id}: action not pinned to 40-char SHA: {step.uses}"
                    )
                action_repo = step.uses.split("@", 1)[0]
                if action_repo == "actions/checkout" and (
                    step.with_args.get("persist-credentials") != "false"
                ):
                    violations.append(
                        f"{filename}:{job.job_id}: actions/checkout missing "
                        f"persist-credentials: false"
                    )
                if action_repo == "astral-sh/setup-uv":
                    uv_ver = step.with_args.get("version", "")
                    if not _SEMVER_RE.match(uv_ver):
                        violations.append(
                            f"{filename}:{job.job_id}: setup-uv missing explicit semver version "
                            f"({uv_ver!r})"
                        )
                    if step.with_args.get("require-checksums") != "true":
                        violations.append(
                            f"{filename}:{job.job_id}: setup-uv missing require-checksums: true"
                        )
                if action_repo == "actions/configure-pages" and "enablement" in step.with_args:
                    violations.append(
                        f"{filename}:{job.job_id}: configure-pages must not set no-op enablement"
                    )
                if action_repo == "actions/upload-pages-artifact" and (
                    step.with_args.get("path") == "docs"
                ):
                    violations.append(
                        f"{filename}:{job.job_id}: upload-pages-artifact must stage index.html "
                        "only, not raw docs/"
                    )

            if has_contents_write:
                lowered = step.run_block.lower()
                violations.extend(
                    f"{filename}:{job.job_id}: contents:write job executes forbidden "
                    f"command {forbidden!r}"
                    for forbidden in ("elecciones run-all", "pytest", "uv run", "uv sync")
                    if forbidden in lowered
                )
                if step.uses and step.uses.startswith("astral-sh/setup-uv"):
                    violations.append(
                        f"{filename}:{job.job_id}: contents:write job must not install uv"
                    )

            if "git pull --rebase" in step.run_block:
                violations.append(
                    f"{filename}:{job.job_id}: forbidden post-test git pull --rebase"
                )

    return violations


def validate_cycle_dispatch_input(workflow_text: str) -> list[str]:
    """Validate workflow_dispatch inputs.cycle is a strict choice restricted to next & 2026-11."""
    on_block = "\n".join(_extract_top_level_block(workflow_text, "on"))
    m_cycle = re.search(
        r"(?:^|\n)      cycle:\s*\n((?:        [^\n]*\n?)*)",
        on_block,
    )
    if m_cycle is None:
        return ["missing workflow_dispatch inputs.cycle definition"]

    cycle_body = m_cycle.group(1)
    violations: list[str] = []
    if not re.search(r"^\s+type:\s*choice\b", cycle_body, re.MULTILINE):
        violations.append("inputs.cycle must use type: choice")
    options = [
        _strip_quotes(opt)
        for opt in re.findall(r"^\s+-\s+(.+)$", cycle_body, re.MULTILINE)
    ]
    if options != ["next", "2026-11"]:
        violations.append(
            f"inputs.cycle options must be exactly ['next', '2026-11'], got {options!r}"
        )
    return violations


class _DashboardHTMLInspector(HTMLParser):
    """Stdlib HTML parser extracting CSP meta directives and script elements."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.csp_values: list[str] = []
        self.scripts: list[tuple[dict[str, str], str]] = []
        self.unclosed_script: bool = False
        self._script_attrs: dict[str, str] = {}
        self._script_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag_l == "meta" and attr_map.get("http-equiv", "").lower() == "content-security-policy":
            self.csp_values.append(attr_map.get("content", ""))
        elif tag_l == "script":
            self.unclosed_script = True
            self._script_attrs = attr_map
            self._script_chunks = []

    def handle_data(self, data: str) -> None:
        if self.unclosed_script:
            self._script_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self.unclosed_script:
            self.scripts.append((self._script_attrs, "".join(self._script_chunks)))
            self.unclosed_script = False
            self._script_attrs = {}
            self._script_chunks = []


def validate_published_dashboard_html(html: str) -> dict[str, Any]:
    """Verify CSP SHA-256 hash, embedded JSON payload, and zero external URLs/Jinja leakage."""
    if "__ELECCIONES_CSP_SHA256__" in html:
        raise ValueError("Unreplaced __ELECCIONES_CSP_SHA256__ placeholder found in HTML")
    if "{{" in html or "{%" in html:
        raise ValueError("Raw Jinja2 delimiter found in rendered HTML")

    ext_urls = _EXTERNAL_URL_RE.findall(html)
    if ext_urls:
        raise ValueError(f"External URL(s) detected in zero-CDN static dashboard: {ext_urls[:3]}")

    inspector = _DashboardHTMLInspector()
    inspector.feed(html)
    inspector.close()
    if inspector.unclosed_script:
        raise ValueError("Unclosed <script> tag found in rendered HTML")

    if len(inspector.csp_values) != 1:
        raise ValueError(
            f"Missing Content-Security-Policy meta tag (found {len(inspector.csp_values)})"
        )
    csp_value = inspector.csp_values[0]
    for required_directive in (
        "default-src 'none'",
        "connect-src 'none'",
        "base-uri 'none'",
        "form-action 'none'",
    ):
        if required_directive not in csp_value:
            raise ValueError(f"CSP missing required directive: {required_directive}")

    hash_match = re.search(r"script-src\s+'(sha256-[A-Za-z0-9+/=]+)'", csp_value)
    if hash_match is None:
        raise ValueError("CSP missing script-src SHA-256 hash directive")
    declared_hash = hash_match.group(1)

    executable_scripts: list[str] = []
    data_scripts: list[str] = []
    for attrs, body in inspector.scripts:
        if "src" in attrs:
            raise ValueError(f"Unexpected external script src attribute: {attrs['src']!r}")
        if (
            attrs.get("id") == "elecciones-data"
            and attrs.get("type", "").lower() == "application/json"
        ):
            data_scripts.append(body)
        else:
            executable_scripts.append(body)

    if len(executable_scripts) != 1:
        raise ValueError(
            f"Expected exactly 1 inline executable <script> block, found {len(executable_scripts)}"
        )

    actual_digest = base64.b64encode(
        hashlib.sha256(executable_scripts[0].encode("utf-8")).digest()
    ).decode("ascii")
    actual_hash = f"sha256-{actual_digest}"
    if declared_hash != actual_hash:
        raise ValueError(
            f"CSP script-src hash mismatch: declared {declared_hash}, computed {actual_hash}"
        )

    if len(data_scripts) != 1:
        raise ValueError(
            f"Missing embedded elecciones-data JSON script element (found {len(data_scripts)})"
        )
    raw_json = data_scripts[0]
    if "</script" in raw_json.lower():
        raise ValueError("Unescaped </script> sequence inside embedded JSON payload")

    def _reject_nonfinite(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant in embedded payload: {token}")

    payload = json.loads(raw_json, parse_constant=_reject_nonfinite)
    if not isinstance(payload, dict):
        raise ValueError("Embedded elecciones-data payload must be a JSON object")
    required_keys = {"metadata", "national", "constituencies", "investiture", "party_order"}
    missing = required_keys - set(payload.keys())
    if missing:
        raise ValueError(f"Embedded elecciones-data payload missing keys: {sorted(missing)}")
    return payload


def _parse_version_tuple(raw: str) -> tuple[int, ...]:
    return tuple(int(part) for part in raw.split("."))


def test_all_workflows_satisfy_security_policy() -> None:
    """Legitimate-use check: every repository workflow passes SEC-001/006/012/022 checks."""
    workflows_dir = get_repo_root() / ".github" / "workflows"
    workflow_files = sorted(workflows_dir.glob("*.yml"))
    assert len(workflow_files) >= 3

    all_violations: list[str] = []
    for wf_path in workflow_files:
        all_violations.extend(
            validate_workflow_security(wf_path.read_text(encoding="utf-8"), wf_path.name)
        )
    assert all_violations == [], f"Workflow security violations: {all_violations}"


@pytest.mark.parametrize(
    ("bad_yaml", "expected_fragment"),
    [
        (
            """
name: Bad Checkout
on: push
jobs:
  build:
    runs-on: ubuntu-24.04
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
""",
            "persist-credentials: false",
        ),
        (
            """
name: Privileged Build
on: push
jobs:
  update:
    runs-on: ubuntu-24.04
    timeout-minutes: 10
    permissions:
      contents: write
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
        with:
          persist-credentials: false
      - run: uv run elecciones run-all
""",
            "contents:write job executes forbidden command",
        ),
        (
            """
name: Tag Pinned Action
on: push
jobs:
  lint:
    runs-on: ubuntu-24.04
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@v7
        with:
          persist-credentials: false
""",
            "not pinned to 40-char SHA",
        ),
        (
            """
name: Missing Timeout
on: push
jobs:
  lint:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
        with:
          persist-credentials: false
""",
            "timeout-minutes",
        ),
        (
            """
name: Floating Runner And Rebase
on: push
jobs:
  commit:
    runs-on: ubuntu-latest
    timeout-minutes: 10
    steps:
      - run: git pull --rebase origin main
""",
            "floating or missing runs-on",
        ),
    ],
)
def test_workflow_validator_rejects_insecure_patterns(
    bad_yaml: str,
    expected_fragment: str,
) -> None:
    """Negative security tests confirming workflow validator catches SEC-001/002/006/012 bugs."""
    violations = validate_workflow_security(bad_yaml, "synthetic.yml")
    assert any(expected_fragment in msg for msg in violations), (
        f"Expected violation matching {expected_fragment!r}, got {violations}"
    )


def test_update_forecast_workflow_split_cycle_choice_and_ephemeral_push() -> None:
    """Verify SEC-001, SEC-002, SEC-006, SEC-007, and SEC-022 invariants in update_forecast.yml."""
    wf_text = (
        get_repo_root() / ".github" / "workflows" / "update_forecast.yml"
    ).read_text(encoding="utf-8")
    jobs = {job.job_id: job for job in _parse_workflow_jobs(wf_text)}

    assert set(jobs.keys()) == {"build", "commit", "deploy"}
    assert jobs["build"].permissions == {"contents": "read"}
    assert jobs["commit"].permissions == {"contents": "write"}
    assert jobs["deploy"].permissions == {"pages": "write", "id-token": "write"}

    # SEC-002: Expanded pre-publish test gate runs before artifact upload.
    build_text = jobs["build"].raw_text
    for required_test in (
        "tests/test_dashboard_cli.py",
        "tests/test_security_lifecycle.py",
        "tests/test_frontend_modules.py",
        "tests/test_security_cicd.py",
    ):
        assert required_test in build_text

    # SEC-006: Build disables cache persistence and uses uv run python instead of system python3.
    uv_steps = [
        s for s in jobs["build"].steps if s.uses and s.uses.startswith("astral-sh/setup-uv@")
    ]
    assert len(uv_steps) == 1
    assert uv_steps[0].with_args.get("enable-cache") == "false"
    assert uv_steps[0].with_args.get("save-cache") == "false"
    assert "python3 -" not in build_text
    assert "uv run --no-sync python" in build_text
    assert "uv python install\n" in build_text
    assert "uv python install 3.11" not in build_text

    # SEC-001 & SEC-002: Isolated commit job enforces main ref, no symlinks, drift check,
    # explicit allowlist, and ephemeral push header without git pull --rebase.
    commit_text = jobs["commit"].raw_text
    assert 'EXPECTED_REF}" != "refs/heads/main"' in commit_text
    assert "find \"$BUNDLE_DIR\" -type l" in commit_text
    assert 'REMOTE_SHA" != "$EXPECTED_SHA"' in commit_text
    assert "http.https://github.com/.extraheader=" in commit_text
    assert "git pull --rebase" not in wf_text

    # SEC-007: Workflow cycle input uses strict choice options and Step Summary checks "2026-11".
    assert validate_cycle_dispatch_input(wf_text) == []
    assert 'if cycle == "2026-11"' in build_text
    assert 'if cycle == "29n"' not in build_text

    # Negative check: free-form string input or alias option must be rejected.
    bad_string_cycle = wf_text.replace("type: choice", "type: string", 1)
    assert any(
        "type: choice" in msg for msg in validate_cycle_dispatch_input(bad_string_cycle)
    )
    bad_alias_cycle = wf_text.replace('- "2026-11"', '- "29n"', 1)
    assert any(
        "options must be exactly" in msg for msg in validate_cycle_dispatch_input(bad_alias_cycle)
    )


def test_ci_and_pages_workflows_security_controls() -> None:
    """Verify SEC-006, SEC-007, SEC-012, and SEC-022 controls in ci.yml and pages.yml."""
    wf_dir = get_repo_root() / ".github" / "workflows"
    ci_text = (wf_dir / "ci.yml").read_text(encoding="utf-8")
    pages_text = (wf_dir / "pages.yml").read_text(encoding="utf-8")

    # SEC-012: ci.yml has concurrency, weekly schedule, malware check, uv audit, dependency review.
    assert "concurrency:" in ci_text
    assert "schedule:" in ci_text
    assert "cron:" in ci_text
    assert 'UV_MALWARE_CHECK: "1"' in ci_text
    assert "uv audit --locked --ignore-until-fixed GHSA-g36m-r6gw-cj73" in ci_text
    assert "actions/dependency-review-action@" in ci_text
    assert "github.event_name == 'pull_request'" in ci_text
    assert "uv python install 3.11" not in ci_text

    # SEC-007 & SEC-022: pages.yml aligns half-open blackout window and stages only index.html.
    assert "2026-11|2026-11-24T00:00:00|2026-11-29T20:00:00" in pages_text
    assert "pages_site/index.html" in pages_text
    assert "enablement:" not in pages_text


def test_committed_docs_index_html_integrity_legitimate() -> None:
    """Legitimate-use SEC-002 check: committed docs/index.html satisfies CSP & JSON invariants."""
    index_path = get_repo_root() / "docs" / "index.html"
    assert index_path.is_file() and not index_path.is_symlink()
    payload = validate_published_dashboard_html(index_path.read_text(encoding="utf-8"))
    assert "as_of_date" in payload["metadata"]
    assert len(payload["constituencies"]) == 52


def test_dashboard_html_validator_rejects_tampered_copies() -> None:
    """Negative SEC-002 checks: 1-byte script tamper, missing CSP, external URL, Jinja leak."""
    index_path = get_repo_root() / "docs" / "index.html"
    original = index_path.read_text(encoding="utf-8")

    # 1. Mutate 1 byte inside the inline executable <script> body -> CSP hash MUST fail.
    mutated_script = original.replace('"use strict";', '"use strict"; ', 1)
    assert mutated_script != original
    with pytest.raises(ValueError, match="CSP script-src hash mismatch"):
        validate_published_dashboard_html(mutated_script)

    # 2. Remove CSP meta tag -> MUST fail.
    no_csp = original.replace('http-equiv="Content-Security-Policy"', 'name="removed-csp"', 1)
    assert no_csp != original
    with pytest.raises(ValueError, match="Missing Content-Security-Policy"):
        validate_published_dashboard_html(no_csp)

    # 3. Inject an external URL -> MUST fail.
    with_external = original.replace("</body>", '<img src="https://evil.example/x.png"></body>', 1)
    with pytest.raises(ValueError, match="External URL"):
        validate_published_dashboard_html(with_external)

    # 4. Inject raw Jinja delimiter -> MUST fail.
    with_jinja = original.replace("</body>", "<div>{{ leaked }}</div></body>", 1)
    with pytest.raises(ValueError, match="Raw Jinja2 delimiter"):
        validate_published_dashboard_html(with_jinja)

    # 5. Corrupt embedded JSON payload -> MUST fail.
    bad_json = original.replace(
        '<script id="elecciones-data" type="application/json">{',
        '<script id="elecciones-data" type="application/json">{invalid',
        1,
    )
    with pytest.raises(json.JSONDecodeError):
        validate_published_dashboard_html(bad_json)

    # 6. Inject extra inline script with whitespace-padded closing tag -> MUST fail.
    extra_script = original.replace("</body>", "<script>void 0;</script ></body>", 1)
    with pytest.raises(ValueError, match="Expected exactly 1 inline executable"):
        validate_published_dashboard_html(extra_script)


def test_python_version_and_pyproject_security_floors() -> None:
    """Verify SEC-006 and SEC-021 pinned Python, patched floors, and hatchling build hash."""
    root = get_repo_root()
    py_ver_path = root / ".python-version"
    assert py_ver_path.is_file()
    pinned_py = py_ver_path.read_text(encoding="utf-8").strip()
    assert _SEMVER_RE.match(pinned_py)
    assert _parse_version_tuple(pinned_py) >= (3, 11, 18)

    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))

    # SEC-021: requires-python floor >= 3.11.18
    req_py = pyproject["project"]["requires-python"]
    py_match = _MIN_VER_RE.search(req_py)
    assert py_match is not None
    assert _parse_version_tuple(py_match.group(1)) >= (3, 11, 18)

    # SEC-006: hatchling floor >= 1.33.0 and SHA-256 build-constraint-dependencies
    build_reqs: list[str] = pyproject["build-system"]["requires"]
    hatch_spec = next((r for r in build_reqs if r.startswith("hatchling")), None)
    assert hatch_spec is not None
    hatch_match = _MIN_VER_RE.search(hatch_spec)
    assert hatch_match is not None
    assert _parse_version_tuple(hatch_match.group(1)) >= (1, 33, 0)

    build_constraints: list[Any] = pyproject["tool"]["uv"]["build-constraint-dependencies"]
    hatch_constraint = next(
        (
            c
            for c in build_constraints
            if isinstance(c, dict) and str(c.get("requirement", "")).startswith("hatchling==")
        ),
        None,
    )
    assert hatch_constraint is not None
    hashes = hatch_constraint.get("hashes", [])
    assert isinstance(hashes, list) and len(hashes) >= 1
    assert all(
        isinstance(h, str) and re.match(r"^sha256:[0-9a-f]{64}$", h) for h in hashes
    )

    # SEC-021: minimum patched runtime & dev floors
    all_specs = [
        *pyproject["project"]["dependencies"],
        *pyproject["dependency-groups"]["dev"],
    ]
    expected_floors = {
        "jinja2": (3, 1, 6),
        "lxml": (6, 2, 1),
        "numpy": (2, 3, 5),
        "pytest": (9, 0, 3),
    }
    for pkg, min_ver in expected_floors.items():
        spec = next((s for s in all_specs if re.match(rf"^{re.escape(pkg)}[><=~!]", s)), None)
        assert spec is not None, f"Missing dependency specification for {pkg}"
        ver_m = _MIN_VER_RE.search(spec)
        assert ver_m is not None, f"Missing lower bound for {pkg}: {spec}"
        assert _parse_version_tuple(ver_m.group(1)) >= min_ver, (
            f"{pkg} floor {ver_m.group(1)} is below required minimum {min_ver}"
        )


def test_dependabot_security_md_and_gitignore_hygiene() -> None:
    """Verify SEC-012 Dependabot/SECURITY.md and SEC-022 .gitignore secret patterns."""
    root = get_repo_root()

    # SEC-012: Dependabot hardening (no unsupported dependency-type in uv groups).
    dep_text = (root / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    assert 'package-ecosystem: "uv"' in dep_text
    assert 'package-ecosystem: "github-actions"' in dep_text
    assert "open-pull-requests-limit: 10" in dep_text
    assert "default-days: 7" in dep_text
    assert "commit-message:" in dep_text
    assert "groups:" in dep_text
    assert "patterns:" in dep_text
    assert "update-types:" in dep_text
    assert "dependency-type:" not in dep_text

    # SEC-012: SECURITY.md present with private reporting instructions.
    sec_md = (root / "SECURITY.md").read_text(encoding="utf-8")
    assert "security/advisories/new" in sec_md
    assert "Private Vulnerability Reporting" in sec_md

    # SEC-022: .gitignore protects local secret/key/credential files.
    gitignore_lines = {
        line.strip()
        for line in (root / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    for required_pattern in (".env", ".env.*", "*.pem", "*.key", "*.p12", ".pypirc", ".netrc"):
        assert required_pattern in gitignore_lines

    # Live git check-ignore verification (both negative secret samples & legitimate tracked files).
    if (root / ".git").exists():
        for secret_sample in (
            ".env.local",
            "cert.pem",
            "private.key",
            "bundle.p12",
            ".pypirc",
            ".netrc",
        ):
            res = subprocess.run(
                ["git", "check-ignore", "--quiet", secret_sample],
                cwd=root,
                check=False,
            )
            assert res.returncode == 0, f"Expected .gitignore to ignore {secret_sample}"

        for tracked_file in ("pyproject.toml", "docs/index.html", "SECURITY.md"):
            res = subprocess.run(
                ["git", "check-ignore", "--quiet", tracked_file],
                cwd=root,
                check=False,
            )
            assert res.returncode == 1, f"Expected .gitignore NOT to ignore {tracked_file}"
