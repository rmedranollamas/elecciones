"""Security regression tests for CI/CD workflows, supply chain, and repository hygiene.

Covers audit findings SEC-001, SEC-002, SEC-006, SEC-007, SEC-012, SEC-021, and SEC-022 using
only the Python standard library so tests execute cleanly inside the locked project environment.
"""

from __future__ import annotations

import re
import subprocess
import tomllib
from dataclasses import dataclass
from typing import Any

import pytest

from elecciones.config import BLACKOUT_END_CET, BLACKOUT_START_CET, get_repo_root

_SHA_PIN_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")
_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
_STEP_USES_RE = re.compile(r"^\s*(?:-\s+)?uses:\s*([^\s#]+)")
_KEY_VAL_RE = re.compile(r"^(\s*)(?:-\s+)?([A-Za-z0-9_.-]+):\s*(.*)$")
_MIN_VER_RE = re.compile(r">=\s*(\d+(?:\.\d+)*)")


@dataclass(frozen=True, slots=True)
class _ParsedStep:
    name: str
    uses: str | None
    with_args: dict[str, str]
    env_vars: dict[str, str]
    run_block: str


@dataclass(frozen=True, slots=True)
class _ParsedJob:
    job_id: str
    runs_on: str | None
    timeout_minutes: int | None
    if_cond: str | None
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


def _top_level_keys(text: str) -> set[str]:
    keys: set[str] = set()
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#") or _indent_of(line) != 0:
            continue
        m = re.match(r"^([A-Za-z0-9_.-]+):", line)
        if m:
            keys.add(m.group(1))
    return keys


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
    if_cond: str | None = None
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
            elif stripped.startswith("if:"):
                raw_if = stripped.split(":", 1)[1].strip()
                if raw_if in {">", ">-", "|", "|-"}:
                    if_parts: list[str] = []
                    idx += 1
                    while idx < len(lines):
                        sub = lines[idx]
                        if (
                            sub.strip()
                            and not sub.lstrip().startswith("#")
                            and _indent_of(sub) <= 4
                        ):
                            break
                        if_parts.append(sub.strip())
                        idx += 1
                    if_cond = " ".join(p for p in if_parts if p)
                    continue
                if_cond = _strip_quotes(raw_if)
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
        if_cond=if_cond,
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
    env_vars: dict[str, str] = {}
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
            elif key in {"with", "env"}:
                target_map = with_args if key == "with" else env_vars
                idx += 1
                while idx < len(chunk):
                    sub = chunk[idx]
                    if sub.strip() and not sub.lstrip().startswith("#") and _indent_of(sub) <= 8:
                        break
                    sub_m = _KEY_VAL_RE.match(sub)
                    if sub_m and _indent_of(sub) >= 10:
                        target_map[sub_m.group(2)] = _strip_quotes(sub_m.group(3))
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
        env_vars=env_vars,
        run_block="\n".join(run_parts),
    )


def _parse_simple_yaml_mapping(lines: list[str]) -> dict[str, Any]:
    """Parse indentation-based YAML subset (mappings, scalar lists, nested dicts/lists)."""

    def _clean_lines(raw_lines: list[str]) -> list[tuple[int, str]]:
        cleaned: list[tuple[int, str]] = []
        for raw in raw_lines:
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            cleaned.append((_indent_of(raw), stripped))
        return cleaned

    items = _clean_lines(lines)

    def _parse_block(pos: int, min_indent: int) -> tuple[Any, int]:
        if pos >= len(items):
            return {}, pos
        if items[pos][1].startswith("- "):
            lst: list[Any] = []
            list_indent = items[pos][0]
            while (
                pos < len(items)
                and items[pos][0] == list_indent
                and items[pos][1].startswith("- ")
            ):
                rest = items[pos][1][2:].strip()
                if ":" in rest and not rest.startswith(('"', "'")):
                    key, _, val = rest.partition(":")
                    entry: dict[str, Any] = {}
                    val_s = val.strip()
                    if val_s:
                        entry[key.strip()] = _strip_quotes(val_s)
                        pos += 1
                    else:
                        pos += 1
                        if pos < len(items) and items[pos][0] > list_indent:
                            sub_val, pos = _parse_block(pos, items[pos][0])
                            entry[key.strip()] = sub_val
                    while pos < len(items) and items[pos][0] > list_indent:
                        sub_indent = items[pos][0]
                        sub_line = items[pos][1]
                        if ":" in sub_line:
                            sk, _, sv = sub_line.partition(":")
                            sk = sk.strip()
                            sv_s = sv.strip()
                            pos += 1
                            if sv_s:
                                entry[sk] = _strip_quotes(sv_s)
                            elif pos < len(items) and items[pos][0] > sub_indent:
                                entry[sk], pos = _parse_block(pos, items[pos][0])
                            else:
                                entry[sk] = {}
                        else:
                            pos += 1
                    lst.append(entry)
                else:
                    lst.append(_strip_quotes(rest))
                    pos += 1
            return lst, pos

        mapping: dict[str, Any] = {}
        while pos < len(items) and items[pos][0] >= min_indent:
            cur_indent, line = items[pos]
            if cur_indent > min_indent:
                break
            if line.startswith("- ") or ":" not in line:
                break
            key, _, val = line.partition(":")
            key = key.strip()
            val_s = val.strip()
            pos += 1
            if val_s:
                mapping[key] = _strip_quotes(val_s)
            elif pos < len(items) and items[pos][0] > cur_indent:
                sub_val, pos = _parse_block(pos, items[pos][0])
                mapping[key] = sub_val
            else:
                mapping[key] = {}
        return mapping, pos

    if not items:
        return {}
    parsed, _ = _parse_block(0, items[0][0])
    return parsed if isinstance(parsed, dict) else {}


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
    on_parsed = _parse_simple_yaml_mapping(_extract_top_level_block(workflow_text, "on"))
    dispatch = on_parsed.get("workflow_dispatch")
    if not isinstance(dispatch, dict):
        return ["missing workflow_dispatch definition"]
    inputs = dispatch.get("inputs")
    if not isinstance(inputs, dict) or not isinstance(inputs.get("cycle"), dict):
        return ["missing workflow_dispatch inputs.cycle definition"]

    cycle_cfg = inputs["cycle"]
    violations: list[str] = []
    if cycle_cfg.get("type") != "choice":
        violations.append("inputs.cycle must use type: choice")
    options = cycle_cfg.get("options", [])
    if options != ["next", "2026-11"]:
        violations.append(
            f"inputs.cycle options must be exactly ['next', '2026-11'], got {options!r}"
        )
    return violations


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

    # SEC-002: Pre-publish pytest verification runs before artifact/pages uploads.
    build_steps = jobs["build"].steps
    pytest_idx = next(
        (i for i, s in enumerate(build_steps) if "uv run pytest" in s.run_block),
        None,
    )
    upload_indices = [
        i
        for i, s in enumerate(build_steps)
        if s.uses
        and s.uses.startswith(("actions/upload-artifact@", "actions/upload-pages-artifact@"))
    ]
    assert pytest_idx is not None and upload_indices
    assert pytest_idx < min(upload_indices)
    assert "test_security_" in build_steps[pytest_idx].run_block

    # SEC-006: Disable cache persistence; use uv run rather than system python3 or pinned 3.11.
    uv_steps = [s for s in build_steps if s.uses and s.uses.startswith("astral-sh/setup-uv@")]
    assert len(uv_steps) == 1
    assert uv_steps[0].with_args.get("enable-cache") == "false"
    assert uv_steps[0].with_args.get("save-cache") == "false"
    for step in build_steps:
        assert not re.search(r"(?:^|\s)python3\s+-", step.run_block)
        assert not re.search(r"\buv\s+python\s+install\s+\d", step.run_block)
    summary_steps = [s for s in build_steps if "GITHUB_STEP_SUMMARY" in s.run_block]
    assert len(summary_steps) == 1
    assert "uv run --no-sync python" in summary_steps[0].run_block

    # SEC-001 & SEC-002: Commit job verifies artifact digest, main ref, no symlinks,
    # remote HEAD SHA, and pushes via ephemeral extraheader without git pull --rebase.
    commit_steps = jobs["commit"].steps
    dl_steps = [
        s for s in commit_steps if s.uses and s.uses.startswith("actions/download-artifact@")
    ]
    assert len(dl_steps) == 1
    assert dl_steps[0].with_args.get("digest-mismatch") == "error"

    commit_script = "\n".join(s.run_block for s in commit_steps if s.run_block)
    assert re.search(r"refs/heads/main", commit_script)
    assert re.search(r"-type\s+l", commit_script)
    assert re.search(r"git\s+rev-parse\s+FETCH_HEAD", commit_script)
    assert "http.https://github.com/.extraheader" in commit_script
    assert "git pull --rebase" not in commit_script

    # SEC-007: Workflow cycle input uses strict choices and never treats '29n' as valid.
    assert validate_cycle_dispatch_input(wf_text) == []
    assert not re.search(r'cycle\s*==\s*["\']29n["\']', summary_steps[0].run_block)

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

    # SEC-012: ci.yml has top-level concurrency, read-only permissions, and scheduled audit.
    assert {"concurrency", "permissions", "on", "jobs"} <= _top_level_keys(ci_text)
    ci_on = _parse_simple_yaml_mapping(_extract_top_level_block(ci_text, "on"))
    assert "schedule" in ci_on and isinstance(ci_on["schedule"], list)
    assert any("cron" in entry for entry in ci_on["schedule"] if isinstance(entry, dict))

    ci_jobs = {job.job_id: job for job in _parse_workflow_jobs(ci_text)}
    assert set(ci_jobs.keys()) == {"test-and-lint", "dependency-review"}
    assert ci_jobs["test-and-lint"].permissions == {"contents": "read"}
    assert ci_jobs["dependency-review"].permissions == {"contents": "read"}
    assert ci_jobs["dependency-review"].if_cond is not None
    assert "pull_request" in ci_jobs["dependency-review"].if_cond

    test_steps = ci_jobs["test-and-lint"].steps
    assert any(s.env_vars.get("UV_MALWARE_CHECK") == "1" for s in test_steps)
    assert any("uv audit --locked" in s.run_block for s in test_steps)
    assert not any(re.search(r"\buv\s+python\s+install\s+\d", s.run_block) for s in test_steps)

    dep_review_steps = [
        s
        for s in ci_jobs["dependency-review"].steps
        if s.uses and s.uses.startswith("actions/dependency-review-action@")
    ]
    assert len(dep_review_steps) == 1
    assert "fail-on-severity" in dep_review_steps[0].with_args

    # SEC-007 & SEC-022: pages.yml aligns half-open blackout window and stages non-docs path.
    pages_jobs = {job.job_id: job for job in _parse_workflow_jobs(pages_text)}
    assert set(pages_jobs.keys()) == {"build", "deploy"}
    blackout_script = "\n".join(s.run_block for s in pages_jobs["build"].steps)
    expected_start = BLACKOUT_START_CET.strftime("%Y-%m-%dT%H:%M:%S")
    expected_end = BLACKOUT_END_CET.strftime("%Y-%m-%dT%H:%M:%S")
    assert expected_start in blackout_script and expected_end in blackout_script

    upload_pages = [
        s
        for s in pages_jobs["build"].steps
        if s.uses and s.uses.startswith("actions/upload-pages-artifact@")
    ]
    assert len(upload_pages) == 1
    assert upload_pages[0].with_args.get("path", "") not in {"", "docs", "docs/"}

    cfg_pages = [
        s
        for s in pages_jobs["deploy"].steps
        if s.uses and s.uses.startswith("actions/configure-pages@")
    ]
    assert len(cfg_pages) == 1
    assert "enablement" not in cfg_pages[0].with_args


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

    # SEC-012: Structural Dependabot validation (no unsupported dependency-type in groups).
    dep_cfg = _parse_simple_yaml_mapping(
        (root / ".github" / "dependabot.yml").read_text(encoding="utf-8").splitlines()
    )
    assert dep_cfg.get("version") == "2"
    updates = dep_cfg.get("updates")
    assert isinstance(updates, list) and len(updates) >= 2
    ecosystems = {u.get("package-ecosystem") for u in updates if isinstance(u, dict)}
    assert {"uv", "github-actions"} <= ecosystems

    for update in updates:
        assert isinstance(update, dict)
        pr_limit = int(update.get("open-pull-requests-limit", 0))
        assert 1 <= pr_limit <= 10
        cooldown = update.get("cooldown", {})
        assert isinstance(cooldown, dict) and int(cooldown.get("default-days", 0)) >= 7
        commit_msg = update.get("commit-message", {})
        assert isinstance(commit_msg, dict) and bool(commit_msg.get("prefix"))
        groups = update.get("groups", {})
        assert isinstance(groups, dict) and len(groups) >= 1
        for group_name, group_cfg in groups.items():
            assert isinstance(group_cfg, dict), f"Invalid group {group_name}"
            assert "dependency-type" not in group_cfg
            assert isinstance(group_cfg.get("patterns"), list) and group_cfg["patterns"]
            assert isinstance(group_cfg.get("update-types"), list) and group_cfg["update-types"]

    # SEC-012: SECURITY.md present with private advisory reporting link.
    sec_md_path = root / "SECURITY.md"
    assert sec_md_path.is_file()
    sec_md = sec_md_path.read_text(encoding="utf-8")
    assert "security/advisories/new" in sec_md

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
