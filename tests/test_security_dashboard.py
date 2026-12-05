"""Security tests for dashboard and frontend hardening (SEC-004, SEC-015, SEC-016, INFO-001)."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from jinja2 import Environment, FileSystemLoader, select_autoescape

import elecciones.viz.dashboard as dash_mod
from elecciones.config import atomic_write_text, get_docs_dir, get_outputs_dir
from elecciones.models.pollster_ratings import POLLSTER_RATINGS_COLUMNS
from elecciones.schemas import ForecastBundle, SchemaValidationError
from elecciones.viz.dashboard import (
    _build_freshness_context,
    _load_ratings_csv,
    _safe_hex_color,
    _sanitize_display_text,
    generate_dashboard,
)

# ---------------------------------------------------------------------------
# SEC-004: Masthead / display-boundary sanitization & bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("40dB", "40dB"),
        ("El País", "El País"),
        ("elDiario.es", "elDiario.es"),
        ("A+M", "A+M"),
        ("Celeste-Tel", "Celeste-Tel"),
        ("SocioMétrica (El Español)", "SocioMétrica (El Español)"),
        ("40\x00dB\x07\x1f\x7f", "40dB"),
        ("El\u202e\u202a País\u202c\u2066\u2069\u200e\u200f", "El País"),
        ("https://evil.example/phish", ""),
        ("http://evil.example", ""),
        ("40dB https://evil.example/promo", ""),
        ("Visit WWW.EVIL.EXAMPLE now", ""),
        ("ht\u202etps://evil.example", ""),
        ("h\x00ttps://evil.example", ""),
        ("javascript:alert(1)", ""),
        ("\x00\x01\u202e   ", ""),
        (None, ""),
    ],
)
def test_sanitize_display_text_controls_bidi_urls_and_legitimate_names(
    raw: Any, expected: str
) -> None:
    assert _sanitize_display_text(raw) == expected


def test_sanitize_display_text_truncates_to_64_chars() -> None:
    exact = "A" * 64
    assert _sanitize_display_text(exact) == exact
    long_text = "P" * 500
    sanitized = _sanitize_display_text(long_text)
    assert len(sanitized) <= 64
    assert sanitized.endswith("…")


def test_build_freshness_context_sanitizes_and_caps_same_day_others() -> None:
    meta: dict[str, Any] = {
        "generated_at": "2026-12-05T12:00:00+01:00",
        "as_of_date": "2026-12-05",
        "election_date": "2026-11-29",
        "tracker_mode": True,
        "latest_poll": {
            "pollster": "40dB\u202e\x07 " + ("X" * 120),
            "media": "https://phish.example/login",
            "fieldwork_start": "2026-12-01",
            "fieldwork_end": "2026-12-04",
            "effective_date": "2026-12-04",
            "sample_size": 1500,
            "is_cis": False,
            "same_day_others": [
                "GAD3\x00 (ABC)",
                "https://evil.example/drop-me",
                "DYM\u202e (20minutos)",
                "Sigma Dos (El Mundo)",
                "SocioMétrica (El Español)",
                "Ipsos (La Vanguardia)",
            ],
        },
    }
    ctx = _build_freshness_context(meta)
    lp = ctx["latest_poll"]
    assert lp is not None
    assert len(lp["pollster"]) <= 64
    assert "\u202e" not in lp["pollster"]
    assert "\x07" not in lp["pollster"]
    assert lp["media"] == ""
    assert lp["same_day_others"] == [
        "GAD3 (ABC)",
        "DYM (20minutos)",
        "Sigma Dos (El Mundo)",
    ]
    assert lp["same_day_others_extra"] == 2


def test_generate_dashboard_masthead_rejects_url_pollster_and_caps_same_day_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_bundle = ForecastBundle.load_json(get_outputs_dir() / "forecast_29n.json")
    assert base_bundle.metadata.latest_poll is not None

    # 1. URL-bearing pollster is dropped cleanly from both masthead and embedded JSON
    base_bundle.metadata.latest_poll.clear()
    base_bundle.metadata.latest_poll.update(
        {
            "pollster": "https://phishing.example/poll",
            "media": "www.evil.example",
            "fieldwork_start": "2026-11-20",
            "fieldwork_end": "2026-11-23",
            "effective_date": "2026-11-23",
            "sample_size": 1000,
            "is_cis": False,
            "same_day_others": ["GAD3"],
        }
    )
    monkeypatch.setattr(ForecastBundle, "load_json", classmethod(lambda _cls, _p: base_bundle))

    out_url = tmp_path / "url_pollster.html"
    generate_dashboard(forecast_path=get_outputs_dir() / "forecast_29n.json", output_path=out_url)
    html_url = out_url.read_text(encoding="utf-8")
    assert "phishing.example" not in html_url
    assert "www.evil.example" not in html_url

    # 2. Control/bidi/oversized/excessive same_day_others sanitized & capped to 3 + (+N más)
    base_bundle.metadata.latest_poll.clear()
    base_bundle.metadata.latest_poll.update(
        {
            "pollster": "40dB\u202e\x1f" + ("Z" * 100),
            "media": "El País\u2066\x00 " + ("M" * 100),
            "fieldwork_start": "2026-11-20",
            "fieldwork_end": "2026-11-23",
            "effective_date": "2026-11-23",
            "sample_size": 2000,
            "is_cis": False,
            "same_day_others": [
                "GAD3 (ABC)",
                "DYM (20minutos)",
                "Sigma Dos (El Mundo)",
                "HIDDEN_FOURTH_POLLSTER",
                "HIDDEN_FIFTH_POLLSTER",
                "https://evil.example/ignored",
            ],
        }
    )

    out_noisy = tmp_path / "noisy_pollster.html"
    generate_dashboard(forecast_path=get_outputs_dir() / "forecast_29n.json", output_path=out_noisy)
    html_noisy = out_noisy.read_text(encoding="utf-8")
    assert "\u202e" not in html_noisy
    assert "\u2066" not in html_noisy
    assert "\x1f" not in html_noisy
    assert "\x00" not in html_noisy
    assert "evil.example" not in html_noisy
    assert "HIDDEN_FOURTH_POLLSTER" not in html_noisy
    assert "HIDDEN_FIFTH_POLLSTER" not in html_noisy
    assert "GAD3 (ABC), DYM (20minutos), Sigma Dos (El Mundo) (+2 más)" in html_noisy
    assert ("Z" * 80) not in html_noisy
    assert ("M" * 80) not in html_noisy


def test_masthead_template_directly_caps_same_day_others_defense_in_depth() -> None:
    templates_dir = Path(dash_mod.__file__).resolve().parent / "templates"
    env = Environment(
        loader=FileSystemLoader(str(templates_dir)),
        autoescape=select_autoescape(enabled_extensions=("html", "j2"), default=True),
    )
    tpl = env.get_template("partials/masthead.html.j2")
    rendered = tpl.render(
        metadata={
            "tracker_mode": False,
            "blackout_phase": "pre",
            "n_sims": 50000,
            "simulation_runtime_ms": 100,
        },
        backtest_meta=None,
        freshness={
            "generated_at_iso": "2026-11-23T12:00:00+01:00",
            "generated_at_human": "23 nov 2026 · 12:00 CET",
            "as_of_human": "23 nov 2026",
            "days_to_election": 6,
            "tracker_mode": False,
            "n_polls_2026": 664,
            "n_polls_cycle": 664,
            "latest_poll": {
                "pollster": "40dB",
                "media": "elDiario.es",
                "fieldwork_label": "20–23 nov 2026",
                "date_label": "23 nov 2026",
                "sample_size": 1500,
                "same_day_others": ["P1", "P2", "P3", "P4", "P5"],
            },
        },
    )
    assert "40dB (elDiario.es)" in rendered
    assert "P1, P2, P3 (+2 más)" in rendered
    assert "P4" not in rendered
    assert "P5" not in rendered


def test_legitimate_29n_dashboard_masthead_preserves_valid_pollster_and_caps_others(
    tmp_path: Path,
) -> None:
    out_html = tmp_path / "legit_29n.html"
    generate_dashboard(
        forecast_path=get_outputs_dir() / "forecast_29n.json",
        output_path=out_html,
    )
    html = out_html.read_text(encoding="utf-8")
    assert "Data10 (Okdiario)" in html
    assert "(+3 más)" in html


# ---------------------------------------------------------------------------
# SEC-015: Atomic & symlink-safe dashboard writes
# ---------------------------------------------------------------------------


def test_generate_dashboard_rejects_existing_and_dangling_symlinks(tmp_path: Path) -> None:
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_text("DO_NOT_OVERWRITE", encoding="utf-8")
    symlink_out = tmp_path / "index_link.html"
    symlink_out.symlink_to(sentinel)

    with pytest.raises(ValueError, match="symlink"):
        generate_dashboard(output_path=symlink_out)

    assert symlink_out.is_symlink()
    assert sentinel.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"

    dangling_target = tmp_path / "nonexistent_target.html"
    dangling_link = tmp_path / "dangling_link.html"
    dangling_link.symlink_to(dangling_target)

    with pytest.raises(ValueError, match="symlink"):
        generate_dashboard(output_path=dangling_link)

    assert dangling_link.is_symlink()
    assert not dangling_target.exists()


def test_generate_dashboard_writes_atomically_via_atomic_write_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Path] = []
    real_atomic = atomic_write_text

    def _spy(path: Path, content: str, *, encoding: str = "utf-8") -> Path:
        calls.append(path)
        return real_atomic(path, content, encoding=encoding)

    monkeypatch.setattr(dash_mod, "atomic_write_text", _spy)
    out_html = tmp_path / "atomic_dash.html"
    out_html.write_text("previous", encoding="utf-8")

    result = generate_dashboard(output_path=out_html)
    assert result == out_html
    assert calls == [out_html]
    assert not out_html.is_symlink()
    assert list(tmp_path.glob("*.tmp")) == []
    assert "<!DOCTYPE html>" in out_html.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# SEC-016: SSR hex color validation, strict ratings CSV, & JS grade allowlist
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_color", "expected"),
    [
        ("#0055A7", "#0055A7"),
        (" #e30613 ", "#e30613"),
        ("#0055A7;background:url(https://evil.example)", "#64748B"),
        ("red;position:fixed;inset:0", "#64748B"),
        ("#112233\n;background:red", "#64748B"),
        ("#112233\n", "#112233"),
        ("#fff", "#64748B"),
        ("rgb(0,0,0)", "#64748B"),
        ("", "#64748B"),
        (None, "#64748B"),
        (123456, "#64748B"),
    ],
)
def test_safe_hex_color_validation(raw_color: Any, expected: str) -> None:
    assert _safe_hex_color(raw_color) == expected


def test_generate_dashboard_ssr_color_falls_back_on_css_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = ForecastBundle.load_json(get_outputs_dir() / "forecast_tracker.json")
    # Mutate in-memory after load so this stays compatible with PR 2's strict ForecastBundle check.
    bundle.national["party_meta"]["PP"]["color"] = "red;background-image:url(https://evil.example)"
    monkeypatch.setattr(ForecastBundle, "load_json", classmethod(lambda _cls, _p: bundle))

    out_html = tmp_path / "ssr_color.html"
    generate_dashboard(output_path=out_html)
    ssr_html = out_html.read_text(encoding="utf-8").split("<script id=\"elecciones-data\"", 1)[0]
    assert 'style="background:#64748B;"' in ssr_html
    assert "red;background-image" not in ssr_html


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def test_load_ratings_csv_rejects_malformed_grades_nonfinite_missing_cols_and_bad_utf8(
    tmp_path: Path,
) -> None:
    valid_header = list(POLLSTER_RATINGS_COLUMNS)
    valid_row = [
        "Sigma Dos", "4", "10", "1.5", "A", "1.4", "0.9", "1.0",
        "0.1", "-0.2", "0.3", "0.0", "0.0",
    ]

    # 1. Invalid grade with CSS class injection payload
    bad_grade_csv = tmp_path / "bad_grade.csv"
    bad_grade_row = list(valid_row)
    bad_grade_row[4] = "A evil-class"
    _write_csv(bad_grade_csv, valid_header, [bad_grade_row])
    with pytest.raises(SchemaValidationError, match="grade"):
        _load_ratings_csv(bad_grade_csv, [])
    with pytest.raises(SchemaValidationError, match="grade"):
        generate_dashboard(ratings_path=bad_grade_csv, output_path=tmp_path / "out1.html")

    # 2. Non-finite float value
    nan_csv = tmp_path / "nan.csv"
    nan_row = list(valid_row)
    nan_row[3] = "nan"
    _write_csv(nan_csv, valid_header, [nan_row])
    with pytest.raises(SchemaValidationError):
        _load_ratings_csv(nan_csv, [])

    # 3. Missing required column
    missing_col_csv = tmp_path / "missing_col.csv"
    _write_csv(missing_col_csv, valid_header[:-1], [valid_row[:-1]])
    with pytest.raises(SchemaValidationError, match="Invalid pollster ratings CSV"):
        _load_ratings_csv(missing_col_csv, [])

    # 4. Non-UTF8 binary file
    bad_utf8_csv = tmp_path / "bad_utf8.csv"
    bad_utf8_csv.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(SchemaValidationError, match="Invalid pollster ratings CSV"):
        _load_ratings_csv(bad_utf8_csv, [])


def test_load_ratings_csv_strips_extra_and_overflow_columns_and_preserves_valid_csv(
    tmp_path: Path,
) -> None:
    extra_csv = tmp_path / "extra_cols.csv"
    header = [*POLLSTER_RATINGS_COLUMNS, "evil_extra_col"]
    row = [
        "40dB", "4", "47", "1.5897", "A", "1.4875", "0.604", "1.0",
        "-0.8286", "0.626", "1.1086", "-0.5173", "0.4874",
        "INJECTED_EXTRA_VALUE", "OVERFLOW_NONE_KEY_VALUE",
    ]
    _write_csv(extra_csv, header, [row])

    loaded = _load_ratings_csv(extra_csv, [])
    assert len(loaded) == 1
    assert tuple(loaded[0].keys()) == POLLSTER_RATINGS_COLUMNS
    assert None not in loaded[0]
    assert "evil_extra_col" not in loaded[0]
    assert loaded[0]["pollster"] == "40dB"
    assert loaded[0]["grade"] == "A"

    out_html = tmp_path / "clean_extra.html"
    generate_dashboard(ratings_path=extra_csv, output_path=out_html)
    html = out_html.read_text(encoding="utf-8")
    assert "evil_extra_col" not in html
    assert "INJECTED_EXTRA_VALUE" not in html
    assert "OVERFLOW_NONE_KEY_VALUE" not in html

    # Legitimate committed pollster_ratings.csv loads cleanly with strict allowlisted keys
    real_rows = _load_ratings_csv(get_outputs_dir() / "pollster_ratings.csv", [])
    assert len(real_rows) >= 10
    for r in real_rows:
        assert tuple(r.keys()) == POLLSTER_RATINGS_COLUMNS
        assert r["grade"] in {"A", "B", "C"}


# ---------------------------------------------------------------------------
# INFO-001: Referrer meta tag & committed docs/index.html CSP/JSON/JS integrity
# ---------------------------------------------------------------------------


def test_committed_docs_index_html_referrer_csp_json_and_js_integrity(tmp_path: Path) -> None:
    docs_html_path = get_docs_dir() / "index.html"
    assert docs_html_path.is_file(), f"Missing committed dashboard at {docs_html_path}"
    html = docs_html_path.read_text(encoding="utf-8")

    # 1. Referrer defense-in-depth meta tag present
    assert '<meta name="referrer" content="no-referrer" />' in html

    # 2. Zero unrendered Jinja expressions or external CDN hosts
    assert "{{" not in html
    assert "{%" not in html
    assert "https://cdn." not in html
    assert "unpkg.com" not in html

    # 3. CSP script-src SHA-256 hash matches exact inline application <script> body
    csp_match = re.search(
        r'<meta http-equiv="Content-Security-Policy" content="[^"]*script-src \'(sha256-[^\']+)\'',
        html,
    )
    assert csp_match is not None
    script_match = re.search(r"<script>(.*?)</script>\s*</body>", html, re.DOTALL)
    assert script_match is not None
    expected_digest = base64.b64encode(
        hashlib.sha256(script_match.group(1).encode("utf-8")).digest()
    ).decode("ascii")
    assert csp_match.group(1) == f"sha256-{expected_digest}"

    # 4. Embedded JSON payload parses cleanly and conserves 52 districts / 350 seats
    payload_match = re.search(
        r'<script id="elecciones-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert payload_match is not None
    payload = json.loads(payload_match.group(1))
    assert len(payload["constituencies"]) == 52
    assert sum(int(c["seats_2026"]) for c in payload["constituencies"]) == 350

    # 5. Inline JS passes Node syntax check
    node_bin = shutil.which("node")
    if node_bin is not None:
        js_file = tmp_path / "docs_inline.js"
        js_file.write_text(script_match.group(1), encoding="utf-8")
        proc = subprocess.run(
            [node_bin, "--check", str(js_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
