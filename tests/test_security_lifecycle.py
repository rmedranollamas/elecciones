"""Security, CSP, autoescape, lifecycle, and acyclic import tests (P0)."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

import elecciones.viz.dashboard as dash_mod
from elecciones.config import evaluate_lifecycle, get_outputs_dir
from elecciones.schemas import ForecastBundle
from elecciones.viz.dashboard import _safe_json_for_html_script, generate_dashboard

MADRID_TZ = ZoneInfo("Europe/Madrid")


@pytest.mark.parametrize(
    "payload",
    [
        {"xss": "</script><img src=x onerror=alert(1)>"},
        {"html": "<!-- comment --> & 'single' \"double\" <script>"},
        {"sep": "line1\u2028line2\u2029line3"},
    ],
)
def test_safe_json_for_html_script_neutralizes_html_and_separators(payload: dict[str, str]) -> None:
    encoded = _safe_json_for_html_script(payload)
    assert "</script" not in encoded.lower()
    assert "<" not in encoded
    assert ">" not in encoded
    assert "&" not in encoded
    assert "\u2028" not in encoded
    assert "\u2029" not in encoded
    assert json.loads(encoded) == payload


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_safe_json_for_html_script_rejects_nonfinite(bad_val: float) -> None:
    with pytest.raises(ValueError, match="Out of range"):
        _safe_json_for_html_script({"bad": bad_val})


def test_dashboard_csp_sha256_and_autoescape_and_no_negative_countdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = ForecastBundle.load_json(get_outputs_dir() / "forecast_29n.json")
    data: dict[str, Any] = bundle.to_dict()
    data["national"]["party_meta"]["PP"]["short_name"] = '<img src=x onerror="alert(1)">'
    mutated = ForecastBundle.from_dict(data)
    tmp_forecast = tmp_path / "forecast_xss.json"
    mutated.save_json(tmp_forecast)

    class _PostElectionDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> _PostElectionDateTime:
            return cls(2026, 12, 1, 10, 0, tzinfo=tz or MADRID_TZ)

    monkeypatch.setattr(dash_mod, "datetime", _PostElectionDateTime)

    out_html = tmp_path / "dashboard.html"
    generate_dashboard(forecast_path=tmp_forecast, output_path=out_html)
    html = out_html.read_text(encoding="utf-8")

    # Jinja2 autoescape neutralizes raw HTML tags in template expressions.
    assert '<img src=x onerror="alert(1)">' not in html
    assert "&lt;img src=x onerror=&#34;alert(1)&#34;&gt;" in html

    # Post-election date must not render negative day counts.
    assert "Faltan -" not in html
    assert 'id="countdown-badge" style="display:none;"' in html

    # Strict CSP meta hash matches exact inline application <script> body.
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


@pytest.mark.parametrize(
    ("dt_input", "expected_phase", "expected_blackout", "expected_post"),
    [
        (date(2026, 9, 15), "quiet", False, False),
        (datetime(2026, 11, 20, 12, 0, tzinfo=MADRID_TZ), "campaign", False, False),
        ("20261125T100000Z", "blackout", True, False),
        (datetime(2026, 11, 29, 20, 30, tzinfo=UTC), "polls_closed", False, True),
        ("2026-12-01T12:00:00+01:00", "archived", False, True),
    ],
)
def test_evaluate_lifecycle_phases(
    dt_input: datetime | date | str,
    expected_phase: str,
    expected_blackout: bool,
    expected_post: bool,
) -> None:
    status = evaluate_lifecycle(dt_input)
    assert status.phase == expected_phase
    assert status.blackout_active == expected_blackout
    assert status.post_election == expected_post


def test_evaluate_lifecycle_rejects_empty_string() -> None:
    with pytest.raises(ValueError, match="Empty timestamp"):
        evaluate_lifecycle("   ")


def test_load_calibrated_config_acyclic_import() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from elecciones.backtest import run_backtest; "
                "from elecciones.backtest.runner import load_calibrated_config; "
                "from elecciones.models.simulator import run_forecast_simulation; "
                "assert callable(run_backtest); "
                "assert callable(load_calibrated_config); "
                "assert callable(run_forecast_simulation)"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_all_scrape_urls_approved_by_make_http_client_allowlist() -> None:
    from urllib.parse import urlparse

    import httpx

    from elecciones.config import ALLOWED_SCRAPE_HOSTS, make_http_client
    from elecciones.ingest.cis import CIS_AVANCE_INDEX_URL, CIS_FALLBACK_XLSX_URL
    from elecciones.ingest.cross_check import BRUJULA_POLLS_URL
    from elecciones.ingest.elections import (
        BOE_URLS,
        INFOELECTORAL_DAT_URLS,
        RTVE_CONGRESS_2026_INDEX_URL,
        RTVE_CONGRESS_2026_MAPA_URL,
        RTVE_CONGRESS_2026_PARTICIPACION_BASE,
    )

    configured_urls = [
        *BOE_URLS.values(),
        *INFOELECTORAL_DAT_URLS.values(),
        RTVE_CONGRESS_2026_INDEX_URL,
        RTVE_CONGRESS_2026_MAPA_URL,
        f"{RTVE_CONGRESS_2026_PARTICIPACION_BASE}/madrid/madrid/2026-participacion-madrid-madrid.json",
        CIS_AVANCE_INDEX_URL,
        CIS_FALLBACK_XLSX_URL,
        BRUJULA_POLLS_URL,
        "https://en.wikipedia.org/w/api.php?action=parse&page=Test&format=json",
    ]
    mock_transport = httpx.MockTransport(lambda _req: httpx.Response(200, content=b"ok"))
    with make_http_client(transport=mock_transport) as client:
        for url in configured_urls:
            parsed = urlparse(url)
            assert parsed.scheme == "https", f"Non-HTTPS scrape URL: {url}"
            assert (parsed.hostname or "").lower() in ALLOWED_SCRAPE_HOSTS, (
                f"Host {parsed.hostname!r} for {url} missing from ALLOWED_SCRAPE_HOSTS"
            )
            resp = client.get(url)
            assert resp.status_code == 200
        with pytest.raises(httpx.UnsupportedProtocol, match="unapproved host"):
            client.get("https://evil.example.com/payload")
