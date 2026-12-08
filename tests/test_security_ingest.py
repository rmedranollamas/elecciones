"""Security regression & legitimate-use tests for PR 2 (ingest, parsers, schemas, lifecycle)."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import time
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import openpyxl
import pytest
from bs4 import BeautifulSoup
from typer.testing import CliRunner

from elecciones.cli import app
from elecciones.config import (
    BLACKOUT_BANNER,
    CYCLE_BLACKOUT_WINDOWS,
    POST_ELECTION_BANNER,
    atomic_write_bytes_if_changed,
    atomic_write_text,
    get_elections_dir,
    get_metadata_dir,
    get_outputs_dir,
    get_polls_dir,
    is_cycle_post_election,
    is_in_blackout_window,
    make_http_client,
    stream_download_bytes,
)
from elecciones.ingest import fetch_all
from elecciones.ingest.cis import (
    _is_safe_cis_download_url,
    build_cis_3584_and_transfers,
    load_cis_3584_provincial,
    validate_xlsx_archive,
)
from elecciones.ingest.cross_check import (
    ensure_manual_polls_template,
    parse_brujula_polls,
)
from elecciones.ingest.elections import (
    PROVINCE_SPECS,
    _ensure_infoelectoral_dir,
    _fetch_rtve_2026_bundle,
    _parse_wikitext_regional_constituencies,
    _strip_wiki_markup,
    build_congress_2026_from_rtve,
    build_congress_from_dat,
    ensure_cached_file,
    load_congress_results,
    parse_boe_2023_cuadro_uno_text,
)
from elecciones.ingest.wikipedia import (
    WIKI_POLL_PAGES,
    _expand_wikitable_grid,
    _write_national_polls_csv,
    _write_regional_polls_csv,
    build_national_2026_polls,
    build_national_tracker_polls,
    build_regional_2026_polls,
    load_national_polls,
    load_regional_polls,
    parse_national_wiki_html,
    parse_regional_wiki_html,
)
from elecciones.schemas import (
    ForecastBundle,
    ManualPollOverlay,
    PollRecord,
    RegionalPollRecord,
    SchemaValidationError,
    neutralize_csv_cell,
)

RUNNER = CliRunner()


def _nat_table(rows_html: str) -> str:
    return (
        "<html><body><h3>Voting intention estimates</h3>"
        '<table class="wikitable">'
        "<tr><th>Polling firm/Commissioner</th><th>Fieldwork date</th><th>Sample size</th>"
        "<th>Turnout</th><th>PP</th><th>PSOE</th><th>Vox</th><th>Sumar</th>"
        "<th>Podemos</th><th>SALF</th></tr>"
        f"{rows_html}</table></body></html>"
    )


def _reg_table(scope: str, rows_html: str) -> str:
    return (
        f"<html><body><h3>{scope}</h3>"
        '<table class="wikitable">'
        "<tr><th>Polling firm/Commissioner</th><th>Fieldwork date</th><th>Sample size</th>"
        "<th>Turnout</th><th>PP</th><th>PSOE</th><th>Vox</th><th>Podemos</th></tr>"
        f"{rows_html}</table></body></html>"
    )


# ---------------------------------------------------------------------------
# SEC-003: Reserved "__" sentinel spoofing blocked at ingestion & CSV/dict boundaries
# ---------------------------------------------------------------------------


def test_sec003_reserved_double_underscore_blocked_at_ingest_and_deserialization(
    tmp_path: Path,
) -> None:
    nat_html = tmp_path / "nat_spoof.html"
    nat_html.write_text(
        _nat_table(
            "<tr><td>__29N_BASELINE__</td><td>1–3 Dec 2026</td><td>20,000</td><td>70%</td>"
            "<td>55.0</td><td>20.0</td><td>10.0</td><td>5.0</td><td>2.0</td><td>1.0</td></tr>"
            "<tr><td>__OTHER_INTERNAL__</td><td>2–4 Dec 2026</td><td>2,000</td><td>70%</td>"
            "<td>34.0</td><td>28.0</td><td>15.0</td><td>6.0</td><td>3.0</td><td>2.0</td></tr>"
            "<tr><td>40dB/El País</td><td>2–4 Dec 2026</td><td>2,000</td><td>70%</td>"
            "<td>33.0</td><td>29.0</td><td>16.0</td><td>6.0</td><td>3.0</td><td>2.0</td></tr>"
        ),
        encoding="utf-8",
    )
    parsed = parse_national_wiki_html(nat_html, page_key="next", target_election_id="next")
    assert [p.pollster for p in parsed] == ["40dB"]

    reg_html = tmp_path / "reg_spoof.html"
    reg_html.write_text(
        _reg_table(
            "Madrid",
            "<tr><td>__29N_BASELINE__</td><td>1–3 Dec 2026</td><td>2,000</td><td>70%</td>"
            "<td>45.0</td><td>22.0</td><td>12.0</td><td>5.0</td></tr>"
            "<tr><td>GAD3/ABC</td><td>1–3 Dec 2026</td><td>1,200</td><td>70%</td>"
            "<td>42.0</td><td>24.0</td><td>13.0</td><td>5.0</td></tr>",
        ),
        encoding="utf-8",
    )
    reg_parsed = parse_regional_wiki_html(
        reg_html, min_date=date(2026, 11, 30), max_date=date(2026, 12, 31)
    )
    assert [p.pollster for p in reg_parsed] == ["GAD3"]

    with pytest.raises(SchemaValidationError, match="reserved '__'"):
        PollRecord.from_csv_row(
            {
                "election_id": "next",
                "pollster": "__29N_BASELINE__",
                "fieldwork_start": "2026-12-01",
                "fieldwork_end": "2026-12-03",
                "PP": "33.0",
                "PSOE": "29.0",
            }
        )
    with pytest.raises(SchemaValidationError, match="reserved '__'"):
        PollRecord.from_dict(
            {
                "election_id": "next",
                "pollster": "__29N_BASELINE__",
                "fieldwork_start": "2026-12-01",
                "fieldwork_end": "2026-12-03",
                "party_shares": {"PP": 0.33, "PSOE": 0.29},
            }
        )
    with pytest.raises(SchemaValidationError, match="reserved '__'"):
        RegionalPollRecord.from_csv_row(
            {
                "scope_type": "ccaa",
                "scope_code": "13",
                "pollster": "__29N_BASELINE__",
                "fieldwork_start": "2026-12-01",
                "fieldwork_end": "2026-12-03",
                "PP": "40.0",
                "PSOE": "25.0",
            }
        )
    with pytest.raises(SchemaValidationError, match="reserved '__'"):
        ManualPollOverlay.from_csv_row(
            {
                "action": "add",
                "election_id": "next",
                "pollster": "__29N_BASELINE__",
                "fieldwork_start": "2026-12-01",
                "fieldwork_end": "2026-12-03",
                "PP": "33.0",
                "PSOE": "29.0",
            }
        )

    # Legitimate internal programmatic anchor construction still works
    anchor = PollRecord(
        election_id="next",
        pollster="__29N_BASELINE__",
        media="Ministerio del Interior / RTVE (29-N)",
        fieldwork_start=date(2026, 11, 29),
        fieldwork_end=date(2026, 11, 29),
        sample_size=20_000,
        party_shares={"PP": 0.33, "PSOE": 0.29},
    )
    assert anchor.pollster == "__29N_BASELINE__"


# ---------------------------------------------------------------------------
# SEC-004 & SEC-005: 2026-11 freeze, CIS skip, row guards, non-regression, label sanitization
# ---------------------------------------------------------------------------


def test_sec004_frozen_2026_pages_and_cis_redebias_skipped_by_default(tmp_path: Path) -> None:
    assert WIKI_POLL_PAGES["2026-11"][1] is False
    assert WIKI_POLL_PAGES["2026-11-sub"][1] is False
    assert WIKI_POLL_PAGES["next"][1] is True
    assert WIKI_POLL_PAGES["next-sub"][1] is True

    polls_dir = tmp_path / "polls"
    meta_dir = tmp_path / "metadata"
    elec_dir = tmp_path / "elections"
    shutil.copytree(get_polls_dir(), polls_dir)
    shutil.copytree(get_metadata_dir(), meta_dir)
    shutil.copytree(get_elections_dir(), elec_dir)

    def _forbid_http(req: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Frozen 2026-11 sources must not issue HTTP calls: {req.url}")

    forbid_transport = httpx.MockTransport(_forbid_http)

    nat_26 = build_national_2026_polls(
        offline=False,
        refresh_live=True,
        refresh_static=False,
        raw_cache_dir=tmp_path / "empty_cache",
        polls_dir=polls_dir,
        write_file=True,
        transport=forbid_transport,
    )
    reg_26 = build_regional_2026_polls(
        offline=False,
        refresh_live=True,
        refresh_static=False,
        raw_cache_dir=tmp_path / "empty_cache",
        polls_dir=polls_dir,
        write_file=True,
        transport=forbid_transport,
    )
    assert len(nat_26) >= 500
    assert len(reg_26) >= 60

    cis_csv = polls_dir / "cis_3584_provincial.csv"
    tr_json = meta_dir / "coalition_transfers.json"
    cis_mtime = cis_csv.stat().st_mtime_ns
    tr_mtime = tr_json.stat().st_mtime_ns
    cis_rows, transfers = build_cis_3584_and_transfers(
        offline=False,
        refresh_static=False,
        raw_cache_dir=tmp_path / "empty_cache",
        polls_dir=polls_dir,
        metadata_dir=meta_dir,
        elections_dir=elec_dir,
        write_files=True,
        transport=forbid_transport,
    )
    assert len(cis_rows) == 52
    assert "cis_ipf_national_target_achieved" in transfers
    assert cis_csv.stat().st_mtime_ns == cis_mtime
    assert tr_json.stat().st_mtime_ns == tr_mtime


def test_sec004_sec005_wikipedia_row_validation_major_zero_and_span_guards(
    tmp_path: Path,
) -> None:
    long_name = "A" * 80
    html = tmp_path / "vandal.html"
    html.write_text(
        _nat_table(
            # 1. Single-party row (rejected: len(shares) < 2)
            "<tr><td>SingleParty</td><td>1–2 Dec 2026</td><td>1,000</td><td>70%</td>"
            "<td>95.0</td><td></td><td></td><td></td><td></td><td></td></tr>"
            # 2. Low-sum row (rejected: sum < 0.40)
            "<tr><td>LowSum</td><td>1–2 Dec 2026</td><td>1,000</td><td>70%</td>"
            "<td>20.0</td><td>15.0</td><td></td><td></td><td></td><td></td></tr>"
            # 3. URL in pollster & URL in media (both rejected)
            "<tr><td>https://evil.example/phish</td><td>1–2 Dec 2026</td><td>1,000</td><td>70%</td>"
            "<td>33.0</td><td>29.0</td><td>15.0</td><td></td><td></td><td></td></tr>"
            "<tr><td>40dB/www.evil.example</td><td>1–2 Dec 2026</td><td>1,000</td><td>70%</td>"
            "<td>33.0</td><td>29.0</td><td>15.0</td><td></td><td></td><td></td></tr>"
            # 4. Oversized pollster (> 64 chars, rejected)
            f"<tr><td>{long_name}</td><td>1–2 Dec 2026</td><td>1,000</td><td>70%</td>"
            "<td>33.0</td><td>29.0</td><td>15.0</td><td></td><td></td><td></td></tr>"
            # 5. Wide fieldwork span > 60 days (SEC-009 censorship attack, rejected)
            "<tr><td>40dB/El País</td><td>2020-01-01–2026-12-03</td><td>1,000</td><td>70%</td>"
            "<td>33.0</td><td>29.0</td><td>15.0</td><td></td><td></td><td></td></tr>"
            # 6. Major-party 0.0% observation (SEC-005): 0.0 stripped, valid parties retained
            "<tr><td>GAD3/ABC</td><td>2–3 Dec 2026</td><td>1,500</td><td>70%</td>"
            "<td>0.0</td><td>30.0</td><td>18.0</td><td>0.0</td><td>0.0</td><td>0.0</td></tr>"
            # 7. Bidi + control chars stripped cleanly on otherwise valid row
            "<tr><td>40dB\u202e/El\x07\x1f\x7f País\u2066</td><td>3–4 Dec 2026</td>"
            "<td>2,000</td><td>70%</td>"
            "<td>33.5</td><td>28.5</td><td>15.5</td><td>6.0</td><td>3.0</td><td>2.0</td></tr>"
        ),
        encoding="utf-8",
    )
    recs = parse_national_wiki_html(html, page_key="next", target_election_id="next")
    by_pol = {r.pollster: r for r in recs}
    assert set(by_pol.keys()) == {"GAD3", "40dB"}

    # SEC-005: Major-party 0.0% entries must not be stored as exact 0.0
    gad3 = by_pol["GAD3"]
    assert "PP" not in gad3.party_shares
    assert "FA" not in gad3.party_shares
    assert "PODEMOS" not in gad3.party_shares
    assert "SALF" not in gad3.party_shares
    assert gad3.party_shares["PSOE"] == pytest.approx(0.30)
    assert gad3.party_shares["VOX"] == pytest.approx(0.18)

    # SEC-004: Bidi & control chars stripped cleanly in HTML parser and PollRecord schema
    p40 = by_pol["40dB"]
    assert p40.media == "El País"
    assert "\u202e" not in p40.pollster and "\u2066" not in p40.media and "\x07" not in p40.media
    direct_clean = PollRecord(
        election_id="next",
        pollster="40dB\x00\u202e",
        media="El\x00 País\u200f",
        fieldwork_start=date(2026, 12, 1),
        fieldwork_end=date(2026, 12, 2),
        party_shares={"PP": 0.33, "PSOE": 0.29},
    )
    assert direct_clean.pollster == "40dB"
    assert direct_clean.media == "El País"

    # Schema-level rejection for URLs and oversized strings
    with pytest.raises(SchemaValidationError, match="URL"):
        PollRecord(
            election_id="next",
            pollster="40dB",
            media="https://phish.example",
            fieldwork_start=date(2026, 12, 1),
            fieldwork_end=date(2026, 12, 2),
            party_shares={"PP": 0.33, "PSOE": 0.29},
        )
    with pytest.raises(SchemaValidationError, match="maximum length"):
        PollRecord(
            election_id="next",
            pollster="X" * 65,
            fieldwork_start=date(2026, 12, 1),
            fieldwork_end=date(2026, 12, 2),
            party_shares={"PP": 0.33, "PSOE": 0.29},
        )

    # Legitimate-use check: all committed historical & 2026 CSV snapshots still load cleanly
    assert len(load_national_polls(get_polls_dir() / "national_2015_2023.csv")) >= 1800
    assert len(load_national_polls(get_polls_dir() / "national_2026.csv")) >= 500
    assert len(load_regional_polls(get_polls_dir() / "regional_2026.csv")) >= 60


def test_sec004_non_regression_guard_refuses_precipitous_drop_and_wipe(tmp_path: Path) -> None:
    polls_dir = tmp_path / "polls"
    polls_dir.mkdir()
    raw_cache = tmp_path / "raw_cache"
    wiki_dir = raw_cache / "wiki_html"
    wiki_dir.mkdir(parents=True)

    # Seed 12 legitimate tracker polls in existing CSV
    existing_recs = [
        PollRecord(
            election_id="next",
            pollster=f"Firm{i}",
            media="Press",
            fieldwork_start=date(2026, 12, 1),
            fieldwork_end=date(2026, 12, 2),
            sample_size=1200,
            party_shares={"PP": 0.33, "PSOE": 0.29, "VOX": 0.16},
        )
        for i in range(12)
    ]
    tracker_csv = polls_dir / "national_tracker.csv"
    _write_national_polls_csv(existing_recs, tracker_csv)

    # Vandalized Wikipedia page drops 12 rows -> 2 rows (< 50%)
    (wiki_dir / "next.html").write_text(
        "<!-- elecciones-wiki-title: Opinion polling for the next Spanish general election -->\n"
        + _nat_table(
            "<tr><td>40dB/El País</td><td>1–2 Dec 2026</td><td>1,200</td><td>70%</td>"
            "<td>33.0</td><td>29.0</td><td>16.0</td><td>6.0</td><td>3.0</td><td>2.0</td></tr>"
            "<tr><td>GAD3/ABC</td><td>1–2 Dec 2026</td><td>1,200</td><td>70%</td>"
            "<td>34.0</td><td>28.0</td><td>16.0</td><td>6.0</td><td>3.0</td><td>2.0</td></tr>"
        ),
        encoding="utf-8",
    )
    with pytest.warns(RuntimeWarning, match="Refusing to overwrite"):
        kept = build_national_tracker_polls(
            offline=True, raw_cache_dir=raw_cache, polls_dir=polls_dir, write_file=True
        )
    assert len(kept) == 12
    assert len(load_national_polls(tracker_csv)) == 12

    # Wiped Wikipedia page (0 valid rows) also keeps existing CSV untouched
    (wiki_dir / "next.html").write_text(
        "<!-- elecciones-wiki-title: Opinion polling for the next Spanish general election -->\n"
        + _nat_table(""),
        encoding="utf-8",
    )
    with pytest.warns(RuntimeWarning, match="0 parsed rows"):
        kept_wipe = build_national_tracker_polls(
            offline=True, raw_cache_dir=raw_cache, polls_dir=polls_dir, write_file=True
        )
    assert len(kept_wipe) == 12
    assert len(load_national_polls(tracker_csv)) == 12

    # Explicit force_overwrite=True allows intentional overwrite
    overwritten = build_national_tracker_polls(
        offline=True,
        raw_cache_dir=raw_cache,
        polls_dir=polls_dir,
        write_file=True,
        force_overwrite=True,
    )
    assert overwritten == []
    assert load_national_polls(tracker_csv) == []


# ---------------------------------------------------------------------------
# SEC-007: LOREG Art. 69.7 blackout & post-election archive guards
# ---------------------------------------------------------------------------


def test_sec007_lifecycle_aliases_fetch_all_scoping_and_cli_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "2026-11" in CYCLE_BLACKOUT_WINDOWS
    for alias in ("2026-11", "29n", "2026", " 29N "):
        assert is_in_blackout_window("2026-11-26T12:00:00+01:00", cycle=alias) is True
        assert is_cycle_post_election("2026-12-05T12:00:00+01:00", cycle=alias) is True
    assert is_in_blackout_window("2026-11-26T12:00:00+01:00", cycle="next") is False
    assert is_cycle_post_election("2026-12-05T12:00:00+01:00", cycle="next") is False

    real_tracker_json = get_outputs_dir() / "forecast_tracker.json"
    # fetch_all(cycle="next") and fetch_all during 2026-11 blackout must make zero 2026-11 calls
    repo_root = tmp_path / "repo"
    shutil.copytree(get_metadata_dir(), repo_root / "data" / "metadata")
    shutil.copytree(get_elections_dir(), repo_root / "data" / "elections")
    shutil.copytree(get_polls_dir(), repo_root / "data" / "polls")
    monkeypatch.setenv("ELECCIONES_REPO_ROOT", str(repo_root))

    requested_urls: list[str] = []
    tracker_nat_html = _nat_table(
        "<tr><td>40dB/El País</td><td>1–3 Dec 2026</td><td>1,200</td><td>70%</td>"
        "<td>33.0</td><td>29.0</td><td>16.0</td><td>6.0</td><td>3.0</td><td>2.0</td></tr>"
    )
    tracker_reg_html = _reg_table(
        "Madrid",
        "<tr><td>GAD3/ABC</td><td>1–3 Dec 2026</td><td>1,000</td><td>70%</td>"
        "<td>42.0</td><td>23.0</td><td>13.0</td><td>5.0</td></tr>",
    )

    def _recording_transport_handler(req: httpx.Request) -> httpx.Response:
        url_str = str(req.url)
        requested_urls.append(url_str)
        if req.url.host in {"resultados-elecciones.rtve.es", "brujula29n.com"}:
            raise AssertionError(f"2026-11 endpoint must not be requested: {url_str}")
        if req.url.host == "en.wikipedia.org":
            page = req.url.params.get("page", "")
            if "2026" in page:
                raise AssertionError(f"2026-11 Wikipedia page must not be requested: {url_str}")
            html_body = tracker_reg_html if "Sub-national" in page else tracker_nat_html
            payload = {"parse": {"title": page.replace("_", " "), "text": html_body}}
            return httpx.Response(200, content=json.dumps(payload).encode("utf-8"))
        raise AssertionError(f"Unexpected HTTP request: {url_str}")

    recording_transport = httpx.MockTransport(_recording_transport_handler)

    s_next = fetch_all(
        cycle="next",
        offline=False,
        refresh_live=True,
        respect_blackout=True,
        now="2026-11-26T12:00:00+01:00",
        transport=recording_transport,
    )
    assert all("2026" not in u and "rtve" not in u and "brujula" not in u for u in requested_urls)
    assert s_next["polls_tracker"] == 1
    assert s_next["regional_polls_tracker"] == 1
    assert "skipped" in s_next["brujula_reconciliation"]

    requested_urls.clear()
    s_blk = fetch_all(
        cycle="2026-11",
        offline=False,
        refresh_live=True,
        respect_blackout=True,
        now="2026-11-26T12:00:00+01:00",
        transport=recording_transport,
    )
    assert requested_urls == []
    assert "blackout" in s_blk["brujula_reconciliation"].get("skipped", "").lower()

    # CLI post-election archive freeze on 2026-11 aliases WITHOUT explicit --now
    for alias in ("29n", "2026", "2026-11"):
        res_f = RUNNER.invoke(app, ["fetch", "--cycle", alias])
        assert res_f.exit_code == 0, res_f.output
        assert "Post-election archival" in res_f.output

        res_ra = RUNNER.invoke(app, ["run-all", "--cycle", alias])
        assert res_ra.exit_code == 0, res_ra.output
        assert POST_ELECTION_BANNER in res_ra.output

        res_blk = RUNNER.invoke(
            app,
            ["run-all", "--cycle", alias, "--now", "2026-11-26T12:00:00+01:00"],
        )
        assert res_blk.exit_code == 0, res_blk.output
        assert BLACKOUT_BANNER in res_blk.output

    # Explicit --force-post-election overrides archival freeze cleanly (with mocked HTTP)
    def _force_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host in {"resultados-elecciones.rtve.es", "brujula29n.com"}:
            return httpx.Response(503, text="simulated outage")
        raise AssertionError(f"Unexpected HTTP request: {req.url}")

    def _mock_force_http_client(
        timeout: float = 30.0,
        *,
        allowed_hosts: frozenset[str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> httpx.Client:
        del transport
        mock_transport = httpx.MockTransport(_force_handler)
        if allowed_hosts is None:
            return make_http_client(timeout=timeout, transport=mock_transport)
        return make_http_client(
            timeout=timeout, allowed_hosts=allowed_hosts, transport=mock_transport
        )

    with monkeypatch.context() as mp:
        for mod in (
            "elecciones.ingest.elections.make_http_client",
            "elecciones.ingest.cross_check.make_http_client",
            "elecciones.ingest.wikipedia.make_http_client",
        ):
            mp.setattr(mod, _mock_force_http_client)
        res_force = RUNNER.invoke(
            app,
            [
                "fetch",
                "--cycle",
                "2026-11",
                "--force-post-election",
                "--now",
                "2026-12-05T12:00:00+01:00",
            ],
        )
    assert res_force.exit_code == 0, res_force.output
    assert "Data Ingestion Summary" in res_force.output

    # dashboard_command passes cycle to is_in_blackout_window
    out_next_dash = tmp_path / "dash_next.html"
    res_d_next = RUNNER.invoke(
        app,
        [
            "dashboard",
            "--cycle",
            "next",
            "--input",
            str(real_tracker_json),
            "--respect-blackout",
            "--now",
            "2026-11-26T12:00:00+01:00",
            "--output",
            str(out_next_dash),
        ],
    )
    assert res_d_next.exit_code == 0, res_d_next.output
    assert out_next_dash.is_file()

    res_d_29n = RUNNER.invoke(
        app,
        [
            "dashboard",
            "--cycle",
            "29n",
            "--respect-blackout",
            "--now",
            "2026-11-26T12:00:00+01:00",
        ],
    )
    assert res_d_29n.exit_code == 0, res_d_29n.output
    assert BLACKOUT_BANNER in res_d_29n.output

    # Legitimate-use: fetch --cycle next succeeds post-election (2026-12-05)
    res_legit = RUNNER.invoke(
        app,
        ["fetch", "--cycle", "next", "--offline", "--now", "2026-12-05T12:00:00+01:00"],
    )
    assert res_legit.exit_code == 0, res_legit.output
    assert "Data Ingestion Summary" in res_legit.output


# ---------------------------------------------------------------------------
# SEC-008: Grid expansion bounds & linear-time ReDoS immunity
# ---------------------------------------------------------------------------


def test_sec008_wikitable_grid_caps_and_linear_redos_parsers() -> None:
    # 1. Adversarial wide colspan/rowspan HTML table stays bounded (<=120 cols) and fast (<0.5s)
    cells = "".join('<td colspan="40" rowspan="64">x</td>' for _ in range(500))
    soup = BeautifulSoup(f"<table><tr><th>H</th></tr><tr>{cells}</tr></table>", "lxml")
    tbl = soup.find("table")
    assert tbl is not None
    t0 = time.perf_counter()
    headers, rows = _expand_wikitable_grid(tbl)
    assert time.perf_counter() - t0 < 0.5
    assert len(headers[0]) <= 120
    assert all(c + cs <= 120 for r in rows for c, cs, _rs, _txt, _own in r)

    # 2. Adversarial regional wikitext colspan/rowspan stays bounded and fast
    wt_cells = " || ".join('colspan="40" rowspan="64" | 10.0' for _ in range(300))
    rev = (
        "===Distribution by constituency===\n"
        '{| class="wikitable"\n'
        '! Constituency !! colspan="2" | [[PP]]\n'
        "|-\n"
        f"| [[Madrid]] || {wt_cells}\n"
        "|}\n"
    )
    t0 = time.perf_counter()
    wt_out = _parse_wikitext_regional_constituencies("Test", rev, "2026-05-01", "13")
    assert time.perf_counter() - t0 < 0.5
    assert len(wt_out) == 1 and wt_out[0]["scope_code"] == "28"

    # 3. BOE 2023 Cuadro I adversarial space-padded line runs in linear time (<0.5s)
    lines = [
        "CUADRO I",
        " " * 5_000 + "nonmatching",
        "a " * 2_000 + "tail",
    ]
    for _cpro, name, *_ in PROVINCE_SPECS:
        lines.append(f"{name}   100.000   70.000   69.000   68.000   1.000   1.000")
    t0 = time.perf_counter()
    cuadro = parse_boe_2023_cuadro_uno_text("\n".join(lines))
    assert time.perf_counter() - t0 < 0.5
    assert len(cuadro) == 52

    # 4. _strip_wiki_markup linear on repeated unclosed/nested tags/links/templates + legitimate
    for payload in (
        "<ref>" * 5_000,
        "<sup>" * 5_000,
        "[[a|" * 5_000,
        "[[a|" * 8_000 + "]]",
        "[[a|" * 8_000 + "]]" * 100,
        "{{" * 5_000,
    ):
        t0 = time.perf_counter()
        _strip_wiki_markup(payload)
        assert time.perf_counter() - t0 < 0.5
    assert (
        _strip_wiki_markup(
            "'''[[Socialists' Party|PSC]]'''<ref name='a'>note</ref><sup>1</sup> {{a {{b}}}}"
        )
        == "PSC"
    )


# ---------------------------------------------------------------------------
# SEC-010: CIS XLSX pre-flight ZIP-bomb & traversal validation
# ---------------------------------------------------------------------------


def test_sec010_xlsx_zip_bomb_and_traversal_rejected_before_openpyxl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Too many members (> 256)
    many_zip = tmp_path / "many.xlsx"
    with zipfile.ZipFile(many_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i in range(260):
            zf.writestr(f"xl/s{i}.xml", b"<x/>")
    with pytest.raises(SchemaValidationError, match="too many members"):
        validate_xlsx_archive(many_zip)

    # 2. High compression ratio (> 100:1 on > 1 MB member)
    bomb_zip = tmp_path / "bomb.xlsx"
    with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/sharedStrings.xml", b"0" * (2 * 1024 * 1024))
    with pytest.raises(SchemaValidationError, match="compression ratio"):
        validate_xlsx_archive(bomb_zip)

    # Verify build_cis_3584_and_transfers rejects zip-bomb BEFORE openpyxl.load_workbook executes
    raw_cache = tmp_path / "cis_bomb_cache"
    raw_cache.mkdir()
    shutil.copy2(bomb_zip, raw_cache / "cis_3584_multi_A.xlsx")
    meta_dir = tmp_path / "cis_meta"
    meta_dir.mkdir()
    shutil.copy2(get_metadata_dir() / "constituencies_2026.json", meta_dir)
    shutil.copy2(get_metadata_dir() / "parties_2026.json", meta_dir)
    monkeypatch.setattr(
        "elecciones.ingest.cis.openpyxl.load_workbook",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("openpyxl.load_workbook must not be called on unsafe XLSX")
        ),
    )
    with pytest.raises(SchemaValidationError, match="compression ratio"):
        build_cis_3584_and_transfers(
            offline=True,
            refresh_static=True,
            raw_cache_dir=raw_cache,
            polls_dir=tmp_path / "cis_polls",
            metadata_dir=meta_dir,
            elections_dir=get_elections_dir(),
            national_2026_polls=[],
            write_files=False,
        )

    # 3. Total uncompressed limit
    big_zip = tmp_path / "big.xlsx"
    with zipfile.ZipFile(big_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("xl/a.xml", b"x" * 2048)
    with pytest.raises(SchemaValidationError, match="uncompressed size"):
        validate_xlsx_archive(big_zip, max_uncompressed_bytes=1024)

    # 4. Path traversal member
    trav_zip = tmp_path / "trav.xlsx"
    with zipfile.ZipFile(trav_zip, "w") as zf:
        zf.writestr("../escape.xml", b"<x/>")
    with pytest.raises(SchemaValidationError, match="Unsafe XLSX"):
        validate_xlsx_archive(trav_zip)

    # 5. Legitimate openpyxl workbook passes cleanly
    good_xlsx = tmp_path / "good.xlsx"
    wb = openpyxl.Workbook()
    wb.save(good_xlsx)
    validate_xlsx_archive(good_xlsx)


# ---------------------------------------------------------------------------
# SEC-011: CSV formula neutralization & canonical regional scope_name
# ---------------------------------------------------------------------------


def test_sec011_csv_formula_rejection_neutralization_and_canonical_scope_name(
    tmp_path: Path,
) -> None:
    # 1. Formula-prefixed scraped rows rejected; legitimate internal +/- preserved
    nat_html = tmp_path / "formula.html"
    nat_html.write_text(
        _nat_table(
            '<tr><td>=HYPERLINK("https://evil","X")</td><td>1–2 Dec 2026</td><td>1,000</td>'
            "<td>70%</td><td>33.0</td><td>29.0</td><td>15.0</td><td></td><td></td><td></td></tr>"
            "<tr><td>40dB/=SUM(1,2)</td><td>1–2 Dec 2026</td><td>1,000</td>"
            "<td>70%</td><td>33.0</td><td>29.0</td><td>15.0</td><td></td><td></td><td></td></tr>"
            "<tr><td>+1+1</td><td>1–2 Dec 2026</td><td>1,000</td>"
            "<td>70%</td><td>33.0</td><td>29.0</td><td>15.0</td><td></td><td></td><td></td></tr>"
            "<tr><td>@CMD</td><td>1–2 Dec 2026</td><td>1,000</td>"
            "<td>70%</td><td>33.0</td><td>29.0</td><td>15.0</td><td></td><td></td><td></td></tr>"
            "<tr><td>A+M/Heraldo</td><td>2–3 Dec 2026</td><td>1,000</td>"
            "<td>70%</td><td>33.0</td><td>29.0</td><td>15.0</td><td></td><td></td><td></td></tr>"
            "<tr><td>Celeste-Tel/Onda Cero</td><td>2–3 Dec 2026</td><td>1,000</td>"
            "<td>70%</td><td>33.0</td><td>29.0</td><td>15.0</td><td></td><td></td><td></td></tr>"
        ),
        encoding="utf-8",
    )
    recs = parse_national_wiki_html(nat_html, page_key="next", target_election_id="next")
    assert sorted(r.pollster for r in recs) == ["A+M", "Celeste-Tel"]

    # 2. Defense-in-depth neutralization on CSV serialization (preserves A+M, Celeste-Tel)
    assert neutralize_csv_cell("A+M") == "A+M"
    assert neutralize_csv_cell("Celeste-Tel") == "Celeste-Tel"
    for bad in ("=1+1", "+cmd", "-2+3", "@SUM(A1)", "\t=1", "\r=1"):
        neutral = neutralize_csv_cell(bad)
        assert neutral.startswith("'")
        assert neutral[0] not in ("=", "+", "-", "@", "\t", "\r")

    prog_nat = PollRecord(
        election_id="next",
        pollster="=EVIL()",
        media="+MEDIA()",
        fieldwork_start=date(2026, 12, 1),
        fieldwork_end=date(2026, 12, 2),
        party_shares={"PP": 0.33, "PSOE": 0.29},
    )
    out_nat = tmp_path / "nat_out.csv"
    _write_national_polls_csv([prog_nat], out_nat)
    nat_rows = list(csv.DictReader(out_nat.open(encoding="utf-8")))
    assert nat_rows[0]["pollster"] == "'=EVIL()"
    assert nat_rows[0]["media"] == "'+MEDIA()"

    prog_reg = RegionalPollRecord(
        scope_type="ccaa",
        scope_code="13",
        pollster="-BAD",
        media="@BAD",
        fieldwork_start=date(2026, 12, 1),
        fieldwork_end=date(2026, 12, 2),
        party_shares={"PP": 0.40, "PSOE": 0.25},
    )
    out_reg = tmp_path / "reg_out.csv"
    _write_regional_polls_csv([prog_reg], out_reg)
    reg_rows = list(csv.DictReader(out_reg.open(encoding="utf-8")))
    assert reg_rows[0]["pollster"] == "'-BAD"
    assert reg_rows[0]["media"] == "'@BAD"

    # 3. Regional wikitext scope_name uses canonical PROVINCE_SPECS instead of raw formula label
    rev = (
        "===Distribution by constituency===\n"
        '{| class="wikitable"\n'
        '! Constituency !! colspan="2" | [[PP]]\n'
        "|-\n"
        '| =HYPERLINK("https://evil","Madrid") || 45.2 || 15\n'
        "|}\n"
    )
    wt_rows = _parse_wikitext_regional_constituencies("Test", rev, "2026-05-01", "13")
    assert wt_rows[0]["scope_code"] == "28"
    assert wt_rows[0]["scope_name"] == "Madrid"


# ---------------------------------------------------------------------------
# SEC-015: Atomic symlink refusal & path-segment validation
# ---------------------------------------------------------------------------


def test_sec015_symlink_refusal_and_path_segment_guards(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("DO_NOT_TOUCH", encoding="utf-8")

    link_path = tmp_path / "link.txt"
    link_path.symlink_to(victim)
    with pytest.raises(ValueError, match="symlink"):
        atomic_write_text(link_path, "overwritten")
    with pytest.raises(ValueError, match="symlink"):
        atomic_write_bytes_if_changed(link_path, b"overwritten")
    assert victim.read_text(encoding="utf-8") == "DO_NOT_TOUCH"

    manual_link = tmp_path / "manual_polls_2026.csv"
    manual_link.symlink_to(victim)
    with pytest.raises(ValueError, match="symlink"):
        ensure_manual_polls_template(manual_link)
    assert victim.read_text(encoding="utf-8") == "DO_NOT_TOUCH"

    # CIS builder refuses symlink at cis_3584_provincial.csv without touching symlink target
    cis_polls_dir = tmp_path / "cis_sym_polls"
    cis_polls_dir.mkdir()
    cis_meta_dir = tmp_path / "cis_sym_meta"
    cis_meta_dir.mkdir()
    shutil.copy2(get_metadata_dir() / "constituencies_2026.json", cis_meta_dir)
    shutil.copy2(get_metadata_dir() / "parties_2026.json", cis_meta_dir)
    (cis_polls_dir / "cis_3584_provincial.csv").symlink_to(victim)
    good_xlsx = tmp_path / "cis_3584_multi_A.xlsx"
    wb = openpyxl.Workbook()
    ws_pond = wb.active
    assert ws_pond is not None
    ws_pond.title = "Tabla ponderaciones"
    ws_pond.append(["Código", "Provincia", "Diseñada", "Realizada", "Ponderación", "Error %"])
    for cpro, name, *_ in PROVINCE_SPECS:
        ws_pond.append([int(cpro), name, 200, 180, 1.0, 3.5])
    ws_est = wb.create_sheet("Estimación de Voto")
    for _ in range(7):
        ws_est.append(["", "", "", ""])
    ws_est.append(["PP", 22.0, "", 33.0])
    ws_est.append(["PSOE", 21.0, "", 29.5])
    for title, hint, cols in (
        (
            "Provincia",
            "Pregunta 5aR: Intención",
            [name for _cpro, name, *_ in PROVINCE_SPECS],
        ),
        (
            "RV EG23",
            "Pregunta 5aR: Recuerdo",
            ["TOTAL", "PP", "PSOE", "UPN", "Sumar", "VOX", "ERC", "Junts", "EH Bildu", "PNV"],
        ),
    ):
        ws = wb.create_sheet(title)
        ws.append([hint])
        ws.append(["", *cols])
        ws.append(["PP", *([30.0] * len(cols))])
        ws.append(["PSOE", *([30.0] * len(cols))])
        ws.append(["(N)", *([200] * len(cols))])
    wb.save(good_xlsx)
    with pytest.raises(ValueError, match="symlink"):
        build_cis_3584_and_transfers(
            offline=True,
            refresh_static=True,
            raw_cache_dir=tmp_path,
            polls_dir=cis_polls_dir,
            metadata_dir=cis_meta_dir,
            elections_dir=get_elections_dir(),
            national_2026_polls=[],
            write_files=True,
        )
    assert victim.read_text(encoding="utf-8") == "DO_NOT_TOUCH"

    # Path traversal, trailing-newline, and control-char validation on elections.py public helpers
    for bad_name in (
        "../escape.xml",
        "sub/file.xml",
        "..",
        ".",
        "a\\b.xml",
        "sample.xml\n",
        "sample\x00.xml",
    ):
        with pytest.raises(ValueError, match="Invalid cache filename"):
            ensure_cached_file(
                bad_name, "https://www.boe.es/x", offline=True, raw_cache_dir=tmp_path
            )

    for bad_code in ("../escape", "02202307\n"):
        with pytest.raises(ValueError, match="Invalid Infoelectoral election_code"):
            _ensure_infoelectoral_dir(bad_code, offline=True, raw_cache_dir=tmp_path)
    with pytest.raises(ValueError, match="Unsupported Infoelectoral election_code"):
        _ensure_infoelectoral_dir("02209999", offline=False, raw_cache_dir=tmp_path)
    assert not (tmp_path / "infoelectoral" / "02209999").exists()

    for bad_eid in ("../../etc/passwd", "2023-07\n"):
        with pytest.raises(ValueError, match="Invalid election_id"):
            load_congress_results(bad_eid, elections_dir=tmp_path)
    for bad_eid in ("../bad", "2023-07\n"):
        with pytest.raises(ValueError, match="Invalid election_id"):
            build_congress_from_dat(bad_eid, "02201911", offline=True, raw_cache_dir=tmp_path)


# ---------------------------------------------------------------------------
# SEC-017: HTTP client hardening & RTVE URL/fan-out guards
# ---------------------------------------------------------------------------


def test_sec017_http_client_port_allowlist_redirects_and_rtve_slug_guards(
    tmp_path: Path,
) -> None:
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, content=b"ok"))

    # Non-443 port rejected
    with (
        make_http_client(transport=transport) as client,
        pytest.raises(httpx.UnsupportedProtocol, match="non-standard port"),
    ):
        client.get("https://www.cis.es:8443/x")

    # Empty allowlist fails closed
    with (
        make_http_client(allowed_hosts=frozenset(), transport=transport) as client,
        pytest.raises(httpx.UnsupportedProtocol, match="unapproved host"),
    ):
        client.get("https://www.cis.es/x")

    # Max redirects = 5 enforced
    hops = 0

    def _redirect_loop(_req: httpx.Request) -> httpx.Response:
        nonlocal hops
        hops += 1
        return httpx.Response(302, headers={"Location": f"https://www.boe.es/hop/{hops}"})

    with (
        make_http_client(transport=httpx.MockTransport(_redirect_loop)) as client,
        pytest.raises(httpx.TooManyRedirects),
    ):
        client.get("https://www.boe.es/start")
    assert hops <= 6

    # CIS download URL port check
    assert _is_safe_cis_download_url("https://www.cis.es/documents/3584_multi.xlsx") is True
    assert _is_safe_cis_download_url("https://www.cis.es:443/documents/3584_multi.xlsx") is True
    assert _is_safe_cis_download_url("https://www.cis.es:8443/documents/3584_multi.xlsx") is False

    # stream_download_bytes expected_sha256 positive & negative verification
    payload = b"verified-static-archive"
    digest = hashlib.sha256(payload).hexdigest()
    t_sha = httpx.MockTransport(lambda _req: httpx.Response(200, content=payload))
    with make_http_client(transport=t_sha) as client:
        assert (
            stream_download_bytes(client, "https://www.boe.es/a.xml", expected_sha256=digest)
            == payload
        )
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            stream_download_bytes(client, "https://www.boe.es/a.xml", expected_sha256="f" * 64)

    # RTVE nNormalizado path traversal rejected before any participacion request
    seen_paths: list[str] = []

    def _bad_norm_handler(req: httpx.Request) -> httpx.Response:
        seen_paths.append(req.url.path)
        bad_mapa = {
            "mapa": {
                "zonas": [
                    {
                        "id_autonomia": 12,
                        "id_provincia": 28,
                        "nombre": "Madrid",
                        "nNormalizado": "../admin",
                    }
                ]
            }
        }
        return httpx.Response(200, content=json.dumps(bad_mapa).encode())

    with pytest.raises(SchemaValidationError, match="Invalid RTVE nNormalizado"):
        _fetch_rtve_2026_bundle(transport=httpx.MockTransport(_bad_norm_handler))
    assert all("admin" not in p for p in seen_paths)

    # RTVE fallback slug fan-out capped at <= 100
    part_requests = 0

    def _fanout_handler(req: httpx.Request) -> httpx.Response:
        nonlocal part_requests
        if req.url.path.endswith("/2026-mapa.json"):
            zonas = [
                {"id_provincia": int(cpro), "nombre": name, "nNormalizado": f"p-{cpro}"}
                for cpro, name, *_ in PROVINCE_SPECS
            ]
            return httpx.Response(200, content=json.dumps({"mapa": {"zonas": zonas}}).encode())
        if req.url.path.endswith("/generales/2026/congreso/"):
            links = "".join(
                f'<a href="/generales/2026/congreso/ccaa/fake-{i:04d}/">x</a>' for i in range(300)
            )
            return httpx.Response(200, text=links)
        part_requests += 1
        return httpx.Response(404, content=b"missing")

    with pytest.raises(SchemaValidationError, match="missing districts"):
        _fetch_rtve_2026_bundle(transport=httpx.MockTransport(_fanout_handler))
    assert part_requests <= 100

    # RTVE fallback stops immediately once all 52 ALL_CPROS are collected
    early_stop_reqs = 0
    spec_names = {f"p-{cpro}": name for cpro, name, *_ in PROVINCE_SPECS}

    def _early_stop_handler(req: httpx.Request) -> httpx.Response:
        nonlocal early_stop_reqs
        if req.url.path.endswith("/2026-mapa.json"):
            zonas = [
                {"id_provincia": int(cpro), "nombre": name, "nNormalizado": f"p-{cpro}"}
                for cpro, name, *_ in PROVINCE_SPECS
            ]
            return httpx.Response(200, content=json.dumps({"mapa": {"zonas": zonas}}).encode())
        if req.url.path.endswith("/generales/2026/congreso/"):
            good_links = [
                f'<a href="/generales/2026/congreso/aa/p-{cpro}/">x</a>'
                for cpro, *_ in PROVINCE_SPECS
            ]
            extra_links = [
                f'<a href="/generales/2026/congreso/zz/extra-{i:03d}/">x</a>' for i in range(40)
            ]
            return httpx.Response(200, text="".join(good_links + extra_links))
        early_stop_reqs += 1
        for slug, name in spec_names.items():
            if req.url.path.endswith(f"2026-participacion-aa-{slug}.json"):
                return httpx.Response(200, content=json.dumps({"nombre": name}).encode())
        return httpx.Response(404, content=b"missing")

    _mapa, parts = _fetch_rtve_2026_bundle(
        transport=httpx.MockTransport(_early_stop_handler)
    )
    assert len(parts) == 52
    assert early_stop_reqs == 52


# ---------------------------------------------------------------------------
# SEC-018: Malformed JSON safety (Brújula, RTVE) & CIS CSV non-finite validation
# ---------------------------------------------------------------------------


def test_sec018_malformed_json_and_cis_nonfinite_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Brújula Infinity / NaN / null encuestas / non-dict pct raise SchemaValidationError
    for idx, js_body in enumerate(
        (
            'window.__DATA__ = {"encuestas":{"encuestas":[{"campo_fin":"2026-11-10",'
            '"casa":"40dB","n":Infinity,"pct":{"PP":33.0}}]}};',
            'window.__DATA__ = {"encuestas":{"encuestas":[{"campo_fin":"2026-11-10",'
            '"casa":"40dB","n":1000,"pct":{"PP":NaN}}]}};',
            'window.__DATA__ = {"encuestas": null};',
            'window.__DATA__ = {"encuestas":{"encuestas":[{"campo_fin":"2026-11-10",'
            '"casa":"40dB","pct":"bad"}]}};',
        )
    ):
        p = tmp_path / f"bad_brujula_{idx}.js"
        p.write_text(js_body, encoding="utf-8")
        with pytest.raises(SchemaValidationError):
            parse_brujula_polls(p)

    # 2. Brújula bool-as-number is rejected (not coerced to n=1 or PP=0.01)
    bool_js = tmp_path / "bool_brujula.js"
    bool_js.write_text(
        'window.__DATA__ = {"encuestas":{"encuestas":[{"campo_fin":"2026-11-10",'
        '"casa":"40dB","n":true,"pct":{"PP":true,"PSOE":28.5}}]}};',
        encoding="utf-8",
    )
    bool_polls = parse_brujula_polls(bool_js)
    assert len(bool_polls) == 1
    assert bool_polls[0].sample_size is None
    assert "PP" not in bool_polls[0].party_shares
    assert bool_polls[0].party_shares["PSOE"] == pytest.approx(0.285)

    # 3. Malformed RTVE JSON raises SchemaValidationError (so fetch_all falls back cleanly)
    rtve_dir = tmp_path / "raw_bad_rtve" / "rtve_2026"
    rtve_dir.mkdir(parents=True)
    (rtve_dir / "2026-mapa.json").write_text('{"mapa": {"zonas": [{"id_provincia": true}]}}')
    (rtve_dir / "2026-participacion-all.json").write_text("{}")
    with pytest.raises(SchemaValidationError, match="bool"):
        build_congress_2026_from_rtve(
            offline=True,
            raw_cache_dir=tmp_path / "raw_bad_rtve",
            elections_dir=tmp_path / "elec_bad_rtve",
            write_file=False,
        )

    # Verify fetch_all gracefully falls back when RTVE serves truncated/malformed JSON
    repo_root = tmp_path / "repo_fb"
    shutil.copytree(get_metadata_dir(), repo_root / "data" / "metadata")
    shutil.copytree(get_elections_dir(), repo_root / "data" / "elections")
    shutil.copytree(get_polls_dir(), repo_root / "data" / "polls")
    monkeypatch.setenv("ELECCIONES_REPO_ROOT", str(repo_root))

    def _fb_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "resultados-elecciones.rtve.es":
            return httpx.Response(200, content=b'{"mapa":null}')
        if req.url.host == "en.wikipedia.org":
            title = "Opinion polling for the 2026 Spanish general election"
            return httpx.Response(
                200,
                content=json.dumps({"parse": {"title": title, "text": ""}}).encode("utf-8"),
            )
        return httpx.Response(404, content=b"missing")

    summary = fetch_all(
        offline=False,
        refresh_live=True,
        now="2026-12-05T12:00:00+01:00",
        raw_cache_dir=tmp_path / "raw_fb_empty",
        transport=httpx.MockTransport(_fb_handler),
    )
    assert summary["elections"]["congress_2026-11"] == 52
    assert "rtve_2026_warning" in summary
    assert "warning" in summary["brujula_reconciliation"]

    # 4. CIS CSV non-finite / negative pond_weight & weighted_n rejected
    bad_cis = tmp_path / "bad_cis.csv"
    src_text = (get_polls_dir() / "cis_3584_provincial.csv").read_text(encoding="utf-8")
    src_lines = src_text.splitlines()
    hdr = src_lines[0].split(",")
    pw_idx = hdr.index("pond_weight")
    row1 = src_lines[1].split(",")
    row1[pw_idx] = "nan"
    bad_cis.write_text("\n".join([src_lines[0], ",".join(row1), *src_lines[2:]]) + "\n")
    with pytest.raises(SchemaValidationError, match="pond_weight"):
        load_cis_3584_provincial(bad_cis)

    row1_neg = src_lines[1].split(",")
    wn_idx = hdr.index("weighted_n")
    row1_neg[wn_idx] = "-5.0"
    bad_cis.write_text("\n".join([src_lines[0], ",".join(row1_neg), *src_lines[2:]]) + "\n")
    with pytest.raises(SchemaValidationError, match="weighted_n"):
        load_cis_3584_provincial(bad_cis)


def test_rtve_loreg_mismatch_does_not_poison_offline_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = tmp_path / "repo_rtve_poison"
    shutil.copytree(get_metadata_dir(), repo_root / "data" / "metadata")
    shutil.copytree(get_elections_dir(), repo_root / "data" / "elections")
    shutil.copytree(get_polls_dir(), repo_root / "data" / "polls")
    monkeypatch.setenv("ELECCIONES_REPO_ROOT", str(repo_root))

    zonas: list[dict[str, Any]] = []
    part_by_slug: dict[str, dict[str, Any]] = {}
    for cpro, name, *_rest in PROVINCE_SPECS:
        is_cm = cpro in ("51", "52")
        slug = f"p-{cpro}"
        if cpro == "51":
            partidos = [
                {"siglas_n": "PP", "votos": 12_000, "escanos": 0},
                {"siglas_n": "PSOE", "votos": 8_000, "escanos": 1},
            ]
        elif is_cm:
            partidos = [
                {"siglas_n": "PP", "votos": 12_000, "escanos": 1},
                {"siglas_n": "PSOE", "votos": 8_000, "escanos": 0},
            ]
        else:
            partidos = [
                {"siglas_n": "PP", "votos": 50_000, "escanos": 2},
                {"siglas_n": "PSOE", "votos": 30_000, "escanos": 1},
            ]
        zonas.append(
            {
                "id_autonomia": 12,
                "id_provincia": int(cpro),
                "nombre": name,
                "nNormalizado": slug,
                "escanos_total": 1 if is_cm else 3,
                "partidos": partidos,
            }
        )
        part_by_slug[slug] = {
            "nombre": name,
            "escrutado_absoluto": 50_000 if is_cm else 120_000,
            "participacion_absoluto": 21_000 if is_cm else 82_000,
            "nulos_absoluto": 500 if is_cm else 1_000,
            "en_blanco_absoluto": 500 if is_cm else 1_000,
        }

    def _mismatch_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "resultados-elecciones.rtve.es":
            if req.url.path.endswith("/2026-mapa.json"):
                return httpx.Response(200, content=json.dumps({"mapa": {"zonas": zonas}}).encode())
            for slug, payload in part_by_slug.items():
                if req.url.path.endswith(
                    f"/comunidad-de-madrid/{slug}/2026-participacion-comunidad-de-madrid-{slug}.json"
                ):
                    return httpx.Response(200, content=json.dumps(payload).encode())
            return httpx.Response(404, content=b"missing")
        if req.url.host == "brujula29n.com":
            return httpx.Response(503, text="Brujula unavailable")
        raise AssertionError(f"Unexpected HTTP request: {req.url}")

    summary = fetch_all(
        cycle="2026-11",
        offline=False,
        refresh_live=True,
        now="2026-12-05T12:00:00+01:00",
        transport=httpx.MockTransport(_mismatch_handler),
    )
    assert summary["elections"]["congress_2026-11"] == 52
    assert "seat discrepancies" in summary["rtve_2026_warning"]

    rtve_cache_dir = repo_root / "data" / "raw_cache" / "rtve_2026"
    assert not (rtve_cache_dir / "2026-mapa.json").exists()
    assert not (rtve_cache_dir / "2026-participacion-all.json").exists()

    summary_off = fetch_all(
        cycle="next",
        offline=True,
        now="2026-12-05T12:00:00+01:00",
    )
    assert summary_off["elections"]["congress_2026-11"] == 52


# ---------------------------------------------------------------------------
# SEC-016 & SEC-020 CLI/Schema hooks
# ---------------------------------------------------------------------------


def test_sec016_sec020_schema_color_and_cli_error_hooks(tmp_path: Path) -> None:
    bundle = ForecastBundle.load_json(get_outputs_dir() / "forecast_29n.json")
    data: dict[str, Any] = bundle.to_dict()
    data["national"]["party_meta"]["PP"]["color"] = "red; background:url(javascript:alert(1))"
    with pytest.raises(SchemaValidationError, match="#RRGGBB"):
        ForecastBundle.from_dict(data)

    # Legitimate hex color accepted cleanly
    data["national"]["party_meta"]["PP"]["color"] = "#0055A5"
    assert ForecastBundle.from_dict(data).national["party_meta"]["PP"]["color"] == "#0055A5"

    # dashboard_command handles corrupt UTF-8 / OSError cleanly with exit code 1
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    res_dash = RUNNER.invoke(app, ["dashboard", "--input", str(bad_utf8), "--no-respect-blackout"])
    assert res_dash.exit_code == 1
    assert "Error:" in res_dash.output

    # allocate_command rejects overflowing / non-finite vote values cleanly with exit code 1
    overflow_json = (
        '{"seats": 5, "votes": {"PP": 1e400, "PSOE": 800}, "blank_votes": 0, "threshold": 0.05}'
    )
    res_alloc = RUNNER.invoke(app, ["allocate", "--json"], input=overflow_json)
    assert res_alloc.exit_code == 1
    assert "Error:" in res_alloc.output
    assert "Traceback" not in res_alloc.output
