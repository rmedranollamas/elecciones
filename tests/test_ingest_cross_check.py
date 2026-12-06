"""Behavioral tests for Brújula 29N cross-check scraping, reconciliation, and manual overlays."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from elecciones.ingest.cross_check import (
    apply_manual_poll_overlay,
    ensure_brujula_js,
    ensure_manual_polls_template,
    load_manual_overlays,
    parse_brujula_polls,
    reconcile_with_brujula,
)
from elecciones.schemas import ManualPollOverlay, PollRecord, SchemaValidationError


def test_ensure_brujula_js_online_scraping_asset_fallback_and_errors(tmp_path: Path) -> None:
    # Offline missing raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Missing cached Brújula"):
        ensure_brujula_js(offline=True, raw_cache_dir=tmp_path / "empty")

    # Online HTML scraping -> /assets/datos.abc123.js fails 404,
    # falls back to /en/polls/datos.abc123.js
    cache_live = tmp_path / "live_cache"
    js_body = b'window.__DATA__ = {"encuestas":{"encuestas":[]}};'

    def _fallback_asset_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/en/polls/":
            return httpx.Response(200, text='<script src="/assets/datos.abc123.js"></script>')
        if req.url.path == "/assets/datos.abc123.js":
            return httpx.Response(404, content=b"not here")
        if req.url.path == "/en/polls/datos.abc123.js":
            return httpx.Response(200, content=js_body)
        return httpx.Response(404, content=b"missing")

    js_path = ensure_brujula_js(
        offline=False,
        refresh_live=True,
        raw_cache_dir=cache_live,
        transport=httpx.MockTransport(_fallback_asset_handler),
    )
    assert js_path.name == "brujula29n_datos.abc123.js"
    assert js_path.read_bytes() == js_body

    # refresh_live=False reuses cached file without issuing HTTP requests
    reused = ensure_brujula_js(
        offline=False,
        refresh_live=False,
        raw_cache_dir=cache_live,
        transport=httpx.MockTransport(
            lambda r: (_ for _ in ()).throw(AssertionError(f"Unexpected HTTP: {r.url}"))
        ),
    )
    assert reused == js_path

    # Missing datos.*.js reference in HTML: returns cached file if present,
    # else raises SchemaValidationError
    no_ref_transport = httpx.MockTransport(
        lambda _r: httpx.Response(200, text="<html><body>no bundle</body></html>")
    )
    assert (
        ensure_brujula_js(
            offline=False,
            refresh_live=True,
            raw_cache_dir=cache_live,
            transport=no_ref_transport,
        )
        == js_path
    )
    with pytest.raises(SchemaValidationError, match="Could not find datos"):
        ensure_brujula_js(
            offline=False,
            refresh_live=True,
            raw_cache_dir=tmp_path / "empty_no_ref",
            transport=no_ref_transport,
        )

    # All JS asset URLs return 404 -> raises SchemaValidationError
    all_404 = httpx.MockTransport(
        lambda req: (
            httpx.Response(200, text='<script src="datos.dead01.js"></script>')
            if req.url.path == "/en/polls/"
            else httpx.Response(404, content=b"missing")
        )
    )
    with pytest.raises(SchemaValidationError, match="Failed downloading Brújula JS asset"):
        ensure_brujula_js(
            offline=False,
            refresh_live=True,
            raw_cache_dir=tmp_path / "all_404",
            transport=all_404,
        )

    # Network HTTP error falls back to existing cache, or re-raises when cache is empty
    http_500 = httpx.MockTransport(lambda _r: httpx.Response(500, content=b"err"))
    assert (
        ensure_brujula_js(
            offline=False, refresh_live=True, raw_cache_dir=cache_live, transport=http_500
        )
        == js_path
    )
    with pytest.raises(httpx.HTTPStatusError):
        ensure_brujula_js(
            offline=False,
            refresh_live=True,
            raw_cache_dir=tmp_path / "empty_500",
            transport=http_500,
        )


def test_parse_brujula_polls_filtering_edge_cases_and_errors(tmp_path: Path) -> None:
    bad_js1 = tmp_path / "no_brace.js"
    bad_js1.write_text("var x = 1;", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Invalid JS"):
        parse_brujula_polls(bad_js1)

    bad_json = tmp_path / "bad_json.js"
    bad_json.write_text("window.__DATA__ = {bad json;", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Invalid JSON"):
        parse_brujula_polls(bad_json)

    arr_js = tmp_path / "arr.js"
    arr_js.write_text("window.__DATA__ = [1, 2, 3];", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Invalid JS payload"):
        parse_brujula_polls(arr_js)

    not_dict = tmp_path / "list.js"
    not_dict.write_text("window.__DATA__ = {};", encoding="utf-8")
    assert parse_brujula_polls(not_dict) == []

    bad_list = tmp_path / "bad_list.js"
    bad_list.write_text('window.__DATA__ = {"encuestas": {"encuestas": "bad"}};', encoding="utf-8")
    with pytest.raises(SchemaValidationError, match=r"encuestas\.encuestas"):
        parse_brujula_polls(bad_list)

    # Exercise blackout cutoff (> 2026-11-23), missing campo_fin, inverted dates,
    # formula-prefixed pollster, pct=None, unmapped party, and valid row kept.
    items = [
        "not-a-dict",
        {"casa": "NoEnd", "campo_fin": "", "pct": {"PP": 33.0}},
        {"casa": "BlackoutFirm", "campo_fin": "2026-11-25", "pct": {"PP": 33.0}},
        {"casa": "=EVIL", "campo_fin": "2026-11-10", "pct": {"PP": 33.0}},
        {"casa": "NoPct", "campo_fin": "2026-11-10", "pct": None},
        {"casa": "UnmappedOnly", "campo_fin": "2026-11-10", "pct": {"UNKNOWN": 50.0, "PP": 150.0}},
        {
            "casa": "40dB",
            "medio": "El País",
            "campo_ini": "2026-11-15",
            "campo_fin": "2026-11-12",  # inverted -> clamped to 2026-11-12
            "n": 1500,
            "pct": {"PP": 32.0, "PSOE": 29.5, "Sumar": 7.0, "UNKNOWN": 3.0},
        },
    ]
    edge_js = tmp_path / "edges.js"
    edge_js.write_text(
        f"window.__DATA__ = {json.dumps({'encuestas': {'encuestas': items}})};",
        encoding="utf-8",
    )
    recs = parse_brujula_polls(edge_js)
    assert len(recs) == 1
    assert recs[0].pollster == "40dB"
    assert recs[0].fieldwork_start == date(2026, 11, 12)
    assert recs[0].fieldwork_end == date(2026, 11, 12)
    assert recs[0].party_shares == pytest.approx({"PP": 0.32, "PSOE": 0.295, "FA_FV": 0.07})


def test_reconcile_with_brujula_exact_fuzzy_unmatched_and_discrepancies() -> None:
    def _mk_poll(
        pollster: str,
        media: str,
        d_end: date,
        pp: float,
        *,
        is_cis: bool = False,
    ) -> PollRecord:
        return PollRecord(
            election_id="2026-11",
            pollster=pollster,
            media=media,
            fieldwork_start=d_end,
            fieldwork_end=d_end,
            pub_date=d_end,
            sample_size=1200,
            turnout=None,
            is_cis=is_cis,
            party_shares={"PP": pp, "PSOE": 0.28, "VOX": 0.14},
        )

    wiki_polls = [
        _mk_poll("Sigma Dos", "El Mundo", date(2026, 11, 10), 0.36),
        _mk_poll("40dB", "El País", date(2026, 11, 15), 0.31),
        _mk_poll("CIS", "CIS", date(2026, 11, 16), 0.28, is_cis=True),
    ]
    brujula_polls = [
        _mk_poll("Sigma Dos", "El Mundo", date(2026, 11, 10), 0.30),
        # Second identical Sigma Dos row in Brújula has no second wiki row -> unmatched
        _mk_poll("Sigma Dos", "El Mundo", date(2026, 11, 10), 0.30),
        # +-1 day offset from wiki 2026-11-15
        _mk_poll("40dB", "El País", date(2026, 11, 14), 0.31),
        # Completely unmatched pollster
        _mk_poll("GAD3", "ABC", date(2026, 11, 18), 0.34),
    ]
    report = reconcile_with_brujula(wiki_polls, brujula_polls)
    assert report["wikipedia_total"] == 2
    assert report["brujula_total"] == 4
    assert report["matched_polls"] == 2
    assert len(report["unmatched_in_wikipedia"]) == 2
    assert {u["pollster"] for u in report["unmatched_in_wikipedia"]} == {"Sigma Dos", "GAD3"}
    assert len(report["flagged_discrepancies"]) == 1
    assert report["flagged_discrepancies"][0]["pollster"] == "Sigma Dos"
    assert report["flagged_discrepancies"][0]["diffs_pp"]["PP"] == pytest.approx(6.0)
    assert report["max_abs_diff_pp"]["PP"] == pytest.approx(6.0)
    assert report["mean_abs_diff_pp"]["PP"] == pytest.approx(3.0)


def test_manual_overlay_csv_comments_and_override_add_exclude_edges(tmp_path: Path) -> None:
    assert load_manual_overlays(tmp_path / "missing.csv") == []

    tpl = ensure_manual_polls_template(tmp_path / "manual.csv")
    # Calling again when present is idempotent
    assert ensure_manual_polls_template(tpl) == tpl
    header = tpl.read_text(encoding="utf-8")
    # Write a comment line + blank action row + real add row
    cols = header.strip().split(",")
    row_vals = {c: "" for c in cols}
    row_vals.update(
        {
            "action": "add",
            "election_id": "2026-11",
            "pollster": "IMOP",
            "media": "El Confidencial",
            "fieldwork_start": "2026-11-18",
            "fieldwork_end": "2026-11-20",
            "sample_size": "1500",
            "PP": "0.32",
            "PSOE": "0.28",
        }
    )
    blank_row = ",".join("" for _ in cols)
    add_row = ",".join(row_vals[c] for c in cols)
    tpl.write_text(f"{header}# comment line\n{blank_row}\n{add_row}\n", encoding="utf-8")
    loaded = load_manual_overlays(tpl)
    assert len(loaded) == 1
    assert loaded[0].action == "add"
    assert loaded[0].poll.pollster == "IMOP"

    def _mk(pollster: str, media: str, pp: float, d: date = date(2026, 11, 10)) -> PollRecord:
        return PollRecord(
            election_id="2026-11",
            pollster=pollster,
            media=media,
            fieldwork_start=d,
            fieldwork_end=d,
            pub_date=d,
            sample_size=1200,
            turnout=None,
            is_cis=False,
            party_shares={"PP": pp, "PSOE": 0.28, "VOX": 0.14},
        )

    # Duplicate matching base polls collapsed on override;
    # unmatched override appended; add replaces existing
    p1 = _mk("FirmA", "ElPais", 0.34)
    p1_dup = _mk("FirmA", "ElPais", 0.35)
    p2 = _mk("FirmB", "ABC", 0.34)
    ovs = [
        ManualPollOverlay(action="override", poll=_mk("FirmA", "ElPais", 0.39)),
        ManualPollOverlay(action="override", poll=_mk("FirmC", "LaRazon", 0.38)),
        ManualPollOverlay(action="add", poll=_mk("FirmB", "ABC", 0.37)),
        ManualPollOverlay(action="add", poll=_mk("FirmD", "Voz", 0.31, date(2026, 11, 11))),
        ManualPollOverlay(action="exclude", poll=_mk("FirmC", "", 0.38)),
        # Non-matching election_id and fieldwork_end must not exclude FirmA
        ManualPollOverlay(
            action="exclude",
            poll=PollRecord(
                election_id="next",
                pollster="FirmA",
                media="",
                fieldwork_start=date(2026, 11, 10),
                fieldwork_end=date(2026, 11, 10),
                party_shares={},
                allow_empty_shares=True,
            ),
        ),
        ManualPollOverlay(action="exclude", poll=_mk("FirmA", "ElPais", 0.34, date(2026, 11, 9))),
    ]
    merged = apply_manual_poll_overlay([p1, p1_dup, p2], ovs)
    by_p = {p.pollster: p for p in merged}
    assert set(by_p.keys()) == {"FirmA", "FirmB", "FirmD"}
    assert by_p["FirmA"].party_shares["PP"] == pytest.approx(0.39)
    assert by_p["FirmB"].party_shares["PP"] == pytest.approx(0.37)
    assert by_p["FirmD"].party_shares["PP"] == pytest.approx(0.31)
