"""Tests for Milestone 2 ingestion, 1,750-seat verification, CIS #3584 IPF, and overlays."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner

from elecciones.cli import app
from elecciones.config import (
    BLACKOUT_CUTOFF_DATE_2026,
    ELECTION_DATE_2026,
    HISTORICAL_ELECTION_DATES,
    get_elections_dir,
    get_metadata_dir,
    get_polls_dir,
    get_raw_cache_dir,
)
from elecciones.ingest import (
    apply_manual_poll_overlay,
    ensure_manual_polls_template,
    load_cis_3584_provincial,
    load_coalition_transfers,
    load_congress_results,
    load_manual_overlays,
    load_national_polls,
    load_regional_polls,
)
from elecciones.ingest.cross_check import (
    ensure_brujula_js,
    parse_brujula_polls,
    reconcile_with_brujula,
)
from elecciones.models.dhondt import allocate_dhondt_loreg
from elecciones.schemas import (
    ManualPollOverlay,
    PollRecord,
    load_constituencies_catalog,
    load_parties_catalog,
)


def test_historical_congress_1750_seats_exact_reproduction() -> None:
    elections_dir = get_elections_dir()
    total_seats_checked = 0
    for eid in HISTORICAL_ELECTION_DATES:
        rows = load_congress_results(eid, elections_dir)
        assert len(rows) == 52
        election_seats = 0
        for rec in rows:
            res = allocate_dhondt_loreg(rec.to_allocation_input())
            for party, expected_seats in rec.party_seats.items():
                assert res.seats.get(party, 0) == expected_seats, (
                    f"{eid} cpro={rec.cpro} party={party}: "
                    f"got {res.seats.get(party, 0)} != expected {expected_seats}"
                )
            assert sum(res.seats.values()) == rec.seats
            election_seats += rec.seats
        assert election_seats == 350
        total_seats_checked += election_seats
    assert total_seats_checked == len(HISTORICAL_ELECTION_DATES) * 350


def test_europarl_2024_errata_and_regional_2024_2026_snapshots() -> None:
    ep_csv = get_elections_dir() / "europarl_2024_06.csv"
    assert ep_csv.is_file()
    with ep_csv.open("r", encoding="utf-8", newline="") as fh:
        ep_rows = list(csv.DictReader(fh))
    assert len(ep_rows) == 52
    assert sum(int(r["votes_PSOE"]) for r in ep_rows) == 5_291_102
    assert sum(int(r["votes_JUNTS"]) for r in ep_rows) == 442_140
    assert sum(int(r["votes_SALF"]) for r in ep_rows) > 750_000

    reg_csv = get_elections_dir() / "regional_2024_2026.csv"
    assert reg_csv.is_file()
    with reg_csv.open("r", encoding="utf-8", newline="") as fh:
        reg_rows = list(csv.DictReader(fh))
    assert len(reg_rows) >= 35
    ccaa_codes = {r["scope_code"] for r in reg_rows if r["scope_type"] == "ccaa"}
    assert {"01", "02", "07", "09", "11", "12", "16"}.issubset(ccaa_codes)


def test_metadata_constituencies_and_boe_candidacy_mask() -> None:
    consts = load_constituencies_catalog(get_metadata_dir() / "constituencies_2026.json")
    assert consts.get("28").seats_2026 == 38
    assert consts.get("11").seats_2026 == 8
    assert sum(c.seats_2026 for c in consts.constituencies) == 350

    parties = load_parties_catalog(get_metadata_dir() / "parties_2026.json")
    pp = parties.get("PP")
    upn_pp = parties.get("UPN_PP")
    assert pp.boe_mask_2026["31"] == 0
    assert upn_pp.boe_mask_2026["31"] == 1
    assert sum(upn_pp.boe_mask_2026.values()) == 1

    fv = parties.get("COMPROMIS_FV")
    assert {c for c, v in fv.boe_mask_2026.items() if v == 1} == {"03", "12", "46"}

    fa = parties.get("FA")
    for c in ("03", "12", "46", "35", "38", "07", "44", "51", "52"):
        assert fa.boe_mask_2026[c] == 0

    for zero_party in ("AC", "CUP", "UPL"):
        assert sum(parties.get(zero_party).boe_mask_2026.values()) == 0


def test_wikipedia_poll_csv_snapshots_validated() -> None:
    hist = load_national_polls(get_polls_dir() / "national_2015_2023.csv")
    polls_26 = load_national_polls(get_polls_dir() / "national_2026.csv")
    assert len(hist) >= 1800
    assert set(HISTORICAL_ELECTION_DATES).issubset(
        {p.election_id for p in hist} | {p.election_id for p in polls_26}
    )
    for p in hist:
        assert p.fieldwork_end < HISTORICAL_ELECTION_DATES[p.election_id] or (
            (p.sample_size or 0) <= 50_000
        )

    polls_2026 = load_national_polls(get_polls_dir() / "national_2026.csv")
    assert len(polls_2026) >= 500
    assert max(p.fieldwork_end for p in polls_2026) <= ELECTION_DATE_2026
    assert any(p.is_cis for p in polls_2026)
    assert all(not p.pollster.startswith("CIS (") for p in polls_2026)
    assert any("FA_FV" in p.party_shares for p in polls_2026)
    assert any("FA" in p.party_shares and "COMPROMIS_FV" in p.party_shares for p in polls_2026)

    reg = load_regional_polls(get_polls_dir() / "regional_2026.csv")
    assert len(reg) >= 60
    assert all(len(r.party_shares) >= 2 for r in reg)
    assert max(r.fieldwork_end for r in reg) <= BLACKOUT_CUTOFF_DATE_2026


def test_cis_3584_provincial_mask_ipf_and_coalition_transfers() -> None:
    cis_data = load_cis_3584_provincial(get_polls_dir() / "cis_3584_provincial.csv")
    parties = load_parties_catalog(get_metadata_dir() / "parties_2026.json")
    assert len(cis_data) == 52
    assert sum(row["n_realized"] for row in cis_data.values()) == 45_074

    for cpro, entry in cis_data.items():
        assert abs(sum(entry["raw_shares"].values()) - 1.0) < 1e-6
        assert abs(sum(entry["debias_shares"].values()) - 1.0) < 1e-6
        for pid in parties.party_ids():
            if parties.get(pid).boe_mask_2026[cpro] == 0:
                assert entry["raw_shares"][pid] == 0.0
                assert entry["debias_shares"][pid] == 0.0

    # De-biased Madrid PP exceeds raw CIS P5aR PP share
    assert cis_data["28"]["debias_shares"]["PP"] > cis_data["28"]["raw_shares"]["PP"]
    assert cis_data["31"]["debias_shares"]["UPN_PP"] > 0.20

    transfers = load_coalition_transfers(get_metadata_dir() / "coalition_transfers.json")
    assert "sumar_2023_split" in transfers
    assert "valencian_community" in transfers["sumar_2023_split"]
    assert "navarra_upn_pp_merger" in transfers
    assert transfers["unproclaimed_lists_2026"]["AC"]["proclaimed_districts"] == 0


def test_brujula_cross_check_and_manual_poll_overlay(tmp_path: Path) -> None:
    import json

    wiki_polls = load_national_polls(get_polls_dir() / "national_2026.csv")
    if list(get_raw_cache_dir().glob("brujula29n_datos.*.js")):
        js_path = ensure_brujula_js(offline=True, raw_cache_dir=get_raw_cache_dir())
        brujula = parse_brujula_polls(js_path)
        report = reconcile_with_brujula(wiki_polls, brujula)
        assert report["matched_polls"] >= 65
        assert report["mean_abs_diff_pp"]["PP"] < 0.25
        assert report["mean_abs_diff_pp"]["PSOE"] < 0.25

    # Deterministic offline Brújula JS parsing + reconciliation verification (works on CI)
    from elecciones.config import BLACKOUT_CUTOFF_DATE_2026

    sample_wp = [p for p in wiki_polls if p.fieldwork_end <= BLACKOUT_CUTOFF_DATE_2026][-3:]
    syn_items = []
    for idx, wp in enumerate(sample_wp):
        syn_items.append(
            {
                "casa": wp.pollster,
                "medio": wp.media or "Media",
                "campo_ini": wp.fieldwork_start.isoformat(),
                "campo_fin": wp.fieldwork_end.isoformat(),
                "n": wp.sample_size or 1000,
                "pct": {
                    "PP": round(
                        (wp.party_shares.get("PP", 0.30) + (0.02 if idx == 0 else 0.0)) * 100.0,
                        2,
                    ),
                    "PSOE": round(wp.party_shares.get("PSOE", 0.27) * 100.0, 2),
                    "VOX": round(wp.party_shares.get("VOX", 0.18) * 100.0, 2),
                },
            }
        )
    syn_js = tmp_path / "brujula29n_datos.syn.js"
    syn_js.write_text(
        f"window.__DATA__ = {json.dumps({'encuestas': {'encuestas': syn_items}})};",
        encoding="utf-8",
    )
    syn_parsed = parse_brujula_polls(syn_js)
    syn_report = reconcile_with_brujula(wiki_polls, syn_parsed)
    assert syn_report["matched_polls"] == len(sample_wp)
    assert len(syn_report["flagged_discrepancies"]) >= 1

    base_a = PollRecord(
        election_id="2026-11",
        pollster="40dB",
        media="Prisa",
        fieldwork_start=date(2026, 11, 10),
        fieldwork_end=date(2026, 11, 14),
        sample_size=2000,
        party_shares={"PP": 0.314, "PSOE": 0.299, "VOX": 0.183},
    )
    base_b = PollRecord(
        election_id="2026-11",
        pollster="GAD3",
        media="ABC",
        fieldwork_start=date(2026, 11, 11),
        fieldwork_end=date(2026, 11, 13),
        sample_size=1200,
        party_shares={"PP": 0.330, "PSOE": 0.270, "VOX": 0.180},
    )

    csv_path = tmp_path / "manual_polls_2026.csv"
    ensure_manual_polls_template(csv_path)
    assert load_manual_overlays(csv_path) == []

    overlays = [
        ManualPollOverlay(
            action="override",
            poll=PollRecord(
                election_id="2026-11",
                pollster="40dB",
                media="Prisa",
                fieldwork_start=date(2026, 11, 10),
                fieldwork_end=date(2026, 11, 14),
                sample_size=2000,
                party_shares={"PP": 0.320, "PSOE": 0.290, "VOX": 0.180},
            ),
        ),
        ManualPollOverlay(
            action="exclude",
            poll=PollRecord(
                election_id="2026-11",
                pollster="GAD3",
                fieldwork_start=date(2026, 11, 11),
                fieldwork_end=date(2026, 11, 13),
                party_shares={},
                allow_empty_shares=True,
            ),
        ),
        ManualPollOverlay(
            action="add",
            poll=PollRecord(
                election_id="2026-11",
                pollster="IMOP",
                media="El Confidencial",
                fieldwork_start=date(2026, 11, 18),
                fieldwork_end=date(2026, 11, 20),
                sample_size=1500,
                party_shares={"PP": 0.318, "PSOE": 0.272, "VOX": 0.188},
            ),
        ),
    ]
    merged = apply_manual_poll_overlay([base_a, base_b], overlays)
    assert len(merged) == 2
    assert merged[0].pollster == "40dB"
    assert abs(merged[0].party_shares["PP"] - 0.320) < 1e-12
    assert merged[1].pollster == "IMOP"


def test_cli_fetch_offline_and_blackout_guard() -> None:
    runner = CliRunner()
    res_blackout = runner.invoke(
        app,
        ["fetch", "--offline", "--now", "2026-11-25T12:00:00+01:00"],
    )
    assert res_blackout.exit_code == 0
    assert "blackout" in res_blackout.stdout.lower()

    res_offline = runner.invoke(
        app,
        ["fetch", "--offline", "--no-respect-blackout"],
    )
    assert res_offline.exit_code == 0
    assert "Data Ingestion Summary" in res_offline.stdout
    assert "Tracker National Polls" in res_offline.stdout


def test_benchmark_pollsters_excluded_and_aragon_cha_preserved() -> None:
    from elecciones.models.pollster_ratings import is_benchmark_or_excluded_pollster

    polls_dir = get_polls_dir()
    for fname in ("national_2015_2023.csv", "national_2026.csv"):
        polls = load_national_polls(polls_dir / fname)
        assert not [p.pollster for p in polls if is_benchmark_or_excluded_pollster(p.pollster)]

    reg = load_regional_polls(polls_dir / "regional_2026.csv")
    assert not [r.pollster for r in reg if is_benchmark_or_excluded_pollster(r.pollster)]
    assert any(r.scope_code == "02" and "CHA" in r.party_shares for r in reg)
    assert not any(
        any(tok in r.pollster.lower() for tok in ("general elections", "autonomous election"))
        for r in reg
    )


def test_cis_redebias_without_raw_cache(tmp_path: Path) -> None:
    from elecciones.ingest import build_cis_3584_and_transfers

    empty_cache = tmp_path / "empty_raw_cache"
    empty_cache.mkdir()
    rows_out, transfers = build_cis_3584_and_transfers(
        offline=False,
        refresh_static=False,
        raw_cache_dir=empty_cache,
        write_files=False,
    )
    assert len(rows_out) == 52
    assert abs(sum(rows_out["33"]["debias_shares"].values()) - 1.0) < 1e-6
    assert "cis_ipf_national_target_achieved" in transfers


def test_build_national_2026_polls_merges_split_early_page(tmp_path: Path) -> None:
    from elecciones.ingest.wikipedia import build_national_2026_polls

    wiki_dir = tmp_path / "raw" / "wiki_html"
    wiki_dir.mkdir(parents=True)
    polls_dir = tmp_path / "polls"
    polls_dir.mkdir()

    def _table_html(rows_html: str) -> str:
        return (
            '<table class="wikitable">'
            "<tr><th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th>"
            "<th>Turnout</th><th>PP</th><th>PSOE</th><th>Vox</th><th>Sumar</th></tr>"
            f"{rows_html}</table>"
        )

    (wiki_dir / "2026-11-early.html").write_text(
        "<h2>2024</h2>"
        + _table_html(
            "<tr><td>40dB/Prisa</td><td>27–30 Dec 2024</td><td>2,000</td>"
            "<td>?</td><td>33.0</td><td>29.0</td><td>14.0</td><td>6.0</td></tr>"
        )
        + "<h2>2023</h2>"
        + _table_html(
            "<tr><td>Sigma Dos/El Mundo</td><td>10–14 Dec 2023</td><td>1,500</td>"
            "<td>?</td><td>35.0</td><td>30.0</td><td>11.0</td><td>11.0</td></tr>"
        ),
        encoding="utf-8",
    )
    (wiki_dir / "2026-11.html").write_text(
        "<h3>Voting intention estimates</h3>"
        + _table_html(
            "<tr><td>40dB/Prisa</td><td>10–14 Nov 2026</td><td>2,000</td>"
            "<td>?</td><td>31.5</td><td>30.2</td><td>17.8</td><td>5.5</td></tr>"
            "<tr><td>40dB/Prisa</td><td>27–30 Dec 2024</td><td>2,000</td>"
            "<td>?</td><td>33.1</td><td>29.0</td><td>14.0</td><td>6.0</td></tr>"
        ),
        encoding="utf-8",
    )

    recs = build_national_2026_polls(
        offline=True,
        raw_cache_dir=tmp_path / "raw",
        polls_dir=polls_dir,
        write_file=True,
    )
    assert len(recs) == 3
    assert [r.fieldwork_end for r in recs] == [
        date(2023, 12, 14),
        date(2024, 12, 30),
        date(2026, 11, 14),
    ]
    # Overlapping poll prefers 2026-11 live page values
    assert abs(recs[1].party_shares["PP"] - 0.331) < 1e-6
    assert (polls_dir / "national_2026.csv").is_file()


def test_congress_2026_11_provisional_rtve_totals_and_boe_mask() -> None:
    rows = load_congress_results("2026-11", get_elections_dir())
    assert len(rows) == 52
    assert sum(r.seats for r in rows) == 350
    assert sum(r.validos for r in rows) > 28_000_000
    assert sum(r.blancos for r in rows) > 350_000

    tot_seats: dict[str, int] = {}
    for rec in rows:
        for pid, s in rec.party_seats.items():
            if s > 0:
                tot_seats[pid] = tot_seats.get(pid, 0) + s
    assert tot_seats == {
        "PP": 132,
        "PSOE": 116,
        "VOX": 52,
        "ERC": 11,
        "FA": 9,
        "EH_BILDU": 7,
        "JUNTS": 5,
        "ADELANTE": 4,
        "COMPROMIS_FV": 3,
        "BNG": 3,
        "PNV": 3,
        "CCA": 2,
        "UPN_PP": 2,
        "ARA_MES": 1,
    }
    parties = load_parties_catalog(get_metadata_dir() / "parties_2026.json")
    for rec in rows:
        for pid, votes in rec.party_votes.items():
            if pid == "OTROS":
                continue
            p_def = parties.get(pid)
            assert p_def.boe_mask_2026[rec.cpro] == 1 or votes == 0


def test_wiki_next_tracker_jan_rollover_and_redirect_non_clobber(tmp_path: Path) -> None:
    from elecciones.config import TRACKER_CYCLE_START_DATE
    from elecciones.ingest.cross_check import _BRUJULA_PARTY_MAP
    from elecciones.ingest.wikipedia import (
        _write_national_polls_csv,
        _write_regional_polls_csv,
        build_national_tracker_polls,
        build_regional_tracker_polls,
        parse_national_wiki_html,
        parse_regional_wiki_html,
    )
    from elecciones.schemas import RegionalPollRecord

    assert _BRUJULA_PARTY_MAP["UPN"] == "UPN_PP"

    jan_2027 = date(2027, 1, 5)
    wiki_dir = tmp_path / "raw" / "wiki_html"
    wiki_dir.mkdir(parents=True)
    polls_dir = tmp_path / "polls"
    polls_dir.mkdir()

    nat_top_dec_html = (
        "<h3>Voting intention estimates</h3>"
        '<table class="wikitable">'
        "<tr><th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th>"
        "<th>Turnout</th><th>PP</th><th>PSOE</th><th>Vox</th><th>Sumar</th></tr>"
        "<tr><td>40dB/Prisa</td><td>18–20 Dec</td><td>2,000</td>"
        "<td>?</td><td>31.5</td><td>29.5</td><td>17.5</td><td>6.0</td></tr>"
        "</table>"
    )
    p_nat = wiki_dir / "next.html"
    p_nat.write_text(nat_top_dec_html, encoding="utf-8")
    nat_recs = parse_national_wiki_html(
        p_nat, page_key="next", target_election_id="next", now=jan_2027
    )
    assert len(nat_recs) == 1
    assert nat_recs[0].fieldwork_end == date(2026, 12, 20)

    reg_top_dec_html = (
        "<h2>Madrid</h2>"
        '<table class="wikitable">'
        "<tr><th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th>"
        "<th>PP</th><th>PSOE</th><th>Vox</th><th>Más Madrid</th></tr>"
        "<tr><td>Sigma Dos/El Mundo</td><td>18–20 Dec</td><td>1,200</td>"
        "<td>42.0</td><td>21.5</td><td>14.5</td><td>11.0</td></tr>"
        "</table>"
    )
    p_reg = wiki_dir / "next-sub.html"
    p_reg.write_text(reg_top_dec_html, encoding="utf-8")
    reg_recs = parse_regional_wiki_html(
        p_reg, min_date=TRACKER_CYCLE_START_DATE, max_date=None, now=jan_2027
    )
    assert len(reg_recs) == 1
    assert reg_recs[0].fieldwork_end == date(2026, 12, 20)

    # Pre-populated tracker CSVs must stay intact if Wikipedia still redirects to 2026
    _write_national_polls_csv(nat_recs, polls_dir / "national_tracker.csv")
    _write_regional_polls_csv(reg_recs, polls_dir / "regional_tracker.csv")

    p_nat.write_text(
        "<!-- elecciones-wiki-title: Opinion polling for the 2026 Spanish general election -->\n"
        '<div class="redirectMsg">Redirect to 2026</div>' + nat_top_dec_html,
        encoding="utf-8",
    )
    p_reg.write_text(
        "<!-- elecciones-wiki-title: Sub-national opinion polling for the 2026 "
        "Spanish general election -->\n" + reg_top_dec_html,
        encoding="utf-8",
    )

    preserved_nat = build_national_tracker_polls(
        offline=True, raw_cache_dir=tmp_path / "raw", polls_dir=polls_dir, write_file=True
    )
    preserved_reg = build_regional_tracker_polls(
        offline=True, raw_cache_dir=tmp_path / "raw", polls_dir=polls_dir, write_file=True
    )
    assert len(preserved_nat) == 1 and preserved_nat[0].fieldwork_end == date(2026, 12, 20)
    assert len(preserved_reg) == 1 and isinstance(preserved_reg[0], RegionalPollRecord)
    assert len(load_national_polls(polls_dir / "national_tracker.csv")) == 1
    assert len(load_regional_polls(polls_dir / "regional_tracker.csv")) == 1


def test_fetch_all_rtve_fallback_brujula_reconciliation_and_missing_snap_error(
    tmp_path: Path,
) -> None:
    import json
    import shutil

    import httpx

    from elecciones.ingest import fetch_all

    meta_dir = tmp_path / "metadata"
    elec_dir = tmp_path / "elections"
    polls_dir = tmp_path / "polls"
    raw_cache = tmp_path / "raw_cache"
    shutil.copytree(get_metadata_dir(), meta_dir)
    shutil.copytree(get_elections_dir(), elec_dir)
    shutil.copytree(get_polls_dir(), polls_dir)

    wiki_polls = load_national_polls(polls_dir / "national_2026.csv")
    sample_wp = [
        p for p in wiki_polls if not p.is_cis and p.fieldwork_end <= BLACKOUT_CUTOFF_DATE_2026
    ][-1]
    brujula_payload = {
        "encuestas": {
            "encuestas": [
                {
                    "casa": sample_wp.pollster,
                    "medio": sample_wp.media or "Media",
                    "campo_ini": sample_wp.fieldwork_start.isoformat(),
                    "campo_fin": sample_wp.fieldwork_end.isoformat(),
                    "n": sample_wp.sample_size or 1000,
                    "pct": {
                        "PP": round(sample_wp.party_shares.get("PP", 0.30) * 100.0, 2),
                        "PSOE": round(sample_wp.party_shares.get("PSOE", 0.28) * 100.0, 2),
                        "VOX": round(sample_wp.party_shares.get("VOX", 0.16) * 100.0, 2),
                    },
                }
            ]
        }
    }
    tracker_html = (
        "<h3>Voting intention estimates</h3>"
        '<table class="wikitable">'
        "<tr><th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th>"
        "<th>Turnout</th><th>PP</th><th>PSOE</th><th>Vox</th></tr>"
        "<tr><td>40dB/Prisa</td><td>1–3 Dec 2026</td><td>1,200</td>"
        "<td>?</td><td>32.0</td><td>29.0</td><td>16.0</td></tr>"
        "</table>"
    )
    reg_tracker_html = (
        "<h2>Madrid</h2>"
        '<table class="wikitable">'
        "<tr><th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th>"
        "<th>PP</th><th>PSOE</th><th>Vox</th></tr>"
        "<tr><td>GAD3/ABC</td><td>1–3 Dec 2026</td><td>1,000</td>"
        "<td>43.0</td><td>21.0</td><td>14.0</td></tr>"
        "</table>"
    )

    def _handler(req: httpx.Request) -> httpx.Response:
        host = req.url.host
        if host == "resultados-elecciones.rtve.es":
            return httpx.Response(404, content=b"not found")
        if host == "en.wikipedia.org":
            page = req.url.params.get("page", "")
            if "Sub-national" in page:
                body = {"parse": {"title": page.replace("_", " "), "text": reg_tracker_html}}
            else:
                body = {"parse": {"title": page.replace("_", " "), "text": tracker_html}}
            return httpx.Response(200, content=json.dumps(body).encode("utf-8"))
        if host == "brujula29n.com":
            if req.url.path == "/en/polls/":
                return httpx.Response(200, text='<script src="/assets/datos.test01.js"></script>')
            if req.url.path == "/assets/datos.test01.js":
                return httpx.Response(
                    200,
                    text=f"window.__DATA__ = {json.dumps(brujula_payload)};",
                )
            return httpx.Response(404, content=b"missing")
        return httpx.Response(404, content=b"unexpected")

    summary = fetch_all(
        offline=False,
        refresh_live=True,
        now="2026-12-05T12:00:00+01:00",
        raw_cache_dir=raw_cache,
        metadata_dir=meta_dir,
        elections_dir=elec_dir,
        polls_dir=polls_dir,
        transport=httpx.MockTransport(_handler),
    )
    assert summary["elections"]["congress_2026-11"] == 52
    assert "rtve_2026_warning" in summary
    assert summary["brujula_reconciliation"]["matched_polls"] == 1
    assert summary["polls_tracker"] == 1
    assert summary["regional_polls_tracker"] == 1

    # Missing congress_2026_11.csv snapshot fails instead of silently falling back
    (elec_dir / "congress_2026_11.csv").unlink()
    with pytest.raises(FileNotFoundError, match="Missing RTVE"):
        fetch_all(
            offline=False,
            refresh_live=True,
            now="2026-12-05T12:00:00+01:00",
            raw_cache_dir=raw_cache,
            metadata_dir=meta_dir,
            elections_dir=elec_dir,
            polls_dir=polls_dir,
            transport=httpx.MockTransport(_handler),
        )
