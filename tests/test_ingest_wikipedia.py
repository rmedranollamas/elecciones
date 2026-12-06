"""Behavioral tests for Wikipedia MediaWiki fetching, poll table parsing, and overwrite guards."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import pytest
from bs4 import BeautifulSoup

from elecciones.config import TRACKER_CYCLE_START_DATE
from elecciones.ingest.wikipedia import (
    _expand_wikitable_grid,
    _infer_tracker_heading_year,
    _parse_fieldwork_dates,
    _parse_party_pct,
    _parse_sample_size,
    _parse_turnout,
    _select_scenario_rows,
    _write_national_polls_csv,
    _write_regional_polls_csv,
    build_national_2015_2023_polls,
    build_national_2026_polls,
    build_national_tracker_polls,
    build_regional_2026_polls,
    build_regional_tracker_polls,
    ensure_wiki_html,
    load_national_polls,
    load_regional_polls,
    normalize_pollster_key,
    parse_national_wiki_html,
    parse_regional_wiki_html,
)
from elecciones.schemas import PollRecord, RegionalPollRecord, SchemaValidationError


def test_ensure_wiki_html_mediawiki_api_and_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing cached Wikipedia HTML"):
        ensure_wiki_html("2026-11", offline=True, raw_cache_dir=tmp_path / "empty")

    def _wiki_ok(req: httpx.Request) -> httpx.Response:
        assert req.url.host == "en.wikipedia.org"
        payload = {
            "parse": {
                "title": "Opinion polling for the next Spanish general election",
                "text": "<table><tr><td>ok</td></tr></table>",
            }
        }
        return httpx.Response(200, content=json.dumps(payload).encode("utf-8"))

    cache_dir = tmp_path / "raw_cache"
    path = ensure_wiki_html(
        "next",
        offline=False,
        refresh_live=True,
        raw_cache_dir=cache_dir,
        transport=httpx.MockTransport(_wiki_ok),
    )
    txt = path.read_text(encoding="utf-8")
    assert txt.startswith("<!-- elecciones-wiki-title: Opinion polling for the next")
    assert "<table><tr><td>ok</td></tr></table>" in txt

    # MediaWiki API error payload raises FileNotFoundError
    err_transport = httpx.MockTransport(
        lambda _r: httpx.Response(
            200, content=json.dumps({"error": {"code": "missingtitle"}}).encode("utf-8")
        )
    )
    with pytest.raises(FileNotFoundError, match="unavailable"):
        ensure_wiki_html(
            "next",
            offline=False,
            refresh_live=True,
            raw_cache_dir=tmp_path / "err_cache",
            transport=err_transport,
        )


def test_wikipedia_cell_date_header_and_scenario_helpers() -> None:
    assert normalize_pollster_key("JM") == "JM&A"

    # _parse_fieldwork_dates variants
    assert _parse_fieldwork_dates("2026-11-10", 2026, None) == (
        date(2026, 11, 10),
        date(2026, 11, 10),
        2026,
    )
    assert _parse_fieldwork_dates("2026-11-01 to 2026-11-03", 2026, None) == (
        date(2026, 11, 1),
        date(2026, 11, 3),
        2026,
    )
    assert _parse_fieldwork_dates("2026-11-05 to 2026-11-01", 2026, None) is None
    assert _parse_fieldwork_dates("28 Dec 2025 – 3 Jan 2026", 2026, None) == (
        date(2025, 12, 28),
        date(2026, 1, 3),
        2026,
    )
    # Cross-year rollover when prev_end_month is Jan/Feb and next row is Dec without year
    assert _parse_fieldwork_dates("10–12 Dec", 2026, 1) == (
        date(2025, 12, 10),
        date(2025, 12, 12),
        2025,
    )
    assert _parse_fieldwork_dates("Mar – Apr 2025", 2025, None) == (
        date(2025, 3, 15),
        date(2025, 4, 15),
        2025,
    )
    assert _parse_fieldwork_dates("30–31 Feb 2026", 2026, None) is None
    assert _parse_fieldwork_dates("29–20 Jan 2026", 2026, None) is None
    assert _parse_fieldwork_dates("bad date string", 2026, None) is None

    assert _parse_sample_size("?") is None
    assert _parse_sample_size("abc") is None
    assert _parse_sample_size("1,500.0") == 1500
    assert _parse_turnout("?") is None
    assert _parse_turnout("68–70%") == pytest.approx(0.69)
    assert _parse_turnout("72.5%") == pytest.approx(0.725)
    assert _parse_turnout("105%") is None

    assert _parse_party_pct("?") == (None, False)
    assert _parse_party_pct("11/12") == (None, False)
    assert _parse_party_pct("32.5 140") == (32.5, True)
    assert _parse_party_pct("32", require_decimal=True) == (None, False)
    assert _parse_party_pct("32 135", require_decimal=False) == (32.0, False)
    assert _parse_party_pct("105.0") == (None, False)

    # Header extraction from <a title>, <img alt>, multi-row header, and _infer_tracker_heading_year
    soup = BeautifulSoup(
        """
        <h2>2026</h2>
        <h3>References</h3>
        <table class="wikitable">
          <tr>
            <th rowspan="2">Polling firm</th>
            <th rowspan="2">Fieldwork date</th>
            <th colspan="2"><a title="Left">L</a></th>
          </tr>
          <tr>
            <th><a title="PP"></a></th>
            <th><img alt="PSOE"/></th>
          </tr>
          <tr><th>Sigma Dos</th><td>10–12 Dec 2026</td><td>34.0</td><td>28.0</td></tr>
        </table>
        """,
        "lxml",
    )
    tbl = soup.find("table")
    assert tbl is not None
    assert _infer_tracker_heading_year(tbl, 2027) == 2026
    hdrs, rows = _expand_wikitable_grid(tbl)
    assert hdrs[0][2] == "PP" and hdrs[0][3] == "PSOE"
    assert len(rows) == 1

    # _select_scenario_rows singleton + 2023-07 unified SUMAR
    scen_out = _select_scenario_rows(
        [
            {
                "_scenario_gid": 1,
                "fieldwork_end": date(2023, 6, 1),
                "pollster": "F",
                "shares": {"PP": 30.0},
            },
            {
                "_scenario_gid": 2,
                "fieldwork_end": date(2023, 6, 2),
                "pollster": "G",
                "shares": {"SUMAR": 14.0, "PP": 31.0},
            },
            {
                "_scenario_gid": 2,
                "fieldwork_end": date(2023, 6, 2),
                "pollster": "G",
                "shares": {"SUMAR": 11.0, "PODEMOS": 4.0, "PP": 31.0},
            },
        ],
        "2023-07",
    )
    assert len(scen_out) == 2 and "PODEMOS" not in scen_out[1]["shares"]


def test_parse_national_and_regional_wiki_html_fa_fv_exit_poll_and_rollover(tmp_path: Path) -> None:
    html_bad = tmp_path / "bad.html"
    html_bad.write_text("<html><body><p>no tables</p></body></html>", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Found 0"):
        parse_national_wiki_html(html_bad, page_key="2026-11", target_election_id="2026-11")
    with pytest.raises(KeyError, match="Unsupported election cycle"):
        parse_national_wiki_html(html_bad, page_key="bad", target_election_id="1999-01")

    # National 2023-07 table with FA_FV colspan=2, exit poll (>50,000 on election day) excluded,
    # rowspan scenario collapsed, and duplicate row deduped
    nat_23 = tmp_path / "nat_23.html"
    nat_23.write_text(
        """
        <html><body>
        <h3>Voting intention estimates</h3>
        <table class="wikitable">
          <tr>
            <th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th><th>Turnout</th>
            <th>PP</th><th>PSOE</th><th>VOX</th><th>FA</th><th>FV</th>
          </tr>
          <tr>
            <td>RTVE-FORTA</td><td>23 Jul 2023</td><td>150,000</td><td>70</td>
            <td>32.0</td><td>30.0</td><td>13.0</td><td>10.0</td><td>2.0</td>
          </tr>
          <tr>
            <td rowspan="2">RowspanFirm</td><td>10–12 Jul 2023</td><td>1,200</td><td>68</td>
            <td>34.5</td><td>28.0</td><td>13.0</td><td colspan="2">14.2</td>
          </tr>
          <tr>
            <td>10–12 Jul 2023</td><td>1,200</td><td>68</td>
            <td>34.0</td><td>28.5</td><td>13.0</td><td colspan="2">14.0</td>
          </tr>
          <tr>
            <td>DupFirm</td><td>11–13 Jul 2023</td><td>1,000</td><td>70</td>
            <td>33.0</td><td>29.0</td><td>14.0</td><td>11.0</td><td></td>
          </tr>
          <tr>
            <td>DupFirm</td><td>11–13 Jul 2023</td><td>1,000</td><td>70</td>
            <td>33.5</td><td>28.5</td><td>14.0</td><td>11.0</td><td></td>
          </tr>
        </table>
        </body></html>
        """,
        encoding="utf-8",
    )
    recs_23 = parse_national_wiki_html(nat_23, page_key="2023-07", target_election_id="2023-07")
    assert [r.pollster for r in recs_23] == ["RowspanFirm", "DupFirm"]
    assert recs_23[0].party_shares["FA_FV"] == pytest.approx(0.142)
    assert recs_23[0].party_shares["PP"] == pytest.approx(0.345)

    # Regional table with FA_FV colspan=2, seat-only row skipped,
    # out-of-window skipped, and major 0.0 stripped
    reg_html = tmp_path / "reg.html"
    reg_html.write_text(
        """
        <html><body>
        <h3>Unknown scope heading</h3>
        <table class="wikitable"><tr><th>A</th></tr><tr><td>1</td></tr></table>
        <h3>Valencia</h3>
        <table class="wikitable">
          <tr><th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th><th>Turnout</th>
              <th>PP</th><th>PSOE</th><th>FA</th><th>FV</th></tr>
          <tr><td>2026</td><td>2026</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
          <tr><td>SeatOnly</td><td>1–3 Oct 2026</td><td>1,000</td><td>70</td>
              <td>16</td><td>10</td><td>5</td><td></td></tr>
          <tr><td>ValFirm</td><td>10–14 Oct 2026</td><td>1,500</td><td>71.5</td>
              <td>0.0</td><td>28.0</td><td colspan="2">14.2</td></tr>
          <tr><td>OutWindow</td><td>1–3 Jan 2020</td><td>1,000</td><td>65</td>
              <td>30.5</td><td>30.0</td><td>10.0</td><td></td></tr>
        </table>
        </body></html>
        """,
        encoding="utf-8",
    )
    reg_polls = parse_regional_wiki_html(reg_html)
    assert len(reg_polls) == 1
    assert reg_polls[0].scope_type == "province"
    assert reg_polls[0].scope_code == "46"
    assert reg_polls[0].pollster == "ValFirm"
    assert "PP" not in reg_polls[0].party_shares
    assert reg_polls[0].party_shares["FA_FV"] == pytest.approx(0.142)


def test_build_national_2015_2023_since_branches_and_overwrite_drop_guards(tmp_path: Path) -> None:
    cache_dir = tmp_path / "raw_cache"
    wiki_dir = cache_dir / "wiki_html"
    wiki_dir.mkdir(parents=True)
    polls_dir = tmp_path / "polls"
    polls_dir.mkdir()

    def _mk_nat_html(date_cell: str, firm: str = "GAD3") -> str:
        return (
            "<html><body><h2>Voting intention estimates</h2><table class='wikitable'>"
            "<tr><th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th>"
            "<th>Turnout</th><th>PP</th><th>PSOE</th><th>VOX</th></tr>"
            f"<tr><td>{firm}</td><td>{date_cell}</td><td>1,000</td><td>70%</td>"
            "<td>33.0</td><td>29.0</td><td>14.0</td></tr></table></body></html>"
        )

    for key, dt_cell in (
        ("2015-12", "10–12 Dec 2015"),
        ("2016-06", "10–12 Jun 2016"),
        ("2019-04", "10–12 Apr 2019"),
        ("2019-11", "1–3 Nov 2019"),
        ("2023-07-early", "10–12 Jun 2022"),
        ("2023-07", "10–12 Jul 2023"),
        ("2026-11-early", "10–12 Dec 2024"),
        ("2026-11", "10–12 Nov 2026"),
    ):
        (wiki_dir / f"{key}.html").write_text(_mk_nat_html(dt_cell), encoding="utf-8")

    all_hist = build_national_2015_2023_polls(
        since=2015, offline=True, raw_cache_dir=cache_dir, polls_dir=polls_dir, write_file=True
    )
    assert {r.election_id for r in all_hist} == {
        "2015-12",
        "2016-06",
        "2019-04",
        "2019-11",
        "2023-07",
    }

    # since=2019 preserves older 2015/2016 rows in national_2015_2023.csv while returning >= 2019
    since_19 = build_national_2015_2023_polls(
        since=2019, offline=True, raw_cache_dir=cache_dir, polls_dir=polls_dir, write_file=True
    )
    assert {r.election_id for r in since_19} == {"2019-04", "2019-11", "2023-07"}
    assert len(load_national_polls(polls_dir / "national_2015_2023.csv")) == 6

    # >50% row drop overwrite guard on national_2015_2023, national_2026,
    # regional_2026, and regional_tracker
    twelve_nat_23 = [
        PollRecord(
            election_id="2023-07",
            pollster=f"Firm{i}",
            media="Press",
            fieldwork_start=date(2023, 7, 1),
            fieldwork_end=date(2023, 7, 2),
            sample_size=1000,
            party_shares={"PP": 0.34, "PSOE": 0.29, "VOX": 0.14},
        )
        for i in range(12)
    ]
    _write_national_polls_csv(twelve_nat_23, polls_dir / "national_2015_2023.csv")
    with pytest.warns(RuntimeWarning, match=">50% drop"):
        kept_hist = build_national_2015_2023_polls(
            since=2023, offline=True, raw_cache_dir=cache_dir, polls_dir=polls_dir, write_file=True
        )
    assert len(kept_hist) == 12

    twelve_nat_26 = [
        PollRecord(
            election_id="2026-11",
            pollster=f"Firm{i}",
            media="Press",
            fieldwork_start=date(2026, 11, 1),
            fieldwork_end=date(2026, 11, 2),
            sample_size=1000,
            party_shares={"PP": 0.34, "PSOE": 0.29, "VOX": 0.14},
        )
        for i in range(12)
    ]
    _write_national_polls_csv(twelve_nat_26, polls_dir / "national_2026.csv")
    with pytest.warns(RuntimeWarning, match=">50% drop"):
        kept_26 = build_national_2026_polls(
            offline=True,
            refresh_static=True,
            raw_cache_dir=cache_dir,
            polls_dir=polls_dir,
            write_file=True,
        )
    assert len(kept_26) == 12

    twelve_reg_26 = [
        RegionalPollRecord(
            scope_type="ccaa",
            scope_code="13",
            pollster=f"Firm{i}",
            media="Press",
            fieldwork_start=date(2026, 10, 1),
            fieldwork_end=date(2026, 10, 2),
            sample_size=1000,
            party_shares={"PP": 0.42, "PSOE": 0.24},
        )
        for i in range(12)
    ]
    _write_regional_polls_csv(twelve_reg_26, polls_dir / "regional_2026.csv")
    (wiki_dir / "2026-11-sub.html").write_text(
        "<h3>Madrid</h3><table class='wikitable'>"
        "<tr><th>Firm</th><th>Fieldwork</th><th>N</th><th>T</th><th>PP</th><th>PSOE</th></tr>"
        "<tr><td>CEO</td><td>1–5 Oct 2026</td><td>1,500</td><td>—</td>"
        "<td>42.0</td><td>24.0</td></tr>"
        "</table>",
        encoding="utf-8",
    )
    with pytest.warns(RuntimeWarning, match=">50% drop"):
        kept_reg = build_regional_2026_polls(
            offline=True,
            refresh_static=True,
            raw_cache_dir=cache_dir,
            polls_dir=polls_dir,
            write_file=True,
        )
    assert len(kept_reg) == 12

    _write_regional_polls_csv(twelve_reg_26, polls_dir / "regional_tracker.csv")
    (wiki_dir / "next-sub.html").write_text(
        "<!-- elecciones-wiki-title: Sub-national opinion polling for the "
        "next Spanish general election -->\n"
        "<h3>Madrid</h3><table class='wikitable'>"
        "<tr><th>Firm</th><th>Fieldwork</th><th>N</th><th>T</th><th>PP</th><th>PSOE</th></tr>"
        "<tr><td>GAD3</td><td>1–5 Dec 2026</td><td>1,500</td><td>—</td>"
        "<td>42.0</td><td>24.0</td></tr>"
        "</table>",
        encoding="utf-8",
    )
    with pytest.warns(RuntimeWarning, match=">50% drop"):
        kept_reg_tr = build_regional_tracker_polls(
            offline=True,
            raw_cache_dir=cache_dir,
            polls_dir=polls_dir,
            write_file=True,
            now=date(2026, 12, 10),
        )
    assert len(kept_reg_tr) == 12

    # Offline missing HTML falls back to existing CSV snapshots cleanly
    empty_raw = tmp_path / "empty_raw"
    assert (
        len(
            build_national_2015_2023_polls(
                since=2023, offline=True, raw_cache_dir=empty_raw, polls_dir=polls_dir
            )
        )
        == 12
    )
    assert (
        len(
            build_national_2026_polls(
                offline=True, refresh_static=True, raw_cache_dir=empty_raw, polls_dir=polls_dir
            )
        )
        == 12
    )
    assert (
        len(
            build_regional_2026_polls(
                offline=True, refresh_static=True, raw_cache_dir=empty_raw, polls_dir=polls_dir
            )
        )
        == 12
    )
    assert len(load_regional_polls(polls_dir / "regional_tracker.csv")) == 12
    assert date(2026, 11, 30) == TRACKER_CYCLE_START_DATE


def test_wikipedia_html_edge_cases_and_missing_csv_fallbacks(tmp_path: Path) -> None:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    # 1. ensure_wiki_html without resolved title omits HTML title comment
    p_no_title = ensure_wiki_html(
        "next",
        offline=False,
        refresh_live=True,
        raw_cache_dir=tmp_path / "raw_nt",
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                content=json.dumps({"parse": {"title": "", "text": "<p>hi</p>"}}).encode("utf-8"),
            )
        ),
    )
    assert p_no_title.read_text(encoding="utf-8") == "<p>hi</p>"

    # 2. _expand_wikitable_grid on empty table, short link <a title>, sup.reference removal,
    # non-numeric colspan, and gap cells
    empty_tbl = BeautifulSoup("<table class='wikitable'></table>", "lxml").find("table")
    assert empty_tbl is not None
    assert _expand_wikitable_grid(empty_tbl) == ([], [])

    complex_tbl = BeautifulSoup(
        """
        <table class="wikitable">
          <tr>
            <th rowspan="2">Polling firm</th>
            <th rowspan="2">Fieldwork date</th>
            <th colspan="bad"><a title="PP">P</a></th>
            <th></th>
          </tr>
          <tr></tr>
          <tr>
            <td>Firm<sup class="reference">[1]</sup></td>
            <td>1–3 Nov 2026</td>
            <td>34.5</td>
          </tr>
        </table>
        """,
        "lxml",
    ).find("table")
    assert complex_tbl is not None
    hdrs, body = _expand_wikitable_grid(complex_tbl)
    assert hdrs[0][2] == "PP"
    assert hdrs[0][3] == ""
    assert body[0][0][3] in {"Firm [1]", "Firm"}

    # 3. Date, turnout, pct, and scenario middle-turnout (~68%) edge cases
    assert _parse_fieldwork_dates("?", 2026, None) is None
    assert _parse_fieldwork_dates("2026-02-30", 2026, None) is None
    assert _parse_fieldwork_dates("1–2–3 Jan 2026", 2026, None) is None
    assert _parse_fieldwork_dates("15 BadMonth 2026", 2026, None) is None
    assert _parse_fieldwork_dates("BadStart–10 Jan 2026", 2026, None) is None
    assert _parse_fieldwork_dates("28 Dec–3 Jan 2026", 2026, None) == (
        date(2025, 12, 28),
        date(2026, 1, 3),
        2026,
    )
    assert _parse_turnout("abc") is None
    assert _parse_party_pct("105") == (None, False)

    scen_mid = _select_scenario_rows(
        [
            {
                "_scenario_gid": 1,
                "fieldwork_end": date(2026, 11, 1),
                "pollster": "F",
                "turnout": 0.75,
                "shares": {"PP": 34.0, "PSOE": 28.0},
                "_row_order": 1,
            },
            {
                "_scenario_gid": 1,
                "fieldwork_end": date(2026, 11, 1),
                "pollster": "F",
                "turnout": 0.68,
                "shares": {"PP": 33.5, "PSOE": 28.5},
                "_row_order": 2,
            },
        ],
        "2026-11",
    )
    assert scen_mid[0]["turnout"] == pytest.approx(0.68)

    # 4. parse_national_wiki_html defensive row skips: empty col0, year banner, 1-cell row,
    # unparseable date, invalid pollster, FA_FV 0.0, and aware datetime now=
    nat_edges = tmp_path / "nat_edges.html"
    nat_edges.write_text(
        """
        <html><body>
        <h3>Voting intention estimates</h3>
        <table class="wikitable">
          <tr><th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th><th>Turnout</th>
              <th>PP</th><th>PSOE</th><th>FA</th><th>FV</th></tr>
          <tr><td></td><td>1–3 Dec 2026</td><td>1,000</td><td>70</td>
              <td>33.0</td><td>29.0</td><td>6.0</td><td>2.0</td></tr>
          <tr><td colspan="8">2026</td></tr>
          <tr><td>OnlyOneCell</td></tr>
          <tr><td>40dB</td><td>not-a-date</td><td>1,000</td><td>70</td>
              <td>33.0</td><td>29.0</td><td></td><td></td></tr>
          <tr><td>https://bad.url</td><td>2–4 Dec 2026</td><td>1,000</td><td>70</td>
              <td>33.0</td><td>29.0</td><td></td><td></td></tr>
          <tr><td>40dB/Prisa</td><td>2–4 Dec 2026</td><td>1,000</td><td>70</td>
              <td>33.0</td><td>29.0</td><td colspan="2">0.0</td></tr>
        </table>
        </body></html>
        """,
        encoding="utf-8",
    )
    recs = parse_national_wiki_html(
        nat_edges,
        page_key="next",
        target_election_id="next",
        now=datetime(2026, 12, 10, 12, 0, tzinfo=ZoneInfo("Europe/Madrid")),
    )
    assert len(recs) == 1
    assert "FA_FV" not in recs[0].party_shares

    # 5. parse_regional_wiki_html defensive skips: no heading, empty table, year banner,
    # 1-cell row, unparseable date, span > 60d, invalid pollster, duplicate row
    reg_edges = tmp_path / "reg_edges.html"
    reg_edges.write_text(
        """
        <html><body>
        <table class="wikitable"><tr><th>NoHeading</th></tr><tr><td>1</td></tr></table>
        <h3>Madrid</h3>
        <table class="wikitable"></table>
        <h3>Madrid</h3>
        <table class="wikitable">
          <tr><th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th><th>Turnout</th>
              <th>PP</th><th>PSOE</th><th>FA</th><th>FV</th></tr>
          <tr><td></td><td>1–3 Dec 2026</td><td>1,000</td><td>70</td>
              <td>42.0</td><td>22.0</td><td></td><td></td></tr>
          <tr><td colspan="8">2026</td></tr>
          <tr><td>OnlyOneCell</td></tr>
          <tr><td>GAD3</td><td>bad-date</td><td>1,000</td><td>70</td>
              <td>42.0</td><td>22.0</td><td></td><td></td></tr>
          <tr><td>GAD3</td><td>2026-09-01 to 2026-12-05</td><td>1,000</td><td>70</td>
              <td>42.0</td><td>22.0</td><td></td><td></td></tr>
          <tr><td>=EVIL</td><td>1–3 Dec 2026</td><td>1,000</td><td>70</td>
              <td>42.0</td><td>22.0</td><td></td><td></td></tr>
          <tr><td>GAD3/ABC</td><td>1–3 Dec 2026</td><td>1,000</td><td>70</td>
              <td>42.0</td><td>22.0</td><td colspan="2">0.0</td></tr>
          <tr><td>GAD3/ABC</td><td>1–3 Dec 2026</td><td>1,000</td><td>70</td>
              <td>42.5</td><td>21.5</td><td colspan="2">0.0</td></tr>
        </table>
        </body></html>
        """,
        encoding="utf-8",
    )
    reg_recs = parse_regional_wiki_html(
        reg_edges,
        min_date=TRACKER_CYCLE_START_DATE,
        max_date=None,
        now=date(2026, 12, 10),
    )
    assert len(reg_recs) == 1
    assert reg_recs[0].party_shares["PP"] == pytest.approx(0.42)

    # 6. Offline missing HTML with NO existing CSV raises FileNotFoundError;
    # redirected tracker HTML with NO existing CSV returns empty list cleanly
    empty_raw = tmp_path / "empty_raw2"
    empty_polls = tmp_path / "empty_polls2"
    with pytest.raises(FileNotFoundError):
        build_national_2026_polls(offline=True, raw_cache_dir=empty_raw, polls_dir=empty_polls)
    with pytest.raises(FileNotFoundError):
        build_regional_2026_polls(offline=True, raw_cache_dir=empty_raw, polls_dir=empty_polls)

    redir_raw = tmp_path / "redir_raw"
    (redir_raw / "wiki_html").mkdir(parents=True)
    (redir_raw / "wiki_html" / "next.html").write_text(
        "<!-- elecciones-wiki-title: Opinion polling for the 2026 Spanish general election -->\n",
        encoding="utf-8",
    )
    (redir_raw / "wiki_html" / "next-sub.html").write_text(
        "<!-- elecciones-wiki-title: Sub-national opinion polling for the 2026 "
        "Spanish general election -->\n",
        encoding="utf-8",
    )
    assert (
        build_national_tracker_polls(
            offline=True, raw_cache_dir=redir_raw, polls_dir=empty_polls, write_file=False
        )
        == []
    )
    assert (
        build_regional_tracker_polls(
            offline=True, raw_cache_dir=redir_raw, polls_dir=empty_polls, write_file=False
        )
        == []
    )
