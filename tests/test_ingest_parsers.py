"""Hermetic parser unit tests for BOE XML/PDF, DAT zip, Wikipedia, CIS, Brújula & schemas."""

from __future__ import annotations

import subprocess
from datetime import date, datetime
from pathlib import Path

import openpyxl
import pytest
from bs4 import BeautifulSoup
from typer.testing import CliRunner

from conftest import make_synthetic_poll
from elecciones.cli import app
from elecciones.config import BLACKOUT_BANNER, make_http_client
from elecciones.ingest.cis import (
    _cis_float,
    compute_non_cis_national_consensus,
    debias_cis_provincial_ipf,
    parse_cis_3584_provincial,
    parse_cis_3584_rv_eg23,
    parse_cis_3584_weights,
)
from elecciones.ingest.cross_check import (
    apply_manual_poll_overlay,
    ensure_manual_polls_template,
    load_manual_overlays,
    parse_brujula_polls,
    reconcile_with_brujula,
)
from elecciones.ingest.elections import (
    PROVINCE_SPECS,
    _parse_wikitext_regional_constituencies,
    _parse_wikitext_regional_overall,
    build_congress_from_dat,
    parse_boe_2023_cuadro_uno,
    parse_boe_2026_candidacy_mask,
    parse_boe_2026_seats,
    resolve_cpro_from_name,
)
from elecciones.ingest.party_registry import (
    canon_brujula_party,
    map_dat_candidacy_to_canonical,
    map_regional_party_token,
    resolve_party,
)
from elecciones.ingest.wikipedia import (
    _expand_wikitable_grid,
    _parse_fieldwork_dates,
    is_cis_third_party_reestimation,
    normalize_pollster_key,
    parse_national_wiki_html,
    parse_regional_wiki_html,
    split_pollster_and_media,
)
from elecciones.schemas import (
    AllocationResult,
    BatchAllocationResult,
    ForecastMetadata,
    ManualPollOverlay,
    PartyConstituencyProjection,
    PollRecord,
    PollsterRatingRecord,
    RegionalPollRecord,
    SchemaValidationError,
    load_constituencies_catalog,
    load_parties_catalog,
    parse_iso_date,
)

# ---------------------------------------------------------------------------
# BOE XML, Errata & PDF Cuadro I parsers + Infoelectoral .DAT fixed-width
# ---------------------------------------------------------------------------


def test_parse_boe_2026_seats_and_candidacy_mask_with_errata(tmp_path: Path) -> None:
    seats_xml = tmp_path / "boe_seats.xml"
    # Build table with number words matching PROVINCE_SPECS[cpro].seats_2023
    num_words = {
        1: "uno", 2: "dos", 3: "tres", 4: "cuatro", 5: "cinco", 6: "seis",
        7: "siete", 8: "ocho", 9: "nueve", 10: "diez", 11: "once", 12: "doce",
        13: "trece", 14: "catorce", 15: "quince", 16: "dieciséis",
        32: "treinta y dos", 37: "treinta y siete", 38: "treinta y ocho",
    }
    all_rows = "\n".join(
        f"<tr><td>{name}.</td><td>"
        f"{num_words.get(38 if cpro == '28' else (4 if cpro == '06' else s23), str(s23))}"
        f"</td></tr>"
        for cpro, name, _short, _ca, _s15, _s16, _s19, s23, _r, _c in PROVINCE_SPECS
    )
    seats_xml.write_text(f"<doc><texto><table>{all_rows}</table></texto></doc>", encoding="utf-8")
    parsed = parse_boe_2026_seats(seats_xml)
    assert len(parsed) == 52
    assert parsed["28"] == 38
    assert parsed["42"] == 2
    assert sum(parsed.values()) == 350

    cand_blocks = "\n".join(
        f"""
        <p class="centro_negrita">JUNTA ELECTORAL PROVINCIAL DE {name.upper()}</p>
        <p class="centro_cursiva">CONGRESO DE LOS DIPUTADOS</p>
        <p class="centro_redonda">1. Partido Popular (PP)</p>
        <p class="centro_redonda">2. Partido Socialista Obrero Español (PSOE)</p>
        <p class="centro_redonda">3. Candidatura Fantasma (CF)</p>
        <p class="centro_cursiva">Candidatura no proclamada</p>
        """
        for _cpro, name, *_rest in PROVINCE_SPECS
    )
    cand_xml = tmp_path / "boe_cand.xml"
    cand_xml.write_text(f"<doc><texto>{cand_blocks}</texto></doc>", encoding="utf-8")

    err_xml = tmp_path / "boe_err.xml"
    err_xml.write_text(
        """<doc><texto>
        <p class="centro_negrita">JUNTA ELECTORAL PROVINCIAL DE NAVARRA</p>
        <p class="centro_cursiva">CONGRESO DE LOS DIPUTADOS</p>
        <p class="centro_redonda">2. Partido Socialista Obrero Español (PSOE)</p>
        <p class="centro_redonda">Donde dice:</p>
        <p class="centro_redonda">2. Partido Socialista Obrero Español (PSOE)</p>
        <p class="centro_redonda">Debe decir:</p>
        <p class="centro_redonda">2. Euskal Herria Bildu (EH Bildu)</p>
        </texto></doc>""",
        encoding="utf-8",
    )
    mask = parse_boe_2026_candidacy_mask(cand_xml, err_xml)
    assert mask["28"]["PP"] == 1
    assert mask["31"].get("EH_BILDU") == 1
    assert "CF" not in cand_blocks or mask["28"].get("CF", 0) == 0


def test_parse_boe_2023_cuadro_uno_and_dat_fixed_width(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = ["CUADRO I", "PROVINCIA   CENSO   VOTANTES   VALIDOS   CAND   BLANCOS   NULOS"]
    for _cpro, name, *_rest in PROVINCE_SPECS:
        lines.append(f"{name}   100.000   70.000   69.000   68.000   1.000   1.000")
    fake_stdout = "\n".join(lines)

    fake_pdf = tmp_path / "cuadro.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setattr("shutil.which", lambda _cmd: "/usr/bin/pdftotext")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            args=[], returncode=0, stdout=fake_stdout, stderr=""
        ),
    )
    cuadro = parse_boe_2023_cuadro_uno(fake_pdf)
    assert len(cuadro) == 52
    assert cuadro["28"]["validos"] == 69_000
    assert cuadro["51"]["blancos"] == 1_000

    # Fixed-width Infoelectoral .DAT parser roundtrip
    cache_dir = tmp_path / "raw_cache"
    dat_dir = cache_dir / "infoelectoral" / "02202307"
    dat_dir.mkdir(parents=True)
    # 03: [8:14] code, [14:64] siglas, [64:214] denom
    line_03_a = ("02202307" + "000001" + "PP".ljust(50) + "PARTIDO POPULAR".ljust(150))
    line_03_b = ("02202307" + "000002" + "PSOE".ljust(50) + "PSOE".ljust(150))
    (dat_dir / "03022307.DAT").write_text(f"{line_03_a}\n{line_03_b}\n", encoding="latin-1")

    lines_07: list[str] = []
    lines_08: list[str] = []
    for cpro, name, *_rest in PROVINCE_SPECS:
        prefix = "022023070" + "01" + cpro + "9" + name[:14].ljust(50)
        # 07 offsets: censo[85:93], blancos[125:133], nulos[133:141], cand[141:149], seats[149:155]
        is_city = cpro in ("51", "52")
        dist_seats = "000001" if is_city else "000003"
        rec_07 = (
            prefix
            + (" " * (85 - len(prefix)))
            + "00100000"
            + (" " * 32)
            + "00001000"
            + "00001000"
            + "00068000"
            + dist_seats
        )
        lines_07.append(rec_07)
        c_rows = (
            (("000001", "00068000", "00001"), ("000002", "00000000", "00000"))
            if is_city
            else (("000001", "00038000", "00002"), ("000002", "00030000", "00001"))
        )
        for cand_code, votos, escanos in c_rows:
            rec_08 = "022023070" + "01" + cpro + "9" + cand_code + votos + escanos
            lines_08.append(rec_08)

    (dat_dir / "07022307.DAT").write_text("\n".join(lines_07) + "\n", encoding="latin-1")
    (dat_dir / "08022307.DAT").write_text("\n".join(lines_08) + "\n", encoding="latin-1")

    res = build_congress_from_dat(
        "2023-07",
        "02202307",
        offline=True,
        raw_cache_dir=cache_dir,
        elections_dir=tmp_path / "out_elections",
        write_file=True,
    )
    assert len(res) == 52
    assert res[0].blancos == 1000
    assert resolve_cpro_from_name("Junta Electoral Provincial de Alava") == "01"


# ---------------------------------------------------------------------------
# Wikipedia grids, dates, national/regional parsers & wikitext regional tables
# ---------------------------------------------------------------------------


def test_wikipedia_parsers_grid_dates_and_wikitext(tmp_path: Path) -> None:
    assert _parse_fieldwork_dates("28 Dec 2025–3 Jan 2026", 2025, None) == (
        date(2025, 12, 28),
        date(2026, 1, 3),
        2026,
    )
    assert split_pollster_and_media("Sigma Dos/El Mundo[1]") == ("Sigma Dos", "El Mundo")
    assert is_cis_third_party_reestimation("CIS (Opina 360)[a]")
    assert normalize_pollster_key("GAD3 / ABC [2]") == "GAD3"

    # Minimal national wikitable with colspan + CIS exclusion mark + election baseline skipped
    nat_html = tmp_path / "wiki_nat.html"
    nat_html.write_text(
        """
        <html><body>
        <h2>Voting intention estimates</h2>
        <table class="wikitable">
          <tr>
            <th>Polling firm/Commissioner</th>
            <th>Fieldwork date</th>
            <th>Sample size</th>
            <th>Turnout</th>
            <th>PP</th>
            <th>PSOE</th>
            <th>Vox</th>
            <th>Lead</th>
          </tr>
          <tr>
            <td>Sigma Dos/El Mundo[1]</td>
            <td>10–12 Nov 2026</td>
            <td>1,200</td>
            <td>70.5%</td>
            <td>34.5</td>
            <td>28.0</td>
            <td>13.5</td>
            <td>6.5</td>
          </tr>
          <tr>
            <td>CIS (Opina 360)</td>
            <td>5–8 Nov 2026</td>
            <td>2,000</td>
            <td>—</td>
            <td>31.0</td>
            <td>32.0</td>
            <td>12.0</td>
            <td>1.0</td>
          </tr>
          <tr>
            <td><b>2023 general election</b></td>
            <td>23 Jul 2023</td>
            <td>—</td>
            <td>66.6%</td>
            <td>33.1</td>
            <td>31.7</td>
            <td>12.4</td>
            <td>1.4</td>
          </tr>
        </table>
        </body></html>
        """,
        encoding="utf-8",
    )
    polls = parse_national_wiki_html(
        nat_html, page_key="2026-11", target_election_id="2026-11"
    )
    assert len(polls) == 1
    assert polls[0].pollster == "Sigma Dos"
    assert polls[0].media == "El Mundo"
    assert polls[0].party_shares["PP"] == pytest.approx(0.345)

    soup = BeautifulSoup(nat_html.read_text(encoding="utf-8"), "lxml")
    headers, rows = _expand_wikitable_grid(soup.find("table"))  # type: ignore[arg-type]
    assert len(headers) == 1 and len(rows) == 3

    # Regional wikitable: skip seat-only rows (integers without decimals), keep decimal % row
    reg_html = tmp_path / "wiki_sub.html"
    reg_html.write_text(
        """
        <html><body>
        <h3>Catalonia</h3>
        <table class="wikitable">
          <tr>
            <th>Polling firm/Commissioner</th>
            <th>Fieldwork date</th>
            <th>Sample size</th>
            <th>Turnout</th>
            <th>PSC</th>
            <th>Junts</th>
            <th>ERC</th>
            <th>Lead</th>
          </tr>
          <tr>
            <td>CEO</td>
            <td>1–5 Oct 2026</td>
            <td>1,500</td>
            <td>60%</td>
            <td>28.4</td>
            <td>19.1</td>
            <td>13.5</td>
            <td>9.3</td>
          </tr>
          <tr>
            <td>Seat Projection Only</td>
            <td>2–6 Oct 2026</td>
            <td>1,000</td>
            <td>—</td>
            <td>42</td>
            <td>31</td>
            <td>20</td>
            <td>11</td>
          </tr>
        </table>
        </body></html>
        """,
        encoding="utf-8",
    )
    reg_polls = parse_regional_wiki_html(reg_html)
    assert len(reg_polls) == 1
    assert reg_polls[0].scope_code == "09"
    assert reg_polls[0].party_shares["PSOE"] == pytest.approx(0.284)

    # Wikitext regional overall & constituency parser
    rev = """
===Overall===
|-
| align="left" | [[Socialists' Party of Catalonia|PSC]]
| 872,959 || 27.96 || 42
===Distribution by constituency===
|-
| style="text-align:left;" | [[Barcelona (Parliament of Catalonia constituency)|Barcelona]]
| 28.5 || 18.0
"""
    ov = _parse_wikitext_regional_overall("Catalan 2024", rev, "2024-05-12", "09", "Cataluña")
    assert ov is not None
    assert ov["shares"]["PSOE"] == pytest.approx(27.96)
    with pytest.raises(SchemaValidationError, match="Missing Distribution"):
        _parse_wikitext_regional_constituencies("Empty", "no section", "2024-05-12", "09")


# ---------------------------------------------------------------------------
# CIS #3584 XLSX workbook parser + IPF debias + non-CIS consensus
# ---------------------------------------------------------------------------


def test_cis_3584_xlsx_parsing_consensus_and_ipf_debias(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws_pond = wb.active
    assert ws_pond is not None
    ws_pond.title = "Tabla ponderaciones"
    ws_pond.append(["Código", "Provincia", "Diseñada", "Realizada", "Ponderación", "Error %"])
    for cpro, name, *_rest in PROVINCE_SPECS:
        ws_pond.append([int(cpro), name, 200, 180, 1.0, 3.5])

    def _populate_question_sheet(
        title: str, header_hint: str, *, include_total: bool
    ) -> None:
        ws = wb.create_sheet(title)
        ws.append([header_hint])
        col_headers: list[str] = (
            ["TOTAL"] + [name for _cpro, name, *_ in PROVINCE_SPECS]
            if include_total
            else [name for _cpro, name, *_ in PROVINCE_SPECS]
        )
        ws.append(["", *col_headers])
        n_cols = len(col_headers)
        for label, val in (
            ("PP", 28.0),
            ("PSOE", 30.0),
            ("VOX", 14.0),
            ("Frente Amplio", 8.0),
            ("Podemos", 4.0),
            ("ERC", 2.0),
            ("PNV", 1.5),
            ("Otros", 3.0),
            ("En blanco", 2.0),
            ("Nulo", 1.0),
            ("No contesta", 6.5),
        ):
            ws.append([label, *([val] * n_cols)])
        ws.append(["(N)", *([200] * n_cols)])

    _populate_question_sheet(
        "Provincia", "Pregunta 5aR: Intención de voto directo + simpatía", include_total=False
    )
    _populate_question_sheet("RV EG23", "Pregunta 5aR: Recuerdo de voto 23J", include_total=True)
    xlsx_path = tmp_path / "cis_3584.xlsx"
    wb.save(xlsx_path)

    loaded_wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    weights = parse_cis_3584_weights(loaded_wb)
    assert len(weights) == 52
    assert _cis_float("12,5") == pytest.approx(12.5)
    assert _cis_float("—") == 0.0

    parties = load_parties_catalog()
    constituencies = load_constituencies_catalog()
    prov = parse_cis_3584_provincial(loaded_wb, parties)
    rv = parse_cis_3584_rv_eg23(loaded_wb)
    assert len(prov) == 52 and bool(rv)
    assert prov["28"]["raw_shares"]["PP"] > 0

    polls = [
        make_synthetic_poll(pollster="Sigma Dos", fieldwork_end=date(2026, 11, 20), is_cis=False),
        make_synthetic_poll(
            pollster="CIS", fieldwork_end=date(2026, 11, 21), is_cis=True, psoe=0.35
        ),
    ]
    cons = compute_non_cis_national_consensus(polls, parties, as_of=date(2026, 11, 23))
    assert cons["PP"] == pytest.approx(0.34)
    debias_map, achieved_map = debias_cis_provincial_ipf(prov, constituencies, parties, cons)
    assert len(debias_map) == 52 and "PP" in achieved_map


# ---------------------------------------------------------------------------
# Brújula reconciliation, manual overlays, party registry, config HTTP guard, CLI & P3 schemas
# ---------------------------------------------------------------------------


def test_brujula_reconciliation_manual_overlays_and_party_registry(tmp_path: Path) -> None:
    js_path = tmp_path / "datos.abc123.js"
    js_path.write_text(
        'window.__DATA__ = {"encuestas":{"encuestas":['
        '{"casa":"Sigma Dos","medio":"El Mundo","campo_fin":"2026-11-12",'
        '"campo_ini":"2026-11-10","n":1200,'
        '"pct":{"PP":34.2,"PSOE":28.5,"VOX":14.0,"Sumar":8.0}}'
        "]}};",
        encoding="utf-8",
    )
    bp = parse_brujula_polls(js_path)
    assert len(bp) == 1
    assert canon_brujula_party("Sumar") == "FA_FV"

    wiki_p = make_synthetic_poll(pollster="Sigma Dos", fieldwork_end=date(2026, 11, 13), pp=0.34)
    report = reconcile_with_brujula([wiki_p], bp)
    assert report["matched_polls"] == 1

    tpl = ensure_manual_polls_template(tmp_path / "manual.csv")
    assert tpl.is_file()
    assert load_manual_overlays(tpl) == []

    overlays = [
        ManualPollOverlay(action="override", poll=make_synthetic_poll(pp=0.36)),
        ManualPollOverlay(
            action="add",
            poll=make_synthetic_poll(pollster="NewFirm", fieldwork_end=date(2026, 11, 18)),
        ),
        ManualPollOverlay(
            action="exclude",
            poll=make_synthetic_poll(pollster="BadFirm", fieldwork_end=date(2026, 11, 9)),
        ),
    ]
    merged = apply_manual_poll_overlay(
        [
            make_synthetic_poll(pp=0.33),
            make_synthetic_poll(pollster="BadFirm", fieldwork_end=date(2026, 11, 9)),
        ],
        overlays,
    )
    assert len(merged) == 2
    assert any(
        p.pollster == "Sigma Dos" and p.party_shares["PP"] == pytest.approx(0.36) for p in merged
    )

    assert resolve_party("PP") == "PP"
    assert (
        map_dat_candidacy_to_canonical(
            "2016-06", "46", "PODEMOS-COMPROMIS", "A LA VALENCIANA", 9
        )
        == "UP"
    )
    assert map_regional_party_token("EH Bildu", "Basque 2024") == "EH_BILDU"


def test_p3_schemas_cli_and_ssrf_guardrails() -> None:
    with pytest.raises(SchemaValidationError, match="datetime"):
        parse_iso_date(datetime(2026, 11, 29, 12, 0))

    with pytest.raises(SchemaValidationError, match="sample_size"):
        PollRecord.from_csv_row(
            {
                "election_id": "2026-11",
                "pollster": "Sigma Dos",
                "fieldwork_start": "2026-11-10",
                "fieldwork_end": "2026-11-12",
                "sample_size": "not_an_int",
                "PP": "0.34",
            }
        )

    reg = RegionalPollRecord(
        scope_type="ccaa",
        scope_code="09",
        pollster="CEO",
        media="3Cat",
        fieldwork_start=date(2026, 10, 1),
        fieldwork_end=date(2026, 10, 5),
        pub_date=date(2026, 10, 6),
        sample_size=1200,
        is_cis=True,
        party_shares={"PSOE": 0.29, "ERC": 0.14},
    )
    csv_row = reg.to_csv_row(["PSOE", "ERC"])
    assert csv_row["media"] == "3Cat" and csv_row["is_cis"] == "true"

    ar = AllocationResult(
        valid_votes=1000,
        eligible_parties=("PP",),
        seats={"PP": 3},
        cutoff_quotient=333.33,
    )
    with pytest.raises(SchemaValidationError, match="national_seats"):
        BatchAllocationResult(
            constituencies=(ar,),
            total_seats=3,
            national_seats={"PP": 99},
            total_ties_broken=0,
        )

    with pytest.raises(SchemaValidationError, match="generated_at"):
        ForecastMetadata(
            generated_at="not-iso",
            as_of_date="2026-11-23",
            election_date="2026-11-29",
            n_sims=100,
            seed=42,
            engine="ensemble",
            exclude_cis_headline=False,
            blackout_active=False,
            simulation_runtime_ms=10.0,
        )

    with pytest.raises(SchemaValidationError, match="vote_share_p10"):
        PartyConstituencyProjection(
            vote_share_mean=0.35,
            vote_share_p10=0.40,
            vote_share_p90=0.30,
            seats_mean=1.0,
            seats_median=1,
            seats_p5=0,
            seats_p10=0,
            seats_p90=2,
            seats_p95=2,
            seguros=0,
            probables=1,
            en_juego=1,
            prob_at_least_one=0.9,
        )

    with pytest.raises(SchemaValidationError, match="grade"):
        PollsterRatingRecord(
            pollster="Test",
            n_elections=1,
            n_polls_2026=1,
            shrunk_mae=1.0,
            grade="Z",
            grade_weight=1.0,
            herding_ratio=1.0,
            herding_penalty=1.0,
            delta_PP=0.0,
            delta_PSOE=0.0,
            delta_VOX=0.0,
            delta_FA=0.0,
            delta_PODEMOS=0.0,
        )

    runner = CliRunner()
    res_post = runner.invoke(
        app, ["fetch", "--respect-blackout", "--now", "2026-12-01T10:00:00+01:00"]
    )
    assert res_post.exit_code == 0 and "Post-election archival" in res_post.output

    res_blk = runner.invoke(
        app, ["fetch", "--respect-blackout", "--now", "2026-11-26T12:00:00+01:00"]
    )
    assert res_blk.exit_code == 0 and BLACKOUT_BANNER in res_blk.output

    # SSRF non-HTTPS & host allowlist guards on make_http_client
    with (
        make_http_client() as client,
        pytest.raises(Exception, match="non-HTTPS"),
    ):
        client.get("http://169.254.169.254/latest/meta-data/")
    with (
        make_http_client() as client,
        pytest.raises(Exception, match="unapproved host"),
    ):
        client.get("https://169.254.169.254/latest/meta-data/")
