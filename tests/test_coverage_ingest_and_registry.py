"""Comprehensive unit tests for ingest builders, party registry, CIS, Wikipedia, and config."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import openpyxl
import pytest

from conftest import make_synthetic_poll
from elecciones.config import (
    atomic_write_text,
    evaluate_lifecycle,
    make_http_client,
    stream_download_bytes,
)
from elecciones.ingest.cis import (
    _find_cis_question_block,
    build_cis_3584_and_transfers,
    ensure_cis_3584_xlsx,
    load_cis_3584_provincial,
    load_coalition_transfers,
    parse_cis_3584_headline,
    parse_cis_3584_provincial,
    parse_cis_3584_rv_eg23,
    parse_cis_3584_weights,
)
from elecciones.ingest.elections import (
    PROVINCE_SPECS,
    _ensure_infoelectoral_dir,
    _parse_es_int,
    build_congress_2023_from_boe,
    build_constituencies_catalog,
    build_europarl_2024,
    build_parties_catalog,
    build_regional_2024_2026,
    ensure_cached_file,
)
from elecciones.ingest.party_registry import (
    build_catalog_alias_map,
    canon_cis_label,
    classify_boe_2026_candidacy,
    map_boe_2023_party,
    map_dat_candidacy_to_canonical,
    map_ep_2024_party,
    map_regional_party_token,
    resolve_party,
)
from elecciones.ingest.wikipedia import (
    _parse_fieldwork_dates,
    build_national_2015_2023_polls,
    build_national_2026_polls,
    build_national_tracker_polls,
    build_regional_2026_polls,
    build_regional_tracker_polls,
    ensure_wiki_html,
    load_national_polls,
    load_regional_polls,
)
from elecciones.schemas import SchemaValidationError, load_parties_catalog


def _build_52_cuadro_dict() -> dict[str, dict[str, int]]:
    return {
        cpro: {
            "censo": 100_000,
            "votantes": 70_000,
            "validos": 69_000,
            "candidaturas": 68_000,
            "blancos": 1_000,
            "nulos": 1_000,
        }
        for cpro, *_ in PROVINCE_SPECS
    }


def _build_full_cis_workbook(path: Path) -> Path:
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
    for lbl, v_dir, v_est in (
        ("PP", 22.0, 33.0),
        ("PSOE", 21.0, 29.5),
        ("VOX", 9.0, 13.5),
        ("Frente Amplio", 5.0, 8.0),
        ("Podemos", 2.5, 4.0),
        ("En blanco", 0.4, 0.6),
        ("Otros", 1.8, 3.0),
        ("No contesta", 15.0, None),
    ):
        ws_est.append([lbl, v_dir, "", v_est])

    def _populate(title: str, header_hint: str, *, include_total: bool) -> None:
        ws = wb.create_sheet(title)
        ws.append([header_hint])
        col_headers: list[str] = (
            ["TOTAL", "PP", "PSOE", "UPN", "Sumar", "VOX"]
            if include_total
            else [name for _cpro, name, *_ in PROVINCE_SPECS]
        )
        if include_total:
            col_headers.extend(["ERC", "Junts", "EH Bildu", "PNV", "NS/NC"])
        ws.append(["", *col_headers])
        n_cols = len(col_headers)
        for lbl, val in (
            ("PP", 28.0),
            ("PSOE", 30.0),
            ("VOX", 14.0),
            ("Frente Amplio", 8.0),
            ("Podemos", 4.0),
            ("SALF", 2.0),
            ("ERC", 2.0),
            ("Junts", 1.5),
            ("EH Bildu", 1.2),
            ("PNV", 1.0),
            ("BNG", 0.8),
            ("CCa", 0.5),
            ("UPN-PP", 0.3),
            ("En blanco", 1.0),
            ("Nulo", 0.5),
            ("No contesta", 5.2),
        ):
            ws.append([lbl, *([val] * n_cols)])
        ws.append(["(N)", *([200] * n_cols)])

    _populate(
        "Provincia",
        "Pregunta 5aR: Intención de voto directo + simpatía",
        include_total=False,
    )
    _populate("RV EG23", "Pregunta 5aR: Recuerdo de voto 23J", include_total=True)
    wb.save(path)
    return path


def test_party_registry_exhaustive_mappings() -> None:
    catalog = load_parties_catalog()
    alias_map = build_catalog_alias_map(catalog)
    assert alias_map["pp"] == "PP"
    assert canon_cis_label("Frente Amplio") == "FA"
    assert canon_cis_label("No sabe / No contesta") == "EXCLUDE"
    assert canon_cis_label("Unknown Micro List") == "OTROS"

    for raw, expected in (
        ("1. UPN-PP", "UPN_PP"),
        ("Compromís-Front Valencià", "COMPROMIS_FV"),
        ("UPC (NC-BC, Podemos)", "UPC"),
        ("ARA MÉS", "ARA_MES"),
        ("Adelante Andalucía", "ADELANTE"),
        ("ALHORA", "ALHORA"),
        ("Frente Amplio", "FA"),
        ("Podemos", "PODEMOS"),
        ("Partido Popular (PP)", "PP"),
        ("PSC (PSC)", "PSOE"),
        ("VOX", "VOX"),
        ("Se Acabó La Fiesta (SALF)", "SALF"),
        ("Esquerra Republicana de Catalunya (ERC)", "ERC"),
        ("Junts per Catalunya (JUNTS)", "JUNTS"),
        ("Euskal Herria Bildu (EH BILDU)", "EH_BILDU"),
        ("EAJ-PNV (EAJ-PNV)", "PNV"),
        ("Geroa Bai (GBAI)", "GEROA_BAI"),
        ("Bloque Nacionalista Galego (BNG)", "BNG"),
        ("Coalición Canaria (CCA)", "CCA"),
        ("Teruel Existe", "TERUEL_EXISTE"),
        ("Soria YA", "SORIA_YA"),
        ("Partido Animalista (PACMA)", "PACMA"),
        ("Frente Obrero (FO)", "FO"),
        ("Partido Inventado", "OTROS"),
    ):
        assert classify_boe_2026_candidacy(raw) == expected

    for eid, cpro, siglas, denom, seats, exp in (
        ("2015-12", "28", "PP", "Partido Popular", 13, "PP"),
        ("2016-06", "28", "PP-PAR", "PP", 1, "PP"),
        ("2015-12", "08", "EN COMU", "En Comú Podem", 12, "PODEMOS"),
        ("2019-04", "46", "COMPROMIS 2019", "Compromís", 1, "COMPROMIS"),
        ("2019-11", "28", "MAS PAIS", "Más País", 2, "MP"),
        ("2019-11", "08", "JXCAT", "Junts per Catalunya", 4, "JUNTS"),
        ("2015-12", "31", "UPN-PP", "UPN-PP", 2, "PP"),
        ("2023-07", "31", "UPN", "Unión del Pueblo Navarro", 1, "UPN"),
        ("2019-11", "33", "PP-FORO", "PP-Foro", 2, "PP"),
        ("2019-04", "15", "EN MAREA", "En Marea", 0, "EN_MAREA"),
    ):
        assert map_dat_candidacy_to_canonical(eid, cpro, siglas, denom, seats) == exp

    for raw, exp in (
        ("PARTIDO POPULAR (PP)", "PP"),
        ("SUMAR", "SUMAR"),
        ("SORIA YA", "SORIA_YA"),
        ("POR AVILA (XAV)", "XAV"),
        ("OTHER LIST", "OTROS"),
    ):
        assert map_boe_2023_party(raw) == exp

    for raw, exp in (
        ("PP", "PP"),
        ("AHORA REPUBLICAS", "AHORA_REPUBLICAS"),
        ("SE ACABO LA FIESTA", "SALF"),
        ("CEUS", "CEUS"),
        ("CIUDADANOS", "CS"),
        ("EXISTE", "EXISTE"),
        ("LISTA LOCAL", "OTROS"),
    ):
        assert map_ep_2024_party(raw) == exp

    assert map_regional_party_token("BNG", "2024 Galician") == "BNG"
    assert map_regional_party_token("Por Andalucía", "2026 Andalusian") == "FA"
    assert map_regional_party_token("Total", "2024 Basque") is None
    assert resolve_party("Partido Popular (PP)", source="boe_2026") == "PP"
    assert resolve_party("PSOE", source="dat", election_id="2023-07", scope_code="28") == "PSOE"
    assert resolve_party("VOX", source="boe_2023") == "VOX"
    assert resolve_party("SALF", source="ep_2024") == "SALF"
    assert resolve_party("ERC", source="wiki_regional_election", denom="2024 Catalan") == "ERC"
    assert resolve_party("PP", source="wiki_national", catalog=catalog) == "PP"
    assert resolve_party("Frente Amplio", source="cis") == "FA"
    assert resolve_party("PP", source="brujula") == "PP"
    assert resolve_party("Partit Popular", catalog=catalog) == "PP"

    # Cover every regional DAT coalition mapping branch (lines 416-476)
    for siglas, denom, exp in (
        ("ERC", "Esquerra Republicana", "ERC"),
        ("CDC", "Convergencia Democratica de Catalunya", "JUNTS"),
        ("EH BILDU", "Euskal Herria Bildu", "EH_BILDU"),
        ("EAJ-PNV", "Partido Nacionalista Vasco", "PNV"),
        ("BNG", "Bloque Nacionalista Galego", "BNG"),
        ("NC", "Nueva Canarias", "NC"),
        ("CCA-PNC", "Coalicion Canaria", "CCA"),
        ("PRC", "Partido Regionalista de Cantabria", "PRC"),
        ("CUP-PR", "Candidatura d'Unitat Popular", "CUP"),
        ("TE", "Teruel Existe", "TERUEL_EXISTE"),
        ("PPSO", "Plataforma del Pueblo Soriano", "SORIA_YA"),
        ("CHA", "Chunta Aragonesista", "CHA"),
        ("UPL", "Union del Pueblo Leones", "UPL"),
        ("XAV", "Por Avila", "XAV"),
        ("MES", "Mes Esquerra", "MES"),
        ("EL PI", "Proposta per les Illes", "EL_PI"),
        ("UNIO.CAT", "Unio Democratica de Catalunya", "UNIO"),
        ("FRONT REPUB", "Poble Lliure", "FRONT_REPUB"),
        ("CPM", "Coalicion por Melilla", "CPM"),
        ("MDYC", "Movimiento por la Dignidad y la Ciudadania", "MDYC"),
        ("PACMA", "Partido Animalista", "PACMA"),
        ("GBAI", "Geroa Bai", "GEROA_BAI"),
        ("FO", "Frente Obrero", "FO"),
    ):
        assert map_dat_candidacy_to_canonical("2019-11", "08", siglas, denom, 0) == exp
    with pytest.raises(SchemaValidationError, match="Unmapped seat-winning"):
        map_dat_candidacy_to_canonical("2019-11", "08", "FANTASMA", "Fantasma", 1)

    for raw, exp in (
        ("SUMAR", "SUMAR"),
        ("PODEMOS", "PODEMOS"),
        ("PACMA", "PACMA"),
        ("FO", "FO"),
    ):
        assert map_ep_2024_party(raw) == exp

    for raw, title, exp in (
        ("PP", "2024", "PP"),
        ("PSOE", "2024", "PSOE"),
        ("VOX", "2024", "VOX"),
        ("SALF", "2024", "SALF"),
        ("Aliança Catalana", "2024", "AC"),
        ("CHA", "2026", "FA"),
        ("United Left", "2024", "FA"),
        ("Sumar", "2026 Aragonese", "FA"),
        ("Sumar", "2024 Basque", "SUMAR"),
        ("Podemos", "2024", "PODEMOS"),
        ("Adelante", "2026", "ADELANTE"),
        ("Junts", "2024", "JUNTS"),
        ("CUP", "2024", "CUP"),
        ("EH Bildu", "2024", "EH_BILDU"),
        ("EAJ-PNV", "2024", "PNV"),
        ("Teruel Existe", "2026", "TERUEL_EXISTE"),
        ("Soria YA", "2026", "SORIA_YA"),
        ("UPL", "2026", "UPL"),
        ("DO", "2024 Galician", "DO"),
        ("XAV", "2026", "XAV"),
        ("PAR", "2026", "PAR"),
        ("PACMA", "2024", "PACMA"),
        ("Unknown Minor", "2024", "OTROS"),
    ):
        assert map_regional_party_token(raw, title) == exp


def test_elections_builders_with_hermetic_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "raw_cache"
    cache_dir.mkdir(parents=True)
    meta_dir = tmp_path / "metadata"
    elec_dir = tmp_path / "elections"

    assert _parse_es_int("—") == 0
    assert _parse_es_int("1.234") == 1234
    with pytest.raises(ValueError, match="decimal comma"):
        _parse_es_int("12,5")

    # Seed XMLs for build_constituencies_catalog + build_parties_catalog
    num_words = {
        1: "uno", 2: "dos", 3: "tres", 4: "cuatro", 5: "cinco", 6: "seis",
        7: "siete", 8: "ocho", 9: "nueve", 10: "diez", 11: "once", 12: "doce",
        13: "trece", 14: "catorce", 15: "quince", 16: "dieciséis",
        32: "treinta y dos", 37: "treinta y siete", 38: "treinta y ocho",
    }
    all_rows_map = {
        cpro: (38 if cpro == "28" else (8 if cpro == "11" else s23))
        for cpro, _n, _sh, _ca, _s15, _s16, _s19, s23, _r, _c in PROVINCE_SPECS
    }
    rows_conv = "\n".join(
        f"<tr><td>{name}.</td>"
        f"<td>{num_words.get(all_rows_map[cpro], str(all_rows_map[cpro]))}</td></tr>"
        for cpro, name, *_rest in PROVINCE_SPECS
    )
    (cache_dir / "boe_2026_convocatoria.xml").write_text(
        f"<doc><texto><table>{rows_conv}</table></texto></doc>", encoding="utf-8"
    )
    (cache_dir / "boe_2023_07.pdf").write_bytes(b"%PDF-1.4\n")
    monkeypatch.setattr(
        "elecciones.ingest.elections.parse_boe_2023_cuadro_uno",
        lambda _pdf: _build_52_cuadro_dict(),
    )

    consts = build_constituencies_catalog(
        offline=True, metadata_dir=meta_dir, raw_cache_dir=cache_dir, write_file=True
    )
    assert len(consts.constituencies) == 52
    # Verify offline fallback when cache missing but saved JSON present
    consts_fb = build_constituencies_catalog(
        offline=True, metadata_dir=meta_dir, raw_cache_dir=tmp_path / "empty_cache"
    )
    assert len(consts_fb.constituencies) == 52

    cand_blocks = "\n".join(
        f"""
        <p class="centro_negrita">JUNTA ELECTORAL PROVINCIAL DE {name.upper()}</p>
        <p class="centro_cursiva">CONGRESO DE LOS DIPUTADOS</p>
        <p class="centro_redonda">1. Partido Popular (PP)</p>
        <p class="centro_redonda">2. Partido Socialista Obrero Español (PSOE)</p>
        """
        for _cpro, name, *_ in PROVINCE_SPECS
    )
    (cache_dir / "boe_2026_candidaturas.xml").write_text(
        f"<doc><texto>{cand_blocks}</texto></doc>", encoding="utf-8"
    )
    (cache_dir / "boe_2026_cand_corr.xml").write_text("<doc><texto /></doc>", encoding="utf-8")
    pcats = build_parties_catalog(
        offline=True, metadata_dir=meta_dir, raw_cache_dir=cache_dir, write_file=True
    )
    assert pcats.get("PP").boe_mask_2026["28"] == 1

    # Seed boe_2023_07.xml with all 52 rows summing candidaturas=68000 (PP=46000->2, PSOE=22000->1;
    # Ceuta/Melilla PP=68000->1)
    trs_23: list[str] = []
    for cpro, name, *_ in PROVINCE_SPECS:
        is_cm = cpro in ("51", "52")
        s_tot = 1 if is_cm else 3
        v_pp, s_pp = (68000, 1) if is_cm else (46000, 2)
        v_psoe, s_psoe = (0, 0) if is_cm else (22000, 1)
        trs_23.append(
            f"<tr><td>{name}</td><td>{s_tot}</td>"
            f"<td>{v_pp}</td><td>{s_pp}</td>"
            f"<td>{v_psoe}</td><td>{s_psoe}</td></tr>"
        )
    xml_23 = (
        "<doc><table>"
        "<thead><tr><th>Provincia</th><th>Total escaños</th>"
        '<th colspan="2">PARTIDO POPULAR (PP)</th>'
        '<th colspan="2">PARTIDO SOCIALISTA OBRERO ESPAÑOL (PSOE)</th></tr>'
        "<tr><th>x</th></tr></thead>"
        f"<tbody>{''.join(trs_23)}</tbody>"
        "</table></doc>"
    )
    (cache_dir / "boe_2023_07.xml").write_text(xml_23, encoding="utf-8")
    res_23 = build_congress_2023_from_boe(
        offline=True, raw_cache_dir=cache_dir, elections_dir=elec_dir, write_file=True
    )
    assert len(res_23) == 52

    # Seed boe_2024_ep.xml + errata matching exact PSNR=5,291,102 and JUNTS=442,140
    ep_cuadro_rows = "\n".join(
        f"<tr><td>{name}</td><td>200000</td><td>140000</td>"
        f"<td>138000</td><td>136000</td><td>2000</td><td>2000</td></tr>"
        for _cpro, name, *_ in PROVINCE_SPECS
    )
    ep_party_rows: list[str] = []
    for idx, (_cpro, name, *_) in enumerate(PROVINCE_SPECS):
        # Distribute exact PSOE=5,291,102 and JUNTS=442,140 on idx==0 vs rest
        psoe_v = 5_291_102 if idx == 0 else 0
        junts_v = 442_140 if idx == 0 else 0
        pp_v = 136_000 * 52 - (psoe_v + junts_v) if idx == 0 else 0
        # Actually ensure every cpro sums to 136_000 for cand_sum == cu["candidaturas"]!
        ep_party_rows.append(
            f"<tr><td>{name}</td><td>{psoe_v}</td><td>{junts_v}</td><td>{pp_v}</td></tr>"
        )
    # Wait: use exact per-cpro split summing to 136,000 per district cleanly!
    rem_psoe = 5_291_102
    rem_junts = 442_140
    ep_party_rows = []
    for _cpro, name, *_ in PROVINCE_SPECS:
        p_v = min(136_000, rem_psoe)
        rem_psoe -= p_v
        j_v = min(136_000 - p_v, rem_junts)
        rem_junts -= j_v
        rest_v = 136_000 - p_v - j_v
        ep_party_rows.append(
            f"<tr><td>{name}</td><td>{p_v}</td><td>{j_v}</td><td>{rest_v}</td></tr>"
        )
    ep_xml = (
        "<doc>"
        f"<table><tr><th>Prov</th></tr>{ep_cuadro_rows}</table>"
        "<table><thead><tr><th>Prov</th><th>PSOE</th><th>JUNTS</th><th>PP</th></tr></thead>"
        f"<tbody>{''.join(ep_party_rows)}</tbody></table>"
        "<table><thead><tr><th>Prov</th><th>VOX</th></tr></thead>"
        "<tbody><tr><td>Total</td><td>0</td></tr></tbody></table>"
        "</doc>"
    )
    (cache_dir / "boe_2024_ep.xml").write_text(ep_xml, encoding="utf-8")
    (cache_dir / "boe_2024_ep_errata.xml").write_text("<doc />", encoding="utf-8")
    ep_rows = build_europarl_2024(
        offline=True, raw_cache_dir=cache_dir, elections_dir=elec_dir, write_file=True
    )
    assert len(ep_rows) == 52

    # Regional 2024-2026 JSON cache
    wiki_reg_json = {
        "query": {
            "pages": [
                {
                    "title": "2024 Catalan regional election",
                    "revisions": [
                        {
                            "slots": {
                                "main": {
                                    "content": (
                                        "===Overall===\n|-\n"
                                        '| align="left" | [[PSC]]\n| 872,959 || 27.96 || 42\n'
                                        "===Distribution by constituency===\n"
                                        '{| class="wikitable"\n'
                                        '! style="rowspan:2;" | Constituency '
                                        '! colspan="2" | [[PSC]]\n|-\n'
                                        "| [[Barcelona]] || 28.5 || 20\n|}\n"
                                    )
                                }
                            }
                        }
                    ],
                }
            ]
        }
    }
    (cache_dir / "wikipedia_regional_elections.json").write_text(
        json.dumps(wiki_reg_json), encoding="utf-8"
    )
    reg_rows = build_regional_2024_2026(
        offline=True, raw_cache_dir=cache_dir, elections_dir=elec_dir, write_file=True
    )
    assert len(reg_rows) >= 2

    # Zip safety rejection in _ensure_infoelectoral_dir via MockTransport
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../evil.DAT", b"bad")
    bad_zip_bytes = bad_buf.getvalue()
    monkeypatch.setattr(
        "elecciones.ingest.elections.make_http_client",
        lambda **_kw: httpx.Client(
            transport=httpx.MockTransport(lambda _req: httpx.Response(200, content=bad_zip_bytes))
        ),
    )
    with pytest.raises(SchemaValidationError, match="Unsafe zip member path"):
        _ensure_infoelectoral_dir("02201911", offline=False, raw_cache_dir=tmp_path / "zip_bad")

    # Good zip extraction
    good_buf = io.BytesIO()
    with zipfile.ZipFile(good_buf, "w") as zf:
        zf.writestr("03021911.DAT", b"ok")
        zf.writestr("07021911.DAT", b"ok")
        zf.writestr("08021911.DAT", b"ok")
    good_zip_bytes = good_buf.getvalue()
    monkeypatch.setattr(
        "elecciones.ingest.elections.make_http_client",
        lambda **_kw: httpx.Client(
            transport=httpx.MockTransport(lambda _req: httpx.Response(200, content=good_zip_bytes))
        ),
    )
    out_dat = _ensure_infoelectoral_dir("02201911", offline=False, raw_cache_dir=tmp_path / "z_ok")
    assert (out_dat / "08021911.DAT").is_file()

    monkeypatch.setattr(
        "elecciones.ingest.elections.make_http_client",
        lambda **_kw: httpx.Client(
            transport=httpx.MockTransport(lambda _req: httpx.Response(200, content=b"<xml/>"))
        ),
    )
    dl_file = ensure_cached_file("sample.xml", "https://www.boe.es/x", raw_cache_dir=cache_dir)
    assert dl_file.read_bytes() == b"<xml/>"


def test_wikipedia_builders_and_cis_builders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Extended date parser cases
    assert _parse_fieldwork_dates("2026-11-10", 2026, None)[1] == date(2026, 11, 10)  # type: ignore[index]
    assert _parse_fieldwork_dates("10–12 November 2026", 2026, None)[1] == date(2026, 11, 12)  # type: ignore[index]
    assert _parse_fieldwork_dates("30 Oct–2 Nov 2026", 2026, None)[0] == date(2026, 10, 30)  # type: ignore[index]
    assert _parse_fieldwork_dates("bad date string", 2026, None) is None

    cache_dir = tmp_path / "raw_cache"
    wiki_dir = cache_dir / "wiki_html"
    wiki_dir.mkdir(parents=True)
    polls_dir = tmp_path / "polls"

    nat_html_26 = """
    <html><body>
    <h2>Voting intention estimates</h2>
    <table class="wikitable">
      <tr><th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th><th>Turnout</th>
          <th>PP</th><th>PSOE</th><th>Vox</th><th>Lead</th></tr>
      <tr><td>Sigma Dos</td><td>10–12 Nov 2026</td><td>1,200</td><td>70%</td>
          <td>34.5</td><td>28.0</td><td>13.5</td><td>6.5</td></tr>
    </table></body></html>
    """
    (wiki_dir / "2026-11-early.html").write_text(nat_html_26, encoding="utf-8")
    (wiki_dir / "2026-11.html").write_text(nat_html_26, encoding="utf-8")
    p26 = build_national_2026_polls(
        offline=True, raw_cache_dir=cache_dir, polls_dir=polls_dir, write_file=True
    )
    assert len(p26) == 1

    reg_html_26 = """
    <html><body><h3>Catalonia</h3><table class="wikitable">
      <tr><th>Firm</th><th>Fieldwork</th><th>N</th><th>T</th><th>PSC</th><th>Junts</th></tr>
      <tr><td>CEO</td><td>1–5 Oct 2026</td><td>1,500</td><td>—</td><td>28.4</td><td>19.1</td></tr>
    </table></body></html>
    """
    (wiki_dir / "2026-11-sub.html").write_text(reg_html_26, encoding="utf-8")
    reg26 = build_regional_2026_polls(
        offline=True, raw_cache_dir=cache_dir, polls_dir=polls_dir, write_file=True
    )
    assert len(reg26) == 1

    # Seed historical 2023 wiki HTML and run build_national_2015_2023_polls(since=2023)
    hist_html_23 = """
    <html><body><h2>Voting intention estimates</h2><table class="wikitable">
      <tr><th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th><th>Turnout</th>
          <th>PSOE</th><th>PP</th><th>Vox</th><th>Sumar</th></tr>
      <tr><td>GAD3</td><td>10–12 Jul 2023</td><td>1,000</td><td>70%</td>
          <td>28.0</td><td>34.0</td><td>13.0</td><td>12.0</td></tr>
    </table></body></html>
    """
    (wiki_dir / "2023-07-early.html").write_text(hist_html_23, encoding="utf-8")
    (wiki_dir / "2023-07.html").write_text(hist_html_23, encoding="utf-8")
    p_hist = build_national_2015_2023_polls(
        since=2023, offline=True, raw_cache_dir=cache_dir, polls_dir=polls_dir, write_file=True
    )
    assert len(p_hist) == 1
    assert ensure_wiki_html("2023-07", offline=True, raw_cache_dir=cache_dir).is_file()

    # Full CIS #3584 workbook & end-to-end build_cis_3584_and_transfers
    meta_dir = tmp_path / "metadata"
    meta_dir.mkdir(parents=True)
    Path("data/metadata/constituencies_2026.json").read_text(encoding="utf-8")
    (meta_dir / "constituencies_2026.json").write_text(
        Path("data/metadata/constituencies_2026.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (meta_dir / "parties_2026.json").write_text(
        Path("data/metadata/parties_2026.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    elec_dir = tmp_path / "elections"
    elec_dir.mkdir(parents=True)
    (elec_dir / "europarl_2024_06.csv").write_text(
        Path("data/elections/europarl_2024_06.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    xlsx_path = _build_full_cis_workbook(cache_dir / "cis_3584_multi_A.xlsx")
    assert ensure_cis_3584_xlsx(offline=True, raw_cache_dir=cache_dir) == xlsx_path
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    assert len(parse_cis_3584_weights(wb)) == 52
    hl = parse_cis_3584_headline(wb)
    assert hl["estimacion_valid_pct"]["PP"] == pytest.approx(33.0)
    parties = load_parties_catalog()
    assert len(parse_cis_3584_provincial(wb, parties)) == 52
    assert "PP" in parse_cis_3584_rv_eg23(wb)["normalized_transitions"]

    empty_wb = openpyxl.Workbook()
    assert empty_wb.active is not None
    with pytest.raises(SchemaValidationError, match="Pregunta 5aR"):
        _find_cis_question_block(empty_wb.active, "Provincia")

    cis_rows, tr = build_cis_3584_and_transfers(
        offline=True,
        raw_cache_dir=cache_dir,
        polls_dir=polls_dir,
        metadata_dir=meta_dir,
        elections_dir=elec_dir,
        national_2026_polls=[make_synthetic_poll()],
        write_files=True,
    )
    assert len(cis_rows) == 52 and "sumar_2023_split" in tr
    assert len(load_cis_3584_provincial(polls_dir / "cis_3584_provincial.csv")) == 52
    assert "cis_study" in load_coalition_transfers(meta_dir / "coalition_transfers.json")

    # Also exercise stream_download_bytes + atomic_write_text + lifecycle validation
    payload = b"hello-elecciones"
    digest = hashlib.sha256(payload).hexdigest()
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200, content=payload, headers={"Content-Length": str(len(payload))}
        )
    )
    with httpx.Client(transport=transport) as cl:
        assert stream_download_bytes(cl, "https://www.boe.es/x", expected_sha256=digest) == payload
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            stream_download_bytes(cl, "https://www.boe.es/x", expected_sha256="0" * 64)
        with pytest.raises(ValueError, match="exceeds max_bytes"):
            stream_download_bytes(cl, "https://www.boe.es/x", max_bytes=4)
        with pytest.raises(ValueError, match="must be positive"):
            stream_download_bytes(cl, "https://www.boe.es/x", max_bytes=0)

    out_txt = tmp_path / "atomic.txt"
    atomic_write_text(out_txt, "ok")
    assert out_txt.read_text(encoding="utf-8") == "ok"
    with pytest.raises(ValueError, match="Empty timestamp"):
        evaluate_lifecycle("")
    with make_http_client() as hc:
        assert hc is not None
    monkeypatch.undo()


def test_wikipedia_parsers_and_cross_check_overlays_coverage(tmp_path: Path) -> None:
    """Exercise Wikipedia cell/date helpers, cycle filtering, and manual poll overlays."""
    from elecciones.ingest.cross_check import apply_manual_poll_overlay
    from elecciones.ingest.wikipedia import (
        _parse_fieldwork_dates,
        _parse_party_pct,
        _parse_sample_size,
        _parse_turnout,
        _select_scenario_rows,
        parse_national_wiki_html,
        parse_regional_wiki_html,
    )
    from elecciones.schemas import ManualPollOverlay, PollRecord, SchemaValidationError

    # Subnational Wikipedia parser coverage (wikipedia.py 899-989)
    reg_html = tmp_path / "reg_wiki.html"
    reg_html.write_text(
        """
        <html><body>
        <h3>Unknown scope heading</h3>
        <table class="wikitable"><tr><th>A</th></tr><tr><td>1</td></tr></table>
        <h3>Madrid</h3>
        <table class="wikitable">
          <tr><th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th><th>Turnout</th>
              <th>PP</th><th>PSOE</th><th>Sumar</th><th>Más Madrid</th></tr>
          <tr><td>2025</td><td>2025</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
          <tr><td>2023 election</td><td>23 Jul 2023</td><td>–</td><td>70</td>
              <td>40.5</td><td>27.8</td><td>15.2</td><td></td></tr>
          <tr><td>SeatOnlyFirm</td><td>1–3 Oct 2025</td><td>1,000</td><td>70</td>
              <td>16</td><td>10</td><td>5</td><td></td></tr>
          <tr><td>MadridFirm</td><td>10–14 Oct 2025</td><td>1,500</td><td>71.5</td>
              <td>42.5</td><td>26.0</td><td colspan="2">14.2</td></tr>
          <tr><td>OutWindow</td><td>1–3 Jan 2020</td><td>1,000</td><td>65</td>
              <td>30.5</td><td>30.0</td><td>10.0</td><td></td></tr>
        </table>
        </body></html>
        """,
        encoding="utf-8",
    )
    reg_polls = parse_regional_wiki_html(reg_html)
    assert len(reg_polls) == 1 and reg_polls[0].scope_code == "13"

    # _select_scenario_rows singleton + 2023-07 unified SUMAR branches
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

    # _parse_sample_size & _parse_turnout edge cases
    assert _parse_sample_size("?") is None
    assert _parse_sample_size("abc") is None
    assert _parse_sample_size("1,500.0") == 1500
    assert _parse_turnout("?") is None
    assert _parse_turnout("68–70%") == pytest.approx(0.69)
    assert _parse_turnout("72.5%") == pytest.approx(0.725)
    assert _parse_turnout("105%") is None

    # _parse_party_pct edge cases
    assert _parse_party_pct("?") == (None, False)
    assert _parse_party_pct("11/12") == (None, False)
    assert _parse_party_pct("32.5 140") == (32.5, True)
    assert _parse_party_pct("32", require_decimal=True) == (None, False)
    assert _parse_party_pct("32 135", require_decimal=False) == (32.0, False)

    # _parse_fieldwork_dates edge cases (year rollover, month-only, bad dates)
    assert _parse_fieldwork_dates("28 Dec 2025 – 3 Jan 2026", 2026, None) == (
        date(2025, 12, 28),
        date(2026, 1, 3),
        2026,
    )
    assert _parse_fieldwork_dates("Mar – Apr 2025", 2025, None) == (
        date(2025, 3, 15),
        date(2025, 4, 15),
        2025,
    )
    assert _parse_fieldwork_dates("30–31 Feb 2026", 2026, None) is None
    assert _parse_fieldwork_dates("29–20 Jan 2026", 2026, None) is None

    # Synthetic Wikipedia HTML covering year banner, CIS skip, rowspan, out-of-window
    html_bad = tmp_path / "bad_wiki.html"
    html_bad.write_text("<html><body><p>no tables</p></body></html>", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Found 0"):
        parse_national_wiki_html(html_bad, page_key="2026-11", target_election_id="2026-11")

    wiki_html = tmp_path / "wiki_2026.html"
    wiki_html.write_text(
        """
        <html><body>
        <h3>Voting intention estimates</h3>
        <table class="wikitable">
          <tr><th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th><th>Turnout</th>
              <th>PP</th><th>PSOE</th><th>VOX</th></tr>
          <tr><td>2026</td><td>2026</td><td></td><td></td><td></td><td></td><td></td></tr>
          <tr><td>2023 General election</td><td>23 Jul 2023</td><td>–</td><td>66.6</td>
              <td>33.1</td><td>31.7</td><td>12.4</td></tr>
          <tr><td>CIS (Opina 360)</td><td>1–5 Oct 2026</td><td>1,000</td><td>70</td>
              <td>29.0</td><td>31.0</td><td>14.0</td></tr>
          <tr><td rowspan="2">RowspanFirm</td><td>1–4 Nov 2026</td><td>1,200</td><td>68</td>
              <td>34.5</td><td>28.0</td><td>13.0</td></tr>
          <tr><td>1–4 Nov 2026</td><td>1,200</td><td>68</td>
              <td>34.0</td><td>28.5</td><td>13.0</td></tr>
          <tr><td>OutOfWindow</td><td>1–5 Jan 2022</td><td>1,000</td><td>70</td>
              <td>25.0</td><td>25.0</td><td>15.0</td></tr>
        </table>
        </body></html>
        """,
        encoding="utf-8",
    )
    parsed_polls = parse_national_wiki_html(
        wiki_html, page_key="2026-11", target_election_id="2026-11"
    )
    assert len(parsed_polls) >= 1

    # cross_check apply_manual_poll_overlay branches (override with media, add replace, exclude)
    def _mk(pollster: str, media: str, pp: float) -> PollRecord:
        return PollRecord(
            election_id="2026-11",
            pollster=pollster,
            media=media,
            fieldwork_start=date(2026, 11, 10),
            fieldwork_end=date(2026, 11, 10),
            pub_date=date(2026, 11, 10),
            sample_size=1200,
            turnout=None,
            is_cis=False,
            party_shares={"PP": pp, "PSOE": 0.28, "VOX": 0.14},
        )

    p1 = _mk("FirmA", "ElPais", 0.34)
    p2 = _mk("FirmB", "ABC", 0.34)
    ovs = [
        ManualPollOverlay(action="override", poll=_mk("FirmA", "ElPais", 0.39)),
        ManualPollOverlay(action="override", poll=_mk("FirmC", "LaRazon", 0.38)),
        ManualPollOverlay(action="add", poll=_mk("FirmB", "ABC", 0.37)),
        ManualPollOverlay(action="exclude", poll=_mk("FirmC", "", 0.38)),
    ]
    merged = apply_manual_poll_overlay([p1, p2], ovs)
    by_p = {p.pollster: p for p in merged}
    assert "FirmC" not in by_p
    assert by_p["FirmA"].party_shares["PP"] == pytest.approx(0.39)
    assert by_p["FirmB"].party_shares["PP"] == pytest.approx(0.37)
    d_unused: dict[str, Any] = {"ok": True}
    assert d_unused["ok"]

    # cross_check brujula parser errors, discrepancy reporting & missing manual overlay file
    from elecciones.ingest.cross_check import (
        ensure_brujula_js,
        load_manual_overlays,
        parse_brujula_polls,
        reconcile_with_brujula,
    )

    with pytest.raises(FileNotFoundError):
        ensure_brujula_js(offline=True, raw_cache_dir=tmp_path / "missing_cache")
    bad_js1 = tmp_path / "bad1.js"
    bad_js1.write_text("var x = 1;", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Invalid JS"):
        parse_brujula_polls(bad_js1)
    bad_js2 = tmp_path / "bad2.js"
    bad_js2.write_text('window.__DATA__ = {"polls": {}};', encoding="utf-8")
    assert parse_brujula_polls(bad_js2) == []
    assert load_manual_overlays(tmp_path / "no_manual.csv") == []
    rep = reconcile_with_brujula(
        [_mk("Sigma Dos", "El Mundo", 0.36)],
        [_mk("Sigma Dos", "El Mundo", 0.30)],
    )
    assert len(rep["flagged_discrepancies"]) >= 1


def test_build_congress_2026_from_rtve_and_tracker_config_coverage(tmp_path: Path) -> None:
    """Exercise RTVE 2026-11 Congress builder, party mapping, and tracker cycle helpers."""
    from elecciones.config import (
        get_forecast_output_path,
        is_in_blackout_window,
        resolve_cycle_id,
    )
    from elecciones.ingest.elections import (
        _map_rtve_2026_party,
        build_congress_2026_from_rtve,
    )
    from elecciones.schemas import SchemaValidationError

    assert _map_rtve_2026_party("F. AMPLIO", "07") == "ARA_MES"
    assert _map_rtve_2026_party("NONEXISTENT", "28") == "OTROS"

    assert resolve_cycle_id("tracker") == "next"
    assert resolve_cycle_id("29n") == "2026-11"
    with pytest.raises(ValueError, match="Unsupported cycle"):
        resolve_cycle_id("invalid-cycle")
    assert get_forecast_output_path("29n", outputs_dir=tmp_path).name == "forecast_29n.json"
    assert get_forecast_output_path("next", outputs_dir=tmp_path).name == "forecast_tracker.json"
    assert is_in_blackout_window("2026-11-26T12:00:00+01:00", cycle="next") is False
    assert is_in_blackout_window("2026-11-26T12:00:00+01:00", cycle="2026-11") is True

    empty_raw = tmp_path / "empty_raw"
    empty_elec = tmp_path / "empty_elec"
    with pytest.raises(FileNotFoundError, match="Missing RTVE"):
        build_congress_2026_from_rtve(
            offline=True,
            refresh=True,
            raw_cache_dir=empty_raw,
            elections_dir=empty_elec,
            write_file=False,
        )

    raw_cache = tmp_path / "raw"
    rtve_dir = raw_cache / "rtve_2026"
    rtve_dir.mkdir(parents=True)
    elec_dir = tmp_path / "elec"
    elec_dir.mkdir()

    zonas: list[dict[str, Any]] = []
    part_by_cpro: dict[str, dict[str, int]] = {}
    for cpro, _name, *_rest in PROVINCE_SPECS:
        is_cm = cpro in ("51", "52")
        if is_cm:
            zonas.append(
                {
                    "id_provincia": int(cpro),
                    "escanos_total": 1,
                    "partidos": [
                        {"siglas_n": "PP", "votos": 12_000, "escanos": 1},
                        {"siglas_n": "PSOE", "votos": 8_000, "escanos": 0},
                    ],
                }
            )
            part_by_cpro[cpro] = {
                "escrutado_absoluto": 50_000,
                "participacion_absoluto": 21_000,
                "nulos_absoluto": 500,
                "en_blanco_absoluto": 500,
            }
        else:
            zonas.append(
                {
                    "id_provincia": int(cpro),
                    "escanos_total": 3,
                    "partidos": [
                        {"siglas_n": "PP", "votos": 50_000, "escanos": 2},
                        {"siglas_n": "PSOE", "votos": 30_000, "escanos": 1},
                    ],
                }
            )
            part_by_cpro[cpro] = {
                "escrutado_absoluto": 120_000,
                "participacion_absoluto": 82_000,
                "nulos_absoluto": 1_000,
                "en_blanco_absoluto": 1_000,
            }

    (rtve_dir / "2026-mapa.json").write_text(
        json.dumps({"mapa": {"zonas": zonas}}), encoding="utf-8"
    )
    (rtve_dir / "2026-participacion-all.json").write_text(
        json.dumps(part_by_cpro), encoding="utf-8"
    )

    out_26 = build_congress_2026_from_rtve(
        offline=True,
        raw_cache_dir=raw_cache,
        elections_dir=elec_dir,
        write_file=True,
    )
    assert len(out_26) == 52 and (elec_dir / "congress_2026_11.csv").is_file()
    # Unchanged rewrite preserves existing CSV snapshot cleanly
    snap_csv = elec_dir / "congress_2026_11.csv"
    mtime_before = snap_csv.stat().st_mtime_ns
    build_congress_2026_from_rtve(
        offline=True,
        raw_cache_dir=raw_cache,
        elections_dir=elec_dir,
        write_file=True,
    )
    assert snap_csv.stat().st_mtime_ns == mtime_before

    # Online refresh path routed through real make_http_client (verifies RTVE host allowlist)
    slug_links = [
        f'<a href="/generales/2026/congreso/ccaa/prov-{cpro}/">p</a>'
        for cpro, *_ in PROVINCE_SPECS
    ]
    slug_links.append('<a href="/generales/2026/congreso/ccaa/missing-404/">404</a>')
    online_zonas = []
    part_payloads: dict[str, dict[str, Any]] = {}
    for idx, (cpro, name, *_rest) in enumerate(PROVINCE_SPECS):
        norm_key = f"other-{cpro}" if idx == 0 else f"prov-{cpro}"
        online_zonas.append(
            {
                **zonas[idx],
                "nombre": name,
                "nNormalizado": norm_key,
            }
        )
        part_payloads[f"prov-{cpro}"] = {**part_by_cpro[cpro], "nombre": name}

    def _rtve_handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("/generales/2026/congreso/"):
            return httpx.Response(200, text="".join(slug_links))
        if path.endswith("/2026-mapa.json"):
            mapa_payload = {"mapa": {"zonas": [*online_zonas, {"id_provincia": 99}]}}
            return httpx.Response(200, content=json.dumps(mapa_payload).encode())
        if "missing-404" in path:
            return httpx.Response(404, content=b"not found")
        for slug_prov, pj in part_payloads.items():
            if path.endswith(f"2026-participacion-ccaa-{slug_prov}.json"):
                return httpx.Response(200, content=json.dumps(pj).encode())
        return httpx.Response(404, content=b"not found")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "elecciones.ingest.elections.make_http_client",
            lambda **kw: make_http_client(transport=httpx.MockTransport(_rtve_handler), **kw),
        )
        online_raw = tmp_path / "online_raw"
        online_elec = tmp_path / "online_elec"
        live_out = build_congress_2026_from_rtve(
            offline=False,
            refresh=True,
            raw_cache_dir=online_raw,
            elections_dir=online_elec,
            write_file=True,
        )
        assert len(live_out) == 52
        assert (online_raw / "rtve_2026" / "2026-mapa.json").is_file()

        # Missing district raises SchemaValidationError
        part_payloads.pop("prov-52")
        with pytest.raises(SchemaValidationError, match="missing districts"):
            build_congress_2026_from_rtve(
                offline=False,
                refresh=True,
                raw_cache_dir=tmp_path / "incomplete_raw",
                elections_dir=online_elec,
                write_file=False,
            )

    # Second call with snapshot present hits offline snapshot fast path
    reloaded = build_congress_2026_from_rtve(
        offline=True,
        refresh=False,
        raw_cache_dir=empty_raw,
        elections_dir=elec_dir,
        write_file=False,
    )
    assert len(reloaded) == 52

    # Seat mismatch raises SchemaValidationError cleanly
    bad_zonas = json.loads((rtve_dir / "2026-mapa.json").read_text(encoding="utf-8"))
    bad_zonas["mapa"]["zonas"][0]["partidos"][0]["escanos"] = 0
    bad_zonas["mapa"]["zonas"][0]["partidos"][1]["escanos"] = 3
    (rtve_dir / "2026-mapa.json").write_text(json.dumps(bad_zonas), encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="seat discrepancies"):
        build_congress_2026_from_rtve(
            offline=True,
            raw_cache_dir=raw_cache,
            elections_dir=elec_dir,
            write_file=False,
        )


def test_tracker_poll_builders_and_loaders_coverage(tmp_path: Path) -> None:
    """Cover build_national_tracker_polls, build_regional_tracker_polls, and missing CSV errors."""
    raw_cache = tmp_path / "raw_cache"
    wiki_dir = raw_cache / "wiki_html"
    wiki_dir.mkdir(parents=True)
    empty_raw = tmp_path / "empty_raw"
    empty_raw.mkdir()
    polls_dir = tmp_path / "polls"
    polls_dir.mkdir()

    # Missing CSVs raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Missing national polls CSV"):
        load_national_polls(polls_dir / "national_tracker.csv")
    with pytest.raises(FileNotFoundError, match="Missing regional polls CSV"):
        load_regional_polls(polls_dir / "regional_tracker.csv")

    # Missing HTML in offline mode without prior CSV writes empty snapshots cleanly
    assert (
        build_national_tracker_polls(
            offline=True, raw_cache_dir=empty_raw, polls_dir=polls_dir, write_file=True
        )
        == []
    )
    assert (
        build_regional_tracker_polls(
            offline=True, raw_cache_dir=empty_raw, polls_dir=polls_dir, write_file=True
        )
        == []
    )
    # Offline reload when HTML missing falls back to existing CSV snapshots
    assert (
        build_national_tracker_polls(
            offline=True, raw_cache_dir=empty_raw, polls_dir=polls_dir, write_file=False
        )
        == []
    )
    assert (
        build_regional_tracker_polls(
            offline=True, raw_cache_dir=empty_raw, polls_dir=polls_dir, write_file=False
        )
        == []
    )

    # Seed active post-29N tracker HTML tables and parse them
    (wiki_dir / "next.html").write_text(
        "<!-- elecciones-wiki-title: Opinion polling for the next Spanish general election -->\n"
        "<h2>2026</h2>"
        '<table class="wikitable">'
        "<tr><th>Polling firm/Commissioner</th><th>Fieldwork date</th><th>Sample size</th>"
        "<th>Turnout</th><th>PP</th><th>PSOE</th><th>Vox</th></tr>"
        "<tr><td>Sigma Dos</td><td>30 Nov–1 Dec 2026</td><td>1,200</td><td>70%</td>"
        "<td>33.0</td><td>28.0</td><td>16.0</td></tr>"
        "</table>",
        encoding="utf-8",
    )
    (wiki_dir / "next-sub.html").write_text(
        "<!-- elecciones-wiki-title: Opinion polling for the next Spanish general "
        "election (subnational) -->\n"
        "<h2>Andalusia</h2>"
        '<table class="wikitable">'
        "<tr><th>Polling firm/Commissioner</th><th>Fieldwork date</th><th>Sample size</th>"
        "<th>Turnout</th><th>PP</th><th>PSOE</th><th>Vox</th></tr>"
        "<tr><td>GAD3</td><td>30 Nov–1 Dec 2026</td><td>800</td><td>70%</td>"
        "<td>34.0</td><td>27.0</td><td>15.0</td></tr>"
        "</table>",
        encoding="utf-8",
    )
    nat_recs = build_national_tracker_polls(
        offline=True, raw_cache_dir=raw_cache, polls_dir=polls_dir, write_file=True
    )
    reg_recs = build_regional_tracker_polls(
        offline=True, raw_cache_dir=raw_cache, polls_dir=polls_dir, write_file=True
    )
    assert len(nat_recs) == 1 and nat_recs[0].election_id == "next"
    assert len(reg_recs) == 1

    # Redirected prior-cycle HTML preserves existing tracker CSV rows
    (wiki_dir / "next.html").write_text(
        "<!-- elecciones-wiki-title: Opinion polling for the 2026 Spanish general election -->\n",
        encoding="utf-8",
    )
    (wiki_dir / "next-sub.html").write_text(
        "<!-- elecciones-wiki-title: Subnational opinion polling for the 2026 Spanish "
        "general election -->\n",
        encoding="utf-8",
    )
    assert len(
        build_national_tracker_polls(
            offline=True, raw_cache_dir=raw_cache, polls_dir=polls_dir, write_file=False
        )
    ) == 1
    assert len(
        build_regional_tracker_polls(
            offline=True, raw_cache_dir=raw_cache, polls_dir=polls_dir, write_file=False
        )
    ) == 1



