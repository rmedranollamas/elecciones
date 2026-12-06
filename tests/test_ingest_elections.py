"""Behavioral tests for official BOE/Infoelectoral/Wikipedia/RTVE election builders."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from elecciones.ingest.elections import (
    PROVINCE_SPECS,
    _ensure_infoelectoral_dir,
    _extract_rtve_zonas,
    _fetch_rtve_2026_bundle,
    _loads_strict_json,
    _map_rtve_2026_party,
    _parse_es_int,
    _parse_wikitext_regional_constituencies,
    _parse_wikitext_regional_overall,
    _require_rtve_int,
    _strip_wiki_markup,
    _wikitext_cell_value,
    build_congress_2023_from_boe,
    build_congress_2026_from_rtve,
    build_congress_from_dat,
    build_constituencies_catalog,
    build_europarl_2024,
    build_parties_catalog,
    build_regional_2024_2026,
    ensure_cached_file,
    load_congress_results,
    parse_boe_2023_cuadro_uno_text,
    parse_boe_2026_candidacy_mask,
    parse_boe_2026_seats,
    resolve_cpro_from_name,
)
from elecciones.schemas import SchemaValidationError


def _seed_boe_2023_pdf_text() -> str:
    lines = [
        "CUADRO I",
        "",
        "PROVINCIA   CENSO   VOTANTES   VALIDOS   CAND   BLANCOS   NULOS",
        "BadRow   100   70   69   68   1   1",
        "123DigitProv   100   70   69   68   1   1",
        "Total nacional   1000   700   690   680   10   10",
        "UnknownProv   100   70   69   68   1   1",
        "Madrid   100   70   69   999   1   1",  # inconsistent validos != cand + bl skipped
    ]
    for _cpro, name, *_rest in PROVINCE_SPECS:
        lines.append(f"{name}   100.000   70.000   69.000   68.000   1.000   1.000")
    lines.append("CUADRO II")
    lines.append("Ignored after CUADRO II")
    return "\n".join(lines)


def _seed_dat_dir(
    cache_dir: Path,
    election_code: str,
    *,
    mismatch_cand: bool = False,
    mismatch_seats: bool = False,
    collision: bool = False,
) -> Path:
    dat_dir = cache_dir / "infoelectoral" / election_code
    dat_dir.mkdir(parents=True, exist_ok=True)
    line_03_a = "02202307" + "000001" + "PP".ljust(50) + "PARTIDO POPULAR".ljust(150)
    line_03_b = "02202307" + "000002" + "PSOE".ljust(50) + "PARTIDO SOCIALISTA".ljust(150)
    line_03_c = "02202307" + "000003" + "PP".ljust(50) + "PARTIDO POPULAR DUP".ljust(150)
    (dat_dir / "03022307.DAT").write_text(
        f"{line_03_a}\n{line_03_b}\n{line_03_c}\n", encoding="latin-1"
    )
    lines_07: list[str] = []
    lines_08: list[str] = []
    for cpro, name, *_rest in PROVINCE_SPECS:
        prefix = "022023070" + "01" + cpro + "9" + name[:14].ljust(50)
        is_city = cpro in ("51", "52")
        dist_seats = "000001" if is_city else "000003"
        v_cand = "00069000" if (mismatch_cand and cpro == "28") else "00068000"
        rec_07 = (
            prefix
            + (" " * (85 - len(prefix)))
            + "00100000"
            + (" " * 32)
            + "00001000"
            + "00001000"
            + v_cand
            + dist_seats
        )
        lines_07.append(rec_07)
        c_rows: tuple[tuple[str, str, str], ...]
        if is_city:
            c_rows = (("000001", "00068000", "00001"), ("000002", "00000000", "00000"))
        elif mismatch_seats and cpro == "28":
            c_rows = (("000001", "00038000", "00001"), ("000002", "00030000", "00002"))
        elif collision and cpro == "28":
            c_rows = (
                ("000001", "00038000", "00002"),
                ("000003", "00001000", "00000"),
                ("000002", "00029000", "00001"),
            )
        else:
            c_rows = (("000001", "00038000", "00002"), ("000002", "00030000", "00001"))
        for cand_code, votos, escanos in c_rows:
            lines_08.append("022023070" + "01" + cpro + "9" + cand_code + votos + escanos)
    (dat_dir / "07022307.DAT").write_text("\n".join(lines_07) + "\n", encoding="latin-1")
    (dat_dir / "08022307.DAT").write_text("\n".join(lines_08) + "\n", encoding="latin-1")
    return dat_dir


def test_province_resolution_int_parser_and_boe_2023_text_edge_cases() -> None:
    assert resolve_cpro_from_name("Junta Electoral Provincial de Álava") == "01"
    assert resolve_cpro_from_name("Provincia de Madrid (capital)") == "28"
    with pytest.raises(SchemaValidationError, match="ambiguous"):
        resolve_cpro_from_name("Andalucía")
    with pytest.raises(SchemaValidationError, match="Unable to map"):
        resolve_cpro_from_name("Atlantis")

    assert _parse_es_int(None) == 0
    assert _parse_es_int("   ") == 0
    assert _parse_es_int("—") == 0
    assert _parse_es_int("1.234") == 1234
    with pytest.raises(ValueError, match="decimal comma"):
        _parse_es_int("12,5")

    parsed = parse_boe_2023_cuadro_uno_text(_seed_boe_2023_pdf_text())
    assert len(parsed) == 52
    assert parsed["28"]["validos"] == 69_000
    assert parsed["28"]["candidaturas"] == 68_000

    with pytest.raises(SchemaValidationError, match="!= 52"):
        parse_boe_2023_cuadro_uno_text("CUADRO I\nMadrid   100   70   69   68   1   1\n")


def test_ensure_cached_file_and_infoelectoral_zip_safety_via_transport(tmp_path: Path) -> None:
    cache_dir = tmp_path / "raw_cache"
    dl_file = ensure_cached_file(
        "sample.xml",
        "https://www.boe.es/x",
        raw_cache_dir=cache_dir,
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=b"<xml/>")),
    )
    assert dl_file.read_bytes() == b"<xml/>"

    # Re-calling offline returns existing file; missing offline raises
    assert (
        ensure_cached_file(
            "sample.xml", "https://www.boe.es/x", offline=True, raw_cache_dir=cache_dir
        )
        == dl_file
    )
    with pytest.raises(FileNotFoundError, match="Missing cached file"):
        ensure_cached_file(
            "missing.xml", "https://www.boe.es/x", offline=True, raw_cache_dir=cache_dir
        )

    # Bad ZIP cases: path traversal, too many members (>64), unexpected member name
    def _zip_bytes(entries: list[tuple[str, bytes]]) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for name, content in entries:
                zf.writestr(name, content)
        return buf.getvalue()

    for bad_entries, err_pat in (
        ([("../evil.DAT", b"bad")], "Unsafe zip member path"),
        ([(f"08{i:06d}.DAT", b"x") for i in range(65)], "too many members"),
        ([("README.txt", b"not-dat")], "Unexpected zip member name"),
    ):
        zb = _zip_bytes(bad_entries)
        with pytest.raises(SchemaValidationError, match=err_pat):
            _ensure_infoelectoral_dir(
                "02201911",
                offline=False,
                raw_cache_dir=tmp_path / "bad_zip",
                transport=httpx.MockTransport(lambda _r, b=zb: httpx.Response(200, content=b)),
            )

    # Good ZIP extraction
    good_zb = _zip_bytes(
        [
            ("nested/", b""),
            ("03021911.DAT", b"ok"),
            ("07021911.DAT", b"ok"),
            ("08021911.DAT", b"ok"),
        ]
    )
    out_dat = _ensure_infoelectoral_dir(
        "02201911",
        offline=False,
        raw_cache_dir=tmp_path / "good_zip",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=good_zb)),
    )
    assert (out_dat / "08021911.DAT").read_bytes() == b"ok"


def test_boe_metadata_2023_and_ep_2024_builders_and_validation_errors(tmp_path: Path) -> None:
    cache_dir = tmp_path / "raw_cache"
    cache_dir.mkdir()
    meta_dir = tmp_path / "metadata"
    elec_dir = tmp_path / "elections"

    # Invalid BOE seats XML
    bad_seats = tmp_path / "bad_seats.xml"
    bad_seats.write_text(
        "<doc><table><tr><td>Madrid</td><td>treinta y ocho</td></tr></table></doc>",
        encoding="utf-8",
    )
    with pytest.raises(SchemaValidationError, match="BOE 2026 seats invalid"):
        parse_boe_2026_seats(bad_seats)

    # Valid BOE 2026 seats + BOE 2026 candidacy mask (with "no proclamada" & errata)
    num_words = {
        1: "uno",
        2: "dos",
        3: "tres",
        4: "cuatro",
        5: "cinco",
        6: "seis",
        7: "siete",
        8: "ocho",
        9: "nueve",
        10: "diez",
        11: "once",
        12: "doce",
        13: "trece",
        14: "catorce",
        15: "quince",
        16: "dieciséis",
        32: "treinta y dos",
        37: "treinta y siete",
        38: "treinta y ocho",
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
    # Use build_parties_catalog + parse_boe_2026_candidacy_mask
    no_texto = tmp_path / "no_texto.xml"
    no_texto.write_text("<doc/>", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Missing <texto>"):
        parse_boe_2026_candidacy_mask(no_texto)

    cand_blocks = "\n".join(
        f"""
        <p class="centro_negrita">JUNTA ELECTORAL PROVINCIAL DE {name.upper()}</p>
        <p class="centro_cursiva">CONGRESO DE LOS DIPUTADOS</p>
        <p class="centro_redonda">1. Partido Popular (PP)</p>
        <p class="centro_redonda">2. Partido Socialista Obrero Español (PSOE)</p>
        <p class="centro_redonda">3. Unproclaimed (UX)</p>
        <p class="centro_cursiva">Candidatura no proclamada</p>
        """
        for _cpro, name, *_rest in PROVINCE_SPECS
    )
    (cache_dir / "boe_2026_candidaturas.xml").write_text(
        f"<doc><texto>{cand_blocks}</texto></doc>", encoding="utf-8"
    )
    (cache_dir / "boe_2026_cand_corr.xml").write_text("<doc><texto /></doc>", encoding="utf-8")
    pcats = build_parties_catalog(
        offline=True, metadata_dir=meta_dir, raw_cache_dir=cache_dir, write_file=True
    )
    assert pcats.get("PP").boe_mask_2026["28"] == 1
    # Offline fallback returns saved parties_2026.json when cache missing
    pcats_fb = build_parties_catalog(
        offline=True, metadata_dir=meta_dir, raw_cache_dir=tmp_path / "empty"
    )
    assert len(pcats_fb.parties) == len(pcats.parties)

    # Zero proclaimed lists raises SchemaValidationError
    empty_cand = tmp_path / "empty_cand.xml"
    empty_cand.write_text("<doc><texto /></doc>", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Zero proclaimed Congress lists"):
        parse_boe_2026_candidacy_mask(empty_cand)

    # Missing raw cache without saved JSON raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        build_constituencies_catalog(
            offline=True, metadata_dir=tmp_path / "no_meta", raw_cache_dir=tmp_path / "empty"
        )

    # DAT error paths: cand_sum != votos_cand, collision, LOREG mismatch, and offline CSV fallback
    _seed_dat_dir(tmp_path / "dat_cand_err", "02201911", mismatch_cand=True)
    with pytest.raises(SchemaValidationError, match="party sum"):
        build_congress_from_dat(
            "2019-11",
            "02201911",
            offline=True,
            raw_cache_dir=tmp_path / "dat_cand_err",
            write_file=False,
        )

    _seed_dat_dir(tmp_path / "dat_col_err", "02201911", collision=True)
    with pytest.raises(SchemaValidationError, match="Collision"):
        build_congress_from_dat(
            "2019-11",
            "02201911",
            offline=True,
            raw_cache_dir=tmp_path / "dat_col_err",
            write_file=False,
        )

    _seed_dat_dir(tmp_path / "dat_seat_err", "02201911", mismatch_seats=True)
    with pytest.raises(SchemaValidationError, match="seat discrepancies"):
        build_congress_from_dat(
            "2019-11",
            "02201911",
            offline=True,
            raw_cache_dir=tmp_path / "dat_seat_err",
            write_file=False,
        )

    _seed_dat_dir(cache_dir, "02201911")
    dat_ok = build_congress_from_dat(
        "2019-11",
        "02201911",
        offline=True,
        raw_cache_dir=cache_dir,
        elections_dir=elec_dir,
        write_file=True,
    )
    assert len(dat_ok) == 52
    dat_fb = build_congress_from_dat(
        "2019-11",
        "02201911",
        offline=True,
        raw_cache_dir=tmp_path / "empty",
        elections_dir=elec_dir,
    )
    assert len(dat_fb) == 52

    # EP 2024 builder + errata mismatch error + offline CSV reload & <52 rows error
    ep_cuadro_rows = "\n".join(
        f"<tr><td>{name}</td><td>200000</td><td>140000</td>"
        f"<td>138000</td><td>136000</td><td>2000</td><td>2000</td></tr>"
        for _cpro, name, *_ in PROVINCE_SPECS
    )
    rem_psoe = 5_291_102
    rem_junts = 442_140
    ep_party_rows: list[str] = []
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
    ep_fb = build_europarl_2024(
        offline=True, raw_cache_dir=tmp_path / "empty", elections_dir=elec_dir
    )
    assert len(ep_fb) == 52

    # Truncated europarl_2024_06.csv (< 52 rows) raises SchemaValidationError
    bad_ep_elec = tmp_path / "bad_ep_elec"
    bad_ep_elec.mkdir()
    lines = (elec_dir / "europarl_2024_06.csv").read_text(encoding="utf-8").splitlines()
    (bad_ep_elec / "europarl_2024_06.csv").write_text("\n".join(lines[:3]) + "\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Expected 52 rows"):
        build_europarl_2024(
            offline=True, raw_cache_dir=tmp_path / "empty", elections_dir=bad_ep_elec
        )

    # EP XML with < 3 tables or wrong PSOE sum raises SchemaValidationError
    bad_ep_cache = tmp_path / "bad_ep_cache"
    bad_ep_cache.mkdir()
    (bad_ep_cache / "boe_2024_ep.xml").write_text("<doc><table/></doc>", encoding="utf-8")
    (bad_ep_cache / "boe_2024_ep_errata.xml").write_text("<doc/>", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Expected >= 3 tables"):
        build_europarl_2024(offline=True, raw_cache_dir=bad_ep_cache, write_file=False)

    (bad_ep_cache / "boe_2024_ep.xml").write_text(
        ep_xml.replace("5291102", "0").replace(f">{136000}<", ">0<"), encoding="utf-8"
    )
    with pytest.raises(SchemaValidationError, match="errata verification failed"):
        build_europarl_2024(offline=True, raw_cache_dir=bad_ep_cache, write_file=False)


def test_wikitext_and_regional_2024_2026_live_fetch_via_transport(tmp_path: Path) -> None:
    assert (
        _wikitext_cell_value('style="color:red;" | {{flag|ES}} [[PP|Partido Popular]]')
        == "Partido Popular"
    )
    assert _strip_wiki_markup("Text<ref>unclosed") == "Text<ref>unclosed"
    assert (
        _parse_wikitext_regional_overall(
            "Test", "no overall section", "2024-05-12", "09", "Cataluña"
        )
        is None
    )

    # Live Wikipedia API fetch via transport=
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
    cache_dir = tmp_path / "raw_reg"
    elec_dir = tmp_path / "elec_reg"
    rows = build_regional_2024_2026(
        offline=False,
        raw_cache_dir=cache_dir,
        elections_dir=elec_dir,
        write_file=True,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, content=json.dumps(wiki_reg_json).encode("utf-8"))
        ),
    )
    assert len(rows) == 2
    assert (elec_dir / "regional_2024_2026.csv").is_file()

    # Empty records raises SchemaValidationError
    bad_reg_cache = tmp_path / "bad_reg_cache"
    bad_reg_cache.mkdir()
    (bad_reg_cache / "wikipedia_regional_elections.json").write_text(
        json.dumps({"query": {"pages": [{"title": "Unrelated"}]}}), encoding="utf-8"
    )
    with pytest.raises(SchemaValidationError, match="Parsed 0 regional"):
        build_regional_2024_2026(offline=True, raw_cache_dir=bad_reg_cache, write_file=False)

    # Offline CSV < 35 rows raises SchemaValidationError
    with pytest.raises(SchemaValidationError, match="Expected >= 35 rows"):
        build_regional_2024_2026(
            offline=True, raw_cache_dir=tmp_path / "empty", elections_dir=elec_dir
        )


def test_rtve_strict_json_string_cpro_static_slugs_and_error_paths(tmp_path: Path) -> None:
    assert _map_rtve_2026_party("F. AMPLIO", "07") == "ARA_MES"
    assert _map_rtve_2026_party("NONEXISTENT", "28") == "OTROS"

    assert _require_rtve_int("28", "id_provincia") == 28
    with pytest.raises(SchemaValidationError, match="non-negative integer"):
        _require_rtve_int("abc", "id_provincia")
    with pytest.raises(SchemaValidationError, match="Non-finite JSON"):
        _loads_strict_json('{"x": NaN}', "ctx")
    with pytest.raises(SchemaValidationError, match="Malformed JSON"):
        _loads_strict_json(b"\xff\xfe", "ctx")
    with pytest.raises(SchemaValidationError, match="JSON object"):
        _extract_rtve_zonas([])
    with pytest.raises(SchemaValidationError, match="missing 'mapa'"):
        _extract_rtve_zonas({"mapa": "bad"})
    with pytest.raises(SchemaValidationError, match=r"missing 'mapa\.zonas'"):
        _extract_rtve_zonas({"mapa": {"zonas": "bad"}})
    with pytest.raises(SchemaValidationError, match="must be an object"):
        _extract_rtve_zonas({"mapa": {"zonas": ["bad"]}})

    # _fetch_rtve_2026_bundle with string id_provincia + static_slugs fast path (zero index calls)
    zonas: list[dict[str, Any]] = []
    part_by_slug: dict[str, dict[str, Any]] = {}
    for cpro, name, *_rest in PROVINCE_SPECS:
        is_cm = cpro in ("51", "52")
        slug = f"p-{cpro}"
        zonas.append(
            {
                "id_autonomia": 12,
                "id_provincia": cpro,  # string id_provincia!
                "nombre": name,
                "nNormalizado": slug,
                "escanos_total": 1 if is_cm else 3,
                "partidos": (
                    [
                        {"siglas_n": "PP", "votos": 12_000, "escanos": 1},
                        {"siglas_n": "PSOE", "votos": 8_000, "escanos": 0},
                    ]
                    if is_cm
                    else [
                        {"siglas_n": "PP", "votos": 50_000, "escanos": 2},
                        {"siglas_n": "PSOE", "votos": 30_000, "escanos": 1},
                    ]
                ),
            }
        )
        part_by_slug[slug] = {
            "nombre": name,
            "escrutado_absoluto": 50_000 if is_cm else 120_000,
            "participacion_absoluto": 21_000 if is_cm else 82_000,
            "nulos_absoluto": 500 if is_cm else 1_000,
            "en_blanco_absoluto": 500 if is_cm else 1_000,
        }

    def _static_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/2026-mapa.json"):
            return httpx.Response(
                200,
                content=json.dumps({"mapa": {"zonas": [*zonas, {"id_provincia": 99}]}}).encode(),
            )
        if req.url.path.endswith("/generales/2026/congreso/"):
            raise AssertionError("Static CCAA slugs should bypass HTML index scraping")
        for slug, payload in part_by_slug.items():
            if req.url.path.endswith(
                f"/comunidad-de-madrid/{slug}/2026-participacion-comunidad-de-madrid-{slug}.json"
            ):
                return httpx.Response(200, content=json.dumps(payload).encode())
        return httpx.Response(404, content=b"missing")

    elec_dir = tmp_path / "rtve_elec"
    raw_dir = tmp_path / "rtve_raw"
    res = build_congress_2026_from_rtve(
        offline=False,
        refresh=True,
        raw_cache_dir=raw_dir,
        elections_dir=elec_dir,
        write_file=True,
        transport=httpx.MockTransport(_static_handler),
    )
    assert len(res) == 52
    assert len(load_congress_results("2026-11", elec_dir)) == 52

    # When participacion is empty and index returns HTTP 500, re-raise HTTPError
    def _index_fail_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/2026-mapa.json"):
            return httpx.Response(
                200,
                content=json.dumps(
                    {"mapa": {"zonas": [{"id_provincia": "28", "nombre": "Madrid"}]}}
                ).encode(),
            )
        return httpx.Response(500, content=b"boom")

    with pytest.raises(httpx.HTTPStatusError):
        _fetch_rtve_2026_bundle(
            tmp_path / "rtve_idx_fail", transport=httpx.MockTransport(_index_fail_handler)
        )

    # Corrupt cached participacion list raises SchemaValidationError
    bad_cache = tmp_path / "bad_rtve_cache"
    (bad_cache / "rtve_2026").mkdir(parents=True)
    (bad_cache / "rtve_2026" / "2026-mapa.json").write_text(json.dumps({"mapa": {"zonas": zonas}}))
    (bad_cache / "rtve_2026" / "2026-participacion-all.json").write_text("[]")
    with pytest.raises(SchemaValidationError, match="must be a JSON object"):
        build_congress_2026_from_rtve(offline=True, raw_cache_dir=bad_cache, write_file=False)

    # build_congress_2023_from_boe offline fallback when cache missing but CSV exists
    (elec_dir / "congress_2023_07.csv").write_text(
        (elec_dir / "congress_2026_11.csv")
        .read_text(encoding="utf-8")
        .replace("2026-11", "2023-07"),
        encoding="utf-8",
    )
    res_23_fb = build_congress_2023_from_boe(
        offline=True, raw_cache_dir=tmp_path / "empty", elections_dir=elec_dir
    )
    assert len(res_23_fb) == 52

    # Missing partidos list / non-dict partido in build_congress_2026_from_rtve
    zonas_bad_p = json.loads((raw_dir / "rtve_2026" / "2026-mapa.json").read_text(encoding="utf-8"))
    zonas_bad_p["mapa"]["zonas"][0]["partidos"] = "not-a-list"
    (raw_dir / "rtve_2026" / "2026-mapa.json").write_text(json.dumps(zonas_bad_p), encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="missing 'partidos'"):
        build_congress_2026_from_rtve(
            offline=True, raw_cache_dir=raw_dir, elections_dir=elec_dir, write_file=False
        )

    zonas_bad_item = json.loads(json.dumps(zonas_bad_p))
    zonas_bad_item["mapa"]["zonas"][0]["partidos"] = ["bad"]
    (raw_dir / "rtve_2026" / "2026-mapa.json").write_text(
        json.dumps(zonas_bad_item), encoding="utf-8"
    )
    with pytest.raises(SchemaValidationError, match="must be an object"):
        build_congress_2026_from_rtve(
            offline=True, raw_cache_dir=raw_dir, elections_dir=elec_dir, write_file=False
        )


def test_boe_2026_errata_wikitext_rowspan_and_build_all_elections_offline(tmp_path: Path) -> None:
    import shutil

    from elecciones.config import get_elections_dir
    from elecciones.ingest.elections import build_all_elections

    # BOE 2026 errata replaces wrong party in Navarra
    cand_blocks = "\n".join(
        f"""
        <p class="centro_negrita">JUNTA ELECTORAL PROVINCIAL DE {name.upper()}</p>
        <p class="centro_cursiva">CONGRESO DE LOS DIPUTADOS</p>
        <p class="centro_redonda">1. Partido Popular (PP)</p>
        <p class="centro_redonda">2. Partido Socialista Obrero Español (PSOE)</p>
        """
        for _cpro, name, *_rest in PROVINCE_SPECS
    )
    cand_xml = tmp_path / "cand.xml"
    cand_xml.write_text(f"<doc><texto>{cand_blocks}</texto></doc>", encoding="utf-8")
    err_xml = tmp_path / "err.xml"
    err_xml.write_text(
        """<doc><texto>
        <p class="centro_negrita">JUNTA ELECTORAL PROVINCIAL DE NAVARRA</p>
        <p class="centro_cursiva">CONGRESO DE LOS DIPUTADOS</p>
        <p class="centro_redonda">Donde dice:</p>
        <p class="centro_redonda">2. Partido Socialista Obrero Español (PSOE)</p>
        <p class="centro_redonda">Debe decir:</p>
        <p class="centro_redonda">2. Euskal Herria Bildu (EH Bildu)</p>
        </texto></doc>""",
        encoding="utf-8",
    )
    mask = parse_boe_2026_candidacy_mask(cand_xml, err_xml)
    assert mask["31"]["EH_BILDU"] == 1
    assert mask["31"].get("PSOE", 0) == 0

    # Wikitext rowspan + nested template/link cell parsing
    rev = (
        "===Distribution by constituency===\n"
        '{| class="wikitable"\n'
        '! Constituency !! colspan="2" | [[PP]]\n'
        "|-\n"
        '| [[Madrid]] || rowspan="2" | {{nested|{{inner}}}} 40.5 || 15\n'
        "|-\n"
        "| [[Barcelona]] || 8\n"
        "|}\n"
    )
    wt = _parse_wikitext_regional_constituencies("Test", rev, "2026-05-01", "13")
    assert len(wt) == 2
    assert wt[0]["shares"]["PP"] == pytest.approx(40.5)
    assert wt[1]["shares"]["PP"] == pytest.approx(40.5)
    assert wt[1]["seats"]["PP"] == 8

    # build_all_elections offline snapshot path across all 8 committed election CSVs
    elec_dir = tmp_path / "elections"
    shutil.copytree(get_elections_dir(), elec_dir)
    counts = build_all_elections(
        offline=True, raw_cache_dir=tmp_path / "empty_cache", elections_dir=elec_dir
    )
    assert counts["congress_2015-12"] == 52
    assert counts["congress_2023-07"] == 52
    assert counts["congress_2026-11"] == 52
    assert counts["europarl_2024-06"] == 52
    assert counts["regional_2024_2026"] >= 35

    # parse_boe_2023_results_xml roundtrip + validation errors
    from elecciones.ingest.elections import parse_boe_2023_results_xml

    cuadro = parse_boe_2023_cuadro_uno_text(_seed_boe_2023_pdf_text())
    trs_23: list[str] = []
    for cpro, name, *_ in PROVINCE_SPECS:
        is_cm = cpro in ("51", "52")
        s_tot = 1 if is_cm else 3
        v_pp, s_pp = (68_000, 1) if is_cm else (46_000, 2)
        v_psoe, s_psoe = (0, 0) if is_cm else (22_000, 1)
        trs_23.append(
            f"<tr><td>{name}</td><td>{s_tot}</td>"
            f"<td>{v_pp}</td><td>{s_pp}</td>"
            f"<td>{v_psoe}</td><td>{s_psoe}</td></tr>"
        )
    xml_23_path = tmp_path / "boe_2023_07.xml"
    xml_23_path.write_text(
        "<doc><table>"
        "<thead><tr><th>Provincia</th><th>Total escaños</th>"
        '<th colspan="2">PARTIDO POPULAR (PP)</th>'
        '<th colspan="2">PARTIDO SOCIALISTA OBRERO ESPAÑOL (PSOE)</th></tr>'
        "<tr><th>x</th></tr></thead>"
        f"<tbody>{''.join(trs_23)}</tbody>"
        "</table></doc>",
        encoding="utf-8",
    )
    res_23 = parse_boe_2023_results_xml(xml_23_path, cuadro)
    assert len(res_23) == 52
    assert sum(r.seats for r in res_23) == 152

    # Incomplete table (< 52 provinces) raises SchemaValidationError
    bad_51 = tmp_path / "bad_51.xml"
    bad_51.write_text(
        "<doc><table><thead><tr><th>Provincia</th><th>Total escaños</th>"
        '<th colspan="2">PP</th></tr><tr><th>x</th></tr></thead>'
        "<tbody><tr><td>Madrid</td><td>3</td><td>68000</td><td>3</td></tr></tbody></table></doc>",
        encoding="utf-8",
    )
    with pytest.raises(SchemaValidationError, match="!= 52"):
        parse_boe_2023_results_xml(bad_51, cuadro)

    # XML sum != Cuadro I candidaturas raises SchemaValidationError
    bad_cuadro = {c: dict(v) for c, v in cuadro.items()}
    bad_cuadro["28"]["candidaturas"] = 99_999
    with pytest.raises(SchemaValidationError, match="Cuadro I candidaturas"):
        parse_boe_2023_results_xml(xml_23_path, bad_cuadro)

    # Seat discrepancy raises SchemaValidationError
    bad_seats_xml = tmp_path / "bad_seats_23.xml"
    bad_seats_xml.write_text(
        xml_23_path.read_text(encoding="utf-8").replace(
            "<td>46000</td><td>2</td><td>22000</td><td>1</td>",
            "<td>46000</td><td>1</td><td>22000</td><td>2</td>",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(SchemaValidationError, match="seat discrepancies"):
        parse_boe_2023_results_xml(bad_seats_xml, cuadro)


def test_elections_wave3_constituency_assembly_boe_ep_wikitext_and_rtve_edges(
    tmp_path: Path,
) -> None:
    from elecciones.ingest.elections import (
        _strip_html_tag_blocks,
        assemble_constituencies_catalog,
    )

    # 1. _parse_es_int dots-only, _strip_html_tag_blocks missing '>', unclosed wiki links
    assert _parse_es_int("...") == 0
    assert _strip_html_tag_blocks("<ref unclosed", "ref") == "<ref unclosed"
    assert _wikitext_cell_value("[[unclosed") == "[[unclosed"
    assert _wikitext_cell_value("[[outer [[inner|Disp]]]]") == "[[outer Disp]]"

    # 2. assemble_constituencies_catalog produces valid 52-district 350-seat / 208-senate catalog
    seats_map = {
        cpro: (38 if cpro == "28" else (8 if cpro == "11" else s23))
        for cpro, _n, _sh, _ca, _s15, _s16, _s19, s23, _r, _c in PROVINCE_SPECS
    }
    cuadro = parse_boe_2023_cuadro_uno_text(_seed_boe_2023_pdf_text())
    cat = assemble_constituencies_catalog(seats_map, cuadro)
    assert len(cat.constituencies) == 52
    assert cat.total_seats == 350
    assert cat.total_senate_direct_seats == 208
    assert cat.get("51").threshold == 0.0
    assert cat.get("07").senate.direct_seats == 5
    assert len(cat.get("07").senate.subdistricts) == 3

    # 3. parse_boe_2026_seats skips <2-cell rows and non-number-word rows
    seats_xml = tmp_path / "seats_edge.xml"
    seats_xml.write_text(
        "<doc><table><tr><td>Only1</td></tr>"
        "<tr><td>Madrid</td><td>invalid_word</td></tr></table></doc>",
        encoding="utf-8",
    )
    with pytest.raises(SchemaValidationError, match="BOE 2026 seats invalid"):
        parse_boe_2026_seats(seats_xml)

    # 4. parse_boe_2026_candidacy_mask ignores blank <p> and SENADO blocks in both XMLs
    cand_blocks = "\n".join(
        f"""
        <p class="centro_negrita">JUNTA ELECTORAL PROVINCIAL DE {name.upper()}</p>
        <p class="centro_cursiva">SENADO</p>
        <p class="centro_redonda">99. Ignored Senate List</p>
        <p class="centro_cursiva">CONGRESO DE LOS DIPUTADOS</p>
        <p class="centro_redonda">   </p>
        <p class="centro_redonda">1. Partido Popular (PP)</p>
        """
        for _cpro, name, *_rest in PROVINCE_SPECS
    )
    c_xml = tmp_path / "c_sen.xml"
    c_xml.write_text(f"<doc><texto>{cand_blocks}</texto></doc>", encoding="utf-8")
    err_sen = tmp_path / "err_sen.xml"
    err_sen.write_text(
        """<doc><texto>
        <p class="centro_negrita">JUNTA ELECTORAL PROVINCIAL DE NAVARRA</p>
        <p class="centro_cursiva">SENADO</p>
        <p class="centro_redonda">   </p>
        <p class="centro_redonda">Debe decir:</p>
        <p class="centro_redonda">1. Ignored Senate Errata</p>
        </texto></doc>""",
        encoding="utf-8",
    )
    mask = parse_boe_2026_candidacy_mask(c_xml, err_sen)
    assert mask["31"] == {"PP": 1}

    # 5. build_europarl_2024 without <thead>/<tbody> and with spacer/Porcentaje rows + missing error
    with pytest.raises(FileNotFoundError):
        build_europarl_2024(
            offline=True,
            raw_cache_dir=tmp_path / "no_ep_raw",
            elections_dir=tmp_path / "no_ep_elec",
        )

    ep_cuadro_rows = "\n".join(
        f"<tr><td>{name}</td><td>200000</td><td>140000</td>"
        f"<td>138000</td><td>136000</td><td>2000</td><td>2000</td></tr>"
        for _cpro, name, *_ in PROVINCE_SPECS
    )
    rem_psoe = 5_291_102
    rem_junts = 442_140
    ep_party_rows: list[str] = []
    for _cpro, name, *_ in PROVINCE_SPECS:
        p_v = min(136_000, rem_psoe)
        rem_psoe -= p_v
        j_v = min(136_000 - p_v, rem_junts)
        rem_junts -= j_v
        rest_v = 136_000 - p_v - j_v
        ep_party_rows.append(
            f"<tr><td>{name}</td><td>{p_v}</td><td>{j_v}</td><td>{rest_v}</td></tr>"
        )
    ep_no_thead = tmp_path / "ep_no_thead"
    ep_no_thead.mkdir()
    (ep_no_thead / "boe_2024_ep_errata.xml").write_text("<doc/>", encoding="utf-8")
    (ep_no_thead / "boe_2024_ep.xml").write_text(
        "<doc>"
        f"<table><tr><th>Prov</th></tr><tr><td>spacer</td></tr>{ep_cuadro_rows}</table>"
        "<table><tr><th>Prov</th><th>PSOE</th><th>JUNTS</th><th>PP</th></tr>"
        "<tr><th>PSOE</th><th>JUNTS</th><th>PP</th></tr><tr><th>v</th></tr>"
        "<tr><td></td></tr><tr><td>Porcentaje</td><td>0</td><td>0</td><td>0</td></tr>"
        f"{''.join(ep_party_rows)}</table>"
        "<table></table>"
        "</doc>",
        encoding="utf-8",
    )
    ep_res = build_europarl_2024(offline=True, raw_cache_dir=ep_no_thead, write_file=False)
    assert len(ep_res) == 52

    # 6. Wikitext edge cases: background header skipped, extra '!' row skipped, Total row skipped,
    # overall table skips non-left-align rows and empty shares returns None
    wt_rev = (
        "===Overall===\n|-\n| not-left-aligned || 10.0 || 1\n"
        '|-\n| align="left" | Total\n| 100.0 || 50\n'
        "===Distribution by constituency===\n"
        '{| class="wikitable"\n'
        '! Constituency !! colspan="2" style="background:#eee;" | Ignored !! colspan="2" | [[PP]]\n'
        "|-\n! Subheader\n|-\nNot a pipe line\n"
        "|-\n| [[Madrid]] || 45.0 || 15\n"
        "|-\n| Total || 45.0 || 15\n"
        "|}\n"
    )
    assert _parse_wikitext_regional_overall("Test", wt_rev, "2026-05-01", "13", "Madrid") is None
    wt_dist = _parse_wikitext_regional_constituencies("Test", wt_rev, "2026-05-01", "13")
    assert len(wt_dist) == 1 and wt_dist[0]["scope_code"] == "28"

    # 7. RTVE validation edges: non-str nNormalizado, non-dict participacion, missing district
    with pytest.raises(SchemaValidationError, match="Invalid RTVE nNormalizado type"):
        _fetch_rtve_2026_bundle(
            tmp_path / "rtve_bad_type",
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    content=json.dumps(
                        {"mapa": {"zonas": [{"id_provincia": 28, "nNormalizado": 123}]}}
                    ).encode(),
                )
            ),
        )

    with pytest.raises(SchemaValidationError, match="must be a JSON object"):
        _fetch_rtve_2026_bundle(
            tmp_path / "rtve_part_list",
            transport=httpx.MockTransport(
                lambda req: (
                    httpx.Response(
                        200,
                        content=json.dumps(
                            {
                                "mapa": {
                                    "zonas": [
                                        {
                                            "id_provincia": int(cpro),
                                            "id_autonomia": 12,
                                            "nombre": name,
                                            "nNormalizado": f"p-{cpro}",
                                        }
                                        for cpro, name, *_ in PROVINCE_SPECS
                                    ]
                                }
                            }
                        ).encode(),
                    )
                    if req.url.path.endswith("/2026-mapa.json")
                    else httpx.Response(200, content=b"[]")
                )
            ),
        )

    # Partial participacion collected + index HTTP 500 -> raises missing districts (not HTTPError)
    def _partial_then_500(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/2026-mapa.json"):
            return httpx.Response(
                200,
                content=json.dumps(
                    {
                        "mapa": {
                            "zonas": [
                                {
                                    "id_provincia": int(cpro),
                                    "id_autonomia": 12,
                                    "nombre": name,
                                    "nNormalizado": f"p-{cpro}",
                                }
                                for cpro, name, *_ in PROVINCE_SPECS
                            ]
                        }
                    }
                ).encode(),
            )
        if req.url.path.endswith("2026-participacion-comunidad-de-madrid-p-28.json"):
            return httpx.Response(200, content=json.dumps({"nombre": "Madrid"}).encode())
        return httpx.Response(500, content=b"err")

    with pytest.raises(SchemaValidationError, match="missing districts"):
        _fetch_rtve_2026_bundle(
            tmp_path / "rtve_partial_500", transport=httpx.MockTransport(_partial_then_500)
        )

    # build_congress_2026_from_rtve missing zona & missing participacion object
    incomplete_rtve = tmp_path / "inc_rtve"
    (incomplete_rtve / "rtve_2026").mkdir(parents=True)
    (incomplete_rtve / "rtve_2026" / "2026-mapa.json").write_text(
        json.dumps({"mapa": {"zonas": [{"id_provincia": 28, "escanos_total": 38, "partidos": []}]}})
    )
    (incomplete_rtve / "rtve_2026" / "2026-participacion-all.json").write_text("{}")
    with pytest.raises(SchemaValidationError, match="mapa covered 1 != 52"):
        build_congress_2026_from_rtve(offline=True, raw_cache_dir=incomplete_rtve, write_file=False)

    full_zonas = [
        {"id_provincia": int(cpro), "escanos_total": 3, "partidos": []}
        for cpro, *_ in PROVINCE_SPECS
    ]
    (incomplete_rtve / "rtve_2026" / "2026-mapa.json").write_text(
        json.dumps({"mapa": {"zonas": full_zonas}})
    )
    with pytest.raises(SchemaValidationError, match="participacion missing object"):
        build_congress_2026_from_rtve(offline=True, raw_cache_dir=incomplete_rtve, write_file=False)

    # 8. Additional genuine validation/missing-file paths in elections.py
    # Missing parties cache without saved JSON -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        build_parties_catalog(
            offline=True, metadata_dir=tmp_path / "no_p_meta", raw_cache_dir=tmp_path / "no_p_raw"
        )

    # Missing congress CSV -> FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Missing Congress snapshot"):
        load_congress_results("2099-01", elections_dir=tmp_path / "no_elec")

    # Missing regional cache without saved CSV -> FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Missing"):
        build_regional_2024_2026(
            offline=True, raw_cache_dir=tmp_path / "no_reg_raw", elections_dir=tmp_path / "no_reg_e"
        )

    # DAT province count != 52 -> SchemaValidationError
    bad_dat_dir = tmp_path / "dat_51"
    (bad_dat_dir / "infoelectoral" / "02201911").mkdir(parents=True)
    (bad_dat_dir / "infoelectoral" / "02201911" / "03021911.DAT").write_text("", encoding="latin-1")
    (bad_dat_dir / "infoelectoral" / "02201911" / "07021911.DAT").write_text("", encoding="latin-1")
    (bad_dat_dir / "infoelectoral" / "02201911" / "08021911.DAT").write_text("", encoding="latin-1")
    with pytest.raises(SchemaValidationError, match="!= 52"):
        build_congress_from_dat(
            "2019-11", "02201911", offline=True, raw_cache_dir=bad_dat_dir, write_file=False
        )

    # EP 2024 provincial cand_sum != candidaturas -> SchemaValidationError
    bad_ep_sum = ep_no_thead / "boe_2024_ep.xml"
    bad_ep_sum.write_text(
        bad_ep_sum.read_text(encoding="utf-8").replace("<td>136000</td>", "<td>135999</td>", 1),
        encoding="utf-8",
    )
    with pytest.raises(SchemaValidationError, match="!= candidaturas"):
        build_europarl_2024(offline=True, raw_cache_dir=ep_no_thead, write_file=False)

    # RTVE seat discrepancy -> SchemaValidationError
    seat_err_zonas = [
        {
            "id_provincia": int(cpro),
            "escanos_total": 1 if cpro in ("51", "52") else 3,
            "partidos": (
                [
                    {"siglas_n": "PP", "votos": 12_000, "escanos": 0},
                    {"siglas_n": "PSOE", "votos": 8_000, "escanos": 1},
                ]
                if cpro == "51"
                else (
                    [
                        {"siglas_n": "PP", "votos": 12_000, "escanos": 1},
                        {"siglas_n": "PSOE", "votos": 8_000, "escanos": 0},
                    ]
                    if cpro == "52"
                    else [
                        {"siglas_n": "PP", "votos": 50_000, "escanos": 2},
                        {"siglas_n": "PSOE", "votos": 30_000, "escanos": 1},
                    ]
                )
            ),
        }
        for cpro, *_ in PROVINCE_SPECS
    ]
    part_ok = {
        cpro: {
            "escrutado_absoluto": 50_000 if cpro in ("51", "52") else 120_000,
            "participacion_absoluto": 21_000 if cpro in ("51", "52") else 82_000,
            "nulos_absoluto": 500 if cpro in ("51", "52") else 1_000,
            "en_blanco_absoluto": 500 if cpro in ("51", "52") else 1_000,
        }
        for cpro, *_ in PROVINCE_SPECS
    }
    (incomplete_rtve / "rtve_2026" / "2026-mapa.json").write_text(
        json.dumps({"mapa": {"zonas": seat_err_zonas}})
    )
    (incomplete_rtve / "rtve_2026" / "2026-participacion-all.json").write_text(json.dumps(part_ok))
    with pytest.raises(SchemaValidationError, match="seat discrepancies"):
        build_congress_2026_from_rtve(offline=True, raw_cache_dir=incomplete_rtve, write_file=False)

    # _parse_wikitext_regional_overall skips short align="left" blocks & empty left cells
    wt_overall_edges = (
        '===Overall===\n|-\n| align="left" | [[PP]]\n|-\n| align="left" | \n| 30.0 || 10\n'
    )
    assert (
        _parse_wikitext_regional_overall("Test", wt_overall_edges, "2026-05-01", "13", "Madrid")
        is None
    )
