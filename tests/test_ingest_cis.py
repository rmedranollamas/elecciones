"""Behavioral tests for CIS #3584 scraping, ZIP safety, IPF de-biasing, and CSV/JSON validation."""

from __future__ import annotations

import json
import zipfile
from datetime import date
from pathlib import Path

import httpx
import openpyxl
import pytest

from elecciones.config import get_elections_dir, get_metadata_dir
from elecciones.ingest.cis import (
    CIS_AVANCE_INDEX_URL,
    CIS_FALLBACK_XLSX_URL,
    _cis_float,
    _find_cis_question_block,
    _is_safe_cis_download_url,
    _norm_cis_label,
    build_cis_3584_and_transfers,
    compute_non_cis_national_consensus,
    debias_cis_provincial_ipf,
    ensure_cis_3584_xlsx,
    load_cis_3584_provincial,
    load_coalition_transfers,
    parse_cis_3584_headline,
    parse_cis_3584_provincial,
    parse_cis_3584_rv_eg23,
    parse_cis_3584_weights,
    validate_xlsx_archive,
)
from elecciones.ingest.elections import PROVINCE_SPECS
from elecciones.schemas import (
    SchemaValidationError,
    load_constituencies_catalog,
    load_parties_catalog,
)


def _build_full_cis_workbook(path: Path) -> Path:
    wb = openpyxl.Workbook()
    ws_pond = wb.active
    assert ws_pond is not None
    ws_pond.title = "Tabla ponderaciones"
    ws_pond.append(["Código", "Provincia", "Diseñada", "Realizada", "Ponderación", "Error %"])
    for cpro, name, *_rest in PROVINCE_SPECS:
        ws_pond.append([int(cpro), name, 200, 180, 1.0, 3.5])
    ws_pond.append(["Cuadro 2", "Distribución por CCAA"])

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
        ("No contesta", 15.0, float("nan")),
    ):
        ws_est.append([lbl, v_dir, "", v_est])

    def _populate(title: str, header_hint: str, *, include_total: bool) -> None:
        ws = wb.create_sheet(title)
        ws.append([header_hint])
        col_headers: list[str] = (
            [
                "TOTAL",
                "PP",
                "PSOE",
                "UPN",
                "Sumar",
                "VOX",
                "ERC",
                "Junts",
                "EH Bildu",
                "PNV",
                "NS/NC",
            ]
            if include_total
            else [name for _cpro, name, *_ in PROVINCE_SPECS]
        )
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


def test_ensure_cis_3584_xlsx_scraping_safe_url_and_fallback(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing cached CIS"):
        ensure_cis_3584_xlsx(offline=True, raw_cache_dir=tmp_path / "empty")

    assert _is_safe_cis_download_url("https://www.cis.es:badport/x") is False
    assert _is_safe_cis_download_url("http://www.cis.es/3584_multi.xlsx") is False
    assert _is_safe_cis_download_url("https://evil.example/3584_multi.xlsx") is False

    sample_xlsx = _build_full_cis_workbook(tmp_path / "source.xlsx")
    xlsx_bytes = sample_xlsx.read_bytes()

    # 1. Valid scraped link on www.cis.es is selected
    scraped_url = "https://www.cis.es/documents/d/cis/estudio_3584_multi.xlsx"
    seen: list[str] = []

    def _scrape_ok(req: httpx.Request) -> httpx.Response:
        seen.append(str(req.url))
        if str(req.url) == CIS_AVANCE_INDEX_URL:
            return httpx.Response(
                200,
                text='<a href="/documents/d/cis/estudio_3584_multi.xlsx">3584</a>',
            )
        if str(req.url) == scraped_url:
            return httpx.Response(200, content=xlsx_bytes)
        return httpx.Response(404, content=b"missing")

    cache1 = tmp_path / "cache1"
    out1 = ensure_cis_3584_xlsx(
        offline=False, raw_cache_dir=cache1, transport=httpx.MockTransport(_scrape_ok)
    )
    assert out1 == cache1 / "cis_3584_multi_A.xlsx"
    assert out1.read_bytes() == xlsx_bytes
    assert seen == [CIS_AVANCE_INDEX_URL, scraped_url]

    # 2. Unsafe external URL is rejected and fallback URL is used instead
    seen_fb: list[str] = []

    def _unsafe_link_fallback(req: httpx.Request) -> httpx.Response:
        seen_fb.append(str(req.url))
        if str(req.url) == CIS_AVANCE_INDEX_URL:
            return httpx.Response(
                200,
                text='<a href="https://evil.example/3584_multi.xlsx">bad</a>',
            )
        if str(req.url) == CIS_FALLBACK_XLSX_URL:
            return httpx.Response(200, content=xlsx_bytes)
        return httpx.Response(404, content=b"missing")

    cache2 = tmp_path / "cache2"
    out2 = ensure_cis_3584_xlsx(
        offline=False,
        raw_cache_dir=cache2,
        transport=httpx.MockTransport(_unsafe_link_fallback),
    )
    assert out2.read_bytes() == xlsx_bytes
    assert seen_fb == [CIS_AVANCE_INDEX_URL, CIS_FALLBACK_XLSX_URL]

    # 3. Index HTTP error falls back cleanly to CIS_FALLBACK_XLSX_URL
    def _index_err_fallback(req: httpx.Request) -> httpx.Response:
        if str(req.url) == CIS_AVANCE_INDEX_URL:
            return httpx.Response(503, content=b"down")
        if str(req.url) == CIS_FALLBACK_XLSX_URL:
            return httpx.Response(200, content=xlsx_bytes)
        return httpx.Response(404, content=b"missing")

    cache3 = tmp_path / "cache3"
    out3 = ensure_cis_3584_xlsx(
        offline=False,
        raw_cache_dir=cache3,
        transport=httpx.MockTransport(_index_err_fallback),
    )
    assert out3.read_bytes() == xlsx_bytes


def test_validate_xlsx_archive_symlink_corrupt_and_total_ratio(tmp_path: Path) -> None:
    bad_zip = tmp_path / "corrupt.xlsx"
    bad_zip.write_bytes(b"not a zip archive")
    with pytest.raises(SchemaValidationError, match="Invalid XLSX/ZIP"):
        validate_xlsx_archive(bad_zip)

    # Symlink member inside zip
    sym_zip = tmp_path / "symlink_member.xlsx"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zi = zipfile.ZipInfo("xl/link.xml")
        zi.external_attr = 0o120777 << 16
        zf.writestr(zi, b"/etc/passwd")
    with pytest.raises(SchemaValidationError, match="symlink member"):
        validate_xlsx_archive(sym_zip)

    # Multiple sub-1MB members summing > 1MB with total compression ratio > 100:1
    total_ratio_zip = tmp_path / "total_ratio.xlsx"
    with zipfile.ZipFile(total_ratio_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i in range(4):
            zf.writestr(f"xl/chunk_{i}.xml", b"0" * 400_000)
    with pytest.raises(SchemaValidationError, match="total compression ratio"):
        validate_xlsx_archive(total_ratio_zip)


def test_cis_workbook_parsers_consensus_ipf_and_edge_errors(tmp_path: Path) -> None:
    assert _norm_cis_label("  Frente  Amplio ") == "frente amplio"
    assert _cis_float(None) == 0.0
    assert _cis_float("12,5") == pytest.approx(12.5)
    assert _cis_float("—") == 0.0
    assert _cis_float(float("nan")) == 0.0

    xlsx_path = _build_full_cis_workbook(tmp_path / "cis_3584_multi_A.xlsx")
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    weights = parse_cis_3584_weights(wb)
    assert len(weights) == 52
    hl = parse_cis_3584_headline(wb)
    assert hl["estimacion_valid_pct"]["PP"] == pytest.approx(33.0)
    assert "EXCLUDE" not in hl["estimacion_valid_pct"]

    parties = load_parties_catalog()
    consts = load_constituencies_catalog()
    prov = parse_cis_3584_provincial(wb, parties)
    assert len(prov) == 52
    rv = parse_cis_3584_rv_eg23(wb)
    assert rv["normalized_transitions"]["NS/NC"]["PP"] > 0.0

    from elecciones.schemas import PollRecord

    # Consensus with FA_FV split (0.78 FA / 0.22 COMPROMIS_FV) and expired-window fallback
    old_poll = PollRecord(
        election_id="2026-11",
        pollster="Sigma Dos",
        media="El Mundo",
        fieldwork_start=date(2026, 6, 1),
        fieldwork_end=date(2026, 6, 1),
        pub_date=date(2026, 6, 1),
        sample_size=1200,
        turnout=None,
        is_cis=False,
        party_shares={"PP": 0.35, "PSOE": 0.28, "VOX": 0.14},
    )
    old_poll_fa_fv = PollRecord(
        election_id="2026-11",
        pollster="40dB",
        media="Prisa",
        fieldwork_start=date(2026, 6, 2),
        fieldwork_end=date(2026, 6, 2),
        pub_date=date(2026, 6, 2),
        sample_size=1200,
        turnout=None,
        is_cis=False,
        party_shares={"PP": 0.33, "PSOE": 0.29, "VOX": 0.14, "FA_FV": 0.10},
    )
    cons = compute_non_cis_national_consensus(
        [old_poll, old_poll_fa_fv],
        parties,
        as_of=date(2026, 11, 23),
        window_days=30,
    )
    assert cons["FA"] == pytest.approx(0.078)
    assert cons["COMPROMIS_FV"] == pytest.approx(0.022)

    debias_map, achieved = debias_cis_provincial_ipf(prov, consts, parties, cons)
    assert len(debias_map) == 52
    assert abs(achieved["PP"] - cons["PP"]) < 1e-4

    # Zero initial row sum error in debias_cis_provincial_ipf
    bad_prov = {c: dict(v) for c, v in prov.items()}
    bad_prov["28"] = {"weighted_n": 100.0, "raw_shares": {}}
    with pytest.raises(SchemaValidationError, match="Zero initial row sum"):
        debias_cis_provincial_ipf(bad_prov, consts, parties, cons)

    # _find_cis_question_block fallback at row > 300 without "Pregunta 5aR"
    wb_fb = openpyxl.Workbook()
    ws_fb = wb_fb.active
    assert ws_fb is not None
    for _ in range(305):
        ws_fb.append([])
    ws_fb.append(["", "TOTAL", "PP", "PSOE", "C1", "C2", "C3", "C4", "C5", "C6", "C7"])
    ws_fb.append(["PP", *([30.0] * 10)])
    ws_fb.append(["(N)", *([100] * 10)])
    cols, p_rows, n_vals = _find_cis_question_block(ws_fb, "TOTAL")
    assert cols[:3] == ["TOTAL", "PP", "PSOE"]
    assert len(p_rows) == 1 and n_vals[0] == 100.0

    # Validation errors on malformed CIS sheets
    bad_wb = openpyxl.Workbook()
    ws_p = bad_wb.active
    assert ws_p is not None
    ws_p.title = "Tabla ponderaciones"
    ws_p.append(["Código", "Provincia"])
    ws_p.append([28, "Madrid"])
    with pytest.raises(SchemaValidationError, match="!= 52"):
        parse_cis_3584_weights(bad_wb)

    ws_e = bad_wb.create_sheet("Estimación de Voto")
    for _ in range(8):
        ws_e.append(["", "", "", ""])
    ws_e.append(["VOX", 10.0, "", 12.0])
    with pytest.raises(SchemaValidationError, match="missing PP/PSOE"):
        parse_cis_3584_headline(bad_wb)

    ws_pr = bad_wb.create_sheet("Provincia")
    ws_pr.append(["Pregunta 5aR"])
    ws_pr.append(["", *([f"Col{i}" for i in range(12)])])
    ws_pr.append(["PP", *([10.0] * 12)])
    ws_pr.append(["(N)", *([100] * 12)])
    with pytest.raises(SchemaValidationError, match="Expected 52 province columns"):
        parse_cis_3584_provincial(bad_wb, parties)


def test_build_cis_3584_offline_fallback_and_missing_ep_csv(tmp_path: Path) -> None:
    meta_dir = tmp_path / "metadata"
    meta_dir.mkdir()
    (meta_dir / "constituencies_2026.json").write_text(
        (get_metadata_dir() / "constituencies_2026.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (meta_dir / "parties_2026.json").write_text(
        (get_metadata_dir() / "parties_2026.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    polls_dir = tmp_path / "polls"
    polls_dir.mkdir()
    cache_dir = tmp_path / "raw_cache"
    cache_dir.mkdir()
    _build_full_cis_workbook(cache_dir / "cis_3584_multi_A.xlsx")

    # Empty elections_dir (missing europarl_2024_06.csv) and missing national_2026.csv
    rows, transfers = build_cis_3584_and_transfers(
        offline=True,
        raw_cache_dir=cache_dir,
        polls_dir=polls_dir,
        metadata_dir=meta_dir,
        elections_dir=tmp_path / "empty_elec",
        national_2026_polls=None,
        write_files=True,
    )
    assert len(rows) == 52
    assert transfers["salf_2024_ep_anchor"]["national_2024_ep_share"] == 0.0

    # Offline refresh_static=True falls back to existing CSV+JSON if XLSX missing
    (cache_dir / "cis_3584_multi_A.xlsx").unlink()
    rows_fb, tr_fb = build_cis_3584_and_transfers(
        offline=True,
        refresh_static=True,
        raw_cache_dir=cache_dir,
        polls_dir=polls_dir,
        metadata_dir=meta_dir,
        elections_dir=get_elections_dir(),
        write_files=False,
    )
    assert len(rows_fb) == 52
    assert tr_fb["cis_study"]["study_id"] == "3584"


def test_load_cis_3584_and_transfers_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing CIS provincial CSV"):
        load_cis_3584_provincial(tmp_path / "missing.csv")
    with pytest.raises(FileNotFoundError, match="Missing coalition transfers JSON"):
        load_coalition_transfers(tmp_path / "missing.json")

    # Missing 'cpro' column
    no_cpro = tmp_path / "no_cpro.csv"
    no_cpro.write_text("constituency\nMadrid\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Missing 'cpro'"):
        load_cis_3584_provincial(no_cpro)

    # Row count != 52
    one_row = tmp_path / "one_row.csv"
    one_row.write_text(
        "cpro,constituency,codauto,n_designed,n_realized,pond_weight,weighted_n,raw_PP,debias_PP\n"
        "28,Madrid,13,200,180,1.0,200.0,1.0,1.0\n",
        encoding="utf-8",
    )
    with pytest.raises(SchemaValidationError, match="Expected 52 rows"):
        load_cis_3584_provincial(one_row)

    # Negative sample count, non-float share, sum != 1
    bad_float = tmp_path / "bad_float.csv"
    bad_float.write_text(
        "cpro,constituency,codauto,n_designed,n_realized,pond_weight,weighted_n,raw_PP,debias_PP\n"
        "28,Madrid,13,200,180,1.0,200.0,abc,1.0\n",
        encoding="utf-8",
    )
    with pytest.raises(SchemaValidationError, match="Invalid CIS raw_PP"):
        load_cis_3584_provincial(bad_float)

    bad_sum = tmp_path / "bad_sum.csv"
    bad_sum.write_text(
        "cpro,constituency,codauto,n_designed,n_realized,pond_weight,weighted_n,raw_PP,debias_PP\n"
        "28,Madrid,13,200,180,1.0,200.0,0.5,1.0\n",
        encoding="utf-8",
    )
    with pytest.raises(SchemaValidationError, match="raw_shares sum != 1"):
        load_cis_3584_provincial(bad_sum)

    neg_cnt = tmp_path / "neg_cnt.csv"
    neg_cnt.write_text(
        "cpro,constituency,codauto,n_designed,n_realized,pond_weight,weighted_n,raw_PP,debias_PP\n"
        "28,Madrid,13,-1,180,1.0,200.0,1.0,1.0\n",
        encoding="utf-8",
    )
    with pytest.raises(SchemaValidationError, match="Negative CIS sample count"):
        load_cis_3584_provincial(neg_cnt)

    # Coalition transfers JSON validation errors
    nan_json = tmp_path / "nan.json"
    nan_json.write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Non-finite JSON"):
        load_coalition_transfers(nan_json)

    corrupt_json = tmp_path / "corrupt.json"
    corrupt_json.write_text("{bad", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Invalid coalition transfers JSON"):
        load_coalition_transfers(corrupt_json)

    list_json = tmp_path / "list.json"
    list_json.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Expected JSON object"):
        load_coalition_transfers(list_json)


def test_cis_secondary_workbook_fallbacks_zero_ipf_and_extra_csv_errors(tmp_path: Path) -> None:
    from elecciones.schemas import ALL_CPROS, PartiesCatalog, PartySpec

    # 1. _find_cis_question_block: missing header within 15 rows, blank rows, missing (N)
    wb_hdr = openpyxl.Workbook()
    ws_hdr = wb_hdr.active
    assert ws_hdr is not None
    ws_hdr.append(["Pregunta 5aR"])
    ws_hdr.append(["", "OnlyOne"])
    with pytest.raises(SchemaValidationError, match="Could not locate column headers"):
        _find_cis_question_block(ws_hdr, "Provincia")

    wb_blank = openpyxl.Workbook()
    ws_blank = wb_blank.active
    assert ws_blank is not None
    ws_blank.append(["Pregunta 5aR"])
    ws_blank.append(["", *[f"C{i}" for i in range(12)]])
    ws_blank.append(["", *([""] * 12)])  # blank label before party_rows skipped
    ws_blank.append(["PP", *([30.0] * 12)])
    ws_blank.append(["", *([""] * 12)])  # blank label after party_rows breaks without (N)
    with pytest.raises(SchemaValidationError, match="Incomplete P5aR block"):
        _find_cis_question_block(ws_blank, "Provincia")

    # 2. parse_cis_3584_provincial: 52 cols with duplicate cpro -> missing cpro error
    wb_dup = openpyxl.Workbook()
    ws_dup = wb_dup.create_sheet("Provincia")
    ws_dup.append(["Pregunta 5aR"])
    dup_names = ["Madrid"] + [name for cpro, name, *_ in PROVINCE_SPECS if cpro != "01"]
    ws_dup.append(["", *dup_names])
    ws_dup.append(["PP", *([30.0] * 52)])
    ws_dup.append(["(N)", *([200] * 52)])
    parties = load_parties_catalog()
    with pytest.raises(SchemaValidationError, match="does not cover all 52 cpros"):
        parse_cis_3584_provincial(wb_dup, parties)

    # 3. parse_cis_3584_provincial with minimal custom catalog skips unmapped party ids (e.g. OTROS)
    # and raises zero-total share error if no party matches catalog
    wb_ok = openpyxl.load_workbook(
        _build_full_cis_workbook(tmp_path / "full_for_sub.xlsx"), data_only=True
    )
    sub_cat = PartiesCatalog(
        parties=(
            PartySpec(
                id="PP",
                name="Partido Popular",
                short_name="PP",
                color="#0055A7",
                national_group="PP",
                bloc="right",
                boe_mask_2026={c: 1 for c in ALL_CPROS},
            ),
        ),
        election_date="2026-11-29",
        boe_source="test",
    )
    sub_prov = parse_cis_3584_provincial(wb_ok, sub_cat)
    assert all(v["raw_shares"]["PP"] == pytest.approx(1.0) for v in sub_prov.values())

    # 4. parse_cis_3584_rv_eg23 origin with zero votes -> empty dict
    ws_rv = wb_ok["RV EG23"]
    # Build a minimal RV workbook with a zero-sum origin column
    wb_rv0 = openpyxl.Workbook()
    ws_rv0 = wb_rv0.create_sheet("RV EG23")
    ws_rv0.append(["Pregunta 5aR"])
    cols_rv = ["TOTAL", "PP", "PSOE", "C1", "C2", "C3", "C4", "C5", "C6", "ZERO_ORIG"]
    ws_rv0.append(["", *cols_rv])
    ws_rv0.append(["PP", *([25.0] * 9), 0.0])
    ws_rv0.append(["(N)", *([100] * 10)])
    rv0 = parse_cis_3584_rv_eg23(wb_rv0)
    assert rv0["normalized_transitions"]["ZERO_ORIG"] == {}
    _ = ws_rv

    # 5. debias_cis_provincial_ipf with max_iters=0 + zero-share party column
    consts = load_constituencies_catalog()
    prov_full = parse_cis_3584_provincial(wb_ok, parties)
    zero_raw = {c: dict(v) for c, v in prov_full.items()}
    deb0, ach0 = debias_cis_provincial_ipf(zero_raw, consts, parties, {}, max_iters=0)
    assert len(deb0) == 52 and ach0["PP"] > 0.0

    # 6. build_cis_3584_and_transfers loads national_2026.csv automatically & write_files=False
    meta_dir = tmp_path / "meta2"
    meta_dir.mkdir()
    (meta_dir / "constituencies_2026.json").write_text(
        (get_metadata_dir() / "constituencies_2026.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (meta_dir / "parties_2026.json").write_text(
        (get_metadata_dir() / "parties_2026.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    polls_dir = tmp_path / "polls2"
    polls_dir.mkdir()
    from elecciones.config import get_polls_dir

    (polls_dir / "national_2026.csv").write_text(
        (get_polls_dir() / "national_2026.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    cache_dir = tmp_path / "cache2"
    cache_dir.mkdir()
    _build_full_cis_workbook(cache_dir / "cis_3584_multi_A.xlsx")
    rows_nw, _tr_nw = build_cis_3584_and_transfers(
        offline=True,
        raw_cache_dir=cache_dir,
        polls_dir=polls_dir,
        metadata_dir=meta_dir,
        elections_dir=get_elections_dir(),
        national_2026_polls=None,
        write_files=False,
    )
    assert len(rows_nw) == 52
    assert not (polls_dir / "cis_3584_provincial.csv").exists()

    # 7. Additional load_cis_3584_provincial validation errors
    for bad_line, err_pat in (
        ("28,Madrid,13,200,180,1.0,200.0,1.5,1.0", "Invalid CIS raw_PP"),
        ("28,Madrid,13,200,180,1.0,200.0,1.0,bad", "Invalid CIS debias_PP"),
        ("28,Madrid,13,200,180,1.0,200.0,1.0,1.5", "Invalid CIS debias_PP"),
        ("28,Madrid,13,200,180,1.0,200.0,1.0,0.5", "debias_shares sum != 1"),
        ("28,Madrid,13,bad,180,1.0,200.0,1.0,1.0", "Invalid CIS numeric metadata"),
    ):
        p = tmp_path / "bad_cis_case.csv"
        p.write_text(
            "cpro,constituency,codauto,n_designed,n_realized,pond_weight,weighted_n,raw_PP,debias_PP\n"
            f"{bad_line}\n",
            encoding="utf-8",
        )
        with pytest.raises(SchemaValidationError, match=err_pat):
            load_cis_3584_provincial(p)
