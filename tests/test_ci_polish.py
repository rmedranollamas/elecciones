"""Regression tests for CI determinism, caching, non-clobbering writes, and observability."""

from __future__ import annotations

import json
import os
import re
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from elecciones.backtest import compute_backtest_inputs_sha256
from elecciones.cli import _backtest_cache_is_fresh, app
from elecciones.config import (
    DEFAULT_HYPERPARAMETERS,
    SIMULATION_SEED,
    atomic_write_bytes_if_changed,
    atomic_write_text_if_changed,
)
from elecciones.ingest.cross_check import parse_brujula_polls, reconcile_with_brujula
from elecciones.ingest.wikipedia import (
    _write_national_polls_csv,
    _write_regional_polls_csv,
    is_cis_third_party_reestimation,
    normalize_pollster_key,
)
from elecciones.models.covariance import build_stage1_log_factor
from elecciones.models.kernel_aggregator import (
    aggregate_kernel,
    load_effective_national_2026_polls,
)
from elecciones.models.pollster_ratings import save_pollster_ratings
from elecciones.models.provincial import project_2026_provinces
from elecciones.schemas import (
    BacktestSummary,
    ModelBacktestMetrics,
    PollRecord,
    PollsterRatingRecord,
    RegionalPollRecord,
    TierCalibrationBucket,
)


def _make_sample_backtest_summary(
    *,
    inputs_sha256: str | None,
    n_sims_per_race: int = 250,
    horizons: list[int] | None = None,
    seed: int = SIMULATION_SEED,
) -> BacktestSummary:
    metrics = ModelBacktestMetrics(
        brier_score=0.02,
        log_score=0.06,
        vote_mae_national=1.0,
        vote_mae_provincial=2.5,
        seat_mae_provincial=0.4,
        seat_mae_national=3.0,
        coverage_80_provincial_seats=0.95,
        coverage_95_provincial_seats=0.98,
        coverage_80_national_seats=0.85,
        coverage_95_national_seats=0.92,
        coverage_80_provincial_votes=0.68,
        coverage_95_provincial_votes=0.80,
        coverage_80_national_votes=0.80,
        coverage_95_national_votes=0.94,
    )
    cal_params: dict[str, Any] = {
        "n_sims_per_race": n_sims_per_race,
        "horizons": horizons if horizons is not None else [15, 6, 1],
        "seed": seed,
    }
    if inputs_sha256 is not None:
        cal_params["inputs_sha256"] = inputs_sha256
    return BacktestSummary(
        elections=("2023-07",),
        total_constituency_races=52,
        total_seats=350,
        horizons={"T-15d": {"ensemble": metrics.to_dict()}},
        models={"ensemble": metrics},
        tier_calibration={"seguro": TierCalibrationBucket(total=10, hits=9, hit_rate=0.9)},
        calibrated_parameters=cal_params,
        per_election={},
    )


def test_atomic_write_if_changed_preserves_mtime_and_csv_writers(tmp_path: Path) -> None:
    bin_path = tmp_path / "snap.bin"
    assert atomic_write_bytes_if_changed(bin_path, b"alpha") is True
    stat_first = bin_path.stat()
    assert atomic_write_bytes_if_changed(bin_path, b"alpha") is False
    stat_second = bin_path.stat()
    assert stat_second.st_mtime_ns == stat_first.st_mtime_ns
    assert stat_second.st_ino == stat_first.st_ino
    assert atomic_write_bytes_if_changed(bin_path, b"beta") is True
    assert bin_path.read_bytes() == b"beta"

    txt_path = tmp_path / "snap.txt"
    assert atomic_write_text_if_changed(txt_path, "hola\n") is True
    assert atomic_write_text_if_changed(txt_path, "hola\n") is False
    assert atomic_write_text_if_changed(txt_path, "adios\n") is True

    nat_poll = PollRecord(
        election_id="2026-11",
        pollster="Sigma Dos",
        media="El Mundo",
        fieldwork_start=date(2026, 11, 1),
        fieldwork_end=date(2026, 11, 3),
        sample_size=1200,
        party_shares={"PP": 0.33, "PSOE": 0.28, "VOX": 0.14},
    )
    nat_csv = tmp_path / "nat.csv"
    _write_national_polls_csv([nat_poll], nat_csv)
    nat_stat1 = nat_csv.stat()
    _write_national_polls_csv([nat_poll], nat_csv)
    nat_stat2 = nat_csv.stat()
    assert nat_stat2.st_mtime_ns == nat_stat1.st_mtime_ns
    assert nat_stat2.st_ino == nat_stat1.st_ino

    reg_poll = RegionalPollRecord(
        scope_type="ccaa",
        scope_code="13",
        pollster="Sigma Dos",
        media="El Mundo",
        fieldwork_start=date(2026, 11, 1),
        fieldwork_end=date(2026, 11, 3),
        sample_size=1000,
        party_shares={"PP": 0.44, "PSOE": 0.22},
    )
    reg_csv = tmp_path / "reg.csv"
    _write_regional_polls_csv([reg_poll], reg_csv)
    reg_stat1 = reg_csv.stat()
    _write_regional_polls_csv([reg_poll], reg_csv)
    assert reg_csv.stat().st_mtime_ns == reg_stat1.st_mtime_ns

    rating = PollsterRatingRecord(
        pollster="Sigma Dos",
        n_elections=5,
        n_polls_2026=40,
        shrunk_mae=1.5,
        grade="A",
        grade_weight=1.0,
        herding_ratio=0.9,
        herding_penalty=1.0,
        delta_PP=0.3,
        delta_PSOE=-0.2,
        delta_VOX=0.1,
        delta_FA=-0.1,
        delta_PODEMOS=0.0,
    )
    ratings_csv = tmp_path / "pollster_ratings.csv"
    save_pollster_ratings([rating], ratings_csv)
    ratings_stat1 = ratings_csv.stat()
    save_pollster_ratings([rating], ratings_csv)
    assert ratings_csv.stat().st_mtime_ns == ratings_stat1.st_mtime_ns

    summary = _make_sample_backtest_summary(inputs_sha256="abc123")
    bt_json = tmp_path / "backtest_summary.json"
    summary.save_json(bt_json)
    bt_stat1 = bt_json.stat()
    summary.save_json(bt_json)
    assert bt_json.stat().st_mtime_ns == bt_stat1.st_mtime_ns


def test_cis_official_study_descriptors_vs_third_party(tmp_path: Path) -> None:
    official_labels = (
        "CIS",
        "CIS (barómetro)",
        "CIS (Barómetro mensual)",
        "CIS (preelectoral)",
        "CIS (pre-electoral)",
        "CIS (macroencuesta)",
        "CIS (postelectoral)",
        "CIS (flash)",
        "CIS (encuesta flash)",
    )
    for label in official_labels:
        assert is_cis_third_party_reestimation(label) is False
        assert normalize_pollster_key(label) == "CIS"

    third_party_labels = (
        "CIS (Opina 360)",
        "CIS (SocioMétrica)",
        "CIS (40dB.)",
    )
    for label in third_party_labels:
        assert is_cis_third_party_reestimation(label) is True
        assert normalize_pollster_key(label) == label

    js_path = tmp_path / "brujula.js"
    payload = {
        "encuestas": {
            "encuestas": [
                {
                    "casa": "CIS (barómetro)",
                    "medio": "",
                    "campo_ini": "2026-11-01",
                    "campo_fin": "2026-11-04",
                    "n": 4000,
                    "pct": {"PP": 31.0, "PSOE": 32.0, "VOX": 13.0},
                },
                {
                    "casa": "CIS (preelectoral)",
                    "medio": "",
                    "campo_ini": "2026-11-06",
                    "campo_fin": "2026-11-09",
                    "n": 5000,
                    "pct": {"PP": 31.5, "PSOE": 31.5, "VOX": 13.5},
                },
                {
                    "casa": "CIS (Opina 360)",
                    "medio": "Telecinco",
                    "campo_ini": "2026-11-10",
                    "campo_fin": "2026-11-12",
                    "n": 1200,
                    "pct": {"PP": 33.0, "PSOE": 28.0, "VOX": 14.0},
                },
            ]
        }
    }
    js_path.write_text(f"window.__DATA__ = {json.dumps(payload)};", encoding="utf-8")
    parsed = parse_brujula_polls(js_path)
    assert len(parsed) == 3

    by_end = {rec.fieldwork_end: rec for rec in parsed}
    assert by_end[date(2026, 11, 4)].pollster == "CIS"
    assert by_end[date(2026, 11, 4)].is_cis is True
    assert by_end[date(2026, 11, 9)].pollster == "CIS"
    assert by_end[date(2026, 11, 9)].is_cis is True
    assert by_end[date(2026, 11, 12)].pollster == "CIS (Opina 360)"
    assert by_end[date(2026, 11, 12)].is_cis is False

    wiki_opina = PollRecord(
        election_id="2026-11",
        pollster="CIS (Opina 360)",
        media="Telecinco",
        fieldwork_start=date(2026, 11, 10),
        fieldwork_end=date(2026, 11, 12),
        sample_size=1200,
        is_cis=False,
        party_shares={"PP": 0.33, "PSOE": 0.28, "VOX": 0.14},
    )
    report = reconcile_with_brujula([wiki_opina], parsed)
    assert report["brujula_total"] == 1
    assert report["matched_polls"] == 1
    assert report["unmatched_in_wikipedia"] == []


def test_backtest_cache_content_addressed_and_mtime_fallback(tmp_path: Path) -> None:
    polls_dir = tmp_path / "polls"
    elections_dir = tmp_path / "elections"
    metadata_dir = tmp_path / "metadata"
    outputs_dir = tmp_path / "outputs"
    for d in (polls_dir, elections_dir, metadata_dir, outputs_dir):
        d.mkdir(parents=True, exist_ok=True)

    nat_hist = polls_dir / "national_2015_2023.csv"
    nat_2026 = polls_dir / "national_2026.csv"
    const_json = metadata_dir / "constituencies_2026.json"
    c23_csv = elections_dir / "congress_2023_07.csv"
    nat_hist.write_text("header\nrow1\n", encoding="utf-8")
    nat_2026.write_text("header\nrow1\n", encoding="utf-8")
    const_json.write_text('{"constituencies": []}\n', encoding="utf-8")
    c23_csv.write_text("cpro,party,votes\n", encoding="utf-8")

    sha = compute_backtest_inputs_sha256(
        polls_dir=polls_dir,
        elections_dir=elections_dir,
        metadata_dir=metadata_dir,
        hyperparams=DEFAULT_HYPERPARAMETERS,
        horizons=(15, 6, 1),
        seed=SIMULATION_SEED,
    )
    bt_path = outputs_dir / "backtest_summary.json"
    _make_sample_backtest_summary(inputs_sha256=sha, n_sims_per_race=250).save_json(bt_path)

    # Simulate fresh git checkout where input CSV mtime is newer than backtest_summary.json.
    bt_mtime = bt_path.stat().st_mtime
    os.utime(nat_hist, (bt_mtime + 120.0, bt_mtime + 120.0))
    os.utime(nat_2026, (bt_mtime + 120.0, bt_mtime + 120.0))
    os.utime(c23_csv, (bt_mtime + 120.0, bt_mtime + 120.0))
    assert _backtest_cache_is_fresh(
        bt_path,
        elections_dir=elections_dir,
        polls_dir=polls_dir,
        metadata_dir=metadata_dir,
        min_n_sims=40,
        seed=SIMULATION_SEED,
    )
    assert _backtest_cache_is_fresh(
        bt_path,
        elections_dir=elections_dir,
        polls_dir=polls_dir,
        metadata_dir=metadata_dir,
        min_n_sims=250,
        seed=SIMULATION_SEED,
    )
    # Higher sim count, alternate horizons, or alternate seed must invalidate cache.
    assert not _backtest_cache_is_fresh(
        bt_path,
        elections_dir=elections_dir,
        polls_dir=polls_dir,
        metadata_dir=metadata_dir,
        min_n_sims=500,
        seed=SIMULATION_SEED,
    )
    assert not _backtest_cache_is_fresh(
        bt_path,
        elections_dir=elections_dir,
        polls_dir=polls_dir,
        metadata_dir=metadata_dir,
        min_n_sims=40,
        horizons=(15, 6),
        seed=SIMULATION_SEED,
    )
    assert not _backtest_cache_is_fresh(
        bt_path,
        elections_dir=elections_dir,
        polls_dir=polls_dir,
        metadata_dir=metadata_dir,
        min_n_sims=40,
        seed=SIMULATION_SEED + 1,
    )

    # Mutating any hashed input file must invalidate even with older mtime.
    for target, updated in (
        (nat_hist, "header\nrow1_changed\n"),
        (nat_2026, "header\nrow2_changed\n"),
        (const_json, '{"constituencies": [1]}\n'),
        (c23_csv, "cpro,party,votes\n28,PP,100\n"),
    ):
        orig = target.read_text(encoding="utf-8")
        target.write_text(updated, encoding="utf-8")
        os.utime(target, (bt_mtime - 60.0, bt_mtime - 60.0))
        assert not _backtest_cache_is_fresh(
            bt_path,
            elections_dir=elections_dir,
            polls_dir=polls_dir,
            metadata_dir=metadata_dir,
            min_n_sims=40,
            seed=SIMULATION_SEED,
        )
        target.write_text(orig, encoding="utf-8")

    # Legacy cache without inputs_sha256 falls back to mtime checking.
    _make_sample_backtest_summary(inputs_sha256=None, n_sims_per_race=250).save_json(bt_path)
    legacy_mtime = bt_path.stat().st_mtime
    for dep in (nat_hist, nat_2026, const_json, c23_csv):
        os.utime(dep, (legacy_mtime - 10.0, legacy_mtime - 10.0))
    assert _backtest_cache_is_fresh(
        bt_path,
        elections_dir=elections_dir,
        polls_dir=polls_dir,
        metadata_dir=metadata_dir,
    )
    os.utime(nat_2026, (legacy_mtime + 10.0, legacy_mtime + 10.0))
    assert not _backtest_cache_is_fresh(
        bt_path,
        elections_dir=elections_dir,
        polls_dir=polls_dir,
        metadata_dir=metadata_dir,
    )


def test_kernel_log_factor_degenerate_eigenspace_determinism() -> None:
    polls = load_effective_national_2026_polls()
    as_of = date(2026, 11, 20)
    s1 = aggregate_kernel(polls, as_of, target_election_date=date(2026, 11, 29))
    proj = project_2026_provinces(s1.mean_shares, as_of)

    f1 = build_stage1_log_factor(s1, proj, extra_days=9, rw_var_per_day=0.0014)
    f2 = build_stage1_log_factor(s1, proj, extra_days=9, rw_var_per_day=0.0014)
    assert np.array_equal(f1, f2)
    assert f1.shape == (len(proj.party_ids), len(proj.party_ids))
    assert np.all(np.isfinite(f1))

    # Orthogonal factor columns and strictly positive reconstructed diagonal variances.
    gram = f1.T @ f1
    offdiag = gram - np.diag(np.diag(gram))
    assert float(np.max(np.abs(offdiag))) < 1e-6
    reconstructed_diag = np.diag(f1 @ f1.T)
    assert np.all(reconstructed_diag > 0.0)


def test_cli_fetch_and_run_all_surface_brujula_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil

    from elecciones.config import get_data_dir, get_repo_root
    from elecciones.schemas import ForecastBundle

    iso_root = tmp_path / "repo"
    iso_root.mkdir()
    (iso_root / "pyproject.toml").symlink_to(get_repo_root() / "pyproject.toml")
    shutil.copytree(
        get_data_dir(),
        iso_root / "data",
        ignore=shutil.ignore_patterns("raw_cache"),
    )

    polls_dir = iso_root / "data" / "polls"
    elections_dir = iso_root / "data" / "elections"
    metadata_dir = iso_root / "data" / "metadata"
    outputs_dir = iso_root / "data" / "outputs"
    sha = compute_backtest_inputs_sha256(
        polls_dir=polls_dir,
        elections_dir=elections_dir,
        metadata_dir=metadata_dir,
        hyperparams=DEFAULT_HYPERPARAMETERS,
        horizons=(15, 6, 1),
        seed=SIMULATION_SEED,
    )
    bt_out = outputs_dir / "backtest_summary.json"
    _make_sample_backtest_summary(inputs_sha256=sha, n_sims_per_race=250).save_json(bt_out)
    bt_stat_before = bt_out.stat()

    monkeypatch.setenv("ELECCIONES_REPO_ROOT", str(iso_root))
    runner = CliRunner()

    ansi_re = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

    # 1. Real `fetch --offline --cycle 2026-11` surfaces real Brújula cache miss warning
    fetch_res = runner.invoke(app, ["fetch", "--offline", "--cycle", "2026-11"])
    assert fetch_res.exit_code == 0, fetch_res.output
    norm_fetch = " ".join(ansi_re.sub("", fetch_res.output).replace("│", " ").split())
    assert "Missing cached Brújula 29N JS file" in norm_fetch

    # 2. Real `run-all --offline --cycle 2026-11` reuses cached backtest & surfaces Brújula warning
    run_29n_res = runner.invoke(
        app,
        [
            "run-all",
            "--offline",
            "--cycle",
            "2026-11",
            "--now",
            "2026-11-23T12:00:00+01:00",
            "--n-sims",
            "200",
            "--backtest-sims",
            "40",
        ],
    )
    assert run_29n_res.exit_code == 0, run_29n_res.output
    norm_29n = " ".join(ansi_re.sub("", run_29n_res.output).split())
    assert "Missing cached Brújula 29N JS file" in norm_29n
    assert "Reusing cached LOOCV calibration" in norm_29n
    assert bt_out.stat().st_mtime_ns == bt_stat_before.st_mtime_ns
    assert bt_out.stat().st_ino == bt_stat_before.st_ino

    # 3. Real `run-all --offline --cycle next` reuses cached backtest & writes valid tracker outputs
    from elecciones.ingest.cross_check import apply_manual_poll_overlay, load_manual_overlays
    from elecciones.ingest.wikipedia import load_national_polls

    base_tracker_polls = load_national_polls(polls_dir / "national_tracker.csv")
    manual_next_csv = polls_dir / "manual_polls_next.csv"
    overlays_next = load_manual_overlays(manual_next_csv) if manual_next_csv.is_file() else []
    expected_tracker = len(
        apply_manual_poll_overlay(base_tracker_polls, overlays_next)
        if overlays_next
        else base_tracker_polls
    )

    run_next_res = runner.invoke(
        app,
        ["run-all", "--offline", "--cycle", "next", "--n-sims", "200", "--backtest-sims", "40"],
    )
    assert run_next_res.exit_code == 0, run_next_res.output
    norm_next = " ".join(ansi_re.sub("", run_next_res.output).split())
    assert f"Next tracker: {expected_tracker}" in norm_next
    assert "Reusing cached LOOCV calibration" in norm_next
    assert "Pipeline complete" in norm_next
    assert bt_out.stat().st_mtime_ns == bt_stat_before.st_mtime_ns
    assert bt_out.stat().st_ino == bt_stat_before.st_ino

    tracker_bundle = ForecastBundle.load_json(outputs_dir / "forecast_tracker.json")
    assert tracker_bundle.metadata.cycle_id == "next"
    assert tracker_bundle.metadata.tracker_mode is True
    assert len(tracker_bundle.constituencies) == 52
    assert sum(c.seats_2026 for c in tracker_bundle.constituencies) == 350

    html_path = iso_root / "docs" / "index.html"
    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")
    assert '<script id="elecciones-data" type="application/json">' in html_text



def test_stream_download_bytes_retries_transient_5xx_not_404() -> None:
    import httpx

    from elecciones.config import make_http_client, stream_download_bytes

    attempts_503 = 0
    attempts_404 = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts_503, attempts_404
        if req.url.path == "/flaky":
            attempts_503 += 1
            if attempts_503 < 3:
                return httpx.Response(503, text="Service Unavailable")
            return httpx.Response(200, content=b"recovered")
        if req.url.path == "/missing":
            attempts_404 += 1
            return httpx.Response(404, text="Not Found")
        return httpx.Response(500)

    with make_http_client(transport=httpx.MockTransport(_handler)) as client:
        data = stream_download_bytes(
            client,
            "https://www.boe.es/flaky",
            max_retries=2,
            retry_backoff=0.0,
        )
        assert data == b"recovered"
        assert attempts_503 == 3

        with pytest.raises(httpx.HTTPStatusError):
            stream_download_bytes(
                client,
                "https://www.boe.es/missing",
                max_retries=2,
                retry_backoff=0.0,
            )
        assert attempts_404 == 1


def test_rtve_static_mapa_slugs_bypass_index_503_and_fetch_all_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil

    import httpx

    from elecciones.config import (
        get_elections_dir,
        get_metadata_dir,
        get_polls_dir,
    )
    from elecciones.ingest import fetch_all
    from elecciones.ingest.elections import (
        _RTVE_CCAA_SLUGS,
        PROVINCE_SPECS,
        build_congress_2026_from_rtve,
    )

    zonas: list[dict[str, Any]] = []
    part_payloads: dict[str, dict[str, Any]] = {}
    for cpro, name, _short, codauto, _s15, _s16, _s19, _s23, _r, _c in PROVINCE_SPECS:
        # Map official INE codauto (01..19) onto RTVE id_autonomia (see _RTVE_CCAA_SLUGS).
        aid_map = {
            "01": 1,
            "02": 2,
            "03": 3,
            "04": 4,
            "05": 5,
            "06": 6,
            "07": 8,
            "08": 7,
            "09": 9,
            "10": 17,
            "11": 10,
            "12": 11,
            "13": 12,
            "14": 15,
            "15": 13,
            "16": 14,
            "17": 16,
            "18": 18,
            "19": 19,
        }
        aid = aid_map[codauto]
        norm = f"prov-{cpro}"
        is_cm = cpro in ("51", "52")
        zonas.append(
            {
                "id_autonomia": aid,
                "id_provincia": int(cpro),
                "nombre": name,
                "nNormalizado": norm,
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
        part_payloads[f"{_RTVE_CCAA_SLUGS[aid]}/{norm}"] = {
            "nombre": name,
            "escrutado_absoluto": 50_000 if is_cm else 120_000,
            "participacion_absoluto": 21_000 if is_cm else 82_000,
            "nulos_absoluto": 500 if is_cm else 1_000,
            "en_blanco_absoluto": 500 if is_cm else 1_000,
        }

    index_calls = 0

    def _rtve_cdn_only_handler(req: httpx.Request) -> httpx.Response:
        nonlocal index_calls
        path = req.url.path
        if path.endswith("/generales/2026/congreso/"):
            index_calls += 1
            return httpx.Response(503, text="SSR origin down")
        if path.endswith("/2026-mapa.json"):
            return httpx.Response(
                200,
                content=json.dumps({"mapa": {"zonas": [*zonas, {"id_provincia": 99}]}}).encode(),
            )
        for slug, payload in part_payloads.items():
            ccaa, prov = slug.split("/", 1)
            if path.endswith(f"/{ccaa}/{prov}/2026-participacion-{ccaa}-{prov}.json"):
                return httpx.Response(200, content=json.dumps(payload).encode())
        return httpx.Response(404, content=b"missing")

    out = build_congress_2026_from_rtve(
        offline=False,
        refresh=True,
        raw_cache_dir=tmp_path / "raw",
        elections_dir=tmp_path / "elec",
        write_file=True,
        transport=httpx.MockTransport(_rtve_cdn_only_handler),
    )
    assert len(out) == 52
    assert index_calls == 0

    # When RTVE fails completely, fetch_all falls back to committed congress_2026_11.csv.
    repo_root = tmp_path / "repo"
    shutil.copytree(get_metadata_dir(), repo_root / "data" / "metadata")
    shutil.copytree(get_elections_dir(), repo_root / "data" / "elections")
    shutil.copytree(get_polls_dir(), repo_root / "data" / "polls")
    (repo_root / "data" / "raw_cache" / "wiki_html").mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("ELECCIONES_REPO_ROOT", str(repo_root))
    requested_hosts: list[str] = []

    def _outage_handler(req: httpx.Request) -> httpx.Response:
        requested_hosts.append(req.url.host or "")
        if req.url.host == "resultados-elecciones.rtve.es":
            return httpx.Response(503, text="RTVE outage")
        if req.url.host == "en.wikipedia.org":
            return httpx.Response(
                200,
                content=json.dumps(
                    {
                        "parse": {
                            "title": "Opinion polling for the 2026 Spanish general election",
                            "text": "<html><body></body></html>",
                        }
                    }
                ).encode(),
            )
        if req.url.host == "brujula29n.com":
            return httpx.Response(503, text="Brujula unavailable")
        return httpx.Response(404, text="unexpected host")

    summary = fetch_all(
        offline=False,
        refresh_live=True,
        now="2026-12-06T12:00:00+01:00",
        transport=httpx.MockTransport(_outage_handler),
    )
    assert "resultados-elecciones.rtve.es" in requested_hosts
    assert summary["elections"]["congress_2026-11"] == 52
    assert "503" in summary["rtve_2026_warning"]
    assert "warning" in summary["brujula_reconciliation"]
    assert (repo_root / "data" / "polls" / "national_tracker.csv").is_file()
    assert (repo_root / "data" / "polls" / "regional_tracker.csv").is_file()
    assert (repo_root / "data" / "elections" / "congress_2026_11.csv").is_file()
