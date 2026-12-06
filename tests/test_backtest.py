"""Deterministic unit & edge-case tests for ``elecciones.backtest.runner``."""

from __future__ import annotations

import csv
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from elecciones.backtest.runner import (
    _aggregate_metrics,
    _calibrate_ensemble_and_scales,
    _CaseCache,
    _prepare_model_pair,
    _score_simulated_projection,
    compute_backtest_inputs_sha256,
    run_backtest,
)
from elecciones.config import (
    DEFAULT_HYPERPARAMETERS,
    HISTORICAL_ELECTION_DATES,
    get_elections_dir,
    get_metadata_dir,
)
from elecciones.models.covariance import HierarchicalCovarianceConfig
from elecciones.models.kernel_aggregator import Stage1Result
from elecciones.models.provincial import Stage2DistrictResult, Stage2Projection
from elecciones.schemas import ConstituencyElectionResult, load_constituencies_catalog


def _tiny_2district_stage2(
    *,
    final_rows: list[list[float]],
    s1_means: dict[str, float],
    as_of: date = date(2023, 7, 17),
    election_id: str = "2023-07",
) -> tuple[Stage1Result, Stage2Projection]:
    parties = ("PP", "PSOE", "OTROS")
    cpros = ("28", "08")
    codautos = ("13", "09")
    blanks = np.array([0.01, 0.01], dtype=np.float64)
    final_mat = np.asarray(final_rows, dtype=np.float64)
    active_mask = np.array(
        [[True, True, False], [True, True, False]],
        dtype=bool,
    )
    seats_vec = np.array([3, 2], dtype=np.int32)
    city_vec = np.array([False, False], dtype=bool)
    turnout_w = np.array([0.5, 0.5], dtype=np.float64)
    censo_vec = np.array([100_000.0, 100_000.0], dtype=np.float64)
    turnout_mean_vec = np.array([0.70, 0.70], dtype=np.float64)

    districts = {}
    for idx, cpro in enumerate(cpros):
        d_shares = {p: float(final_mat[idx, j]) for j, p in enumerate(parties)}
        districts[cpro] = Stage2DistrictResult(
            cpro=cpro,
            name=f"Dist-{cpro}",
            codauto=codautos[idx],
            seats=int(seats_vec[idx]),
            censo=100_000,
            validos_prior=70_000,
            turnout_mean=0.70,
            turnout_weight=0.5,
            prior_shares=d_shares,
            pre_shrinkage_ipf_shares=d_shares,
            pre_shrinkage_blank_share=0.01,
            final_shares=d_shares,
            blank_share=0.01,
            cis_weight=0.0,
            regional_poll_weight=0.0,
        )

    s1 = Stage1Result(
        as_of_date=as_of,
        target_election_date=as_of,
        engine="kernel",
        parties=parties,
        mean_shares=dict(s1_means),
        blank_share=0.01,
        sd_shares={p: 0.0 for p in parties},
        cov_shares=np.zeros((3, 3), dtype=np.float64),
        house_effects={},
        reference_pollsters=(),
        n_polls_used=4,
        n_effective_polls=4.0,
        exclude_cis_headline=False,
    )
    s2 = Stage2Projection(
        as_of_date=as_of,
        election_id=election_id,
        party_ids=parties,
        cpros=cpros,
        codautos=codautos,
        districts=districts,
        stage1_targets=dict(s1_means),
        target_national=dict(s1_means),
        pre_shrinkage_national=dict(s1_means),
        post_shrinkage_national=dict(s1_means),
        ipf_max_marginal_err=0.0,
        active_mask=active_mask,
        turnout_weights=turnout_w,
        prior_matrix=final_mat.copy(),
        pre_shrinkage_matrix=final_mat.copy(),
        pre_shrinkage_blank=blanks,
        final_matrix=final_mat,
        final_blank=blanks,
        censo_vec=censo_vec,
        turnout_mean_vec=turnout_mean_vec,
        seats_vec=seats_vec,
        city_vec=city_vec,
    )
    return s1, s2


def test_score_simulated_projection_exact_hand_derived_metrics() -> None:
    # Deterministic zero-noise config so all draws equal final_matrix exactly:
    # Dist 28 (3 seats): [0.50, 0.49] -> D'Hondt predicts PP=2, PSOE=1; actual PP=1, PSOE=2
    # Dist 08 (2 seats): [0.30, 0.69] -> D'Hondt predicts PP=0, PSOE=2; actual PP=0, PSOE=2
    s1, s2 = _tiny_2district_stage2(
        final_rows=[[0.50, 0.49, 0.0], [0.30, 0.69, 0.0]],
        s1_means={"PP": 0.40, "PSOE": 0.59, "OTROS": 0.0},
    )
    actual_by_cpro = {
        "28": ConstituencyElectionResult(
            election_id="2023-07",
            cpro="28",
            constituency="Madrid",
            seats=3,
            censo=1000,
            votantes=1000,
            nulos=0,
            validos=1000,
            blancos=10,
            party_votes={"PP": 450, "PSOE": 540},
            party_seats={"PP": 1, "PSOE": 2},
        ),
        "08": ConstituencyElectionResult(
            election_id="2023-07",
            cpro="08",
            constituency="Barcelona",
            seats=2,
            censo=1000,
            votantes=1000,
            nulos=0,
            validos=1000,
            blancos=10,
            party_votes={"PP": 300, "PSOE": 690},
            party_seats={"PP": 0, "PSOE": 2},
        ),
    }
    zero_cov = HierarchicalCovarianceConfig(
        student_t_df=100.0,
        nat_scale=0.0,
        ccaa_scale=0.0,
        prov_scale=0.0,
        bloc_right_scale=0.0,
        bloc_left_scale=0.0,
        stage1_cov_weight=0.0,
        blackout_rw_var_per_day=0.0,
        turnout_nat_sd=0.0,
        turnout_prov_sd=0.0,
        blank_log_sd=0.0,
    )

    out = _score_simulated_projection(
        s2,
        s1,
        actual_by_cpro,
        zero_cov,
        n_sims=10,
        seed=42,
        hyperparams=DEFAULT_HYPERPARAMETERS,
    )
    (
        briers,
        log_losses,
        vote_errs,
        prov_vote_errs,
        prov_seat_errs,
        nat_seat_errs,
        cov80_prov,
        cov95_prov,
        cov80_nat,
        cov95_nat,
        cov80_prov_v,
        cov95_prov_v,
        cov80_nat_v,
        cov95_nat_v,
        tier_counts,
    ) = out

    # 10 total seat slots across 2 districts (3+3+2+2): 2 slots miss (1.0), 8 slots hit (0.0)
    assert len(briers) == 10
    assert sum(briers) == pytest.approx(2.0)
    expected_ll_mean = (8.0 * (-math.log(1.0 - 1e-4)) + 2.0 * (-math.log(1e-4))) / 10.0
    assert sum(log_losses) / len(log_losses) == pytest.approx(expected_ll_mean, rel=1e-9)

    # National vote errors: PP |40.0 - 37.5| = 2.5pp; PSOE |59.0 - 61.5| = 2.5pp
    assert vote_errs == pytest.approx([2.5, 2.5])
    # Provincial vote errors (float32 MC shares): Dist 28 (5, 5), Dist 08 (~0, ~0)
    assert prov_vote_errs == pytest.approx([5.0, 5.0, 0.0, 0.0], abs=1e-5)
    # Seat MAE: Dist 28 (|2-1|=1, |1-2|=1), Dist 08 PSOE (0) [PP skipped as 0/0]; Nat (1, 1)
    assert prov_seat_errs == pytest.approx([1.0, 1.0, 0.0])
    assert nat_seat_errs == pytest.approx([1.0, 1.0])

    # Degenerate zero-noise seat intervals cover exact matches (Dist 08) and miss Dist 28 / Nat
    assert cov80_prov == [0, 0, 1]
    assert cov95_prov == [0, 0, 1]
    assert cov80_nat == [0, 0]
    assert cov95_nat == [0, 0]
    assert cov80_prov_v[:2] == [0, 0]
    assert cov95_prov_v[:2] == [0, 0]
    assert cov80_nat_v == [0, 0]
    assert cov95_nat_v == [0, 0]

    # 5 predicted seats all have p=1.0 -> "seguro"; 4 of those 5 actually occurred
    assert tier_counts == {
        "seguro": [5, 4],
        "probable": [0, 0],
        "en_juego": [0, 0],
        "remoto": [0, 0],
    }

    agg = _aggregate_metrics(*out[:14])
    assert agg.brier_score == pytest.approx(0.2)
    assert agg.vote_mae_national == pytest.approx(2.5)
    assert agg.vote_mae_provincial == pytest.approx(2.5, abs=1e-5)
    assert agg.seat_mae_provincial == pytest.approx(0.6667)
    assert agg.seat_mae_national == pytest.approx(1.0)
    assert agg.coverage_80_provincial_seats == pytest.approx(0.3333)
    assert agg.coverage_95_national_seats == pytest.approx(0.0)


def test_prepare_model_pair_and_calibrate_ensemble_and_scales() -> None:
    elec_root = get_elections_dir()
    meta_root = get_metadata_dir()
    consts = load_constituencies_catalog(meta_root / "constituencies_2026.json")

    act_23 = load_congress_results_map("2023-07", elec_root)
    k_s1, k_s2 = _tiny_2district_stage2(
        final_rows=[[0.45, 0.54, 0.0], [0.25, 0.74, 0.0]],
        s1_means={"PP": 0.35, "PSOE": 0.64, "OTROS": 0.0},
    )
    ss_s1, ss_s2 = _tiny_2district_stage2(
        final_rows=[[0.35, 0.64, 0.0], [0.20, 0.79, 0.0]],
        s1_means={"PP": 0.33, "PSOE": 0.66, "OTROS": 0.0},
    )
    # Build two cases where kernel is closer to actual PP=0.45 on 2023-07 than ss
    case = _CaseCache(
        election_id="2023-07",
        horizon_days=6,
        as_of=date(2023, 7, 17),
        actual_by_cpro=act_23,
        kernel_s1=k_s1,
        ss_s1=ss_s1,
        kernel_s2=k_s2,
        ss_s2=ss_s2,
    )

    # 1. _prepare_model_pair branches: kernel, state_space, ensemble with & without cache
    assert _prepare_model_pair(
        case,
        "kernel",
        DEFAULT_HYPERPARAMETERS,
        consts=consts,
        elec_root=elec_root,
        meta_root=meta_root,
    ) == (k_s1, k_s2)
    assert _prepare_model_pair(
        case,
        "state_space",
        DEFAULT_HYPERPARAMETERS,
        consts=consts,
        elec_root=elec_root,
        meta_root=meta_root,
    ) == (ss_s1, ss_s2)

    s2_cache: dict[tuple[str, int, float], Stage2Projection] = {}
    en_s1, en_s2 = _prepare_model_pair(
        case,
        "ensemble",
        DEFAULT_HYPERPARAMETERS,
        consts=consts,
        elec_root=elec_root,
        meta_root=meta_root,
        ensemble_s2_cache=s2_cache,
    )
    cache_key = ("2023-07", 6, float(DEFAULT_HYPERPARAMETERS.ensemble_weight_kernel))
    assert cache_key in s2_cache
    _, en_s2_cached = _prepare_model_pair(
        case,
        "ensemble",
        DEFAULT_HYPERPARAMETERS,
        consts=consts,
        elec_root=elec_root,
        meta_root=meta_root,
        ensemble_s2_cache=s2_cache,
    )
    assert en_s2_cached is en_s2
    assert en_s1.engine == "ensemble"

    # Without cache argument (covers ensemble_s2_cache is None branch)
    _, en_s2_nocache = _prepare_model_pair(
        case,
        "ensemble",
        DEFAULT_HYPERPARAMETERS,
        consts=consts,
        elec_root=elec_root,
        meta_root=meta_root,
        ensemble_s2_cache=None,
    )
    assert np.allclose(en_s2_nocache.final_matrix, en_s2.final_matrix)

    # 2. _calibrate_ensemble_and_scales on tiny fast fixture (cal_sims=4)
    # Pre-seed s2_cache for candidate kernel weights? Not even needed: 52-district historical
    # projection runs once for the single winning w_k (~5 ms).
    cal_hp, best_cov, emp_hier = _calibrate_ensemble_and_scales(
        [case],
        DEFAULT_HYPERPARAMETERS,
        consts=consts,
        elec_root=elec_root,
        meta_root=meta_root,
        cal_sims=4,
        seed=101,
        ensemble_s2_cache={},
    )
    assert abs(cal_hp.ensemble_weight_kernel + cal_hp.ensemble_weight_state_space - 1.0) < 1e-9
    assert best_cov.student_t_df in {4.5, 5.5}
    assert set(emp_hier.keys()) >= {"nat_mad", "ccaa_mad", "prov_mad"}


def load_congress_results_map(eid: str, elec_root: Path) -> dict[str, ConstituencyElectionResult]:
    from elecciones.ingest.elections import load_congress_results

    return {r.cpro: r for r in load_congress_results(eid, elections_dir=elec_root)}


def test_compute_backtest_inputs_sha256_missing_files_and_sensitivity(tmp_path: Path) -> None:
    polls_dir = tmp_path / "polls"
    meta_dir = tmp_path / "metadata"
    elec_dir = tmp_path / "elections_missing"
    polls_dir.mkdir()
    meta_dir.mkdir()

    # Missing metadata, missing polls CSVs, and missing elections_dir
    sha_missing = compute_backtest_inputs_sha256(
        polls_dir=polls_dir,
        elections_dir=elec_dir,
        metadata_dir=meta_dir,
        horizons=(15, 6),
        seed=1,
    )
    assert len(sha_missing) == 64

    # Adding a file changes the digest deterministically
    (meta_dir / "constituencies_2026.json").write_text("{}", encoding="utf-8")
    elec_dir.mkdir()
    (elec_dir / "congress_2023_07.csv").write_text("cpro\n28\n", encoding="utf-8")
    sha_with_files = compute_backtest_inputs_sha256(
        polls_dir=polls_dir,
        elections_dir=elec_dir,
        metadata_dir=meta_dir,
        horizons=(15, 6),
        seed=1,
    )
    assert sha_with_files != sha_missing
    assert sha_with_files == compute_backtest_inputs_sha256(
        polls_dir=polls_dir,
        elections_dir=elec_dir,
        metadata_dir=meta_dir,
        horizons=(15, 6),
        seed=1,
    )
    # Changing horizons or seed changes digest
    assert (
        compute_backtest_inputs_sha256(
            polls_dir=polls_dir,
            elections_dir=elec_dir,
            metadata_dir=meta_dir,
            horizons=(6,),
            seed=1,
        )
        != sha_with_files
    )


def test_run_backtest_edge_cases_and_write_output_false(tmp_path: Path) -> None:
    polls_dir = tmp_path / "polls"
    polls_dir.mkdir()
    hist_csv = polls_dir / "national_2015_2023.csv"
    cols = [
        "election_id",
        "pollster",
        "media",
        "fieldwork_start",
        "fieldwork_end",
        "pub_date",
        "sample_size",
        "turnout",
        "is_cis",
        "PP",
        "PSOE",
        "PODEMOS",
        "CS",
        "IU",
    ]
    # Empty polls CSV -> zero eligible elections raises ValueError
    with hist_csv.open("w", encoding="utf-8", newline="") as fh:
        csv.DictWriter(fh, fieldnames=cols).writeheader()

    with pytest.raises(ValueError, match="horizons must contain"):
        run_backtest(
            horizons=(),
            n_sims=5,
            polls_dir=polls_dir,
            write_output=False,
        )
    with pytest.raises(ValueError, match="No backtest elections had eligible polls"):
        run_backtest(
            horizons=(6,),
            n_sims=5,
            polls_dir=polls_dir,
            write_output=False,
        )

    # Seed just 2 polls for 2015-12 only so single-fold backtest runs fast (<1s):
    # horizon=5000 has zero polls (skipped cleanly), horizon=6 succeeds with write_output=False
    edate_15 = HISTORICAL_ELECTION_DATES["2015-12"]
    d_end = edate_15 - timedelta(days=8)
    d_start = d_end - timedelta(days=2)
    with hist_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for pol, pp, psoe in (("40dB", "28.5", "21.5"), ("Metroscopia", "27.5", "22.5")):
            writer.writerow(
                {
                    "election_id": "2015-12",
                    "pollster": pol,
                    "media": "Test",
                    "fieldwork_start": d_start.isoformat(),
                    "fieldwork_end": d_end.isoformat(),
                    "pub_date": d_end.isoformat(),
                    "sample_size": "1200",
                    "turnout": "72.0",
                    "is_cis": "false",
                    "PP": pp,
                    "PSOE": psoe,
                    "PODEMOS": "20.0",
                    "CS": "14.0",
                    "IU": "4.0",
                }
            )

    out_missing = tmp_path / "should_not_exist.json"
    summary = run_backtest(
        horizons=(5000, 6),
        n_sims=10,
        seed=99,
        polls_dir=polls_dir,
        elections_dir=get_elections_dir(),
        metadata_dir=get_metadata_dir(),
        output_path=out_missing,
        write_output=False,
    )
    assert not out_missing.exists()
    assert summary.elections == ("2015-12",)
    assert list(summary.horizons.keys()) == ["T-6d"]
    assert summary.total_constituency_races == 52
    assert summary.total_seats == 350
