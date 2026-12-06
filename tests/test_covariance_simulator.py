"""Behavioral & unit tests for covariance, ensemble, state_space, pollster_ratings & simulator."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from elecciones.config import (
    DEFAULT_HYPERPARAMETERS,
    HISTORICAL_ELECTION_DATES,
    MADRID_TZ,
    get_outputs_dir,
)
from elecciones.models.covariance import (
    HierarchicalCovarianceConfig,
    build_stage1_log_factor,
    estimate_empirical_error_hierarchy,
    load_calibrated_config,
    run_hierarchical_monte_carlo,
)
from elecciones.models.ensemble import (
    _blend_trend_series,
    _interpolate_series_onto_dates,
    combine_stage1_results,
    run_stage1,
)
from elecciones.models.kernel_aggregator import Stage1Result
from elecciones.models.pollster_ratings import (
    _overlap_weights_same_pollster,
    compute_pollster_ratings,
    load_pollster_ratings,
)
from elecciones.models.provincial import Stage2DistrictResult, Stage2Projection
from elecciones.models.simulator import (
    _ordered_quantiles_float,
    _ordered_quantiles_int,
    _resolve_as_of_date,
    run_forecast_simulation,
)
from elecciones.models.state_space import (
    _alr_jacobian_full,
    _alr_to_cand_probs,
    _safe_add_days_clamped,
    _safe_sub_days,
    smooth_state_space,
)
from elecciones.schemas import (
    ConstituencyElectionResult,
    PollRecord,
    SchemaValidationError,
)


def _make_poll(
    pollster: str,
    start: date,
    end: date,
    shares: dict[str, float],
    *,
    election_id: str = "2026-11",
    sample_size: int = 1200,
    is_cis: bool = False,
) -> PollRecord:
    return PollRecord(
        election_id=election_id,
        pollster=pollster,
        media="TestMedia",
        fieldwork_start=start,
        fieldwork_end=end,
        pub_date=end,
        sample_size=sample_size,
        is_cis=is_cis,
        party_shares=shares,
    )


def _make_synthetic_stage2(
    cpros: tuple[str, ...] = ("28", "08", "46", "41"),
    codautos: tuple[str, ...] = ("13", "09", "10", "01"),
    seats: tuple[int, ...] = (38, 32, 16, 12),
    parties: tuple[str, ...] = ("PP", "UPN_PP", "PSOE", "VOX", "FA", "OTROS"),
    active_mask: np.ndarray | None = None,
) -> Stage2Projection:
    n_c = len(cpros)
    n_p = len(parties)
    if active_mask is None:
        active_mask = np.ones((n_c, n_p), dtype=bool)
        active_mask[:, parties.index("UPN_PP")] = False
    base_default = np.array([0.34, 0.0, 0.28, 0.18, 0.10, 0.09], dtype=np.float64)
    base_row = (
        base_default[:n_p]
        if n_p <= 6
        else np.linspace(0.25, 0.05, n_p, dtype=np.float64)
    )
    mat = np.tile(base_row, (n_c, 1)) * active_mask
    blanks = np.full(n_c, 0.01, dtype=np.float64)
    for i in range(n_c):
        s = float(mat[i].sum())
        if s > 0:
            mat[i] *= (1.0 - blanks[i]) / s
    turn_w = np.full(n_c, 1.0 / n_c, dtype=np.float64)
    censo = np.full(n_c, 1_000_000.0, dtype=np.float64)
    turn_m = np.full(n_c, 0.70, dtype=np.float64)
    seats_v = np.asarray(seats, dtype=np.int32)
    city_v = np.array([c in {"51", "52"} for c in cpros], dtype=bool)
    districts = {}
    for i, cpro in enumerate(cpros):
        d = {parties[j]: float(mat[i, j]) for j in range(n_p)}
        districts[cpro] = Stage2DistrictResult(
            cpro=cpro,
            name=f"D{cpro}",
            codauto=codautos[i],
            seats=int(seats_v[i]),
            censo=1_000_000,
            validos_prior=700_000,
            turnout_mean=0.70,
            turnout_weight=float(turn_w[i]),
            prior_shares=d,
            pre_shrinkage_ipf_shares=d,
            pre_shrinkage_blank_share=0.01,
            final_shares=d,
            blank_share=0.01,
            cis_weight=0.0,
            regional_poll_weight=0.0,
        )
    s1_t = {parties[j]: float((turn_w @ mat)[j]) for j in range(n_p)}
    return Stage2Projection(
        as_of_date=date(2026, 11, 23),
        election_id="2026-11",
        party_ids=parties,
        cpros=cpros,
        codautos=codautos,
        districts=districts,
        stage1_targets=s1_t,
        target_national=s1_t,
        pre_shrinkage_national=s1_t,
        post_shrinkage_national=s1_t,
        ipf_max_marginal_err=0.0,
        active_mask=active_mask,
        turnout_weights=turn_w,
        prior_matrix=mat.copy(),
        pre_shrinkage_matrix=mat.copy(),
        pre_shrinkage_blank=blanks,
        final_matrix=mat,
        final_blank=blanks,
        censo_vec=censo,
        turnout_mean_vec=turn_m,
        seats_vec=seats_v,
        city_vec=city_v,
    )


# ---------------------------------------------------------------------------
# 1. covariance.py tests
# ---------------------------------------------------------------------------


def test_covariance_hierarchy_log_factor_and_fallbacks(tmp_path: Path) -> None:
    proj = _make_synthetic_stage2()

    # 1. estimate_empirical_error_hierarchy <3 CCAA obs fallback (1 province per CCAA -> 0 CCAA obs)
    proj_2d = _make_synthetic_stage2(
        cpros=("28", "08", "46"),
        codautos=("13", "09", "10"),
        seats=(38, 32, 16),
    )
    act_2d = {}
    for i, cpro in enumerate(proj_2d.cpros):
        mult = {"PP": 1.12, "PSOE": 0.90, "VOX": 1.05, "FA": 0.95}
        pv = {
            p: round(100_000 * proj_2d.final_matrix[i, j] * mult.get(p, 1.0))
            for j, p in enumerate(proj_2d.party_ids)
            if proj_2d.active_mask[i, j]
        }
        val_i = sum(pv.values()) + 1000
        act_2d[cpro] = ConstituencyElectionResult(
            election_id="2023-07",
            cpro=cpro,
            constituency=cpro,
            seats=int(proj_2d.seats_vec[i]),
            censo=150_000,
            votantes=val_i,
            nulos=0,
            validos=val_i,
            blancos=1000,
            party_votes=pv,
            party_seats={"PP": int(proj_2d.seats_vec[i])},
        )
    hier_fb = estimate_empirical_error_hierarchy([(proj_2d, act_2d)])
    assert hier_fb["n_ccaa_obs"] == 0.0
    assert hier_fb["ccaa_rmse"] == 0.08
    assert hier_fb["ccaa_mad"] == 0.06
    assert hier_fb["nat_rmse"] > 0.0

    # 2. build_stage1_log_factor zero-cov fallback
    l_zero = build_stage1_log_factor(None, proj, extra_days=0, cov_weight=0.0)
    assert l_zero.shape == (len(proj.party_ids), 1)
    assert np.all(l_zero == 0.0)

    # 3. Degenerate eigenspace canonicalization (uniform ridge across all parties for kernel)
    l_deg = build_stage1_log_factor(None, proj, extra_days=5, rw_var_per_day=0.002)
    assert l_deg.shape == (len(proj.party_ids), len(proj.party_ids))
    expected_ridge = 5 * 0.002 * 0.45
    assert np.allclose(l_deg @ l_deg.T, expected_ridge * np.eye(len(proj.party_ids)), atol=1e-6)

    # 4. Stage1 mapping for UPN_PP/UPC/ARA_MES/GEROA_BAI + variance spectral clipping
    s1_parties = ("PP", "PSOE", "VOX", "FA", "PNV", "OTROS")
    huge_cov = np.eye(len(s1_parties), dtype=np.float64) * 0.05
    huge_cov[0, 1] = huge_cov[1, 0] = -0.01
    s1_big = Stage1Result(
        as_of_date=date(2026, 11, 20),
        target_election_date=date(2026, 11, 25),
        engine="kernel",
        parties=s1_parties,
        mean_shares={
            "PP": 0.34,
            "PSOE": 0.28,
            "VOX": 0.18,
            "FA": 0.06,
            "PNV": 0.02,
            "OTROS": 0.11,
        },
        blank_share=0.01,
        sd_shares={p: 0.1 for p in s1_parties},
        cov_shares=huge_cov,
        house_effects={},
        reference_pollsters=(),
        n_polls_used=5,
        n_effective_polls=4.0,
        exclude_cis_headline=False,
    )
    proj_ext = _make_synthetic_stage2(
        parties=("PP", "UPN_PP", "PSOE", "UPC", "ARA_MES", "GEROA_BAI", "OTROS"),
        active_mask=np.ones((4, 7), dtype=bool),
    )
    l_ext = build_stage1_log_factor(s1_big, proj_ext, extra_days=3)
    cov_rec = l_ext @ l_ext.T
    assert float(np.max(np.diag(cov_rec))) <= 0.22**2 + 0.003

    # 5. load_calibrated_config missing file fallback + invalid schema checks
    hp_def, cov_def = load_calibrated_config(tmp_path / "does_not_exist.json")
    assert hp_def == DEFAULT_HYPERPARAMETERS
    assert cov_def == HierarchicalCovarianceConfig()

    committed_bt = get_outputs_dir() / "backtest_summary.json"
    raw_bt = json.loads(committed_bt.read_text(encoding="utf-8"))

    bad_sum_bt = json.loads(json.dumps(raw_bt))
    bad_sum_bt["calibrated_parameters"]["ensemble_weight_kernel"] = 0.0
    bad_sum_bt["calibrated_parameters"]["ensemble_weight_state_space"] = 0.0
    bad_p1 = tmp_path / "bad_weights.json"
    bad_p1.write_text(json.dumps(bad_sum_bt), encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="> 0"):
        load_calibrated_config(bad_p1)

    bad_cov_bt = json.loads(json.dumps(raw_bt))
    bad_cov_bt["calibrated_parameters"]["covariance"] = "not-a-mapping"
    bad_p2 = tmp_path / "bad_cov.json"
    bad_p2.write_text(json.dumps(bad_cov_bt), encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="mapping"):
        load_calibrated_config(bad_p2)


def test_hierarchical_monte_carlo_tails_scaling_and_reproducibility() -> None:
    proj = _make_synthetic_stage2()

    # n_sims < 1 rejected
    with pytest.raises(ValueError, match="n_sims"):
        run_hierarchical_monte_carlo(proj, n_sims=0)

    # n_sims == 1 executes edge quantile path & preserves active_mask + seed reproducibility
    s_one = run_hierarchical_monte_carlo(proj, n_sims=1, seed=77, n_workers=1)
    assert s_one.prov_seats.shape == (1, 4, 6)
    assert np.allclose(s_one.prov_share_p10, s_one.prov_share_p90)
    assert np.all(s_one.prov_seats[:, :, 1] == 0)  # UPN_PP masked out
    assert np.all(s_one.prov_seats[:, :, 5] == 0)  # OTROS non_seat party

    # Seed reproducibility
    s_a = run_hierarchical_monte_carlo(proj, n_sims=300, seed=1234, n_workers=1)
    s_b = run_hierarchical_monte_carlo(proj, n_sims=300, seed=1234, n_workers=1)
    assert np.array_equal(s_a.prov_seats, s_b.prov_seats)
    assert np.allclose(s_a.national_shares, s_b.national_shares)

    # Student-t fat tails (df=3.0) produce higher kurtosis than Gaussian-limit (df=500)
    cfg_fat = HierarchicalCovarianceConfig(
        student_t_df=3.0, nat_scale=0.10, ccaa_scale=0.0, prov_scale=0.0
    )
    cfg_gauss = HierarchicalCovarianceConfig(
        student_t_df=500.0, nat_scale=0.10, ccaa_scale=0.0, prov_scale=0.0
    )
    sim_fat = run_hierarchical_monte_carlo(proj, config=cfg_fat, n_sims=2000, seed=99)
    sim_gauss = run_hierarchical_monte_carlo(proj, config=cfg_gauss, n_sims=2000, seed=99)
    pp_fat = sim_fat.national_shares[:, 0]
    pp_gauss = sim_gauss.national_shares[:, 0]
    kurt_fat = float(np.mean(((pp_fat - pp_fat.mean()) / pp_fat.std()) ** 4))
    kurt_gauss = float(np.mean(((pp_gauss - pp_gauss.mean()) / pp_gauss.std()) ** 4))
    assert kurt_fat > kurt_gauss

    # National / CCAA / Provincial variance scaling
    cfg_small = HierarchicalCovarianceConfig(nat_scale=0.02, ccaa_scale=0.01, prov_scale=0.01)
    cfg_large = HierarchicalCovarianceConfig(nat_scale=0.16, ccaa_scale=0.12, prov_scale=0.10)
    sim_sm = run_hierarchical_monte_carlo(proj, config=cfg_small, n_sims=400, seed=55)
    sim_lg = run_hierarchical_monte_carlo(proj, config=cfg_large, n_sims=400, seed=55)
    assert float(sim_lg.national_shares[:, 0].std()) > (
        float(sim_sm.national_shares[:, 0].std()) * 2.0
    )

    # stage1_cov_weight scaling widens dispersion when Stage 1 cov is present
    cov_s1 = np.eye(6, dtype=np.float64) * 0.0025
    s1_res = Stage1Result(
        as_of_date=date(2026, 11, 20),
        target_election_date=date(2026, 11, 20),
        engine="state_space",
        parties=proj.party_ids,
        mean_shares=proj.stage1_targets,
        blank_share=0.01,
        sd_shares={p: 0.05 for p in proj.party_ids},
        cov_shares=cov_s1,
        house_effects={},
        reference_pollsters=(),
        n_polls_used=5,
        n_effective_polls=4.0,
        exclude_cis_headline=False,
    )
    cfg_s1_0 = HierarchicalCovarianceConfig(
        nat_scale=0.01, ccaa_scale=0.0, prov_scale=0.0, stage1_cov_weight=0.0
    )
    cfg_s1_2 = HierarchicalCovarianceConfig(
        nat_scale=0.01, ccaa_scale=0.0, prov_scale=0.0, stage1_cov_weight=2.0
    )
    sim_w0 = run_hierarchical_monte_carlo(
        proj, stage1_result=s1_res, config=cfg_s1_0, n_sims=400, seed=11
    )
    sim_w2 = run_hierarchical_monte_carlo(
        proj, stage1_result=s1_res, config=cfg_s1_2, n_sims=400, seed=11
    )
    assert float(sim_w2.national_shares[:, 0].std()) > float(sim_w0.national_shares[:, 0].std())

    # Blank share simplex preservation: active party sums stay strictly < 1.0
    row_sums = sim_sm.prov_share_mean.sum(axis=1)
    assert np.all((row_sums > 0.93) & (row_sums < 0.999))


# ---------------------------------------------------------------------------
# 2. ensemble.py tests
# ---------------------------------------------------------------------------


def test_ensemble_blending_interpolation_exact_covariance_and_errors() -> None:
    # 1. _interpolate_series_onto_dates empty & mismatched grids & single-point
    assert _interpolate_series_onto_dates(["2026-11-01", "2026-11-05"], [], []) == [0.0, 0.0]
    assert _interpolate_series_onto_dates(
        ["2026-11-01", "2026-11-03", "2026-11-05"], ["2026-11-02"], [0.30]
    ) == pytest.approx([0.30, 0.30, 0.30])
    assert _interpolate_series_onto_dates(
        ["2026-11-01", "2026-11-03", "2026-11-05"],
        ["2026-11-01", "2026-11-05"],
        [0.30, 0.34],
    ) == pytest.approx([0.30, 0.32, 0.34])

    # 2. combine_stage1_results exact analytical mean & covariance + party absent from State-Space
    k_parties = ("PP", "PSOE", "EXTRA", "OTROS")
    s_parties = ("PP", "PSOE", "OTROS")
    cov_k = np.diag([0.0004, 0.0004, 0.0001, 0.0001])
    cov_s = np.diag([0.0009, 0.0009, 0.0001])
    k_res = Stage1Result(
        as_of_date=date(2026, 11, 10),
        target_election_date=date(2026, 11, 29),
        engine="kernel",
        parties=k_parties,
        mean_shares={"PP": 0.35, "PSOE": 0.25, "EXTRA": 0.10, "OTROS": 0.29},
        blank_share=0.01,
        sd_shares={"PP": 0.02, "PSOE": 0.02, "EXTRA": 0.01, "OTROS": 0.01},
        cov_shares=cov_k,
        house_effects={},
        reference_pollsters=(),
        n_polls_used=4,
        n_effective_polls=4.0,
        exclude_cis_headline=False,
        trend_series={
            "dates": ["2026-11-01", "2026-11-10"],
            "parties": {
                "PP": {"mean": [0.34, 0.35], "p10": [0.32, 0.33], "p90": [0.36, 0.37]},
                "EXTRA": {"mean": [0.10, 0.10], "p10": [0.09, 0.09], "p90": [0.11, 0.11]},
            },
            "polls": [],
        },
    )
    ss_res = Stage1Result(
        as_of_date=date(2026, 11, 10),
        target_election_date=date(2026, 11, 29),
        engine="state_space",
        parties=s_parties,
        mean_shares={"PP": 0.30, "PSOE": 0.30, "OTROS": 0.39},
        blank_share=0.01,
        sd_shares={"PP": 0.03, "PSOE": 0.03, "OTROS": 0.01},
        cov_shares=cov_s,
        house_effects={},
        reference_pollsters=(),
        n_polls_used=4,
        n_effective_polls=3.0,
        exclude_cis_headline=False,
        trend_series={
            "dates": ["2026-11-01", "2026-11-05", "2026-11-10"],
            "parties": {
                "PP": {
                    "mean": [0.28, 0.29, 0.30],
                    "p10": [0.25, 0.26, 0.27],
                    "p90": [0.31, 0.32, 0.33],
                },
            },
            "polls": [],
        },
    )
    comb = combine_stage1_results(k_res, ss_res, w_kernel=0.25, w_state_space=0.75)
    assert comb.mean_shares["PP"] == pytest.approx(0.3125)
    assert comb.mean_shares["EXTRA"] == pytest.approx(0.025)
    exp_var_pp = 0.25 * 0.0004 + 0.75 * 0.0009 + 0.25 * 0.75 * (0.05**2)
    assert comb.cov_shares[0, 0] == pytest.approx(exp_var_pp, rel=1e-9)
    assert comb.trend_series["parties"]["EXTRA"]["mean"] == [0.10, 0.10]
    assert comb.trend_series["parties"]["PP"]["mean"] == pytest.approx(
        [0.25 * 0.34 + 0.75 * 0.28, 0.25 * 0.35 + 0.75 * 0.30], abs=1e-5
    )

    # _blend_trend_series empty k_dates / empty s_dates branches
    k_empty_tr = replace(k_res, trend_series={"dates": [], "parties": {}})
    assert _blend_trend_series(k_empty_tr, ss_res, 0.5, 0.5)["dates"] == (
        ss_res.trend_series["dates"]
    )
    s_empty_tr = replace(ss_res, trend_series={"dates": [], "parties": {}})
    assert _blend_trend_series(k_res, s_empty_tr, 0.5, 0.5)["dates"] == (
        k_res.trend_series["dates"]
    )

    # run_stage1 invalid engine & engine="kernel"/"state_space" with compute_cis_sensitivity=False
    polls = [_make_poll("40dB", date(2026, 11, 10), date(2026, 11, 12), {"PP": 0.32, "PSOE": 0.28})]
    with pytest.raises(ValueError, match="Unsupported Stage 1 engine"):
        run_stage1(polls, date(2026, 11, 15), engine="invalid")  # type: ignore[arg-type]

    r_k = run_stage1(polls, date(2026, 11, 15), engine="kernel", compute_cis_sensitivity=False)
    assert r_k.engine == "kernel" and r_k.cis_sensitivity == {}
    r_ss = run_stage1(
        polls, date(2026, 11, 15), engine="state_space", compute_cis_sensitivity=False
    )
    assert r_ss.engine == "state_space" and "ensemble" not in r_ss.stage1_comparison


# ---------------------------------------------------------------------------
# 3. state_space.py tests
# ---------------------------------------------------------------------------


def test_state_space_step_change_tracking_alr_roundtrip_and_guards() -> None:
    # 1. _safe_sub_days & _safe_add_days_clamped boundary guards
    assert _safe_sub_days(date(2026, 1, 1), 0) == date(2026, 1, 1)
    assert _safe_sub_days(date(1, 1, 5), 30) == date.min
    assert _safe_add_days_clamped(date.max, 5) == date.max - timedelta(days=1)
    assert _safe_add_days_clamped(date(2026, 1, 1), 0) == date(2026, 1, 1)
    assert _safe_add_days_clamped(date(9999, 12, 20), 30) == date.max - timedelta(days=1)

    # 2. ALR-to-simplex roundtrip & Jacobian finite-difference parity
    x = np.array([1.2, 0.9, -0.4], dtype=np.float64)
    scale = 0.99
    probs = _alr_to_cand_probs(x, scale)
    assert probs.sum() == pytest.approx(scale, abs=1e-12)
    j_ana = _alr_jacobian_full(probs)
    eps = 1e-6
    for col in range(x.size):
        dx = np.zeros_like(x)
        dx[col] = eps
        j_num = (_alr_to_cand_probs(x + dx, scale) - _alr_to_cand_probs(x - dx, scale)) / (
            2.0 * eps
        )
        assert np.allclose(j_ana[:, col], j_num, atol=1e-7)

    # 3. Empty polls error
    with pytest.raises(ValueError, match="No polls available"):
        smooth_state_space([], date(2026, 11, 20))

    # 4. Synthetic step-change tracking: Days 1..15 at 25/35 -> Days 16..30 at 40/22
    base_d = date(2026, 10, 20)
    polls_step: list[PollRecord] = []
    houses = ("HouseA", "HouseB", "HouseC")
    for day_off in range(30):
        d = base_d + timedelta(days=day_off)
        pp_v, psoe_v = (0.25, 0.35) if day_off < 15 else (0.40, 0.22)
        polls_step.append(
            _make_poll(
                houses[day_off % 3],
                d,
                d,
                {"PP": pp_v, "PSOE": psoe_v, "VOX": 0.16, "FA": 0.07},
                sample_size=1500,
            )
        )
    as_of = base_d + timedelta(days=29)
    ss_step = smooth_state_space(
        polls_step,
        as_of,
        target_election_date=as_of,
        tracked_parties=("PP", "PSOE", "VOX", "FA"),
    )
    assert ss_step.mean_shares["PP"] > 0.35
    assert ss_step.mean_shares["PSOE"] < 0.26
    pp_series = ss_step.trend_series["parties"]["PP"]["mean"]
    assert pp_series[-1] > pp_series[0] + 0.08
    assert abs(sum(ss_step.mean_shares.values()) + ss_step.blank_share - 1.0) < 1e-9

    # 5. eval_date added to sparse 5-day grid + lookback_days empty ss_polls fallback
    old_poll = _make_poll(
        "HouseA", date(2026, 1, 10), date(2026, 1, 12), {"PP": 0.33, "PSOE": 0.27}
    )
    ss_old = smooth_state_space(
        [old_poll],
        date(2026, 11, 20),
        target_election_date=date(2026, 8, 12),
        tracked_parties=("PP", "PSOE"),
        lookback_days=120,
    )
    assert abs(sum(ss_old.mean_shares.values()) + ss_old.blank_share - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# 4. pollster_ratings.py tests
# ---------------------------------------------------------------------------


def test_pollster_ratings_synthetic_mae_grades_herding_and_missing(tmp_path: Path) -> None:
    elec_dir = tmp_path / "elections"
    elec_dir.mkdir()

    # 4 synthetic historical elections: PP=35%, PSOE=28%, VOX=17%, SUMAR/UP=12%
    eids = ("2016-06", "2019-04", "2019-11", "2023-07")
    for eid in eids:
        csv_name = f"congress_{eid.replace('-', '_')}.csv"
        left_col = "votes_SUMAR" if eid == "2023-07" else "votes_UP"
        with (elec_dir / csv_name).open("w", encoding="utf-8", newline="") as fh:
            cols = [
                "election_id",
                "cpro",
                "constituency",
                "seats",
                "censo",
                "votantes",
                "nulos",
                "validos",
                "blancos",
                "votes_PP",
                "votes_PSOE",
                "votes_VOX",
                left_col,
                "seats_PP",
                "seats_PSOE",
                "seats_VOX",
                f"seats_{left_col[6:]}",
            ]
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerow(
                {
                    "election_id": eid,
                    "cpro": "28",
                    "constituency": "Madrid",
                    "seats": "37",
                    "censo": "100000",
                    "votantes": "10000",
                    "nulos": "0",
                    "validos": "10000",
                    "blancos": "800",
                    "votes_PP": "3500",
                    "votes_PSOE": "2800",
                    "votes_VOX": "1700",
                    left_col: "1200",
                    "seats_PP": "15",
                    "seats_PSOE": "12",
                    "seats_VOX": "6",
                    f"seats_{left_col[6:]}": "4",
                }
            )

    hist_polls: list[PollRecord] = []
    for eid in eids:
        edate = HISTORICAL_ELECTION_DATES[eid]
        d_end = edate - timedelta(days=3)
        left_key = "SUMAR" if eid == "2023-07" else "UP"
        # HouseA: exact 0.5pp MAE across all 4 cycles -> Grade A
        hist_polls.append(
            _make_poll(
                "HouseA",
                d_end - timedelta(days=2),
                d_end,
                {"PP": 0.355, "PSOE": 0.275, "VOX": 0.175, left_key: 0.115},
                election_id=eid,
            )
        )
        # HouseB: ~1.8pp MAE across all 4 cycles -> Grade B
        hist_polls.append(
            _make_poll(
                "HouseB",
                d_end - timedelta(days=2),
                d_end,
                {"PP": 0.368, "PSOE": 0.262, "VOX": 0.188, left_key: 0.102},
                election_id=eid,
            )
        )
        # HouseC: ~4.0pp MAE across all 4 cycles -> Grade C
        hist_polls.append(
            _make_poll(
                "HouseC",
                d_end - timedelta(days=2),
                d_end,
                {"PP": 0.390, "PSOE": 0.240, "VOX": 0.210, left_key: 0.080},
                election_id=eid,
            )
        )

    # 2026 polls: HouseA & HouseB reference consensus; HouseHerder near-zero SD -> penalty < 1
    polls_2026: list[PollRecord] = []
    for w_i in range(5):
        d = date(2026, 9, 1) + timedelta(days=w_i * 7)
        shares_ref = {"PP": 0.34, "PSOE": 0.28, "VOX": 0.16, "FA": 0.06}
        polls_2026.append(
            _make_poll("HouseA", d, d + timedelta(days=2), shares_ref, sample_size=1200)
        )
        polls_2026.append(
            _make_poll("HouseB", d, d + timedelta(days=2), shares_ref, sample_size=1200)
        )
        polls_2026.append(
            _make_poll(
                "HouseHerder",
                d,
                d + timedelta(days=2),
                {"PP": 0.3401, "PSOE": 0.2801, "VOX": 0.1601, "FA": 0.06},
                sample_size=1000,
            )
        )

    ratings = compute_pollster_ratings(
        historical_polls=hist_polls,
        polls_2026=polls_2026,
        elections_dir=elec_dir,
        polls_dir=tmp_path,
        as_of=date(2026, 11, 20),
    )
    by_pol = {r.pollster: r for r in ratings}
    assert by_pol["HouseA"].grade == "A"
    assert by_pol["HouseB"].grade == "B"
    assert by_pol["HouseC"].grade == "C"
    assert (
        by_pol["HouseA"].grade_weight
        > by_pol["HouseB"].grade_weight
        > by_pol["HouseC"].grade_weight
    )
    assert by_pol["HouseHerder"].herding_ratio < DEFAULT_HYPERPARAMETERS.herding_ratio_threshold
    assert by_pol["HouseHerder"].herding_penalty < 1.0

    # _overlap_weights_same_pollster helper parity
    ov = _overlap_weights_same_pollster(polls_2026[:3])
    assert ov == [1.0, 1.0, 1.0]

    # Empty election CSV (0 rows -> total_validos == 0) & missing ratings file error
    with (elec_dir / "congress_2015_12.csv").open("w", encoding="utf-8", newline="") as fh:
        cols_zv = [
            "election_id",
            "cpro",
            "constituency",
            "seats",
            "censo",
            "votantes",
            "nulos",
            "validos",
            "blancos",
            "votes_PP",
            "seats_PP",
        ]
        csv.DictWriter(fh, fieldnames=cols_zv).writeheader()
    ratings_zv = compute_pollster_ratings(
        historical_polls=[],
        polls_2026=[
            _make_poll("EmptyP", date(2026, 11, 1), date(2026, 11, 2), {"OTHER_X": 0.05})
        ],
        elections_dir=elec_dir,
        polls_dir=tmp_path,
        as_of=date(2026, 11, 20),
    )
    assert len(ratings_zv) == 1

    with pytest.raises(FileNotFoundError, match="Missing pollster ratings"):
        load_pollster_ratings(tmp_path / "missing_ratings.csv")


# ---------------------------------------------------------------------------
# 5. simulator.py tests
# ---------------------------------------------------------------------------


def test_simulator_engines_cov_override_seed_reproducibility_and_quantiles() -> None:
    # 1. _ordered_quantiles_float & _ordered_quantiles_int
    qf = _ordered_quantiles_float(np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
    assert qf[2] <= qf[3] <= qf[1] <= qf[4] <= qf[5]
    assert all(0.0 <= v <= 1.0 for v in qf)

    qi = _ordered_quantiles_int(np.array([1, 2, 3, 4, 5]))
    assert qi[2] <= qi[3] <= qi[1] <= qi[4] <= qi[5]

    # 2. _resolve_as_of_date with explicit now
    now_post = datetime(2026, 12, 10, 12, 0, tzinfo=MADRID_TZ)
    assert _resolve_as_of_date(None, cycle="2026-11", now=now_post) == date(2026, 11, 23)
    assert _resolve_as_of_date(None, cycle="next", now=now_post) == date(2026, 12, 10)

    # 3. Strict seed reproducibility (excluding generated_at & simulation_runtime_ms)
    b1 = run_forecast_simulation(
        as_of=date(2026, 11, 16),
        cycle="2026-11",
        engine="kernel",
        n_sims=200,
        seed=4242,
        write_output=False,
    )
    b2 = run_forecast_simulation(
        as_of=date(2026, 11, 16),
        cycle="2026-11",
        engine="kernel",
        n_sims=200,
        seed=4242,
        write_output=False,
    )
    d1 = b1.to_dict()
    d2 = b2.to_dict()
    d1["metadata"].pop("generated_at")
    d2["metadata"].pop("generated_at")
    d1["metadata"].pop("simulation_runtime_ms")
    d2["metadata"].pop("simulation_runtime_ms")
    assert d1 == d2
    assert b1.metadata.engine == "kernel"

    # 4. cov_config_override & engine="state_space"
    custom_cov = HierarchicalCovarianceConfig(student_t_df=8.0, nat_scale=0.11, ccaa_scale=0.07)
    b_ss = run_forecast_simulation(
        as_of=date(2026, 11, 16),
        cycle="2026-11",
        engine="state_space",
        n_sims=150,
        seed=4242,
        cov_config_override=custom_cov,
        write_output=False,
    )
    assert b_ss.metadata.engine == "state_space"
    assert b_ss.national["covariance_config"]["student_t_df"] == 8.0
    assert b_ss.national["covariance_config"]["nat_scale"] == 0.11
