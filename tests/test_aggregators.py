"""Tests for Milestone 3 Stage 1 poll aggregators, ratings, and ensemble."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from elecciones.cli import app
from elecciones.config import BLACKOUT_CUTOFF_DATE_2026, get_polls_dir
from elecciones.ingest.wikipedia import load_national_polls
from elecciones.models import (
    aggregate_kernel,
    compute_pollster_ratings,
    run_stage1,
    smooth_state_space,
)
from elecciones.models.kernel_aggregator import (
    compute_wave_overlap_penalties,
    estimate_house_effects,
    extract_poll_party_matrix,
)
from elecciones.schemas import PollRecord


def _make_poll(
    pollster: str,
    start: date,
    end: date,
    shares: dict[str, float],
    *,
    sample_size: int = 1200,
    is_cis: bool = False,
) -> PollRecord:
    return PollRecord(
        election_id="2026-11",
        pollster=pollster,
        media="Test",
        fieldwork_start=start,
        fieldwork_end=end,
        sample_size=sample_size,
        is_cis=is_cis,
        party_shares=shares,
    )


def test_wave_overlap_penalty_bounds_rolling_trackers() -> None:
    base = {"PP": 0.31, "PSOE": 0.27, "VOX": 0.18}
    # 5 duplicate identical waves from same pollster -> exact total weight 1.0
    dups = [
        _make_poll("TrackerA", date(2026, 11, 1), date(2026, 11, 5), base) for _ in range(5)
    ]
    pen_dups = compute_wave_overlap_penalties(dups)
    assert np.allclose(pen_dups, 0.2, atol=1e-12)
    assert abs(float(pen_dups.sum()) - 1.0) < 1e-12

    # 10 consecutive overlapping daily tracking waves (5-day window shifted 1 day each)
    rolling = [
        _make_poll(
            "TrackerA",
            date(2026, 11, 1 + i),
            date(2026, 11, 5 + i),
            base,
        )
        for i in range(10)
    ]
    # Plus 2 completely separated independent waves from another house
    indep = [
        _make_poll("HouseB", date(2026, 10, 1), date(2026, 10, 4), base),
        _make_poll("HouseB", date(2026, 11, 1), date(2026, 11, 4), base),
    ]
    pen = compute_wave_overlap_penalties(rolling + indep)
    rolling_sum = float(pen[:10].sum())
    assert rolling_sum < 3.6
    # Non-overlapping HouseB waves suffer zero overlap penalty
    assert np.allclose(pen[10:], 1.0, atol=1e-12)


def test_house_effects_jackman_zero_sum_centering() -> None:
    ref_truth = {"PP": 0.31, "PSOE": 0.27, "VOX": 0.19, "FA": 0.06}
    polls: list[PollRecord] = []
    # Three A/B reference pollsters around truth (zero aggregate net shift)
    offsets = {"House1": 0.01, "House2": -0.01, "House3": 0.00}
    for wk in range(3):
        d1 = date(2026, 11, 1 + 6 * wk)
        d2 = date(2026, 11, 4 + 6 * wk)
        for house, off in offsets.items():
            polls.append(
                _make_poll(
                    house,
                    d1,
                    d2,
                    {
                        "PP": ref_truth["PP"] + off,
                        "PSOE": ref_truth["PSOE"] - off,
                        "VOX": ref_truth["VOX"],
                        "FA": ref_truth["FA"],
                    },
                )
            )
    # Add CIS with systematic +5.5pp PSOE and -5.5pp PP bias
    for wk in range(3):
        d1 = date(2026, 11, 2 + 6 * wk)
        d2 = date(2026, 11, 5 + 6 * wk)
        polls.append(
            _make_poll(
                "CIS",
                d1,
                d2,
                {
                    "PP": ref_truth["PP"] - 0.055,
                    "PSOE": ref_truth["PSOE"] + 0.055,
                    "VOX": ref_truth["VOX"],
                    "FA": ref_truth["FA"],
                },
                sample_size=4000,
                is_cis=True,
            )
        )

    parties = ("PP", "PSOE", "VOX", "FA")
    y_mat, obs_mask = extract_poll_party_matrix(polls, parties, date(2026, 11, 20))
    weights = np.ones(len(polls), dtype=np.float64)
    he, ref_set = estimate_house_effects(
        polls,
        weights,
        y_mat,
        obs_mask,
        parties,
        reference_pollsters=("House1", "House2", "House3"),
        n_iters=15,
    )
    assert set(ref_set) == {"House1", "House2", "House3"}
    for party in parties:
        ref_sum = sum(he[r][party] for r in ref_set)
        assert abs(ref_sum) < 1e-9

    assert he["CIS"]["PSOE"] > 0.035
    assert he["CIS"]["PP"] < -0.035


def test_aggregate_kernel_exclude_cis_headline_toggle() -> None:
    polls = [
        _make_poll(
            "40dB",
            date(2026, 11, 15),
            date(2026, 11, 18),
            {"PP": 0.31, "PSOE": 0.27, "VOX": 0.19, "FA": 0.06},
        ),
        _make_poll(
            "GAD3",
            date(2026, 11, 16),
            date(2026, 11, 19),
            {"PP": 0.32, "PSOE": 0.26, "VOX": 0.19, "FA": 0.06},
        ),
        _make_poll(
            "CIS",
            date(2026, 11, 17),
            date(2026, 11, 20),
            {"PP": 0.21, "PSOE": 0.39, "VOX": 0.16, "FA": 0.05},
            sample_size=25000,
            is_cis=True,
        ),
    ]
    res_with = aggregate_kernel(
        polls,
        date(2026, 11, 23),
        tracked_parties=("PP", "PSOE", "VOX", "FA"),
        exclude_cis_headline=False,
    )
    res_without = aggregate_kernel(
        polls,
        date(2026, 11, 23),
        tracked_parties=("PP", "PSOE", "VOX", "FA"),
        exclude_cis_headline=True,
    )
    assert res_with.n_polls_used == 3
    assert res_without.n_polls_used == 2
    assert res_without.exclude_cis_headline is True
    assert abs(res_with.mean_shares["PSOE"] - res_without.mean_shares["PSOE"]) > 0.005

    # Real 2026 poll snapshot
    polls_26 = load_national_polls(get_polls_dir() / "national_2026.csv")
    real_res = aggregate_kernel(polls_26, BLACKOUT_CUTOFF_DATE_2026)
    tot_real = sum(real_res.mean_shares.values()) + real_res.blank_share
    assert abs(tot_real - 1.0) < 1e-6
    assert real_res.n_effective_polls > 10.0


def test_state_space_blackout_variance_growth_and_psd() -> None:
    polls_26 = load_national_polls(get_polls_dir() / "national_2026.csv")
    ratings = compute_pollster_ratings()
    as_of = BLACKOUT_CUTOFF_DATE_2026

    ss_cutoff = smooth_state_space(
        polls_26,
        as_of,
        target_election_date=as_of,
        ratings=ratings,
    )
    ss_elec = smooth_state_space(
        polls_26,
        as_of,
        target_election_date=date(2026, 11, 29),
        ratings=ratings,
    )

    # Monotonic random-walk uncertainty growth across the 6-day LOREG blackout
    for party in ("PP", "PSOE", "VOX", "FA"):
        assert ss_elec.sd_shares[party] > ss_cutoff.sd_shares[party]

    # Exact valid-vote simplex preservation
    tot_elec = sum(ss_elec.mean_shares.values()) + ss_elec.blank_share
    assert abs(tot_elec - 1.0) < 1e-9

    # Symmetric positive semi-definite covariance matrix
    assert np.allclose(ss_elec.cov_shares, ss_elec.cov_shares.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(ss_elec.cov_shares)
    assert float(eigvals.min()) >= -1e-10


def test_run_stage1_ensemble_and_cli_ratings(tmp_path: Path) -> None:
    polls_26 = load_national_polls(get_polls_dir() / "national_2026.csv")
    ratings = compute_pollster_ratings()
    res = run_stage1(
        polls_26,
        BLACKOUT_CUTOFF_DATE_2026,
        engine="ensemble",
        ratings=ratings,
        compute_cis_sensitivity=True,
    )
    assert res.engine == "ensemble"
    assert "kernel" in res.stage1_comparison
    assert "state_space" in res.stage1_comparison
    assert "ensemble" in res.stage1_comparison
    assert "with_cis" in res.cis_sensitivity
    assert "without_cis" in res.cis_sensitivity
    assert "cis_weight_pct" in res.cis_sensitivity
    assert "cis_house_effect_pp" in res.cis_sensitivity
    assert abs(sum(res.mean_shares.values()) + res.blank_share - 1.0) < 1e-9

    # Kernel and state_space runs also populate ensemble comparison cleanly for UI switching
    for alt_eng in ("kernel", "state_space"):
        alt_res = run_stage1(
            polls_26,
            BLACKOUT_CUTOFF_DATE_2026,
            engine=alt_eng,
            ratings=ratings,
            compute_cis_sensitivity=True,
        )
        assert "ensemble" in alt_res.stage1_comparison
        assert "kernel" in alt_res.stage1_comparison
        assert "state_space" in alt_res.stage1_comparison

    # Leak-free exclusion in pollster ratings removes one historical election
    ratings_no23 = compute_pollster_ratings(exclude_election_ids=["2023-07"])
    by_pol_full = {r.pollster: r for r in ratings}
    by_pol_sub = {r.pollster: r for r in ratings_no23}
    assert by_pol_full["CIS"].grade == "C"
    assert by_pol_sub["CIS"].n_elections == by_pol_full["CIS"].n_elections - 1

    # CLI execution writes valid ratings CSV
    out_csv = tmp_path / "ratings_test.csv"
    runner = CliRunner()
    cli_res = runner.invoke(app, ["ratings", "--output", str(out_csv)])
    assert cli_res.exit_code == 0
    assert out_csv.is_file()
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 40
    assert any(r["pollster"] == "CIS" and r["grade"] == "C" for r in rows)


def test_post_2023_sumar_split_causal_trend_series_and_kish_ess() -> None:
    from elecciones.models import smooth_state_space

    # 1. Post-2023 national poll with SUMAR (no explicit FA) splits strictly into FA + COMPROMIS_FV
    post_sumar = _make_poll(
        "Metroscopia",
        date(2026, 11, 1),
        date(2026, 11, 4),
        {"PP": 0.31, "PSOE": 0.27, "VOX": 0.18, "SUMAR": 0.08, "PODEMOS": 0.04},
    )
    legacy_sumar = PollRecord(
        election_id="2023-07",
        pollster="Metroscopia",
        media="Test",
        fieldwork_start=date(2023, 7, 1),
        fieldwork_end=date(2023, 7, 4),
        sample_size=1200,
        party_shares={"PP": 0.34, "PSOE": 0.28, "VOX": 0.13, "SUMAR": 0.13},
    )
    y_post, m_post = extract_poll_party_matrix(
        [post_sumar], ("PP", "PSOE", "FA", "COMPROMIS_FV", "PODEMOS"), date(2026, 11, 10)
    )
    assert bool(m_post[0, 2]) and bool(m_post[0, 3])
    assert abs(float(y_post[0, 2] + y_post[0, 3]) - 0.08) < 1e-12
    assert abs(float(y_post[0, 4]) - 0.04) < 1e-12

    y_leg, _ = extract_poll_party_matrix(
        [legacy_sumar], ("PP", "PSOE", "FA", "PODEMOS"), date(2023, 7, 10)
    )
    assert abs(float(y_leg[0, 2]) - 0.13 * 0.64) < 1e-12
    assert abs(float(y_leg[0, 3]) - 0.13 * 0.09) < 1e-12

    # 2. Strictly causal trend_series: future polls inside window must NOT alter earlier grid points
    base_p = [
        _make_poll(
            "40dB", date(2026, 10, 1), date(2026, 10, 3), {"PP": 0.31, "PSOE": 0.28, "VOX": 0.18}
        ),
        _make_poll(
            "GAD3", date(2026, 10, 10), date(2026, 10, 12), {"PP": 0.32, "PSOE": 0.27, "VOX": 0.18}
        ),
        _make_poll(
            "Sigma Dos",
            date(2026, 10, 18),
            date(2026, 10, 20),
            {"PP": 0.31, "PSOE": 0.28, "VOX": 0.18},
        ),
    ]
    # Add a huge outlier poll whose midpoint is 1 day after interior date 2026-10-20
    future_bump = _make_poll(
        "IMOP",
        date(2026, 10, 20),
        date(2026, 10, 22),
        {"PP": 0.44, "PSOE": 0.18, "VOX": 0.14},
    )
    as_of = date(2026, 11, 20)
    # Use fixed grid dates where 2026-10-20 falls cleanly before 2026-10-21 midpoint
    r_base = aggregate_kernel(
        base_p, as_of, tracked_parties=("PP", "PSOE", "VOX"), trend_days=60
    )
    r_fut = aggregate_kernel(
        [*base_p, future_bump], as_of, tracked_parties=("PP", "PSOE", "VOX"), trend_days=60
    )
    g_dates = r_base.trend_series["dates"]
    pre_idx = [i for i, d_s in enumerate(g_dates) if date.fromisoformat(d_s) < date(2026, 10, 21)]
    post_idx = [
        i for i, d_s in enumerate(g_dates) if date.fromisoformat(d_s) >= date(2026, 10, 21)
    ]
    assert pre_idx and post_idx
    # Neither di == 0 (pre-first-poll) nor pre-bump dates suffer kernel spillover from future_bump
    for idx in pre_idx:
        fut_v = r_fut.trend_series["parties"]["PP"]["mean"][idx]
        base_v = r_base.trend_series["parties"]["PP"]["mean"][idx]
        assert abs(fut_v - base_v) < 0.01
    assert (
        r_fut.trend_series["parties"]["PP"]["mean"][post_idx[0]]
        - r_base.trend_series["parties"]["PP"]["mean"][post_idx[0]]
    ) >= 0.04

    # 3. State-space Kish ESS is strictly < N_polls_used and handles post-2023 SUMAR cleanly
    polls_26 = load_national_polls(get_polls_dir() / "national_2026.csv")
    ss = smooth_state_space(polls_26, BLACKOUT_CUTOFF_DATE_2026)
    assert 8.0 < ss.n_effective_polls < float(ss.n_polls_used)


def test_pollster_ratings_2026_weighting_and_signed_bias_preservation() -> None:
    from statistics import fmean

    post_ratings = compute_pollster_ratings(as_of=date(2026, 12, 1))
    pre_ratings = compute_pollster_ratings(as_of=date(2026, 11, 23))

    by_post = {r.pollster: r for r in post_ratings}
    by_pre = {r.pollster: r for r in pre_ratings}

    # Post-29N includes 6th election for firms covered in 2026-11 while pre-29N excludes it
    assert by_post["40dB"].n_polls_2026 > 0
    assert by_post["40dB"].n_elections == by_pre["40dB"].n_elections + 1
    assert by_post["CIS"].n_elections == 6
    assert by_pre["CIS"].n_elections == 5

    # Systematic signed bias across active houses is preserved (not zero-sum centered away)
    active_non_cis = [
        r
        for r in post_ratings
        if r.n_polls_2026 > 0 and r.pollster != "CIS" and r.grade in {"A", "B"}
    ]
    assert len(active_non_cis) >= 8
    assert fmean(r.delta_VOX for r in active_non_cis) > 0.5
    assert fmean(r.delta_PP for r in active_non_cis) < -0.3

    # 1-poll newcomers must stay shrunk toward anchor below Grade-A multi-election houses
    assert by_post["40dB"].grade == "A"
    assert "Convergent Opinion" in by_post
    co = by_post["Convergent Opinion"]
    assert co.grade in {"B", "C"}
    assert co.shrunk_mae > 1.35
    assert co.grade_weight < by_post["40dB"].grade_weight


def test_tracker_next_cycle_nowcast_with_anchor_and_dec_poll() -> None:
    from elecciones.ingest import load_congress_results
    from elecciones.models.kernel_aggregator import build_29n_baseline_poll
    from elecciones.models.simulator import run_forecast_simulation

    ratings = compute_pollster_ratings(as_of=date(2026, 12, 1))
    anchor = build_29n_baseline_poll()
    assert abs(sum(anchor.party_shares.values()) - 0.9765) < 0.03

    # Day-0: pure baseline anchor, target_election_date == as_of (rolling nowcast)
    s1_day0 = run_stage1(
        [anchor],
        date(2026, 12, 1),
        engine="ensemble",
        election_id="next",
        ratings=ratings,
        compute_cis_sensitivity=False,
    )
    assert s1_day0.target_election_date == date(2026, 12, 1)
    assert s1_day0.n_polls_used == 0
    assert abs(s1_day0.mean_shares["PP"] - anchor.party_shares["PP"]) < 0.005
    assert abs(s1_day0.mean_shares["VOX"] - anchor.party_shares["VOX"]) < 0.005
    assert s1_day0.trend_series["dates"][0] >= "2026-11-29"

    # Adding a synthetic Dec poll with exact 29-N raw shares nudges Vox down due to +1.1pp Vox bias
    dec_poll = PollRecord(
        election_id="next",
        pollster="40dB",
        media="El País",
        fieldwork_start=date(2026, 12, 2),
        fieldwork_end=date(2026, 12, 4),
        sample_size=2000,
        turnout=None,
        is_cis=False,
        party_shares=dict(anchor.party_shares),
    )
    s1_dec = run_stage1(
        [anchor, dec_poll],
        date(2026, 12, 5),
        engine="ensemble",
        election_id="next",
        ratings=ratings,
        compute_cis_sensitivity=False,
    )
    assert s1_dec.n_polls_used == 1
    assert s1_dec.mean_shares["VOX"] < anchor.party_shares["VOX"]
    assert s1_dec.trend_series["dates"][0] >= "2026-11-29"

    # End-to-end tracker simulation inherits exact 29-N blank_share and post-29N trend bounds
    c26 = load_congress_results("2026-11")
    expected_blank = sum(r.blancos for r in c26) / sum(r.validos for r in c26)
    bundle = run_forecast_simulation(
        as_of=date(2026, 12, 1),
        cycle="next",
        engine="ensemble",
        n_sims=400,
        write_output=False,
    )
    assert bundle.trend_series["dates"][0] >= "2026-11-29"
    ens_blank = bundle.national["stage1_comparison"]["ensemble"]["blank_share"]
    assert abs(ens_blank - expected_blank) < 0.001


def test_state_space_pre2024_sumar_and_fa_fv_composite_posterior_shifts() -> None:
    tracked = ("PP", "PSOE", "VOX", "FA", "COMPROMIS_FV", "PODEMOS", "ADELANTE")

    def _make_pre24(sumar_v: float, *, include_podemos: bool = False) -> list[PollRecord]:
        shares_base = {"PP": 0.34, "PSOE": 0.28, "VOX": 0.12, "SUMAR": sumar_v}
        if include_podemos:
            shares_base["PODEMOS"] = 0.03
        return [
            PollRecord(
                election_id="2026-11",
                pollster=pol,
                media="TestMedia",
                fieldwork_start=date(2023, 10, 1 + i * 3),
                fieldwork_end=date(2023, 10, 3 + i * 3),
                pub_date=date(2023, 10, 4 + i * 3),
                sample_size=1500,
                party_shares=dict(shares_base),
            )
            for i, pol in enumerate(("HouseA", "HouseB", "HouseC", "HouseD"))
        ]

    ss_low = smooth_state_space(
        _make_pre24(0.06),
        as_of=date(2023, 10, 25),
        tracked_parties=tracked,
    )
    ss_high = smooth_state_space(
        _make_pre24(0.18),
        as_of=date(2023, 10, 25),
        tracked_parties=tracked,
    )
    sumar_bloc = ("FA", "COMPROMIS_FV", "PODEMOS", "ADELANTE")
    bloc_low = sum(ss_low.mean_shares[p] for p in sumar_bloc)
    bloc_high = sum(ss_high.mean_shares[p] for p in sumar_bloc)
    assert bloc_high > bloc_low + 0.06
    assert abs(sum(ss_high.mean_shares.values()) + ss_high.blank_share - 1.0) < 1e-9

    # When pre-2024 poll explicitly separates PODEMOS, SUMAR must NOT inflate PODEMOS
    ss_sep_pod = smooth_state_space(
        _make_pre24(0.16, include_podemos=True),
        as_of=date(2023, 10, 25),
        tracked_parties=tracked,
    )
    assert ss_sep_pod.mean_shares["PODEMOS"] < 0.045
    assert ss_sep_pod.mean_shares["FA"] + ss_sep_pod.mean_shares["COMPROMIS_FV"] > 0.08

    # Combined FA_FV observations shift FA + COMPROMIS_FV posterior proportionally
    def _make_fa_fv(fafv_v: float) -> list[PollRecord]:
        return [
            PollRecord(
                election_id="2026-11",
                pollster=pol,
                media="TestMedia",
                fieldwork_start=date(2025, 3, 1 + i * 3),
                fieldwork_end=date(2025, 3, 3 + i * 3),
                pub_date=date(2025, 3, 4 + i * 3),
                sample_size=1500,
                party_shares={"PP": 0.33, "PSOE": 0.28, "VOX": 0.14, "FA_FV": fafv_v},
            )
            for i, pol in enumerate(("HouseA", "HouseB", "HouseC"))
        ]

    ss_fv_lo = smooth_state_space(
        _make_fa_fv(0.04), as_of=date(2025, 3, 20), tracked_parties=tracked
    )
    ss_fv_hi = smooth_state_space(
        _make_fa_fv(0.12), as_of=date(2025, 3, 20), tracked_parties=tracked
    )
    assert (ss_fv_hi.mean_shares["FA"] + ss_fv_hi.mean_shares["COMPROMIS_FV"]) > (
        ss_fv_lo.mean_shares["FA"] + ss_fv_lo.mean_shares["COMPROMIS_FV"] + 0.04
    )


def test_kernel_aggregator_edge_cases_and_fallbacks() -> None:
    import pytest

    from elecciones.config import ELECTION_DATE_2026, HISTORICAL_ELECTION_DATES
    from elecciones.models.kernel_aggregator import (
        _local_trend_matrix,
        filter_polls_as_of,
        infer_fa_fv_split,
        resolve_target_election_date,
    )

    # 1. resolve_target_election_date branches
    today_res = resolve_target_election_date("next", as_of=None)
    assert today_res >= date(2026, 1, 1)
    assert resolve_target_election_date("2026-11") == ELECTION_DATE_2026
    assert resolve_target_election_date("2023-07") == HISTORICAL_ELECTION_DATES["2023-07"]
    with pytest.raises(ValueError, match="Unknown election_id"):
        resolve_target_election_date("1999-01")

    # 2. filter_polls_as_of excludes benchmark rows and unpublished future pub_date
    p_bench = _make_poll("2023 general election", date(2026, 11, 1), date(2026, 11, 2), {"PP": 0.3})
    p_unpub = PollRecord(
        election_id="2026-11",
        pollster="40dB",
        media="Test",
        fieldwork_start=date(2026, 11, 1),
        fieldwork_end=date(2026, 11, 2),
        pub_date=date(2026, 11, 20),
        sample_size=1000,
        party_shares={"PP": 0.31},
    )
    p_ok = _make_poll("40dB", date(2026, 11, 1), date(2026, 11, 2), {"PP": 0.31})
    filtered = filter_polls_as_of([p_bench, p_unpub, p_ok], date(2026, 11, 10))
    assert filtered == [p_ok]

    # 3. extract_poll_party_matrix with post-2023 SUMAR + explicit COMPROMIS_FV -> FA only
    p_sumar_explicit_fv = _make_poll(
        "40dB",
        date(2026, 11, 1),
        date(2026, 11, 3),
        {"PP": 0.31, "SUMAR": 0.06, "COMPROMIS_FV": 0.015},
    )
    y_fv, m_fv = extract_poll_party_matrix(
        [p_sumar_explicit_fv], ("PP", "FA", "COMPROMIS_FV"), date(2026, 11, 5)
    )
    assert bool(m_fv[0, 1]) and bool(m_fv[0, 2])
    assert y_fv[0, 1] == pytest.approx(0.06)
    assert y_fv[0, 2] == pytest.approx(0.015)

    # infer_fa_fv_split ignores CIS and falls back to 0.825 when no non-CIS poll has both
    cis_both = _make_poll(
        "CIS",
        date(2026, 11, 1),
        date(2026, 11, 2),
        {"FA": 0.05, "COMPROMIS_FV": 0.02},
        is_cis=True,
    )
    assert infer_fa_fv_split([cis_both], date(2026, 11, 5)) == pytest.approx(0.825)

    # 4. _local_trend_matrix global LOO fallback when polls are separated by >200 days
    # and when a pollster has zero out-of-house polls
    mid_ord = np.array(
        [
            date(2025, 1, 1).toordinal(),
            date(2026, 11, 1).toordinal(),
            date(2026, 11, 2).toordinal(),
        ],
        dtype=np.float64,
    )
    w_vec = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    y_mat = np.array([[0.30, 0.25], [0.35, 0.28], [0.37, 0.29]], dtype=np.float64)
    obs = np.array([[True, True], [True, False], [True, False]], dtype=bool)
    pol_idx = np.array([0, 1, 1], dtype=np.int32)
    trend = _local_trend_matrix(mid_ord, w_vec, y_mat, obs, 12.0, pol_idx)
    # Row 0 (pol 0) has Gaussian kernel weight ~0 to 2026 rows -> global LOO (0.36)
    assert trend[0, 0] == pytest.approx(0.36)
    # Col 1 is only observed by pol 0 -> zero LOO weight -> global_mean (0.25)
    assert trend[0, 1] == pytest.approx(0.25)

    # 5. estimate_house_effects empty & zero-weight & short tracker mode
    he_empty, ref_empty = estimate_house_effects(
        [], np.zeros(0), np.zeros((0, 2)), np.zeros((0, 2), dtype=bool), ("PP", "PSOE")
    )
    assert he_empty == {} and ref_empty == ()

    he_short, ref_short = estimate_house_effects(
        [p_ok],
        np.array([1.0]),
        np.array([[0.31, 0.28]]),
        np.array([[True, False]]),
        ("PP", "PSOE"),
        center_house_effects=False,
    )
    assert he_short == {"40dB": {"PP": 0.0, "PSOE": 0.0}}
    assert ref_short == ("40dB",)

    # 6. aggregate_kernel empty polls, short <=30d window, unobserved party & OTROS
    with pytest.raises(ValueError, match="No polls available"):
        aggregate_kernel([], date(2026, 11, 20))

    res_short = aggregate_kernel(
        [p_ok],
        date(2026, 11, 10),
        tracked_parties=("PP", "PSOE", "OTROS"),
        trend_days=10,
    )
    assert len(res_short.trend_series["dates"]) == 11
    assert res_short.mean_shares["PSOE"] == 0.0
    assert abs(sum(res_short.mean_shares.values()) + res_short.blank_share - 1.0) < 1e-9

    # date.min guard on trend_start when trend_days exceeds as_of ordinal
    p_early = _make_poll("40dB", date(1, 1, 1), date(1, 1, 2), {"PP": 0.32, "PSOE": 0.28})
    res_early = aggregate_kernel(
        [p_early], date(1, 1, 5), tracked_parties=("PP", "PSOE"), trend_days=100
    )
    assert res_early.trend_series["dates"][0] == "0001-01-01"



