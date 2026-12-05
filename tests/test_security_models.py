"""Security & integrity regression tests for statistical models (PR 3).

Covers negative security regression tests and legitimate-use tests for:
- SEC-003: In-band string-sentinel spoofing of BASELINE_ANCHOR_POLLSTER
- SEC-005: State-space variance collapse, unrated outlier poisoning & sample_size=1 herding
- SEC-009: O(N^2) trend matrix bounds, vectorized consensus, wide-span censorship & time-grid clamp
- SEC-011: CSV formula neutralization in save_pollster_ratings
- SEC-013: Post-29N tracker counterfactual consistency in simulator.py
- SEC-014: Art. 99 2nd-ballot deadlock BNG double-counting & seat column deduplication
- SEC-019: CIS-only poll set resilience & exclude_cis_headline regional poll filtering
- SEC-020: Vectorized D'Hondt validation, BigInt custom threshold, covariance & ensemble bounds
"""

from __future__ import annotations

import csv
import json
import math
import time
import tracemalloc
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from elecciones.config import BLACKOUT_CUTOFF_DATE_2026, get_outputs_dir, get_polls_dir
from elecciones.ingest.wikipedia import load_national_polls
from elecciones.models.covariance import (
    HierarchicalCovarianceConfig,
    load_calibrated_config,
)
from elecciones.models.dhondt import (
    allocate_batch_vectorized,
    allocate_dhondt_loreg,
    allocate_packed_chunk_inplace,
)
from elecciones.models.ensemble import combine_stage1_results, run_stage1
from elecciones.models.investiture import compute_investiture_summary, evaluate_first_ballot
from elecciones.models.kernel_aggregator import (
    BASELINE_ANCHOR_POLLSTER,
    _local_trend_matrix,
    _non_recency_poll_weight,
    aggregate_kernel,
    build_29n_baseline_poll,
    compute_poll_weights,
    is_baseline_anchor_poll,
    summarize_latest_poll,
)
from elecciones.models.pollster_ratings import (
    _estimate_contemporaneous_consensus_2026,
    compute_pollster_ratings,
    compute_wave_overlap_penalties,
    load_pollster_ratings,
    save_pollster_ratings,
)
from elecciones.models.provincial import (
    project_2026_provinces,
    project_tracker_provinces,
)
from elecciones.models.simulator import run_forecast_simulation
from elecciones.models.state_space import _build_time_grid, smooth_state_space
from elecciones.schemas import (
    PollRecord,
    PollsterRatingRecord,
    RegionalPollRecord,
    SchemaValidationError,
)


def _make_poll(
    pollster: str,
    start: date,
    end: date,
    shares: dict[str, float],
    *,
    election_id: str = "2026-11",
    media: str = "TestMedia",
    sample_size: int = 1200,
    is_cis: bool = False,
) -> PollRecord:
    return PollRecord(
        election_id=election_id,
        pollster=pollster,
        media=media,
        fieldwork_start=start,
        fieldwork_end=end,
        pub_date=end,
        sample_size=sample_size,
        is_cis=is_cis,
        party_shares=shares,
    )


# ---------------------------------------------------------------------------
# SEC-003: Programmatic baseline anchor vs. string-sentinel spoofing
# ---------------------------------------------------------------------------


def test_sec003_spoofed_baseline_sentinel_gets_no_anchor_privileges() -> None:
    real_anchor = build_29n_baseline_poll()
    spoofed = _make_poll(
        BASELINE_ANCHOR_POLLSTER,
        date(2026, 11, 21),
        date(2026, 11, 23),
        {"PP": 0.48, "PSOE": 0.14, "VOX": 0.14, "FA": 0.05},
        media="Vandal",
        sample_size=20_000,
    )

    assert is_baseline_anchor_poll(real_anchor) is True
    assert is_baseline_anchor_poll(spoofed) is False
    assert is_baseline_anchor_poll(spoofed, anchor_poll=real_anchor) is False
    assert is_baseline_anchor_poll(real_anchor, anchor_poll=real_anchor) is True

    # Weight: spoofed row MUST use general sample cap (4000) & unrated qual (0.35), NOT 20k * 1.60
    from elecciones.config import DEFAULT_HYPERPARAMETERS

    w_real = _non_recency_poll_weight(real_anchor, 1.0, None, DEFAULT_HYPERPARAMETERS)
    w_spoof = _non_recency_poll_weight(spoofed, 1.0, None, DEFAULT_HYPERPARAMETERS)
    assert w_real == pytest.approx(math.sqrt(20.0) * 1.60, rel=1e-9)
    assert w_spoof == pytest.approx(math.sqrt(4.0) * 0.35, rel=1e-9)
    assert w_spoof < 0.15 * w_real

    # Diagnostics hiding: real anchor is excluded from latest_poll; spoofed row is NOT hidden
    assert summarize_latest_poll([real_anchor], date(2026, 12, 5)) == (None, 0)
    latest_spoof, count_spoof = summarize_latest_poll([spoofed], date(2026, 12, 5))
    assert count_spoof == 1
    assert latest_spoof is not None
    assert latest_spoof["pollster"] == BASELINE_ANCHOR_POLLSTER

    # End-to-end Stage 1 resistance against spoofed __29N_BASELINE__ row on real 2026 polls
    polls_26 = load_national_polls(get_polls_dir() / "national_2026.csv")
    ratings = compute_pollster_ratings(as_of=BLACKOUT_CUTOFF_DATE_2026)
    base_res = run_stage1(
        polls_26,
        BLACKOUT_CUTOFF_DATE_2026,
        engine="ensemble",
        ratings=ratings,
        compute_cis_sensitivity=False,
    )
    attacked_res = run_stage1(
        [*polls_26, spoofed],
        BLACKOUT_CUTOFF_DATE_2026,
        engine="ensemble",
        ratings=ratings,
        compute_cis_sensitivity=False,
    )
    # Shift must stay tiny (< 1.5 pp instead of the +6.89 pp hijack) and row must not hide
    assert abs(attacked_res.mean_shares["PP"] - base_res.mean_shares["PP"]) < 0.015
    assert attacked_res.n_polls_used == base_res.n_polls_used + 1

    # Simultaneous real anchor + spoofed poll on same day must not dilute real anchor overlap
    spoof_same_day = _make_poll(
        BASELINE_ANCHOR_POLLSTER,
        date(2026, 11, 29),
        date(2026, 11, 29),
        {"PP": 0.55, "PSOE": 0.12, "VOX": 0.12, "FA": 0.05},
        election_id="next",
        sample_size=20_000,
    )
    pen = compute_wave_overlap_penalties([real_anchor, spoof_same_day], anchor_poll=real_anchor)
    assert float(pen[0]) == pytest.approx(1.0)
    assert float(pen[1]) == pytest.approx(1.0)

    # Legitimate out-of-band anchor_poll with 0 tracker polls anchors cleanly on 29-N
    s1_legit = run_stage1(
        [],
        date(2026, 12, 5),
        engine="ensemble",
        election_id="next",
        ratings=ratings,
        compute_cis_sensitivity=False,
        anchor_poll=real_anchor,
    )
    assert s1_legit.n_polls_used == 0
    assert abs(s1_legit.mean_shares["PP"] - real_anchor.party_shares["PP"]) < 0.005


# ---------------------------------------------------------------------------
# SEC-005: Statistical model poisoning resilience
# ---------------------------------------------------------------------------


def test_sec005_state_space_resists_zero_share_variance_collapse_and_extreme_outliers() -> None:
    polls_26 = load_national_polls(get_polls_dir() / "national_2026.csv")
    ratings = compute_pollster_ratings(as_of=BLACKOUT_CUTOFF_DATE_2026)

    base = run_stage1(
        polls_26,
        BLACKOUT_CUTOFF_DATE_2026,
        engine="ensemble",
        ratings=ratings,
        compute_cis_sensitivity=False,
    )
    base_ss = smooth_state_space(polls_26, BLACKOUT_CUTOFF_DATE_2026, ratings=ratings)

    # (a) Single PP=0.0 row attempting 15.3x precision collapse
    zero_pp_poison = _make_poll(
        "UnratedZeroVandal",
        date(2026, 11, 21),
        date(2026, 11, 23),
        {"PP": 0.0, "PSOE": 0.28, "VOX": 0.18, "FA": 0.06},
        sample_size=4000,
    )
    res_zero_ens = run_stage1(
        [*polls_26, zero_pp_poison],
        BLACKOUT_CUTOFF_DATE_2026,
        engine="ensemble",
        ratings=ratings,
        compute_cis_sensitivity=False,
    )
    res_zero_ss = smooth_state_space(
        [*polls_26, zero_pp_poison], BLACKOUT_CUTOFF_DATE_2026, ratings=ratings
    )
    assert abs(res_zero_ens.mean_shares["PP"] - base.mean_shares["PP"]) < 0.015
    assert abs(res_zero_ss.mean_shares["PP"] - base_ss.mean_shares["PP"]) < 0.015
    # Posterior SD must not collapse due to raw_share=0.0
    assert res_zero_ss.sd_shares["PP"] > 0.75 * base_ss.sd_shares["PP"]

    # (b) Single PP=0.95 unrated outlier row (both campaign and tracker anchor-only regime)
    high_pp_poison = _make_poll(
        "UnratedExtremeVandal",
        date(2026, 11, 21),
        date(2026, 11, 23),
        {"PP": 0.95, "PSOE": 0.01, "VOX": 0.01, "FA": 0.01},
        sample_size=4000,
    )
    res_high_ens = run_stage1(
        [*polls_26, high_pp_poison],
        BLACKOUT_CUTOFF_DATE_2026,
        engine="ensemble",
        ratings=ratings,
        compute_cis_sensitivity=False,
    )
    assert abs(res_high_ens.mean_shares["PP"] - base.mean_shares["PP"]) < 0.015

    # Even in tracker mode with 0 real polls, 1 unrated extreme poll cannot hijack PP by > 2 pp
    anchor = build_29n_baseline_poll()
    tracker_poison = _make_poll(
        "UnratedTrackerVandal",
        date(2026, 12, 3),
        date(2026, 12, 5),
        {"PP": 0.95, "PSOE": 0.01, "VOX": 0.01, "FA": 0.01},
        election_id="next",
        sample_size=4000,
    )
    tr_base = run_stage1(
        [],
        date(2026, 12, 5),
        engine="ensemble",
        election_id="next",
        ratings=ratings,
        compute_cis_sensitivity=False,
        anchor_poll=anchor,
    )
    tr_att = run_stage1(
        [tracker_poison],
        date(2026, 12, 5),
        engine="ensemble",
        election_id="next",
        ratings=ratings,
        compute_cis_sensitivity=False,
        anchor_poll=anchor,
    )
    assert abs(tr_att.mean_shares["PP"] - tr_base.mean_shares["PP"]) < 0.02

    # Legitimate rated moderate shift (+4 pp) still moves forecast in the expected direction
    legit_shift = _make_poll(
        "40dB",
        date(2026, 12, 3),
        date(2026, 12, 5),
        {
            **anchor.party_shares,
            "PP": anchor.party_shares["PP"] + 0.04,
            "PSOE": max(0.01, anchor.party_shares["PSOE"] - 0.04),
        },
        election_id="next",
        sample_size=2000,
    )
    tr_legit = run_stage1(
        [legit_shift],
        date(2026, 12, 5),
        engine="ensemble",
        election_id="next",
        ratings=ratings,
        compute_cis_sensitivity=False,
        anchor_poll=anchor,
    )
    assert tr_legit.mean_shares["PP"] > tr_base.mean_shares["PP"] + 0.002


def test_sec005_sample_size_one_does_not_collapse_herding_ratio() -> None:
    polls_26 = load_national_polls(get_polls_dir() / "national_2026.csv")
    base_ratings = {r.pollster: r for r in compute_pollster_ratings(polls_2026=polls_26)}

    # Inject sample_size=1 rows for a Grade-A house across several dates
    tiny_rows = [
        _make_poll(
            "40dB",
            date(2026, 10, 1) + timedelta(days=i * 7),
            date(2026, 10, 2) + timedelta(days=i * 7),
            {"PP": 0.31, "PSOE": 0.28, "VOX": 0.18, "FA": 0.06},
            sample_size=1,
        )
        for i in range(6)
    ]
    att_ratings = {
        r.pollster: r for r in compute_pollster_ratings(polls_2026=[*polls_26, *tiny_rows])
    }
    # Sub-100 sample_size rows do not collapse Grade-A herding_ratio or herding_penalty
    assert att_ratings["40dB"].herding_ratio == pytest.approx(
        base_ratings["40dB"].herding_ratio, rel=1e-6
    )
    assert att_ratings["40dB"].herding_penalty == pytest.approx(
        base_ratings["40dB"].herding_penalty, rel=1e-6
    )

    # Unrated regional pollster gets strictly lower weight than rated Grade-A house
    # and sample_size=1 is floored to 100
    base_nat = {"PP": 0.31, "PSOE": 0.28, "VOX": 0.18, "FA": 0.06, "OTROS": 0.1619}
    reg_rated = RegionalPollRecord(
        scope_type="province",
        scope_code="28",
        pollster="40dB",
        fieldwork_start=date(2026, 11, 14),
        fieldwork_end=date(2026, 11, 16),
        sample_size=400,
        party_shares={"PP": 0.44, "PSOE": 0.24, "VOX": 0.16, "FA": 0.06},
    )
    reg_unrated = RegionalPollRecord(
        scope_type="province",
        scope_code="28",
        pollster="UnknownRegionalShop",
        fieldwork_start=date(2026, 11, 14),
        fieldwork_end=date(2026, 11, 16),
        sample_size=400,
        party_shares={"PP": 0.44, "PSOE": 0.24, "VOX": 0.16, "FA": 0.06},
    )
    reg_tiny = RegionalPollRecord(
        scope_type="province",
        scope_code="28",
        pollster="UnknownRegionalShop",
        fieldwork_start=date(2026, 11, 14),
        fieldwork_end=date(2026, 11, 16),
        sample_size=1,
        party_shares={"PP": 0.44, "PSOE": 0.24, "VOX": 0.16, "FA": 0.06},
    )
    reg_floor = RegionalPollRecord(
        scope_type="province",
        scope_code="28",
        pollster="UnknownRegionalShop",
        fieldwork_start=date(2026, 11, 14),
        fieldwork_end=date(2026, 11, 16),
        sample_size=100,
        party_shares={"PP": 0.44, "PSOE": 0.24, "VOX": 0.16, "FA": 0.06},
    )
    ratings_list = list(base_ratings.values())
    p_rated = project_2026_provinces(
        base_nat, date(2026, 11, 17), cis_prov={}, regional_polls=[reg_rated], ratings=ratings_list
    )
    p_unrated = project_2026_provinces(
        base_nat,
        date(2026, 11, 17),
        cis_prov={},
        regional_polls=[reg_unrated],
        ratings=ratings_list,
    )
    p_tiny = project_2026_provinces(
        base_nat, date(2026, 11, 17), cis_prov={}, regional_polls=[reg_tiny], ratings=ratings_list
    )
    p_floor = project_2026_provinces(
        base_nat, date(2026, 11, 17), cis_prov={}, regional_polls=[reg_floor], ratings=ratings_list
    )
    assert (
        p_unrated.districts["28"].regional_poll_weight
        < 0.5 * p_rated.districts["28"].regional_poll_weight
    )
    assert p_tiny.districts["28"].regional_poll_weight == pytest.approx(
        p_floor.districts["28"].regional_poll_weight, rel=1e-12
    )


# ---------------------------------------------------------------------------
# SEC-009: Algorithmic bounds, wide-span censorship & time-grid clamping
# ---------------------------------------------------------------------------


def test_sec009_wide_fieldwork_span_cannot_censor_legitimate_pollster() -> None:
    legit = _make_poll(
        "40dB",
        date(2026, 12, 1),
        date(2026, 12, 4),
        {"PP": 0.33, "PSOE": 0.29, "VOX": 0.16, "FA": 0.06},
        election_id="next",
        media="El País",
        sample_size=2000,
    )
    bogus_wide = [
        _make_poll(
            "40dB",
            date(2020, 1, 1) + timedelta(days=k),
            date(2026, 12, 4),
            {"PP": 0.33, "PSOE": 0.29, "VOX": 0.16, "FA": 0.06},
            election_id="next",
            media="El País",
            sample_size=1000,
        )
        for k in range(50)
    ]

    pen = compute_wave_overlap_penalties([legit, *bogus_wide])
    # Legitimate 4-day poll must remain 100% uncensored (penalty == 1.0, not 1/51!)
    assert float(pen[0]) == pytest.approx(1.0, abs=1e-12)

    w_base, _ = compute_poll_weights([legit], date(2026, 12, 5), date(2026, 12, 5))
    w_att, _ = compute_poll_weights([legit, *bogus_wide], date(2026, 12, 5), date(2026, 12, 5))
    assert float(w_att[0]) == pytest.approx(float(w_base[0]), rel=1e-12)

    # Legitimate overlapping rolling trackers (<= 60 days) and cumulative waves still discount
    rolling = [
        _make_poll(
            "SocioMétrica",
            date(2026, 9, 1),
            date(2026, 11, 20 + k),
            {"PP": 0.31, "PSOE": 0.28, "VOX": 0.18},
            media="El Español",
        )
        for k in range(4)
    ]
    pen_cumul = compute_wave_overlap_penalties(rolling)
    assert float(pen_cumul.sum()) < 1.25


def test_sec009_10k_polls_bounded_memory_and_runtime() -> None:
    pollsters = [f"House{i}" for i in range(10)]
    base_d = date(2026, 11, 1)
    polls_10k = [
        _make_poll(
            pollsters[i % 10],
            base_d + timedelta(days=i % 20),
            base_d + timedelta(days=(i % 20) + 2),
            {"PP": 0.31 + (i % 5) * 0.002, "PSOE": 0.28, "VOX": 0.18, "FA": 0.06},
            media=f"Outlet{i % 25}",
            sample_size=1000 + (i % 500),
        )
        for i in range(10_000)
    ]

    t0 = time.perf_counter()
    pen = compute_wave_overlap_penalties(polls_10k)
    res_k = aggregate_kernel(
        polls_10k,
        date(2026, 11, 23),
        tracked_parties=("PP", "PSOE", "VOX", "FA"),
    )
    res_ss = smooth_state_space(
        polls_10k,
        date(2026, 11, 23),
        tracked_parties=("PP", "PSOE", "VOX", "FA"),
    )
    elapsed = time.perf_counter() - t0

    assert pen.shape == (10_000,)
    assert elapsed < 5.0, f"10k poll pipeline took {elapsed:.2f}s >= 5.0s"
    assert abs(sum(res_k.mean_shares.values()) + res_k.blank_share - 1.0) < 1e-6
    assert abs(sum(res_ss.mean_shares.values()) + res_ss.blank_share - 1.0) < 1e-6

    # Direct _local_trend_matrix call on 10,000 rows stays fast and bounded in RAM (not GB)
    mid_ord = np.array([p.midpoint_date.toordinal() for p in polls_10k], dtype=np.float64)
    w_vec = np.ones(10_000, dtype=np.float64)
    y_mat = np.full((10_000, 4), 0.25, dtype=np.float64)
    obs = np.ones((10_000, 4), dtype=bool)
    pol_idx = np.arange(10_000, dtype=np.int32) % 10
    tracemalloc.start()
    t_ltm = time.perf_counter()
    trend = _local_trend_matrix(mid_ord, w_vec, y_mat, obs, 12.0, pol_idx)
    ltm_elapsed = time.perf_counter() - t_ltm
    _cur, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert ltm_elapsed < 3.0, f"_local_trend_matrix took {ltm_elapsed:.2f}s >= 3.0s"
    assert peak_bytes < 100 * 1024 * 1024, f"Peak RAM {peak_bytes / 1e6:.1f} MB >= 100 MB"
    assert trend.shape == (10_000, 4)
    assert np.all(np.isfinite(trend))


def test_sec009_vectorized_consensus_matches_exact_loo_and_time_grid_clamps_extremes() -> None:
    # Verify vectorized _estimate_contemporaneous_consensus_2026 matches exact LOO on fixture
    sample_polls = [
        _make_poll("A", date(2026, 10, 1), date(2026, 10, 3), {"PP": 0.30, "PSOE": 0.28}),
        _make_poll("B", date(2026, 10, 2), date(2026, 10, 4), {"PP": 0.34, "PSOE": 0.26}),
        _make_poll("C", date(2026, 10, 5), date(2026, 10, 7), {"PP": 0.32, "PSOE": 0.27}),
        _make_poll("A", date(2026, 10, 10), date(2026, 10, 12), {"PP": 0.31, "PSOE": 0.29}),
        _make_poll("B", date(2026, 10, 12), date(2026, 10, 14), {"PP": 0.35, "PSOE": 0.25}),
    ]
    dates_g, traj, loo = _estimate_contemporaneous_consensus_2026(
        sample_polls, {"A", "B", "C"}, ("PP", "PSOE")
    )
    assert len(dates_g) == 5
    # Pollster B has higher PP than A/C -> LOO consensus for B must be strictly below global
    assert float(loo["B"]["PP"][0]) < float(traj["PP"][0])
    assert float(loo["A"]["PP"][0]) > float(traj["PP"][0])

    # Extreme dates in _build_time_grid and smooth_state_space must never OOM or OverflowError
    grid = _build_time_grid(
        date(1, 1, 1),
        date(2026, 12, 5),
        date.max,
        [date(1, 1, 1), date(2026, 12, 4)],
    )
    assert len(grid) < 600
    assert grid[0] >= date(2026, 12, 5) - timedelta(days=365)
    assert grid[-1] <= date(2026, 12, 5) + timedelta(days=365)

    # Even as_of == date.max must not overflow
    grid_max = _build_time_grid(date(9999, 12, 1), date.max, date.max, [date(9999, 12, 20)])
    assert grid_max and grid_max[-1] <= date.max - timedelta(days=1)

    ancient_poll = _make_poll(
        "AncientHouse",
        date(1, 1, 1),
        date(1, 1, 2),
        {"PP": 0.32, "PSOE": 0.28, "VOX": 0.16, "FA": 0.06},
    )
    ss_anc = smooth_state_space(
        [ancient_poll],
        date(2026, 12, 5),
        target_election_date=date.max,
        tracked_parties=("PP", "PSOE", "VOX", "FA"),
    )
    assert all(math.isfinite(v) for v in ss_anc.mean_shares.values())
    assert abs(sum(ss_anc.mean_shares.values()) + ss_anc.blank_share - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# SEC-011: CSV formula injection neutralization in save_pollster_ratings
# ---------------------------------------------------------------------------


def test_sec011_save_pollster_ratings_neutralizes_formula_cells(tmp_path: Path) -> None:
    formula_triggers = ("=", "+", "-", "@", "\t", "\r")
    malicious_names = [
        '=HYPERLINK("https://evil.example","CIS")',
        "+1+1",
        "-2+3",
        "@SUM(1,2)",
        "\t=cmd",
        "\r=cmd",
        "  =1+1",
    ]
    legit_names = ["A+M", "Celeste-Tel", "40dB", "El País"]

    records = [
        PollsterRatingRecord(
            pollster=name,
            n_elections=3,
            n_polls_2026=5,
            shrunk_mae=1.5,
            grade="B",
            grade_weight=1.0,
            herding_ratio=0.95,
            herding_penalty=1.0,
            delta_PP=-1.25,
            delta_PSOE=0.75,
            delta_VOX=0.50,
            delta_FA=-0.10,
            delta_PODEMOS=0.0,
        )
        for name in [*malicious_names, *legit_names]
    ]
    out_csv = tmp_path / "ratings_sec011.csv"
    save_pollster_ratings(records, out_csv)

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(records)

    for row in rows:
        pollster_cell = row["pollster"]
        assert pollster_cell[0] not in formula_triggers
        assert pollster_cell.lstrip(" ")[0] not in formula_triggers
        # Negative numeric floats must remain numeric (not quoted)
        assert float(row["delta_PP"]) == pytest.approx(-1.25)

    # Legitimate pollsters containing internal '+' or '-' stay verbatim without leading quote
    loaded = load_pollster_ratings(out_csv)
    loaded_names = [r.pollster for r in loaded]
    for legit in legit_names:
        assert legit in loaded_names


# ---------------------------------------------------------------------------
# SEC-013: Post-29N tracker counterfactual consistency
# ---------------------------------------------------------------------------


def test_sec013_tracker_counterfactuals_use_next_cycle_not_stale_2026_polls() -> None:
    bundle = run_forecast_simulation(
        as_of=date(2026, 12, 5),
        cycle="next",
        engine="ensemble",
        n_sims=400,
        write_output=False,
    )
    headline_ens = bundle.national["stage1_comparison"]["ensemble"]["mean_shares"]
    mode_with_ens = bundle.national["stage1_by_mode"]["with_cis"]["ensemble"]
    mode_without_ens = bundle.national["stage1_by_mode"]["without_cis"]["ensemble"]

    for party in ("PP", "PSOE", "VOX", "FA", "PODEMOS"):
        assert abs(mode_with_ens[party] - headline_ens[party]) < 1e-4
        assert abs(mode_without_ens[party] - headline_ens[party]) < 1e-4

    # All 6 counterfactual Stage 2 entries for Madrid ("28") must match post-29N tracker projection
    cf_s2 = bundle.national["counterfactual_stage2"]
    madrid_ens = cf_s2["with_cis"]["ensemble"]["28"]
    for cis_key in ("with_cis", "without_cis"):
        for eng_key in ("ensemble", "kernel", "state_space"):
            mad = cf_s2[cis_key][eng_key]["28"]
            assert abs(mad["PP"] - madrid_ens["PP"]) < 0.01
            assert abs(mad["VOX"] - madrid_ens["VOX"]) < 0.01

    # Legitimate 2026-11 cycle still populates distinct with_cis vs without_cis counterfactuals
    bundle_26 = run_forecast_simulation(
        as_of=date(2026, 11, 23),
        cycle="2026-11",
        engine="ensemble",
        n_sims=300,
        write_output=False,
    )
    assert bundle_26.metadata.cycle_id == "2026-11"
    w_cis = bundle_26.national["stage1_by_mode"]["with_cis"]["ensemble"]
    wo_cis = bundle_26.national["stage1_by_mode"]["without_cis"]["ensemble"]
    ens_pp_26 = bundle_26.national["stage1_comparison"]["ensemble"]["mean_shares"]["PP"]
    assert abs(w_cis["PP"] - ens_pp_26) < 1e-4
    assert w_cis != wo_cis


# ---------------------------------------------------------------------------
# SEC-014: Art. 99 2nd-ballot deadlock BNG double-counting fix
# ---------------------------------------------------------------------------


def test_sec014_second_ballot_deadlock_does_not_double_count_bng() -> None:
    party_ids = (
        "PP",
        "UPN_PP",
        "VOX",
        "SALF",
        "PSOE",
        "FA",
        "ERC",
        "EH_BILDU",
        "PNV",
        "BNG",
        "CCA",
        "JUNTS",
    )
    p_idx = {p: i for i, p in enumerate(party_ids)}

    # Right+CCA = 144 + 2 + 23 + 2 = 171
    # Opposition (PSOE+FA+ERC+EH_BILDU+PNV+BNG+JUNTS) = 115 + 20 + 7 + 6 + 5 + 2 + 15 = 170
    # SALF = 9 -> total = 350 seats.
    # Before fix, BNG=2 was double-counted (172 vs 171 -> false deadlock=1.0).
    mat_pass = np.zeros((1, len(party_ids)), dtype=np.int32)
    mat_pass[0, p_idx["PP"]] = 144
    mat_pass[0, p_idx["UPN_PP"]] = 2
    mat_pass[0, p_idx["VOX"]] = 23
    mat_pass[0, p_idx["CCA"]] = 2
    mat_pass[0, p_idx["SALF"]] = 9
    mat_pass[0, p_idx["PSOE"]] = 115
    mat_pass[0, p_idx["FA"]] = 20
    mat_pass[0, p_idx["ERC"]] = 7
    mat_pass[0, p_idx["EH_BILDU"]] = 6
    mat_pass[0, p_idx["PNV"]] = 5
    mat_pass[0, p_idx["BNG"]] = 2
    mat_pass[0, p_idx["JUNTS"]] = 15
    assert int(mat_pass.sum()) == 350

    summary_pass = compute_investiture_summary(mat_pass, party_ids)
    assert summary_pass.deadlock_prob == 0.0

    # Duplicate party in evaluate_first_ballot must NEVER double-count seats
    dup_fb = evaluate_first_ballot(mat_pass, p_idx, ("PP", "PP"), "Duplicate PP")
    assert dup_fb.parties == ("PP",)
    assert dup_fb.median_seats == 144
    assert dup_fb.prob == 0.0

    # Legitimate exact tie (170 vs 170 with SALF=10) still yields deadlock_prob == 1.0
    mat_tie = mat_pass.copy()
    mat_tie[0, p_idx["PP"]] -= 1
    mat_tie[0, p_idx["SALF"]] += 1
    assert int(mat_tie.sum()) == 350
    summary_tie = compute_investiture_summary(mat_tie, party_ids)
    assert summary_tie.deadlock_prob == 1.0


# ---------------------------------------------------------------------------
# SEC-019: CIS-only poll sets & exclude_cis_headline regional filter
# ---------------------------------------------------------------------------


def test_sec019_cis_only_polls_and_regional_cis_exclusion(tmp_path: Path) -> None:
    cis_only = [
        _make_poll(
            "CIS",
            date(2026, 11, 10),
            date(2026, 11, 14),
            {"PP": 0.28, "PSOE": 0.34, "VOX": 0.14, "FA": 0.07},
            sample_size=4000,
            is_cis=True,
        )
    ]
    # Primary pass with compute_cis_sensitivity=True must not crash on CIS-only poll sets
    res = run_stage1(
        cis_only,
        date(2026, 11, 20),
        engine="ensemble",
        compute_cis_sensitivity=True,
    )
    assert res.n_polls_used == 1
    assert res.cis_sensitivity["with_cis"]["mean_shares"] == (
        res.cis_sensitivity["without_cis"]["mean_shares"]
    )
    assert res.cis_sensitivity["pp_diff_pp"] == 0.0

    # End-to-end simulator must also handle CIS-only national polls cleanly without crashing
    cis_polls_dir = tmp_path / "cis_only_polls"
    cis_polls_dir.mkdir()
    p_cols = ["PP", "PSOE", "VOX", "FA"]
    with (cis_polls_dir / "national_2026.csv").open("w", encoding="utf-8", newline="") as fh:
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
            *p_cols,
        ]
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerow(cis_only[0].to_csv_row(p_cols))
    sim_cis = run_forecast_simulation(
        as_of=date(2026, 11, 20),
        cycle="2026-11",
        engine="ensemble",
        n_sims=100,
        polls_dir=cis_polls_dir,
        write_output=False,
    )
    assert sim_cis.national["stage1_by_mode"]["with_cis"]["ensemble"] == (
        sim_cis.national["stage1_by_mode"]["without_cis"]["ensemble"]
    )

    # Regional CIS polls MUST be excluded when exclude_cis_headline=True in BOTH 2026 & tracker
    as_of_26 = date(2026, 11, 20)
    base_nat = {"PP": 0.31, "PSOE": 0.28, "VOX": 0.18, "FA": 0.06, "OTROS": 0.1619}
    cis_reg_26 = RegionalPollRecord(
        scope_type="province",
        scope_code="28",
        pollster="CIS",
        fieldwork_start=date(2026, 11, 14),
        fieldwork_end=date(2026, 11, 17),
        sample_size=2500,
        is_cis=True,
        party_shares={"PP": 0.18, "PSOE": 0.48, "VOX": 0.14, "FA": 0.08},
    )
    non_cis_reg_26 = RegionalPollRecord(
        scope_type="province",
        scope_code="28",
        pollster="40dB",
        fieldwork_start=date(2026, 11, 14),
        fieldwork_end=date(2026, 11, 17),
        sample_size=2500,
        is_cis=False,
        party_shares={"PP": 0.46, "PSOE": 0.20, "VOX": 0.16, "FA": 0.06},
    )

    p26_empty = project_2026_provinces(
        base_nat, as_of_26, cis_prov={}, regional_polls=[], exclude_cis_headline=True
    )
    p26_cis_ex = project_2026_provinces(
        base_nat, as_of_26, cis_prov={}, regional_polls=[cis_reg_26], exclude_cis_headline=True
    )
    p26_cis_in = project_2026_provinces(
        base_nat, as_of_26, cis_prov={}, regional_polls=[cis_reg_26], exclude_cis_headline=False
    )
    p26_noncis_ex = project_2026_provinces(
        base_nat, as_of_26, cis_prov={}, regional_polls=[non_cis_reg_26], exclude_cis_headline=True
    )
    assert np.allclose(p26_empty.final_matrix, p26_cis_ex.final_matrix, atol=1e-12)
    assert p26_cis_in.districts["28"].final_shares["PSOE"] > (
        p26_cis_ex.districts["28"].final_shares["PSOE"] + 0.01
    )
    assert p26_noncis_ex.districts["28"].regional_poll_weight > 0.0

    # Post-29N tracker provincial projection also honors exclude_cis_headline=True
    as_of_tr = date(2026, 12, 5)
    cis_reg_tr = RegionalPollRecord(
        scope_type="province",
        scope_code="28",
        pollster="CIS",
        fieldwork_start=date(2026, 12, 1),
        fieldwork_end=date(2026, 12, 3),
        sample_size=2500,
        is_cis=True,
        party_shares={"PP": 0.18, "PSOE": 0.48, "VOX": 0.14, "FA": 0.08},
    )
    tr_empty = project_tracker_provinces(
        base_nat, as_of_tr, regional_polls=[], exclude_cis_headline=True
    )
    tr_cis_ex = project_tracker_provinces(
        base_nat, as_of_tr, regional_polls=[cis_reg_tr], exclude_cis_headline=True
    )
    tr_cis_in = project_tracker_provinces(
        base_nat, as_of_tr, regional_polls=[cis_reg_tr], exclude_cis_headline=False
    )
    assert np.allclose(tr_empty.final_matrix, tr_cis_ex.final_matrix, atol=1e-12)
    assert tr_cis_in.districts["28"].regional_poll_weight > 0.0


# ---------------------------------------------------------------------------
# SEC-020: D'Hondt validation, BigInt custom threshold, covariance & ensemble
# ---------------------------------------------------------------------------


def test_sec020_vectorized_dhondt_rejects_negative_and_invalid_threshold() -> None:
    # Negative active float votes (could shrink valid_votes to bypass 3% LOREG barrier)
    with pytest.raises(SchemaValidationError):
        allocate_batch_vectorized(
            np.array([[[0.98, 0.025, -0.50]]], dtype=np.float64), [10]
        )

    # Negative active integer votes (both exact-int <=64 and float64 >64 paths)
    with pytest.raises(SchemaValidationError):
        allocate_batch_vectorized(np.array([[[1000, -5]]], dtype=np.int64), [4])
    neg_large = np.full((70, 1, 2), 1000, dtype=np.int64)
    neg_large[65, 0, 1] = -1
    with pytest.raises(SchemaValidationError):
        allocate_batch_vectorized(neg_large, [4])

    # Negative blanks & invalid thresholds
    with pytest.raises(SchemaValidationError):
        allocate_batch_vectorized(
            np.array([[[0.6, 0.4]]], dtype=np.float64), [4], blank_votes_or_shares=-0.1
        )
    with pytest.raises(SchemaValidationError):
        allocate_batch_vectorized(
            np.array([[[100, 100]]], dtype=np.int64), [4], blank_votes_or_shares=-1
        )
    for bad_thresh in (-0.01, 1.0, 1.5, float("nan"), float("inf")):
        with pytest.raises(SchemaValidationError):
            allocate_batch_vectorized(
                np.array([[[0.6, 0.4]]], dtype=np.float64), [4], threshold=bad_thresh
            )

    # Direct allocate_packed_chunk_inplace rejects negative votes and invalid thresholds
    out = np.zeros((1, 1, 2), dtype=np.int16)
    with pytest.raises(SchemaValidationError):
        allocate_packed_chunk_inplace(
            np.array([[[0.8, -0.2]]], dtype=np.float64),
            out,
            np.array([4], dtype=np.int32),
            np.array([False], dtype=bool),
            [np.array([0, 1], dtype=np.intp)],
        )
    with pytest.raises(SchemaValidationError):
        allocate_packed_chunk_inplace(
            np.array([[[0.8, 0.2]]], dtype=np.float64),
            out,
            np.array([4], dtype=np.int32),
            np.array([False], dtype=bool),
            [np.array([0, 1], dtype=np.intp)],
            threshold=1.0,
        )

    # Legitimate masked-out negative/NaN values remain isolated under errstate(all='raise')
    with np.errstate(all="raise"):
        safe_out = allocate_batch_vectorized(
            np.array([[[float("nan"), 0.96, 0.035, -999.0]]], dtype=np.float64),
            [35],
            active_mask=np.array([[False, True, True, False]]),
            blank_votes_or_shares=0.0,
        )
        assert safe_out[0, 0].tolist() == [0, 34, 1, 0]


def test_sec020_bigint_custom_threshold_exact_without_overflow() -> None:
    big = 10**400
    # 5% exact boundary: B has exactly 5% of 20 * big -> eligible; B-1 -> excluded
    res_pass = allocate_dhondt_loreg(
        {"A": 19 * big, "B": big}, seats=20, threshold=0.05
    )
    assert res_pass.seats == {"A": 19, "B": 1}

    res_fail = allocate_dhondt_loreg(
        {"A": 19 * big + 1, "B": big - 1}, seats=20, threshold=0.05
    )
    assert res_fail.seats == {"A": 20, "B": 0}

    vec_pass = allocate_batch_vectorized(
        np.array([[[19 * big, big]]], dtype=object), [20], threshold=0.05
    )
    assert vec_pass[0, 0].tolist() == [19, 1]


def test_sec020_covariance_config_and_ensemble_weight_validation(tmp_path: Path) -> None:
    # Invalid HierarchicalCovarianceConfig fields rejected directly and via from_dict
    for bad_kwargs in (
        {"student_t_df": float("inf")},
        {"student_t_df": float("nan")},
        {"student_t_df": 2.0},
        {"nat_scale": -0.05},
        {"ccaa_scale": float("nan")},
        {"prov_scale": float("inf")},
        {"stage1_cov_weight": -1.0},
    ):
        with pytest.raises(SchemaValidationError):
            HierarchicalCovarianceConfig(**bad_kwargs)
        with pytest.raises(SchemaValidationError):
            HierarchicalCovarianceConfig.from_dict(bad_kwargs)

    with pytest.raises(SchemaValidationError):
        HierarchicalCovarianceConfig.from_dict({"nat_scale": True})

    # Tampered backtest_summary.json rejected by load_calibrated_config
    committed_bt = get_outputs_dir() / "backtest_summary.json"
    hp_ok, cov_ok = load_calibrated_config(committed_bt)
    assert cov_ok.student_t_df > 2.0
    assert hp_ok.ensemble_weight_kernel >= 0.0

    raw_bt = json.loads(committed_bt.read_text(encoding="utf-8"))
    raw_bt["calibrated_parameters"]["ensemble_weight_kernel"] = -0.5
    bad_bt = tmp_path / "bad_bt.json"
    bad_bt.write_text(json.dumps(raw_bt), encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        load_calibrated_config(bad_bt)

    # combine_stage1_results clamps negative weights BEFORE summing w_tot and rejects NaN/Inf
    polls_26 = load_national_polls(get_polls_dir() / "national_2026.csv")
    k_res = aggregate_kernel(polls_26, BLACKOUT_CUTOFF_DATE_2026)
    ss_res = smooth_state_space(polls_26, BLACKOUT_CUTOFF_DATE_2026)

    comb_neg = combine_stage1_results(k_res, ss_res, w_kernel=-0.5, w_state_space=1.0)
    assert comb_neg.stage1_comparison["weights"] == {"kernel": 0.0, "state_space": 1.0}
    assert abs(sum(comb_neg.mean_shares.values()) + comb_neg.blank_share - 1.0) < 1e-9

    comb_both_neg = combine_stage1_results(k_res, ss_res, w_kernel=-1.0, w_state_space=-2.0)
    assert comb_both_neg.stage1_comparison["weights"] == {"kernel": 0.5, "state_space": 0.5}

    with pytest.raises(ValueError, match="finite"):
        combine_stage1_results(k_res, ss_res, w_kernel=float("nan"), w_state_space=1.0)
    with pytest.raises(ValueError, match="finite"):
        combine_stage1_results(k_res, ss_res, w_kernel=0.5, w_state_space=float("inf"))
