"""Property-based mathematical and schema invariant tests using Hypothesis."""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import make_synthetic_poll
from elecciones.models import allocate_batch_vectorized, allocate_dhondt_loreg
from elecciones.models.kernel_aggregator import filter_polls_as_of
from elecciones.models.provincial import rake_provincial_ipf
from elecciones.schemas import AllocationInput, SchemaValidationError, parse_iso_date


@given(
    votes=st.lists(st.integers(min_value=1_000, max_value=500_000), min_size=3, max_size=7),
    seats=st.integers(min_value=1, max_value=38),
    blank_votes=st.integers(min_value=0, max_value=20_000),
    null_votes=st.integers(min_value=0, max_value=20_000),
)
@settings(max_examples=40, deadline=None)
def test_hypothesis_dhondt_seat_conservation_scale_and_null_irrelevance(
    votes: list[int],
    seats: int,
    blank_votes: int,
    null_votes: int,
) -> None:
    party_votes = {f"P{i}": v for i, v in enumerate(votes)}
    # Guarantee at least one list clears the 3% threshold
    party_votes["P0"] = max(party_votes["P0"], sum(votes) + blank_votes)

    res = allocate_dhondt_loreg(
        party_votes,
        seats=seats,
        blank_votes=blank_votes,
        null_votes=null_votes,
    )
    assert sum(res.seats.values()) == seats
    assert res.valid_votes == sum(party_votes.values()) + blank_votes

    # Null ballots cannot alter valid_votes or seat allocation
    res_zero_null = allocate_dhondt_loreg(
        party_votes,
        seats=seats,
        blank_votes=blank_votes,
        null_votes=0,
    )
    assert res.seats == res_zero_null.seats

    # Integer homogeneity / scale invariance
    res_scaled = allocate_dhondt_loreg(
        {k: v * 7 for k, v in party_votes.items()},
        seats=seats,
        blank_votes=blank_votes * 7,
    )
    assert res.seats == res_scaled.seats


@given(
    seed=st.integers(min_value=1, max_value=10_000),
    seats=st.integers(min_value=1, max_value=35),
    is_city=st.booleans(),
)
@settings(max_examples=30, deadline=None)
def test_hypothesis_vectorized_vs_scalar_dhondt_parity(
    seed: int,
    seats: int,
    *,
    is_city: bool,
) -> None:
    rng = np.random.Generator(np.random.PCG64(seed))
    n_draws = 6
    raw = rng.dirichlet(np.array([3.5, 3.0, 2.0, 1.0, 0.25, 0.08]), size=(n_draws, 1))
    blanks = rng.uniform(0.005, 0.03, size=(n_draws, 1))
    shares = raw * (1.0 - blanks[..., np.newaxis])
    vec = allocate_batch_vectorized(
        shares,
        [seats],
        is_autonomous_city=[is_city],
        blank_votes_or_shares=blanks,
        n_workers=1,
    )
    assert np.all(vec.sum(axis=2) == seats)
    for m in range(n_draws):
        pv = {f"P{j}": float(shares[m, 0, j]) for j in range(6)}
        det = allocate_dhondt_loreg(
            pv,
            seats=seats,
            blank_votes=float(blanks[m, 0]),
            is_autonomous_city=is_city,
        )
        assert vec[m, 0].tolist() == [det.seats[f"P{j}"] for j in range(6)]


@given(
    seed=st.integers(min_value=1, max_value=10_000),
    delta_first=st.floats(min_value=-0.04, max_value=0.04, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=30, deadline=None)
def test_hypothesis_masked_ipf_preserves_zeros_and_simplex(
    seed: int,
    delta_first: float,
) -> None:
    rng = np.random.Generator(np.random.PCG64(seed))
    n_c, n_p = 8, 5
    mask = np.ones((n_c, n_p), dtype=bool)
    mask[0, 3] = False
    mask[1, 4] = False
    mask[5, 2] = False
    blanks = rng.uniform(0.01, 0.025, size=n_c)
    raw = rng.dirichlet(np.array([4.0, 3.5, 2.0, 1.0, 0.6]), size=n_c) * mask
    row_sums = np.maximum(1e-9, raw.sum(axis=1, keepdims=True))
    prior = (raw / row_sums) * (1.0 - blanks)[:, np.newaxis]
    w = rng.uniform(0.05, 0.25, size=n_c)
    w /= w.sum()

    target = (w @ prior).copy()
    target[0] = max(0.05, min(0.55, target[0] + delta_first))
    cand_total = float(np.sum(w * (1.0 - blanks)))
    rem_other = float(target[1:].sum())
    if rem_other > 0:
        target[1:] *= max(0.01, cand_total - target[0]) / rem_other

    out, _err = rake_provincial_ipf(prior, mask, blanks, w, target, n_iters=60)
    assert np.all(out[~mask] == 0.0)
    assert np.allclose(out.sum(axis=1) + blanks, 1.0, atol=1e-9)


@given(
    year=st.integers(min_value=2000, max_value=2035),
    month=st.integers(min_value=1, max_value=12),
    day=st.integers(min_value=1, max_value=28),
)
@settings(max_examples=40, deadline=None)
def test_hypothesis_parse_iso_date_and_datetime_rejection(
    year: int,
    month: int,
    day: int,
) -> None:
    d = date(year, month, day)
    assert parse_iso_date(d) == d
    assert parse_iso_date(d.isoformat()) == d
    dt = datetime(year, month, day, 12, 30)
    with pytest.raises(SchemaValidationError, match="datetime"):
        parse_iso_date(dt)


@given(cutoff_day=st.integers(min_value=5, max_value=20))
@settings(max_examples=20, deadline=None)
def test_hypothesis_filter_polls_as_of_causal_cutoff(cutoff_day: int) -> None:
    as_of = date(2026, 11, cutoff_day)
    polls = [
        make_synthetic_poll(pollster="A", fieldwork_end=date(2026, 11, d))
        for d in range(1, 25)
    ]
    filtered = filter_polls_as_of(polls, as_of)
    assert all(p.fieldwork_end <= as_of for p in filtered)
    assert len(filtered) == cutoff_day


def test_allocation_input_with_otros_as_blank_and_null_votes() -> None:
    inp = AllocationInput(
        cpro="28",
        seats=38,
        party_votes={"PP": 1000, "PSOE": 900, "OTROS": 250},
        blank_votes=50,
        null_votes=25,
    )
    cleaned = inp.with_otros_as_blank()
    assert "OTROS" not in cleaned.party_votes
    assert cleaned.blank_votes == 300
    assert cleaned.null_votes == 25


@given(
    seed=st.integers(min_value=1, max_value=10_000),
    n_sims=st.integers(min_value=5, max_value=35),
    bin_width=st.sampled_from((0.25, 0.5, 1.0)),
)
@settings(max_examples=25, deadline=None)
def test_hypothesis_majority_histogram_partition_and_bins(
    seed: int,
    n_sims: int,
    bin_width: float,
) -> None:
    from elecciones.models import compute_majority_histogram

    rng = np.random.Generator(np.random.PCG64(seed))
    party_ids = ("PP", "UPN_PP", "VOX", "PSOE", "FA", "PNV", "CCA", "JUNTS")
    raw = rng.dirichlet(np.array([4.0, 0.2, 2.5, 3.8, 1.2, 0.4, 0.2, 0.5]), size=n_sims)
    seats = np.rint(raw * 350.0).astype(np.int32)
    # Fix integer rounding residual to exact 350 seats
    for i in range(n_sims):
        diff = 350 - int(seats[i].sum())
        seats[i, int(np.argmax(seats[i]))] += diff

    hist = compute_majority_histogram(seats, raw * 0.99, party_ids, bin_width=bin_width)
    assert hist["n_sims"] == n_sims
    assert sum(c["count"] for c in hist["categories"]) == n_sims
    assert abs(sum(c["prob"] for c in hist["categories"]) - 1.0) < 1e-4
    bin_tot = sum(b["total"] for b in hist["bins"]) + hist["clipped_low"] + hist["clipped_high"]
    assert bin_tot == n_sims
    assert hist["p10_x"] <= hist["median_x"] <= hist["p90_x"]


@given(
    seed=st.integers(min_value=1, max_value=10_000),
    n_sims=st.integers(min_value=5, max_value=35),
    bin_width=st.sampled_from((1, 2, 5)),
)
@settings(max_examples=25, deadline=None)
def test_hypothesis_scenario_simulations_partition_and_threshold_bins(
    seed: int,
    n_sims: int,
    bin_width: int,
) -> None:
    from elecciones.models import compute_scenario_simulations

    rng = np.random.Generator(np.random.PCG64(seed))
    party_ids = ("PP", "UPN_PP", "VOX", "PSOE", "FA", "ERC", "PNV", "CCA", "JUNTS")
    raw = rng.dirichlet(np.array([4.2, 0.2, 2.5, 3.8, 1.2, 0.5, 0.4, 0.2, 0.5]), size=n_sims)
    seats = np.rint(raw * 350.0).astype(np.int32)
    for i in range(n_sims):
        diff = 350 - int(seats[i].sum())
        seats[i, int(np.argmax(seats[i]))] += diff

    scen = compute_scenario_simulations(
        seats, raw * 0.99, party_ids, bin_width=bin_width, max_draws_per_scenario=3
    )
    assert scen["n_sims"] == n_sims
    assert sum(s["count"] for s in scen["scenarios"]) == n_sims
    scen_tot = sum(b["total"] for b in scen["bins"]) + scen["clipped_low"] + scen["clipped_high"]
    assert scen_tot == n_sims
    for s in scen["scenarios"]:
        for dr in s["draws"]:
            assert sum(dr["seats"].values()) == 350
    last_bin = scen["bins"][-1]
    for b in scen["bins"]:
        cnts = b["counts"]
        is_top = b is last_bin
        if b["x1"] < 176 or (b["x1"] == 176 and not is_top):
            assert cnts["gana_psoe_gobierna_pp"] == 0
            assert cnts["no_hay_sorpresas"] == 0
            assert cnts["ola_derecha"] == 0
        elif b["x0"] >= 176 and (b["x1"] < 200 or (b["x1"] == 200 and not is_top)):
            assert cnts["victoria_izquierda"] == 0
            assert cnts["decide_junts"] == 0
            assert cnts["ola_derecha"] == 0
        elif b["x0"] >= 200:
            assert cnts["victoria_izquierda"] == 0
            assert cnts["decide_junts"] == 0
            assert cnts["gana_psoe_gobierna_pp"] == 0
            assert cnts["no_hay_sorpresas"] == 0


@given(
    seed=st.integers(min_value=1, max_value=10_000),
    w_k=st.floats(min_value=-1.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    w_s=st.floats(min_value=-1.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=25, deadline=None)
def test_hypothesis_combine_stage1_results_psd_and_simplex(
    seed: int,
    w_k: float,
    w_s: float,
) -> None:
    from elecciones.models.ensemble import combine_stage1_results
    from elecciones.models.kernel_aggregator import Stage1Result

    rng = np.random.Generator(np.random.PCG64(seed))
    parties = ("PP", "PSOE", "VOX", "OTROS")
    blank = 0.01
    mu_k = rng.dirichlet(np.array([3.5, 3.0, 1.8, 1.7])) * (1.0 - blank)
    mu_s = rng.dirichlet(np.array([3.2, 3.3, 1.7, 1.8])) * (1.0 - blank)
    a_k = rng.normal(0.0, 0.01, size=(4, 4))
    a_s = rng.normal(0.0, 0.01, size=(4, 4))
    cov_k = a_k @ a_k.T
    cov_s = a_s @ a_s.T

    k_res = Stage1Result(
        as_of_date=date(2026, 11, 15),
        target_election_date=date(2026, 11, 29),
        engine="kernel",
        parties=parties,
        mean_shares={p: float(mu_k[i]) for i, p in enumerate(parties)},
        blank_share=blank,
        sd_shares={p: float(np.sqrt(cov_k[i, i])) for i, p in enumerate(parties)},
        cov_shares=cov_k,
        house_effects={},
        reference_pollsters=(),
        n_polls_used=5,
        n_effective_polls=4.0,
        exclude_cis_headline=False,
    )
    ss_res = Stage1Result(
        as_of_date=date(2026, 11, 15),
        target_election_date=date(2026, 11, 29),
        engine="state_space",
        parties=parties,
        mean_shares={p: float(mu_s[i]) for i, p in enumerate(parties)},
        blank_share=blank,
        sd_shares={p: float(np.sqrt(cov_s[i, i])) for i, p in enumerate(parties)},
        cov_shares=cov_s,
        house_effects={},
        reference_pollsters=(),
        n_polls_used=5,
        n_effective_polls=4.0,
        exclude_cis_headline=False,
    )
    comb = combine_stage1_results(k_res, ss_res, w_kernel=w_k, w_state_space=w_s)
    assert abs(sum(comb.mean_shares.values()) + comb.blank_share - 1.0) < 1e-9
    assert np.allclose(comb.cov_shares, comb.cov_shares.T, atol=1e-12)
    assert float(np.linalg.eigvalsh(comb.cov_shares).min()) >= -1e-10

