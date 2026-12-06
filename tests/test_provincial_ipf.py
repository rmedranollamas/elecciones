"""Tests for Milestone 3 Stage 2 52-province IPF, coalition transfers & masks."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np

from elecciones.config import BLACKOUT_CUTOFF_DATE_2026, HISTORICAL_ELECTION_DATES, get_polls_dir
from elecciones.ingest import load_coalition_transfers, load_national_polls, load_regional_polls
from elecciones.models import (
    aggregate_kernel,
    allocate_batch_vectorized,
    compute_pollster_ratings,
    project_2026_provinces,
    project_historical_provinces,
    run_stage1,
    split_sumar_2023_share,
)
from elecciones.schemas import (
    SIMPLEX_TOL,
    RegionalPollRecord,
    district_simplex_sum,
    load_parties_catalog,
)


def test_boe_2026_candidacy_mask_and_upn_pp_merger() -> None:
    polls_26 = load_national_polls(get_polls_dir() / "national_2026.csv")
    ratings = compute_pollster_ratings()
    s1 = run_stage1(
        polls_26,
        BLACKOUT_CUTOFF_DATE_2026,
        engine="ensemble",
        ratings=ratings,
        compute_cis_sensitivity=False,
    )
    proj = project_2026_provinces(
        s1.mean_shares,
        BLACKOUT_CUTOFF_DATE_2026,
        blank_nat=s1.blank_share,
        ratings=ratings,
    )
    parties = load_parties_catalog()

    for cpro, dist in proj.districts.items():
        for pid in parties.party_ids():
            m = parties.get(pid).boe_mask_2026[cpro]
            if m == 0:
                assert dist.prior_shares[pid] == 0.0
                assert dist.pre_shrinkage_ipf_shares[pid] == 0.0
                assert dist.final_shares[pid] == 0.0

        # Exact simplex invariance across all stages
        assert abs(district_simplex_sum(dist.prior_shares, dist.blank_share) - 1.0) <= SIMPLEX_TOL
        assert (
            abs(
                district_simplex_sum(dist.pre_shrinkage_ipf_shares, dist.pre_shrinkage_blank_share)
                - 1.0
            )
            <= SIMPLEX_TOL
        )
        assert abs(district_simplex_sum(dist.final_shares, dist.blank_share) - 1.0) <= SIMPLEX_TOL

    # Unproclaimed parties globally 0
    for zero_p in ("AC", "CUP", "UPL"):
        assert proj.post_shrinkage_national[zero_p] == 0.0

    # Navarre UPN+PP unified candidacy & absence of separate PP list
    nav = proj.districts["31"]
    assert nav.final_shares["PP"] == 0.0
    assert nav.final_shares["UPN_PP"] > 0.20

    # Madrid omits UPN_PP / Compromís-FV / ERC / Junts
    mad = proj.districts["28"]
    for absent in ("UPN_PP", "COMPROMIS_FV", "ERC", "JUNTS"):
        assert mad.final_shares[absent] == 0.0

    # Valencian Community routes Sumar -> Compromís-FV (FA absent)
    val = proj.districts["46"]
    assert val.final_shares["FA"] == 0.0
    assert val.final_shares["COMPROMIS_FV"] > 0.05

    # SC Tenerife seeds VOX cleanly despite 0 Congress ballots in 2023
    tfe = proj.districts["38"]
    assert tfe.prior_shares["VOX"] > 0.05
    assert tfe.final_shares["VOX"] > 0.10


def test_split_sumar_2023_share_conservation_across_zones() -> None:
    parties = load_parties_catalog()
    transfers = load_coalition_transfers()

    zone_samples = [
        ("46", "10", 0.152),  # Valencia (COMPROMIS_FV)
        ("35", "05", 0.105),  # Las Palmas (UPC)
        ("07", "04", 0.165),  # Illes Balears (ARA_MES)
        ("08", "09", 0.141),  # Barcelona (FA, PODEMOS masked out)
        ("41", "01", 0.121),  # Sevilla (FA + ADELANTE + PODEMOS)
        ("44", "02", 0.055),  # Teruel (FA absent -> PODEMOS + TERUEL_EXISTE + PSOE)
        ("51", "18", 0.025),  # Ceuta (FA absent -> PODEMOS + PSOE)
        ("52", "19", 0.030),  # Melilla (FA & PODEMOS absent -> PSOE)
        ("28", "13", 0.155),  # Madrid (general_territory)
    ]
    for cpro, codauto, sumar_share in zone_samples:
        mask_map = {pid: parties.get(pid).boe_mask_2026[cpro] for pid in parties.party_ids()}
        splits = split_sumar_2023_share(cpro, codauto, sumar_share, mask_map, transfers)
        assert abs(sum(splits.values()) - sumar_share) < 1e-12
        for pid, val in splits.items():
            assert val >= 0.0
            assert mask_map[pid] == 1


def test_ipf_marginals_and_deterministic_350_seat_allocation() -> None:
    polls_26 = load_national_polls(get_polls_dir() / "national_2026.csv")
    s1 = run_stage1(
        polls_26,
        BLACKOUT_CUTOFF_DATE_2026,
        engine="kernel",
        compute_cis_sensitivity=False,
    )
    proj = project_2026_provinces(
        s1.mean_shares,
        BLACKOUT_CUTOFF_DATE_2026,
        blank_nat=s1.blank_share,
    )
    assert proj.ipf_max_marginal_err < 1e-6

    for party, targ in proj.target_national.items():
        pre_nat = proj.pre_shrinkage_national[party]
        assert abs(pre_nat - targ) < 1e-6, f"IPF marginal mismatch for {party}: {pre_nat} vs {targ}"

    # Deterministic mean seats across all 52 districts sum strictly to 350
    seats_mean = allocate_batch_vectorized(
        proj.final_matrix[None, :, :],
        proj.seats_vec,
        is_autonomous_city=proj.city_vec,
        blank_votes_or_shares=proj.final_blank[None, :],
        active_mask=proj.active_mask,
    )[0]
    assert int(seats_mean.sum()) == 350
    assert int(seats_mean[:, proj.party_ids.index("AC")].sum()) == 0


def test_regional_poll_as_of_cutoff_prevents_future_leakage() -> None:
    polls_26 = load_national_polls(get_polls_dir() / "national_2026.csv")
    s1 = aggregate_kernel(polls_26, date(2026, 11, 16))
    base_reg = load_regional_polls(get_polls_dir() / "regional_2026.csv")

    future_poll = RegionalPollRecord(
        scope_type="province",
        scope_code="28",
        pollster="40dB",
        fieldwork_start=date(2026, 11, 19),
        fieldwork_end=date(2026, 11, 22),
        sample_size=2800,
        party_shares={"PP": 0.49, "PSOE": 0.19, "VOX": 0.16, "FA": 0.06},
    )

    p_no_future = project_2026_provinces(
        s1.mean_shares,
        date(2026, 11, 16),
        blank_nat=s1.blank_share,
        regional_polls=base_reg,
    )
    p_with_future_blocked = project_2026_provinces(
        s1.mean_shares,
        date(2026, 11, 16),
        blank_nat=s1.blank_share,
        regional_polls=[*base_reg, future_poll],
    )
    assert np.allclose(
        p_no_future.final_matrix, p_with_future_blocked.final_matrix, atol=1e-12
    )

    p_after_pub = project_2026_provinces(
        s1.mean_shares,
        date(2026, 11, 22),
        blank_nat=s1.blank_share,
        regional_polls=[*base_reg, future_poll],
    )
    assert (
        p_after_pub.districts["28"].final_shares["PP"]
        > p_with_future_blocked.districts["28"].final_shares["PP"]
    )


def test_historical_provincial_projection_all_five_cycles() -> None:
    hist_polls = [
        *load_national_polls(get_polls_dir() / "national_2015_2023.csv"),
        *load_national_polls(get_polls_dir() / "national_2026.csv"),
    ]
    for eid, edate in HISTORICAL_ELECTION_DATES.items():
        as_of = date.fromordinal(edate.toordinal() - 1)
        epolls = [p for p in hist_polls if p.election_id == eid]
        s1 = aggregate_kernel(epolls, as_of, election_id=eid, target_election_date=edate)
        proj = project_historical_provinces(eid, s1.mean_shares, as_of)
        assert len(proj.districts) == 52
        assert int(proj.seats_vec.sum()) == 350
        assert proj.ipf_max_marginal_err < 1e-6
        for dist in proj.districts.values():
            simplex = district_simplex_sum(dist.final_shares, dist.blank_share)
            assert abs(simplex - 1.0) <= SIMPLEX_TOL


def test_navarra_split_poll_sums_and_stage2_reanchors_nationwide_totals() -> None:
    polls_26 = load_national_polls(get_polls_dir() / "national_2026.csv")
    as_of = date(2026, 11, 16)
    s1 = run_stage1(polls_26, as_of, engine="ensemble", compute_cis_sensitivity=False)

    # 1. Stage 2 re-anchoring preserves nationwide Stage 1 totals cleanly (<= 0.0005 = 0.05 pp)
    p_pre = project_2026_provinces(s1.mean_shares, as_of, apply_shrinkage=False)
    p_post = project_2026_provinces(s1.mean_shares, as_of, apply_shrinkage=True)
    for party in ("PSOE", "VOX", "FA", "PODEMOS", "SALF", "OTROS"):
        assert (
            abs(p_post.post_shrinkage_national[party] - p_pre.pre_shrinkage_national[party])
            < 5e-4
        )
    duo_pre = p_pre.pre_shrinkage_national["PP"] + p_pre.pre_shrinkage_national["UPN_PP"]
    duo_post = p_post.post_shrinkage_national["PP"] + p_post.post_shrinkage_national["UPN_PP"]
    assert abs(duo_post - duo_pre) < 5e-4

    # 2. A Navarra poll reporting separate PP + UPN shares MUST sum them (not average to half)
    split_nav_poll = RegionalPollRecord(
        scope_type="ccaa",
        scope_code="15",
        pollster="Gizaker",
        fieldwork_start=date(2026, 11, 12),
        fieldwork_end=date(2026, 11, 15),
        sample_size=3000,
        party_shares={"PP": 0.24, "UPN": 0.20, "PSOE": 0.21, "EH_BILDU": 0.16, "VOX": 0.07},
    )
    p_split = project_2026_provinces(
        s1.mean_shares,
        as_of,
        regional_polls=[split_nav_poll],
        cis_prov={},
    )
    merged_equiv_poll = RegionalPollRecord(
        scope_type="ccaa",
        scope_code="15",
        pollster="Gizaker",
        fieldwork_start=date(2026, 11, 12),
        fieldwork_end=date(2026, 11, 15),
        sample_size=3000,
        party_shares={"UPN_PP": 0.44, "PSOE": 0.21, "EH_BILDU": 0.16, "VOX": 0.07},
    )
    p_merged = project_2026_provinces(
        s1.mean_shares,
        as_of,
        regional_polls=[merged_equiv_poll],
        cis_prov={},
    )
    assert np.allclose(p_split.final_matrix, p_merged.final_matrix, atol=1e-10)


def test_stage2_weight_normalization_aragon_cha_and_madrid_ie_exclusion() -> None:
    polls_26 = load_national_polls(get_polls_dir() / "national_2026.csv")
    as_of = date(2026, 11, 16)
    s1 = run_stage1(polls_26, as_of, engine="ensemble", compute_cis_sensitivity=False)

    # 1. Properly normalized weights keep cis_weight + regional_poll_weight strictly inside [0, 1)
    proj = project_2026_provinces(s1.mean_shares, as_of)
    for dist in proj.districts.values():
        assert 0.0 <= dist.cis_weight < 1.0
        assert 0.0 <= dist.regional_poll_weight < 1.0
        assert dist.cis_weight + dist.regional_poll_weight < 1.0

    # 2. Unproclaimed push poll >6% (e.g. Madrid IE) is ignored, whereas Aragón CHA updates Zaragoza
    ie_push = RegionalPollRecord(
        scope_type="ccaa",
        scope_code="13",
        pollster="TestPoll",
        fieldwork_start=date(2026, 11, 12),
        fieldwork_end=date(2026, 11, 15),
        sample_size=2000,
        party_shares={"PP": 0.25, "PSOE": 0.45, "VOX": 0.14, "IE": 0.12},
    )
    p_base = project_2026_provinces(
        s1.mean_shares, as_of, regional_polls=[], cis_prov={}
    )
    p_push = project_2026_provinces(
        s1.mean_shares, as_of, regional_polls=[ie_push], cis_prov={}
    )
    assert np.allclose(p_base.final_matrix, p_push.final_matrix, atol=1e-12)

    aragon_cha = RegionalPollRecord(
        scope_type="ccaa",
        scope_code="02",
        pollster="TestPoll",
        fieldwork_start=date(2026, 11, 12),
        fieldwork_end=date(2026, 11, 15),
        sample_size=2000,
        party_shares={"PP": 0.34, "PSOE": 0.25, "VOX": 0.18, "CHA": 0.12},
    )
    p_cha = project_2026_provinces(
        s1.mean_shares, as_of, regional_polls=[aragon_cha], cis_prov={}
    )
    assert p_cha.districts["50"].final_shares["FA"] > p_base.districts["50"].final_shares["FA"]
    assert p_cha.districts["44"].final_shares["FA"] == 0.0


def test_tracker_provinces_seeded_from_29n_and_no_cis3584() -> None:
    from elecciones.ingest import load_congress_results
    from elecciones.models.kernel_aggregator import build_29n_baseline_poll
    from elecciones.models.provincial import project_tracker_provinces

    as_of = date(2026, 12, 5)
    anchor = build_29n_baseline_poll()
    s1 = run_stage1(
        [anchor],
        as_of,
        engine="ensemble",
        election_id="next",
        compute_cis_sensitivity=False,
    )

    # Pre-29N regional poll must be ignored; post-29N regional poll should take effect
    stale_reg = RegionalPollRecord(
        scope_type="province",
        scope_code="28",
        pollster="TestPoll",
        fieldwork_start=date(2026, 11, 10),
        fieldwork_end=date(2026, 11, 12),
        sample_size=2500,
        party_shares={"PP": 0.55, "PSOE": 0.15, "VOX": 0.15},
    )
    fresh_reg = RegionalPollRecord(
        scope_type="province",
        scope_code="28",
        pollster="TestPoll",
        fieldwork_start=date(2026, 12, 1),
        fieldwork_end=date(2026, 12, 4),
        sample_size=2500,
        party_shares={"PP": 0.45, "PSOE": 0.22, "VOX": 0.16, "FA": 0.08},
    )

    proj_base = project_tracker_provinces(
        s1.mean_shares, as_of, blank_nat=s1.blank_share, regional_polls=[stale_reg]
    )
    assert proj_base.election_id == "next"
    assert len(proj_base.districts) == 52
    assert int(proj_base.seats_vec.sum()) == 350
    for dist in proj_base.districts.values():
        assert dist.cis_weight == 0.0
        assert dist.regional_poll_weight == 0.0
        assert abs(district_simplex_sum(dist.final_shares, dist.blank_share) - 1.0) <= SIMPLEX_TOL

    # Madrid 29-N observed PSOE/PP shares preserved cleanly when no fresh regional poll exists
    c26_madrid = {r.cpro: r for r in load_congress_results("2026-11")}["28"]
    mad_pp_actual = c26_madrid.party_votes["PP"] / c26_madrid.validos
    assert abs(proj_base.districts["28"].final_shares["PP"] - mad_pp_actual) < 0.01

    proj_fresh = project_tracker_provinces(
        s1.mean_shares, as_of, blank_nat=s1.blank_share, regional_polls=[fresh_reg]
    )
    assert proj_fresh.districts["28"].regional_poll_weight > 0.0
    assert (
        proj_fresh.districts["28"].final_shares["PP"]
        > proj_base.districts["28"].final_shares["PP"]
    )


def test_build_ipf_national_targets_preserves_explicit_upn_pp() -> None:
    from elecciones.models.provincial import build_ipf_national_targets

    party_ids = ("PP", "PSOE", "UPN_PP", "OTROS")
    prior = np.array([[0.32, 0.28, 0.006, 0.384]], dtype=np.float64)
    w = np.array([1.0], dtype=np.float64)
    targets, _ = build_ipf_national_targets(
        party_ids,
        prior,
        w,
        {"PP": 0.30, "PSOE": 0.27, "UPN_PP": 0.004},
        blank_nat=0.01,
        election_id="next",
    )
    assert abs(targets["PP"] - 0.30) < 1e-9
    assert abs(targets["UPN_PP"] - 0.004) < 1e-9
    assert abs(sum(targets.values()) - 0.99) < 1e-9


def test_canon_regional_poll_party_sumar_subnational_splits() -> None:
    from elecciones.models.provincial import _canon_regional_poll_party

    full_mask = {
        "PP": 1,
        "UPN_PP": 1,
        "PSOE": 1,
        "FA": 1,
        "COMPROMIS_FV": 1,
        "UPC": 1,
        "ARA_MES": 1,
        "ADELANTE": 1,
    }
    # Valencia ("10"): SUMAR -> COMPROMIS_FV unless COMPROMIS_FV already explicit
    no_exp = {
        "has_explicit_fa": False,
        "has_explicit_fv": False,
        "has_explicit_adelante": False,
        "has_explicit_upc": False,
    }
    assert _canon_regional_poll_party("SUMAR", "10", full_mask, **no_exp) == {
        "COMPROMIS_FV": 0.90
    }
    assert _canon_regional_poll_party(
        "SUMAR", "10", full_mask, **{**no_exp, "has_explicit_fv": True}
    ) == {"FA": 0.82}

    # Canarias ("05"): SUMAR -> UPC unless UPC explicit; NC -> UPC
    assert _canon_regional_poll_party("SUMAR", "05", full_mask, **no_exp) == {"UPC": 0.85}
    assert _canon_regional_poll_party("NC", "05", full_mask, **no_exp) == {"UPC": 1.0}

    # Balears ("04"): SUMAR -> ARA_MES
    assert _canon_regional_poll_party("SUMAR", "04", full_mask, **no_exp) == {"ARA_MES": 0.85}

    # Andalucía ("01"): SUMAR -> FA + ADELANTE (or FA only if ADELANTE explicit)
    assert _canon_regional_poll_party("SUMAR", "01", full_mask, **no_exp) == {
        "FA": 0.62,
        "ADELANTE": 0.25,
    }
    assert _canon_regional_poll_party(
        "SUMAR", "01", full_mask, **{**no_exp, "has_explicit_adelante": True}
    ) == {"FA": 0.62}

    # Cataluña ("09") and general territory ("13")
    assert _canon_regional_poll_party("SUMAR", "09", full_mask, **no_exp) == {"FA": 0.95}
    assert _canon_regional_poll_party("SUMAR", "13", full_mask, **no_exp) == {"FA": 0.82}
    assert (
        _canon_regional_poll_party(
            "SUMAR", "13", full_mask, **{**no_exp, "has_explicit_fa": True}
        )
        == {}
    )


def test_provincial_edge_cases_normalizers_fallbacks_and_tracker_csv(tmp_path: Path) -> None:
    import csv

    import pytest

    from elecciones.config import get_elections_dir, get_metadata_dir
    from elecciones.ingest import load_congress_results
    from elecciones.models.provincial import (
        _exact_normalize_row,
        build_2026_composite_prior,
        project_tracker_provinces,
        shrink_provinces_with_cis_and_regional_polls,
    )
    from elecciones.schemas import SchemaValidationError, load_constituencies_catalog

    # 1. _exact_normalize_row error & zero-sum uniform fallback
    with pytest.raises(SchemaValidationError, match="blank_share"):
        _exact_normalize_row(np.array([0.5, 0.5]), np.array([True, True]), 1.0)
    with pytest.raises(SchemaValidationError, match="Zero active parties"):
        _exact_normalize_row(np.array([0.5, 0.5]), np.array([False, False]), 0.01)
    unif = _exact_normalize_row(np.array([0.0, 0.0, 9.0]), np.array([True, True, False]), 0.02)
    assert np.allclose(unif, np.array([0.49, 0.49, 0.0]), atol=1e-12)

    # 2. split_sumar_2023_share edge cases: <=0, Navarra 31, generic recips, empty active mask
    transfers = load_coalition_transfers()
    assert split_sumar_2023_share("28", "13", 0.0, {"FA": 1}, transfers) == {}
    nav_split = split_sumar_2023_share(
        "31", "15", 0.10, {"UPN_PP": 1, "FA": 1, "PODEMOS": 1, "PSOE": 1},
        {"sumar_2023_split": {"general_territory": {"FA": 0.6, "PODEMOS": 0.2, "PP": 0.2}}},
    )
    assert abs(sum(nav_split.values()) - 0.10) < 1e-12
    assert nav_split.get("UPN_PP", 0.0) > 0.0
    gen_recip = split_sumar_2023_share(
        "28", "13", 0.10, {"PSOE": 1, "PP": 1},
        {"sumar_2023_split": {"general_territory": {"FA": 0.7, "PODEMOS": 0.3}}},
    )
    assert gen_recip == {"PSOE": pytest.approx(0.10)}
    assert split_sumar_2023_share("28", "13", 0.10, {"PP": 0, "PSOE": 0}, transfers) == {}

    # 3. build_2026_composite_prior with empty ep24 & cis_prov + regional_2024_2026 adjustment
    consts = load_constituencies_catalog(get_metadata_dir() / "constituencies_2026.json")
    parties = load_parties_catalog(get_metadata_dir() / "parties_2026.json")
    c23 = {r.cpro: r for r in load_congress_results("2023-07", elections_dir=get_elections_dir())}
    prior, blanks, turns, censo = build_2026_composite_prior(
        consts,
        parties,
        c23_by_cpro=c23,
        ep24_by_cpro={},
        cis_prov={},
        transfers=transfers,
        reg_elec_ccaa={"12": {"BNG": 0.31}},
        reg_elec_prov={"08": {"ERC": 0.21, "JUNTS": 0.22}},
    )
    assert prior.shape == (52, len(parties.party_ids()))
    assert np.allclose(prior.sum(axis=1) + blanks, 1.0, atol=1e-9)
    assert np.all(turns > 0.3) and np.all(censo > 0)

    # 4. shrink_provinces_with_cis_and_regional_polls skips, wave dedup & partisan discount
    from typing import Any

    p_ids = parties.party_ids()
    mask = np.array(parties.mask_matrix(), dtype=bool)
    w_t = censo / float(censo.sum())
    bad_cis: dict[str, dict[str, Any]] = {
        "28": {"n_realized": 0, "debias_shares": {"PP": 0.4}},
        "99": {"n_realized": 50},
    }
    as_of = date(2026, 11, 20)
    reg_polls = [
        # CCAA poll that gets skipped because a province poll from same wave exists in codauto "02"
        RegionalPollRecord(
            scope_type="ccaa",
            scope_code="02",
            pollster="Sigma Dos",
            fieldwork_start=date(2026, 11, 14),
            fieldwork_end=date(2026, 11, 16),
            sample_size=1200,
            party_shares={"PP": 0.35, "PSOE": 0.27, "VOX": 0.16},
        ),
        RegionalPollRecord(
            scope_type="province",
            scope_code="50",
            pollster="Sigma Dos",
            fieldwork_start=date(2026, 11, 14),
            fieldwork_end=date(2026, 11, 16),
            sample_size=800,
            party_shares={"PP": 0.36, "PSOE": 0.28, "VOX": 0.15},
        ),
        # Unmapped-only province poll (zero party_den) & partisan internal pollster
        RegionalPollRecord(
            scope_type="province",
            scope_code="52",
            pollster="40dB",
            fieldwork_start=date(2026, 11, 14),
            fieldwork_end=date(2026, 11, 16),
            sample_size=800,
            party_shares={"UNLISTED_PARTY": 0.04},
        ),
        RegionalPollRecord(
            scope_type="province",
            scope_code="28",
            pollster="PP",
            fieldwork_start=date(2026, 11, 14),
            fieldwork_end=date(2026, 11, 16),
            sample_size=1000,
            party_shares={"PP": 0.45, "PSOE": 0.25},
        ),
        RegionalPollRecord(
            scope_type="ccaa",
            scope_code="17",
            pollster="GAD3",
            fieldwork_start=date(2026, 11, 14),
            fieldwork_end=date(2026, 11, 16),
            sample_size=800,
            party_shares={"UNLISTED_PARTY": 0.04},
        ),
    ]
    shrunk, cis_w, reg_w = shrink_provinces_with_cis_and_regional_polls(
        prior,
        mask,
        blanks,
        w_t,
        p_ids,
        consts,
        as_of,
        cis_prov=bad_cis,
        regional_polls=reg_polls,
    )
    assert np.all(cis_w == 0.0)
    assert reg_w[49] > 0.0  # Zaragoza ("50") updated
    assert np.allclose(shrunk.sum(axis=1) + blanks, 1.0, atol=1e-9)

    # 5. project_tracker_provinces reads regional_tracker.csv when regional_polls=None
    polls_dir = tmp_path / "polls"
    polls_dir.mkdir()
    reg_tr_csv = polls_dir / "regional_tracker.csv"
    cols = [
        "scope_type", "scope_code", "pollster", "media", "fieldwork_start",
        "fieldwork_end", "pub_date", "sample_size", "is_cis", "PP", "PSOE", "VOX",
    ]
    with reg_tr_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerow(
            {
                "scope_type": "province",
                "scope_code": "28",
                "pollster": "40dB",
                "media": "El País",
                "fieldwork_start": "2026-12-01",
                "fieldwork_end": "2026-12-03",
                "pub_date": "2026-12-04",
                "sample_size": "2000",
                "is_cis": "false",
                "PP": "46.0",
                "PSOE": "22.0",
                "VOX": "15.0",
            }
        )
    proj_tr = project_tracker_provinces(
        {"PP": 0.33, "PSOE": 0.27, "VOX": 0.16, "FA": 0.06},
        date(2026, 12, 5),
        polls_dir=polls_dir,
        regional_polls=None,
    )
    assert proj_tr.districts["28"].regional_poll_weight > 0.0

    # 6. project_historical_provinces 2015-12 with regional parties omitted from stage1_mean
    proj_15 = project_historical_provinces(
        "2015-12",
        {"PP": 0.29, "PSOE": 0.22, "PODEMOS": 0.14, "CS": 0.14},
        date(2015, 12, 19),
    )
    assert proj_15.districts["46"].final_shares["PODEMOS"] > 0.10
    assert proj_15.districts["08"].final_shares["ERC"] > 0.05



