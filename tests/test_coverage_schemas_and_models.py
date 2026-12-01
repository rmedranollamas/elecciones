"""Comprehensive unit tests for P3 schemas, D'Hondt edge paths, and dashboard helpers."""

from __future__ import annotations

import csv
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from elecciones.models.dhondt import allocate_batch_vectorized, allocate_dhondt_loreg
from elecciones.schemas import (
    ALL_CPROS,
    AllocationInput,
    BacktestSummary,
    BatchAllocationResult,
    Constituency,
    ConstituencyElectionResult,
    ConstituencyForecast,
    ForecastBundle,
    ForecastMetadata,
    InvestitureSummary,
    LastSeatBattle,
    ManualPollOverlay,
    PactProbability,
    PartiesCatalog,
    PartyConstituencyProjection,
    PartyNationalSeats,
    PartySpec,
    PollRecord,
    PollsterRatingRecord,
    QuotientEntry,
    RegionalPollRecord,
    RunnerUpGap,
    SchemaValidationError,
    SeatSlot,
    SecondBallotScenario,
    SenateSpec,
    SubdistrictSenateSpec,
    ThresholdExhaustionError,
    VoteShareInterval,
    classify_seat_tier,
    district_simplex_sum,
    normalize_codauto,
    normalize_cpro,
    parse_bool_token,
    parse_iso_date,
    pct_to_share,
    share_to_pct,
)
from elecciones.viz.dashboard import (
    _format_es_date,
    _format_es_date_range,
    _format_es_datetime,
    _load_ratings_csv,
    generate_dashboard,
)


def test_schemas_primitives_and_roundtrips(tmp_path: Path) -> None:
    assert normalize_cpro(1) == "01"
    assert normalize_cpro("52") == "52"
    with pytest.raises(SchemaValidationError, match="out of"):
        normalize_cpro("99")
    assert normalize_codauto("09") == "09"
    with pytest.raises(SchemaValidationError, match="out of"):
        normalize_codauto("00")
    assert parse_bool_token("yes", "flag") is True
    assert parse_bool_token("0", "flag") is False
    with pytest.raises(SchemaValidationError, match="Invalid boolean"):
        parse_bool_token("maybe", "flag")
    assert pct_to_share(25.0) == pytest.approx(0.25)
    assert share_to_pct(0.25) == pytest.approx(25.0)
    with pytest.raises(SchemaValidationError, match=r"150\.0"):
        pct_to_share(150.0)
    with pytest.raises(SchemaValidationError, match="ISO"):
        parse_iso_date("2026/11/29")
    assert classify_seat_tier(1.0) == "seguro"
    assert classify_seat_tier(0.85) == "probable"
    assert classify_seat_tier(0.30) == "en_juego"
    assert classify_seat_tier(0.10) == "remoto"
    assert classify_seat_tier(0.01) is None
    assert district_simplex_sum({"PP": 0.9}, 0.1) == pytest.approx(1.0)

    sub = SubdistrictSenateSpec(
        id="07-MALLORCA", name="Mallorca", direct_seats=3, max_votes_per_ballot=2
    )
    assert SubdistrictSenateSpec.from_dict(sub.to_dict()) == sub
    sen = SenateSpec(direct_seats=3, max_votes_per_ballot=2, subdistricts=(sub,))
    with pytest.raises(SchemaValidationError, match="must be in"):
        SenateSpec(direct_seats=2, max_votes_per_ballot=3)
    with pytest.raises(SchemaValidationError, match="direct_seats"):
        SenateSpec(direct_seats=4, max_votes_per_ballot=2, subdistricts=(sub,))

    con = Constituency(
        cpro="07",
        name="Illes Balears",
        short_name="Baleares",
        codauto="04",
        ccaa_name="Illes Balears",
        district_type="province",
        threshold=0.03,
        seats_2019=8,
        seats_2023=8,
        seats_2026=8,
        senate=sen,
        cartogram_row=5,
        cartogram_col=9,
        censo_2023=800_000,
        validos_2023=500_000,
    )
    assert Constituency.from_dict(con.to_dict()).cpro == "07"
    with pytest.raises(SchemaValidationError, match="validos_2023"):
        Constituency(
            cpro="07",
            name="Illes Balears",
            short_name="Baleares",
            codauto="04",
            ccaa_name="Illes Balears",
            district_type="province",
            threshold=0.03,
            seats_2019=8,
            seats_2023=8,
            seats_2026=8,
            senate=sen,
            cartogram_row=5,
            cartogram_col=9,
            censo_2023=100,
            validos_2023=-1,
        )

    ps = PartySpec(
        id="PP",
        name="Partido Popular",
        short_name="PP",
        color="#0055A7",
        national_group="PP",
        bloc="right",
        boe_mask_2026={c: 1 for c in ALL_CPROS},
        aliases=("PP",),
    )
    assert PartySpec.from_dict(ps.to_dict()).id == "PP"
    pcat = PartiesCatalog(parties=(ps,))
    pcat_path = tmp_path / "parties.json"
    pcat.save_json(pcat_path)
    assert PartiesCatalog.load_json(pcat_path).party_ids() == ("PP",)
    assert pcat.mask_matrix(ALL_CPROS)[0] == [1]

    poll = PollRecord(
        election_id="2026-11",
        pollster="Sigma Dos",
        media="El Mundo",
        fieldwork_start=date(2026, 11, 10),
        fieldwork_end=date(2026, 11, 12),
        pub_date=date(2026, 11, 13),
        sample_size=1200,
        turnout=0.70,
        is_cis=False,
        party_shares={"PP": 0.35, "PSOE": 0.29},
    )
    assert poll.party_percentages()["PP"] == pytest.approx(35.0)
    assert PollRecord.from_dict(poll.to_dict()).pollster == "Sigma Dos"
    ov = ManualPollOverlay(action="override", poll=poll)
    ov_back = ManualPollOverlay.from_csv_row(
        {
            "action": "override",
            "election_id": "2026-11",
            "pollster": "Sigma Dos",
            "media": "El Mundo",
            "fieldwork_start": "2026-11-10",
            "fieldwork_end": "2026-11-12",
            "sample_size": "1200",
            "turnout": "70",
            "is_cis": "0",
            "PP": "35",
            "PSOE": "29",
        }
    )
    assert ov_back.action == ov.action

    reg = RegionalPollRecord(
        scope_type="province",
        scope_code="28",
        pollster="GAD3",
        fieldwork_start=date(2026, 10, 1),
        fieldwork_end=date(2026, 10, 5),
        party_shares={"PP": 0.42},
    )
    assert RegionalPollRecord.from_dict(reg.to_dict()).scope_code == "28"

    cer = ConstituencyElectionResult(
        election_id="2023-07",
        cpro="51",
        constituency="Ceuta",
        seats=1,
        censo=60_000,
        votantes=35_000,
        nulos=500,
        validos=34_500,
        blancos=500,
        party_votes={"PP": 18_000, "PSOE": 16_000},
        party_seats={"PP": 1, "PSOE": 0},
    )
    inp = cer.to_allocation_input()
    assert inp.is_autonomous_city is True and inp.valid_votes == 34_500
    assert cer.to_csv_row(["PP", "PSOE"])["votes_PP"] == 18000

    qe = QuotientEntry(party="PP", divisor=1, quotient=18000.0, won=True, global_rank=1)
    ru = RunnerUpGap(party="PSOE", vote_gap_pp=5.8, vote_gap_abs=2001)
    lsb = LastSeatBattle(holder="PP", cutoff_quotient=18000.0, runners_up=(ru,))
    ss = SeatSlot(party="PP", rank=1, prob=1.0, tier="seguro")
    pns = PartyNationalSeats(
        mean=140.0,
        median=140,
        p5=120,
        p10=128,
        p90=152,
        p95=158,
        seguros=115,
        probables=15,
        en_juego=12,
    )
    cns = VoteShareInterval(mean=0.35, median=0.35, p5=0.31, p10=0.32, p90=0.38, p95=0.39)
    pcp = PartyConstituencyProjection(
        vote_share_mean=0.45,
        vote_share_p10=0.40,
        vote_share_p90=0.50,
        seats_mean=1.0,
        seats_median=1,
        seats_p5=1,
        seats_p10=1,
        seats_p90=1,
        seats_p95=1,
        seguros=1,
        probables=0,
        en_juego=0,
        prob_at_least_one=0.95,
    )
    cf = ConstituencyForecast(
        cpro="51",
        name="Ceuta",
        codauto="18",
        seats_2026=1,
        turnout_mean=0.55,
        blank_share=0.01,
        pre_shrinkage_ipf_shares={"PP": 0.45, "PSOE": 0.54},
        final_shares={"PP": 0.45, "PSOE": 0.54},
        party_projections={"PP": pcp},
        seat_slots=(ss,),
        dhondt_quotients={"PP": [18000.0]},
        last_seat_battle=lsb,
        pre_shrinkage_blank_share=0.01,
    )
    pp = PactProbability(
        label="PP+Vox", parties=("PP", "VOX"), prob=0.55, median_seats=176, p10=165, p90=188
    )
    sbs = SecondBallotScenario(
        label="PP minority",
        yes=("PP",),
        no=("PSOE",),
        abstain=("VOX",),
        prob=0.45,
        median_margin=5,
    )
    inv = InvestitureSummary(
        first_ballot={"pp_vox": pp}, second_ballot={"pp_min": sbs}, deadlock_prob=0.1
    )
    fm = ForecastMetadata(
        generated_at=datetime(2026, 11, 23, 12, 0).isoformat(),
        as_of_date="2026-11-23",
        election_date="2026-11-29",
        n_sims=100,
        seed=42,
        engine="ensemble",
        exclude_cis_headline=False,
        blackout_active=False,
        simulation_runtime_ms=12.5,
    )
    with pytest.raises(SchemaValidationError, match="52 districts"):
        ForecastBundle(
            metadata=fm,
            national={"vote_shares": {"PP": cns.to_dict()}, "seats": {"PP": pns.to_dict()}},
            tier_totals={"seguros": 1, "probables": 0, "en_juego": 0},
            trend_series={},
            constituencies=(cf,),
            battlegrounds=[],
            investiture=inv,
        )

    real_fb = ForecastBundle.load_json(Path("data/outputs/forecast_29n.json"))
    fb_path = tmp_path / "fc.json"
    real_fb.save_json(fb_path)
    assert ForecastBundle.load_json(fb_path).metadata.engine == real_fb.metadata.engine

    bt_back = BacktestSummary.load_json(Path("data/outputs/backtest_summary.json"))
    assert bt_back.total_seats > 0
    pr = PollsterRatingRecord(
        pollster="Sigma Dos",
        n_elections=4,
        n_polls_2026=10,
        shrunk_mae=1.2,
        grade="A",
        grade_weight=1.0,
        herding_ratio=0.95,
        herding_penalty=1.0,
        delta_PP=0.1,
        delta_PSOE=-0.1,
        delta_VOX=0.0,
        delta_FA=0.0,
        delta_PODEMOS=0.0,
    )
    assert PollsterRatingRecord.from_dict(pr.to_dict()).grade == "A"
    assert qe.won is True
    bar = BatchAllocationResult.from_results(
        [
            allocate_dhondt_loreg({"PP": 1000, "PSOE": 900}, seats=3, cpro="28")
        ]
    )
    assert bar.total_seats == 3


def test_dhondt_exact_bigint_uint64_exhaustion_and_sorteo() -> None:
    # > 2**53 integer exact arithmetic path (object dtype + uint64)
    big = (1 << 54) + 123
    res_obj = allocate_batch_vectorized(
        np.array([[[big, big // 2]]], dtype=object),
        [3],
        n_workers=1,
    )
    assert res_obj[0, 0].tolist() == [2, 1]

    res_u64 = allocate_batch_vectorized(
        np.array([[[5_000_000_000_000_001, 2_500_000_000_000_000]]], dtype=np.uint64),
        [3],
        n_workers=1,
    )
    assert res_u64[0, 0].tolist() == [2, 1]

    # Sort tied lists with deterministic PRNG
    rng = np.random.Generator(np.random.PCG64(99))
    tied_vec = allocate_batch_vectorized(
        np.array([[[0.5, 0.5]]]),
        [3],
        sorteo_rng=rng,
        n_workers=1,
    )
    assert int(tied_vec.sum()) == 3

    # Threshold exhaustion raises when configured
    with pytest.raises(ThresholdExhaustionError):
        allocate_dhondt_loreg(
            {"A": 10, "B": 10},
            seats=3,
            blank_votes=1000,
            raise_on_exhaustion=True,
        )

    # Zero valid votes raises SchemaValidationError cleanly
    with pytest.raises(SchemaValidationError, match="valid_votes"):
        allocate_dhondt_loreg({"A": 0, "B": 0}, seats=3, blank_votes=0)


def test_dashboard_helpers_and_scorecard_override(tmp_path: Path) -> None:
    assert _format_es_date(None) == "—"
    assert _format_es_date("not-a-date") == "not-a-date"
    assert _format_es_date("2026-11-19") == "19 nov 2026"
    assert _format_es_date_range(None, None) == "—"
    assert _format_es_date_range("2026-11-10", "2026-11-10") == "10 nov 2026"
    assert _format_es_date_range("2026-11-10", "2026-11-12") == "10–12 nov 2026"
    assert _format_es_date_range("2026-10-30", "2026-11-02") == "30 oct–2 nov 2026"
    assert _format_es_date_range("2025-12-30", "2026-01-03") == "30 dic 2025–3 ene 2026"
    assert "CET" in _format_es_datetime("2026-11-23T12:00:00+01:00")
    assert "CEST" in _format_es_datetime("2026-07-01T12:00:00+02:00")

    ratings_csv = tmp_path / "ratings.csv"
    with ratings_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "pollster", "n_elections", "n_polls_2026", "shrunk_mae", "grade",
                "grade_weight", "herding_ratio", "herding_penalty",
                "delta_PP", "delta_PSOE", "delta_VOX", "delta_FA", "delta_PODEMOS",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                "pollster": "Sigma Dos",
                "n_elections": "4",
                "n_polls_2026": "10",
                "shrunk_mae": "1.1",
                "grade": "A",
                "grade_weight": "1.0",
                "herding_ratio": "0.95",
                "herding_penalty": "1.0",
                "delta_PP": "0.0",
                "delta_PSOE": "0.0",
                "delta_VOX": "0.0",
                "delta_FA": "0.0",
                "delta_PODEMOS": "0.0",
            }
        )
    loaded = _load_ratings_csv(ratings_csv, [])
    assert loaded[0]["pollster"] == "Sigma Dos"

    out_html = tmp_path / "dash_with_ratings.html"
    generate_dashboard(ratings_path=ratings_csv, output_path=out_html)
    assert out_html.is_file()


def test_dhondt_3d_mask_1d_blanks_custom_threshold_and_schema_errors(tmp_path: Path) -> None:
    # 1. 3D active_mask + 1D blank_votes_or_shares + custom threshold=0.05 in scalar & vec
    arr = np.array([[[0.50, 0.40, 0.04], [0.60, 0.30, 0.04]]])
    mask_3d = np.array([[[True, True, False], [True, True, True]]])
    out_3d = allocate_batch_vectorized(
        arr,
        [4, 4],
        active_mask=mask_3d,
        blank_votes_or_shares=np.array([0.06, 0.06]),
        threshold=0.05,
        n_workers=1,
    )
    assert int(out_3d[0, 0, 2]) == 0 and out_3d.sum() == 8

    # Custom integer threshold (5% instead of 3%)
    res_cust = allocate_dhondt_loreg(
        {"A": 950, "B": 49}, seats=4, blank_votes=1, threshold=0.05
    )
    assert res_cust.seats["A"] == 4 and res_cust.seats["B"] == 0

    # Float threshold exhaustion raising ThresholdExhaustionError
    with pytest.raises(ThresholdExhaustionError):
        allocate_dhondt_loreg(
            {"A": 0.01, "B": 0.01},
            seats=3,
            blank_votes=0.98,
            threshold=0.05,
            raise_on_exhaustion=True,
        )

    # Shape error checks in allocate_batch_vectorized
    with pytest.raises(SchemaValidationError, match="is_autonomous_city"):
        allocate_batch_vectorized(arr, [4, 4], is_autonomous_city=[True])
    with pytest.raises(SchemaValidationError, match="blank_votes_or_shares"):
        allocate_batch_vectorized(arr, [4, 4], blank_votes_or_shares=np.array([0.01]))
    with pytest.raises(SchemaValidationError, match="active_mask"):
        allocate_batch_vectorized(arr, [4, 4], active_mask=np.ones((2, 2), dtype=bool))

    # 2. Additional schema error branches for high coverage
    with pytest.raises(SchemaValidationError, match="seats"):
        AllocationInput(seats=0, party_votes={"PP": 100})
    with pytest.raises(SchemaValidationError, match="Negative"):
        AllocationInput(seats=3, party_votes={"PP": -1})
    with pytest.raises(SchemaValidationError, match="blank_votes"):
        AllocationInput(seats=3, party_votes={"PP": 100}, blank_votes=-1)
    with pytest.raises(SchemaValidationError, match="null_votes"):
        AllocationInput(seats=3, party_votes={"PP": 100}, null_votes=-1)
    with pytest.raises(SchemaValidationError, match="quantile"):
        PartyNationalSeats(
            mean=10.0, median=5, p5=6, p10=7, p90=8, p95=9,
            seguros=5, probables=0, en_juego=0,
        )
    with pytest.raises(SchemaValidationError, match="quantile"):
        VoteShareInterval(mean=0.2, median=0.1, p5=0.15, p10=0.2, p90=0.3, p95=0.4)
    with pytest.raises(SchemaValidationError, match="Invalid manual poll action"):
        ManualPollOverlay.from_csv_row({"action": "bogus"})
    with pytest.raises(SchemaValidationError, match="missing required field"):
        AllocationInput.from_dict({})
    with pytest.raises(SchemaValidationError, match="rank"):
        SeatSlot(party="PP", rank=0, prob=0.5, tier="en_juego")
    with pytest.raises(SchemaValidationError, match="scope_type"):
        RegionalPollRecord.from_csv_row(
            {
                "scope_type": "moon",
                "scope_code": "28",
                "pollster": "X",
                "fieldwork_start": "2026-10-01",
                "fieldwork_end": "2026-10-02",
                "PP": "30",
            }
        )

    # 3. Dashboard _resolve_latest_poll fallback (no latest_poll, fallback to trend_series)
    real_fb = ForecastBundle.load_json(Path("data/outputs/forecast_29n.json"))
    no_latest_meta = ForecastMetadata(
        generated_at=real_fb.metadata.generated_at,
        as_of_date=real_fb.metadata.as_of_date,
        election_date=real_fb.metadata.election_date,
        n_sims=real_fb.metadata.n_sims,
        seed=real_fb.metadata.seed,
        engine=real_fb.metadata.engine,
        exclude_cis_headline=real_fb.metadata.exclude_cis_headline,
        blackout_active=real_fb.metadata.blackout_active,
        simulation_runtime_ms=real_fb.metadata.simulation_runtime_ms,
        latest_poll=None,
        n_polls_2026=None,
    )
    stripped_fb = ForecastBundle(
        metadata=no_latest_meta,
        national=real_fb.national,
        tier_totals=real_fb.tier_totals,
        trend_series=real_fb.trend_series,
        constituencies=real_fb.constituencies,
        battlegrounds=real_fb.battlegrounds,
        investiture=real_fb.investiture,
        pollster_scorecard=real_fb.pollster_scorecard,
        sim_sample=real_fb.sim_sample,
    )
    fc_no_latest = tmp_path / "fc_no_latest.json"
    stripped_fb.save_json(fc_no_latest)
    dash_no_latest = tmp_path / "dash_no_latest.html"
    generate_dashboard(forecast_path=fc_no_latest, output_path=dash_no_latest)
    assert dash_no_latest.is_file()


def test_schemas_validation_errors_comprehensive(tmp_path: Path) -> None:
    """Cover primitive, catalog, allocation, and model-contract validation errors."""
    from elecciones.schemas import (
        ConstituenciesCatalog,
        ModelBacktestMetrics,
        TierCalibrationBucket,
        _parse_forecast_engine,
        _parse_seat_tier,
        _require_bool,
        _require_int,
        _require_mapping,
        _require_non_empty_str,
        _require_number,
        _require_sequence_not_str,
        load_constituencies_catalog,
    )

    with pytest.raises(SchemaValidationError, match="mapping"):
        _require_mapping([], "ctx")
    with pytest.raises(SchemaValidationError, match="list/sequence"):
        _require_sequence_not_str("abc", "ctx")
    with pytest.raises(SchemaValidationError, match="non-empty string"):
        _require_non_empty_str("   ", "fld")
    with pytest.raises(SchemaValidationError, match="boolean"):
        _require_bool("true", "fld")
    with pytest.raises(SchemaValidationError, match="integer"):
        _require_int(True, "fld")
    with pytest.raises(SchemaValidationError, match="numeric"):
        _require_number(False, "fld")
    with pytest.raises(SchemaValidationError, match="finite"):
        _require_number(float("nan"), "fld")
    with pytest.raises(SchemaValidationError, match="cpro type"):
        normalize_cpro(True)
    with pytest.raises(SchemaValidationError, match="cpro value"):
        normalize_cpro("abc")
    with pytest.raises(SchemaValidationError, match="codauto type"):
        normalize_codauto(False)
    with pytest.raises(SchemaValidationError, match="codauto value"):
        normalize_codauto("zz")
    with pytest.raises(SchemaValidationError, match="ISO date string"):
        parse_iso_date(123)  # type: ignore[arg-type]

    # QuotientEntry / RunnerUpGap / PactProbability / SecondBallot / TierBucket errors
    qe = QuotientEntry(party="PP", divisor=1, quotient=100.0, won=True, global_rank=1)
    assert QuotientEntry.from_dict(qe.to_dict()).global_rank == 1
    for bad_qe in (
        {"party": "PP", "divisor": 0, "quotient": 1.0, "won": True},
        {"party": "PP", "divisor": 1, "quotient": -1.0, "won": True},
        {"party": "PP", "divisor": 1, "quotient": 1.0, "won": True, "global_rank": 0},
    ):
        with pytest.raises(SchemaValidationError):
            QuotientEntry.from_dict(bad_qe)

    with pytest.raises(SchemaValidationError, match="vote_gap_pp"):
        RunnerUpGap(party="PP", vote_gap_pp=-0.1, vote_gap_abs=1)
    with pytest.raises(SchemaValidationError, match="vote_gap_abs"):
        RunnerUpGap(party="PP", vote_gap_pp=0.1, vote_gap_abs=-1)
    rug = RunnerUpGap.from_dict({"party": "PP", "vote_gap_pp": 1.2, "vote_gap_abs": 500})
    assert rug.to_dict()["vote_gap_abs"] == 500

    for engine in ("ensemble", "kernel", "state_space"):
        assert _parse_forecast_engine(engine) == engine
    with pytest.raises(SchemaValidationError, match="Invalid engine"):
        _parse_forecast_engine("bogus")
    for tier in ("seguro", "probable", "en_juego", "remoto"):
        assert _parse_seat_tier(tier) == tier
    with pytest.raises(SchemaValidationError, match=r"SeatSlot\.tier"):
        _parse_seat_tier("unknown")

    for bad_pact in (
        {
            "label": "P",
            "parties": ["PP", "PP"],
            "prob": 0.5,
            "median_seats": 100,
            "p10": 90,
            "p90": 110,
        },
        {"label": "P", "parties": ["PP"], "prob": 1.5, "median_seats": 100, "p10": 90, "p90": 110},
        {"label": "P", "parties": ["PP"], "prob": 0.5, "median_seats": -1, "p10": 90, "p90": 110},
        {"label": "P", "parties": ["PP"], "prob": 0.5, "median_seats": 80, "p10": 90, "p90": 110},
    ):
        with pytest.raises(SchemaValidationError):
            PactProbability.from_dict(bad_pact)

    for bad_sb in (
        {"label": "S", "yes": [], "no": ["VOX"], "abstain": [], "prob": 0.1, "median_margin": 0},
        {
            "label": "S",
            "yes": ["PP", "PP"],
            "no": ["VOX"],
            "abstain": [],
            "prob": 0.1,
            "median_margin": 0,
        },
        {"label": "S", "yes": ["PP"], "no": ["PP"], "abstain": [], "prob": 0.1, "median_margin": 0},
        {
            "label": "S",
            "yes": ["PP"],
            "no": ["VOX"],
            "abstain": [],
            "prob": -0.1,
            "median_margin": 0,
        },
    ):
        with pytest.raises(SchemaValidationError):
            SecondBallotScenario.from_dict(bad_sb)

    with pytest.raises(SchemaValidationError, match="brier_score"):
        ModelBacktestMetrics(
            brier_score=-0.1,
            log_score=0.2,
            vote_mae_national=1.0,
            seat_mae_provincial=0.3,
            seat_mae_national=2.0,
            coverage_80_provincial_seats=0.8,
            coverage_95_provincial_seats=0.9,
            coverage_80_national_seats=0.8,
            coverage_95_national_seats=0.9,
        )
    with pytest.raises(SchemaValidationError, match="seat_mae_national"):
        ModelBacktestMetrics(
            brier_score=0.1,
            log_score=0.2,
            vote_mae_national=1.0,
            seat_mae_provincial=0.3,
            seat_mae_national=-1.0,
            coverage_80_provincial_seats=0.8,
            coverage_95_provincial_seats=0.9,
            coverage_80_national_seats=0.8,
            coverage_95_national_seats=0.9,
        )
    with pytest.raises(SchemaValidationError, match="coverage_80_national_seats"):
        ModelBacktestMetrics(
            brier_score=0.1,
            log_score=0.2,
            vote_mae_national=1.0,
            seat_mae_provincial=0.3,
            seat_mae_national=1.0,
            coverage_80_provincial_seats=0.8,
            coverage_95_provincial_seats=0.9,
            coverage_80_national_seats=1.5,
            coverage_95_national_seats=0.9,
        )
    with pytest.raises(SchemaValidationError, match="bucket counts"):
        TierCalibrationBucket(total=5, hits=6, hit_rate=0.5)
    with pytest.raises(SchemaValidationError, match="hit_rate"):
        TierCalibrationBucket(total=5, hits=3, hit_rate=1.2)

    # Real catalog mutation error paths
    cat = load_constituencies_catalog()
    with pytest.raises(SchemaValidationError, match="out of range"):
        cat.get("99")
    bad_cat_d = cat.to_dict()
    bad_cat_d["constituencies"] = bad_cat_d["constituencies"][:51]
    with pytest.raises(SchemaValidationError, match="Expected 52"):
        ConstituenciesCatalog.from_dict(bad_cat_d)
    dup_cat_d = cat.to_dict()
    dup_cat_d["constituencies"][1]["cpro"] = dup_cat_d["constituencies"][0]["cpro"]
    with pytest.raises(SchemaValidationError, match="Missing/duplicate"):
        ConstituenciesCatalog.from_dict(dup_cat_d)
    mad_bad_d = cat.to_dict()
    for item in mad_bad_d["constituencies"]:
        if item["cpro"] == "28":
            item["seats_2026"] = 37
    with pytest.raises(SchemaValidationError, match="seats_2026"):
        ConstituenciesCatalog.from_dict(mad_bad_d)
    assert isinstance(cat.by_codauto(), dict)

    # Constituency and ElectionResult roundtrip + errors
    sen = SenateSpec(
        direct_seats=4,
        max_votes_per_ballot=3,
        subdistricts=(SubdistrictSenateSpec("main", "Main", 4, 3),),
    )
    with pytest.raises(SchemaValidationError, match="district_type"):
        Constituency.from_dict(
            {
                "cpro": "07",
                "name": "Baleares",
                "short_name": "Baleares",
                "codauto": "04",
                "ccaa_name": "Illes Balears",
                "district_type": "island",
                "threshold": 0.03,
                "seats_2019": 8,
                "seats_2023": 8,
                "seats_2026": 8,
                "senate": sen.to_dict(),
                "cartogram_row": 5,
                "cartogram_col": 9,
            }
        )
    for field, val, msg in (
        ("district_type", "autonomous_city", "province"),
        ("threshold", 0.05, "threshold=0.03"),
        ("seats_2026", 1, "seats_2026 >= 2"),
        ("cartogram_row", -1, "cartogram_row"),
        ("cartogram_col", -1, "cartogram_col"),
        ("censo_2023", 0, "censo_2023"),
    ):
        bad_c: dict[str, Any] = {
            "cpro": "28",
            "name": "Madrid",
            "short_name": "Madrid",
            "codauto": "13",
            "ccaa_name": "Comunidad de Madrid",
            "district_type": "province",
            "threshold": 0.03,
            "seats_2019": 37,
            "seats_2023": 37,
            "seats_2026": 38,
            "senate": sen.to_dict(),
            "cartogram_row": 3,
            "cartogram_col": 4,
        }
        bad_c[field] = val
        with pytest.raises(SchemaValidationError, match=msg):
            Constituency.from_dict(bad_c)

    cer = ConstituencyElectionResult(
        election_id="2023-07",
        cpro="51",
        constituency="Ceuta",
        seats=1,
        censo=60_000,
        votantes=35_000,
        nulos=500,
        validos=34_500,
        blancos=500,
        party_votes={"PP": 20_000, "PSOE": 14_000},
        party_seats={"PP": 1, "PSOE": 0},
    )
    cer_back = ConstituencyElectionResult.from_dict(cer.to_dict())
    assert cer_back.to_csv_row(["PP", "PSOE"])["votes_PP"] == 20_000

    # ForecastBundle ConstituencyForecast bad branches
    real_fb = ForecastBundle.load_json(Path("data/outputs/forecast_29n.json"))
    cf0 = real_fb.constituencies[0].to_dict()
    for bad_key, bad_val, match in (
        ("seats_2026", 0, "seats_2026"),
        ("turnout_mean", 1.5, "turnout_mean"),
        ("blank_share", 1.2, "blank_share"),
        ("pre_shrinkage_blank_share", -0.1, "pre_shrinkage_blank_share"),
        ("party_projections", {}, "party_projections"),
        ("final_shares", {}, "final_shares"),
    ):
        mut = dict(cf0)
        mut[bad_key] = bad_val
        with pytest.raises(SchemaValidationError, match=match):
            ConstituencyForecast.from_dict(mut)
    mut_s = dict(cf0)
    mut_s["final_shares"] = {"PP": 0.99, "PSOE": 0.01}
    with pytest.raises(SchemaValidationError, match="sum"):
        ConstituencyForecast.from_dict(mut_s)

    # ManualPollOverlay CSV + dict roundtrip for exclude (empty shares allowed)
    ov_excl = ManualPollOverlay.from_dict(
        {
            "action": "exclude",
            "poll": {
                "election_id": "2026-11",
                "pollster": "X",
                "media": "Y",
                "fieldwork_start": "2026-11-01",
                "fieldwork_end": "2026-11-02",
                "party_shares": {},
            },
        }
    )
    assert ov_excl.to_dict()["action"] == "exclude"
    assert ov_excl.to_csv_row(["PP"])["action"] == "exclude"
    with pytest.raises(SchemaValidationError, match="requires at least one party"):
        ManualPollOverlay(action="add", poll=ov_excl.poll)
    assert tmp_path.is_dir()


def test_dhondt_scaling_ties_and_near_threshold_coverage() -> None:
    """Exercise extreme float scaling, scalar/vector exact ties, and near-threshold floats."""
    from elecciones.models.dhondt import allocate_packed_chunk_inplace

    # Extreme huge and tiny floats (overflow-safe compensated valid_votes + vectorized scale)
    huge = allocate_dhondt_loreg({"A": 3e160, "B": 1e160}, seats=4, blank_votes=0.0)
    assert huge.seats == {"A": 3, "B": 1}
    tiny = allocate_dhondt_loreg({"A": 3e-160, "B": 1e-160}, seats=4, blank_votes=0.0)
    assert tiny.seats == {"A": 3, "B": 1}

    # Vectorized huge/tiny floats + valid_chunk + blank_chunk + all-below-threshold draw + float tie
    v_huge = np.array(
        [
            [[3e160, 1e160, 0.0], [1e-160, 1e-160, 0.0]],
            [[0.02, 0.02, 0.02], [2.0, 2.0, 1.0]],
        ],
        dtype=np.float64,
    )
    blanks = np.array([[0.0, 0.0], [0.94, 0.0]], dtype=np.float64)
    valids = np.array([[4e160, 2e-160], [1.0, 5.0]], dtype=np.float64)
    res_huge = np.zeros_like(v_huge, dtype=np.int16)
    allocate_packed_chunk_inplace(
        v_huge,
        res_huge,
        np.array([4, 4], dtype=np.int32),
        np.array([False, False], dtype=np.bool_),
        [np.arange(3, dtype=np.intp), np.arange(3, dtype=np.intp)],
        valid_chunk=valids,
        blank_chunk=blanks,
    )
    assert tuple(res_huge[0, 0].tolist()) == (3, 1, 0)
    assert tuple(res_huge[0, 1].tolist()) == (2, 2, 0)
    assert res_huge[1, 0].sum() == 0
    assert res_huge[1, 1].sum() == 4

    # Near-threshold float without valid_chunk + zero votes error check
    v_near = np.array([[[0.03 + 1e-13, 0.96, 0.001]]], dtype=np.float64)
    res_near = allocate_batch_vectorized(
        v_near,
        [5],
        blank_votes_or_shares=np.array([[0.009 - 1e-13]], dtype=np.float64),
        n_workers=1,
    )
    assert res_near.sum() == 5

    # Exact float quotient tie where total votes break tie in scalar path & empty city tie
    res_tie = allocate_dhondt_loreg({"A": 0.4, "B": 0.2}, seats=3, blank_votes=0.4)
    assert res_tie.seats == {"A": 2, "B": 1} and res_tie.ties_broken == 1

    # Equal-vote integer autonomous city sorteo + integer near_mask multi-cand batch
    rng = np.random.default_rng(7)
    city_tie = allocate_dhondt_loreg(
        {"A": 5000, "B": 5000},
        seats=1,
        is_autonomous_city=True,
        sorteo_rng=rng,
    )
    assert sum(city_tie.seats.values()) == 1 and city_tie.ties_broken == 1

    v_int_tie = np.array([[[200, 100, 50]]], dtype=np.int64)
    res_int_tie = allocate_batch_vectorized(v_int_tie, [3], n_workers=1)
    assert tuple(res_int_tie[0, 0].tolist()) == (2, 1, 0)

    with pytest.raises(SchemaValidationError, match="Non-finite"):
        allocate_batch_vectorized(np.array([[[np.nan, 0.5]]]), [2], n_workers=1)


def test_state_space_pre2024_composites_and_cli_error_guards(tmp_path: Path) -> None:
    """Exercise State-Space pre-2024 SUMAR/FA_FV composites and CLI error/blackout exits."""
    from typer.testing import CliRunner

    from elecciones.cli import app
    from elecciones.ingest import load_national_polls
    from elecciones.models.pollster_ratings import compute_pollster_ratings
    from elecciones.models.state_space import smooth_state_space
    from elecciones.schemas import load_parties_catalog

    polls_26 = load_national_polls(Path("data/polls/national_2026.csv"))
    ratings = compute_pollster_ratings()
    cat = load_parties_catalog()
    parties = [p for p in cat.party_ids() if p != "OTROS"]

    # Inject pre-2024 SUMAR + FA_FV polls alongside real cycle polls
    syn_polls = [
        PollRecord(
            election_id="2026-11",
            pollster="TestPollster",
            media="TestMedia",
            fieldwork_start=date(2023, 10, 1),
            fieldwork_end=date(2023, 10, 5),
            pub_date=date(2023, 10, 6),
            sample_size=1000,
            turnout=0.70,
            is_cis=False,
            party_shares={"PP": 0.34, "PSOE": 0.28, "VOX": 0.12, "SUMAR": 0.12},
        ),
        PollRecord(
            election_id="2026-11",
            pollster="TestPollster2",
            media="TestMedia2",
            fieldwork_start=date(2025, 3, 1),
            fieldwork_end=date(2025, 3, 5),
            pub_date=date(2025, 3, 6),
            sample_size=1000,
            turnout=0.70,
            is_cis=False,
            party_shares={"PP": 0.33, "PSOE": 0.28, "VOX": 0.14, "FA_FV": 0.08},
        ),
        *polls_26[:20],
    ]
    as_of = max(p.pub_date or p.fieldwork_end for p in syn_polls)
    ss_est = smooth_state_space(syn_polls, as_of=as_of, ratings=ratings, tracked_parties=parties)
    assert abs(sum(ss_est.mean_shares.values()) - (1.0 - ss_est.blank_share)) < 1e-6

    # Also evaluate right after pre-2024 SUMAR poll so lookback window includes pre-2024 branch
    pre24_polls = [syn_polls[0], syn_polls[0], syn_polls[0]]
    ss_pre24 = smooth_state_space(
        pre24_polls,
        as_of=date(2023, 11, 1),
        ratings=ratings,
        tracked_parties=parties,
    )
    assert abs(sum(ss_pre24.mean_shares.values()) - (1.0 - ss_pre24.blank_share)) < 1e-6

    # Extra PollRecord, SenateSpec, JsonArtifactMixin, and D'Hondt helper branch coverage
    from elecciones.models.dhondt import (
        _float_quotient_beats,
        _min_int_threshold_votes,
        _scalar_dhondt_row,
    )

    with pytest.raises(SchemaValidationError, match="Failed to load JSON"):
        PartiesCatalog.load_json(tmp_path / "does_not_exist.json")
    for bad_poll in (
        {
            "election_id": "2026-11",
            "pollster": "A",
            "media": "M",
            "fieldwork_start": date(2026, 11, 5),
            "fieldwork_end": date(2026, 11, 1),
            "party_shares": {"PP": 0.3},
        },
        {
            "election_id": "2026-11",
            "pollster": "A",
            "media": "M",
            "fieldwork_start": date(2026, 11, 1),
            "fieldwork_end": date(2026, 11, 2),
            "sample_size": 0,
            "party_shares": {"PP": 0.3},
        },
        {
            "election_id": "2026-11",
            "pollster": "A",
            "media": "M",
            "fieldwork_start": date(2026, 11, 1),
            "fieldwork_end": date(2026, 11, 2),
            "party_shares": {"PP": 1.2},
        },
        {
            "election_id": "2026-11",
            "pollster": "A",
            "media": "M",
            "fieldwork_start": date(2026, 11, 1),
            "fieldwork_end": date(2026, 11, 2),
            "party_shares": {},
        },
        {
            "election_id": "2026-11",
            "pollster": "A",
            "media": "M",
            "fieldwork_start": date(2026, 11, 1),
            "fieldwork_end": date(2026, 11, 2),
            "party_shares": {"PP": 0.6, "PSOE": 0.5},
        },
    ):
        with pytest.raises(SchemaValidationError):
            PollRecord.from_dict(bad_poll)

    with pytest.raises(SchemaValidationError, match="direct_seats"):
        SenateSpec(direct_seats=0, max_votes_per_ballot=1)
    with pytest.raises(SchemaValidationError, match="Duplicate subdistrict"):
        SenateSpec(
            direct_seats=4,
            max_votes_per_ballot=2,
            subdistricts=(
                SubdistrictSenateSpec("a", "A", 2, 2),
                SubdistrictSenateSpec("a", "B", 2, 2),
            ),
        )
    with pytest.raises(SchemaValidationError, match="max subdistrict"):
        SenateSpec(
            direct_seats=4,
            max_votes_per_ballot=3,
            subdistricts=(SubdistrictSenateSpec("a", "A", 4, 2),),
        )

    assert _float_quotient_beats(10.0, 1, 0, 5.0, 1, 1) is True
    assert _float_quotient_beats(10.0, 2, 0, 5.0, 1, 1) is True
    assert _float_quotient_beats(5.0, 1, 0, 5.0, 1, 1) is True
    assert _min_int_threshold_votes(1000, 0.05, is_city=False) == 50
    assert _scalar_dhondt_row([0, 0], 2, 0, is_city=False, threshold=0.03, is_int=True) == [0, 0]
    assert _scalar_dhondt_row([50, 50], 1, 0, is_city=True, threshold=0.0, is_int=True) == [1, 0]
    assert _scalar_dhondt_row([100, 1], 3, 0, is_city=False, threshold=0.10, is_int=True) == [
        3,
        0,
    ]
    assert _scalar_dhondt_row([1, 1], 3, 100, is_city=False, threshold=0.05, is_int=True) == [
        0,
        0,
    ]
    assert _scalar_dhondt_row([0.5, 0.5], 1, 0.0, is_city=True, threshold=0.0, is_int=False) == [
        1,
        0,
    ]
    assert _scalar_dhondt_row(
        [0.01, 0.01], 3, 0.98, is_city=False, threshold=0.05, is_int=False
    ) == [0, 0]

    runner = CliRunner()
    res_bad_eng = runner.invoke(app, ["forecast", "--engine", "bogus", "--no-respect-blackout"])
    assert res_bad_eng.exit_code == 1
    res_blk = runner.invoke(
        app, ["forecast", "--respect-blackout", "--now", "2026-11-26T12:00:00+01:00"]
    )
    assert res_blk.exit_code == 0 and "BLACKOUT" in res_blk.stdout.upper()
    res_dash_blk = runner.invoke(
        app, ["dashboard", "--respect-blackout", "--now", "2026-11-26T12:00:00+01:00"]
    )
    assert res_dash_blk.exit_code == 0 and "BLACKOUT" in res_dash_blk.stdout.upper()
    res_dash_miss = runner.invoke(
        app, ["dashboard", "--input", str(tmp_path / "missing.json"), "--no-respect-blackout"]
    )
    assert res_dash_miss.exit_code == 1
    res_ra_bad = runner.invoke(app, ["run-all", "--engine", "bogus", "--no-respect-blackout"])
    assert res_ra_bad.exit_code == 1
    res_rat_bad = runner.invoke(
        app,
        [
            "ratings",
            "--polls-dir",
            str(tmp_path / "nope"),
            "--elections-dir",
            str(tmp_path / "nope_elec"),
            "--output",
            str(tmp_path / "r.csv"),
        ],
    )
    assert res_rat_bad.exit_code == 0 and (tmp_path / "r.csv").is_file()
    res_alloc_bad = runner.invoke(app, ["allocate", "--input", str(tmp_path / "missing.json")])
    assert res_alloc_bad.exit_code == 1
    res_bt_bad = runner.invoke(app, ["backtest", "--horizons", "bad"])
    assert res_bt_bad.exit_code == 1
    res_fc = runner.invoke(
        app,
        [
            "forecast",
            "--no-respect-blackout",
            "--n-sims",
            "50",
            "--output",
            str(tmp_path / "cli_fc.json"),
        ],
    )
    assert res_fc.exit_code == 0 and (tmp_path / "cli_fc.json").is_file()

    # Dashboard formatting edge cases & missing ratings CSV fallback
    assert _format_es_date("") == "—"
    assert _format_es_date("not-a-date") == "not-a-date"
    assert _format_es_date_range("", "") == "—"
    assert _format_es_date_range("2026-11-05", "2026-11-05") == _format_es_date("2026-11-05")
    assert _format_es_date_range("2026-10-28", "2026-11-02") != "—"
    assert _format_es_date_range("bad1", "bad2") == "bad2"
    assert _format_es_datetime("") == "—"
    assert _format_es_datetime("bad-dt") == "bad-dt"
    assert _format_es_datetime("2026-11-23T14:30:00") != "—"
    assert _load_ratings_csv(tmp_path / "missing_ratings.csv", []) == []
    assert len(_load_ratings_csv(Path("data/outputs/pollster_ratings.csv"), [])) >= 10
    assert parse_bool_token(True, "b") is True
    with pytest.raises(SchemaValidationError, match="Invalid boolean"):
        parse_bool_token(123, "b")
    with pytest.raises(SchemaValidationError, match="Unit share"):
        share_to_pct(1.5)

    # PollsterRatingRecord error branches (schemas.py 2914-2927)
    base_rating: dict[str, Any] = {
        "pollster": "X",
        "n_elections": 1,
        "n_polls_2026": 1,
        "shrunk_mae": 1.5,
        "grade": "B",
        "grade_weight": 1.0,
        "herding_ratio": 1.0,
        "herding_penalty": 1.0,
        "delta_PP": 0.0,
        "delta_PSOE": 0.0,
        "delta_VOX": 0.0,
        "delta_FA": 0.0,
        "delta_PODEMOS": 0.0,
    }
    for k_err, v_err in (
        ("n_elections", -1),
        ("n_polls_2026", -1),
        ("shrunk_mae", -0.1),
        ("grade", "Z"),
        ("grade_weight", 0.0),
        ("herding_ratio", -0.1),
        ("herding_penalty", 0.0),
    ):
        mut_r = dict(base_rating)
        mut_r[k_err] = v_err
        with pytest.raises(SchemaValidationError):
            PollsterRatingRecord.from_dict(mut_r)

    # _resolve_latest_poll_info trend_series fallback (dashboard.py 144-166)
    from elecciones.viz.dashboard import _resolve_latest_poll_info

    real_fb = ForecastBundle.load_json(Path("data/outputs/forecast_29n.json"))
    no_latest_meta = ForecastMetadata(
        generated_at=real_fb.metadata.generated_at,
        as_of_date=real_fb.metadata.as_of_date,
        election_date=real_fb.metadata.election_date,
        n_sims=real_fb.metadata.n_sims,
        seed=real_fb.metadata.seed,
        engine=real_fb.metadata.engine,
        exclude_cis_headline=real_fb.metadata.exclude_cis_headline,
        blackout_active=real_fb.metadata.blackout_active,
        simulation_runtime_ms=real_fb.metadata.simulation_runtime_ms,
        latest_poll=None,
        n_polls_2026=None,
    )
    stripped_fb = ForecastBundle(
        metadata=no_latest_meta,
        national=real_fb.national,
        tier_totals=real_fb.tier_totals,
        trend_series=real_fb.trend_series,
        constituencies=real_fb.constituencies,
        battlegrounds=real_fb.battlegrounds,
        investiture=real_fb.investiture,
        pollster_scorecard=real_fb.pollster_scorecard,
        sim_sample=real_fb.sim_sample,
    )
    resolved_latest, resolved_cnt, _resolved_cycle_cnt = _resolve_latest_poll_info(
        stripped_fb, polls_dir=tmp_path / "empty_polls"
    )
    assert resolved_latest is not None and (resolved_cnt or 0) > 0

    # CLI invalid --as-of and valid pre-blackout --now timestamp
    res_bad_asof = runner.invoke(
        app, ["forecast", "--as-of", "bad-date", "--no-respect-blackout"]
    )
    assert res_bad_asof.exit_code == 1
    res_pre_now = runner.invoke(
        app,
        [
            "forecast",
            "--cycle",
            "2026-11",
            "--now",
            "2026-11-23T12:00:00+01:00",
            "--no-respect-blackout",
            "--n-sims",
            "20",
            "--output",
            str(tmp_path / "now_fc.json"),
        ],
    )
    assert res_pre_now.exit_code == 0 and (tmp_path / "now_fc.json").is_file()

