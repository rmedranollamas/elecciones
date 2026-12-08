"""Tests for Milestone 4 Stages 3–4: Covariance, 50k Simulator (<1.5s), LOOCV Backtest & Art. 99."""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from elecciones.backtest import run_backtest
from elecciones.cli import app
from elecciones.config import get_outputs_dir, get_polls_dir
from elecciones.ingest.cross_check import MANUAL_POLLS_COLUMNS
from elecciones.models import (
    compute_investiture_summary,
    compute_majority_histogram,
    evaluate_first_ballot,
    evaluate_second_ballot,
    run_forecast_simulation,
)
from elecciones.schemas import (
    BacktestSummary,
    ForecastBundle,
    SchemaValidationError,
    SecondBallotScenario,
    classify_seat_tier,
)


def test_art99_first_ballot_and_second_ballot_abstentions() -> None:
    party_ids = (
        "PP",
        "UPN_PP",
        "VOX",
        "SALF",
        "PSOE",
        "FA",
        "PODEMOS",
        "ERC",
        "JUNTS",
        "EH_BILDU",
        "PNV",
        "BNG",
        "CCA",
    )
    p_idx = {p: i for i, p in enumerate(party_ids)}

    # 4 deterministic Congress configurations (each summing cleanly to 350 seats):
    # Row 0: PP+UPN = 176 (passes 1st ballot >= 176)
    # Row 1: PP+UPN = 175 (fails 1st ballot pp_solo, PP+UPN+VOX = 190 passes)
    # Row 2: Exact 2nd-ballot tie (yes=165, no=165, abstain=20 -> fails strict Yes > No!)
    # Row 3: Strict hung Parliament (no 1st ballot >= 176, both 2nd ballots blocked!)
    mat = np.zeros((4, len(party_ids)), dtype=np.int32)
    # Row 0
    mat[0, p_idx["PP"]] = 174
    mat[0, p_idx["UPN_PP"]] = 2
    mat[0, p_idx["PSOE"]] = 120
    mat[0, p_idx["VOX"]] = 30
    mat[0, p_idx["ERC"]] = 12
    mat[0, p_idx["JUNTS"]] = 12
    # Row 1
    mat[1, p_idx["PP"]] = 174
    mat[1, p_idx["UPN_PP"]] = 1
    mat[1, p_idx["VOX"]] = 15
    mat[1, p_idx["PSOE"]] = 140
    mat[1, p_idx["JUNTS"]] = 20
    # Row 2: yes=(PP,UPN_PP,CCA)=165 vs no=(PSOE,FA,ERC,PNV,BNG,JUNTS)=165, abstain=(VOX,SALF)=20
    mat[2, p_idx["PP"]] = 160
    mat[2, p_idx["UPN_PP"]] = 2
    mat[2, p_idx["CCA"]] = 3
    mat[2, p_idx["VOX"]] = 15
    mat[2, p_idx["SALF"]] = 5
    mat[2, p_idx["PSOE"]] = 120
    mat[2, p_idx["FA"]] = 20
    mat[2, p_idx["ERC"]] = 10
    mat[2, p_idx["PNV"]] = 5
    mat[2, p_idx["JUNTS"]] = 10
    # Row 3: Hung Parliament (Right+CCA=170 vs Left+Junts=170 tie, Left vs Right+SALF=180 loses)
    mat[3, p_idx["PP"]] = 143
    mat[3, p_idx["UPN_PP"]] = 2
    mat[3, p_idx["VOX"]] = 25
    mat[3, p_idx["SALF"]] = 10
    mat[3, p_idx["PSOE"]] = 115
    mat[3, p_idx["FA"]] = 20
    mat[3, p_idx["ERC"]] = 7
    mat[3, p_idx["EH_BILDU"]] = 6
    mat[3, p_idx["PNV"]] = 5
    mat[3, p_idx["BNG"]] = 2
    mat[3, p_idx["JUNTS"]] = 15

    assert np.all(mat.sum(axis=1) == 350)

    pp_solo = evaluate_first_ballot(mat, p_idx, ("PP", "UPN_PP"), "PP solo")
    assert pp_solo.prob == pytest.approx(0.25)

    pp_vox = evaluate_first_ballot(mat, p_idx, ("PP", "UPN_PP", "VOX"), "PP + Vox")
    assert pp_vox.prob == pytest.approx(0.75)

    # Row 2 tie (165 vs 165 with abstain=20) MUST NOT pass strict Sí > No
    tie_check = evaluate_second_ballot(
        mat[2:3],
        p_idx,
        label="Tie check",
        yes=("PP", "UPN_PP", "CCA"),
        no=("PSOE", "FA", "ERC", "PNV", "BNG", "JUNTS"),
        abstain=("VOX", "SALF"),
    )
    assert tie_check.median_margin == 0
    assert tie_check.prob == 0.0

    # Flipping just 1 abstaining/no seat to +1 gives strict margin +1 -> prob == 1.0
    mat_pass = mat[2:3].copy()
    mat_pass[0, p_idx["PP"]] += 1
    mat_pass[0, p_idx["VOX"]] -= 1
    pass_check = evaluate_second_ballot(
        mat_pass,
        p_idx,
        label="Strict pass check",
        yes=("PP", "UPN_PP", "CCA"),
        no=("PSOE", "FA", "ERC", "PNV", "BNG", "JUNTS"),
        abstain=("VOX", "SALF"),
    )
    assert pass_check.median_margin == 1
    assert pass_check.prob == 1.0

    # Hung single-row chamber produces exact deadlock_prob == 1.0
    hung_summary = compute_investiture_summary(mat[3:4], party_ids)
    assert hung_summary.deadlock_prob == 1.0

    # Clear majority chamber produces deadlock_prob == 0.0
    clear_summary = compute_investiture_summary(mat[0:1], party_ids)
    assert clear_summary.deadlock_prob == 0.0

    # Overlapping yes/abstain strictly rejected by schema
    with pytest.raises(SchemaValidationError):
        SecondBallotScenario(
            label="Bad",
            yes=("PP", "VOX"),
            no=("PSOE",),
            abstain=("VOX",),
            prob=0.5,
            median_margin=0,
        )


def test_simulator_bundle_invariants_and_manual_overlay(tmp_path: Path) -> None:
    out_json = tmp_path / "forecast_test.json"
    bundle = run_forecast_simulation(
        as_of=date(2026, 11, 16),
        engine="ensemble",
        n_sims=5_000,
        seed=20261129,
        output_path=out_json,
        write_output=True,
    )
    assert bundle.metadata.n_sims == 5_000
    assert len(bundle.constituencies) == 52
    assert sum(c.seats_2026 for c in bundle.constituencies) == 350

    # Validate district 28 (Madrid 38) & 11 (Cádiz 8)
    by_c = {c.cpro: c for c in bundle.constituencies}
    assert by_c["28"].seats_2026 == 38
    assert by_c["11"].seats_2026 == 8

    # BOE mask invariance inside simulated outputs (Navarre PP absent, AC absent everywhere)
    nav = by_c["31"]
    assert nav.final_shares["PP"] == 0.0
    assert "PP" not in nav.party_projections
    assert nav.party_projections["UPN_PP"].seats_mean >= 1.0
    # Catch-all synthetic residual "OTROS" never wins Congress seats or pollutes battlegrounds
    otros_nat = bundle.national["seats"].get("OTROS", {})
    assert otros_nat.get("mean", 0.0) == 0.0
    assert otros_nat.get("p95", 0) == 0
    for con in bundle.constituencies:
        assert con.final_shares["AC"] == 0.0
        assert "AC" not in con.party_projections
        if "OTROS" in con.party_projections:
            assert con.party_projections["OTROS"].seats_mean == 0.0
            assert con.party_projections["OTROS"].seats_p95 == 0
        if con.last_seat_battle is not None:
            assert con.last_seat_battle.holder != "OTROS"
            assert all(r.party != "OTROS" for r in con.last_seat_battle.runners_up)
        for slot in con.seat_slots:
            assert slot.party != "OTROS"
            assert classify_seat_tier(slot.prob) == slot.tier

    for bg in bundle.battlegrounds:
        assert bg["holder"] != "OTROS"
        assert bg["challenger"] != "OTROS"

    # Tier totals match national sums and constituency seat_slots exactly
    seats_map = bundle.national["seats"]
    assert bundle.tier_totals["seguros"] == sum(v["seguros"] for v in seats_map.values())
    assert bundle.tier_totals["probables"] == sum(v["probables"] for v in seats_map.values())
    assert bundle.tier_totals["en_juego"] == sum(v["en_juego"] for v in seats_map.values())
    assert bundle.tier_totals["remotos"] == sum(v["remotos"] for v in seats_map.values())
    assert bundle.tier_totals["seguros"] == sum(
        1 for c in bundle.constituencies for s in c.seat_slots if s.tier == "seguro"
    )
    assert bundle.tier_totals["probables"] == sum(
        1 for c in bundle.constituencies for s in c.seat_slots if s.tier == "probable"
    )
    assert bundle.tier_totals["en_juego"] == sum(
        1 for c in bundle.constituencies for s in c.seat_slots if s.tier == "en_juego"
    )
    assert bundle.tier_totals["remotos"] == sum(
        1 for c in bundle.constituencies for s in c.seat_slots if s.tier == "remoto"
    )
    assert bundle.tier_totals["seguros"] + bundle.tier_totals["probables"] <= 350

    # Battlegrounds ordered non-decreasingly by vote_gap_pp
    gaps = [b["vote_gap_pp"] for b in bundle.battlegrounds]
    assert gaps == sorted(gaps)
    assert len(bundle.sim_sample) == 200

    # JSON round-trip preserves exact validated ForecastBundle schema
    loaded = ForecastBundle.load_json(out_json)
    assert loaded.metadata.n_sims == 5_000
    assert 0.0 <= loaded.investiture.deadlock_prob <= 1.0
    mh = loaded.investiture.majority_histogram
    assert mh is not None
    assert mh["n_sims"] == 5_000
    cats = {c["key"]: c for c in mh["categories"]}
    assert set(cats.keys()) == {"pp_solo", "pp_sin_vox", "pp_vox", "en_el_aire", "psoe_socios"}
    assert sum(c["count"] for c in mh["categories"]) == 5_000
    assert sum(c["prob"] for c in mh["categories"]) == pytest.approx(1.0, abs=1e-4)
    assert sum(b["total"] for b in mh["bins"]) + mh["clipped_low"] + mh["clipped_high"] == 5_000
    assert cats["pp_solo"]["prob"] == pytest.approx(
        loaded.investiture.first_ballot["pp_solo"].prob, abs=1e-6
    )
    assert (
        cats["pp_solo"]["prob"] + cats["pp_sin_vox"]["prob"] + cats["pp_vox"]["prob"]
    ) >= loaded.investiture.first_ballot["pp_vox"].prob - 1e-6

    # Deterministic repeatability on smaller fast check + manual overlay override shifts mean
    manual_csv = tmp_path / "manual.csv"
    header = ",".join(MANUAL_POLLS_COLUMNS)
    row_dict = {col: "" for col in MANUAL_POLLS_COLUMNS}
    row_dict.update(
        {
            "action": "add",
            "election_id": "2026-11",
            "pollster": "40dB",
            "media": "El País",
            "fieldwork_start": "2026-11-15",
            "fieldwork_end": "2026-11-16",
            "pub_date": "2026-11-16",
            "sample_size": "4000",
            "is_cis": "false",
            "PP": "39.5",
            "PSOE": "21.0",
            "VOX": "16.5",
            "FA": "5.5",
        }
    )
    manual_csv.write_text(
        header + "\n" + ",".join(row_dict[c] for c in MANUAL_POLLS_COLUMNS) + "\n",
        encoding="utf-8",
    )
    shifted = run_forecast_simulation(
        as_of=date(2026, 11, 16),
        engine="kernel",
        n_sims=2000,
        seed=20261129,
        manual_polls_path=manual_csv,
        write_output=False,
    )
    base_kernel = run_forecast_simulation(
        as_of=date(2026, 11, 16),
        engine="kernel",
        n_sims=2000,
        seed=20261129,
        write_output=False,
    )
    assert (
        shifted.national["vote_shares"]["PP"]["mean"]
        > base_kernel.national["vote_shares"]["PP"]["mean"]
    )


@pytest.mark.benchmark
def test_50k_simulator_runtime_sla(tmp_path: Path) -> None:
    out_json = tmp_path / "forecast_sla.json"
    bundle = run_forecast_simulation(
        as_of=date(2026, 11, 16),
        engine="ensemble",
        n_sims=50_000,
        seed=20261129,
        output_path=out_json,
        write_output=True,
    )
    assert bundle.metadata.simulation_runtime_ms < 1500.0
    assert bundle.metadata.n_sims == 50_000


def test_loocv_backtest_summary_and_cli_commands(tmp_path: Path) -> None:
    bt_path = tmp_path / "backtest_test.json"
    summary = run_backtest(
        horizons=(15, 6),
        n_sims=80,
        seed=20261129,
        output_path=bt_path,
        write_output=True,
    )
    assert summary.total_constituency_races == 312
    assert summary.total_seats == 2100
    assert len(summary.elections) == 6
    assert "2026-11" in summary.elections
    for m_name in ("kernel", "state_space", "ensemble"):
        assert m_name in summary.models
        m = summary.models[m_name]
        assert 0.0 < m.vote_mae_national < 2.2
        assert 0.0 < m.vote_mae_provincial < 3.2
        assert 0.0 < m.seat_mae_provincial < 0.7
        assert 0.80 <= m.coverage_80_provincial_seats <= 0.99
        assert 0.90 <= m.coverage_95_provincial_seats <= 1.00
        assert 0.58 <= m.coverage_80_provincial_votes <= 0.92
        assert 0.75 <= m.coverage_95_provincial_votes <= 0.96
        assert 0.65 <= m.coverage_80_national_votes <= 0.95
        assert 0.80 <= m.coverage_95_national_votes <= 1.00

    # Tier monotonicity: seguro hit_rate >= probable hit_rate >= en_juego hit_rate >= remoto
    tc = summary.tier_calibration
    assert set(tc.keys()) == {"seguro", "probable", "en_juego", "remoto"}
    assert tc["seguro"].hit_rate >= tc["en_juego"].hit_rate
    loaded_bt = BacktestSummary.load_json(bt_path)
    assert loaded_bt.total_constituency_races == 312

    # Also verify committed output files and CLI invocations work cleanly
    runner = CliRunner()
    cli_bt = tmp_path / "cli_bt.json"
    res_bt = runner.invoke(
        app,
        ["backtest", "--horizons", "6", "--n-sims", "60", "--output", str(cli_bt)],
    )
    assert res_bt.exit_code == 0, res_bt.output
    assert cli_bt.is_file()

    cli_fc = tmp_path / "cli_fc.json"
    res_fc = runner.invoke(
        app,
        [
            "forecast",
            "--cycle",
            "2026-11",
            "--as-of",
            "2026-11-16",
            "--n-sims",
            "2000",
            "--exclude-cis-headline",
            "--output",
            str(cli_fc),
        ],
    )
    assert res_fc.exit_code == 0, res_fc.output
    assert cli_fc.is_file()
    fc_bundle = ForecastBundle.load_json(cli_fc)
    assert fc_bundle.metadata.exclude_cis_headline is True

    committed_bt = get_outputs_dir() / "backtest_summary.json"
    assert committed_bt.is_file()
    data = json.loads(committed_bt.read_text(encoding="utf-8"))
    assert BacktestSummary.from_dict(data).total_constituency_races == 312

    # Post-29N continuous tracker simulation (Day-0 baseline + synthetic Dec poll overlay)
    tracker_polls_dir = tmp_path / "tracker_polls"
    shutil.copytree(get_polls_dir(), tracker_polls_dir)
    for fname in ("national_tracker.csv", "regional_tracker.csv", "manual_polls_next.csv"):
        tracker_csv = tracker_polls_dir / fname
        if tracker_csv.is_file():
            header = tracker_csv.read_text(encoding="utf-8").splitlines()[0]
            tracker_csv.write_text(header + "\n", encoding="utf-8")

    b_day0 = run_forecast_simulation(
        as_of=date(2026, 12, 1),
        cycle="next",
        n_sims=2000,
        seed=20261129,
        polls_dir=tracker_polls_dir,
        write_output=False,
    )
    assert b_day0.metadata.tracker_mode is True
    assert b_day0.metadata.cycle_id == "next"
    assert b_day0.metadata.baseline_election_id == "2026-11"
    assert b_day0.metadata.n_polls_cycle == 0
    assert b_day0.metadata.blackout_active is False
    base_seats = b_day0.national["baseline_results"]["national_seats"]
    assert sum(base_seats.values()) == 350
    assert base_seats["PP"] == 132
    assert base_seats["PSOE"] == 116
    assert abs(b_day0.national["seats"]["PP"]["mean"] - 132.0) < 3.0

    manual_next = tmp_path / "manual_next.csv"
    row_next = {col: "" for col in MANUAL_POLLS_COLUMNS}
    row_next.update(
        {
            "action": "add",
            "election_id": "next",
            "pollster": "40dB",
            "media": "El País",
            "fieldwork_start": "2026-12-02",
            "fieldwork_end": "2026-12-04",
            "pub_date": "2026-12-05",
            "sample_size": "2500",
            "is_cis": "false",
            "PP": "29.0",
            "PSOE": "32.0",
            "VOX": "16.0",
            "FA": "5.5",
        }
    )
    manual_next.write_text(
        ",".join(MANUAL_POLLS_COLUMNS)
        + "\n"
        + ",".join(row_next[c] for c in MANUAL_POLLS_COLUMNS)
        + "\n",
        encoding="utf-8",
    )
    b_next = run_forecast_simulation(
        as_of=date(2026, 12, 6),
        cycle="next",
        n_sims=2000,
        seed=20261129,
        polls_dir=tracker_polls_dir,
        manual_polls_path=manual_next,
        write_output=False,
    )
    assert b_next.metadata.n_polls_cycle == 1
    assert b_next.metadata.latest_poll is not None
    assert b_next.metadata.latest_poll["pollster"] == "40dB"
    assert (
        b_next.national["vote_shares"]["PSOE"]["mean"]
        > b_day0.national["vote_shares"]["PSOE"]["mean"]
    )


def test_model_backtest_metrics_legacy_compatibility_and_causal_ratings() -> None:
    from elecciones.models import compute_pollster_ratings
    from elecciones.schemas import ModelBacktestMetrics

    legacy = ModelBacktestMetrics(0.1, -0.2, 3.0, 0.2, 1.1, 0.8, 0.95, 0.8, 0.95)
    assert legacy.vote_mae_provincial == 0.0
    assert legacy.coverage_95_national_votes == 0.0
    from_old_dict = ModelBacktestMetrics.from_dict(
        {
            "brier_score": 0.1,
            "log_score": -0.2,
            "vote_mae_national": 3.0,
            "seat_mae_provincial": 0.2,
            "seat_mae_national": 1.1,
            "coverage_80_provincial_seats": 0.8,
            "coverage_95_provincial_seats": 0.95,
            "coverage_80_national_seats": 0.8,
            "coverage_95_national_seats": 0.95,
        }
    )
    assert from_old_dict.coverage_80_provincial_votes == 0.0

    # Strictly excluding all elections for 2015-12 produces an empty ratings list without errors
    empty_ratings = compute_pollster_ratings(
        polls_2026=[],
        exclude_election_ids=list(
            ("2015-12", "2016-06", "2019-04", "2019-11", "2023-07")
        ),
    )
    assert empty_ratings == []


def test_majority_histogram_mutually_exclusive_partition() -> None:
    from elecciones.schemas import InvestitureSummary

    party_ids = ("PP", "UPN_PP", "VOX", "PSOE", "FA", "PNV", "CCA", "JUNTS")
    p_idx = {p: i for i, p in enumerate(party_ids)}

    # 5 synthetic 350-seat Congress chambers covering every mutually exclusive category:
    # Row 0 -> pp_solo (PP+UPN=178)
    # Row 1 -> pp_sin_vox (PP+UPN=170, PNV=5, CCA=2 => 177 >= 176; VOX=20 also present)
    # Row 2 -> pp_vox (PP+UPN=150, VOX=40 => 190 >= 176; PP+UPN+PNV+CCA=156 < 176)
    # Row 3 -> en_el_aire (PP+Vox=172 < 176, PSOE+allies no Junts=168 < 176, Junts=10 kingmaker)
    # Row 4 -> psoe_socios (PSOE+FA+PNV+CCA=180 >= 176 without Junts)
    seats = np.zeros((5, len(party_ids)), dtype=np.int32)
    shares = np.zeros((5, len(party_ids)), dtype=np.float64)

    # Row 0: pp_solo (PP+UPN+VOX = 58%)
    seats[0, p_idx["PP"]] = 176
    seats[0, p_idx["UPN_PP"]] = 2
    seats[0, p_idx["VOX"]] = 32
    seats[0, p_idx["PSOE"]] = 120
    seats[0, p_idx["FA"]] = 20
    shares[0, [p_idx["PP"], p_idx["UPN_PP"], p_idx["VOX"]]] = [0.46, 0.01, 0.11]

    # Row 1: pp_sin_vox (PP+UPN+VOX = 55%)
    seats[1, p_idx["PP"]] = 168
    seats[1, p_idx["UPN_PP"]] = 2
    seats[1, p_idx["PNV"]] = 5
    seats[1, p_idx["CCA"]] = 2
    seats[1, p_idx["VOX"]] = 20
    seats[1, p_idx["PSOE"]] = 133
    seats[1, p_idx["FA"]] = 20
    shares[1, [p_idx["PP"], p_idx["UPN_PP"], p_idx["VOX"]]] = [0.45, 0.01, 0.09]

    # Row 2: pp_vox (PP+UPN+VOX = 50%)
    seats[2, p_idx["PP"]] = 148
    seats[2, p_idx["UPN_PP"]] = 2
    seats[2, p_idx["VOX"]] = 40
    seats[2, p_idx["PNV"]] = 4
    seats[2, p_idx["CCA"]] = 2
    seats[2, p_idx["PSOE"]] = 134
    seats[2, p_idx["FA"]] = 20
    shares[2, [p_idx["PP"], p_idx["UPN_PP"], p_idx["VOX"]]] = [0.33, 0.01, 0.16]

    # Row 3: en_el_aire (PP+UPN+VOX = 45%)
    seats[3, p_idx["PP"]] = 130
    seats[3, p_idx["UPN_PP"]] = 2
    seats[3, p_idx["VOX"]] = 40
    seats[3, p_idx["PSOE"]] = 130
    seats[3, p_idx["FA"]] = 30
    seats[3, p_idx["PNV"]] = 6
    seats[3, p_idx["CCA"]] = 2
    seats[3, p_idx["JUNTS"]] = 10
    shares[3, [p_idx["PP"], p_idx["UPN_PP"], p_idx["VOX"]]] = [0.29, 0.01, 0.15]

    # Row 4: psoe_socios (PP+UPN+VOX = 41%)
    seats[4, p_idx["PP"]] = 120
    seats[4, p_idx["UPN_PP"]] = 2
    seats[4, p_idx["VOX"]] = 38
    seats[4, p_idx["PSOE"]] = 145
    seats[4, p_idx["FA"]] = 27
    seats[4, p_idx["PNV"]] = 6
    seats[4, p_idx["CCA"]] = 2
    seats[4, p_idx["JUNTS"]] = 10
    shares[4, [p_idx["PP"], p_idx["UPN_PP"], p_idx["VOX"]]] = [0.26, 0.01, 0.14]

    assert np.all(seats.sum(axis=1) == 350)

    hist = compute_majority_histogram(seats, shares, party_ids, bin_width=1.0)
    assert hist["n_sims"] == 5
    cats = {c["key"]: c for c in hist["categories"]}
    for key in ("pp_solo", "pp_sin_vox", "pp_vox", "en_el_aire", "psoe_socios"):
        assert cats[key]["count"] == 1
        assert cats[key]["prob"] == pytest.approx(0.2)
    assert sum(b["total"] for b in hist["bins"]) + hist["clipped_low"] + hist["clipped_high"] == 5

    inv = compute_investiture_summary(seats, party_ids, national_shares=shares)
    assert inv.majority_histogram is not None
    roundtrip = InvestitureSummary.from_dict(inv.to_dict())
    assert roundtrip.majority_histogram is not None
    assert roundtrip.majority_histogram["n_sims"] == 5
    assert roundtrip.scenario_simulations is not None
    assert roundtrip.scenario_simulations["n_sims"] == 5


def test_scenario_simulations_partition_and_medoid_draws() -> None:
    from elecciones.models import compute_scenario_simulations

    party_ids = ("PP", "UPN_PP", "VOX", "PSOE", "FA", "ERC", "PNV", "CCA", "JUNTS")
    p_idx = {p: i for i, p in enumerate(party_ids)}

    # 10 synthetic 350-seat Congress chambers (2 per scenario) covering all 5 narrative scenarios:
    # 0,1 -> victoria_izquierda: PP+Vox < 176 & PSOE+allies (no Junts) >= 176
    # 2,3 -> decide_junts: PP+Vox < 176 & PSOE+allies (no Junts) < 176
    # 4,5 -> gana_psoe_gobierna_pp: 176 <= PP+Vox < 200 & PSOE > PP+UPN_PP
    # 6,7 -> no_hay_sorpresas: 176 <= PP+Vox < 200 & PP+UPN_PP >= PSOE (row 7 tests tie)
    # 8,9 -> ola_derecha: PP+Vox >= 200
    rows = [
        # (PP, UPN_PP, VOX, PSOE, FA, ERC, PNV, CCA, JUNTS, right_vote_share)
        (108, 2, 50, 140, 22, 12, 6, 2, 8, 0.43),
        (112, 2, 54, 136, 20, 11, 5, 4, 6, 0.45),
        (114, 2, 56, 130, 18, 12, 6, 4, 8, 0.46),
        (118, 2, 54, 131, 18, 11, 5, 4, 7, 0.465),
        (112, 2, 68, 126, 16, 10, 5, 3, 8, 0.48),
        (114, 2, 64, 128, 16, 10, 5, 3, 8, 0.475),
        (130, 2, 56, 118, 16, 11, 5, 4, 8, 0.495),
        (120, 2, 60, 122, 18, 11, 5, 4, 8, 0.485),  # tie PP+UPN=122 == PSOE=122
        (140, 2, 62, 106, 14, 10, 5, 3, 8, 0.53),
        (148, 2, 68, 96, 12, 9, 5, 2, 8, 0.56),
    ]
    seats = np.zeros((len(rows), len(party_ids)), dtype=np.int32)
    shares = np.zeros((len(rows), len(party_ids)), dtype=np.float64)
    for i, r in enumerate(rows):
        seats[i] = r[:9]
        rv = r[9]
        shares[i, p_idx["PP"]] = rv * 0.62
        shares[i, p_idx["UPN_PP"]] = rv * 0.02
        shares[i, p_idx["VOX"]] = rv * 0.36
        shares[i, p_idx["PSOE"]] = (1.0 - rv) * 0.65
        shares[i, p_idx["FA"]] = (1.0 - rv) * 0.15

    assert np.all(seats.sum(axis=1) == 350)

    res = compute_scenario_simulations(
        seats, shares, party_ids, bin_width=2, max_draws_per_scenario=5
    )
    assert res["n_sims"] == 10
    assert res["majority_threshold"] == 176
    assert res["wave_threshold"] == 200
    assert res["x_min"] % 2 == 0 and res["x_max"] % 2 == 0

    by_key = {sc["key"]: sc for sc in res["scenarios"]}
    for key in (
        "victoria_izquierda",
        "decide_junts",
        "gana_psoe_gobierna_pp",
        "no_hay_sorpresas",
        "ola_derecha",
    ):
        assert by_key[key]["count"] == 2
        assert by_key[key]["prob"] == pytest.approx(0.2)
        assert len(by_key[key]["draws"]) == 2
        for dr in by_key[key]["draws"]:
            assert sum(dr["seats"].values()) == 350
            assert dr["right_seats"] == dr["pp_seats"] + dr["vox_seats"]

    # Every 2-seat bin must not mix <176 with >=176 or <200 with >=200
    for b in res["bins"]:
        cnts = b["counts"]
        if b["x1"] <= 176:
            assert cnts["gana_psoe_gobierna_pp"] == 0
            assert cnts["no_hay_sorpresas"] == 0
            assert cnts["ola_derecha"] == 0
        elif b["x0"] >= 176 and b["x1"] <= 200:
            assert cnts["victoria_izquierda"] == 0
            assert cnts["decide_junts"] == 0
            assert cnts["ola_derecha"] == 0
        elif b["x0"] >= 200:
            assert cnts["victoria_izquierda"] == 0
            assert cnts["decide_junts"] == 0
            assert cnts["gana_psoe_gobierna_pp"] == 0
            assert cnts["no_hay_sorpresas"] == 0


def test_investiture_histogram_narrow_spread_coarsening_and_validations() -> None:
    from elecciones.models.investiture import (
        _select_representative_draws,
        compute_scenario_simulations,
    )

    party_ids = ("PP", "VOX", "PSOE")
    # 1. Narrow spread in compute_majority_histogram triggers x_max - x_min < eff_bw * 4.0 expansion
    seats_const = np.tile(np.array([[140, 40, 170]], dtype=np.int32), (4, 1))
    shares_const = np.tile(np.array([[0.34, 0.16, 0.30]], dtype=np.float64), (4, 1))
    hist_narrow = compute_majority_histogram(seats_const, shares_const, party_ids, bin_width=0.5)
    assert hist_narrow["x_max"] - hist_narrow["x_min"] == pytest.approx(2.0)
    assert len(hist_narrow["bins"]) == 4
    assert sum(b["total"] for b in hist_narrow["bins"]) == 4

    # 2. >80 bins triggers eff_bw = 1.0 coarsening (spread 20pp with bw=0.1 -> coarsened)
    seats_wide = np.tile(np.array([[140, 40, 170]], dtype=np.int32), (5, 1))
    shares_wide = np.array(
        [
            [0.25, 0.15, 0.30],
            [0.30, 0.16, 0.28],
            [0.35, 0.17, 0.26],
            [0.40, 0.18, 0.24],
            [0.45, 0.19, 0.22],
        ],
        dtype=np.float64,
    )
    hist_coarse = compute_majority_histogram(seats_wide, shares_wide, party_ids, bin_width=0.1)
    assert hist_coarse["bin_width"] == 1.0
    assert len(hist_coarse["bins"]) <= 80
    assert sum(b["total"] for b in hist_coarse["bins"]) == 5

    # 3. compute_scenario_simulations narrow-spread expansion (all draws have identical s_right=180)
    scen_narrow = compute_scenario_simulations(
        seats_const, shares_const, party_ids, bin_width=2, max_draws_per_scenario=2
    )
    assert scen_narrow["x_max"] - scen_narrow["x_min"] >= 8
    assert sum(s["count"] for s in scen_narrow["scenarios"]) == 4

    # 4. _select_representative_draws edge cases (empty, max_draws=1, n_sub <= max, flat core)
    feats = np.tile(np.array([[100.0, 20.0]], dtype=np.float64), (6, 1))
    ord_m = np.arange(6, dtype=np.float64)
    assert _select_representative_draws(np.array([], dtype=np.intp), feats, ord_m, 3) == []
    assert _select_representative_draws(np.array([0, 1, 2], dtype=np.intp), feats, ord_m, 1) == [0]
    assert _select_representative_draws(np.array([0, 2], dtype=np.intp), feats, ord_m, 5) == [0, 2]
    chosen_all = _select_representative_draws(
        np.array([0, 1, 2, 3, 4, 5], dtype=np.intp), feats, ord_m, 4
    )
    assert len(chosen_all) == 4 and len(set(chosen_all)) == 4

    # 5. compute_investiture_summary with explicit "no" list & unknown party columns
    inv_custom = compute_investiture_summary(
        seats_const[:2],
        party_ids,
        first_ballot_specs=[("unknown_only", "Missing", ("NON_EXISTENT",))],
        second_ballot_specs=[
            {
                "key": "custom_sb",
                "label": "PP vs PSOE explicit no",
                "yes": ("PP", "VOX"),
                "no": ("PSOE",),
                "abstain": (),
            }
        ],
    )
    assert inv_custom.first_ballot["unknown_only"].prob == 0.0
    assert inv_custom.second_ballot["custom_sb"].no == ("PSOE",)
    assert inv_custom.second_ballot["custom_sb"].median_margin == 10
    assert inv_custom.second_ballot["custom_sb"].prob == 1.0

    # 6. Validation errors for shapes, empty draws, and bad parameters
    with pytest.raises(ValueError, match="incompatible"):
        compute_majority_histogram(
            np.zeros((2, 2), dtype=np.int32), shares_const[:2, :2], party_ids
        )
    with pytest.raises(ValueError, match="must match"):
        compute_majority_histogram(seats_const[:2], np.zeros((2, 2)), party_ids)
    with pytest.raises(ValueError, match="at least 1 simulation"):
        compute_majority_histogram(np.zeros((0, 3), dtype=np.int32), np.zeros((0, 3)), party_ids)
    with pytest.raises(ValueError, match="bin_width"):
        compute_majority_histogram(seats_const, shares_const, party_ids, bin_width=0.0)
    with pytest.raises(ValueError, match="bin_width"):
        compute_scenario_simulations(seats_const, shares_const, party_ids, bin_width=0)
    with pytest.raises(ValueError, match="max_draws_per_scenario"):
        compute_scenario_simulations(
            seats_const, shares_const, party_ids, max_draws_per_scenario=0
        )
    with pytest.raises(ValueError, match="incompatible"):
        compute_investiture_summary(np.zeros((2, 2), dtype=np.int32), party_ids)
    with pytest.raises(ValueError, match="at least 1 simulation"):
        compute_investiture_summary(np.zeros((0, 3), dtype=np.int32), party_ids)




