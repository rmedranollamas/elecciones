"""Behavioral and contract validation tests for ``elecciones.schemas``."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest

from elecciones.config import get_outputs_dir
from elecciones.models.dhondt import allocate_dhondt_loreg
from elecciones.schemas import (
    ALL_CPROS,
    AllocationInput,
    AllocationResult,
    BacktestSummary,
    BatchAllocationResult,
    ConstituenciesCatalog,
    Constituency,
    ConstituencyElectionResult,
    ConstituencyForecast,
    ForecastBundle,
    ForecastMetadata,
    InvestitureSummary,
    LastSeatBattle,
    ManualPollOverlay,
    ModelBacktestMetrics,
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
    TierCalibrationBucket,
    VoteShareInterval,
    classify_seat_tier,
    district_simplex_sum,
    load_constituencies_catalog,
    load_parties_catalog,
    neutralize_csv_cell,
    normalize_codauto,
    normalize_cpro,
    parse_allocation_payload,
    parse_bool_token,
    parse_iso_date,
    pct_to_share,
    sanitize_poll_text,
    share_to_pct,
    validate_poll_label,
)


def test_primitives_sanitization_and_tokens() -> None:
    assert sanitize_poll_text("  Sigma\u200e\t Dos \x07 ") == "Sigma Dos"
    assert neutralize_csv_cell("") == ""
    assert neutralize_csv_cell("Sigma Dos") == "Sigma Dos"
    assert neutralize_csv_cell("=CMD()") == "'=CMD()"
    assert neutralize_csv_cell("  +SUM(A1)") == "'  +SUM(A1)"

    assert validate_poll_label("  ", "media", allow_empty=True) == ""
    assert validate_poll_label("Sigma Dos", "pollster") == "Sigma Dos"
    with pytest.raises(SchemaValidationError, match="must be a string"):
        validate_poll_label(123, "pollster")
    with pytest.raises(SchemaValidationError, match="non-empty string"):
        validate_poll_label("  ", "pollster")
    with pytest.raises(SchemaValidationError, match="exceeds maximum length"):
        validate_poll_label("X" * 65, "pollster")
    with pytest.raises(SchemaValidationError, match="URLs"):
        validate_poll_label("https://evil.example", "pollster")
    with pytest.raises(SchemaValidationError, match="reserved '__'"):
        validate_poll_label("__internal", "pollster", reject_reserved_prefix=True)
    with pytest.raises(SchemaValidationError, match="CSV formula"):
        validate_poll_label("=1+1", "pollster", reject_formula_prefix=True)

    assert normalize_cpro(1) == "01"
    assert normalize_cpro("52") == "52"
    for bad_cpro in (True, "abc", "00", "53"):
        with pytest.raises(SchemaValidationError, match="cpro"):
            normalize_cpro(bad_cpro)

    assert normalize_codauto("09") == "09"
    for bad_cod in (False, "zz", "00", "20"):
        with pytest.raises(SchemaValidationError, match="codauto"):
            normalize_codauto(bad_cod)

    assert parse_iso_date(date(2026, 11, 29)) == date(2026, 11, 29)
    assert parse_iso_date("2026-11-29") == date(2026, 11, 29)
    with pytest.raises(SchemaValidationError, match="datetime"):
        parse_iso_date(datetime(2026, 11, 29, 12, 0))
    with pytest.raises(SchemaValidationError, match="ISO date string"):
        parse_iso_date(20261129)  # type: ignore[arg-type]
    with pytest.raises(SchemaValidationError, match="Invalid ISO date"):
        parse_iso_date("2026/11/29")

    assert parse_bool_token(True, "b") is True
    assert parse_bool_token("yes", "b") is True
    assert parse_bool_token("0", "b") is False
    assert parse_bool_token(1, "b") is True
    assert parse_bool_token(0, "b") is False
    for bad_bool in ("maybe", 2):
        with pytest.raises(SchemaValidationError, match="Invalid boolean"):
            parse_bool_token(bad_bool, "b")

    assert pct_to_share(25.0) == pytest.approx(0.25)
    assert share_to_pct(0.25) == pytest.approx(25.0)
    with pytest.raises(SchemaValidationError, match="Percentage point"):
        pct_to_share(150.0)
    with pytest.raises(SchemaValidationError, match="Unit share"):
        share_to_pct(1.5)
    with pytest.raises(SchemaValidationError, match="finite"):
        pct_to_share(float("nan"))

    assert classify_seat_tier(1.0) == "seguro"
    assert classify_seat_tier(0.85) == "probable"
    assert classify_seat_tier(0.30) == "en_juego"
    assert classify_seat_tier(0.10) == "remoto"
    assert classify_seat_tier(0.049) is None
    assert classify_seat_tier(0.0) is None
    with pytest.raises(SchemaValidationError, match="in \\[0, 1\\]"):
        classify_seat_tier(-0.01)

    assert district_simplex_sum({"PP": 0.9}, 0.1) == pytest.approx(1.0)
    assert district_simplex_sum({"PP": 0.9, "BLANK": 0.1}, 0.5) == pytest.approx(1.0)


def test_senate_constituency_and_catalogs_validation(tmp_path: Path) -> None:
    sub = SubdistrictSenateSpec(
        id="07-MALLORCA", name="Mallorca", direct_seats=3, max_votes_per_ballot=2
    )
    assert SubdistrictSenateSpec.from_dict(sub.to_dict()) == sub
    with pytest.raises(SchemaValidationError, match="direct_seats"):
        SubdistrictSenateSpec(id="x", name="X", direct_seats=0, max_votes_per_ballot=1)
    with pytest.raises(SchemaValidationError, match="max_votes_per_ballot"):
        SubdistrictSenateSpec(id="x", name="X", direct_seats=2, max_votes_per_ballot=3)

    sen = SenateSpec(direct_seats=3, max_votes_per_ballot=2, subdistricts=(sub,))
    assert SenateSpec.from_dict(sen.to_dict()) == sen
    with pytest.raises(SchemaValidationError, match="direct_seats"):
        SenateSpec(direct_seats=0, max_votes_per_ballot=1)
    with pytest.raises(SchemaValidationError, match="must be in"):
        SenateSpec(direct_seats=2, max_votes_per_ballot=3)
    with pytest.raises(SchemaValidationError, match="direct_seats"):
        SenateSpec(direct_seats=4, max_votes_per_ballot=2, subdistricts=(sub,))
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

    # Constituency normalizes int cpro/codauto, tracks optional fields in to_dict, enforces rules
    con = Constituency(
        cpro="7",
        name="Illes Balears",
        short_name="Baleares",
        codauto="4",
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
    assert con.cpro == "07" and con.codauto == "04" and con.is_autonomous_city is False
    assert Constituency.from_dict(con.to_dict()) == con
    con_minimal = Constituency(
        cpro="51",
        name="Ceuta",
        short_name="Ceuta",
        codauto="18",
        ccaa_name="Ceuta",
        district_type="autonomous_city",
        threshold=0.0,
        seats_2019=1,
        seats_2023=1,
        seats_2026=1,
        senate=SenateSpec(direct_seats=2, max_votes_per_ballot=2),
        cartogram_row=9,
        cartogram_col=3,
    )
    assert con_minimal.is_autonomous_city is True
    assert "censo_2023" not in con_minimal.to_dict()
    assert "validos_2023" not in con_minimal.to_dict()

    base_c = con.to_dict()
    for field, val, msg in (
        ("district_type", "island", "district_type"),
        ("district_type", "autonomous_city", "province"),
        ("threshold", 0.05, "threshold=0.03"),
        ("seats_2026", 1, "seats_2026 >= 2"),
        ("cartogram_row", -1, "cartogram_row"),
        ("cartogram_col", -1, "cartogram_col"),
        ("censo_2023", 0, "censo_2023"),
        ("validos_2023", -1, "validos_2023"),
    ):
        mut = dict(base_c)
        mut[field] = val
        with pytest.raises(SchemaValidationError, match=msg):
            Constituency.from_dict(mut)
    for bad_city in (
        {**con_minimal.to_dict(), "district_type": "province"},
        {**con_minimal.to_dict(), "threshold": 0.03},
        {**con_minimal.to_dict(), "seats_2026": 2},
    ):
        with pytest.raises(SchemaValidationError):
            Constituency.from_dict(bad_city)

    # Real catalog + mutation errors
    cat = load_constituencies_catalog()
    assert len(cat.by_cpro()) == 52
    assert len(cat.by_codauto()) == 19
    assert cat.get(28).cpro == "28"
    with pytest.raises(SchemaValidationError, match="out of range"):
        cat.get("99")

    cat_d = cat.to_dict()
    bad_len = dict(cat_d, constituencies=cat_d["constituencies"][:51])
    with pytest.raises(SchemaValidationError, match="Expected 52"):
        ConstituenciesCatalog.from_dict(bad_len)

    dup_cpro = {**cat_d, "constituencies": [dict(x) for x in cat_d["constituencies"]]}
    dup_cpro["constituencies"][1]["cpro"] = dup_cpro["constituencies"][0]["cpro"]
    with pytest.raises(SchemaValidationError, match="Missing/duplicate"):
        ConstituenciesCatalog.from_dict(dup_cpro)

    bad_ccaa = {**cat_d, "constituencies": [dict(x) for x in cat_d["constituencies"]]}
    bad_ccaa["constituencies"][0]["ccaa_name"] = "Wrong Name"
    with pytest.raises(SchemaValidationError, match="ccaa_name mismatch"):
        ConstituenciesCatalog.from_dict(bad_ccaa)

    miss_cod = {**cat_d, "constituencies": [dict(x) for x in cat_d["constituencies"]]}
    for item in miss_cod["constituencies"]:
        if item["codauto"] == "19":
            item["codauto"] = "18"
            item["ccaa_name"] = "Ceuta"
    with pytest.raises(SchemaValidationError, match="Missing INE codauto"):
        ConstituenciesCatalog.from_dict(miss_cod)

    dup_coord = {**cat_d, "constituencies": [dict(x) for x in cat_d["constituencies"]]}
    c0 = dup_coord["constituencies"][0]
    dup_coord["constituencies"][1]["cartogram_row"] = c0["cartogram_row"]
    dup_coord["constituencies"][1]["cartogram_col"] = c0["cartogram_col"]
    with pytest.raises(SchemaValidationError, match="Duplicate"):
        ConstituenciesCatalog.from_dict(dup_coord)

    bad_sen_sum = {**cat_d, "total_senate_direct_seats": 999}
    with pytest.raises(SchemaValidationError, match=r"senate\.direct_seats sum"):
        ConstituenciesCatalog.from_dict(bad_sen_sum)

    no_sen_check = ConstituenciesCatalog.from_dict(
        {**cat_d, "total_senate_direct_seats": None, "election_date": "2023-07-23"}
    )
    assert "total_senate_direct_seats" not in no_sen_check.to_dict()

    for cpro_bad, new_seats, match in (("28", 37, "Madrid"), ("11", 9, "Cádiz")):
        mut_cons = [dict(x) for x in cat_d["constituencies"]]
        for item in mut_cons:
            if item["cpro"] == cpro_bad:
                item["seats_2026"] = new_seats
            elif item["cpro"] == "08":
                item["seats_2026"] += 38 - new_seats if cpro_bad == "28" else 8 - new_seats
        with pytest.raises(SchemaValidationError, match=match):
            ConstituenciesCatalog.from_dict({**cat_d, "constituencies": mut_cons})

    # PartySpec & PartiesCatalog
    ps = PartySpec(
        id="PP",
        name="Partido Popular",
        short_name="PP",
        color="#0055A7",
        national_group="PP",
        bloc="right",
        boe_mask_2026={c: 1 for c in ALL_CPROS},
    )
    assert "aliases" not in ps.to_dict()
    assert ps.contests(28) is True
    ps_with_alias = PartySpec.from_dict({**ps.to_dict(), "aliases": ["Popular"]})
    assert ps_with_alias.aliases == ("Popular",)
    assert ps_with_alias.to_dict()["aliases"] == ["Popular"]

    for bad_party in (
        {**ps.to_dict(), "color": "blue"},
        {**ps.to_dict(), "national_group": "UNKNOWN"},
        {**ps.to_dict(), "boe_mask_2026": {**ps.boe_mask_2026, "28": 2}},
        {**ps.to_dict(), "boe_mask_2026": {"28": 1}},
    ):
        with pytest.raises(SchemaValidationError):
            PartySpec.from_dict(bad_party)
    with pytest.raises(SchemaValidationError, match="national_group"):
        PartySpec(
            id="X",
            name="X",
            short_name="X",
            color="#112233",
            national_group="BAD",  # type: ignore[arg-type]
            bloc="other",
            boe_mask_2026=ps.boe_mask_2026,
        )

    pcat = PartiesCatalog(parties=(ps,))
    pcat_path = tmp_path / "parties.json"
    pcat.save_json(pcat_path)
    reloaded = PartiesCatalog.load_json(pcat_path)
    assert reloaded.party_ids() == ("PP",)
    assert reloaded.get("PP").id == "PP"
    with pytest.raises(KeyError):
        reloaded.get("NOPE")
    assert reloaded.mask_matrix(ALL_CPROS)[0] == [1]

    with pytest.raises(SchemaValidationError, match="Failed to load JSON"):
        PartiesCatalog.load_json(tmp_path / "missing.json")
    with pytest.raises(SchemaValidationError, match="must not be empty"):
        PartiesCatalog(parties=())
    with pytest.raises(SchemaValidationError, match="Duplicate party IDs"):
        PartiesCatalog(parties=(ps, ps))
    zero_mask = {c: 0 for c in ALL_CPROS}
    p_none = PartySpec("NONE", "None", "N", "#000000", "OTROS", "other", zero_mask)
    with pytest.raises(SchemaValidationError, match="0 proclaimed"):
        PartiesCatalog(parties=(p_none,))
    real_pcat = load_parties_catalog()
    assert "PP" in real_pcat.party_ids()


def test_polls_and_manual_overlays_csv_and_dict_validation() -> None:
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
    assert poll.fieldwork_days == 3
    assert poll.midpoint_date == date(2026, 11, 11)
    assert poll.effective_pub_date == date(2026, 11, 13)
    assert poll.party_percentages()["PP"] == pytest.approx(35.0)
    assert PollRecord.from_dict(poll.to_dict()) == poll

    no_pub = PollRecord(
        election_id="2026-11",
        pollster="40dB.",
        fieldwork_start=date(2026, 11, 1),
        fieldwork_end=date(2026, 11, 3),
        party_shares={"PP": 0.31},
    )
    assert no_pub.effective_pub_date == date(2026, 11, 3)
    csv_row = no_pub.to_csv_row(["PP", "PSOE"])
    assert csv_row["PP"] == "31.00" and csv_row["PSOE"] == ""
    assert PollRecord.from_csv_row(csv_row, party_columns=["PP", "PSOE"]).party_shares == {
        "PP": pytest.approx(0.31)
    }

    # CSV parsing errors (float/int cell failures, missing cell tokens)
    with pytest.raises(SchemaValidationError, match="Invalid integer"):
        PollRecord.from_csv_row(
            {
                "election_id": "2026-11",
                "pollster": "X",
                "fieldwork_start": "2026-11-01",
                "fieldwork_end": "2026-11-02",
                "sample_size": "inf",
                "PP": "30",
            }
        )
    with pytest.raises(SchemaValidationError, match="Non-finite float"):
        PollRecord.from_csv_row(
            {
                "election_id": "2026-11",
                "pollster": "X",
                "fieldwork_start": "2026-11-01",
                "fieldwork_end": "2026-11-02",
                "turnout": "inf",
                "PP": "30",
            }
        )
    with pytest.raises(SchemaValidationError, match="Invalid float"):
        PollRecord.from_csv_row(
            {
                "election_id": "2026-11",
                "pollster": "X",
                "fieldwork_start": "2026-11-01",
                "fieldwork_end": "2026-11-02",
                "PP": "bad",
            }
        )
    rec_nan_cell = PollRecord.from_csv_row(
        {
            "election_id": "2026-11",
            "pollster": "X",
            "fieldwork_start": "2026-11-01",
            "fieldwork_end": "2026-11-02",
            "PP": 32.0,
            "PSOE": float("nan"),
            "VOX": None,
        }
    )
    assert rec_nan_cell.party_shares == {"PP": pytest.approx(0.32)}
    with pytest.raises(SchemaValidationError, match="Invalid float"):
        PollRecord.from_csv_row(
            {
                "election_id": "2026-11",
                "pollster": "X",
                "fieldwork_start": "2026-11-01",
                "fieldwork_end": "2026-11-02",
                "PP": "abc",
            }
        )

    # PollRecord validation errors
    base_p: dict[str, Any] = {
        "election_id": "2026-11",
        "pollster": "A",
        "media": "M",
        "fieldwork_start": "2026-11-01",
        "fieldwork_end": "2026-11-02",
        "party_shares": {"PP": 0.3},
    }
    bad_polls: tuple[Any, ...] = (
        {**base_p, "fieldwork_start": "2026-11-05"},
        {**base_p, "sample_size": 0},
        {**base_p, "turnout": 1.2},
        {**base_p, "party_shares": {"PP": 1.2}},
        {**base_p, "party_shares": {}},
        {**base_p, "party_shares": {"PP": 0.6, "PSOE": 0.5}},
        [],
    )
    for bad_p in bad_polls:
        with pytest.raises(SchemaValidationError):
            PollRecord.from_dict(bad_p)

    # RegionalPollRecord
    reg = RegionalPollRecord(
        scope_type="province",
        scope_code="28",
        pollster="GAD3",
        fieldwork_start=date(2026, 10, 1),
        fieldwork_end=date(2026, 10, 5),
        party_shares={"PP": 0.42},
    )
    assert RegionalPollRecord.from_dict(reg.to_dict()) == reg
    reg_ccaa = RegionalPollRecord.from_dict(
        {**reg.to_dict(), "scope_type": "ccaa", "scope_code": "13"}
    )
    assert reg_ccaa.scope_code == "13"
    with pytest.raises(SchemaValidationError, match="scope_type"):
        RegionalPollRecord(
            scope_type="moon",  # type: ignore[arg-type]
            scope_code="28",
            pollster="X",
            fieldwork_start=date(2026, 10, 1),
            fieldwork_end=date(2026, 10, 2),
            party_shares={"PP": 0.3},
        )
    for bad_st in ("moon", "region"):
        with pytest.raises(SchemaValidationError, match="scope_type"):
            RegionalPollRecord.from_dict({**reg.to_dict(), "scope_type": bad_st})
        with pytest.raises(SchemaValidationError, match="scope_type"):
            RegionalPollRecord.from_csv_row(
                {
                    "scope_type": bad_st,
                    "scope_code": "28",
                    "pollster": "X",
                    "fieldwork_start": "2026-10-01",
                    "fieldwork_end": "2026-10-02",
                    "PP": "30",
                }
            )

    # ManualPollOverlay add / override / exclude
    ov_add = ManualPollOverlay.from_csv_row(
        {
            "action": "add",
            "election_id": "2026-11",
            "pollster": "Sigma Dos",
            "media": "El Mundo",
            "fieldwork_start": "2026-11-10",
            "fieldwork_end": "2026-11-12",
            "PP": "35",
        }
    )
    assert ov_add.action == "add"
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
    with pytest.raises(SchemaValidationError, match="Invalid manual action"):
        ManualPollOverlay(action="drop", poll=poll)  # type: ignore[arg-type]
    with pytest.raises(SchemaValidationError, match="Invalid manual poll action"):
        ManualPollOverlay.from_csv_row({"action": "bogus"})


def test_allocation_and_election_result_contracts() -> None:
    # AllocationInput.to_dict, with_otros_as_blank, float vs int mode, and errors
    ai = AllocationInput(
        seats=5,
        party_votes={"PP": 1000, "PSOE": 800, "OTROS": 200},
        blank_votes=50,
        null_votes=25,
        cpro="28",
    )
    ai_d = ai.to_dict()
    assert ai_d["cpro"] == "28"
    assert ai_d["null_votes"] == 25
    assert ai_d["threshold"] == pytest.approx(0.03)
    assert AllocationInput.from_dict(ai_d) == ai

    ai_no_opt = AllocationInput(seats=3, party_votes={"PP": 100})
    assert "null_votes" not in ai_no_opt.to_dict()
    assert "cpro" not in ai_no_opt.to_dict()
    assert ai_no_opt.with_otros_as_blank() is ai_no_opt

    folded = ai.with_otros_as_blank()
    assert "OTROS" not in folded.party_votes
    assert folded.blank_votes == 250
    assert folded.valid_votes == 2050

    ai_float = AllocationInput.from_dict(
        {"seats": 3, "party_votes": {"PP": 0.55, "PSOE": 0.45}}
    )
    assert ai_float.is_integer_mode is False
    assert ai_float.valid_votes == pytest.approx(1.0)

    bad_ai_cases: tuple[tuple[dict[str, Any], str], ...] = (
        ({"seats": 0, "party_votes": {"PP": 100}}, "seats"),
        ({"seats": 3, "party_votes": {}}, "non-empty"),
        ({"seats": 3, "party_votes": {"PP": -1}}, "Negative"),
        ({"seats": 3, "party_votes": {"PP": 100}, "blank_votes": -1}, "blank_votes"),
        ({"seats": 3, "party_votes": {"PP": 100}, "null_votes": -1}, "null_votes"),
        ({"seats": 3, "party_votes": {"PP": 0}, "blank_votes": 0}, "valid_votes"),
        (
            {
                "seats": 1,
                "party_votes": {"PP": 0},
                "blank_votes": 10,
                "is_autonomous_city": True,
            },
            "Autonomous city",
        ),
        ({"seats": 3, "party_votes": {"PP": 100}, "threshold": 1.0}, "threshold"),
    )
    for bad_ai, match in bad_ai_cases:
        with pytest.raises(SchemaValidationError, match=match):
            AllocationInput.from_dict(bad_ai)
    with pytest.raises(SchemaValidationError, match="missing required field 'seats'"):
        AllocationInput.from_dict({"party_votes": {"PP": 10}})
    with pytest.raises(SchemaValidationError, match="missing required field 'party_votes'"):
        AllocationInput.from_dict({"seats": 1})

    # QuotientEntry, RunnerUpGap, LastSeatBattle, AllocationResult, BatchAllocationResult
    qe = QuotientEntry(party="PP", divisor=1, quotient=100.0, won=True, global_rank=1)
    assert QuotientEntry.from_dict(qe.to_dict()) == qe
    assert "global_rank" not in QuotientEntry("PP", 1, 100.0, True).to_dict()
    for bad_qe in (
        {"party": "PP", "divisor": 0, "quotient": 1.0, "won": True},
        {"party": "PP", "divisor": 1, "quotient": -1.0, "won": True},
        {"party": "PP", "divisor": 1, "quotient": 1.0, "won": True, "global_rank": 0},
    ):
        with pytest.raises(SchemaValidationError):
            QuotientEntry.from_dict(bad_qe)

    rug = RunnerUpGap.from_dict({"party": "PSOE", "vote_gap_pp": 1.2, "vote_gap_abs": 500})
    assert rug.to_dict()["vote_gap_abs"] == 500
    with pytest.raises(SchemaValidationError, match="vote_gap_pp"):
        RunnerUpGap(party="PP", vote_gap_pp=-0.1, vote_gap_abs=1)
    with pytest.raises(SchemaValidationError, match="vote_gap_abs"):
        RunnerUpGap(party="PP", vote_gap_pp=0.1, vote_gap_abs=-1)

    lsb = LastSeatBattle(holder="PP", cutoff_quotient=500.0, runners_up=(rug,))
    assert LastSeatBattle.from_dict(lsb.to_dict()) == lsb
    with pytest.raises(SchemaValidationError, match="cutoff_quotient"):
        LastSeatBattle(holder="PP", cutoff_quotient=-1.0)

    alloc_res = allocate_dhondt_loreg({"PP": 1000, "PSOE": 900}, seats=3, cpro="28")
    alloc_d = alloc_res.to_dict(include_quotients=True)
    assert "quotients" in alloc_d and "quotient_table" in alloc_d
    assert AllocationResult.from_dict(alloc_d).seats == alloc_res.seats
    for bad_ar in (
        {"valid_votes": 0, "eligible_parties": (), "seats": {"PP": 0}, "cutoff_quotient": 0.0},
        {
            "valid_votes": 10,
            "eligible_parties": (),
            "seats": {"PP": 0},
            "cutoff_quotient": 0.0,
            "ties_broken": -1,
        },
        {
            "valid_votes": 10,
            "eligible_parties": (),
            "seats": {"PP": 0},
            "cutoff_quotient": -0.5,
        },
        {"valid_votes": 10, "eligible_parties": (), "seats": {"PP": -1}, "cutoff_quotient": 0.0},
    ):
        with pytest.raises(SchemaValidationError):
            AllocationResult.from_dict(bad_ar)

    ar_zero_party = AllocationResult(
        valid_votes=100,
        eligible_parties=("PP",),
        seats={"PP": 1, "PSOE": 0},
        cutoff_quotient=100.0,
        cpro="51",
    )
    batch = BatchAllocationResult.from_results([ar_zero_party])
    assert batch.total_seats == 1
    assert BatchAllocationResult.from_dict(batch.to_dict()).national_seats["PP"] == 1
    with pytest.raises(SchemaValidationError, match="at least 1"):
        BatchAllocationResult.from_results([])
    with pytest.raises(SchemaValidationError, match="at least 1"):
        BatchAllocationResult(constituencies=(), total_seats=0, national_seats={})
    with pytest.raises(SchemaValidationError, match="total_seats"):
        BatchAllocationResult(
            constituencies=(ar_zero_party,), total_seats=2, national_seats={"PP": 1}
        )
    with pytest.raises(SchemaValidationError, match="must be >= 0"):
        BatchAllocationResult(
            constituencies=(ar_zero_party,), total_seats=1, national_seats={"PP": -1}
        )
    with pytest.raises(SchemaValidationError, match="national_seats mismatch"):
        BatchAllocationResult(
            constituencies=(ar_zero_party,), total_seats=1, national_seats={"PP": 2}
        )
    with pytest.raises(SchemaValidationError, match="total_ties_broken"):
        BatchAllocationResult(
            constituencies=(ar_zero_party,),
            total_seats=1,
            national_seats={"PP": 1},
            total_ties_broken=1,
        )

    # parse_allocation_payload variants & errors
    single_in = parse_allocation_payload({"seats": 3, "party_votes": {"PP": 100}})
    assert isinstance(single_in, AllocationInput)
    list_in = parse_allocation_payload(
        {"constituencies": [{"seats": 3, "party_votes": {"PP": 100}}]}
    )
    assert isinstance(list_in, list) and len(list_in) == 1
    map_in = parse_allocation_payload(
        {"constituencies": {"51": {"seats": 1, "party_votes": {"PP": 100}}}}
    )
    assert isinstance(map_in, list) and map_in[0].cpro == "51"
    with pytest.raises(SchemaValidationError, match="mapping must not be empty"):
        parse_allocation_payload({"constituencies": {}})
    with pytest.raises(SchemaValidationError, match="list must not be empty"):
        parse_allocation_payload({"constituencies": []})

    # ConstituencyElectionResult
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
    assert ConstituencyElectionResult.from_dict(cer.to_dict()) == cer
    csv_cer = cer.to_csv_row()
    assert csv_cer["votes_PP"] == 20_000
    assert ConstituencyElectionResult.from_csv_row(csv_cer) == cer
    assert cer.to_allocation_input().valid_votes == 34_500

    with pytest.raises(SchemaValidationError, match="Invalid integer cell"):
        ConstituencyElectionResult.from_csv_row({**csv_cer, "seats": "bad"})
    for bad_cer in (
        {**cer.to_dict(), "seats": 0},
        {**cer.to_dict(), "censo": -1},
        {**cer.to_dict(), "validos": 0},
        {**cer.to_dict(), "party_votes": {"PP": -1, "PSOE": 14_000}},
        {**cer.to_dict(), "validos": 34_000, "votantes": 34_500},
        {**cer.to_dict(), "votantes": 34_000},
        {**cer.to_dict(), "party_seats": {"PP": 2, "PSOE": 0}},
    ):
        with pytest.raises(SchemaValidationError):
            ConstituencyElectionResult.from_dict(bad_cer)


def test_forecast_investiture_backtest_and_rating_schemas(tmp_path: Path) -> None:
    # ForecastMetadata
    fm = ForecastMetadata(
        generated_at=datetime(2026, 12, 1, 12, 0).isoformat(),
        as_of_date="2026-12-01",
        election_date="2030-11-29",
        n_sims=100,
        seed=42,
        engine="ensemble",
        exclude_cis_headline=False,
        blackout_active=False,
        simulation_runtime_ms=12.5,
        latest_poll={"pollster": "40dB."},
        n_polls_2026=600,
        cycle_id="next",
        tracker_mode=True,
        baseline_election_id="2026-11",
        baseline_election_date="2026-11-29",
        n_polls_cycle=2,
    )
    assert ForecastMetadata.from_dict(fm.to_dict()) == fm
    fm_min = ForecastMetadata.from_dict(
        {**fm.to_dict(), "engine": "kernel", "n_polls_2026": None, "tracker_mode": False}
    )
    assert fm_min.engine == "kernel" and "n_polls_2026" not in fm_min.to_dict()
    assert (
        ForecastMetadata.from_dict({**fm.to_dict(), "engine": "state_space"}).engine
        == "state_space"
    )
    for bad_fm in (
        {**fm.to_dict(), "generated_at": "bad"},
        {**fm.to_dict(), "n_sims": 0},
        {**fm.to_dict(), "engine": "bogus"},
        {**fm.to_dict(), "simulation_runtime_ms": -1.0},
        {**fm.to_dict(), "n_polls_2026": -1},
        {**fm.to_dict(), "n_polls_cycle": -1},
    ):
        with pytest.raises(SchemaValidationError):
            ForecastMetadata.from_dict(bad_fm)

    # VoteShareInterval, PartyNationalSeats, SeatSlot, PartyConstituencyProjection
    with pytest.raises(SchemaValidationError, match="out of \\[0, 1\\]"):
        VoteShareInterval(mean=1.2, median=0.3, p5=0.1, p10=0.2, p90=0.4, p95=0.5)
    with pytest.raises(SchemaValidationError, match="p5 <= p10"):
        VoteShareInterval(mean=0.3, median=0.3, p5=0.25, p10=0.20, p90=0.4, p95=0.5)
    with pytest.raises(SchemaValidationError, match="median <= p90"):
        VoteShareInterval(mean=0.3, median=0.35, p5=0.1, p10=0.2, p90=0.3, p95=0.4)
    vsi = VoteShareInterval.from_dict(
        {"mean": 0.3, "median": 0.3, "p5": 0.25, "p10": 0.27, "p90": 0.33, "p95": 0.35}
    )
    assert vsi.to_dict()["median"] == 0.3

    with pytest.raises(SchemaValidationError, match="mean seats"):
        PartyNationalSeats(-1.0, 1, 0, 0, 2, 2, 0, 1, 0)
    with pytest.raises(SchemaValidationError, match="must be >= 0"):
        PartyNationalSeats(1.0, 1, 0, 0, 2, 2, -1, 1, 0)
    with pytest.raises(SchemaValidationError, match="quantile order"):
        PartyNationalSeats(10.0, 10, 8, 9, 7, 12, 5, 2, 1)
    pns = PartyNationalSeats.from_dict(
        {
            "mean": 100.0,
            "median": 100,
            "p5": 90,
            "p10": 95,
            "p90": 105,
            "p95": 110,
            "seguros": 80,
            "probables": 15,
            "en_juego": 5,
        }
    )
    assert pns.remotos == 0

    with pytest.raises(SchemaValidationError, match="rank must be >= 1"):
        SeatSlot(party="PP", rank=0, prob=0.9, tier="probable")
    with pytest.raises(SchemaValidationError, match=r"SeatSlot\.prob"):
        SeatSlot(party="PP", rank=1, prob=1.1, tier="seguro")
    with pytest.raises(SchemaValidationError, match=r"SeatSlot\.tier"):
        SeatSlot(party="PP", rank=1, prob=0.9, tier="bogus")  # type: ignore[arg-type]
    with pytest.raises(SchemaValidationError, match=r"SeatSlot\.tier"):
        SeatSlot.from_dict({"party": "PP", "rank": 1, "prob": 0.9, "tier": "unknown"})
    with pytest.raises(SchemaValidationError, match="!= 'probable'"):
        SeatSlot(party="PP", rank=1, prob=0.90, tier="seguro")

    base_pcp = {
        "vote_share_mean": 0.4,
        "vote_share_p10": 0.35,
        "vote_share_p90": 0.45,
        "seats_mean": 1.0,
        "seats_median": 1,
        "seats_p5": 0,
        "seats_p10": 1,
        "seats_p90": 2,
        "seats_p95": 2,
        "seguros": 0,
        "probables": 1,
        "en_juego": 1,
        "prob_at_least_one": 0.9,
    }
    for bad_k, bad_v in (
        ("vote_share_mean", 1.2),
        ("seats_mean", -0.1),
        ("seguros", -1),
        ("vote_share_p10", 0.48),
        ("seats_p10", 3),
    ):
        with pytest.raises(SchemaValidationError):
            PartyConstituencyProjection.from_dict({**base_pcp, bad_k: bad_v})

    # PactProbability, SecondBallotScenario, InvestitureSummary
    base_pact: dict[str, Any] = {
        "label": "P",
        "parties": ["PP"],
        "prob": 0.5,
        "median_seats": 100,
        "p10": 90,
        "p90": 110,
    }
    for bad_pact in (
        {**base_pact, "parties": ["PP", "PP"]},
        {**base_pact, "prob": 1.5},
        {**base_pact, "median_seats": -1},
        {**base_pact, "median_seats": 80},
    ):
        with pytest.raises(SchemaValidationError):
            PactProbability.from_dict(bad_pact)

    base_sb: dict[str, Any] = {
        "label": "S",
        "yes": ["PP"],
        "no": ["VOX"],
        "abstain": [],
        "prob": 0.1,
        "median_margin": 0,
    }
    for bad_sb in (
        {**base_sb, "yes": []},
        {**base_sb, "yes": ["PP", "PP"]},
        {**base_sb, "no": ["PP"]},
        {**base_sb, "prob": -0.1},
    ):
        with pytest.raises(SchemaValidationError):
            SecondBallotScenario.from_dict(bad_sb)

    pact_ok = PactProbability("PP+VOX", ("PP", "VOX"), 0.5, 176, 165, 185)
    sb_ok = SecondBallotScenario("PP", ("PP",), ("PSOE",), (), 0.5, 5)
    inv_full = InvestitureSummary(
        first_ballot={"pp": pact_ok},
        second_ballot={"pp": sb_ok},
        deadlock_prob=0.1,
        majority_histogram={"n_sims": 10, "categories": [], "bins": []},
        scenario_simulations={"n_sims": 10, "scenarios": [], "bins": []},
        pact_presets={"pp": ["PP"]},
    )
    assert InvestitureSummary.from_dict(inv_full.to_dict()) == inv_full
    inv_min = InvestitureSummary(
        first_ballot={"pp": pact_ok}, second_ballot={"pp": sb_ok}, deadlock_prob=0.1
    )
    assert "majority_histogram" not in inv_min.to_dict()
    base_inv: dict[str, Any] = {
        "first_ballot": {"a": pact_ok.to_dict()},
        "second_ballot": {"b": sb_ok.to_dict()},
        "deadlock_prob": 0.1,
    }
    for bad_inv in (
        {**base_inv, "deadlock_prob": 1.2},
        {**base_inv, "first_ballot": {}},
        {**base_inv, "second_ballot": {}},
        {**base_inv, "majority_histogram": {"n_sims": 0, "categories": [], "bins": []}},
        {**base_inv, "scenario_simulations": {"n_sims": 0, "scenarios": [], "bins": []}},
    ):
        with pytest.raises(SchemaValidationError):
            InvestitureSummary.from_dict(bad_inv)

    # Real ForecastBundle & ConstituencyForecast validation + roundtrip
    real_fb = ForecastBundle.load_json(get_outputs_dir() / "forecast_29n.json")
    fb_path = tmp_path / "fc.json"
    real_fb.save_json(fb_path)
    reloaded_fb = ForecastBundle.load_json(fb_path)
    assert len(reloaded_fb.constituencies) == 52
    assert sum(c.seats_2026 for c in reloaded_fb.constituencies) == 350

    cf0_d = real_fb.constituencies[0].to_dict()
    for bad_key, bad_val, match in (
        ("seats_2026", 0, "seats_2026"),
        ("turnout_mean", 1.5, "turnout_mean"),
        ("blank_share", 1.2, "blank_share"),
        ("pre_shrinkage_blank_share", -0.1, "pre_shrinkage_blank_share"),
        ("party_projections", {}, "party_projections"),
        ("final_shares", {}, "final_shares"),
        ("final_shares", {"PP": 1.2}, "out of \\[0, 1\\]"),
        ("final_shares", {"PP": 0.99, "PSOE": 0.01}, "sum"),
    ):
        mut_cf = dict(cf0_d)
        mut_cf[bad_key] = bad_val
        with pytest.raises(SchemaValidationError, match=match):
            ConstituencyForecast.from_dict(mut_cf)
    cf_no_pre = dict(cf0_d)
    cf_no_pre.pop("pre_shrinkage_blank_share", None)
    assert "pre_shrinkage_blank_share" not in ConstituencyForecast.from_dict(cf_no_pre).to_dict()

    fb_d = real_fb.to_dict()
    fb_d_dup_cpro = {**fb_d, "constituencies": [dict(c) for c in fb_d["constituencies"]]}
    fb_d_dup_cpro["constituencies"][1]["cpro"] = fb_d_dup_cpro["constituencies"][0]["cpro"]
    with pytest.raises(SchemaValidationError, match=r"cover '01'\.\.'52'"):
        ForecastBundle.from_dict(fb_d_dup_cpro)

    fb_d_bad_seats = {**fb_d, "constituencies": [dict(c) for c in fb_d["constituencies"]]}
    fb_d_bad_seats["constituencies"][0]["seats_2026"] += 1
    with pytest.raises(SchemaValidationError, match="350"):
        ForecastBundle.from_dict(fb_d_bad_seats)

    fb_d_miss_nat = {**fb_d, "national": {"vote_shares": fb_d["national"]["vote_shares"]}}
    with pytest.raises(SchemaValidationError, match="missing key"):
        ForecastBundle.from_dict(fb_d_miss_nat)

    fb_d_bad_color = {
        **fb_d,
        "national": {
            **fb_d["national"],
            "party_meta": {"PP": {"name": "PP", "color": "not-hex"}},
        },
    }
    with pytest.raises(SchemaValidationError, match="#RRGGBB"):
        ForecastBundle.from_dict(fb_d_bad_color)

    fb_d_no_color = {
        **fb_d,
        "national": {**fb_d["national"], "party_meta": {"PP": {"name": "PP"}}},
    }
    assert ForecastBundle.from_dict(fb_d_no_color).national["party_meta"]["PP"]["name"] == "PP"

    fb_d_bad_tier = {**fb_d, "tier_totals": {**fb_d["tier_totals"], "seguros": -1}}
    with pytest.raises(SchemaValidationError, match="must be >= 0"):
        ForecastBundle.from_dict(fb_d_bad_tier)

    # BacktestSummary & ModelBacktestMetrics & TierCalibrationBucket
    bt_real = BacktestSummary.load_json(get_outputs_dir() / "backtest_summary.json")
    assert bt_real.total_constituency_races == len(bt_real.elections) * 52
    assert bt_real.total_seats == len(bt_real.elections) * 350
    assert "ensemble" in bt_real.models

    bt_d = bt_real.to_dict()
    for bad_bt, match in (
        ({**bt_d, "elections": []}, "must not be empty"),
        ({**bt_d, "total_constituency_races": 0}, "total_constituency_races"),
        ({**bt_d, "total_seats": 0}, "total_seats"),
        ({**bt_d, "models": {}}, "models must not be empty"),
        ({**bt_d, "tier_calibration": {}}, "tier_calibration must not be empty"),
    ):
        with pytest.raises(SchemaValidationError, match=match):
            BacktestSummary.from_dict(bad_bt)

    with pytest.raises(SchemaValidationError, match="brier_score"):
        ModelBacktestMetrics(-0.1, 0.2, 1.0, 0.3, 2.0, 0.8, 0.9, 0.8, 0.9)
    with pytest.raises(SchemaValidationError, match="seat_mae_national"):
        ModelBacktestMetrics(0.1, 0.2, 1.0, 0.3, -1.0, 0.8, 0.9, 0.8, 0.9)
    with pytest.raises(SchemaValidationError, match="coverage_80_national_seats"):
        ModelBacktestMetrics(0.1, 0.2, 1.0, 0.3, 1.0, 0.8, 0.9, 1.5, 0.9)
    with pytest.raises(SchemaValidationError, match="bucket counts"):
        TierCalibrationBucket(total=5, hits=6, hit_rate=0.5)
    with pytest.raises(SchemaValidationError, match="hit_rate"):
        TierCalibrationBucket(total=5, hits=3, hit_rate=1.2)

    # PollsterRatingRecord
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
    assert PollsterRatingRecord.from_dict(pr.to_dict()) == pr
    for k_err, v_err in (
        ("n_elections", -1),
        ("n_polls_2026", -1),
        ("shrunk_mae", -0.1),
        ("grade", "Z"),
        ("grade_weight", 0.0),
        ("herding_ratio", -0.1),
        ("herding_penalty", 0.0),
    ):
        with pytest.raises(SchemaValidationError):
            PollsterRatingRecord.from_dict({**pr.to_dict(), k_err: v_err})
