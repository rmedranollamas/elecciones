"""Shared synthetic fixtures for fast, hermetic unit and property tests."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from elecciones.config import get_polls_dir
from elecciones.ingest import load_national_polls
from elecciones.ingest.elections import INSULAR_SENATE, PROVINCE_SPECS
from elecciones.schemas import (
    ALL_CPROS,
    AUTONOMOUS_CITY_CPROS,
    ConstituenciesCatalog,
    PollRecord,
)


def make_synthetic_poll(
    *,
    pollster: str = "Sigma Dos",
    fieldwork_end: date = date(2026, 11, 10),
    sample_size: int | None = 1200,
    is_cis: bool = False,
    pp: float = 0.34,
    psoe: float = 0.28,
    vox: float = 0.14,
    fa: float = 0.08,
    podemos: float = 0.04,
) -> PollRecord:
    """Construct a valid ``PollRecord`` for synthetic aggregator/model tests."""
    return PollRecord(
        election_id="2026-11",
        pollster=pollster,
        media="El Mundo",
        fieldwork_start=fieldwork_end,
        fieldwork_end=fieldwork_end,
        pub_date=fieldwork_end,
        sample_size=sample_size,
        turnout=None,
        is_cis=is_cis,
        party_shares={
            "PP": pp,
            "PSOE": psoe,
            "VOX": vox,
            "FA": fa,
            "PODEMOS": podemos,
        },
    )


def build_synthetic_52_catalog_dict() -> dict[str, Any]:
    """Build a complete valid 52-district metadata payload."""
    cons: list[dict[str, Any]] = []
    for cpro, name, short_name, codauto, _s15, _s16, s19, s23, row, col in PROVINCE_SPECS:
        is_city = cpro in AUTONOMOUS_CITY_CPROS
        if is_city:
            senate: dict[str, Any] = {
                "direct_seats": 2,
                "max_votes_per_ballot": 2,
                "subdistricts": [],
            }
        elif cpro in INSULAR_SENATE:
            ins = INSULAR_SENATE[cpro]
            senate = {
                "direct_seats": ins["direct_seats"],
                "max_votes_per_ballot": ins["max_votes_per_ballot"],
                "subdistricts": list(ins["subdistricts"]),
            }
        else:
            senate = {
                "direct_seats": 4,
                "max_votes_per_ballot": 3,
                "subdistricts": [],
            }
        cons.append(
            {
                "cpro": cpro,
                "name": name,
                "short_name": short_name,
                "codauto": codauto,
                "district_type": "autonomous_city" if is_city else "province",
                "seats_2019": s19,
                "seats_2023": s23,
                "seats_2026": s23,
                "senate": senate,
                "cartogram_row": row,
                "cartogram_col": col,
                "censo_2023": 100_000,
                "validos_2023": 70_000,
            }
        )
    return {
        "election_date": "2026-11-29",
        "chamber": "Congreso de los Diputados",
        "total_congress_seats": 350,
        "total_senate_direct_seats": 208,
        "constituencies": cons,
    }


@pytest.fixture
def synthetic_52_catalog() -> ConstituenciesCatalog:
    """Return a validated 52-constituency catalog fixture."""
    return ConstituenciesCatalog.from_dict(build_synthetic_52_catalog_dict())


@pytest.fixture
def all_cpros_tuple() -> tuple[str, ...]:
    """Return the canonical sorted tuple of 52 INE CPRO codes."""
    return ALL_CPROS


@pytest.fixture
def sample_polls_2026() -> list[PollRecord]:
    """Load validated national 2026 polls CSV (fast cached read)."""
    return load_national_polls(get_polls_dir() / "national_2026.csv")
