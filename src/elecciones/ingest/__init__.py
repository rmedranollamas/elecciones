"""Data ingestion orchestration package for historical & 29-N (2026) snapshots."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx

from elecciones.config import (
    CURRENT_TRACKER_CYCLE_ID,
    evaluate_lifecycle,
    get_elections_dir,
    get_metadata_dir,
    get_polls_dir,
    resolve_cycle_id,
)
from elecciones.ingest.cis import (
    build_cis_3584_and_transfers,
    load_cis_3584_provincial,
    load_coalition_transfers,
)
from elecciones.ingest.cross_check import (
    apply_manual_poll_overlay,
    ensure_brujula_js,
    ensure_manual_polls_template,
    load_manual_overlays,
    parse_brujula_polls,
    reconcile_with_brujula,
)
from elecciones.ingest.elections import (
    build_all_elections,
    build_congress_2026_from_rtve,
    build_constituencies_catalog,
    build_parties_catalog,
    load_congress_results,
)
from elecciones.ingest.wikipedia import (
    build_national_2015_2023_polls,
    build_national_2026_polls,
    build_national_tracker_polls,
    build_regional_2026_polls,
    build_regional_tracker_polls,
    load_national_polls,
    load_regional_polls,
)
from elecciones.schemas import SchemaValidationError


def fetch_all(
    *,
    since: int = 2015,
    cycle: str | None = None,
    offline: bool = False,
    refresh_live: bool = True,
    refresh_static: bool = False,
    respect_blackout: bool = True,
    now: str | datetime | date | None = None,
    raw_cache_dir: Path | None = None,
    metadata_dir: Path | None = None,
    elections_dir: Path | None = None,
    polls_dir: Path | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Run full ingestion pipeline (2015–2026 + ongoing tracker) and return diagnostics."""
    target_cycle = resolve_cycle_id(cycle) if cycle is not None else None
    lifecycle = evaluate_lifecycle(now)
    blackout_2026 = respect_blackout and lifecycle.blackout_active
    skip_live_2026 = offline or blackout_2026 or (target_cycle == CURRENT_TRACKER_CYCLE_ID)
    skip_live_tracker = offline or (target_cycle == "2026-11")

    meta_root = metadata_dir or get_metadata_dir()
    elec_root = elections_dir or get_elections_dir()
    polls_root = polls_dir or get_polls_dir()

    const_offline = offline or (
        not refresh_static and (meta_root / "constituencies_2026.json").is_file()
    )
    parties_offline = offline or (
        not refresh_static and (meta_root / "parties_2026.json").is_file()
    )
    static_election_files = (
        "congress_2015_12.csv",
        "congress_2016_06.csv",
        "congress_2019_04.csv",
        "congress_2019_11.csv",
        "congress_2023_07.csv",
        "europarl_2024_06.csv",
        "regional_2024_2026.csv",
    )
    elec_offline = offline or (
        not refresh_static and all((elec_root / fname).is_file() for fname in static_election_files)
    )
    hist_polls_offline = offline or (
        not refresh_static and (polls_root / "national_2015_2023.csv").is_file()
    )
    polls_2026_offline = skip_live_2026 or (
        not refresh_static and (polls_root / "national_2026.csv").is_file()
    )
    reg_2026_offline = skip_live_2026 or (
        not refresh_static and (polls_root / "regional_2026.csv").is_file()
    )
    cis_offline = offline or (
        not refresh_static
        and (polls_root / "cis_3584_provincial.csv").is_file()
        and (meta_root / "coalition_transfers.json").is_file()
    )

    constituencies = build_constituencies_catalog(
        offline=const_offline,
        metadata_dir=metadata_dir,
        raw_cache_dir=raw_cache_dir,
        transport=transport,
    )
    parties = build_parties_catalog(
        offline=parties_offline,
        metadata_dir=metadata_dir,
        raw_cache_dir=raw_cache_dir,
        transport=transport,
    )
    election_counts = build_all_elections(
        offline=elec_offline,
        raw_cache_dir=raw_cache_dir,
        elections_dir=elections_dir,
        transport=transport,
    )
    # Refresh 29-N results until mid-Dec 2026 (captures Dec 4 CERA scrutiny when live),
    # never during LOREG Art. 69.7 blackout or when scoped to cycle='next'.
    rtve_warning: str | None = None
    snap_2026_path = elec_root / "congress_2026_11.csv"
    should_refresh_2026 = (not skip_live_2026) and (
        refresh_static
        or not snap_2026_path.is_file()
        or (refresh_live and lifecycle.timestamp_cet.date() <= date(2026, 12, 12))
    )
    if should_refresh_2026:
        try:
            res_26 = build_congress_2026_from_rtve(
                offline=offline,
                refresh=True,
                raw_cache_dir=raw_cache_dir,
                elections_dir=elections_dir,
                transport=transport,
            )
            election_counts["congress_2026-11"] = len(res_26)
        except (httpx.HTTPError, OSError, SchemaValidationError, ValueError) as exc:
            if refresh_static or not snap_2026_path.is_file():
                raise
            res_26 = load_congress_results("2026-11", elections_dir=elections_dir)
            election_counts["congress_2026-11"] = len(res_26)
            rtve_warning = str(exc)

    hist_polls = build_national_2015_2023_polls(
        since=since,
        offline=hist_polls_offline,
        raw_cache_dir=raw_cache_dir,
        polls_dir=polls_dir,
        transport=transport,
    )
    polls_2026 = build_national_2026_polls(
        offline=polls_2026_offline,
        refresh_live=refresh_live and not skip_live_2026,
        refresh_static=refresh_static and not skip_live_2026,
        raw_cache_dir=raw_cache_dir,
        polls_dir=polls_dir,
        transport=transport,
    )
    reg_polls = build_regional_2026_polls(
        offline=reg_2026_offline,
        refresh_live=refresh_live and not skip_live_2026,
        refresh_static=refresh_static and not skip_live_2026,
        raw_cache_dir=raw_cache_dir,
        polls_dir=polls_dir,
        transport=transport,
    )
    tracker_polls = build_national_tracker_polls(
        offline=skip_live_tracker,
        refresh_live=refresh_live and not skip_live_tracker,
        raw_cache_dir=raw_cache_dir,
        polls_dir=polls_dir,
        transport=transport,
    )
    reg_tracker_polls = build_regional_tracker_polls(
        offline=skip_live_tracker,
        refresh_live=refresh_live and not skip_live_tracker,
        raw_cache_dir=raw_cache_dir,
        polls_dir=polls_dir,
        transport=transport,
    )

    manual_csv = ensure_manual_polls_template(
        (polls_dir / "manual_polls_2026.csv") if polls_dir is not None else None
    )
    overlays = load_manual_overlays(manual_csv)
    polls_2026_with_manual = apply_manual_poll_overlay(polls_2026, overlays)

    cis_rows, _transfers = build_cis_3584_and_transfers(
        offline=cis_offline,
        refresh_static=refresh_static,
        raw_cache_dir=raw_cache_dir,
        polls_dir=polls_dir,
        metadata_dir=metadata_dir,
        elections_dir=elections_dir,
        national_2026_polls=polls_2026_with_manual,
        transport=transport,
    )

    manual_next_csv = ensure_manual_polls_template(polls_root / "manual_polls_next.csv")
    overlays_next = load_manual_overlays(manual_next_csv)
    tracker_polls_with_manual = apply_manual_poll_overlay(tracker_polls, overlays_next)
    brujula_report: dict[str, Any] = {}
    if blackout_2026:
        brujula_report = {"skipped": "LOREG Art. 69.7 blackout active for 2026-11"}
    elif target_cycle == CURRENT_TRACKER_CYCLE_ID:
        brujula_report = {"skipped": "cycle=next (2026-11 frozen)"}
    else:
        try:
            js_path = ensure_brujula_js(
                offline=offline,
                refresh_live=refresh_live,
                raw_cache_dir=raw_cache_dir,
                transport=transport,
            )
            brujula_polls = parse_brujula_polls(js_path)
            brujula_report = reconcile_with_brujula(polls_2026_with_manual, brujula_polls)
        except (httpx.HTTPError, OSError, SchemaValidationError, ValueError) as exc:
            brujula_report = {"warning": str(exc)}

    out_summary: dict[str, Any] = {
        "constituencies": len(constituencies.constituencies),
        "parties": len(parties.parties),
        "elections": election_counts,
        "polls_2015_2023": len(hist_polls),
        "polls_2026": len(polls_2026),
        "manual_overlays": len(overlays),
        "polls_2026_effective": len(polls_2026_with_manual),
        "polls_tracker": len(tracker_polls),
        "manual_overlays_tracker": len(overlays_next),
        "polls_tracker_effective": len(tracker_polls_with_manual),
        "regional_polls_2026": len(reg_polls),
        "regional_polls_tracker": len(reg_tracker_polls),
        "cis_3584_districts": len(cis_rows),
        "brujula_reconciliation": brujula_report,
    }
    if rtve_warning is not None:
        out_summary["rtve_2026_warning"] = rtve_warning
    return out_summary


__all__ = [
    "apply_manual_poll_overlay",
    "build_all_elections",
    "build_cis_3584_and_transfers",
    "build_congress_2026_from_rtve",
    "build_constituencies_catalog",
    "build_national_2015_2023_polls",
    "build_national_2026_polls",
    "build_national_tracker_polls",
    "build_parties_catalog",
    "build_regional_2026_polls",
    "build_regional_tracker_polls",
    "ensure_manual_polls_template",
    "fetch_all",
    "load_cis_3584_provincial",
    "load_coalition_transfers",
    "load_congress_results",
    "load_manual_overlays",
    "load_national_polls",
    "load_regional_polls",
]
