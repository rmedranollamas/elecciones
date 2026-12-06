"""Zero-backend static HTML/SVG editorial dashboard compiler (docs/index.html)."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Final

from jinja2 import Environment, FileSystemLoader, select_autoescape

from elecciones.config import (
    BLACKOUT_END_CET,
    BLACKOUT_START_CET,
    MADRID_TZ,
    atomic_write_text,
    get_docs_dir,
    get_forecast_output_path,
    get_metadata_dir,
    get_outputs_dir,
    get_polls_dir,
    is_in_blackout_window,
    resolve_cycle_id,
)
from elecciones.ingest.cross_check import apply_manual_poll_overlay, load_manual_overlays
from elecciones.ingest.wikipedia import load_national_polls
from elecciones.models.kernel_aggregator import summarize_latest_poll
from elecciones.models.pollster_ratings import load_pollster_ratings
from elecciones.schemas import (
    BacktestSummary,
    ForecastBundle,
    SchemaValidationError,
    load_constituencies_catalog,
)

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
_HEX_COLOR_RE: Final[re.Pattern[str]] = re.compile(r"\A#[0-9A-Fa-f]{6}\Z")
_DEFAULT_PARTY_COLOR: Final[str] = "#64748B"
_DISALLOWED_DISPLAY_CHARS_RE: Final[re.Pattern[str]] = re.compile(
    r"[\x00-\x1f\x7f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069\ufeff]"
)
_DISPLAY_URL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:https?://|ftp://|javascript:|data:|\bwww\.)",
    re.IGNORECASE,
)
_MAX_DISPLAY_LABEL_LEN: Final[int] = 64
_MAX_SAME_DAY_OTHERS_DISPLAY: Final[int] = 3
_ES_MONTHS = (
    "",
    "ene",
    "feb",
    "mar",
    "abr",
    "may",
    "jun",
    "jul",
    "ago",
    "sep",
    "oct",
    "nov",
    "dic",
)


def _format_es_date(iso_date: str | None) -> str:
    """Format an ISO YYYY-MM-DD date concisely in Spanish (e.g. '19 nov 2026')."""
    if not iso_date:
        return "—"
    try:
        d = date.fromisoformat(str(iso_date)[:10])
    except ValueError:
        return str(iso_date)
    return f"{d.day} {_ES_MONTHS[d.month]} {d.year}"


def _format_es_date_range(start_iso: str | None, end_iso: str | None) -> str:
    """Format a fieldwork date window concisely in Spanish."""
    if not end_iso and not start_iso:
        return "—"
    if not start_iso or start_iso == end_iso:
        return _format_es_date(end_iso or start_iso)
    try:
        ds = date.fromisoformat(str(start_iso)[:10])
        de = date.fromisoformat(str(end_iso)[:10])
    except ValueError:
        return _format_es_date(end_iso or start_iso)
    if ds == de:
        return f"{de.day} {_ES_MONTHS[de.month]} {de.year}"
    if ds.year == de.year and ds.month == de.month:
        return f"{ds.day}–{de.day} {_ES_MONTHS[de.month]} {de.year}"
    if ds.year == de.year:
        return f"{ds.day} {_ES_MONTHS[ds.month]}–{de.day} {_ES_MONTHS[de.month]} {de.year}"
    return f"{_format_es_date(start_iso)}–{_format_es_date(end_iso)}"


def _format_es_datetime(iso_dt: str | None) -> str:
    """Format an ISO-8601 timestamp into a crisp Spanish editorial dateline."""
    if not iso_dt:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso_dt))
    except ValueError:
        return str(iso_dt)
    tz_label = ""
    tz_offset = dt.utcoffset()
    if tz_offset is not None:
        offset_min = int(tz_offset.total_seconds() // 60)
        if offset_min == 60:
            tz_label = " CET"
        elif offset_min == 120:
            tz_label = " CEST"
        elif offset_min == 0:
            tz_label = " UTC"
        else:
            sign = "+" if offset_min >= 0 else "-"
            h, m = divmod(abs(offset_min), 60)
            tz_label = f" UTC{sign}{h:02d}:{m:02d}"
    return f"{dt.day} {_ES_MONTHS[dt.month]} {dt.year} · {dt.strftime('%H:%M')}{tz_label}"


def _resolve_latest_poll_info(
    bundle: ForecastBundle,
    polls_dir: Path | None = None,
) -> tuple[dict[str, Any] | None, int | None, int | None]:
    """Resolve latest active poll metadata from bundle, local poll CSVs, or trend_series."""
    latest = dict(bundle.metadata.latest_poll) if bundle.metadata.latest_poll else None
    n_polls_2026 = bundle.metadata.n_polls_2026
    n_polls_cycle = bundle.metadata.n_polls_cycle
    is_tracker = bool(bundle.metadata.tracker_mode)

    if latest is None:
        polls_root = polls_dir or get_polls_dir()
        nat_csv = polls_root / ("national_tracker.csv" if is_tracker else "national_2026.csv")
        manual_name = "manual_polls_next.csv" if is_tracker else "manual_polls_2026.csv"
        manual_csv = polls_root / manual_name
        if nat_csv.is_file():
            try:
                base_polls = load_national_polls(nat_csv)
                overlays = load_manual_overlays(manual_csv) if manual_csv.is_file() else []
                eff_polls = (
                    apply_manual_poll_overlay(base_polls, overlays)
                    if overlays
                    else list(base_polls)
                )
                as_of = date.fromisoformat(bundle.metadata.as_of_date)
                latest, resolved_n = summarize_latest_poll(
                    eff_polls,
                    as_of,
                    exclude_cis_headline=bundle.metadata.exclude_cis_headline,
                )
                if is_tracker:
                    if n_polls_cycle is None:
                        n_polls_cycle = resolved_n
                elif n_polls_2026 is None and resolved_n > 0:
                    n_polls_2026 = resolved_n
            except (OSError, SchemaValidationError, ValueError):
                latest = None

    if latest is None:
        trend_polls = [
            item
            for item in bundle.trend_series.get("polls", [])
            if str(item.get("pollster", "")) != "__29N_BASELINE__"
        ]
        if trend_polls:
            ordered = sorted(
                trend_polls,
                key=lambda item: (str(item.get("date", "")), str(item.get("pollster", ""))),
            )
            last = ordered[-1]
            eff_date = str(last.get("date", ""))
            same_day = [p for p in ordered if str(p.get("date", "")) == eff_date]
            latest = {
                "pollster": str(last.get("pollster", "")),
                "media": "",
                "fieldwork_start": eff_date,
                "fieldwork_end": eff_date,
                "pub_date": None,
                "effective_date": eff_date,
                "sample_size": None,
                "is_cis": bool(last.get("is_cis", False)),
                "same_day_count": len(same_day),
                "same_day_others": [str(p.get("pollster", "")) for p in same_day[:-1]],
            }
            if is_tracker and n_polls_cycle is None:
                n_polls_cycle = len(ordered)
            elif not is_tracker and n_polls_2026 is None:
                n_polls_2026 = len(ordered)

    if is_tracker and n_polls_cycle is None:
        n_polls_cycle = 0
    if not is_tracker and n_polls_cycle is None:
        n_polls_cycle = n_polls_2026

    return latest, n_polls_2026, n_polls_cycle


def _safe_hex_color(value: Any, *, fallback: str = _DEFAULT_PARTY_COLOR) -> str:
    """Return a validated 6-digit CSS hex color string or ``fallback``."""
    if isinstance(value, str):
        candidate = value.strip()
        if _HEX_COLOR_RE.fullmatch(candidate):
            return candidate
    return fallback


def _sanitize_display_text(
    value: Any,
    *,
    max_len: int = _MAX_DISPLAY_LABEL_LEN,
) -> str:
    """Sanitize untrusted display text at the masthead boundary.

    Strips ASCII control characters and Unicode bidi/formatting controls,
    rejects URL-bearing text, normalizes whitespace, and caps length.
    """
    if value is None:
        return ""
    cleaned = _DISALLOWED_DISPLAY_CHARS_RE.sub("", str(value))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned or _DISPLAY_URL_RE.search(cleaned):
        return ""
    if len(cleaned) > max_len:
        if max_len <= 1:
            return cleaned[:max_len]
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def _sanitize_latest_poll(latest: dict[str, Any] | None) -> dict[str, Any] | None:
    """Sanitize and bound external text fields inside ``metadata.latest_poll``."""
    if not isinstance(latest, dict):
        return None
    pollster = _sanitize_display_text(latest.get("pollster"))
    if not pollster:
        return None
    raw_others = latest.get("same_day_others")
    sanitized_others: list[str] = []
    if isinstance(raw_others, list | tuple):
        for item in raw_others:
            cleaned = _sanitize_display_text(item)
            if cleaned:
                sanitized_others.append(cleaned)
    visible_others = sanitized_others[:_MAX_SAME_DAY_OTHERS_DISPLAY]
    raw_prior_extra = latest.get("same_day_others_extra")
    prior_extra = (
        raw_prior_extra
        if isinstance(raw_prior_extra, int)
        and not isinstance(raw_prior_extra, bool)
        and raw_prior_extra > 0
        else 0
    )
    extra_others = prior_extra + max(0, len(sanitized_others) - len(visible_others))
    raw_sample = latest.get("sample_size")
    sample_size = (
        raw_sample
        if isinstance(raw_sample, int) and not isinstance(raw_sample, bool) and raw_sample > 0
        else None
    )
    out = dict(latest)
    out["pollster"] = pollster
    out["media"] = _sanitize_display_text(latest.get("media"))
    out["same_day_others"] = visible_others
    out["same_day_others_extra"] = extra_others
    out["sample_size"] = sample_size
    for date_key in ("fieldwork_start", "fieldwork_end", "pub_date", "effective_date"):
        if out.get(date_key) is not None:
            clean_date = _sanitize_display_text(out[date_key], max_len=32)
            out[date_key] = clean_date or None
    return out


def _resolve_now_madrid(now: datetime | None = None) -> datetime:
    """Return ``now`` coerced to timezone-aware ``Europe/Madrid`` time (or current time)."""
    if now is None:
        return datetime.now(MADRID_TZ)
    return now.replace(tzinfo=MADRID_TZ) if now.tzinfo is None else now.astimezone(MADRID_TZ)


def _build_freshness_context(
    meta_dict: dict[str, Any],
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Create human-readable Spanish freshness labels for the masthead bar."""
    raw_latest = meta_dict.get("latest_poll") or None
    latest = _sanitize_latest_poll(raw_latest if isinstance(raw_latest, dict) else None)
    latest_ctx: dict[str, Any] | None = None
    if latest is not None:
        fw_start = latest.get("fieldwork_start")
        fw_end = latest.get("fieldwork_end")
        eff_date = latest.get("effective_date") or latest.get("pub_date") or fw_end
        fieldwork_label = _sanitize_display_text(_format_es_date_range(fw_start, fw_end)) or "—"
        date_label = _sanitize_display_text(_format_es_date(eff_date)) or "—"
        latest_ctx = {
            "pollster": latest["pollster"],
            "media": latest["media"],
            "fieldwork_label": fieldwork_label,
            "date_label": date_label,
            "effective_date": str(eff_date or ""),
            "sample_size": latest["sample_size"],
            "is_cis": bool(latest.get("is_cis", False)),
            "same_day_others": list(latest["same_day_others"]),
            "same_day_others_extra": int(latest["same_day_others_extra"]),
        }

    is_tracker = bool(meta_dict.get("tracker_mode", False))
    days_left: int | None = None
    if not is_tracker:
        try:
            d_elec = date.fromisoformat(str(meta_dict.get("election_date", "")))
            d_as_of = date.fromisoformat(str(meta_dict.get("as_of_date", "")))
            today_madrid = _resolve_now_madrid(now).date()
            ref_date = max(d_as_of, today_madrid)
            raw_days_left = (d_elec - ref_date).days
            days_left = raw_days_left if raw_days_left >= 0 else None
        except ValueError:
            days_left = None

    return {
        "generated_at_iso": str(meta_dict.get("generated_at", "")),
        "generated_at_human": _format_es_datetime(meta_dict.get("generated_at")),
        "as_of_human": _format_es_date(meta_dict.get("as_of_date")),
        "latest_poll": latest_ctx,
        "n_polls_2026": meta_dict.get("n_polls_2026"),
        "n_polls_cycle": meta_dict.get("n_polls_cycle"),
        "days_to_election": days_left,
        "tracker_mode": is_tracker,
        "cycle_id": str(meta_dict.get("cycle_id") or ("next" if is_tracker else "2026-11")),
        "baseline_election_id": str(
            meta_dict.get("baseline_election_id") or ("2026-11" if is_tracker else "2023-07")
        ),
        "baseline_label": "29-N (2026)" if is_tracker else "23-J (2023)",
    }


def _load_ratings_csv(
    csv_path: Path | None,
    fallback_scorecard: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Load validated pollster ratings CSV rows via ``load_pollster_ratings``."""
    if csv_path is None or not csv_path.is_file():
        return list(fallback_scorecard)

    try:
        records = load_pollster_ratings(csv_path)
    except SchemaValidationError:
        raise
    except (KeyError, TypeError, ValueError, OSError, csv.Error) as exc:
        raise SchemaValidationError(f"Invalid pollster ratings CSV {csv_path}: {exc}") from exc

    rows: list[dict[str, Any]] = [
        {
            "pollster": rec.pollster,
            "n_elections": int(rec.n_elections),
            "n_polls_2026": int(rec.n_polls_2026),
            "shrunk_mae": round(float(rec.shrunk_mae), 4),
            "grade": rec.grade,
            "grade_weight": round(float(rec.grade_weight), 4),
            "herding_ratio": round(float(rec.herding_ratio), 4),
            "herding_penalty": round(float(rec.herding_penalty), 4),
            "delta_PP": round(float(rec.delta_PP), 4),
            "delta_PSOE": round(float(rec.delta_PSOE), 4),
            "delta_VOX": round(float(rec.delta_VOX), 4),
            "delta_FA": round(float(rec.delta_FA), 4),
            "delta_PODEMOS": round(float(rec.delta_PODEMOS), 4),
        }
        for rec in records
    ]
    return rows or list(fallback_scorecard)


_ALLOWED_NATIONAL_KEYS: Final[tuple[str, ...]] = (
    "vote_shares",
    "seats",
    "stage1_comparison",
    "stage1_by_mode",
    "counterfactual_stage2",
    "cis_sensitivity",
    "party_meta",
    "constituency_meta",
    "covariance_config",
)


def _compact_constituency_dict(
    con_dict: dict[str, Any],
    validos_prior: int,
) -> dict[str, Any]:
    """Keep active-party constituency data while pruning client-recomputable arrays."""
    pp = dict(con_dict.get("party_projections", {}))
    fs_raw = dict(con_dict.get("final_shares", {}))
    active_fs = {
        k: round(float(v), 6)
        for k, v in fs_raw.items()
        if (k in pp) or float(v) > 0.0
    }
    en_juego_count = sum(
        1
        for s in con_dict.get("seat_slots", [])
        if str(s.get("tier", "")) == "en_juego"
    )
    return {
        "cpro": con_dict["cpro"],
        "name": con_dict["name"],
        "codauto": con_dict["codauto"],
        "seats_2026": int(con_dict["seats_2026"]),
        "turnout_mean": round(float(con_dict["turnout_mean"]), 5),
        "blank_share": round(float(con_dict["blank_share"]), 6),
        "validos_prior": int(validos_prior),
        "final_shares": active_fs,
        "party_projections": pp,
        "en_juego_count": en_juego_count,
        "last_seat_battle": dict(con_dict.get("last_seat_battle", {})),
    }


def _safe_json_for_html_script(payload: Any) -> str:
    """Serialize finite JSON cleanly without allowing ``</script>`` or HTML/JS breaks."""
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def build_dashboard_payload(
    bundle: ForecastBundle,
    *,
    backtest: BacktestSummary | None = None,
    ratings_rows: list[dict[str, Any]] | None = None,
    metadata_dir: Path | None = None,
    polls_dir: Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Assemble the complete validated payload embedded in ``docs/index.html``."""
    meta_root = metadata_dir or get_metadata_dir()
    validos_by_cpro: dict[str, int] = {}
    const_json = meta_root / "constituencies_2026.json"
    if const_json.is_file():
        consts = load_constituencies_catalog(const_json)
        validos_by_cpro = {
            c.cpro: max(1000, int(c.validos_2023 or 100_000))
            for c in consts.constituencies
        }

    compact_consts = []
    for con in sorted(bundle.constituencies, key=lambda item: item.cpro):
        v_prior = validos_by_cpro.get(con.cpro, max(10_000, int(con.seats_2026) * 55_000))
        compact_consts.append(_compact_constituency_dict(con.to_dict(), v_prior))

    meta_dict = bundle.metadata.to_dict()
    latest_poll, n_polls_2026, n_polls_cycle = _resolve_latest_poll_info(
        bundle, polls_dir=polls_dir
    )
    if latest_poll is not None:
        sanitized_latest = _sanitize_latest_poll(latest_poll)
        if sanitized_latest is not None:
            meta_dict["latest_poll"] = sanitized_latest
        else:
            meta_dict.pop("latest_poll", None)
    if n_polls_2026 is not None:
        meta_dict["n_polls_2026"] = int(n_polls_2026)
    if n_polls_cycle is not None:
        meta_dict["n_polls_cycle"] = int(n_polls_cycle)
    eff_cycle = resolve_cycle_id(
        meta_dict.get("cycle_id") or ("next" if meta_dict.get("tracker_mode") else "2026-11")
    )
    meta_dict["cycle_id"] = eff_cycle
    meta_dict["tracker_mode"] = bool(eff_cycle == "next")

    # Ensure blackout flag and phase match live window cleanly regardless of snapshot build time
    now_madrid = _resolve_now_madrid(now)
    live_blackout = bool(is_in_blackout_window(now_madrid, cycle=eff_cycle))
    meta_dict["live_blackout_active"] = live_blackout
    if eff_cycle == "next":
        blackout_phase = "tracker"
    elif now_madrid >= BLACKOUT_END_CET:
        blackout_phase = "post"
    elif live_blackout:
        blackout_phase = "blackout"
    else:
        blackout_phase = "pre"
    meta_dict["blackout_phase"] = blackout_phase
    meta_dict["post_election_archival"] = blackout_phase == "post"
    meta_dict["blackout_start_cet"] = BLACKOUT_START_CET.isoformat()
    meta_dict["blackout_end_cet"] = BLACKOUT_END_CET.isoformat()

    compact_national = {
        k: bundle.national[k]
        for k in _ALLOWED_NATIONAL_KEYS
        if k in bundle.national
    }

    return {
        "metadata": meta_dict,
        "national": compact_national,
        "tier_totals": dict(bundle.tier_totals),
        "trend_series": dict(bundle.trend_series),
        "constituencies": compact_consts,
        "battlegrounds": list(bundle.battlegrounds),
        "investiture": bundle.investiture.to_dict(),
        "pollster_scorecard": list(
            ratings_rows if ratings_rows is not None else bundle.pollster_scorecard
        ),
        "sim_sample": list(bundle.sim_sample),
        "backtest": backtest.to_dict() if backtest is not None else None,
        "party_order": list(bundle.national.get("seats", {}).keys()),
    }


def generate_dashboard(
    forecast_path: Path | None = None,
    *,
    backtest_path: Path | None = None,
    ratings_path: Path | None = None,
    output_path: Path | None = None,
    metadata_dir: Path | None = None,
    polls_dir: Path | None = None,
    now: datetime | None = None,
    bundle: ForecastBundle | None = None,
) -> Path:
    """Compile zero-backend interactive HTML editorial dashboard from forecast artifacts."""
    if bundle is None:
        if forecast_path is not None:
            resolved_forecast = forecast_path
        else:
            tracker_json = get_forecast_output_path("next")
            replay_json = get_forecast_output_path("2026-11")
            resolved_forecast = tracker_json if tracker_json.is_file() else replay_json
        if not resolved_forecast.is_file():
            raise FileNotFoundError(
                f"Forecast JSON not found at {resolved_forecast}; run `elecciones forecast` first."
            )

        bundle = ForecastBundle.load_json(resolved_forecast)

    resolved_backtest = backtest_path or (get_outputs_dir() / "backtest_summary.json")
    backtest: BacktestSummary | None = None
    if resolved_backtest.is_file():
        try:
            backtest = BacktestSummary.load_json(resolved_backtest)
        except (json.JSONDecodeError, SchemaValidationError):
            backtest = None

    ratings_rows = (
        _load_ratings_csv(ratings_path, bundle.pollster_scorecard)
        if ratings_path is not None
        else None
    )

    payload = build_dashboard_payload(
        bundle,
        backtest=backtest,
        ratings_rows=ratings_rows,
        metadata_dir=metadata_dir,
        polls_dir=polls_dir,
        now=now,
    )
    payload_json = _safe_json_for_html_script(payload)
    freshness = _build_freshness_context(payload["metadata"], now=now)

    seats_map = bundle.national["seats"]
    vs_map = bundle.national["vote_shares"]
    top_parties = []
    for pid, s_obj in list(seats_map.items())[:6]:
        pmeta = bundle.national.get("party_meta", {}).get(pid, {})
        top_parties.append(
            {
                "id": pid,
                "short_name": pmeta.get("short_name", pid),
                "color": _safe_hex_color(pmeta.get("color")),
                "mean_seats": s_obj["mean"],
                "median": s_obj["median"],
                "p10": s_obj["p10"],
                "p90": s_obj["p90"],
                "vote_pct": round(float(vs_map[pid]["mean"]) * 100.0, 1),
            }
        )

    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=select_autoescape(
            enabled_extensions=("html", "htm", "xml", "j2"),
            default_for_string=True,
            default=True,
        ),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("index.html.j2")
    rendered = template.render(
        metadata=payload["metadata"],
        freshness=freshness,
        tier_totals=payload["tier_totals"],
        investiture=payload["investiture"],
        top_parties=top_parties,
        has_backtest=backtest is not None,
        backtest_meta=(
            {
                "n_elections": len(backtest.elections),
                "first_election": backtest.elections[0] if backtest.elections else "2015-12",
                "last_election": backtest.elections[-1] if backtest.elections else "2026-11",
                "total_races": int(backtest.total_constituency_races),
                "total_seats": int(backtest.total_seats),
            }
            if backtest is not None
            else None
        ),
        payload_json=payload_json,
    )
    script_match = re.search(r"<script>(.*?)</script>\s*</body>", rendered, re.DOTALL)
    if script_match is None:
        raise ValueError("Rendered dashboard missing inline application script block")
    digest = hashlib.sha256(script_match.group(1).encode("utf-8")).digest()
    csp_hash = f"sha256-{base64.b64encode(digest).decode('ascii')}"
    rendered = rendered.replace("__ELECCIONES_CSP_SHA256__", csp_hash, 1)

    resolved_output = output_path or (get_docs_dir() / "index.html")
    if resolved_output.is_symlink():
        raise ValueError(f"Refusing to write dashboard to symlink path: {resolved_output}")
    atomic_write_text(resolved_output, rendered)
    return resolved_output
