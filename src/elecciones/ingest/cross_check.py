"""Cross-check reconciliation against Brújula 29N & manual poll overlay support.

Manages:
- Parsing and reconciling Wikipedia 2026 polls against ``brujula29n.com`` JS payloads
- Creating empty template ``data/polls/manual_polls_2026.csv`` if missing
- Loading & applying ``add`` / ``override`` / ``exclude`` ``ManualPollOverlay`` records
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final

import httpx

from elecciones.config import (
    BLACKOUT_CUTOFF_DATE_2026,
    atomic_write_bytes,
    atomic_write_text_if_changed,
    get_polls_dir,
    get_raw_cache_dir,
    make_http_client,
    stream_download_bytes,
)
from elecciones.ingest.party_registry import BRUJULA_PARTY_MAP, canon_brujula_party
from elecciones.ingest.wikipedia import normalize_pollster_key
from elecciones.schemas import (
    ManualPollOverlay,
    PollRecord,
    SchemaValidationError,
    parse_iso_date,
    validate_poll_label,
)

BRUJULA_POLLS_URL: Final[str] = "https://brujula29n.com/en/polls/"

MANUAL_POLLS_COLUMNS: Final[tuple[str, ...]] = (
    "action",
    "election_id",
    "pollster",
    "media",
    "fieldwork_start",
    "fieldwork_end",
    "pub_date",
    "sample_size",
    "turnout",
    "is_cis",
    "PP",
    "PSOE",
    "VOX",
    "FA",
    "COMPROMIS_FV",
    "FA_FV",
    "PODEMOS",
    "SALF",
    "ERC",
    "JUNTS",
    "EH_BILDU",
    "PNV",
    "BNG",
    "CCA",
    "ADELANTE",
    "UPN_PP",
    "UPN",
    "UPC",
    "ARA_MES",
    "GEROA_BAI",
    "TERUEL_EXISTE",
    "SORIA_YA",
    "PACMA",
    "FO",
    "ALHORA",
)

_BRUJULA_PARTY_MAP: Final[dict[str, str]] = BRUJULA_PARTY_MAP
_BRUJULA_JS_NAME_RE: Final[re.Pattern[str]] = re.compile(r"\b(datos\.[a-z0-9]{4,32}\.js)\b")


def ensure_brujula_js(
    *,
    offline: bool = False,
    refresh_live: bool = True,
    raw_cache_dir: Path | None = None,
    transport: httpx.BaseTransport | None = None,
) -> Path:
    """Return local cached path for Brújula 29N data JS, fetching live when enabled."""
    cache_dir = raw_cache_dir or get_raw_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_files = sorted(
        cache_dir.glob("brujula29n_datos.*.js"),
        key=lambda p: p.stat().st_mtime,
    )
    if cached_files and (offline or not refresh_live):
        return cached_files[-1]
    if offline:
        raise FileNotFoundError(
            f"Missing cached Brújula 29N JS file in {cache_dir} in offline mode."
        )

    try:
        with make_http_client(timeout=30.0, transport=transport) as client:
            html_bytes = stream_download_bytes(client, BRUJULA_POLLS_URL, max_bytes=5 * 1024 * 1024)
            m = _BRUJULA_JS_NAME_RE.search(html_bytes.decode("utf-8", errors="replace"))
            if not m:
                if cached_files:
                    return cached_files[-1]
                raise SchemaValidationError(
                    "Could not find datos.*.js reference in Brújula HTML"
                )
            js_name = m.group(1)
            js_bytes: bytes | None = None
            for url in (
                f"https://brujula29n.com/assets/{js_name}",
                f"https://brujula29n.com/en/polls/{js_name}",
                f"https://brujula29n.com/{js_name}",
            ):
                try:
                    js_bytes = stream_download_bytes(client, url, max_bytes=10 * 1024 * 1024)
                    break
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code >= 400:
                        continue
                    raise
            if js_bytes is None:
                raise SchemaValidationError(f"Failed downloading Brújula JS asset {js_name}")
            target = cache_dir / f"brujula29n_{js_name}"
            atomic_write_bytes(target, js_bytes)
            return target
    except (httpx.HTTPError, OSError):
        if cached_files:
            return cached_files[-1]
        raise


def _reject_brujula_nonfinite(token: str) -> Any:
    raise SchemaValidationError(f"Non-finite JSON constant not allowed in Brújula JS: {token!r}")


def parse_brujula_polls(js_path: Path) -> list[PollRecord]:
    """Parse ``window.__DATA__`` Brújula 29N poll array into normalized ``PollRecord``s."""
    text = js_path.read_text(encoding="utf-8")
    brace_idx = text.find("{")
    if brace_idx < 0:
        raise SchemaValidationError(f"Invalid JS payload in {js_path}")
    try:
        payload, _ = json.JSONDecoder(parse_constant=_reject_brujula_nonfinite).raw_decode(
            text, brace_idx
        )
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Invalid JSON payload inside {js_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise SchemaValidationError(f"Expected JSON object in {js_path}")
    if "encuestas" not in payload:
        return []
    raw_encuestas = payload["encuestas"]
    if not isinstance(raw_encuestas, dict):
        raise SchemaValidationError(
            f"Expected 'encuestas' object in {js_path}, got {type(raw_encuestas).__name__}"
        )
    items = raw_encuestas.get("encuestas", [])
    if not isinstance(items, list):
        raise SchemaValidationError(
            f"Expected 'encuestas.encuestas' list in {js_path}, got {type(items).__name__}"
        )

    records: list[PollRecord] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_end = item.get("campo_fin")
        if not isinstance(raw_end, str) or not raw_end.strip():
            continue
        d_end = parse_iso_date(raw_end)
        if d_end > BLACKOUT_CUTOFF_DATE_2026:
            continue
        raw_start = item.get("campo_ini")
        d_start = (
            parse_iso_date(raw_start)
            if isinstance(raw_start, str) and raw_start.strip()
            else d_end
        )
        if d_end < d_start:
            d_start = d_end

        casa = str(item.get("casa") or "").strip()
        raw_pollster = normalize_pollster_key(casa)
        raw_media = str(item.get("medio") or "").strip()
        try:
            pollster = validate_poll_label(
                raw_pollster,
                "pollster",
                allow_empty=False,
                reject_reserved_prefix=True,
                reject_formula_prefix=True,
            )
            media = validate_poll_label(
                raw_media,
                "media",
                allow_empty=True,
                reject_reserved_prefix=False,
                reject_formula_prefix=True,
            )
        except SchemaValidationError:
            continue
        n_val = item.get("n")
        sample_size = (
            int(n_val)
            if not isinstance(n_val, bool)
            and isinstance(n_val, (int, float))
            and math.isfinite(float(n_val))
            and n_val > 0
            else None
        )
        is_cis = pollster == "CIS"

        raw_pct = item.get("pct")
        if raw_pct is None:
            continue
        if not isinstance(raw_pct, dict):
            raise SchemaValidationError(
                f"Expected 'pct' object in Brújula poll item, got {type(raw_pct).__name__}"
            )
        shares: dict[str, float] = {}
        for bk, raw_v in raw_pct.items():
            pk = canon_brujula_party(str(bk))
            if pk is None:
                continue
            if (
                not isinstance(raw_v, bool)
                and isinstance(raw_v, (int, float))
                and math.isfinite(float(raw_v))
                and 0.0 <= float(raw_v) <= 100.0
            ):
                shares[pk] = shares.get(pk, 0.0) + float(raw_v) / 100.0
        if not shares:
            continue
        records.append(
            PollRecord(
                election_id="2026-11",
                pollster=pollster,
                media=media,
                fieldwork_start=d_start,
                fieldwork_end=d_end,
                pub_date=None,
                sample_size=sample_size,
                turnout=None,
                is_cis=is_cis,
                party_shares=shares,
            )
        )
    records.sort(key=lambda r: (r.fieldwork_end, r.fieldwork_start, r.pollster))
    return records


def reconcile_with_brujula(
    wikipedia_polls: Sequence[PollRecord],
    brujula_polls: Sequence[PollRecord],
) -> dict[str, Any]:
    """Audit Wikipedia 2026 polls against Brújula 29N on overlapping non-CIS polls."""
    non_cis_wiki = [wp for wp in wikipedia_polls if not wp.is_cis]
    non_cis_brujula = [bp for bp in brujula_polls if not bp.is_cis]

    wiki_by_exact: dict[tuple[str, date], list[tuple[int, PollRecord]]] = {}
    wiki_by_pollster: dict[str, list[tuple[int, PollRecord]]] = {}
    for idx, wp in enumerate(non_cis_wiki):
        wiki_by_exact.setdefault((wp.pollster, wp.fieldwork_end), []).append((idx, wp))
        wiki_by_pollster.setdefault(wp.pollster, []).append((idx, wp))

    used_wiki: set[int] = set()
    matched = 0
    unmatched_in_wiki: list[dict[str, Any]] = []
    abs_diffs_pp: dict[str, list[float]] = {"PP": [], "PSOE": [], "VOX": []}
    flagged_diffs: list[dict[str, Any]] = []

    for bp in non_cis_brujula:
        match_pair: tuple[int, PollRecord] | None = None
        for idx, wp in wiki_by_exact.get((bp.pollster, bp.fieldwork_end), []):
            if idx not in used_wiki:
                match_pair = (idx, wp)
                break
        if match_pair is None:
            # Tolerate +-1 day coding difference for overlapping waves (1-to-1)
            cands = [
                (idx, wp)
                for idx, wp in wiki_by_pollster.get(bp.pollster, [])
                if idx not in used_wiki and abs((wp.fieldwork_end - bp.fieldwork_end).days) <= 1
            ]
            if cands:
                match_pair = min(
                    cands, key=lambda pair: abs((pair[1].fieldwork_end - bp.fieldwork_end).days)
                )
        if match_pair is None:
            unmatched_in_wiki.append(
                {
                    "pollster": bp.pollster,
                    "media": bp.media,
                    "fieldwork_end": bp.fieldwork_end.isoformat(),
                }
            )
            continue

        match_idx, match = match_pair
        used_wiki.add(match_idx)
        matched += 1
        row_diffs: dict[str, float] = {}
        for pid in ("PP", "PSOE", "VOX"):
            if pid in bp.party_shares and pid in match.party_shares:
                diff_pp = abs(bp.party_shares[pid] - match.party_shares[pid]) * 100.0
                abs_diffs_pp[pid].append(diff_pp)
                row_diffs[pid] = round(diff_pp, 3)
        if row_diffs and max(row_diffs.values()) >= 1.5:
            flagged_diffs.append(
                {
                    "pollster": bp.pollster,
                    "fieldwork_end": bp.fieldwork_end.isoformat(),
                    "diffs_pp": row_diffs,
                }
            )

    mean_abs = {
        pid: (round(sum(vals) / len(vals), 4) if vals else 0.0)
        for pid, vals in abs_diffs_pp.items()
    }
    max_abs = {
        pid: (round(max(vals), 4) if vals else 0.0)
        for pid, vals in abs_diffs_pp.items()
    }
    return {
        "wikipedia_total": len(non_cis_wiki),
        "brujula_total": len(non_cis_brujula),
        "matched_polls": matched,
        "unmatched_in_wikipedia": unmatched_in_wiki,
        "mean_abs_diff_pp": mean_abs,
        "max_abs_diff_pp": max_abs,
        "flagged_discrepancies": flagged_diffs,
    }


def ensure_manual_polls_template(manual_csv: Path | None = None) -> Path:
    """Create header-only ``data/polls/manual_polls_2026.csv`` if missing."""
    target = manual_csv or (get_polls_dir() / "manual_polls_2026.csv")
    if target.is_symlink():
        raise ValueError(f"Refusing to write manual polls template to symlink path: {target}")
    if target.is_file():
        return target
    buf = io.StringIO(newline="")
    csv.writer(buf).writerow(MANUAL_POLLS_COLUMNS)
    atomic_write_text_if_changed(target, buf.getvalue())
    return target


def load_manual_overlays(manual_csv: Path | None = None) -> list[ManualPollOverlay]:
    """Load validated manual overlay rows from ``data/polls/manual_polls_2026.csv``."""
    target = manual_csv or (get_polls_dir() / "manual_polls_2026.csv")
    if not target.is_file():
        return []
    raw_lines = [
        ln
        for ln in target.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if len(raw_lines) <= 1:
        return []
    reader = csv.DictReader(raw_lines)
    overlays: list[ManualPollOverlay] = []
    for row in reader:
        if not str(row.get("action") or "").strip():
            continue
        overlays.append(ManualPollOverlay.from_csv_row(row))
    return overlays


def _overlay_matches(base: PollRecord, ov_poll: PollRecord) -> bool:
    if base.election_id != ov_poll.election_id:
        return False
    if normalize_pollster_key(base.pollster) != normalize_pollster_key(ov_poll.pollster):
        return False
    if base.fieldwork_end != ov_poll.fieldwork_end:
        return False
    if base.fieldwork_start != ov_poll.fieldwork_start:
        return False
    if ov_poll.media.strip():
        return base.media.strip().lower() == ov_poll.media.strip().lower()
    return True


def apply_manual_poll_overlay(
    base_polls: Sequence[PollRecord],
    overlays: Sequence[ManualPollOverlay],
) -> list[PollRecord]:
    """Apply ``add`` / ``override`` / ``exclude`` manual overlays onto base polls."""
    result: list[PollRecord] = list(base_polls)
    for ov in overlays:
        target = ov.poll
        if ov.action == "exclude":
            result = [p for p in result if not _overlay_matches(p, target)]
        elif ov.action == "override":
            replaced = False
            new_list: list[PollRecord] = []
            for p in result:
                if _overlay_matches(p, target):
                    if not replaced:
                        new_list.append(target)
                        replaced = True
                else:
                    new_list.append(p)
            if not replaced:
                new_list.append(target)
            result = new_list
        elif ov.action == "add":
            if any(_overlay_matches(p, target) for p in result):
                result = [target if _overlay_matches(p, target) else p for p in result]
            else:
                result.append(target)
    result.sort(key=lambda r: (r.election_id, r.fieldwork_end, r.fieldwork_start, r.pollster))
    return result
