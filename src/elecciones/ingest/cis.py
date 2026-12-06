"""CIS Preelectoral Study #3584 (N=45,074) parser, IPF de-biasing, and coalition transfer priors.

Produces:
- ``data/polls/cis_3584_provincial.csv``: 52-district raw (BOE-masked) and nationally
  IPF de-biased CIS #3584 shares across all 27 canonical parties (unit shares summing to 1.0).
- ``data/metadata/coalition_transfers.json``: 2023 -> 2026 recall-of-vote transfer matrix
  (Sumar breakup into FA/Podemos/Compromís-FV/UPC/Ara Més/Adelante, Navarra PP+UPN -> UPN-PP,
  SALF 2024 EP provincial anchor, and unproclaimed-list notes).
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import urllib.parse
import zipfile
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final

import httpx
import numpy as np
import openpyxl
from bs4 import BeautifulSoup
from openpyxl.worksheet.worksheet import Worksheet

from elecciones.config import (
    atomic_write_bytes,
    atomic_write_text_if_changed,
    get_elections_dir,
    get_metadata_dir,
    get_polls_dir,
    get_raw_cache_dir,
    make_http_client,
    stream_download_bytes,
)
from elecciones.ingest.elections import resolve_cpro_from_name, strip_accents
from elecciones.ingest.party_registry import (
    CIS_LABEL_TO_PARTY as CIS_LABEL_TO_PARTY,
)
from elecciones.ingest.party_registry import (
    canon_cis_label,
)
from elecciones.schemas import (
    ALL_CPROS,
    ConstituenciesCatalog,
    PartiesCatalog,
    PollRecord,
    SchemaValidationError,
    load_constituencies_catalog,
    load_parties_catalog,
)

CIS_STUDY_ID: Final[str] = "3584"
CIS_AVANCE_INDEX_URL: Final[str] = "https://www.cis.es/es/avance-de-resultados"
CIS_FALLBACK_XLSX_URL: Final[str] = (
    "https://www.cis.es/documents/d/cis/3584_multi_a-xlsx"
)
_XLSX_MAX_MEMBERS: Final[int] = 256
_XLSX_MAX_UNCOMPRESSED_BYTES: Final[int] = 150 * 1024 * 1024
_XLSX_MAX_COMPRESSION_RATIO: Final[float] = 100.0
_XLSX_RATIO_MIN_BYTES: Final[int] = 1_048_576


def _norm_cis_label(raw: Any) -> str:
    txt = strip_accents(str(raw or "")).lower().strip()
    return re.sub(r"\s+", " ", txt)


def _cis_float(val: Any) -> float:
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else 0.0
    s = str(val).strip()
    if not s or s in {"-", "—", "–", "*"}:
        return 0.0
    fval = float(s.replace(",", "."))
    return fval if math.isfinite(fval) else 0.0


def _is_safe_cis_download_url(candidate: str) -> bool:
    """Verify scraped CIS download URL uses HTTPS on default/443 port at www.cis.es."""
    try:
        parsed = urllib.parse.urlparse(candidate)
        port = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and port in (None, 443)
        and not parsed.username
        and not parsed.password
        and (parsed.hostname or "").lower() == "www.cis.es"
    )


def validate_xlsx_archive(
    xlsx_path: Path,
    *,
    max_members: int = _XLSX_MAX_MEMBERS,
    max_uncompressed_bytes: int = _XLSX_MAX_UNCOMPRESSED_BYTES,
    max_compression_ratio: float = _XLSX_MAX_COMPRESSION_RATIO,
) -> None:
    """Pre-flight ZIP-bomb, symlink, and traversal validation before ``openpyxl.load_workbook``."""
    try:
        zf_ctx = zipfile.ZipFile(xlsx_path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise SchemaValidationError(f"Invalid XLSX/ZIP archive {xlsx_path}: {exc}") from exc
    with zf_ctx as zf:
        infos = zf.infolist()
        if len(infos) > max_members:
            raise SchemaValidationError(
                f"XLSX archive has too many members ({len(infos)} > {max_members}): {xlsx_path}"
            )
        total_uncompressed = 0
        total_compressed = 0
        for info in infos:
            name = info.filename
            member_path = Path(name)
            if (
                name.startswith(("/", "\\"))
                or member_path.is_absolute()
                or ".." in member_path.parts
            ):
                raise SchemaValidationError(f"Unsafe XLSX archive member path: {name!r}")
            if info.file_size < 0 or info.compress_size < 0:
                raise SchemaValidationError(f"Invalid negative size in XLSX member: {name!r}")
            if info.file_size > 0 and info.compress_size == 0:
                raise SchemaValidationError(
                    f"Malformed zero-compressed non-empty XLSX member: {name!r}"
                )
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise SchemaValidationError(f"Refusing symlink member in XLSX archive: {name!r}")
            total_uncompressed += info.file_size
            total_compressed += info.compress_size
            if total_uncompressed > max_uncompressed_bytes:
                raise SchemaValidationError(
                    f"XLSX uncompressed size exceeds limit "
                    f"({total_uncompressed} > {max_uncompressed_bytes}): {xlsx_path}"
                )
            if (
                info.file_size > _XLSX_RATIO_MIN_BYTES
                and info.compress_size > 0
                and (info.file_size / info.compress_size) > max_compression_ratio
            ):
                raise SchemaValidationError(
                    f"XLSX member compression ratio exceeds {max_compression_ratio:.0f}:1 "
                    f"({info.file_size}/{info.compress_size}) in {name!r}"
                )
        if (
            total_uncompressed > _XLSX_RATIO_MIN_BYTES
            and total_compressed > 0
            and (total_uncompressed / total_compressed) > max_compression_ratio
        ):
            raise SchemaValidationError(
                f"XLSX total compression ratio exceeds {max_compression_ratio:.0f}:1 "
                f"({total_uncompressed}/{total_compressed}): {xlsx_path}"
            )


def ensure_cis_3584_xlsx(
    *,
    offline: bool = False,
    raw_cache_dir: Path | None = None,
    transport: httpx.BaseTransport | None = None,
) -> Path:
    """Return local cached path for CIS #3584 XLSX, fetching from cis.es if needed."""
    cache_dir = raw_cache_dir or get_raw_cache_dir()
    target = cache_dir / "cis_3584_multi_A.xlsx"
    if target.is_file() and target.stat().st_size > 0:
        return target
    if offline:
        raise FileNotFoundError(
            f"Missing cached CIS #3584 workbook {target} in offline mode."
        )

    download_url: str | None = None
    with make_http_client(timeout=60.0, transport=transport) as client:
        try:
            idx_bytes = stream_download_bytes(
                client, CIS_AVANCE_INDEX_URL, max_bytes=10 * 1024 * 1024
            )
            soup = BeautifulSoup(idx_bytes.decode("utf-8", errors="replace"), "lxml")
            for a_tag in soup.find_all("a", href=True):
                href = str(a_tag["href"]).strip()
                if "3584" in href and ("multi" in href.lower() or "xlsx" in href.lower()):
                    candidate = urllib.parse.urljoin(CIS_AVANCE_INDEX_URL, href)
                    if _is_safe_cis_download_url(candidate):
                        download_url = candidate
                        break
        except (httpx.HTTPError, ValueError):
            download_url = None

        url_to_try = download_url or CIS_FALLBACK_XLSX_URL
        xlsx_bytes = stream_download_bytes(client, url_to_try, max_bytes=25 * 1024 * 1024)
    atomic_write_bytes(target, xlsx_bytes)
    return target


def parse_cis_3584_weights(wb: openpyxl.Workbook) -> dict[str, dict[str, Any]]:
    """Parse provincial sample weights (Cuadro 1) from ``Tabla ponderaciones``."""
    ws = wb["Tabla ponderaciones"]
    weights: dict[str, dict[str, Any]] = {}
    in_cuadro1 = False
    for row in ws.iter_rows(min_row=1, max_row=75, max_col=12, values_only=True):
        c0 = str(row[0] or "").strip() if len(row) > 0 else ""
        c1 = str(row[1] or "").strip() if len(row) > 1 else ""
        if "Cuadro 2" in c0 or "Cuadro 2" in c1:
            break
        if c0 == "Código" and "Provincia" in c1:
            in_cuadro1 = True
            continue
        if in_cuadro1 and c0.isdigit() and 1 <= int(c0) <= 52:
            cpro = f"{int(c0):02d}"
            weights[cpro] = {
                "province": c1,
                "n_designed": round(_cis_float(row[2])),
                "n_realized": round(_cis_float(row[3])),
                "pond_weight": _cis_float(row[4] if row[4] is not None else 1.0),
                "error_pct": _cis_float(row[5]),
            }
    if len(weights) != 52:
        raise SchemaValidationError(
            f"CIS #3584 Tabla ponderaciones parsed {len(weights)} districts != 52"
        )
    return weights


def parse_cis_3584_headline(wb: openpyxl.Workbook) -> dict[str, dict[str, float]]:
    """Parse national ``Estimación de Voto`` & direct intention from CIS #3584."""
    ws = wb["Estimación de Voto"]
    direct_census_pct: dict[str, float] = {}
    estimacion_valid_pct: dict[str, float] = {}
    for row in ws.iter_rows(min_row=8, max_row=45, max_col=10, values_only=True):
        label = str(row[0] or "").strip() if len(row) > 0 else ""
        if not label:
            continue
        pid = canon_cis_label(label)
        if pid in {"EXCLUDE", "BLANK"} or pid.startswith("UNPROCLAIMED:"):
            continue
        v_dir = row[1] if len(row) > 1 else None
        v_est = row[3] if len(row) > 3 else None
        if isinstance(v_dir, (int, float)) and math.isfinite(float(v_dir)):
            direct_census_pct[pid] = direct_census_pct.get(pid, 0.0) + float(v_dir)
        if isinstance(v_est, (int, float)) and math.isfinite(float(v_est)):
            estimacion_valid_pct[pid] = estimacion_valid_pct.get(pid, 0.0) + float(v_est)

    if "PP" not in estimacion_valid_pct or "PSOE" not in estimacion_valid_pct:
        raise SchemaValidationError("CIS #3584 Estimación de Voto missing PP/PSOE")
    return {
        "direct_census_pct": direct_census_pct,
        "estimacion_valid_pct": estimacion_valid_pct,
    }


def _find_cis_question_block(
    ws: Worksheet,
    header_hint: str,
) -> tuple[list[str], list[tuple[str, list[float]]], list[float]]:
    """Locate ``Pregunta 5aR`` table on ``Provincia`` or ``RV EG23`` sheet."""
    all_rows = list(ws.iter_rows(min_row=1, max_row=2000, max_col=80, values_only=True))
    p5_start: int | None = None
    for idx, row in enumerate(all_rows):
        txt = " ".join(str(x or "") for x in row[:3])
        if "Pregunta 5aR" in txt:
            p5_start = idx
            break
    if p5_start is None:
        # Fallback: scan for row whose column 1 equals Araba/Álava or TOTAL
        for idx, row in enumerate(all_rows):
            c1 = str(row[1] or "").strip() if len(row) > 1 else ""
            if c1 in {"Araba/Álava", "TOTAL"} and idx > 300:
                p5_start = idx - 2
                break
    if p5_start is None:
        raise SchemaValidationError(f"Could not locate Pregunta 5aR block ({header_hint})")

    # Find header row containing columns (next non-empty row after p5_start with >=10 cells)
    hdr_idx: int | None = None
    for j in range(p5_start, min(len(all_rows), p5_start + 15)):
        non_empty = sum(1 for x in all_rows[j][1:] if x is not None and str(x).strip() != "")
        if non_empty >= 10:
            hdr_idx = j
            break
    if hdr_idx is None:
        raise SchemaValidationError(f"Could not locate column headers near row {p5_start}")

    col_pairs = [
        (col_idx, str(x).strip())
        for col_idx, x in enumerate(all_rows[hdr_idx][1:], start=1)
        if x is not None and str(x).strip()
    ]
    col_names = [name for _, name in col_pairs]
    col_indices = [idx for idx, _ in col_pairs]

    party_rows: list[tuple[str, list[float]]] = []
    n_row: list[float] = []
    for k in range(hdr_idx + 1, min(len(all_rows), hdr_idx + 60)):
        r = all_rows[k]
        lbl = str(r[0] or "").strip() if r else ""
        if not lbl:
            if party_rows:
                break
            continue
        if lbl == "(N)":
            n_row = [_cis_float(r[c] if c < len(r) else None) for c in col_indices]
            break
        vals = [_cis_float(r[c] if c < len(r) else None) for c in col_indices]
        party_rows.append((lbl, vals))

    if not party_rows or not n_row:
        raise SchemaValidationError(
            f"Incomplete P5aR block ({header_hint}): rows={len(party_rows)}, n_row={len(n_row)}"
        )
    return col_names, party_rows, n_row


def parse_cis_3584_provincial(
    wb: openpyxl.Workbook,
    parties: PartiesCatalog,
) -> dict[str, dict[str, Any]]:
    """Extract raw BOE-masked unit shares and weighted sample counts per province."""
    ws = wb["Provincia"]
    col_names, party_rows, n_row = _find_cis_question_block(ws, "Araba")
    if len(col_names) != 52:
        raise SchemaValidationError(
            f"Expected 52 province columns in CIS Provincia P5aR, got {len(col_names)}"
        )

    col_cpros = [resolve_cpro_from_name(name) for name in col_names]
    if set(col_cpros) != set(ALL_CPROS):
        raise SchemaValidationError("CIS Provincia P5aR does not cover all 52 cpros")

    party_ids = parties.party_ids()
    mask_map = {p.id: p.boe_mask_2026 for p in parties.parties}

    result: dict[str, dict[str, Any]] = {}
    for j, cpro in enumerate(col_cpros):
        raw_pct: dict[str, float] = {pid: 0.0 for pid in party_ids}
        for label, vals in party_rows:
            pid = canon_cis_label(label)
            if pid in {"EXCLUDE", "BLANK"} or pid.startswith("UNPROCLAIMED:"):
                continue
            if pid not in raw_pct:
                continue
            raw_pct[pid] += float(vals[j])

        # Enforce strict BOE candidacy mask + small Jeffreys prior on active proclaimed zero cells
        active_pids = [pid for pid in party_ids if mask_map[pid][cpro] == 1]
        jeffreys = 1e-4 / max(1, len(active_pids))
        masked_shares = {
            pid: (
                ((raw_pct[pid] / 100.0) if raw_pct[pid] > 0.0 else jeffreys)
                if mask_map[pid][cpro] == 1
                else 0.0
            )
            for pid in party_ids
        }
        tot = sum(masked_shares.values())
        if tot <= 0.0 or not math.isfinite(tot):
            raise SchemaValidationError(f"Zero total masked CIS share in cpro={cpro}")
        norm_shares = {pid: v / tot for pid, v in masked_shares.items()}

        result[cpro] = {
            "weighted_n": float(n_row[j]),
            "raw_shares": norm_shares,
        }

    return result


def compute_non_cis_national_consensus(
    polls: Sequence[PollRecord],
    parties: PartiesCatalog,
    *,
    as_of: date = date(2026, 11, 23),
    window_days: int = 75,
    half_life_days: float = 12.0,
) -> dict[str, float]:
    """Compute a clean non-CIS consensus across polled parties on ``national_2026.csv``."""
    from elecciones.models.kernel_aggregator import compute_wave_overlap_penalties
    from elecciones.models.pollster_ratings import (
        _PARTISAN_INTERNAL_POLLSTERS,
        is_benchmark_or_excluded_pollster,
    )

    eligible = [
        p
        for p in polls
        if not p.is_cis
        and not is_benchmark_or_excluded_pollster(p.pollster)
        and p.fieldwork_end <= as_of
        and (p.pub_date is None or p.pub_date <= as_of)
        and (as_of - p.fieldwork_end).days <= window_days
    ]
    if not eligible:
        eligible = [
            p
            for p in polls
            if not p.is_cis
            and not is_benchmark_or_excluded_pollster(p.pollster)
            and p.fieldwork_end <= as_of
            and (p.pub_date is None or p.pub_date <= as_of)
        ]

    overlap_u = compute_wave_overlap_penalties(eligible) if eligible else np.zeros(0)
    sums: dict[str, float] = {}
    weights: dict[str, float] = {}
    for idx, poll in enumerate(eligible):
        age = max(0, (as_of - poll.fieldwork_end).days)
        recency = 0.5 ** (age / half_life_days)
        n_eff = float(min(poll.sample_size or 1000, 4000)) ** 0.5
        partisan_factor = 0.15 if poll.pollster in _PARTISAN_INTERNAL_POLLSTERS else 1.0
        wt = recency * (n_eff / 31.6227766) * float(overlap_u[idx]) * partisan_factor
        for pid, val in poll.party_shares.items():
            if pid == "FA_FV":
                for sub_pid, frac in (("FA", 0.78), ("COMPROMIS_FV", 0.22)):
                    sums[sub_pid] = sums.get(sub_pid, 0.0) + wt * val * frac
                    weights[sub_pid] = weights.get(sub_pid, 0.0) + wt
                continue
            sums[pid] = sums.get(pid, 0.0) + wt * val
            weights[pid] = weights.get(pid, 0.0) + wt

    valid_ids = set(parties.party_ids())
    consensus: dict[str, float] = {}
    for pid, s_val in sums.items():
        if pid in valid_ids and weights.get(pid, 0.0) > 0.0:
            consensus[pid] = s_val / weights[pid]
    return consensus


_TERRITORIAL_PROTECTED_PARTIES: Final[frozenset[str]] = frozenset(
    {
        "UPC",
        "ARA_MES",
        "TERUEL_EXISTE",
        "SORIA_YA",
        "GEROA_BAI",
        "ALHORA",
    }
)


def debias_cis_provincial_ipf(
    raw_by_cpro: Mapping[str, Mapping[str, Any]],
    constituencies: ConstituenciesCatalog,
    parties: PartiesCatalog,
    national_consensus: Mapping[str, float] | None = None,
    *,
    max_iters: int = 120,
    tol: float = 1e-11,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """De-bias CIS #3584 52-province shares via masked IPF to match non-CIS consensus.

    Strictly preserves ``M_{c,p} == 0 => 0.0`` and guarantees ``sum_p debias[c, p] == 1.0``
    in every constituency as well as electorate-weighted national alignment with
    ``national_consensus``.
    """
    cpros = ALL_CPROS
    party_ids = list(parties.party_ids())
    c_idx = {c: i for i, c in enumerate(cpros)}
    p_idx = {p: j for j, p in enumerate(party_ids)}

    consts_map = constituencies.by_cpro()
    validos = np.array(
        [float(consts_map[c].validos_2023 or 1) for c in cpros], dtype=np.float64
    )
    w_c = validos / validos.sum()

    mask = np.array(parties.mask_matrix(cpros), dtype=np.float64)
    X = np.zeros((len(cpros), len(party_ids)), dtype=np.float64)
    for c in cpros:
        i = c_idx[c]
        raw_s = raw_by_cpro[c]["raw_shares"]
        for p in party_ids:
            j = p_idx[p]
            if mask[i, j] == 1.0:
                X[i, j] = max(0.0, float(raw_s.get(p, 0.0)))

    # Normalize initial X rows
    row_sums = X.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise SchemaValidationError("Zero initial row sum in CIS IPF matrix")
    X /= row_sums

    # Raw national electorate-weighted average over active parties
    raw_nat = (w_c[:, None] * X).sum(axis=0)

    # Construct target national marginals over all 27 parties (with sum(target) == 1.0)
    cons = dict(national_consensus or {})
    target = raw_nat.copy()

    pp_upn_raw = raw_nat[p_idx["PP"]] + raw_nat[p_idx["UPN_PP"]]
    if "PP" in cons and cons["PP"] > 0.0 and pp_upn_raw > 0.0:
        pp_share_of_duo = raw_nat[p_idx["PP"]] / pp_upn_raw
        target[p_idx["PP"]] = cons["PP"] * pp_share_of_duo
        target[p_idx["UPN_PP"]] = cons["PP"] * (1.0 - pp_share_of_duo)

    direct_override_parties = (
        "PSOE",
        "VOX",
        "FA",
        "COMPROMIS_FV",
        "PODEMOS",
        "ADELANTE",
        "SALF",
        "ERC",
        "JUNTS",
        "EH_BILDU",
        "PNV",
        "BNG",
        "CCA",
    )
    for pid in direct_override_parties:
        if pid in cons and cons[pid] > 0.0 and raw_nat[p_idx[pid]] > 0.0:
            target[p_idx[pid]] = float(cons[pid])

    # Zero any party that has 0 BOE support nationally (e.g. unproclaimed parties)
    for j in range(len(party_ids)):
        if raw_nat[j] <= 0.0:
            target[j] = 0.0

    # Protect overridden polled parties + single-region territorial lists from nationwide scaling
    protected = {
        p_idx[p]
        for p in ("PP", "UPN_PP", *direct_override_parties, *_TERRITORIAL_PROTECTED_PARTIES)
        if p in p_idx
    }
    protected = {j for j in protected if target[j] > 0.0}
    other_idx = [j for j in range(len(party_ids)) if j not in protected and target[j] > 0.0]
    prot_sum = float(target[list(protected)].sum()) if protected else 0.0
    other_sum = float(target[other_idx].sum()) if other_idx else 0.0
    if other_idx and other_sum > 0.0 and prot_sum < 0.99:
        scale_other = (1.0 - prot_sum) / other_sum
        for j in other_idx:
            target[j] *= scale_other
    else:
        target /= target.sum()

    # Iterative Proportional Fitting (masked)
    active_cols = target > 0.0
    for _ in range(max_iters):
        cur_nat = (w_c[:, None] * X).sum(axis=0)
        col_scale = np.ones(len(party_ids), dtype=np.float64)
        valid = active_cols & (cur_nat > 0.0)
        col_scale[valid] = target[valid] / cur_nat[valid]
        X_next = X * col_scale[None, :]
        X_next *= mask
        X_next /= X_next.sum(axis=1, keepdims=True)
        diff = float(np.max(np.abs(X_next - X)))
        X = X_next
        if diff < tol:
            break

    # Final exact float64 row normalization and zero-mask enforcement
    X *= mask
    X /= X.sum(axis=1, keepdims=True)

    debias_map: dict[str, dict[str, float]] = {}
    for i, c in enumerate(cpros):
        debias_map[c] = {
            party_ids[j]: (0.0 if mask[i, j] == 0.0 else float(X[i, j]))
            for j in range(len(party_ids))
        }

    achieved_nat = (w_c[:, None] * X).sum(axis=0)
    achieved_map = {party_ids[j]: float(achieved_nat[j]) for j in range(len(party_ids))}
    return debias_map, achieved_map


def parse_cis_3584_rv_eg23(wb: openpyxl.Workbook) -> dict[str, Any]:
    """Parse ``RV EG23`` P5aR transfer matrix across 2023 Congress origin blocs."""
    ws = wb["RV EG23"]
    col_names, party_rows, n_row = _find_cis_question_block(ws, "TOTAL")

    origin_totals: dict[str, float] = {
        col: float(n_row[idx]) for idx, col in enumerate(col_names)
    }
    raw_matrix: dict[str, dict[str, float]] = {col: {} for col in col_names}

    for label, vals in party_rows:
        dest_pid = canon_cis_label(label)
        if dest_pid in {"EXCLUDE", "BLANK"} or dest_pid.startswith("UNPROCLAIMED:"):
            continue
        for idx, origin in enumerate(col_names):
            raw_matrix[origin][dest_pid] = raw_matrix[origin].get(dest_pid, 0.0) + float(
                vals[idx]
            )

    # Normalize each origin's observed 2026 destinations onto simplex
    norm_matrix: dict[str, dict[str, float]] = {}
    for origin, dests in raw_matrix.items():
        tot = sum(dests.values())
        if tot > 0.0:
            norm_matrix[origin] = {
                k: round(v / tot, 6) for k, v in dests.items() if v > 0.0
            }
        else:
            norm_matrix[origin] = {}

    return {
        "origin_weighted_n": origin_totals,
        "raw_transition_pct": raw_matrix,
        "normalized_transitions": norm_matrix,
    }


def build_coalition_transfer_priors(
    rv_data: Mapping[str, Any],
    headline: Mapping[str, Any],
    europarl_csv: Path,
    parties: PartiesCatalog,
) -> dict[str, Any]:
    """Construct validated ``data/metadata/coalition_transfers.json``."""
    sumar_norm = rv_data["normalized_transitions"].get("Sumar", {})

    # Extract SALF 2024 EP provincial share baseline
    salf_ep_shares: dict[str, float] = {}
    salf_ep_nat = 0.0
    if europarl_csv.is_file():
        with europarl_csv.open("r", encoding="utf-8", newline="") as fh:
            tot_val = 0
            tot_salf = 0
            for row in csv.DictReader(fh):
                cpro = str(row["cpro"]).zfill(2)
                val = int(row["validos"])
                sv = int(row.get("votes_SALF", 0) or 0)
                salf_ep_shares[cpro] = sv / val if val > 0 else 0.0
                tot_val += val
                tot_salf += sv
            salf_ep_nat = tot_salf / tot_val if tot_val > 0 else 0.0

    upn_nav_norm = rv_data["normalized_transitions"].get("UPN", {})
    pp_norm = rv_data["normalized_transitions"].get("PP", {})

    # Geographic conditional allocation weights for Sumar 2023 voters across 29-N zones
    sumar_split_zones: dict[str, dict[str, float]] = {
        "national_cis_3584": dict(sumar_norm),
        "valencian_community": {
            "COMPROMIS_FV": 0.68,
            "PSOE": 0.25,
            "VOX": 0.02,
            "PP": 0.02,
            "OTROS": 0.03,
        },
        "canary_islands": {
            "UPC": 0.62,
            "PSOE": 0.26,
            "CCA": 0.05,
            "VOX": 0.02,
            "OTROS": 0.05,
        },
        "illes_balears": {
            "ARA_MES": 0.62,
            "PSOE": 0.28,
            "VOX": 0.02,
            "PP": 0.02,
            "OTROS": 0.06,
        },
        "catalonia": {
            "FA": 0.56,
            "ERC": 0.20,
            "PSOE": 0.20,
            "OTROS": 0.04,
        },
        "andalusia": {
            "FA": 0.34,
            "ADELANTE": 0.25,
            "PODEMOS": 0.14,
            "PSOE": 0.22,
            "OTROS": 0.05,
        },
        "general_territory": {
            "FA": 0.51,
            "PODEMOS": 0.17,
            "PSOE": 0.26,
            "VOX": 0.02,
            "PP": 0.01,
            "OTROS": 0.03,
        },
    }

    payload: dict[str, Any] = {
        "cis_study": {
            "study_id": CIS_STUDY_ID,
            "sample_size_designed": 45000,
            "sample_size_realized": 45074,
            "blank_estimate_share": float(
                headline.get("estimacion_valid_pct", {}).get("BLANK", 0.5)
            )
            / 100.0,
            "others_estimate_share": float(
                headline.get("estimacion_valid_pct", {}).get("OTROS", 3.4)
            )
            / 100.0,
            "estimacion_valid_pct": dict(headline.get("estimacion_valid_pct", {})),
            "direct_census_pct": dict(headline.get("direct_census_pct", {})),
        },
        "rv_eg23": {
            "origin_weighted_n": dict(rv_data["origin_weighted_n"]),
            "normalized_transitions": dict(rv_data["normalized_transitions"]),
        },
        "sumar_2023_split": sumar_split_zones,
        "navarra_upn_pp_merger": {
            "cpro": "31",
            "source_parties_2023": ["PP", "UPN"],
            "target_party_2026": "UPN_PP",
            "consolidation_retention": 0.94,
            "cis_upn_to_upn_pp_share": float(upn_nav_norm.get("UPN_PP", 0.835)),
            "cis_upn_to_pp_leakage_note": "PP absent on ballot in cpro='31'; UPN+PP unified.",
            "cis_pp_retention_national": float(pp_norm.get("PP", 0.722)),
        },
        "salf_2024_ep_anchor": {
            "national_2024_ep_share": round(salf_ep_nat, 6),
            "provincial_2024_ep_shares": {
                k: round(v, 6) for k, v in sorted(salf_ep_shares.items())
            },
            "absent_cpros_2026": [
                c for c, v in parties.get("SALF").boe_mask_2026.items() if v == 0
            ],
        },
        "unproclaimed_lists_2026": {
            p: {
                "proclaimed_districts": sum(parties.get(p).boe_mask_2026.values()),
                "stage2_prior_multiplier": 0.0,
            }
            for p in ("AC", "CUP", "UPL")
        },
    }
    return payload


def build_cis_3584_and_transfers(
    *,
    offline: bool = False,
    refresh_static: bool = False,
    raw_cache_dir: Path | None = None,
    polls_dir: Path | None = None,
    metadata_dir: Path | None = None,
    elections_dir: Path | None = None,
    national_2026_polls: Sequence[PollRecord] | None = None,
    write_files: bool = True,
    transport: httpx.BaseTransport | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Parse CIS #3584, run national IPF de-biasing, and write snapshots."""
    meta_root = metadata_dir or get_metadata_dir()
    polls_root = polls_dir or get_polls_dir()
    elec_root = elections_dir or get_elections_dir()

    consts = load_constituencies_catalog(meta_root / "constituencies_2026.json")
    parties = load_parties_catalog(meta_root / "parties_2026.json")

    if national_2026_polls is None:
        p26_csv = polls_root / "national_2026.csv"
        if p26_csv.is_file():
            from elecciones.ingest.wikipedia import load_national_polls

            national_2026_polls = load_national_polls(p26_csv)
        else:
            national_2026_polls = []

    cis_csv = polls_root / "cis_3584_provincial.csv"
    tr_path = meta_root / "coalition_transfers.json"
    rows_out: dict[str, dict[str, Any]] | None = None
    transfers: dict[str, Any] | None = None

    if (offline or not refresh_static) and cis_csv.is_file() and tr_path.is_file():
        return load_cis_3584_provincial(cis_csv), load_coalition_transfers(tr_path)

    if rows_out is None or transfers is None:
        try:
            xlsx_path = ensure_cis_3584_xlsx(
                offline=offline, raw_cache_dir=raw_cache_dir, transport=transport
            )
        except FileNotFoundError:
            if offline and cis_csv.is_file() and tr_path.is_file():
                return load_cis_3584_provincial(cis_csv), load_coalition_transfers(tr_path)
            raise
        validate_xlsx_archive(xlsx_path)
        wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
        try:
            pond_weights = parse_cis_3584_weights(wb)
            headline = parse_cis_3584_headline(wb)
            prov_raw = parse_cis_3584_provincial(wb, parties)
            rv_data = parse_cis_3584_rv_eg23(wb)
        finally:
            wb.close()

        consensus = (
            compute_non_cis_national_consensus(national_2026_polls, parties)
            if national_2026_polls
            else {}
        )
        debias_map, achieved_nat = debias_cis_provincial_ipf(
            prov_raw, consts, parties, consensus
        )

        consts_map = consts.by_cpro()
        rows_out = {}
        for cpro in ALL_CPROS:
            w_info = pond_weights[cpro]
            p_info = prov_raw[cpro]
            rows_out[cpro] = {
                "cpro": cpro,
                "constituency": consts_map[cpro].name,
                "codauto": consts_map[cpro].codauto,
                "n_designed": int(w_info["n_designed"]),
                "n_realized": int(w_info["n_realized"]),
                "pond_weight": float(w_info["pond_weight"]),
                "weighted_n": float(p_info["weighted_n"]),
                "raw_shares": dict(p_info["raw_shares"]),
                "debias_shares": dict(debias_map[cpro]),
            }

        transfers = build_coalition_transfer_priors(
            rv_data,
            headline,
            elec_root / "europarl_2024_06.csv",
            parties,
        )
        transfers["cis_ipf_national_target_achieved"] = {
            k: round(v, 6) for k, v in achieved_nat.items() if v > 0.0
        }

    party_ids = list(parties.party_ids())

    if write_files:
        cis_csv = polls_root / "cis_3584_provincial.csv"
        fieldnames = [
            "cpro",
            "constituency",
            "codauto",
            "n_designed",
            "n_realized",
            "pond_weight",
            "weighted_n",
            *[f"raw_{p}" for p in party_ids],
            *[f"debias_{p}" for p in party_ids],
        ]
        buf = io.StringIO(newline="")
        w = csv.DictWriter(buf, fieldnames=fieldnames)
        w.writeheader()
        for cpro in ALL_CPROS:
            entry = rows_out[cpro]
            row_dict: dict[str, Any] = {
                "cpro": cpro,
                "constituency": entry["constituency"],
                "codauto": entry["codauto"],
                "n_designed": entry["n_designed"],
                "n_realized": entry["n_realized"],
                "pond_weight": f"{entry['pond_weight']:.6f}",
                "weighted_n": f"{entry['weighted_n']:.4f}",
            }
            for p in party_ids:
                row_dict[f"raw_{p}"] = f"{entry['raw_shares'][p]:.8f}"
                row_dict[f"debias_{p}"] = f"{entry['debias_shares'][p]:.8f}"
            w.writerow(row_dict)
        atomic_write_text_if_changed(cis_csv, buf.getvalue())

        tr_path = meta_root / "coalition_transfers.json"
        atomic_write_text_if_changed(
            tr_path,
            json.dumps(transfers, ensure_ascii=False, indent=2) + "\n",
        )

    return rows_out, transfers


def load_cis_3584_provincial(
    csv_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load validated ``data/polls/cis_3584_provincial.csv`` unit shares."""
    target = csv_path or (get_polls_dir() / "cis_3584_provincial.csv")
    if not target.is_file():
        raise FileNotFoundError(f"Missing CIS provincial CSV: {target}")
    out: dict[str, dict[str, Any]] = {}
    with target.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if "cpro" not in row:
                raise SchemaValidationError(f"Missing 'cpro' column in {target}")
            cpro = str(row["cpro"]).zfill(2)
            raw_s: dict[str, float] = {}
            deb_s: dict[str, float] = {}
            for k, v in row.items():
                if k is None:
                    continue
                if k.startswith("raw_"):
                    try:
                        val = float(v)
                    except (TypeError, ValueError) as exc:
                        raise SchemaValidationError(
                            f"Invalid CIS {k} value {v!r} in cpro={cpro}"
                        ) from exc
                    if not (math.isfinite(val) and 0.0 <= val <= 1.0):
                        raise SchemaValidationError(f"Invalid CIS {k} value {v!r} in cpro={cpro}")
                    raw_s[k[4:]] = val
                elif k.startswith("debias_"):
                    try:
                        val = float(v)
                    except (TypeError, ValueError) as exc:
                        raise SchemaValidationError(
                            f"Invalid CIS {k} value {v!r} in cpro={cpro}"
                        ) from exc
                    if not (math.isfinite(val) and 0.0 <= val <= 1.0):
                        raise SchemaValidationError(f"Invalid CIS {k} value {v!r} in cpro={cpro}")
                    deb_s[k[7:]] = val
            raw_tot = sum(raw_s.values())
            deb_tot = sum(deb_s.values())
            if not (abs(raw_tot - 1.0) <= 1e-6):
                raise SchemaValidationError(f"CIS raw_shares sum != 1 in cpro={cpro}: {raw_tot}")
            if not (abs(deb_tot - 1.0) <= 1e-6):
                raise SchemaValidationError(f"CIS debias_shares sum != 1 in cpro={cpro}: {deb_tot}")
            try:
                n_designed = int(row["n_designed"])
                n_realized = int(row["n_realized"])
                pond_weight = float(row["pond_weight"])
                weighted_n = float(row["weighted_n"])
            except (KeyError, TypeError, ValueError) as exc:
                raise SchemaValidationError(
                    f"Invalid CIS numeric metadata in cpro={cpro}: {exc}"
                ) from exc
            if n_designed < 0 or n_realized < 0:
                raise SchemaValidationError(
                    f"Negative CIS sample count in cpro={cpro}: "
                    f"designed={n_designed}, realized={n_realized}"
                )
            if not math.isfinite(pond_weight) or pond_weight < 0.0:
                raise SchemaValidationError(
                    f"Invalid CIS pond_weight {pond_weight!r} in cpro={cpro}"
                )
            if not math.isfinite(weighted_n) or weighted_n < 0.0:
                raise SchemaValidationError(
                    f"Invalid CIS weighted_n {weighted_n!r} in cpro={cpro}"
                )
            out[cpro] = {
                "cpro": cpro,
                "constituency": row["constituency"],
                "codauto": str(row["codauto"]).zfill(2),
                "n_designed": n_designed,
                "n_realized": n_realized,
                "pond_weight": pond_weight,
                "weighted_n": weighted_n,
                "raw_shares": raw_s,
                "debias_shares": deb_s,
            }
    if len(out) != 52:
        raise SchemaValidationError(f"Expected 52 rows in {target}, got {len(out)}")
    return out


def _reject_cis_nonfinite_json(token: str) -> Any:
    raise SchemaValidationError(f"Non-finite JSON constant in coalition transfers: {token!r}")


def load_coalition_transfers(json_path: Path | None = None) -> dict[str, Any]:
    """Load ``data/metadata/coalition_transfers.json``."""
    target = json_path or (get_metadata_dir() / "coalition_transfers.json")
    if not target.is_file():
        raise FileNotFoundError(f"Missing coalition transfers JSON: {target}")
    try:
        parsed = json.loads(
            target.read_text(encoding="utf-8"),
            parse_constant=_reject_cis_nonfinite_json,
        )
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Invalid coalition transfers JSON {target}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SchemaValidationError(f"Expected JSON object in {target}")
    return dict(parsed)
