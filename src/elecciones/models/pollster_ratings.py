"""Historical pollster accuracy ratings, herding detection, and house-effect anchors.

Evaluates polling houses across official Spanish Congress elections
(``2015-12``, ``2016-06``, ``2019-04``, ``2019-11``, ``2023-07``) with optional
``exclude_election_ids`` support for strict leave-one-election-out backtesting,
combined with contemporaneous 2026 deviation and herding checks up to ``as_of``.
"""

from __future__ import annotations

import csv
import math
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Final

import numpy as np

from elecciones.config import (
    DEFAULT_HYPERPARAMETERS,
    ELECTION_CALIBRATION_WEIGHTS,
    HISTORICAL_ELECTION_DATES,
    ModelHyperparameters,
    get_elections_dir,
    get_outputs_dir,
    get_polls_dir,
)
from elecciones.ingest.elections import load_congress_results
from elecciones.ingest.wikipedia import load_national_polls
from elecciones.schemas import PollRecord, PollsterRatingRecord, RegionalPollRecord

POLLSTER_RATINGS_COLUMNS: Final[tuple[str, ...]] = (
    "pollster",
    "n_elections",
    "n_polls_2026",
    "shrunk_mae",
    "grade",
    "grade_weight",
    "herding_ratio",
    "herding_penalty",
    "delta_PP",
    "delta_PSOE",
    "delta_VOX",
    "delta_FA",
    "delta_PODEMOS",
)

# Grade-level base multipliers before sample-size and overlap weighting
_GRADE_BASE_WEIGHT: Final[dict[str, float]] = {
    "A": 1.25,
    "B": 1.00,
    "C": 0.45,
}


def _compute_actual_national_pct(
    election_id: str,
    elections_dir: Path,
) -> dict[str, float]:
    """Compute official national party vote shares in ``[0, 100]`` over ``validos``."""
    results = load_congress_results(election_id, elections_dir=elections_dir)
    total_validos = sum(r.validos for r in results)
    if total_validos <= 0:
        return {}
    party_totals: dict[str, int] = defaultdict(int)
    for r in results:
        for p, v in r.party_votes.items():
            party_totals[p] += v
    shares = {p: 100.0 * v / total_validos for p, v in party_totals.items()}
    # Canonical left-of-PSOE coalition bloc across historical cycles & 2026 alignment
    if election_id == "2026-11":
        # National poll tables aggregate Navarre UPN-PP into PP unless UPN_PP is split out
        shares["PP_WITH_UPN"] = shares.get("PP", 0.0) + shares.get("UPN_PP", 0.0)
        # Wikipedia FA column spans mainland FA + Balears Ara Més + Canarias UPC
        shares["FA_WIKI"] = (
            shares.get("FA", 0.0) + shares.get("ARA_MES", 0.0) + shares.get("UPC", 0.0)
        )
        shares["FA_FV_WIKI"] = shares["FA_WIKI"] + shares.get("COMPROMIS_FV", 0.0)
        shares["LEFT"] = shares["FA_WIKI"]
    elif election_id == "2023-07":
        shares["LEFT"] = shares.get("SUMAR", 0.0)
    elif election_id == "2015-12":
        shares["LEFT"] = shares.get("PODEMOS", 0.0) + shares.get("IU", 0.0)
    else:
        shares["LEFT"] = shares.get("UP", 0.0)
    return shares


def _extract_historical_bloc_pcts(
    poll: PollRecord,
    election_id: str,
    actual_pct: dict[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    """Align historical poll shares to actual national blocs for error calculation."""
    p_pct = {k: v * 100.0 for k, v in poll.party_shares.items()}
    errs: dict[str, float] = {}
    mae_errs: dict[str, float] = {}

    if election_id == "2026-11":
        if "PP" in p_pct:
            target_pp = (
                actual_pct.get("PP", 0.0)
                if "UPN_PP" in p_pct
                else actual_pct.get("PP_WITH_UPN", actual_pct.get("PP", 0.0))
            )
            errs["PP"] = p_pct["PP"] - target_pp
            mae_errs["PP"] = abs(errs["PP"])
        for party in ("PSOE", "VOX"):
            if party in p_pct and actual_pct.get(party, 0.0) >= 2.0:
                errs[party] = p_pct[party] - actual_pct[party]
                mae_errs[party] = abs(errs[party])

        fa_wiki = actual_pct.get("FA_WIKI", actual_pct.get("FA", 0.0))
        fa_fv_wiki = actual_pct.get("FA_FV_WIKI", fa_wiki + actual_pct.get("COMPROMIS_FV", 0.0))
        if "FA" in p_pct:
            err_fa = p_pct["FA"] - fa_wiki
            errs["FA"] = err_fa
            errs["LEFT"] = err_fa
            mae_errs["FA"] = abs(err_fa)
        elif "FA_FV" in p_pct and fa_fv_wiki > 0.0:
            err_fafv = p_pct["FA_FV"] - fa_fv_wiki
            err_fa_scaled = err_fafv * (fa_wiki / fa_fv_wiki)
            errs["FA"] = err_fa_scaled
            errs["LEFT"] = err_fa_scaled
            mae_errs["FA_FV"] = abs(err_fafv)

        # Record signed biases for Podemos and SALF without skewing >=2% major-bloc MAE denominator
        if "PODEMOS" in p_pct:
            errs["PODEMOS"] = p_pct["PODEMOS"] - actual_pct.get("PODEMOS", 0.0)
        if "SALF" in p_pct:
            errs["SALF"] = p_pct["SALF"] - actual_pct.get("SALF", 0.0)
        return errs, mae_errs

    for party in ("PP", "PSOE", "VOX", "CS"):
        if party in p_pct and max(actual_pct.get(party, 0.0), p_pct[party]) >= 2.0:
            errs[party] = p_pct[party] - actual_pct[party]

    if election_id == "2023-07" and "SUMAR" in p_pct:
        errs["LEFT"] = p_pct["SUMAR"] - actual_pct.get("LEFT", 0.0)
    elif election_id in {"2016-06", "2019-04", "2019-11"} and "UP" in p_pct:
        errs["LEFT"] = p_pct["UP"] - actual_pct.get("LEFT", 0.0)
    elif election_id == "2015-12" and "PODEMOS" in p_pct:
        if "IU" in p_pct:
            errs["LEFT"] = (p_pct["PODEMOS"] + p_pct["IU"]) - actual_pct.get("LEFT", 0.0)
        else:
            errs["PODEMOS"] = p_pct["PODEMOS"] - actual_pct.get("PODEMOS", 0.0)

    abs_errs = {k: abs(v) for k, v in errs.items()}
    return errs, abs_errs


_MAX_OVERLAP_FIELDWORK_DAYS: Final[int] = 60
_MAX_CUMULATIVE_FIELDWORK_DAYS: Final[int] = 120


def _is_programmatic_anchor(
    poll: PollRecord | RegionalPollRecord,
    anchor_poll: PollRecord | None = None,
) -> bool:
    if anchor_poll is not None and poll is anchor_poll:
        return True
    return bool(getattr(poll, "_is_programmatic_baseline_anchor", False))


def _score_overlap_bucket(
    polls: Sequence[PollRecord | RegionalPollRecord],
    target_idxs: Sequence[int],
    source_idxs: Sequence[int],
    max_lookback: int,
    penalties: np.ndarray,
) -> None:
    """Compute bounded-window overlap discounts using interval-keyed deduplication."""
    if not target_idxs or not source_idxs:
        return

    span_counts: dict[tuple[int, int], int] = defaultdict(int)
    media_span_counts: dict[str, dict[tuple[int, int], int]] = defaultdict(
        lambda: defaultdict(int)
    )
    for j in source_idxs:
        pj = polls[j]
        key = (pj.fieldwork_start.toordinal(), pj.fieldwork_end.toordinal())
        span_counts[key] += 1
        mj = (pj.media or "").strip().lower()
        media_span_counts[mj][key] += 1

    uniq_spans = [
        (s, e, max(1, e - s + 1), cnt) for (s, e), cnt in sorted(span_counts.items())
    ]
    uniq_starts = [item[0] for item in uniq_spans]

    media_sorted: dict[str, tuple[list[tuple[int, int, int, int]], list[int]]] = {}
    for media_k, sc_map in media_span_counts.items():
        m_items = [(s, e, max(1, e - s + 1), cnt) for (s, e), cnt in sorted(sc_map.items())]
        media_sorted[media_k] = (m_items, [item[0] for item in m_items])

    base_cache: dict[tuple[int, int], float] = {}
    full_cache: dict[tuple[int, int, str], float] = {}

    for i in target_idxs:
        pi = polls[i]
        si = pi.fieldwork_start.toordinal()
        ei = pi.fieldwork_end.toordinal()
        mi = (pi.media or "").strip().lower()
        cache_key = (si, ei, mi)
        cached_denom = full_cache.get(cache_key)
        if cached_denom is not None:
            penalties[i] = 1.0 / max(1.0, cached_denom)
            continue

        li = max(1, ei - si + 1)
        span_key = (si, ei)
        base_denom = base_cache.get(span_key)
        if base_denom is None:
            lo = bisect_left(uniq_starts, si - max_lookback)
            hi = bisect_right(uniq_starts, ei)
            acc = 0.0
            for sj, ej, lj, cnt in uniq_spans[lo:hi]:
                ov = min(ei, ej) - max(si, sj) + 1
                if ov > 0:
                    acc += cnt * (ov / float(max(li, lj)))
            base_denom = acc
            base_cache[span_key] = base_denom

        denom = base_denom
        m_entry = media_sorted.get(mi)
        if m_entry is not None:
            m_items, m_starts = m_entry
            m_lo = bisect_left(m_starts, si - max_lookback)
            m_hi = bisect_right(m_starts, ei)
            for sj, ej, lj, cnt in m_items[m_lo:m_hi]:
                ov = min(ei, ej) - max(si, sj) + 1
                if ov <= 0:
                    continue
                if (si >= sj and ei <= ej) or (sj >= si and ej <= ei) or (ei == ej):
                    denom += cnt * (ov / float(min(li, lj)) - ov / float(max(li, lj)))

        full_cache[cache_key] = denom
        penalties[i] = 1.0 / max(1.0, denom)


def compute_wave_overlap_penalties(
    polls: Sequence[PollRecord | RegionalPollRecord],
    *,
    anchor_poll: PollRecord | None = None,
) -> np.ndarray:
    """Compute within-pollster fieldwork overlap discount ``u_i = 1 / sum_j overlap(i, j)``.

    Nested flash/cumulative windows sharing ``(pollster, media)`` (either contained
    inside the other or ending on the same ``fieldwork_end``) use ``ov / min(len_i, len_j)``
    while non-nested rolling tracker windows use ``ov / max(len_i, len_j)``.

    Abnormally wide fieldwork windows (> 60 days) cannot penalize normal polls (<= 60 days),
    and extreme windows (> 120 days) are isolated from legitimate cumulative trackers so
    wide-span rows cannot censor a polling house's weight or cause quadratic blowup.
    """
    n = len(polls)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    by_pollster: dict[str, list[int]] = defaultdict(list)
    for idx, p in enumerate(polls):
        if _is_programmatic_anchor(p, anchor_poll):
            continue
        by_pollster[p.pollster].append(idx)

    penalties = np.ones(n, dtype=np.float64)
    for idxs in by_pollster.values():
        if len(idxs) <= 1:
            continue
        normal_idxs: list[int] = []
        cumul_idxs: list[int] = []
        wide_idxs: list[int] = []
        for idx in idxs:
            span = max(1, (polls[idx].fieldwork_end - polls[idx].fieldwork_start).days + 1)
            if span <= _MAX_OVERLAP_FIELDWORK_DAYS:
                normal_idxs.append(idx)
            elif span <= _MAX_CUMULATIVE_FIELDWORK_DAYS:
                cumul_idxs.append(idx)
            else:
                wide_idxs.append(idx)

        if len(normal_idxs) > 1:
            _score_overlap_bucket(
                polls,
                normal_idxs,
                normal_idxs,
                _MAX_OVERLAP_FIELDWORK_DAYS,
                penalties,
            )
        if cumul_idxs:
            _score_overlap_bucket(
                polls,
                cumul_idxs,
                [*normal_idxs, *cumul_idxs],
                _MAX_CUMULATIVE_FIELDWORK_DAYS,
                penalties,
            )
        if len(wide_idxs) > 1:
            inv_wide = 1.0 / float(len(wide_idxs))
            for idx in wide_idxs:
                penalties[idx] = inv_wide
    return penalties


def _overlap_weights_same_pollster(polls: Sequence[PollRecord]) -> list[float]:
    return [float(x) for x in compute_wave_overlap_penalties(polls)]


def _estimate_contemporaneous_consensus_2026(
    polls: Sequence[PollRecord],
    reference_pollsters: set[str],
    parties: Sequence[str],
) -> tuple[list[date], dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Build global and leave-one-pollster-out smoothed non-CIS reference trajectories."""
    ref_polls = [
        p
        for p in polls
        if not p.is_cis
        and p.pollster in reference_pollsters
        and p.fieldwork_end >= date(2026, 8, 1)
    ]
    if len(ref_polls) < 5:
        ref_polls = [
            p
            for p in polls
            if not p.is_cis and not is_partisan_internal_pollster(p.pollster)
        ]
    if not ref_polls:
        return [], {}, {}

    ov_w = compute_wave_overlap_penalties(ref_polls)

    unique_dates = sorted({p.midpoint_date for p in polls})
    traj: dict[str, np.ndarray] = {p: np.full(len(unique_dates), np.nan) for p in parties}
    ref_pollster_names = sorted({p.pollster for p in ref_polls})
    loo_traj: dict[str, dict[str, np.ndarray]] = {
        pol: {p: np.full(len(unique_dates), np.nan) for p in parties}
        for pol in ref_pollster_names
    }

    mid_days = np.array([p.midpoint_date.toordinal() for p in ref_polls], dtype=np.float64)
    n_w = np.array(
        [math.sqrt(max(100, min(p.sample_size or 1000, 4000)) / 1000.0) for p in ref_polls],
        dtype=np.float64,
    )

    fa_sum = 0.0
    fv_sum = 0.0
    for p in ref_polls:
        if "FA" in p.party_shares and "COMPROMIS_FV" in p.party_shares:
            fa_sum += p.party_shares["FA"]
            fv_sum += p.party_shares["COMPROMIS_FV"]
    fa_split = fa_sum / (fa_sum + fv_sum) if (fa_sum + fv_sum) > 0 else 0.83

    order = np.argsort(mid_days, kind="mergesort")
    sorted_mid = mid_days[order]
    sorted_base_w = (ov_w * n_w)[order]
    pol_to_idx = {pol: idx for idx, pol in enumerate(ref_pollster_names)}
    n_h = len(ref_pollster_names)
    sorted_pol_ids = np.array(
        [pol_to_idx[ref_polls[int(i)].pollster] for i in order], dtype=np.intp
    )
    sorted_polls = [ref_polls[int(i)] for i in order]
    n_sorted = len(sorted_polls)

    # Gaussian cutoff where max_weight (<= 2.0) * exp(-0.5 * (dt / 12.0)^2) < 1e-6
    window_days = 66.0

    for party in parties:
        y_vals = np.full(n_sorted, np.nan, dtype=np.float64)
        w_mult = np.ones(n_sorted, dtype=np.float64)
        for pi, p in enumerate(sorted_polls):
            if party in p.party_shares:
                y_vals[pi] = p.party_shares[party] * 100.0
            elif party == "FA" and "FA_FV" in p.party_shares:
                y_vals[pi] = p.party_shares["FA_FV"] * 100.0 * fa_split
                w_mult[pi] = 0.7
        obs = ~np.isnan(y_vals)
        if not np.any(obs):
            continue
        m_days = sorted_mid[obs]
        bw = (sorted_base_w * w_mult)[obs]
        yv = y_vals[obs]
        p_ids = sorted_pol_ids[obs]
        for di, d in enumerate(unique_dates):
            d_ord = float(d.toordinal())
            lo = int(np.searchsorted(m_days, d_ord - window_days, side="left"))
            hi = int(np.searchsorted(m_days, d_ord + window_days, side="right"))
            if lo >= hi:
                continue
            sub_dt = np.abs(m_days[lo:hi] - d_ord)
            sub_k = np.exp(-0.5 * (sub_dt / 12.0) ** 2) * bw[lo:hi]
            valid = sub_k >= 1e-6
            if not np.any(valid):
                continue
            vk = sub_k[valid]
            vy = yv[lo:hi][valid]
            vp = p_ids[lo:hi][valid]
            vky = vk * vy
            tot_den = float(vk.sum())
            tot_num = float(vky.sum())
            if tot_den <= 0.0:
                continue
            global_val = tot_num / tot_den
            traj[party][di] = global_val

            pol_cnt = np.bincount(vp, minlength=n_h)
            pol_den = np.bincount(vp, weights=vk, minlength=n_h)
            pol_num = np.bincount(vp, weights=vky, minlength=n_h)
            tot_cnt = int(vp.size)
            loo_den = tot_den - pol_den
            loo_num = tot_num - pol_num
            for h_idx, pol in enumerate(ref_pollster_names):
                if int(pol_cnt[h_idx]) < tot_cnt and float(loo_den[h_idx]) > 1e-12:
                    loo_traj[pol][party][di] = float(loo_num[h_idx] / loo_den[h_idx])
                else:
                    loo_traj[pol][party][di] = global_val
    return unique_dates, traj, loo_traj


def _nearest_consensus_value(
    target_date: date,
    dates_grid: Sequence[date],
    vals: np.ndarray | None,
) -> float | None:
    if vals is None or not dates_grid:
        return None
    pos = bisect_left(dates_grid, target_date)
    if pos <= 0:
        idx = 0
    elif pos >= len(dates_grid):
        idx = len(dates_grid) - 1
    else:
        d_lo = abs((dates_grid[pos - 1] - target_date).days)
        d_hi = abs((dates_grid[pos] - target_date).days)
        idx = pos - 1 if d_lo <= d_hi else pos
    val = float(vals[idx])
    return None if math.isnan(val) else val


def _extract_2026_poll_pct(
    poll: PollRecord,
    party: str,
    fa_split: float = 0.83,
) -> float | None:
    if party in poll.party_shares:
        return poll.party_shares[party] * 100.0
    if party == "FA" and "FA_FV" in poll.party_shares:
        return poll.party_shares["FA_FV"] * 100.0 * fa_split
    return None


_BENCHMARK_NON_POLLSTER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\belections?\b|\breferendum\b|\bexit poll\b)", re.IGNORECASE
)
_PARTISAN_INTERNAL_POLLSTERS: Final[frozenset[str]] = frozenset(
    {"PP", "PSOE", "Vox", "VOX", "Sumar", "Podemos", "Cs", "ERC"}
)
_PARTISAN_INTERNAL_KEYS: Final[frozenset[str]] = frozenset(
    k.lower() for k in _PARTISAN_INTERNAL_POLLSTERS
)


def is_partisan_internal_pollster(pollster: str) -> bool:
    """Case-insensitive check for internal party tracking pollsters."""
    return pollster.strip().lower() in _PARTISAN_INTERNAL_KEYS


def is_benchmark_or_excluded_pollster(pollster: str) -> bool:
    """Return True for election benchmark summary rows embedded in Wikipedia tables."""
    return bool(_BENCHMARK_NON_POLLSTER_RE.search(pollster.strip()))


def compute_pollster_ratings(  # noqa: C901 — multi-cycle pollster accuracy/bias pipeline
    *,
    historical_polls: Sequence[PollRecord] | None = None,
    polls_2026: Sequence[PollRecord] | None = None,
    elections_dir: Path | None = None,
    polls_dir: Path | None = None,
    hyperparams: ModelHyperparameters = DEFAULT_HYPERPARAMETERS,
    exclude_election_ids: Sequence[str] | None = None,
    as_of: date | None = None,
    window_days: int = 21,
) -> list[PollsterRatingRecord]:
    """Compute historical accuracy, empirical-Bayes grades, herding, and house effects.

    ``shrunk_mae`` and all ``delta_*`` house-effect offsets are expressed in
    **percentage points** (``0.0..100.0`` scale) matching ``PollsterRatingRecord``.
    When ``2026-11`` results are included (post-election / tracker mode), recency
    weights give ``2026-11`` the dominant share (~65% for 6-cycle firms) and
    signed absolute biases vs. election outcomes are preserved without zero-sum
    centering away industry-wide systematic errors.
    """
    polls_root = polls_dir or get_polls_dir()
    elec_root = elections_dir or get_elections_dir()

    if historical_polls is None:
        hist_path = polls_root / "national_2015_2023.csv"
        hist_list = load_national_polls(hist_path) if hist_path.is_file() else []
    else:
        hist_list = list(historical_polls)

    if polls_2026 is None:
        p26_path = polls_root / "national_2026.csv"
        p26_list = load_national_polls(p26_path) if p26_path.is_file() else []
    else:
        p26_list = list(polls_2026)

    p26_list = [p for p in p26_list if not is_benchmark_or_excluded_pollster(p.pollster)]
    if as_of is not None:
        p26_list = [
            p
            for p in p26_list
            if p.fieldwork_end <= as_of and (p.pub_date is None or p.pub_date <= as_of)
        ]

    excluded_set = set(exclude_election_ids or ())
    eval_elections = [
        eid
        for eid, edate in HISTORICAL_ELECTION_DATES.items()
        if eid not in excluded_set and (as_of is None or edate <= as_of)
    ]

    # Per-pollster per-election MAE, evaluated poll counts & signed bias
    per_pol_el_mae: dict[str, dict[str, float]] = defaultdict(dict)
    per_pol_el_npolls: dict[str, dict[str, int]] = defaultdict(dict)
    per_pol_el_bias: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    all_pollsters: set[str] = {p.pollster for p in p26_list}
    evaluated_truth_elections: list[str] = []

    for eid in eval_elections:
        edate = HISTORICAL_ELECTION_DATES[eid]
        try:
            actual_pct = _compute_actual_national_pct(eid, elec_root)
        except FileNotFoundError:
            actual_pct = {}
        if not actual_pct:
            continue
        evaluated_truth_elections.append(eid)
        source_polls = p26_list if eid == "2026-11" else hist_list
        late_by_pol: dict[str, list[PollRecord]] = defaultdict(list)
        ext_by_pol: dict[str, list[PollRecord]] = defaultdict(list)
        for p in source_polls:
            if p.election_id != eid or is_benchmark_or_excluded_pollster(p.pollster):
                continue
            days_before = (edate - p.fieldwork_end).days
            if 0 <= days_before <= window_days:
                late_by_pol[p.pollster].append(p)
                all_pollsters.add(p.pollster)
            elif window_days < days_before <= 45:
                ext_by_pol[p.pollster].append(p)
                all_pollsters.add(p.pollster)

        for pol in set(late_by_pol) | set(ext_by_pol):
            plist = late_by_pol[pol] or ext_by_pol[pol]
            plist.sort(key=lambda x: x.fieldwork_end)
            ov_ws = compute_wave_overlap_penalties(plist)
            mae_num = 0.0
            mae_den = 0.0
            eval_poll_cnt = 0
            bias_num: dict[str, float] = defaultdict(float)
            bias_den: dict[str, float] = defaultdict(float)
            for idx, poll in enumerate(plist):
                days_before = max(0, (edate - poll.fieldwork_end).days)
                rec_w = math.exp(-days_before / 8.0) * float(ov_ws[idx])
                signed_errs, abs_errs = _extract_historical_bloc_pcts(poll, eid, actual_pct)
                if not abs_errs:
                    continue
                eval_poll_cnt += 1
                row_mae = sum(abs_errs.values()) / len(abs_errs)
                mae_num += rec_w * row_mae
                mae_den += rec_w
                for k, v in signed_errs.items():
                    bias_num[k] += rec_w * v
                    bias_den[k] += rec_w
            if mae_den > 0.0:
                per_pol_el_mae[pol][eid] = mae_num / mae_den
                per_pol_el_npolls[pol][eid] = eval_poll_cnt
                for k, num in bias_num.items():
                    if bias_den[k] > 0.0:
                        per_pol_el_bias[pol][eid][k] = num / bias_den[k]

    has_2026_truth = "2026-11" in evaluated_truth_elections and any(
        "2026-11" in per_pol_el_mae.get(p, {}) for p in all_pollsters
    )
    if evaluated_truth_elections and has_2026_truth:
        raw_w_sum = sum(
            ELECTION_CALIBRATION_WEIGHTS.get(e, 0.15) for e in evaluated_truth_elections
        )
        w_scale = (len(evaluated_truth_elections) / raw_w_sum) if raw_w_sum > 0 else 1.0
        elec_weights = {
            e: ELECTION_CALIBRATION_WEIGHTS.get(e, 0.15) * w_scale
            for e in evaluated_truth_elections
        }
    else:
        elec_weights = {e: 1.0 for e in evaluated_truth_elections}

    # Compute recency-weighted shrunk MAE & signed biases per pollster
    shrunk_mae_map: dict[str, float] = {}
    n_elec_map: dict[str, int] = {}
    eff_n_elec_map: dict[str, float] = {}
    hist_bias_map: dict[str, dict[str, float]] = {}
    for pol in sorted(all_pollsters):
        el_maes = per_pol_el_mae.get(pol, {})
        el_npolls = per_pol_el_npolls.get(pol, {})
        n_el = len(el_maes)
        n_elec_map[pol] = n_el
        poll_depth = {
            e: min(1.0, 0.20 + 0.25 * max(1, el_npolls.get(e, 1))) for e in el_maes
        }
        w_mae_sum = 0.0
        v_mae_sum = 0.0
        depth_sum = 0.0
        for e, v in el_maes.items():
            d_e = poll_depth[e]
            we = elec_weights.get(e, 1.0) * d_e
            v_mae_sum += we * v
            w_mae_sum += we
            depth_sum += d_e

        # Prevent single-election weights >1 from inflating Empirical Bayes sample size
        eb_n_el = min(w_mae_sum, depth_sum * (1.15 if n_el >= 2 else 1.0))
        eff_n_elec_map[pol] = eb_n_el
        emp_mae = (v_mae_sum / w_mae_sum) if w_mae_sum > 0.0 else hyperparams.prior_mae_anchor
        tau_r = hyperparams.eb_rating_tau
        shrunk_mae_map[pol] = (
            eb_n_el * emp_mae + tau_r * hyperparams.prior_mae_anchor
        ) / (eb_n_el + tau_r)

        hb: dict[str, float] = {}
        tau_h = 0.65 if has_2026_truth else hyperparams.eb_house_tau
        for key in ("PP", "PSOE", "VOX", "LEFT", "FA", "PODEMOS"):
            w_sum = 0.0
            v_sum = 0.0
            depth_cap_sum = 0.0
            n_el_key = 0
            for e in el_maes:
                bias_e = per_pol_el_bias[pol][e]
                lookup_k = "LEFT" if key == "FA" and e != "2026-11" else key
                if lookup_k in bias_e:
                    d_e = poll_depth[e]
                    we = elec_weights.get(e, 1.0) * d_e
                    v_sum += we * bias_e[lookup_k]
                    w_sum += we
                    depth_cap_sum += d_e
                    n_el_key += 1
            if w_sum > 0.0:
                raw_bias = v_sum / w_sum
                eff_w_bias = min(w_sum, depth_cap_sum * (1.15 if n_el_key >= 2 else 1.0))
                hb[key] = raw_bias * (eff_w_bias / (eff_w_bias + tau_h))
            else:
                hb[key] = 0.0
        hist_bias_map[pol] = hb

    # Reference pollsters (multi-election non-partisan, non-CIS houses)
    tracked_2026_parties = ("PP", "PSOE", "VOX", "FA", "PODEMOS")
    ref_pollsters = {
        pol
        for pol, mae in shrunk_mae_map.items()
        if pol != "CIS"
        and not is_partisan_internal_pollster(pol)
        and n_elec_map.get(pol, 0) >= 2
        and mae <= 2.10
    }
    if not ref_pollsters:
        ref_pollsters = {
            pol
            for pol in all_pollsters
            if pol != "CIS" and not is_partisan_internal_pollster(pol)
        }

    has_2026 = bool(p26_list)
    if has_2026:
        fa_n, fv_n = 0.0, 0.0
        for p in p26_list:
            if not p.is_cis and "FA" in p.party_shares and "COMPROMIS_FV" in p.party_shares:
                fa_n += p.party_shares["FA"]
                fv_n += p.party_shares["COMPROMIS_FV"]
        fa_split_2026 = fa_n / (fa_n + fv_n) if (fa_n + fv_n) > 0 else 0.83
        dates_grid, cons_traj, loo_traj = _estimate_contemporaneous_consensus_2026(
            p26_list, ref_pollsters, tracked_2026_parties
        )
    else:
        fa_split_2026 = 0.83
        dates_grid, cons_traj, loo_traj = [], {}, {}

    polls_2026_by_pol: dict[str, list[PollRecord]] = defaultdict(list)
    for p in p26_list:
        polls_2026_by_pol[p.pollster].append(p)

    # Contemporaneous 2026 deviations (used when 2026-11 truth is withheld) + herding checks
    contemp_resids: dict[str, dict[str, float]] = {}
    herding_ratios: dict[str, float] = {}
    herding_penalties: dict[str, float] = {}
    n_polls_2026_map: dict[str, int] = {}

    for pol in sorted(all_pollsters):
        plist_26 = sorted(polls_2026_by_pol.get(pol, []), key=lambda x: x.fieldwork_end)
        n_polls_2026_map[pol] = len(plist_26)
        cons_for_pol = loo_traj.get(pol, cons_traj)

        resids_pol: dict[str, float] = {}
        if not has_2026_truth and has_2026 and plist_26 and dates_grid:
            max_26 = max(p.fieldwork_end for p in p26_list)
            ov_ws = compute_wave_overlap_penalties(plist_26)
            for party in tracked_2026_parties:
                num = 0.0
                den = 0.0
                for idx, p in enumerate(plist_26):
                    pv = _extract_2026_poll_pct(p, party, fa_split=fa_split_2026)
                    cv = _nearest_consensus_value(
                        p.midpoint_date, dates_grid, cons_for_pol.get(party)
                    )
                    if pv is None or cv is None:
                        continue
                    age_days = max(0, (max_26 - p.fieldwork_end).days)
                    rw = math.exp(-age_days / 21.0) * float(ov_ws[idx])
                    num += rw * (pv - cv)
                    den += rw
                if den > 0.0:
                    resids_pol[party] = num / (den + 0.15)
        contemp_resids[pol] = resids_pol

        indep_waves: list[PollRecord] = []
        for p in plist_26:
            if p.sample_size is not None and p.sample_size < 100:
                continue
            if not indep_waves or (p.fieldwork_end - indep_waves[-1].fieldwork_end).days >= 4:
                indep_waves.append(p)

        h_ratio = 1.0
        if has_2026 and len(indep_waves) >= 4 and dates_grid:
            ratios: list[float] = []
            for party in ("PP", "PSOE", "VOX"):
                devs = []
                srs_vars = []
                for p in indep_waves:
                    pv = _extract_2026_poll_pct(p, party)
                    cv = _nearest_consensus_value(
                        p.midpoint_date, dates_grid, cons_for_pol.get(party)
                    )
                    if pv is None or cv is None:
                        continue
                    devs.append(pv - cv)
                    prob = max(0.02, min(0.98, cv / 100.0))
                    n_eff = float(max(100, min(p.sample_size or 1000, 4000)))
                    srs_vars.append((prob * (1.0 - prob) / n_eff) * 10000.0)
                if len(devs) >= 4:
                    mean_d = sum(devs) / len(devs)
                    obs_sd = math.sqrt(sum((d - mean_d) ** 2 for d in devs) / (len(devs) - 1))
                    exp_sd = math.sqrt(sum(srs_vars) / len(srs_vars))
                    if exp_sd > 1e-6:
                        ratios.append(obs_sd / exp_sd)
            if ratios:
                h_ratio = float(sum(ratios) / len(ratios))
        herding_ratios[pol] = h_ratio
        if len(indep_waves) >= 4 and h_ratio < hyperparams.herding_ratio_threshold:
            pen = max(0.35, min(1.0, h_ratio / hyperparams.herding_ratio_threshold))
        else:
            pen = 1.0
        herding_penalties[pol] = pen

    raw_deltas: dict[str, dict[str, float]] = {}
    if has_2026_truth:
        # Preserve signed absolute errors anchored on 29-N (no zero-sum erasure of industry bias)
        for pol in sorted(all_pollsters):
            hb = hist_bias_map[pol]
            raw_deltas[pol] = {
                party: hb.get(party, 0.0) for party in tracked_2026_parties
            }
    else:
        # Pre-29-N / LOOCV mode: blend 2015-2023 historical bias with contemporaneous 2026 consensus
        for pol in sorted(all_pollsters):
            hb = hist_bias_map[pol]
            cr = contemp_resids[pol]
            d_map: dict[str, float] = {}
            for party in tracked_2026_parties:
                hist_key = "LEFT" if party == "FA" else party
                h_val = hb.get(hist_key, hb.get("LEFT", 0.0) if party == "PODEMOS" else 0.0)
                c_val = cr.get(party)
                if c_val is not None:
                    d_map[party] = 0.20 * h_val + 0.80 * c_val if n_elec_map[pol] > 0 else c_val
                else:
                    d_map[party] = h_val
            raw_deltas[pol] = d_map

        active_ref = [p for p in ref_pollsters if p in raw_deltas]
        if active_ref:
            for party in tracked_2026_parties:
                ref_mean = sum(raw_deltas[p][party] for p in active_ref) / len(active_ref)
                for pol in raw_deltas:
                    raw_deltas[pol][party] -= ref_mean

    records: list[PollsterRatingRecord] = []
    for pol in sorted(all_pollsters):
        s_mae = shrunk_mae_map[pol]
        n_el = n_elec_map[pol]
        n_26 = n_polls_2026_map[pol]
        deltas = raw_deltas[pol]
        max_bias_abs = max(abs(deltas["PP"]), abs(deltas["PSOE"]), abs(deltas["VOX"]))

        eff_mae = s_mae + max(0.0, (max_bias_abs - 2.0) * 0.45)
        if pol == "CIS" or is_partisan_internal_pollster(pol):
            grade = "C"
            eff_mae = max(eff_mae, 2.35)
        elif n_el >= 3 and eff_mae <= 1.66 and max_bias_abs < 2.2:
            grade = "A"
        elif eff_mae > 2.02 or max_bias_abs >= 2.8:
            grade = "C"
        else:
            grade = "B"

        base_g = _GRADE_BASE_WEIGHT[grade]
        mae_scale = (hyperparams.prior_mae_anchor / max(0.9, eff_mae)) ** 1.4
        cis_factor = (
            0.55
            if pol == "CIS"
            else (0.35 if is_partisan_internal_pollster(pol) else 1.0)
        )
        g_weight = round(base_g * mae_scale * cis_factor, 4)

        records.append(
            PollsterRatingRecord(
                pollster=pol,
                n_elections=int(n_el),
                n_polls_2026=int(n_26),
                shrunk_mae=round(float(eff_mae), 4),
                grade=grade,
                grade_weight=float(g_weight),
                herding_ratio=round(float(herding_ratios[pol]), 4),
                herding_penalty=round(float(herding_penalties[pol]), 4),
                delta_PP=round(float(deltas["PP"]), 4),
                delta_PSOE=round(float(deltas["PSOE"]), 4),
                delta_VOX=round(float(deltas["VOX"]), 4),
                delta_FA=round(float(deltas["FA"]), 4),
                delta_PODEMOS=round(float(deltas["PODEMOS"]), 4),
            )
        )

    records.sort(key=lambda r: (r.grade, r.shrunk_mae, -r.n_elections, r.pollster))
    return records


_CSV_FORMULA_PREFIXES: Final[tuple[str, ...]] = ("=", "+", "-", "@", "\t", "\r", "\n")


def _neutralize_csv_cell(value: object) -> object:
    """Prefix string CSV cells starting with spreadsheet formula triggers with a single quote."""
    if not isinstance(value, str) or not value:
        return value
    stripped = value.lstrip(" \t\r\n")
    if value[0] in _CSV_FORMULA_PREFIXES or (stripped and stripped[0] in _CSV_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def save_pollster_ratings(
    records: Sequence[PollsterRatingRecord],
    output_path: Path | None = None,
) -> Path:
    """Write ``PollsterRatingRecord`` rows to CSV (default under outputs/)."""
    import io

    from elecciones.config import atomic_write_bytes_if_changed

    target = output_path or (get_outputs_dir() / "pollster_ratings.csv")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=POLLSTER_RATINGS_COLUMNS)
    writer.writeheader()
    for r in records:
        row = {k: _neutralize_csv_cell(v) for k, v in r.to_dict().items()}
        writer.writerow(row)
    atomic_write_bytes_if_changed(target, buf.getvalue().encode("utf-8"))
    return target


def load_pollster_ratings(csv_path: Path | None = None) -> list[PollsterRatingRecord]:
    """Load validated ``PollsterRatingRecord`` rows from CSV."""
    target = csv_path or (get_outputs_dir() / "pollster_ratings.csv")
    if not target.is_file():
        raise FileNotFoundError(f"Missing pollster ratings CSV: {target}")
    with target.open("r", encoding="utf-8", newline="") as fh:
        return [
            PollsterRatingRecord(
                pollster=str(row["pollster"]).strip(),
                n_elections=int(row["n_elections"]),
                n_polls_2026=int(row["n_polls_2026"]),
                shrunk_mae=float(row["shrunk_mae"]),
                grade=str(row["grade"]).strip(),
                grade_weight=float(row["grade_weight"]),
                herding_ratio=float(row["herding_ratio"]),
                herding_penalty=float(row["herding_penalty"]),
                delta_PP=float(row["delta_PP"]),
                delta_PSOE=float(row["delta_PSOE"]),
                delta_VOX=float(row["delta_VOX"]),
                delta_FA=float(row["delta_FA"]),
                delta_PODEMOS=float(row["delta_PODEMOS"]),
            )
            for row in csv.DictReader(fh)
        ]
