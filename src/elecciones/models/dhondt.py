"""Exact LOREG Art. 163 D'Hondt seat allocator (scalar and vectorized engines).

Implements Spain's Organic Electoral Law (LOREG) Art. 163 rules:
- For the 50 provincial constituencies, lists must obtain at least ``3%`` of
  ``valid_votes`` (sum of party candidacy votes plus blank ballots ``blancos``,
  excluding null ballots) to enter the D'Hondt divisor apportionment.
- For the autonomous cities of Ceuta (``51``) and Melilla (``52``), the single
  seat is awarded by plurality (``0%`` threshold; blank ballots cannot win).
- Quotient ties are resolved per LOREG Art. 163.1.d by awarding the seat to the
  list with greater total votes, and if total votes are also identical, resolving
  the first tie via canonical order (or seeded PRNG *sorteo* in Monte Carlo draws)
  and subsequent ties cyclically ("de forma alternativa").
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from fractions import Fraction
from functools import cmp_to_key
from typing import Any

import numpy as np
import numpy.typing as npt

from elecciones.schemas import (
    AUTONOMOUS_CITY_CPROS,
    AllocationInput,
    AllocationResult,
    LastSeatBattle,
    QuotientEntry,
    RunnerUpGap,
    SchemaValidationError,
    ThresholdExhaustionError,
)


def _validate_threshold(threshold: float) -> float:
    """Validate that electoral threshold is a finite number strictly inside ``[0.0, 1.0)``."""
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise SchemaValidationError(f"threshold must be numeric, got {threshold!r}")
    val = float(threshold)
    if not math.isfinite(val) or val < 0.0 or val >= 1.0:
        raise SchemaValidationError(
            f"threshold must be finite in [0.0, 1.0), got {threshold!r}"
        )
    return val


def _threshold_fraction(eff_thresh: float) -> Fraction:
    """Convert a finite threshold in ``[0.0, 1.0)`` to an exact rational ``Fraction``."""
    val = _validate_threshold(eff_thresh)
    return Fraction(Decimal(str(val)))


def _require_non_negative_int(value: Any, label: str) -> int:
    """Validate and convert an exact non-negative integer value cleanly."""
    if isinstance(value, (bool, np.bool_)):
        raise SchemaValidationError(f"{label} must not be boolean, got {value!r}")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
    elif isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv) or not fv.is_integer():
            raise SchemaValidationError(f"{label} must be a finite integer, got {value!r}")
        iv = int(fv)
    else:
        raise SchemaValidationError(f"{label} must be an integer, got {value!r}")
    if iv < 0:
        raise SchemaValidationError(f"{label} must be >= 0, got {iv}")
    return iv


def _int_quotient_beats(va: int, da: int, ia: int, vb: int, db: int, ib: int) -> bool:
    """Exact cross-multiplied quotient + total-votes + index tie comparison."""
    lhs = va * db
    rhs = vb * da
    if lhs != rhs:
        return lhs > rhs
    if va != vb:
        return va > vb
    return ia < ib


def _safe_int_div_float(num: int, den: int) -> float:
    """Convert exact ratio ``num / den`` to a finite IEEE-754 float (clamped at 1e308)."""
    try:
        return float(num / den)
    except OverflowError:
        return 1e308 if num > 0 else 0.0


def _float_quotient_beats(
    va: float, da: int, ia: int, vb: float, db: int, ib: int
) -> bool:
    """Floating-point quotient + total-votes + index tie comparison."""
    qa = va / float(da)
    qb = vb / float(db)
    if qa != qb:
        return qa > qb
    if va != vb:
        return va > vb
    return ia < ib


def _compute_valid_votes_exact_float(
    party_vals: Sequence[float], blank_val: float
) -> tuple[float, float, list[float], float]:
    """Compute overflow-safe compensated ``valid_votes`` for floating-point inputs.

    Returns ``(valid_votes_actual, scale, scaled_party_vals, scaled_valid)`` where
    ``valid_votes_actual`` is scaled safely without overflowing near ``1e308``.
    """
    max_val = max([blank_val, *party_vals], default=0.0)
    if max_val <= 0.0:
        raise SchemaValidationError("valid_votes must be > 0")
    if max_val > 1e150 or max_val < 1e-150:
        scale = max_val
        s_party = [v / scale for v in party_vals]
        s_blank = blank_val / scale
        s_valid = math.fsum([*s_party, s_blank])
        valid_actual = s_valid * scale if not math.isinf(s_valid * scale) else max_val
        return valid_actual, scale, s_party, s_valid

    valid_exact = math.fsum([*party_vals, blank_val])
    return valid_exact, 1.0, list(party_vals), valid_exact


def _pick_equal_vote_winner_str(
    tied: Sequence[str],
    equal_group: Sequence[str],
    cursors: dict[int | float, int],
    vote_key: int | float,
    sorteo_rng: np.random.Generator | None,
) -> str:
    """Select LOREG Art. 163.1.d winner among identical-vote quotient ties cleanly."""
    if len(tied) == 1:
        return tied[0]
    tied_set = set(tied)
    n_g = len(equal_group)
    if vote_key not in cursors:
        cursors[vote_key] = int(sorteo_rng.integers(n_g)) if sorteo_rng is not None else 0
    cursor = cursors[vote_key]
    for offset in range(n_g):
        pos = (cursor + offset) % n_g
        cand = equal_group[pos]
        if cand in tied_set:
            cursors[vote_key] = (pos + 1) % n_g
            return cand
    return tied[0]


def _pick_equal_vote_winner_idx(
    tied_indices: Sequence[int],
    equal_group: Sequence[int],
    cursors: dict[int | float, int],
    vote_key: int | float,
    sorteo_rng: np.random.Generator | None,
) -> int:
    """Index-based LOREG Art. 163.1.d identical-vote cyclic/sorteo tie selector."""
    if len(tied_indices) == 1:
        return tied_indices[0]
    tied_set = set(tied_indices)
    n_g = len(equal_group)
    if vote_key not in cursors:
        cursors[vote_key] = int(sorteo_rng.integers(n_g)) if sorteo_rng is not None else 0
    cursor = cursors[vote_key]
    for offset in range(n_g):
        pos = (cursor + offset) % n_g
        cand = equal_group[pos]
        if cand in tied_set:
            cursors[vote_key] = (pos + 1) % n_g
            return cand
    return tied_indices[0]


def _min_int_threshold_votes(valid_int: int, eff_thresh: float, *, is_city: bool) -> int:
    """Minimum integer vote total needed to meet effective threshold."""
    if is_city or eff_thresh == 0.0:
        return 1
    tf = _threshold_fraction(eff_thresh)
    if tf.numerator == 0:
        return 1
    return max(1, (tf.numerator * valid_int + tf.denominator - 1) // tf.denominator)


def _compute_runner_up_gaps_int(
    party_list: Sequence[str],
    v_map_int: Mapping[str, int],
    alloc: Mapping[str, int],
    idx_of: Mapping[str, int],
    last_holder: str,
    valid_int: int,
    *,
    is_city: bool,
    eff_thresh: float,
) -> tuple[RunnerUpGap, ...]:
    """Compute exact vote gaps vs ``last_holder`` under fixed ``valid_votes`` in integer mode."""
    holder_v = v_map_int[last_holder]
    holder_d = 1 if is_city else alloc[last_holder]
    min_thresh_num = _min_int_threshold_votes(valid_int, eff_thresh, is_city=is_city)
    runners: list[RunnerUpGap] = []

    for p in party_list:
        if p == last_holder:
            continue
        vp = v_map_int[p]
        if vp <= 0 and len(party_list) > 10:
            continue
        next_d = 1 if is_city else (alloc[p] + 1)
        lhs = (holder_v * next_d) // holder_d
        rem = (holder_v * next_d) % holder_d
        loses_tie = lhs < holder_v or (lhs == holder_v and idx_of[p] > idx_of[last_holder])
        req_q = lhs + (1 if (rem > 0 or loses_tie) else 0)
        req_v = max(min_thresh_num, req_q)
        gap_abs = max(0, req_v - vp)
        gap_pp = round(_safe_int_div_float(100 * gap_abs, valid_int), 6)
        runners.append(RunnerUpGap(party=p, vote_gap_pp=gap_pp, vote_gap_abs=gap_abs))

    runners.sort(key=lambda r: (r.vote_gap_abs, r.vote_gap_pp, r.party))
    return tuple(runners[:3])


def _compute_runner_up_gaps_float(
    party_list: Sequence[str],
    v_map_f: Mapping[str, float],
    raw_map_f: Mapping[str, float],
    alloc: Mapping[str, int],
    idx_of: Mapping[str, int],
    last_holder: str,
    valid_actual: float,
    scaled_valid: float,
    scale: float,
    cutoff_scaled: float,
    *,
    is_city: bool,
    eff_thresh: float,
) -> tuple[RunnerUpGap, ...]:
    """Compute vote/share gaps vs ``last_holder`` under fixed ``valid_votes`` in float mode."""
    runners_f: list[RunnerUpGap] = []
    thresh_scaled = 0.0 if is_city else eff_thresh * scaled_valid
    holder_v_s = v_map_f[last_holder]
    holder_raw = raw_map_f[last_holder]
    holder_d = 1 if is_city else alloc[last_holder]
    holder_raw_q = holder_raw / float(holder_d)

    for p in party_list:
        if p == last_holder:
            continue
        vp_s = v_map_f[p]
        if vp_s <= 0.0 and len(party_list) > 10:
            continue
        next_d = 1 if is_city else (alloc[p] + 1)
        req_q_s = float(next_d) * cutoff_scaled
        loses_tie = req_q_s < holder_v_s or (
            req_q_s == holder_v_s and idx_of[p] > idx_of[last_holder]
        )
        if loses_tie and req_q_s > 0.0:
            req_q_s = math.nextafter(req_q_s, math.inf)
        req_s = max(thresh_scaled, req_q_s)
        gap_s = max(0.0, req_s - vp_s)
        gap_pp = round(100.0 * gap_s / scaled_valid, 6)
        if valid_actual > 10.0:
            req_raw = max(eff_thresh * valid_actual, float(next_d) * holder_raw_q)
            if req_raw <= holder_raw and (req_raw < holder_raw or idx_of[p] > idx_of[last_holder]):
                req_abs = math.floor(req_raw) + 1
            else:
                req_abs = math.ceil(req_raw)
            gap_abs = max(0, req_abs - round(raw_map_f[p]))
            if req_raw > raw_map_f[p] and gap_abs == 0:
                gap_abs = 1
        else:
            gap_abs = 0
        runners_f.append(RunnerUpGap(party=p, vote_gap_pp=gap_pp, vote_gap_abs=gap_abs))

    runners_f.sort(key=lambda r: (r.vote_gap_pp, r.vote_gap_abs, r.party))
    return tuple(runners_f[:3])


def _allocate_int_loreg(
    inp: AllocationInput,
    party_list: Sequence[str],
    eff_thresh: float,
    *,
    raise_on_exhaustion: bool,
    include_quotients: bool,
    sorteo_rng: np.random.Generator | None,
) -> AllocationResult:
    """Exact arbitrary-precision integer LOREG Art. 163 allocation."""
    m_seats = inp.seats
    is_city = inp.is_autonomous_city
    alloc: dict[str, int] = dict.fromkeys(party_list, 0)
    v_map_int: dict[str, int] = {p: int(inp.party_votes[p]) for p in party_list}
    valid_int = int(inp.blank_votes) + sum(v_map_int.values())
    if valid_int <= 0:
        raise SchemaValidationError("valid_votes must be > 0")

    if is_city or eff_thresh == 0.0:
        eligible = [p for p in party_list if v_map_int[p] > 0]
    else:
        tf = _threshold_fraction(eff_thresh)
        t_num, t_den = tf.numerator, tf.denominator
        eligible = [
            p
            for p in party_list
            if v_map_int[p] > 0 and v_map_int[p] * t_den >= t_num * valid_int
        ]

    if not eligible:
        if raise_on_exhaustion:
            raise ThresholdExhaustionError(
                f"No lists meet threshold={eff_thresh} over valid_votes={valid_int}"
            )
        return AllocationResult(
            valid_votes=valid_int,
            eligible_parties=(),
            seats=alloc,
            cutoff_quotient=None,
            ties_broken=0,
            cpro=inp.cpro,
            quotients={} if include_quotients else None,
            quotient_table=() if include_quotients else None,
            last_seat_battle=None,
        )

    idx_of = {p: i for i, p in enumerate(party_list)}
    ties_broken = 0
    equal_cursors: dict[int | float, int] = {}

    if is_city:
        top_v = max(v_map_int[p] for p in eligible)
        tied_top = [p for p in eligible if v_map_int[p] == top_v]
        if len(tied_top) > 1:
            ties_broken += 1
        winner = _pick_equal_vote_winner_str(tied_top, tied_top, equal_cursors, top_v, sorteo_rng)
        alloc[winner] = m_seats
        cutoff_q = _safe_int_div_float(top_v, 1)
        last_holder = winner
    else:
        cutoff_num = 0
        cutoff_den = 1
        last_holder = eligible[0]
        for _step in range(m_seats):
            best_p = eligible[0]
            best_q_group = [best_p]
            for cand in eligible[1:]:
                v_c = v_map_int[cand]
                d_c = alloc[cand] + 1
                v_b = v_map_int[best_p]
                d_b = alloc[best_p] + 1
                lhs = v_c * d_b
                rhs = v_b * d_c
                if lhs == rhs:
                    best_q_group.append(cand)
                elif lhs > rhs:
                    best_p = cand
                    best_q_group = [cand]
            if len(best_q_group) > 1:
                ties_broken += 1
                max_v = max(v_map_int[p] for p in best_q_group)
                top_v_group = [p for p in best_q_group if v_map_int[p] == max_v]
                if len(top_v_group) > 1:
                    all_same_v = [p for p in eligible if v_map_int[p] == max_v]
                    best_p = _pick_equal_vote_winner_str(
                        top_v_group, all_same_v, equal_cursors, max_v, sorteo_rng
                    )
                else:
                    best_p = top_v_group[0]
            alloc[best_p] += 1
            cutoff_num = v_map_int[best_p]
            cutoff_den = alloc[best_p]
            last_holder = best_p
        cutoff_q = _safe_int_div_float(cutoff_num, cutoff_den)

    quotients_map: dict[str, list[float]] | None = None
    quotient_table: tuple[QuotientEntry, ...] | None = None
    last_battle: LastSeatBattle | None = None
    if include_quotients:
        quotients_map = {
            p: [
                round(_safe_int_div_float(v_map_int[p], d), 6)
                for d in range(1, min(m_seats, alloc[p] + 1) + 1)
            ]
            for p in eligible
        }
        all_entries: list[tuple[int, int, int, str, int, bool]] = []
        if is_city:
            all_entries = [
                (v_map_int[p], 1, idx_of[p], p, 1, p == last_holder) for p in eligible
            ]
        else:
            for p in eligible:
                max_d = min(m_seats, alloc[p] + 1)
                vp = v_map_int[p]
                for d in range(1, max_d + 1):
                    all_entries.append((vp, d, idx_of[p], p, d, d <= alloc[p]))

        def _cmp_int(
            a: tuple[int, int, int, str, int, bool],
            b: tuple[int, int, int, str, int, bool],
        ) -> int:
            return -1 if _int_quotient_beats(a[0], a[1], a[2], b[0], b[1], b[2]) else 1

        all_entries.sort(key=cmp_to_key(_cmp_int))
        top_entries = all_entries[: m_seats + min(len(eligible), 6)]
        quotient_table = tuple(
            QuotientEntry(
                party=p,
                divisor=d,
                quotient=round(_safe_int_div_float(vp, d), 6),
                won=won,
                global_rank=rank,
            )
            for rank, (vp, d, _idx, p, _d2, won) in enumerate(top_entries, start=1)
        )
        runners = _compute_runner_up_gaps_int(
            party_list, v_map_int, alloc, idx_of, last_holder, valid_int,
            is_city=is_city,
            eff_thresh=eff_thresh,
        )
        last_battle = LastSeatBattle(
            holder=last_holder,
            cutoff_quotient=round(cutoff_q, 6),
            runners_up=runners,
        )

    return AllocationResult(
        valid_votes=valid_int,
        eligible_parties=tuple(eligible),
        seats=alloc,
        cutoff_quotient=cutoff_q,
        ties_broken=ties_broken,
        cpro=inp.cpro,
        quotients=quotients_map,
        quotient_table=quotient_table,
        last_seat_battle=last_battle,
    )


def _allocate_float_loreg(
    inp: AllocationInput,
    party_list: Sequence[str],
    eff_thresh: float,
    *,
    raise_on_exhaustion: bool,
    include_quotients: bool,
    sorteo_rng: np.random.Generator | None,
) -> AllocationResult:
    """Overflow-safe IEEE-754 float64 LOREG Art. 163 allocation."""
    m_seats = inp.seats
    is_city = inp.is_autonomous_city
    alloc: dict[str, int] = dict.fromkeys(party_list, 0)
    raw_party_vals = [float(inp.party_votes[p]) for p in party_list]
    raw_blank_val = float(inp.blank_votes)
    valid_actual, scale, scaled_party_vals, scaled_valid = _compute_valid_votes_exact_float(
        raw_party_vals, raw_blank_val
    )
    v_map_f: dict[str, float] = dict(zip(party_list, scaled_party_vals, strict=True))
    raw_map_f: dict[str, float] = dict(zip(party_list, raw_party_vals, strict=True))

    if is_city or eff_thresh == 0.0:
        eligible = [p for p in party_list if v_map_f[p] > 0.0]
    else:
        eligible = [
            p
            for p in party_list
            if v_map_f[p] > 0.0 and (v_map_f[p] / scaled_valid) >= eff_thresh
        ]

    if not eligible:
        if raise_on_exhaustion:
            raise ThresholdExhaustionError(
                f"No lists meet threshold={eff_thresh} over valid_votes={valid_actual}"
            )
        return AllocationResult(
            valid_votes=valid_actual,
            eligible_parties=(),
            seats=alloc,
            cutoff_quotient=None,
            ties_broken=0,
            cpro=inp.cpro,
            quotients={} if include_quotients else None,
            quotient_table=() if include_quotients else None,
            last_seat_battle=None,
        )

    idx_of = {p: i for i, p in enumerate(party_list)}
    ties_broken = 0
    equal_cursors: dict[int | float, int] = {}

    if is_city:
        top_v = max(v_map_f[p] for p in eligible)
        tied_top = [p for p in eligible if v_map_f[p] == top_v]
        if len(tied_top) > 1:
            ties_broken += 1
        winner = _pick_equal_vote_winner_str(tied_top, tied_top, equal_cursors, top_v, sorteo_rng)
        alloc[winner] = m_seats
        cutoff_scaled = top_v
        last_holder = winner
    else:
        cutoff_scaled = 0.0
        last_holder = eligible[0]
        for _step in range(m_seats):
            best_p = eligible[0]
            best_q = v_map_f[best_p] / float(alloc[best_p] + 1)
            tie_group = [best_p]
            for cand in eligible[1:]:
                v_c = v_map_f[cand]
                d_c = alloc[cand] + 1
                q_c = v_c / float(d_c)
                if q_c == best_q:
                    tie_group.append(cand)
                elif q_c > best_q:
                    best_p = cand
                    best_q = q_c
                    tie_group = [cand]
            if len(tie_group) > 1:
                ties_broken += 1
                max_v = max(v_map_f[p] for p in tie_group)
                top_v_group = [p for p in tie_group if v_map_f[p] == max_v]
                if len(top_v_group) > 1:
                    all_same_v = [p for p in eligible if v_map_f[p] == max_v]
                    best_p = _pick_equal_vote_winner_str(
                        top_v_group, all_same_v, equal_cursors, max_v, sorteo_rng
                    )
                else:
                    best_p = top_v_group[0]
            alloc[best_p] += 1
            cutoff_scaled = v_map_f[best_p] / float(alloc[best_p])
            last_holder = best_p

    cutoff_out = raw_map_f[last_holder] / float(alloc[last_holder] if not is_city else 1)

    quotients_map_f: dict[str, list[float]] | None = None
    quotient_table_f: tuple[QuotientEntry, ...] | None = None
    last_battle_f: LastSeatBattle | None = None
    if include_quotients:
        quotients_map_f = {
            p: [
                raw_map_f[p] / float(d)
                for d in range(1, min(m_seats, alloc[p] + 1) + 1)
            ]
            for p in eligible
        }
        all_entries_f: list[tuple[float, float, int, str, int, bool]] = []
        if is_city:
            all_entries_f.extend(
                (v_map_f[p], v_map_f[p], -idx_of[p], p, 1, p == last_holder) for p in eligible
            )
        else:
            for p in eligible:
                max_d = min(m_seats, alloc[p] + 1)
                vp_s = v_map_f[p]
                all_entries_f.extend(
                    (vp_s / float(d), vp_s, -idx_of[p], p, d, d <= alloc[p])
                    for d in range(1, max_d + 1)
                )
        all_entries_f.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        top_entries_f = all_entries_f[: m_seats + min(len(eligible), 6)]
        quotient_table_f = tuple(
            QuotientEntry(
                party=p,
                divisor=d,
                quotient=round(raw_map_f[p] / float(d), 8),
                won=won,
                global_rank=rank,
            )
            for rank, (_q, _vp, _ni, p, d, won) in enumerate(top_entries_f, start=1)
        )
        runners_f = _compute_runner_up_gaps_float(
            party_list,
            v_map_f,
            raw_map_f,
            alloc,
            idx_of,
            last_holder,
            valid_actual,
            scaled_valid,
            scale,
            cutoff_scaled,
            is_city=is_city,
            eff_thresh=eff_thresh,
        )
        last_battle_f = LastSeatBattle(
            holder=last_holder,
            cutoff_quotient=cutoff_out,
            runners_up=runners_f,
        )

    return AllocationResult(
        valid_votes=valid_actual,
        eligible_parties=tuple(eligible),
        seats=alloc,
        cutoff_quotient=cutoff_out,
        ties_broken=ties_broken,
        cpro=inp.cpro,
        quotients=quotients_map_f,
        quotient_table=quotient_table_f,
        last_seat_battle=last_battle_f,
    )


def allocate_dhondt_loreg(
    party_votes: Mapping[str, int | float] | AllocationInput,
    seats: int | None = None,
    blank_votes: int | float = 0,
    is_autonomous_city: bool = False,  # noqa: FBT001, FBT002 — preserved public positional API
    threshold: float | None = None,
    cpro: str | None = None,
    canonical_order: Sequence[str] | None = None,
    raise_on_exhaustion: bool = False,  # noqa: FBT001, FBT002 — preserved public positional API
    include_quotients: bool = True,  # noqa: FBT001, FBT002 — preserved public positional API
    null_votes: int | float = 0,
    *,
    sorteo_rng: np.random.Generator | None = None,
) -> AllocationResult:
    """Allocate seats in a single constituency strictly following LOREG Art. 163.

    Parameters
    ----------
    party_votes:
        Mapping of party identifier -> votes (``int``) or vote shares (``float``),
        or a validated :class:`AllocationInput`.
    seats:
        Constituency magnitude ``M_c`` (required unless ``party_votes`` is
        an ``AllocationInput``).
    blank_votes:
        Blank ballots (or blank vote share in ``[0, 1]``). Included directly in
        ``valid_votes = sum(party_votes) + blank_votes`` when evaluating the
        provincial 3% barrier.
    is_autonomous_city:
        If ``True`` (Ceuta/Melilla), applies ``0%`` threshold plurality rule.
    threshold:
        Optional threshold override in ``[0, 1)``. Defaults to ``0.0`` for
        autonomous cities and ``0.03`` for provinces.
    cpro:
        Optional 2-digit INE constituency code. Codes ``"51"`` and ``"52"``
        automatically enable autonomous-city rules unless overridden.
    canonical_order:
        Optional explicit tie-break fallback list for equal total votes.
    raise_on_exhaustion:
        If ``True``, raises :class:`ThresholdExhaustionError` when positive
        ``valid_votes`` produce zero eligible lists above the barrier.
    include_quotients:
        If ``True``, populates ``quotients``, ``quotient_table``, and
        ``last_seat_battle``.
    null_votes:
        Optional null ballots count (validated non-negative; excluded from
        ``valid_votes`` under LOREG Art. 163).
    sorteo_rng:
        Optional PRNG used for Tie #1 (*sorteo*) among identical-vote lists
        in Monte Carlo simulation draws before cyclic alternation.
    """
    if isinstance(null_votes, bool) or not isinstance(null_votes, (int, float)):
        raise SchemaValidationError("null_votes must be numeric")
    if math.isnan(null_votes) or math.isinf(null_votes) or null_votes < 0:
        raise SchemaValidationError(f"null_votes must be finite and >= 0, got {null_votes}")
    if isinstance(party_votes, AllocationInput):
        inp = party_votes
    else:
        if seats is None:
            raise SchemaValidationError("seats must be provided with mapping party_votes")
        city_flag = is_autonomous_city or (
            cpro is not None and str(cpro).strip().zfill(2) in AUTONOMOUS_CITY_CPROS
        )
        inp = AllocationInput(
            seats=seats,
            party_votes=dict(party_votes),
            blank_votes=blank_votes,
            is_autonomous_city=city_flag,
            cpro=cpro,
            threshold=threshold,
        )

    if canonical_order is not None:
        seen = set(canonical_order)
        if set(inp.party_votes.keys()) - seen:
            party_list = list(canonical_order) + [
                p for p in inp.party_votes if p not in seen
            ]
        else:
            party_list = [p for p in canonical_order if p in inp.party_votes]
    else:
        party_list = list(inp.party_votes.keys())

    eff_thresh = _validate_threshold(
        0.0
        if inp.is_autonomous_city
        else float(inp.threshold if inp.threshold is not None else 0.03)
    )
    is_exact_int_inputs = inp.is_integer_mode or (
        isinstance(inp.blank_votes, int)
        and not isinstance(inp.blank_votes, bool)
        and isinstance(inp.null_votes, int)
        and not isinstance(inp.null_votes, bool)
        and all(
            isinstance(v, int) and not isinstance(v, bool)
            for v in inp.party_votes.values()
        )
    )
    if is_exact_int_inputs:
        return _allocate_int_loreg(
            inp,
            party_list,
            eff_thresh,
            raise_on_exhaustion=raise_on_exhaustion,
            include_quotients=include_quotients,
            sorteo_rng=sorteo_rng,
        )
    return _allocate_float_loreg(
        inp,
        party_list,
        eff_thresh,
        raise_on_exhaustion=raise_on_exhaustion,
        include_quotients=include_quotients,
        sorteo_rng=sorteo_rng,
    )


def _scalar_dhondt_row(
    vals: Sequence[int | float],
    seats: int,
    blank: int | float,
    *,
    is_city: bool,
    threshold: float,
    is_int: bool,
    sorteo_rng: np.random.Generator | None = None,
) -> list[int]:
    """Exact single-row fallback preserving LOREG cyclic tie alternation."""
    ka = len(vals)
    out = [0] * ka
    equal_cursors: dict[int | float, int] = {}

    if is_int:
        v_list = [int(x) for x in vals]
        valid = int(blank) + sum(v_list)
        if valid <= 0:
            return out
        if is_city or threshold == 0.0:
            elig = [i for i, v in enumerate(v_list) if v > 0]
        else:
            tf = _threshold_fraction(threshold)
            t_num, t_den = tf.numerator, tf.denominator
            elig = [i for i, v in enumerate(v_list) if v > 0 and v * t_den >= t_num * valid]
        if not elig:
            return out
        if is_city:
            top_v = max(v_list[i] for i in elig)
            tied = [i for i in elig if v_list[i] == top_v]
            best = _pick_equal_vote_winner_idx(tied, tied, equal_cursors, top_v, sorteo_rng)
            out[best] = seats
            return out
        for _ in range(seats):
            best = elig[0]
            tie_group = [best]
            for cand in elig[1:]:
                lhs = v_list[cand] * (out[best] + 1)
                rhs = v_list[best] * (out[cand] + 1)
                if lhs == rhs:
                    tie_group.append(cand)
                elif lhs > rhs:
                    best = cand
                    tie_group = [cand]
            if len(tie_group) > 1:
                max_v = max(v_list[i] for i in tie_group)
                top_group = [i for i in tie_group if v_list[i] == max_v]
                if len(top_group) > 1:
                    same_v = [i for i in elig if v_list[i] == max_v]
                    best = _pick_equal_vote_winner_idx(
                        top_group, same_v, equal_cursors, max_v, sorteo_rng
                    )
                else:
                    best = top_group[0]
            out[best] += 1
        return out

    f_vals = [float(x) for x in vals]
    b_val = float(blank)
    _val_act, _scale, s_vals, s_valid = _compute_valid_votes_exact_float(f_vals, b_val)
    if is_city or threshold == 0.0:
        elig = [i for i, v in enumerate(s_vals) if v > 0.0]
    else:
        elig = [i for i, v in enumerate(s_vals) if v > 0.0 and (v / s_valid) >= threshold]
    if not elig:
        return out
    if is_city:
        top_v_f = max(s_vals[i] for i in elig)
        tied = [i for i in elig if s_vals[i] == top_v_f]
        best = _pick_equal_vote_winner_idx(tied, tied, equal_cursors, top_v_f, sorteo_rng)
        out[best] = seats
        return out
    for _ in range(seats):
        best = elig[0]
        best_q = s_vals[best] / float(out[best] + 1)
        tie_group = [best]
        for cand in elig[1:]:
            q_c = s_vals[cand] / float(out[cand] + 1)
            if q_c == best_q:
                tie_group.append(cand)
            elif q_c > best_q:
                best = cand
                best_q = q_c
                tie_group = [cand]
        if len(tie_group) > 1:
            max_v_f = max(s_vals[i] for i in tie_group)
            top_group = [i for i in tie_group if s_vals[i] == max_v_f]
            if len(top_group) > 1:
                same_v = [i for i in elig if s_vals[i] == max_v_f]
                best = _pick_equal_vote_winner_idx(
                    top_group, same_v, equal_cursors, max_v_f, sorteo_rng
                )
            else:
                best = top_group[0]
        out[best] += 1
    return out


def allocate_packed_chunk_inplace(  # noqa: C901 — hot inner vectorized D'Hondt kernel
    votes_chunk: npt.NDArray[np.generic],
    out_chunk: npt.NDArray[np.int16] | npt.NDArray[np.int32] | npt.NDArray[np.int64],
    seats_vec: npt.NDArray[np.int32],
    city_vec: npt.NDArray[np.bool_],
    active_indices_per_c: Sequence[npt.NDArray[np.intp]],
    recip: npt.NDArray[np.float64] | None = None,
    valid_chunk: npt.NDArray[np.generic] | None = None,
    *,
    blank_chunk: npt.NDArray[np.generic] | None = None,
    threshold: float = 0.03,
    is_int_mode: bool = False,
    sorteo_rng: np.random.Generator | None = None,
) -> None:
    """Populate ``out_chunk`` in-place for a chunk ``(m, C, P)`` using float64/exact math.

    Mask-isolated columns outside ``active_indices_per_c[c]`` are never read
    into floating-point arithmetic, keeping ``NaN``/negative masked entries safe
    under ``np.errstate(all='raise')``.
    """
    _ = recip
    eff_threshold = _validate_threshold(threshold)
    if np.any(seats_vec < 1):
        raise SchemaValidationError("All seats entries must be >= 1")
    if votes_chunk.dtype == np.bool_:
        raise SchemaValidationError("votes_chunk must not have boolean dtype")
    if blank_chunk is not None and blank_chunk.dtype == np.bool_:
        raise SchemaValidationError("blank_chunk must not have boolean dtype")
    if valid_chunk is not None and valid_chunk.dtype == np.bool_:
        raise SchemaValidationError("valid_chunk must not have boolean dtype")
    out_chunk.fill(0)
    m, num_c, _num_p = votes_chunk.shape

    for c in range(num_c):
        aj = active_indices_per_c[c]
        ka = int(aj.size)
        if ka == 0:
            continue
        sc = int(seats_vec[c])
        is_city = bool(city_vec[c])

        if is_int_mode:
            sub_raw: npt.NDArray[Any] = votes_chunk[:, c, aj]
            if sub_raw.dtype == np.bool_:
                raise SchemaValidationError(f"Boolean vote dtype not allowed in c={c}")
            max_exact_int = (1 << 53) // max(2, sc + 1)
            use_exact_int = (
                sub_raw.dtype == object
                or sub_raw.dtype == np.uint64
                or m <= 64
                or bool(np.any(sub_raw > max_exact_int))
            )
            if use_exact_int:
                for row_i in range(m):
                    vals_r = [
                        _require_non_negative_int(x, f"active vote in c={c}")
                        for x in sub_raw[row_i]
                    ]
                    if valid_chunk is not None:
                        v_tot = _require_non_negative_int(
                            valid_chunk[row_i, c], f"valid_chunk in c={c}"
                        )
                        b_r = max(0, v_tot - sum(vals_r))
                    elif blank_chunk is not None:
                        b_r = _require_non_negative_int(
                            blank_chunk[row_i, c], f"blank_chunk in c={c}"
                        )
                    else:
                        b_r = 0
                    res_r = _scalar_dhondt_row(
                        vals_r,
                        sc,
                        b_r,
                        is_city=is_city,
                        threshold=eff_threshold,
                        is_int=True,
                        sorteo_rng=sorteo_rng,
                    )
                    for idx_local, p_col in enumerate(aj):
                        out_chunk[row_i, c, int(p_col)] = res_r[idx_local]
                continue

            v = np.ascontiguousarray(sub_raw.T, dtype=np.float64)
            if not np.all(np.isfinite(v)):
                raise SchemaValidationError(f"Non-finite active integer vote values in c={c}")
            if bool(np.any(v < 0.0)):
                raise SchemaValidationError(f"Negative active integer vote values in c={c}")
            if valid_chunk is not None:
                val = np.ascontiguousarray(valid_chunk[:, c], dtype=np.float64)[None, :]
                if not np.all(np.isfinite(val)):
                    raise SchemaValidationError(f"Non-finite valid_chunk value in c={c}")
                if bool(np.any(val < 0.0)):
                    raise SchemaValidationError(f"Negative valid_chunk value in c={c}")
            elif blank_chunk is not None:
                b_f = np.ascontiguousarray(blank_chunk[:, c], dtype=np.float64)[None, :]
                if not np.all(np.isfinite(b_f)):
                    raise SchemaValidationError(f"Non-finite blank_chunk value in c={c}")
                if bool(np.any(b_f < 0.0)):
                    raise SchemaValidationError(f"Negative blank_chunk value in c={c}")
                val = v.sum(axis=0, keepdims=True) + b_f
            else:
                val = v.sum(axis=0, keepdims=True)

            val_safe = np.where(val > 0.0, val, 1.0)
            if is_city or eff_threshold == 0.0:
                q = np.where(v > 0.0, v, 0.0)
            else:
                q = np.where(
                    (v > 0.0) & (val > 0.0) & ((v / val_safe) >= eff_threshold), v, 0.0
                )
        else:
            v = np.ascontiguousarray(votes_chunk[:, c, aj].T, dtype=np.float64)
            if not np.all(np.isfinite(v)):
                raise SchemaValidationError(f"Non-finite active vote share values in c={c}")
            if bool(np.any(v < 0.0)):
                raise SchemaValidationError(f"Negative active vote share values in c={c}")
            b_row = (
                np.ascontiguousarray(blank_chunk[:, c], dtype=np.float64)
                if blank_chunk is not None
                else np.zeros(m, dtype=np.float64)
            )
            if not np.all(np.isfinite(b_row)):
                raise SchemaValidationError(f"Non-finite blank_chunk value in c={c}")
            if bool(np.any(b_row < 0.0)):
                raise SchemaValidationError(f"Negative blank_chunk value in c={c}")
            row_max = np.maximum(v.max(axis=0), b_row)
            huge_or_tiny = (row_max > 1e150) | ((row_max > 0.0) & (row_max < 1e-150))
            if np.any(huge_or_tiny):
                scale = np.where(huge_or_tiny & (row_max > 0.0), row_max, 1.0)
                v = v / scale[None, :]
                b_row = b_row / scale

            if valid_chunk is not None:
                val = np.ascontiguousarray(valid_chunk[:, c], dtype=np.float64)[None, :]
                if not np.all(np.isfinite(val)):
                    raise SchemaValidationError(f"Non-finite valid_chunk value in c={c}")
                if bool(np.any(val < 0.0)):
                    raise SchemaValidationError(f"Negative valid_chunk value in c={c}")
                if np.any(huge_or_tiny):
                    val = val / np.where(huge_or_tiny & (row_max > 0.0), row_max, 1.0)[None, :]
            else:
                val = v.sum(axis=0, keepdims=True) + b_row[None, :]

            val_safe = np.where(val > 0.0, val, 1.0)
            if is_city or eff_threshold == 0.0:
                q = np.where(v > 0.0, v, 0.0)
            else:
                q = np.where(
                    (v > 0.0) & (val > 0.0) & ((v / val_safe) >= eff_threshold), v, 0.0
                )
                if valid_chunk is None:
                    near_thresh = np.any(
                        (v > 0.0) & (np.abs(v - eff_threshold * val) <= 1e-12 * val), axis=0
                    )
                    if np.any(near_thresh):
                        for col_b in np.flatnonzero(near_thresh):
                            v_col = [float(x) for x in v[:, col_b]]
                            valid_fsum = math.fsum([*v_col, float(b_row[col_b])])
                            for r_i, vr in enumerate(v_col):
                                above = (
                                    vr > 0.0
                                    and valid_fsum > 0.0
                                    and (vr / valid_fsum) >= eff_threshold
                                )
                                q[r_i, col_b] = vr if above else 0.0

        if is_city:
            pos = q.max(axis=0) > 0.0
            if np.any(pos):
                w = np.argmax(q[:, pos], axis=0)
                cols_pos = np.flatnonzero(pos)
                out_chunk[cols_pos, c, aj[w]] = np.int16(sc)
        else:
            esum = q.sum(axis=0, keepdims=True)
            nonzero_mask = esum[0] > 0.0
            if np.any(nonzero_mask):
                esum_safe = np.where(nonzero_mask[None, :], esum, 1.0)
                s = np.maximum(0, np.floor(q * (sc / esum_safe) - 1e-9).astype(np.int32))
                if not np.all(nonzero_mask):
                    s[:, ~nonzero_mask] = 0
                rem = np.where(nonzero_mask, sc - s.sum(axis=0), 0)

                max_rem = int(rem.max()) if rem.size > 0 else 0
                if max_rem > 0:
                    cur_q = q / (s + 1)
                    q1d = cur_q.ravel()
                    v1d = q.ravel()
                    s1d = s.ravel()
                    for step in range(max_rem):
                        need = np.flatnonzero(rem > step)
                        if need.size == 0:
                            break
                        sub = cur_q[:, need]
                        w = np.argmax(sub, axis=0)
                        max_q = sub[w, np.arange(need.size)]
                        if is_int_mode:
                            near_mask = (max_q[None, :] - sub) <= (
                                1e-12 * np.maximum(max_q[None, :], 1e-12)
                            )
                            multi_cands = np.flatnonzero(near_mask.sum(axis=0) > 1)
                            for ti in multi_cands:
                                nc = need[ti]
                                cands = np.flatnonzero(near_mask[:, ti])
                                best_c = int(cands[0])
                                for cand in cands[1:]:
                                    ci = int(cand)
                                    va = int(v[ci, nc])
                                    da = int(s[ci, nc]) + 1
                                    vb = int(v[best_c, nc])
                                    db = int(s[best_c, nc]) + 1
                                    if _int_quotient_beats(va, da, ci, vb, db, best_c):
                                        best_c = ci
                                w[ti] = best_c
                        elif np.any((sub == max_q).sum(axis=0) > 1):
                            ties = np.flatnonzero((sub == max_q).sum(axis=0) > 1)
                            for ti in ties:
                                nc = need[ti]
                                cands = np.flatnonzero(cur_q[:, nc] == max_q[ti])
                                w[ti] = cands[int(np.argmax(q[cands, nc]))]
                        f = w * m + need
                        ns = s1d[f] + 1
                        s1d[f] = ns
                        q1d[f] = v1d[f] / (ns + 1)

                out_chunk[:, c, aj] = s.T.astype(out_chunk.dtype, copy=False)

        # Re-apply exact scalar LOREG Art. 163.1.d cyclic alternation on identical-vote draws
        q_sorted = np.sort(q, axis=0)
        has_equal_votes = (q_sorted[:-1, :] > 0.0) & (q_sorted[1:, :] == q_sorted[:-1, :])
        dup_cols = np.flatnonzero(np.any(has_equal_votes, axis=0))
        if dup_cols.size > 0:
            for col_b in dup_cols:
                if is_int_mode:
                    vals_r_i = [int(x) for x in votes_chunk[col_b, c, aj]]
                    if valid_chunk is not None:
                        b_r_i = max(0, int(valid_chunk[col_b, c]) - sum(vals_r_i))
                    elif blank_chunk is not None:
                        b_r_i = int(blank_chunk[col_b, c])
                    else:
                        b_r_i = 0
                    res_r = _scalar_dhondt_row(
                        vals_r_i,
                        sc,
                        b_r_i,
                        is_city=is_city,
                        threshold=eff_threshold,
                        is_int=True,
                        sorteo_rng=sorteo_rng,
                    )
                else:
                    q_col = [float(x) for x in q[:, col_b]]
                    if not any(x > 0.0 for x in q_col):
                        continue
                    res_r = _scalar_dhondt_row(
                        q_col,
                        sc,
                        0.0,
                        is_city=is_city,
                        threshold=0.0,
                        is_int=False,
                        sorteo_rng=sorteo_rng,
                    )
                for idx_local, p_col in enumerate(aj):
                    out_chunk[col_b, c, int(p_col)] = res_r[idx_local]


def allocate_active_matrix_chunk(
    eta_act_t: npt.NDArray[np.floating[npt.NBitBase]],
    valid_t: npt.NDArray[np.floating[npt.NBitBase]],
    out_prov_chunk: npt.NDArray[np.int16],
    out_nat_chunk: npt.NDArray[np.int16],
    seats_vec: npt.NDArray[np.int32],
    city_vec: npt.NDArray[np.bool_],
    active_cols: Sequence[npt.NDArray[np.intp]],
    c_starts: npt.NDArray[np.intp],
    act_r: npt.NDArray[np.intp],
    non_seat_a: npt.NDArray[np.bool_],
    *,
    threshold: float = 0.03,
    sorteo_rng: np.random.Generator | None = None,
) -> None:
    """Allocate LOREG Art. 163 D'Hondt seats from packed ``(n_act, m)`` active-cell arrays."""
    eff_threshold = _validate_threshold(threshold)
    n_act, m = eta_act_t.shape
    if n_act == 0 or m == 0:
        return
    n_c = int(seats_vec.shape[0])
    n_p = int(out_nat_chunk.shape[1])
    dtype_f = eta_act_t.dtype
    thresh_a = np.where(
        non_seat_a,
        dtype_f.type(1.01),
        np.where(city_vec[act_r], dtype_f.type(0.0), dtype_f.type(eff_threshold)),
    )[:, None]
    seats_a = seats_vec[act_r][:, None]

    q_all = np.where(eta_act_t >= thresh_a * valid_t[act_r], eta_act_t, dtype_f.type(0.0))
    q_sums = np.add.reduceat(q_all, c_starts[:-1], axis=0)
    q_safe = np.maximum(dtype_f.type(1e-30), q_sums)
    s_all = np.maximum(
        0,
        np.floor(q_all * (seats_a / q_safe[act_r]) - dtype_f.type(1e-4)).astype(np.int32),
    )
    s_all[:, :] = np.where(q_all > dtype_f.type(0.0), s_all, 0)
    rem_all = seats_vec[:, None] - np.add.reduceat(s_all, c_starts[:-1], axis=0)
    cq_all = q_all / (s_all + 1)

    nat_acc = np.zeros((n_p, m), dtype=np.int16)
    row_arange = np.arange(m, dtype=np.intp)
    for c in range(n_c):
        cs, ce = int(c_starts[c]), int(c_starts[c + 1])
        if cs == ce:
            continue
        aj = active_cols[c]
        sc = int(seats_vec[c])
        is_city = bool(city_vec[c])
        if is_city:
            city_sub = np.where(non_seat_a[cs:ce, None], dtype_f.type(-1.0), eta_act_t[cs:ce])
            pos = np.max(city_sub, axis=0) > dtype_f.type(0.0)
            if not np.any(pos):
                continue
            w = np.argmax(city_sub[:, pos], axis=0)
            pos_rows = row_arange[pos]
            out_prov_chunk[pos_rows, c, aj[w]] = np.int16(sc)
            nat_acc[aj[w], pos_rows] += np.int16(sc)
            continue

        nz_c = q_sums[c] > dtype_f.type(0.0)
        if not np.any(nz_c):
            continue
        s = s_all[cs:ce]
        if not np.all(nz_c):
            s[:, ~nz_c] = 0
            rem = np.where(nz_c, rem_all[c], 0)
        else:
            rem = rem_all[c]
        mr = int(rem.max())
        cq = cq_all[cs:ce]
        v_c = q_all[cs:ce]
        if mr > 0:
            q1 = cq.ravel()
            v1 = v_c.ravel()
            s1_a = s.ravel()
            for st in range(mr):
                nd = np.flatnonzero(rem > st)
                if nd.size == 0:
                    break
                sub = cq[:, nd]
                w = np.argmax(sub, axis=0)
                if (sorteo_rng is not None or m <= 512) and sub.shape[0] > 1:
                    max_q = sub[w, np.arange(nd.size)]
                    if np.any((sub == max_q).sum(axis=0) > 1):
                        ties = np.flatnonzero((sub == max_q).sum(axis=0) > 1)
                        for ti in ties:
                            nc = nd[ti]
                            cands = np.flatnonzero(cq[:, nc] == max_q[ti])
                            w[ti] = cands[int(np.argmax(v_c[cands, nc]))]
                f = w * m + nd
                ns = s1_a[f] + 1
                s1_a[f] = ns
                q1[f] = v1[f] / (ns + 1)

        if sorteo_rng is not None:
            v_sorted = np.sort(v_c, axis=0)
            dup_cols = np.flatnonzero(
                np.any((v_sorted[:-1, :] > 0.0) & (v_sorted[1:, :] == v_sorted[:-1, :]), axis=0)
            )
            for col_b in dup_cols:
                q_col = [float(x) for x in v_c[:, col_b]]
                res_r = _scalar_dhondt_row(
                    q_col,
                    sc,
                    0.0,
                    is_city=False,
                    threshold=0.0,
                    is_int=False,
                    sorteo_rng=sorteo_rng,
                )
                for idx_local, _p_col in enumerate(aj):
                    s[idx_local, col_b] = res_r[idx_local]

        out_prov_chunk[:, c, aj] = s.T.astype(np.int16)
        nat_acc[aj] += s.astype(np.int16)
    out_nat_chunk[:, :] = nat_acc.T


def allocate_batch_vectorized(
    votes_or_shares: npt.NDArray[np.generic],
    seats: Sequence[int] | npt.NDArray[np.int16] | npt.NDArray[np.int32] | npt.NDArray[np.int64],
    *,
    is_autonomous_city: bool | Sequence[bool] | npt.NDArray[np.bool_] = False,
    blank_votes_or_shares: float | int | npt.NDArray[np.generic] = 0.0,
    active_mask: npt.NDArray[np.bool_] | None = None,
    threshold: float = 0.03,
    n_workers: int | None = None,
    sorteo_rng: np.random.Generator | None = None,
) -> npt.NDArray[np.int16] | npt.NDArray[np.int32]:
    """Vectorized batch LOREG Art. 163 D'Hondt allocation over shape ``(N, C, P)``.

    Preserves full parity with :func:`allocate_dhondt_loreg` across arbitrary
    ``int64`` / ``uint64`` / ``object`` / ``float64`` dtypes, autonomous cities,
    2D blank shares, exact quotient/vote tie-breaking, and masked ``NaN`` cells.
    """
    eff_threshold = _validate_threshold(threshold)
    arr = np.asarray(votes_or_shares)
    if arr.ndim != 3:
        raise SchemaValidationError(
            f"votes_or_shares must be 3D (N, C, P), got shape {arr.shape}"
        )
    if arr.dtype == np.bool_:
        raise SchemaValidationError("votes_or_shares must not have boolean dtype")
    n_draws, num_c, num_p = arr.shape
    seats_vec = np.asarray(seats, dtype=np.int32)
    if seats_vec.shape != (num_c,):
        raise SchemaValidationError(f"seats shape {seats_vec.shape} != ({num_c},)")
    if np.any(seats_vec < 1):
        raise SchemaValidationError("All seats entries must be >= 1")

    if isinstance(is_autonomous_city, (bool, np.bool_)):
        city_vec = np.full(num_c, bool(is_autonomous_city), dtype=bool)
    else:
        city_vec = np.asarray(is_autonomous_city, dtype=bool)
        if city_vec.shape != (num_c,):
            raise SchemaValidationError(
                f"is_autonomous_city shape {city_vec.shape} != ({num_c},)"
            )

    if bool(np.any(seats_vec > 30000)):
        out: npt.NDArray[np.int16] | npt.NDArray[np.int32] = np.zeros(
            (n_draws, num_c, num_p), dtype=np.int32
        )
    else:
        out = np.zeros((n_draws, num_c, num_p), dtype=np.int16)
    if n_draws == 0:
        return out

    is_int_dtype = arr.dtype == object or np.issubdtype(arr.dtype, np.integer)

    if np.ndim(blank_votes_or_shares) == 0:
        if isinstance(blank_votes_or_shares, (bool, np.bool_)):
            raise SchemaValidationError("blank_votes_or_shares must not be boolean")
        if is_int_dtype:
            b_scalar: Any = _require_non_negative_int(
                blank_votes_or_shares, "blank_votes_or_shares"
            )
            blank_dtype: Any = (
                object
                if arr.dtype == object or (arr.dtype != np.uint64 and b_scalar > (1 << 62))
                else arr.dtype
            )
            blank_mat: npt.NDArray[Any] = np.full(
                (n_draws, num_c), b_scalar, dtype=blank_dtype
            )
        else:
            if not isinstance(blank_votes_or_shares, (int, float, np.integer, np.floating)):
                raise SchemaValidationError(
                    f"blank_votes_or_shares must be numeric, got {blank_votes_or_shares!r}"
                )
            bf = float(blank_votes_or_shares)
            if not math.isfinite(bf) or bf < 0.0:
                raise SchemaValidationError(
                    f"blank_votes_or_shares must be finite and >= 0, got {blank_votes_or_shares!r}"
                )
            blank_mat = np.full((n_draws, num_c), bf, dtype=np.float64)
    else:
        b_arr = np.asarray(blank_votes_or_shares)
        if b_arr.dtype == np.bool_:
            raise SchemaValidationError("blank_votes_or_shares must not have boolean dtype")
        if b_arr.shape == (num_c,):
            blank_mat = np.broadcast_to(b_arr[None, :], (n_draws, num_c))
        elif b_arr.shape == (n_draws, num_c):
            blank_mat = b_arr
        else:
            raise SchemaValidationError(
                f"blank_votes_or_shares shape {b_arr.shape} incompatible with ({n_draws}, {num_c})"
            )

    if active_mask is not None:
        m_arr = np.asarray(active_mask, dtype=bool)
        if m_arr.shape == (n_draws, num_c, num_p):
            masked_arr = np.where(m_arr, arr, 0 if is_int_dtype else 0.0)
            all_cols = [np.arange(num_p, dtype=np.intp) for _ in range(num_c)]
            allocate_packed_chunk_inplace(
                masked_arr,
                out,
                seats_vec,
                city_vec,
                all_cols,
                blank_chunk=blank_mat,
                threshold=eff_threshold,
                is_int_mode=is_int_dtype,
                sorteo_rng=sorteo_rng,
            )
            return out
        if m_arr.shape != (num_c, num_p):
            raise SchemaValidationError(
                f"active_mask shape {m_arr.shape} != ({num_c}, {num_p}) "
                f"or ({n_draws}, {num_c}, {num_p})"
            )
        active_per_c = [np.flatnonzero(m_arr[c]) for c in range(num_c)]
    else:
        full_cols = np.arange(num_p, dtype=np.intp)
        active_per_c = [full_cols for _ in range(num_c)]

    if n_workers is None:
        eff_workers = min(2, os.cpu_count() or 1) if n_draws >= 4000 else 1
    else:
        eff_workers = max(1, int(n_workers))

    if eff_workers == 1 or n_draws < 1000 or sorteo_rng is not None:
        allocate_packed_chunk_inplace(
            arr,
            out,
            seats_vec,
            city_vec,
            active_per_c,
            blank_chunk=blank_mat,
            threshold=eff_threshold,
            is_int_mode=is_int_dtype,
            sorteo_rng=sorteo_rng,
        )
        return out

    chunk_sz = max(2500, (n_draws + eff_workers * 2 - 1) // (eff_workers * 2))
    ranges = [(i, min(n_draws, i + chunk_sz)) for i in range(0, n_draws, chunk_sz)]

    def _run_range(r: tuple[int, int]) -> None:
        s_i, e_i = r
        allocate_packed_chunk_inplace(
            arr[s_i:e_i],
            out[s_i:e_i],
            seats_vec,
            city_vec,
            active_per_c,
            blank_chunk=blank_mat[s_i:e_i],
            threshold=eff_threshold,
            is_int_mode=is_int_dtype,
        )

    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        list(pool.map(_run_range, ranges))
    return out
