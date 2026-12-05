"""Stage 1A: Analytical Kernel Poll Aggregator with Wave-Overlap & Jackman House Effects.

Implements an *El País* / *FiveThirtyEight*-style weighted poll aggregator:
- Exponential recency decay over fieldwork midpoints (campaign vs. quiet half-life)
- Effective sample-size cap (``sample_size_cap_general=4000``, ``sample_size_cap_cis=2000``)
- Rolling-tracker wave-overlap discounting ``u_i = 1 / sum_j overlap(i, j)``
- Empirical-Bayes pollster quality & herding weights from ``pollster_ratings``
- Iterative Jackman (2005) zero-sum centered house effects around reference pollsters
- Combined ``FA_FV`` splitting and optional ``exclude_cis_headline`` toggle
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, ClassVar, Final

import numpy as np

from elecciones.config import (
    CURRENT_TRACKER_CYCLE_ID,
    DEFAULT_HYPERPARAMETERS,
    ELECTION_DATE_2026,
    HISTORICAL_ELECTION_DATES,
    MADRID_TZ,
    ModelHyperparameters,
    get_elections_dir,
    get_polls_dir,
)
from elecciones.ingest.elections import load_congress_results
from elecciones.models.pollster_ratings import (
    compute_wave_overlap_penalties as compute_wave_overlap_penalties,
)
from elecciones.models.pollster_ratings import is_benchmark_or_excluded_pollster
from elecciones.schemas import (
    ForecastEngine,
    PollRecord,
    PollsterRatingRecord,
)

NATIONAL_2026_TRACKED_PARTIES: Final[tuple[str, ...]] = (
    "PP",
    "PSOE",
    "VOX",
    "FA",
    "PODEMOS",
    "COMPROMIS_FV",
    "SALF",
    "ADELANTE",
    "ERC",
    "JUNTS",
    "EH_BILDU",
    "PNV",
    "BNG",
    "CCA",
)

# Display label for the synthetic day-0 election anchor (never used as a trust check)
BASELINE_ANCHOR_POLLSTER: Final[str] = "__29N_BASELINE__"

# Prior ratios for splitting legacy ``SUMAR`` rows only when query date predates mid-Oct 2026
_LEGACY_SUMAR_WEIGHTS: Final[dict[str, float]] = {
    "FA": 0.64,
    "COMPROMIS_FV": 0.16,
    "ADELANTE": 0.11,
    "PODEMOS": 0.09,
}

# Approximate national minor-party + blank mass expected outside 14 tracked columns
DEFAULT_NATIONAL_BLANK_SHARE: Final[float] = 0.0081
_MIN_OTHER_SHARE: Final[float] = 0.012
_MAX_ACTIVE_ESTIMATION_POLLS: Final[int] = 1_500
_LOCAL_TREND_ROW_CHUNK: Final[int] = 256
_UNRATED_NON_CIS_QUAL: Final[float] = 0.35
_UNRATED_CIS_QUAL: Final[float] = 0.30
_KERNEL_OUTLIER_THRESHOLD: Final[float] = 0.15


@dataclass(frozen=True, slots=True)
class _BaselineAnchorPoll(PollRecord):
    """Programmatic baseline-anchor record; never deserializable from CSV/dict/Wikipedia."""

    _is_programmatic_baseline_anchor: ClassVar[bool] = True


def is_baseline_anchor_poll(
    poll: PollRecord,
    anchor_poll: PollRecord | None = None,
) -> bool:
    """Return True only for a programmatic baseline anchor, never via pollster string matching."""
    if anchor_poll is not None and poll is anchor_poll:
        return True
    return isinstance(poll, _BaselineAnchorPoll)


def _merge_anchor_poll(
    polls: Sequence[PollRecord],
    anchor_poll: PollRecord | None,
) -> list[PollRecord]:
    """Combine out-of-band ``anchor_poll`` with regular polls without duplicating by identity."""
    if anchor_poll is None:
        return list(polls)
    if any(p is anchor_poll for p in polls):
        return list(polls)
    return [anchor_poll, *polls]


@dataclass(frozen=True, slots=True)
class Stage1Result:
    """Unified output contract shared by Stage 1A Kernel, 1B State-Space, and Ensemble."""

    as_of_date: date
    target_election_date: date
    engine: ForecastEngine
    parties: tuple[str, ...]
    mean_shares: dict[str, float]
    blank_share: float
    sd_shares: dict[str, float]
    cov_shares: np.ndarray
    house_effects: dict[str, dict[str, float]]
    reference_pollsters: tuple[str, ...]
    n_polls_used: int
    n_effective_polls: float
    exclude_cis_headline: bool
    poll_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    trend_series: dict[str, Any] = field(default_factory=dict)
    stage1_comparison: dict[str, Any] = field(default_factory=dict)
    cis_sensitivity: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        """Return compact serializable summary over national mean/CI shares."""
        p10: dict[str, float] = {}
        p90: dict[str, float] = {}
        for p in self.parties:
            m = self.mean_shares.get(p, 0.0)
            sd = self.sd_shares.get(p, 0.0)
            p10[p] = round(max(0.0, m - 1.28155 * sd), 6)
            p90[p] = round(min(1.0, m + 1.28155 * sd), 6)
        return {
            "engine": self.engine,
            "as_of_date": self.as_of_date.isoformat(),
            "target_election_date": self.target_election_date.isoformat(),
            "n_polls_used": self.n_polls_used,
            "n_effective_polls": round(self.n_effective_polls, 2),
            "exclude_cis_headline": self.exclude_cis_headline,
            "blank_share": round(self.blank_share, 6),
            "mean_shares": {k: round(v, 6) for k, v in self.mean_shares.items()},
            "sd_shares": {k: round(v, 6) for k, v in self.sd_shares.items()},
            "p10_shares": p10,
            "p90_shares": p90,
        }


def resolve_target_election_date(election_id: str, as_of: date | None = None) -> date:
    if election_id == CURRENT_TRACKER_CYCLE_ID:
        if as_of is not None:
            return as_of
        from datetime import datetime as _dt

        return _dt.now(MADRID_TZ).date()
    if election_id == "2026-11":
        return ELECTION_DATE_2026
    if election_id in HISTORICAL_ELECTION_DATES:
        return HISTORICAL_ELECTION_DATES[election_id]
    raise ValueError(f"Unknown election_id {election_id!r}")


def load_effective_national_2026_polls(
    polls_dir: Path | None = None,
    *,
    include_manual: bool = True,
) -> list[PollRecord]:
    """Load ``national_2026.csv`` with optional ``manual_polls_2026.csv`` overlays."""
    from elecciones.ingest.cross_check import apply_manual_poll_overlay, load_manual_overlays
    from elecciones.ingest.wikipedia import load_national_polls

    polls_root = polls_dir or get_polls_dir()
    base = load_national_polls(polls_root / "national_2026.csv")
    if not include_manual:
        return base
    manual_csv = polls_root / "manual_polls_2026.csv"
    overlays = load_manual_overlays(manual_csv) if manual_csv.is_file() else []
    return apply_manual_poll_overlay(base, overlays) if overlays else base


def build_29n_baseline_poll(elections_dir: Path | None = None) -> PollRecord:
    """Build synthetic zero-bias day-0 anchor observation from ``congress_2026_11.csv``."""
    elec_root = elections_dir or get_elections_dir()
    rows = load_congress_results("2026-11", elections_dir=elec_root)
    validos = float(sum(r.validos for r in rows))
    party_totals: dict[str, int] = defaultdict(int)
    for r in rows:
        for p, v in r.party_votes.items():
            party_totals[p] += v
    shares: dict[str, float] = {
        "PP": (party_totals.get("PP", 0) + party_totals.get("UPN_PP", 0)) / validos,
        "PSOE": party_totals.get("PSOE", 0) / validos,
        "VOX": party_totals.get("VOX", 0) / validos,
        "FA": (
            party_totals.get("FA", 0)
            + party_totals.get("ARA_MES", 0)
            + party_totals.get("UPC", 0)
        )
        / validos,
    }
    for party in NATIONAL_2026_TRACKED_PARTIES:
        if party in shares:
            continue
        shares[party] = party_totals.get(party, 0) / validos
    return _BaselineAnchorPoll(
        election_id=CURRENT_TRACKER_CYCLE_ID,
        pollster=BASELINE_ANCHOR_POLLSTER,
        media="Ministerio del Interior / RTVE (29-N)",
        fieldwork_start=ELECTION_DATE_2026,
        fieldwork_end=ELECTION_DATE_2026,
        pub_date=ELECTION_DATE_2026,
        sample_size=20_000,
        turnout=None,
        is_cis=False,
        party_shares=shares,
    )


def filter_polls_as_of(
    polls: Sequence[PollRecord],
    as_of: date,
    *,
    exclude_cis_headline: bool = False,
) -> list[PollRecord]:
    """Filter valid polls published/completed strictly up to ``as_of``."""
    out: list[PollRecord] = []
    for p in polls:
        if is_benchmark_or_excluded_pollster(p.pollster):
            continue
        if p.fieldwork_end > as_of:
            continue
        if p.pub_date is not None and p.pub_date > as_of:
            continue
        if exclude_cis_headline and p.is_cis:
            continue
        out.append(p)
    out.sort(key=lambda r: (r.fieldwork_end, r.fieldwork_start, r.pollster))
    return out


def summarize_latest_poll(
    polls: Sequence[PollRecord],
    as_of: date,
    *,
    exclude_cis_headline: bool = False,
    anchor_poll: PollRecord | None = None,
) -> tuple[dict[str, Any] | None, int]:
    """Return metadata for the most recent active poll up to ``as_of`` and total poll count."""
    active = [
        p
        for p in filter_polls_as_of(
            polls,
            as_of,
            exclude_cis_headline=exclude_cis_headline,
        )
        if not is_baseline_anchor_poll(p, anchor_poll)
    ]
    if not active:
        return None, 0
    ordered = sorted(
        active,
        key=lambda r: (r.effective_pub_date, r.fieldwork_end, r.fieldwork_start, r.pollster),
    )
    latest = ordered[-1]
    latest_date = latest.effective_pub_date
    same_day = [p for p in ordered if p.effective_pub_date == latest_date]
    same_day_others = [
        f"{p.pollster} ({p.media})" if p.media else p.pollster
        for p in same_day[:-1]
    ]
    return (
        {
            "pollster": latest.pollster,
            "media": latest.media,
            "fieldwork_start": latest.fieldwork_start.isoformat(),
            "fieldwork_end": latest.fieldwork_end.isoformat(),
            "pub_date": latest.pub_date.isoformat() if latest.pub_date is not None else None,
            "effective_date": latest_date.isoformat(),
            "sample_size": latest.sample_size,
            "is_cis": bool(latest.is_cis),
            "same_day_count": len(same_day),
            "same_day_others": same_day_others,
        },
        len(ordered),
    )


def _non_recency_poll_weight(
    poll: PollRecord,
    overlap_u_i: float,
    ratings_map: dict[str, PollsterRatingRecord] | None,
    hyperparams: ModelHyperparameters,
    *,
    anchor_poll: PollRecord | None = None,
) -> float:
    """Compute sample-cap x pollster-quality x herding x overlap weight."""
    if is_baseline_anchor_poll(poll, anchor_poll):
        cap_s = min(poll.sample_size or 20_000, 20_000)
        w_sample = math.sqrt(cap_s / 1000.0)
        return w_sample * 1.60 * overlap_u_i

    cap = (
        hyperparams.sample_size_cap_cis
        if poll.is_cis
        else hyperparams.sample_size_cap_general
    )
    n_eff = min(poll.sample_size or 1000, cap)
    w_sample = math.sqrt(max(100, n_eff) / 1000.0)

    rating = ratings_map.get(poll.pollster) if ratings_map else None
    if rating is not None:
        w_qual = max(0.10, rating.grade_weight) * max(0.25, rating.herding_penalty)
    else:
        w_qual = _UNRATED_CIS_QUAL if poll.is_cis else _UNRATED_NON_CIS_QUAL

    return w_sample * w_qual * overlap_u_i


def compute_poll_weights(
    polls: Sequence[PollRecord],
    as_of: date,
    target_election_date: date,
    ratings_map: dict[str, PollsterRatingRecord] | None = None,
    hyperparams: ModelHyperparameters = DEFAULT_HYPERPARAMETERS,
    *,
    exclude_cis_headline: bool = False,
    quiet_mode: bool = False,
    anchor_poll: PollRecord | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Stage 1 composite weights ``w_i`` and wave-overlap discounts ``u_i``."""
    n = len(polls)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    overlap_u = compute_wave_overlap_penalties(polls, anchor_poll=anchor_poll)
    days_to_elec = (target_election_date - as_of).days
    half_life = (
        hyperparams.half_life_quiet_days
        if quiet_mode or days_to_elec > 60
        else hyperparams.half_life_campaign_days
    )
    decay_rate = math.log(2.0) / max(1.0, half_life)

    weights = np.zeros(n, dtype=np.float64)
    for i, poll in enumerate(polls):
        if exclude_cis_headline and poll.is_cis:
            weights[i] = 0.0
            continue
        age_days = max(0.0, float((as_of - poll.midpoint_date).days))
        w_time = math.exp(-decay_rate * age_days)
        weights[i] = w_time * _non_recency_poll_weight(
            poll,
            float(overlap_u[i]),
            ratings_map,
            hyperparams,
            anchor_poll=anchor_poll,
        )
    return weights, overlap_u


def infer_fa_fv_split(polls: Sequence[PollRecord], ref_date: date) -> float:
    """Infer contemporaneous share ``FA / (FA + COMPROMIS_FV)`` from separate polls."""
    num = 0.0
    den = 0.0
    for p in polls:
        if p.is_cis:
            continue
        if "FA" in p.party_shares and "COMPROMIS_FV" in p.party_shares:
            age = max(0, (ref_date - p.fieldwork_end).days)
            w = math.exp(-age / 30.0)
            fa = p.party_shares["FA"]
            fv = p.party_shares["COMPROMIS_FV"]
            if fa + fv > 0.0:
                num += w * fa
                den += w * (fa + fv)
    return float(num / den) if den > 0.0 else 0.825


def extract_poll_party_matrix(
    polls: Sequence[PollRecord],
    tracked_parties: Sequence[str],
    ref_date: date,
    *,
    allow_legacy_sumar_split: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract observation matrix ``Y`` and availability mask ``O`` of shape ``(N_polls, K)``.

    Missing party cells remain masked (``O[i, k] = False``) rather than coerced to ``0.0``.
    Combined ``FA_FV`` cells (and post-2023 ``SUMAR`` rows where ``FA``/``FA_FV`` are absent
    and ``PODEMOS``/``ADELANTE`` are reported separately) split according to empirical
    contemporaneous ``FA / (FA+FV)``.
    """
    n_p = len(polls)
    k = len(tracked_parties)
    p_idx = {p: idx for idx, p in enumerate(tracked_parties)}
    y_mat = np.full((n_p, k), np.nan, dtype=np.float64)
    obs_mask = np.zeros((n_p, k), dtype=bool)
    fa_split = infer_fa_fv_split(polls, ref_date)

    for i, poll in enumerate(polls):
        has_explicit_fa_or_fv = "FA" in poll.party_shares or "FA_FV" in poll.party_shares
        for party, val in poll.party_shares.items():
            if party in p_idx:
                col = p_idx[party]
                y_mat[i, col] = val
                obs_mask[i, col] = True
            elif party == "FA_FV":
                fv_val = val
                if (
                    "FA" in p_idx
                    and "FA" not in poll.party_shares
                    and not obs_mask[i, p_idx["FA"]]
                ):
                    y_mat[i, p_idx["FA"]] = fv_val * fa_split
                    obs_mask[i, p_idx["FA"]] = True
                if (
                    "COMPROMIS_FV" in p_idx
                    and "COMPROMIS_FV" not in poll.party_shares
                    and not obs_mask[i, p_idx["COMPROMIS_FV"]]
                ):
                    y_mat[i, p_idx["COMPROMIS_FV"]] = fv_val * (1.0 - fa_split)
                    obs_mask[i, p_idx["COMPROMIS_FV"]] = True
            elif (
                party == "SUMAR"
                and not has_explicit_fa_or_fv
                and "FA" in p_idx
                and not obs_mask[i, p_idx["FA"]]
            ):
                if allow_legacy_sumar_split or poll.fieldwork_end < date(2024, 1, 1):
                    # Pre-split era (2023/legacy): Podemos & Adelante bundled inside Sumar
                    for sub_p, frac in _LEGACY_SUMAR_WEIGHTS.items():
                        if (
                            sub_p in p_idx
                            and sub_p not in poll.party_shares
                            and not obs_mask[i, p_idx[sub_p]]
                        ):
                            y_mat[i, p_idx[sub_p]] = val * frac
                            obs_mask[i, p_idx[sub_p]] = True
                else:
                    # 2024–Oct 2026 national polls already report Podemos & Adelante separately;
                    # SUMAR corresponds directly to FA + Compromís-FV.
                    has_explicit_fv = "COMPROMIS_FV" in poll.party_shares
                    if not has_explicit_fv and "COMPROMIS_FV" in p_idx:
                        y_mat[i, p_idx["FA"]] = val * fa_split
                        obs_mask[i, p_idx["FA"]] = True
                        if not obs_mask[i, p_idx["COMPROMIS_FV"]]:
                            y_mat[i, p_idx["COMPROMIS_FV"]] = val * (1.0 - fa_split)
                            obs_mask[i, p_idx["COMPROMIS_FV"]] = True
                    else:
                        y_mat[i, p_idx["FA"]] = val
                        obs_mask[i, p_idx["FA"]] = True
    return y_mat, obs_mask


def _prior_delta_share(
    rating: PollsterRatingRecord | None,
    party: str,
) -> float:
    if rating is None:
        return 0.0
    if party == "PP":
        return rating.delta_PP / 100.0
    if party == "PSOE":
        return rating.delta_PSOE / 100.0
    if party == "VOX":
        return rating.delta_VOX / 100.0
    if party in {"FA", "SUMAR", "UP"}:
        return rating.delta_FA / 100.0
    if party == "PODEMOS":
        return rating.delta_PODEMOS / 100.0
    return 0.0


def _local_trend_matrix(
    mid_ord: np.ndarray,
    weights: np.ndarray,
    adj_y: np.ndarray,
    obs_mask: np.ndarray,
    bandwidth_days: float,
    row_pol_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate leave-one-pollster-out local weighted trend at each poll midpoint."""
    n_p, k = adj_y.shape
    trend = np.full((n_p, k), np.nan, dtype=np.float64)
    if n_p == 0 or k == 0:
        return trend

    # Cap source columns to top-weight polls so extreme N never allocates gigabytes
    if n_p > _MAX_ACTIVE_ESTIMATION_POLLS:
        top_idx = np.argpartition(weights, -_MAX_ACTIVE_ESTIMATION_POLLS)[
            -_MAX_ACTIVE_ESTIMATION_POLLS :
        ]
        src_idx = np.sort(top_idx)
    else:
        src_idx = np.arange(n_p, dtype=np.intp)

    src_mid = mid_ord[src_idx]
    src_w = weights[src_idx]
    src_pol = row_pol_indices[src_idx] if row_pol_indices is not None else None
    src_obs = obs_mask[src_idx]
    src_y = adj_y[src_idx]
    inv_bw = 1.0 / max(4.0, bandwidth_days)
    obs_cols = [np.flatnonzero(src_obs[:, col]) for col in range(k)]

    for r_start in range(0, n_p, _LOCAL_TREND_ROW_CHUNK):
        r_end = min(n_p, r_start + _LOCAL_TREND_ROW_CHUNK)
        dt = np.abs(mid_ord[r_start:r_end, None] - src_mid[None, :])
        k_block = np.exp(-0.5 * (dt * inv_bw) ** 2) * src_w[None, :]
        if row_pol_indices is not None and src_pol is not None:
            r_pol = row_pol_indices[r_start:r_end, None]
            same_pol = (r_pol == src_pol[None, :]) & (r_pol >= 0)
            k_loo = np.where(same_pol, 0.0, k_block)
        else:
            k_loo = k_block

        for col in range(k):
            m_idx = obs_cols[col]
            if m_idx.size == 0:
                continue
            kw = k_loo[:, m_idx]
            ys = src_y[m_idx, col]
            den = kw.sum(axis=1)
            num = kw @ ys
            valid = den > 1e-12
            if np.any(valid):
                block_slice = trend[r_start:r_end, col]
                block_slice[valid] = num[valid] / den[valid]

    # Vectorized O(N) global LOO fallback when local Gaussian kernel weight vanishes
    if row_pol_indices is not None and src_pol is not None:
        max_pol = max(int(np.max(row_pol_indices)), int(np.max(src_pol))) if src_pol.size else -1
        n_pols = max(0, max_pol + 1)
        for col in range(k):
            m_idx = obs_cols[col]
            if m_idx.size == 0:
                continue
            missing = np.isnan(trend[:, col])
            if not np.any(missing):
                continue
            ws_m = src_w[m_idx]
            wy_m = ws_m * src_y[m_idx, col]
            tot_w = float(ws_m.sum())
            tot_wy = float(wy_m.sum())
            if tot_w <= 1e-12:
                continue
            global_mean = tot_wy / tot_w
            pol_m = src_pol[m_idx]
            valid_pm = pol_m >= 0
            if n_pols > 0 and np.any(valid_pm):
                pm_pos = pol_m[valid_pm]
                pol_w = np.bincount(pm_pos, weights=ws_m[valid_pm], minlength=n_pols)
                pol_wy = np.bincount(pm_pos, weights=wy_m[valid_pm], minlength=n_pols)
            else:
                pol_w = np.zeros(0, dtype=np.float64)
                pol_wy = np.zeros(0, dtype=np.float64)

            miss_rows = np.flatnonzero(missing)
            miss_pols = row_pol_indices[miss_rows]
            for row_i, pol_i in zip(miss_rows, miss_pols, strict=True):
                pi_int = int(pol_i)
                if 0 <= pi_int < pol_w.size:
                    loo_w = tot_w - float(pol_w[pi_int])
                    if loo_w > 1e-12:
                        trend[int(row_i), col] = (tot_wy - float(pol_wy[pi_int])) / loo_w
                        continue
                trend[int(row_i), col] = global_mean
    return trend


def estimate_house_effects(
    polls: Sequence[PollRecord],
    weights: np.ndarray,
    y_mat: np.ndarray,
    obs_mask: np.ndarray,
    tracked_parties: Sequence[str],
    ratings_map: dict[str, PollsterRatingRecord] | None = None,
    hyperparams: ModelHyperparameters = DEFAULT_HYPERPARAMETERS,
    reference_pollsters: Sequence[str] | None = None,
    *,
    bandwidth_days: float = 12.0,
    n_iters: int = 10,
    center_house_effects: bool = True,
    anchor_poll: PollRecord | None = None,
) -> tuple[dict[str, dict[str, float]], tuple[str, ...]]:
    """Iteratively estimate house effects ``delta_{h,p}``.

    When ``center_house_effects=True`` (historical / pre-election mode), enforces
    Jackman zero-sum centering ``sum_{h in R} delta[h][p] == 0.0`` for every tracked
    party across the non-CIS A/B reference set ``R``. When ``center_house_effects=False``
    (post-29-N tracker mode), preserves the signed industry bias mean from calibrated priors.
    """
    n_p, k = y_mat.shape
    non_anchor_indices = [
        i
        for i, p in enumerate(polls)
        if not is_baseline_anchor_poll(p, anchor_poll) and weights[i] > 0.0
    ]
    pollsters_present = sorted({polls[i].pollster for i in non_anchor_indices})
    if not pollsters_present or n_p == 0:
        return {}, ()

    if reference_pollsters is not None:
        ref_set = tuple(sorted(set(reference_pollsters) & set(pollsters_present)))
    else:
        w_by_pol: dict[str, float] = defaultdict(float)
        cis_set = {p.pollster for p in polls if p.is_cis}
        for i in non_anchor_indices:
            w_by_pol[polls[i].pollster] += float(weights[i])
        non_cis = [pol for pol in pollsters_present if pol not in cis_set and w_by_pol[pol] > 0.0]
        if ratings_map:
            ab_non_cis = [
                pol
                for pol in non_cis
                if ratings_map.get(pol) is not None and ratings_map[pol].grade in {"A", "B"}
            ]
        else:
            ab_non_cis = non_cis
        ref_candidates = ab_non_cis if len(ab_non_cis) >= 2 else non_cis
        if not ref_candidates:
            ref_candidates = pollsters_present
        ref_set = tuple(sorted(ref_candidates))

    delta_mat = np.zeros((len(pollsters_present), k), dtype=np.float64)
    pol_idx = {pol: idx for idx, pol in enumerate(pollsters_present)}
    ref_indices = [pol_idx[r] for r in ref_set if r in pol_idx]

    # Seed with calibrated prior deltas
    prior_mat = np.zeros_like(delta_mat)
    for pol, ridx in pol_idx.items():
        rating = ratings_map.get(pol) if ratings_map else None
        for col, party in enumerate(tracked_parties):
            prior_mat[ridx, col] = _prior_delta_share(rating, party)
    delta_mat[:] = prior_mat

    if not center_house_effects and (len(non_anchor_indices) < 8 or len(ref_indices) < 3):
        return (
            {
                pol: {tracked_parties[col]: float(prior_mat[ridx, col]) for col in range(k)}
                for pol, ridx in pol_idx.items()
            },
            ref_set,
        )

    prior_ref_mean = (
        prior_mat[ref_indices].mean(axis=0, keepdims=True)
        if ref_indices
        else np.zeros((1, k), dtype=np.float64)
    )
    target_ref_mean = (
        np.zeros((1, k), dtype=np.float64) if center_house_effects else prior_ref_mean
    )

    if ref_indices:
        ref_mean0 = delta_mat[ref_indices].mean(axis=0, keepdims=True)
        delta_mat -= ref_mean0 - target_ref_mean

    row_pol_indices = np.array(
        [
            -1 if is_baseline_anchor_poll(p, anchor_poll) else pol_idx.get(p.pollster, -1)
            for p in polls
        ],
        dtype=np.int32,
    )
    mid_ord = np.array([p.midpoint_date.toordinal() for p in polls], dtype=np.float64)
    tau_eff = (
        max(0.05, hyperparams.eb_house_tau * 0.03)
        if center_house_effects
        else max(0.25, hyperparams.eb_house_tau * 0.25)
    )

    for _ in range(n_iters):
        adj_y = y_mat.copy()
        valid_rows = row_pol_indices >= 0
        adj_y[valid_rows] -= delta_mat[row_pol_indices[valid_rows]]
        ref_w = weights.copy()
        for i, p in enumerate(polls):
            if not is_baseline_anchor_poll(p, anchor_poll) and p.pollster not in ref_set:
                ref_w[i] *= 0.25
        if ref_w.sum() <= 1e-12:
            ref_w = weights.copy()
        trend = _local_trend_matrix(
            mid_ord, ref_w, adj_y, obs_mask, bandwidth_days, row_pol_indices
        )

        new_delta = np.zeros_like(delta_mat)
        for h_i in pol_idx.values():
            p_rows = np.flatnonzero(row_pol_indices == h_i)
            for col in range(k):
                m = obs_mask[p_rows, col] & ~np.isnan(trend[p_rows, col])
                if not np.any(m):
                    new_delta[h_i, col] = (
                        prior_mat[h_i, col] * (0.5 if center_house_effects else 1.0)
                    )
                    continue
                rr = p_rows[m]
                ws = weights[rr]
                w_sum = float(ws.sum())
                if w_sum <= 1e-12:
                    new_delta[h_i, col] = (
                        prior_mat[h_i, col] * (0.5 if center_house_effects else 1.0)
                    )
                    continue
                eff_tau = tau_eff * (2.0 if rr.size == 1 else 1.0)
                diff_sum = float(np.sum(ws * (y_mat[rr, col] - trend[rr, col])))
                new_delta[h_i, col] = (diff_sum + eff_tau * prior_mat[h_i, col]) / (
                    w_sum + eff_tau
                )

        if ref_indices:
            new_delta -= new_delta[ref_indices].mean(axis=0, keepdims=True) - target_ref_mean
        delta_mat = 0.35 * delta_mat + 0.65 * new_delta
        if ref_indices:
            delta_mat -= delta_mat[ref_indices].mean(axis=0, keepdims=True) - target_ref_mean

    house_dict: dict[str, dict[str, float]] = {}
    for pol, ridx in pol_idx.items():
        house_dict[pol] = {
            tracked_parties[col]: float(delta_mat[ridx, col]) for col in range(k)
        }
    return house_dict, ref_set


def _infer_tracked_parties(
    election_id: str,
    polls: Sequence[PollRecord],
    as_of: date | None = None,
) -> tuple[str, ...]:
    if election_id in {"2026-11", CURRENT_TRACKER_CYCLE_ID}:
        return NATIONAL_2026_TRACKED_PARTIES
    if not polls:
        return ()
    ref_date = as_of or max(p.fieldwork_end for p in polls)
    recent = [p for p in polls if (ref_date - p.fieldwork_end).days <= 35]
    if len(recent) < 8:
        recent = list(polls[-min(20, len(polls)) :])
    counts: dict[str, int] = defaultdict(int)
    for p in recent:
        for k in p.party_shares:
            counts[k] += 1
    min_cnt = max(2, len(recent) // 10)
    ordered = [
        p
        for p, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if p != "OTROS" and cnt >= min_cnt
    ]
    return tuple(ordered)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Return weighted median of 1D ``values`` with strictly positive total weight."""
    order = np.argsort(values, kind="mergesort")
    s_vals = values[order]
    s_w = weights[order]
    cum = np.cumsum(s_w)
    half = 0.5 * float(cum[-1])
    idx = min(int(np.searchsorted(cum, half, side="left")), int(s_vals.size) - 1)
    return float(s_vals[idx])


def aggregate_kernel(  # noqa: C901 — weighted national kernel trend + house-effect estimator
    polls: Sequence[PollRecord],
    as_of: date,
    *,
    election_id: str = "2026-11",
    target_election_date: date | None = None,
    ratings: Sequence[PollsterRatingRecord] | None = None,
    tracked_parties: Sequence[str] | None = None,
    hyperparams: ModelHyperparameters = DEFAULT_HYPERPARAMETERS,
    exclude_cis_headline: bool = False,
    reference_pollsters: Sequence[str] | None = None,
    blank_share: float = DEFAULT_NATIONAL_BLANK_SHARE,
    trend_days: int = 100,
    anchor_poll: PollRecord | None = None,
) -> Stage1Result:
    """Run Stage 1A Kernel poll aggregation up to ``as_of``."""
    is_tracker = election_id == CURRENT_TRACKER_CYCLE_ID
    t_elec = target_election_date or resolve_target_election_date(election_id, as_of=as_of)
    combined_polls = _merge_anchor_poll(polls, anchor_poll)
    active_polls = filter_polls_as_of(
        combined_polls, as_of, exclude_cis_headline=exclude_cis_headline
    )
    if not active_polls:
        raise ValueError(f"No polls available <= {as_of} (exclude_cis={exclude_cis_headline})")

    raw_parties = tracked_parties or _infer_tracked_parties(election_id, active_polls, as_of)
    parties = tuple(p for p in raw_parties if p != "OTROS")
    ratings_map = {r.pollster: r for r in ratings} if ratings else {}

    weights, overlap_u = compute_poll_weights(
        active_polls,
        as_of,
        t_elec,
        ratings_map=ratings_map,
        hyperparams=hyperparams,
        exclude_cis_headline=exclude_cis_headline,
        quiet_mode=is_tracker,
        anchor_poll=anchor_poll,
    )

    y_mat, obs_mask = extract_poll_party_matrix(active_polls, parties, as_of)
    # Trim zero-weight tail and cap active polls to top-weight rows (always keeping anchors)
    keep_idx = np.flatnonzero(weights > 1e-6 * float(weights.max()))
    if keep_idx.size > _MAX_ACTIVE_ESTIMATION_POLLS:
        anchor_pos = [
            int(idx)
            for idx in keep_idx
            if is_baseline_anchor_poll(active_polls[int(idx)], anchor_poll)
        ]
        top_local = np.argpartition(weights[keep_idx], -_MAX_ACTIVE_ESTIMATION_POLLS)[
            -_MAX_ACTIVE_ESTIMATION_POLLS :
        ]
        kept_set = {int(keep_idx[int(pos)]) for pos in top_local}
        kept_set.update(anchor_pos)
        keep_idx = np.array(sorted(kept_set), dtype=np.intp)
    est_polls = [active_polls[i] for i in keep_idx]
    est_w = weights[keep_idx]
    est_u = overlap_u[keep_idx]
    est_y = y_mat[keep_idx]
    est_obs = obs_mask[keep_idx]
    est_is_anchor = np.array(
        [is_baseline_anchor_poll(p, anchor_poll) for p in est_polls], dtype=bool
    )

    house_effects, ref_set = estimate_house_effects(
        est_polls,
        est_w,
        est_y,
        est_obs,
        parties,
        ratings_map=ratings_map,
        hyperparams=hyperparams,
        reference_pollsters=reference_pollsters,
        center_house_effects=not is_tracker,
        anchor_poll=anchor_poll,
    )

    # Subtract estimated house effects to form de-biased observations
    adj_y = est_y.copy()
    for i, poll in enumerate(est_polls):
        he = {} if est_is_anchor[i] else house_effects.get(poll.pollster, {})
        for col, party in enumerate(parties):
            if est_obs[i, col]:
                adj_y[i, col] = max(0.0, min(1.0, adj_y[i, col] - he.get(party, 0.0)))

    # Weighted national mean & non-sampling weighted variance at as_of
    k = len(parties)
    mean_vec = np.zeros(k, dtype=np.float64)
    var_vec = np.zeros(k, dtype=np.float64)
    n_eff_global = float((est_w.sum() ** 2) / max(1e-12, float(np.sum(est_w**2))))

    for col in range(k):
        m = est_obs[:, col] & ~np.isnan(adj_y[:, col])
        if not np.any(m):
            continue
        ws_raw = est_w[m]
        ys = adj_y[m, col]
        anc_m = est_is_anchor[m]
        if float(ws_raw.sum()) <= 1e-12:
            continue
        if ys.size >= 2 and (ys.size >= 3 or bool(np.any(anc_m))):
            ref_mu = _weighted_median(ys, ws_raw)
            abs_dev = np.abs(ys - ref_mu)
            rob_mult = np.where(
                (~anc_m) & (abs_dev > _KERNEL_OUTLIER_THRESHOLD),
                (_KERNEL_OUTLIER_THRESHOLD / np.maximum(abs_dev, _KERNEL_OUTLIER_THRESHOLD)) ** 2,
                1.0,
            )
            ws = ws_raw * rob_mult
        else:
            ws = ws_raw
        w_sum = float(ws.sum())
        if w_sum <= 1e-12:
            continue
        mu = float(np.sum(ws * ys) / w_sum)
        mean_vec[col] = mu

        # Weighted empirical dispersion + theoretical SRS floor + blackout RW drift
        w_sq = float(np.sum(ws**2))
        n_eff_k = (w_sum * w_sum) / max(1e-12, w_sq)
        srs_var = max(1e-6, mu * max(0.0, 1.0 - mu) / max(400.0, n_eff_k * 900.0))
        emp_var = float(np.sum(ws * (ys - mu) ** 2) / w_sum) / max(1e-12, n_eff_k * 0.45)
        days_gap = max(0, (t_elec - as_of).days)
        # Convert ALR random-walk daily variance into linear probability variance approx: (p(1-p))^2
        logit_scale = max(1e-4, (mu * max(0.0, 1.0 - mu)) ** 2)
        rw_var = float(days_gap) * hyperparams.state_space_rw_var_per_day * logit_scale * 0.35
        var_vec[col] = max(srs_var + rw_var, 0.5 * srs_var + 0.5 * emp_var + rw_var)

    # Rescale cleanly if tracked parties exceed allowable valid candidacy share
    max_cand_share = max(0.0, 1.0 - blank_share - _MIN_OTHER_SHARE)
    tracked_sum = float(mean_vec.sum())
    if tracked_sum > max_cand_share and tracked_sum > 0.0:
        mean_vec *= max_cand_share / tracked_sum

    otros_share = max(0.0, (1.0 - blank_share) - float(mean_vec.sum()))
    full_parties = (*parties, "OTROS") if "OTROS" not in parties else parties
    mean_shares = {parties[col]: float(mean_vec[col]) for col in range(k)}
    sd_shares = {parties[col]: float(math.sqrt(var_vec[col])) for col in range(k)}
    if "OTROS" not in mean_shares:
        mean_shares["OTROS"] = otros_share
        sd_shares["OTROS"] = 0.0045

    # Pairwise observed covariance structure over tracked parties + zero-sum OTROS column
    sd_arr = np.array([sd_shares[p] for p in full_parties], dtype=np.float64)
    cov_shares = np.diag(sd_arr**2)
    if est_y.shape[0] >= 5 and k >= 2:
        for a in range(k):
            for b in range(a + 1, k):
                both = (
                    est_obs[:, a]
                    & est_obs[:, b]
                    & ~np.isnan(adj_y[:, a])
                    & ~np.isnan(adj_y[:, b])
                )
                if np.sum(both) < 5:
                    continue
                ws_ab = est_w[both]
                w_sum_ab = float(ws_ab.sum())
                w_sq_ab = float(np.sum(ws_ab**2))
                if w_sum_ab <= 1e-12 or w_sq_ab <= 1e-24:
                    continue
                n_eff_ab = (w_sum_ab * w_sum_ab) / w_sq_ab
                bessel = n_eff_ab / max(1.0, n_eff_ab - 1.0) if n_eff_ab > 1.5 else 1.0
                ws_norm = ws_ab / w_sum_ab
                ra = adj_y[both, a] - float(np.sum(ws_norm * adj_y[both, a]))
                rb = adj_y[both, b] - float(np.sum(ws_norm * adj_y[both, b]))
                va = float(np.sum(ws_norm * ra * ra)) * bessel
                vb = float(np.sum(ws_norm * rb * rb)) * bessel
                cab = float(np.sum(ws_norm * ra * rb)) * bessel
                denom_ab = math.sqrt(max(1e-12, va * vb))
                corr = max(-0.7, min(0.7, cab / denom_ab))
                val_cov = 0.5 * corr * sd_arr[a] * sd_arr[b]
                cov_shares[a, b] = val_cov
                cov_shares[b, a] = val_cov

    if "OTROS" not in parties:
        otros_idx = len(full_parties) - 1
        cross_otros = -cov_shares[:k, :k].sum(axis=0)
        cov_shares[otros_idx, :k] = cross_otros
        cov_shares[:k, otros_idx] = cross_otros
        cov_shares[otros_idx, otros_idx] = max(1e-6, float(cov_shares[:k, :k].sum()))
        sd_shares["OTROS"] = float(math.sqrt(cov_shares[otros_idx, otros_idx]))

    # Build daily trend ribbon for UI / diagnostics over final trend_days up to as_of
    raw_trend_start = (
        date.min
        if (as_of - date.min).days <= max(0, int(trend_days))
        else as_of - timedelta(days=max(0, int(trend_days)))
    )
    trend_start = (
        max(raw_trend_start, ELECTION_DATE_2026)
        if is_tracker and as_of >= ELECTION_DATE_2026
        else raw_trend_start
    )
    span_days = max(0, (as_of - trend_start).days)
    if span_days <= 30:
        grid_dates = [trend_start + timedelta(days=d) for d in range(span_days + 1)]
    else:
        n_grid = max(15, span_days // 3 + 1)
        grid_dates = [
            trend_start + timedelta(days=round(i * span_days / max(1, n_grid - 1)))
            for i in range(n_grid)
        ]
        if grid_dates[-1] != as_of:
            grid_dates[-1] = as_of

    est_ords = np.array([p.midpoint_date.toordinal() for p in est_polls], dtype=np.float64)
    grid_ords = np.array([d.toordinal() for d in grid_dates], dtype=np.float64)
    # Include polls inside trend window for UI plotting (use est_polls overlap weights)
    ribbon_parties = list(parties[: min(8, len(parties))])
    trend_parties: dict[str, dict[str, list[float]]] = {
        p: {"mean": [], "p10": [], "p90": []} for p in ribbon_parties
    }
    # Re-multiply sample * quality * herding * overlap without global recency once outside loop
    base_q = np.array(
        [
            _non_recency_poll_weight(
                p,
                float(est_u[i]),
                ratings_map,
                hyperparams,
                anchor_poll=anchor_poll,
            )
            for i, p in enumerate(est_polls)
        ],
        dtype=np.float64,
    )
    for di, g_ord in enumerate(grid_ords):
        dt = g_ord - est_ords
        # Strictly causal up to each plotted date for faithful historical campaign trace
        causal = est_ords <= g_ord
        k_t = np.where(causal, np.exp(-0.5 * (np.abs(dt) / 9.0) ** 2), 0.0)
        w_t = k_t * base_q
        for p in ribbon_parties:
            col = parties.index(p)
            m = est_obs[:, col] & (w_t > 1e-8)
            if not np.any(m):
                if di > 0:
                    prev_m = trend_parties[p]["mean"][-1]
                    prev_lo = trend_parties[p]["p10"][-1]
                    prev_hi = trend_parties[p]["p90"][-1]
                else:
                    # Before the first poll in the window, anchor on the earliest poll(s)
                    # rather than leaking the future end-of-window mean backward.
                    col_mask = est_obs[:, col] & (base_q > 1e-8)
                    if np.any(col_mask):
                        e_ord = float(np.min(est_ords[col_mask]))
                        e_m = col_mask & (est_ords <= e_ord + 1e-9)
                        ws_e = base_q[e_m]
                        ys_e = adj_y[e_m, col]
                        prev_m = float(np.sum(ws_e * ys_e) / max(1e-12, float(ws_e.sum())))
                        se_e = math.sqrt(max(1.2e-5, prev_m * (1.0 - prev_m) / 2500.0))
                        prev_lo = max(0.0, prev_m - 1.28155 * se_e)
                        prev_hi = min(1.0, prev_m + 1.28155 * se_e)
                    else:
                        prev_m = mean_shares[p]
                        prev_lo = max(0.0, prev_m - 0.015)
                        prev_hi = min(1.0, prev_m + 0.015)
                trend_parties[p]["mean"].append(round(prev_m, 5))
                trend_parties[p]["p10"].append(round(prev_lo, 5))
                trend_parties[p]["p90"].append(round(prev_hi, 5))
                continue
            ws = w_t[m]
            ys = adj_y[m, col]
            mu_t = float(np.sum(ws * ys) / np.sum(ws))
            n_eff_t = float(ws.sum() ** 2 / max(1e-12, float(np.sum(ws**2))))
            disp = float(np.sum(ws * (ys - mu_t) ** 2) / ws.sum())
            se_t = math.sqrt(max(disp / max(1.0, n_eff_t), mu_t * (1.0 - mu_t) / 2500.0) + 1.2e-5)
            trend_parties[p]["mean"].append(round(mu_t, 5))
            trend_parties[p]["p10"].append(round(max(0.0, mu_t - 1.28155 * se_t), 5))
            trend_parties[p]["p90"].append(round(min(1.0, mu_t + 1.28155 * se_t), 5))

    poll_diags: list[dict[str, Any]] = []
    scatter_polls: list[dict[str, Any]] = []
    real_polls_count = 0
    for i, poll in enumerate(est_polls):
        if est_is_anchor[i]:
            continue
        real_polls_count += 1
        diag_row = {
            "pollster": poll.pollster,
            "media": poll.media,
            "fieldwork_start": poll.fieldwork_start.isoformat(),
            "fieldwork_end": poll.fieldwork_end.isoformat(),
            "midpoint_date": poll.midpoint_date.isoformat(),
            "sample_size": poll.sample_size,
            "is_cis": poll.is_cis,
            "overlap_penalty": round(float(est_u[i]), 4),
            "weight": round(float(est_w[i]), 4),
        }
        poll_diags.append(diag_row)
        if poll.midpoint_date >= trend_start:
            pts = {
                parties[col]: round(float(adj_y[i, col]), 5)
                for col in range(min(8, len(parties)))
                if est_obs[i, col]
            }
            scatter_polls.append(
                {
                    "date": poll.midpoint_date.isoformat(),
                    "pollster": poll.pollster,
                    "is_cis": poll.is_cis,
                    "shares": pts,
                }
            )

    return Stage1Result(
        as_of_date=as_of,
        target_election_date=t_elec,
        engine="kernel",
        parties=full_parties,
        mean_shares=mean_shares,
        blank_share=blank_share,
        sd_shares=sd_shares,
        cov_shares=cov_shares,
        house_effects=house_effects,
        reference_pollsters=ref_set,
        n_polls_used=real_polls_count,
        n_effective_polls=n_eff_global,
        exclude_cis_headline=exclude_cis_headline,
        poll_diagnostics=sorted(poll_diags, key=lambda d: d["weight"], reverse=True)[:80],
        trend_series={
            "dates": [d.isoformat() for d in grid_dates],
            "parties": trend_parties,
            "polls": scatter_polls,
        },
    )
