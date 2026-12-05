"""Stage 1B: Dynamic Additive Log-Ratio (ALR) State-Space Poll Smoother.

Models latent national multiparty support in Additive Log-Ratio (ALR) coordinates
relative to ``OTROS`` with daily random-walk innovation variance ``sigma_rw^2``:

- Handles partial party reporting (missing minor/regional columns) via selector
  rows ``C_i`` without zero-imputation distortion.
- Supports combined ``FA_FV`` measurements directly as ``pi_FA + pi_COMPROMIS_FV``
  in the measurement Jacobian ``H_i = C_i @ J(x_t)``.
- Propagates latent variance monotonically across gaps and across the
  Nov 24–28 LOREG Art. 69.7 poll blackout window to election day.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from datetime import date, timedelta
from typing import Final

import numpy as np

from elecciones.config import (
    CURRENT_TRACKER_CYCLE_ID,
    DEFAULT_HYPERPARAMETERS,
    ELECTION_DATE_2026,
    ModelHyperparameters,
)
from elecciones.models.kernel_aggregator import (
    _UNRATED_CIS_QUAL,
    _UNRATED_NON_CIS_QUAL,
    DEFAULT_NATIONAL_BLANK_SHARE,
    Stage1Result,
    _infer_tracked_parties,
    _merge_anchor_poll,
    _non_recency_poll_weight,
    aggregate_kernel,
    compute_wave_overlap_penalties,
    filter_polls_as_of,
    is_baseline_anchor_poll,
    resolve_target_election_date,
)
from elecciones.schemas import PollRecord, PollsterRatingRecord

_MAX_STATE_SPACE_POLLS: Final[int] = 2_000
_HUBER_Z_THRESHOLD: Final[float] = 4.0
_HUBER_ABS_CAP: Final[float] = 0.12
_HUBER_MIN_THRESH: Final[float] = 0.025

_OBS_DIRECT_ANCHOR: Final[int] = 0
_OBS_DIRECT: Final[int] = 1
_OBS_FA_FV: Final[int] = 2
_OBS_SUMAR_PRE2024: Final[int] = 3
_OBS_SUMAR_POST2024: Final[int] = 4


def _alr_to_cand_probs(x: np.ndarray, scale: float) -> np.ndarray:
    """Convert K-vector ALR logits (wrt OTROS) into (K+1) shares summing to ``scale``."""
    mx = max(0.0, float(np.max(x)))
    ex = np.exp(x - mx)
    e0 = math.exp(-mx)
    denom = e0 + float(np.sum(ex))
    out = np.empty(x.size + 1, dtype=np.float64)
    out[:-1] = scale * (ex / denom)
    out[-1] = scale * (e0 / denom)
    return out


def _alr_jacobian_full(s_full: np.ndarray) -> np.ndarray:
    """Exact ``(K+1, K)`` Jacobian d(pi_full)/dx for ALR logits ``x in R^K``.

    ``s_full`` includes ``K`` tracked parties followed by ``OTROS`` summing to ``scale``.
    """
    k = s_full.size - 1
    scale = float(np.sum(s_full))
    p = s_full[:-1]
    inv_scale = 1.0 / max(1e-12, scale)
    j_full = np.empty((k + 1, k), dtype=np.float64)
    j_full[:-1, :] = np.diag(p) - np.outer(p, p) * inv_scale
    j_full[-1, :] = -s_full[-1] * p * inv_scale
    return j_full


def _safe_sub_days(ref: date, days: int) -> date:
    if days <= 0:
        return ref
    if (ref - date.min).days <= days:
        return date.min
    return ref - timedelta(days=days)


def _safe_add_days_clamped(ref: date, days: int) -> date:
    max_allowed = date.max - timedelta(days=1)
    if ref >= max_allowed:
        return max_allowed
    if days <= 0:
        return ref
    if (max_allowed - ref).days <= days:
        return max_allowed
    return ref + timedelta(days=days)


def _build_time_grid(
    earliest_poll: date,
    as_of: date,
    horizon_date: date,
    poll_dates: Sequence[date],
    lookback_days: int = 180,
) -> list[date]:
    """Build compact non-uniform grid clamped to safe lookback/horizon bounds."""
    eff_lookback = max(1, int(lookback_days))
    max_lookback = max(eff_lookback, 365)
    min_start = _safe_sub_days(as_of, max_lookback)
    max_horizon = _safe_add_days_clamped(as_of, 365)
    eff_as_of = min(as_of, max_horizon)
    eff_horizon = min(max(horizon_date, eff_as_of), max_horizon)

    raw_start = min(earliest_poll, _safe_sub_days(eff_as_of, eff_lookback))
    start = min(eff_as_of, max(min_start, raw_start))

    dates_set: set[date] = {start, eff_as_of, eff_horizon}
    dense_start = max(start, _safe_sub_days(eff_as_of, 50))
    cur = start
    while cur < dense_start:
        dates_set.add(cur)
        if (dense_start - cur).days <= 5:
            break
        cur += timedelta(days=5)
    cur = dense_start
    while cur <= eff_horizon:
        dates_set.add(cur)
        if cur >= eff_horizon:
            break
        cur += timedelta(days=1)
    for d in poll_dates:
        if start <= d <= eff_horizon:
            dates_set.add(d)
    return sorted(dates_set)


def smooth_state_space(  # noqa: C901 — Kalman/RTS multi-party latent state smoother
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
    lookback_days: int = 180,
    n_iter: int = 5,
    anchor_poll: PollRecord | None = None,
) -> Stage1Result:
    """Run Stage 1B Iterated Extended RTS Kalman Smoother in ALR coordinates."""
    t_elec = target_election_date or resolve_target_election_date(election_id, as_of=as_of)
    combined_polls = _merge_anchor_poll(polls, anchor_poll)
    active_polls = filter_polls_as_of(
        combined_polls, as_of, exclude_cis_headline=exclude_cis_headline
    )
    if not active_polls:
        raise ValueError(f"No polls available <= {as_of} (exclude_cis={exclude_cis_headline})")

    raw_parties = tracked_parties or _infer_tracked_parties(election_id, active_polls, as_of)
    parties = tuple(p for p in raw_parties if p != "OTROS")
    kernel_seed = aggregate_kernel(
        active_polls,
        as_of,
        election_id=election_id,
        target_election_date=t_elec,
        ratings=ratings,
        tracked_parties=parties,
        hyperparams=hyperparams,
        exclude_cis_headline=exclude_cis_headline,
        reference_pollsters=reference_pollsters,
        blank_share=blank_share,
        anchor_poll=anchor_poll,
    )

    k = len(parties)
    scale = 1.0 - blank_share
    ratings_map = {r.pollster: r for r in ratings} if ratings else {}
    house_effects = kernel_seed.house_effects
    p_idx = {p: idx for idx, p in enumerate(parties)}

    # Keep polls within lookback window for state-space smoothing, bounded for large N
    start_bound = _safe_sub_days(as_of, max(1, int(lookback_days)))
    ss_polls = [p for p in active_polls if p.midpoint_date >= start_bound]
    if not ss_polls:
        ss_polls = active_polls[-min(25, len(active_polls)) :]
    if len(ss_polls) > _MAX_STATE_SPACE_POLLS:
        anchors = [p for p in ss_polls if is_baseline_anchor_poll(p, anchor_poll)]
        tail = ss_polls[-_MAX_STATE_SPACE_POLLS:]
        tail_ids = {id(p) for p in tail}
        ss_polls = [*(a for a in anchors if id(a) not in tail_ids), *tail]

    earliest_poll = min(p.midpoint_date for p in ss_polls)
    max_horizon = _safe_add_days_clamped(as_of, 365)
    eff_as_of = min(as_of, max_horizon)
    eval_date = min(t_elec if t_elec >= earliest_poll else eff_as_of, max_horizon)
    horizon_date = min(max(eff_as_of, eval_date), max_horizon)

    overlap_u = compute_wave_overlap_penalties(ss_polls, anchor_poll=anchor_poll)
    grid = _build_time_grid(
        earliest_poll,
        as_of,
        horizon_date,
        [p.midpoint_date for p in ss_polls],
        lookback_days=lookback_days,
    )
    clamped_eval_date = min(max(eval_date, grid[0]), grid[-1])
    if clamped_eval_date not in grid:
        grid = sorted({*grid, clamped_eval_date})
    grid_ord = [d.toordinal() for d in grid]
    ord_to_t = {o: idx for idx, o in enumerate(grid_ord)}
    n_t = len(grid)
    eval_idx = ord_to_t[clamped_eval_date.toordinal()]

    # Build sparse measurement specs (C_i, y_i, delta_i, n_eff, eff_weight, kinds_i, is_anchor)
    polls_at_t: dict[
        int, list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray, bool]]
    ] = defaultdict(list)

    obs_scale_sq = hyperparams.state_space_obs_scale ** 2
    for pi, poll in enumerate(ss_polls):
        t_step = ord_to_t.get(poll.midpoint_date.toordinal())
        if t_step is None:
            continue
        is_anchor = is_baseline_anchor_poll(poll, anchor_poll)
        cap = (
            hyperparams.sample_size_cap_cis
            if poll.is_cis
            else (20_000 if is_anchor else hyperparams.sample_size_cap_general)
        )
        n_eff = float(max(100, min(poll.sample_size or 1000, cap)))
        rating = ratings_map.get(poll.pollster)
        if is_anchor:
            qual = 1.6
        elif rating is not None:
            qual = max(0.10, rating.grade_weight) * max(0.25, rating.herding_penalty)
        else:
            qual = _UNRATED_CIS_QUAL if poll.is_cis else _UNRATED_NON_CIS_QUAL
        eff_weight = max(0.02, float(overlap_u[pi]) * qual)

        he = {} if is_anchor else house_effects.get(poll.pollster, {})
        c_rows: list[np.ndarray] = []
        y_vals: list[float] = []
        d_vals: list[float] = []
        kind_vals: list[int] = []
        has_explicit_fa_or_fv = "FA" in poll.party_shares or "FA_FV" in poll.party_shares

        for party, raw_share in poll.party_shares.items():
            if party in p_idx:
                col = p_idx[party]
                row = np.zeros(k, dtype=np.float64)
                row[col] = 1.0
                c_rows.append(row)
                y_vals.append(raw_share)
                d_vals.append(he.get(party, 0.0))
                kind_vals.append(_OBS_DIRECT_ANCHOR if is_anchor else _OBS_DIRECT)
            elif party == "FA_FV" and "FA" in p_idx and "COMPROMIS_FV" in p_idx:
                if "FA" not in poll.party_shares and "COMPROMIS_FV" not in poll.party_shares:
                    row = np.zeros(k, dtype=np.float64)
                    row[p_idx["FA"]] = 1.0
                    row[p_idx["COMPROMIS_FV"]] = 1.0
                    c_rows.append(row)
                    y_vals.append(raw_share)
                    d_vals.append(he.get("FA", 0.0) + he.get("COMPROMIS_FV", 0.0))
                    kind_vals.append(_OBS_FA_FV)
            elif party == "SUMAR" and not has_explicit_fa_or_fv and "FA" in p_idx:
                row = np.zeros(k, dtype=np.float64)
                row[p_idx["FA"]] = 1.0
                include_fv = "COMPROMIS_FV" in p_idx and "COMPROMIS_FV" not in poll.party_shares
                if include_fv:
                    row[p_idx["COMPROMIS_FV"]] = 1.0
                if poll.fieldwork_end < date(2024, 1, 1):
                    # Conserve 100% of pre-2024 Sumar coalition mass when Podemos/Adelante absent
                    include_pod = "PODEMOS" in p_idx and "PODEMOS" not in poll.party_shares
                    include_ad = "ADELANTE" in p_idx and "ADELANTE" not in poll.party_shares
                    if include_pod:
                        row[p_idx["PODEMOS"]] = 1.0
                    if include_ad:
                        row[p_idx["ADELANTE"]] = 1.0
                    d_sum = he.get("FA", 0.0) + (
                        he.get("COMPROMIS_FV", 0.0) if include_fv else 0.0
                    )
                    if include_pod:
                        d_sum += he.get("PODEMOS", 0.0)
                    if include_ad:
                        d_sum += he.get("ADELANTE", 0.0)
                    c_rows.append(row)
                    y_vals.append(raw_share)
                    d_vals.append(d_sum)
                    kind_vals.append(_OBS_SUMAR_PRE2024)
                else:
                    c_rows.append(row)
                    y_vals.append(raw_share)
                    d_vals.append(
                        he.get("FA", 0.0) + (he.get("COMPROMIS_FV", 0.0) if include_fv else 0.0)
                    )
                    kind_vals.append(_OBS_SUMAR_POST2024)

        if c_rows:
            polls_at_t[t_step].append(
                (
                    np.vstack(c_rows),
                    np.asarray(y_vals, dtype=np.float64),
                    np.asarray(d_vals, dtype=np.float64),
                    n_eff,
                    eff_weight,
                    np.asarray(kind_vals, dtype=np.int8),
                    is_anchor,
                )
            )

    # Fixed initial ALR prior (mu_0) from quality-weighted earliest-window seed kept invariant
    otros_0 = max(1e-4, kernel_seed.mean_shares.get("OTROS", 0.02))
    x_init = np.array(
        [math.log(max(1e-4, kernel_seed.mean_shares[p]) / otros_0) for p in parties],
        dtype=np.float64,
    )
    earliest_n = min(8, len(ss_polls))
    if earliest_n > 0:
        early_sum = np.zeros(k, dtype=np.float64)
        early_w = np.zeros(k, dtype=np.float64)
        for ei in range(earliest_n):
            ep = ss_polls[ei]
            ep_w = max(
                1e-4,
                _non_recency_poll_weight(
                    ep,
                    float(overlap_u[ei]),
                    ratings_map,
                    hyperparams,
                    anchor_poll=anchor_poll,
                ),
            )
            ep_is_anchor = is_baseline_anchor_poll(ep, anchor_poll)
            for col, p_name in enumerate(parties):
                if p_name in ep.party_shares:
                    val = ep.party_shares[p_name]
                    seed_p = kernel_seed.mean_shares[p_name]
                    if not ep_is_anchor and abs(val - seed_p) > _HUBER_ABS_CAP:
                        continue
                    early_sum[col] += ep_w * val
                    early_w[col] += ep_w
        early_tracked_sum = float(
            np.sum(np.where(early_w > 0.0, early_sum / np.maximum(1e-12, early_w), 0.0))
        )
        early_otros = max(1e-4, scale - early_tracked_sum)
        mu0_vals = np.array(
            [
                math.log(
                    max(
                        1e-4,
                        (early_sum[c] / early_w[c])
                        if early_w[c] > 0.0
                        else kernel_seed.mean_shares[parties[c]],
                    )
                    / early_otros
                )
                for c in range(k)
            ],
            dtype=np.float64,
        )
        x_prior_0 = 0.5 * x_init + 0.5 * mu0_vals
    else:
        x_prior_0 = x_init.copy()
    x_nom = np.tile(x_init, (n_t, 1))

    rw_var_day = hyperparams.state_space_rw_var_per_day
    p0 = np.eye(k, dtype=np.float64) * 0.25
    eye_k = np.eye(k, dtype=np.float64)

    x_filt = np.zeros((n_t, k), dtype=np.float64)
    p_filt = np.zeros((n_t, k, k), dtype=np.float64)
    x_pred = np.zeros((n_t, k), dtype=np.float64)
    p_pred = np.zeros((n_t, k, k), dtype=np.float64)

    for _it in range(n_iter):
        for t in range(n_t):
            if t == 0:
                xp = x_prior_0
                pp = p0
            else:
                dt = max(1.0, float(grid_ord[t] - grid_ord[t - 1]))
                xp = x_filt[t - 1]
                pp = p_filt[t - 1] + (dt * rw_var_day) * eye_k

            x_pred[t] = xp
            p_pred[t] = 0.5 * (pp + pp.T)

            x_lin = x_nom[t]
            s_full_lin = _alr_to_cand_probs(x_lin, scale)
            j_top = _alr_jacobian_full(s_full_lin)[:-1, :]
            pi_top_lin = s_full_lin[:-1]

            obs_list = polls_at_t.get(t)
            if not obs_list:
                x_filt[t] = xp
                p_filt[t] = p_pred[t]
                continue

            pp_inv = np.linalg.inv(p_pred[t] + 1e-10 * eye_k)
            info_mat = pp_inv.copy()
            info_rhs = pp_inv @ xp
            for (
                c_mat,
                y_obs,
                d_off,
                poll_n_eff,
                poll_eff_w,
                kinds_arr,
                poll_is_anchor,
            ) in obs_list:
                h_mat = c_mat @ j_top
                pi_obs = c_mat @ pi_top_lin
                p_floor = np.where(kinds_arr >= _OBS_FA_FV, 0.005, 0.004)
                p_safe = np.clip(pi_obs, p_floor, 0.95)
                srs = (p_safe * (1.0 - p_safe)) / max(100.0, poll_n_eff)

                raw_var = np.empty_like(srs)
                w_scale = np.full_like(srs, poll_eff_w)
                m_anc = kinds_arr == _OBS_DIRECT_ANCHOR
                m_dir = (kinds_arr == _OBS_DIRECT) | (kinds_arr == _OBS_FA_FV)
                m_pre = kinds_arr == _OBS_SUMAR_PRE2024
                m_post = kinds_arr == _OBS_SUMAR_POST2024
                if np.any(m_anc):
                    raw_var[m_anc] = srs[m_anc]
                if np.any(m_dir):
                    raw_var[m_dir] = srs[m_dir] + obs_scale_sq * (p_safe[m_dir] + 0.03) ** 1.1
                if np.any(m_pre):
                    raw_var[m_pre] = srs[m_pre] + obs_scale_sq * 0.25
                    w_scale[m_pre] = 0.65 * poll_eff_w
                if np.any(m_post):
                    raw_var[m_post] = srs[m_post] + obs_scale_sq * (
                        (p_safe[m_post] + 0.03) ** 1.1 + 0.08
                    )
                    w_scale[m_post] = 0.75 * poll_eff_w

                var_vec = raw_var / np.maximum(1e-6, w_scale)
                pred_y = pi_obs + d_off
                if not poll_is_anchor:
                    resid_abs = np.abs(y_obs - pred_y)
                    sigma_raw = np.sqrt(np.maximum(1e-9, raw_var))
                    thresh = np.maximum(
                        _HUBER_MIN_THRESH,
                        np.minimum(_HUBER_Z_THRESHOLD * sigma_raw, _HUBER_ABS_CAP),
                    )
                    over = resid_abs > thresh
                    if np.any(over):
                        ratio = resid_abs[over] / thresh[over]
                        var_vec[over] *= ratio * ratio * ratio

                r_inv = 1.0 / np.maximum(1e-9, var_vec)
                y_eff = y_obs - pred_y + h_mat @ x_lin
                hw = h_mat.T * r_inv[None, :]
                info_mat += hw @ h_mat
                info_rhs += hw @ y_eff

            pf = np.linalg.inv(0.5 * (info_mat + info_mat.T) + 1e-10 * eye_k)
            pf = 0.5 * (pf + pf.T)
            xf = pf @ info_rhs
            x_filt[t] = xf
            p_filt[t] = pf

        # Rauch-Tung-Striebel backward pass
        x_smooth = np.zeros_like(x_filt)
        p_smooth = np.zeros_like(p_filt)
        x_smooth[-1] = x_filt[-1]
        p_smooth[-1] = p_filt[-1]
        for t in range(n_t - 2, -1, -1):
            p_next_inv = np.linalg.inv(p_pred[t + 1] + 1e-10 * eye_k)
            gain = p_filt[t] @ p_next_inv
            x_smooth[t] = x_filt[t] + gain @ (x_smooth[t + 1] - x_pred[t + 1])
            ps = p_filt[t] + gain @ (p_smooth[t + 1] - p_pred[t + 1]) @ gain.T
            p_smooth[t] = 0.5 * (ps + ps.T)

        if _it < n_iter - 1:
            x_nom = 0.25 * x_nom + 0.75 * x_smooth

    # Evaluate at clamped_eval_date, preventing unbounded post-election diffusion
    x_eval = x_smooth[eval_idx]
    p_eval_alr = p_smooth[eval_idx]
    extra_days = min(365, max(0, (clamped_eval_date - grid[eval_idx]).days))
    if extra_days > 0:
        p_eval_alr = p_eval_alr + float(extra_days) * rw_var_day * eye_k

    s_final = _alr_to_cand_probs(x_eval, scale)
    j_full = _alr_jacobian_full(s_final)
    cov_shares = j_full @ p_eval_alr @ j_full.T
    cov_shares = 0.5 * (cov_shares + cov_shares.T)

    full_parties = (*parties, "OTROS")
    mean_shares = {full_parties[i]: float(s_final[i]) for i in range(len(full_parties))}
    sd_shares = {
        full_parties[i]: float(math.sqrt(max(1e-12, cov_shares[i, i])))
        for i in range(len(full_parties))
    }

    # Trend series over trailing 100 days (clamped to >= 29-N in tracker mode)
    raw_trend_start = _safe_sub_days(as_of, 100)
    trend_start = (
        max(raw_trend_start, ELECTION_DATE_2026)
        if election_id == CURRENT_TRACKER_CYCLE_ID and as_of >= ELECTION_DATE_2026
        else raw_trend_start
    )
    ribbon_parties = list(parties[: min(8, len(parties))])
    t_indices = [i for i, d in enumerate(grid) if trend_start <= d <= as_of]
    if len(t_indices) > 36:
        step = max(1, len(t_indices) // 35)
        kept = t_indices[::step]
        if kept[-1] != t_indices[-1]:
            kept.append(t_indices[-1])
        t_indices = kept

    trend_parties: dict[str, dict[str, list[float]]] = {
        p: {"mean": [], "p10": [], "p90": []} for p in ribbon_parties
    }
    for ti in t_indices:
        s_t = _alr_to_cand_probs(x_smooth[ti], scale)
        j_t = _alr_jacobian_full(s_t)
        cov_t = j_t @ p_smooth[ti] @ j_t.T
        for p in ribbon_parties:
            col = parties.index(p)
            mu = float(s_t[col])
            se = math.sqrt(max(1e-10, float(cov_t[col, col])))
            trend_parties[p]["mean"].append(round(mu, 5))
            trend_parties[p]["p10"].append(round(max(0.0, mu - 1.28155 * se), 5))
            trend_parties[p]["p90"].append(round(min(1.0, mu + 1.28155 * se), 5))

    days_to_elec = (t_elec - as_of).days
    half_life = (
        hyperparams.half_life_quiet_days
        if election_id == CURRENT_TRACKER_CYCLE_ID or days_to_elec > 60
        else hyperparams.half_life_campaign_days
    )
    decay_rate = math.log(2.0) / max(1.0, half_life)
    ss_w = np.array(
        [
            math.exp(-decay_rate * max(0.0, float((as_of - p.midpoint_date).days)))
            * _non_recency_poll_weight(
                p,
                float(overlap_u[pi]),
                ratings_map,
                hyperparams,
                anchor_poll=anchor_poll,
            )
            for pi, p in enumerate(ss_polls)
        ],
        dtype=np.float64,
    )
    w_sum_ss = float(ss_w.sum())
    w_sq_ss = float(np.sum(ss_w**2))
    n_eff = float((w_sum_ss * w_sum_ss) / max(1e-12, w_sq_ss)) if w_sum_ss > 0.0 else 1.0
    n_real_ss = sum(1 for p in ss_polls if not is_baseline_anchor_poll(p, anchor_poll))

    return Stage1Result(
        as_of_date=as_of,
        target_election_date=t_elec,
        engine="state_space",
        parties=full_parties,
        mean_shares=mean_shares,
        blank_share=blank_share,
        sd_shares=sd_shares,
        cov_shares=cov_shares,
        house_effects=house_effects,
        reference_pollsters=kernel_seed.reference_pollsters,
        n_polls_used=n_real_ss,
        n_effective_polls=n_eff,
        exclude_cis_headline=exclude_cis_headline,
        poll_diagnostics=kernel_seed.poll_diagnostics,
        trend_series={
            "dates": [grid[ti].isoformat() for ti in t_indices],
            "parties": trend_parties,
            "polls": kernel_seed.trend_series.get("polls", []),
        },
    )
