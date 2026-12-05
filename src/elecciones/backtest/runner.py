"""Out-of-sample Leave-One-Election-Out Cross-Validation & Uncertainty Calibration.

Evaluates Stage 1 (Kernel, State-Space, Ensemble), Stage 2 (Historical Multinomial-Logit + IPF),
and Stage 3 (Hierarchical Nat + CCAA + Prov Student-t Simulation) across all 5 historical
Congress elections (``2015-12``, ``2016-06``, ``2019-04``, ``2019-11``, ``2023-07`` = 260 races,
1,750 seats) at pre-election horizons ``T-15d``, ``T-6d``, and ``T-1d``.

Calibrates hierarchical Student-t shock scales and Stage 1 ensemble weights empirically
and writes ``data/outputs/backtest_summary.json``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np

from elecciones.config import (
    BACKTEST_DEFAULT_N_SIMS,
    BLACKOUT_CUTOFF_DATE_2026,
    DEFAULT_HYPERPARAMETERS,
    HISTORICAL_ELECTION_DATES,
    SIMULATION_SEED,
    ModelHyperparameters,
    get_elections_dir,
    get_metadata_dir,
    get_outputs_dir,
    get_polls_dir,
)
from elecciones.ingest.elections import load_congress_results
from elecciones.ingest.wikipedia import load_national_polls
from elecciones.models.covariance import (
    HierarchicalCovarianceConfig,
    estimate_empirical_error_hierarchy,
    load_calibrated_config,
    run_hierarchical_monte_carlo,
)
from elecciones.models.ensemble import combine_stage1_results, run_stage1
from elecciones.models.kernel_aggregator import Stage1Result, filter_polls_as_of
from elecciones.models.pollster_ratings import compute_pollster_ratings
from elecciones.models.provincial import Stage2Projection, project_historical_provinces
from elecciones.schemas import (
    BacktestSummary,
    ConstituencyElectionResult,
    ModelBacktestMetrics,
    TierCalibrationBucket,
    classify_seat_tier,
    load_constituencies_catalog,
)


@dataclass(frozen=True, slots=True)
class _CaseCache:
    election_id: str
    horizon_days: int
    as_of: Any
    actual_by_cpro: dict[str, ConstituencyElectionResult]
    kernel_s1: Stage1Result
    ss_s1: Stage1Result
    kernel_s2: Stage2Projection
    ss_s2: Stage2Projection


def _score_simulated_projection(
    proj: Stage2Projection,
    stage1_res: Stage1Result,
    actual_by_cpro: Mapping[str, ConstituencyElectionResult],
    cov_cfg: HierarchicalCovarianceConfig,
    *,
    n_sims: int,
    seed: int,
    hyperparams: ModelHyperparameters,
) -> tuple[
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[int],
    list[int],
    list[int],
    list[int],
    list[int],
    list[int],
    list[int],
    list[int],
    dict[str, list[int]],
]:
    """Run Stage 3 MC on one historical election+horizon and return pointwise diagnostics."""
    sim = run_hierarchical_monte_carlo(
        proj,
        stage1_result=stage1_res,
        config=cov_cfg,
        n_sims=n_sims,
        seed=seed,
        hyperparams=hyperparams,
        n_workers=1,
    )
    party_ids = proj.party_ids
    n_c = len(proj.cpros)
    n_p = len(party_ids)

    # Actual provincial matrices aligned to proj.party_ids
    act_seats_mat = np.zeros((n_c, n_p), dtype=np.int32)
    act_share_mat = np.zeros((n_c, n_p), dtype=np.float64)
    act_votes_tot = np.zeros(n_p, dtype=np.float64)
    tot_valid = 0.0
    for i, cpro in enumerate(proj.cpros):
        ar = actual_by_cpro[cpro]
        val_i = max(1.0, float(ar.validos))
        tot_valid += float(ar.validos)
        for j, pid in enumerate(party_ids):
            v_ij = float(ar.party_votes.get(pid, 0))
            act_seats_mat[i, j] = int(ar.party_seats.get(pid, 0))
            act_share_mat[i, j] = v_ij / val_i
            act_votes_tot[j] += v_ij

    # 1) Uncensored National vote share MAE (pp) & continuous 80%/95% vote coverage
    vote_errs: list[float] = []
    cov80_nat_votes: list[int] = []
    cov95_nat_votes: list[int] = []
    for pid in stage1_res.parties:
        if pid == "OTROS" or pid not in party_ids:
            continue
        j = party_ids.index(pid)
        act_share = act_votes_tot[j] / max(1.0, tot_valid)
        act_pct = act_share * 100.0
        pred_pct = float(stage1_res.mean_shares.get(pid, 0.0)) * 100.0
        if max(act_pct, pred_pct) < 0.8:
            continue
        vote_errs.append(abs(pred_pct - act_pct))
        nq = np.percentile(sim.national_shares[:, j], [2.5, 10.0, 90.0, 97.5])
        cov80_nat_votes.append(1 if float(nq[1]) <= act_share <= float(nq[2]) else 0)
        cov95_nat_votes.append(1 if float(nq[0]) <= act_share <= float(nq[3]) else 0)

    # 2) Provincial vote MAE/coverage, seat MAE/coverage, and uncensored full-slot Brier/LogLoss
    briers: list[float] = []
    log_losses: list[float] = []
    prov_vote_errs: list[float] = []
    cov80_prov_votes: list[int] = []
    cov95_prov_votes: list[int] = []
    prov_seat_errs: list[float] = []
    cov80_prov: list[int] = []
    cov95_prov: list[int] = []
    tier_counts: dict[str, list[int]] = {
        "seguro": [0, 0],
        "probable": [0, 0],
        "en_juego": [0, 0],
        "remoto": [0, 0],
    }

    prov_means = sim.prov_seats.mean(axis=0)
    prov_q = np.percentile(sim.prov_seats, [2.5, 10.0, 90.0, 97.5], axis=0, method="nearest")

    for i in range(n_c):
        m_c = int(proj.seats_vec[i])
        for j in range(n_p):
            if not proj.active_mask[i, j]:
                continue
            pid = party_ids[j]
            if pid == "OTROS":
                continue

            act_sv = float(act_share_mat[i, j])
            pred_sv = float(sim.prov_share_mean[i, j])
            if max(act_sv, pred_sv) >= 0.008:
                prov_vote_errs.append(abs(pred_sv - act_sv) * 100.0)
                p10_v = float(sim.prov_share_p10[i, j])
                p90_v = float(sim.prov_share_p90[i, j])
                p25_v = float(sim.prov_share_p2_5[i, j])
                p97_v = float(sim.prov_share_p97_5[i, j])
                cov80_prov_votes.append(1 if p10_v <= act_sv <= p90_v else 0)
                cov95_prov_votes.append(1 if p25_v <= act_sv <= p97_v else 0)

            act_s = int(act_seats_mat[i, j])
            pred_m = float(prov_means[i, j])
            lo95 = int(prov_q[0, i, j])
            lo80 = int(prov_q[1, i, j])
            hi80 = int(prov_q[2, i, j])
            hi95 = int(prov_q[3, i, j])

            if act_s > 0 or hi95 > 0 or pred_m >= 0.08:
                prov_seat_errs.append(abs(pred_m - float(act_s)))
                cov80_prov.append(1 if lo80 <= act_s <= hi80 else 0)
                cov95_prov.append(1 if lo95 <= act_s <= hi95 else 0)

            # Uncensored strictly proper full-slot Brier & LogLoss over all k in 1..m_c
            col_draws = sim.prov_seats[:, i, j]
            for k in range(1, m_c + 1):
                p_exc = float(np.mean(col_draws >= k))
                y = 1.0 if act_s >= k else 0.0
                briers.append((p_exc - y) ** 2)
                p_clip = max(1e-4, min(1.0 - 1e-4, p_exc))
                log_losses.append(-(y * math.log(p_clip) + (1.0 - y) * math.log(1.0 - p_clip)))

                tier = classify_seat_tier(p_exc)
                if tier is not None and tier in tier_counts:
                    tier_counts[tier][0] += 1
                    if act_s >= k:
                        tier_counts[tier][1] += 1

    # 3) National seat MAE and 80%/95% coverage over competitive national parties
    act_nat_seats = act_seats_mat.sum(axis=0)
    nat_means = sim.national_seats.mean(axis=0)
    nat_q = np.percentile(sim.national_seats, [2.5, 10.0, 90.0, 97.5], axis=0, method="nearest")
    nat_seat_errs: list[float] = []
    cov80_nat: list[int] = []
    cov95_nat: list[int] = []
    for j in range(n_p):
        act_ns = int(act_nat_seats[j])
        pred_nm = float(nat_means[j])
        lo95 = int(nat_q[0, j])
        lo80 = int(nat_q[1, j])
        hi80 = int(nat_q[2, j])
        hi95 = int(nat_q[3, j])
        if act_ns >= 1 or hi95 >= 1 or pred_nm >= 0.4:
            nat_seat_errs.append(abs(pred_nm - float(act_ns)))
            cov80_nat.append(1 if lo80 <= act_ns <= hi80 else 0)
            cov95_nat.append(1 if lo95 <= act_ns <= hi95 else 0)

    return (
        briers,
        log_losses,
        vote_errs,
        prov_vote_errs,
        prov_seat_errs,
        nat_seat_errs,
        cov80_prov,
        cov95_prov,
        cov80_nat,
        cov95_nat,
        cov80_prov_votes,
        cov95_prov_votes,
        cov80_nat_votes,
        cov95_nat_votes,
        tier_counts,
    )


def _aggregate_metrics(
    briers: Sequence[float],
    log_losses: Sequence[float],
    vote_errs: Sequence[float],
    prov_vote_errs: Sequence[float],
    prov_seat_errs: Sequence[float],
    nat_seat_errs: Sequence[float],
    cov80_prov: Sequence[int],
    cov95_prov: Sequence[int],
    cov80_nat: Sequence[int],
    cov95_nat: Sequence[int],
    cov80_prov_votes: Sequence[int],
    cov95_prov_votes: Sequence[int],
    cov80_nat_votes: Sequence[int],
    cov95_nat_votes: Sequence[int],
) -> ModelBacktestMetrics:
    def _mean(xs: Sequence[float | int], default: float = 0.0) -> float:
        return float(sum(xs) / len(xs)) if xs else default

    return ModelBacktestMetrics(
        brier_score=round(_mean(briers), 6),
        log_score=round(_mean(log_losses), 6),
        vote_mae_national=round(_mean(vote_errs), 4),
        seat_mae_provincial=round(_mean(prov_seat_errs), 4),
        seat_mae_national=round(_mean(nat_seat_errs), 4),
        coverage_80_provincial_seats=round(_mean(cov80_prov, 0.8), 4),
        coverage_95_provincial_seats=round(_mean(cov95_prov, 0.95), 4),
        coverage_80_national_seats=round(_mean(cov80_nat, 0.8), 4),
        coverage_95_national_seats=round(_mean(cov95_nat, 0.95), 4),
        vote_mae_provincial=round(_mean(prov_vote_errs), 4),
        coverage_80_provincial_votes=round(_mean(cov80_prov_votes, 0.8), 4),
        coverage_95_provincial_votes=round(_mean(cov95_prov_votes, 0.95), 4),
        coverage_80_national_votes=round(_mean(cov80_nat_votes, 0.8), 4),
        coverage_95_national_votes=round(_mean(cov95_nat_votes, 0.95), 4),
    )


def _prepare_model_pair(
    c: _CaseCache,
    model_name: str,
    hyperparams: ModelHyperparameters,
    *,
    consts: Any,
    elec_root: Path,
    meta_root: Path,
    ensemble_s2_cache: dict[tuple[str, int, float], Stage2Projection] | None = None,
) -> tuple[Stage1Result, Stage2Projection]:
    if model_name == "kernel":
        return c.kernel_s1, c.kernel_s2
    if model_name == "state_space":
        return c.ss_s1, c.ss_s2
    s1 = combine_stage1_results(
        c.kernel_s1,
        c.ss_s1,
        w_kernel=hyperparams.ensemble_weight_kernel,
        w_state_space=hyperparams.ensemble_weight_state_space,
    )
    cache_key = (c.election_id, c.horizon_days, float(hyperparams.ensemble_weight_kernel))
    if ensemble_s2_cache is not None and cache_key in ensemble_s2_cache:
        s2 = ensemble_s2_cache[cache_key]
    else:
        s2 = project_historical_provinces(
            c.election_id,
            s1.mean_shares,
            c.as_of,
            constituencies=consts,
            hyperparams=hyperparams,
            elections_dir=elec_root,
            metadata_dir=meta_root,
        )
        if ensemble_s2_cache is not None:
            ensemble_s2_cache[cache_key] = s2
    return s1, s2


def _finalize_suite_aggregates(
    all_lists: tuple[list[Any], ...],
    by_h: Mapping[int, tuple[list[Any], ...]],
    by_e: Mapping[str, tuple[list[Any], ...]],
    tier_tot: Mapping[str, Sequence[int]],
) -> tuple[
    ModelBacktestMetrics,
    dict[str, ModelBacktestMetrics],
    dict[str, TierCalibrationBucket],
    dict[str, dict[str, float]],
]:
    overall = _aggregate_metrics(*all_lists)
    per_h = {f"T-{h}d": _aggregate_metrics(*lst) for h, lst in sorted(by_h.items(), reverse=True)}
    per_el: dict[str, dict[str, float]] = {}
    for eid, lst in by_e.items():
        m = _aggregate_metrics(*lst)
        per_el[eid] = {
            "brier_score": m.brier_score,
            "log_score": m.log_score,
            "vote_mae_national": m.vote_mae_national,
            "vote_mae_provincial": m.vote_mae_provincial,
            "seat_mae_provincial": m.seat_mae_provincial,
            "seat_mae_national": m.seat_mae_national,
            "coverage_80_provincial_seats": m.coverage_80_provincial_seats,
            "coverage_95_provincial_seats": m.coverage_95_provincial_seats,
            "coverage_80_national_seats": m.coverage_80_national_seats,
            "coverage_95_national_seats": m.coverage_95_national_seats,
            "coverage_80_provincial_votes": m.coverage_80_provincial_votes,
            "coverage_95_provincial_votes": m.coverage_95_provincial_votes,
            "coverage_80_national_votes": m.coverage_80_national_votes,
            "coverage_95_national_votes": m.coverage_95_national_votes,
        }
    tier_buckets: dict[str, TierCalibrationBucket] = {}
    for t_name, pair in tier_tot.items():
        tot, hits = int(pair[0]), int(pair[1])
        hr = float(hits) / float(tot) if tot > 0 else 0.0
        tier_buckets[t_name] = TierCalibrationBucket(
            total=tot,
            hits=hits,
            hit_rate=round(hr, 4),
        )
    return overall, per_h, tier_buckets, per_el


def _calibrate_ensemble_and_scales(
    cases: Sequence[_CaseCache],
    hyperparams: ModelHyperparameters,
    *,
    consts: Any,
    elec_root: Path,
    meta_root: Path,
    cal_sims: int,
    seed: int,
    ensemble_s2_cache: dict[tuple[str, int, float], Stage2Projection] | None = None,
) -> tuple[ModelHyperparameters, HierarchicalCovarianceConfig, dict[str, float]]:
    """Empirically calibrate ensemble weights and Student-t scales on training folds."""
    mid_late = [c for c in cases if c.horizon_days in {6, 1}] or list(cases)

    def _vote_mse(w_k: float) -> float:
        errs: list[float] = []
        w_s = 1.0 - w_k
        for c in mid_late:
            act_map = c.actual_by_cpro
            tot_val = sum(float(r.validos) for r in act_map.values())
            for p in c.kernel_s1.parties:
                if p == "OTROS":
                    continue
                act_s = sum(float(r.party_votes.get(p, 0)) for r in act_map.values()) / max(
                    1.0, tot_val
                )
                pred_s = w_k * c.kernel_s1.mean_shares.get(
                    p, 0.0
                ) + w_s * c.ss_s1.mean_shares.get(p, 0.0)
                if max(act_s, pred_s) < 0.01:
                    continue
                errs.append((pred_s - act_s) ** 2)
        return float(sum(errs) / max(1, len(errs)))

    best_wk = hyperparams.ensemble_weight_kernel
    best_mse = float("inf")
    for cand_wk in (0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
        mse = _vote_mse(cand_wk)
        if mse < best_mse:
            best_mse = mse
            best_wk = cand_wk
    cal_hp = replace(
        hyperparams,
        ensemble_weight_kernel=round(best_wk, 2),
        ensemble_weight_state_space=round(1.0 - best_wk, 2),
    )

    # Step 2: Estimate ANOVA-unbiased Nat / CCAA / Prov log-ratio residual hierarchy
    min_h = min(c.horizon_days for c in cases)
    t_low_cases = [c for c in cases if c.horizon_days == min_h]
    pairs: list[tuple[Stage2Projection, Mapping[str, Any]]] = []
    for c in t_low_cases:
        _, en_s2 = _prepare_model_pair(
            c,
            "ensemble",
            cal_hp,
            consts=consts,
            elec_root=elec_root,
            meta_root=meta_root,
            ensemble_s2_cache=ensemble_s2_cache,
        )
        pairs.append((en_s2, c.actual_by_cpro))
    emp_hier = estimate_empirical_error_hierarchy(pairs)

    # Step 3: Search decoupled National vs Local Student-t scales using CRN inner draws
    base_nat = max(0.06, min(0.14, float(emp_hier["nat_mad"]) * 0.90))
    base_ccaa = max(0.04, min(0.10, float(emp_hier["ccaa_mad"]) * 0.95))
    base_prov = max(0.035, min(0.08, float(emp_hier["prov_mad"]) * 0.95))

    best_score = float("inf")
    best_cfg = HierarchicalCovarianceConfig(
        student_t_df=5.0,
        nat_scale=round(base_nat, 4),
        ccaa_scale=round(base_ccaa, 4),
        prov_scale=round(base_prov, 4),
    )

    cal_cases = [c for c in cases if c.horizon_days in {6, 1}] or list(cases)
    cal_prepped = [
        _prepare_model_pair(
            c,
            "ensemble",
            cal_hp,
            consts=consts,
            elec_root=elec_root,
            meta_root=meta_root,
            ensemble_s2_cache=ensemble_s2_cache,
        )
        for c in cal_cases
    ]
    n_metric_lists = 14
    for nu in (4.5, 5.5):
        for nat_mult in (0.70, 0.85, 1.00, 1.15):
            for local_mult in (0.65, 0.85, 1.05, 1.25):
                cand = HierarchicalCovarianceConfig(
                    student_t_df=nu,
                    nat_scale=round(base_nat * nat_mult, 4),
                    ccaa_scale=round(base_ccaa * local_mult, 4),
                    prov_scale=round(base_prov * local_mult, 4),
                    bloc_right_scale=round(0.025 * nat_mult, 4),
                    bloc_left_scale=round(0.025 * nat_mult, 4),
                )
                acc: tuple[list[Any], ...] = tuple([] for _ in range(n_metric_lists))
                for idx_c, c in enumerate(cal_cases):
                    s1_c, s2_c = cal_prepped[idx_c]
                    # Common Random Numbers (fixed seed per case across candidate grid)
                    res = _score_simulated_projection(
                        s2_c,
                        s1_c,
                        c.actual_by_cpro,
                        cand,
                        n_sims=cal_sims,
                        seed=seed + idx_c * 131 + 17,
                        hyperparams=cal_hp,
                    )
                    for k_m in range(n_metric_lists):
                        acc[k_m].extend(res[k_m])
                m = _aggregate_metrics(*acc)
                cov_pen = (
                    3.0 * ((m.coverage_80_provincial_votes - 0.80) ** 2)
                    + 3.5 * ((m.coverage_95_provincial_votes - 0.95) ** 2)
                    + 2.0 * ((m.coverage_80_national_votes - 0.80) ** 2)
                    + 2.0 * ((m.coverage_95_national_votes - 0.95) ** 2)
                    + 1.5 * ((m.coverage_80_national_seats - 0.80) ** 2)
                    + 1.5 * ((m.coverage_95_national_seats - 0.95) ** 2)
                )
                obj = m.brier_score + 0.12 * m.log_score + cov_pen
                if obj < best_score:
                    best_score = obj
                    best_cfg = cand

    return cal_hp, best_cfg, emp_hier


def compute_backtest_inputs_sha256(
    *,
    polls_dir: Path,
    elections_dir: Path,
    metadata_dir: Path,
    hyperparams: ModelHyperparameters = DEFAULT_HYPERPARAMETERS,
    horizons: Sequence[int] = (15, 6, 1),
    seed: int = SIMULATION_SEED,
) -> str:
    """Compute a deterministic SHA-256 digest of all LOOCV backtest inputs."""
    import dataclasses
    import hashlib
    import json

    hasher = hashlib.sha256()
    cfg_payload = json.dumps(
        {
            "hyperparams": dataclasses.asdict(hyperparams),
            "horizons": [int(h) for h in horizons],
            "seed": int(seed),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    hasher.update(b"config:")
    hasher.update(cfg_payload)
    hasher.update(b"\n")

    input_paths: list[tuple[str, Path]] = [
        ("metadata/constituencies_2026.json", metadata_dir / "constituencies_2026.json"),
        ("polls/national_2015_2023.csv", polls_dir / "national_2015_2023.csv"),
        ("polls/national_2026.csv", polls_dir / "national_2026.csv"),
    ]
    if elections_dir.is_dir():
        input_paths.extend(
            (f"elections/{csv_path.name}", csv_path)
            for csv_path in sorted(elections_dir.glob("*.csv"))
        )

    for label, path in input_paths:
        hasher.update(f"file:{label}:".encode())
        if path.is_file():
            payload = path.read_bytes()
            hasher.update(f"{len(payload)}:".encode())
            hasher.update(payload)
        else:
            hasher.update(b"MISSING")
        hasher.update(b"\n")
    return hasher.hexdigest()


def run_backtest(
    horizons: Sequence[int] = (15, 6, 1),
    *,
    n_sims: int = BACKTEST_DEFAULT_N_SIMS,
    seed: int = SIMULATION_SEED,
    hyperparams: ModelHyperparameters = DEFAULT_HYPERPARAMETERS,
    polls_dir: Path | None = None,
    elections_dir: Path | None = None,
    metadata_dir: Path | None = None,
    output_path: Path | None = None,
    write_output: bool = True,
    exclude_cis_headline: bool = False,
) -> BacktestSummary:
    """Execute strict nested LOOCV backtest across 2015-D .. 2026-N and save summary."""
    polls_root = polls_dir or get_polls_dir()
    elec_root = elections_dir or get_elections_dir()
    meta_root = metadata_dir or get_metadata_dir()
    consts = load_constituencies_catalog(meta_root / "constituencies_2026.json")

    hist_polls = load_national_polls(polls_root / "national_2015_2023.csv")
    p26_csv = polls_root / "national_2026.csv"
    polls_2026_all = load_national_polls(p26_csv) if p26_csv.is_file() else []
    sorted_horizons = sorted({int(h) for h in horizons if int(h) >= 0}, reverse=True)
    if not sorted_horizons:
        raise ValueError("horizons must contain at least one non-negative integer")

    cached_cases: list[_CaseCache] = []
    election_ids = tuple(
        eid
        for eid in HISTORICAL_ELECTION_DATES
        if eid != "2026-11"
        or (polls_2026_all and (elec_root / "congress_2026_11.csv").is_file())
    )

    for eid in election_ids:
        edate = HISTORICAL_ELECTION_DATES[eid]
        # Strictly causal ratings: exclude held-out eid and all future elections
        causal_excluded = [e for e, d in HISTORICAL_ELECTION_DATES.items() if d >= edate]
        act_rows = {
            r.cpro: r for r in load_congress_results(eid, elections_dir=elec_root)
        }
        epolls = (
            [p for p in polls_2026_all if p.fieldwork_end <= BLACKOUT_CUTOFF_DATE_2026]
            if eid == "2026-11"
            else [p for p in hist_polls if p.election_id == eid]
        )

        for h in sorted_horizons:
            as_of = edate - timedelta(days=h)
            avail_all = filter_polls_as_of(epolls, as_of, exclude_cis_headline=False)
            if not avail_all:
                continue
            eff_exclude_cis = exclude_cis_headline and any(not p.is_cis for p in avail_all)
            ratings_eid = compute_pollster_ratings(
                historical_polls=hist_polls,
                polls_2026=epolls if eid == "2026-11" else [],
                elections_dir=elec_root,
                polls_dir=polls_root,
                hyperparams=hyperparams,
                exclude_election_ids=causal_excluded,
                as_of=as_of if eid == "2026-11" else None,
            )
            k_s1 = run_stage1(
                epolls,
                as_of,
                engine="kernel",
                election_id=eid,
                target_election_date=edate,
                ratings=ratings_eid,
                hyperparams=hyperparams,
                exclude_cis_headline=eff_exclude_cis,
                compute_cis_sensitivity=False,
            )
            ss_s1 = run_stage1(
                epolls,
                as_of,
                engine="state_space",
                election_id=eid,
                target_election_date=edate,
                ratings=ratings_eid,
                tracked_parties=tuple(p for p in k_s1.parties if p != "OTROS"),
                hyperparams=hyperparams,
                exclude_cis_headline=eff_exclude_cis,
                compute_cis_sensitivity=False,
            )
            k_s2 = project_historical_provinces(
                eid,
                k_s1.mean_shares,
                as_of,
                constituencies=consts,
                hyperparams=hyperparams,
                elections_dir=elec_root,
                metadata_dir=meta_root,
            )
            ss_s2 = project_historical_provinces(
                eid,
                ss_s1.mean_shares,
                as_of,
                constituencies=consts,
                hyperparams=hyperparams,
                elections_dir=elec_root,
                metadata_dir=meta_root,
            )
            cached_cases.append(
                _CaseCache(
                    election_id=eid,
                    horizon_days=h,
                    as_of=as_of,
                    actual_by_cpro=act_rows,
                    kernel_s1=k_s1,
                    ss_s1=ss_s1,
                    kernel_s2=k_s2,
                    ss_s2=ss_s2,
                )
            )

    active_election_ids = tuple(
        eid for eid in election_ids if any(c.election_id == eid for c in cached_cases)
    )
    if not active_election_ids:
        raise ValueError("No backtest elections had eligible polls for the requested horizons")

    inner_cal_sims = min(1000, n_sims)
    en_s2_cache: dict[tuple[str, int, float], Stage2Projection] = {}
    n_metric_lists = 14
    model_names = ("kernel", "state_space", "ensemble")
    seed_offsets = {"kernel": seed + 101, "state_space": seed + 202, "ensemble": seed + 303}

    fold_all: dict[str, tuple[list[Any], ...]] = {
        m: tuple([] for _ in range(n_metric_lists)) for m in model_names
    }
    fold_by_h: dict[str, dict[int, tuple[list[Any], ...]]] = {m: {} for m in model_names}
    fold_by_e: dict[str, dict[str, tuple[list[Any], ...]]] = {m: {} for m in model_names}
    fold_tiers: dict[str, dict[str, list[int]]] = {
        m: {
            "seguro": [0, 0],
            "probable": [0, 0],
            "en_juego": [0, 0],
            "remoto": [0, 0],
        }
        for m in model_names
    }

    # Strict outer LOOCV: fit inner (w_kernel, cov_cfg) on training cycles, score held-out cycle
    for fold_idx, held_eid in enumerate(active_election_ids):
        train_cases = [c for c in cached_cases if c.election_id != held_eid]
        held_cases = [c for c in cached_cases if c.election_id == held_eid]
        fold_hp, fold_cov, _ = _calibrate_ensemble_and_scales(
            train_cases or held_cases,
            hyperparams,
            consts=consts,
            elec_root=elec_root,
            meta_root=meta_root,
            cal_sims=inner_cal_sims,
            seed=seed + fold_idx * 997,
            ensemble_s2_cache=en_s2_cache,
        )
        for m_name in model_names:
            for c_idx, c in enumerate(held_cases):
                s1_c, s2_c = _prepare_model_pair(
                    c,
                    m_name,
                    fold_hp,
                    consts=consts,
                    elec_root=elec_root,
                    meta_root=meta_root,
                    ensemble_s2_cache=en_s2_cache,
                )
                global_c_idx = fold_idx * len(sorted_horizons) + c_idx
                res = _score_simulated_projection(
                    s2_c,
                    s1_c,
                    c.actual_by_cpro,
                    fold_cov,
                    n_sims=n_sims,
                    seed=seed_offsets[m_name]
                    + global_c_idx * 131
                    + (17 if m_name == "ensemble" else 0),
                    hyperparams=fold_hp,
                )
                h_lists = fold_by_h[m_name].setdefault(
                    c.horizon_days, tuple([] for _ in range(n_metric_lists))
                )
                e_lists = fold_by_e[m_name].setdefault(
                    c.election_id, tuple([] for _ in range(n_metric_lists))
                )
                for km in range(n_metric_lists):
                    fold_all[m_name][km].extend(res[km])
                    h_lists[km].extend(res[km])
                    e_lists[km].extend(res[km])
                for tier_k, pair in res[14].items():
                    fold_tiers[m_name][tier_k][0] += pair[0]
                    fold_tiers[m_name][tier_k][1] += pair[1]

    k_all, k_h, _, _ = _finalize_suite_aggregates(
        fold_all["kernel"], fold_by_h["kernel"], fold_by_e["kernel"], fold_tiers["kernel"]
    )
    ss_all, ss_h, _, _ = _finalize_suite_aggregates(
        fold_all["state_space"],
        fold_by_h["state_space"],
        fold_by_e["state_space"],
        fold_tiers["state_space"],
    )
    en_all, en_h, tier_cal, per_el = _finalize_suite_aggregates(
        fold_all["ensemble"],
        fold_by_h["ensemble"],
        fold_by_e["ensemble"],
        fold_tiers["ensemble"],
    )

    # Fit production 2026 parameters once across all historical elections
    prod_hp, prod_cov, emp_hier = _calibrate_ensemble_and_scales(
        cached_cases,
        hyperparams,
        consts=consts,
        elec_root=elec_root,
        meta_root=meta_root,
        cal_sims=inner_cal_sims,
        seed=seed,
        ensemble_s2_cache=en_s2_cache,
    )

    horizons_block: dict[str, Any] = {}
    for h_key in k_h:
        horizons_block[h_key] = {
            "kernel": k_h[h_key].to_dict(),
            "state_space": ss_h[h_key].to_dict(),
            "ensemble": en_h[h_key].to_dict(),
        }

    inputs_sha256 = compute_backtest_inputs_sha256(
        polls_dir=polls_root,
        elections_dir=elec_root,
        metadata_dir=meta_root,
        hyperparams=hyperparams,
        horizons=horizons,
        seed=seed,
    )
    cal_params: dict[str, Any] = {
        "ensemble_weight_kernel": float(prod_hp.ensemble_weight_kernel),
        "ensemble_weight_state_space": float(prod_hp.ensemble_weight_state_space),
        "covariance": prod_cov.to_dict(),
        "empirical_error_hierarchy": emp_hier,
        "n_sims_per_race": int(n_sims),
        "horizons": [int(h) for h in horizons],
        "seed": int(seed),
        "inputs_sha256": inputs_sha256,
        "calibration_scheme": "nested_5fold_loocv_outer_full5_prod",
    }

    summary = BacktestSummary(
        elections=active_election_ids,
        total_constituency_races=len(active_election_ids) * 52,
        total_seats=len(active_election_ids) * 350,
        horizons=horizons_block,
        models={
            "kernel": k_all,
            "state_space": ss_all,
            "ensemble": en_all,
        },
        tier_calibration=tier_cal,
        calibrated_parameters=cal_params,
        per_election=per_el,
    )

    if write_output:
        target = output_path or (get_outputs_dir() / "backtest_summary.json")
        summary.save_json(target)

    return summary


__all__ = ["compute_backtest_inputs_sha256", "load_calibrated_config", "run_backtest"]
