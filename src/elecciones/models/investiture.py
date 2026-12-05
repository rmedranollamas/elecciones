"""Stage 4: Spanish Constitution Art. 99 Investiture & Deadlock Engine.

Computes Monte Carlo probabilities across simulated 350-seat Congress chambers for:
1. First ballot (Art. 99.3 CE): absolute majority ``sum(yes) >= 176``.
2. Second ballot (Art. 99.3 CE, 48h later): simple majority ``sum(yes) > sum(no)``
   (strictly greater; abstentions excluded, ties fail).
3. Repeat-election constitutional deadlock risk (Art. 99.5 CE): fraction of
   simulated Parliaments clearing neither bloc's governable 1st/2nd-ballot paths.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np

from elecciones.schemas import (
    CONGRESS_TOTAL_SEATS,
    InvestitureSummary,
    PactProbability,
    SecondBallotScenario,
)

CONGRESS_MAJORITY_SEATS: Final[int] = (CONGRESS_TOTAL_SEATS // 2) + 1

MAJORITY_HISTOGRAM_X_PARTIES: Final[tuple[str, ...]] = ("PP", "UPN_PP", "VOX")
MAJORITY_HISTOGRAM_PSOE_ALLIES: Final[tuple[str, ...]] = (
    "PSOE",
    "FA",
    "PODEMOS",
    "COMPROMIS_FV",
    "UPC",
    "ARA_MES",
    "ADELANTE",
    "ERC",
    "EH_BILDU",
    "PNV",
    "GEROA_BAI",
    "BNG",
    "CCA",
    "TERUEL_EXISTE",
    "SORIA_YA",
)
# Stacked bottom -> top order matching editorial right-to-left coalition progression
MAJORITY_HISTOGRAM_CATEGORIES: Final[tuple[dict[str, str], ...]] = (
    {
        "key": "pp_solo",
        "label": "PP solo",
        "sublabel": "PP (+UPN) ≥176",
        "color": "#0c2c5c",
    },
    {
        "key": "pp_sin_vox",
        "label": "PP sin Vox",
        "sublabel": "con PNV y CCa",
        "color": "#7ea9d4",
    },
    {
        "key": "pp_vox",
        "label": "PP y Vox",
        "sublabel": "mayoría absoluta",
        "color": "#0055a7",
    },
    {
        "key": "en_el_aire",
        "label": "En el aire",
        "sublabel": "depende de Junts",
        "color": "#9ca3af",
    },
    {
        "key": "psoe_socios",
        "label": "Aliados de 2023",
        "sublabel": "PSOE y socios, sin Junts",
        "color": "#dc2626",
    },
)

SCENARIO_WAVE_SEATS: Final[int] = 200
SCENARIO_CATEGORIES: Final[tuple[dict[str, str], ...]] = (
    {
        "key": "victoria_izquierda",
        "label": "Victoria de la izquierda",
        "card_title": "Escenario 1. Un Gobierno de la izquierda",
        "sublabel": "PP + Vox < 176 y PSOE + socios sin Junts ≥ 176",
        "color": "#e11d2e",
    },
    {
        "key": "decide_junts",
        "label": "Decide Junts",
        "card_title": "Escenario 2. Decide Junts",
        "sublabel": "Ni PP + Vox ni PSOE + socios sin Junts llegan a 176",
        "color": "#9ca3af",
    },
    {
        "key": "gana_psoe_gobierna_pp",
        "label": "Gana el PSOE, gobierna el PP",
        "card_title": "Escenario 3. Gana el PSOE, gobierna el PP",
        "sublabel": "PSOE supera en escaños al PP, pero PP + Vox suma 176–199",
        "color": "#85addb",
    },
    {
        "key": "no_hay_sorpresas",
        "label": "No hay sorpresas",
        "card_title": "Escenario 4. No hay sorpresas",
        "sublabel": "PP supera o iguala al PSOE y PP + Vox suma 176–199",
        "color": "#0055a7",
    },
    {
        "key": "ola_derecha",
        "label": "Ola de la derecha",
        "card_title": "Escenario 5. Ola de la derecha",
        "sublabel": "PP + Vox alcanza o supera los 200 escaños",
        "color": "#08244b",
    },
)
# Bottom-to-top stacking matches editorial layering at 176 and 200 seat thresholds
SCENARIO_STACK_ORDER: Final[tuple[str, ...]] = (
    "victoria_izquierda",
    "decide_junts",
    "no_hay_sorpresas",
    "gana_psoe_gobierna_pp",
    "ola_derecha",
)

# Canonical 1st-ballot absolute majority (>= 176) coalition definitions
DEFAULT_FIRST_BALLOT_SCENARIOS: Final[tuple[tuple[str, str, tuple[str, ...]], ...]] = (
    ("pp_solo", "PP (+UPN) mayoría absoluta", ("PP", "UPN_PP")),
    ("pp_vox", "PP + Vox (≥176)", ("PP", "UPN_PP", "VOX")),
    ("pp_vox_salf", "Bloque derecha (PP + Vox + SALF)", ("PP", "UPN_PP", "VOX", "SALF")),
    (
        "pp_vox_cca_pnv",
        "PP + Vox + CCa + PNV",
        ("PP", "UPN_PP", "VOX", "CCA", "PNV"),
    ),
    (
        "psoe_left",
        "Bloque progresista (PSOE + Izquierdas)",
        ("PSOE", "FA", "PODEMOS", "COMPROMIS_FV", "UPC", "ARA_MES", "ADELANTE"),
    ),
    (
        "psoe_left_no_junts",
        "Mayoría progresista sin Junts",
        (
            "PSOE",
            "FA",
            "PODEMOS",
            "COMPROMIS_FV",
            "UPC",
            "ARA_MES",
            "ADELANTE",
            "ERC",
            "EH_BILDU",
            "PNV",
            "GEROA_BAI",
            "BNG",
            "CCA",
            "TERUEL_EXISTE",
            "SORIA_YA",
        ),
    ),
    (
        "psoe_plurinational",
        "Mayoría plurinacional (con Junts)",
        (
            "PSOE",
            "FA",
            "PODEMOS",
            "COMPROMIS_FV",
            "UPC",
            "ARA_MES",
            "ADELANTE",
            "ERC",
            "EH_BILDU",
            "PNV",
            "GEROA_BAI",
            "BNG",
            "CCA",
            "TERUEL_EXISTE",
            "SORIA_YA",
            "JUNTS",
        ),
    ),
    ("grand_coalition", "Gran coalición (PP + PSOE)", ("PP", "UPN_PP", "PSOE")),
)

# Canonical 2nd-ballot simple majority (Sí > No) definitions with explicit abstentions
_DEFAULT_SECOND_BALLOT_SPECS: Final[tuple[dict[str, Any], ...]] = (
    {
        "key": "pp_minority_vox_abstain",
        "label": "PP (+UPN + CCa) en minoría (abstención Vox/SALF/PNV/Junts)",
        "yes": ("PP", "UPN_PP", "CCA"),
        "abstain": (
            "VOX",
            "SALF",
            "PNV",
            "GEROA_BAI",
            "JUNTS",
            "TERUEL_EXISTE",
            "SORIA_YA",
            "ALHORA",
        ),
    },
    {
        "key": "pp_vox_cca_yes_junts_abstain",
        "label": "PP + Vox + CCa (2.ª vuelta, abstención SALF/PNV/Junts)",
        "yes": ("PP", "UPN_PP", "VOX", "CCA"),
        "abstain": ("SALF", "PNV", "GEROA_BAI", "JUNTS", "TERUEL_EXISTE", "SORIA_YA", "ALHORA"),
    },
    {
        "key": "pp_vox_salf_cca_yes",
        "label": "PP + Vox + SALF + CCa (2.ª vuelta Sí > No)",
        "yes": ("PP", "UPN_PP", "VOX", "SALF", "CCA"),
        "abstain": ("PNV", "GEROA_BAI", "TERUEL_EXISTE", "SORIA_YA", "ALHORA"),
    },
    {
        "key": "psoe_left_junts_abstain",
        "label": "Gobierno progresista (abstención Junts/CCa)",
        "yes": (
            "PSOE",
            "FA",
            "PODEMOS",
            "COMPROMIS_FV",
            "UPC",
            "ARA_MES",
            "ADELANTE",
            "ERC",
            "EH_BILDU",
            "PNV",
            "GEROA_BAI",
            "BNG",
            "TERUEL_EXISTE",
            "SORIA_YA",
        ),
        "abstain": ("JUNTS", "CCA"),
    },
    {
        "key": "psoe_left_podemos_junts_abstain",
        "label": "PSOE + FA + socios (abstención Podemos/EH Bildu/Junts)",
        "yes": (
            "PSOE",
            "FA",
            "COMPROMIS_FV",
            "UPC",
            "ARA_MES",
            "ADELANTE",
            "ERC",
            "PNV",
            "GEROA_BAI",
            "BNG",
            "TERUEL_EXISTE",
            "SORIA_YA",
        ),
        "abstain": ("PODEMOS", "EH_BILDU", "JUNTS", "CCA"),
    },
    {
        "key": "psoe_plurinational_yes",
        "label": "Bloque plurinacional (2.ª vuelta Sí > No)",
        "yes": (
            "PSOE",
            "FA",
            "PODEMOS",
            "COMPROMIS_FV",
            "UPC",
            "ARA_MES",
            "ADELANTE",
            "ERC",
            "EH_BILDU",
            "PNV",
            "GEROA_BAI",
            "BNG",
            "CCA",
            "TERUEL_EXISTE",
            "SORIA_YA",
            "JUNTS",
        ),
        "abstain": ("ALHORA", "FO", "PACMA", "OTROS"),
    },
)


def _sum_seat_columns(
    seats_matrix: np.ndarray,
    p_idx: Mapping[str, int],
    parties: Sequence[str],
) -> np.ndarray:
    """Sum national seats across ``parties`` for every simulation row ``(n_sims,)``."""
    n_sims = seats_matrix.shape[0]
    cols = [p_idx[p] for p in dict.fromkeys(parties) if p in p_idx]
    if not cols:
        return np.zeros(n_sims, dtype=np.int32)
    return np.asarray(seats_matrix[:, cols].sum(axis=1), dtype=np.int32)


def evaluate_first_ballot(
    seats_matrix: np.ndarray,
    p_idx: Mapping[str, int],
    parties: Sequence[str],
    label: str,
    *,
    majority_threshold: int = CONGRESS_MAJORITY_SEATS,
) -> PactProbability:
    """Compute Art. 99.3 CE 1st-ballot absolute majority (``>= 176``) probability."""
    totals = _sum_seat_columns(seats_matrix, p_idx, parties)
    prob = float(np.mean(totals >= majority_threshold))
    q10, q50, q90 = np.percentile(totals, [10.0, 50.0, 90.0], method="nearest")
    p10_i = int(q10)
    med_i = max(p10_i, int(q50))
    p90_i = max(med_i, int(q90))
    # Deduplicate preserving order
    unique_parties = tuple(dict.fromkeys(parties))
    return PactProbability(
        label=label,
        parties=unique_parties,
        prob=round(prob, 6),
        median_seats=med_i,
        p10=p10_i,
        p90=p90_i,
    )


def evaluate_second_ballot(
    seats_matrix: np.ndarray,
    p_idx: Mapping[str, int],
    *,
    label: str,
    yes: Sequence[str],
    no: Sequence[str],
    abstain: Sequence[str],
) -> SecondBallotScenario:
    """Compute Art. 99.3 CE 2nd-ballot simple majority (strict ``Sí > No``) probability."""
    yes_u = tuple(dict.fromkeys(yes))
    abs_u = tuple(p for p in dict.fromkeys(abstain) if p not in yes_u)
    no_u = tuple(p for p in dict.fromkeys(no) if p not in yes_u and p not in abs_u)

    yes_seats = _sum_seat_columns(seats_matrix, p_idx, yes_u)
    no_seats = _sum_seat_columns(seats_matrix, p_idx, no_u)
    margin = yes_seats - no_seats
    prob = float(np.mean(margin > 0))
    med_margin = int(np.percentile(margin, 50.0, method="nearest"))
    return SecondBallotScenario(
        label=label,
        yes=yes_u,
        no=no_u,
        abstain=abs_u,
        prob=round(prob, 6),
        median_margin=med_margin,
    )


def _sum_share_columns(
    shares_matrix: np.ndarray,
    p_idx: Mapping[str, int],
    parties: Sequence[str],
) -> np.ndarray:
    """Sum national vote shares across ``parties`` for every simulation row ``(n_sims,)``."""
    n_sims = shares_matrix.shape[0]
    cols = [p_idx[p] for p in dict.fromkeys(parties) if p in p_idx]
    if not cols:
        return np.zeros(n_sims, dtype=np.float64)
    return np.asarray(shares_matrix[:, cols].sum(axis=1), dtype=np.float64)


def _validate_seats_and_shares(
    national_seats: np.ndarray,
    national_shares: np.ndarray,
    party_ids: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, int]:
    seats_mat = np.asarray(national_seats, dtype=np.int32)
    shares_mat = np.asarray(national_shares, dtype=np.float64)
    if seats_mat.ndim != 2 or seats_mat.shape[1] != len(party_ids):
        raise ValueError(
            f"national_seats shape {seats_mat.shape} incompatible with {len(party_ids)} parties"
        )
    if shares_mat.shape != seats_mat.shape:
        raise ValueError(
            f"national_shares shape {shares_mat.shape} must match national_seats {seats_mat.shape}"
        )
    n_sims = int(seats_mat.shape[0])
    if n_sims < 1:
        raise ValueError("national_seats must contain at least 1 simulation")
    return seats_mat, shares_mat, n_sims


def _bin_stacked_histogram(
    values: np.ndarray,
    cat_masks: Mapping[str, np.ndarray],
    stack_order: Sequence[str],
    *,
    x_min: float,
    x_max: float,
    bw: float,
    round_edges: int | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Bin 1D simulation values into uniformly spaced stacked category bins."""
    n_bins = max(1, round((x_max - x_min) / bw))
    raw_idx = np.floor((values - x_min) / bw).astype(np.int64)
    at_top = np.isclose(values, x_max, atol=1e-9)
    raw_idx = np.where(at_top, n_bins - 1, raw_idx)
    in_range = (raw_idx >= 0) & (raw_idx < n_bins)
    clipped_low = int(np.sum(raw_idx < 0))
    clipped_high = int(np.sum(raw_idx >= n_bins))
    valid_idx = raw_idx[in_range]

    counts_by_cat = {
        key: np.bincount(valid_idx[cat_masks[key][in_range]], minlength=n_bins)
        for key in stack_order
    }
    bins_out: list[dict[str, Any]] = []
    for b in range(n_bins):
        e0 = x_min + b * bw
        e1 = x_min + (b + 1) * bw
        x0 = round(e0) if round_edges is None else round(e0, round_edges)
        x1 = round(e1) if round_edges is None else round(e1, round_edges)
        b_counts = {key: int(counts_by_cat[key][b]) for key in stack_order}
        bins_out.append(
            {
                "x0": x0,
                "x1": x1,
                "total": sum(b_counts.values()),
                "counts": b_counts,
            }
        )
    return bins_out, clipped_low, clipped_high


def compute_majority_histogram(
    national_seats: np.ndarray,
    national_shares: np.ndarray,
    party_ids: Sequence[str],
    *,
    bin_width: float = 0.5,
    majority_threshold: int = CONGRESS_MAJORITY_SEATS,
) -> dict[str, Any]:
    """Compute mutually-exclusive majority breakdown binned by combined PP + Vox vote share.

    Every simulation draw is assigned to exactly one of five mutually exclusive outcomes
    (ordered bottom-to-top in the stacked histogram):
      1. ``pp_solo``: ``PP (+UPN_PP) >= 176``
      2. ``pp_sin_vox``: not ``pp_solo`` and ``PP (+UPN_PP) + PNV + CCA >= 176``
      3. ``pp_vox``: not above and ``PP (+UPN_PP) + VOX >= 176``
      4. ``psoe_socios``: not above and ``PSOE + allies (no Junts) >= 176``
      5. ``en_el_aire``: remainder (hung / depends on Junts or cross-bloc abstentions)
    """
    seats_mat, shares_mat, n_sims = _validate_seats_and_shares(
        national_seats, national_shares, party_ids
    )
    if bin_width <= 0.0:
        raise ValueError(f"bin_width must be > 0, got {bin_width}")

    p_idx = {pid: j for j, pid in enumerate(party_ids)}

    # Combined PP (+UPN_PP in Navarre) + Vox national valid-vote share in percentage points [0, 100]
    raw_x = _sum_share_columns(shares_mat, p_idx, MAJORITY_HISTOGRAM_X_PARTIES)
    scale = 1.0 if float(np.max(raw_x)) > 1.5 else 100.0
    x_pct = np.clip(raw_x * scale, 0.0, 100.0)

    pp_solo = _sum_seat_columns(seats_mat, p_idx, ("PP", "UPN_PP")) >= majority_threshold
    pp_sin_vox = (~pp_solo) & (
        _sum_seat_columns(seats_mat, p_idx, ("PP", "UPN_PP", "PNV", "CCA")) >= majority_threshold
    )
    pp_vox = (~pp_solo) & (~pp_sin_vox) & (
        _sum_seat_columns(seats_mat, p_idx, MAJORITY_HISTOGRAM_X_PARTIES) >= majority_threshold
    )
    right_any = pp_solo | pp_sin_vox | pp_vox
    psoe_socios = (~right_any) & (
        _sum_seat_columns(seats_mat, p_idx, MAJORITY_HISTOGRAM_PSOE_ALLIES) >= majority_threshold
    )
    en_el_aire = ~(right_any | psoe_socios)

    cat_masks: dict[str, np.ndarray] = {
        "pp_solo": pp_solo,
        "pp_sin_vox": pp_sin_vox,
        "pp_vox": pp_vox,
        "en_el_aire": en_el_aire,
        "psoe_socios": psoe_socios,
    }

    # Dynamic x-axis window spanning [P0.3, P99.7] snapped to clean bin_width steps (+bw headroom)
    q_low, q_high = (float(v) for v in np.percentile(x_pct, [0.3, 99.7]))
    eff_bw = float(bin_width)
    x_min = max(0.0, math.floor(q_low / eff_bw) * eff_bw)
    x_max = min(100.0, math.ceil(q_high / eff_bw) * eff_bw)
    if x_max <= q_high + 1e-9:
        x_max = min(100.0, x_max + eff_bw)
    if x_max - x_min < eff_bw * 4.0:
        center = 0.5 * (x_min + x_max)
        x_min = max(0.0, math.floor((center - eff_bw * 2.0) / eff_bw) * eff_bw)
        x_max = min(100.0, x_min + eff_bw * 4.0)
    n_bins = max(1, round((x_max - x_min) / eff_bw))
    if n_bins > 80:
        eff_bw = 1.0
        x_min = max(0.0, math.floor(q_low / eff_bw) * eff_bw)
        x_max = min(100.0, math.ceil(q_high / eff_bw) * eff_bw)
        if x_max <= q_high + 1e-9:
            x_max = min(100.0, x_max + eff_bw)

    stack_keys = [spec["key"] for spec in MAJORITY_HISTOGRAM_CATEGORIES]
    bins_out, clipped_low, clipped_high = _bin_stacked_histogram(
        x_pct,
        cat_masks,
        stack_keys,
        x_min=x_min,
        x_max=x_max,
        bw=eff_bw,
        round_edges=4,
    )

    categories_out: list[dict[str, Any]] = []
    for spec in MAJORITY_HISTOGRAM_CATEGORIES:
        k = spec["key"]
        mask = cat_masks[k]
        cnt = int(np.sum(mask))
        prob = round(cnt / n_sims, 6)
        c_p10: float | None
        c_med: float | None
        c_p90: float | None
        if cnt > 0:
            x_sub = x_pct[mask]
            c_p10, c_med, c_p90 = (
                round(float(v), 2) for v in np.percentile(x_sub, [10.0, 50.0, 90.0])
            )
        else:
            c_p10 = c_med = c_p90 = None
        categories_out.append(
            {
                "key": k,
                "label": spec["label"],
                "sublabel": spec["sublabel"],
                "color": spec["color"],
                "count": cnt,
                "prob": prob,
                "median_vote_pct": c_med,
                "p10_vote_pct": c_p10,
                "p90_vote_pct": c_p90,
            }
        )

    min_bin_for_thresh = max(15, int(n_sims * 0.0005))
    thresh_pts: list[tuple[float, float]] = []
    for b_obj in bins_out:
        b_total = int(b_obj["total"])
        if b_total >= min_bin_for_thresh:
            b_counts = b_obj["counts"]
            r_share = (
                b_counts["pp_solo"] + b_counts["pp_sin_vox"] + b_counts["pp_vox"]
            ) / b_total
            thresh_pts.append((0.5 * (float(b_obj["x0"]) + float(b_obj["x1"])), r_share))

    threshold_50_x: float | None = None
    for idx_pt in range(1, len(thresh_pts)):
        x_prev, p_prev = thresh_pts[idx_pt - 1]
        x_cur, p_cur = thresh_pts[idx_pt]
        if p_prev < 0.5 <= p_cur and (p_cur - p_prev) > 1e-9:
            frac = (0.5 - p_prev) / (p_cur - p_prev)
            threshold_50_x = round(x_prev + frac * (x_cur - x_prev), 2)
            break

    p10_x, med_x, p90_x = (round(float(v), 2) for v in np.percentile(x_pct, [10.0, 50.0, 90.0]))
    return {
        "n_sims": n_sims,
        "bin_width": round(eff_bw, 4),
        "x_min": round(x_min, 4),
        "x_max": round(x_max, 4),
        "x_label": "Voto de PP y Vox, en %",
        "x_parties": list(MAJORITY_HISTOGRAM_X_PARTIES),
        "mean_x": round(float(np.mean(x_pct)), 2),
        "median_x": med_x,
        "p10_x": p10_x,
        "p90_x": p90_x,
        "threshold_50_x": threshold_50_x,
        "clipped_low": clipped_low,
        "clipped_high": clipped_high,
        "stack_order": stack_keys,
        "categories": categories_out,
        "bins": bins_out,
    }


def _select_representative_draws(
    sub_indices: np.ndarray,
    features: np.ndarray,
    order_metric: np.ndarray,
    max_draws: int,
) -> list[int]:
    """Select canonical medoid draw plus up to ``max_draws - 1`` diverse core draws."""
    n_sub = int(sub_indices.size)
    if n_sub == 0 or max_draws < 1:
        return []
    sub_feats = features[sub_indices]
    med = np.median(sub_feats, axis=0)
    scales = np.std(sub_feats, axis=0)
    scales = np.where(scales > 1e-6, scales, 1.0)
    dists = np.linalg.norm((sub_feats - med) / scales, axis=1)

    medoid_pos = int(np.argmin(dists))
    chosen: list[int] = [int(sub_indices[medoid_pos])]
    chosen_set: set[int] = {chosen[0]}
    if max_draws == 1 or n_sub == 1:
        return chosen

    if n_sub <= max_draws:
        for pos in np.argsort(dists, kind="mergesort"):
            idx = int(sub_indices[int(pos)])
            if idx not in chosen_set:
                chosen.append(idx)
                chosen_set.add(idx)
        return chosen[:max_draws]

    # Restrict secondary draws to the typical inner 75% core (avoid extreme outliers)
    core_cutoff = float(np.percentile(dists, 75.0))
    core_mask = dists <= core_cutoff
    core_indices = sub_indices[core_mask]
    if core_indices.size < max_draws:
        core_indices = sub_indices

    core_order = np.argsort(order_metric[core_indices], kind="mergesort")
    sorted_core = core_indices[core_order]
    n_extra = max_draws - 1
    quantiles = np.linspace(0.15, 0.85, n_extra)
    for q in quantiles:
        target_pos = round(float(q) * (sorted_core.size - 1))
        # Search nearest unused index around target_pos
        picked: int | None = None
        for offset in range(sorted_core.size):
            for cand_pos in (target_pos + offset, target_pos - offset):
                if 0 <= cand_pos < sorted_core.size:
                    cand_idx = int(sorted_core[cand_pos])
                    if cand_idx not in chosen_set:
                        picked = cand_idx
                        break
            if picked is not None:
                break
        if picked is not None:
            chosen.append(picked)
            chosen_set.add(picked)

    return chosen[:max_draws]


def compute_scenario_simulations(
    national_seats: np.ndarray,
    national_shares: np.ndarray,
    party_ids: Sequence[str],
    *,
    bin_width: int = 2,
    majority_threshold: int = CONGRESS_MAJORITY_SEATS,
    wave_threshold: int = SCENARIO_WAVE_SEATS,
    max_draws_per_scenario: int = 5,
) -> dict[str, Any]:
    """Compute seat-binned 5-scenario distribution and representative Monte Carlo draws.

    Partitions 100% of simulation draws into five mutually exclusive political scenarios
    binned by combined ``PP (+UPN_PP) + Vox`` seats:
      1. ``victoria_izquierda``: ``PP+Vox < 176`` and ``PSOE + allies (no Junts) >= 176``
      2. ``decide_junts``: ``PP+Vox < 176`` and ``PSOE + allies (no Junts) < 176``
      3. ``gana_psoe_gobierna_pp``: ``176 <= PP+Vox < 200`` and ``PSOE > PP (+UPN_PP)`` (seats)
      4. ``no_hay_sorpresas``: ``176 <= PP+Vox < 200`` and ``PP (+UPN_PP) >= PSOE`` (seats)
      5. ``ola_derecha``: ``PP+Vox >= 200``
    """
    seats_mat, shares_mat, n_sims = _validate_seats_and_shares(
        national_seats, national_shares, party_ids
    )
    if bin_width < 1:
        raise ValueError(f"bin_width must be >= 1, got {bin_width}")
    if max_draws_per_scenario < 1:
        raise ValueError(f"max_draws_per_scenario must be >= 1, got {max_draws_per_scenario}")

    p_idx = {pid: j for j, pid in enumerate(party_ids)}

    s_pp = _sum_seat_columns(seats_mat, p_idx, ("PP", "UPN_PP"))
    s_vox = _sum_seat_columns(seats_mat, p_idx, ("VOX",))
    s_right = s_pp + s_vox
    s_psoe = _sum_seat_columns(seats_mat, p_idx, ("PSOE",))
    s_left_no_junts = _sum_seat_columns(seats_mat, p_idx, MAJORITY_HISTOGRAM_PSOE_ALLIES)
    s_left_with_junts = _sum_seat_columns(
        seats_mat, p_idx, (*MAJORITY_HISTOGRAM_PSOE_ALLIES, "JUNTS")
    )

    # Combined PP (+UPN_PP) + Vox national valid-vote share in percentage points [0, 100]
    raw_right_share = _sum_share_columns(shares_mat, p_idx, MAJORITY_HISTOGRAM_X_PARTIES)
    share_scale = 1.0 if float(np.max(shares_mat)) > 1.5 else 100.0
    right_vote_pct = np.clip(raw_right_share * share_scale, 0.0, 100.0)
    baseline_right_vote_pct = round(float(np.mean(right_vote_pct)), 2)

    below_maj = s_right < majority_threshold
    in_mid_right = (s_right >= majority_threshold) & (s_right < wave_threshold)

    scen_masks: dict[str, np.ndarray] = {
        "victoria_izquierda": below_maj & (s_left_no_junts >= majority_threshold),
        "decide_junts": below_maj & (s_left_no_junts < majority_threshold),
        "gana_psoe_gobierna_pp": in_mid_right & (s_psoe > s_pp),
        "no_hay_sorpresas": in_mid_right & (s_psoe <= s_pp),
        "ola_derecha": s_right >= wave_threshold,
    }

    # Seat axis bounds aligned to bin_width multiples (+bw right headroom so top bin fits)
    bw = int(bin_width)
    q_low, q_high = (float(v) for v in np.percentile(s_right, [0.8, 99.2]))
    x_min = max(0, (math.floor(q_low) // bw) * bw)
    x_max = min(CONGRESS_TOTAL_SEATS, ((math.floor(q_high) // bw) + 1) * bw)
    if x_max <= q_high:
        x_max = min(CONGRESS_TOTAL_SEATS, x_max + bw)
    if x_max - x_min < bw * 4:
        center = round(0.5 * (x_min + x_max))
        x_min = max(0, ((center - bw * 2) // bw) * bw)
        x_max = min(CONGRESS_TOTAL_SEATS, x_min + bw * 4)

    bins_out, clipped_low, clipped_high = _bin_stacked_histogram(
        s_right.astype(np.float64),
        scen_masks,
        SCENARIO_STACK_ORDER,
        x_min=float(x_min),
        x_max=float(x_max),
        bw=float(bw),
        round_edges=None,
    )

    # Features for medoid and stratified draw selection
    features = np.column_stack(
        [
            s_pp.astype(np.float64),
            s_vox.astype(np.float64),
            s_psoe.astype(np.float64),
            s_left_no_junts.astype(np.float64),
            right_vote_pct,
        ]
    )
    order_metric = right_vote_pct + 0.04 * (s_psoe.astype(np.float64) - s_pp.astype(np.float64))

    def _serialize_draw(idx: int) -> dict[str, Any]:
        row_seats = seats_mat[idx]
        row_shares = shares_mat[idx] * share_scale
        rv = round(float(right_vote_pct[idx]), 2)
        seats_dict = {
            party_ids[j]: int(row_seats[j])
            for j in range(len(party_ids))
            if int(row_seats[j]) > 0
        }
        shares_dict = {
            party_ids[j]: round(float(row_shares[j]), 2)
            for j in range(len(party_ids))
            if int(row_seats[j]) > 0 or float(row_shares[j]) >= 1.0
        }
        return {
            "sim_index": int(idx),
            "right_vote_pct": rv,
            "delta_right_vote_pp": round(rv - baseline_right_vote_pct, 2),
            "pp_seats": int(s_pp[idx]),
            "vox_seats": int(s_vox[idx]),
            "right_seats": int(s_right[idx]),
            "psoe_seats": int(s_psoe[idx]),
            "left_no_junts_seats": int(s_left_no_junts[idx]),
            "left_with_junts_seats": int(s_left_with_junts[idx]),
            "seats": seats_dict,
            "shares": shares_dict,
        }

    scenarios_out: list[dict[str, Any]] = []
    for spec in SCENARIO_CATEGORIES:
        key = spec["key"]
        mask = scen_masks[key]
        sub_indices = np.flatnonzero(mask)
        cnt = int(sub_indices.size)
        prob = round(cnt / n_sims, 6)
        s_p10: int | None
        s_med: int | None
        s_p90: int | None
        v_p10: float | None
        v_med: float | None
        v_p90: float | None
        med_delta: float | None
        if cnt > 0:
            r_sub = s_right[sub_indices]
            v_sub = right_vote_pct[sub_indices]
            s_p10, s_med, s_p90 = (
                int(v) for v in np.percentile(r_sub, [10.0, 50.0, 90.0], method="nearest")
            )
            v_p10, v_med, v_p90 = (
                round(float(v), 2) for v in np.percentile(v_sub, [10.0, 50.0, 90.0])
            )
            med_delta = round(v_med - baseline_right_vote_pct, 2)
            draw_indices = _select_representative_draws(
                sub_indices, features, order_metric, max_draws_per_scenario
            )
            draws_out = [_serialize_draw(i) for i in draw_indices]
        else:
            s_p10 = s_med = s_p90 = None
            v_p10 = v_med = v_p90 = None
            med_delta = None
            draws_out = []

        scenarios_out.append(
            {
                "key": key,
                "label": spec["label"],
                "card_title": spec["card_title"],
                "sublabel": spec["sublabel"],
                "color": spec["color"],
                "count": cnt,
                "prob": prob,
                "median_right_seats": s_med,
                "p10_right_seats": s_p10,
                "p90_right_seats": s_p90,
                "median_right_vote_pct": v_med,
                "p10_right_vote_pct": v_p10,
                "p90_right_vote_pct": v_p90,
                "median_delta_right_vote_pp": med_delta,
                "draws": draws_out,
            }
        )

    p10_s, med_s, p90_s = (
        int(v) for v in np.percentile(s_right, [10.0, 50.0, 90.0], method="nearest")
    )
    return {
        "n_sims": n_sims,
        "bin_width": bw,
        "x_min": int(x_min),
        "x_max": int(x_max),
        "x_label": "Escaños de PP y Vox (176, mayoría)",
        "majority_threshold": int(majority_threshold),
        "wave_threshold": int(wave_threshold),
        "baseline_right_vote_pct": baseline_right_vote_pct,
        "mean_right_seats": round(float(np.mean(s_right)), 2),
        "median_right_seats": med_s,
        "p10_right_seats": p10_s,
        "p90_right_seats": p90_s,
        "clipped_low": clipped_low,
        "clipped_high": clipped_high,
        "stack_order": list(SCENARIO_STACK_ORDER),
        "psoe_allies_no_junts": list(MAJORITY_HISTOGRAM_PSOE_ALLIES),
        "scenarios": scenarios_out,
        "bins": bins_out,
    }


def build_canonical_pact_presets() -> dict[str, Any]:
    """Return single-source-of-truth Art. 99 coalition presets for UI & investiture engine."""
    presets: dict[str, Any] = {
        key: list(members) for key, _, members in DEFAULT_FIRST_BALLOT_SCENARIOS
    }
    presets["majority_psoe_allies"] = list(MAJORITY_HISTOGRAM_PSOE_ALLIES)
    presets["second_ballot"] = {
        str(spec["key"]): {
            "yes": list(spec["yes"]),
            "abstain": list(spec["abstain"]),
        }
        for spec in _DEFAULT_SECOND_BALLOT_SPECS
    }
    return presets


def compute_investiture_summary(
    national_seats: np.ndarray,
    party_ids: Sequence[str],
    *,
    national_shares: np.ndarray | None = None,
    first_ballot_specs: Sequence[tuple[str, str, tuple[str, ...]]] | None = None,
    second_ballot_specs: Sequence[Mapping[str, Any]] | None = None,
) -> InvestitureSummary:
    """Compute complete Art. 99 1st-ballot, 2nd-ballot & repeat-election deadlock summary."""
    seats_mat = np.asarray(national_seats, dtype=np.int32)
    if seats_mat.ndim != 2 or seats_mat.shape[1] != len(party_ids):
        raise ValueError(
            f"national_seats shape {seats_mat.shape} incompatible with {len(party_ids)} parties"
        )
    if seats_mat.shape[0] < 1:
        raise ValueError("national_seats must contain at least 1 simulation")

    p_idx = {pid: j for j, pid in enumerate(party_ids)}
    all_known = list(dict.fromkeys([*party_ids]))

    fb_specs = first_ballot_specs or DEFAULT_FIRST_BALLOT_SCENARIOS
    first_ballot: dict[str, PactProbability] = {}
    for key, label, members in fb_specs:
        first_ballot[key] = evaluate_first_ballot(seats_mat, p_idx, members, label)

    sb_specs = second_ballot_specs or _DEFAULT_SECOND_BALLOT_SPECS
    second_ballot: dict[str, SecondBallotScenario] = {}
    for spec in sb_specs:
        yes_p = tuple(spec["yes"])
        abs_p = tuple(spec["abstain"])
        if "no" in spec and spec["no"] is not None:
            no_p = tuple(spec["no"])
        else:
            excluded = set(yes_p) | set(abs_p)
            no_p = tuple(p for p in all_known if p not in excluded)
        second_ballot[str(spec["key"])] = evaluate_second_ballot(
            seats_mat,
            p_idx,
            label=str(spec["label"]),
            yes=yes_p,
            no=no_p,
            abstain=abs_p,
        )

    # Boolean union across plausible 1st-ballot (>=176) and 2nd-ballot (Sí > No) winning paths
    right_1 = (
        _sum_seat_columns(seats_mat, p_idx, ("PP", "UPN_PP", "VOX")) >= CONGRESS_MAJORITY_SEATS
    )
    right_yes_2 = _sum_seat_columns(seats_mat, p_idx, ("PP", "UPN_PP", "VOX", "CCA"))
    right_2 = right_yes_2 > _sum_seat_columns(
        seats_mat,
        p_idx,
        (*MAJORITY_HISTOGRAM_PSOE_ALLIES[:-3], "JUNTS"),
    )
    left_yes_parties = (
        "PSOE",
        "FA",
        "PODEMOS",
        "COMPROMIS_FV",
        "UPC",
        "ARA_MES",
        "ADELANTE",
        "ERC",
        "EH_BILDU",
        "PNV",
        "GEROA_BAI",
        "BNG",
        "TERUEL_EXISTE",
        "SORIA_YA",
    )
    left_1 = (
        _sum_seat_columns(seats_mat, p_idx, (*left_yes_parties, "JUNTS", "CCA"))
        >= CONGRESS_MAJORITY_SEATS
    )
    left_2 = _sum_seat_columns(seats_mat, p_idx, left_yes_parties) > _sum_seat_columns(
        seats_mat, p_idx, ("PP", "UPN_PP", "VOX", "SALF")
    )

    governable = right_1 | right_2 | left_1 | left_2
    any_majority_prob = round(float(np.mean(governable)), 6)
    deadlock_prob = round(max(0.0, min(1.0, 1.0 - any_majority_prob)), 6)

    majority_histogram = (
        compute_majority_histogram(seats_mat, national_shares, party_ids)
        if national_shares is not None
        else None
    )
    scenario_simulations = (
        compute_scenario_simulations(seats_mat, national_shares, party_ids)
        if national_shares is not None
        else None
    )
    pact_presets = build_canonical_pact_presets()
    pact_presets["any_majority_prob"] = any_majority_prob

    return InvestitureSummary(
        first_ballot=first_ballot,
        second_ballot=second_ballot,
        deadlock_prob=deadlock_prob,
        majority_histogram=majority_histogram,
        scenario_simulations=scenario_simulations,
        pact_presets=pact_presets,
    )
