"""Tests for Dashboard HTML/JS/JSON compilation, CLI `dashboard`/`run-all`, & LOREG blackout."""

from __future__ import annotations

import csv
import json
import re
import shutil
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from _js_harness import (
    check_js_syntax,
    extract_inline_payload_and_js,
    run_dashboard_vm,
)
from elecciones.cli import app
from elecciones.config import (
    BLACKOUT_BANNER,
    MADRID_TZ,
    get_docs_dir,
    get_outputs_dir,
    get_polls_dir,
)
from elecciones.models.pollster_ratings import POLLSTER_RATINGS_COLUMNS
from elecciones.schemas import ForecastBundle
from elecciones.viz import generate_dashboard
from elecciones.viz.dashboard import (
    _build_freshness_context,
    _format_es_date,
    _format_es_date_range,
    _format_es_datetime,
    _resolve_latest_poll_info,
    build_dashboard_payload,
)

REQUIRED_DASHBOARD_IDS = (
    "hemicycle-svg",
    "hero-kpis",
    "national-table",
    "majority-bar",
    "tab-escenarios",
    "panel-escenarios",
    "scenario-hist-svg",
    "scenario-breakdown",
    "scenario-cards-grid",
    "majority-hist-svg",
    "majority-breakdown",
    "cartogram-grid",
    "district-select",
    "insp-party-table",
    "insp-quotients",
    "freshness-bar",
    "freshness-generated-at",
    "freshness-latest-poll",
    "blackout-badge",
    "countdown-badge",
    "trend-svg",
    "whatif-sliders",
    "pact-builder-rows",
    "pollster-table",
    "bt-models-table",
)


def _parse_embedded_payload(html_text: str) -> dict[str, Any]:
    payload_str, _ = extract_inline_payload_and_js(html_text)
    parsed = json.loads(payload_str.replace("<\\/", "</"))
    assert isinstance(parsed, dict)
    return parsed


def test_generate_dashboard_structural_contract_and_js_lifecycle(tmp_path: Path) -> None:
    out_html = tmp_path / "index.html"
    generated = generate_dashboard(
        forecast_path=get_outputs_dir() / "forecast_29n.json",
        output_path=out_html,
    )
    assert generated == out_html
    assert out_html.is_file()

    text = out_html.read_text(encoding="utf-8")
    for dom_id in REQUIRED_DASHBOARD_IDS:
        assert f'id="{dom_id}"' in text, f"Missing required DOM container #{dom_id}"

    ssr_head = text.split('<script id="elecciones-data"', 1)[0]
    assert len(re.findall(r'class="kpi-card"', ssr_head)) == 4
    assert "No se encontró" not in ssr_head

    # Embedded JSON payload parses cleanly and conserves 52 districts / 350 seats
    payload_str, js_code = extract_inline_payload_and_js(text)
    payload = json.loads(payload_str.replace("<\\/", "</"))
    assert len(payload["constituencies"]) == 52
    assert sum(c["seats_2026"] for c in payload["constituencies"]) == 350
    by_c = {c["cpro"]: c for c in payload["constituencies"]}
    assert by_c["28"]["seats_2026"] == 38
    assert by_c["11"]["seats_2026"] == 8
    assert len(payload["sim_sample"]) == 200

    mh = payload["investiture"].get("majority_histogram")
    assert mh is not None
    assert mh["n_sims"] == payload["metadata"]["n_sims"]
    assert len(mh["categories"]) == 5
    assert len(mh["bins"]) >= 10

    ss = payload["investiture"].get("scenario_simulations")
    assert ss is not None
    assert ss["n_sims"] == payload["metadata"]["n_sims"]
    assert len(ss["scenarios"]) == 5
    assert len(ss["bins"]) >= 10
    assert sum(sc["count"] for sc in ss["scenarios"]) == ss["n_sims"]
    for sc in ss["scenarios"]:
        assert len(sc["draws"]) >= 1
        assert sum(sc["draws"][0]["seats"].values()) == 350

    assert payload["metadata"]["latest_poll"] is not None
    assert payload["metadata"]["latest_poll"]["pollster"]
    assert payload["metadata"]["latest_poll"]["fieldwork_end"]
    assert payload["metadata"]["n_polls_2026"] > 0
    assert payload["metadata"]["blackout_phase"] in {"pre", "blackout", "post"}
    assert payload["metadata"]["blackout_start_cet"].startswith("2026-11-24T00:00:00")
    assert payload["metadata"]["blackout_end_cet"].startswith("2026-11-29T20:00:00")

    # Shared Node VM behavioral verification (engine switcher, tabs, sliders, 350 seats)
    assertions_js = r"""
function parseTotalSeats(tbodyHtml) {
  let sum = 0;
  for (const m of tbodyHtml.matchAll(/<tr>(.*?)<\/tr>/gs)) {
    const cells = [...m[1].matchAll(/<td[^>]*>(.*?)<\/td>/gs)];
    const tds = cells.map(x => x[1].replace(/<[^>]+>/g, "").trim());
    if (tds.length >= 4) {
      const val = Number(tds[2]);
      if (!Number.isNaN(val)) sum += val;
    }
  }
  return sum;
}

const baseTable = document.querySelector("#national-table tbody").innerHTML;
const baseInsp = document.querySelector("#insp-party-table tbody").innerHTML;
const baseHistSvg = document.getElementById("majority-hist-svg").innerHTML;
const baseHistBreakdown = document.getElementById("majority-breakdown").innerHTML;
assert.ok(baseHistSvg.includes("hist-seg"));
assert.ok(!baseHistSvg.includes("hist-cf-marker"));
assert.equal(document.querySelectorAll("#majority-breakdown .maj-row").length, 5);
assert.ok(baseHistBreakdown.includes("PP solo"));

const baseScenSvg = document.getElementById("scenario-hist-svg").innerHTML;
assert.ok(baseScenSvg.includes("scen-seg") && baseScenSvg.includes("176"));
assert.equal(document.querySelectorAll("#scenario-breakdown .maj-row").length, 5);
assert.equal(document.querySelectorAll("#scenario-cards-grid .scen-card").length, 6);
const invHtml = document.querySelector("#investiture-mc-table tbody").innerHTML;
assert.ok(invHtml.includes("mc-round-badge"));

const tabBtns = document.querySelectorAll("#subnav-links .tab-btn");
const tabPanels = document.querySelectorAll(".tab-panel");
tabBtns[1].click();
assert.ok(tabBtns[1].classList.contains("active"));
assert.ok(tabPanels[1].classList.contains("active"));
assert.ok(!tabPanels[0].classList.contains("active"));
tabBtns[0].click();

assert.equal(document.getElementById("cartogram-grid").children.length, 52);
assert.ok(!document.getElementById("insp-ccaa").textContent.includes("ESCENARIO SIMULADO"));

const engineBtns = document.querySelectorAll("#engine-toggle .seg-btn");
engineBtns[1].click(); // kernel
const kernelTable = document.querySelector("#national-table tbody").innerHTML;
assert.equal(parseTotalSeats(kernelTable), 350);
assert.notEqual(kernelTable, baseTable);
assert.ok(document.getElementById("majority-hist-svg").innerHTML.includes("hist-cf-marker"));
assert.ok(document.getElementById("scenario-hist-svg").innerHTML.includes("scen-cf-marker"));
assert.ok(document.getElementById("mode-notice").classList.contains("visible"));
assert.ok(document.getElementById("insp-ccaa").textContent.includes("ESCENARIO SIMULADO"));
assert.notEqual(document.querySelector("#insp-party-table tbody").innerHTML, baseInsp);

engineBtns[2].click(); // state_space
const ssTable = document.querySelector("#national-table tbody").innerHTML;
assert.equal(parseTotalSeats(ssTable), 350);
assert.notEqual(ssTable, kernelTable);
assert.ok(document.getElementById("mode-notice").classList.contains("visible"));

engineBtns[0].click(); // return to ensemble
assert.ok(!document.getElementById("mode-notice").classList.contains("visible"));
assert.ok(!document.getElementById("majority-hist-svg").innerHTML.includes("hist-cf-marker"));

const ppSlider = document.querySelector("#whatif-sliders input[data-pid='PP']");
assert.ok(ppSlider, "PP slider missing");
ppSlider.value = "4.0";
ppSlider.dispatchEvent({ type: "input" });
assert.notEqual(document.querySelector("#insp-party-table tbody").innerHTML, baseInsp);
assert.ok(document.getElementById("insp-ccaa").textContent.includes("ESCENARIO SIMULADO"));
assert.ok(document.getElementById("majority-hist-svg").innerHTML.includes("hist-cf-marker"));
assert.ok(document.getElementById("cis-diff-strip").innerHTML.includes("Peso efectivo CIS"));
"""
    run_dashboard_vm(tmp_path, payload_str, js_code, assertions_js, filename="contract_vm.js")

    # Verify client-side live veda & countdown badges across all lifecycle timestamps
    badge_cases = [
        ("2026-11-23T23:59:59+01:00", True, False, False, "Faltan 6 días", ""),
        ("2026-11-25T08:50:00+01:00", False, True, False, "Faltan 4 días", ""),
        ("2026-11-29T19:30:00+01:00", False, True, False, "Hoy es jornada electoral (29-N)", ""),
        ("2026-11-29T20:00:00+01:00", False, False, True, "Hoy es jornada electoral (29-N)", ""),
        ("2026-11-30T10:00:00+01:00", False, False, True, "", "none"),
    ]
    for idx, (iso_ts, exp_ok, exp_blk, exp_arch, exp_cd, exp_disp) in enumerate(badge_cases):
        case_js = f"""
const badge = document.getElementById("blackout-badge");
const cd = document.getElementById("countdown-badge");
const arch = document.getElementById("archival-banner");
assert.equal(badge.classList.contains("badge-ok"), {str(exp_ok).lower()});
assert.equal(badge.classList.contains("badge-blackout"), {str(exp_blk).lower()});
assert.equal(arch.classList.contains("visible"), {str(exp_arch).lower()});
assert.equal(cd.style.display || "", {json.dumps(exp_disp)});
if ({json.dumps(exp_cd)}) {{
  assert.equal(cd.textContent, {json.dumps(exp_cd)});
}}
"""
        run_dashboard_vm(
            tmp_path,
            payload_str,
            js_code,
            case_js,
            fake_now_iso=iso_ts,
            filename=f"badge_case_{idx}.js",
        )


def test_dashboard_blackout_phases_server_side(tmp_path: Path) -> None:
    fc_29n = get_outputs_dir() / "forecast_29n.json"

    # 1. Blackout week (25-N) while snapshot as_of is 23-N -> blackout badge + 4 days left
    out_blk = tmp_path / "blk.html"
    generate_dashboard(
        forecast_path=fc_29n,
        output_path=out_blk,
        now=datetime(2026, 11, 25, 10, 0, tzinfo=MADRID_TZ),
    )
    txt_blk = out_blk.read_text(encoding="utf-8")
    meta_blk = _parse_embedded_payload(txt_blk)["metadata"]
    assert meta_blk["blackout_phase"] == "blackout"
    assert meta_blk["live_blackout_active"] is True
    assert meta_blk["post_election_archival"] is False
    head_blk = txt_blk.split("<script>", 1)[0]
    assert 'class="badge badge-blackout" id="blackout-badge"' in head_blk
    assert 'id="archival-banner" class="notice-banner archival-banner"' in head_blk
    assert "4 días" in head_blk

    # 2. Post-blackout (29-N 20:30 CET) -> post phase, archival banner visible
    out_post = tmp_path / "post.html"
    generate_dashboard(
        forecast_path=fc_29n,
        output_path=out_post,
        now=datetime(2026, 11, 29, 20, 30, tzinfo=MADRID_TZ),
    )
    txt_post = out_post.read_text(encoding="utf-8")
    meta_post = _parse_embedded_payload(txt_post)["metadata"]
    assert meta_post["blackout_phase"] == "post"
    assert meta_post["live_blackout_active"] is False
    assert meta_post["post_election_archival"] is True
    head_post = txt_post.split("<script>", 1)[0]
    assert 'class="badge" id="blackout-badge"' in head_post
    assert 'id="archival-banner" class="notice-banner archival-banner visible"' in head_post
    assert "jornada electoral" in head_post

    # 3. Pre-blackout (23-N 18:00 CET) -> pre phase, ok badge, 6 days left
    out_pre = tmp_path / "pre.html"
    generate_dashboard(
        forecast_path=fc_29n,
        output_path=out_pre,
        now=datetime(2026, 11, 23, 18, 0, tzinfo=MADRID_TZ),
    )
    txt_pre = out_pre.read_text(encoding="utf-8")
    meta_pre = _parse_embedded_payload(txt_pre)["metadata"]
    assert meta_pre["blackout_phase"] == "pre"
    assert meta_pre["live_blackout_active"] is False
    assert meta_pre["post_election_archival"] is False
    head_pre = txt_pre.split("<script>", 1)[0]
    assert 'class="badge badge-ok" id="blackout-badge"' in head_pre
    assert "6 días" in head_pre


def test_dashboard_date_and_datetime_formatting_exact() -> None:
    assert _format_es_date(None) == "—"
    assert _format_es_date("") == "—"
    assert _format_es_date("not-a-date") == "not-a-date"
    assert _format_es_date("2026-11-19") == "19 nov 2026"

    assert _format_es_date_range(None, None) == "—"
    assert _format_es_date_range("", "") == "—"
    assert _format_es_date_range(None, "2026-11-05") == "5 nov 2026"
    assert _format_es_date_range("2026-11-05", "2026-11-05") == "5 nov 2026"
    assert _format_es_date_range("2026-11-05T00:00:00", "2026-11-05") == "5 nov 2026"
    assert _format_es_date_range("2026-11-02", "2026-11-06") == "2–6 nov 2026"
    assert _format_es_date_range("2026-10-28", "2026-11-02") == "28 oct–2 nov 2026"
    assert _format_es_date_range("2025-12-28", "2026-01-03") == "28 dic 2025–3 ene 2026"
    assert _format_es_date_range("bad1", "bad2") == "bad2"

    assert _format_es_datetime(None) == "—"
    assert _format_es_datetime("") == "—"
    assert _format_es_datetime("bad-dt") == "bad-dt"
    assert _format_es_datetime("2026-11-23T14:30:00") == "23 nov 2026 · 14:30"
    assert _format_es_datetime("2026-11-23T14:30:00+01:00") == "23 nov 2026 · 14:30 CET"
    assert _format_es_datetime("2026-07-15T09:05:00+02:00") == "15 jul 2026 · 09:05 CEST"
    assert _format_es_datetime("2026-11-23T14:30:00+00:00") == "23 nov 2026 · 14:30 UTC"
    assert _format_es_datetime("2026-11-23T14:30:00Z") == "23 nov 2026 · 14:30 UTC"
    assert _format_es_datetime("2026-11-23T14:30:00-05:00") == "23 nov 2026 · 14:30 UTC-05:00"
    assert _format_es_datetime("2026-11-23T14:30:00+05:30") == "23 nov 2026 · 14:30 UTC+05:30"


def test_dashboard_latest_poll_fallbacks_ratings_override_and_corrupt_backtest(
    tmp_path: Path,
) -> None:
    # 1. Custom ratings_csv actually updates pollster_scorecard in embedded JSON
    ratings_csv = tmp_path / "custom_ratings.csv"
    with ratings_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(POLLSTER_RATINGS_COLUMNS))
        writer.writeheader()
        writer.writerow(
            {
                "pollster": "CustomLab",
                "n_elections": "3",
                "n_polls_2026": "12",
                "shrunk_mae": "1.23",
                "grade": "A",
                "grade_weight": "1.25",
                "herding_ratio": "0.95",
                "herding_penalty": "1.0",
                "delta_PP": "0.15",
                "delta_PSOE": "-0.10",
                "delta_VOX": "0.05",
                "delta_FA": "0.0",
                "delta_PODEMOS": "0.0",
            }
        )

    # Corrupt backtest_summary.json is ignored gracefully; missing metadata_dir falls back cleanly
    corrupt_bt = tmp_path / "corrupt_bt.json"
    corrupt_bt.write_text("{not valid json", encoding="utf-8")
    empty_meta = tmp_path / "empty_meta"
    empty_meta.mkdir()

    out_ratings = tmp_path / "dash_ratings.html"
    generate_dashboard(
        forecast_path=get_outputs_dir() / "forecast_29n.json",
        backtest_path=corrupt_bt,
        ratings_path=ratings_csv,
        metadata_dir=empty_meta,
        output_path=out_ratings,
    )
    txt_ratings = out_ratings.read_text(encoding="utf-8")
    payload_ratings = _parse_embedded_payload(txt_ratings)
    assert payload_ratings["backtest"] is None
    assert "No se encontró" in txt_ratings
    assert len(payload_ratings["pollster_scorecard"]) == 1
    assert payload_ratings["pollster_scorecard"][0]["pollster"] == "CustomLab"
    assert payload_ratings["pollster_scorecard"][0]["shrunk_mae"] == 1.23
    assert len(payload_ratings["constituencies"]) == 52
    madrid = next(c for c in payload_ratings["constituencies"] if c["cpro"] == "28")
    assert madrid["validos_prior"] == 38 * 55_000

    # 2. Missing optional backtest/ratings files fall back cleanly
    out_missing = tmp_path / "fallback_dash.html"
    generate_dashboard(
        forecast_path=get_outputs_dir() / "forecast_29n.json",
        backtest_path=tmp_path / "does_not_exist_bt.json",
        ratings_path=tmp_path / "does_not_exist_ratings.csv",
        output_path=out_missing,
    )
    assert "No se encontró" in out_missing.read_text(encoding="utf-8")

    # 3. _resolve_latest_poll_info CSV fallback for non-tracker (2026-11)
    real_29n = ForecastBundle.load_json(get_outputs_dir() / "forecast_29n.json")
    stripped_29n = ForecastBundle(
        metadata=replace(
            real_29n.metadata,
            latest_poll=None,
            n_polls_2026=None,
            n_polls_cycle=None,
        ),
        national=real_29n.national,
        tier_totals=real_29n.tier_totals,
        trend_series=real_29n.trend_series,
        constituencies=real_29n.constituencies,
        battlegrounds=real_29n.battlegrounds,
        investiture=real_29n.investiture,
        pollster_scorecard=real_29n.pollster_scorecard,
        sim_sample=real_29n.sim_sample,
    )
    out_29n_csv = tmp_path / "dash_29n_csv.html"
    generate_dashboard(
        bundle=stripped_29n,
        polls_dir=get_polls_dir(),
        output_path=out_29n_csv,
    )
    html_29n_csv = out_29n_csv.read_text(encoding="utf-8")
    p_29n_csv = _parse_embedded_payload(html_29n_csv)
    resolved_pollster = p_29n_csv["metadata"]["latest_poll"]["pollster"]
    assert resolved_pollster
    assert p_29n_csv["metadata"]["n_polls_2026"] > 0
    assert p_29n_csv["metadata"]["n_polls_cycle"] == p_29n_csv["metadata"]["n_polls_2026"]
    assert resolved_pollster in html_29n_csv

    # 4. _resolve_latest_poll_info CSV fallback for tracker (`next`) with national_tracker.csv
    real_tracker = ForecastBundle.load_json(get_outputs_dir() / "forecast_tracker.json")
    tracker_polls_dir = tmp_path / "tracker_polls"
    tracker_polls_dir.mkdir()
    with (tracker_polls_dir / "national_tracker.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        csv_writer = csv.writer(fh)
        csv_writer.writerow(
            [
                "election_id", "pollster", "media", "fieldwork_start", "fieldwork_end",
                "pub_date", "sample_size", "turnout", "is_cis", "PP", "PSOE", "VOX",
            ]
        )
        csv_writer.writerow(
            [
                "next", "TrackerCheckPoll", "DiarioTest", "2026-12-01", "2026-12-03",
                "2026-12-04", "1500", "", "false", "33.5", "29.0", "14.5",
            ]
        )
    stripped_tracker = ForecastBundle(
        metadata=replace(
            real_tracker.metadata,
            latest_poll=None,
            n_polls_cycle=None,
            as_of_date="2026-12-05",
        ),
        national=real_tracker.national,
        tier_totals=real_tracker.tier_totals,
        trend_series={
            **real_tracker.trend_series,
            "polls": [
                {
                    "date": "2026-11-29",
                    "pollster": "__29N_BASELINE__",
                    "is_cis": False,
                    "shares": {"PP": 0.32},
                },
                {
                    "date": "2026-12-02",
                    "pollster": "TrendFallbackFirm",
                    "is_cis": False,
                    "shares": {"PP": 0.33},
                },
            ],
        },
        constituencies=real_tracker.constituencies,
        battlegrounds=real_tracker.battlegrounds,
        investiture=real_tracker.investiture,
        pollster_scorecard=real_tracker.pollster_scorecard,
        sim_sample=real_tracker.sim_sample,
    )
    out_trk_csv = tmp_path / "dash_trk_csv.html"
    generate_dashboard(
        bundle=stripped_tracker,
        polls_dir=tracker_polls_dir,
        output_path=out_trk_csv,
    )
    html_trk_csv = out_trk_csv.read_text(encoding="utf-8")
    p_trk_csv = _parse_embedded_payload(html_trk_csv)
    assert p_trk_csv["metadata"]["latest_poll"]["pollster"] == "TrackerCheckPoll"
    assert p_trk_csv["metadata"]["n_polls_cycle"] == 1
    assert "TrackerCheckPoll (DiarioTest)" in html_trk_csv

    # 5. Corrupt poll CSV falls back cleanly to trend_series for both 29-N and tracker
    corrupt_polls_dir = tmp_path / "corrupt_polls"
    corrupt_polls_dir.mkdir()
    (corrupt_polls_dir / "national_2026.csv").write_text("bad,csv\n1", encoding="utf-8")
    (corrupt_polls_dir / "national_tracker.csv").write_text("bad,csv\n1", encoding="utf-8")

    payload_29n_trend = build_dashboard_payload(stripped_29n, polls_dir=corrupt_polls_dir)
    assert payload_29n_trend["metadata"]["latest_poll"] is not None
    assert payload_29n_trend["metadata"]["n_polls_2026"] > 0

    payload_trk_trend = build_dashboard_payload(stripped_tracker, polls_dir=corrupt_polls_dir)
    assert payload_trk_trend["metadata"]["latest_poll"]["pollster"] == "TrendFallbackFirm"
    assert payload_trk_trend["metadata"]["n_polls_cycle"] == 1

    # 6. Empty CSV + empty trend_series returns None cleanly and sets n_polls_cycle=0 in tracker
    empty_polls_dir = tmp_path / "empty_polls"
    empty_polls_dir.mkdir()
    empty_tracker = ForecastBundle(
        metadata=replace(real_tracker.metadata, latest_poll=None, n_polls_cycle=None),
        national=real_tracker.national,
        tier_totals=real_tracker.tier_totals,
        trend_series={**real_tracker.trend_series, "polls": []},
        constituencies=real_tracker.constituencies,
        battlegrounds=real_tracker.battlegrounds,
        investiture=real_tracker.investiture,
        pollster_scorecard=real_tracker.pollster_scorecard,
        sim_sample=real_tracker.sim_sample,
    )
    lp_empty_trk, _, n_cyc_empty = _resolve_latest_poll_info(
        empty_tracker, polls_dir=empty_polls_dir
    )
    assert lp_empty_trk is None
    assert n_cyc_empty == 0

    empty_29n = ForecastBundle(
        metadata=replace(
            real_29n.metadata, latest_poll=None, n_polls_2026=None, n_polls_cycle=None
        ),
        national=real_29n.national,
        tier_totals=real_29n.tier_totals,
        trend_series={**real_29n.trend_series, "polls": []},
        constituencies=real_29n.constituencies,
        battlegrounds=real_29n.battlegrounds,
        investiture=real_29n.investiture,
        pollster_scorecard=real_29n.pollster_scorecard,
        sim_sample=real_29n.sim_sample,
    )
    lp_empty_29n, n_2026_empty, n_cyc_29n = _resolve_latest_poll_info(
        empty_29n, polls_dir=empty_polls_dir
    )
    assert lp_empty_29n is None
    assert n_2026_empty is None
    assert n_cyc_29n is None
    empty_payload = build_dashboard_payload(empty_29n, polls_dir=empty_polls_dir)
    assert empty_payload["metadata"].get("n_polls_2026") is None
    assert empty_payload["metadata"].get("n_polls_cycle") is None

    # Pre-populated n_polls_2026 preserved across CSV and trend_series fallbacks
    preset_29n = ForecastBundle(
        metadata=replace(real_29n.metadata, latest_poll=None, n_polls_2026=777, n_polls_cycle=None),
        national=real_29n.national,
        tier_totals=real_29n.tier_totals,
        trend_series=real_29n.trend_series,
        constituencies=real_29n.constituencies,
        battlegrounds=real_29n.battlegrounds,
        investiture=real_29n.investiture,
        pollster_scorecard=real_29n.pollster_scorecard,
        sim_sample=real_29n.sim_sample,
    )
    _, n_csv_preset, _ = _resolve_latest_poll_info(preset_29n, polls_dir=get_polls_dir())
    assert n_csv_preset == 777
    _, n_trend_preset, _ = _resolve_latest_poll_info(preset_29n, polls_dir=corrupt_polls_dir)
    assert n_trend_preset == 777

    with pytest.raises(FileNotFoundError, match="Forecast JSON not found"):
        generate_dashboard(forecast_path=tmp_path / "missing_fc.json")

    # 7. _build_freshness_context malformed election_date / as_of_date
    bad_ctx = _build_freshness_context(
        {
            "tracker_mode": False,
            "election_date": "not-a-date",
            "as_of_date": "bad-as-of",
            "generated_at": "2026-11-23T12:00:00+01:00",
        }
    )
    assert bad_ctx["days_to_election"] is None
    assert bad_ctx["as_of_human"] == "bad-as-of"


def test_cli_dashboard_and_run_all_and_blackout_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()

    # 1. LOREG Art. 69.7 blackout guard on `run-all`
    res_blk = runner.invoke(
        app,
        ["run-all", "--offline", "--respect-blackout", "--now", "2026-11-26T12:00:00+01:00"],
    )
    assert res_blk.exit_code == 0, res_blk.output
    assert BLACKOUT_BANNER in res_blk.output

    # 2. `elecciones dashboard` CLI invocation into tmp output with structural verification
    out_cli_html = tmp_path / "cli_dash.html"
    res_dash = runner.invoke(app, ["dashboard", "--output", str(out_cli_html)])
    assert res_dash.exit_code == 0, res_dash.output
    assert out_cli_html.is_file()
    cli_html = out_cli_html.read_text(encoding="utf-8")
    cli_payload_str, cli_js = extract_inline_payload_and_js(cli_html)
    cli_payload = json.loads(cli_payload_str.replace("<\\/", "</"))
    assert len(cli_payload["constituencies"]) == 52
    assert sum(c["seats_2026"] for c in cli_payload["constituencies"]) == 350
    check_js_syntax(tmp_path, cli_js, filename="cli_dash.js")

    # 3. Full isolated `run-all --offline` using ELECCIONES_REPO_ROOT copy pointing cleanly at data/
    repo_root = Path(get_docs_dir()).parent
    iso_root = tmp_path / "repo"
    iso_root.mkdir()
    (iso_root / "pyproject.toml").symlink_to(repo_root / "pyproject.toml")
    shutil.copytree(
        repo_root / "data",
        iso_root / "data",
        ignore=shutil.ignore_patterns("raw_cache"),
    )
    monkeypatch.setenv("ELECCIONES_REPO_ROOT", str(iso_root))

    res_next = runner.invoke(
        app,
        [
            "run-all",
            "--offline",
            "--cycle",
            "next",
            "--n-sims",
            "500",
            "--backtest-sims",
            "40",
        ],
    )
    assert res_next.exit_code == 0, res_next.output
    assert "Pipeline complete" in res_next.output
    assert (iso_root / "data" / "outputs" / "pollster_ratings.csv").is_file()
    assert (iso_root / "data" / "outputs" / "backtest_summary.json").is_file()
    tr_json = iso_root / "data" / "outputs" / "forecast_tracker.json"
    assert tr_json.is_file()
    tr_payload = json.loads(tr_json.read_text(encoding="utf-8"))
    assert tr_payload["metadata"]["cycle_id"] == "next"
    assert tr_payload["metadata"]["tracker_mode"] is True
    assert tr_payload["metadata"]["baseline_election_id"] == "2026-11"
    assert tr_payload["metadata"]["blackout_active"] is False

    tr_html = (iso_root / "docs" / "index.html").read_text(encoding="utf-8")
    for dom_id in REQUIRED_DASHBOARD_IDS:
        assert f'id="{dom_id}"' in tr_html
    tr_payload_str, tr_js = extract_inline_payload_and_js(tr_html)
    tr_emb = json.loads(tr_payload_str.replace("<\\/", "</"))
    assert tr_emb["metadata"]["tracker_mode"] is True
    assert tr_emb["metadata"]["blackout_phase"] == "tracker"
    assert len(tr_emb["constituencies"]) == 52
    assert sum(c["seats_2026"] for c in tr_emb["constituencies"]) == 350
    assert tr_emb["backtest"] is not None
    assert tr_emb["backtest"]["total_constituency_races"] == 312
    check_js_syntax(tmp_path, tr_js, filename="tracker_dash.js")

    # 4. 29-N historical replay (`forecast --cycle 2026-11` + `dashboard`)
    res_29n = runner.invoke(
        app,
        [
            "forecast",
            "--cycle",
            "2026-11",
            "--as-of",
            "2026-11-16",
            "--n-sims",
            "500",
        ],
    )
    assert res_29n.exit_code == 0, res_29n.output
    fc_json = iso_root / "data" / "outputs" / "forecast_29n.json"
    assert fc_json.is_file()
    fc_payload = json.loads(fc_json.read_text(encoding="utf-8"))
    assert fc_payload["metadata"]["cycle_id"] == "2026-11"
    assert not fc_payload["metadata"].get("tracker_mode", False)
    assert fc_payload["metadata"]["latest_poll"] is not None
    assert fc_payload["metadata"]["latest_poll"]["fieldwork_end"] <= "2026-11-16"
    assert fc_payload["metadata"]["n_polls_2026"] > 0

    dash_29n = tmp_path / "dash_29n.html"
    res_d29 = runner.invoke(
        app,
        ["dashboard", "--cycle", "2026-11", "--output", str(dash_29n)],
    )
    assert res_d29.exit_code == 0, res_d29.output
    assert dash_29n.is_file()
    d29_emb = _parse_embedded_payload(dash_29n.read_text(encoding="utf-8"))
    assert d29_emb["metadata"]["cycle_id"] == "2026-11"
    assert d29_emb["metadata"]["tracker_mode"] is False

    # 5. Invalid --cycle fails cleanly with exit code 1 before any blackout early exit
    for cmd in (
        ["fetch", "--offline", "--cycle", "badcycle"],
        ["run-all", "--offline", "--cycle", "badcycle"],
    ):
        res_bad = runner.invoke(app, cmd)
        assert res_bad.exit_code == 1
        assert "Error:" in res_bad.output
