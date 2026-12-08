"""Behavioral CLI tests for ``elecciones.cli`` via Typer's ``CliRunner``."""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from elecciones.cli import _backtest_cache_is_fresh, _read_json_input, app
from elecciones.config import (
    BLACKOUT_BANNER,
    BLACKOUT_CUTOFF_DATE_2026,
    POST_ELECTION_BANNER,
    get_data_dir,
    get_polls_dir,
    get_repo_root,
)
from elecciones.ingest.wikipedia import load_national_polls
from elecciones.schemas import BacktestSummary, ForecastBundle, SchemaValidationError

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _extract_embedded_dashboard_json(html: str) -> dict[str, Any]:
    match = re.search(
        r'<script id="elecciones-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert match is not None, "Missing elecciones-data embedded JSON script tag"
    parsed = json.loads(match.group(1))
    assert isinstance(parsed, dict)
    return parsed


def _create_isolated_repo(tmp_path: Path, *, copy_outputs: bool = True) -> Path:
    repo_root = get_repo_root()
    iso_root = tmp_path / "iso_repo"
    iso_root.mkdir(parents=True)
    (iso_root / "pyproject.toml").symlink_to(repo_root / "pyproject.toml")

    def _ignore(src: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        if "raw_cache" in names:
            ignored.add("raw_cache")
        if not copy_outputs and Path(src).name == "data" and "outputs" in names:
            ignored.add("outputs")
        return ignored

    shutil.copytree(get_data_dir(), iso_root / "data", ignore=_ignore)
    return iso_root


def _seed_matching_brujula_cache(raw_cache_dir: Path, polls_csv: Path) -> None:
    """Write a minimal valid brujula29n_datos.*.js matching a pre-blackout 29-N poll."""
    polls_2026 = load_national_polls(polls_csv)
    eligible = [
        p
        for p in polls_2026
        if not p.is_cis and p.fieldwork_end <= BLACKOUT_CUTOFF_DATE_2026
    ]
    sample_poll = eligible[-1]
    pct_map = {k: round(v * 100.0, 1) for k, v in sample_poll.party_shares.items()}
    payload = {
        "encuestas": {
            "encuestas": [
                {
                    "casa": sample_poll.pollster,
                    "medio": sample_poll.media,
                    "campo_ini": sample_poll.fieldwork_start.isoformat(),
                    "campo_fin": sample_poll.fieldwork_end.isoformat(),
                    "n": sample_poll.sample_size or 1200,
                    "pct": pct_map,
                }
            ]
        }
    }
    raw_cache_dir.mkdir(parents=True, exist_ok=True)
    (raw_cache_dir / "brujula29n_datos.cli01.js").write_text(
        f"window.__DATA__ = {json.dumps(payload)};",
        encoding="utf-8",
    )


def test_cli_help_formatting_has_no_ellipsis() -> None:
    runner = CliRunner()
    root_res = runner.invoke(app, ["--help"])
    assert root_res.exit_code == 0
    root_text = _strip_ansi(root_res.output)
    assert "…" not in root_text
    for cmd in ("allocate", "fetch", "ratings", "backtest", "forecast", "dashboard", "run-all"):
        assert cmd in root_text

    alloc_help = runner.invoke(app, ["allocate", "--help"])
    assert alloc_help.exit_code == 0
    alloc_text = _strip_ansi(alloc_help.output)
    assert "…" not in alloc_text
    assert "--no-quotients" in alloc_text


def test_cli_allocate_single_multi_stdin_no_quotients_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()

    # 1. Single-district JSON with --quotients vs --no-quotients
    single_payload = {
        "cpro": "28",
        "seats": 5,
        "blank_votes": 1000,
        "party_votes": {"PP": 50_000, "PSOE": 35_000, "VOX": 15_000, "SMALL": 1_000},
    }
    single_path = tmp_path / "single.json"
    single_path.write_text(json.dumps(single_payload), encoding="utf-8")

    res_with_q = runner.invoke(app, ["allocate", "--input", str(single_path), "--json"])
    assert res_with_q.exit_code == 0, res_with_q.output
    data_q = json.loads(res_with_q.stdout)
    assert data_q["seats"] == {"PP": 3, "PSOE": 2, "VOX": 0, "SMALL": 0}
    assert "quotient_table" in data_q and "quotients" in data_q

    res_no_q = runner.invoke(
        app, ["allocate", "--input", str(single_path), "--json", "--no-quotients"]
    )
    assert res_no_q.exit_code == 0, res_no_q.output
    data_no_q = json.loads(res_no_q.stdout)
    assert data_no_q["seats"] == {"PP": 3, "PSOE": 2, "VOX": 0, "SMALL": 0}
    assert "quotient_table" not in data_no_q
    assert "quotients" not in data_no_q

    # 2. Explicit '--input -' stdin pipe with Rich table output
    res_stdin_table = runner.invoke(
        app,
        ["allocate", "--input", "-"],
        input=json.dumps(single_payload),
    )
    assert res_stdin_table.exit_code == 0, res_stdin_table.output
    norm_stdin = " ".join(_strip_ansi(res_stdin_table.output).split())
    assert "LOREG Art. 163 Allocation (28)" in norm_stdin
    assert "Valid votes: 102000" in norm_stdin

    # 3. Multi-district batch Rich table output (_render_batch_table) & null_votes propagation
    batch_payload = {
        "constituencies": [
            {
                "cpro": "51",
                "seats": 1,
                "is_autonomous_city": True,
                "blank_votes": 200,
                "null_votes": 150,
                "party_votes": {"PP": 15_000, "PSOE": 12_000, "VOX": 100},
            },
            {
                "cpro": "52",
                "seats": 1,
                "is_autonomous_city": True,
                "blank_votes": 100,
                "null_votes": 90,
                "party_votes": {"PP": 11_000, "PSOE": 13_000, "VOX": 100},
            },
        ]
    }
    batch_path = tmp_path / "batch.json"
    batch_path.write_text(json.dumps(batch_payload), encoding="utf-8")

    res_batch_table = runner.invoke(app, ["allocate", "--input", str(batch_path)])
    assert res_batch_table.exit_code == 0, res_batch_table.output
    norm_batch = " ".join(_strip_ansi(res_batch_table.output).split())
    assert "National Congress Seats (2 districts)" in norm_batch
    assert "Total seats allocated: 2" in norm_batch

    res_batch_json = runner.invoke(app, ["allocate", "--input", str(batch_path), "--json"])
    assert res_batch_json.exit_code == 0, res_batch_json.output
    batch_data = json.loads(res_batch_json.stdout)
    assert batch_data["total_seats"] == 2
    assert batch_data["national_seats"] == {"PP": 1, "PSOE": 1, "VOX": 0}

    dict_batch = {
        "constituencies": {
            "51": {"seats": 1, "party_votes": {"PP": 15_000, "PSOE": 12_000}}
        }
    }
    res_dict_batch = runner.invoke(
        app, ["allocate", "--input", "-", "--json"], input=json.dumps(dict_batch)
    )
    assert res_dict_batch.exit_code == 0, res_dict_batch.output
    assert json.loads(res_dict_batch.stdout)["national_seats"] == {"PP": 1, "PSOE": 0}

    # Verify multi-district null_votes is propagated to allocate_dhondt_loreg (negative fails)
    bad_null_batch = {
        "constituencies": [
            {
                "cpro": "51",
                "seats": 1,
                "is_autonomous_city": True,
                "null_votes": -5,
                "party_votes": {"PP": 100},
            }
        ]
    }
    res_bad_null = runner.invoke(
        app, ["allocate", "--input", "-"], input=json.dumps(bad_null_batch)
    )
    assert res_bad_null.exit_code == 1
    assert "Error:" in res_bad_null.output

    # 4. Error paths: missing file, malformed JSON, strict exhaustion, interactive TTY stdin
    res_missing = runner.invoke(app, ["allocate", "--input", str(tmp_path / "missing.json")])
    assert res_missing.exit_code == 1
    assert "Input file not found" in res_missing.output

    bad_json_path = tmp_path / "bad.json"
    bad_json_path.write_text("{not json", encoding="utf-8")
    res_bad_json = runner.invoke(app, ["allocate", "--input", str(bad_json_path)])
    assert res_bad_json.exit_code == 1
    assert "Invalid JSON input" in res_bad_json.output

    exhausted_payload = {
        "seats": 3,
        "blank_votes": 1000,
        "party_votes": {"A": 10, "B": 10},
    }
    res_strict = runner.invoke(
        app,
        ["allocate", "--input", "-", "--strict"],
        input=json.dumps(exhausted_payload),
    )
    assert res_strict.exit_code == 1
    assert "Error:" in res_strict.output

    class _TtyStream(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdin", _TtyStream())
    with pytest.raises(SchemaValidationError, match=r"Provide --input <path\.json>"):
        _read_json_input(None)


def test_cli_forecast_cycle_autodetect_custom_paths_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    iso_root = _create_isolated_repo(tmp_path, copy_outputs=True)
    for fname in ("national_tracker.csv", "regional_tracker.csv", "manual_polls_next.csv"):
        tracker_csv = iso_root / "data" / "polls" / fname
        if tracker_csv.is_file():
            header = tracker_csv.read_text(encoding="utf-8").splitlines()[0]
            tracker_csv.write_text(header + "\n", encoding="utf-8")
    monkeypatch.setenv("ELECCIONES_REPO_ROOT", str(iso_root))
    runner = CliRunner()

    # 1. --as-of <= 2026-11-29 without --cycle auto-selects 2026-11
    fc_29n = tmp_path / "fc_auto_29n.json"
    res_29n = runner.invoke(
        app,
        ["forecast", "--as-of", "2026-11-16", "--n-sims", "20", "--output", str(fc_29n)],
    )
    assert res_29n.exit_code == 0, res_29n.output
    b_29n = ForecastBundle.load_json(fc_29n)
    assert b_29n.metadata.cycle_id == "2026-11"
    assert b_29n.metadata.tracker_mode is False
    assert b_29n.metadata.as_of_date == "2026-11-16"

    # 2. No --cycle/as-of auto-selects 'next' tracker & forwards --manual-polls/--backtest
    custom_manual = tmp_path / "custom_manual_next.csv"
    base_header = (
        (get_polls_dir() / "manual_polls_next.csv").read_text(encoding="utf-8").splitlines()[0]
    )
    cols = base_header.split(",")
    row = {c: "" for c in cols}
    row.update(
        {
            "action": "add",
            "election_id": "next",
            "pollster": "CliCustomHouse",
            "media": "CliMedia",
            "fieldwork_start": "2026-12-01",
            "fieldwork_end": "2026-12-03",
            "pub_date": "2026-12-04",
            "sample_size": "1500",
            "is_cis": "false",
            "PP": "33.0",
            "PSOE": "29.0",
            "VOX": "15.0",
            "FA": "6.0",
        }
    )
    custom_manual.write_text(
        base_header + "\n" + ",".join(row[c] for c in cols) + "\n",
        encoding="utf-8",
    )
    custom_bt = iso_root / "data" / "outputs" / "backtest_summary.json"

    fc_next = tmp_path / "fc_auto_next.json"
    res_next = runner.invoke(
        app,
        [
            "forecast",
            "--n-sims",
            "20",
            "--manual-polls",
            str(custom_manual),
            "--backtest",
            str(custom_bt),
            "--output",
            str(fc_next),
        ],
    )
    assert res_next.exit_code == 0, res_next.output
    b_next = ForecastBundle.load_json(fc_next)
    assert b_next.metadata.cycle_id == "next"
    assert b_next.metadata.tracker_mode is True
    assert b_next.metadata.n_polls_cycle == 1
    assert b_next.metadata.latest_poll is not None
    assert b_next.metadata.latest_poll["pollster"] == "CliCustomHouse"

    # 3. Blackout exit, pre-blackout --now, invalid --engine, invalid --as-of
    res_blk = runner.invoke(
        app,
        ["forecast", "--respect-blackout", "--now", "2026-11-26T12:00:00+01:00"],
    )
    assert res_blk.exit_code == 0
    assert BLACKOUT_BANNER in res_blk.output

    res_pre = runner.invoke(
        app,
        [
            "forecast",
            "--cycle",
            "2026-11",
            "--now",
            "2026-11-23T12:00:00+01:00",
            "--n-sims",
            "20",
            "--output",
            str(tmp_path / "pre_now.json"),
        ],
    )
    assert res_pre.exit_code == 0, res_pre.output
    assert ForecastBundle.load_json(tmp_path / "pre_now.json").metadata.blackout_active is False

    res_bad_eng = runner.invoke(app, ["forecast", "--engine", "bogus"])
    assert res_bad_eng.exit_code == 1
    assert "Invalid --engine" in res_bad_eng.output

    res_bad_asof = runner.invoke(app, ["forecast", "--as-of", "bad-date"])
    assert res_bad_asof.exit_code == 1
    assert "Invalid --as-of date" in res_bad_asof.output


def test_cli_dashboard_fallback_ratings_override_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    iso_root = _create_isolated_repo(tmp_path, copy_outputs=True)
    monkeypatch.setenv("ELECCIONES_REPO_ROOT", str(iso_root))
    runner = CliRunner()

    # 1. Remove forecast_tracker.json so dashboard auto-falls back to forecast_29n.json
    tracker_path = iso_root / "data" / "outputs" / "forecast_tracker.json"
    tracker_path.unlink()

    # Provide custom ratings CSV and verify it overrides pollster_scorecard in output HTML JSON
    custom_ratings = tmp_path / "custom_ratings.csv"
    fieldnames = [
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
    ]
    with custom_ratings.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "pollster": "CliOverrideHouse",
                "n_elections": "5",
                "n_polls_2026": "12",
                "shrunk_mae": "1.05",
                "grade": "A",
                "grade_weight": "1.2",
                "herding_ratio": "0.95",
                "herding_penalty": "1.0",
                "delta_PP": "0.1",
                "delta_PSOE": "-0.1",
                "delta_VOX": "0.0",
                "delta_FA": "0.0",
                "delta_PODEMOS": "0.0",
            }
        )

    out_html = tmp_path / "fallback_dash.html"
    res_dash = runner.invoke(
        app,
        ["dashboard", "--ratings", str(custom_ratings), "--output", str(out_html)],
    )
    assert res_dash.exit_code == 0, res_dash.output
    payload = _extract_embedded_dashboard_json(out_html.read_text(encoding="utf-8"))
    assert payload["metadata"]["cycle_id"] == "2026-11"
    scorecard_names = [row["pollster"] for row in payload["pollster_scorecard"]]
    assert scorecard_names == ["CliOverrideHouse"]

    # 2. Explicit --cycle 2026-11, blackout exit, invalid --cycle, missing --input
    out_29n = tmp_path / "dash_29n.html"
    res_29n = runner.invoke(
        app,
        ["dashboard", "--cycle", "2026-11", "--output", str(out_29n)],
    )
    assert res_29n.exit_code == 0, res_29n.output
    dash_payload = _extract_embedded_dashboard_json(out_29n.read_text(encoding="utf-8"))
    assert dash_payload["metadata"]["cycle_id"] == "2026-11"

    res_blk = runner.invoke(
        app,
        ["dashboard", "--respect-blackout", "--now", "2026-11-26T12:00:00+01:00"],
    )
    assert res_blk.exit_code == 0
    assert BLACKOUT_BANNER in res_blk.output

    res_bad_cycle = runner.invoke(app, ["dashboard", "--cycle", "bogus"])
    assert res_bad_cycle.exit_code == 1
    assert "Unsupported cycle" in res_bad_cycle.output

    res_missing = runner.invoke(
        app, ["dashboard", "--input", str(tmp_path / "missing.json")]
    )
    assert res_missing.exit_code == 1
    assert "Error:" in res_missing.output


def test_cli_fetch_ratings_backtest_cache_and_run_all_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    iso_root = _create_isolated_repo(tmp_path, copy_outputs=True)
    monkeypatch.setenv("ELECCIONES_REPO_ROOT", str(iso_root))
    runner = CliRunner()

    # 1. Seed matching Brújula JS in raw_cache so fetch & run-all exercise matched_polls output
    _seed_matching_brujula_cache(
        iso_root / "data" / "raw_cache",
        iso_root / "data" / "polls" / "national_2026.csv",
    )
    res_fetch = runner.invoke(app, ["fetch", "--offline", "--cycle", "2026-11"])
    assert res_fetch.exit_code == 0, res_fetch.output
    compact_fetch = re.sub(r"\s+", "", _strip_ansi(res_fetch.output).replace("│", ""))
    assert "1/1matched(0flagged,0wiki-unmatched)" in compact_fetch

    # fetch blackout, post-election, and invalid cycle exits
    res_fetch_blk = runner.invoke(
        app, ["fetch", "--offline", "--respect-blackout", "--now", "2026-11-26T12:00:00+01:00"]
    )
    assert res_fetch_blk.exit_code == 0
    assert BLACKOUT_BANNER in res_fetch_blk.output

    res_fetch_post = runner.invoke(
        app, ["fetch", "--respect-blackout", "--now", "2026-12-01T10:00:00+01:00"]
    )
    assert res_fetch_post.exit_code == 0
    assert "Post-election archival state" in res_fetch_post.output

    res_fetch_bad = runner.invoke(app, ["fetch", "--offline", "--cycle", "bogus"])
    assert res_fetch_bad.exit_code == 1
    assert "Unsupported cycle" in res_fetch_bad.output

    # 2. _backtest_cache_is_fresh error / mismatch / missing elections_dir checks
    bt_path = iso_root / "data" / "outputs" / "backtest_summary.json"
    polls_dir = iso_root / "data" / "polls"
    elections_dir = iso_root / "data" / "elections"
    metadata_dir = iso_root / "data" / "metadata"

    assert not _backtest_cache_is_fresh(
        tmp_path / "nonexistent_bt.json",
        elections_dir=elections_dir,
        polls_dir=polls_dir,
        metadata_dir=metadata_dir,
    )
    corrupt_bt = tmp_path / "corrupt_bt.json"
    corrupt_bt.write_text("{corrupt", encoding="utf-8")
    assert not _backtest_cache_is_fresh(
        corrupt_bt,
        elections_dir=elections_dir,
        polls_dir=polls_dir,
        metadata_dir=metadata_dir,
    )
    # Legacy cache (no inputs_sha256) with missing elections_dir still evaluates mtime cleanly
    legacy_bt = tmp_path / "legacy_bt.json"
    bt_obj = BacktestSummary.load_json(bt_path)
    legacy_params = {k: v for k, v in bt_obj.calibrated_parameters.items() if k != "inputs_sha256"}
    BacktestSummary(
        elections=bt_obj.elections,
        total_constituency_races=bt_obj.total_constituency_races,
        total_seats=bt_obj.total_seats,
        horizons=bt_obj.horizons,
        models=bt_obj.models,
        tier_calibration=bt_obj.tier_calibration,
        calibrated_parameters=legacy_params,
        per_election=bt_obj.per_election,
    ).save_json(legacy_bt)
    assert _backtest_cache_is_fresh(
        legacy_bt,
        elections_dir=tmp_path / "missing_elec",
        polls_dir=polls_dir,
        metadata_dir=metadata_dir,
    )

    # 3. run-all error guards & lifecycle exits
    res_bad_asof = runner.invoke(app, ["run-all", "--as-of", "bad-date", "--no-respect-blackout"])
    assert res_bad_asof.exit_code == 1
    assert "Invalid --as-of date" in res_bad_asof.output

    res_bad_eng = runner.invoke(app, ["run-all", "--engine", "bogus", "--no-respect-blackout"])
    assert res_bad_eng.exit_code == 1
    assert "Invalid --engine" in res_bad_eng.output

    res_ra_blk = runner.invoke(
        app,
        ["run-all", "--offline", "--respect-blackout", "--now", "2026-11-26T12:00:00+01:00"],
    )
    assert res_ra_blk.exit_code == 0
    assert BLACKOUT_BANNER in res_ra_blk.output

    res_post = runner.invoke(
        app,
        ["run-all", "--cycle", "2026-11", "--now", "2026-12-01T10:00:00+01:00"],
    )
    assert res_post.exit_code == 0
    assert POST_ELECTION_BANNER in res_post.output

    # 4. backtest invalid horizons & ratings error handling
    res_bt_bad = runner.invoke(app, ["backtest", "--horizons", "bad"])
    assert res_bt_bad.exit_code == 1
    assert "Error:" in res_bt_bad.output

    res_bt_zero = runner.invoke(app, ["backtest", "--horizons", "0"])
    assert res_bt_zero.exit_code == 1
    assert ">= 1" in res_bt_zero.output

    bad_polls_dir = tmp_path / "bad_polls"
    bad_polls_dir.mkdir()
    (bad_polls_dir / "national_2015_2023.csv").write_text(
        "election_id,pollster,fieldwork_start,fieldwork_end,PP\n"
        "2023-07,Bad,not-a-date,2023-07-01,30\n",
        encoding="utf-8",
    )
    res_rat_err = runner.invoke(
        app,
        [
            "ratings",
            "--polls-dir",
            str(bad_polls_dir),
            "--elections-dir",
            str(elections_dir),
            "--output",
            str(tmp_path / "out_ratings.csv"),
        ],
    )
    assert res_rat_err.exit_code == 1
    assert "Error:" in res_rat_err.output

    # 5. Fast real run-all --recalibrate-backtest with Brújula matched output (slim polls)
    slim_root = _create_isolated_repo(tmp_path / "slim", copy_outputs=False)
    # Keep 4 polls from 2023-07 and 1 pre-blackout non-CIS poll from 2026-11
    hist_csv = slim_root / "data" / "polls" / "national_2015_2023.csv"
    with hist_csv.open("r", encoding="utf-8", newline="") as fh:
        hist_rows = list(csv.DictReader(fh))
        hist_header = list(hist_rows[0].keys())
    subset_23 = [r for r in hist_rows if r["election_id"] == "2023-07"][-4:]
    with hist_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=hist_header)
        writer.writeheader()
        writer.writerows(subset_23)

    p26_csv = slim_root / "data" / "polls" / "national_2026.csv"
    with p26_csv.open("r", encoding="utf-8", newline="") as fh:
        p26_rows = list(csv.DictReader(fh))
        p26_header = list(p26_rows[0].keys())
    eligible_26 = [
        r
        for r in p26_rows
        if r.get("is_cis", "").lower() != "true"
        and r["fieldwork_end"] <= BLACKOUT_CUTOFF_DATE_2026.isoformat()
    ]
    with p26_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=p26_header)
        writer.writeheader()
        writer.writerow(eligible_26[-1])

    _seed_matching_brujula_cache(slim_root / "data" / "raw_cache", p26_csv)

    monkeypatch.setenv("ELECCIONES_REPO_ROOT", str(slim_root))
    res_recal = runner.invoke(
        app,
        [
            "run-all",
            "--offline",
            "--cycle",
            "2026-11",
            "--now",
            "2026-11-23T12:00:00+01:00",
            "--recalibrate-backtest",
            "--backtest-sims",
            "10",
            "--n-sims",
            "30",
        ],
    )
    assert res_recal.exit_code == 0, res_recal.output
    norm_recal = " ".join(_strip_ansi(res_recal.output).replace("│", " ").split())
    assert "1/1 matched" in norm_recal
    assert "Running out-of-sample LOOCV calibration" in norm_recal
    assert "Pipeline complete" in norm_recal
    assert (slim_root / "data" / "outputs" / "backtest_summary.json").is_file()
    assert (slim_root / "data" / "outputs" / "forecast_29n.json").is_file()
    assert (slim_root / "docs" / "index.html").is_file()

    # Fast ratings & backtest CLI table rendering on slim_root
    slim_ratings = tmp_path / "slim_ratings.csv"
    res_rat_ok = runner.invoke(
        app,
        [
            "ratings",
            "--polls-dir",
            str(slim_root / "data" / "polls"),
            "--elections-dir",
            str(slim_root / "data" / "elections"),
            "--output",
            str(slim_ratings),
        ],
    )
    assert res_rat_ok.exit_code == 0, res_rat_ok.output
    assert slim_ratings.is_file()
    assert "Saved pollster ratings" in res_rat_ok.output

    slim_bt = tmp_path / "slim_bt.json"
    res_bt_ok = runner.invoke(
        app,
        ["backtest", "--horizons", "1", "--n-sims", "5", "--output", str(slim_bt)],
    )
    assert res_bt_ok.exit_code == 0, res_bt_ok.output
    assert BacktestSummary.load_json(slim_bt).elections == ("2023-07", "2026-11")
    assert "LOOCV Backtest Summary" in res_bt_ok.output

    # 6. run-all runtime error exit when required input snapshot is missing
    broken_root = tmp_path / "broken_repo"
    broken_root.mkdir()
    monkeypatch.setenv("ELECCIONES_REPO_ROOT", str(broken_root))
    res_broken = runner.invoke(app, ["run-all", "--offline", "--cycle", "next"])
    assert res_broken.exit_code == 1
    assert "Error:" in res_broken.output
