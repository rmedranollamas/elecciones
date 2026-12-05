"""Typer CLI entrypoint for ``elecciones`` (LOREG Art. 163 allocator & 29-N pipeline)."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
import typer.rich_utils as rich_utils
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.table import Table
from typer.core import TyperCommand, TyperGroup

from elecciones.config import (
    BLACKOUT_BANNER,
    CURRENT_TRACKER_CYCLE_ID,
    DEFAULT_N_SIMS,
    ELECTION_DATE_2026,
    HISTORICAL_ELECTION_DATES,
    POST_ELECTION_BANNER,
    SIMULATION_SEED,
    evaluate_lifecycle,
    get_docs_dir,
    get_elections_dir,
    get_forecast_output_path,
    get_metadata_dir,
    get_outputs_dir,
    get_polls_dir,
    is_cycle_post_election,
    is_in_blackout_window,
    resolve_cycle_id,
)
from elecciones.models.dhondt import allocate_dhondt_loreg
from elecciones.schemas import (
    AllocationInput,
    AllocationResult,
    BatchAllocationResult,
    SchemaValidationError,
    ThresholdExhaustionError,
    parse_allocation_payload,
)

# Prevent Rich/Click from truncating option help strings with "…" when COLUMNS is unset.
_HELP_WIDTH = 160
rich_utils.MAX_WIDTH = _HELP_WIDTH


class _WideHelpCommand(TyperCommand):
    """TyperCommand enforcing wide non-ellipsis help formatting."""

    def format_help(self, ctx: Any, formatter: Any) -> None:
        ctx.max_content_width = max(ctx.max_content_width or 0, _HELP_WIDTH)
        super().format_help(ctx, formatter)


class _WideHelpGroup(TyperGroup):
    """TyperGroup enforcing wide non-ellipsis help formatting across subcommands."""

    def format_help(self, ctx: Any, formatter: Any) -> None:
        ctx.max_content_width = max(ctx.max_content_width or 0, _HELP_WIDTH)
        super().format_help(ctx, formatter)


app = typer.Typer(
    name="elecciones",
    cls=_WideHelpGroup,
    no_args_is_help=True,
    add_completion=False,
    context_settings={"max_content_width": _HELP_WIDTH, "help_option_names": ["-h", "--help"]},
    help="Spain Congress statistical electoral poll tracker & LOREG Art. 163 toolkit.",
)


def _parse_strict_cli_iso_date(raw: str, flag_name: str) -> date:
    """Validate an ISO YYYY-MM-DD date CLI option cleanly."""
    try:
        return date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise SchemaValidationError(
            f"Invalid {flag_name} date {raw!r}; expected ISO YYYY-MM-DD"
        ) from exc


def _parse_optional_cli_datetime(now: str | None) -> datetime | None:
    if now is None:
        return None
    return evaluate_lifecycle(now).timestamp_cet


def _backtest_cache_is_fresh(
    bt_path: Path,
    *,
    elections_dir: Path,
    polls_dir: Path,
    metadata_dir: Path,
    min_n_sims: int = 1,
    horizons: tuple[int, ...] = (15, 6, 1),
    seed: int | None = None,
) -> bool:
    """Return True if cached ``backtest_summary.json`` matches current inputs & config."""
    if not bt_path.is_file():
        return False
    try:
        from elecciones.schemas import BacktestSummary

        summary = BacktestSummary.load_json(bt_path)
    except (OSError, ValueError, SchemaValidationError):
        return False

    cal_params = summary.calibrated_parameters
    cached_sha = cal_params.get("inputs_sha256")
    if isinstance(cached_sha, str) and cached_sha:
        from elecciones.backtest.runner import compute_backtest_inputs_sha256
        from elecciones.config import DEFAULT_HYPERPARAMETERS, SIMULATION_SEED

        expected_seed = SIMULATION_SEED if seed is None else int(seed)
        expected_sha = compute_backtest_inputs_sha256(
            polls_dir=polls_dir,
            elections_dir=elections_dir,
            metadata_dir=metadata_dir,
            hyperparams=DEFAULT_HYPERPARAMETERS,
            horizons=horizons,
            seed=expected_seed,
        )
        if cached_sha != expected_sha:
            return False
        cached_sims = cal_params.get("n_sims_per_race")
        if (
            not isinstance(cached_sims, int)
            or isinstance(cached_sims, bool)
            or cached_sims < int(min_n_sims)
        ):
            return False
        cached_horizons = cal_params.get("horizons")
        if isinstance(cached_horizons, list) and [int(x) for x in cached_horizons] != [
            int(x) for x in horizons
        ]:
            return False
        cached_seed = cal_params.get("seed")
        return not (
            isinstance(cached_seed, int)
            and not isinstance(cached_seed, bool)
            and cached_seed != expected_seed
        )

    bt_mtime = bt_path.stat().st_mtime
    deps: list[Path] = [
        polls_dir / "national_2015_2023.csv",
        polls_dir / "national_2026.csv",
        metadata_dir / "constituencies_2026.json",
    ]
    if elections_dir.is_dir():
        deps.extend(sorted(elections_dir.glob("*.csv")))
    return all(not (dep.is_file() and dep.stat().st_mtime > bt_mtime + 1e-6) for dep in deps)


def _resolve_effective_cycle(cycle: str | None, as_of: date | None) -> str:
    """Resolve CLI cycle option, defaulting to post-29N tracker unless pre-29N date given."""
    if cycle is not None:
        return resolve_cycle_id(cycle)
    if as_of is not None and as_of <= ELECTION_DATE_2026:
        return "2026-11"
    return CURRENT_TRACKER_CYCLE_ID


def _read_json_input(input_path: Path | None) -> Any:
    """Read allocation JSON payload from file path or stdin."""
    if input_path is None or str(input_path) == "-":
        if sys.stdin.isatty():
            raise SchemaValidationError("Provide --input <path.json> or pipe JSON via stdin.")
        raw_text = sys.stdin.read()
    else:
        if not input_path.is_file():
            raise SchemaValidationError(f"Input file not found: {input_path}")
        raw_text = input_path.read_text(encoding="utf-8")

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Invalid JSON input: {exc}") from exc


def _render_single_table(console: Console, res: AllocationResult) -> None:
    title = (
        f"LOREG Art. 163 Allocation ({rich_escape(str(res.cpro))})"
        if res.cpro
        else "LOREG Art. 163 Allocation"
    )
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("Party", style="bold")
    table.add_column("Eligible", justify="center")
    table.add_column("Seats", justify="right")
    elig_set = set(res.eligible_parties)
    ordered = sorted(res.seats.items(), key=lambda kv: (-kv[1], kv[0]))
    for party, seats in ordered:
        table.add_row(rich_escape(party), "yes" if party in elig_set else "no", str(seats))
    console.print(table)
    console.print(
        f"Valid votes: {res.valid_votes} | Cutoff quotient: {res.cutoff_quotient} | "
        f"Ties broken: {res.ties_broken}"
    )


def _render_batch_table(console: Console, batch: BatchAllocationResult) -> None:
    table = Table(
        title=f"National Congress Seats ({len(batch.constituencies)} districts)",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Party", style="bold")
    table.add_column("Seats", justify="right")
    for party, seats in sorted(batch.national_seats.items(), key=lambda kv: (-kv[1], kv[0])):
        if seats > 0:
            table.add_row(rich_escape(party), str(seats))
    console.print(table)
    console.print(
        f"Total seats allocated: {batch.total_seats} | Ties broken: {batch.total_ties_broken}"
    )


@app.command(name="allocate", cls=_WideHelpCommand)
def allocate_command(
    input_path: Annotated[
        Path | None,
        typer.Option("--input", "-i", help="JSON file path or '-' for stdin."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json/--table", help="Emit machine-readable JSON or Rich table."),
    ] = False,
    strict: Annotated[
        bool,
        typer.Option(
            "--strict/--no-strict",
            help="Error if valid votes yield zero eligible lists.",
        ),
    ] = False,
    quotients: Annotated[
        bool,
        typer.Option("--quotients/--no-quotients", help="Include quotient tables in JSON output."),
    ] = True,
) -> None:
    """Allocate LOREG Art. 163 D'Hondt seats from a single or multi-district JSON payload."""
    try:
        raw_payload = _read_json_input(input_path)
        parsed = parse_allocation_payload(raw_payload)
        if isinstance(parsed, AllocationInput):
            raw_null = raw_payload.get("null_votes", 0) if isinstance(raw_payload, dict) else 0
            res = allocate_dhondt_loreg(
                parsed,
                raise_on_exhaustion=strict,
                include_quotients=quotients,
                null_votes=raw_null,
            )
            if json_output:
                typer.echo(json.dumps(res.to_dict(include_quotients=quotients), indent=2))
            else:
                _render_single_table(Console(), res)
            return

        results: list[AllocationResult] = []
        raw_items = (
            raw_payload.get("constituencies") if isinstance(raw_payload, dict) else None
        )
        for idx, item in enumerate(parsed):
            raw_null = 0
            if (
                isinstance(raw_items, list)
                and idx < len(raw_items)
                and isinstance(raw_items[idx], dict)
            ):
                raw_null = raw_items[idx].get("null_votes", 0)
            results.append(
                allocate_dhondt_loreg(
                    item,
                    raise_on_exhaustion=strict,
                    include_quotients=quotients,
                    null_votes=raw_null,
                )
            )
        batch = BatchAllocationResult.from_results(results)
        if json_output:
            typer.echo(json.dumps(batch.to_dict(), indent=2))
        else:
            _render_batch_table(Console(), batch)
    except (
        SchemaValidationError,
        ThresholdExhaustionError,
        ValueError,
        OverflowError,
        OSError,
        UnicodeDecodeError,
    ) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="fetch", cls=_WideHelpCommand)
def fetch_command(
    since: Annotated[
        int,
        typer.Option("--since", help="Earliest general election year to ingest."),
    ] = 2015,
    cycle: Annotated[
        str | None,
        typer.Option(
            "--cycle",
            help="Target cycle: 'next' (post-29N tracker) or '2026-11' (29-N replay).",
        ),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline/--no-offline", help="Validate local snapshots without HTTP calls."),
    ] = False,
    respect_blackout: Annotated[
        bool,
        typer.Option(
            "--respect-blackout/--no-respect-blackout",
            help="Skip poll fetch during LOREG Art. 69.7 blackout window.",
        ),
    ] = True,
    force_post_election: Annotated[
        bool,
        typer.Option(
            "--force-post-election/--no-force-post-election",
            help="Allow live archival 29-N fetch after polls closed.",
        ),
    ] = False,
    now: Annotated[
        str | None,
        typer.Option("--now", help="Override timestamp (ISO-8601) for blackout testing."),
    ] = None,
) -> None:
    """Ingest election results, Wikipedia polls, and CIS #3584 into data/ snapshots."""
    try:
        resolved_cycle = resolve_cycle_id(cycle) if cycle is not None else None
        if respect_blackout and is_in_blackout_window(now, cycle=resolved_cycle):
            typer.echo(BLACKOUT_BANNER)
            return
        if (
            respect_blackout
            and not force_post_election
            and not offline
            and is_cycle_post_election(now, cycle=resolved_cycle)
        ):
            typer.echo("Post-election archival state (29-N complete); skipping live fetch.")
            return

        from elecciones.ingest import fetch_all

        summary = fetch_all(
            since=since,
            cycle=resolved_cycle,
            offline=offline,
            respect_blackout=respect_blackout,
            now=now,
        )
        console = Console()
        table = Table(
            title="Electoral Data Ingestion Summary",
            show_header=True,
            header_style="bold cyan",
        )
        n_el = len(HISTORICAL_ELECTION_DATES)
        table.add_column("Dataset", style="bold")
        table.add_column("Records / Status", justify="right")
        table.add_row("Constituencies (2026 BOE)", str(summary["constituencies"]))
        table.add_row("Parties (2026 BOE mask)", str(summary["parties"]))
        table.add_row(
            "Congress Elections Verified",
            f"{n_el} x 52 districts ({n_el * 350:,} seats)",
        )
        table.add_row("Europarl 2024 + Regional", "52 + 40 rows")
        table.add_row("Historical Polls (2015–2023)", str(summary["polls_2015_2023"]))
        table.add_row("29-N National Polls", str(summary["polls_2026_effective"]))
        table.add_row("Tracker National Polls ('next')", str(summary.get("polls_tracker", 0)))
        table.add_row("29-N Regional/Provincial Polls", str(summary["regional_polls_2026"]))
        table.add_row(
            "Tracker Regional/Provincial Polls",
            str(summary.get("regional_polls_tracker", 0)),
        )
        table.add_row("CIS #3584 Provincial (IPF)", str(summary["cis_3584_districts"]))
        b_rep = summary.get("brujula_reconciliation", {})
        if "matched_polls" in b_rep:
            flagged = len(b_rep.get("flagged_discrepancies", []))
            unmatched = len(b_rep.get("unmatched_in_wikipedia", []))
            table.add_row(
                "Brújula 29N Cross-Check",
                f"{b_rep['matched_polls']}/{b_rep['brujula_total']} matched "
                f"({flagged} flagged, {unmatched} wiki-unmatched)",
            )
        if "warning" in b_rep:
            table.add_row(
                "Brújula 29N Cross-Check",
                f"[yellow]Warning: {rich_escape(str(b_rep['warning']))}[/]",
            )
        if "rtve_2026_warning" in summary:
            table.add_row(
                "RTVE 29N Results",
                f"[yellow]Fallback (snapshot): "
                f"{rich_escape(str(summary['rtve_2026_warning']))}[/]",
            )
        console.print(table)
    except (FileNotFoundError, SchemaValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="ratings", cls=_WideHelpCommand)
def ratings_command(
    polls_dir: Annotated[
        Path | None,
        typer.Option("--polls-dir", help="Directory with historical and 2026 poll CSVs."),
    ] = None,
    elections_dir: Annotated[
        Path | None,
        typer.Option("--elections-dir", help="Directory with official election result CSVs."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output CSV path for pollster ratings."),
    ] = None,
) -> None:
    """Compute historical pollster MAE, grades, herding penalty, and house-effect anchors."""
    resolved_polls = polls_dir or get_polls_dir()
    resolved_elections = elections_dir or get_elections_dir()
    resolved_output = output or (get_outputs_dir() / "pollster_ratings.csv")
    try:
        from elecciones.models.pollster_ratings import (
            compute_pollster_ratings,
            save_pollster_ratings,
        )

        ratings = compute_pollster_ratings(
            polls_dir=resolved_polls,
            elections_dir=resolved_elections,
        )
        out_path = save_pollster_ratings(ratings, output_path=resolved_output)
        console = Console()
        table = Table(
            title=f"Pollster Accuracy & House-Effect Scorecard ({len(ratings)} houses)",
            show_header=True,
            header_style="bold cyan",
        )
        table.add_column("Pollster", style="bold")
        table.add_column("Grade", justify="center")
        table.add_column("Elec.", justify="right")
        table.add_column("2026", justify="right")
        table.add_column("Shrunk MAE", justify="right")
        table.add_column("Wt", justify="right")
        table.add_column("Herd.", justify="right")
        table.add_column("dPP", justify="right")
        table.add_column("dPSOE", justify="right")
        table.add_column("dVOX", justify="right")
        for r in ratings[:20]:
            table.add_row(
                rich_escape(r.pollster),
                rich_escape(r.grade),
                str(r.n_elections),
                str(r.n_polls_2026),
                f"{r.shrunk_mae:.2f}",
                f"{r.grade_weight:.2f}",
                f"{r.herding_penalty:.2f}",
                f"{r.delta_PP:+.2f}",
                f"{r.delta_PSOE:+.2f}",
                f"{r.delta_VOX:+.2f}",
            )
        console.print(table)
        console.print(f"Saved pollster ratings -> {rich_escape(str(out_path))}")
    except (FileNotFoundError, SchemaValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="backtest", cls=_WideHelpCommand)
def backtest_command(
    horizons: Annotated[
        str,
        typer.Option("--horizons", help="Comma-separated pre-election horizons (>= 1 day)."),
    ] = "15,6,1",
    n_sims: Annotated[
        int,
        typer.Option(
            "--n-sims",
            min=1,
            max=1_000_000,
            help="Monte Carlo draws per race in backtest (1..1,000,000).",
        ),
    ] = 250,
    seed: Annotated[
        int,
        typer.Option("--seed", help="PRNG seed for backtest reproducibility."),
    ] = SIMULATION_SEED,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output JSON path for backtest_summary.json."),
    ] = None,
) -> None:
    """Run nested leave-one-election-out calibration across 2015-D through 2026-N."""
    resolved_output = output or (get_outputs_dir() / "backtest_summary.json")
    try:
        parsed_horizons = [int(x.strip()) for x in horizons.split(",") if x.strip()]
        if not parsed_horizons or any(h < 1 for h in parsed_horizons):
            raise ValueError("Provide >= 1 integer horizons (each >= 1) in --horizons")

        from elecciones.backtest.runner import run_backtest

        summary = run_backtest(
            horizons=parsed_horizons,
            n_sims=n_sims,
            seed=seed,
            output_path=resolved_output,
        )
        console = Console()
        table = Table(
            title=(
                f"LOOCV Backtest Summary ({len(summary.elections)} elections, "
                f"{summary.total_constituency_races} races, {summary.total_seats} seats)"
            ),
            show_header=True,
            header_style="bold cyan",
        )
        table.add_column("Engine", style="bold")
        table.add_column("Vote MAE P/N", justify="right")
        table.add_column("Seat MAE P/N", justify="right")
        table.add_column("Brier", justify="right")
        table.add_column("LogLoss", justify="right")
        table.add_column("Vote Cov 80/95 (P)", justify="right")
        table.add_column("Vote Cov 80/95 (N)", justify="right")
        table.add_column("Seat Cov 80/95 (N)", justify="right")
        for m_name, m in summary.models.items():
            table.add_row(
                rich_escape(m_name),
                f"{m.vote_mae_provincial:.2f}/{m.vote_mae_national:.2f}",
                f"{m.seat_mae_provincial:.3f}/{m.seat_mae_national:.2f}",
                f"{m.brier_score:.4f}",
                f"{m.log_score:.4f}",
                f"{m.coverage_80_provincial_votes:.1%}/{m.coverage_95_provincial_votes:.1%}",
                f"{m.coverage_80_national_votes:.1%}/{m.coverage_95_national_votes:.1%}",
                f"{m.coverage_80_national_seats:.1%}/{m.coverage_95_national_seats:.1%}",
            )
        console.print(table)
        t_table = Table(
            title="Out-of-Sample Seat Tier Calibration",
            show_header=True,
            header_style="bold magenta",
        )
        t_table.add_column("Tier", style="bold")
        t_table.add_column("Hits / Total", justify="right")
        t_table.add_column("Hit Rate", justify="right")
        for t_name in ("seguro", "probable", "en_juego", "remoto"):
            tb = summary.tier_calibration.get(t_name)
            if tb:
                t_table.add_row(t_name, f"{tb.hits} / {tb.total}", f"{tb.hit_rate:.1%}")
        console.print(t_table)
        cp = summary.calibrated_parameters
        cov = cp.get("covariance", {})
        console.print(
            f"Calibrated ensemble weights (K/SS): {cp.get('ensemble_weight_kernel')}/"
            f"{cp.get('ensemble_weight_state_space')} | df={cov.get('student_t_df')} | "
            f"nat={cov.get('nat_scale')} ccaa={cov.get('ccaa_scale')} prov={cov.get('prov_scale')}"
        )
        console.print(f"Saved backtest summary -> {rich_escape(str(resolved_output))}")
    except (FileNotFoundError, SchemaValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="forecast", cls=_WideHelpCommand)
def forecast_command(
    cycle: Annotated[
        str | None,
        typer.Option(
            "--cycle",
            help="Target cycle: 'next' (default ongoing tracker) or '2026-11' (29-N replay).",
        ),
    ] = None,
    as_of: Annotated[
        str | None,
        typer.Option("--as-of", help="Cutoff date (YYYY-MM-DD) for point-in-time forecast."),
    ] = None,
    engine: Annotated[
        str,
        typer.Option("--engine", help="Stage 1 engine: ensemble, kernel, or state_space."),
    ] = "ensemble",
    exclude_cis_headline: Annotated[
        bool,
        typer.Option(
            "--exclude-cis-headline/--no-exclude-cis-headline",
            help="Exclude CIS from Stage 1 national headline and Stage 2 Step 3A.",
        ),
    ] = False,
    n_sims: Annotated[
        int,
        typer.Option(
            "--n-sims",
            min=1,
            max=1_000_000,
            help="Number of Monte Carlo election simulations (1..1,000,000).",
        ),
    ] = DEFAULT_N_SIMS,
    seed: Annotated[
        int,
        typer.Option("--seed", help="PRNG seed for Monte Carlo simulation."),
    ] = SIMULATION_SEED,
    manual_polls: Annotated[
        Path | None,
        typer.Option("--manual-polls", help="Optional override path for manual polls CSV."),
    ] = None,
    backtest_path: Annotated[
        Path | None,
        typer.Option("--backtest", help="Path to calibrated backtest_summary.json."),
    ] = None,
    respect_blackout: Annotated[
        bool,
        typer.Option(
            "--respect-blackout/--no-respect-blackout",
            help="Abort forecast generation during LOREG Art. 69.7 blackout window.",
        ),
    ] = False,
    now: Annotated[
        str | None,
        typer.Option("--now", help="Override timestamp (ISO-8601) for lifecycle checks."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output JSON path (defaults to cycle forecast file)."),
    ] = None,
) -> None:
    """Run Stages 1-4 across all 52 constituencies and save forecast JSON."""
    try:
        parsed_as_of: date | None = None
        if as_of is not None:
            parsed_as_of = _parse_strict_cli_iso_date(as_of, "--as-of")

        eff_cycle = _resolve_effective_cycle(cycle, parsed_as_of)
        resolved_output = output or get_forecast_output_path(eff_cycle)

        if engine not in {"ensemble", "kernel", "state_space"}:
            raise ValueError(
                f"Invalid --engine {engine!r}; expected ensemble, kernel, or state_space"
            )

        blackout_cycle = cycle if (cycle is not None or parsed_as_of is None) else eff_cycle
        if respect_blackout and is_in_blackout_window(now, cycle=blackout_cycle):
            typer.echo(BLACKOUT_BANNER)
            return
        ref_now = _parse_optional_cli_datetime(now)

        from elecciones.models.simulator import run_forecast_simulation
        from elecciones.schemas import ForecastEngine

        eng_lit: ForecastEngine = (
            "kernel"
            if engine == "kernel"
            else ("state_space" if engine == "state_space" else "ensemble")
        )
        bundle = run_forecast_simulation(
            as_of=parsed_as_of,
            cycle=eff_cycle,
            engine=eng_lit,
            exclude_cis_headline=exclude_cis_headline,
            n_sims=n_sims,
            seed=seed,
            manual_polls_path=manual_polls,
            backtest_summary_path=backtest_path,
            output_path=resolved_output,
            now=ref_now,
        )
        console = Console()
        title_prefix = (
            "Spain Congress Poll Tracker (Nowcast)"
            if bundle.metadata.tracker_mode
            else "Spain 29-N Congress Forecast"
        )
        table = Table(
            title=(
                f"{title_prefix} (as of {bundle.metadata.as_of_date}, "
                f"{bundle.metadata.n_sims:,} sims, {bundle.metadata.engine})"
            ),
            show_header=True,
            header_style="bold cyan",
        )
        table.add_column("Party", style="bold")
        table.add_column("Vote % (P10–P90)", justify="right")
        table.add_column("Mean Seats", justify="right")
        table.add_column("80% Range", justify="right")
        table.add_column("Seguro", justify="right")
        table.add_column("Probable", justify="right")
        table.add_column("En juego", justify="right")

        vs_map = bundle.national["vote_shares"]
        seats_map = bundle.national["seats"]
        for pid, s_obj in seats_map.items():
            vs = vs_map.get(pid, {})
            if s_obj["p95"] == 0 and vs.get("mean", 0.0) < 0.005:
                continue
            table.add_row(
                rich_escape(pid),
                f"{vs['mean'] * 100:.1f}% ({vs['p10'] * 100:.1f}–{vs['p90'] * 100:.1f})",
                f"{s_obj['mean']:.1f}",
                f"{s_obj['p10']}–{s_obj['p90']} (med {s_obj['median']})",
                str(s_obj["seguros"]),
                str(s_obj["probables"]),
                str(s_obj["en_juego"]),
            )
        console.print(table)

        inv_table = Table(
            title="Art. 99 CE Investiture Probabilities",
            show_header=True,
            header_style="bold green",
        )
        inv_table.add_column("Ballot", justify="center")
        inv_table.add_column("Coalition Scenario", style="bold")
        inv_table.add_column("Prob", justify="right")
        inv_table.add_column("Median", justify="right")
        for pact in bundle.investiture.first_ballot.values():
            inv_table.add_row(
                "1st (>=176)",
                rich_escape(pact.label),
                f"{pact.prob:.1%}",
                f"{pact.median_seats} ({pact.p10}–{pact.p90})",
            )
        for scen in bundle.investiture.second_ballot.values():
            inv_table.add_row(
                "2nd (Sí>No)",
                rich_escape(scen.label),
                f"{scen.prob:.1%}",
                f"{scen.median_margin:+d} margin",
            )
        console.print(inv_table)
        console.print(
            f"Art. 99.5 Deadlock Risk: {bundle.investiture.deadlock_prob:.1%} | "
            f"MC Runtime: {bundle.metadata.simulation_runtime_ms:.1f} ms | "
            f"Saved -> {rich_escape(str(resolved_output))}"
        )
    except (FileNotFoundError, SchemaValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="dashboard", cls=_WideHelpCommand)
def dashboard_command(
    cycle: Annotated[
        str | None,
        typer.Option(
            "--cycle",
            help="Target cycle: 'next' (default ongoing tracker) or '2026-11' (29-N replay).",
        ),
    ] = None,
    input_path: Annotated[
        Path | None,
        typer.Option("--input", "-i", help="Path to forecast JSON (tracker or 29-N)."),
    ] = None,
    backtest_path: Annotated[
        Path | None,
        typer.Option("--backtest", help="Path to backtest_summary.json."),
    ] = None,
    ratings_path: Annotated[
        Path | None,
        typer.Option("--ratings", help="Path to pollster_ratings.csv."),
    ] = None,
    respect_blackout: Annotated[
        bool,
        typer.Option(
            "--respect-blackout/--no-respect-blackout",
            help="Abort dashboard build during LOREG Art. 69.7 blackout window.",
        ),
    ] = False,
    now: Annotated[
        str | None,
        typer.Option("--now", help="Override timestamp (ISO-8601) for lifecycle checks."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output HTML path for standalone dashboard."),
    ] = None,
) -> None:
    """Compile zero-backend interactive HTML editorial dashboard into docs/index.html."""
    resolved_cycle: str | None = None
    if cycle is not None:
        try:
            resolved_cycle = resolve_cycle_id(cycle)
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
    if input_path is not None:
        resolved_input = input_path
    elif resolved_cycle is not None:
        resolved_input = get_forecast_output_path(resolved_cycle)
    else:
        tracker_json = get_forecast_output_path(CURRENT_TRACKER_CYCLE_ID)
        resolved_input = (
            tracker_json if tracker_json.is_file() else get_forecast_output_path("2026-11")
        )
    resolved_backtest = backtest_path or (get_outputs_dir() / "backtest_summary.json")
    resolved_ratings = ratings_path
    resolved_output = output or (get_docs_dir() / "index.html")
    try:
        if respect_blackout and is_in_blackout_window(now, cycle=resolved_cycle):
            typer.echo(BLACKOUT_BANNER)
            return

        from elecciones.viz.dashboard import generate_dashboard

        out_path = generate_dashboard(
            forecast_path=resolved_input,
            backtest_path=resolved_backtest,
            ratings_path=resolved_ratings,
            output_path=resolved_output,
        )
        size_kb = out_path.stat().st_size / 1024.0
        Console().print(
            f"Generated standalone editorial dashboard -> {rich_escape(str(out_path))} "
            f"({size_kb:.1f} KB)"
        )
    except (OSError, UnicodeDecodeError, SchemaValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="run-all", cls=_WideHelpCommand)
def run_all_command(
    cycle: Annotated[
        str | None,
        typer.Option(
            "--cycle",
            help="Target cycle: 'next' (default ongoing tracker) or '2026-11' (29-N replay).",
        ),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option("--offline/--no-offline", help="Use cached/committed CSV snapshots."),
    ] = False,
    respect_blackout: Annotated[
        bool,
        typer.Option(
            "--respect-blackout/--no-respect-blackout",
            help="Skip pipeline execution during LOREG Art. 69.7 blackout window.",
        ),
    ] = True,
    force_post_election: Annotated[
        bool,
        typer.Option(
            "--force-post-election/--no-force-post-election",
            help="Allow archival 29-N pipeline execution after polls closed.",
        ),
    ] = False,
    now: Annotated[
        str | None,
        typer.Option("--now", help="Override timestamp (ISO-8601) for blackout testing."),
    ] = None,
    as_of: Annotated[
        str | None,
        typer.Option("--as-of", help="Cutoff date (YYYY-MM-DD) for point-in-time forecast."),
    ] = None,
    engine: Annotated[
        str,
        typer.Option("--engine", help="Stage 1 engine: ensemble, kernel, or state_space."),
    ] = "ensemble",
    exclude_cis_headline: Annotated[
        bool,
        typer.Option(
            "--exclude-cis-headline/--no-exclude-cis-headline",
            help="Exclude CIS from Stage 1 national headline and Stage 2 Step 3A.",
        ),
    ] = False,
    manual_polls: Annotated[
        Path | None,
        typer.Option("--manual-polls", help="Optional override path for manual_polls_2026.csv."),
    ] = None,
    backtest_path: Annotated[
        Path | None,
        typer.Option("--backtest", help="Path to cached/output backtest_summary.json."),
    ] = None,
    recalibrate_backtest: Annotated[
        bool,
        typer.Option(
            "--recalibrate-backtest/--no-recalibrate-backtest",
            help="Force fresh LOOCV backtest recalibration instead of reusing fresh cache.",
        ),
    ] = False,
    n_sims: Annotated[
        int,
        typer.Option(
            "--n-sims",
            min=1,
            max=1_000_000,
            help="Number of Monte Carlo election simulations (1..1,000,000).",
        ),
    ] = DEFAULT_N_SIMS,
    backtest_sims: Annotated[
        int,
        typer.Option(
            "--backtest-sims",
            min=1,
            max=1_000_000,
            help="Monte Carlo draws per race during backtest (1..1,000,000).",
        ),
    ] = 250,
    seed: Annotated[
        int,
        typer.Option("--seed", help="PRNG seed for Monte Carlo simulation."),
    ] = SIMULATION_SEED,
) -> None:
    """Execute full pipeline: fetch -> ratings -> backtest -> forecast -> dashboard."""
    try:
        parsed_as_of: date | None = None
        if as_of is not None:
            parsed_as_of = _parse_strict_cli_iso_date(as_of, "--as-of")

        eff_cycle = _resolve_effective_cycle(cycle, parsed_as_of)

        blackout_cycle = cycle if (cycle is not None or parsed_as_of is None) else eff_cycle
        if respect_blackout and is_in_blackout_window(now, cycle=blackout_cycle):
            typer.echo(BLACKOUT_BANNER)
            return
        if (
            respect_blackout
            and not force_post_election
            and is_cycle_post_election(now, cycle=eff_cycle)
        ):
            typer.echo(POST_ELECTION_BANNER)
            return

        if engine not in {"ensemble", "kernel", "state_space"}:
            raise ValueError(
                f"Invalid --engine {engine!r}; expected ensemble, kernel, or state_space"
            )
        ref_now = _parse_optional_cli_datetime(now)

        from elecciones.backtest.runner import run_backtest
        from elecciones.ingest import fetch_all
        from elecciones.models.pollster_ratings import (
            compute_pollster_ratings,
            save_pollster_ratings,
        )
        from elecciones.models.simulator import run_forecast_simulation
        from elecciones.schemas import ForecastEngine
        from elecciones.viz.dashboard import generate_dashboard

        console = Console()
        console.print("[bold cyan]1/5[/] Ingesting & validating electoral datasets…")
        fetch_summary = fetch_all(
            cycle=eff_cycle,
            offline=offline,
            respect_blackout=respect_blackout,
            now=now,
        )
        b_rep = fetch_summary.get("brujula_reconciliation", {})
        if "matched_polls" in b_rep:
            flagged = len(b_rep.get("flagged_discrepancies", []))
            b_status = (
                f"{b_rep['matched_polls']}/{b_rep['brujula_total']} matched "
                f"({flagged} flagged)"
            )
        elif "warning" in b_rep:
            b_status = f"[yellow]Warning: {rich_escape(str(b_rep['warning']))}[/]"
        else:
            b_status = "skipped"
        console.print(
            f"   [dim]→ 2015–23: {fetch_summary['polls_2015_2023']} · "
            f"2026: {fetch_summary['polls_2026_effective']} · "
            f"Next tracker: {fetch_summary['polls_tracker_effective']} · "
            f"Brújula:[/] {b_status}"
        )
        if "rtve_2026_warning" in fetch_summary:
            console.print(
                "   [yellow]⚠ RTVE 29N fallback (using committed snapshot):[/] "
                f"{rich_escape(str(fetch_summary['rtve_2026_warning']))}"
            )

        console.print("[bold cyan]2/5[/] Computing pollster accuracy & house effects…")
        ratings = compute_pollster_ratings()
        ratings_out = save_pollster_ratings(ratings)

        bt_out = backtest_path or (get_outputs_dir() / "backtest_summary.json")
        if not recalibrate_backtest and _backtest_cache_is_fresh(
            bt_out,
            elections_dir=get_elections_dir(),
            polls_dir=get_polls_dir(),
            metadata_dir=get_metadata_dir(),
            min_n_sims=backtest_sims,
            horizons=(15, 6, 1),
            seed=seed,
        ):
            console.print(
                f"[bold cyan]3/5[/] Reusing cached LOOCV calibration -> "
                f"{rich_escape(str(bt_out))}"
            )
        else:
            console.print("[bold cyan]3/5[/] Running out-of-sample LOOCV calibration (2015–2026)…")
            run_backtest(
                horizons=(15, 6, 1),
                n_sims=backtest_sims,
                seed=seed,
                output_path=bt_out,
            )

        console.print(
            f"[bold cyan]4/5[/] Simulating {n_sims:,} elections "
            f"(cycle={eff_cycle}, engine={engine})…"
        )
        eng_lit: ForecastEngine = (
            "kernel"
            if engine == "kernel"
            else ("state_space" if engine == "state_space" else "ensemble")
        )
        fc_out = get_forecast_output_path(eff_cycle)
        bundle = run_forecast_simulation(
            as_of=parsed_as_of,
            cycle=eff_cycle,
            engine=eng_lit,
            exclude_cis_headline=exclude_cis_headline,
            n_sims=n_sims,
            seed=seed,
            manual_polls_path=manual_polls,
            backtest_summary_path=bt_out,
            output_path=fc_out,
            now=ref_now,
        )

        console.print("[bold cyan]5/5[/] Compiling standalone HTML dashboard…")
        dash_out = generate_dashboard(
            forecast_path=fc_out,
            backtest_path=bt_out,
            ratings_path=ratings_out,
            output_path=get_docs_dir() / "index.html",
        )
        console.print(
            f"[bold green]Pipeline complete[/] | Cycle {bundle.metadata.cycle_id} | "
            f"As of {bundle.metadata.as_of_date} | "
            f"MC {bundle.metadata.simulation_runtime_ms:.1f} ms | "
            f"Dashboard -> {rich_escape(str(dash_out))}"
        )
    except (FileNotFoundError, SchemaValidationError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
