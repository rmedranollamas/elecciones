"""Centralized configuration, paths, LOREG legal parameters, and model hyperparameters."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal
from zoneinfo import ZoneInfo

from elecciones.schemas import (
    AUTONOMOUS_CITY_CPROS as AUTONOMOUS_CITY_CPROS,
)
from elecciones.schemas import (
    CONGRESS_TOTAL_SEATS as CONGRESS_TOTAL_SEATS,
)
from elecciones.schemas import (
    SENATE_DIRECT_SEATS as SENATE_DIRECT_SEATS,
)

if TYPE_CHECKING:
    import httpx

MADRID_TZ: Final[ZoneInfo] = ZoneInfo("Europe/Madrid")

DEFAULT_PROVINCE_THRESHOLD: Final[float] = 0.03

ALLOWED_SCRAPE_HOSTS: Final[frozenset[str]] = frozenset(
    {
        "en.wikipedia.org",
        "www.boe.es",
        "www.cis.es",
        "brujula29n.com",
        "raw.githubusercontent.com",
        "resultados-elecciones.rtve.es",
    }
)

ELECTION_DATE_2026: Final[date] = date(2026, 11, 29)
CAMPAIGN_CLIFF_DAYS_2026: Final[int] = 60
BLACKOUT_CUTOFF_DATE_2026: Final[date] = date(2026, 11, 23)
BLACKOUT_START_CET: Final[datetime] = datetime(2026, 11, 24, 0, 0, 0, tzinfo=MADRID_TZ)
BLACKOUT_END_CET: Final[datetime] = datetime(2026, 11, 29, 20, 0, 0, tzinfo=MADRID_TZ)
ELECTION_NIGHT_END_CET: Final[datetime] = datetime(2026, 11, 29, 23, 59, 59, tzinfo=MADRID_TZ)
CYCLE_BLACKOUT_WINDOWS: Final[dict[str, tuple[datetime, datetime]]] = {
    "2026-11": (BLACKOUT_START_CET, BLACKOUT_END_CET),
}
BLACKOUT_BANNER: Final[str] = (
    "LOREG Art. 69.7 blackout window active "
    "(2026-11-24 00:00 CET to 2026-11-29 20:00 CET); "
    "skipping poll fetching and automated forecast publication."
)
POST_ELECTION_BANNER: Final[str] = (
    "29-N election concluded (polls closed 2026-11-29 20:00 CET); "
    "pipeline is in archived post-election freeze."
)

ElectionLifecyclePhase = Literal["quiet", "campaign", "blackout", "polls_closed", "archived"]


@dataclass(frozen=True, slots=True)
class LifecycleStatus:
    """Explicit point-in-time electoral lifecycle classification (Europe/Madrid)."""

    timestamp_cet: datetime
    phase: ElectionLifecyclePhase
    blackout_active: bool
    post_election: bool
    cron_updates_halted: bool
    days_to_election: int


_ISO_DATE_RE: Final[re.Pattern[str]] = re.compile(r"^\d{4}-?\d{2}-?\d{2}$")

SIMULATION_SEED: Final[int] = 20261129
DEFAULT_N_SIMS: Final[int] = 50_000
BACKTEST_DEFAULT_N_SIMS: Final[int] = 2_000

HISTORICAL_ELECTION_DATES: Final[dict[str, date]] = {
    "2015-12": date(2015, 12, 20),
    "2016-06": date(2016, 6, 26),
    "2019-04": date(2019, 4, 28),
    "2019-11": date(2019, 11, 10),
    "2023-07": date(2023, 7, 23),
    "2026-11": ELECTION_DATE_2026,
}

# Generalized ongoing tracker configuration (post-29-N XVI Legislature)
CURRENT_TRACKER_CYCLE_ID: Final[str] = "next"
CURRENT_BASELINE_ELECTION_ID: Final[str] = "2026-11"
TRACKER_CYCLE_START_DATE: Final[date] = date(2026, 11, 30)
DEFAULT_NEXT_ELECTION_STATUTORY_DATE: Final[date] = date(2030, 11, 29)
SUPPORTED_CYCLES: Final[frozenset[str]] = frozenset({"next", "2026-11"})

# Recency-weighted pollster calibration weights (29-N carries ~64.5% of max 6-election total)
ELECTION_CALIBRATION_WEIGHTS: Final[dict[str, float]] = {
    "2026-11": 1.00,
    "2023-07": 0.30,
    "2019-11": 0.12,
    "2019-04": 0.07,
    "2016-06": 0.04,
    "2015-12": 0.02,
}

SEAT_TIER_THRESHOLDS: Final[dict[str, float]] = {
    "seguro": 0.99,
    "probable": 0.75,
    "en_juego": 0.25,
    "remoto": 0.05,
}


@dataclass(frozen=True, slots=True)
class ModelHyperparameters:
    """Default Stage 1-4 hyperparameters (updated by backtest calibration)."""

    half_life_campaign_days: float = 7.5
    half_life_quiet_days: float = 14.0
    sample_size_cap_general: int = 4000
    sample_size_cap_cis: int = 2000
    prior_mae_anchor: float = 1.80
    eb_rating_tau: float = 3.0
    eb_house_tau: float = 3.0
    herding_ratio_threshold: float = 0.55
    state_space_rw_var_per_day: float = 0.0014
    state_space_obs_scale: float = 0.045
    ensemble_weight_kernel: float = 0.45
    ensemble_weight_state_space: float = 0.55
    student_t_df: float = 5.0
    stage2_ipf_iters: int = 80
    stage2_prior_weight: float = 900.0
    stage2_cis_max_frac: float = 0.30
    stage2_cis_divisor: float = 2.5
    stage2_regional_divisor: float = 1.5
    sim_sample_size: int = 200


DEFAULT_HYPERPARAMETERS: Final[ModelHyperparameters] = ModelHyperparameters()

HTTP_USER_AGENT: Final[str] = (
    "elecciones-29n-predictor/0.2.0 (https://github.com/rmedranollamas/elecciones)"
)


def get_repo_root() -> Path:
    """Resolve repository root, honoring ``ELECCIONES_REPO_ROOT`` if set."""
    override = os.environ.get("ELECCIONES_REPO_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "elecciones").is_dir():
            return parent
    for parent in (here.parent, *here.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    return here.parents[2]


def get_data_dir() -> Path:
    return get_repo_root() / "data"


def get_metadata_dir() -> Path:
    return get_data_dir() / "metadata"


def get_elections_dir() -> Path:
    return get_data_dir() / "elections"


def get_polls_dir() -> Path:
    return get_data_dir() / "polls"


def get_outputs_dir() -> Path:
    return get_data_dir() / "outputs"


def get_raw_cache_dir() -> Path:
    return get_data_dir() / "raw_cache"


def get_docs_dir() -> Path:
    return get_repo_root() / "docs"


def _coerce_madrid_datetime(now: str | datetime | date | None = None) -> datetime:
    """Parse str/date/datetime cleanly into timezone-aware ``Europe/Madrid`` datetime."""
    if now is None:
        return datetime.now(MADRID_TZ)
    if isinstance(now, str):
        raw = now.strip()
        if not raw:
            raise ValueError("Empty timestamp passed to 'now'")
        if _ISO_DATE_RE.match(raw):
            d = date.fromisoformat(raw)
            return datetime(d.year, d.month, d.day, 12, 0, 0, tzinfo=MADRID_TZ)
        normalized = f"{raw[:-1]}+00:00" if raw.endswith(("Z", "z")) else raw
        parsed = datetime.fromisoformat(normalized)
        return (
            parsed.replace(tzinfo=MADRID_TZ)
            if parsed.tzinfo is None
            else parsed.astimezone(MADRID_TZ)
        )
    if isinstance(now, datetime):
        return now.replace(tzinfo=MADRID_TZ) if now.tzinfo is None else now.astimezone(MADRID_TZ)
    if isinstance(now, date):
        return datetime(now.year, now.month, now.day, 12, 0, 0, tzinfo=MADRID_TZ)
    raise TypeError(f"Unsupported type for 'now': {type(now).__name__}")


def evaluate_lifecycle(now: str | datetime | date | None = None) -> LifecycleStatus:
    """Evaluate the explicit 29-N electoral lifecycle state machine at ``now``."""
    dt = _coerce_madrid_datetime(now)
    days_left = (ELECTION_DATE_2026 - dt.date()).days
    blackout = BLACKOUT_START_CET <= dt < BLACKOUT_END_CET
    post = dt >= BLACKOUT_END_CET
    if dt > ELECTION_NIGHT_END_CET:
        phase: ElectionLifecyclePhase = "archived"
    elif post:
        phase = "polls_closed"
    elif blackout:
        phase = "blackout"
    elif days_left <= CAMPAIGN_CLIFF_DAYS_2026:
        phase = "campaign"
    else:
        phase = "quiet"
    return LifecycleStatus(
        timestamp_cet=dt,
        phase=phase,
        blackout_active=blackout,
        post_election=post,
        cron_updates_halted=dt >= BLACKOUT_START_CET,
        days_to_election=days_left,
    )


def resolve_cycle_id(cycle: str | None = None) -> str:
    """Resolve CLI/pipeline election cycle identifier (defaults to ongoing ``next`` tracker)."""
    if cycle is None or not str(cycle).strip():
        return CURRENT_TRACKER_CYCLE_ID
    raw = str(cycle).strip().lower()
    aliases = {
        "next": CURRENT_TRACKER_CYCLE_ID,
        "tracker": CURRENT_TRACKER_CYCLE_ID,
        "latest": CURRENT_TRACKER_CYCLE_ID,
        "post-2026": CURRENT_TRACKER_CYCLE_ID,
        "29n": "2026-11",
        "2026": "2026-11",
        "2026-11": "2026-11",
    }
    resolved = aliases.get(raw, raw)
    if resolved not in SUPPORTED_CYCLES:
        raise ValueError(
            f"Unsupported cycle {cycle!r}; expected one of {sorted(SUPPORTED_CYCLES)}"
        )
    return resolved


def get_forecast_output_path(
    cycle: str | None = None,
    outputs_dir: Path | None = None,
) -> Path:
    """Return canonical output JSON path for the requested forecast cycle."""
    resolved = resolve_cycle_id(cycle)
    out = outputs_dir or get_outputs_dir()
    if resolved == "2026-11":
        return out / "forecast_29n.json"
    return out / "forecast_tracker.json"


def is_in_blackout_window(
    now: str | datetime | date | None = None,
    *,
    cycle: str | None = None,
) -> bool:
    """Return True if ``now`` falls inside LOREG Art. 69.7 blackout window (Europe/Madrid).

    The prohibition for 29-N ran from ``2026-11-24 00:00 CET`` until polls closed at
    ``2026-11-29 20:00 CET``. Post-29-N ongoing tracking (``cycle='next'``) has no
    active blackout window unless explicitly pinned to a called future election in
    ``CYCLE_BLACKOUT_WINDOWS``.
    """
    dt = _coerce_madrid_datetime(now)
    target_cycle = "2026-11" if cycle is None else resolve_cycle_id(cycle)
    window = CYCLE_BLACKOUT_WINDOWS.get(target_cycle)
    if window is None:
        return False
    start_cet, end_cet = window
    return start_cet <= dt < end_cet


def is_cycle_post_election(
    now: str | datetime | date | None = None,
    *,
    cycle: str | None = None,
) -> bool:
    """Return True if ``now`` is at/after polls close for a completed election cycle."""
    dt = _coerce_madrid_datetime(now)
    target_cycle = "2026-11" if cycle is None else resolve_cycle_id(cycle)
    window = CYCLE_BLACKOUT_WINDOWS.get(target_cycle)
    if window is None:
        return False
    return dt >= window[1]


def atomic_write_bytes(path: Path, data: bytes) -> Path:
    """Atomically write ``data`` to ``path`` via a same-directory temp file."""
    if path.is_symlink():
        raise ValueError(f"Refusing to write to symlink path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def atomic_write_text(path: Path, content: str, *, encoding: str = "utf-8") -> Path:
    """Atomically write ``content`` to ``path`` via UTF-8 encoded temp file swap."""
    return atomic_write_bytes(path, content.encode(encoding))


def atomic_write_bytes_if_changed(path: Path, data: bytes) -> bool:
    """Atomically write ``data`` to ``path`` only if content differs; return True if written."""
    if path.is_symlink():
        raise ValueError(f"Refusing to write to symlink path: {path}")
    if path.is_file() and path.read_bytes() == data:
        return False
    atomic_write_bytes(path, data)
    return True


def atomic_write_text_if_changed(
    path: Path, content: str, *, encoding: str = "utf-8"
) -> bool:
    """Atomically write ``content`` to ``path`` only if encoded bytes differ."""
    return atomic_write_bytes_if_changed(path, content.encode(encoding))


def make_http_client(
    timeout: float = 30.0,
    *,
    allowed_hosts: frozenset[str] = ALLOWED_SCRAPE_HOSTS,
    transport: httpx.BaseTransport | None = None,
) -> httpx.Client:
    """Create a hardened ``httpx.Client`` with HTTPS/allowlist enforcement and fail-closed CA."""
    import ssl

    import httpx

    ca_bundle = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if ca_bundle:
        ca_path = Path(ca_bundle)
        if not ca_path.is_file():
            raise FileNotFoundError(f"Configured TLS CA bundle does not exist: {ca_bundle}")
        ssl_ctx: ssl.SSLContext | bool = ssl.create_default_context(cafile=str(ca_path))
    else:
        ssl_ctx = True

    http_proxy = os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")
    https_proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")

    mounts: dict[str, httpx.BaseTransport] = {}
    if http_proxy:
        mounts["http://"] = httpx.HTTPTransport(proxy=http_proxy, verify=ssl_ctx)
    if https_proxy:
        mounts["https://"] = httpx.HTTPTransport(proxy=https_proxy, verify=ssl_ctx)

    normalized_allowed = frozenset(h.strip().lower() for h in allowed_hosts if h and h.strip())

    def _validate_request(request: httpx.Request) -> None:
        host = (request.url.host or "").lower()
        if request.url.scheme != "https":
            raise httpx.UnsupportedProtocol(
                f"Refusing non-HTTPS outbound request to {request.url}"
            )
        if request.url.port not in (None, 443):
            raise httpx.UnsupportedProtocol(
                f"Refusing outbound HTTPS request to non-standard port "
                f"{request.url.port} on {host}"
            )
        if request.url.username or request.url.password:
            raise httpx.UnsupportedProtocol(
                f"Refusing outbound request with embedded credentials to {host}"
            )
        if not normalized_allowed or host not in normalized_allowed:
            raise httpx.UnsupportedProtocol(
                f"Refusing outbound request to unapproved host {host!r}"
            )

    return httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        max_redirects=5,
        verify=ssl_ctx,
        transport=transport,
        mounts=None if transport is not None else (mounts or None),
        trust_env=False,
        event_hooks={"request": [_validate_request]},
        headers={
            "User-Agent": HTTP_USER_AGENT,
            "Accept-Language": "es-ES,es;q=0.9,en;q=0.8",
        },
    )


def stream_download_bytes(
    client: httpx.Client,
    url: str,
    *,
    max_bytes: int = 25 * 1024 * 1024,
    expected_sha256: str | None = None,
    max_retries: int = 2,
    retry_backoff: float = 0.25,
) -> bytes:
    """Download ``url`` via streaming with strict size cap, retries, and optional SHA-256 check."""
    import time

    import httpx

    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes}")

    transient_statuses = frozenset({429, 500, 502, 503, 504})
    last_exc: Exception | None = None
    payload = b""

    for attempt in range(max_retries + 1):
        buf = bytearray()
        try:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                raw_len = resp.headers.get("Content-Length")
                if (
                    raw_len is not None
                    and raw_len.strip().isdigit()
                    and int(raw_len.strip()) > max_bytes
                ):
                    raise ValueError(
                        f"Remote payload exceeds max_bytes ({raw_len} > {max_bytes}): {url}"
                    )
                for chunk in resp.iter_bytes(chunk_size=65_536):
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        raise ValueError(
                            f"Streamed response exceeded max_bytes ({len(buf)} > {max_bytes}): "
                            f"{url}"
                        )
            payload = bytes(buf)
            last_exc = None
            break
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            last_exc = exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in transient_statuses:
                raise
            last_exc = exc
        if attempt < max_retries and retry_backoff > 0.0:
            time.sleep(retry_backoff * (attempt + 1))

    if last_exc is not None:
        raise last_exc

    if expected_sha256 is not None:
        actual = hashlib.sha256(payload).hexdigest().lower()
        if actual != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}"
            )
    return payload

