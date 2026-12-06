"""Behavioral unit tests for ``elecciones.config`` (paths, lifecycle, atomic IO, HTTP)."""

from __future__ import annotations

import hashlib
import ssl
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest

from elecciones.config import (
    BLACKOUT_END_CET,
    BLACKOUT_START_CET,
    MADRID_TZ,
    atomic_write_bytes,
    atomic_write_bytes_if_changed,
    atomic_write_text,
    atomic_write_text_if_changed,
    evaluate_lifecycle,
    get_data_dir,
    get_docs_dir,
    get_elections_dir,
    get_forecast_output_path,
    get_metadata_dir,
    get_outputs_dir,
    get_polls_dir,
    get_raw_cache_dir,
    get_repo_root,
    is_cycle_post_election,
    is_in_blackout_window,
    make_http_client,
    resolve_cycle_id,
    stream_download_bytes,
)


def test_repo_and_data_paths_honor_env_override_and_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ELECCIONES_REPO_ROOT", raising=False)
    default_root = get_repo_root()
    assert (default_root / "pyproject.toml").is_file()
    assert (default_root / "src" / "elecciones").is_dir()

    monkeypatch.setenv("ELECCIONES_REPO_ROOT", str(tmp_path))
    assert get_repo_root() == tmp_path.resolve()
    assert get_data_dir() == tmp_path.resolve() / "data"
    assert get_metadata_dir() == tmp_path.resolve() / "data" / "metadata"
    assert get_elections_dir() == tmp_path.resolve() / "data" / "elections"
    assert get_polls_dir() == tmp_path.resolve() / "data" / "polls"
    assert get_outputs_dir() == tmp_path.resolve() / "data" / "outputs"
    assert get_raw_cache_dir() == tmp_path.resolve() / "data" / "raw_cache"
    assert get_docs_dir() == tmp_path.resolve() / "docs"


def test_lifecycle_and_madrid_datetime_coercion() -> None:
    # Live default clock returns Madrid-aware datetime
    live = evaluate_lifecycle(None)
    assert live.timestamp_cet.tzinfo == MADRID_TZ

    # Compact YYYYMMDD string coerced to 12:00 Europe/Madrid
    compact = evaluate_lifecycle("20261125")
    assert compact.timestamp_cet == datetime(2026, 11, 25, 12, 0, 0, tzinfo=MADRID_TZ)
    assert compact.phase == "blackout"
    assert compact.blackout_active is True
    assert compact.cron_updates_halted is True

    # Date object & quiet/campaign/polls_closed/archived phases
    quiet = evaluate_lifecycle(date(2026, 8, 1))
    assert quiet.phase == "quiet"
    assert quiet.blackout_active is False
    assert quiet.post_election is False
    assert quiet.cron_updates_halted is False

    campaign = evaluate_lifecycle("2026-11-15")
    assert campaign.phase == "campaign"
    assert campaign.days_to_election == 14

    # Z-suffixed UTC timestamp converted into Europe/Madrid (2026-11-29 19:30Z == 20:30 CET)
    polls_closed = evaluate_lifecycle("2026-11-29T19:30:00Z")
    assert polls_closed.timestamp_cet == datetime(2026, 11, 29, 20, 30, 0, tzinfo=MADRID_TZ)
    assert polls_closed.phase == "polls_closed"
    assert polls_closed.post_election is True
    assert polls_closed.blackout_active is False

    # Naive datetime localized to Europe/Madrid; aware datetime converted from UTC
    archived = evaluate_lifecycle(datetime(2026, 11, 30, 8, 0, 0))
    assert archived.phase == "archived"
    assert archived.timestamp_cet.tzinfo == MADRID_TZ
    utc_dt = evaluate_lifecycle(datetime(2026, 11, 23, 23, 30, 0, tzinfo=UTC))
    assert utc_dt.timestamp_cet == BLACKOUT_START_CET + (
        datetime(2026, 11, 24, 0, 30, 0, tzinfo=MADRID_TZ) - BLACKOUT_START_CET
    )
    assert utc_dt.phase == "blackout"

    with pytest.raises(ValueError, match="Empty timestamp"):
        evaluate_lifecycle("   ")
    with pytest.raises(TypeError, match="Unsupported type"):
        evaluate_lifecycle(12345)  # type: ignore[arg-type]


def test_cycle_resolution_blackout_and_output_paths(tmp_path: Path) -> None:
    assert resolve_cycle_id(None) == "next"
    assert resolve_cycle_id("   ") == "next"
    for alias in ("next", "tracker", "latest", "post-2026"):
        assert resolve_cycle_id(alias) == "next"
    for alias in ("29n", "2026", "2026-11"):
        assert resolve_cycle_id(alias) == "2026-11"
    with pytest.raises(ValueError, match="Unsupported cycle"):
        resolve_cycle_id("2030")

    assert get_forecast_output_path("2026-11", outputs_dir=tmp_path) == (
        tmp_path / "forecast_29n.json"
    )
    assert get_forecast_output_path("next", outputs_dir=tmp_path) == (
        tmp_path / "forecast_tracker.json"
    )

    # Half-open blackout window [2026-11-24 00:00 CET, 2026-11-29 20:00 CET)
    assert is_in_blackout_window(BLACKOUT_START_CET) is True
    assert is_in_blackout_window(BLACKOUT_END_CET) is False
    assert is_in_blackout_window(BLACKOUT_START_CET, cycle="next") is False
    assert is_cycle_post_election(BLACKOUT_END_CET) is True
    assert is_cycle_post_election(BLACKOUT_END_CET, cycle="next") is False


def test_atomic_write_helpers_and_failure_cleanup(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "payload.txt"
    assert atomic_write_text_if_changed(target, "v1\n") is True
    assert target.read_text(encoding="utf-8") == "v1\n"
    stat1 = target.stat()
    assert atomic_write_text_if_changed(target, "v1\n") is False
    assert target.stat().st_mtime_ns == stat1.st_mtime_ns
    assert atomic_write_bytes_if_changed(target, b"v2\n") is True
    assert target.read_bytes() == b"v2\n"

    # Symlinks are refused by both atomic_write_bytes and atomic_write_bytes_if_changed
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        atomic_write_text(link, "evil")
    with pytest.raises(ValueError, match="symlink"):
        atomic_write_bytes_if_changed(link, b"evil")

    # Replace failure (target is an existing directory) cleans up .tmp file cleanly
    blocker_dir = tmp_path / "blocker_dir"
    blocker_dir.mkdir()
    with pytest.raises(IsADirectoryError):
        atomic_write_bytes(blocker_dir, b"should-fail")
    leftover_tmps = list(tmp_path.glob("*.tmp")) + list(tmp_path.glob(".*.tmp"))
    assert leftover_tmps == []
    assert blocker_dir.is_dir()


def test_make_http_client_security_controls_and_env_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Missing CA bundle fails closed with FileNotFoundError
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing_ca.pem"))
    with pytest.raises(FileNotFoundError, match="does not exist"):
        make_http_client()

    # Valid CA bundle + proxy env vars configure client cleanly
    default_ca = ssl.get_default_verify_paths().cafile
    if default_ca and Path(default_ca).is_file():
        monkeypatch.setenv("SSL_CERT_FILE", default_ca)
    else:
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:8888")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8888")
    with make_http_client() as proxied_client:
        assert isinstance(proxied_client, httpx.Client)
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)

    # Request hook rejects non-HTTPS, non-443, embedded creds, unapproved hosts, empty allowlist
    def _ok_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"ok")

    transport = httpx.MockTransport(_ok_handler)
    with make_http_client(transport=transport) as client:
        assert client.get("https://www.boe.es/ok").content == b"ok"

        for bad_url in (
            "http://www.boe.es/plain",
            "https://www.boe.es:8443/port",
            "https://user:secret@www.boe.es/creds",
            "https://evil.example/ssrf",
        ):
            with pytest.raises(httpx.UnsupportedProtocol):
                client.get(bad_url)

    with (
        make_http_client(allowed_hosts=frozenset(), transport=transport) as empty_allow,
        pytest.raises(httpx.UnsupportedProtocol, match="unapproved host"),
    ):
        empty_allow.get("https://www.boe.es/ok")


def test_stream_download_bytes_size_limits_retries_and_sha256() -> None:
    timeout_attempts = 0
    always_fail_attempts = 0

    def _chunk_stream() -> httpx.SyncByteStream:
        class _Chunked(httpx.SyncByteStream):
            def __iter__(self) -> Iterator[bytes]:
                yield b"x" * 100
                yield b"x" * 100

        return _Chunked()

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal timeout_attempts, always_fail_attempts
        if req.url.path == "/header-too-big":
            return httpx.Response(200, headers={"Content-Length": "1024"}, content=b"small")
        if req.url.path == "/stream-too-big":
            # Stream chunks without Content-Length header so chunk accumulator enforces max_bytes
            return httpx.Response(200, stream=_chunk_stream())
        if req.url.path == "/timeout-then-ok":
            timeout_attempts += 1
            if timeout_attempts == 1:
                raise httpx.ReadTimeout("timed out", request=req)
            return httpx.Response(200, content=b"after-timeout")
        if req.url.path == "/connect-always-fails":
            always_fail_attempts += 1
            raise httpx.ConnectError("connection refused", request=req)
        return httpx.Response(200, content=b"hello")

    with make_http_client(transport=httpx.MockTransport(_handler)) as client:
        with pytest.raises(ValueError, match="max_bytes must be positive"):
            stream_download_bytes(client, "https://www.boe.es/hello", max_bytes=0)

        with pytest.raises(ValueError, match="exceeds max_bytes"):
            stream_download_bytes(client, "https://www.boe.es/header-too-big", max_bytes=100)

        with pytest.raises(ValueError, match="Streamed response exceeded max_bytes"):
            stream_download_bytes(client, "https://www.boe.es/stream-too-big", max_bytes=50)

        recovered = stream_download_bytes(
            client,
            "https://www.boe.es/timeout-then-ok",
            max_retries=2,
            retry_backoff=0.001,
        )
        assert recovered == b"after-timeout"
        assert timeout_attempts == 2

        with pytest.raises(httpx.ConnectError):
            stream_download_bytes(
                client,
                "https://www.boe.es/connect-always-fails",
                max_retries=1,
                retry_backoff=0.0,
            )
        assert always_fail_attempts == 2

        digest = hashlib.sha256(b"hello").hexdigest()
        assert (
            stream_download_bytes(
                client,
                "https://www.boe.es/hello",
                expected_sha256=digest.upper(),
            )
            == b"hello"
        )
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            stream_download_bytes(
                client,
                "https://www.boe.es/hello",
                expected_sha256="0" * 64,
            )
