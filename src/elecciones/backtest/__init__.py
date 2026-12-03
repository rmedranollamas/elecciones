"""Out-of-sample leave-one-election-out backtesting & hierarchical covariance calibration."""

from __future__ import annotations

from elecciones.backtest.runner import (
    compute_backtest_inputs_sha256,
    load_calibrated_config,
    run_backtest,
)

__all__ = [
    "compute_backtest_inputs_sha256",
    "load_calibrated_config",
    "run_backtest",
]
