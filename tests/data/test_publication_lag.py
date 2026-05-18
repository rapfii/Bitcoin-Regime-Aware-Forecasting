"""Unit tests for src.data.publication_lag.PublicationLagHandler.

Coverage targets:
    - Lag rule retrieval (known/unknown sources)
    - Lag application (index shifting)
    - merge_asof flag detection
    - Batch lag application
    - UTC validation on input DataFrames
    - Zero-lag sources remain unchanged
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.publication_lag import (
    LagRule,
    PublicationLagHandler,
)

# ── Helpers ──────────────────────────────────────────────────────


def _make_utc_df(
    start: str, periods: int, freq: str, columns: dict[str, list[float]]
) -> pd.DataFrame:
    """Create a DataFrame with UTC DatetimeIndex."""
    idx = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    df = pd.DataFrame(columns, index=idx)
    df.index.name = "timestamp"
    return df


# ── Test: Rule retrieval ─────────────────────────────────────────


class TestRuleRetrieval:
    def test_known_source(self) -> None:
        handler = PublicationLagHandler()
        rule = handler.get_rule("ohlcv")
        assert rule.source_name == "ohlcv"
        assert rule.lag_minutes == 0

    def test_unknown_source_raises(self) -> None:
        handler = PublicationLagHandler()
        with pytest.raises(KeyError, match="No lag rule defined"):
            handler.get_rule("nonexistent_source")

    def test_all_default_rules_exist(self) -> None:
        handler = PublicationLagHandler()
        expected = [
            "ohlcv", "funding_rates", "open_interest",
            "fear_greed", "liquidation_data",
        ]
        for name in expected:
            rule = handler.get_rule(name)
            assert isinstance(rule, LagRule)

    def test_custom_rules(self) -> None:
        custom = {
            "custom_source": LagRule(
                source_name="custom_source",
                lag_minutes=30,
                use_merge_asof=True,
                description="Custom test rule",
            )
        }
        handler = PublicationLagHandler(lag_rules=custom)
        rule = handler.get_rule("custom_source")
        assert rule.lag_minutes == 30


# ── Test: Lag application ────────────────────────────────────────


class TestLagApplication:
    def test_zero_lag_no_change(self) -> None:
        """OHLCV has 0 lag → index unchanged."""
        handler = PublicationLagHandler()
        df = _make_utc_df(
            "2024-01-01", 3, "h",
            {"close": [100.0, 101.0, 102.0]},
        )
        result = handler.apply_lag(df, "ohlcv")

        pd.testing.assert_index_equal(result.index, df.index)

    def test_positive_lag_shifts_index(self) -> None:
        """OI has 15 min lag → index shifted forward."""
        handler = PublicationLagHandler()
        df = _make_utc_df(
            "2024-01-01", 3, "4h",
            {"open_interest": [50000.0, 60000.0, 70000.0]},
        )
        original_index = df.index.copy()
        result = handler.apply_lag(df, "open_interest")

        expected_shift = pd.Timedelta(minutes=15)
        for orig, shifted in zip(
            original_index, result.index, strict=True
        ):
            assert shifted == orig + expected_shift

    def test_lag_does_not_mutate_original(self) -> None:
        handler = PublicationLagHandler()
        df = _make_utc_df(
            "2024-01-01", 3, "4h",
            {"open_interest": [50000.0, 60000.0, 70000.0]},
        )
        original_index = df.index.copy()
        handler.apply_lag(df, "open_interest")

        pd.testing.assert_index_equal(df.index, original_index)

    def test_lag_preserves_values(self) -> None:
        handler = PublicationLagHandler()
        df = _make_utc_df(
            "2024-01-01", 3, "4h",
            {"open_interest": [50000.0, 60000.0, 70000.0]},
        )
        result = handler.apply_lag(df, "open_interest")

        pd.testing.assert_series_equal(
            result["open_interest"].reset_index(drop=True),
            df["open_interest"].reset_index(drop=True),
        )

    def test_non_utc_raises(self) -> None:
        """DataFrame without UTC index must raise ValueError."""
        handler = PublicationLagHandler()
        idx = pd.date_range("2024-01-01", periods=3, freq="h")
        df = pd.DataFrame(
            {"close": [100.0, 101.0, 102.0]}, index=idx
        )
        with pytest.raises(ValueError, match="UTC-aware"):
            handler.apply_lag(df, "ohlcv")


# ── Test: merge_asof flag ────────────────────────────────────────


class TestMergeAsofFlag:
    def test_ohlcv_no_merge_asof(self) -> None:
        handler = PublicationLagHandler()
        assert not handler.requires_merge_asof("ohlcv")

    def test_fear_greed_requires_merge_asof(self) -> None:
        """FGI MUST use merge_asof, never shift(1)."""
        handler = PublicationLagHandler()
        assert handler.requires_merge_asof("fear_greed")

    def test_funding_requires_merge_asof(self) -> None:
        handler = PublicationLagHandler()
        assert handler.requires_merge_asof("funding_rates")

    def test_oi_requires_merge_asof(self) -> None:
        handler = PublicationLagHandler()
        assert handler.requires_merge_asof("open_interest")

    def test_liquidation_requires_merge_asof(self) -> None:
        handler = PublicationLagHandler()
        assert handler.requires_merge_asof("liquidation_data")


# ── Test: Batch lag application ──────────────────────────────────


class TestApplyAllLags:
    def test_apply_all(self) -> None:
        handler = PublicationLagHandler()
        datasets = {
            "ohlcv": _make_utc_df(
                "2024-01-01", 3, "h",
                {"close": [100.0, 101.0, 102.0]},
            ),
            "open_interest": _make_utc_df(
                "2024-01-01", 3, "4h",
                {"open_interest": [50000.0, 60000.0, 70000.0]},
            ),
        }
        result = handler.apply_all_lags(datasets)

        assert "ohlcv" in result
        assert "open_interest" in result
        # OHLCV unchanged (0 lag)
        pd.testing.assert_index_equal(
            result["ohlcv"].index, datasets["ohlcv"].index
        )
        # OI shifted by 15 min
        expected_shift = pd.Timedelta(minutes=15)
        assert (
            result["open_interest"].index[0]
            == datasets["open_interest"].index[0] + expected_shift
        )

    def test_unknown_source_passed_through(self) -> None:
        handler = PublicationLagHandler()
        df = _make_utc_df(
            "2024-01-01", 3, "h",
            {"value": [1.0, 2.0, 3.0]},
        )
        result = handler.apply_all_lags({"unknown_src": df})
        assert "unknown_src" in result
        pd.testing.assert_frame_equal(result["unknown_src"], df)


# ── Test: LagRule immutability ───────────────────────────────────


class TestLagRuleImmutability:
    def test_frozen_dataclass(self) -> None:
        rule = LagRule(
            source_name="test",
            lag_minutes=10,
            use_merge_asof=True,
            description="test",
        )
        with pytest.raises(AttributeError):
            rule.lag_minutes = 20  # type: ignore[misc]


# ── Test: Smoke test (__main__ block) ────────────────────────────


class TestSmokeTest:
    def test_main_block_runs(self) -> None:
        """Verify the __main__ block executes without error."""
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-m", "src.data.publication_lag"],
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).parents[2]),
        )
        assert result.returncode == 0
        assert "Publication Lag Rules" in result.stdout
