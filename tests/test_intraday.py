import unittest

import numpy as np
import pandas as pd

from main import Regime, RegimeDetector, Settings, SignalEngine


def make_ohlcv(seed, n=400, drift=0.00012, breakout=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    returns = drift + rng.normal(0, 0.0012, n)
    close = 100 * np.exp(np.cumsum(returns))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    volume = np.full(n, 1000.0)
    if breakout > 0:
        close[-1] = float(np.max(high[-21:-1])) * 1.003
    else:
        close[-1] = float(np.min(low[-21:-1])) * 0.997
    open_[-1] = close[-2]
    high[-1] = max(open_[-1], close[-1]) * 1.001
    low[-1] = min(open_[-1], close[-1]) * 0.999
    volume[-1] = 2000.0
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


class IntradayStrategyTests(unittest.TestCase):
    def test_intraday_timeframes_and_risk_defaults(self):
        settings = Settings()
        self.assertEqual(settings.timeframe_entry, "15m")
        self.assertEqual(settings.timeframe_regime, "1h")
        self.assertEqual(settings.max_holding_bars, 96)
        self.assertAlmostEqual(settings.risk_per_trade, 0.005)
        self.assertEqual(settings.max_positions, 2)

    def test_completed_hourly_regime_detects_uptrend(self):
        idx = pd.date_range("2025-01-01", periods=180, freq="1h", tz="UTC")
        x = np.arange(len(idx))
        close = 200 * np.exp(0.001 * x + 0.002 * np.sin(x / 7))
        open_ = np.r_[close[0], close[:-1]]
        frame = pd.DataFrame(
            {"open": open_, "high": np.maximum(open_, close) * 1.001,
             "low": np.minimum(open_, close) * 0.999, "close": close,
             "volume": np.full(len(idx), 1000.0)}, index=idx
        )
        regime = RegimeDetector().detect(frame)
        self.assertEqual(regime.direction, 1)
        self.assertEqual(regime.label, "UPTREND")

    def test_long_breakout_requires_up_hourly_regime(self):
        frame = make_ohlcv(3, breakout=1)
        regime = Regime("UPTREND", 1, 25.0, 0.01, 0.3, 0.3, 1.0)
        hourly = frame.resample("1h").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).dropna()
        signal = SignalEngine().generate(frame, hourly, regime)
        self.assertEqual(signal["side"], "LONG")
        self.assertEqual(signal["strategy"], "1H_TREND_15M_DONCHIAN_BREAKOUT")

    def test_short_breakout_requires_down_hourly_regime(self):
        frame = make_ohlcv(8, drift=-0.00012, breakout=-1)
        regime = Regime("DOWNTREND", -1, 25.0, 0.01, 0.3, 0.3, 1.0)
        hourly = frame.resample("1h").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).dropna()
        signal = SignalEngine().generate(frame, hourly, regime)
        self.assertEqual(signal["side"], "SHORT")


if __name__ == "__main__":
    unittest.main()
