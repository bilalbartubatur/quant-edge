from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
import requests


# ======================================================================
# config/settings.py
# ======================================================================
def _f(k, d):
    try:
        return float(os.getenv(k, d))
    except (TypeError, ValueError):
        return float(d)


@dataclass(frozen=True)
class Settings:
    exchange_id: str = field(default_factory=lambda: (os.getenv('EXCHANGE_ID') or 'binanceusdm'))
    symbols: tuple[str, ...] = ('BTC/USDT:USDT', 'ETH/USDT:USDT', 'SOL/USDT:USDT')
    timeframe_entry: str = '1h'
    timeframe_regime: str = '4h'
    initial_capital: float = field(default_factory=lambda: _f('INITIAL_CAPITAL', 10000))
    risk_per_trade: float = field(default_factory=lambda: _f('RISK_PER_TRADE', .005))
    target_annual_vol: float = .20
    max_vol_scale: float = 1.5
    max_positions: int = 2
    max_leverage: float = 3.0
    daily_loss_limit: float = .03
    max_drawdown: float = .12
    max_open_risk: float = .015
    max_symbol_risk: float = .0075
    max_gross_leverage: float = 2.5
    min_notional: float = 10.
    taker_fee: float = .0005
    maker_fee: float = .0002
    slippage: float = .0003
    atr_sl_mult: float = 2.2
    atr_tp_mult: float = 3.5
    atr_trail_mult: float = 2.5
    max_holding_bars: int = 120
    entry_threshold: float = .28
    cooldown_hours: int = 6
    stoploss_guard_trades: int = 3
    stoploss_guard_hours: int = 24
    stoploss_guard_per_side: bool = False
    low_profit_window: int = 8
    low_profit_threshold: float = -.015
    max_consecutive_losses: int = 4
    liquidation_safety_buffer: float = .05
    max_adverse_funding_rate: float = .0015
    data_limit: int = 45000
    warmup_bars: int = 850
    maintenance_margin_rate: float = .005  # Conservative default; exchange tier tables override when matched.
    liquidation_fee: float = .005
    funding_required: bool = True
    mark_price_required: bool = True
    periods_per_year: int = 365
    dsr_significance_level: float = .95
    state_file: str = field(default_factory=lambda: (os.getenv('STATE_FILE') or 'state/paper_state.json'))
    telegram_token: str = field(default_factory=lambda: os.getenv('TELEGRAM_BOT_TOKEN', ''))
    telegram_chat_id: str = field(default_factory=lambda: os.getenv('TELEGRAM_CHAT_ID', ''))

    def __post_init__(self):
        if self.initial_capital <= 0 or not 0 < self.risk_per_trade <= .05:
            raise ValueError('Invalid capital/risk settings')
        if self.max_leverage < 1 or self.max_positions < 1:
            raise ValueError('Invalid leverage/position settings')
        if self.max_consecutive_losses < 1:
            raise ValueError('Invalid max_consecutive_losses')
        if not 0 <= self.liquidation_safety_buffer < .5:
            raise ValueError('Invalid liquidation_safety_buffer')


# ======================================================================
# data/validation.py
# ======================================================================
REQUIRED = {'open', 'high', 'low', 'close', 'volume'}
SECONDS = {'1m': 60, '5m': 300, '15m': 900, '30m': 1800, '1h': 3600, '2h': 7200, '4h': 14400, '1d': 86400}


def validate_ohlcv(df, timeframe):
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f'Missing OHLCV fields: {sorted(missing)}')
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError('Index must be timezone-aware UTC')
    if str(df.index.tz) not in ('UTC', 'utc'):
        df = df.tz_convert('UTC')
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError('Unsorted/duplicate candles')
    if df[list(REQUIRED)].isna().any().any():
        raise ValueError('NaN in OHLCV')
    if (df.high < df[['open', 'close', 'low']].max(axis=1)).any() or (df.low > df[['open', 'close', 'high']].min(axis=1)).any():
        raise ValueError('Invalid OHLC range')
    if (df.volume < 0).any() or (df[['open', 'high', 'low', 'close']] <= 0).any().any():
        raise ValueError('Invalid prices/volume')
    if timeframe not in SECONDS:
        raise ValueError(f'Unsupported timeframe {timeframe}')


def only_closed(df, timeframe, now=None):
    if timeframe not in SECONDS:
        raise ValueError(f'Unsupported timeframe {timeframe}')
    now = now or pd.Timestamp.now(tz='UTC')
    return df.loc[df.index + pd.Timedelta(seconds=SECONDS[timeframe]) <= now].copy()


def check_gaps(df, timeframe, max_gap_multiple=1.5):
    if len(df) < 2:
        return []
    sec = SECONDS[timeframe]
    diffs = df.index.to_series().diff().dt.total_seconds()
    return [str(t) for t in diffs[diffs > sec * max_gap_multiple].index]


def check_stale_candles(df, consecutive_flat=6):
    """Detect runs of identical OHLC closes with zero price movement (feed freeze)."""
    if len(df) < consecutive_flat:
        return []
    flat = (df['open'] == df['high']) & (df['high'] == df['low']) & (df['low'] == df['close'])
    runs = flat.rolling(consecutive_flat).sum()
    return [str(t) for t in runs[runs >= consecutive_flat].index]


def check_funding_intervals(funding_df):
    """Inspect historical funding settlement intervals without assuming a fixed 8h cadence."""
    if funding_df is None or funding_df.empty:
        return {'status': 'EMPTY', 'intervals_hours': [], 'has_gaps': False}
    if not isinstance(funding_df.index, pd.DatetimeIndex) or funding_df.index.tz is None:
        raise ValueError('Funding index must be timezone-aware UTC')
    if not funding_df.index.is_monotonic_increasing or funding_df.index.has_duplicates:
        raise ValueError('Funding timestamps must be sorted and unique')
    if funding_df['rate'].isna().any():
        raise ValueError('NaN in funding rates')
    if len(funding_df) < 2:
        return {'status': 'OK', 'intervals_hours': [], 'has_gaps': False}
    diffs_h = funding_df.index.to_series().diff().dropna().dt.total_seconds() / 3600.0
    unique_h = sorted({round(float(x), 2) for x in diffs_h})
    median_h = float(diffs_h.median())
    has_gaps = bool((diffs_h > median_h * 1.5).any()) if median_h > 0 else False
    return {'status': 'OK', 'intervals_hours': unique_h, 'median_hours': median_h, 'has_gaps': has_gaps}


# ======================================================================
# data/market_data.py
# ======================================================================
class MarketDataFetcher:
    def __init__(self, settings, exchange=None):
        self.s = settings
        if exchange is None:
            import ccxt
            cls = getattr(ccxt, settings.exchange_id)
            exchange = cls({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
        self.exchange = exchange
        self.exchange.load_markets()
        for sym in settings.symbols:
            m = self.exchange.market(sym)
            if not m.get('contract') or not m.get('linear') or m.get('settle') != 'USDT':
                raise ValueError(f'{sym} is not a USDT linear perpetual')

    def fetch_ohlcv(self, symbol, timeframe, limit):
        if not self.exchange.has.get('fetchOHLCV'):
            raise RuntimeError('fetchOHLCV unsupported')
        step = self.exchange.parse_timeframe(timeframe) * 1000
        since = self.exchange.milliseconds() - limit * step
        rows = []
        seen = set()
        page = min(1000, limit)
        while len(rows) < limit:
            batch = self.exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=min(page, limit - len(rows)))
            if not batch:
                break
            for r in batch:
                if int(r[0]) not in seen:
                    rows.append(r)
                    seen.add(int(r[0]))
            nxt = int(batch[-1][0]) + step
            if nxt <= since or len(batch) < 2:
                break
            since = nxt
            time.sleep(self.exchange.rateLimit / 1000)
        if not rows:
            raise RuntimeError(f'No OHLCV for {symbol}/{timeframe}')
        df = pd.DataFrame(rows, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df.index = pd.to_datetime(df.pop('timestamp'), unit='ms', utc=True)
        df = df.sort_index()
        df = df[~df.index.duplicated(keep='last')]
        validate_ohlcv(df, timeframe)
        gaps = check_gaps(df, timeframe)
        if gaps:
            raise RuntimeError(f'OHLCV gaps detected ({len(gaps)}); refusing to silently fill')
        return df.tail(limit)

    def fetch_funding_history(self, symbol, since_ms, until_ms=None):
        if not self.exchange.has.get('fetchFundingRateHistory'):
            raise RuntimeError('Funding history unsupported by exchange')
        out = []
        cursor = since_ms
        step_guard = 0
        while cursor < (until_ms or self.exchange.milliseconds()):
            params = {'until': until_ms} if until_ms else {}
            batch = self.exchange.fetch_funding_rate_history(symbol, since=cursor, limit=1000, params=params)
            if not batch:
                break
            out.extend(batch)
            ts = [int(x.get('timestamp') or x.get('fundingTimestamp') or 0) for x in batch]
            nxt = max(ts) + 1 if ts else cursor + 1
            if nxt <= cursor:
                break
            cursor = nxt
            step_guard += 1
            if step_guard > 100:
                raise RuntimeError('Funding pagination safety stop')
            if len(batch) < 1000:
                break
            time.sleep(self.exchange.rateLimit / 1000)
        out = sorted(
            {int(x.get('timestamp') or x.get('fundingTimestamp')): x for x in out if x.get('timestamp') or x.get('fundingTimestamp')}.values(),
            key=lambda x: int(x.get('timestamp') or x.get('fundingTimestamp')),
        )
        return (
            pd.DataFrame([
                {
                    'timestamp': pd.to_datetime(int(x.get('timestamp') or x.get('fundingTimestamp')), unit='ms', utc=True),
                    'rate': float(x['fundingRate']),
                    'mark_price': float(x.get('markPrice') or (x.get('info') or {}).get('markPrice') or 0),
                }
                for x in out
            ]).set_index('timestamp')
            if out
            else pd.DataFrame(columns=['rate', 'mark_price'], index=pd.DatetimeIndex([], tz='UTC'))
        )

    def fetch_funding_rate(self, symbol):
        """Fetch latest funding rate info via CCXT when supported."""
        if not self.exchange.has.get('fetchFundingRate'):
            return None
        fr = self.exchange.fetch_funding_rate(symbol)
        rate = fr.get('fundingRate')
        return float(rate) if rate is not None else None

    def fetch_mark_ohlcv(self, symbol, timeframe, limit):
        if not self.exchange.has.get('fetchOHLCV'):
            raise RuntimeError('Mark OHLCV unavailable')
        step = self.exchange.parse_timeframe(timeframe) * 1000
        since = self.exchange.milliseconds() - limit * step
        rows = []
        seen = set()
        while len(rows) < limit:
            batch = self.exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=min(1000, limit - len(rows)), params={'price': 'mark'})
            if not batch:
                break
            for r in batch:
                if int(r[0]) not in seen:
                    rows.append(r)
                    seen.add(int(r[0]))
            nxt = int(batch[-1][0]) + step
            if nxt <= since or len(batch) < 2:
                break
            since = nxt
            time.sleep(self.exchange.rateLimit / 1000)
        if not rows:
            raise RuntimeError('Historical mark-price candles unavailable')
        df = pd.DataFrame(rows, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df.index = pd.to_datetime(df.pop('timestamp'), unit='ms', utc=True)
        df = df.sort_index()
        df = df[~df.index.duplicated(keep='last')]
        validate_ohlcv(df, timeframe)
        gaps = check_gaps(df, timeframe)
        if gaps:
            raise RuntimeError(f'OHLCV gaps detected ({len(gaps)}); refusing to silently fill')
        return df.tail(limit)

    def fetch_mark_price(self, symbol):
        if not self.exchange.has.get('fetchTicker'):
            raise RuntimeError('Ticker/mark price unsupported')
        t = self.exchange.fetch_ticker(symbol)
        info = t.get('info', {})
        v = info.get('markPrice') or t.get('mark')
        if v is None:
            raise RuntimeError('Exchange did not return mark price')
        return float(v)


# ======================================================================
# strategy/indicators.py
# ======================================================================
def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def atr(df, n=14):
    p = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - p).abs(), (df.low - p).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def adx(df, n=14):
    up = df.high.diff()
    dn = -df.low.diff()
    plus = up.where((up > dn) & (up > 0), 0.)
    minus = dn.where((dn > up) & (dn > 0), 0.)
    a = atr(df, n).replace(0, np.nan)
    p = 100 * plus.ewm(alpha=1 / n, adjust=False).mean() / a
    m = 100 * minus.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (p - m).abs() / (p + m).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), p, m


def efficiency_ratio(s, n=20):
    return (s - s.shift(n)).abs() / (s.diff().abs().rolling(n).sum().replace(0, np.nan))


def zscore(s, n=30):
    mu = s.rolling(n).mean()
    sd = s.rolling(n).std(ddof=0).replace(0, np.nan)
    return (s - mu) / sd


def ewmac(s, fast=16, slow=64):
    # Volatility-normalized difference of fast/slow EWMA (Carver).
    vol = s.pct_change().rolling(64).std() * np.sqrt(24)
    return (ema(s, fast) - ema(s, slow)) / (s * vol.replace(0, np.nan))


def rolling_vol(s, n=48, bars_per_year=24 * 365):
    return s.pct_change().rolling(n).std() * np.sqrt(bars_per_year)


def half_life_ou(s, window=72):
    """Causal Ornstein-Uhlenbeck half-life in bars on the trailing window (Chan).
    Fits dP_t = alpha + beta * P_{t-1} + eps_t; half_life = -ln(2) / beta if beta < 0 else inf.
    """
    if len(s) < window + 1:
        return np.inf
    sub = s.iloc[-(window + 1):].astype(float).to_numpy()
    if not np.isfinite(sub).all():
        return np.inf
    lag = sub[:-1]
    delta = np.diff(sub)
    var_lag = np.var(lag)
    if var_lag <= 1e-18:
        return np.inf
    cov = np.mean((lag - np.mean(lag)) * (delta - np.mean(delta)))
    beta = cov / var_lag
    if beta >= -1e-9:
        return np.inf
    return float(-np.log(2.0) / beta)


# ======================================================================
# strategy/regime.py
# ======================================================================
@dataclass
class Regime:
    label:str; direction:int; adx:float; atr_pct:float; annual_vol:float; efficiency:float; size_multiplier:float
class RegimeDetector:
    def detect(self,df):
        if len(df)<100: raise ValueError('Insufficient 4H regime history')
        c=df.close; e20=ema(c,20); e50=ema(c,50); ax,_,_=adx(df); av=atr(df); er=efficiency_ratio(c,20); vol=rolling_vol(c,42,6*24*365)
        vals=[e20.iloc[-1],e50.iloc[-1],ax.iloc[-1],av.iloc[-1],er.iloc[-1]]
        if any(v!=v for v in vals): raise ValueError('Regime indicators not ready')
        direction=1 if c.iloc[-1]>e20.iloc[-1]>e50.iloc[-1] and e20.iloc[-1]>e20.iloc[-4] else (-1 if c.iloc[-1]<e20.iloc[-1]<e50.iloc[-1] and e20.iloc[-1]<e20.iloc[-4] else 0)
        adxv=float(ax.iloc[-1]); atrpct=float(av.iloc[-1]/c.iloc[-1]); annual=float(vol.iloc[-1]) if vol.iloc[-1]==vol.iloc[-1] else 0.; efficiency=float(er.iloc[-1])
        if annual>1.25 or atrpct>.045: label='HIGH_VOLATILITY'
        elif direction and adxv>=20 and efficiency>=.22: label='UPTREND' if direction>0 else 'DOWNTREND'
        elif adxv<18 and efficiency<.30: label='SIDEWAYS'
        elif annual<.15: label='LOW_VOLATILITY'
        else: label='UNCERTAIN'
        mult={'UPTREND':1.,'DOWNTREND':1.,'SIDEWAYS':.55,'HIGH_VOLATILITY':.35,'LOW_VOLATILITY':.65,'UNCERTAIN':0.}[label]
        return Regime(label,direction,adxv,atrpct,annual,efficiency,mult)


# ======================================================================
# strategy/signals.py
# ======================================================================
class SignalEngine:
    """Multi-model forecasts with trailing-only scaling to a common [-20,20] forecast scale."""

    def __init__(self, entry_threshold=.28):
        self.entry_threshold = float(entry_threshold)

    def _clip(self, x):
        return float(np.clip(x, -20, 20))

    def generate(self, df1h, df4h, regime):
        if len(df1h) < 250:
            raise ValueError('Insufficient 1H history; 250 bars required for trailing forecast calibration')
        c = df1h.close
        price = float(c.iloc[-1])
        a = atr(df1h)
        ax, dp, dm = adx(df1h)
        rv = rsi(c)
        av = float(a.iloc[-1])
        rsi_v = float(rv.iloc[-1])
        adx_v = float(ax.iloc[-1])
        if not np.isfinite([price, av, rsi_v, adx_v]).all() or av <= 0:
            raise ValueError('Invalid signal indicators')

        # Trend forecast: EWMAC & EMA slope normalized by recent volatility, scaled/clipped to [-20, 20].
        efast = ema(c, 20)
        eslow = ema(c, 50)
        ema_slope_series = ((efast - eslow) / c) / (c.pct_change().rolling(48).std() * np.sqrt(24)).replace(0, np.nan)
        trend_raw_series = .5 * ema_slope_series + .5 * ewmac(c, 16, 64)
        trend_raw = float(trend_raw_series.iloc[-1])
        trend_abs = float(trend_raw_series.abs().rolling(720, min_periods=100).mean().iloc[-1])
        trend = self._clip(trend_raw * 10 / max(trend_abs, 1e-6))

        # 12/48 bar normalized momentum; forecast scaling uses trailing history only.
        mom1 = float(c.iloc[-1] / c.iloc[-13] - 1)
        mom4 = float(df4h.close.iloc[-1] / df4h.close.iloc[-4] - 1)
        mom_raw_series = (c / c.shift(12) - 1) / (c.pct_change().rolling(48).std() * np.sqrt(12)).replace(0, np.nan)
        mom_raw = float(mom_raw_series.iloc[-1])
        mom_abs = float(mom_raw_series.abs().rolling(720, min_periods=100).mean().iloc[-1])
        momentum = self._clip(mom_raw * 10 / max(mom_abs, 1e-6))

        mom4_std = df4h.close.pct_change().rolling(30).std().iloc[-1]
        mom4_scale = max(float(mom4_std) * 2 if np.isfinite(mom4_std) else 0., 1e-5)
        mtf = self._clip((mom4 / mom4_scale) * 4)

        # Structure and volume confirmation.
        hh = float(df1h.high.iloc[-1]) >= float(df1h.high.iloc[-21:-1].max())
        ll = float(df1h.low.iloc[-1]) <= float(df1h.low.iloc[-21:-1].min())
        prev_high = float(df1h.high.iloc[-21:-1].max())
        prev_low = float(df1h.low.iloc[-21:-1].min())
        hl = float(df1h.low.iloc[-1]) > prev_low
        lh = float(df1h.high.iloc[-1]) < prev_high
        structure = 6.0 if hh and hl else (-6.0 if ll and lh else (2.0 if hh else (-2.0 if ll else 0.)))
        mom_prev_series = (c.shift(1) / c.shift(13) - 1) / (c.pct_change().rolling(48).std().shift(1) * np.sqrt(12)).replace(0, np.nan)
        accel = float(mom_raw_series.iloc[-1] - mom_prev_series.iloc[-1]) if np.isfinite(mom_prev_series.iloc[-1]) else 0.
        acceleration = self._clip(accel * 3)
        vmean = float(df1h.volume.rolling(20).mean().shift(1).iloc[-1])
        vratio = float(df1h.volume.iloc[-1] / vmean) if vmean > 0 else 1.
        volume_confirm = float(np.clip((vratio - 1) * 5, -3, 3))
        trend_forecast = self._clip(.30 * trend + .22 * momentum + .18 * mtf + .12 * structure + .08 * acceleration + .10 * volume_confirm)

        # Mean reversion forecast: only active in sideways regime; checks OU half-life & Bollinger/RSI turn.
        z = float(zscore(c, 30).iloc[-1])
        bb_mid = float(c.rolling(30).mean().iloc[-1])
        bb_std = float(c.rolling(30).std(ddof=0).iloc[-1])
        bb_lower = bb_mid - 2 * bb_std
        bb_upper = bb_mid + 2 * bb_std
        rsi_series = rv
        mr_series = -zscore(c, 30) * 5 + (rsi_series - 50) * -.12 + np.sign(rsi_series - rsi_series.shift(1)) * 1.5
        mr_raw = float(mr_series.iloc[-1])
        mr_abs = float(mr_series.abs().rolling(720, min_periods=100).mean().iloc[-1])
        meanrev = self._clip(mr_raw * 10 / max(mr_abs, 1e-6))
        ou_hl = half_life_ou(c, window=72)

        # Entry extension penalty and ADX/DI alignment.
        extension = abs(price - float(efast.iloc[-1])) / av
        di_direction = 1 if float(dp.iloc[-1]) > float(dm.iloc[-1]) else -1

        if regime.label == 'SIDEWAYS':
            forecast = meanrev
            strategy = 'MEAN_REVERSION'
            mr_ok = (price < bb_lower and rsi_v > float(rv.iloc[-2])) or (price > bb_upper and rsi_v < float(rv.iloc[-2]))
            ou_stationary = np.isfinite(ou_hl) and 1.0 <= ou_hl <= 72.0
            entry_quality = (.8 if mr_ok else .1) * (1.0 if ou_stationary else 0.5)
            if not mr_ok:
                forecast *= .25
            if not ou_stationary:
                forecast *= .5
        elif regime.label in ('UPTREND', 'DOWNTREND'):
            forecast = trend_forecast
            strategy = 'TREND_MOMENTUM'
            extension_quality = float(np.clip(1 - max(0., extension - 1.) / 3., 0., 1.))
            volume_quality = float(np.clip(vratio / 1.5, 0., 1.))
            alignment_quality = 1. if np.sign(mom4) == regime.direction else 0.
            adx_quality = float(np.clip((adx_v - 15.) / 25., 0., 1.))
            entry_quality = .30 * extension_quality + .20 * volume_quality + .30 * alignment_quality + .20 * adx_quality
            if np.sign(forecast) != regime.direction:
                forecast *= .25
            if di_direction != regime.direction:
                forecast *= .65
            if extension > 2.5:
                forecast *= max(.15, 1 - (extension - 2.5) * .25)
            if np.sign(mom4) != regime.direction:
                forecast *= .5
            forecast *= .5 + .5 * entry_quality
        else:
            forecast = 0.
            strategy = 'NO_TRADE'
            entry_quality = 0.

        score = float(np.clip(forecast / 20, -1, 1))
        side = 'LONG' if score >= self.entry_threshold else ('SHORT' if score <= -self.entry_threshold else 'NO_TRADE')
        if regime.label in ('HIGH_VOLATILITY', 'UNCERTAIN'):
            side = 'NO_TRADE'

        return {
            'side': side,
            'score': score,
            'forecast': float(forecast),
            'trend_strength': float(abs(trend_forecast) / 20),
            'entry_quality': float(entry_quality),
            'atr': av,
            'strategy': strategy,
            'rsi': rsi_v,
            'adx': adx_v,
            'momentum_1h': mom1,
            'momentum_4h': mom4,
            'momentum_acceleration': acceleration,
            'trend_forecast': trend_forecast,
            'mean_reversion_forecast': meanrev,
            'zscore': z,
            'ou_half_life': float(ou_hl) if np.isfinite(ou_hl) else None,
            'volume_ratio': vratio,
            'extension_atr': extension,
            'reason': f'{strategy}; regime={regime.label}; forecast={forecast:.2f}; 1h/4h momentum={mom1:.3%}/{mom4:.3%}',
        }


# ======================================================================
# risk/manager.py
# ======================================================================
class RiskManager:
    def __init__(self, settings):
        self.s = settings

    def correlation_matrix(self, returns, window=168):
        r = returns.tail(window).dropna(how='all')
        if len(r) < max(48, len(r.columns) * 10):
            return None
        c = r.corr().replace([np.inf, -np.inf], np.nan)
        return c

    def portfolio_risk(self, positions, equity, returns=None):
        if not positions or equity <= 0:
            return 0., 0., {}
        risks = {k: abs(float(p['entry_price']) - float(p['stop'])) * float(p['qty']) / equity for k, p in positions.items()}
        corr = self.correlation_matrix(returns) if returns is not None else None
        standalone = sum(risks.values())
        # Conservative common-factor aggregation: full correlation when matrix unavailable, observed positive corr otherwise.
        if corr is None:
            aggregate = standalone
        else:
            names = list(risks)
            vec = np.array([risks[n] for n in names])
            cm = np.eye(len(names))
            for i, a in enumerate(names):
                for j, b in enumerate(names):
                    if i != j:
                        cm[i, j] = max(0., float(corr.loc[a, b])) if a in corr.index and b in corr.columns else 1.
            aggregate = float(np.sqrt(max(0., vec @ cm @ vec)))
        gross = sum(float(p['notional']) for p in positions.values()) / equity
        return aggregate, gross, risks

    def funding_risk_ok(self, side, funding_rate):
        """Reject entries when current funding rate severely penalizes the intended side."""
        if funding_rate is None or not np.isfinite(funding_rate):
            return True
        if side == 'LONG' and funding_rate > self.s.max_adverse_funding_rate:
            return False
        if side == 'SHORT' and funding_rate < -self.s.max_adverse_funding_rate:
            return False
        return True

    def guardrails(self, equity, daily_start, peak, consecutive_losses, open_count, open_risk, gross_leverage=0., protection_reason=None):
        if equity <= 0:
            return False, 'equity_nonpositive'
        if daily_start > 0 and equity / daily_start - 1 <= -self.s.daily_loss_limit:
            return False, 'daily_loss_limit'
        if peak > 0 and equity / peak - 1 <= -self.s.max_drawdown:
            return False, 'max_drawdown'
        if consecutive_losses >= self.s.max_consecutive_losses:
            return False, 'consecutive_loss_limit'
        if open_count >= self.s.max_positions:
            return False, 'max_positions'
        if open_risk >= self.s.max_open_risk:
            return False, 'max_open_risk'
        if gross_leverage >= self.s.max_gross_leverage:
            return False, 'gross_leverage_limit'
        if protection_reason:
            return False, protection_reason
        return True, 'ok'

    def position_notional(self, equity, price, atr, regime_multiplier, open_risk=0., annual_vol=None, gross_leverage=0., free_cash=None):
        stop_dist = self.s.atr_sl_mult * atr
        if min(equity, price, atr, stop_dist) <= 0 or regime_multiplier <= 0:
            return 0.
        risk_budget = equity * self.s.risk_per_trade * regime_multiplier
        # Carver-style volatility targeting: scale risk down when annualized vol exceeds target.
        if annual_vol is not None and np.isfinite(annual_vol) and annual_vol > 0:
            risk_budget *= min(self.s.max_vol_scale, self.s.target_annual_vol / annual_vol)
        qty = risk_budget / stop_dist
        notion = qty * price
        # Fix: open_risk is a fraction of equity, so remaining open risk budget in USDT is equity * (max_open_risk - open_risk).
        remain_risk_usdt = max(0., equity * (self.s.max_open_risk - open_risk))
        gross_remaining = max(0., equity * (self.s.max_gross_leverage - gross_leverage))
        # Liquidation safety: ensure stop distance + MMR + buffer fits within 1/max_leverage.
        stop_pct = stop_dist / price
        max_safe_lev = 1.0 / max(stop_pct + self.s.maintenance_margin_rate + self.s.liquidation_safety_buffer, 1e-4)
        effective_lev = min(self.s.max_leverage, max_safe_lev)
        notion = min(
            notion,
            equity * effective_lev,
            gross_remaining,
            remain_risk_usdt * price / stop_dist,
            equity * self.s.max_symbol_risk * price / stop_dist,
        )
        if free_cash is not None:
            # Ensure free cash covers initial margin + taker entry fee buffer.
            max_from_cash = max(0., free_cash) / (1.0 / max(self.s.max_leverage, 1.0) + self.s.taker_fee)
            notion = min(notion, max_from_cash)
        return max(0., notion)


class Protections:
    """Freqtrade-inspired StoplossGuard, MaxDrawdown, LowProfitPairs, CooldownPeriod."""

    def __init__(self, s):
        self.s = s

    def check(self, symbol, closed_trades, now, equity_curve, side=None):
        now = pd.Timestamp(now)
        recent = [t for t in closed_trades if pd.Timestamp(t['exit_time']) >= now - pd.Timedelta(hours=self.s.stoploss_guard_hours)]
        if self.s.stoploss_guard_per_side and side in ('LONG', 'SHORT'):
            recent = [t for t in recent if t.get('side') == side]
        stops = [t for t in recent if t.get('reason') in ('STOP', 'TRAIL', 'STOP_OR_TRAIL', 'LIQUIDATION')]
        if len(stops) >= self.s.stoploss_guard_trades:
            return 'stoploss_guard'
        pair = [t for t in closed_trades if t.get('symbol') == symbol][-self.s.low_profit_window:]
        if len(pair) >= self.s.low_profit_window and sum(float(t['net_pnl']) for t in pair) < self.s.low_profit_threshold * max(1., sum(float(t.get('entry_notional', 0)) for t in pair)):
            return 'low_profit_pair'
        if any(t.get('symbol') == symbol and pd.Timestamp(t['exit_time']) >= now - pd.Timedelta(hours=self.s.cooldown_hours) for t in closed_trades):
            return 'cooldown_period'
        if len(equity_curve) > 10:
            vals = [x.get('equity') if isinstance(x, dict) else x for x in equity_curve[-500:]]
            e = pd.Series(vals, dtype=float).dropna()
            dd = (e / e.cummax() - 1).min() if len(e) else 0.
            if dd <= -self.s.max_drawdown:
                return 'max_drawdown'
        return None


# ======================================================================
# execution/simulator.py
# ======================================================================
# Configurable conservative exchange maintenance margin tier brackets: (notional_cap_usdt, mmr, cum_maint_amount)
EXCHANGE_MMR_TIERS = {
    'binanceusdm': (
        (50_000.0, 0.004, 0.0),
        (250_000.0, 0.005, 50.0),
        (1_000_000.0, 0.010, 1_300.0),
        (5_000_000.0, 0.025, 16_300.0),
    ),
    'bybit': (
        (200_000.0, 0.005, 0.0),
        (1_000_000.0, 0.010, 1_000.0),
        (2_000_000.0, 0.020, 11_000.0),
    ),
    'okx': (
        (100_000.0, 0.004, 0.0),
        (500_000.0, 0.008, 400.0),
        (2_000_000.0, 0.015, 3_900.0),
    ),
}


@dataclass
class Position:
    symbol: str
    side: str
    entry_time: str
    entry_price: float
    qty: float
    notional: float
    leverage: float
    stop: float
    target: float
    trail: float
    atr_entry: float
    strategy: str
    score: float
    entry_fee: float
    funding_paid: float = 0.
    high_water: float = 0.
    low_water: float = 0.
    bars_held: int = 0
    last_funding_time: str = ''
    margin: float = 0.
    status: str = 'OPEN'
    trade_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    entry_slippage_cost: float = 0.

    def __post_init__(self):
        if not self.high_water:
            self.high_water = self.entry_price
        if not self.low_water:
            self.low_water = self.entry_price
        if not self.margin:
            self.margin = self.notional / max(self.leverage, 1.)


class ExecutionSimulator:
    def __init__(self, s):
        self.s = s

    def slip(self, p, side, entry):
        adverse = (side == 'LONG' and entry) or (side == 'SHORT' and not entry)
        return p * (1 + self.s.slippage if adverse else 1 - self.s.slippage)

    def fee_rate(self, liquidity='taker'):
        if liquidity == 'maker':
            return self.s.maker_fee
        if liquidity == 'taker':
            return self.s.taker_fee
        raise ValueError('liquidity must be maker or taker')

    def initial_margin(self, notional, leverage=None):
        lev = min(self.s.max_leverage, max(1.0, leverage or self.s.max_leverage))
        return float(notional) / lev

    def maintenance_margin_tier(self, notional, exchange_id=None):
        ex = (exchange_id or self.s.exchange_id).lower()
        tiers = EXCHANGE_MMR_TIERS.get(ex)
        if not tiers:
            return self.s.maintenance_margin_rate, 0.0
        for cap, mmr, cum in tiers:
            if notional <= cap:
                return max(mmr, self.s.maintenance_margin_rate), cum
        cap, mmr, cum = tiers[-1]
        return max(mmr, self.s.maintenance_margin_rate), cum

    def maintenance_margin(self, notional, exchange_id=None):
        mmr, cum = self.maintenance_margin_tier(notional, exchange_id)
        return max(0.0, float(notional) * mmr - cum)

    def open(self, symbol, side, bar, notional, atr, signal, leverage=None, entry_time=None, liquidity='taker'):
        reference = float(bar.close)
        px = self.slip(reference, side, True)
        qty = notional / px
        lev = min(self.s.max_leverage, leverage or self.s.max_leverage)
        entry_slip = abs(px - reference) * qty
        if side == 'LONG':
            stop = px - self.s.atr_sl_mult * atr
            target = px + self.s.atr_tp_mult * atr
            trail = px - self.s.atr_trail_mult * atr
        else:
            stop = px + self.s.atr_sl_mult * atr
            target = px - self.s.atr_tp_mult * atr
            trail = px + self.s.atr_trail_mult * atr
        return Position(
            symbol,
            side,
            str(entry_time if entry_time is not None else bar.name),
            px,
            qty,
            notional,
            lev,
            stop,
            target,
            trail,
            atr,
            signal['strategy'],
            signal['score'],
            notional * self.fee_rate(liquidity),
            margin=notional / lev,
            entry_slippage_cost=entry_slip,
        )

    def apply_funding(self, pos, funding_df, until, mark_fallback=None):
        if funding_df is None or funding_df.empty:
            return 0.
        start = pd.Timestamp(pos.last_funding_time) if pos.last_funding_time else pd.Timestamp(pos.entry_time)
        events = funding_df.loc[(funding_df.index > start) & (funding_df.index <= pd.Timestamp(until))]
        delta = 0.
        for ts, row in events.iterrows():
            mark = float(row.get('mark_price', 0) or 0)
            if mark <= 0 and isinstance(mark_fallback, pd.DataFrame):
                known = mark_fallback.loc[mark_fallback.index + pd.Timedelta(hours=1) <= ts]
                if not known.empty:
                    mark = float(known.iloc[-1].close)
            elif mark <= 0 and mark_fallback is not None and not isinstance(mark_fallback, pd.DataFrame):
                mark = float(mark_fallback)
            if mark <= 0:
                raise RuntimeError(f'Missing mark price for funding settlement {ts}; funding not fabricated')
            rate = float(row['rate'])
            signed = 1. if pos.side == 'LONG' else -1.
            cost = pos.qty * mark * rate * signed
            pos.funding_paid += cost
            delta += cost
            pos.last_funding_time = str(ts)
        return delta

    def liquidation_price(self, pos):
        """Isolated-margin liquidation price incorporating tiered MMR and accumulated funding/entry fees."""
        mmr, cum = self.maintenance_margin_tier(pos.notional)
        effective_margin = pos.margin - pos.funding_paid - pos.entry_fee
        if pos.side == 'LONG':
            # (effective_margin + cum + qty * (liq - entry)) = liq * qty * mmr
            denom = pos.qty * (1.0 - mmr)
            liq = (pos.qty * pos.entry_price - effective_margin - cum) / max(denom, 1e-12)
            return max(0.0, float(liq))
        else:
            # (effective_margin + cum + qty * (entry - liq)) = liq * qty * mmr
            denom = pos.qty * (1.0 + mmr)
            liq = (pos.qty * pos.entry_price + effective_margin + cum) / max(denom, 1e-12)
            return float(liq)

    def partial_close(self, pos, bar, fraction, reason='PARTIAL_EXIT', liquidity='taker'):
        if not 0 < fraction < 1:
            raise ValueError('fraction must be between 0 and 1')
        qty = pos.qty * fraction
        raw = float(bar.close)
        fill = self.slip(raw, pos.side, False)
        exit_slip = abs(fill - raw) * qty
        entry_fee = pos.entry_fee * fraction
        funding = pos.funding_paid * fraction
        entry_slip = pos.entry_slippage_cost * fraction
        gross = (fill - pos.entry_price) * qty if pos.side == 'LONG' else (pos.entry_price - fill) * qty
        exit_fee = qty * fill * self.fee_rate(liquidity)
        net = gross - entry_fee - exit_fee - funding
        pos.qty -= qty
        pos.notional = pos.qty * pos.entry_price
        pos.entry_fee -= entry_fee
        pos.funding_paid -= funding
        pos.entry_slippage_cost -= entry_slip
        pos.margin = pos.notional / max(pos.leverage, 1.)
        pos.status = 'PARTIALLY_CLOSED'
        rec = {
            'trade_id': pos.trade_id,
            'symbol': pos.symbol,
            'side': pos.side,
            'strategy': pos.strategy,
            'entry_time': pos.entry_time,
            'exit_time': str(bar.name),
            'entry_price': pos.entry_price,
            'exit_price': fill,
            'qty': qty,
            'entry_notional': qty * pos.entry_price,
            'stop': pos.stop,
            'target': pos.target,
            'leverage': pos.leverage,
            'initial_margin': (qty * pos.entry_price) / max(pos.leverage, 1.),
            'maintenance_margin': self.maintenance_margin(qty * pos.entry_price),
            'gross_pnl': gross,
            'fees': entry_fee + exit_fee,
            'funding': funding,
            'slippage': entry_slip + exit_slip,
            'net_pnl': net,
            'reason': reason,
            'status': 'PARTIALLY_CLOSED',
            'bars_held': pos.bars_held,
        }
        return rec, pos

    def evaluate(self, pos, bar, atr_now, mark_bar=None, funding_df=None, mark_history=None, exit_liquidity='taker'):
        pos.bars_held += 1
        hi = float(bar.high)
        lo = float(bar.low)
        close = float(bar.close)
        markbar = mark_bar if mark_bar is not None else bar
        mhi = float(markbar.high)
        mlo = float(markbar.low)
        self.apply_funding(pos, funding_df, bar.name, mark_fallback=mark_history)
        liq = self.liquidation_price(pos)
        reason = None
        raw = None
        if pos.side == 'LONG' and mlo <= liq:
            reason = 'LIQUIDATION'
            raw = min(liq, float(markbar.open))
        elif pos.side == 'SHORT' and mhi >= liq:
            reason = 'LIQUIDATION'
            raw = max(liq, float(markbar.open))
        else:
            active_stop = max(pos.stop, pos.trail) if pos.side == 'LONG' else min(pos.stop, pos.trail)
            sl = lo <= active_stop if pos.side == 'LONG' else hi >= active_stop
            tp = hi >= pos.target if pos.side == 'LONG' else lo <= pos.target
            if sl:
                reason = 'STOP_OR_TRAIL'
                raw = min(active_stop, float(bar.open)) if pos.side == 'LONG' else max(active_stop, float(bar.open))
            elif tp:
                reason = 'TAKE_PROFIT'
                raw = max(pos.target, float(bar.open)) if pos.side == 'LONG' else min(pos.target, float(bar.open))
            elif pos.bars_held >= self.s.max_holding_bars:
                reason = 'TIME_EXIT'
                raw = close
        if reason is None:
            if pos.side == 'LONG':
                pos.high_water = max(pos.high_water, hi)
                pos.trail = max(pos.trail, pos.high_water - self.s.atr_trail_mult * atr_now)
            else:
                pos.low_water = min(pos.low_water, lo)
                pos.trail = min(pos.trail, pos.low_water + self.s.atr_trail_mult * atr_now)
            return None, pos
        fill = self.slip(raw, pos.side, False)
        exit_slippage = abs(fill - raw) * pos.qty
        fee = pos.qty * fill * (self.s.liquidation_fee if reason == 'LIQUIDATION' else self.fee_rate(exit_liquidity))
        gross = (fill - pos.entry_price) * pos.qty if pos.side == 'LONG' else (pos.entry_price - fill) * pos.qty
        net = gross - pos.entry_fee - fee - pos.funding_paid
        if reason == 'LIQUIDATION':
            # Isolated margin caps total loss at allocated margin (plus liquidation fee semantics).
            net = max(net, -pos.margin)
        rec = {
            'trade_id': pos.trade_id,
            'symbol': pos.symbol,
            'side': pos.side,
            'strategy': pos.strategy,
            'score': pos.score,
            'entry_time': pos.entry_time,
            'exit_time': str(bar.name),
            'entry_price': pos.entry_price,
            'exit_price': fill,
            'qty': pos.qty,
            'entry_notional': pos.notional,
            'leverage': pos.leverage,
            'stop': pos.stop,
            'target': pos.target,
            'atr_entry': pos.atr_entry,
            'gross_pnl': gross,
            'fees': pos.entry_fee + fee,
            'funding': pos.funding_paid,
            'slippage': pos.entry_slippage_cost + exit_slippage,
            'net_pnl': net,
            'reason': reason,
            'bars_held': pos.bars_held,
            'liquidation_price': liq,
            'initial_margin': pos.margin,
            'maintenance_margin': self.maintenance_margin(pos.notional),
            'margin': pos.margin,
            'status': 'LIQUIDATED' if reason == 'LIQUIDATION' else 'CLOSED',
        }
        return rec, pos


# ======================================================================
# storage/state.py
# ======================================================================
@dataclass
class PaperState:
    cash:float;equity:float;peak_equity:float;daily_start_equity:float;current_day:str
    consecutive_losses:int=0;positions:dict[str,dict[str,Any]]=field(default_factory=dict);closed_trades:list[dict[str,Any]]=field(default_factory=list)
    alert_ids:list[str]=field(default_factory=list);last_processed_bar:dict[str,str]=field(default_factory=dict);equity_curve:list[dict[str,Any]]=field(default_factory=list)
    schema_version:int=2
class StateStore:
    def __init__(self,path,capital):self.path=Path(path);self.capital=capital;self.path.parent.mkdir(parents=True,exist_ok=True)
    def load(self):
        if not self.path.exists():
            today=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).date().isoformat()
            return PaperState(self.capital,self.capital,self.capital,self.capital,today)
        raw=json.loads(self.path.read_text());allowed=PaperState.__dataclass_fields__;raw={k:v for k,v in raw.items() if k in allowed}
        for k,v in {'positions':{},'closed_trades':[],'alert_ids':[],'last_processed_bar':{},'equity_curve':[],'consecutive_losses':0,'schema_version':1}.items():raw.setdefault(k,v)
        # Migrate positions written by the earlier prototype (which had no explicit leverage/margin fields).
        for pos in raw.get('positions',{}).values():
            pos.setdefault('leverage',1.0);pos.setdefault('margin',float(pos.get('notional',0)));pos.setdefault('status','OPEN');pos.setdefault('last_funding_time','')
        raw['schema_version']=2
        return PaperState(**raw)
    def save(self,state):
        state.alert_ids=state.alert_ids[-2000:];state.closed_trades=state.closed_trades[-10000:];state.equity_curve=state.equity_curve[-20000:]
        tmp=self.path.with_suffix(self.path.suffix+'.tmp');tmp.write_text(json.dumps(asdict(state),indent=2,default=str));os.replace(tmp,self.path)


# ======================================================================
# notifications/telegram.py
# ======================================================================
class Telegram:
    def __init__(self,token,chat_id,dry_run=False):self.token=token;self.chat_id=chat_id;self.dry_run=dry_run
    def send(self,message,key,state):
        if key in state.alert_ids:return False
        if self.dry_run or not self.token or not self.chat_id:
            print('[TELEGRAM DRY]',message);state.alert_ids.append(key);return True
        r=requests.post(f'https://api.telegram.org/bot{self.token}/sendMessage',json={'chat_id':self.chat_id,'text':message,'disable_web_page_preview':True},timeout=15);r.raise_for_status()
        data=r.json()
        if not data.get('ok'):raise RuntimeError(f'Telegram API error: {data}')
        state.alert_ids.append(key);return True


# ======================================================================
# validation/cv.py
# ======================================================================
def triple_barrier(close, volatility, pt=2., sl=2., max_holding=24):
    """Event labels using close-only barriers; returns event table with first-touch time and label."""
    c = close.astype(float)
    v = volatility.reindex(c.index)
    rows = []
    for i, t in enumerate(c.index[:-1]):
        sigma = float(v.iloc[i]) if pd.notna(v.iloc[i]) else np.nan
        if not np.isfinite(sigma) or sigma <= 0:
            continue
        upper = c.iloc[i] * (1 + pt * sigma)
        lower = c.iloc[i] * (1 - sl * sigma)
        end = min(i + max_holding, len(c) - 1)
        label = 0
        exit_i = end
        for j in range(i + 1, end + 1):
            if c.iloc[j] >= upper:
                label = 1
                exit_i = j
                break
            if c.iloc[j] <= lower:
                label = -1
                exit_i = j
                break
        rows.append({'t0': t, 't1': c.index[exit_i], 'label': label, 'return': float(c.iloc[exit_i] / c.iloc[i] - 1)})
    return pd.DataFrame(rows).set_index('t0') if rows else pd.DataFrame(columns=['t1', 'label', 'return'])


class PurgedKFold:
    def __init__(self, n_splits=5, embargo_pct=.01):
        if n_splits < 2 or not 0 <= embargo_pct < .5:
            raise ValueError('Invalid CV settings')
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def split(self, X, events):
        n = len(X)
        idx = np.arange(n)
        folds = np.array_split(idx, self.n_splits)
        times = pd.Index(X.index)
        end = events['t1'].reindex(times)
        embargo = max(1, int(n * self.embargo_pct))
        for test in folds:
            if not len(test):
                continue
            lo, hi = test[0], test[-1]
            test_start = times[lo]
            test_end = times[hi]
            train = np.setdiff1d(idx, test)
            keep = []
            for k in train:
                t0 = times[k]
                t1 = end.iloc[k] if pd.notna(end.iloc[k]) else t0
                if not (t0 <= test_end and t1 >= test_start):
                    keep.append(k)
            keep = [k for k in keep if not (hi < k <= min(n - 1, hi + embargo))]
            yield np.asarray(keep, dtype=int), test


class CombinatorialPurgedCV:
    def __init__(self, n_splits=8, n_test_splits=2, embargo_pct=.01):
        if n_test_splits >= n_splits:
            raise ValueError('n_test_splits must be smaller than n_splits')
        self.n_splits = n_splits
        self.n_test_splits = n_test_splits
        self.embargo_pct = embargo_pct

    def split(self, X, events):
        n = len(X)
        idx = np.arange(n)
        folds = np.array_split(idx, self.n_splits)
        times = pd.Index(X.index)
        ends = events['t1'].reindex(times)
        emb = max(1, int(n * self.embargo_pct))
        for combo in combinations(range(self.n_splits), self.n_test_splits):
            test = np.concatenate([folds[k] for k in combo])
            test = np.sort(test)
            keep = []
            for k in np.setdiff1d(idx, test):
                t0 = times[k]
                t1 = ends.iloc[k] if pd.notna(ends.iloc[k]) else t0
                overlaps = any((t0 <= times[j[-1]] and t1 >= times[j[0]]) for j in [folds[x] for x in combo])
                embargoed = any(j[-1] < k <= min(n - 1, j[-1] + emb) for j in [folds[x] for x in combo])
                if not overlaps and not embargoed:
                    keep.append(k)
            yield np.asarray(keep, dtype=int), test

    def path_test_indices(self, n_samples):
        """Build phi=N-1 round-robin CPCV paths for N even and k=2 test folds."""
        if self.n_test_splits != 2 or self.n_splits % 2:
            raise ValueError('Path assembly currently supports even N with two test folds')
        folds = np.array_split(np.arange(n_samples), self.n_splits)
        players = list(range(self.n_splits))
        paths = []
        for _ in range(self.n_splits - 1):
            pairs = [(players[i], players[self.n_splits - 1 - i]) for i in range(self.n_splits // 2)]
            idx = np.concatenate([np.concatenate([folds[a], folds[b]]) for a, b in pairs])
            paths.append(np.sort(idx))
            players = [players[0]] + [players[-1]] + players[1:-1]
        return paths


def cscv_pbo(returns_by_trial, n_splits=8):
    """CSCV/PBO estimate (Bailey et al.). Rows are time, columns are candidate configurations/trials."""
    r = pd.DataFrame(returns_by_trial).dropna()
    if len(r) < n_splits * 5 or r.shape[1] < 2 or n_splits % 2:
        return {'status': 'NOT COMPUTED', 'reason': 'insufficient rows/trials or odd split count'}
    blocks = np.array_split(np.arange(len(r)), n_splits)
    half = n_splits // 2
    logits = []
    total = 0
    for ins in combinations(range(n_splits), half):
        oos = tuple(i for i in range(n_splits) if i not in ins)
        tr = r.iloc[np.concatenate([blocks[i] for i in ins])]
        te = r.iloc[np.concatenate([blocks[i] for i in oos])]
        sharpes = tr.mean() / tr.std(ddof=1).replace(0, np.nan)
        sharpes = sharpes.dropna()
        if len(sharpes) < 2:
            continue
        selected = sharpes.idxmax()
        oos_perf = te.mean() / te.std(ddof=1).replace(0, np.nan)
        ranks = oos_perf.rank(pct=True, method='average')
        rank = float(ranks.get(selected, np.nan))
        if np.isfinite(rank):
            logits.append(np.log((rank + 1e-6) / (1 - rank + 1e-6)))
            total += 1
    if not logits:
        return {'status': 'NOT COMPUTED', 'reason': 'no valid CSCV combinations'}
    pbo_val = float(np.mean(np.array(logits) < 0))
    return {
        'status': 'OK',
        'pbo': pbo_val,
        'logit_mean': float(np.mean(logits)),
        'combinations': total,
        'overfit_risk_high': bool(pbo_val >= 0.5),
    }


def deflated_sharpe_ratio(returns, n_trials=1, benchmark_sr=0., periods_per_year=365, trial_sharpes=None, significance_level=0.95):
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) for crypto (365d/yr default)."""
    x = pd.Series(returns).dropna().astype(float)
    n = len(x)
    if n < 30 or x.std(ddof=1) == 0 or n_trials < 1:
        return {'status': 'NOT COMPUTED', 'reason': 'insufficient sample or zero variance'}
    sr_period = float(x.mean() / x.std(ddof=1))
    sr = sr_period * np.sqrt(periods_per_year)
    sk = float(x.skew())
    ku = float(x.kurtosis() + 3)
    nd = NormalDist()
    euler = .5772156649
    if n_trials == 1:
        sr_star = float(benchmark_sr)
        min_btl = None
    else:
        z1 = nd.inv_cdf(1 - 1 / n_trials)
        z2 = nd.inv_cdf(1 - 1 / (n_trials * np.e))
        factor = (1 - euler) * z1 + euler * z2
        if trial_sharpes is not None and len(trial_sharpes) >= 2:
            valid_ts = [float(s) for s in trial_sharpes if s is not None and np.isfinite(s)]
            std_trials = float(np.std(valid_ts, ddof=1)) if len(valid_ts) >= 2 else np.sqrt(periods_per_year / (n - 1))
        else:
            std_trials = np.sqrt(periods_per_year / (n - 1))
        sr_star = float(benchmark_sr + std_trials * factor)
        min_btl = float((factor / sr) ** 2 * periods_per_year) if sr > 0 else None
    benchmark_period = sr_star / np.sqrt(periods_per_year)
    denom = np.sqrt(max(1e-12, 1 - sk * sr_period + ((ku - 1) / 4) * (sr_period ** 2)))
    z = (sr_period - benchmark_period) * np.sqrt(n - 1) / denom
    psr = float(.5 * (1 + math.erf(z / np.sqrt(2))))
    p_value = float(1.0 - psr)
    return {
        'status': 'OK',
        'sharpe_annualized': float(sr),
        'benchmark_deflated_sr': float(sr_star),
        'dsr_probability': psr,
        'p_value': p_value,
        'is_significant': bool(psr >= significance_level),
        'significance_level': float(significance_level),
        'min_backtest_length_obs': min_btl,
        'periods_per_year': int(periods_per_year),
        'n_obs': n,
        'n_trials': int(n_trials),
    }


class WalkForwardCV:
    """Expanding-window chronological validation; purges overlapping labels and a pre-test boundary buffer."""

    def __init__(self, n_splits=5, initial_train_pct=.50, embargo_pct=.01):
        if n_splits < 1 or not 0 < initial_train_pct < .9 or not 0 <= embargo_pct < .5:
            raise ValueError('Invalid walk-forward settings')
        self.n_splits = n_splits
        self.initial_train_pct = initial_train_pct
        self.embargo_pct = embargo_pct

    def split(self, X, events):
        n = len(X)
        initial = max(30, int(n * self.initial_train_pct))
        times = pd.Index(X.index)
        ends = events['t1'].reindex(times)
        emb = max(1, int(n * self.embargo_pct))
        for test in np.array_split(np.arange(initial, n), self.n_splits):
            if not len(test):
                continue
            test_start = int(test[0])
            keep = []
            for k in range(test_start):
                t1 = ends.iloc[k] if pd.notna(ends.iloc[k]) else times[k]
                if t1 < times[test_start] and k < max(0, test_start - emb):
                    keep.append(k)
            if keep:
                yield np.asarray(keep, dtype=int), test


def audit_lookahead(series_fn, df, cutoff_idx):
    """Verify causal output at cutoff_idx does not change when future bars (> cutoff_idx) are perturbed."""
    if cutoff_idx < 0 or cutoff_idx >= len(df) - 1:
        raise ValueError('cutoff_idx must leave at least 1 future bar')
    perturbed = df.copy()
    num_cols = [c for c in perturbed.columns if pd.api.types.is_numeric_dtype(perturbed[c])]
    perturbed.iloc[cutoff_idx + 1:, [perturbed.columns.get_loc(c) for c in num_cols]] *= 5.0
    out_orig = series_fn(df)
    out_pert = series_fn(perturbed)
    v1 = float(out_orig.iloc[cutoff_idx])
    v2 = float(out_pert.iloc[cutoff_idx])
    if np.isnan(v1) and np.isnan(v2):
        return True
    return bool(np.isclose(v1, v2, rtol=1e-12, atol=1e-12))


def check_survivorship_and_bias(symbols, data_dict, common_index):
    """Report static universe selection and multi-symbol alignment coverage."""
    per_sym = {}
    for sym in symbols:
        d1 = data_dict[sym][0]
        per_sym[sym] = {
            'total_1h_bars': int(len(d1)),
            'synchronized_bars': int(len(common_index)),
            'coverage_pct': float(100.0 * len(common_index) / max(1, len(d1))),
        }
    return {
        'universe_type': 'STATIC_FIXED_LARGE_CAP',
        'symbols': list(symbols),
        'survivorship_bias_note': 'Fixed 3-symbol USDT perpetual universe (BTC, ETH, SOL); not a survivorship-filtered altcoin scan, though live listing history before contract launch is absent.',
        'per_symbol_coverage': per_sym,
    }


# ======================================================================
# paper/engine.py
# ======================================================================
log = logging.getLogger(__name__)


class PaperEngine:
    def __init__(self, settings, fetcher):
        self.s = settings
        self.fetcher = fetcher
        self.regime = RegimeDetector()
        self.signals = SignalEngine(settings.entry_threshold)
        self.risk = RiskManager(settings)
        self.protections = Protections(settings)
        self.exe = ExecutionSimulator(settings)

    def run(self, dry_run=False, now=None):
        store = StateStore(self.s.state_file, self.s.initial_capital)
        state = store.load()
        now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz='UTC')
        day = now.date().isoformat()
        if state.current_day != day:
            state.current_day = day
            state.daily_start_equity = state.equity
        tg = Telegram(self.s.telegram_token, self.s.telegram_chat_id, dry_run)
        latest = {}
        closed_this_cycle = set()
        returns = {}
        cached_bars = {}

        for sym in self.s.symbols:
            try:
                raw1 = self.fetcher.fetch_ohlcv(sym, '1h', 900)
                raw4 = self.fetcher.fetch_ohlcv(sym, '4h', 400)
                raw_mark = self.fetcher.fetch_mark_ohlcv(sym, '1h', 900)
                d1 = only_closed(raw1, '1h', now)
                d4 = only_closed(raw4, '4h', now)
                dm = only_closed(raw_mark, '1h', now)
                if len(d1) < 150 or len(d4) < 100 or len(dm) < 150:
                    raise ValueError('Not enough closed trade/mark candles')
                bar = d1.iloc[-1]
                ts = str(bar.name)
                markbar = dm.loc[bar.name] if bar.name in dm.index else None
                if markbar is None:
                    raise ValueError('Matching closed mark-price candle missing')
                mark = self.fetcher.fetch_mark_price(sym)
                latest[sym] = mark
                returns[sym] = d1.close.pct_change().tail(200)
                cached_bars[sym] = (d1, d4, dm)
                if state.last_processed_bar.get(sym) == ts:
                    continue
                if sym in state.positions:
                    p = Position(**state.positions[sym])
                    since = int(pd.Timestamp(p.entry_time).timestamp() * 1000)
                    fr = self.fetcher.fetch_funding_history(sym, since)
                    atr_now = float(atr(d1).iloc[-1])
                    rec, p = self.exe.evaluate(p, bar, atr_now, markbar, fr, dm)
                    if rec:
                        state.cash += rec['net_pnl']
                        state.closed_trades.append(rec)
                        del state.positions[sym]
                        closed_this_cycle.add(sym)
                        state.consecutive_losses = state.consecutive_losses + 1 if rec['net_pnl'] < 0 and rec['reason'] in ('STOP_OR_TRAIL', 'LIQUIDATION') else (0 if rec['net_pnl'] > 0 else state.consecutive_losses)
                        tg.send(
                            f"CLOSED {sym} {rec['side']} | ID {rec.get('trade_id', '')} | net {rec['net_pnl']:.2f} USDT | fees {rec['fees']:.2f} | funding {rec['funding']:.2f} | {rec['reason']}",
                            f"close:{sym}:{ts}",
                            state,
                        )
                    else:
                        state.positions[sym] = asdict(p)
                state.last_processed_bar[sym] = ts
            except Exception as e:
                log.exception('%s market update failed: %s', sym, e)

        unreal = 0.
        for sym, p in list(state.positions.items()):
            mark = latest.get(sym)
            if mark is None:
                continue
            gross = (mark - float(p['entry_price'])) * float(p['qty']) if p['side'] == 'LONG' else (float(p['entry_price']) - mark) * float(p['qty'])
            unreal += gross - float(p['entry_fee']) - float(p.get('funding_paid', 0))
        state.equity = round(state.cash + unreal, 4)
        state.peak_equity = max(state.peak_equity, state.equity)

        returns_df = pd.DataFrame(returns).dropna() if returns else None
        open_risk, gross_lev, _ = self.risk.portfolio_risk(state.positions, state.equity, returns_df)
        for sym in self.s.symbols:
            if sym in state.positions or sym in closed_this_cycle or sym not in cached_bars:
                continue
            try:
                d1, d4, _ = cached_bars[sym]
                if len(d1) < 250 or len(d4) < 100:
                    continue
                ts = str(d1.index[-1])
                if state.last_processed_bar.get(sym) != ts:
                    continue
                reg = self.regime.detect(d4)
                sig = self.signals.generate(d1, d4, reg)
                if sig['side'] == 'NO_TRADE':
                    continue
                if hasattr(self.fetcher, 'fetch_funding_rate'):
                    curr_fr = self.fetcher.fetch_funding_rate(sym)
                    if not self.risk.funding_risk_ok(sig['side'], curr_fr):
                        log.info('%s blocked: adverse_funding_rate=%.6f', sym, curr_fr)
                        continue
                protection = self.protections.check(sym, state.closed_trades, now, [x['equity'] for x in state.equity_curve], side=sig['side'])
                ok, reason = self.risk.guardrails(state.equity, state.daily_start_equity, state.peak_equity, state.consecutive_losses, len(state.positions), open_risk, gross_lev, protection)
                if not ok:
                    log.info('%s blocked: %s', sym, reason)
                    continue
                price = latest.get(sym, float(d1.close.iloc[-1]))
                free_cash = max(0., state.cash - sum(float(p.get('margin', 0)) for p in state.positions.values()))
                notional = self.risk.position_notional(state.equity, price, sig['atr'], reg.size_multiplier, open_risk, reg.annual_vol, gross_lev, free_cash=free_cash)
                if notional < self.s.min_notional:
                    continue
                req_margin = self.exe.initial_margin(notional) + notional * self.s.taker_fee
                if free_cash < req_margin:
                    continue
                bar = d1.iloc[-1].copy()
                bar['close'] = price
                bar.name = d1.index[-1]
                p = self.exe.open(sym, sig['side'], bar, notional, sig['atr'], sig, entry_time=now)
                state.positions[sym] = asdict(p)
                open_risk, gross_lev, _ = self.risk.portfolio_risk(state.positions, state.equity, returns_df)
                rr = abs(p.target - p.entry_price) / abs(p.entry_price - p.stop)
                tg.send(
                    f"OPEN {sym} {p.side} | ID {p.trade_id} | {p.strategy} | regime {reg.label} | forecast {sig['forecast']:.1f}/20 | entry {p.entry_price:.4f} | SL {p.stop:.4f} | TP {p.target:.4f} | R:R {rr:.2f} | notional {notional:.2f} USDT | leverage {p.leverage:.1f}x",
                    f"open:{sym}:{p.side}:{ts}",
                    state,
                )
            except Exception as e:
                log.exception('%s signal cycle failed: %s', sym, e)

        unreal = 0.
        for sym, p in state.positions.items():
            mark = latest.get(sym, float(p['entry_price']))
            gross = (mark - float(p['entry_price'])) * float(p['qty']) if p['side'] == 'LONG' else (float(p['entry_price']) - mark) * float(p['qty'])
            unreal += gross - float(p['entry_fee']) - float(p.get('funding_paid', 0))
        state.equity = round(state.cash + unreal, 4)
        state.peak_equity = max(state.peak_equity, state.equity)
        state.equity_curve.append({'timestamp': str(now), 'equity': state.equity})
        if not dry_run:
            store.save(state)
        log.info('Paper cycle complete cash=%.2f equity=%.2f positions=%d', state.cash, state.equity, len(state.positions))
        return state


# ======================================================================
# backtest/engine.py
# ======================================================================
class BacktestEngine:
    """Synchronized multi-asset, next-open event simulation. Missing funding/mark history fails closed."""

    def __init__(self, settings, fetcher):
        self.s = settings
        self.fetcher = fetcher
        self._loaded = None
        self._signal_cache = {}

    def run(self, days=365, require_funding=None, require_mark=None, _threshold=None, _skip_pbo=False):
        require_funding = self.s.funding_required if require_funding is None else require_funding
        require_mark = self.s.mark_price_required if require_mark is None else require_mark
        limit = min(self.s.data_limit, int(days * 24) + self.s.warmup_bars + 5)
        if self._loaded is None:
            data = {}
            funding = {}
            marks = {}
            issues = []
            since = int((pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=days + 30)).timestamp() * 1000)
            for sym in self.s.symbols:
                try:
                    d1 = only_closed(self.fetcher.fetch_ohlcv(sym, '1h', limit), '1h')
                    d4 = only_closed(self.fetcher.fetch_ohlcv(sym, '4h', min(self.s.data_limit, int(days * 6) + 200)), '4h')
                    if len(d1) < self.s.warmup_bars + 50 or len(d4) < 100:
                        raise ValueError('Insufficient closed OHLCV history')
                    try:
                        mk = self.fetcher.fetch_mark_ohlcv(sym, '1h', min(self.s.data_limit, limit + 2)).reindex(d1.index).dropna()
                    except Exception as e:
                        if require_mark:
                            raise RuntimeError(f'Mark-price history required but unavailable: {e}')
                        mk = d1.copy()
                        issues.append(f'{sym}: mark-price OHLCV unavailable; trade OHLCV proxy used (not true liquidation validation)')
                    if not d1.index.isin(mk.index).all():
                        raise RuntimeError('Mark-price candle coverage incomplete; refusing mark proxy gaps')
                    try:
                        fr = self.fetcher.fetch_funding_history(sym, since)
                    except Exception as e:
                        if require_funding:
                            raise RuntimeError(f'Historical funding unavailable: {e}')
                        fr = pd.DataFrame(columns=['rate', 'mark_price'], index=pd.DatetimeIndex([], tz='UTC'))
                    if fr.empty:
                        if require_funding:
                            raise RuntimeError('Funding history empty; refusing zero-funding assumption')
                        issues.append(f'{sym}: funding omitted by explicit override')
                    data[sym] = (d1, d4)
                    marks[sym] = mk
                    funding[sym] = fr
                except Exception as e:
                    issues.append(f'{sym}: {e}')
            if len(data) != len(self.s.symbols):
                return {'status': 'NOT RUN', 'reason': 'One or more required market data feeds unavailable', 'issues': issues}
            self._loaded = (data, funding, marks, issues)

        data, funding, marks, issues = self._loaded
        common = data[self.s.symbols[0]][0].index
        for sym in self.s.symbols[1:]:
            common = common.intersection(data[sym][0].index)
        common = common.sort_values()
        if len(common) < self.s.warmup_bars + 30:
            return {'status': 'NOT RUN', 'reason': 'Insufficient synchronized bars', 'issues': issues}

        exe = ExecutionSimulator(self.s)
        risk = RiskManager(self.s)
        protections = Protections(self.s)
        regdet = RegimeDetector()
        sigeng = SignalEngine(0.0)
        entry_threshold = _threshold if _threshold is not None else self.s.entry_threshold

        cash = self.s.initial_capital
        equity = cash
        peak = equity
        positions = {}
        trades = []
        curve = []
        daily_start = equity
        day = None
        consecutive = 0
        exposure_bars = 0
        returns = pd.DataFrame({s: data[s][0].close.pct_change() for s in self.s.symbols}).reindex(common)

        for i in range(self.s.warmup_bars, len(common)):
            t = common[i]
            bar_ts = common[i + 1] if i + 1 < len(common) else None
            current_bars = {s: data[s][0].loc[t] for s in self.s.symbols}
            mark_bars = {s: marks[s].loc[t] for s in self.s.symbols}
            if positions:
                exposure_bars += 1
            if day != t.date():
                day = t.date()
                daily_start = equity
            closed_this_bar = set()
            for sym in list(positions):
                d1, d4 = data[sym]
                hist = d1.loc[:t]
                try:
                    atr_now = float(atr(hist).iloc[-1])
                except Exception:
                    atr_now = positions[sym].atr_entry
                rec, pos = exe.evaluate(positions[sym], current_bars[sym], atr_now, mark_bars[sym], funding[sym], marks[sym])
                if rec:
                    cash += rec['net_pnl']
                    trades.append(rec)
                    del positions[sym]
                    closed_this_bar.add(sym)
                    consecutive = consecutive + 1 if rec['net_pnl'] < 0 and rec['reason'] in ('STOP_OR_TRAIL', 'LIQUIDATION') else (0 if rec['net_pnl'] > 0 else consecutive)

            unreal = 0.
            for sym, p in positions.items():
                mark = float(mark_bars[sym].close)
                gross = (mark - p.entry_price) * p.qty if p.side == 'LONG' else (p.entry_price - mark) * p.qty
                unreal += gross - p.entry_fee - p.funding_paid
            equity = cash + unreal
            peak = max(peak, equity)
            day_loss = equity / daily_start - 1 if daily_start else 0
            if day_loss <= -self.s.daily_loss_limit or equity / peak - 1 <= -self.s.max_drawdown:
                curve.append({'timestamp': t, 'equity': equity})
                continue

            open_risk, gross_lev, _ = risk.portfolio_risk({k: vars(v) for k, v in positions.items()}, equity, returns.loc[:t])
            for sym in self.s.symbols:
                if bar_ts is None:
                    break
                if sym in positions or sym in closed_this_bar:
                    continue
                d1, d4 = data[sym]
                hist = d1.loc[:t]
                dec_time = t + pd.Timedelta(hours=1)
                known4 = d4.loc[d4.index + pd.Timedelta(hours=4) <= dec_time]
                if len(known4) < 100:
                    continue
                cache_key = (sym, t)
                try:
                    if cache_key not in self._signal_cache:
                        reg = regdet.detect(known4)
                        self._signal_cache[cache_key] = (reg, sigeng.generate(hist, known4, reg))
                    reg, cached_sig = self._signal_cache[cache_key]
                    sig = dict(cached_sig)
                    sig['side'] = 'LONG' if sig['score'] >= entry_threshold else ('SHORT' if sig['score'] <= -entry_threshold else 'NO_TRADE')
                except Exception:
                    continue
                block = protections.check(sym, trades, dec_time, [x['equity'] for x in curve[-500:]], side=sig['side'])
                ok, _ = risk.guardrails(equity, daily_start, peak, consecutive, len(positions), open_risk, gross_lev, block)
                if not ok or sig['side'] == 'NO_TRADE':
                    continue
                fr_sym = funding[sym]
                if fr_sym is not None and not fr_sym.empty:
                    known_fr = fr_sym.loc[fr_sym.index <= dec_time]
                    if not known_fr.empty and not risk.funding_risk_ok(sig['side'], float(known_fr['rate'].iloc[-1])):
                        continue
                nextbar = data[sym][0].loc[bar_ts].copy()
                nextbar['close'] = nextbar['open']
                nextbar.name = bar_ts
                free_cash = max(0., cash - sum(p.margin for p in positions.values()))
                notion = risk.position_notional(equity, float(nextbar.open), sig['atr'], reg.size_multiplier, open_risk, reg.annual_vol, gross_lev, free_cash=free_cash)
                if notion < self.s.min_notional:
                    continue
                req_margin = exe.initial_margin(notion) + notion * self.s.taker_fee
                if free_cash < req_margin:
                    continue
                p = exe.open(sym, sig['side'], nextbar, notion, sig['atr'], sig)
                positions[sym] = p
                open_risk, gross_lev, _ = risk.portfolio_risk({k: vars(v) for k, v in positions.items()}, equity, returns.loc[:t])
            curve.append({'timestamp': t, 'equity': equity})

        last = common[-1]
        for sym, p in list(positions.items()):
            exe.apply_funding(p, funding[sym], last + pd.Timedelta(hours=1), mark_fallback=marks[sym])
            raw_exit = float(marks[sym].loc[last].close)
            fill = exe.slip(raw_exit, p.side, False)
            exit_slippage = abs(fill - raw_exit) * p.qty
            gross = (fill - p.entry_price) * p.qty if p.side == 'LONG' else (p.entry_price - fill) * p.qty
            fee = p.qty * fill * self.s.taker_fee
            net = gross - p.entry_fee - fee - p.funding_paid
            trades.append({
                'trade_id': p.trade_id, 'symbol': sym, 'side': p.side, 'strategy': p.strategy,
                'entry_time': p.entry_time, 'exit_time': str(last), 'entry_price': p.entry_price,
                'exit_price': fill, 'qty': p.qty, 'entry_notional': p.notional, 'leverage': p.leverage,
                'initial_margin': p.margin, 'maintenance_margin': exe.maintenance_margin(p.notional),
                'stop': p.stop, 'target': p.target, 'gross_pnl': gross, 'fees': p.entry_fee + fee,
                'funding': p.funding_paid, 'slippage': p.entry_slippage_cost + exit_slippage,
                'net_pnl': net, 'reason': 'END_OF_TEST', 'status': 'CLOSED', 'bars_held': p.bars_held,
            })
            cash += net

        curve_df = pd.DataFrame(curve).drop_duplicates('timestamp').set_index('timestamp')
        if len(curve_df):
            curve_df.loc[last, 'equity'] = cash
        else:
            curve_df = pd.DataFrame({'equity': [cash]}, index=[last])
        eq = curve_df.equity.astype(float)
        rets = eq.pct_change().dropna()
        wins = [x['net_pnl'] for x in trades if x['net_pnl'] > 0]
        loss = [x['net_pnl'] for x in trades if x['net_pnl'] < 0]
        years = max((eq.index[-1] - eq.index[0]).total_seconds() / 31557600, 1 / 365)
        cagr = (cash / self.s.initial_capital) ** (1 / years) - 1 if cash > 0 else -1
        dd = float((eq / eq.cummax() - 1).min()) if len(eq) else 0
        sharpe = float(rets.mean() / rets.std(ddof=1) * np.sqrt(24 * self.s.periods_per_year)) if len(rets) > 2 and rets.std(ddof=1) > 0 else None
        downside = rets[rets < 0].std(ddof=1)
        sortino = float(rets.mean() / downside * np.sqrt(24 * self.s.periods_per_year)) if len(rets) > 2 and pd.notna(downside) and downside > 0 else None
        gross = sum(x['gross_pnl'] for x in trades)
        fees = sum(x['fees'] for x in trades)
        fund = sum(x['funding'] for x in trades)
        slippage_cost = sum(x.get('slippage', 0.) for x in trades)
        net = sum(x['net_pnl'] for x in trades)

        def group_report(key):
            out = {}
            for k, grp in pd.DataFrame(trades).groupby(key) if trades else []:
                pp = grp.net_pnl
                out[str(k)] = {
                    'trades': len(grp),
                    'net_pnl': float(pp.sum()),
                    'win_rate': float((pp > 0).mean()),
                    'profit_factor': float(pp[pp > 0].sum() / abs(pp[pp < 0].sum())) if (pp < 0).any() else None,
                }
            return out

        daily = eq.resample('1D').last().dropna().pct_change().dropna()
        btc_close = data[self.s.symbols[0]][0].close
        btc_vol = btc_close.pct_change().rolling(48).std()
        tb = triple_barrier(btc_close, btc_vol, pt=2., sl=2., max_holding=24)
        hourly = eq.pct_change().dropna()
        X = hourly.to_frame('portfolio_return')
        validation = {
            'triple_barrier_events': len(tb),
            'walk_forward_splits': 0,
            'walk_forward_oos': [],
            'purged_kfold_splits': 0,
            'cpcv_splits': 0,
            'cpcv_paths': 0,
            'cpcv_path_sharpes': [],
            'pbo': {'status': 'PENDING', 'reason': 'Will be computed from the predeclared threshold backtest sweep; CPCV is not PBO'},
            'dsr': {'status': 'PENDING', 'reason': 'Will be computed after threshold sweep'},
            'bias_checks': check_survivorship_and_bias(self.s.symbols, data, common),
        }
        ev = tb.reindex(X.index).dropna(subset=['t1'])
        if len(ev) >= 100 and len(X) >= 200:
            wf = WalkForwardCV(5, .50, .01)
            wf_splits = list(wf.split(X, ev))
            validation['walk_forward_splits'] = len(wf_splits)
            for fold, (train_idx, test_idx) in enumerate(wf_splits, 1):
                wr = hourly.iloc[test_idx]
                wstd = wr.std(ddof=1)
                validation['walk_forward_oos'].append({
                    'fold': fold,
                    'train_samples': len(train_idx),
                    'test_samples': len(test_idx),
                    'net_return_pct': float(((1 + wr).prod() - 1) * 100),
                    'sharpe_annualized': float(wr.mean() / wstd * np.sqrt(24 * self.s.periods_per_year)) if wstd > 0 else None,
                })
            validation['purged_kfold_splits'] = sum(1 for _ in PurgedKFold(5, .01).split(X, ev))
            cpcv = CombinatorialPurgedCV(8, 2, .01)
            validation['cpcv_splits'] = sum(1 for _ in cpcv.split(X, ev))
            paths = cpcv.path_test_indices(len(X))
            validation['cpcv_paths'] = len(paths)
            for path in paths:
                pr = hourly.iloc[path]
                sd = pr.std(ddof=1)
                validation['cpcv_path_sharpes'].append(float(pr.mean() / sd * np.sqrt(24 * self.s.periods_per_year)) if sd > 0 else None)

        if not _skip_pbo:
            candidate_thresholds = [.20, .24, .28, .32, .36]
            series = []
            trial_sharpes = []
            for threshold in candidate_thresholds:
                variant = self.run(days, require_funding, require_mark, _threshold=threshold, _skip_pbo=True)
                if variant.get('status') == 'OK':
                    sr = pd.DataFrame(variant['_hourly_returns']).set_index('timestamp')['return']
                    sr.index = pd.to_datetime(sr.index, utc=True)
                    sr.name = f'threshold_{threshold:.2f}'
                    series.append(sr)
                    if variant.get('sharpe_annualized') is not None:
                        trial_sharpes.append(variant['sharpe_annualized'])
            if len(series) >= 2:
                matrix = pd.concat(series, axis=1).dropna()
                validation['pbo'] = cscv_pbo(matrix, n_splits=8)
                validation['pbo_candidates'] = [float(x) for x in candidate_thresholds]
            else:
                validation['pbo'] = {'status': 'NOT COMPUTED', 'reason': 'Fewer than two valid candidate backtests'}
            validation['dsr'] = (
                deflated_sharpe_ratio(
                    daily,
                    n_trials=len(candidate_thresholds),
                    periods_per_year=self.s.periods_per_year,
                    trial_sharpes=trial_sharpes if len(trial_sharpes) >= 2 else None,
                    significance_level=self.s.dsr_significance_level,
                )
                if len(daily) >= 30
                else {'status': 'NOT COMPUTED', 'reason': 'Need at least 30 daily observations'}
            )
            dsr_ok = validation['dsr'].get('status') == 'OK' and validation['dsr'].get('is_significant', False)
            pbo_ok = validation['pbo'].get('status') == 'OK' and not validation['pbo'].get('overfit_risk_high', True)
            validation['statistical_significance_summary'] = {
                'dsr_significant': dsr_ok,
                'pbo_acceptable': pbo_ok,
                'overall_statistically_significant': bool(dsr_ok and pbo_ok),
                'note': 'Statistical significance requires DSR >= 0.95 and PBO < 0.50; non-significant results are explicitly flagged.',
            }

        report = {
            'status': 'OK',
            'period': {'start': str(eq.index[0]), 'end': str(eq.index[-1]), 'bars': len(common)},
            'initial_capital': self.s.initial_capital,
            'final_equity': float(cash),
            'net_return_pct': float((cash / self.s.initial_capital - 1) * 100),
            'CAGR_pct': float(cagr * 100),
            'max_drawdown_pct': dd * 100,
            'sharpe_annualized': sharpe,
            'sortino_annualized': sortino,
            'trades': len(trades),
            'win_rate_pct': 100 * len(wins) / len(trades) if trades else 0,
            'profit_factor': sum(wins) / abs(sum(loss)) if loss else None,
            'expectancy_usdt': net / len(trades) if trades else 0,
            'gross_pnl': gross,
            'fees': fees,
            'funding_net_cost': fund,
            'slippage_cost': slippage_cost,
            'net_pnl': net,
            'exposure_pct': float(exposure_bars / max(1, len(common) - self.s.warmup_bars) * 100),
            'by_symbol': group_report('symbol'),
            'by_side': group_report('side'),
            'by_strategy': group_report('strategy'),
            'validation': validation,
            'assumptions': {
                'execution': 'next 1H open; adverse slippage; taker fees',
                'same_bar': 'conservative stop-first; mark-price OHLC used for liquidation' if not any('mark-price' in x for x in issues) else 'trade OHLCV proxy used for liquidation; NOT true mark-price validation',
                'liquidation': 'isolated-margin approximation using exchange tier MMR and accumulated funding; not full exchange ADL/insurance engine',
                'funding': 'historical funding events charged only when position open at event timestamp' if not any('funding omitted' in x for x in issues) else 'funding unavailable/omitted by explicit override; results are not full-cost perpetual results',
            },
            'issues': issues,
            '_hourly_returns': [{'timestamp': str(k), 'return': float(v)} for k, v in eq.pct_change().dropna().items()],
        }
        return report


# ======================================================================
# main.py
# ======================================================================
def main():
 try:
  from dotenv import load_dotenv;load_dotenv()
 except Exception:pass
 p=argparse.ArgumentParser(description='QUANT EDGE — crypto perpetual paper system (no live orders)')
 p.add_argument('--mode',choices=['paper','backtest'],default='paper');p.add_argument('--days',type=int,default=365)
 p.add_argument('--dry-run',action='store_true');p.add_argument('--allow-missing-funding',action='store_true');p.add_argument('--allow-mark-proxy',action='store_true')
 a=p.parse_args()
 if a.mode=='backtest' and a.days<30: p.error('--days must be at least 30 for meaningful validation')
 logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(name)s %(message)s')
 s=Settings();fetcher=MarketDataFetcher(s)
 if a.mode=='paper':PaperEngine(s,fetcher).run(a.dry_run)
 else:
  report=BacktestEngine(s,fetcher).run(a.days,require_funding=not a.allow_missing_funding,require_mark=not a.allow_mark_proxy)
  report.pop('_hourly_returns',None)
  print(json.dumps(report,indent=2,default=str))
  if report.get('status')!='OK':sys.exit(2)
if __name__=='__main__':main()