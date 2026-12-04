
from __future__ import annotations

import os
import json
import time
import argparse
import logging
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime, timezone

import ccxt
import pandas as pd
import numpy as np
import requests


# ============================================================
# QUANT EDGE — PAPER TRADING ONLY
# ============================================================

@dataclass
class Config:
    exchange_id: str = os.getenv("EXCHANGE_ID", "").strip() or "binanceusdm"
    symbols: tuple = tuple(
        x.strip() for x in os.getenv(
            "SYMBOLS",
            "BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT"
        ).split(",") if x.strip()
    )

    capital: float = float(os.getenv("INITIAL_CAPITAL", "10000") or 10000)
    risk: float = float(os.getenv("RISK_PER_TRADE", "0.01") or 0.01)
    max_positions: int = int(os.getenv("MAX_OPEN_POSITIONS", "2") or 2)
    max_leverage: float = float(os.getenv("MAX_LEVERAGE", "3") or 3)

    daily_loss_limit: float = float(os.getenv("DAILY_LOSS_LIMIT", "0.03") or 0.03)
    max_drawdown: float = float(os.getenv("MAX_DRAWDOWN", "0.12") or 0.12)

    stop_atr: float = float(os.getenv("ATR_STOP_MULTIPLIER", "2") or 2)
    target_atr: float = float(os.getenv("ATR_TAKE_PROFIT_MULTIPLIER", "3.5") or 3.5)

    fee: float = float(os.getenv("TAKER_FEE", "0.0005") or 0.0005)
    slippage: float = float(os.getenv("SLIPPAGE", "0.0003") or 0.0003)

    state_file: str = os.getenv("STATE_FILE", "").strip() or "data/paper_state.json"
    telegram_token: str = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    telegram_chat: str = os.getenv("TELEGRAM_CHAT_ID", "").strip()


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger("QUANT_EDGE")


# ============================================================
# STATE
# ============================================================

class State:

    def __init__(self, config):

        self.path = Path(config.state_file)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.data = self.load(config.capital)

    def load(self, capital):

        if not self.path.exists():

            today = datetime.now(timezone.utc).date().isoformat()

            return {
                "cash": capital,
                "equity": capital,
                "peak_equity": capital,
                "daily_start_equity": capital,
                "current_day": today,
                "positions": {},
                "trades": [],
                "equity_curve": [],
                "last_processed": {},
                "consecutive_losses": 0
            }

        try:

            with self.path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            defaults = {
                "cash": capital,
                "equity": capital,
                "peak_equity": capital,
                "daily_start_equity": capital,
                "current_day": datetime.now(timezone.utc).date().isoformat(),
                "positions": {},
                "trades": [],
                "equity_curve": [],
                "last_processed": {},
                "consecutive_losses": 0
            }

            for key, value in defaults.items():
                data.setdefault(key, value)

            return data

        except Exception as exc:

            raise RuntimeError(
                f"Paper state could not be loaded safely: {exc}"
            )

    def save(self):

        temp = self.path.with_suffix(".tmp")

        with temp.open("w", encoding="utf-8") as f:

            json.dump(self.data, f, indent=2)

        os.replace(temp, self.path)


# ============================================================
# TELEGRAM
# ============================================================

class Telegram:

    def __init__(self, config):

        self.token = config.telegram_token
        self.chat = config.telegram_chat

    def send(self, message):

        if not self.token or not self.chat:

            log.info("Telegram disabled: credentials missing")
            return False

        try:

            response = requests.post(
                f"https://api.telegram.org/bot{self.token}/sendMessage",
                json={
                    "chat_id": self.chat,
                    "text": message,
                    "disable_web_page_preview": True
                },
                timeout=15
            )

            response.raise_for_status()

            return bool(response.json().get("ok"))

        except Exception as exc:

            log.error("Telegram error: %s", exc)
            return False


# ============================================================
# EXCHANGE DATA
# ============================================================

class Market:

    def __init__(self, config):

        exchange_class = getattr(ccxt, config.exchange_id, None)

        if exchange_class is None:

            raise ValueError(
                f"Unsupported exchange: {config.exchange_id}"
            )

        self.exchange = exchange_class({
            "enableRateLimit": True,
            "timeout": 20000,
            "options": {
                "defaultType": "future"
            }
        })

        self.exchange.load_markets()

        for symbol in config.symbols:

            if symbol not in self.exchange.markets:

                raise ValueError(
                    f"Symbol not available on exchange: {symbol}"
                )

    def candles(self, symbol, timeframe, limit=400):

        rows = self.exchange.fetch_ohlcv(
            symbol,
            timeframe=timeframe,
            limit=limit
        )

        df = pd.DataFrame(
            rows,
            columns=[
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume"
            ]
        )

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            unit="ms",
            utc=True
        )

        df.set_index("timestamp", inplace=True)

        df = df[~df.index.duplicated(keep="last")]
        df = df.sort_index()

        # Exclude the currently forming candle.
        if len(df) > 1:
            df = df.iloc[:-1]

        if len(df) < 100:
            raise ValueError("Insufficient candle history")

        return df.astype(float)

    def price(self, symbol):

        ticker = self.exchange.fetch_ticker(symbol)

        value = ticker.get("last")

        if value is None or value <= 0:
            raise ValueError(f"Invalid ticker for {symbol}")

        return float(value)


# ============================================================
# INDICATORS
# ============================================================

def indicators(df):

    d = df.copy()

    d["ema20"] = d.close.ewm(span=20, adjust=False).mean()
    d["ema50"] = d.close.ewm(span=50, adjust=False).mean()
    d["ema200"] = d.close.ewm(span=200, adjust=False).mean()

    previous = d.close.shift(1)

    tr = pd.concat([
        d.high - d.low,
        (d.high - previous).abs(),
        (d.low - previous).abs()
    ], axis=1).max(axis=1)

    d["atr"] = tr.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    delta = d.close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    d["rsi"] = 100 - (100 / (1 + rs))

    return d


# ============================================================
# STRATEGY
# ============================================================

class Strategy:

    @staticmethod
    def signal(df4, df1):

        a = indicators(df4)
        b = indicators(df1)

        macro = a.iloc[-1]
        current = b.iloc[-1]
        previous = b.iloc[-2]

        if not np.isfinite(current.atr) or current.atr <= 0:
            return None

        long_macro = (
            macro.close > macro.ema200
            and macro.ema50 > macro.ema200
            and macro.ema20 > macro.ema50
        )

        short_macro = (
            macro.close < macro.ema200
            and macro.ema50 < macro.ema200
            and macro.ema20 < macro.ema50
        )

        long_entry = (
            long_macro
            and current.close > current.ema20
            and previous.close <= previous.ema20
            and 45 <= current.rsi <= 70
        )

        short_entry = (
            short_macro
            and current.close < current.ema20
            and previous.close >= previous.ema20
            and 30 <= current.rsi <= 55
        )

        if long_entry:

            return {
                "side": "LONG",
                "price": float(current.close),
                "atr": float(current.atr),
                "strategy": "4H_TREND_1H_PULLBACK"
            }

        if short_entry:

            return {
                "side": "SHORT",
                "price": float(current.close),
                "atr": float(current.atr),
                "strategy": "4H_TREND_1H_PULLBACK"
            }

        return None


# ============================================================
# PAPER ENGINE
# ============================================================

class PaperEngine:

    def __init__(self, config):

        self.c = config
        self.state = State(config)
        self.market = Market(config)
        self.telegram = Telegram(config)

    def equity(self, prices):

        cash = self.state.data["cash"]

        unrealized = 0.0

        for symbol, pos in self.state.data["positions"].items():

            price = prices.get(symbol, pos["entry"])

            if pos["side"] == "LONG":

                unrealized += (
                    price - pos["entry"]
                ) * pos["qty"]

            else:

                unrealized += (
                    pos["entry"] - price
                ) * pos["qty"]

        return cash + unrealized

    def protections(self):

        s = self.state.data

        today = datetime.now(timezone.utc).date().isoformat()

        if s["current_day"] != today:

            s["current_day"] = today
            s["daily_start_equity"] = s["equity"]

        if s["equity"] <= s["daily_start_equity"] * (
            1 - self.c.daily_loss_limit
        ):

            return False

        if s["equity"] <= s["peak_equity"] * (
            1 - self.c.max_drawdown
        ):

            return False

        return True

    def open_position(self, symbol, signal):

        s = self.state.data

        if symbol in s["positions"]:
            return

        if len(s["positions"]) >= self.c.max_positions:
            return

        if not self.protections():
            return

        price = signal["price"]
        atr = signal["atr"]
        side = signal["side"]

        stop_distance = atr * self.c.stop_atr

        if stop_distance <= 0:
            return

        risk_cash = s["equity"] * self.c.risk

        qty = risk_cash / stop_distance

        max_notional = (
            s["equity"] * self.c.max_leverage
        )

        qty = min(
            qty,
            max_notional / price
        )

        notional = qty * price

        margin = notional / self.c.max_leverage

        fee = notional * self.c.fee

        if margin + fee > s["cash"]:
            return

        if side == "LONG":

            entry = price * (1 + self.c.slippage)
            stop = entry - stop_distance
            target = entry + atr * self.c.target_atr

        else:

            entry = price * (1 - self.c.slippage)
            stop = entry + stop_distance
            target = entry - atr * self.c.target_atr

        qty = notional / price

        s["cash"] -= fee

        s["positions"][symbol] = {
            "symbol": symbol,
            "side": side,
            "entry": entry,
            "qty": qty,
            "notional": notional,
            "margin": margin,
            "stop": stop,
            "target": target,
            "atr": atr,
            "fee": fee,
            "opened_at": datetime.now(timezone.utc).isoformat(),
            "strategy": signal["strategy"]
        }

        message = (
            f"QUANT EDGE PAPER ENTRY\n"
            f"{symbol}\n"
            f"{side}\n"
            f"Entry: {entry:.4f}\n"
            f"Stop: {stop:.4f}\n"
            f"Target: {target:.4f}\n"
            f"Notional: {notional:.2f} USDT"
        )

        log.info(message)
        self.telegram.send(message)

    def close_position(self, symbol, price, reason):

        s = self.state.data

        pos = s["positions"].get(symbol)

        if not pos:
            return

        side = pos["side"]
        qty = pos["qty"]

        if side == "LONG":

            exit_price = price * (1 - self.c.slippage)
            gross = (exit_price - pos["entry"]) * qty

        else:

            exit_price = price * (1 + self.c.slippage)
            gross = (pos["entry"] - exit_price) * qty

        exit_fee = exit_price * qty * self.c.fee

        net = gross - pos["fee"] - exit_fee

        # Return reserved margin and realized PnL.
        s["cash"] += pos["margin"] + gross - exit_fee

        trade = {
            **pos,
            "exit": exit_price,
            "gross_pnl": gross,
            "net_pnl": net,
            "exit_fee": exit_fee,
            "reason": reason,
            "closed_at": datetime.now(timezone.utc).isoformat()
        }

        s["trades"].append(trade)

        if net < 0:
            s["consecutive_losses"] += 1
        else:
            s["consecutive_losses"] = 0

        del s["positions"][symbol]

        message = (
            f"QUANT EDGE PAPER EXIT\n"
            f"{symbol}\n"
            f"Reason: {reason}\n"
            f"Net PnL: {net:.2f} USDT"
        )

        log.info(message)
        self.telegram.send(message)

    def manage_positions(self, prices):

        for symbol, pos in list(
            self.state.data["positions"].items()
        ):

            price = prices.get(symbol)

            if price is None:
                continue

            if pos["side"] == "LONG":

                if price <= pos["stop"]:
                    self.close_position(symbol, pos["stop"], "STOP_LOSS")

                elif price >= pos["target"]:
                    self.close_position(symbol, pos["target"], "TAKE_PROFIT")

            else:

                if price >= pos["stop"]:
                    self.close_position(symbol, pos["stop"], "STOP_LOSS")

                elif price <= pos["target"]:
                    self.close_position(symbol, pos["target"], "TAKE_PROFIT")

    def cycle(self):

        log.info("QUANT EDGE cycle started")

        prices = {}

        for symbol in self.c.symbols:

            try:

                prices[symbol] = self.market.price(symbol)

            except Exception as exc:

                log.error("%s ticker error: %s", symbol, exc)

        self.manage_positions(prices)

        for symbol in self.c.symbols:

            try:

                df4 = self.market.candles(symbol, "4h")
                df1 = self.market.candles(symbol, "1h")

                bar_time = df1.index[-1].isoformat()

                if (
                    self.state.data["last_processed"].get(symbol)
                    == bar_time
                ):

                    continue

                signal = Strategy.signal(df4, df1)

                self.state.data["last_processed"][symbol] = bar_time

                if signal:

                    self.open_position(symbol, signal)

            except Exception as exc:

                log.exception("%s processing error: %s", symbol, exc)

        equity = self.equity(prices)

        self.state.data["equity"] = equity

        self.state.data["peak_equity"] = max(
            self.state.data["peak_equity"],
            equity
        )

        self.state.data["equity_curve"].append({
            "time": datetime.now(timezone.utc).isoformat(),
            "equity": equity
        })

        self.state.data["equity_curve"] = (
            self.state.data["equity_curve"][-20000:]
        )

        self.state.save()

        log.info(
            "Cycle complete | Equity %.2f | Cash %.2f | Positions %s",
            equity,
            self.state.data["cash"],
            len(self.state.data["positions"])
        )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["paper"],
        default="paper"
    )

    args = parser.parse_args()

    if os.getenv("PAPER_MODE", "true").lower() != "true":

        raise RuntimeError(
            "Safety lock: QUANT EDGE supports paper mode only."
        )

    config = Config()

    if not config.symbols:
        raise RuntimeError("No trading symbols configured")

    if config.risk <= 0 or config.risk > 0.05:
        raise RuntimeError("Invalid risk configuration")

    log.info("Starting QUANT EDGE PAPER TRADING")
    log.info("Exchange: %s", config.exchange_id)
    log.info("Symbols: %s", config.symbols)

    engine = PaperEngine(config)

    engine.cycle()


if __name__ == "__main__":
    main()
