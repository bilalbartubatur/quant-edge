from __future__ import annotations

import os
import json
import argparse
import logging
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime, timezone

import ccxt
import pandas as pd
import numpy as np


# ============================================================
# QUANT EDGE — PAPER TRADING ONLY
# Telegram completely removed.
# No real exchange orders are implemented.
# ============================================================


# ============================================================
# CONFIGURATION
# ============================================================

def env_float(name: str, default: float) -> float:
    value = os.getenv(name, "").strip()
    return float(value) if value else default


def env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    return int(value) if value else default


@dataclass
class Config:

    exchange_id: str = (
        os.getenv("EXCHANGE_ID", "").strip() or "binanceusdm"
    )

    symbols: tuple = tuple(
        symbol.strip()
        for symbol in os.getenv(
            "SYMBOLS",
            "BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT"
        ).split(",")
        if symbol.strip()
    )

    capital: float = env_float("INITIAL_CAPITAL", 10000.0)
    risk: float = env_float("RISK_PER_TRADE", 0.01)

    max_positions: int = env_int("MAX_OPEN_POSITIONS", 2)
    max_leverage: float = env_float("MAX_LEVERAGE", 3.0)

    daily_loss_limit: float = env_float(
        "DAILY_LOSS_LIMIT", 0.03
    )

    max_drawdown: float = env_float(
        "MAX_DRAWDOWN", 0.12
    )

    stop_atr: float = env_float(
        "ATR_STOP_MULTIPLIER", 2.0
    )

    target_atr: float = env_float(
        "ATR_TAKE_PROFIT_MULTIPLIER", 3.5
    )

    fee: float = env_float("TAKER_FEE", 0.0005)
    slippage: float = env_float("SLIPPAGE", 0.0003)

    state_file: str = (
        os.getenv("STATE_FILE", "").strip()
        or "data/paper_state.json"
    )


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger("QUANT_EDGE")


# ============================================================
# STATE MANAGEMENT
# ============================================================

class State:

    def __init__(self, config: Config):

        self.path = Path(config.state_file)
        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.data = self.load(config.capital)

    @staticmethod
    def initial_state(capital: float):

        today = datetime.now(
            timezone.utc
        ).date().isoformat()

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

    def load(self, capital: float):

        if not self.path.exists():
            return self.initial_state(capital)

        try:

            with self.path.open(
                "r",
                encoding="utf-8"
            ) as file:

                data = json.load(file)

            defaults = self.initial_state(capital)

            for key, value in defaults.items():
                data.setdefault(key, value)

            return data

        except Exception as exc:

            raise RuntimeError(
                f"Paper state could not be loaded: {exc}"
            )

    def save(self):

        self.data["trades"] = (
            self.data["trades"][-10000:]
        )

        self.data["equity_curve"] = (
            self.data["equity_curve"][-20000:]
        )

        temporary_path = self.path.with_suffix(".tmp")

        with temporary_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.data,
                file,
                indent=2
            )

        os.replace(
            temporary_path,
            self.path
        )


# ============================================================
# MARKET DATA
# ============================================================

class Market:

    def __init__(self, config: Config):

        exchange_class = getattr(
            ccxt,
            config.exchange_id,
            None
        )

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
                    f"Symbol unavailable: {symbol}"
                )

    def candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 400
    ) -> pd.DataFrame:

        rows = self.exchange.fetch_ohlcv(
            symbol,
            timeframe=timeframe,
            limit=limit
        )

        if not rows:
            raise ValueError(
                f"No candle data for {symbol}"
            )

        frame = pd.DataFrame(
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

        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"],
            unit="ms",
            utc=True
        )

        frame.set_index(
            "timestamp",
            inplace=True
        )

        frame = frame[
            ~frame.index.duplicated(keep="last")
        ]

        frame.sort_index(inplace=True)

        # Ignore the candle that is still forming.
        if len(frame) > 1:
            frame = frame.iloc[:-1]

        if len(frame) < 100:
            raise ValueError(
                f"Insufficient history for {symbol}"
            )

        return frame.astype(float)

    def price(self, symbol: str) -> float:

        ticker = self.exchange.fetch_ticker(symbol)

        last = ticker.get("last")

        if last is None or float(last) <= 0:
            raise ValueError(
                f"Invalid market price: {symbol}"
            )

        return float(last)


# ============================================================
# TECHNICAL INDICATORS
# ============================================================

def indicators(frame: pd.DataFrame) -> pd.DataFrame:

    data = frame.copy()

    data["ema20"] = data["close"].ewm(
        span=20,
        adjust=False
    ).mean()

    data["ema50"] = data["close"].ewm(
        span=50,
        adjust=False
    ).mean()

    data["ema200"] = data["close"].ewm(
        span=200,
        adjust=False
    ).mean()

    previous_close = data["close"].shift(1)

    true_range = pd.concat(
        [
            data["high"] - data["low"],
            (data["high"] - previous_close).abs(),
            (data["low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    data["atr"] = true_range.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    delta = data["close"].diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    average_gain = gains.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    average_loss = losses.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    relative_strength = (
        average_gain /
        average_loss.replace(0, np.nan)
    )

    data["rsi"] = (
        100 -
        (100 / (1 + relative_strength))
    )

    return data


# ============================================================
# STRATEGY
# ============================================================

class Strategy:

    @staticmethod
    def signal(
        frame_4h: pd.DataFrame,
        frame_1h: pd.DataFrame
    ):

        macro_data = indicators(frame_4h)
        entry_data = indicators(frame_1h)

        macro = macro_data.iloc[-1]
        current = entry_data.iloc[-1]
        previous = entry_data.iloc[-2]

        if (
            not np.isfinite(current["atr"])
            or current["atr"] <= 0
            or not np.isfinite(current["rsi"])
        ):
            return None

        long_macro = (
            macro["close"] > macro["ema200"]
            and macro["ema50"] > macro["ema200"]
            and macro["ema20"] > macro["ema50"]
        )

        short_macro = (
            macro["close"] < macro["ema200"]
            and macro["ema50"] < macro["ema200"]
            and macro["ema20"] < macro["ema50"]
        )

        long_entry = (
            long_macro
            and current["close"] > current["ema20"]
            and previous["close"] <= previous["ema20"]
            and 45 <= current["rsi"] <= 70
        )

        short_entry = (
            short_macro
            and current["close"] < current["ema20"]
            and previous["close"] >= previous["ema20"]
            and 30 <= current["rsi"] <= 55
        )

        if long_entry:

            return {
                "side": "LONG",
                "price": float(current["close"]),
                "atr": float(current["atr"]),
                "strategy": "4H_TREND_1H_PULLBACK"
            }

        if short_entry:

            return {
                "side": "SHORT",
                "price": float(current["close"]),
                "atr": float(current["atr"]),
                "strategy": "4H_TREND_1H_PULLBACK"
            }

        return None


# ============================================================
# PAPER TRADING ENGINE
# ============================================================

class PaperEngine:

    def __init__(self, config: Config):

        self.config = config
        self.state = State(config)
        self.market = Market(config)

    # --------------------------------------------------------
    # EQUITY
    # --------------------------------------------------------

    def calculate_equity(self, prices: dict) -> float:

        data = self.state.data

        equity = data["cash"]

        for symbol, position in data["positions"].items():

            price = prices.get(
                symbol,
                position["entry"]
            )

            if position["side"] == "LONG":

                unrealized = (
                    price - position["entry"]
                ) * position["qty"]

            else:

                unrealized = (
                    position["entry"] - price
                ) * position["qty"]

            equity += unrealized

        return equity

    # --------------------------------------------------------
    # RISK PROTECTION
    # --------------------------------------------------------

    def protections_active(self) -> bool:

        data = self.state.data

        today = datetime.now(
            timezone.utc
        ).date().isoformat()

        if data["current_day"] != today:

            data["current_day"] = today

            data["daily_start_equity"] = data["equity"]

        daily_floor = (
            data["daily_start_equity"]
            * (1 - self.config.daily_loss_limit)
        )

        drawdown_floor = (
            data["peak_equity"]
            * (1 - self.config.max_drawdown)
        )

        if data["equity"] <= daily_floor:

            log.warning(
                "Daily loss limit reached. New entries disabled."
            )

            return False

        if data["equity"] <= drawdown_floor:

            log.warning(
                "Maximum drawdown reached. New entries disabled."
            )

            return False

        return True

    # --------------------------------------------------------
    # POSITION SIZING
    # --------------------------------------------------------

    def calculate_position_size(
        self,
        price: float,
        atr: float
    ):

        data = self.state.data

        stop_distance = (
            atr * self.config.stop_atr
        )

        if stop_distance <= 0:
            return 0.0

        risk_amount = (
            data["equity"] * self.config.risk
        )

        quantity_by_risk = (
            risk_amount / stop_distance
        )

        max_notional = (
            data["equity"]
            * self.config.max_leverage
        )

        quantity_by_leverage = (
            max_notional / price
        )

        quantity = min(
            quantity_by_risk,
            quantity_by_leverage
        )

        return max(0.0, quantity)

    # --------------------------------------------------------
    # OPEN POSITION
    # --------------------------------------------------------

    def open_position(
        self,
        symbol: str,
        signal: dict
    ):

        data = self.state.data

        if symbol in data["positions"]:
            return

        if len(data["positions"]) >= self.config.max_positions:
            return

        if not self.protections_active():
            return

        price = signal["price"]
        atr = signal["atr"]
        side = signal["side"]

        quantity = self.calculate_position_size(
            price,
            atr
        )

        if quantity <= 0:
            return

        notional = quantity * price

        margin = (
            notional / self.config.max_leverage
        )

        entry_fee = (
            notional * self.config.fee
        )

        if margin + entry_fee > data["cash"]:
            return

        stop_distance = (
            atr * self.config.stop_atr
        )

        if side == "LONG":

            entry = (
                price * (1 + self.config.slippage)
            )

            stop = entry - stop_distance

            target = (
                entry
                + atr * self.config.target_atr
            )

        elif side == "SHORT":

            entry = (
                price * (1 - self.config.slippage)
            )

            stop = entry + stop_distance

            target = (
                entry
                - atr * self.config.target_atr
            )

        else:
            return

        # Recalculate notional using actual simulated entry.
        notional = quantity * entry
        margin = notional / self.config.max_leverage
        entry_fee = notional * self.config.fee

        if margin + entry_fee > data["cash"]:
            return

        data["cash"] -= entry_fee

        data["positions"][symbol] = {
            "symbol": symbol,
            "side": side,
            "entry": entry,
            "qty": quantity,
            "notional": notional,
            "margin": margin,
            "stop": stop,
            "target": target,
            "atr": atr,
            "entry_fee": entry_fee,
            "opened_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "strategy": signal["strategy"]
        }

        log.info(
            "PAPER ENTRY | %s | %s | Entry %.4f | "
            "Stop %.4f | Target %.4f | Qty %.6f",
            symbol,
            side,
            entry,
            stop,
            target,
            quantity
        )

    # --------------------------------------------------------
    # CLOSE POSITION
    # --------------------------------------------------------

    def close_position(
        self,
        symbol: str,
        price: float,
        reason: str
    ):

        data = self.state.data

        position = data["positions"].get(symbol)

        if position is None:
            return

        side = position["side"]
        quantity = position["qty"]

        if side == "LONG":

            exit_price = (
                price * (1 - self.config.slippage)
            )

            gross_pnl = (
                exit_price - position["entry"]
            ) * quantity

        else:

            exit_price = (
                price * (1 + self.config.slippage)
            )

            gross_pnl = (
                position["entry"] - exit_price
            ) * quantity

        exit_fee = (
            exit_price * quantity * self.config.fee
        )

        net_pnl = (
            gross_pnl
            - position["entry_fee"]
            - exit_fee
        )

        data["cash"] += (
            position["margin"]
            + gross_pnl
            - exit_fee
        )

        trade = {
            **position,
            "exit": exit_price,
            "gross_pnl": gross_pnl,
            "net_pnl": net_pnl,
            "exit_fee": exit_fee,
            "reason": reason,
            "closed_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        data["trades"].append(trade)

        if net_pnl < 0:
            data["consecutive_losses"] += 1
        else:
            data["consecutive_losses"] = 0

        del data["positions"][symbol]

        log.info(
            "PAPER EXIT | %s | %s | "
            "Reason %s | Net PnL %.2f USDT",
            symbol,
            side,
            reason,
            net_pnl
        )

    # --------------------------------------------------------
    # MANAGE OPEN POSITIONS
    # --------------------------------------------------------

    def manage_positions(self, prices: dict):

        for symbol, position in list(
            self.state.data["positions"].items()
        ):

            price = prices.get(symbol)

            if price is None:
                continue

            if position["side"] == "LONG":

                if price <= position["stop"]:

                    self.close_position(
                        symbol,
                        position["stop"],
                        "STOP_LOSS"
                    )

                elif price >= position["target"]:

                    self.close_position(
                        symbol,
                        position["target"],
                        "TAKE_PROFIT"
                    )

            else:

                if price >= position["stop"]:

                    self.close_position(
                        symbol,
                        position["stop"],
                        "STOP_LOSS"
                    )

                elif price <= position["target"]:

                    self.close_position(
                        symbol,
                        position["target"],
                        "TAKE_PROFIT"
                    )

    # --------------------------------------------------------
    # MAIN CYCLE
    # --------------------------------------------------------

    def cycle(self):

        log.info("QUANT EDGE cycle started")

        prices = {}

        for symbol in self.config.symbols:

            try:

                prices[symbol] = self.market.price(symbol)

            except Exception as exc:

                log.error(
                    "%s price error: %s",
                    symbol,
                    exc
                )

        self.manage_positions(prices)

        for symbol in self.config.symbols:

            try:

                frame_4h = self.market.candles(
                    symbol,
                    "4h"
                )

                frame_1h = self.market.candles(
                    symbol,
                    "1h"
                )

                bar_time = frame_1h.index[-1].isoformat()

                previous_bar = (
                    self.state.data["last_processed"].get(symbol)
                )

                if previous_bar == bar_time:
                    continue

                signal = Strategy.signal(
                    frame_4h,
                    frame_1h
                )

                self.state.data[
                    "last_processed"
                ][symbol] = bar_time

                if signal:

                    self.open_position(
                        symbol,
                        signal
                    )

                else:

                    log.info(
                        "%s | No valid signal",
                        symbol
                    )

            except Exception:

                log.exception(
                    "%s processing failed",
                    symbol
                )

        equity = self.calculate_equity(prices)

        self.state.data["equity"] = equity

        self.state.data["peak_equity"] = max(
            self.state.data["peak_equity"],
            equity
        )

        self.state.data["equity_curve"].append({
            "time": datetime.now(
                timezone.utc
            ).isoformat(),
            "equity": equity
        })

        self.state.save()

        log.info(
            "CYCLE COMPLETE | Equity %.2f | "
            "Cash %.2f | Open positions %d",
            equity,
            self.state.data["cash"],
            len(self.state.data["positions"])
        )


# ============================================================
# ENTRY POINT
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="QUANT EDGE Paper Trading"
    )

    parser.add_argument(
        "--mode",
        choices=["paper"],
        default="paper"
    )

    parser.parse_args()

    if os.getenv("PAPER_MODE", "true").strip().lower() != "true":

        raise RuntimeError(
            "Safety lock: only PAPER_MODE=true is supported."
        )

    config = Config()

    if not config.symbols:
        raise RuntimeError("No symbols configured")

    if not 0 < config.risk <= 0.05:
        raise RuntimeError("Risk must be between 0 and 5%")

    if config.max_positions < 1:
        raise RuntimeError("MAX_OPEN_POSITIONS must be positive")

    if config.max_leverage <= 0 or config.max_leverage > 3:
        raise RuntimeError("Maximum leverage must be between 0 and 3")

    log.info("Starting QUANT EDGE")
    log.info("Mode: PAPER")
    log.info("Exchange: %s", config.exchange_id)
    log.info("Symbols: %s", config.symbols)

    engine = PaperEngine(config)

    engine.cycle()


if __name__ == "__main__":
    main()