#!/usr/bin/env python3
"""Isolated 72-hour, candle-by-candle Scanner-1 SMC replay on Bitget USDT-M perpetuals.

This script does not import or modify the live scanner. The SMC calculations
below mirror services/smc_breakout.py in the three engines. All times in the
reports are shown in Asia/Tehran; raw timestamps are also retained in UTC.
"""
from __future__ import annotations

import csv
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_pdf import PdfPages
import requests

BASE_URL = "https://api.bitget.com"
OUT = Path("replay_output")
LIMIT = 1000
WORKERS = 8
REQUEST_SPACING = 0.08  # Bitget public market-data limit is 20 req/s; target 12.5 req/s.
ATR_LENGTH = 200
INTERNAL_LENGTH = 5
SWING_LENGTH = 50
MAX_ACTIVE = 100
DISPLAY_COUNT = 5
TEHRAN = ZoneInfo("Asia/Tehran")
ANCHOR_UTC = datetime.fromisoformat("2026-12-17T22:10:40+00:00")
TIMEFRAMES = {"1h": 3_600_000, "30m": 1_800_000, "15m": 900_000}
BITGET_GRANULARITIES = {"1h": "1H", "30m": "30m", "15m": "15m"}
LOG = logging.getLogger("scanner1.replay")

_request_lock = threading.Lock()
_next_request_at = 0.0


@dataclass(frozen=True)
class Candle:
    time: int
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class OrderBlock:
    box_id: str
    kind: str
    bar_high: float
    bar_low: float
    bias: int
    source_index: int
    created_index: int
    invalidated_index: int | None = None
    breakout_index: int | None = None
    display_segments: list[list[int]] = field(default_factory=list)


def iso_tehran(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).astimezone(TEHRAN).strftime("%Y-%m-%d %H:%M:%S")


def iso_utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def bounds(block: OrderBlock) -> tuple[float, float]:
    return min(block.bar_high, block.bar_low), max(block.bar_high, block.bar_low)


def true_ranges(candles: list[Candle]) -> list[float]:
    out = []
    for i, c in enumerate(candles):
        if i == 0:
            out.append(c.high - c.low)
        else:
            pc = candles[i - 1].close
            out.append(max(c.high - c.low, abs(c.high - pc), abs(c.low - pc)))
    return out


def rma(values: list[float], length: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    if len(values) < length:
        return out
    current = sum(values[:length]) / length
    out[length - 1] = current
    for i in range(length, len(values)):
        current = (current * (length - 1) + values[i]) / length
        out[i] = current
    return out


def pine_leg_values(candles: list[Candle], length: int) -> list[int]:
    n = len(candles)
    legs = [0] * n
    state = 0
    highs = [c.high for c in candles]
    lows = [c.low for c in candles]
    for i in range(n):
        if i >= length:
            p = i - length
            rh = max(highs[i - length + 1:i + 1])
            rl = min(lows[i - length + 1:i + 1])
            new_high = highs[p] > rh
            new_low = lows[p] < rl
            if new_high:
                state = 0
            elif new_low:
                state = 1
        legs[i] = state
    return legs


def pine_pivot_levels(candles: list[Candle], length: int):
    legs = pine_leg_values(candles, length)
    highs = [c.high for c in candles]
    lows = [c.low for c in candles]
    out_high = [None] * len(candles)
    out_low = [None] * len(candles)
    ph = pl = None
    previous_leg = legs[0] if legs else 0
    for i in range(1, len(candles)):
        if legs[i] != previous_leg:
            candidate = i - length
            if candidate >= 0:
                if legs[i] == 1:
                    pl = lows[candidate]
                else:
                    ph = highs[candidate]
        previous_leg = legs[i]
        out_high[i] = ph
        out_low[i] = pl
    if out_high:
        out_high[0] = out_low[0] = None
    return out_high, out_low


def emit_event(events: list[dict], symbol: str, tf: str, event: str,
               block: OrderBlock, candles: list[Candle], index: int,
               detail: str = ""):
    c = candles[index]
    event_close_ms = c.time + TIMEFRAMES[tf] - 1
    created_close_ms = candles[block.created_index].time + TIMEFRAMES[tf] - 1
    low, high = bounds(block)
    events.append({
        "symbol": symbol, "timeframe": tf, "event": event,
        "direction": ("BUY" if block.bias == 1 else "SELL"),
        "box_type": block.kind, "box_id": block.box_id,
        "event_index": index, "event_candle_open_time_ms": c.time,
        "event_time_ms": event_close_ms,
        "event_time_tehran": iso_tehran(event_close_ms), "event_time_utc": iso_utc(event_close_ms),
        "box_low": low, "box_high": high, "raw_bar_high": block.bar_high,
        "raw_bar_low": block.bar_low, "source_index": block.source_index,
        "created_index": block.created_index,
        "created_time_tehran": iso_tehran(created_close_ms),
        "detail": detail,
    })


def replay_one(symbol: str, tf: str, candles: list[Candle], window_start: int):
    """Streaming replay of the exact Internal and Swing OB state machines."""
    if len(candles) < ATR_LENGTH + 2:
        raise ValueError(f"Only {len(candles)} candles; need at least {ATR_LENGTH + 2}")
    atr = rma(true_ranges(candles), ATR_LENGTH)
    parsed_high, parsed_low = [], []
    for i, c in enumerate(candles):
        hv = atr[i] is not None and (c.high - c.low) >= 2.0 * atr[i]
        # Preserve the source code's deliberate parsedHigh/parsedLow swap.
        parsed_high.append(c.low if hv else c.high)
        parsed_low.append(c.high if hv else c.low)

    legs_by_kind = {
        "internal": pine_leg_values(candles, INTERNAL_LENGTH),
        "swing": pine_leg_values(candles, SWING_LENGTH),
    }
    swing_high, swing_low = pine_pivot_levels(candles, SWING_LENGTH)

    states = {}
    for kind, length in (("internal", INTERNAL_LENGTH), ("swing", SWING_LENGTH)):
        states[kind] = {
            "length": length, "legs": legs_by_kind[kind],
            "previous_leg": legs_by_kind[kind][0],
            "pivot_high": None, "pivot_low": None,
            "pivot_high_index": -1, "pivot_low_index": -1,
            "pivot_high_crossed": False, "pivot_low_crossed": False,
            "active": [], "display_open": {},
        }

    all_blocks: list[OrderBlock] = []
    events: list[dict] = []
    start_index = next((i for i, c in enumerate(candles) if c.time >= window_start), None)
    if start_index is None:
        raise ValueError("72-hour window is outside the returned candle history")
    if start_index < ATR_LENGTH:
        raise ValueError(f"Warm-up before 72-hour window is only {start_index} candles")

    for i in range(1, len(candles)):
        c = candles[i]
        for kind in ("internal", "swing"):
            st = states[kind]
            length = st["length"]
            legs = st["legs"]
            if legs[i] != st["previous_leg"]:
                candidate = i - length
                if candidate >= 0:
                    if legs[i] == 1:
                        st["pivot_low"] = candles[candidate].low
                        st["pivot_low_index"] = candidate
                        st["pivot_low_crossed"] = False
                    else:
                        st["pivot_high"] = candles[candidate].high
                        st["pivot_high_index"] = candidate
                        st["pivot_high_crossed"] = False
            st["previous_leg"] = legs[i]

            ph, pl = st["pivot_high"], st["pivot_low"]
            high_extra = (kind != "internal" or (
                ph is not None and swing_high[i] is not None and ph != swing_high[i]
            ))
            low_extra = (kind != "internal" or (
                pl is not None and swing_low[i] is not None and pl != swing_low[i]
            ))

            if (high_extra and ph is not None and not st["pivot_high_crossed"]
                    and candles[i - 1].close <= ph and c.close > ph):
                st["pivot_high_crossed"] = True
                if i > st["pivot_high_index"]:
                    src = min(range(max(0, st["pivot_high_index"]), i),
                              key=lambda j: parsed_low[j])
                    b = OrderBlock(
                        f"{tf}:{symbol}:{kind}:{i}:{src}:BUY", kind,
                        parsed_high[src], parsed_low[src], 1, src, i
                    )
                    st["active"].insert(0, b)
                    all_blocks.append(b)
                    emit_event(events, symbol, tf, "box_created", b, candles, i,
                               "Bullish structure break; source candle is extremal parsedLow")
                    if len(st["active"]) > MAX_ACTIVE:
                        dropped = st["active"].pop()
                        dropped.invalidated_index = i
                        emit_event(events, symbol, tf, "box_capacity_evicted", dropped,
                                   candles, i, "Removed by SMC_MAX_ACTIVE_OBS=100")

            if (low_extra and pl is not None and not st["pivot_low_crossed"]
                    and candles[i - 1].close >= pl and c.close < pl):
                st["pivot_low_crossed"] = True
                if i > st["pivot_low_index"]:
                    src = max(range(max(0, st["pivot_low_index"]), i),
                              key=lambda j: parsed_high[j])
                    b = OrderBlock(
                        f"{tf}:{symbol}:{kind}:{i}:{src}:SELL", kind,
                        parsed_high[src], parsed_low[src], -1, src, i
                    )
                    st["active"].insert(0, b)
                    all_blocks.append(b)
                    emit_event(events, symbol, tf, "box_created", b, candles, i,
                               "Bearish structure break; source candle is extremal parsedHigh")
                    if len(st["active"]) > MAX_ACTIVE:
                        dropped = st["active"].pop()
                        dropped.invalidated_index = i
                        emit_event(events, symbol, tf, "box_capacity_evicted", dropped,
                                   candles, i, "Removed by SMC_MAX_ACTIVE_OBS=100")

            # Match source-code HIGHLOW mitigation: strict > / <, same candle.
            survivors = []
            for b in st["active"]:
                invalid = ((b.bias == -1 and c.high > b.bar_high) or
                           (b.bias == 1 and c.low < b.bar_low))
                if invalid:
                    b.invalidated_index = i
                    emit_event(events, symbol, tf, "box_invalidated", b, candles, i,
                               "Strict HIGHLOW mitigation")
                else:
                    survivors.append(b)
            st["active"] = survivors

            # Scanner displays only the newest five active boxes of each kind.
            visible_now = st["active"][:DISPLAY_COUNT]
            visible_ids = {b.box_id for b in visible_now}

            # The live scanner first finds the earliest post-creation close
            # beyond each box, then reports it only if that candle is the
            # current scan candle and the box is among the currently displayed
            # five. Mark hidden first-breaks too, so a box that later re-enters
            # the display cannot generate a delayed/false alert.
            for b in st["active"]:
                if i > b.created_index and b.breakout_index is None:
                    low, high = bounds(b)
                    broken = (b.bias == 1 and c.close > high) or (
                        b.bias == -1 and c.close < low
                    )
                    if broken:
                        b.breakout_index = i
                        if b.box_id in visible_ids:
                            emit_event(events, symbol, tf, "breakout", b, candles, i,
                                       "First post-creation closed candle beyond box boundary")

            for b in visible_now:
                if b.box_id not in st["display_open"]:
                    st["display_open"][b.box_id] = i
            for box_id, seg_start in list(st["display_open"].items()):
                if box_id not in visible_ids:
                    block = next(x for x in all_blocks if x.box_id == box_id)
                    block.display_segments.append([seg_start, i - 1])
                    del st["display_open"][box_id]

    for kind, st in states.items():
        for box_id, seg_start in list(st["display_open"].items()):
            block = next(x for x in all_blocks if x.box_id == box_id)
            block.display_segments.append([seg_start, len(candles) - 1])
            del st["display_open"][box_id]

    # Only events inside the exact 72-hour chart window are reported.
    start_index = next(i for i, c in enumerate(candles) if c.time >= window_start)
    window_end = candles[-1].time + TIMEFRAMES[tf] - 1
    filtered_events = [e for e in events if window_start <= e["event_time_ms"] <= window_end]
    visible_candles = candles[start_index:]
    # PDF requirement: draw ONLY boxes whose first valid breakout was
    # actually emitted inside the 72-hour window. Do not plot untouched,
    # merely active, or hidden boxes. Keep each qualifying box visible only
    # from its displayed creation/entry segment through the breakout candle.
    emitted_breakout_ids = {
        e["box_id"] for e in filtered_events if e["event"] == "breakout"
    }
    visible_blocks = []
    for b in all_blocks:
        if b.box_id not in emitted_breakout_ids or b.breakout_index is None:
            continue
        segs = []
        for a, z in b.display_segments:
            aa = max(a, start_index)
            zz = min(z, b.breakout_index, len(candles) - 1)
            if aa <= zz:
                segs.append([aa - start_index, zz - start_index])
        if segs:
            visible_blocks.append((b, segs))
    return visible_candles, visible_blocks, filtered_events, len(candles), start_index


def throttle():
    global _next_request_at
    with _request_lock:
        now = time.monotonic()
        delay = _next_request_at - now
        if delay > 0:
            time.sleep(delay)
        _next_request_at = time.monotonic() + REQUEST_SPACING


def get_json(url: str, params=None):
    for attempt in range(6):
        throttle()
        try:
            response = requests.get(url, params=params, timeout=30,
                                    headers={"User-Agent": "Scanner-1-SMC-Replay/1.0"})
            if response.status_code in (418, 429):
                wait = float(response.headers.get("Retry-After", 2 ** attempt))
                time.sleep(min(max(wait, 1), 60))
                continue
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError):
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError("Bitget request retry limit exceeded")


def get_universe():
    payload = get_json(f"{BASE_URL}/api/v2/mix/market/contracts", {
        "productType": "USDT-FUTURES"
    })
    if payload.get("code") != "00000":
        raise RuntimeError(f"Bitget contract-list error: {payload}")
    symbols = []
    for item in payload.get("data", []):
        if (item.get("symbolStatus") == "normal"
                and item.get("symbolType") == "perpetual"
                and item.get("quoteCoin") == "USDT"
                and "USDT" in item.get("supportMarginCoins", ["USDT"])):
            symbols.append(item["symbol"])
    # User scope: Bitcoin only. Keep official contract validation,
    # but never expand this replay to the full market universe.
    if "BTCUSDT" not in symbols:
        raise RuntimeError("BTCUSDT perpetual contract is not active on Bitget")
    return ["BTCUSDT"]


def window_for(tf: str):
    interval = TIMEFRAMES[tf]
    anchor_ms = int(ANCHOR_UTC.timestamp() * 1000)
    last_open = (anchor_ms // interval) * interval - interval
    bars = (72 * 60 * 60 * 1000) // interval
    start_open = last_open - (bars - 1) * interval
    end_close = last_open + interval - 1
    return start_open, end_close, bars, last_open


def fetch_symbol_tf(symbol: str, tf: str, end_close: int):
    payload = get_json(f"{BASE_URL}/api/v2/mix/market/candles", {
        "symbol": symbol, "productType": "USDT-FUTURES",
        "granularity": BITGET_GRANULARITIES[tf],
        "limit": LIMIT, "endTime": end_close + 1
    })
    if payload.get("code") != "00000":
        raise RuntimeError(f"Bitget kline error for {symbol} {tf}: {payload}")
    rows = payload.get("data", [])
    interval = TIMEFRAMES[tf]
    candles = [
        Candle(int(r[0]), float(r[1]), float(r[2]), float(r[3]),
               float(r[4]), float(r[5]))
        for r in rows if int(r[0]) + interval - 1 <= end_close
    ]
    candles.sort(key=lambda c: c.time)
    if not candles:
        raise ValueError("No closed candles returned")
    interval = TIMEFRAMES[tf]
    # Mirror the live engine's newest-contiguous-segment policy.
    last_gap = 0
    for i in range(1, len(candles)):
        if candles[i].time - candles[i - 1].time != interval:
            last_gap = i
    if last_gap:
        candles = candles[last_gap:]
    start, _, bars, last_open = window_for(tf)
    first_window = next((i for i, c in enumerate(candles) if c.time >= start), None)
    if first_window is None:
        raise ValueError(f"History does not reach window start {start}")
    if first_window < ATR_LENGTH:
        raise ValueError(f"Only {first_window} warm-up candles before window; need {ATR_LENGTH}")
    if len(candles) - first_window < bars:
        raise ValueError(f"Only {len(candles)-first_window} window candles; expected {bars}")
    if candles[-1].time != last_open:
        raise ValueError(f"Latest closed candle is {candles[-1].time}; expected {last_open}")
    return candles


def write_csv(path: Path, rows: list[dict], fieldnames=None):
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else ["no_data"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt_price(v: float) -> str:
    if v >= 1000: return f"{v:,.2f}"
    if v >= 1: return f"{v:.4f}"
    if v >= 0.01: return f"{v:.6f}"
    return f"{v:.8f}"


def draw_page(pdf: PdfPages, symbol: str, tf: str, candles: list[Candle],
              boxes: list[tuple[OrderBlock, list[list[int]]]], events: list[dict],
              error: str | None = None):
    fig, ax = plt.subplots(figsize=(16, 8.5), dpi=110)
    try:
        if error:
            ax.axis("off")
            ax.text(0.5, 0.57, f"{symbol} | {tf}", ha="center", va="center",
                    fontsize=18, fontweight="bold", transform=ax.transAxes)
            ax.text(0.5, 0.43, "DATA NOT AVAILABLE", ha="center", va="center",
                    color="crimson", fontsize=15, transform=ax.transAxes)
            ax.text(0.5, 0.32, error[:240], ha="center", va="center",
                    wrap=True, fontsize=9, transform=ax.transAxes)
            pdf.savefig(fig, bbox_inches="tight")
            return

        xs = list(range(len(candles)))
        for x, c in zip(xs, candles):
            color = "#159447" if c.close >= c.open else "#d93636"
            ax.vlines(x, c.low, c.high, color=color, linewidth=0.7, zorder=3)
            bottom = min(c.open, c.close)
            height = max(abs(c.close - c.open), max((c.high-c.low)*0.001, 1e-12))
            ax.add_patch(patches.Rectangle((x-0.31, bottom), 0.62, height,
                                           facecolor=color, edgecolor=color,
                                           linewidth=0.4, zorder=4))
        for b, segments in boxes:
            low, high = bounds(b)
            color = "#1687ff" if b.bias == 1 else "#e53935"
            for j, (a, z) in enumerate(segments):
                ax.add_patch(patches.Rectangle((a-0.35, low), max(0.7, z-a+0.7),
                                               high-low, facecolor=color,
                                               edgecolor=color, alpha=0.13,
                                               linewidth=0.8, zorder=1))
                if j == 0:
                    ax.text(a+0.2, high, f"{b.kind} {'BUY' if b.bias==1 else 'SELL'}",
                            fontsize=5.8, color=color, va="bottom", zorder=5)
            if b.breakout_index is not None:
                # The breakout marker is included only when it falls in the displayed window.
                event = next((e for e in events if e["box_id"] == b.box_id
                              and e["event"] == "breakout"), None)
                if event:
                    bx = next((i for i, c in enumerate(candles)
                               if c.time == event["event_candle_open_time_ms"]), None)
                    if bx is not None:
                        marker = "^" if b.bias == 1 else "v"
                        ax.scatter([bx], [candles[bx].close], marker=marker, s=52,
                                   color=color, edgecolors="black", linewidths=0.35,
                                   zorder=8)
        tick_step = max(1, len(candles) // 12)
        tick_pos = list(range(0, len(candles), tick_step))
        tick_labels = [
            datetime.fromtimestamp(candles[i].time / 1000, timezone.utc)
            .astimezone(TEHRAN).strftime("%m-%d %H:%M")
            for i in tick_pos
        ]
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_labels, rotation=35, ha="right", fontsize=7)
        breakouts = [e for e in events if e["event"] == "breakout"]
        buy = sum(e["direction"] == "BUY" for e in breakouts)
        sell = sum(e["direction"] == "SELL" for e in breakouts)
        ax.set_title(f"{symbol} | {tf} | 72h closed candles | SMC OB | "
                     f"Breakouts BUY {buy} / SELL {sell} | Tehran time",
                     fontsize=11, fontweight="bold")
        ax.set_ylabel("Price (USDT)")
        ax.grid(True, alpha=0.2, linestyle="--")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt_price(v)))
        ax.set_xlim(-1, len(candles))
        pdf.savefig(fig, bbox_inches="tight")
    finally:
        plt.close(fig)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(exist_ok=True)
    symbols = get_universe()
    LOG.info("Loaded %d requested symbol(s): BTCUSDT only", len(symbols))
    if not symbols:
        raise RuntimeError("Bitget returned an empty USDT-M perpetual universe")

    all_events, hourly, symbol_stats, quality = [], [], [], []
    for tf in TIMEFRAMES:
        start_ms, end_ms, expected_bars, last_open = window_for(tf)
        LOG.info("%s: window %s through %s (%d candles)", tf,
                 iso_tehran(start_ms), iso_tehran(last_open), expected_bars)
        fetched, errors = {}, {}
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(fetch_symbol_tf, s, tf, end_ms): s for s in symbols}
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    fetched[symbol] = future.result()
                except Exception as exc:
                    errors[symbol] = f"{type(exc).__name__}: {exc}"
        LOG.info("%s: fetched %d/%d symbols; failures=%d",
                 tf, len(fetched), len(symbols), len(errors))

        pdf_path = OUT / f"Scanner1_SMC_{tf}_72h_Bitget.pdf"
        with PdfPages(pdf_path) as pdf:
            for n, symbol in enumerate(symbols, 1):
                if symbol in errors:
                    err = errors[symbol]
                    quality.append({"symbol": symbol, "timeframe": tf, "status": "FAILED",
                                    "reason": err, "candles": 0, "window_candles": 0})
                    draw_page(pdf, symbol, tf, [], [], [], err)
                    symbol_stats.append({"symbol": symbol, "timeframe": tf,
                                         "status": "FAILED", "buy_breakouts": 0,
                                         "sell_breakouts": 0, "boxes_created": 0,
                                         "boxes_invalidated": 0})
                    continue
                try:
                    candles = fetched[symbol]
                    visible, boxes, events, total_count, start_index = replay_one(
                        symbol, tf, candles, start_ms
                    )
                    all_events.extend(events)
                    breaks = [e for e in events if e["event"] == "breakout"]
                    for e in breaks:
                        hour = datetime.fromtimestamp(
                            e["event_time_ms"] / 1000, timezone.utc
                        ).astimezone(TEHRAN).strftime("%Y-%m-%d %H:00")
                        hourly.append({"timeframe": tf, "tehran_hour": hour,
                                       "direction": e["direction"], "count": 1,
                                       "symbol": symbol, "box_type": e["box_type"],
                                       "event_time_tehran": e["event_time_tehran"]})
                    created = sum(e["event"] == "box_created" for e in events)
                    invalidated = sum(e["event"] == "box_invalidated" for e in events)
                    symbol_stats.append({
                        "symbol": symbol, "timeframe": tf, "status": "OK",
                        "buy_breakouts": sum(e["direction"] == "BUY" for e in breaks),
                        "sell_breakouts": sum(e["direction"] == "SELL" for e in breaks),
                        "boxes_created": created, "boxes_invalidated": invalidated,
                    })
                    quality.append({"symbol": symbol, "timeframe": tf, "status": "OK",
                                    "reason": "", "candles": total_count,
                                    "window_candles": len(visible),
                                    "warmup_candles": start_index})
                    draw_page(pdf, symbol, tf, visible, boxes, events)
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                    quality.append({"symbol": symbol, "timeframe": tf, "status": "REPLAY_FAILED",
                                    "reason": err, "candles": len(fetched[symbol]),
                                    "window_candles": 0})
                    draw_page(pdf, symbol, tf, [], [], [], err)
                    symbol_stats.append({"symbol": symbol, "timeframe": tf,
                                         "status": "REPLAY_FAILED", "buy_breakouts": 0,
                                         "sell_breakouts": 0, "boxes_created": 0,
                                         "boxes_invalidated": 0})
                if n % 50 == 0:
                    LOG.info("%s chart pages rendered: %d/%d", tf, n, len(symbols))

    write_csv(OUT / "all_smc_events.csv", all_events)
    write_csv(OUT / "breakouts_by_tehran_hour.csv", hourly)
    grouped = {}
    for row in hourly:
        key = (row["timeframe"], row["tehran_hour"], row["direction"])
        grouped[key] = grouped.get(key, 0) + 1
    hourly_aggregate = [
        {"timeframe": key[0], "tehran_hour": key[1], "direction": key[2], "breakout_count": count}
        for key, count in sorted(grouped.items())
    ]
    write_csv(OUT / "hourly_breakout_aggregation.csv", hourly_aggregate,
              ["timeframe", "tehran_hour", "direction", "breakout_count"])
    write_csv(OUT / "symbol_timeframe_summary.csv", symbol_stats)
    write_csv(OUT / "data_quality.csv", quality)

    totals = []
    for tf in TIMEFRAMES:
        rows = [e for e in all_events if e["timeframe"] == tf and e["event"] == "breakout"]
        totals.append({
            "timeframe": tf,
            "buy_breakouts": sum(e["direction"] == "BUY" for e in rows),
            "sell_breakouts": sum(e["direction"] == "SELL" for e in rows),
            "total_breakouts": len(rows),
            "box_created_events": sum(e["event"] == "box_created" for e in all_events if e["timeframe"] == tf),
            "box_invalidated_events": sum(e["event"] == "box_invalidated" for e in all_events if e["timeframe"] == tf),
            "symbols_ok": sum(x["timeframe"] == tf and x["status"] == "OK" for x in quality),
            "symbols_failed": sum(x["timeframe"] == tf and x["status"] != "OK" for x in quality),
        })
    write_csv(OUT / "timeframe_totals.csv", totals)

    readme = [
        "Scanner-1 SMC 72-hour candle-by-candle replay",
        "Market data: Bitget BTCUSDT USDT-M perpetual only (symbolStatus=normal, symbolType=perpetual).",
        "This is NOT Kraken historical data. It replays Scanner-1 SMC logic on Bitget candles.",
        f"Replay anchor: {ANCHOR_UTC.isoformat()}",
        "Only fully closed candles are used. Each timeframe has exactly 72 hours of chart candles when data is complete.",
        "At least 200 warm-up candles are required before the 72-hour window.",
        "SMC: Internal length 5, Swing length 50, ATR 200, active cap 100, display newest 5 per kind.",
        "FVG disabled. Internal confluence uses the 50-bar swing pivot, as in the live engine.",
        "PDF charts draw ONLY boxes with a valid emitted breakout inside the 72-hour window; each is shown only from its displayed active segment(s) through its breakout candle. All other boxes are omitted.",
        "Breakout = first post-creation fully closed candle with close beyond the box boundary while the box remains active and displayed.",
        "All report timestamps are Tehran time (Asia/Tehran); UTC timestamps are also included in all_smc_events.csv.",
        "PDF files contain only BTCUSDT, one page for each timeframe. Failed/missing data is marked on the corresponding page.",
    ]
    (OUT / "README.txt").write_text("\n".join(readme) + "\n", encoding="utf-8")
    LOG.info("Replay completed. Output files: %s", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
