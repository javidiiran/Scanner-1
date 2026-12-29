from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

import services.smc_breakout as smc
from services.market_data import get_candles
from config import BTC_SYMBOL

TF = "30m"
INTERVAL_MS = 30 * 60 * 1000
VISIBLE_CANDLES = 144
HISTORY_LIMIT = 420
TEHRAN = ZoneInfo("Asia/Tehran")


def to_candle(row):
    return smc.Candle(
        time=int(row["time"]),
        open=float(row["open"]),
        high=float(row["high"]),
        low=float(row["low"]),
        close=float(row["close"]),
        volume=float(row.get("volume", 0.0) or 0.0),
    )


def fmt_time(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).astimezone(TEHRAN)


def load_history():
    rows = get_candles(
        symbol=BTC_SYMBOL,
        timeframe=TF,
        limit=HISTORY_LIMIT,
        closed_only=True,
    )
    candles = [to_candle(row) for row in rows]
    candles.sort(key=lambda c: c.time)
    unique = {c.time: c for c in candles}
    candles = list(sorted(unique.values(), key=lambda c: c.time))

    # Match the live motor's newest-contiguous-segment rule.
    gaps = [
        i for i in range(1, len(candles))
        if candles[i].time - candles[i - 1].time != INTERVAL_MS
    ]
    if gaps:
        candles = candles[gaps[-1]:]

    required = VISIBLE_CANDLES + smc.SMC_OB_ATR_LENGTH + 1
    if len(candles) < required:
        raise RuntimeError(
            f"Need at least {required} contiguous closed 30m candles "
            f"for 144 visible bars plus SMC warm-up; got {len(candles)}"
        )
    return candles


def replay(candles):
    # Replay the exact Scanner-1 SMC box builder one closed candle at a time.
    # Historical export must inspect every active OB, not the live chart's
    # newest-five display subset. The engine's 100-OB safety cap is retained.
    smc.SMC_OB_DISPLAY_COUNT = smc.SMC_MAX_ACTIVE_OBS
    records = {}
    report_events = []
    cooldown_until = 0
    last_alerted_event = None

    first_index = max(smc.SMC_OB_ATR_LENGTH + 1, 1)
    for i in range(first_index, len(candles)):
        prefix = candles[: i + 1]
        active_boxes = smc.build_all_smc_boxes(prefix)
        candidates = []

        for kind, block in active_boxes:
            key = (
                kind,
                int(block.bias),
                int(block.source_index),
                int(block.created_index),
            )
            low, high = smc.ob_price_bounds(block)
            rec = records.get(key)
            if rec is None:
                rec = {
                    "kind": kind,
                    "bias": int(block.bias),
                    "source_index": int(block.source_index),
                    "created_index": int(block.created_index),
                    "low": float(low),
                    "high": float(high),
                    "last_seen": i,
                    "breakout_index": None,
                    "direction": None,
                    "report": False,
                }
                records[key] = rec
            else:
                rec["last_seen"] = i

            # A box cannot break on its own creation candle.
            if rec["breakout_index"] is None and i > rec["created_index"]:
                candle = candles[i]
                direction = None
                if rec["bias"] == 1 and candle.close > rec["high"]:
                    direction = "BUY"
                elif rec["bias"] == -1 and candle.close < rec["low"]:
                    direction = "SELL"

                if direction:
                    rec["breakout_index"] = i
                    rec["direction"] = direction
                    distance = (
                        candle.close - rec["high"]
                        if direction == "BUY"
                        else rec["low"] - candle.close
                    )
                    event_id = (
                        f'{kind}:{rec["bias"]}:'
                        f'{candles[rec["source_index"]].time}:'
                        f'{candles[rec["created_index"]].time}:'
                        f'{candle.time}'
                    )
                    candidates.append({
                        "record": rec,
                        "direction": direction,
                        "distance": float(distance),
                        "creation_time": candles[rec["created_index"]].time,
                        "candle_time": candle.time,
                        "event_id": event_id,
                    })

        # Mirror _scan_symbol's one-event-per-cycle selection and BTC's
        # 60-minute cooldown / duplicate suppression.
        if candidates:
            candidates.sort(
                key=lambda e: (e["distance"], -e["creation_time"])
            )
            selected = candidates[0]
            event_close_time = selected["candle_time"] + INTERVAL_MS
            if (
                event_close_time >= cooldown_until
                and selected["event_id"] != last_alerted_event
            ):
                selected["record"]["report"] = True
                report_events.append({
                    "index": i,
                    "kind": selected["record"]["kind"],
                    "direction": selected["direction"],
                    "event_id": selected["event_id"],
                    "time": selected["candle_time"],
                })
                last_alerted_event = selected["event_id"]
                cooldown_until = event_close_time + smc.SMC_ALERT_COOLDOWN_MS

    return list(records.values()), report_events


def make_chart(candles, boxes, report_events, mode, output_dir):
    visible_start = len(candles) - VISIBLE_CANDLES
    visible = candles[visible_start:]
    if mode == "all":
        selected = [b for b in boxes if b["kind"] in ("internal", "swing")]
        title_kind = "ALL SMC BOXES & BREAKOUTS"
        filename = "BTC_SMC_30m_ALL_72H"
    elif mode == "swing":
        selected = [b for b in boxes if b["kind"] == "swing"]
        title_kind = "SWING ONLY — SMC BOXES & BREAKOUTS"
        filename = "BTC_SMC_30m_SWING_72H"
    else:
        selected = [b for b in boxes if b["kind"] == "internal"]
        title_kind = "INTERNAL ONLY — SMC BOXES & BREAKOUTS"
        filename = "BTC_SMC_30m_INTERNAL_72H"

    visible_boxes = [
        b for b in selected
        if b["last_seen"] >= visible_start
        and b["created_index"] < len(candles)
        and (
            b["breakout_index"] is None
            or b["breakout_index"] >= visible_start
            or b["last_seen"] >= visible_start
        )
    ]
    visible_breaks = [
        b for b in visible_boxes
        if b["breakout_index"] is not None
        and visible_start <= b["breakout_index"] < len(candles)
    ]
    visible_reports = [
        e for e in report_events
        if visible_start <= e["index"] < len(candles)
        and (mode == "all" or e["kind"] == mode)
    ]

    fig, ax = plt.subplots(figsize=(25, 12), dpi=160)
    try:
        # Draw boxes first so the candles and breakout markers remain visible.
        for b in visible_boxes:
            x0 = max(b["created_index"], visible_start) - visible_start - 0.45
            end = b["breakout_index"] if b["breakout_index"] is not None else b["last_seen"]
            x1 = min(end, len(candles) - 1) - visible_start + 0.45
            if x1 < 0 or x0 >= VISIBLE_CANDLES or x1 < x0:
                continue
            bullish = b["bias"] == 1
            color = "#1687ff" if bullish else "#e53935"
            linestyle = "-" if b["kind"] == "swing" else "--"
            ax.add_patch(Rectangle(
                (x0, b["low"]),
                max(0.65, x1 - x0),
                b["high"] - b["low"],
                facecolor=color,
                edgecolor=color,
                linewidth=2.2 if b["kind"] == "swing" else 1.7,
                linestyle=linestyle,
                alpha=0.34 if b["kind"] == "swing" else 0.25,
                zorder=1,
            ))
            if 0 <= x0 < VISIBLE_CANDLES:
                kind_label = "SW" if b["kind"] == "swing" else "IN"
                side = "Bull" if bullish else "Bear"
                ax.text(
                    x0 + 0.1, b["high"],
                    f"{kind_label} {side}",
                    fontsize=7.4, color=color, alpha=1.0, fontweight="bold",
                    va="bottom", zorder=5,
                )

        # Candlesticks from the exact 144 most recent closed Kraken bars.
        for x, candle in enumerate(visible):
            rising = candle.close >= candle.open
            color = "#159447" if rising else "#d93636"
            ax.vlines(x, candle.low, candle.high, color=color, linewidth=0.8, zorder=3)
            body_low = min(candle.open, candle.close)
            body_height = abs(candle.close - candle.open)
            if body_height == 0:
                body_height = max((candle.high - candle.low) * 0.0015, 1e-10)
            ax.add_patch(Rectangle(
                (x - 0.29, body_low), 0.58, body_height,
                facecolor=color, edgecolor=color, linewidth=0.55, zorder=4,
            ))

        # Mark every reconstructed first-close OB breakout.
        for b in visible_breaks:
            idx = b["breakout_index"] - visible_start
            candle = candles[b["breakout_index"]]
            buy = b["direction"] == "BUY"
            color = "#1687ff" if b["bias"] == 1 else "#e53935"
            ax.scatter(
                [idx], [candle.close],
                marker="^" if buy else "v",
                s=115, color=color, edgecolors="black",
                linewidths=1.1, zorder=8,
            )

        # Gold stars identify BTC events that would have passed the engine's
        # 60-minute BTC cooldown and duplicate-event guard in chronological replay.
        for event in visible_reports:
            idx = event["index"] - visible_start
            candle = candles[event["index"]]
            ax.scatter(
                [idx], [candle.close],
                marker="*", s=270, color="#f4b400",
                edgecolors="black", linewidths=1.25, zorder=10,
            )
            ax.annotate(
                f'BTC report {event["direction"]}',
                (idx, candle.close),
                xytext=(0, 15 if event["direction"] == "BUY" else -22),
                textcoords="offset points",
                ha="center", fontsize=8.5, fontweight="bold",
                color="#9a6700",
                arrowprops={"arrowstyle": "-", "color": "#9a6700", "lw": 0.6},
                zorder=11,
            )

        ticks = list(range(0, VISIBLE_CANDLES, 12))
        labels = [
            fmt_time(visible[i].time).strftime("%m-%d\n%H:%M")
            for i in ticks
        ]
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, fontsize=8)
        start_dt = fmt_time(visible[0].time)
        end_dt = fmt_time(visible[-1].time + INTERVAL_MS)
        ax.set_title(
            f"SCANNER 1 | BTC {TF} | {title_kind}\n"
            f"144 CLOSED CANDLES | {start_dt:%Y-%m-%d %H:%M} — "
            f"{end_dt:%Y-%m-%d %H:%M} Tehran | "
            f"Boxes: {len(visible_boxes)} | Breakouts: {len(visible_breaks)} | "
            f"BTC report triggers: {len(visible_reports)}",
            fontsize=14, fontweight="bold", pad=18,
        )
        ax.set_ylabel("BTC price (USD)")
        ax.set_xlabel("Time (Asia/Tehran)")
        ax.grid(True, alpha=0.20)
        ax.margins(x=0.01)

        legend = [
            Line2D([0], [0], color="#1687ff", lw=3, linestyle="-", label="Bullish OB / BUY"),
            Line2D([0], [0], color="#e53935", lw=3, linestyle="-", label="Bearish OB / SELL"),
            Line2D([0], [0], color="#444444", lw=1.5, linestyle="--", label="Internal box"),
            Line2D([0], [0], marker="^", color="w", markerfacecolor="#1687ff",
                   markeredgecolor="black", markersize=10, label="BUY breakout"),
            Line2D([0], [0], marker="v", color="w", markerfacecolor="#e53935",
                   markeredgecolor="black", markersize=10, label="SELL breakout"),
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#f4b400",
                   markeredgecolor="black", markersize=13, label="BTC report trigger (cooldown passed)"),
        ]
        ax.legend(handles=legend, loc="upper left", ncol=3, fontsize=8, framealpha=0.92)
        fig.tight_layout()

        pdf_path = os.path.join(output_dir, filename + ".pdf")
        png_path = os.path.join(output_dir, filename + ".png")
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        fig.savefig(png_path, format="png", dpi=180, bbox_inches="tight")
        return {
            "pdf": pdf_path,
            "png": png_path,
            "boxes": len(visible_boxes),
            "breakouts": len(visible_breaks),
            "reports": len(visible_reports),
        }
    finally:
        plt.close(fig)


def main():
    os.makedirs("output", exist_ok=True)
    candles = load_history()
    boxes, report_events = replay(candles)
    results = {
        "symbol": BTC_SYMBOL,
        "timeframe": TF,
        "visible_candles": VISIBLE_CANDLES,
        "history_candles_used_for_warmup_and_replay": len(candles),
        "visible_start_tehran": fmt_time(candles[-VISIBLE_CANDLES].time).isoformat(),
        "visible_end_tehran": fmt_time(candles[-1].time + INTERVAL_MS).isoformat(),
        "total_reconstructed_boxes": len(boxes),
        "total_reconstructed_report_triggers": len(report_events),
        "charts": {},
    }
    for mode in ("all", "swing", "internal"):
        results["charts"][mode] = make_chart(
            candles, boxes, report_events, mode, "output"
        )
    with open("output/summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
