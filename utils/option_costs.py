"""
utils/option_costs.py — what a long option round trip (buy, then sell) really costs on NSE.

Used to turn DORE's recorded outcomes (entry_locked -> last_premium) into the P&L a trader would have
booked. Gross P&L ignores every item below, so it overstates results, most on cheap premiums.

Statutory rates are Zerodha's published charges for NSE options as of December 2026 (STT changed on
1 April 2026). Brokerage is a flat fee per executed order, so its weight depends on order size: pass the
real quantity when you have it, otherwise `assumed_order_value` stands in for it.

Slippage is the part no broker lists. DORE prices off LTP, but a market buy fills near the ask and a
market sell near the bid, so each side gives up roughly half the bid/ask spread. DORE accepts spreads up
to 4% (premium_max_spread_pct), i.e. up to ~2% a side; the default here is 1% a side. Plans do not store
the spread they were entered at, so this is an assumption, not a measurement.

Exercise at expiry (0.15% STT on intrinsic value) is not modelled: DORE exits before expiry.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class OptionCostSettings:
    brokerage_per_order: float = 20.0         # ₹ flat per executed order
    stt_sell_pct: float = 0.15                 # % of premium turnover, sell side
    exchange_txn_pct: float = 0.03553          # % of premium turnover, NSE, both sides
    sebi_per_crore: float = 10.0               # ₹ per crore of turnover, both sides
    stamp_buy_pct: float = 0.003               # % of premium turnover, buy side
    gst_pct: float = 18.0                      # on brokerage + exchange + SEBI
    slippage_pct_per_side: float = 1.0         # % of premium lost to the spread on each fill
    assumed_order_value: float = 15000.0       # ₹ premium per order when the quantity is unknown


COST_DEFAULTS = OptionCostSettings()


def _valid(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None   # NaN -> None


def round_trip(entry_premium, exit_premium, quantity: Optional[float] = None,
               settings: OptionCostSettings = COST_DEFAULTS) -> Optional[dict]:
    """Cost breakdown in ₹ for buying at `entry_premium` and selling at `exit_premium` (per-unit
    prices, as DORE records them). None when the prices are unusable.

    exit_premium 0 means the option was left to expire worthless: no sell order, so no sell-side
    brokerage, STT or slippage."""
    entry, exit_ = _valid(entry_premium), _valid(exit_premium)
    if entry is None or exit_ is None or entry <= 0 or exit_ < 0:
        return None
    qty = _valid(quantity)
    if not qty or qty <= 0:
        qty = settings.assumed_order_value / entry

    slip = settings.slippage_pct_per_side / 100.0
    fill_buy = entry * (1 + slip)
    fill_sell = exit_ * (1 - slip)
    buy_value = fill_buy * qty
    sell_value = fill_sell * qty
    orders = 2 if exit_ > 0 else 1
    turnover = buy_value + sell_value

    brokerage = settings.brokerage_per_order * orders
    exchange = turnover * settings.exchange_txn_pct / 100.0
    sebi = turnover * settings.sebi_per_crore / 1e7
    gst = (brokerage + exchange + sebi) * settings.gst_pct / 100.0
    stt = sell_value * settings.stt_sell_pct / 100.0
    stamp = buy_value * settings.stamp_buy_pct / 100.0
    charges = brokerage + exchange + sebi + gst + stt + stamp
    slippage = (fill_buy - entry) * qty + (exit_ - fill_sell) * qty

    gross = (exit_ - entry) * qty
    net = sell_value - buy_value - charges
    outlay = buy_value + stamp + (brokerage + exchange + sebi + gst) / orders   # cash out at entry
    return {
        "quantity": qty,
        "gross_pnl": gross,
        "net_pnl": net,
        "charges": charges,
        "slippage": slippage,
        "total_cost": gross - net,
        "gross_pnl_pct": gross / (entry * qty) * 100.0,
        "net_pnl_pct": net / outlay * 100.0,
        "breakdown": {"brokerage": brokerage, "stt": stt, "exchange": exchange, "sebi": sebi,
                      "gst": gst, "stamp": stamp, "slippage": slippage},
    }


def net_pnl_pct(entry_premium, exit_premium, quantity: Optional[float] = None,
                settings: OptionCostSettings = COST_DEFAULTS) -> Optional[float]:
    """Net P&L % after charges and slippage, or None when the prices are unusable."""
    rt = round_trip(entry_premium, exit_premium, quantity, settings)
    return None if rt is None else rt["net_pnl_pct"]


def cost_drag_pct(entry_premium, exit_premium=None, quantity: Optional[float] = None,
                  settings: OptionCostSettings = COST_DEFAULTS) -> Optional[float]:
    """Percentage points a round trip loses to costs (gross % - net %). With no exit price, assumes a
    flat exit (exit = entry): the cost a trade has to earn back just to break even."""
    rt = round_trip(entry_premium, entry_premium if exit_premium is None else exit_premium,
                    quantity, settings)
    return None if rt is None else rt["gross_pnl_pct"] - rt["net_pnl_pct"]
