"""Verify the data conventions the Index Scalp lane depends on, for all three indices. Run it during market hours
with the app's Upstox env; it prints PASS / WARN / FAIL per check and the number of Upstox calls it made.

    python scripts/verify_index_scalp_feeds.py

Checks per index:
  1. index 5-minute bars: first bar of today is 09:15 (timestamps are bar START), spacing is 5 minutes, no gaps,
     last completed bar is recent;
  2. futures: a contract resolves, its expiry is the nearest one, its bars share the index bars' timestamps, and
     its close is within a sane basis of the index (a wrong contract / name mismatch shows up here -- SENSEX has
     failed this before);
  3. options: nearest expiry and days to it, the chain's own underlying agrees with the index, and a near-ATM
     strike has bid / ask / ltp / OI / volume / delta (the fields the contract picker needs);
  4. API usage: calls made by this check (the lane itself makes <= 9 per refresh).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd


def _p(level: str, index: str, msg: str) -> None:
    print(f"[{level:4}] {index:9} {msg}")


def main() -> int:
    from utils import upstox_client as uc
    from utils.index_scalp import BAR, DEFAULT_SETTINGS, _completed, _today, check_feeds
    from utils.nse_calendar import calendar_days_to_expiry
    from utils.time_utils import now_ist
    from utils.upstox_budget import BUDGET, critical

    now = now_ist().replace(tzinfo=None)
    bad = 0
    before = BUDGET.usage()["counts"][1800]
    with critical():
        for index in DEFAULT_SETTINGS.indices:
            key = uc._INDEX_INSTRUMENT_KEYS.get(index)
            idx = uc._fetch_intraday_candles(key, unit="minutes", interval="5") if key else pd.DataFrame()
            td = _today(_completed(idx, now), now.date())
            if td.empty:
                _p("FAIL", index, "no completed index bars today (market closed, token, or API refused)"); bad += 1
                continue
            first = td.index[0]
            _p("PASS" if first.strftime("%H:%M") == "09:15" else "WARN", index,
               f"first bar {first:%H:%M} (bar-START convention expects 09:15), {len(td)} bars, last {td.index[-1]:%H:%M}")
            gaps = int((td.index[-1] - first) / BAR) + 1 - len(td)
            _p("PASS" if gaps == 0 else "WARN", index, f"{gaps} missing 5-minute bars today")
            fkey = uc.resolve_futures_instrument_key(index)
            if not fkey:
                _p("FAIL", index, "no futures contract resolved -- VWAP vote will always be off"); bad += 1
            else:
                fut = uc._fetch_intraday_candles(fkey, unit="minutes", interval="5")
                fexp = uc.resolve_futures_instrument_expiry(index)
                feed = check_feeds(td, fut, now, DEFAULT_SETTINGS)
                _p("PASS" if feed["fut_today"] is not None else "FAIL", index,
                   f"futures {fkey} expiry {fexp}; checks {feed['checks']}"
                   + (f"; NOTE {feed['vwap_note']}" if feed["vwap_note"] else ""))
                bad += feed["fut_today"] is None
            expiry = uc.fetch_nearest_expiry(index)
            if not expiry:
                _p("FAIL", index, "no option expiry returned"); bad += 1
                continue
            rows = uc._get_option_chain_with_retry(key, expiry) or []
            if not rows:
                _p("FAIL", index, f"empty option chain for {expiry}"); bad += 1
                continue
            spots = sorted(float(r["underlying_spot_price"]) for r in rows if r.get("underlying_spot_price"))
            cs = spots[len(spots) // 2] if spots else None
            ref = float(td["close"].iloc[-1])
            div = abs(cs / ref - 1) * 100 if cs else None
            _p("PASS" if div is not None and div <= DEFAULT_SETTINGS.max_spot_divergence_pct else "WARN", index,
               f"expiry {expiry} ({calendar_days_to_expiry(expiry)}d); chain underlying {cs} vs bar close {ref} "
               f"({'n/a' if div is None else f'{div:.3f}%'})")
            atm = min(rows, key=lambda r: abs(float(r["strike_price"]) - ref))
            for leg in ("call_options", "put_options"):
                md = (atm.get(leg) or {}).get("market_data") or {}
                g = (atm.get(leg) or {}).get("option_greeks") or {}
                need = {k: md.get(k) for k in ("ltp", "bid_price", "ask_price", "oi", "volume")}
                need["delta"] = g.get("delta")
                miss = [k for k, v in need.items() if v in (None, 0)]
                _p("PASS" if not miss else "WARN", index, f"ATM {atm['strike_price']} {leg}: {need}"
                   + (f"  MISSING/ZERO: {miss}" if miss else ""))
    used = BUDGET.usage()["counts"][1800] - before
    print(f"\nUpstox calls made by this check: ~{used} (the lane itself uses <= 9 per refresh)")
    print("RESULT:", "ALL CLEAR" if bad == 0 else f"{bad} blocking problem(s) -- fix before relying on the lane")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
