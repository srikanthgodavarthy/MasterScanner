"""utils/index_scalp.py -- intraday INDEX SCALP lane (NIFTY / BANKNIFTY / SENSEX).  [2026-12-22, SG request]
[2026-12-23 review pass: point-in-time bars, explicit signal state machine, entry windows with a stable time
 stop, index levels separated from premium estimates, execution-cost model, feed validation, replay support]

WHY THIS EXISTS
    DORE's options engine is a swing engine: direction from DAILY-bar EMA9/21 and futures structure, daily
    ATR, premium-%-of-ATR floors, exits sized in days. On 2026-12-22 NIFTY fell ~250 points and BANKNIFTY
    ~1,000 while every index candidate stayed CE and was rejected, so nothing was recommended. This lane reads
    the INTRADAY tape (5-minute bars) and gives CE and PE equal standing. It is independent of the swing
    engine: nothing here touches dore_options_plans, scoring, gates or the swing tables.

POINT IN TIME
    Only bars that have COMPLETED by `now` are used (bar start + 5 min <= now), for the index and the futures
    alike, so a live refresh and a historical replay at the same `now` see exactly the same data and the
    forming bar can never flicker a signal on or off. The opening range, EMA, ATR and VWAP are all causal
    series; nothing computed for an earlier bar can depend on a later one.

DIRECTION -- four votes (+1 / -1 / 0) per completed bar
    EMA   : EMA9 vs EMA21 (continuous across days), beyond a minimum gap (a fraction of 5m ATR)
    VWAP  : close vs today's session VWAP of the nearest futures contract (indices carry no volume). The vote is
            0 -- never stale -- when the futures feed is missing, stale, mis-aligned with the index bars, or
            too far from the index (wrong contract).
    ORB   : close beyond the first-15-minute high / low, evaluated only once the range is complete and only if
            the feed really starts at 09:15
    OPEN  : close vs today's open, beyond a neutral band
    CE needs a score >= +min_agree, PE <= -min_agree (with 3: at least three agreeing and none against).
    "Agreement n/4" is the count of votes on the selected side; it is not a probability.

SIGNAL STATE MACHINE (explicit, so "since", "age" and "reversals" mean one thing)
    * Entering a signal: one qualifying bar. `trend_since` is that bar's start.
    * Leaving it (state -> none): exit_bars consecutive bars that do not support the state.
    * Reversing it: reverse_bars consecutive qualifying bars the OTHER way; the new trend starts at the first of
      them. A single opposite bar neither flips the state nor leaves a live signal: the signal is shown only
      while the latest bar still supports it.
    * `reversals` counts direction changes (CE->PE, PE->CE, also through a quiet gap). `streaks` counts separate
      signal runs. The chop guard uses reversals, not streaks.

ENTRY WINDOWS AND THE TIME STOP -- anchored, never extended by a refresh
    [2026-12-29] The window decides when a signal may be minted. The minted TRADE has its own time stop,
    slot_end(mint time): 60 minutes, or 30 when minted at/after 14:30, never past 15:30.
    A running trend is offered as a fresh entry only inside an ENTRY WINDOW. A window opens on the first qualifying
    bar of a signal that could be acted on (`since`; never earlier than the first bar closing at/after
    earliest_entry, while `trend_since` keeps the true start of the trend) and re-opens inside a continuing trend after a PULLBACK: a bar whose
    range touches EMA9 against the trend (PE: high >= EMA9; CE: low <= EMA9) followed by a qualifying bar closing
    back beyond EMA9 in the trend direction, at least rearm_min_bars after the previous window opened. `since` is
    the start of the CURRENT window; the window ends at min(hard_exit, since + time_stop_bars x 5 min), derived from
    the completed bars alone, so refreshing cannot move it. When a window has run out and no pullback has
    re-armed the trend, the lane says so instead of offering a stale entry.

LEVELS
    * INDEX levels (stop 1.0x, T1 1.5x, T2 3.0x of 5m ATR, from the last completed close) are the rule.
    * PREMIUM stop / T1 / T2 are Black-Scholes repricing ESTIMATES (delta, gamma, theta; IV held flat).
      Execution grade D, or no delta / IV, means no signal. Probabilities come from a driftless model.
    * An unfilled opposing 5m fair value gap adjusts the underlying targets BEFORE the R:R gates (see
      apply_fvg_target_cap(), shared with replay). Usable room = distance to the near edge minus a buffer:
      T1 is kept, capped, or (below t1_min_atr) the setup is rejected; T2 is kept, capped, or (below
      t2_min_atr, or when T1 itself had to be capped) unavailable -- never a copy of T1. It does not change
      the four votes.
    * R:R is reported GROSS (estimated levels, no friction) and NET (entry at ask + slippage, exits after half
      the spread and slippage, percentage charges and, when the lot size is configured, flat brokerage). A
      signal needs both gross >= min_rr and net >= min_net_rr, computed with the chain's own delta; a contract
      with no delta does not qualify.
    * The first sighting of a window locks strike, ask and levels (in memory) so P&L has a fixed basis.
    * Quote freshness: Upstox option-chain market data carries no timestamp, so freshness is inferred -- the
      chain's own underlying price must agree with the latest index bar, and the last trade must sit near the
      bid/ask mid.

NOT BACKTESTED by default. utils/index_scalp_replay.py + scripts/replay_index_scalp.py replay the same functions
point-in-time over history and report CE and PE separately; run them before sizing anything. Thresholds are
judgement calls. Charge rates are ASSUMPTIONS -- check them against your broker's contract note.
"""
from __future__ import annotations

import copy
import logging
import math
import time as _clock
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta
from typing import Callable, Optional

import pandas as pd

from utils import option_analytics as oa

logger = logging.getLogger(__name__)

CE, PE = "CE", "PE"
BAR = timedelta(minutes=5)
WARMUP_CALENDAR_DAYS = 12       # history fetched before today; also bounds how far back an FVG is looked for
T2_UNAVAILABLE = "T2 unavailable — opposing FVG"


@dataclass(frozen=True)
class ScalpSettings:
    indices: tuple = ("NIFTY", "BANKNIFTY", "SENSEX")
    # -- direction
    atr_period: int = 14
    ema_fast: int = 9
    ema_slow: int = 21
    orb_minutes: int = 15
    min_agree: int = 3                 # of 4 votes
    ema_min_gap_atr: float = 0.10
    open_neutral_atr: float = 0.25
    max_extension_atr: float = 3.5     # |close-EMA21| / ATR above this = chasing
    exit_bars: int = 2                 # consecutive non-supporting bars that end a signal
    reverse_bars: int = 2              # consecutive opposite qualifying bars that reverse it
    max_reversals_per_day: int = 2     # more direction changes than this = choppy day
    rearm_min_bars: int = 6            # min bars between entry windows inside one running trend
    stale_after_minutes: int = 12      # minutes since the last COMPLETED bar closed
    min_bars: int = 30
    # -- feed validation
    futures_max_age_minutes: int = 12
    futures_min_overlap: float = 0.80  # share of today's index bars that have a futures bar at the same stamp
    futures_max_basis_pct: float = 2.5
    # -- timing (IST)
    earliest_entry: time = time(9, 30)
    last_entry: time = time(15, 0)           # [2026-12-29, SG request] was 14:45
    last_entry_expiry_day: time = time(14, 15)
    time_stop_bars: int = 12           # ENTRY WINDOW length: 60 minutes from its start
    # [2026-12-29, SG request] the TRADE slot runs from the mint time, not from the window start
    trade_minutes: int = 60
    late_trade_from: time = time(14, 30)     # minted at/after this: the shorter slot
    late_trade_minutes: int = 30
    hard_exit: time = time(15, 30)           # continuous trading end (all stocks, from 2026-12-07)
    # -- fair value gaps: an unfilled opposing 5m FVG caps the targets
    fvg_filter: bool = True
    fast_reversal: bool = True         # utils/index_scalp_reversal.py; False = trend engine only
    fvg_min_gap_atr: float = 0.10      # smaller gaps are noise
    # EXPERIMENTAL: buffer and minimums are unvalidated until the FVG on/off replay supports them
    fvg_buffer_atr: float = 0.10       # target stops short of the near edge by this much ATR ...
    fvg_buffer_gap_frac: float = 0.0   # ... plus this fraction of the original gap width 
    t1_min_atr: float = 1.2            # smallest FVG-capped T1 worth taking; below it the setup is rejected
    t2_min_atr: float = 2.0            # smallest FVG-capped T2 worth showing; must stay above t1_atr
    # -- contract
    # -- execution realism: order size for the depth check (units = lot_size x order_lots)
    order_lots: int = 1
    # -- production activation: model probabilities stay hidden until validated (scripts/validate_options.py)
    show_model_probabilities: bool = False
    # OFF: entry decisions use only the existing delta-only R:R gates; the model is computed and shown beside them.
    # ON (needs approval): the model R:R must also pass, and execution grade D or unknown depth rejects.
    model_gates_enabled: bool = False
    vol_forecast: oa.VolForecastConfig = field(default_factory=oa.VolForecastConfig)
    probability_label: str = "uncalibrated"     # change only on evidence from the validation report
    target_delta: float = 0.55
    delta_min: float = 0.40
    delta_max: float = 0.70
    strikes_each_side: int = 3
    max_spread_pct: float = 3.0
    min_premium_pct_of_spot: float = 0.0006
    max_ltp_mid_dev_pct: float = 8.0       # last trade far from bid/ask mid = stale last trade
    max_spot_divergence_pct: float = 0.15  # chain underlying vs latest index bar close
    min_oi: dict = field(default_factory=lambda: {"NIFTY": 50_000, "BANKNIFTY": 20_000, "SENSEX": 10_000})
    min_volume: dict = field(default_factory=lambda: {"NIFTY": 500, "BANKNIFTY": 300, "SENSEX": 100})
    # -- levels
    stop_atr: float = 1.0
    t1_atr: float = 1.5
    t2_atr: float = 3.0
    max_loss_pct: float = 0.35
    min_rr: float = 1.2                    # gross
    min_net_rr: float = 1.0                # after slippage, spread and charges
    premium_round: float = 0.5             # premium estimates are shown to this step (no false precision)
    # -- execution assumptions (ASSUMED -- verify against your contract note)
    slippage_pct: float = 0.5              # per side, % of premium
    lot_size: dict = field(default_factory=dict)   # {"NIFTY": units, ...}; empty -> flat brokerage excluded
    brokerage_per_order: float = 20.0
    stt_sell_pct: float = 0.10
    exch_txn_pct: float = 0.0350
    sebi_pct: float = 0.0001
    stamp_buy_pct: float = 0.003
    gst_pct: float = 18.0

    def __post_init__(self):
        """Reject FVG settings that would make the target tiers meaningless."""
        names = ("fvg_min_gap_atr", "fvg_buffer_atr", "fvg_buffer_gap_frac", "stop_atr", "t1_atr", "t2_atr",
                 "t1_min_atr", "t2_min_atr")
        bad = [n for n in names if not (isinstance(getattr(self, n), (int, float))
                                        and math.isfinite(getattr(self, n)) and getattr(self, n) >= 0)]
        if bad:
            raise ValueError(f"ScalpSettings: {', '.join(bad)} must be finite and not negative")
        eps = 1e-9
        rules = (
            (self.stop_atr > 0, "stop_atr must be above 0"),
            (self.fvg_buffer_atr < self.t1_atr, "fvg_buffer_atr must be below t1_atr"),
            (self.fvg_buffer_gap_frac <= 1, "fvg_buffer_gap_frac must be between 0 and 1"),
            (0 < self.t1_min_atr <= self.t1_atr + eps, "t1_min_atr must be above 0 and at most t1_atr"),
            (self.t1_atr < self.t2_min_atr <= self.t2_atr + eps, "t2_min_atr must be above t1_atr, at most t2_atr"),
        )
        for ok, message in rules:
            if not ok:
                raise ValueError(f"ScalpSettings: {message}")


DEFAULT_SETTINGS = ScalpSettings()


def slot_end(minted_at: datetime, S: ScalpSettings = DEFAULT_SETTINGS) -> datetime:
    """Time stop of a trade minted at `minted_at` (whole minutes), never past hard_exit."""
    start = pd.Timestamp(minted_at).to_pydatetime().replace(second=0, microsecond=0)
    minutes = S.late_trade_minutes if start.time() >= S.late_trade_from else S.trade_minutes
    return min(datetime.combine(start.date(), S.hard_exit), start + timedelta(minutes=minutes))


# ══════════════════════════════════════════════════════════════════
#  Pure helpers
# ══════════════════════════════════════════════════════════════════

def _num(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def day_change_pct(price, prev_close) -> Optional[float]:
    """% change on the previous close. None when either price is missing, non-finite (NaN/inf) or not positive."""
    p, q = _num(price), _num(prev_close)
    if p is None or q is None or p <= 0 or q <= 0:
        return None
    return round((p / q - 1.0) * 100.0, 2)


def agreement(votes: Optional[dict], direction: Optional[str] = None) -> tuple:
    """(n, side): votes agreeing with `direction`. With no direction selected, the side with more votes; side is
    None on a tie (n is then the count on either side). A 0 / unavailable vote agrees with neither."""
    values = list((votes or {}).values())
    up, down = values.count(1), values.count(-1)
    if direction is None:
        direction = CE if up > down else PE if down > up else None
    return (up if direction == CE else down if direction == PE else up), direction


def atr_series(df: pd.DataFrame, n: int) -> pd.Series:
    """Rolling mean of true range, continuous across days. Causal: each value uses only that bar and earlier."""
    prev_close = df["close"].shift(1)
    tr = pd.concat([(df["high"] - df["low"]),
                    (df["high"] - prev_close).abs(),
                    (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=max(3, n // 2)).mean()


def session_vwap_series(fut_today: pd.DataFrame) -> Optional[pd.Series]:
    """Cumulative typical-price VWAP of today's futures bars (causal); None when there is no volume."""
    if fut_today is None or fut_today.empty or "volume" not in fut_today.columns:
        return None
    vol = fut_today["volume"].astype(float)
    if vol.sum() <= 0:
        return None
    tp = (fut_today["high"] + fut_today["low"] + fut_today["close"]) / 3.0
    cum_v = vol.cumsum()
    return (tp * vol).cumsum() / cum_v.where(cum_v > 0)


def _today(df: Optional[pd.DataFrame], d: date) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    return df[pd.DatetimeIndex(df.index).date == d]


def _completed(df: Optional[pd.DataFrame], now: datetime) -> pd.DataFrame:
    """Bars whose 5 minutes are over by `now` (point-in-time)."""
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.sort_index()
    return df[(df.index + BAR) <= now]


def track_state(dirs: list, exit_bars: int, reverse_bars: int) -> tuple:
    """(state_per_bar, segments, reversals). See the module docstring for the rules. segments are
    (direction, start_index, last_supporting_index)."""
    state = start = last_ok = last_dir = None
    non_support = opp_run = reversals = 0
    segs: list = []
    states: list = []
    for i, d in enumerate(dirs):
        if state is None:
            if d is not None:
                if last_dir is not None and d != last_dir:
                    reversals += 1
                state, start, last_ok = d, i, i
                non_support = opp_run = 0
        elif d == state:
            last_ok = i
            non_support = opp_run = 0
        else:
            non_support += 1
            opp_run = opp_run + 1 if d is not None else 0
            if opp_run >= reverse_bars:
                segs.append((state, start, last_ok))
                last_dir = state
                reversals += 1
                state, start, last_ok = d, i - opp_run + 1, i
                non_support = opp_run = 0
            elif non_support >= exit_bars:
                segs.append((state, start, last_ok))
                last_dir = state
                state = start = last_ok = None
                non_support = opp_run = 0
        states.append(state)
    if state is not None:
        segs.append((state, start, last_ok))
    return states, segs, reversals


def opposing_fvg(bars: pd.DataFrame, direction: str, price: float, atr: float,
                 S: ScalpSettings, now: datetime) -> Optional[dict]:
    """Nearest UNFILLED fair value gap standing in the trade's way, from completed bars: a bearish gap above a CE,
    a bullish gap below a PE. Same 3-candle definition as utils.smc_engine.detect_fvg; all three candles must be
    in one session (an overnight gap is not an FVG). Later wicks shrink a gap, and crossing its far edge fills it.

    Point in time: only bars completed by `now` are read, whatever the caller passes, and only as far back as the
    live warm-up reaches, so a long replay frame cannot see gaps the live lane never had.

    Returns {"low", "high"} (remaining zone), "pts" (distance to the near edge, 0 = price is inside) and the
    metadata "formed" (start of the third candle), "age_bars", "age_sessions", "gap_width", "remaining_width",
    "fill_pct" (0-100), "distance_atr". Age is reported, never used to reject a gap."""
    from utils.smc_engine import detect_fvg
    bars = _completed(bars, now)
    if not bars.empty:
        oldest = now.date() - timedelta(days=WARMUP_CALENDAR_DAYS + 1)
        bars = bars[pd.DatetimeIndex(bars.index).date >= oldest]
    if len(bars) < 3:
        return None
    bull, bear, top, bottom = detect_fvg(bars["high"], bars["low"])
    flags = bear if direction == CE else bull
    days = pd.DatetimeIndex(bars.index).date
    best = None
    for i in range(2, len(bars)):
        if not flags.iat[i] or days[i] != days[i - 2]:
            continue
        lo, hi = float(bottom.iat[i]), float(top.iat[i])
        if hi - lo < S.fvg_min_gap_atr * atr:
            continue
        later = bars.iloc[i + 1:]
        width = hi - lo
        if direction == CE:
            if not later.empty:
                lo = max(lo, float(later["high"].max()))
            if lo >= hi or price >= hi:
                continue
            pts = max(lo - price, 0.0)
        else:
            if not later.empty:
                hi = min(hi, float(later["low"].min()))
            if hi <= lo or price <= lo:
                continue
            pts = max(price - hi, 0.0)
        if best is None or pts < best["pts"]:
            best = {"low": lo, "high": hi, "pts": pts, "formed": bars.index[i],
                    "age_bars": len(bars) - 1 - i,
                    "age_sessions": len({d for d in days[i + 1:] if d > days[i]}),
                    "gap_width": width, "remaining_width": hi - lo,
                    "fill_pct": round((1.0 - (hi - lo) / width) * 100.0, 1),
                    "distance_atr": round(pts / atr, 2) if atr and atr > 0 else None}
    return best


def apply_fvg_target_cap(direction: str, ref: float, atr: float, fvg: Optional[dict],
                         S: ScalpSettings = DEFAULT_SETTINGS) -> tuple:
    """(underlying levels | None, reason). Pure; the ONE place live and replay get stop / T1 / T2 from. `ref` is
    the decision bar's close. No option inputs: premium and net R:R are judged separately by build_levels().

    Usable room = fvg["pts"] - buffer. T1 = min(t1_atr, room), rejected below t1_min_atr. T2 = min(t2_atr, room),
    unavailable (None) when the room is below t2_min_atr or T1 had to be capped. With t1_atr 1.5 / t2_min 2.0:
    T2 is never equal to T1."""
    sign = 1.0 if direction == CE else -1.0
    stop_pts, t1_pts, t2_pts = S.stop_atr * atr, S.t1_atr * atr, S.t2_atr * atr
    t1_adj = t2_adj = False
    buffer_pts = 0.0
    if fvg is not None:
        zone = f"{fvg['low']:,.0f}-{fvg['high']:,.0f}"
        if fvg["pts"] <= 0:
            return None, f"Price is inside an unfilled opposing FVG ({zone})"
        buffer_pts = (S.fvg_buffer_atr * atr
                      + S.fvg_buffer_gap_frac * fvg.get("gap_width", fvg["high"] - fvg["low"]))
        room = fvg["pts"] - buffer_pts
        eps = 1e-9
        # a capped T1 must also meet min_rr on the underlying: replay has no premium gross-R:R gate to catch it
        t1_floor = max(S.t1_min_atr, S.min_rr * S.stop_atr) * atr
        if room < t2_pts - eps:
            if room < t1_pts - eps:
                if room < t1_floor - eps:
                    return None, (f"Not enough room to the opposing FVG ({zone}): {max(room, 0.0):.0f} pts after the "
                                  f"buffer, T1 needs {t1_floor:.0f}")
                t1_pts, t1_adj = room, True
            if t1_adj or room < S.t2_min_atr * atr - eps or room <= t1_pts + eps:
                t2_pts = None
            else:
                t2_pts, t2_adj = room, True
    has_t2 = t2_pts is not None
    return {
        "ref": round(ref, 2), "stop": round(ref - sign * stop_pts, 2), "t1": round(ref + sign * t1_pts, 2),
        "t2": round(ref + sign * t2_pts, 2) if has_t2 else None,
        "stop_pts": round(stop_pts, 1), "t1_pts": round(t1_pts, 1),
        "t2_pts": round(t2_pts, 1) if has_t2 else None,
        "stop_dist": stop_pts, "t1_dist": t1_pts, "t2_dist": t2_pts,     # unrounded; *_pts are for display
        "t1_fvg_adjusted": t1_adj, "t2_fvg_adjusted": t2_adj,
        "t2_status": None if has_t2 else T2_UNAVAILABLE,
        "fvg_buffer_pts": round(buffer_pts, 2), "fvg": dict(fvg) if fvg is not None else None,
    }, ""


# ══════════════════════════════════════════════════════════════════
#  Feed validation
# ══════════════════════════════════════════════════════════════════

def check_feeds(td: pd.DataFrame, fut_df: Optional[pd.DataFrame], now: datetime,
                S: ScalpSettings) -> dict:
    """Validate today's completed index bars and the futures feed. Returns
    {orb_ok, fut_today (DataFrame | None), vwap_note, notes, checks}. Never raises."""
    notes: list = []
    checks: dict = {}
    orb_ok = True
    first = td.index[0]
    checks["idx_first_bar"] = f"{first:%H:%M}"
    checks["idx_bars_today"] = len(td)
    if first.time() != time(9, 15):
        notes.append(f"first index bar is {first:%H:%M}, not 09:15 -- opening range not trusted")
        orb_ok = False
    expected = int((td.index[-1] - first) / BAR) + 1
    missing = expected - len(td)
    checks["idx_missing_bars"] = missing
    if missing > 2:
        notes.append(f"{missing} index bars missing today")
    or_end = datetime.combine(now.date(), time(9, 15)) + timedelta(minutes=S.orb_minutes)
    if td.index[-1] >= or_end and int((td.index < or_end).sum()) < S.orb_minutes // 5:
        orb_ok = False                                  # a bar of the opening range is missing

    fut_today, vwap_note = None, None
    if fut_df is None or fut_df.empty:
        vwap_note = "futures feed unavailable"
    else:
        ft = _today(_completed(fut_df, now), now.date())
        if ft.empty:
            vwap_note = "no futures bars today"
        elif now - (ft.index[-1] + BAR) > timedelta(minutes=S.futures_max_age_minutes):
            vwap_note = f"futures feed stale (last bar {ft.index[-1]:%H:%M})"
        else:
            common = td.index.intersection(ft.index)
            overlap = len(common) / max(1, len(td))
            checks["fut_overlap"] = round(overlap, 2)
            if overlap < S.futures_min_overlap:
                vwap_note = f"futures bars match only {overlap:.0%} of index bar stamps (timestamp convention?)"
            else:
                ts = common[-1]
                basis = (float(ft.at[ts, "close"]) / float(td.at[ts, "close"]) - 1.0) * 100.0
                checks["fut_basis_pct"] = round(basis, 3)
                if abs(basis) > S.futures_max_basis_pct:
                    vwap_note = f"futures {basis:+.2f}% away from the index (wrong contract?)"
                else:
                    fut_today = ft
    if vwap_note:
        notes.append(f"VWAP vote off: {vwap_note}")
    return {"orb_ok": orb_ok, "fut_today": fut_today, "vwap_note": vwap_note, "notes": notes, "checks": checks}


# ══════════════════════════════════════════════════════════════════
#  Direction
# ══════════════════════════════════════════════════════════════════

def evaluate_direction(idx_df: pd.DataFrame, fut_df: Optional[pd.DataFrame], now: datetime,
                       settings: ScalpSettings = DEFAULT_SETTINGS,
                       last_entry: Optional[time] = None) -> dict:
    """Direction read for one index at `now`, from COMPLETED 5-minute bars only. `blocked` is None only when a
    fresh signal is live. `idx_df` / `fut_df`: 5-minute OHLCV indexed by naive IST bar-START timestamps,
    warm-up history + today."""
    S = settings
    out: dict = {"direction": None, "blocked": None, "score": 0, "votes": {}, "since": None, "age_bars": None,
                 "time_stop": None, "trend_since": None, "reversals": 0, "streaks": 0, "atr": None,
                 "close": None, "ema9": None, "ema21": None, "vwap": None, "orb_high": None, "orb_low": None,
                 "open": None, "extension": None, "last_bar": None, "vwap_available": False,
                 "prev_close": None, "day_chg_pct": None, "fvg": None, "feed_notes": [], "checks": {}}
    bars = _completed(idx_df, now)
    if bars.empty:
        out["blocked"] = ("No completed intraday bars (market closed, feed empty, or Upstox calls were refused "
                          "this refresh)")
        return out
    td = _today(bars, now.date())
    if not td.empty:                       # CMP and day change: one basis, filled even when the read is blocked
        prior = bars[pd.DatetimeIndex(bars.index).date < now.date()]
        prev_close = _num(prior["close"].iloc[-1]) if not prior.empty else None
        out["last_bar"] = td.index[-1]
        out["close"] = _num(td["close"].iloc[-1])
        out["prev_close"] = prev_close if prev_close and prev_close > 0 else None
        out["day_chg_pct"] = day_change_pct(out["close"], prev_close)
    if len(bars) < S.min_bars:
        out["blocked"] = "Not enough intraday bars yet"
        return out
    if td.empty:
        out["blocked"] = "No bars for today yet (market closed or feed not started)"
        return out
    if now.time() <= time(15, 40) and now - (td.index[-1] + BAR) > timedelta(minutes=S.stale_after_minutes):
        out["blocked"] = f"Stale intraday data (last completed bar {td.index[-1]:%H:%M})"
        return out

    feed = check_feeds(td, fut_df, now, S)
    out["feed_notes"], out["checks"] = feed["notes"], feed["checks"]

    ema9 = bars["close"].ewm(span=S.ema_fast, adjust=False).mean()
    ema21 = bars["close"].ewm(span=S.ema_slow, adjust=False).mean()
    atr = atr_series(bars, S.atr_period)

    vw = None
    if feed["fut_today"] is not None:
        vs = session_vwap_series(feed["fut_today"])
        if vs is None:
            out["feed_notes"].append("VWAP vote off: futures volume is zero")
        else:
            vw = vs.reindex(td.index, method="pad", tolerance=2 * BAR)
    out["vwap_available"] = vw is not None

    today = now.date()
    open_today = float(td["open"].iloc[0])
    or_end = datetime.combine(today, time(9, 15)) + timedelta(minutes=S.orb_minutes)
    or_mask = td.index < or_end
    or_expected = S.orb_minutes // 5
    orh = td["high"].where(or_mask).cummax().ffill()          # causal: value at t uses only bars <= t
    orl = td["low"].where(or_mask).cummin().ffill()
    or_cnt = pd.Series(or_mask.astype(int), index=td.index).cumsum()

    dirs: list = []
    votes_hist: list = []
    for ts in td.index:
        c = float(td.at[ts, "close"])
        a = _num(atr.at[ts])
        if not a or a <= 0:
            dirs.append(None)
            votes_hist.append(None)
            continue
        gap = float(ema9.at[ts] - ema21.at[ts])
        v_ema = 1 if gap > S.ema_min_gap_atr * a else -1 if gap < -S.ema_min_gap_atr * a else 0
        v_vwap = 0
        if vw is not None:
            vv = _num(vw.at[ts])
            if vv is not None:
                v_vwap = 1 if c > vv else -1 if c < vv else 0
        v_orb = 0
        if feed["orb_ok"] and ts >= or_end and int(or_cnt.at[ts]) >= or_expected:
            v_orb = 1 if c > float(orh.at[ts]) else -1 if c < float(orl.at[ts]) else 0
        v_open = (1 if c - open_today > S.open_neutral_atr * a else
                  -1 if c - open_today < -S.open_neutral_atr * a else 0)
        sc = v_ema + v_vwap + v_orb + v_open
        votes_hist.append({"EMA9/21": v_ema, "VWAP": v_vwap, "ORB": v_orb, "Open": v_open, "score": sc})
        dirs.append(CE if sc >= S.min_agree else PE if sc <= -S.min_agree else None)

    states, segs, reversals = track_state(dirs, S.exit_bars, S.reverse_bars)
    out["reversals"], out["streaks"] = reversals, len(segs)
    last = td.index[-1]
    a_last = _num(atr.at[last])
    c_last = float(td["close"].iloc[-1])
    lv = votes_hist[-1] or {"EMA9/21": 0, "VWAP": 0, "ORB": 0, "Open": 0, "score": 0}
    out.update(ema9=float(ema9.at[last]), ema21=float(ema21.at[last]), atr=a_last,
               open=open_today, score=int(lv["score"]),
               orb_high=float(orh.at[last]) if or_mask.any() and not pd.isna(orh.at[last]) else None,
               orb_low=float(orl.at[last]) if or_mask.any() and not pd.isna(orl.at[last]) else None,
               vwap=_num(vw.at[last]) if vw is not None else None,
               votes={k: v for k, v in lv.items() if k != "score"})
    if a_last and a_last > 0:
        out["extension"] = abs(c_last - out["ema21"]) / a_last

    # ---- gates, in order
    t = now.time()
    if t < S.earliest_entry:
        out["blocked"] = f"Waiting for the opening range (signals start {S.earliest_entry:%H:%M})"
        return out
    cutoff = last_entry or S.last_entry
    if t > cutoff:
        out["blocked"] = f"Entry window closed (no new scalps after {cutoff:%H:%M})"
        return out
    if a_last is None or a_last <= 0:
        out["blocked"] = "ATR not available yet"
        return out
    raw, state = dirs[-1], states[-1]
    if raw is None:
        out["blocked"] = f"No agreement: score {out['score']:+d} (needs a net {S.min_agree} of 4 votes one way)"
        return out
    if state != raw:
        out["blocked"] = (f"Reversal not confirmed: last bar votes {raw} against the running {state} signal "
                          f"(needs {S.reverse_bars} in a row)")
        return out
    if reversals > S.max_reversals_per_day:
        out["blocked"] = f"Choppy day: {reversals} direction reversals already (limit {S.max_reversals_per_day})"
        return out
    if out["extension"] is not None and out["extension"] > S.max_extension_atr:
        out["blocked"] = (f"Extended {out['extension']:.1f}x ATR from EMA21 -- not chasing, "
                          f"wait for a pullback (limit {S.max_extension_atr:g}x)")
        return out
    seg = segs[-1]
    trend_since = td.index[seg[1]]
    window_i, pulled = seg[1], False                      # entry window anchor inside the running trend
    # Nothing is offered before earliest_entry, so a trend that began in the opening minutes opens its window at
    # the first bar whose close is at/after that time -- not at 09:15, which would burn the window unseen.
    gate = datetime.combine(today, S.earliest_entry)
    first_actionable = next((j for j, tt in enumerate(td.index) if tt + BAR >= gate), None)
    if first_actionable is None:                          # e.g. a lagging feed just after the gate
        out["trend_since"] = trend_since
        out["blocked"] = (f"Waiting for the first completed bar closing at/after {S.earliest_entry:%H:%M} "
                          f"(latest closed {td.index[-1] + BAR:%H:%M}; trend since {trend_since:%H:%M})")
        return out
    window_i = max(window_i, first_actionable)
    for i in range(window_i + 1, len(td)):
        ts = td.index[i]
        e9 = float(ema9.at[ts])
        if (raw == PE and float(td.at[ts, "high"]) >= e9) or (raw == CE and float(td.at[ts, "low"]) <= e9):
            pulled = True
        elif (pulled and dirs[i] == raw and i - window_i >= S.rearm_min_bars
              and ((raw == PE and float(td.at[ts, "close"]) < e9) or (raw == CE and float(td.at[ts, "close"]) > e9))):
            window_i, pulled = i, False
    since = td.index[window_i]
    deadline = min(datetime.combine(today, S.hard_exit), since + timedelta(minutes=5 * S.time_stop_bars))
    out["trend_since"], out["since"], out["age_bars"], out["time_stop"] = trend_since, since, len(td) - 1 - window_i, deadline
    if now >= deadline:
        out["blocked"] = (f"Entry window {since:%H:%M}-{deadline:%H:%M} has run out (trend since {trend_since:%H:%M}); "
                          f"waiting for a pullback to EMA9 and a resumption for a fresh entry")
        return out
    if S.fvg_filter:
        out["fvg"] = opposing_fvg(bars, raw, c_last, a_last, S, now)
    out["direction"] = raw
    return out


# ══════════════════════════════════════════════════════════════════
#  Contract selection
# ══════════════════════════════════════════════════════════════════

def pick_contract(chain_rows: list, direction: str, spot: float, index: str,
                  settings: ScalpSettings = DEFAULT_SETTINGS) -> tuple:
    """(contract | None, reason). `spot` is the latest completed index bar close. Freshness is inferred (the
    chain carries no quote timestamp): the chain's own underlying must agree with `spot`, and each candidate's
    last trade must sit near its bid/ask mid. Among strikes passing the absolute-premium / spread / OI / volume
    checks it takes the |delta| nearest the target; with no greeks it falls back to ATM (delta_known False),
    which build_levels() then rejects."""
    S = settings
    leg_key = "call_options" if direction == CE else "put_options"
    rows = [r for r in (chain_rows or []) if _num(r.get("strike_price")) is not None]
    if not rows or not spot or spot <= 0:
        return None, "Option chain unavailable"
    chain_spots = sorted(v for v in (_num(r.get("underlying_spot_price")) for r in rows) if v and v > 0)
    chain_spot = chain_spots[len(chain_spots) // 2] if chain_spots else None
    if chain_spot is not None:
        div = abs(chain_spot / spot - 1.0) * 100.0
        if div > S.max_spot_divergence_pct:
            return None, (f"Option chain looks stale or mis-priced: its underlying {chain_spot:,.1f} vs index "
                          f"bar {spot:,.1f} ({div:.2f}% apart, limit {S.max_spot_divergence_pct:g}%)")
    rows.sort(key=lambda r: float(r["strike_price"]))
    strikes = [float(r["strike_price"]) for r in rows]
    atm_i = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot))
    lo, hi = max(0, atm_i - S.strikes_each_side), min(len(rows) - 1, atm_i + S.strikes_each_side)
    min_prem = spot * S.min_premium_pct_of_spot
    min_oi = S.min_oi.get(index, 10_000)
    min_vol = S.min_volume.get(index, 100)
    rejects: dict = {}

    def rej(k):
        rejects[k] = rejects.get(k, 0) + 1

    cands = []
    for i in range(lo, hi + 1):
        leg = rows[i].get(leg_key) or {}
        md = leg.get("market_data") or {}
        g = leg.get("option_greeks") or {}
        ltp, bid, ask = _num(md.get("ltp")), _num(md.get("bid_price")), _num(md.get("ask_price"))
        if not ltp or ltp <= 0:
            rej("no price"); continue
        if ltp < min_prem:
            rej("premium too low"); continue
        if not (bid and ask and bid > 0 and ask > 0 and ask >= bid):
            rej("no bid/ask"); continue
        mid = (ask + bid) / 2.0
        spread = (ask - bid) / mid * 100.0
        if spread > S.max_spread_pct:
            rej("wide spread"); continue
        if abs(ltp - mid) / mid * 100.0 > S.max_ltp_mid_dev_pct:
            rej("stale last trade"); continue
        oi, vol = _num(md.get("oi")) or 0.0, _num(md.get("volume")) or 0.0
        if oi < min_oi:
            rej("low OI"); continue
        if vol < min_vol:
            rej("low volume"); continue
        d = _num(g.get("delta"))
        dabs = abs(d) if d is not None else None
        if dabs is not None and not (S.delta_min <= dabs <= S.delta_max):
            rej("delta out of band"); continue
        cands.append({
            "strike": strikes[i], "ltp": ltp, "bid": bid, "ask": ask, "mid": mid, "spread_pct": spread,
            "delta": dabs, "gamma": _num(g.get("gamma")), "iv": _num(g.get("iv")), "oi": oi, "volume": vol,
            "instrument_key": leg.get("instrument_key"), "delta_known": dabs is not None,
            "bid_qty": _num(md.get("bid_qty")), "ask_qty": _num(md.get("ask_qty")),
            "dist_atm": abs(strikes[i] - spot), "chain_spot": chain_spot,
        })
    if not cands:
        why = ", ".join(f"{k} x{v}" for k, v in sorted(rejects.items())) or "no strikes"
        return None, f"No liquid strike near the money ({why})"
    known = [c for c in cands if c["delta_known"]]
    if known:
        best = min(known, key=lambda c: (abs(c["delta"] - S.target_delta), c["spread_pct"]))
    else:
        best = min(cands, key=lambda c: c["dist_atm"])
    return best, ""


# ══════════════════════════════════════════════════════════════════
#  Levels, execution model
# ══════════════════════════════════════════════════════════════════

def _round_to(x: float, step: float) -> float:
    return round(round(x / step) * step, 2) if step else round(x, 2)


def round_trip_fees_per_unit(buy_value: float, sell_value: float, index: str,
                             S: ScalpSettings = DEFAULT_SETTINGS) -> tuple:
    """(fees per option unit, brokerage_included). Percentage charges on premium turnover; flat brokerage only
    when the lot size is configured (it is a per-order rupee amount, so it needs units per lot)."""
    pct = (S.stt_sell_pct / 100.0 * sell_value
           + S.exch_txn_pct / 100.0 * (buy_value + sell_value)
           + S.sebi_pct / 100.0 * (buy_value + sell_value)
           + S.stamp_buy_pct / 100.0 * buy_value)
    lot = S.lot_size.get(index)
    brokerage = (2.0 * S.brokerage_per_order / lot) if lot else 0.0
    gst = S.gst_pct / 100.0 * (S.exch_txn_pct / 100.0 * (buy_value + sell_value)
                               + S.sebi_pct / 100.0 * (buy_value + sell_value) + brokerage)
    return pct + gst + brokerage, bool(lot)


def _model_projection(index, direction, contract, entry, bid, ask, stop_pts, t1_pts, t2_pts, pricing,
                      S: ScalpSettings) -> tuple:
    """(exit premiums | None, analytics | None, reason it is unavailable). Forecast vol drives first touch."""
    fwd, years, window = pricing["forward"], pricing["years"], pricing["window_years"]
    is_call, k = direction == CE, contract.get("strike")
    mid = contract.get("mid") or entry
    iv = oa.implied_vol(mid, fwd, k, years, is_call) if years else None
    if iv is None:
        return None, None, "Implied volatility cannot be solved from the quote -- the premium cannot be projected"
    realised = pricing.get("realised")
    if not realised:
        return None, None, "Not enough bars for a volatility estimate"
    atm = pricing.get("atm_iv")
    fc = oa.forecast_vol(realised, atm or iv, years, S.vol_forecast)
    sign = 1.0 if is_call else -1.0
    ft = oa.first_touch(fwd, t1_pts if is_call else stop_pts, stop_pts if is_call else t1_pts, fc["sigma"], window)
    if ft is None:
        return None, None, "First-touch model unavailable"
    p_t1, p_sl = (ft["up"], ft["down"]) if is_call else (ft["down"], ft["up"])
    t_t1, t_sl = (ft["t_up"], ft["t_down"]) if is_call else (ft["t_down"], ft["t_up"])
    half = (ask - bid) / 2.0

    def project(points, elapsed, iv_shift=0.0):
        return oa.project_premium(mid, fwd, fwd + sign * points, k, years, iv, is_call, elapsed, iv_shift)

    def at_bid(mid_px):
        return max(mid_px - half, 0.0)
    sl_mid, t1_mid = project(-stop_pts, t_sl), project(t1_pts, t_t1)
    model = {"stop": max(at_bid(sl_mid), entry * (1.0 - S.max_loss_pct)), "t1": at_bid(t1_mid),
             "t2": None if t2_pts is None else at_bid(project(t2_pts, window)),
             "gross_risk": mid - max(sl_mid, mid * (1.0 - S.max_loss_pct)), "gross_reward": t1_mid - mid}
    fair = oa.bs_price(fwd, k, years, atm, is_call) if atm else None
    qty = (pricing.get("lot_size") or S.lot_size.get(index) or 0) * S.order_lots
    ex = oa.execution_quality(bid, ask, contract.get("bid_qty"), contract.get("ask_qty"),
                              contract.get("volume"), contract.get("oi"), qty, S.model_gates_enabled)
    analytics = {
        "iv": round(iv * 100, 2), "implied_vol": round(iv * 100, 2), "realised_vol": round(realised * 100, 2),
        "forecast_vol": round(fc["sigma"] * 100, 2), "vol_source": fc["source"], "vol_flags": fc["flags"],
        "vol_weights": [fc["w_realised"], fc["w_implied"]], "vol_near_expiry": fc["near_expiry"],
        "forward": round(fwd, 2), "atm_iv": round(atm * 100, 2) if atm else None,
        "rich_pct": round((mid / fair - 1) * 100, 1) if fair and fair > 0.5 else None,
        "greeks": {n: round(v, 6) for n, v in oa.bs_greeks(fwd, k, years, iv, is_call).items()},
        "p_t1": round(p_t1, 3), "p_sl": round(p_sl, 3),
        "mid": mid, "years": years, "half_spread": half,
        "exec_grade": ex["grade"], "exec_notes": ex["notes"], "order_qty": qty,
        "t1_iv_down_1pt": round(at_bid(project(t1_pts, t_t1, -1.0)), 2),
    }
    return model, analytics, None


def build_levels(direction: str, spot: float, atr: float, contract: dict,
                 settings: ScalpSettings = DEFAULT_SETTINGS, index: str = "",
                 fvg: Optional[dict] = None, pricing: Optional[dict] = None) -> tuple:
    """(levels | None, reason). levels = {"index": exact rule levels, "premium": observed quote + delta-only
    ESTIMATES, "rr_gross", "rr_net", "costs"}. See the module docstring."""
    S = settings
    idx_levels, why = apply_fvg_target_cap(direction, spot, atr, fvg, S)
    if idx_levels is None:
        return None, why
    stop_pts, t1_pts, t2_pts = (idx_levels[k] for k in ("stop_dist", "t1_dist", "t2_dist"))
    blocked_by = (f" -- T1 capped by the opposing FVG ({fvg['low']:,.0f}-{fvg['high']:,.0f})"
                  if idx_levels["t1_fvg_adjusted"] else "")
    ask, bid, ltp = contract.get("ask"), contract.get("bid"), contract["ltp"]
    entry = ask or ltp
    d = _num(contract.get("delta")) if contract.get("delta_known") else None
    if d is None or d <= 0:
        return None, "No delta from the option chain -- net R:R cannot be verified, so no trade qualifies"
    sl_raw = max(entry - d * stop_pts, entry * (1.0 - S.max_loss_pct))
    t1_raw = entry + d * t1_pts
    t2_raw = None if t2_pts is None else entry + d * t2_pts
    analytics, method = None, "delta-only (ignores gamma and theta)"
    model, model_note = None, None
    if pricing is not None:           # full repricing on the trading clock; exits at the BID
        model, analytics, model_note = _model_projection(index, direction, contract, entry, bid, ask, stop_pts,
                                                          t1_pts, t2_pts, pricing, S)
        if S.model_gates_enabled:
            if model is None:
                return None, model_note
            if analytics["exec_grade"] == "D":
                return None, "Execution quality D: " + (", ".join(analytics["exec_notes"]) or "wide spread")
    risk, reward = entry - sl_raw, t1_raw - entry
    if risk <= 0 or sl_raw <= 0:
        return None, "Stop could not be placed below the entry premium"
    rr_gross = reward / risk
    slip = S.slippage_pct / 100.0
    half_spread = (ask - bid) / 2.0 if (ask and bid) else 0.0
    entry_fill = entry * (1.0 + slip)
    t1_fill = t1_raw * (1.0 - slip)
    stop_fill = sl_raw * (1.0 - slip) - half_spread
    fee_t, brokerage_in = round_trip_fees_per_unit(entry_fill, t1_fill, index, S)
    fee_s, _ = round_trip_fees_per_unit(entry_fill, max(stop_fill, 0.0), index, S)
    net_reward = t1_fill - entry_fill - fee_t
    net_risk = entry_fill - stop_fill + fee_s
    rr_net = net_reward / net_risk if (net_reward > 0 and net_risk > 0) else 0.0
    if model is not None:
        m_risk = model["gross_risk"]
        m_gross = model["gross_reward"] / m_risk if m_risk > 0 else 0.0
        m_t1, m_stop = model["t1"] * (1.0 - slip), model["stop"] * (1.0 - slip)
        fee_mt, _ = round_trip_fees_per_unit(entry_fill, m_t1, index, S)
        fee_ms, _ = round_trip_fees_per_unit(entry_fill, m_stop, index, S)
        m_reward, m_loss = m_t1 - entry_fill - fee_mt, entry_fill - m_stop + fee_ms
        m_net = m_reward / m_loss if (m_reward > 0 and m_loss > 0) else 0.0
        analytics.update(rr_gross_model=round(m_gross, 2), rr_net_model=round(m_net, 2))
        if S.model_gates_enabled:
            rr_gross, rr_net = min(rr_gross, m_gross), min(rr_net, m_net)
    if rr_gross < S.min_rr:
        return None, f"Gross R:R {rr_gross:.2f} below the {S.min_rr:g} minimum{blocked_by}"
    if rr_net < S.min_net_rr:
        return None, (f"Net R:R {rr_net:.2f} (gross {rr_gross:.2f}) below the {S.min_net_rr:g} minimum after "
                      f"slippage, spread and charges{blocked_by}")
    loss_capped = (entry - d * stop_pts) < entry * (1.0 - S.max_loss_pct)
    if model is not None:          # published premium estimates are the model's; index levels are unchanged
        sl_raw, t1_raw, t2_raw = model["stop"], model["t1"], model["t2"]
        loss_capped = sl_raw <= entry * (1.0 - S.max_loss_pct) + 1e-9
    step = S.premium_round
    return {
        "index": idx_levels,
        "premium": {
            "entry": round(round(entry / 0.05) * 0.05, 2), "bid": bid, "ltp": ltp,
            "stop_est": _round_to(sl_raw, step), "t1_est": _round_to(t1_raw, step), "t2_est": None if t2_raw is None else _round_to(t2_raw, step),
            "method": method, "delta_used": d,
            "delta_known": True,
            "loss_capped": loss_capped,
        },
        "model_note": model_note,
        "rr_gross": round(rr_gross, 2), "rr_net": round(rr_net, 2), "analytics": analytics,
        "costs": {"slippage_pct_per_side": S.slippage_pct, "half_spread": round(half_spread, 2),
                  "fees_per_unit_target": round(fee_t, 3), "brokerage_included": brokerage_in},
    }, ""


def _pricing(chain_rows: list, expiry, dr: dict, now: datetime, bars: pd.DataFrame) -> dict:
    """Model inputs: parity forward, trading time to expiry and to the time stop, realised volatility, ATM IV."""
    spot = dr["close"]
    years = oa.years_to_expiry(expiry, now)
    quotes = {}
    for row in chain_rows or []:
        mids = []
        for leg in ("call_options", "put_options"):
            md = (row.get(leg) or {}).get("market_data") or {}
            bid, ask = _num(md.get("bid_price")), _num(md.get("ask_price"))
            mids.append((bid + ask) / 2 if bid and ask else None)
        k = _num(row.get("strike_price"))
        if k:
            quotes[k] = mids
    fwd = oa.implied_forward([(k, c, p) for k, (c, p) in quotes.items()], spot)
    ref_iv = None
    if years and quotes:
        k = min(quotes, key=lambda s: abs(s - fwd))
        ivs = [v for v in (oa.implied_vol(m, fwd, k, years, call)
                           for m, call in zip(quotes[k], (True, False)) if m) if v]
        ref_iv = sum(ivs) / len(ivs) if ivs else None
    window = max(oa.trading_minutes(now, pd.Timestamp(dr["time_stop"]).to_pydatetime()), 5.0) / oa.YEAR_MIN
    return {"forward": fwd, "years": years, "window_years": window, "atm_iv": ref_iv,
            "realised": oa.realised_vol_intraday(bars[bars.index + BAR <= now])}


# ══════════════════════════════════════════════════════════════════
#  One index, end to end (pure: the caller supplies the data / a chain loader)
# ══════════════════════════════════════════════════════════════════

def evaluate_index(index: str, idx_df: pd.DataFrame, fut_df: Optional[pd.DataFrame],
                   chain_loader: Callable[[], tuple], now: datetime,
                   settings: ScalpSettings = DEFAULT_SETTINGS, lot_size: Optional[int] = None,
                   fast_loader: Optional[Callable] = None) -> dict:
    """chain_loader() -> (chain_rows, expiry 'YYYY-MM-DD', dte_calendar_days); called only once a direction is
    live, so a quiet index costs no option-chain call."""
    S = settings
    res: dict = {"index": index, "status": "NO_SIGNAL", "reason": "", "as_of": now}
    def read(**kw):
        d = evaluate_direction(idx_df, fut_df, now, S, **kw)
        if fast_loader is not None and S.fast_reversal:           # [2026-12-29] 1-minute reversal path
            from utils import index_scalp_reversal as rev
            try:
                d = rev.apply(d, fast_loader, idx_df, now,
                              replace(S, last_entry=kw.get("last_entry") or S.last_entry))
            except Exception:                                   # noqa: BLE001 -- trend engine stands alone
                logger.warning("[index_scalp] %s reversal read failed", index, exc_info=True)
        return d

    dr = read()
    res["direction_read"] = dr
    if dr["direction"] is None:
        res["reason"] = dr["blocked"] or "No signal"
        return res
    try:
        rows, expiry, dte = chain_loader()
    except Exception as exc:                                    # noqa: BLE001 -- fail soft per index
        logger.warning("[index_scalp] %s chain load failed: %s", index, exc)
        res["reason"] = "Option chain unavailable this refresh"
        return res
    res.update(expiry=expiry, dte=dte)
    if dte == 0:                                  # expiry day: earlier cut-off, same bars
        dr = read(last_entry=S.last_entry_expiry_day)
        res["direction_read"] = dr
        if dr["direction"] is None:
            res["reason"] = dr["blocked"] or "No signal"
            return res
    contract, why = pick_contract(rows, dr["direction"], dr["close"], index, S)
    if contract is None:
        res.update(reason=why, direction=dr["direction"])
        return res
    levels, why = build_levels(dr["direction"], dr["close"], dr["atr"], contract, S, index, dr["fvg"],
                               dict(_pricing(rows, expiry, dict(dr, time_stop=slot_end(now, S)), now, idx_df), lot_size=lot_size))
    if levels is None:
        res.update(reason=why, direction=dr["direction"])
        return res
    if dr.get("path"):
        levels["path"] = dr["path"]
    res.update(status="SIGNAL", direction=dr["direction"], contract=contract, levels=levels,
               spot=dr["close"], since=dr["since"], age_bars=dr["age_bars"], score=dr["score"],
               trend_since=dr["trend_since"], votes=dr["votes"], atr=dr["atr"], time_stop=dr["time_stop"],
               vwap_available=dr["vwap_available"], feed_notes=dr["feed_notes"], expiry_day=(dte == 0),
               reversals=dr["reversals"])
    return res


# ══════════════════════════════════════════════════════════════════
#  Entry anchor -- first sighting of a window locks the contract, ask and levels
# ══════════════════════════════════════════════════════════════════

_ENTRY_ANCHORS: dict = {}       # in memory: shared by sessions of one process, lost on restart


def anchor_entry(res: dict, chain_rows: list, now: datetime, anchors: dict,
                 settings: ScalpSettings = DEFAULT_SETTINGS) -> dict:
    """For a SIGNAL, reuse the strike, entry ask and levels first seen for this window, and mark it at that
    strike's current BID (what it could be sold for). P&L is per unit, before charges. Not a fill record."""
    for k in [k for k in anchors if k[1].date() != now.date()]:
        anchors.pop(k, None)
    if res.get("status") != "SIGNAL":
        return res
    key = (res["index"], res["since"], res["direction"], res.get("expiry"))
    a = anchors.setdefault(key, {"contract": dict(res["contract"]), "levels": copy.deepcopy(res["levels"]),
                                 "seen_at": now})
    leg_key = "call_options" if res["direction"] == CE else "put_options"
    bid = None
    for row in chain_rows or []:
        if _num(row.get("strike_price")) == a["contract"]["strike"]:
            bid = _num(((row.get(leg_key) or {}).get("market_data") or {}).get("bid_price"))
    bid = bid if bid and bid > 0 else None
    entry = a["levels"]["premium"]["entry"]
    pnl = round(bid - entry, 2) if bid is not None else None
    res.update(contract=dict(a["contract"]), levels=copy.deepcopy(a["levels"]), entry_seen_at=a["seen_at"],
               time_stop=a.get("time_stop") or slot_end(a["seen_at"], settings),
               current_premium=bid, pnl=pnl,
               pnl_pct=round(pnl / entry * 100.0, 2) if pnl is not None else None)
    return res


# ══════════════════════════════════════════════════════════════════
#  Fetch layer (Upstox, CRITICAL priority) -- the only part that touches the network
# ══════════════════════════════════════════════════════════════════

def _warmup_bars_impl(instrument_key: str) -> pd.DataFrame:
    from utils import upstox_client as uc
    from utils.nse_calendar import ist_today
    to_date = ist_today() - timedelta(days=1)
    from_date = to_date - timedelta(days=WARMUP_CALENDAR_DAYS)
    return uc._fetch_candles(instrument_key, from_date, to_date, unit="minutes", interval="5", keep_time=True)


def _expiry_impl(index: str) -> Optional[str]:
    from utils import upstox_client as uc
    return uc.fetch_nearest_expiry(index)


try:                                   # warm-up history 30 min, nearest expiry 10 min; plain calls outside Streamlit
    import streamlit as _st
    _warmup_bars = _st.cache_data(ttl=1800, show_spinner=False)(_warmup_bars_impl)
    _expiry_cached = _st.cache_data(ttl=600, show_spinner=False)(_expiry_impl)
except Exception:                      # pragma: no cover
    _warmup_bars = _warmup_bars_impl
    _expiry_cached = _expiry_impl


def _fetch_bars(index: str, futures: bool) -> pd.DataFrame:
    """Warm-up (cached) + today's session (1 call), stitched. Empty frame on any failure or refusal."""
    from utils import upstox_client as uc
    key = uc.resolve_futures_instrument_key(index) if futures else uc._INDEX_INSTRUMENT_KEYS.get(index.upper())
    if not key:
        return pd.DataFrame()
    warm = _warmup_bars(key)
    today = uc._fetch_intraday_candles(key, unit="minutes", interval="5")
    if warm.empty and today.empty:
        return pd.DataFrame()
    both = pd.concat([warm, today])
    return both[~both.index.duplicated(keep="last")].sort_index()


def _fast_loader(index: str, now: datetime) -> Callable:
    """Today's 1-minute bars (index, or nearest futures), cached per instrument and latest completed candle."""
    from utils import index_scalp_reversal as rev
    from utils import upstox_client as uc

    def _load(futures: bool) -> pd.DataFrame:
        key = uc.resolve_futures_instrument_key(index) if futures else uc._INDEX_INSTRUMENT_KEYS.get(index.upper())
        if not key:
            return pd.DataFrame()
        return rev.cached_bars(key, now, lambda: uc._fetch_intraday_candles(key, unit="minutes", interval="1"))
    _load.key = index                      # identifies the incremental engine state
    return _load


def _chain_loader_for(index: str) -> Callable[[], tuple]:
    def _load():
        from utils import upstox_client as uc
        from utils.nse_calendar import calendar_days_to_expiry
        expiry = _expiry_cached(index)
        if not expiry:
            raise RuntimeError("no expiry")
        key = uc._INDEX_INSTRUMENT_KEYS.get(index.upper())
        rows = uc._get_option_chain_with_retry(key, expiry) or []
        if not rows:
            raise RuntimeError("empty chain")
        return rows, expiry, calendar_days_to_expiry(expiry)
    return _load


_LOTS: dict = {}       # {(date, index): lot size}


def _lot_sizes(indices, day) -> dict:
    """Contract lot sizes, fetched once a day. A failure leaves the index out, so its depth check cannot pass."""
    from utils.option_analytics_live import _contracts
    for index in indices:
        if (day, index) not in _LOTS:
            try:
                lot = _contracts(index)[2]
                if lot:
                    _LOTS[day, index] = int(lot)
            except Exception:                                   # noqa: BLE001
                logger.warning("[index_scalp] %s lot size unavailable", index, exc_info=True)
    return {i: _LOTS[day, i] for i in indices if (day, i) in _LOTS}


def compute_index_scalps(now: Optional[datetime] = None,
                         settings: ScalpSettings = DEFAULT_SETTINGS, store=None) -> dict:
    """{index: result}. One failing index never affects the others. Upstox calls run at CRITICAL priority.
    Calls per refresh: per index, today's 5m index and futures bars and 1m index bars, + 1m futures only when a
    bar passes the reversal's index-only rules, + 1 chain with a live direction (expiry and warm-up history are
    cached). Each result carries "perf": thread CPU ms and granted Upstox requests by tag."""
    from utils.time_utils import now_ist
    from utils.upstox_budget import critical, tally
    now = now or now_ist().replace(tzinfo=None)
    from utils import index_scalp_persistence as persist
    store = store if store is not None else persist.default_store()
    out: dict = {}
    with critical():
        # order size for the depth read only; lot sizes enter entry gates only when model gates are on
        lots = _lot_sizes(settings.indices, now.date())
        if settings.model_gates_enabled:
            settings = replace(settings, lot_size={**lots, **settings.lot_size})
        for index in settings.indices:
            cpu = _clock.thread_time()
            with tally() as requests_made:
                try:
                    idx_df = _fetch_bars(index, futures=False)
                    fut_df = _fetch_bars(index, futures=True)
                    load, seen = _chain_loader_for(index), []

                    def _capture(load=load, seen=seen):
                        loaded = load()
                        seen.extend(loaded[0])
                        return loaded
                    res = evaluate_index(index, idx_df, fut_df, _capture, now, settings, lots.get(index),
                                         _fast_loader(index, now))
                    synced = None
                    if store is not None:
                        try:
                            synced = persist.sync_index(index, res, idx_df, seen, load, now, store,
                                                        settings=settings)
                        except Exception:                           # noqa: BLE001 -- e.g. table not created
                            logger.exception("[index_scalp] %s persistence failed", index)
                            res["persistence_error"] = True
                    out[index] = synced if synced is not None else anchor_entry(res, seen, now, _ENTRY_ANCHORS,
                                                                                settings)
                except Exception:                                    # noqa: BLE001
                    logger.exception("[index_scalp] %s failed (non-fatal)", index)
                    out[index] = {"index": index, "status": "NO_SIGNAL", "reason": "Error -- see logs", "as_of": now}
            out[index]["perf"] = {"cpu_ms": round((_clock.thread_time() - cpu) * 1000.0, 1),
                                  "api_calls": sum(requests_made.values()), "by_tag": dict(requests_made)}
            logger.info("[index_scalp] %s perf: %.1f ms CPU, %d Upstox requests %s", index,
                        out[index]["perf"]["cpu_ms"], out[index]["perf"]["api_calls"], out[index]["perf"]["by_tag"])
    for index, r in out.items():
        if r["status"] == "SIGNAL":
            c, lv = r["contract"], r["levels"]
            logger.info("[index_scalp] %s %s window since %s (trend %s, age %s bars) score=%+d %g @%.2f ask | index "
                        "SL %.1f T1 %.1f T2 %s | FVG %s | R:R gross %.2f net %.2f | exit by %s | exp %s",
                        index, r["direction"], f"{r['since']:%H:%M}", f"{r['trend_since']:%H:%M}", r["age_bars"],
                        r["score"], c["strike"], lv["premium"]["entry"], lv["index"]["stop"], lv["index"]["t1"],
                        lv["index"]["t2"] if lv["index"]["t2"] is not None else lv["index"].get("t2_status"),
                        lv["index"].get("fvg"), lv["rr_gross"], lv["rr_net"], f"{r['time_stop']:%H:%M}", r.get("expiry"))
        else:
            logger.info("[index_scalp] %s no signal: %s", index, r["reason"])
        for n in (r.get("direction_read") or {}).get("feed_notes", []):
            logger.info("[index_scalp] %s feed note: %s", index, n)
    return out


try:
    import streamlit as st

    @st.cache_data(ttl=60, show_spinner=False)
    def cached_index_scalps() -> dict:
        """One computation per minute no matter how many browser sessions are open."""
        return compute_index_scalps()
except Exception:                      # pragma: no cover
    def cached_index_scalps() -> dict:
        return compute_index_scalps()
