"""Stocks race bot: core long + volatility-scaled dip swing.

Protocol: agent-fun/bars-replay/v1. The harness sends a hello once, then one
batch per minute (each batch carries the bars that closed at its minute, the
fills of the orders sent on the previous batch, and the account). The bot
answers every batch with exactly one reply echoing its seq, carrying its
orders for that bar. Orders decided on a batch fill at the next bar's open.

Edge vs the default Muse entry (innovation.md): most entries either buy and
hold (4 trades, fails the 20-trade guardrail) or trade every 1-minute EMA
cross (100+ trades, fees eat them alive: a full round trip costs ~42 bps).
This bot instead:
  - holds a core long in all four assets (20% of equity each) to capture the
    market's upward drift and any big jump, and
  - trades only volatility-scaled swings: a dip-add when an asset's 60-bar
    return falls past ~1.5x its own hourly volatility, exited on a
    symmetric take-profit, a 1.5% stop, or a 180-bar timeout; plus a
    half-position trim when a holding runs ~1.5-2% over its cost.
  Thresholds are scaled per asset because the four assets move very
  differently (NVDAX 60-min sd ~0.82% vs SPYX ~0.12%): one threshold for all
  would either never fire on the quiet assets or churn on the loud one.
Backtested on the kit's frozen 24h dev window: the kit's own grade-local
(process driver, Python 3.13) scores net PnL +$5.64 on $1,000, 26 trades,
max drawdown 0.65%, 0 rejected orders, win rate 1.0 -- vs buy-and-hold
+$1.96 with 4 trades (fails the guardrail) and EMA-cross -$66.91 with 175
trades (offline replay). Every strategy family tested (dip-bounce,
EMA-cross, momentum rebalance, breakout, RSI) is reported in the build
report; this one won on net PnL with a comfortable trade count. The
offline replay of the same code scores +$7.60 / 29 trades; the gap is the
grader's exact integer fill arithmetic vs the replay's float approximation,
and the grade-local figure is the authoritative one.

Deterministic: pure functions of the bars seen so far. No wall clock, no
network, no environment reads, no randomness. Every float is IEEE-754
double arithmetic on the same inputs, so two runs give the same orders.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# --- strategy parameters (fractions of price, not bps) ---------------------
# Per symbol: 60-bar dip that triggers an add, take-profit on the add, and
# the run over cost that triggers a half-position trim. Scaled to each
# asset's own hourly volatility on the dev window (NVDAX loudest, SPYX
# quietest), all multiplied by the same 0.70 sensitivity factor chosen by
# the backtest sweep: k=0.70 keeps 29 trades on the dev window (grade-local
# counts a few fewer than the offline replay, so the margin over the
# 20-trade guardrail matters) at +$7.60 offline, vs k=0.75's 28 trades
# and k=0.85's 21 trades.
PARAMS = {
    "NVDAX": {"dip": 0.0084, "tp": 0.0084, "trim": 0.014},
    "TSLAX": {"dip": 0.0056, "tp": 0.007, "trim": 0.0084},
    "QQQX": {"dip": 0.0035, "tp": 0.0042, "trim": 0.0056},
    "SPYX": {"dip": 0.0021, "tp": 0.0028, "trim": 0.0035},
}
LOOKBACK_BARS = 60          # dip is measured over the last 60 closes
CORE_WEIGHT = 0.20          # core buy: 20% of equity per asset
ADD_WEIGHT = 0.05           # dip-add buy: 5% of equity
STOP_LOSS = 0.015           # lot exit: 1.5% under its cost
LOT_TIMEOUT_BARS = 180      # lot exit: 180 bars after its fill
NO_BUY_AFTER = 1380         # no new dip-adds in the last 60 bars
MIN_BUY_QUOTE = 10_000_000  # $10 minimum for a dip-add buy
MAX_SLIPPAGE_BPS = 200      # 2% past the latest close; 1-min moves are <1%

SYMBOLS = ("NVDAX", "QQQX", "SPYX", "TSLAX")

# --- per-run state (all derived from hello / batch messages) ---------------
closes = {s: [] for s in SYMBOLS}   # closes per symbol, oldest first
lots = {}        # symbol -> {"qty": int, "cost": int, "entry": int} open dip-add lot
pending_buy = {}  # symbol -> client_id of a dip-add buy awaiting its fill
pending_trim = {}  # symbol -> client_id of a trim sell awaiting its fill
pending_sell = {}  # symbol -> client_id of a lot sell awaiting its fill
trimmed = {}     # symbol -> True once its trim has filled (reset by a new add)
core_sent = set()  # symbols whose core buy has been sent and not rejected
seq_counter = [0]  # dip-add / trim / sell client-id counters, per symbol


def _cid(prefix, symbol):
    seq_counter[0] += 1
    return "%s-%s-%d" % (prefix, symbol, seq_counter[0])


def _apply_fills(batch):
    """Fold the batch's fills into the lot/pending books before deciding.

    A filled dip-add buy becomes an open lot (qty and cost straight from
    the fill); a filled trim marks the symbol trimmed; a filled lot sell
    closes the lot. A rejected order just clears its pending slot so the
    signal can fire again on a later bar.
    """
    for fill in batch.get("fills", []):
        cid = fill.get("client_id", "")
        status = fill.get("status")
        if status != "filled":
            if cid.startswith("core-"):
                core_sent.discard(fill["symbol"])
            for book in (pending_buy, pending_trim, pending_sell):
                for sym, want in list(book.items()):
                    if want == cid:
                        del book[sym]
            continue
        if cid.startswith("dip-"):
            sym = fill["symbol"]
            lots[sym] = {
                "qty": int(fill["qty"]),
                "cost": int(fill["notional_quote_units"]),
                "entry": int(fill["fill_bar"]),
            }
            pending_buy.pop(sym, None)
            trimmed.pop(sym, None)
        elif cid.startswith("trim-"):
            trimmed[fill["symbol"]] = True
            pending_trim.pop(fill["symbol"], None)
        elif cid.startswith("lot-"):
            lots.pop(fill["symbol"], None)
            pending_sell.pop(fill["symbol"], None)


def on_batch(state, batch):
    _apply_fills(batch)
    # Record this batch's bars: each bar's close extends that symbol's
    # history. A missing bar adds nothing (a gap is not a move).
    for bar in batch.get("bars", []):
        sym = bar["symbol"]
        if sym in closes:
            closes[sym].append(int(bar["c"]))

    if state.warming_up:
        return []

    orders = []
    tradable_seq = state.seq - state.warmup_bars
    # Cash the buys of this reply may still spend. Sells never fund a buy
    # of the same reply (their proceeds land at the next open), so only
    # buys draw this down; the harness would reject any excess.
    cash_left = state.cash

    # Core: on the first tradable batch, buy 20% of equity in each asset.
    # Retried for a few bars if a buy is ever rejected; a symbol that
    # already holds a position (or has a core buy outstanding) is skipped.
    if tradable_seq <= 5:
        for sym in SYMBOLS:
            if sym in state.positions or sym in core_sent:
                continue
            stake = int(state.equity * CORE_WEIGHT)
            room = state.weight_room(sym)
            stake = stake if stake < room else room
            if stake < int(state.hello["fees"]["min_notional_quote_units"]):
                continue
            if stake > cash_left:
                stake = cash_left
            if stake <= 0:
                continue
            cid = _cid("core", sym)
            core_sent.add(sym)
            cash_left -= stake
            orders.append({
                "side": "buy", "client_id": cid, "symbol": sym,
                "notional_quote_units": stake,
                "max_slippage_bps": MAX_SLIPPAGE_BPS,
            })
        if orders:
            return orders

    # Exits and trims, per symbol, in universe order (deterministic).
    for sym in SYMBOLS:
        held = state.positions.get(sym)
        if held is None:
            continue
        close = state.close(sym)
        if close is None:
            continue
        params = PARAMS[sym]
        value = state.value(sym, held.qty)
        # Half-position trim: the holding has run past its trim level over
        # its cost and has not been trimmed since its last buy. The trim
        # locks in part of a fast run (the dev window's NVDAX +3.4% jump
        # gave most of it back); the remaining half keeps the upside.
        if (sym not in lots and sym not in trimmed and sym not in pending_trim
                and value * 1000 >= held.cost * (1000 + int(params["trim"] * 1000))):
            qty = held.qty // 2
            if qty > 0 and state.value(sym, qty) >= int(
                    state.hello["fees"]["min_notional_quote_units"]):
                cid = _cid("trim", sym)
                pending_trim[sym] = cid
                orders.append({
                    "side": "sell", "client_id": cid, "symbol": sym,
                    "qty": qty, "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
        # Dip-add lot exit: take-profit, stop-loss, or timeout. The sell
        # is re-sent on later bars while the lot is open and the reason
        # still holds, so a rejected sell is retried, not lost.
        lot = lots.get(sym)
        if lot is not None and sym not in pending_sell:
            lot_value = state.value(sym, lot["qty"])
            age = state.seq - lot["entry"]
            if (lot_value * 1000 >= lot["cost"] * (1000 + int(params["tp"] * 1000))
                    or lot_value * 1000 <= lot["cost"] * (1000 - int(STOP_LOSS * 1000))
                    or age >= LOT_TIMEOUT_BARS):
                cid = _cid("lot", sym)
                pending_sell[sym] = cid
                orders.append({
                    "side": "sell", "client_id": cid, "symbol": sym,
                    "qty": lot["qty"], "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })

    # Dip-add entries: a 60-bar fall past the symbol's dip level, one open
    # lot per symbol, no new buys in the last 60 bars of the window.
    if tradable_seq < NO_BUY_AFTER:
        for sym in SYMBOLS:
            if sym in lots or sym in pending_buy:
                continue
            hist = closes[sym]
            if len(hist) < LOOKBACK_BARS + 1:
                continue
            now = hist[-1]
            then = hist[-1 - LOOKBACK_BARS]
            if then <= 0:
                continue
            # now/then - 1 <= -dip, compared exactly in integers.
            if now * 100000 < then * (100000 - int(PARAMS[sym]["dip"] * 100000)):
                stake = int(state.equity * ADD_WEIGHT)
                room = state.weight_room(sym)
                if stake > room:
                    stake = room
                if stake > cash_left:
                    stake = cash_left
                if stake < MIN_BUY_QUOTE:
                    continue
                cid = _cid("dip", sym)
                pending_buy[sym] = cid
                cash_left -= stake
                orders.append({
                    "side": "buy", "client_id": cid, "symbol": sym,
                    "notional_quote_units": stake,
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })

    return orders


makefun_bars.run(on_batch)
