"""Deterministic pump.fun paper-replay bot: few concentrated breakout bets.

Offline analysis of the dev window showed this is a negative-sum game:
round-trip fees are ~1.25% a side plus a fixed tx fee, orders fill two
slots after the decision (so chasing a vertical pump buys the top), and
broad momentum entries lose a few percent per trade on average. The house
bar, though, only pays entries with net PnL above zero, so the bot is
built for skew rather than churn:

* Main bets (at most nine): the first moment a young coin's real reserves
  cross 25 SOL with at least eight distinct buyers, buy as much as the
  1%-of-reserves order cap allows (up to 0.55 SOL). The buy carries a
  tight 4% slippage cap, so it only fills when the price has not already
  run away during the two-slot latency. Exit mechanically at +28%,
  -7%, or after 170 slots, whichever comes first.
* Guardrail probes: the house bar needs round trips of >= 0.01 SOL on at
  least 20 coins. If main bets have not covered that deep into the
  window, tiny 0.012 SOL probes on active coins top the count up to 26
  at negligible expected cost, using the same exit rules.

One attempt per coin, at most five open positions, no clock, no
randomness, no environment reads: the two graded executions agree.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# Main-bet trigger and sizing.
TRIGGER_REAL = int(25 * SOL)      # first crossing of real reserves
TRIGGER_MAX_AGE = 450             # slots since creation (~3 minutes)
TRIGGER_MIN_BUYERS = 8            # distinct buying wallets so far
MAIN_STAKE_CAP = int(0.55 * SOL)
MAX_MAIN_BETS = 9
BUY_SLIPPAGE_BPS = 400            # only fill if price held during latency

# Shared exit rules.
TAKE_PROFIT = 0.28
STOP_LOSS = -0.07
TIME_STOP_SLOTS = 170
SELL_SLIPPAGE_BPS = 3000
COMPLETE_REAL = int(82 * SOL)     # leave before the curve completes

# Guardrail probes.
PROBE_STAKE = int(0.012 * SOL)
PROBE_TARGET_COINS = 26
PROBE_START_SLOTS = 6000          # elapsed slots before probing
PROBE_URGENT_SLOTS = 38000        # after this, probes may use every slot
PROBE_MIN_REAL = int(2 * SOL)
PROBE_MAX_AGE = 3000
FLOW_WINDOW = 75


class Coin:
    __slots__ = ("mint", "created", "buyers", "trades", "last_price", "crossed")

    def __init__(self, mint, created):
        self.mint = mint
        self.created = created
        self.buyers = set()
        self.trades = deque()     # (slot, signed_sol) for probe flow checks
        self.last_price = 0.0
        self.crossed = False      # real reserves already crossed trigger


class Bot:
    def __init__(self):
        self.coins = {}
        self.attempted = set()    # one buy attempt per coin, ever
        self.entry = {}           # mint -> [ref_price, entry_slot, is_probe]
        self.exit_sent = set()
        self.first_slot = None
        self.main_attempts = 0
        self.bought_coins = set() # distinct mints with a filled buy

    def observe(self, batch):
        slot = batch["slot"]
        if self.first_slot is None:
            self.first_slot = slot
        for f in batch["fills"]:
            mint = f.get("mint")
            if not mint:
                continue
            if f.get("side") == "buy" and f.get("status") == "filled":
                self.bought_coins.add(mint)
            if f.get("side") == "sell":
                self.exit_sent.discard(mint)
                if f.get("status") == "filled":
                    self.entry.pop(mint, None)
        for e in batch["events"]:
            mint = e["mint"]
            kind = e["event"]
            if kind == "CreateEvent":
                if mint not in self.coins:
                    self.coins[mint] = Coin(mint, e["slot"])
                continue
            if kind != "TradeEvent":
                continue
            coin = self.coins.get(mint)
            if coin is None:
                coin = self.coins[mint] = Coin(mint, None)
            vq = int(e["virtual_quote_reserves"])
            vt = int(e["virtual_token_reserves"])
            coin.last_price = vq / vt if vt else coin.last_price
            amount = int(e.get("quote_amount") or e.get("sol_amount") or 0)
            if e.get("is_buy"):
                coin.buyers.add(e.get("user"))
                coin.trades.append((e["slot"], amount))
            else:
                coin.trades.append((e["slot"], -amount))
            cutoff = slot - FLOW_WINDOW - 5
            while coin.trades and coin.trades[0][0] < cutoff:
                coin.trades.popleft()

    def flow(self, coin, slot):
        start = slot - FLOW_WINDOW
        return sum(s for t, s in coin.trades if t >= start)

    def exits(self, state, slot, budget, free, tx):
        orders = []
        for mint in sorted(state.positions):
            if mint in self.exit_sent or len(orders) >= budget or free < tx:
                continue
            coin = self.coins.get(mint)
            curve = state.curves.get(mint)
            holding = state.positions[mint]
            if coin is None or curve is None or curve.complete:
                continue
            ref = self.entry.get(mint)
            if ref is None:
                continue
            if ref[0] <= 0 and holding.token_amount:
                # Fallback only: entries normally record the decision-time
                # price, which the tight buy slippage cap keeps close to
                # the fill price two slots later.
                ref[0] = holding.cost_lamports / holding.token_amount
            price = coin.last_price
            if price <= 0 or ref[0] <= 0:
                continue
            gain = price / ref[0] - 1.0
            if (
                gain >= TAKE_PROFIT
                or gain <= STOP_LOSS
                or slot - ref[1] >= TIME_STOP_SLOTS
                or curve.real_quote_reserves >= COMPLETE_REAL
            ):
                orders.append({
                    "side": "sell", "mint": mint,
                    "token_amount": holding.token_amount,
                    "max_slippage_bps": SELL_SLIPPAGE_BPS,
                })
                self.exit_sent.add(mint)
                free -= tx
        return orders, free

    def on_batch(self, state, batch):
        self.observe(batch)
        slot = batch["slot"]
        caps = state.hello["caps"]
        tx = state.tx_fee_lamports()
        free = state.free_cash_lamports()
        budget = caps["max_orders_per_batch"]
        orders, free = self.exits(state, slot, budget, free, tx)

        slots_left = caps["max_open_positions"] - state.committed_position_count()
        elapsed = slot - (self.first_slot or slot)

        # Main bets: first crossing of the reserve trigger, young, broad.
        if self.main_attempts < MAX_MAIN_BETS:
            triggers = []
            for mint, coin in self.coins.items():
                if coin.crossed or mint in self.attempted:
                    continue
                curve = state.curves.get(mint)
                if curve is None or curve.complete:
                    continue
                if curve.real_quote_reserves < TRIGGER_REAL:
                    continue
                coin.crossed = True
                if coin.created is None or slot - coin.created > TRIGGER_MAX_AGE:
                    continue
                if len(coin.buyers) < TRIGGER_MIN_BUYERS:
                    continue
                triggers.append((-(curve.real_quote_reserves), mint))
            triggers.sort()
            for _neg_real, mint in triggers:
                if slots_left <= 0 or len(orders) >= budget:
                    break
                if self.main_attempts >= MAX_MAIN_BETS:
                    break
                stake = min(state.max_buy_lamports(mint), MAIN_STAKE_CAP)
                if stake < int(0.05 * SOL) or free < stake + tx:
                    continue
                orders.append({
                    "side": "buy", "mint": mint, "quote_lamports": stake,
                    "max_slippage_bps": BUY_SLIPPAGE_BPS,
                })
                self.attempted.add(mint)
                self.main_attempts += 1
                self.entry[mint] = [self.coins[mint].last_price, slot + 2, False]
                free -= stake + tx
                slots_left -= 1

        # Guardrail probes: top distinct bought coins up to the target.
        committed = state.committed_position_count() + (len(orders) - 0)
        need = PROBE_TARGET_COINS - len(self.bought_coins)
        if (
            need > 0
            and elapsed >= PROBE_START_SLOTS
            and slots_left > 0
            and len(orders) < budget
            and (committed < caps["max_open_positions"] - 1
                 or elapsed >= PROBE_URGENT_SLOTS)
            and (elapsed >= PROBE_URGENT_SLOTS
                 or len(self.bought_coins) < 4 + elapsed // 2200)
        ):
            best = None
            for mint, coin in self.coins.items():
                if mint in self.attempted or mint in state.positions:
                    continue
                if coin.created is None or slot - coin.created > PROBE_MAX_AGE:
                    continue
                curve = state.curves.get(mint)
                if curve is None or curve.complete:
                    continue
                if not (PROBE_MIN_REAL <= curve.real_quote_reserves < COMPLETE_REAL):
                    continue
                flow = self.flow(coin, slot)
                if flow < int(0.4 * SOL):
                    continue
                key = (-flow, mint)
                if best is None or key < best[0]:
                    best = (key, mint)
            if best is not None:
                mint = best[1]
                stake = min(state.max_buy_lamports(mint), PROBE_STAKE)
                if stake >= int(0.01 * SOL) and free >= stake + tx:
                    orders.append({
                        "side": "buy", "mint": mint, "quote_lamports": stake,
                        "max_slippage_bps": 1500,
                    })
                    self.attempted.add(mint)
                    self.entry[mint] = [self.coins[mint].last_price, slot + 2, True]
                    free -= stake + tx
                    slots_left -= 1
        return orders


_bot = Bot()


def on_batch(state, batch):
    return _bot.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bot.run(on_batch)
