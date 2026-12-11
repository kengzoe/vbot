import asyncio, json, os, logging
from datetime import datetime, timezone, date, timedelta
import numpy as np
import pandas as pd
import websockets
import aiohttp
from aiohttp import web

# ============================================================
# CONFIGURATION
# ============================================================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_TOKEN_HERE")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "YOUR_CHAT_ID_HERE")

ENDPOINT = "wss://api.derivws.com/trading/v1/options/ws/public?app_id=1089"
H1_GRAN, M15_GRAN, M5_GRAN = 3600, 900, 300
SYMBOLS = ["R_100", "1HZ75V", "stpRNG5", "R_75", "stpRNG4", "stpRNG", "1HZ25V", "R_10", "R_30", "stpRNG3", "stpRNG2", "1HZ30V"]

SYMBOL_NAMES = {
    "R_50": "Volatility 50 Index", "R_100": "Volatility 100 Index",
    "1HZ75V": "Volatility 75 (1s) Index", "stpRNG5": "Step Index 500",
    "R_10": "Volatility 10 Index", "R_25": "Volatility 25 Index",
    "R_75": "Volatility 75 Index", "stpRNG": "Step Index",
    "stpRNG2": "Step Index 200", "stpRNG3": "Step Index 300",
    "stpRNG4": "Step Index 400", "R_30": "Volatility 30 Index",
    "1HZ10V": "Volatility 10 (1s) Index", "1HZ25V": "Volatility 25 (1s) Index",
    "1HZ50V": "Volatility 50 (1s) Index", "1HZ100V": "Volatility 100 (1s) Index",
    "1HZ30V": "Volatility 30 (1s) Index"
}

SYMBOL_PARAMS = {
    "R_50": {"target_cap": 4.0, "stop_buffer": 0.2},
    "R_100": {"target_cap": 3.0, "stop_buffer": 0.1},
    "1HZ75V": {"target_cap": 3.0, "stop_buffer": 0.1},
    "stpRNG5": {"target_cap": 3.0, "stop_buffer": 0.1},
    "R_75": {"target_cap": 4.0, "stop_buffer": 0.2},
    "R_10": {"target_cap": 3.0, "stop_buffer": 0.1},
    "R_30": {"target_cap": 3.0, "stop_buffer": 0.2},
    "stpRNG": {"target_cap": 3.0, "stop_buffer": 0.1},
    "stpRNG2": {"target_cap": 3.0, "stop_buffer": 0.1},
    "stpRNG3": {"target_cap": 4.0, "stop_buffer": 0.2},
    "stpRNG4": {"target_cap": 4.0, "stop_buffer": 0.2},
    "1HZ25V": {"target_cap": 4.0, "stop_buffer": 0.2},
    "1HZ30V": {"target_cap": 4.0, "stop_buffer": 0.2},
}

COST_PCT = 0.03
SWING_WINDOW = 5
FIB_LOW, FIB_HIGH = 0.50, 0.786
FIB_SHALLOW = 0.382
ATR_PERIOD = 14
GRADE_THRESHOLDS = {"A+": 2.4, "A": 2.1, "B": 1.8, "C": 1.5}
GRADE_LABELS = {"A+": "ELITE", "A": "HIGH", "B": "STANDARD", "C": "SPECULATIVE"}
CLOSED_STATUSES = ("tp2", "sl", "sl_after_tp1", "expired")

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

# ============================================================
# TRACKERS & STREAK / DRAWDOWN LOGIC
# ============================================================
daily_counts = {"A+": 0, "A": 0, "B": 0, "C": 0}
last_summary_date = datetime.now(timezone.utc).date()
last_weekly_report = None
last_signal_epoch = {}
active_signals = {}

class StreakTracker:
    def __init__(self):
        self.wins = 0
        self.r_gained = 0.0
        self.losses = 0
        self.loss_r = 0.0
        self.hype_thresholds = [3, 4, 5, 10, 15]
        self.loss_thresholds = [3, 6, 9]

    def record_trade(self, r_multiple):
        if r_multiple > 0:
            self.wins += 1
            self.r_gained += r_multiple
            self.losses = 0
            self.loss_r = 0.0
            if self.wins in self.hype_thresholds:
                return self.generate_hype_message()
        elif r_multiple < 0:
            self.losses += 1
            self.loss_r += r_multiple
            self.wins = 0
            self.r_gained = 0.0
            if self.losses in self.loss_thresholds:
                return self.generate_psych_message()
        else:
            self.wins = 0
            self.r_gained = 0.0
            self.losses = 0
            self.loss_r = 0.0
        return None

    def generate_hype_message(self):
        return (
            f"🔥 <b>SYNTHETICPULSE STREAK ALERT!</b> 🔥\n\n"
            f"The system is locked in. We just hit a <b>{self.wins}-trade win streak!</b>\n"
            f"💰 Secured: <b>+{self.r_gained:.2f}R</b> during this run.\n\n"
            f"No forcing, no tilting. Just executing the edge. ⚡️"
        )

    def generate_psych_message(self):
        return (
            f"🛑 <b>DRAWDOWN CHECK — STAY DISCIPLINED</b> 🛑\n\n"
            f"We've taken <b>{self.losses} losses in a row</b> ({self.loss_r:+.2f}R).\n"
            f"This is normal variance, not a broken system.\n\n"
            f"• Keep risk at 0.10% per trade.\n"
            f"• No revenge trading. No size increases.\n"
            f"• The edge plays out over hundreds of trades.\n\n"
            f"Trust the process. ⚡️"
        )

streak_tracker = StreakTracker()

# ============================================================
# STRATEGY HELPERS (V2.2 Logic - UNTOUCHED)
# ============================================================
def atr(df, p):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"]-df["low"], (df["high"]-pc).abs(), (df["low"]-pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/p, adjust=False).mean()

def detect_swings(df, window=SWING_WINDOW):
    if len(df) < window * 2 + 1: return []
    highs, lows = df["high"].values, df["low"].values
    out = []
    for i in range(window, len(df) - window):
        if highs[i] == max(highs[i-window:i+window+1]) and highs[i] > highs[i-1]:
            out.append({"idx": i, "type": 1, "price": float(highs[i]), "confirmed_at": i + window})
        if lows[i] == min(lows[i-window:i+window+1]) and lows[i] < lows[i-1]:
            out.append({"idx": i, "type": -1, "price": float(lows[i]), "confirmed_at": i + window})
    return out

def compute_h1_bias(h1, swings):
    n = len(h1); bias = np.zeros(n, dtype=int)
    ims = np.full(n, np.nan); ime = np.full(n, np.nan)
    ch, cl = [], []
    cur = 0; bull = (np.nan, np.nan); bear = (np.nan, np.nan); si = 0
    for i in range(n):
        while si < len(swings) and swings[si]["confirmed_at"] <= i:
            s = swings[si]; (ch if s["type"] == 1 else cl).append(s["price"]); si += 1
        close = h1["close"].iloc[i]
        if ch and close > ch[-1]:
            cur = 1
            lows = [p for p in cl if p < ch[-1]]
            if lows: bull = (lows[-1], ch[-1])
        elif cl and close < cl[-1]:
            cur = -1
            highs = [p for p in ch if p > cl[-1]]
            if highs: bear = (highs[-1], cl[-1])
        bias[i] = cur
        if cur == 1: ims[i], ime[i] = bull
        elif cur == -1: ims[i], ime[i] = bear
    return pd.DataFrame({"epoch": h1["epoch"].values, "bias": bias, "imp_s": ims, "imp_e": ime})

def detect_obs(df, swings):
    obs = []
    for s in swings:
        bp = s["idx"]
        if bp < 2: continue
        prev = df.iloc[bp - 1]
        if s["type"] == 1 and prev["close"] < prev["open"]:
            zl, zh = float(min(prev["open"], prev["close"])), float(max(prev["open"], prev["close"]))
            obs.append({"type": "bull", "low": zl, "high": zh, "formed_at": bp - 1})
        elif s["type"] == -1 and prev["close"] > prev["open"]:
            zl, zh = float(min(prev["open"], prev["close"])), float(max(prev["open"], prev["close"]))
            obs.append({"type": "bear", "low": zl, "high": zh, "formed_at": bp - 1})
    return obs

def detect_fvgs(df):
    fvgs = []
    highs, lows = df["high"].values, df["low"].values
    for i in range(2, len(df)):
        if lows[i] > highs[i-2]:
            fvgs.append({"type": "bull", "low": float(highs[i-2]), "high": float(lows[i]), "formed_at": i})
        elif highs[i] < lows[i-2]:
            fvgs.append({"type": "bear", "low": float(highs[i]), "high": float(lows[i-2]), "formed_at": i})
    return fvgs

def classify_pa(o, h, l, c, po, pc, ph, pl):
    body = abs(c - o); rng = h - l
    if rng == 0: return 0.0
    br = body / rng
    is_bull = c > o; is_bear = c < o
    prev_bull = pc > po; prev_bear = pc < po
    if is_bull and prev_bear and c > po and o < pc:
        return 1.0 if br >= 0.6 else 0.7
    if is_bear and prev_bull and c < po and o > pc:
        return 1.0 if br >= 0.6 else 0.7
    uw = h - max(o, c); lw = min(o, c) - l
    if lw > 2*body and lw > rng*0.5: return 0.9
    if uw > 2*body and uw > rng*0.5: return 0.9
    if h <= ph and l >= pl: return 0.6
    if br < 0.15: return 0.3
    return 0.0

def fib_zone_score(close, imp_s, imp_e, direction):
    if direction == 1:
        lo, hi = imp_s, imp_e; rng = hi - lo
        ret = (hi - close) / rng if rng > 0 else 0
        zl = hi - rng * FIB_HIGH; zh = hi - rng * FIB_LOW
    else:
        hi, lo = imp_s, imp_e; rng = hi - lo
        ret = (close - lo) / rng if rng > 0 else 0
        zl = lo + rng * FIB_LOW; zh = lo + rng * FIB_HIGH
    if FIB_LOW <= ret <= FIB_HIGH: return 1.0, zl, zh
    if FIB_SHALLOW <= ret < FIB_LOW: return 0.75, zl, zh
    return 0.0, zl, zh

def check_structure(swings, direction, idx):
    confirmed = [s for s in swings if s["confirmed_at"] <= idx]
    highs = sorted([s for s in confirmed if s["type"] == 1], key=lambda s: s["confirmed_at"])
    lows = sorted([s for s in confirmed if s["type"] == -1], key=lambda s: s["confirmed_at"])
    if len(highs) < 2 or len(lows) < 2: return False
    rh, ph = highs[-1]["price"], highs[-2]["price"]
    rl, pl = lows[-1]["price"], lows[-2]["price"]
    if direction == 1: return rh > ph and rl > pl
    return rh < ph and rl < pl

def compute_mtf(idx, direction, m15_swings, m5_swings):
    hits = sum([check_structure(m15_swings, direction, idx),
                check_structure(m5_swings, direction, idx)])
    return 1.0 if hits == 2 else 0.5 if hits == 1 else 0.0

def compute_snr(idx, low, high, direction, obs, fvgs, m15_swings, atr_val):
    mid = (low + high) / 2
    best = 0.0
    want = "bull" if direction == 1 else "bear"
    for s in m15_swings:
        if s["type"] != direction or s["confirmed_at"] > idx: continue
        if abs(s["price"] - mid) < atr_val * 0.3:
            if 1.0 > best: best = 1.0
    for ob in obs:
        if ob["type"] != want or ob["formed_at"] >= idx: continue
        if not (ob["high"] < low or ob["low"] > high):
            if 0.9 > best: best = 0.9
    for f in fvgs:
        if f["type"] != want or f["formed_at"] >= idx: continue
        if not (f["high"] < low or f["low"] > high):
            if 0.8 > best: best = 0.8
    if best == 0.0:
        for s in m15_swings:
            if s["type"] != direction or s["confirmed_at"] > idx: continue
            if abs(s["price"] - mid) < atr_val * 1.0:
                best = 0.5; break
    return best

def get_grade(total_score):
    if total_score >= GRADE_THRESHOLDS["A+"]: return "A+"
    elif total_score >= GRADE_THRESHOLDS["A"]: return "A"
    elif total_score >= GRADE_THRESHOLDS["B"]: return "B"
    elif total_score >= GRADE_THRESHOLDS["C"]: return "C"
    else: return "D"

def evaluate_symbol(symbol, h1, m15, m5):
    if len(h1) < 200 or len(m15) < 100 or len(m5) < 200: return None
    m15_closed = m15.iloc[:-1].copy().reset_index(drop=True)
    m5_closed = m5.iloc[:-1].copy().reset_index(drop=True)
    idx = len(m15_closed) - 1
    if idx < max(60, SWING_WINDOW + 5): return None
    row = m15_closed.iloc[idx]
    prev = m15_closed.iloc[idx - 1]
    h1_sw = detect_swings(h1)
    h1_bias = compute_h1_bias(h1, h1_sw)
    m15_sw = detect_swings(m15_closed)
    m5_sw = detect_swings(m5_closed)
    obs = detect_obs(m15_closed, m15_sw)
    fvgs = detect_fvgs(m15_closed)
    m15_atr = atr(m15_closed, ATR_PERIOD)
    epoch = int(row["epoch"])
    hep = h1_bias["epoch"].values
    hi = np.searchsorted(hep, epoch, side="right") - 1
    if hi < 0: return None
    h1r = h1_bias.iloc[hi]
    if h1r["bias"] == 0 or np.isnan(h1r["imp_s"]) or np.isnan(h1r["imp_e"]): return None
    direction = int(h1r["bias"])
    imp_s, imp_e = float(h1r["imp_s"]), float(h1r["imp_e"])
    fib_score, zl, zh = fib_zone_score(float(row["close"]), imp_s, imp_e, direction)
    pa_score = classify_pa(float(row["open"]), float(row["high"]), float(row["low"]),
                            float(row["close"]), float(prev["open"]), float(prev["close"]),
                            float(prev["high"]), float(prev["low"]))
    if pa_score < 0.6: return None
    mtf_score = compute_mtf(idx, direction, m15_sw, m5_sw)
    cur_atr = float(m15_atr.iloc[idx])
    if np.isnan(cur_atr) or cur_atr == 0: return None
    snr_score = compute_snr(idx, zl, zh, direction, obs, fvgs, m15_sw, cur_atr)
    if snr_score < 0.5: return None
    total = mtf_score + pa_score + snr_score
    grade = get_grade(total)
    if grade == "D": return None
    params = SYMBOL_PARAMS.get(symbol, {"target_cap": 3.0, "stop_buffer": 0.1})
    stop_buffer = params["stop_buffer"]; target_cap = params["target_cap"]
    entry = float(row["close"])
    if direction == 1:
        stop = min(zl, float(row["low"])) - (cur_atr * stop_buffer)
    else:
        stop = max(zh, float(row["high"])) + (cur_atr * stop_buffer)
    risk = abs(entry - stop)
    raw_target_dist = abs(imp_e - entry)
    max_target_dist = cur_atr * target_cap
    effective_target_dist = min(raw_target_dist, max_target_dist)
    if effective_target_dist < risk: return None
    if direction == 1:
        target_1 = entry + risk; target_final = entry + effective_target_dist
    else:
        target_1 = entry - risk; target_final = entry - effective_target_dist
    return {
        "epoch": epoch, "grade": grade, "direction": direction, "entry": entry, "stop": stop,
        "tp1": target_1, "tp2": target_final, "risk_pct": (risk / entry) * 100,
        "rr_ratio": effective_target_dist / risk, "score_total": total,
        "score_mtf": mtf_score, "score_pa": pa_score, "score_snr": snr_score, "atr": cur_atr,
    }

async def fetch(symbol, gran, total):
    all_c, seen = [], set()
    try:
        async with websockets.connect(ENDPOINT, ping_interval=None, ping_timeout=None) as ws:
            end, req, last = "latest", 0, None
            while len(all_c) < total:
                req += 1
                await ws.send(json.dumps({"ticks_history": symbol, "adjust_start_time": 1, "count": 2000,
                                          "end": end, "granularity": gran, "style": "candles", "req_id": req}))
                msg = json.loads(await asyncio.wait_for(ws.recv(), 30))
                if "error" in msg: return pd.DataFrame()
                c = msg.get("candles", [])
                if not c: break
                new = [x for x in c if int(x["epoch"]) not in seen]
                if not new: break
                for x in new: seen.add(int(x["epoch"]))
                all_c = new + all_c
                oldest = int(new[0]["epoch"])
                if last is not None and oldest >= last: break
                last, end = oldest, str(oldest - 1)
                await asyncio.sleep(0.05)
    except Exception as e:
        logging.error(f"Fetch error {symbol}: {e}")
        return pd.DataFrame()
    df = pd.DataFrame([{"epoch": int(x["epoch"]), "open": float(x["open"]), "high": float(x["high"]),
                        "low": float(x["low"]), "close": float(x["close"])} for x in all_c])
    return df.drop_duplicates("epoch").sort_values("epoch").reset_index(drop=True)

async def fetch_ticks(symbol, start, end="latest"):
    all_t, seen = [], set()
    try:
        async with websockets.connect(ENDPOINT, ping_interval=None, ping_timeout=None, max_size=2**24) as ws:
            cur_end, req, last = end, 0, None
            while True:
                req += 1
                await ws.send(json.dumps({"ticks_history": symbol, "style": "ticks",
                                          "count": 5000, "end": cur_end, "req_id": req}))
                msg = json.loads(await asyncio.wait_for(ws.recv(), 30))
                if "error" in msg: return []
                t = msg.get("ticks", [])
                if not t: break
                new = [x for x in t if int(x["epoch"]) not in seen]
                if not new: break
                for x in new: seen.add(int(x["epoch"]))
                all_t = new + all_t
                oldest = int(new[0]["epoch"])
                if oldest <= start: break
                if last is not None and oldest >= last: break
                last, cur_end = oldest, str(oldest - 1)
                await asyncio.sleep(0.05)
    except Exception as e:
        logging.error(f"Tick fetch error {symbol}: {e}")
        return []
    ticks = sorted([{"epoch": int(x["epoch"]), "quote": float(x["quote"])} for x in all_t],
                   key=lambda z: z["epoch"])
    return [z for z in ticks if z["epoch"] >= start]

async def send_message(text, session):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"}
    try:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            body = await resp.text()
            if resp.status == 200: logging.info("📤 Telegram message sent.")
            else: logging.error(f"❌ Telegram send failed: {resp.status} {body}")
    except Exception as e:
        logging.error(f"Telegram error: {e}", exc_info=True)

# ============================================================
# DATABASE RECORDER (Supabase REST)
# ============================================================
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")

def _sb_headers():
    return {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "return=representation",
    }

async def db_insert_trade(session, symbol, sig):
    if not SUPABASE_URL or not SUPABASE_KEY:
        return
    row = {
        "signal_key": f"{symbol}_{sig['epoch']}",
        "symbol": symbol,
        "name": SYMBOL_NAMES.get(symbol, symbol),
        "direction": sig["direction"],
        "grade": sig["grade"],
        "score": sig["score_total"],
        "entry": sig["entry"], "sl": sig["stop"],
        "tp1": sig["tp1"], "tp2": sig["tp2"],
        "rr": sig["rr_ratio"], "risk_pct": sig["risk_pct"],
        "status": "open",
    }
    try:
        async with session.post(f"{SUPABASE_URL}/rest/v1/trades",
                                json=row, headers=_sb_headers(),
                                timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status not in (200, 201):
                logging.error(f"DB insert failed: {resp.status} {await resp.text()}")
    except Exception as e:
        logging.error(f"DB insert error: {e}")

async def db_update_outcome(session, symbol, sig, event, r_multiple):
    if event == "tp1":
    try:
    total = len(rs)
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
        header.rstrip("\n"),
        "Content-Type": "application/json",
    key = f"{symbol}_{sig['epoch']}"
        return []
# BEAUTIFIED TEXT SIGNAL SENDER
async def db_insert_trade(session, symbol, sig):
        return []
    closed = [r for r in rows if r.get("status") in CLOSED_STATUSES and r.get("r_multiple") is not None]
# ============================================================
    return {

        f"🥇 <b>Best Symbol:</b> {best_sym} ({by_sym[best_sym]:+.2f}R)",
async def send_signal(symbol, signal, session):
    elif event == "sl_after_tp1":
    rs = [float(r["r_multiple"]) for r in closed]
    for r in closed:
            if resp.status != 200:
        eq += x
    by_sym = {}

        "Prefer": "return=representation",
def fmt_weekly_report(rows):
        f"🥶 <b>Worst Symbol:</b> {worst_sym} ({by_sym[worst_sym]:+.2f}R)",
    url = f"{SUPABASE_URL}/rest/v1/trades?select=*&order=closed_at.desc"
    global daily_counts
    except Exception as e:
        f"🎯 <b>Best Single Trade:</b> {best_trade:+.2f}R",
    grade = signal["grade"]
    if grade in daily_counts:
                                json=row, headers=_sb_headers(),
    return "\n".join(lines)
        daily_counts[grade] += 1
    }
    grade_emoji = {"A+": "🏆", "A": "⭐", "B": "✅", "C": "📊"}.get(grade, "📊")
        logging.error(f"DB fetch error: {e}")
        "rr": sig["rr_ratio"], "risk_pct": sig["risk_pct"],

        fields = {"status": "tp2", "r_multiple": r_multiple, "closed_at": now_iso}
        s = r.get("name") or r.get("symbol") or "?"
    best_sym = max(by_sym, key=by_sym.get)
        by_sym[s] = by_sym.get(s, 0.0) + float(r["r_multiple"])
    wr = (wins / total * 100) if total else 0.0
    ]
    dir_text = "🟢 𝗕𝗨𝗬" if is_buy else "🔴 𝗘𝗟𝗟"
    except Exception as e:
        "tp1": sig["tp1"], "tp2": sig["tp2"],
        "<i>Transparency builds trust. The edge plays out over the sample. ⚡️</i>",
    is_buy = signal["direction"] == 1
        return
    for x in rs:
    be = sum(1 for x in rs if x == 0)
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
                               timeout=aiohttp.ClientTimeout(total=15)) as resp:
            if resp.status not in (200, 201):
        logging.error(f"DB insert error: {e}")
            return body if isinstance(body, list) else []
        logging.error(f"Telegram error: {e}", exc_info=True)
        "score": sig["score_total"],
    elif event == "tp2":
    }

        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as resp:
        f"📈 <b>{real_name}</b> <code>({symbol})</code>  |  {dir_text}\n"
        async with session.post(f"{SUPABASE_URL}/rest/v1/trades",
    now_iso = datetime.now(timezone.utc).isoformat()
    if since:
        logging.error(f"Tick fetch error {symbol}: {e}")
    total_r = sum(rs)
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")

async def send_message(text, session):
            body = await resp.text()
        f"{grade_emoji} <b>{to_small_caps('Grade')}:</b> {grade} — {to_small_caps(grade_label)}\n"
        url += f"&closed_at=gte.{since.isoformat()}"
        return []
# ============================================================
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
            if resp.status == 200: logging.info("📤 Telegram message sent.")
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
    ticks = sorted([{"epoch": int(x["epoch"]), "quote": float(x["quote"])} for x in all_t],
# DATABASE RECORDER (Supabase REST)
                last, cur_end = oldest, str(oldest - 1)
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"}
            else: logging.error(f"❌ Telegram send failed: {resp.status} {body}")
        f"📍 <b>{to_small_caps('Entry')}:</b> <code>{signal['entry']:.5g}</code>\n"
                   key=lambda z: z["epoch"])
                await asyncio.sleep(0.05)
        f"🛑 <b>{to_small_caps('SL')}:</b> <code>{signal['stop']:.5g}</code> <i>(Risk: {signal['risk_pct']:.2f}%)</i>\n\n"
        f"🎯 <b>{to_small_caps('TP 1')}:</b> <code>{signal['tp1']:.5g}</code>\n"
        f"🎯 <b>{to_small_caps('TP 2')}:</b> <code>{signal['tp2']:.5g}</code> <i>(Runner)</i>\n\n"
        f"⚖️ <b>{to_small_caps('R/R')}:</b> 1 : {signal['rr_ratio']:.2f}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"<i>zoe</i>"
    )
    await send_message(msg, session)
    await db_insert_trade(session, symbol, signal)

async def send_daily_journal(session):
    global daily_counts
    today_date = datetime.now(timezone(timedelta(hours=3))).strftime('%Y-%m-%d')
    total = sum(daily_counts.values())
    msg = (
        f"📊 <b>{to_small_caps('Daily Market Journal')}</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"📅 <b>{to_small_caps('Date')}:</b> {today_date}\n"
        f"🎯 <b>{to_small_caps('Total Setups')}:</b> {total}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        f"🏆 <b>{to_small_caps('A+ Signals')}:</b> {daily_counts.get('A+',0)}\n"
        f"⭐ <b>{to_small_caps('A Signals')}:</b> {daily_counts.get('A',0)}\n"
        f"✅ <b>{to_small_caps('B Signals')}:</b> {daily_counts.get('B',0)}\n"
        f"📊 <b>{to_small_caps('C Signals')}:</b> {daily_counts.get('C',0)}\n\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    )
    await send_message(msg, session)

async def send_outcome_message(symbol, sig, event, session):
    elif event == "sl_after_tp1":
        title = "⚖️ " + to_small_caps("STOPPED AFTER TP1")
            await db_update_outcome(session, symbol, sig, "expired", r)
            if ev == "sl":
                finished = True
        try:
                    votes = []
        footer = "🛡️ " + to_small_caps("tp1 banked · remainder closed at BE")
        title = "⌛ " + to_small_caps("TRADE EXPIRED · CLOSED AT MARKET")
    if not active_signals:
                m = streak_tracker.record_trade(r)
        f"<i>zoe</i>"
        f"{price_line}\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n{footer}\n"
# OUTCOME CHECKER (TICK-LEVEL, no guessing)
async def send_daily_journal(session):
        f"📊 <b>{to_small_caps('Daily Market Journal')}</b>\n"
        footer = "🏆 " + to_small_caps(f"full target reached · R/R 1 : {sig['rr_ratio']:.2f}")
            await send_outcome_message(symbol, sig, "expired", session)
                if p >= cur_stop: ev = "sl"
                await send_outcome_message(symbol, sig, tag, session)
        f"🎯 <b>{to_small_caps('TP 2')}:</b> <code>{signal['tp2']:.5g}</code> <i>(Runner)</i>\n\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    await send_message(msg, session)

    msg = (
        f"{title}\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        for z in ticks:
            elif ev == "tp2":

        price_line = f"✅ <b>{to_small_caps('TP1')}:</b> <code>{sig['tp1']:.5g}</code>"
    elif event == "tp2":
    elif event == "expired":

                break
        title = "🎯 " + to_small_caps("TAKE PROFIT 1 HIT")

            move = (lastp - entry) / risk * d if risk > 0 else 0.0
                tag = "sl_after_tp1" if trade["tp1_done"] else "sl"
    )
    await db_insert_trade(session, symbol, signal)
    total = sum(daily_counts.values())
        f"🎯 <b>{to_small_caps('Total Setups')}:</b> {total}\n"
    await send_message(msg, session)
            del active_signals[key]
        f"🛑 <b>{to_small_caps('SL')}:</b> <code>{signal['stop']:.5g}</code> <i>(Risk: {signal['risk_pct']:.2f}%)</i>\n\n"
    today_date = datetime.now(timezone(timedelta(hours=3))).strftime('%Y-%m-%d')
    if event == "tp1":
        sig = trade["signal"]
            r = 0.5 + 0.5 * move if trade["tp1_done"] else move
                async with aiohttp.ClientSession() as session:
        f"🎯 <b>{to_small_caps('TP 1')}:</b> <code>{signal['tp1']:.5g}</code>\n"
        title = "🛑 " + to_small_caps("STOP LOSS HIT")
            p = z["quote"]
                if m: await send_message(m, session)
    global daily_counts
        f"📅 <b>{to_small_caps('Date')}:</b> {today_date}\n"
    )
        trade = active_signals[key]
                trade["tp2_done"] = True
                m = streak_tracker.record_trade(r)
        trade["tick_cursor"] = ticks[-1]["epoch"] + 1
                last_summary_date = current_date
                    and last_weekly_report != current_date):
                    await send_message(fmt_weekly_report(rows), session)
        f"⚖️ <b>{to_small_caps('R/R')}:</b> 1 : {signal['rr_ratio']:.2f}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            else:
# ============================================================
    global active_signals
        d = sig["direction"]
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        footer = "💡 " + to_small_caps("50% closed · move SL to breakeven")
        f"📊 <b>{to_small_caps('C Signals')}:</b> {daily_counts.get('C',0)}\n\n"
        price_line = f"🎯 <b>{to_small_caps('TP2')}:</b> <code>{sig['tp2']:.5g}</code> ✅"
        symbol, entry_epoch = key
            ticks = await fetch_ticks(symbol, trade.get("tick_cursor", entry_epoch))
                elif p >= tp1 and not trade["tp1_done"]: ev = "tp1"
            lastp = ticks[-1]["quote"] if ticks else entry
            if d == 1:
                cur_stop = entry
    entry = sig["entry"]
        entry, stop0, tp1, tp2 = sig["entry"], sig["stop"], sig["tp1"], sig["tp2"]
                else: ev = None
                r = 0.5 if tag == "sl_after_tp1" else -1.0
                await send_outcome_message(symbol, sig, "tp2", session)
    logging.info("🚀 Trading loop started. Checking every 15 minutes (3x Scan Mode).")
                        if h1.empty or m15.empty or m5.empty:
                if p <= cur_stop: ev = "sl"
        title = "🏆 " + to_small_caps("TAKE PROFIT 2 HIT · TRADE CLOSED")
    for key in list(active_signals.keys()):
                async with aiohttp.ClientSession() as session:
                        h1 = await fetch(symbol, H1_GRAN, 500)
        price_line = f"🛑 <b>{to_small_caps('SL')}:</b> <code>{sig['stop']:.5g}</code>"
        if (now_utc - trade["created_at"]).total_seconds() > 24 * 3600:
                await db_update_outcome(session, symbol, sig, tag, r)
            async with aiohttp.ClientSession() as session:
            continue
                elif p >= tp2: ev = "tp2"
                await db_update_outcome(session, symbol, sig, "tp2", r)
    msg = (
                r = 0.5 + 0.5 * sig["rr_ratio"]
                finished = True
        f"✅ <b>{to_small_caps('B Signals')}:</b> {daily_counts.get('B',0)}\n"
    await send_message(msg, session)
            elif ev == "tp1":
        risk = abs(entry - stop0)
        f"{direction_text} · <b>{to_small_caps('ENTRY')}:</b> <code>{entry:.5g}</code>\n"
    else:

    direction_text = "🟢 ʟᴏɴɢ / ʙᴜʏ" if sig["direction"] == 1 else "🔴 ꜱʜᴏʀᴛ / ꜱᴇʟʟ"
async def check_signal_outcomes(session):
    now_utc = datetime.now(timezone.utc)
                for symbol in SYMBOLS:
        f"⭐ <b>{to_small_caps('A Signals')}:</b> {daily_counts.get('A',0)}\n"
        ticks = await fetch_ticks(symbol, trade.get("tick_cursor", entry_epoch))
        if not ticks:
            continue
            if now_utc.hour == 0 and now_utc.minute < 15 and current_date != last_summary_date:
        cur_stop = trade.get("cur_stop", stop0)
                            logging.warning(f"⚠️ {symbol} Scan {scan_num}: Missing data.")
        finished = False

            del active_signals[key]
                else: ev = None
async def run_trading_loop():
                        m5 = await fetch(symbol, M5_GRAN, 500)
        footer = "📌 " + to_small_caps("closed at last price · recorded honestly")
        footer = "💼 " + to_small_caps(f"trade closed · risk {sig['risk_pct']:.2f}%")
            logging.info(f"⌛ {symbol} expired, closed at market R={r:.2f}")

                elif p <= tp1 and not trade["tp1_done"]: ev = "tp1"
        f"🏆 <b>{to_small_caps('A+ Signals')}:</b> {daily_counts.get('A+',0)}\n"
    real_name = SYMBOL_NAMES.get(symbol, symbol)
            now_utc = datetime.now(timezone.utc)
                    for scan_num in range(1, 4):
        price_line = f"⏱️ <b>{to_small_caps('24h limit reached')}</b>"
        return
    )
# ============================================================
                elif p <= tp2: ev = "tp2"
        f"📈 <b>{real_name}</b> <code>({symbol})</code>\n"
# ============================================================
                    rows = await db_fetch_closed_trades(session, since=now_utc - timedelta(days=7))
        price_line = f"❌ <b>{to_small_caps('SL')}:</b> <code>{sig['stop']:.5g}</code>"
                if m: await send_message(m, session)
        trade["cur_stop"] = cur_stop
            if (now_utc.weekday() == 6 and now_utc.hour == 18 and now_utc.minute < 15
                logging.info("📅 Sunday 18:00 UTC reached. Sending Weekly Report...")
                last_weekly_report = current_date
# BACKGROUND TRADING TASK (3x CONSENSUS)
                await send_outcome_message(symbol, sig, "tp1", session)
    while True:
                    await send_daily_journal(session)
                        m15 = await fetch(symbol, M15_GRAN, 500)
                await check_signal_outcomes(session)
                break
                trade["tp1_done"] = True
                logging.info("🕛 Midnight UTC reached. Sending Daily Journal...")
                            continue

    global last_summary_date, last_weekly_report, active_signals, last_signal_epoch
            current_date = now_utc.date()
        if finished:
# ============================================================
                await db_update_outcome(session, symbol, sig, "tp1", 0.0)
                        sig = evaluate_symbol(symbol, h1, m15, m5)
                        if sig:
                            votes.append((sig, m15))
                            logging.info(f"✅ {symbol} Scan {scan_num}: Signal found (Grade {sig['grade']}).")
                        else:
                            logging.info(f"❌ {symbol} Scan {scan_num}: No signal.")
                        await asyncio.sleep(0.5)
                    if len(votes) >= 2:
                        best_sig, best_m15 = max(votes, key=lambda x: x[0]['score_total'])
                        if last_signal_epoch.get(symbol) == best_sig["epoch"]:
                            logging.info(f"⏭️ Duplicate signal for {symbol} on candle {best_sig['epoch']} — skipping.")
                        else:
                            await send_signal(symbol, best_sig, session)
                            last_signal_epoch[symbol] = best_sig["epoch"]
                            entry_epoch = best_sig["epoch"] + M15_GRAN
                            active_signals[(symbol, entry_epoch)] = {
                                "signal": best_sig,
                                "tp1_done": False,
                                "tp2_done": False,
                                "created_at": now_utc,
                            }
                            logging.info(f"🆕 Active trade opened for {symbol} (candle {best_sig['epoch']}).")
                    else:
                        logging.info(f"🚫 {symbol} failed consensus check ({len(votes)}/3 scans passed).")
        except Exception as e:
            logging.error(f"Trading loop error: {e}", exc_info=True)
        logging.info("💤 Sleeping for 15 minutes...")
        await asyncio.sleep(900)

# ============================================================
# WEB SERVER (Keeps Render Awake)
# ============================================================
async def handle(request):
    return web.Response(text="Deriv Bot is Alive and Running 🚀")

async def start_background_tasks(app):
    app['trading_task'] = asyncio.ensure_future(run_trading_loop())

async def cleanup_background_tasks(app):
    app['trading_task'].cancel()
    await app['trading_task']

def create_app():
    app = web.Application()
    app.router.add_get('/', handle)
    app.on_startup.append(start_background_tasks)
    app.on_cleanup.append(cleanup_background_tasks)
    return app

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    app = create_app()
    web.run_app(app, host='0.0.0.0', port=port)