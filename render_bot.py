import asyncio, json, os, logging, io
from datetime import datetime, timezone, date
import numpy as np
import pandas as pd
import websockets
import aiohttp
from aiohttp import web
from PIL import Image, ImageDraw, ImageFont

# ============================================================
# CONFIGURATION
# ============================================================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_TOKEN_HERE")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "YOUR_CHAT_ID_HERE")

ENDPOINT = "wss://api.derivws.com/trading/v1/options/ws/public?app_id=1089"
H1_GRAN, M15_GRAN, M5_GRAN = 3600, 900, 300
SYMBOLS = ["R_50", "R_100", "1HZ75V", "stpRNG5", "R_75", "stpRNG4", "1HZ25V", "R_10", "R_30", "stpRNG3", "stpRNG2", "1HZ30V"]

# Map API symbols to their official Deriv names
SYMBOL_NAMES = {
    "R_50": "Volatility 50 Index",
    "R_100": "Volatility 100 Index",
    "1HZ75V": "Volatility 75 (1s) Index",
    "stpRNG5": "Step Index 500",
    "R_10": "Volatility 10 Index",
    "R_25": "Volatility 25 Index",
    "R_75": "Volatility 75 Index",
    "stpRNG": "Step Index",
    "stpRNG2": "Step Index 200",
    "stpRNG3": "Step Index 300",
    "stpRNG4": "Step Index 400",
    "R_30": "Volatility 30 Index",
    "1HZ10V": "Volatility 10 (1s) Index",
    "1HZ25V": "Volatility 25 (1s) Index",
    "1HZ50V": "Volatility 50 (1s) Index",
    "1HZ100V": "Volatility 100 (1s) Index",
    "1HZ30V": "Volatility 30 (1s) Index"
}

# Custom parameters for each symbol based on backtest optimization
SYMBOL_PARAMS = {
    "R_50": {"target_cap": 3.0, "stop_buffer": 0.1},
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

# ============================================================
# GRADE THEME PALETTE (A+ / A / B / C each get a unique color)
# ============================================================
GRADE_COLORS = {
    "A+": (255, 200, 60),    # Gold      – Elite
    "A":  (60, 200, 255),    # Cyan      – High
    "B":  (170, 130, 255),   # Violet    – Standard
    "C":  (255, 120, 60),    # Orange    – Speculative
}
GRADE_LABELS = {"A+": "ELITE", "A": "HIGH", "B": "STANDARD", "C": "SPECULATIVE"}
NAVY = (16, 22, 34)          # base background

def blend(c1, c2, t):
    """Linear blend between two RGB colors, t in [0,1]."""
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

# ============================================================
# DAILY JOURNAL TRACKER
# ============================================================
daily_counts = {"A+": 0, "A": 0, "B": 0, "C": 0}
last_summary_date = datetime.now(timezone.utc).date() 

last_signal_epoch = {}
active_signals = {}

# ============================================================
# STRATEGY HELPER FUNCTIONS (V2.2 Logic)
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
    closes = df["close"].values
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
    stop_buffer = params["stop_buffer"]
    target_cap = params["target_cap"]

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
        target_1 = entry + risk
        target_final = entry + effective_target_dist
    else:
        target_1 = entry - risk
        target_final = entry - effective_target_dist
    return {
        "epoch": epoch,
        "grade": grade, "direction": direction, "entry": entry, "stop": stop,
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

async def send_message(text, session):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"}
    try:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            body = await resp.text()
            if resp.status == 200:
                logging.info("📤 Telegram message sent.")
            else:
                logging.error(f"❌ Telegram send failed: {resp.status} {body}")
    except Exception as e:
        logging.error(f"Telegram error: {e}", exc_info=True)

# ============================================================
# IMAGE GENERATION (Grade-themed Signal Cards)
# ============================================================
def generate_signal_image(symbol, signal, chart_df=None):
    width, height = 640, 480
    grade = signal["grade"]
    theme = GRADE_COLORS.get(grade, (150, 150, 150))
    is_buy = signal["direction"] == 1
    dir_color = (0, 200, 83) if is_buy else (255, 82, 82)

    img = Image.new('RGB', (width, height), NAVY)
    draw = ImageDraw.Draw(img)

    try:
        f_title  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 30)
        f_sub    = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        f_banner = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        f_row    = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
        f_badge  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        f_foot   = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except IOError:
        f_title = f_sub = f_banner = f_row = f_badge = f_foot = ImageFont.load_default()

    # 1. Subtle vertical gradient tinted by grade color
    for y in range(height):
        t = y / height
        draw.line([(0, y), (width, y)], fill=blend(NAVY, theme, t * 0.10))

    # 2. Header block
    draw.rectangle([(0, 0), (width, 130)], fill=blend(NAVY, theme, 0.12))

    # 3. Price-chart silhouette behind the title
    if chart_df is not None and len(chart_df) > 20:
        closes = chart_df["close"].tail(45).values
        lo, hi = min(closes), max(closes)
        rng = (hi - lo) or 1
        pts = []
        for i, c in enumerate(closes):
            x = 30 + (i / (len(closes) - 1)) * (width - 60)
            y = 120 - ((c - lo) / rng) * 70
            pts.append((x, y))
        draw.polygon([(30, 125)] + pts + [(width - 30, 125)], fill=blend(NAVY, theme, 0.25))
        draw.line(pts, fill=theme, width=2)

    # 4. Title + subtext
    real_name = SYMBOL_NAMES.get(symbol, symbol)
    draw.text((30, 18), real_name, fill=(245, 247, 250), font=f_title)
    draw.text((30, 58), f"SYMBOL: {symbol}   |   GRADE: {grade}", fill=theme, font=f_sub)

    # 5. Grade badge pill
    label = GRADE_LABELS.get(grade, "")
    pill_txt = f"{grade} · {label}"
    pw = draw.textlength(pill_txt, font=f_badge)
    px1, py1, px2, py2 = width - 30 - pw - 24, 16, width - 30, 50
    draw.rounded_rectangle([(px1, py1), (px2, py2)], radius=18, fill=theme)
    draw.text((px1 + 12, py1 + 8), pill_txt, fill=(15, 18, 28), font=f_badge)

    # 6. Direction banner
    b_y1, b_y2 = 150, 200
    draw.rounded_rectangle([(30, b_y1), (width - 30, b_y2)], radius=12, fill=dir_color)
    dir_text = "LONG / BUY" if is_buy else "SHORT / SELL"
    tw = draw.textlength(dir_text, font=f_banner)
    draw.text(((width - tw) / 2, b_y1 + 16), dir_text, fill=(10, 14, 22), font=f_banner)

    # 7. Data rows with grade-colored dot markers
    rows = [
        ("ENTRY",        f"{signal['entry']:.5g}"),
        ("STOP LOSS",    f"{signal['stop']:.5g}   (Risk {signal['risk_pct']:.2f}%)"),
        ("TP 1 (50%)",   f"{signal['tp1']:.5g}"),
        ("TP 2 (RUN)",   f"{signal['tp2']:.5g}"),
        ("RISK/REWARD",  f"1 : {signal['rr_ratio']:.2f}"),
        ("SCORE",        f"{signal['score_total']:.2f}   MTF:{signal['score_mtf']:.1f} | PA:{signal['score_pa']:.1f} | SNR:{signal['score_snr']:.1f}"),
    ]
    y = 222
    for name, val in rows:
        draw.ellipse([(34, y + 6), (46, y + 18)], fill=theme)
        draw.text((58, y), name, fill=(150, 158, 175), font=f_row)
        draw.text((210, y), val, fill=(235, 238, 244), font=f_row)
        y += 36

    # 8. Footer
    draw.line([(30, height - 46), (width - 30, height - 46)], fill=blend(NAVY, theme, 0.4), width=2)
    draw.text((30, height - 36), "Deriv Volatility Bot  •  Automated Signal", fill=(110, 118, 135), font=f_foot)

    # 9. Grade-colored rounded frame
    draw.rounded_rectangle([(4, 4), (width - 4, height - 4)], radius=22, outline=theme, width=3)

    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    return buf

# ============================================================
# TELEGRAM SENDING FUNCTIONS
# ============================================================
async def send_signal(symbol, signal, session, m15=None):
    img_bytes = generate_signal_image(symbol, signal, chart_df)
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
SMALL_CAPS_MAP = str.maketrans(
    # 5. Grade badge pill
    # 7. Data rows with grade-colored dot markers
        y += 36
    # 8. Footer
# ============================================================

async def send_message(text, session):
    # 4. Title + subtext
    label = GRADE_LABELS.get(grade, "")
    draw.text(((width - tw) / 2, b_y1 + 16), dir_text, fill=(10, 14, 22), font=f_banner)
    y = 222
        draw.text((210, y), val, fill=(235, 238, 244), font=f_row)
# ============================================================
# TELEGRAM SENDING FUNCTIONS
        daily_counts[grade] += 1
    chart_df = m15.iloc[:-1] if m15 is not None and len(m15) > 1 else None
    real_name = SYMBOL_NAMES.get(symbol, symbol)
    
    is_buy = signal["direction"] == 1
    img = Image.new('RGB', (width, height), NAVY)
        f_badge  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        draw.polygon([(30, 125)] + pts + [(width - 30, 125)], fill=blend(NAVY, theme, 0.25))


    draw.line([(30, height - 46), (width - 30, height - 46)], fill=blend(NAVY, theme, 0.4), width=2)
    grade = signal["grade"]
        for i, c in enumerate(closes):

        ("TP 1 (50%)",   f"{signal['tp1']:.5g}"),
        draw.ellipse([(34, y + 6), (46, y + 18)], fill=theme)
    global daily_counts
        rng = (hi - lo) or 1
    draw.text((30, 58), f"SYMBOL: {symbol}   |   GRADE: {grade}", fill=theme, font=f_sub)
    ]

                if not c: break
                await asyncio.sleep(0.05)
            pts.append((x, y))
        ("TP 2 (RUN)",   f"{signal['tp2']:.5g}"),

            end, req, last = "latest", 0, None
            body = await resp.text()
        ("STOP LOSS",    f"{signal['stop']:.5g}   (Risk {signal['risk_pct']:.2f}%)"),
    try:
    except Exception as e:
    except Exception as e:
    data = aiohttp.FormData()

    dir_text = "LONG / BUY" if is_buy else "SHORT / SELL"
        async with session.post(url, data=data, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                logging.error(f"❌ sendPhoto failed: {resp.status} {body}")

    # 6. Direction banner
        ("RISK/REWARD",  f"1 : {signal['rr_ratio']:.2f}"),
        draw.text((58, y), name, fill=(150, 158, 175), font=f_row)
    buf.seek(0)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([(30, b_y1), (width - 30, b_y2)], radius=12, fill=dir_color)
    grade = signal["grade"]
            body = await resp.text()

    
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"}
            else:
        f_sub    = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        logging.error(f"Telegram image send error: {e}", exc_info=True)
                await ws.send(json.dumps({"ticks_history": symbol, "adjust_start_time": 1, "count": 2000,
        f_title  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 30)
            if resp.status == 200:
                oldest = int(new[0]["epoch"])
        return pd.DataFrame()
    theme = GRADE_COLORS.get(grade, (150, 150, 150))

    # 1. Subtle vertical gradient tinted by grade color
    except IOError:
        pts = []
                logging.info(f"📤 {grade} image signal sent for {symbol}.")
# ============================================================
# IMAGE GENERATION (Grade-themed Signal Cards)
# ============================================================
    draw.rounded_rectangle([(4, 4), (width - 4, height - 4)], radius=22, outline=theme, width=3)
    if grade in daily_counts:
                last, end = oldest, str(oldest - 1)
def generate_signal_image(symbol, signal, chart_df=None):
    dir_color = (0, 200, 83) if is_buy else (255, 82, 82)
        draw.line([(0, y), (width, y)], fill=blend(NAVY, theme, t * 0.10))
    b_y1, b_y2 = 150, 200
                        "low": float(x["low"]), "close": float(x["close"])} for x in all_c])

            else:
    data.add_field('chat_id', str(TELEGRAM_CHAT_ID))
                if "error" in msg: return pd.DataFrame()
    if chart_df is not None and len(chart_df) > 20:
        closes = chart_df["close"].tail(45).values
    img.save(buf, format='PNG')
                logging.info("📤 Telegram message sent.")
    width, height = 640, 480
    # 3. Price-chart silhouette behind the title
                if last is not None and oldest >= last: break
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as resp:

        ("ENTRY",        f"{signal['entry']:.5g}"),
        logging.error(f"Telegram error: {e}", exc_info=True)
        f_row    = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
        lo, hi = min(closes), max(closes)
    data.add_field('photo', img_bytes, filename='signal.png', content_type='image/png')
    data.add_field('parse_mode', 'HTML')
    px1, py1, px2, py2 = width - 30 - pw - 24, 16, width - 30, 50
    draw.rounded_rectangle([(px1, py1), (px2, py2)], radius=18, fill=theme)
    draw.text((px1 + 12, py1 + 8), pill_txt, fill=(15, 18, 28), font=f_badge)


    "abcdefghijklmnopqrstuvwxyz",
    pw = draw.textlength(pill_txt, font=f_badge)
    try:
        f_foot   = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
        t = y / height
    pill_txt = f"{grade} · {label}"
    draw.rectangle([(0, 0), (width, 130)], fill=blend(NAVY, theme, 0.12))
    except Exception as e:
    rows = [
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    real_name = SYMBOL_NAMES.get(symbol, symbol)
    draw.text((30, height - 36), "Deriv Volatility Bot  •  Automated Signal", fill=(110, 118, 135), font=f_foot)
    buf = io.BytesIO()
                new = [x for x in c if int(x["epoch"]) not in seen]
            while len(all_c) < total:
            if resp.status == 200:
        logging.error(f"Fetch error {symbol}: {e}")
    try:
    try:
        f_banner = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
                                          "end": end, "granularity": gran, "style": "candles", "req_id": req}))
    df = pd.DataFrame([{"epoch": int(x["epoch"]), "open": float(x["open"]), "high": float(x["high"]),
    for y in range(height):
        f_title = f_sub = f_banner = f_row = f_badge = f_foot = ImageFont.load_default()
    return df.drop_duplicates("epoch").sort_values("epoch").reset_index(drop=True)
                c = msg.get("candles", [])
    data.add_field('caption', f"🚨 <b>NEW {grade} SIGNAL</b>\n📈 {real_name} <code>({symbol})</code>")
    "ᴀʙᴄᴅᴇꜰɢʜɪᴊᴋʟᴍɴᴏᴘqʀꜱᴛᴜᴠᴡxʏᴢ"
async def fetch(symbol, gran, total):
        async with websockets.connect(ENDPOINT, ping_interval=None, ping_timeout=None) as ws:

                if not new: break
                req += 1
                msg = json.loads(await asyncio.wait_for(ws.recv(), 30))
)
    all_c, seen = [], set()
    # 9. Grade-colored rounded frame

def to_small_caps(text: str) -> str:
    return text.lower().translate(SMALL_CAPS_MAP)

async def send_daily_journal(session):
    global daily_counts
    heading = to_small_caps("Daily Market Journal")
    lbl_date = to_small_caps("Date")
    lbl_setups = to_small_caps("Total Setups Found")
    lbl_aplus = to_small_caps("A+ Signals")
    lbl_a = to_small_caps("A Signals")
    lbl_b = to_small_caps("B Signals")
    lbl_c = to_small_caps("C Signals")
    
    today_date = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    total_setups = sum(daily_counts.values())

    msg = (
        f"📊 <b>{heading}</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"📅 <b>{lbl_date}:</b> {today_date}\n"
        f"🎯 <b>{lbl_setups}:</b> {total_setups}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        f"🏆 <b>{lbl_aplus}:</b> {daily_counts.get('A+', 0)}\n"
        f"⭐ <b>{lbl_a}:</b> {daily_counts.get('A', 0)}\n"
        f"✅ <b>{lbl_b}:</b> {daily_counts.get('B', 0)}\n"
        f"📊 <b>{lbl_c}:</b> {daily_counts.get('C', 0)}\n\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    )
    await send_message(msg, session)

# ============================================================
# OUTCOME ALERTS (TP1 / TP2 / SL HIT)
# ============================================================
async def send_outcome_message(symbol, sig, event, session):
        title = "🛑 " + to_small_caps("STOP LOSS HIT")

        async with session.post(url, data=data, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                logging.error(f"❌ sendPhoto failed: {resp.status} {body}")
    await send_message(msg, session)
    global active_signals

    now_utc = datetime.now(timezone.utc)
                if tp1_hit: events.append("tp1")
    buf.seek(0)
    heading = to_small_caps("Daily Market Journal")
    lbl_a = to_small_caps("A Signals")
    total_setups = sum(daily_counts.values())
        f"🎯 <b>{lbl_setups}:</b> {total_setups}\n"
        return
        sig = trade["signal"]
            if direction == 1:
                events = []
    grade = signal["grade"]
            body = await resp.text()
        f"📊 <b>{lbl_c}:</b> {daily_counts.get('C', 0)}\n\n"
        title = "🏆 " + to_small_caps("TAKE PROFIT 2 HIT · TRADE CLOSED")
    if not active_signals:

    

        f"📊 <b>{heading}</b>\n"
        price_line = f"❌ <b>{to_small_caps('SL')}:</b> <code>{sig['stop']:.5g}</code>"
        logging.error(f"Telegram image send error: {e}", exc_info=True)


        f"📅 <b>{lbl_date}:</b> {today_date}\n"
    )
                events = []
            if resp.status == 200:
    "abcdefghijklmnopqrstuvwxyz",
def to_small_caps(text: str) -> str:
    lbl_aplus = to_small_caps("A+ Signals")
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"{price_line}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"{footer}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"

                logging.info(f"📤 {grade} image signal sent for {symbol}.")
    elif event == "tp2":
        m5 = await fetch(symbol, M5_GRAN, 100)
    draw.rounded_rectangle([(4, 4), (width - 4, height - 4)], radius=22, outline=theme, width=3)
    lbl_setups = to_small_caps("Total Setups Found")
        price_line = f"✅ <b>{to_small_caps('TP1')}:</b> <code>{sig['tp1']:.5g}</code>"
        footer = "💡 " + to_small_caps("50% closed · move SL to breakeven")
    if grade in daily_counts:
            if tp_first:
        title = "🎯 " + to_small_caps("TAKE PROFIT 1 HIT")
        f"{direction_text} · <b>{to_small_caps('ENTRY')}:</b> <code>{entry:.5g}</code>\n"
        direction = sig["direction"]
            continue
    )
    else:
        if m5.empty:
    "ᴀʙᴄᴅᴇꜰɢʜɪᴊᴋʟᴍɴᴏᴘqʀꜱᴛᴜᴠᴡxʏᴢ"
            o, h, l, cl = float(c["open"]), float(c["high"]), float(c["low"]), float(c["close"])
            else:
async def send_daily_journal(session):
    data.add_field('chat_id', str(TELEGRAM_CHAT_ID))
        footer = "🛡️ " + to_small_caps("tp1 banked · remainder closed at BE")
                sl_hit  = h >= stop
                tp2_hit = l <= tp2
    img.save(buf, format='PNG')
                tp1_hit = l <= tp1
)
    if event == "tp1":


        for _, c in recent.iterrows():
    data.add_field('photo', img_bytes, filename='signal.png', content_type='image/png')
    data.add_field('parse_mode', 'HTML')
        if recent.empty:
            tp_first = (direction == 1 and cl < o) or (direction == -1 and cl > o)
        price_line = f"🛑 <b>{to_small_caps('SL')}:</b> <code>{sig['stop']:.5g}</code>"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            else:

                tp2_hit = h >= tp2
        title = "⚖️ " + to_small_caps("STOPPED AFTER TP1")
    direction_text = "🟢 ʟᴏɴɢ / ʙᴜʏ" if sig["direction"] == 1 else "🔴 ꜱʜᴏʀᴛ / ꜱᴇʟʟ"
    elif event == "sl_after_tp1":

    for key in list(active_signals.keys()):
        f"{title}\n"
        recent = m5_closed[m5_closed["epoch"] >= entry_epoch].reset_index(drop=True)
    draw.text((30, height - 36), "Deriv Volatility Bot  •  Automated Signal", fill=(110, 118, 135), font=f_foot)
        finished = False
                tp1_hit = h >= tp1
    buf = io.BytesIO()
    real_name = SYMBOL_NAMES.get(symbol, symbol)
        price_line = f"🎯 <b>{to_small_caps('TP2')}:</b> <code>{sig['tp2']:.5g}</code> ✅"
                if sl_hit:  events.append("sl")
            continue
    data.add_field('caption', f"🚨 <b>NEW {grade} SIGNAL</b>\n📈 {real_name} <code>({symbol})</code>")
        f"📈 <b>{real_name}</b> <code>({symbol})</code>\n"
    entry = sig["entry"]

        footer = "🏆 " + to_small_caps(f"full target reached · R/R 1 : {sig['rr_ratio']:.2f}")
                if tp1_hit: events.append("tp1")
    # 9. Grade-colored rounded frame
                if tp2_hit: events.append("tp2")

            for ev in events:
                if ev == "sl":
                    tag = "sl_after_tp1" if trade["tp1_done"] else "sl"
                    await send_outcome_message(symbol, sig, tag, session)
                    logging.info(f"📣 {symbol} @ {entry_epoch} SL hit → removed from active.")
                    finished = True
                    break
                elif ev == "tp1" and not trade["tp1_done"]:
                    trade["tp1_done"] = True
                    await send_outcome_message(symbol, sig, "tp1", session)
                    logging.info(f"📣 {symbol} @ {entry_epoch} TP1 hit.")
                elif ev == "tp2" and not trade["tp2_done"]:
                    trade["tp2_done"] = True
                    await send_outcome_message(symbol, sig, "tp2", session)
                    logging.info(f"📣 {symbol} @ {entry_epoch} TP2 hit → removed from active.")
                    finished = True
                    break

            if finished:
                break

        if finished:
            del active_signals[key]

# ============================================================
# BACKGROUND TRADING TASK
# ============================================================
async def run_trading_loop():
                    if h1.empty or m15.empty or m5.empty: continue
        if recent.empty:
            tp_first = (direction == 1 and cl < o) or (direction == -1 and cl > o)
            async with aiohttp.ClientSession() as session:
        price_line = f"🛑 <b>{to_small_caps('SL')}:</b> <code>{sig['stop']:.5g}</code>"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            else:
                async with aiohttp.ClientSession() as session:

                tp2_hit = h >= tp2
        title = "⚖️ " + to_small_caps("STOPPED AFTER TP1")
    direction_text = "🟢 ʟᴏɴɢ / ʙᴜʏ" if sig["direction"] == 1 else "🔴 ꜱʜᴏʀᴛ / ꜱᴇʟʟ"
    elif event == "sl_after_tp1":

    for key in list(active_signals.keys()):
        f"{title}\n"
        recent = m5_closed[m5_closed["epoch"] >= entry_epoch].reset_index(drop=True)
        finished = False
                tp1_hit = h >= tp1
                last_summary_date = current_date
    real_name = SYMBOL_NAMES.get(symbol, symbol)
        price_line = f"🎯 <b>{to_small_caps('TP2')}:</b> <code>{sig['tp2']:.5g}</code> ✅"
            continue
                    signal = evaluate_symbol(symbol, h1, m15, m5)
        f"📈 <b>{real_name}</b> <code>({symbol})</code>\n"
    entry = sig["entry"]
        footer = "🏆 " + to_small_caps(f"full target reached · R/R 1 : {sig['rr_ratio']:.2f}")
                    if signal:
                        if last_signal_epoch.get(symbol) == signal["epoch"]:
                            logging.info(
                                f"⏭️ Duplicate signal for {symbol} on candle "
                                f"{signal['epoch']} — already sent, skipping."
                            )
                        else:
                            # UPDATED: Pass m15 to generate the chart silhouette
                            await send_signal(symbol, signal, session, m15)
                            last_signal_epoch[symbol] = signal["epoch"]
                            entry_epoch = signal["epoch"] + M15_GRAN
                            active_signals[(symbol, entry_epoch)] = {
                                "signal": signal,
                                "tp1_done": False,
                                "tp2_done": False,
                                "created_at": now_utc,
                            }
                            logging.info(
                                f"🆕 Active trade opened for {symbol} "
                                f"(candle {signal['epoch']}, entry_epoch {entry_epoch})."
                            )
                    else:
                        logging.info(f"✅ No signal for {symbol}")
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