import asyncio
import os
import logging
from datetime import datetime, timezone, timedelta
import aiohttp
from aiohttp import web

# 1. Load Environment Variables
JOURNAL_BOT_TOKEN = os.getenv("JOURNAL_BOT_TOKEN", "")
JOURNAL_CHAT_ID = str(os.getenv("JOURNAL_CHAT_ID", "")).strip()
SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")

TG = f"https://api.telegram.org/bot{JOURNAL_BOT_TOKEN}"
CLOSED = ("tp2", "sl", "sl_after_tp1", "expired")

# 2. Configure Logging
logging.basicConfig(
    level=logging.INFO, 
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

def sb_headers():
    return {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json"
    }

async def fetch_trades(session, since=None):
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise RuntimeError("SUPABASE_URL or SUPABASE_KEY is not set.")
    
    url = f"{SUPABASE_URL}/rest/v1/trades?select=*&order=opened_at.desc"
    if since:
        # Ensure since is ISO formatted string
        url += f"&opened_at=gte.{since.isoformat()}"
    
    async with session.get(url, headers=sb_headers(), timeout=aiohttp.ClientTimeout(total=15)) as r:
        if r.status != 200:
            error_text = await r.text()
            raise RuntimeError(f"Supabase API error {r.status}: {error_text}")
        body = await r.json()
        if not isinstance(body, list):
            raise RuntimeError(f"Expected list from Supabase, got: {type(body)}")
        return body

async def send(session, text):
    if not JOURNAL_BOT_TOKEN or not JOURNAL_CHAT_ID:
        logging.warning("Cannot send message: JOURNAL_BOT_TOKEN or JOURNAL_CHAT_ID is missing.")
        return
    try:
        async with session.post(
            f"{TG}/sendMessage",
            json={"chat_id": JOURNAL_CHAT_ID, "text": text, "parse_mode": "HTML"},
            timeout=aiohttp.ClientTimeout(total=10)
        ) as r:
            if r.status != 200:
                err = await r.json()
                logging.error(f"Telegram send error: {err}")
    except Exception as e:
        logging.error(f"Failed to send Telegram message: {e}")

def stats(rows):
    closed = [r for r in rows if r.get("status") in CLOSED and r.get("r_multiple") is not None]
    rs = []
    for r in closed:
        try:
            rs.append(float(r["r_multiple"]))
        except (ValueError, TypeError):
            continue
            
    wins = sum(1 for r in rs if r > 0)
    losses = sum(1 for r in rs if r < 0)
    be = sum(1 for r in rs if r == 0)
    total = len(rs)
    
    wr = (wins / total * 100) if total else 0.0
    exp = (sum(rs) / total) if total else 0.0
    return closed, rs, wins, losses, be, wr, exp

def fmt_stats(title, rows):
    closed, rs, wins, losses, be, wr, exp = stats(rows)
    open_n = sum(1 for r in rows if r.get("status") not in CLOSED)
    
    lines = [f"<b>{title}</b>", "──────────────"]
    lines.append(f"Closed: {len(closed)}  |  Open: {open_n}")
    lines.append(f"W {wins} / L {losses} / BE {be}   Win rate: {wr:.1f}%")
    lines.append(f"Total R: {sum(rs):+.2f}   Expectancy: {exp:+.2f}R")
    
    by_grade = {}
    for r in closed:
        g = str(r.get("grade") or "Unknown")
        by_grade.setdefault(g, []).append(float(r["r_multiple"]))
        
    if by_grade:
        lines.append("──────────────")
        for g in sorted(by_grade):
            v = by_grade[g]
            lines.append(f"{g}: {len(v)} trades  {sum(v):+.2f}R  (avg {sum(v)/len(v):+.2f}R)")
            
    return "\n".join(lines)

async def _handle_command(session, text):
    t = text.strip().lower().split()[0] if text.strip() else ""
    now = datetime.now(timezone.utc)
    
    if t in ("/start", "/help"):
        await send(session, "<b>Journal Bot</b>\nAvailable commands:\n/stats\n/today\n/week\n/open")
    elif t == "/stats":
        rows = await fetch_trades(session)
        await send(session, fmt_stats("ALL-TIME JOURNAL", rows))
    elif t == "/today":
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        rows = await fetch_trades(session, since=start)
        await send(session, fmt_stats("TODAY", rows))
    elif t == "/week":
        rows = await fetch_trades(session, since=now - timedelta(days=7))
        await send(session, fmt_stats("LAST 7 DAYS", rows))
    elif t == "/open":
        rows = await fetch_trades(session)
        opens = [r for r in rows if r.get("status") not in CLOSED]
        if not opens:
            await send(session, "No open trades.")
        else:
            msg = ["<b>OPEN TRADES</b>", "──────────────"]
            for r in opens:
                # Safe .get() to prevent KeyError crashes
                symbol = r.get("symbol", "UNKNOWN")
                direction = "LONG" if r.get("direction") == 1 else "SHORT"
                grade = r.get("grade", "?")
                entry = r.get("entry", "?")
                status = r.get("status", "UNKNOWN")
                msg.append(f"• {symbol} {direction} | Grade: {grade} @ {entry} ({status})")
            await send(session, "\n".join(msg))

async def handle_command(session, text):
    try:
        await _handle_command(session, text)
    except Exception as e:
        logging.error(f"Command error: {e}", exc_info=True)
        await send(session, f"⚠️ Journal error: <code>{e}</code>")

async def poll_loop():
    offset = 0
    last_summary = datetime.now(timezone.utc).date()
    
    async with aiohttp.ClientSession() as session:
        logging.info("Starting Telegram poll loop...")
        
        # 🔧 FIX: Clear any existing webhook to prevent 409 Conflict errors
        try:
            async with session.post(f"{TG}/deleteWebhook?drop_pending_updates=true") as r:
                res = await r.json()
                if res.get("ok"):
                    logging.info("✅ Successfully cleared any existing Telegram webhook.")
                else:
                    logging.warning(f"⚠️ Could not clear webhook: {res}")
        except Exception as e:
            logging.error(f"Error clearing webhook: {e}")
        
        while True:
            try:
                now = datetime.now(timezone.utc)
                
                # Daily summary at midnight (00:00 - 00:15)
                if now.hour == 0 and now.minute < 15 and now.date() != last_summary:
                    start = (now - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
                    rows = await fetch_trades(session, since=start)
                    await send(session, fmt_stats("DAILY JOURNAL (Yesterday)", rows))
                    last_summary = now.date()
                
                # Poll Telegram
                async with session.get(
                    f"{TG}/getUpdates",
                    params={"timeout": 25, "offset": offset},
                    timeout=aiohttp.ClientTimeout(total=40)
                ) as r:
                    if r.status != 200:
                        logging.error(f"Telegram getUpdates failed: {await r.text()}")
                        await asyncio.sleep(5)
                        continue
                        
                    updates = await r.json()
                    
                for u in updates.get("result", []):
                    offset = u["update_id"] + 1
                    msg = u.get("message") or u.get("channel_post") or {}
                    chat = str(msg.get("chat", {}).get("id", ""))
                    
                    if chat == JOURNAL_CHAT_ID and msg.get("text"):
                        logging.info(f"Processing command from chat {chat}: {msg['text']}")
                        await handle_command(session, msg["text"])
                        
            except asyncio.CancelledError:
                logging.info("Poll loop cancelled.")
                break
            except Exception as e:
                logging.error(f"Journal loop error: {e}", exc_info=True)
                await asyncio.sleep(5)

async def handle(request):
    return web.Response(text="Journal Bot is alive and running.")

async def start_bg(app):
    app["task"] = asyncio.ensure_future(poll_loop())

async def cleanup_bg(app):
    if "task" in app:
        app["task"].cancel()
        try:
            await app["task"]
        except asyncio.CancelledError:
            pass

def create_app():
    app = web.Application()
    app.router.add_get("/", handle)
    app.on_startup.append(start_bg)
    app.on_cleanup.append(cleanup_bg)
    return app

if __name__ == "__main__":
    # Startup diagnostics
    logging.info("=== JOURNAL BOT STARTING ===")
    logging.info(f"BOT_TOKEN set: {'Yes' if JOURNAL_BOT_TOKEN else 'No'}")
    logging.info(f"CHAT_ID: {JOURNAL_CHAT_ID or 'Not Set'}")
    logging.info(f"SUPABASE_URL: {SUPABASE_URL or 'Not Set'}")
    logging.info(f"SUPABASE_KEY set: {'Yes' if SUPABASE_KEY else 'No'}")
    
    if not JOURNAL_BOT_TOKEN or not JOURNAL_CHAT_ID:
        logging.error("CRITICAL: Missing Telegram credentials. Bot will not function.")
    if not SUPABASE_URL or not SUPABASE_KEY:
        logging.error("CRITICAL: Missing Supabase credentials. Bot will not function.")

    port = int(os.environ.get("PORT", 8080))
    logging.info(f"Starting web server on port {port}...")
    web.run_app(create_app(), host="0.0.0.0", port=port)