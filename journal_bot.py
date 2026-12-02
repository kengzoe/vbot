import asyncio, os, logging
from datetime import datetime, timezone, timedelta
import aiohttp
from aiohttp import web

JOURNAL_BOT_TOKEN = os.getenv("JOURNAL_BOT_TOKEN", "")
JOURNAL_CHAT_ID = os.getenv("JOURNAL_CHAT_ID", "")
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")
TG = f"https://api.telegram.org/bot{JOURNAL_BOT_TOKEN}"
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

CLOSED = ("tp2", "sl", "sl_after_tp1")

def sb_headers():
    return {"apikey": SUPABASE_KEY, "Authorization": f"Bearer {SUPABASE_KEY}"}

async def fetch_trades(session, since=None):
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise RuntimeError("SUPABASE_URL / SUPABASE_KEY not set on this service")
    url = f"{SUPABASE_URL}/rest/v1/trades?select=*&order=opened_at.desc"
    if since:
        url += f"&opened_at=gte.{since.isoformat()}"
    async with session.get(url, headers=sb_headers(), timeout=aiohttp.ClientTimeout(total=15)) as r:
        body = await r.json()
        if r.status != 200 or not isinstance(body, list):
            raise RuntimeError(f"Supabase {r.status}: {body}")
        return body

async def send(session, text):
    await session.post(f"{TG}/sendMessage",
                       json={"chat_id": JOURNAL_CHAT_ID, "text": text, "parse_mode": "HTML"},
                       timeout=aiohttp.ClientTimeout(total=10))

def stats(rows):
    closed = [r for r in rows if r.get("status") in CLOSED and r.get("r_multiple") is not None]
    rs = [float(r["r_multiple"]) for r in closed]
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
        g = r.get("grade") or "?"
        by_grade.setdefault(g, []).append(float(r["r_multiple"]))
    if by_grade:
        lines.append("──────────────")
        for g in sorted(by_grade):
            v = by_grade[g]
            lines.append(f"{g}: {len(v)} trades  {sum(v):+.2f}R  (avg {sum(v)/len(v):+.2f})")
    return "\n".join(lines)

async def _handle_command(session, text):
    t = text.strip().lower().split()[0] if text.strip() else ""
    now = datetime.now(timezone.utc)
    if t in ("/start", "/help"):
        await send(session, "<b>Journal Bot</b>\n/stats /today /week /open")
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
            msg = "<b>OPEN TRADES</b>\n──────────────\n"
            for r in opens:
                d = "LONG" if r["direction"] == 1 else "SHORT"
                msg += f"{r['symbol']} {d} {r['grade']} @ {r['entry']}  ({r['status']})\n"
            await send(session, msg)

async def handle_command(session, text):
    try:
        await _handle_command(session, text)
    except Exception as e:
        logging.error(f"Command error: {e}")
        try:
            await send(session, f"⚠️ Journal error: {e}")
        except Exception:
            pass

async def poll_loop():
    offset = 0
    last_summary = datetime.now(timezone.utc).date()
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                now = datetime.now(timezone.utc)
                if now.hour == 0 and now.minute < 15 and now.date() != last_summary:
                    start = (now - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
                    rows = await fetch_trades(session, since=start)
                    await send(session, fmt_stats("DAILY JOURNAL (yesterday)", rows))
                    last_summary = now.date()
                async with session.get(f"{TG}/getUpdates",
                                       params={"timeout": 25, "offset": offset},
                                       timeout=aiohttp.ClientTimeout(total=40)) as r:
                    updates = await r.json()
                for u in updates.get("result", []):
                    offset = u["update_id"] + 1
                    msg = u.get("message") or u.get("channel_post") or {}
                    chat = str(msg.get("chat", {}).get("id", ""))
                    if chat == str(JOURNAL_CHAT_ID) and msg.get("text"):
                        await handle_command(session, msg["text"])
            except Exception as e:
                logging.error(f"Journal loop error: {e}")
                await asyncio.sleep(5)

async def handle(request):
    return web.Response(text="Journal Bot alive")

async def start_bg(app):
    app["task"] = asyncio.ensure_future(poll_loop())

async def cleanup_bg(app):
    app["task"].cancel()
    await app["task"]

def create_app():
    app = web.Application()
    app.router.add_get("/", handle)
    app.on_startup.append(start_bg)
    app.on_cleanup.append(cleanup_bg)
    return app

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    web.run_app(create_app(), host="0.0.0.0", port=port)