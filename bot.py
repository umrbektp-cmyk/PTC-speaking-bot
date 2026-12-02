"""
Speaking Bot — speaking homework for Umrbek's students.
Student picks group -> gets question -> answers by VOICE (or dictated text)
-> Groq Whisper (free) turns voice into text -> Claude checks grammar & vocab
-> student gets "You said / Better / Mistakes / Upgrade words / Scores".
Teacher gets /report per group + automatic weekly report.

Env vars:
  BOT_TOKEN          Telegram token from BotFather (NEW bot)
  GROQ_API_KEY       free key from console.groq.com
  ANTHROPIC_API_KEY  Claude key
  DATABASE_URL       Postgres url (leave empty only for local testing -> SQLite)
  ADMIN_IDS          comma-separated Telegram IDs of teachers (default 960055324)
  CLAUDE_MODEL       optional, default claude-sonnet-5-5
"""
import os, json, logging, sqlite3, random, threading, html, re
import datetime as dt
from collections import Counter

import httpx
from anthropic import AsyncAnthropic
from telegram import (Update, InlineKeyboardButton, InlineKeyboardMarkup,
                      ReplyKeyboardMarkup)
from telegram.ext import (Application, CommandHandler, MessageHandler,
                          CallbackQueryHandler, ContextTypes, filters)

try:
    import psycopg2, psycopg2.extras
except ImportError:
    psycopg2 = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("speakbot")

BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
CLAUDE_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
GROQ_MODEL = os.getenv("GROQ_MODEL", "whisper-large-v3")
ADMIN_IDS = {int(x) for x in os.getenv("ADMIN_IDS", "960055324").split(",") if x.strip()}
DATABASE_URL = os.getenv("DATABASE_URL", "")
MIN_WORDS = int(os.getenv("MIN_WORDS", "8"))
MAX_VOICE_SEC = 180

LEVELS = ["Beginner", "Elementary", "Pre-Intermediate", "Intermediate",
          "Upper-Intermediate", "IELTS"]
MISTAKE_CATEGORIES = [
    "past tense", "present simple", "present perfect", "future forms",
    "to be / missing verb", "subject-verb agreement", "articles", "prepositions",
    "plurals", "pronouns", "word order", "word choice", "word form", "other"]

BTN_NEW, BTN_ME, BTN_HELP = "🎤 New question", "📊 My progress", "❓ How to use"
MAIN_KB = ReplyKeyboardMarkup([[BTN_NEW], [BTN_ME, BTN_HELP]], resize_keyboard=True)

claude = AsyncAnthropic(api_key=CLAUDE_KEY) if CLAUDE_KEY else None


def now():
    return dt.datetime.utcnow().replace(microsecond=0).isoformat()


def esc(s):
    return html.escape(str(s or ""), quote=False)


# ───────────────────────── DATABASE ─────────────────────────
class DB:
    """One shared connection + lock (no per-request connections -> no
    'class of 30 students crashes the DB' problem)."""

    def __init__(self, url):
        self.url, self.pg = url, url.startswith("postgres")
        self.lock = threading.Lock()
        self._connect()

    def _connect(self):
        if self.pg:
            self.conn = psycopg2.connect(self.url, connect_timeout=10, keepalives=1,
                                         keepalives_idle=30, keepalives_interval=10)
            self.conn.autocommit = True
        else:
            self.conn = sqlite3.connect("speaking.db", check_same_thread=False)
            self.conn.row_factory = sqlite3.Row

    def q(self, sql, params=(), one=False):
        if not self.pg:
            sql = sql.replace("%s", "?")
        with self.lock:
            for attempt in (1, 2):
                try:
                    cur = (self.conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
                           if self.pg else self.conn.cursor())
                    cur.execute(sql, params)
                    rows = [dict(r) for r in cur.fetchall()] if cur.description else []
                    if not self.pg:
                        self.conn.commit()
                    return (rows[0] if rows else None) if one else rows
                except Exception as e:
                    if self.pg and attempt == 1 and isinstance(
                            e, (psycopg2.OperationalError, psycopg2.InterfaceError)):
                        log.warning("DB reconnect: %s", e)
                        self._connect()
                        continue
                    raise

    def init(self):
        serial = "SERIAL PRIMARY KEY" if self.pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
        for sql in [
            f"CREATE TABLE IF NOT EXISTS sb_groups (id {serial}, name TEXT UNIQUE, level TEXT)",
            """CREATE TABLE IF NOT EXISTS sb_students (uid BIGINT PRIMARY KEY, name TEXT,
               username TEXT, group_id INT, current_q INT, joined TEXT, last_active TEXT)""",
            f"CREATE TABLE IF NOT EXISTS sb_questions (id {serial}, level TEXT, text TEXT, source TEXT)",
            f"""CREATE TABLE IF NOT EXISTS sb_attempts (id {serial}, uid BIGINT, question_id INT,
               mode TEXT, transcript TEXT, corrected TEXT, grammar INT, vocab INT, words INT,
               seconds INT, mistakes TEXT, is_retry INT, created TEXT)""",
        ]:
            self.q(sql)


db = DB(DATABASE_URL)


# ───────────────────────── AI CALLS ─────────────────────────
# A messy, mistake-full prompt nudges Whisper to write what was REALLY said
# instead of silently fixing the student's grammar.
VERBATIM_PROMPT = ("Umm, yesterday I go to the market and, uh, I buyed two apple. "
                   "My brother he don't like it. I am agree with you.")


async def transcribe(audio: bytes) -> str:
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {GROQ_KEY}"},
            files={"file": ("voice.ogg", audio, "audio/ogg")},
            data={"model": GROQ_MODEL, "language": "en", "temperature": "0",
                  "response_format": "json", "prompt": VERBATIM_PROMPT})
        r.raise_for_status()
        return (r.json().get("text") or "").strip()


def parse_json(text):
    m = re.search(r"[\[{].*[\]}]", text, re.S)
    return json.loads(m.group(0)) if m else None


FEEDBACK_SYSTEM = f"""You are an English teacher's assistant checking a student's SPOKEN answer
(it was transcribed from voice, so ignore punctuation, capital letters, "um/uh" and false starts).
Check ONLY grammar and vocabulary. Do NOT judge pronunciation.
Be accurate: do not invent mistakes; if a sentence is correct, leave it.
Keep the student's meaning. The corrected version must sound natural but stay close to what they said,
at their level (don't make it too advanced).
Explanations ("rule") must be in simple UZBEK (Latin script), max 8 words.

Return ONLY JSON:
{{"corrected": "full corrected answer",
  "mistakes": [{{"wrong": "exact words said", "right": "fixed words", "rule": "uzbekcha qisqa izoh",
                "category": one of {MISTAKE_CATEGORIES}}}],
  "upgrades": [{{"basic": "simple word they used", "better": "stronger word/phrase for their level"}}],
  "grammar": 1-10, "vocab": 1-10,
  "on_topic": true/false,
  "comment": "one short encouraging sentence in English"}}
Max 6 mistakes (most important first), max 2 upgrades."""


async def get_feedback(question, answer, level):
    msg = await claude.messages.create(
        model=CLAUDE_MODEL, max_tokens=1200, system=FEEDBACK_SYSTEM,
        messages=[{"role": "user", "content":
                   f"Student level: {level}\nQuestion: {question}\nStudent's answer: {answer}"}])
    data = parse_json(msg.content[0].text) or {}
    data.setdefault("corrected", answer)
    data.setdefault("mistakes", [])
    data.setdefault("upgrades", [])
    data["grammar"] = int(data.get("grammar") or 0)
    data["vocab"] = int(data.get("vocab") or 0)
    return data


async def generate_questions(level, n=15):
    msg = await claude.messages.create(
        model=CLAUDE_MODEL, max_tokens=1500,
        messages=[{"role": "user", "content":
                   f"Write {n} different speaking-practice questions for {level} English learners "
                   f"in Uzbekistan (teens/young adults). Personal, everyday, easy to talk about for "
                   f"30-60 seconds. Match the level's grammar. For IELTS use Part 1/3 style. "
                   f"Return ONLY a JSON array of strings."}])
    qs = parse_json(msg.content[0].text) or []
    for t in qs:
        if isinstance(t, str) and t.strip():
            db.q("INSERT INTO sb_questions (level, text, source) VALUES (%s,%s,'ai')", (level, t.strip()))


# ───────────────────────── HELPERS ─────────────────────────
def student(uid):
    return db.q("SELECT s.*, g.name AS group_name, g.level FROM sb_students s "
                "LEFT JOIN sb_groups g ON g.id = s.group_id WHERE s.uid=%s", (uid,), one=True)


def groups_kb(prefix="setgroup"):
    gs = db.q("SELECT * FROM sb_groups ORDER BY name")
    return InlineKeyboardMarkup([[InlineKeyboardButton(f"{g['name']} · {g['level']}",
                                                       callback_data=f"{prefix}:{g['id']}")] for g in gs]), gs


async def pick_question(uid, level):
    sql = ("SELECT * FROM sb_questions WHERE level=%s AND id NOT IN "
           "(SELECT question_id FROM sb_attempts WHERE uid=%s AND question_id IS NOT NULL)")
    qs = db.q(sql, (level, uid))
    if not qs:
        await generate_questions(level)
        qs = db.q(sql, (level, uid)) or db.q("SELECT * FROM sb_questions WHERE level=%s", (level,))
    return random.choice(qs) if qs else None


def is_admin(update):
    return update.effective_user.id in ADMIN_IDS


def week_ago():
    return (dt.datetime.utcnow() - dt.timedelta(days=7)).isoformat()


# ───────────────────────── STUDENT FLOW ─────────────────────────
async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    u = update.effective_user
    s = student(u.id)
    if not s:
        db.q("INSERT INTO sb_students (uid, name, username, joined, last_active) VALUES (%s,%s,%s,%s,%s)",
             (u.id, u.full_name, u.username, now(), now()))
        ctx.user_data["await"] = "name"
        await update.message.reply_text(
            "👋 Welcome to Umrbek Teacher's Speaking Bot!\n\n"
            "✍️ Ism va familiyangizni yozing (masalan: Asal Alijonova):")
        return
    if not s["group_id"]:
        return await ask_group(update)
    await update.message.reply_text(f"Welcome back, {s['name']}! 🎤", reply_markup=MAIN_KB)


async def ask_group(update):
    kb, gs = groups_kb()
    if not gs:
        return await update.effective_message.reply_text(
            "Hali guruhlar qo'shilmagan. Ustozingizga ayting 🙂")
    await update.effective_message.reply_text("📚 Guruhingizni tanlang:", reply_markup=kb)


async def cmd_group(update, ctx):
    await ask_group(update)


async def on_callback(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    uid = q.from_user.id
    action, _, arg = q.data.partition(":")

    if action == "setgroup":
        db.q("UPDATE sb_students SET group_id=%s WHERE uid=%s", (int(arg), uid))
        s = student(uid)
        await q.edit_message_text(f"✅ Group: {s['group_name']} ({s['level']})")
        await q.message.reply_text(HOW_TO, reply_markup=MAIN_KB, parse_mode="HTML")
    elif action == "retry":
        db.q("UPDATE sb_students SET current_q=%s WHERE uid=%s", (int(arg), uid))
        qq = db.q("SELECT text FROM sb_questions WHERE id=%s", (int(arg),), one=True)
        ctx.user_data["retry"] = True
        await q.message.reply_text(
            f"🔁 Try again — use the corrections!\n\n❓ <b>{esc(qq['text'])}</b>\n\n🎤 Send a voice message.",
            parse_mode="HTML")
    elif action == "next":
        await send_question(q.message, uid, ctx)
    elif action == "report" and uid in ADMIN_IDS:
        await q.message.reply_text(group_report(int(arg)), parse_mode="HTML")


HOW_TO = ("<b>How to use</b> 🎤\n\n"
          "1️⃣ Tap <b>🎤 New question</b>\n"
          "2️⃣ Hold the mic button and answer with a <b>voice message</b> (30–90 seconds)\n"
          "3️⃣ Get feedback: what you said ➜ how to say it better\n"
          "4️⃣ Tap <b>🔁 Try again</b> and beat your score!\n\n"
          "💡 To'liq gaplar bilan gapiring. Kamida 3–4 gap ayting.")


async def send_question(msg, uid, ctx):
    s = student(uid)
    if not s or not s["group_id"]:
        return await msg.reply_text("Avval /start bosing va guruhni tanlang.")
    await msg.chat.send_action("typing")
    qq = await pick_question(uid, s["level"])
    if not qq:
        return await msg.reply_text("Savol topilmadi, keyinroq urinib ko'ring.")
    db.q("UPDATE sb_students SET current_q=%s WHERE uid=%s", (qq["id"], uid))
    ctx.user_data["retry"] = False
    await msg.reply_text(f"❓ <b>{esc(qq['text'])}</b>\n\n🎤 Answer with a voice message.",
                         parse_mode="HTML", reply_markup=MAIN_KB)


async def on_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    uid, text = update.effective_user.id, update.message.text.strip()
    if ctx.user_data.get("await") == "name":
        ctx.user_data.pop("await")
        db.q("UPDATE sb_students SET name=%s WHERE uid=%s", (text[:60], uid))
        return await ask_group(update)
    if text == BTN_NEW:
        return await send_question(update.message, uid, ctx)
    if text == BTN_ME:
        return await my_progress(update, ctx)
    if text == BTN_HELP:
        return await update.message.reply_text(HOW_TO, parse_mode="HTML")
    # typed / dictated answer
    await handle_answer(update, ctx, text, mode="text", seconds=0)


async def on_voice(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    v = update.message.voice or update.message.audio
    if v.duration and v.duration > MAX_VOICE_SEC:
        return await update.message.reply_text("⏱ 3 daqiqadan qisqaroq yuboring.")
    if v.duration and v.duration < 5:
        return await update.message.reply_text("🎤 Juda qisqa. Kamida 15–20 soniya gapiring.")
    status = await update.message.reply_text("🎧 Listening...")
    try:
        f = await v.get_file()
        audio = bytes(await f.download_as_bytearray())
        text = await transcribe(audio)
    except Exception as e:
        log.exception("transcribe failed: %s", e)
        return await status.edit_text("⚠️ Ovozni o'qib bo'lmadi. Qayta yuboring.")
    await handle_answer(update, ctx, text, mode="voice", seconds=v.duration or 0, status=status)


async def handle_answer(update, ctx, answer, mode, seconds, status=None):
    uid = update.effective_user.id
    s = student(uid)
    say = (status.edit_text if status else update.message.reply_text)
    if not s or not s["group_id"]:
        return await say("Avval /start bosing va guruhni tanlang.")
    if not s["current_q"]:
        return await say(f"Avval savol oling: {BTN_NEW}")
    words = len(answer.split())
    if words < MIN_WORDS:
        return await say(f"🗣 You said: “{answer}”\n\n"
                         f"Juda qisqa ({words} so'z). Kamida {MIN_WORDS} so'z — to'liq gaplar bilan gapiring 🙂")
    qq = db.q("SELECT * FROM sb_questions WHERE id=%s", (s["current_q"],), one=True)
    if status:
        await status.edit_text("✍️ Checking your grammar and vocabulary...")
    else:
        status = await update.message.reply_text("✍️ Checking your grammar and vocabulary...")
    try:
        fb = await get_feedback(qq["text"], answer, s["level"])
    except Exception as e:
        log.exception("claude failed: %s", e)
        return await status.edit_text("⚠️ Xatolik. Iltimos, qayta yuboring.")

    is_retry = 1 if ctx.user_data.get("retry") else 0
    prev = db.q("SELECT grammar, vocab FROM sb_attempts WHERE uid=%s AND question_id=%s "
                "ORDER BY id DESC LIMIT 1", (uid, qq["id"]), one=True) if is_retry else None
    db.q("""INSERT INTO sb_attempts (uid, question_id, mode, transcript, corrected, grammar, vocab,
            words, seconds, mistakes, is_retry, created) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
         (uid, qq["id"], mode, answer, fb["corrected"], fb["grammar"], fb["vocab"], words, seconds,
          json.dumps(fb["mistakes"], ensure_ascii=False), is_retry, now()))
    db.q("UPDATE sb_students SET last_active=%s WHERE uid=%s", (now(), uid))
    ctx.user_data["retry"] = False

    await status.edit_text(format_feedback(answer, fb, prev), parse_mode="HTML",
                           reply_markup=InlineKeyboardMarkup([[
                               InlineKeyboardButton("🔁 Try again", callback_data=f"retry:{qq['id']}"),
                               InlineKeyboardButton("➡️ Next question", callback_data="next:")]]))


def format_feedback(answer, fb, prev=None):
    out = [f"🗣 <b>You said:</b>\n<i>{esc(answer)}</i>"]
    if fb["mistakes"]:
        out.append(f"✅ <b>Better:</b>\n{esc(fb['corrected'])}")
        out.append("📌 <b>Mistakes:</b>\n" + "\n".join(
            f"• <s>{esc(m.get('wrong'))}</s> → <b>{esc(m.get('right'))}</b> — {esc(m.get('rule'))}"
            for m in fb["mistakes"]))
    else:
        out.append("🎉 <b>No grammar mistakes!</b>")
    if fb["upgrades"]:
        out.append("⭐ <b>Upgrade your words:</b>\n" + "\n".join(
            f"• {esc(u.get('basic'))} → <b>{esc(u.get('better'))}</b>" for u in fb["upgrades"]))
    score = f"📊 Grammar <b>{fb['grammar']}/10</b> · Vocabulary <b>{fb['vocab']}/10</b>"
    if prev:
        dg, dv = fb["grammar"] - prev["grammar"], fb["vocab"] - prev["vocab"]
        score += f"\n🔁 Before: {prev['grammar']}/10 · {prev['vocab']}/10  ({dg:+d} / {dv:+d})"
    out.append(score)
    if fb.get("on_topic") is False:
        out.append("⚠️ Savolga to'liq javob bermadingiz — savol haqida gapiring.")
    if fb.get("comment"):
        out.append(f"💬 {esc(fb['comment'])}")
    return "\n\n".join(out)[:4000]


async def my_progress(update, ctx):
    uid = update.effective_user.id
    rows = db.q("SELECT grammar, vocab, mistakes, created, seconds FROM sb_attempts "
                "WHERE uid=%s ORDER BY id", (uid,))
    if not rows:
        return await update.message.reply_text(f"Hali javob yo'q. {BTN_NEW} bosing!")
    week = [r for r in rows if r["created"] >= week_ago()]
    first, last = rows[:5], rows[-5:]
    avg = lambda rs, k: sum(r[k] for r in rs) / len(rs)
    cats = Counter(m.get("category", "other") for r in rows[-20:] for m in json.loads(r["mistakes"] or "[]"))
    days = {r["created"][:10] for r in rows}
    streak, d = 0, dt.date.today()
    while d.isoformat() in days:
        streak, d = streak + 1, d - dt.timedelta(days=1)
    mins = sum(r["seconds"] or 0 for r in rows) // 60
    txt = (f"📊 <b>Your progress</b>\n\n"
           f"🎤 Answers: <b>{len(rows)}</b> (this week: {len(week)})\n"
           f"⏱ Speaking time: <b>{mins} min</b>\n"
           f"🔥 Streak: <b>{streak} day(s)</b>\n\n"
           f"Grammar: {avg(first,'grammar'):.1f} → <b>{avg(last,'grammar'):.1f}</b>\n"
           f"Vocabulary: {avg(first,'vocab'):.1f} → <b>{avg(last,'vocab'):.1f}</b>\n")
    if cats:
        txt += "\n🎯 <b>Work on:</b>\n" + "\n".join(f"• {c} ({n}×)" for c, n in cats.most_common(3))
    await update.message.reply_text(txt, parse_mode="HTML")


# ───────────────────────── TEACHER / ADMIN ─────────────────────────
async def cmd_addgroup(update, ctx):
    if not is_admin(update):
        return
    raw = " ".join(ctx.args)
    if "|" not in raw:
        return await update.message.reply_text(
            "Format: /addgroup Group name | Level\nLevels: " + ", ".join(LEVELS))
    name, level = [x.strip() for x in raw.split("|", 1)]
    level = next((l for l in LEVELS if l.lower() == level.lower()), None)
    if not level:
        return await update.message.reply_text("Level must be one of: " + ", ".join(LEVELS))
    db.q("INSERT INTO sb_groups (name, level) VALUES (%s,%s)", (name, level))
    await update.message.reply_text(f"✅ Group added: {name} ({level})")


async def cmd_groups(update, ctx):
    if not is_admin(update):
        return
    gs = db.q("SELECT g.id, g.name, g.level, COUNT(s.uid) AS n FROM sb_groups g "
              "LEFT JOIN sb_students s ON s.group_id=g.id GROUP BY g.id, g.name, g.level ORDER BY g.name")
    txt = "\n".join(f"#{g['id']} {g['name']} · {g['level']} · {g['n']} students" for g in gs)
    await update.message.reply_text(txt or "No groups yet. /addgroup Name | Level")


async def cmd_delgroup(update, ctx):
    if not is_admin(update) or not ctx.args:
        return await update.message.reply_text("Format: /delgroup ID (see /groups)")
    db.q("UPDATE sb_students SET group_id=NULL WHERE group_id=%s", (int(ctx.args[0]),))
    db.q("DELETE FROM sb_groups WHERE id=%s", (int(ctx.args[0]),))
    await update.message.reply_text("🗑 Deleted.")


async def cmd_addq(update, ctx):
    if not is_admin(update):
        return
    raw = " ".join(ctx.args)
    if "|" not in raw:
        return await update.message.reply_text("Format: /addq Level | Your question?")
    level, text = [x.strip() for x in raw.split("|", 1)]
    level = next((l for l in LEVELS if l.lower() == level.lower()), None)
    if not level:
        return await update.message.reply_text("Level must be one of: " + ", ".join(LEVELS))
    db.q("INSERT INTO sb_questions (level, text, source) VALUES (%s,%s,'teacher')", (level, text))
    await update.message.reply_text(f"✅ Question added for {level}")


def group_report(gid):
    g = db.q("SELECT * FROM sb_groups WHERE id=%s", (gid,), one=True)
    if not g:
        return "Group not found."
    studs = db.q("SELECT * FROM sb_students WHERE group_id=%s ORDER BY name", (gid,))
    since = week_ago()
    lines, cats, inactive = [], Counter(), []
    tot_ans = tot_min = 0
    for s in studs:
        rows = db.q("SELECT grammar, vocab, mode, seconds, mistakes FROM sb_attempts "
                    "WHERE uid=%s AND created>=%s", (s["uid"], since))
        if not rows:
            inactive.append(s["name"])
            continue
        n = len(rows)
        g_avg = sum(r["grammar"] for r in rows) / n
        v_avg = sum(r["vocab"] for r in rows) / n
        mins = sum(r["seconds"] or 0 for r in rows) / 60
        typed = sum(1 for r in rows if r["mode"] == "text")
        tot_ans, tot_min = tot_ans + n, tot_min + mins
        for r in rows:
            cats.update(m.get("category", "other") for m in json.loads(r["mistakes"] or "[]"))
        lines.append((n, f"• <b>{esc(s['name'])}</b> — {n} ans · {mins:.0f} min · "
                         f"G {g_avg:.1f} · V {v_avg:.1f}" + (f" · ⌨️{typed} typed" if typed else "")))
    lines.sort(key=lambda x: -x[0])
    out = [f"📋 <b>{esc(g['name'])}</b> ({g['level']}) — last 7 days",
           f"👥 {len(studs)} students · ✅ {len(lines)} active · 🎤 {tot_ans} answers · ⏱ {tot_min:.0f} min"]
    if lines:
        out.append("\n".join(l for _, l in lines))
    if cats:
        out.append("🎯 <b>Group's top mistakes (teach these next):</b>\n" +
                   "\n".join(f"{i}. {c} — {n}×" for i, (c, n) in enumerate(cats.most_common(5), 1)))
    if inactive:
        out.append("😴 <b>No answers this week:</b>\n" + ", ".join(esc(x) for x in inactive))
    return "\n\n".join(out)[:4000]


async def cmd_report(update, ctx):
    if not is_admin(update):
        return
    kb, gs = groups_kb(prefix="report")
    if not gs:
        return await update.message.reply_text("No groups yet.")
    await update.message.reply_text("Which group?", reply_markup=kb)


async def weekly_report(ctx: ContextTypes.DEFAULT_TYPE):
    for g in db.q("SELECT id FROM sb_groups ORDER BY name"):
        for admin in ADMIN_IDS:
            try:
                await ctx.bot.send_message(admin, group_report(g["id"]), parse_mode="HTML")
            except Exception as e:
                log.warning("weekly report to %s failed: %s", admin, e)


async def cmd_myid(update, ctx):
    await update.message.reply_text(f"Your Telegram ID: {update.effective_user.id}")


async def cmd_adminhelp(update, ctx):
    if not is_admin(update):
        return
    await update.message.reply_text(
        "Teacher commands:\n"
        "/addgroup Name | Level — add group\n"
        "/groups — list groups\n"
        "/delgroup ID — delete group\n"
        "/addq Level | Question — add your own question\n"
        "/report — group report (last 7 days)\n"
        "Weekly report arrives automatically every Monday 09:00.\n\n"
        "Levels: " + ", ".join(LEVELS))


async def on_error(update, ctx):
    log.exception("Unhandled error", exc_info=ctx.error)


def main():
    db.init()
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("group", cmd_group))
    app.add_handler(CommandHandler("myid", cmd_myid))
    app.add_handler(CommandHandler("admin", cmd_adminhelp))
    app.add_handler(CommandHandler("addgroup", cmd_addgroup))
    app.add_handler(CommandHandler("groups", cmd_groups))
    app.add_handler(CommandHandler("delgroup", cmd_delgroup))
    app.add_handler(CommandHandler("addq", cmd_addq))
    app.add_handler(CommandHandler("report", cmd_report))
    app.add_handler(CallbackQueryHandler(on_callback))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, on_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_error_handler(on_error)
    # Monday 09:00 Tashkent = 04:00 UTC (PTB: 0=Sunday, 1=Monday)
    app.job_queue.run_daily(weekly_report, time=dt.time(4, 0, tzinfo=dt.timezone.utc), days=(1,))
    log.info("Speaking bot started")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
