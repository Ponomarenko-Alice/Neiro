import os
import json
from pathlib import Path
from datetime import datetime
import telebot
from dotenv import load_dotenv

from src.blinks_analysis import calibrate_threshold, ear_series, blink_stats
from src.sound_analysis import analyze_audio
from src.fatigue_calc import fatigue_score, to_kss_absolute

load_dotenv()

BOT_TOKEN = os.getenv("TOKEN")
BASE_DIR = Path.cwd() / "videos"
BASE_DIR.mkdir(parents=True, exist_ok=True)

bot = telebot.TeleBot(BOT_TOKEN)

def udir(uid: int) -> Path:
    d = BASE_DIR / str(uid)
    d.mkdir(parents=True, exist_ok=True)
    return d

def jread(p: Path) -> dict:
    if not p.exists():
        return {}
    return json.loads(p.read_text())

def jwrite(p: Path, obj: dict):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2))

@bot.message_handler(commands=["start"])
def cmd_start(m):
    bot.reply_to(m, "Привет. Отправь 2 коротких видео для калибровки: сначала с открытыми глазами, потом — с морганиями. Затем пришли тестовое видео.")

@bot.message_handler(commands=["reset"])
def cmd_reset(m):
    p = udir(m.from_user.id) / "calibration_data.json"
    if p.exists():
        p.unlink()
    bot.reply_to(m, "Сброшено. Начни заново со стартового видео.")

@bot.message_handler(commands=["kss"])
def cmd_kss(m):
    uid = m.from_user.id
    parts = m.text.strip().split()
    if len(parts) != 2:
        bot.reply_to(m, "Формат: /kss 1–9")
        return
    try:
        val = int(parts[1])
    except:
        bot.reply_to(m, "Нужно число 1–9")
        return
    val = max(1, min(9, val))
    st = jread(udir(uid) / "calibration_data.json")
    st["KSS_baseline"] = val
    jwrite(udir(uid) / "calibration_data.json", st)
    bot.reply_to(m, "KSS сохранён. Отправь тестовое видео.")

def _save_incoming_video(m, fobj, folder: Path) -> Path:
    f = bot.get_file(fobj.file_id)
    path = folder / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    data = bot.download_file(f.file_path)
    path.write_bytes(data)
    return path

@bot.message_handler(content_types=["video", "video_note", "document"])
def handle_any_video(m):
    uid = m.from_user.id
    folder = udir(uid)

    if m.content_type == "video":
        path = _save_incoming_video(m, m.video, folder)
    elif m.content_type == "video_note":
        path = _save_incoming_video(m, m.video_note, folder)
    elif m.content_type == "document":
        name = (m.document.file_name or "").lower()
        mime = (m.document.mime_type or "").lower()
        if not ("video" in mime or name.endswith((".mp4", ".mov", ".mkv", ".avi", ".webm"))):
            bot.reply_to(m, "Это не видео. Пришли mp4/mov.")
            return
        path = _save_incoming_video(m, m.document, folder)
    else:
        bot.reply_to(m, "Это не видео. Пришли mp4/mov.")
        return

    cfg_p = folder / "calibration_data.json"
    st = jread(cfg_p) or {
        "first_video": None, "second_video": None,
        "KSS_baseline": 0, "EAR_THRESHOLD": 0.0, "FPS": 0.0,
        "blink_rate": 0.0, "avg_dur": 0.0
    }

    if st["first_video"] is None:
        st["first_video"] = str(path)
        jwrite(cfg_p, st)
        bot.reply_to(m, "Принято. Теперь видео с морганиями.")
        return

    if st["second_video"] is None:
        st["second_video"] = str(path)
        cal, fps = calibrate_threshold(st["first_video"], st["second_video"])
        if not cal:
            bot.reply_to(m, "Лицо не найдено. Повтори при лучшем свете.")
            return
        st["EAR_THRESHOLD"] = float(cal["ear_thr"])
        st["FPS"] = float(fps)
        vals, _ = ear_series(st["second_video"])
        rate, dur = blink_stats(vals, fps, st["EAR_THRESHOLD"])
        st["blink_rate"] = float(rate)
        st["avg_dur"] = float(dur)
        jwrite(cfg_p, st)
        bot.reply_to(m, "Калибровка готова. Введи /kss 1–9 и пришли тестовое видео.")
        return

    vals, fps = ear_series(str(path))
    thr = float(st.get("EAR_THRESHOLD", 0.0))
    rate, dur = blink_stats(vals, fps, thr)
    aud = analyze_audio(str(path))
    cur = {
        "blink_rate": float(rate),
        "avg_dur": float(dur),
        **aud
    }
    base = {
        "blink_rate": float(st.get("blink_rate", 0.0)),
        "avg_dur": float(st.get("avg_dur", 0.0)),
        "spectral_centroid_mean": 0.0,
        "spectral_flux_mean": 0.0,
        "rms_db_mean": 0.0,
        "f0_mean_hz": 0.0,
        "jitter_percent": 0.0,
        "shimmer_db": 0.0,
        "speech_rate_wpm": 0.0
    }
    s = fatigue_score(base, cur)
    kss0 = float(st.get("KSS_baseline", 5))
    kss = to_kss_absolute(s, kss0)
    bot.reply_to(m, f"Моргания: {rate:.2f}/мин, длит.: {dur*1000:.0f} мс. Оценка KSS: {kss}.")

def main():
    print("Бот запущен")
    bot.polling()

if __name__ == "__main__":
    main()
