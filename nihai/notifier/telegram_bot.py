"""
telegram_bot.py — Tek-yönlü bildirim (sinyal/uyarı operatöre).

PDF Referansları:
- Madde 47 : Kritik olaylar anlık operatöre iletilir (push/Telegram/SMS)
- Madde 36 : Heartbeat (sessiz çöküş tespiti) — Telegram'a periyodik nabız

Token boşsa modül sessizce no-op çalışır.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
from datetime import datetime

from loguru import logger

from nihai import net
from nihai.atomic_io import tail_lines
from nihai.config import DATA_DIR, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

_API = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"

# --- Paylaşılan HTTP istemcisi (katalog #27) ----------------------------------------
# Modül düzeyi `httpx.get/post` HER ÇAĞRIDA yeni bir `Client` kurar ve bunun bedeli ağ
# DEĞİL, SSL bağlamı + CA demeti yüklemesidir (ölçüldü: p50 224,66 ms). `CommandListener`
# 7/24 ~26 sn'de bir `getUpdates` çağırır → günde ~3.300 kez ödenen bir vergiydi.
#
# İstemci artık `nihai.net`te: aynı kusur `data/nasdaq_calendar` ve `execution/screen`
# içinde de vardı ve orada DÖNGÜ içindeydi. Üç modül tek istemciyi (tek SSL bağlamı, tek
# bağlantı havuzu) paylaşır; `_http` geriye dönük ad olarak korunur.
_http = net.shared_client
_EVENT_LOCK = threading.Lock()


def _json_sonlu_temizle(obj: object) -> object:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_sonlu_temizle(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sonlu_temizle(v) for v in obj]
    return obj


def _event(kind: str, **fields) -> None:
    try:
        from nihai.atomic_io import dosya_kilidi
        path = DATA_DIR / "telegram_status.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"kind": kind, "at": time.time(), **fields}
        try:
            satir = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        except ValueError:
            satir = json.dumps(_json_sonlu_temizle(payload), ensure_ascii=False, allow_nan=False)
        with _EVENT_LOCK, dosya_kilidi(path, bekle=5.0), path.open("a", encoding="utf-8") as stream:
            stream.write(satir + "\n")
    except OSError as exc:
        logger.warning(f"[telegram] durum kaydedilemedi: {type(exc).__name__}")


def status(*, probe: bool = False) -> dict:
    if probe and is_enabled():
        try:
            base = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/"
            me = _http().get(base + "getMe", timeout=10).json()
            webhook = _http().get(base + "getWebhookInfo", timeout=10).json()
            info = webhook.get("result") or {}
            _event("probe", ok=bool(me.get("ok") and webhook.get("ok")),
                   username=(me.get("result") or {}).get("username"),
                   webhook_active=bool(info.get("url")), pending_updates=info.get("pending_update_count"))
        except Exception as exc:
            _event("probe", ok=False, error=type(exc).__name__)
    path = DATA_DIR / "telegram_status.jsonl"
    events = []
    for line in tail_lines(path, 500) if path.exists() else []:
        try:
            entry = json.loads(line)
            if isinstance(entry, dict):
                events.append(entry)
        except ValueError:
            continue
    latest = {e["kind"]: e for e in events if isinstance(e, dict) and "kind" in e}
    poll = latest.get("poll")
    poll_at = poll.get("at") if isinstance(poll, dict) else None
    poll_ok = bool(
        poll and poll.get("ok")
        and isinstance(poll_at, (int, float)) and not isinstance(poll_at, bool)
        and math.isfinite(poll_at) and (time.time() - float(poll_at)) < 90
    )
    return {"enabled": is_enabled(), "probe": latest.get("probe"), "last_send": latest.get("send"),
            "poll": poll, "poll_fresh": poll_ok,
            "commands": [e for e in events if e.get("kind") == "command"][-20:],
            "templates": {"test": "Nihai Algoritma web paneli: test bildirimi.",
                          "signal": "SİNYAL: SEMBOL — eylem, fiyat, hedef, stop, R:R, kalite",
                          "alert": "Seviye — açıklama — zaman"}}


def is_enabled() -> bool:
    return bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)


_KACIS_GERI = re.compile(r"\\([_*`\[])")


def _duz_metin(text: str) -> str:
    """Markdown kaçışlarını geri al (düz metin kipinde ters bölüler görünmesin)."""
    return _KACIS_GERI.sub(r"\1", str(text))


def _ayristirma_hatasi(response) -> bool:
    """Telegram 400 'can't parse entities' — Markdown varlık hatası."""
    if response.status_code != 400:
        return False
    try:
        return "parse" in str(response.json().get("description", "")).lower()
    except Exception:  # noqa: BLE001
        return True


_MAX_TELEGRAM_LEN = 4096


def _kirp_telegram(metin: str, limit: int = _MAX_TELEGRAM_LEN) -> str:
    s = str(metin)
    if len(s) <= limit:
        return s
    ek = "\n… (kısaltıldı)"
    return s[: max(0, limit - len(ek))].rstrip("\\") + ek


def _post(text: str) -> bool:
    # Tur-130 (BULGU-130-18, Gemini 3. denetim): `md_kac` yalnız iki yola eklenmişti; `/beyin` (KAPI_GECILEMEDI),
    # `/devam` (MANUEL_TEST), bilinmeyen komut (`/foo_bar`), istisna metinleri, günlük özet etiketleri (NO_EDGE) ve
    # LLM metni hâlâ tek alt çizgiyle HTTP 400 alıp SESSİZCE düşüyordu. Tek tek kaçışlamak her yeni metinde aynı
    # hatayı tekrar ettirir → TESLİM GARANTİSİ burada: Markdown ayrıştırma hatasında mesaj bir kez DÜZ METİN olarak
    # yeniden gönderilir (biçim kaybolur, uyarı kaybolmaz). Tur-186 (14O-1): >4096 karakter 400 limiti korunur.
    try:
        api_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        parca = _kirp_telegram(text)
        response = _http().post(api_url, json={
            "chat_id": TELEGRAM_CHAT_ID, "text": parca,
            "parse_mode": "Markdown", "disable_web_page_preview": True,
        }, timeout=10)
        if _ayristirma_hatasi(response):
            _event("send", ok=False, status_code=400, markdown_hatasi=True)
            response = _http().post(api_url, json={
                "chat_id": TELEGRAM_CHAT_ID, "text": _kirp_telegram(_duz_metin(text)),
                "disable_web_page_preview": True,
            }, timeout=10)
        payload = response.json()
        ok = response.status_code == 200 and bool(payload.get("ok"))
        _event("send", ok=ok, status_code=response.status_code)
        return ok
    except Exception as e:
        _event("send", ok=False, error=type(e).__name__)
        logger.warning(f"[telegram] gönderim hatası: {type(e).__name__}")
        return False


def send(text: str, *, bekle: bool = False) -> bool | None:
    """Fire-and-forget: ağ çağrısı arka plan daemon thread'inde — ana tarama
    döngüsü Telegram yavaş/erişilemez olsa bile bloke olmaz (timeout 10 sn idi).

    `bekle=True` (Tur-130, BULGU-130-55): EŞZAMANLI gönderir ve sonucu döner — çağıran süreç hemen çıkacaksa
    (`daily_summary --send` CLI'ı) daemon thread süreçle birlikte ölüp HTTPS isteği hiç tamamlanmıyordu."""
    if not is_enabled():
        return None
    if bekle:
        return _post(text)
    threading.Thread(target=_post, args=(text,), daemon=True).start()
    return None


def _post_photo(image: bytes, caption: str) -> bool:
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    try:
        cap = _kirp_telegram(caption, 1024)
        response = _http().post(
            url,
            data={"chat_id": TELEGRAM_CHAT_ID, "caption": cap, "parse_mode": "Markdown"},
            files={"photo": ("chart.png", image, "image/png")},
            timeout=20,
        )
        if _ayristirma_hatasi(response):     # Tur-130 (BULGU-130-18): LLM alt yazısı grafiği düşürmesin
            _event("send", ok=False, status_code=400, markdown_hatasi=True, photo=True)
            response = _http().post(
                url, data={"chat_id": TELEGRAM_CHAT_ID, "caption": _kirp_telegram(_duz_metin(caption), 1024)},
                files={"photo": ("chart.png", image, "image/png")}, timeout=20,
            )
        ok = response.status_code == 200 and bool(response.json().get("ok"))
        _event("send", ok=ok,
               status_code=response.status_code, photo=True)
        return ok
    except Exception as e:
        _event("send", ok=False, error=type(e).__name__, photo=True)
        logger.warning(f"[telegram] foto gönderim hatası: {type(e).__name__}")
        return False


def send_photo(image: bytes, caption: str = "") -> None:
    """Fire-and-forget PNG gönderimi (B2 /grafik). Token yoksa veya görsel boşsa no-op."""
    if not is_enabled() or not image:
        return
    threading.Thread(target=_post_photo, args=(image, caption), daemon=True).start()


def notify_signal(symbol: str, action: str, price: float, rr: float, quality: float,
                  reasons: str = "", stop: float | None = None,
                  target: float | None = None, hedef_nominal: bool = False) -> None:
    lines = [f"📡 *SİNYAL: {md_kac(symbol)}*",
             f"Eylem: `{action}` @ `{price:.2f}`"]
    if stop is not None and target is not None:
        # Tur-106 (BULGU-106-28): quant / trailing kipinde pozisyon sabit hedefte KAPANMAZ (çıkış izleyen stop);
        # bu sistemde uyarı = emir olduğundan nominal hedef kâr-al seviyesi gibi okunmamalı.
        etiket = "Hedef (nominal · çıkış izleyen stopla)" if hedef_nominal else "Hedef"
        lines.append(f"🎯 {etiket}: `{target:.2f}`  |  🛑 Stop: `{stop:.2f}`")
    lines.append(f"R:R: `{rr:.2f}` | Kalite: `{quality:.2f}`")
    if reasons:
        lines.append(md_kac(reasons))
    lines.append(f"_{datetime.now():%H:%M:%S}_")
    send("\n".join(lines))


def md_kac(metin: str) -> str:
    """Telegram (eski) Markdown'da serbest metni KAÇIŞLAR: ``_ * ` [`` önüne ters bölü.

    Tur-128 (BULGU-128-66, Gemini 3. tur): `parse_mode="Markdown"` iken serbest metindeki tek sayıda alt çizgi
    (`DTE_GUARD_NO_QUOTE`, `predictions_log`, `META_P0.55` …) varlık ayrıştırmasını bozup Telegram'ın HTTP 400
    döndürmesine, yani kapanış/kritik uyarının SESSİZCE düşmesine yol açıyordu."""
    out = str(metin)
    # Tur-130 (BULGU-130-18): eski Markdown'da ters bölü KAÇIŞLANAMAZ — `\\` iki ters bölü olarak görünüyor ve
    # Windows yollarını bozuyordu. Yalnız dört varlık karakteri kaçışlanır.
    for ch in ("_", "*", "`", "["):
        out = out.replace(ch, "\\" + ch)
    return out


def notify_alert(level: str, text: str, *, bekle: bool = False) -> None:
    """`bekle=True`: gönderim EŞZAMANLI (çağıran süreç hemen çıkacaksa — ör. deadman `sys.exit`; daemon thread
    süreçle birlikte ölüp HTTPS isteği hiç tamamlanmıyordu, Tur-128)."""
    icon = {"INFO": "ℹ️", "WARN": "⚠️", "ERROR": "🚨", "CRIT": "🔴", "KRITIK": "🔴"}.get(level, "•")
    mesaj = f"{icon} *{md_kac(level)}*\n{md_kac(text)}\n_{datetime.now():%H:%M:%S}_"
    # Tur-195 (R1): Telegram boşken KRİTİK uyarı masaüstüne (Windows bildirimi) düşer; yerel kanal fail-soft.
    try:
        from nihai.notifier import yerel_bildirim
        if bekle:
            yerel_bildirim.gonder(level, text, telegram_acik=is_enabled())
        else:
            yerel_bildirim.gonder_arka_planda(level, text, telegram_acik=is_enabled())
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[telegram] yerel bildirim atlandı: {type(e).__name__}")
    if bekle:
        if is_enabled():
            _post(mesaj)
        return
    send(mesaj)


def heartbeat() -> None:
    """Madde 36 — seans-farkındalıklı heartbeat çağırılır."""
    send(f"💚 heartbeat | {datetime.now():%Y-%m-%d %H:%M:%S}")


# Telegram mesaj sınırı 4096 karakter; karne uzarsa sunucu 400 döner ve mesaj TAMAMEN
# kaybolur. Kırpma sessiz olmasın diye kesildiği söylenir.
_TG_MAX = 3900


def ai_status_text() -> str:
    """AI dürüstlük karnesi metni (KARAR-DIŞI) — `nihai/ai` katmanının Telegram bağı (Tur-37).

    Bildirim katmanı bugüne kadar sistemin PERFORMANSINI (sinyal/uyarı/heartbeat) taşıyordu
    ama kendi TAHMİN KALİTESİ hakkında tek satır söylemiyordu: operatör telefondan "model
    kalibre mi" sorusunu SORAMIYORDU. `/beyin` komutu (execution/main.py) bunu sorar.

    İçerik `nihai.ai.observatory.ai_status_text` tarafından üretilir ve SALT OKUNURDUR —
    hiçbir sınav yeniden koşulmaz, hiçbir model fit edilmez, hiçbir karar etkilenmez.
    AI katmanı yok/hatalıysa dürüstçe söyler (sessiz boş mesaj YOK)."""
    try:
        from nihai.ai.observatory import ai_status_text as _text
        out = (_text() or "").strip()
    except Exception as e:      # noqa: BLE001 — bildirim yolu AI katmanına bağımlı olamaz
        logger.debug(f"[telegram] AI karnesi üretilemedi: {e}")
        return "🧠 AI durumu okunamadı (katman yüklenemedi)."
    if not out:
        return "🧠 AI durumu ölçülmedi (henüz artefakt yok)."
    return out if len(out) <= _TG_MAX else out[:_TG_MAX] + "\n… (kırpıldı)"


# ---------------------------------------------------------------------------
# Komut dinleyici (iki-yönlü) — operatör telefondan watchlist/durum yönetir.
# Saf ayrıştırma (parse_command) ağdan ayrıştırıldı → test edilebilir.
# ---------------------------------------------------------------------------
def parse_command(text: str) -> tuple[str | None, str | None]:
    """'/add nvda' → ('add', 'NVDA'). Bot adı son eki ('/add@bot') temizlenir.
    Komut değilse (None, None). Argüman sembol gibi normalize edilir (upper)."""
    if not text:
        return None, None
    text = text.strip()
    if not text.startswith("/"):
        return None, None
    parts = text[1:].split()
    if not parts:
        return None, None
    cmd = parts[0].split("@", 1)[0].lower()      # '/add@MyBot' → 'add'
    arg = parts[1].strip().upper() if len(parts) > 1 else None
    return cmd, arg


def _get_updates(offset: int, timeout: int = 25) -> list[dict]:
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getUpdates"
    try:
        r = _http().get(url, params={"offset": offset, "timeout": timeout},
                        timeout=timeout + 10)
        payload = r.json()
        ok = r.status_code == 200 and bool(payload.get("ok"))
        _event("poll", ok=ok, status_code=r.status_code)
        return payload.get("result", []) if ok else []
    except Exception as e:
        _event("poll", ok=False, error=type(e).__name__)
        logger.debug(f"[telegram] getUpdates hatası: {type(e).__name__}")
        return []


class CommandListener:
    """getUpdates long-polling thread'i. Yalnızca yetkili chat_id'den komut kabul
    eder. handlers: {komut: çağrılabilir(arg)->str}. Dönen str operatöre yanıtlanır."""

    def __init__(self, handlers: dict, *, chat_id: str | None = None):
        self.handlers = handlers
        self.chat_id = str(chat_id or TELEGRAM_CHAT_ID)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._offset = 0

    def dispatch(self, text: str) -> str | None:
        """Saf dispatch (test edilebilir): metni komuta çevirip handler'ı çağırır."""
        cmd, arg = parse_command(text)
        if cmd is None:
            return None
        handler = self.handlers.get(cmd)
        if handler is None:
            return f"Bilinmeyen komut: /{cmd}. /help yaz."
        try:
            return handler(arg)
        except Exception as e:
            return f"Hata: {e}"

    def _loop(self) -> None:
        logger.info(f"[telegram] komut dinleyici başladı ({len(self.handlers)} komut)")
        while not self._stop.is_set():
            try:
                updates = _get_updates(self._offset)
            except Exception as e:
                logger.warning(f"[telegram] güncelleme döngüsü hatası: {e}")
                self._stop.wait(1.0)
                continue
            for upd in updates:
                try:
                    if not isinstance(upd, dict):
                        continue
                    uid = upd.get("update_id")
                    if isinstance(uid, int) and not isinstance(uid, bool):
                        self._offset = max(self._offset, uid + 1)
                    msg = upd.get("message")
                    if not isinstance(msg, dict):
                        continue
                    chat = msg.get("chat")
                    if not isinstance(chat, dict) or str(chat.get("id")) != self.chat_id:
                        continue                              # yetkisiz kaynak
                    text = msg.get("text")
                    if not isinstance(text, str):
                        text = ""
                    cmd, arg = parse_command(text)
                    if cmd:
                        _event("command", command=cmd, argument=(arg or "")[:40])
                    reply = self.dispatch(text)
                    if reply:
                        send(reply)
                except Exception as e:
                    logger.warning(f"[telegram] mesaj işleme hatası: {e}")
            self._stop.wait(1.0)

    def start(self) -> None:
        if not is_enabled() or (self._thread and self._thread.is_alive()):
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="tg-commands", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
