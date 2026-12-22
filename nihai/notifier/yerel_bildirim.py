"""
yerel_bildirim.py — Telegram yokken KRİTİK uyarının masaüstü yedeği (Tur-195, risk envanteri R1).

Sorun: bütün uyarı yolları (`telegram_bot.notify_alert`, ölü-adam `deadman --send`) Telegram'a gidiyordu; token boşken
kill-switch, BAYAT kanıt akışı ve tarama hataları HİÇBİR yere ulaşmıyordu ("kimse bakmıyor"). Telegram için kullanıcının
kendi bot token'ı gerekir; bu modül anahtarsız bir yedektir: Windows bildirim merkezi (toast). Görevler (deadman,
bekçiler) ve ana süreç kullanıcı oturumunda (Interactive) koştuğu için bildirim masaüstünde görünür.

Kurallar:
- Yalnız KRİTİK seviyeler (`CRIT`, `KRITIK`, `ERROR`); INFO/WARN masaüstüne düşmez.
- `YEREL_BILDIRIM=auto` (varsayılan): yalnız Telegram KAPALIYKEN; `on`: her zaman; `off`: hiç. Tanınmayan değer `auto`.
- Seviye başına soğuma (`YEREL_BILDIRIM_ARALIK_DK`, varsayılan 60): ölü-adam 15 dk'da bir BAYAT derken saatte bir bildirim.
- Her denenen bildirim `logs/yerel_bildirim.log`'a satır bırakır (bildirim kapansa da iz kalır).
- Metin PowerShell'e ORTAM DEĞİŞKENİYLE geçer (komut satırına gömülmez → enjeksiyon yok) ve XML-kaçışlıdır.
- Fail-soft: bildirim hatası çağıranı asla düşürmez.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from loguru import logger

from nihai import config as _cfg

KRITIK_SEVIYELER = frozenset({"CRIT", "KRITIK", "ERROR"})
_KIPLER = ("auto", "on", "off")
_DURUM_DOSYASI = "yerel_bildirim_son.json"
_GUNLUK = "yerel_bildirim.log"
_KILIT = threading.Lock()
_POWERSHELL_AUMID = r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
_MAX_METIN = 400
_XML_GECERSIZ_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _xml_temiz(metin: str) -> str:
    """XML 1.0'da geçersiz kontrol karakterlerini ve NUL'u sil (env/LoadXml çökmesini önler)."""
    return _XML_GECERSIZ_RE.sub("", str(metin))

_PS_BETIGI = (
    "$ErrorActionPreference='Stop';"
    "[void][Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime];"
    "[void][Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime];"
    "$b=[Security.SecurityElement]::Escape($env:NIHAI_BILDIRIM_BASLIK);"
    "$m=[Security.SecurityElement]::Escape($env:NIHAI_BILDIRIM_METIN);"
    "$x=New-Object Windows.Data.Xml.Dom.XmlDocument;"
    "$x.LoadXml(\"<toast><visual><binding template='ToastGeneric'><text>$b</text><text>$m</text></binding>"
    "</visual></toast>\");"
    "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('" + _POWERSHELL_AUMID + "')"
    ".Show([Windows.UI.Notifications.ToastNotification]::new($x))"
)


def kip() -> str:
    v = (os.getenv("YEREL_BILDIRIM") or "auto").strip().lower()
    return v if v in _KIPLER else "auto"


def aralik_sn() -> float:
    try:
        dk = float(os.getenv("YEREL_BILDIRIM_ARALIK_DK") or "60")
    except ValueError:
        dk = 60.0
    return dk * 60.0 if math.isfinite(dk) and dk >= 0 else 3600.0


def etkin(telegram_acik: bool) -> bool:
    k = kip()
    return sys.platform == "win32" and (k == "on" or (k == "auto" and not telegram_acik))


def _log_dir() -> Path:
    return Path(_cfg.LOG_DIR)


def _durum_oku() -> dict:
    try:
        d = json.loads((_log_dir() / _DURUM_DOSYASI).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _durum_yaz(d: dict) -> None:
    from nihai.atomic_io import atomic_write_text
    atomic_write_text(_log_dir() / _DURUM_DOSYASI, json.dumps(d, ensure_ascii=False))


def _gunluge(seviye: str, metin: str, sonuc: str) -> None:
    try:
        with (_log_dir() / _GUNLUK).open("a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {seviye} | {sonuc} | {metin[:_MAX_METIN]}\n")
    except OSError as e:
        logger.debug(f"[yerel_bildirim] günlük yazılamadı: {e}")


def _powershell(baslik: str, metin: str) -> int:
    env = {**os.environ, "NIHAI_BILDIRIM_BASLIK": _xml_temiz(baslik),
           "NIHAI_BILDIRIM_METIN": _xml_temiz(metin)}
    r = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                        "-Command", _PS_BETIGI], env=env, capture_output=True, timeout=20,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False)
    return r.returncode


def gonder(seviye: str, metin: str, *, telegram_acik: bool, simdi: float | None = None,
           kosucu: Callable[[str, str], int] | None = None) -> bool:
    """Kritik uyarıyı masaüstüne düşürür. True = bildirim gösterildi. Soğumadaysa/kapalıysa False (sessiz)."""
    from nihai.atomic_io import dosya_kilidi

    sev = (seviye or "").strip().upper()
    if sev not in KRITIK_SEVIYELER or not etkin(telegram_acik):
        return False
    if simdi is None or isinstance(simdi, bool) or not math.isfinite(simdi):
        t = time.time()
    else:
        t = float(simdi)
    metin = " ".join(_xml_temiz(metin).split())[:_MAX_METIN]
    with _KILIT:
        kilit_ctx: dosya_kilidi | None = None
        try:
            kilit_ctx = dosya_kilidi(_log_dir() / _DURUM_DOSYASI, bekle=25.0)
            kilit_ctx.__enter__()
        except OSError:
            kilit_ctx = None
        try:
            durum = _durum_oku()
            son = durum.get(sev)
            if (not isinstance(son, bool) and isinstance(son, (int, float))
                    and math.isfinite(son) and 0.0 <= (t - son) < aralik_sn()):
                return False
            try:
                rc = (kosucu or _powershell)(f"NihaiAlgoritma — {sev}", metin)
            except Exception as e:  # noqa: BLE001 — bildirim hatası çağıranı düşürmez
                _gunluge(sev, metin, f"HATA {type(e).__name__}")
                logger.warning(f"[yerel_bildirim] gösterilemedi: {type(e).__name__}")
                return False
            if rc != 0:
                _gunluge(sev, metin, f"HATA rc={rc}")
                return False
            durum[sev] = t
            try:
                _durum_yaz(durum)
            except OSError as e:
                logger.debug(f"[yerel_bildirim] durum yazılamadı: {e}")
            _gunluge(sev, metin, "GOSTERILDI")
            return True
        finally:
            if kilit_ctx is not None:
                kilit_ctx.__exit__(None, None, None)


def gonder_arka_planda(seviye: str, metin: str, *, telegram_acik: bool) -> None:
    """Tarama döngüsünü PowerShell açılışı (~1 sn) kadar bekletmemek için daemon thread'de."""
    if (seviye or "").strip().upper() not in KRITIK_SEVIYELER or not etkin(telegram_acik):
        return
    threading.Thread(target=gonder, args=(seviye, metin), kwargs={"telegram_acik": telegram_acik},
                     daemon=True, name="yerel-bildirim").start()


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    import argparse
    ap = argparse.ArgumentParser(description="Yerel (Windows) kritik uyarı kanalını dene")
    ap.add_argument("--dene", action="store_true", help="soğumayı yok sayıp bir deneme bildirimi göster")
    a = ap.parse_args()
    if a.dene:
        rc = _powershell("NihaiAlgoritma — deneme", "Yerel uyarı kanalı çalışıyor (Telegram boşken kritik uyarılar "
                                                    "buraya düşer).")
        print("gösterildi" if rc == 0 else f"HATA rc={rc}")
        raise SystemExit(0 if rc == 0 else 1)
    print(json.dumps({"kip": kip(), "aralik_dk": aralik_sn() / 60, "platform": sys.platform,
                      "son": _durum_oku()}, ensure_ascii=False))
