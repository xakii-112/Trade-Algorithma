"""Defterlerin zaman damgası SÖZLEŞMESİ — hangi dosyanın hangi sütunu hangi saat diliminde (Tur-198, N13).

Defterler dilim etiketi TAŞIMAZ ve üç ayrı sözleşme bir arada yaşar (ölçüldü 2026-12-18, canlı dosyalarda):

  ET      ABD Doğu duvar saati, naive — işlem defterleri (`trades.csv`, `equity_curve.csv`, pozisyon girişleri);
          borsa günü/T+1/wash-sale mantığı ET tarihine bağlı olduğu için (`market_calendar.now_et_naive`)
  YEREL   makinenin yerel saati, naive (`datetime.now()`) — kayıt anları (`logged_at`, `resolved_at`, `saved_at`),
          karar ve işlem günlükleri; bu makinede Europe/Istanbul (UTC+3, yaz saati yok)
  UTC     UTC, naive — bar zamanı (`bar_ts`: Alpaca/hub barları naive-UTC)
  UTC_TZ  UTC, ISO metninde `+00:00` etiketiyle — AI defterleri ve denetim zinciri (`ts`)

Aynı AMD açılışı karar günlüğünde 20:44:56, `trades.csv`de 12:44:55 görünür; dosyalar arası birleştirme yapan her analiz
(otopsi, gölge terfi, denetim) bu farkı bilmek zorundadır (BULGU-16, 79-1, 106-8, 127-3 bu sınıftandı). Bu modül farkı
KODA taşır: `SOZLESME` tek kaynak, `utc()`/`sutun_utc()` tek dönüştürücü. Yazıcıların biçimi DEĞİŞMEDİ (eski satırlar
ve onları okuyan her şey olduğu gibi kalır).

Kendini sınama: canlı ekleme defterlerinde son satırın damgası, sözleşmeyle UTC'ye çevrilince dosyanın son yazımına
(mtime) dakikalar içinde yakın olmalıdır; dilim yanlış kayıtlıysa fark saat mertebesinde çıkar. `denetle()` bunu ölçer,
gece özeti tek satır basar:

    python -m nihai.zaman_sozlesmesi            # sözleşme tablosu + canlı denetim
"""
from __future__ import annotations

import csv
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ET = "ET"
YEREL = "YEREL"
UTC_NAIVE = "UTC"
UTC_TZ = "UTC_TZ"
DILIMLER = (ET, YEREL, UTC_NAIVE, UTC_TZ)
_NY = ZoneInfo("America/New_York")

# (dosya, alan) → sözleşme. Dosya adı DATA_DIR'a (log_ ön ekli olanlar LOG_DIR'a) göredir; `*` dosya adı kalıbıdır.
SOZLESME: dict[tuple[str, str], str] = {
    ("trades.csv", "entry_time"): ET,
    ("trades.csv", "exit_time"): ET,
    ("equity_curve.csv", "timestamp"): ET,
    ("state.json", "saved_at"): YEREL,
    ("state.json", "open_positions[].entry_time"): ET,
    ("predictions_log.csv", "logged_at"): YEREL,
    ("predictions_log.csv", "resolved_at"): YEREL,
    ("predictions_log.csv", "bar_ts"): UTC_NAIVE,
    ("live_features_log.csv", "logged_at"): YEREL,
    ("live_features_log.csv", "bar_ts"): UTC_NAIVE,
    ("audit_chain.jsonl", "ts"): UTC_TZ,
    ("ai_decisions.jsonl", "ts"): UTC_TZ,
    ("ai_episodes.jsonl", "ts"): UTC_TZ,
    ("ai_memory.jsonl", "ts"): UTC_TZ,
    ("ai_shadow_runner_log.jsonl", "ts"): UTC_TZ,
    ("log:decision_log_*.txt", "satır başı"): YEREL,
}

# Son satırı YAZIM ANINDA damgalanan ekleme defterleri: kendini sınamanın ölçtüğü yerler. (`trades.csv` dışarıda:
# kesinti telafisi geçmiş bar zamanıyla kapanış yazar, N9; `bar_ts` dışarıda: bar zamanı yazımdan dakikalar önce.)
DENETIM: tuple[tuple[str, str], ...] = (
    ("equity_curve.csv", "timestamp"),
    ("predictions_log.csv", "logged_at"),
    ("live_features_log.csv", "logged_at"),
    ("audit_chain.jsonl", "ts"),
    ("ai_decisions.jsonl", "ts"),
    ("log:decision_log_*.txt", "satır başı"),
)
TOLERANS_DK = 30.0


def utc(deger: object, dilim: str) -> datetime | None:
    """Tek damgayı sözleşmesine göre UTC etiketli datetime'a çevirir; ayrıştırılamıyorsa None.

    `UTC_TZ` dışındaki sözleşmelerde metin etiket taşıyorsa (ileride biri etiket eklerse) etikete güvenilir."""
    if dilim not in DILIMLER:
        raise ValueError(f"bilinmeyen zaman sözleşmesi: {dilim!r}")
    if deger is None or isinstance(deger, bool) or deger is pd.NaT:
        return None
    if isinstance(deger, (float, np.floating)) and not math.isfinite(float(deger)):
        return None
    try:
        if pd.isna(deger):
            return None
    except (TypeError, ValueError):
        pass
    try:
        t = deger if isinstance(deger, datetime) else datetime.fromisoformat(str(deger).strip())
    except ValueError:
        return None
    if t.tzinfo is not None:
        return t.astimezone(UTC)
    if dilim == ET:
        return t.replace(tzinfo=_NY).astimezone(UTC)
    if dilim == YEREL:
        return t.astimezone(UTC)          # naive astimezone = makinenin yerel kuralı (yaz saati dahil)
    return t.replace(tzinfo=UTC)          # UTC ve etiketi düşmüş UTC_TZ


def sutun_utc(dosya: str, alan: str, seri: pd.Series) -> pd.Series:
    """Bir defter sütununu `SOZLESME`deki dilimiyle UTC'ye çevirir (dosyalar arası birleştirmenin tek yolu).
    Kayıtsız (dosya, alan) → KeyError: tahmin edilmez."""
    dilim = SOZLESME[(dosya, alan)]
    return pd.Series([utc(v, dilim) for v in seri], index=seri.index, dtype="object")


def _kuyruk(path: Path, n_bayt: int = 65536) -> list[str]:
    with path.open("rb") as f:
        f.seek(0, 2)
        boy = f.tell()
        f.seek(max(0, boy - n_bayt))
        parca = f.read().decode("utf-8", errors="replace")
    satirlar = [s for s in parca.splitlines() if s.strip()]
    return satirlar[1:] if boy > n_bayt else satirlar      # yarım kalmış ilk satırı at


def _son_deger(path: Path, alan: str) -> str | None:
    """Dosyanın SON kaydındaki alan değeri (büyük dosyada yalnız kuyruk okunur)."""
    if path.suffix == ".jsonl":
        for s in reversed(_kuyruk(path)):
            try:
                obj = json.loads(s)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            v = obj.get(alan)
            if v:
                return str(v)
        return None
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            baslik = next(csv.reader([f.readline()]), [])
        if alan not in baslik:
            return None
        j = baslik.index(alan)
        for s in reversed(_kuyruk(path)):
            hucre = next(csv.reader([s]), [])
            if len(hucre) > j and hucre[j] and hucre[j] != alan:
                return hucre[j]
        return None
    for s in reversed(_kuyruk(path)):                       # karar günlüğü: "YYYY-MM-DD HH:MM:SS | ..."
        bas = s.split("|", 1)[0].strip()
        if len(bas) >= 19:
            return bas[:19]
    return None


def _yol(dosya: str, data_dir: Path, log_dir: Path) -> Path | None:
    if dosya.startswith("log:"):
        adaylar: list[tuple[float, Path]] = []
        for p in log_dir.glob(dosya[4:]):
            try:
                adaylar.append((p.stat().st_mtime, p))
            except OSError:
                continue
        if not adaylar:
            return None
        return max(adaylar, key=lambda x: x[0])[1]
    p = data_dir / dosya
    return p if p.exists() else None


def denetle(data_dir: Path | None = None, log_dir: Path | None = None,
            tolerans_dk: float = TOLERANS_DK) -> list[dict]:
    """Canlı ekleme defterlerinde sözleşmeyi sına: son damga (UTC) ↔ dosyanın son yazımı (mtime).

    durum: UYUMLU (|fark| ≤ tolerans) · GELECEK (damga son yazımdan SONRA → sözleşme kesin yanlış) ·
    ESKI_SATIR (son satır son yazımdan eski: yeniden yazım ya da dilim kayması; `fark_saat` ipucudur) · YOK."""
    if isinstance(tolerans_dk, bool) or not math.isfinite(tolerans_dk) or tolerans_dk < 0:
        raise ValueError(f"geçersiz tolerans_dk: {tolerans_dk!r}")
    if data_dir is None or log_dir is None:
        from nihai.config import DATA_DIR, LOG_DIR
        data_dir = data_dir or DATA_DIR
        log_dir = log_dir or LOG_DIR
    out = []
    for dosya, alan in DENETIM:
        dilim = SOZLESME[(dosya, alan)]
        kayit: dict = {"dosya": dosya, "alan": alan, "dilim": dilim, "durum": "YOK"}
        p = _yol(dosya, Path(data_dir), Path(log_dir))
        if p is None:
            out.append(kayit)
            continue
        try:
            ham = _son_deger(p, alan)
            mtime = datetime.fromtimestamp(p.stat().st_mtime, tz=UTC)
        except OSError:
            out.append(kayit)
            continue
        t = utc(ham, dilim)
        if t is None:
            out.append({**kayit, "ham": ham})
            continue
        fark_dk = (mtime - t).total_seconds() / 60.0
        if abs(fark_dk) <= tolerans_dk:
            durum = "UYUMLU"
        elif fark_dk < 0:
            durum = "GELECEK"
        else:
            durum = "ESKI_SATIR"
        out.append({**kayit, "durum": durum, "ham": ham, "utc": t.isoformat(timespec="seconds"),
                    "mtime_utc": mtime.isoformat(timespec="seconds"), "fark_dk": round(fark_dk, 1),
                    "fark_saat": round(fark_dk / 60.0, 2)})
    return out


def ozet_satiri(sonuc: list[dict]) -> str:
    """Gece özeti için tek satır: kaç defter uyumlu, hangisi şüpheli."""
    olculen = [r for r in sonuc if r["durum"] != "YOK"]
    supheli = [f"{r['dosya']}:{r['alan']} {r['durum']} ({r['fark_saat']:+.1f} sa)"
               for r in olculen if r["durum"] == "GELECEK"]
    # Tur-204: ESKI_SATIR (seyrek yazılan/yeniden yazılan defter) sözleşme ihlali DEĞİLDİR; şüpheliyle toplanınca her gece
    # aynı yanlış alarm yazılıyor, gerçek GELECEK damgası gürültüde kalıyordu.
    eski = [r["dosya"] for r in olculen if r["durum"] == "ESKI_SATIR"]
    bas = f"Zaman sözleşmesi: {len(olculen) - len(supheli)}/{len(olculen)} defterde ihlal yok"
    return (bas + (" — ŞÜPHELİ: " + "; ".join(supheli) if supheli else "")
            + (f" — son satırı yazımından eski (bilgi): {', '.join(eski)}" if eski else ""))


def main() -> int:
    print("Zaman sözleşmesi (dosya · alan → dilim):")
    for (dosya, alan), dilim in SOZLESME.items():
        print(f"  {dosya:28s} {alan:28s} {dilim}")
    print()
    sonuc = denetle()
    for r in sonuc:
        if r["durum"] == "YOK":
            print(f"  {r['dosya']:28s} {r['alan']:12s} YOK")
            continue
        print(f"  {r['dosya']:28s} {r['alan']:12s} {r['dilim']:6s} son={r.get('ham')} → {r.get('utc')} · "
              f"yazım {r.get('mtime_utc')} · fark {r.get('fark_dk')} dk · {r['durum']}")
    print(ozet_satiri(sonuc))
    return 0


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    raise SystemExit(main())
