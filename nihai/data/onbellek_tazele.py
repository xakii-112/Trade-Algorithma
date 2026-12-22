"""Önbellek-yalnız okuyan panellerin veri önbelleklerini TAZELE (Tur-124, BULGU-124-2).

Rejim paneli (CBOE vade yapısı), makro paneli (FRED), faktör ayrıştırması (Ken French) ve dağılım paneli (SPY
sepeti) uç içinde AĞA ÇIKMAZ — önbelleği okur (BULGU-59-8: bir HTTP isteğinin içinde saniyelik ağ çağrısı
ödenmez). Doldurmak "ayrı adım" olarak belgelenmişti ama o adımı koşturan hiçbir şey yoktu: 2026-11-20'de CBOE
önbelleği 66 gün, SPY sepeti 65 gün, faktör serisi ~113 gün bayattı ve paneller bunu yalnız `bayat_gun` ile
söylüyordu. Bu modül o adımı TEK komuta indirir; gece görevi (`forward-harness.ps1`) haftalık koşturur.

Her kaynak kendi yaş eşiğiyle yalnız BAYATSA indirir (zaten tazeyse ağ isteği yok). Bir kaynağın hatası
ötekileri durdurmaz (fail-soft); sonuç `data/onbellek_tazeleme.json`a yazılır (kaynak başına durum, süre, son
veri tarihi). `--en-az-gun N`: son BAŞARILI koşudan bu yana N günden az geçtiyse hiçbir şey yapmaz.

Dolt `volatility_history` (dağılım panelinin IV geçmişi, ~230 MB, `data/` OneDrive'a senkronlanır) VARSAYILAN
DIŞIDIR: haftalık 230 MB'lık yeniden yükleme bir operatör kararıdır → `--dolt` ile açılır.

    python -m nihai.data.onbellek_tazele                 # bayat olanları tazele, durumu bas
    python -m nihai.data.onbellek_tazele --en-az-gun 6   # gece görevi biçimi (haftalık)
    python -m nihai.data.onbellek_tazele --dolt          # + Dolt IV geçmişi (~230 MB)
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nihai.config import DATA_DIR

DURUM_DOSYASI = DATA_DIR / "onbellek_tazeleme.json"


def _son_tarih(df: Any) -> str | None:
    try:
        return str(df.index[-1])[:10] if df is not None and len(df) else None
    except Exception:  # noqa: BLE001
        return None


# Tur-132 (BULGU-132-Y23, Gemini 5. denetim): dört sarmalayıcı FAIL-SOFT yükleyici çağırır (ağ hatasında istisna değil
# boş DataFrame/None döner) ama yalnız `_makro` "ok" üretiyordu; `tazele` `{"ok": True, **bilgi}` yazdığı için 5/5 kaynak
# başarısızken 4'ü ok=True, `son_basarili` güncel, CLI çıkış 0 → `--en-az-gun 6` 6 gün tazelemeyi ATLIYORDU. Her
# sarmalayıcı başarıyı İÇERİKTEN söyler (veri yoksa ok=False).
#
# Tur-203 (BULGU-203-9): "veri döndü" de yetmez — ağ yokken yükleyiciler BAYAT önbelleği döndürür ve tazeleme başarılı
# sayılıp 6 gün ertelenirdi. Başarı, dosyanın kaynağın kendi yaş eşiğinden TAZE olmasıdır (dosya yoksa hüküm yok).
def _taze(yol: Path, en_cok_gun: float) -> bool:
    try:
        return (time.time() - yol.stat().st_mtime) / 86400.0 < en_cok_gun
    except OSError:
        return True


def _cboe() -> dict:
    from nihai.data import cboe_data
    ts = cboe_data.term_structure(fetch=True)
    n = int(len(ts)) if ts is not None else 0
    return {"son_veri": _son_tarih(ts), "n": n,
            "ok": n > 0 and _taze(cboe_data.CBOE_CACHE_DIR / "VIX.csv", max(1, cboe_data.CACHE_MAX_AGE_DAYS))}


def _makro() -> dict:
    from nihai.data import fred_data, macro_regime
    d = macro_regime.summary(fetch=True)
    dosyalar = [p for s in macro_regime.PUBLICATION_LAG if (p := Path(fred_data.CACHE_DIR) / f"{s}.csv").exists()]
    bayat = [p.stem for p in dosyalar if not _taze(p, fred_data.MAX_AGE_DAYS)]
    tazelendi = not dosyalar or len(bayat) < len(dosyalar)      # en az bir seri indirildi/taze = ağ vardı
    return {"son_veri": (d or {}).get("tarih") or (d or {}).get("as_of"),
            "ok": bool((d or {}).get("ok")) and tazelendi, "bayat_seri": bayat,
            "eksik": (d or {}).get("eksik")}


def _faktor() -> dict:
    from nihai.data import factors
    d = factors.french_factors("ff5_daily", with_momentum=True)
    n = int(len(d)) if d is not None else 0
    return {"son_veri": _son_tarih(d), "n": n,
            "ok": n > 0 and _taze(Path(factors.CACHE_DIR) / "ff5_daily.csv", factors.MAX_AGE_DAYS)}


def _etf_sepet() -> dict:
    from nihai.data import etf_holdings
    d = etf_holdings.holdings("SPY", fetch=True)
    n = int(len(d)) if d is not None else 0
    ek = getattr(d, "attrs", {}) or {}
    return {"son_veri": ek.get("as_of"), "n": n, "ok": n > 0 and ek.get("kaynak") != "bayat_onbellek"}


def _dolt() -> dict:
    from nihai.data import dolt_options
    yol = dolt_options.bulk_csv("volatility_history")
    return {"dosya": str(yol) if yol else None, "ok": yol is not None}


KAYNAKLAR: dict[str, Callable[[], dict]] = {"cboe": _cboe, "makro": _makro, "faktor": _faktor,
                                             "etf_sepet": _etf_sepet}
ISTEGE_BAGLI: dict[str, Callable[[], dict]] = {"dolt": _dolt}


def durum_oku(yol: Path = DURUM_DOSYASI) -> dict:
    try:
        return json.loads(yol.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — yok/bozuk dosya = hiç koşulmamış
        return {}


def tazele(kaynaklar: dict[str, Callable[[], dict]] | None = None, *, en_az_gun: float = 0.0,
           simdi: datetime | None = None, yol: Path = DURUM_DOSYASI) -> dict:
    """Kaynakları sırayla tazeler; her biri fail-soft. Döner ve diske yazar: {'son_kosu','atlandi',..,'kaynaklar'}.

    `en_az_gun` > 0 ise son BAŞARILI koşu (en az bir kaynak ok) o kadar yeniyse ATLAR ve diske dokunmaz."""
    an = simdi or datetime.now(UTC)
    eski = durum_oku(yol)
    if en_az_gun > 0 and eski.get("son_basarili"):
        try:
            gecen = (an - datetime.fromisoformat(eski["son_basarili"])).total_seconds() / 86400.0
        except (TypeError, ValueError):
            gecen = float("inf")
        if gecen < en_az_gun:
            return {**eski, "atlandi": True, "atlama_nedeni": f"son başarılı koşu {gecen:.1f} gün önce (< {en_az_gun})"}
    sonuc: dict[str, Any] = {}
    for ad, fn in (kaynaklar if kaynaklar is not None else KAYNAKLAR).items():
        t0 = time.perf_counter()
        try:
            bilgi = fn() or {}
            sonuc[ad] = {"ok": True, **bilgi, "sure_sn": round(time.perf_counter() - t0, 2)}
        except Exception as e:  # noqa: BLE001 — bir kaynağın hatası ötekileri durdurmaz
            sonuc[ad] = {"ok": False, "hata": f"{type(e).__name__}: {e}"[:300],
                         "sure_sn": round(time.perf_counter() - t0, 2)}
    herhangi = any(v.get("ok") for v in sonuc.values())
    kayit = {"son_kosu": an.isoformat(), "son_basarili": an.isoformat() if herhangi else eski.get("son_basarili"),
             "atlandi": False, "kaynaklar": sonuc}
    try:
        from nihai.atomic_io import atomic_write_text
        atomic_write_text(yol, json.dumps(kayit, ensure_ascii=False, indent=1, default=str))
    except Exception:  # noqa: BLE001 — durum dosyası yazılamazsa tazeleme yine yapılmıştır
        pass
    return kayit


def _cli() -> int:  # pragma: no cover - operatör aracı
    import argparse

    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    ap = argparse.ArgumentParser(description="Önbellek-yalnız panellerin veri önbelleklerini tazele (Tur-124)")
    ap.add_argument("--en-az-gun", type=float, default=0.0, help="son başarılı koşudan bu yana en az N gün")
    ap.add_argument("--dolt", action="store_true", help="Dolt volatility_history toplu CSV'sini de indir (~230 MB)")
    a = ap.parse_args()
    kaynaklar = dict(KAYNAKLAR)
    if a.dolt:
        kaynaklar.update(ISTEGE_BAGLI)
    d = tazele(kaynaklar, en_az_gun=a.en_az_gun)
    if d.get("atlandi"):
        print(f"[onbellek_tazele] ATLANDI — {d.get('atlama_nedeni')}")
        return 0
    for ad, v in d["kaynaklar"].items():
        durum = "OK " if v.get("ok") else "HATA"
        ek = v.get("son_veri") or v.get("hata") or ""
        print(f"[onbellek_tazele] {ad:10s} {durum} {v.get('sure_sn', 0):6.2f} sn  {ek}")
    return 0 if any(v.get("ok") for v in d["kaynaklar"].values()) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())
