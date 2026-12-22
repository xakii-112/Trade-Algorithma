"""api_3b.py — QUANT ve HESAPLAMA modellerinin 3B (üç boyutlu) yüzü (Tur-189).

Panonun "Quant Modelleri" sekmesi modelleri 2B grafikle gösterir: bir eğri ailesi, bir ısı haritası, bir yelpaze.
Bir eğri AİLESİ aslında bir YÜZEYİN kesitleridir — Black-Scholes fiyatı spot'a göre bir eğridir ama vadeye göre de
değişir; rejim olasılığı bir şerittir ama her durum için ayrı bir şerit vardır; korelasyon matrisi bir ısı haritasıdır
ama ZAMANLA değişir. Bu modül o eksik ekseni geri koyar ve modeli 3B bir SAHNE olarak döndürür.

ÜÇ İLKE (api_quant ile aynı anayasa):
  1. YENİ MATEMATİK YOK. Her sahne ya mevcut bir 2B ucun çıktısından (`quant_smile`, `quant_regime`,
     `quant_portfolio`) ya da o ucun çağırdığı fonksiyonun bir ızgara üzerinde taranmasından kurulur. 2B grafikle
     aynı sayılar olduğu `tests/test_tur189_uc_boyut.py` PARİTE testleriyle kilitlidir (ör. opsiyon yüzeyinin son
     satırı = `/api/quant/options` fiyat eğrisi; Kelly yüzeyinin p=0,55 kesiti = `/api/quant/kelly` büyüme eğrisi).
  2. KARAR-DIŞI. Hiçbir uç sinyal/eşik/META_GATE/execution'a bağlanmaz; boyutlama yüzeyi bile canlı portföye değil
     bellek-içi boş bir ÖRNEK kasaya sorar.
  3. FAIL-SOFT. Veri yoksa `{"ok": false, "reason": ...}`; ölçülemeyen hücre `null`dır (çizilmez, sıfırla doldurulmaz).

SAHNE ŞEMASI `nihai.3b/1` (çizici `pano_3b.js` ve dışa aktarıcılar bu sözleşmeyi okur; `sahne_dogrula` denetler):
  tur        "yuzey" (ızgara yüzeyi) | "cubuk" (ızgara üstünde 3B çubuk) | "cizgi" (3B çizgiler/şelale) | "nokta"
  eksen      {"x"|"y"|"z": {"ad", "birim", "etiketler"?: [...]}} — etiketler kategorik eksenin (tarih, sembol) adlarıdır
  x, y       yuzey/cubuk için ızgara koordinatları (sayı); cizgi/nokta için isteğe bağlı eksen değerleri
  haller     [{"ad", "z": [[...]] (len(y) satır × len(x) sütun), "not"?, "ek_cizgiler"?: [...]}]  (yuzey/cubuk)
             [{"ad", "cizgiler": [{"ad", "x", "y", "z"}], ...}]                                     (cizgi)
             [{"ad", "noktalar": {"x", "y", "z", "etiket"?}}]                                        (nokta)
  hal_kipi   "secim" (haller farklı büyüklükler: düğmeyle seçilir) | "zaman" (aynı büyüklüğün anları: oynatılır)
  z_olcek    "hal" (her hal kendi aralığı) | "ortak" (tüm haller aynı aralık — zaman kipinde karşılaştırılabilirlik)
  z_aralik   isteğe bağlı sabit [alt, üst]; dışındaki değer KIRPILIR (renk uçta kalır, not düşülür); hal düzeyinde de
             verilebilir (`_gorunum_kirpmasi`: birkaç patlamış hücre ölçeği ezmesin) ve sahne düzeyini ezer
  renk       "sirali" | "iki_yonlu" (sıfır merkezli); bir hal kendi `renk`iyle ezebilir (tek işaretli büyüklük)
  ek_cizgiler sahne düzeyinde de olabilir: 2B grafiğin kendisi (ör. MC yelpazesi) zemine/yüzeye ÇİZGİ olarak düşer
  isaretler  [{"x", "y", "z"?, "etiket"}] — z yoksa dikey referans çizgisi; hal düzeyinde de olabilir (Tur-203: taramada
             kareden kareye değişen işaret kendi karesinde durur)
  karsilastirilabilir  (Tur-190) haller AYNI büyüklüğü AYNI birimde taşır → hal FARKI (A − B) alınabilir
  tarama / fark        (Tur-190) parametre taraması ya da fark sahnesinin kaynağı (yalnız bilgi)
  Tur-194 (geriye uyumlu eklemeler): çizgi `renk` "#rrggbb" (açık renk; yoksa çizici paletten seçer) · çizgi
             sahnesinde hal düzeyinde `noktalar` (çizgilerin ÜSTÜNE nokta katmanı, ör. VaR ihlalleri; isteğe bağlı
             `renk`) · hal `lejant` [{"ad", "renk"}] (açık renkli çizgilerin aile lejantı)

DIŞA AKTARMA: aynı sahne `/api/3b/disa_aktar?bicim=obj|ply|glb|stl|csv|json|html` ile 3B model dosyası (OBJ/PLY
köşe renkli; GLB = glTF 2.0, Windows 3B Görüntüleyici/Blender/tarayıcı; STL = KATILAŞTIRILMIŞ, 3B yazıcıya hazır mm),
tablo ya da ÇEVRİMDIŞI açılan tek dosyalık HTML olur. Tur-190: `tarama=<param>&degerler=a,b,…` bir parametrenin
değerlerini zaman kipinde hal yapar (oynatınca model parametreyle bükülür), `fark=i,j` iki halin A − B'sini çizer;
ikisi de dışa aktarmaya AYNEN geçer. Tur-194: `bicim=stl&hal=-1` zaman kipindeki/karşılaştırılabilir sahnenin TÜM
karelerini ortak ölçekle tek baskı plakasına dizer (kare dizisi). CLI: `python -m nihai.web.api_3b --liste` ·
`python -m nihai.web.api_3b --model opsiyon_yuzeyi --bicim html --cikti yuzey.html`.

YENİ MODEL EKLEMEK: `_model(...)` dekoratörüyle bir kurucu yaz (girdi: doğrulanmış parametre sözlüğü, çıktı: sahne);
katalog, pano seçicisi, dışa aktarma ve şema denetimi kendiliğinden gelir. Kurucu mevcut bir 2B ucun ya da onun
çağırdığı fonksiyonun çıktısını kullanmalı ve bir parite testiyle o 2B grafiğe bağlanmalıdır.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from loguru import logger

router = APIRouter()

SEMA = "nihai.3b/1"
TURLER = ("yuzey", "cubuk", "cizgi", "nokta")
BICIMLER = ("json", "obj", "ply", "glb", "stl", "csv", "html")
ARALIKLAR = ("1d", "1h", "15m", "5m")
_JS_YOLU = Path(__file__).with_name("pano_3b.js")

# Renk durakları — `pano_3b.js` AYNI durakları kullanır (test iki listeyi karşılaştırır). Sıralı: viridis benzeri
# (koyu zeminde okunur, renk körlüğüne dayanıklı); iki yönlü: mavi ← gri → kırmızı, sıfır ortada.
RENK_DURAKLARI: dict[str, tuple[str, ...]] = {
    "sirali": ("#440154", "#414487", "#2a788e", "#22a884", "#7ad151", "#fde725"),
    "iki_yonlu": ("#1d4ed8", "#60a5fa", "#cbd5e1", "#f87171", "#b91c1c"),
}

# Kimliksiz GET'ler canlı döngüyle AYNI süreçte koşar (Tur-132 dersi): eşzamanlı 3B hesap sayısı ve ızgara boyutu
# sınırlıdır; aynı istek 2 dk içinde tekrarlanırsa (ör. önce çiz, sonra OBJ indir) önbellekten döner.
_ESZAMANLI = threading.BoundedSemaphore(2)
_ONBELLEK: dict[str, tuple[float, dict]] = {}
_ONBELLEK_KILIDI = threading.Lock()
_ONBELLEK_SN = 120.0
_ONBELLEK_TAVAN = 32
_IZGARA_TAVAN = 40_000          # yüzey hücresi × hal sayısı üst sınırı (şema denetimi)
_RENK_RE = re.compile(r"#[0-9a-fA-F]{6}")
_LEJANT_TAVAN = 12


def _hex_rgb(h: str) -> tuple[int, int, int]:
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)


# ---------------------------------------------------------------------------
# Ortak yardımcılar (api_quant'ınkiler yeniden kullanılır — iki ayrı bar okuyucu yazılmaz)
# ---------------------------------------------------------------------------
def _aq():
    from nihai.web import api_quant
    return api_quant


def _f(v: Any, nd: int = 6) -> float | None:
    return _aq()._f(v, nd)


def _fail(reason: str, **extra: Any) -> dict:
    return {"ok": False, "reason": reason, **extra}


def _sayi(v: Any) -> float:
    """None/geçersiz → NaN (0,0 GEÇERLİ bir değerdir; `v or nan` deseni onu yutardı)."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def _liste(a: Any, nd: int = 6) -> list[float | None]:
    return [_f(v, nd) for v in np.asarray(a, dtype=float).ravel()]


def _izgara(z: Any, nd: int = 6) -> list[list[float | None]]:
    """2B dizi → satır listesi (satır = y, sütun = x); NaN/inf → null."""
    arr = np.asarray(z, dtype=float)
    return [[_f(v, nd) for v in satir] for satir in arr]


def _seyrek_indeks(n: int, en_cok: int, bas: int = 0) -> np.ndarray:
    """[bas, n) aralığından en çok `en_cok` eşit aralıklı indeks; SON indeks (bugün) her zaman dahildir."""
    bas = max(0, int(bas))
    if n - bas <= 0:
        return np.zeros(0, dtype=int)
    if n - bas <= en_cok:
        return np.arange(bas, n)
    return np.unique(np.round(np.linspace(bas, n - 1, en_cok)).astype(int))


def _tarih_etiketi(d: str, interval: str) -> str:
    return str(d)[:10] if interval.endswith("d") else str(d)[:16]


def _sahne(model: str, tur: str, eksen: dict, haller: list[dict], **ek: Any) -> dict:
    meta = _MODELLER[model]
    s: dict[str, Any] = {
        "ok": True, "sema": SEMA, "model": model, "baslik": meta["baslik"], "grup": meta["grup"],
        "tur": tur, "eksen": eksen, "haller": haller, "hal_kipi": "secim", "z_olcek": "hal", "renk": "sirali",
        "uc": meta.get("uc"), "kaynak": list(meta.get("kaynak") or []), "notlar": [], "isaretler": [],
    }
    s.update(ek)
    return s


def _oto_renk(z: Any) -> str:
    """Hal düzeyi renk ölçeği: değerler sıfırın İKİ yanına düşüyorsa sıfır merkezli, değilse sıralı. Tek işaretli bir
    büyüklüğü (opsiyon fiyatı, gamma) sıfır merkezli ölçekle çizmek kutunun yarısını boş bırakır."""
    a = np.asarray(z, dtype=float)
    a = a[np.isfinite(a)]
    if not a.size:
        return "sirali"
    # Ölçeğe göre tolerans: derin OTM kısa vadeli BS fiyatı −1e-12 gibi kayan nokta gürültüsü üretir (ölçüldü);
    # onu "işaret değiştiriyor" saymak fiyat yüzeyini sıfır merkezli ölçeğe itip kutunun yarısını boşaltıyordu.
    tol = 1e-6 * float(np.max(np.abs(a)))
    return "iki_yonlu" if float(a.min()) < -tol and float(a.max()) > tol else "sirali"


def _gorunum_kirpmasi(z: Any, yuzdelik: float = 97.0, pay: float = 1.25) -> dict | None:
    """Uç değerler yüzeyi DÜZLEŞTİRİYORSA (birkaç patlamış hücre renk/yükseklik ölçeğini ezer) görüntü aralığı.

    Veri DEĞİŞMEZ: hal `z_aralik` alır, çizici kırpılan hücreyi uçta çizer, ipucu ham değeri gösterir; kırpma
    sahnenin notlarında sayısıyla beyan edilir (ölçüm yokluğu/uç değer gizlenmez)."""
    a = np.array([v for r in z for v in r if v is not None], dtype=float)
    if a.size < 10:
        return None
    ust = float(np.percentile(a, yuzdelik)) * pay
    en_buyuk = float(a.max())
    if not (math.isfinite(ust) and en_buyuk > ust):
        return None
    return {"aralik": [round(float(a.min()), 6), round(ust, 6)], "n": int(np.sum(a > ust)), "en_buyuk": en_buyuk}


def _eksen(ad: str, birim: str = "", etiketler: list[str] | None = None) -> dict:
    e: dict[str, Any] = {"ad": ad, "birim": birim}
    if etiketler is not None:
        e["etiketler"] = [str(x) for x in etiketler]
    return e


# ---------------------------------------------------------------------------
# Model kaydı
# ---------------------------------------------------------------------------
_MODELLER: dict[str, dict[str, Any]] = {}

# Ortak girdiler (pano "Ortak Girdiler" satırı) — `veri` alanı hangilerinin gösterileceğini söyler.
_ORTAK = {
    "saf": (),                                   # ağ/veri yok: yalnız modelin kendi parametreleri
    "bar": ("symbol", "interval", "lookback"),
    "panel": ("semboller", "interval", "lookback"),
    "zincir": ("symbol",),
    "fred": (),                                  # Tur-190: girdi yok ama FRED önbelleği/ağı ister (saf DEĞİL)
    "gunluk": ("symbol", "lookback"),            # Tur-194: yalnız günlük barla tanımlı model (aralık seçilmez)
}
_LOOKBACK_TAVAN = 1500


def _model(*, id: str, baslik: str, grup: str, tur: str, veri: str, uc: str | None, soru: str,
           anlatim: str, oku: str, kaynak: list[str], parametreler: list[dict] | None = None,
           varsayilan_lookback: int = 500, lookback_tavan: int = _LOOKBACK_TAVAN, kart: str | None = None) -> Callable:
    """`kart` (Tur-194): 2B grafiği BAŞKA bir kartın içinde duran model (VaR geri testi risk kartındadır) — Quant
    Modelleri köprüsü düğmeyi o kartın ucuna koyar. `lookback_tavan`: uzun geçmiş isteyen model (geri test ~10 yıl)."""
    def kaydet(fn: Callable[[dict], dict]) -> Callable[[dict], dict]:
        if id in _MODELLER:
            raise ValueError(f"3B model kimliği iki kez kaydedildi: {id}")
        if (grup not in ("quant", "hesap") or tur not in TURLER or veri not in _ORTAK
                or not 60 <= varsayilan_lookback <= lookback_tavan):
            raise ValueError(f"3B model tanımı geçersiz: {id}")
        _MODELLER[id] = {"id": id, "baslik": baslik, "grup": grup, "tur": tur, "veri": veri, "uc": uc,
                         "soru": soru, "anlatim": anlatim, "oku": oku, "kaynak": kaynak,
                         "parametreler": parametreler or [], "ortak": list(_ORTAK[veri]),
                         "varsayilan_lookback": int(varsayilan_lookback), "lookback_tavan": int(lookback_tavan),
                         "kart": kart, "kur": fn}
        return fn
    return kaydet


def _p(ad: str, etiket: str, varsayilan: float | str, *, en_az: float | None = None, en_cok: float | None = None,
       adim: float | None = None, secenekler: list[list[str]] | None = None, tip: str = "sayi") -> dict:
    return {"ad": ad, "etiket": etiket, "varsayilan": varsayilan, "en_az": en_az, "en_cok": en_cok,
            "adim": adim, "secenekler": secenekler, "tip": "secim" if secenekler else tip}


def katalog() -> list[dict]:
    """Kurucu fonksiyonu dışarıda bırakılmış model dizini (pano seçicisi ve CLI `--liste` bunu okur)."""
    return [{k: v for k, v in m.items() if k != "kur"} for m in _MODELLER.values()]


# ---------------------------------------------------------------------------
# Parametre doğrulama — her istek parametresi katalogdaki tanıma göre tiplenir ve sınırlanır
# ---------------------------------------------------------------------------
def parametreleri_coz(model: str, ham: dict[str, Any]) -> tuple[dict | None, str | None]:
    meta = _MODELLER.get(model)
    if meta is None:
        return None, f"Bilinmeyen 3B model: {str(model)[:40]}"
    from nihai.execution.watchlist import _SEMBOL_RE
    g: dict[str, Any] = {}
    if "symbol" in meta["ortak"]:
        sym = str(ham.get("symbol") or "SPY").upper().strip()
        if not _SEMBOL_RE.fullmatch(sym):
            return None, "Geçersiz sembol (A-Z, 0-9, . ^ - ; en çok 15 karakter)."
        g["symbol"] = sym
    if "semboller" in meta["ortak"]:
        raw = str(ham.get("semboller") or "")
        if len(raw) > 200:
            return None, "Sembol listesi çok uzun."
        g["semboller"] = raw            # tek tek doğrulama `_symbol_panel`de (Tur-135 XSS kapısı)
    if "interval" in meta["ortak"]:
        iv = str(ham.get("interval") or "1d")
        if iv not in ARALIKLAR:
            return None, f"Bar aralığı {', '.join(ARALIKLAR)} olmalı."
        g["interval"] = iv
    if "lookback" in meta["ortak"]:
        try:
            lb = int(float(ham.get("lookback") or meta["varsayilan_lookback"]))
        except (TypeError, ValueError, OverflowError):
            return None, "lookback tam sayı olmalı."
        g["lookback"] = max(60, min(lb, int(meta["lookback_tavan"])))
    for p in meta["parametreler"]:
        v = ham.get(p["ad"])
        if v is None or v == "":
            v = p["varsayilan"]
        if p["tip"] == "secim":
            izinli = [s[0] for s in p["secenekler"]]
            if str(v) not in izinli:
                return None, f"{p['etiket']}: {', '.join(izinli)} olmalı."
            g[p["ad"]] = str(v)
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            return None, f"{p['etiket']} sayı olmalı."
        if not math.isfinite(x):
            return None, f"{p['etiket']} sonlu olmalı."
        if (p["en_az"] is not None and x < p["en_az"]) or (p["en_cok"] is not None and x > p["en_cok"]):
            return None, f"{p['etiket']} {p['en_az']}–{p['en_cok']} aralığında olmalı."
        g[p["ad"]] = int(x) if p["tip"] == "tam" else x
    return g, None


# ---------------------------------------------------------------------------
# Şema denetimi — bozuk sahne panoya/dosyaya hiç gönderilmez
# ---------------------------------------------------------------------------
def _sonlu_veya_none(v: Any) -> bool:
    return v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v))


def _sayi_listesi(a: Any, en_az: int = 1) -> bool:
    return isinstance(a, list) and len(a) >= en_az and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in a)


def _renk_dogru(r: Any) -> bool:
    return r is None or (isinstance(r, str) and _RENK_RE.fullmatch(r) is not None)


def _cizgi_dogru(c: Any, en_az: int = 2) -> bool:
    if not isinstance(c, dict):
        return False
    xs, ys, zs = c.get("x"), c.get("y"), c.get("z")
    if not (isinstance(xs, list) and isinstance(ys, list) and isinstance(zs, list)):
        return False
    return (len(xs) == len(ys) == len(zs) >= en_az and _renk_dogru(c.get("renk"))
            and all(_sonlu_veya_none(v) for v in xs + ys + zs))


def _noktalar_dogru(nk: Any) -> bool:
    """Nokta katmanı: x/y/z eşit uzunlukta (≥ 1), isteğe bağlı aynı uzunlukta `etiket` ve `renk` "#rrggbb"."""
    if not (isinstance(nk, dict) and _cizgi_dogru(nk, en_az=1)):
        return False
    et = nk.get("etiket")
    return et is None or (isinstance(et, list) and len(et) == len(nk["x"]) and all(isinstance(t, str) for t in et))


def _isaret_dogru(m: Any) -> bool:
    return (isinstance(m, dict) and m.get("x") is not None and m.get("y") is not None
            and all(_sonlu_veya_none(m.get(a)) for a in "xyz"))


def _lejant_dogru(lj: Any) -> bool:
    return isinstance(lj, list) and len(lj) <= _LEJANT_TAVAN and all(
        isinstance(e, dict) and isinstance(e.get("ad"), str) and e["ad"].strip() and e.get("renk") is not None
        and _renk_dogru(e.get("renk")) for e in lj)


def sahne_dogrula(s: Any) -> list[str]:
    """Şema `nihai.3b/1` ihlallerini döndür (boş liste = geçerli)."""
    if not isinstance(s, dict):
        return ["sahne sözlük değil"]
    h: list[str] = []
    if s.get("sema") != SEMA:
        h.append("sema alanı yok/yanlış")
    tur = s.get("tur")
    if tur not in TURLER:
        h.append(f"tur geçersiz: {tur!r}")
    eksen = s.get("eksen")
    if not isinstance(eksen, dict) or any(not isinstance(eksen.get(a), dict) or not eksen[a].get("ad")
                                          for a in "xyz"):
        h.append("eksen x/y/z adı eksik")
    if s.get("hal_kipi") not in ("secim", "zaman"):
        h.append("hal_kipi secim|zaman olmalı")
    if s.get("z_olcek") not in ("hal", "ortak"):
        h.append("z_olcek hal|ortak olmalı")
    if s.get("renk") not in RENK_DURAKLARI:
        h.append("renk sirali|iki_yonlu olmalı")
    za = s.get("z_aralik")
    if za is not None and not (_sayi_listesi(za, 2) and len(za) == 2 and za[0] < za[1]):
        h.append("z_aralik [alt, üst] olmalı")
    if not isinstance(s.get("karsilastirilabilir", False), bool):
        h.append("karsilastirilabilir bool olmalı")
    haller = s.get("haller")
    if not isinstance(haller, list) or not haller:
        return h + ["haller boş"]
    if tur in ("yuzey", "cubuk"):
        xs, ys = s.get("x"), s.get("y")
        if not (isinstance(xs, list) and isinstance(ys, list) and _sayi_listesi(xs) and _sayi_listesi(ys)):
            return h + ["x/y ızgara koordinatları sayı listesi olmalı"]
        if tur == "yuzey" and (len(xs) < 2 or len(ys) < 2):
            h.append("yüzey en az 2×2 ızgara ister")
        if len(xs) * len(ys) * len(haller) > _IZGARA_TAVAN:
            h.append("ızgara çok büyük")
        for a, n in (("x", len(xs)), ("y", len(ys))):
            et = (eksen or {}).get(a, {}).get("etiketler") if isinstance(eksen, dict) else None
            if et is not None and len(et) != n:
                h.append(f"{a} etiket sayısı ızgarayla uyuşmuyor")
        for i, hal in enumerate(haller):
            z = hal.get("z") if isinstance(hal, dict) else None
            if not (isinstance(z, list) and len(z) == len(ys)
                    and all(isinstance(r, list) and len(r) == len(xs) for r in z)):
                h.append(f"hal {i}: z {len(ys)}×{len(xs)} olmalı")
                continue
            duz = [v for r in z for v in r]
            if not all(_sonlu_veya_none(v) for v in duz):
                h.append(f"hal {i}: z sonlu sayı ya da null olmalı")
            elif not any(v is not None for v in duz):
                h.append(f"hal {i}: hiç ölçülmüş hücre yok")
    elif tur == "cizgi":
        for i, hal in enumerate(haller):
            cz = hal.get("cizgiler") if isinstance(hal, dict) else None
            if not (isinstance(cz, list) and cz and all(_cizgi_dogru(c) for c in cz)):
                h.append(f"hal {i}: cizgiler geçersiz")
            elif hal.get("noktalar") is not None and not _noktalar_dogru(hal["noktalar"]):
                h.append(f"hal {i}: nokta katmanı geçersiz")      # Tur-194: çizgilerin üstündeki noktalar
    elif tur == "nokta":
        for i, hal in enumerate(haller):
            nk = hal.get("noktalar") if isinstance(hal, dict) else None
            if not (isinstance(nk, dict) and _cizgi_dogru(nk) and _noktalar_dogru(nk)):
                h.append(f"hal {i}: noktalar geçersiz")
    for i, hal in enumerate(haller):
        if not isinstance(hal, dict) or not str(hal.get("ad") or "").strip():
            h.append(f"hal {i}: ad eksik")
        elif hal.get("renk") is not None and hal["renk"] not in RENK_DURAKLARI:
            h.append(f"hal {i}: renk sirali|iki_yonlu olmalı")
        elif hal.get("z_aralik") is not None and not (_sayi_listesi(hal["z_aralik"], 2) and len(hal["z_aralik"]) == 2
                                                       and hal["z_aralik"][0] < hal["z_aralik"][1]):
            h.append(f"hal {i}: z_aralik [alt, üst] olmalı")
        elif hal.get("ek_cizgiler") is not None and not all(_cizgi_dogru(c) for c in hal["ek_cizgiler"]):
            h.append(f"hal {i}: ek_cizgiler geçersiz")
        elif not all(_isaret_dogru(m) for m in hal.get("isaretler") or []):
            h.append(f"hal {i}: isaretler geçersiz")
        elif hal.get("lejant") is not None and not _lejant_dogru(hal["lejant"]):
            h.append(f"hal {i}: lejant [{{ad, renk}}] olmalı")
    if s.get("ek_cizgiler") is not None and not all(_cizgi_dogru(c) for c in s["ek_cizgiler"]):
        h.append("ek_cizgiler geçersiz")
    if not all(_isaret_dogru(m) for m in s.get("isaretler") or []):
        h.append("isaretler geçersiz")
    return h


# ===========================================================================
# QUANT MODELLERİ
# ===========================================================================
_TUR_SECENEK = [["c", "Alım (call)"], ["p", "Satım (put)"]]


@_model(
    id="opsiyon_yuzeyi", baslik="Opsiyon Fiyat & Greek Yüzeyi (Black-Scholes)", grup="quant", tur="yuzey",
    veri="saf", uc="/api/quant/options",
    soru="Opsiyonun değeri ve duyarlılıkları spot VE vadeyle birlikte nasıl değişir?",
    anlatim="2B panel fiyatı ve her Greek'i tek bir vade için spot'a göre çizer. Burada aynı hesap 30 vadede "
            "tekrarlanır: her y kesiti, Quant Modelleri sekmesindeki eğrinin o vadedeki hâlidir. Vade kısaldıkça "
            "fiyat yüzeyi kırık ödeme çizgisine (zemindeki turuncu çizgi) yapışır, gamma ve theta kullanım fiyatında "
            "sivrilir — 'gamma riski vadeye yaklaştıkça patlar' cümlesinin GÖRÜNEN hâli.",
    oku="Haller farklı büyüklüklerdir (fiyat, delta, gamma…); her birinin kendi ölçeği vardır. Theta takvim günü "
        "başına, vega 1 puanlık IV değişimi başınadır (2B panelle aynı birim). Model sabit σ varsayar — gülümseme "
        "yoktur; gerçek piyasa yüzeyi için 'Örtük Oynaklık Yüzeyi' modeline bak.",
    kaynak=["quant_math.bs_price", "quant_math.bs_greeks", "options_math.bs_greeks_extended"],
    parametreler=[_p("s", "Spot (S)", 100.0, en_az=0.01, en_cok=1e6), _p("k", "Kullanım (K)", 100.0, en_az=0.01,
                                                                           en_cok=1e6),
                  _p("t", "En uzun vade (yıl)", 0.5, en_az=0.02, en_cok=5.0, adim=0.01),
                  _p("sigma", "Oynaklık σ", 0.25, en_az=0.01, en_cok=3.0, adim=0.01),
                  _p("r", "Faiz r", 0.04, en_az=-0.2, en_cok=0.5, adim=0.005),
                  _p("tur", "Tür", "c", secenekler=_TUR_SECENEK)],
)
def _kur_opsiyon(g: dict) -> dict:
    from nihai.ai import options_math as om
    from nihai.ai import quant_math as qm

    s, k, t, r, sg, kd = g["s"], g["k"], g["t"], g["r"], g["sigma"], g["tur"]
    # 2B ucun spot ızgarası (`quant_options`: 0,35K–1,65K, 121 nokta) iki adımda bir → son vade satırı o ucun
    # fiyat eğrisinin kendisidir (parite testi).
    spot = np.linspace(max(0.35 * k, 0.01), 1.65 * k, 121)[::2]
    vade = np.linspace(t / 30.0, t, 30)
    adlar = [("fiyat", "Fiyat", "$"), ("delta", "Delta", ""), ("gamma", "Gamma", "1/$"),
             ("theta", "Theta (takvim günü)", "$/gün"), ("vega", "Vega (1 puan IV)", "$/puan"),
             ("vanna", "Vanna", ""), ("volga", "Volga", ""), ("charm", "Charm", "")]
    Z = {a: np.full((vade.size, spot.size), np.nan) for a, _, _ in adlar}
    for j, tj in enumerate(vade):
        for i, sp in enumerate(spot):
            Z["fiyat"][j, i] = _sayi(qm.bs_price(float(sp), k, float(tj), r, sg, kd))
            gg = qm.bs_greeks(float(sp), k, float(tj), r, sg, kd) or {}
            Z["delta"][j, i] = _sayi(gg.get("delta"))
            Z["gamma"][j, i] = _sayi(gg.get("gamma"))
            Z["theta"][j, i] = _sayi(gg.get("theta")) / 365.0       # 2B uçla aynı birim
            Z["vega"][j, i] = _sayi(gg.get("vega")) / 100.0
            ge = om.bs_greeks_extended(float(sp), k, float(tj), r, sg, kd) or {}
            for a in ("vanna", "volga", "charm"):
                Z[a][j, i] = _sayi(ge.get(a))
    gun = vade * 365.0
    odeme = [max(float(x) - k, 0.0) if kd == "c" else max(k - float(x), 0.0) for x in spot]
    haller = []
    for a, ad, birim in adlar:
        hal: dict[str, Any] = {"ad": ad, "z": _izgara(Z[a], 6), "birim": birim, "renk": _oto_renk(Z[a])}
        if a == "fiyat":
            hal["ek_cizgiler"] = [{"ad": "vade sonu ödemesi (T→0, ön kenarda)", "x": _liste(spot, 4),
                                   "y": [_f(gun[0], 3)] * spot.size, "z": _liste(odeme, 4)}]
        haller.append(hal)
    return _sahne("opsiyon_yuzeyi", "yuzey",
                  {"x": _eksen("Spot", "$"), "y": _eksen("Vadeye kalan", "gün"), "z": _eksen("Değer")},
                  haller, x=_liste(spot, 4), y=_liste(gun, 3), renk="iki_yonlu",
                  isaretler=[{"x": _f(s, 4), "y": _f(t * 365.0, 3), "etiket": "bugün (S, T)"}],
                  girdiler={k_: g[k_] for k_ in ("s", "k", "t", "sigma", "r", "tur")},
                  notlar=["İşaret değiştiren hallerde (delta/put, theta, vanna, charm) renk ölçeği sıfır merkezlidir: "
                          "negatif bölge mavi, pozitif kırmızı; tek işaretli hallerde sıralı ölçek."])


@_model(
    id="iv_yuzeyi", baslik="Örtük & Yerel Oynaklık Yüzeyi (SVI → Dupire)", grup="quant", tur="yuzey",
    veri="zincir", uc="/api/quant/smile",
    soru="Piyasanın fiyatladığı oynaklık kullanım fiyatına VE vadeye göre nasıl bir yüzey çiziyor?",
    anlatim="2B gülümseme paneli tek vadenin örtük oynaklığını çizer; vade yapısı kartı yalnız ATM noktalarını. "
            "Bu model `/api/quant/smile` ucunun ZATEN hesapladığı Dupire bloğunu çizer: canlı zincirden 7–182 güne "
            "YAYILMIŞ en çok 6 vadeye (`vade_secimi=yayik`; 2B panel en yakın 6 vadeyi kullanır) ayrı ayrı SVI "
            "uydurulur, aynı log-moneyness ızgarasında örtük oynaklık yüzeyi ve ondan türetilen Dupire "
            "YEREL oynaklık yüzeyi kurulur. İki hal: piyasanın ortalama beklentisi (örtük) ↔ her (K, T) noktasındaki "
            "anlık oynaklık (yerel).",
    oku="Yerel vol örtük vol'den DAHA DİK olur (Dupire türevi eğimi büyütür); tanımsız hücreler (takvim/kelebek "
        "arbitrajı olan noktalar) boş bırakılır — sıfır değil ölçülemedi demektir. Zincir canlı sağlayıcıdan gelir: "
        "seans dışı/ağsız durumda model 'ölçülemedi' döner.",
    kaynak=["api_quant.quant_smile", "options_math.svi_fit", "options_math.dupire_local_vol_svi"],
)
def _kur_iv(g: dict) -> dict:
    sm = _aq().quant_smile(symbol=g["symbol"], expiry=None, r=0.04, term=True, vade_secimi="yayik")
    if not sm.get("ok"):
        return _fail(sm.get("reason") or "Gülümseme hesaplanamadı.", symbol=g["symbol"])
    dp = sm.get("dupire")
    if not dp or len(dp.get("t") or []) < 2:
        return _fail("Yüzey için en az 2 vadeye SVI uydurulabilmeli (zincir sığ ya da vade yapısı atlandı).",
                     symbol=g["symbol"])
    k = dp["k"]
    gun = [_f(float(t) * 365.0, 2) for t in dp["t"]]

    def yuzde(m):
        return [[None if v is None else _f(100.0 * v, 3) for v in satir] for satir in m]

    haller = [{"ad": "Örtük oynaklık (SVI)", "z": yuzde(dp["implied_vol"]), "birim": "%"},
              {"ad": "Yerel oynaklık (Dupire)", "z": yuzde(dp["local_vol"]), "birim": "%"}]
    notlar = []
    for hal in haller:
        kirp = _gorunum_kirpmasi(hal["z"])
        if kirp:
            hal["z_aralik"] = kirp["aralik"]
            notlar.append(f"{hal['ad']}: {kirp['n']} hücre görüntüde {kirp['aralik'][1]:.1f}%'te KIRPILDI (en büyük "
                          f"{kirp['en_buyuk']:.1f}%; kanat/kısa vade uç değeri). Değer korunur, ipucu "
                          "gerçek değeri gösterir.")
    return _sahne("iv_yuzeyi", "yuzey",
                  {"x": _eksen("log-moneyness ln(K/F)"), "y": _eksen("Vadeye kalan", "gün"),
                   "z": _eksen("Oynaklık", "%")},
                  haller, x=k, y=gun, karsilastirilabilir=True,
                  isaretler=[{"x": 0.0, "y": gun[0], "etiket": "ATM (K = F)"}],
                  girdiler={"symbol": g["symbol"]},
                  notlar=notlar + [f"{sm.get('symbol')} · dayanak {sm.get('underlying')} · {dp.get('n_slices')} vade dilimi · "
                          f"geçerli hücre oranı {dp.get('gecerli_oran')}",
                          f"Takvim ihlali {dp.get('n_calendar_ihlal')}, kelebek ihlali {dp.get('n_butterfly_ihlal')} "
                          "(örneklenmiş ızgarada; küresel arbitraj kanıtı değildir)."])


@_model(
    id="garch_haber", baslik="Oynaklık Haber-Etkisi Yüzeyi (GARCH · GJR · EGARCH)", grup="quant", tur="yuzey",
    veri="bar", uc="/api/quant/vol",
    soru="Dünkü şok ve dünkü oynaklık bugünkü oynaklığı nasıl belirliyor — kötü haber iyi haberden ağır mı?",
    anlatim="Üç koşullu oynaklık modeli sembolün getirilerine uydurulur (2B oynaklık paneliyle aynı fonksiyonlar). "
            "Sonra her modelin KENDİ yineleme denklemi bir ızgarada bir adım koşturulur: x = dünkü şok ε (örneklem "
            "σ'sı biriminde), y = dünkü koşullu oynaklık, z = bugünkü koşullu oynaklık. Engle-Ng'nin klasik 'haber "
            "etkisi eğrisi' bu yüzeyin tek bir y kesitidir.",
    oku="GARCH yüzeyi ε=0 etrafında SİMETRİKTİR (+%3 ile −%3 aynı tepkiyi üretir). GJR ve EGARCH'ta sol kanat "
        "(negatif şok) daha yüksekse kaldıraç etkisi vardır. y yönündeki eğim kalıcılıktır (β): dik eğim = oynaklık "
        "kendini besler. Uyum ÖRNEKLEM İÇİDİR; işaretli nokta bugünkü durumdur.",
    kaynak=["quant_math.garch11_fit", "quant_math.gjr_garch_fit", "quant_math.egarch_fit",
            "quant_math._garch11_sigma2_path", "quant_math._gjr_sigma2_path", "quant_math._egarch_logs2_path"],
)
def _kur_garch(g: dict) -> dict:
    from nihai.ai import quant_math as qm

    data = _aq()._ohlc(g["symbol"], g["interval"], g["lookback"])
    if data is None:
        return _fail(f"{g['symbol']} için bar verisi alınamadı.", symbol=g["symbol"])
    rets = qm.log_returns(data["close"])
    if rets.size < 100:
        return _fail(f"Yetersiz getiri ({rets.size}); GARCH uyumu için en az 100.", symbol=g["symbol"])
    ppy = _aq()._ppy(g["interval"])
    resid = rets - float(np.mean(rets))
    s = float(np.std(resid, ddof=1))
    if not (math.isfinite(s) and s > 0):
        return _fail("Getiri oynaklığı sıfır/tanımsız.", symbol=g["symbol"])
    eps = np.linspace(-4.0, 4.0, 41) * s
    sig0 = np.linspace(0.5, 2.5, 21) * s
    yil = math.sqrt(ppy) * 100.0

    def bir_adim(model: str, fit: dict, e: float, v0: float) -> float:
        if model == "garch":
            return float(qm._garch11_sigma2_path(fit["omega"], fit["alpha"], fit["beta"],
                                                 np.array([e * e, 0.0]), v0)[1])
        if model == "gjr":
            return float(qm._gjr_sigma2_path(fit["omega"], fit["alpha"], fit["gamma"], fit["beta"],
                                             np.array([e, 0.0]), v0)[1])
        return float(math.exp(qm._egarch_logs2_path(fit["omega"], fit["alpha"], fit["gamma"], fit["beta"],
                                                     np.array([e, 0.0]), math.log(v0))[1]))

    haller, notlar = [], []
    uyumlar = (("garch", "GARCH(1,1) — simetrik", qm.garch11_fit), ("gjr", "GJR-GARCH — eşik asimetrisi", qm.gjr_garch_fit),
               ("egarch", "EGARCH — log-varyans asimetrisi", qm.egarch_fit))
    for model, ad, fn in uyumlar:
        fit = _aq()._guard(fn, rets)
        if not fit:
            notlar.append(f"{ad}: uyum yakınsamadı/kısıt dışı — hal çizilmedi.")
            continue
        Z = np.full((sig0.size, eps.size), np.nan)
        for j, sp in enumerate(sig0):
            for i, e in enumerate(eps):
                try:
                    v = bir_adim(model, fit, float(e), float(sp * sp))
                except (OverflowError, ValueError, ZeroDivisionError):
                    v = math.nan
                Z[j, i] = math.sqrt(v) * yil if math.isfinite(v) and v > 0 else math.nan
        parametre = ", ".join(f"{k}={fit[k]:.4g}" for k in ("omega", "alpha", "gamma", "beta") if k in fit)
        haller.append({"ad": ad, "z": _izgara(Z, 4), "not": parametre})
    if not haller:
        return _fail("Üç oynaklık modelinin hiçbiri uydurulamadı.", symbol=g["symbol"])
    son_e = float(resid[-1]) / s
    son_sigma = math.sqrt(float(np.mean(resid[-21:] ** 2))) * yil
    return _sahne("garch_haber", "yuzey",
                  {"x": _eksen("Dünkü şok ε(t−1)", "σ birimi"), "y": _eksen("Dünkü oynaklık σ(t−1)", "% yıllık"),
                   "z": _eksen("Bugünkü oynaklık σ(t)", "% yıllık")},
                  haller, x=_liste(eps / s, 4), y=_liste(sig0 * yil, 3), z_olcek="ortak", karsilastirilabilir=True,
                  isaretler=[{"x": _f(max(-4.0, min(4.0, son_e)), 4),
                              "y": _f(min(max(son_sigma, sig0[0] * yil), sig0[-1] * yil), 3),
                              "etiket": "son bar (şok, 21 bar RMS σ)"}],
                  girdiler={k: g[k] for k in ("symbol", "interval", "lookback")},
                  notlar=notlar + [f"{g['symbol']} · {rets.size} getiri · örneklem σ yıllık {s * yil:.2f}%"])


_VOL_PENCERELER = (5, 10, 21, 42, 63, 126, 252)


@_model(
    id="oynaklik_yuzeyi", baslik="Gerçekleşen Oynaklık Yüzeyi (zaman × pencere)", grup="quant", tur="yuzey",
    veri="bar", uc="/api/quant/vol",
    soru="Oynaklık hangi ufukta ne zaman yükseldi — kısa pencere mi önce tepki verdi, uzun mu?",
    anlatim="2B oynaklık konisi her pencere için bugünkü değerin tarihsel yüzdeliğini gösterir. Burada aynı "
            "tahminciler her TARİHTE ve her PENCEREDE (5–252 bar) ayrı hesaplanır: yüzeyin her kesiti o günün vade "
            "yapısıdır. Dört hal dört tahmincidir — kapanıştan kapanışa, Parkinson (yüksek-düşük), Garman-Klass ve "
            "Yang-Zhang (gece boşluğu dahil).",
    oku="Kısa pencere uzun pencerenin ÜSTÜNDEYSE oynaklık şoku tazedir (ters eğim); şok söndükçe yüzey düzleşir. "
        "Tahminciler arası fark bilgidir: Parkinson gece boşluğunu görmez, bu yüzden boşluklu günlerde Yang-Zhang'ın "
        "altında kalır. Pencereler geriye bakar — her hücre yalnız o tarihe kadarki barları kullanır.",
    kaynak=["quant_math.vol_close_to_close", "quant_math.vol_parkinson", "quant_math.vol_garman_klass",
            "quant_math.vol_yang_zhang", "quant_math.annualize_vol"],
    varsayilan_lookback=750,
)
def _kur_oynaklik(g: dict) -> dict:
    from nihai.ai import quant_math as qm

    data = _aq()._ohlc(g["symbol"], g["interval"], g["lookback"])
    if data is None:
        return _fail(f"{g['symbol']} için bar verisi alınamadı.", symbol=g["symbol"])
    o, h, lo, c = data["open"], data["high"], data["low"], data["close"]
    n = c.size
    W = [w for w in _VOL_PENCERELER if w + 20 <= n]
    if len(W) < 2:
        return _fail(f"Yetersiz bar ({n}); en az iki pencere için ~30 bar gerekir.", symbol=g["symbol"])
    ppy = _aq()._ppy(g["interval"])
    idx = _seyrek_indeks(n, 110, max(W))
    araliklar = o is not None and h is not None and lo is not None
    tahminciler: list[tuple[str, Callable[[int, int], Any]]] = [
        ("Kapanıştan kapanışa", lambda a, b: qm.vol_close_to_close(c[a - 1:b + 1]))]
    if araliklar:
        tahminciler += [("Parkinson (yüksek-düşük)", lambda a, b: qm.vol_parkinson(h[a:b + 1], lo[a:b + 1])),
                        ("Garman-Klass", lambda a, b: qm.vol_garman_klass(o[a:b + 1], h[a:b + 1], lo[a:b + 1],
                                                                           c[a:b + 1])),
                        ("Yang-Zhang", lambda a, b: qm.vol_yang_zhang(o[a:b + 1], h[a:b + 1], lo[a:b + 1],
                                                                       c[a:b + 1]))]
    haller = []
    for ad, fn in tahminciler:
        Z = np.full((len(W), idx.size), np.nan)
        for j, w in enumerate(W):
            for i, t in enumerate(idx):
                v = _aq()._guard(fn, int(t) - w + 1, int(t))
                Z[j, i] = qm.annualize_vol(float(v), ppy) * 100.0 if v is not None and math.isfinite(v) else math.nan
        haller.append({"ad": ad, "z": _izgara(Z, 3), "birim": "% yıllık"})
    etik = [_tarih_etiketi(data["dates"][int(t)], g["interval"]) for t in idx]
    return _sahne("oynaklik_yuzeyi", "yuzey",
                  {"x": _eksen("Tarih", "", etik), "y": _eksen("Pencere", "bar"), "z": _eksen("Oynaklık", "% yıllık")},
                  haller, x=list(range(idx.size)), y=[float(w) for w in W], z_olcek="ortak", karsilastirilabilir=True,
                  girdiler={k: g[k] for k in ("symbol", "interval", "lookback")},
                  notlar=[] if araliklar else ["OHLC eksik: yalnız kapanıştan kapanışa tahmincisi çizildi."])


@_model(
    id="mc_yogunluk", baslik="Monte Carlo Fiyat Yoğunluğu (adım × fiyat)", grup="quant", tur="yuzey",
    veri="bar", uc="/api/quant/mc",
    soru="Gelecekteki fiyatın olasılık dağılımı zamanla nasıl açılıyor — ve oynaklık iki katına çıksa ne olur?",
    anlatim="2B Monte Carlo paneli GBM yollarının yüzdelik YELPAZESİNİ çizer. Bu yüzey aynı simülasyonun her "
            "adımdaki fiyat YOĞUNLUĞUDUR: yelpaze bu dağın kontur çizgilerinden ibarettir (zeminde %5/%50/%95 "
            "yolları olarak duruyor). Haller oynaklık stres senaryolarıdır: tarihsel σ'nın 0,5–2 katı; medyan sabit "
            "tutulur, yalnız yayılım değişir.",
    oku="Dağ adım ilerledikçe alçalıp genişler (belirsizlik √t ile büyür). GBM log-normaldir: sağ kuyruk uzun, "
        "kalın sol kuyruk YOKTUR — gerçek getiriler daha kalın kuyrukludur (Risk panelindeki EVT ξ'ye bak). "
        "1× halinin medyan yolu 2B panelin p50 eğrisiyle aynıdır (aynı tohum).",
    kaynak=["quant_math.mc_gbm_paths", "quant_math.vol_close_to_close", "quant_math.annualize_vol"],
    parametreler=[_p("horizon", "Ufuk (bar)", 21, en_az=2, en_cok=252, tip="tam"),
                  _p("paths", "Yol sayısı", 4000, en_az=500, en_cok=20000, tip="tam"),
                  _p("seed", "Tohum", 42, en_az=0, en_cok=2**31 - 1, tip="tam")],
)
def _kur_mc(g: dict) -> dict:
    from nihai.ai import quant_math as qm

    data = _aq()._ohlc(g["symbol"], g["interval"], g["lookback"])
    if data is None:
        return _fail(f"{g['symbol']} için bar verisi alınamadı.", symbol=g["symbol"])
    close = data["close"]
    if close.size < 60:
        return _fail(f"Yetersiz bar ({close.size}).", symbol=g["symbol"])
    # Parametreler `api_quant.quant_mc` ile AYNI kuralla (İtô düzeltmeli aritmetik μ, bar adımına ölçek — Tur-78,
    # Tur-128); parite testi 1× halinin p50 yolunu o ucun `fan.p50`siyle karşılaştırır.
    rets = qm.log_returns(close)
    ppy = _aq()._ppy(g["interval"])
    s0 = float(close[-1])
    sigma_bar = _aq()._guard(qm.vol_close_to_close, close) or float(np.std(rets, ddof=1))
    sigma = float(qm.annualize_vol(sigma_bar, ppy))
    m_log = float(np.mean(rets)) * ppy
    olc = 252.0 / ppy if ppy > 0 else 1.0
    hz, npaths, seed = int(g["horizon"]), int(g["paths"]), int(g["seed"])
    carpanlar = (0.5, 1.0, 1.5, 2.0)
    yollar = {}
    for m in carpanlar:
        sg = sigma * m
        mu = m_log + 0.5 * sg ** 2           # medyan (E ln S_T) σ'dan bağımsız kalsın
        p = qm.mc_gbm_paths(s0=s0, mu=mu * olc, sigma=sg * math.sqrt(olc), days=hz, n_paths=npaths, seed=seed)
        if p.size == 0 or p.shape[1] < 2:
            return _fail("Monte Carlo yolu üretilemedi (geçersiz parametre).", symbol=g["symbol"])
        yollar[m] = p
    alt = min(float(np.percentile(p[:, -1], 0.5)) for p in yollar.values())
    ust = max(float(np.percentile(p[:, -1], 99.5)) for p in yollar.values())
    kenar = np.linspace(alt, ust, 61)
    merkez = 0.5 * (kenar[:-1] + kenar[1:])
    adimlar = np.arange(1, hz + 1)
    haller = []
    for m, p in yollar.items():
        Z = np.full((merkez.size, adimlar.size), np.nan)
        for i, t in enumerate(adimlar):
            say, _ = np.histogram(p[:, t], bins=kenar)
            Z[:, i] = say / max(1, p.shape[0]) * 100.0          # fiyat kutusu başına olasılık (%)
        yuzde = {q: np.percentile(p, q, axis=0) for q in (5, 50, 95)}
        ek = [{"ad": f"p{q} yolu (2B yelpaze)", "x": [float(t) for t in adimlar],
               "y": _liste(np.clip(yuzde[q][1:], alt, ust), 4), "z": [0.0] * adimlar.size} for q in (5, 50, 95)]
        haller.append({"ad": f"σ × {m:g}", "z": _izgara(Z, 4), "ek_cizgiler": ek,
                       "not": f"σ yıllık {sigma * m * 100:.1f}% · p50 terminal {float(yuzde[50][-1]):.2f}",
                       "p50": _liste(yuzde[50], 4)})
    return _sahne("mc_yogunluk", "yuzey",
                  {"x": _eksen("Adım", "bar"), "y": _eksen("Fiyat", "$"), "z": _eksen("Olasılık", "% / kutu")},
                  haller, x=[float(t) for t in adimlar], y=_liste(merkez, 4), z_olcek="ortak", karsilastirilabilir=True,
                  isaretler=[{"x": 1.0, "y": _f(s0, 4), "etiket": f"bugün {s0:.2f}"}],
                  girdiler={k: g[k] for k in ("symbol", "interval", "lookback", "horizon", "paths", "seed")},
                  notlar=[f"{g['symbol']} · s0 {s0:.2f} · tarihsel σ yıllık {sigma * 100:.1f}% · {npaths} yol"])


@_model(
    id="rejim_olasilik", baslik="Rejim Olasılık Şeritleri (Gauss HMM)", grup="quant", tur="cizgi",
    veri="bar", uc="/api/quant/regime",
    soru="Piyasa hangi rejimdeydi, ne kadar emin olarak — ve geçişler ne kadar keskin?",
    anlatim="2B rejim paneli HMM durum olasılıklarını üst üste yığılmış bir alan grafiği olarak çizer; yığın bir "
            "durumun yükselişini diğerinin düşüşünden ayırt etmeyi zorlaştırır. Burada her durum KENDİ şeridindedir "
            "(y = durum): şerit yüksekliği o tarihte o durumda olma olasılığıdır. Durum sayısı BIC ile seçilir, "
            "olasılıklar SÜZÜLMÜŞTÜR (yalnız o güne kadarki veri — nedensel).",
    oku="Bir şerit 1'e yapışıp uzun süre kalıyorsa rejim kalıcıdır; iki şeridin sık sık yer değiştirmesi modelin "
        "kararsız olduğunu söyler. Durum adları (up/down/flat × low/mid/high) bir YORUMDUR — karar hiçbir zaman ada "
        "bakmaz. Bu panel bir kural içermez.",
    kaynak=["api_quant.quant_regime", "regime_hmm.hmm_select_states", "regime_hmm.hmm_filter",
            "regime_hmm.hmm_state_labels"],
)
def _kur_rejim(g: dict) -> dict:
    rg = _aq().quant_regime(symbol=g["symbol"], interval=g["interval"], lookback=g["lookback"], n_states=0)
    if not rg.get("ok"):
        return _fail(rg.get("reason") or "Rejim modeli kurulamadı.", symbol=g["symbol"])
    hmm = rg.get("hmm") or {}
    probs = hmm.get("state_probs")
    if not probs:
        return _fail("HMM uydurulamadı (olasılık yolu yok).", symbol=g["symbol"])
    tarihler = rg.get("dates") or []
    n = min(len(tarihler), min(len(p) for p in probs))
    idx = _seyrek_indeks(n, 260)
    etiket = [_tarih_etiketi(tarihler[int(t)], g["interval"]) for t in idx]
    adlar = hmm.get("labels") or [f"durum {j}" for j in range(len(probs))]
    cizgiler = []
    for j, p in enumerate(probs):
        cizgiler.append({"ad": f"{j}: {adlar[j] if j < len(adlar) else j}", "x": [float(i) for i in range(idx.size)],
                         "y": [float(j)] * idx.size, "z": [p[int(t)] for t in idx], "dolgu": True})
    return _sahne("rejim_olasilik", "cizgi",
                  {"x": _eksen("Tarih", "", etiket),
                   "y": _eksen("Durum", "", [f"{j}: {adlar[j] if j < len(adlar) else j}" for j in range(len(probs))]),
                   "z": _eksen("Olasılık")},
                  [{"ad": "Süzülmüş olasılık (nedensel)", "cizgiler": cizgiler}],
                  x=[float(i) for i in range(idx.size)], y=[float(j) for j in range(len(probs))], z_aralik=[0.0, 1.0],
                  girdiler={k: g[k] for k in ("symbol", "interval", "lookback")},
                  notlar=[f"{g['symbol']} · {hmm.get('n_states')} durum · BIC {hmm.get('bic')} · "
                          f"bugün: " + ", ".join(f"{adlar[j] if j < len(adlar) else j} {v:.2f}"
                                                for j, v in enumerate(hmm.get("current") or []) if v is not None)])


_PANEL_VARSAYILAN = "SPY,QQQ,IWM,TLT,GLD,XLE,XLF,XLK"


@_model(
    id="korelasyon_zaman", baslik="Kayan Korelasyon Matrisi (zaman içinde)", grup="quant", tur="cubuk",
    veri="panel", uc="/api/quant/portfolio",
    soru="Varlıklar arası korelasyon ZAMANLA nasıl değişti — çeşitlendirme tam ihtiyaç anında kayboluyor mu?",
    anlatim="2B portföy panelindeki korelasyon ısı haritası tüm örneklemin TEK bir matrisidir. Burada aynı Pearson "
            "matrisi kayan bir pencereyle (varsayılan 63 bar) 24 farklı tarihte kurulur; her hal bir tarihtir ve "
            "oynatıldığında matris zaman içinde akar. Çubuk yüksekliği ρ'dur (kırmızı pozitif, mavi negatif).",
    oku="Stres dönemlerinde çubukların hep birlikte yükselmesi (ρ → 1) çeşitlendirmenin çöktüğünü gösterir. Kısa "
        "pencere gürültülüdür: 63 barlık ρ'nun standart hatası ~0,12'dir, küçük dalgalanmalar anlamlı değildir. Ortak "
        "tarih kuralı 2B panelle aynıdır (hizalanmamış tarih ileri doldurulmaz).",
    kaynak=["api_quant._symbol_panel", "numpy.corrcoef"],
    parametreler=[_p("pencere", "Pencere (bar)", 63, en_az=20, en_cok=252, tip="tam")],
    varsayilan_lookback=750,
)
def _kur_korelasyon(g: dict) -> dict:
    got, err = _aq()._symbol_panel(g["semboller"] or _PANEL_VARSAYILAN, g["interval"], g["lookback"])
    if got is None:
        return err or _fail("Panel kurulamadı.")
    rets, adlar, tarihler = got["rets"], got["names"], got["dates"][1:]
    w = int(g["pencere"])
    T = rets.shape[0]
    if T < w + 5:
        return _fail(f"Ortak getiri sayısı ({T}) pencereden ({w}) kısa.")
    bitis = _seyrek_indeks(T, 24, w - 1)
    haller = []
    for b in bitis:
        blok = rets[int(b) - w + 1:int(b) + 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            R = np.corrcoef(blok.T)
        haller.append({"ad": _tarih_etiketi(tarihler[int(b)], g["interval"]), "z": _izgara(R, 3)})
    eksen_adlari = list(adlar)
    return _sahne("korelasyon_zaman", "cubuk",
                  {"x": _eksen("Varlık", "", eksen_adlari), "y": _eksen("Varlık", "", eksen_adlari),
                   "z": _eksen("Korelasyon ρ")},
                  haller, x=[float(i) for i in range(len(adlar))], y=[float(i) for i in range(len(adlar))],
                  hal_kipi="zaman", z_olcek="ortak", z_aralik=[-1.0, 1.0], renk="iki_yonlu", karsilastirilabilir=True,
                  girdiler={"semboller": ",".join(adlar), "interval": g["interval"], "lookback": g["lookback"],
                            "pencere": w},
                  notlar=[f"{len(adlar)} varlık · {T} ortak getiri · pencere {w} bar"
                          + (f" · eksik: {', '.join(got['missing'])}" if got.get("missing") else "")])


@_model(
    id="portfoy_agirlik", baslik="Tahsis Yöntemleri — Ağırlık & Risk Katkısı", grup="quant", tur="cubuk",
    veri="panel", uc="/api/quant/portfolio",
    soru="Yedi tahsis yöntemi aynı varlıklara ne kadar ağırlık veriyor — ve riski gerçekte kim taşıyor?",
    anlatim="2B portföy paneli her yöntemi ayrı bir çubuk grafiği olarak çizer. Burada hepsi tek bir 3B tabloda: "
            "x = varlık, y = yöntem, çubuk = ağırlık. İkinci hal aynı tabloyu RİSK KATKISIYLA doldurur "
            "(RC_i = w_i·(Σw)_i / wᵀΣw). Sayılar `/api/quant/portfolio` ucunun çıktısıdır — yeniden hesaplanmaz.",
    oku="Ağırlık ≠ risk: düşük oynaklıklı tahvile büyük ağırlık veren bir yöntemin risk katkısı çubukları yine "
        "hisselerde yükselir. Risk paritesi (ERC) satırında risk katkıları eşit olmalıdır. Bu bir ÖNERİ değildir; "
        "ağırlıklar örneklem içi kovaryansla kurulur.",
    kaynak=["api_quant.quant_portfolio", "portfolio.propose", "portfolio.compare_methods"],
    parametreler=[_p("max_weight", "Ağırlık tavanı", 0.30, en_az=0.05, en_cok=1.0, adim=0.05)],
    varsayilan_lookback=250,
)
def _kur_portfoy(g: dict) -> dict:
    pf = _aq().quant_portfolio(symbols=g["semboller"] or _PANEL_VARSAYILAN, interval=g["interval"],
                               lookback=g["lookback"], max_weight=g["max_weight"])
    if not pf.get("ok"):
        return _fail(pf.get("reason") or "Portföy karşılaştırması koşulamadı.")
    adlar, yontemler = pf["symbols"], list((pf.get("methods") or {}).keys())
    if not yontemler:
        return _fail("Hiçbir tahsis yöntemi sonuç vermedi.")
    M = pf["methods"]
    haller = [{"ad": "Ağırlık", "z": [[M[y]["weights"][i] for i in range(len(adlar))] for y in yontemler]},
              {"ad": "Risk katkısı", "z": [[M[y]["risk_contrib"][i] for i in range(len(adlar))] for y in yontemler]}]
    return _sahne("portfoy_agirlik", "cubuk",
                  {"x": _eksen("Varlık", "", adlar), "y": _eksen("Yöntem", "", yontemler), "z": _eksen("Pay")},
                  haller, x=[float(i) for i in range(len(adlar))], y=[float(j) for j in range(len(yontemler))],
                  z_olcek="ortak", karsilastirilabilir=True,
                  girdiler={"semboller": ",".join(adlar), "interval": g["interval"], "lookback": g["lookback"],
                            "max_weight": g["max_weight"]},
                  notlar=[f"{len(adlar)} varlık · {pf.get('n_obs')} gözlem · kovaryans {pf.get('covariance_model')}"])


@_model(
    id="almgren_chriss", baslik="Optimal Tasfiye Yüzeyi (Almgren-Chriss)", grup="quant", tur="yuzey",
    veri="saf", uc="/api/quant/execution",
    soru="Büyük bir pozisyonu ne hızla boşaltmalı — risk kaçınması arttıkça yörünge nasıl bükülüyor?",
    anlatim="2B yürütme paneli TEK bir risk kaçınma katsayısı (γ) için kalan envanter yörüngesini, ayrıca γ "
            "taramasının maliyet özetini çizer. Bu yüzey o taramanın TAM hâlidir: 2B ucun aynı 25 γ değerinin her biri "
            "için yörünge bir y kesitidir. γ → 0 doğrusal TWAP'tır; γ büyüdükçe satış öne yığılır (piyasa etkisi "
            "pahasına fiyat riskinden kaçılır).",
    oku="Yüzeyin ön kenarı (küçük γ) düz bir rampadır; arka kenar (büyük γ) baştan hızla çöker. İkinci hal adım "
        "başına işlem büyüklüğüdür. Etki parametresi η gerçek emir defterinden ÖLÇÜLMEMİŞTİR — varsayılandır; bu "
        "sistem emir göndermez.",
    kaynak=["quant_math.almgren_chriss_cost"],
    parametreler=[_p("q", "Envanter (adet)", 10000.0, en_az=1, en_cok=1e8),
                  _p("sigma", "Oynaklık (adım başı $)", 0.02, en_az=0.0, en_cok=10.0, adim=0.001),
                  _p("eta", "Geçici etki η", 1e-6, en_az=1e-12, en_cok=1.0),
                  _p("t", "Ufuk T", 1.0, en_az=0.01, en_cok=100.0, adim=0.1),
                  _p("n", "Adım sayısı", 20, en_az=2, en_cok=100, tip="tam")],
)
def _kur_almgren(g: dict) -> dict:
    from nihai.ai import quant_math as qm

    n = int(g["n"])
    gammalar = np.logspace(-9, -3, 25)           # 2B ucun taraması (`quant_execution`) ile AYNI ızgara
    kalan = np.full((gammalar.size, n + 1), np.nan)
    islem = np.full((gammalar.size, n + 1), np.nan)
    for j, gm in enumerate(gammalar):
        rr = _aq()._guard(qm.almgren_chriss_cost, g["q"], g["sigma"], g["eta"], float(gm), g["t"], n)
        if not rr:
            continue
        kalan[j, :] = np.asarray(rr["trajectory"], dtype=float)[: n + 1]
        islem[j, 1:] = np.asarray(rr["trades"], dtype=float)[:n]
    if not np.isfinite(kalan).any():
        return _fail("Geçersiz parametre (eta>0, t>0, n>=1, sigma>=0).")
    return _sahne("almgren_chriss", "yuzey",
                  {"x": _eksen("Adım", ""), "y": _eksen("log₁₀ γ (risk kaçınma)"), "z": _eksen("Adet")},
                  [{"ad": "Kalan envanter", "z": _izgara(kalan, 2)},
                   {"ad": "İşlem büyüklüğü (adım başı)", "z": _izgara(islem, 2)}],
                  x=[float(k) for k in range(n + 1)], y=_liste(np.log10(gammalar), 4),
                  girdiler={k: g[k] for k in ("q", "sigma", "eta", "t", "n")})


def kelly_buyume(p: float, b: float, f: Any) -> np.ndarray:
    """E[log servet] = p·ln(1+f·b) + (1−p)·ln(1−f) — `api_quant.quant_kelly`'nin eğrisiyle AYNI ifade (f ≤ 0 → 0).

    Parite testi bu fonksiyonu 2B ucun `growth` dizisiyle karşılaştırır; iki kopya ayrışırsa test kırılır."""
    fa = np.asarray(f, dtype=float)
    return np.array([0.0 if x <= 0 else (p * math.log(1.0 + x * b) + (1 - p) * math.log(1.0 - x)) for x in fa],
                    dtype=float)


@_model(
    id="kelly_yuzeyi", baslik="Kelly Büyüme Yüzeyi (bahis oranı × kazanma olasılığı)", grup="quant", tur="yuzey",
    veri="saf", uc="/api/quant/kelly",
    soru="Kenar ne kadar küçülürse doğru bahis oranı ne kadar daralır — aşırı bahis ne kadar hızlı yıkar?",
    anlatim="2B Kelly paneli tek bir kazanma olasılığı için log-büyüme eğrisini çizer. Bu yüzey aynı ifadeyi her "
            "p için tekrarlar: her y kesiti 2B eğridir. Sırt çizgisi tam Kelly f* = p − (1−p)/b, alttaki ince çizgi "
            "çeyrek Kelly'dir. Haller ödül/risk oranıdır (b = 1 · 1,5 · 2 · 3).",
    oku="Sırtın SAĞINDA yüzey hızla çöker: f*'ın iki katı bahis büyümeyi sıfıra indirir, daha fazlası batırır "
        "(alt kırpma çizgisinin altı gösterilmez). Kenar sıfıra yaklaştıkça (p → 1/(1+b)) güvenli bölge daralır — "
        "p tahminindeki küçük bir hata bu yüzden kesirli Kelly kullanmanın nedenidir.",
    kaynak=["quant_math.kelly_binary", "quant_math.fractional_kelly"],
)
def _kur_kelly(g: dict) -> dict:
    from nihai.ai import quant_math as qm

    f = np.linspace(0.0, 0.8, 81)
    p = np.linspace(0.30, 0.80, 51)
    alt = -0.25
    haller = []
    for b in (1.0, 1.5, 2.0, 3.0):
        Z = np.vstack([kelly_buyume(float(pp), b, f) for pp in p])
        sirt_f = np.clip([float(qm.kelly_binary(float(pp), b)) for pp in p], 0.0, 0.8)
        ceyrek_f = np.clip(sirt_f * 0.25, 0.0, 0.8)
        ek = [{"ad": "tam Kelly f*", "x": _liste(sirt_f, 4), "y": _liste(p, 4),
               "z": [_f(max(alt, float(kelly_buyume(float(pp), b, [ff])[0])), 6) for pp, ff in zip(p, sirt_f,
                                                                                                  strict=True)]},
              {"ad": "¼ Kelly", "x": _liste(ceyrek_f, 4), "y": _liste(p, 4),
               "z": [_f(max(alt, float(kelly_buyume(float(pp), b, [ff])[0])), 6) for pp, ff in zip(p, ceyrek_f,
                                                                                                  strict=True)]}]
        haller.append({"ad": f"b = {b:g}", "z": _izgara(Z, 6), "ek_cizgiler": ek,
                       "not": f"başabaş p = {1.0 / (1.0 + b):.3f}"})
    return _sahne("kelly_yuzeyi", "yuzey",
                  {"x": _eksen("Bahis oranı f", "sermaye payı"), "y": _eksen("Kazanma olasılığı p"),
                   "z": _eksen("Beklenen log-büyüme", "işlem başı")},
                  haller, x=_liste(f, 4), y=_liste(p, 4), z_olcek="ortak", z_aralik=[alt, 0.6], renk="iki_yonlu",
                  karsilastirilabilir=True,
                  notlar=[f"Görüntü {alt} altında KIRPILIR (aşırı bahis bölgesi çok derin)."])


# ===========================================================================
# HESAPLAMA MODELLERİ (sinyal çekirdeği · göstergeler · hacim profili · boyutlama)
# ===========================================================================
_TSMOM_UFUK = (5, 10, 21, 42, 63, 126, 189, 252)


@_model(
    id="tsmom_ufuk", baslik="Zaman Serisi Momentumu — Ufuk Yüzeyi (canlı quant çekirdeği)", grup="hesap",
    tur="yuzey", veri="bar", uc="/api/quant/trend_portfoy",
    soru="Canlı quant çekirdeğinin baktığı momentum farklı ufuklarda ne diyor, ne zaman ufuklar uzlaştı?",
    anlatim="Canlı çekirdek (`signals/quant.py`) yön skorunu 21/63/252 günlük log getirinin İŞARETLERİNİN "
            "ortalamasından kurar. Bu yüzey aynı farkı 5–252 günlük sekiz ufukta, her tarihte gösterir; canlı "
            "ufuklar yüzeyin üstünde turuncu sırtlardır. Haller: ham log getiri · işaret (çekirdeğin GİRDİSİ) · "
            "risk-ölçekli getiri (getiri / (σ_EWMA·√h), çekirdeğin oynaklık birimiyle).",
    oku="İşaret halinde üç turuncu sırt aynı renkteyse skor ±1'dir (tam uzlaşma = tam boyut); renkler ayrışıyorsa "
        "skor ±⅓'tür. Ufuklar GÜN cinsindendir — çekirdek yalnız günlük barla tanımlıdır, gün içi aralık reddedilir. "
        "Her hücre nedenseldir (yalnız o tarihe kadarki kapanış).",
    kaynak=["signals.quant.seriler", "signals.quant.UFUKLAR"],
    varsayilan_lookback=900,
)
def _kur_tsmom(g: dict) -> dict:
    from nihai.signals import quant as Q

    if g["interval"] != "1d":
        return _fail("Momentum çekirdeği yalnız GÜNLÜK barla tanımlıdır (ufuklar gün cinsinden).")
    data = _aq()._ohlc(g["symbol"], "1d", g["lookback"])
    if data is None:
        return _fail(f"{g['symbol']} için bar verisi alınamadı.", symbol=g["symbol"])
    c = data["close"]
    n = c.size
    if n < max(_TSMOM_UFUK) + 20:
        return _fail(f"Yetersiz bar ({n}); 252 günlük ufuk için en az {max(_TSMOM_UFUK) + 20} gerekir "
                     "(Geçmiş'i artır).", symbol=g["symbol"])
    with np.errstate(divide="ignore", invalid="ignore"):
        lc = np.where(np.isfinite(c) & (c > 0), np.log(c), np.nan)
    _, sigma = Q.seriler(c)
    idx = _seyrek_indeks(n, 120, max(_TSMOM_UFUK))
    H = np.array(_TSMOM_UFUK, dtype=float)
    ham = np.full((H.size, idx.size), np.nan)
    for j, h in enumerate(_TSMOM_UFUK):
        for i, t in enumerate(idx):
            ham[j, i] = lc[int(t)] - lc[int(t) - h]
    isaret = np.sign(ham)
    with np.errstate(divide="ignore", invalid="ignore"):
        olcekli = ham / (sigma[idx][None, :] * np.sqrt(H)[:, None])
    etik = [_tarih_etiketi(data["dates"][int(t)], "1d") for t in idx]
    haller = []
    for ad, Z, nd in (("Log getiri", ham * 100.0, 3), ("İşaret (çekirdeğin girdisi)", isaret, 0),
                      ("Risk-ölçekli getiri (z)", olcekli, 3)):
        ek = [{"ad": f"canlı ufuk {h} gün", "x": [float(i) for i in range(idx.size)], "y": [float(h)] * idx.size,
               "z": _liste(Z[_TSMOM_UFUK.index(h)], nd)} for h in Q.UFUKLAR if h in _TSMOM_UFUK]
        haller.append({"ad": ad, "z": _izgara(Z, nd), "ek_cizgiler": ek})
    skor_bugun = float(np.nanmean(isaret[[_TSMOM_UFUK.index(h) for h in Q.UFUKLAR], -1]))
    return _sahne("tsmom_ufuk", "yuzey",
                  {"x": _eksen("Tarih", "", etik), "y": _eksen("Ufuk", "gün"), "z": _eksen("Değer")},
                  haller, x=[float(i) for i in range(idx.size)], y=[float(h) for h in _TSMOM_UFUK], renk="iki_yonlu",
                  girdiler={k: g[k] for k in ("symbol", "interval", "lookback")},
                  notlar=[f"{g['symbol']} · bugünkü çekirdek skoru (21/63/252 işaret ortalaması) {skor_bugun:+.3f}",
                          "Log getiri halinde birim %; işaret halinde −1/0/+1."])


_GOSTERGE_PERIYOT = (2, 3, 5, 7, 10, 12, 14, 20, 28, 35, 50)


@_model(
    id="gosterge_yuzeyi", baslik="Teknik Gösterge Yüzeyi (zaman × periyot)", grup="hesap", tur="yuzey", veri="bar",
    uc="/api/analyze",
    soru="Gösterge 14 yerine 7 ya da 28 periyotla hesaplansaydı aynı şeyi mi söylerdi?",
    anlatim="Hisse Detay sekmesi göstergeleri SABİT periyotla (RSI 14, ADX 14, CCI 20, ROC 12…) tek bir eğri "
            "olarak çizer. Bu yüzey aynı fonksiyonları 2–50 arası on bir periyotla, her tarihte koşar: turuncu sırt "
            "panelde gördüğün varsayılan periyottur. Haller beş göstergedir: RSI, ADX, Williams %R, CCI, ROC.",
    oku="Sırt etrafında yüzey PÜRÜZSÜZSE sinyal periyot seçimine dayanıklıdır; yalnız belirli bir periyotta beliren "
        "tepe/çukur bir parametre artefaktıdır. Bu bir optimizasyon aracı DEĞİLDİR — en iyi görünen periyodu seçmek "
        "örneklem içi uydurmadır (ACI DERS #7).",
    kaynak=["signals.strategy.rsi", "signals.strategy.adx", "signals.indicators.williams_r",
            "signals.indicators.cci", "signals.indicators.roc"],
    varsayilan_lookback=500,
)
def _kur_gosterge(g: dict) -> dict:
    from nihai.signals import indicators as ind
    from nihai.signals import strategy as st

    df = _aq()._bars_raw(g["symbol"], g["interval"], g["lookback"])
    if df is None or len(df) < 3 * max(_GOSTERGE_PERIYOT) + 10:
        return _fail(f"{g['symbol']} için yeterli bar yok (en az {3 * max(_GOSTERGE_PERIYOT) + 10}).",
                     symbol=g["symbol"])
    n = len(df)
    idx = _seyrek_indeks(n, 120, 3 * max(_GOSTERGE_PERIYOT))
    tanim: list[tuple[str, Callable[[int], Any], int, str]] = [
        ("RSI", lambda p: st.rsi(df["close"], p), 14, ""),
        ("ADX", lambda p: st.adx(df, p), 14, ""),
        ("Williams %R", lambda p: ind.williams_r(df, p), 14, ""),
        ("CCI", lambda p: ind.cci(df, p), 20, ""),
        ("ROC", lambda p: ind.roc(df["close"], p), 12, "%"),
    ]
    P = list(_GOSTERGE_PERIYOT)
    haller, notlar = [], []
    for ad, fn, vars_p, birim in tanim:
        Z = np.full((len(P), idx.size), np.nan)
        for j, per in enumerate(P):
            seri = _aq()._guard(fn, per)
            if seri is None:
                continue
            v = np.asarray(seri, dtype=float)
            Z[j, :] = v[idx]
        if not np.isfinite(Z).any():
            notlar.append(f"{ad}: hesaplanamadı.")
            continue
        ek = [{"ad": f"{ad} {vars_p} (panel varsayılanı)", "x": [float(i) for i in range(idx.size)],
               "y": [float(vars_p)] * idx.size, "z": _liste(Z[P.index(vars_p)], 4)}]
        haller.append({"ad": ad, "z": _izgara(Z, 4), "ek_cizgiler": ek, "birim": birim})
    if not haller:
        return _fail("Hiçbir gösterge hesaplanamadı.", symbol=g["symbol"])
    etik = [_tarih_etiketi(str(df.index[int(t)]), g["interval"]) for t in idx]
    return _sahne("gosterge_yuzeyi", "yuzey",
                  {"x": _eksen("Tarih", "", etik), "y": _eksen("Periyot", "bar"), "z": _eksen("Gösterge")},
                  haller, x=[float(i) for i in range(idx.size)], y=[float(p) for p in P],
                  girdiler={k: g[k] for k in ("symbol", "interval", "lookback")}, notlar=notlar)


@_model(
    id="hacim_profili", baslik="Hacim Profili Şelalesi (zaman × fiyat)", grup="hesap", tur="cizgi", veri="bar",
    uc="/api/orderflow",
    soru="İşlem hacmi hangi fiyatlarda yoğunlaştı ve bu yoğunluk (POC) zamanla nasıl göç etti?",
    anlatim="Emir Akışı sekmesi hacim profilini tek bir pencere için yatay histogram olarak çizer. Burada geçmiş "
            "eşit bloklara bölünür ve her bloğun profili AYNI fonksiyonla (barın hacmi [düşük, yüksek] aralığını kesen "
            "fiyat kutularına kesişim uzunluğuyla dağıtılır) ayrı bir perde olarak dizilir. Turuncu çizgi blokların "
            "kontrol noktasını (POC — en çok hacmin geçtiği fiyat) birleştirir.",
    oku="Perde yüksekliği bloğun KENDİ toplam hacmine göre paydır (bloklar karşılaştırılabilsin diye). POC'nin "
        "yukarı göçü alıcıların daha yüksek fiyatı kabul ettiğini, sabit kalması dengeyi söyler. Ham hacim kayıtlı "
        "seans saatlerinden gelir; IEX beslemesinde hacim piyasanın küçük bir kesitidir.",
    kaynak=["volume_profile.volume_profile"],
    parametreler=[_p("blok", "Blok sayısı", 20, en_az=4, en_cok=40, tip="tam")],
)
def _kur_hacim(g: dict) -> dict:
    from nihai.ai import volume_profile as vp

    data = _aq()._ohlc(g["symbol"], g["interval"], g["lookback"])
    if data is None or data["volume"] is None or data["high"] is None:
        return _fail(f"{g['symbol']} için hacimli bar verisi alınamadı.", symbol=g["symbol"])
    h, lo, v = data["high"], data["low"], data["volume"]
    n = h.size
    K = max(2, min(int(g["blok"]), n // 5))
    sinir = np.linspace(0, n, K + 1).astype(int)
    cizgiler, poc_x, poc_y, poc_z, etik = [], [], [], [], []
    for b in range(K):
        a, z = int(sinir[b]), int(sinir[b + 1])
        pr = _aq()._guard(vp.volume_profile, h[a:z], lo[a:z], v[a:z], 30)
        etik.append(_tarih_etiketi(data["dates"][z - 1], g["interval"]))
        if not pr:
            continue
        hist = np.asarray(pr["hist"], dtype=float)
        kenar = np.asarray(pr["edges"], dtype=float)
        top = float(hist.sum())
        if not (top > 0 and kenar.size == hist.size + 1):
            continue
        pay = hist / top * 100.0
        merkez = 0.5 * (kenar[:-1] + kenar[1:])
        cizgiler.append({"ad": etik[-1], "x": [float(b)] * merkez.size, "y": _liste(merkez, 4),
                         "z": _liste(pay, 4), "dolgu": True})
        k = int(np.argmax(hist))
        poc_x.append(float(b))
        poc_y.append(_f(merkez[k], 4))
        poc_z.append(_f(pay[k], 4))
    if len(cizgiler) < 2:
        return _fail("Hacim profili kurulamadı (hacim sıfır ya da fiyat aralığı dejenere).", symbol=g["symbol"])
    return _sahne("hacim_profili", "cizgi",
                  {"x": _eksen("Blok bitişi", "", etik), "y": _eksen("Fiyat", "$"), "z": _eksen("Hacim payı", "%")},
                  [{"ad": "Blok başına hacim profili", "cizgiler": cizgiler,
                    "ek_cizgiler": [{"ad": "POC göçü", "x": poc_x, "y": poc_y, "z": poc_z}]}],
                  x=[float(b) for b in range(K)],
                  girdiler={k: g[k] for k in ("symbol", "interval", "lookback", "blok")},
                  notlar=[f"{g['symbol']} · {n} bar · {K} blok (~{n // K} bar/blok)"])


@_model(
    id="boyut_yuzeyi", baslik="Pozisyon Boyutu Yüzeyi (risk motoru)", grup="hesap", tur="yuzey", veri="saf",
    uc="/api/tools/position-size",
    soru="Stop mesafesi ve kazanma olasılığı değişince risk motoru ne kadar hisse alırdı — tavan nerede bağlıyor?",
    anlatim="Canlı boyutlamanın KENDİSİ çağrılır: bellek-içi boş bir örnek kasayla (`RiskManager.size_stock`, "
            "giriş 100 $) her stop mesafesi ve kazanma olasılığı için. Olasılık güven çarpanına "
            "`prob_to_size_mult` ile çevrilir (eşikler `.env` PROB_SIZING_* değerleri). Risk-tabanlı kural "
            "nominal ∝ risk$ / stop mesafesidir; dar stopta nominal tavanları devreye girer ve yüzey DÜZLEŞİR.",
    oku="İlk hal olasılık boyutlaması AÇIK varsayımıyla, ikinci hal CANLI ayarla (PROB_SIZING kapalıysa p ekseni "
        "etkisizdir — yüzey y yönünde düz kalır, bu dürüst cevaptır). Kasa boştur: açık pozisyonlar, sektör "
        "tavanları, rejim/makro çarpanları ve düşüş yarılaması DAHİL DEĞİLDİR.",
    kaynak=["risk_manager.RiskManager.size_stock", "prob_sizing.prob_to_size_mult", "config.CONFIG.risk"],
    parametreler=[_p("ozkaynak", "Örnek özkaynak ($)", 100000.0, en_az=1000.0, en_cok=1e9)],
)
def _kur_boyut(g: dict) -> dict:
    from nihai.config import PROB_SIZING_ENABLED, PROB_SIZING_FLOOR, PROB_SIZING_P_HI, PROB_SIZING_P_LO
    from nihai.risk.prob_sizing import prob_to_size_mult
    from nihai.risk.risk_manager import PortfolioState, RiskManager

    E = float(g["ozkaynak"])
    giris = 100.0
    stop_pct = np.linspace(0.5, 12.0, 24)
    p = np.linspace(0.40, 0.70, 31)
    rm = RiskManager(PortfolioState(equity=E, ath_equity=E, cash_balance=E))
    nominal_acik = np.full((p.size, stop_pct.size), np.nan)
    nominal_canli = np.full_like(nominal_acik, np.nan)
    risk_acik = np.full_like(nominal_acik, np.nan)
    retler: dict[str, int] = {}
    for j, pp in enumerate(p):
        carpan = prob_to_size_mult(float(pp), p_lo=PROB_SIZING_P_LO, p_hi=PROB_SIZING_P_HI, floor=PROB_SIZING_FLOOR)
        for i, d in enumerate(stop_pct):
            stop = giris * (1.0 - float(d) / 100.0)
            for hedef, carp in ((nominal_acik, carpan), (nominal_canli, carpan if PROB_SIZING_ENABLED else 1.0)):
                chk = rm.size_stock(giris, stop, symbol="ORNEK3B", side="LONG", confidence_multiplier=carp)
                if chk.approved:
                    hedef[j, i] = chk.sizing["notional"] / E * 100.0
                    if hedef is nominal_acik:
                        risk_acik[j, i] = chk.sizing["risk_dollars"] / E * 100.0
                else:
                    retler[chk.reason] = retler.get(chk.reason, 0) + 1
    haller = [{"ad": "Nominal — olasılık boyutlaması AÇIK varsayımı", "z": _izgara(nominal_acik, 3), "birim": "%"},
              {"ad": f"Nominal — canlı ayar (PROB_SIZING {'açık' if PROB_SIZING_ENABLED else 'kapalı'})",
               "z": _izgara(nominal_canli, 3), "birim": "%"},
              {"ad": "Risk (stop'ta kayıp) — AÇIK varsayımı", "z": _izgara(risk_acik, 4), "birim": "%"}]
    notlar = [f"Olasılık eşikleri p_lo {PROB_SIZING_P_LO} · p_hi {PROB_SIZING_P_HI} · taban {PROB_SIZING_FLOOR}"]
    if retler:
        notlar.append("Reddedilen hücre: " + ", ".join(f"{k} ×{v}" for k, v in sorted(retler.items())))
    return _sahne("boyut_yuzeyi", "yuzey",
                  {"x": _eksen("Stop mesafesi", "% giriş"), "y": _eksen("Kalibre kazanma olasılığı p"),
                   "z": _eksen("Özkaynak payı", "%")},
                  haller, x=_liste(stop_pct, 3), y=_liste(p, 3), z_olcek="ortak", karsilastirilabilir=True,
                  girdiler={"ozkaynak": E}, notlar=notlar)


SABR_RHO = (-0.7, -0.35, 0.0, 0.35)          # haller: spot–oynaklık korelasyonu (negatif = hisse piyasası çarpıklığı)


@_model(
    id="sabr_yuzeyi", baslik="SABR Örtük Oynaklık Yüzeyi (Hagan 2002)", grup="quant", tur="yuzey", veri="saf",
    uc="/api/quant/smile",
    soru="Stokastik oynaklık modeli SABR, korelasyon ve oynaklığın oynaklığı değişince gülümsemeyi nasıl büker?",
    anlatim="Gülümseme paneli SABR'ı canlı zincire UYDURUR (tek vade). Bu yüzey aynı `sabr_lognormal_vol` "
            "yaklaşımını kullanım × vade ızgarasında elle verilen parametrelerle çizer: x = log-moneyness ln(K/F), "
            "y = vade, z = Black örtük oynaklığı. Haller ρ'dur (spot–oynaklık korelasyonu): negatif ρ sol kanadı (OTM "
            "put) kaldırır — hisse piyasasının çarpıklığı. ν (oynaklığın oynaklığı) gülümsemenin kavisini, α ATM "
            "seviyesini, β dayanak dinamiğini (0 normal, 1 lognormal) belirler; parametre taraması ν'yü oynatmak içindir.",
    oku="Hagan yaklaşımı küçük t·ν² için geçerlidir; uzun vade/yüksek ν'de sapar (fonksiyonun kendi dürüstlük notu) — "
        "yüzeyin uzun vadeli kanadını temkinli oku. β < 1 iken α'nın ölçeği değişir: ATM oynaklık ≈ α / F^(1−β) "
        "(F = 100). Bu panel piyasa verisi DEĞİLDİR; canlı yüzey için 'Örtük & Yerel Oynaklık' modeline bak.",
    kaynak=["options_math.sabr_lognormal_vol", "options_math.sabr_calibrate"],
    parametreler=[_p("alpha", "α (oynaklık seviyesi)", 0.25, en_az=0.01, en_cok=5.0, adim=0.01),
                  _p("beta", "β (dinamik)", 1.0, en_az=0.0, en_cok=1.0, adim=0.1),
                  _p("nu", "ν (oynaklığın oynaklığı)", 0.6, en_az=0.0, en_cok=3.0, adim=0.05),
                  _p("t", "En uzun vade (yıl)", 2.0, en_az=0.1, en_cok=10.0, adim=0.1)],
)
def _kur_sabr(g: dict) -> dict:
    from nihai.ai import options_math as om

    f = 100.0
    lm = np.linspace(-0.5, 0.5, 41)
    vade = np.linspace(g["t"] / 30.0, g["t"], 30)
    haller = []
    for rho in SABR_RHO:
        Z = np.array([[_sayi(om.sabr_lognormal_vol(f, f * math.exp(float(x)), float(tt), g["alpha"], g["beta"], rho,
                                                   g["nu"])) * 100.0 for x in lm] for tt in vade])
        haller.append({"ad": f"ρ = {rho:+.2f}", "z": _izgara(Z, 4), "birim": "%"})
    return _sahne("sabr_yuzeyi", "yuzey",
                  {"x": _eksen("log-moneyness ln(K/F)"), "y": _eksen("Vadeye kalan", "yıl"),
                   "z": _eksen("Örtük oynaklık", "%")},
                  haller, x=_liste(lm, 4), y=_liste(vade, 4), z_olcek="ortak", karsilastirilabilir=True,
                  isaretler=[{"x": 0.0, "y": _f(vade[0], 4), "etiket": "ATM (K = F)"}],
                  girdiler={k: g[k] for k in ("alpha", "beta", "nu", "t")},
                  notlar=[f"t·ν² en uzun vadede {g['t'] * g['nu'] ** 2:.2f} — 1'e yaklaştıkça Hagan yaklaşımı zayıflar."])


@_model(
    id="tda_manzara", baslik="Kalıcılık Manzarası Zaman İçinde (TDA)", grup="quant", tur="yuzey", veri="panel",
    uc="/api/quant/tda",
    soru="Getiri bulutunun 'şekli' zamanla nasıl değişti — kalıcı döngüler ne zaman belirip söndü?",
    anlatim="TDA paneli son pencerenin kalıcılık manzarasını (λ₁…λₖ çadır fonksiyonları) eğri olarak, kayan "
            "pencerenin YALNIZ normlarını seri olarak çizer. Bu yüzey manzaranın kendisini en çok 16 kayan pencere için "
            "verir: x = ölçek ε, y = manzara seviyesi k, z = λₖ(ε). Haller zamandır — oynatıldığında 'dağların' belirip "
            "söndüğü görülür. Tüm karelerde ε ızgarası ORTAKTIR, kareler birbiriyle karşılaştırılabilir.",
    oku="Yüksek ve geniş bir λ₁ dağı uzun ömürlü bir H1 döngüsüdür; alçak, dar tepeler gürültüdür. Gidea–Katz'ın "
        "çöküş öncesi norm artışı iddiası BU SİSTEMDE ÖLÇÜLMEMİŞTİR — yüzey yapıyı gösterir, öngörmez. Rips maliyeti "
        "nokta sayısında kübiktir: pencere en çok 80 bar, kare en çok 16.",
    kaynak=["api_quant._symbol_panel", "tda.rips_persistence", "tda.persistence_landscape"],
    parametreler=[_p("pencere", "Pencere (bar)", 50, en_az=20, en_cok=80, tip="tam"),
                  _p("k_max", "Manzara seviyesi (k)", 5, en_az=2, en_cok=8, tip="tam")],
)
def _kur_tda(g: dict) -> dict:
    from nihai.ai import tda as td

    w, kmax = int(g["pencere"]), int(g["k_max"])
    got, err = _aq()._symbol_panel(g["semboller"] or _PANEL_VARSAYILAN, g["interval"], g["lookback"], min_rows=w + 20)
    if got is None:
        return err or _fail("Panel kurulamadı.")
    rets, tarihler = got["rets"], got["dates"][1:]
    bitis = _seyrek_indeks(rets.shape[0], 16, w - 1)
    diyagram = []
    for b in bitis:
        d = _aq()._guard(td.rips_persistence, rets[int(b) - w + 1:int(b) + 1])
        diyagram.append(np.asarray((d or {}).get("h1", np.empty((0, 2))), dtype=float).reshape(-1, 2))
    olumler = np.concatenate([d[:, 1] for d in diyagram]) if diyagram else np.empty(0)
    olumler = olumler[np.isfinite(olumler)]
    if not olumler.size or float(olumler.max()) <= 0:
        return _fail("Hiçbir pencerede sonlu H1 çubuğu yok (döngü yapısı ölçülemedi).")
    izgara = np.linspace(0.0, float(olumler.max()), 61)
    haller = []
    for b, d in zip(bitis, diyagram, strict=True):
        m = _aq()._guard(td.persistence_landscape, d, k_max=kmax, grid=izgara)
        Z = np.asarray(m["landscapes"], dtype=float) if m else np.full((kmax, izgara.size), np.nan)
        haller.append({"ad": _tarih_etiketi(tarihler[int(b)], g["interval"]), "z": _izgara(Z, 8),
                       "not": f"{int(d.shape[0])} H1 çubuğu"})
    return _sahne("tda_manzara", "yuzey",
                  {"x": _eksen("Ölçek ε"), "y": _eksen("Manzara seviyesi k"), "z": _eksen("λₖ(ε)")},
                  haller, x=_liste(izgara, 8), y=[float(k) for k in range(1, kmax + 1)], hal_kipi="zaman",
                  z_olcek="ortak", karsilastirilabilir=True,
                  girdiler={"semboller": ",".join(got["names"]), "interval": g["interval"], "lookback": g["lookback"],
                            "pencere": w, "k_max": kmax},
                  notlar=[f"{len(got['names'])} varlık · {rets.shape[0]} ortak getiri · pencere {w} · {len(bitis)} kare"])


def _vade_etiketi(yil: float) -> str:
    return f"{round(yil * 12)}A" if yil < 1 else f"{yil:g}Y"


@_model(
    id="verim_egrisi", baslik="ABD Hazine Verim Eğrisi Yüzeyi (tarih × vade)", grup="quant", tur="yuzey", veri="fred",
    uc="/api/quant/curve",
    soru="Faiz eğrisinin tamamı zamanla nasıl kaydı, büküldü, ters döndü?",
    anlatim="Verim eğrisi paneli BUGÜNÜN eğrisini ve NSS faktörlerinin (seviye/eğim/eğrilik) tarihçesini çizer. Bu "
            "yüzey eğrinin TAMAMINI her tarihte verir: x = tarih, y = vade (1 ay … 30 yıl), z = getiri. Üç hal: FRED'in "
            "yayımladığı gözlenen getiriler · her güne ayrı uydurulan Nelson-Siegel-Svensson eğrisi (2B panelle aynı "
            "`nss_fit`) · artık (gözlenen − NSS). Yalnız TÜM vadelerin yayımlandığı günler kullanılır.",
    oku="Kısa vade kenarı uzun vadenin ÜSTÜNE çıktığı dönemler ters eğridir (2022–2024). Artık halinde büyük ve "
        "kalıcı sapmalar NSS'in o günün eğrisini temsil edemediği yerlerdir — faktörleri okumadan önce bak. Kaynak "
        "FRED (anahtarsız, 7 günlük önbellek); ağ yoksa önbellek, o da yoksa 'ölçülemedi'.",
    kaynak=["fred_data.treasury_curve", "quant_math.nss_fit", "api_quant.quant_curve"],
    parametreler=[_p("gun", "Geçmiş (işlem günü)", 750, en_az=60, en_cok=2500, tip="tam")],
)
def _kur_verim(g: dict) -> dict:
    from nihai.ai import quant_math as qm
    from nihai.data import fred_data as fd

    panel = _aq()._guard(fd.treasury_curve, since="2015-01-01")
    if panel is None or getattr(panel, "empty", True):
        return _fail("FRED Hazine paneli alınamadı (ağ/önbellek).")
    vadeler = panel.attrs.get("vadeler") or fd.TREASURY_MATURITIES
    tam = panel.dropna()
    if tam.shape[0] < 2:
        return _fail("Tüm vadelerin yayımlandığı yeterli gün yok.")
    hist = tam.tail(int(g["gun"]))
    mats = np.array([float(vadeler[c]) for c in hist.columns], dtype=float)
    idx = _seyrek_indeks(hist.shape[0], 120)
    gozlenen = hist.to_numpy(dtype=float)[idx].T                       # vade × tarih
    nss = np.full_like(gozlenen, np.nan)
    for i, t in enumerate(idx):
        fit = _aq()._guard(qm.nss_fit, mats, hist.iloc[int(t)].to_numpy(dtype=float))
        if fit:
            nss[:, i] = np.asarray(fit["fit"], dtype=float)
    etik = [str(hist.index[int(t)].date()) for t in idx]
    return _sahne("verim_egrisi", "yuzey",
                  {"x": _eksen("Tarih", "", etik), "y": _eksen("Vade", "", [_vade_etiketi(m) for m in mats]),
                   "z": _eksen("Getiri", "%")},
                  [{"ad": "Gözlenen getiri", "z": _izgara(gozlenen, 3), "birim": "%"},
                   {"ad": "NSS uyumu", "z": _izgara(nss, 3), "birim": "%"},
                   {"ad": "Artık (gözlenen − NSS)", "z": _izgara(gozlenen - nss, 4), "birim": "puan",
                    "renk": "iki_yonlu"}],
                  x=[float(i) for i in range(idx.size)], y=[float(j) for j in range(mats.size)],
                  girdiler={"gun": g["gun"]},
                  notlar=[f"FRED · {hist.shape[0]} tam gün ({etik[0]} → {etik[-1]}) · {idx.size} tarih çizildi"])


# ===========================================================================
# Tur-194 — risk geri testi (Tur-191..193 modelleri), DCC-GARCH, dalgacık ayrışımı, quant sinyal aileleri
# ===========================================================================
# Satır etiketleri kısa (çizici kategorik etiketi 12 karakterde keser); tam ad çizgi adında/ipucunda.
_GT_KISA = {"hs": "Tarihsel", "ewma": "EWMA", "garch": "GARCH-N", "gjr": "GJR-N", "egarch": "EGARCH-N",
            "garch_t": "GARCH-t", "gjr_t": "GJR-t", "egarch_t": "EGARCH-t", "fhs": "FHS", "fhs_evt": "GARCH-EVT",
            "caviar_sav": "CAViaR-SAV", "caviar_as": "CAViaR-AS", "har": "HAR-RV", "har_evt": "HAR-EVT",
            "rgarch": "RGARCH", "rgarch_evt": "RGARCH-EVT"}
# Aile renkleri (koyu zeminde ayırt edilir); ihlal noktası kırmızıdır ve hiçbir aileye verilmez.
_GT_AILE: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Gerçekleşen kayıp", "#e2e8f0", ("_gercek",)),
    ("Gauss (EWMA / GARCH-N ailesi)", "#60a5fa", ("ewma", "garch", "gjr", "egarch")),
    ("Student-t (kalın kuyruk)", "#a78bfa", ("garch_t", "gjr_t", "egarch_t")),
    ("Ampirik (tarihsel / FHS)", "#34d399", ("hs", "fhs")),
    ("CAViaR (doğrudan kuantil)", "#fbbf24", ("caviar_sav", "caviar_as")),
    ("Gün içi RV (HAR / Realized GARCH)", "#f472b6", ("har", "rgarch")),
    ("EVT (GPD kuyruk)", "#fb923c", ("fhs_evt", "har_evt", "rgarch_evt")))
_IHLAL_RENK = "#ef4444"
_GT_PARAMETRE = [_p("pencere", "Pencere (gün)", 500, en_az=250, en_cok=1500, tip="tam"),
                 _p("yeniden", "Yeniden uydurma (bar)", 21, en_az=5, en_cok=126, tip="tam"),
                 _p("kaynak", "Veri", "saglayici", secenekler=[["saglayici", "Sağlayıcı (kapanış)"],
                                                              ["gun_ici", "Gün içi RV (yerel SIP, 1d)"]])]


def _gt_renkleri() -> dict[str, str]:
    return {ad: renk for _, renk, adlar in _GT_AILE for ad in adlar}


def _yuzde_metni(v: Any) -> str:
    x = _sayi(v)
    return "—" if not math.isfinite(x) else f"{100.0 * x:.2f}%"


def _p_metni(v: Any) -> str:
    x = _sayi(v)
    return "—" if not math.isfinite(x) else f"{x:.3f}"


@_model(
    id="var_geritest", baslik="VaR Geri Testi Şeritleri (model × örneklem-dışı gün)", grup="quant", tur="cizgi",
    veri="bar", uc="/api/quant/var_geritest", kart="/api/quant/risk",
    soru="Hangi risk modeli kayıpları ne zaman ıskaladı — ihlaller kümeleniyor mu, kalın kuyruk ve gün içi veri fark "
         "ediyor mu?",
    anlatim="Risk panelindeki geri test grafiği her modelin VaR çizgisini getiriyle AYNI düzlemde üst üste çizer; on iki "
            "ile on altı çizgi iç içe geçer. Burada her model KENDİ şeridindedir (y = model): şeridin yüksekliği o gün "
            "için bir gün ÖNCEDEN verilmiş VaR tahminidir (kayıp, %), en öndeki gri şerit gerçekleşen kayıptır "
            "(−getiri). Kırmızı noktalar İHLALLERDİR: gerçekleşen kayıp o modelin VaR'ını aşmış. Sayılar "
            "`/api/quant/var_geritest` ucunun çıktısıdır (her gün yalnız geçmişle tahmin) — yeniden hesaplanmaz.",
    oku="İyi bir %99 VaR yılda ~2–3 ihlal verir ve ihlaller KÜMELENMEZ; bir şeridin aynı haftada birkaç kırmızı noktası "
        "oynaklık dinamiğini geç yakaladığını söyler (Christoffersen/DQ testlerinin gördüğü şey). Gauss şeritleri "
        "(mavi) sakin dönemde alçak kalıp şokta ıskalar; Student-t (mor) ve EVT (turuncu) kuyruğu kalınlaştırır; "
        "CAViaR (sarı) kuantili doğrudan modeller; gün içi RV (pembe) yalnız 'Gün içi RV' verisinde vardır. Kazanç "
        "günleri (−getiri < 0) tabana yapışık çizilir, veri değişmez. KARAR-DIŞI: hiçbir şerit bir eşik değildir.",
    kaynak=["api_quant.quant_var_geritest", "risk_geritest.geri_test", "risk_geritest.kayan_tahmin"],
    parametreler=_GT_PARAMETRE + [_p("grafik", "Gösterilen gün", 500, en_az=50, en_cok=2520, tip="tam")],
    varsayilan_lookback=2520, lookback_tavan=2520,
)
def _kur_var_geritest(g: dict) -> dict:
    d = _aq().quant_var_geritest(symbol=g["symbol"], interval=g["interval"], lookback=g["lookback"],
                                 pencere=g["pencere"], yeniden=g["yeniden"], grafik=g["grafik"],
                                 gun_ici=g["kaynak"] == "gun_ici")
    if not d.get("ok"):
        return _fail(d.get("reason") or "Geri test kurulamadı.", symbol=g["symbol"])
    seri = d["seri"]
    tarih = [str(t) for t in seri["dates"]]
    n = len(tarih)
    kayip = -np.array([_sayi(v) for v in seri["getiri"]], dtype=float) * 100.0
    satirlar = [m for m in d["modeller"] if m["ad"] in seri["var99"] and m["ad"] in seri["var95"]]
    if n < 2 or not satirlar:
        return _fail("Geri test serisi boş.", symbol=g["symbol"])
    renkler = _gt_renkleri()
    x = [float(i) for i in range(n)]
    gorulen = {renkler.get(m["ad"]) for m in satirlar} | {renkler["_gercek"]}
    lejant = [{"ad": ad, "renk": r} for ad, r, _ in _GT_AILE if r in gorulen]
    lejant.append({"ad": "İhlal (kayıp > VaR)", "renk": _IHLAL_RENK})
    en_buyuk = float(np.nanmax(kayip)) if np.isfinite(kayip).any() else 1.0
    haller = []
    for anahtar, ad_hal in (("var99", "VaR %99 (α = %1)"), ("var95", "VaR %95 (α = %5)")):
        cizgiler = [{"ad": "Gerçekleşen kayıp (−getiri)", "x": x, "y": [0.0] * n, "z": _liste(kayip, 4),
                     "dolgu": True, "renk": renkler["_gercek"]}]
        nx: list[float] = []
        ny: list[float] = []
        nz: list[float | None] = []
        et: list[str] = []
        say = []
        for k, m in enumerate(satirlar, start=1):
            v = np.array([_sayi(u) for u in seri[anahtar][m["ad"]]], dtype=float) * 100.0
            if np.isfinite(v).any():
                en_buyuk = max(en_buyuk, float(np.nanmax(v)))
            cizgiler.append({"ad": m["etiket"], "x": x, "y": [float(k)] * n, "z": _liste(v, 4),
                             "renk": renkler.get(m["ad"], "#94a3b8")})
            ihlal = np.flatnonzero(np.isfinite(v) & np.isfinite(kayip) & (kayip > v))
            for i in ihlal:
                nx.append(float(i))
                ny.append(float(k))
                nz.append(_f(kayip[i], 4))
                et.append(f"İHLAL · {m['etiket']} · {tarih[i]} · VaR {v[i]:.2f}%")
            say.append(f"{_GT_KISA.get(m['ad'], m['ad'])} {ihlal.size}")
        hal: dict[str, Any] = {"ad": ad_hal, "cizgiler": cizgiler, "lejant": lejant[:_LEJANT_TAVAN],
                               "not": f"gösterilen {n} günde ihlal: " + " · ".join(say)}
        if nx:
            hal["noktalar"] = {"x": nx, "y": ny, "z": nz, "etiket": et, "renk": _IHLAL_RENK}
        haller.append(hal)
    notlar = [f"{d['symbol']} · {d['n_oos']} örneklem-dışı gün ({d['oos_baslangic']} → {d['bitis']}) · pencere "
              f"{d['pencere']} · her {d['yeniden']} barda yeniden uydurma · çizilen son {n} gün",
              "Testler TÜM örneklem-dışı dönemde (2B risk paneliyle aynı sayılar):"]
    for m in satirlar:
        a, b = m["var_99"], m["var_95"]
        notlar.append(f"{m['etiket']}: %99 ihlal {_yuzde_metni(a.get('oran'))} (Kupiec p {_p_metni(a.get('p_pof'))}, "
                      f"DQ p {_p_metni(a.get('p_dq'))}) · %95 ihlal {_yuzde_metni(b.get('oran'))} "
                      f"(Kupiec p {_p_metni(b.get('p_pof'))})")
    return _sahne("var_geritest", "cizgi",
                  {"x": _eksen("Tarih", "", tarih), "y": _eksen("Model", "", ["Gerçekleşen"]
                                                                + [_GT_KISA.get(m["ad"], m["ad"]) for m in satirlar]),
                   "z": _eksen("Kayıp / VaR", "%")},
                  haller, x=x, y=[float(k) for k in range(len(satirlar) + 1)],
                  z_aralik=[0.0, round(max(en_buyuk, 1e-6) * 1.02, 6)],
                  girdiler={k: g[k] for k in ("symbol", "interval", "lookback", "pencere", "yeniden", "grafik",
                                              "kaynak")},
                  notlar=notlar)


# Kuyruk olasılığı ızgarası: %0,1 … %10, log-eşit aralıklı 21 nokta; α = %1 TAM ortadadır (indeks 10) → geri testin
# %99 VaR'ıyla birebir karşılaştırılır (parite testi). EVT yalnız α ≤ k/n'de tanımlıdır (k = ⌊%10·n⌋).
_KQ_ALFA = 10.0 ** np.linspace(-3.0, -1.0, 21)
_KQ_HALLER = (("garch", "Gauss (GARCH-N)"), ("garch_t", "Student-t (GARCH-t)"), ("fhs", "FHS (GARCH + ampirik z)"),
              ("fhs_evt", "EVT (GARCH + GPD kuyruk)"), ("hs", "Tarihsel simülasyon"))


def kuyruk_var(sim: dict, alfa: float, pencere: int) -> np.ndarray:
    """Geri testin sakladığı gün başına ÖNGÖRÜ DAĞILIMININ (`risk_geritest` `sim`: normal · t · ampirik · evt) α
    kuyruğundaki VaR'ı — pozitif kayıp, getiri biriminde. Geri testin KENDİ formülleri kullanılır (`_gauss_var_es`,
    `_t_var_es`, ampirik yüzdelik, GPD tersi `gpd_cek`); α ∈ {%1, %2,5, %5}'te sonuç geri testin VaR serisiyle aynıdır.
    EVT: q_L(α) = gpd_cek(u, ξ, β, 1 − nα/k) (= `evt_kuyruk`'un kapalı formu); α > k/n → NaN (kuyruk modeli değil)."""
    from nihai.ai import risk_geritest as rg

    mu = np.asarray(sim["mu"], dtype=float)
    sig = np.asarray(sim["sigma"], dtype=float)
    tip = sim.get("tip")
    if tip == "normal":
        return rg._gauss_var_es(mu, sig, alfa)[0]
    if tip == "t":
        return rg._t_var_es(mu, sig, np.asarray(sim["nu"], dtype=float), alfa)[0]
    if tip == "ampirik":
        return -(mu + sig * np.percentile(np.asarray(sim["pencere"], dtype=float), alfa * 100.0, axis=1))
    if tip == "evt":
        n = int(pencere)
        k = int(math.floor(rg.EVT_ORAN * n))
        if k <= 0 or alfa * n > k:
            return np.full(mu.size, np.nan)
        q_l = rg.gpd_cek(np.asarray(sim["u"], dtype=float), np.asarray(sim["xi"], dtype=float),
                         np.asarray(sim["beta"], dtype=float), np.full(mu.size, 1.0 - n * alfa / k))
        return -mu + sig * q_l
    raise ValueError(f"bilinmeyen öngörü dağılımı: {tip!r}")


@_model(
    id="kuyruk_kuantil", baslik="Kuyruk Kuantil Yüzeyi (Gauss · Student-t · FHS · EVT)", grup="quant", tur="yuzey",
    veri="bar", uc="/api/quant/var_geritest", kart="/api/quant/risk",
    soru="Kuyrukta (%1'in de altında) risk modelleri ne kadar ayrışıyor — ve bu ayrışma zamanla değişiyor mu?",
    anlatim="Geri test her gün yalnız İKİ kuyruk olasılığında (%1 ve %5) VaR raporlar. Oysa her model o gün için bir "
            "dağılım öngörür: Gauss ve Student-t kapalı formdur, FHS standartlaştırılmış artıkların ampirik "
            "dağılımıdır, EVT kayıpların üst %10'una uydurulmuş Genelleştirilmiş Pareto'dur (McNeil-Frey). Bu yüzey "
            "AYNI öngörü dağılımlarını (geri testin son 250 gününde sakladıkları) %0,1–%10 arasında 21 kuyruk "
            "olasılığında okur: x = kuyruk olasılığı α, y = tarih, z = VaR (kayıp, %). Haller modellerdir ve aynı "
            "birimdedir — 'Fark' ile EVT − Gauss kuyruk açığını çiz.",
    oku="α = %1 sütunu (ortadaki) risk panelindeki %99 VaR'ın ta kendisidir. Sola doğru (α küçüldükçe) yüzeyin "
        "dikleşme hızı kuyruğun kalınlığıdır: Gauss en yavaş, Student-t (küçük ν) ve EVT (ξ > 0) en hızlı yükselir. "
        "%1'in altında modeller arası fark kalibrasyon belirsizliğidir — 500 günlük pencerede %0,1 kuantili için yalnız "
        "~0,5 gözlem vardır; bu bölge VERİYLE değil MODELLE dolar. EVT %10'un üstünde tanımlı değildir (boş hücre).",
    kaynak=["api_quant._geritest_girdisi", "api_quant._geritest_onbellek", "risk_geritest.kayan_tahmin",
            "risk_geritest._gauss_var_es", "risk_geritest._t_var_es", "risk_geritest.gpd_cek"],
    parametreler=_GT_PARAMETRE, varsayilan_lookback=2520, lookback_tavan=2520,
)
def _kur_kuyruk(g: dict) -> dict:
    aq = _aq()
    w, rr = int(g["pencere"]), int(g["yeniden"])
    girdi = aq._geritest_girdisi(g["symbol"], g["interval"], g["lookback"], g["kaynak"] == "gun_ici")
    if not girdi.get("ok"):
        return _fail(girdi.get("reason") or "Geri test girdisi kurulamadı.", symbol=g["symbol"])
    rets, rv, tarihler = girdi["rets"], girdi["rv"], girdi["tarihler"]
    if rets.size < w + 250:
        return _fail(f"Yetersiz bar ({rets.size} getiri); pencere {w} + en az 250 örneklem-dışı gün gerekir.",
                     symbol=g["symbol"])
    # Aynı seri + aynı ayar → 2B geri testle AYNI önbellek kaydı; ağır hesap kilidi uçla ortaktır.
    if not aq._AGIR_HESAP_KILIDI.acquire(blocking=False):
        return _fail("Başka bir ağır geri test sürüyor; birkaç saniye sonra yeniden deneyin.", symbol=g["symbol"])
    try:
        sonuc = aq._geritest_onbellek(rets.tobytes(), w, rr, rv.tobytes() if rv is not None else None)
    finally:
        aq._AGIR_HESAP_KILIDI.release()
    if sonuc is None:
        return _fail("Geri test kurulamadı.", symbol=g["symbol"])
    tah = sonuc["tahmin"]
    oos_tarih = [str(t)[:10] for t in tarihler[tah["t0"]:]]
    haller, notlar = [], []
    idx: np.ndarray | None = None
    k_sim = 0
    for ad, hal_ad in _KQ_HALLER:
        sim = (tah["modeller"].get(ad) or {}).get("sim")
        if not sim:
            notlar.append(f"{hal_ad}: öngörü dağılımı yok — hal çizilmedi.")
            continue
        if idx is None:
            k_sim = int(np.asarray(sim["mu"]).size)
            idx = _seyrek_indeks(k_sim, 50)
        Z = np.full((idx.size, _KQ_ALFA.size), np.nan)
        for i, a in enumerate(_KQ_ALFA):
            Z[:, i] = kuyruk_var(sim, float(a), w)[idx] * 100.0
        son = int(idx[-1])
        bilgi = ""
        if sim.get("tip") == "t":
            bilgi = f"ν (son gün) {float(np.asarray(sim['nu'])[son]):.1f}"
        elif sim.get("tip") == "evt":
            bilgi = (f"ξ (son gün) {float(np.asarray(sim['xi'])[son]):.3f} · eşik u {float(np.asarray(sim['u'])[son]):.2f}σ"
                     f" · β {float(np.asarray(sim['beta'])[son]):.3f}")
        haller.append({"ad": hal_ad, "z": _izgara(Z, 4), "birim": "%",
                       "not": (bilgi + " · " if bilgi else "") + f"son gün α = %1 VaR {Z[-1, 10]:.2f}%"})
    if not haller or idx is None:
        return _fail("Hiçbir modelin öngörü dağılımı yok.", symbol=g["symbol"])
    gunler = oos_tarih[-k_sim:]
    etik_x = ["%" + f"{100.0 * a:.3g}".replace(".", ",") for a in _KQ_ALFA]
    return _sahne("kuyruk_kuantil", "yuzey",
                  {"x": _eksen("Kuyruk olasılığı α", "", etik_x), "y": _eksen("Tarih", "", [gunler[int(t)] for t in idx]),
                   "z": _eksen("VaR (kayıp)", "%")},
                  haller, x=[float(i) for i in range(_KQ_ALFA.size)], y=[float(j) for j in range(idx.size)],
                  z_olcek="ortak", karsilastirilabilir=True,
                  isaretler=[{"x": 10.0, "y": float(idx.size - 1), "etiket": "α = %1 (geri testin %99 VaR'ı)"}],
                  girdiler={k: g[k] for k in ("symbol", "interval", "lookback", "pencere", "yeniden", "kaynak")},
                  notlar=[f"{g['symbol']} · son {k_sim} örneklem-dışı gün ({gunler[0]} → {gunler[-1]}), {idx.size} tarih "
                          f"çizildi · pencere {w} · yeniden {rr}"] + notlar)


_DCC_PENCERE_TAVAN = 252


@_model(
    id="dcc_korelasyon", baslik="DCC-GARCH Dinamik Korelasyon (tarih × varlık çifti)", grup="quant", tur="yuzey",
    veri="panel", uc="/api/quant/econometrics",
    soru="Varlık çiftlerinin korelasyonu şoklara ne hızla tepki veriyor — dinamik model kayan pencereden ne kadar ayrışıyor?",
    anlatim="Ekonometri panelindeki DCC bloğu korelasyon yolunun en çok on çiftini ayrı çizgiler olarak çizer. Bu yüzey "
            "TÜM çiftleri birlikte verir: x = tarih, y = varlık çifti, z = ρ. Üç hal aynı büyüklüktür: Engle'ın DCC-GARCH "
            "koşullu korelasyonu (2B panelle aynı `dcc_garch_fit`), aynı tarihlerde kayan pencereli Pearson ρ "
            "(Kayan Korelasyon modeliyle aynı kural) ve sabit korelasyon (CCC: standartlaştırılmış artıkların örneklem "
            "korelasyonu). 'Fark' ile DCC − Kayan ya da DCC − CCC çiz.",
    oku="DCC − CCC farkı korelasyonun ortalamasından ne zaman saptığını gösterir: stres dönemlerinde hisse çiftlerinde "
        "pozitif kırmızı bant (çeşitlendirme çöküşü). Kayan pencere şoka GEÇ ve kare dalga gibi tepki verir (şok pencereden "
        "çıkınca birden düşer); DCC üstel söner. a + b kalıcılıktır. Uyum ÖRNEKLEM İÇİDİR; kenar iddiası taşımaz.",
    kaynak=["api_quant.quant_econometrics", "econometrics.dcc_garch_fit", "api_quant._symbol_panel", "numpy.corrcoef"],
    parametreler=[_p("pencere", "Kayan pencere (bar)", 63, en_az=20, en_cok=_DCC_PENCERE_TAVAN, tip="tam")],
    varsayilan_lookback=900,
)
def _kur_dcc(g: dict) -> dict:
    from nihai.ai import econometrics as ec

    got, err = _aq()._symbol_panel(g["semboller"] or _PANEL_VARSAYILAN, g["interval"], g["lookback"], min_rows=260)
    if got is None:
        return err or _fail("Panel kurulamadı.")
    fit = _aq()._guard(ec.dcc_garch_fit, got["rets"])
    if not fit:
        return _fail("DCC uyumu kurulamadı (T ≥ 250 ve N ≥ 2 gerekir).")
    yol = np.asarray(fit["corr_path"], dtype=float)                 # (T, çift)
    T, P = yol.shape
    rets = np.asarray(got["rets"], dtype=float)[-T:]
    tarihler = got["dates"][-T:]
    adlar = list(got["names"])
    N = len(adlar)
    w = int(g["pencere"])
    if T < _DCC_PENCERE_TAVAN + 5:
        return _fail(f"Ortak getiri sayısı ({T}) en uzun kayan pencereden ({_DCC_PENCERE_TAVAN}) kısa.")
    # Tarih ızgarası pencereden BAĞIMSIZ başlar (en uzun pencere 252 bar) → pencere taraması aynı tarihleri karşılaştırır.
    idx = _seyrek_indeks(T, max(2, min(120, _IZGARA_TAVAN // (3 * P))), _DCC_PENCERE_TAVAN - 1)
    iu = np.triu_indices(N, 1)                                      # `pairs` ile aynı sıra (i < j, satır öncelikli)
    kayan = np.full((P, idx.size), np.nan)
    for c, t in enumerate(idx):
        with np.errstate(invalid="ignore", divide="ignore"):
            R = np.corrcoef(rets[int(t) - w + 1:int(t) + 1].T)
        kayan[:, c] = R[iu]
    qb = np.asarray(fit["Qbar"], dtype=float)
    dq = np.sqrt(np.diag(qb))
    ccc = (qb / np.outer(dq, dq))[iu]
    etik_c = [f"{adlar[i]}–{adlar[j]}" for i, j in fit["pairs"]]
    return _sahne("dcc_korelasyon", "yuzey",
                  {"x": _eksen("Tarih", "", [_tarih_etiketi(tarihler[int(t)], g["interval"]) for t in idx]),
                   "y": _eksen("Varlık çifti", "", etik_c), "z": _eksen("Korelasyon ρ")},
                  [{"ad": "DCC-GARCH koşullu ρ(t)", "z": _izgara(yol[idx].T, 4)},
                   {"ad": f"Kayan {w} bar Pearson ρ", "z": _izgara(kayan, 4)},
                   {"ad": "Sabit korelasyon (CCC)", "z": _izgara(np.repeat(ccc[:, None], idx.size, axis=1), 4)}],
                  x=[float(i) for i in range(idx.size)], y=[float(k) for k in range(P)], z_olcek="ortak",
                  z_aralik=[-1.0, 1.0], renk="iki_yonlu", karsilastirilabilir=True,
                  girdiler={"semboller": ",".join(adlar), "interval": g["interval"], "lookback": g["lookback"],
                            "pencere": w},
                  notlar=[f"{N} varlık · {P} çift · {T} ortak getiri · DCC a = {float(fit['a']):.4f}, b = "
                          f"{float(fit['b']):.4f} (kalıcılık {float(fit['a']) + float(fit['b']):.4f}) · LR(CCC'ye karşı) "
                          f"{float(fit['lr_vs_ccc']):.1f} (tanısal; a = 0 sınırında χ² kalibre değil)"]
                  + ([f"eksik: {', '.join(got['missing'])}"] if got.get("missing") else []))


@_model(
    id="dalgacik_olcek", baslik="Dalgacık Ölçek Ayrışımı (Haar MODWT: tarih × ölçek)", grup="quant", tur="yuzey",
    veri="bar", uc="/api/quant/econometrics",
    soru="Getirinin hareketi hangi zaman ölçeğinde yoğunlaşıyor — bir şok önce günlük gürültüde mi, aylık salınımda mı?",
    anlatim="Ekonometri panelindeki dalgacık bloğu MODWT çok çözünürlüklü ayrışımın detay serilerini ayrı çizgiler olarak "
            "verir: getiri = D₁ + D₂ + … + D_J + düzgün bileşen. Bu yüzey aynı detayları tek yüzeyde dizer (bir "
            "'ölçek-zaman' haritası): x = tarih, y = ölçek (2–4 bar, 4–8 bar … dönemli salınımlar), z = o ölçeğin "
            "katkısı (getiri %). İkinci hal aynı katkının karesidir (yerel enerji; 2B paneldeki enerji payı ise Wⱼ katsayılarından hesaplanır, ikisi eşit değildir).",
    oku="Kısa ölçeklerde (alt satırlar) enerji her zaman vardır — günlük gürültü. Bir stres döneminde enerjinin UZUN "
        "ölçeklere (üst satırlar) taşınması oynaklığın kalıcılaştığını söyler. MODWT DÖNGÜSELDİR (sıfır fazlı): son "
        "barların katsayıları serinin başıyla sarılır → yüzeyin SAĞ kenarı (bugün) GELECEĞİ GÖRMÜŞ gibidir; bu bir "
        "tanı aracıdır, sinyal değildir (2B panel de `causal: false` taşır).",
    kaynak=["api_quant.quant_econometrics", "econometrics.modwt_mra", "quant_math.log_returns"],
    parametreler=[_p("gun", "Gösterilen bar", 250, en_az=60, en_cok=1000, tip="tam")],
    varsayilan_lookback=900,
)
def _kur_dalgacik(g: dict) -> dict:
    from nihai.ai import econometrics as ec
    from nihai.ai import quant_math as qm

    tek = _aq()._ohlc(g["symbol"], g["interval"], g["lookback"])
    if tek is None or tek["close"].size < 300:
        return _fail(f"{g['symbol']} için ≥300 bar gerekir.", symbol=g["symbol"])
    rets = qm.log_returns(tek["close"])
    mra = _aq()._guard(ec.modwt_mra, rets)
    if not mra:
        return _fail("MODWT ayrışımı kurulamadı.", symbol=g["symbol"])
    D = np.asarray(mra["D"], dtype=float) * 100.0                  # (J, n) getiri yüzdesi
    J, n = D.shape
    m = min(int(g["gun"]), n)
    idx = _seyrek_indeks(m, 250)
    Dg = D[:, n - m:][:, idx]
    tarih = tek["dates"][-m:]
    etik_y = [f"{2 ** (j + 1)}–{2 ** (j + 2)} bar" for j in range(J)]
    pay = np.sum(Dg ** 2, axis=1)
    pay = pay / pay.sum() if pay.sum() > 0 else pay
    baskin = int(np.argmax(pay)) if pay.size else 0
    return _sahne("dalgacik_olcek", "yuzey",
                  {"x": _eksen("Tarih", "", [_tarih_etiketi(tarih[int(t)], g["interval"]) for t in idx]),
                   "y": _eksen("Ölçek (salınım dönemi)", "", etik_y), "z": _eksen("Katkı")},
                  [{"ad": "Detay katsayısı Dⱼ (getiri katkısı)", "z": _izgara(Dg, 5), "renk": "iki_yonlu", "birim": "%"},
                   {"ad": "Yerel enerji Dⱼ²", "z": _izgara(Dg ** 2, 6), "renk": "sirali", "birim": "%²",
                    "not": f"gösterilen dönemde Dⱼ² toplamının en büyük payı: {etik_y[baskin]} (%{100 * pay[baskin]:.0f})"}],
                  x=[float(i) for i in range(idx.size)], y=[float(j) for j in range(J)],
                  girdiler={k: g[k] for k in ("symbol", "interval", "lookback", "gun")},
                  notlar=[f"{g['symbol']} · {n} getiri · {J} ölçek · gösterilen son {m} bar ({idx.size} sütun) · "
                          "döngüsel MODWT: sağ kenar nedensel DEĞİL"])


_AILE_AD = {"tsmom": "TSMOM", "ewmac": "EWMAC", "kirilim": "Kırılım (Donchian)", "birlesik": "Birleşik tahmin",
            "kesitsel": "Kesitsel momentum", "donus": "Kısa vade dönüş", "yuksek52": "52 hafta zirvesi"}


@_model(
    id="sinyal_aileleri", baslik="Quant Sinyal Aileleri (tarih × evren, 7 aile)", grup="quant", tur="yuzey",
    veri="gunluk", uc="/api/quant/aileler",
    soru="Yedi quant sinyal ailesi evrenin hangi kısmında, ne zaman uzun/kısa diyor — aileler birbirine ne kadar benziyor?",
    anlatim="Sinyal aileleri paneli seçili sembolün yedi aile skorunu ZAMAN içinde, evrenin yalnız BUGÜNKÜ tablosunu "
            "gösterir. Bu yüzey ikisini birleştirir: x = tarih, y = evrendeki sembol (canlı odak listesi + seçili "
            "sembol; bugünkü EWMAC skoruna göre sıralı — 2B tabloyla aynı sıra), z = aile skoru. Her hal bir ailedir; "
            "turuncu çizgi seçili sembolün satırıdır ve 2B panelin aile grafiğinin ta kendisidir.",
    oku="Kırmızı = uzun, mavi = kısa eğilimi. Trend aileleri (TSMOM, EWMAC, kırılım) evrende geniş yatay bantlar çizer "
        "(rejim boyunca aynı yön); kesitsel aileler her gün evren içi SIRADIR, bu yüzden her tarihte kırmızı ve mavi "
        "dengelidir. Haller farklı ölçeklerdedir (TSMOM ±1, EWMAC sürekli). Tur-122 karnesinde hiçbir aile EWMAC'ı "
        "geçmedi; bu yüzey bir öneri DEĞİLDİR — canlı emir yolu değişmez.",
    kaynak=["api_quant.quant_aileler", "api_quant._aile_paneli", "signals.quant_aileler.panel_skorlari"],
    parametreler=[_p("gecmis", "Gösterilen gün", 250, en_az=20, en_cok=1000, tip="tam")],
    varsayilan_lookback=600,
)
def _kur_aileler(g: dict) -> dict:
    from nihai.signals import quant as qq
    from nihai.signals import quant_aileler as qa

    pan = _aq()._aile_paneli(g["symbol"], g["lookback"])
    if not pan.get("ok"):
        return _fail(pan.get("reason") or "Aile paneli kurulamadı.", symbol=g["symbol"])
    sym, idx, semboller, C = pan["sym"], pan["idx"], pan["semboller"], pan["C"]
    T, N = len(idx), len(semboller)
    if N < 2:
        return _fail("Evren tek sembol (canlı odak listesi okunamadı ya da boş) — yüzey için en az 2 sembol gerekir.",
                     symbol=g["symbol"])
    skor = {a: qa.panel_skorlari(C, a) for a in qa.AILELER}
    son = T - 1

    def sira_anahtari(k: int) -> float:
        v = _f(float(skor["ewmac"][son, k]), 3)
        return -(v if v is not None else -9.0)
    sira = sorted(range(N), key=sira_anahtari)                       # 2B tablonun sırası (kararlı sıralama)
    gg = max(20, min(int(g["gecmis"]), T - qq.MIN_BAR))
    en_cok = max(2, min(120, _IZGARA_TAVAN // max(1, N * len(qa.AILELER))))
    t_idx = (T - gg) + _seyrek_indeks(gg, en_cok)
    j_sym = sira.index(semboller.index(sym))
    xs = [float(c) for c in range(t_idx.size)]
    haller = []
    for a in qa.AILELER:
        Z = np.asarray(skor[a], dtype=float)[t_idx][:, sira].T        # sembol × tarih
        bugun = np.asarray(skor[a], dtype=float)[son]
        bugun = bugun[np.isfinite(bugun)]
        uzun = f"evrende uzun payı %{100.0 * float(np.mean(bugun > 0)):.0f}" if bugun.size else "evren ölçülemedi"
        haller.append({"ad": _AILE_AD.get(a, a), "z": _izgara(Z, 4), "renk": "iki_yonlu",
                       "not": f"{qa.AILE_ACIKLAMA.get(a, a)} · bugün {sym} {_p_metni(Z[j_sym, -1])} · {uzun}",
                       "ek_cizgiler": [{"ad": f"{sym} (2B aile grafiği)", "x": xs, "y": [float(j_sym)] * len(xs),
                                        "z": _liste(Z[j_sym], 4)}]})
    return _sahne("sinyal_aileleri", "yuzey",
                  {"x": _eksen("Tarih", "", [str(idx[int(t)].date()) for t in t_idx]),
                   "y": _eksen("Sembol (bugünkü EWMAC sırası)", "", [semboller[k] for k in sira]),
                   "z": _eksen("Aile skoru")},
                  haller, x=xs, y=[float(j) for j in range(N)],
                  girdiler={k: g[k] for k in ("symbol", "lookback", "gecmis")},
                  notlar=[f"evren {N} sembol (canlı odak + {sym}) · son {gg} gün, {t_idx.size} tarih çizildi · "
                          f"tarih {str(idx[son].date())}"]
                  + ([f"eksik: {', '.join(pan['eksik'][:20])}"] if pan.get("eksik") else []))


# ===========================================================================
# Tur-197 — OPSİYON MASASI (Tur-196) modellerinin 3B hâli: erken kullanım, model sapması, strateji, zincir bulutu
# ===========================================================================
_OPS_S = 100.0                       # normalize spot: K/S ve K/Z bu ölçekte (Opsiyon Masası formunun varsayılanı)
_OPS_TIP = [["c", "Call"], ["p", "Put"]]


def _ops_gunler(gmax: float, n: int) -> np.ndarray:
    return np.round(np.linspace(7.0, float(gmax), n), 1)


def _crr_ort(s: float, k: float, t: float, r: float, q: float, sg: float, kd: str, amerikan: bool,
             adim: int) -> float | None:
    """`/api/opsiyon/fiyatla` ile AYNI kural: n ve n+1 adımlı CRR'nin ortalaması (çift/tek salınımı sönümlenir)."""
    from nihai.ai import opsiyon_degerleme as od

    a = _aq()._guard(od.crr_binom, s, k, t, r, q, sg, kd, amerikan, adim)
    b = _aq()._guard(od.crr_binom, s, k, t, r, q, sg, kd, amerikan, adim + 1)
    return None if a is None or b is None else 0.5 * (a + b)


_OPS_ORTAK_P = [_p("sigma", "Oynaklık σ", 0.25, en_az=0.05, en_cok=1.5, adim=0.05),
                _p("r", "Faiz r", 0.04, en_az=0.0, en_cok=0.20, adim=0.005)]


@_model(
    id="erken_kullanim", baslik="Amerikan Erken Kullanım Primi (spot × vade)", grup="quant", tur="yuzey", veri="saf",
    uc="/api/opsiyon/fiyatla",
    soru="Amerikan opsiyonun erken kullanım hakkı ne zaman, ne kadar değerli — ve hangi spot'ta kullanmak optimal?",
    anlatim="Opsiyon Masası'nın fiyatlama kartı tek kontrat için CRR binom ağacının Amerikan ve Avrupa fiyatını ve farkını "
            "(erken kullanım primi) verir. Bu yüzey aynı hesabı spot × vade ızgarasında tekrarlar (K = 100): x = spot, "
            "y = vadeye kalan gün, z = Amerikan − Avrupa ($). Put hali derin ITM'de yükselen bir sırt çizer; call hali "
            "yalnız temettü verimi q > 0 iken sıfırdan ayrılır. Turuncu çizgi erken kullanım SINIRIDIR: o vadede Amerikan "
            "fiyatın içsel değere eşitlendiği, yani hemen kullanmanın beklemekten iyi olduğu sınır spot.",
    oku="Temettüsüz call'da yüzey düzdür (sıfır): erken kullanmak hiçbir zaman optimal değildir (Merton 1973). Put'ta prim "
        "faiz r büyüdükçe büyür (strike'ı erken almak faiz kazandırır), call'da q büyüdükçe (temettüyü yakalamak için). "
        "Sınır çizgisi ızgara çözünürlüğündedir (2,5 $); CRR n ve n+1 adım ortalamasıdır (2B kartla aynı kural). Model "
        "fiyatıdır, piyasa kotasyonu değildir.",
    kaynak=["opsiyon_degerleme.crr_binom", "api_opsiyon.opsiyon_fiyatla"],
    parametreler=_OPS_ORTAK_P + [_p("q", "Temettü verimi q", 0.05, en_az=0.0, en_cok=0.20, adim=0.005),
                                 _p("gmax", "En uzun vade (gün)", 365, en_az=30, en_cok=1095, tip="tam"),
                                 _p("adim", "Ağaç adımı (n)", 100, en_az=25, en_cok=300, tip="tam")],
)
def _kur_erken(g: dict) -> dict:
    spot = np.arange(60.0, 140.0 + 1e-9, 2.5)
    kk = _OPS_S
    gunler = _ops_gunler(g["gmax"], 15)
    haller, notlar = [], []
    for kd, ad in (("p", "Put: Amerikan − Avrupa"), ("c", "Call: Amerikan − Avrupa")):
        Z = np.full((gunler.size, spot.size), np.nan)
        am_f = np.full_like(Z, np.nan)
        for j, gun in enumerate(gunler):
            t = float(gun) / 365.0
            for i, s in enumerate(spot):
                am = _crr_ort(float(s), kk, t, g["r"], g["q"], g["sigma"], kd, True, int(g["adim"]))
                av = _crr_ort(float(s), kk, t, g["r"], g["q"], g["sigma"], kd, False, int(g["adim"]))
                if am is not None and av is not None:
                    Z[j, i], am_f[j, i] = am - av, am
        # Erken kullanım bölgesi: Amerikan fiyat = içsel değer (ağacın kökünde max(devam, içsel) = içsel).
        icsel = (kk - spot) if kd == "p" else (spot - kk)
        sx, sy, sz = [], [], []
        for j in range(gunler.size):
            bolge = np.flatnonzero(np.isfinite(am_f[j]) & (icsel > 0) & (am_f[j] - icsel <= 1e-6 * kk))
            if bolge.size:
                i = int(bolge.max()) if kd == "p" else int(bolge.min())
                sx.append(float(spot[i]))
                sy.append(float(gunler[j]))
                sz.append(_f(Z[j, i], 6))
        hal: dict[str, Any] = {"ad": ad, "z": _izgara(Z, 6), "birim": "$", "renk": _oto_renk(Z)}
        if len(sx) >= 2:
            hal["ek_cizgiler"] = [{"ad": "erken kullanım sınırı", "x": sx, "y": sy, "z": sz}]
        en = np.nanmax(Z) if np.isfinite(Z).any() else float("nan")
        hal["not"] = (f"en büyük prim {en:.3f} $" if math.isfinite(en) else "ölçülemedi") + (
            f" · sınır {len(sx)}/{gunler.size} vadede ızgaraya düştü" if sx else " · ızgarada erken kullanım bölgesi yok")
        haller.append(hal)
    if g["q"] == 0:
        notlar.append("q = 0: temettüsüz call'da erken kullanım hiç optimal değildir → call yüzeyi sıfırdır (ağaç "
                      "ayrıklaştırma gürültüsü dışında).")
    return _sahne("erken_kullanim", "yuzey",
                  {"x": _eksen("Spot (S)", "$"), "y": _eksen("Vadeye kalan", "gün"),
                   "z": _eksen("Erken kullanım primi", "$")},
                  haller, x=_liste(spot, 4), y=_liste(gunler, 2), karsilastirilabilir=True,
                  isaretler=[{"x": kk, "y": float(gunler[0]), "etiket": "K = 100"}],
                  girdiler={k: g[k] for k in ("sigma", "r", "q", "gmax", "adim")},
                  notlar=[f"K = 100 · σ {g['sigma']:g} · r {g['r']:g} · q {g['q']:g} · CRR {g['adim']} ve "
                          f"{g['adim'] + 1} adım ortalaması"] + notlar)


@_model(
    id="model_sapmasi", baslik="Fiyatlama Modellerinin BSM'den Sapması (strike × vade)", grup="quant", tur="yuzey",
    veri="saf", uc="/api/opsiyon/fiyatla",
    soru="Stokastik oynaklık, sıçrama, normal dağılım ve erken kullanım varsayımları fiyatı hangi strike ve vadede, ne "
         "yönde değiştiriyor?",
    anlatim="Fiyatlama kartı aynı kontratı dokuz modelle fiyatlar ve 'model − BSM' farkını tek kontrat için çizer. Bu "
            "yüzey aynı farkı strike × vade ızgarasında verir (S = 100): x = K/S, y = vadeye kalan gün, z = model − BSM "
            "($). Dört hal dört varsayımdır: Heston (stokastik oynaklık, v₀ = θ = σ²), Merton (lognormal sıçramalar), "
            "Bachelier (normal dağılım, σ_N = σ·F ile ATM'de eşleştirilmiş) ve CRR Amerikan (erken kullanım + ağaç). "
            "Parametreler 2B kartla aynıdır.",
    oku="Heston'da negatif ρ düşük strike'ları (OTM put / ITM call) pahalandırır, yüksek strike'ları ucuzlatır — "
        "gülümsemenin çarpıklığı. Merton'da negatif μ_J kuyruğu kalınlaştırır: kanatlar BSM'den pahalıdır. Bachelier "
        "ATM'de sıfırdır, kanatlarda lognormalden ayrılır. Farklar modelin VARSAYIMIDIR; 'doğru' fiyat piyasanınkidir.",
    kaynak=["api_opsiyon.opsiyon_fiyatla", "opsiyon_degerleme.bsm_price", "opsiyon_degerleme.merton_jump_price",
            "opsiyon_degerleme.bachelier_price", "opsiyon_degerleme.crr_binom", "advanced_math.carr_madan_fft_price"],
    parametreler=[_p("kind", "Tip", "c", secenekler=_OPS_TIP)] + _OPS_ORTAK_P + [
        _p("q", "Temettü verimi q", 0.0, en_az=0.0, en_cok=0.20, adim=0.005),
        _p("gmax", "En uzun vade (gün)", 365, en_az=30, en_cok=1095, tip="tam"),
        _p("heston_kappa", "Heston κ", 1.5, en_az=0.1, en_cok=10.0, adim=0.1),
        _p("heston_volvol", "Heston ξ (vol-of-vol)", 0.5, en_az=0.05, en_cok=2.0, adim=0.05),
        _p("heston_rho", "Heston ρ", -0.7, en_az=-0.99, en_cok=0.99, adim=0.05),
        _p("merton_lam", "Merton λ (yılda sıçrama)", 0.5, en_az=0.0, en_cok=10.0, adim=0.1),
        _p("merton_mu", "Merton μ_J", -0.05, en_az=-0.5, en_cok=0.5, adim=0.01),
        _p("merton_sigma", "Merton σ_J", 0.10, en_az=0.0, en_cok=1.0, adim=0.01),
        _p("adim", "Ağaç adımı (n)", 100, en_az=25, en_cok=300, tip="tam")],
)
def _kur_model_sapmasi(g: dict) -> dict:
    from nihai.ai import advanced_math as am
    from nihai.ai import opsiyon_degerleme as od

    s, kd, sg, r, q = _OPS_S, g["kind"], g["sigma"], g["r"], g["q"]
    mon = np.round(np.linspace(0.70, 1.30, 25), 4)
    ks = s * mon
    gunler = _ops_gunler(g["gmax"], 12)
    Zh, Zm, Zb, Zc = (np.full((gunler.size, ks.size), np.nan) for _ in range(4))
    prm = {"kappa": float(g["heston_kappa"]), "theta": sg * sg, "sigma": float(g["heston_volvol"]),
           "rho": float(g["heston_rho"]), "v0": sg * sg}
    for j, gun in enumerate(gunler):
        t = float(gun) / 365.0
        hc = _aq()._guard(am.carr_madan_fft_price, s * math.exp(-q * t), ks, r, t, prm)
        fwd = s * math.exp((r - q) * t)
        for i, k in enumerate(ks):
            k = float(k)
            bsm = od.bsm_price(s, k, t, r, q, sg, kd)
            if bsm is None:
                continue
            if hc is not None and len(hc) == ks.size and _f(hc[i]) is not None:
                c0 = float(hc[i])
                hf = c0 if kd == "c" else c0 - s * math.exp(-q * t) + k * math.exp(-r * t)   # parite (2B ile aynı)
                Zh[j, i] = hf - bsm
            mj = _aq()._guard(od.merton_jump_price, s, k, t, r, q, sg, g["merton_lam"], g["merton_mu"],
                              g["merton_sigma"], kd)
            if mj is not None:
                Zm[j, i] = mj - bsm
            ba = _aq()._guard(od.bachelier_price, s, k, t, r, q, sg * fwd, kd)
            if ba is not None:
                Zb[j, i] = ba - bsm
            ca = _crr_ort(s, k, t, r, q, sg, kd, True, int(g["adim"]))
            if ca is not None:
                Zc[j, i] = ca - bsm
    haller = []
    for ad, Z in (("Heston − BSM", Zh), ("Merton sıçrama − BSM", Zm), ("Bachelier − BSM", Zb),
                  ("CRR Amerikan − BSM", Zc)):
        if not np.isfinite(Z).any():
            continue
        haller.append({"ad": ad, "z": _izgara(Z, 6), "birim": "$", "renk": _oto_renk(Z)})
    if not haller:
        return _fail("Hiçbir model bu girdilerle fiyatlanamadı.")
    tur_ad = "call" if kd == "c" else "put"
    return _sahne("model_sapmasi", "yuzey",
                  {"x": _eksen("Strike / spot (K/S)"), "y": _eksen("Vadeye kalan", "gün"),
                   "z": _eksen("Model − BSM", "$")},
                  haller, x=_liste(mon, 4), y=_liste(gunler, 2), karsilastirilabilir=True,
                  isaretler=[{"x": 1.0, "y": float(gunler[0]), "etiket": "ATM (K = S)"}],
                  girdiler={k: g[k] for k in ("kind", "sigma", "r", "q", "gmax", "heston_kappa", "heston_volvol",
                                              "heston_rho", "merton_lam", "merton_mu", "merton_sigma", "adim")},
                  notlar=[f"{tur_ad} · S = 100 · σ {sg:g} · r {r:g} · q {q:g} · Heston κ {g['heston_kappa']:g}, ξ "
                          f"{g['heston_volvol']:g}, ρ {g['heston_rho']:g} · Merton λ {g['merton_lam']:g}, μ_J "
                          f"{g['merton_mu']:g}, σ_J {g['merton_sigma']:g} · CRR {g['adim']}/{g['adim'] + 1} adım"])


# Opsiyon Masası strateji şablonları (`opsSablon` tablosu, web_dashboard.html) — node testi iki tabloyu karşılaştırır.
_STRATEJI_SABLON = [["long_call", "Uzun call"], ["long_put", "Uzun put"],
                    ["covered_call", "Örtülü call (hisse + kısa call)"], ["protective_put", "Koruyucu put (hisse + uzun put)"],
                    ["bull_call", "Boğa call yayılımı"], ["bear_put", "Ayı put yayılımı"], ["straddle", "Uzun straddle"],
                    ["strangle", "Uzun strangle"], ["short_strangle", "Kısa strangle"], ["iron_condor", "Demir kondor"],
                    ["butterfly", "Call kelebeği"], ["takvim", "Takvim yayılımı (call)"]]
_VOL_SOKLARI = (-0.10, -0.05, 0.0, 0.05, 0.10)      # 2B senaryo ısı haritasının vol kaymalarıyla AYNI


def _js_round(x: float) -> float:
    """JS `Math.round` (yarım yukarı); Python `round` yarımda çifte yuvarlar ve şablon kanadını değiştirirdi."""
    return float(math.floor(x + 0.5))


def _ops_adim(s: float) -> float:
    return 0.5 if s < 25 else 1.0 if s < 100 else 2.5 if s < 250 else 5.0


def strateji_bacaklari(sablon: str, genislik: float, gun: float, s: float = _OPS_S, k: float = _OPS_S) -> list[dict]:
    """Opsiyon Masası şablonunun bacakları (pano `opsSablon` ile aynı: kanat w = genişlik % · S strike adımına yuvarlı)."""
    adim = _ops_adim(s)
    w = max(adim, _js_round((s * genislik / 100.0) / adim) * adim)
    k0 = _js_round(k / adim) * adim
    # Tur-199 (16O-2): geniş kanatta (ör. %60 × 2) alt strike sıfır/negatif çıkıp strateji ucunu 422'ye düşürüyordu →
    # alt kanat en az bir strike adımı (pano `opsSablon` aynı `Math.max(adim, …)` tabanını kullanır).
    alt1, alt2 = max(adim, k0 - w), max(adim, k0 - 2 * w)

    def b(tip: str, yon: str, kk: float, adet: float = 1, g: float | None = None) -> dict:
        return {"tip": tip, "yon": yon, "adet": adet, "k": kk, "gun": g}

    def h(yon: str) -> dict:
        return {"tip": "s", "yon": yon, "adet": 100, "k": None, "gun": None}
    tablo = {
        "long_call": [b("c", "al", k0)], "long_put": [b("p", "al", k0)],
        "covered_call": [h("al"), b("c", "sat", k0 + w)], "protective_put": [h("al"), b("p", "al", alt1)],
        "bull_call": [b("c", "al", k0), b("c", "sat", k0 + w)], "bear_put": [b("p", "al", k0), b("p", "sat", alt1)],
        "straddle": [b("c", "al", k0), b("p", "al", k0)], "strangle": [b("p", "al", alt1), b("c", "al", k0 + w)],
        "short_strangle": [b("p", "sat", alt1), b("c", "sat", k0 + w)],
        "iron_condor": [b("p", "al", alt2), b("p", "sat", alt1), b("c", "sat", k0 + w), b("c", "al", k0 + 2 * w)],
        "butterfly": [b("c", "al", alt1), b("c", "sat", k0, 2), b("c", "al", k0 + w)],
        "takvim": [b("c", "sat", k0, 1, gun), b("c", "al", k0, 1, 2 * gun)],
    }
    return [dict(x) for x in tablo[sablon]]


@_model(
    id="strateji_kz", baslik="Opsiyon Stratejisi K/Z Yüzeyi (spot × geçen gün × oynaklık şoku)", grup="quant",
    tur="yuzey", veri="saf", uc="/api/opsiyon/strateji",
    soru="Bir opsiyon stratejisinin kâr/zararı spot, zaman ve oynaklıkla BİRLİKTE nasıl değişir — zaman kimin lehine?",
    anlatim="Strateji kurucu ufuktaki ödeme eğrisini ve iki kaba senaryo ısı haritasını (spot × anlık vol şoku, spot × "
            "zaman; 11 × 5 hücre) çizer. Bu yüzey AYNI değerleyiciyi (`strateji_degerle`) ince bir ızgarada okur: x = "
            "spot (±%30), y = bugünden itibaren geçen gün (0 → ufuk), z = pozisyonun K/Z'si ($, 100'lük kontrat). Haller "
            "anlık oynaklık şoklarıdır (−10 … +10 puan; 2B ısı haritasıyla aynı) ve oynatılabilir: yüzeyin vol ile "
            "bükülmesi pozisyonun vegasıdır, y yönündeki eğimi thetası. Şablonlar Opsiyon Masası'ndakilerle aynıdır.",
    oku="Ufuk kenarı (en arkadaki kesit) vade sonu ödeme eğrisidir; bugün kenarı (öndeki) anlık değerdir. Kısa opsiyon "
        "pozisyonlarında (kondor, kısa strangle) yüzey zamanla YÜKSELİR ama kanatlarda çöker; 'Fark' ile σ +5 − σ şoksuz "
        "vega K/Z yüzeyini çiz. Primler BSM model fiyatıdır (zincir kotasyonu değil); işaretli noktalar ufuktaki "
        "başabaşlardır. KARAR-DIŞI: emir üretmez.",
    kaynak=["opsiyon_degerleme.strateji_degerle", "api_opsiyon.opsiyon_strateji", "opsiyon_degerleme.bsm_vec"],
    parametreler=[_p("sablon", "Strateji", "iron_condor", secenekler=_STRATEJI_SABLON),
                  _p("genislik", "Kanat aralığı %", 5, en_az=1, en_cok=50, tip="tam")] + _OPS_ORTAK_P + [
        _p("q", "Temettü verimi q", 0.0, en_az=0.0, en_cok=0.20, adim=0.005),
        _p("gun", "Vade (gün)", 30, en_az=5, en_cok=365, tip="tam")],
)
def _kur_strateji(g: dict) -> dict:
    from nihai.ai import opsiyon_degerleme as od

    bacak = strateji_bacaklari(g["sablon"], float(g["genislik"]), float(g["gun"]))
    for b in bacak:
        if b["tip"] == "s":
            b["prim"] = _OPS_S                  # pano: hisse bacağı spot'tan girer
    ufuk = min(float(b["gun"] or g["gun"]) for b in bacak if b["tip"] != "s")
    soklar = np.round(np.linspace(-0.30, 0.30, 61), 4)
    gunler = np.round(np.linspace(0.0, ufuk, 17), 2)
    r_ = _aq()._guard(od.strateji_degerle, bacak, s=_OPS_S, r=g["r"], q=g["q"], sigma=g["sigma"], gun=float(g["gun"]),
                      yuzey=(soklar, gunler, _VOL_SOKLARI))
    if not r_ or "yuzey" not in r_:
        return _fail("Strateji değerlenemedi (girdileri kontrol edin).")
    spot = _OPS_S * (1.0 + soklar)
    haller = []
    for k, dv in enumerate(_VOL_SOKLARI):
        ad = "σ şoksuz" if dv == 0 else f"σ {100 * dv:+.0f} puan"
        haller.append({"ad": ad, "z": _izgara(np.asarray(r_["yuzey"][k], dtype=float), 2), "birim": "$"})
    isaret = [{"x": _f(be, 4), "y": float(gunler[-1]), "etiket": f"başabaş {be:.2f}"}
              for be in r_["basabas"] if spot[0] <= be <= spot[-1]]
    rn = r_.get("risk_notr") or {}
    ad_s = dict(_STRATEJI_SABLON)[g["sablon"]]
    kar = "sınırsız" if r_["sinirsiz_kar"] else f"{r_['en_cok_kar']:.0f} $"
    zarar = "sınırsız" if r_["sinirsiz_zarar"] else f"{r_['en_cok_zarar']:.0f} $"
    bacak_metni = " · ".join(f"{b['yon']} {b['adet']:g} {'hisse' if b['tip'] == 's' else b['tip'].upper()}"
                             + ("" if b["tip"] == "s" else f" K{b['k']:g}") + (f" ({b['gun']:g} g)" if b.get("gun") else "")
                             for b in bacak)
    return _sahne("strateji_kz", "yuzey",
                  {"x": _eksen("Spot (S)", "$"), "y": _eksen("Bugünden geçen", "gün"), "z": _eksen("Kâr / zarar", "$")},
                  haller, x=_liste(spot, 4), y=_liste(gunler, 2), hal_kipi="zaman", z_olcek="ortak",
                  renk="iki_yonlu", karsilastirilabilir=True, isaretler=isaret,
                  girdiler={k: g[k] for k in ("sablon", "genislik", "sigma", "r", "q", "gun")},
                  notlar=[f"{ad_s}: {bacak_metni} · S = 100 · ufuk {ufuk:g} gün",
                          f"net prim {r_['net_prim']:.2f} $ ({r_['borc_alacak']}) · en çok kâr {kar} · en çok zarar "
                          f"{zarar} · risk-nötr P(kâr) {100 * float(rn.get('p_kar') or 0):.1f}%",
                          "Primler BSM model fiyatıdır (σ girdisiyle); zincir kotasyonu kullanılmaz."])


def _ops_api():
    from nihai.web import api_opsiyon
    return api_opsiyon


@_model(
    id="zincir_bulutu", baslik="Opsiyon Zinciri Bulutu (log-moneyness × vade, gerçek kotasyon)", grup="quant",
    tur="nokta", veri="zincir", uc="/api/opsiyon/zincir",
    soru="Zincirin tamamında piyasa oynaklığı nasıl dağılmış — hangi strike/vadede kotasyon kendi gülümsemesinden ya da "
         "oynaklık tahmininden ayrılıyor?",
    anlatim="Zincir tarayıcı TEK vadeyi satır satır tarar. Bu bulut aynı taramayı (2B uçla aynı `opsiyon_zincir`) birden "
            "çok vade için koşar ve her OTM kotasyonu bir nokta olarak koyar: x = log-moneyness ln(K/F), y = vadeye kalan "
            "gün, z = haldeki büyüklük. Üç hal: orta fiyattan örtük oynaklık (turuncu çizgiler vadenin kendi SVI "
            "gülümsemesi), IV − referans oynaklık tahmini (pozitif = tahmine göre pahalı) ve IV − kendi SVI yüzeyi "
            "(aynı vadedeki diğer strike'lardan sapma).",
    oku="Noktalar yalnız OTM tarafıdır (K < F put, K ≥ F call) — gülümseme kartıyla aynı kural. 'IV − referans' pozitifken "
        "prim tahmine göre pahalıdır ama projenin ölçümüne göre bu SATMANIN kâr ettireceği anlamına gelmez (VRP "
        "zamanlanamıyor; EDGE §28). Kendi yüzeyinden büyük sapma çoğu zaman bayat/hatalı kotasyondur. Seans dışında "
        "kotasyonlar bayattır.",
    kaynak=["api_opsiyon.opsiyon_zincir", "opsiyon_degerleme.bsm_implied_vol", "options_math.svi_fit"],
    parametreler=[_p("vade_sayisi", "Vade sayısı", 6, en_az=2, en_cok=10, tip="tam"),
                  _p("en_cok_gun", "En uzun vade (gün)", 400, en_az=14, en_cok=1100, tip="tam"),
                  _p("bant", "Strike bandı (± spot oranı)", 0.30, en_az=0.05, en_cok=1.0, adim=0.05),
                  _p("r", "Faiz r", 0.04, en_az=-0.05, en_cok=0.20, adim=0.005)],
)
def _kur_zincir_bulutu(g: dict) -> dict:
    from nihai.risk.options_analyzer import days_to_expiry

    ops = _ops_api()
    ilk = ops.opsiyon_zincir(symbol=g["symbol"], expiry=None, r=g["r"], bant=g["bant"])
    if not ilk.get("ok"):
        return _fail(ilk.get("reason") or "Zincir alınamadı.", symbol=g["symbol"])
    uygun = [v for v in ilk.get("vadeler") or []
             if ops.VARSAYILAN_EN_AZ_GUN <= days_to_expiry(v) <= int(g["en_cok_gun"])] or [ilk["expiry"]]
    secilen = [uygun[int(i)] for i in _seyrek_indeks(len(uygun), int(g["vade_sayisi"]))]
    zincirler = []
    for e in secilen:
        d = ilk if e == ilk["expiry"] else ops.opsiyon_zincir(symbol=g["symbol"], expiry=e, r=g["r"], bant=g["bant"])
        if d.get("ok"):
            zincirler.append(d)
    katman: dict[str, dict[str, list]] = {a: {"x": [], "y": [], "z": [], "etiket": []} for a in ("iv", "ref", "svi")}
    svi_cizgi, notlar = [], []
    for d in zincirler:
        F, gun = float(d["forward"]), float(d["dte"])
        n_nokta = 0
        for kd, satir in (("P", d["puts"]), ("C", d["calls"])):
            for x in satir:
                k = x.get("k")
                if k is None or k <= 0 or (k >= F if kd == "P" else k < F):
                    continue
                lm = math.log(float(k) / F)
                et = f"{d['expiry']} · {kd} {float(k):g} · orta {x.get('mid')}"
                for anahtar, deger in (("iv", x.get("iv")), ("ref", x.get("vol_farki")), ("svi", x.get("sapma_yuzey_iv"))):
                    if deger is None:
                        continue
                    katman[anahtar]["x"].append(round(lm, 5))
                    katman[anahtar]["y"].append(gun)
                    katman[anahtar]["z"].append(round(100.0 * float(deger), 4))
                    katman[anahtar]["etiket"].append(et)
                n_nokta += x.get("iv") is not None
        svi = (d.get("gulumseme") or {}).get("svi")
        if svi and svi.get("k"):
            cx = [None if k is None else round(math.log(float(k) / F), 5) for k in svi["k"]]
            cz = [None if v is None else round(100.0 * float(v), 4) for v in svi["iv"]]
            svi_cizgi.append({"ad": "vadenin SVI gülümsemesi", "x": cx, "y": [gun] * len(cx), "z": cz, "renk": "#fb923c"})
        atm = d.get("atm_iv")
        notlar.append(f"{d['expiry']} ({int(gun)} gün): ATM IV {'—' if atm is None else f'{100 * atm:.1f}%'} · "
                      f"{n_nokta} OTM kotasyon · SVI {'var' if svi else 'yok'}")
    haller = []
    for anahtar, ad, birim, renk in (("iv", "Örtük oynaklık (orta fiyattan)", "%", "sirali"),
                                     ("ref", "IV − referans oynaklık tahmini", "puan", "iki_yonlu"),
                                     ("svi", "IV − kendi SVI yüzeyi", "puan", "iki_yonlu")):
        if len(katman[anahtar]["x"]) < 2:
            continue
        hal: dict[str, Any] = {"ad": ad, "noktalar": katman[anahtar], "birim": birim, "renk": renk}
        if anahtar == "iv" and svi_cizgi:
            hal["ek_cizgiler"] = [c for c in svi_cizgi if sum(v is not None for v in c["z"]) >= 2]
        haller.append(hal)
    if not haller:
        return _fail("Zincirde örtük oynaklığı çözülebilen OTM kotasyon yok (seans dışı ya da sığ zincir).",
                     symbol=g["symbol"])
    ref = ilk.get("referans_ad") or "referans"
    sig_ref = ilk.get("sigma_referans")
    ref_metni = "—" if sig_ref is None else f"{100 * sig_ref:.1f}%"
    return _sahne("zincir_bulutu", "nokta",
                  {"x": _eksen("log-moneyness ln(K/F)"), "y": _eksen("Vadeye kalan", "gün"), "z": _eksen("Büyüklük")},
                  haller,
                  isaretler=[{"x": 0.0, "y": float(zincirler[0]["dte"]), "etiket": "ATM (K = F)"}] if zincirler else [],
                  girdiler={"symbol": g["symbol"], **{k: g[k] for k in ("vade_sayisi", "en_cok_gun", "bant", "r")}},
                  notlar=[f"{g['symbol']} · spot {ilk.get('spot')} · {len(zincirler)} vade · referans σ: {ref} "
                          f"({ref_metni})"]
                  + notlar + [ops.KANIT["ozet"]])


# ===========================================================================
# Sahne kurma (önbellek + eşzamanlılık sınırı) ve dışa aktarma
# ===========================================================================
def sahne_kur(model: str, ham: dict[str, Any]) -> dict:
    """Parametreleri doğrula → kurucuyu koş → şemayı denetle. FAIL-SOFT: her yol bir sözlük döndürür."""
    g, hata = parametreleri_coz(model, ham)
    if g is None:
        return _fail(hata or "Geçersiz parametre.")
    anahtar = model + "|" + json.dumps(g, sort_keys=True, default=str)
    simdi = time.monotonic()
    with _ONBELLEK_KILIDI:
        kayit = _ONBELLEK.get(anahtar)
        if kayit and simdi - kayit[0] < _ONBELLEK_SN:
            return kayit[1]
    if not _ESZAMANLI.acquire(timeout=30.0):
        return _fail("Başka 3B hesaplar sürüyor; birkaç saniye sonra yeniden dene.")
    try:
        try:
            s = _MODELLER[model]["kur"](g)
        except Exception as e:  # noqa: BLE001 — rapor katmanı; tek modelin hatası sekmeyi düşürmesin
            logger.warning(f"[api_3b] {model} kurulamadı: {type(e).__name__}: {e}")
            return _fail(f"Model kurulamadı: {type(e).__name__}"[:120])
    finally:
        _ESZAMANLI.release()
    if s.get("ok"):
        hatalar = sahne_dogrula(s)
        if hatalar:
            logger.warning(f"[api_3b] {model} şema ihlali: {hatalar[:3]}")
            return _fail("Sahne şemaya uymadı: " + "; ".join(hatalar[:3]))
        with _ONBELLEK_KILIDI:
            if len(_ONBELLEK) >= _ONBELLEK_TAVAN:
                for k in sorted(_ONBELLEK, key=lambda k: _ONBELLEK[k][0])[: _ONBELLEK_TAVAN // 4]:
                    _ONBELLEK.pop(k, None)
            _ONBELLEK[anahtar] = (simdi, s)
    return s


def _renk(t: float, olcek: str) -> tuple[int, int, int]:
    durak = RENK_DURAKLARI.get(olcek) or RENK_DURAKLARI["sirali"]
    t = 0.0 if not math.isfinite(t) else min(1.0, max(0.0, t))
    pos = t * (len(durak) - 1)
    i = min(int(pos), len(durak) - 2)
    a, b = durak[i], durak[i + 1]
    u = pos - i
    ca = [int(a[k:k + 2], 16) for k in (1, 3, 5)]
    cb = [int(b[k:k + 2], 16) for k in (1, 3, 5)]
    r, gg, bb = (round(ca[k] + (cb[k] - ca[k]) * u) for k in range(3))
    return r, gg, bb


def _z_araligi(s: dict, hal: dict) -> tuple[float, float]:
    """Renk/normalizasyon aralığı — çizicinin `zAraligi` ile AYNI kural (hal `z_aralik` > sahne `z_aralik` > veri)."""
    if hal.get("z_aralik"):
        return float(hal["z_aralik"][0]), float(hal["z_aralik"][1])
    if s.get("z_aralik"):
        return float(s["z_aralik"][0]), float(s["z_aralik"][1])
    kaynak = s["haller"] if s.get("z_olcek") == "ortak" else [hal]
    deg: list[float] = []
    for h in kaynak:
        if "z" in h:
            deg += [v for r in h["z"] for v in r if v is not None]
        for c in h.get("cizgiler") or []:
            deg += [v for v in c["z"] if v is not None]
        nk = h.get("noktalar")
        if nk:
            deg += [v for v in nk["z"] if v is not None]
    if not deg:
        return 0.0, 1.0
    lo, hi = min(deg), max(deg)
    if (hal.get("renk") or s.get("renk")) == "iki_yonlu":
        m = max(abs(lo), abs(hi)) or 1.0
        return -m, m
    if hi - lo < 1e-12:
        return lo - 0.5, hi + 0.5
    return lo, hi


def _renk_konumu(v: float, lo: float, hi: float, olcek: str) -> float:
    """Renk ölçeğindeki yer (çizicinin `renkKonumu` ile AYNI): iki yönlüde sıfır her zaman merkezdir."""
    if olcek == "iki_yonlu":
        m = max(abs(lo), abs(hi)) or 1.0
        return min(1.0, max(0.0, 0.5 + v / (2.0 * m)))
    span = hi - lo if hi - lo > 1e-12 else 1.0
    return min(1.0, max(0.0, (v - lo) / span))


def _norm(vals: list[float], lo: float, hi: float) -> list[float]:
    span = hi - lo if hi - lo > 1e-12 else 1.0
    return [(v - lo) / span for v in vals]


def _hal_sec(s: dict, hal: int) -> dict:
    hs = s["haller"]
    if not 0 <= hal < len(hs):
        raise ValueError(f"hal 0–{len(hs) - 1} olmalı")
    return hs[hal]


_Z_YUKSEKLIK = 0.6       # dışa aktarılan modelin z boyu (x, y birim kareye sığar; dosya 3B yazıcıda da makul durur)


_ASCII = str.maketrans({"ı": "i", "İ": "I", "ş": "s", "Ş": "S", "ğ": "g", "Ğ": "G", "ç": "c", "Ç": "C", "ö": "o",
                        "Ö": "O", "ü": "u", "Ü": "U", "·": "-", "σ": "sigma", "ε": "eps", "γ": "gamma", "ρ": "rho",
                        "—": "-", "–": "-", "→": "->", "×": "x", "₁": "1", "₀": "0", "¼": "1/4"})


def _ascii(t: str) -> str:
    """Model dosyası başlığı ASCII olmalı: PLY başlığı tanım gereği ASCII'dir, bazı OBJ okuyucuları da UTF-8 yorumda
    durur. Türkçe harfler okunur karşılığa çevrilir, kalan ASCII dışı karakter `?` olur."""
    return t.translate(_ASCII).encode("ascii", "replace").decode("ascii")


def _baslik_yorumu(s: dict, hal: dict, yorum: str) -> list[str]:
    e = s["eksen"]
    lo, hi = _z_araligi(s, hal)
    return [_ascii(f"{yorum} Nihai 3B · {s['baslik']} · hal: {hal['ad']}"),
            _ascii(f"{yorum} sema {SEMA} · x: {e['x']['ad']} · y: {e['y']['ad']} · z: {e['z']['ad']} "
                   f"[{lo:.6g}, {hi:.6g}]"),
            _ascii(f"{yorum} koordinatlar birim kutuya normalize (z boyu {_Z_YUKSEKLIK}); KARAR-DISI rapor ciktisi")]


def _geometri(s: dict, hal: dict) -> dict:
    """Normalize köşe/yüz/çizgi listeleri (OBJ ve PLY ortak kaynağı)."""
    lo, hi = _z_araligi(s, hal)

    def nz(v: float) -> float:
        span = hi - lo if hi - lo > 1e-12 else 1.0
        return min(1.0, max(0.0, (v - lo) / span)) * _Z_YUKSEKLIK

    V: list[tuple[float, float, float, tuple[int, int, int]]] = []
    F: list[tuple[int, ...]] = []
    L: list[list[int]] = []
    renk = hal.get("renk") or s.get("renk", "sirali")

    def rk(v: float) -> tuple[int, int, int]:
        return _renk(_renk_konumu(v, lo, hi, renk), renk)
    tur = s["tur"]
    if tur in ("yuzey", "cubuk"):
        xs, ys = s["x"], s["y"]
        xn, yn = _norm(xs, min(xs), max(xs)), _norm(ys, min(ys), max(ys))
        z = hal["z"]
        if tur == "yuzey":
            idx: dict[tuple[int, int], int] = {}
            for j, yv in enumerate(yn):
                for i, xv in enumerate(xn):
                    v = z[j][i]
                    if v is None:
                        continue
                    idx[(j, i)] = len(V)
                    V.append((xv, yv, nz(v), rk(v)))
            for j in range(len(yn) - 1):
                for i in range(len(xn) - 1):
                    a, b, c, d = (idx.get((j, i)), idx.get((j, i + 1)), idx.get((j + 1, i + 1)),
                                  idx.get((j + 1, i)))
                    if None not in (a, b, c):
                        F.append((a, b, c))          # type: ignore[arg-type]
                    if None not in (a, c, d):
                        F.append((a, c, d))          # type: ignore[arg-type]
        else:
            dx = 0.38 / max(1, len(xs) - 1) if len(xs) > 1 else 0.38
            dy = 0.38 / max(1, len(ys) - 1) if len(ys) > 1 else 0.38
            taban = nz(min(max(0.0, lo), hi))
            for j, yv in enumerate(yn):
                for i, xv in enumerate(xn):
                    v = z[j][i]
                    if v is None:
                        continue
                    ust = nz(v)
                    z0, z1 = min(taban, ust), max(taban, ust)
                    if z1 - z0 < 1e-6:
                        z1 = z0 + 1e-3
                    renk_kutu = rk(v)
                    b0 = len(V)
                    for zz in (z0, z1):
                        for (ox, oy) in ((-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy)):
                            V.append((xv + ox, yv + oy, zz, renk_kutu))
                    k8 = [b0 + k for k in range(8)]
                    F += [(k8[0], k8[2], k8[1]), (k8[0], k8[3], k8[2]), (k8[4], k8[5], k8[6]), (k8[4], k8[6], k8[7]),
                          (k8[0], k8[1], k8[5]), (k8[0], k8[5], k8[4]), (k8[1], k8[2], k8[6]), (k8[1], k8[6], k8[5]),
                          (k8[2], k8[3], k8[7]), (k8[2], k8[7], k8[6]), (k8[3], k8[0], k8[4]), (k8[3], k8[4], k8[7])]
    else:
        # Tur-194: çizgi sahnesinde hal düzeyindeki nokta katmanı (ör. VaR ihlalleri) ayrı köşeler olarak eklenir;
        # açık `renk` taşıyan çizgi/nokta o rengi alır (yoksa z'ye göre renk ölçeği — eski davranış).
        katman = hal.get("noktalar") if tur == "cizgi" else None
        if tur == "cizgi":
            parcalar = list(hal["cizgiler"])
        else:
            nk = hal["noktalar"]
            parcalar = [{"x": nk["x"], "y": nk["y"], "z": nk["z"], "renk": nk.get("renk")}]
        hepsi = parcalar + ([katman] if katman else [])
        tx = [v for c in hepsi for v in c["x"] if v is not None]
        ty = [v for c in hepsi for v in c["y"] if v is not None]
        xlo, xhi = (min(tx), max(tx)) if tx else (0.0, 1.0)
        ylo, yhi = (min(ty), max(ty)) if ty else (0.0, 1.0)

        def kose(xv: float, yv: float, zv: float, acik: str | None) -> int:
            x0 = (xv - xlo) / (xhi - xlo) if xhi > xlo else 0.5
            y0 = (yv - ylo) / (yhi - ylo) if yhi > ylo else 0.5
            V.append((x0, y0, nz(zv), _hex_rgb(acik) if acik else rk(zv)))
            return len(V) - 1
        for c in parcalar:
            zincir: list[int] = []
            for xv, yv, zv in zip(c["x"], c["y"], c["z"], strict=True):
                if None in (xv, yv, zv):
                    if len(zincir) > 1:
                        L.append(zincir)
                    zincir = []
                    continue
                zincir.append(kose(xv, yv, zv, c.get("renk")))
            if tur == "cizgi" and len(zincir) > 1:
                L.append(zincir)
        if tur == "nokta":
            P = list(range(len(V)))
        else:
            P = [kose(xv, yv, zv, katman.get("renk")) for xv, yv, zv in
                 zip(katman["x"], katman["y"], katman["z"], strict=True) if None not in (xv, yv, zv)] if katman else []
        return {"V": V, "F": F, "L": L, "P": P, "nokta": tur == "nokta"}
    return {"V": V, "F": F, "L": L, "P": [], "nokta": tur == "nokta"}


def sahne_obj(s: dict, hal: int = 0) -> str:
    """Wavefront OBJ (köşe renkleri `v x y z r g b` — Blender/MeshLab okur). y yukarı eksen DEĞİL: z yukarıdır."""
    h = _hal_sec(s, hal)
    geo = _geometri(s, h)
    satir = _baslik_yorumu(s, h, "#")
    satir.append(f"o {re.sub(r'[^A-Za-z0-9_]+', '_', s['model'])}_hal{hal}")
    for x, y, z, (r, g, b) in geo["V"]:
        satir.append(f"v {x:.6f} {y:.6f} {z:.6f} {r / 255:.4f} {g / 255:.4f} {b / 255:.4f}")
    for f in geo["F"]:
        satir.append("f " + " ".join(str(k + 1) for k in f))
    for zincir in geo["L"]:
        satir.append("l " + " ".join(str(k + 1) for k in zincir))
    if geo["P"]:
        satir.append("p " + " ".join(str(k + 1) for k in geo["P"]))
    return "\n".join(satir) + "\n"


def sahne_ply(s: dict, hal: int = 0) -> str:
    """ASCII PLY — köşe rengi + üçgen yüz (yüzey/çubuk) ya da kenar (çizgi) ya da nokta bulutu."""
    h = _hal_sec(s, hal)
    geo = _geometri(s, h)
    kenarlar = [(a, b) for z in geo["L"] for a, b in zip(z[:-1], z[1:], strict=True)]
    bas = ["ply", "format ascii 1.0"] + [f"comment {c[2:]}" for c in _baslik_yorumu(s, h, "#")]
    bas += [f"element vertex {len(geo['V'])}", "property float x", "property float y", "property float z",
            "property uchar red", "property uchar green", "property uchar blue"]
    if geo["F"]:
        bas += [f"element face {len(geo['F'])}", "property list uchar int vertex_indices"]
    if kenarlar:
        bas += [f"element edge {len(kenarlar)}", "property int vertex1", "property int vertex2"]
    bas.append("end_header")
    govde = [f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}" for x, y, z, (r, g, b) in geo["V"]]
    govde += ["3 " + " ".join(str(k) for k in f) for f in geo["F"]]
    govde += [f"{a} {b}" for a, b in kenarlar]
    return "\n".join(bas + govde) + "\n"


def sahne_csv(s: dict) -> str:
    """Uzun biçim tablo: hal, seri, x, x_etiket, y, y_etiket, z (tüm haller; Excel/pandas için)."""
    e = s["eksen"]
    xe, ye = e["x"].get("etiketler"), e["y"].get("etiketler")
    satir = [f"# {s['baslik']} | x: {e['x']['ad']} | y: {e['y']['ad']} | z: {e['z']['ad']}", "hal,seri,x,x_etiket,y,"
             "y_etiket,z"]

    def q(v: Any) -> str:
        t = "" if v is None else str(v)
        # Excel formül enjeksiyonu: = + - @ ile başlayan METİN hücresi tırnaklanıp başına ' konur.
        if t and t[0] in "=+-@" and not re.fullmatch(r"-?\d+(\.\d+)?([eE][-+]?\d+)?", t):
            t = "'" + t
        return '"' + t.replace('"', '""') + '"' if any(ch in t for ch in ',"\n') or t.startswith("'") else t

    def etk(liste: list | None, i: int) -> str:
        return liste[i] if liste is not None and 0 <= i < len(liste) else ""

    for h in s["haller"]:
        if s["tur"] in ("yuzey", "cubuk"):
            for j, yv in enumerate(s["y"]):
                for i, xv in enumerate(s["x"]):
                    satir.append(",".join(q(v) for v in (h["ad"], "", xv, etk(xe, i), yv, etk(ye, j), h["z"][j][i])))
        else:
            parcalar = h.get("cizgiler") or [{"ad": "", **h.get("noktalar", {})}]
            if h.get("cizgiler") and h.get("noktalar"):            # Tur-194: çizgi üstü nokta katmanı (ihlaller)
                parcalar = list(parcalar) + [{**h["noktalar"], "ad": "nokta katmanı"}]
            for c in parcalar:
                for xv, yv, zv in zip(c["x"], c["y"], c["z"], strict=True):
                    xi = int(xv) if xe is not None and xv is not None and float(xv).is_integer() else -1
                    yi = int(yv) if ye is not None and yv is not None and float(yv).is_integer() else -1
                    satir.append(",".join(q(v) for v in (h["ad"], c.get("ad", ""), xv, etk(xe, xi), yv,
                                                         etk(ye, yi), zv)))
    return "\n".join(satir) + "\n"


def _json_gom(obj: Any) -> str:
    """<script> içine gömülecek JSON: `</script>` kaçışı ve U+2028/2029 (JS satır sonu) güvenli."""
    return (json.dumps(obj, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("&", "\\u0026").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def sahne_html(s: dict) -> str:
    """Tek dosyalık, ÇEVRİMDIŞI açılan görüntüleyici: çizici (`pano_3b.js`) + sahne JSON'u gömülü, dış bağımlılık yok.

    Seçim kipinde hal düğmeleri, zaman kipinde (ör. 24 tarihli korelasyon) kaydırıcı + oynat — panodaki sekmeyle aynı."""
    js = _JS_YOLU.read_text(encoding="utf-8")
    baslik = html.escape(f"{s['baslik']} — Nihai 3B")
    notlar = "".join(f"<li>{html.escape(str(n))}</li>" for n in s.get("notlar") or [])
    return f"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><title>{baslik}</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>html,body{{margin:0;height:100%;background:#0b0f16;color:#e6edf6;font:13px system-ui,sans-serif}}
body{{display:flex;flex-direction:column}}#ust{{padding:8px 14px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}}
#kap{{flex:1 1 auto;min-height:320px;position:relative}}#alt{{padding:6px 14px 10px;color:#94a3b8;font-size:12px}}
#alt ul{{margin:4px 0 0 18px;padding:0}}input[type=range]{{flex:1 1 240px;accent-color:#38bdf8}}
button{{background:#111827;color:#e6edf6;border:1px solid #334155;border-radius:6px;padding:4px 10px;cursor:pointer}}
button.etkin{{border-color:#38bdf8}}</style></head>
<body><div id="ust"><b id="bas"></b><span id="haller" style="display:contents"></span></div><div id="kap"></div>
<div id="alt">Sürükle = döndür · Shift+sürükle = kaydır · tekerlek = yakınlaştır · çift tık = sıfırla.
KARAR-DIŞI rapor çıktısı (Nihai Algoritma, şema {SEMA}).<ul>{notlar}</ul></div>
<script>{js}</script>
<script>
(function () {{
  var sahne = {_json_gom(s)};
  document.getElementById('bas').textContent = sahne.baslik;
  var kutu = document.getElementById('haller'), kay = null, et = null;
  function isaretle(i) {{
    [].forEach.call(kutu.querySelectorAll('button.hal'), function (c, k) {{ c.className = 'hal' + (k === i ? ' etkin' : ''); }});
    if (kay) kay.value = i;
    if (et) et.textContent = sahne.haller[i].ad + '  (' + (i + 1) + '/' + sahne.haller.length + ')';
  }}
  var g = new Nihai3B(document.getElementById('kap'), {{ onHal: isaretle }});
  g.yukle(sahne);
  if (sahne.hal_kipi === 'zaman' && sahne.haller.length > 1) {{
    var o = document.createElement('button'); o.textContent = '▶ oynat';
    o.onclick = function () {{ o.textContent = g.oynat() ? '❚❚ durdur' : '▶ oynat'; }};
    kay = document.createElement('input'); kay.type = 'range'; kay.min = 0; kay.max = sahne.haller.length - 1; kay.value = 0;
    kay.oninput = function () {{ g.halSec(Number(kay.value), true); }};
    et = document.createElement('span');
    kutu.appendChild(o); kutu.appendChild(kay); kutu.appendChild(et);
  }} else if (sahne.haller.length > 1) {{
    sahne.haller.forEach(function (h, i) {{
      var b = document.createElement('button'); b.className = 'hal'; b.textContent = h.ad;
      b.onclick = function () {{ g.halSec(i, true); }};
      kutu.appendChild(b);
    }});
  }}
  isaretle(0);
}})();
</script></body></html>
"""




# ===========================================================================
# Tur-190 — hal FARKI, parametre TARAMASI (haller = parametrenin değerleri), istek çözümü
# ===========================================================================
_TARAMA_TAVAN = 12
_AGIR_TARAMA_MODELLERI = frozenset({"erken_kullanim", "model_sapmasi"})   # Tur-199 (16O-2): CRR ağaçlı modeller
_AGIR_TARAMA_TAVAN = 1200                                                # değer sayısı × ağaç adımı
_ISTEK_AYRILMIS = ("tarama", "degerler", "tarama_hal", "fark")


def fark_sahnesi(s: dict, i: int, j: int) -> dict:
    """İki halin hücre hücre farkı A − B (çizicinin `Nihai3B.farkSahnesi` ile AYNI kural; node testi karşılaştırır).

    Yalnız `karsilastirilabilir` yüzey/çubuk sahnelerinde: haller AYNI büyüklüğü AYNI birimde taşımalıdır (GARCH ↔
    GJR oynaklığı, iki tarihin korelasyonu, ağırlık ↔ risk katkısı). Delta − gamma gibi farklı büyüklüklerin farkı
    sayı üretir ama anlam üretmez → reddedilir. A ve B kendi (orijinal) aralıklarını korur; fark hali sıfır merkezlidir."""
    if s.get("tur") not in ("yuzey", "cubuk") or not s.get("karsilastirilabilir"):
        return _fail("Fark yalnız aynı büyüklüğü taşıyan hallerde alınır (bu sahnenin halleri karşılaştırılabilir değil).")
    hs = s["haller"]
    if not (0 <= i < len(hs) and 0 <= j < len(hs)) or i == j:
        return _fail("Fark için iki AYRI geçerli hal sırası gerekir.")
    a, b = hs[i], hs[j]
    z = [[None if va is None or vb is None else _f(va - vb, 6) for va, vb in zip(ra, rb, strict=True)]
         for ra, rb in zip(a["z"], b["z"], strict=True)]
    if not any(v is not None for r in z for v in r):
        return _fail("İki halin ortak ölçülmüş hücresi yok.")

    def sabit(h: dict) -> dict:
        return {**h, "z_aralik": h.get("z_aralik") or [round(v, 6) for v in _z_araligi(s, h)]}

    yeni = {k: v for k, v in s.items() if k != "z_aralik"}
    yeni.update({"z_olcek": "hal", "hal_kipi": "secim", "fark": [i, j],
                 "haller": [{"ad": f"{a['ad']} − {b['ad']}", "z": z, "renk": "iki_yonlu", "birim": a.get("birim"),
                             "not": "hücre hücre A − B (aynı ızgara, aynı birim)"}, sabit(a), sabit(b)],
                 "notlar": [f"Fark hali: {a['ad']} − {b['ad']}"] + list(s.get("notlar") or [])})
    if yeni["haller"][0]["birim"] is None:
        yeni["haller"][0].pop("birim")
    return yeni


def tarama_kur(model: str, ham: dict[str, Any], param: str, degerler: str, hal: Any = 0) -> dict:
    """Bir SAYISAL parametrenin değerlerini zaman kipinde hal yapar: her değer modelin bir kurulumu, oynatıldığında yüzey
    parametreyle birlikte bükülür (ör. opsiyon fiyatı σ 0,1 → 0,6). Yeni hesap yok — `sahne_kur` N kez (önbellekli).

    Izgarayı değiştiren parametre (opsiyonda K, vadede t; MC'de ufuk) karşılaştırılabilir kare üretmez → reddedilir."""
    meta = _MODELLER.get(model)
    if meta is None:
        return _fail(f"Bilinmeyen 3B model: {str(model)[:40]}")
    p = next((x for x in meta["parametreler"] if x["ad"] == param and x["tip"] != "secim"), None)
    if p is None:
        return _fail(f"Bu modelde taranabilir sayısal parametre değil: {str(param)[:30]}")
    parca = [x.strip() for x in str(degerler or "").split(",") if x.strip()]
    if not 2 <= len(parca) <= _TARAMA_TAVAN:
        return _fail(f"Tarama için 2–{_TARAMA_TAVAN} değer gerekir (virgülle).")
    try:
        h = int(hal)
    except (TypeError, ValueError):
        return _fail("tarama_hal tam sayı olmalı.")
    sahneler: list[dict] = []
    adlar: list[str] = []
    degerler_n: list[float] = []
    for v in parca:
        g, hata = parametreleri_coz(model, {**ham, param: v})
        if g is None:
            return _fail(f"{p['etiket']} = {v[:12]}: {hata}")
        # Tur-199 (16O-2): CRR ağacı kuran modellerde her kare ızgara × ağaç maliyetidir; 12 değer × 300 adım canlı
        # süreçte dakikalarca CPU tutuyordu → değer sayısı × adım tavanı.
        if model in _AGIR_TARAMA_MODELLERI and len(parca) * int(g.get("adim", 1)) > _AGIR_TARAMA_TAVAN:
            return _fail(f"Tarama maliyeti sınırı aşıldı (değer sayısı × adım ≤ {_AGIR_TARAMA_TAVAN}).")
        s = sahne_kur(model, {**ham, param: v})
        if not s.get("ok"):
            return _fail(f"{p['etiket']} = {g[param]:g}: {s.get('reason')}")
        if s["tur"] not in ("yuzey", "cubuk"):
            return _fail("Tarama yalnız yüzey/çubuk modellerinde.")
        if not 0 <= h < len(s["haller"]):
            return _fail(f"tarama_hal 0–{len(s['haller']) - 1} olmalı.")
        # Tur-194: sayısal koordinat AYNI kalıp kategorik etiket (tarih) kayabilir — ör. kayan pencere uzayınca örneklenen
        # tarihler değişir; ilk karenin etiketleriyle çizmek kareleri YANLIŞ tarihle adlandırırdı → etiketler de eşit olmalı.
        if sahneler and (s["x"] != sahneler[0]["x"] or s["y"] != sahneler[0]["y"]
                         or any(s["eksen"][a].get("etiketler") != sahneler[0]["eksen"][a].get("etiketler")
                                for a in "xy")):
            return _fail(f"{p['etiket']} ızgarayı değiştiriyor (x/y ekseni ya da etiketleri her değerde farklı) — kareler "
                         "karşılaştırılamaz, taranamaz.")
        sahneler.append(s)
        degerler_n.append(float(g[param]))
        adlar.append(f"{p['etiket']} = {g[param]:g}")
    ilk = sahneler[0]
    kaynak_ad = ilk["haller"][h]["ad"]
    haller = [{**{k: v for k, v in s["haller"][h].items() if k not in ("ad", "renk", "z_aralik")}, "ad": ad}
              for s, ad in zip(sahneler, adlar, strict=True)]
    # Tur-203 (BULGU-203-40): sahne düzeyindeki işaret/çizgi/not İLK kareden alınıp hepsinde gösteriliyordu (σ taramasında
    # başabaş noktaları ve net prim ilk σ'nınkiydi). Karelerde aynı olan sahnede kalır, değişen kendi karesine iner.
    ust: dict[str, Any] = {}
    for alan in ("isaretler", "ek_cizgiler"):
        if all(s.get(alan) == ilk.get(alan) for s in sahneler):
            continue
        ust[alan] = []
        for s, hl in zip(sahneler, haller, strict=True):
            hl[alan] = list(s.get(alan) or []) + list(hl.get(alan) or [])
    ortak_not = [n for n in ilk.get("notlar") or [] if all(n in (s.get("notlar") or []) for s in sahneler)]
    for s, hl in zip(sahneler, haller, strict=True):
        ozel = [n for n in s.get("notlar") or [] if n not in ortak_not]
        if ozel:
            hl["not"] = " · ".join(([hl["not"]] if hl.get("not") else []) + ozel)
    renkler = {s["haller"][h].get("renk") or s["renk"] for s in sahneler}
    out = {**ilk, **ust, "girdiler": {k: v for k, v in (ilk.get("girdiler") or {}).items() if k != param},
           "haller": haller, "hal_kipi": "zaman", "z_olcek": "ortak", "karsilastirilabilir": True,
           "renk": "iki_yonlu" if "iki_yonlu" in renkler else renkler.pop(),
           "baslik": f"{ilk['baslik']} — {p['etiket']} taraması",
           "tarama": {"param": param, "etiket": p["etiket"], "degerler": degerler_n, "hal": kaynak_ad},
           "notlar": [f"Parametre taraması: {p['etiket']} ∈ {{{', '.join(f'{d:g}' for d in degerler_n)}}} · "
                      f"gösterilen hal: {kaynak_ad}"] + ortak_not}
    hatalar = sahne_dogrula(out)
    return out if not hatalar else _fail("Tarama sahnesi şemaya uymadı: " + "; ".join(hatalar[:3]))


def istek_sahnesi(model: str, ham: dict[str, Any]) -> dict:
    """HTTP/CLI isteğini çöz: düz sahne · parametre taraması (`tarama`, `degerler`, `tarama_hal`) · fark (`fark=i,j`).

    Dışa aktarma da AYNI çözümden geçer → panoda görülen fark/tarama sahnesi OBJ/GLB/STL olarak da iner."""
    ham = dict(ham)
    tarama, degerler = ham.pop("tarama", None), ham.pop("degerler", None)
    tarama_hal, fark = ham.pop("tarama_hal", 0), ham.pop("fark", None)
    s = tarama_kur(model, ham, str(tarama), str(degerler or ""), tarama_hal) if tarama else sahne_kur(model, ham)
    if s.get("ok") and fark not in (None, ""):
        try:
            i, j = (int(x) for x in str(fark).split(","))
        except ValueError:
            return _fail("fark 'i,j' biçiminde iki hal sırası olmalı.")
        s = fark_sahnesi(s, i, j)
    return s


# ===========================================================================
# Tur-190 — GLB (glTF 2.0 ikili) ve 3B yazıcıya hazır, KATILAŞTIRILMIŞ STL
# ===========================================================================
def _srgb_dogrusal(c: np.ndarray) -> np.ndarray:
    """glTF COLOR_0 DOĞRUSAL renk ister; ekran renkleri sRGB'dir (dönüştürülmezse model soluk görünür)."""
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


_GLB_MALZEME = [{"name": "nihai3b", "doubleSided": True,
                  "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.85}}]
_GLB_ANIM_TAVAN = 24


def _glb_ilkel(geo: dict, ikili: bytearray, gorunum: list[dict], erisim: list[dict]) -> list[dict]:
    """Bir geometriyi (köşe + doğrusal renk + indeks; çizgi sahnesinde nokta katmanı) ortak ikili tampona ekler ve glTF
    ilkellerini döndürür. Tek-hal GLB ve animasyonlu GLB (Tur-197) aynı kodu kullanır (tek-hal çıktısı BİT-DENK kaldı)."""
    pos = np.array([(x, z, -y) for x, y, z, _ in geo["V"]], dtype=np.float32)
    renk = _srgb_dogrusal(np.array([c for *_, c in geo["V"]], dtype=np.float64) / 255.0).astype(np.float32)
    if geo["F"]:
        idx, kip = np.asarray(geo["F"], dtype=np.uint32).ravel(), 4
    elif geo["L"]:
        idx = np.asarray([k for z in geo["L"] for a, b in zip(z[:-1], z[1:], strict=True) for k in (a, b)],
                         dtype=np.uint32)
        kip = 1
    else:
        idx, kip = np.arange(len(geo["V"]), dtype=np.uint32), 0
    # Tur-194: çizgi sahnesinin nokta katmanı (ihlaller) AYNI köşe dizisini kullanan ikinci bir POINTS ilkelidir.
    ek_nokta = np.asarray(geo["P"], dtype=np.uint32) if kip != 0 and geo["P"] else None

    def ekle(veri: bytes, hedef: int, erisimci: dict) -> int:
        gorunum.append({"buffer": 0, "byteOffset": len(ikili), "byteLength": len(veri), "target": hedef})
        ikili.extend(veri)
        erisim.append({"bufferView": len(gorunum) - 1, **erisimci})
        return len(erisim) - 1
    a_pos = ekle(pos.tobytes(), 34962, {"componentType": 5126, "count": int(pos.shape[0]), "type": "VEC3",
                                        "min": [float(v) for v in pos.min(axis=0)],
                                        "max": [float(v) for v in pos.max(axis=0)]})
    a_renk = ekle(renk.tobytes(), 34962, {"componentType": 5126, "count": int(renk.shape[0]), "type": "VEC3"})
    a_idx = ekle(idx.tobytes(), 34963, {"componentType": 5125, "count": int(idx.size), "type": "SCALAR"})
    ilkeller = [{"attributes": {"POSITION": a_pos, "COLOR_0": a_renk}, "indices": a_idx, "mode": kip, "material": 0}]
    if ek_nokta is not None:
        a_n = ekle(ek_nokta.tobytes(), 34963, {"componentType": 5125, "count": int(ek_nokta.size), "type": "SCALAR"})
        ilkeller.append({"attributes": {"POSITION": a_pos, "COLOR_0": a_renk}, "indices": a_n, "mode": 0, "material": 0})
    return ilkeller


def _glb_paketle(gltf: dict, ikili: bytearray) -> bytes:
    import struct

    js = json.dumps(gltf, ensure_ascii=False).encode("utf-8")
    js += b" " * (-len(js) % 4)
    govde = bytes(ikili) + b"\x00" * (-len(ikili) % 4)
    toplam = 12 + 8 + len(js) + 8 + len(govde)
    return (struct.pack("<III", 0x46546C67, 2, toplam) + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(govde), 0x004E4942) + govde)


def sahne_glb(s: dict, hal: int = 0) -> bytes:
    """İkili glTF 2.0 (.glb): köşe renkli üçgen ağ (yüzey/çubuk), çizgi (LINES) ya da nokta (POINTS).

    glTF Y-yukarı eksen kullanır → (x, y, z) sahne koordinatı (x, z, −y) olarak yazılır. Malzeme çift yüzlüdür (yüzey
    tek katmandır, alttan bakınca kaybolmasın). Eksen adları/aralıkları `extras` içinde (Windows 3B Görüntüleyici,
    Blender, tarayıcı görüntüleyicileri açar)."""
    h = _hal_sec(s, hal)
    geo = _geometri(s, h)
    if not geo["V"]:
        raise ValueError("çizilecek köşe yok")
    ikili: bytearray = bytearray()
    gorunum: list[dict] = []
    erisim: list[dict] = []
    ilkeller = _glb_ilkel(geo, ikili, gorunum, erisim)
    lo, hi = _z_araligi(s, h)
    gltf = {
        "asset": {"version": "2.0", "generator": "Nihai 3B (Tur-190)"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": _ascii(f"{s['model']}_hal{hal}")}],
        "meshes": [{"name": _ascii(h["ad"]), "primitives": ilkeller}],
        "materials": _GLB_MALZEME,
        "buffers": [{"byteLength": len(ikili)}],
        "bufferViews": gorunum,
        "accessors": erisim,
        "extras": {"sema": SEMA, "baslik": s["baslik"], "hal": h["ad"], "z_aralik": [lo, hi],
                   "eksen": {a: s["eksen"][a]["ad"] for a in "xyz"}, "not": "KARAR-DIŞI rapor çıktısı; z yukarı = glTF Y"},
    }
    return _glb_paketle(gltf, ikili)


def sahne_glb_animasyon(s: dict, sure_sn: float = 1.0) -> bytes | None:
    """Tur-197 — ANİMASYONLU GLB: sahnenin TÜM halleri tek dosyada, her hal ayrı düğüm (kendi ağı ve renkleriyle) ve
    düğümlerin ölçeğini 1/0 yapan STEP animasyonu → Windows 3B Görüntüleyici, Blender ve glTF görüntüleyicileri halleri
    `sure_sn` aralıkla sırayla oynatır. Animasyonsuz görüntüleyici yalnız ilk hali gösterir (diğer düğümlerin durağan
    ölçeği 0). Normalizasyon `_geometri` ile aynıdır: zaman kipinde z ölçeği ortaktır, seçim kipinde her hal kendi
    aralığındadır (haller farklı büyüklükse animasyon karşılaştırma DEĞİL, gezintidir).

    `sure_sn` bool ise None döner (ölçülemez)."""
    # Tur-200 (17O-8a): `True` float(…) ile 1,0 sn sayılıp geçerli süre gibi animasyona yazılıyordu → bool süre değildir.
    if isinstance(sure_sn, bool):
        return None
    hs = s["haller"]
    if not 2 <= len(hs) <= _GLB_ANIM_TAVAN:
        raise ValueError(f"animasyonlu GLB 2–{_GLB_ANIM_TAVAN} hal ister")
    if not (0.1 <= float(sure_sn) <= 10.0):
        raise ValueError("hal süresi 0,1–10 sn olmalı")
    ikili: bytearray = bytearray()
    gorunum: list[dict] = []
    erisim: list[dict] = []
    meshes, nodes = [], []
    for i, h in enumerate(hs):
        geo = _geometri(s, h)
        if not geo["V"]:
            raise ValueError(f"hal {i}: çizilecek köşe yok")
        meshes.append({"name": _ascii(h["ad"]), "primitives": _glb_ilkel(geo, ikili, gorunum, erisim)})
        nodes.append({"mesh": i, "name": _ascii(f"hal{i}: {h['ad']}"), "scale": [1.0, 1.0, 1.0] if i == 0 else [0.0, 0.0, 0.0]})
    n = len(nodes)
    zaman = (np.arange(n + 1, dtype=np.float32) * np.float32(sure_sn)).astype(np.float32)

    def ekle(veri: bytes, erisimci: dict) -> int:
        gorunum.append({"buffer": 0, "byteOffset": len(ikili), "byteLength": len(veri)})
        ikili.extend(veri)
        erisim.append({"bufferView": len(gorunum) - 1, **erisimci})
        return len(erisim) - 1
    a_t = ekle(zaman.tobytes(), {"componentType": 5126, "count": int(zaman.size), "type": "SCALAR",
                                 "min": [float(zaman[0])], "max": [float(zaman[-1])]})
    ornekleyici, kanal = [], []
    for i in range(n):
        olcek = np.zeros((n + 1, 3), dtype=np.float32)
        olcek[i] = 1.0
        if i == 0:
            olcek[n] = 1.0                       # son anahtar ilk hale döner → döngü kesintisiz
        a_v = ekle(olcek.tobytes(), {"componentType": 5126, "count": n + 1, "type": "VEC3"})
        ornekleyici.append({"input": a_t, "output": a_v, "interpolation": "STEP"})
        kanal.append({"sampler": i, "target": {"node": i, "path": "scale"}})
    gltf = {
        "asset": {"version": "2.0", "generator": "Nihai 3B (Tur-197, animasyonlu)"},
        "scene": 0, "scenes": [{"nodes": [n]}],
        "nodes": nodes + [{"name": _ascii(s["model"]), "children": list(range(n))}],
        "meshes": meshes,
        "materials": _GLB_MALZEME,
        "animations": [{"name": "haller", "samplers": ornekleyici, "channels": kanal}],
        "buffers": [{"byteLength": len(ikili)}],
        "bufferViews": gorunum,
        "accessors": erisim,
        "extras": {"sema": SEMA, "baslik": s["baslik"], "haller": [h["ad"] for h in hs], "hal_sure_sn": float(sure_sn),
                   "hal_kipi": s.get("hal_kipi"), "z_olcek": s.get("z_olcek"),
                   "eksen": {a: s["eksen"][a]["ad"] for a in "xyz"}, "not": "KARAR-DIŞI rapor çıktısı; z yukarı = glTF Y"},
    }
    return _glb_paketle(gltf, ikili)


def _kutu_ucgenleri(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> list[tuple]:
    """Dışa bakan normallerle kapalı kutu (12 üçgen) — OBJ çubuklarıyla aynı sarım."""
    k = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    return [(k[a], k[b], k[c]) for a, b, c in ((0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                                                (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7))]


def sahne_stl(s: dict, hal: int = 0, *, genislik_mm: float = 100.0, yukseklik_mm: float = 60.0,
              taban_mm: float = 3.0) -> bytes:
    """3B YAZICIYA HAZIR ikili STL: yüzey KATILAŞTIRILIR (üst yüzey + düz taban + dört yan duvar = kapalı, tutarlı
    yönlü, su geçirmez ağ — her kenar tam iki üçgende, zıt yönde); çubuk sahnesi taban plakası + kapalı kutular.

    Ölçek mm: x·y `genislik_mm` kare, z `taban_mm` + `yukseklik_mm`; yükseklik = (z − alt)/(üst − alt). Ölçülmemiş
    hücre taban yüksekliğine indirilir (sayısı başlıkta). Çizgi/nokta sahnesi katı değildir → reddedilir."""
    if s.get("tur") not in ("yuzey", "cubuk"):
        raise ValueError("STL yalnız yüzey/çubuk sahnelerde (katı model) üretilir")
    h = _hal_sec(s, hal)
    lo, hi = _z_araligi(s, h)
    tri, bos = _stl_kati(s, h["z"], lo, hi, genislik_mm, yukseklik_mm, taban_mm)
    return _stl_bayt(tri, f"Nihai 3B STL | {s['model']} | {h['ad']} | mm | bos hucre {bos}")


def _stl_bayt(tri: list[tuple], baslik: str) -> bytes:
    """Üçgen listesi → ikili STL (80 bayt ASCII başlık + sayı + kayıtlar; normaller sarımdan)."""
    import struct

    a = np.asarray(tri, dtype=np.float64)                         # (n, 3, 3)
    n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    uz = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(uz > 0, n / np.where(uz > 0, uz, 1.0), 0.0)
    bas = _ascii(baslik)[:80].encode("ascii")
    kayit = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    kayit["n"], kayit["v"] = n, a
    return bas.ljust(80, b" ") + struct.pack("<I", len(tri)) + kayit.tobytes()


_STL_DIZI_TAVAN = 24


def sahne_stl_dizi(s: dict, *, plaka_mm: float = 200.0, bosluk_mm: float = 6.0, taban_mm: float = 3.0) -> bytes:
    """Tur-194 — KARE DİZİSİ STL: sahnenin TÜM halleri ORTAK z ölçeğiyle, soldan sağa / yukarıdan aşağı ızgarada tek
    baskı plakasında (en çok `plaka_mm` kare) ayrı katı bloklar olarak. Zaman kipinde (korelasyon tarihleri, TDA kareleri,
    parametre taraması) zamanın elle tutulur hâlidir; her blok tek-kare STL'nin aynısıdır (su geçirmez, dışa dönük).

    Yalnız ortak ölçeği anlamlı sahne: zaman kipi ya da `karsilastirilabilir`; fark sahnesi (A − B ile A, B farklı
    büyüklüktür) ve 2–24 dışı hal sayısı reddedilir."""
    if s.get("tur") not in ("yuzey", "cubuk"):
        raise ValueError("STL yalnız yüzey/çubuk sahnelerde (katı model) üretilir")
    hs = s["haller"]
    if not 2 <= len(hs) <= _STL_DIZI_TAVAN:
        raise ValueError(f"kare dizisi 2–{_STL_DIZI_TAVAN} hal ister")
    if s.get("fark") or not (s.get("hal_kipi") == "zaman" or s.get("karsilastirilabilir")):
        raise ValueError("kare dizisi ortak ölçek ister: yalnız zaman kipi ya da karşılaştırılabilir sahne")
    if s.get("z_aralik"):
        lo, hi = float(s["z_aralik"][0]), float(s["z_aralik"][1])
    else:                                     # hal düzeyi görüntü kırpmaları yok sayılır: TÜM karelerin ortak aralığı
        ortak = {**s, "z_olcek": "ortak", "haller": [{k: v for k, v in h.items() if k != "z_aralik"} for h in hs]}
        lo, hi = _z_araligi(ortak, ortak["haller"][0])
    sutun = math.ceil(math.sqrt(len(hs)))
    satir = math.ceil(len(hs) / sutun)
    kare = min(80.0, (plaka_mm - bosluk_mm * (sutun - 1)) / sutun)
    tri: list[tuple] = []
    bos = 0
    for k, h in enumerate(hs):
        r, c = divmod(k, sutun)
        ox, oy = c * (kare + bosluk_mm), (satir - 1 - r) * (kare + bosluk_mm)   # ilk kare sol ÜSTTE (üstten bakış)
        t, b = _stl_kati(s, h["z"], lo, hi, kare, 0.6 * kare, taban_mm, ox, oy)
        tri += t
        bos += b
    return _stl_bayt(tri, f"Nihai 3B STL dizi | {s['model']} | {len(hs)} kare sol>sag ust>alt | mm | bos {bos}")


def _stl_kati(s: dict, z: list, lo: float, hi: float, genislik_mm: float, yukseklik_mm: float, taban_mm: float,
              ox: float = 0.0, oy: float = 0.0) -> tuple[list[tuple], int]:
    """Tek karenin katı üçgenleri (yüzey: üst + taban + dört duvar; çubuk: taban plakası + kutular), (ox, oy) ötelemeli."""
    span = hi - lo if hi - lo > 1e-12 else 1.0
    xs, ys = s["x"], s["y"]
    X = [genislik_mm * v for v in _norm(xs, min(xs), max(xs))]
    Y = [genislik_mm * v for v in _norm(ys, min(ys), max(ys))]
    bos = 0

    def yuk(v: float | None) -> float:
        nonlocal bos
        if v is None:
            bos += 1
            return taban_mm
        return taban_mm + min(1.0, max(0.0, (v - lo) / span)) * yukseklik_mm

    tri: list[tuple] = []
    if s["tur"] == "yuzey":
        nx, ny = len(X), len(Y)
        T = [[(X[i], Y[j], yuk(z[j][i])) for i in range(nx)] for j in range(ny)]
        B = [[(X[i], Y[j], 0.0) for i in range(nx)] for j in range(ny)]
        for j in range(ny - 1):
            for i in range(nx - 1):
                tri += [(T[j][i], T[j][i + 1], T[j + 1][i + 1]), (T[j][i], T[j + 1][i + 1], T[j + 1][i]),
                        (B[j][i], B[j + 1][i + 1], B[j][i + 1]), (B[j][i], B[j + 1][i], B[j + 1][i + 1])]
        dongu = ([(i, 0) for i in range(nx)] + [(nx - 1, j) for j in range(1, ny)]
                 + [(i, ny - 1) for i in range(nx - 2, -1, -1)] + [(0, j) for j in range(ny - 2, 0, -1)])
        for (ia, ja), (ib, jb) in zip(dongu, dongu[1:] + dongu[:1], strict=True):
            ta, tb, ba, bb = T[ja][ia], T[jb][ib], B[ja][ia], B[jb][ib]
            tri += [(ta, ba, bb), (ta, bb, tb)]
    else:
        tri += _kutu_ucgenleri(0.0, genislik_mm, 0.0, genislik_mm, 0.0, taban_mm)
        hx = 0.4 * genislik_mm / max(1, len(X)) if len(X) > 1 else 0.3 * genislik_mm
        hy = 0.4 * genislik_mm / max(1, len(Y)) if len(Y) > 1 else 0.3 * genislik_mm
        pay = 0.5 * genislik_mm / max(1, len(X))
        X = [pay + v * (genislik_mm - 2 * pay) / genislik_mm for v in X] if len(X) > 1 else [genislik_mm / 2]
        pay_y = 0.5 * genislik_mm / max(1, len(Y))
        Y = [pay_y + v * (genislik_mm - 2 * pay_y) / genislik_mm for v in Y] if len(Y) > 1 else [genislik_mm / 2]
        for j, yv in enumerate(Y):
            for i, xv in enumerate(X):
                v = z[j][i]
                if v is None:
                    bos += 1
                    continue
                ust = max(taban_mm + 0.4, yuk(v))
                tri += _kutu_ucgenleri(xv - hx, xv + hx, yv - hy, yv + hy, taban_mm, ust)
    if ox or oy:                                                  # kare dizisinde blok ötelemesi (tek karede yok)
        tri = [tuple((p[0] + ox, p[1] + oy, p[2]) for p in t) for t in tri]
    return tri, bos


_ICERIK = {"json": "application/json", "obj": "model/obj", "ply": "application/octet-stream",
           "glb": "model/gltf-binary", "stl": "model/stl",
           "csv": "text/csv; charset=utf-8", "html": "text/html; charset=utf-8"}


def disa_aktar(s: dict, bicim: str, hal: int = 0) -> str | bytes:
    if bicim == "json":
        return json.dumps(s, ensure_ascii=False, indent=1)
    if bicim == "obj":
        return sahne_obj(s, hal)
    if bicim == "ply":
        return sahne_ply(s, hal)
    if bicim == "glb":
        if hal == -1:                                                      # Tur-197: hal=-1 → tüm haller
            anim = sahne_glb_animasyon(s)
            if anim is None:                       # Tur-200 (17O-8a): None yalnız geçersiz süredir; burada süre sabit
                raise ValueError("animasyonlu GLB üretilemedi (hal süresi geçersiz)")
            return anim
        return sahne_glb(s, hal)
    if bicim == "stl":
        return sahne_stl_dizi(s) if hal == -1 else sahne_stl(s, hal)       # Tur-194: hal=-1 → tüm kareler
    if bicim == "csv":
        return sahne_csv(s)
    if bicim == "html":
        return sahne_html(s)
    raise ValueError(f"bilinmeyen biçim: {bicim}")


# ---------------------------------------------------------------------------
# HTTP uçları
# ---------------------------------------------------------------------------
@router.get("/api/3b/katalog")
def uc_katalog() -> dict:
    """3B model dizini + şema + renk durakları (pano seçicisi buradan kurulur)."""
    return {"ok": True, "sema": SEMA, "modeller": katalog(), "sayi": len(_MODELLER), "bicimler": list(BICIMLER),
            "renk_duraklari": {k: list(v) for k, v in RENK_DURAKLARI.items()}}


@router.get("/api/3b/sahne")
def uc_sahne(request: Request, model: str = "opsiyon_yuzeyi") -> dict:
    """Bir modelin 3B sahnesi (şema `nihai.3b/1`). Modele özgü parametreler sorgu dizgisinden okunur; `tarama` +
    `degerler` (+ `tarama_hal`) parametre taraması, `fark=i,j` hal farkı üretir (Tur-190)."""
    return istek_sahnesi(model, dict(request.query_params))


@router.get("/api/3b/disa_aktar")
def uc_disa_aktar(request: Request, model: str = "opsiyon_yuzeyi", bicim: str = "obj", hal: int = 0):
    """Sahneyi dosya olarak indir: obj · ply · glb (3B model), stl (3B yazıcı, katı), csv (tablo), json (ham sahne),
    html (çevrimdışı görüntüleyici). Tarama/fark parametreleri `/api/3b/sahne` ile aynı (ekranda ne varsa o iner).
    Tur-194: `bicim=stl&hal=-1` tüm kareleri ortak ölçekle tek plakaya dizer; Tur-197: `bicim=glb&hal=-1` tüm
    halleri tek dosyada oynatılan (STEP animasyonlu) glTF yapar."""
    if bicim not in BICIMLER:
        return JSONResponse(_fail(f"bicim {', '.join(BICIMLER)} olmalı."), status_code=400)
    ham = {k: v for k, v in request.query_params.items() if k not in ("bicim", "hal")}
    s = istek_sahnesi(model, ham)
    if not s.get("ok"):
        return JSONResponse(s, status_code=422)
    try:
        govde = disa_aktar(s, bicim, int(hal))
    except ValueError as e:
        return JSONResponse(_fail(str(e)), status_code=400)
    ek = ("_tarama" if s.get("tarama") else "") + ("_fark" if s.get("fark") else "")
    hal_ek = (("_animasyon" if bicim == "glb" else "_kareler") if int(hal) == -1 else f"_hal{int(hal)}")
    ad = f"nihai3b_{s['model']}{ek}" + (hal_ek if bicim in ("obj", "ply", "glb", "stl") else "") + f".{bicim}"
    basliklar = {"Content-Disposition": f'attachment; filename="{ad}"', "Cache-Control": "no-store"}
    if bicim == "html":
        # Dosya İNDİRİLİR (pano kökeninde çalışmaz); yine de satır-içi betiğe izin veren sıkı politika.
        basliklar["Content-Security-Policy"] = ("default-src 'none'; script-src 'unsafe-inline'; "
                                                "style-src 'unsafe-inline'; img-src data: blob:")
    return Response(govde, media_type=_ICERIK[bicim], headers=basliklar)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nihai.web.api_3b",
                                 description="Quant/hesaplama modellerinin 3B sahnesini dosyaya yaz (KARAR-DIŞI).")
    ap.add_argument("--liste", action="store_true", help="modelleri listele")
    ap.add_argument("--model", default="opsiyon_yuzeyi")
    ap.add_argument("--bicim", default="html", choices=BICIMLER)
    ap.add_argument("--hal", type=int, default=0, help="obj/ply/glb/stl için hal sırası; stl'de -1 = tüm kareler")
    ap.add_argument("--cikti", help="çıktı dosyası (yoksa stdout)")
    ap.add_argument("--param", action="append", default=[], metavar="AD=DEĞER",
                    help="model parametresi (ör. --param symbol=QQQ --param sigma=0.3); tekrarlanabilir. Tarama: "
                         "--param tarama=sigma --param degerler=0.1,0.2,0.4; fark: --param fark=1,0")
    a = ap.parse_args(argv)
    if a.liste:
        for m in katalog():
            print(f"{m['id']:<18} [{m['grup']}/{m['tur']}/{m['veri']}]  {m['baslik']}")
        return 0
    ham: dict[str, Any] = {}
    for p in a.param:
        if "=" not in p:
            ap.error(f"--param AD=DEĞER biçiminde olmalı: {p}")
        k, v = p.split("=", 1)
        ham[k.strip()] = v.strip()
    s = istek_sahnesi(a.model, ham)
    if not s.get("ok"):
        print(f"ÖLÇÜLEMEDİ: {s.get('reason')}")
        return 1
    try:
        govde = disa_aktar(s, a.bicim, a.hal)
    except ValueError as e:
        print(f"DIŞA AKTARILAMADI: {e}")
        return 1
    veri = govde if isinstance(govde, bytes) else govde.encode("utf-8")
    if a.cikti:
        # Tur-200 (17O-8a): `write_bytes` hedefi önce kırpıp sonra yazıyordu → yarıda kesilen yazım (Ctrl+C, disk dolu)
        # eski geçerli dosyayı yarım/bozuk bırakıyordu ve olmayan üst dizinde doğrudan çöküyordu. Artık aynı dizinde
        # benzersiz geçici dosyaya yazılıp fsync'lenir ve `os.replace` ile ATOMİK değiştirilir.
        hedef = Path(a.cikti)
        hedef.parent.mkdir(parents=True, exist_ok=True)
        tmp = hedef.with_name(f"{hedef.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        try:
            with open(tmp, "wb") as f:
                f.write(veri)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, hedef)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        print(f"{a.model} → {a.cikti} ({len(veri):,} bayt, {len(s['haller'])} hal)")
    elif isinstance(govde, bytes):
        print("İkili biçim (glb/stl) için --cikti gerekir.")
        return 1
    else:
        print(govde)
    return 0


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout

    ensure_utf8_stdout()
    raise SystemExit(main())
