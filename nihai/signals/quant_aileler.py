"""quant_aileler.py — quant SİNYAL AİLELERİ: bar başına nedensel skorlar ∈ [−1, 1] (Tur-122).

Tur-121'de quant tarafında iki skor vardı: TSMOM (canlı çekirdek, `quant.seriler`) ve EWMAC (sürekli trend). Bu modül
aileleri tek yerde toplar ve literatürün fiyat-yalnız (yeni veri gerektirmeyen) beş ailesini ekler. Parametrelerin
HİÇBİRİ veriye bakılarak seçilmedi; hepsi kaynağın kendi sabitleridir:

  TEKİL (sembolün kendi geçmişi yeter)
    tsmom     Moskowitz-Ooi-Pedersen 2012 / Hurst-Ooi-Pedersen 2017 — 21/63/252 gün işaret ortalaması (canlı çekirdek).
    ewmac     Carver 2015 — 4 EWMA kesişimi (8/32 … 64/256), σ ile ölçekli, GENİŞLEYEN ortalama |·| ile normalize.
    kirilim   Carver 2015 "breakout" / Donchian — (fiyat − aralık ortası) / aralık, 20/40/80/160/252 gün; her pencere
              span L/4 EMA ile yumuşatılır; [−1, 1] doğal sınır (normalize gerekmez).
    birlesik  Carver'ın tahmin birleştirmesi — tsmom, ewmac, kirilim ayrı ayrı genişleyen |·| ile ölçeklenir, eşit
              ağırlıkla ortalanır, yeniden normalize edilip ±1'e kırpılır (ortalama |skor| ≈ 0,5).
  KESİTSEL (aynı gün evrenin TAMAMI gerekir; skor = kesitsel sıra → [−1, 1])
    kesitsel  Jegadeesh-Titman 1993; Asness-Moskowitz-Pedersen 2013 — 12-1 ay momentumu: ln c[t−21] − ln c[t−252].
    donus     Jegadeesh 1990; Lehmann 1990 — kısa vadeli DÖNÜŞ: son 21 günün getirisinin TERS sırası.
    yuksek52  George-Hwang 2004 — 52 hafta zirvesine yakınlık: c[t] / max(c[t−251..t]).

Nedensellik sözleşmesi: t'deki skor yalnız ≤ t kapanışlarından kurulur (EMA özyinelemesi, geriye bakan pencere,
genişleyen ölçek, aynı günün kesitsel sırası). İlk `MIN_BAR` (= quant.MIN_BAR, 253) bar NaN — İSTİSNA TSMOM: canlı
çekirdeğin `quant.seriler`i ilk skoru 252. indekste verir (MIN_BAR bir bar SAYISIDIR). EWMAC Tur-121'de 253'ten başlatıldı ve
kilitli sonuçlarla bit-denk kalması için değiştirilmedi; yeni aileler EWMAC'ın aralığını izler. Kayma tek bardır ve
değerlendirme pencereleri yıllar sonra başladığı için kıyası etkilemez. Kesitsel aile o gün en az `KESIT_MIN` aktif ister.

Bu modül KARAR VERMEZ. Tüketicileri: `quant_portfoy` (hedef ağırlık planı ve araştırma), `strategy` (canlı quant
sinyaline GÖLGE ölçü — kararı değiştirmez, `QUANT_AILE_GOLGE`), `/api/quant/aileler` (pano), ileri sınama
(`research/ileri_quant_portfoy.py`). Saf numpy/pandas; `strategy.py`'ye bağımlı DEĞİL.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

from nihai.signals import quant as Q

MIN_BAR = Q.MIN_BAR
EWMAC_CIFTLERI: tuple[tuple[int, int], ...] = ((8, 32), (16, 64), (32, 128), (64, 256))
EWMAC_ISINMA = 64            # σ'nın oturduğu bar; öncesindeki ham değerler ölçeğe GİRMEZ (ilk σ ≈ |r1| patlatır)
KIRILIM_PENCERELERI: tuple[int, ...] = (20, 40, 80, 160, 252)
KESIT_MIN = 3                # kesitsel sıranın anlamlı olduğu en az aktif enstrüman
MOM_ATLA, MOM_UFUK = 21, 252  # 12-1: son ay atlanır
DONUS_UFUK = 21
YUKSEK_PENCERE = 252

TEKIL_AILELER: tuple[str, ...] = ("tsmom", "ewmac", "kirilim", "birlesik")
KESITSEL_AILELER: tuple[str, ...] = ("kesitsel", "donus", "yuksek52")
AILELER: tuple[str, ...] = TEKIL_AILELER + KESITSEL_AILELER
AILE_ACIKLAMA: dict[str, str] = {
    "tsmom": "zaman serisi momentumu 21/63/252 (canlı çekirdek)",
    "ewmac": "EWMA kesişimi, sürekli trend (Carver)",
    "kirilim": "Donchian kırılımı 20–252 gün (Carver)",
    "birlesik": "tsmom + ewmac + kırılım tahmin birleşimi",
    "kesitsel": "kesitsel 12-1 momentum (Jegadeesh-Titman)",
    "donus": "kısa vadeli dönüş, 21 gün (Jegadeesh)",
    "yuksek52": "52 hafta zirvesine yakınlık (George-Hwang)",
}


# ---------------------------------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------------------------------
def _ema(x: np.ndarray, span: int) -> np.ndarray:
    """adjust=False EMA (özyinelemeli, nedensel); NaN girdiyi atlar (son değer korunur)."""
    return pd.Series(x).ewm(span=span, adjust=False, ignore_na=True).mean().to_numpy()


def _genisleyen_ort_abs(x: np.ndarray, bas: int) -> np.ndarray:
    """t'deki değer = mean(|x[bas..t]|) (sonlu olanlar); bas öncesi NaN. Nedensel."""
    n = x.size
    out = np.full(n, np.nan)
    if bas >= n:
        return out
    a = np.abs(x[bas:])
    ok = np.isfinite(a)
    toplam = np.cumsum(np.where(ok, a, 0.0))
    say = np.cumsum(ok)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[bas:] = np.where(say > 0, toplam / np.maximum(say, 1), np.nan)
    return out


def _sonlu_ortalama(yigin: np.ndarray) -> np.ndarray:
    """Satırların (aile/pencere) sütun bazında sonlu ortalaması; hepsi NaN olan sütun NaN (uyarısız nanmean)."""
    sonlu = np.isfinite(yigin)
    say = sonlu.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(say > 0, np.where(sonlu, yigin, 0.0).sum(axis=0) / np.maximum(say, 1), np.nan)


def _normalize(x: np.ndarray) -> np.ndarray:
    """Genişleyen ortalama |·| ile ölçekle, /2, ±1'e kırp → ortalama |skor| ≈ 0,5, tavan 1 (Carver'ın 10/20'si)."""
    olcek = _genisleyen_ort_abs(x, EWMAC_ISINMA)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.clip(x / olcek / 2.0, -1.0, 1.0)


def _log(c: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(c) & (c > 0), np.log(c), np.nan)


def _tanim_disi(out: np.ndarray) -> np.ndarray:
    out[: min(MIN_BAR, out.size)] = np.nan
    return out


# ---------------------------------------------------------------------------------------------------
# Tekil aileler
# ---------------------------------------------------------------------------------------------------
def ewmac_seri(close) -> np.ndarray:
    """Sürekli trend skoru ∈ [−1, 1], bar başına NEDENSEL; ilk `MIN_BAR` bar NaN (TSMOM ile aynı tanım aralığı)."""
    c = np.asarray(close, dtype=float)
    n = c.size
    if n == 0:
        return np.full(0, np.nan)
    lc = _log(c)
    _, sigma = Q.seriler(c)
    ciftler = []
    for f, s in EWMAC_CIFTLERI:
        with np.errstate(divide="ignore", invalid="ignore"):
            ham = (_ema(lc, f) - _ema(lc, s)) / np.where(sigma > 0, sigma, np.nan)
        olcek = _genisleyen_ort_abs(ham, EWMAC_ISINMA)
        with np.errstate(divide="ignore", invalid="ignore"):
            ciftler.append(ham / olcek)
    birlesik = _sonlu_ortalama(np.vstack(ciftler))
    olcek2 = _genisleyen_ort_abs(birlesik, EWMAC_ISINMA)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.clip(birlesik / olcek2 / 2.0, -1.0, 1.0)
    return _tanim_disi(out)


def kirilim_seri(close) -> np.ndarray:
    """Donchian kırılımı: pencere başına (c − (max+min)/2) / (max − min) ∈ [−½, ½], span L/4 EMA ile yumuşatılıp ×2;
    pencerelerin ortalaması ∈ [−1, 1]. Aralık sıfırsa (düz fiyat) o pencere 0 katkı verir."""
    c = np.asarray(close, dtype=float)
    n = c.size
    if n == 0:
        return np.full(0, np.nan)
    s = pd.Series(c)
    parcalar = []
    for L in KIRILIM_PENCERELERI:
        yuksek = s.rolling(L, min_periods=L).max().to_numpy()
        dusuk = s.rolling(L, min_periods=L).min().to_numpy()
        aralik = yuksek - dusuk
        with np.errstate(divide="ignore", invalid="ignore"):
            ham = np.where(aralik > 0, (c - (yuksek + dusuk) / 2.0) / aralik, np.where(np.isfinite(aralik), 0.0, np.nan))
        parcalar.append(2.0 * _ema(ham, max(L // 4, 1)))
    out = np.clip(_sonlu_ortalama(np.vstack(parcalar)), -1.0, 1.0)
    return _tanim_disi(out)


def birlesik_seri(close) -> np.ndarray:
    """Tahmin birleşimi (Carver): tsmom, ewmac, kırılım — her biri genişleyen |·| ile ölçeklenir, eşit ağırlıkla
    ortalanır, sonra yeniden normalize edilir. Bileşenlerin ölçeği farklıdır (tsmom ayrık ±⅓/±1, kırılım sınırlı);
    ölçeklemeden ortalamak birini sessizce ağır basar hâle getirirdi."""
    c = np.asarray(close, dtype=float)
    if c.size == 0:
        return np.full(0, np.nan)
    bilesen = []
    for x in (Q.seriler(c)[0], ewmac_seri(c), kirilim_seri(c)):
        olcek = _genisleyen_ort_abs(x, MIN_BAR)
        with np.errstate(divide="ignore", invalid="ignore"):
            bilesen.append(x / olcek)
    m = _sonlu_ortalama(np.vstack(bilesen))
    olcek2 = _genisleyen_ort_abs(m, MIN_BAR)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.clip(m / olcek2 / 2.0, -1.0, 1.0)
    return _tanim_disi(out)


# ---------------------------------------------------------------------------------------------------
# Kesitsel ailelerin sembol başı HAM girdileri (sıra panelde alınır)
# ---------------------------------------------------------------------------------------------------
def mom_12_1(close) -> np.ndarray:
    lc = _log(np.asarray(close, dtype=float))
    out = np.full(lc.size, np.nan)
    if lc.size > MOM_UFUK:
        out[MOM_UFUK:] = lc[MOM_UFUK - MOM_ATLA:-MOM_ATLA] - lc[:-MOM_UFUK]
    return _tanim_disi(out)


def getiri_21(close) -> np.ndarray:
    lc = _log(np.asarray(close, dtype=float))
    out = np.full(lc.size, np.nan)
    if lc.size > DONUS_UFUK:
        out[DONUS_UFUK:] = lc[DONUS_UFUK:] - lc[:-DONUS_UFUK]
    return _tanim_disi(out)


def yakinlik_52h(close) -> np.ndarray:
    c_ham = np.asarray(close, dtype=float)
    c = np.where(np.isfinite(c_ham) & (c_ham > 0), c_ham, np.nan)
    tepe = pd.Series(c).rolling(YUKSEK_PENCERE, min_periods=YUKSEK_PENCERE).max().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(tepe > 0, c / tepe - 1.0, np.nan)
    return _tanim_disi(out)


_KESIT_HAM = {"kesitsel": (mom_12_1, 1.0), "donus": (getiri_21, -1.0), "yuksek52": (yakinlik_52h, 1.0)}


def kesitsel_sira(ham: np.ndarray) -> np.ndarray:
    """T×N ham değer → aynı günün kesitsel sırası [−1, 1] (en düşük −1, en yüksek +1, eşitlikte ortalama sıra).
    O gün sonlu değeri olan enstrüman < `KESIT_MIN` ise satır NaN."""
    ham_c = np.where(np.isfinite(ham), ham, np.nan)
    df = pd.DataFrame(ham_c)
    r = df.rank(axis=1, method="average").to_numpy()
    n = np.isfinite(ham_c).sum(axis=1, keepdims=True).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (r - (n + 1.0) / 2.0) / ((n - 1.0) / 2.0)
    return np.where((n >= KESIT_MIN) & np.isfinite(ham_c), s, np.nan)


def tekil_seri(close, aile: str) -> np.ndarray:
    """Tekil ailenin serisi. Kesitsel aile için ValueError (o aile evren ister → `panel_skorlari`)."""
    if aile == "tsmom":
        return Q.seriler(close)[0]
    if aile == "ewmac":
        return ewmac_seri(close)
    if aile == "kirilim":
        return kirilim_seri(close)
    if aile == "birlesik":
        return birlesik_seri(close)
    if aile in KESITSEL_AILELER:
        raise ValueError(f"{aile!r} kesitsel bir ailedir — evren gerekir (panel_skorlari)")
    raise ValueError(f"bilinmeyen skor ailesi: {aile!r} (geçerli: {AILELER})")


def panel_skorlari(C: np.ndarray, aile: str) -> np.ndarray:
    """T×N kapanış paneli → T×N skor. Tekil aile her sütunun KENDİ işlem günlerinde (NaN atlanarak) hesaplanır ve
    panele geri yerleşir; kesitsel ailede sütun başı ham girdi aynı yolla kurulur, sonra o günün sırası alınır."""
    if aile not in AILELER:
        raise ValueError(f"bilinmeyen skor ailesi: {aile!r} (geçerli: {AILELER})")
    T, N = C.shape
    ham = np.full((T, N), np.nan)
    fn, isaret = _KESIT_HAM.get(aile, (None, 1.0))
    for j in range(N):
        m = np.isfinite(C[:, j]) & (C[:, j] > 0)
        if m.sum() < 2:
            continue
        c = C[m, j]
        ham[m, j] = isaret * fn(c) if fn is not None else tekil_seri(c, aile)
    return kesitsel_sira(ham) if fn is not None else ham


# ---------------------------------------------------------------------------------------------------
# Canlı GÖLGE özeti (strateji metadata'sı + pano) — kararı DEĞİŞTİRMEZ
# ---------------------------------------------------------------------------------------------------
def golge_kipi() -> str:
    """`QUANT_AILE_GOLGE`: on (varsayılan) | off. Tanınmayan değer → on (gölge ölçü kararı etkilemez)."""
    v = (os.getenv("QUANT_AILE_GOLGE") or "on").strip().lower()
    return "off" if v in ("off", "0", "false", "kapali") else "on"


def canli_ozet(close) -> dict | None:
    """Son barın tekil aile skorları + kesitsel ailelerin HAM girdileri (sıra evren ister; burada tek sembol var).
    Geçmiş < MIN_BAR ise None. Sonlu olmayan değer None (0 değil — ölçüm yokluğu sıfır gibi yazılmaz)."""
    c = np.asarray(close, dtype=float)
    if c.size < MIN_BAR + 1:
        return None

    def _son(x: np.ndarray, nd: int = 4) -> float | None:
        v = float(x[-1]) if x.size else math.nan
        return round(v, nd) if math.isfinite(v) else None

    return {"tsmom": _son(Q.seriler(c)[0]), "ewmac": _son(ewmac_seri(c)), "kirilim": _son(kirilim_seri(c)),
            "birlesik": _son(birlesik_seri(c)), "mom_12_1": _son(mom_12_1(c), 5), "getiri_21": _son(getiri_21(c), 5),
            "yakinlik_52h": _son(yakinlik_52h(c), 5)}
