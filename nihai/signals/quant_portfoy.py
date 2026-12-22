"""quant_portfoy.py — quant sinyalinden HEDEF AĞIRLIKLI, oynaklık hedefli portföy kurucu (Tur-121).

Neden var: Tur-101 (BULGU-101-2) quant çekirdeğinin sembol başı Sharpe'ının TEK portföyde yarıya indiğini ölçtü
(2018-26: sembol başı 0,97 ↔ canlı tavanlı portföy, 8 rastgele tarama sırası 0,38–0,57). Canlı motor her sinyali
AYRI bir işlem olarak boyutlar (risk %1,5 / 3σ stop) ve paylaşılan tavan (net yön 2×, sektör 3) hangi sembole
önce ulaşılırsa onunla dolar: 23 LONG adaydan 7-11'i TAM boyutta tutulur, gerisi hiç tutulmaz; bileşimi tarama
sırası belirler. Literatürün kanonik trend portföyü (Moskowitz-Ooi-Pedersen 2012; Hurst-Ooi-Pedersen 2017;
Baltas-Kosowski 2020) bunun tersini yapar: HER sinyali tutar, ağırlığı skor / σ ile orantılı kurar ve portföyün
TOPLAM öngörülen oynaklığını bir hedefe ölçekler. Bu modül o kurucuyu saf numpy ile verir:

  1. SKOR AİLELERİ (bar başına, NEDENSEL):
       · "tsmom" — `quant.seriler` skoru (21/63/252 gün işaret ortalaması ∈ {±⅓, ±1}); canlı çekirdeğin AYNISI.
       · "ewmac" — sürekli trend (Carver 2015, EWMA kesişimi): (EMA_f − EMA_s)(ln fiyat) / σ_günlük, 4 çift
         (8/32, 16/64, 32/128, 64/256); her çift kendi GENİŞLEYEN ortalama |·|'sıyla normalize, ortalaması bir kez
         daha normalize, /2 ve ±1'e kırpılır → ortalama |skor| ≈ 0,5, tavan 1. Ölçek GEÇMİŞTEN (genişleyen
         pencere) gelir → gelecek bilgisi yok; Carver'ın havuzlanmış sabit ölçek çarpanları KULLANILMADI çünkü
         onlar örneklem içinde kalibre edilmiş sayılardır.
  2. RİSK MODELİ: σ_i = çekirdeğin EWMA σ'sı (λ = 0,94, `quant.seriler`); korelasyon R = normalize ağırlıklı EWMA
     kovaryansından (λ = 0,99, yarı ömür ≈ 69 gün; eksik gün/geç listelenen enstrüman ağırlık normalizasyonuyla
     yanlılıksız). Σ = diag(σ) R diag(σ).
  3. HEDEF AĞIRLIK: ham_i = skor_i / σ_i (birim skor başına eşit risk) → portföyün ex-ante σ'sı hedefe ölçeklenir
     → tavanlar SIRAYLA: isim (|w| ≤ 0,25), grup brüt (≤ 0,75 = canlının "sektör başı 3 isim"i), toplam brüt (≤ 2,0
     = Reg T / net yön tavanı). Tavan sonrası yeniden kaldıraç YOK (tavan bağlıysa portföy hedefin altında kalır).
  4. İŞLEM BANDI: mevcut ağırlık hedefin ±%25'i içindeyse işlem yok; dışındaysa bandın KENARINA işlem (Carver
     tamponu). İşaret değişimi ya da hedef 0 → tam işlem (çıkış net kalır).
  5. SİMÜLASYON: karar t kapanışında (yalnız ≤ t verisi), infaz t+1 AÇILIŞINDA (motorun konvansiyonu), maliyet
     oran × |Δw| (motorun `stock_slippage_pct`'si), getiri kapanıştan kapanışa. Finansman maliyeti YOK (canlı motorun
     backtest'iyle aynı varsayım; kaldıraçlı kolda iyimserdir — raporda beyan edilir).

Sözleşme: bu modül KARAR VERMEZ, emir göndermez. Canlı karar yolu (`strategy.generate_signal` → `RiskManager`) bu
turda değişmedi; modülün canlı kullanımı salt-okunur PLAN'dır (`plan()`, `/api/quant/trend_portfoy`). Kurucunun
ölçüldüğü yer `research/tur121_quant_portfoy.py` (ön-kayıtlı); varsayılanların ölçülmüş kapı sonucuna bağlanışı
`KARNE` dosyasından okunur.

CLI: python -m nihai.signals.quant_portfoy [--evren odak|odak+etf|etf] [--skor tsmom|ewmac] [--uzun-kisa]
     → bugünkü hedef ağırlık planı (araştırma önbelleği `~/nihai_hist/piyasalar`; ağa çıkmaz, `--indir` ile çıkar).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nihai.signals import quant as Q
from nihai.signals import quant_aileler as QA
from nihai.signals.quant_aileler import (  # noqa: F401 — Tur-121 adları geriye uyumlu kalır
    EWMAC_CIFTLERI,
    EWMAC_ISINMA,
    _ema,
    _genisleyen_ort_abs,
    ewmac_seri,
)

ROOT = Path(__file__).resolve().parents[2]
KARNE = ROOT / "data" / "tur121_quant_portfoy_karnesi.json"
KARNE_122 = ROOT / "data" / "tur122_quant_aileler_karnesi.json"

KOR_LAMBDA = 0.99            # korelasyon EWMA'sı (yarı ömür ln½/ln0,99 ≈ 69 gün)
SKOR_AILELERI = QA.AILELER     # Tur-122: 7 aile (tekil 4 + kesitsel 3) — tek kaynak quant_aileler

# ÇOK VARLIKLI ETF KOLU (Tur-121): ABD'de listeli, Alpaca'da işlem gören, 2008'den önce açılmış ETF'ler. ABD hisse
# endeksleri (SPY/QQQ/IWM) BİLEREK yok — odak listesinde zaten var; kol "hisse dışı + ABD dışı" çeşitlendirmedir.
ETF_EVRENI: dict[str, tuple[str, ...]] = {
    "ETF_HISSE_INTL": ("EFA", "EEM", "EWJ", "VGK", "FXI", "EWZ"),
    "ETF_TAHVIL": ("TLT", "IEF", "SHY", "LQD", "HYG", "TIP", "EMB"),
    "ETF_EMTIA": ("GLD", "SLV", "USO", "UNG", "DBA", "DBC"),
    "ETF_DOVIZ": ("FXE", "FXY", "UUP"),
    "ETF_GAYRIMENKUL": ("VNQ",),
}


def etf_gruplari() -> dict[str, str]:
    """{sembol: sınıf} — ETF kolunun grup tavanı sınıf başınadır."""
    return {s: g for g, ss in ETF_EVRENI.items() for s in ss}


@dataclass(frozen=True)
class Ayar:
    """Kurucunun ön-kayıtlı parametreleri (Tur-121 docstring'iyle birebir; değiştiren ölçümü yeniden koşar)."""
    hedef_sigma: float = 0.15           # yıllık ex-ante portföy σ hedefi
    gun: int = 252                      # yıllıklaştırma
    isim_tavani: float = 0.25           # |w_i| ≤ özkaynağın %25'i
    grup_tavani: float = 0.75           # grup brüt ≤ 0,75 (= canlının "sektör başı 3 isim" × isim tavanı)
    brut_tavan: float = 2.0             # toplam brüt ≤ 2× (Reg T; canlı net yön tavanı)
    uzun_yalniz: bool = True            # canlı kural (hisse); ETF kolu kollarda ikisi de ölçülür
    bant: float = 0.25                  # göreli işlem bandı (0 = her gün tam hedef)
    maliyet: float = 0.001              # taraf başı oran × |Δw| (CONFIG.backtest.stock_slippage_pct)
    skor: str = "tsmom"                 # quant_aileler.AILELER'den biri
    uzun_yalniz_gruplar: tuple[str, ...] = field(default_factory=tuple)   # yalnız bu gruplarda uzun-yalnız
    # Tur-127 (BULGU-127-23): korelasyonu PSD'ye onar. KAPALI varsayılan BİLİNÇLİ: 2026-11-18'de kilitlenen ileri
    # sınamanın kanarya koşusunda 15.624 matrisin 364'ü (%2,3) PSD DEĞİL (λ_min −1,89'a kadar); onarım AÇIKKEN
    # kilit doğrulaması 7 kolun 7'sinde düşüyor (`research.ileri_quant_portfoy.dogrula`). Ön-kayıtlı model donuk
    # kalır; onarımın etkisi Tur-127 raporunda TEŞHİS (kapısız) olarak ölçüldü, açmak yeni ön-kayıt ister.
    psd_onar: bool = False


# 1) Skor aileleri — tek kaynak `quant_aileler` (Tur-122; `QA.tekil_seri` / `QA.panel_skorlari`).
#    Tur-123: geriye-uyum sarmalayıcısı `skor_serisi` üretimde çağıransızdı → silindi.

# ---------------------------------------------------------------------------------------------------
# 2) Risk modeli — eksik veriye dayanıklı (normalize ağırlıklı) EWMA korelasyonu
# ---------------------------------------------------------------------------------------------------
class EwmaKorelasyon:
    """S_ij = Σ_k (1−λ)λ^k x_i x_j m_i m_j,  W_ij = Σ_k (1−λ)λ^k m_i m_j  →  kov = S / W.
    m = o gün getirisi olan enstrüman maskesi. Geç listelenen enstrüman öncesindeki sıfır dolgusundan yanlılık
    almaz (W yalnız ortak günleri sayar). Korelasyon = kov_ij / √(kov_ii kov_jj), ortak geçmiş yoksa 0."""

    def __init__(self, n: int, lam: float = KOR_LAMBDA, psd_onar: bool = False) -> None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError(f"n >= 0 tam sayı olmalı (verilen: {n!r})")
        if isinstance(lam, bool):
            raise ValueError("lam bool olamaz")
        lam_f = float(lam)
        if not (math.isfinite(lam_f) and 0.0 <= lam_f < 1.0):
            raise ValueError(f"lam [0, 1) aralığında olmalı (verilen: {lam!r})")
        self.lam = lam_f
        self.psd_onar = bool(psd_onar)
        self.S = np.zeros((n, n))
        self.W = np.zeros((n, n))

    def guncelle(self, r: np.ndarray) -> None:
        m = np.isfinite(r)
        x = np.where(m, r, 0.0)
        mf = m.astype(float)
        self.S = self.lam * self.S + (1.0 - self.lam) * np.outer(x, x)
        self.W = self.lam * self.W + (1.0 - self.lam) * np.outer(mf, mf)

    def kor(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            kov = np.where(self.W > 0, self.S / np.where(self.W > 0, self.W, 1.0), 0.0)
            d = np.sqrt(np.clip(np.diag(kov), 0.0, None))
            R = kov / np.outer(d, d)
        R = np.where(np.isfinite(R), R, 0.0)
        np.fill_diagonal(R, 1.0)
        R = np.clip(R, -1.0, 1.0)
        return _psd_onar(R) if self.psd_onar else R


def _psd_onar(R: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Pozitif yarı-tanımlı değilse en yakın geçerli korelasyon matrisine çek (özdeğer kırpma + birim köşegen).

    Tur-127 (BULGU-127-23): çift-bazlı (pairwise) W normalizasyonu her ikiliyi KENDİ ortak günleriyle ölçer →
    farklı geçmiş uzunluklu evrende matris PSD olmayabilir (ör. [[1,1,−1],[1,1,1],[−1,1,1]], λ_min = −1) ve
    w'Σw negatif çıkar (ex-ante σ'da `max(·,0)` onu 0'a kırpar, hedef σ ölçeği şişer). Yalnız λ_min < −tol iken
    dokunulur: PSD matris BİT-DENK döner — 2026-11-18 kilitli ileri sınamanın ağırlıkları değişmez (ölçüldü)."""
    if R.shape[0] < 2:
        return R
    try:
        vals, vecs = np.linalg.eigh(0.5 * (R + R.T))
    except np.linalg.LinAlgError:
        return R
    if float(vals.min()) >= -tol:
        return R
    S = (vecs * np.maximum(vals, 0.0)) @ vecs.T
    d = np.sqrt(np.clip(np.diag(S), 1e-12, None))
    S = S / np.outer(d, d)
    np.fill_diagonal(S, 1.0)
    return np.clip(S, -1.0, 1.0)


# ---------------------------------------------------------------------------------------------------
# 3) Hedef ağırlık
# ---------------------------------------------------------------------------------------------------
def hedef_agirlik(skor: np.ndarray, sigma: np.ndarray, kor: np.ndarray, ayar: Ayar = Ayar(),
                  gruplar: list[str] | None = None) -> tuple[np.ndarray, dict]:
    """Tek günün hedef ağırlıkları (özkaynak kesri, işaretli). skor/σ NaN olan enstrüman 0 alır.
    Dönen bilgi: ex-ante σ (tavan öncesi/sonrası), ölçek k, bağlayan tavanlar."""
    skor_arr = np.asarray(skor, float).reshape(-1)
    s = np.where(np.isfinite(skor_arr), skor_arr, 0.0)
    sg = np.asarray(sigma, float).reshape(-1)
    n = s.size
    bilgi: dict = {"aktif": 0, "baglayan": [], "sigma_once": 0.0, "sigma_sonra": 0.0, "k": 0.0}
    if (n == 0 or sg.size != n
            or isinstance(ayar.gun, bool) or not math.isfinite(ayar.gun) or ayar.gun <= 0
            or isinstance(ayar.hedef_sigma, bool) or not math.isfinite(ayar.hedef_sigma) or ayar.hedef_sigma <= 0
            or isinstance(ayar.isim_tavani, bool) or not math.isfinite(ayar.isim_tavani) or ayar.isim_tavani <= 0
            or isinstance(ayar.grup_tavani, bool) or not math.isfinite(ayar.grup_tavani) or ayar.grup_tavani < 0
            or isinstance(ayar.brut_tavan, bool) or not math.isfinite(ayar.brut_tavan) or ayar.brut_tavan <= 0):
        return np.zeros(n), bilgi
    if gruplar is not None and len(gruplar) != n:
        return np.zeros(n), bilgi
    ok = np.isfinite(sg) & (sg > 0)
    s = np.where(ok, s, 0.0)
    gr = list(gruplar) if gruplar is not None else ["_"] * n
    if ayar.uzun_yalniz:
        s = np.maximum(s, 0.0)
    elif ayar.uzun_yalniz_gruplar:
        uy = np.array([g in ayar.uzun_yalniz_gruplar for g in gr])
        s = np.where(uy, np.maximum(s, 0.0), s)
    ham = np.where(ok & (s != 0), s / np.where(ok, sg, 1.0), 0.0)
    bilgi["aktif"] = int(np.count_nonzero(ham))
    if not np.any(ham) or not np.all(np.isfinite(ham)):
        return np.zeros(n), bilgi
    kor_arr = np.asarray(kor, float)
    if kor_arr.shape != (n, n):
        return np.zeros(n), bilgi
    Sig = np.outer(sg, sg) * kor_arr
    Sig = np.where(np.isfinite(Sig), Sig, 0.0)
    Sig = 0.5 * Sig + 0.5 * Sig.T
    raw_var = float(ham @ Sig @ ham)
    if not math.isfinite(raw_var) or raw_var <= 0.0:
        return np.zeros(n), bilgi
    sp = math.sqrt(raw_var)
    k = ayar.hedef_sigma / math.sqrt(ayar.gun) / sp
    if not math.isfinite(k) or k <= 0.0:
        return np.zeros(n), bilgi
    w = k * ham
    if not np.all(np.isfinite(w)):
        return np.zeros(n), bilgi
    v_once = float(w @ Sig @ w)
    bilgi["sigma_once"] = round(math.sqrt(v_once if math.isfinite(v_once) and v_once > 0.0 else 0.0) * math.sqrt(ayar.gun), 6)
    if np.any(np.abs(w) > ayar.isim_tavani):
        bilgi["baglayan"].append("isim")
        w = np.clip(w, -ayar.isim_tavani, ayar.isim_tavani)
    if ayar.grup_tavani > 0:
        for g in sorted(set(gr) - {"_"}):
            idx = np.array([x == g for x in gr])
            brut = float(np.abs(w[idx]).sum())
            if brut > ayar.grup_tavani:
                bilgi["baglayan"].append(f"grup:{g}")
                w[idx] *= ayar.grup_tavani / brut
    brut = float(np.abs(w).sum())
    if brut > ayar.brut_tavan:
        bilgi["baglayan"].append("brut")
        w *= ayar.brut_tavan / brut
    v_sonra = float(w @ Sig @ w)
    bilgi["sigma_sonra"] = round(math.sqrt(v_sonra if math.isfinite(v_sonra) and v_sonra > 0.0 else 0.0) * math.sqrt(ayar.gun), 6)
    bilgi["k"] = float(k)
    return w, bilgi


def bant_uygula(mevcut: np.ndarray, hedef: np.ndarray, oran: float) -> np.ndarray:
    """Carver tamponu, göreli: |h − w*| ≤ oran·|w*| → işlem yok; dışında bandın kenarına. İşaret değişimi ya da
    w* = 0 → tam w* (çıkış ve yön değişimi bandla geciktirilmez)."""
    h = np.asarray(mevcut, float)
    w = np.asarray(hedef, float)
    if isinstance(oran, bool) or not math.isfinite(oran) or oran <= 0:
        return w.copy()
    b = oran * np.abs(w)
    yeni = np.clip(h, w - b, w + b)
    tam = (w == 0) | (np.sign(h) != np.sign(w))
    return np.where(tam, w, yeni)


# ---------------------------------------------------------------------------------------------------
# 4) Panel → hedef ağırlık serisi → simülasyon
# ---------------------------------------------------------------------------------------------------
def panel_kur(data: dict[str, pd.DataFrame], son: str | None = None) -> tuple[pd.DatetimeIndex, list[str],
                                                                             np.ndarray, np.ndarray]:
    """{sembol: OHLC df} → (birleşik tarih, semboller, AÇILIŞ T×N, KAPANIŞ T×N). Eksik gün NaN (doldurulmaz)."""
    semboller = [s for s, d in data.items() if d is not None and not d.empty]
    # Tur-157 (BULGU-157-D7): saat dilimli ve dilimsiz endeksler karışınca günlük endeks ET takvim gününe indirgenir.
    # Tur-159 (10Y-8): tümü TZ-aware olan (tümü UTC ya da UTC + America/New_York karışık) seriler de ortak TZ-naive
    # UTC'ye hizalanır; böylece hem farklı saat dilimleri hem naive `bas`/`son` kıyasları TypeError atmaz. Tümü zaten
    # TZ-naive ise dokunulmaz (bit-denk; ön-kayıt kilidi korunur).
    tz_durum = {pd.DatetimeIndex(data[s].index).tz is not None for s in semboller}
    if len(tz_durum) > 1:
        def _gun(d: pd.DataFrame) -> pd.DataFrame:
            ix = pd.DatetimeIndex(d.index)
            ix = ix.tz_convert("America/New_York").tz_localize(None) if ix.tz is not None else ix
            return d.set_axis(ix.normalize())
        data = {s: (_gun(data[s]) if s in semboller else data[s]) for s in data}
    elif tz_durum == {True}:
        def _utc_naive(d: pd.DataFrame) -> pd.DataFrame:
            ix = pd.DatetimeIndex(d.index).tz_convert("UTC").tz_localize(None)
            return d.set_axis(ix)
        data = {s: (_utc_naive(data[s]) if s in semboller else data[s]) for s in data}
    idx = pd.DatetimeIndex(sorted({t for s in semboller for t in data[s].index if not pd.isna(t)})) if semboller \
        else pd.DatetimeIndex([])
    if son is not None:
        ts_son = pd.Timestamp(son)
        if ts_son.tzinfo is not None:
            ts_son = ts_son.tz_convert("UTC").tz_localize(None)
        idx = idx[idx < ts_son]
    O = np.full((len(idx), len(semboller)), np.nan)
    C = np.full((len(idx), len(semboller)), np.nan)
    for j, s in enumerate(semboller):
        d = data[s][~data[s].index.duplicated(keep="last")].reindex(idx)
        O[:, j] = d["open"].to_numpy(float)
        C[:, j] = d["close"].to_numpy(float)
    return idx, semboller, O, C


def _sembol_dizileri(C: np.ndarray, aile: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Her sütunun KENDİ işlem günlerinde (NaN atlanarak) σ ve log getiri; skor `QA.panel_skorlari`ndan (tekil aile
    sütun başı, kesitsel aile aynı günün sırası). Hepsi panele geri yerleştirilir."""
    T, N = C.shape
    sg = np.full((T, N), np.nan)
    lr = np.full((T, N), np.nan)
    for j in range(N):
        m = np.isfinite(C[:, j]) & (C[:, j] > 0)
        if m.sum() < 2:
            continue
        c = C[m, j]
        sg[m, j] = Q.seriler(c)[1]
        r = np.full(c.size, np.nan)
        r[1:] = np.diff(np.log(c))
        lr[m, j] = r
    return QA.panel_skorlari(C, aile), sg, lr


def agirlik_serisi(C: np.ndarray, ayar: Ayar = Ayar(), gruplar: list[str] | None = None,
                   bas: int = 0) -> tuple[np.ndarray, dict]:
    """T×N HEDEF ağırlık: W[t] yalnız ≤ t verisiyle (t kapanışında karar). t < bas → 0 (değerlendirme başlamadı;
    sinyal ve kovaryans yine ısınır). Dönen bilgi: gün başına aktif sayısı, ex-ante σ, bağlayan tavan sayıları."""
    T, N = C.shape
    sk, sg, lr = _sembol_dizileri(C, ayar.skor)
    kor = EwmaKorelasyon(N, psd_onar=ayar.psd_onar)
    W = np.zeros((T, N))
    baglayan: dict[str, int] = {}
    aktif: list[int] = []
    sig_ex: list[float] = []
    for t in range(T):
        kor.guncelle(lr[t])
        if t < bas:
            continue
        canli = np.isfinite(C[t]) & np.isfinite(sk[t]) & np.isfinite(sg[t]) & (sg[t] > 0)
        if not canli.any():
            continue
        w, b = hedef_agirlik(np.where(canli, sk[t], np.nan), np.where(canli, sg[t], np.nan), kor.kor(), ayar,
                             gruplar)
        W[t] = w
        aktif.append(b["aktif"])
        sig_ex.append(b.get("sigma_sonra", 0.0))
        for k in b["baglayan"]:
            baglayan[k] = baglayan.get(k, 0) + 1
    return W, {"aktif_ort": float(np.mean(aktif)) if aktif else 0.0,
               "sigma_ex_ante_ort": float(np.mean(sig_ex)) if sig_ex else 0.0,
               "baglayan": baglayan, "karar_gunu": len(aktif)}


def simule(O: np.ndarray, C: np.ndarray, W: np.ndarray, ayar: Ayar = Ayar(), bas: int = 0) -> dict:
    """W[t] (t kapanışında karar) t+1 AÇILIŞINDA uygulanır. Dönen r[t] = (t−1 kapanış → t kapanış) özkaynak getirisi,
    t ≥ bas+1 için. Eksik açılış önceki kapanışla, eksik kapanış ileri doldurulmuş kapanışla değerlenir (fiyat
    değişimi 0; geçmiş bilgisi — gelecek değil). Hiç fiyatı olmamış enstrüman ağırlık alamaz.

    Tur-132 (BULGU-132-3, Gemini 5. denetim K3): açılışı DA kapanışı DA olmayan gün (işlem durdurma / veri deliği)
    İŞLEM GÜNÜ DEĞİLDİR — pozisyon o gün değiştirilemez, TAŞINIR. Eskiden `Of` ileri doldurulduğu için o gün de
    "açılış var" sayılıp pozisyon eski fiyattan hayalet kapatılıyordu: 2 gün durdurulup −%80 açılan hissede portföy
    %0 zarar yazıyordu. Şimdi kayıp, işlem yeniden başladığı ilk açılışta gerçekleşir."""
    if isinstance(ayar.maliyet, bool) or not math.isfinite(ayar.maliyet) or ayar.maliyet < 0:
        raise ValueError(f"maliyet sonlu ve >= 0 olmalı (verilen: {ayar.maliyet!r})")
    T, N = C.shape
    # Tur-157 (BULGU-157-D7, Gemini 9. nesil): dışarıdan NaN/inf ağırlık geçilince `e1 = NaN` iflas eşiğini atlayıp r'ye NaN
    # sızıyordu. Sonlu olmayan hedef ağırlık "pozisyon yok" (0) sayılır (`agirlik_serisi` çıktısında özdeş).
    W = np.where(np.isfinite(np.asarray(W, dtype=float)), W, 0.0)
    acilis_var = np.isfinite(O) & (O > 0)
    kapanis_var = np.isfinite(C) & (C > 0)
    # Tur-135 (BULGU-135-8K5a, Gemini 8. denetim): açılışı OLAN ama kapanışı EKSİK gün (O = 50, C = NaN, dün 100) `ffill`
    # ile dünkü 100'ü kapanış sayıyordu → gün içi +%100 hayalet ralli; 50'den tutulan KISA pozisyon −%100 "iflas"
    # yazıyordu (gerçek kâr +%50). Değerleme fiyatı: kapanış varsa kapanış, yoksa o günün AÇILIŞI (gün içi değişim 0,
    # gece boşluğu açılışta gerçekleşir), ikisi de yoksa önceki değerleme (durdurma; Tur-132 K3).
    Cf = pd.DataFrame(np.where(kapanis_var, C, np.where(acilis_var, O, np.nan))).ffill().to_numpy()
    onceki_c = np.vstack([np.full((1, N), np.nan), Cf[:-1]])
    # Tur-134 (BULGU-134-H1, Gemini 6. denetim): açılışı EKSİK ama kapanışı olan gün (O=NaN, C=20, dün 100) önceki
    # kapanışla (100) dolduruluyordu → strateji −%80'lik günü dünkü fiyattan çıkıp %0 zararla atlatmış görünüyordu.
    # Bilinmeyen açılıştan işlem yapılamaz; o gün en erken bilinen fiyat KAPANIŞtır → işlem kapanışta (gece+gün içi
    # hareket mevcut pozisyona yazılır). İkisi de yoksa (durdurma) önceki kapanış + pozisyon taşınır (Tur-132 K3).
    Of = np.where(acilis_var, O, np.where(kapanis_var, C, onceki_c))
    islem_gunu = acilis_var | kapanis_var
    h = np.zeros(N)
    r = np.zeros(T)
    devir = np.zeros(T)
    brut = np.zeros(T)
    net = np.zeros(T)
    for t in range(max(bas, 0) + 1, T):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            g1 = np.where(np.isfinite(Of[t]) & np.isfinite(Cf[t - 1]) & (Cf[t - 1] > 0), Of[t] / Cf[t - 1] - 1.0, 0.0)
            g1 = np.where(h != 0.0, g1, 0.0)
            e1 = 1.0 + float(h @ g1)
        if not math.isfinite(e1) or e1 <= 0:
            # Tur-128 (BULGU-128-13): gece boşluğu özkaynağı sildi → İFLAS (ya da taşan kaldıraç).
            r[t] = -1.0
            break
        h = h * (1.0 + g1) / e1
        hedef = np.where(np.isfinite(Of[t]), np.where(islem_gunu[t], W[t - 1], h), 0.0)
        # Tur-134 (BULGU-134-H1): `agirlik_serisi` durmuş varlığı canlı saymayıp bütçeyi kalanlara dağıtıyor, burada
        # ise durmuş pozisyon TAŞINIYOR → brüt `brut_tavan`ı aşıyordu (2,0 tavanda 5,33). Taşınan brüt, işlem gören
        # varlıkların hedefinden düşülür (oransal küçültme; büyütme yok).
        dur = np.isfinite(Of[t]) & ~islem_gunu[t]
        if dur.any():
            oda = max(ayar.brut_tavan - float(np.abs(h[dur]).sum()), 0.0)
            aktif_brut = float(np.abs(hedef[~dur]).sum())
            if aktif_brut > oda:
                hedef = np.where(dur, hedef, hedef * (oda / aktif_brut if aktif_brut > 0 else 0.0))
        yeni = bant_uygula(h, hedef, ayar.bant)
        # Tur-135 (BULGU-135-8K5b, Gemini 8. denetim): tampon brüt tavan ölçeklemesinden SONRA uygulandığı için brüt
        # `brut_tavan`ı aşıyordu (2,0 tavanda olağan [1,6 0,4] → [1,2 0,8] geçişinde 2,10, durdurmalı günde 2,30).
        # Tampon sonrası brüt tavanı aşarsa işlem gören bacaklar oransal küçültülür (durmuş pozisyon değiştirilemez).
        if float(np.abs(yeni).sum()) > ayar.brut_tavan + 1e-12:
            oda2 = max(ayar.brut_tavan - float(np.abs(yeni[dur]).sum()), 0.0)
            akt = float(np.abs(yeni[~dur]).sum())
            if akt > 0:
                yeni = np.where(dur, yeni, yeni * min(1.0, oda2 / akt))
        d = float(np.abs(yeni - h).sum())
        e1 *= 1.0 - ayar.maliyet * d
        h = yeni
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            g2 = np.where(np.isfinite(Cf[t]) & np.isfinite(Of[t]) & (Of[t] > 0), Cf[t] / Of[t] - 1.0, 0.0)
            g2 = np.where(h != 0.0, g2, 0.0)
            e2 = 1.0 + float(h @ g2)
        if not math.isfinite(e1) or e1 <= 0 or not math.isfinite(e2) or e2 <= 0:
            r[t] = -1.0          # maliyet ya da gün içi hareket özkaynağı sildi → iflas (Tur-128)
            devir[t] = d
            break
        r_adim = e1 * e2 - 1.0
        if not math.isfinite(r_adim):
            r[t] = -1.0
            devir[t] = d
            break
        h = h * (1.0 + g2) / e2
        r[t] = r_adim
        devir[t] = d
        brut[t] = float(np.abs(h).sum())
        net[t] = float(h.sum())
    s = slice(max(bas, 0) + 1, T)
    return {"r": r[s], "devir": devir[s], "brut": brut[s], "net": net[s], "bas": max(bas, 0) + 1}


def kos(data: dict[str, pd.DataFrame], ayar: Ayar = Ayar(), gruplar: dict[str, str] | None = None,
        bas: str | None = None, son: str | None = None) -> dict:
    """Uçtan uca: panel → hedef ağırlık → simülasyon. `bas` = değerlendirmenin ilk karar günü (bu tarihten önce
    pozisyon yok). Dönen: tarihli getiri serisi + yıllık devir/brüt/net + kurucu bilgisi."""
    idx, semboller, O, C = panel_kur(data, son)
    if bas is not None:
        ts_bas = pd.Timestamp(bas)
        if ts_bas.tzinfo is not None:
            ts_bas = ts_bas.tz_convert("UTC").tz_localize(None)
        t0 = int((idx < ts_bas).sum())
    else:
        t0 = 0
    gr = [(gruplar or {}).get(s, "_") for s in semboller]
    W, bilgi = agirlik_serisi(C, ayar, gr, bas=t0)
    sim = simule(O, C, W, ayar, bas=t0)
    r = pd.Series(sim["r"], index=idx[sim["bas"]:])
    return {"r": r, "semboller": semboller, "gruplar": gr,
            "devir_yillik": float(sim["devir"].mean() * ayar.gun) if sim["devir"].size else 0.0,
            "brut_ort": float(sim["brut"].mean()) if sim["brut"].size else 0.0,
            "net_ort": float(sim["net"].mean()) if sim["net"].size else 0.0,
            "kurucu": bilgi, "ayar": asdict(ayar)}


# ---------------------------------------------------------------------------------------------------
# 5) Canlı PLAN (salt-okunur) — bugünkü hedef ağırlıklar
# ---------------------------------------------------------------------------------------------------
def karne_hukmu() -> dict:
    """Tur-121 karnesinin ön-kayıtlı hükümleri (yoksa boş). Plan varsayılanları buna bağlıdır:
    H2 geçtiyse skor 'ewmac', H3 geçtiyse ETF kolu açık; H1 geçtiyse plan 'öneri', geçmediyse 'bilgi'."""
    try:
        k = json.loads(KARNE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(k, dict):
        return {}
    h = k.get("hukum")
    return dict(h) if isinstance(h, dict) else {}


def aile_karnesi() -> dict:
    """Tur-122 karnesi (yoksa boş). `onerilen_skor` ancak ön-koşul F tuttuysa ve AILELER içindeyse geçerlidir."""
    try:
        k = json.loads(KARNE_122.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(k, dict):
        return {}
    ok_f = k.get("on_kosul_f")
    if not isinstance(ok_f, dict) or not ok_f.get("tamam") or k.get("onerilen_skor") not in QA.AILELER:
        return {}
    h = k.get("hukum")
    return {"onerilen_skor": k["onerilen_skor"], "hukum": dict(h) if isinstance(h, dict) else {}}


def varsayilanlar() -> dict:
    """Planın varsayılanları ön-kayıtlı karnelerden: skor = Tur-122'nin önerdiği aile (yoksa Tur-121 H2 → EWMAC, o da
    yoksa TSMOM); ETF kolu = Tur-121 H3; kip = Tur-121 H1. Karne yoksa ölçülmemiş = en temkinli (tsmom/kapalı/bilgi)."""
    h = karne_hukmu()
    a = aile_karnesi()
    skor = a.get("onerilen_skor") or ("ewmac" if h.get("H2") is True else "tsmom")
    return {"skor": skor,
            "etf_kolu": bool(h.get("H3") is True),
            "kip": "oneri" if h.get("H1") is True else "bilgi",
            "hukum": h, "aile_hukmu": a.get("hukum") or {}}


def plan(data: dict[str, pd.DataFrame], ayar: Ayar = Ayar(), gruplar: dict[str, str] | None = None) -> dict:
    """Son kapanıştaki hedef ağırlıklar. data: {sembol: günlük OHLC (≥ Q.MIN_BAR bar)}. Gün içi bar verilirse
    reddedilir (skor ufukları GÜN cinsindendir — `quant.gunluk_mu`)."""
    data = {s: d for s, d in data.items() if d is not None and not d.empty}
    gunluk_degil = [s for s, d in data.items() if not Q.gunluk_mu(d.index)]
    if gunluk_degil:
        return {"hazir": False, "neden": "GUNLUK_BAR_GEREKLI", "semboller": gunluk_degil}
    idx, semboller, _, C = panel_kur(data)
    if len(idx) < Q.MIN_BAR + 1 or not semboller:
        return {"hazir": False, "neden": "YETERSIZ_GECMIS", "gerekli_bar": Q.MIN_BAR + 1, "bar": int(len(idx))}
    gr = [(gruplar or {}).get(s, "_") for s in semboller]
    sk, sg, lr = _sembol_dizileri(C, ayar.skor)
    kor = EwmaKorelasyon(len(semboller), psd_onar=ayar.psd_onar)
    for t in range(len(idx)):
        kor.guncelle(lr[t])
    t = len(idx) - 1
    canli = np.isfinite(C[t]) & np.isfinite(sk[t]) & np.isfinite(sg[t]) & (sg[t] > 0)
    w, b = hedef_agirlik(np.where(canli, sk[t], np.nan), np.where(canli, sg[t], np.nan), kor.kor(), ayar, gr)
    satir: list[dict[str, Any]] = []
    for j, s in enumerate(semboller):
        satir.append({"sembol": s, "grup": gr[j],
                      "skor": None if not np.isfinite(sk[t, j]) else round(float(sk[t, j]), 4),
                      "sigma_yillik": None if not np.isfinite(sg[t, j]) else round(float(sg[t, j]) * math.sqrt(ayar.gun), 4),
                      "agirlik": round(float(w[j]), 4),
                      "durum": "VERI_YOK" if not canli[j] else ("TUT" if w[j] != 0 else "SIFIR")})
    satir.sort(key=lambda x: -abs(x["agirlik"]))
    return {"hazir": True, "tarih": str(idx[t].date()), "ayar": asdict(ayar),
            "brut": round(float(np.abs(w).sum()), 4), "net": round(float(w.sum()), 4),
            "sigma_ex_ante": b.get("sigma_sonra"), "sigma_tavan_oncesi": b.get("sigma_once"),
            "baglayan": b["baglayan"], "aktif": b["aktif"], "satirlar": satir}


def _cli() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Tur-121 quant hedef-ağırlık planı (salt-okunur)")
    ap.add_argument("--evren", choices=("odak", "odak+etf", "etf"), default=None)
    ap.add_argument("--skor", choices=SKOR_AILELERI, default=None)
    ap.add_argument("--uzun-kisa", action="store_true", help="ETF kolunda kısa (hisse odak her zaman uzun-yalnız)")
    ap.add_argument("--indir", action="store_true", help="önbellekte olmayan sembolü yfinance'ten indir (ağ)")
    a = ap.parse_args()
    from nihai.config import get_sector
    from research import piyasalar as P
    from research import quant_kayma as QK
    v = varsayilanlar()
    evren = a.evren or ("odak+etf" if v["etf_kolu"] else "odak")
    gruplar: dict[str, str] = {}
    if evren in ("odak", "odak+etf"):
        gruplar.update({s: get_sector(s) for s in QK.izleme_listesi()})
    if evren in ("odak+etf", "etf"):
        gruplar.update(etf_gruplari())
    data = {s: P.yukle(s, fetch=a.indir) for s in gruplar}
    uzun_gr = tuple(g for g in set(gruplar.values()) if not g.startswith("ETF_")) if a.uzun_kisa else ()
    ayar = Ayar(skor=a.skor or v["skor"], uzun_yalniz=not a.uzun_kisa, uzun_yalniz_gruplar=uzun_gr)
    p = plan(data, ayar, gruplar)
    if not p.get("hazir"):
        print(json.dumps(p, ensure_ascii=False))
        return
    print(f"Tur-121 quant planı — {p['tarih']} · evren {evren} · skor {ayar.skor} · kip {v['kip']} "
          f"(karne hükmü: {v['hukum'] or 'yok'})")
    print(f"brüt {p['brut']:.2f} · net {p['net']:.2f} · ex-ante σ {p['sigma_ex_ante']} · bağlayan {p['baglayan']}")
    for x in p["satirlar"]:
        if x["agirlik"] != 0:
            print(f"  {x['sembol']:<6} {x['grup']:<16} skor {x['skor']:>7} σ {x['sigma_yillik']:>7} w {x['agirlik']:>7}")


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    _cli()
