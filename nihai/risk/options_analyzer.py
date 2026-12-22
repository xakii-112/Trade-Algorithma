"""
options_analyzer.py — Opsiyon zinciri analizi, Greekler, IV rank, likidite filtresi.

PDF Referansları:
- Madde 21 : Opsiyon likidite ve zincir sağlığı (OI, hacim, makas, DTE)
- Madde 27 : Portföy Greek limitleri (net Delta/Theta/Vega/Gamma)
- Madde 28 : Vade, atama, pin riski; 0DTE
- Madde 29 : Uzlaşma stili (Amerikan/Avrupa, fiziki/nakit, endeks/1256)
- Madde 16 : IV Rank/Percentile — yüksek/düşük IV rejimi
- Madde 17 : IV Crush — şişmiş IV ile uzun opsiyon alma
"""
from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

import numpy as np
import pandas as pd
from loguru import logger

# Tur-80: vollib'in greek modülü `scipy.stats`'ı çeker (import ≈1,3 sn) ve bu modülü import eden
# HER süreç — tarayıcı, pano, backtest, replay alt süreci — Greek hesaplamasa da o vergiyi
# ödüyordu. Varlık ucuzca sorulur; asıl import ilk Greek hesabında BİR KEZ yapılır ve başarısız
# olursa eskisi gibi vollib'siz dala düşülür.
_VOLLIB_BULUNDU = importlib.util.find_spec("vollib") is not None
_VOLLIB_FNS: tuple | None = None
if not _VOLLIB_BULUNDU:
    logger.warning("vollib bulunamadı — Greekler basit yaklaşımla hesaplanacak.")


def _vollib_fns() -> tuple | None:
    """(delta, gamma, theta, vega, implied_volatility) — ilk çağrıda import; yoksa None."""
    global _VOLLIB_FNS, _VOLLIB_BULUNDU
    if _VOLLIB_FNS is None and _VOLLIB_BULUNDU:
        try:
            from vollib.black_scholes.greeks.analytical import delta, gamma, theta, vega
            from vollib.black_scholes.implied_volatility import implied_volatility
            _VOLLIB_FNS = (delta, gamma, theta, vega, implied_volatility)
        except Exception:
            _VOLLIB_BULUNDU = False
            logger.warning("vollib bulunamadı — Greekler basit yaklaşımla hesaplanacak.")
    return _VOLLIB_FNS


def __getattr__(name: str):
    """`HAS_VOLLIB` eski anlamını korur: "vollib KULLANILABİLİR mi". Okunduğu an import denenir →
    paket bulunup import EDİLEMİYORSA False + uyarı (Codex incelemesi: tembel sürümde ilk Greek
    çağrısına kadar True kalıyordu). Bayrağı okumayan süreç importu hiç ödemez (PEP 562)."""
    if name == "HAS_VOLLIB":
        return _vollib_fns() is not None
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


OptionType = Literal["c", "p"]

# Madde 29 — Endeks/ETF/Hisse meta tablo (basitleştirilmiş)
# Gerçek ürün listesi için OCC + broker dokümantasyonuna bakılır.
EUROPEAN_CASH_SETTLED_INDEX = {"SPX", "SPXW", "NDX", "VIX", "RUT", "XSP"}
SECTION_1256 = EUROPEAN_CASH_SETTLED_INDEX  # ABD: endeks opsiyonları 60/40


def settlement_style(symbol: str) -> dict:
    """Madde 29 — Kullanım stili + uzlaşma + vergi rejimi."""
    sym = symbol.upper()
    if sym in EUROPEAN_CASH_SETTLED_INDEX:
        return {"exercise": "European", "settlement": "Cash", "tax_1256": True}
    return {"exercise": "American", "settlement": "Physical", "tax_1256": False}


# ---------------------------------------------------------------------------
# Greekler
# ---------------------------------------------------------------------------
@dataclass
class GreekSet:
    delta: float
    gamma: float
    theta: float   # günlük (theta/365)
    vega: float    # %1 IV değişimi için
    iv: float


def _greeks_without_vollib(
    *, option_type: OptionType, S: float, K: float, T: float, r: float,
    market_price: float | None, sigma: float | None,
) -> GreekSet | None:
    """vollib YOKKEN Greekler — `nihai/ai` kendi Black-Scholes çekirdeğiyle (Tur-37).

    ÖNCE NE VARDI: `delta=±0.5, gamma=0.02, theta=-0.05, vega=0.10` — UYDURMA SABİTLER.
    Bu sayılar hiçbir S/K/T/σ'ya bakmıyordu; ATM 30 günlük bir kontratla 6 aylık derin OTM
    bir kontrat AYNI Greekleri alıyordu ve Madde 27 portföy Greek limitleri o sabitlerin
    üstünde işliyordu. Yani ölçüm YOKLUĞU bir ölçüm gibi raporlanıyordu (Tur-31'in IV Rank
    dersinin birebir tekrarı) — üstelik burada KARAR YOLUNDA.

    ŞİMDİ: `nihai/ai/options_math.implied_vol` (Brent kök bulma; Newton'un aksine derin
    OTM'de vega≈0 iken ıraksamaz) + `nihai/ai/quant_math.bs_greeks` (kapalı-form BS).
    İkisi de SAF MATEMATİKTİR — fit edilmiş parametresi, öğrenilmiş kenar iddiası, kanıt
    kapısı gerektiren bir modeli YOKTUR. Anayasanın koruduğu şey kanıtlanmamış MODELİN
    karara girmesidir; determinist bir formülün uydurma sabitin yerini alması o kapıyla
    ilgili değildir, tam tersine kapının ölçtüğü sayıyı dürüstleştirir.

    BİRİM HİZASI (ölçüldü, 6 ondalığa kadar birebir): `quant_math.bs_greeks` theta'yı YILLIK,
    vega'yı 1,0 vol birimi başına verir; `GreekSet` sözleşmesi (= vollib) theta'yı GÜNLÜK,
    vega'yı %1 IV başına ister → `/365` ve `/100`. Bu dönüşüm atlanırsa vollib'li ve
    vollib'siz yollar 365 ve 100 kat ayrışır — sessiz ve ölümcül bir tutarsızlık olurdu.

    SON ÇARE: AI katmanı da çözemezse (import yok / IV kökü yok / girdi dejenere) `None`
    döner. Uydurma sabitlere GERİ DÖNÜLMEZ: `compute_greeks`'in vollib'li dalı da
    çözemediğinde zaten None döndürüyor ve çağıranlar bunu bekliyor (`estimate_atm_iv`
    `if g and 0 < g.iv < 5.0` ile süzüyor). Yanlış sayı, sayı yokluğundan kötüdür."""
    try:
        from nihai.ai.options_math import implied_vol
        from nihai.ai.quant_math import bs_greeks
    except Exception as e:      # noqa: BLE001 — opsiyon yolu AI katmanına bağımlı olamaz
        logger.debug(f"[greeks] AI matematik katmanı yüklenemedi: {e}")
        return None

    if sigma is None:
        if market_price is None or market_price <= 0:
            return None
        sigma = implied_vol(market_price, S, K, T, r, option_type)
        if sigma is None:
            return None
    g = bs_greeks(S, K, T, r, sigma, option_type)
    if g is None:
        return None
    return _sonlu_greek(GreekSet(delta=g["delta"], gamma=g["gamma"],
                                 theta=g["theta"] / 365.0,     # yıllık → günlük (vollib sözleşmesi)
                                 vega=g["vega"] / 100.0,       # 1,0 vol birimi → %1 (vollib sözleşmesi)
                                 iv=float(sigma)))


def _sonlu_greek(g: GreekSet) -> GreekSet | None:
    """Tur-131 (BULGU-131-4): sonlu olmayan tek bir Greek → None. NaN theta/vega Madde 27 portföy toplamını
    NaN'a çevirip `within_caps`'ı sessizce geçiriyordu; ölçülemeyen Greek uydurulmaz, kontrat seçilmez."""
    try:
        degerler = [float(x) for x in (g.delta, g.gamma, g.theta, g.vega, g.iv)]
    except (TypeError, ValueError):
        return None
    return g if all(math.isfinite(x) for x in degerler) else None


def compute_greeks(
    *, option_type: OptionType, S: float, K: float, T: float, r: float = 0.05,
    market_price: float | None = None, sigma: float | None = None,
) -> GreekSet | None:
    """
    Black-Scholes Greekler. T = yıl cinsinden vadeye kalan süre.
    market_price verilirse implied vol çözülür; aksi halde sigma gerekir.
    """
    # Tur-131 (BULGU-131-4, Gemini 4. denetim): `inf` S/K/T/r eskiden geçiyordu → vollib theta/vega NaN dönüyordu.
    try:
        if not all(math.isfinite(float(v)) for v in (S, K, T, r)):
            return None
    except (TypeError, ValueError):
        return None
    if T <= 0 or S <= 0 or K <= 0:
        return None
    if sigma is not None and not (math.isfinite(sigma) and sigma > 0):
        # Tur-128 (BULGU-128-24): negatif/sıfır/NaN σ fiziksel değildir; vollib dalı onu çözüp NEGATİF gamma ve
        # pozitif theta döndürüyordu (Madde 27 portföy Greek toplamına girer). Ölçülemeyen → None (uydurma yok).
        return None

    fns = _vollib_fns()
    if fns is None:
        return _greeks_without_vollib(option_type=option_type, S=S, K=K, T=T, r=r,
                                      market_price=market_price, sigma=sigma)
    delta, gamma, theta, vega, implied_volatility = fns

    try:
        if sigma is None:
            if market_price is None or market_price <= 0:
                return None
            sigma = implied_volatility(market_price, S, K, T, r, option_type)

        d = delta(option_type, S, K, T, r, sigma)
        g = gamma(option_type, S, K, T, r, sigma)
        th = theta(option_type, S, K, T, r, sigma)  # vollib günlük döner
        v = vega(option_type, S, K, T, r, sigma)
        return _sonlu_greek(GreekSet(delta=d, gamma=g, theta=th, vega=v, iv=sigma))
    except Exception as e:
        logger.debug(f"[greeks] çözümlenemedi: {e}")
        return None


# ---------------------------------------------------------------------------
# IV Rank — Madde 16
# ---------------------------------------------------------------------------
def iv_rank(current_iv: float, iv_history: pd.Series) -> float:
    """IVR = (current - min) / (max - min) * 100. iv_history son 52 haftalık ATM IV."""
    # Tur-128 (BULGU-128-24): tümü NaN geçmişte `hi - lo < 1e-9` NaN için False → NaN dönüyordu. Ölçülemeyen
    # sıra nötr 50 (mevcut "geçmiş yok" sözleşmesiyle aynı).
    iv_history = pd.to_numeric(iv_history, errors="coerce")
    iv_history = iv_history[np.isfinite(iv_history.to_numpy(dtype=float))]
    if iv_history.empty or current_iv is None or not math.isfinite(float(current_iv)):
        return 50.0
    lo, hi = iv_history.min(), iv_history.max()
    if hi - lo < 1e-9:
        return 50.0
    return float(np.clip((current_iv - lo) / (hi - lo) * 100, 0, 100))


def estimate_atm_iv(calls_df: pd.DataFrame, underlying: float, dte: int,
                    r: float | None = None) -> float | None:
    """
    Madde 16 — Zincirden ATM'ye en yakın call ile implied vol tahmini.

    Canlı sinyal yolunda IV Rank beslemek için kullanılır (önceden iv_rank
    yalnızca opsiyon seçim yolunda hesaplanıyordu; hisse sinyaline None gidiyordu).
    """
    if isinstance(underlying, bool) or isinstance(dte, bool):
        return None
    try:
        und = float(underlying)
        dte_f = float(dte)
    except (TypeError, ValueError):
        return None
    if calls_df is None or calls_df.empty or not (math.isfinite(und) and und > 0) or not (math.isfinite(dte_f) and dte_f > 0):
        return None
    if r is None:
        # Tur-136 (BULGU-136-O8): faiz 0,05 olarak İKİNCİ kez sabitlenmişti; tek kaynak `CONFIG.backtest.risk_free_rate`
        # (bugün aynı değer → bit-denk). Temettü verimi (q) ve Amerikan erken kullanım primi HÂLÂ modellenmez: temettü
        # ödeyen dayanakta call'dan çıkarılan IV aşağı yanlıdır (rapor §5).
        from nihai.config import CONFIG
        r = CONFIG.backtest.risk_free_rate
    df = calls_df.copy()
    if "strike" not in df.columns:
        return None
    df["_strike_num"] = pd.to_numeric(df["strike"], errors="coerce")
    df = df[np.isfinite(df["_strike_num"].to_numpy(dtype=float)) & (df["_strike_num"] > 0)]
    if df.empty:
        return None
    df["atm_dist"] = (df["_strike_num"] - und).abs()
    df = df.sort_values("atm_dist")
    T = dte_f / 365.0
    for _, row in df.head(5).iterrows():
        try:
            bid = float(row.get("bid") if row.get("bid") is not None else 0.0)
        except (TypeError, ValueError):
            bid = 0.0
        try:
            ask = float(row.get("ask") if row.get("ask") is not None else 0.0)
        except (TypeError, ValueError):
            ask = 0.0
        try:
            last_p = float(row.get("lastPrice") if row.get("lastPrice") is not None else 0.0)
        except (TypeError, ValueError):
            last_p = 0.0
        bid = bid if math.isfinite(bid) else 0.0
        ask = ask if math.isfinite(ask) else 0.0
        last_p = last_p if math.isfinite(last_p) else 0.0
        mid = (bid + ask) / 2 if (bid > 0 and ask >= bid) else (last_p if last_p > 0 else 0.0)
        if not (math.isfinite(mid) and mid > 0):
            continue
        g = compute_greeks(option_type="c", S=und, K=float(row["_strike_num"]),
                           T=T, r=r, market_price=mid)
        if g and 0 < g.iv < 5.0:
            return g.iv
    return None


def _iki_tarafli_mid(df: pd.DataFrame | None) -> pd.Series:
    """strike → iki taraflı kotasyon ortası (bid > 0, ask ≥ bid, sonlu). Yinelenen strike'ın ortalaması."""
    if df is None or df.empty or not {"strike", "bid", "ask"} <= set(df.columns):
        return pd.Series(dtype=float)
    d = df[["strike", "bid", "ask"]].apply(pd.to_numeric, errors="coerce")
    d = d[np.isfinite(d.to_numpy(dtype=float)).all(axis=1)]
    d = d[(d["bid"] > 0) & (d["ask"] >= d["bid"]) & (d["strike"] > 0)]
    if d.empty:
        return pd.Series(dtype=float)
    return ((d["bid"] + d["ask"]) / 2).groupby(d["strike"]).mean()


def estimate_atm_iv_forward(calls_df: pd.DataFrame | None, puts_df: pd.DataFrame | None, underlying: float, dte: int,
                            r: float | None = None) -> float | None:
    """Madde 16 — parite-forward ATM IV (Tur-176, BULGU-176-1; şimdilik GÖLGE: karar loguna `ATM_IV_F` olarak yazılır).

    `estimate_atm_iv` spot'a en yakın TEK call'dan Avrupa BS + q = 0 ile IV çıkarır. Üç sistematik kusur (sentetik zincirde
    referansa karşı ölçüldü, `tests/test_tur176_*`): (1) temettü ödeyen dayanakta q = 0 call IV'sini AŞAĞI çeker; (2) spot iki
    strike'ın ortasını geçince seçilen strike değişir ve IV gülümsemenin eğimi kadar SIÇRAR; (3) tek kotasyonun gürültüsü
    doğrudan IV'ye geçer, iki taraflı kotasyon yoksa bayat `lastPrice` kullanılır. Canlı karar logunda ardışık 15 dk gözlem
    arası |Δlog IV| ortancası 0,0328 — Dolt serisinin bir İŞ GÜNLÜK değişimiyle (0,0311) aynı.

    Burada: aynı vadeden call + put; spot'a en yakın 3 strike'ta parite forward'ı F = K + e^{rT}(C − P) (ortanca) — temettü
    F'nin içindedir, q varsayılmaz; F'yi çevreleyen iki strike'ta call ve put IV'leri Black-76 ile (BS, s = F·e^{−rT}) çözülüp
    ortalanır ve F'ye doğrusal ara değerlenir. Yalnız iki taraflı kotasyon; çözülemezse None (lastPrice'a DÜŞÜLMEZ)."""
    if isinstance(underlying, bool) or isinstance(dte, bool) or dte is None:
        return None
    try:
        und = float(underlying)
        dte_f = float(dte)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(und) and und > 0) or not (math.isfinite(dte_f) and dte_f > 0):
        return None
    if r is None:
        from nihai.config import CONFIG
        r = CONFIG.backtest.risk_free_rate
    if isinstance(r, bool):
        return None
    try:
        r = float(r)
    except (TypeError, ValueError):
        return None
    T = dte_f / 365.0
    if not math.isfinite(r) or abs(r * T) >= 500.0:
        return None
    from nihai.ai.options_math import implied_vol
    c, p = _iki_tarafli_mid(calls_df), _iki_tarafli_mid(puts_df)
    ortak = sorted(set(c.index) & set(p.index))
    if not ortak:
        return None
    disk = math.exp(r * T)
    yakin = sorted(ortak, key=lambda k: abs(k - und))[:3]
    F = float(np.median([k + disk * (c[k] - p[k]) for k in yakin]))
    if not (math.isfinite(F) and F > 0):
        return None
    s_fwd = F / disk

    def _iv(k: float) -> float | None:
        vs = [implied_vol(float(c[k]), s_fwd, float(k), T, r, "c"), implied_vol(float(p[k]), s_fwd, float(k), T, r, "p")]
        ok = [float(v) for v in vs if v is not None and 0 < v < 5.0]
        return float(np.mean(ok)) if ok else None

    alt = [k for k in ortak if k <= F]
    ust = [k for k in ortak if k > F]
    k_lo, k_hi = (max(alt) if alt else None), (min(ust) if ust else None)
    iv_lo = _iv(k_lo) if k_lo is not None else None
    iv_hi = _iv(k_hi) if k_hi is not None else None
    if iv_lo is not None and iv_hi is not None and k_lo is not None and k_hi is not None and k_hi > k_lo:
        w = (F - k_lo) / (k_hi - k_lo)
        return iv_lo + w * (iv_hi - iv_lo)
    return iv_lo if iv_lo is not None else iv_hi


# ---------------------------------------------------------------------------
# Zincir filtresi — Madde 21
# ---------------------------------------------------------------------------
@dataclass
class ChainHealthResult:
    accepted: pd.DataFrame
    rejected_count: int
    reasons: dict[str, int]


def filter_liquid_chain(
    chain: pd.DataFrame,
    *,
    min_oi: int,
    min_volume: int,
    max_spread_pct: float,
) -> ChainHealthResult:
    """Madde 21 — ilikit strike'ları eler."""
    if chain.empty:
        return ChainHealthResult(chain, 0, {})

    df = chain.copy()
    # Tur-161 (11O-9): metin/bozuk bid/ask aritmetik öncesi sayısala çevrilir
    bid_f = pd.to_numeric(df["bid"], errors="coerce")
    ask_f = pd.to_numeric(df["ask"], errors="coerce")
    oi_f = pd.to_numeric(df["openInterest"], errors="coerce").fillna(0)
    vol_f = pd.to_numeric(df["volume"], errors="coerce").fillna(0)
    df["mid"] = (bid_f + ask_f) / 2
    # Tur-127 (BULGU-127-5): `.clip(lower=0)` ask=0 ya da ask<bid (çapraz/bozuk) kotasyonu %0 spread'e
    # çeviriyordu → en LİKİT kontrat diye 1. sıraya oturuyordu (bid=5, ask=0 → mid 2,5, spread %0).
    # Bozuk kotasyon gizlenmez, ayrı sebeple elenir; geçerli satırlarda spread zaten ≥ 0.
    mask_quote = (np.isfinite(bid_f) & np.isfinite(ask_f) & (ask_f > 0) & (ask_f >= bid_f)).astype(bool)
    df["spread"] = (ask_f - bid_f).clip(lower=0)
    df["spread_pct"] = np.where(df["mid"] > 0, df["spread"] / df["mid"], np.inf)

    reasons: dict[str, int] = {}
    mask_oi = oi_f >= min_oi
    mask_vol = vol_f >= min_volume
    mask_spread = (df["spread_pct"] <= max_spread_pct) & mask_quote
    mask_pos = bid_f > 0

    reasons["LOW_OI"] = int((~mask_oi).sum())
    reasons["LOW_VOL"] = int((~mask_vol).sum())
    reasons["WIDE_SPREAD"] = int((~mask_spread).sum())
    reasons["NO_BID"] = int((~mask_pos).sum())
    reasons["INVALID_QUOTE"] = int((~mask_quote).sum())

    keep = mask_oi & mask_vol & mask_spread & mask_pos
    return ChainHealthResult(df[keep], int((~keep).sum()), reasons)


# ---------------------------------------------------------------------------
# Vade / DTE / Pin riski — Madde 28
# ---------------------------------------------------------------------------
def days_to_expiry(expiry: str, *, as_of: date | None = None) -> int:
    """Vadeye kalan TAKVİM günü. `as_of` karar anının tarihidir (replay/backtest barı); verilmezse BUGÜNÜN
    **ET** tarihi. Tur-127 (BULGU-127-3): eskiden `date.today()` = makinenin yerel (TR) tarihi — ABD
    seansının son 7 saatinde bir gün ileri, ve tarihsel barda bugünün tarihi (vadesi 'geçmiş' sayılırdı)."""
    if as_of is None:
        from nihai.data.market_calendar import now_et_naive
        as_of = now_et_naive().date()
    return (datetime.strptime(expiry, "%Y-%m-%d").date() - as_of).days


def is_pin_risk(strike: float, underlying: float, dte: int) -> bool:
    """Vade günü ATM'ye yakın ise pin riski. underlying DAYANAK fiyatı olmalı (prim değil)."""
    if underlying <= 0:
        return False
    return dte <= 1 and abs(strike - underlying) / underlying < 0.005


def assignment_risk_short_call(strike: float, underlying: float, days_to_ex_div: int | None) -> bool:
    """Madde 28 — ex-div öncesi ITM call'da erken atama riski (YAZAN tarafı).

    Bu sistem opsiyon YAZMAZ (tek bacak LONG call/put) → fonksiyonun canlı çağıranı
    yoktur ve bilinçle öyle bırakılmıştır: çok-bacaklı/kredi yapıları eklenirse
    kısa bacağın kapısı budur. LONG tarafın karşılığı `early_exercise_risk`'tir."""
    if days_to_ex_div is None:
        return False
    return underlying > strike and 0 <= days_to_ex_div <= 1


def early_exercise_risk(
    *,
    option_type: str,
    strike: float,
    underlying: float,
    option_mid: float | None,
    days_to_ex_div: int | None,
    dividend: float | None = None,
    symbol: str | None = None,
    window_days: int = 1,
) -> dict:
    """Madde 25 — ex-temettü öncesi ITM **LONG CALL**'ın erken-kullanım eşiği (Tur-58).

    `assignment_risk_short_call` yıllardır kodluydu ve **hiçbir üretim çağıranı yoktu**
    (yalnız testler ve OPTİMİZASYON_LOG); dahası bu sistemde uygulanamazdı, çünkü kısa
    bacak YOK. Uzun bacakta olay AYNIDIR ama işareti terstir:

        ex-tarihte dayanak ≈ D kadar düşer. Uzun call temettüyü ALMAZ; içsel değerin
        ≈D'sini kaybeder. Kayıp yalnız kontratı ex-tarihten ÖNCE KULLANARAK önlenir ve
        kullanmak zaman değerini (ekstrinsik) feda eder. Yani **ekstrinsik < D** olduğu
        anda pozisyon "erken kullan ya da temettüyü yitir" ikilemine girer.

    Bu bir tahmin DEĞİL bir aritmetiktir (ACI DERS #3 kapsamı dışıdır — kanıt kapısı
    kanıtlanmamış MODELİ karar yolundan uzak tutar, determinist bir kimliği değil).

    ÖLÇÜM YOKLUĞU sözleşmesi (Tur-31/34): temettü TUTARI bilinmiyorsa `measured=False`
    döner ve karar yalnız "ITM + ex-güne ≤ window_days" sezgiseline dayanır — çağıran
    ikisini AYIRT EDEBİLİR ve bu projede varsayılan davranış sezgiselde **işaretlemek**,
    ölçülmüşte de yine işaretlemektir (bloke etmek `EXDIV_GUARD=block` ile OPT-IN).

    Avrupa/nakit uzlaşılı (Madde 29 · Section 1256: SPX/NDX/VIX/RUT/XSP) kontratta erken
    kullanım YOKTUR → risk yapısı gereği False; sebep taşınır ki "ölçmedik" ile
    "olamaz" karışmasın.
    """
    out: dict = {"risk": False, "measured": dividend is not None and dividend > 0,
                 "extrinsic": None, "dividend": dividend, "days_to_ex_div": days_to_ex_div,
                 "reason": "NO_EX_DIV"}
    if symbol and settlement_style(symbol).get("exercise") == "European":
        out["reason"] = "EUROPEAN_NO_EARLY_EXERCISE"
        out["measured"] = True      # ÖLÇÜLMEDİ değil, YAPISAL olarak yok
        return out
    if (option_type or "").lower() != "c":
        out["reason"] = "PUT_NO_EX_DIV_RISK"        # temettü düşüşü put'un LEHİNEDİR
        return out
    if days_to_ex_div is None:
        out["reason"] = "EX_DIV_DATE_UNKNOWN"
        return out
    if not (1 <= days_to_ex_div <= window_days):
        # Tur-128 (BULGU-128-25): ex-günün KENDİSİ (0) pencere dışıdır — o gün hisse temettü kadar düşük açılmıştır,
        # kullanım temettüyü artık yakalamaz, yalnız zaman değerini yok eder.
        out["reason"] = f"EX_DIV_IN_{days_to_ex_div}_DAYS"
        return out
    if not (math.isfinite(underlying) and math.isfinite(strike)):
        out["measured"] = False                    # Tur-202 (BULGU-202-10): NaN dayanak "temettüyü karşılıyor" okunuyordu
        out["reason"] = "UNDERLYING_UNMEASURED"
        return out
    if underlying <= 0 or strike <= 0 or underlying <= strike:
        out["reason"] = "OTM_NO_EARLY_EXERCISE"     # ITM olmayan call kullanılmaz
        return out

    intrinsic = underlying - strike
    if option_mid is not None and option_mid > 0:
        out["extrinsic"] = max(option_mid - intrinsic, 0.0)
    if out["measured"] and out["extrinsic"] is not None:
        # Tur-128 (BULGU-128-25, Gemini 3. tur): ex-günden önceki piyasa ortası temettü düşüşünü ZATEN fiyatlar:
        # mid = max(S−K, C_tut), C_tut ≈ P + (S−D) − K·e^(−rT). Dolayısıyla `mid − (S−K)` = [P + K(1−e^(−rT))] − D;
        # bunu D ile kıyaslamak D'yi İKİNCİ kez düşmekti (gerçek test P + faiz < 2D oluyordu) ve tutmanın daha
        # değerli olduğu kontratı (S=105, K=100, D=2, mid 5,50 > kullanım 5,00) işaretliyordu. Doğru eşik: tutmanın
        # (sonrası) zaman değeri D'yi karşılamıyor ⟺ mid ≈ içsel. Kotasyon gürültüsü için tolerans: max(1¢, D'nin %5'i).
        # Tolerans SABİT bir tik (1¢): D ile ölçeklenen tolerans büyük temettüde, tutmanın açıkça daha değerli olduğu
        # kontratı işaretliyordu (D = 5 → 0,25; Gemini ikinci inceleme). Ekstrinsik 0 iken tutma değeri yalnız üst sınırdır.
        tol = 0.01
        out["tutma_zaman_degeri"] = (out["extrinsic"] + float(dividend or 0.0)) if out["extrinsic"] > 0 else None
        out["risk"] = out["extrinsic"] <= tol
        out["reason"] = ("EXDIV_EXTRINSIC_BELOW_DIV" if out["risk"]
                         else "EXDIV_EXTRINSIC_COVERS_DIV")
        return out
    # Tutar (veya prim) yok → yalnız sezgisel: ex-güne ≤ window ve ITM
    out["risk"] = True
    out["measured"] = False
    out["reason"] = "EXDIV_ITM_UNMEASURED"
    return out


# ---------------------------------------------------------------------------
# Portföy Greek toplama — Madde 27
# ---------------------------------------------------------------------------
@dataclass
class PortfolioGreeks:
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0

    def add_position(self, g: GreekSet, contracts: int, multiplier: int = 100) -> None:
        # BUG düzeltmesi: vollib theta/vega de delta/gamma gibi HİSSE-BAŞI döner;
        # pozisyon değeri için ×100 (kontrat çarpanı) gerekir. Eski kod theta/vega'yı
        # ×100'süz topluyordu → net theta/vega 100× küçük → Madde 27 theta/vega
        # tavanları (örn. -50 $/gün, 300 vega) ASLA tetiklenmiyordu. Cap'ler pozisyon
        # ölçeğinde kalibre (delta 200 ≈ "200 hisse eşdeğeri") → hepsi 'scale' ile.
        scale = contracts * multiplier
        self.delta += g.delta * scale
        self.gamma += g.gamma * scale
        self.theta += g.theta * scale
        self.vega += g.vega * scale

    def within_caps(self, caps) -> tuple[bool, list[str]]:
        breaches = []
        # Tur-131 (BULGU-131-4): NaN toplam her karşılaştırmada False döner → 4 tavanı da aşan portföy
        # `(True, [])` alıyordu. Ölçülemeyen toplam bir İHLALDİR (kapı kapalı yönde başarısız olur).
        for ad in ("delta", "gamma", "theta", "vega"):
            if not math.isfinite(getattr(self, ad)):
                breaches.append(f"NET_{ad.upper()}_OLCULEMEDI")
        if breaches:
            return (False, breaches)
        if abs(self.delta) > caps.max_net_delta:
            breaches.append(f"NET_DELTA {self.delta:.0f} > {caps.max_net_delta}")
        if self.theta < caps.max_net_theta:
            breaches.append(f"NET_THETA {self.theta:.2f} < {caps.max_net_theta}")
        if abs(self.vega) > caps.max_net_vega:
            breaches.append(f"NET_VEGA {self.vega:.0f} > {caps.max_net_vega}")
        if abs(self.gamma) > caps.max_net_gamma:
            breaches.append(f"NET_GAMMA {self.gamma:.2f} > {caps.max_net_gamma}")
        return (len(breaches) == 0, breaches)
