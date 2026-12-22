"""quant.py — İSTATİSTİKSEL (quant) sinyal çekirdeği (Tur-97).

Sistemin kural tabanlı detektörleri (kırılım, RSI uyumsuzluğu, MACD, Donchian…) GÖSTERGE desenine
bakar. Tur-96 onları 14 piyasada aynı motorla ölçtü: 10 algoritmanın Sharpe medyanı 14 piyasanın
13'ünde NEGATİF. Bu modül karar yoluna literatürün iki sağlam quant yapısını koyar:

  1. ZAMAN SERİSİ MOMENTUMU (Moskowitz-Ooi-Pedersen 2012; çok ufuklu biçim Hurst-Ooi-Pedersen 2017):
     yön skoru = 21 / 63 / 252 GÜNLÜK log getirinin işaretlerinin ortalaması ∈ {−1, −⅓, +⅓, +1}.
  2. OYNAKLIK ÖLÇEKLEME: risk birimi EWMA(λ=0,94; RiskMetrics) ile öngörülen GÜNLÜK σ'dır. Stop 3σ
     uzağa konur; boyut mevcut risk-tabanlı motordan gelir (risk $ / stop mesafesi) → nominal ∝ 1/σ,
     yani oynaklık hedefleme ayrı bir kural olmadan motorun kendisinden çıkar.

Kurallar ÖN-KAYITLIDIR (Tur-97, 14 piyasa sonucuna bakılmadan önce sabitlendi): ufuklar, λ, 3σ ve
"uzun-yalnız varsayılan". Tek istisna uzun-yalnız kararıdır — vektörel keşif koşusundan SONRA
seçildi (kısa bacak hisse piyasalarında her yerde zarar yazdı, BULGU-96-9'un kural karşılığı) ve bu
yüzden motor koşusu 2009-2017 ÖRNEKLEM-DIŞI penceresinde ayrıca sınandı (docs/TUR97_RAPORU).

Nedensellik sözleşmesi: `seriler(close)[k][t]` yalnız close[0..t]'den hesaplanır (EWMA özyinelemesi
ve geriye bakan farklar). Karar t kapanışında, infaz t+1 açılışında — motorun kendi konvansiyonu.

Günlük bar sözleşmesi: ufuklar GÜN cinsindendir. Saatlik barla koşulursa 252 "gün" 39 günlük bir
şeye dönüşür ve sessizce başka bir strateji olurdu → `gunluk_mu` saatlik indeksi reddeder; canlı
tarama günlük barları ayrıca çekip `generate_signal(df_daily=…)` ile geçer.

Saf numpy/pandas: `strategy.py`'ye bağımlı DEĞİL (SignalAction'ı döndüren ince sarmalayıcı orada).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

UFUKLAR: tuple[int, ...] = (21, 63, 252)   # gün — ~1 ay / 1 çeyrek / 1 yıl
EWMA_LAMBDA = 0.94                          # RiskMetrics günlük
STOP_SIGMA = 3.0                            # stop mesafesi = 3 × günlük σ × fiyat
HEDEF_R = 3.0                               # NOMİNAL hedef = 3 × stop mesafesi (RR kapısı + pano)
MIN_BAR = max(UFUKLAR) + 1                  # skorun tanımlı olduğu ilk bar
KALITE_OLCEK = 6.5                          # TA kalite skorunun üst sınırı; pano aynı ölçekte okur
CANLI_GUNLUK_BAR = 300                      # canlı tarama ve pano detayı quant için AYNI pencereyi çeker (≥ MIN_BAR)


def seriler(close) -> tuple[np.ndarray, np.ndarray]:
    """(skor, sigma) — her bar için NEDENSEL dizi çifti.

    skor[t]  = ortalama_h sign(ln c[t] − ln c[t−h]); herhangi bir ufuk tanımsızsa NaN.
    sigma[t] = EWMA σ (günlük, kesir) — t'ye kadarki getirilerle, t+1 için öngörü."""
    c = np.asarray(close, dtype=float)
    n = c.size
    if n == 0:
        return np.full(0, np.nan), np.full(0, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        lc = np.where(np.isfinite(c) & (c > 0), np.log(c), np.nan)
    lr = np.full(n, np.nan)
    lr[1:] = np.diff(lc)
    v = pd.Series(lr * lr).ewm(alpha=1.0 - EWMA_LAMBDA, adjust=False, ignore_na=True).mean().to_numpy()
    sigma = np.sqrt(v)
    isaret = np.full((len(UFUKLAR), n), np.nan)
    for k, h in enumerate(UFUKLAR):
        if n > h:
            isaret[k, h:] = np.sign(lc[h:] - lc[:-h])
    return isaret.mean(axis=0), sigma      # tek NaN ufuk → skor NaN (kısmi skor YOK)


def gunluk_mu(index) -> bool:
    """Bar aralığı günlük mü? Son 10 aralığın medyanı 20 saat ile 4 gün arasında. Tarih indeksi yoksa (sentetik
    test verisi) True — ölçek çağıranın sorumluluğundadır.

    Tur-151 (BULGU-151-1): yalnız alt sınır vardı → haftalık (7 gün) ve aylık (~30 gün) bar "günlük" geçiyordu; ufuklar
    GÜN cinsinden olduğu için 252 "gün" 252 HAFTA (~5 yıl) olur ve sessizce başka bir strateji koşardı (modül
    docstring'inin saatlik bar için yazdığı uyarının öbür yüzü). Üst sınır 4 gün: günlük seride hafta sonu/bayram
    boşlukları (≤ 4 gün) medyanı 1 günden kaydırmaz; seyrek işlem gören hissede gün atlaması da sığar."""
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 3:
        return True
    # Birimden bağımsız fark: pandas 3 indeksi ns dışı çözünürlükte (us/s) tutabilir → `asi8`
    # tamsayısı birime göre değişir ve sabit ns eşiği günlük barı "saatlik" sanardı (ölçüldü).
    son = index[-11:]
    med = (son[1:] - son[:-1]).median()
    return bool(pd.Timedelta(hours=20) <= med <= pd.Timedelta(days=4))


def stop_hedef(price: float, yon: str, sigma: float) -> tuple[float, float]:
    """3σ stop, 3R nominal hedef. yon: "LONG" | "SHORT".

    Tur-128 (BULGU-128-12, Gemini 3. tur): doğrusal mesafe fiyattan büyük olunca stop/hedef NEGATİFE düşüyordu
    (LONG σ=0,35 → stop −5; SHORT σ=0,12 → hedef −8). `stop <= 0` pozisyonda stop-loss ve izleyen stop tamamen
    kapanır (`check_exit`/`_apply_trailing` `stop > 0` arar). Fiyat sıfırın altına inemez: alt sınır fiyatın %1'i.
    Olağan σ'da (3σ < %99) sınır bağlamaz → eskisiyle BİT-DENK."""
    if isinstance(price, bool) or isinstance(sigma, bool):
        return 0.0, 0.0
    try:
        px = float(price)
        sig = float(sigma)
    except (TypeError, ValueError, OverflowError):
        return 0.0, 0.0
    if not (math.isfinite(px) and px > 0.0):
        return 0.0, 0.0
    taban = 0.01 * px
    d = STOP_SIGMA * sig * px if (math.isfinite(sig) and sig > 0.0) else taban
    if not math.isfinite(d):
        d = taban
    if yon == "LONG":
        stop = max(px - d, taban)
        hedef = px + HEDEF_R * d
        if not math.isfinite(hedef):
            hedef = px * 10.0 if math.isfinite(px * 10.0) else px
        return stop, hedef
    stop = px + d
    if not math.isfinite(stop):
        stop = px * 10.0 if math.isfinite(px * 10.0) else px
    return stop, max(px - HEDEF_R * d, taban)


def kalite(skor: float) -> tuple[float, dict]:
    """Quant kalite = |skor| × 6,5 (TA skoruyla AYNI ölçek; pano karşılaştırabilsin). KAPI DEĞİL:
    quant girişini ufuk uzlaşması belirler, TA kalite eşiği uygulanmaz."""
    if isinstance(skor, bool):
        return 0.0, {"quant_skor": 0.0, "ufuk_uzlasmasi": 0.0}
    try:
        sk = float(skor)
    except (TypeError, ValueError, OverflowError):
        return 0.0, {"quant_skor": 0.0, "ufuk_uzlasmasi": 0.0}
    if not math.isfinite(sk):
        return 0.0, {"quant_skor": 0.0, "ufuk_uzlasmasi": 0.0}
    s = abs(sk)
    return round(KALITE_OLCEK * s, 2), {"quant_skor": round(sk, 4),
                                         "ufuk_uzlasmasi": round(s, 4)}
