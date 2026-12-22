"""
market_regime.py — Piyasa-geneli rejim tespiti → risk çarpanı (A4).

AI_trade'in DEFENSIVE/NEUTRAL/BULLISH rejim→risk-çarpanı mekanizmasının hisse
karşılığı. Kripto'da BTC trendi + getiri kullanılıyordu; burada benchmark (SPY/QQQ)
200/50-SMA trendi + son N-bar getirisi (+ isteğe bağlı VIX) kullanılır.

Look-ahead-güvenli: yalnızca verilen df'in KAPANMIŞ barları okunur (çağıran karar
barına kadarki dilimi geçmeli). Çıktı risk çarpanı RiskManager.regime_multiplier'a
yazılır ve adaptif drawdown freni (Madde 9) ile ÇARPIMSAL istiflenir.

VARSAYILAN KAPALI (CONFIG.regime.enable_regime_risk). Açmadan önce A/B doğrula.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nihai.config import CONFIG


@dataclass(frozen=True)
class RegimeResult:
    regime: str            # "DEFENSIVE" | "NEUTRAL" | "BULLISH"
    multiplier: float      # risk çarpanı
    detail: str            # insan-okur gerekçe (pano/log)


def compute_regime(bench_df: pd.DataFrame | None, *, vix: float | None = None) -> RegimeResult:
    """Benchmark bar df'inden (kapanmış barlar) rejim + risk çarpanı üret.

    Yetersiz veri / df yok → NEUTRAL (güvenli orta nokta). VIX yalnızca çağıran
    geçerse katkı yapar (None ise yok sayılır)."""
    cfg = CONFIG.regime
    if bench_df is None or bench_df.empty or "close" not in bench_df.columns:
        return RegimeResult("NEUTRAL", cfg.neutral_mult, "veri yok → NEUTRAL")

    # Tur-166 (12Y-14): `dropna` ±inf'i ve sıfır/negatif kapanışı geçiriyordu — inf SMA'yı inf yapıp rejimi
    # rastgele dala, 0 kapanış `price/ref` ile sahte getiriye itiyordu. Yalnız sonlu-POZİTİF kapanış ölçümdür
    # (`regime_multiplier_series` ile aynı kural → backtest paritesi korunur).
    c = pd.to_numeric(bench_df["close"], errors="coerce")
    c_arr = c.to_numpy(dtype=float)
    c = c[np.isfinite(c_arr) & (c_arr > 0.0)]
    if len(c) < cfg.sma_long + 1:
        return RegimeResult("NEUTRAL", cfg.neutral_mult,
                            f"yetersiz veri ({len(c)}<{cfg.sma_long}) → NEUTRAL")

    price = float(c.iloc[-1])
    sma_long = float(c.rolling(cfg.sma_long).mean().iloc[-1])
    sma_short = float(c.rolling(cfg.sma_short).mean().iloc[-1])
    n = cfg.recent_return_bars
    ref = float(c.iloc[-1 - n]) if len(c) > n else float(c.iloc[0])
    recent_ret = (price / ref - 1.0) * 100.0 if ref > 0 else 0.0

    vix_val = (
        float(vix)
        if vix is not None and not isinstance(vix, bool)
        and isinstance(vix, (int, float, np.integer, np.floating))
        and np.isfinite(float(vix)) and float(vix) > 0.0
        else None
    )
    vix_high = vix_val is not None and cfg.vix_high > 0 and vix_val >= cfg.vix_high
    vix_calm = vix_val is not None and cfg.vix_low > 0 and vix_val < cfg.vix_low

    # DEFENSIVE: trend kırık VEYA sert düşüş VEYA panik VIX
    if price < sma_long or recent_ret < cfg.defensive_return_pct or vix_high:
        why = []
        if price < sma_long:
            why.append(f"fiyat<SMA{cfg.sma_long}")
        if recent_ret < cfg.defensive_return_pct:
            why.append(f"{n}bar getiri {recent_ret:+.1f}%")
        if vix_high and vix_val is not None:
            why.append(f"VIX {vix_val:.0f}≥{cfg.vix_high:.0f}")
        return RegimeResult("DEFENSIVE", cfg.defensive_mult, "DEFENSIVE: " + ", ".join(why))

    # BULLISH: SMA dizilimi yukarı + pozitif momentum + panik yok
    if price > sma_long and sma_short > sma_long and recent_ret > 0 and not vix_high:
        tag = "BULLISH: trend yukarı, momentum +"
        if vix_calm and vix_val is not None:
            tag += f", VIX {vix_val:.0f}<{cfg.vix_low:.0f}"
        return RegimeResult("BULLISH", cfg.bullish_mult, tag)

    return RegimeResult("NEUTRAL", cfg.neutral_mult, "NEUTRAL: karışık sinyaller")


def regime_shadow(bench_df: pd.DataFrame | None) -> dict | None:
    """Rejimin OLASILIKSAL gölge okuması (Tur-37) — KARAR-DIŞI, `compute_regime`'in YANINDA.

    `compute_regime` rejimi KESKİN bir etiketle okur: bar ya "DEFENSIVE"dır ya değil. Bu
    yeterliydi çünkü risk çarpanı bir sayı ister. Ama rejim gözlenmez, ÇIKARSANIR; keskin
    etiket belirsizliği sessizce sıfıra yuvarlar ve rejim SINIRLARINDA (riskin tam da arttığı
    yerde) en çok yanılan okuma budur. `nihai/ai/regime_hmm.py` bu boşluğu kapatmak için
    yazılmıştı — ve üretimde HİÇ ÇAĞRILMIYORDU. Bu fonksiyon onun tek üretim çağırıcısıdır.

    NEDEN AYRI FONKSİYON, neden `compute_regime`'in İÇİNDE değil: `compute_regime`'in dönüşü
    `RiskManager.regime_multiplier`'a yazılır — yani KARAR YOLUDUR. Anayasa (`nihai/ai`
    sinyale/eşiğe bağlanmaz) yalnız değer kullanılmadığı için değil, KOD YOLU ayrı durduğu
    için de korunmalıdır: karar fonksiyonunun gövdesinde bir AI importu, sonraki düzenleyici
    için "buradan besleyebilirim" davetidir. Çarpanı üreten fonksiyonda tek satır AI yok.

    Dönüş: `observatory.bar_shadow` sözlüğü (hmm_mode_prob / hmm_switch_prob / hmm_label +
    mikroyapı ölçüleri) · ölçülemezse/kapalıysa None. Yalnız RAPOR katmanı okur (pano şeridi,
    günlük özet); hiçbir çarpan, eşik veya emir bu değere bakmaz."""
    if bench_df is None or bench_df.empty:
        return None
    try:
        from nihai.ai.observatory import bar_shadow
        return bar_shadow(bench_df, "BENCH")
    except Exception:      # noqa: BLE001 — gölge okuma rejim yolunu asla düşürmez
        return None


def beta_vs_benchmark(sym_close, bench_close, *, window: int = 60,
                      min_obs: int = 30) -> float | None:
    """Sembolün benchmark'a göre OLS betası — ölçülemezse **None** (BULGU-59-6).

    beta = Cov(r_sym, r_bench) / Var(r_bench), ORTAK zaman damgalarında hizalanmış
    log-getirilerin son `window` gözlemi üzerinden. Nedenseldir (yalnız verilen serilerin
    geçmişi) ve iki seri farklı takvimlerde olabilir → indeks KESİŞİMİ alınır.

    **None DÖNMESİ bir kusur değil sözleşmedir** (Tur-31/Tur-34: ölçüm yokluğu ölçüm gibi
    sunulmaz). 1.0 uydurmak portföy beta maruziyetini sessizce "piyasa kadar" gösterirdi;
    çağıran ölçülmemiş pozisyonları AYRI sayar."""
    if isinstance(window, bool) or isinstance(min_obs, bool) or window < 2 or min_obs < 2:
        return None
    try:
        a = pd.Series(sym_close).astype(float).dropna()
        b = pd.Series(bench_close).astype(float).dropna()
    except (TypeError, ValueError):
        return None
    # Tur-128 (BULGU-128-22): sıfır/negatif fiyat bir VERİ HATASIdır, 1e-12'ye kırpmak ±%3200 log getiri uydurup
    # özdeş iki seride beta 61,5 veriyordu → eksik sayılır. Yinelenen damgada `loc[common]` iki seriyi farklı
    # uzunlukta döndürüp yayınlama hatası veriyordu → son değer tutulur.
    a = a[np.isfinite(a) & (a > 0) & ~a.index.duplicated(keep="last")].sort_index()
    b = b[np.isfinite(b) & (b > 0) & ~b.index.duplicated(keep="last")].sort_index()
    if a.empty or b.empty:
        return None
    # Tur-132 (BULGU-132-Y24, Gemini 5. denetim): `intersection` sıralamaz → sırasız seride `np.diff` ardışık OLMAYAN
    # günlerden getiri çıkarıp betayı 1,988 yerine 1,697 veriyordu. İki seri ve kesişim kronolojik.
    common = a.index.intersection(b.index).sort_values()
    if len(common) < min_obs + 1:
        return None
    ra = np.diff(np.log(a.loc[common].to_numpy(dtype=float)))
    rb = np.diff(np.log(b.loc[common].to_numpy(dtype=float)))
    ra, rb = ra[-window:], rb[-window:]
    ok = np.isfinite(ra) & np.isfinite(rb)
    ra, rb = ra[ok], rb[ok]
    if ra.size < min_obs:
        return None
    var_b = float(np.var(rb, ddof=1))
    if not np.isfinite(var_b) or var_b <= 0:
        return None          # benchmark DÜZ → beta tanımsız (Tur-28 dejenere-girdi dersi)
    cov = float(np.cov(ra, rb, ddof=1)[0, 1])
    beta = cov / var_b
    return beta if np.isfinite(beta) else None


def regime_multiplier_series(bench_df: pd.DataFrame | None) -> pd.Series:
    """Backtest için: benchmark df'inin HER barı için rejim risk çarpanı (vektörel).
    compute_regime ile AYNI mantık (VIX'siz) ama tüm seriye uygulanır → bench.py ile
    A4'ü A/B etmek mümkün olur. Look-ahead: her bar yalnızca kendine kadarki kapanışları
    kullanır (rolling SMA/getiri); çağıran (backtest) ayrıca 1-bar GECİKMEYLE uygular."""
    cfg = CONFIG.regime
    if bench_df is None or bench_df.empty or "close" not in bench_df.columns:
        return pd.Series(dtype=float)
    # Tur-132 (BULGU-132-Y24, Gemini 5. denetim): canlı `compute_regime` ile üç parite kırığı vardı — (1) referans kapanış
    # 0 iken canlı getiriyi 0 sayıp NEUTRAL, backtest c/0 = +inf ile sahte BULLISH (bozuk barda risk büyütme); (2) canlı
    # NaN'ı `dropna` ile atlıyor, backtest NaN'ı pencerede tutup 200 bar NEUTRAL kilitleniyordu; (3) canlı ≥ sma_long+1
    # bar ister, backtest tam sma_long'da karar veriyordu. Hesap artık geçerli kapanışlar üzerinde, canlıyla AYNI kuralla;
    # NaN barı son geçerli kararı taşır.
    # Tur-166 (12Y-14): (a) ±inf/sıfır/negatif kapanış `dropna`dan geçiyordu (compute_regime ile aynı kural: yalnız
    # sonlu-POZİTİF kapanış); (b) yinelenen zaman damgası + NaN barında `reindex` "duplicate labels" ValueError
    # atıyordu. Hesap KONUMSAL (0..m-1) indeksle yapılır ve sonuç orijinal konumlara geri yazılır; geçersiz bar son
    # geçerli kararı taşır, ilk geçerli bardan önceki barlar nötrdür.
    ham = pd.to_numeric(bench_df["close"], errors="coerce")
    arr = ham.to_numpy(dtype=float)
    ok = np.isfinite(arr) & (arr > 0.0)
    if not ok.any():
        return pd.Series(cfg.neutral_mult, index=bench_df.index, dtype=float)
    c = pd.Series(arr[ok])
    sma_l = c.rolling(cfg.sma_long).mean()
    sma_s = c.rolling(cfg.sma_short).mean()
    ref = c.shift(cfg.recent_return_bars)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = pd.Series(np.where(ref > 0, (c / ref - 1.0) * 100.0, 0.0), index=c.index)

    mult = pd.Series(cfg.neutral_mult, index=c.index, dtype=float)
    bullish = (c > sma_l) & (sma_s > sma_l) & (ret > 0)
    defensive = (c < sma_l) | (ret < cfg.defensive_return_pct)
    mult[bullish] = cfg.bullish_mult
    mult[defensive] = cfg.defensive_mult        # defensive, bullish'i ezer (compute_regime ile aynı)
    mult[np.arange(len(c)) < cfg.sma_long] = cfg.neutral_mult   # < sma_long+1 geçerli bar → nötr (canlıyla aynı)
    out_vals = pd.Series(np.nan, index=np.arange(len(arr)), dtype=float)
    out_vals.iloc[np.flatnonzero(ok)] = mult.to_numpy(dtype=float)
    out_vals = out_vals.ffill().fillna(cfg.neutral_mult)
    return pd.Series(out_vals.to_numpy(dtype=float), index=bench_df.index)
