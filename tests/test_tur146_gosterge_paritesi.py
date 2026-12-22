"""Tur-146 — teknik göstergelerin BAĞIMSIZ referanslara karşı paritesi (regresyon kilidi; bulgu yok).

Referanslar: `ta` kütüphanesi (kurulu değilse ilgili testler atlanır), TA-Lib C algoritmasının bağımsız Python uygulaması (PSAR)
ve kapalı tanımlar (HMA/DEMA/TEMA/CMO/SMMA). İki KURAL farkı belgelenir ve kilitlenir: OBV sabit ofset (ta ilk barın hacmiyle
başlar, biz 0'la) ve Stoch RSI ölçeği (biz 0-100, ta 0-1). `ta`'nın kendi PSAR'ı referans DEĞİLDİR (alt sınırı `elif` ile tek
bara bakar, dönüşte EP'yi bar aralığına kıskaçlamaz) — PSAR TA-Lib algoritmasına kilitlenir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nihai.signals import indicators as I
from nihai.signals import indicators_ext as X
from nihai.signals import strategy as S

BAS = 300   # ısınma (EMA/Wilder özyinelemelerinin başlangıç farkı sönsün)


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    rng = np.random.default_rng(8)
    n = 800
    c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n)))
    o = c * (1 + rng.normal(0, 0.004, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.006, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.006, n)))
    v = rng.uniform(1e5, 1e6, n)
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": v},
                        index=pd.date_range("2022-01-03", periods=n, freq="B"))


def _esit(a, b, tol=1e-6):
    a = pd.Series(np.asarray(a, dtype=float)).iloc[BAS:].reset_index(drop=True)
    b = pd.Series(np.asarray(b, dtype=float)).iloc[BAS:].reset_index(drop=True)
    m = a.notna() & b.notna()
    assert m.sum() > 100
    olcek = max(float(b[m].abs().median()), 1.0)
    assert float((a[m] - b[m]).abs().max()) <= tol * olcek


def _ta_ciftleri():
    return [
        ("MFI", lambda d, t: (I.mfi(d, 14), t.volume.MFIIndicator(d.high, d.low, d.close, d.volume, 14).money_flow_index())),
        ("CMF", lambda d, t: (I.cmf(d, 20), t.volume.ChaikinMoneyFlowIndicator(d.high, d.low, d.close, d.volume, 20)
                              .chaikin_money_flow())),
        ("Stoch %K", lambda d, t: (I.stochastic(d, 14, 3)[0], t.momentum.StochasticOscillator(d.high, d.low, d.close, 14, 3)
                                   .stoch())),
        ("Stoch %D", lambda d, t: (I.stochastic(d, 14, 3)[1], t.momentum.StochasticOscillator(d.high, d.low, d.close, 14, 3)
                                   .stoch_signal())),
        ("CCI", lambda d, t: (I.cci(d, 20), t.trend.CCIIndicator(d.high, d.low, d.close, 20).cci())),
        ("Williams %R", lambda d, t: (I.williams_r(d, 14), t.momentum.WilliamsRIndicator(d.high, d.low, d.close, 14)
                                      .williams_r())),
        ("ROC", lambda d, t: (I.roc(d.close, 12), t.momentum.ROCIndicator(d.close, 12).roc())),
        ("+DI", lambda d, t: (I.dmi(d, 14)[0], t.trend.ADXIndicator(d.high, d.low, d.close, 14).adx_pos())),
        ("-DI", lambda d, t: (I.dmi(d, 14)[1], t.trend.ADXIndicator(d.high, d.low, d.close, 14).adx_neg())),
        ("ADX", lambda d, t: (S.adx(d, 14), t.trend.ADXIndicator(d.high, d.low, d.close, 14).adx())),
        ("RSI", lambda d, t: (S.rsi(d.close, 14), t.momentum.RSIIndicator(d.close, 14).rsi())),
        ("ATR", lambda d, t: (S.atr(d, 14), t.volatility.AverageTrueRange(d.high, d.low, d.close, 14).average_true_range())),
        ("MACD", lambda d, t: (S.macd(d.close)[0], t.trend.MACD(d.close).macd())),
        ("Aroon up", lambda d, t: (I.aroon(d, 25)[0], t.trend.AroonIndicator(d.high, d.low, 25).aroon_up())),
        ("Aroon down", lambda d, t: (I.aroon(d, 25)[1], t.trend.AroonIndicator(d.high, d.low, 25).aroon_down())),
        ("Vortex +", lambda d, t: (I.vortex(d, 14)[0], t.trend.VortexIndicator(d.high, d.low, d.close, 14)
                                   .vortex_indicator_pos())),
        ("Vortex -", lambda d, t: (I.vortex(d, 14)[1], t.trend.VortexIndicator(d.high, d.low, d.close, 14)
                                   .vortex_indicator_neg())),
        ("Awesome", lambda d, t: (I.awesome_oscillator(d), t.momentum.AwesomeOscillatorIndicator(d.high, d.low)
                                  .awesome_oscillator())),
        ("TRIX", lambda d, t: (I.trix(d.close, 15), t.trend.TRIXIndicator(d.close, 15).trix())),
        ("Ultimate", lambda d, t: (I.ultimate_oscillator(d), t.momentum.UltimateOscillator(d.high, d.low, d.close)
                                   .ultimate_oscillator())),
        ("Ichimoku tenkan", lambda d, t: (I.ichimoku(d)["tenkan"], t.trend.IchimokuIndicator(d.high, d.low, 9, 26, 52)
                                          .ichimoku_conversion_line())),
        ("Ichimoku kijun", lambda d, t: (I.ichimoku(d)["kijun"], t.trend.IchimokuIndicator(d.high, d.low, 9, 26, 52)
                                         .ichimoku_base_line())),
        ("Ichimoku span A", lambda d, t: (I.ichimoku(d)["span_a"], t.trend.IchimokuIndicator(d.high, d.low, 9, 26, 52)
                                          .ichimoku_a().shift(26))),
        ("Ichimoku span B", lambda d, t: (I.ichimoku(d)["span_b"], t.trend.IchimokuIndicator(d.high, d.low, 9, 26, 52)
                                          .ichimoku_b().shift(26))),
        ("Keltner orta", lambda d, t: (I.keltner_channels(d)[0], t.volatility.KeltnerChannel(
            d.high, d.low, d.close, 20, original_version=False, window_atr=20, multiplier=2).keltner_channel_mband())),
        ("Keltner alt", lambda d, t: (I.keltner_channels(d)[2], t.volatility.KeltnerChannel(
            d.high, d.low, d.close, 20, original_version=False, window_atr=20, multiplier=2).keltner_channel_lband())),
        ("KAMA", lambda d, t: (X.kama(d.close, 10, 2, 30), t.momentum.KAMAIndicator(d.close, 10, 2, 30).kama())),
        ("TSI", lambda d, t: (X.tsi(d.close, 25, 13), t.momentum.TSIIndicator(d.close, 25, 13).tsi())),
        ("PPO", lambda d, t: (X.ppo(d.close, 12, 26), t.momentum.PercentagePriceOscillator(d.close, 26, 12, 9).ppo())),
        ("DPO", lambda d, t: (X.dpo(d.close, 20), t.trend.DPOIndicator(d.close, 20).dpo())),
        ("Mass index", lambda d, t: (X.mass_index(d, 25), t.trend.MassIndex(d.high, d.low, 9, 25).mass_index())),
        ("Force index", lambda d, t: (X.force_index(d, 13), t.volume.ForceIndexIndicator(d.close, d.volume, 13)
                                      .force_index())),
        ("ADL", lambda d, t: (X.adl(d), t.volume.AccDistIndexIndicator(d.high, d.low, d.close, d.volume).acc_dist_index())),
        ("NVI", lambda d, t: (X.nvi(d), t.volume.NegativeVolumeIndexIndicator(d.close, d.volume).negative_volume_index())),
        ("PVT", lambda d, t: (X.pvt(d), t.volume.VolumePriceTrendIndicator(d.close, d.volume).volume_price_trend())),
        ("WMA", lambda d, t: (X.wma(d.close, 20), t.trend.WMAIndicator(d.close, 20).wma())),
    ]


@pytest.mark.parametrize("ad,cift", _ta_ciftleri(), ids=[a for a, _ in _ta_ciftleri()])
def test_146_ta_paritesi(df, ad, cift):
    ta = pytest.importorskip("ta")
    ours, ref = cift(df, ta)
    _esit(ours, ref)


def test_146_mfi_esit_tipik_fiyat(df):
    """Fiyatlar kuruşa yuvarlanınca ardışık eşit tipik fiyat oluşur; o bar ne pozitif ne negatif akıştır (ta ile aynı)."""
    ta = pytest.importorskip("ta")
    d = df.copy()
    d[["open", "high", "low", "close"]] = d[["open", "high", "low", "close"]].round(0)
    tp = (d.high + d.low + d.close) / 3.0
    assert int((tp.diff() == 0).sum()) > 20
    _esit(I.mfi(d, 14), ta.volume.MFIIndicator(d.high, d.low, d.close, d.volume, 14).money_flow_index())


def test_146_belgelenen_kural_farklari(df):
    ta = pytest.importorskip("ta")
    fark = I.obv(df) - ta.volume.OnBalanceVolumeIndicator(df.close, df.volume).on_balance_volume()
    assert float(fark.max() - fark.min()) < 1e-6 * float(df.volume.sum())      # yalnız SABİT ofset
    assert abs(float(fark.iloc[-1]) + float(df.volume.iloc[0])) < 1e-6 * float(df.volume.iloc[0])
    _esit(I.stoch_rsi(df.close, 14, 3, 3)[0], 100.0 * ta.momentum.StochRSIIndicator(df.close, 14, 3, 3).stochrsi_k())


def _talib_sar(h, lo, acc=0.02, mx=0.2):
    n = len(h)
    out = np.full(n, np.nan)
    uzun, af, ep, sar = True, acc, h[1], lo[0]
    yd, yy = lo[1], h[1]
    for t in range(1, n):
        od, oy = yd, yy
        yd, yy = lo[t], h[t]
        if uzun:
            if yd <= sar:
                uzun, sar = False, max(ep, oy, yy)
                out[t] = sar
                af, ep = acc, yd
                sar = max(sar + af * (ep - sar), oy, yy)
            else:
                out[t] = sar
                if yy > ep:
                    ep, af = yy, min(af + acc, mx)
                sar = min(sar + af * (ep - sar), od, yd)
        else:
            if yy >= sar:
                uzun, sar = True, min(ep, od, yd)
                out[t] = sar
                af, ep = acc, yy
                sar = min(sar + af * (ep - sar), od, yd)
            else:
                out[t] = sar
                if yd < ep:
                    ep, af = yd, min(af + acc, mx)
                sar = max(sar + af * (ep - sar), oy, yy)
    return out


@pytest.mark.parametrize("tohum", [0, 1, 2])
def test_146_psar_talib_algoritmasi(tohum):
    """Geniş bar aralığı (±%4): dönüş barında yeni tepe/dip yapan DIŞ barlar oluşur ve dönüş kıskacı (SAR, EP ile o barın ve
    öncekinin uç değeri arasında en dıştaki) gerçekten sınanır — dar aralıkta EP her zaman dışta kalır, kıskaç görünmezdi."""
    rng = np.random.default_rng(tohum)
    n = 800
    c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n)))
    o = c * (1 + rng.normal(0, 0.004, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.04, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.04, n)))
    ours = I.parabolic_sar(pd.DataFrame({"high": h, "low": lo, "close": c})).to_numpy()
    assert np.nanmax(np.abs(ours - _talib_sar(h, lo))[60:]) < 1e-9


def test_146_kapali_tanimlar(df):
    c = df.close

    def wma(s, p):
        w = np.arange(1, p + 1)
        return s.rolling(p).apply(lambda x: np.dot(x, w) / w.sum(), raw=True)

    def e(s, p):
        return s.ewm(span=p, adjust=False).mean()

    _esit(X.hma(c, 16), wma(2 * wma(c, 8) - wma(c, 16), 4))
    _esit(X.dema(c, 20), 2 * e(c, 20) - e(e(c, 20), 20))
    _esit(X.tema(c, 20), 3 * e(c, 20) - 3 * e(e(c, 20), 20) + e(e(e(c, 20), 20), 20))
    d = c.diff()
    su, sd = d.clip(lower=0).rolling(14).sum(), (-d.clip(upper=0)).rolling(14).sum()
    _esit(X.cmo(c, 14), 100 * (su - sd) / (su + sd))
    _esit(X.smma(c, 14), c.ewm(alpha=1 / 14, adjust=False).mean())
