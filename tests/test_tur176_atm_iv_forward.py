"""Tur-176 — parite-forward ATM IV tahmincisi (BULGU-176-1), sentetik Black-76 zincirinde referansa karşı.

`estimate_atm_iv` spot'a en yakın TEK call'dan Avrupa BS + q = 0 ile IV çıkarır. Referans ölçümü (σ = 0,25, DTE 40):
temettü verimi %2'de −0,90, %4'te −1,77 vol puanı yanlı; gülümsemede spot strike ortasını geçerken 0,97 puan SIÇRAR; kotasyon
gürültüsü doğrudan geçer. Yeni tahminci (call + put, parite forward'ı, Black-76, iki strike ara değeri) üçünde de referansı
tutar ve gürültü std'si ≈ yarıya iner. Şimdilik GÖLGE: karar loguna `ATM_IV_F` yazılır, saklanan IV serisi değişmez.
"""
from __future__ import annotations

import inspect
import math

import numpy as np
import pandas as pd
import pytest

from nihai.ai.quant_math import bs_price
from nihai.config import CONFIG
from nihai.risk.options_analyzer import estimate_atm_iv, estimate_atm_iv_forward

R = CONFIG.backtest.risk_free_rate
DTE = 40
T = DTE / 365.0


def _zincir(S, q, sig_fn, *, yarim=0.01, gurultu=0.0, rng=None, adim=2.5, put=True):
    F = S * math.exp((R - q) * T)
    sf = F * math.exp(-R * T)
    c, p = [], []
    for K in np.arange(70, 130.01, adim):
        sg = sig_fn(K, F)
        for kind, rows in (("c", c), ("p", p)):
            px = bs_price(sf, float(K), T, R, sg, kind)
            h = max(px * yarim, 0.01)
            orta = px + (rng.uniform(-gurultu, gurultu) * h if rng is not None else 0.0)
            rows.append({"strike": float(K), "bid": max(orta - h, 0.0), "ask": orta + h, "lastPrice": px})
    return pd.DataFrame(c), (pd.DataFrame(p) if put else None), F


def _smile(K, F):
    return 0.25 - 0.40 * math.log(K / F)


def test_176_temettusuz_duz_yuzeyde_ikisi_de_dogru():
    c, p, _ = _zincir(100.0, 0.0, lambda K, F: 0.25)
    assert estimate_atm_iv(c, 100.0, DTE) == pytest.approx(0.25, abs=1e-4)
    assert estimate_atm_iv_forward(c, p, 100.0, DTE) == pytest.approx(0.25, abs=1e-4)


@pytest.mark.parametrize("q, eski_alt", [(0.02, -0.005), (0.04, -0.012)])
def test_176_temettu_yanliligi(q, eski_alt):
    c, p, _ = _zincir(100.0, q, lambda K, F: 0.25)
    assert estimate_atm_iv(c, 100.0, DTE) - 0.25 < eski_alt                      # q = 0 varsayımı IV'yi aşağı çeker
    assert estimate_atm_iv_forward(c, p, 100.0, DTE) == pytest.approx(0.25, abs=1e-4)


def test_176_gulumsemede_strike_gecisinde_sicrama_yok():
    eski, yeni = [], []
    for S in np.arange(100.0, 102.51, 0.05):
        c, p, F = _zincir(float(S), 0.0, _smile)
        eski.append(estimate_atm_iv(c, float(S), DTE))
        yeni.append(estimate_atm_iv_forward(c, p, float(S), DTE))
    e, y = np.array(eski), np.array(yeni)
    assert np.max(np.abs(np.diff(e))) > 0.005                                   # ölçüldü 0,0097
    assert np.max(np.abs(np.diff(y))) < 0.001
    assert np.max(np.abs(y - 0.25)) < 0.001                                     # σ(F) = 0,25 (eski 0,0072)


def test_176_kotasyon_gurultusu_yariya_iner():
    rng = np.random.default_rng(176)
    eski, yeni = [], []
    for _ in range(200):
        c, p, _ = _zincir(100.0, 0.0, lambda K, F: 0.25, yarim=0.03, gurultu=0.8, rng=rng)
        eski.append(estimate_atm_iv(c, 100.0, DTE))
        yeni.append(estimate_atm_iv_forward(c, p, 100.0, DTE))
    e, y = np.array(eski, dtype=float), np.array(yeni, dtype=float)
    assert np.isfinite(e).all() and np.isfinite(y).all()
    assert y.std() < 0.75 * e.std()                                             # ölçüldü oran 0,51
    assert abs(y.mean() - 0.25) < 0.002


def test_176_olcum_yoklugu_none():
    c, p, _ = _zincir(100.0, 0.0, lambda K, F: 0.25)
    assert estimate_atm_iv_forward(c, None, 100.0, DTE) is None                  # put yok → parite kurulamaz
    tek = c.assign(bid=0.0)                                                     # iki taraflı kotasyon yok
    assert estimate_atm_iv_forward(tek, p.assign(bid=0.0), 100.0, DTE) is None  # lastPrice'a DÜŞÜLMEZ
    assert estimate_atm_iv_forward(c, p, 0.0, DTE) is None
    assert estimate_atm_iv_forward(c, p, 100.0, 0) is None
    assert estimate_atm_iv_forward(c[["strike", "bid"]], p, 100.0, DTE) is None
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                          # boş kesişim uyarısız None dönmeli
        assert estimate_atm_iv_forward(c[c["strike"] < 90], p[p["strike"] > 110], 100.0, DTE) is None


def test_176_forward_tek_taraftaysa_en_yakin_strike():
    c, p, F = _zincir(100.0, 0.0, lambda K, F: 0.25)
    ust = F + 0.5
    v = estimate_atm_iv_forward(c[c["strike"] > ust], p[p["strike"] > ust], 100.0, DTE)
    assert v == pytest.approx(0.25, abs=1e-4)


def test_176_golge_baglantisi_saklanan_seriyi_degistirmez():
    from nihai.execution import main as M
    src = inspect.getsource(M._chain_health_and_iv)
    assert "estimate_atm_iv_forward(calls" in src and "ATM_IV_F=" in src
    assert "append_iv_today(symbol, atm_iv)" in src and "get_iv_rank(symbol, atm_iv)" in src
