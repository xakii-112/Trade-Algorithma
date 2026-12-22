"""Tur-204 ilk parti: GEX temizliği, SABR ölçeği, temettülü hisse bacağı, alıcısız kontrat, web uçları."""
import math
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from nihai.ai import microstructure as ms
from nihai.ai import opsiyon_degerleme as od
from nihai.ai import option_flow as of
from nihai.ai import options_math as om
from nihai.web import api_quant as aq
from nihai.web import web_dashboard as wd


def test_204_1_cozulmemis_iv_gex_isaretini_cevirmez():
    k = np.arange(540.0, 661.0, 5.0)
    def taraf(oi, iv):
        return pd.DataFrame({"strike": k, "openInterest": oi, "impliedVolatility": iv, "bid": 1.0, "ask": 1.1})
    c, p = taraf(1000.0, 0.2), taraf(1200.0, np.where(k > 600, 1e-5, 0.2))
    dogru = of.dealer_gamma_exposure(c, taraf(1200.0, 0.2), 600.0, 30 / 365, 0.04)["net_gex"]
    c1, p1, kapsam = aq._gex_zinciri(c, p)
    assert of.dealer_gamma_exposure(c, p, 600.0, 30 / 365, 0.04)["net_gex"] > 0 > dogru
    assert of.dealer_gamma_exposure(c1, p1, 600.0, 30 / 365, 0.04)["net_gex"] == pytest.approx(dogru)
    assert kapsam == {"iv_karsi_taraftan": int((k > 600).sum()), "atilan_satir": 0}


def test_204_2_sabr_pahali_dayanakta_geri_kazanir():
    f, t = 6000.0, 30 / 365
    ks = f * np.exp(np.linspace(-0.12, 0.12, 13))
    a = 0.18 * math.sqrt(f)
    iv = [om.sabr_lognormal_vol(f, float(x), t, a, 0.5, -0.6, 1.5) for x in ks]
    r = om.sabr_calibrate(f, ks, iv, t, 0.5)
    assert r["alpha"] == pytest.approx(a, rel=1e-2) and r["rho"] == pytest.approx(-0.6, abs=0.02)
    assert r["alpha_olcekli"] == pytest.approx(0.18, rel=1e-2) and r["rmse"] < 1e-4


def test_204_3_hisse_bacagi_temettuyu_sayar():
    kw = dict(s=100.0, r=0.04, sigma=0.2, gun=365.0)
    b = [{"tip": "s", "yon": "al", "adet": 100}]
    for q in (0.0, 0.05):
        assert od.strateji_degerle(b, q=q, **kw)["risk_notr"]["beklenen_kz"] == pytest.approx(408.1, abs=1.0)


def test_204_4_alicisiz_kontrat_satilamaz():
    kw = dict(s=100.0, k=130.0, t=0.1, r=0.04, q=0.0, kind="c", yon="sat", prim=0.25, ask=0.5, tahminler={"a": 0.3})
    r = od.degerlendir(bid=0.0, **kw)
    assert r["alicisiz"] and r["hukum"] == "OLCULEMEDI" and r["tahminler"][0]["kenar"] is None
    assert not od.degerlendir(bid=None, **kw)["alicisiz"]


def test_204_5_makas_gecelik_bosluk_duzeltmesi():
    # Gün içi oynaklık + gecelik boşluk + %1 makas: düzeltme aşağı sapmayı azaltır (gerçek 0,01'e yaklaşır).
    g = np.random.default_rng(7)
    yol = np.cumsum(np.c_[g.normal(0, 0.012, 1500), g.normal(0, 0.01 / 78 ** 0.5, (1500, 78))].ravel()).reshape(1500, 79)[:, 1:]
    h, lo, c = (100 * np.exp(x) for x in (yol.max(1) + 0.005, yol.min(1) - 0.005, yol[:, -1]))
    ham, duz = ms.corwin_schultz_spread(h, lo)["spread_raw"], ms.corwin_schultz_spread(h, lo, c)["spread_raw"]
    assert ham < duz < 0.012 and abs(duz - 0.01) < abs(ham - 0.01) - 0.002


def test_204_7_ayni_hisse_giris_aniyla_ayrilir():
    def poz(sa):
        return SimpleNamespace(symbol="TSLA", asset_type="stock", expiry=None, strike=None, option_type=None,
                               entry_time=datetime(2026, 12, 1, sa))
    a, b = poz(10), poz(11)
    pf = SimpleNamespace(open_positions=[a, b])
    assert len(wd._poz_eslesenler(pf, "TSLA", "stock", None, None, None)) == 2
    assert wd._poz_eslesenler(pf, "TSLA", "stock", None, None, None, wd._giris_ani(b.entry_time)) == [b]


def test_204_10_gecersiz_aralik_400():
    with pytest.raises(HTTPException) as e:
        wd.get_bars_endpoint("AAPL", "1w")
    assert e.value.status_code == 400
