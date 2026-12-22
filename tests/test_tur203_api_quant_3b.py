"""Tur-203 (3. parti) — `api_quant.py` ve `api_3b.py` tam okuması: BULGU-203-38..45.

Sağlayıcı sahte ve ağ yok; beklenen değerler uçtan bağımsız kurulur (panel getirisi, düz σ zinciri, doğrudan çağrı).
"""
from __future__ import annotations

import math
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nihai.ai import econometrics as ec
from nihai.ai import quant_math as qm
from nihai.web import api_3b as a3
from nihai.web import api_quant as aq

KOK = Path(__file__).resolve().parents[1]
SEMBOLLER = "SPY,QQQ,IWM,TLT"


class _Saglayici:
    """Sabit tohumlu barlar + verilen gülümsemeyle tam tutarlı zincir."""

    name = "alpaca"

    def __init__(self):
        self.spot, self.sigma, self.sifir_bar, self.kopuk_atm = 100.0, None, False, False

    def get_bars(self, sembol, aralik, geri):
        n = min(int(geri), 1500)
        rng = np.random.default_rng(sum(map(ord, sembol)))
        ortak = np.random.default_rng(1).normal(size=n)
        c = 100 * np.exp(np.cumsum(rng.normal(3e-4, 0.012, n) + 0.006 * ortak))
        if self.sifir_bar and sembol == "QQQ":
            c[50] = 0.0
        o = c * 1.001
        ix = pd.bdate_range(end="2026-12-18", periods=n)
        return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.004, "low": np.minimum(o, c) * 0.996,
                             "close": c, "volume": np.full(n, 1e6)}, index=ix)

    def get_option_chain(self, sembol, vade):
        bugun = aq._bugun_et()
        vadeler = [(bugun + timedelta(days=d)).isoformat() for d in (3, 30, 90)]
        vade = vade or vadeler[0]
        t = max((date.fromisoformat(vade) - bugun).days, 1) / 365
        K = np.arange(71.0, 131.0, 2.5)                     # spot (100) ızgarada YOK → ATM enterpolasyon ister
        iv = np.full(K.size, self.sigma) if self.sigma else 0.25 - 0.6 * np.log(K / 100)

        def yan(k):
            m = np.array([qm.bs_price(100.0, float(x), t, 0.04, float(v), k) for x, v in zip(K, iv, strict=True)])
            return pd.DataFrame({"strike": K, "bid": m, "ask": m, "lastPrice": m, "impliedVolatility": iv,
                                 "openInterest": 100.0, "volume": 50.0})

        return {"calls": yan("c"), "puts": yan("p"), "underlying_price": self.spot, "expiry": vade,
                "all_expiries": vadeler}


@pytest.fixture
def sag(monkeypatch):
    s = _Saglayici()
    monkeypatch.setattr(aq, "_provider", lambda: s)
    monkeypatch.setattr(aq, "_asset_flags", lambda sembol: None)       # Alpaca'ya çıkmasın
    return s


@pytest.fixture
def istemci(sag):
    app = FastAPI()
    app.include_router(aq.router)
    return TestClient(app, raise_server_exceptions=False)


# --- BULGU-203-38/39 -------------------------------------------------------------------------------------------------
def test_etkin_sinirin_uclari_yontem_tablosunun_satirlaridir(sag):
    d = aq.quant_portfolio(symbols=SEMBOLLER, max_weight=0.6)
    f, m = d["frontier"], d["methods"]
    for uc, ad in ((0, "min_var"), (-1, "max_sharpe")):
        assert f["vol"][uc] == pytest.approx(m[ad]["vol_annual"], abs=2e-4)
        assert f["ret"][uc] == pytest.approx(m[ad]["return_annual"], abs=3e-4)
        assert f["sharpe"][uc] == pytest.approx(m[ad]["sharpe_bar"] * math.sqrt(252), abs=2e-3)


def test_yontem_getirisi_gunluk_dengelenen_portfoyun_bilesik_getirisidir(sag):
    d = aq.quant_portfolio(symbols=SEMBOLLER, max_weight=0.6)
    px = aq._symbol_panel(SEMBOLLER, "1d", 250)[0]["px"]
    basit = px[1:] / px[:-1] - 1
    for ad, m in d["methods"].items():
        if abs(sum(m["weights"]) - 1) > 1e-3:
            continue
        gercek = math.expm1(252 * float(np.mean(np.log1p(basit @ np.array(m["weights"])))))
        assert m["return_annual"] == pytest.approx(gercek, abs=0.002), ad      # eskiden ≈ ½σ² (0,7–1,3 puan) yüksekti


# --- BULGU-203-41 ----------------------------------------------------------------------------------------------------
def test_duz_oynaklikta_varyans_swap_skew_katkisi_sifirdir(sag):
    sag.sigma = 0.25
    v = aq.quant_smile(symbol="SPY")["varswap"]
    assert v["atm_iv"] == pytest.approx(0.25, abs=1e-4)
    assert v["k_vol"] - v["atm_iv"] > 0.005                    # 3 günlük vade, 2,5 $ ızgara: fark ızgaradan
    assert v["izgara_katkisi"] == pytest.approx(v["k_vol"] - v["atm_iv"], abs=1e-4)
    assert v["skew_katkisi"] == pytest.approx(0.0, abs=1e-4)


def test_uzak_kanatta_fiyat_sifira_inse_de_skew_katkisi_olculur(sag):
    """Gerçek SPY zincirinde (1 gün, spot'un %60'ına inen strike'lar) düz σ fiyatı 0 → alan panoda '—' kalıyordu."""
    from nihai.ai import options_math as om
    K, t = np.arange(50.0, 151.0, 2.5), 1 / 365
    duz = {k: np.array([qm.bs_price(100.0, float(x), t, 0.0, 0.15, k) for x in K]) for k in "cp"}
    assert (np.minimum(duz["c"], duz["p"]) <= 0).any()          # ayırt edici girdi: bazı OTM fiyatları tam 0
    vs = om.variance_swap_strike(K, np.maximum(duz["c"], 0.005), K, np.maximum(duz["p"], 0.005), 100.0, t, 0.0)
    k_duz = aq._duz_k_vol(vs, 100.0, t, 0.0, 0.15)
    ref = sum(2 / t * 2.5 / k ** 2 * (0.5 * (c + p) if k == 100 else min(c, p))
              for k, c, p in zip(K, duz["c"], duz["p"], strict=True))
    assert k_duz == pytest.approx(math.sqrt(ref), rel=1e-6)


def test_teklifsiz_strike_eski_son_fiyatiyla_varyans_swapa_girmez(sag, monkeypatch):
    temiz = aq.quant_smile(symbol="SPY")["varswap"]
    asil = sag.get_option_chain

    def bayat(sembol, vade):
        z = asil(sembol, vade)
        ek = z["puts"].iloc[:3].assign(strike=[40.0, 50.0, 60.0], bid=0.0, ask=0.05, lastPrice=3.0)
        z["puts"] = pd.concat([ek, z["puts"]], ignore_index=True)
        return z

    monkeypatch.setattr(sag, "get_option_chain", bayat)
    v = aq.quant_smile(symbol="SPY")["varswap"]
    assert v["n_strikes"] == temiz["n_strikes"] and v["k_vol"] == temiz["k_vol"]

    def teklifsiz(sembol, vade):                                # hiç bid yoksa blok kaybolmaz (eski hat)
        z = asil(sembol, vade)
        return {**z, "calls": z["calls"].assign(bid=0.0), "puts": z["puts"].assign(bid=0.0)}

    monkeypatch.setattr(sag, "get_option_chain", teklifsiz)
    assert aq.quant_smile(symbol="SPY")["varswap"]["k_vol"] == temiz["k_vol"]


def test_varyans_swap_atm_oynakligi_k0a_enterpole_edilir(sag):
    d = aq.quant_smile(symbol="SPY")
    k, iv = np.array(d["market"]["k"]), np.array(d["market"]["iv"])
    en_yakin = iv[np.argmin(np.abs(k))]
    beklenen = np.interp(0.0, k, iv)
    assert abs(en_yakin - beklenen) > 1e-3                     # ayırt edici girdi
    assert d["varswap"]["atm_iv"] == pytest.approx(beklenen, abs=5e-5)


# --- BULGU-203-42..45 ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("uc", ["risk", "vol", "vol_cone", "regime", "mc", "smile", "micro", "flow", "aileler",
                                "var_geritest", "econometrics", "fundamentals"])
def test_tek_sembollu_uc_bozuk_sembolu_yansitmaz(istemci, uc):
    r = istemci.get(f"/api/quant/{uc}", params={"symbol": "<img src=x>"})
    assert r.status_code == 200 and r.json()["ok"] is False
    assert "Geçersiz sembol" in r.json()["reason"] and "<img" not in r.text


def test_sembol_kapisi_gecerli_bicimleri_gecirir():
    for s in ("SPY", "brk.b", "^VIX", "BTC/USD", "BTC-USD", "ES=F"):
        assert aq._sembol_hatasi(s) is None, s
    for s in ("", None, "A B", "A" * 16, "SPY\n<b>"):
        assert aq._sembol_hatasi(s) is not None, s


@pytest.mark.parametrize("spot", ["abc", float("nan"), None])
@pytest.mark.parametrize("uc", ["smile", "flow"])
def test_bozuk_dayanak_fiyati_http_500_uretmez(istemci, sag, uc, spot):
    sag.spot = spot
    r = istemci.get(f"/api/quant/{uc}")
    assert r.status_code == 200
    if uc == "smile":
        assert r.json()["ok"] is False
    else:
        assert r.json()["options"] is None and r.json()["bar"] is not None


@pytest.mark.parametrize("uc,p", [("flow", {"r": "nan"}), ("vol_cone", {"iv_current": "nan"}),
                                  ("vol_cone", {"iv_current": "-1"}), ("dispersion", {"n_top": -5}),
                                  ("drift", {"alpha": "nan"}), ("statarb", {"symbols": SEMBOLLER, "esik": "nan"})])
def test_gecersiz_parametre_nedeniyle_reddedilir(istemci, uc, p):
    d = istemci.get(f"/api/quant/{uc}", params=p).json()
    metin = f"{d.get('reason')} {d.get('ipucu')}"
    assert d["ok"] is False and re.search(r"\br \(|iv_current|n_top|alpha|esik", metin), metin


def test_eksik_vvix_sifir_basilmaz(monkeypatch):
    from nihai.data import cboe_data as cb
    ix = pd.bdate_range("2026-12-01", periods=5)
    kare = pd.DataFrame({"vix": 15.0, "ts_slope": 1.1, "vvix_ratio": [0.9, 0.9, 0.9, 0.9, np.nan]}, index=ix)
    monkeypatch.setattr(cb, "term_structure", lambda **k: kare)
    assert aq._vade_yapisi()["vvix"] is None
    monkeypatch.setattr(cb, "term_structure", lambda **k: kare.iloc[:4])
    assert aq._vade_yapisi()["vvix"] == 90.0


def test_statarb_seyreltmesi_son_bari_korur(sag):
    # Getiri sayısı 899 (adım 2) ve 1201–1203 (adım 3): baştan seyreltme bunların bir kısmında son barı düşürürdü.
    for n in (900, 1202, 1203, 1204):
        d = aq.quant_statarb(symbols=SEMBOLLER, lookback=n)
        son = aq._symbol_panel(SEMBOLLER, "1d", n)[0]["dates"][-1]
        assert d["dates"][-1] == son, n
        assert len(d["dates"]) == len(d["residual_cumsum"][0])


def test_tek_sifir_fiyat_butun_paneli_dusurmez(sag):
    sag.sifir_bar = True
    p = aq._symbol_panel(SEMBOLLER, "1d", 300)[0]
    assert len(p["px"]) == 299 and np.isfinite(p["rets"]).all()


# --- BULGU-203-40 ----------------------------------------------------------------------------------------------------
def test_taramada_isaret_ve_not_kendi_karesinindir():
    t = a3.tarama_kur("strateji_kz", {}, "sigma", "0.15,0.6")
    assert t["ok"] and a3.sahne_dogrula(t) == []
    assert t["isaretler"] == [] and "sigma" not in t["girdiler"]
    for hal, sg in zip(t["haller"], ("0.15", "0.6"), strict=True):
        tek = a3.sahne_kur("strateji_kz", {"sigma": sg})
        assert hal["isaretler"] == tek["isaretler"] and hal["isaretler"]
        prim = next(n for n in tek["notlar"] if n.startswith("net prim"))
        assert prim in hal["not"] and prim not in t["notlar"]
    ortak = next(n for n in tek["notlar"] if n.startswith("Demir kondor"))
    assert ortak in t["notlar"] and ortak not in hal["not"]


def test_sema_hal_duzeyindeki_bozuk_isareti_reddeder():
    t = a3.tarama_kur("strateji_kz", {}, "sigma", "0.15,0.6")
    t["haller"][1]["isaretler"] = [{"x": None, "y": 1.0}]
    assert any("isaretler" in h for h in a3.sahne_dogrula(t))


def test_cizici_hal_duzeyindeki_isareti_de_cizer():
    js = (KOK / "nihai/web/pano_3b.js").read_text(encoding="utf-8")
    assert "(s.isaretler || []).concat(hal.isaretler || [])" in js


def test_dalgacik_detay_karesi_varyans_diye_anlatilmaz():
    r = np.random.default_rng(3).normal(0, 0.01, 600)
    d2 = (np.asarray(ec.modwt_mra(r)["D"]) ** 2).mean(axis=1)
    w2 = np.asarray(ec.wavelet_variance(r)["nu2_yanli"])
    assert (d2 < 0.9 * w2).all()                               # metnin eski iddiası sayısal olarak yanlış
    anlatim = a3._MODELLER["dalgacik_olcek"]["anlatim"]
    assert "dalgacık varyansıdır" not in anlatim and "Wⱼ" in anlatim
