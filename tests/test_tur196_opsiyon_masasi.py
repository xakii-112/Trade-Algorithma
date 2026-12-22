"""Tur-196 — OPSİYON MASASI: fiyatlama modelleri, "değer mi?" değerlendirmesi, zincir tarayıcı, strateji kurucu.

Kilitler:
  1. Matematik: BSM (temettülü) q=0'da `bs_price` ile BİT-DENK, parite, Greekler sonlu farkla, CRR → BSM yakınsaması,
     Amerikan ≥ Avrupa, temettüsüz Amerikan call = Avrupa, CRR ↔ Crank-Nicolson, Merton λ=0 = BSM + parite,
     Bachelier paritesi ve ATM kapalı formu, Monte Carlo güven aralığı.
  2. Değerlendirme: tahmin uzlaşısı (PAHALI / UCUZ / MAKUL), alıcı ↔ satıcı simetrisi, makas toleransı, başabaş.
  3. Strateji: boğa yayılımı, straddle, covered call, çıplak call (sınırsız zarar), demir kondor, takvim yayılımı.
  4. Uçlar: JSON'da NaN yok, geçersiz girdi 500 değil `ok: false`, zincirden örtük temettü (parite forward),
     SALT-OKUNUR (IV geçmişine yazmaz, kontrat seçiciyi çağırmaz), her hükümde proje kanıtı.
     Zincirin ikinci adil değeri (vadenin SVI yüzeyi): pürüzsüz gülümsemede uyumlu, tek bozuk kotasyon aykırı,
     fiyat/tolerans ağırlığı geniş makaslı kanadın uyumu çekmesini önler, ekstrapolasyon yok, az noktada uyum yok.
  5. Pano: sekme Analiz grubunda, modül bloğu kayıtlı, sunucu metni kaçışlı basılır.
"""
from __future__ import annotations

import ast
import datetime
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import nihai.web.api_opsiyon as ao
import nihai.web.api_quant as aq
from nihai.ai import advanced_math as am
from nihai.ai import opsiyon_degerleme as od
from nihai.ai import quant_math as qm
from nihai.web.web_dashboard import app

KOK = Path(__file__).resolve().parents[1]
HTML = (KOK / "nihai" / "web" / "web_dashboard.html").read_text(encoding="utf-8")
client = TestClient(app)


def _et_bugun() -> datetime.date:
    return aq._bugun_et()


# ---------------------------------------------------------------------------
# 1) Matematik
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kd", ["c", "p"])
def test_bsm_q_sifirda_bs_price_ile_bit_denk_ve_parite(kd):
    for S, K, T, r, sg in [(100, 100, 0.25, 0.04, 0.25), (50, 70, 2.0, 0.01, 0.6), (300, 250, 0.05, 0.0, 0.15)]:
        assert od.bsm_price(S, K, T, r, 0.0, sg, kd) == qm.bs_price(S, K, T, r, sg, kd)
    S, K, T, r, q, sg = 100.0, 105.0, 0.5, 0.04, 0.03, 0.3
    c, p = od.bsm_price(S, K, T, r, q, sg, "c"), od.bsm_price(S, K, T, r, q, sg, "p")
    assert abs((c - p) - (S * math.exp(-q * T) - K * math.exp(-r * T))) < 1e-12


@pytest.mark.parametrize("kd", ["c", "p"])
def test_bsm_greekleri_sonlu_farkla_ayni(kd):
    S, K, T, r, q, sg, h = 100.0, 95.0, 0.4, 0.05, 0.02, 0.28, 1e-4
    g = od.bsm_greeks(S, K, T, r, q, sg, kd)

    def v(**d):
        a = {"s": S, "k": K, "t": T, "r": r, "q": q, "sigma": sg} | d
        return od.bsm_price(a["s"], a["k"], a["t"], a["r"], a["q"], a["sigma"], kd)

    fd = {"delta": (v(s=S + h) - v(s=S - h)) / (2 * h),
          "gamma": (v(s=S + h) - 2 * v() + v(s=S - h)) / h ** 2,
          "vega": (v(sigma=sg + h) - v(sigma=sg - h)) / (2 * h),
          "theta": -(v(t=T + h) - v(t=T - h)) / (2 * h),          # ∂V/∂t = −∂V/∂T
          "rho": (v(r=r + h) - v(r=r - h)) / (2 * h),
          "psi": (v(q=q + h) - v(q=q - h)) / (2 * h)}
    for ad, beklenen in fd.items():
        assert abs(g[ad] - beklenen) < (5e-4 if ad == "gamma" else 1e-5), ad
    g0 = od.bsm_greeks(S, K, T, r, 0.0, sg, kd)
    gq = qm.bs_greeks(S, K, T, r, sg, kd)
    for ad in ("delta", "gamma", "vega", "theta", "rho"):
        assert abs(g0[ad] - gq[ad]) < 1e-12, ad


def test_ortuk_vol_temettulu_geri_doner():
    for kd in "cp":
        fiyat = od.bsm_price(120, 110, 0.3, 0.03, 0.04, 0.37, kd)
        assert abs(od.bsm_implied_vol(fiyat, 120, 110, 0.3, 0.03, 0.04, kd) - 0.37) < 1e-8
    assert od.bsm_implied_vol(-1.0, 100, 100, 0.25, 0.0, 0.0, "c") is None


@pytest.mark.parametrize("kd", ["c", "p"])
def test_crr_bsm_ye_yakinsar_ve_amerikan_avrupadan_buyuk(kd):
    S, K, T, r, q, sg = 100.0, 105.0, 0.5, 0.04, 0.02, 0.3
    bsm = od.bsm_price(S, K, T, r, q, sg, kd)
    ort = 0.5 * (od.crr_binom(S, K, T, r, q, sg, kd, False, 400) + od.crr_binom(S, K, T, r, q, sg, kd, False, 401))
    assert abs(ort - bsm) < 0.01
    yak = od.crr_yakinsama(S, K, T, r, q, sg, kd)
    hatalar = [abs(x["fiyat"] - bsm) for x in yak]
    assert hatalar[-1] < hatalar[0]                                        # kaba ağaçtan inceye hata düşer
    assert od.crr_binom(S, K, T, r, q, sg, kd, True, 300) >= od.crr_binom(S, K, T, r, q, sg, kd, False, 300) - 1e-12


def test_temettusuz_amerikan_call_avrupaya_esit_ve_put_cn_ile_tutarli():
    av = od.crr_binom(100, 100, 1.0, 0.05, 0.0, 0.25, "c", False, 300)
    amr = od.crr_binom(100, 100, 1.0, 0.05, 0.0, 0.25, "c", True, 300)
    assert abs(av - amr) < 1e-9
    put = 0.5 * (od.crr_binom(90, 100, 1.0, 0.05, 0.0, 0.3, "p", True, 400)
                 + od.crr_binom(90, 100, 1.0, 0.05, 0.0, 0.3, "p", True, 401))
    assert abs(put - am.american_crank_nicolson(90, 100, 0.05, 0.3, 1.0)) < 0.02
    assert od.crr_binom(100, 100, 1.0, 5.0, 0.0, 0.01, "c", False, 10) is None   # p ∉ (0,1): arbitrajlı ağaç


def test_merton_lambda_sifirda_bsm_ve_parite_ve_kuyruk():
    a = dict(s=100.0, k=100.0, t=0.5, r=0.03, q=0.01, sigma=0.2)
    for kd in "cp":
        assert od.merton_jump_price(**a, lam=0.0, mu_j=-0.1, sigma_j=0.15, kind=kd) == od.bsm_price(**a, kind=kd)
    c = od.merton_jump_price(**a, lam=1.0, mu_j=-0.1, sigma_j=0.15, kind="c")
    p = od.merton_jump_price(**a, lam=1.0, mu_j=-0.1, sigma_j=0.15, kind="p")
    assert abs((c - p) - (100 * math.exp(-0.01 * 0.5) - 100 * math.exp(-0.03 * 0.5))) < 1e-9   # RN ölçüsü: parite
    otm_put = od.merton_jump_price(**(a | {"k": 80.0}), lam=1.0, mu_j=-0.1, sigma_j=0.15, kind="p")
    assert otm_put > od.bsm_price(**(a | {"k": 80.0}), kind="p")            # kalın sol kuyruk
    assert od.merton_jump_price(**a, lam=-1.0, mu_j=0.0, sigma_j=0.1, kind="c") is None


def test_bachelier_parite_ve_atm_kapali_form():
    S, K, T, r, q, sn = 100.0, 103.0, 0.5, 0.04, 0.01, 22.0
    c, p = od.bachelier_price(S, K, T, r, q, sn, "c"), od.bachelier_price(S, K, T, r, q, sn, "p")
    F = S * math.exp((r - q) * T)
    assert abs((c - p) - math.exp(-r * T) * (F - K)) < 1e-10
    atm = od.bachelier_price(S, F, T, r, q, sn, "c")
    assert abs(atm - math.exp(-r * T) * sn * math.sqrt(T) / math.sqrt(2 * math.pi)) < 1e-10


def test_monte_carlo_guven_araligi_ve_belirlenimci():
    a = od.mc_european(100, 100, 0.5, 0.03, 0.01, 0.3, "c", 200_000, 11)
    b = od.mc_european(100, 100, 0.5, 0.03, 0.01, 0.3, "c", 200_000, 11)
    assert a == b and a["n"] == 200_000
    assert a["alt95"] <= od.bsm_price(100, 100, 0.5, 0.03, 0.01, 0.3, "c") <= a["ust95"]
    # Antitetik çiftler standart hatayı DÜŞÜRÜR (ölçüldü: ATM call'da ×0,79). Çift kaldırılırsa (s2 = s1) fiyat yine
    # doğrudur ama hata ×1,41 olur — mutasyon 196-6 bunu yalnız bu satır yakalar.
    z = np.random.default_rng(99).standard_normal(200_000)
    st = 100 * np.exp((0.03 - 0.01 - 0.045) * 0.5 + 0.3 * math.sqrt(0.5) * z)
    duz_hata = (math.exp(-0.015) * np.maximum(st - 100, 0)).std(ddof=1) / math.sqrt(200_000)
    assert a["std_hata"] < 0.9 * duz_hata


def test_lognormal_olasilik_risk_notrde_n_d2():
    S, K, T, r, q, sg = 100.0, 110.0, 0.5, 0.04, 0.0, 0.3
    d2 = (math.log(S / K) + (r - 0.5 * sg * sg) * T) / (sg * math.sqrt(T))
    assert abs(od.lognormal_ust_olasilik(S, K, T, r, q, sg) - qm._norm_cdf(d2)) < 1e-12


@pytest.mark.parametrize("fn,arg", [(od.bsm_price, (100, 100, 0.25, 0.04, 0, float("nan"), "c")),
                                    (od.bsm_price, (100, 100, -1, 0.04, 0, 0.2, "c")),
                                    (od.bsm_greeks, (100, 100, 0.25, 0.04, 0, 0.2, "x")),
                                    (od.crr_binom, (100, 100, 0.25, 0.04, 0, 0.2, "c", False, 0)),
                                    (od.bachelier_price, (100, 100, 0.25, 0.04, 0, 0.0, "c")),
                                    (od.mc_european, (100, 100, 0.25, 0.04, 0, -0.2, "c"))])
def test_gecersiz_girdi_none_istisna_yok(fn, arg):
    assert fn(*arg) is None


# ---------------------------------------------------------------------------
# 2) Değerlendirme
# ---------------------------------------------------------------------------
def _deg(prim_sigma, tahmin, yon="al", kd="c", **kw):
    prim = od.bsm_price(100, 100, 30 / 365, 0.04, 0.0, prim_sigma, kd)
    return od.degerlendir(s=100, k=100, t=30 / 365, r=0.04, q=0.0, kind=kd, yon=yon, prim=prim,
                          tahminler={f"t{i}": s for i, s in enumerate(tahmin)}, **kw)


def test_degerlendirme_uzlasi_hukmu():
    d = _deg(0.30, [0.20, 0.21, 0.22])
    assert d["hukum"] == "ALEYHINE" and d["etiket"] == "PAHALI" and abs(d["iv"] - 0.30) < 1e-8
    assert all(x["kenar"] < 0 and x["vol_farki"] > 0 for x in d["tahminler"])
    s = _deg(0.30, [0.20, 0.21, 0.22], yon="sat")
    assert s["hukum"] == "LEHINE" and s["etiket"] == "PAHALI"                # satıcı için pahalı prim lehine
    assert all(abs(a["kenar"] + b["kenar"]) < 1e-12 for a, b in zip(d["tahminler"], s["tahminler"], strict=True))
    u = _deg(0.20, [0.30, 0.32, 0.35])
    assert u["hukum"] == "LEHINE" and u["etiket"] == "UCUZ"
    m = _deg(0.25, [0.20, 0.25, 0.30])
    assert m["hukum"] == "BELIRSIZ" and m["etiket"] == "MAKUL"
    e = _deg(0.25, [0.25, 0.25])
    assert all(x["durum"] == "makul" for x in e["tahminler"])
    assert od.degerlendir(s=100, k=100, t=0.1, r=0.0, q=0.0, kind="c", yon="al", prim=2.0, tahminler={})["hukum"] \
        == "OLCULEMEDI"


def test_degerlendirme_alici_ask_satici_bid_ve_tolerans_yarim_makas():
    d = od.degerlendir(s=100, k=105, t=0.1, r=0.04, q=0.0, kind="c", yon="al", bid=1.8, ask=2.2,
                       tahminler={"a": 0.25})
    assert d["islem_fiyati"] == 2.2 and abs(d["prim_orta"] - 2.0) < 1e-12
    assert abs(d["tolerans"] - 0.2) < 1e-12 and abs(d["basabas"] - 107.2) < 1e-12
    s = od.degerlendir(s=100, k=105, t=0.1, r=0.04, q=0.0, kind="p", yon="sat", bid=6.0, ask=6.4,
                       tahminler={"a": 0.25})
    assert s["islem_fiyati"] == 6.0 and abs(s["basabas"] - 99.0) < 1e-12
    assert s["tahminler"][0]["p_kar"] == pytest.approx(
        od.lognormal_ust_olasilik(100, 99.0, 0.1, 0.04, 0.0, 0.25), abs=1e-12)   # satıcı put: S_T > BE kazanır


def test_degerlendirme_tarihsel_bootstrap():
    rng = np.random.default_rng(5)
    tg = rng.normal(0.0, 0.25 * math.sqrt(30 / 365), 4000)
    d = _deg(0.25, [0.25], tarihsel_getiri=tg)
    t = d["tarihsel"]
    assert t["n"] == 4000 and abs(t["adil"] - d["tahminler"][0]["adil"]) < 0.25
    assert 0 < t["p_kar"] < 1 and "Örtüşen" in t["not"]


# ---------------------------------------------------------------------------
# 3) Strateji
# ---------------------------------------------------------------------------
def _str(bacaklar, **kw):
    a = {"s": 100.0, "r": 0.04, "q": 0.0, "sigma": 0.25, "gun": 30.0} | kw
    return od.strateji_degerle(bacaklar, **a)


def test_boga_yayilimi_metrikleri():
    r = _str([{"tip": "c", "yon": "al", "k": 100, "prim": 5}, {"tip": "c", "yon": "sat", "k": 110, "prim": 2}])
    assert r["en_cok_kar"] == pytest.approx(700) and r["en_cok_zarar"] == pytest.approx(-300)
    assert r["basabas"] == [pytest.approx(103.0)] and r["net_prim"] == pytest.approx(-300)
    assert r["borc_alacak"] == "borc" and not r["sinirsiz_kar"] and not r["sinirsiz_zarar"]


def test_straddle_iki_basabas_sinirsiz_kar():
    r = _str([{"tip": "c", "yon": "al", "k": 100, "prim": 4}, {"tip": "p", "yon": "al", "k": 100, "prim": 3.5}])
    assert r["basabas"] == [pytest.approx(92.5), pytest.approx(107.5)]
    assert r["sinirsiz_kar"] and r["en_cok_kar"] is None and r["en_cok_zarar"] == pytest.approx(-750)


def test_covered_call_ve_ciplak_call():
    r = _str([{"tip": "s", "yon": "al", "adet": 100}, {"tip": "c", "yon": "sat", "k": 105, "prim": 2}])
    assert r["en_cok_kar"] == pytest.approx(700) and r["basabas"] == [pytest.approx(98.0)]
    assert r["en_cok_zarar"] == pytest.approx(-9800, abs=1e-3)              # S → 0
    n = _str([{"tip": "c", "yon": "sat", "k": 100}])
    assert n["sinirsiz_zarar"] and n["en_cok_zarar"] is None and n["model_fiyati_kullanildi"] == [0]
    assert n["en_cok_kar"] == pytest.approx(100 * od.bsm_price(100, 100, 30 / 365, 0.04, 0, 0.25, "c"))


def test_demir_kondor():
    b = [{"tip": "p", "yon": "al", "k": 85, "prim": 0.5}, {"tip": "p", "yon": "sat", "k": 90, "prim": 1.2},
         {"tip": "c", "yon": "sat", "k": 110, "prim": 1.1}, {"tip": "c", "yon": "al", "k": 115, "prim": 0.4}]
    r = _str(b)
    kredi = (1.2 - 0.5 + 1.1 - 0.4) * 100
    assert r["net_prim"] == pytest.approx(kredi) and r["en_cok_kar"] == pytest.approx(kredi)
    assert r["en_cok_zarar"] == pytest.approx(-(500 - kredi))
    assert r["basabas"] == [pytest.approx(90 - kredi / 100), pytest.approx(110 + kredi / 100)]


def test_takvim_yayilimi_ufuk_en_erken_vade_ve_senaryo_tutarli():
    b = [{"tip": "c", "yon": "sat", "k": 100, "gun": 30}, {"tip": "c", "yon": "al", "k": 100, "gun": 60}]
    r = _str(b, gun=45)
    assert r["ufuk_gun"] == 30 and r["en_cok_kar"] > 0 > r["en_cok_zarar"] and len(r["basabas"]) == 2
    sen = r["senaryo"]
    i0, j0 = sen["soklar"].index(0.0), sen["vol_kaymalari"].index(0.0)
    assert abs(sen["spot_vol"][j0][i0]) < 1e-9                               # model primleriyle giriş: anında K/Z 0
    son = sen["spot_zaman"][-1]
    sp = 100 * (1 + np.asarray(sen["soklar"]))
    beklenen = np.interp(sp, r["izgara"], r["kz_ufuk"])
    assert np.allclose(son, beklenen, atol=0.5)


def test_strateji_izgarasi_oynakliga_gore_daralir():
    """Regresyon (Tur-196 tarayıcı denetimi): ızgara eskiden spot ±%60'tı — 35 günlük kondorda ilgi bölgesi grafiğin
    %10'una sıkışıyordu. Artık ±4,5σ√T (en az ±%10) ve strike'ların ±%10'u; en çok zarar yine S→0 ucundan ölçülür."""
    r = _str([{"tip": "c", "yon": "al", "k": 100, "prim": 3.0}], gun=35)
    yay = 4.5 * 0.25 * math.sqrt(35 / 365)                                  # ±%42 (eskiden ±%60)
    assert r["izgara"][0] == pytest.approx(100 * math.exp(-yay)) and r["izgara"][-1] == pytest.approx(100 * math.exp(yay))
    kaynak = (KOK / "nihai" / "ai" / "opsiyon_degerleme.py").read_text(encoding="utf-8")
    assert "lo = max(1e-6, min([0.4 * sf]" not in kaynak
    p = _str([{"tip": "p", "yon": "al", "k": 100, "prim": 3.0}], gun=10)
    assert p["en_cok_kar"] == pytest.approx(9700, abs=1e-2)                  # S → 0 ucu ızgaranın dışında


def test_hisse_kar_olasiligi_risk_notr():
    r = _str([{"tip": "s", "yon": "al", "adet": 1}], sigma=0.3)
    beklenen = od.lognormal_ust_olasilik(100, 100, 30 / 365, 0.04, 0.0, 0.3)
    assert abs(r["risk_notr"]["p_kar"] - beklenen) < 2e-3
    assert r["greekler"]["delta"] == 1.0


def test_strateji_gecersiz_bacak_none():
    assert _str([{"tip": "x", "k": 100}]) is None
    assert _str([{"tip": "c", "yon": "al"}]) is None
    assert _str([]) is None


# ---------------------------------------------------------------------------
# 4) Uçlar
# ---------------------------------------------------------------------------
Q_SENTETIK = 0.015


class _Saglayici:
    def get_bars(self, symbol, interval, lookback=200):
        n = min(int(lookback), 900)
        rng = np.random.default_rng(3)
        close = 100.0 * np.exp(np.cumsum(rng.standard_t(4, n) * 0.01))
        idx = pd.date_range("2022-01-03", periods=n, freq="B")
        return pd.DataFrame({"open": close * 0.999, "high": close * 1.006, "low": close * 0.994, "close": close,
                             "volume": np.full(n, 1e6)}, index=idx)

    def get_option_chain(self, symbol, expiry=None):
        bugun = _et_bugun()
        exps = [(bugun + datetime.timedelta(days=k)).isoformat() for k in (3, 30, 60)]
        if expiry is None:
            expiry = exps[0]
        t = max((datetime.date.fromisoformat(expiry) - bugun).days, 1) / 365.0
        K = np.arange(80.0, 121.0, 2.5)
        lm = np.log(K / 100.0)
        iv = 0.22 + 0.3 * lm ** 2 - 0.1 * lm

        def df(kind):
            m = np.array([od.bsm_price(100.0, float(k), t, 0.04, Q_SENTETIK, float(s), kind)
                          for k, s in zip(K, iv, strict=True)])
            return pd.DataFrame({"strike": K, "bid": m * 0.99, "ask": m * 1.01, "lastPrice": m,
                                 "impliedVolatility": iv, "openInterest": 1000, "volume": 500})

        return {"calls": df("c"), "puts": df("p"), "underlying_price": 100.0, "expiry": expiry,
                "all_expiries": exps}


@pytest.fixture
def saglayici(monkeypatch):
    import nihai.data.event_calendar as ec
    import nihai.data.iv_history as ivh
    import nihai.risk.option_strategy as ost

    monkeypatch.setattr(aq, "_provider", lambda: _Saglayici())
    monkeypatch.setattr(ec, "days_to_next_earnings", lambda s: 12)
    monkeypatch.setattr(ec, "ex_dividend_context", lambda s: (None, None))

    def yasak(*a, **k):
        raise AssertionError("Opsiyon Masası yazma/seçim yolunu çağırdı")

    monkeypatch.setattr(ivh, "append_iv_today", yasak)
    monkeypatch.setattr(ost, "select_option_contract", yasak)
    ao._onbellek.clear()
    yield
    ao._onbellek.clear()


def _json(r):
    assert r.status_code == 200, r.text[:300]
    d = r.json()
    json.dumps(d, allow_nan=False)
    return d


def test_fiyatla_dokuz_model_ve_tutarlilik():
    d = _json(client.get("/api/opsiyon/fiyatla?s=100&k=95&gun=60&r=0.04&q=0&sigma=0.3&kind=p&premium=4"))
    assert d["ok"]
    ids = [m["id"] for m in d["modeller"]]
    assert ids == ["bsm", "crr_avrupa", "crr_amerikan", "cn_amerikan", "lsmc", "heston", "merton", "bachelier",
                   "monte_carlo"]
    f = {m["id"]: m for m in d["modeller"]}
    assert abs(f["crr_avrupa"]["fiyat"] - d["bsm"]) < 0.01
    assert f["crr_amerikan"]["fiyat"] >= f["crr_avrupa"]["fiyat"]
    assert abs(f["cn_amerikan"]["fiyat"] - f["crr_amerikan"]["fiyat"]) < 0.03
    assert f["lsmc"]["fiyat"] is not None and f["monte_carlo"]["ek"]["bsm_icinde"]
    assert f["bsm"]["iv_esdeger"] == pytest.approx(0.3, abs=1e-4)
    assert d["iv_premium"] is not None and d["premium_sinir_ici"] is True
    assert d["greekler"]["birimler"]["theta"] == "takvim günü"
    assert len(d["crr_yakinsama"]["avrupa"]) == 7
    c = _json(client.get("/api/opsiyon/fiyatla?kind=c&q=0.02"))
    f = {m["id"]: m for m in c["modeller"]}
    assert f["cn_amerikan"]["fiyat"] is None and "q = 0" in f["cn_amerikan"]["not"]


@pytest.mark.parametrize("sorgu", ["s=-1", "k=0", "gun=0", "sigma=0", "r=5", "q=2", "sigma=nan", "contracts=0",
                                   "binom_adim=5", "mc_yol=10"])
def test_fiyatla_gecersiz_girdi_ok_false(sorgu):
    d = _json(client.get(f"/api/opsiyon/fiyatla?{sorgu}"))
    assert d["ok"] is False and d["reason"]


def test_degerlendir_sembolden_alti_tahmin_ve_kanit(saglayici):
    d = _json(client.get("/api/opsiyon/degerlendir?s=100&k=100&gun=30&kind=c&yon=al&bid=2.9&ask=3.1&symbol=AAA"))
    assert d["ok"]
    adlar = [x["ad"] for x in d["sonuc"]["tahminler"]]
    assert adlar[:3] == ["RV 21 gün", "RV 63 gün", "RV 252 gün"] and len(adlar) == 6
    assert any(a.startswith("GARCH(1,1)") for a in adlar) and "EWMA (λ=0,94)" in adlar
    assert d["sonuc"]["hukum"] in ("LEHINE", "ALEYHINE", "BELIRSIZ")
    assert d["kanit"]["ozet"].startswith("Bu hüküm bir AL/SAT önerisi değildir")
    assert d["dagilim"]["risk_notr"] and d["dagilim"]["tarihsel"]["orta"]
    assert d["olaylar"] and d["olaylar"][0]["tur"] == "bilanco"            # 12 gün sonra bilanço, vade 30 gün
    assert d["sonuc"]["tarihsel"]["n"] > 100 and d["tahmin_detay"]["n_bar"] > 100


def test_degerlendir_tahminsiz_ve_primsiz_reddedilir(saglayici):
    assert _json(client.get("/api/opsiyon/degerlendir?prim=3"))["ok"] is False
    assert _json(client.get("/api/opsiyon/degerlendir?sigma_elle=0.2"))["ok"] is False
    d = _json(client.get("/api/opsiyon/degerlendir?prim=3&sigma_elle=0.2"))
    assert d["ok"] and [x["ad"] for x in d["sonuc"]["tahminler"]] == ["Elle girilen σ"]
    assert _json(client.get("/api/opsiyon/degerlendir?prim=3&sigma_elle=0"))["ok"] is False


def test_zincir_ortuk_temettu_iv_ve_salt_okunur(saglayici):
    d = _json(client.get("/api/opsiyon/zincir?symbol=AAA&r=0.04"))
    assert d["ok"] and d["forward_kaynak"] == "parite"
    assert d["expiry"] == d["vadeler"][1] and d["dte"] >= ao.VARSAYILAN_EN_AZ_GUN   # 3 günlük vade atlanır
    assert d["q_ortuk"] == pytest.approx(Q_SENTETIK, abs=2e-3) and d["q_guvenilir"] is True
    assert d["calls"] and d["puts"] and d["sigma_referans"] and d["referans_ad"] == "Tahminlerin medyanı"
    for x in d["calls"]:
        k = x["k"]
        beklenen = 0.22 + 0.3 * math.log(k / 100) ** 2 - 0.1 * math.log(k / 100)
        assert x["iv"] == pytest.approx(beklenen, abs=3e-3), k
        assert x["likit"] is True
        if x["durum"] == "pahali":
            assert x["mid"] > x["adil"]
        if x["durum"] == "ucuz":
            assert x["mid"] < x["adil"]
    assert len(d["gulumseme"]["k"]) >= 10 and d["atm_iv"] == pytest.approx(0.22, abs=0.01)
    assert [x["derin_itm"] for x in d["calls"]] == [x["k"] < 97.0 for x in d["calls"]]
    assert [x["derin_itm"] for x in d["puts"]] == [x["k"] > 103.0 for x in d["puts"]]
    d2 = _json(client.get(f"/api/opsiyon/zincir?symbol=AAA&expiry={d['vadeler'][2]}&vol_kaynak=RV 63 gün"))
    assert d2["ok"] and d2["referans_ad"] == "RV 63 gün" and d2["dte"] > d["dte"]
    kisa = _json(client.get(f"/api/opsiyon/zincir?symbol=AAA&expiry={d['vadeler'][0]}"))
    assert kisa["ok"] and kisa["dte"] < ao.Q_GUVENILIR_GUN and kisa["q_guvenilir"] is False
    assert _json(client.get("/api/opsiyon/zincir?symbol=AAA&expiry=2000-01-01"))["ok"] is False


def _gercek_iv(k: float) -> float:
    lm = math.log(k / 100.0)
    return 0.22 + 0.3 * lm ** 2 - 0.1 * lm


def _bozuk_saglayici(monkeypatch, bozma):
    """`bozma(kind, K, bid, ask) -> (bid, ask)` ile kotasyonları değiştiren sağlayıcı (pürüzsüz zincirin üstüne)."""

    class _Bozuk(_Saglayici):
        def get_option_chain(self, symbol, expiry=None):
            ch = super().get_option_chain(symbol, expiry)
            for kind in ("c", "p"):
                df = ch["calls" if kind == "c" else "puts"].copy()
                ba = [bozma(kind, float(k), float(b), float(a)) for k, b, a in zip(df["strike"], df["bid"], df["ask"],
                                                                                   strict=True)]
                df["bid"], df["ask"] = [b for b, _ in ba], [a for _, a in ba]
                ch["calls" if kind == "c" else "puts"] = df
            return ch

    monkeypatch.setattr(aq, "_provider", lambda: _Bozuk())


def test_zincir_yuzey_adili_puruzsuz_gulumsemede_uyumlu(saglayici):
    d = _json(client.get("/api/opsiyon/zincir?symbol=AAA"))
    y = d["yuzey"]
    assert y["ok"] and y["n"] >= ao.YUZEY_EN_AZ_NOKTA and y["kelebek_temiz"] is True and y["basarili"] is True
    # Sentetik gülümseme log-moneyness'ta KARESEL; SVI kanatta doğrusallaşır. Fiyat/tolerans ağırlığı bu farkı ucuz
    # kanat opsiyonlarına bırakır (K=80'de IV ~1,5 puan, fiyat < 1 sent) → IV RMSE değil fiyat sapması sınanır.
    assert y["rmse_iv"] < 0.01 and y["olcek_tol"] < 1.0 and y["aykiri_esik_tol"] >= 1.0
    assert y["k_araligi"] == [80.0, 120.0]                    # OTM put 80'den OTM call 120'ye
    g = d["gulumseme"]["svi"]
    assert len(g["k"]) == ao.YUZEY_IZGARA and g["k"] == sorted(g["k"])
    assert g["k"][0] == pytest.approx(80.0, abs=1e-3) and g["k"][-1] == pytest.approx(120.0, abs=1e-3)
    for taraf in ("calls", "puts"):
        for x in d[taraf]:
            if 92.5 <= x["k"] <= 107.5:
                assert x["iv_yuzey"] == pytest.approx(_gercek_iv(x["k"]), abs=2e-3), (taraf, x["k"])
            assert x["sapma_yuzey"] == pytest.approx(x["mid"] - x["adil_yuzey"], abs=2e-4)
            assert x["durum_yuzey"] == "uyumlu", (taraf, x["k"], x["sapma_yuzey_tol"])
            # İkinci adil değer gerçekten ikinci: yüzey kotasyonu açıklar, tek-σ tahmini açıklamaz.
            assert abs(x["sapma_yuzey"]) <= max(0.01 * x["mid"], 0.01) + 1e-9
    # Yüzey adili, IV'si derin ITM'de kötü koşullu olan kontrata da OTM taraftan değer verir (parite).
    itm = next(x for x in d["calls"] if x["k"] == 85.0)
    assert itm["derin_itm"] and itm["adil_yuzey"] == pytest.approx(itm["mid"], rel=0.01)


@pytest.mark.parametrize("carpan,beklenen", [(1.25, "ustunde"), (0.75, "altinda")])
def test_zincir_tek_bozuk_kotasyon_aykiri(saglayici, monkeypatch, carpan, beklenen):
    _bozuk_saglayici(monkeypatch, lambda kind, k, b, a: (b * carpan, a * carpan) if (kind, k) == ("c", 110.0)
                     else (b, a))
    d = _json(client.get("/api/opsiyon/zincir?symbol=AAA"))
    hedef = next(x for x in d["calls"] if x["k"] == 110.0)
    assert hedef["durum_yuzey"] == beklenen and abs(hedef["sapma_yuzey_tol"]) > d["yuzey"]["aykiri_esik_tol"]
    # Tek uyum bozuk kotasyonu kendine çeker ve sapmasının bir kısmını komşulara yayar (maskeleme; yeniden uyum
    # ölçüldü ve gerçek veride benimsenmedi — `_yuzey_kur`). Kilit: en açık aykırı bozuk kotasyonun kendisidir;
    # yayılma yalnız komşu strike'lara ve onun üçte birinden küçük.
    diger = [(t, x) for t in ("calls", "puts") for x in d[t] if (t, x["k"]) != ("calls", 110.0)]
    yayilan = [x for _, x in diger if x["durum_yuzey"] != "uyumlu"]
    assert len(yayilan) <= 2
    for x in yayilan:
        assert abs(x["k"] - 110.0) <= 5.0 and abs(x["sapma_yuzey_tol"]) < abs(hedef["sapma_yuzey_tol"]) / 3


@pytest.mark.parametrize("bozuk,orta_kat", [((("p", 80.0), ("p", 82.5)), 1.6),   # ucuz kanat: vega da susturur
                                             ((("c", 105.0),), 1.08)])               # ATM yakını: yalnız makas susturur
def test_zincir_yuzey_genis_makasli_kotasyon_uyumu_cekmez(saglayici, monkeypatch, bozuk, orta_kat):
    """Fiyat/tolerans ağırlığı (BULGU-196-8): orta fiyatı bozuk AMA makası çok geniş kotasyon yüzeyi çekmez, kendisi de
    "aykırı" sayılmaz (makasın içindedir). Toplam varyansta eşit ağırlıklı uyum kanada ATM kadar söz verirdi; yalnız
    fiyat (vega) ağırlığı ise ATM yakınındaki illikit kotasyona likit komşusu kadar söz verirdi."""
    def bozma(kind, k, b, a):
        if (kind, k) in bozuk:
            m = 0.5 * (b + a) * orta_kat
            return m * 0.4, m * 1.6        # makas ortanın %120'si
        return b, a

    _bozuk_saglayici(monkeypatch, bozma)
    d = _json(client.get("/api/opsiyon/zincir?symbol=AAA"))
    assert d["yuzey"]["ok"]
    for kd, taraf in (("c", "calls"), ("p", "puts")):
        for x in d[taraf]:
            if (kd, x["k"]) in bozuk:
                assert x["durum_yuzey"] == "uyumlu" and abs(x["sapma_yuzey_tol"]) <= 1.0, x["k"]   # makas içinde
            elif 92.5 <= x["k"] <= 107.5:
                assert x["durum_yuzey"] == "uyumlu", (taraf, x["k"])
                assert x["iv_yuzey"] == pytest.approx(_gercek_iv(x["k"]), abs=2e-3), (taraf, x["k"])


def test_yuzey_az_noktada_yok_ve_ekstrapolasyon_yapmaz(saglayici, monkeypatch):
    noktalar = [(k, _gercek_iv(k), 1.0) for k in (90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0)]
    assert ao._yuzey(noktalar, 100.0, 0.1) is None                                     # 7 < 8 nokta
    yz = ao._yuzey(noktalar + [(85.0, _gercek_iv(85.0), 1.0)], 100.0, 0.1)
    assert yz is not None and ao._yuzey_iv(yz, 100.0, 100.0, 0.1) == pytest.approx(0.22, abs=3e-3)
    assert ao._yuzey_iv(yz, 84.0, 100.0, 0.1) is None and ao._yuzey_iv(yz, 121.0, 100.0, 0.1) is None
    assert ao._yuzey([(k, s, 0.0) for k, s, _ in noktalar + [(85.0, 0.25, 0.0)]], 100.0, 0.1) is None  # ağırlık yok

    # Uçta: yalnız 5 strike'lık zincir → yüzey yok, satırlarda yüzey alanları boş, ilk adil değer yerinde.
    class _Sig(_Saglayici):
        def get_option_chain(self, symbol, expiry=None):
            ch = super().get_option_chain(symbol, expiry)
            for t in ("calls", "puts"):
                ch[t] = ch[t][ch[t]["strike"].between(95.0, 105.0)].reset_index(drop=True)
            return ch

    monkeypatch.setattr(aq, "_provider", lambda: _Sig())
    d = _json(client.get("/api/opsiyon/zincir?symbol=AAA"))
    assert d["ok"] and d["yuzey"]["ok"] is False and str(ao.YUZEY_EN_AZ_NOKTA) in d["yuzey"]["reason"]
    assert d["gulumseme"]["svi"] is None
    for x in d["calls"] + d["puts"]:
        assert x["adil_yuzey"] is None and x["durum_yuzey"] is None and x["adil"] is not None


def test_strateji_ucu_ve_dogrulama():
    govde = {"s": 100, "sigma": 0.25, "gun": 30,
             "bacaklar": [{"tip": "c", "yon": "al", "k": 100, "prim": 5}, {"tip": "c", "yon": "sat", "k": 110, "prim": 2}]}
    d = _json(client.post("/api/opsiyon/strateji", json=govde))
    assert d["ok"] and d["en_cok_kar"] == pytest.approx(700) and d["basabas"] == [pytest.approx(103.0)]
    assert len(d["senaryo"]["spot_vol"]) == 5 and len(d["senaryo"]["spot_vol"][0]) == 11
    eksik = _json(client.post("/api/opsiyon/strateji", json=govde | {"bacaklar": [{"tip": "c", "yon": "al"}]}))
    assert eksik["ok"] is False and "strike" in eksik["reason"]
    assert client.post("/api/opsiyon/strateji", json=govde | {"bacaklar": []}).status_code == 422


def test_uc_modulu_yazma_ve_secim_yolunu_cagirmaz():
    """Regresyon kapısı: Opsiyon Masası salt-okunurdur — IV geçmişine satır yazan `select_option_contract` /
    `append_iv_today` ve canlı durum dosyaları bu modülde ÇAĞRILMAZ (yalnız belgede anılabilir)."""
    kaynak = (KOK / "nihai" / "web" / "api_opsiyon.py").read_text(encoding="utf-8")
    agac = ast.parse(kaynak)
    cagri = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
             for n in ast.walk(agac) if isinstance(n, ast.Call)}
    for yasak in ("select_option_contract", "append_iv_today", "write_text", "write_bytes", "to_csv", "open"):
        assert yasak not in cagri, yasak
    alinan = {a.name for n in ast.walk(agac) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert not alinan & {"select_option_contract", "append_iv_today", "get_portfolio_status"}


# ---------------------------------------------------------------------------
# 5) Pano
# ---------------------------------------------------------------------------
def test_pano_sekmesi_ve_modul_blogu():
    analiz = HTML[HTML.index('<span class="tab-group-label">Analiz</span>'):]
    analiz = analiz[: analiz.index('<span class="tab-group-label">Beyin</span>')]
    assert 'aria-controls="tab-opsiyon" onclick="switchTab(\'tab-opsiyon\', this)"' in analiz
    assert '<div id="tab-opsiyon" class="tab-content">' in HTML
    assert "if (tabId === 'tab-opsiyon' && typeof opsMasaAc === 'function') opsMasaAc();" in HTML
    beklenen = json.loads(re.search(r"var beklenen = (\[.*?\]);", HTML).group(1))
    assert beklenen[-1] == "m13-opsiyon-masasi"
    blok = HTML[HTML.index("[pano modülü m13-opsiyon-masasi]"):]
    blok = blok[: blok.index("</script>")]
    for fn in ("opsMasaAc", "opsFiyatla", "opsDegerlendir", "opsZincir", "opsZincirSec", "opsStrateji",
               "opsSablon", "opsBacakEkle", "opsSenaryoCiz"):
        assert f"function {fn}(" in blok, fn
    for uc in ("opsiyon/fiyatla?", "opsiyon/degerlendir?", "opsiyon/zincir?", "'opsiyon/strateji', 'POST'"):
        assert uc in blok, uc
    # Sunucudan gelen metin (model adı, açıklama, tahmin adı, olay, kanıt) kaçışlı basılır.
    assert "escapeHtml(m.ad)" in blok and "escapeHtml(t.ad)" in blok and "escapeHtml(o.metin)" in blok
    # Zincirin ikinci adil değeri: tablo sütunları, SVI eğrisi, sapma çubuğu, kaçışlı not/gerekçe.
    for parca in ("<th>Yüzey adili</th>", "<th>Yüzeye göre</th>", "x.adil_yuzey", "x.durum_yuzey", "g.svi",
                  "x.sapma_yuzey", "escapeHtml(d.not_yuzey)", "escapeHtml(yz.reason"):
        assert parca in blok, parca


def test_zincir_arka_uc_metinleri_sozlukte(saglayici):
    """Arka uçtan gelen ekran metni `tools.pano_i18n` taramasına girmez → pano_en.json'a ELLE girer (CLAUDE.md)."""
    sozluk = json.loads((KOK / "nihai" / "web" / "pano_en.json").read_text(encoding="utf-8"))
    d = _json(client.get("/api/opsiyon/zincir?symbol=AAA"))
    assert " ".join(d["not_yuzey"].split()) in sozluk
    assert "Yüzey uydurmak için en az {0} OTM noktası gerekir ({1} var)." in sozluk
    assert "SVI uyumu bu noktalarda yakınsamadı." in sozluk
