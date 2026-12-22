"""test_tur193_kosullu_evt.py — koşullu EVT kuyruk (GPD; McNeil-Frey 2000) geri test modelleri (Tur-193).

Dört soru:
  1) **GPD tahmincisi doğru mu?** PWM (Hosking-Wallis) ve MLE simüle GPD'den ξ/β'yı geri kazanır; MLE scipy
     `genpareto.fit` ile örtüşür; ξ → 0 üstel limiti sürekli; destek/kutu dışı ceza; kenar girdiler None.
  2) **EVT kuyruğu doğru mu?** Kapalı form q_L(α) ve ES_L elle aynı (ξ ≠ 0 ve ξ = 0 dalı); bilinen dağılımlarda
     (Gauss, Student-t(4)) %99 kuantil ve ES doğru; kuantiller sıralı ve ES kuyrukta; ters dağılım çekilişi GPD.
  3) **Motora doğru mu bağlandı?** EVT eklemek FHS/HAR/Realized GARCH çıktısını değiştirmez; *_evt σ²'si tabanıyla aynı;
     EVT kuantili blok boyunca sabit; yarı-parametrik simülasyon kuyruğu GPD'den çeker; geri test alanları, MCS üyeliği.
  4) **Bağlandı mı?** Uç etiketleri ve `xi_ort`; pano seçenekleri/notu; katalog; İngilizce sözlük.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import nihai.web.api_quant as aq
from nihai.ai import risk_geritest as rg

KOK = Path(__file__).resolve().parents[1]
HTML = (KOK / "nihai" / "web" / "web_dashboard.html").read_text(encoding="utf-8")


def _garch_t_sim(n, nu=4.0, tohum=0):
    rng = np.random.default_rng(tohum)
    z = rng.standard_t(nu, n) / math.sqrt(nu / (nu - 2.0))
    s2, r = 0.02 / (1 - 0.08 - 0.9), np.empty(n)
    for t in range(n):
        r[t] = math.sqrt(s2) * z[t]
        s2 = 0.02 + 0.08 * r[t] ** 2 + 0.9 * s2
    return r * 0.01


# ---------------------------------------------------------------------------
# 1) GPD
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("xi,beta", [(0.25, 1.0), (0.0, 0.7), (-0.2, 2.0)])
def test_gpd_pwm_ve_mle_parametreyi_geri_kazanir(xi, beta):
    rng = np.random.default_rng(3)
    y = stats.genpareto.rvs(xi, scale=beta, size=4000, random_state=rng)
    xp, bp = rg.gpd_pwm(y)
    xm, bm = rg.gpd_uydur(y)
    assert abs(xp - xi) < 0.06 and abs(bp / beta - 1) < 0.08
    assert abs(xm - xi) < 0.05 and abs(bm / beta - 1) < 0.06


@pytest.mark.parametrize("tohum", range(4))
def test_gpd_mle_scipy_ile_ortusur(tohum):
    y = stats.genpareto.rvs(0.15, scale=0.8, size=50, random_state=np.random.default_rng(tohum))
    xi, beta = rg.gpd_uydur(y)
    c, _, s = stats.genpareto.fit(y, floc=0)
    assert abs(xi - c) < 1e-3 and abs(beta / s - 1) < 1e-3
    assert rg.gpd_nll(np.array([xi, math.log(beta)]), y) <= -np.sum(stats.genpareto.logpdf(y, c, scale=s)) + 1e-6


def test_gpd_nll_ustel_limit_ve_cezalar():
    y = np.random.default_rng(1).exponential(0.8, 60)
    lb = math.log(0.8)
    ustel = y.size * lb + y.sum() / 0.8
    assert rg.gpd_nll(np.array([0.0, lb]), y) == pytest.approx(ustel, rel=1e-12)
    for xi in (1e-6, -1e-6):
        assert rg.gpd_nll(np.array([xi, lb]), y) == pytest.approx(ustel, rel=1e-4)       # limit sürekli
    assert rg.gpd_nll(np.array([0.2, lb]), y) == pytest.approx(-np.sum(stats.genpareto.logpdf(y, 0.2, scale=0.8)),
                                                               rel=1e-12)
    assert rg.gpd_nll(np.array([-0.4, math.log(0.1)]), y) == 1e10     # destek dışı: y > β/|ξ|
    assert rg.gpd_nll(np.array([0.97, lb]), y) == 1e10                 # ξ kutu dışı (ES tanımsız bölgeye yakın)
    assert rg.gpd_nll(np.array([-0.5, lb]), y) == 1e10


def test_gpd_uydur_kenar_girdiler():
    iyi = np.random.default_rng(2).exponential(1.0, 40)
    assert rg.gpd_uydur(iyi[: rg.EVT_EN_AZ_ASIM - 1]) is None
    assert rg.gpd_uydur(np.zeros(40)) is None
    assert rg.gpd_uydur(np.append(iyi, -0.1)) is None
    assert rg.gpd_uydur(np.append(iyi, np.nan)) is None
    assert rg.gpd_uydur(iyi) is not None


# ---------------------------------------------------------------------------
# 2) EVT kuyruğu
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("xi", [0.2, 0.0])
def test_evt_kuyruk_kapali_form_elle(monkeypatch, xi):
    z = np.random.default_rng(5).standard_normal(500)
    beta = 0.6
    monkeypatch.setattr(rg, "gpd_uydur", lambda y: (xi, beta))
    k = rg.evt_kuyruk(z)
    n, kk = 500, 50
    L = np.sort(-z)[::-1]
    u = L[kk]
    assert k["u"] == u and k["k"] == kk and k["n"] == n and k["xi"] == xi and k["beta"] == beta

    def ql(a):
        r = n * a / kk
        return u - beta * math.log(r) if xi == 0.0 else u + beta / xi * (r ** (-xi) - 1)
    for a in rg.SEVIYELER:
        assert k["q"][a] == pytest.approx(-ql(a), rel=1e-12)
    assert k["es"] == pytest.approx(-(ql(rg.ES_SEVIYE) + beta - xi * u) / (1 - xi), rel=1e-12)


@pytest.mark.parametrize("dag,nu", [("normal", None), ("t", 4.0)])
def test_evt_kuyruk_bilinen_dagilimda_kuantil_ve_es(dag, nu):
    rng = np.random.default_rng(11)
    if dag == "normal":
        z = rng.standard_normal(20000)
        q_gercek = stats.norm.ppf(0.01)
        es_gercek = -stats.norm.pdf(stats.norm.ppf(0.025)) / 0.025
    else:
        s = math.sqrt((nu - 2) / nu)
        z = rng.standard_t(nu, 20000) * s
        q_gercek = stats.t.ppf(0.01, nu) * s
        ta = stats.t.ppf(0.025, nu)
        es_gercek = -((nu + ta * ta) / (nu - 1)) * stats.t.pdf(ta, nu) / 0.025 * s
    k = rg.evt_kuyruk(z)
    # ±%5: %10 eşikte GPD yaklaşımı t(4)'te ~%2 temkinli (5 tohumda %0–4,5 ötede; ampirik kuantil de ±%3 gürültülü)
    assert k["q"][0.01] == pytest.approx(q_gercek, rel=0.05)
    assert k["es"] == pytest.approx(es_gercek, rel=0.05)
    if dag == "t":
        assert 0.1 < k["xi"] < 0.45                                     # t(4): kalın kuyruk (ξ = 1/4)
    else:
        assert -0.3 < k["xi"] < 0.1                                     # Gauss: Gumbel çekim bölgesi


def test_evt_kuyruk_sirali_es_kuyrukta_ve_yetersizde_none():
    for tohum in range(5):
        k = rg.evt_kuyruk(np.random.default_rng(tohum).standard_t(5, 500))
        assert k["q"][0.01] < k["q"][0.025] < k["q"][0.05] < 0.0      # kesişme yok
        assert k["es"] < k["q"][rg.ES_SEVIYE]                            # ES VaR'ın ötesinde
    assert rg.evt_kuyruk(np.random.default_rng(0).standard_normal(190)) is None    # k = 19 < 20
    assert rg.evt_kuyruk(np.random.default_rng(0).standard_normal(500), oran=0.04) is None   # α=%5 ≥ k/n
    z = np.random.default_rng(1).standard_normal(520)
    z[:20] = np.nan
    assert rg.evt_kuyruk(z)["n"] == 500                                  # NaN atılır


@pytest.mark.parametrize("xi", [0.3, 0.0, -0.2])
def test_gpd_cek_ters_dagilim(xi):
    U = np.random.default_rng(4).random(1000)
    y = rg.gpd_cek(np.float64(1.5), np.float64(xi), np.float64(0.7), U) - 1.5
    assert np.allclose(stats.genpareto.cdf(y, xi, scale=0.7), U, atol=1e-10)


# ---------------------------------------------------------------------------
# 3) Motor
# ---------------------------------------------------------------------------
def test_evt_eklemek_tabani_degistirmez_ve_sigma2_ayni():
    r = _garch_t_sim(900, tohum=2)
    x = r * r * np.exp(np.random.default_rng(3).normal(0, 0.3, r.size)) + 1e-8
    taban = rg.kayan_tahmin(r, pencere=500, yeniden=50, modeller=("fhs", "har", "rgarch"), rv=x)["modeller"]
    hep = rg.kayan_tahmin(r, pencere=500, yeniden=50, modeller=("fhs", "har", "rgarch") + rg.EVT_MODELLER,
                          rv=x)["modeller"]
    for ad, evt in (("fhs", "fhs_evt"), ("har", "har_evt"), ("rgarch", "rgarch_evt")):
        for a in rg.SEVIYELER:
            assert np.array_equal(taban[ad]["var"][a], hep[ad]["var"][a], equal_nan=True), ad
        assert np.array_equal(taban[ad]["es"], hep[ad]["es"], equal_nan=True)
        assert np.array_equal(hep[evt]["sigma2"], hep[ad]["sigma2"], equal_nan=True)
        assert not np.array_equal(hep[evt]["var"][0.01], hep[ad]["var"][0.01], equal_nan=True)
        assert not np.array_equal(hep[evt]["es"], hep[ad]["es"], equal_nan=True)
    tek = rg.kayan_tahmin(r, pencere=500, yeniden=50, modeller=("fhs_evt",))["modeller"]
    assert set(tek) == {"fhs_evt"}
    assert np.array_equal(tek["fhs_evt"]["var"][0.01], hep["fhs_evt"]["var"][0.01], equal_nan=True)


def test_evt_var_ve_es_kapali_formdan_gelir(monkeypatch):
    """İlk blokta her gün VaR_t = −(μ + σ_t·q_z), ES_t = −(μ + σ_t·es_z); q_z/es_z o bloğun `evt_kuyruk` sonucu."""
    r = _garch_t_sim(800, tohum=9)
    kayit = []
    gercek = rg.evt_kuyruk

    def casus(z, *a, **kw):
        k = gercek(z, *a, **kw)
        kayit.append(k)
        return k
    monkeypatch.setattr(rg, "evt_kuyruk", casus)
    d = rg.kayan_tahmin(r, pencere=500, yeniden=50, modeller=("fhs_evt",))["modeller"]["fhs_evt"]
    assert len(kayit) == 6                                               # 300 örneklem-dışı gün / 50
    mu, sig, k0 = float(r[:500].mean()), np.sqrt(d["sigma2"][:50]), kayit[0]
    for a in rg.SEVIYELER:
        assert np.allclose(d["var"][a][:50], -(mu + sig * k0["q"][a]), rtol=1e-12)
    assert np.allclose(d["es"][:50], -(mu + sig * k0["es"]), rtol=1e-12)
    assert np.all(d["xi"][:50] == k0["xi"])


def test_evt_kuantili_blok_boyunca_sabit_ve_bloklar_arasi_degisir():
    r = _garch_t_sim(800, tohum=4)
    d = rg.kayan_tahmin(r, pencere=500, yeniden=50, modeller=("fhs_evt",))["modeller"]["fhs_evt"]
    xi = d["xi"]
    for b0 in range(0, 300, 50):
        assert np.all(xi[b0:b0 + 50] == xi[b0])
    assert len(set(xi[::50].tolist())) > 1
    z_ima = -(d["var"][0.01]) / np.sqrt(d["sigma2"])                    # ≈ blok içinde sabit (μ küçük)
    assert np.std(z_ima[:50]) < 0.05 * abs(np.mean(z_ima[:50]))


def test_evt_simulasyonu_kuyrugu_gpdden_ceker():
    rng0 = np.random.default_rng(6)
    k = 5
    pen = rng0.standard_normal((k, 500))
    u = np.full(k, 1.2)
    sim = {"tip": "evt", "mu": np.zeros(k), "sigma": np.ones(k), "pencere": pen, "u": u, "xi": np.full(k, 0.2),
           "beta": np.full(k, 0.5)}
    z = rg._simule_getiri(sim, 20000, np.random.default_rng(1))
    kayip = -z
    asim = kayip > 1.2
    assert abs(asim.mean() - np.mean(-pen > 1.2)) < 0.01                 # aşım olasılığı pencereden
    y = (kayip[asim] - 1.2)
    assert stats.kstest(y, "genpareto", args=(0.2, 0, 0.5)).pvalue > 0.01
    assert np.array_equal(z, rg._simule_getiri(sim, 20000, np.random.default_rng(1)))   # deterministik
    for bozuk in ({**sim, "xi": np.full(k, np.nan)}, {**sim, "u": np.ones(k - 1)}):
        assert rg._simule_getiri(bozuk, 10, np.random.default_rng(0)) is None


def test_evt_modeli_kendi_ongoru_dagilimini_tasir():
    r = _garch_t_sim(900, tohum=8)
    d = rg.kayan_tahmin(r, pencere=500, yeniden=50, modeller=("fhs", "fhs_evt"))["modeller"]
    sim = d["fhs_evt"]["sim"]
    assert sim["tip"] == "evt" and d["fhs"]["sim"]["tip"] == "ampirik"
    for a in ("u", "xi", "beta"):
        assert sim[a].shape == (sim["mu"].size,) and np.all(np.isfinite(sim[a]))
    assert np.array_equal(sim["pencere"], d["fhs"]["sim"]["pencere"])       # gövde FHS ile aynı pencereler
    assert np.all(sim["xi"] == d["fhs_evt"]["xi"][-sim["xi"].size:])


def test_kalin_kuyrukta_evt_gauss_garchtan_dogru():
    r = _garch_t_sim(2600, nu=4.0, tohum=31)
    t = rg.kayan_tahmin(r, pencere=500, yeniden=50, modeller=("garch", "fhs_evt"))
    g = r[500:]
    oran = {ad: np.mean(g < -t["modeller"][ad]["var"][0.01]) for ad in ("garch", "fhs_evt")}
    assert oran["garch"] > 0.012 and abs(oran["fhs_evt"] - 0.01) < abs(oran["garch"] - 0.01)


def test_geri_test_evt_alanlari_ve_mcs_uyeligi():
    r = _garch_t_sim(1100, tohum=23)
    s = rg.geri_test(r, pencere=500, yeniden=63, mcs_b=200)
    m = s["modeller"]["fhs_evt"]
    assert -0.45 <= m["xi_ort"] <= 0.95 and m["n_evt_basarisiz"] == 0
    assert m["z2"]["p_sim"] is not None and m["fz0"] is not None and m["var_99"]["dq"] is not None
    assert "fhs_evt" in s["mcs"]["fz0"]["p"] and "fhs_evt" in s["mcs"]["tick"]["p"]
    assert "fhs_evt" not in s["mcs"]["qlike"]["p"] and "xi_ort" not in s["modeller"]["fhs"]
    assert set(rg.EVT_MODELLER) & set(rg.MCS_MODELLER) == set()


# ---------------------------------------------------------------------------
# 4) Bağlantı
# ---------------------------------------------------------------------------
def test_uc_evt_etiketleri_ve_xi(monkeypatch):
    from fastapi.testclient import TestClient

    from nihai.web.web_dashboard import app

    class P:
        def get_bars(self, sym, interval, lb):
            c = 100 * np.exp(np.cumsum(_garch_t_sim(1150, tohum=41)))
            idx = pd.bdate_range("2021-01-04", periods=c.size)
            return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)
    monkeypatch.setattr(aq, "_provider", lambda: P())
    aq._geritest_onbellek.cache_clear()
    yan = TestClient(app).get("/api/quant/var_geritest?symbol=XYZ&pencere=500&yeniden=63")
    if yan.status_code in (401, 403):
        pytest.skip("uç token istiyor")
    d = yan.json()
    assert d["ok"], d
    m = {x["ad"]: x for x in d["modeller"]}
    assert m["fhs_evt"]["etiket"] == "GARCH-EVT" and m["fhs_evt"]["xi_ort"] is not None
    assert m["fhs"]["xi_ort"] is None and m["fhs_evt"]["n_evt_basarisiz"] == 0
    assert aq.GERITEST_ETIKET["har_evt"] == "HAR-RV (EVT)" and aq.GERITEST_ETIKET["rgarch_evt"] == "Realized GARCH (EVT)"


def test_katalog_pano_ve_sozluk():
    risk = next(x for x in aq._CATALOG if x["id"] == "risk")
    for f in ("gpd_uydur", "evt_kuyruk"):
        assert f"risk_geritest.{f}" in risk["formul"] and hasattr(rg, f)
    for ad in rg.EVT_MODELLER:
        assert f'<option value="{ad}">' in HTML
    assert "sat.xi_ort" in HTML and "sat.n_evt_basarisiz" in HTML
    from tools import pano_i18n
    assert [k for k in pano_i18n.eksikler() if any(s in k for s in ("EVT", "GPD", "ξ"))] == []
