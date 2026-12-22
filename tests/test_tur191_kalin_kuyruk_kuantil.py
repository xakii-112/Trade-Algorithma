"""test_tur191_kalin_kuyruk_kuantil.py — Student-t GARCH ailesi, CAViaR, DQ, FZ0/pinball MCS, Z2 p_sim (Tur-191).

Dört soru:
  1) **C ↔ Python aynı mı?** `nq_garch_t_parca`, `nq_caviar_yol/kayip/nm` Python referanslarıyla BİT-DENK (Nelder-Mead
     dahil: yalnız + − × ÷, karşılaştırma ve fabs). Ceza / girdi hatası yolları iki tarafta aynı.
  2) **Matematik doğru mu?** t-NLL scipy `t.logpdf` ile aynı · ν → ∞ Gauss NLL'ye yakınsar · analitik gradyan (θ ve ν)
     sonlu farkla örtüşür · t VaR/ES doğru kuantil + ES ≥ VaR · DGP'den ν geri kazanılır · CAViaR örneklem-içi ihlal
     oranı ≈ α · kesişen kuantiller yeniden sıralanır · FZ0/pinball doğru (VaR, ES)'de en küçük · DQ boyutu/gücü ·
     Z2 p_sim doğru modelde düzgün, ES düşükken küçük.
  3) **Nedensel ve deterministik mi?** Yeni modeller r[t]'yi görmeden t'yi tahmin eder; aynı girdi → aynı çıktı.
  4) **Bağlandı mı?** Uç yeni modelleri/alanları/MCS ailelerini taşır; pano tablosu/seçimi; katalog; İngilizce sözlük.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import nihai.web.api_quant as aq
from nihai import native
from nihai.ai import risk_geritest as rg

KOK = Path(__file__).resolve().parents[1]
HTML = (KOK / "nihai" / "web" / "web_dashboard.html").read_text(encoding="utf-8")
YEREL = native.durum().get("etkin", False)
yerel_gerekli = pytest.mark.skipif(not YEREL, reason="yerel çekirdek derlenmemiş (python -m tools.build_native)")


def _std_t(rng, nu, n):
    return rng.standard_t(nu, n) / math.sqrt(nu / (nu - 2.0))


def _garch_t_sim(n, w=0.02, a=0.08, b=0.9, nu=5.0, tohum=0):
    rng = np.random.default_rng(tohum)
    z = _std_t(rng, nu, n)
    s2, r = w / (1 - a - b), np.empty(n)
    for t in range(n):
        r[t] = math.sqrt(s2) * z[t]
        s2 = w + a * r[t] ** 2 + b * s2
    return r * 0.01


# ---------------------------------------------------------------------------
# 1) C ↔ Python
# ---------------------------------------------------------------------------
def test_abi_ikiye_cikti_ve_yeni_semboller_imzali():
    assert native.ABI == 2
    if YEREL:
        lib = native._al()
        for ad in ("nq_garch_t_parca", "nq_caviar_yol", "nq_caviar_kayip", "nq_caviar_nm"):
            assert getattr(lib, ad).restype is not None


@yerel_gerekli
@pytest.mark.parametrize("model,th", [("garch", [0.05, 0.08, 0.9]), ("gjr", [0.05, 0.03, 0.09, 0.88]),
                                      ("egarch", [0.01, 0.12, -0.08, 0.95])])
@pytest.mark.parametrize("tohum", range(3))
def test_t_parcalari_bit_denk(model, th, tohum):
    rng = np.random.default_rng(10 + tohum)
    e = rng.standard_t(4, 700) * rng.uniform(0.5, 2.0)
    nu = float(rng.uniform(2.3, 30.0))
    c = native.garch_t_parca(model, e, np.array(th), 1.3, native.EABS_Z, nu)
    p = native.garch_t_parca_py(model, e, np.array(th), 1.3, native.EABS_Z, nu)
    assert c[0] == p[0] and np.array_equal(c[1], p[1])


def test_t_parcalari_gecersiz_girdide_none():
    e = np.random.default_rng(1).standard_normal(50)
    th = np.array([0.05, 0.08, 0.9])
    for nu in (2.0, 1.5, float("nan"), float("inf")):
        assert native.garch_t_parca("garch", e, th, 1.0, native.EABS_Z, nu) is None
        assert native.garch_t_parca_py("garch", e, th, 1.0, native.EABS_Z, nu) is None
    assert native.garch_t_parca("garch", e, th, 0.0, native.EABS_Z, 6.0) is None
    with pytest.raises(ValueError):
        native.garch_t_parca("garch", e, np.array([0.1, 0.2]), 1.0, native.EABS_Z, 6.0)
    with pytest.raises(ValueError):
        native.garch_t_nll_grad("gjr", e, np.array([0.1, 0.1, 0.1, 0.8]), 1.0)     # ν eksik


@yerel_gerekli
@pytest.mark.parametrize("tip,x0", [("sav", [0.3, 0.85, 0.2]), ("as", [0.3, 0.8, 0.05, 0.3])])
@pytest.mark.parametrize("tohum", range(3))
def test_caviar_yol_kayip_ve_nelder_mead_bit_denk(tip, x0, tohum):
    rng = np.random.default_rng(30 + tohum)
    r = rng.standard_t(4, 600)
    r = r / r.std()
    v0 = float(-np.percentile(r, 2.5))
    x0 = np.array(x0)
    assert np.array_equal(native.caviar_yol(tip, r, x0, v0), native.caviar_yol_py(tip, r, x0, v0))
    assert native.caviar_kayip(tip, r, x0, v0, 0.025) == native.caviar_kayip_py(
        tip, [float(v) for v in r], [float(v) for v in x0], v0, 0.025)
    c = native.caviar_nm(tip, r, v0, 0.025, x0, maxfev=1500)
    p = native.caviar_nm_py(tip, r, v0, 0.025, x0, maxfev=1500)
    assert np.array_equal(c[0], p[0]) and c[1] == p[1] and c[2] == p[2]
    assert c[1] <= native.caviar_kayip(tip, r, x0, v0, 0.025)        # başlangıçtan kötü olamaz


def test_caviar_ceza_ve_girdi_hatasi():
    r = np.random.default_rng(2).standard_normal(100)
    assert native.caviar_kayip("sav", r, np.array([0.1, 1.0, 0.1]), 1.0, 0.05) == native.CAVIAR_CEZA      # |b1| ≥ 1
    assert native.caviar_kayip("sav", r, np.array([0.1, -1.2, 0.1]), 1.0, 0.05) == native.CAVIAR_CEZA
    assert native.caviar_kayip_py("sav", list(r), [0.1, 1.0, 0.1], 1.0, 0.05) == native.CAVIAR_CEZA
    assert native.caviar_kayip("sav", r, np.array([0.1, 0.5, 0.1]), 1.0, 0.0) is None                   # α ∉ (0,1)
    assert native.caviar_nm("sav", np.r_[r[:10], np.nan, r[10:]], 1.0, 0.05, np.array([0.1, 0.5, 0.1])) is None
    assert native.caviar_yol("as", np.array([0.1, np.inf]), np.array([0.1, 0.5, 0.1, 0.1]), 1.0) is None
    with pytest.raises(ValueError):
        native.caviar_nm("as", r, 1.0, 0.05, np.array([0.1, 0.5, 0.1]))


def test_caviar_yolu_olcek_esdegiskeni():
    r = np.random.default_rng(4).standard_normal(300)
    th = np.array([0.05, 0.9, 0.12])
    a = native.caviar_yol("sav", r, th, 1.5)
    b = native.caviar_yol("sav", 3.0 * r, th * np.array([3.0, 1.0, 1.0]), 4.5)
    assert np.allclose(b, 3.0 * a, rtol=1e-12)


# ---------------------------------------------------------------------------
# 2) Matematik
# ---------------------------------------------------------------------------
def test_t_nll_scipy_logpdf_ile_ayni():
    rng = np.random.default_rng(5)
    e = rng.standard_t(5, 600)
    e = e / e.std()
    th, nu = np.array([0.05, 0.08, 0.9]), 6.5
    nll, _ = native.garch_t_nll_grad("garch", e, np.append(th, nu), 1.0)
    s2 = native.garch_suz("garch", e, th, 1.0)[:-1]
    k = math.sqrt(nu / (nu - 2.0))
    lp = stats.t.logpdf(e / np.sqrt(s2) * k, nu) + math.log(k) - 0.5 * np.log(s2)
    assert nll == pytest.approx(-lp.sum(), rel=1e-12)


@pytest.mark.parametrize("model,th", [("garch", [0.05, 0.08, 0.9]), ("gjr", [0.05, 0.03, 0.09, 0.88]),
                                      ("egarch", [0.0, 0.12, -0.08, 0.95])])
def test_nu_sonsuzda_gauss_olabilirligine_yakinsar(model, th):
    e = np.random.default_rng(6).standard_t(6, 500)
    e = e / e.std()
    g = native.garch_nll_grad(model, e, np.array(th), 1.0)
    farklar = [abs(native.garch_t_nll_grad(model, e, np.append(th, nu), 1.0)[0] - g[0]) for nu in (1e3, 1e5, 1e7)]
    assert farklar[0] > farklar[1] > farklar[2] and farklar[2] < 1e-3
    tg = native.garch_t_nll_grad(model, e, np.append(th, 1e7), 1.0)[1][:-1]
    assert np.allclose(tg, g[1], rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("model,th", [("garch", [0.05, 0.08, 0.9, 6.0]), ("gjr", [0.05, 0.03, 0.09, 0.88, 5.0]),
                                      ("egarch", [0.01, 0.12, -0.08, 0.95, 8.0])])
def test_t_analitik_gradyan_sonlu_farkla_ortusur(model, th):
    e = np.random.default_rng(3).standard_t(5, 700)
    e = e / e.std()
    x = np.array(th)
    _, g = native.garch_t_nll_grad(model, e, x, 1.0)
    fd = np.zeros_like(x)
    for j in range(x.size):
        h = 1e-6 * max(1.0, abs(x[j]))
        a, b = x.copy(), x.copy()
        a[j] += h
        b[j] -= h
        fd[j] = (native.garch_t_nll_grad(model, e, a, 1.0)[0] - native.garch_t_nll_grad(model, e, b, 1.0)[0]) / (2 * h)
    assert np.allclose(g, fd, rtol=1e-5, atol=1e-5)


def test_t_var_es_dogru_kuantil_ve_gauss_limiti():
    mu, sg = np.array([0.001, -0.002]), np.array([0.01, 0.03])
    for nu in (3.5, 6.0, 30.0):
        for a in (0.01, 0.025, 0.05):
            v, es = rg._t_var_es(mu, sg, np.full(2, nu), a)
            k = math.sqrt(nu / (nu - 2.0))
            # P(μ + σ z < −VaR) = a, z ~ birim varyanslı t
            assert np.allclose(stats.t.cdf((-v - mu) / sg * k, nu), a, rtol=1e-10)
            assert np.all(es > v)
            ses = -(mu + sg * stats.t.expect(lambda x: x, args=(nu,), ub=stats.t.ppf(a, nu), conditional=True) / k)
            assert np.allclose(es, ses, rtol=1e-6)
    vg, eg = rg._gauss_var_es(mu, sg, 0.01)
    vt, et = rg._t_var_es(mu, sg, np.full(2, 1e7), 0.01)
    assert np.allclose(vt, vg, rtol=1e-5) and np.allclose(et, eg, rtol=1e-5)


def test_garch_t_dgp_den_nu_geri_kazanilir():
    r = _garch_t_sim(3000, nu=5.0, tohum=11)
    eb = (r - r.mean()) / r.std()
    fit = rg.hizli_uydur("garch_t", eb)
    assert fit is not None and 3.8 < fit["theta"][-1] < 7.5
    gauss = rg.hizli_uydur("garch", eb)
    # iç içe model: t olabilirliği Gauss'tan KÖTÜ olamaz (ν → ∞ Gauss'u içerir); kalın kuyrukta belirgin iyi
    assert fit["nll"] < gauss["nll"] - 20


def test_caviar_orneklem_ici_ihlal_orani_alfaya_yakin():
    rng = np.random.default_rng(8)
    r = rng.standard_t(4, 1500)
    r = r / r.std()
    for tip in ("sav", "as"):
        for a in (0.025, 0.05):
            v0 = float(-np.percentile(r, a * 100))
            fit = rg.caviar_uydur(tip, r, a, v0)
            v = native.caviar_yol(tip, r, fit["theta"], v0)[:-1]
            assert abs(np.mean(r < -v) - a) <= 0.004, (tip, a)


def test_caviar_kesisme_yeniden_siralanir_ve_sayilir():
    r = _garch_t_sim(1100, nu=4.0, tohum=21)
    t = rg.kayan_tahmin(r, pencere=500, yeniden=50, modeller=rg.CAVIAR_MODELLER)
    for ad in rg.CAVIAR_MODELLER:
        d = t["modeller"][ad]
        v1, v2, v5 = d["var"][0.01], d["var"][0.025], d["var"][0.05]
        ok = np.isfinite(v1) & np.isfinite(v2) & np.isfinite(v5)
        assert ok.sum() > 500 and np.all(v1[ok] >= v2[ok]) and np.all(v2[ok] >= v5[ok])
        assert isinstance(d["n_kesisme"], int) and d["n_kesisme"] >= 0
        assert d["es"] is None and d["pencere"] == "genisleyen"


def test_kuantil_yeniden_siralama_elle():
    var = {0.01: np.array([3.0, 2.0, 3.0, np.nan, 1.0, 6.0, 9.0]),
           0.025: np.array([2.0, 2.5, 3.0, 1.0, 1.0, 5.0, 8.0]),
           0.05: np.array([1.0, 1.0, 4.0, 0.5, 1.0, 4.0, 7.0])}
    n = rg.kuantil_yeniden_sirala(var)
    # gün 0 · 5 · 6 sıralı · gün 1 kesişiyor (2,0 < 2,5) · gün 2 kesişiyor (3,0 < 4,0) · gün 3 NaN (dokunulmaz) ·
    # gün 4 eşit (kesişme yok). Ters yönlü sayaç burada 4 verir (sıralı günleri sayar) — iddia ayırt edicidir.
    assert n == 2
    assert np.array_equal(var[0.01][5:], [6.0, 9.0]) and np.array_equal(var[0.05][5:], [4.0, 7.0])
    assert np.array_equal(var[0.01][[0, 1, 2, 4]], [3.0, 2.5, 4.0, 1.0])
    assert np.array_equal(var[0.025][[0, 1, 2, 4]], [2.0, 2.0, 3.0, 1.0])
    assert np.array_equal(var[0.05][[0, 1, 2, 4]], [1.0, 1.0, 3.0, 1.0])
    assert np.isnan(var[0.01][3]) and var[0.025][3] == 1.0 and var[0.05][3] == 0.5


def test_dq_kapali_form_boyut_ve_guc():
    rng = np.random.default_rng(9)
    a = 0.05
    r = rng.standard_normal(1500)
    v = np.full(r.size, -stats.norm.ppf(a)) * (1 + 0.3 * rng.random(r.size))   # değişken ama doğru-ölçekli VaR
    dq = rg.dq_testi(r, v, a)
    hit = (r < -v).astype(float) - a
    L = rg.DQ_GECIKME
    X = np.column_stack([np.ones(r.size - L)] + [hit[L - 1 - j: r.size - 1 - j] for j in range(L)] + [v[L:]])
    y = hit[L:]
    beklenen = float(y @ X @ np.linalg.inv(X.T @ X) @ X.T @ y) / (a * (1 - a))
    assert dq["dq"] == pytest.approx(beklenen, rel=1e-9) and dq["df"] == 6
    # BOYUT: doğru model (sabit gerçek kuantil, iid) 200 tekrarda %5'te ~%5 reddedilir
    red = 0
    for k in range(200):
        rr = np.random.default_rng(1000 + k).standard_normal(800)
        red += rg.dq_testi(rr, np.full(800, -stats.norm.ppf(a)), a)["p_deger"] < 0.05
    assert red / 200 < 0.12
    # GÜÇ: oynaklık rejimi varken sabit VaR → ihlaller kümelenir → reddedilir
    sg = np.repeat([0.5, 2.0], 400)
    assert rg.dq_testi(sg * rng.standard_normal(800), np.full(800, -stats.norm.ppf(a)), a)["p_deger"] < 1e-6


def test_fz0_ve_pinball_dogru_cevapta_en_kucuk():
    rng = np.random.default_rng(12)
    y = rng.standard_normal(200_000)
    a = 0.025
    v, es = -stats.norm.ppf(a), stats.norm.pdf(stats.norm.ppf(a)) / a
    dogru = np.mean(rg.fz0_kayip(y, np.full(y.size, v), np.full(y.size, es), a))
    for kv, ke in ((0.9, 1.0), (1.1, 1.0), (1.0, 0.9), (1.0, 1.1), (0.9, 0.9), (1.1, 1.1)):
        assert np.mean(rg.fz0_kayip(y, np.full(y.size, kv * v), np.full(y.size, ke * es), a)) > dogru
    q1 = -stats.norm.ppf(0.01)
    dogru_t = np.mean(rg.tick_kayip(y, np.full(y.size, q1), 0.01))
    for k in (0.9, 1.1):
        assert np.mean(rg.tick_kayip(y, np.full(y.size, k * q1), 0.01)) > dogru_t
    assert np.all(np.isnan(rg.fz0_kayip(y[:5], np.ones(5), np.zeros(5), a)))          # ES ≤ 0 → ölçülemedi


def test_z2_simulasyonlu_p_dogru_modelde_buyuk_es_dusukken_kucuk():
    rng = np.random.default_rng(13)
    k = 250
    sg = np.exp(rng.normal(-4.5, 0.3, k))
    a = rg.ES_SEVIYE
    ps = []
    for t in range(30):
        r = sg * np.random.default_rng(500 + t).standard_normal(k)
        v, es = rg._gauss_var_es(np.zeros(k), sg, a)
        ps.append(rg.z2_simule(r, v, es, {"tip": "normal", "mu": np.zeros(k), "sigma": sg}, a, m=1000)["p_sim"])
    assert 0.3 < np.mean(ps) < 0.7 and np.mean(np.array(ps) < 0.05) < 0.2
    r = 1.6 * sg * rng.standard_normal(k)                                        # gerçek σ %60 büyük
    v, es = rg._gauss_var_es(np.zeros(k), sg, a)
    z = rg.z2_simule(r, v, es, {"tip": "normal", "mu": np.zeros(k), "sigma": sg}, a, m=2000)
    assert z["p_sim"] < 0.01 and z["z2"] < z["z2_sim_q05"]
    z2 = rg.z2_simule(r, v, es, {"tip": "normal", "mu": np.zeros(k), "sigma": sg}, a, m=2000)
    assert z2 == z                                                              # deterministik


def test_simule_getiri_turleri():
    rng = np.random.default_rng(14)
    k = 40
    t = rg._simule_getiri({"tip": "t", "mu": np.zeros(k), "sigma": np.full(k, 2.0), "nu": np.full(k, 5.0)}, 20000, rng)
    assert t.shape == (20000, k) and abs(t.std() - 2.0) < 0.05
    pen = np.arange(k * 7, dtype=float).reshape(k, 7)
    x = rg._simule_getiri({"tip": "ampirik", "mu": np.ones(k), "sigma": np.full(k, 2.0), "pencere": pen}, 50, rng)
    assert np.all([np.isin((x[:, j] - 1.0) / 2.0, pen[j]).all() for j in range(k)])
    # çekiliş pencerenin TAMAMINI tarar (yalnız ilk eleman değil): 50 çekilişte 7 değerin hepsi görülür
    assert all(len(np.unique(x[:, j])) == pen.shape[1] for j in range(k))
    assert rg._simule_getiri({"tip": "t", "mu": np.zeros(k), "sigma": np.ones(k), "nu": np.full(k, 2.0)}, 10, rng) is None
    assert rg._simule_getiri({"tip": "bilinmez", "mu": np.zeros(k), "sigma": np.ones(k)}, 10, rng) is None


# ---------------------------------------------------------------------------
# 3) Nedensellik, determinizm, kalın kuyruk kazancı
# ---------------------------------------------------------------------------
def test_yeni_modeller_nedensel():
    r = _garch_t_sim(900, tohum=1)
    mod = rg.T_MODELLER + rg.CAVIAR_MODELLER
    a = rg.kayan_tahmin(r, pencere=500, yeniden=50, modeller=mod)
    t = 700
    r2 = r.copy()
    r2[t] = -abs(r[t]) * 40.0 - 0.1
    b = rg.kayan_tahmin(r2, pencere=500, yeniden=50, modeller=mod)
    i = t - 500
    for ad in mod:
        va, vb = a["modeller"][ad]["var"][0.01], b["modeller"][ad]["var"][0.01]
        assert np.array_equal(va[: i + 1], vb[: i + 1]), f"{ad}: t gününün tahmini r[t]'yi görüyor"
        assert not np.array_equal(va[i + 1:], vb[i + 1:]), ad


def test_geri_test_deterministik_ve_yeni_alanlar():
    r = _garch_t_sim(1100, nu=4.5, tohum=23)
    s1 = rg.geri_test(r, pencere=500, yeniden=63, mcs_b=200)
    s2 = rg.geri_test(r, pencere=500, yeniden=63, mcs_b=200)
    assert s1["modeller"] == s2["modeller"] and s1["mcs"] == s2["mcs"]
    m = s1["modeller"]
    assert set(m) == set(rg.MODELLER)
    for ad in rg.T_MODELLER:
        assert 2.1 <= m[ad]["nu_ort"] <= 100 and m[ad]["z2"]["p_sim"] is not None and m[ad]["fz0"] is not None
    for ad in rg.CAVIAR_MODELLER:
        assert m[ad]["z2"] is None and m[ad]["fz0"] is None and m[ad]["tick"] is not None
        assert m[ad]["var_99"]["dq"] is not None
    assert set(s1["mcs"]) == {"qlike", "mse", "fz0", "tick"}
    assert "fhs" in s1["mcs"]["fz0"]["p"] and "fhs" not in s1["mcs"]["qlike"]["p"]
    assert set(s1["mcs"]["tick"]["p"]) == set(rg.MODELLER)
    assert not set(rg.CAVIAR_MODELLER) & set(s1["mcs"]["fz0"]["p"])


def test_kalin_kuyrukta_t_modeli_gaussdan_dogru():
    """Student-t(ν=4) yenilikli GARCH verisinde %99 VaR: t modeli ihlal oranını %1'e Gauss'tan yaklaştırır."""
    r = _garch_t_sim(2600, nu=4.0, tohum=31)
    t = rg.kayan_tahmin(r, pencere=500, yeniden=50, modeller=("garch", "garch_t"))
    g = r[500:]
    oran = {ad: np.mean(g < -t["modeller"][ad]["var"][0.01]) for ad in ("garch", "garch_t")}
    assert abs(oran["garch_t"] - 0.01) < abs(oran["garch"] - 0.01)
    assert oran["garch"] > 0.012


# ---------------------------------------------------------------------------
# 4) Bağlantı
# ---------------------------------------------------------------------------
def _bar_df(n=1150, tohum=41):
    r = _garch_t_sim(n, nu=5.0, tohum=tohum)
    c = 100 * np.exp(np.cumsum(r))
    idx = pd.bdate_range("2021-01-04", periods=n)
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)


def test_uc_yeni_modelleri_ve_alanlari_tasir(monkeypatch):
    from fastapi.testclient import TestClient

    from nihai.web.web_dashboard import app

    class P:
        def get_bars(self, sym, interval, lb):
            return _bar_df()
    monkeypatch.setattr(aq, "_provider", lambda: P())
    aq._geritest_onbellek.cache_clear()
    c = TestClient(app)
    r = c.get("/api/quant/var_geritest?symbol=XYZ&pencere=500&yeniden=63")
    if r.status_code in (401, 403):
        pytest.skip("uç token istiyor (Tur-132 kimliksiz GET koruması)")
    d = r.json()
    assert d["ok"], d
    m = {x["ad"]: x for x in d["modeller"]}
    assert set(m) == set(rg.MODELLER) and m["garch_t"]["etiket"] == "GARCH(1,1)-t"
    assert m["caviar_as"]["pencere_turu"] == "genisleyen" and m["garch"]["pencere_turu"] == "kayan"
    assert m["caviar_sav"]["z2"] is None and m["caviar_sav"]["mcs_fz0_p"] is None
    assert m["caviar_sav"]["mcs_tick_p"] is not None and isinstance(m["caviar_sav"]["n_kesisme"], int)
    assert m["garch_t"]["nu_ort"] is not None and m["garch_t"]["z2"]["p_sim"] is not None
    assert m["fhs"]["var_99"]["p_dq"] is not None and m["fhs"]["var_99"]["dq_df"] == 6
    assert set(d["mcs"]) == {"qlike", "mse", "fz0", "tick"} and d["mcs"]["tick"]["kume"]
    assert set(d["seri"]["var99"]) == set(rg.MODELLER)


def test_katalog_yeni_formulleri_aniyor():
    risk = next(x for x in aq._CATALOG if x["id"] == "risk")
    for f in ("dq_testi", "fz0_kayip", "tick_kayip", "z2_simule", "caviar_uydur"):
        assert f"risk_geritest.{f}" in risk["formul"] and hasattr(rg, f)


def test_pano_tablosu_ve_secimi():
    for ad in rg.T_MODELLER + rg.CAVIAR_MODELLER:
        assert f'<option value="{ad}">' in HTML
    for b in ("<th>DQ p</th>", "<th>FZ0</th>", "ES Z2 · simülasyonlu p", "MCS p (QLIKE · FZ0 · pinball)"):
        assert b in HTML
    for alan in ("m.mcs_fz0_p", "m.mcs_tick_p", "v.p_dq", "z.p_sim", "sat.n_kesisme", "sat.pencere_turu", "d.mcs.fz0"):
        assert alan in HTML, alan


def test_ingilizce_sozlukte_tur191_eksigi_yok():
    from tools import pano_i18n
    eksik = [k for k in pano_i18n.eksikler() if any(s in k for s in ("Student", "CAViaR", "DQ", "FZ0", "Pinball",
                                                                     "simülasyonlu", "kesişiyordu", "ν"))]
    assert eksik == []
