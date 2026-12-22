"""Tur-120 P18 — yeni öğretmenle damıtmanın veri kurucusu: öğrenci girdisinin ön-kayıtlı dönüşümleri, Platt düzeltmesi,
çok gruplu arındırmalı OOF, öğretmen dosyasının eğiticiyle uyumu ve KURAL-P18."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import tur117_colab as C
from research import tur120_agac2 as M
from research import tur120_agac_taban as AT
from research import tur120_p18 as P


def _cerceve(n: int = 40, tohum: int = 0) -> pd.DataFrame:
    r = np.random.default_rng(tohum)
    d = pd.DataFrame(r.normal(size=(n, len(P.OZL26))).astype(np.float32), columns=P.OZL26)
    for c in ("rv_dun", "rv5g", "rv_bugun", "iv_dun", "iv_hv", "vix_dun"):
        d[c] = np.abs(d[c]) + np.float32(0.05)
    d["rv12_dun_oran"] = np.float32(1.5)
    d["kazanc_gun"] = np.float32(12)
    d["fomc_dk"] = np.float32(85)
    return d


def test_ozl26_sirasi_ve_sabitler():
    assert P.OZL26 == M.OZGUN15 + M.YENI_OZELLIKLER and len(P.OZL26) == 26
    assert P.RV_ORAN_TAVAN == 10.0 and P.IV_YOK == 0.0 and P.FOMC_YOK == 300.0
    assert P.FOMC_YOK > 205 and P.K_KAT == 5 and P.PURGE_GUN == 7 and P.DOGRULAMA == 0.1


def test_ozgun15_degismez_ve_float32():
    d = _cerceve()
    X = P.ogrenci_girdisi(d)
    assert X.dtype == np.float32 and X.shape == (len(d), 26)
    assert np.array_equal(X[:, :15], d[M.OZGUN15].to_numpy(np.float32))
    assert np.array_equal(X[:, P.OZL26.index("vix_dun")], d["vix_dun"].to_numpy(np.float32))


def test_rv5g_eksigi_ayni_satirin_rv_dun_u():
    d = _cerceve()
    d.loc[[3, 7], "rv5g"] = np.nan
    X = P.ogrenci_girdisi(d)
    j = P.OZL26.index("rv5g")
    assert np.allclose(X[[3, 7], j], d.loc[[3, 7], "rv_dun"].to_numpy())
    assert np.array_equal(X[0, j], np.float32(d.loc[0, "rv5g"]))


def test_rv12_dun_oran_kirpilir():
    d = _cerceve()
    d.loc[0, "rv12_dun_oran"] = 2.4e10
    d.loc[1, "rv12_dun_oran"] = 7.0
    d.loc[2, "rv12_dun_oran"] = -1.0
    d.loc[3, "rv12_dun_oran"] = 10.0
    X = P.ogrenci_girdisi(d)
    j = P.OZL26.index("rv12_dun_oran")
    assert X[0, j] == 10.0 and X[1, j] == 7.0 and X[2, j] == 0.0 and X[3, j] == 10.0


def test_iv_kazanc_fomc_eksikleri_ve_gercek_degerler():
    d = _cerceve()
    d.loc[[1, 2], ["iv_dun", "iv_hv"]] = np.nan
    d.loc[4, "kazanc_gun"] = np.nan
    d.loc[5, "fomc_dk"] = np.nan
    d.loc[6, "fomc_dk"] = -60.0
    d.loc[7, "fomc_dk"] = 205.0
    X = P.ogrenci_girdisi(d)
    c = {k: P.OZL26.index(k) for k in ("iv_dun", "iv_hv", "kazanc_gun", "fomc_dk")}
    assert (X[[1, 2], c["iv_dun"]] == 0).all() and (X[[1, 2], c["iv_hv"]] == 0).all()
    assert X[0, c["iv_dun"]] == np.float32(d.loc[0, "iv_dun"])
    assert X[4, c["kazanc_gun"]] == 60.0 and X[0, c["kazanc_gun"]] == 12.0
    assert X[5, c["fomc_dk"]] == 300.0 and X[6, c["fomc_dk"]] == -60.0 and X[7, c["fomc_dk"]] == 205.0


def test_kalan_eksik_deger_durur_ve_girdi_bozulmaz():
    d = _cerceve()
    d.loc[[2, 3], ["iv_dun", "rv5g"]] = np.nan
    kopya = d.copy()
    P.ogrenci_girdisi(d)
    pd.testing.assert_frame_equal(d, kopya)
    d.loc[0, "vix_dun"] = np.nan
    with pytest.raises(ValueError, match="vix_dun"):
        P.ogrenci_girdisi(d)
    d2 = _cerceve()
    d2.loc[0, "r1"] = np.inf
    with pytest.raises(ValueError, match="r1"):
        P.ogrenci_girdisi(d2)


def test_platt_bilinen_a_b_yi_bulur():
    r = np.random.default_rng(1)
    m = r.normal(0, 2, 200_000)
    y = (r.random(len(m)) < 1 / (1 + np.exp(-(0.7 * m - 0.3)))).astype(float)
    a, b = P.platt_fit(m, y)
    assert abs(a - 0.7) < 0.02 and abs(b + 0.3) < 0.02
    m2 = r.normal(0, 1.5, 200_000)
    y2 = (r.random(len(m2)) < 1 / (1 + np.exp(-m2))).astype(float)
    a2, b2 = P.platt_fit(m2, y2)
    assert abs(a2 - 1) < 0.03 and abs(b2) < 0.03
    assert np.allclose(P.platt_uygula(np.array([0.0, 2.0]), 0.5, -1.0), [-1.0, 0.0])


def test_platt_log_olabilirligi_en_buyukler():
    r = np.random.default_rng(2)
    m = r.normal(0, 1, 5000)
    y = (r.random(5000) < 1 / (1 + np.exp(-(1.4 * m + 0.5)))).astype(float)
    a, b = P.platt_fit(m, y)

    def ll(a_: float, b_: float) -> float:
        p = 1 / (1 + np.exp(-(a_ * m + b_)))
        return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))

    eniyi = ll(a, b)
    for da, db in ((0.01, 0), (-0.01, 0), (0, 0.01), (0, -0.01)):
        assert ll(a + da, b + db) < eniyi


def _zaman(n: int) -> np.ndarray:
    return np.datetime64("2020-01-01T15:00") + np.arange(n) * np.timedelta64(1, "D")


def test_blok_pencereleri_kapsar_ve_arindirir():
    zt = _zaman(100)
    pen = P.blok_pencereleri(zt, 5, 7)
    assert len(pen) == 5
    assert np.array_equal(np.concatenate([b for b, _, _ in pen]), np.arange(100))
    b, t0, t1 = pen[2]
    assert t0 == zt[b].min() - np.timedelta64(7, "D") and t1 == zt[b].max() + np.timedelta64(7, "D")


def test_oof_coklu_her_hedefe_tek_marj_ve_blok_penceresi():
    zt = _zaman(100)
    hedef = np.array([1, 5, 30, 31, 55, 99])
    cagri = []

    def et(t0, t1, hp):
        cagri.append((t0, t1, hp.copy()))
        return hp.astype(float) * 10

    m, ayr = P.oof_coklu(zt, hedef, 5, 7, et)
    assert np.array_equal(m, hedef * 10.0)
    assert sum(a["n_hedef"] for a in ayr) == len(hedef)
    pen = P.blok_pencereleri(zt, 5, 7)
    for t0, t1, hp in cagri:
        j = [i for i, (b, a0, a1) in enumerate(pen) if a0 == t0 and a1 == t1]
        assert len(j) == 1 and np.isin(hp, pen[j[0]][0]).all()


def test_oof_coklu_hatalari():
    zt = _zaman(50)
    with pytest.raises(ValueError):
        P.oof_coklu(zt, np.array([0, 50]), 5, 7, lambda t0, t1, hp: np.zeros(len(hp)))
    with pytest.raises(AssertionError):
        P.oof_coklu(zt, np.array([0, 10]), 5, 7, lambda t0, t1, hp: np.full(len(hp), np.nan))


def test_oof_egit_tahmin_pencereyi_iki_gruptan_da_cikarir():
    zt_h, zt_d = _zaman(60), _zaman(60)[::2]
    gorulen = {}

    def egit(mh, md):
        gorulen["h"], gorulen["d"] = mh, md
        return "model"

    def tahmin(m, hp):
        assert m == "model"
        return np.zeros(len(hp))

    f = P.oof_egit_tahmin(zt_h, zt_d, egit, tahmin)
    t0, t1 = zt_h[10], zt_h[20]
    f(t0, t1, np.array([15]))
    assert not gorulen["h"][10:21].any() and gorulen["h"][:10].all() and gorulen["h"][21:].all()
    icerde = (zt_d >= t0) & (zt_d <= t1)
    assert icerde.any() and not gorulen["d"][icerde].any() and gorulen["d"][~icerde].all()


def test_oof_diger_grup_sizintisini_engeller():
    """Aynı anın etiketini taşıyan diğer grup arındırılmazsa OOF tahmini şişer; arındırılınca şans düzeyinde kalır."""
    from sklearn.neighbors import KNeighborsClassifier

    r = np.random.default_rng(3)
    n = 400
    zt = _zaman(n)
    y = (r.random(n) < 0.5).astype(float)
    t_gun = (zt - zt[0]).astype("timedelta64[D]").astype(float)

    def kos(arindir: bool) -> float:
        def egit(mh, md):
            md = md if arindir else np.ones_like(md)
            X = np.concatenate([t_gun[mh], t_gun[md]])[:, None]
            return KNeighborsClassifier(1).fit(X, np.concatenate([y[mh], y[md]]))

        def tahmin(m, hp):
            return m.predict(t_gun[hp][:, None]).astype(float)

        p, _ = P.oof_coklu(zt, np.arange(n), 5, 7, P.oof_egit_tahmin(zt, zt, egit, tahmin))
        return float(np.mean(p == y))

    assert kos(False) > 0.95
    assert 0.35 < kos(True) < 0.65


@pytest.mark.parametrize("fark, alt, beklenen", [
    (0.003, 0.0001, "DAHA_IYI"), (0.003, 0.0, "BELIRSIZ"), (0.0029, 0.001, "ESIT"),
    (-0.0029, -0.01, "ESIT"), (-0.003, -0.01, "GERIDE"), (float("nan"), 0.0, "OLCULEMEDI"), (0.05, 0.04, "DAHA_IYI")])
def test_p18_hukmu_dallari(fark, alt, beklenen):
    assert P.p18_hukmu(fark, alt) == beklenen


def test_p18_hukmu_esik_parametresi():
    assert P.p18_hukmu(0.004, 0.001, esik=0.005) == "ESIT"
    assert P.p18_hukmu(0.006, 0.001, esik=0.005) == "DAHA_IYI"


def _veri_dosyasi(tmp_path, n=200, n_eg=150, f=26):
    r = np.random.default_rng(4)
    X = r.normal(size=(n, f)).astype(np.float32)
    y = (r.random(n) < 0.4).astype(float)
    yol = tmp_path / "veri.npz"
    np.savez_compressed(yol, X=X, y=y, names=np.array(P.OZL26[:f]), purge=np.array(0), n_egitim=np.array(n_eg))
    return yol, X, y


def test_platt_dilimi_ogrencinin_egitim_dilimiyle_ayni(tmp_path):
    yol, X, _ = _veri_dosyasi(tmp_path)
    v = C.veri_yukle(str(yol), dogrulama=P.DOGRULAMA)
    assert len(v["Xtr"]) == P.egitim_satiri(150) == 135
    assert P.egitim_satiri(115_200) == 103_680


def test_ogretmen_dosyasi_egiticiyle_uyumlu(tmp_path):
    yol, X, _ = _veri_dosyasi(tmp_path)
    v = C.veri_yukle(str(yol), dogrulama=P.DOGRULAMA)
    marj = np.linspace(-2, 2, len(X))
    ogr = tmp_path / "ogr.npz"
    np.savez(ogr, veri=marj, ek_D=np.zeros(3), veri_ozet_x=AT.ozet_x(X), ek_D_ozet_x="x")
    m = C.taban_marj_yukle(str(ogr), v, None)
    n_tr = len(v["Xtr"])
    assert np.array_equal(m["tr"], marj[:n_tr]) and np.array_equal(m["te"], marj[150:])
    yanlis = tmp_path / "ogr2.npz"
    np.savez(yanlis, veri=marj, veri_ozet_x=AT.ozet_x(X[:, :15]))
    with pytest.raises(ValueError):
        C.taban_marj_yukle(str(yanlis), v, None)


def test_ek_test_26_sutun_adlari_eslesmeli(tmp_path):
    yol, X, y = _veri_dosyasi(tmp_path)
    v = C.veri_yukle(str(yol), dogrulama=P.DOGRULAMA)
    ek = tmp_path / "d.npz"
    np.savez_compressed(ek, X=X[:20], y=y[:20], names=np.array(P.OZL26), purge=np.array(0))
    assert C.ek_test_yukle(str(ek), v["mu"], v["sd"], v["names"])["n"] == 20
    ek15 = tmp_path / "d15.npz"
    np.savez_compressed(ek15, X=X[:20, :15], y=y[:20], names=np.array(M.OZGUN15), purge=np.array(0))
    with pytest.raises(ValueError):
        C.ek_test_yukle(str(ek15), v["mu"], v["sd"], v["names"])


def _kiyas(fark: float, alt: float, ek: bool = True) -> dict:
    k = {"n": 20000, "taban_test": 0.3329,
         "kollar": {"TD18": {"auc": 0.80}, "TD18b": {"auc": 0.78}, "T0": {"auc": 0.7845}, "LR": {"auc": 0.76}},
         "ciftler": {"TD18-T0": {"fark": 0.0155, "alt": 0.01, "ust": 0.02}}}
    if ek:
        k["ciftler"]["TD18-TD18b"] = {"fark": fark, "alt": alt, "ust": fark + 0.004, "se": 0.001}
    return k


def test_hukum_kural_p18_ve_af():
    r = P.hukum(_kiyas(0.02, 0.016))
    assert r["kural_p18"]["hukum"] == "DAHA_IYI" and r["kural_p18"]["fark"] == 0.02
    assert r["auc"]["TD18b"] == 0.78 and "TD18-T0" in r["af"] and "TD18-TD18b" not in r["af"]
    assert P.hukum(_kiyas(0.001, -0.001))["kural_p18"]["hukum"] == "ESIT"
    assert P.hukum(_kiyas(-0.004, -0.007))["kural_p18"]["hukum"] == "GERIDE"
    assert P.hukum(_kiyas(0.004, -0.0001))["kural_p18"]["hukum"] == "BELIRSIZ"


def test_hukum_eksik_kol_olculemedi():
    r = P.hukum(_kiyas(0.0, 0.0, ek=False))
    assert r["kural_p18"]["hukum"] == "OLCULEMEDI"
    assert P.hukum({})["kural_p18"]["hukum"] == "OLCULEMEDI"
