"""Tur-120 P18a: `research.tur120_agac2` saf/nedensel işlevleri, hüküm kuralları, panel kurucusu ve kol tablosu.

Ağ, ~/nihai_hist ve data/ KULLANILMAZ: sentetik bellek-içi veri + tmp_path. Kilitlenenler: (1) özellikler NEDENSEL
(t sonrası fiyat değişince t'deki değer değişmez), (2) gün-içi rv gecenin sıçramasını içermez, (3) önceki-gün değeri
KESİNLİKLE önceki günden gelir, (4) bilanço tepki günü 09:30 ET kuralı + DST, (5) FOMC dakikası bar SONUNDAN ölçülür,
(6) hüküm dalları ve eşik sınırları, (7) özgün 15 özellik tur118 ile BİREBİR, (8) kol tablosu.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from research import tur118_hesap as H
from research import tur120_agac2 as M

# --------------------------------------------------------------------------- sentetik veri


def _bar_cercevesi(n_gun: int = 9, tohum: int = 0, baslangic: str = "2026-03-02") -> pd.DataFrame:
    """78 barlık 5 dk günler (09:30 → 15:55, tz'siz), `gun` kolonlu; gece sıçramaları VAR."""
    rng = np.random.default_rng(tohum)
    gunler = pd.bdate_range(baslangic, periods=n_gun)
    idx = np.concatenate([(g + pd.Timedelta(hours=9, minutes=30) + pd.to_timedelta(np.arange(78) * 5, unit="min"))
                          .to_numpy() for g in gunler])
    idx = pd.DatetimeIndex(idx)
    n = len(idx)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    o = c * np.exp(rng.normal(0, 0.001, n))
    h = np.maximum(o, c) * 1.001
    lo = np.minimum(o, c) * 0.999
    v = rng.integers(1000, 5000, n).astype(float)
    b = pd.DataFrame({"o": o, "h": h, "l": lo, "c": c, "v": v}, index=idx)
    b["gun"] = b.index.normalize()
    return b


def _gun_rv(b: pd.DataFrame) -> pd.Series:
    """Bağımsız hesap: günün ilk barı log(c/o), diğerleri log(c_t/c_{t-1}); karelerin toplamının karekökü."""
    sonuc = {}
    for g, d in b.groupby("gun"):
        c = d["c"].to_numpy()
        r = np.empty(len(d))
        r[0] = math.log(c[0] / d["o"].iloc[0])
        r[1:] = np.log(c[1:] / c[:-1])
        sonuc[g] = math.sqrt(float(np.sum(r ** 2)))
    return pd.Series(sonuc)


def _rv12(b: pd.DataFrame) -> pd.Series:
    return pd.Series(np.random.default_rng(5).uniform(0.001, 0.01, len(b)), index=b.index)


# --------------------------------------------------------------------------- 1) gun_ozellikleri
def test_gun_ozellikleri_nedensel_gelecek_fiyat_degisince_degismez():
    b = _bar_cercevesi()
    rv12 = _rv12(b)
    ref = M.gun_ozellikleri(b, rv12)
    t = 6 * 78 + 40                      # 7. günün 41. barı
    b2 = b.copy()
    rng = np.random.default_rng(99)
    carpan = np.exp(rng.normal(0, 0.05, len(b) - t - 1))
    for k in ("o", "h", "l", "c"):
        b2.iloc[t + 1:, b2.columns.get_loc(k)] = b[k].to_numpy()[t + 1:] * carpan
    yeni = M.gun_ozellikleri(b2, rv12)
    kolonlar = ["rv_dun", "rv5g", "gece", "rv_bugun"]
    # t'deki ve öncesindeki bütün satırlar aynı; (gelecek bozuldu mu diye) sonrası gerçekten farklı
    pd.testing.assert_frame_equal(ref.iloc[: t + 1][kolonlar], yeni.iloc[: t + 1][kolonlar], check_exact=True)
    assert not np.allclose(ref["rv_bugun"].to_numpy()[t + 1:], yeni["rv_bugun"].to_numpy()[t + 1:])


def test_rv_dun_onceki_gunun_gun_ici_rv_si_gece_haric():
    b = _bar_cercevesi()
    g = M.gun_ozellikleri(b, _rv12(b))
    gun_rv = _gun_rv(b)
    gunler = list(gun_rv.index)
    for i, gun in enumerate(gunler):
        deger = g.loc[b["gun"] == gun, "rv_dun"].to_numpy()
        if i == 0:
            assert np.isnan(deger).all()
        else:
            assert np.allclose(deger, gun_rv.iloc[i - 1], rtol=1e-12)
    # gece sıçraması katılsaydı fark ederdi: ilk bar getirisi log(c/o)'dur, log(c/önceki kapanış) DEĞİL
    ilk = b.groupby("gun").head(1)
    assert (np.log(ilk["c"] / ilk["o"]) != np.log(b["c"] / b["c"].shift(1)).loc[ilk.index]).iloc[1:].all()


def test_gece_ilk_acilis_bolu_onceki_kapanis():
    b = _bar_cercevesi()
    g = M.gun_ozellikleri(b, _rv12(b))
    gunler = sorted(b["gun"].unique())
    for i, gun in enumerate(gunler):
        deger = g.loc[b["gun"] == gun, "gece"].to_numpy()
        if i == 0:
            assert np.isnan(deger).all()
        else:
            d0, d1 = b[b["gun"] == gunler[i - 1]], b[b["gun"] == gun]
            beklenen = math.log(d1["o"].iloc[0] / d0["c"].iloc[-1])
            assert np.allclose(deger, beklenen, rtol=1e-12)


def test_rv_bugun_ilk_barda_mutlak_log_c_o_ve_kumulatif():
    b = _bar_cercevesi()
    g = M.gun_ozellikleri(b, _rv12(b))
    ilk_bar = b.groupby("gun").head(1)
    beklenen = np.abs(np.log(ilk_bar["c"] / ilk_bar["o"])).to_numpy()
    assert np.allclose(g.loc[ilk_bar.index, "rv_bugun"].to_numpy(), beklenen, rtol=1e-12)
    # günün son barında bütün günün rv'sine eşit
    son = b.groupby("gun").tail(1)
    assert np.allclose(g.loc[son.index, "rv_bugun"].to_numpy(), _gun_rv(b).to_numpy(), rtol=1e-12)


def test_rv5g_ilk_bes_gun_nan_sonra_onceki_bes_gunun_ortalamasi():
    b = _bar_cercevesi(n_gun=9)
    g = M.gun_ozellikleri(b, _rv12(b))
    gun_rv = _gun_rv(b)
    gunler = list(gun_rv.index)
    for i, gun in enumerate(gunler):
        deger = g.loc[b["gun"] == gun, "rv5g"].to_numpy()
        if i < 5:
            assert np.isnan(deger).all()
        else:
            assert np.allclose(deger, gun_rv.iloc[i - 5:i].mean(), rtol=1e-12)


def test_rv12_dun_oran_formulu():
    b = _bar_cercevesi()
    rv12 = _rv12(b)
    g = M.gun_ozellikleri(b, rv12)
    ok = g["rv_dun"].notna()
    beklenen = rv12[ok] / (g["rv_dun"][ok] / np.sqrt(78 / 12) + 1e-12)
    assert np.allclose(g["rv12_dun_oran"][ok].to_numpy(), beklenen.to_numpy(), rtol=1e-12)
    assert g["rv12_dun_oran"][~ok].isna().all()


# --------------------------------------------------------------------------- 2) onceki_gun_degeri
def test_onceki_gun_degeri_kesinlikle_onceki_gun_ve_ayni_gun_kullanilmaz():
    seri = pd.Series([10.0, 20.0, 30.0], index=pd.to_datetime(["2026-03-03", "2026-03-05", "2026-03-06"]))
    gunler = pd.to_datetime(["2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06", "2026-03-09"])
    out = M.onceki_gun_degeri(gunler, seri)
    assert np.isnan(out[0]) and np.isnan(out[1])        # ilk tarihten önce ve AYNI gün → NaN
    assert out[2] == 10.0                               # 03-03'ün değeri 03-04'te
    assert out[3] == 10.0                               # 03-05'in kendi değeri kullanılmaz
    assert out[4] == 20.0
    assert out[5] == 30.0


def test_onceki_gun_degeri_bayatlik_ve_tekrar_ve_bos_seri():
    seri = pd.Series([1.0], index=pd.to_datetime(["2026-03-02"]))
    gunler = pd.to_datetime(["2026-03-09", "2026-03-10", "2026-03-11"])     # 7, 8, 9 gün sonra
    out = M.onceki_gun_degeri(gunler, seri, max_gun=7)
    assert out[0] == 1.0 and np.isnan(out[1]) and np.isnan(out[2])
    assert M.onceki_gun_degeri(gunler, seri)[2] == 1.0                      # sınır yok → bayat değer kalır
    # yinelenen tarih: SONUNCUSU kalır
    tekrar = pd.Series([1.0, 2.0, 5.0], index=pd.to_datetime(["2026-03-02", "2026-03-02", "2026-03-03"]))
    assert M.onceki_gun_degeri(pd.to_datetime(["2026-03-03"]), tekrar)[0] == 2.0
    bos = M.onceki_gun_degeri(gunler, pd.Series(dtype=float))
    assert len(bos) == 3 and np.isnan(bos).all()
    sadece_nan = M.onceki_gun_degeri(gunler, pd.Series([np.nan], index=pd.to_datetime(["2026-03-02"])))
    assert np.isnan(sadece_nan).all()


# --------------------------------------------------------------------------- 3) kazanc_tepki_gunleri
KIS_GUNLER = pd.to_datetime(["2026-01-26", "2026-01-27", "2026-01-28", "2026-01-29", "2026-01-30", "2026-02-02"])
YAZ_GUNLER = pd.to_datetime(["2026-07-29", "2026-07-30", "2026-07-31"])


def test_tepki_acilistan_once_ayni_gun_sonra_ertesi_gun_cuma_pazartesiye():
    ts = pd.Timestamp
    kabul = [ts("2026-01-28 08:00"), ts("2026-01-28 16:30")]          # tz'siz = ET
    assert M.kazanc_tepki_gunleri(KIS_GUNLER, kabul) == [ts("2026-01-28"), ts("2026-01-29")]
    assert M.kazanc_tepki_gunleri(KIS_GUNLER, [ts("2026-01-28 09:29")]) == [ts("2026-01-28")]
    assert M.kazanc_tepki_gunleri(KIS_GUNLER, [ts("2026-01-28 09:30")]) == [ts("2026-01-29")]   # açılışta/sonra
    assert M.kazanc_tepki_gunleri(KIS_GUNLER, [ts("2026-01-30 16:30")]) == [ts("2026-02-02")]   # Cuma → Pazartesi
    assert M.kazanc_tepki_gunleri(KIS_GUNLER, [ts("2026-01-31 12:00")]) == [ts("2026-02-02")]   # hafta sonu
    assert M.kazanc_tepki_gunleri(KIS_GUNLER, [ts("2026-02-02 16:30")]) == []                   # son günden sonra
    # aynı tepki günü tek sayılır, çıktı sıralı
    cift = [ts("2026-01-29 16:00"), ts("2026-01-27 07:00"), ts("2026-01-29 20:00")]
    assert M.kazanc_tepki_gunleri(KIS_GUNLER, cift) == [ts("2026-01-27"), ts("2026-01-30")]


def test_tepki_utc_damgasi_dst_ile_dogru_cevrilir():
    ts = pd.Timestamp
    # kış (EST = UTC-5): 21:30 UTC = 16:30 EST → ertesi gün
    assert M.kazanc_tepki_gunleri(KIS_GUNLER, [ts("2026-01-29 21:30", tz="UTC")]) == [ts("2026-01-30")]
    # kış: 14:15 UTC = 09:15 EST → aynı gün; 14:45 UTC = 09:45 EST → ertesi gün
    assert M.kazanc_tepki_gunleri(KIS_GUNLER, [ts("2026-01-29 14:15", tz="UTC")]) == [ts("2026-01-29")]
    assert M.kazanc_tepki_gunleri(KIS_GUNLER, [ts("2026-01-29 14:45", tz="UTC")]) == [ts("2026-01-30")]
    # yaz (EDT = UTC-4): 20:30 UTC = 16:30 EDT → ertesi gün
    assert M.kazanc_tepki_gunleri(YAZ_GUNLER, [ts("2026-07-30 20:30", tz="UTC")]) == [ts("2026-07-31")]
    # yaz: 13:15 UTC = 09:15 EDT → aynı gün; 13:45 UTC = 09:45 EDT → ertesi gün (EST sanılsa 08:45 → aynı gün olurdu)
    assert M.kazanc_tepki_gunleri(YAZ_GUNLER, [ts("2026-07-30 13:15", tz="UTC")]) == [ts("2026-07-30")]
    assert M.kazanc_tepki_gunleri(YAZ_GUNLER, [ts("2026-07-30 13:45", tz="UTC")]) == [ts("2026-07-31")]
    # ET ofsetli ISO metni de çevrilir
    assert M.kazanc_tepki_gunleri(YAZ_GUNLER, [ts("2026-07-30T16:30:00-04:00")]) == [ts("2026-07-31")]


# --------------------------------------------------------------------------- 4) kazanc_gun_serisi
def test_kazanc_gun_serisi_islem_gunu_sayar_nan_oncesi_tavan():
    gunler = pd.bdate_range("2026-03-02", periods=10)            # Pzt..Cuma + Pzt..Cuma
    s = M.kazanc_gun_serisi(gunler, [gunler[2], gunler[6]])
    beklenen = [np.nan, np.nan, 0, 1, 2, 3, 0, 1, 2, 3]
    assert np.array_equal(s.to_numpy(), np.array(beklenen), equal_nan=True)
    assert list(s.index) == list(gunler)
    # tavan
    s2 = M.kazanc_gun_serisi(gunler, [gunler[0]], tavan=3)
    assert s2.to_numpy().tolist() == [0, 1, 2, 3, 3, 3, 3, 3, 3, 3]
    # takvim günü DEĞİL işlem günü: Cuma → Pazartesi 1
    cuma_pzt = pd.to_datetime(["2026-03-06", "2026-03-09"])
    assert M.kazanc_gun_serisi(cuma_pzt, [cuma_pzt[0]]).to_numpy().tolist() == [0, 1]
    # hiç tepki günü yok → hepsi NaN; varsayılan tavan 60
    assert M.kazanc_gun_serisi(gunler, []).isna().all()
    uzun = pd.bdate_range("2026-01-01", periods=80)
    assert M.kazanc_gun_serisi(uzun, [uzun[0]]).iloc[-1] == M.KAZANC_TAVAN == 60


# --------------------------------------------------------------------------- 5) fomc_dakika
def test_fomc_dakika_yaz_kis_bar_sonundan_olcer_ve_listede_olmayan_gun_nan():
    # yaz 2026-07-29 (EDT): 14:00 ET = 18:00 UTC
    yaz = pd.DatetimeIndex(["2026-07-29 17:55", "2026-07-29 13:30", "2026-07-29 18:00", "2026-07-30 17:55"])
    out = M.fomc_dakika(yaz)
    assert out[0] == 0.0               # 13:55 ET'de açılan bar 14:00'te biter
    assert out[1] == 265.0             # 09:30 ET bar sonu 09:35 → 265 dk
    assert out[2] == -5.0              # 14:00 ET açılışlı bar → 14:05'te biter, 5 dk geçmiş
    assert np.isnan(out[3])            # listede olmayan gün
    # kış 2026-01-28 (EST): 14:00 ET = 19:00 UTC
    kis = pd.DatetimeIndex(["2026-01-28 18:55", "2026-01-28 19:00", "2026-01-28 14:30"])
    out = M.fomc_dakika(kis)
    assert out[0] == 0.0 and out[1] == -5.0 and out[2] == 265.0


def test_fomc_dakika_ozel_tarih_listesi_ve_et_takvim_gunu():
    idx = pd.DatetimeIndex(["2026-03-10 17:55"])                  # EDT: 13:55 ET (DST 8 Mart'ta başladı)
    assert M.fomc_dakika(idx, ["20260310"])[0] == 0.0
    assert np.isnan(M.fomc_dakika(idx, ["20260311"])[0])
    # UTC gece yarısından sonra ama ET'de bir önceki takvim günü → ET günü esas alınır (2026-07-29 23:30 ET)
    gec = pd.DatetimeIndex(["2026-07-30 03:30"])
    assert M.fomc_dakika(gec, ["20260729"])[0] == -(9 * 60 + 35)


# --------------------------------------------------------------------------- 6) hükümler
@pytest.mark.parametrize(
    ("fark", "alt", "agac2", "kripto"),
    [
        (0.010, 0.004, "DAHA_IYI", "KATKI_VAR"),
        (0.003, 1e-9, "DAHA_IYI", "KATKI_VAR"),
        (0.003, 0.0, "BELIRSIZ", "BELIRSIZ"),
        (0.003, -0.001, "BELIRSIZ", "BELIRSIZ"),
        (0.05, -0.2, "BELIRSIZ", "BELIRSIZ"),
        (0.0029999, 0.001, "ESIT", "KATKI_YOK"),
        (0.0, -0.002, "ESIT", "KATKI_YOK"),
        (-0.0029999, -0.01, "ESIT", "KATKI_YOK"),
        (-0.003, -0.006, "GERIDE", "ZARAR"),
        (-0.02, -0.03, "GERIDE", "ZARAR"),
        (float("nan"), 0.1, "OLCULEMEDI", "OLCULEMEDI"),
        (float("inf"), 0.1, "OLCULEMEDI", "OLCULEMEDI"),
        (float("-inf"), 0.1, "OLCULEMEDI", "OLCULEMEDI"),
    ],
)
def test_hukum_dallari_ve_sinirlar(fark, alt, agac2, kripto):
    assert M.agac2_hukmu(fark, alt) == agac2
    assert M.kripto_hukmu(fark, alt) == kripto


def test_hukum_esik_parametresi_kullanilir():
    assert M.ESIK == 0.003
    assert M.agac2_hukmu(0.004, 0.001) == "DAHA_IYI"
    assert M.agac2_hukmu(0.004, 0.001, esik=0.01) == "ESIT"
    assert M.agac2_hukmu(-0.004, -0.01, esik=0.01) == "ESIT"
    assert M.agac2_hukmu(-0.01, -0.02, esik=0.01) == "GERIDE"
    assert M.kripto_hukmu(0.004, 0.001, esik=0.01) == "KATKI_YOK"
    assert M.kripto_hukmu(0.01, 0.002, esik=0.01) == "KATKI_VAR"


# --------------------------------------------------------------------------- 7) sembol_paneli
def _bir_dakika(n_gun: int, tohum: int, baslangic: str = "2026-04-01") -> pd.DataFrame:
    rng = np.random.default_rng(tohum)
    parcalar = []
    for g in pd.bdate_range(baslangic, periods=n_gun):
        parcalar.append(g + pd.Timedelta(hours=13, minutes=30) + pd.to_timedelta(np.arange(390), unit="min"))
    idx = pd.DatetimeIndex(np.concatenate([p.to_numpy() for p in parcalar]))
    c = 50 * np.exp(np.cumsum(rng.normal(0, 0.0008, len(idx))))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0004, "low": np.minimum(o, c) * 0.9996,
                         "close": c, "volume": rng.integers(100, 900, len(idx)).astype(float)}, index=idx)


@pytest.fixture(scope="module")
def girdi():
    b = H.bes_dakika(_bir_dakika(15, 1))
    spy = H.spy_ozellik(H.bes_dakika(_bir_dakika(15, 2)))
    gunler = pd.bdate_range("2026-03-20", "2026-05-01")
    vix = pd.Series(np.linspace(15, 25, len(gunler)), index=gunler)
    vade = pd.Series(np.linspace(0.9, 1.1, len(gunler)), index=gunler)
    iv = pd.DataFrame({"iv_current": np.linspace(0.30, 0.40, len(gunler)),
                       "hv_current": np.linspace(0.25, 0.28, len(gunler))}, index=gunler)
    return b, spy, vix, vade, iv


def test_panel_ozgun15_ve_y_tur118_ile_birebir(girdi):
    b, spy, vix, vade, iv = girdi
    out = M.sembol_paneli(b, spy, vix, vade, iv, None, False)
    f, y = H.ozellik_hedef(b, spy)
    sec = ((f.bar_no % 6 == 0) & (f.bar_no >= 12)).to_numpy()
    f, y = f[sec], y[sec]
    ok = (y["oynaklik_artar"].notna() & f.notna().all(axis=1)).to_numpy()
    assert ok.sum() > 50
    assert len(out) == ok.sum()
    assert np.array_equal(out[M.OZGUN15].to_numpy(), f[ok].to_numpy(float))
    assert np.array_equal(out["y"].to_numpy(), y["oynaklik_artar"][ok].to_numpy(float))
    assert np.array_equal(out.index.to_numpy(), f.index[ok].to_numpy())
    assert out.index.name == "ts"
    assert set(out["y"].unique()) <= {0.0, 1.0}
    assert not out[M.OZGUN15].isna().any().any()
    assert (out["bar_no"] % 6 == 0).all() and (out["bar_no"] >= 12).all()


def test_panel_yeni_ozellikler_ve_kripto_bayragi(girdi):
    b, spy, vix, vade, iv = girdi
    out = M.sembol_paneli(b, spy, vix, vade, iv, None, False)
    for k in M.YENI_OZELLIKLER:
        assert k in out.columns
    assert (out["kripto"] == 0.0).all()
    assert (M.sembol_paneli(b, spy, vix, vade, iv, None, True)["kripto"] == 1.0).all()
    # vix_dun: önceki günün değeri (aynı gün DEĞİL)
    gun = pd.DatetimeIndex(out.index).normalize()
    beklenen = np.array([vix[vix.index < g].iloc[-1] for g in gun])
    assert np.array_equal(out["vix_dun"].to_numpy(), beklenen)
    # iv_dun ve iv_hv önceki günden
    ivb = np.array([iv["iv_current"][iv.index < g].iloc[-1] for g in gun])
    hvb = np.array([(iv["iv_current"] / iv["hv_current"])[iv.index < g].iloc[-1] for g in gun])
    assert np.allclose(out["iv_dun"].to_numpy(), ivb)
    assert np.allclose(out["iv_hv"].to_numpy(), hvb)
    # gün-içi özellikler gun_ozellikleri ile aynı değer (ilk gün hariç rv_dun dolu)
    assert out["rv_dun"].notna().sum() > 0
    assert (out["rv_bugun"] > 0).all()
    # örnek aralığında FOMC günü yok → fomc_dk tamamen NaN
    assert out["fomc_dk"].isna().all()


def test_panel_iv_none_kabul_none_ve_kripto_kazanc_nan(girdi):
    b, spy, vix, vade, iv = girdi
    out = M.sembol_paneli(b, spy, vix, vade, None, None, False)
    assert out["iv_dun"].isna().all() and out["iv_hv"].isna().all()
    assert out["kazanc_gun"].isna().all()
    # kabul verilirse (hisse) doludur: 2026-04-08 16:20 ET kabul → tepki 04-09 (Per), kazanc_gun = işlem günü sayısı
    kabul = ["2026-04-08T16:20:00-04:00"]
    hisse = M.sembol_paneli(b, spy, vix, vade, iv, kabul, False)
    gun = pd.DatetimeIndex(hisse.index).normalize()
    tepki = pd.Timestamp("2026-04-09")
    onceki = gun < tepki
    assert hisse.loc[onceki, "kazanc_gun"].isna().all()
    islem = list(pd.DatetimeIndex(b["gun"].unique()))
    for g, v in zip(gun[~onceki], hisse.loc[~onceki, "kazanc_gun"], strict=True):
        assert v == islem.index(g) - islem.index(tepki)
    assert (hisse.loc[gun == tepki, "kazanc_gun"] == 0).all()
    # kripto=True iken kabul verilse bile NaN
    kr = M.sembol_paneli(b, spy, vix, vade, iv, kabul, True)
    assert kr["kazanc_gun"].isna().all()
    # iv boş çerçeve de NaN verir
    bos = M.sembol_paneli(b, spy, vix, vade, iv.iloc[0:0], None, False)
    assert bos["iv_dun"].isna().all()


def test_panel_iv_yedi_gunden_bayatsa_nan(girdi):
    """Panel IV_BAYAT_GUN'u (7 takvim günü) gerçekten uygular: Dolt verisi 2026-04-03'te bitiyor (mutasyonla eklendi)."""
    b, spy, vix, vade, iv = girdi
    out = M.sembol_paneli(b, spy, vix, vade, iv[iv.index <= "2026-04-03"], None, False)
    gun = pd.DatetimeIndex(out.index).normalize()
    yas = (gun - pd.Timestamp("2026-04-03")).days
    taze, bayat = (yas >= 1) & (yas <= M.IV_BAYAT_GUN), yas > M.IV_BAYAT_GUN
    assert taze.any() and bayat.any()
    assert np.allclose(out.loc[taze, "iv_dun"], iv.loc["2026-04-03", "iv_current"])
    assert out.loc[bayat, "iv_dun"].isna().all() and out.loc[bayat, "iv_hv"].isna().all()
    assert M.IV_BAYAT_GUN == 7


def test_panel_spy_yok_ozgun_ozellik_nan_satirlar_duser(girdi):
    b, _, vix, vade, iv = girdi
    out = M.sembol_paneli(b, None, vix, vade, iv, None, False)
    assert len(out) == 0                      # spy_r12/spy_rv12 NaN → hiçbir satır özgün 15'i tamamlamaz


# --------------------------------------------------------------------------- 8) kazanc_kabul_zamanlari
def test_kabul_onbellek_yoksa_ag_false_none_ve_ag_cagrisi_yok(tmp_path, monkeypatch):
    import nihai.data.insider as ins

    def yasak(*a, **k):
        raise AssertionError("ağ çağrısı yapılmamalıydı")

    monkeypatch.setattr(ins, "_get", yasak)
    monkeypatch.setattr(ins, "ticker_to_cik", yasak)
    assert M.kazanc_kabul_zamanlari("ZZZZ", tmp_path, ag=False) is None
    assert not (tmp_path / "ZZZZ.json").exists()


def test_kabul_onbellek_dosyasindan_okunur(tmp_path, monkeypatch):
    import nihai.data.insider as ins

    def yasak(*a, **k):
        raise AssertionError("önbellek varken ağ çağrılmamalı")

    monkeypatch.setattr(ins, "_get", yasak)
    monkeypatch.setattr(ins, "ticker_to_cik", yasak)
    zaman = ["2026-04-08T16:20:00-04:00", "2026-01-29T07:00:00-05:00"]
    (tmp_path / "ABC.json").write_text(json.dumps({"sym": "ABC", "cik": 123, "kabul": zaman}), encoding="utf-8")
    (tmp_path / "NOC.json").write_text(json.dumps({"sym": "NOC", "cik": None, "kabul": []}), encoding="utf-8")
    assert M.kazanc_kabul_zamanlari("ABC", tmp_path, ag=True) == zaman
    assert M.kazanc_kabul_zamanlari("ABC", tmp_path, ag=False) == zaman
    assert M.kazanc_kabul_zamanlari("NOC", tmp_path, ag=True) is None
    assert M.kazanc_kabul_zamanlari("NOC", tmp_path, ag=False) is None


def test_kabul_ag_yolu_sahte_sec_cevabiyla(tmp_path, monkeypatch):
    import nihai.data.insider as ins

    cagrilar = []

    def sahte_get(url, *a, **k):
        cagrilar.append(url)
        return {"filings": {"recent": {
            "form": ["8-K", "8-K", "10-Q", "8-K/A"],
            "items": ["2.02,9.01", "5.02", "2.02", "2.02"],
            "acceptanceDateTime": ["2026-04-23T20:15:00.000Z", "2026-04-24T12:00:00.000Z",
                                   "2026-04-25T12:00:00.000Z", "2026-01-29T12:05:00.000Z"],
        }, "files": []}}

    monkeypatch.setattr(ins, "ticker_to_cik", lambda s: 123)
    monkeypatch.setattr(ins, "_get", sahte_get)
    sonuc = M.kazanc_kabul_zamanlari("ABC", tmp_path / "onb", ag=True)
    # yalnız 8-K* ve madde 2.02; UTC → ET (yaz −04:00, kış −05:00), sıralı
    assert sonuc == ["2026-01-29T07:05:00-05:00", "2026-04-23T16:15:00-04:00"]
    assert cagrilar == ["https://data.sec.gov/submissions/CIK0000000123.json"]
    kayit = json.loads((tmp_path / "onb" / "ABC.json").read_text(encoding="utf-8"))
    assert kayit["cik"] == 123 and kayit["kabul"] == sonuc
    # ikinci çağrı önbellekten: ağ yok
    monkeypatch.setattr(ins, "_get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ağ")))
    assert M.kazanc_kabul_zamanlari("ABC", tmp_path / "onb", ag=True) == sonuc


def test_kabul_ag_hatasi_onbellege_yazmaz(tmp_path, monkeypatch):
    import nihai.data.insider as ins

    monkeypatch.setattr(ins, "ticker_to_cik", lambda s: 5)
    monkeypatch.setattr(ins, "_get", lambda *a, **k: None)
    assert M.kazanc_kabul_zamanlari("ABC", tmp_path, ag=True) is None
    assert not (tmp_path / "ABC.json").exists()


# --------------------------------------------------------------------------- 9) gun_maskeleri
def test_gun_maskeleri_egitim_kes_oncesi_test_son_sonrasi_ve_tarih_son_oncesi():
    idx = pd.DatetimeIndex(["2026-03-09 15:55", "2026-03-10 09:30", "2026-03-12 12:00", "2026-03-15 10:00",
                            "2026-03-16 09:30", "2026-10-05 15:55", "2026-10-06 09:30", "2026-12-01 10:00"])
    tr, te = M.gun_maskeleri(idx, "2026-03-10", "2026-03-15")
    assert tr.tolist() == [True, False, False, False, False, False, False, False]     # kes günü dışarıda
    assert te.tolist() == [False, False, False, False, True, True, False, False]      # son günü ve TARIH_SON dışarıda
    assert not (tr & te).any()
    assert M.TARIH_SON == pd.Timestamp("2026-10-06")


# --------------------------------------------------------------------------- 10) ornek_sec
def test_ornek_sec_deterministik_sirali_tekil_ve_uzunluk():
    a = M.ornek_sec(1000, 100, 7)
    b = M.ornek_sec(1000, 100, 7)
    c = M.ornek_sec(1000, 100, 8)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert len(a) == 100 and len(np.unique(a)) == 100
    assert np.all(np.diff(a) > 0) and a.min() >= 0 and a.max() < 1000
    assert np.array_equal(M.ornek_sec(50, 50, 1), np.arange(50))
    assert np.array_equal(M.ornek_sec(10, 50, 1), np.arange(10))
    assert len(M.ornek_sec(51, 50, 1)) == 50
    assert len(M.ornek_sec(0, 5, 1)) == 0


# --------------------------------------------------------------------------- 11) egitim_satirlari
def _panel_yaz(kok, grup, semboller, tohum=0):
    d = kok / "panel" / grup
    d.mkdir(parents=True)
    rng = np.random.default_rng(tohum)
    for s in semboller:
        gunler = pd.bdate_range("2026-03-02", periods=40)
        idx = pd.DatetimeIndex(np.concatenate([
            (g + pd.Timedelta(hours=9) + pd.to_timedelta(np.arange(100), unit="min")).to_numpy() for g in gunler]))
        pd.DataFrame({"f1": rng.normal(size=len(idx)), "y": rng.integers(0, 2, len(idx)).astype(float)},
                     index=pd.Index(idx, name="ts")).to_parquet(d / f"{s}.parquet")


def test_egitim_satirlari_sadece_egitim_donemi_sym_ve_ornekleme(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "OUT", tmp_path)
    _panel_yaz(tmp_path, "g1", ["AAA", "BBB", "CCC"])
    kes = str(pd.bdate_range("2026-03-02", periods=40)[20].date())          # 20 eğitim günü × 100 satır
    son = str(pd.bdate_range("2026-03-02", periods=40)[25].date())
    tam = M.egitim_satirlari("g1", None, kes, son, 1)
    assert len(tam) == 3 * 20 * 100
    assert (pd.DatetimeIndex(tam.index).normalize() < pd.Timestamp(kes)).all()
    assert "sym" not in tam.columns
    assert tam["sym_no"].dtype == np.float32
    assert set(tam["sym_no"]) == {0.0, 1.0, 2.0}
    assert (tam.groupby("sym_no").size() == 2000).all()
    # sym_no = dosyanın sıralı konumu (AAA=0, BBB=1, CCC=2); tam küme dosya sırasıyla art arda gelir
    assert tam["sym_no"].to_numpy().tolist() == [0.0] * 2000 + [1.0] * 2000 + [2.0] * 2000
    # n_hedef yüksekse hepsi
    assert len(M.egitim_satirlari("g1", 10**6, kes, son, 1)) == 6000
    # örnekleme: ≈1500 satır (binom std ≈ 33; 6 sigma pay)
    a = M.egitim_satirlari("g1", 1500, kes, son, 42)
    assert abs(len(a) - 1500) < 200
    assert (pd.DatetimeIndex(a.index).normalize() < pd.Timestamp(kes)).all()
    b = M.egitim_satirlari("g1", 1500, kes, son, 42)
    pd.testing.assert_frame_equal(a, b)
    c = M.egitim_satirlari("g1", 1500, kes, son, 43)
    assert not (len(a) == len(c) and np.array_equal(a["f1"].to_numpy(), c["f1"].to_numpy()))
    # örneklenen satırlar tam kümenin alt kümesi
    assert set(a["f1"]) <= set(tam["f1"])


def test_egitim_matrisi_zaman_sirasi_kararli_ve_float64():
    t0 = pd.Timestamp("2026-03-02 09:30")
    # eşit damgalar iki grupta da var → kararlı sıra: grup sırası sonra satır sırası
    g1 = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0], "f2": [10.0, 20.0, 30.0, 40.0], "y": [0.0, 1.0, 0.0, 1.0]},
                      index=pd.DatetimeIndex([t0 + pd.Timedelta(minutes=m) for m in (5, 0, 5, 10)]))
    g2 = pd.DataFrame({"f1": [5.0, 6.0, 7.0], "f2": [50.0, 60.0, 70.0], "y": [1.0, 1.0, 0.0]},
                      index=pd.DatetimeIndex([t0 + pd.Timedelta(minutes=m) for m in (0, 5, 3)]))
    ozl = ["f2", "f1"]
    X, y = M.egitim_matrisi([g1, g2], ozl)
    ref = pd.concat([g1, g2]).sort_index(kind="stable")
    assert X.dtype == np.float64 and y.dtype == np.float64
    assert np.array_equal(X, ref[ozl].to_numpy(np.float32).astype(np.float64))
    assert np.array_equal(y, ref["y"].to_numpy(np.float64))
    assert X.shape == (7, 2)
    # elle: 0 dk: g1(2.0), g2(5.0); 3 dk: g2(7.0); 5 dk: g1(1.0), g1(3.0), g2(6.0); 10 dk: g1(4.0)
    assert X[:, 1].tolist() == [2.0, 5.0, 7.0, 1.0, 3.0, 6.0, 4.0]
    assert y.tolist() == [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    # tek grup
    X1, y1 = M.egitim_matrisi([g1], ozl)
    r1 = g1.sort_index(kind="stable")
    assert X1.dtype == np.float64 and X1.shape == (4, 2)
    assert np.array_equal(X1, r1[ozl].to_numpy(np.float32).astype(np.float64))
    assert np.array_equal(y1, r1["y"].to_numpy(np.float64))


def test_egitim_satirlari_bos_grup_bos_cerceve(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "OUT", tmp_path)
    (tmp_path / "panel" / "bos").mkdir(parents=True)
    assert len(M.egitim_satirlari("bos", None, "2026-03-10", "2026-03-15", 1)) == 0


# --------------------------------------------------------------------------- 12) KOLLAR
def test_kollar_yapisi_ve_ciftler():
    assert M.KOLLAR["A0_118"] == (("hisse30",), tuple(M.OZGUN15), "hgb_tur118")
    assert M.KOLLAR["A0"][2] == "hgb_ag2" and M.KOLLAR["A0"][1] == tuple(M.OZGUN15)
    assert M.KOLLAR["A1"][0] == ("hisse30",)
    assert M.KOLLAR["A1"][1] == tuple(M.OZGUN15 + M.YENI_OZELLIKLER)
    assert M.KOLLAR["A2"][0] == ("hisse30", "hisse") and M.KOLLAR["A2"][1] == tuple(M.OZGUN15)
    assert M.KOLLAR["A12"][0] == M.KOLLAR["A2"][0]
    assert M.KOLLAR["A12"][1] == tuple(M.OZGUN15 + M.YENI_OZELLIKLER)
    assert M.KOLLAR["A3"][0] == M.KOLLAR["A12"][0] + ("kripto",)
    assert M.KOLLAR["A3"][1] == M.KOLLAR["A12"][1] + ("kripto",)
    assert len(M.OZGUN15) == 15 and M.OZGUN15 == H.OZELLIKLER
    assert len(M.YENI_OZELLIKLER) == 11
    for cift in M.CIFTLER:
        a, b = cift.split("-", 1)
        assert a in M.KOLLAR and b in M.KOLLAR
    assert "A12-A0_118" in M.CIFTLER and "A3-A12" in M.CIFTLER


def test_model_fabrikasi_ayarlar_ve_bilinmeyen_ad():
    from sklearn.ensemble import HistGradientBoostingClassifier

    ag2 = M.model_fabrikasi("hgb_ag2")
    p = ag2.get_params()
    assert isinstance(ag2, HistGradientBoostingClassifier)
    assert (p["max_iter"], p["max_leaf_nodes"], p["min_samples_leaf"]) == (1000, 63, 50)
    assert (p["learning_rate"], p["l2_regularization"], p["n_iter_no_change"]) == (0.05, 1.0, 20)
    assert p["early_stopping"] is True and p["validation_fraction"] == 0.1 and p["random_state"] == 0
    t118 = M.model_fabrikasi("hgb_tur118").get_params()
    assert t118["max_iter"] == 300 and t118["learning_rate"] == 0.05 and t118["random_state"] == 0
    assert t118["early_stopping"] is True
    assert M.model_fabrikasi("hgb_ag2") is not M.model_fabrikasi("hgb_ag2")     # her çağrı yeni nesne
    with pytest.raises(ValueError, match="bilinmeyen model"):
        M.model_fabrikasi("yok")
    for ad in {v[2] for v in M.KOLLAR.values()}:
        M.model_fabrikasi(ad)
