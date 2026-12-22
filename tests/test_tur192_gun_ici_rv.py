"""test_tur192_gun_ici_rv.py — gün içi gerçekleşen varyans, HAR-RV, Realized GARCH, ölçek çevirisi (Tur-192).

Dört soru:
  1) **RV doğru ölçülüyor mu?** `gun_ici_rv.gunluk_hesapla` 5 dk kova getirilerinin karesini (ilk kova AÇILIŞA göre),
     1 dk RV'yi, gece boşluğunu ve kapanıştan kapanışa getiriyi elle hesapla aynı verir; eksik gün NaN (uydurma yok);
     önbellek kaynak özetiyle doğrulanır ve kaynak değişince yenilenir.
  2) **Matematik doğru mu?** HAR tasarımı yalnız geçmişi görür · Realized GARCH analitik gradyanı sonlu farkla örtüşür,
     DGP'den parametre geri kazanılır · `olcek_cevir` ham ölçekte AYNI modeli verir (GARCH/GJR/EGARCH/t, Realized GARCH,
     CAViaR) · BULGU-192-1: başarısız uydurmada yedek parametre YENİ pencerenin ölçeğine çevrilir · BULGU-192-2:
     EGARCH α ≥ 0.
  3) **Nedensel ve deterministik mi?** RV modelleri r[t]/RV[t]'yi görmeden t'yi tahmin eder; RV bilgilendiriciyse
     QLIKE'ta günlük GARCH'ı geçer.
  4) **Bağlandı mı?** Uç `gun_ici=true` kipi, nedenli ret, yeni alanlar; pano onay kutusu/seçenekleri; katalog;
     İngilizce sözlük.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import nihai.web.api_quant as aq
from nihai import native
from nihai.ai import quant_math as qm
from nihai.ai import risk_geritest as rg
from nihai.data import gun_ici_rv as gr

KOK = Path(__file__).resolve().parents[1]
HTML = (KOK / "nihai" / "web" / "web_dashboard.html").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def _seans(tarih: str, n: int, utc_acilis: str, p0: float, tohum: int) -> pd.DataFrame:
    """n adet 1 dk bar; index naive UTC (deponun sözleşmesi)."""
    rng = np.random.default_rng(tohum)
    idx = pd.date_range(f"{tarih} {utc_acilis}", periods=n, freq="1min")
    lr = rng.normal(0.0, 0.0008, n)
    kap = p0 * np.exp(np.cumsum(lr))
    ac = np.concatenate(([p0 * math.exp(rng.normal(0, 0.003))], kap[:-1]))
    return pd.DataFrame({"open": ac, "close": kap, "high": np.maximum(ac, kap), "low": np.minimum(ac, kap),
                         "volume": 1000.0}, index=idx)


def _elle(bar: pd.DataFrame) -> tuple[float, float]:
    """Tek günün rv5 ve rv1'i (ilk kova / ilk bar AÇILIŞA göre)."""
    c = bar["close"].to_numpy()
    o0 = float(bar["open"].iloc[0])
    kova = c[np.r_[np.arange(4, c.size, 5), [c.size - 1]]] if c.size % 5 else c[4::5]
    lk = np.log(np.concatenate(([o0], kova)))
    l1 = np.log(np.concatenate(([o0], c)))
    return float(np.sum(np.diff(lk) ** 2)), float(np.sum(np.diff(l1) ** 2))


def _realized_garch_sim(n: int, tohum: int = 7, theta=(0.06, 0.55, 0.41, -0.18, 1.04, -0.07, 0.07, 0.38),
                        olcek: float = 1e-4):
    """Realized GARCH log-doğrusal DGP: (getiri, RV). Birim ölçekte üretilip `olcek` varyansına taşınır."""
    w, b, g, xi, fi, t1, t2, su = theta
    rng = np.random.default_rng(tohum)
    lh = (w + g * xi) / (1.0 - b - g * fi)
    r, lx = np.empty(n), np.empty(n)
    for t in range(n):
        z = rng.standard_normal()
        r[t] = math.exp(0.5 * lh) * z
        lx[t] = xi + fi * lh + t1 * z + t2 * (z * z - 1.0) + su * rng.standard_normal()
        lh = w + b * lh + g * lx[t]
    return r * math.sqrt(olcek), np.exp(lx) * olcek


def _ilk_basari_sonra_basarisiz(monkeypatch, ad: str):
    """`rg.<ad>` uydurucusunu sarar: her model için İLK çağrı gerçek uydurma, sonrakiler None (yedek yolu)."""
    gercek = getattr(rg, ad)
    ilk: dict = {}

    def sahte(*args, **kw):
        if ad == "caviar_uydur":
            anahtar = (args[0], args[2])                           # CAViaR her α'yı ayrı uydurur
        else:
            anahtar = args[0] if isinstance(args[0], str) else "rgarch"
        if anahtar in ilk:
            return None
        sonuc = gercek(*args, **kw)
        ilk[anahtar] = sonuc
        return sonuc
    monkeypatch.setattr(rg, ad, sahte)
    return ilk


# ---------------------------------------------------------------------------
# 1) Gün içi RV
# ---------------------------------------------------------------------------
def test_gunluk_hesapla_elle_hesapla_ayni():
    g1 = _seans("2024-07-01", 390, "13:30", 100.0, 1)            # EDT: 09:30 ET = 13:30 UTC
    g2 = _seans("2024-07-02", 210, "13:30", float(g1["close"].iloc[-1]) * 1.01, 2)   # yarım gün
    g3 = _seans("2024-12-02", 390, "14:30", float(g2["close"].iloc[-1]) * 0.98, 3)   # EST: 14:30 UTC
    bar = pd.concat([g3, g1, g2])                                  # sırasız girdi → fonksiyon sıralar
    d = gr.gunluk_hesapla(bar)
    assert list(d.index) == [pd.Timestamp("2024-07-01"), pd.Timestamp("2024-07-02"), pd.Timestamp("2024-12-02")]
    assert list(d["n_bar"]) == [390, 210, 390]
    for gun, g in zip(d.index, (g1, g2, g3), strict=True):
        rv5, rv1 = _elle(g)
        assert d.loc[gun, "rv5"] == pytest.approx(rv5, rel=1e-12)
        assert d.loc[gun, "rv1"] == pytest.approx(rv1, rel=1e-12)
        assert d.loc[gun, "acilis"] == g["open"].iloc[0] and d.loc[gun, "kapanis"] == g["close"].iloc[-1]
    assert math.isnan(d["getiri"].iloc[0]) and math.isnan(d["gece"].iloc[0])
    k1, a2 = float(g1["close"].iloc[-1]), float(g2["open"].iloc[0])
    assert d["gece"].iloc[1] == pytest.approx(math.log(a2 / k1), rel=1e-12)
    assert d["getiri"].iloc[1] == pytest.approx(math.log(float(g2["close"].iloc[-1]) / k1), rel=1e-12)
    assert d["rv_top"].iloc[1] == pytest.approx(d["rv5"].iloc[1] + d["gece"].iloc[1] ** 2, rel=1e-12)
    assert math.isnan(d["rv_top"].iloc[0])                         # ilk günün gecesi bilinmiyor


def test_eksik_gunun_rv_si_uydurulmaz_ve_bozuk_bar_atilir():
    g1 = _seans("2024-03-04", 390, "14:30", 50.0, 4)
    g2 = _seans("2024-03-05", gr.EN_AZ_BAR - 1, "14:30", 50.5, 5)  # veri boşluğu
    bozuk = g1.iloc[[10]].copy()
    bozuk.index = bozuk.index + pd.Timedelta(seconds=30)
    bozuk["close"] = -1.0                                          # sıfır/negatif fiyat satırı atılır
    d = gr.gunluk_hesapla(pd.concat([g1, g2, bozuk]))
    assert int(d["n_bar"].iloc[0]) == 390
    assert math.isnan(d["rv5"].iloc[1]) and math.isnan(d["rv1"].iloc[1]) and math.isnan(d["rv_top"].iloc[1])
    assert math.isfinite(d["getiri"].iloc[1])                      # getiri yine ölçülür
    bos = gr.gunluk_hesapla(pd.DataFrame())
    assert bos.empty and list(bos.columns) == ["acilis", "kapanis", "getiri", "gece", "rv5", "rv1", "rv_top", "n_bar"]


def test_rv_birinci_dakikadan_degil_5_dk_kovadan():
    """Kova içinde ileri-geri sıçrayan (mikroyapı) fiyat rv1'i şişirir, rv5'i değil."""
    g = _seans("2024-07-08", 390, "13:30", 100.0, 6)
    c = g["close"].to_numpy().copy()
    c[1::5] *= 1.002                                               # kovanın ORTASINDA geri dönen sıçrama
    g["close"] = c
    d = gr.gunluk_hesapla(g)
    temiz = gr.gunluk_hesapla(_seans("2024-07-08", 390, "13:30", 100.0, 6))
    assert d["rv5"].iloc[0] == pytest.approx(temiz["rv5"].iloc[0], rel=1e-12)
    assert d["rv1"].iloc[0] > 2.0 * temiz["rv1"].iloc[0]


def _depo_yaz(kok: Path, sym: str, gun_sayisi: int) -> Path:
    d = kok / "sip_1m"
    d.mkdir(parents=True, exist_ok=True)
    gunler = pd.bdate_range("2023-01-03", periods=gun_sayisi)
    parca, p = [], 100.0
    for i, t in enumerate(gunler):
        g = _seans(t.strftime("%Y-%m-%d"), 390, "14:30", p, 100 + i)
        p = float(g["close"].iloc[-1])
        parca.append(g)
    yol = d / f"{sym}_2023.parquet"
    pd.concat(parca).to_parquet(yol)
    return d


def test_gunluk_seri_onbellek_imzasi(tmp_path, monkeypatch):
    kaynak = _depo_yaz(tmp_path, "XYZ", 6)
    onb = tmp_path / "onb"
    a = gr.gunluk_seri("xyz", kaynaklar=(kaynak,), onbellek=onb)
    assert a is not None and len(a) == 6
    dosyalar = list(onb.glob("XYZ_*.parquet"))
    assert len(dosyalar) == 1

    def patla(_):
        raise AssertionError("önbellek varken yeniden hesaplandı")
    monkeypatch.setattr(gr, "gunluk_hesapla", patla)
    b = gr.gunluk_seri("XYZ", kaynaklar=(kaynak,), onbellek=onb)
    pd.testing.assert_frame_equal(a, b, check_freq=False)
    monkeypatch.undo()
    _depo_yaz(tmp_path, "XYZ", 8)                                  # kaynak değişti (boyut) → yeni imza
    c = gr.gunluk_seri("XYZ", kaynaklar=(kaynak,), onbellek=onb)
    assert c is not None and len(c) == 8
    yeni = list(onb.glob("XYZ_*.parquet"))
    assert len(yeni) == 1 and yeni[0] != dosyalar[0]               # eski sürüm silindi


def test_gunluk_seri_yoksa_none_ve_ikinci_kaynak(tmp_path):
    bos = tmp_path / "bos"
    bos.mkdir()
    ikinci = _depo_yaz(tmp_path / "iki", "ABC", 3)
    assert gr.gunluk_seri("YOK", kaynaklar=(bos, ikinci), onbellek=None) is None
    assert gr.gunluk_seri("../ABC", kaynaklar=(bos, ikinci), onbellek=None) is None     # yol kaçışı yok
    d = gr.gunluk_seri("ABC", kaynaklar=(bos, ikinci), onbellek=None)
    assert d is not None and len(d) == 3
    assert gr.semboller((bos, ikinci)) == ["ABC"]


# ---------------------------------------------------------------------------
# 2) Matematik
# ---------------------------------------------------------------------------
def test_har_ozellik_nedensel_ve_dogru():
    rng = np.random.default_rng(3)
    lx = rng.normal(-9.0, 0.5, 80)
    lx[30] = np.nan
    F = rg.har_ozellik(lx)
    dolu = pd.Series(lx).ffill().to_numpy()
    t = 50
    assert F[t, 0] == 1.0 and F[t, 1] == pytest.approx(dolu[t - 1])
    assert F[t, 2] == pytest.approx(dolu[t - 5:t].mean()) and F[t, 3] == pytest.approx(dolu[t - 22:t].mean())
    assert np.all(np.isnan(F[:22, 3])) and np.isfinite(F[22, 3])
    lx2 = lx.copy()
    lx2[t] += 5.0
    F2 = rg.har_ozellik(lx2)
    assert np.array_equal(F[: t + 1], F2[: t + 1], equal_nan=True)  # t'nin satırı lx[t]'yi görmez
    assert not np.array_equal(F[t + 1], F2[t + 1])


def test_rgarch_analitik_gradyan_sonlu_farkla_ortusur():
    r, x = _realized_garch_sim(600, tohum=11, olcek=1.0)
    lx = np.log(x)
    lx[[40, 41, 300]] = np.nan                                     # ölçülemeyen RV günleri
    th = np.array([0.05, 0.5, 0.4, -0.15, 1.0, -0.05, 0.06, math.log(0.4)])
    f0, g0 = rg.rgarch_nll_grad(th, r, lx, lh0=-0.3)
    h = 1e-6
    for i in range(8):
        d = np.zeros(8)
        d[i] = h
        fd = (rg.rgarch_nll_grad(th + d, r, lx, -0.3)[0] - rg.rgarch_nll_grad(th - d, r, lx, -0.3)[0]) / (2 * h)
        assert g0[i] == pytest.approx(fd, rel=1e-5, abs=1e-5), i
    assert math.isfinite(f0) and f0 < 1e9                          # ceza yolu değil (eksik RV günleri maskeli)


def test_rgarch_ceza_ve_suzgec_kenarlari():
    r, x = _realized_garch_sim(200, olcek=1.0)
    lx = np.log(x)
    kalici = np.array([0.0, 0.6, 0.4, 0.0, 1.0, 0.0, 0.0, 0.0])    # β + φγ = 1,0 ≥ 0,999
    f, g = rg.rgarch_nll_grad(kalici, r, lx)
    assert f == 1e10 and not g.any()
    nan_bas = lx.copy()
    nan_bas[0] = np.nan
    assert rg.rgarch_nll_grad(np.array([0.0, 0.5, 0.4, 0, 1, 0, 0, 0.0]), r, nan_bas)[0] == 1e10
    assert rg.rgarch_suz(kalici, nan_bas, 50) is None
    assert np.array_equal(rg.rgarch_suz(kalici, lx, 1, lh0=0.7), [0.7])
    lh = rg.rgarch_suz(np.array([0.05, 0.5, 0.4, 0, 1, 0, 0, 0.0]), lx, 30)
    assert lh is not None and lh.size == 30 and lh[0] == 0.0
    assert lh[1] == pytest.approx(0.05 + 0.4 * lx[0])               # ln h_1 yalnız ln x_0'ı görür


def test_rgarch_dgpden_parametre_geri_kazanilir():
    r, x = _realized_garch_sim(4000, tohum=5, olcek=1.0)
    fit = rg.rgarch_uydur(r, np.log(x))
    assert fit is not None
    th = fit["theta"]
    assert abs(th[1] - 0.55) < 0.1 and abs(th[2] - 0.41) < 0.1 and abs(th[4] - 1.04) < 0.15
    assert abs(fit["kalicilik"] - (0.55 + 1.04 * 0.41)) < 0.02
    assert fit["kalicilik"] == pytest.approx(th[1] + th[4] * th[2], rel=1e-12)   # β + φγ (yalnız β + γ değil)
    assert abs(math.exp(th[7]) - 0.38) < 0.03


@pytest.mark.parametrize("model,th", [("garch", [0.05, 0.08, 0.9]), ("gjr", [0.05, 0.03, 0.09, 0.88]),
                                      ("egarch", [0.02, 0.1, -0.08, 0.97]), ("egarch_t", [0.02, 0.1, -0.08, 0.97, 6.0]),
                                      ("gjr_t", [0.05, 0.03, 0.09, 0.88, 5.0])])
def test_olcek_cevir_garch_ailesi_ham_yolu_korur(model, th):
    th = np.array(th)
    ham = np.random.default_rng(3).standard_t(5, 400) * 0.02
    v1, v2 = 0.0004, 0.0013
    taban = model[:-2] if model.endswith("_t") else model
    k = native._K[taban]
    yeni = rg.olcek_cevir(model, th, v1, v2)
    a = native.garch_suz(taban, ham / math.sqrt(v1), th[:k], 1.0) * v1
    b = native.garch_suz(taban, ham / math.sqrt(v2), yeni[:k], v1 / v2) * v2
    assert np.allclose(a, b, rtol=1e-10)
    assert np.array_equal(yeni[1:], th[1:])                        # yalnız ω değişir (ν dahil gerisi aynı)


def test_olcek_cevir_realized_garch_ve_caviar():
    r, x = _realized_garch_sim(500, tohum=2, olcek=1.0)
    th = np.array([0.06, 0.55, 0.41, -0.18, 1.04, -0.07, 0.07, math.log(0.38)])
    v1, v2 = 2.0, 0.5
    lc2 = math.log(v1 / v2)
    th2 = rg.olcek_cevir("rgarch", th, v1, v2)
    lx1, lx2 = np.log(x / v1), np.log(x / v2)
    e1, e2 = r / math.sqrt(v1), r / math.sqrt(v2)
    lh1 = rg.rgarch_suz(th, lx1, 500)
    lh2 = rg.rgarch_suz(th2, lx2, 500, lh0=lc2)
    assert np.allclose(lh1 + math.log(v1), lh2 + math.log(v2), rtol=0, atol=1e-10)
    f1, _ = rg.rgarch_nll_grad(th, e1, lx1)
    f2, _ = rg.rgarch_nll_grad(th2, e2, lx2, lh0=lc2)
    assert f2 - f1 == pytest.approx(0.5 * 500 * lc2, rel=1e-9)     # z ve ölçüm artığı AYNI; yalnız Jacobian
    # CAViaR: birim r1 = x/sd1 → r2 = r1·c, c = sd1/sd2; VaR yolu c katına çıkar
    rb = np.random.default_rng(8).standard_normal(300)
    thc = np.array([0.05, 0.9, 0.12])
    c = math.sqrt(v1 / v2)
    thc2 = rg.olcek_cevir("caviar_sav", thc, v1, v2)
    assert np.allclose(native.caviar_yol("sav", rb * c, thc2, 1.5 * c), c * native.caviar_yol("sav", rb, thc, 1.5),
                       rtol=1e-12)


def test_olcek_cevir_kenarlar():
    th = np.array([0.05, 0.08, 0.9])
    for v1, v2 in ((0.0, 1.0), (1.0, -1.0), (1.0, 1.0)):
        assert np.array_equal(rg.olcek_cevir("garch", th, v1, v2), th)
    assert np.array_equal(rg.olcek_cevir("bilinmeyen", th, 1.0, 4.0), th)
    k = rg.olcek_cevir("garch", th, 1.0, 4.0)
    k[1] = 99.0
    assert th[1] == 0.08                                           # kopya döner, girdi değişmez


def _rejim_serisi(n=1100, tohum=9):
    """Oynaklığı ortada 4 katına çıkan GARCH serisi (pencereler arası ölçek değişir)."""
    rng = np.random.default_rng(tohum)
    s2, r = 1.0, np.empty(n)
    for t in range(n):
        r[t] = math.sqrt(s2) * rng.standard_normal()
        s2 = 0.05 + 0.08 * r[t] ** 2 + 0.9 * s2
    olcek = np.where(np.arange(n) < n // 2, 0.008, 0.032)
    return r * olcek


@pytest.mark.parametrize("model", ["garch", "egarch", "gjr_t"])
def test_bulgu_192_1_yedek_parametre_yeni_pencerenin_olceginde(monkeypatch, model):
    """İlk uydurmadan sonra hepsi başarısız → her blok AYNI ham-ölçek modeliyle süzülmeli (çevrilmemiş θ değil)."""
    r = _rejim_serisi()
    w, rr = 300, 100
    ilk = _ilk_basari_sonra_basarisiz(monkeypatch, "hizli_uydur")
    t = rg.kayan_tahmin(r, pencere=w, yeniden=rr, modeller=(model,))
    d = t["modeller"][model]
    assert d["n_basarisiz"] == d["n_uydurma"] - 1
    taban = model[:-2] if model.endswith("_t") else model
    var1 = float(r[:w].var())
    th_ham = rg.olcek_cevir(model, ilk[model]["theta"], var1, 1.0)
    for s in range(w + rr, r.size, rr):
        e = min(s + rr, r.size)
        pen = r[s - w:s]
        ref = native.garch_suz(taban, r[s - w:e] - pen.mean(), th_ham[:native._K[taban]], float(pen.var()))
        assert np.allclose(d["sigma2"][s - w:e - w], ref[w:w + (e - s)], rtol=1e-8), s
    monkeypatch.undo()
    monkeypatch.setattr(rg, "olcek_cevir", lambda m, th, a, b: np.array(th, dtype=float))   # eski davranış
    _ilk_basari_sonra_basarisiz(monkeypatch, "hizli_uydur")
    eski = rg.kayan_tahmin(r, pencere=w, yeniden=rr, modeller=(model,))["modeller"][model]["sigma2"]
    assert np.nanmax(np.abs(eski / d["sigma2"] - 1.0)) > 0.05     # test ölçek farkını gerçekten görüyor


def test_bulgu_192_1_realized_garch_yedegi(monkeypatch):
    r, x = _realized_garch_sim(1000, tohum=12)
    x[600:] *= 9.0                                                 # RV düzeyi kayar → pencere ölçeği değişir
    r[600:] *= 3.0
    w, rr = 300, 100
    ilk = _ilk_basari_sonra_basarisiz(monkeypatch, "rgarch_uydur")
    d = rg.kayan_tahmin(r, pencere=w, yeniden=rr, modeller=("rgarch",), rv=x)["modeller"]["rgarch"]
    assert d["n_basarisiz"] == d["n_uydurma"] - 1
    v1 = float(r[:w].var())
    th_ham = rg.olcek_cevir("rgarch", ilk["rgarch"]["theta"], v1, 1.0)
    for s in range(w + rr, r.size, rr):
        e = min(s + rr, r.size)
        v0 = float(r[s - w:s].var())
        lh = rg.rgarch_suz(th_ham, np.log(x[s - w:e]), e - (s - w), lh0=math.log(v0))
        assert np.allclose(d["sigma2"][s - w:e - w], np.exp(lh[w:w + (e - s)]), rtol=1e-8), s


def test_bulgu_192_1_caviar_yedegi_cevrilir(monkeypatch):
    r = _rejim_serisi(900, tohum=4)
    w, rr = 300, 100
    _ilk_basari_sonra_basarisiz(monkeypatch, "caviar_uydur")
    cagri = []
    gercek = rg.olcek_cevir

    def casus(m, th, a, b):
        cagri.append((m, a, b))
        return gercek(m, th, a, b)
    monkeypatch.setattr(rg, "olcek_cevir", casus)
    rg.kayan_tahmin(r, pencere=w, yeniden=rr, modeller=("caviar_sav",))
    sd1 = float(r[:w].std())
    beklenen = [("caviar_sav", sd1 * sd1, float(r[:s].std()) ** 2) for s in range(w + rr, r.size, rr)]
    for b in beklenen:
        assert sum(1 for c in cagri if c[0] == b[0] and c[1] == pytest.approx(b[1]) and c[2] == pytest.approx(b[2])) \
            == len(rg.SEVIYELER)


def _egarch_sim(n, w=-0.01, a=-0.06, g=-0.15, b=0.98, tohum=0):
    """Kaldıraçlı EGARCH: α < 0, γ < 0 (negatif şok σ'yı artırır, pozitif düşürür; hisse endekslerinde olağan)."""
    rng = np.random.default_rng(tohum)
    ls, ez, out = w / (1 - b), math.sqrt(2 / math.pi), np.empty(n)
    for t in range(n):
        z = rng.standard_normal()
        out[t] = math.exp(0.5 * ls) * z
        ls = w + a * (abs(z) - ez) + g * z + b * ls
    return out


def _birim(e):
    return (e - e.mean()) / e.std()


PATOLOJIK = np.array([-0.015, -0.113, 0.067, 0.9985])          # TLT EGARCH-t 2020-03 uydurması (α < −|γ|)


def test_egarch_lyapunov_formulu():
    z = np.array([0.5, -1.0, 2.0, -0.2])
    a, g, b = 0.1, -0.08, 0.95
    beklenen = np.mean(np.log(np.abs(b - 0.5 * (a * np.abs(z) + g * z))))
    assert qm.egarch_lyapunov(a, g, b, z) == pytest.approx(beklenen, rel=1e-14)
    assert qm.egarch_lyapunov(0.0, 0.0, 0.9, z) == pytest.approx(math.log(0.9), rel=1e-14)   # şoksuz: log β
    assert qm.egarch_lyapunov(0.1, 0.0, 0.9, []) == math.inf
    assert qm.egarch_lyapunov(0.1, 0.0, 0.9, [np.nan]) == math.inf


def test_iki_suzgec_ayni_lyapunovu_verir_patolojik_theta_tersinemez():
    e = _birim(np.random.default_rng(0).standard_t(5, 500))
    iyi = np.array([0.0, 0.1, -0.08, 0.95])
    for th in (iyi, PATOLOJIK):
        assert rg.egarch_lyapunov(th, e) == pytest.approx(qm._egarch_lyap_birim(th, e), rel=1e-12)
    assert rg.egarch_lyapunov(iyi, e) < 0.0 < rg.egarch_lyapunov(PATOLOJIK, e)


def test_bulgu_192_2_kaldirac_serbest_ama_suzgec_tersinir():
    """α < 0 yasaklanmaz (α ≥ 0 sınırı TSLA'da %99 ihlali %1,89 → %4,18 yapıyordu); kabul edilen her uydurma
    tersinirdir."""
    alfa = []
    for tohum in range(4):
        e = _birim(_egarch_sim(500, tohum=tohum))
        for m in ("egarch", "egarch_t"):
            fit = rg.hizli_uydur(m, e)
            assert fit is not None, (m, tohum)
            assert rg.egarch_lyapunov(fit["theta"], e) < 0.0, (m, tohum)
            alfa.append(fit["theta"][1])
    assert min(alfa) < 0.0


def test_egarch_arama_kutusu_gauss_serbest_t_alfa_negatif_degil():
    assert rg._egarch_sinir([])[1] == (-2.0, 2.0)
    assert rg._egarch_sinir([rg.NU_SINIR])[1] == (0.0, 2.0) and rg._egarch_sinir([rg.NU_SINIR])[-1] == rg.NU_SINIR


def _sahte_sonuc(x, fun=-1e6):
    from scipy.optimize import OptimizeResult
    return OptimizeResult(x=np.array(x, dtype=float), fun=fun, success=True)


@pytest.mark.parametrize("model", ["egarch", "egarch_t"])
def test_bulgu_192_2_tersinemez_optimum_kararli_qmle_gecer(monkeypatch, model):
    e = _birim(np.random.default_rng(1).standard_t(6, 500))
    pat = np.append(PATOLOJIK, 8.0) if model.endswith("_t") else PATOLOJIK
    monkeypatch.setattr(rg, "_tek_uydur", lambda m, eps, x0: _sahte_sonuc(pat))   # kısıtsız optimum hep patolojik
    fit = rg.hizli_uydur(model, e)
    assert fit is not None and fit["kararli_qml"] is True
    assert rg.egarch_lyapunov(fit["theta"], e) <= -rg.EGARCH_LYAP_PAY + 1e-6
    monkeypatch.undo()
    gercek = rg.hizli_uydur(model, e)
    assert gercek is not None and gercek["kararli_qml"] is False


def test_panel_egarch_tersinir_adayi_ya_da_kararli_qml(monkeypatch):
    r = _egarch_sim(600, tohum=2) * 0.01
    normal = qm.egarch_fit(r)
    assert normal["tersinir"] is True and normal["kararli_qml"] is False and normal["lyapunov"] < 0
    gercek_min = qm.minimize

    def sahte(f, x0, *a, method=None, **kw):
        if method == "L-BFGS-B":
            return _sahte_sonuc(PATOLOJIK)                     # tüm kısıtsız adaylar tersinemez
        return gercek_min(f, x0, *a, method=method, **kw)
    monkeypatch.setattr(qm, "minimize", sahte)
    k = qm.egarch_fit(r)
    assert k["tersinir"] is True and k["kararli_qml"] is True and k["lyapunov"] <= -qm._EGARCH_LYAP_PAY + 1e-6

    def hep_patolojik(f, x0, *a, method=None, **kw):
        return _sahte_sonuc(PATOLOJIK)
    monkeypatch.setattr(qm, "minimize", hep_patolojik)
    b = qm.egarch_fit(r)
    assert b is not None and b["tersinir"] is False and b["lyapunov"] > 0     # bayraklı döner, gizlenmez


# ---------------------------------------------------------------------------
# 3) Nedensellik, determinizm, değer
# ---------------------------------------------------------------------------
def test_rv_modelleri_nedensel():
    r, x = _realized_garch_sim(900, tohum=21)
    a = rg.kayan_tahmin(r, pencere=500, yeniden=50, modeller=rg.RV_MODELLER, rv=x)
    t = 700
    r2, x2 = r.copy(), x.copy()
    r2[t] = -abs(r[t]) * 40.0 - 0.1
    x2[t] *= 50.0
    b = rg.kayan_tahmin(r2, pencere=500, yeniden=50, modeller=rg.RV_MODELLER, rv=x2)
    i = t - 500
    for ad in rg.RV_MODELLER:
        for alan in ("sigma2",):
            va, vb = a["modeller"][ad][alan], b["modeller"][ad][alan]
            assert np.array_equal(va[: i + 1], vb[: i + 1], equal_nan=True), f"{ad}: t gününün tahmini r[t]/RV[t]'yi görüyor"
            assert not np.array_equal(va[i + 1:], vb[i + 1:]), ad
        va, vb = a["modeller"][ad]["var"][0.01], b["modeller"][ad]["var"][0.01]
        assert np.array_equal(va[: i + 1], vb[: i + 1], equal_nan=True), ad
        assert np.isfinite(va[30:]).all(), ad                      # HAR yalnız ilk 22 günü (aylık ortalama) kaybeder


def test_rv_yoksa_rv_modelleri_kosmaz_uzunluk_ve_sifir_rv():
    r, x = _realized_garch_sim(700, tohum=3)
    t = rg.kayan_tahmin(r, pencere=500, yeniden=50)
    assert set(t["modeller"]) == set(rg.MODELLER) and not set(rg.RV_MODELLER) & set(t["modeller"])
    with pytest.raises(ValueError):
        rg.kayan_tahmin(r, pencere=500, yeniden=50, rv=x[:-1])
    x2 = x.copy()
    x2[[100, 101, 550]] = 0.0                                      # ölçülemedi → NaN, ileri taşınır
    x2[200] = -1.0
    t2 = rg.kayan_tahmin(r, pencere=500, yeniden=50, modeller=rg.RV_MODELLER, rv=x2)
    for ad in rg.RV_MODELLER:
        assert np.isfinite(t2["modeller"][ad]["sigma2"]).mean() > 0.95, ad


def test_geri_test_rv_ile_alanlar_ve_determinizm():
    r, x = _realized_garch_sim(1100, tohum=23)
    s1 = rg.geri_test(r, pencere=500, yeniden=63, mcs_b=200, rv=x)
    s2 = rg.geri_test(r, pencere=500, yeniden=63, mcs_b=200, rv=x)
    assert s1["modeller"] == s2["modeller"] and s1["mcs"] == s2["mcs"]
    m = s1["modeller"]
    assert set(m) == set(rg.TUM_MODELLER)
    assert 0.0 < m["rgarch"]["kalicilik_ort"] < rg.RGARCH_KALICILIK_MAX and "kalicilik_ort" not in m["har"]
    for ad in rg.RV_MODELLER:
        assert m[ad]["z2"]["p_sim"] is not None and m[ad]["fz0"] is not None and m[ad]["var_99"]["dq"] is not None
        assert ad in s1["mcs"]["fz0"]["p"] and ad in s1["mcs"]["tick"]["p"]
        # σ² MCS'sine yalnız ölçek tabanı girer (Tur-193: *_evt'nin σ²'si tabanıyla aynı kolon)
        assert (ad in s1["mcs"]["qlike"]["p"]) == (ad in rg.RV_TABAN)


def test_bilgilendirici_rv_qlike_te_gunluk_garchi_gecer():
    """Gerçek varyans Realized GARCH DGP'sinden: RV'yi gören modeller ertesi günün varyansını daha iyi tahmin eder."""
    r, x = _realized_garch_sim(1800, tohum=31)
    t = rg.kayan_tahmin(r, pencere=500, yeniden=50, modeller=("garch",) + rg.RV_MODELLER, rv=x)
    q = {ad: np.nanmean(rg.kayiplar(t["gercek"], t["modeller"][ad]["sigma2"])["qlike"])
         for ad in ("garch",) + rg.RV_MODELLER}
    assert q["rgarch"] < q["garch"] and q["har"] < q["garch"], q
    s2 = t["modeller"]["har"]["sigma2"]
    ok = np.isfinite(s2)
    assert abs(np.mean(s2[ok]) / np.mean(x[500:][ok]) - 1.0) < 0.04   # log-normal düzeltmesi: düzey yansız


# ---------------------------------------------------------------------------
# 4) Bağlantı
# ---------------------------------------------------------------------------
def _rv_seri(n=1150):
    r, x = _realized_garch_sim(n, tohum=41)
    idx = pd.bdate_range("2021-01-04", periods=n)
    return pd.DataFrame({"getiri": r, "rv_top": x}, index=idx)


def _istemci():
    from fastapi.testclient import TestClient

    from nihai.web.web_dashboard import app
    return TestClient(app)


def test_uc_gun_ici_kipi(monkeypatch):
    monkeypatch.setattr(gr, "gunluk_seri", lambda sym: _rv_seri())
    aq._geritest_onbellek.cache_clear()
    c = _istemci()
    yan = c.get("/api/quant/var_geritest?symbol=XYZ&pencere=500&yeniden=63&gun_ici=true")
    if yan.status_code in (401, 403):
        pytest.skip("uç token istiyor (Tur-132 kimliksiz GET koruması)")
    d = yan.json()
    assert d["ok"], d
    assert d["kaynak"] == "sip_1m_yerel" and d["rv_ozet"]["gun"] == 1150 and d["rv_ozet"]["eksik_rv_gun"] == 0
    m = {x["ad"]: x for x in d["modeller"]}
    assert set(m) == set(rg.TUM_MODELLER)
    assert m["har"]["etiket"] == "HAR-RV (FHS)" and m["rgarch"]["etiket"] == "Realized GARCH (FHS)"
    assert m["rgarch"]["kalicilik_ort"] is not None and m["har"]["kalicilik_ort"] is None
    assert m["har"]["mcs_qlike_p"] is not None and set(d["seri"]["var99"]) == set(rg.TUM_MODELLER)
    assert d["bitis"] == str(_rv_seri().index[-1])[:10]            # tarih ekseni deponun günleri


def test_uc_gun_ici_nedenli_ret(monkeypatch):
    monkeypatch.setattr(gr, "gunluk_seri", lambda sym: None)
    aq._geritest_onbellek.cache_clear()
    c = _istemci()
    yan = c.get("/api/quant/var_geritest?symbol=YOKSUM&gun_ici=true")
    if yan.status_code in (401, 403):
        pytest.skip("uç token istiyor")
    d = yan.json()
    assert d["ok"] is False and d["gun_ici"] is True and "SIP" in d["reason"]
    d2 = c.get("/api/quant/var_geritest?symbol=SPY&interval=1h&gun_ici=true").json()
    assert d2["ok"] is False and "1d" in d2["reason"]

    def patla(sym):
        raise OSError("disk")
    monkeypatch.setattr(gr, "gunluk_seri", patla)
    d3 = c.get("/api/quant/var_geritest?symbol=SPY&gun_ici=true").json()
    assert d3["ok"] is False                                       # depo hatası sekmeyi düşürmez


def test_vol_ucu_egarch_tersinirligini_tasir(monkeypatch):
    class P:
        def get_bars(self, sym, interval, lb):
            c = 100 * np.exp(np.cumsum(_egarch_sim(450, tohum=5) * 0.01))
            idx = pd.bdate_range("2023-01-02", periods=c.size)
            return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)
    monkeypatch.setattr(aq, "_provider", lambda: P())
    yan = _istemci().get("/api/quant/vol?symbol=XYZ&interval=1d&lookback=400")
    if yan.status_code in (401, 403):
        pytest.skip("uç token istiyor")
    eg = yan.json()["asym"]["egarch"]
    assert eg["tersinir"] is True and eg["lyapunov"] < 0 and eg["kararli_qml"] in (True, False)


def test_katalog_tur192_formulleri():
    risk = next(x for x in aq._CATALOG if x["id"] == "risk")
    for f in ("har_ozellik", "rgarch_nll_grad", "rgarch_uydur", "olcek_cevir"):
        assert f"risk_geritest.{f}" in risk["formul"] and hasattr(rg, f)
    assert "gun_ici_rv.gunluk_seri" in risk["formul"]


def test_pano_gun_ici_secenegi():
    assert 'id="qm-bt-gunici"' in HTML and "gun_ici=true" in HTML
    for ad in rg.RV_MODELLER:
        assert f'<option value="{ad}">' in HTML
    for alan in ("d.rv_ozet", "sat.kalicilik_ort", "rv_ozet.eksik_rv_gun", "a.egarch.tersinir === false",
                 "a.egarch.kararli_qml"):
        assert alan in HTML, alan


def test_ingilizce_sozlukte_tur192_eksigi_yok():
    from tools import pano_i18n
    eksik = [k for k in pano_i18n.eksikler() if any(s in k for s in ("Gün içi", "gün içi", "HAR", "Realized", "SIP",
                                                                     "RV ", "kalıcılığı", "TERSİNEMEZ", "kararlı QML"))]
    assert eksik == []
