"""Tur-118 kilidi: "önce hesapla" ölçümünün dürüstlüğü — özellikler geleceği görmez, hedefler aynı gün içinde ve doğru
yönde tanımlı, küme `veri_yukle`nin %80/%20 bölmesine birebir denk gelir, tarih bölmesi purge bırakır."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import tur118_hesap as T


def _bar1(gun_sayisi: int = 6, tohum: int = 0) -> pd.DataFrame:
    """Sentetik 1 dk normal seans barları (14:30–20:59 UTC, 390 dk/gün)."""
    rng = np.random.default_rng(tohum)
    zaman = []
    for g in pd.bdate_range("2024-01-02", periods=gun_sayisi):
        zaman.extend(pd.date_range(g + pd.Timedelta(hours=14, minutes=30), periods=390, freq="1min"))
    n = len(zaman)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0005, "low": np.minimum(o, c) * 0.9995, "close": c,
                         "volume": rng.integers(100, 1000, n).astype(float)}, index=pd.DatetimeIndex(zaman))


def test_bes_dakika_toplama_dogru():
    d = _bar1(1)
    b = T.bes_dakika(d)
    assert len(b) == 78                                                     # 390 dk / 5
    ilk = d.iloc[:5]
    assert b.iloc[0].o == ilk.open.iloc[0] and b.iloc[0].c == ilk.close.iloc[-1]
    assert b.iloc[0].h == ilk.high.max() and b.iloc[0].l == ilk.low.min() and b.iloc[0].v == ilk.volume.sum()


def test_ozellikler_gelecegi_gormez():
    """Son günün ikinci yarısını değiştirmek o andan ÖNCEKİ hiçbir özelliği değiştirmemeli (nedensellik)."""
    d = _bar1(4)
    b = T.bes_dakika(d)
    b2 = b.copy()
    kes = b.index[-30]
    b2.loc[b2.index > kes, ["o", "h", "l", "c"]] *= 1.07
    b2.loc[b2.index > kes, "v"] *= 3
    f1, _ = T.ozellik_hedef(b, None)
    f2, _ = T.ozellik_hedef(b2, None)
    once = f1.index <= kes
    pd.testing.assert_frame_equal(f1[once], f2[once])


def test_hedefler_ayni_gun_ve_dogru_yon():
    b = T.bes_dakika(_bar1(3, tohum=1))
    f, y = T.ozellik_hedef(b, None)
    gun = b["gun"]
    son_h = gun.shift(-T.H) != gun                                          # ufku günü aşan barlar
    assert y.loc[son_h, "yon_1sa"].isna().all() and y.loc[son_h, "oynaklik_artar"].isna().all()
    i = 20
    ileri = np.log(b.c.iloc[i + T.H] / b.c.iloc[i])
    assert y["yon_1sa"].iloc[i] == float(ileri > 0)
    lr = np.log(b.c).diff()
    rv_ileri = np.sqrt((lr.iloc[i + 1:i + 1 + T.H] ** 2).sum())
    assert y["oynaklik_artar"].iloc[i] == float(rv_ileri > f["rv12"].iloc[i])
    assert y["yon_gun_sonu"].iloc[i] == float(np.log(b.groupby("gun")["c"].transform("last").iloc[i] / b.c.iloc[i]) > 0)


def test_tarih_bolmesi_purge_birakir():
    idx = pd.DatetimeIndex(pd.bdate_range("2020-01-01", periods=100)).repeat(3)
    tr, te, kes, son = T.tarih_bolmesi(idx, oran=0.8, purge_gun=5)
    gtr = idx[tr].normalize().unique()
    gte = idx[te].normalize().unique()
    assert len(gtr) == 80 and gtr.max() < pd.Timestamp(kes) and gte.min() > pd.Timestamp(son)
    assert (gte.min() - gtr.max()).days >= 5


def test_kume_veri_yukle_bolmesine_birebir_denk_gelir(tmp_path):
    from research import tur117_colab as C

    rng = np.random.default_rng(3)
    idx = pd.DatetimeIndex(pd.bdate_range("2021-01-01", periods=300)).repeat(10) + pd.to_timedelta(
        np.tile(np.arange(10) * 30, 300), unit="min")
    F = pd.DataFrame(rng.normal(size=(len(idx), len(T.OZELLIKLER))), index=idx, columns=T.OZELLIKLER)
    Y = pd.DataFrame({"oynaklik_artar": (F["rv12"] + rng.normal(size=len(idx)) > 0).astype(float)}, index=idx)
    npz, rapor = T.kume(F, Y, n_tr=800, n_te=200)
    np.savez_compressed(tmp_path / "k.npz", **npz)
    v = C.veri_yukle(str(tmp_path / "k.npz"))
    assert len(v["Xtr"]) == 800 and len(v["Xte"]) == 200 and v["names"] == T.OZELLIKLER
    zt_tr = npz["X"][:800]
    assert np.array_equal(np.asarray(v["ytr"]), npz["y"][:800]) and zt_tr.dtype == np.float32
    assert rapor["lr"]["auc"] > 0.6                                         # yerleştirilmiş işaret ölçülüyor
    with pytest.raises(ValueError):
        T.kume(F, Y, n_tr=700, n_te=200)                                    # %80/%20 değilse reddedilir


def test_on_kayit_ve_hesap_sonuclari_kaynakta():
    kaynak = open(T.__file__, encoding="utf-8").read()
    for parca in ("HESAP-1", "HESAP-2", "HESAP-3", "ÖN-KAYIT — T11", "KAPI", "ÖNSEL BEKLENTİ", "0,784", "0,763"):
        assert parca in kaynak, parca


def test_kalibrasyon_siralamayi_korur_ve_dar_yayilimi_acar():
    """HESAP-5: Platt sıralamayı (AUC) değiştirmez; dar ama bilgili olasılıkta Brier'i sabitin altına indirir."""
    from research import tur118_kalibre as K

    rng = np.random.default_rng(5)
    n = 4000
    y = (rng.random(n) < 0.35).astype(float)
    p = 0.40 + 0.0002 * (1.5 * (y - 0.35) + rng.normal(0, 1, n))             # T11 benzeri: dar, kaymış, sıralaması bilgili
    r = K.degerlendir_kalibrasyon(p[:1600], y[:1600], p[2000:], y[2000:], taban=float(y[:2000].mean()))
    ham, kal = r["ana_ikinci_yari_ham"], r["ana_ikinci_yari_kalibre"]
    assert ham["bss"] < 0.0 < kal["bss"]                                      # ham sabitten kötü, kalibre iyi
    assert kal["auc"] == pytest.approx(ham["auc"], abs=1e-12)                 # sıralama değişmez
    assert kal["p_std"] > 100 * ham["p_std"]


def test_kalibrasyon_on_kayit_ve_sonuc_kaynakta():
    from research import tur118_kalibre as K

    kaynak = open(K.__file__, encoding="utf-8").read()
    assert "ÖN-KAYIT" in kaynak and "HESAP-5 SONUCU" in kaynak and "ANA ölçüt GEÇTİ" in kaynak
    hesap = open(T.__file__, encoding="utf-8").read()
    assert "T11 SONUCU (koşudan sonra)" in hesap and "bf16" in hesap
