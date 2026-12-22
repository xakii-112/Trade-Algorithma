"""Tur-183 — yeni bilgiler NEDENSEL mi (t'den sonraki barlar değişince t'deki değer değişmez), tanımlar doğru mu, kural."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from research import tur183_yeni_bilgi as Y


def _barlar(gun_sayisi: int = 30, tohum: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(tohum)
    parca = []
    for g in pd.bdate_range("2024-01-02", periods=gun_sayisi):
        ts = pd.date_range(g + pd.Timedelta(hours=14, minutes=30), periods=78, freq="5min")
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 78)))
        o = np.r_[c[0], c[:-1]]
        parca.append(pd.DataFrame({"o": o, "h": np.maximum(o, c) * 1.001, "l": np.minimum(o, c) * 0.999, "c": c,
                                   "v": rng.integers(100, 1000, 78).astype(float)}, index=ts))
    b = pd.concat(parca)
    b["gun"] = b.index.normalize()
    return b


def test_yeni_bilgiler_nedensel() -> None:
    b = _barlar()
    spy = _barlar(tohum=1)
    t = b.index[20 * 78 + 40]                       # 21. gün, 40. bar
    once = Y.yeni_bilgiler(b, spy).loc[t]
    b2, spy2 = b.copy(), spy.copy()
    sonra = b2.index > t
    b2.loc[sonra, ["o", "h", "l", "c"]] *= 1.5       # geleceği boz
    b2.loc[sonra, "v"] *= 7
    spy2.loc[spy2.index > t, ["o", "h", "l", "c"]] *= 0.5
    simdi = Y.yeni_bilgiler(b2, spy2).loc[t]
    pd.testing.assert_series_equal(once, simdi)


def test_mevsim_bugunu_haric_tutar() -> None:
    b = _barlar()
    gun21 = b["gun"].unique()[20]
    t = b.index[20 * 78 + 30]
    once = Y.mevsim(b).loc[t]
    b2 = b.copy()
    bugun = b2["gun"] == gun21
    b2.loc[bugun & (b2.index > b2.index[20 * 78 + 5]), ["o", "h", "l", "c"]] *= 1.3   # bugünün geri kalanı
    assert Y.mevsim(b2).loc[t] == pytest.approx(once, nan_ok=True)
    assert np.isfinite(once)


def test_mevsim_gunun_son_saatinde_tanimsiz() -> None:
    b = _barlar()
    bar_no = b.groupby("gun").cumcount()
    m = Y.mevsim(b)
    assert m[bar_no >= 78 - Y.UFUK + 1].isna().all()     # ileri pencere ertesi güne taşar → hedef gibi tanımsız
    panel = (bar_no >= 12) & (bar_no < 78 - Y.UFUK) & (b["gun"] >= b["gun"].unique()[10])   # panelin kullandığı barlar
    assert m[panel].notna().all()


def test_mevsim_en_az_gun_ister() -> None:
    b = _barlar(gun_sayisi=12)
    m = Y.mevsim(b)
    ilk10 = m[b["gun"].isin(b["gun"].unique()[:10])]
    assert ilk10.isna().all()                       # en az 10 ÖNCEKİ gün yok
    assert m[b["gun"] == b["gun"].unique()[10]].notna().any()


def test_saat_ici_duz_oynaklikta_bire_yakin() -> None:
    b = _barlar(gun_sayisi=5)
    b["c"] = 100 * np.exp(np.arange(len(b)) * 0.001)   # her barda aynı getiri → rv oranları tam 1
    s = Y.saat_ici(b).iloc[20:]
    assert np.allclose(s["rv3_oran"], 1.0) and np.allclose(s["rv6_oran"], 1.0)


def test_sifira_bolme_nan() -> None:
    b = _barlar(gun_sayisi=2)
    b["c"] = 100.0
    b["v"] = 0.0
    s = Y.saat_ici(b)
    assert s.iloc[20:][["rv3_oran", "rv6_oran", "hacim6_oran"]].isna().all().all()
    assert not np.isinf(s.to_numpy(float)).any()


@pytest.mark.parametrize(("fark", "alt", "beklenen"), [
    (0.003, 0.0001, "TARAMA_GECTI"), (0.004, 0.0, "TARAMA_KALDI"), (0.0029, 0.001, "TARAMA_KALDI"),
    (-0.01, -0.02, "TARAMA_KALDI"), (math.nan, 0.0, "OLCULEMEDI")])
def test_kural(fark: float, alt: float, beklenen: str) -> None:
    assert Y.t183_hukmu(fark, alt) == beklenen


def test_ic_bolme_zaman_sirali_ve_arindirmali() -> None:
    g = pd.DatetimeIndex(np.repeat(pd.bdate_range("2024-01-02", periods=100), 3))
    uy, v = Y.ic_bolme(g)
    assert uy.sum() == 80 * 3 and v.sum() == 15 * 3
    assert g[uy].max() < g[v].min()
    assert not (uy & v).any()
