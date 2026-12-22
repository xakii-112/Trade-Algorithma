"""Tur-121 — quant hedef-ağırlık kurucusu, EWMAC ailesi, çok varlıklı ETF kolu, salt-okunur plan ucu.

Üç soru: (1) KURUCU DOĞRU MU (nedensellik, infaz zamanı, bağımsız naif simülasyonla eşitlik, tavan sırası, bant,
eksik veride korelasyon), (2) ÖN-KAYIT KORUNUYOR MU (karnenin hükmü, parametrelerin docstring'le aynılığı, teşhisin
hükme dokunmaması, Holm), (3) BAĞLANDI MI ve ANAYASA (plan ucu fail-soft, varsayılanlar karneden, canlı karar/emir
yolu kurucuyu import ETMEZ).
"""
from __future__ import annotations

import ast
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nihai.signals import quant as Q
from nihai.signals import quant_portfoy as QP

ROOT = Path(__file__).resolve().parents[1]


def _panel(T=900, N=6, gec=None, seed=0, trend=None):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=T)
    data = {}
    for j in range(N):
        mu = (trend[j] if trend is not None else 0.0003 * (j - 2))
        r = rng.normal(mu, 0.01 * (1 + j / 3), T)
        c = 100 * np.exp(np.cumsum(r))
        o = c * np.exp(rng.normal(0, 0.003, T))
        df = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.002, "low": np.minimum(o, c) * 0.998,
                           "close": c, "volume": 1e6}, index=idx)
        if gec is not None and j == N - 1:
            df = df.iloc[gec:]
        data[f"S{j}"] = df
    return data, idx


GR = {f"S{j}": ("A" if j < 3 else "B") for j in range(6)}


def _naif(data, ayar, gruplar, bas_ts):
    """Bağımsız DOLAR bazlı simülasyon (adet tutar, özkaynağı fiyatlarla yeniden değerler)."""
    idx, sem, O, C = QP.panel_kur(data)
    t0 = int((idx < bas_ts).sum())
    W, _ = QP.agirlik_serisi(C, ayar, [gruplar[s] for s in sem], bas=t0)
    Cf = pd.DataFrame(C).ffill().to_numpy()
    E, adet, rs = 1.0, np.zeros(len(sem)), []
    for t in range(t0 + 1, len(idx)):
        pc = np.nan_to_num(Cf[t - 1])
        po = np.where(np.isfinite(O[t]), O[t], Cf[t - 1])
        po = np.nan_to_num(po)
        Eo = E + float(np.sum(adet * (po - pc)))
        h = np.where(po > 0, adet * po / Eo, 0.0)
        hedef = np.where(np.isfinite(O[t]), W[t - 1], 0.0)
        yeni = QP.bant_uygula(h, hedef, ayar.bant)
        Eo2 = Eo - ayar.maliyet * float(np.abs(yeni - h).sum()) * Eo
        adet = np.where(po > 0, yeni * Eo2 / np.where(po > 0, po, 1.0), 0.0)
        Ec = Eo2 + float(np.sum(adet * (np.nan_to_num(Cf[t]) - po)))
        rs.append(Ec / E - 1.0)
        E = Ec
    return np.asarray(rs)


# ---------------------------------------------------------------------------------------------------
# 1) KURUCU DOĞRU MU
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ayar", [QP.Ayar(), QP.Ayar(skor="ewmac"), QP.Ayar(uzun_yalniz=False, bant=0.0),
                                  QP.Ayar(bant=0.10, maliyet=0.002)])
def test_simule_bagimsiz_dolar_simulasyonuyla_esit(ayar):
    data, idx = _panel(gec=300)
    k = QP.kos(data, ayar, GR, bas=str(idx[400].date()))
    naif = _naif(data, ayar, GR, idx[400])
    assert k["r"].size == naif.size
    assert float(np.max(np.abs(k["r"].to_numpy() - naif))) < 1e-12


@pytest.mark.parametrize("aile", QP.SKOR_AILELERI)
def test_agirlik_serisi_nedensel(aile):
    """t'den sonraki veriyi bozmak W[:t]'yi DEĞİŞTİRMEMELİ (genişleyen ölçek + EWMA kovaryans geçmişten)."""
    data, _ = _panel()
    _, sem, _, C = QP.panel_kur(data)
    gr = [GR[s] for s in sem]
    W1, _ = QP.agirlik_serisi(C, QP.Ayar(skor=aile), gr)
    C2 = C.copy()
    C2[600:] *= np.exp(np.random.default_rng(9).normal(0, 0.05, C2[600:].shape))
    W2, _ = QP.agirlik_serisi(C2, QP.Ayar(skor=aile), gr)
    assert float(np.max(np.abs(W1[:600] - W2[:600]))) == 0.0
    assert float(np.max(np.abs(W1[600:] - W2[600:]))) > 0.0


def test_infaz_ertesi_acilista_ve_maliyet_dolumda():
    """W[t] t+1 AÇILIŞINDA uygulanır: t+1 gecesi (C_t→O_{t+1}) kazanılmaz, gün içi kazanılır, maliyet dolumda."""
    idx = pd.bdate_range("2020-01-01", periods=5)
    O = np.array([[100.0], [110.0], [121.0], [121.0], [121.0]])
    C = np.array([[100.0], [115.0], [121.0], [121.0], [121.0]])
    W = np.zeros((5, 1))
    W[0, 0] = 1.0
    ayar = QP.Ayar(bant=0.0, maliyet=0.01)
    s = QP.simule(O, C, W, ayar, bas=0)
    assert s["bas"] == 1
    # t=1: gece 100→110 kazanılmaz (pozisyon yok), açılışta %100 alınır (maliyet %1), gün içi 110→115.
    assert s["r"][0] == pytest.approx((1 - 0.01) * (115 / 110) - 1, abs=1e-12)
    assert idx.size == 5


def test_tsmom_skoru_canli_cekirdegin_aynisi():
    data, _ = _panel()
    _, sem, _, C = QP.panel_kur(data)
    sk, sg, _ = QP._sembol_dizileri(C, "tsmom")
    ske, sge, _ = QP._sembol_dizileri(C, "ewmac")
    for j in range(len(sem)):
        s, g = Q.seriler(C[:, j])
        np.testing.assert_array_equal(sk[:, j], s)
        np.testing.assert_array_equal(sg[:, j], g)
        np.testing.assert_array_equal(ske[:, j], QP.ewmac_seri(C[:, j]))   # aile parametresi gerçekten okunuyor
        np.testing.assert_array_equal(sge[:, j], g)                       # σ her ailede çekirdeğin σ'sı
    with pytest.raises(ValueError):
        QP.QA.tekil_seri(C[:, 0], "yok")      # Tur-123: QP.skor_serisi silindi


def test_ewmac_tanim_araligi_ve_yon():
    rng = np.random.default_rng(3)
    yukari = 100 * np.exp(np.cumsum(rng.normal(0.002, 0.01, 800)))
    asagi = 100 * np.exp(np.cumsum(rng.normal(-0.002, 0.01, 800)))
    e1, e2 = QP.ewmac_seri(yukari), QP.ewmac_seri(asagi)
    assert np.isnan(e1[: Q.MIN_BAR]).all() and np.isfinite(e1[Q.MIN_BAR:]).all()
    assert np.nanmin(e1) >= -1.0 and np.nanmax(e1) <= 1.0
    assert np.nanmean(e1[400:]) > 0.2 and np.nanmean(e2[400:]) < -0.2
    rw = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 3000)))
    assert 0.25 < np.nanmean(np.abs(QP.ewmac_seri(rw))) < 0.6     # ölçek: ortalama |skor| ≈ 0,5
    # rejim değişimi: uzun yatay gürültüden sonra sert trend → ham skor geçmiş ortalamanın 2 katını aşar → tavan 1
    rejim = 100 * np.exp(np.cumsum(np.r_[rng.normal(0, 0.01, 900), rng.normal(0.01, 0.01, 200)]))
    er = QP.ewmac_seri(rejim)
    assert np.nanmax(er) == 1.0 and np.nanmin(er) >= -1.0


def test_hedef_agirlik_sigma_hedefini_tutturur():
    rng = np.random.default_rng(5)
    n = 8
    A = rng.normal(size=(n, n))
    R = np.corrcoef(A @ A.T + n * np.eye(n))
    sg = rng.uniform(0.005, 0.02, n)
    sk = rng.uniform(0.1, 1.0, n)
    ayar = QP.Ayar(isim_tavani=10.0, grup_tavani=0.0, brut_tavan=100.0)
    w, b = QP.hedef_agirlik(sk, sg, R, ayar)
    Sig = np.outer(sg, sg) * R
    assert math.sqrt(w @ Sig @ w) * math.sqrt(252) == pytest.approx(0.15, rel=1e-9)
    assert b["baglayan"] == []
    oran = w / (sk / sg)
    assert np.allclose(oran, oran[0])                  # ağırlık ∝ skor/σ


def test_tavan_sirasi_ve_yeniden_kaldirac_yok():
    R = np.eye(4)
    sg = np.array([0.001, 0.01, 0.01, 0.01])            # ilk enstrüman çok sakin → isim tavanına dayanır
    sk = np.ones(4)
    w, b = QP.hedef_agirlik(sk, sg, R, QP.Ayar(grup_tavani=0.0), gruplar=["a", "b", "b", "b"])
    assert "isim" in b["baglayan"] and np.all(np.abs(w) <= 0.25 + 1e-12)
    assert b["sigma_sonra"] < 0.15                      # tavan sonrası yeniden kaldıraç YOK
    w2, b2 = QP.hedef_agirlik(np.ones(4), np.full(4, 0.002), R, QP.Ayar(isim_tavani=1.0, grup_tavani=0.75),
                              gruplar=["a", "b", "b", "b"])
    assert "grup:b" in b2["baglayan"] and float(np.abs(w2[1:]).sum()) == pytest.approx(0.75)
    w3, b3 = QP.hedef_agirlik(np.ones(4), np.full(4, 0.0005), R, QP.Ayar(isim_tavani=5.0, grup_tavani=0.0))
    assert "brut" in b3["baglayan"] and float(np.abs(w3).sum()) == pytest.approx(2.0)


def test_uzun_yalniz_ve_grup_bazli_uzun_yalniz():
    R = np.eye(4)
    sg = np.full(4, 0.01)
    sk = np.array([1.0, -1.0, 1.0, -1.0])
    w, _ = QP.hedef_agirlik(sk, sg, R, QP.Ayar())
    assert w[1] == 0.0 and w[3] == 0.0 and w[0] > 0
    w2, _ = QP.hedef_agirlik(sk, sg, R, QP.Ayar(uzun_yalniz=False, uzun_yalniz_gruplar=("H",)),
                             gruplar=["H", "H", "E", "E"])
    assert w2[1] == 0.0 and w2[3] < 0.0               # hisse grubu uzun-yalnız, ETF grubu kısa olabilir
    w3, _ = QP.hedef_agirlik(np.array([np.nan, 1.0, 1.0, 1.0]), np.array([0.01, np.nan, 0.01, 0.0]), R, QP.Ayar())
    assert w3[0] == 0.0 and w3[1] == 0.0 and w3[3] == 0.0 and w3[2] > 0


def test_bant_semantigi():
    h = np.array([0.10, 0.10, 0.10, 0.10, -0.05, 0.08])
    w = np.array([0.11, 0.20, 0.05, 0.00, 0.10, 0.10])
    y = QP.bant_uygula(h, w, 0.25)
    assert y[0] == 0.10                                 # band içinde: işlem yok
    assert y[1] == pytest.approx(0.15)                  # altında: alt kenara (0,20 − 0,05)
    assert y[2] == pytest.approx(0.0625)                # üstünde: üst kenara (0,05 + 0,0125)
    assert y[3] == 0.0                                  # hedef 0 → tam çıkış
    assert y[4] == 0.10                                 # işaret değişimi → tam hedef
    assert y[5] == 0.08                                 # 0,08 ∈ [0,075; 0,125]
    np.testing.assert_array_equal(QP.bant_uygula(h, w, 0.0), w)


def test_ewma_korelasyon_gec_listelenen_enstrumanda_yanliliksiz():
    """İkinci seri birinciyle AYNI, ama 300 gün geç listeleniyor. Normalize ağırlık (S/W) korelasyonu 1 bulur;
    sıfır dolgusu yalnız S'ye girseydi korelasyon ≈ λ^… kadar 1'in altına çekilirdi."""
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 600)
    k = QP.EwmaKorelasyon(2, lam=0.99)
    for t in range(600):
        k.guncelle(np.array([r[t], r[t] if t >= 300 else np.nan]))
    assert k.kor()[0, 1] == pytest.approx(1.0, abs=1e-9)
    k2 = QP.EwmaKorelasyon(2, lam=0.99)
    for t in range(600):
        k2.guncelle(np.array([r[t], np.nan]))
    assert k2.kor()[0, 1] == 0.0                         # ortak geçmiş yok → 0, NaN değil


def test_plan_gun_ici_bari_ve_yetersiz_gecmisi_reddeder():
    data, _ = _panel(T=300)
    saatlik = {s: d.set_axis(pd.date_range("2026-01-05 14:30", periods=len(d), freq="h")) for s, d in data.items()}
    assert QP.plan(saatlik)["neden"] == "GUNLUK_BAR_GEREKLI"
    kisa = {s: d.iloc[:200] for s, d in data.items()}
    assert QP.plan(kisa)["neden"] == "YETERSIZ_GECMIS"
    p = QP.plan(data, QP.Ayar(), GR)
    assert p["hazir"] and p["tarih"] == str(data["S0"].index[-1].date())
    assert p["brut"] == pytest.approx(sum(abs(x["agirlik"]) for x in p["satirlar"]), abs=1e-3)


def test_c_son_kesimi_sonraki_gunu_gostermez():
    data, idx = _panel()
    son = str(idx[700].date())
    k = QP.kos(data, QP.Ayar(), GR, bas=str(idx[400].date()), son=son)
    assert k["r"].index.max() < pd.Timestamp(son)


def test_etf_evreni_abd_hisse_endeksi_tasimaz():
    g = QP.etf_gruplari()
    assert len(g) == 23 and all(v.startswith("ETF_") for v in g.values())
    assert not ({"SPY", "QQQ", "IWM", "DIA"} & set(g))


# ---------------------------------------------------------------------------------------------------
# 2) ÖN-KAYIT KORUNUYOR MU
# ---------------------------------------------------------------------------------------------------
def test_holm_bonferroniden_farkli_ve_siralamaya_bagli():
    from research import tur121_quant_portfoy as T
    assert T.holm({"a": 3.0, "b": 2.0, "c": -1.0}) == {"a": True, "b": True, "c": False}
    # p(b) = 0,0228 ≤ 0,025 (Holm 2. adım) ama > 0,0167 (Bonferroni) → Holm reddeder, Bonferroni etmezdi
    assert T.holm({"a": 3.0, "b": 2.0}) == {"a": True, "b": True}
    assert T.holm({"a": 1.0, "b": 3.0}) == {"a": False, "b": True}
    assert T.holm({"a": None, "b": 2.5}) == {"a": False, "b": True}
    assert T.stouffer([1.0, 2.0, None]) == pytest.approx(3 / math.sqrt(2), abs=1e-3)


def test_olcekli_mdd_sharpe_degistirmez_ve_olcekle_buyur():
    from research import tur121_quant_portfoy as T
    r = pd.Series(np.random.default_rng(2).normal(0.0004, 0.01, 2000))
    m1, m2 = T.olcekli_mdd(r, 0.10), T.olcekli_mdd(r, 0.30)
    assert m1 is not None and m2 is not None and m2 > m1
    vol = r.std(ddof=1) * math.sqrt(252)
    eq = np.cumprod(1 + r.to_numpy())
    ham = float(((np.maximum.accumulate(eq) - eq) / np.maximum.accumulate(eq)).max()) * 100
    assert T.olcekli_mdd(r, vol) == pytest.approx(ham, abs=0.01)


def test_onkayit_parametreleri_ayar_varsayilanlariyla_ayni():
    from nihai.config import CONFIG
    from research import tur121_quant_portfoy as T
    a = QP.Ayar()
    assert (a.hedef_sigma, a.isim_tavani, a.grup_tavani, a.brut_tavan, a.bant, a.uzun_yalniz, a.skor) == \
        (0.15, 0.25, 0.75, 2.0, 0.25, True, "tsmom")
    assert a.maliyet == CONFIG.backtest.stock_slippage_pct
    assert QP.KOR_LAMBDA == 0.99 and QP.EWMAC_CIFTLERI == ((8, 32), (16, 64), (32, 128), (64, 256))
    doc = T.__doc__ or ""
    for parca in ("σ hedefi %15", "isim 0,25 / grup 0,75 / brüt 2,0", "işlem bandı 0,25", "maliyet 0,001",
                  "EWMA 0,99", "C_SON", "Holm"):
        assert parca in doc, parca


KARNE = ROOT / "data" / "tur121_quant_portfoy_karnesi.json"


@pytest.mark.skipif(not KARNE.exists(), reason="karne üretilmemiş")
def test_karne_onkayitli_hukmu_tasir_ve_teshis_hukme_dokunmaz():
    k = json.loads(KARNE.read_text(encoding="utf-8"))
    assert k["hukum"] == {"H1": False, "H2": True, "H3": False}
    assert k["parite"]["tamam"] is True and k["parite"]["fark"] == 0.0
    h1 = k["hipotez"]["H1"]
    assert all(h1["pencere"][p]["i"] for p in ("A", "B", "C", "Z"))       # Sharpe dört pencerede kazandı
    assert h1["pencere"]["Z"]["ii"] is False and h1["pencere_kosulu"] is False   # Z'de ölçekli MDD kaldı
    assert h1["holm"] is True                                               # yani kaldıran PENCERE koşulu
    assert k["hipotez"]["H2"]["pencere_kosulu"] and k["hipotez"]["H2"]["birlesik_z"] > 2.128
    assert all(v["ds"] < 0 for v in k["hipotez"]["H3"]["pencere"].values())
    assert k["c_son"] == "2026-09-26" and k["ayar"]["hedef_sigma"] == 0.15
    t = k.get("teshis_sonradan")
    assert t and "SONRADAN" in t["not"]
    # teşhis (d) T1 H1 kuralını geçerdi — ama hüküm H1=False KALIR (sonradan seçilen kol terfi etmez)
    assert t["d_h1_kurali_T1_bilgi"]["birlesik_z"] > 1.645 and k["hukum"]["H1"] is False


# ---------------------------------------------------------------------------------------------------
# 3) BAĞLANDI MI + ANAYASA
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("hukum,beklenen", [
    ({"H1": False, "H2": True, "H3": False}, ("ewmac", False, "bilgi")),
    ({"H1": True, "H2": False, "H3": True}, ("tsmom", True, "oneri")),
    ({}, ("tsmom", False, "bilgi")),
])
def test_varsayilanlar_karne_hukmune_bagli(tmp_path, monkeypatch, hukum, beklenen):
    p = tmp_path / "k.json"
    p.write_text(json.dumps({"hukum": hukum}), encoding="utf-8")
    monkeypatch.setattr(QP, "KARNE", p)
    monkeypatch.setattr(QP, "KARNE_122", tmp_path / "yok122.json")   # Tur-122 karnesi önceliklidir → yalıt
    v = QP.varsayilanlar()
    assert (v["skor"], v["etf_kolu"], v["kip"]) == beklenen
    monkeypatch.setattr(QP, "KARNE", tmp_path / "yok.json")
    assert QP.varsayilanlar()["kip"] == "bilgi"           # karne yoksa ölçülmemiş = bilgi


class _Gunluk:
    def __init__(self, saatlik=False):
        self.data, _ = _panel(T=700, N=4)
        self.saatlik = saatlik

    def get_bars(self, sym, interval, lookback):
        d = self.data.get(sym)
        if d is None:
            raise RuntimeError("yok")
        if self.saatlik:
            d = d.set_axis(pd.date_range("2025-01-02 14:30", periods=len(d), freq="h"))
        return d.tail(lookback)


class _Olu:
    def get_bars(self, *a, **k):
        raise RuntimeError("sağlayıcı yok")


@pytest.fixture
def uc(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import nihai.web.api_quant as aq
    from nihai.web.web_dashboard import app
    monkeypatch.setattr("nihai.execution.watchlist.partition", lambda n: {"focused": ["S0", "S1", "S2", "S3", "ZZZ"],
                                                                         "broad": []})
    k = tmp_path / "k.json"
    k.write_text(json.dumps({"hukum": {"H1": False, "H2": True, "H3": False}, "uretim": "x", "c_son": "y",
                             "hipotez": {"H1": {"gecti": False, "birlesik_z": 1.9}}, "pencereler": {}}),
                 encoding="utf-8")
    monkeypatch.setattr(QP, "KARNE", k)
    monkeypatch.setattr(QP, "KARNE_122", tmp_path / "yok122.json")
    return aq, TestClient(app)


def test_uc_saglayici_oluyken_fail_soft(uc, monkeypatch):
    aq, client = uc
    monkeypatch.setattr(aq, "_provider", lambda: _Olu())
    r = client.get("/api/quant/trend_portfoy")
    assert r.status_code == 200 and r.json()["ok"] is False and r.json()["reason"]


def test_uc_plan_karne_varsayilaniyla_ve_eksik_sembolu_doldurmadan(uc, monkeypatch):
    aq, client = uc
    monkeypatch.setattr(aq, "_provider", lambda: _Gunluk())
    d = client.get("/api/quant/trend_portfoy").json()
    assert d["ok"] is True and d["kip"] == "bilgi" and d["ayar"]["skor"] == "ewmac" and d["evren"] == "odak"
    assert d["eksik"] == ["ZZZ"] and d["n_sembol"] == 4
    assert {x["sembol"] for x in d["satirlar"]} == {"S0", "S1", "S2", "S3"}
    assert "emir değildir" in d["uyari"] and d["karne"]["hukum"]["H2"] is True
    d2 = client.get("/api/quant/trend_portfoy?skor=tsmom&hedef_sigma=0.10").json()
    assert d2["ayar"]["skor"] == "tsmom" and d2["ayar"]["hedef_sigma"] == 0.10
    assert client.get("/api/quant/trend_portfoy?hedef_sigma=5").json()["ok"] is False


def test_uc_gun_ici_bari_reddeder(uc, monkeypatch):
    aq, client = uc
    monkeypatch.setattr(aq, "_provider", lambda: _Gunluk(saatlik=True))
    d = client.get("/api/quant/trend_portfoy").json()
    assert d["ok"] is False and "GUNLUK_BAR_GEREKLI" in d["reason"]


def _importlar(p: Path) -> set[str]:
    agac = ast.parse(p.read_text(encoding="utf-8"))
    out: set[str] = set()
    for n in ast.walk(agac):
        if isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module)
            out.update(f"{n.module}.{a.name}" for a in n.names)
        elif isinstance(n, ast.Import):
            out.update(a.name for a in n.names)
    return out


def test_canli_karar_ve_emir_yolu_kurucuyu_import_etmez():
    """Kurucu bu turda PLAN'dır: H1 geçmedi, canlı emir yolu değişmedi. execution/risk/strateji import ederse
    kanıt kapısını geçmemiş bir kurgu karar yoluna sızmış olur."""
    dosyalar = list((ROOT / "nihai" / "execution").glob("*.py")) + list((ROOT / "nihai" / "risk").glob("*.py")) + \
        [ROOT / "nihai" / "signals" / "strategy.py"]
    for p in dosyalar:
        assert not any("quant_portfoy" in m for m in _importlar(p)), p.name
    assert "nihai.signals.quant_portfoy" in _importlar(ROOT / "nihai" / "web" / "api_quant.py") or \
        any("quant_portfoy" in m for m in _importlar(ROOT / "nihai" / "web" / "api_quant.py"))


def test_belgelenen_cli_bayraklari_argparse_ta_var():
    src = (ROOT / "research" / "tur121_quant_portfoy.py").read_text(encoding="utf-8")
    for a in ("indir", "parite", "kurucu", "rapor", "teshis", "ozet"):
        assert f'"{a}"' in src
    qsrc = (ROOT / "nihai" / "signals" / "quant_portfoy.py").read_text(encoding="utf-8")
    for b in ("--evren", "--skor", "--uzun-kisa", "--indir"):
        assert f'"{b}"' in qsrc


def test_ewmac_bos_dilim_uyarisi_uretmez():
    """Regresyon: ilk sürüm np.nanmean ile tüm çiftleri NaN olan barda RuntimeWarning basıyordu."""
    import warnings
    src = (ROOT / "nihai" / "signals" / "quant_portfoy.py").read_text(encoding="utf-8")
    assert "np.nanmean(np.vstack(ciftler)" not in src
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        QP.ewmac_seri(100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 400))))


def test_bant_kollari_ayni_simulatorde():
    """BİLGİ kollarının ayarı ön-kayıtlı varsayılandan TEK alanla ayrılır (tek değişken ilkesi)."""
    from research import tur121_quant_portfoy as T
    a = QP.Ayar()
    for ad, ay in T.kollar_u1().items():
        fark = {k for k in a.__dict__ if getattr(a, k) != getattr(ay, k)}
        if ad == "T0":
            assert fark == set()
        elif ad == "T0_uk":
            assert fark == {"uzun_yalniz"}
        else:
            assert len(fark) == 1, (ad, fark)
    assert replace(a, skor="ewmac") == T.kollar_u1()["T1"]
