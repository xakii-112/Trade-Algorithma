"""test_tur123_quant_baglama.py — boşta kalan quant modellerinin bağlanması + ölü kodun temizliği (Tur-123).

Dört soru:

  1) **Bağlandı mı?** Heston/Merton/Amerikan put → opsiyon paneli; SABR + Heston kalibrasyonu → gülümseme;
     Hill + Merton + LPPLS → risk; çıpalanmış VWAP + TPO → Emir Akışı; CPCV → `research.purged_cv`.
     Her köprünün ÜRETİM çağıranı (uç / pano / CLI) var mı? (Tur-37: çağrılmayan modül ölçülmez.)
  2) **Doğru mu?** Her köprü bilinen bir özdeşliğe ya da diferansiyel bir karşılaştırmaya bağlanır:
     Amerikan ≥ Avrupa, r = 0'da prim ≈ ızgara hatası, ξ → 0'da Heston = BS, ρ'nun işareti eğimi çevirir,
     SABR kendi ürettiği gülümsemeyi geri kazanır, AVWAP elle hesaplanan formüle eşit, CPCV patikaları
     her grubu tam bir kez kapsar.
  3) **Ölçüm yokluğu dürüst mü?** LPPLS sınıra yapışınca "okunur" DEĞİL (BULGU-123-1); LSMC vadeyi
     kırpmaz, aralık dışında None + neden; hesaplanamayan blok None (uydurma sayı yok).
  4) **Varsayılan bit-denk mi?** `purged_cv` `--cpcv` verilmeden CPCV yolunu hiç çağırmaz.
"""

from __future__ import annotations

import datetime
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import nihai.web.api_quant as aq
from nihai.ai import econophysics as ep
from nihai.ai import options_math as om
from nihai.ai import quant_math as qm
from nihai.data import orderflow as O
from nihai.web.web_dashboard import app

KOK = Path(__file__).resolve().parents[1]
HTML = (KOK / "nihai" / "web" / "web_dashboard.html").read_text(encoding="utf-8")
client = TestClient(app)


# ---------------------------------------------------------------------------
# 0) Ölü kod gerçekten silindi (çağıransız yardımcılar)
# ---------------------------------------------------------------------------
def test_cagiransiz_yardimcilar_silindi():
    from nihai.signals import quant as Q
    from nihai.signals import quant_portfoy as QP
    assert not hasattr(Q, "durum") and not hasattr(Q, "hedef_agirlik")
    assert not hasattr(QP, "skor_serisi")
    # Tek kaynak yerinde: aile serisi hâlâ quant_aileler'den
    assert hasattr(QP.QA, "tekil_seri")


# ---------------------------------------------------------------------------
# 1) LPPLS sınır kapısı (BULGU-123-1)
# ---------------------------------------------------------------------------
def test_lppls_sinirda_birim():
    lo_m, hi_m = ep.LPPLS_M_RANGE
    lo_w, hi_w = ep.LPPLS_OMEGA_RANGE
    assert ep.lppls_sinirda(300.0, 0.5, 9.0, 250) == []
    assert ep.lppls_sinirda(300.0, lo_m, 9.0, 250) == ["m"]
    assert ep.lppls_sinirda(300.0, 0.5, hi_w, 250) == ["omega"]
    assert ep.lppls_sinirda(250.0, 0.5, 9.0, 250) == ["t_c"]
    assert ep.lppls_sinirda(375.0, hi_m, lo_w, 250) == ["m", "omega", "t_c"]
    assert ep.lppls_sinirda(float("nan"), 0.5, 9.0, 250) == []


def test_lppls_fit_sinirda_alanini_tasir_ve_gercek_sureci_elemez():
    rng = np.random.default_rng(7)
    t = np.arange(250.0)
    dt = 300.0 - t
    y = 5.0 - 0.02 * dt ** 0.5 + 0.002 * dt ** 0.5 * np.cos(9.0 * np.log(dt)) + rng.normal(0, 0.002, 250)
    lp = ep.lppls_fit(y)
    assert lp is not None and lp["filter_pass"] and lp["sinirda"] == []
    assert abs(lp["t_c"] - 300.0) < 3.0


def test_lppls_rastgele_yuruyuste_filtre_sinirda_gecer():
    """Saf rastgele yürüyüşte `filter_pass` sıkça 'geçer' ve geçenlerin çoğu SINIRDA — kapının varlık nedeni."""
    gecen = sinirda = 0
    for s in range(16):
        y = np.log(100.0) + np.cumsum(np.random.default_rng(1000 + s).normal(0.0004, 0.012, 250))
        lp = ep.lppls_fit(y)
        if lp and lp["filter_pass"]:
            gecen += 1
            sinirda += bool(lp["sinirda"])
    assert gecen >= 6 and sinirda >= 0.6 * gecen


def test_kuyruk_sicrama_lppls_sinirdaysa_okunmaz(monkeypatch):
    sahte = {"t_c": 300.0, "t_c_bars_ahead": 51.0, "t_c_std": 1.0, "m": 0.5, "omega": 9.0, "B": -0.1,
             "filter_pass": True, "sinirda": []}
    close = 100.0 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 300)))
    rets = np.diff(np.log(close))
    monkeypatch.setattr(ep, "lppls_fit", lambda *a, **k: dict(sahte))
    assert aq._kuyruk_sicrama(close, rets, 252)["lppls"]["okunur"] is True
    monkeypatch.setattr(ep, "lppls_fit", lambda *a, **k: dict(sahte, sinirda=["m"]))
    lp = aq._kuyruk_sicrama(close, rets, 252)["lppls"]
    assert lp["okunur"] is False and lp["sinirda"] == ["m"] and lp["filtre"] is True
    monkeypatch.setattr(ep, "lppls_fit", lambda *a, **k: dict(sahte, t_c_std=40.0))
    assert aq._kuyruk_sicrama(close, rets, 252)["lppls"]["okunur"] is False


def test_lppls_yalniz_gunluk_ve_yeterli_uzunlukta():
    close = 100.0 * np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.01, 300)))
    rets = np.diff(np.log(close))
    assert aq._kuyruk_sicrama(close, rets, 252 * 7)["lppls"] is None          # saatlik
    assert aq._kuyruk_sicrama(close[:200], rets[:199], 252)["lppls"] is None  # < 250 gün


# ---------------------------------------------------------------------------
# 2) Hill + Merton (risk paneli)
# ---------------------------------------------------------------------------
def test_hill_kalin_kuyrugu_normalden_ayirir():
    rng = np.random.default_rng(5)
    t3 = rng.standard_t(3, 4000) * 0.01
    nr = rng.normal(0, 0.01, 4000)
    c = np.full(10, 100.0)
    h_t = aq._kuyruk_sicrama(c, t3, 252 * 7)["hill"]
    h_n = aq._kuyruk_sicrama(c, nr, 252 * 7)["hill"]
    assert 1.5 < h_t["sol"] < 4.0 and 1.5 < h_t["sag"] < 4.0
    assert h_n["sol"] > h_t["sol"] + 1.0
    assert h_t["k_sol"] >= 10


def test_hill_az_gozlemde_uydurmaz():
    r = np.r_[np.full(20, -0.01), np.full(200, 0.01)]
    assert aq._kuyruk_sicrama(np.full(10, 100.0), r, 252)["hill"] is None


def test_merton_enjekte_sicramayi_gorur():
    rng = np.random.default_rng(11)
    n = 3000
    r = rng.normal(0.0, 0.008, n)
    sic = rng.random(n) < 0.02
    r[sic] += rng.normal(-0.05, 0.01, int(sic.sum()))
    mj = aq._kuyruk_sicrama(np.full(10, 100.0), r, 252)["merton"]
    assert mj is not None
    assert 0.005 < mj["lam_bar"] < 0.06 and mj["sicrama_ort"] < -0.02
    assert mj["lam_yillik"] == pytest.approx(mj["lam_bar"] * 252, rel=1e-3)
    assert 0.2 < mj["sicrama_varyans_payi"] < 1.0
    assert mj["n"] == aq.MERTON_EN_COK                           # maliyet tavanı: son N getiri
    # Pay = sıçrama varyansı / TOPLAM varyans (difüzyon + sıçrama) — dönen alanlardan yeniden kurulur
    dif = (mj["difuzyon_sigma_yillik"] / math.sqrt(252)) ** 2
    sv = mj["lam_bar"] * (mj["sicrama_ort"] ** 2 + mj["sicrama_std"] ** 2)
    assert mj["sicrama_varyans_payi"] == pytest.approx(sv / (dif + sv), abs=5e-3)
    assert mj["nadir"] is True


def test_merton_varyans_karisimini_nadir_sicrama_saymaz():
    """İki oynaklık rejiminin yarı yarıya karışımı (sıçrama YOK): MLE büyük λ bulur → `nadir` False.
    Gerçek SPY günlüğünde (Tur-123 pano sınaması) λ = 0,40/bar ölçüldü — aynı durum."""
    rng = np.random.default_rng(21)
    r = np.where(rng.random(1000) < 0.5, rng.normal(0, 0.006, 1000), rng.normal(0, 0.016, 1000))
    mj = aq._kuyruk_sicrama(np.full(10, 100.0), r, 252)["merton"]
    assert mj["lam_bar"] > aq.MERTON_NADIR_LAM and mj["nadir"] is False


# ---------------------------------------------------------------------------
# 3) Amerikan put + Heston (opsiyon paneli)
# ---------------------------------------------------------------------------
def test_amerikan_put_avrupadan_buyuk_ve_lsmc_cn_ile_uyumlu():
    o = aq._opsiyon_modelleri(80.0, 100.0, 1.0, 0.05, 0.25, 1.5, 0.5, -0.7)["amerikan_put"]
    assert o["amerikan_cn"] >= o["avrupa_bs"] - 1e-9
    assert o["erken_kullanim_primi"] > 1.0                      # derin ITM, r > 0 → büyük prim
    assert abs(o["amerikan_lsmc"] - o["amerikan_cn"]) < 0.25     # MC gürültüsü + ayrıklaştırma
    assert o["lsmc_adim"] == 252 and o["lsmc_neden"] is None
    # ATM, yüksek faiz: iskonto adımı (1/252) yanlışsa LSMC CN'den ~0,11 $ ayrışır. Tur-127 (BULGU-127-9):
    # buradaki eski "doğru adımla 0,015" uyumu TESADÜFTÜ — CRR(20000) = 7,0749; eski upwind CN 7,1505 (+0,076)
    # fazla fiyatlıyordu ve tohum-7 LSMC'nin MC hatası (+0,061; 4000 yolda SE ≈ 0,13, tohum 7/11/23 →
    # 7,14/6,88/7,21) onunla örtüşüyordu. Düzeltilmiş CN 7,0806 (+0,006); tolerans MC gürültüsüne göre.
    a = aq._opsiyon_modelleri(100.0, 100.0, 1.0, 0.08, 0.25, 1.5, 0.5, -0.7)["amerikan_put"]
    assert abs(a["amerikan_lsmc"] - a["amerikan_cn"]) < 0.10
    assert abs(a["amerikan_cn"] - 7.0749) < 0.01                 # CRR(N=20000) referansı


def test_faizsiz_put_primi_izgara_hatasi_mertebesinde():
    """r = 0'da temettüsüz Amerikan put'u erken kullanmak optimal değil → prim = CN ızgara hatası."""
    o = aq._opsiyon_modelleri(80.0, 100.0, 1.0, 0.0, 0.25, 1.5, 0.5, -0.7)["amerikan_put"]
    assert o["erken_kullanim_primi"] == pytest.approx(o["cn_izgara_hatasi"], abs=1e-3)
    assert o["cn_izgara_hatasi"] < 0.05
    o2 = aq._opsiyon_modelleri(80.0, 100.0, 1.0, 0.05, 0.25, 1.5, 0.5, -0.7)["amerikan_put"]
    assert o2["erken_kullanim_primi"] > 20 * o2["cn_izgara_hatasi"]


def test_lsmc_vadeyi_kirpmaz():
    uzun = aq._opsiyon_modelleri(100.0, 100.0, 3.0, 0.04, 0.25, 1.5, 0.5, -0.7)["amerikan_put"]
    assert uzun["amerikan_lsmc"] is None and "504" in uzun["lsmc_neden"]
    kisa = aq._opsiyon_modelleri(100.0, 100.0, 0.002, 0.04, 0.25, 1.5, 0.5, -0.7)["amerikan_put"]
    assert kisa["amerikan_lsmc"] is None and kisa["lsmc_neden"]
    assert uzun["amerikan_cn"] is not None                       # CN etkilenmez


def test_opsiyon_modelleri_belirlenimci():
    a = aq._opsiyon_modelleri(100.0, 100.0, 0.25, 0.04, 0.25, 1.5, 0.5, -0.7)
    b = aq._opsiyon_modelleri(100.0, 100.0, 0.25, 0.04, 0.25, 1.5, 0.5, -0.7)
    assert a == b


def _kanat(h, s):
    iv = dict(zip(h["strikes"], h["iv"], strict=True))
    sol = [v for k, v in iv.items() if 0.82 * s <= k <= 0.9 * s and v is not None]
    sag = [v for k, v in iv.items() if 1.1 * s <= k <= 1.18 * s and v is not None]
    return float(np.mean(sol)), float(np.mean(sag))


def test_heston_rho_isareti_egimi_cevirir():
    neg = aq._opsiyon_modelleri(100.0, 100.0, 0.5, 0.03, 0.25, 1.5, 0.6, -0.7)["heston"]
    pos = aq._opsiyon_modelleri(100.0, 100.0, 0.5, 0.03, 0.25, 1.5, 0.6, 0.7)["heston"]
    sl, sr = _kanat(neg, 100.0)
    pl, pr = _kanat(pos, 100.0)
    assert sl > sr + 0.01 and pr > pl + 0.01


def test_heston_volvol_sifira_giderken_bs_olur():
    h = aq._opsiyon_modelleri(100.0, 100.0, 0.5, 0.03, 0.25, 1.5, 0.01, -0.7)["heston"]
    ic = [v for k, v in zip(h["strikes"], h["iv"], strict=True) if 85 <= k <= 115]
    assert ic and max(abs(v - 0.25) for v in ic) < 0.005
    assert h["fiyat_k"] == pytest.approx(h["bs_fiyat_k"], abs=0.02)
    assert h["params"]["theta"] == pytest.approx(0.0625) and h["params"]["v0"] == pytest.approx(0.0625)


def test_heston_gecersiz_parametre_neden_soyler():
    for kap, xi, rho in [(0.0, 0.5, -0.7), (1.5, 0.0, -0.7), (1.5, 0.5, 1.0), (1.5, 0.5, -1.5)]:
        h = aq._opsiyon_modelleri(100.0, 100.0, 0.5, 0.03, 0.25, kap, xi, rho)["heston"]
        assert set(h) == {"neden"}


def test_heston_feller_bayragi_olculur():
    # 2κθ > ξ² ↔ 2·3·0,0625 = 0,375 > 0,25 sağlanır; ξ = 0,9 → 0,81 ihlal
    assert aq._opsiyon_modelleri(100.0, 100.0, 0.5, 0.03, 0.25, 3.0, 0.5, -0.5)["heston"]["feller"] is True
    assert aq._opsiyon_modelleri(100.0, 100.0, 0.5, 0.03, 0.25, 3.0, 0.9, -0.5)["heston"]["feller"] is False


def test_opsiyon_ucu_heston_parametrelerini_gecirir():
    d = client.get("/api/quant/options?s=100&k=100&t=0.25&r=0.04&sigma=0.25&kind=c"
                   "&heston_kappa=2.5&heston_volvol=0.4&heston_rho=0.3").json()
    assert d["ok"] is not False
    p = d["modeller"]["heston"]["params"]
    assert p["kappa"] == 2.5 and p["sigma"] == 0.4 and p["rho"] == 0.3
    assert d["modeller"]["amerikan_put"]["amerikan_cn"] > 0
    json.dumps(d, allow_nan=False)


# ---------------------------------------------------------------------------
# 4) SABR + Heston kalibrasyonu (gülümseme paneli)
# ---------------------------------------------------------------------------
def _sabr_zinciri(under=100.0, r=0.04, t=0.25, a=2.0, b=0.5, rho=-0.4, nu=0.8):
    fwd = under * math.exp(r * t)
    K = np.arange(80.0, 121.0, 2.5)
    iv = np.array([om.sabr_lognormal_vol(fwd, float(k), t, a, b, rho, nu) for k in K])
    mid = np.array([qm.bs_price(under, float(k), t, r, float(s), "c") for k, s in zip(K, iv, strict=True)])
    return fwd, K, iv, mid


def test_sabr_kendi_gulumsemesini_geri_kazanir():
    fwd, K, iv, mid = _sabr_zinciri()
    g = aq._gulumseme_modelleri(fwd, 100.0, 0.25, 0.04, np.log(K / fwd), iv, K, mid, None)
    sb = g["sabr"]
    assert sb["beta"] == 0.5 and sb["rmse_iv"] < 1e-3
    assert sb["rho"] == pytest.approx(-0.4, abs=0.05) and sb["nu"] == pytest.approx(0.8, abs=0.1)
    assert len(sb["egri"]["strikes"]) == len(sb["egri"]["iv"]) == 60
    assert g["svi_rmse_iv"] is None                  # SVI verilmedi → None (uydurma yok)


def test_heston_kalibrasyonu_ve_fiyat_iv_tabani():
    fwd, K, iv, mid = _sabr_zinciri()
    h = aq._gulumseme_modelleri(fwd, 100.0, 0.25, 0.04, np.log(K / fwd), iv, K, mid, None)["heston"]
    assert h is not None and h["n"] == len(K)
    assert h["fiyat_iv_taban"] < 1e-4               # fiyat ve IV aynı r ile tutarlı → taban ~0
    assert h["rmse_iv"] < 0.02
    assert isinstance(h["feller"], bool)
    # Sağlayıcı IV'si fiyatlarla TUTARSIZSA (+2 vol puanı) taban bunu gösterir
    h2 = aq._gulumseme_modelleri(fwd, 100.0, 0.25, 0.04, np.log(K / fwd), iv + 0.02, K, mid, None)["heston"]
    assert h2["fiyat_iv_taban"] == pytest.approx(0.02, abs=2e-3)


def test_sinira_yapisik_birim():
    alt, ust = (1e-3, 1e-4, -0.999), (20.0, 4.0, 0.999)
    assert aq._sinira_yapisik([1.5, 0.04, -0.5], ("k", "t", "r"), alt, ust) == []
    assert aq._sinira_yapisik([0.001, 0.0001, -0.999], ("k", "t", "r"), alt, ust) == ["k", "t", "r"]
    assert aq._sinira_yapisik([20.0, 0.002, 0.5], ("k", "t", "r"), alt, ust) == ["k"]   # θ=0,002 sınırda DEĞİL
    assert aq._sinira_yapisik([0.0015, 0.04, 0.5], ("k", "t", "r"), alt, ust) == []    # tolerans GÖRELİ (κ alt ucu 0,001)
    assert aq._sinira_yapisik([None, float("nan"), 0.999], ("k", "t", "r"), alt, ust) == ["r"]


def test_sabr_heston_sinir_bayragi_ve_sabitler():
    from nihai.ai import advanced_math as am
    assert om.SABR_SINIRLAR[2] == (1e-6, 5.0) and len(am.HESTON_ALT) == len(am.HESTON_UST) == 5
    fwd, K, iv, mid = _sabr_zinciri()
    g = aq._gulumseme_modelleri(fwd, 100.0, 0.25, 0.04, np.log(K / fwd), iv, K, mid, None)
    assert g["sabr"]["sinirda"] == []                       # iç çözüm (ρ=−0,4 ν=0,8) sınırda değil
    assert isinstance(g["heston"]["sinirda"], list)
    # ν'yü sınırın ötesinde (8) üreten gülümseme: SABR ν = 5 sınırına yapışır ve bayrak bunu söyler
    fwd2, K2, iv2, mid2 = _sabr_zinciri(nu=8.0, a=1.0)
    g2 = aq._gulumseme_modelleri(fwd2, 100.0, 0.25, 0.04, np.log(K2 / fwd2), iv2, K2, mid2, None)
    assert "nu" in g2["sabr"]["sinirda"]


def test_karsilastirma_bandi_bozuk_derin_itm_ivlerini_disarida_birakir():
    """BULGU-123-5: sağlayıcının derin ITM call IV'leri bozuktur (SPY 30 gün, k ≈ −1'de %130–%377). Banda
    kısıtlanan kalibrasyon temiz gülümsemeyi geri kazanır; bozuk noktalar SAYILIR ve raporlanır."""
    fwd, K, iv, mid = _sabr_zinciri()
    Kd = np.r_[np.array([38.0, 40.0, 42.0, 44.0]), K]
    ivd = np.r_[np.array([3.7, 1.4, 3.6, 1.5]), iv]                       # bozuk sağlayıcı IV'leri
    midd = np.r_[np.array([qm.bs_price(100.0, k, 0.25, 0.04, 0.2, "c") for k in (38.0, 40.0, 42.0, 44.0)]), mid]
    g = aq._gulumseme_modelleri(fwd, 100.0, 0.25, 0.04, np.log(Kd / fwd), ivd, Kd, midd, None)
    b = g["bant"]
    assert b["dislanan"] == 4 and b["n"] == len(K) and b["tam_orneklem"] is False
    assert b["k_max"] == pytest.approx(3.0 * b["atm_iv"] * 0.5, rel=1e-3)
    assert g["sabr"]["rho"] == pytest.approx(-0.4, abs=0.05) and g["sabr"]["sinirda"] == []
    assert g["sabr"]["rmse_iv"] < 1e-3


def test_bant_cok_darsa_tam_orneklem():
    fwd, K, iv, mid = _sabr_zinciri()
    g = aq._gulumseme_modelleri(fwd, 100.0, 1e-5, 0.04, np.log(K / fwd), iv, K, mid, None)  # T ≈ 0 → bant ≈ 0
    assert g["bant"]["tam_orneklem"] is True and g["bant"]["n"] == len(K) and g["bant"]["dislanan"] == 0


def test_heston_az_fiyatta_kurulmaz():
    fwd, K, iv, mid = _sabr_zinciri()
    mid = mid.copy()
    mid[4:] = 0.0
    assert aq._gulumseme_modelleri(fwd, 100.0, 0.25, 0.04, np.log(K / fwd), iv, K, mid, None)["heston"] is None


# ---------------------------------------------------------------------------
# 5) Uç entegrasyonu (sahte sağlayıcı, ağ YOK)
# ---------------------------------------------------------------------------
class _Saglayici:
    def get_bars(self, symbol, interval, lookback=200):
        n = min(int(lookback), 600)
        rng = np.random.default_rng(3)
        close = 100.0 * np.exp(np.cumsum(rng.standard_t(4, n) * 0.008))
        idx = pd.date_range("2023-01-02", periods=n, freq="B")
        return pd.DataFrame({"open": close, "high": close * 1.004, "low": close * 0.996, "close": close,
                             "volume": np.full(n, 1e6)}, index=idx)

    def get_option_chain(self, symbol, expiry=None):
        today = _et_bugun()   # panelin DTE'si piyasa (ET) tarihinden (Tur-127); yerel tarih gece 8 sa önde
        exps = [(today + datetime.timedelta(days=k)).isoformat() for k in (30, 60)]
        if expiry is None:
            return {"all_expiries": exps}
        t = max((datetime.date.fromisoformat(expiry) - today).days, 1) / 365.0
        K = np.arange(80.0, 121.0, 2.5)
        lm = np.log(K / 100.0)
        iv = 0.22 + 0.3 * lm ** 2 - 0.1 * lm

        def df(kind):
            m = np.array([qm.bs_price(100.0, float(k), t, 0.04, float(s), kind) for k, s in zip(K, iv, strict=True)])
            return pd.DataFrame({"strike": K, "bid": m * 0.99, "ask": m * 1.01, "lastPrice": m,
                                 "impliedVolatility": iv, "openInterest": 100, "volume": 10})

        return {"calls": df("c"), "puts": df("p"), "underlying_price": 100.0, "expiry": expiry, "all_expiries": exps}


@pytest.fixture
def saglayici(monkeypatch):
    monkeypatch.setattr(aq, "_provider", lambda: _Saglayici())
    monkeypatch.setattr(aq, "_asset_flags", lambda s: None)


def test_risk_ucu_kuyruk_sicrama_tasir(saglayici):
    d = client.get("/api/quant/risk?symbol=AAA&interval=1d&lookback=400").json()
    ks = d["kuyruk_sicrama"]
    assert set(ks) == {"hill", "merton", "lppls"}
    assert ks["hill"]["sol"] is not None and ks["lppls"]["pencere"] == aq.LPPLS_PENCERE
    assert isinstance(ks["lppls"]["sinirda"], list)
    json.dumps(d, allow_nan=False)


def test_gulumseme_ucu_uc_modeli_tasir(saglayici):
    d = client.get("/api/quant/smile?symbol=AAA").json()
    m = d["modeller"]
    assert set(m) == {"sabr", "heston", "svi_rmse_iv", "bant"}
    assert m["sabr"] is not None and m["svi_rmse_iv"] is not None
    json.dumps(d, allow_nan=False)


def test_katalog_yeni_formul_referanslarini_anar():
    refs = {r for m in client.get("/api/quant/catalog").json()["models"] for r in m["formul"]}
    for r in ("quant_math.evt_hill_tail_index", "advanced_math.merton_jump_fit", "econophysics.lppls_fit",
              "advanced_math.american_crank_nicolson", "advanced_math.longstaff_schwartz_lsmc",
              "advanced_math.carr_madan_fft_price", "options_math.sabr_calibrate", "advanced_math.heston_calibrate"):
        assert r in refs, r


# ---------------------------------------------------------------------------
# 6) Emir Akışı: AVWAP + TPO
# ---------------------------------------------------------------------------
def _islemler(n=20000, sure_ms=3_600_000, tohum=3):
    rng = np.random.default_rng(tohum)
    t = np.sort(rng.integers(0, sure_ms, n)).astype(np.int64) + 1_700_000_000_000
    p = 100 + np.cumsum(rng.normal(0, 0.01, n))
    q = rng.integers(1, 500, n).astype(float)
    return t, p, q, O.tick_kurali(p)


def test_avwap_elle_hesapla_ayni():
    t, p, q, s = _islemler()
    v = O._paketle(t, p, q, s, 60, 0.0, 0.01, 50)
    bars, a = v["bars"], v["avwap"]
    h = np.array([b["h"] for b in bars])
    lo = np.array([b["l"] for b in bars])
    c = np.array([b["c"] for b in bars])
    vol = np.array([b["v"] for b in bars])
    tp = (h + lo + c) / 3
    beklenen = float((tp * vol).sum() / vol.sum())
    assert a["son"] == pytest.approx(beklenen, rel=1e-7)
    assert len(a["vwap"]) == len(a["ust1"]) == len(a["alt2"]) == len(bars)
    assert a["islem_vwap"] == pytest.approx(float((p * q).sum() / q.sum()), rel=1e-7)
    assert abs(a["fark_bps"]) < 20
    assert all(u >= w >= lo_ for u, w, lo_ in zip(a["ust1"][1:], a["vwap"][1:], a["alt1"][1:], strict=True))
    json.dumps(v, allow_nan=False)


def test_tpo_dilim_kurali():
    t, p, q, s = _islemler()                          # 60 dk / 60 sn bar → 61 bar
    tp = O._paketle(t, p, q, s, 60, 0.0, 0.01, 50)["tpo"]
    assert tp["dilim_sn"] == 600 and tp["n_dilim"] >= O.TPO_EN_AZ_DILIM
    t2, p2, q2, s2 = _islemler(n=40000, sure_ms=6 * 3_600_000)
    tp2 = O._paketle(t2, p2, q2, s2, 60, 0.0, 0.01, 50)["tpo"]
    assert tp2["dilim_sn"] == O.TPO_DILIM_SN                    # uzun pencerede klasik 30 dk
    assert len(tp2["sayim"]) == len(tp2["kenarlar"]) - 1
    assert max(tp2["sayim"]) <= tp2["n_dilim"]


def test_avwap_tpo_tek_barda_none():
    assert O.avwap_paketi([{"h": 1.0, "l": 1.0, "c": 1.0, "v": 1.0}], np.array([1.0]), np.array([1.0])) is None
    assert O.tpo_paketi([{"h": 1.0, "l": 1.0}], 60, 0.01) is None


# ---------------------------------------------------------------------------
# 7) Pano bağı
# ---------------------------------------------------------------------------
def test_pano_yeni_bloklari_okuyor():
    # ÇAĞRI satırları birebir aranır (yalnız ad aransa fonksiyon TANIMI da eşleşir ve çağrının silinmesi görünmez)
    for parca in ("qmRenderHill(d.kuyruk_sicrama);", "qmc-risk-hill", "qmRenderHeston(hs, i);", "qmc-opt-heston",
                  "heston_kappa=", "heston_volvol=", "heston_rho=", "d.modeller", "cn_izgara_hatasi",
                  "fiyat_iv_taban", "'SABR uyumu'", "'Heston uyumu'", "lp.sinirda", "sb.sinirda", "hz.sinirda",
                  "!mj.nadir ? `NADİR DEĞİL:"):
        assert parca in HTML, parca


def test_emir_akisi_vwap_katmani_bagli():
    assert 'id="of-k-vwap"' in HTML
    assert "'of-k-cvd', 'of-k-vwap'" in HTML                     # yeniden çizim olayına bağlı
    assert "if (K.vwap && d.avwap) ofVwapCiz(g, d, G, basI);" in HTML and "function ofVwapCiz" in HTML
    assert "ofVwapTpoBilgi(d)" in HTML


# ---------------------------------------------------------------------------
# 8) CPCV (research.purged_cv)
# ---------------------------------------------------------------------------
from research import purged_cv as PCV  # noqa: E402


def test_cpcv_yollari_her_grubu_bir_kez_kapsar():
    from nihai.ai.ml_hygiene import cpcv_paths, cpcv_splits
    b = cpcv_splits(600, 6, 2, embargo=5)
    yollar = PCV.cpcv_yollari(b, 6)
    assert len(yollar) == cpcv_paths(6, 2)["n_paths"] == 5
    kullanilan = set()
    for yol in yollar:
        assert [g for g, _ in yol] == list(range(6))
        for g, si in yol:
            assert g in b[si][2]
            kullanilan.add((g, si))
    assert len(kullanilan) == 6 * 5                              # her (grup, bölme) çifti tam bir kez


def _sentetik(n=1500, bilgili=True, tohum=0):
    rng = np.random.default_rng(tohum)
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] + rng.normal(0, 0.7 if bilgili else 1.0, n) > 0.3).astype(float) if bilgili \
        else (rng.random(n) < 0.4).astype(float)
    pnl = np.where(y > 0, 100.0, -80.0)
    return X, y, pnl


def test_cpcv_bilgili_veride_dayanikli_gurultude_degil():
    X, y, pnl = _sentetik(bilgili=True)
    r = PCV.cpcv_degerlendir("logistic", X, y, pnl, len(y), 6, 2, 10, purge=10, l2=1.0, thr=0.55)
    assert r["n_paths"] == 5 and r["auc"] > 0.75 and r["durable"] is True
    assert r["gate_wins"] == 5 and r["base_e"] == pytest.approx(float(pnl.mean()))
    Xn, yn, pn = _sentetik(bilgili=False, tohum=1)
    rn = PCV.cpcv_degerlendir("logistic", Xn, yn, pn, len(yn), 6, 2, 10, purge=10, l2=1.0, thr=0.55)
    assert rn["durable"] is False and 0.4 < rn["auc"] < 0.6


def test_cpcv_hukum_esikleri():
    yuksek = [0.60, 0.62, 0.58, 0.61, 0.59]
    assert PCV.cpcv_hukum(yuksek, [10.0, 12.0, 9.0, 11.0, 8.0], 5.0) is True
    assert PCV.cpcv_hukum([0.52] * 5, [10.0, 12.0, 9.0, 11.0, 8.0], 5.0) is False      # AUC eşiği 0,53
    assert PCV.cpcv_hukum(yuksek, [10.0, 12.0, 1.0, 2.0, 8.0], 5.0) is False           # 2 patikada yenildi
    assert PCV.cpcv_hukum(yuksek, [10.0, 12.0, 1.0, 11.0, 8.0], 5.0) is True           # 1 yenilgiye izin var
    assert PCV.cpcv_hukum(yuksek, [-1.0, -2.0, -1.5], -5.0) is False                  # kapı E ≤ 0
    assert PCV.cpcv_hukum(yuksek, [], 5.0) is False and PCV.cpcv_hukum([], [1.0], 0.0) is False
    assert type(PCV.cpcv_hukum(yuksek, [10.0] * 5, 5.0)) is bool                      # JSON'a yazılabilir


def test_cpcv_arg_dogrulama():
    import argparse
    assert PCV._cpcv_arg(None) is None and PCV._cpcv_arg("6,2") == (6, 2)
    for kotu in ("6", "6,6", "1,1", "a,b", "6,0"):
        with pytest.raises(argparse.ArgumentTypeError):
            PCV._cpcv_arg(kotu)


def _kucuk_csv(tmp_path):
    from nihai.signals.meta_features import FEATURE_NAMES
    rng = np.random.default_rng(4)
    n = 400
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURE_NAMES))), columns=FEATURE_NAMES)
    df["label"] = (rng.random(n) < 0.4).astype(int)
    df["pnl"] = np.where(df["label"] > 0, 100.0, -80.0)
    df["symbol"] = [f"S{i % 7}" for i in range(n)]
    df["entry_time"] = pd.date_range("2024-01-01", periods=n, freq="D").astype(str)
    yol = tmp_path / "meta.csv"
    df.to_csv(yol, index=False)
    return yol


def test_varsayilan_klasik_yol_cpcv_cagirmaz(tmp_path, monkeypatch):
    yol = _kucuk_csv(tmp_path)
    out = tmp_path / "r.json"

    def patlat(*a, **k):
        raise AssertionError("CPCV varsayılan yolda çağrıldı")

    monkeypatch.setattr(PCV, "cpcv_degerlendir", patlat)
    monkeypatch.setattr(sys, "argv", ["purged_cv", "--csv", str(yol), "--model", "logistic", "--null-reps", "0",
                                      "--json", str(out)])
    PCV.main()
    r = json.loads(out.read_text(encoding="utf-8"))
    assert "cpcv" not in r and "yontem" not in r["models"]["logistic"]


def test_cpcv_bayragi_raporu_isaretler(tmp_path, monkeypatch):
    yol = _kucuk_csv(tmp_path)
    out = tmp_path / "r.json"
    monkeypatch.setattr(sys, "argv", ["purged_cv", "--csv", str(yol), "--model", "logistic", "--null-reps", "0",
                                      "--cpcv", "5,2", "--json", str(out)])
    PCV.main()
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["cpcv"] == [5, 2]
    m = r["models"]["logistic"]
    assert m["yontem"] == "cpcv" and m["n_splits"] == 10 and m["n_paths"] == 4


# ---------------------------------------------------------------------------
# 9) BULGU-123-5 düzeltmesi: gülümseme OTM tarafından, orta fiyattan, parite forward'ıyla
# ---------------------------------------------------------------------------
def _zincir(S=100.0, r=0.04, q=0.0, t=0.25, bozuk_itm=False, bid0=()):
    """BS zinciri (temettü verimi q ile). Sağlayıcı IV'si = üreteç IV'si; istenirse derin ITM call IV'leri bozulur."""
    K = np.arange(60.0, 141.0, 2.5)
    F = S * math.exp((r - q) * t)
    iv = 0.22 + 0.3 * np.log(K / F) ** 2 - 0.1 * np.log(K / F)
    s_eff = S * math.exp(-q * t)
    cm = np.array([qm.bs_price(s_eff, float(k), t, r, float(v), "c") for k, v in zip(K, iv, strict=True)])
    pm = np.array([qm.bs_price(s_eff, float(k), t, r, float(v), "p") for k, v in zip(K, iv, strict=True)])
    civ = iv.copy()
    if bozuk_itm:
        civ[K < 0.8 * S] = 3.7                        # sağlayıcının derin ITM call IV'si (SPY'de görülen)
    cb, pb = cm * 0.99, pm * 0.99
    for k in bid0:
        pb[K == k] = 0.0
    return ({"strikes": K, "iv": civ, "mid": cm, "bid": cb}, {"strikes": K, "iv": iv.copy(), "mid": pm, "bid": pb},
            S, t, r, F, K, iv)


def test_otm_dilim_put_solda_call_sagda_ve_iv_geri_kazanilir():
    c, p, S, t, r, F, K, iv = _zincir()
    d = aq._otm_dilim(c, p, S, t, r)
    assert d["kaynak"] == "otm_orta" and d["forward_kaynak"] == "parite"
    assert d["F"] == pytest.approx(F, rel=1e-9)
    tip = np.array(d["tip"])
    assert (d["strikes"][tip == "p"] < F).all() and (d["strikes"][tip == "c"] >= F).all()
    beklenen = np.interp(d["strikes"], K, iv)
    assert np.max(np.abs(d["iv"] - beklenen)) < 1e-6
    # put noktalarında call-eşdeğeri fiyat = aynı strike'ın call fiyatı (parite)
    pk = d["strikes"][tip == "p"]
    assert np.max(np.abs(d["cmid"][tip == "p"] - np.interp(pk, K, c["mid"]))) < 1e-9


def test_temettulu_zincirde_parite_forwardi_dogru_ivyi_verir():
    """q = %3: faiz forward'ı (S·e^{rT}) yanlış çapa olur; parite forward'ı ve etkin spot doğru IV'yi geri kazanır."""
    c, p, S, t, r, F, K, iv = _zincir(q=0.03, t=0.5)
    d = aq._otm_dilim(c, p, S, t, r)
    assert d["F"] == pytest.approx(F, rel=1e-9) and abs(d["F"] / (S * math.exp(r * t)) - 1) > 0.01
    assert d["s_eff"] == pytest.approx(F * math.exp(-r * t), rel=1e-12)
    assert np.max(np.abs(d["iv"] - np.interp(d["strikes"], K, iv))) < 1e-6
    assert np.allclose(d["k"], np.log(d["strikes"] / F))


def test_bozuk_derin_itm_call_ivsi_gulumsemeye_girmez():
    c, p, S, t, r, F, K, iv = _zincir(bozuk_itm=True)
    d = aq._otm_dilim(c, p, S, t, r)
    assert d["iv"].max() < 1.0                         # 3,7'lik sağlayıcı değerleri yok
    assert d["saglayici_iv_farki"] < 1e-6              # bant içinde sağlayıcı IV'si zaten doğru
    eski = aq._otm_dilim(c, None, S, t, r)             # call-yalnız geri dönüş: bozuk değerler içeride
    assert eski["kaynak"] == "call_saglayici" and eski["iv"].max() == pytest.approx(3.7)


def test_alis_teklifsiz_kotasyon_dislanir_ve_sayilir():
    c, p, S, t, r, F, K, iv = _zincir(bid0=(70.0, 75.0))
    d = aq._otm_dilim(c, p, S, t, r)
    assert d["n_bid_sifir"] == 2 and 70.0 not in d["strikes"] and 75.0 not in d["strikes"]


def test_put_yoksa_eski_call_yalniz_hat_bit_denk():
    c, p, S, t, r, F, K, iv = _zincir()
    d = aq._otm_dilim(c, None, S, t, r)
    F0 = S * math.exp(r * t)
    assert d["kaynak"] == "call_saglayici" and d["forward_kaynak"] == "faiz" and d["F"] == F0
    m = np.abs(np.log(K / F0)) < 1.2
    assert np.array_equal(d["iv"], c["iv"][m]) and np.array_equal(d["k"], np.log(K / F0)[m])
    assert np.array_equal(d["cmid"], c["mid"][m]) and d["n_bid_sifir"] == 0


def test_parite_forwardi_kirliyse_faiz_forwardina_duser():
    c, p, S, t, r, F, K, iv = _zincir()
    p2 = dict(p, mid=p["mid"] * 0.0 + 40.0)            # put fiyatları saçma → F faizden %10'dan fazla sapar
    assert aq._parite_forward(c, p2, S, t, r) is None
    assert aq._otm_dilim(c, p2, S, t, r)["forward_kaynak"] == "faiz"


def test_az_otm_noktasinda_geri_donus():
    c, p, S, t, r, F, K, iv = _zincir()
    p3 = dict(p, bid=np.zeros_like(p["bid"]) , mid=np.zeros_like(p["mid"]))
    c3 = dict(c, bid=np.where(c["strikes"] >= F, 0.0, c["bid"]))
    d = aq._otm_dilim(c3, p3, S, t, r)
    assert d["kaynak"] == "call_saglayici"


def test_gulumseme_ucu_otm_kaynagini_ve_durrleman_ayrimini_tasir(saglayici):
    d = client.get("/api/quant/smile?symbol=AAA").json()
    assert d["gulumseme_kaynak"] == "otm_orta" and d["forward_kaynak"] == "parite"
    assert {"p", "c"} <= set(d["market"]["tip"]) and len(d["market"]["tip"]) == len(d["market"]["k"])
    dr = d["durrleman"]
    assert dr["veri_icinde_temiz"] == (dr["min_g_veri"] >= -1e-9)
    assert dr["min_g"] <= dr["min_g_veri"] + 1e-12               # global ızgara veri aralığını kapsar
    assert d["saglayici_iv_farki"] is not None and d["saglayici_iv_farki"] < 2e-3


def test_vade_yapisi_dongusu_de_otm_dilimini_kullanir(saglayici, monkeypatch):
    sayac = []
    gercek = aq._otm_dilim
    monkeypatch.setattr(aq, "_otm_dilim", lambda *a, **k: sayac.append(a[1] is not None) or gercek(*a, **k))
    d = client.get("/api/quant/smile?symbol=AAA").json()
    assert d["ok"] is not False
    assert len(sayac) == 1 + 2                                   # ana dilim + iki vadenin döngüsü
    assert all(sayac)                                            # her çağrıya put tarafı da gidiyor


def test_durrleman_veri_min_yalniz_veri_araligina_bakar():
    kk = np.linspace(-0.3, 0.3, 61)
    g = np.where(kk > 0.25, -0.02, 0.05)                         # ihlal yalnız uzatmada (k > 0,25)
    assert aq._durrleman_veri_min(kk, g, -0.25, 0.25) == pytest.approx(0.05)
    g2 = np.where(np.abs(kk) < 0.01, -0.01, 0.05)                # ihlal veri içinde
    assert aq._durrleman_veri_min(kk, g2, -0.25, 0.25) == pytest.approx(-0.01)
    assert aq._durrleman_veri_min(kk, g, 0.5, 0.6) is None


def test_pano_otm_kaynagini_gosterir():
    for parca in ("'Gülümseme kaynağı'", "d.gulumseme_kaynak === 'otm_orta'", "(dr.veri_icinde_temiz ? 'UZATMADA' : 'VAR')",
                  "'Piyasa IV (OTM put)'", "mk.tip"):
        assert parca in HTML, parca
    # Kartlar innerHTML ile basılır: "K<F" bir HTML etiketi sanılıp sonraki kartları yutuyordu (8777'de görüldü)
    assert "K<F put" not in HTML and "K < F put, K ≥ F call" in HTML


def _et_bugun():
    from nihai.data.market_calendar import now_et_naive
    return now_et_naive().date()


class _TemettuluSaglayici(_Saglayici):
    """q = %5 temettü verimli zincir: fiyatlar BS(S·e^{−qT}); sağlayıcı IV'si = üreteç IV'si."""

    Q = 0.05

    def get_option_chain(self, symbol, expiry=None):
        today = _et_bugun()   # panelin DTE'si piyasa (ET) tarihinden (Tur-127); yerel tarih gece 8 sa önde
        exps = [(today + datetime.timedelta(days=k)).isoformat() for k in (60, 90)]
        if expiry is None:
            return {"all_expiries": exps}
        t = max((datetime.date.fromisoformat(expiry) - today).days, 1) / 365.0
        K = np.arange(70.0, 131.0, 2.5)
        F = 100.0 * math.exp((0.04 - self.Q) * t)
        iv = 0.22 + 0.3 * np.log(K / F) ** 2 - 0.1 * np.log(K / F)
        se = 100.0 * math.exp(-self.Q * t)

        def df(kind):
            m = np.array([qm.bs_price(se, float(k), t, 0.04, float(s), kind) for k, s in zip(K, iv, strict=True)])
            return pd.DataFrame({"strike": K, "bid": m * 0.99, "ask": m * 1.01, "lastPrice": m,
                                 "impliedVolatility": iv, "openInterest": 100, "volume": 10})

        return {"calls": df("c"), "puts": df("p"), "underlying_price": 100.0, "expiry": expiry, "all_expiries": exps}


def test_temettulu_zincirde_heston_etkin_spotla_fiyatlar(monkeypatch):
    """Heston call-eşdeğeri fiyatları etkin spot (F·e^{−rT}) ile görmeli; spot (100) verilirse temettü yok sayılır
    ve orta fiyattan çözülen IV gülümsemeden sapar (`fiyat_iv_taban` büyür)."""
    monkeypatch.setattr(aq, "_provider", lambda: _TemettuluSaglayici())
    monkeypatch.setattr(aq, "_asset_flags", lambda s: None)
    d = client.get("/api/quant/smile?symbol=AAA").json()
    assert d["forward_kaynak"] == "parite" and d["forward"] < 100.0          # q > r → forward spotun altında
    h = d["modeller"]["heston"]
    assert h is not None and h["fiyat_iv_taban"] < 2e-3
