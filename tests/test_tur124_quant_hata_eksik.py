"""test_tur124_quant_hata_eksik.py — quant panellerinde hata avı + eksiklerin kapatılması (Tur-124).

Üç soru:
  1) **Hata düzeltildi mi?** Günlük panellerde oluşmakta olan bugünkü bar (BULGU-124-1) · önbellek panellerini
     tazeleyen adımın yokluğu (BULGU-124-2) · sürüklenme panelinin quant kipinde nedensiz boş kalması (BULGU-124-3)
     · ham RND'nin negatif yoğunluğu (BULGU-124-4) · örtüşen pencerenin HAR-CJ sıçrama kalıcılığını uydurması
     (BULGU-124-5).
  2) **Doğru mu?** EVaR ≥ CVaR ≥ VaR · yarı-varyansların karesi toplamı = toplam varyans · Bayes-ortalama Kelly =
     klasik Kelly, indirim kuantilden ve n ile erir · SVI arbitrajsızken pürüzsüz RND negatif değil · örtüşmeyen
     günlük HAR-CJ'de iid sıçrama kalıcı görünmez · FVG/süpürme elle kurulan örnekte doğru yerde.
  3) **Bağlandı mı?** Uçlar, katalog, gece görevi adımı ve pano çağrıları.
"""
from __future__ import annotations

import datetime
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import nihai.web.api_quant as aq
from nihai.data import orderflow as O

KOK = Path(__file__).resolve().parents[1]
HTML = (KOK / "nihai" / "web" / "web_dashboard.html").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1) BULGU-124-1 — oluşmakta olan günlük bar
# ---------------------------------------------------------------------------
def _gunluk(son_gun: datetime.date, n: int = 30) -> pd.DataFrame:
    idx = pd.date_range(end=pd.Timestamp(son_gun), periods=n, freq="D")
    c = np.linspace(100, 110, n)
    return pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1e6}, index=idx)


def test_seans_acikken_bugunku_gunluk_bar_atilir(monkeypatch):
    import nihai.data.market_calendar as mc
    monkeypatch.setattr(mc, "is_market_open", lambda *a, **k: True)
    bugun = mc._et(None).date()
    df = _gunluk(bugun)
    assert aq._kapanmis(df, "1d").index[-1].date() < bugun
    assert len(aq._kapanmis(df, "1d")) == len(df) - 1
    assert aq._kapanmis(df, "1h") is df                      # gün içi: sağlayıcı zaten dışlıyor (Madde 3)
    dun = _gunluk(bugun - datetime.timedelta(days=1))
    assert len(aq._kapanmis(dun, "1d")) == len(dun)            # bugünün barı yoksa dokunma


def test_seans_kapaliyken_bugunku_bar_korunur(monkeypatch):
    import nihai.data.market_calendar as mc
    # Tur-160 (BULGU-160-4): "seans kapalı" iki anlama gelir — kapanış SONRASI (bugünün barı kapanmış, korunur) ve seans
    # ÖNCESİ (Tur-137 BULGU-137-1: bugünün barı oluşuyor, atılır). Test duvar saatini kullanıyordu → hafta içi ET 00:00–16:00
    # (TR 08:00–24:00) kırmızıydı; tüm paketler Pazar koşulduğu için görülmedi. Saat bir işlem gününün kapanış sonrasına
    # dondurulur; seans öncesi dalı ayrı test kilitler.
    monkeypatch.setattr(mc, "now_et", lambda: datetime.datetime(2026, 12, 4, 17, 30, tzinfo=mc.ET))
    monkeypatch.setattr(mc, "is_market_open", lambda *a, **k: False)
    df = _gunluk(mc._et(None).date())
    assert len(aq._kapanmis(df, "1d")) == len(df)


def test_seans_oncesi_bugunku_bar_atilir(monkeypatch):
    """Tur-160: aynı işlem günü kapanıştan ÖNCE (08:41 ET, seans kapalı) bugün tarihli bar oluşmaktadır → atılır."""
    import nihai.data.market_calendar as mc
    monkeypatch.setattr(mc, "now_et", lambda: datetime.datetime(2026, 12, 4, 8, 41, tzinfo=mc.ET))
    monkeypatch.setattr(mc, "is_market_open", lambda *a, **k: False)
    df = _gunluk(mc._et(None).date())
    assert len(aq._kapanmis(df, "1d")) == len(df) - 1


def test_ohlc_ve_ham_bar_kapanmis_gun_kullanir(monkeypatch):
    import nihai.data.market_calendar as mc
    monkeypatch.setattr(mc, "is_market_open", lambda *a, **k: True)
    bugun = mc._et(None).date()

    class P:
        def get_bars(self, sym, interval, lb):
            return _gunluk(bugun, 40)

    monkeypatch.setattr(aq, "_provider", lambda: P())
    assert aq._ohlc("SPY", "1d", 40)["dates"][-1][:10] < str(bugun)
    assert aq._bars_raw("SPY", "1d", 40).index[-1].date() < bugun


# ---------------------------------------------------------------------------
# 2) BULGU-124-3 — sürüklenme paneli nedenini söyler
# ---------------------------------------------------------------------------
def test_surukleme_aday_nufusu_bossa_ipucu_verir(monkeypatch, tmp_path):
    import nihai.config as cfg
    from nihai.ai import drift_monitor as dm
    (tmp_path / "live_features_log.csv").write_text("x\n", encoding="utf-8")
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    son = pd.Timestamp("2026-11-18 20:00")
    ts = pd.date_range(son - pd.Timedelta(days=89), son, periods=3000)
    q = np.where(ts < son - pd.Timedelta(days=30), 1.0, 0.0)       # cari pencerede hiç aday yok
    df = pd.DataFrame({"bar_ts": ts, "quality_score": q, "rsi": np.random.default_rng(0).normal(size=ts.size)})
    monkeypatch.setattr(dm, "load_live_features", lambda *a, **k: df)
    d = aq.quant_drift(populasyon="aday")
    assert d["ok"] is False and "PENCERE_YETERSIZ" in d["reason"]
    assert d["ipucu"] and "aday_disi" in d["ipucu"] and "BULGU-102-1" in d["ipucu"]
    assert d["populasyon_karnesi"]["cur_aday"] == 0


def test_pano_ipucunu_basar():
    assert "d && d.ipucu ?" in HTML and "escapeHtml(d.ipucu)" in HTML


# ---------------------------------------------------------------------------
# 3) BULGU-124-2 — önbellek tazeleme adımı
# ---------------------------------------------------------------------------
def test_tazele_fail_soft_ve_durum_dosyasi(tmp_path):
    from nihai.data import onbellek_tazele as T
    yol = tmp_path / "d.json"

    def patla():
        raise RuntimeError("ağ yok")

    d = T.tazele({"a": lambda: {"son_veri": "2026-11-19"}, "b": patla}, yol=yol)
    assert d["kaynaklar"]["a"]["ok"] is True and d["kaynaklar"]["b"]["ok"] is False
    assert "ağ yok" in d["kaynaklar"]["b"]["hata"] and d["son_basarili"] == d["son_kosu"]
    kayit = json.loads(yol.read_text(encoding="utf-8"))
    assert kayit["kaynaklar"]["a"]["son_veri"] == "2026-11-19"


def test_tazele_en_az_gun_atlar_ve_basarisiz_kosu_son_basariliyi_korur(tmp_path):
    from nihai.data import onbellek_tazele as T
    yol = tmp_path / "d.json"
    t0 = datetime.datetime(2026, 11, 20, tzinfo=datetime.UTC)
    T.tazele({"a": lambda: {}}, yol=yol, simdi=t0)
    sayac = []
    d = T.tazele({"a": lambda: sayac.append(1) or {}}, yol=yol, en_az_gun=6, simdi=t0 + datetime.timedelta(days=2))
    assert d["atlandi"] is True and not sayac
    d2 = T.tazele({"a": lambda: (_ for _ in ()).throw(OSError("x"))}, yol=yol, simdi=t0 + datetime.timedelta(days=8))
    assert d2["son_basarili"] == t0.isoformat()                 # hepsi başarısızsa son başarılı değişmez


def test_tazele_varsayilan_kaynaklar_ve_dolt_disarida():
    from nihai.data import onbellek_tazele as T
    assert set(T.KAYNAKLAR) == {"cboe", "makro", "faktor", "etf_sepet"}
    assert "dolt" not in T.KAYNAKLAR and "dolt" in T.ISTEGE_BAGLI


def test_gece_gorevi_tazeleme_adimini_haftalik_ve_fail_soft_kosar():
    ps = (KOK / "forward-harness.ps1").read_text(encoding="utf-8-sig")
    assert "-m nihai.data.onbellek_tazele --en-az-gun 6" in ps
    i = ps.index("onbellek_tazele --en-az-gun 6")
    assert ps.index("ileri_quant_portfoy guncelle") < i < ps.index("nihai.notifier.daily_summary")
    assert "onbellek_tazele cikis kodu: $tazeCode (harness sonucu etkilenmedi)" in ps


# ---------------------------------------------------------------------------
# 4) BULGU-124-4 — SVI tabanlı pürüzsüz RND
# ---------------------------------------------------------------------------
def test_rnd_svi_arbitrajsiz_uyumda_negatif_yok_ve_kutle_tutarli():
    svi = {"a": 0.01, "b": 0.1, "rho": -0.4, "m": 0.0, "sigma": 0.15}
    k = np.linspace(-0.3, 0.25, 40)
    d = aq._rnd_svi(svi, k, 100.0, 100.0 * math.exp(-0.04 * 0.25), 0.25, 0.04)
    assert d is not None and d["n_negative"] == 0 and d["n_izgara"] == aq.RND_SVI_IZGARA
    assert 0.8 < d["mass"] <= 1.001                       # ızgara gözlenen k ile sınırlı → kütle < 1 olabilir
    d_pos = aq._rnd_svi(dict(svi, rho=0.4), k, 100.0, 100.0 * math.exp(-0.04 * 0.25), 0.25, 0.04)
    assert d["skew"] < d_pos["skew"]                      # ρ < 0 gülümsemesi yoğunluğu SOLA çarpıtır (diferansiyel)
    assert aq._rnd_svi(svi, k[:3], 100.0, 99.0, 0.25, 0.04) is None


def test_gulumseme_ucu_rnd_svi_tasir(monkeypatch):
    import test_tur123_quant_baglama as T123
    from fastapi.testclient import TestClient

    from nihai.web.web_dashboard import app
    monkeypatch.setattr(aq, "_provider", lambda: T123._Saglayici())
    monkeypatch.setattr(aq, "_asset_flags", lambda s: None)
    d = TestClient(app).get("/api/quant/smile?symbol=AAA").json()
    assert d["rnd_svi"]["n_negative"] == 0
    assert abs(d["rnd_svi"]["mass"] - d["rnd"]["mass"]) < 0.05
    json.dumps(d, allow_nan=False)


# ---------------------------------------------------------------------------
# 5) Risk: EVaR + yarı-varyans
# ---------------------------------------------------------------------------
def test_risk_evar_siralama_ve_yari_varyans(monkeypatch):
    import test_tur123_quant_baglama as T123
    monkeypatch.setattr(aq, "_provider", lambda: T123._Saglayici())
    d = aq.quant_risk("AAA", "1d", 400)
    t = d["tail"]
    assert t["hist_var"] <= t["hist_cvar"] <= t["evar_95"] + 1e-12
    assert t["hist_cvar_99"] <= t["evar_99"] + 1e-12
    yv = d["yari_varyans"]
    assert yv["asagi_vol"] ** 2 + yv["yukari_vol"] ** 2 == pytest.approx(yv["toplam_vol"] ** 2, rel=2e-3)


def test_yari_varyans_asimetri_isareti():
    rng = np.random.default_rng(4)
    r = rng.normal(0.001, 0.005, 2000)
    r[rng.random(2000) < 0.05] -= 0.04                                       # sert düşüşler
    yv = aq._yari_varyans(r, 252)
    assert yv["asimetri"] > 0.2 and yv["asagi_vol"] > yv["yukari_vol"]


# ---------------------------------------------------------------------------
# 6) Kelly: Bayes Kelly
# ---------------------------------------------------------------------------
def test_bayes_kelly_ortalama_klasik_indirim_kuantilden_ve_n_ile_erir():
    k = aq.quant_kelly(0.55, 1.5, 0.25, 0.02, 100)
    b100 = k["bayes"]
    b2000 = aq.quant_kelly(0.55, 1.5, 0.25, 0.02, 2000)["bayes"]
    assert b100["f_bayes"] == pytest.approx(k["kelly_fractional"] if k["kelly_fractional"] < 0.02 else 0.0625,
                                            abs=2e-3)
    assert b100["f_robust"] < b100["f_bayes"] and b100["kesinti"] > b2000["kesinti"] > 0
    assert b100["wins"] + b100["losses"] == 100
    assert aq._bayes_kelly_ozet(0.55, 1.5, 0, 0.25) is None


# ---------------------------------------------------------------------------
# 7) BULGU-124-5 — HAR-CJ örtüşmeyen günlük bloklarda
# ---------------------------------------------------------------------------
def _saatlik(n_gun=80, bar=7, tohum=1):
    rng = np.random.default_rng(tohum)
    r, t = [], []
    gun = pd.Timestamp("2026-06-01")
    for d in range(n_gun):
        g = gun + pd.Timedelta(days=d)
        for b in range(bar):
            x = rng.normal(0, 0.004)
            if rng.random() < 0.03:
                x += rng.choice([-1, 1]) * 0.03                              # iid sıçrama (kalıcı DEĞİL)
            r.append(x)
            t.append(str(g + pd.Timedelta(hours=14, minutes=30 + 60 * b))[:19])
    return np.array(r), t


def test_har_cj_gunluk_blokta_iid_sicrama_kalici_gorunmez():
    r, t = _saatlik()
    d = aq._har_cj(r, t)
    assert d is not None and d["n_gun"] == 80
    assert abs(d["jump_beta"]) < 0.4                                         # örtüşen pencerede ~0,95 çıkıyordu
    assert d["r2_har_rv_gunluk"] is not None and d["sicramali_gun"] > 0
    # Sıçrama serisi gerçekten günlük `jump_split`ten gelmeli (bağımsız yeniden hesap)
    from nihai.ai import microstructure as ms
    paylar, rv_g, j_g = [], [], []
    for g in range(80):
        js = ms.jump_split(r[g * 7:(g + 1) * 7])
        paylar.append(js["jump"] / js["rv"])
        rv_g.append(js["rv"])
        j_g.append(js["jump"])
    assert d["sicrama_payi_ort"] == pytest.approx(float(np.mean(paylar)), abs=1e-4)
    bagimsiz = ms.har_cj_fit(np.array(rv_g), np.array(j_g))                  # regresyona giden seri de aynı olmalı
    assert d["jump_beta"] == pytest.approx(bagimsiz["jump_beta"], abs=1e-4)
    assert d["r2"] == pytest.approx(bagimsiz["r2"], abs=1e-4)


def test_har_cj_kisa_seride_ve_uzunluk_uyumsuzlugunda_none():
    r, t = _saatlik(n_gun=20)
    assert aq._har_cj(r, t) is None
    r2, t2 = _saatlik()
    assert aq._har_cj(r2, t2[:-1]) is None


# ---------------------------------------------------------------------------
# 8) Emir Akışı yapıları
# ---------------------------------------------------------------------------
def _bar(i, o, h, lo, c, v=100.0):
    return {"t": 1_700_000_000_000 + 60_000 * i, "o": o, "h": h, "l": lo, "c": c, "v": v}   # t ≠ indeks


T0 = 1_700_000_000_000


def test_yapi_paketi_fvg_ve_supurme_dogru_yerde():
    bars = [_bar(i, 100, 100.5, 99.5, 100, 100 + i) for i in range(25)]
    bars[22] = _bar(22, 100, 101.0, 99.5, 100.9)
    bars[23] = _bar(23, 101.5, 103.0, 101.4, 102.8)
    bars[24] = _bar(24, 103.0, 104.0, 102.0, 103.5)                          # low 102 > high[22] 101 → yükseliş FVG
    y = O.yapi_paketi(bars)
    assert y["fvg"]["n"] >= 1 and any(g["yon"] == 1 and g["t"] == T0 + 60_000 * 24 for g in y["fvg"]["acik"])
    bars2 = [_bar(i, 100, 100.5, 99.5, 100) for i in range(25)]
    bars2[24] = _bar(24, 100, 101.5, 99.8, 100.2)                            # 20 barın tepesini delip içine kapanır
    y2 = O.yapi_paketi(bars2)
    assert y2["supurme"]["n_ust"] == 1 and y2["supurme"]["ust"] == [T0 + 60_000 * 24] and y2["supurme"]["son"] == 1
    json.dumps(y2, allow_nan=False)
    assert O.yapi_paketi(bars[:21]) is None


# ---------------------------------------------------------------------------
# 9) Bağlantılar
# ---------------------------------------------------------------------------
def test_katalog_yeni_referanslari_anar():
    from fastapi.testclient import TestClient

    from nihai.web.web_dashboard import app
    refs = {r for m in TestClient(app).get("/api/quant/catalog").json()["models"] for r in m["formul"]}
    for r in ("quant_math.evar", "quant_math.realized_semivariance", "portfolio.bayesian_kelly",
              "microstructure.har_cj_fit"):
        assert r in refs, r


def test_pano_yeni_bloklari_cagiriyor():
    for parca in ("t.evar_95", "t.evar_99", "d.yari_varyans", 'id="qm-k-n"', "&n_islem=${qmNum('qm-k-n', 100)}",
                  "d.bayes", "har.cj", "if (K.yapi && d.yapilar) ofYapiCiz(g, d, G);", 'id="of-k-yapi"',
                  "'of-k-vwap', 'of-k-yapi'", "d.rnd_svi", "const rs = d.rnd_svi;"):
        assert parca in HTML, parca
