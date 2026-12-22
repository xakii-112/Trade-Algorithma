"""Tur-189 — quant ve hesaplama modellerinin 3B hâlleri (`nihai/web/api_3b.py` + `nihai/web/pano_3b.js`).

Dört soru:
  1. SÖZLEŞME — 14 modelin her biri sahte veriyle şema `nihai.3b/1`e uyan, katı JSON'a (NaN'sız) yazılabilen bir sahne
     döndürüyor mu; veri yokken FAIL-SOFT mu; parametre/sembol doğrulaması (XSS dahil) kapıda mı?
  2. PARİTE — "3B model = 2B grafiğin eksik ekseni geri konmuş hâli" iddiası sayıyla: opsiyon yüzeyinin son vade satırı
     `/api/quant/options` fiyat eğrisi, Kelly kesiti `/api/quant/kelly` büyüme eğrisi, Almgren-Chriss γ=1e-6 satırı
     `/api/quant/execution` yörüngesi, MC 1× halinin p50 yolu `/api/quant/mc` yelpazesi, momentum işaret halinin son
     sütunu CANLI çekirdeğin skoru (`signals.quant.seriler`), boyutlama hücresi `RiskManager.size_stock`'un kendisi.
  3. DIŞA AKTARMA — OBJ/PLY ayrıştırılabilir (indeksler sınırda, başlık ASCII), CSV formül enjeksiyonuna kapalı, HTML
     gömülü JSON `</script>` ile kaçamaz, HTTP ucu dosyayı ek olarak + CSP ile verir.
  4. ÇİZİCİ (node) — her kamera açısında kutu tuvale SIĞIYOR (BULGU-189-3), iki yönlü renkte sıfır merkezde
     (BULGU-189-2), JS ↔ Python z-aralığı/renk konumu aynı, pano sekmesi bağlı.
"""
from __future__ import annotations

import datetime
import importlib
import inspect
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import nihai.web.api_3b as A
import nihai.web.api_quant as aq
from nihai.web.web_dashboard import app

client = TestClient(app)
KOK = Path(__file__).resolve().parents[1]
WEB = KOK / "nihai" / "web"
NODE = shutil.which("node")
JS = pytest.mark.skipif(NODE is None, reason="node kurulu değil — JS ölçülemedi")
PANEL = "AAA,BBB,CCC,DDD"


class _SahteSaglayici:
    """Deterministik bar + GERÇEK Black-Scholes fiyatlı opsiyon zinciri (3 vade: 30/60/95 gün)."""

    def get_bars(self, symbol, interval, lookback=200):
        n = min(int(lookback), 700)
        rng = np.random.default_rng(sum(map(ord, symbol)) * 7 + 3)
        r = rng.normal(0.0004, 0.012, n)
        r[n // 3: n // 3 + 15] *= 3.0
        close = 100.0 * np.exp(np.cumsum(r))
        op = close * (1 + rng.normal(0, 0.002, n))
        hi = np.maximum(op, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
        lo = np.minimum(op, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
        vol = rng.integers(100_000, 5_000_000, n).astype(float)
        idx = pd.date_range("2022-01-03", periods=n, freq="B")
        return pd.DataFrame({"open": op, "high": hi, "low": lo, "close": close, "volume": vol}, index=idx)

    def get_option_chain(self, symbol, expiry=None):
        bugun = aq._bugun_et()
        exps = [(bugun + datetime.timedelta(days=k)).isoformat() for k in (30, 60, 95)]
        if expiry is None:
            return {"all_expiries": exps}
        from nihai.ai.quant_math import bs_price

        t = max((datetime.date.fromisoformat(expiry) - bugun).days, 1) / 365.0
        k = np.arange(70.0, 131.0, 2.5)
        lm = np.log(k / 100.0)
        iv = 0.22 + 0.35 * lm ** 2 - 0.10 * lm + 0.02 * t
        cp = {tur: np.array([bs_price(100.0, float(kk), t, 0.04, float(s), tur) or 0.0
                             for kk, s in zip(k, iv, strict=True)]) for tur in ("c", "p")}

        def df(mid):
            return pd.DataFrame({"strike": k, "bid": mid * 0.98, "ask": mid * 1.02, "lastPrice": mid,
                                 "impliedVolatility": iv, "openInterest": 500, "volume": 100})

        return {"calls": df(cp["c"]), "puts": df(cp["p"]), "underlying_price": 100.0, "expiry": expiry,
                "all_expiries": exps}


def sahte_hazine(since: str = "2015-01-01") -> pd.DataFrame:
    """FRED Hazine panelinin sahtesi (ağ koruması FRED denemesini de hata sayar): 11 vade, 800 iş günü, eğimli eğri."""
    from nihai.data.fred_data import TREASURY_MATURITIES

    rng = np.random.default_rng(11)
    gun = pd.date_range("2023-01-02", periods=800, freq="B")
    egim = np.linspace(-1.0, 1.2, gun.size)[:, None]
    m = np.array(list(TREASURY_MATURITIES.values()))[None, :]
    y = 3.5 + egim * (1 - np.exp(-m / 3.0)) + 0.4 * np.exp(-m / 1.5) + rng.normal(0, 0.02, (gun.size, m.size))
    df = pd.DataFrame(y, index=gun, columns=list(TREASURY_MATURITIES))
    df.attrs["vadeler"] = dict(TREASURY_MATURITIES)
    return df


class _OluSaglayici:
    def get_bars(self, *a, **k):
        raise RuntimeError("sağlayıcı yok")

    def get_option_chain(self, *a, **k):
        raise RuntimeError("sağlayıcı yok")


@pytest.fixture(autouse=True)
def _onbellek_temiz():
    A._ONBELLEK.clear()
    yield
    A._ONBELLEK.clear()


@pytest.fixture
def sahte(monkeypatch):
    monkeypatch.setattr(aq, "_provider", lambda: _SahteSaglayici())
    monkeypatch.setattr(aq, "_asset_flags", lambda s: None)
    monkeypatch.setattr("nihai.data.fred_data.treasury_curve", sahte_hazine)      # Tur-190 verim eğrisi
    # Tur-197: zincir bulutu `opsiyon_zincir`i çağırır; o da vade içi olay takvimine (yfinance) sorar → ağ yok
    monkeypatch.setattr("nihai.data.event_calendar.days_to_next_earnings", lambda s: None)
    monkeypatch.setattr("nihai.data.event_calendar.ex_dividend_context", lambda s: (None, None))
    return _SahteSaglayici()


def _girdi(mid: str) -> dict:
    meta = A._MODELLER[mid]
    g = {"symbol": "AAA", "interval": "1d"}
    if "semboller" in meta["ortak"]:
        g["semboller"] = PANEL
    if mid in ("var_geritest", "kuyruk_kuantil"):     # Tur-194: sahte sağlayıcı ≤700 bar → pencere 250 (+250 ÖD gün)
        g["pencere"] = 250
    return g


# ===========================================================================
# 1) SÖZLEŞME
# ===========================================================================
def test_katalog_iki_grup_ve_zorunlu_alanlar():
    kat = A.katalog()
    assert len(kat) == len({m["id"] for m in kat}) >= 17                  # Tur-190: +SABR, TDA, verim eğrisi
    assert {m["grup"] for m in kat} == {"quant", "hesap"}
    assert sum(m["grup"] == "hesap" for m in kat) >= 4          # "normal hesaplama modelleri" de var
    for m in kat:
        assert (m["ortak"] == []) == (m["veri"] in ("saf", "fred"))     # girdisiz: saf ya da FRED (Tur-190)
        for alan in ("baslik", "soru", "anlatim", "oku", "kaynak", "tur", "veri"):
            assert m[alan], (m["id"], alan)
        assert "kur" not in m                                     # kurucu fonksiyon JSON'a sızmaz
    r = client.get("/api/3b/katalog").json()
    assert r["ok"] and r["sema"] == "nihai.3b/1" and r["sayi"] == len(kat)
    assert r["renk_duraklari"] == {k: list(v) for k, v in A.RENK_DURAKLARI.items()}


_ONEK = {"quant_math": "nihai.ai.quant_math", "options_math": "nihai.ai.options_math", "api_quant": "nihai.web.api_quant",
         "regime_hmm": "nihai.ai.regime_hmm", "portfolio": "nihai.ai.portfolio", "volume_profile": "nihai.ai.volume_profile",
         "signals": "nihai.signals", "risk_manager": "nihai.risk.risk_manager", "prob_sizing": "nihai.risk.prob_sizing",
         "config": "nihai.config", "numpy": "numpy", "fred_data": "nihai.data.fred_data", "tda": "nihai.ai.tda",
         "risk_geritest": "nihai.ai.risk_geritest", "econometrics": "nihai.ai.econometrics",       # Tur-194
         "opsiyon_degerleme": "nihai.ai.opsiyon_degerleme", "api_opsiyon": "nihai.web.api_opsiyon",  # Tur-197
         "advanced_math": "nihai.ai.advanced_math"}


def test_kaynak_referanslari_gercek_nesnelere_isaret_ediyor():
    """Katalogdaki her 'kaynak fonksiyon' gerçekten var — uydurma ad yok (Tur-56 formül kapısının 3B karşılığı)."""
    for m in A.katalog():
        for ref in m["kaynak"]:
            bas, _, kalan = ref.partition(".")
            modul = _ONEK[bas]
            parca = kalan.split(".")
            if bas == "signals":                       # signals.quant.seriler → nihai.signals.quant + seriler
                modul, parca = f"{modul}.{parca[0]}", parca[1:]
            nesne = importlib.import_module(modul)
            for ad in parca:
                nesne = getattr(nesne, ad)            # AttributeError = uydurma referans


def test_2b_karsiligi_gercek_rota():
    rotalar = {getattr(r, "path", None) for r in app.routes}
    for m in A.katalog():
        assert m["uc"] in rotalar, (m["id"], m["uc"])
    for yol in ("/api/3b/katalog", "/api/3b/sahne", "/api/3b/disa_aktar", "/pano3b.js"):
        assert yol in rotalar


@pytest.mark.parametrize("mid", sorted(A._MODELLER))
def test_her_model_sahte_veriyle_gecerli_sahne(mid, sahte):
    r = client.get("/api/3b/sahne", params={"model": mid, **_girdi(mid)})
    assert r.status_code == 200
    s = r.json()
    assert s["ok"] is True, s.get("reason")
    assert A.sahne_dogrula(s) == []
    json.dumps(s, allow_nan=False)                 # katı JSON: NaN/inf yok (null'a çevrilmiş)
    assert s["model"] == mid and s["haller"] and s["kaynak"] == A._MODELLER[mid]["kaynak"]
    if s["hal_kipi"] == "zaman":
        assert len(s["haller"]) > 1 and s["z_olcek"] == "ortak"


@pytest.mark.parametrize("mid", sorted(m for m, v in A._MODELLER.items() if v["veri"] != "saf"))
def test_veri_yokken_fail_soft(mid, monkeypatch):
    monkeypatch.setattr(aq, "_provider", lambda: _OluSaglayici())
    monkeypatch.setattr(aq, "_asset_flags", lambda s: None)

    def fred_yok(**k):
        raise RuntimeError("FRED yok")

    monkeypatch.setattr("nihai.data.fred_data.treasury_curve", fred_yok)
    r = client.get("/api/3b/sahne", params={"model": mid, **_girdi(mid)})
    assert r.status_code == 200
    assert r.json()["ok"] is False and r.json()["reason"]


@pytest.mark.parametrize("mid", sorted(m for m, v in A._MODELLER.items() if v["veri"] == "saf"))
def test_saf_modeller_saglayicisiz_calisir(mid, monkeypatch):
    monkeypatch.setattr(aq, "_provider", lambda: _OluSaglayici())
    assert A.sahne_kur(mid, {})["ok"] is True


@pytest.mark.parametrize("ham, parca", [
    ({"model": "yok"}, "Bilinmeyen"),
    ({"model": "garch_haber", "symbol": "<img src=x onerror=alert(1)>"}, "Geçersiz sembol"),
    ({"model": "garch_haber", "symbol": "AAA", "interval": "2d"}, "Bar aralığı"),
    ({"model": "opsiyon_yuzeyi", "sigma": "nan"}, "sonlu"),
    ({"model": "opsiyon_yuzeyi", "sigma": "99"}, "aralığında"),
    ({"model": "opsiyon_yuzeyi", "tur": "x"}, "olmalı"),
    ({"model": "mc_yogunluk", "symbol": "AAA", "paths": "abc"}, "sayı"),
    ({"model": "korelasyon_zaman", "semboller": "A" * 300}, "uzun"),
    ({"model": "korelasyon_zaman", "semboller": "AAA,<b>x</b>"}, "Geçersiz sembol"),
])
def test_parametre_dogrulamasi_kapida(ham, parca, sahte):
    s = client.get("/api/3b/sahne", params=ham).json()
    assert s["ok"] is False and parca in s["reason"]
    assert "<img" not in json.dumps(s) and "<b>" not in json.dumps(s)    # yansıtılmış girdi yok


def test_lookback_kirpilir_ve_tam_sayi_parametre_tamsayi(sahte):
    g, h = A.parametreleri_coz("mc_yogunluk", {"symbol": "AAA", "lookback": "999999", "horizon": "5.0"})
    assert h is None and g["lookback"] == 1500 and g["horizon"] == 5 and isinstance(g["horizon"], int)


def test_sema_dogrulayici_bozuk_sahneyi_yakalar():
    s = A.sahne_kur("almgren_chriss", {})
    assert A.sahne_dogrula(s) == []
    bozuklar = []
    b = json.loads(json.dumps(s)); b["haller"][0]["z"] = b["haller"][0]["z"][:-1]; bozuklar.append(b)
    b = json.loads(json.dumps(s)); b["haller"][0]["z"][0][0] = float("nan"); bozuklar.append(b)
    b = json.loads(json.dumps(s)); b["haller"][1]["ad"] = " "; bozuklar.append(b)
    b = json.loads(json.dumps(s)); b["renk"] = "gokkusagi"; bozuklar.append(b)
    b = json.loads(json.dumps(s)); b["haller"][0]["renk"] = "x"; bozuklar.append(b)
    b = json.loads(json.dumps(s)); b["eksen"]["x"]["etiketler"] = ["a"]; bozuklar.append(b)
    b = json.loads(json.dumps(s)); b["haller"][0]["z"] = [[None] * len(r) for r in b["haller"][0]["z"]]; bozuklar.append(b)
    b = json.loads(json.dumps(s)); b["z_aralik"] = [1.0, 0.0]; bozuklar.append(b)
    b = json.loads(json.dumps(s)); b["haller"][0]["ek_cizgiler"] = [{"x": [1], "y": [1], "z": [1]}]; bozuklar.append(b)
    b = json.loads(json.dumps(s)); b["isaretler"] = [{"x": None, "y": 1}]; bozuklar.append(b)
    for i, b in enumerate(bozuklar):
        assert A.sahne_dogrula(b), f"bozuk sahne {i} geçti"


def test_onbellek_ayni_istegi_yeniden_hesaplamaz(monkeypatch):
    sayac = {"n": 0}
    asil = A._MODELLER["kelly_yuzeyi"]["kur"]

    def say(g):
        sayac["n"] += 1
        return asil(g)

    monkeypatch.setitem(A._MODELLER["kelly_yuzeyi"], "kur", say)
    A.sahne_kur("kelly_yuzeyi", {})
    A.sahne_kur("kelly_yuzeyi", {})
    assert sayac["n"] == 1


# ===========================================================================
# 2) PARİTE — 3B'nin kesiti 2B grafiğin kendisi
# ===========================================================================
def test_opsiyon_yuzeyi_son_vadesi_2b_egrisinin_kendisi():
    p = {"s": 100, "k": 105, "t": 0.4, "r": 0.03, "sigma": 0.3}
    for tur in ("c", "p"):
        s = A.sahne_kur("opsiyon_yuzeyi", {**p, "tur": tur})
        d2 = client.get("/api/quant/options", params={**p, "kind": tur}).json()
        H = {h["ad"]: h for h in s["haller"]}
        np.testing.assert_allclose(s["x"], d2["spot_grid"][::2], atol=1e-4)
        np.testing.assert_allclose(H["Fiyat"]["z"][-1], d2["price_curve"][::2], atol=2e-4)
        for ad, anahtar in (("Delta", "delta"), ("Gamma", "gamma"), ("Theta (takvim günü)", "theta"),
                            ("Vega (1 puan IV)", "vega")):
            np.testing.assert_allclose(H[ad]["z"][-1], d2["greeks_curve"][anahtar][::2], atol=2e-6)
        for ad in ("Vanna", "Volga", "Charm"):
            np.testing.assert_allclose(H[ad]["z"][-1], d2["greeks_ext_curve"][ad.lower()][::2], atol=2e-6)


def test_kelly_kesiti_2b_buyume_egrisinin_kendisi():
    d2 = client.get("/api/quant/kelly", params={"p_win": 0.55, "win_loss": 1.5}).json()
    # 2B uç `f_grid`i 4 haneye YUVARLAYARAK döndürür; kıyas ucun kendi (yuvarlanmamış) ızgarasıyla yapılır.
    np.testing.assert_allclose(A.kelly_buyume(0.55, 1.5, np.linspace(0.0, 0.99, 200)), d2["growth"], atol=1e-6)
    s = A.sahne_kur("kelly_yuzeyi", {})
    hal = next(h for h in s["haller"] if h["ad"] == "b = 1.5")
    j = int(np.argmin(np.abs(np.array(s["y"]) - 0.55)))
    assert abs(s["y"][j] - 0.55) < 1e-9
    np.testing.assert_allclose(hal["z"][j], A.kelly_buyume(0.55, 1.5, s["x"]), atol=2e-6)


def test_almgren_chriss_gamma_kesiti_2b_yorungesi():
    d2 = client.get("/api/quant/execution").json()                 # varsayılan γ = 1e-6
    s = A.sahne_kur("almgren_chriss", {})
    j = int(np.argmin(np.abs(np.array(s["y"]) - (-6.0))))
    assert abs(s["y"][j] + 6.0) < 1e-9
    np.testing.assert_allclose(s["haller"][0]["z"][j], d2["trajectory"], atol=0.01)


def test_mc_bir_kat_halinin_medyani_2b_yelpazesi(sahte):
    q = {"symbol": "AAA", "interval": "1d", "lookback": 500, "horizon": 21, "paths": 2000, "seed": 7}
    s = A.sahne_kur("mc_yogunluk", q)
    d2 = client.get("/api/quant/mc", params=q).json()
    hal = next(h for h in s["haller"] if h["ad"] == "σ × 1")
    np.testing.assert_allclose(hal["p50"], d2["fan"]["p50"], rtol=0, atol=2e-3)
    for h in s["haller"]:                                           # her adımın olasılık kütlesi ≤ %100
        tot = np.nansum(np.array(h["z"], dtype=float), axis=0)
        assert np.all(tot <= 100.0 + 1e-6) and np.all(tot > 90.0)


def test_momentum_isaret_hali_canli_cekirdek_skoru(sahte):
    from nihai.signals import quant as Q

    s = A.sahne_kur("tsmom_ufuk", {"symbol": "AAA", "lookback": 700})
    isaret = next(h for h in s["haller"] if h["ad"].startswith("İşaret"))
    son = [isaret["z"][s["y"].index(float(h))][-1] for h in Q.UFUKLAR]
    close = aq._ohlc("AAA", "1d", 700)["close"]
    assert abs(float(np.mean(son)) - float(Q.seriler(close)[0][-1])) < 1e-12
    # Mutasyon 1/20 kaçtı (ufku bir gün kaydırmak işaret ortalamasını nadiren değiştirir) → değerin KENDİSİ ve tüm
    # örneklenmiş tarihlerde çekirdek skoru kıyaslanır.
    lc = np.log(close)
    ham = next(h for h in s["haller"] if h["ad"] == "Log getiri")
    for h in A._TSMOM_UFUK:
        assert abs(ham["z"][s["y"].index(float(h))][-1] - 100.0 * (lc[-1] - lc[-1 - h])) < 1e-3
    idx = A._seyrek_indeks(close.size, 120, max(A._TSMOM_UFUK))
    skor = Q.seriler(close)[0][idx]
    ort = np.mean([isaret["z"][s["y"].index(float(h))] for h in Q.UFUKLAR], axis=0)
    np.testing.assert_allclose(ort, skor, atol=1e-12)
    assert A.sahne_kur("tsmom_ufuk", {"symbol": "AAA", "interval": "1h"})["ok"] is False   # gün sözleşmesi


def test_oynaklik_yuzeyi_son_hucre_tahmincinin_kendisi(sahte):
    from nihai.ai import quant_math as qm

    s = A.sahne_kur("oynaklik_yuzeyi", {"symbol": "AAA", "lookback": 600})
    close = aq._ohlc("AAA", "1d", 600)["close"]
    j = s["y"].index(21.0)
    beklenen = qm.annualize_vol(qm.vol_close_to_close(close[-22:]), 252) * 100.0
    assert abs(s["haller"][0]["z"][j][-1] - beklenen) < 1e-3


def test_gosterge_yuzeyi_rsi14_panel_degeri(sahte):
    from nihai.signals import strategy as st

    s = A.sahne_kur("gosterge_yuzeyi", {"symbol": "AAA", "lookback": 500})
    rsi = next(h for h in s["haller"] if h["ad"] == "RSI")
    df = aq._bars_raw("AAA", "1d", 500)
    assert abs(rsi["z"][s["y"].index(14.0)][-1] - float(st.rsi(df["close"], 14).iloc[-1])) < 1e-3
    assert rsi["ek_cizgiler"][0]["z"] == rsi["z"][s["y"].index(14.0)]      # turuncu sırt = panel periyodu


def test_garch_hali_modelin_kendi_denklemi_ve_simetrik(sahte):
    from nihai.ai import quant_math as qm

    s = A.sahne_kur("garch_haber", {"symbol": "AAA", "lookback": 700})
    hal = next(h for h in s["haller"] if h["ad"].startswith("GARCH(1,1)"))
    rets = qm.log_returns(aq._ohlc("AAA", "1d", 700)["close"])
    fit = qm.garch11_fit(rets)
    sd = float(np.std(rets - np.mean(rets), ddof=1))
    i, j = 30, 7
    e, sig = s["x"][i] * sd, s["y"][j] / (math.sqrt(252) * 100.0)
    beklenen = math.sqrt(fit["omega"] + fit["alpha"] * e * e + fit["beta"] * sig * sig) * math.sqrt(252) * 100
    assert abs(hal["z"][j][i] - beklenen) < 1e-3
    z = np.array(hal["z"], dtype=float)
    np.testing.assert_allclose(z, z[:, ::-1], atol=1e-3)          # simetrik: ε ↔ −ε aynı tepki


def test_rejim_seritleri_2b_olasilik_yolu(sahte):
    s = A.sahne_kur("rejim_olasilik", {"symbol": "AAA", "lookback": 500})
    d2 = aq.quant_regime(symbol="AAA", interval="1d", lookback=500)
    probs = d2["hmm"]["state_probs"]
    idx = A._seyrek_indeks(len(d2["dates"]), 260)
    for j, c in enumerate(s["haller"][0]["cizgiler"]):
        assert c["z"] == [probs[j][int(t)] for t in idx]
    assert s["z_aralik"] == [0.0, 1.0]


def test_portfoy_agirliklari_2b_ucun_ciktisi(sahte):
    s = A.sahne_kur("portfoy_agirlik", {"semboller": PANEL, "lookback": 250})
    d2 = aq.quant_portfolio(symbols=PANEL, interval="1d", lookback=250, max_weight=0.30)
    yontemler = s["eksen"]["y"]["etiketler"]
    assert yontemler == list(d2["methods"])
    assert s["haller"][0]["z"] == [d2["methods"][y]["weights"] for y in yontemler]
    assert s["haller"][1]["z"] == [d2["methods"][y]["risk_contrib"] for y in yontemler]


def test_iv_yuzeyi_dupire_blogu_ve_yayik_vadeler(sahte):
    s = A.sahne_kur("iv_yuzeyi", {"symbol": "AAA"})
    d2 = aq.quant_smile(symbol="AAA", term=True, vade_secimi="yayik")
    assert s["haller"][0]["z"] == [[None if v is None else A._f(100 * v, 3) for v in r]
                                   for r in d2["dupire"]["implied_vol"]]
    assert len(s["y"]) == 3 and s["y"][-1] > 60                        # 30/60/95 günlük üç dilim


def test_boyut_hucresi_risk_motorunun_kendisi(monkeypatch):
    import nihai.config as C
    from nihai.risk.prob_sizing import prob_to_size_mult
    from nihai.risk.risk_manager import PortfolioState, RiskManager

    monkeypatch.setattr(C, "PROB_SIZING_ENABLED", False)
    s = A.sahne_kur("boyut_yuzeyi", {"ozkaynak": 50000})
    i, j = 5, 20
    d, p = s["x"][i], s["y"][j]
    rm = RiskManager(PortfolioState(equity=50000.0, ath_equity=50000.0, cash_balance=50000.0))
    carp = prob_to_size_mult(p, p_lo=C.PROB_SIZING_P_LO, p_hi=C.PROB_SIZING_P_HI, floor=C.PROB_SIZING_FLOOR)
    chk = rm.size_stock(100.0, 100.0 * (1 - d / 100.0), symbol="X", side="LONG", confidence_multiplier=carp)
    assert abs(s["haller"][0]["z"][j][i] - chk.sizing["notional"] / 50000 * 100) < 1e-2
    canli = np.array(s["haller"][1]["z"], dtype=float)                # PROB_SIZING kapalı → p ekseni etkisiz
    np.testing.assert_allclose(canli, np.repeat(canli[:1], canli.shape[0], axis=0))


def test_hacim_profili_paylari_yuz_ve_poc_tepede(sahte):
    s = A.sahne_kur("hacim_profili", {"symbol": "AAA", "lookback": 400, "blok": 10})
    hal = s["haller"][0]
    poc = hal["ek_cizgiler"][0]
    for c in hal["cizgiler"]:
        assert abs(sum(c["z"]) - 100.0) < 0.05
    for c, pz in zip(hal["cizgiler"], poc["z"], strict=True):
        assert abs(max(c["z"]) - pz) < 1e-6


# ===========================================================================
# 3) BULGULAR — regresyon kapıları
# ===========================================================================
def test_BULGU_189_1_kayan_nokta_gurultusu_iki_yonlu_olcek_secmez():
    """Derin OTM kısa vadeli BS fiyatı −1e-12 üretir; eski `min < 0 < max` fiyat yüzeyini sıfır merkezli ölçeğe itip
    kutunun yarısını boşaltıyordu."""
    z = np.array([[0.0, -1e-12, 5.0], [1.0, 2.0, 60.0]])
    assert A._oto_renk(z) == "sirali"
    assert A._oto_renk(np.array([[-0.4, 0.3]])) == "iki_yonlu"
    s = A.sahne_kur("opsiyon_yuzeyi", {"tur": "c"})
    renk = {h["ad"]: h["renk"] for h in s["haller"]}
    assert renk["Fiyat"] == renk["Gamma"] == renk["Vega (1 puan IV)"] == "sirali"
    assert renk["Vanna"] == "iki_yonlu"
    assert "if a.size and float(a.min()) < 0.0 < float(a.max())" not in inspect.getsource(A._oto_renk)


def test_BULGU_189_2_iki_yonlu_renkte_sifir_merkezde():
    """Asimetrik sabit aralıkta (Kelly −0,25…0,6) sıfır eskiden 0,29'a (mavi) düşüyordu."""
    assert A._renk_konumu(0.0, -0.25, 0.6, "iki_yonlu") == 0.5
    assert A._renk_konumu(0.6, -0.25, 0.6, "iki_yonlu") == 1.0
    assert abs(A._renk_konumu(-0.25, -0.25, 0.6, "iki_yonlu") - (0.5 - 0.25 / 1.2)) < 1e-12
    assert A._renk_konumu(5.0, 0.0, 10.0, "sirali") == 0.5


def test_BULGU_189_4_gunluk_vadeli_dayanakta_yayik_secim_yuzeyi_genisletir():
    """SPY/QQQ'da her gün vade var: 'ilk 6 vade' yalnız 5 günü kapsıyordu (ölçüldü: 2–14 gün); 3B yüzey 'yayik' ister."""
    bugun = datetime.date(2026, 12, 17)
    vadeler = [(bugun + datetime.timedelta(days=d)).isoformat() for d in range(1, 400)]
    assert aq._vade_dilimleri(vadeler, bugun.isoformat(), "ilk") == vadeler[:6]          # 2B panel: bit-denk
    yayik = aq._vade_dilimleri(vadeler, bugun.isoformat(), "yayik")
    gun = [(datetime.date.fromisoformat(v) - bugun).days for v in yayik]
    assert gun == [7, 14, 30, 60, 91, 182] and yayik == sorted(set(yayik))
    assert inspect.signature(aq.quant_smile).parameters["vade_secimi"].default == "ilk"
    assert "[x for x in exps if x > today][:6]" not in inspect.getsource(aq.quant_smile)
    seyrek = [(bugun + datetime.timedelta(days=d)).isoformat() for d in (30, 60)]
    assert aq._vade_dilimleri(seyrek, bugun.isoformat(), "yayik") == seyrek               # tekrar seçilmez


def test_gorunum_kirpmasi_veriyi_degistirmez_beyan_eder():
    z = [[10.0 + i * 0.1 for i in range(20)] for _ in range(5)]
    z[2][3] = 1400.0
    k = A._gorunum_kirpmasi(z)
    assert k and k["n"] == 1 and k["en_buyuk"] == 1400.0 and k["aralik"][1] < 1400.0
    assert z[2][3] == 1400.0
    assert A._gorunum_kirpmasi([[1.0, 2.0, 3.0] * 5]) is None


# ===========================================================================
# 4) DIŞA AKTARMA
# ===========================================================================
def _obj_ayristir(metin: str) -> tuple[list, list, list]:
    V, F, L = [], [], []
    for satir in metin.splitlines():
        p = satir.split()
        if not p or p[0].startswith("#"):
            continue
        if p[0] == "v":
            V.append([float(x) for x in p[1:]])
        elif p[0] == "f":
            F.append([int(x) for x in p[1:]])
        elif p[0] == "l":
            L.append([int(x) for x in p[1:]])
    return V, F, L


@pytest.mark.parametrize("mid", ["opsiyon_yuzeyi", "almgren_chriss", "kelly_yuzeyi", "boyut_yuzeyi"])
def test_obj_ve_ply_gecerli_model_dosyasi(mid):
    s = A.sahne_kur(mid, {})
    for hal in range(len(s["haller"])):
        obj = A.sahne_obj(s, hal)
        assert obj.isascii()
        V, F, _ = _obj_ayristir(obj)
        n_dolu = sum(v is not None for r in s["haller"][hal]["z"] for v in r)
        assert len(V) == n_dolu and F
        assert all(1 <= k <= len(V) for f in F for k in f)
        v = np.array(V)
        assert v[:, :2].min() >= 0 and v[:, :2].max() <= 1 and v[:, 2].min() >= 0 and v[:, 2].max() <= 0.6 + 1e-9
        assert v[:, 3:].min() >= 0 and v[:, 3:].max() <= 1
        ply = A.sahne_ply(s, hal)
        bas, govde = ply.split("end_header\n")
        assert bas.isascii()
        nv = int(re.search(r"element vertex (\d+)", bas).group(1))
        nf = int(re.search(r"element face (\d+)", bas).group(1))
        satirlar = govde.strip().splitlines()
        assert nv == len(V) and len(satirlar) == nv + nf
        assert all(int(k) < nv for s_ in satirlar[nv:] for k in s_.split()[1:])


def test_cubuk_ve_cizgi_disa_aktarimi(sahte):
    s = A.sahne_kur("korelasyon_zaman", {"semboller": PANEL})
    V, F, _ = _obj_ayristir(A.sahne_obj(s, 0))
    n = sum(v is not None for r in s["haller"][0]["z"] for v in r)
    assert len(V) == 8 * n and len(F) == 12 * n                         # her çubuk 8 köşe / 12 üçgen
    s = A.sahne_kur("rejim_olasilik", {"symbol": "AAA"})
    V, F, L = _obj_ayristir(A.sahne_obj(s, 0))
    assert not F and len(L) >= 2
    assert "element edge" in A.sahne_ply(s, 0)


def test_csv_tum_haller_ve_formul_enjeksiyonu_kapali():
    s = A.sahne_kur("almgren_chriss", {})
    satir = A.sahne_csv(s).strip().splitlines()
    assert len(satir) == 2 + sum(len(s["x"]) * len(s["y"]) for _ in s["haller"])
    kotu = json.loads(json.dumps(s))
    kotu["haller"][0]["ad"] = "=HYPERLINK(\"http://x\")"
    csv = A.sahne_csv(kotu)
    assert "\n=HYPERLINK" not in csv and "'=HYPERLINK" in csv
    kelly = A.sahne_csv(A.sahne_kur("kelly_yuzeyi", {}))
    assert ",-0." in kelly and ",'-" not in kelly                       # negatif SAYI tırnaklanmaz


def test_html_gomulu_json_script_etiketinden_kacamaz():
    s = A.sahne_kur("kelly_yuzeyi", {})
    s = json.loads(json.dumps(s))
    s["baslik"] = "</script><script>alert(1)</script>"
    s["notlar"] = ["<img src=x onerror=alert(2)>"]
    h = A.sahne_html(s)
    assert "<script>alert(1)" not in h and "onerror=alert(2)>" not in h.replace("&lt;img", "")
    assert h.count("<script>") == 2 and "Nihai3B" in h and "\\u003c/script" in h
    assert "cdn." not in h and "http" not in h.split("<script>")[0]      # dış bağımlılık yok (çevrimdışı)


def test_disa_aktar_ucu_ek_dosya_ve_csp():
    r = client.get("/api/3b/disa_aktar", params={"model": "kelly_yuzeyi", "bicim": "html"})
    assert r.status_code == 200 and r.headers["content-disposition"].startswith("attachment;")
    assert "script-src 'unsafe-inline'" in r.headers["content-security-policy"]
    assert "default-src 'none'" in r.headers["content-security-policy"]
    r = client.get("/api/3b/disa_aktar", params={"model": "kelly_yuzeyi", "bicim": "obj", "hal": 3})
    assert r.status_code == 200 and 'nihai3b_kelly_yuzeyi_hal3.obj' in r.headers["content-disposition"]
    assert client.get("/api/3b/disa_aktar", params={"model": "kelly_yuzeyi", "bicim": "exe"}).status_code == 400
    assert client.get("/api/3b/disa_aktar", params={"model": "kelly_yuzeyi", "bicim": "obj", "hal": 9}).status_code == 400
    assert client.get("/api/3b/disa_aktar", params={"model": "yok", "bicim": "obj"}).status_code == 422


def test_cli_liste_ve_dosya(tmp_path, capsys):
    assert A.main(["--liste"]) == 0
    cikti = capsys.readouterr().out
    assert all(m in cikti for m in A._MODELLER)
    hedef = tmp_path / "k.obj"
    assert A.main(["--model", "kelly_yuzeyi", "--bicim", "obj", "--hal", "1", "--cikti", str(hedef)]) == 0
    assert hedef.read_bytes().startswith(b"# Nihai 3B") and b"\r\n" not in hedef.read_bytes()
    assert A.main(["--model", "opsiyon_yuzeyi", "--param", "sigma=99"]) == 1


# ===========================================================================
# 5) PANO + ÇİZİCİ
# ===========================================================================
HTML = (WEB / "web_dashboard.html").read_text(encoding="utf-8")
JS_KAYNAK = (WEB / "pano_3b.js").read_text(encoding="utf-8")


def test_pano_sekmesi_bagli():
    assert re.search(r'aria-controls="tab-3b" onclick="switchTab\(\'tab-3b\', this\)"', HTML)
    modeller = HTML[HTML.index('<span class="tab-group-label">Modeller</span>'):]
    assert modeller.index('aria-controls="tab-3b"') < modeller.index("</div>")       # Modeller grubunda
    assert '<div id="tab-3b" class="tab-content">' in HTML
    assert "if (tabId === 'tab-3b' && typeof ucBoyutAc === 'function') ucBoyutAc();" in HTML
    assert HTML.index('<script src="/pano3b.js"></script>') < HTML.index("[pano modülü m01-rawSignals]")
    for fn in ("ucBoyutAc", "ucBoyutCiz", "ucBoyutIndir", "ucBoyutKamera", "ucBoyutOynat", "ucBoyutModelDegisti"):
        assert f"function {fn}(" in HTML
    blok = HTML[HTML.index("[pano modülü m12-uc-boyut]"):]
    blok = blok[: blok.index("</script>")]
    assert ".innerHTML = m." not in blok and "innerHTML = s." not in blok             # sunucu metni textContent ile
    r = client.get("/pano3b.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert r.headers["cache-control"] == "no-store" and "function Nihai3B(" in r.text


def test_js_renk_duraklari_python_ile_ayni():
    for ad, duraklar in A.RENK_DURAKLARI.items():
        m = re.search(ad + r": \[([^\]]+)\]", JS_KAYNAK)
        assert m, ad
        assert [x.strip().strip("'") for x in m.group(1).split(",")] == list(duraklar)


def test_cizici_bagimsiz_ve_eval_kullanmaz():
    assert "new Function" not in JS_KAYNAK and "eval(" not in JS_KAYNAK
    assert "fetch(" not in JS_KAYNAK and "http" not in JS_KAYNAK.split("*/", 1)[1]      # ağ yok, CDN yok


_HARNESS = r"""
const fs = require("fs"); const vm = require("vm");
const [jsYol, girdiYol] = process.argv.slice(2);
const kayit = { nokta: [], fill: 0 };
function ctx2d() {
  const t = {};
  return new Proxy(t, { get(o, k) {
    if (k === "measureText") return s => ({ width: String(s).length * 6 });
    if (k === "moveTo" || k === "lineTo") return (x, y) => { kayit.nokta.push([x, y]); };
    if (k === "fill") return () => { kayit.fill++; };
    if (k in o) return o[k];
    return () => {};
  }, set(o, k, v) { o[k] = v; return true; } });
}
function el(tag) {
  return { tag, style: {}, children: [], clientWidth: 1000, clientHeight: 620, appendChild(c) { this.children.push(c); return c; },
    setAttribute() {}, addEventListener() {}, getContext() { return this._c || (this._c = ctx2d()); },
    getBoundingClientRect() { return { left: 0, top: 0, width: 1000, height: 620 }; }, toDataURL() { return "data:,"; } };
}
const ctx = { console, Math, JSON, Number, String, Array, Object, isFinite, parseInt, Infinity, NaN, Proxy,
  setInterval: () => 1, clearInterval() {}, requestAnimationFrame: () => 1, cancelAnimationFrame() {},
  performance: { now: () => 0 }, getComputedStyle: () => ({ position: "relative" }), document: { createElement: el },
  devicePixelRatio: 1, addEventListener() {} };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(jsYol, "utf8"), ctx);
const N = ctx.Nihai3B, girdi = JSON.parse(fs.readFileSync(girdiYol, "utf8")), out = { sahne: {} };
const g = new N(el("div"), {});
for (const [ad, s] of Object.entries(girdi.sahneler)) {
  const o = { kamera: {}, zar: s.haller.map(h => N.zAraligi(s, h)) };
  g.yukle(s);
  for (const kam of ["izometrik", "ust", "on", "yan"]) {
    kayit.nokta = []; kayit.fill = 0;
    g.kamera(kam);
    const xs = kayit.nokta.map(p => p[0]), ys = kayit.nokta.map(p => p[1]);
    o.kamera[kam] = { fill: kayit.fill, xmin: Math.min(...xs), xmax: Math.max(...xs), ymin: Math.min(...ys),
                      ymax: Math.max(...ys), hover: g._noktalar.length };
  }
  for (let i = 0; i < s.haller.length; i++) g.halSec(i, false);
  o.halSon = g.halIdx;
  out.sahne[ad] = o;
}
out.konum = girdi.konum.map(([v, lo, hi, olcek]) => N.renkKonumu([lo, hi], olcek)(v));
console.log(JSON.stringify(out));
"""


@JS
def test_cizici_her_kamerada_tuvale_sigar_ve_python_ile_ayni_araligi_kullanir(tmp_path, sahte):
    """BULGU-189-3: sabit ölçek izometrik açıda kutunun ön köşesini tuvalin 20+ px dışına taşıyordu (ölçüldü)."""
    sahneler = {"opsiyon": A.sahne_kur("opsiyon_yuzeyi", {}), "kelly": A.sahne_kur("kelly_yuzeyi", {}),
                "korelasyon": A.sahne_kur("korelasyon_zaman", {"semboller": PANEL}),
                "rejim": A.sahne_kur("rejim_olasilik", {"symbol": "AAA"}),
                "hacim": A.sahne_kur("hacim_profili", {"symbol": "AAA"}),
                "iv": A.sahne_kur("iv_yuzeyi", {"symbol": "AAA"}),
                "mc": A.sahne_kur("mc_yogunluk", {"symbol": "AAA"}),             # ortak ölçek, sabit aralıksız
                "boyut": A.sahne_kur("boyut_yuzeyi", {})}
    assert sahneler["mc"]["z_olcek"] == "ortak" and "z_aralik" not in sahneler["mc"]
    assert all(s["ok"] for s in sahneler.values())
    konum = [[0.0, -0.25, 0.6, "iki_yonlu"], [0.3, -0.25, 0.6, "iki_yonlu"], [5.0, 0.0, 10.0, "sirali"],
             [-3.0, -4.0, 2.0, "sirali"]]
    girdi = tmp_path / "girdi.json"
    girdi.write_text(json.dumps({"sahneler": sahneler, "konum": konum}), encoding="utf-8")
    js = tmp_path / "harness.js"
    js.write_text(_HARNESS, encoding="utf-8")
    r = subprocess.run([NODE, str(js), str(WEB / "pano_3b.js"), str(girdi)], capture_output=True, text=True,
                       encoding="utf-8", timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    out = json.loads(r.stdout)
    for ad, o in out["sahne"].items():
        s = sahneler[ad]
        for i, h in enumerate(s["haller"]):
            np.testing.assert_allclose(o["zar"][i], A._z_araligi(s, h), rtol=1e-12, err_msg=ad)
        for kam, k in o["kamera"].items():
            assert k["fill"] > 0 and k["hover"] > 0, (ad, kam)
            assert k["xmin"] >= 0 and k["xmax"] <= 1000 and k["ymin"] >= 0 and k["ymax"] <= 620, (ad, kam, k)
        assert o["halSon"] == len(s["haller"]) - 1
    beklenen = [A._renk_konumu(v, lo, hi, ol) for v, lo, hi, ol in konum]
    np.testing.assert_allclose(out["konum"], beklenen, rtol=1e-12)
