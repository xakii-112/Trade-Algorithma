"""Tur-122 — quant sinyal aileleri (7 model), canlı gölge ölçü, pano/plan bağlantısı, ön-kayıtlı ileri sınama.

Üç soru: (1) AİLELER DOĞRU MU (aralık, tanım aralığı, nedensellik, kesitsel sıra, kırılım/12-1/dönüş/52h tanımları,
EWMAC'ın Tur-121 ile aynılığı), (2) BAĞLANDI MI ve KARARI DEĞİŞTİRMİYOR MU (strateji gölge metadata'sı yalnız canlı yolda,
karar alanları açık/kapalı bit-denk; karar zinciri; hisse detayı; `/api/quant/aileler`; plan varsayılanı karneden; gece
görevi adımı; yarım gün barı atılıyor mu — BULGU-122-1), (3) ÖN-KAYIT ve İLERİ SINAMA KORUNUYOR MU (karnenin hükmü,
kilit yapısı, yalnız-sona-ekleme, uyuşmazlıkta yazmama, aşama/karar kuralı, haftalık bekçi, ön-kayıt belgesinin değişmemesi).
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nihai.signals import quant as Q
from nihai.signals import quant_aileler as QA
from nihai.signals import quant_portfoy as QP

ROOT = Path(__file__).resolve().parents[1]


def _seri(n=800, mu=0.0, sig=0.01, seed=0):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(mu, sig, n)))


def _panel(N=6, T=700, seed=0, gec=None):
    rng = np.random.default_rng(seed)
    C = np.vstack([100 * np.exp(np.cumsum(rng.normal(0.0004 * (j - 2), 0.012, T))) for j in range(N)]).T
    if gec is not None:
        C[:gec, -1] = np.nan
    return C


# ---------------------------------------------------------------------------------------------------
# 1) AİLELER DOĞRU MU
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("aile", QA.TEKIL_AILELER)
def test_tekil_aileler_aralik_tanim_ve_nedensellik(aile):
    c = _seri(900, seed=4)
    s = QA.tekil_seri(c, aile)
    ilk = QA.MIN_BAR - 1 if aile == "tsmom" else QA.MIN_BAR          # TSMOM 252'den (MIN_BAR bir SAYI), ötekiler 253'ten
    assert np.isnan(s[:ilk]).all() and np.isfinite(s[ilk:]).all()
    assert np.nanmin(s) >= -1.0 and np.nanmax(s) <= 1.0
    c2 = c.copy()
    c2[600:] *= np.exp(np.random.default_rng(1).normal(0, 0.05, c2[600:].size))
    s2 = QA.tekil_seri(c2, aile)
    assert np.array_equal(s[:600], s2[:600], equal_nan=True) and not np.array_equal(s[600:], s2[600:])


@pytest.mark.parametrize("aile", QA.AILELER)
def test_panel_skorlari_nedensel_ve_aralikta(aile):
    C = _panel(gec=300)
    S = QA.panel_skorlari(C, aile)
    assert np.nanmin(S) >= -1.0 and np.nanmax(S) <= 1.0
    assert np.isnan(S[: QA.MIN_BAR - 1]).all()
    C2 = C.copy()
    C2[500:] *= np.exp(np.random.default_rng(2).normal(0, 0.05, C2[500:].shape))
    assert np.array_equal(S[:500], QA.panel_skorlari(C2, aile)[:500], equal_nan=True)


def test_tekil_aile_paneli_sutunun_kendi_gunlerinde():
    C = _panel(gec=300)
    S = QA.panel_skorlari(C, "kirilim")
    m = np.isfinite(C[:, -1])
    np.testing.assert_array_equal(S[m, -1], QA.kirilim_seri(C[m, -1]))
    assert np.isnan(S[~m, -1]).all()


def test_ewmac_tur121_ile_ayni_nesne_ve_tanim():
    assert QP.ewmac_seri is QA.ewmac_seri and QP.EWMAC_CIFTLERI == QA.EWMAC_CIFTLERI
    assert QP.SKOR_AILELERI == QA.AILELER and len(QA.AILELER) == 7


def test_kirilim_tanimi():
    yukari = np.linspace(100, 200, 600)
    assert QA.kirilim_seri(yukari)[-1] == pytest.approx(1.0, abs=1e-6)        # hep zirvede → +1
    assert QA.kirilim_seri(yukari[::-1])[-1] == pytest.approx(-1.0, abs=1e-6)  # hep dipte → −1
    assert QA.kirilim_seri(np.full(600, 50.0))[-1] == 0.0                     # aralık 0 → katkı 0, NaN değil


def test_kesitsel_sira_esleme_esitlik_ve_asgari():
    ham = np.array([[1.0, 2.0, 3.0, np.nan], [5.0, 5.0, 1.0, 9.0], [1.0, 2.0, np.nan, np.nan]])
    s = QA.kesitsel_sira(ham)
    np.testing.assert_allclose(s[0, :3], [-1.0, 0.0, 1.0])
    assert np.isnan(s[0, 3])
    np.testing.assert_allclose(s[1], [0.0, 0.0, -1.0, 1.0])     # eşitlikte ortalama sıra (2,5 → 0)
    assert np.isnan(s[2]).all()                                  # 2 aktif < KESIT_MIN


def test_kesitsel_ham_girdiler():
    c = _seri(600, seed=7)
    lc = np.log(c)
    t = 500
    assert QA.mom_12_1(c)[t] == pytest.approx(lc[t - 21] - lc[t - 252], abs=1e-12)    # son ay ATLANIR
    assert QA.getiri_21(c)[t] == pytest.approx(lc[t] - lc[t - 21], abs=1e-12)
    assert QA.yakinlik_52h(c)[t] == pytest.approx(c[t] / c[t - 251: t + 1].max() - 1, abs=1e-12)
    C = np.vstack([_seri(600, mu=m, seed=i) for i, m in enumerate((-0.002, 0.0, 0.002))]).T
    son = len(C) - 1
    d = QA.panel_skorlari(C, "donus")[son]
    r21 = np.array([QA.getiri_21(C[:, j])[son] for j in range(3)])
    assert d[np.argmax(r21)] == -1.0 and d[np.argmin(r21)] == 1.0                  # dönüş = TERS sıra
    k = QA.panel_skorlari(C, "kesitsel")[son]
    m12 = np.array([QA.mom_12_1(C[:, j])[son] for j in range(3)])
    assert k[np.argmax(m12)] == 1.0


def test_birlesik_bilesenleri_olcekleyerek_ortalar():
    c = _seri(1200, mu=0.0005, seed=9)
    b = QA.birlesik_seri(c)
    assert np.nanmin(b) >= -1 and np.nanmax(b) <= 1
    e = QA.ewmac_seri(c)
    m = np.isfinite(b) & np.isfinite(e)
    assert np.corrcoef(b[m], e[m])[0, 1] > 0.7
    src = Path(QA.__file__).read_text(encoding="utf-8")
    assert "x / olcek" in src.split("def birlesik_seri")[1].split("def ")[0]        # ölçeksiz ortalama regresyonu


def test_tekil_seri_kesitsel_aileyi_reddeder():
    with pytest.raises(ValueError):
        QA.tekil_seri(_seri(), "kesitsel")
    with pytest.raises(ValueError):
        QA.panel_skorlari(_panel(), "yok")


def test_canli_ozet_ve_golge_kipi(monkeypatch):
    assert QA.canli_ozet(_seri(200)) is None
    oz = QA.canli_ozet(_seri(400))
    assert set(oz) == {"tsmom", "ewmac", "kirilim", "birlesik", "mom_12_1", "getiri_21", "yakinlik_52h"}
    assert all(v is None or (isinstance(v, float) and math.isfinite(v)) for v in oz.values())
    for deger, kip in (("off", "off"), ("0", "off"), ("false", "off"), ("on", "on"), ("yanlis", "on"), ("", "on")):
        monkeypatch.setenv("QUANT_AILE_GOLGE", deger)
        assert QA.golge_kipi() == kip


# ---------------------------------------------------------------------------------------------------
# 2) BAĞLANDI MI, KARARI DEĞİŞTİRMİYOR MU
# ---------------------------------------------------------------------------------------------------
def _df(n=320, mu=0.003, seed=3, gun=True):
    c = _seri(n, mu=mu, sig=0.008, seed=seed)
    idx = pd.bdate_range("2025-01-02", periods=n) if gun else pd.date_range("2025-01-02 14:30", periods=n, freq="h")
    return pd.DataFrame({"open": c * 0.999, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)


def test_strateji_golge_metadata_karari_degistirmez(monkeypatch):
    from nihai.signals.strategy import generate_signal
    d = _df()
    monkeypatch.setenv("QUANT_AILE_GOLGE", "on")
    a = generate_signal("TEST", d, strategy_mode="quant_trend", df_daily=d)
    monkeypatch.setenv("QUANT_AILE_GOLGE", "off")
    b = generate_signal("TEST", d, strategy_mode="quant_trend", df_daily=d)
    assert a.action.value == "LONG"
    assert (a.action, a.price, a.stop, a.target, a.quality_score, a.rr_ratio, a.reasons) == \
        (b.action, b.price, b.stop, b.target, b.quality_score, b.rr_ratio, b.reasons)
    assert a.metadata["quant"]["aileler"] == QA.canli_ozet(d["close"].to_numpy(float))
    assert "aileler" not in b.metadata["quant"]
    monkeypatch.setenv("QUANT_AILE_GOLGE", "on")
    c = generate_signal("TEST", d, strategy_mode="quant_trend")      # backtest yolu: df_daily yok → gölge yok
    assert "aileler" not in c.metadata["quant"]


def test_karar_zinciri_aileleri_yalniz_varsa_yazar(tmp_path, monkeypatch):
    from nihai import audit_chain
    from nihai.signals import signal_engine as se
    from nihai.signals.strategy import Signal, SignalAction
    zincir = tmp_path / "chain.jsonl"
    monkeypatch.setattr(audit_chain, "CHAIN_PATH", zincir)
    monkeypatch.setattr(se, "LOG_DIR", tmp_path)
    monkeypatch.delenv("AUDIT_CHAIN", raising=False)
    s1 = Signal(action=SignalAction.LONG, symbol="AAA", price=10.0, stop=9.0, target=13.0, reasons=["q"],
                quality_score=6.5, rr_ratio=3.0, metadata={"quant": {"skor": 1.0, "aileler": {"ewmac": 0.5}}})
    s2 = Signal(action=SignalAction.LONG, symbol="BBB", price=10.0, stop=9.0, target=13.0, reasons=["q"],
                quality_score=6.5, rr_ratio=3.0, metadata={"quant": {"skor": 1.0}})
    se.log_signal(s1, accepted=True)
    se.log_signal(s2, accepted=True)
    k = [json.loads(x)["payload"] for x in zincir.read_text(encoding="utf-8").splitlines()]
    assert k[0]["quant_aileler"] == {"ewmac": 0.5} and "quant_aileler" not in k[1]


def test_hisse_detayi_yardimcisi():
    from nihai.web.web_dashboard import _quant_aile_ozeti
    assert _quant_aile_ozeti(None) is None and _quant_aile_ozeti(_df(100)) is None
    d = _df()
    assert _quant_aile_ozeti(d) == QA.canli_ozet(d["close"].to_numpy(float))
    src = (ROOT / "nihai" / "web" / "web_dashboard.py").read_text(encoding="utf-8")
    assert '"quant_aileler": _quant_aile_ozeti(df_gunluk)' in src


class _Gunluk:
    def __init__(self, bugun_bari=False):
        self.bugun_bari = bugun_bari

    def get_bars(self, sym, interval, lookback):
        if sym == "YOK":
            raise RuntimeError("yok")
        d = _df(700, mu=0.0005 * (sum(map(ord, sym)) % 5 - 2), seed=sum(map(ord, sym)))
        bugun = pd.Timestamp.now().normalize()
        idx = pd.bdate_range(end=bugun - pd.Timedelta(days=1), periods=len(d))     # dün biten kapanmış günler
        if self.bugun_bari:          # son bar BUGÜN (seans açıkken oluşmakta olan gün)
            idx = idx[1:].append(pd.DatetimeIndex([bugun]))
        d.index = idx
        return d.tail(lookback)


@pytest.fixture
def istemci(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import nihai.web.api_quant as aq
    from nihai.web.web_dashboard import app
    monkeypatch.setattr("nihai.execution.watchlist.partition", lambda n: {"focused": ["AAA", "BBB", "CCC", "YOK"],
                                                                         "broad": []})
    monkeypatch.setattr(QP, "KARNE", tmp_path / "yok121.json")
    monkeypatch.setattr(QP, "KARNE_122", tmp_path / "yok122.json")
    return aq, TestClient(app)


def test_aileler_ucu_sozlesme(istemci, monkeypatch):
    aq, cl = istemci
    monkeypatch.setattr(aq, "_provider", lambda: _Gunluk())
    d = cl.get("/api/quant/aileler?symbol=DDD&gecmis=100").json()
    assert d["ok"] is True and d["symbol"] == "DDD" and d["aileler"] == list(QA.AILELER)
    assert d["eksik"] == ["YOK"] and d["n_evren"] == 4 and len(d["dates"]) == 100
    assert set(d["seri"]) == set(QA.AILELER) and all(len(v) == 100 for v in d["seri"].values())
    assert len(d["tablo"]) == 4 and np.array(d["korelasyon"]).shape == (7, 7)
    assert all(0 <= (v["uzun_pay"] or 0) <= 1 for v in d["uzlasi"].values())


def test_aileler_ucu_fail_soft(istemci, monkeypatch):
    aq, cl = istemci

    class _Olu:
        def get_bars(self, *a, **k):
            raise RuntimeError("ölü")
    monkeypatch.setattr(aq, "_provider", lambda: _Olu())
    r = cl.get("/api/quant/aileler?symbol=AAA")
    assert r.status_code == 200 and r.json()["ok"] is False


@pytest.mark.parametrize("uc", ["/api/quant/aileler?symbol=AAA", "/api/quant/trend_portfoy"])
def test_BULGU_122_1_yarim_gun_bari_atilir(istemci, monkeypatch, uc):
    """Seans açıkken oluşmakta olan bugünkü günlük bar plan/aile skoruna GİRMEZ (canlı tarama ile aynı kural)."""
    aq, cl = istemci
    monkeypatch.setattr(aq, "_provider", lambda: _Gunluk(bugun_bari=True))
    monkeypatch.setattr("nihai.data.market_calendar.is_market_open", lambda *a, **k: True)
    d = cl.get(uc).json()
    assert d["ok"] is True and d["tarih"] < str(pd.Timestamp.now().date())
    src = (ROOT / "nihai" / "web" / "api_quant.py").read_text(encoding="utf-8")
    assert src.count('kapanmis_gunluk(_bars_raw(sm, "1d", lb))') == 2


def test_plan_ucu_yedi_aileyi_kabul_eder(istemci, monkeypatch):
    aq, cl = istemci
    monkeypatch.setattr(aq, "_provider", lambda: _Gunluk())
    for a in QA.AILELER:
        d = cl.get(f"/api/quant/trend_portfoy?skor={a}").json()
        assert d["ok"] is True and d["ayar"]["skor"] == a


def test_plan_varsayilani_tur122_karnesinden(tmp_path, monkeypatch):
    k121 = tmp_path / "k121.json"
    k121.write_text(json.dumps({"hukum": {"H1": False, "H2": True, "H3": False}}), encoding="utf-8")
    monkeypatch.setattr(QP, "KARNE", k121)
    k122 = tmp_path / "k122.json"
    monkeypatch.setattr(QP, "KARNE_122", k122)
    for icerik, beklenen in (({"on_kosul_f": {"tamam": True}, "onerilen_skor": "kesitsel"}, "kesitsel"),
                             ({"on_kosul_f": {"tamam": False}, "onerilen_skor": "kesitsel"}, "ewmac"),
                             ({"on_kosul_f": {"tamam": True}, "onerilen_skor": "uydurma"}, "ewmac")):
        k122.write_text(json.dumps(icerik), encoding="utf-8")
        assert QP.varsayilanlar()["skor"] == beklenen


def test_gece_gorevi_ileri_sinamayi_haftalik_ve_fail_soft_cagirir():
    s = (ROOT / "forward-harness.ps1").read_text(encoding="utf-8-sig")
    satir = "-m research.ileri_quant_portfoy guncelle --en-az-gun 6"
    assert satir in s
    assert s.index("research.calibrate_forecast") < s.index(satir) < s.index("nihai.notifier.daily_summary")
    blok = s[s.index(satir) - 400: s.index(satir) + 600]
    assert '$ErrorActionPreference = "Continue"' in blok and "harness sonucu etkilenmedi" in blok


def test_anayasa_aile_modulu_karar_katmanini_import_etmez():
    agac = ast.parse(Path(QA.__file__).read_text(encoding="utf-8"))
    mods = {n.module for n in ast.walk(agac) if isinstance(n, ast.ImportFrom) and n.module}
    assert not any(m.startswith(("nihai.execution", "nihai.risk", "nihai.signals.strategy", "nihai.ai")) for m in mods)


# ---------------------------------------------------------------------------------------------------
# 3) ÖN-KAYIT ve İLERİ SINAMA
# ---------------------------------------------------------------------------------------------------
KARNE = ROOT / "data" / "tur122_quant_aileler_karnesi.json"


@pytest.mark.skipif(not KARNE.exists(), reason="karne üretilmemiş")
def test_tur122_karnesi_onkayitli_hukmu_tasir():
    from research import tur122_quant_aileler as T
    k = json.loads(KARNE.read_text(encoding="utf-8"))
    assert k["on_kosul_f"]["tamam"] is True and all(v["fark"] == 0.0 for v in k["on_kosul_f"]["pencere"].values())
    assert k["hukum"] == {a: False for a in T.ADAYLAR} and k["onerilen_skor"] == "ewmac"
    h = k["hipotez"]["kesitsel"]
    assert h["olumlu_pencere"] == 4 and h["pencere_kosulu"] is True and h["holm"] is False   # kalan: Holm
    assert set(T.ADAYLAR) == set(QA.AILELER) - {"tsmom", "ewmac"}
    for parca in ("ÖN-KAYIT (2026-11-18", "Holm", "ÖN-KOŞUL F", "ileri sınama"):
        assert parca in (T.__doc__ or "")


from research import ileri_quant_portfoy as IQ  # noqa: E402


def test_kilit_yapisi_ve_onkayit_belgesi_degismedi():
    if not IQ.KILIT.exists():
        pytest.skip("kilit yok")
    k = json.loads(IQ.KILIT.read_text(encoding="utf-8"))
    assert k["kayit_gunu"] == "2026-11-18" and k["onkayit_sha256"] == IQ._sha(IQ.ONKAYIT)
    assert k["kollar"] == list(IQ.KOLLAR) and len(IQ.KOLLAR) == 9
    assert k["birincil"] == {"P1": ["q1", "q0"], "P2": ["tw_ewmac", "q0"]}
    assert set(k["parmak_izi"]) == set(IQ.KOLLAR) and len(k["semboller"]) >= 25
    for p in ("P1", "P2"):
        assert k["mde"][p]["mde_H2_196"] > 0 and k["mde"][p]["mde_H1_196"] > k["mde"][p]["mde_H2_196"]


def test_parmak_izi_belirlenimci_ve_duyarli():
    s = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300), index=pd.bdate_range("2020-01-01", periods=300))
    assert IQ.parmak_izi(s) == IQ.parmak_izi(s.copy())
    s1 = s.copy()
    s1.iloc[100] += 1e-11                                   # 12 haneye yuvarlanmış özet bu farkı da görür
    assert IQ.parmak_izi(s1)["sha"] != IQ.parmak_izi(s)["sha"]
    s2 = s.copy()
    s2.iloc[100] += 1e-7                                    # yıllık toplam farkı (> 1e-9) yılı adıyla gösterir
    a, b = IQ.parmak_izi(s), IQ.parmak_izi(s2)
    assert a["sha"] != b["sha"]
    fark = IQ.iz_farki({k: a for k in IQ.KOLLAR}, {k: (b if k == "q0" else a) for k in IQ.KOLLAR})
    assert len(fark) == 1 and fark[0].startswith("q0") and "2020" in fark[0]


def _uzun(gunler, kollar=("q0", "tw_ewmac"), kaydir=0.0):
    rows = [{"tarih": g, "kol": k, "getiri": 0.001 * (i + 1) + kaydir} for i, g in enumerate(gunler) for k in kollar]
    return pd.DataFrame(rows)


def test_defter_yalniz_sona_ekler_ve_uyusmazlikta_yazmaz():
    once = pd.bdate_range("2026-11-10", "2026-11-18")
    sonra = pd.bdate_range("2026-11-19", "2026-11-26")
    Y = _uzun(once.append(sonra))
    yeni, sorun = IQ.birlestir(Y, pd.DataFrame(columns=["tarih", "kol", "getiri"]))
    # Tur-132 (BULGU-132-8): motor kolu (q0) bir gün önde damgalı → KAYIT_GUNU damgalı q0 satırı ön-kaydın İLK ileri günüdür
    # (2026-11-19 gerçekleşen); aile kolunun kayıt günü satırı yine dahil DEĞİL.
    assert sorun == [] and len(yeni) == 2 * len(sonra) + 1
    ilk = yeni[yeni.tarih == IQ.KAYIT_GUNU]
    assert list(ilk.kol) == ["q0"]
    yeni = yeni[yeni.tarih > IQ.KAYIT_GUNU].reset_index(drop=True)
    defter = pd.concat([ilk, yeni.iloc[:6]], ignore_index=True)
    yeni2, sorun2 = IQ.birlestir(Y, defter)
    assert sorun2 == [] and len(yeni2) == len(yeni) - 6 and yeni2.tarih.min() > defter.tarih.max() - pd.Timedelta(days=1)
    eksik_ilk, _ = IQ.birlestir(Y, defter.iloc[1:])                          # ilk motor günü SONRADAN da bir kez eklenir
    assert (IQ.KAYIT_GUNU, "q0") in set(zip(eksik_ilk.tarih, eksik_ilk.kol, strict=True))
    bozuk = defter.copy()
    bozuk.loc[bozuk.index[0], "getiri"] += 1e-6
    _, sorun3 = IQ.birlestir(Y, bozuk)
    assert sorun3 and "değişti" in sorun3[0]
    eksik = defter.copy()
    eksik.loc[eksik.index[0], "kol"] = "tw_kesitsel"
    _, sorun4 = IQ.birlestir(Y, eksik)
    assert any("YOK" in x for x in sorun4)


def test_rapor_asamalari_ve_karar_kurali(monkeypatch, tmp_path):
    monkeypatch.setattr(IQ, "KILIT", tmp_path / "yok.json")
    gun = pd.bdate_range("2026-11-19", periods=300)
    rng = np.random.default_rng(5)
    q0 = rng.normal(0, 0.01, 300)
    rows = []
    for ad, r in (("q0", q0), ("q1", q0 + 0.004 + rng.normal(0, 0.002, 300)), ("tw_ewmac", q0 - 0.001)):
        rows += [{"tarih": g, "kol": ad, "getiri": v} for g, v in zip(gun, r, strict=True)]
    d = pd.DataFrame(rows)
    r1 = IQ.rapor(d, bugun=pd.Timestamp("2027-06-01"))
    assert r1["asama"] == "BIRIKIYOR" and r1["karar"] is None and r1["ileri_gun"] == 300
    assert IQ.rapor(d, bugun=pd.Timestamp("2030-01-01"))["asama"] == "ARA_H1"
    r3 = IQ.rapor(d, bugun=pd.Timestamp("2032-11-18"))
    assert r3["asama"] == "KARAR" and r3["karar"] == {"P1": True, "P2": False}
    assert IQ.rapor(d.iloc[:30], bugun=pd.Timestamp("2032-12-01"))["birincil"]["P1"]["z"] is None   # < 60 gün


def test_haftalik_bekci_ve_kilit_dogrulamasi(monkeypatch, tmp_path):
    import time as _t
    monkeypatch.setattr(IQ, "KILIT", tmp_path / "kilit.json")
    assert IQ.guncelle() == 1                                         # kilit yok
    (tmp_path / "kilit.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(IQ, "DURUM", tmp_path / "durum.json")
    (tmp_path / "durum.json").write_text(json.dumps({"zaman": _t.time()}), encoding="utf-8")
    assert IQ.guncelle(en_az_gun=6) == 0                              # bekçi: hiçbir şey yapmadan çık
    belge = tmp_path / "onkayit.md"
    belge.write_text("değiştirilmiş", encoding="utf-8")
    monkeypatch.setattr(IQ, "ONKAYIT", belge)
    sorun = IQ.dogrula({"onkayit_sha256": "0" * 64, "kanarya_sha": {}})
    assert sorun == ["ön-kayıt belgesi kilitten sonra DEĞİŞTİ"]


def test_belgelenen_cli_bayraklari():
    src = (ROOT / "research" / "ileri_quant_portfoy.py").read_text(encoding="utf-8")
    for b in ('"kilitle"', '"guncelle"', '"rapor"', '"--en-az-gun"'):
        assert b in src
    src2 = (ROOT / "research" / "tur122_quant_aileler.py").read_text(encoding="utf-8")
    assert '("kurucu", "rapor", "ozet")' in src2
