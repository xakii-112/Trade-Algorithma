"""Tur-194 — 3B modellerin üçüncü derinleşmesi: risk geri testi (Tur-191..193 modelleri), DCC-GARCH, dalgacık, sinyal aileleri.

  1. YENİ MODELLER (parite — yeni matematik yok):
     · VaR geri testi şeritleri = `/api/quant/var_geritest` serisinin kendisi (şerit = var99/var95, gri şerit = −getiri,
       kırmızı nokta = kayıp > VaR);
     · kuyruk kuantil yüzeyi = geri testin sakladığı gün başına ÖNGÖRÜ DAĞILIMI, %0,1–%10 arasında okunur; α ∈ {%1, %2,5,
       %5}'te `kayan_tahmin`'in kendi VaR serisiyle BİT-DENK (normal · t · ampirik · EVT); 2B uçla aynı önbellek kaydı;
     · DCC = `dcc_garch_fit` yolu (+ kayan Pearson, CCC); 2B ekonometri ucunun `ikili_yollar`ıyla aynı sayılar;
     · dalgacık = `modwt_mra` detayları (2B `detay_son` ile aynı);
     · sinyal aileleri = `panel_skorlari`; seçili sembolün satırı = 2B aile serisi, satır sırası = 2B tablo sırası.
  2. ŞEMA: çizgi `renk`, çizgi sahnesinde nokta katmanı, hal `lejant` (geriye uyumlu; bozuğu reddedilir).
  3. DOSYALAR: STL KARE DİZİSİ (her blok su geçirmez, ortak ölçek, bloklar çakışmaz); GLB çizgi + NOKTA ilkeli; OBJ `p`.
  4. TARAMA: sayısal ızgara aynı ama ETİKETLERİ kayan tarama reddedilir; DCC tarih ızgarası pencereden bağımsız.
  5. ÇİZİCİ (node): dikey abartı, açık çizgi rengi, nokta katmanı + ipucu etiketi, hal lejantı, kategorik y'de tüm
     satırlar, köşe etiketleri AYRIŞIR (eski ışınsal itmede üst üste biniyordu), video MediaRecorder yoksa reddeder.
  6. PANO: dikey ölçek / video / kare dizisi düğmeleri, `kart` köprüsü, tarama kutusu yalnız yüzey/çubukta.
"""
from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import nihai.web.api_3b as A
import nihai.web.api_quant as aq
from nihai.web.web_dashboard import app
from tests.test_tur189_uc_boyut import PANEL, _SahteSaglayici, sahte_hazine
from tests.test_tur190_uc_boyut_derin import _hacim, _stl_coz, _su_gecirmez

client = TestClient(app)
KOK = Path(__file__).resolve().parents[1]
WEB = KOK / "nihai" / "web"
NODE = shutil.which("node")
JS = pytest.mark.skipif(NODE is None, reason="node kurulu değil — JS ölçülemedi")
HTML = (WEB / "web_dashboard.html").read_text(encoding="utf-8")
YENI = ("var_geritest", "kuyruk_kuantil", "dcc_korelasyon", "dalgacik_olcek", "sinyal_aileleri")
ODAK = ["BBB", "CCC", "DDD", "EEE"]


@pytest.fixture(autouse=True)
def _temiz(monkeypatch):
    A._ONBELLEK.clear()
    monkeypatch.setattr(aq, "_provider", lambda: _SahteSaglayici())
    monkeypatch.setattr(aq, "_asset_flags", lambda s: None)
    monkeypatch.setattr("nihai.data.fred_data.treasury_curve", sahte_hazine)
    monkeypatch.setattr("nihai.execution.watchlist.partition", lambda n: {"focused": list(ODAK), "rest": []})
    yield
    A._ONBELLEK.clear()


def _gt(**ek) -> dict:
    return {"symbol": "AAA", "interval": "1d", "pencere": 250, **ek}     # sahte sağlayıcı ≤700 bar


# ===========================================================================
# 0) Katalog ve parametreler
# ===========================================================================
def test_katalog_yeni_modeller_kart_ve_uzun_gecmis():
    kat = {m["id"]: m for m in A.katalog()}
    assert len(kat) >= 22 and all(m in kat for m in YENI)                    # Tur-197: 26
    for m in ("var_geritest", "kuyruk_kuantil"):
        assert kat[m]["kart"] == "/api/quant/risk" and kat[m]["uc"] == "/api/quant/var_geritest"
        assert kat[m]["lookback_tavan"] == 2520 and kat[m]["varsayilan_lookback"] == 2520   # 2B uçla aynı (~10 yıl)
    assert kat["sinyal_aileleri"]["ortak"] == ["symbol", "lookback"]                         # yalnız günlük
    assert kat["var_geritest"]["tur"] == "cizgi" and kat["dcc_korelasyon"]["uc"] == "/api/quant/econometrics"
    assert all(m["kart"] is None for i, m in kat.items() if i not in ("var_geritest", "kuyruk_kuantil"))


def test_lookback_tavani_modele_gore():
    g, _ = A.parametreleri_coz("var_geritest", {"lookback": 99999})
    assert g["lookback"] == 2520
    g, _ = A.parametreleri_coz("garch_haber", {"lookback": 99999})
    assert g["lookback"] == 1500                                                 # eski modeller değişmedi
    g, _ = A.parametreleri_coz("kuyruk_kuantil", {"kaynak": "gun_ici"})
    assert g["kaynak"] == "gun_ici"
    assert A.parametreleri_coz("kuyruk_kuantil", {"kaynak": "baska"})[0] is None
    with pytest.raises(ValueError):
        A._model(id="_gecersiz", baslik="x", grup="quant", tur="yuzey", veri="bar", uc=None, soru="", anlatim="",
                 oku="", kaynak=[], varsayilan_lookback=3000)(lambda g: g)        # varsayılan tavanı aşamaz
    assert "_gecersiz" not in A._MODELLER


# ===========================================================================
# 1) Yeni modeller — parite
# ===========================================================================
def test_var_geritest_seritleri_2b_ucun_serisi():
    s = A.sahne_kur("var_geritest", _gt(grafik=200))
    assert s["ok"] and A.sahne_dogrula(s) == [] and s["tur"] == "cizgi"
    d = aq.quant_var_geritest(symbol="AAA", interval="1d", lookback=2520, pencere=250, grafik=200)
    seri = d["seri"]
    n = len(seri["dates"])
    assert n == 200 and s["eksen"]["x"]["etiketler"] == seri["dates"]
    kayip = -np.array(seri["getiri"], dtype=float) * 100
    adlar = [m["ad"] for m in d["modeller"]]
    assert s["eksen"]["y"]["etiketler"] == ["Gerçekleşen"] + [A._GT_KISA[a] for a in adlar]
    for hal, anahtar in zip(s["haller"], ("var99", "var95"), strict=True):
        cz = hal["cizgiler"]
        assert cz[0]["dolgu"] and np.allclose(cz[0]["z"], np.round(kayip, 4), atol=1e-9)
        beklenen_nokta = []
        for k, ad in enumerate(adlar, start=1):
            v = np.array(seri[anahtar][ad], dtype=float) * 100
            assert cz[k]["y"] == [float(k)] * n and cz[k]["renk"] == A._gt_renkleri()[ad]
            assert np.allclose(np.array(cz[k]["z"], dtype=float), np.round(v, 4), atol=1e-9, equal_nan=True)
            beklenen_nokta += [(float(i), float(k)) for i in np.flatnonzero(np.isfinite(v) & (kayip > v))]
        nk = hal.get("noktalar") or {"x": [], "y": []}
        assert sorted(zip(nk["x"], nk["y"], strict=True)) == sorted(beklenen_nokta)       # ihlal = kayıp > VaR
        if beklenen_nokta:
            assert nk["renk"] == A._IHLAL_RENK and all(t.startswith("İHLAL · ") for t in nk["etiket"])
            i0, k0 = int(nk["x"][0]), int(nk["y"][0])
            assert nk["z"][0] == pytest.approx(kayip[i0], abs=1e-4)                       # nokta kayıp yüksekliğinde
            assert k0 >= 1
        assert hal["lejant"][-1]["renk"] == A._IHLAL_RENK and len(hal["lejant"]) <= A._LEJANT_TAVAN
    assert s["z_aralik"][0] == 0.0 and s["z_aralik"][1] >= float(np.nanmax(kayip))       # kazanç günü tabanda


def test_var_geritest_veri_yoksa_ve_mesgulken_fail_soft(monkeypatch):
    assert aq._AGIR_HESAP_KILIDI.acquire(blocking=False)
    try:
        s = A.sahne_kur("kuyruk_kuantil", _gt())
        assert s["ok"] is False and "ağır geri test" in s["reason"]
    finally:
        aq._AGIR_HESAP_KILIDI.release()
    s = A.sahne_kur("kuyruk_kuantil", _gt(pencere=500))
    assert s["ok"] is False and "Yetersiz bar" in s["reason"]


def _sentetik(n: int = 700, tohum: int = 194) -> np.ndarray:
    rng = np.random.default_rng(tohum)
    s2, r = 1e-4, np.empty(n)
    for t in range(n):                                    # GARCH tipi kümelenme + t(4) yenilik
        r[t] = math.sqrt(s2) * rng.standard_t(4) / math.sqrt(2.0)
        s2 = 2e-6 + 0.08 * r[t] ** 2 + 0.9 * s2
    return r


def test_kuyruk_var_geri_testin_kendi_var_serisiyle_bit_denk():
    """kuyruk_var'ın dört öngörü dağılımı tipinde (normal · t · ampirik · evt) α ∈ SEVIYELER'de geri testin VaR'ı."""
    from nihai.ai import risk_geritest as rg

    tah = rg.kayan_tahmin(_sentetik(), pencere=250, yeniden=21,
                          modeller=("hs", "ewma", "garch", "garch_t", "fhs", "fhs_evt"))
    tipler = set()
    for ad in ("hs", "ewma", "garch", "garch_t", "fhs", "fhs_evt"):
        d = tah["modeller"][ad]
        sim = d["sim"]
        tipler.add(sim["tip"])
        k = int(np.asarray(sim["mu"]).size)
        for a in rg.SEVIYELER:
            ref = np.asarray(d["var"][a], dtype=float)[-k:]
            got = A.kuyruk_var(sim, a, 250)
            assert np.allclose(got, ref, rtol=1e-12, atol=1e-15, equal_nan=True), (ad, a)
    assert tipler == {"normal", "t", "ampirik", "evt"}
    sim = tah["modeller"]["fhs_evt"]["sim"]
    assert np.isnan(A.kuyruk_var(sim, 0.12, 250)).all()          # α > k/n: GPD kuyruğu tanımsız → ölçülemedi
    with pytest.raises(ValueError):
        A.kuyruk_var({"tip": "baska", "mu": [0.0], "sigma": [1.0]}, 0.01, 250)


def test_kuyruk_kuantil_yuzeyi_parite_ve_monotonluk():
    assert A._KQ_ALFA[10] == 0.01 and A._KQ_ALFA[0] == pytest.approx(0.001) and A._KQ_ALFA[-1] == pytest.approx(0.1)
    s = A.sahne_kur("kuyruk_kuantil", _gt())
    assert s["ok"] and A.sahne_dogrula(s) == [] and s["karsilastirilabilir"] and s["z_olcek"] == "ortak"
    assert [h["ad"] for h in s["haller"]] == [ad for _, ad in A._KQ_HALLER]
    # 2B uçla AYNI önbellek kaydı: uç sonradan çağrılınca hesap tekrarlanmaz
    isabet = aq._geritest_onbellek.cache_info().hits
    d = aq.quant_var_geritest(symbol="AAA", interval="1d", lookback=2520, pencere=250, grafik=250)
    assert aq._geritest_onbellek.cache_info().hits == isabet + 1 and d["onbellekten"] is True
    son_tarih = s["eksen"]["y"]["etiketler"][-1]
    assert son_tarih == d["seri"]["dates"][-1]
    for hal, (ad, _) in zip(s["haller"], A._KQ_HALLER, strict=True):
        assert hal["z"][-1][10] == pytest.approx(d["seri"]["var99"][ad][-1] * 100, abs=2e-4), ad   # α = %1 sütunu
        z = np.array([[np.nan if v is None else v for v in r] for r in hal["z"]], dtype=float)
        dz = np.diff(z, axis=1)                                   # α büyüdükçe VaR küçülür (kuyruk inceliyor)
        assert np.all(dz[np.isfinite(dz)] <= 1e-9), ad
    evt = next(h for h in s["haller"] if h["ad"].startswith("EVT"))
    assert all(r[-1] is not None for r in evt["z"])               # n = 250 → k/n = %10: son sütun tanımlı (u)


def test_kuyruk_kuantil_evt_esik_ustunde_bos():
    s = A.sahne_kur("kuyruk_kuantil", _gt(pencere=333))           # k = 33 → k/n = %9,9 < %10
    evt = next(h for h in s["haller"] if h["ad"].startswith("EVT"))
    assert all(r[-1] is None for r in evt["z"]) and all(r[-2] is not None for r in evt["z"])


def test_dcc_korelasyon_2b_ekonometri_ucuyla_ayni():
    from nihai.ai import econometrics as ec

    s = A.sahne_kur("dcc_korelasyon", {"semboller": PANEL, "interval": "1d"})
    assert s["ok"] and A.sahne_dogrula(s) == [] and s["z_aralik"] == [-1.0, 1.0] and s["karsilastirilabilir"]
    d = aq.quant_econometrics(symbols=PANEL, symbol="AAA", interval="1d", lookback=900)["dcc"]
    assert s["eksen"]["y"]["etiketler"][: len(d["pairs"])] == d["pairs"]
    got, _ = aq._symbol_panel(PANEL, "1d", 900, min_rows=260)
    fit = ec.dcc_garch_fit(got["rets"])
    T = np.asarray(fit["corr_path"]).shape[0]
    etik = s["eksen"]["x"]["etiketler"]
    tarih = [str(t)[:10] for t in got["dates"][-T:]]
    idx = [tarih.index(e) for e in etik]
    assert idx[0] == A._DCC_PENCERE_TAVAN - 1 and idx[-1] == T - 1                         # bugün dahil
    for k in range(min(10, len(d["ikili_yollar"]))):              # 2B uç en çok on çift çizer
        yol = np.array(d["ikili_yollar"][k], dtype=float)
        assert np.allclose([s["haller"][0]["z"][k][c] for c in range(len(idx))], np.round(yol[idx], 4), atol=2e-4)
    rets = np.asarray(got["rets"], dtype=float)[-T:]
    t, w = idx[5], 63
    R = np.corrcoef(rets[t - w + 1:t + 1].T)
    iu = np.triu_indices(R.shape[0], 1)
    assert np.allclose([s["haller"][1]["z"][k][5] for k in range(len(iu[0]))], np.round(R[iu], 4), atol=1e-9)
    qb = np.asarray(fit["Qbar"])
    ccc = (qb / np.sqrt(np.outer(np.diag(qb), np.diag(qb))))[iu]
    assert np.allclose([r[0] for r in s["haller"][2]["z"]], np.round(ccc, 4), atol=1e-9)
    assert all(len(set(r)) == 1 for r in s["haller"][2]["z"])                               # CCC zamanda sabit


def test_dalgacik_2b_detay_serisiyle_ayni():
    s = A.sahne_kur("dalgacik_olcek", {"symbol": "AAA", "interval": "1d", "lookback": 900})
    assert s["ok"] and A.sahne_dogrula(s) == []
    d = aq.quant_econometrics(symbols="", symbol="AAA", interval="1d", lookback=900)["dalgacik"]
    assert len(s["y"]) == d["levels"] and s["eksen"]["x"]["etiketler"] == [str(x)[:10] for x in d["dates"]]
    for j in range(d["levels"]):
        assert np.allclose(np.array(s["haller"][0]["z"][j], dtype=float),
                           np.round(np.array(d["detay_son"][j], dtype=float) * 100, 5), atol=2e-5)
    assert s["eksen"]["y"]["etiketler"][:3] == ["2–4 bar", "4–8 bar", "8–16 bar"]
    d0 = np.array(s["haller"][0]["z"], dtype=float)
    assert np.allclose(np.array(s["haller"][1]["z"], dtype=float), d0 ** 2, rtol=1e-3, atol=1e-6)   # enerji = D²
    assert s["haller"][0]["renk"] == "iki_yonlu" and s["haller"][1]["renk"] == "sirali"


def test_sinyal_aileleri_2b_seri_ve_tablo_sirasi():
    from nihai.signals import quant_aileler as qa

    s = A.sahne_kur("sinyal_aileleri", {"symbol": "AAA", "lookback": 600, "gecmis": 250})
    assert s["ok"] and A.sahne_dogrula(s) == [] and len(s["haller"]) == len(qa.AILELER)
    d = aq.quant_aileler(symbol="AAA", lookback=600, gecmis=250)
    assert s["eksen"]["y"]["etiketler"] == [r["sembol"] for r in d["tablo"]]               # 2B tablo sırası
    etik = s["eksen"]["x"]["etiketler"]
    idx = [d["dates"].index(e) for e in etik]
    j = s["eksen"]["y"]["etiketler"].index("AAA")
    for hal, a in zip(s["haller"], qa.AILELER, strict=True):
        assert hal["ad"] == A._AILE_AD[a]
        ek = hal["ek_cizgiler"][0]
        assert ek["y"] == [float(j)] * len(idx)
        ref = [d["seri"][a][i] for i in idx]
        assert np.allclose(np.array(ek["z"], dtype=float), np.array(ref, dtype=float), atol=1e-4, equal_nan=True), a
        assert ek["z"] == hal["z"][j]                                                     # turuncu çizgi = satır


def test_sinyal_aileleri_tek_sembol_evreninde_acik_hata(monkeypatch):
    monkeypatch.setattr("nihai.execution.watchlist.partition", lambda n: {"focused": [], "rest": []})
    s = A.sahne_kur("sinyal_aileleri", {"symbol": "AAA"})
    assert s["ok"] is False and "en az 2 sembol" in s["reason"]


# ===========================================================================
# 2) Şema eklemeleri
# ===========================================================================
def _cizgi_sahnesi(**hal_ek) -> dict:
    c = {"ad": "a", "x": [0.0, 1.0, 2.0], "y": [0.0, 0.0, 0.0], "z": [1.0, 2.0, 1.5], "renk": "#e2e8f0"}
    return {"ok": True, "sema": A.SEMA, "model": "t", "tur": "cizgi", "eksen": {a: {"ad": a} for a in "xyz"},
            "hal_kipi": "secim", "z_olcek": "hal", "renk": "sirali",
            "haller": [{"ad": "h", "cizgiler": [c], **hal_ek}]}


def test_sema_cizgi_rengi_nokta_katmani_lejant():
    assert A.sahne_dogrula(_cizgi_sahnesi()) == []
    nk = {"x": [1.0], "y": [0.0], "z": [3.0], "etiket": ["e"], "renk": "#ef4444"}
    assert A.sahne_dogrula(_cizgi_sahnesi(noktalar=nk, lejant=[{"ad": "x", "renk": "#ffffff"}])) == []
    bozuk = _cizgi_sahnesi()
    bozuk["haller"][0]["cizgiler"][0]["renk"] = "red"
    assert any("cizgiler" in h for h in A.sahne_dogrula(bozuk))
    assert any("nokta katmanı" in h for h in A.sahne_dogrula(_cizgi_sahnesi(noktalar={**nk, "etiket": ["a", "b"]})))
    assert any("nokta katmanı" in h for h in A.sahne_dogrula(_cizgi_sahnesi(noktalar={**nk, "renk": "#12345"})))
    assert any("lejant" in h for h in A.sahne_dogrula(_cizgi_sahnesi(lejant=[{"ad": "x"}])))
    assert any("lejant" in h for h in A.sahne_dogrula(
        _cizgi_sahnesi(lejant=[{"ad": str(i), "renk": "#ffffff"} for i in range(A._LEJANT_TAVAN + 1)])))


# ===========================================================================
# 3) Dosyalar
# ===========================================================================
def test_cizgi_sahnesi_nokta_katmani_dosyalara_gecer():
    s = A.sahne_kur("var_geritest", _gt(grafik=449))                  # tüm örneklem-dışı dönem (ihlal garanti)
    h0 = s["haller"][0]
    n_nokta = len((h0.get("noktalar") or {}).get("x", []))
    assert n_nokta > 0
    obj = A.sahne_obj(s, 0)
    p_satir = [x for x in obj.splitlines() if x.startswith("p ")]
    assert len(p_satir) == 1 and len(p_satir[0].split()) - 1 == n_nokta
    acik = A._hex_rgb("#e2e8f0")                                      # gerçekleşen şeridin AÇIK rengi köşede
    assert f"{acik[0] / 255:.4f} {acik[1] / 255:.4f} {acik[2] / 255:.4f}" in obj
    kirmizi = A._hex_rgb(A._IHLAL_RENK)
    assert obj.count(f"{kirmizi[0] / 255:.4f} {kirmizi[1] / 255:.4f} {kirmizi[2] / 255:.4f}") == n_nokta
    glb = A.sahne_glb(s, 0)
    jl = struct.unpack("<I", glb[12:16])[0]
    g = json.loads(glb[20:20 + jl])
    ilk = g["meshes"][0]["primitives"]
    assert [p["mode"] for p in ilk] == [1, 0] and g["accessors"][3]["count"] == n_nokta
    bv = g["bufferViews"][3]
    assert bv["byteOffset"] % 4 == 0 and bv["byteOffset"] + bv["byteLength"] == g["buffers"][0]["byteLength"]
    csv = A.sahne_csv(s)
    assert csv.count(",nokta katmanı,") == n_nokta + len(s["haller"][1].get("noktalar", {}).get("x", []))
    ply = A.sahne_ply(s, 0)
    nv = int(next(x for x in ply.splitlines() if x.startswith("element vertex")).split()[-1])
    assert nv == sum(len(c["x"]) for c in h0["cizgiler"]) + n_nokta


def test_stl_kare_dizisi_su_geciren_bloklar_ortak_olcek():
    s = A.sahne_kur("korelasyon_zaman", {"semboller": PANEL, "interval": "1d"})
    n = len(s["haller"])
    veri = A.sahne_stl_dizi(s)
    assert veri[:80].isascii() and b"STL dizi" in veri[:80] and f"{n} kare".encode() in veri[:80]
    k = _stl_coz(veri)
    tek = _stl_coz(A.sahne_stl(s, 0)).size
    assert k.size == n * tek                                            # her kare tek-kare STL kadar üçgen
    v = k["v"].astype(np.float64)
    blok = k.size // n
    sutun = math.ceil(math.sqrt(n))
    kare = min(80.0, (200.0 - 6.0 * (sutun - 1)) / sutun)
    kutular = []
    for b in range(n):
        kb = k[b * blok:(b + 1) * blok]
        _su_gecirmez(kb)
        assert _hacim(kb) > 0
        vb = v[b * blok:(b + 1) * blok].reshape(-1, 3)
        kutular.append((vb[:, 0].min(), vb[:, 0].max(), vb[:, 1].min(), vb[:, 1].max()))
        assert vb[:, 0].max() - vb[:, 0].min() == pytest.approx(kare, abs=1e-3)
        assert vb[:, 2].max() <= 3.0 + 0.6 * kare + 1e-3
    for i in range(n):                                                  # bloklar plakada çakışmaz
        for j in range(i + 1, n):
            a, b = kutular[i], kutular[j]
            assert a[1] <= b[0] + 1e-6 or b[1] <= a[0] + 1e-6 or a[3] <= b[2] + 1e-6 or b[3] <= a[2] + 1e-6
    assert max(x[1] for x in kutular) <= 200 + 1e-3 and max(x[3] for x in kutular) <= 200 + 1e-3
    assert kutular[0][2] > kutular[-1][2] - 1e-9 and kutular[0][0] < 1e-6           # ilk kare sol ÜSTTE


def test_stl_kare_dizisi_ret_kosullari_ve_uc():
    with pytest.raises(ValueError, match="ortak ölçek"):
        A.sahne_stl_dizi(A.sahne_kur("opsiyon_yuzeyi", {}))                      # haller farklı büyüklük
    sabr = A.sahne_kur("sabr_yuzeyi", {})
    with pytest.raises(ValueError, match="2–24"):
        A.sahne_stl_dizi({**sabr, "haller": sabr["haller"][:1]})
    with pytest.raises(ValueError, match="ortak ölçek"):
        A.sahne_stl_dizi(A.fark_sahnesi(sabr, 0, 1))                              # fark sahnesi
    with pytest.raises(ValueError, match="yüzey/çubuk"):
        A.sahne_stl_dizi(A.sahne_kur("var_geritest", _gt(grafik=60)))
    k = _stl_coz(A.sahne_stl_dizi(sabr))                                         # karşılaştırılabilir seçim kipi
    blok = k.size // len(sabr["haller"])
    tepe = [float(k["v"][b * blok:(b + 1) * blok][:, :, 2].max()) for b in range(len(sabr["haller"]))]
    kare = min(80.0, (200.0 - 6.0) / 2)
    assert max(tepe) == pytest.approx(3.0 + 0.6 * kare, abs=1e-3)                  # ORTAK ölçek: yalnız en yüksek
    assert min(tepe) < max(tepe) - 1.0                                             # hal tepeye değer, diğerleri alçak
    r = client.get("/api/3b/disa_aktar", params={"model": "sabr_yuzeyi", "bicim": "stl", "hal": -1})
    assert r.status_code == 200 and "_kareler.stl" in r.headers["content-disposition"]
    assert client.get("/api/3b/disa_aktar", params={"model": "sabr_yuzeyi", "bicim": "obj", "hal": -1}).status_code == 400
    r = client.get("/api/3b/disa_aktar", params={"model": "opsiyon_yuzeyi", "bicim": "stl", "hal": -1})
    assert r.status_code == 400 and "ortak ölçek" in r.json()["reason"]


# ===========================================================================
# 4) Tarama
# ===========================================================================
def test_tarama_etiketleri_kayarsa_reddedilir_dcc_pencere_taranir():
    s = A.istek_sahnesi("sinyal_aileleri", {"symbol": "AAA", "tarama": "gecmis", "degerler": "150,250"})
    assert s["ok"] is False and "etiketleri" in s["reason"]
    s = A.istek_sahnesi("dcc_korelasyon", {"semboller": PANEL, "interval": "1d", "tarama": "pencere",
                                           "degerler": "21,63,252"})
    assert s["ok"] and s["hal_kipi"] == "zaman" and len(s["haller"]) == 3 and A.sahne_dogrula(s) == []
    a = A.sahne_kur("dcc_korelasyon", {"semboller": PANEL, "pencere": 21})
    b = A.sahne_kur("dcc_korelasyon", {"semboller": PANEL, "pencere": 252})
    assert a["eksen"]["x"]["etiketler"] == b["eksen"]["x"]["etiketler"]           # tarih ızgarası pencereden bağımsız
    assert a["haller"][1]["z"] != b["haller"][1]["z"] and a["haller"][0]["z"] == b["haller"][0]["z"]


# ===========================================================================
# 5) Çizici (node)
# ===========================================================================
_HARNESS = r"""
const fs = require("fs"); const vm = require("vm");
const [jsYol, girdiYol] = process.argv.slice(2);
const kayit = { yazi: [], stil: [] };
function ctx2d() {
  const t = {};
  return new Proxy(t, { get(o, k) {
    if (k === "measureText") return s => ({ width: String(s).length * 6 });
    if (k === "fillText") return (s, x, y) => { kayit.yazi.push([String(s), x, y]); };
    if (k in o) return o[k];
    return () => {};
  }, set(o, k, v) { if (k === "strokeStyle" || k === "fillStyle") kayit.stil.push(v); o[k] = v; return true; } });
}
function el() {
  return { style: {}, children: [], clientWidth: 1000, clientHeight: 620, offsetParent: {}, appendChild(c) { this.children.push(c); return c; },
    setAttribute() {}, addEventListener() {}, getContext() { return this._c || (this._c = ctx2d()); },
    getBoundingClientRect() { return { left: 0, top: 0, width: 1000, height: 620 }; }, toDataURL() { return "data:,"; } };
}
const ctx = { console, Math, JSON, Number, String, Array, Object, isFinite, parseInt, Infinity, NaN, Proxy, Promise, Error,
  setInterval: () => 1, clearInterval() {}, setTimeout: () => 1, requestAnimationFrame: () => 1, cancelAnimationFrame() {},
  performance: { now: () => 0 }, getComputedStyle: () => ({ position: "relative" }), document: { createElement: el },
  devicePixelRatio: 1, addEventListener() {} };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(jsYol, "utf8"), ctx);
const N = ctx.Nihai3B, G = JSON.parse(fs.readFileSync(girdiYol, "utf8")), out = {};
const g = new N(el(), {});
(async () => {
  // (a) dikey abartı: sınırlar + kutu yüksekliği
  g.yukle(G.yuzey);
  out.dikey = [g.dikeyOlcek(10), g.dikeyOlcek(0.1), g.dikeyOlcek("x"), g.dikeyOlcek(2)];
  out.bz = g._bz;
  g.dikeyOlcek(1);
  // (b) çizgi sahnesi: açık renk + nokta katmanı + lejant + tüm satır etiketleri
  kayit.stil = []; kayit.yazi = [];
  g.yukle(G.cizgi); g.ciz();
  out.stil = kayit.stil.slice();
  out.yazi = kayit.yazi.map(y => y[0]);
  out.noktaSeri = g._noktalar.filter(p => p.seri && p.seri.indexOf("İHLAL") === 0).map(p => p.seri);
  out.tikTam = g._tikler({ etiketler: G.satirlar }, [0, G.satirlar.length - 1], "cizgi", true).length;
  out.tikEski = g._tikler({ etiketler: G.satirlar }, [0, G.satirlar.length - 1], "cizgi", false).length;
  // (c) köşe etiketleri ayrışır (x'in son, y'nin ilk etiketi)
  kayit.yazi = []; g.yukle(G.yuzey); g.kamera("izometrik"); g.ciz();
  const bul = s => kayit.yazi.find(y => y[0] === s);
  const a = bul(G.xSon), b = bul(G.yIlk);
  out.kose = a && b ? Math.hypot(a[1] - b[1], a[2] - b[2]) : null;
  // (d) video: MediaRecorder yoksa ve tek halde reddeder
  try { await g.videoKaydet({}); out.video = "kabul"; } catch (e) { out.video = e.message; }
  g.yukle(G.tek);
  try { await g.videoKaydet({}); out.videoTek = "kabul"; } catch (e) { out.videoTek = e.message; }
  out.kaydediyor = g.kaydediyor();
  process.stdout.write(JSON.stringify(out));
})();
"""


@JS
def test_cizici_tur194_ozellikleri(tmp_path):
    yuzey = A.sahne_kur("dcc_korelasyon", {"semboller": PANEL, "interval": "1d"})
    cizgi = A.sahne_kur("var_geritest", _gt(grafik=449))
    tek = A.sahne_kur("opsiyon_yuzeyi", {})
    tek = {**tek, "haller": tek["haller"][:1]}
    girdi = {"yuzey": yuzey, "cizgi": cizgi, "tek": tek, "satirlar": cizgi["eksen"]["y"]["etiketler"],
             "xSon": yuzey["eksen"]["x"]["etiketler"][-1], "yIlk": yuzey["eksen"]["y"]["etiketler"][0]}
    (tmp_path / "g.json").write_text(json.dumps(girdi), encoding="utf-8")
    js = tmp_path / "h.js"
    js.write_text(_HARNESS, encoding="utf-8")
    r = subprocess.run([NODE, str(js), str(WEB / "pano_3b.js"), str(tmp_path / "g.json")], capture_output=True,
                       text=True, encoding="utf-8", timeout=120)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["dikey"] == [3, 0.25, 1, 2] and o["bz"] == pytest.approx(0.72 * 2)
    # açık renk (#e2e8f0 × 1,1 parlaklık) ve ihlal kırmızısı kullanıldı; renk çubuğu yerine hal lejantı
    assert "rgba(249,255,255,1)" in o["stil"] and "rgba(239,68,68,1)" in o["stil"]
    assert "rgba(68,1,84,1)" not in o["stil"]                     # değer ölçeği olmayan renk çubuğu ÇİZİLMEZ
    for e in cizgi["haller"][0]["lejant"]:
        assert e["ad"] in o["yazi"]
    nk = cizgi["haller"][0].get("noktalar") or {"etiket": []}
    assert sorted(o["noktaSeri"]) == sorted(nk["etiket"])
    assert all(s in o["yazi"] for s in girdi["satirlar"])                                # TÜM satır adları yazılır
    assert o["tikTam"] == len(girdi["satirlar"]) and o["tikEski"] < o["tikTam"]
    assert o["kose"] is not None and o["kose"] > 10           # köşe etiketleri AYRIŞIK (eski ışınsal itmede 0 px)
    assert o["video"] == "Bu tarayıcı tuval videosu kaydedemiyor (MediaRecorder yok)."     # çizicinin KENDİ reddi
    assert o["videoTek"] == "Video için en az iki hal gerekir." and o["kaydediyor"] is False


# ===========================================================================
# 6) Pano
# ===========================================================================
def test_pano_tur194_denetimleri():
    for parca in ('id="u3-dikey"', 'oninput="ucBoyutDikey(this.value)"', 'id="u3-video"', 'onclick="ucBoyutVideo()"',
                  'id="u3-stl-dizi"', "onclick=\"ucBoyutIndir('stl', -1)\"", 'max="2520"'):
        assert parca in HTML, parca
    blok = HTML[HTML.index("[pano modülü m12-uc-boyut]"):]
    blok = blok[: blok.index("</script>")]
    for fn in ("ucBoyutDikey", "ucBoyutVideo", "ucBoyutDisaDugmeleri"):
        assert f"function {fn}(" in blok, fn
    assert "m.uc === yer.dataset.uc || m.kart === yer.dataset.uc" in blok                # kart köprüsü
    assert "q.set('hal', String(halOzel != null ? halOzel : U3.gorunum.halIdx));" in blok
    assert "(meta.tur === 'yuzey' || meta.tur === 'cubuk')" in blok                     # tarama kutusu kuralı
    assert "lb.max = meta.lookback_tavan" in blok
    assert "U3.gorunum.videoIptal()" in blok and "ucBoyutDisaDugmeleri(gosterilen);" in blok
    qkat = {m["endpoint"] for m in client.get("/api/quant/catalog").json()["models"]}
    for m in A.katalog():
        if m["id"] in YENI:
            assert (m["kart"] or m["uc"]) in qkat, m["id"]


def test_ingilizce_sozluk_yeni_model_metinleri():
    from tools.pano_i18n import sozluk

    soz = sozluk()
    for m in A.katalog():
        if m["id"] not in YENI:
            continue
        for alan in ("baslik", "soru", "anlatim", "oku"):
            assert m[alan] in soz, (m["id"], alan)
        for p in m["parametreler"]:
            assert p["etiket"] in soz, p["etiket"]
    for t in ("Dikey ölçek", "STL (tüm kareler)", "Kaydı durdur", "Video kaydediliyor ({0} hal)…",
              "İHLAL · {0} · {1} · VaR {2}%", "Kayan {0} bar Pearson ρ", "{0}–{1} bar", "VaR %99 (α = %1)"):
        assert t in soz, t
