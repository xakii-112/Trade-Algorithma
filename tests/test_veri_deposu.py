"""Veri deposu (`research/veri_deposu.py`, 2026-11-08) — ağ GEREKTİRMEZ; Alpaca/Binance sahte yanıtlarla.

Dört soru: (1) istek kısıcı sınırı ve Retry-After'ı tutuyor mu, (2) doldurma kaldığı yerden devam edip
HATAYI diske yazmıyor mu, Tur-107 parçalarını yeniden indirmiyor mu, (3) güncelleme çift yazmıyor mu ve
yeni bölünmede geçmişi baştan indiriyor mu, (4) kripto arşivi CHECKSUM/zip güvenliği/ms→µs geçişi/
ardışıklık/listeden çıkmış pariteler doğru mu. Ayrıca envanter ve "proje içine yazma" yasağı.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
import zipfile
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

import research.veri_deposu as V

# ───────────────────────── yardımcılar ─────────────────────────


class Saat:
    """Sahte monotonik saat: uyku saati ilerletir, uykular kaydedilir."""

    def __init__(self):
        self.t = 1000.0
        self.uykular: list[float] = []

    def __call__(self) -> float:
        return self.t

    def uyu(self, sn: float) -> None:
        self.uykular.append(sn)
        self.t += sn


class Yanit:
    def __init__(self, kod=200, basliklar=None, icerik=b"", metin=None, js=None):
        self.status_code = kod
        self.headers = basliklar or {}
        self.content = icerik
        self.text = metin if metin is not None else icerik.decode("utf-8", "replace")
        self._js = js

    def json(self):
        return self._js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class SahteSip:
    """`sip_parca` yerine: [bas, son) içindeki her iş gününde 14:30–14:35 UTC altı bar.

    `faktor` bölünme düzeltmesini taklit eder (2 → bütün geçmiş fiyatlar yarıya iner)."""

    def __init__(self, faktor: float = 1.0, bozuk_yillar=()):
        self.faktor = faktor
        self.bozuk = set(bozuk_yillar)
        self.cagri: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def __call__(self, sym, bas, son):
        bas, son = pd.Timestamp(bas), pd.Timestamp(son)
        self.cagri.append((bas, son))
        if bas.year in self.bozuk:
            return None
        gunler = pd.bdate_range(bas.normalize(), son.normalize())
        idx = pd.DatetimeIndex([g + pd.Timedelta(hours=14, minutes=30 + k) for g in gunler for k in range(6)])
        idx = idx[(idx >= bas) & (idx < son)]
        fiyat = (100.0 + (idx.dayofyear % 7) + idx.minute / 100.0) / self.faktor
        df = pd.DataFrame({"open": fiyat, "high": fiyat + 0.1, "low": fiyat - 0.1, "close": fiyat,
                           "volume": 1000.0, "trade_count": 10.0, "vwap": fiyat}, index=idx)
        return V.sip_bicim(df)


def _yil_dosyalari(kok: Path, sym: str) -> dict[int, pd.DataFrame]:
    return {int(p.stem.rsplit("_", 1)[1]): pd.read_parquet(p) for p in sorted(Path(kok).glob(f"{sym}_*.parquet"))}


# ───────────────────────── istek kısıcı ─────────────────────────


def test_kisici_dakikada_tavani_asmaz():
    s = Saat()
    k = V.Kisici(3, saat=s, uyku=s.uyu)
    for _ in range(3):
        k.bekle()
    assert s.uykular == []                      # ilk üç istek bekletilmez
    k.bekle()                                   # dördüncü: ilk istekten 60 sn sonraya kadar bekler
    assert sum(s.uykular) == pytest.approx(60.0)
    assert k.sayac == 4


def test_kisici_kayan_pencere_tam_60_saniye():
    s = Saat()
    k = V.Kisici(3, saat=s, uyku=s.uyu)
    for _ in range(3):
        k.bekle()
    s.t += 40.0                                 # 40 sn sonra pencere hâlâ dolu → 20 sn daha beklenir
    k.bekle()
    assert sum(s.uykular) == pytest.approx(20.0)


def test_kisici_duraklat_butun_istekleri_bekletir():
    s = Saat()
    k = V.Kisici(100, saat=s, uyku=s.uyu)
    k.duraklat(12.5)
    k.bekle()
    assert sum(s.uykular) == pytest.approx(12.5)


def test_bekleme_suresi_retry_after_tarih_reset_ve_geri_cekilme():
    assert V.bekleme_suresi({"Retry-After": "7"}, 0) == 7.0
    assert V.bekleme_suresi({"retry-after": "9"}, 0) == 9.0      # başlık adı büyük/küçük harf duyarsız
    simdi = 1_800_000_000.0
    tarih = pd.Timestamp(simdi + 30, unit="s", tz="UTC").strftime("%a, %d %b %Y %H:%M:%S GMT")
    assert V.bekleme_suresi({"Retry-After": tarih}, 0, simdi=simdi) == pytest.approx(30.0, abs=1.0)
    assert V.bekleme_suresi({"X-Ratelimit-Reset": str(simdi + 20)}, 0, simdi=simdi) == pytest.approx(21.0)
    assert V.bekleme_suresi({}, 0) == 2.0 and V.bekleme_suresi({}, 10) == 60.0   # üstel, 60 sn tavanlı


def test_kisitli_429da_retry_aftera_uyar_ve_yeniden_dener():
    s = Saat()
    k = V.Kisici(100, saat=s, uyku=s.uyu)
    sira = [Yanit(429, {"Retry-After": "7"}), Yanit(200, {"X-Ratelimit-Remaining": "150"})]
    istek = V.kisitli(lambda m, u, **kw: sira.pop(0), k, uyku=s.uyu)
    r = istek("GET", "https://x/y")
    assert r.status_code == 200
    assert s.uykular == [pytest.approx(7.0)]
    assert k.sayac == 2


def test_kisitli_baglanti_hatasinda_geri_cekilir_zaman_asimi_ekler():
    s = Saat()
    k = V.Kisici(100, saat=s, uyku=s.uyu)
    goren = []

    def orj(m, u, **kw):
        goren.append(kw)
        if len(goren) == 1:
            raise requests.ConnectionError("koptu")
        return Yanit(200)

    assert V.kisitli(orj, k, uyku=s.uyu)("GET", "https://x").status_code == 200
    assert goren[0]["timeout"] == 60            # requests'in sonsuz beklemesi kapatıldı
    assert s.uykular == [2.0]


def test_kisitli_hesap_butcesi_azalinca_sifirlanmayi_bekler():
    s = Saat()
    k = V.Kisici(100, saat=s, uyku=s.uyu)
    reset = time.time() + 15
    sira = [Yanit(200, {"X-Ratelimit-Remaining": "3", "X-Ratelimit-Reset": str(reset)}), Yanit(200)]
    istek = V.kisitli(lambda m, u, **kw: sira.pop(0), k, uyku=s.uyu)
    istek("GET", "https://x")
    istek("GET", "https://x")                   # ikinci istek bütçe sıfırlanana kadar bekler
    assert sum(s.uykular) == pytest.approx(16.0, abs=1.5)


# ───────────────────────── hisse: saf parçalar ─────────────────────────


def test_aralik_cikar():
    T = pd.Timestamp
    a, z = T("2016-01-01"), T("2017-01-01")
    assert V.aralik_cikar(a, z, T("2016-10-06"), T("2026-10-06")) == [(a, T("2016-10-06"))]
    assert V.aralik_cikar(T("2026-01-01"), T("2026-11-08"), T("2016-10-06"), T("2026-10-06")) == \
        [(T("2026-10-06"), T("2026-11-08"))]
    assert V.aralik_cikar(T("2020-01-01"), T("2021-01-01"), T("2016-10-06"), T("2026-10-06")) == []
    assert V.aralik_cikar(a, z, T("2018-01-01"), T("2019-01-01")) == [(a, z)]   # örtüşme yok


def test_seans_suz_yalniz_normal_seans_ve_tekil():
    idx = pd.DatetimeIndex(["2024-07-01 13:29", "2024-07-01 13:30", "2024-07-01 13:30", "2024-07-01 19:59",
                            "2024-07-01 20:00", "2024-07-04 15:00"])   # 4 Temmuz tatil
    df = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": np.arange(6.0), "volume": 1.0}, index=idx)
    out = V.seans_suz(df)
    assert list(out.index) == [pd.Timestamp("2024-07-01 13:30"), pd.Timestamp("2024-07-01 19:59")]
    assert out.loc["2024-07-01 13:30", "close"] == 2.0      # yinelenende SONRAKİ kalır
    assert list(out.columns) == list(V.SIP_KOLON) and out.index.name == "timestamp"
    assert out["trade_count"].isna().all()                 # gelmeyen kolon uydurulmaz


def test_birlestir_ayni_dakikada_yeni_cekim_kazanir_sirali_cikar():
    idx = pd.DatetimeIndex(["2024-01-02 14:31", "2024-01-02 14:30"])
    eski = pd.DataFrame({"close": [1.0, 2.0]}, index=idx)
    yeni = pd.DataFrame({"close": [9.0]}, index=idx[:1])
    out = V.birlestir([eski, yeni])
    assert list(out.index) == sorted(idx) and out.loc["2024-01-02 14:31", "close"] == 9.0
    assert V.birlestir([V.bos_sip()]).empty


def test_hisse_evreni_iex_dosya_adlarindan(tmp_path):
    for ad in ("AAPL_1m_split_iex.csv", "BRK-B_1m_split_iex.csv", "notlar.txt"):
        (tmp_path / ad).write_text("x")
    assert V.hisse_evreni(tmp_path) == ["AAPL", "BRK-B"]


def test_kapanis_tutar():
    s = SahteSip()
    eski = s("X", pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"))
    assert V.kapanis_tutar(eski, eski) is True
    assert V.kapanis_tutar(eski, SahteSip(faktor=2.0)("X", pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"))) is False
    assert V.kapanis_tutar(eski, eski.iloc[:3]) is None     # ortak bar yetersiz → karar yok


# ───────────────────────── hisse: doldurma ─────────────────────────


def test_hisse_sembol_doldurur_ve_kaldigi_yerden_devam_eder(tmp_path):
    kok, noral = tmp_path / "sip", tmp_path / "noral"
    s = SahteSip()
    simdi = pd.Timestamp("2018-03-01")
    r = V.hisse_sembol("AAA", range(2016, 2019), simdi, kok, noral, s)
    assert r["hata"] is None and r["yazilan"] == 3
    d = _yil_dosyalari(kok, "AAA")
    assert sorted(d) == [2016, 2017, 2018] and d[2018].index.max() < simdi
    n = len(s.cagri)
    r2 = V.hisse_sembol("AAA", range(2016, 2019), simdi, kok, noral, s)
    assert r2["yazilan"] == 0 and len(s.cagri) == n    # var olan dosya atlanır, ağa çıkılmaz


def test_hisse_sembol_hatayi_diske_yazmaz_ve_durur(tmp_path):
    kok = tmp_path / "sip"
    r = V.hisse_sembol("AAA", range(2016, 2019), pd.Timestamp("2018-03-01"), kok, tmp_path / "n",
                       SahteSip(bozuk_yillar={2017}))
    assert r["hata"] == "2017 çekim"
    assert sorted(_yil_dosyalari(kok, "AAA")) == [2016]   # 2017 boş dosya olarak YAZILMADI, 2018 denenmedi
    r2 = V.hisse_sembol("AAA", range(2016, 2019), pd.Timestamp("2018-03-01"), kok, tmp_path / "n", SahteSip())
    assert r2["yazilan"] == 2 and sorted(_yil_dosyalari(kok, "AAA")) == [2016, 2017, 2018]


def test_bos_yil_veri_yok_isaretidir(tmp_path):
    kok = tmp_path / "sip"

    def cek(sym, bas, son):
        return V.bos_sip() if pd.Timestamp(bas).year < 2017 else SahteSip()(sym, bas, son)

    V.hisse_sembol("YENI", range(2016, 2018), pd.Timestamp("2017-06-01"), kok, tmp_path / "n", cek)
    d = _yil_dosyalari(kok, "YENI")
    assert len(d[2016]) == 0 and len(d[2017]) > 0


def _noral_kur(noral: Path, sym: str, nb, ns, s: SahteSip) -> None:
    for y in range(nb.year, ns.year + 1):
        a, z = max(pd.Timestamp(year=y, month=1, day=1), nb), min(pd.Timestamp(year=y + 1, month=1, day=1), ns)
        V.yaz(s(sym, a, z), V.hedef_yol(noral, sym, y))


def test_tur107_parcalari_yeniden_indirilmez_yalniz_eksik_aralik(tmp_path, monkeypatch):
    nb, ns = pd.Timestamp("2016-03-01"), pd.Timestamp("2017-06-01")
    monkeypatch.setattr(V, "NORAL_BAS", nb)
    monkeypatch.setattr(V, "NORAL_SON", ns)
    kok, noral = tmp_path / "sip", tmp_path / "noral"
    _noral_kur(noral, "AAA", nb, ns, SahteSip())
    s = SahteSip()
    simdi = pd.Timestamp("2018-03-01")
    r = V.hisse_sembol("AAA", range(2016, 2019), simdi, kok, noral, s)
    assert r["noral"] is True and r["hata"] is None
    T = pd.Timestamp
    assert set(s.cagri) == {(T("2017-05-31"), T("2017-06-01")),     # tutarlılık denetimi: son noral günü
                            (T("2016-01-01"), nb), (ns, T("2018-01-01")), (T("2018-01-01"), simdi)}
    tam = SahteSip()
    d = _yil_dosyalari(kok, "AAA")
    for y in (2016, 2017):
        beklenen = tam("AAA", T(year=y, month=1, day=1), T(year=y + 1, month=1, day=1))
        pd.testing.assert_frame_equal(d[y], beklenen, check_freq=False)


def test_tur107_parcalari_tutmazsa_bastan_indirilir(tmp_path, monkeypatch):
    nb, ns = pd.Timestamp("2016-03-01"), pd.Timestamp("2017-06-01")
    monkeypatch.setattr(V, "NORAL_BAS", nb)
    monkeypatch.setattr(V, "NORAL_SON", ns)
    kok, noral = tmp_path / "sip", tmp_path / "noral"
    _noral_kur(noral, "AAA", nb, ns, SahteSip(faktor=1.0))
    s = SahteSip(faktor=2.0)                    # arada 2:1 bölünme oldu → eski parçalar bayat
    r = V.hisse_sembol("AAA", range(2016, 2018), pd.Timestamp("2017-12-31"), kok, noral, s)
    assert r["noral"] is False
    assert (pd.Timestamp("2016-01-01"), pd.Timestamp("2017-01-01")) in s.cagri   # tam yıl indirildi
    d = _yil_dosyalari(kok, "AAA")
    assert d[2016]["close"].max() < 60          # bütün yıl yeni düzeltmede (≈50), eski parça karışmadı


# ───────────────────────── hisse: güncelleme ─────────────────────────


def test_guncelle_yalniz_yeni_barlari_ekler_yil_doner_cift_yazmaz(tmp_path):
    kok, noral = tmp_path / "sip", tmp_path / "noral"
    s = SahteSip()
    V.hisse_guncelle("AAA", pd.Timestamp("2017-12-20 12:00"), kok, noral, s)
    once = _yil_dosyalari(kok, "AAA")
    assert once[2017].index.max() == pd.Timestamp("2017-12-19 14:35")
    simdi2 = pd.Timestamp("2018-01-10")
    r = V.hisse_guncelle("AAA", simdi2, kok, noral, s)
    assert r["hata"] is None and r["eklenen"] > 0
    d = _yil_dosyalari(kok, "AAA")
    tam = SahteSip()
    pd.testing.assert_frame_equal(d[2017], tam("A", pd.Timestamp("2017-01-01"), pd.Timestamp("2018-01-01")),
                                  check_freq=False)
    assert d[2018].index.min() == pd.Timestamp("2018-01-01 14:30") and d[2018].index.max() < simdi2
    r2 = V.hisse_guncelle("AAA", simdi2, kok, noral, s)        # aynı an, tekrar
    d2 = _yil_dosyalari(kok, "AAA")
    assert r2["eklenen"] == 0 and {y: len(v) for y, v in d2.items()} == {y: len(v) for y, v in d.items()}
    assert not any(v.index.duplicated().any() for v in d2.values())


def test_yilbasinda_yazilan_bos_yil_dosyasi_donup_kalmaz(tmp_path):
    kok, noral = tmp_path / "sip", tmp_path / "noral"
    s = SahteSip()
    V.hisse_guncelle("AAA", pd.Timestamp("2017-12-29 12:00"), kok, noral, s)
    V.hisse_guncelle("AAA", pd.Timestamp("2018-01-01 05:00"), kok, noral, s)   # yeni yılda henüz bar yok
    assert len(pd.read_parquet(V.hedef_yol(kok, "AAA", 2018))) == 0
    r = V.hisse_guncelle("AAA", pd.Timestamp("2018-01-05"), kok, noral, s)
    d = _yil_dosyalari(kok, "AAA")
    assert d[2018].index.min() == pd.Timestamp("2018-01-01 14:30") and r["eklenen"] > 0
    assert d[2017].index.max() == pd.Timestamp("2017-12-29 14:35")


def test_guncelle_yeni_bolunmede_butun_gecmisi_bastan_indirir(tmp_path):
    kok, noral = tmp_path / "sip", tmp_path / "noral"
    s = SahteSip()
    V.hisse_guncelle("AAA", pd.Timestamp("2018-02-15"), kok, noral, s)
    s.faktor = 2.0                               # 2:1 bölünme: Alpaca geçmişi yarıya düzeltir
    r = V.hisse_guncelle("AAA", pd.Timestamp("2018-02-20"), kok, noral, s)
    assert r.get("yeniden") is True and r["hata"] is None
    d = _yil_dosyalari(kok, "AAA")
    assert all(v["close"].max() < 60 for v in d.values() if len(v))
    assert json.loads((kok / "_bolunme_bekleyen.json").read_text()) == []


def test_bolunme_yeniden_indirmesi_yarida_kalirsa_sonraki_kosu_tamamlar(tmp_path):
    kok, noral = tmp_path / "sip", tmp_path / "noral"
    s = SahteSip()
    V.hisse_guncelle("AAA", pd.Timestamp("2018-02-15"), kok, noral, s)
    s.faktor, s.bozuk = 2.0, {2017}
    r = V.hisse_guncelle("AAA", pd.Timestamp("2018-02-20"), kok, noral, s)
    assert r["hata"] == "yeniden indirme 2017"
    assert json.loads((kok / "_bolunme_bekleyen.json").read_text()) == ["AAA"]
    s.bozuk = set()
    s.cagri.clear()
    r2 = V.hisse_guncelle("AAA", pd.Timestamp("2018-02-21"), kok, noral, s)
    assert r2.get("yeniden") is True and r2["hata"] is None
    assert (pd.Timestamp("2016-01-01"), pd.Timestamp("2017-01-01")) in s.cagri
    assert json.loads((kok / "_bolunme_bekleyen.json").read_text()) == []
    assert all(v["close"].max() < 60 for v in _yil_dosyalari(kok, "AAA").values() if len(v))


# ───────────────────────── güvenlik: yazma yeri, kilit ─────────────────────────


def test_proje_icine_yazmaz(tmp_path, monkeypatch):
    # Sahte proje kökü: yasak bozulsa bile (mutasyon) gerçek depoya dosya düşmez.
    proje = tmp_path / "proje"
    monkeypatch.setattr(V, "PROJE", proje.resolve())
    with pytest.raises(ValueError, match="OneDrive"):
        V.yaz(V.bos_sip(), proje / "data" / "deneme.parquet")
    with pytest.raises(ValueError):
        V.disarida(proje / "data" / "x.json")
    with pytest.raises(ValueError):
        V.Kilit(proje / "_kilit").__enter__()
    assert not (proje / "data" / "deneme.parquet").exists()
    V.yaz(V.bos_sip(), tmp_path / "x.parquet")          # proje dışı serbest
    monkeypatch.undo()
    assert V.PROJE == Path(__file__).resolve().parents[1]   # varsayılan kök = bu depo (OneDrive)


def test_kilit_mesgul_ve_bayat_kilit_devralinir(tmp_path):
    yol = tmp_path / "_kilit"
    with V.Kilit(yol):
        with pytest.raises(V.KilitMesgul):
            with V.Kilit(yol):
                pass
    assert not yol.exists()
    yol.write_text("pid=1 eski")
    eski = time.time() - 4000
    os.utime(yol, (eski, eski))                 # ölmüş koşunun kilidi
    with V.Kilit(yol, bayat_sn=1800):
        assert "pid=" in yol.read_text()


def test_noral_indir_hatayi_yazmaz(tmp_path, monkeypatch):
    import research.noral_282m_backtest as M

    monkeypatch.setattr(V, "alpaca_kur", lambda *a, **k: None)
    monkeypatch.setattr(V, "sip_parca", lambda sym, a, z: None if a.year == 2016 else V.bos_sip())
    M.indir(tmp_path, ["AAA"], 0.0)
    yazilan = sorted(p.name for p in (tmp_path / "sip_rth").glob("*.parquet"))
    assert "AAA_2016.parquet" not in yazilan and "AAA_2017.parquet" in yazilan


# ───────────────────────── kripto: saf parçalar ─────────────────────────


def test_usdt_adaylari_suzgeci():
    girdi = ["BTCUSDT", "BTCUPUSDT", "BTCDOWNUSDT", "XRPUSDT", "XRPBEARUSDT", "JUPUSDT", "USDCUSDT",
             "EURUSDT", "FDUSDUSDT", "ETHBTC", "USDT"]
    assert V.usdt_adaylari(girdi) == ["BTCUSDT", "JUPUSDT", "XRPUSDT"]   # JUP kaldıraçlı sanılmaz


def test_stabil_mi():
    ay = pd.date_range("2023-01-01", periods=6, freq="MS")
    assert V.stabil_mi(pd.DataFrame({"close": [1.0, 0.999, 1.002, 1.0, 0.998, 1.001]}, index=ay))
    assert not V.stabil_mi(pd.DataFrame({"close": [1.0, 1.3, 0.7, 1.0, 1.1, 1.0]}, index=ay))
    assert not V.stabil_mi(pd.DataFrame({"close": [1.0, 1.0]}, index=ay[:2]))   # ≥3 ay gerekir


def test_evren_sec_listeden_cikmisi_yillik_ilklerden_alir_yarim_ayi_saymaz():
    ay = pd.date_range("2018-01-01", "2020-12-01", freq="MS")

    def seri(f):
        return pd.DataFrame({"quote_volume": [f(t) for t in ay], "close": 5.0}, index=ay)

    hacim = {
        "AAAUSDT": seri(lambda t: 100.0),
        "OLUUSDT": seri(lambda t: 200.0 if t.year == 2018 else 0.0),   # 2018'de en büyük, sonra öldü
        "KUCUKUSDT": seri(lambda t: 1.0),
        "STBUSDT": pd.DataFrame({"quote_volume": 1e9, "close": 1.0}, index=ay),   # sabit para
    }
    hacim["KUCUKUSDT"].loc[pd.Timestamp("2020-12-01"), "quote_volume"] = 1e12   # yarım ay
    ev = V.evren_sec(hacim, {"AAAUSDT": "TRADING", "OLUUSDT": "BREAK"}, ["KUCUKUSDT"],
                     bu_ay=pd.Timestamp("2020-12-01"), n_toplam=1, n_yillik=1)
    d = {e["sembol"]: e for e in ev}
    assert set(d) == {"AAAUSDT", "OLUUSDT", "KUCUKUSDT"}
    assert "toplam#1" in d["AAAUSDT"]["neden"] and "2019#1" in d["AAAUSDT"]["neden"]
    assert d["OLUUSDT"]["neden"] == ["2018#1"] and d["OLUUSDT"]["durum"] == "BREAK"
    assert d["KUCUKUSDT"]["neden"] == ["çekirdek"] and d["KUCUKUSDT"]["durum"] == "YOK"
    assert d["KUCUKUSDT"]["toplam_hacim_usdt"] == 35.0                # yarım ayın 1e12'si sayılmadı


def test_checksum_dogrula():
    veri = b"zip-icerigi"
    h = hashlib.sha256(veri).hexdigest()
    assert V.checksum_dogrula(veri, f"{h}  BTCUSDT-1m-2020-01.zip\n", "BTCUSDT-1m-2020-01.zip")
    assert V.checksum_dogrula(veri, h.upper(), "x.zip")
    assert not V.checksum_dogrula(veri + b"!", f"{h}  x.zip", "x.zip")
    assert not V.checksum_dogrula(veri, f"{h}  BASKA.zip", "x.zip")
    assert not V.checksum_dogrula(veri, "<html>404</html>", "x.zip")


def _kline_satirlari(zamanlar: pd.DatetimeIndex, us: bool) -> list[list]:
    out = []
    for i, t in enumerate(zamanlar):
        ms = int(t.value // 10**6)
        ot = ms * 1000 if us else ms
        out.append([ot, 10 + i, 11 + i, 9 + i, 10.5 + i, 2.0, ot + (59_999_999 if us else 59_999), 21.0, 7,
                    1.0, 10.5, 0])
    return out


def test_kline_bicim_milisaniye_ve_mikrosaniye_ayni_zamana_cevrilir():
    t = pd.DatetimeIndex(["2024-12-31 23:59", "2025-01-01 00:00"])
    satir = _kline_satirlari(t[:1], us=False) + _kline_satirlari(t[1:], us=True)
    df = V.kline_bicim(pd.DataFrame(satir, columns=list(V.KLINE_KOLON)).astype(str))
    assert list(df.index) == list(t) and df.index.name == "timestamp"
    assert list(df.columns) == list(V.KRIPTO_KOLON) and df["trades"].dtype == np.int64


def test_kline_oku_baslikli_ve_basliksiz(tmp_path):
    t = pd.date_range("2025-03-01", periods=3, freq="min")
    satir = _kline_satirlari(t, us=True)
    gövde = "\n".join(",".join(map(str, r)) for r in satir) + "\n"
    (tmp_path / "a.csv").write_text(gövde)
    (tmp_path / "b.csv").write_text(",".join(V.KLINE_KOLON) + "\n" + gövde)
    a, b = V.kline_oku(tmp_path / "a.csv"), V.kline_oku(tmp_path / "b.csv")
    pd.testing.assert_frame_equal(a, b)
    assert list(a.index) == list(t)


def _zip(uyeler: dict[str, bytes]) -> bytes:
    tampon = io.BytesIO()
    with zipfile.ZipFile(tampon, "w") as z:
        for ad, veri in uyeler.items():
            z.writestr(ad, veri)
    return tampon.getvalue()


def test_zipten_oku_yol_ve_uye_denetimi(tmp_path):
    csv = "\n".join(",".join(map(str, r)) for r in _kline_satirlari(pd.date_range("2020-01-01", periods=2, freq="min"), False))
    for ad, uyeler in (("gezinme", {"../kacak.csv": csv.encode()}), ("iki", {"a.csv": b"1", "b.csv": b"2"}),
                       ("uzanti", {"a.exe": b"MZ"})):
        z = tmp_path / f"{ad}.zip"
        z.write_bytes(_zip(uyeler))
        ac = tmp_path / f"ac_{ad}"
        ac.mkdir()
        with pytest.raises(ValueError):
            V.zipten_oku(z, ac)
    assert not (tmp_path / "kacak.csv").exists()
    iyi = tmp_path / "iyi.zip"
    iyi.write_bytes(_zip({"BTCUSDT-1m-2020-01.csv": csv.encode()}))
    dolu = tmp_path / "dolu"
    dolu.mkdir()
    (dolu / "x").write_text("x")
    with pytest.raises(ValueError, match="boş değil"):
        V.zipten_oku(iyi, dolu)
    bos = tmp_path / "bos"
    bos.mkdir()
    assert len(V.zipten_oku(iyi, bos)) == 2


def test_s3_listele_sayfalama():
    sayfalar = [
        "<ListBucketResult><IsTruncated>true</IsTruncated><NextMarker>p/B/</NextMarker>"
        "<CommonPrefixes><Prefix>p/A/</Prefix></CommonPrefixes><CommonPrefixes><Prefix>p/B/</Prefix></CommonPrefixes>"
        "</ListBucketResult>",
        "<ListBucketResult><IsTruncated>false</IsTruncated>"
        "<CommonPrefixes><Prefix>p/C/</Prefix></CommonPrefixes></ListBucketResult>",
    ]
    parametreler = []

    def al(url, params=None):
        parametreler.append(dict(params))
        return Yanit(200, metin=sayfalar[len(parametreler) - 1])

    onekler, anahtar = V.s3_listele(al, "p/")
    assert onekler == ["p/A/", "p/B/", "p/C/"] and anahtar == []
    assert "marker" not in parametreler[0] and parametreler[1]["marker"] == "p/B/"


def test_ay_gerekli():
    T = pd.Timestamp
    bu_ay = T("2026-11-01")
    assert not V.ay_gerekli("2026-11", None, bu_ay, "TRADING")              # yarım ay
    assert V.ay_gerekli("2026-10", None, bu_ay, "TRADING")
    assert not V.ay_gerekli("2026-09", T("2026-09-30 23:59"), bu_ay, "TRADING")
    assert V.ay_gerekli("2026-09", T("2026-09-12 10:00"), bu_ay, "TRADING")   # işlemdeki paritede boşluk doldurulur
    # Tur-134 (BULGU-134-Y6): son kayıt günlük güncellemeden gelmiş olabilir (delist ayın devamında) → liste-dışı paritenin
    # son ayı BİR KEZ aylık arşivden indirilir; indirilmiş aylar (tamam kümesi) tekrar istenmez.
    assert V.ay_gerekli("2018-10", T("2018-10-19 09:38"), bu_ay, "BREAK")
    assert not V.ay_gerekli("2018-10", T("2018-10-19 09:38"), bu_ay, "BREAK", {"2018-10"})
    assert V.ay_gerekli("2018-11", T("2018-10-19 09:38"), bu_ay, "BREAK")


# ───────────────────────── kripto: uçtan uca (sahte arşiv) ─────────────────────────


class SahteArsiv:
    """data.binance.vision taklidi: S3 listesi + aylık/günlük zip + CHECKSUM. Satırlar 6 saatte bir + ayın son
    dakikası (gerçek arşivde ay 23:59 barıyla biter)."""

    def __init__(self, sym: str, aylar: list[str], gunler: Sequence[str] = (),
                 bozuk: Collection[str] = frozenset()):
        self.sym, self.bozuk = sym, set(bozuk)
        self.dosya: dict[str, bytes] = {}
        self.istek: list[str] = []
        self.aylar = aylar
        for m in aylar:
            bas = pd.Timestamp(m + "-01")
            son = bas + pd.offsets.MonthBegin(1)
            z = pd.date_range(bas, son, freq="6h", inclusive="left").append(pd.DatetimeIndex([son - pd.Timedelta(minutes=1)]))
            self._ekle(f"monthly/klines/{sym}/1m/{sym}-1m-{m}", z)
        for g in gunler:
            self._ekle(f"daily/klines/{sym}/1m/{sym}-1m-{g}", pd.date_range(g, periods=4, freq="6h"))

    def _ekle(self, yol: str, zamanlar: pd.DatetimeIndex) -> None:
        us = zamanlar[0] >= pd.Timestamp("2025-01-01")
        csv = "\n".join(",".join(map(str, r)) for r in _kline_satirlari(zamanlar, us)) + "\n"
        ad = yol.rsplit("/", 1)[1]
        veri = _zip({ad + ".csv": csv.encode()})
        url = f"{V.VISION}/data/spot/{yol}.zip"
        self.dosya[url] = veri
        self.dosya[url + ".CHECKSUM"] = f"{hashlib.sha256(veri).hexdigest()}  {ad}.zip\n".encode()

    def al(self, url, params=None):
        self.istek.append(url)
        if url == V.S3_LISTE:
            anahtar = "".join(f"<Key>data/spot/monthly/klines/{self.sym}/1m/{self.sym}-1m-{m}.zip</Key>"
                              f"<Key>data/spot/monthly/klines/{self.sym}/1m/{self.sym}-1m-{m}.zip.CHECKSUM</Key>"
                              for m in self.aylar)
            return Yanit(200, metin=f"<ListBucketResult><IsTruncated>false</IsTruncated>{anahtar}</ListBucketResult>")
        if url not in self.dosya:
            return None
        veri = self.dosya[url]
        if url.endswith(".CHECKSUM") and any(b in url for b in self.bozuk):
            veri = b"0" * 64 + b"  bozuk.zip"
        return Yanit(200, icerik=veri)

    def zip_istekleri(self) -> int:
        return sum(1 for u in self.istek if u.endswith(".zip"))


def test_kripto_aylik_yil_dosyalari_mikrosaniye_ve_tekrar_cift_yazmaz(tmp_path):
    a = SahteArsiv("XUSDT", ["2024-11", "2024-12", "2025-01"])
    simdi = pd.Timestamp("2025-02-03 10:00")
    r = V.kripto_sembol("XUSDT", a.al, simdi, tmp_path)
    assert r["hata"] is None and r["yazilan"] == 3
    d = _yil_dosyalari(tmp_path, "XUSDT")
    assert d[2024].index.min() == pd.Timestamp("2024-11-01") and d[2024].index.max() == pd.Timestamp("2024-12-31 23:59")
    assert d[2025].index.min() == pd.Timestamp("2025-01-01") and len(d[2025]) == 31 * 4 + 1   # µs doğru çevrildi
    assert not (tmp_path / "_ham").exists() or not any((tmp_path / "_ham").iterdir())    # açılan dosyalar silindi
    n = a.zip_istekleri()
    r2 = V.kripto_sembol("XUSDT", a.al, simdi, tmp_path)
    assert r2["yazilan"] == 0 and a.zip_istekleri() == n


def test_kripto_hata_ardisikligi_korur_sonraki_kosu_devam_eder(tmp_path):
    a = SahteArsiv("XUSDT", ["2024-11", "2024-12", "2025-01"], bozuk={"2024-12"})
    simdi = pd.Timestamp("2025-02-03")
    r = V.kripto_sembol("XUSDT", a.al, simdi, tmp_path)
    assert "CHECKSUM" in r["hata"]
    d = _yil_dosyalari(tmp_path, "XUSDT")
    assert sorted(d) == [2024] and d[2024].index.max() < pd.Timestamp("2024-12-01")   # Ocak atlanıp yazılmadı
    a.bozuk.clear()
    V.kripto_sembol("XUSDT", a.al, simdi, tmp_path)
    d = _yil_dosyalari(tmp_path, "XUSDT")
    assert len(d[2024]) == (30 + 31) * 4 + 2 and len(d[2025]) == 31 * 4 + 1
    assert not d[2024].index.duplicated().any()


def test_kripto_listede_olup_inmeyen_ayda_durur(tmp_path):
    a = SahteArsiv("XUSDT", ["2024-10", "2024-11", "2024-12"])
    del a.dosya[f"{V.VISION}/data/spot/monthly/klines/XUSDT/1m/XUSDT-1m-2024-11.zip"]
    r = V.kripto_sembol("XUSDT", a.al, pd.Timestamp("2025-01-05"), tmp_path)
    assert "2024-11" in r["hata"]
    assert _yil_dosyalari(tmp_path, "XUSDT")[2024].index.max() == pd.Timestamp("2024-10-31 23:59")   # Aralık yazılmadı


def test_kripto_gunluk_ekler_yayimlanmamis_gunde_durur_cift_yazmaz(tmp_path):
    a = SahteArsiv("XUSDT", ["2025-01"], gunler=["2025-02-01", "2025-02-02"])
    simdi = pd.Timestamp("2025-02-04 08:00")      # dün = 02-03, henüz yayımlanmadı
    r = V.kripto_sembol("XUSDT", a.al, simdi, tmp_path, gunluk=True, durum="TRADING")
    assert r["hata"] is None and r["eklenen"] == 8
    d = _yil_dosyalari(tmp_path, "XUSDT")
    assert d[2025].index.max() == pd.Timestamp("2025-02-02 18:00")
    r2 = V.kripto_sembol("XUSDT", a.al, simdi, tmp_path, gunluk=True, durum="TRADING")
    assert r2["eklenen"] == 0 and len(_yil_dosyalari(tmp_path, "XUSDT")[2025]) == len(d[2025])


def test_listeden_cikmis_paritede_gunluk_zip_istenmez(tmp_path):
    a = SahteArsiv("OLUUSDT", ["2018-09", "2018-10"], gunler=["2018-11-01"])
    V.kripto_sembol("OLUUSDT", a.al, pd.Timestamp("2025-02-04"), tmp_path, gunluk=True, durum="BREAK")
    assert not any("/daily/" in u for u in a.istek)


# ───────────────────────── envanter ─────────────────────────


def test_envanter_kaynak_ozeti(tmp_path):
    s = SahteSip()
    V.yaz(s("AAA", pd.Timestamp("2016-01-01"), pd.Timestamp("2017-01-01")), tmp_path / "sip_1m" / "AAA_2016.parquet")
    V.yaz(s("AAA", pd.Timestamp("2017-01-01"), pd.Timestamp("2017-03-01")), tmp_path / "sip_1m" / "AAA_2017.parquet")
    V.yaz(V.bos_sip(), tmp_path / "sip_1m" / "BBB_2016.parquet")
    (tmp_path / "sip_1m" / "_bolunme_bekleyen.json").write_text("[]")
    V.yaz(s("AAA", pd.Timestamp("2016-06-01"), pd.Timestamp("2016-07-01")),
          tmp_path / "noral_282m" / "sip_rth" / "AAA_2016.parquet")
    a = SahteArsiv("XUSDT", ["2024-12"])
    V.kripto_sembol("XUSDT", a.al, pd.Timestamp("2025-01-05"), tmp_path / "kripto_1m")
    iex = tmp_path / "alpaca_1m_iex"
    iex.mkdir()
    (iex / "AAA_1m_split_iex.csv").write_text(
        "timestamp,open,high,low,close,volume\n2024-09-23 13:30:00,1,1,1,1,1\n2024-09-24 19:59:00,1,1,1,1,1\n")
    e = V.envanter(tmp_path, tmp_path / "envanter.json")
    k = e["kaynaklar"]
    sip_satir = len(pd.read_parquet(tmp_path / "sip_1m" / "AAA_2016.parquet")) + \
        len(pd.read_parquet(tmp_path / "sip_1m" / "AAA_2017.parquet"))
    assert k["sip_1m"]["sembol"] == 1 and k["sip_1m"]["dosya"] == 3 and k["sip_1m"]["bos_dosya"] == 1
    assert k["sip_1m"]["satir"] == sip_satir and k["sip_1m"]["bas"] == "2016-01-01T14:30:00"
    assert k["sip_1m"]["bolunme_bekleyen"] == []
    assert k["kripto_1m"]["satir"] == 31 * 4 + 1 and k["kripto_1m"]["son"] == "2024-12-31T23:59:00"
    assert k["alpaca_1m_iex"]["satir"] == 2 and k["alpaca_1m_iex"]["son"] == "2024-09-24T19:59:00"
    assert e["toplam"]["ham_bar"] == sip_satir + 31 * 4 + 1 + 2          # Tur-107 alt kümesi sayılmaz
    assert e["toplam"]["bayt"] == sum(v["bayt"] for v in k.values()) > 0
    assert "meta_dataset_hist_1m_2y_orta" not in k
    assert json.loads((tmp_path / "envanter.json").read_text(encoding="utf-8"))["toplam"] == e["toplam"]
