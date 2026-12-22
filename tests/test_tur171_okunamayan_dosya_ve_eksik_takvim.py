"""Tur-171 — okunamayan IV dosyasının kalıcı kilidi (BULGU-171-1) + Nasdaq kısmi hatasının "bilanço yok" sayılması (171-2).

BULGU-171-1: `data/iv_history/XOM.csv` 2026-09-17 20:16'dan (çift kayıtçı olayı) beri 0 bayt. `append_iv_today` her taramada
`pd.read_csv` → EmptyDataError atıyor, `main.scan_symbol` bunu debug'da yutuyordu → sembol bir daha hiç satır alamadı; onu geri
yükleyecek `backfill_symbol` de aynı okumada çöküyordu. Artık 0 bayt yeni dosya sayılır, bozuk dosya KENARA alınır (silinmez),
geçici G/Ç hatası kenara ALMAZ.

BULGU-171-2: `nasdaq_calendar.get_next_earnings` çekilemeyen günü atlayıp eşleşme bulamazsa "bilanço yok" (None) dönüyordu;
`event_calendar` yfinance boş (hatasız) + Nasdaq eksik taramada bunu 24 saat önbelleğe yazıp bilanço korumasını sessizce
kapatabiliyordu. Artık eksik tarama `+eksik` kaynak ekiyle 15 dk tutulur.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

import nihai.data.event_calendar as ec
import nihai.data.iv_history as ivh
import nihai.data.nasdaq_calendar as nc


@pytest.fixture
def ivdir(tmp_path, monkeypatch):
    monkeypatch.setattr(ivh, "IV_HIST_DIR", tmp_path)
    import nihai.data.market_calendar as mc
    monkeypatch.setattr(mc, "now_et_naive", lambda: datetime(2026, 12, 7, 15, 0))      # Pazartesi, seans içi
    return tmp_path


# --------------------------------------------------------------------------- 171-1 iv_history
def test_171_sifir_bayt_dosya_yeni_dosya_gibi(ivdir):
    (ivdir / "XOM.csv").write_bytes(b"")
    ivh.append_iv_today("XOM", 0.27)
    df = pd.read_csv(ivdir / "XOM.csv")
    assert df["date"].tolist() == ["2026-12-07"] and df["iv"].iloc[0] == pytest.approx(0.27)
    assert not list(ivdir.glob("XOM.csv.bozuk-*"))                       # kaybedilecek veri yoktu → kenara alınmaz
    assert ivh.get_iv_rank("XOM", 0.3).confidence == "LOW_CONFIDENCE_1"


@pytest.mark.parametrize("icerik", [b"foo,bar\n1,2\n", b"\xff\xfe\x00d\x00a\x00t\x00e\x00\n\x00\xff", b"\n\n  \n"])
def test_171_bozuk_dosya_kenara_alinir_silinmez(ivdir, icerik):
    p = ivdir / "AAA.csv"
    p.write_bytes(icerik)
    ivh.append_iv_today("AAA", 0.31)
    kenar = list(ivdir.glob("AAA.csv.bozuk-*"))
    assert len(kenar) == 1 and kenar[0].read_bytes() == icerik           # içerik bayt-eş korunur
    df = pd.read_csv(p)
    assert df["date"].tolist() == ["2026-12-07"] and df["kaynak"].tolist() == [ivh.KAYNAK_CANLI]


def test_171_gecici_okuma_hatasi_kenara_almaz(ivdir, monkeypatch):
    p = ivdir / "BBB.csv"
    p.write_text("date,iv\n2026-12-04,0.2\n", encoding="utf-8")
    once = p.read_bytes()

    def _kilit(*a, **k):
        raise PermissionError("OneDrive kilidi")

    monkeypatch.setattr(ivh.pd, "read_csv", _kilit)
    with pytest.raises(PermissionError):
        ivh.append_iv_today("BBB", 0.25)
    assert p.read_bytes() == once and not list(ivdir.glob("BBB.csv.bozuk-*"))


def test_171_saglam_dosya_eskisi_gibi_eklenir(ivdir):
    p = ivdir / "CCC.csv"
    p.write_text("date,iv\n2026-12-04,0.2\n", encoding="utf-8")
    ivh.append_iv_today("CCC", 0.25)
    df = pd.read_csv(p, keep_default_na=False)
    assert df["date"].tolist() == ["2026-12-04", "2026-12-07"] and df["kaynak"].tolist() == ["", "yf_atm"]
    assert not list(ivdir.glob("CCC.csv.bozuk-*"))


@pytest.mark.parametrize("merge", [False, True])
def test_171_backfill_sifir_bayt_dosyayi_geri_yukler(ivdir, merge):
    from research import backfill_iv_history as bf
    (ivdir / "XOM.csv").write_bytes(b"")
    g = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", periods=5)]
    out = bf.backfill_symbol("XOM", merge=merge,
                             df=pd.DataFrame({"date": g, "act_symbol": "XOM", "iv_current": [0.2] * 5}))
    assert out["durum"] == "YAZILDI" and out["onceki"] == 0 and out["satir"] == 5
    assert out["kaynak"] == "DOLT_TEK_KAYNAK(eski okunamadi)"
    assert pd.read_csv(ivdir / "XOM.csv")["kaynak"].tolist() == ["dolt"] * 5
    assert len(list(ivdir.glob("XOM.csv.yedek-*"))) == 1                  # üzerine yazmadan önce yedek


# --------------------------------------------------------------------------- 171-2 nasdaq + event_calendar
@pytest.fixture
def pazartesi(monkeypatch):
    import nihai.data.market_calendar as mc
    monkeypatch.setattr(mc, "now_et_naive", lambda: datetime(2026, 12, 7, 10, 0))
    nc.clear_cache()
    yield date(2026, 12, 7)
    nc.clear_cache()


def _gunluk(cevap: dict):
    def _f(d, **k):
        return cevap.get(d, [])
    return _f


def test_171_nasdaq_eksik_gun_sayilir(pazartesi, monkeypatch):
    sali, cars, pers = (pazartesi + timedelta(days=i) for i in (1, 2, 3))
    hedef = nc.NasdaqEarnings("AAA", pers, "AMC")
    monkeypatch.setattr(nc, "fetch_earnings_for_date", _gunluk({sali: None, pers: [hedef]}))
    d: dict = {}
    assert nc.get_next_earnings("AAA", window_days=10, durum=d) == hedef
    assert d == {"eksik_gun": 1, "tam": False}                            # eşleşmeden ÖNCE bir gün çekilemedi
    d2: dict = {}
    assert nc.get_next_earnings("ZZZ", window_days=10, durum=d2) is None
    assert d2 == {"eksik_gun": 1, "tam": False}                           # "yok" değil "bilinmiyor"


def test_171_nasdaq_tam_tarama(pazartesi, monkeypatch):
    monkeypatch.setattr(nc, "fetch_earnings_for_date", _gunluk({}))
    d: dict = {}
    assert nc.get_next_earnings("AAA", window_days=10, durum=d) is None
    assert d == {"eksik_gun": 0, "tam": True}
    assert nc.get_next_earnings("AAA", window_days=10) is None             # durum vermeyen eski çağrı aynı


def test_171_eslesmeden_sonraki_eksik_gun_sayilmaz(pazartesi, monkeypatch):
    sali = pazartesi + timedelta(days=1)
    hedef = nc.NasdaqEarnings("AAA", sali, "BMO")
    monkeypatch.setattr(nc, "fetch_earnings_for_date",
                        _gunluk({sali: [hedef], pazartesi + timedelta(days=2): None}))
    d: dict = {}
    assert nc.get_next_earnings("AAA", window_days=10, durum=d) == hedef and d["tam"] is True


@pytest.fixture
def olay_dizini(tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "EVENTS_DIR", tmp_path)
    ec._MEM.clear()
    yield tmp_path
    ec._MEM.clear()


def _eksik_nasdaq(rec=None):
    def _f(sym, durum=None, **k):
        if durum is not None:
            durum.update(eksik_gun=2, tam=False)
        return rec
    return _f


def _yaslandir(d, sym, dakika):
    p = d / f"{sym}.json"
    raw = json.loads(p.read_text(encoding="utf-8"))
    raw["fetched_at"] = (datetime.fromisoformat(raw["fetched_at"]) - timedelta(minutes=dakika)).isoformat()
    p.write_text(json.dumps(raw), encoding="utf-8")


def test_171_yfinance_bos_nasdaq_eksik_kisa_cache(olay_dizini, monkeypatch):
    cagri = {"n": 0}

    def yf(sym):
        cagri["n"] += 1
        return (None, None, None, True, None)

    monkeypatch.setattr(ec, "_fetch_yfinance_events", yf)
    monkeypatch.setattr(ec, "_nasdaq_next_earnings", _eksik_nasdaq())
    e = ec.get_company_events("HHH", refresh=True)
    assert e.next_earnings is None and e.source == "yfinance" + ec._EKSIK_EK
    assert "HHH" not in ec._MEM                                          # 1 saatlik memo'ya girmez
    assert ec.get_company_events("HHH").source.endswith(ec._EKSIK_EK) and cagri["n"] == 1   # 15 dk içinde önbellek
    _yaslandir(olay_dizini, "HHH", ec.NEG_CACHE_TTL_MIN + 1)
    ec.get_company_events("HHH")
    assert cagri["n"] == 2                                               # 24 saat DEĞİL, 15 dk sonra yeniden dener


def test_171_eksik_taramada_bulunan_tarih_kullanilir_ama_kisa_tutulur(olay_dizini, monkeypatch):
    ne = date.today() + timedelta(days=5)
    monkeypatch.setattr(ec, "_fetch_yfinance_events", lambda sym: (None, None, None, True, None))
    monkeypatch.setattr(ec, "_nasdaq_next_earnings", _eksik_nasdaq(nc.NasdaqEarnings("III", ne, "AMC")))
    e = ec.get_company_events("III", refresh=True)
    assert e.next_earnings == ne and e.source == "yfinance+nasdaq" + ec._EKSIK_EK
    _yaslandir(olay_dizini, "III", ec.NEG_CACHE_TTL_MIN + 1)
    assert ec._load_cache("III") is None


def test_171_nasdaq_istisnasi_eksik_sayilir(olay_dizini, monkeypatch):
    def _patla(sym, **k):
        raise RuntimeError("beklenmedik")

    monkeypatch.setattr(ec, "_fetch_yfinance_events", lambda sym: (None, None, None, True, None))
    monkeypatch.setattr(ec, "_nasdaq_next_earnings", _patla)
    assert ec.get_company_events("JJJ", refresh=True).source == "yfinance" + ec._EKSIK_EK


def test_171_tam_taramada_davranis_degismez(olay_dizini, monkeypatch):
    def tam(sym, durum=None, **k):
        if durum is not None:
            durum.update(eksik_gun=0, tam=True)
        return None

    monkeypatch.setattr(ec, "_fetch_yfinance_events", lambda sym: (None, None, None, True, None))
    monkeypatch.setattr(ec, "_nasdaq_next_earnings", tam)
    e = ec.get_company_events("KKK", refresh=True)
    assert e.source == "yfinance" and "KKK" in ec._MEM
    _yaslandir(olay_dizini, "KKK", ec.NEG_CACHE_TTL_MIN + 1)
    assert ec._load_cache("KKK") is not None                            # başarı kaydı 24 saat
