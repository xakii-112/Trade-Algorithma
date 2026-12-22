"""Tur-170 — IV geçmişinde kaynak karışması (BULGU-170-1) + backfill'in atomik yazımı (BULGU-170-2).

`data/iv_history/<SYM>.csv` iki AYRI ölçümü aynı `iv` sütununda biriktiriyordu: DoltHub `iv_current` (backfill) ve
canlı yfinance ATM call IV'si (`append_iv_today`). Aynı günde ölçüldükleri 10.828 sembol-günde oran (yf/dolt)
ortanca 0,9954 ama p10/p90 0,86/1,353 → 252 günlük min/max penceresi kaynak dağılımına bağlıydı. Backfill'in
"varsayılan tek kaynak" koruması da canlı süreç her gün yfinance satırı ekledikçe kendiliğinden bozuluyordu.

Düzeltme İLERİYE dönüktür: satırlar `kaynak` sütunu taşır, `get_iv_rank` penceredeki kaynakları ve karışıklık
hükmünü (True/False/None) döndürür; rank'in KENDİSİ değişmez (bit-denk). Eski etiketsiz satırlar "bilinmiyor"
sayılır ve hüküm None olur — ölçüm yokluğu "karışık değil" diye raporlanmaz.
"""
from __future__ import annotations

import inspect
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

import nihai.data.iv_history as ivh


@pytest.fixture
def ivdir(tmp_path, monkeypatch):
    monkeypatch.setattr(ivh, "IV_HIST_DIR", tmp_path)
    import nihai.data.market_calendar as mc
    monkeypatch.setattr(mc, "now_et_naive", lambda: datetime(2026, 12, 4, 17, 30))
    return tmp_path


def _gunler(n: int, bas: str = "2025-01-01") -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(bas, periods=n)]


def _yaz(p: Path, gunler, ivs, kaynaklar=None) -> None:
    d = {"date": gunler, "iv": ivs}
    if kaynaklar is not None:
        d["kaynak"] = kaynaklar
    pd.DataFrame(d).to_csv(p, index=False)


# --------------------------------------------------------------------------- yazma
def test_170_append_kaynak_etiketi_yazar_ve_ayni_gun_gunceller(ivdir):
    ivh.append_iv_today("AAPL", 0.25)
    df = pd.read_csv(ivdir / "AAPL.csv")
    assert list(df.columns) == ["date", "iv", "kaynak"]
    assert df["kaynak"].tolist() == [ivh.KAYNAK_CANLI] and df["date"].tolist() == ["2026-12-04"]
    ivh.append_iv_today("AAPL", 0.31, kaynak=ivh.KAYNAK_DOLT)              # aynı gün ezilir, etiket de
    df = pd.read_csv(ivdir / "AAPL.csv")
    assert len(df) == 1 and df["iv"].iloc[0] == pytest.approx(0.31) and df["kaynak"].iloc[0] == ivh.KAYNAK_DOLT


def test_170_eski_dosyada_gecmis_etiketsiz_kalir(ivdir):
    g = _gunler(40, "2026-08-03")                   # Tur-203: rank penceresi son 365 gündür
    _yaz(ivdir / "MSFT.csv", g, [0.20 + 0.001 * k for k in range(40)])     # Tur-169 biçimi: date,iv
    ivh.append_iv_today("MSFT", 0.30)
    df = pd.read_csv(ivdir / "MSFT.csv", keep_default_na=False)
    assert list(df.columns) == ["date", "iv", "kaynak"]
    assert (df["kaynak"].iloc[:40] == "").all()                           # geçmiş UYDURULMADI
    assert df["kaynak"].iloc[-1] == ivh.KAYNAK_CANLI
    r = ivh.get_iv_rank("MSFT", 0.25)
    assert r.kaynaklar == (ivh.KAYNAK_BILINMIYOR, ivh.KAYNAK_CANLI) and r.kaynak_karisik is None


# --------------------------------------------------------------------------- hüküm
@pytest.mark.parametrize("etiketler, beklenen_kume, beklenen_hukum", [
    (["yf_atm"] * 60, ("yf_atm",), False),
    (["dolt"] * 30 + ["yf_atm"] * 30, ("dolt", "yf_atm"), True),
    (["dolt"] * 20 + [""] * 20 + ["yf_atm"] * 20, ("bilinmiyor", "dolt", "yf_atm"), True),
    ([""] * 30 + ["dolt"] * 30, ("bilinmiyor", "dolt"), None),
    ([""] * 60, ("bilinmiyor",), None),
])
def test_170_karisiklik_hukmu(ivdir, etiketler, beklenen_kume, beklenen_hukum):
    _yaz(ivdir / "X.csv", _gunler(60), [0.2 + 0.002 * k for k in range(60)], etiketler)
    r = ivh.get_iv_rank("X", 0.25)
    assert r.measured is True
    assert r.kaynaklar == beklenen_kume
    assert r.kaynak_karisik is beklenen_hukum


def test_170_etiket_sutunu_yoksa_bilinmiyor(ivdir):
    _yaz(ivdir / "Y.csv", _gunler(60), [0.2 + 0.002 * k for k in range(60)])
    r = ivh.get_iv_rank("Y", 0.25)
    assert r.kaynaklar == (ivh.KAYNAK_BILINMIYOR,) and r.kaynak_karisik is None


def test_170_yalniz_rank_penceresi_sayilir(ivdir):
    """252 satırlık pencerenin DIŞINDAKİ eski Dolt satırları ve karar gününden SONRAKİ satırlar sayılmaz."""
    n = ivh.ROLLING_WINDOW_DAYS + 48
    g = _gunler(n, "2025-01-01")
    etiket = ["dolt"] * 48 + ["yf_atm"] * ivh.ROLLING_WINDOW_DAYS
    g_ileri = g + ["2027-01-04"]                                          # gelecek satırı (replay kopyası)
    _yaz(ivdir / "Z.csv", g_ileri, [0.2 + 0.0005 * k for k in range(n)] + [0.9], etiket + ["dolt"])
    r = ivh.get_iv_rank("Z", 0.3)
    assert r.sample_size == ivh.ROLLING_WINDOW_DAYS
    assert r.kaynaklar == ("yf_atm",) and r.kaynak_karisik is False


def test_170_olcumsuz_dallar_da_kaynak_tasir(ivdir):
    _yaz(ivdir / "L.csv", _gunler(10), [0.2] * 5 + [0.3] * 5, ["dolt"] * 5 + ["yf_atm"] * 5)
    r = ivh.get_iv_rank("L", 0.25)
    assert r.measured is False and r.confidence.startswith("LOW_CONFIDENCE")
    assert r.kaynaklar == ("dolt", "yf_atm") and r.kaynak_karisik is True
    r2 = ivh.get_iv_rank("L", float("nan"))
    assert r2.confidence == "NO_CURRENT_IV" and r2.kaynak_karisik is True
    r3 = ivh.get_iv_rank("YOK", 0.25)
    assert r3.confidence == "NO_HISTORY" and r3.kaynaklar == () and r3.kaynak_karisik is None


def test_170_rank_bit_denk(ivdir):
    """Etiket sütunu rank'in kendisini DEĞİŞTİRMEZ."""
    g = _gunler(120)
    ivs = [0.15 + 0.3 * abs(((k * 37) % 101) / 101 - 0.5) for k in range(120)]
    _yaz(ivdir / "A.csv", g, ivs)
    _yaz(ivdir / "B.csv", g, ivs, ["dolt"] * 60 + ["yf_atm"] * 60)
    for cur in (0.10, 0.2, 0.27, 0.5):
        a, b = ivh.get_iv_rank("A", cur), ivh.get_iv_rank("B", cur)
        assert (a.iv_rank, a.confidence, a.sample_size, a.measured) == \
            (b.iv_rank, b.confidence, b.sample_size, b.measured)


def test_170_history_stats_kaynak_sayimi(ivdir):
    _yaz(ivdir / "S.csv", _gunler(6), [0.2, 0.3, "bad", 0.4, 0.5, 0.6], ["dolt", "dolt", "dolt", "", "yf_atm", "yf_atm"])
    st = ivh.history_stats("S")
    assert st["days"] == 5
    assert st["kaynaklar"] == {"bilinmiyor": 1, "dolt": 2, "yf_atm": 2}    # bozuk satır sayılmaz


# --------------------------------------------------------------------------- backfill
def _dolt_df(gunler, ivs):
    return pd.DataFrame({"date": gunler, "act_symbol": "AAA", "iv_current": ivs})


def test_170_backfill_dolt_etiketi_ve_birlestirme(ivdir):
    from research import backfill_iv_history as bf
    g = _gunler(10)
    # canlı dosya: son 3 gün Dolt'ta yok → birleştirmede kendi etiketini KORUR; biri etiketsiz eski satır
    _yaz(ivdir / "AAA.csv", g[5:], [0.5, 0.5, 0.31, 0.32, 0.33], ["", "yf_atm", "yf_atm", "yf_atm", "yf_atm"])
    out = bf.backfill_symbol("AAA", merge=True, df=_dolt_df(g[:7], [0.2 + 0.01 * k for k in range(7)]))
    assert out["durum"] == "YAZILDI" and out["satir"] == 10
    df = pd.read_csv(ivdir / "AAA.csv", keep_default_na=False)
    assert df["kaynak"].tolist() == ["dolt"] * 7 + ["yf_atm"] * 3
    assert df["iv"].iloc[6] == pytest.approx(0.26)                        # çakışan günde Dolt taban


def test_170_backfill_tek_kaynak_yedegi_kopyalar_ve_atomik_yazar(ivdir, monkeypatch):
    from research import backfill_iv_history as bf
    g = _gunler(5)
    eski = ivdir / "BBB.csv"
    _yaz(eski, g, [0.4] * 5)
    eski_bayt = eski.read_bytes()
    goruldu = []
    gercek = bf.atomic_write_text

    def _izle(p, text, **kw):
        goruldu.append((Path(p).exists(), Path(p).read_bytes() if Path(p).exists() else None))
        return gercek(p, text, **kw)

    monkeypatch.setattr(bf, "atomic_write_text", _izle)
    out = bf.backfill_symbol("BBB", df=_dolt_df(g, [0.2] * 5))
    assert out["kaynak"] == "DOLT_TEK_KAYNAK"
    assert goruldu == [(True, eski_bayt)]                                 # yazım anında dosya YERİNDE
    yedekler = list(ivdir.glob("BBB.csv.yedek-*"))
    assert len(yedekler) == 1 and yedekler[0].read_bytes() == eski_bayt
    assert pd.read_csv(eski)["kaynak"].tolist() == ["dolt"] * 5


# --------------------------------------------------------------------------- bağlantı
def test_170_karar_logu_kaynagi_basar():
    from nihai.execution import main as M
    src = inspect.getsource(M)
    assert "kaynak={'+'.join(ivr.kaynaklar) or '-'} karisik={ivr.kaynak_karisik}" in src
