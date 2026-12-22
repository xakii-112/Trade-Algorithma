"""Tur-202 — ölçüm yüzeylerindeki yanılgılar: getiri raporu, gölge kasa kıyası, elle açılan opsiyon, yapı önerisi."""
from __future__ import annotations

import csv
from types import SimpleNamespace

import pandas as pd
import pytest

from nihai.execution import golge_kasalar as G
from nihai.risk.options_analyzer import compute_greeks
from nihai.web import tearsheet as TS
from nihai.web import web_dashboard as WD
from research import postmortem as PM


# --------------------------------------------------------------- 202-1 getiri raporu
def _defter(satirlar) -> pd.DataFrame:
    return pd.DataFrame(satirlar, columns=["exit_time", "realized_pnl", "nlv_after"])


def test_202_1_telafi_satiri_gunun_getirisini_bozmaz():
    """21 Ekim'in kapanışı ÖNCE, 20 Ekim'inki (kesinti telafisi, eski bar zamanı) SONRA yazılmış."""
    r = TS.build_daily_returns(_defter([
        ("2026-10-19 10:00", 100.0, 10_100.0),
        ("2026-10-21 10:00", 500.0, 10_600.0),
        ("2026-10-20 10:00", -106.0, 10_494.0)]))
    assert r.loc["2026-10-20"] == pytest.approx(-106.0 / 10_100.0)          # eskiden +%3,9 (zarar günü kazanç)
    assert r.loc["2026-10-21"] == pytest.approx(500.0 / 9_994.0)
    assert (1 + r).prod() == pytest.approx(10_494.0 / 10_000.0)


def test_202_1_esit_damgada_getiri_sirasiz_secimden_etkilenmez():
    ek, nlv = [], 10_000.0
    for i in range(40):                                                     # >16 satır: kararsız sıralama burada bozuluyordu
        nlv += (kz := 10.0 if i % 3 else -25.0)
        ek.append(("2026-10-20 10:00", kz, nlv))
    ek.append(("2026-10-21 10:00", 50.0, nlv + 50.0))
    r = TS.build_daily_returns(_defter(ek))
    assert r.iloc[0] == pytest.approx((nlv - 10_000.0) / 10_000.0)
    assert r.iloc[1] == pytest.approx(50.0 / nlv)


def test_202_1_islem_disi_sicrama_getiri_degil_ama_taban():
    r = TS.build_daily_returns(_defter([
        ("2026-10-19 10:00", 100.0, 10_100.0),
        ("2026-10-20 10:00", 101.0, 20_201.0),                              # +10.000 işlem dışı (elle sermaye)
        ("2026-10-21 10:00", 202.01, 20_403.01)]))
    assert r.tolist() == pytest.approx([0.01, 0.01, 0.01])


def test_202_1_gun_isareti_her_zaman_gunun_kzsi_ile_ayni():
    df = _defter([("2026-10-21 10:00", 5.0, 1005.0), ("2026-10-20 10:00", -7.0, 998.0),
                  ("2026-10-19 10:00", 3.0, 1001.0), ("2026-10-20 11:00", 2.0, 1003.0)])
    r = TS.build_daily_returns(df)
    kz = df.groupby(pd.to_datetime(df["exit_time"]).dt.normalize())["realized_pnl"].sum()
    assert ((r > 0) == (kz.reindex(r.index) > 0)).all()


# --------------------------------------------------------------- 202-2 gölge kasalar
def _islemler(kok, satirlar) -> None:
    with (kok / "islemler.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(G._ISLEM_KOLON))
        w.writeheader()
        for kasa, adet, giris, kz in satirlar:
            w.writerow({"kasa": kasa, "sembol": "AAPL", "taraf": "LONG", "adet": adet, "giris": giris, "kz": kz})


def test_202_2_az_islem_beceri_sayilmaz(tmp_path):
    """Kontrol 100 k$ işleyip −200 $, meta kapı 10 k$ işleyip −40 $: getiride 'iyi', dolar başına 2 kat KÖTÜ."""
    _islemler(tmp_path, [("kontrol", 1000, 100.0, -200.0), ("meta_kapi", 100, 100.0, -40.0)])
    k = G.durum_diskten(tmp_path)["kasalar"]
    assert k["kontrol"]["kz_bps"] == -20.0 and k["meta_kapi"]["kz_bps"] == -40.0
    assert k["meta_kapi"]["fark_kontrol_bps"] == -20.0
    assert k["meta_kapi"]["hacim"] == 10_000.0
    assert k["noral"]["kz_bps"] is None and k["noral"]["fark_kontrol_bps"] is None      # işlem yok → ölçüm yok


@pytest.mark.parametrize("bozuk", ["", "nan", "x"])
def test_202_2_hacmi_okunamayan_kasa_uydurulmaz(tmp_path, bozuk):
    _islemler(tmp_path, [("kontrol", 1000, 100.0, -200.0), ("noral", 10, bozuk, -5.0), ("noral", 10, 100.0, -5.0)])
    k = G.durum_diskten(tmp_path)["kasalar"]["noral"]
    assert k["islem"] == 2 and k["hacim"] is None and k["kz_bps"] is None and k["fark_kontrol_bps"] is None


def test_202_2_pano_farki_dolar_basina_basar():
    html = (WD.Path(WD.__file__).parent / "web_dashboard.html").read_text(encoding="utf-8")
    blok = html[html.index("async function loadGolgeKasalar"):html.index('push("m10-golge-kasalar")')]
    assert "k.fark_kontrol_bps" in blok and "k.kz_bps" in blok and "k.fark_kontrol_pp" not in blok


# --------------------------------------------------------------- 202-3 elle açılan opsiyon
def _saglayici(last):
    return SimpleNamespace(get_quote=lambda s: SimpleNamespace(last=last))


def _vade(gun: int) -> str:
    from nihai.data.market_calendar import now_et_naive
    return (now_et_naive().date() + pd.Timedelta(days=gun)).isoformat()


@pytest.mark.parametrize("tur,isaret", [("c", 1), ("p", -1)])
def test_202_3_elle_opsiyon_greekleri_primden_cozulur(tur, isaret):
    g = WD._manuel_opsiyon_greekleri(_saglayici(100.0), "AAPL", tur, 100.0, _vade(30), 4.0)
    bek = compute_greeks(option_type=tur, S=100.0, K=100.0, T=30 / 365.0, r=WD.CONFIG.backtest.risk_free_rate,
                         market_price=4.0)
    assert (g.delta, g.gamma, g.theta, g.vega, g.iv) == pytest.approx((bek.delta, bek.gamma, bek.theta, bek.vega, bek.iv))
    assert g.delta * isaret > 0 and g.theta < 0 and g.vega > 0 and g.gamma > 0


def test_202_3_olculemeyen_greek_yalniz_delta_varsayar():
    def patla(s):
        raise RuntimeError("ağ yok")
    for p in (_saglayici(None), SimpleNamespace(get_quote=patla)):
        g = WD._manuel_opsiyon_greekleri(p, "AAPL", "p", 100.0, _vade(30), 4.0)
        assert (g.delta, g.gamma, g.theta, g.vega) == (-0.5, 0.0, 0.0, 0.0)


# --------------------------------------------------------------- 202-4 dikey yapı önerisi
@pytest.mark.parametrize("yon", ["LONG", "SHORT"])
def test_202_4_dikey_yapi_iki_farkli_strike(yon):
    b = [x["strike_approx"] for x in WD._order_plan(3.2, 0.10, yon, 3.0, 3.4 if yon == "LONG" else 2.9)
         ["multi_leg_option"]["legs"]]
    assert b == ([3, 4] if yon == "LONG" else [3, 2])


def test_202_4_sifir_strike_onerilmez():
    assert WD._order_plan(0.8, 0.05, "SHORT", 0.9, 0.6)["multi_leg_option"] is None


# --------------------------------------------------------------- 202-5 post-mortem okuyucusu
def test_202_5_bomlu_ve_nan_satirli_defter(tmp_path, monkeypatch):
    t, e = tmp_path / "trades.csv", tmp_path / "eq.csv"
    simdi = pd.Timestamp.now(tz="America/New_York").tz_localize(None).isoformat(timespec="seconds")
    t.write_text(f"exit_time,realized_pnl\n{simdi},5\n", encoding="utf-8-sig")
    e.write_text(f"timestamp,equity\n{simdi},100\n{simdi},nan\n{simdi},90\n", encoding="utf-8-sig")
    monkeypatch.setattr(PM, "TRADES_CSV", t)
    monkeypatch.setattr(PM, "EQUITY_CSV", e)
    assert len(PM.load_trades("7d")) == 1                    # eskiden BOM yüzünden tüm defter süzülüyordu
    assert PM.load_equity("7d") == [100.0, 90.0]


# --------------------------------------------------------------- 202-6 vergi dökümü damgası
@pytest.mark.parametrize("damga", ["2027-01-01T01:30:00+00:00", "2027-01-01T01:30:00Z",
                                   pd.Timestamp("2027-01-01 01:30", tz="UTC"), "Fri, 01 Jan 2027 01:30:00 +0000"])
def test_202_6_etiketli_damga_et_gununde_kalir(damga):
    """31 Aralık 20:30 ET kapanışı 2026 vergi yılınındır; UTC'ye indirilince 2027'ye kayıyordu."""
    from nihai.tax_report import _parse_ts
    assert _parse_ts(damga).isoformat() == "2026-12-31T20:30:00"


@pytest.mark.parametrize("damga", ["2026-12-31 20:30:00", "2026-12-31T20:30", "12/31/2026 20:30"])
def test_202_6_etiketsiz_damga_zaten_et(damga):
    from nihai.tax_report import _parse_ts
    assert _parse_ts(damga).isoformat() == "2026-12-31T20:30:00"
