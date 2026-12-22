"""Tur-201 — nakit temettü muhasebesi (BULGU-201-1) ve durum dosyasının korunması (BULGU-201-2)."""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from nihai.execution import main as M
from nihai.execution import state as S
from nihai.risk import bolunme, temettu
from nihai.risk.position_manager import PositionManager, SlippageModel
from nihai.risk.risk_manager import PortfolioState
from nihai.signals.strategy import Signal, SignalAction

EX = date(2026, 12, 1)


@pytest.fixture(autouse=True)
def _temiz(monkeypatch):
    monkeypatch.setattr(temettu, "_ONBELLEK", {})
    monkeypatch.setattr(S.time, "sleep", lambda *_: None)


def _kur(side="LONG", entry=100.0, stop=90.0, target=130.0, qty=10, gun=datetime(2026, 11, 30, 10, 0)):
    ps = PortfolioState(equity=100_000, ath_equity=100_000, cash_balance=100_000)
    pm = PositionManager(ps, SlippageModel(stock_slippage_pct=0.0, option_slippage_pct=0.0))
    sig = Signal(action=SignalAction[side], symbol="LMT", price=entry, stop=stop, target=target, rr_ratio=3.0)
    pos = pm.open_from_signal(sig, {"shares": qty, "risk_dollars": 100.0}, now=gun, asset_type="stock")
    pm.temettuler = {"LMT": [(EX, 2.0)]}
    return ps, pm, pos


def _bar(pm, gun, f):
    return pm.update_all_with_bars({"LMT": (f, f, f, f)}, now=datetime(2026, *gun, 10, 0))


@pytest.mark.parametrize("side, stop, target, beklenen", [("LONG", 90.0, 130.0, 0.0), ("SHORT", 110.0, 70.0, 0.0)])
def test_201_ex_gun_dususu_ne_kar_ne_zarar(side, stop, target, beklenen):
    """Fiyat tam temettü kadar düşerse toplam getiri sıfırdır: LONG nakdi alır, SHORT öder."""
    ps, pm, pos = _kur(side, stop=stop, target=target)
    risk = pos.risk_dollars
    assert _bar(pm, (12, 1), 98.0) == []
    assert (pos.entry_price, pos.stop, pos.target) == (98.0, stop - 2.0, target - 2.0)
    assert pos.unrealized_pnl == beklenen and pos.risk_dollars == risk
    ce = pm.force_close(pos, 98.0, "TEST", datetime(2026, 12, 1, 11, 0))
    assert ce.realized_pnl == pytest.approx(beklenen) and ps.equity == pytest.approx(100_000)


def test_201_ex_gun_dususu_stopu_tetiklemez():
    _, pm, _ = _kur(stop=99.0)
    assert _bar(pm, (12, 1), 98.0) == []           # 99 stopu 97'ye indi
    _, pm, _ = _kur(stop=99.0)
    pm.temettuler = {}
    assert len(_bar(pm, (12, 1), 98.0)) == 1       # düzeltmesiz: sahte stop


def test_201_bir_kez_uygulanir_ve_diskten_sonra_da(tmp_path):
    ps, pm, pos = _kur()
    _bar(pm, (12, 1), 98.0)
    _bar(pm, (12, 2), 98.0)
    assert pos.entry_price == 98.0
    st = S.StateStore(tmp_path / "s.json")
    st.portfolio = ps
    st.save()
    yeni = S.StateStore(st.path).load_or_init(1.0)
    pm2 = PositionManager(yeni, SlippageModel(stock_slippage_pct=0.0))
    pm2.rehydrate_trackers()
    pm2.temettuler = pm.temettuler
    _bar(pm2, (12, 3), 98.0)
    assert yeni.open_positions[0].entry_price == 98.0


def test_201_ex_gun_oncesi_bar_ve_ex_gunu_giris_hak_etmez():
    ps, pm, _ = _kur(stop=95.0)
    kapanan = _bar(pm, (11, 30), 94.0)              # telafide ex-gününden önce stoplandı
    assert kapanan[0].realized_pnl == pytest.approx(-60.0)
    _, pm, pos = _kur(gun=datetime(2026, 12, 1, 9, 40))
    _bar(pm, (12, 2), 100.0)
    assert pos.entry_price == 100.0


def test_201_tracker_tepesi_kayar_mesafe_kaymaz():
    _, pm, pos = _kur()
    pos.izleyen_mesafe = 10.0
    tr = pm._trackers[pm._key(pos)]
    tr.update_with_bar(110.0, 99.0, 108.0)
    temettu.vadesi_gelenler(pos, tr, EX, [(EX, 2.0)])
    assert (tr.high_water, tr.low_water, tr.initial_stop, pos.izleyen_mesafe) == (108.0, 97.0, 88.0, 10.0)


@pytest.mark.parametrize("tutar", [0.0, -1.0, float("nan"), 95.0, None, True])
def test_201_bozuk_tutar_uygulanmaz(tutar):
    _, pm, pos = _kur()
    assert temettu.temettu_uygula(pos, None, EX, tutar) is None
    assert (pos.entry_price, pos.stop) == (100.0, 90.0)


def test_201_oran_bolunme_tabanina_cekilir_ve_ayni_gun_toplanir(monkeypatch):
    kayit = [SimpleNamespace(symbol="LMT", ex_date=EX, rate=2.0), SimpleNamespace(symbol="LMT", ex_date=EX, rate=1.0),
             SimpleNamespace(symbol="LMT", ex_date=date(2026, 12, 15), rate=0.5)]
    istemci = SimpleNamespace(get_corporate_actions=lambda r: SimpleNamespace(data={"cash_dividends": kayit}))
    monkeypatch.setattr(bolunme, "_alpaca_istemci", lambda: istemci)
    bol = {"LMT": [(date(2026, 12, 10), 2.0), (date(2027, 1, 5), 10.0)]}     # ikincisi henüz olmadı
    out = temettu.temettuler_toplu(["lmt"], date(2026, 12, 20), bol)
    assert out == {"LMT": [(EX, 1.5), (date(2026, 12, 15), 0.5)]}


def test_201_okunamayan_sembol_onceki_bilgiyi_silmez(monkeypatch):
    monkeypatch.setattr(temettu, "_alpaca", lambda *a: None)
    monkeypatch.setattr(temettu, "_yfinance", lambda s: None)
    pm = SimpleNamespace(temettuler={"LMT": [(EX, 2.0)]})
    M._temettu_yenile(pm, ["LMT"], {})
    assert pm.temettuler == {"LMT": [(EX, 2.0)]} and temettu._ONBELLEK == {}


def test_201_canli_denetim_temettuyu_baglar(monkeypatch):
    _, pm, pos = _kur()
    pm.temettuler = {}
    monkeypatch.setitem(M._BOLUNME, "t", float("-inf"))
    monkeypatch.setattr(bolunme, "bolunmeler_toplu", lambda s, b: {"LMT": []})
    monkeypatch.setattr(temettu, "temettuler_toplu", lambda s, b, bol: {"LMT": [(EX, 2.0)]})
    M._bolunme_kontrol(pm)
    df = pd.DataFrame({"open": 98.0, "high": 98.0, "low": 98.0, "close": 98.0, "volume": 1.0},
                      index=pd.date_range("2026-12-01 14:30", periods=3, freq="1min"))
    pm.update_all_with_1m_bars(SimpleNamespace(get_bars=lambda *a, **k: df), datetime(2026, 12, 1, 9, 34),
                               prefetched={"LMT": df})
    assert pos.entry_price == 98.0


# ------------------------------------------------------------------ BULGU-201-2
def _durum(yol, **ek):
    pos = dict(symbol="AAPL", asset_type="stock", side="LONG", quantity=5, entry_price=100.0,
               entry_time="2026-12-01T10:00:00", stop=90.0)
    yol.write_text(json.dumps({"portfolio": {"equity": 20000.0, "ath_equity": 25000.0, "cash_balance": 20000.0,
                                             "open_positions": [pos], **ek}}), encoding="utf-8")


def test_201_okuma_hatasi_portfoyu_silmez(tmp_path, monkeypatch):
    yol = tmp_path / "state.json"
    _durum(yol)
    ozgun, gercek, sayac = yol.read_bytes(), Path.read_bytes, {"n": 0}

    def _hatali(self):
        sayac["n"] += 1
        if sayac["n"] <= sinir:
            raise OSError(22, "Invalid argument")
        return gercek(self)
    monkeypatch.setattr(Path, "read_bytes", _hatali)
    sinir = 2                                       # geçici kilit: yeniden deneme kurtarır
    st = S.StateStore(yol)
    assert st.load_or_init(1e6).equity == 20000.0 and st.karantina is None
    sayac["n"], sinir = 0, 99                       # kalıcı hata: yükselir, dosya aynen kalır
    st = S.StateStore(yol)
    with pytest.raises(OSError):
        st.load_or_init(1e6)
    st.save()
    assert gercek(yol) == ozgun


@pytest.mark.parametrize("bozucu", [
    lambda y: y.write_bytes(b'{"portfolio": {"equity": 20000.0, "open_pos'),
    lambda y: _durum(y, ath_equity=None),
    lambda y: _durum(y, open_positions=[{"symbol": "X", "quantity": 0}]),
])
def test_201_bozuk_icerik_birebir_saklanir(tmp_path, bozucu):
    yol = tmp_path / "state.json"
    bozucu(yol)
    ozgun = yol.read_bytes()
    st = S.StateStore(yol)
    st.load_or_init(1e6)
    S.StateStore(yol).load_or_init(1e6)             # pano yoklaması ikinci kopya üretmez
    st.save()
    yedek = list(tmp_path.glob("state.json.bozuk-*"))
    assert yedek == [st.karantina] and yedek[0].read_bytes() == ozgun and st.karantina_neden


def test_201_saglam_ve_yeni_dosyada_karantina_yok(tmp_path):
    st = S.StateStore(tmp_path / "state.json")
    assert st.load_or_init(5000.0).equity == 5000.0 and st.karantina is None
    _durum(st.path)
    assert st.load_or_init(5000.0).ath_equity == 25000.0 and st.karantina is None
    assert list(tmp_path.glob("*bozuk*")) == []


# ------------------------------------------------------------------ BULGU-201-3
@pytest.mark.parametrize("bolen, taraf, beklenen", [
    (8.0, "+", 1.0), (8.0, "-", -1.0), (0.1, "+", 1.0), (1.25, "+", 1.0), (1.0, "+", 1.0)])
def test_201_tahmin_cozumu_bolunme_tabaninda(tmp_path, monkeypatch, bolen, taraf, beklenen):
    """Kayıt 640 $ tabanında; çözüm anında barlar `bolen` ile düzeltilmiş. Gerçek hareket her durumda +%1."""
    from nihai.execution import prediction_tracker as T
    yol = tmp_path / "predictions_log.csv"
    monkeypatch.setattr(T, "PRED_LOG", yol)
    satir = dict.fromkeys(T.FIELDS, "") | {"symbol": "SNDK", "interval": "1m", "bar_ts": "2026-11-19T20:00:00",
                                           "horizon_bars": "5", "price": "640.0", "bar_close": "640.0", "direction": taraf}
    pd.DataFrame([satir])[T.FIELDS].to_csv(yol, index=False)
    kapanis = [640.0] * 5 + [646.4] * 5
    df = pd.DataFrame({"close": [k / bolen for k in kapanis]}, index=pd.date_range("2026-11-19 20:00", periods=10, freq="1min"))
    T.resolve(SimpleNamespace(name="sahte", get_bars=lambda *a, **k: df))
    r = pd.read_csv(yol).iloc[0]
    assert r["fwd_ret_pct"] == pytest.approx(beklenen, abs=1e-3) and r["fwd_price"] == pytest.approx(646.4, abs=1e-3)


def test_201_kaynak_farki_bolunme_sayilmaz():
    from nihai.execution import prediction_tracker as T
    df = pd.DataFrame({"close": [103.0]}, index=pd.DatetimeIndex(["2026-11-19 20:00"]))
    assert T._bolunme_tabani(df, T._pos_map(df), {"bar_ts": "2026-11-19T20:00:00", "bar_close": "100"}) == 1.0
