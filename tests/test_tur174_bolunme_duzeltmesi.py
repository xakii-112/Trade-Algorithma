"""Tur-174 — açık hisse pozisyonlarında bölünme düzeltmesi (BULGU-174-1, Madde 25).

Veri akışı bölünmeye göre düzeltilmişti (Alpaca `adjustment=all` / gün içinde `split`), pozisyon muhasebesi değil: bölünme
gününden itibaren çekilen 1m barlar yeni tabanda, pozisyonun giriş/stop/hedefi eski tabanda kalıyordu → 2:1 bölünmede LONG
stop ilk barda sahte delinir. Canlı doğrulama: SNDK 2026-11-20'de 8:1 bölündü (yfinance `splits`) — o gün açık bir SNDK
pozisyonu olsaydı deftere ≈ −%87,5 sahte zarar düşerdi.
"""
from __future__ import annotations

import inspect
from datetime import date, datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from nihai.risk import bolunme as B
from nihai.risk.position_manager import PositionManager, SlippageModel
from nihai.risk.risk_manager import PortfolioState, VirtualPosition
from nihai.signals.strategy import Signal, SignalAction


def _pmgr_ve_pozisyon(*, side="LONG", entry=200.0, stop=180.0, target=260.0, qty=10, gun=datetime(2026, 11, 18, 10, 0)):
    ps = PortfolioState(equity=100_000, ath_equity=100_000, cash_balance=100_000)
    pmgr = PositionManager(ps, SlippageModel(stock_slippage_pct=0.0, option_slippage_pct=0.0))
    sig = Signal(action=SignalAction.LONG if side == "LONG" else SignalAction.SHORT, symbol="SNDK",
                 price=entry, stop=stop, target=target, rr_ratio=3.0)
    pos = pmgr.open_from_signal(sig, {"shares": qty, "risk_dollars": qty * abs(entry - stop)}, now=gun, asset_type="stock")
    return ps, pmgr, pos


def test_174_iki_bire_bolunme_fiyat_ve_adet():
    ps, pmgr, pos = _pmgr_ve_pozisyon()
    pos.izleyen_mesafe, pos.ilk_stop, pos.en_iyi_fiyat, pos.adv_shares = 20.0, 180.0, 210.0, 1e6
    tr = pmgr._trackers[pmgr._key(pos)]
    tr.update_with_bar(210.0, 195.0, 205.0)
    taban_once = pos.entry_price * pos.quantity
    o = B.bolunme_uygula(pos, tr, date(2026, 11, 20), 2.0)
    assert o == {"symbol": "SNDK", "tarih": "2026-11-20", "oran": 2.0, "adet": (10, 20), "kesir": 0.0}
    assert (pos.entry_price, pos.stop, pos.target, pos.quantity) == pytest.approx((100.0, 90.0, 130.0, 20))
    assert (pos.izleyen_mesafe, pos.ilk_stop, pos.en_iyi_fiyat, pos.adv_shares) == pytest.approx((10.0, 90.0, 105.0, 2e6))
    assert (tr.high_water, tr.low_water, tr.current_price, tr.initial_stop) == pytest.approx((105.0, 97.5, 102.5, 90.0))
    assert pos.entry_price * pos.quantity == pytest.approx(taban_once)            # maliyet tabanı korunur
    assert pos.bolunme_uygulanan == "2026-11-20"
    assert B.bolunme_uygula(pos, tr, date(2026, 11, 20), 2.0) is None              # iki kez uygulanmaz
    assert pos.quantity == 20


def test_174_duzeltilmeyen_pozisyon_sahte_stop_yer_duzeltilen_yemez():
    """Bölünme sonrası yeni tabandaki bar (≈100): düzeltilmeden stop 180 delinir, düzeltilince pozisyon açık kalır."""
    bar = {"SNDK": (101.0, 103.0, 99.0, 102.0)}
    _, pmgr_eski, _ = _pmgr_ve_pozisyon()
    kapanan = pmgr_eski.update_all_with_bars(bar, now=datetime(2026, 11, 20, 10, 0))
    assert len(kapanan) == 1 and kapanan[0].realized_pnl < -900                    # eski davranış: −%50 sahte zarar
    ps, pmgr, pos = _pmgr_ve_pozisyon()
    uyg = B.acik_pozisyon_bolunmeleri(pmgr, date(2026, 11, 20), getir={"SNDK": (date(2026, 11, 20), 2.0)}.get)
    assert [u["symbol"] for u in uyg] == ["SNDK"]
    assert pmgr.update_all_with_bars(bar, now=datetime(2026, 11, 20, 10, 0)) == []
    assert ps.open_positions[0].quantity == 20


@pytest.mark.parametrize("oran, adet, beklenen_adet, kesir, carpan", [
    (0.1, 25, 2, 0.5, 10.0),        # 1:10 ters bölünme
    (1.5, 3, 4, 0.5, 1 / 1.5),      # 3:2, tek adet → kesir
    (8.0, 7, 56, 0.0, 1 / 8.0),     # SNDK 8:1
])
def test_174_ters_ve_kesirli_bolunme(oran, adet, beklenen_adet, kesir, carpan):
    _, pmgr, pos = _pmgr_ve_pozisyon(qty=adet)
    o = B.bolunme_uygula(pos, None, date(2026, 11, 20), oran)
    assert o["adet"] == (adet, beklenen_adet) and o["kesir"] == pytest.approx(kesir)
    assert pos.entry_price == pytest.approx(200.0 * carpan) and pos.stop == pytest.approx(180.0 * carpan)


def test_174_kapsam_ve_tarih_kosullari():
    def _p(sym, gun, tur="stock"):
        return VirtualPosition(symbol=sym, asset_type=tur, side="LONG", quantity=10, entry_price=200.0,
                               entry_time=gun, stop=180.0, target=260.0)
    pozlar = [_p("ONCE", datetime(2026, 11, 19, 15, 0)), _p("AYNIGUN", datetime(2026, 11, 20, 10, 0)),
              _p("GELECEK", date(2026, 11, 10)), _p("OPS", date(2026, 11, 10), "option"), _p("VERIYOK", date(2026, 11, 10))]
    pmgr = SimpleNamespace(portfolio=SimpleNamespace(open_positions=pozlar), _trackers={}, _key=lambda p: id(p))
    veri = {"ONCE": (date(2026, 11, 20), 2.0), "AYNIGUN": (date(2026, 11, 20), 2.0),
            "GELECEK": (date(2026, 11, 25), 2.0), "OPS": (date(2026, 11, 20), 2.0)}
    uyg = B.acik_pozisyon_bolunmeleri(pmgr, date(2026, 11, 20), getir=veri.get)
    assert [u["symbol"] for u in uyg] == ["ONCE"]                    # bölünme günü açılan zaten yeni tabanda
    assert [p.entry_price for p in pozlar] == [100.0, 200.0, 200.0, 200.0, 200.0]
    assert B.bolunme_adaylari(pmgr) == ["AYNIGUN", "GELECEK", "ONCE", "VERIYOK"]
    assert B.bolunme_uygula(pozlar[3], None, date(2026, 11, 20), 2.0) is None     # opsiyon: OCC teslimatı ayrı
    assert pozlar[3].entry_price == 200.0


def test_174_state_kalici_alan():
    from nihai.execution.state import _deserialize_position, _serialize
    p = VirtualPosition(symbol="SNDK", asset_type="stock", side="LONG", quantity=20, entry_price=100.0,
                        entry_time=datetime(2026, 11, 18, 10, 0), bolunme_uygulanan="2026-11-20")
    geri = _deserialize_position(_serialize(p))
    assert geri.bolunme_uygulanan == "2026-11-20"
    eski = _serialize(p)
    eski.pop("bolunme_uygulanan")
    assert _deserialize_position(eski).bolunme_uygulanan == ""        # eski state.json kayıtları


def test_174_son_bolunme_yfinance_okuma(monkeypatch):
    import yfinance as yf
    B._ONBELLEK.clear()
    seri = pd.Series([2.0, 8.0], index=pd.DatetimeIndex(["2019-01-02", "2026-11-20"]).tz_localize("America/New_York"))
    cagri = {"n": 0}

    class _T:
        def __init__(self, sym):
            cagri["n"] += 1
            if sym == "HATA":
                raise RuntimeError("ağ")
            self.splits = seri if sym == "SNDK" else (pd.Series([1.0], index=seri.index[:1]) if sym == "BIR"
                                                    else pd.Series(dtype=float))

    monkeypatch.setattr(yf, "Ticker", _T)
    assert B.son_bolunme("sndk") == (date(2026, 11, 20), 8.0)
    assert B.son_bolunme("SNDK") == (date(2026, 11, 20), 8.0) and cagri["n"] == 1   # önbellek
    assert B.son_bolunme("BIR") is None and B.son_bolunme("YOK") is None             # oran 1 / bölünme yok
    assert B.son_bolunme("HATA") is None and "HATA" not in B._ONBELLEK              # hata önbelleklenmez
    B._ONBELLEK.clear()


def test_174_ana_dongu_bolunmeyi_barlardan_once_uygular(monkeypatch):
    from nihai.execution import main as M
    src = inspect.getsource(M.run_loop)
    assert src.index("_bolunme_kontrol(pmgr)") < src.index("frames = pmgr.fetch_1m_bars(provider, now=now_et_naive())")
    kayit = []
    monkeypatch.setattr(M, "log_decision", lambda k, m: kayit.append((k, m)))
    monkeypatch.setattr(M.telegram_bot, "notify_alert", lambda s, m, **k: kayit.append((s, m)))
    monkeypatch.setattr(M, "now_et_naive", lambda: datetime(2026, 11, 20, 10, 0))
    # Tur-175: ana döngü kaynağı `bolunmeler_toplu` (Alpaca birincil, yfinance yedek) — ağa çıkmasın diye o yamalanır.
    monkeypatch.setattr(B, "bolunmeler_toplu", lambda semboller, bugun: {s: [(date(2026, 11, 20), 8.0)] for s in semboller})
    monkeypatch.setattr("nihai.risk.temettu.temettuler_toplu", lambda *a, **k: {})   # Tur-201: temettü okuması da ağa çıkmasın
    M._BOLUNME["t"] = float("-inf")
    _, pmgr, pos = _pmgr_ve_pozisyon(qty=7)
    try:
        assert [o["symbol"] for o in M._bolunme_kontrol(pmgr)] == ["SNDK"]
        assert kayit[0][0] == "BOLUNME_DUZELTME" and "adet 7→56" in kayit[0][1] and kayit[1][0] == "INFO"
        ikinci = VirtualPosition(symbol="SNDK", asset_type="stock", side="LONG", quantity=3, entry_price=640.0,
                                 entry_time=datetime(2026, 11, 19, 11, 0), stop=600.0, target=700.0)
        pmgr.portfolio.open_positions.append(ikinci)
        assert M._bolunme_kontrol(pmgr) == [] and ikinci.quantity == 3                # denetim kısıtı (600 sn)
        M._BOLUNME["t"] = float("-inf")
        assert [o["adet"] for o in M._bolunme_kontrol(pmgr)] == [(3, 24)]             # süre dolunca yalnız yeni olan
        assert pos.quantity == 56                                                     # ilki iki kez uygulanmaz
    finally:
        M._BOLUNME["t"] = float("-inf")
