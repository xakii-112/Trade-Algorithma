"""Tur-137 — kardeş çağıranlarda dolum-fiyatı boyutu + seans öncesi günlük bar.

BULGU-137-1: `kapanmis_gunluk` bugün tarihli barı yalnız seans AÇIKKEN atıyordu; seans öncesinde gelen kısmi gün barı
"kapanmış" sayılıp bütün ET günü önbellekte kalabiliyordu.
BULGU-137-2: Tur-136'nın dolum-fiyatı boyutu (BULGU-136-O4) üç kardeş çağıranda eksikti: gölge kasalar (`golge_kasalar`),
canlı opsiyon dalı (`main.py`) ve sentetik opsiyon backtest'i.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nihai.data.market_calendar import kapanmis_gunluk
from nihai.execution import backtest as bt
from nihai.execution import golge_kasalar as G
from nihai.risk import risk_manager as RMm
from nihai.signals.strategy import Signal, SignalAction

KOK = Path(__file__).resolve().parents[1]


def _gunluk(son: str, n: int = 5) -> pd.DataFrame:
    g = pd.date_range(end=son, periods=n, freq="B")
    return pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": np.arange(n, dtype=float), "volume": 1.0},
                        index=g)


# ============================================================ BULGU-137-1
@pytest.mark.parametrize(("an", "son_gun"), [
    (datetime(2026, 9, 30, 4, 0), "2026-09-29"),      # gece / seans öncesi → bugünün barı oluşuyor
    (datetime(2026, 9, 30, 9, 29), "2026-09-29"),     # açılıştan bir dakika önce
    (datetime(2026, 9, 30, 11, 0), "2026-09-29"),     # seans içi (eski kural, bit-denk)
    (datetime(2026, 9, 30, 16, 0), "2026-09-30"),     # kapanış anı → kapanmış
    (datetime(2026, 9, 30, 20, 0), "2026-09-30"),     # kapanış sonrası (bit-denk)
])
def test_137_1_bugun_bari_kapanistan_once_olusuyor(an, son_gun):
    assert str(kapanmis_gunluk(_gunluk("2026-09-30"), an).index[-1].date()) == son_gun


def test_137_1_yarim_gun_kapanisi_takvimden():
    df = _gunluk("2026-11-27")                         # Şükran Günü ertesi: 13:00 kapanış
    assert str(kapanmis_gunluk(df, datetime(2026, 11, 27, 12, 30)).index[-1].date()) == "2026-11-26"
    assert str(kapanmis_gunluk(df, datetime(2026, 11, 27, 13, 5)).index[-1].date()) == "2026-11-27"


def test_137_1_bugun_bari_yoksa_ve_seans_gunu_degilse_dokunmaz():
    dun = _gunluk("2026-09-29")
    assert len(kapanmis_gunluk(dun, datetime(2026, 9, 30, 8, 0))) == len(dun)
    cmt = _gunluk("2026-10-02")
    cmt.index = cmt.index[:-1].append(pd.DatetimeIndex(["2026-10-03"]))   # (bozuk) cumartesi tarihli bar
    assert len(kapanmis_gunluk(cmt, datetime(2026, 10, 3, 8, 0))) == len(cmt)


# ============================================================ BULGU-137-2 — gölge kasalar
SEMBOL = "AAA"


def _barlar(n: int, fiyat: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range("2026-09-28 14:00", periods=n, freq="1min")
    return pd.DataFrame({"open": fiyat, "high": fiyat + 0.1, "low": fiyat - 0.1, "close": fiyat, "volume": 1000.0},
                        index=idx)


def test_137_2_golge_kasa_boyutu_dolum_fiyatiyla(monkeypatch, tmp_path):
    df = _barlar(6)
    df.iloc[3, df.columns.get_loc("open")] = 100.2
    df.iloc[3, df.columns.get_loc("high")] = 100.3

    def aday(symbol, d, shared=None):
        if d.index[-1] != df.index[2]:
            return None
        f = float(d["close"].iloc[-1])
        return Signal(SignalAction.LONG, SEMBOL, f, f - 1.0, f + 3.0, reasons=["t"], metadata={"strategy": "EventBreakout"})

    monkeypatch.setattr(G, "aday", aday)
    monkeypatch.setattr(G, "olc", lambda symbol, d, sig, shared=None, *, conf_bar=None: G.Olcum())
    girisler: list[float] = []
    asil = RMm.RiskManager.size_stock

    def casus(self, entry, stop, *a, **k):
        girisler.append(entry)
        return asil(self, entry, stop, *a, **k)
    monkeypatch.setattr(RMm.RiskManager, "size_stock", casus)
    m = G.Motor(kok=tmp_path, bakiye=1_000_000.0)
    for i in range(len(df)):
        m.bar_isle(SEMBOL, df.iloc[: i + 1], simdi=(df.index[i] + pd.Timedelta(seconds=61)).to_pydatetime())
    beklenen = next(iter(m.kasalar.values())).pm.slip.apply_entry(100.2, "LONG", "stock")
    assert girisler and all(e == pytest.approx(beklenen, abs=1e-12) for e in girisler)
    acik = [p for k in m.kasalar.values() for p in k.portfoy.open_positions]
    assert acik and all(p.entry_price == pytest.approx(beklenen) for p in acik)   # boyutlanan fiyat = dolum
    tavan = int(1_000_000.0 * G.poz_payi() // beklenen)                      # pozisyon payı tavanı DOLUMLA
    assert all(p.quantity <= tavan for p in acik) and any(p.quantity == tavan for p in acik)
    for k in m.kasalar.values():
        for p in k.portfoy.open_positions:
            iz = k.pm._trackers[k.pm._key(p)]
            assert iz.sizing["risk_dollars"] == pytest.approx(p.quantity * abs(beklenen - 99.0))


# ============================================================ BULGU-137-2 — sentetik opsiyon backtest'i
def test_137_2_sentetik_opsiyon_boyutu_kaymali_primle(monkeypatch):
    rng = np.random.default_rng(3)
    idx = pd.date_range("2022-01-03", periods=400, freq="B")
    c = 100 * np.exp(np.cumsum(rng.normal(0.0008, 0.015, 400)))
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)
    primler: list[float] = []
    asil = RMm.RiskManager.size_long_option

    def casus(self, premium, greeks, *a, **k):
        primler.append(premium)
        return asil(self, premium, greeks, *a, **k)
    monkeypatch.setattr(RMm.RiskManager, "size_long_option", casus)
    import vollib.black_scholes as vbs
    monkeypatch.setattr(vbs, "black_scholes", lambda *a, **k: 2.0)      # sabit prim → giriş primi 2,0
    bt.backtest_option_synth("SYN", "1d", df=df, strategy_mode="event_breakout", initial_equity=100_000.0)
    kayma = bt.CONFIG.backtest.option_slippage_pct
    assert primler and all(p == pytest.approx(2.0 * (1 + kayma)) for p in primler)


# ============================================================ BULGU-137-2 — canlı opsiyon dalı (main.py)
def test_137_2_canli_opsiyon_dali_dolumla_boyutlar(monkeypatch):
    """Tur-198 (K3/K1): dal `main._opsiyon_bacagi`ya taşındı; metin (girinti dahil) yerine DAVRANIŞ: boyut ve good-faith
    mid'le değil, `apply_entry(mid, "LONG", "option")` dolumuyla sorulur."""
    from types import SimpleNamespace as NS

    import nihai.execution.main as M
    from nihai.signals.strategy import Signal, SignalAction
    pick = NS(mid=2.0, greeks=NS(delta=0.5), label="SYN C", option_type="call", strike=100.0, expiry="2026-09-18",
              iv=0.3, dte=30, open_interest=10, reasons=[])
    monkeypatch.setattr(M, "select_option_contract", lambda s, a, p: (pick, []))
    for ad in ("log_block", "log_decision", "log_signal"):
        monkeypatch.setattr(M, ad, lambda *a, **k: None)
    monkeypatch.setattr(M.telegram_bot, "notify_signal", lambda *a, **k: None)
    monkeypatch.setattr(M, "get_sector", lambda s: "Tech")
    dolum_cagrisi, boyut_girdisi, gf_girdisi = [], [], []
    pmgr = NS(slip=NS(apply_entry=lambda px, side, kind: (dolum_cagrisi.append((px, side, kind)), px * 1.05)[1]),
              open_from_signal=lambda *a, **k: None)
    risk = NS(size_long_option=lambda px, *a, **k: (boyut_girdisi.append(px),
                                                    NS(approved=True, reason="", sizing={"contracts": 3}))[1])
    st = NS(good_faith_warning=lambda x: (gf_girdisi.append(x), (False, ""))[1])
    sig = Signal(action=SignalAction.LONG, symbol="SYN", price=100.0, stop=95.0, target=110.0, rr_ratio=2.0,
                 quality_score=0.8, reasons=[])
    M._opsiyon_bacagi("SYN", sig, None, pmgr, risk, st, 1.0, None, None, None, False)
    assert dolum_cagrisi == [(2.0, "LONG", "option")]
    assert boyut_girdisi == [pytest.approx(2.1)] and gf_girdisi == [pytest.approx(2.1 * 100.0 * 3)]
