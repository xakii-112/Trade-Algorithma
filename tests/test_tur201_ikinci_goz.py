"""Tur-201 — Antigravity'nin ikinci göz iddialarından yeniden üretilip düzeltilenler (BULGU-201-4..10)."""
from __future__ import annotations

import json
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from nihai.ai import risk_geritest as rg
from nihai.execution import state as st_mod
from nihai.risk import temettu
from nihai.risk.position_manager import PositionManager, PositionTracker, gunluk_telafi_sonu
from nihai.risk.risk_manager import PortfolioState, VirtualPosition


def _poz(**k) -> VirtualPosition:
    return VirtualPosition(**({"symbol": "AAPL", "asset_type": "stock", "side": "LONG", "quantity": 100, "entry_price": 100.0,
                               "stop": 95.0, "target": 105.0, "last_mark": 100.0,
                               "entry_time": datetime(2026, 6, 1, 10, 0)} | k))


def _pf(*poz) -> PortfolioState:
    return PortfolioState(100_000.0, 100_000.0, 100_000.0, open_positions=list(poz))


@pytest.mark.parametrize("yon", ["LONG", "SHORT"])
def test_201_bar_gorulmeden_mae_mfe_sifir(yon):
    t = PositionTracker(pos=_poz(side=yon), signal_reasons=[], sizing={})
    assert (t.mae_pct, t.mfe_pct) == (0.0, 0.0)
    t.update_with_bar(102.0, 99.0, 101.0)
    assert {round(t.mae_pct, 6), round(t.mfe_pct, 6)} == ({-1.0, 2.0} if yon == "LONG" else {-2.0, 1.0})


def test_201_yeniden_baslatmada_opsiyon_riski_primin_tamami():
    ops = _poz(asset_type="option", quantity=2, entry_price=4.0, stop=2.0, ilk_stop=2.0, last_mark=4.0, option_type="c",
               strike=200.0, expiry="2026-07-17")
    pm = PositionManager(_pf(ops, _poz(symbol="MSFT", ilk_stop=95.0)))
    pm.rehydrate_trackers()
    assert [t.sizing["risk_dollars"] for t in pm._trackers.values()] == [800.0, 500.0]


@pytest.mark.parametrize("ilk, beklenen", [
    (datetime(2026, 6, 2, 9, 30), date(2026, 6, 1)),      # tam gün 1m → günlük bara indirgenmez
    (datetime(2026, 6, 2, 9, 31), date(2026, 6, 2)),      # kısmi gün → günlük barla
    (datetime(2026, 6, 3, 9, 40), date(2026, 6, 2))])     # bugün: günlük bar oluşmadı
def test_201_telafi_son_gunluk_gun(ilk, beklenen):
    assert gunluk_telafi_sonu(ilk, date(2026, 6, 3)) == beklenen


def test_201_telafi_tam_1m_gunde_hedef_stoptan_once():
    def dk(gun, fiyatlar):
        ix = pd.date_range(f"{gun} 09:30", periods=len(fiyatlar), freq="1min", tz="America/New_York")
        f = np.asarray(fiyatlar, float)
        return pd.DataFrame({"open": f, "high": f + .1, "low": f - .1, "close": f, "volume": 1e5},
                            index=ix.tz_convert("UTC").tz_localize(None))
    dun = [101.0] * 30 + [106.0] + [101.0] * 239 + [94.0] + [94.0] * 119       # 10:00 hedef, 14:00 stop
    df = pd.concat([dk("2026-06-02", dun), dk("2026-06-03", [94.0] * 5)])
    gunluk = pd.DataFrame({"open": [100.0], "high": [106.1], "low": [93.9], "close": [94.0], "volume": [1e7]},
                          index=pd.DatetimeIndex(["2026-06-02 04:00"]))

    class S:
        name = "sahte"

        def get_bars(self, sym, interval="1m", lookback_bars=5, **k):
            return gunluk if interval == "1d" else df

    pos = _poz(son_bar_ts="2026-06-01T15:59:00")
    pm = PositionManager(_pf(pos))
    pm.rehydrate_trackers()
    et = df.index.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
    ev = pm._telafi(pos, next(iter(pm._trackers.values())), df, et, datetime(2026, 6, 1, 15, 59),
                    datetime(2026, 6, 3, 9, 35), S())
    assert ev is not None and "TARGET" in ev.exit_trigger and ev.exit_time.date() == date(2026, 6, 2)


@pytest.mark.parametrize("beta", [float("nan"), float("inf"), True])
def test_201_bozuk_beta_olculmemis_sayilir(beta):
    e = _pf(_poz(beta=beta)).beta_exposure()
    assert (e["measured"], e["unmeasured"], e["net_beta_dollars"], e["net_notional"]) == (0, 1, 0.0, 10_000.0)


def test_201_reddedilen_temettu_sonraki_gecerliyi_engellemez():
    p = _poz()
    assert temettu.temettu_uygula(p, None, date(2026, 6, 15), 150.0) is None and p.temettu_uygulanan == ""
    assert temettu.temettu_uygula(p, None, date(2026, 6, 15), 1.5)["nakit"] == 150.0
    assert (p.entry_price, p.stop) == (98.5, 93.5)


def test_201_olculmemis_sinyal_fiyati_sifira_cevrilmez():
    d = json.loads(json.dumps(st_mod._serialize(_poz(entry_decision_price=99.5))))
    p = st_mod._deserialize_position(d)
    assert p.entry_signal_price is None and p.entry_decision_price == 99.5


def test_201_cooldown_dilimsiz_damga_et(tmp_path):
    s, et = st_mod.StateStore(tmp_path / "s.json"), ZoneInfo("America/New_York")
    s.set_cooldown("A", datetime(2026, 6, 10, 10, 0, tzinfo=et))
    assert s.cooldown_active("A", datetime(2026, 6, 10, 10, 30)) and not s.cooldown_active("A", datetime(2026, 6, 10, 14, 30))
    s.set_cooldown("A", datetime(2026, 6, 10, 10, 0))
    assert s.cooldown_active("A", datetime(2026, 6, 10, 10, 30, tzinfo=et))


def test_201_christoffersen_bosluk_komsu_sayilmaz():
    k = rg.christoffersen(np.array([1, np.nan, 1, 0, 0.0]), 0.05)
    assert (k["n00"], k["n01"], k["n10"], k["n11"]) == (1, 0, 1, 0)
    assert rg.christoffersen(np.array([1, np.nan, 1, np.nan, 0.0]), 0.05) is None


def test_201_dq_bosluk_gecikmeyi_kaydirmaz():
    rng = np.random.default_rng(7)
    r, v = rng.standard_normal(400), np.full(400, 1.645)
    tam = rg.dq_testi(r, v, 0.05)
    v2 = v.copy()
    v2[200:210] = np.nan
    bos = rg.dq_testi(r, v2, 0.05)
    L = rg.DQ_GECIKME
    assert tam["n"] == 400 - L and bos["n"] == 400 - L - 10 - L        # 10 eksik gün + onları gecikmede taşıyan L gün
    hit = np.where(np.isfinite(v2), (r < -1.645) - 0.05, np.nan)
    X = np.array([[1, *hit[t - L:t][::-1], v2[t]] for t in range(L, 400) if np.isfinite(hit[t - L:t + 1]).all()])
    y = np.array([hit[t] for t in range(L, 400) if np.isfinite(hit[t - L:t + 1]).all()])
    u = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    assert bos["dq"] == pytest.approx(u @ u / (0.05 * 0.95), rel=1e-9)


def test_201_short_temettuyu_oder():
    p = _poz(side="SHORT", stop=105.0, target=90.0)
    assert temettu.temettu_uygula(p, None, date(2026, 6, 15), 1.5)["nakit"] == -150.0 and p.entry_price == 98.5
