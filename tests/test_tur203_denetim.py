"""Tur-203 — çok ajanlı denetimin doğrulanan bulguları."""
from __future__ import annotations

import json
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest


# ------------------------------------------------------------------ 203-1/2/5 gösterge paneli
def _trend_sonra_duz(duz: int) -> pd.DataFrame:
    c = np.r_[100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0.002, 0.004, 200))), np.zeros(duz)]
    c[200:] = c[199]
    h, lo = c * 1.002, c * 0.998
    h[200:], lo[200:] = c[200:], c[200:]
    v = np.r_[np.full(200, 1e5), np.zeros(duz)]
    return pd.DataFrame({"open": c, "high": h, "low": lo, "close": c, "volume": v},
                        index=pd.date_range("2026-01-05 14:30", periods=len(c), freq="min"))


def test_203_1_son_barda_tanimsiz_gosterge_oy_vermez():
    from nihai.signals.indicators import indicator_panel
    p = indicator_panel(_trend_sonra_duz(60))
    s = {r["name"]: r for r in p["rows"]}
    wr = next(r for a, r in s.items() if a.startswith("Williams"))
    assert wr["value"] is None and wr["signal"] == 0
    assert all(r["signal"] == 0 for r in p["rows"] if r["value"] is None)
    assert "GÜÇLÜ" not in p["consensus"]


def test_203_1_kapanisi_nan_son_bar_paneli_bosaltmaz():
    from nihai.signals.indicators import indicator_panel
    d = _trend_sonra_duz(0)
    e = d.copy()
    e.iloc[-1, e.columns.get_loc("close")] = np.nan
    assert indicator_panel(e)["rows"] == indicator_panel(d.iloc[:-1])["rows"]


@pytest.mark.parametrize("dk", [1, 5, 60, None])
def test_203_2_yillik_oynaklik_bar_araligindan_bagimsiz(dk):
    from nihai.signals.indicators_ext import historical_volatility
    if dk is None:
        ix, k = pd.bdate_range("2024-01-02", periods=500), 252.0
    else:
        ix, k = pd.DatetimeIndex([g + pd.Timedelta(minutes=570 + i) for g in pd.bdate_range("2026-01-05", periods=60)
                                  for i in range(0, 390, dk)]), 252 * 390 / dk
    r = np.random.default_rng(0).normal(0, 0.20 / np.sqrt(k), len(ix))
    hv = historical_volatility(pd.Series(100 * np.exp(np.cumsum(r)), index=ix)).mean()
    assert 17 < hv < 22


def test_203_5_obv_egimi_on_barlik():
    from nihai.signals.indicators import indicator_panel, obv
    d = _trend_sonra_duz(0)
    v = next(r["value"] for r in indicator_panel(d)["rows"] if r["name"].startswith("OBV eğimi"))
    o = obv(d)
    assert v == pytest.approx(o.iloc[-1] - o.iloc[-11])


# ------------------------------------------------------------------ 203-3 izleme listesi
def test_203_3_olculmeyen_sembol_eski_skoru_tasimaz(tmp_path, monkeypatch):
    from nihai.execution import watchlist as wl
    yol = next(a for a in ("WATCHLIST_PATH", "WATCHLIST_FILE", "_PATH", "PATH") if hasattr(wl, a))
    monkeypatch.setattr(wl, yol, tmp_path / "w.json")
    wl.replace(["AAA"], meta_by_sym={"AAA": {"score": 9.0, "metric": "expectancy", "risk_mult": 0.5}})
    ilk = json.loads((tmp_path / "w.json").read_text(encoding="utf-8"))["meta"]["AAA"]["added"]
    wl.replace(["BBB", "AAA"], meta_by_sym={"BBB": {"score": 3.0, "metric": "expectancy", "risk_mult": 1.0}})
    m = json.loads((tmp_path / "w.json").read_text(encoding="utf-8"))["meta"]["AAA"]
    assert (m["score"], m["metric"], m["risk_mult"], m["added"]) == (None, None, 1.0, ilk)
    wl.replace(["BBB"])                                          # taramasız yenileme skoru korur
    assert json.loads((tmp_path / "w.json").read_text(encoding="utf-8"))["meta"]["BBB"]["score"] == 3.0


# ------------------------------------------------------------------ 203-4 IV rank penceresi
def test_203_4_iv_rank_penceresi_takvim_yili(tmp_path, monkeypatch):
    from nihai.data import iv_history as ih
    from nihai.data.market_calendar import now_et_naive
    bugun = now_et_naive().date()
    gun = [bugun - timedelta(days=i) for i in range(0, 1500, 3)]
    iv = [0.9 if (bugun - g).days > 400 else 0.2 + 0.1 * ((bugun - g).days % 2) for g in gun]
    p = tmp_path / "X.csv"
    pd.DataFrame({"date": [g.isoformat() for g in gun], "iv": iv}).to_csv(p, index=False)
    monkeypatch.setattr(ih, "_path", lambda s: p)
    r = ih.get_iv_rank("X", 0.30)
    assert r.measured and r.iv_rank == pytest.approx(100.0)          # eskiden 0,9'luk eski uç yüzünden ~14
