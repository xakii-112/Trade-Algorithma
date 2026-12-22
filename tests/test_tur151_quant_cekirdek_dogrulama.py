"""Tur-151 — canlı quant çekirdeğinin bağımsız doğrulaması + günlük bar korumasının üst sınırı.

BULGU-151-1 `quant.gunluk_mu` yalnız gün-içi barı reddediyordu; haftalık/aylık bar "günlük" geçiyor ve ufuklar GÜN cinsinden
olduğu için 252 "gün" 252 hafta oluyordu (sessizce başka strateji). Üst sınır 4 gün.
Ayrıca (bulgu yok, regresyon kilidi): EWMA σ ve çok ufuklu TSMOM skoru elle yazılmış RiskMetrics/MOP tanımıyla birebir;
`RiskManager.size_stock` rastgele girdide risk bütçesi + Reg T + net yönsel + brüt risk tavanlarını aşmıyor.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nihai.signals import quant as Q


# --------------------------------------------------------------------------- BULGU-151-1
def test_151_1_gunluk_mu_ust_sinir():
    from nihai.data.market_calendar import NYSE
    seans = pd.DatetimeIndex(NYSE.sessions_in_range("2025-11-20", "2026-01-15"))
    seans = seans.tz_localize(None) if seans.tz is not None else seans
    assert Q.gunluk_mu(seans)                                              # bayramlı gerçek seans takvimi
    assert Q.gunluk_mu(pd.bdate_range("2024-01-01", periods=30))
    assert Q.gunluk_mu(pd.date_range("2024-01-01", periods=30, freq="2B"))  # seyrek işlem gören hisse
    assert not Q.gunluk_mu(pd.date_range("2020-01-03", periods=30, freq="W-FRI"))
    assert not Q.gunluk_mu(pd.date_range("2020-01-31", periods=30, freq="ME"))
    assert not Q.gunluk_mu(pd.date_range("2024-01-01", periods=30, freq="h"))
    assert isinstance(Q.gunluk_mu(pd.bdate_range("2024-01-01", periods=30)), bool)


def test_151_1_haftalik_barda_quant_karari_yok():
    from nihai.signals.strategy import SignalAction, detect_quant_trend
    rng = np.random.default_rng(1)
    n = 300
    c = 100 * np.exp(np.cumsum(rng.normal(0.002, 0.03, n)))
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6},
                      index=pd.date_range("2015-01-02", periods=n, freq="W-FRI"))
    aksiyon, gerekce = detect_quant_trend(df)
    assert aksiyon == SignalAction.WAIT and gerekce == ["QUANT_GUNLUK_BAR_GEREKLI"]
    from nihai.signals import quant_portfoy as QP
    p = QP.plan({"AAA": df})
    assert p["hazir"] is False and p["neden"] == "GUNLUK_BAR_GEREKLI"


# --------------------------------------------------------------------------- regresyon kilitleri (bulgu yok)
def test_151_ewma_ve_tsmom_bagimsiz_tanim():
    rng = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 600)))
    skor, sigma = Q.seriler(c)
    lr = np.diff(np.log(c))
    v = lr[0] ** 2
    ref = [np.nan, np.sqrt(v)]
    for r in lr[1:]:
        v = Q.EWMA_LAMBDA * v + (1 - Q.EWMA_LAMBDA) * r * r
        ref.append(np.sqrt(v))
    assert np.nanmax(np.abs(sigma - np.array(ref))) < 1e-12
    lc = np.log(c)
    for t in (300, 450, 599):
        assert skor[t] == pytest.approx(np.mean([np.sign(lc[t] - lc[t - h]) for h in Q.UFUKLAR]))
    assert np.all(np.isnan(skor[:max(Q.UFUKLAR)]))


def test_151_boyutlama_degismezleri():
    from nihai.config import CONFIG
    from nihai.risk.risk_manager import PortfolioState, RiskManager
    rng = np.random.default_rng(5)
    caps, margin = CONFIG.portfolio, CONFIG.regulation.reg_t_initial_margin
    onay = 0
    for i in range(800):
        eq = float(rng.uniform(5e3, 5e6))
        rm = RiskManager(PortfolioState(equity=eq, cash_balance=eq, ath_equity=eq * float(rng.uniform(1.0, 1.3))))
        entry = float(np.exp(rng.uniform(0.0, np.log(2000.0))))
        side = "LONG" if rng.random() < 0.8 else "SHORT"
        d = entry * float(rng.uniform(0.001, 0.3))
        stop = entry - d if side == "LONG" else entry + d
        conf = float(rng.uniform(0, 1.2))
        r = rm.size_stock(entry, stop, "TECH", symbol=f"S{i}", side=side, confidence_multiplier=conf)
        if not r.approved:
            continue
        onay += 1
        sh, rps = r.sizing["shares"], max(abs(entry - stop), 0.01)
        assert isinstance(sh, int) and sh > 0
        assert sh * rps <= eq * r.sizing["risk_pct_used"] * min(max(conf, 0.0), 1.0) + 1e-6
        if margin > 0:
            assert sh * entry * margin <= eq + 1e-6
        assert sh * entry <= eq * caps.max_net_directional_pct + 1e-6
        assert sh * rps <= eq * caps.max_gross_risk_pct + 1e-6
    assert onay > 500
