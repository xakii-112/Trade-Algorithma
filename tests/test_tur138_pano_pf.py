"""Tur-138 — pano işlem istatistiklerinde profit factor birimi ve kazanç tanımı.

BULGU-138-1: brüt zarar 0 iken PF alanına TOPLAM KÂR (dolar) yazılıyor, kâr da yoksa uydurma 1,0; ön yüz `null`da `.toFixed`
ile çöküp bakiye grafiğini de çizemiyordu.
BULGU-138-2: başabaş işlem panoda kazanç, backtest'te kayıp sayılıyordu (aynı defter iki farklı kazanma oranı).
"""
from __future__ import annotations

from pathlib import Path

from nihai.web import web_dashboard as wd

KOK = Path(__file__).resolve().parents[1]
BAS = ("exit_time,symbol,asset_type,side,strategy,entry_time,entry_price,exit_price,quantity,risk_dollars,"
       "planned_rr,realized_pnl,r_multiple,mae_pct,mfe_pct,exit_trigger,sector,nlv_after\n")


def _satir(t: str, pnl: float, nlv: float) -> str:
    return f"{t},AAA,stock,LONG,S1,2026-01-01T10:00:00,10.0,11.0,100,50.00,2.00,{pnl},1.0,-0.5,1.0,TARGET,TECH,{nlv}\n"


def _istat(tmp_path, monkeypatch, satirlar: list[str]) -> dict:
    (tmp_path / "trades.csv").write_text(BAS + "".join(satirlar), encoding="utf-8")
    monkeypatch.setattr(wd, "DATA_DIR", tmp_path)
    return wd.parse_trade_log()["stats"]


def test_138_1_zararsiz_donemde_pf_tanimsiz_dolar_degil(tmp_path, monkeypatch):
    s = _istat(tmp_path, monkeypatch, [_satir("2026-01-02T10:00:00", 2000.0, 1_002_000),
                                       _satir("2026-01-03T10:00:00", 3000.0, 1_005_000)])
    assert s["profit_factor"] is None                     # eskiden 5000.0 (dolar)
    assert s["wins"] == 2 and s["losses"] == 0


def test_138_1_hic_kar_zarar_yoksa_uydurma_1_yok(tmp_path, monkeypatch):
    s = _istat(tmp_path, monkeypatch, [_satir("2026-01-02T10:00:00", 0.0, 1_000_000)])
    assert s["profit_factor"] is None                     # eskiden 1.0


def test_138_1_olagan_oran_degismez(tmp_path, monkeypatch):
    s = _istat(tmp_path, monkeypatch, [_satir("2026-01-02T10:00:00", 150.0, 1_000_150),
                                       _satir("2026-01-03T10:00:00", -50.0, 1_000_100)])
    assert s["profit_factor"] == 3.0


def test_138_2_basabas_kazanc_sayilmaz_backtestle_ayni(tmp_path, monkeypatch):
    from nihai.execution import backtest as bt
    pnls = [100.0, 0.0, -40.0]
    s = _istat(tmp_path, monkeypatch, [_satir(f"2026-01-0{i + 2}T10:00:00", p, 1_000_000 + i) for i, p in enumerate(pnls)])
    assert (s["wins"], s["losses"]) == (1, 2)
    assert s["win_rate"] == round(100 * sum(p > 0 for p in pnls) / len(pnls), 2)
    assert s["profit_factor"] == round(bt.profit_factor(pnls), 2) == 2.5


def test_138_1_on_yuz_null_pf_ile_cokmez():
    html = (KOK / "nihai/web/web_dashboard.html").read_text(encoding="utf-8")
    blok = html[html.index("const stats = tradesData.stats;"):html.index("// Bakiye grafiğini çiz")]
    assert "stats.profit_factor.toFixed(2);" not in blok.replace("pfVar ? stats.profit_factor.toFixed(2)", "")
    assert "const pfVar = typeof stats.profit_factor === 'number' && isFinite(stats.profit_factor);" in blok
    assert "if (!pfVar) profitFactorText.className" in blok


def test_138_3_gece_hukmu_seans_kumeli_etkin_n_kullanir(monkeypatch, tmp_path):
    """BULGU-138-3: `forward_harness.evaluate` raporun etkin n alanını hükme taşımalı (pano `verdict` ile aynı girdi)."""
    from nihai.execution import prediction_tracker as pt
    from research import forward_harness as fh
    log = tmp_path / "p.csv"
    log.write_text("x\n", encoding="utf-8")
    monkeypatch.setattr(pt, "PRED_LOG", log)
    monkeypatch.setattr(pt, "_read_log_rows", lambda: [])
    monkeypatch.setattr(pt, "coverage", lambda rows=None: {"resolved": 10_000, "total": 10_000, "pending": 0,
                                                            "days_span": 30, "symbols": 30, "first_logged": "",
                                                            "last_logged": ""})
    monkeypatch.setattr(pt, "report", lambda rows=None: {"resolved": 10_000, "hit_rate": 0.54, "hit_rate_excl_ties": 0.54,
                                                          "tie_share": 0.0, "n_etkin_hukum": 300.0, "n_seans_hukum": 20})
    out = fh.evaluate()
    assert out["n_etkin_hukum"] == 300.0
    assert out["verdict"]["label"] == "NO_EDGE" and "etkin n≈300" in out["verdict"]["text"]
