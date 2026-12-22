"""Tur-153 — `trades.csv` fiyat hassasiyeti ve vergi raporunun defter mutabakatı (BULGU-153-1).

Defter `realized_pnl`i yuvarlanmamış dolumdan yazıyor, fiyatları 4 ondalığa yuvarlıyordu; vergi raporu (Form 8949) K/Z'yi
fiyat × adetten yeniden kurduğu için canlı defterde 583 satırda saptı (en büyük 1,46 $, toplam 2,99 $).
"""
from __future__ import annotations

import csv
from datetime import datetime
from types import SimpleNamespace

import pytest


def _tr(entry: float, exit_: float, qty: int, pnl: float):
    import nihai.signals.signal_engine as SE
    return SE.TradeRecord(asset_label="AES", strategy="S", entry_time=datetime(2026, 11, 2, 10),
                          entry_price=entry, entry_greeks=None, entry_iv=None, entry_iv_rank=None, dte_at_entry=None,
                          contracts_or_shares=qty, risk_dollars=1000.0, planned_rr=3.0, entry_reasons=[],
                          exit_time=datetime(2026, 11, 3, 15), exit_price=exit_, exit_trigger="STOP", realized_pnl=pnl)


def _pos(side="SHORT"):
    return SimpleNamespace(symbol="AES", asset_type="stock", side=side, sector="UTIL", tier="odak")


def test_153_1_yazici_8_ondalik_ve_yeniden_kurma(monkeypatch, tmp_path):
    import nihai.signals.signal_engine as SE
    yol = tmp_path / "trades.csv"
    monkeypatch.setattr(SE, "TRADES_CSV", yol)
    giris, cikis, adet = 14.810023, 14.834781, 72734            # yuvarlanmamış dolumlar (kayma dahil)
    pnl = (giris - cikis) * adet                                 # SHORT
    SE.log_trade_csv(_tr(giris, cikis, adet, pnl), _pos())
    r = next(csv.DictReader(yol.open(encoding="utf-8", newline="")))
    assert r["entry_price"] == f"{giris:.8f}" and r["exit_price"] == f"{cikis:.8f}"
    yeniden = (float(r["entry_price"]) - float(r["exit_price"])) * adet
    assert abs(yeniden - float(r["realized_pnl"])) < 0.01          # eskiden (4 ondalık) 1,4 $ sapardı
    eski = (round(giris, 4) - round(cikis, 4)) * adet
    assert abs(eski - pnl) > 1.0                                    # kurgu eski kusuru gerçekten üretiyor


def test_153_1_vergi_raporu_mutabakati(tmp_path):
    from nihai import tax_report as T
    yol = tmp_path / "trades.csv"
    with yol.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["exit_time", "symbol", "asset_type", "side", "entry_time", "entry_price",
                                          "exit_price", "quantity", "realized_pnl"])
        w.writeheader()
        # 4 ondalıklı eski satır: 8949 −1803,80 ↔ defter −1805,26
        w.writerow({"exit_time": "2026-11-03T15:00:00", "symbol": "AES", "asset_type": "stock", "side": "SHORT",
                    "entry_time": "2026-11-02T10:00:00", "entry_price": "14.8100", "exit_price": "14.8348",
                    "quantity": 72734, "realized_pnl": "-1805.26"})
        w.writerow({"exit_time": "2026-11-05T15:00:00", "symbol": "XYZ", "asset_type": "stock", "side": "LONG",
                    "entry_time": "2026-11-04T10:00:00", "entry_price": "10.00000000", "exit_price": "11.00000000",
                    "quantity": 10, "realized_pnl": "10.00"})
    for lot in ("position", "fifo", "hifo"):
        m = T.build(yol, lot_method=lot)["defter_mutabakati"]
        assert m == {"defter_realized_pnl": -1795.26, "rapor_toplami": pytest.approx(-1793.80, abs=0.011),
                     "fark": pytest.approx(1.46, abs=0.011), "kapsam": "tum_defter"}


def test_153_1_realized_kolonu_yoksa_mutabakat_yok(tmp_path):
    from nihai import tax_report as T
    yol = tmp_path / "trades.csv"
    yol.write_text("exit_time,symbol,asset_type,side,entry_time,entry_price,exit_price,quantity\n"
                   "2026-11-05T15:00:00,XYZ,stock,LONG,2026-11-04T10:00:00,10,11,10\n", encoding="utf-8")
    assert T.build(yol)["defter_mutabakati"] is None


def test_153_1_cli_farki_basar(tmp_path, monkeypatch, capsys):
    import sys

    from nihai import tax_report as T
    yol = tmp_path / "trades.csv"
    yol.write_text("exit_time,symbol,asset_type,side,entry_time,entry_price,exit_price,quantity,realized_pnl\n"
                   "2026-11-03T15:00:00,AES,stock,SHORT,2026-11-02T10:00:00,14.8100,14.8348,72734,-1805.26\n",
                   encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["tax_report", "--trades", str(yol), "--out", str(tmp_path / "o.csv")])
    T._cli()
    assert "Defter mutabakatı  : rapor − realized_pnl = +1.46 $" in capsys.readouterr().out
