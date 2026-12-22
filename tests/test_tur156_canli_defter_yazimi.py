"""Tur-156 — canlı defter yazımı AÇIKÇA istenir + pin sınırının kardeş açığı.

BULGU-156-1: `PositionManager(record_logs=True)` varsayılandı. pytest kök conftest'i LOG_DIR/DATA_DIR'i geçici dizine
yönlendirdiği için test paketi temizdi (bekçili tam koşu: 0 yazım); ama pytest DIŞINDA `PositionManager(pf)` kuran
her betik (2026-12-04 ve 12-06 Gemini denetim sondaları) canlı trades.csv / trade_log.txt / decision_log'a sahte işlem
yazdı. Ayrıca `DATA_DIR`'i yamalanmış tek başına pano, kilidi geçici dizinde alıp ÜRETİM defterine yazıyordu.
BULGU-156-2: `focused_n=0` iken listenin zaten başındaki sembol pinlenince odak sınırı büyümüyordu (Tur-155 kardeşi).
"""
from __future__ import annotations

import ast
import json
from datetime import datetime
from pathlib import Path

import pytest

from nihai.execution import watchlist as W
from nihai.risk.position_manager import PositionManager, SlippageModel
from nihai.risk.risk_manager import PortfolioState
from nihai.signals import signal_engine as SE
from nihai.signals.strategy import Signal, SignalAction

KOK = Path(__file__).resolve().parents[1]


def _defterleri_yonlendir(monkeypatch, tmp_path):
    monkeypatch.setattr(SE, "TRADES_CSV", tmp_path / "trades.csv")
    monkeypatch.setattr(SE, "LOG_DIR", tmp_path)
    monkeypatch.setattr(SE, "_trade_log", lambda: tmp_path / "trade_log.txt")
    monkeypatch.setenv("AUDIT_CHAIN", "off")


def _ac_kapat(pm: PositionManager) -> None:
    sig = Signal(SignalAction.LONG, "AAPL", 100.0, 95.0, 120.0, ["T"], 2.0, 2.0)
    pos = pm.open_from_signal(sig, {"shares": 10, "risk_dollars": 50.0}, now=datetime(2026, 12, 1, 10, 0),
                              asset_type="stock")
    pm.force_close(pos, 94.0, "TEST", datetime(2026, 12, 1, 11, 0))


# ------------------------------------------------------------------ BULGU-156-1: varsayılan yazmaz
def test_156_1_varsayilan_defter_yazmaz(monkeypatch, tmp_path):
    _defterleri_yonlendir(monkeypatch, tmp_path)
    pf = PortfolioState(equity=100_000.0, ath_equity=100_000.0, cash_balance=100_000.0)
    pm = PositionManager(pf, SlippageModel())
    assert pm.record_logs is False
    _ac_kapat(pm)
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_156_1_acik_istekte_uc_deftere_yazar(monkeypatch, tmp_path):
    _defterleri_yonlendir(monkeypatch, tmp_path)
    pf = PortfolioState(equity=100_000.0, ath_equity=100_000.0, cash_balance=100_000.0)
    _ac_kapat(PositionManager(pf, SlippageModel(), record_logs=True))
    adlar = {p.name for p in tmp_path.iterdir()}
    assert {"trades.csv", "trade_log.txt"} <= adlar
    karar = [p for p in tmp_path.iterdir() if p.name.startswith("decision_log_")]
    assert len(karar) == 1
    metin = karar[0].read_text(encoding="utf-8")
    assert "POSITION_OPEN" in metin and "POSITION_CLOSE" in metin


def _cagrilar() -> list[tuple[str, int, ast.Call]]:
    sonuc = []
    for kok in ("nihai", "research", "tools"):
        for yol in sorted((KOK / kok).rglob("*.py")):
            if "archive" in yol.parts:
                continue
            agac = ast.parse(yol.read_text(encoding="utf-8"))
            for dugum in ast.walk(agac):
                if isinstance(dugum, ast.Call):
                    f = dugum.func
                    ad = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
                    if ad == "PositionManager":
                        sonuc.append((str(yol.relative_to(KOK)).replace("\\", "/"), dugum.lineno, dugum))
    return sonuc


def _record_logs(cagri: ast.Call):
    for kw in cagri.keywords:
        if kw.arg == "record_logs":
            return kw.value
    return None


def test_156_1_her_uretim_kurucusu_anahtari_acikca_verir():
    cagrilar = _cagrilar()
    assert len(cagrilar) >= 9                              # main ×2, web, replay, duo, backtest ×2, gölge, quant_cekirdek
    eksik = [f"{y}:{s}" for y, s, c in cagrilar if _record_logs(c) is None]
    assert eksik == [], f"record_logs açıkça verilmeli (varsayılan yazmaz): {eksik}"


def test_156_1_canli_kurucular_true_gecer():
    canli = {(y, s): c for y, s, c in _cagrilar() if y in ("nihai/execution/main.py", "research/duo.py",
                                                            "nihai/execution/replay.py")}
    assert len(canli) == 4
    for (y, s), c in canli.items():
        v = _record_logs(c)
        assert isinstance(v, ast.Constant) and v.value is True, f"{y}:{s}"


def test_156_1_backtest_ve_golge_false_gecer():
    for y, s, c in _cagrilar():
        if y in ("nihai/execution/backtest.py", "nihai/execution/golge_kasalar.py", "research/quant_cekirdek.py"):
            v = _record_logs(c)
            assert isinstance(v, ast.Constant) and v.value is False, f"{y}:{s}"


# ------------------------------------------------------------------ BULGU-156-1: tek başına pano
def test_156_1_pano_yamali_veri_dizininde_uretim_defterine_yazmaz(monkeypatch, tmp_path):
    from nihai.web import web_dashboard as wd
    assert wd._defter_kilitle_ayni_dizinde() is True        # kök conftest: ikisi de aynı geçici dizinde
    monkeypatch.setattr(wd, "DATA_DIR", tmp_path / "baska")
    assert wd._defter_kilitle_ayni_dizinde() is False


def test_156_1_pano_yedek_yolu_ayni_dizinde_yazar_ayrisinca_yazmaz(monkeypatch, tmp_path):
    from nihai.execution import state as st_mod
    from nihai.web import web_dashboard as wd
    monkeypatch.setattr(wd, "_CANLI", {})
    monkeypatch.setattr(st_mod, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(wd, "DATA_DIR", tmp_path)
    monkeypatch.setattr(SE, "TRADES_CSV", tmp_path / "trades.csv")
    with wd._yazma_oturumu() as (_store, _pf, pmgr, canli):
        assert canli is False and pmgr.record_logs is True
    monkeypatch.setattr(SE, "TRADES_CSV", tmp_path / "uretim" / "trades.csv")
    with wd._yazma_oturumu() as (_store, _pf, pmgr, canli):
        assert canli is False and pmgr.record_logs is False


# ------------------------------------------------------------------ BULGU-156-2: pin sınırı
@pytest.fixture
def liste(tmp_path, monkeypatch):
    yol = tmp_path / "watchlist.json"
    monkeypatch.setattr(W, "WATCHLIST_FILE", yol)

    def kur(semboller, focused_n, pins=()):
        yol.write_text(json.dumps({"symbols": list(semboller), "pins": list(pins), "blocks": [],
                                   "focused_n": focused_n}), encoding="utf-8")
    return kur


def test_156_2_bastaki_sembol_odak_disindayken_pin_odaga_girer(liste):
    liste(["AAPL", "MSFT"], 0)
    assert W.add("AAPL", pin=True) is True
    assert W.partition(5) == {"focused": ["AAPL"], "broad": ["MSFT"]}


def test_156_2_odaktaki_bastaki_sembolde_sinir_degismez(liste):
    liste(["AAPL", "MSFT", "NVDA"], 2)
    W.add("AAPL", pin=True)
    assert W.partition(5) == {"focused": ["AAPL", "MSFT"], "broad": ["NVDA"]}


def test_156_2_genis_katmandan_tasinan_pin_sinir_buyutur(liste):
    liste(["MSFT", "NVDA", "AAPL"], 1)
    W.add("AAPL", pin=True)
    assert W.partition(5) == {"focused": ["AAPL", "MSFT"], "broad": ["NVDA"]}


def test_156_2_zaten_pinli_bastaki_sembol_tekrar_buyutmez(liste):
    liste(["AAPL", "MSFT"], 0)
    W.add("AAPL", pin=True)
    W.add("AAPL", pin=True)
    assert W.partition(5)["focused"] == ["AAPL"]
