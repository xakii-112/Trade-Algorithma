"""Tur-167 — Tur-166'nın (dış ajan, tam paketsiz kapandı) gerilemeleri.

BULGU-167-1: Tur-166 (12K-1) `scan_symbol` girişine `breaker.can_emit()` koydu; `breaker=None` (testlerin ve yan araçların
sözleşmesi) AttributeError atıyor, dış try onu yutup taramayı muhafızlara ULAŞMADAN bitiriyordu → QUANT_ODAK_DISI /
QUANT_POZISYON_VAR satırları yazılmıyordu (3 test kırmızı). Canlı döngü her zaman CircuitBreaker geçer.
Ayrıca iki test kilidi Tur-166 değişikliklerine göre güncellenmemişti (`risk_mgr.as_of` sayımı, `cusum_filter` rampası).
"""
from __future__ import annotations

from types import SimpleNamespace

from nihai.execution import main as M
from nihai.risk.safety import CircuitBreaker


def _kur(monkeypatch):
    kayit: list[str] = []
    monkeypatch.setattr(M, "log_block", lambda kod, metin: kayit.append(kod))
    monkeypatch.setattr(M, "can_enter_new_position", lambda *a, **k: (False, "seans kapalı"))
    store = SimpleNamespace(kill_switch_active=False)
    pmgr = SimpleNamespace(portfolio=SimpleNamespace(open_positions=[]))
    return kayit, store, pmgr


def test_167_1_breaker_none_taramayi_sonraki_muhafiza_ulastirir(monkeypatch):
    kayit, store, pmgr = _kur(monkeypatch)
    M.scan_symbol("AAA", None, None, store, None, pmgr, strategy_mode="event_breakout")
    assert kayit == ["SESSION_GUARD"]


def test_167_1_tetiklenmis_devre_kesici_taramayi_durdurur(monkeypatch):
    kayit, store, pmgr = _kur(monkeypatch)
    br = CircuitBreaker()
    br.trip("operatör /dur")
    M.scan_symbol("AAA", None, None, store, br, pmgr, strategy_mode="event_breakout")
    assert kayit == ["CIRCUIT_BREAKER"]


def test_167_1_saglikli_devre_kesici_davranisi_ayni(monkeypatch):
    kayit, store, pmgr = _kur(monkeypatch)
    M.scan_symbol("AAA", None, None, store, CircuitBreaker(), pmgr, strategy_mode="event_breakout")
    assert kayit == ["SESSION_GUARD"]
