"""Tur-148 — `validate_config` uyarılarının TAMAMI operatörün yüzeylerinde (BULGU-148-1; Tur-147'nin kardeşi).

Canlıda fren uyarısının yanında iki uyarı daha vardı ("FOCUSED_PROVIDER == BROAD_PROVIDER", "LLM_EVENT_MODEL okunmuyor") ve
hepsi yalnız süreç başlangıç log'una yazılıyordu. Fren uyarısı Tur-147'den beri ayrı satırda; burada diğerleri (tekrarsız).
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from nihai import config

HTML = Path(__file__).resolve().parents[1] / "nihai" / "web" / "web_dashboard.html"


@contextmanager
def _alan(obj, **kw):
    eski = {k: getattr(obj, k) for k in kw}
    for k, v in kw.items():
        object.__setattr__(obj, k, v)
    try:
        yield
    finally:
        for k, v in eski.items():
            object.__setattr__(obj, k, v)


def test_148_1_onek_tek_kaynak(monkeypatch):
    monkeypatch.setattr(config, "RUN_MODE", "LIVE_SIGNALS")
    monkeypatch.setattr(config, "ENABLE_KILL_SWITCH", False)
    with _alan(config.CONFIG.risk, daily_max_loss_pct=0.0, consecutive_stops_cooldown=0, max_drawdown_halt=0.0):
        _, w = config.validate_config()
    fren = [x for x in w if x.startswith(config.RISK_FRENI_ONEKI)]
    assert len(fren) == 1 and fren[0].startswith(config.RISK_FRENI_ONEKI + " (4/4)")
    assert config.RISK_FRENI_ONEKI == "CANLI RİSK FRENİ KAPALI"
    src = HTML.read_text(encoding="utf-8")
    assert f"startsWith('{config.RISK_FRENI_ONEKI}')" in src          # pano süzgeci aynı öneki kullanır


def test_148_1_saglik_ucu(monkeypatch):
    from fastapi.testclient import TestClient

    from nihai.web.web_dashboard import app
    monkeypatch.setenv("LLM_EVENT_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_EVENT_MODEL", "claude-test")
    body = TestClient(app).get("/api/system/health").json()
    cu = body["config_uyarilari"]
    assert cu["hatalar"] == [] or isinstance(cu["hatalar"], list)
    assert any("LLM_EVENT_MODEL=claude-test OKUNMAZ" in x for x in cu["uyarilar"])


def test_148_1_gece_ozeti_freni_tekrarlamaz(monkeypatch):
    from nihai.notifier import daily_summary as ds
    monkeypatch.setattr(config, "RUN_MODE", "LIVE_SIGNALS")
    monkeypatch.setattr(config, "ENABLE_KILL_SWITCH", False)
    monkeypatch.setenv("LLM_EVENT_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_EVENT_MODEL", "claude-test")
    cu = ds._config_uyarilari()
    assert cu is not None and not any(x.startswith(config.RISK_FRENI_ONEKI) for x in cu)
    assert any("claude-test" in x for x in cu)
    metin = ds.build_summary({"today": "2026-12-06", "services": {}, "config_uyarilari": cu})
    satir = next(s for s in metin.splitlines() if s.startswith("Yapılandırma uyarısı ("))
    assert f"({len(cu)}):" in satir and "claude-test" in satir
    assert "Yapılandırma uyarısı" not in ds.build_summary({"today": "2026-12-06", "services": {}, "config_uyarilari": []})


def test_148_1_gece_ozeti_toplar():
    from nihai.notifier import daily_summary as ds
    assert ds.collect(ports={})["config_uyarilari"] == ds._config_uyarilari()


def test_148_1_pano_karti():
    src = HTML.read_text(encoding="utf-8")
    assert "const cu = d.config_uyarilari || {};" in src
    assert "kv('yapılandırma uyarısı', pill(String(cuDiger.length), 'pill-warn'))" in src
    assert "innerHTML = frenSatiri + cuSatiri + (br.ok === false" in src
