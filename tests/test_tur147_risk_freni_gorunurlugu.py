"""Tur-147 — canlı risk freni durumu operatörün baktığı yüzeylerde (BULGU-147-1).

Tur-136 `validate_config` uyarısı ("CANLI RİSK FRENİ KAPALI (n/4)") yalnız süreç başlarken log'a yazılıyordu; pano ve gece özeti
dört yeni-giriş freninin (Madde 10/20) birden kapalı olduğunu göstermiyordu. Davranış değişmez — `config.risk_freni_durumu`
tek kaynak olur ve `/api/system/health`, pano (Sistem → Karar köprüleri kartı) ve gece özeti onu okur.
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


def test_147_1_tek_kaynak_ve_uyari_ayni(monkeypatch):
    monkeypatch.setattr(config, "RUN_MODE", "LIVE_SIGNALS")
    monkeypatch.setattr(config, "ENABLE_KILL_SWITCH", False)
    with _alan(config.CONFIG.risk, daily_max_loss_pct=0.0, consecutive_stops_cooldown=0, max_drawdown_halt=0.0):
        d = config.risk_freni_durumu()
        _, w = config.validate_config()
    assert d["canli"] is True and d["toplam"] == 4 and len(d["kapali"]) == 4
    assert any("CANLI RİSK FRENİ KAPALI (4/4)" in x for x in w)
    monkeypatch.setattr(config, "ENABLE_KILL_SWITCH", True)
    with _alan(config.CONFIG.risk, daily_max_loss_pct=0.03, consecutive_stops_cooldown=3, max_drawdown_halt=0.25):
        assert config.risk_freni_durumu()["kapali"] == []
        _, w = config.validate_config()
    assert not any("FRENİ KAPALI" in x for x in w)
    monkeypatch.setattr(config, "RUN_MODE", "BACKTEST")
    assert config.risk_freni_durumu()["canli"] is False


def test_147_1_saglik_ucu_tasir(monkeypatch):
    from fastapi.testclient import TestClient

    from nihai.web.web_dashboard import app
    monkeypatch.setattr(config, "RUN_MODE", "LIVE_SIGNALS")
    monkeypatch.setattr(config, "ENABLE_KILL_SWITCH", False)
    with _alan(config.CONFIG.risk, daily_max_loss_pct=0.0, consecutive_stops_cooldown=0, max_drawdown_halt=0.0):
        body = TestClient(app).get("/api/system/health").json()
    rf = body["risk_frenleri"]
    assert rf["canli"] is True and set(rf["kapali"]) == {"DAILY_MAX_LOSS_PCT", "CONSECUTIVE_STOPS_COOLDOWN",
                                                         "ENABLE_KILL_SWITCH", "RISK_DD_DURDUR"}


def test_147_1_gece_ozeti_satiri():
    from nihai.notifier.daily_summary import build_summary
    kapali = {"canli": True, "kapali": ["DAILY_MAX_LOSS_PCT", "ENABLE_KILL_SWITCH"], "toplam": 4}
    metin = build_summary({"today": "2026-12-06", "services": {}, "risk_frenleri": kapali})
    # Tur-157 (BULGU-157-O1): "fren yok" yalnız hepsi kapalıyken doğrudur; 2/4'te diğer frenler açıktır
    assert ("Risk frenleri: KAPALI 2/4 (DAILY_MAX_LOSS_PCT, ENABLE_KILL_SWITCH) — bu frenler kapalı; diğer yeni-giriş "
            "frenleri açık") in metin
    for veri in ({"canli": True, "kapali": [], "toplam": 4}, {"canli": False, "kapali": ["X"], "toplam": 4}, None):
        assert "Risk frenleri" not in build_summary({"today": "2026-12-06", "services": {}, "risk_frenleri": veri})


def test_147_1_gece_ozeti_toplar(monkeypatch):
    from nihai.notifier import daily_summary as ds
    assert ds.collect(ports={})["risk_frenleri"] == config.risk_freni_durumu()


def test_147_1_pano_karti():
    src = HTML.read_text(encoding="utf-8")
    assert "const rf = d.risk_frenleri || {};" in src
    assert "(rf.canli && rfKapali.length)" in src and "pill(`KAPALI ${rfKapali.length}/${rf.toplam || 4}`, 'pill-bad')" in src
    # fren satırı kartın EN BAŞINDA (Tur-148 ardına yapılandırma uyarılarını ekledi; sıra korunur)
    assert "document.getElementById('sys-bridges').innerHTML = frenSatiri + " in src


def test_147_1_ingilizce_sozluk():
    from tools import pano_i18n
    soz = pano_i18n.sozluk()
    for tr in ("canlı risk frenleri", "{0} — yeni girişi durduracak fren yok; yalnız %20 düşüşte risk yarılama devrede"):
        assert tr in soz and soz[tr] != tr
