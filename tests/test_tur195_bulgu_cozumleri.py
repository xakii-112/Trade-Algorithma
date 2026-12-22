"""Tur-195 — risk envanterindeki (docs/RISK_BULGULARI_2026-12-15.md) bulguların çözümü.

N1: özkaynak oranlı pozisyon nominal tavanı (`MAX_POSITION_NOTIONAL_PCT`) + asgari stop mesafesi
(`MIN_STOP_DISTANCE_PCT`). İkisi de kilitli ileri sınamaların motor sürümünde (`backtest.onkayit_boyutu`) kapalıdır.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

import nihai.config as C
from nihai.execution import backtest as B
from nihai.risk import risk_manager as RM


@pytest.fixture
def portfoy_ayari():
    """risk_manager'ın OKUDUĞU CONFIG + config modülününki (başka test `importlib.reload` ettiyse ayrı nesnelerdir)."""
    import importlib
    rm = importlib.import_module("nihai.risk.risk_manager")
    nesneler = {id(c): c for c in (C.CONFIG, rm.CONFIG)}.values()
    eski = {id(c): c.portfolio for c in nesneler}

    def ayarla(**k):
        for c in nesneler:
            object.__setattr__(c, "portfolio", replace(eski[id(c)], **k))

    yield ayarla
    for c in nesneler:
        object.__setattr__(c, "portfolio", eski[id(c)])


def _boyut(equity=250_000.0, entry=400.0, stop=399.84, side="LONG"):
    st = RM.PortfolioState(equity=equity, ath_equity=equity, cash_balance=equity)
    return RM.RiskManager(st).size_stock(entry, stop, side=side)


def test_n1_varsayilanlar():
    p = C.CONFIG.portfolio
    assert p.max_position_notional_pct == pytest.approx(1.25)
    assert p.min_stop_distance_pct == pytest.approx(0.01)
    assert RM._N1_KURALLARI is True


def test_n1_eg_ornegi_stop_tabani_ve_tavan(portfoy_ayari):
    """EG 2026-09-18: stop girişten %0,04 uzakta. Eskiden adet alım gücüne kadar şişiyordu (2× özkaynak)."""
    portfoy_ayari(max_position_notional_pct=0.0, min_stop_distance_pct=0.0)
    eski = _boyut()
    assert eski.approved and eski.sizing["notional"] == pytest.approx(500_000.0)   # Reg T: 2 × 250 k$
    portfoy_ayari(max_position_notional_pct=1.25, min_stop_distance_pct=0.01)
    yeni = _boyut()
    assert yeni.approved
    # risk 250k × %1,5 = 3.750 $; etkin mesafe 400 × %1 = 4 $ → 937 hisse = 374,8 k$ → tavan 312,5 k$ → 781 hisse
    assert yeni.sizing["shares"] == 781
    assert yeni.sizing["risk_dollars"] == pytest.approx(781 * 4.0)
    assert yeni.sizing["stop_tabani"] is True
    assert yeni.sizing["notional"] <= 1.25 * 250_000.0


def test_n1_yalniz_stop_tabani(portfoy_ayari):
    portfoy_ayari(max_position_notional_pct=0.0, min_stop_distance_pct=0.01)
    r = _boyut()
    assert r.sizing["shares"] == 937 and r.sizing["stop_tabani"] is True


def test_n1_genis_stop_degismez(portfoy_ayari):
    """quant_trend benzeri %5 stop: iki kural da bağlamaz → eski boyutla bit-denk."""
    portfoy_ayari(max_position_notional_pct=0.0, min_stop_distance_pct=0.0)
    eski = _boyut(equity=100_000.0, entry=100.0, stop=95.0)
    portfoy_ayari(max_position_notional_pct=1.25, min_stop_distance_pct=0.01)
    yeni = _boyut(equity=100_000.0, entry=100.0, stop=95.0)
    assert yeni.sizing == {**eski.sizing, "stop_tabani": False}
    assert yeni.sizing["shares"] == 300


def test_n1_short_simetrik(portfoy_ayari):
    portfoy_ayari(max_position_notional_pct=1.25, min_stop_distance_pct=0.01)
    r = _boyut(entry=400.0, stop=400.16, side="SHORT")
    assert r.approved and r.sizing["shares"] == 781


def test_n1_tavan_kucultur_reddetmez(portfoy_ayari):
    portfoy_ayari(max_position_notional_pct=0.10, min_stop_distance_pct=0.0)
    r = _boyut(equity=100_000.0, entry=100.0, stop=95.0)       # risk hedefi 300 hisse = 30 k$
    assert r.approved and r.sizing["shares"] == 100 and r.sizing["downsized"] is True


def test_n1_onkayit_motorunda_kapali(portfoy_ayari):
    """Kilitli kripto/σ ileri sınamaları kurallardan önceki motorla sürer (ön-kayıt §4)."""
    portfoy_ayari(max_position_notional_pct=1.25, min_stop_distance_pct=0.01)
    with B.onkayit_boyutu():
        assert RM._N1_KURALLARI is False
        r = _boyut()
    assert RM._N1_KURALLARI is True
    assert r.sizing["notional"] == pytest.approx(500_000.0) and r.sizing["stop_tabani"] is False


def test_n1_onkayit_istisnada_geri_acilir():
    with pytest.raises(RuntimeError), B.onkayit_boyutu():
        raise RuntimeError
    assert RM._N1_KURALLARI is True


@pytest.mark.parametrize("alan,deger", [("max_position_notional_pct", -0.1), ("min_stop_distance_pct", float("nan")),
                                        ("min_stop_distance_pct", 0.9)])
def test_n1_gecersiz_deger_hata(portfoy_ayari, alan, deger):
    portfoy_ayari(**{alan: deger})
    hatalar, _ = C.validate_config()
    assert any(alan.upper() in h for h in hatalar)


def test_n1_env_ornegi_belgeli():
    from pathlib import Path
    ornek = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    assert "MAX_POSITION_NOTIONAL_PCT=1.25" in ornek and "MIN_STOP_DISTANCE_PCT=0.01" in ornek


# ---------------------------------------------------------------------------------------------------- R1 yerel uyarı
import sys  # noqa: E402

from nihai.notifier import yerel_bildirim as YB  # noqa: E402


@pytest.fixture
def yerel(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "LOG_DIR", tmp_path)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("YEREL_BILDIRIM", "auto")
    monkeypatch.delenv("YEREL_BILDIRIM_ARALIK_DK", raising=False)
    cagrilar: list[tuple[str, str]] = []

    def kosucu(baslik, metin):
        cagrilar.append((baslik, metin))
        return 0

    return cagrilar, kosucu, tmp_path


def test_r1_kritik_uyari_telegram_bosken_masaustune(yerel):
    cagrilar, kosucu, kok = yerel
    assert YB.gonder("KRITIK", "deadman BAYAT", telegram_acik=False, simdi=1000.0, kosucu=kosucu) is True
    assert cagrilar == [("NihaiAlgoritma — KRITIK", "deadman BAYAT")]
    assert "GOSTERILDI" in (kok / "yerel_bildirim.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("seviye", ["INFO", "WARN", "", "info"])
def test_r1_kritik_olmayan_seviye_dusmez(yerel, seviye):
    cagrilar, kosucu, _ = yerel
    assert YB.gonder(seviye, "x", telegram_acik=False, kosucu=kosucu) is False and cagrilar == []


def test_r1_kipler(yerel, monkeypatch):
    cagrilar, kosucu, _ = yerel
    assert YB.gonder("CRIT", "a", telegram_acik=True, simdi=1.0, kosucu=kosucu) is False      # auto + Telegram açık
    monkeypatch.setenv("YEREL_BILDIRIM", "on")
    assert YB.gonder("CRIT", "a", telegram_acik=True, simdi=2.0, kosucu=kosucu) is True
    monkeypatch.setenv("YEREL_BILDIRIM", "off")
    assert YB.gonder("ERROR", "a", telegram_acik=False, simdi=3.0, kosucu=kosucu) is False
    monkeypatch.setenv("YEREL_BILDIRIM", "bilinmeyen")
    assert YB.kip() == "auto"


def test_r1_windows_disinda_kapali(yerel, monkeypatch):
    cagrilar, kosucu, _ = yerel
    monkeypatch.setattr(sys, "platform", "linux")
    assert YB.gonder("KRITIK", "a", telegram_acik=False, kosucu=kosucu) is False and cagrilar == []


def test_r1_seviye_basina_soguma(yerel, monkeypatch):
    cagrilar, kosucu, _ = yerel
    assert YB.gonder("KRITIK", "1", telegram_acik=False, simdi=0.0, kosucu=kosucu)
    assert not YB.gonder("KRITIK", "2", telegram_acik=False, simdi=59 * 60.0, kosucu=kosucu)   # 60 dk dolmadı
    assert YB.gonder("ERROR", "3", telegram_acik=False, simdi=60.0, kosucu=kosucu)              # başka seviye
    assert YB.gonder("KRITIK", "4", telegram_acik=False, simdi=61 * 60.0, kosucu=kosucu)
    monkeypatch.setenv("YEREL_BILDIRIM_ARALIK_DK", "0")
    assert YB.gonder("KRITIK", "5", telegram_acik=False, simdi=61 * 60.0, kosucu=kosucu)
    assert [m for _, m in cagrilar] == ["1", "3", "4", "5"]


def test_r1_basarisiz_gosterim_sogumayi_yakmaz(yerel):
    cagrilar, kosucu, kok = yerel
    assert YB.gonder("KRITIK", "a", telegram_acik=False, simdi=0.0, kosucu=lambda b, m: 1) is False
    assert "HATA rc=1" in (kok / "yerel_bildirim.log").read_text(encoding="utf-8")
    assert YB.gonder("KRITIK", "a", telegram_acik=False, simdi=1.0, kosucu=kosucu) is True


def test_r1_istisna_cagirani_dusurmez(yerel):
    def patlar(b, m):
        raise OSError("powershell yok")
    assert YB.gonder("KRITIK", "a", telegram_acik=False, kosucu=patlar) is False


def test_r1_metin_komut_satirina_gomulmez():
    """Metin PowerShell'e ortam değişkeniyle geçer ve XML-kaçışlıdır (enjeksiyon yok)."""
    assert "$env:NIHAI_BILDIRIM_METIN" in YB._PS_BETIGI and "SecurityElement]::Escape" in YB._PS_BETIGI
    import inspect
    kaynak = inspect.getsource(YB._powershell)
    assert '"-Command", _PS_BETIGI' in kaynak and "NIHAI_BILDIRIM_METIN" in kaynak


def test_r1_notify_alert_yerel_kanala_baglar(monkeypatch):
    from nihai.notifier import telegram_bot as TB
    kayit = []
    monkeypatch.setattr(YB, "gonder", lambda sev, metin, *, telegram_acik: kayit.append((sev, metin, telegram_acik)))
    monkeypatch.setattr(TB, "is_enabled", lambda: False)
    TB.notify_alert("KRITIK", "ölü adam", bekle=True)
    assert kayit == [("KRITIK", "ölü adam", False)]


def test_r1_testler_masaustune_dusmez():
    import os
    assert os.environ.get("YEREL_BILDIRIM") == "off"


# ------------------------------------------------------------------------------------------ N26 LLM yenileme sınırı
@pytest.fixture
def llm_ucu(monkeypatch):
    from nihai.web import web_dashboard as W
    monkeypatch.setattr(W, "_LLM_YENILEME_SON", {})
    monkeypatch.setattr(W, "_LLM_YENILEME_HARCAMA", [])
    monkeypatch.delenv("LLM_REFRESH_COOLDOWN_SEC", raising=False)
    monkeypatch.delenv("LLM_REFRESH_SAATLIK_DOSYA", raising=False)
    return W


def test_n26_sembol_sogumasi(llm_ucu):
    W = llm_ucu
    assert W._llm_yenileme_izni("AAPL", 10, simdi=0.0)[0]
    ok, neden, bekle = W._llm_yenileme_izni("AAPL", 10, simdi=600.0)
    assert not ok and "AAPL" in neden and bekle == pytest.approx(1200.0)
    assert W._llm_yenileme_izni("MSFT", 10, simdi=600.0)[0]           # başka sembol
    assert W._llm_yenileme_izni("AAPL", 10, simdi=1801.0)[0]


def test_n26_saatlik_butce(llm_ucu):
    W = llm_ucu
    for i, s in enumerate(["A", "B", "C"]):
        assert W._llm_yenileme_izni(s, 20, simdi=float(i))[0]          # 60/60
    ok, neden, bekle = W._llm_yenileme_izni("D", 1, simdi=10.0)
    assert not ok and "bütçe" in neden and bekle == pytest.approx(3590.0)   # ilk harcama t=0
    assert W._llm_yenileme_izni("D", 20, simdi=3600.5)[0]              # ilk harcama pencereden çıktı


def test_n26_red_yan_etkisiz(llm_ucu):
    """Reddedilen istek soğumayı/bütçeyi yakmaz."""
    W = llm_ucu
    assert W._llm_yenileme_izni("A", 60, simdi=0.0)[0]
    assert not W._llm_yenileme_izni("B", 1, simdi=1.0)[0]
    assert "B" not in W._LLM_YENILEME_SON and sum(k for _, k in W._LLM_YENILEME_HARCAMA) == 60


def test_n26_uc_429_ve_llm_cagrilmaz(llm_ucu, monkeypatch):
    from fastapi.testclient import TestClient

    import nihai.data.llm_event as LE
    W = llm_ucu
    cagri = []
    monkeypatch.setattr(LE, "llm_events", lambda s, **k: cagri.append((s, k)))
    c = TestClient(W.app)
    r1 = c.post("/api/llm-events/refresh", params={"symbol": "aapl", "max_filings": 99})
    assert r1.status_code == 200 and cagri == [("AAPL", {"refresh": True, "max_filings": 40})]
    r2 = c.post("/api/llm-events/refresh", params={"symbol": "AAPL"})
    assert r2.status_code == 429 and int(r2.headers["Retry-After"]) > 0 and len(cagri) == 1


def test_n26_env_belgeli():
    from pathlib import Path
    ornek = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    for ad in ("LLM_REFRESH_COOLDOWN_SEC=", "LLM_REFRESH_SAATLIK_DOSYA=", "YEREL_BILDIRIM=", "YEREL_BILDIRIM_ARALIK_DK="):
        assert ad in ornek


# ------------------------------------------------------------------------------------------ R12 bağımlılık kilidi
def _paket_adi(satir: str) -> str:
    import re
    return re.split(r"[<>=!~\[ ;#@]", satir.strip())[0].lower().replace("_", "-")


def test_r12_kilit_dosyasi_her_paketi_birebir_sabitler():
    from pathlib import Path
    kok = Path(__file__).resolve().parents[1]
    req = [_paket_adi(s) for s in (kok / "requirements.txt").read_text(encoding="utf-8").splitlines()
           if s.strip() and not s.strip().startswith(("#", "-"))]      # "-c constraints.txt" paket değil
    kilit = [s for s in (kok / "requirements-lock.txt").read_text(encoding="utf-8").splitlines()
             if s.strip() and not s.startswith("#")]
    sabit = {_paket_adi(s) for s in kilit if "==" in s or " @ " in s}
    assert req and not [r for r in req if r not in sabit], "requirements.txt'teki paket kilitte sabitlenmemiş"
    assert all(("==" in s) or (" @ " in s) for s in kilit), "kilitte aralıklı (>=) sürüm olamaz"
