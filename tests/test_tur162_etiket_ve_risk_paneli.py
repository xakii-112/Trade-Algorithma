"""Tur-162 — kapanış etiketinin yedeği + risk panelinde gösterilmeyen üç ölçü.

BULGU-162-1: kapanışta tracker yoksa `TradeRecord.strategy` sabit "EventBreakout V1"e düşüyordu; pozisyonun KENDİ `strategy`
alanı (açılışta yazılır, `rehydrate_trackers` da onu okur) varken. 2026-07..09 defterinde aynı strateji 701 "event_breakout V1"
↔ 279 "EventBreakout V1" olarak ikiye bölünmüştü.
BULGU-162-2: `/api/quant/risk` Tur-73'ten beri `gain_to_pain` · `tail_ratio` · `tuw_*` döndürüyor ama klasik pano bunları HİÇ
göstermiyordu (yalnız kullanılmayan Bülten okuyordu) — yazılıp okunmayan ölçüm (Tur-38).
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import pytest

from nihai.risk import position_manager as PMmod
from nihai.risk.position_manager import PositionManager, SlippageModel
from nihai.risk.risk_manager import PortfolioState
from nihai.signals.strategy import Signal, SignalAction

KOK = Path(__file__).resolve().parents[1]
HTML = (KOK / "nihai" / "web" / "web_dashboard.html").read_text(encoding="utf-8")
SOZLUK = json.loads((KOK / "nihai" / "web" / "pano_en.json").read_text(encoding="utf-8"))


@pytest.fixture
def yakala(monkeypatch):
    kayit: list = []
    monkeypatch.setattr(PMmod, "log_trade_csv", lambda rec, pos=None: kayit.append(rec))
    monkeypatch.setattr(PMmod, "log_trade_postmortem", lambda rec: None)
    monkeypatch.setattr(PMmod, "log_decision", lambda *a, **k: None)
    return kayit


def _ac(pm: PositionManager, etiket: str):
    sig = Signal(SignalAction.LONG, "AAPL", 100.0, 95.0, 120.0, ["T"], 2.0, 2.0)
    return pm.open_from_signal(sig, {"shares": 10, "risk_dollars": 50.0}, now=datetime(2026, 12, 4, 10, 0),
                               asset_type="stock", strategy_name=etiket)


def test_162_1_trackersiz_kapanis_pozisyonun_kendi_etiketini_yazar(yakala):
    pm = PositionManager(PortfolioState(equity=1e5, ath_equity=1e5, cash_balance=1e5), SlippageModel(), record_logs=True)
    pos = _ac(pm, "quant_trend V1")
    pm._trackers.clear()                                  # yeniden başlatma / anahtar uyuşmazlığı: tracker yok
    pm.force_close(pos, 101.0, "TEST", datetime(2026, 12, 4, 11, 0))
    assert [r.strategy for r in yakala] == ["quant_trend V1"]


def test_162_1_etiketsiz_eski_pozisyon_aktif_stratejiye_duser(yakala, monkeypatch):
    monkeypatch.setattr(PMmod, "ACTIVE_STRATEGY", "quant_trend")
    pm = PositionManager(PortfolioState(equity=1e5, ath_equity=1e5, cash_balance=1e5), SlippageModel(), record_logs=True)
    pos = _ac(pm, "quant_trend V1")
    pos.strategy = ""                                     # alan taşımayan eski state.json kaydı
    pm._trackers.clear()
    pm.force_close(pos, 101.0, "TEST", datetime(2026, 12, 4, 11, 0))
    assert [r.strategy for r in yakala] == ["quant_trend V1"]


def test_162_1_tracker_varken_davranis_ayni(yakala):
    pm = PositionManager(PortfolioState(equity=1e5, ath_equity=1e5, cash_balance=1e5), SlippageModel(), record_logs=True)
    pos = _ac(pm, "event_breakout V1")
    pm.force_close(pos, 101.0, "TEST", datetime(2026, 12, 4, 11, 0))
    assert [r.strategy for r in yakala] == ["event_breakout V1"]


def _risk_govdesi() -> str:
    m = re.search(r"function qmRenderRisk\(d\) \{(.*?)\n        \}", HTML, re.S)
    assert m, "qmRenderRisk gövdesi bulunamadı"
    return m.group(1)


def test_162_2_risk_paneli_uc_olcuyu_gosterir():
    govde = _risk_govdesi()
    # Alan adının geçmesi yetmez (koşulda da geçer); değerin BASILDIĞI ifade aranır.
    for ifade in ("`${r.tuw_max_bar} bar`", "${r.tuw_mevcut_bar ?? '—'}", "qmPct(r.tuw_orani, 0)",
                  "qmFmt(r.gain_to_pain, 2)", "qmFmt(r.tail_ratio, 2)"):
        assert ifade in govde, ifade
    assert "Schwager aylık getiri kullanır" in govde          # GPR'nin bar getirisiyle hesaplandığı söylenir


def test_162_2_uc_alanlari_uretiyor():
    src = (KOK / "nihai" / "web" / "api_quant.py").read_text(encoding="utf-8")
    for anahtar in ('"gain_to_pain"', '"tail_ratio"', 'ratios["tuw_max_bar"]', 'ratios["tuw_mevcut_bar"]',
                    'ratios["tuw_orani"]'):
        assert anahtar in src, anahtar


def test_162_2_ingilizce_karsiliklar_var():
    for k in ("Sualtı süresi (en uzun)", "Kazanç/acı · kuyruk oranı",
              "şu an {0} bar sualtında · sualtı payı {1}",
              "bar log getirisiyle (Schwager aylık getiri kullanır) · kuyruk >1 = sağ kuyruk kalın"):
        assert SOZLUK.get(k), k
