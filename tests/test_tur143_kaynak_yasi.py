"""Tur-143 — kanıt kaynağının yaşı ve yokluğu.

BULGU-143-1 Kalibrasyon döngüleri kuyrukta kaynağın HİÇ satırı yokken (pwin/neural 2026-09-24'ten beri yazılmıyor, Tur-134
            K11) bunu "YETERSIZ örneklem (n_oos=0 …)" diye basıyordu → `KAYNAK_YOK` ayrı gerekçe ve ayrı özet satırı.
BULGU-143-2 Günlük özetin pwin'e dayalı satırları (Kalibrasyon AUC(pwin), Meta-kapı canlı sim) yan rapor her gece taze
            üretildiği için güncel görünüyordu; içindeki verinin son satırı 73 gün önceydi → `kaynak_son_satir` + özet eki.
BULGU-143-3 "son 3 günün 2'ünde" Türkçe ek hatası.
"""
from __future__ import annotations

import csv
import json
from datetime import date, datetime, timedelta

import pytest

from nihai.ai import adaptive_calibration, calibration_loop

ALANLAR = ["logged_at", "symbol", "interval", "bar_ts", "direction", "action", "resolved_at", "pwin", "pwin_side",
           "fwd_ret_pct", "neural_pwin", "neural_pwin_side"]


@pytest.fixture()
def gecici_log(tmp_path, monkeypatch):
    monkeypatch.setattr(calibration_loop, "PRED_LOG", tmp_path / "predictions_log.csv")
    monkeypatch.setattr(calibration_loop, "CALIBRATORS_FILE", tmp_path / "ai_calibrators.json")
    return tmp_path


def _yaz(n: int, *, dolu: int) -> None:
    """n çözülmüş satır; son `dolu` satırda pwin dolu (geri kalanı boş — kaynak üretilmiyor)."""
    t0 = datetime(2026, 1, 1)
    with calibration_loop.PRED_LOG.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ALANLAR)
        w.writeheader()
        for i in range(n):
            ts = (t0 + timedelta(hours=4 * i)).isoformat()
            p = "0.55" if i >= n - dolu else ""
            w.writerow({"logged_at": ts, "symbol": "TST", "interval": "1h", "bar_ts": ts, "direction": "LONG",
                        "action": "LONG", "resolved_at": ts, "pwin": p, "pwin_side": "LONG" if p else "",
                        "fwd_ret_pct": "1.0" if i % 2 else "-1.0", "neural_pwin": "", "neural_pwin_side": ""})


# --------------------------------------------------------------------------- BULGU-143-1
def test_143_1_kaynak_yok_ornek_azligindan_ayrilir(gecici_log):
    _yaz(400, dolu=0)
    r = calibration_loop.evaluate_source("pwin")
    assert r["durum"] == "YETERSIZ" and r.get("kaynak_yok") is True
    assert r["gerekce"].startswith(calibration_loop.KAYNAK_YOK) and "ÖLÇÜLEMEDİ" in r["verdict"]
    a = adaptive_calibration.prequential_eval("pwin")
    assert a["durum"] == "YETERSIZ" and a.get("kaynak_yok") is True
    _yaz(400, dolu=50)                                       # kaynak var ama az → eski "örneklem" gerekçesi
    r2 = calibration_loop.evaluate_source("pwin")
    assert r2["durum"] == "YETERSIZ" and not r2.get("kaynak_yok") and "n_oos=" in r2["gerekce"]


def test_143_1_rapor_satiri_kaynak_yazilmiyor_der(gecici_log, monkeypatch):
    _yaz(400, dolu=0)
    calibration_loop.refresh(sources=("pwin",))
    metin = calibration_loop.calibration_report()
    assert "pwin: ÖLÇÜLEMEDİ — kaynak yazılmıyor" in metin and "YETERSIZ örneklem" not in metin
    yol = gecici_log / "ai_adaptive_calibration.json"
    yol.write_text(json.dumps({"pwin": {"kaynak": "pwin", "durum": "YETERSIZ",
                                        "not": calibration_loop.kaynak_yok_gerekce("pwin", 5000)}},
                              ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(adaptive_calibration, "ARTIFACT_FILE", yol)
    adaptif = adaptive_calibration.report()
    assert "pwin: ÖLÇÜLEMEDİ — kaynak yazılmıyor" in adaptif and "YETERSİZ örneklem" not in adaptif


# --------------------------------------------------------------------------- BULGU-143-2
def test_143_2_son_dolu_gun_ve_yan_rapor(tmp_path, monkeypatch):
    from research import forward_harness as fh
    rows = [{"logged_at": "2026-09-24T21:33:10", "pwin": "0.41", "hit": "1"},
            {"logged_at": "2026-12-04T15:00:00", "pwin": "", "hit": "0"}]
    assert fh._son_dolu_gun(rows, "pwin") == "2026-09-24"
    assert fh._son_dolu_gun([{"logged_at": "2026-12-04", "pwin": ""}], "pwin") is None
    for ad in ("GATE_SIM_JSON", "COVERAGE_JSON", "SHADOW_PROMOTE_JSON"):
        monkeypatch.setattr(fh, ad, tmp_path / f"{ad}.json")
    fh.publish_side_reports(rows)
    gs = json.loads((tmp_path / "GATE_SIM_JSON.json").read_text(encoding="utf-8"))
    assert gs["kaynak_son_satir"] == "2026-09-24"


def test_143_2_ozet_verinin_yasini_basar():
    from nihai.notifier.daily_summary import build_summary
    bugun = "2026-12-06"
    veri = {"today": bugun, "services": {}, "history_last": {"verdict": "NO_EDGE", "resolved": "10", "auc_pwin": "0.488",
                                                              "brier_pwin": "0.269", "ece_pwin": "0.118"},
            "gate_sim": {"label": "NEUTRAL", "uplift_pp": -0.005, "generated_at": "2026-12-05T23:30:00",
                         "kaynak_son_satir": "2026-09-24"}}
    metin = build_summary(veri)
    kal = next(s for s in metin.splitlines() if s.startswith("Kalibrasyon:"))
    gs = next(s for s in metin.splitlines() if s.startswith("Meta-kapı canlı sim"))
    for satir in (kal, gs):
        assert "pwin kaynağı son satır 2026-09-24 — 73 gün önce" in satir
    veri["gate_sim"]["kaynak_son_satir"] = "2026-12-05"     # taze veri → ek yok
    assert "pwin kaynağı" not in build_summary(veri)


# --------------------------------------------------------------------------- BULGU-143-3
@pytest.mark.parametrize("n,ek", [(0, "0'ında"), (1, "1'inde"), (2, "2'sinde"), (3, "3'ünde")])
def test_143_3_bulunma_eki(tmp_path, n, ek):
    from nihai.notifier.daily_summary import _ai0_acceptance_line
    bugun = date(2026, 12, 6)
    yol = tmp_path / "history.csv"
    with yol.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_at"])
        w.writeheader()
        w.writerow({"run_at": "2026-11-01T23:30:00"})
        for k in range(n):
            w.writerow({"run_at": (datetime(2026, 12, 6, 12) - timedelta(days=k)).isoformat()})
    assert f"son 3 günün {ek} forward koşusu var" in _ai0_acceptance_line(yol, today=bugun)
