"""Tur-144 — panonun pwin hükümleri verinin yaşını söyler (BULGU-144-1, Tur-143 BULGU-143-2'nin kardeşi).

`prediction_tracker.report()` meta-kapı / P(win) hükümlerini pwin'li satırlardan kurar; pwin 2026-09-24'te kesildiği hâlde pano
(`/api/predictions/accuracy` ve `/api/forward-test` panelleri) hükmü güncelmiş gibi basıyordu.
"""
from __future__ import annotations

import re
from pathlib import Path

from nihai.execution import prediction_tracker as pt

HTML = Path(__file__).resolve().parents[1] / "nihai" / "web" / "web_dashboard.html"


def _satir(gun: str, pwin: str, hit: str = "1") -> dict:
    return {"logged_at": f"{gun}T15:00:00", "bar_ts": f"{gun} 15:00:00", "symbol": "TST", "interval": "1m",
            "direction": "UP", "confidence": "0.6", "hit": hit, "fwd_ret_pct": "0.1" if hit == "1" else "-0.1",
            "pwin": pwin, "pwin_side": "LONG" if pwin else "", "action": "LONG"}


def test_144_1_report_son_pwin_gunu():
    rows = [_satir("2026-09-23", "0.55"), _satir("2026-09-24", "0.45", "0"), _satir("2026-12-04", ""),
            _satir("2026-12-05", "nan"), _satir("2026-12-05", "1.7")]
    rep = pt.report(rows=rows)
    assert rep["pwin_son_satir"] == "2026-09-24"          # boş / NaN / [0,1] dışı satırlar sayılmaz
    assert pt.report(rows=[_satir("2026-12-04", "")])["pwin_son_satir"] is None


def test_144_1_pano_iki_panelde_yasi_basar():
    src = HTML.read_text(encoding="utf-8")
    # /api/predictions/accuracy paneli: hüküm satırlarının ardına uyarı (2 günden eskiyse)
    assert re.search(r"const pwYasN = d\.pwin_son_satir \?", src)
    assert "if (pwYasN != null && pwYasN >= 2 && (gateLine || pwinLine))" in src
    assert "meta-kapı ve P(win) hükümleri eski veriden: son pwin satırı" in src
    # /api/forward-test paneli: kapı kutusuna "Veri yaşı" satırı
    assert re.search(r"const fwYasN = rep\.pwin_son_satir \?", src)
    assert "if (gs && fwYasN != null && fwYasN >= 2)" in src and "kv('Veri yaşı'" in src
    # uyarı hükümden ÖNCE kurulmaz: accuracy panelinde birleştirmeden (el.innerHTML =) hemen önce
    i_uyari = src.index("const pwYasN = d.pwin_son_satir")
    i_birlestir = src.index("+ pwinLine;", i_uyari)
    assert src.rfind("let pwinLine = '';", 0, i_uyari) != -1 and i_uyari < i_birlestir


def test_144_1_ingilizce_sozluk():
    from tools import pano_i18n
    soz = pano_i18n.sozluk()
    for tr in ("meta-kapı ve P(win) hükümleri eski veriden: son pwin satırı {0} ({1} gün önce)", "Veri yaşı",
               "son pwin satırı {0} ({1} gün önce)"):
        assert tr in soz and soz[tr] != tr


def test_144_1_gece_ozeti_pwin_satirlarina_tarih(capsys):
    from research.forward_harness import _print_report
    ev = {"resolved": 100, "total": 100, "pending": 0, "symbols": 3, "days_span": 60, "first_logged": "a",
          "last_logged": "b", "hit_rate": None, "auc": {"pwin": 0.488}, "brier": {"pwin": 0.269}, "ece": {"pwin": 0.118},
          "pwin_son_satir": "2026-09-24", "verdict": {"label": "NO_EDGE", "text": "x"},
          "meta_gate": {"threshold": 0.45, "n_candidates": 10, "label": "INSUFFICIENT"}}
    try:
        _print_report(ev)
    except (KeyError, TypeError):
        pass
    out = capsys.readouterr().out
    assert "pwin     : AUC=0.488  Brier=0.269  ECE=0.118  (son satır 2026-09-24)" in out
    assert "aday n=10, son pwin satırı 2026-09-24)" in out


def test_144_1_gece_evaluate_alani_kopyalar(tmp_path, monkeypatch):
    """`forward_harness.evaluate()` rapordan seçili alanları kopyalar (Tur-138 dersi) — pwin_son_satir da taşınmalı."""
    from research import forward_harness as fh
    log = tmp_path / "predictions_log.csv"
    log.write_text("x\n", encoding="utf-8")
    rows = [_satir("2026-09-23", "0.55"), _satir("2026-09-24", "0.45", "0"), _satir("2026-12-04", "")]
    monkeypatch.setattr(fh.pt, "PRED_LOG", log)
    monkeypatch.setattr(fh.pt, "_read_log_rows", lambda *a, **k: rows)
    assert fh.evaluate()["pwin_son_satir"] == "2026-09-24"
