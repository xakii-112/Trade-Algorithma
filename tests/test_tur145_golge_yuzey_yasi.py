"""Tur-145 — gölge terfi yüzeylerinin veri yaşı (BULGU-145-1; Tur-143/144 dersinin üçüncü yüzeyi).

13 gölge yüzeyin üçü (meta-kapı p_win, nöral gölge p_win, iç-AI veto) 2026-09-24'ten beri veri almıyor; `shadow_promote` etiketleri
(INVERTED/INSUFFICIENT) o güne aitti ama gece özeti "Gölge terfi (13 yüzey): …" satırını tarihsiz basıyordu.
"""
from __future__ import annotations


def _satir(gun: str, *, pwin: str = "", conf_bar: str = "0.6", hit: str = "1") -> dict:
    return {"logged_at": f"{gun}T15:00:00", "bar_ts": f"{gun} 15:00:00", "symbol": "TST", "interval": "1m",
            "direction": "UP", "dir_bar": "UP", "conf_bar": conf_bar, "confidence": "0.6", "hit": hit,
            "fwd_ret_pct": "0.1" if hit == "1" else "-0.1", "pwin": pwin, "pwin_side": "LONG" if pwin else "",
            "action": "LONG"}


def test_145_1_yuzey_son_gunu_ve_havuz_son_gunu():
    from research import shadow_promote as sp
    rows = [_satir("2026-09-23", pwin="0.6"), _satir("2026-09-24", pwin="0.4", hit="0")]
    rows += [_satir(f"2026-12-0{g}", hit=str(g % 2)) for g in range(1, 5)]
    rep = sp.run(rows)
    assert rep["son_gun"] == "2026-12-04"
    assert rep["surfaces"]["meta_pwin"]["son_gun"] == "2026-09-24"
    assert rep["surfaces"]["conf_bar"]["son_gun"] == "2026-12-04"


def test_145_1_ozet_eski_yuzeyleri_adiyla_yazar():
    from nihai.notifier.daily_summary import _eski_yuzeyler, build_summary
    yuz = {"meta_pwin": {"name": "Meta-kapı p_win", "label": "INVERTED", "son_gun": "2026-09-24"},
           "conf_bar": {"name": "Bar güveni", "label": "INVERTED", "son_gun": "2026-12-04"},
           "ai_veto": {"name": "İç-AI veto yok", "label": "INSUFFICIENT", "son_gun": None}}
    assert _eski_yuzeyler(yuz, "2026-12-04") == ["Meta-kapı p_win 2026-09-24"]
    assert _eski_yuzeyler(yuz, None) == []
    yuz["conf_bar"]["son_gun"] = "2026-12-03"                 # 1 gün geride → eşik (STALE_DAYS=2) altında, eski değil
    assert _eski_yuzeyler(yuz, "2026-12-04") == ["Meta-kapı p_win 2026-09-24"]
    metin = build_summary({"today": "2026-12-06", "services": {},
                           "shadow_promote": {"surfaces": yuz, "promote": [], "son_gun": "2026-12-04",
                                              "generated_at": "2026-12-05T23:30:00"}})
    assert "  → eski veriden (son seans günü): Meta-kapı p_win 2026-09-24" in metin
    taze = build_summary({"today": "2026-12-06", "services": {},
                          "shadow_promote": {"surfaces": {"conf_bar": yuz["conf_bar"]}, "promote": [],
                                             "son_gun": "2026-12-04", "generated_at": "2026-12-05T23:30:00"}})
    assert "eski veriden" not in taze


def test_145_1_cli_satiri_son_gunu_basar(capsys):
    from research import shadow_promote as sp
    rows = [_satir("2026-09-23", pwin="0.6"), _satir("2026-09-24", pwin="0.4", hit="0"), _satir("2026-12-04")]
    rep = sp.run(rows)
    sp._print(rep)
    out = capsys.readouterr().out
    assert "son=2026-09-24)" in out and "son=2026-12-04)" in out
