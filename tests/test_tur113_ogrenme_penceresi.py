"""Tur-113 — AI öğrenme penceresi, seans kümesi, kapı simülasyonlarının anlamlılığı.

BULGU-113-1: öğrenme durumu "son 5.000 SATIR"dan kuruluyordu; günlük 27 sembol × her dakika yazılırken bu tek seansa
büzülmüştü (14-15 Eki). Günlük isabet varyansı binomun 6,7 katı → prior bir günün gürültüsüydü (geçmiş 45 günün 5'inde
bir taraf kapı-a'yı `lo95 > 0,5` geçerdi). Pencere artık son 20 SEANS; tasarım etkisi seans ve bar kümesinin büyüğü.
BULGU-113-2: çok seanslı pencerede sürüklenme — bar düzeyi ADWIN gün etkisini sürüklenme sanar, seans ortalamalarında
ADWIN güçsüzdür (Bernstein aralık terimi) → iki yarı seans ortalamaları Welch t.
BULGU-113-3: `gate_sim`/`ai_gate_sim` hükmü farkın İŞARETİYDİ (H0'da yazı-tura) → seans-kümeli t kapısı.
"""
from __future__ import annotations

import csv
import random

import numpy as np
import pytest

from nihai.ai import learning as L
from nihai.execution import prediction_tracker as pt

ALANLAR = ["logged_at", "symbol", "interval", "bar_ts", "direction", "action", "resolved_at", "hit",
           "pwin", "pwin_side", "fwd_ret_pct"]


@pytest.fixture
def log(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "PRED_LOG", tmp_path / "predictions_log.csv")
    monkeypatch.setattr(L, "LEARNING_STATE", tmp_path / "ai_learning_state.json")
    monkeypatch.delenv("AI_LEARNING_SEANS", raising=False)

    def yaz(satirlar):
        with L.PRED_LOG.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ALANLAR)
            w.writeheader()
            for gun, i, hit in satirlar:
                ts = f"2026-{gun // 28 + 6:02d}-{gun % 28 + 1:02d}T{13 + (i // 3600):02d}:{(i // 60) % 60:02d}:{i % 60:02d}"
                w.writerow({"logged_at": ts, "symbol": "S", "interval": "1m", "bar_ts": ts, "direction": "LONG",
                            "action": "LONG", "resolved_at": ts, "hit": str(hit), "pwin": "", "pwin_side": "",
                            "fwd_ret_pct": ""})
    return yaz


# ===================================================================== BULGU-113-1: seans penceresi
def test_pencere_satir_degil_seans(log, monkeypatch):
    log([(g, i, i % 2) for g in range(30) for i in range(40)])
    st = L.update_from_predictions(persist=False)
    assert (st["seans"], st["seans_n"]) == (20, 20)
    assert st["strategies"]["GLOBAL"]["n"] == 20 * 40 and st["strategies"]["GLOBAL"]["n_seans"] == 20
    assert st["pencere"][1] > st["pencere"][0]
    monkeypatch.setenv("AI_LEARNING_SEANS", "5")
    assert L.update_from_predictions(persist=False)["strategies"]["GLOBAL"]["n"] == 5 * 40
    assert L.update_from_predictions(persist=False, seans=0)["strategies"]["GLOBAL"]["n"] == 30 * 40


def test_tek_sansli_gun_prior_olmaz(log):
    """19 seans %48 (300 satır) + son seans %60 (3.000 satır). Eski pencere (≈ son seans) kapı-a'yı geçerdi."""
    satirlar = [(g, i, int(i % 25 < 12)) for g in range(19) for i in range(300)]
    satirlar += [(19, i, int(i % 5 < 3)) for i in range(3000)]
    log(satirlar)
    tek = L.update_from_predictions(persist=False, seans=1)["strategies"]["LONG"]
    # Kusurun kaydı Tur-113'te `lo95 > 0,5` idi (bir günün gürültüsü "kenar"). Tur-131 (BULGU-131-O3): tek seans = tek
    # gün kümesi → tasarım etkisi n (tek bağımsız gözlem) → tek pencere bile artık kapı-a'yı geçemez.
    assert tek["lo95"] < 0.5 and tek["deff"] == pytest.approx(3000.0)
    st = L.update_from_predictions(persist=False)["strategies"]["LONG"]
    assert st["n_seans"] == 20 and st["lo95"] < 0.5 < st["hi95"]   # gün etkisi aralığa girer
    assert st["deff"] > 5


def test_tek_seansta_bar_kumesi_alt_sinirdir(log):
    """Tek seanslık yeni defterde seans kümesi tanımsız (1 küme → 1); Tur-111'in bar düzeltmesi korunur."""
    rng = np.random.default_rng(4)
    satirlar = []
    for b in range(150):                                            # 150 bar × 20 satır, bar başına ortak şok
        pb = np.clip(0.48 + rng.normal(0, 0.2), 0, 1)
        satirlar += [(0, b * 60 + 0, int(rng.random() < pb)) for _ in range(20)]
    log(satirlar)
    st = L.update_from_predictions(persist=False)["strategies"]["GLOBAL"]
    assert st["n_seans"] == 1 and st["deff"] > 1.5


# ===================================================================== BULGU-113-2: seans sürüklenmesi
def _seanslar(seed, kayma=0.0, g=20, m=2000, gun_sd=0.026):
    rng = np.random.default_rng(seed)
    hits, gunler = [], []
    for d in range(g):
        p = 0.48 + rng.normal(0, gun_sd) + (kayma if d >= g // 2 else 0.0)
        hits += (rng.random(m) < p).astype(int).tolist()
        gunler += [f"g{d:02d}"] * m
    return hits, gunler


def test_seans_driftı_gun_etkisinde_yanilmaz_gercek_kaymayi_yakalar():
    yanlis = sum(L.drift_testi_seans(*_seanslar(s))["drift"] for s in range(40))
    assert yanlis <= 2                                              # α = %1
    yakalanan = sum(L.drift_testi_seans(*_seanslar(100 + s, kayma=-0.08))["drift"] for s in range(20))
    assert yakalanan >= 18


def test_adwin_seans_ortalamasinda_gucsuz():
    """Neden yeni test: ADWIN 20 seans ortalamasında %100→%0 kırılmayı bile göremez (Bernstein aralık terimi ≈1,07).
    (Bar düzeyinde gün etkisine kanması ölçüldü: gün etkili H0'da 24/40 — rapor §2.)"""
    tam = [1] * 70 + [0] * 70
    gun = [f"g{i // 7:02d}" for i in range(140)]
    assert L.drift_testi(tam, gun)["drift"] is False                 # güçsüz (sabit cevap)
    assert L.drift_testi_seans(tam, gun)["drift"] is True


def test_az_seansta_drift_olculemez():
    d = L.drift_testi_seans([1, 0, 1, 0] * 8, [f"g{i // 4}" for i in range(32)])
    assert d["drift"] is False and d["olculemedi"] is True and d["n_sinanan"] == 8


def test_ogrenme_durumu_seans_driftini_kullanir(log):
    log([(g, i, int(g < 10)) for g in range(20) for i in range(7)])
    st = L.update_from_predictions(persist=False)
    assert st["drift"]["yontem"] == "seans_welch" and st["drift"]["drift"] is True and st["retrain_candidate"]
    assert "pencere: son 20 seans" in L.learning_report(st)


# ===================================================================== BULGU-113-3: kapı simülasyonları
def _kapi_satirlari(seed, ayrim=0.0, g=10, m=60, gun_sd=0.5):
    """Gün etkisi (getiri) + günden güne kayan model çıktısı (pwin) — canlıdaki yapı; ayrim=0 → H0."""
    rng = random.Random(seed)
    rows = []
    for d in range(g):
        etki = rng.gauss(0, gun_sd)
        kayma = rng.uniform(-0.3, 0.3)
        for _ in range(m):
            p = min(max(rng.random() * 0.4 + 0.25 + kayma, 0.0), 1.0)
            ret = etki + rng.gauss(0, 1.0) + (ayrim if p >= 0.45 else -ayrim)
            rows.append({"pwin": f"{p:.4f}", "pwin_side": "LONG", "direction": "+", "fwd_ret_pct": f"{ret:.5f}",
                         "bar_ts": f"2026-07-{d + 1:02d} 14:00:00"})
    return rows


def test_gate_sim_h0da_hukum_vermez():
    etiketler = [pt.gate_sim(_kapi_satirlari(s), threshold=0.45, min_side=30)["label"] for s in range(60)]
    assert sum(e != "NEUTRAL" for e in etiketler) <= 9             # ölçülen 6/60; eski kural: 60/60 HELPS ya da HURTS
    # seans bilinmeseydi (satır kümesi) gün etkisi farka sızar → çok daha sık yanlış hüküm (ölçülen 31/60)
    satir = 0
    for s in range(60):
        pairs = pt._pwin_pairs(_kapi_satirlari(s))
        satir += pt.gate_sim([], threshold=0.45, min_side=30, pairs=pairs)["label"] != "NEUTRAL"
    assert satir >= 20


def test_gate_sim_gercek_ayrimi_ve_esigi_raporlar():
    gs = pt.gate_sim(_kapi_satirlari(1, ayrim=0.6), threshold=0.45, min_side=30)
    assert gs["label"] == "GATE_HELPS" and gs["n_kume"] == 10 and gs["t_kume"] > gs["t_esik"] > 2
    assert "seans-kümeli t=" in gs["text"]
    ters = pt.gate_sim(_kapi_satirlari(2, ayrim=-0.6), threshold=0.45, min_side=30)
    assert ters["label"] == "GATE_HURTS" and "META_GATE=shadow" in ters["text"]
    az = pt.gate_sim(_kapi_satirlari(3, ayrim=0.6, g=3, m=200), threshold=0.45, min_side=30)
    assert az["label"] == "INSUFFICIENT" and az["n_kume"] == 3


def test_ai_gate_sim_ayni_kapidan_gecer():
    def satirlar(seed, ayrim):
        rng = random.Random(seed)
        out = []
        for d in range(10):
            etki = rng.gauss(0, 0.5)
            for k in range(80):
                veto = k % 2
                out.append({"ai_veto": str(veto), "ai_side": "LONG", "direction": "+",
                            "fwd_ret_pct": f"{etki + rng.gauss(0, 1) + (ayrim if veto == 0 else -ayrim):.5f}",
                            "bar_ts": f"2026-07-{d + 1:02d} 14:00:00"})
        return out
    assert pt.ai_gate_sim(satirlar(5, 0.0))["label"] == "NEUTRAL"
    assert pt.ai_gate_sim(satirlar(6, 0.6))["label"] == "AI_GATE_HELPS"


# ===================================================================== pano: motorun okuduğu durum
def test_pano_ogrenme_ucu_varsayilanda_kayitli_durumu_gosterir(monkeypatch):
    from nihai.web import api_extra
    monkeypatch.setattr(L, "load_state", lambda: {"strategies": {"GLOBAL": {"n": 7}}, "kayitli": True})

    cagrilar: list = []                     # uç istisnayı `_safe` ile yuttuğu için çağrı KAYITLA yakalanır
    monkeypatch.setattr(L, "update_from_predictions", lambda **kw: cagrilar.append(kw) or {"onizleme": 1})
    assert api_extra.ai_learning()["state"]["kayitli"] is True
    assert cagrilar == []                    # varsayılan pano isteği yeniden hesaplamaz
    cagri = {}
    monkeypatch.setattr(L, "update_from_predictions", lambda **kw: cagri.setdefault("kw", kw) and {"onizleme": 1})
    api_extra.ai_learning(tail=1000)
    assert cagri["kw"]["tail_n"] == 1000 and cagri["kw"]["persist"] is False


def test_rapor_meta_kapiya_seans_anahtarlarini_gecirir():
    rows = _kapi_satirlari(7)
    for r in rows:
        r.update(resolved_at="2026-07-20T00:00:00", hit="1", symbol="S", interval="1m", confidence="0.5")
    mg = pt.report(rows)["meta_gate"]
    assert mg["n_kume"] == 10                                      # satır kümesi olsaydı 600
