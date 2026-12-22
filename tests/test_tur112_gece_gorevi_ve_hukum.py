"""Tur-112 — gece görevinin ölümü, kardeş hükümler, SHORT fayda.

BULGU-112-1: deadman, proje kapalıyken (`logs/project.stopped`) GÜNLÜK kanıtın (gece görevinin yazdığı
`ai_learning_state.json`) bayatlığını da bastırıyordu. Gece görevi bayrağa bakmaz; 2-5 Kas'ta tek koşusu bitmedi,
öğrenme durumu 4.448 dk bayattı ve verdikt "PROJE_KAPALI" diyordu.
BULGU-112-2: `forward-harness.ps1` proje kapalıyken de seans kapısını uyguluyordu (gerekçesi canlı yazar; kapalıyken
yok) ve uyanışta başlayan koşu, makine Modern Standby'a dönünce askıya alınıp 4 sa süre sınırıyla öldürülüyordu.
BULGU-112-3: pano hükmü (`prediction_tracker.verdict`) örneklem ve Wilson kapısı olmadan sabit 3 puanla hüküm
veriyordu; gece raporunun hükmüyle (`forward_harness._verdict`) aynı veride çelişebiliyordu.
BULGU-112-4: `decision.decide` kapı-b faydasını SHORT adayda da LONG getirileriyle kuruyordu.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

KOK = Path(__file__).resolve().parents[1]


# ===================================================================== BULGU-112-1: deadman
def _yas(path: Path, saat: float) -> None:
    path.write_text("{}", encoding="utf-8")
    t = time.time() - saat * 3600
    os.utime(path, (t, t))


def test_proje_kapaliyken_gece_gorevi_bayatligi_alarmdir(monkeypatch, tmp_path):
    from nihai.notifier import deadman as DM
    monkeypatch.setattr(DM, "_market_open", lambda: False)
    veri, loglar = tmp_path / "data", tmp_path / "logs"
    veri.mkdir()
    loglar.mkdir()
    (loglar / "project.stopped").write_text("KAPATILDI", encoding="utf-8")
    for ad in ("predictions_log.csv", "state.json", "live_features_log.csv"):
        _yas(veri / ad, 500)                                      # canlı akış: kapalı projede BEKLENEN bayatlık
    _yas(veri / "ai_learning_state.json", 10)
    assert DM.check(data_dir=veri, log_dir=loglar)["verdict"] == "PROJE_KAPALI"
    _yas(veri / "ai_learning_state.json", 74)                     # 2-5 Kas olayının yaşı (4.448 dk)
    res = DM.check(data_dir=veri, log_dir=loglar)
    assert res["verdict"] == "BAYAT" and res["stale"] == ["ai_learning_state"]
    assert res["project_stopped"] is True
    metin = DM.alarm_metni(res)
    assert metin.startswith("Gece görevi tamamlanmıyor") and "Tahmin defteri" not in metin


def test_canli_akis_alarm_metni_degismedi(monkeypatch, tmp_path):
    from nihai.notifier import deadman as DM
    monkeypatch.setattr(DM, "_market_open", lambda: True)
    # Tur-131: seans-açılış kırpması (Tur-130 BULGU-130-23) GERÇEK saati okur; seans öncesi koşuda 0 dk verip
    # bayat dosyayı gizliyordu (duvar saatine bağlı test). Açık seans varsayımıyla tutarlı: kırpma yok.
    monkeypatch.setattr(DM, "_seans_acilisindan_dk", lambda: None)
    monkeypatch.setattr(DM, "_proje_kapali", lambda log_dir=None: False)
    _yas(tmp_path / "predictions_log.csv", 5)
    res = DM.check(data_dir=tmp_path)
    assert res["stale"] == ["predictions_log"]
    assert DM.alarm_metni(res).startswith("Kanıt akışı DURDU")


# ===================================================================== BULGU-112-2: gece görevi betiği
def _sahte_depo(tmp_path: Path):
    """Gerçek PowerShell + gerçek venv başlatıcısı; `nihai`/`research` sahte modüllerle (Tur-106 düzeneği)."""
    ps = shutil.which("powershell") or shutil.which("pwsh")
    venv = Path(sys.prefix)
    if ps is None or not (venv / "pyvenv.cfg").exists() or not (venv / "Scripts" / "python.exe").exists():
        pytest.skip("PowerShell ya da Windows venv başlatıcısı yok")
    kok = tmp_path / "depo"
    (kok / ".venv" / "Scripts").mkdir(parents=True)
    shutil.copy2(venv / "Scripts" / "python.exe", kok / ".venv" / "Scripts" / "python.exe")
    shutil.copy2(venv / "pyvenv.cfg", kok / ".venv" / "pyvenv.cfg")
    shutil.copy2(KOK / "forward-harness.ps1", kok / "forward-harness.ps1")
    for paket in ("nihai", "nihai/data", "nihai/notifier", "research"):
        (kok / paket).mkdir(parents=True, exist_ok=True)
        (kok / paket / "__init__.py").write_text("", encoding="utf-8")
    iz = "import pathlib, sys\npathlib.Path('izler.txt').open('a').write({ad!r} + ' ' + ' '.join(sys.argv[1:]) + '\\n')\n"
    (kok / "research" / "forward_harness.py").write_text(iz.format(ad="harness"), encoding="utf-8")
    (kok / "research" / "calibrate_forecast.py").write_text(iz.format(ad="kalibrasyon"), encoding="utf-8")
    (kok / "research" / "ileri_quant_portfoy.py").write_text(iz.format(ad="ileri"), encoding="utf-8")   # Tur-122
    (kok / "nihai" / "notifier" / "daily_summary.py").write_text(iz.format(ad="ozet"), encoding="utf-8")
    (kok / "nihai" / "data" / "market_calendar.py").write_text(
        "import pathlib, sys\n"
        "pathlib.Path('sorular.txt').open('a').write(' '.join(sys.argv[1:]) + '\\n')\n"
        "print(pathlib.Path('kalan.txt').read_text().strip())\n", encoding="utf-8")
    ortam = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    def kos(kalan: str):
        (kok / "kalan.txt").write_text(kalan, encoding="ascii")
        for ad in ("izler.txt", "sorular.txt", "logs/forward-harness.log"):
            (kok / ad).unlink(missing_ok=True)
        r = subprocess.run([ps, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                            str(kok / "forward-harness.ps1")], capture_output=True, text=True, timeout=180, env=ortam)
        oku = lambda ad: (kok / ad).read_text(encoding="utf-8-sig").splitlines() if (kok / ad).exists() else []  # noqa: E731
        return r.returncode, oku("izler.txt"), "\n".join(oku("logs/forward-harness.log")), oku("sorular.txt")

    return kok, kos


def test_proje_kapaliyken_gece_gorevi_seans_icinde_de_koşar_ve_uyku_engeli_tutar(tmp_path):
    kok, kos = _sahte_depo(tmp_path)
    tam = ["harness --resolve --snapshot --report", "kalibrasyon ", "ileri guncelle --en-az-gun 6",
           "ozet --calib --send"]
    (kok / "logs").mkdir(exist_ok=True)
    # bayrak YOKKEN seans açık (kapanışa 2 sa): eski davranış — atlanır
    kod, izler, gunluk, sorular = kos("7200")
    assert (kod, izler) == (0, []) and "ATLANDI" in gunluk and len(sorular) == 1
    # 4 Kas 19:04 olayı: proje KAPALI, seans açık → koşu ATLANMAZ, takvime sorulmaz bile
    (kok / "logs" / "project.stopped").write_text("KAPATILDI", encoding="utf-8")
    kod, izler, gunluk, sorular = kos("7200")
    assert (kod, izler, sorular) == (0, tam, [])
    assert "proje KAPALI: seans kapisi uygulanmadi" in gunluk and "BITTI" in gunluk
    # bosta-uyku engeli kuruldu (SetThreadExecutionState sıfırdan farklı döndü) ve banner'da raporlandı
    assert "uyku engeli acik" in gunluk


def test_betik_uyku_engelini_kaldirir_ve_bayragi_okur():
    s = (KOK / "forward-harness.ps1").read_text(encoding="utf-8-sig")
    assert "SetThreadExecutionState([uint32]2147483649)" in s           # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    assert "SetThreadExecutionState([uint32]2147483648)" in s           # ES_CONTINUOUS: kaldır
    assert s.index("[uint32]2147483649") < s.index("Get-SeansKalanSn {")  # kapanış beklemesinden ÖNCE kurulur
    assert "if (-not $SeansIcinde -and -not $projeKapali)" in s


# ===================================================================== BULGU-112-3: tek hüküm
def test_pano_ve_gece_raporu_ayni_hukmu_verir(monkeypatch):
    from nihai.execution import prediction_tracker as pt
    from research import forward_harness as fh
    monkeypatch.setattr(fh, "MIN_RESOLVED", 500)
    monkeypatch.setattr(fh, "MIN_DAYS", 10.0)
    monkeypatch.setattr(fh, "EDGE_PP", 3.0)
    for ev in ({"resolved": 220326, "days_span": 113.2, "hit_rate": 0.482, "hit_rate_excl_ties": 0.487,
                "tie_share": 0.0105},
               {"resolved": 100, "days_span": 30, "hit_rate": 0.53},
               {"resolved": 600, "days_span": 30, "hit_rate": 0.53},
               {"resolved": 5000, "days_span": 30, "hit_rate": 0.60},
               {"resolved": 5000, "days_span": 30, "hit_rate": 0.40},
               {"resolved": 0, "hit_rate": None}):
        a, b = pt.verdict(ev), fh._verdict(ev)
        assert (a["label"], a["text"], a["edge_pp"]) == (b["label"], b["text"], b["edge_pp"])
    canli = pt.verdict({"resolved": 220326, "days_span": 113.2, "hit_rate": 0.482, "hit_rate_excl_ties": 0.487,
                        "tie_share": 0.0105})
    assert canli["label"] == "NO_EDGE" and "ALTINDA" in canli["text"] and "~%50" not in canli["text"]
    assert canli["hit_rate"] == 0.487
    # eski pano hükmü n=100'de %53'ü "zayıf-pozitif sinyal" basıyordu (Wilson GA [0,43-0,63])
    assert pt.verdict({"resolved": 100, "days_span": 30, "hit_rate": 0.53})["label"] == "INSUFFICIENT"


def test_ozet_hukme_gun_araligini_gecirir(monkeypatch, tmp_path):
    from nihai.execution import prediction_tracker as pt
    log = tmp_path / "predictions_log.csv"
    log.write_text("x", encoding="utf-8")
    monkeypatch.setattr(pt, "PRED_LOG", log)
    rows = []
    for g in range(12):
        for i in range(60):
            ts = f"2026-07-{1 + g:02d}T14:{i:02d}:00"
            rows.append({"logged_at": ts, "symbol": "AAA", "interval": "1m", "bar_ts": ts, "direction": "LONG",
                         "confidence": "0.6", "price": "100", "resolved_at": ts, "hit": "1" if i % 2 else "0",
                         "fwd_ret_pct": "0.1" if i % 2 else "-0.1"})
    monkeypatch.setattr(pt, "_file_sig", lambda: ("tur112", len(rows)))
    monkeypatch.setattr(pt, "_read_log_rows", lambda: rows)
    pt._SUMMARY = None
    try:
        oz = pt.summary(force=True)
    finally:
        pt._SUMMARY = None
    assert oz["coverage"]["days_span"] >= 10
    assert oz["verdict"]["label"] != "INSUFFICIENT"               # gün kapısı coverage'dan okundu
    assert oz["verdict"] == pt.verdict(oz["report"], days_span=oz["coverage"]["days_span"])


def test_pano_karti_istemci_kurali_tasimaz():
    html = (KOK / "nihai/web/web_dashboard.html").read_text(encoding="utf-8")
    assert "const verdict = edge < 0.03" not in html               # kusurun ifadesi (üçüncü kopya)
    assert "const vd = d.verdict || {};" in html
    py = (KOK / "nihai/web/web_dashboard.py").read_text(encoding="utf-8")
    assert 'rep["verdict"] = ozet["verdict"]' in py


# ===================================================================== BULGU-112-4: SHORT fayda
def _ayna(closes: np.ndarray) -> np.ndarray:
    r = np.diff(np.log(closes))
    return closes[0] * np.exp(np.concatenate(([0.0], np.cumsum(-r))))


def test_short_fayda_ayna_seride_long_ile_ayni(monkeypatch):
    from nihai.ai import decision
    monkeypatch.setattr(decision, "_prior_from_state", lambda strategy, side=None: (0.62, 0.55, 0.69, "TEST", None))
    monkeypatch.setattr(decision, "_record_shadow", lambda *a, **k: None)
    rng = np.random.default_rng(3)
    # asimetrik seri: sık küçük yükseliş, seyrek büyük düşüş (yükselen piyasa çöküş kuyruğu)
    r = np.where(rng.random(250) < 0.9, 0.004, -0.03) + rng.normal(0, 0.002, 250)
    closes = 100 * np.exp(np.concatenate(([0.0], np.cumsum(r))))
    uzun = decision.decide("X", "tur112_test", {}, closes=closes, side_hint="LONG", persist=False)
    kisa = decision.decide("X", "tur112_test", {}, closes=_ayna(closes), side_hint="SHORT", persist=False)
    assert kisa.utility == pytest.approx(uzun.utility, abs=1e-9)
    # SHORT'un kazancı düşüş barlarının ortalaması olmalı (eski hesap yükselişleri kazanç sayıyordu)
    yanlis = decision.decide("X", "tur112_test", {}, closes=closes, side_hint="SHORT", persist=False)
    neg = -r[r < 0]
    assert f"*{float(np.mean(neg)):.4f} - " in next(e for e in yanlis.evidence if e.startswith("Kapı-b fayda"))
    assert any("SHORT taraf" in e for e in yanlis.evidence)
    assert not any("SHORT taraf" in e for e in uzun.evidence)


def test_taraf_bilinmiyorsa_ham_getiri_kalir(monkeypatch):
    from nihai.ai import decision
    monkeypatch.setattr(decision, "_prior_from_state", lambda strategy, side=None: (0.62, 0.55, 0.69, "TEST", None))
    monkeypatch.setattr(decision, "_record_shadow", lambda *a, **k: None)
    closes = np.array([100.0, 101.0, 99.0] * 30)
    d = decision.decide("X", "tur112_test", {}, closes=closes, persist=False)
    assert not any("SHORT taraf" in e for e in d.evidence)
