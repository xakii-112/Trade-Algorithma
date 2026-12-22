"""Tur-110 — hesaplama/tahmin/analiz denetiminin kilitleri.

BULGU-110-1: gölge kasaların imleci (`motor.json`) kesintiyi biliyordu ama işlenen pencere tahmin servisinin 220 barıydı
→ 220 dakikadan uzun kesintide imleç ile pencere başı arasındaki barlar SESSİZCE atlanıyordu; stop fitili o aralıktaysa
pozisyon açık kalıyor ya da haftalar sonraki ilk bardan kapanıyordu. Artık pencere sağlayıcıdan imlece kadar uzatılır,
yetmezse tam günler günlük barla işlenir.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from nihai.execution import golge_kasalar as G
from nihai.signals.strategy import Signal, SignalAction

KOK = Path(__file__).resolve().parents[1]
SEMBOL = "AAA"


def _barlar(n: int, bas: str, fiyat: float = 100.0, ozel: dict | None = None) -> pd.DataFrame:
    idx = pd.date_range(bas, periods=n, freq="1min")             # saat dilimsiz = UTC (sistem sözleşmesi)
    df = pd.DataFrame({"open": fiyat, "high": fiyat + 0.1, "low": fiyat - 0.1, "close": fiyat,
                       "volume": 1000.0}, index=idx)
    for i, low in (ozel or {}).items():
        df.iloc[i, df.columns.get_loc("low")] = low
    return df


def _motor(monkeypatch, tmp_path, aday_bari) -> G.Motor:
    def aday(symbol, df, shared=None):
        if df.index[-1] != aday_bari:
            return None
        return Signal(SignalAction.LONG, SEMBOL, 100.0, 99.0, 103.0, reasons=["test"],
                      metadata={"strategy": "EventBreakout"})
    monkeypatch.setattr(G, "aday", aday)
    monkeypatch.setattr(G, "olc", lambda symbol, df, sig, shared=None, *, conf_bar=None: G.Olcum())
    return G.Motor(kok=tmp_path, bakiye=1_000_000.0)


def _yuru(m, df):
    for k in range(len(df)):
        m.bar_isle(SEMBOL, df.iloc[: k + 1], simdi=(df.index[k] + pd.Timedelta(seconds=61)).to_pydatetime())


def _islemler(kok: Path) -> list[dict]:
    p = kok / "islemler.csv"
    if not p.exists():
        return []
    with p.open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["kasa"] == "kontrol"]


def _sim(df):
    return (df.index[-1] + pd.Timedelta(seconds=61)).to_pydatetime()


def test_gun_ici_uzun_kesintide_atlanan_stop_fitili_telafi_edilir(monkeypatch, tmp_path):
    """Pozisyon 10:02 ET'de açık; süreç 10:04'te durdu, 15:00'te 220 barlık pencereyle döndü. Stop (99) 10:50'deki
    barda delinmişti. Eskiden pencere yalnız 14:59-15:01'i görürdü → pozisyon AÇIK kalırdı."""
    tam = _barlar(303, "2026-09-28 14:00", ozel={50: 98.0})        # 14:50 UTC = 10:50 ET
    m = _motor(monkeypatch, tmp_path, tam.index[1])
    _yuru(m, tam.iloc[:4])
    assert len(m.kasalar["kontrol"].portfoy.open_positions) == 1
    pencere = tam.iloc[300:303]

    eski = G.Motor(kok=tmp_path, bakiye=1_000_000.0)                # getir yok = eski davranış (kusurun kaydı)
    G.Motor.bar_isle(eski, SEMBOL, pencere, simdi=_sim(pencere))
    assert len(eski.kasalar["kontrol"].portfoy.open_positions) == 1 and _islemler(tmp_path) == []

    _yuru(_motor(monkeypatch, tmp_path / "y", tam.index[1]), tam.iloc[:4])
    yeni = G.Motor(kok=tmp_path / "y", bakiye=1_000_000.0)
    istek = []

    def getir(iv, n):
        istek.append((iv, n))
        return tam.iloc[:303].tail(n)
    yeni.bar_isle(SEMBOL, pencere, simdi=_sim(pencere), getir=getir)
    r, = _islemler(tmp_path / "y")
    assert r["tetik"] == "STOP" and r["cikis_zamani"] == "2026-09-28T10:50" and float(r["cikis"]) < 99.0
    assert istek[0][0] == "1m" and istek[0][1] >= 297                # 14:03 → 15:02 UTC arası dakikalar


def test_gunleri_asan_kesintide_tam_gun_gunluk_barla(monkeypatch, tmp_path):
    """Kesinti 28 Eyl 10:04 ET → 30 Eyl; 1m sağlayıcı yalnız 30 Eyl'i veriyor. 29 Eyl'in günlük dibi (98) stopu deler
    → STOP 29 Eyl 15:59 etiketiyle; bugünün (30 Eyl) günlük barı kullanılmaz."""
    monkeypatch.setattr("nihai.risk.temettu.kurumsal_takvim", lambda *_a: ({}, {}))      # Tur-204: ağsız takvim
    ilk = _barlar(4, "2026-09-28 14:00")
    m = _motor(monkeypatch, tmp_path, ilk.index[1])
    _yuru(m, ilk)
    assert len(m.kasalar["kontrol"].portfoy.open_positions) == 1
    pencere = _barlar(3, "2026-09-30 14:00")
    gunler = pd.DatetimeIndex(["2026-09-29 04:00", "2026-09-30 04:00"])   # ET gece yarısı (UTC)
    gd = pd.DataFrame({"open": [100.0, 100.0], "high": [100.5, 100.5], "low": [98.0, 90.0], "close": [99.5, 100.0],
                       "volume": 1e6}, index=gunler)
    yeni = G.Motor(kok=tmp_path, bakiye=1_000_000.0)
    yeni.bar_isle(SEMBOL, pencere, simdi=_sim(pencere),
                  getir=lambda iv, n: gd if iv == "1d" else pencere.tail(n))
    r, = _islemler(tmp_path)
    assert r["tetik"] == "STOP" and r["cikis_zamani"] == "2026-09-29T15:59"
    assert pd.Timestamp(yeni._son_bar[SEMBOL]) == pencere.index[-1]


def test_kisa_kesintide_ek_istek_yok(monkeypatch, tmp_path):
    """Pencere imlece ulaşıyorsa (olağan çalışma) sağlayıcıya ek istek ATILMAZ — yük değişmez."""
    tam = _barlar(30, "2026-09-28 14:00")
    m = _motor(monkeypatch, tmp_path, tam.index[1])
    istek = []
    for k in range(len(tam)):
        m.bar_isle(SEMBOL, tam.iloc[: k + 1], simdi=_sim(tam.iloc[: k + 1]),
                   getir=lambda iv, n: istek.append(iv) or tam)
    assert istek == []


def test_tahmin_servisi_kasaya_saglayiciyi_gecirir():
    kaynak = (KOK / "nihai/execution/live_predict_service.py").read_text(encoding="utf-8")
    assert "lambda iv, n, _s=symbol: prov.get_bars(_s, iv, lookback_bars=n)" in kaynak
    g = (KOK / "nihai/execution/golge_kasalar.py").read_text(encoding="utf-8")
    assert "m.bar_isle(symbol, df, shared, conf_bar=conf_bar, getir=getir)" in g


# ===================================================================== BULGU-110-2: hüküm ↔ başlık çelişkisi
def test_forward_hukmu_anlamli_ama_pratik_esik_alti_sapmayi_adiyla_soyler():
    from research import forward_harness as fh
    canli = {"resolved": 220326, "hit_rate": 0.482, "hit_rate_excl_ties": 0.487, "tie_share": 0.01,
             "days_span": 113.2}
    v = fh._verdict(canli)
    assert v["label"] == "NO_EDGE"
    assert "ALTINDA" in v["text"] and "pratik eşik" in v["text"] and "İsabet ~%50" not in v["text"]
    kucuk = dict(canli, resolved=2000)                       # GA 0,5'i içeriyor → eski metin
    assert fh._verdict(kucuk)["text"].startswith("İsabet ~%50")


# ===================================================================== BULGU-110-3: kapalı proje = arıza değil
def test_gunluk_ozet_kapali_projeyi_ariza_diye_yazmaz(monkeypatch):
    from datetime import datetime

    from nihai.ai import reasoner
    olgu = {"live_features_today": 0, "live_features_day": "2026-10-30"}
    simdi = datetime(2026, 11, 1, 12, 0)
    assert "kayıt servisi durmuş olabilir" in " ".join(reasoner._dikkat_lines(olgu, None, simdi))
    olgu["proje_kapali"] = True
    uyari = " ".join(reasoner._dikkat_lines(olgu, None, simdi))
    assert "operatörce KAPATILDI" in uyari and "durmuş olabilir" not in uyari
    monkeypatch.setattr("nihai.notifier.deadman._proje_kapali", lambda *a, **k: True)
    assert reasoner.gather_facts()["proje_kapali"] is True
