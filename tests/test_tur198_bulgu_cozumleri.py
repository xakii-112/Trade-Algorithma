"""Tur-198 — risk envanterinin açık bulguları: N3 (sağlam R), N13 (zaman sözleşmesi), N22 (kovalama ölçümü),
N4 (çözüm kaynağı), R6 (meta kapı kapsam dışı), R14 (yutulan hata sayacı)."""
from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nihai import zaman_sozlesmesi as zs

# ---------------------------------------------------------------------------
# N3 — R istatistikleri minik riskli işlemlerin esiriydi
# ---------------------------------------------------------------------------


def _islem(pnl: float, risk: float) -> dict:
    return {"realized_pnl": f"{pnl:.2f}", "risk_dollars": f"{risk:.2f}", "r_multiple": f"{pnl / risk:.3f}",
            "symbol": "X", "strategy": "S", "exit_trigger": "STOP"}


def test_n3_tek_minik_riskli_islem_ham_ortalamayi_surukler_saglam_uclu_surukmez():
    from research.postmortem import R_KIRP, compute_metrics, r_ozeti
    normal = [_islem(-100.0, 100.0) for _ in range(9)] + [_islem(200.0, 100.0)]
    uc = _islem(-154.47, 1.0)                       # aykırı işlem deseni: minik risk, dev −R
    r0, r1 = r_ozeti(normal), r_ozeti(normal + [uc])
    assert r0["ortalama"] == pytest.approx(-0.7)
    assert r1["ortalama"] < -14                     # ham ortalama tek işlemle çöküyor
    assert r1["ortanca"] == pytest.approx(-1.0)
    assert r1["dolar_agirlikli"] == pytest.approx((-900 + 200 - 154.47) / 1001.0)
    assert r1["kirpilmis"] == pytest.approx((-9 + 2 - R_KIRP) / 11)
    assert (r1["uc"], r1["kucuk_risk"]) == (1, 1)
    m = compute_metrics(normal + [uc], equity=[])
    assert m["avg_r"] == pytest.approx(r1["ortalama"]) and m["r"] == r1    # eski anahtar korunur


def test_n3_r_ozeti_bos_ve_bozuk_hucreler():
    from research.postmortem import r_ozeti
    assert r_ozeti([])["n"] == 0
    bozuk = [{"r_multiple": "", "realized_pnl": "1", "risk_dollars": "1"},
             {"r_multiple": "nan", "realized_pnl": "1", "risk_dollars": "1"},
             {"r_multiple": "2", "realized_pnl": "2", "risk_dollars": "0"}]
    r = r_ozeti(bozuk)
    assert r["n"] == 1 and r["ortalama"] == 2.0 and r["dolar_agirlikli"] == 0.0   # risk 0 → ağırlıklıya girmez
    # negatif/sıfır risk ağırlıklı ortalamaya ve küçük-risk sayımına GİRMEZ (yalnız R ortalamasına girer)
    karisik = [_islem(-100.0, 100.0), {"r_multiple": "1", "realized_pnl": "50", "risk_dollars": "-50"}]
    r2 = r_ozeti(karisik)
    assert r2["dolar_agirlikli"] == pytest.approx(-1.0) and r2["kucuk_risk"] == 0 and r2["n"] == 2


def test_n3_rapor_saglam_satirlari_basar():
    from research.postmortem import render_markdown
    md = render_markdown([_islem(-100.0, 100.0), _islem(-154.47, 1.0)], [], "all")
    for parca in ("Ortalama R (ham", "R ortancası", "Dolar ağırlıklı R", "Kırpılmış ort. R"):
        assert parca in md


# ---------------------------------------------------------------------------
# N13 — karışık saat dilimleri: tek sözleşme + tek dönüştürücü
# ---------------------------------------------------------------------------


def test_n13_utc_donusumu_her_sozlesmede():
    yaz = "2026-07-01T09:36:00"
    assert zs.utc(yaz, zs.ET) == datetime(2026, 7, 1, 13, 36, tzinfo=UTC)          # EDT −4
    assert zs.utc("2026-12-03T12:44:55", zs.ET) == datetime(2026, 12, 3, 17, 44, 55, tzinfo=UTC)   # EST −5
    assert zs.utc("2026-12-18 20:42:00", zs.UTC_NAIVE) == datetime(2026, 12, 18, 20, 42, tzinfo=UTC)
    assert zs.utc("2026-12-18T20:43:51+00:00", zs.UTC_TZ) == datetime(2026, 12, 18, 20, 43, 51, tzinfo=UTC)
    yerel = datetime(2026, 12, 18, 23, 44, 27)
    assert zs.utc(yerel.isoformat(), zs.YEREL) == yerel.astimezone(UTC)
    assert zs.utc("bozuk", zs.ET) is None and zs.utc(None, zs.ET) is None and zs.utc(float("nan"), zs.ET) is None
    assert zs.utc("2026-12-18T10:00:00-05:00", zs.YEREL) == datetime(2026, 12, 18, 15, tzinfo=UTC)  # etikete güven
    assert zs.utc("2026-12-18T10:00:00+00:00", zs.ET) == datetime(2026, 12, 18, 10, tzinfo=UTC)     # ET'de de
    assert zs.utc("2026-12-18T10:00:00+03:00", zs.UTC_NAIVE) == datetime(2026, 12, 18, 7, tzinfo=UTC)
    with pytest.raises(ValueError):
        zs.utc(yaz, "PST")


def test_n13_ayni_olay_iki_defterde_ayni_ana_iner():
    """Risk envanterinin örneği: AMD açılışı karar günlüğünde 20:44:56 (yerel), trades.csv'de 12:44:55 (ET)."""
    et = zs.utc("2026-12-03T12:44:55", zs.SOZLESME[("trades.csv", "entry_time")])
    assert et is not None
    yerel_metin = et.astimezone().replace(tzinfo=None).isoformat()      # bu makinenin yerel duvar saati
    yerel = zs.utc(yerel_metin, zs.SOZLESME[("log:decision_log_*.txt", "satır başı")])
    assert yerel == et


def test_n13_sutun_utc_kayitsiz_alanda_tahmin_etmez():
    s = pd.Series(["2026-12-18 20:42:00"])
    assert zs.sutun_utc("predictions_log.csv", "bar_ts", s).iloc[0] == datetime(2026, 12, 18, 20, 42, tzinfo=UTC)
    with pytest.raises(KeyError):
        zs.sutun_utc("predictions_log.csv", "bilinmeyen", s)


def test_n13_denetim_listesindeki_her_alan_sozlesmede_kayitli():
    for k in zs.DENETIM:
        assert k in zs.SOZLESME
    assert set(zs.SOZLESME.values()) <= set(zs.DILIMLER)


def _mtime(p, t: datetime) -> None:
    os.utime(p, (t.timestamp(), t.timestamp()))


def test_n13_denetim_uyumlu_gelecek_ve_eski_satiri_ayirir(tmp_path):
    data, logs = tmp_path / "data", tmp_path / "logs"
    data.mkdir()
    logs.mkdir()
    an = datetime(2026, 12, 18, 16, 35, 52, tzinfo=UTC)
    # equity_curve ET ile doğru yazılmış → UYUMLU
    (data / "equity_curve.csv").write_text("timestamp,equity\n2026-12-18T11:35:52,20000.04\n", encoding="utf-8")
    _mtime(data / "equity_curve.csv", an)
    # ai_decisions etiketli UTC ama damga yazımdan 3 saat SONRA → sözleşme kesin yanlış
    (data / "ai_decisions.jsonl").write_text(json.dumps({"ts": "2026-12-18T19:35:52+00:00"}) + "\n", encoding="utf-8")
    _mtime(data / "ai_decisions.jsonl", an)
    # predictions_log: son satır 2 saat eski (yeniden yazım ya da kayma) → ESKI_SATIR
    (data / "predictions_log.csv").write_text("logged_at,symbol\n" + (an - timedelta(hours=2)).astimezone()
                                               .replace(tzinfo=None).isoformat(timespec="seconds") + ",AAPL\n",
                                               encoding="utf-8")
    _mtime(data / "predictions_log.csv", an)
    (logs / "decision_log_2026_12_18.txt").write_text(
        an.astimezone().strftime("%Y-%m-%d %H:%M:%S") + " | SKIP | X\n", encoding="utf-8")
    _mtime(logs / "decision_log_2026_12_18.txt", an)
    sonuc = {r["dosya"]: r for r in zs.denetle(data, logs)}
    assert sonuc["equity_curve.csv"]["durum"] == "UYUMLU"
    assert sonuc["ai_decisions.jsonl"]["durum"] == "GELECEK" and sonuc["ai_decisions.jsonl"]["fark_saat"] == -3.0
    assert sonuc["predictions_log.csv"]["durum"] == "ESKI_SATIR"
    assert sonuc["log:decision_log_*.txt"]["durum"] == "UYUMLU"
    assert sonuc["audit_chain.jsonl"]["durum"] == "YOK"
    satir = zs.ozet_satiri(list(sonuc.values()))
    assert satir.startswith("Zaman sözleşmesi: 3/4 defterde ihlal yok") and "ai_decisions.jsonl:ts GELECEK" in satir
    assert "ESKI_SATIR" not in satir and "(bilgi): predictions_log.csv" in satir      # Tur-204: ihlal değil, bilgi


def test_n13_buyuk_dosyada_yalniz_kuyruk_okunur_ve_yarim_ilk_satir_atilir(tmp_path):
    p = tmp_path / "live_features_log.csv"
    govde = "".join(f"2026-12-18T10:{i % 60:02d}:00,AAPL\n" for i in range(5000))
    p.write_text("logged_at,symbol\n" + govde + "2026-12-18T23:45:52,MSFT\n", encoding="utf-8")
    assert p.stat().st_size > 65536
    assert zs._son_deger(p, "logged_at") == "2026-12-18T23:45:52"
    assert zs._son_deger(p, "yok") is None
    q = tmp_path / "duz.txt"
    q.write_text("".join("A" * 100 + "\n" for _ in range(1000)), encoding="utf-8")   # 101 bayt satır: sınır satırı böler
    kuyruk = zs._kuyruk(q)
    assert kuyruk and all(len(x) == 100 for x in kuyruk)


def test_n13_postmortem_suresi_ET_damgasini_dogru_pencereler(tmp_path, monkeypatch):
    from research import postmortem as PM
    simdi_et = datetime.now(UTC).astimezone(zs._NY).replace(tzinfo=None)
    satir = lambda t: f"{t.isoformat(timespec='seconds')},X,stock,LONG,S,{t.isoformat()},1,1,1,1,1,1,1,,,STOP,,"  # noqa: E731
    baslik = ("exit_time,symbol,asset_type,side,strategy,entry_time,entry_price,exit_price,quantity,risk_dollars,"
              "planned_rr,realized_pnl,r_multiple,mae_pct,mfe_pct,exit_trigger,sector,nlv_after\n")
    yol = tmp_path / "trades.csv"
    # 11 saat önce kapanan işlem (ET) "12h" penceresinin İÇİNDEDİR; yerel saatle kıyas onu (TR=ET+8) dışarıda bırakıyordu
    yol.write_text(baslik + satir(simdi_et - timedelta(hours=11)) + "\n" + satir(simdi_et - timedelta(hours=13)) + "\n",
                   encoding="utf-8")
    monkeypatch.setattr(PM, "TRADES_CSV", yol)
    assert len(PM.load_trades("12h")) == 1
    assert len(PM.load_trades(None)) == 2


# ---------------------------------------------------------------------------
# N22 — kovalama sınırı ölçümü (ön-kayıtlı hüküm kuralı)
# ---------------------------------------------------------------------------


def test_n22_kol_kurallari_ve_kovalar():
    from research.tur198_n22_kovalama import atla, kova
    assert not atla("A", 0.5)
    assert atla("K", 0.021) and not atla("K", -0.05) and not atla("K", 0.02)
    assert atla("K2", -0.021) and atla("K2", 0.021) and not atla("K2", 0.019)
    assert [kova(x) for x in (-0.05, -0.02, -0.001, 0.0, 0.01, 0.02, 0.03)] == [0, 0, 1, 1, 2, 2, 3]


def _sentetik(fark_yillik: dict[int, float], n: int = 40) -> list[dict]:
    from research.tur198_n22_kovalama import YILLAR
    out = []
    for i in range(n):
        g = 1.0 + 0.01 * (i % 5)
        yA = {y: 0.0 for y in YILLAR}
        yK = {y: fark_yillik.get(y, 0.0) * g / n for y in YILLAR}
        out.append({"kova": [[0.0, 0]] * 4,
                    "A": {"toplam": 0.0, "yillik": yA, "islem": 10, "atlanan": 0},
                    "K": {"toplam": sum(yK.values()), "yillik": yK, "islem": 9, "atlanan": 1},
                    "K2": {"toplam": sum(yK.values()), "yillik": yK, "islem": 8, "atlanan": 2}})
    return out


def test_n22_hukum_yil_tutarliligi_olmadan_SINIR_IYI_demez():
    from research.tur198_n22_kovalama import hukum
    tek_yil = _sentetik({2020: 10.0})                         # güçlü t ama tek yıl (gerçek koşunun deseni)
    assert hukum(tek_yil)["K-A"]["t"] > 1.645
    assert hukum(tek_yil)["K-A"]["hukum"] == "AYIRT_EDILEMEDI"
    yedi_yil = _sentetik({y: 1.0 for y in range(2017, 2024)})
    assert hukum(yedi_yil)["K-A"]["hukum"] == "SINIR_IYI"
    kotu = _sentetik({y: -1.0 for y in range(2017, 2024)})
    assert hukum(kotu)["K-A"]["hukum"] == "SINIR_KOTU"


def test_n22_karne_on_kayitli_hukmu_tasir():
    from research.tur198_n22_kovalama import KARNE
    if not KARNE.exists():
        pytest.skip("karne yok (koşu yerelde)")
    h = json.loads(KARNE.read_text(encoding="utf-8"))["hukum"]
    assert h["K-A"]["hukum"] == "AYIRT_EDILEMEDI"
    assert math.isfinite(h["K-A"]["t"]) and h["K-A"]["pozitif_yil"] < 7


# ---------------------------------------------------------------------------
# R19 — sınırsız büyüyen JSONL ekleme defterleri: aylık sıkıştırılmış arşiv (silmez, taşır)
# ---------------------------------------------------------------------------


def _jsonl(yol, aylar: dict[str, int]) -> list[str]:
    satirlar = [json.dumps({"ts": f"{ay}-0{1 + i % 9}T10:00:00+00:00", "i": f"{ay}/{i}"})
                for ay, n in aylar.items() for i in range(n)]
    satirlar.insert(3, "{bozuk")                       # damgası okunamayan satır canlıda KALIR
    yol.write_text("\n".join(satirlar) + "\n", encoding="utf-8")
    return satirlar


def test_r19_arsivle_eski_aylari_tasir_hicbir_satiri_silmez(tmp_path):
    from nihai import defter_arsivi as DA
    yol = tmp_path / "ai_decisions.jsonl"
    hepsi = _jsonl(yol, {"2026-09": 5, "2026-10": 4, "2026-11": 3, "2026-12": 2})
    simdi = datetime(2026, 12, 18, tzinfo=UTC)
    kuru = DA.arsivle(yol, simdi=simdi, uygula=False)
    assert kuru["tasinan"] == {"2026-09": 5, "2026-10": 4} and not (tmp_path / "arsiv").exists()
    s = DA.arsivle(yol, simdi=simdi)
    assert s["esik_ay"] == "2026-11" and s["kalan"] == 6        # 3 + 2 + bozuk
    assert DA.arsiv_aylari(yol) == ["2026-09", "2026-10"]
    canli = yol.read_text(encoding="utf-8").splitlines()
    assert "{bozuk" in canli and all("2026-09" not in x and "2026-10" not in x for x in canli if x != "{bozuk")
    okunan = list(DA.satirlar(yol))
    assert sorted(okunan) == sorted(hepsi)                     # arşiv + canlı = özgün, eksiksiz ve tekrarsız
    assert DA.arsivle(yol, simdi=simdi)["tasinan"] == {}       # yinelenen koşu bir şey değiştirmez


def test_r19_kesilen_kosu_cift_kayit_uretmez(tmp_path):
    """Arşiv yazıldı, canlı dosya değişmeden kesildi → satır iki yerde: okuyucu bir kez sayar, yeniden koşu tekilleştirir."""
    from nihai import defter_arsivi as DA
    yol = tmp_path / "ai_decisions.jsonl"
    hepsi = _jsonl(yol, {"2026-10": 4, "2026-12": 2})
    yedek = yol.read_text(encoding="utf-8")
    DA.arsivle(yol, simdi=datetime(2026, 12, 18, tzinfo=UTC))
    yol.write_text(yedek, encoding="utf-8")                    # kesinti: canlı dosya eski hâlinde kaldı
    assert sorted(DA.satirlar(yol)) == sorted(hepsi)
    DA.arsivle(yol, simdi=datetime(2026, 12, 18, tzinfo=UTC))
    assert len(DA._gz_satirlari(DA._arsiv_yolu(yol, "2026-10"))) == 4
    assert sorted(DA.satirlar(yol)) == sorted(hepsi)


def test_r19_esik_ay_yil_donumu():
    from nihai.defter_arsivi import _esik_ay
    assert _esik_ay(datetime(2026, 1, 5, tzinfo=UTC), 2) == "2025-12"
    assert _esik_ay(datetime(2026, 1, 5, tzinfo=UTC), 14) == "2024-12"
    assert _esik_ay(datetime(2026, 12, 18, tzinfo=UTC), 1) == "2026-12"
    assert _esik_ay(datetime(2026, 12, 18, tzinfo=UTC), 0) == "2026-12"     # en az içinde bulunulan ay


def test_r19_ana_surec_aciksa_gece_arsivlemez(tmp_path):
    from nihai import defter_arsivi as DA
    from nihai.atomic_io import tek_yazar_kilidi
    _jsonl(tmp_path / "ai_decisions.jsonl", {"2026-01": 3, "2026-12": 1})
    kilit = tek_yazar_kilidi(tmp_path / "main.lock")             # ana süreç gibi tut
    try:
        assert "atlandi" in DA.ana_surec_kapaliyken(tmp_path, uygula=True)
        assert not (tmp_path / "arsiv").exists()
    finally:
        kilit.close()
    sonuc = DA.ana_surec_kapaliyken(tmp_path, uygula=True)
    assert sonuc["defterler"][0]["tasinan"]["2026-01"] == 3


def test_r19_karar_defteri_yazicisi_arsivle_ayni_kilidi_alir(tmp_path, monkeypatch):
    """Yazıcı kilit tutulurken bekler (yarışta satır kaybı yok): kilit dışarıda tutulunca ekleme zaman aşımına düşer."""
    from nihai.ai import decision as D
    from nihai.atomic_io import dosya_kilidi
    yol = tmp_path / "ai_decisions.jsonl"
    monkeypatch.setattr(D, "DECISIONS_FILE", yol)
    monkeypatch.setattr(D, "_KILIT_BEKLE", 0.2)
    d = D.ShadowDecision(ts="2026-12-18T20:43:51+00:00", symbol="JPM", strategy="event_breakout", action="ABSTAIN",
                         conviction=0.0, prior_mean=0.5, posterior=0.5, evidence=[], kelly_suggest=0.0, regime=None,
                         lesson_warnings=[], mode="shadow")
    D._append_decision_file(d)
    assert len(yol.read_text(encoding="utf-8").splitlines()) == 1
    with dosya_kilidi(yol, bekle=1.0), pytest.raises(OSError):
        D._append_decision_file(d)
    assert len(yol.read_text(encoding="utf-8").splitlines()) == 1



# ---------------------------------------------------------------------------
# N4 — çözümün bar kaynağı defterde
# ---------------------------------------------------------------------------


def _bar_df(fiyatlar: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2026-06-19 10:00:00", periods=len(fiyatlar), freq="h")
    return pd.DataFrame({"open": fiyatlar, "high": fiyatlar, "low": fiyatlar, "close": fiyatlar}, index=idx)


class _Saglayici:
    def __init__(self, ad: str, df: pd.DataFrame | None):
        self.name, self._df = ad, df

    def get_bars(self, symbol, interval, lookback_bars=400):
        return pd.DataFrame() if self._df is None else self._df.copy()


def test_n4_failover_cerceveye_servis_eden_kaynagi_iliştirir():
    from nihai.data.data_provider import FailoverProvider
    df = _bar_df([100, 101, 102])
    fo = FailoverProvider(_Saglayici("hub", None), _Saglayici("yfinance", df))
    assert fo.get_bars("AAPL", "1h").attrs["kaynak"] == "yfinance"
    fo2 = FailoverProvider(_Saglayici("hub", df), _Saglayici("yfinance", df))
    assert fo2.get_bars("AAPL", "1h").attrs["kaynak"] == "hub"


def test_n4_cozum_kaynagi_tahmin_etmez():
    import nihai.execution.prediction_tracker as pt
    df = _bar_df([1.0])
    assert pt.cozum_kaynagi(df, _Saglayici("hub+yfinance_failover", None)) == ""   # etiketsiz failover → bilinmiyor
    assert pt.cozum_kaynagi(df, _Saglayici("hub", None)) == "hub"                  # tek kaynaklı sağlayıcı
    df.attrs["kaynak"] = "yfinance"
    assert pt.cozum_kaynagi(df, _Saglayici("hub+yfinance_failover", None)) == "yfinance"
    assert pt.cozum_kaynagi(None, object()) == ""


def test_n4_resolve_satira_kaynagi_yazar_ve_eski_basligi_yukseltir(tmp_path, monkeypatch):
    import csv as _csv

    import nihai.execution.prediction_tracker as pt
    from nihai.data.data_provider import FailoverProvider
    monkeypatch.setattr(pt, "PRED_LOG", tmp_path / "predictions_log.csv")
    monkeypatch.setattr(pt, "FEATS_LOG", tmp_path / "live_features_log.csv")
    eski = [f for f in pt.FIELDS if f != "cozum_kaynagi"]
    with pt.PRED_LOG.open("w", encoding="utf-8", newline="") as f:     # Tur-198 öncesi başlık (sütunsuz)
        _csv.writer(f).writerow(eski)
    df = _bar_df([100, 101, 102, 103, 104, 105])
    pt.record([{"symbol": "AAPL", "action": "WAIT", "direction": "+", "bar_ts": str(df.index[0]),
                "confidence": 0.6, "prob_cal": 0.52, "price": 100.0}], "1h", horizon=3)
    assert pt.resolve(provider=FailoverProvider(_Saglayici("hub", None), _Saglayici("yfinance", df)))["resolved"] == 1
    with pt.PRED_LOG.open(encoding="utf-8", newline="") as f:
        satirlar = list(_csv.DictReader(f))
    assert satirlar[0]["cozum_kaynagi"] == "yfinance" and satirlar[0]["hit"] == "1"
    assert pt.FIELDS[-1] == "cozum_kaynagi"                            # eski sütunların konumu değişmedi


# ---------------------------------------------------------------------------
# R6 — meta kapı quant'ta kapsam dışı: uyarı + özet etiketi
# ---------------------------------------------------------------------------


@pytest.fixture()
def meta_kip():
    from dataclasses import replace

    import nihai.config as C
    eski_s, eski_a = C.CONFIG.strategy, C.ACTIVE_STRATEGY

    def kur(kip: str, strateji: str) -> None:
        object.__setattr__(C.CONFIG, "strategy", replace(eski_s, meta_gate_mode=kip))
        C.ACTIVE_STRATEGY = strateji

    yield kur
    object.__setattr__(C.CONFIG, "strategy", eski_s)
    C.ACTIVE_STRATEGY = eski_a


def test_r6_meta_kapi_quant_stratejide_etkisiz_uyarisi(meta_kip):
    import nihai.config as C
    meta_kip("shadow", "quant_trend")
    assert any(w.startswith(C.META_KAPSAM_DISI_ONEKI) for w in C.validate_config()[1])
    meta_kip("off", "quant_trend")
    assert not any(w.startswith(C.META_KAPSAM_DISI_ONEKI) for w in C.validate_config()[1])
    meta_kip("shadow", "event_breakout")
    assert not any(w.startswith(C.META_KAPSAM_DISI_ONEKI) for w in C.validate_config()[1])


def test_r6_kapsam_yuklemi_strategy_etiket_olcutuyle_ayni():
    from nihai.config import META_KAPSAM_DISI
    from nihai.signals.strategy import STRATEGY_MODES, is_quant_label
    for etiket in (*STRATEGY_MODES, "QuantTrend", "quant_trend V1", "", None, "EventBreakout V1", "_quant", "q_uant_x"):
        assert META_KAPSAM_DISI(etiket) == is_quant_label(etiket), etiket


def test_r6_gece_ozeti_pwin_satirlarini_kapsam_disi_etiketler():
    from nihai.notifier.daily_summary import build_summary
    taban = {"today": "2026-12-18", "history_last": {"verdict": "NO_EDGE", "resolved": "10", "auc_pwin": "0.488"},
             "gate_sim": {"label": "NEUTRAL", "kaynak_son_satir": "2026-09-24"}}
    quant = build_summary({**taban, "aktif_strateji": "quant_trend", "zaman_sozlesmesi": "Zaman sözleşmesi: 6/6"})
    assert "Kalibrasyon: KAPSAM DIŞI (aktif strateji quant_trend" in quant
    assert 'Meta-kapı canlı sim: KAPSAM DIŞI' in quant and "Zaman sözleşmesi: 6/6" in quant
    ta = build_summary({**taban, "aktif_strateji": "event_breakout"})
    assert "KAPSAM DIŞI" not in ta and 'Meta-kapı canlı sim: "NEUTRAL"' in ta


# ---------------------------------------------------------------------------
# R14 — fail-soft yolda yutulan hatalar sayılır ve /metrics'e çıkar
# ---------------------------------------------------------------------------


def test_r14_yutulan_hata_sayar_ilk_olayi_uyarir(monkeypatch):
    import nihai.observability as O
    monkeypatch.setattr(O, "_YUTULAN", {})
    seviyeler: list[str] = []
    monkeypatch.setattr(O.logger, "warning", lambda m: seviyeler.append("W"))
    monkeypatch.setattr(O.logger, "debug", lambda m: seviyeler.append("D"))
    assert O.yutulan_hata("t.yer", ValueError("x")) == 1
    assert O.yutulan_hata("t.yer", ValueError("x")) == 2
    assert O.yutulan_hata("t.defter", OSError("disk"), uyar=True) == 1
    assert O.yutulan_hata("t.defter", OSError("disk"), uyar=True) == 2
    assert O.yutulan_hata("t.sessiz", RuntimeError("y"), logla=False) == 1
    assert seviyeler == ["W", "D", "W", "W"]
    assert O.yutulan_sayaclari() == {"t.yer": 2, "t.defter": 2, "t.sessiz": 1}
    txt = O.prometheus_text()
    assert 'nihai_yutulan_hata_toplam{yer="t.defter"} 2' in txt
    assert txt.count("# TYPE nihai_yutulan_hata_toplam counter") == 1


def test_r14_trades_csv_yazilamazsa_sayac_artar(tmp_path, monkeypatch):
    from datetime import datetime as _dt

    import nihai.observability as O
    from nihai.signals import signal_engine as se
    monkeypatch.setattr(O, "_YUTULAN", {})
    bozuk = tmp_path / "trades.csv"
    bozuk.mkdir()                                          # dizin → açılamaz → yutulan defter hatası
    monkeypatch.setattr(se, "TRADES_CSV", bozuk)
    tr = se.TradeRecord(asset_label="AAPL stock", strategy="S", entry_time=_dt(2026, 12, 18, 9, 36),
                        entry_price=100.0, entry_greeks=None, entry_iv=None, entry_iv_rank=None, dte_at_entry=None,
                        risk_dollars=1.0, planned_rr=3.0, contracts_or_shares=1)
    se.log_trade_csv(tr)
    assert O.yutulan_sayaclari().get("defter.trades_csv") == 1


def test_r14_karar_yolu_yutmalari_sayaca_bagli():
    """Kaynak sözleşmesi: karar/defter yolunda `logger.debug` ile yutulan hata kalmadı; yerler sayaca bağlı."""
    from pathlib import Path
    kok = Path(__file__).resolve().parents[1]
    main = (kok / "nihai/execution/main.py").read_text(encoding="utf-8")
    se = (kok / "nihai/signals/signal_engine.py").read_text(encoding="utf-8")
    for yer in ("scan.ssr", "scan.borc_bayragi", "scan_symbol", "live_scan", "rejim", "makro", "sentiment",
                "defter.equity_curve"):
        assert f'OBS.yutulan_hata("{yer}"' in main, yer
    for yer in ("defter.audit_chain", "defter.trades_csv", "defter.trade_log_rotasyon"):
        assert f'yutulan_hata("{yer}"' in se, yer
    assert "[trades_csv] yazılamadı" not in se and "[zincir] {tur} eklenemedi" not in se


# ---------------------------------------------------------------------------
# R19 CSV ayağı + R10 — predictions_log / live_features_log aylık arşivi (çözülmüş satırlar; kayıpsız, bayt-eş)
# ---------------------------------------------------------------------------


def _tahmin_defteri(yol, satirlar: list[tuple[str, str, str, str]]) -> list[list[str]]:
    """satır = (logged_at, symbol, bar_ts, resolved_at). Başlık canlı FIELDS; yazım canlı yazıcının biçimiyle (csv.writer)."""
    import csv as _csv

    import nihai.execution.prediction_tracker as pt
    out = []
    for la, sym, bts, res in satirlar:
        d = dict.fromkeys(pt.FIELDS, "")
        d.update(logged_at=la, symbol=sym, interval="1m", bar_ts=bts, direction="+", action="WAIT", confidence="0.5",
                 price="100", horizon_bars="5", resolved_at=res, hit=("1" if res and res != "UNRESOLVABLE" else ""),
                 pwin_side=("LONG" if res and res != "UNRESOLVABLE" else ""),
                 fwd_ret_pct=("0.5" if res and res != "UNRESOLVABLE" else ""))
        out.append([d[k] for k in pt.FIELDS])
    with yol.open("w", encoding="utf-8", newline="") as f:
        w = _csv.writer(f)
        w.writerow(pt.FIELDS)
        w.writerows(out)
    return out


_CSV_ORNEK = [
    ("2026-09-02T17:00:00", "AAPL", "2026-09-02 14:00:00", "2026-09-02T17:10:00"),
    ("2026-09-03T17:00:00", "MSFT", "2026-09-03 14:00:00", "UNRESOLVABLE"),          # terminal → taşınır
    ("2026-09-04T17:00:00", "NVDA", "2026-09-04 14:00:00", ""),                      # çözülmemiş → canlıda KALIR
    ("2026-09-05T17:00:00", "AMD", "2026-09-05 14:00:00", "2026-09-05T17:10:00"),
    ("2026-09-05T17:00:02", "AMD", "2026-09-05 14:00:00", "2026-09-05T17:10:02"),    # aynı anahtar, farklı içerik (R9 izi)
    ("2026-10-01T17:00:00", "AAPL", "2026-10-01 14:00:00", "2026-10-01T17:10:00"),   # eşik ayı → canlıda
    ("2026-12-18T17:00:00", "AAPL", "2026-12-18 14:00:00", ""),
]


def _coklu(yol) -> dict:
    import collections
    import csv as _csv
    import gzip as _gz
    acici = _gz.open if yol.suffix == ".gz" else open
    with acici(yol, "rt", encoding="utf-8", newline="") as f:
        r = _csv.reader(f)
        next(r)
        return collections.Counter(tuple(x) for x in r if x)


def test_r10_csv_arsivi_yalniz_cozulmusleri_tasir_kayipsiz_ve_bayt_es(tmp_path):
    import gzip as _gz

    from nihai import defter_arsivi as DA
    yol = tmp_path / "predictions_log.csv"
    _tahmin_defteri(yol, _CSV_ORNEK)
    ozgun_bayt, ozgun = yol.read_bytes(), _coklu(yol)
    simdi = datetime(2026, 12, 19, tzinfo=UTC)
    kuru = DA.csv_arsivle(yol, tut_ay=3, kosul="resolved_at", simdi=simdi, uygula=False)
    assert kuru["esik_ay"] == "2026-10" and kuru["tasinan"] == {"2026-09": 4} and not (tmp_path / "arsiv").exists()
    s = DA.csv_arsivle(yol, tut_ay=3, kosul="resolved_at", simdi=simdi)
    assert s["tasinan"] == {"2026-09": 4} and s["kalan"] == 3
    arsiv = tmp_path / "arsiv" / "predictions_log_2026-09.csv.gz"
    with _gz.open(arsiv, "rb") as g:                           # GERÇEKTEN gzip (geçici dosya .tmp diye düz yazılmıyor)
        assert g.read(9) == b"logged_at"
    canli = yol.read_bytes().split(b"\r\n")
    it = iter(ozgun_bayt.split(b"\r\n"))
    assert all(any(x == y for y in it) for x in canli)       # canlı = özgünün bayt-eş alt dizisi
    assert _coklu(arsiv) + _coklu(yol) == ozgun                # aynı anahtarlı iki AMD satırı da korunur
    assert any("NVDA" in x for x in yol.read_text(encoding="utf-8").splitlines())   # çözülmemiş eski satır canlıda
    assert DA.csv_arsivle(yol, tut_ay=3, kosul="resolved_at", simdi=simdi)["tasinan"] == {}


def test_r10_birlesik_okuyucular_tum_gecmisi_verir_kesilen_tasima_cift_saymaz(tmp_path):
    from nihai import defter_arsivi as DA
    yol = tmp_path / "predictions_log.csv"
    _tahmin_defteri(yol, _CSV_ORNEK)
    with yol.open("a", encoding="utf-8", newline="") as f:     # eski şemadan kalan KISA satır (başlıktan az hücre)
        f.write("2026-09-06T17:00:00,TSLA,1m,2026-09-06 14:00:00,+,WAIT,0.5,,,,100,,5,2026-09-06T17:10:00\r\n")
    yedek = yol.read_bytes()
    hepsi = DA.csv_satirlari(yol)
    simdi = datetime(2026, 12, 19, tzinfo=UTC)
    DA.csv_arsivle(yol, tut_ay=3, kosul="resolved_at", simdi=simdi)
    k = lambda rows: sorted(tuple(v or "" for v in r.values()) for r in rows)  # noqa: E731  (kısa satır: None ↔ "")
    assert k(DA.csv_satirlari(yol)) == k(hepsi)
    assert len(DA.csv_cerceve(yol, dtype=str)) == len(hepsi)
    yol.write_bytes(yedek)                                     # kesinti: arşiv yazıldı, canlı eski hâlinde
    assert k(DA.csv_satirlari(yol)) == k(hepsi)
    assert len(DA.csv_cerceve(yol, dtype=str)) == len(hepsi)
    DA.csv_arsivle(yol, tut_ay=3, kosul="resolved_at", simdi=simdi)
    assert sum(_coklu(tmp_path / "arsiv" / "predictions_log_2026-09.csv.gz").values()) == 5   # yinelenmedi (kısa dahil)
    assert k(DA.csv_satirlari(yol)) == k(hepsi)


def test_r10_tracker_raporu_arsivden_once_ve_sonra_ayni(tmp_path, monkeypatch):
    import nihai.execution.prediction_tracker as pt
    from nihai import defter_arsivi as DA
    from nihai.ai import reasoner as R
    yol = tmp_path / "predictions_log.csv"
    monkeypatch.setattr(pt, "PRED_LOG", yol)
    _tahmin_defteri(yol, _CSV_ORNEK)
    r0 = pt._read_log_rows()
    once = (pt.report(r0), pt.coverage(r0), R._pred_stats(yol, 50)["pred_total"])
    DA.csv_arsivle(yol, tut_ay=3, kosul="resolved_at", simdi=datetime(2026, 12, 19, tzinfo=UTC))
    r1 = pt._read_log_rows()
    assert len(r1) == len(r0) == 7
    assert (pt.report(r1), pt.coverage(r1), R._pred_stats(yol, 50)["pred_total"]) == once


def test_r10_bozuk_arsiv_sessizce_atlanmaz(tmp_path, monkeypatch):
    import nihai.observability as O
    from nihai import defter_arsivi as DA
    monkeypatch.setattr(O, "_YUTULAN", {})
    yol = tmp_path / "predictions_log.csv"
    _tahmin_defteri(yol, _CSV_ORNEK[-1:])
    (tmp_path / "arsiv").mkdir()
    (tmp_path / "arsiv" / "predictions_log_2026-09.csv.gz").write_bytes(b"duz metin, gzip degil\n")
    assert len(DA.csv_satirlari(yol)) == 1
    assert O.yutulan_sayaclari().get("defter_arsivi.okuma") == 1


def test_r10_ozellik_defteri_kosulsuz_tasinir_ve_hepsini_arsivle_ikisini_de_kapsar(tmp_path):
    from nihai import defter_arsivi as DA
    f = tmp_path / "live_features_log.csv"
    f.write_text("logged_at,symbol,interval,bar_ts,adx14\r\n"
                 "2026-07-30T20:22:26,ORCL,1m,2026-07-30 17:21:00,1\r\n"
                 "2026-07-30T20:22:28,ORCL,1m,2026-07-30 17:21:00,2\r\n"      # aynı anahtar, farklı içerik
                 "2026-12-18T20:00:00,ORCL,1m,2026-12-18 17:00:00,3\r\n", encoding="utf-8", newline="")
    _tahmin_defteri(tmp_path / "predictions_log.csv", _CSV_ORNEK)
    sonuc = {d["defter"]: d for d in DA.hepsini_arsivle(tmp_path)}
    assert {"predictions_log.csv", "live_features_log.csv", "ai_decisions.jsonl"} <= set(sonuc)
    assert sonuc["live_features_log.csv"]["tasinan"] == {"2026-07": 2}
    assert len(DA.csv_cerceve(f)) == 3 and sorted(DA.csv_cerceve(f)["adx14"]) == [1, 2, 3]


def test_r10_canli_pencereler_kuyruk_ve_sapma_okuyucularini_karsilar():
    """Canlı pencere, arşivi OKUMAYAN okuyucuların ihtiyacından kısa olamaz: en uzun kuyruk 60.000 satır (adaptif
    kalibrasyon) ≤ (ay − 1) tam ay × ölçülen en düşük aylık satır (Kasım 2026: 58.194); sapma ucu ref+cur gün ≤ (ay − 1) × 31."""
    import inspect

    from nihai import defter_arsivi as DA
    from nihai.ai import adaptive_calibration, calibration_loop, learning
    from nihai.web import api_quant
    pencere = {ad: ay for ad, ay, _ in DA.CSV_DEFTERLERI}
    assert (pencere["predictions_log.csv"] - 1) * 58_194 >= adaptive_calibration.DEFAULT_TAIL_N
    # Tur-204: kalibrasyon döngüsü öğrenmeyle aynı pencereyi okur; satır tavanı bellek sınırıdır, ihtiyaç SEANS sayısıdır.
    assert calibration_loop.DEFAULT_TAIL_N == learning.LEARNING_TAIL_N
    assert (pencere["predictions_log.csv"] - 1) * 19 >= learning.LEARNING_SEANS
    p = inspect.signature(api_quant.quant_drift).parameters
    assert (pencere["live_features_log.csv"] - 1) * 31 >= p["ref_gun"].default + p["cur_gun"].default


def test_r10_ana_surec_acilista_arsivler():
    import ast as _ast
    from pathlib import Path
    main = (Path(__file__).resolve().parents[1] / "nihai/execution/main.py").read_text(encoding="utf-8")
    fonk = next(n for n in _ast.walk(_ast.parse(main)) if isinstance(n, _ast.FunctionDef) and n.name == "main")
    sira = [_ast.unparse(d) for d in fonk.body]
    i = sira.index("_surec_izi_bagla()")
    assert sira[i + 1] == "_defterleri_arsivle()"                  # ana kilitten hemen sonra,
    assert i < next(k for k, d in enumerate(sira) if d.startswith("if args.serve_web"))   # pano başlamadan ÖNCE


def test_r10_canli_egitim_seti_arsivlemeden_once_ve_sonra_ayni(tmp_path):
    from nihai import defter_arsivi as DA
    from research import build_live_dataset as B
    P, F = tmp_path / "predictions_log.csv", tmp_path / "live_features_log.csv"
    _tahmin_defteri(P, _CSV_ORNEK)
    F.write_text("logged_at,symbol,interval,bar_ts,adx14\r\n" + "".join(
        f"{la},{sym},1m,{bts},{i}\r\n" for i, (la, sym, bts, _) in enumerate(_CSV_ORNEK)), encoding="utf-8", newline="")
    d0 = B.build(P, F)
    assert len(d0) >= 3
    for ad, ay, kosul in DA.CSV_DEFTERLERI:                    # iki defterin de eski ayları arşive gitsin
        DA.csv_arsivle(tmp_path / ad, tut_ay=ay, kosul=kosul, kilit=P, simdi=datetime(2027, 1, 15, tzinfo=UTC))
    assert (tmp_path / "arsiv" / "predictions_log_2026-09.csv.gz").exists()
    assert (tmp_path / "arsiv" / "live_features_log_2026-09.csv.gz").exists()
    d1 = B.build(P, F)
    srt = lambda d: d.astype(str).sort_values(list(d.columns)).reset_index(drop=True)  # noqa: E731
    assert srt(d1).equals(srt(d0))



# ---------------------------------------------------------------------------
# K3 — scan_symbol'ın SSR fiyat girdisi ve ödünç bayrağı birim-sınanır yardımcılarda (davranış birebir)
# ---------------------------------------------------------------------------


def _ssr_girdi():
    from types import SimpleNamespace
    df_h = pd.DataFrame({"open": [100.0, 90.0], "high": [101.0, 90.5], "low": [99.5, 88.0], "close": [100.0, 88.5]},
                        index=pd.to_datetime(["2026-12-10 15:00", "2026-12-11 15:00"]))
    df_d = pd.DataFrame({"open": [119.0, 100.0], "high": [121.0, 101.0], "low": [118.0, 99.0], "close": [120.0, 100.0]},
                        index=pd.to_datetime(["2026-12-09", "2026-12-10"]))
    prov = SimpleNamespace(get_bars=lambda s, iv, lookback_bars=3: df_d)
    return prov, df_h, SimpleNamespace


def test_k3_ssr_fiyatlari_onceki_seans_kapanisi_ve_gunun_en_dusugu():
    import nihai.execution.main as M
    prov, df_h, NS = _ssr_girdi()
    simdi = datetime(2026, 12, 11, 10, 5)
    # günlük seride bugünün kısmi barı yok → T-1 kapanışı 100; aday: kotasyon 87,9 · bugünkü HTF en düşüğü 88
    assert M._ssr_fiyatlari(prov, "TSLA", df_h, NS(last=87.9), 88.0, simdi) == (100.0, 87.9)
    assert M._ssr_fiyatlari(prov, "TSLA", df_h, None, 88.0, simdi) == (100.0, 88.0)
    assert M._ssr_fiyatlari(prov, "TSLA", df_h, NS(last=float("nan")), 88.0, simdi) == (100.0, 88.0)


def test_k3_ssr_fiyatlari_sinyal_fiyatina_yalniz_aday_yoksa_bakar():
    import nihai.execution.main as M
    prov, df_h, NS = _ssr_girdi()
    simdi = datetime(2026, 12, 11, 10, 5)
    assert M._ssr_fiyatlari(prov, "X", df_h, NS(last=87.9), "bozuk", simdi) == (100.0, 87.9)   # özgündeki gibi tembel
    bos = df_h.drop(columns=["low"])
    assert M._ssr_fiyatlari(prov, "X", bos, None, 91.5, simdi)[1] == 91.5
    with pytest.raises(ValueError):
        M._ssr_fiyatlari(prov, "X", bos, None, "bozuk", simdi)            # çağıran `scan.ssr` olarak sayar


def test_k3_odunc_bayragi(monkeypatch):
    import nihai.data.data_provider as dp
    import nihai.execution.main as M
    for bayrak, beklenen in ((None, None), ({"shortable": False, "easy_to_borrow": True}, "NOT_SHORTABLE"),
                             ({"shortable": True, "easy_to_borrow": False}, "HARD_TO_BORROW"),
                             ({"shortable": True, "easy_to_borrow": True}, None)):
        monkeypatch.setattr(dp, "asset_flags", lambda s, p, b=bayrak: b)
        assert M._odunc_bayragi("X", object()) == beklenen


# ---------------------------------------------------------------------------
# K5 — modül ↔ test haritası (tur numarası bilmeden)
# ---------------------------------------------------------------------------


def test_k5_test_haritasi_iceri_aktarma_yol_ve_dosya_dizgelerini_bulur(tmp_path):
    from tools import test_haritasi as TH
    (tmp_path / "nihai" / "execution").mkdir(parents=True)
    for rel in ("nihai/__init__.py", "nihai/execution/__init__.py", "nihai/execution/main.py", "nihai/config.py"):
        (tmp_path / rel).write_text("", encoding="utf-8")
    metin = ('from nihai.execution import main as M, yok\nimport nihai.config\n'
             'monkeypatch.setattr("nihai.execution.main.now_et_naive", f)\n'
             'Path("nihai/execution/main.py").read_text()\nnihai.olmayan.modul\n')
    assert TH.test_modulleri(metin, tmp_path) == {"nihai.execution.main": 3, "nihai.execution": 1, "nihai.config": 1}
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_tur1_a.py").write_text(metin, encoding="utf-8")
    (tmp_path / "tests" / "test_tur2_b.py").write_text("import nihai.config\n", encoding="utf-8")
    assert TH.modulun_testleri("nihai\\execution\\main.py", tmp_path) == [("test_tur1_a.py", 3)]
    assert TH.modulun_testleri("nihai.config", tmp_path) == [("test_tur1_a.py", 1), ("test_tur2_b.py", 1)]
    assert TH.normallestir("nihai/execution/__init__.py") == "nihai.execution"


# ---------------------------------------------------------------------------
# R19/R10 — arka plan arşivi: kısa kilit, yazıcıyla yarışta kayıp yok, birebir aynı satırlar ve CRLF baytları korunur
# ---------------------------------------------------------------------------


def test_r19_jsonl_ayni_satirlar_ve_crlf_baytlari_korunur(tmp_path):
    from nihai import defter_arsivi as DA
    yol = tmp_path / "ai_decisions.jsonl"
    eski = json.dumps({"ts": "2026-09-01T10:00:00+00:00", "a": 1})
    yeni = json.dumps({"ts": "2026-12-18T10:00:00+00:00", "a": 2})
    yol.write_bytes((eski + "\r\n" + eski + "\r\n" + yeni + "\r\n").encode("utf-8"))   # Windows metin kipinin yazdığı
    DA.arsivle(yol, simdi=datetime(2026, 12, 19, tzinfo=UTC))
    assert yol.read_bytes() == (yeni + "\r\n").encode("utf-8")                         # kalan satır BAYT-EŞ
    assert DA._gz_satirlari(DA._arsiv_yolu(yol, "2026-09")) == [eski, eski]            # birebir aynı İKİ satır da
    assert list(DA.satirlar(yol)) == [eski, eski, yeni]


def _araya_ekle(monkeypatch, DA, yol, eklenecek: bytes):
    """Arşiv yazılırken (kilit TUTULMUYORKEN) canlı yazıcı bir satır ekler."""
    gercek = DA.atomic_replace
    yapildi = []

    def sahte(ara, hedef, **kw):
        if hedef.suffix == ".gz" and not yapildi:
            with yol.open("ab") as f:
                f.write(eklenecek)
            yapildi.append(1)
        return gercek(ara, hedef, **kw)
    monkeypatch.setattr(DA, "atomic_replace", sahte)
    return yapildi


def test_r19_jsonl_tasima_sirasinda_eklenen_satir_kaybolmaz(tmp_path, monkeypatch):
    from nihai import defter_arsivi as DA
    yol = tmp_path / "ai_decisions.jsonl"
    _jsonl(yol, {"2026-09": 3, "2026-12": 1})
    yeni = json.dumps({"ts": "2026-12-19T01:00:00+00:00", "yeni": True})
    yapildi = _araya_ekle(monkeypatch, DA, yol, (yeni + "\n").encode("utf-8"))
    DA.arsivle(yol, simdi=datetime(2026, 12, 19, tzinfo=UTC))
    assert yapildi and yeni in yol.read_text(encoding="utf-8").splitlines()


def test_r10_csv_tasima_sirasinda_eklenen_satir_kaybolmaz(tmp_path, monkeypatch):
    from nihai import defter_arsivi as DA
    yol = tmp_path / "predictions_log.csv"
    _tahmin_defteri(yol, _CSV_ORNEK)
    satir = b"2026-12-19T01:00:00,ZZZ,1m,2026-12-18 21:00:00\r\n"
    yapildi = _araya_ekle(monkeypatch, DA, yol, satir)
    DA.csv_arsivle(yol, tut_ay=3, kosul="resolved_at", simdi=datetime(2026, 12, 19, tzinfo=UTC))
    assert yapildi and yol.read_bytes().endswith(satir)


def test_r19_acilis_arsivi_beklemeden_doner(monkeypatch, tmp_path):
    import time as _time

    import nihai.execution.main as M
    from nihai import defter_arsivi as DA
    monkeypatch.setattr(DA, "hepsini_arsivle", lambda d: (_time.sleep(0.6), [])[1])
    t0 = _time.perf_counter()
    t = M._defterleri_arsivle()
    assert t is not None and _time.perf_counter() - t0 < 0.3       # açılış (web sunucusu, 40 sn sınırı) beklemez
    t.join(5)
    assert not t.is_alive()
    monkeypatch.setenv("DEFTER_ARSIVI", "off")
    assert M._defterleri_arsivle() is None


def test_r10_tirnakli_satir_sonu_guvenli_yola_duser_ve_kayipsizdir(tmp_path):
    import csv as _csv

    import nihai.execution.prediction_tracker as pt
    from nihai import defter_arsivi as DA
    yol = tmp_path / "predictions_log.csv"
    _tahmin_defteri(yol, _CSV_ORNEK)
    d = dict.fromkeys(pt.FIELDS, "")
    d.update(logged_at="2026-09-07T17:00:00", symbol="ÇOK", interval="1m", bar_ts="2026-09-07 14:00:00",
             action="SATIR\nSONU", resolved_at="2026-09-07T17:10:00")
    with yol.open("a", encoding="utf-8", newline="") as f:
        _csv.writer(f).writerow([d[k] for k in pt.FIELDS])     # tırnaklı alanda satır sonu → hızlı yol uygulanamaz
    hepsi = DA.csv_satirlari(yol)
    s = DA.csv_arsivle(yol, tut_ay=3, kosul="resolved_at", simdi=datetime(2026, 12, 19, tzinfo=UTC))
    assert s["tasinan"] == {"2026-09": 5} and s["kalan"] == 3
    k = lambda rows: sorted(tuple(v or "" for v in r.values()) for r in rows)  # noqa: E731
    assert k(DA.csv_satirlari(yol)) == k(hepsi)
    assert any(r["action"] == "SATIR\nSONU" for r in DA.csv_satirlari(yol))


def test_k3_boyut_carpani_istiflenir_ve_buyutmez(monkeypatch):
    from types import SimpleNamespace

    import nihai.execution.main as M
    sig = SimpleNamespace()
    monkeypatch.setattr(M, "regime_size_mult", lambda s: 0.9)
    monkeypatch.setattr(M, "CONFIDENCE_SIZING_ENABLED", False)
    monkeypatch.setattr(M, "PROB_SIZING_ENABLED", False)
    assert M._boyut_carpani("X", sig, None, None, None) == pytest.approx(0.9)
    assert M._boyut_carpani("X", sig, None, SimpleNamespace(size_mult=0.5), SimpleNamespace(size_mult=0.8)) == \
        pytest.approx(0.9 * 0.5 * 0.8)
    monkeypatch.setattr(M, "CONFIDENCE_SIZING_ENABLED", True)
    monkeypatch.setattr(M.watchlist, "risk_mult", lambda s: 0.25)
    assert M._boyut_carpani("X", sig, None, None, None) == pytest.approx(0.25 * 0.9)


def test_k3_quant_on_muhafiz_sirasi(monkeypatch):
    from types import SimpleNamespace

    import nihai.execution.main as M
    loglar: list[str] = []
    monkeypatch.setattr(M, "log_block", lambda tag, msg: loglar.append(tag))
    monkeypatch.setattr(M, "_quant_gunde_bir", lambda st, tag, sym: True)
    monkeypatch.setattr(M, "_quant_odak", lambda: frozenset({"AAA"}))
    simdi = datetime(2026, 12, 18, 10, 0)
    monkeypatch.setattr(M, "now_et_naive", lambda: simdi)
    bos = SimpleNamespace(portfolio=SimpleNamespace(open_positions=[]))
    dolu = SimpleNamespace(portfolio=SimpleNamespace(open_positions=[SimpleNamespace(symbol="AAA")]))
    st = SimpleNamespace(symbol_cooldowns={}, quant_son_tarama={})
    assert M._quant_on_muhafiz("AAA", st, dolu) and loglar[-1] == "QUANT_POZISYON_VAR"
    assert M._quant_on_muhafiz("BBB", st, bos) and loglar[-1] == "QUANT_ODAK_DISI"
    assert not M._quant_on_muhafiz("AAA", st, bos) and st.quant_son_tarama["AAA"] == simdi   # geçer, tarama anı yazılır
    assert M._quant_on_muhafiz("AAA", st, bos)                                               # saniyeler içinde yeniden üretme yok
    st2 = SimpleNamespace(symbol_cooldowns={"AAA": datetime(2026, 12, 18, 9, 40)}, quant_son_tarama={})
    assert M._quant_on_muhafiz("AAA", st2, bos) and loglar[-1] == "QUANT_AYNI_GUN"


# ---------------------------------------------------------------------------
# R11 — tek süreç: tarama turunun gecikmesi artık ölçülür ve görünür
# ---------------------------------------------------------------------------


def test_r11_tur_gecikmesi_sayilir_en_uzun_tutulur_saatte_bir_uyarir(monkeypatch):
    import nihai.observability as O
    for ad in ("_GECIKME", "_LOOP_MAX", "_GECIKME_UYARI_SON", "_LOOP"):
        monkeypatch.setattr(O, ad, {})
    uyarilar: list[str] = []
    monkeypatch.setattr(O.logger, "warning", lambda m: uyarilar.append(m))
    assert O.record_loop("scan", 12.0, esik=30.0) is False
    assert O.record_loop("scan", 41.5, esik=30.0) is True
    assert O.record_loop("scan", 35.0, esik=30.0) is True            # aynı saat içinde: sayılır, uyarı YOK
    assert O.record_loop("scan", 50.0) is False                      # eşiksiz çağrı (eski imza) sayılmaz
    assert len(uyarilar) == 1 and "41.5" in uyarilar[0] and "R11" in uyarilar[0]
    s = O.snapshot()
    assert s["loop_gecikme"] == {"scan": 2} and s["loop_max_seconds"] == {"scan": 50.0} and s["loop_seconds"]["scan"] == 50.0
    txt = O.prometheus_text()
    assert 'nihai_loop_gecikme_toplam{loop="scan"} 2' in txt and 'nihai_loop_max_seconds{loop="scan"} 50' in txt
    assert O.record_loop("scan", float("nan"), esik=30.0) is False


def test_r11_ana_dongu_tur_suresini_esikle_kaydeder():
    from pathlib import Path
    main = (Path(__file__).resolve().parents[1] / "nihai/execution/main.py").read_text(encoding="utf-8")
    assert 'OBS.record_loop("scan", _now_mono - _tur_basi, esik=OBS.TARAMA_GECIKME_UYARI_SN)' in main


# K3 — etkili dolum adımı (`_etki_yeniden_sinama`): replay ana yolu (yeniden boyutlama) bayt-eş sınar; red ve "adet artmaz"
# dalları replay'de tetiklenmediği için burada.
def _etki_kur(monkeypatch, *, neden=None, hata=False, onay=True, adet2=50):
    from types import SimpleNamespace

    import nihai.execution.main as M
    loglar: list[tuple[str, str]] = []
    monkeypatch.setattr(M, "log_signal", lambda sig, accepted, extra="": loglar.append(("SIGNAL", extra)))
    monkeypatch.setattr(M, "log_block", lambda tag, msg: loglar.append(("BLOCK", tag)))
    monkeypatch.setattr(M, "log_decision", lambda tag, msg: loglar.append(("DECISION", tag)))
    monkeypatch.setattr(M, "liquidity_inputs", lambda df: {"adv_shares": 1e6, "bar_sigma": 0.01})
    monkeypatch.setattr(M, "quote_spread_pct", lambda q, p: 0.001)
    monkeypatch.setattr(M, "reanchor_to_live", lambda sig, px, min_rr: (None, neden))
    monkeypatch.setattr(M, "net_rr_red", lambda *a, **k: None)
    monkeypatch.setattr(M, "get_sector", lambda s: "Tech")

    def dolum(*a, **k):
        if hata:
            raise ValueError("adet negatif")
        return 100.4
    pmgr = SimpleNamespace(slip=SimpleNamespace(apply_entry=dolum))
    rc2 = SimpleNamespace(approved=onay, reason="CAP", sizing={"shares": adet2})
    risk = SimpleNamespace(size_stock=lambda **k: rc2)
    sig = SimpleNamespace(price=100.0, stop=95.0, action=SimpleNamespace(value="LONG"))
    rc = SimpleNamespace(approved=True, sizing={"shares": 60})
    return M, loglar, (sig, pmgr, risk, rc, rc2)


def test_k3_etki_yeniden_sinama_dallari(monkeypatch):
    M, loglar, (sig, pmgr, risk, rc, rc2) = _etki_kur(monkeypatch)
    for kip, beklenen_dur in (("stock", True), ("both", False)):
        monkeypatch.setattr(M, "OPTION_MODE", kip)
        M2, lg, (s, p, r, rc_, _) = _etki_kur(monkeypatch, neden="STALE_RR")
        assert M2._etki_yeniden_sinama("X", s, None, None, rc_, p, r, 1.0) == (None, beklenen_dur)
        assert ("BLOCK", "FILL_SLIPPAGE") in lg
        M2, lg, (s, p, r, rc_, _) = _etki_kur(monkeypatch, hata=True)              # etki modeli hatası = red
        assert M2._etki_yeniden_sinama("X", s, None, None, rc_, p, r, 1.0) == (None, beklenen_dur)
        M2, lg, (s, p, r, rc_, _) = _etki_kur(monkeypatch, onay=False)             # etkili dolumda risk reddi
        assert M2._etki_yeniden_sinama("X", s, None, None, rc_, p, r, 1.0) == (None, beklenen_dur)
        assert lg[-1] == ("SIGNAL", "RISK_REJECT: CAP (etkili dolum)")
    M2, lg, (s, p, r, rc_, rc2_) = _etki_kur(monkeypatch, adet2=50)                # adet azalır → yeni boyut
    assert M2._etki_yeniden_sinama("X", s, None, None, rc_, p, r, 1.0) == (rc2_, False)
    M2, lg, (s, p, r, rc_, rc2_) = _etki_kur(monkeypatch, adet2=70)                # adet ARTMAZ → ilk boyut korunur
    assert M2._etki_yeniden_sinama("X", s, None, None, rc_, p, r, 1.0) == (rc_, False)
    assert lg[-1] == ("DECISION", "FILL_RESIZE")


def test_k3_opsiyon_bacagi_kontrat_yok_red_ve_acilis(monkeypatch):
    """`_opsiyon_bacagi` (özgün blokla 2.000 senaryoda farksal deneme birebir; burada üç dalın davranışı)."""
    from types import SimpleNamespace as NS

    import nihai.execution.main as M
    from nihai.signals.strategy import Signal, SignalAction
    olay: list = []
    monkeypatch.setattr(M, "log_block", lambda tag, msg: olay.append(("BLOCK", tag)))
    monkeypatch.setattr(M, "log_decision", lambda tag, msg: olay.append(("DECISION", tag)))
    monkeypatch.setattr(M, "log_signal", lambda sig, accepted, extra="": olay.append(("SIGNAL", sig.action, accepted)))
    monkeypatch.setattr(M.telegram_bot, "notify_signal", lambda *a, **k: olay.append(("NOTIFY", a[1])))
    monkeypatch.setattr(M, "get_sector", lambda s: "Tech")
    pick = NS(mid=4.0, greeks=NS(delta=-0.4), label="X P 95", option_type="put", strike=95.0, expiry="2026-09-18",
              iv=0.3, dte=35, open_interest=500, reasons=["OPT_OK"])
    acilan: list = []
    pmgr = NS(slip=NS(apply_entry=lambda px, side, kind: px * 1.01),
              open_from_signal=lambda sig, sizing, **k: acilan.append((sig.action, sig.price, k["asset_type"])))
    st = NS(good_faith_warning=lambda x: (False, ""))
    sig = Signal(action=SignalAction.SHORT, symbol="X", price=100.0, stop=105.0, target=90.0, rr_ratio=2.0,
                 quality_score=0.8, reasons=["R"])
    monkeypatch.setattr(M, "select_option_contract", lambda s, a, p: (None, ["DTE yok"]))
    assert M._opsiyon_bacagi("X", sig, None, pmgr, None, st, 1.0, None, None, None, False) == (False, False)
    assert olay[-1] == ("BLOCK", "OPTION_NO_CONTRACT")
    monkeypatch.setattr(M, "select_option_contract", lambda s, a, p: (pick, []))
    red = NS(size_long_option=lambda *a, **k: NS(approved=False, reason="CAP", sizing={}))
    assert M._opsiyon_bacagi("X", sig, None, pmgr, red, st, 1.0, None, None, None, False) == (False, False)
    assert olay[-1] == ("BLOCK", "OPTION_RISK_REJECT") and not acilan
    onay = NS(size_long_option=lambda *a, **k: NS(approved=True, reason="", sizing={"contracts": 2}))
    kesici = NS(record_emit=lambda: olay.append(("EMIT",)))
    assert M._opsiyon_bacagi("X", sig, None, pmgr, onay, st, 1.0, "quant_trend", None, kesici, False) == (True, True)
    # SHORT sinyalin put'u UZUN opsiyon olarak açılır (BULGU-127-1); fiyat prim
    assert acilan == [(SignalAction.LONG, 4.0, "option")] and ("NOTIFY", "SHORT_OPTION") in olay and ("EMIT",) in olay
    olay.clear()
    assert M._opsiyon_bacagi("X", sig, None, pmgr, onay, st, 1.0, None, None, kesici, True) == (True, True)
    assert ("EMIT",) not in olay                                                    # zaten kaydedildiyse ikinci kez yok


# ---------------------------------------------------------------------------
# K1 — kaynak metni testlerinin EN kırılgan sınıfı: girintisi dahil çok satırlı Python metni aramak
# ---------------------------------------------------------------------------


def test_k1_hicbir_test_girintiye_duyarli_python_kaynagi_aramaz():
    """Bu turun refaktörlerinde davranış değişmeden kırılan testlerin ortak deseni: `"if x:\\n            y" in kaynak`.
    Blok bir fonksiyona taşınınca girinti değişir, test düşer; mantık bozulup girinti aynı kalırsa test geçer. Bu desen
    AST karşılaştırmasıyla yazılır (ör. `test_tur127._if_govdesinde`). JavaScript/HTML metni (`;` içerir) kapsam dışı."""
    import ast as _ast
    import re as _re
    from pathlib import Path
    ihlal = []
    for p in sorted((Path(__file__).resolve().parent).glob("test_*.py")):
        agac = _ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        for n in _ast.walk(agac):
            hedef = None
            if isinstance(n, _ast.Compare) and any(isinstance(o, (_ast.In, _ast.NotIn)) for o in n.ops) \
                    and isinstance(n.left, _ast.Constant):
                hedef = n.left.value
            elif isinstance(n, _ast.Call) and getattr(n.func, "attr", "") in ("index", "count", "rindex", "find") \
                    and n.args and isinstance(n.args[0], _ast.Constant):
                hedef = n.args[0].value
            if isinstance(hedef, str) and _re.search(r"\n {4,}\S", hedef) and ";" not in hedef:
                ihlal.append(f"{p.name}:{n.lineno}")
    assert ihlal == [], f"girintiye duyarlı kaynak iddiası (AST ile yaz): {ihlal}"


# ---------------------------------------------------------------------------
# 19 örtük açık bulgudan kodla ele alınanlar: A2/N12 (AI köprüsü kapsam dışı uyarısı), N7 (lab kum havuzu bağlantı
# yasağı), N20 (opsiyon OI arşivi gece görevinde)
# ---------------------------------------------------------------------------


def test_a2_ai_koprusu_quant_stratejide_etkisiz_uyarisi(meta_kip, monkeypatch):
    import nihai.config as C
    meta_kip("off", "quant_trend")
    monkeypatch.setenv("AI_LIVE_MODE", "advise")
    assert any(w.startswith(C.AI_KAPSAM_DISI_ONEKI) for w in C.validate_config()[1])
    monkeypatch.setenv("AI_LIVE_MODE", "off")
    assert not any(w.startswith(C.AI_KAPSAM_DISI_ONEKI) for w in C.validate_config()[1])
    monkeypatch.setenv("AI_LIVE_MODE", "enforce")
    meta_kip("off", "event_breakout")
    assert not any(w.startswith(C.AI_KAPSAM_DISI_ONEKI) for w in C.validate_config()[1])


def test_n7_lab_kum_havuzu_canli_katmanlara_baglanmaz():
    """`ai.lab.run_sandbox` aynı süreçte `exec` çalıştırır; düşman koda karşı güvenlik sınırı DEĞİLDİR (modül docstring'i).
    Bugün web'den ve canlı yoldan çağrılmıyor; bağlanırsa önce alt süreç + işletim sistemi kısıtlaması gerekir. Bu test o
    bağlantının sessizce kurulmasını engeller."""
    import ast as _ast
    from pathlib import Path
    kok = Path(__file__).resolve().parents[1] / "nihai"
    ihlal = []
    for paket in ("web", "execution", "notifier", "data", "signals", "risk"):
        for p in (kok / paket).rglob("*.py"):
            agac = _ast.parse(p.read_text(encoding="utf-8"))
            for n in _ast.walk(agac):
                if isinstance(n, _ast.ImportFrom) and n.module and (n.module == "nihai.ai.lab"
                                                                     or (n.module == "nihai.ai" and any(a.name == "lab" for a in n.names))):
                    ihlal.append(f"{p.name}:{n.lineno}")
                elif isinstance(n, _ast.Import) and any(a.name == "nihai.ai.lab" for a in n.names):
                    ihlal.append(f"{p.name}:{n.lineno}")
                elif isinstance(n, _ast.Attribute) and n.attr == "run_sandbox":
                    ihlal.append(f"{p.name}:{n.lineno}")
    assert ihlal == [], f"lab kum havuzu canlı/web katmanına bağlanmış: {ihlal}"


def test_n20_gece_gorevi_opsiyon_arsivini_fail_soft_kosar():
    from pathlib import Path
    ps = (Path(__file__).resolve().parents[1] / "forward-harness.ps1").read_text(encoding="utf-8-sig")
    i = ps.index("-m nihai.data.option_archive")
    blok = ps[i - 200:i + 400]
    assert '$ErrorActionPreference = "Continue"' in blok and "harness sonucu etkilenmedi" in blok


# ---------------------------------------------------------------------------
# N27 (yeni, Tur-198) — bekçi TEK 1 sn'lik TCP denemesiyle yaşayan süreci öldürüyordu (18.12 19:35, 19.12 06:14)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("betik,fonk", [("predict-watchdog.ps1", "Test-PortUpDayanikli"),
                                        ("hub-watchdog.ps1", "Test-HubUpDayanikli")])
def test_n27_bekci_oldurmeden_once_ardisik_denemeler_ister(betik, fonk):
    from pathlib import Path
    s = (Path(__file__).resolve().parents[1] / betik).read_text(encoding="utf-8-sig")
    govde = s[s.index(f"function {fonk}("):]
    govde = govde[:govde.index("\n}\n") if "\n}\n" in govde else govde.index("\r\n}\r\n")]
    assert "for ($k = 1; $k -le 3; $k++)" in govde and "Start-Sleep -Seconds 5" in govde and "WaitOne(2000" in govde
    assert "flaky" in govde                                                   # geçici kaçırma ölçülür
    dongu = s[s.rindex("while ($true)") if "while ($true)" in s else 0:]
    assert f"if ({fonk} $Port)" in dongu                                      # izleme döngüsü dayanıklı denetimi kullanır


# ---------------------------------------------------------------------------
# N14 — görev sonucu ham ondalık sayıydı (0x800710E0 → 2147946720) ve sağlık panosunda hata gibi görünüyordu
# ---------------------------------------------------------------------------


def test_n14_gorev_sonucu_okunur_ve_normal_kodlar_hata_degil():
    from nihai.web.api_operations import gorev_sonucu
    assert gorev_sonucu(2147946720) == {"hex": "0x800710E0", "anlam": gorev_sonucu(0x800710E0)["anlam"], "hata": False}
    assert "IgnoreNew" in gorev_sonucu(0x800710E0)["anlam"]
    assert gorev_sonucu(0)["anlam"] == "OK" and gorev_sonucu(0)["hata"] is False
    assert gorev_sonucu(267009)["anlam"] == "ÇALIŞIYOR"                              # 0x41301
    assert gorev_sonucu(3221225786)["hata"] is True and "KESİLDİ" in gorev_sonucu(3221225786)["anlam"]
    assert gorev_sonucu(-1073741510)["hex"] == "0xC000013A"                          # işaretli 32 bit gösterim
    assert gorev_sonucu(0x1234)["anlam"] == "BİLİNMEYEN KOD" and gorev_sonucu(0x1234)["hata"] is True
    assert gorev_sonucu(None)["hata"] is None


def test_n14_bekci_ucu_her_goreve_okunur_sonuc_ekler(monkeypatch):
    import nihai.web.api_operations as AO
    monkeypatch.setattr(AO, "_WATCHDOG_ONBELLEK", {"ts": 0.0, "sonuc": None})
    monkeypatch.setattr(AO, "deadman_status", lambda: {"verdict": "SAGLIKLI"})
    monkeypatch.setattr(AO, "_powershell", lambda betik: json.dumps([
        {"name": "NihaiAlgo-PredictWatchdog-SYSTEM", "state": "Running", "last_result": 2147946720},
        {"name": "NihaiAlgo-ForwardHarness-Daily", "state": "Ready", "last_result": 0}]))
    gorevler = AO.watchdogs()["tasks"]
    assert gorevler[0]["last_result_okunur"]["hex"] == "0x800710E0" and gorevler[0]["last_result_okunur"]["hata"] is False
    assert gorevler[1]["last_result_okunur"]["anlam"] == "OK"


# ---------------------------------------------------------------------------
# N24 (sahte karar günlüğü satırı) + N28 (yeni: sıkıştırılan günlerin hunisi LOG_YOK dönüyordu)
# ---------------------------------------------------------------------------


def test_n24_n28_huni_sikistirilmis_gunu_okur_sahte_satiri_saymaz(tmp_path):
    import gzip as _gz

    from nihai.signals.signal_engine import SENTETIK_SATIRLAR, karar_hunisi
    sahte = next(iter(SENTETIK_SATIRLAR))
    gercek = "2026-12-04 16:00:01 | POSITION_OPEN | AAPL LONG 3x @ 280.0000 (signal 279.0) | stop 270.0 | RR 3.00"
    metin = "\n".join([gercek, sahte, "2026-12-04 16:00:02 | SKIP          | MSFT: WAIT @ 400 | RR=0.00 Q=0.00 | NO"]) + "\n"
    with _gz.open(tmp_path / "decision_log_2026_12_04.txt.gz", "wt", encoding="utf-8") as g:
        g.write(metin.replace("\n", "\r\n"))                                      # Windows'ta yazılmış gibi
    r = karar_hunisi(tmp_path / "decision_log_2026_12_04.txt")                   # .txt yok → .gz okunur
    assert r is not None and r["pozisyon_acilis"] == 1 and r["sentetik_dislanan"] == 1 and r["toplam_deneme"] == 1
    (tmp_path / "decision_log_2026_12_05.txt").write_text(gercek + "\n", encoding="utf-8")
    r2 = karar_hunisi(tmp_path / "decision_log_2026_12_05.txt")
    assert r2 is not None and r2["pozisyon_acilis"] == 1 and r2["sentetik_dislanan"] == 0
    assert karar_hunisi(tmp_path / "decision_log_2026_12_06.txt") is None       # ikisi de yok → None (uç LOG_YOK)


# ---------------------------------------------------------------------------
# N2b — aynı girişin FARKLI saat/fiyatla ikinci kapanışı (cift_kapanislar çıkış fiyatı da anahtarda olduğu için görmez)
# ---------------------------------------------------------------------------


def test_n2b_ikinci_kapanis_ilk_kapanistan_sonrakileri_sayar_ciftleri_saymaz():
    import pandas as pd

    from nihai.tax_report import cift_kapanislar, ikinci_kapanislar
    df = pd.DataFrame([
        # TPL: ilk kapanış 12:43, ikincisi ertesi gün (defter sırası ters yazılmış olabilir → zaman sırasıyla)
        dict(symbol="TPL", side="SHORT", entry_time="2026-09-15T12:13:55", quantity=10,
             exit_time="2026-09-16T10:55:54", exit_price=354.5, realized_pnl=244.0),
        dict(symbol="TPL", side="SHORT", entry_time="2026-09-15T12:13:55", quantity=10,
             exit_time="2026-09-15T12:43:12", exit_price=374.9, realized_pnl=-32.0),
        # DIS: aynı fiyatla iki satır = ÇİFT kapanış (ikinci kapanış SAYILMAZ)
        dict(symbol="DIS", side="LONG", entry_time="2026-07-17T10:08:29", quantity=5,
             exit_time="2026-07-17T10:25:49", exit_price=98.5, realized_pnl=-18.0),
        dict(symbol="DIS", side="LONG", entry_time="2026-07-17T10:08:29", quantity=5,
             exit_time="2026-07-17T10:26:17", exit_price=98.5, realized_pnl=-18.0),
        # tekil işlem
        dict(symbol="AAPL", side="LONG", entry_time="2026-07-17T10:00:00", quantity=1,
             exit_time="2026-07-17T11:00:00", exit_price=200.0, realized_pnl=5.0),
    ])
    ik = ikinci_kapanislar(df)
    assert ik["n"] == 1 and ik["grup"] == 1 and ik["pnl"] == 244.0       # SONRAKİ (ertesi gün) kapanış fazla sayılır
    assert ik["ornek"] == ["TPL 2026-09-15T12:13:55 ×10"]
    assert cift_kapanislar(df)["n"] == 1                                  # iki sınıf ayrık
    assert ikinci_kapanislar(pd.DataFrame())["n"] == 0
    assert ikinci_kapanislar(df.drop(columns=["exit_time"]))["n"] == 0


def test_n2b_gece_ozeti_ikinci_kapanisi_yazar(monkeypatch, tmp_path):
    import pandas as pd

    from nihai.notifier import daily_summary as DS
    metin = DS.build_summary({"today": "2026-12-19", "ikinci_kapanis": {"n": 10, "grup": 10, "pnl": 20966.78}})
    assert "10 ikinci kapanış" in metin and "+20,967 $" in metin
    assert "ikinci kapanış" not in DS.build_summary({"today": "2026-12-19", "ikinci_kapanis": {"n": 0}})
    pd.DataFrame([dict(symbol="A", side="LONG", entry_time="t0", quantity=1, exit_time="2026-01-01T10:00", exit_price=1.0,
                       realized_pnl=1.0),
                  dict(symbol="A", side="LONG", entry_time="t0", quantity=1, exit_time="2026-01-01T11:00", exit_price=2.0,
                       realized_pnl=2.0)]).to_csv(tmp_path / "trades.csv", index=False)
    monkeypatch.setattr("nihai.config.DATA_DIR", tmp_path)
    assert DS._ikinci_kapanis()["n"] == 1                                 # collect'in okuyucusu canlı defteri okur
