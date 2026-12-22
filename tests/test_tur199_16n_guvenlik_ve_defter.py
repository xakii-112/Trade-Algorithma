"""Tur-199 (16. Nesil) güvenlik, defter arşivi, zaman sözleşmesi, bildirim ve operasyon kilit testleri.

Tüm testler yalıtılmış `tmp_path` üzerinde çalışır ve ağ çağrısı yapmaz. Girintiye duyarlı çok satırlı kaynak-metin
iddiası içermez (K1 kuralı).
"""
from __future__ import annotations

import csv
import gzip
import math
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient


# --------------------------------------------------------------------------- 16K-1: _GET_YAN_ETKI + LLM refresh
def test_16k1_uc_boyut_ve_opsiyon_capraz_koken_ve_token_kapisi(monkeypatch):
    from nihai.web import web_dashboard as wd

    monkeypatch.setattr(wd, "WEB_TOKEN", "tur199-gizli")
    tc = TestClient(wd.app)
    korunan = [
        "/api/3b/sahne?model=opsiyon_yuzeyi",
        "/api/3b/disa_aktar?model=opsiyon_yuzeyi&bicim=json",
        "/api/opsiyon/fiyatla",
        "/api/opsiyon/tahmin?symbol=SPY",
        "/api/opsiyon/degerlendir?s=100&k=100&gun=30&prim=5&sigma_elle=0.2",
        "/api/opsiyon/zincir?symbol=SPY",
    ]
    for yol in korunan:
        r_tok = tc.get(yol)
        assert r_tok.status_code == 401, (yol, r_tok.status_code)
        r_csrf = tc.get(yol, headers={"Origin": "https://evil.example", "X-Auth-Token": "tur199-gizli"})
        assert r_csrf.status_code == 403, (yol, r_csrf.status_code)

    # Katalog salt-okunur ve açık kalmalı
    assert tc.get("/api/3b/katalog").status_code == 200


def test_16k1_llm_refresh_gecersiz_sembol_ve_saat_geri(monkeypatch):
    from nihai.web import web_dashboard as wd

    monkeypatch.delenv("WEB_TOKEN", raising=False)
    monkeypatch.setattr(wd, "_LLM_YENILEME_SON", {})
    monkeypatch.setattr(wd, "_LLM_YENILEME_HARCAMA", [])
    tc = TestClient(wd.app)
    for kotu in ("../etc", "A" * 13, "AAPL;rm", ".."):
        r = tc.post("/api/llm-events/refresh", params={"symbol": kotu})
        assert r.status_code == 400, (kotu, r.status_code)
    assert wd._LLM_YENILEME_SON == {}

    # Saat geriye giderse soğuma sonsuza kadar kilitlenmez
    assert wd._llm_yenileme_izni("SPY", 5, simdi=5000.0)[0] is True
    assert wd._llm_yenileme_izni("SPY", 5, simdi=100.0)[0] is True


# --------------------------------------------------------------------------- 16K-2: defter_arsivi
def test_16k2_bozuk_gz_ve_bozuk_utf8_cokmez(tmp_path: Path):
    from nihai import defter_arsivi as da
    from nihai import observability as obs

    yol = tmp_path / "ai_decisions.jsonl"
    arsiv = da.arsiv_dizini(yol)
    arsiv.mkdir(parents=True, exist_ok=True)
    # Geçerli gzip başlığına sahip bozuk sıkıştırılmış gövde (zlib.error üretir)
    (arsiv / "ai_decisions_2025-01.jsonl.gz").write_bytes(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xffBOZUK")
    # Geçersiz ay adlı dosya arsiv_aylari'ndan elenir
    (arsiv / "ai_decisions_2025-99.jsonl.gz").write_bytes(b"gecersiz")
    (arsiv / "ai_decisions_2025-02_ekstra.jsonl.gz").write_bytes(b"gecersiz")
    assert da.arsiv_aylari(yol) == ["2025-01"]

    # Canlı dosyada tek bozuk UTF-8 baytı tüm satirlar() akışını çökertmemeli
    yol.write_bytes(b'{"ts":"2026-12-01T00:00:00+00:00","x":"\xff"}\n{"ts":"2026-12-02T00:00:00+00:00","ok":1}\n')
    onceki = obs.yutulan_sayaclari().get("defter_arsivi.okuma", 0)
    okunan = list(da.satirlar(yol))
    assert len(okunan) == 2
    assert obs.yutulan_sayaclari().get("defter_arsivi.okuma", 0) > onceki
    assert da.arsiv_satir_sayisi(yol) == 0


def test_16k2_csv_arsiv_eski_sutun_koruma_ve_gecersiz_ay(tmp_path: Path):
    from nihai import defter_arsivi as da

    yol = tmp_path / "predictions_log.csv"
    arsiv = da.arsiv_dizini(yol)
    arsiv.mkdir(parents=True, exist_ok=True)
    hedef = arsiv / "predictions_log_2025-01.csv.gz"
    with gzip.open(hedef, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "interval", "bar_ts", "logged_at", "resolved_at", "cozum_kaynagi"])
        w.writerow(["AAPL", "1d", "2025-01-02", "2025-01-02 10:00:00", "2025-01-03 10:00:00", "alpaca"])

    with yol.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "interval", "bar_ts", "logged_at", "resolved_at"])
        w.writerow(["MSFT", "1d", "2025-01-03", "2025-01-03 10:00:00", "2025-01-04 10:00:00"])
        w.writerow(["BAD", "1d", "2025-99-01", "2025-99-01 10:00:00", "2025-99-02 10:00:00"])
        w.writerow(["NEW", "1d", "2026-12-01", "2026-12-01 10:00:00", "2026-12-02 10:00:00"])

    sonuc = da.csv_arsivle(yol, tut_ay=3, kosul="resolved_at", simdi=datetime(2026, 12, 20, tzinfo=UTC))
    assert sonuc["tasinan"] == {"2025-01": 1}

    with gzip.open(hedef, "rt", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    aapl = next(r for r in rows if r["symbol"] == "AAPL")
    assert aapl["cozum_kaynagi"] == "alpaca"

    # Geçersiz ay ("2025-99") canlıda kalmalı
    canli = yol.read_text(encoding="utf-8")
    assert "BAD" in canli and "NEW" in canli and "MSFT" not in canli


def test_16k2_csv_cerceve_dtype_ve_coklu_kume_ve_eksik_canli(tmp_path: Path):
    from nihai import defter_arsivi as da

    yol = tmp_path / "predictions_log.csv"
    arsiv = da.arsiv_dizini(yol)
    arsiv.mkdir(parents=True, exist_ok=True)
    with gzip.open(arsiv / "predictions_log_2025-01.csv.gz", "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "interval", "bar_ts", "val", "resolved_at"])
        # Arşivde iki kopya (tamamı çözülmüş → pandas int okur)
        w.writerow(["SPY", "1d", "2025-01-02", "1", "2025-01-03"])
        w.writerow(["SPY", "1d", "2025-01-02", "1", "2025-01-03"])

    # Canlı dosya yokken yalnızca arşiv dönmeli
    sadece_arsiv = da.csv_cerceve(yol)
    assert len(sadece_arsiv) == 2

    # Canlıda 1 kopya + 1 çözülmemiş (boş → pandas val sütununu float 1.0 okur)
    with yol.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "interval", "bar_ts", "val", "resolved_at"])
        w.writerow(["SPY", "1d", "2025-01-02", "1", "2025-01-03"])
        w.writerow(["QQQ", "1d", "2026-12-01", "", ""])

    df = da.csv_cerceve(yol, compression=None)
    # 2 arşiv + 1 canlı çakışmasından yalnızca 1 kopya düşülür → toplam 3 satır (2 SPY + 1 QQQ)
    assert len(df) == 3
    assert int((df["symbol"] == "SPY").sum()) == 2

    # DictReader birleştirme de çoklu-küme mantığını korumalı
    sat = da.csv_satirlari(yol)
    assert len(sat) == 3
    assert sum(1 for r in sat if r["symbol"] == "SPY") == 2


def test_16k2_csv_arsivle_malforme_tirnak_ve_tmp_temizlik(tmp_path: Path):
    from nihai import defter_arsivi as da

    yol = tmp_path / "predictions_log.csv"
    yol.write_text(
        'symbol,interval,bar_ts,logged_at,resolved_at,note\n'
        'AAA,1d,2025-01-02,2025-01-02 10:00:00,2025-01-03 10:00:00,"a\nb"\n'
        'BBB,1d,2026-12-01,2026-12-01 10:00:00,2026-12-02 10:00:00,ok\n',
        encoding="utf-8",
    )
    sonuc = da.csv_arsivle(yol, tut_ay=3, kosul="resolved_at", simdi=datetime(2026, 12, 20, tzinfo=UTC))
    assert sonuc["tasinan"] == {"2025-01": 1}

    # Yazım sırasında hata olursa .tmp dosyası temizlenmeli
    yol2 = tmp_path / "ai_decisions.jsonl"
    yol2.write_text('{"ts":"2025-01-02T00:00:00+00:00"}\n', encoding="utf-8")
    with patch.object(da, "atomic_replace", side_effect=OSError("disk dolu")):
        with pytest.raises(OSError, match="disk dolu"):
            da.arsivle(yol2, tut_ay=2, simdi=datetime(2026, 12, 20, tzinfo=UTC))
    assert list(da.arsiv_dizini(yol2).glob("*.tmp")) == []


# --------------------------------------------------------------------------- 16Y-4: zaman_sozlesmesi
def test_16y4_zaman_sozlesmesi_nat_bool_csv_jsonl_ve_tolerans(tmp_path: Path):
    from nihai import zaman_sozlesmesi as zs

    assert zs.utc(pd.NaT, zs.ET) is None
    assert zs.utc(True, zs.ET) is None
    assert zs.utc(float("nan"), zs.YEREL) is None
    s = zs.sutun_utc("trades.csv", "entry_time", pd.Series([pd.NaT, "2026-12-10 09:30:00", None]))
    assert s.iloc[0] is None and s.iloc[1] is not None and s.iloc[2] is None

    # Tırnak içi virgüllü CSV ve non-dict JSONL
    csv_p = tmp_path / "a.csv"
    csv_p.write_text('symbol,note,timestamp\nSPY,"foo,bar",2026-12-10 10:00:00\n', encoding="utf-8")
    assert zs._son_deger(csv_p, "timestamp") == "2026-12-10 10:00:00"

    jl_p = tmp_path / "b.jsonl"
    jl_p.write_text('{"ts":"2026-12-10T15:00:00+00:00"}\n[1,2,3]\n"str"\n', encoding="utf-8")
    assert zs._son_deger(jl_p, "ts") == "2026-12-10T15:00:00+00:00"

    with pytest.raises(ValueError):
        zs.denetle(data_dir=tmp_path, log_dir=tmp_path, tolerans_dk=True)
    with pytest.raises(ValueError):
        zs.denetle(data_dir=tmp_path, log_dir=tmp_path, tolerans_dk=-1.0)


# --------------------------------------------------------------------------- 16Y-5: yerel_bildirim
def test_16y5_yerel_bildirim_xml_temiz_ve_soguma(tmp_path: Path, monkeypatch):
    from nihai.notifier import yerel_bildirim as yb

    monkeypatch.setattr(yb, "_log_dir", lambda: tmp_path)
    monkeypatch.setattr(yb.sys, "platform", "win32")
    monkeypatch.setenv("YEREL_BILDIRIM", "on")
    yakalanan: list[tuple[str, str]] = []

    def sahte(b: str, m: str) -> int:
        yakalanan.append((b, m))
        return 0

    assert yb.gonder("KRITIK", "test\x00\x07\x1f mesaj", telegram_acik=False, simdi=100.0, kosucu=sahte) is True
    assert "\x00" not in yakalanan[0][1] and "\x07" not in yakalanan[0][1] and "\x1f" not in yakalanan[0][1]

    # bool / NaN / gelecek zaman damgası soğumayı kilitlememeli
    (tmp_path / yb._DURUM_DOSYASI).write_text('{"KRITIK": true}', encoding="utf-8")
    assert yb.gonder("KRITIK", "tekrar1", telegram_acik=False, simdi=101.0, kosucu=sahte) is True
    (tmp_path / yb._DURUM_DOSYASI).write_text('{"KRITIK": 9999999999.0}', encoding="utf-8")
    assert yb.gonder("KRITIK", "tekrar2", telegram_acik=False, simdi=102.0, kosucu=sahte) is True
    assert len(yakalanan) == 3


# --------------------------------------------------------------------------- 16Y-6: signal_engine bozuk .gz
def test_16y6_karar_hunisi_bozuk_gz_none_doner(tmp_path: Path):
    from nihai.signals import signal_engine as se

    gz = tmp_path / "decision_log_2026_12_04.txt.gz"
    gz.write_bytes(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xffBOZUK")
    assert se.karar_hunisi(tmp_path / "decision_log_2026_12_04.txt") is None


# --------------------------------------------------------------------------- 16Y-7: tax_report karma tarih + NaN grup
def test_16y7_ikinci_kapanislar_karma_tarih_ve_nan_grup():
    from nihai import tax_report as tr

    df = pd.DataFrame([
        {"symbol": "AAPL", "side": "LONG", "entry_time": "2026-09-14 09:35:00",
         "exit_time": "2026-09-14 10:00:00", "quantity": 10, "exit_price": 100.0, "realized_pnl": 50.0},
        {"symbol": "AAPL", "side": "LONG", "entry_time": "2026-09-14 09:35:00",
         "exit_time": "2026-09-14 10:00:01.123456", "quantity": 10, "exit_price": 101.0, "realized_pnl": 60.0},
        {"symbol": "MSFT", "side": None, "entry_time": "2026-09-14 09:35:00",
         "exit_time": "2026-09-14 10:00:00", "quantity": 5, "exit_price": 200.0, "realized_pnl": -10.0},
        {"symbol": "MSFT", "side": None, "entry_time": "2026-09-14 09:35:00",
         "exit_time": "2026-09-14 10:00:05", "quantity": 5, "exit_price": 202.0, "realized_pnl": -20.0},
    ])
    res = tr.ikinci_kapanislar(df)
    assert res["n"] == 2
    assert res["grup"] == 2
    assert res["pnl"] == pytest.approx(40.0)


# --------------------------------------------------------------------------- 16Y-8: risk_manager & config N1
def test_16y8_n1_bool_ve_sonlu_olmayan_open_pnl(monkeypatch):
    from dataclasses import replace

    from nihai import config as C
    from nihai.risk import risk_manager as rm

    orig_cfg = C.CONFIG
    cfg_stop_bool = replace(orig_cfg, portfolio=replace(orig_cfg.portfolio, min_stop_distance_pct=True))
    monkeypatch.setattr(rm, "CONFIG", cfg_stop_bool)
    assert rm._etkin_stop_mesafesi(100.0, 99.5) == pytest.approx(0.5)

    cfg_notional_bool = replace(orig_cfg, portfolio=replace(orig_cfg.portfolio, max_position_notional_pct=True, min_stop_distance_pct=0.01))
    monkeypatch.setattr(C, "CONFIG", cfg_notional_bool)
    hatalar, _ = C.validate_config()
    assert any("MAX_POSITION_NOTIONAL_PCT" in h for h in hatalar)

    cfg_piyasa = replace(orig_cfg, portfolio=replace(orig_cfg.portfolio, max_position_notional_pct=1.25, tavan_piyasa_degeri=True))
    monkeypatch.setattr(rm, "CONFIG", cfg_piyasa)
    st = rm.PortfolioState(equity=10_000.0, ath_equity=10_000.0, cash_balance=10_000.0)
    mgr = rm.RiskManager(st)
    with patch.object(rm.PortfolioState, "open_pnl", new=property(lambda self: float("nan"))):
        units, _ = mgr._magnitude_cap_units(100.0, 0.0, 1)
        assert units == 0.0
    with patch.object(rm.PortfolioState, "open_pnl", new=property(lambda self: -20_000.0)):
        assert mgr._apply_cap_aware(100, 100.0, 0.0, 1)[0] == 0
        # Limit (e) tek başına (alım gücü ve net yönsel kapalıyken) negatif değil tam 0.0 döndürmeli
        cfg_sadece_e = replace(
            orig_cfg,
            portfolio=replace(orig_cfg.portfolio, max_position_notional_pct=1.25, tavan_piyasa_degeri=True),
            regulation=replace(orig_cfg.regulation, reg_t_initial_margin=0.0),
        )
        monkeypatch.setattr(rm, "CONFIG", cfg_sadece_e)
        units_e, bag = mgr._magnitude_cap_units(100.0, 0.0, 0)
        assert units_e == 0.0 and bag == "MAX_POSITION_NOTIONAL_PCT_125%"


# --------------------------------------------------------------------------- 16Y-9: alpaca_stream_provider TTL
def test_16y9_ref_close_bayat_dakika_tamponunu_reddeder():
    from collections import deque

    from nihai.data import alpaca_stream_provider as asp

    sp = asp.AlpacaStreamProvider(symbols=["IBM"])
    eski_ts = datetime.now(UTC) - timedelta(seconds=asp.QUOTE_SANITY_REF_TTL_SEC + 120)
    sp._minutes["IBM"] = deque([(eski_ts, 270.0, 272.0, 269.0, 271.0, 100.0)])
    sp._minutes_mono["IBM"] = time.monotonic() - asp.QUOTE_SANITY_REF_TTL_SEC - 10
    assert sp._ref_close("IBM") is None

    # Mono kaydı yokken doğrudan enjekte edilmiş bayat UTC bar da reddedilmeli
    sp._minutes_mono.clear()
    assert sp._ref_close("IBM") is None

    # Taze bar kabul edilmeli
    taze_ts = datetime.now(UTC)
    sp._minutes["IBM"] = deque([(taze_ts, 270.0, 272.0, 269.0, 271.5, 100.0)])
    sp._minutes_mono["IBM"] = time.monotonic()
    assert sp._ref_close("IBM") == pytest.approx(271.5)


# --------------------------------------------------------------------------- 16O-3: gun_ici_rv
def test_16o3_gun_ici_rv_tz_aware_bos_ve_sembol(tmp_path: Path):
    from nihai.data import gun_ici_rv as gr

    assert gr._dosyalar("..") == []
    assert gr._dosyalar("SPY..A") == []
    assert gr._dosyalar("-BAD") == []

    # Tümü geçersiz → boş şema
    bos = pd.DataFrame({"open": ["x", -1.0], "close": [0.0, float("nan")]},
                       index=pd.date_range("2026-01-02 14:30", periods=2, freq="min"))
    assert gr.gunluk_hesapla(bos).empty

    # tz-aware UTC indeks çökmeden işlenmeli
    idx = pd.date_range("2026-01-02 14:30", periods=10, freq="min", tz="UTC")
    df = pd.DataFrame({"open": [100.0 + i * 0.1 for i in range(10)],
                       "close": [100.05 + i * 0.1 for i in range(10)]}, index=idx)
    out = gr.gunluk_hesapla(df)
    assert len(out) == 1 and int(out["n_bar"].iloc[0]) == 10

    # Yazım hatasında .tmp artığı kalmamalı
    kaynak = tmp_path / "sip_1m"
    kaynak.mkdir()
    df.tz_localize(None).to_parquet(kaynak / "TEST_2026.parquet")
    onb = tmp_path / "onb"
    with patch("nihai.atomic_io.atomic_replace", side_effect=OSError("kilitli")):
        son = gr.gunluk_seri("TEST", kaynaklar=(kaynak,), onbellek=onb)
    assert son is not None and len(son) == 1
    assert list(onb.glob("*.tmp")) == []


# --------------------------------------------------------------------------- 16O-4: api_operations.gorev_sonucu
@pytest.mark.parametrize("girdi", [False, True, None, float("inf"), float("nan"), 1.5, 1 << 32, -(1 << 32)])
def test_16o4_gorev_sonucu_gecersiz_girdiler_olculemedi(girdi):
    from nihai.web import api_operations as ao

    r = ao.gorev_sonucu(girdi)
    assert r == {"hex": None, "anlam": "ÖLÇÜLEMEDİ", "hata": None}


def test_16o4_gorev_sonucu_gecerli_kodlar():
    from nihai.web import api_operations as ao

    assert ao.gorev_sonucu(0)["anlam"] == "OK"
    assert ao.gorev_sonucu(0x800710E0)["hata"] is False
    assert ao.gorev_sonucu(-2147020576)["hex"] == "0x800710E0"


# --------------------------------------------------------------------------- 16O-5: observability
def test_16o5_observability_record_loop_ve_etiket_cr():
    from nihai import observability as obs

    assert obs.record_loop("tur199_test", True, esik=1.0) is False
    assert obs.record_loop("tur199_test", -5.0, esik=1.0) is False
    assert obs.record_loop("tur199_test", math.inf, esik=1.0) is False
    assert obs.record_loop("tur199_test", 2.0, esik=True) is False
    assert obs.record_loop("tur199_test", 2.0, esik=1.0) is True
    assert obs._etiket("a\rb\nc\"d\\e") == 'a\\rb\\nc\\"d\\\\e'
