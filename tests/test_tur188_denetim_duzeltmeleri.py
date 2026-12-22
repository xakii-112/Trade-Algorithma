"""Tur-188 — kendi salt-okunur denetimimin (2026-12-17) bulgularının düzeltmeleri.

Her test, kusurun KENDİSİNİ yeniden üreten girdiyle davranışı sınar (kaynak metni saymaz):
  * BULGU-188-1 (R5)  B-4 kotasyon kapısının çapası günlük bar (dünün kapanışı) olabiliyordu → %3'ü aşan GERÇEK
                      gün-içi hareketin kotasyonu reddediliyordu (14.12 IBM açık pozisyon %3,23).
  * BULGU-188-2       gece görevi `log_retention --apply` karar günlüklerini 30 günde KALICI siliyordu (16.12'de 11
                      dosya); `prune_logs` de her başlatmada en yeni 30 dışını siliyordu.
  * BULGU-188-3 (N23) `nihai.execution.main` İÇE AKTARILINCA üretim system.log'una bağlanıyor ve `prune_logs` koşuyordu.
  * BULGU-188-4 (N16) tek `.prev.log` yuvası ölen sürecin stderr'ini eziyordu; başlatma/çıkış izi yoktu.
  * BULGU-188-5 (N19) defter kilidi alınamayınca tahmin turu sessizce düşüyordu.
  * BULGU-188-6 (N25) 400 bar penceresinden eski satır derin çekim denenmeden UNRESOLVABLE oluyordu.
  * BULGU-188-7 (N2)  defterdeki çift kapanışlar hiçbir okuyucuda görünmüyordu.
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

KOK = Path(__file__).resolve().parents[1]


# ============================================================================ BULGU-188-1
class _FakeQuote:
    def __init__(self, bid: float, ask: float):
        self.bid_price = bid
        self.ask_price = ask
        self.timestamp = None


class _FakeClient:
    def __init__(self, bars: pd.DataFrame, quote: _FakeQuote):
        self._bars, self._quote = bars, quote

    def get_stock_bars(self, req):           # noqa: ARG002
        return type("R", (), {"df": self._bars})()

    def get_stock_latest_quote(self, req):   # noqa: ARG002
        return self._quote


def _alpaca_bars(close: float, gunluk: bool) -> pd.DataFrame:
    zaman = (["2026-12-11 05:00", "2026-12-12 05:00"] if gunluk else ["2026-12-14 19:00", "2026-12-14 20:00"])
    idx = pd.MultiIndex.from_tuples([("IBM", pd.Timestamp(z, tz="UTC")) for z in zaman], names=["symbol", "timestamp"])
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1000}, index=idx)


def _saglayici(close: float, gunluk: bool, bid: float, ask: float):
    from nihai.data.alpaca_provider import AlpacaProvider
    return AlpacaProvider(api_key="k", secret_key="s",
                          data_client=_FakeClient(_alpaca_bars(close, gunluk), _FakeQuote(bid, ask)))


def test_188_1_gunluk_bar_capa_olmaz_gercek_bosluk_kotasyonu_gecer():
    """14.12 IBM: dünkü kapanış 271,95, canlı 280,73 (%3,23) → eskiden RET (yfinance'e düşüş). Artık geçer."""
    prov = _saglayici(271.95, gunluk=True, bid=280.70, ask=280.76)
    prov.get_bars("IBM", "1d", 2)
    assert prov._last_close == {}                       # günlük bar çapa yazmadı
    q = prov.get_quote("IBM")
    assert q is not None and q.last == pytest.approx(280.73, abs=0.01)


def test_188_1_gun_ici_capa_bayat_kotasyonu_hala_eler():
    """Koruma kaybolmadı: gün-içi barın kapanışına göre %6 sapan (bayat IEX) kotasyon yine elenir."""
    prov = _saglayici(333.48, gunluk=False, bid=311.77, ask=312.39)
    prov.get_bars("IBM", "1h", 2)
    assert "IBM" in prov._last_close
    assert prov.get_quote("IBM") is None


def test_188_1_gun_ici_mi():
    from nihai.data.alpaca_provider import gun_ici_mi
    assert all(gun_ici_mi(x) for x in ("1m", "5m", "15m", "1h"))
    assert not any(gun_ici_mi(x) for x in ("1d", "1wk", "1mo", "", None, 5))


def _akis():
    import threading

    from nihai.data.alpaca_stream_provider import AlpacaStreamProvider
    sp = AlpacaStreamProvider.__new__(AlpacaStreamProvider)
    sp._lock = threading.RLock()
    sp._quotes, sp._trades, sp._minutes = {}, {}, {}
    sp._subscribed = {"IBM"}
    sp._stream_ok = False
    sp._stream = None
    sp._max_symbols = 30
    return sp


def _duz(close: float) -> pd.DataFrame:
    idx = pd.to_datetime(["2026-12-14 19:00", "2026-12-14 20:00"])
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 100}, index=idx)


def test_188_1_akis_gunluk_ve_bayat_seed_capa_olmaz():
    from nihai.data.alpaca_provider import QUOTE_SANITY_REF_TTL_SEC
    sp = _akis()
    sp._seed = {("IBM", "1d"): (time.monotonic(), _duz(271.95), 300)}
    assert sp._ref_close("IBM") is None                                   # eskiden 271,95 (dünkü kapanış)
    sp._seed = {("IBM", "1h"): (time.monotonic() - QUOTE_SANITY_REF_TTL_SEC - 5, _duz(271.95), 200)}
    assert sp._ref_close("IBM") is None                                   # bayat gün-içi seed de çapa değil
    sp._seed = {("IBM", "1h"): (time.monotonic(), _duz(279.00), 200),
                ("IBM", "1d"): (time.monotonic() + 1, _duz(271.95), 300)}
    assert sp._ref_close("IBM") == pytest.approx(279.00)                  # taze gün-içi seed kazanır


def test_188_1_akis_kotasyonu_gunluk_seedle_reddedilmez():
    from nihai.data.data_provider import Quote
    sp = _akis()
    sp._seed = {("IBM", "1d"): (time.monotonic(), _duz(271.95), 300)}
    sp._quotes = {"IBM": Quote(symbol="IBM", bid=280.70, ask=280.76, last=280.73,
                               timestamp=pd.Timestamp("2026-12-14 20:00", tz="UTC"))}
    rest_cagri = []
    sp._rest = type("R", (), {"get_quote": staticmethod(lambda s: rest_cagri.append(s))})()
    q = sp.get_quote("IBM")
    assert q is not None and q.last == pytest.approx(280.73, abs=0.01)
    assert rest_cagri == []                                               # REST'e (ve yfinance'e) düşülmedi


# ============================================================================ BULGU-188-2
BUGUN = date(2026, 12, 17)


def _yaz(kok: Path, ad: str, kb: int = 1) -> Path:
    p = kok / ad
    p.write_text("x" * (kb * 1024), encoding="utf-8")
    return p


def _gun(n: int) -> str:
    return (BUGUN - timedelta(days=n)).strftime("%Y_%m_%d")


def test_188_2_karar_gunlugu_varsayilan_silinmez_ama_sikistirilir(tmp_path):
    from nihai import log_retention as lr
    eski_txt = _yaz(tmp_path, f"decision_log_{_gun(60)}.txt", kb=8)
    eski_gz = _yaz(tmp_path, f"decision_log_{_gun(45)}.txt.gz")
    arsiv = _yaz(tmp_path, "trade_log_20261001_120000.txt")
    # silme: yalnız işlem günlüğü arşivi (karar günlükleri varsayılan ASLA)
    assert {a.yol.name for a in lr.adaylar(tmp_path, days=30, today=BUGUN)} == {arsiv.name}
    # sıkıştırma: 60 günlük ham karar günlüğü artık "silme bandında" sayılmaz → gzip'lenir (eskiden atlanırdı)
    assert {a.yol.name for a in lr.sikistirma_adaylari(tmp_path, 7, 30, today=BUGUN)} == {eski_txt.name}
    lr.compress(tmp_path, 7, 30, apply=True, today=BUGUN)
    ozet = lr.purge(tmp_path, days=30, apply=True, today=BUGUN)
    assert ozet["silinen"] == 1 and not arsiv.exists()
    assert not eski_txt.exists() and Path(str(eski_txt) + ".gz").exists() and eski_gz.exists()
    with gzip.open(Path(str(eski_txt) + ".gz"), "rt", encoding="utf-8") as f:
        assert f.read() == "x" * 8 * 1024
    # açık izinle (karar_days) eski davranış hâlâ seçilebilir
    assert len(lr.adaylar(tmp_path, days=30, today=BUGUN, karar_days=30)) == 2


def test_188_2_cli_karar_politikasini_yazar(monkeypatch, capsys, tmp_path):
    from nihai import log_retention as lr
    monkeypatch.setattr(lr, "LOG_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["log_retention"])
    lr.main()
    assert "karar günlükleri: asla" in capsys.readouterr().out


def test_188_2_prune_logs_karar_gunluklerini_silmez(monkeypatch, tmp_path):
    from nihai.signals import signal_engine as se
    monkeypatch.setattr(se, "LOG_DIR", tmp_path)
    for i in range(40):
        p = _yaz(tmp_path, f"decision_log_{_gun(100 + i)}.txt")
        os.utime(p, (time.time() - (100 + i) * 86400,) * 2)
    assert se.KEEP_DECISION_LOGS == 0
    assert se.prune_logs()["decision_logs"] == 0
    assert len(list(tmp_path.glob("decision_log_*.txt"))) == 40           # eskiden 10'u silinirdi


# ============================================================================ BULGU-188-3
def test_188_3_main_ice_aktarma_uretim_loguna_baglanmaz_ve_silmez(tmp_path):
    """Ajan/elle betik `import nihai.execution.main` yapınca ne system.log açılır ne de arşivler budanır;
    giriş noktası `dosya_logunu_bagla()` ikisini de yapar."""
    logs, data = tmp_path / "logs", tmp_path / "data"
    logs.mkdir()
    data.mkdir()
    for i in range(1, 8):
        (logs / f"trade_log_2026010{i}_120000.txt").write_text("x", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "NIHAI_DISABLE_FILE_LOG"}
    env.update(NIHAI_LOG_DIR=str(logs), NIHAI_DATA_DIR=str(data), PYTHONIOENCODING="utf-8")
    betik = ("import json, nihai.execution.main as m\n"
             "from nihai.config import LOG_DIR\n"
             "o = [(LOG_DIR/'system.log').exists(), len(list(LOG_DIR.glob('trade_log_*.txt')))]\n"
             "b = m.dosya_logunu_bagla(); b2 = m.dosya_logunu_bagla()\n"
             "from loguru import logger; logger.info('deneme')\n"
             "print('SONUC', json.dumps(o + [b, b2, (LOG_DIR/'system.log').exists(),"
             " len(list(LOG_DIR.glob('trade_log_*.txt')))]))\n")
    r = subprocess.run([sys.executable, "-B", "-c", betik], cwd=KOK, env=env, capture_output=True,
                       text=True, encoding="utf-8", timeout=180)
    satir = next(s for s in r.stdout.splitlines() if s.startswith("SONUC"))
    ice_aktarma_log, ice_aktarma_arsiv, bagladi, ikinci, son_log, son_arsiv = json.loads(satir[6:])
    assert (ice_aktarma_log, ice_aktarma_arsiv) == (False, 7)            # içe aktarma: yan etki YOK
    assert (bagladi, ikinci, son_log, son_arsiv) == (True, False, True, 5)


def test_188_3_duo_giris_noktasi_logu_baglar():
    kaynak = (KOK / "research" / "duo.py").read_text(encoding="utf-8")
    ana = kaynak[kaynak.index('if __name__ == "__main__":'):]
    assert "dosya_logunu_bagla()" in ana


# ============================================================================ BULGU-188-4
def test_188_4_surec_izi_baslangic_ve_cikis_satiri(monkeypatch, tmp_path):
    import atexit
    import faulthandler

    from loguru import logger

    import nihai.execution.main as m
    monkeypatch.setattr(m, "LOG_DIR", tmp_path)
    kayit: list[str] = []
    sink = logger.add(lambda msg: kayit.append(str(msg)), level="INFO")
    cikislar: list = []
    etkin: list = []
    monkeypatch.setattr(atexit, "register", lambda f: cikislar.append(f))
    monkeypatch.setattr(faulthandler, "enable", lambda **k: etkin.append(k))   # pytest'in kendi faulthandler'ı bozulmasın
    try:
        m._surec_izi_bagla()
        assert len(cikislar) == 1 and len(etkin) == 1 and etkin[0].get("all_threads") is True
        cikislar[0]()
    finally:
        logger.remove(sink)
        f = etkin[0]["file"] if etkin else None
        if f is not None:
            f.close()
    metin = "".join(kayit)
    assert f"süreç başladı | PID {os.getpid()}" in metin and "süreç çıkıyor" in metin
    assert f"--- PID {os.getpid()} başladı" in (tmp_path / "main_faulthandler.log").read_text(encoding="utf-8")


def _ps() -> str | None:
    return shutil.which("powershell") or shutil.which("pwsh")


@pytest.mark.parametrize("ad, var", [("hub-watchdog.ps1", "$hubErr"), ("predict-watchdog.ps1", "$svcErr"),
                                     ("proje-ac.ps1", "$errLog")])
def test_188_4_iki_ardisik_baslatma_olen_surecin_stderrini_ezmez(tmp_path, ad, var):
    ps = _ps()
    if ps is None:
        pytest.skip("PowerShell yok")
    metin = (KOK / ad).read_text(encoding="utf-8-sig")
    arsiv = next(s.strip() for s in metin.splitlines() if "'.prev.' + (Get-Date" in s and var in s)
    tasi = next(s.strip() for s in metin.splitlines() if f"Move-Item -LiteralPath {var} -Destination" in s)
    assert metin.index(arsiv) < metin.index(tasi)
    err = tmp_path / "x.err.log"
    adimlar = []
    for icerik in ("olen surecin izi", "3 saniyelik surec", "son surec"):
        adimlar.append(f"Set-Content -LiteralPath '{err}' -Value '{icerik}' -NoNewline; "
                       f"{var} = '{err}'; {arsiv}; {tasi}; Start-Sleep -Milliseconds 20")
    subprocess.run([ps, "-NoProfile", "-NonInteractive", "-Command", "; ".join(adimlar)], check=True, timeout=90)
    prev = tmp_path / "x.err.prev.log"
    assert prev.read_text(encoding="utf-8-sig") == "son surec"
    arsivler = sorted(tmp_path.glob("x.err.prev.*.log"))
    assert {p.read_text(encoding="utf-8-sig") for p in arsivler} == {"olen surecin izi", "3 saniyelik surec"}


# ============================================================================ BULGU-188-5
def _pt(monkeypatch, tmp_path):
    from nihai.execution import prediction_tracker as pt
    monkeypatch.setattr(pt, "PRED_LOG", tmp_path / "predictions_log.csv")
    monkeypatch.setattr(pt, "FEATS_LOG", tmp_path / "live_features_log.csv")
    monkeypatch.setattr(pt, "_SEEN_KEYS", None)
    monkeypatch.setattr(pt, "_SEEN_SIG", None)
    monkeypatch.setattr(pt, "_BEKLEYEN", {})
    monkeypatch.setattr(pt, "_KILIT_ERTELEME", 0)
    return pt


def test_188_5_kilit_zaman_asiminda_tur_bekler_ve_sonraki_cagrida_yazilir(monkeypatch, tmp_path):
    pt = _pt(monkeypatch, tmp_path)
    from nihai.atomic_io import DosyaKilitZamanAsimi

    class _Kilitli:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            raise DosyaKilitZamanAsimi("kilit alınamadı: predictions_log.csv.lock")

        def __exit__(self, *a):
            return False

    gercek = pt._dosya_kilidi
    monkeypatch.setattr(pt, "_dosya_kilidi", _Kilitli)
    satirlar = [{"symbol": s, "action": "LONG", "direction": "+", "price": 10.0, "bar_ts": "2026-12-14T15:00:00",
                 "confidence": 0.6, "_feats": {"rsi": 50.0}} for s in ("AAA", "BBB")]
    assert pt.record(satirlar, "1h") == 0                       # eskiden istisna → servis DEBUG yazıp düşürürdü
    assert pt.kayit_kilit_durumu() == {"ertelenen_tur": 1, "bekleyen": 2}
    for r in satirlar:                                          # servis `record` dönünce gölge alanları siler
        r.pop("_feats", None)
    assert pt.record(satirlar, "1h") == 0                       # kilit hâlâ alınamıyor: çift sayılmaz
    assert pt.kayit_kilit_durumu() == {"ertelenen_tur": 2, "bekleyen": 2}
    monkeypatch.setattr(pt, "_dosya_kilidi", gercek)
    sonraki = [{"symbol": "AAA", "action": "LONG", "direction": "+", "price": 11.0, "bar_ts": "2026-12-14T15:00:00",
                "confidence": 0.6}]
    assert pt.record(sonraki, "1h") == 2
    df = pd.read_csv(pt.PRED_LOG)
    assert sorted(df.symbol) == ["AAA", "BBB"] and (df.price == 10.0).all()   # İLK gözlem korunur, çift satır yok
    assert pt.kayit_kilit_durumu()["bekleyen"] == 0
    # bekletilen satır servisin sonradan sildiği `_feats`i KORUDU (sığ kopya) → eğitim özellik satırı da yazıldı
    assert sorted(pd.read_csv(pt.FEATS_LOG).symbol) == ["AAA", "BBB"]


# ============================================================================ BULGU-188-6
def test_188_6_pencereden_tasan_satir_derin_cekimle_cozulur(monkeypatch, tmp_path):
    pt = _pt(monkeypatch, tmp_path)
    idx = pd.date_range("2026-01-05 10:00", periods=1000, freq="h")
    seri = pd.DataFrame({"close": [100.0 + i for i in range(1000)]}, index=idx)
    satirlar = [{"symbol": "AAA", "action": "LONG", "direction": "+", "price": 200.0,
                 "bar_ts": idx[100].isoformat(), "confidence": 0.6},
                {"symbol": "AAA", "action": "LONG", "direction": "+", "price": 50.0,
                 "bar_ts": "2025-06-02T15:00:00", "confidence": 0.6}]       # derin pencereden de ESKİ
    assert pt.record(satirlar, "1h") == 2
    istenen: list[int] = []

    class _P:
        def get_bars(self, s, i, lookback_bars=400):
            istenen.append(lookback_bars)
            return seri.iloc[-lookback_bars:]

    sonuc = pt.resolve(provider=_P())
    assert sonuc["resolved"] == 1 and sonuc["unresolvable"] == 1          # eskiden 0 çözüm / 2 UNRESOLVABLE
    assert istenen == [400, pt.DERIN_GERI_BAR]                             # anahtar başına TEK derin çekim
    df = pd.read_csv(pt.PRED_LOG)
    cozulen = df[df.price == 200.0].iloc[0]
    assert float(cozulen.fwd_price) == pytest.approx(205.0)               # idx[105] kapanışı (5 saat ufuk)


# ============================================================================ BULGU-188-7
def _defter(tmp_path: Path) -> Path:
    satir = {"exit_time": "2026-09-10T15:54:26", "symbol": "IBM", "asset_type": "stock", "side": "LONG",
             "strategy": "event_breakout", "entry_time": "2026-09-09T14:57:48", "entry_price": 238.88,
             "exit_price": 233.4263, "quantity": 552, "realized_pnl": -3009.67}
    diger = dict(satir, symbol="AJG", entry_time="2026-09-09T15:01:12", entry_price=240.67,
                 exit_price=243.6134, quantity=1166, realized_pnl=3427.84)
    df = pd.DataFrame([satir, diger, dict(satir, exit_time="2026-09-10T15:54:31")])
    p = tmp_path / "trades.csv"
    df.to_csv(p, index=False)
    return p


def test_188_7_cift_kapanis_vergi_dokumunde_uyarilir_toplam_degismez(tmp_path):
    from nihai import tax_report as tr
    r = tr.build(_defter(tmp_path))
    assert r["cift_kapanis"]["n"] == 1 and r["cift_kapanis"]["pnl"] == pytest.approx(-3009.67)
    assert r["n"] == 3                                                     # toplamlar DEĞİŞMEDİ (operatör kararı)
    assert tr.cift_kapanislar(pd.DataFrame())["n"] == 0
    assert tr.cift_kapanislar(pd.DataFrame({"symbol": ["A"]}))["n"] == 0   # anahtar kolonları yok → sessiz 0


def test_188_7_gece_ozeti_cift_kapanisi_yazar(monkeypatch, tmp_path):
    from nihai import config
    from nihai.notifier import daily_summary as ds
    _defter(tmp_path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    ck = ds._cift_kapanis()
    assert ck is not None and ck["n"] == 1
    metin = ds.build_summary({"today": "2026-12-17", "cift_kapanis": ck})
    assert "Defter: 1 çift kapanış satırı (-3,010 $ iki kez sayılmış)" in metin
    assert "Defter:" not in ds.build_summary({"today": "2026-12-17", "cift_kapanis": {"n": 0}})
