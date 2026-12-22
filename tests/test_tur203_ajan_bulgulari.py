"""Tur-203 — altı ajanın iddialarından koddan doğrulanıp düzeltilenler (veri, yürütme, araştırma, AI, pano)."""
from __future__ import annotations

import ast
import json
import math
import os
import shutil
import subprocess
import time
from collections import deque
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

KOK = Path(__file__).resolve().parents[1]
HTML = KOK / "nihai" / "web" / "web_dashboard.html"
NODE = shutil.which("node")
JS = pytest.mark.skipif(NODE is None, reason="node kurulu değil — JS ölçülemedi")


# ======================================================================= veri: akış sağlayıcısı
class _Tohum:
    def __init__(self, idx, taze=None):
        self.idx, self.taze, self.n = pd.to_datetime(idx), taze, 0

    def get_bars(self, symbol, interval, lookback):
        self.n += 1
        ix = pd.to_datetime(self.taze) if self.taze is not None and self.n > 1 else self.idx
        v = np.arange(1.0, len(ix) + 1)
        return pd.DataFrame({"open": v, "high": v, "low": v, "close": v, "volume": 1.0}, index=ix)


def _akis(monkeypatch, simdi, dakikalar, tohum):
    from nihai.data import alpaca_stream_provider as asp
    p = asp.AlpacaStreamProvider(symbols=[], rest=tohum, max_symbols=30)
    p._minutes["AAPL"] = deque((t, 5.0, 6.0, 0.5, 5.5, 10.0) for t in dakikalar)
    monkeypatch.setattr(asp, "datetime", SimpleNamespace(now=lambda tz=None: pd.Timestamp(simdi, tz="UTC").to_pydatetime()))
    return p


def test_203_6_kapanmis_gunun_kapanisi_tamponla_ezilmez(monkeypatch):
    tohum = ["2026-09-21 04:00", "2026-09-22 04:00"]
    dk = pd.date_range("2026-09-22 14:00", periods=30, freq="1min", tz="UTC")      # dünün yarım tamponu
    ertesi = _akis(monkeypatch, "2026-09-23 13:00", dk, _Tohum(tohum)).get_bars("AAPL", "1d", 10)
    assert ertesi.iloc[-1].close == 2.0 and ertesi.iloc[-1].high == 2.0            # eskiden 5,5 / 6,0
    ayni_gun = _akis(monkeypatch, "2026-09-22 15:00", dk, _Tohum(tohum)).get_bars("AAPL", "1d", 10)
    assert ayni_gun.iloc[-1].close == 5.5                                          # bugün hâlâ birleşir


def test_203_7_hub_kova_ortasinda_acilinca_eksik_kova_bar_olmaz(monkeypatch):
    dk = pd.date_range("2026-09-22 14:50", "2026-09-22 16:40", freq="1min", tz="UTC")   # hub 10:50 ET'de açıldı
    t = _Tohum(["2026-09-21 19:30", "2026-09-22 13:30"], taze=["2026-09-21 19:30", "2026-09-22 13:30", "2026-09-22 14:30"])
    p = _akis(monkeypatch, "2026-09-22 16:41", dk, t)
    ilk = p.get_bars("AAPL", "1h", 10)
    assert ilk.index[-1] == pd.Timestamp("2026-09-22 13:30")                            # 40 dakikalık sahte saat barı yok
    assert t.n == 1                                                                     # taze tohum hemen yenilenmez
    p._seed[("AAPL", "1h")] = (p._seed[("AAPL", "1h")][0] - 61, *p._seed[("AAPL", "1h")][1:])
    sonra = p.get_bars("AAPL", "1h", 10)                                                # tohum yenilendi → tam seri
    assert list(sonra.index[-3:]) == list(pd.to_datetime(["2026-09-22 13:30", "2026-09-22 14:30", "2026-09-22 15:30"]))
    assert sonra.close.iloc[-2] == 3.0 and sonra.close.iloc[-1] == 5.5
    assert t.n == 2


# ======================================================================= veri: ötekiler
def test_203_8_negatif_kayit_alinan_bolunme_ve_temettuyu_tasir(monkeypatch, tmp_path):
    from nihai.data import event_calendar as ec
    monkeypatch.setattr(ec, "_save_cache", lambda e: None)
    monkeypatch.setattr(ec, "_load_cache", lambda *a, **k: None, raising=False)
    bol, ex = date(2026, 12, 21), date(2026, 12, 28)
    monkeypatch.setattr(ec, "_fetch_yfinance_events", lambda s: (None, ex, bol, False, 0.42))
    monkeypatch.setattr(ec, "_nasdaq_fallback", lambda s: (None, None, True))
    e = ec.get_company_events("TSTX", refresh=True)
    assert e.source == ec._NEG_SOURCE
    assert (e.last_split, e.next_ex_dividend, e.last_dividend_amount) == (bol, ex, 0.42)


def test_203_9_bayat_onbellek_tazeleme_sayilmaz(monkeypatch, tmp_path):
    from nihai.data import cboe_data, etf_holdings, factors
    from nihai.data import onbellek_tazele as ot
    df = pd.DataFrame({"x": [1.0]}, index=pd.to_datetime(["2026-09-01"]))
    monkeypatch.setattr(cboe_data, "term_structure", lambda fetch=True: df)
    monkeypatch.setattr(cboe_data, "CBOE_CACHE_DIR", tmp_path)
    monkeypatch.setattr(factors, "french_factors", lambda *a, **k: df)
    monkeypatch.setattr(factors, "CACHE_DIR", tmp_path)
    sepet = pd.DataFrame({"ticker": ["A"]})
    monkeypatch.setattr(etf_holdings, "holdings", lambda *a, **k: sepet)
    for ad in ("VIX.csv", "ff5_daily.csv"):
        (tmp_path / ad).write_text("x")
        os.utime(tmp_path / ad, (time.time() - 60 * 86400,) * 2)
    sepet.attrs["kaynak"] = "bayat_onbellek"
    assert [ot._cboe()["ok"], ot._faktor()["ok"], ot._etf_sepet()["ok"]] == [False] * 3
    for ad in ("VIX.csv", "ff5_daily.csv"):
        os.utime(tmp_path / ad)
    sepet.attrs["kaynak"] = "indirildi"
    assert [ot._cboe()["ok"], ot._faktor()["ok"], ot._etf_sepet()["ok"]] == [True] * 3


def test_203_10_basarisiz_isitma_denendi_sayilmaz():
    from nihai.data import orderflow as o

    def patla(*a):
        raise OSError("429")
    k = next(c for c in vars(o).values() if isinstance(c, type) and hasattr(c, "_isit"))("BTCUSDT", get=patla)
    with pytest.raises(OSError):
        k._isit()
    assert k.denenen_ms is None


def test_203_11_olusan_gunluk_bar_diske_yazilmaz(monkeypatch, tmp_path):
    from nihai.data import alpaca_history as ah
    monkeypatch.setattr(ah, "HIST_DIR", tmp_path)
    ix = pd.to_datetime(["2026-09-21 04:00", "2026-09-22 04:00"])
    df = pd.DataFrame({c: [1.0, 2.0] for c in ("open", "high", "low", "close", "volume")}, index=ix)
    monkeypatch.setattr(ah, "_fetch", lambda *a, **k: df.copy())
    bas = datetime(2026, 9, 21, tzinfo=UTC)
    seans_ici = ah.get_history("AAA", "1d", start=bas, end=datetime(2026, 9, 22, 17, tzinfo=UTC))
    assert len(seans_ici) == 2                                                    # çağıran görür
    assert len(pd.read_csv(ah._cache_path("AAA", "1d"))) == 1                       # disk görmez
    ah.get_history("BBB", "1d", start=bas, end=datetime(2026, 9, 22, 20, 30, tzinfo=UTC))
    assert len(pd.read_csv(ah._cache_path("BBB", "1d"))) == 2                       # kapanıştan sonra yazılır


def test_203_12_okunamayan_yil_eksik_seriyi_onbellege_yazdirmaz(monkeypatch, tmp_path):
    from nihai.data import gun_ici_rv as gr
    kaynak, onb = tmp_path / "k", tmp_path / "o"
    kaynak.mkdir()
    for yil in (2022, 2023):
        ix = pd.date_range(f"{yil}-03-01 14:30", periods=390, freq="1min")
        pd.DataFrame({"open": 100.0, "close": 100 + np.arange(390) * 0.01}, index=ix).to_parquet(kaynak / f"XYZ_{yil}.parquet")
    gercek = pd.read_parquet

    def bozuk(p, *a, **k):
        if "2022" in str(p):
            raise OSError("paylaşım ihlali")
        return gercek(p, *a, **k)
    monkeypatch.setattr(gr.pd, "read_parquet", bozuk)
    eksik = gr.gunluk_seri("XYZ", kaynaklar=(kaynak,), onbellek=onb)
    assert eksik is not None and not list(onb.glob("*.parquet"))
    monkeypatch.setattr(gr.pd, "read_parquet", gercek)
    tam = gr.gunluk_seri("XYZ", kaynaklar=(kaynak,), onbellek=onb)
    assert len(tam) > len(eksik) and len(list(onb.glob("*.parquet"))) == 1


def test_203_13_eksik_kesit_dolunca_uyari_kalkar(monkeypatch):
    from nihai.data import orderflow as o
    o._HISSE_DEPO.clear()
    saat = [1000.0]
    monkeypatch.setattr(o.time, "monotonic", lambda: saat[0])
    t0 = datetime(2026, 9, 22, 14, tzinfo=UTC)
    kip = ["tam"]

    def cek(sym, bas, son, feed, limit):
        if kip[0] == "bos_kirpik":
            z = np.zeros(0)
            return o.Islemler(z.astype(np.int64), z, z, True)
        ms = np.arange(int(bas.timestamp() * 1000) + 1, int(son.timestamp() * 1000), 30_000, dtype=np.int64)
        return o.Islemler(ms, np.full(ms.size, 10.0), np.ones(ms.size))
    dk = lambda n: t0 + timedelta(minutes=n)      # noqa: E731
    o.hisse_islemleri("ZZZ", "sip", dk(0), dk(60), cek=cek)
    saat[0] += 60
    kip[0] = "bos_kirpik"
    assert o.hisse_islemleri("ZZZ", "sip", dk(0), dk(61), cek=cek)[1] is True
    saat[0] += 60
    kip[0] = "tam"
    assert o.hisse_islemleri("ZZZ", "sip", dk(0), dk(62), cek=cek)[1] is False
    o._HISSE_DEPO.clear()


# ======================================================================= yürütme
def _cagri_sirasi(fn_adi: str) -> list[str]:
    agac = ast.parse((KOK / "nihai/execution/main.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(agac) if isinstance(n, ast.FunctionDef) and n.name == fn_adi)
    c = sorted((n for n in ast.walk(fn) if isinstance(n, ast.Call)), key=lambda n: (n.lineno, n.col_offset))
    return [ast.unparse(n.func) for n in c]


def test_203_14_flatten_all_once_bolunmeyi_uygular():
    s = _cagri_sirasi("flatten_all_action")
    assert s.index("_bolunme_kontrol") < s.index("pmgr.flatten_all")


def test_203_15_durum_kaydi_hatasi_donguyu_dusurmez():
    from nihai.execution import main as m

    class _S:
        n = 0

        def save(self):
            self.n += 1
            if self.n == 1:
                raise PermissionError("OneDrive")
    s = _S()
    assert m._durum_kaydet(s) is False and m._durum_kaydet(s) is True
    c = _cagri_sirasi("run_loop")
    kapanis = c.index("pmgr.update_all_with_1m_bars")
    assert "_durum_kaydet" in c[kapanis:c.index("dash.add_signal_line", kapanis)]       # kapanıştan HEMEN sonra


def _pt(monkeypatch, tmp_path):
    from nihai.execution import prediction_tracker as pt
    monkeypatch.setattr(pt, "PRED_LOG", tmp_path / "predictions_log.csv")
    monkeypatch.setattr(pt, "FEATS_LOG", tmp_path / "live_features_log.csv")
    for a, v in (("_SEEN_KEYS", None), ("_SEEN_SIG", None), ("_BEKLEYEN", {}), ("_KILIT_ERTELEME", 0)):
        monkeypatch.setattr(pt, a, v)
    return pt


def test_203_16_derin_cekim_hatasi_kalici_cozulemez_yazmaz(monkeypatch, tmp_path):
    pt = _pt(monkeypatch, tmp_path)
    ix = pd.date_range("2026-01-05 10:00", periods=1000, freq="h")
    seri = pd.DataFrame({"close": 100.0 + np.arange(1000)}, index=ix)
    pt.record([{"symbol": "AAA", "action": "LONG", "direction": "+", "price": 200.0, "bar_ts": ix[100].isoformat(),
                "confidence": 0.6}], "1h")

    class _P:
        dus = True

        def get_bars(self, s, i, lookback_bars=400):
            return pd.DataFrame() if lookback_bars > 400 and self.dus else seri.iloc[-lookback_bars:]
    p = _P()
    s = pt.resolve(provider=p)
    assert s["unresolvable"] == 0 and s["resolved"] == 0
    p.dus = False
    assert pt.resolve(provider=p)["resolved"] == 1


def test_203_17_okuma_hatasinda_satir_bekler_sonra_yazilir(monkeypatch, tmp_path):
    pt = _pt(monkeypatch, tmp_path)
    gercek = pt._existing_keys
    monkeypatch.setattr(pt, "_existing_keys", lambda: None)
    r = [{"symbol": "AAA", "action": "LONG", "direction": "+", "price": 10.0, "bar_ts": "2026-01-02T15:00:00",
          "confidence": 0.6}]
    assert pt.record(r, "1h") == 0 and pt.kayit_kilit_durumu()["bekleyen"] == 1
    monkeypatch.setattr(pt, "_existing_keys", gercek)
    assert pt.record([], "1h") == 1 and pt.kayit_kilit_durumu()["bekleyen"] == 0


def test_203_18_aday_yazilinca_imlec_de_yazilir():
    agac = ast.parse((KOK / "nihai/execution/golge_kasalar.py").read_text(encoding="utf-8"))
    kosul = [ast.unparse(n.test) for n in ast.walk(agac) if isinstance(n, ast.If) and "_motor_yazildi" in ast.unparse(n.test)]
    assert len(kosul) == 1 and "sig is not None" in kosul[0]


def test_203_19_yarida_olen_gece_gorevi_alarm_uretir(monkeypatch, tmp_path):
    from nihai.notifier import deadman as dm
    monkeypatch.setattr(dm, "_market_open", lambda: False)
    for ad, saat in (("ai_learning_state.json", 1), ("daily_summary_last.txt", 40)):
        (tmp_path / ad).write_text("x")
        os.utime(tmp_path / ad, (time.time() - saat * 3600,) * 2)
    r = dm.check(data_dir=tmp_path, log_dir=tmp_path)
    assert r["verdict"] == "BAYAT" and r["stale"] == ["daily_summary"]


def test_203_20_gece_gorevi_siniri_uykuyu_kaldirir():
    ps = (KOK / "register-forward-harness.ps1").read_text(encoding="utf-8", errors="replace")
    assert "-ExecutionTimeLimit (New-TimeSpan -Hours 72)" in ps and "-MultipleInstances IgnoreNew" in ps


# ======================================================================= araştırma kapısı
def _panel(rng, gun=60, sembol=40, sok=1.0):
    """Bilgisiz kapı + gün başına ORTAK şok: özellik de getiri de gün etkisi taşır (aralarında ilişki yok)."""
    g = np.repeat(np.arange(gun), sembol)
    p = 0.5 + 0.1 * rng.normal(size=gun)[g] + 0.05 * rng.normal(size=g.size)
    pnl = sok * rng.normal(size=gun)[g] + rng.normal(size=g.size)
    return p >= 0.55, pnl, g


def test_203_21_ortak_gunluk_sokta_bilgisiz_kapi_nominal_oranda_gecer():
    from research.edge_lab import harness as h
    rng = np.random.default_rng(7)
    eski = yeni = 0
    for _ in range(300):
        tut, pnl, g = _panel(rng)
        eski += h._welch_t(pnl[tut], pnl[~tut]) > h._GATE_T_THRESHOLD
        t, esik = h._gun_kumeli_t(pnl, tut, g)
        yeni += t > esik
    assert eski / 300 > 0.25 and yeni / 300 < 0.10                  # nominal %5


def test_203_21_gun_kumeli_t_gercek_farki_yakalar_ve_elle_hesaba_esit():
    from research.edge_lab import harness as h
    rng = np.random.default_rng(3)
    tut, pnl, g = _panel(rng)
    t, esik = h._gun_kumeli_t(pnl + 1.5 * tut, tut, g)
    assert t > esik
    mk, md = pnl[tut].mean(), pnl[~tut].mean()
    s = [np.sum(pnl[(g == i) & tut] - mk) / tut.sum() - np.sum(pnl[(g == i) & ~tut] - md) / (~tut).sum() for i in range(60)]
    beklenen = (mk - md) / math.sqrt(sum(x * x for x in s) * 60 / 59)
    assert h._gun_kumeli_t(pnl, tut, g)[0] == pytest.approx(beklenen)
    assert h._etkin_n(pnl, g) < 0.1 * pnl.size                      # ortak şok: etkin n ≈ gün sayısı
    assert h._etkin_n(rng.normal(size=2400), g) > 0.5 * 2400


def test_203_21b_seyrek_olayda_satir_kaydirma_gecikme_sayilmaz():
    from research.edge_lab import harness as h
    rng = np.random.default_rng(1)
    n, gunler = 900, pd.bdate_range("2023-01-02", periods=500)
    df = pd.DataFrame({"ts": np.sort(rng.choice(gunler, n)), "symbol": rng.choice([f"S{i}" for i in range(60)], n),
                       "f1": rng.normal(size=n)})
    df["label"] = (df.f1 + rng.normal(size=n) > 0).astype(int)
    df["pnl"] = np.where(df.label == 1, 1.0, -1.0)
    bos = h.GateResult("gate_time", True, "", {"gate_e": 1.0})
    r = h._stage_exec_lag(df, ["f1"], "label", "pnl", "symbol", 0.5, 0.3, bos)
    assert not r.passed and "ölçülemedi" in r.detail and "pnl_lag1" in r.detail
    r2 = h._stage_exec_lag(df.assign(label_lag1=df.label, pnl_lag1=df.pnl), ["f1"], "label", "pnl", "symbol", 0.5, 0.3, bos)
    assert r2.passed and r2.metrics["gate_e"] is not None           # kurucu gerçek gecikmeli sonucu verirse ölçülür
    ters = h._stage_exec_lag(df.assign(label_lag1=df.label, pnl_lag1=-5 * df.pnl), ["f1"], "label", "pnl", "symbol", 0.5, 0.3, bos)
    assert not ters.passed and ters.metrics["gate_e"] < -1          # ölçülen, verilen gecikmeli getiridir


def test_203_21_dsr_etkin_n_ile_hesaplanir():
    from research.edge_lab import harness as h
    x = np.random.default_rng(0).normal(0.12, 1.0, 1000)
    tam, a = h._stage_dsr((x, 0.0), 5)
    az, b = h._stage_dsr((x, 0.0), 5, 60.0)
    assert az.metrics["n_etkin"] == 60 and tam.metrics["n_etkin"] == 1000 and b < a


def test_203_22_ayni_gun_ikinci_kayit_asil_yedegi_ezmez(tmp_path):
    from research import train_meta as tm
    k = len(tm.FEATURE_NAMES)
    m = tm.LogisticModel(np.zeros(k + 1), np.zeros(k), np.ones(k))
    (tmp_path / "meta_model.json").write_text('{"asil": 1}', encoding="utf-8")
    for _ in range(2):
        tm.save_model(m, trained_on="t", oos_auc=0.5, gate_threshold=0.5, output_dir=tmp_path)
    yedek = [json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.glob("meta_model.json.bak-*")]
    assert len(yedek) == 2 and {"asil": 1} in yedek


# ======================================================================= AI
def test_203_25_kelly_aritmetik_suruklenme_kullanir():
    from nihai.ai import portfolio as pf
    rng = np.random.default_rng(0)
    n, sig = 756, np.array([0.15, 0.60, 0.30]) / math.sqrt(252)
    z = rng.normal(size=(n, 3))
    z = (z - z.mean(0)) / z.std(0)
    r = np.log1p(np.array([0.10, 0.10, 0.12]) / 252 + z * sig)
    cov, mu = np.cov(r, rowvar=False), r.mean(0)
    assert mu[1] < 0                                                # log ortalama negatif, aritmetik pozitif
    ad = ["A", "B", "C"]
    m = pf.compare_methods(ad, r, cov, mu, [{"symbol": s, "strategy": "x"} for s in ad],
                           (np.zeros(3), np.ones(3)), 1.0, 0.95, 0.25, 1.0)
    basit = np.expm1(r)
    ref = 0.25 * np.linalg.solve(np.cov(basit, rowvar=False), basit.mean(0))
    kelly = np.array([m["kelly_multi_asset"]["weights"][s] for s in ad])
    assert kelly[1] > 0 and kelly == pytest.approx(np.minimum(ref, 1.0), abs=0.02)      # tavan 1
    w = np.array([m["hrp"]["weights"][s] for s in ad])
    gercek = math.expm1(252 * np.log1p(basit @ w).mean())           # günlük dengelenen portföyün bileşik getirisi
    assert m["hrp"]["expected_return_annualized"] == pytest.approx(gercek, abs=0.002)


def test_203_26_rejimsiz_seride_hmm_kesin_demez():
    from nihai.ai import regime_hmm as rh
    for tohum in range(4):
        s = rh.hmm_select_states(np.random.default_rng(tohum).normal(0, 0.01, 600), (2, 3))
        assert s["tek_durum_yeterli"] and not s["decisive"]
    rng = np.random.default_rng(1)
    iki = np.r_[rng.normal(0.001, 0.005, 400), rng.normal(-0.002, 0.03, 200)]
    s = rh.hmm_select_states(iki, (2, 3))
    assert not s["tek_durum_yeterli"]
    x = rng.normal(0, 0.01, 200)
    ll = -0.5 * np.sum(np.log(2 * np.pi * x.var()) + (x - x.mean()) ** 2 / x.var())
    assert rh._tek_durum_bic(x) == pytest.approx(-2 * ll + 2 * math.log(200))


def test_203_28_portfoy_onerisi_gun_ici_araligi_reddeder():
    from nihai.web import api_extra as ax
    r = ax.ai_portfolio_propose(ax.PortfolioProposeRequest(symbols=["A", "B"], interval="15m"))
    assert r["ok"] is False and "1d" in r["reason"]


# ======================================================================= pano (node)
def _js_fn(ad: str) -> str:
    s = HTML.read_text(encoding="utf-8")
    i = next(k for k in (s.find(f"async function {ad}("), s.find(f"function {ad}(")) if k >= 0)
    j, d = s.index("{", s.index(")", i)), 0
    for k in range(j, len(s)):
        d += (s[k] == "{") - (s[k] == "}")
        if d == 0:
            return s[i:k + 1]
    raise AssertionError(ad)


def _node(kod: str):
    r = subprocess.run([NODE, "-e", kod], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr[-1500:]
    return json.loads(r.stdout)


SAHTE_DOM = """
const E = {}; const el = id => E[id] ||= {id, value:'', innerText:'', innerHTML:'', textContent:'', checked:false,
  classList:{add(){},remove(){},contains(){return true}}, querySelectorAll(){return []}, style:{}};
const document = {getElementById: el, activeElement:null}; const window = {};
"""


@JS
def test_203_29_canli_tik_baska_sembolun_fiyatini_yazmaz():
    r = _node(SAHTE_DOM + "let azSeries=null, azLastBar=null; const azBidAsk=()=>'';" + _js_fn("azLiveTick") + """
      let ver; const apiCall = () => new Promise(c => ver = c);
      (async () => { window._azLast = {symbol:'SPY', dayOpen:600}; el('az-price').innerText = '$12.10';
        const p = azLiveTick(); window._azLast = {symbol:'F', dayOpen:12}; ver({last:600.5}); await p;
        const a = el('az-price').innerText; const q = azLiveTick(); ver({last:12.2}); await q;
        console.log(JSON.stringify([a, el('az-price').innerText])); })();""")
    assert r == ["$12.10", "$12.20"]


@JS
def test_203_30_quant_gec_gelen_eski_yanit_cizilmez_ve_hatada_grafik_silinir():
    r = _node(SAHTE_DOM + _js_fn("qmTemizle") + _js_fn("qmRun") + """
      const QM_SIRA = {}, qmEl = el, qmStatus = () => {}, qmBase = () => 'symbol=' + el('sym').value, qmMsg = () => {},
            escapeHtml = String; let silinen = 0; const cizim = [];
      const qmCharts = {c1: {destroy(){ silinen++; }}};
      el('qm-p-risk').querySelectorAll = s => s === 'canvas' ? [{id:'c1'}] : [];
      const QM_RENDER = {risk: d => cizim.push(d.s)}; const bekle = {};
      const apiCall = u => new Promise(c => bekle[u] = c);
      (async () => { el('sym').value = 'SPY'; const a = qmRun('risk'); el('sym').value = 'TSLA'; const b = qmRun('risk');
        bekle['quant/risk?symbol=TSLA']({s:'TSLA'}); await b; bekle['quant/risk?symbol=SPY']({s:'SPY'}); await a;
        const once = silinen; qmCharts.c1 = {destroy(){ silinen++; }};
        el('sym').value = 'YOK'; const c = qmRun('risk'); bekle['quant/risk?symbol=YOK']({ok:false}); await c;
        console.log(JSON.stringify([cizim, silinen - once, 'c1' in qmCharts])); })();""")
    assert r == [["TSLA"], 1, False]


@JS
def test_203_31_opsiyon_dogrulama_hatasi_silinmez_ve_sigma_sembole_bagli():
    r = _node(SAHTE_DOM + _js_fn("opsHepsi") + _js_fn("opsStrateji") + _js_fn("istekNo") + "const istekSirasi = {};" + """
      const durum = [], istek = []; const opsDurum = t => durum.push(t), opsEl = el; let form = null;
      const opsForm = () => { if (!form) opsDurum('Spot pozitif'); return form; };
      const opsFiyatla = async () => {}, opsDegerlendir = async () => {}, opsSablon = () => {};
      const OPS = {sigmaRef: 0.62, sigmaSym: 'TSLA', bacaklar: [{tip:'call', yon:'al', adet:1, k:600}]};
      const opsBasarisiz = () => true, opsHata = () => '', opsGrafikSil = () => {};
      const apiCall = async (u, m, g) => { istek.push(g.sigma_fiziksel ?? null); return {ok:false}; };
      (async () => { await opsHepsi(); const d1 = durum.slice();
        form = {s:600, r:0, q:0, sigma:0.2, gun:30, mu:null, sym:'SPY'}; await opsStrateji();
        form = {...form, sym:'TSLA'}; await opsStrateji();
        console.log(JSON.stringify([d1, istek])); })();""")
    assert r == [["Spot pozitif"], [None, 0.62]]


@JS
def test_203_32_risk_formu_yuvarlamaz_ve_yazilani_silmez():
    r = _node(SAHTE_DOM + _js_fn("renderConfig") + """
      const c = {per_trade_risk_pct:0.0025, daily_max_loss_pct:0.0125, max_gross_risk_pct:0.055, max_net_directional_pct:0.035};
      renderConfig(c); const a = ['per-trade-risk','daily-max-loss','max-gross-risk','max-net-directional'].map(x => el('cfg-'+x).value);
      el('cfg-per-trade-risk').value = 9; document.activeElement = el('cfg-per-trade-risk'); renderConfig(c);
      console.log(JSON.stringify([a, el('cfg-per-trade-risk').value]));""")
    assert r == [[0.25, 1.25, 5.5, 3.5], 9]


@JS
def test_203_33_uc_boyut_indirme_cizileni_ister_ve_son_istek_dusmez():
    r = _node(SAHTE_DOM + _js_fn("ucBoyutAktifSorgu") + _js_fn("ucBoyutYukle") + _js_fn("ucBoyutCiz") + _js_fn("ucBoyutGoster") + """
      const localStorage = {setItem(){}}; const bilgi = []; let sec = 'A', ver;
      const U3 = {katalog:[{id:'A'},{id:'B'}], gorunum:{durdur(){}, yukle(){}}, yukleniyor:false, tarama:null, fark:null,
                  sonSorgu:null, bekleyen:false};
      const ucBoyutMeta = () => U3.katalog.find(m => m.id === sec), ucBoyutSorgu = () => new URLSearchParams({model:sec});
      const ucBoyutDurum = () => {}, ucBoyutHalDugmeleri = () => {}, ucBoyutFarkKutusu = () => {}, ucBoyutTaramaDurumu = () => {}, ucBoyutDisaDugmeleri = () => {},
            ucBoyutBilgi = (m, s) => bilgi.push([m.id, s.model]), ucBoyutAc = async () => {};
      const istek = []; const apiCall = u => { istek.push(u); return new Promise(c => ver = c); };
      const nefes = () => new Promise(c => setTimeout(c, 10));
      (async () => { const p = ucBoyutCiz(); sec = 'B'; await ucBoyutCiz();
        const v1 = ver; v1({ok:true, model:'A', haller:[1]}); await p; const inen = ucBoyutAktifSorgu().get('model');
        await nefes(); ver({ok:true, model:'B', haller:[1]}); await nefes();
        console.log(JSON.stringify([bilgi, inen, istek, ucBoyutAktifSorgu().get('model')])); })();""")
    assert r == [[["A", "A"], ["B", "B"]], "A", ["3b/sahne?model=A", "3b/sahne?model=B"], "B"]


@JS
def test_203_34_mc_yelpazesi_ve_renk_siniflari():
    s = HTML.read_text(encoding="utf-8")
    i = s.index("ds.push(qmLine('%5–%95'")
    blok = s[i:s.index("qmChart('qmc-mc-fan'", i)]
    r = _node("const f={p5:5,p25:25,p50:50,p75:75,p95:95}, ds=[]; const qmLine=(ad,v,r,o)=>({ad,v,...o});" + blok +
              "console.log(JSON.stringify(ds.map((d,i)=>d.fill?[d.v, ds[i+Number(d.fill)].v]:null).filter(Boolean)))")
    assert r == [[95, 5], [75, 25]]
    kod = _js_fn("qmCells")
    r2 = _node(SAHTE_DOM + "const qmEl = el;" + kod +
               "qmCells('x',[{k:'a',v:1,cls:'bad'},{k:'b',v:1,cls:'good'},{k:'c',v:1,cls:'warn'}]);"
               "console.log(JSON.stringify(el('x').innerHTML.match(/qm-cell \\w+/g)))")
    assert r2 == ["qm-cell neg", "qm-cell pos", "qm-cell warn"]


ISTEK = """
  const istekSirasi = {}; """


@JS
def test_203_35_gec_gelen_eski_yanit_yeni_sembolun_ustune_yazmaz():
    r = _node(SAHTE_DOM + ISTEK + _js_fn("istekNo") + _js_fn("analyzeSymbol") + _js_fn("loadLlmEvents") + _js_fn("loadOptionChain") + """
      const cizim = [], bekle = {}; const showToast = () => {}, renderAnalysis = d => cizim.push(d.s), toggleAzLive = () => {};
      const escapeHtml = String, safeNum = Number, pill = () => '';
      const apiCall = u => new Promise(c => (bekle[u] = c));
      const olay = s => ({events:[{date:s, score:1, signal:'LONG'}]});
      (async () => {
        el('az-interval').value = '1d'; el('az-symbol').value = 'SPY'; const a = analyzeSymbol();
        el('az-symbol').value = 'F'; const b = analyzeSymbol();
        bekle['analyze?symbol=F&interval=1d']({ok:true, s:'F'}); await b;
        bekle['analyze?symbol=SPY&interval=1d']({ok:true, s:'SPY'}); await a;
        const c = loadLlmEvents('SPY'), d = loadLlmEvents('F'); bekle['llm-events?symbol=F'](olay('F-tarih')); await d;
        bekle['llm-events?symbol=SPY'](olay('SPY-tarih')); await c;
        el('intel-sym').value = 'SPY'; const e = loadOptionChain(); el('intel-sym').value = 'F'; const f = loadOptionChain();
        bekle['options/chain?symbol=F']({ok:false, reason:'F-yok'}); await f;
        bekle['options/chain?symbol=SPY']({ok:false, reason:'SPY-yok'}); await e;
        console.log(JSON.stringify([cizim, window._azLast.symbol, el('az-llm-body').innerHTML.includes('F-tarih'),
                                    el('opt-body').innerHTML.includes('F-yok')])); })();""")
    assert r == [["F"], "F", True, True]


@JS
def test_203_35_opsiyon_masasi_gec_yaniti_yok_sayar():
    r = _node(SAHTE_DOM + ISTEK + _js_fn("istekNo") + _js_fn("opsZincir") + _js_fn("opsDegerlendir") + """
      const opsEl = id => { const e = el(id); e.insertAdjacentHTML = () => {}; return e; };
      const OPS = {zincir:null}, bekle = []; const opsSorgu = o => o.symbol, opsDeger = () => 0, opsGrafikSil = () => {};
      const opsBasarisiz = d => !d.ok, opsHata = d => d.ad; let form;
      const opsForm = () => form; const apiCall = u => new Promise(c => bekle.push(c));
      (async () => {
        opsEl('ops-z-sym').value = 'SPY'; const a = opsZincir(); opsEl('ops-z-sym').value = 'F'; const b = opsZincir();
        bekle[1]({ok:false, ad:'F'}); await b; bekle[0]({ok:false, ad:'SPY'}); await a;
        const f0 = {prem:1, bid:null, ask:null, sigmaElle:0.2, n:1};
        form = {...f0, sym:'SPY'}; const c = opsDegerlendir(); form = {...f0, sym:'F'}; const d = opsDegerlendir();
        bekle[3]({ok:false, ad:'F2'}); await d; bekle[2]({ok:false, ad:'SPY2'}); await c;
        console.log(JSON.stringify([el('ops-z-tablo').innerHTML, el('ops-hukum').innerHTML])); })();""")
    assert r == ['<p class="cap">F</p>', '<p class="cap">F2</p>']


@JS
def test_203_36_gulumseme_onceki_sembolun_vadesini_gondermez():
    r = _node(SAHTE_DOM + _js_fn("qmTemizle") + _js_fn("qmRun") + """
      const QM_SIRA = {}, QM_RENDER = {}, qmCharts = {}, qmEl = el, qmStatus = () => {}, qmMsg = () => {}, escapeHtml = String;
      const istek = []; const apiCall = async u => { istek.push(u); return {ok:false}; };
      (async () => { const v = el('qm-sm-exp'); v.value = '2026-12-31'; v.dataset = {sym:'SPY'};
        el('qm-symbol').value = 'SPY'; await qmRun('smile'); el('qm-symbol').value = 'F'; await qmRun('smile');
        console.log(JSON.stringify(istek)); })();""")
    assert r == ["quant/smile?symbol=SPY&expiry=2026-12-31", "quant/smile?symbol=F"]


@JS
def test_203_37_olculmemis_iv_yuzde_sifir_gosterilmez():
    s = HTML.read_text(encoding="utf-8")
    ifade = "${r.iv > 0 ? (r.iv * 100).toFixed(1) + '%' : '—'}"
    assert s.count(ifade) == 1 and "${(r.iv * 100).toFixed(1)}%" not in s
    assert _node("console.log(JSON.stringify([0, 0.253, null].map(iv => { const r = {iv}; return `" + ifade + "`; })))") == ["—", "25.3%", "—"]
