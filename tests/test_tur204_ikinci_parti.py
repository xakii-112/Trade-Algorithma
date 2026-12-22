"""Tur-204 ikinci parti — kurumsal işlemler (elle kapanış, telafi, gölge kasa), veri önbellekleri, AI ölçüm kapıları."""
from __future__ import annotations

import os
import time
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from nihai.execution import golge_kasalar as G
from nihai.risk import bolunme, temettu
from nihai.risk.position_manager import PositionManager, SlippageModel
from nihai.risk.risk_manager import PortfolioState
from nihai.signals.strategy import Signal, SignalAction

EX = date(2026, 12, 1)
SIFIR = dict(stock_slippage_pct=0.0, option_slippage_pct=0.0)


def _pm(side="LONG", stop=None, target=None, qty=1000, giris=datetime(2026, 11, 30, 10, 0), sym="LMT"):
    ps = PortfolioState(equity=1e6, ath_equity=1e6, cash_balance=1e6)
    pm = PositionManager(ps, SlippageModel(**SIFIR), record_logs=False)
    stop = stop or (80.0 if side == "LONG" else 120.0)
    target = target or (150.0 if side == "LONG" else 50.0)
    sig = Signal(action=SignalAction[side], symbol=sym, price=100.0, stop=stop, target=target, rr_ratio=2.0)
    pos = pm.open_from_signal(sig, {"shares": qty, "risk_dollars": 100.0}, now=giris, asset_type="stock", strategy_name="quant_trend V1")
    pm.temettuler = {sym: [(EX, 2.0)]}
    return pm, pos


# ---------------------------------------------------------------- BULGU-204-12: kapanıştan önce temettü
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_204_12_ex_gunu_ilk_bardan_once_elle_kapanis_temettuyu_sayar(side):
    pm, pos = _pm(side)
    ce = pm.force_close(pos, 98.0, "ELLE", datetime(2026, 12, 1, 9, 31))
    assert ce.realized_pnl == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_204_12_flatten_kotasyonsuz_yedek_fiyati_yeni_tabandan_alir(side):
    """Kotasyon yok: yedek (son işaret 100) temettüden sonra 98 olmalı; karışık taban ±2.000 $ sahte K/Z yazardı."""
    class Yok:
        def get_quote(self, s):
            raise RuntimeError("kotasyon yok")
    pm, _ = _pm(side)
    ce, = pm.flatten_all(Yok(), datetime(2026, 12, 1, 9, 31))
    assert ce.realized_pnl == pytest.approx(0.0, abs=1e-6)
    assert PositionManager.acil_fiyatlar(Yok(), [ce.pos]) == {PositionManager._poz_imza(ce.pos): None}


def test_204_12_pano_tek_basina_kapatmada_bolunme_ve_temettu(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    import nihai.web.web_dashboard as wd
    from nihai.execution.state import StateStore
    from nihai.risk.risk_manager import VirtualPosition

    yol = tmp_path / "state.json"
    monkeypatch.setattr(wd, "DATA_DIR", tmp_path)
    monkeypatch.setattr(wd, "StateStore", lambda: StateStore(yol))
    monkeypatch.setattr(wd, "_CANLI", {})
    monkeypatch.setattr(temettu, "kurumsal_takvim", lambda p, b: ({"AAA": [(EX, 4.0)]}, {}))
    for uc, govde, fiyat in (("close-position", {"symbol": "AAA", "asset_type": "stock"}, 25.0), ("flatten", None, 25.0),
                             ("close-position", {"symbol": "AAA", "asset_type": "stock"}, None)):
        store = StateStore(yol)
        ps = store.load_or_init(20_000.0)
        once = ps.equity
        ps.open_positions.append(VirtualPosition(symbol="AAA", asset_type="stock", side="LONG", quantity=100, entry_price=100.0,
                                                 entry_time=datetime(2026, 11, 30, 10), stop=90.0, target=130.0, last_mark=100.0))
        store.save()
        monkeypatch.setattr(wd, "_islem_saglayici", lambda f=fiyat: SimpleNamespace(get_quote=lambda s: SimpleNamespace(last=f)))
        r = TestClient(wd.app).post("/api/" + uc, json=govde)
        assert r.status_code == 200, r.text
        son = StateStore(yol).load_or_init(1.0)
        assert son.open_positions == [] and abs(son.equity - once) < 60          # yalnız kayma; bölünmesiz ≈ −7.500


# ---------------------------------------------------------------- BULGU-204-13: düzeltilmiş günlük bar
def _gunluk(ham: list[float], gunler: list[str], liste) -> pd.DataFrame:
    """Sağlayıcı gibi: ex'ten önceki barlar Π(1 − D/ham_önceki) ile çarpılır."""
    idx = pd.DatetimeIndex(gunler)
    f = np.ones(len(ham))
    for ex, d in liste:
        i = int(np.flatnonzero(idx.date < ex)[-1])
        f[: i + 1] *= 1 - d / ham[i]
    c = np.array(ham) * f
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1e6}, index=idx)


def test_204_13_duzeltme_geri_alma_ham_seriyi_kurar():
    liste = [(date(2026, 12, 1), 2.0), (date(2026, 12, 3), 1.0), (date(2026, 12, 10), 5.0)]
    ham, gunler = [100.0, 101.0, 99.0, 98.0, 97.5], ["2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03"]
    df = _gunluk(ham, gunler, liste[:2])
    kopya = df.copy()
    r = temettu.duzeltmeyi_geri_al(df, [t.date() for t in df.index], liste, date(2026, 12, 4))
    assert r["close"].to_numpy() == pytest.approx(ham) and r["low"].to_numpy() == pytest.approx(ham)
    assert df.equals(kopya) and (r["volume"] == 1e6).all()                    # girdi bozulmaz; gelecekteki ex uygulanmaz


def test_204_13_kesinti_telafisi_temettuyu_iki_kez_saymaz(monkeypatch):
    """Giriş 30 Kas 100; 1 Ara'da D = 2 ex; stop 98,5. 30 Kas'ın düzeltilmiş barı 98 görünür → sahte STOP olmamalı."""
    from nihai.data import alpaca_provider
    monkeypatch.setattr(alpaca_provider, "_adjustment", lambda: "all")
    pm, pos = _pm(stop=98.5, giris=datetime(2026, 11, 27, 10, 0))
    pos.son_bar_ts = "2026-11-27T10:01:00"
    gd = _gunluk([100.0, 100.0, 98.0], ["2026-11-27", "2026-11-30", "2026-12-01"], pm.temettuler["LMT"])
    dk = pd.DataFrame({"open": 98.0, "high": 98.0, "low": 98.0, "close": 98.0, "volume": 1e4},
                      index=pd.date_range("2026-12-02 14:30", periods=3, freq="1min", tz="UTC"))

    class Sag:
        def get_bars(self, s, iv, lookback_bars=0):
            return gd if iv == "1d" else dk
    assert pm.update_all_with_1m_bars(Sag(), datetime(2026, 12, 2, 9, 33), prefetched={"LMT": dk}) == []
    assert pos.entry_price == 98.0 and pos.stop == 96.5 and pos.unrealized_pnl == pytest.approx(0.0, abs=1e-6)
    monkeypatch.setattr(alpaca_provider, "_adjustment", lambda: "split")      # ham bar: dokunulmaz
    assert pm._pozisyon_tabani("LMT", gd, [t.date() for t in gd.index], date(2026, 12, 2)) is gd


# ---------------------------------------------------------------- BULGU-204-14: gölge kasada bölünme/temettü
@pytest.mark.parametrize("takvim, fiyat", [(({"AAA": [(date(2026, 9, 29), 4.0)]}, {}), 25.0),
                                           (({"AAA": [(date(2026, 9, 29), 0.1)]}, {}), 1000.0),
                                           (({}, {"AAA": [(date(2026, 9, 29), 1.5)]}), 98.5)])
def test_204_14_golge_kasa_kurumsal_islemi_bilir(monkeypatch, tmp_path, takvim, fiyat):
    def barlar(n, bas, f):
        return pd.DataFrame({"open": f, "high": f, "low": f, "close": f, "volume": 1e3},
                            index=pd.date_range(bas, periods=n, freq="1min"))
    ilk, sonra = barlar(4, "2026-09-28 14:00", 100.0), barlar(3, "2026-09-29 14:00", fiyat)
    monkeypatch.setattr(G, "aday", lambda s, df, shared=None: Signal(
        SignalAction.LONG, "AAA", 100.0, 99.0, 103.0, reasons=["t"], metadata={"strategy": "EventBreakout"})
        if df.index[-1] == ilk.index[1] else None)
    monkeypatch.setattr(G, "olc", lambda *a, **k: G.Olcum())
    istek = []
    monkeypatch.setattr(temettu, "kurumsal_takvim", lambda p, b: istek.append(b) or takvim)
    m = G.Motor(kok=tmp_path, bakiye=1e6)

    def besle(df, k):
        m.bar_isle("AAA", df.iloc[: k + 1], simdi=(df.index[k] + pd.Timedelta(seconds=61)).to_pydatetime(),
                   getir=lambda iv, n: df.iloc[: k + 1])
    for k in range(4):
        besle(ilk, k)
    kasa = m.kasalar["kontrol"]
    pos, = kasa.portfoy.open_positions
    maliyet = pos.entry_price * pos.quantity
    besle(sonra, 0)
    assert kasa.portfoy.open_positions == [pos] and not (tmp_path / "islemler.csv").exists()     # sahte STOP/TARGET yok
    assert istek[-1] == date(2026, 9, 29)
    assert abs(pos.unrealized_pnl) < 0.005 * maliyet


def test_204_14_takvim_bugun_acilana_istek_atmaz_ve_hatada_bos(monkeypatch):
    _, pos = _pm(giris=datetime(2026, 12, 1, 10, 0))
    monkeypatch.setattr(bolunme, "bolunmeler_toplu", lambda *a: pytest.fail("istek atıldı"))
    assert temettu.kurumsal_takvim([pos], date(2026, 12, 1)) == ({}, {})
    monkeypatch.setattr(bolunme, "bolunmeler_toplu", lambda *a: 1 / 0)
    assert temettu.kurumsal_takvim([pos], date(2026, 12, 2)) == ({}, {})


# ---------------------------------------------------------------- BULGU-204-15..17: veri
def test_204_15_opsiyon_arsivi_acilistan_once_ve_tatilde_yazmaz(monkeypatch, capsys):
    from nihai.data import option_archive as OA
    assert not OA.seans_basladi(datetime(2026, 12, 22, 4, 0))        # 12:00 TR görevi
    assert OA.seans_basladi(datetime(2026, 12, 22, 9, 30)) and OA.seans_basladi(datetime(2026, 12, 22, 16, 40))
    assert not OA.seans_basladi(datetime(2026, 12, 25, 12, 0)) and not OA.seans_basladi(datetime(2026, 12, 26, 12, 0))
    monkeypatch.setattr(OA, "seans_basladi", lambda: False)
    monkeypatch.setattr(OA, "snapshot", lambda *a, **k: pytest.fail("yazdı"))
    monkeypatch.setattr("sys.argv", ["x"])
    OA.main()
    assert "yazılmadı" in capsys.readouterr().out


def test_204_16_haftalik_yayinlanan_gunluk_seriler():
    from nihai.data.macro_regime import PUBLICATION_LAG as L
    assert all(L[s] >= 7 for s in ("DCOILWTICO", "DEXJPUS", "DTWEXBGS", "THREEFYTP10"))
    assert L["UNRATE"] == L["SAHMREALTIME"] == 38                    # 31 günlük ay + ayın 7'sindeki cuma


def test_204_17_kesik_cboe_yaniti_onbellegi_ezmez(monkeypatch, tmp_path):
    from nihai.data import cboe_data as C
    monkeypatch.setattr(C, "CBOE_CACHE_DIR", tmp_path)
    tam = pd.DataFrame({"DATE": pd.date_range("2020-01-01", periods=100).strftime("%m/%d/%Y"), "CLOSE": 20.0})
    monkeypatch.setattr(C.pd, "read_csv", lambda *a, **k: tam.copy())
    assert len(C.get_index("VIX", use_cache=False)) == 100
    ham = (tmp_path / "VIX.csv").read_bytes()
    assert b"\r\r\n" not in ham
    asil = C._ORIG_READ_CSV
    for kesik in (tam.iloc[:0], tam.iloc[:50]):
        monkeypatch.setattr(C.pd, "read_csv", lambda p, *a, _k=kesik, **k: _k.copy() if str(p).startswith("http") else asil(p, *a, **k))
        assert len(C.get_index("VIX", use_cache=False)) == 100
        assert (tmp_path / "VIX.csv").read_bytes() == ham


def test_204_17_cik_eslemesi_bayatlayinca_yenilenir(monkeypatch, tmp_path):
    from nihai.data import insider as I
    monkeypatch.setattr(I, "INSIDER_DIR", tmp_path)
    f = tmp_path / "_cik_map.json"
    f.write_text('{"AAA": 1}', encoding="utf-8")
    yanit = {"0": {"ticker": "YENI", "cik_str": 7}}
    monkeypatch.setattr(I, "_get", lambda *a, **k: yanit)
    monkeypatch.setattr(I, "_cik_map", None)
    assert I._load_cik_map() == {"AAA": 1}                           # taze: ağ yok
    eski = time.time() - (I.CIK_MAP_GUN + 1) * 86400
    os.utime(f, (eski, eski))
    monkeypatch.setattr(I, "_cik_map", None)
    monkeypatch.setattr(I, "_get", lambda *a, **k: None)
    assert I._load_cik_map() == {"AAA": 1} and I._cik_map is None    # yenilenemedi: bayat döner, yapışmaz
    monkeypatch.setattr(I, "_get", lambda *a, **k: yanit)
    assert I._load_cik_map() == {"YENI": 7}


# ---------------------------------------------------------------- BULGU-204-18: epizodik hafıza
@pytest.fixture
def epi(monkeypatch, tmp_path):
    from nihai.ai import episodic
    monkeypatch.setattr(episodic, "EPISODES_FILE", tmp_path / "e.jsonl")
    return episodic


def test_204_18_ayni_karar_bari_tek_ani(epi, monkeypatch):
    """Pzt kapanıştan sonra (21:30 UTC) ve Salı seans içi aynı barı (Pzt) değerlendirir; Salı kapanışından sonrası yeni bar."""
    an = {}
    monkeypatch.setattr(epi, "_utc_now_iso", lambda: an["t"])

    def yaz(t, vix, tag="abstain"):
        an["t"] = t
        return epi.append_episode("ai_decision", "NVDA", {"vix": vix}, f"g={vix}", ["s", tag], ayni_gun_tekil=True).id
    a = yaz("2026-12-14T21:30:00+00:00", 17.0)
    assert yaz("2026-12-15T15:00:00+00:00", 17.4) == a == yaz("2026-12-15T20:59:00+00:00", 18.0)
    assert yaz("2026-12-15T15:00:00+00:00", 17.4, "long_bias") != a        # karar değişti
    assert yaz("2026-12-15T21:00:00+00:00", 18.0) != a                     # Salı barı kapandı
    assert epi.karar_gunu("2026-12-19T12:00:00+00:00") == "2026-12-18"     # Cumartesi → Cuma


def test_204_18_ileri_bakisli_cozum_okunmaz_ve_yeniden_cozulur(epi, monkeypatch):
    monkeypatch.setattr(epi, "_utc_now_iso", lambda: "2026-12-14T15:00:00+00:00")        # 10:00 ET: son bar 11 Ara
    e = epi.append_episode("ai_decision", "NVDA", {"x": 1.0}, tags=["s", "abstain"])
    epi.resolve_episode(e.id, {"win": True, "fwd_ret_pct": 3.0, "decision_bar": "2026-12-14T00:00:00+00:00"})
    assert epi._merged_episodes()[0].outcome is None
    epi.resolve_episode(e.id, {"win": False, "fwd_ret_pct": -1.0, "decision_bar": "2026-12-11T00:00:00+00:00"})
    assert epi._merged_episodes()[0].outcome["win"] is False


def test_204_18_olgunlasmamis_karar_kirpilmaz(epi):
    simdi = datetime(2026, 12, 22, tzinfo=UTC)
    taze = epi.Episode("a", "2026-12-15T00:00:00+00:00", "ai_decision")
    eski = epi.Episode("b", "2026-11-01T00:00:00+00:00", "ai_decision")
    cozulmus = epi.Episode("c", "2026-12-20T00:00:00+00:00", "ai_decision", outcome={"win": True})
    sik = {("ai_decision", ()): 3}
    s = [epi._forget_score(x, sik, simdi) for x in (taze, cozulmus, eski)]
    assert s[0] > s[1] > s[2]


def test_204_18_rapor_kopyalari_tek_sayar(epi, monkeypatch):
    from nihai.ai import episode_resolver as er
    for sym, n, win in (("A", 5, True), ("B", 1, False)):
        for _ in range(n):
            e = epi.append_episode("ai_decision", sym, {"x": 1.0}, tags=["s", "long_bias"])
            epi.resolve_episode(e.id, {"win": win, "fwd_ret_pct": 1.0 if win else -1.0, "decision_bar": "2026-08-21T00:00:00+00:00"})
    r = er.outcome_report()
    assert (r["n_cozulmus"], r["n_tekil"], r["isabet"], r["ort_ileri_getiri_pct"]) == (6, 2, 0.5, 0.0)


# ---------------------------------------------------------------- BULGU-204-19..22
def test_204_19_golge_ozellikleri_long_sorar(monkeypatch):
    from nihai.ai import shadow_runner as sr
    from nihai.signals import strategy
    monkeypatch.setattr(strategy, "_VIX_LOADED", True)
    rs = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(rs.normal(0, 0.01, 260)))
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6},
                      index=pd.bdate_range("2025-12-01", periods=260))
    assert sr._cheap_features(df)["is_long"] == 1.0


def test_204_19_short_adayin_bl_gorusu_ters_isaretli():
    from nihai.ai.portfolio import _build_bl_views
    q = [_build_bl_views([{"symbol": "A", "posterior": 0.7, "side": s}], ["A"])[0]["q"] for s in ("LONG", "SHORT", None)]
    assert q[0] > 0 and q[1] == pytest.approx(-q[0]) and q[2] == q[0]


def test_204_20_kalin_kuyruklu_tek_rejim_iki_rejim_sayilmaz():
    from nihai.ai import regime_hmm as rh
    for tohum in range(3):
        x = 0.01 * np.random.default_rng(tohum).standard_t(3, 800)
        s = rh.hmm_select_states(x, (2, 3))
        assert s["tek_durum_yeterli"] and not s["decisive"]
        assert rh._tek_durum_bic(x) - s["bic_tek_durum"] > 10          # Gauss tek başına bunu göremezdi


def test_204_21_kisa_vadeli_ssvi_egimi_yakalar():
    from nihai.ai import options_math as om
    k = np.linspace(-0.08, 0.08, 15)
    p = {"rho": -0.6, "eta": 1.1, "gamma": 0.45}
    dil = [{"log_moneyness": k.tolist(), "total_variance": om.ssvi_total_variance(k, th, p).tolist(), "t": t}
           for th, t in ((0.0008, 0.02), (0.0016, 0.04))]
    f = om.ssvi_fit(dil)
    assert f["rho"] == pytest.approx(-0.6, abs=0.05) and f["rmse"] < 1e-6 and f["no_arb"]["arb_free"]


def test_204_22_ayni_barin_sonucu_ayni_bara_sizmaz():
    from nihai.ai import online
    y = [1, 1, 1, 0, 0, 0]
    g = ["a"] * 3 + ["b"] * 3
    assert online.running_base_rate(y, gruplar=g).tolist() == pytest.approx([0.5] * 3 + [0.8] * 3)
    r = online.hedge_combine([[0.9, 0.1]] * 6, y, gruplar=g)
    assert np.allclose(r["weights"][:3], 1 / 3) and r["weights"][3][0] > 0.85 and np.allclose(r["weights"][3], r["weights"][5])
    assert np.allclose(r["combined"][3:], r["weights"][3] @ [0.9, 0.1, 0.8]) and r["combined"][3] > 0.75      # topluluk = ağırlıklı ortalama
    a, b = online.hedge_combine([[0.9, 0.1]] * 6, y), online.hedge_combine([[0.9, 0.1]] * 6, y, gruplar=list(range(6)))
    assert np.array_equal(a["combined"], b["combined"])
    assert online.running_base_rate(y, gruplar=["a"]) is None


def test_204_22_az_kumede_t_esigi_student_ve_olculemedi():
    from nihai.ai.learning import t_esigi
    assert t_esigi(None) == 1.645 and t_esigi(["a", "b", "a"]) is None
    assert t_esigi(list(range(5))) == pytest.approx(2.1318, abs=1e-3) and t_esigi(list(range(500))) == pytest.approx(1.648, abs=1e-3)


def test_204_22_tek_seanslik_defter_olculemedi_der_hukum_vermez(monkeypatch):
    from datetime import timedelta

    from nihai.ai import calibration_loop as cl
    rs = np.random.default_rng(1)

    def satirlar(gun):
        t0 = datetime(2026, 12, 1, 15)
        for i in range(1500):
            ts = t0 + timedelta(days=i * gun // 1500, minutes=i % 300)
            p = float(rs.uniform(0.2, 0.8))
            yield ts, p, int(rs.random() < p), ts
    monkeypatch.setattr(cl, "_load_pairs_with_horizon", lambda *a: list(satirlar(1)))
    r = cl.evaluate_source("pwin")
    assert r["durum"] == "YETERSIZ" and "seans" in r["gerekce"]
    monkeypatch.setattr(cl, "_load_pairs_with_horizon", lambda *a: list(satirlar(40)))
    r = cl.evaluate_source("pwin")
    assert r["durum"] == "OLCULDU" and r["t_esik"] == pytest.approx(1.895, abs=0.01)      # son 20 seans → 8 OOS seansı
