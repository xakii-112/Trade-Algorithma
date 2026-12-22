"""Tur-132 (A) — Gemini'nin 3 Aralık "5. nesil" denetiminin canlı motor / veri / yürütme / nöral bulguları
(BULGU-132-1..8 kritik, Y1..Y12, M1/M3/M4/M12/M13/M15).

Her test DÜZELTME SONRASI davranışı Gemini'nin (ya da doğrulamada kurulan) minimal yeniden üretimine bağlar ve —
Tur-131 dersi — öbür savunma katmanını ATLATAN girdiyle kurulur (casus, AssertionError atan sahte, eski artefakt).
Ağ yok; yan etkili dosyalar tmp_path altında. Web / istatistik / araştırma bulguları `test_tur132_gemini_5nesil_b.py`.
"""
from __future__ import annotations

import asyncio
import json
import math
import queue
import threading
import time
from collections import deque
from datetime import UTC, date, datetime, timedelta
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from nihai.signals.strategy import Signal, SignalAction


def _sig(stop: float = 95.0, target: float = 110.0, *, price: float = 100.0, action=SignalAction.LONG,
         sym: str = "AAPL", metadata: dict | None = None):
    s = Signal(action, sym, price, stop, target, ["T"], 2.0, 2.0)
    if metadata is not None:
        s.metadata = metadata
    return s


# =========================================================================== K3 — durdurmada hayalet likidasyon
def _tek_sembol(o: np.ndarray, c: np.ndarray) -> dict[str, pd.DataFrame]:
    idx = pd.bdate_range("2024-01-01", periods=len(c))
    return {"X": pd.DataFrame({"open": o, "high": np.fmax(o, c), "low": np.fmin(o, c), "close": c,
                               "volume": 1e6}, index=idx)}


def test_132_k3_durdurmada_pozisyon_tasinir_kayip_acilista_gerceklesir():
    from nihai.signals import quant_portfoy as qp
    p = np.linspace(100.0, 200.0, 300)
    o, c = p.copy(), p.copy()
    o[296:298] = np.nan
    c[296:298] = np.nan                       # 2 gün işlem durdurma
    o[298:] = 40.0
    c[298:] = 40.0                            # −%80 açılış
    data = _tek_sembol(o, c)
    res = qp.kos(data, ayar=qp.Ayar(bant=0.0, maliyet=0.0), bas=str(data["X"].index[290].date()))
    r = res["r"]
    assert r.iloc[-2] < -0.15                 # eskiden 0,0: pozisyon durdurmada eski fiyattan hayalet kapanıyordu
    assert abs(r.loc[data["X"].index[296]]) < 1e-12 and abs(r.loc[data["X"].index[297]]) < 1e-12


def test_132_k3_tek_gunluk_delikte_hayalet_devir_yok():
    from nihai.signals import quant_portfoy as qp
    p = np.linspace(100.0, 200.0, 300)
    o, c = p.copy(), p.copy()
    o[295] = np.nan
    c[295] = np.nan
    data = _tek_sembol(o, c)
    idx = data["X"].index
    t0 = 280
    _, _, O, C = qp.panel_kur(data)
    W, _ = qp.agirlik_serisi(C, qp.Ayar(bant=0.0, maliyet=0.0), ["_"], bas=t0)
    sim = qp.simule(O, C, W, qp.Ayar(bant=0.0, maliyet=0.0), bas=t0)
    devir = pd.Series(sim["devir"], index=idx[sim["bas"]:])
    assert devir.loc[idx[295]] == 0.0         # işlem görmeyen günde pozisyon değiştirilemez (eskiden zorla çıkış)


# =========================================================================== K4 + Y4 — akış sağlayıcı
def _akis():
    from nihai.data import alpaca_stream_provider as asp
    return asp, asp.AlpacaStreamProvider(symbols=[], max_symbols=2, rest=MagicMock())


def test_132_k4_bayat_islem_taze_kotasyonu_ezmez_bayat_kotasyon_olculmus_sayilmaz():
    from nihai.data.data_provider import Quote
    asp, sp = _akis()
    eski, yeni = datetime(2026, 5, 1, 14, 0, tzinfo=UTC), datetime(2026, 5, 1, 14, 30, tzinfo=UTC)
    sp._quotes["AAPL"] = Quote("AAPL", 102.00, 102.04, 102.02, yeni, spread_measured=True)
    sp._trades["AAPL"] = (100.00, eski)
    sp._minutes["AAPL"] = deque([(pd.Timestamp(yeni), 102.0, 102.1, 101.9, 102.02, 100.0)], maxlen=2000)
    q = sp.get_quote("AAPL")
    assert q.last == pytest.approx(102.02) and q.timestamp == yeni            # eskiden last=100 (bid'in $2 altı)
    sp._quotes["MSFT"] = Quote("MSFT", 100.00, 100.04, 100.02, eski, spread_measured=True)
    sp._trades["MSFT"] = (101.50, yeni)
    sp._minutes["MSFT"] = deque([(pd.Timestamp(yeni), 101.5, 101.6, 101.4, 101.5, 100.0)], maxlen=2000)
    q2 = sp.get_quote("MSFT")
    assert q2.last == pytest.approx(101.5) and q2.spread_measured is False     # bayat bid/ask canlı NBBO değil
    sp._quotes["IBM"] = Quote("IBM", 100.00, 100.04, 100.02, yeni, spread_measured=True)
    sp._trades["IBM"] = (100.01, yeni - timedelta(seconds=5))                   # tolerans içinde: işlem fiyatı
    sp._minutes["IBM"] = deque([(pd.Timestamp(yeni), 100.0, 100.1, 99.9, 100.0, 100.0)], maxlen=2000)
    assert sp.get_quote("IBM").last == pytest.approx(100.01)


def test_132_y4_cift_sinif_sembol_akista_noktali():
    from nihai.data.data_provider import Quote
    asp, sp = _akis()
    t = datetime(2026, 5, 1, 14, 30, tzinfo=UTC)
    sp._quotes["BRK.B"] = Quote("BRK.B", 400.0, 400.1, 400.05, t, spread_measured=True)
    sp._minutes["BRK.B"] = deque([(pd.Timestamp(t), 400.0, 400.1, 400.0, 400.05, 1.0)], maxlen=2000)
    q = sp.get_quote("BRK-B")
    assert q is not None and q.symbol == "BRK-B" and q.bid == 400.0
    sp._rest.get_quote.assert_not_called()                                      # eskiden kalıcı ıska → REST
    assert asp._akis_sembolu("bf-b") == "BF.B"


def test_132_y4_abonelik_butcesi_eszamanli_cagrida_asilmaz():
    asp, sp = _akis()

    class _YavasAkis:
        def subscribe_bars(self, *_a):
            time.sleep(0.05)

        def subscribe_quotes(self, *_a):
            time.sleep(0.05)

    sp._stream, sp._stream_ok = _YavasAkis(), True
    iscler = [threading.Thread(target=sp._ensure_subscribed, args=(f"S{i}",)) for i in range(6)]
    for t in iscler:
        t.start()
    for t in iscler:
        t.join()
    assert len(sp._subscribed) == 2                                             # eskiden 3/2 (IEX 405)


def test_132_y4_baslamadan_durdurulan_akis_baglanmaz():
    from nihai.data import alpaca_stream_provider as asp
    if not hasattr(asp, "_patched_run_forever"):
        pytest.skip("alpaca-py kurulu değil")
    q: queue.Queue = queue.Queue()
    q.put_nowait({"should_stop": True})
    baglandi: list[int] = []

    class _Akis:
        _handlers = {"bars": {"AAPL": object()}}
        _stop_stream_queue = q
        _name = "test"

        async def _start_ws(self):
            baglandi.append(1)

    asyncio.run(asp._patched_run_forever(_Akis()))
    assert baglandi == []                                                       # eskiden _should_run=True ile ezilip bağlanıyordu


# =========================================================================== K5 — TradingView saat dilimi
def test_132_k5_tv_yerel_damga_naive_utc_ve_olusan_bar_atilir(monkeypatch):
    pytest.importorskip("tvDatafeed")          # isteğe bağlı paket (PyPI'de yok)
    from nihai.data import tv_provider as tv

    class _Sabit(datetime):
        @classmethod
        def now(cls, tz=None):
            t = datetime(2026, 12, 2, 16, 10, tzinfo=UTC)      # 11:10 ET, seans içi
            return t if tz is not None else t.replace(tzinfo=None)

    monkeypatch.setattr(tv, "datetime", _Sabit)
    # tvDatafeed gibi: makinenin YEREL saatine çevrilmiş naive damga (fromtimestamp)
    utc = [datetime(2026, 12, 2, h, 0, tzinfo=UTC) for h in (14, 15, 16)]
    idx = pd.DatetimeIndex([datetime.fromtimestamp(t.timestamp()) for t in utc])
    raw = pd.DataFrame({"symbol": "NASDAQ:AAPL", "open": [1.0, 2.0, 3.0], "high": [1.0, 2.0, 3.0],
                        "low": [1.0, 2.0, 3.0], "close": [1.0, 2.0, 3.0], "volume": [1, 1, 1]}, index=idx)
    prov = tv.TradingViewProvider.__new__(tv.TradingViewProvider)
    prov._tv = MagicMock()
    prov._tv.get_hist.return_value = raw
    out = prov.get_bars("AAPL", "1h", lookback_bars=10)
    assert list(out.index) == [pd.Timestamp("2026-12-02 14:00"), pd.Timestamp("2026-12-02 15:00")]


# =========================================================================== K6 + M4 — nöral OOD
def test_132_k6_train_zmax_q99_satir_max_ile_tutarli():
    from nihai.ai.neural import NeuralCapacity
    rng = np.random.default_rng(42)
    X = rng.standard_normal((800, 48))
    y = rng.integers(0, 2, 800).astype(float)
    nc = NeuralCapacity("deep_mlp", [f"f{i}" for i in range(48)], seed=42).fit(
        X, y, max_epochs=1, val_frac=0.0, batch_size=256)
    asim = float(np.mean(nc.ood_zmax(X) > nc.train_zmax_q99))
    assert asim <= 0.02                                                          # eskiden hücre kantili: %60+


def test_132_k6_sonlu_girdinin_tasmasi_sonsuz_uzak():
    from nihai.ai.neural import NeuralCapacity
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(0.0, 1e-6, 100), rng.normal(0.0, 1.0, 100)])
    nc = NeuralCapacity("deep_mlp", ["a", "b"], seed=42).fit(X, rng.integers(0, 2, 100).astype(float),
                                                            max_epochs=1, val_frac=0.0)
    assert np.isinf(nc.ood_zmax([[1e305, 0.1]])[0])                              # eskiden 0,10 → kapı geçiliyordu
    nc._feat_sigma = np.zeros(2)                                                 # σ'sı hep 0 eski artefakt
    assert np.isinf(nc.ood_zmax([[np.nan, 0.1]])[0]) and nc.ood_zmax([[0.0, 0.1]])[0] == 0.0


def test_132_k6_golge_kopru_tasma_ve_eski_artefakt():
    from nihai.execution.neural_shadow import _NeuralShadow
    sh = _NeuralShadow.__new__(_NeuralShadow)
    sh._mu, sh._sigma = np.zeros(2), np.array([1e-8, 1.0])
    assert sh._abs_z_max(np.array([1e305, 0.5])) == math.inf                     # eskiden 0,5
    sh._sigma = np.zeros(2)
    assert sh._abs_z_max(np.array([np.nan, 0.5])) == math.inf                    # eskiden None (kapı atlanıyordu)


def test_132_m4_status_siki_json_ve_selfcheck_canli_sayaci_kirletmez(monkeypatch, tmp_path):
    from nihai.execution import neural_shadow as ns
    sh = ns._NeuralShadow.__new__(ns._NeuralShadow)
    for ad, v in dict(_model=object(), tier="t", card_hash="h", _passes=5, reason=None, device="cpu",
                      train_interval="1m", train_pos_rate=0.5, _max_z=6.0, max_z_seen=math.inf,
                      _max_z_mode="auto", train_zmax_q99=3.0, n_members=1, n_ok=7, n_ood=1,
                      n_saturated=0, govde=None).items():
        setattr(sh, ad, v)
    json.dumps(sh.status(), allow_nan=False)                                     # eskiden ValueError (inf)
    assert sh.status()["max_z_seen_sonsuz"] is True

    from nihai.signals.meta_features import FEATURE_NAMES
    pd.DataFrame([{k: 0.1 for k in FEATURE_NAMES}] * 3).to_csv(tmp_path / "live_features_log.csv", index=False)
    monkeypatch.setattr("nihai.config.DATA_DIR", tmp_path)

    def sahte_pwin(feats, side):
        sh.n_ok += 1
        return (0.5, 0.1)
    sh.pwin = sahte_pwin
    sh.max_z_seen = 2.0
    monkeypatch.setattr(ns, "get_shadow", lambda: sh)
    out = ns.selfcheck(sample=3)
    assert out["uretildi"] == 6 and sh.n_ok == 7                                  # eskiden 13 (sentetik çağrılar)


# =========================================================================== K8 — quant ileri defteri hizalama
def test_132_k8_motor_damgasi_gerceklesme_gunune_hizalanir():
    from research import ileri_quant_portfoy as IQP
    gun = pd.bdate_range("2026-11-17", periods=8)
    q0 = pd.Series(np.arange(1.0, 8.0), index=gun[:-1])                          # damga d = d+1'in getirisi
    tw = pd.Series(np.arange(1.0, 8.0), index=gun[1:])
    h = IQP.gerceklesme_hizala({"q0": q0, "tw_ewmac": tw})
    assert list(h["q0"].index) == list(gun[1:]) and np.allclose(h["q0"].to_numpy(), tw.to_numpy())


def test_132_k8_birlestir_ilk_ileri_motor_gununu_silmez():
    from research import ileri_quant_portfoy as IQP
    k = IQP.KAYIT_GUNU
    sonra = pd.bdate_range(k + pd.Timedelta(days=1), periods=3)
    Y = pd.DataFrame({"tarih": [k, *sonra, *sonra], "kol": ["q0"] * 4 + ["tw_ewmac"] * 3,
                      "getiri": [0.05, -0.02, 0.01, 0.0, 0.05, -0.02, 0.01]})
    defter = Y[(Y.tarih > k) & (Y.tarih <= sonra[1])].reset_index(drop=True)     # eski kural: k satırı yok
    yeni, sorun = IQP.birlestir(Y, defter)
    assert not sorun
    eklenen = set(zip(yeni.tarih, yeni.kol, strict=True))
    assert (k, "q0") in eklenen and (k, "tw_ewmac") not in eklenen               # yalnız motorun ilk ileri günü
    assert (sonra[2], "q0") in eklenen and (sonra[0], "q0") not in eklenen        # yazılmış satır tekrar eklenmez


def test_132_k8_rapor_p2_gerceklesme_gunuyle_eslesir():
    from research import ileri_quant_portfoy as IQP
    rng = np.random.default_rng(3)
    gun = pd.bdate_range("2026-11-19", periods=120)
    r = rng.normal(0.0005, 0.01, 120)
    m = 0.9 * r + rng.normal(0.0, 0.002, 120)                                     # aynı gün güçlü ilişkili motor
    satir = [(g, "tw_ewmac", float(x)) for g, x in zip(gun, r, strict=True)]
    satir += [(g, "q0", float(x)) for g, x in zip(gun[:-1], m[1:], strict=True)]  # q0 bir gün önde damgalı
    satir += [(g, "q1", float(x)) for g, x in zip(gun[:-1], m[1:] * 1.1, strict=True)]
    defter = pd.DataFrame(satir, columns=["tarih", "kol", "getiri"])
    p2 = IQP.rapor(defter, bugun=pd.Timestamp("2027-06-01"))["birincil"]["P2"]
    assert p2["rho"] is not None and p2["rho"] > 0.9                              # hizasız eşleşmede ρ ≈ 0


# =========================================================================== Y1 — audit zinciri
def test_132_y1_uyari_cagrisi_zincire_yazmaz(monkeypatch, tmp_path):
    from nihai.signals import signal_engine as se
    monkeypatch.setattr(se, "LOG_DIR", tmp_path)
    halka: list[str] = []
    monkeypatch.setattr(se, "_zincire_yaz", lambda tur, kayit: halka.append(tur))
    s = _sig()
    se.log_signal(s, accepted=True, extra="SIGNAL_ALERT (risk-bağımsız)", zincir=False)
    se.log_signal(s, accepted=False, extra="RISK_REJECT: X")
    assert halka == []                                                            # eskiden reddedilen sinyal "kabul" mühürlü
    se.log_signal(s, accepted=True, extra="sizing={}")
    assert halka == ["sinyal"]                                                    # tek gerçek kabul = tek halka


def test_132_y1_canli_uyari_cagrisi_zincir_kapali():
    import ast
    import inspect

    from nihai.execution import main as M
    agac = ast.parse(inspect.getsource(M))
    uyari = [n for n in ast.walk(agac) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "log_signal"
             and any(isinstance(a, ast.Constant) and "SIGNAL_ALERT" in str(a.value)
                     for a in [*n.args, *[k.value for k in n.keywords]])]
    assert len(uyari) == 1
    assert any(k.arg == "zincir" and getattr(k.value, "value", None) is False for k in uyari[0].keywords)


# =========================================================================== Y2 — etki modeli
def test_132_y2_cikis_etkisi_net_rrda():
    from nihai.risk.position_manager import SlippageModel
    slip = SlippageModel(stock_slippage_pct=0.001, impact_coef=0.5)
    giris = slip.apply_entry(100.0, "LONG", "stock", qty=1000, adv_shares=1000.0, sigma=0.05)
    etkisiz = slip.net_rr(giris, 99.0, 110.0, "LONG")
    etkili = slip.net_rr(giris, 99.0, 110.0, "LONG", qty=1000, adv_shares=1000.0, sigma=0.05)
    assert etkili < etkisiz                                                       # çıkış da aynı adetle etki öder
    sade = SlippageModel(stock_slippage_pct=0.001, impact_coef=0.0)
    assert sade.net_rr(100.1, 99.0, 110.0, "LONG", qty=1000, adv_shares=1000.0, sigma=0.05) == \
        sade.net_rr(100.1, 99.0, 110.0, "LONG")                                   # IMPACT_COEF=0 → bit-denk


def test_132_y2_etkili_dolumda_yeniden_boyutlanir():
    import ast
    import inspect
    import textwrap

    from nihai.execution import main as M
    # Tur-198 (K3): etkili dolum adımı `_etki_yeniden_sinama`ya taşındı (dalları test_tur198'de davranışla sınanır).
    assert "_etki_yeniden_sinama(" in inspect.getsource(M.scan_symbol)
    agac = ast.parse(textwrap.dedent(inspect.getsource(M._etki_yeniden_sinama)))
    cagrilar = [n for n in ast.walk(agac) if isinstance(n, ast.Call)
                and getattr(n.func, "attr", "") == "size_stock"]
    assert any(any(k.arg == "entry" and getattr(k.value, "id", "") == "fill_imp" for k in c.keywords)
               for c in cagrilar)


# =========================================================================== Y3 + M12 — durum deposu
def test_132_y3_bozuk_durum_dosyasi_tum_durumu_sifirlar(monkeypatch, tmp_path):
    from nihai.execution import state as st
    monkeypatch.setattr(st, "ENABLE_KILL_SWITCH", True)
    yol = tmp_path / "state.json"
    yol.write_text(json.dumps({"portfolio": {"equity": 5.0}, "kill_switch_active": True,
                               "unsettled_lots": [{"settle_date": "2099-01-01", "amount": 12000.0}],
                               "recent_trades_pnl": [1.0] * 10, "symbol_cooldowns": {"AAPL": "bozuk"}}),
                   encoding="utf-8")
    s = st.StateStore(yol)
    p = s.load_or_init(100_000.0)
    assert p.equity == 100_000.0
    assert s.kill_switch_active is False and s.unsettled_lots == [] and len(s.recent_trades_pnl) == 0


def test_132_y3_nan_pnl_kill_switchi_susturmaz(monkeypatch, tmp_path):
    from nihai.execution import state as st
    monkeypatch.setattr(st, "ENABLE_KILL_SWITCH", True)
    monkeypatch.setattr(st, "KILL_SWITCH_MIN_TRADES", 5)
    s = st.StateStore(tmp_path / "s.json")
    s.load_or_init(100_000.0)
    s.record_trade_pnl(float("nan"))
    for _ in range(6):
        s.record_trade_pnl(-1000.0)
    assert s.kill_switch_active is True and all(math.isfinite(x) for x in s.recent_trades_pnl)


def test_132_m12_takas_gunu_datetime_ve_eski_saatli_lot(tmp_path):
    from nihai.execution import state as st
    assert type(st._takas_gunu(datetime(2026, 5, 1, 14, 30), 0)) is date
    s = st.StateStore(tmp_path / "s.json")
    s.load_or_init(100_000.0)
    s.unsettled_lots = [{"settle_date": "2026-05-02T14:30:00", "amount": 5000.0}]
    s.cash_timeline(date(2026, 5, 1))                                             # eskiden ValueError
    s.settle_matured(date(2026, 5, 2))
    assert s.unsettled_lots == []                                                 # eskiden 1 gün fazla kilitli


# =========================================================================== Y5 — Alpaca REST
def test_132_y5_nan_kotasyon_b4_kapisini_gecemez():
    from nihai.data import alpaca_provider as ap
    aq = MagicMock(bid_price=float("nan"), ask_price=150.0, timestamp=datetime(2026, 5, 1, tzinfo=UTC))
    q = ap._quote_from_alpaca(aq, "AAPL")
    assert all(math.isfinite(v) for v in (q.bid, q.ask, q.last)) and q.spread_measured is False
    assert ap.quote_diverges(float("nan"), 150.0) is True                          # eskiden False (kapı geçiliyordu)
    assert ap.quote_diverges(1.0, float("inf")) is False                          # sonsuz çapa = bilgi yok


def test_132_y5_sonsuz_capa_saklanmaz_ve_multiindex_yanlis_sembol():
    from nihai.data import alpaca_provider as ap
    prov = ap.AlpacaProvider.__new__(ap.AlpacaProvider)
    prov._last_close = {}
    prov._remember_close("AAPL", pd.DataFrame({"close": [float("inf")]}))
    assert prov._last_close == {}
    idx = pd.MultiIndex.from_tuples([("MSFT", pd.Timestamp("2026-07-24 19:00", tz="UTC")),
                                     ("NVDA", pd.Timestamp("2026-07-24 19:00", tz="UTC"))])
    raw = pd.DataFrame({"open": [402.0, 132.0], "high": [402.0, 132.0], "low": [402.0, 132.0],
                        "close": [402.0, 132.0], "volume": [1, 1]}, index=idx)
    assert ap._normalize_alpaca_bars(raw, "AAPL", "1d", 10).empty                 # eskiden MSFT/NVDA "AAPL" diye


def test_132_y5_nan_greek_zincire_yazilmaz():
    from nihai.data import alpaca_provider as ap
    df = pd.DataFrame({"contractSymbol": ["X1"], "bid": [1.0], "ask": [1.1], "impliedVolatility": [0.3],
                       "delta": [0.5], "gamma": [0.02], "theta": [-0.1], "vega": [0.2]})
    snap = {"greeks": {"delta": float("nan"), "gamma": float("inf"), "theta": -0.2, "vega": 0.3}}
    out, _ = ap.enrich_chain_side(df, {"X1": snap})
    assert out.loc[0, "delta"] == 0.5 and out.loc[0, "gamma"] == 0.02 and out.loc[0, "theta"] == -0.2


# =========================================================================== Y6–Y8 — otomatik tarayıcı
def test_132_y6_run_immediately_false_hemen_taramaz(monkeypatch):
    from nihai.execution import auto_screener as asc
    cagri: list[int] = []
    monkeypatch.setattr(asc, "girdi_tazelenmedi", lambda: False)
    monkeypatch.setattr(asc, "scan_and_update", lambda stop_event=None: cagri.append(1) or [])
    sc = asc.AutoScreener(interval_hours=4.0, run_immediately=False)
    t = threading.Thread(target=sc._loop, daemon=True)
    t.start()
    time.sleep(0.3)
    sc.stop()
    t.join(timeout=10)
    assert cagri == []                                                            # eskiden 0,000 sn'de ikinci tarama


def test_132_y7_sonlu_olmayan_metrik_siralamaya_girmez(monkeypatch):
    from nihai.execution import auto_screener as asc
    for ad, v in (("SCREEN_HYBRID_ENABLED", False), ("AUTO_SCREEN_SORT", "sharpe"), ("AUTO_SCREEN_MIN_TRADES", 5),
                  ("AUTO_SCREEN_MIN_EXPECTANCY", 0.0), ("AUTO_SCREEN_MAX_RUIN", 0.1)):
        monkeypatch.setattr(asc, ad, v)
    satir = [{"symbol": s, "trades": 50, "expectancy": 1.0, "sharpe": sh, "ruin_prob": 0.0}
             for s, sh in (("KOTU", -5.0), ("NAN", float("nan")), ("INF", float("inf")), ("IYI", 4.0))]
    assert [r["symbol"] for r in asc._rank(satir)] == ["IYI", "KOTU"]


def test_132_y8_odak_katmani_yalniz_secilenler_ve_bos_evren(monkeypatch):
    from nihai.execution import auto_screener as asc
    goruldu: dict = {}
    monkeypatch.setattr(asc, "olculemeyen_strateji", lambda: None)
    monkeypatch.setattr(asc, "DUAL_TIER_ENABLED", True)
    monkeypatch.setattr(asc, "FOCUSED_TOP_N", 5)
    monkeypatch.setattr(asc, "scan_universe", lambda stop_event=None: [{"symbol": "ZZZ", "trades": 30, "sharpe": 1.0}])
    monkeypatch.setattr(asc, "_write_ranking_csv", lambda rows: None)
    monkeypatch.setattr(asc, "build_universe", lambda *_a: ["AAA", "BBB", "ZZZ"])
    monkeypatch.setattr(asc.watchlist, "replace", lambda lst, **kw: goruldu.update(kw) or list(lst))
    asc.scan_and_update()
    assert goruldu["focused_n"] == 1                                              # eskiden 5 → elenenler odakta
    monkeypatch.setattr(asc, "DUAL_TIER_ENABLED", False)
    monkeypatch.setattr(asc, "AUTO_SCREEN_TOP_N", 0)
    monkeypatch.setattr(asc, "build_universe", lambda *_a: [])
    monkeypatch.setattr(asc.watchlist, "replace", lambda *a, **k: pytest.fail("boş evren watchlist'i sildi"))
    monkeypatch.setattr(asc.watchlist, "current", lambda: ["AAPL"])
    assert asc.scan_and_update() == ["AAPL"]


# =========================================================================== Y9 — sinyal motoru defterleri
def test_132_y9_otopsi_none_cikis_fiyati_ve_date_giris(monkeypatch, tmp_path):
    from nihai.signals import signal_engine as se
    monkeypatch.setattr(se, "LOG_DIR", tmp_path)
    monkeypatch.setattr(se, "_zincire_yaz", lambda *a: None)
    tr = se.TradeRecord("AAPL", "T", date(2026, 5, 1), 100.0, None, None, None, None, 10.0, 2.0, 1,
                        exit_time=datetime(2026, 5, 2, 10, 0), exit_price=None)
    se.log_trade_postmortem(tr)                                                   # eskiden iki ayrı TypeError
    assert "N/A" in (tmp_path / "trade_log.txt").read_text(encoding="utf-8")


def test_132_y9_bomlu_defterin_exit_time_kolonu_korunur(monkeypatch, tmp_path):
    from nihai.signals import signal_engine as se
    yol = tmp_path / "trades.csv"
    satir = {k: "" for k in se.TRADES_CSV_HEADER} | {"exit_time": "2026-05-01T15:00:00", "symbol": "AAPL"}
    import csv
    with yol.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=se.TRADES_CSV_HEADER)
        w.writeheader()
        w.writerow(satir)
    monkeypatch.setattr(se, "TRADES_CSV", yol)
    se._ensure_trades_header()
    with yol.open(encoding="utf-8-sig", newline="") as f:
        assert next(csv.DictReader(f))["exit_time"] == "2026-05-01T15:00:00"      # eskiden "" (tüm geçmiş silindi)
    assert yol.read_bytes().startswith(b"\xef\xbb\xbf")                      # başlık güncel → sahte göç/yeniden yazım YOK


# =========================================================================== Y10–Y12
def test_132_y10_golge_verdikt_quant_icin_kapsam_disi(monkeypatch):
    from nihai.execution import ai_advisor as aa
    monkeypatch.delenv("AI_VERDICT_LOG", raising=False)
    monkeypatch.setattr(aa, "_judge", lambda *a, **k: pytest.fail("kapsam dışı adayda decide() çağrıldı"))
    v = aa.shadow_verdict("AAPL", None, _sig(metadata={"strategy": "quant_trend"}), side="LONG")
    assert v == {"action": aa.KAPSAM_DISI, "post": None, "veto": 0, "side": "LONG"}


def test_132_y10_golge_kasa_kapsam_disini_tam_boyutla_gecirir():
    from nihai.execution import ai_advisor as aa
    from nihai.execution import golge_kasalar as gk
    o = gk.Olcum(ai_action=aa.KAPSAM_DISI, ai_post=None, ai_veto=0)
    gecer, boyut, _ = gk.karar("ai_karar", o, meta_esik=0.5, noral_esik=None)
    assert gecer is True and boyut == 1.0


def test_132_y11_bozuk_terfi_kaydi_off_kipini_acmaz_ve_demote_kilitlenmez(monkeypatch, tmp_path):
    from nihai.signals import model_promotion as mp
    yol = tmp_path / "meta_activation.json"
    yol.write_text("{bozuk", encoding="utf-8")
    monkeypatch.setattr(mp, "PATH", yol)
    monkeypatch.setattr(mp, "_stamp", None)
    monkeypatch.setattr(mp, "_cached", None)
    assert mp.live_policy("off", "1m", "x") == ("off", None)                      # eskiden ("shadow", None)
    assert mp.live_policy("enforce", "1m", "x") == ("shadow", None)
    out = mp.demote()                                                             # eskiden JSONDecodeError
    assert out["success"] is True and not yol.exists()
    assert list(tmp_path.glob("meta_activation.bozuk-*.json"))


def test_132_y12_parite_olcumsuz_gecemez():
    from nihai.execution import gate
    assert gate.evaluate_parity({}, {}).passed is False                           # eskiden True (fail-open)
    assert gate.evaluate_parity({"expectancy": None, "win_rate": 0.5}, {"expectancy": 1.0, "win_rate": 0.5}).passed \
        is False                                                                  # eskiden TypeError


# =========================================================================== M1 / M3 / M13 / M15
def test_132_m1_nan_risk_girdisi_tavani_gecemez():
    from nihai.risk.risk_manager import PortfolioState, RiskManager
    rm = RiskManager(PortfolioState(100_000.0, 100_000.0, 100_000.0))
    assert rm.portfolio_caps_breach(100.0, "TECH", new_signed_notional=float("nan"))[0] is True
    assert rm.portfolio_caps_breach(float("nan"), "TECH", new_signed_notional=1000.0)[0] is True
    assert rm.portfolio_caps_breach(100.0, "TECH", new_signed_notional=1000.0) == (False, "OK")


def test_132_m3_on_egitim_sonrasi_autograd_grafigi_birakilir(monkeypatch):
    import torch

    from nihai.ai import neural
    asil = neural._SeqEncoderMixin.encode_masked

    def moe_gibi(self, *a, **k):                       # MoE basamağını taklit: denge kaybı CANLI autograd tensörü
        out = asil(self, *a, **k)
        self._maskeli_aux = (torch.tensor(1.0, requires_grad=True) * 2.0, None)
        return out
    monkeypatch.setattr(neural._SeqEncoderMixin, "encode_masked", moe_gibi)
    rng = np.random.default_rng(0)
    nc = neural.NeuralCapacity("quant_transformer", [f"f{i}" for i in range(6)], seed=1)
    nc.pretrain(rng.standard_normal((64, 6)), max_epochs=1, val_frac=0.0, batch_size=32)
    aux = getattr(nc._model, "_maskeli_aux", (None, None))
    assert all(t is None or not getattr(t, "requires_grad", False) for t in aux)     # eskiden son batch'in grafiği


def test_132_m13_sonlu_olmayan_fiyat_drift_uretmez():
    from nihai.execution.shadow_bridge import _chase_drift_bps
    for fiyat, canli in ((100.0, float("nan")), (100.0, float("inf")), (float("inf"), 100.0)):
        assert _chase_drift_bps(_sig(price=fiyat), canli) is None
    assert _chase_drift_bps(_sig(price=100.0), 100.5) == pytest.approx(50.0)


def test_132_m15_nan_pwin_en_guclu_satira_cikmaz(capsys):
    from nihai.execution import live_predict as lp
    satir = [{"symbol": s, "action": "LONG", "price": 100.0, "stop": 0.0, "target": 0.0, "rr": 2.0, "q": 5.0,
              "pwin": p, "why": ""} for s, p in (("LOW", 0.2), ("NAN", float("nan")), ("HIGH", 0.9))]
    lp._print_table(satir, "1m", "test")
    assert "en güçlü: HIGH" in capsys.readouterr().out                            # eskiden "LOW P(win)=20%"


def test_132_m15_tek_sembol_hatasi_monitoru_dusurmez(monkeypatch):
    from nihai.execution import live_predict as lp

    def patlar(*_a):
        raise RuntimeError("bozuk")
    monkeypatch.setattr(lp, "_row", patlar)
    r = lp._guvenli_satir("AAPL", None, None, "1m")
    assert r["action"] == "NODATA" and "bozuk" in r["why"]
