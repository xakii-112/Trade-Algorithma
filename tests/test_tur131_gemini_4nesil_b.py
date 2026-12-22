"""Tur-131 (B) — Gemini 4. nesil denetiminin KIRMIZI TAKIM ajanı (güvenlik / C çekirdeği / quant; BULGU-131-B1..B20).

B5 (MainHub/hub_server.py) AÇIK/tasarım: o kopya Tur-106'dan beri üretimde değil ve sync kapsamı dışında BİLEREK.
Ağ yok; yan etkili dosyalar tmp_path altında.
"""
from __future__ import annotations

import inspect
import json
import math
import pickle
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from nihai.risk.risk_manager import PortfolioState, VirtualPosition


# =========================================================================== web (B1, B2, B10)
def test_131_b1_hisse_strike_nan_400():
    from fastapi.testclient import TestClient

    import nihai.web.web_dashboard as wd
    govde = ('{"symbol":"AAPL","asset_type":"stock","side":"LONG","quantity":1,"price":100.0,"stop":95.0,'
             '"target":110.0,"strike":NaN}')
    r = TestClient(wd.app).post("/api/open-position", content=govde, headers={"Content-Type": "application/json"})
    assert r.status_code in (400, 422)                                          # eskiden state.json'a yazılıyordu


def test_131_b2_fundamentals_fetch_kimlik_ister():
    import nihai.web.web_dashboard as wd
    assert wd._GET_YAN_ETKI.get("/api/quant/fundamentals") == ("fetch", False)


def test_131_b10_option_type_bosluklari_temizlenir():
    from datetime import date

    import nihai.web.web_dashboard as wd
    b = VirtualPosition("AAA", "option", "LONG", 1, 2.0, date(2026, 6, 1), option_type="c", strike=105.0,
                        expiry="2026-07-17")
    pf = PortfolioState(1e5, 1e5, 1e5, open_positions=[b])
    assert wd._poz_eslesenler(pf, "AAA", "option", None, None, " C ") == [b]   # eskiden 404
    assert inspect.getsource(wd).count("req.option_type.strip().lower()") >= 3


# =========================================================================== atomic_io / audit_chain (B3, B4)
def _tail_eski(path: Path, n: int) -> list[str]:
    """Tur-130 sürümünün birebir kopyası (O(N²) geri dönüşlü) — fark testi başvurusu."""
    from nihai import atomic_io as A
    if n <= 0:
        return []
    chunks: list[bytes] = []
    with path.open("rb") as f:
        f.seek(0, 2)
        pos, newlines, step_size = f.tell(), 0, A._TAIL_CHUNK_MIN
        while pos > 0:
            step = min(step_size, pos)
            pos -= step
            f.seek(pos)
            chunk = f.read(step)
            newlines += chunk.count(b"\n")
            chunks.append(chunk)
            step_size = min(step_size * 2, A._TAIL_CHUNK_MAX)
            if newlines > n:
                dolu = sum(1 for p in b"".join(reversed(chunks)).split(b"\n") if p.strip())
                if dolu > n:
                    break
    data = b"".join(reversed(chunks))
    return [p.decode("utf-8", "replace") for p in data.split(b"\n") if p.strip()][-n:]


def test_131_b3_tail_lines_eskisiyle_ayni_ve_dogrusal(tmp_path):
    from nihai.atomic_io import tail_lines
    rng = random.Random(7)
    p = tmp_path / "x.log"
    alfabe = [b"a", b"b", b" ", b"\t", b"\r", b"\n", b"\n", b"\n", b"\x0b", b"\x0c", b"\xc3\xbc"]
    for _ in range(150):
        L = rng.choice([0, 1, 5, 50, 500, 20_000, 70_000])
        p.write_bytes(b"".join(rng.choice(alfabe) for _ in range(L)))
        for n in (1, 3, 40):
            assert tail_lines(p, n) == _tail_eski(p, n)
    p.write_bytes(b"first_line\n" + b"\n" * (20 * 1024 * 1024))                 # 20 MB boş kuyruk
    t0 = time.perf_counter()
    assert tail_lines(p, 1) == ["first_line"]
    assert time.perf_counter() - t0 < 8.0                                       # eskiden 16,4 sn (ölçüm 1,3 sn)


def test_131_b4_ntp_sifir_alinma_damgasi_gecersiz():
    import struct

    from nihai import audit_chain as ac
    paket = bytearray(48)
    paket[0], paket[1] = 0x24, 2                                                # LI 0, kip 4 (sunucu), stratum 2
    paket[40:44] = struct.pack("!I", 3_900_000_000)                             # gönderme damgası dolu, ALINMA 0
    sock = MagicMock()

    def yanit():
        gonderilen = sock.sendto.call_args[0][0]
        paket[24:32] = gonderilen[40:48]                                        # orijin yankısı tutar
        return bytes(paket), ("1.2.3.4", 123)
    sock.recvfrom.side_effect = lambda _n: yanit()
    with patch("socket.socket", return_value=sock):
        r = ac.clock_drift()
    assert r["measured"] is False                                               # eskiden −2e12 ms sahte kayma


# =========================================================================== quant / C çekirdeği (B6, B8, B13, B14, B15)
def test_131_b6_carr_madan_alfa_tavani_ve_arbitraj_bandi():
    from nihai.ai import advanced_math as am
    hp = {"kappa": 2.0, "theta": 0.04, "sigma": 0.01, "rho": -0.5, "v0": 0.04}
    assert am.carr_madan_fft_price(100.0, [100.0], 0.05, 1.0, hp, alpha=15.0) is None   # eskiden hata 32–90
    # Derin ITM büyütme hatası (eskiden 50,66 ↔ alt sınır 99,995) KIRPILMAZ, ölçülemedi sayılır (Gemini itirazı).
    assert am.carr_madan_fft_price(100.0, [1e-3, 100.0, 400.0], 0.05, 1.0, hp, alpha=1.5) is None
    K = np.array([60.0, 100.0, 140.0, 250.0])
    p = am.carr_madan_fft_price(100.0, K, 0.05, 1.0, hp, alpha=1.5)
    assert p is not None
    alt = np.maximum(100.0 - K * math.exp(-0.05), 0.0)
    assert np.all(p >= alt) and np.all(p <= 100.0) and np.all(np.diff(p) <= 0)
    assert am._CM_BANT_TOL == 5e-3


def test_131_b8_egarch_inf_nan_olur_ve_c_py_paritesi():
    from nihai import native
    from nihai.ai import quant_math as qm
    r = np.array([0.1, -0.2, 0.3, -0.1])
    yol = qm._egarch_logs2_path_py(float("inf"), 0.1, -0.05, 0.9, r, 0.0)
    assert yol[0] == 0.0 and np.isnan(yol[1:]).all()                            # eskiden [0, 50, 50, 50]
    assert qm._egarch_neg_loglik(np.array([np.inf, 0.1, -0.05, 0.9]), r, 0.0) >= 1e9   # ceza, sahte 78,68 değil
    if not native.durum().get("etkin"):
        pytest.skip("yerel çekirdek derlenmemiş (python -m tools.build_native)")
    rng = np.random.default_rng(1)
    for _ in range(60):
        rr, prm = rng.normal(0, 1, 50), rng.normal(0, 0.5, 4)
        a = native.egarch_yol(rr, *prm, 0.0, qm._EABS_Z)
        b = qm._egarch_logs2_path_py(*prm, rr, 0.0)
        assert a is not None and np.array_equal(a, b, equal_nan=True)
    a = native.egarch_yol(r, float("inf"), 0.1, -0.05, 0.9, 0.0, qm._EABS_Z)
    assert np.array_equal(a, yol, equal_nan=True)


def test_131_b8_python_yedegi_cokme_paritesi():
    from nihai import native
    from nihai.ai import advanced_math as am
    from nihai.ai import quant_math as qm
    prm = np.array([0, 0, 0.05, 0.08, 0.9])
    assert qm._garch_m_neg_loglik_py(prm, np.array([0.01, -0.02, 0.015]), -1.0) == 1e18   # eskiden ValueError
    a = am._hawkes_a_py(np.array([0.0, 1000.0, 0.5]), -1.0)                    # eskiden OverflowError
    assert math.isinf(a[1])
    e2, th2 = np.array([[0.1, -0.2, 0.05]]), np.array([[0.1, 0.1, 0.8]])
    assert native.garch_nll_grad_py("garch", e2, th2, 1.0) is not None          # 2B girdi düzleştirilir
    nan3 = np.array([np.nan] * 3)
    assert native.garch_nll_grad("garch", np.array([0.5]), nan3, 1.0) is None
    assert native.garch_nll_grad_py("garch", np.array([0.5]), nan3, 1.0) is None
    assert native.garch_suz("garch", np.array([]), nan3, 1.0) is None
    assert native.garch_suz_py("garch", np.array([]), nan3, 1.0) is None


def test_131_b13_z2_isigi_yalniz_kalibre_t_ve_mcs_kismi_nan():
    from nihai.ai.risk_geritest import acerbi_szekely_z2, model_guven_kumesi
    rng = np.random.default_rng(5)
    r = rng.standard_t(4, 2000) * 0.01
    var, es = np.full(2000, 0.025), np.full(2000, 0.035)
    assert acerbi_szekely_z2(r, var, es, n_son=0) is None                       # eskiden 1 günlük sahte z2 = 1,0
    assert acerbi_szekely_z2(r, var, es, n_son=2000)["bolge"] is None           # T = 250 eşikleri 2.000 güne DEĞİL
    assert acerbi_szekely_z2(r, var, es, n_son=250)["bolge"] is not None
    L = rng.normal(1.0, 0.2, (500, 3)) ** 2
    L[:350, 1] = np.nan                                                         # m2: %70 NaN
    m = model_guven_kumesi(L, ["m1", "m2", "m3"], b=200)
    assert m is not None and "m2" in m["dusen"] and m["n"] == 500               # eskiden ortak örneklem 150 → None
    assert model_guven_kumesi(L, ["m1", "m2", "m3"], b=0) is None


def test_131_b14_hawkes_olcek_esdegiskenligi():
    from nihai.ai.advanced_math import hawkes_fit
    rng = np.random.default_rng(0)
    t, olaylar = 0.0, []
    while t < 2000.0:                                                           # kümelenmiş akış (Ogata inceltmesi)
        t += rng.exponential(1.0)
        olaylar.append(t)
        for _ in range(rng.poisson(0.8)):
            olaylar.append(t + rng.exponential(0.5))
    tt = np.sort(np.array([x for x in olaylar if x < 2000.0]))
    taban = hawkes_fit(tt, 2000.0)
    assert taban is not None and taban["branching"] > 0.3
    for c in (1e-6, 1e9):
        s = hawkes_fit(tt * c, 2000.0 * c)
        assert s is not None and s["branching"] == pytest.approx(taban["branching"], rel=1e-3)
        assert s["mu"] == pytest.approx(taban["mu"] / c, rel=1e-3)


def test_131_b15_hawkes_blogu_karisik_ofset_kabul():
    from nihai.web import api_quant as aq
    kaynak = inspect.getsource(aq._hawkes_blok)
    assert "to_datetime(tarihler, utc=True)" in kaynak
    karisik = ["2026-03-06T10:00:00-05:00", "2026-03-09T10:00:00-04:00"]       # DST'yi kesen ISO damgalar
    idx = pd.DatetimeIndex(pd.to_datetime(karisik, utc=True)).tz_convert("America/New_York")
    assert [x.hour for x in idx] == [10, 10]


# =========================================================================== veri / hafıza (B9, B11, B12, B16..B19)
def test_131_b9_kapasite_modeli_govde_turu_ve_sonsuz_tohum(tmp_path):
    from sklearn.linear_model import LogisticRegression

    from nihai.ai.models import CapacityModel
    b = tmp_path / "m"
    (tmp_path / "m.json").write_text(json.dumps({"tier": "logistic", "n_features": 3, "seed": 42}))
    (tmp_path / "m.pkl").write_bytes(pickle.dumps(123))
    assert CapacityModel.load(b) is None                                        # eskiden is_fitted=True + AttributeError
    m = LogisticRegression().fit(np.random.default_rng(0).random((20, 3)), np.r_[np.zeros(10), np.ones(10)])
    (tmp_path / "m.pkl").write_bytes(pickle.dumps(m))
    (tmp_path / "m.json").write_text('{"tier":"logistic","n_features":3,"seed":Infinity}')
    yuk = CapacityModel.load(b)
    assert yuk is not None and yuk.seed == 42                                   # eskiden OverflowError


def test_131_b11_episode_resolver_kolon_ve_nat():
    from nihai.ai import episode_resolver as er
    idx = er._bars_index(pd.DataFrame({"date": ["2026-06-08", "2026-06-09"], "close": [100.0, 101.0]}))
    assert isinstance(idx, pd.DatetimeIndex) and len(idx) == 2                  # eskiden HER ZAMAN None
    df = pd.DataFrame({"close": [100, 101, 102, 103, 104]},
                      index=pd.DatetimeIndex(["2026-06-08", pd.NaT, "2026-06-10", "2026-06-11", "2026-06-12"]))
    assert er._forward_return(df, datetime(2026, 6, 10, 21, 0, tzinfo=UTC), 1) is not None   # eskiden TypeError


def _seri(idx, **kw):
    n = len(idx)
    d = {"open": np.linspace(100, 101, n), "high": np.linspace(101, 102, n), "low": np.linspace(99, 100, n),
         "close": np.linspace(100, 101, n), "volume": np.full(n, 1000.0)}
    d.update(kw)
    return pd.DataFrame(d, index=idx)


def test_131_b12_veri_sagligi_gun_bosluklari_sira_ve_ohl():
    from nihai.ai.data_health import health_check
    g1 = pd.date_range("2026-01-05 14:30", periods=7, freq="h")
    g2 = pd.date_range("2026-02-20 14:30", periods=7, freq="h")
    r = health_check(_seri(g1.append(g2)))
    assert r["score"] < 100                                                     # 32 seans eksik seri eskiden 100
    assert health_check(_seri(pd.date_range("2026-01-01", periods=20, freq="D")[::-1]))["quarantine"]
    kotu = _seri(pd.date_range("2026-01-01", periods=20, freq="B"), open=np.full(20, -10.0),
                 high=np.full(20, 50.0), low=np.full(20, 200.0))
    assert health_check(kotu)["quarantine"]                                     # eskiden 85 puan, karantinasız
    assert health_check(_seri(g1))["quarantine"] is False


def test_131_b16_hub_aralik_tam_eslesme():
    from nihai.data import hub_server as hs
    for kotu in ("1h\n", "0m", "0d", "1hx", "1234m"):
        assert hs._ARALIK.fullmatch(kotu) is None, repr(kotu)
    for iyi in ("1m", "15m", "1h", "1d", "1wk", "1mo", "5min"):
        assert hs._ARALIK.fullmatch(iyi) is not None, iyi


def test_131_b17_epizot_hafizasi(tmp_path, monkeypatch):
    from nihai.ai import episodic as ep
    monkeypatch.setattr(ep, "EPISODES_FILE", tmp_path / "e.jsonl")
    for i in range(3):
        ep.append_episode("karar", "AAPL", {"x": float(i)})
    assert ep.recent_episodes(limit=0) == []                                    # eskiden TÜM liste
    assert len(ep.recent_episodes(limit=2)) == 2
    assert ep.resolve_episode("yok-boyle-bir-id", {"hit": 1}) is False
    kaynak = inspect.getsource(ep.resolve_episode)
    assert kaynak.index("with _LOCK") < kaynak.index("_iter_raw()")             # varlık denetimi kilit İÇİNDE
    trim = inspect.getsource(ep._maybe_trim)
    assert "< 0.0" in trim and "continue" in trim                               # bozuk satır yuvayı doldurmaz


def test_131_b18_semantik_hatirlama_sonsuz_sorgu(tmp_path, monkeypatch):
    from nihai.ai import consolidate as co
    dosya = tmp_path / "s.jsonl"
    dosya.write_text("\n".join(json.dumps({"id": ad, "feature_centroid": {"x": x, "y": x}})
                               for ad, x in (("A", 0.0), ("B", 10.0))) + "\n", encoding="utf-8")
    monkeypatch.setattr(co, "SEMANTIC_MEMORY_FILE", dosya)
    sonuc = co.semantic_recall({"x": 9.5, "y": float("inf")}, k=2)
    assert sonuc and sonuc[0]["id"] == "B"                                      # eskiden dosya sırası (A)


def test_131_b19_deadman_eksik_gunluk_kanit_saglikli_degil(monkeypatch, tmp_path):
    from nihai.notifier import deadman as DM
    monkeypatch.setattr(DM, "_market_open", lambda: True)
    monkeypatch.setattr(DM, "_seans_acilisindan_dk", lambda: None)
    monkeypatch.setattr(DM, "_proje_kapali", lambda _l: False)
    for _ad, fn, _lim in DM._WATCHED:
        (tmp_path / fn).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / fn).write_text("x", encoding="utf-8")                       # canlı kanıt TAZE
    res = DM.check(data_dir=tmp_path)
    assert res["verdict"] == "EKSIK_KANIT" and res["stale"] == []               # eskiden SAGLIKLI → dış ping
    for _ad, fn, _lim in DM._DAILY:
        (tmp_path / fn).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / fn).write_text("x", encoding="utf-8")
    assert DM.check(data_dir=tmp_path)["verdict"] == "SAGLIKLI"


# =========================================================================== explain (B7) / shadow_promote (B20)
def test_131_b7_ic_ice_sarmalayici_cozulur():
    from nihai.ai import explain as ex
    from nihai.ai.neural import TORCH_AVAILABLE, NeuralCapacity
    if not TORCH_AVAILABLE:
        pytest.skip("torch yok")
    import torch
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4))
    y = (X[:, 0] > 0).astype(float)
    nc = NeuralCapacity("deep_mlp", ["f0", "f1", "f2", "f3"], seed=42).fit(X, y, max_epochs=1, val_frac=0.15)

    class Kapasite:                                                             # CapacityModel("deep_mlp") düzeni
        def __init__(self, ic):
            self._model = ic
    sar = Kapasite(nc)
    assert isinstance(ex._resolve_torch_model(sar), torch.nn.Module)           # eskiden NeuralCapacity (None yolu)
    assert ex.integrated_gradients(sar, X[0]) is not None
    assert ex.integrated_gradients(sar, X[0], baseline=["a", "b", "c", "d"]) is None   # eskiden ValueError


def test_131_b20_shadow_promote_tek_tarafli_bolme():
    from research.shadow_promote import _cluster_t, _sim_one
    vals = np.array([0.1, -0.2, 0.3, 0.05, -0.1, 0.2])
    gr = ["a", "a", "b", "b", "c", "c"]
    assert _cluster_t(vals, np.ones(6, dtype=bool), gr) == (0.0, 1.0)           # eskiden sahte t = 527
    out = _sim_one(np.arange(6.0), vals, gr, -1.0, True, min_side=0)
    assert out["t"] is None and out["p"] is None


# =========================================================================== Gemini ikinci incelemesi (agy-fb5649f5)
class _Saglayici:
    def __init__(self, df, q):
        self._df, self._q = df, q

    def get_bars(self, sym, interval, lookback_bars=200):
        return self._df

    def get_quote(self, sym):
        return self._q

    def get_option_chain(self, sym, *a, **k):
        return None

    def is_quote_healthy(self, q):
        return (True, "")


class _Durum:
    kill_switch_active = False

    def cooldown_active(self, sym, now):
        return False

    def wash_sale_check(self, sym, now, asset_type=""):
        return (False, "")

    def good_faith_warning(self, notional):
        return (False, "")

    def set_cooldown(self, sym, now):
        pass


def _m4_tara(monkeypatch, impact: float):
    """Tur-89 `_kur` düzeni: LONG 100 / stop 99,5 / hedef 101; dar ÖLÇÜLMÜŞ makas; adet = ADV = 10, σ = ATR/fiyat 0,02."""
    from types import SimpleNamespace

    import nihai.execution.main as main
    from nihai.risk.position_manager import SlippageModel
    from nihai.signals.strategy import Signal, SignalAction
    kayit = SimpleNamespace(bloklar=[], acilan=[])
    monkeypatch.setattr(main, "now_et_naive", lambda: datetime(2024, 1, 2, 15, 0))
    monkeypatch.setattr(main, "get_sector", lambda s: "Technology")
    monkeypatch.setattr(main, "can_enter_new_position", lambda: (True, "ok"))
    monkeypatch.setattr(main, "event_guard", lambda s: (False, ""))
    monkeypatch.setattr(main, "corporate_action_guard", lambda s: (False, ""))
    monkeypatch.setattr(main, "halt_or_luld_guard", lambda df: (False, ""))
    monkeypatch.setattr(main, "log_block", lambda code, msg="": kayit.bloklar.append(code))
    monkeypatch.setattr(main, "log_signal", lambda *a, **k: None)
    monkeypatch.setattr(main, "log_decision", lambda *a, **k: None)
    monkeypatch.setattr(main, "LIVE_ENTRY_ANCHOR", False)
    monkeypatch.setattr(main, "OPTION_MODE", "stock")
    monkeypatch.setattr(main.shadow_bridge, "evaluate", lambda *a, **k: None)
    monkeypatch.setattr(main.ai_advisor, "advise", lambda *a, **k: None)
    monkeypatch.setattr(main, "telegram_bot", SimpleNamespace(notify_signal=lambda *a, **k: None,
                                                               notify_alert=lambda *a, **k: None))
    sig = Signal(SignalAction.LONG, "AAPL", 100.0, 99.5, 101.0, reasons=["breakout"], quality_score=5.0, rr_ratio=2.0)
    monkeypatch.setattr(main, "generate_signal", lambda *a, **k: sig)
    main._alerted_bars.clear()
    risk = SimpleNamespace(size_stock=lambda **kw: SimpleNamespace(
        approved=True, reason="", sizing={"notional": 1000.0, "shares": 10, "risk_dollars": 5.0}),
        regime_label="—", regime_multiplier=1.0)
    pmgr = SimpleNamespace(slip=SlippageModel(impact_coef=impact),
                           open_from_signal=lambda s, sz, **k: kayit.acilan.append(s.symbol))
    breaker = SimpleNamespace(can_emit=lambda: (True, ""), record_emit=lambda: None)
    idx = pd.date_range("2024-01-02 09:30", periods=80, freq="h")
    c = np.full(80, 100.0)
    df = pd.DataFrame({"open": c, "high": c + 1.0, "low": c - 1.0, "close": c, "volume": np.full(80, 10.0)},
                      index=idx)
    q = SimpleNamespace(bid=99.99, ask=100.01, last=100.0, spread_measured=True)
    main.scan_symbol("AAPL", _Saglayici(df, q), risk, _Durum(), breaker, pmgr, None, None,
                     strategy_mode="event_breakout")
    return kayit


def test_131_m4_etkili_dolum_hedefi_asarsa_girilmez(monkeypatch):
    kayit = _m4_tara(monkeypatch, impact=0.5)            # etkili dolum ≈ 101,01 > hedef 101 (kapı 100,01 görüyordu)
    assert "FILL_SLIPPAGE" in kayit.bloklar and kayit.acilan == []


def test_131_m4_varsayilan_etki_kapali_bit_denk(monkeypatch):
    kayit = _m4_tara(monkeypatch, impact=0.0)
    assert kayit.bloklar == [] and kayit.acilan == ["AAPL"]


def test_131_g_net_rr_yon_ve_seviye_dogrulamasi(monkeypatch):
    from types import SimpleNamespace

    from nihai.config import CONFIG
    from nihai.risk.position_manager import SlippageModel, net_rr_red
    s = SlippageModel()
    assert s.net_rr(100.0, 101.0, 98.0, "WAIT") == 0.0                          # eskiden SHORT sayılıp 1,73
    assert s.net_rr(100.0, 99.0, 102.0, "long") == 0.0
    assert s.net_rr(100.0, 99.0, 99.5, "LONG") == 0.0                           # eskiden −0,55
    assert s.net_rr(100.0, 99.0, 102.0, "LONG") > 1.5
    monkeypatch.setitem(vars(CONFIG.strategy), "rr_cikis_kaymasi", True)
    red = net_rr_red(s, SimpleNamespace(action="LONG", stop=None, target=102.0), 100.0)
    assert red is not None and red.startswith("NET_RR")                         # eskiden TypeError


def test_131_g_hawkes_geri_olcek_sonlu():
    from nihai.ai.advanced_math import hawkes_fit
    for c in (1e-305, 1e300):
        r = hawkes_fit(np.array([1.0, 1.001, 1.002, 1.003, 5.0]) * c, 10.0 * c)
        assert r is None or all(math.isfinite(v) for v in r.values())


def test_131_g_son_bar_tek_duz_aile_kolu_engel_degil(tmp_path, monkeypatch):
    from research import ileri_quant_portfoy as IQ
    monkeypatch.setattr(IQ, "KOK", tmp_path)
    monkeypatch.setattr(IQ, "DEFTER", tmp_path / "defter.csv")
    monkeypatch.setattr(IQ, "DUZELTME", tmp_path / "duzeltmeler.jsonl")
    satirlar = [("2026-11-23", "q0", 0.0), ("2026-11-23", "tw_ewmac", 0.005), ("2026-11-23", "tw_donus", 0.0)]
    pd.DataFrame(satirlar, columns=["tarih", "kol", "getiri"]).to_csv(IQ.DEFTER, index=False)
    assert IQ.son_bar_duzelt() == [{"tarih": "2026-11-23", "kol": "q0", "getiri": 0.0}]   # eskiden [] (.all())
    IQ.son_bar_duzelt(uygula=True)
    kalan = pd.read_csv(IQ.DEFTER)
    assert sorted(kalan.kol) == ["tw_donus", "tw_ewmac"]
    assert "atomic_write_text(DEFTER" in inspect.getsource(IQ.son_bar_duzelt)


def test_131_g_yetim_cozum_satiri_yuva_doldurmaz(tmp_path, monkeypatch):
    from nihai.ai import episodic as ep
    monkeypatch.setattr(ep, "EPISODES_FILE", tmp_path / "e.jsonl")
    monkeypatch.setattr(ep, "KEEP_LINES", 10)                                   # hedef 9 satır
    monkeypatch.setattr(ep, "MAX_BYTES", 0)
    for i in range(5):
        e = ep.append_episode("karar", f"S{i}", {"x": float(i)})
        ep.resolve_episode(e.id, {"hit": 1})
    with ep.EPISODES_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"resolution_of": "yok-boyle", "ts": "2026-12-01T00:00:00+00:00",
                            "outcome": {"hit": 0}}) + "\n")
    with ep._LOCK:
        ep._maybe_trim()
    satirlar = ep.EPISODES_FILE.read_text(encoding="utf-8").splitlines()
    assert not any("yok-boyle" in s for s in satirlar)                         # eskiden 9. yuvayı alıyordu
    assert len(satirlar) == 8


def test_131_g_slash_sembol_tek_bolu_ve_cift_nokta_yok():
    from nihai.data.yol_guvenligi import guvenli_sembol
    assert guvenli_sembol("btc/usd", slash=True) == "BTC/USD"
    assert guvenli_sembol("BRK.B", slash=True) == "BRK.B"
    for kotu in ("A/../../X", "A/B/C", "A..B", "/X", "X/"):
        with pytest.raises(ValueError):
            guvenli_sembol(kotu, slash=True)
    with pytest.raises(ValueError):
        guvenli_sembol("A..B")
    assert guvenli_sembol("CON") == "CON" and guvenli_sembol("PRN") == "PRN"   # gerçek semboller, Win11'de normal dosya


def test_131_h6_numpy_skaler_nominal_cokmez():
    """Tam paket gerilemesi: opsiyon boyutlaması nominali numpy skaleri geçirir; yön işareti `np.bool_ - np.bool_` ile
    kurulunca `TypeError` atıyordu (`backtest_option_synth` çöktü). Sonuç Python float ile birebir aynı olmalı."""
    from datetime import date

    import numpy as np

    from nihai.risk.risk_manager import PortfolioState, RiskManager, VirtualPosition
    loser = VirtualPosition("AAA", "stock", "LONG", 1000, 100.0, date(2026, 6, 1), stop=95.0, last_mark=50.0,
                            sector="TECH")
    rm = RiskManager(PortfolioState(100_000., 100_000., 100_000., open_positions=[loser]))
    for v in (20_000.0, -20_000.0, 0.0, 1e9, -1e9):
        assert rm.portfolio_caps_breach(0.0, "FIN", new_signed_notional=np.float64(v)) == \
            rm.portfolio_caps_breach(0.0, "FIN", new_signed_notional=v)


def test_131_kripto_onkayit_motoru_h5_oncesi_rr(monkeypatch):
    """Ön-kayıt §4: BULGU-131-H5 kilitli geçmişte tek SOL-USD sinyalini değiştirdi → sınama motoru kilit anındaki RR
    kuralını kullanır (üretim düzeltmesi geri alınmadı). Kopya negatif hedefte eski RR'ı verir, olağan girdide
    üretimle BİREBİR; bağlam yalnız `_algoritma_kos` çağrısı süresince geçerlidir."""
    import numpy as np
    import pandas as pd

    from nihai.signals import strategy as S
    from research import coklu_piyasa as K
    from research import ileri_kripto_yaris as m
    L, Sh = S.SignalAction.LONG, S.SignalAction.SHORT
    assert S.compute_rr(2595.93545716048, 4050.618987897965, -313.4316043144904, Sh) == 0.0
    assert m._compute_rr_h5_oncesi(2595.93545716048, 4050.618987897965, -313.4316043144904, Sh) == pytest.approx(2.0)
    rng = np.random.default_rng(131)
    for _ in range(300):
        e = float(rng.uniform(5, 500))
        for a in (L, Sh):
            s, t = (e * float(rng.uniform(0.8, 1.2)), e * float(rng.uniform(0.8, 1.4)))
            assert m._compute_rr_h5_oncesi(e, s, t, a) == S.compute_rr(e, s, t, a)
    assert m._compute_rr_h5_oncesi(100.0, float("nan"), 120.0, L) == 0.0
    gorulen = []
    idx = pd.date_range("2018-01-01", periods=400, freq="D")
    monkeypatch.setattr(K, "hazirla", lambda c: pd.DataFrame({"close": np.linspace(100, 200, 400)}, index=idx))

    def kos(c, df, t0, mod):
        gorulen.append(S.compute_rr is m._compute_rr_h5_oncesi)
        return {"r": np.zeros(len(df) - t0), "tarih": df.index[t0:]}
    monkeypatch.setattr(K, "_algoritma_kos", kos)
    m.getiriler(pd.Timestamp("2019-02-01"))
    assert gorulen == [True] * len(m.COINLER)
    assert S.compute_rr is not m._compute_rr_h5_oncesi            # bağlam sonrası üretim kuralı geri
