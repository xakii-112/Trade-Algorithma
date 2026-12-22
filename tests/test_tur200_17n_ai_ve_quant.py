"""Tur-200 (17. Nesil) AI, opsiyon matematiği, orderflow, kalibrasyon, reasoner ve quant kilit testleri.

Tüm testler yalıtılmış `tmp_path` üzerinde çalışır, ağ çağrısı yapmaz ve girintiye duyarlı
çok satırlı kaynak-metin araması içermez (K1 kuralı).
"""
from __future__ import annotations

import csv
import gzip
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


# --------------------------------------------------------------------------- 17K-1: neural_shadow
def test_17k1_neural_shadow_ood_ham_sonluluk_ve_selfcheck_izolasyonu(monkeypatch, tmp_path: Path):
    from nihai.execution import neural_shadow as ns

    sh = ns._NeuralShadow.__new__(ns._NeuralShadow)
    sh._features = ["rsi14", "is_long"]
    sh._max_z = 5.0
    sh._max_z_mode = "fixed"
    sh._mu = np.array([50.0, 0.5])
    sh._sigma = np.array([10.0, 0.5])
    sh._passes = 1
    sh._batched = False
    sh.tier = "deep_mlp"
    sh.device = "cpu"
    sh.n_members = 1
    sh.card_hash = "abc"
    sh.reason = ""
    sh.train_interval = "1h"
    sh.train_pos_rate = 0.5
    sh.train_zmax_q99 = None
    sh.govde = None
    sh.n_ok = 7
    sh.n_ood = 3
    sh.n_saturated = 2
    sh.max_z_seen = 1.25

    class _DummyModel:
        def predict_with_uncertainty(self, x, T=1, **kw):
            return np.array([0.62]), np.array([0.05])

    sh._model = _DummyModel()

    # Ham NaN / ±inf / bool / taşan int OOD kapısını bypass edemez
    for kotu in (float("nan"), float("inf"), float("-inf"), True, False, 10**400):
        res = sh.pwin({"rsi14": kotu}, "LONG")
        assert res is None, f"{kotu!r} OOD reddedilmeliydi"
    assert sh.n_ood == 3 + 6
    assert not math.isfinite(sh.max_z_seen)

    # sayac_guncelle=False iken canlı sayaçlara dokunulmaz, yerel sayac_out güncellenir
    sh.n_ok, sh.n_ood, sh.n_saturated, sh.max_z_seen = 7, 3, 2, 1.25
    yerel: dict[str, float] = {}
    assert sh.pwin({"rsi14": float("nan")}, "LONG", sayac_guncelle=False, sayac_out=yerel) is None
    assert (sh.n_ok, sh.n_ood, sh.n_saturated, sh.max_z_seen) == (7, 3, 2, 1.25)
    assert yerel["n_ood"] == 1.0 and not math.isfinite(yerel["max_z_seen"])

    # selfcheck canlı sayaçları bozmaz ve yerel sonucu raporlar
    import nihai.config as cfg

    pred_csv = tmp_path / "live_features_log.csv"
    with pred_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ns.FEATURE_NAMES))
        w.writeheader()
        w.writerow({k: "50.0" if k == "rsi14" else "0.0" for k in ns.FEATURE_NAMES})
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ns, "get_shadow", lambda: sh)
    out = ns.selfcheck(sample=5)
    assert out["ok"] is True
    assert (sh.n_ok, sh.n_ood, sh.n_saturated, sh.max_z_seen) == (7, 3, 2, 1.25)
    assert out["ood_susturulan"] == 0
    assert out["doygun_susturulan"] == 0


def test_17k1_neural_shadow_load_gecersiz_train_zmax_q99_reddi(monkeypatch, tmp_path: Path):
    from nihai.ai import neural
    from nihai.execution import neural_shadow as ns

    for kotu_zq in (float("inf"), float("-inf"), float("nan"), -1.0, 0.0, True):
        class _FakeModel:
            feature_names = list(ns.FEATURE_NAMES)
            tier = "deep_mlp"
            n_members = 1
            train_zmax_q99 = kotu_zq
            _feat_mu = np.zeros(len(ns.FEATURE_NAMES))
            _feat_sigma = np.ones(len(ns.FEATURE_NAMES))

        monkeypatch.setenv("NEURAL_SHADOW", "on")
        monkeypatch.setenv("NEURAL_SHADOW_MAX_Z", "auto")
        monkeypatch.setattr(neural, "TORCH_AVAILABLE", True)
        monkeypatch.setattr(neural, "load_any", lambda base: _FakeModel())
        monkeypatch.setattr(
            ns._NeuralShadow,
            "_pick",
            lambda self: (tmp_path / "dummy", {"hash": "0" * 64, "data": {}}),
        )
        sh = ns._NeuralShadow()
        assert sh.train_zmax_q99 is None
        assert math.isfinite(sh._max_z) and sh._max_z == 6.0


# --------------------------------------------------------------------------- 17K-2: orderflow
def test_17k2_orderflow_nan_bool_oom_ve_gex_flip():
    from nihai.data import orderflow as of

    # tick_kurali NaN ile çökmez ve 0 üretir
    tk = of.tick_kurali([100.0, float("nan"), 101.0, 100.5])
    assert tk.shape == (4,)

    # fiyat_adimi bool / NaN / inf → güvenli fallback
    assert of.fiyat_adimi(True, 10.0) == 0.01
    assert of.fiyat_adimi(float("nan"), float("inf"), en_kucuk=0.05) == 0.05

    # footprint NaN/bool/aşırı aralık OOM koruması
    bos = {"bars": [], "profil": None}
    assert of.footprint([1], [float("nan")], [1.0], [1], bar_ms=60000, adim=0.1) == bos
    assert of.footprint([1, 2], [1.0, 1e9], [1.0, 1.0], [1, -1], bar_ms=60000, adim=0.01)["profil"] is None
    assert of.footprint([1], [100.0], [1.0], [1], bar_ms=60000, adim=True) == bos
    assert of.footprint([1], [100.0], [1.0], [1], bar_ms=True, adim=0.1) == bos

    # baloncuklar uyumsuz uzunluk ve NaN eler
    assert of.baloncuklar([1, 2], [100.0], [1.0], [1]) == {"items": [], "esik": None, "n_emir": 0}
    b = of.baloncuklar([1, 2], [float("nan"), 100.0], [1.0, 5.0], [1, 1])
    assert b["n_emir"] == 1

    # isi_haritasi bool / aşırı satır OOM / 1e20 ölçek koruması
    g = [(10, np.array([100.0, float("nan"), 1e20]), np.array([2.0, 1.0, 3.0]), 99.0, 101.0)]
    assert of.isi_haritasi(g, 0, 20, 99.0, 101.0, adim=True) is None
    assert of.isi_haritasi(g, 0, 20, 0.0, 1e6, adim=0.01) is None
    hm = of.isi_haritasi(g, 0, 20, 99.0, 101.0, adim=0.5)
    assert hm is not None and np.all(np.isfinite(hm["degerler"]))

    # gex_flip dev değerlerde (±1e308) taşmadan sonlu kök verir
    kok = of.gex_flip([100.0, 110.0], [-1e308, 1e308], spot=104.0)
    assert kok is not None and abs(kok - 105.0) < 1e-9


# --------------------------------------------------------------------------- 17Y-1: options_math
def test_17y1_options_math_svi_bool_ve_korelasyon_olcek():
    from nihai.ai import options_math as om

    assert om._as_float(True) is None
    assert om._as_float(False) is None
    assert om._as_float(10**400) is None
    assert om._is_call(123) is None

    # Aşırı küçük ağırlıklar ve <5 benzersiz k reddi
    k_small = np.linspace(-0.2, 0.2, 7)
    w_true = om.svi_total_variance(k_small, {"a": 0.01, "b": 0.08, "rho": -0.70, "m": 0.02, "sigma": 0.12})
    assert w_true is not None and np.all(np.isfinite(w_true))
    assert om.svi_fit(k_small, w_true, weights=np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])) is None
    fit = om.svi_fit(k_small, w_true, weights=np.full(k_small.size, 1e-12))
    assert fit is not None and math.isfinite(fit["rmse"]) and fit["rmse"] < 1e-3

    # implied_correlation_series 1e200 ölçeğinde taşmaz
    idx = np.array([0.20 * 1e200])
    comp = np.array([[0.25 * 1e200, 0.25 * 1e200]])
    w = np.array([[0.5, 0.5]])
    ic = om.implied_correlation_series(idx, comp, w)
    assert ic is not None and bool(ic["olculdu"][0]) and math.isfinite(float(ic["rho_imp"][0]))


# --------------------------------------------------------------------------- 17Y-2: api_opsiyon._yuzey
def test_17y2_api_opsiyon_yuzey_lee_kanat_ve_negatif_w(monkeypatch):
    from nihai.ai import options_math as om
    from nihai.web import api_opsiyon as ao

    kotu_fit = {"a": -0.05, "b": 2.0, "rho": 0.5, "m": 0.0, "sigma": 0.05, "rmse": 0.001}
    monkeypatch.setattr(om, "svi_fit", lambda *a, **kw: dict(kotu_fit))
    monkeypatch.setattr(om, "svi_durrleman_g", lambda k, p: np.ones_like(k))
    monkeypatch.setattr(
        om,
        "svi_total_variance",
        lambda k, p: np.full_like(k, 0.01) if len(k) == 8 else np.full_like(k, -0.01),
    )
    monkeypatch.setattr(om, "svi_no_arbitrage", lambda p, rng: {"butterfly_free": False, "durrleman_min": -0.4})
    noktalar = [(100.0 + i * 2.0, 0.20, 1.0) for i in range(-4, 4)]
    yz = ao._yuzey(noktalar, F=100.0, T=0.25)
    assert yz is not None
    assert yz["kelebek_temiz"] is False
    assert yz["min_g"] == pytest.approx(-0.4)
    assert yz["egri_iv"] is not None and np.all(np.isnan(yz["egri_iv"]))


# --------------------------------------------------------------------------- 17Y-3: opsiyon_degerleme
def test_17y3_opsiyon_degerleme_bool_tasma_ve_capraz_kotasyon():
    from nihai.ai import opsiyon_degerleme as od

    assert od._f(True) is None
    assert od._f(False) is None
    assert od.crr_binom(100.0, 100.0, 0.5, 0.04, 0.0, 0.2, "c", False, steps=True) is None
    assert np.all(np.isnan(od.bsm_vec(np.array([100.0]), 100.0, 10.0, 5.0, 0.0, 0.2, "c")))
    assert od.mc_european(100.0, 100.0, 0.5, 0.04, 0.0, 0.2, "c", n_paths=True) is None
    assert od.mc_european(100.0, 100.0, 0.5, 0.04, 0.0, 0.2, "c", seed=-1) is None

    # Çapraz kotasyon (bid > ask) reddedilir
    assert od.degerlendir(
        s=100.0, k=100.0, t=0.25, r=0.04, q=0.0, kind="c", yon="al",
        bid=6.0, ask=5.0, tahminler={"IV": 0.20},
    ) is None
    # bool carpan veya adet reddedilir
    assert od.degerlendir(
        s=100.0, k=100.0, t=0.25, r=0.04, q=0.0, kind="c", yon="al",
        prim=5.0, tahminler={"IV": 0.20}, carpan=True,
    ) is None


# --------------------------------------------------------------------------- 17Y-8: learning
def test_17y8_learning_bool_inf_kumeler_ve_tek_esik_izotonik(monkeypatch):
    from nihai.ai import learning

    monkeypatch.setenv("AI_DECAY_HALF_LIFE_DAYS", "inf")
    assert math.isfinite(learning._resolve_half_life_days())
    assert learning._f(True) is None
    assert learning._f(False) is None
    assert learning.brier_score([(0.5, True), (0.5, False)]) is None
    assert learning.brier_skill_score([(0.5, True), (0.5, False)]) is None

    # kumeler uzunluğu süzmeden ÖNCE çift sayısıyla eşleşmeli
    with pytest.raises(ValueError):
        learning.paired_brier_t(
            [(0.2, 0), (0.8, 1), (float("nan"), 1)],
            [(0.3, 0), (0.7, 1), (0.4, 1)],
            kumeler=["a", "b"],
        )

    # Tek-eşikli izotonik kalibratör çökmeden tek değeri döndürür
    cal = {"method": "isotonic", "x_thresholds": [0.5], "y_thresholds": [0.73]}
    assert learning.apply_calibration(0.2, cal) == pytest.approx(0.73)
    assert learning.apply_calibration(0.9, cal) == pytest.approx(0.73)


# --------------------------------------------------------------------------- 17Y-10: indicators & meta_features
def test_17y10_indicators_ve_meta_features_sonluluk():
    from nihai.signals import indicators as ind
    from nihai.signals import meta_features as mf

    df_flat = pd.DataFrame({
        "open": [100.0] * 30,
        "high": [100.0] * 30,
        "low": [100.0] * 30,
        "close": [100.0] * 30,
        "volume": [0.0] * 30,
    })
    assert not np.any(np.isinf(ind.cmf(df_flat, 20).to_numpy()))
    assert not np.any(np.isinf(ind.roc(df_flat["close"], 5).to_numpy()))
    st, d = ind.supertrend(df_flat, 10, 3.0)
    assert np.isnan(st.iloc[-1]) and np.isnan(d.iloc[-1])
    pdi, mdi = ind.dmi(df_flat, 14)
    assert not np.any(np.isinf(pdi.to_numpy())) and not np.any(np.isinf(mdi.to_numpy()))
    a_up, a_dn = ind.aroon(df_flat, 0)
    assert bool(a_up.isna().all()) and bool(a_dn.isna().all())

    # meta_features streak NaN'ı 0.0 yapıp sahte -1 üretmez
    closes = [100.0] * 25 + [float("nan"), 102.0]
    df_nan = pd.DataFrame({
        "open": closes, "high": closes, "low": closes, "close": closes,
        "volume": [100.0] * 26 + [-5.0],
    })
    feats = mf.extract_features(df_nan, None)
    assert feats["rvol"] == 1.0
    assert feats["streak"] == 0.0

    # TradeRecorder sonlu olmayan realized_pnl kaydetmez
    rec = mf.TradeRecorder(symbol="TEST", period="1h")

    class _Pos:
        symbol = "TEST"
        entry_time = "2026-12-01"

    class _Ev:
        pos = _Pos()
        realized_pnl = float("nan")

    rec._pending[id(_Ev.pos)] = {"rsi": 50.0}
    rec.on_close(_Ev())
    assert rec.rows == []


# --------------------------------------------------------------------------- 17Y-11 & 17O-1: calibration_loop & adaptive_calibration
def test_17y11_ve_17o1_horizon_purging_ve_sinirlar(monkeypatch, tmp_path: Path):
    from nihai.ai import adaptive_calibration as ac
    from nihai.ai import calibration_loop as cl

    pred_csv = tmp_path / "predictions_log.csv"
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    cols = ["ts", "interval", "horizon_bars", "direction", "pwin", "pwin_side", "fwd_ret_pct", "resolved_at"]
    with pred_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i in range(40):
            ts = (t0 + timedelta(hours=i)).isoformat()
            w.writerow({
                "ts": ts,
                "interval": "1h",
                "horizon_bars": "10",
                "direction": "LONG",
                "pwin": "0.6" if i % 2 == 0 else "0.4",
                "pwin_side": "LONG",
                "fwd_ret_pct": "1.0" if i % 2 == 0 else "-1.0",
                "resolved_at": (t0 + timedelta(hours=i + 10)).isoformat(),
            })
    monkeypatch.setattr(cl, "PRED_LOG", pred_csv)
    rows4 = cl._load_pairs_with_horizon("pwin", 100)
    assert len(rows4) == 40
    assert rows4[0][3] == rows4[0][0] + timedelta(hours=10)
    assert len(cl._load_pairs("pwin", 100)[0]) == 3

    # min_eval=0 veya bool warmup reddedilir
    with pytest.raises(ValueError):
        ac.prequential_eval("pwin", warmup=10, refit_every=5, min_eval=0)
    with pytest.raises(ValueError):
        ac.prequential_eval("pwin", warmup=True, refit_every=5, min_eval=1)

    ev = cl.evaluate_source("pwin", min_n=0, tail_n=100)
    assert ev["durum"] != "OLCULDU" or ev["n_oos"] >= 1
    assert ac._round(True) is None and ac._round(float("inf")) is None
    # Tekrarlı skorlar venn_abers_predict'te reddedilir
    tab = {"scores": [0.3, 0.3, 0.7], "counts": [1, 1, 1], "positives": [0, 1, 1]}
    assert ac.venn_abers_predict(tab, [0.5]) == [None]


# --------------------------------------------------------------------------- 17Y-12: reasoner._rows_today
def test_17y12_reasoner_rows_today_et_ve_tz_aware(tmp_path: Path):
    from nihai.ai import reasoner

    p = tmp_path / "preds.csv"
    esik_dt = datetime.now().astimezone().replace(microsecond=0) - timedelta(hours=2)
    t_ic = (esik_dt + timedelta(minutes=30)).astimezone(UTC).astimezone(
        __import__("datetime").timezone(timedelta(hours=-5))
    )
    t_dis = (esik_dt - timedelta(hours=3)).astimezone(
        __import__("datetime").timezone(timedelta(hours=-5))
    )
    p.write_text(
        "ts,symbol\n"
        f"{t_ic.isoformat()},AAPL\n"
        f"{t_dis.isoformat()},MSFT\n"
        f"{(esik_dt + timedelta(minutes=10)).isoformat().replace('+00:00', 'z')},SPY\n",
        encoding="utf-8",
    )
    assert reasoner._rows_today(p, esik_dt.isoformat()) == 2


# --------------------------------------------------------------------------- 17O-2: decision & shadow_runner
def test_17o2_decision_jsonl_utility_ve_shadow_runner_arsiv(monkeypatch, tmp_path: Path):
    from nihai.ai import decision as dec
    from nihai.ai import shadow_runner as sr

    monkeypatch.setenv("AI_DECISION_MODE", "shadow")        # Tur-204: varsayılan "off" hiçbir dosyaya yazmaz
    monkeypatch.setenv("AI_UTILITY_LAMBDA", "1e9")
    assert dec._resolve_utility_lambda() <= 1e6
    assert dec._cvar_penalty(np.array([float("nan")])) == 0.0
    assert dec._direction_sign(True, {"ret": False}) == 0

    log_path = tmp_path / "ai_decisions.jsonl"
    monkeypatch.setattr(dec, "DECISIONS_FILE", log_path)
    res = dec.decide("SPY", "demo", {"ret": 0.01}, closes=None, side_hint="LONG", record_episode=False, persist=True)
    raw = log_path.read_text(encoding="utf-8").strip()
    parsed = json.loads(raw)
    assert isinstance(parsed, dict) and parsed["symbol"] == "SPY"
    assert res.symbol == "SPY"

    # Yalnız arşiv mevcutken repeat_report ve NaN posterior süzmesi
    arsiv_dir = tmp_path / "arsiv"
    arsiv_dir.mkdir()
    old_ts = (datetime.now(UTC) - timedelta(days=90)).isoformat()
    gz_path = arsiv_dir / f"ai_decisions_{old_ts[:7]}.jsonl.gz"
    lines = [
        json.dumps({"ts": old_ts, "symbol": "SPY", "posterior": 0.6}),
        json.dumps({"ts": old_ts, "symbol": "SPY", "posterior": 0.6}),
        json.dumps({"ts": old_ts, "symbol": "SPY", "posterior": float("nan")}),
        json.dumps({"ts": old_ts, "symbol": "SPY", "posterior": True}),
    ]
    with gzip.open(gz_path, "wt", encoding="utf-8") as gf:
        gf.write("\n".join(lines) + "\n")
    log_path.unlink()
    rep = sr.repeat_report(days=120)
    assert rep["n"] == 2 and rep["fazlalik"] == 1


# --------------------------------------------------------------------------- 17O-3 & 17O-4: quant & setup_score
def test_17o3_ve_17o4_quant_ve_setup_score_korumalari(monkeypatch):
    from nihai.signals import quant
    from nihai.signals import quant_aileler as qa
    from nihai.signals import quant_portfoy as qp
    from nihai.signals import setup_score as ss

    # quant.stop_hedef bool/inf/taşma
    assert quant.stop_hedef(True, "LONG", 0.02) == (0.0, 0.0)
    assert math.isfinite(quant.stop_hedef(1e308, "LONG", 10.0)[1])
    assert quant.kalite(float("nan"))[0] == 0.0
    assert quant.kalite(True)[0] == 0.0

    # quant_aileler inf güvenli
    assert np.isnan(qa.yakinlik_52h([float("inf")] * 300)[-1])

    # quant_portfoy gruplar boyu & negatif maliyet
    with pytest.raises(ValueError):
        qp.simule(
            np.ones((3, 2)),
            np.ones((3, 2)),
            np.zeros((3, 2)),
            qp.Ayar(maliyet=-0.01),
        )
    w, _ = qp.hedef_agirlik(
        np.array([1.0, 1.0]), np.array([0.02, 0.02]), np.eye(2), gruplar=["A"],
    )
    assert np.all(w == 0.0)

    # setup_score ağırlık, bool bars ve runup_bars
    monkeypatch.setenv("SETUP_EXT_WEIGHT", "1e9")
    assert ss._ext_weight() == 1.0
    c = pd.Series([100.0, 101.0, 102.0])
    assert ss._pct_return(c, True) is None
    assert ss._pct_return(c, 0) is None
    df = pd.DataFrame({"open": [100.0] * 30, "high": [101.0] * 30, "low": [99.0] * 30, "close": [100.0] * 30})
    sc = ss.compute_setup_score(df, runup_bars=float("inf"))
    assert math.isfinite(sc.score)


# --------------------------------------------------------------------------- 17O-9 & 17O-10b: microstructure & online
def test_17o9_ve_17o10b_microstructure_ve_online():
    from nihai.ai import microstructure as ms
    from nihai.ai import online

    slots = [0] * 26
    assert ms.relative_volume([100.0] * 25 + [-1.0], slots, min_history=10) is None
    assert ms.relative_volume([100.0] * 25, [0] * 25, min_history=True) is None
    assert ms.vwap_deviation([100.0] * 5, [10.0] * 5, window=True) is None
    assert ms.har_rv_forecast({"coef": [0.1, 0.1, 0.1], "intercept": 0.0}, [0.01] * 30, horizon=True) is None

    # online çok küçük değerlerde (1e-170) ve bool parametrelerde güvenli
    assert online.running_base_rate([1, 0, 1], prior=True) is None
    assert online.hedge_combine([[0.6], [0.4]], [1, 0], eta=True) is None
    with pytest.raises(ValueError):
        online.FTRLProximal(n_features=True)
    ch = online.adwin([1e-170] * 40 + [2e-170] * 40)
    assert isinstance(ch, (bool, dict, list, tuple)) or ch is None
