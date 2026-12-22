"""Tur-136 — salt-okunur denetimin (2026-12-05) bulgularının düzeltmeleri.

Her test DAVRANIŞI sınar (kaynak metni saymaz): eski davranışı üreten girdi kurulur ve düzeltmenin onu değiştirdiği
gösterilir; bayrağa bağlı düzeltmelerde bayrak KAPALIYKEN eski davranışın BİT-DENK sürdüğü de sınanır.
"""
from __future__ import annotations

import contextlib
import math
import random
from collections import deque
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from nihai import config
from nihai.execution import backtest as bt
from nihai.execution import gate
from nihai.execution import prediction_tracker as T
from nihai.execution import state as ST
from nihai.risk.risk_manager import PortfolioState, RiskManager, VirtualPosition


@contextlib.contextmanager
def _alan(obj, **kw):
    """Donmuş dataclass alanlarını geçici değiştir (object.__setattr__), çıkışta geri al."""
    eski = {k: getattr(obj, k) for k in kw}
    for k, v in kw.items():
        object.__setattr__(obj, k, v)
    try:
        yield
    finally:
        for k, v in eski.items():
            object.__setattr__(obj, k, v)


def _sentetik(seed: int, n: int, drift: float, vol: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-02", periods=n, freq="B")
    close = np.maximum(100 * np.exp(np.cumsum(rng.normal(drift, vol, n))), 1.0)
    op = close * (1 + rng.normal(0, vol / 3, n))
    high = np.maximum(op, close) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    low = np.minimum(op, close) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    v = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame({"open": op, "high": high, "low": low, "close": close, "volume": v}, index=idx)


# ============================================================ Y4 — sektör eşlemesi + kilit anındaki eşleme
def test_136_y4_izleme_listesi_isimleri_TECH():
    for s in ("TSM", "NBIS", "ONDS"):
        assert config.get_sector(s) == "TECH"


def test_136_y4_ileri_sinama_kilit_anindaki_eslemeyi_kullanir(monkeypatch):
    from nihai.signals import quant_portfoy as QP
    from research import ileri_quant_portfoy as IQ
    from research import quant_cekirdek as QC

    goren: dict = {}

    def sahte_portfoy(data, sira, **kw):
        goren.setdefault("motor", config.get_sector("TSM"))
        return {"r": pd.Series(dtype=float)}

    def sahte_kos(data, ayar, gr, **kw):
        goren["aile"] = gr.get("TSM")
        return {"r": pd.Series(dtype=float)}

    monkeypatch.setattr(QC, "skor_once", lambda d: None)
    monkeypatch.setattr(QC, "cekirdek", lambda kol, sk: contextlib.nullcontext())
    monkeypatch.setattr(QC, "portfoy_kos", sahte_portfoy)
    monkeypatch.setattr(QP, "kos", sahte_kos)
    df = _sentetik(1, 30, 0.0, 0.01)
    IQ.kollar({"TSM": df, "AAPL": df}, ["TSM", "AAPL"])
    assert goren == {"motor": "UNKNOWN", "aile": "UNKNOWN"}       # kilit anındaki eşleme
    assert config.get_sector("TSM") == "TECH"                    # bağlamdan çıkınca canlı eşleme geri


def test_136_y4_kilit_sektorleri_kilit_sembollerinin_tamami():
    import json

    from research import ileri_quant_portfoy as IQ
    k = json.loads(IQ.KILIT.read_text(encoding="utf-8"))
    assert set(IQ.KILIT_SEKTORLERI) == set(k["semboller"])


# ============================================================ K3/D7 — canlı fren ve ölü ayar uyarıları
def test_136_k3_canli_frenlerin_hepsi_kapaliysa_uyarir(monkeypatch):
    monkeypatch.setattr(config, "RUN_MODE", "LIVE_SIGNALS")
    monkeypatch.setattr(config, "ENABLE_KILL_SWITCH", False)
    with _alan(config.CONFIG.risk, daily_max_loss_pct=0.0, consecutive_stops_cooldown=0, max_drawdown_halt=0.0):
        _, w = config.validate_config()
    assert any("CANLI RİSK FRENİ KAPALI (4/4)" in x for x in w)


def test_136_k3_fren_acikken_uyari_yok_ve_simulasyonda_sorulmaz(monkeypatch):
    monkeypatch.setattr(config, "RUN_MODE", "LIVE_SIGNALS")
    monkeypatch.setattr(config, "ENABLE_KILL_SWITCH", True)
    with _alan(config.CONFIG.risk, daily_max_loss_pct=0.05, consecutive_stops_cooldown=3, max_drawdown_halt=0.2):
        _, w = config.validate_config()
    assert not any("CANLI RİSK FRENİ" in x for x in w)
    monkeypatch.setattr(config, "RUN_MODE", "SIMULATION")
    with _alan(config.CONFIG.risk, daily_max_loss_pct=0.0, consecutive_stops_cooldown=0, max_drawdown_halt=0.0):
        _, w = config.validate_config()
    assert not any("CANLI RİSK FRENİ" in x for x in w)


def test_136_k3_tek_fren_kapaliysa_adiyla_sayar(monkeypatch):
    monkeypatch.setattr(config, "RUN_MODE", "LIVE_SIGNALS")
    monkeypatch.setattr(config, "ENABLE_KILL_SWITCH", True)
    with _alan(config.CONFIG.risk, daily_max_loss_pct=0.0, consecutive_stops_cooldown=3, max_drawdown_halt=0.2):
        _, w = config.validate_config()
    assert any("(1/4): DAILY_MAX_LOSS_PCT" in x for x in w)


def test_136_d7_gemini_saglayicisinda_claude_modeli_olu_ayar(monkeypatch):
    monkeypatch.setenv("LLM_EVENT_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_EVENT_MODEL", "claude-haiku-4-5")
    _, w = config.validate_config()
    assert any("LLM_EVENT_MODEL" in x and "OKUNMAZ" in x for x in w)
    monkeypatch.setenv("LLM_EVENT_PROVIDER", "anthropic")
    _, w = config.validate_config()
    assert not any("LLM_EVENT_MODEL" in x for x in w)


# ============================================================ O1/O2 — günlük zarar ve düşüş, piyasa-değeri bayrağı
def _portfoy_poz(mark: float) -> PortfolioState:
    p = PortfolioState(equity=100_000.0, ath_equity=100_000.0, cash_balance=100_000.0)
    p.last_session_date = date(2026, 1, 1)
    p.open_positions.append(VirtualPosition(symbol="AAA", asset_type="stock", side="LONG", quantity=1000,
                                            entry_price=100.0, entry_time=datetime(2026, 1, 1, 10), stop=50.0,
                                            target=200.0, last_mark=mark))
    return p


def test_136_o1_gunluk_zarar_acik_kz_dususunu_bayrakla_gorur():
    p = _portfoy_poz(100.0)
    p.roll_session_if_new_day(date(2026, 1, 2))           # seans başı açık K/Z = 0
    assert p.gun_basi_acik_kz == 0.0
    p.open_positions[0].last_mark = 85.0                    # gün içi −15 bin $ (%15), hiçbir şey kapanmadı
    rm = RiskManager(p)
    with _alan(config.CONFIG.risk, daily_max_loss_pct=0.10):
        with _alan(config.CONFIG.portfolio, tavan_piyasa_degeri=False):
            assert not rm.daily_loss_breach()              # eski tanım: yalnız kapananlar (bit-denk)
        with _alan(config.CONFIG.portfolio, tavan_piyasa_degeri=True):
            assert rm.daily_loss_breach()


def test_136_o1_seans_oncesi_acik_kar_bugunun_zarari_sayilmaz():
    p = _portfoy_poz(120.0)                                 # dünden kalan +20 bin $ açık kâr
    p.roll_session_if_new_day(date(2026, 1, 2))
    assert p.gun_basi_acik_kz == pytest.approx(20_000.0)
    p.open_positions[0].last_mark = 112.0                   # bugün −8 bin $ (eşik −10 bin $)
    assert p.gunluk_kz(True) == pytest.approx(-8_000.0)
    rm = RiskManager(p)
    with _alan(config.CONFIG.risk, daily_max_loss_pct=0.10), _alan(config.CONFIG.portfolio, tavan_piyasa_degeri=True):
        assert not rm.daily_loss_breach()
        p.open_positions[0].last_mark = 109.0               # bugün −11 bin $
        assert rm.daily_loss_breach()


def test_136_o1_telafi_kapanisi_tabani_duzeltir():
    from nihai.risk.position_manager import PositionManager, PositionTracker, SlippageModel
    p = _portfoy_poz(120.0)
    p.roll_session_if_new_day(date(2026, 1, 2))
    pm = PositionManager(p, SlippageModel(stock_slippage_pct=0.0), record_logs=False)
    pos = p.open_positions[0]
    pm._trackers[pm._key(pos)] = PositionTracker(pos=pos, signal_reasons=[], sizing={}, strategy_name="x",
                                                 iv_at_entry=None, iv_rank_at_entry=None, rr_planned=0.0,
                                                 current_price=120.0)
    pm._close(pos, 120.0, "STOP", datetime(2026, 1, 1, 15, 59))   # DÜNÜN (telafi) kapanışı
    assert p.daily_pnl == 0.0                                     # BULGU-109-1 korunur
    assert p.gunluk_kz(True) == pytest.approx(0.0)                # dünün +20 bin $'ı bugünün zararı sayılmaz


def test_136_o1_gun_basi_kz_durum_dosyasinda_tasinir(tmp_path):
    s = ST.StateStore(tmp_path / "state.json")
    s.load_or_init(100_000.0)
    s.portfolio.gun_basi_acik_kz = 1234.5
    s.save()
    s2 = ST.StateStore(tmp_path / "state.json")
    assert s2.load_or_init(100_000.0).gun_basi_acik_kz == pytest.approx(1234.5)


def test_136_o2_dusus_yarilamasi_acik_zarari_bayrakla_gorur():
    p = _portfoy_poz(75.0)                                  # açık −25 bin $ → NLV ATH'nin %25 altında
    rm = RiskManager(p)
    with _alan(config.CONFIG.portfolio, tavan_piyasa_degeri=False):
        assert rm._current_risk_pct(0.02) == pytest.approx(0.02)      # gerçekleşen özkaynak düşmedi (bit-denk)
    with _alan(config.CONFIG.portfolio, tavan_piyasa_degeri=True):
        assert rm._current_risk_pct(0.02) == pytest.approx(0.02 * config.CONFIG.risk.drawdown_risk_multiplier)


# ============================================================ Y1 — kill-switch tek kural, backtest varsayılanı canlıya bağlı
def test_136_y1_kill_switch_adimi_tetik_sifirlama_nan():
    pen: deque = deque(maxlen=50)
    akt = False
    for _ in range(29):
        akt = ST.kill_switch_adimi(pen, akt, -1.0, min_islem=30, sifirlama=0.0)
    assert not akt                                          # 29 < eşik
    akt = ST.kill_switch_adimi(pen, akt, -1.0, min_islem=30, sifirlama=0.0)
    assert akt
    akt = ST.kill_switch_adimi(pen, akt, float("nan"), min_islem=30, sifirlama=0.0)
    assert akt and len(pen) == 30                           # NaN pencereye yazılmaz
    akt = ST.kill_switch_adimi(pen, akt, 100.0, min_islem=30, sifirlama=0.0)
    assert not akt                                          # ort ≥ 0 → kilit kalkar


def test_136_y1_canli_depo_ayni_kurali_cagirir(monkeypatch, tmp_path):
    cagri = []
    asil = ST.kill_switch_adimi
    monkeypatch.setattr(ST, "ENABLE_KILL_SWITCH", True)
    monkeypatch.setattr(ST, "kill_switch_adimi", lambda *a, **k: cagri.append(a[2]) or asil(*a, **k))
    s = ST.StateStore(tmp_path / "s.json")
    for _ in range(30):
        s.record_trade_pnl(-5.0)
    assert len(cagri) == 30 and s.kill_switch_active


def test_136_y1_backtest_varsayilani_canli_anahtar(monkeypatch):
    df = _sentetik(2, 900, 0.0, 0.02)
    monkeypatch.setattr(config, "ENABLE_KILL_SWITCH", False)
    kapali = bt.backtest_symbol("SYN", "1d", df=df, strategy_mode="event_breakout", initial_equity=100_000.0)
    acik_acikca = bt.backtest_symbol("SYN", "1d", df=df, strategy_mode="event_breakout", initial_equity=100_000.0,
                                     disable_kill_switch=False)
    assert kapali.kill_switch_at is None and acik_acikca.kill_switch_at is not None
    monkeypatch.setattr(config, "ENABLE_KILL_SWITCH", True)
    acik = bt.backtest_symbol("SYN", "1d", df=df, strategy_mode="event_breakout", initial_equity=100_000.0)
    assert acik.kill_switch_at == acik_acikca.kill_switch_at and acik.trade_pnls == acik_acikca.trade_pnls


def test_136_y1_backtest_esigi_configten_okur(monkeypatch):
    df = _sentetik(2, 900, 0.0, 0.02)
    monkeypatch.setattr(ST, "KILL_SWITCH_MIN_TRADES", 10_000)   # sabit kodlu 30 kalsaydı yine tetiklenirdi
    r = bt.backtest_symbol("SYN", "1d", df=df, strategy_mode="event_breakout", initial_equity=100_000.0,
                           disable_kill_switch=False)
    assert r.kill_switch_at is None


def test_136_y1_portfoy_kilidi_sifirlanir_ve_bosta_pay_aktif_iterasyondur(monkeypatch):
    data = {s: _sentetik(i, 500, 0.0003, 0.02) for i, s in enumerate(("AAA", "BBB", "CCC"), 40)}
    sayac = {"n": 0}

    def sahte(pencere, aktif, pnl, **kw):
        sayac["n"] += 1
        return sayac["n"] == 2                               # 2. kapanışta kilit, açık kalan pozisyonun kapanışında kalkar
    monkeypatch.setattr(bt, "kill_switch_adimi", sahte)
    r = bt.backtest_portfolio(list(data), "1d", data=data, initial_equity=100_000.0, strategy_mode="event_breakout",
                              disable_kill_switch=False)
    assert sayac["n"] >= 4 and r.kill_switch_at is not None   # kilit kalktıktan sonra yeni işlemler açıldı
    all_ts = sorted(set().union(*[set(d.index) for d in data.values()]))
    k = all_ts.index(pd.Timestamp(r.kill_switch_at))
    assert r.kill_switch_idle_pct < round(100 * (len(all_ts) - k) / len(all_ts), 2)   # kalıcı sayım OLMADI


# ============================================================ O4 — dolum fiyatıyla boyut (+ ön-kayıt sürümü)
def _boyut_casusu(monkeypatch) -> list:
    girisler: list = []

    class _Casus(RiskManager):
        def size_stock(self, entry, stop, *a, **k):
            girisler.append(entry)
            return super().size_stock(entry, stop, *a, **k)
    monkeypatch.setattr(bt, "RiskManager", _Casus)
    return girisler


def test_136_o4_backtest_boyutu_dolum_fiyatiyla(monkeypatch):
    girisler = _boyut_casusu(monkeypatch)
    df = _sentetik(5, 700, 0.0006, 0.015)
    acilis = set(np.round(df["open"].to_numpy() * (1 + config.CONFIG.backtest.stock_slippage_pct), 9))
    bt.backtest_symbol("SYN", "1d", df=df, strategy_mode="quant_trend", initial_equity=100_000.0,
                       warmup_bars=260, disable_kill_switch=True)
    assert girisler, "quant sinyali hiç boyutlanmadı"
    assert all(round(e, 9) in acilis for e in girisler)


def test_136_o4_onkayit_boyutu_eski_surumu_koru_ve_geri_al(monkeypatch):
    girisler = _boyut_casusu(monkeypatch)
    df = _sentetik(5, 700, 0.0006, 0.015)
    with bt.onkayit_boyutu():
        bt.backtest_symbol("SYN", "1d", df=df, strategy_mode="quant_trend", initial_equity=100_000.0,
                           warmup_bars=260, disable_kill_switch=True)
    assert girisler and all(e in set(df["open"].to_numpy()) for e in girisler)
    assert bt._DOLUMLA_BOYUT is True


def test_136_o4_ileri_sinamalar_onkayit_surumunu_kullanir(monkeypatch):
    from research import ileri_kripto_yaris as IK
    from research import ileri_sigma_ml21 as IS
    from research import quant_kayma as QK
    with IK._onkayit_motoru():
        assert bt._DOLUMLA_BOYUT is False
    goren = []
    monkeypatch.setattr(QK, "_kos", lambda *a, **k: goren.append(bt._DOLUMLA_BOYUT) or {"s": pd.Series([0.0])})
    df = _sentetik(1, 30, 0.0, 0.01)
    IS.kos("SPY", df, pd.Series(np.full(len(df), 1e-4), index=df.index))
    assert goren == [False, False] and bt._DOLUMLA_BOYUT is True


# ============================================================ D1 — 1h yıllıklaştırma
def test_136_d1_1h_yilda_252x7_bar(monkeypatch):
    assert bt._periods_per_year("1h") == 252 * 7
    goren = []
    asil = bt.sharpe_annualized
    monkeypatch.setattr(bt, "sharpe_annualized", lambda r, ppy=252: goren.append(ppy) or asil(r, ppy))
    df = _sentetik(3, 200, 0.0, 0.003)
    df.index = pd.date_range("2026-01-05 14:30", periods=200, freq="h")
    bt.backtest_symbol("SYN", "1h", df=df, strategy_mode="event_breakout", initial_equity=100_000.0,
                       disable_kill_switch=True)
    assert goren == [252 * 7]


# ============================================================ Y5 — Monte Carlo yerine koyarak bootstrap
def _mc_eski(trade_pnls, initial_equity, n_iters, seed):
    """Tur-95 permütasyon algoritmasının bağımsız kopyası (alanlar BİT-DENK kalmalı)."""
    rng = random.Random(seed)
    mat = np.empty((n_iters, len(trade_pnls) + 1))
    mat[:, 0] = initial_equity
    for i in range(n_iters):
        o = list(trade_pnls)
        rng.shuffle(o)
        mat[i, 1:] = o
    c = np.cumsum(mat, axis=1)
    pk = np.maximum.accumulate(c, axis=1)
    dd = np.sort(np.where(pk > 0, (pk - c) / pk, 0.0).max(axis=1) * 100.0)
    return {"max_drawdown_p95": dd[int(n_iters * 0.95)], "ruin_probability": float(np.mean(np.any(c <= 0, axis=1)))}


def test_136_y5_bootstrap_sira_riskinin_gormedigi_iflasi_gorur():
    pnls = [100.0] * 10 + [-100.0] * 10                     # en kötü sıra −1000 → 1001 sermaye asla 0'a değmez
    mc = bt.monte_carlo_paths(pnls, 1001.0, n_iters=5000, seed=7)
    assert mc["ruin_probability"] == 0.0
    assert mc["ruin_probability_bootstrap"] > 0.0
    assert bt.mc_iflas(mc) == mc["ruin_probability_bootstrap"]
    eski = _mc_eski(pnls, 1001.0, 5000, 7)
    assert mc["ruin_probability"] == eski["ruin_probability"]
    assert mc["max_drawdown_p95"] == eski["max_drawdown_p95"]


def test_136_y5_mc_iflas_eski_rapor_ve_bozuk_girdi():
    assert bt.mc_iflas({"ruin_probability": 0.02}) == 0.02
    assert bt.mc_iflas({"ruin_probability": float("nan"), "ruin_probability_bootstrap": 0.3}) == 0.3
    assert bt.mc_iflas(None) is None and bt.mc_iflas({}) is None


def test_136_y5_kapi_buyugu_sinar():
    r = {"trades_count": 100, "win_rate": 0.5, "expectancy": 10.0, "max_drawdown_pct": 5.0,
         "monte_carlo": {"ruin_probability": 0.0, "ruin_probability_bootstrap": 0.20}}
    ck = {c.name: c for c in gate.evaluate_backtest_dict(r).checks}
    assert not ck["MC_RUIN_LOW"].passed and "20.00%" in ck["MC_RUIN_LOW"].detail


def test_136_y5_tarayicilar_birlesik_iflasi_okur(monkeypatch):
    from nihai.execution import screen as SC
    sahte = bt.BacktestResult("X", "1d", 300, 40, 20, 20, 0.5, 10.0, -8.0, 1.0, 101_000.0, 100_000.0, 1.0, 2.0, 0.5,
                              monte_carlo={"ruin_probability": 0.0, "ruin_probability_bootstrap": 0.25})
    monkeypatch.setattr(SC, "backtest_symbol", lambda *a, **k: sahte)
    cfg = {"interval": "1d", "period": "2y", "equity": 100_000.0, "mc": 100, "strategy_mode": "quant_trend",
           "provider_name": "yfinance"}
    row = SC._screen_one("X", cfg)
    assert row is not None and row["ruin_prob"] == 0.25
    from nihai.execution import auto_screener as AS
    monkeypatch.setattr(AS, "SCREEN_HYBRID_ENABLED", False)
    monkeypatch.setattr(AS, "backtest_symbol", lambda *a, **k: sahte)
    row2 = AS._scan_one("X")
    assert row2 is not None and row2["ruin_prob"] == 0.25


# ============================================================ Y3 — isabet hükmü seans-kümeli etkin n
def test_136_y3_etkin_n_kumelenme_ile_duser():
    rng = random.Random(1)
    bag = [rng.random() < 0.5 for _ in range(4000)]
    n_b, g_b = T._etkin_n([int(x) for x in bag], [f"s{i}" for i in range(4000)])
    assert g_b == 4000 and n_b == pytest.approx(4000, rel=0.06)
    # 40 seans, seansın 100 satırı AYNI sonuç → bilgi 40 bağımsız gözlem kadar
    isabet = [int(rng.random() < 0.5) for _ in range(40) for _ in range(1)]
    hits = [h for h in isabet for _ in range(100)]
    keys = [f"g{j}" for j in range(40) for _ in range(100)]
    n_k, g_k = T._etkin_n(hits, keys)
    assert g_k == 40 and n_k < 60


def test_136_y3_hukum_etkin_n_ile_zayif_pozitifi_eler():
    ev = {"resolved": 10_000, "hit_rate": 0.54, "hit_rate_excl_ties": 0.54, "tie_share": 0.0, "days_span": 30}
    eski = T.hukum(dict(ev), min_resolved=500, min_days=10, edge_pp=3.0)
    assert eski["label"] == "WEAK_POSITIVE"                 # satırları bağımsız sayınca (bit-denk yol)
    yeni = T.hukum({**ev, "n_etkin_hukum": 300.0}, min_resolved=500, min_days=10, edge_pp=3.0)
    assert yeni["label"] == "NO_EDGE" and "etkin n≈300" in yeni["text"]


def test_136_y3_rapor_etkin_n_tasir():
    rows = []
    for g in range(20):
        sonuc = g % 2
        for j in range(50):
            rows.append({"hit": str(sonuc), "fwd_ret_pct": "0.1" if sonuc else "-0.1",
                         "bar_ts": f"2026-03-{g + 1:02d} 15:{j:02d}:00", "confidence": "0.5"})
    rep = T.report(rows)
    assert rep["n_seans_hukum"] == 20 and rep["n_etkin_hukum"] < 40


# ============================================================ O7 — kaba-oynaklık Hurst'ü
def _vol_serisi(H, n=2500, seed=0):
    from nihai.ai.ml_hygiene import fbm_paths
    rng = np.random.default_rng(seed + 1000)
    if H is None:
        sig = np.full(n, 0.01)
    else:
        f = fbm_paths(n, H, 1, seed)[0]
        f = f / np.std(np.diff(f))
        sig = 0.01 * np.exp(3 * (f - f.mean()) / max(1.0, n ** H))
    return 100 * np.exp(np.cumsum(sig * rng.standard_normal(n)))


def test_136_o7_sabit_oynaklik_kaba_diye_raporlanmaz():
    from nihai.ai import advanced_math as AM
    sonuc = [AM.realized_vol_hurst(_vol_serisi(None, seed=s)) for s in range(12)]
    assert sum(x is None for x in sonuc) >= 9               # eski tahminci 12/12'de ~0,48 basıyordu


def test_136_o7_gercek_kaba_ve_rastgele_yuruyus_vol_ayrisir():
    from nihai.ai import advanced_math as AM
    h1 = [AM.realized_vol_hurst(_vol_serisi(0.1, seed=s)) for s in range(10)]
    h5 = [AM.realized_vol_hurst(_vol_serisi(0.5, seed=s)) for s in range(10)]
    assert all(x is not None for x in h1 + h5)
    assert 0.05 < float(np.mean(h1)) < 0.3 and 0.35 < float(np.mean(h5)) < 0.7


# ============================================================ O8 — opsiyon IV'sinde faiz tek kaynak
def test_136_o8_estimate_atm_iv_faizi_configten(monkeypatch):
    from nihai.risk import options_analyzer as OA
    goren = []
    monkeypatch.setattr(OA, "compute_greeks", lambda **k: goren.append(k["r"]) or None)
    calls = pd.DataFrame({"strike": [100.0], "bid": [2.0], "ask": [2.2]})
    with _alan(config.CONFIG.backtest, risk_free_rate=0.0123):
        OA.estimate_atm_iv(calls, 100.0, 30)
    assert goren == [0.0123]


def test_136_o8_aciik_verilen_faiz_korunur(monkeypatch):
    from nihai.risk import options_analyzer as OA
    goren = []
    monkeypatch.setattr(OA, "compute_greeks", lambda **k: goren.append(k["r"]) or None)
    OA.estimate_atm_iv(pd.DataFrame({"strike": [100.0], "bid": [2.0], "ask": [2.2]}), 100.0, 30, r=0.04)
    assert goren == [0.04]


def test_136_belge_canli_strateji_muafiyeti_readmede():
    from pathlib import Path
    metin = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "BULGU-136-O5" in metin and "RR = 3,0" in metin and math.isfinite(1.0)
