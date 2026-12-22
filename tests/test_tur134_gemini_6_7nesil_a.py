"""Tur-134 (A) — Gemini'nin 4 Aralık "6. nesil" (09:04) ve "7. nesil" (17:32) denetimlerinin canlı sistem / güvenlik /
Tur-132 gerilemesi / quant kütüphanesi bulguları.

Her test Gemini'nin minimal yeniden üretimini (ya da aynı sınıfı) düzeltme sonrası davranışa bağlar; düzeltme geri
alınırsa kırmızı verir (mutasyon koşucusu `scratchpad/t134/mutasyon134.py`). Ağ yok; yan etkiler tmp_path altında.
Araştırma hattı bulguları `test_tur134_gemini_6_7nesil_b.py`.
"""
from __future__ import annotations

import json
import math
import re
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

KOK = Path(__file__).resolve().parents[1]


def _oku(yol: str) -> str:
    return (KOK / yol).read_bytes().decode("utf-8-sig")


# =========================================================================== K15 — CSRF
def _istemci():
    from fastapi.testclient import TestClient

    from nihai.web.web_dashboard import app
    return TestClient(app)


def test_134_k15_capraz_koken_text_plain_post_reddedilir():
    c = _istemci()
    r = c.post("/api/__tur134_yok__", content="x", headers={"Origin": "https://evil.example",
                                                         "Content-Type": "text/plain"})
    assert r.status_code == 403 and r.json()["reason"] == "CAPRAZ_KOKEN"
    # Origin yok ama Sec-Fetch-Site çapraz → yine red
    r = c.post("/api/__tur134_yok__", content="x", headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403


def test_134_k15_ayni_koken_json_gecer_tarayici_text_plain_415():
    c = _istemci()
    r = c.post("/api/__tur134_yok__", json={}, headers={"Origin": "http://testserver"})
    assert r.status_code not in (403, 415)                     # middleware geçti (rota yok → 404/405)
    r = c.post("/api/__tur134_yok__", content="x", headers={"Origin": "http://testserver",
                                                         "Content-Type": "text/plain"})
    assert r.status_code == 415 and r.json()["reason"] == "JSON_GEREKLI"
    # tarayıcı dışı istemci (Origin/Sec-Fetch yok) etkilenmez
    r = c.post("/api/__tur134_yok__", content="x", headers={"Content-Type": "text/plain"})
    assert r.status_code not in (403, 415)


def test_134_k2_guvenlik_basliklari_ve_csp():
    r = _istemci().get("/metrics")
    assert r.headers.get("X-Frame-Options") == "DENY" and r.headers.get("X-Content-Type-Options") == "nosniff"
    from nihai.web import web_dashboard as wd
    assert "frame-ancestors 'none'" in wd._CSP and "connect-src 'self'" in wd._CSP and "/" in wd._CSP_YOLLAR


# =========================================================================== K3 / Y32 — token'sız istek kilitlemez
def test_134_k3_bos_token_sayaci_artirmaz_kaba_kuvvet_kilitlenir(monkeypatch):
    from nihai.web import web_dashboard as wd
    monkeypatch.setattr(wd, "WEB_TOKEN", "dogru-token")
    wd._auth_fails.clear()
    for _ in range(15):
        assert wd._auth_ok("", "9.9.9.9") == (False, "EKSIK")
    assert wd._auth_ok("dogru-token", "9.9.9.9") == (True, "OK")        # 15 token'sız istekten sonra kilit YOK
    for _ in range(10):
        wd._auth_ok("yanlis", "8.8.8.8")
    assert wd._auth_ok("dogru-token", "8.8.8.8") == (False, "KILITLI")  # kaba kuvvet freni duruyor
    wd._auth_fails.clear()


def test_134_y32_watchdog_betikleri():
    pw = _oku("predict-watchdog.ps1")
    assert "Get-WebToken" in pw and '-Headers $hdr' in pw and 'X-Auth-Token' in pw
    for ad in ("predict-watchdog.ps1", "hub-watchdog.ps1"):
        assert "catch { Start-Sleep -Milliseconds 500 }" in _oku(ad)
    dm = _oku("deadman.ps1")
    assert re.search(r"^exit \$code\s*$", dm, re.M) and "Write-DmLog" in dm
    for ad in ("register-deadman.ps1", "register-forward-harness.ps1", "register-veri-deposu.ps1",
               "tur17-shadow-gorev.ps1"):
        s = _oku(ad)
        assert "GOREV KALDIRILAMADI" in s and "Unregister-ScheduledTask -TaskName $taskName -Confirm:$false " \
               "-ErrorAction SilentlyContinue" not in s


# =========================================================================== K16 — open-position doğrulaması
@pytest.mark.parametrize("govde,beklenen", [
    ({"symbol": "=1+1", "asset_type": "stock", "side": "LONG", "quantity": 1, "price": 10, "stop": 9, "target": 12},
     "Geçersiz sembol"),
    ({"symbol": "AAPL", "asset_type": "stock", "side": "LONG", "quantity": 10 ** 309, "price": 10, "stop": 9,
      "target": 12}, "Adet"),
    ({"symbol": "AAPL", "asset_type": "option", "side": "LONG", "quantity": 1, "price": 1, "stop": 0, "target": 0,
      "expiry": "06/19/2026", "strike": 100, "option_type": "c"}, "ISO"),
])
def test_134_k16_open_position_gecersiz_girdi_400(govde, beklenen):
    r = _istemci().post("/api/open-position", json=govde)
    assert r.status_code == 400 and beklenen in r.json()["detail"]


def test_134_k16_bozuk_vadeli_opsiyon_arkadaki_hisse_stopunu_kilitlemez():
    from nihai.risk.position_manager import PositionManager
    from nihai.risk.risk_manager import PortfolioState
    from nihai.signals.strategy import Signal, SignalAction
    pf = PortfolioState(equity=100_000.0, ath_equity=100_000.0, cash_balance=100_000.0)
    pm = PositionManager(pf)
    pm.open_from_signal(Signal(SignalAction.LONG, "AAPL", 200.0, 190.0, 230.0, ["T"], 2.0, 2.0),
                        {"shares": 10, "notional": 2000.0}, now=datetime(2026, 6, 1, 10, 0), asset_type="stock")
    bozuk = SimpleNamespace(symbol="ZZZ", asset_type="option", option_type="c", expiry="06/19/2026", strike=100.0,
                            quantity=1, side="LONG", last_mark=1.0,
                            entry_time=datetime(2026, 6, 1, 9, 0))
    pf.open_positions.insert(0, bozuk)
    pm._trackers[pm._key(bozuk)] = object()

    class Saglayici:
        def get_quote(self, s):
            return SimpleNamespace(last=180.0, bid=179.9, ask=180.1)

        def is_quote_healthy(self, q):
            return True, ""

    import nihai.risk.option_strategy as OS
    eski = OS.get_option_premium_now
    OS.get_option_premium_now = lambda *a, **k: None          # kotasyonsuz opsiyon → DTE dalı → strptime ValueError
    try:
        kapanan = pm.update_all_with_quotes(Saglayici(), datetime(2026, 6, 1, 10, 5))
    finally:
        OS.get_option_premium_now = eski
    assert any(getattr(c.pos, "symbol", None) == "AAPL" for c in kapanan)   # stop (180 < 190) yine denetlendi


# =========================================================================== K17 — denetim zinciri
def test_134_k17_yinelenen_anahtar_ve_kanonik_olmayan_satir(tmp_path):
    from nihai import audit_chain as ac
    p = tmp_path / "z.jsonl"
    for i in range(2):
        ac.append({"i": i}, p)
    satirlar = p.read_text(encoding="utf-8").splitlines()
    sahte = satirlar[1].replace('"payload":', '"payload":{"action":"TAMPERED"},"payload":', 1)
    p.write_text(satirlar[0] + "\n" + sahte + "\n", encoding="utf-8")
    d = ac.verify(p)
    assert d["ok"] is False and d["reason"] == "YINELENEN_ANAHTAR" and d["broken_at"] == 1


def test_134_k17_nan_arindirma_ve_eksik_satir_sonu(tmp_path):
    from nihai import audit_chain as ac
    p = tmp_path / "z.jsonl"
    ac.append({"pnl": float("nan"), "l": [1.0, float("inf")]}, p)
    assert "NaN" not in p.read_text(encoding="utf-8") and "Infinity" not in p.read_text(encoding="utf-8")
    p.write_bytes(p.read_bytes().rstrip(b"\r\n"))               # son satır sonu kayıp (yarım kapanış)
    ac.append({"x": 2}, p)
    assert ac.verify(p) == {**ac.verify(p), "ok": True, "n": 2}


def test_134_k17_seal_ekleme_kilidini_alir(tmp_path, monkeypatch):
    from nihai import audit_chain as ac
    p = tmp_path / "z.jsonl"
    ac.append({"a": 1}, p)
    alinan = []

    class Kilit:
        def __init__(self, yol):
            alinan.append(str(yol))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(ac, "dosya_kilidi", Kilit)
    d = ac.seal(p)
    assert d["ok"] and d["merkle_root"] and alinan == [str(p)]


# =========================================================================== K1 — drift bins
def test_134_k1_drift_bins_ust_siniri():
    from nihai.ai import drift_monitor as dm
    from nihai.web import api_quant as aq
    assert aq.quant_drift(bins=500_000)["reason"] == "PARAMETRE_ARALIK_DISI"
    r = np.random.default_rng(0).normal(size=300)
    assert dm.psi(r, r, bins=dm.BINS_MAX + 1) is None and dm.psi(r, r, bins=10) is not None


# =========================================================================== Y31 — soğuk önbellekte kimliksiz yan etki
def test_134_y31_tearsheet_brief_ozet_tokensiz_uretmez(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from nihai.web import api_extra as ax
    from nihai.web import tearsheet as ts
    from nihai.web import web_dashboard as wd
    monkeypatch.setattr(wd, "WEB_TOKEN", "tok")
    monkeypatch.setattr(ts, "TEARSHEET_HTML", tmp_path / "yok.html")
    monkeypatch.setattr(ts, "generate_tearsheet", lambda *a, **k: (_ for _ in ()).throw(AssertionError("üretildi")))
    monkeypatch.setitem(ax._BRIEF_CACHE, "text", None)
    monkeypatch.setattr(ax, "DATA_DIR", tmp_path)
    wd._auth_fails.clear()
    c = TestClient(wd.app)
    assert c.get("/api/tearsheet").status_code == 401
    assert c.get("/api/ai/brief").json()["reason"] == "YETKI_GEREKLI"
    assert c.get("/api/system/daily-summary").json()["reason"] == "YETKI_GEREKLI"
    for yol in ("/api/system/clock-drift", "/api/orderflow/gex", "/api/quant/trend_portfoy"):
        assert wd._GET_YAN_ETKI[yol] == (None, True)
    wd._auth_fails.clear()


# =========================================================================== Y33 / Y34 / Y36 — NaN ve eksik VaR
def test_134_y33_bari_alinamayan_pozisyon_var_i_iptal_eder():
    from nihai.risk.safety import compute_portfolio_var
    idx = pd.bdate_range("2026-01-01", periods=60)
    df = pd.DataFrame({"close": 100 + np.cumsum(np.random.default_rng(1).normal(size=60))}, index=idx)

    class P:
        def get_bars(self, s, i, n):
            return df if s == "AAPL" else None

    poz = [SimpleNamespace(symbol="AAPL", side="LONG", quantity=10, asset_type="stock"),
           SimpleNamespace(symbol="NVDA", side="LONG", quantity=500, asset_type="stock")]
    d = compute_portfolio_var(poz, P(), seed=1)
    assert d["ok"] is False and d["atlanan"] == ["NVDA"]
    nan_opsiyon = [SimpleNamespace(symbol="AAPL", side="LONG", quantity=1, asset_type="option", option_type="c",
                                   greeks=SimpleNamespace(delta=float("nan")))]
    d = compute_portfolio_var(nan_opsiyon, P(), seed=1)
    assert d["ok"] is False and "maruziyeti sonlu olmayan" in d["note"]


def test_134_y34_state_sonlu_olmayan_tutar_yazilmaz(tmp_path):
    from nihai.execution.state import StateStore
    st = StateStore(tmp_path / "state.json")
    st.load_or_init(100_000.0)
    st.add_unsettled_proceeds(float("nan"), date(2026, 6, 1), "LONG")
    st.register_close_for_wash_sale("AAPL", float("-inf"), datetime(2026, 6, 1))
    assert st.unsettled_lots == [] and st.loss_history == []
    assert math.isfinite(st.portfolio.unsettled_cash or 0.0)


def test_134_y36_trades_equity_bars_nan_satir(monkeypatch, tmp_path):
    from nihai.web import web_dashboard as wd
    (tmp_path / "trades.csv").write_text(
        "﻿exit_time,symbol,realized_pnl,entry_time\n2026-06-01T10:00,A,nan,2026-06-01T09:00\n"
        "2026-06-02T10:00,B,5.0,2026-06-02T09:00\n", encoding="utf-8")
    (tmp_path / "equity_curve.csv").write_text("﻿timestamp,equity\n2026-06-01T10:00,nan\n2026-06-02T10:00,100\n"
                                               "2026-06-03T10:00,101\n", encoding="utf-8")
    monkeypatch.setattr(wd, "DATA_DIR", tmp_path)
    t = wd.parse_trade_log()
    assert [x["symbol"] for x in t["trades"]] == ["B"] and t["trades"][0]["exit_time"] == "2026-06-02 10:00"
    eq = wd.get_equity(limit=0)["points"]
    assert len(eq) == 1 and eq[0]["time"] == "2026-06-03 10:00"
    df = pd.DataFrame({"open": [1.0, np.nan], "high": [1.0, 2.0], "low": [1.0, 1.0], "close": [1.0, 2.0],
                       "volume": [5.0, np.nan]}, index=pd.date_range("2026-01-01", periods=2, freq="h"))
    assert len(wd._bars_payload(df)) == 1
    json.dumps(t, allow_nan=False)


def test_134_y36_quant_options_aralik_disi():
    from nihai.web import api_quant as aq
    for kw in ({"r": -10000}, {"sigma": 1e300}, {"contracts": 10 ** 320}):
        assert aq.quant_options(**kw)["ok"] is False


def test_134_m30_state_bom_defterden_gun_ici_islem(tmp_path):
    from nihai.execution.state import StateStore
    bugun = datetime.now().date().isoformat()
    (tmp_path / "trades.csv").write_text(f"﻿entry_time,exit_time\n{bugun}T10:00,{bugun}T11:00\n", encoding="utf-8")
    assert StateStore(tmp_path / "state.json")._day_trades_from_ledger() == [date.fromisoformat(bugun)]


# =========================================================================== Y35 — vergi CSV
def test_134_y35_formul_enjeksiyonu_ve_1256_wash():
    from nihai.tax_report import csv_guvenli
    r = csv_guvenli({"symbol": "=1+1", "description": "@x", "gain_loss": -5.0, "x": "+a", "y": "AAPL"})
    assert r == {"symbol": "'=1+1", "description": "'@x", "gain_loss": -5.0, "x": "'+a", "y": "AAPL"}
    s = _oku("nihai/web/api_lab.py")
    assert 'n_wash_candidates=sum(bool(r["wash_sale_candidate"]) for r in rows),' in s
    assert 'kayit["wash_sale_candidate"] = False' in _oku("nihai/tax_report.py")


# =========================================================================== K11 — canlı tahmin servisi günlük bar
def test_134_k11_quant_adayina_meta_pwin_basilmaz():
    from nihai.execution import live_predict_service as L
    from nihai.signals.strategy import Signal, SignalAction
    sig = Signal(SignalAction.LONG, "AAPL", 100.0, 95.0, 110.0, ["Q"], 2.0, 2.0)
    sig.metadata = {"strategy": "QuantTrend"}

    cagri = []

    class Kapi:                                     # `_signal_pwin` istisnayı yutar → çağrı SAYILIR
        def probability(self, *a, **k):
            cagri.append(1)
            return 0.01

    assert L._signal_pwin(sig, Kapi(), None) == (None, "LONG") and cagri == []


def test_134_k11_servis_quant_trendde_gunluk_bar_gecirir(monkeypatch):
    import ast

    from nihai.execution import live_predict_service as L
    agac = ast.parse(_oku("nihai/execution/live_predict_service.py"))
    fn = next(n for n in ast.walk(agac) if isinstance(n, ast.FunctionDef) and n.name == "_bar_context")
    cagri = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "generate_signal"]
    assert cagri and {k.arg for k in cagri[0].keywords} >= {"df_daily", "strategy_mode"}
    # günlük çerçeve günde bir çekilir; eksik çerçeve kısa süre saklanır
    say = {"n": 0}
    idx = pd.bdate_range("2025-01-01", periods=300)

    class Prov:
        def get_bars(self, s, i, lookback_bars):
            say["n"] += 1
            return pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=idx)

    svc = object.__new__(L.PredictionService)
    svc._provider, svc._gunluk_memo = Prov(), {}
    t = pd.Timestamp("2026-06-01 15:00")
    a, b = svc._gunluk_kapanmis("AAPL", t), svc._gunluk_kapanmis("AAPL", t)
    assert a is b and say["n"] == 1


def test_134_m31_nan_pwin_siralama_ve_nan_fiyat():
    s = _oku("nihai/execution/live_predict_service.py")
    assert "-_pwin_sirasi(r[\"pwin\"])" in s and "price = _sp if math.isfinite(_sp) and _sp > 0 else float(last_close)" in s


# =========================================================================== M32 / M33 / M34
def test_134_m32_iptal_edilen_is_cancelled_yazilir(monkeypatch, tmp_path):
    from nihai.web import lab_jobs as J
    monkeypatch.setattr(J, "JOBS_DIR", tmp_path)
    jid = "a" * 32
    (tmp_path / jid).mkdir()
    (tmp_path / jid / "request.json").write_text("{}", encoding="utf-8")
    J._IPTAL.add(jid)

    class Proc:
        def wait(self, timeout=None):
            return 1

    J._monitor(jid, Proc())
    assert json.loads((tmp_path / jid / "result.json").read_text(encoding="utf-8"))["status"] == "cancelled"
    assert jid not in J._IPTAL


def test_134_m32_bozuk_tier_json_500_vermez(monkeypatch, tmp_path):
    from nihai.web import api_operations as O
    (tmp_path / "tier_odak.json").write_text("{bozuk", encoding="utf-8")
    assert O._json_oku(tmp_path / "tier_odak.json") is None and O._json_oku(tmp_path / "yok.json") is None


def test_134_m33_config_nan_ve_pdt_donuk_degil(monkeypatch):
    import nihai.config as C
    assert C._parse_tiers("nan:1.0,2.0:nan,5.0:1.0") == ((5.0, 1.0),)
    monkeypatch.setenv("PDT_ENABLED", "false")
    assert C.Regulation().pdt_enabled is False
    monkeypatch.setattr(C, "INITIAL_EQUITY", float("nan"))
    sonuc = C.validate_config()
    hatalar = sonuc[0] if isinstance(sonuc, tuple) else sonuc.get("errors", sonuc)
    assert any("INITIAL_EQUITY" in str(h) for h in hatalar)


def test_134_m34_sinyal_kuyrugu_dogrusal_okuyucu_ve_mkdir():
    s = _oku("nihai/web/web_dashboard.py")
    assert "return tail_lines(file_path, max_lines) if file_path.exists() else []" in s
    assert "LOG_DIR.mkdir(parents=True, exist_ok=True)" in _oku("nihai/execution/screen.py")


# =========================================================================== K2 — pano XSS alıcıları
def test_134_k2_pano_kacis_ve_satir_ici_sembol_suzgeci():
    s = _oku("nihai/web/web_dashboard.html")
    assert "return String(text ?? '')" in s
    assert "${escapeHtml(e.event_type)}" in s and "${escapeHtml(String(e.rationale || '').slice(0, 90))}" in s
    assert "<span>${escapeHtml(message)}</span>" in s
    assert "(watchlistData.current || []).map(safeSym).filter(Boolean)" in s
    assert "const pos = safePos(_hamPos);" in s and "showConcept('${safeId(c.id)}')" in s


def test_134_k2_watchlist_sembol_karakter_kumesi(monkeypatch, tmp_path):
    from nihai.execution import watchlist as W
    monkeypatch.setattr(W, "WATCHLIST_FILE", tmp_path / "wl.json", raising=False)
    assert W.add("AAPL'); alert(1); ('") is False
    assert W._SEMBOL_RE.fullmatch("BRK.B") and not W._SEMBOL_RE.fullmatch("=1+1")


# =========================================================================== Tur-132 gerilemeleri
def test_134_h1_eksik_acilista_kapanistan_islem_ve_durdurmada_brut_tavan():
    from nihai.signals.quant_portfoy import Ayar, simule
    O = np.array([[100.0], [100.0], [np.nan], [20.0]])
    C = np.array([[100.0], [100.0], [20.0], [20.0]])
    W = np.array([[1.0], [0.0], [0.0], [0.0]])
    r = simule(O, C, W, Ayar(bant=0.0, maliyet=0.0))["r"]
    assert r[1] == pytest.approx(-0.8)                       # çöküş günü pozisyon kapanıştan çıkar → −%80
    O2 = np.array([[10.0, 10.0], [10.0, 10.0], [np.nan, 9.0], [np.nan, 8.0], [np.nan, 7.0]])
    C2 = np.array([[10.0, 10.0], [10.0, 10.0], [np.nan, 9.0], [np.nan, 8.0], [np.nan, 7.0]])
    W2 = np.array([[1.0, 1.0], [1.0, 1.0], [0.0, 2.0], [0.0, 2.0], [0.0, 2.0]])
    d = simule(O2, C2, W2, Ayar(bant=0.0, maliyet=0.0, brut_tavan=2.0))
    assert float(np.max(d["brut"][:2])) <= 2.0 + 1e-9


def test_134_h2_pin_ve_engel_odak_sinirini_bozmaz(monkeypatch, tmp_path):
    from nihai.execution import watchlist as W
    durum = {"symbols": [], "pins": ["PIN1", "PIN2", "PIN3"], "blocks": ["WIN1"], "meta": {}}
    monkeypatch.setattr(W, "_load", lambda: durum)
    monkeypatch.setattr(W, "_save_locked", lambda: None)
    W.replace(["WIN1", "WIN2", "WIN3", "ELIM1", "ELIM2"], focused_n=3)
    bol = W.partition(5)
    assert bol["focused"] == ["PIN1", "PIN2", "PIN3", "WIN2", "WIN3"] and "ELIM1" in bol["broad"]


def test_134_m5_yedek_seri_yol_durdurma_bayragina_bakar(monkeypatch):
    import threading

    from nihai.execution import auto_screener as A
    s = _oku("nihai/execution/auto_screener.py")
    import ast as _ast
    assert any(isinstance(n, _ast.If) and _ast.unparse(n.test) == "stop_event is not None and stop_event.is_set()"
               and any(isinstance(g, _ast.Break) for g in n.body) for n in _ast.walk(_ast.parse(s)))   # Tur-198 K1: AST
    ev = threading.Event()
    ev.set()
    assert ev.is_set() and A is not None


def test_134_h3_etkili_dolumda_adet_artamaz():
    s = _oku("nihai/execution/main.py").replace("\r\n", "\n")
    assert 'elif float(rc2.sizing.get("shares") or 0) > float(rc.sizing.get("shares") or 0):' in s


def test_134_h5_paired_brier_sifir_varyans_artigi():
    from nihai.ai.learning import paired_brier_t
    assert paired_brier_t([(0.5, 1)] * 6, [(0.3, 1)] * 6, kumeler=["a", "a", "b", "b", "c", "c"])[1] is None
    assert paired_brier_t([(0.5, 1)] * 6, [(0.3, 1)] * 6)[1] is None
    rng = np.random.default_rng(0)
    pa = [(float(p), int(y)) for p, y in zip(rng.uniform(0.3, 0.7, 50), rng.integers(0, 2, 50), strict=True)]
    assert paired_brier_t(pa, [(0.5, y) for _, y in pa])[1] is not None


def test_134_h6_tatil_acilisindan_hayalet_dolum_yok():
    s = _oku("research/coklu_piyasa.py")
    assert "ileri = ileri.where(gercek.shift(-1, fill_value=False) & gercek.shift(-2, fill_value=False))" in s


def test_134_m1_akis_bayat_kotasyon_ve_saglik(monkeypatch):
    from nihai.data import alpaca_stream_provider as A
    s = _oku("nihai/data/alpaca_stream_provider.py")
    assert "bid, ask = (0.0, 0.0) if kotasyon_bayat else (q.bid, q.ask)" in s
    assert "spread_measured=q.spread_measured and self.is_quote_healthy(q)[0])" in s
    assert "if not sym or not math.isfinite(price) or price <= 0:" in s
    assert A is not None


def test_134_m2_isinma_muhasebesi(monkeypatch):
    from nihai.ai import adaptive_calibration as AC
    from nihai.ai import calibration_loop as CL
    rng = np.random.default_rng(0)
    trip = [(datetime(2026, 6, 1, 10 + i // 20), float(rng.uniform(0.3, 0.7)), int(rng.integers(0, 2)))
            for i in range(120)]                                       # bar başına 20 eşzamanlı satır
    monkeypatch.setattr(CL, "_load_pairs", lambda kaynak, n: list(trip))
    d = AC.prequential_eval("pwin", "platt", warmup=25, refit_every=20, window=None, min_eval=1)
    assert d["n_warmup"] == 40 and d["n_warmup"] + d["n_eval"] == 120   # 25 → bar sınırı 40


def test_134_m3_carr_madan_derin_itm_alfa():
    from nihai.ai import advanced_math as am
    hp = {"kappa": 1.5, "theta": 0.04, "sigma": 0.3, "rho": -0.5, "v0": 0.04}
    p = am.carr_madan_fft_price(100.0, [0.2, 100.0], 0.02, 1.0, hp, alpha=2.9)
    assert p is None or abs(float(p[0]) - (100.0 - 0.2 * math.exp(-0.02))) < 0.05
    assert am._CM_ALFA_GUVENLI == 1.5


def test_134_m4_opsiyon_arsivi_datetime_gun(tmp_path):
    from nihai.data import option_archive as OA
    p = OA.write_rows([{"symbol": "SPY"}], day=datetime(2026, 12, 4, 10, 30), out_dir=tmp_path)
    assert p.name == "option_chain_2026-12-04.csv.gz"
    assert OA.read_day(datetime(2026, 12, 4, 10, 30), out_dir=tmp_path)


def test_134_m6_tv_nat_indeksi():
    from nihai.data.tv_provider import _naive_utc
    out = _naive_utc(pd.DatetimeIndex(["2026-12-04 15:00:00", pd.NaT]))
    assert len(out) == 2 and pd.isna(out[1])


# =========================================================================== Quant kütüphanesi (6. nesil)
def test_134_k4_sonsuz_sinir_ve_gecersiz_butce():
    from nihai.ai import portfolio as pf
    assert pf.hrp_weights([[0.04]], bounds=(np.array([0.0]), np.array([np.inf])), budget=2.0).tolist() == pytest.approx([2.0])
    w = pf._project_capped_simplex(np.array([0.3, 0.3]), np.zeros(2), np.full(2, np.inf), 1.0)
    assert np.allclose(w, [0.5, 0.5])
    assert pf.hrp_weights(np.eye(2), budget=float("nan")) is None
    assert pf.min_variance_weights(np.eye(2), bounds=(np.array([0.8, 0.8]), np.array([0.2, 0.2]))) is None
    assert pf.min_variance_weights(np.float64(1.0)) is None
    with pytest.raises(pf._GecersizKisit):                 # sarmalayıcının arkasındaki katman (NaN bütçe)
        pf._project_capped_simplex(np.array([0.5, 0.5]), np.zeros(2), np.ones(2), float("nan"))
    with pytest.raises(pf._GecersizKisit):                 # ulaşılmaz sonsuz alt sınır
        pf._resolve_bounds((np.array([np.inf, 0.0]), np.array([np.inf, 1.0])), 2)


def test_134_k5_black_litterman_monoton_nan_ve_olcek():
    from nihai.ai import portfolio as pf
    ci = np.array([[1e-7, 2e-8], [2e-8, 1e-7]])
    m = [pf.black_litterman(ci, [0.5, 0.5], views=[{"index": 0, "q": 0.001, "confidence": c}])["mu_bl"][0]
         for c in (0.9, 0.99, 0.999, 1.0)]
    assert all(b >= a - 1e-15 for a, b in zip(m, m[1:], strict=False))
    assert pf.black_litterman(np.eye(2), [0.5, 0.5], tau=float("nan")) is None
    assert pf.black_litterman(np.eye(2), [0.5, 0.5], delta=float("nan")) is None
    v = pf._build_bl_views([{"symbol": "A", "posterior": 0.55}], ["A"])
    assert v[0]["q"] == pytest.approx(0.005 / 252)


def test_134_h1q_almgren_tasmasi_ve_on_yuklu_limit():
    from nihai.ai import quant_math as qm
    r = qm.almgren_chriss_cost(q=1000, sigma=0.5, eta=1e-6, gamma_risk=1.0, t=10.0, n=100)
    assert r is not None and r["trajectory"][1] < 1.0          # anında (ön-yüklü) tasfiye, TWAP değil


def test_134_h2q_covar_tam_lp():
    from nihai.ai import quant_math as qm
    rng = np.random.default_rng(42)
    for _ in range(2):
        x = rng.normal(0.05, 0.02, size=100)
        y = -0.01 + 1.2 * x + rng.standard_t(df=3, size=100) * 0.015
    assert qm.covar(x, y, alpha=0.05)["beta_tail"] == pytest.approx(0.1923, abs=2e-3)


def test_134_h3q_kalman_negatif_varyans_ve_nan():
    from nihai.ai import quant_math as qm
    assert qm.kalman_beta([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], q=float("nan")) is None
    assert qm.kalman_beta([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], q=0.0) is None
    xt = 100000002.469134
    p1 = (1.0 - ((1.0 + 1e-18) * xt / (xt * xt * (1.0 + 1e-18) + 1e-2)) * xt) * (1.0 + 1e-18)
    x2 = math.sqrt((1e-2 - 1e-12) / abs(p1 + 1e-18))
    xs = np.array([xt, x2, 1.0, 1.0, 1.0])
    b = qm.kalman_beta(2.0 * xs + np.array([0.0, 0.01, 0.0, 0.0, 0.0]), xs, q=1e-18, r=1e-2)
    assert np.allclose(b, 2.0, atol=1e-3)


def test_134_h4q_negatif_faizde_amerikan_put_avrupa_alt_sinirinda():
    from nihai.ai import advanced_math as am
    from nihai.ai import quant_math as qm
    assert am.american_crank_nicolson(100, 100, -0.10, 0.05, 20.0) >= qm.bs_price(100, 100, 20.0, -0.10, 0.05, "p") - 1e-9


def test_134_h5q_nss_olcek_esdegiskenligi():
    from nihai.ai import quant_math as qm
    mats = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0])
    ys = np.array([4.35, 4.25, 4.05, 3.80, 3.85, 4.05, 4.35, 4.70, 5.25, 5.20])
    fp, fd = qm.nss_fit(mats, ys), qm.nss_fit(mats, ys / 100.0)
    assert (fp["tau1"], fp["tau2"]) == (fd["tau1"], fd["tau2"]) and fd["beta0"] * 100 == pytest.approx(fp["beta0"])


def test_134_h6q_h7q_ols_rank_ve_pin_birimi():
    from nihai.ai import microstructure as ms
    assert ms.kyle_lambda([1.0] * 10, [100.0] * 10) is None and ms.har_rv_fit([0.0004] * 35) is None
    rng = np.random.default_rng(1)
    p = 100.0 + np.cumsum(rng.normal(0, 0.5, 60))
    v = np.zeros(60)
    v[::3] = 10000.0
    assert ms.pin_from_bars(p, v)["unit"] == 100.0


def test_134_h8q_macro_tz_izgara_ve_bos_etf(monkeypatch):
    from nihai.data import alpaca_history as ah
    from nihai.data import macro_regime as mr
    s = mr._causal_ffill(pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2025-06-02", "2025-06-03"])),
                         pd.DatetimeIndex(["2025-06-02", "2025-06-03"], tz="UTC"), 5)
    assert s.tolist() == [1.0, 2.0]
    monkeypatch.setattr(ah, "_adjustment", lambda: "all")
    monkeypatch.setattr(ah, "get_history", lambda *a, **k: pd.DataFrame(
        {"close": [100.0]}, index=pd.DatetimeIndex(["2025-06-05"], tz="UTC")))
    assert mr.etf_proxies(since="2025-06-01", today=pd.Timestamp("2025-06-05"), fetch=False).empty
    monkeypatch.setattr(ah, "get_history", lambda *a, **k: pd.DataFrame(
        {"close": [100.0, 101.0]}, index=pd.DatetimeIndex(["2025-06-02", "2025-06-03"], tz="UTC")))
    monkeypatch.setattr(mr, "etf_indicators", lambda df: pd.DataFrame())   # boş, RangeIndex'li çıktı
    assert mr.etf_proxies(since="2025-06-01", today=pd.Timestamp("2025-06-05"), fetch=False).empty


def test_134_h9q_terminal_sifir_ozkaynak():
    from nihai.notifier.terminal_dashboard import _flat_panel
    from nihai.risk.risk_manager import PortfolioState
    assert _flat_panel(PortfolioState(equity=0.0, ath_equity=0.0, cash_balance=0.0, daily_pnl=0.0)) is not None


def test_134_m1q_m2q_m7q_quant_math_savunmaci():
    from nihai.ai import quant_math as qm
    assert qm.var_cornish_fisher(np.array([-0.05, -0.05, -0.05, -0.05 + 1e-17])) == pytest.approx(0.05)
    x = np.arange(50, dtype=float)
    assert qm.tail_dependence(x, x, q=0.01) is None and qm.tail_dependence([1.0] * 50, [1.0] * 50, q=0.1) is None
    assert qm.tail_dependence(x, x, q=0.05) == {"lower": 1.0, "upper": 1.0, "n": 50}
    assert qm.classify_regime(np.full(80, 100.0))["vol_bucket"] == "mid"
    assert qm.pca_risk(np.ones((10, 3))) is None and qm.ewma_cov(np.full((5, 2), 1e200)) is None
    assert qm.sharpe([0.01, 0.02], rf=float("nan")) is None and qm.sharpe([0.01, 0.02], ppy=float("inf")) is None
    assert qm.calmar([1000.0, -0.1], ppy=252) is None and qm.bs_price(100, 100, 1.0, -1000.0, 0.2) is None
    assert qm.bs_price(100, 100, 1e-320, 0.05, 1e-200) is None
    assert qm.copula_tail_dependence("gaussian", {"rho": "bad"}) is None
    assert qm.kelly_continuous(1e300, 1e-300) == 0.0
    assert qm.bs_price(100, 100, 1, 0.05, 0.2) == pytest.approx(10.4506, abs=1e-3)


def test_134_m3p_m4p_m5p_m8p_portfoy_orta():
    from nihai.ai import advanced_math as am
    from nihai.ai import portfolio as pf
    assert pf._turnover_cost(["NEW1", "NEW2"], np.array([0.5, 0.5]), {"OLD1": 0.5, "OLD2": 0.5}, 10.0) == \
        pytest.approx(0.002)
    df = pd.DataFrame({"A": np.linspace(100, 110, 50), "B": np.linspace(50, 55, 50)},
                      index=pd.bdate_range("2024-01-01", periods=50))
    df.iloc[10, 0] = np.inf
    cols, arr = pf._normalize_panel(df, ["A", "B"])
    assert np.isfinite(arr).all() and len(arr) == 49
    cov = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]])
    w = pf.max_diversification_weights(cov, bounds=(np.full(3, -1.0), np.full(3, 1.0)), budget=0.0)
    # Tur-157 (BULGU-157-K5): dolar-nötr DR ölçüsü |w|·σ (`diversification_ratio` ile aynı; işaretli pay eşit oynaklıkta 0)
    assert (np.abs(w) @ np.sqrt(np.diag(cov))) / math.sqrt(w @ cov @ w) > 0.4
    c2 = np.array([[0.04, 0.01], [0.01, 0.09]])
    assert pf.multi_asset_kelly([0.01, 0.02], c2, fraction=float("nan")) is None
    assert pf.multi_asset_kelly([0.01, 0.02], c2, fraction=-0.25) is None
    assert pf.vol_target_scale([0.5, 0.5], c2, max_leverage=-1.0) is None
    assert pf.bayesian_kelly(60, 40, fraction=-1.0) is None and pf.bayesian_kelly(60, 40, prior_a=float("nan")) is None
    assert am.qp_solve(np.eye(2), np.zeros(2), lb=[np.nan, 0.0], ub=[1.0, 1.0]) is None


def test_134_m6q_dst_karisik_ofset_ve_kesirli_slot():
    from nihai.ai import microstructure as ms
    idx = ["2025-03-07 09:30:00-05:00", "2025-03-07 10:00:00-05:00", "2025-03-10 09:30:00-04:00",
           "2025-03-10 10:00:00-04:00"]
    assert ms._intraday_data(idx, [10, 20, 30, 40], index_tz="America/New_York", agg="sum", slot_minutes=30,
                             session_tz="America/New_York", session_open="09:30", session_close="16:00",
                             min_days=1) is not None
    ts, vals = [], []
    for d in pd.bdate_range("2025-06-02", periods=6):
        t0 = pd.Timestamp(f"{d.date()} 09:30:00", tz="America/New_York")
        for k in range(90):
            ts.append(t0 + pd.Timedelta(seconds=20 * k))
            vals.append(100.0 + (k % 5) + d.day)
    assert ms.intraday_anomaly(ts, vals, index_tz="America/New_York", slot_minutes=30, min_days=5) is not None


def test_134_m9_destek_moduller():
    s = _oku("nihai/data/macro_regime.py")
    assert 'pce_bas = min(pd.Timestamp("2010-01-01"), pd.Timestamp(since) - pd.DateOffset(months=14))' in s
    assert 'raise ValueError("SIP/IEX ortak bar yok' in _oku("nihai/data/data_capabilities.py")
    assert "_gen = 0.8 * float(np.median(_ara))" in _oku("nihai/notifier/chart_render.py")
    from tools.pano_i18n import _JS
    assert _JS("`G\\u00fcnl\\u00fck ${x}`").calis()[0][0].startswith("Günlük")


def test_134_m29_kalibrasyon_seridi_ust_duzey_brier(monkeypatch):
    from nihai.ai import adaptive_calibration as AC
    from nihai.ai import calibration_loop as CL
    from nihai.ai import observatory as OB
    monkeypatch.setattr(CL, "load_calibrators", lambda: {"pwin": {"durum": "KAYITLI", "brier_cal": 0.2490}})
    monkeypatch.setattr(AC, "load_artifact", lambda: {})
    assert "pwin=KAYITLI(B 0.2490)" in OB.calibration_line()
