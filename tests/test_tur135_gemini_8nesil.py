"""Tur-135 — Gemini'nin 5 Aralık 09:48 "8. nesil kırmızı takım" denetiminin (24 bulgu: 6 K · 9 Y · 9 M) kilitleri.

Her test Gemini'nin minimal yeniden üretimini düzeltme sonrası davranışa bağlar; düzeltme geri alınırsa kırmızı verir
(mutasyon koşucusu `scratchpad/t135/mutasyon135.py`). Ağ yok; tüm yan etkiler tmp_path altında. Canlı state.json'a
yazan bir yol YOK (8. nesil denetimi tam bu yoldan canlı veriye 3 sentetik pozisyon yazmıştı — bkz. 8E-1).
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

KOK = Path(__file__).resolve().parents[1]


def _oku(yol: str) -> str:
    return (KOK / yol).read_bytes().decode("utf-8-sig")


def _istemci():
    from fastapi.testclient import TestClient

    from nihai.web.web_dashboard import app
    return TestClient(app)


def _istek(yol: str, yontem: str = "GET", basliklar: dict[str, str] | None = None, istemci: str = "7.7.7.7"):
    from starlette.requests import Request
    return Request({"type": "http", "method": yontem, "path": yol, "query_string": b"", "root_path": "",
                    "scheme": "http", "server": ("testserver", 80), "client": (istemci, 1234),
                    "headers": [(k.lower().encode(), v.encode()) for k, v in (basliklar or {}).items()]})


# =========================================================================== 8K-1 — yan etkili GET CSRF
def test_135_8k1_yan_etkili_get_capraz_koken_reddedilir(monkeypatch):
    from nihai.web import web_dashboard as wd
    monkeypatch.setattr(wd, "WEB_TOKEN", "")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("powershell")))
    c = _istemci()
    for h in ({"Sec-Fetch-Site": "cross-site"}, {"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "same-site"}):
        r = c.get("/api/system/watchdogs", headers=h)
        assert r.status_code == 403 and r.json()["reason"] == "CAPRAZ_KOKEN", h
    r = c.get("/api/predictions/accuracy", headers={"Sec-Fetch-Site": "cross-site"})   # resolve varsayılan AÇIK
    assert r.status_code == 403
    # aynı köken / adres çubuğu (none) / tarayıcı dışı istemci geçer; yan etkisiz GET çapraz da serbest
    for h in ({"Sec-Fetch-Site": "same-origin"}, {"Sec-Fetch-Site": "none"}, {}):
        assert wd._csrf_red(_istek("/api/system/watchdogs", basliklar=h)) is None, h
    assert wd._csrf_red(_istek("/api/status", basliklar={"Sec-Fetch-Site": "cross-site"})) is None


# =========================================================================== 8K-2 — istek_yetkili kâhini
def test_135_8k2_istek_yetkili_kilidi_ve_sayaci_kullanir(monkeypatch):
    from nihai.web import web_dashboard as wd
    monkeypatch.setattr(wd, "WEB_TOKEN", "dogru-token")
    wd._auth_fails.clear()
    try:
        assert wd.istek_yetkili(_istek("/api/ai/brief", istemci="5.5.5.5")) is False        # boş token
        assert "5.5.5.5" not in wd._auth_fails                                               # sayılmaz
        for _ in range(wd._AUTH_FAIL_MAX):
            assert wd.istek_yetkili(_istek("/api/ai/brief", basliklar={"X-Auth-Token": "yanlis"},
                                           istemci="5.5.5.5")) is False
        assert wd._auth_fails["5.5.5.5"][0] == wd._AUTH_FAIL_MAX                              # her deneme sayıldı
        # kilitli IP'den DOĞRU token da reddedilir (eskiden anında kabul — kâhin)
        assert wd.istek_yetkili(_istek("/api/ai/brief", basliklar={"X-Auth-Token": "dogru-token"},
                                       istemci="5.5.5.5")) is False
        assert wd.istek_yetkili(_istek("/api/ai/brief", basliklar={"X-Auth-Token": "dogru-token"},
                                       istemci="6.6.6.6")) is True
        # token kapalıyken çapraz tarayıcı isteği soğuk önbellekte üretim tetikleyemez
        monkeypatch.setattr(wd, "WEB_TOKEN", "")
        assert wd.istek_yetkili(_istek("/api/tearsheet", basliklar={"Sec-Fetch-Site": "cross-site"})) is False
        assert wd.istek_yetkili(_istek("/api/tearsheet", basliklar={"Sec-Fetch-Site": "same-origin"})) is True
    finally:
        wd._auth_fails.clear()


# =========================================================================== 8K-3 / 8M-3 — taşma ve sonlu JSON
def test_135_8k3_open_position_fiyat_tavani_400(monkeypatch):
    from nihai.web import web_dashboard as wd
    monkeypatch.setattr(wd, "_yazma_oturumu", _sahte_oturum)          # kapı düşse bile canlı state'e dokunmaz
    monkeypatch.setattr(wd, "_islem_saglayici", lambda: SimpleNamespace(get_quote=lambda s: None))
    c = _istemci()
    for govde in ({"price": 1e305, "stop": 0, "target": 0}, {"price": -100, "stop": 0, "target": 0}):
        r = c.post("/api/open-position", json={"symbol": "BOOM", "asset_type": "stock", "side": "LONG",
                                               "quantity": 10000, **govde})
        assert r.status_code == 400 and "price" in r.json()["detail"], govde
    r = c.post("/api/update-position-limits", json={"symbol": "AAPL", "asset_type": "stock", "stop": 1e305,
                                                    "target": 0})
    assert r.status_code == 400


def test_135_8k3_sonlu_olmayan_yanit_500_yerine_null(monkeypatch):
    from nihai.web import web_dashboard as wd
    assert wd.app.router.default_response_class is wd._SonluJSONResponse
    assert wd._SonluJSONResponse({"a": float("inf"), "b": [float("nan"), 1.0]}).body == b'{"a":null,"b":[null,1.0]}'
    monkeypatch.setattr(wd, "parse_trade_log", lambda: {"stats": {"total_pnl": float("inf")}, "trades": [],
                                                        "equity_curve": []})
    r = _istemci().get("/api/trades")
    assert r.status_code == 200 and r.json()["stats"]["total_pnl"] is None


def test_135_8m3_trades_toplam_tasmasi_ve_seri_inf(monkeypatch, tmp_path):
    from nihai.web import web_dashboard as wd
    (tmp_path / "trades.csv").write_text("exit_time,symbol,realized_pnl,entry_time\n2026-06-01T10:00,A,1e308,x\n"
                                         "2026-06-02T10:00,B,1e308,x\n", encoding="utf-8")
    monkeypatch.setattr(wd, "DATA_DIR", tmp_path)
    t = wd.parse_trade_log()
    assert t["stats"]["total_pnl"] is None
    json.dumps(t, allow_nan=False)
    s = pd.Series([1.0, float("inf"), float("-inf"), 2.0], index=pd.date_range("2026-01-01", periods=4, freq="D"))
    assert len(wd._series_payload(s)) == 2 and len(wd._hist_payload(s)) == 2


# =========================================================================== 8M-2 — open-position girdi boşlukları
@contextmanager
def _sahte_oturum():
    def patla(*a, **k):
        raise AssertionError("pozisyon açıldı / kaydedildi")
    yield SimpleNamespace(save=patla), SimpleNamespace(), SimpleNamespace(open_from_signal=patla), False


@pytest.mark.parametrize("govde,kod,metin", [
    ({"asset_type": "stock", "side": "LONG", "quantity": True, "price": 10, "stop": 9, "target": 12}, 422, None),
    ({"asset_type": "option", "side": "LONG", "quantity": 1, "price": 5, "stop": 0, "target": 0, "expiry": "2026-1-1",
      "strike": 100, "option_type": "c"}, 400, "ISO"),
    ({"asset_type": "option", "side": "LONG", "quantity": 1, "price": 5, "stop": 9999, "target": 0,
      "expiry": "2027-01-15", "strike": 100, "option_type": "c"}, 400, "Stop"),
    ({"asset_type": "option", "side": "LONG", "quantity": 1, "price": 5, "stop": 0, "target": 1,
      "expiry": "2027-01-15", "strike": 100, "option_type": "c"}, 400, "Hedef"),
    ({"asset_type": "stock", "side": "SHORT", "quantity": 1, "price": 10, "stop": 12, "target": 11}, 400, "Hedef"),
    ({"asset_type": "stock", "side": "LONG", "quantity": 1, "price": 10, "stop": 9, "target": 12, "strike": -50},
     400, "strike"),
])
def test_135_8m2_open_position_girdi_bosluklari(monkeypatch, govde, kod, metin):
    from nihai.web import web_dashboard as wd
    monkeypatch.setattr(wd, "_yazma_oturumu", _sahte_oturum)
    monkeypatch.setattr(wd, "_islem_saglayici", lambda: SimpleNamespace(get_quote=lambda s: None))
    r = _istemci().post("/api/open-position", json={"symbol": "AAPL", **govde})
    assert r.status_code == kod, r.text
    if metin:
        assert metin in r.json()["detail"]


def test_135_8m2_hisse_pozisyonuna_opsiyon_alani_yazilmaz(monkeypatch):
    from nihai.web import web_dashboard as wd
    acilan = {}

    @contextmanager
    def oturum():
        yield SimpleNamespace(save=lambda: None), SimpleNamespace(), SimpleNamespace(
            open_from_signal=lambda **k: acilan.update(k)), False
    monkeypatch.setattr(wd, "_yazma_oturumu", oturum)
    monkeypatch.setattr(wd, "_islem_saglayici", lambda: SimpleNamespace(get_quote=lambda s: None))
    r = _istemci().post("/api/open-position", json={"symbol": "AAPL", "asset_type": "stock", "side": "LONG",
                                                    "quantity": 2, "price": 10, "stop": 9, "target": 12,
                                                    "strike": 50, "expiry": "2027-01-15", "option_type": "c"})
    assert r.status_code == 200 and acilan["strike"] is None and acilan["expiry"] is None


# =========================================================================== 8Y-2 / 8Y-3 — GET listesi, tearsheet
def test_135_8y2_quant_aileler_token_arkasinda():
    from nihai.web import web_dashboard as wd
    assert wd._GET_YAN_ETKI["/api/quant/aileler"] == (None, True)


def test_135_8y3_tearsheet_ayni_koken_cercevelenir_csp_alir(monkeypatch, tmp_path):
    from nihai.web import tearsheet as ts
    from nihai.web import web_dashboard as wd
    monkeypatch.setattr(wd, "WEB_TOKEN", "")
    yol = tmp_path / "ts.html"
    yol.write_text("<html><body>ok</body></html>", encoding="utf-8")
    monkeypatch.setattr(ts, "TEARSHEET_HTML", yol)
    c = _istemci()
    r = c.get("/api/tearsheet")
    assert r.status_code == 200 and r.headers["X-Frame-Options"] == "SAMEORIGIN"
    csp = r.headers["Content-Security-Policy"]
    assert "frame-ancestors 'self'" in csp and "default-src 'none'" in csp and "script-src" not in csp
    assert c.get("/metrics").headers["X-Frame-Options"] == "DENY"


# =========================================================================== 8Y-4 / 8E-1 — state.json
def test_135_8y4_bomlu_state_portfoyu_sifirlamaz(tmp_path):
    from nihai.execution.state import StateStore
    yol = tmp_path / "state.json"
    st = StateStore(yol)
    st.load_or_init(100_000.0)
    st.loss_history = [{"symbol": "AAPL", "date": "2026-06-01", "loss": -5.0}]
    st.save()
    yol.write_bytes(b"\xef\xbb\xbf" + yol.read_bytes())
    st2 = StateStore(yol)
    st2.load_or_init(1.0)                         # okunamasaydı özkaynak 1,0 ve defter boş başlardı
    assert len(st2.loss_history) == 1 and st2.portfolio.equity == 100_000.0


def test_135_8e1_state_yolu_cagri_aninda_cozulur(monkeypatch, tmp_path):
    import nihai.execution.state as S
    monkeypatch.setattr(S, "STATE_FILE", tmp_path / "x.json")
    assert S.StateStore().path == tmp_path / "x.json"


# =========================================================================== 8Y-1 — .env / watchdog paritesi
_ENV_VAKALARI = {
    "duz": "WEB_TOKEN=abc123\n", "yorum": "WEB_TOKEN=secret123 # comment\n",
    "tirnak_yorum": 'WEB_TOKEN="secret123" # comment\n', "yinelenen": "WEB_TOKEN=old_tok\nWEB_TOKEN=new_tok\n",
    "ic_tirnak": "WEB_TOKEN=\"abc'def'\"\n", "export": "export WEB_TOKEN=exp_tok\n",
    "bos_yorum": 'WEB_TOKEN="" # disabled\n', "tek_tirnak": "WEB_TOKEN='a#b c'\n", "kacis": 'WEB_TOKEN="a\\"b"\n',
    "hash_bitisik": "WEB_TOKEN=a#b\n", "bom": "﻿WEB_TOKEN=bom_secret\n",
}


def test_135_8y1_config_dotenv_bom_okur():
    assert 'load_dotenv(encoding="utf-8-sig")' in _oku("nihai/config.py")


@pytest.mark.skipif(shutil.which("powershell.exe") is None, reason="PowerShell yok")
def test_135_8y1_watchdog_token_ayristiricisi_dotenv_ile_ayni(tmp_path):
    from dotenv import dotenv_values
    fn = re.search(r"function Get-WebToken \{.*?\n\}", _oku("predict-watchdog.ps1"), re.S).group(0)
    fn = fn.replace("$PSScriptRoot", "$global:TESTKOK")         # fonksiyon kapsamı otomatik değişkeni gölgeler
    satirlar = []
    beklenen = {}
    for ad, metin in _ENV_VAKALARI.items():
        d = tmp_path / ad
        d.mkdir()
        (d / ".env").write_bytes(metin.encode("utf-8"))
        beklenen[ad] = dotenv_values(d / ".env", encoding="utf-8-sig").get("WEB_TOKEN") or ""
        satirlar.append(f"$global:TESTKOK = '{d}'; Write-Output ('{ad}=<' + (Get-WebToken) + '>')")
    betik = tmp_path / "t.ps1"
    betik.write_text(fn + "\n$env:WEB_TOKEN = $null\n[Console]::OutputEncoding = [Text.Encoding]::UTF8\n"
                     + "\n".join(satirlar) + "\n", encoding="utf-8-sig")
    r = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(betik)],
                       capture_output=True, text=True, encoding="utf-8", timeout=120)
    ps = dict(re.findall(r"^(\w+)=<(.*)>$", r.stdout, re.M))
    assert ps == beklenen, r.stderr


# =========================================================================== 8Y-5 — tahmin servisi NaN
def test_135_8y5_tahmin_servisi_sonlu_olmayan_alanlar():
    from nihai.execution import live_predict_service as L
    from nihai.signals.strategy import Signal, SignalAction
    sig = Signal(SignalAction.LONG, "AAPL", 100.0, 95.0, 110.0, ["T"], 2.0, 2.0)
    sig.metadata = {"strategy": "TA", "meta_p_win": float("nan")}
    assert L._signal_pwin(sig, None, None) == (None, "LONG")
    wait = Signal(SignalAction.WAIT, "AAPL", 100.0, 0.0, 0.0, ["T"], 0.0, 0.0)
    wait.metadata = {"meta_p_win": float("inf")}
    assert L._signal_pwin(wait, None, None)[0] is None
    assert L._sonlu_ya_da_sifir(float("nan")) == 0.0 and L._sonlu_ya_da_sifir(None) == 0.0
    assert L._sonlu_ya_da_sifir(2.5) == 2.5
    s = _oku("nihai/execution/live_predict_service.py")
    assert '"stop": _sonlu_ya_da_sifir(sig.stop)' in s and '"quality": _sonlu_ya_da_sifir(sig.quality_score)' in s


# =========================================================================== 8M-4 — audit zinciri kenarları
def test_135_8m4_audit_zinciri_kenar_durumlari(tmp_path):
    from nihai import audit_chain as A
    yol = tmp_path / "z.jsonl"
    A.append({"a": 1}, yol)
    A.append({"a": 2}, yol)
    satirlar = yol.read_text(encoding="utf-8").splitlines()
    k = json.loads(satirlar[0])
    k["seq"] = False                                      # False == 0 → eskiden ok=True
    k["hash"] = A._digest(A.GENESIS, A._canonical({x: k[x] for x in ("ts", "seq", "prev", "payload")}))
    yol.write_text(A._canonical(k) + "\n", encoding="utf-8")
    assert A.verify(yol)["reason"] == "SEQ_UYUSMUYOR"
    # boşluk-yalnız dosya: verify ok ↔ append de çalışır
    b = tmp_path / "bos.jsonl"
    b.write_text("   \n\n", encoding="utf-8")
    assert A.verify(b)["ok"] and A.append({"x": 1}, b) is not None and A.verify(b)["n"] == 1
    # boş satırlardan sonra bozuk satır: broken_at DOSYA satırı
    c = tmp_path / "c.jsonl"
    c.write_text("\n\n\n{bozuk\n", encoding="utf-8")
    assert A.verify(c)["broken_at"] == 3
    # olmayan yolda mühür diske dokunmaz
    yok = tmp_path / "alt" / "zincir.jsonl"
    d = A.seal(yok)
    assert d["merkle_root"] is None and not (tmp_path / "alt").exists()


# =========================================================================== 8M-5 — api_lab Content-Type
def test_135_8m5_operator_request_medya_turu_harf_duyarsiz():
    from nihai.web.api_lab import operator_request
    for ct in ("Application/JSON", "application/json ; charset=utf-8"):
        operator_request(_istek("/api/jobs/x/cancel", "POST", {"Content-Type": ct}))      # 415 atmamalı
    with pytest.raises(Exception, match="application/json"):
        operator_request(_istek("/api/jobs/x/cancel", "POST", {"Content-Type": "text/plain"}))


# =========================================================================== 8M-1 — XSS alıcıları
def test_135_8m1_watchlist_remove_ve_portfoy_sembolu(monkeypatch, tmp_path):
    import nihai.execution.watchlist as W
    from nihai.web import api_quant as aq
    monkeypatch.setattr(W, "WATCHLIST_FILE", tmp_path / "wl.json")
    monkeypatch.setattr(aq, "_ohlc", lambda *a, **k: None)              # kapı düşse bile ağa çıkmaz
    for kotu in ("<img src=x onerror=alert(1)>", "   "):
        with pytest.raises(ValueError):
            W.remove(kotu, block=True)
    veri, hata = aq._symbol_panel("<img src=x onerror=alert(1)>,AAPL", "1d", 100)
    assert veri is None and "Geçersiz sembol" in json.dumps(hata, ensure_ascii=False)
    html = _oku("nihai/web/web_dashboard.html")
    for parca in ("${escapeHtml(sec)}: ${count}/${limit}", '<span class="reason-chip">${escapeHtml(r)}</span>',
                  "names.map(s => `<th>${escapeHtml(s)}</th>`)", "<b>${escapeHtml(mst.merkez || '—')}</b>",
                  "kv('Kaynak', escapeHtml(ev.source || '—'))"):
        assert parca in html, parca
    assert html.count("<option value=\"${escapeHtml(e)}\"") == 2


def test_135_y35_csv_boslukla_baslayan_formul():
    from nihai.tax_report import csv_guvenli
    s = csv_guvenli({"a": " =1+1", "b": "\n=1+1", "c": "AAPL", "d": -5.0, "e": "  @SUM(A1)"})
    assert s["a"] == "' =1+1" and s["b"] == "'\n=1+1" and s["c"] == "AAPL" and s["d"] == -5.0
    assert s["e"].startswith("'")


# =========================================================================== 8K-4 — Black-Litterman
def test_135_8k4_bl_tekil_kovaryansta_ters_isaret_yok():
    from nihai.ai import portfolio as pf
    cov = np.array([[0.04, 0.04], [0.04, 0.04]])
    d = pf.black_litterman(cov, np.array([0.5, 0.5]), [{"index": 0, "q": 0.01, "confidence": 0.5}], tau=0.05,
                           delta=2.5)
    mu, onsel = d["mu_bl"], d["pi"]
    assert mu[0] == pytest.approx(mu[1], abs=1e-12)               # ρ = 1 → iki varlık aynı yöne
    assert 0.01 < mu[0] < onsel[0]                               # görüşe doğru, onu aşmadan
    assert np.all(np.diag(d["cov_bl"]) <= np.diag(cov) * 1.05 + 1e-15)   # posterior ≤ önsel (Bayes)
    # tam rank: kesinlik biçimiyle (eski formül) özdeş
    rng = np.random.default_rng(3)
    a = rng.normal(size=(60, 4)) * 0.01
    cov4 = np.cov(a, rowvar=False)
    w = np.full(4, 0.25)
    v = [{"index": 1, "q": 0.002, "confidence": 0.7}, {"index": 3, "q": -0.001, "confidence": 0.4}]
    d4 = pf.black_litterman(cov4, w, v, tau=0.05, delta=2.5)
    P = np.zeros((2, 4))
    P[0, 1] = P[1, 3] = 1.0
    ts_ = 0.05 * cov4
    gv = np.array([0.05 * cov4[1, 1], 0.05 * cov4[3, 3]])
    om = np.diag((1 / np.array([0.7, 0.4]) - 1) * gv)
    M = np.linalg.inv(np.linalg.inv(ts_) + P.T @ np.linalg.inv(om) @ P)
    pi = 2.5 * cov4 @ w
    assert np.allclose(d4["mu_bl"], M @ (np.linalg.inv(ts_) @ pi + P.T @ np.linalg.inv(om) @ np.array([0.002, -0.001])),
                       rtol=1e-8, atol=1e-14)
    assert np.allclose(d4["cov_bl"], cov4 + M, rtol=1e-8, atol=1e-16)


# =========================================================================== 8Y-8 / 8M-7 — portföy kenarları
def test_135_8y8_max_div_kisa_yalniz_ve_karma_sinir():
    from nihai.ai import portfolio as pf
    cov = np.diag([0.04, 0.09, 0.16])
    std = np.sqrt(np.diag(cov))
    w = pf.max_diversification_weights(cov, bounds=(np.full(3, -1.0), np.zeros(3)), budget=-1.0)
    dr = float(np.abs(w) @ std) / math.sqrt(w @ cov @ w)
    assert w.sum() == pytest.approx(-1.0) and dr > 1.7                     # eskiden [−0, −0, −1], DR 1,0
    w0 = pf.max_diversification_weights(cov, bounds=(np.array([-0.5, -0.5, 0.0]), np.ones(3)), budget=0.0)
    assert w0.sum() == pytest.approx(0.0, abs=1e-9) and float(np.abs(w0).max()) > 0.1   # eskiden ~1e-13


def test_135_8y8_simpleks_bounds_mu_kenarlari():
    from nihai.ai import portfolio as pf
    w = pf._project_capped_simplex(np.zeros(3), np.array([-100.0, -100.0, 0.0]), np.array([-100.0, -100.0, np.inf]),
                                   0.0)
    assert w.sum() == pytest.approx(0.0, abs=1e-6) and w[2] == pytest.approx(200.0)
    cov = np.eye(2) * 0.04
    assert pf.min_variance_weights(cov, bounds=(np.zeros(3), np.ones(3))) is None          # ValueError değil
    assert pf.max_sharpe_weights(0.1, cov) is None and pf.multi_asset_kelly(np.float64(0.1), cov) is None
    assert pf.max_sharpe_weights(np.array([0.1, 0.05]), cov, rf=float("nan")) is None


def test_135_8m7_ciro_bl_delta_ppy():
    from nihai.ai import portfolio as pf
    assert pf._turnover_cost(["A"], np.array([1.0]), {"A": None, "B": float("nan")}, 10.0) == pytest.approx(1e-3)
    assert pf._turnover_cost(["A"], np.array([1.0]), {"A": 0.0}, float("nan")) == 0.0
    assert pf._turnover_cost(["A"], np.array([1.0]), {"A": 0.0}, float("inf")) == 0.0
    assert pf.black_litterman(np.eye(2) * 0.04, np.array([0.5, 0.5]), delta=-2.5) is None
    v = pf._build_bl_views([{"symbol": "A", "posterior": 0.7}], ["A"], ppy=float("inf"))
    assert v and v[0]["q"] != 0.0


# =========================================================================== 8Y-9 — Almgren / Kalman taşma
def test_135_8y9_almgren_ve_kalman_tasma():
    from nihai.ai import quant_math as qm
    assert qm.almgren_chriss_cost(1000, 1e200, 1e-6, 1e-6, 1.0, 10) is None              # OverflowError yok
    d = qm.almgren_chriss_cost(1000, 1.0, 1e-10, 1e308, 1.0, 10)
    assert d["trajectory"] == [1000.0] + [0.0] * 10 and d["risk_adjusted_cost"] is None   # anında tasfiye
    assert qm.almgren_chriss_cost(1e200, 0.3, 0.1, 1e-6, 1.0, 10) is None
    olagan = qm.almgren_chriss_cost(1000, 0.3, 0.1, 1e-6, 1.0, 10)
    assert olagan is not None and math.isfinite(olagan["risk_adjusted_cost"])
    assert qm.kalman_beta([1, 1, 1], [1e160, 1, 1], q=1e200, r=1e-4) is None


# =========================================================================== 8M-6 — Crank-Nicolson
def test_135_8m6_crank_nicolson_r0_ve_kucuk_sigma():
    from nihai.ai import advanced_math as am
    from nihai.ai import quant_math as qm
    assert am.american_crank_nicolson(150, 100, 0.0, 0.8, 5.0) == pytest.approx(qm.bs_price(150, 100, 5.0, 0.0, 0.8,
                                                                                               "p"), rel=1e-12)
    assert abs(am.american_crank_nicolson(100, 100, 0.05, 0.005, 1.0) - 0.0091) < 0.01      # eski 0,2641
    assert abs(am.american_crank_nicolson(100, 100, 0.05, 0.2, 1e-4) - 0.0796) < 1e-3       # eski 0,2631
    # Tur-157 (BULGU-157-K3): dar ızgara artık her σ√T'de (sınırdaki +%28 sıçrama kapandı) → CRR 6,0902'ye daha yakın
    assert abs(am.american_crank_nicolson(100, 100, 0.05, 0.2, 1.0) - 6.0902) < 0.004
    assert "r < 0 (ya da temettü q > 0) iken Amerikan call'un" in _oku("nihai/ai/advanced_math.py")


# =========================================================================== 8K-5 — quant_portfoy.simule
def test_135_8k5_eksik_kapanis_sahte_iflas_uretmez():
    from nihai.signals import quant_portfoy as QP
    O = np.array([[100.0], [100.0], [50.0], [50.0]])
    C = np.array([[100.0], [100.0], [np.nan], [50.0]])
    W = np.full((4, 1), -1.0)
    s = QP.simule(O, C, W, QP.Ayar(maliyet=0.0, bant=0.0))
    assert np.allclose(s["r"], [0.0, 0.5, 0.0])                           # eskiden [0, −1, 0] (sahte iflas)


def test_135_8k5_tampon_sonrasi_brut_tavan_asilmaz():
    from nihai.signals import quant_portfoy as QP
    O = C = np.full((4, 2), 100.0)
    W = np.array([[1.6, 0.4], [1.2, 0.8], [1.2, 0.8], [1.2, 0.8]])
    s = QP.simule(O, C, W, QP.Ayar(maliyet=0.0, bant=0.25, brut_tavan=2.0))
    assert float(s["brut"].max()) <= 2.0 + 1e-9                          # eskiden 2,10


# =========================================================================== 8M-9 / 8M-8
def test_135_8m9_paired_brier_ve_platt_nan():
    from nihai.ai.learning import paired_brier_t
    from research import tur120_p18 as P
    a = [(0.7, 1), (0.6, 0), (float("nan"), 1), (0.8, 1)]
    b = [(0.5, 1), (0.5, 0), (0.5, 1), (0.5, 1)]
    fark, t = paired_brier_t(a, b)
    assert fark is not None and math.isfinite(fark) and t is not None and math.isfinite(t)
    fark_k, _ = paired_brier_t(a, b, kumeler=[1, 1, 2, 2])
    assert fark_k == pytest.approx(fark)
    rng = np.random.default_rng(0)
    m = rng.normal(size=300)
    y = (rng.random(300) < 1 / (1 + np.exp(-m))).astype(float)
    m[5], y[7] = np.nan, np.inf
    aa, bb = P.platt_fit(m, y)
    assert math.isfinite(aa) and math.isfinite(bb)


def test_135_8m8_windows_nul_ve_sondaki_nokta():
    from nihai.data.yol_guvenligi import guvenli_sembol
    for kotu in ("NUL", "nul", "FOO.", "BTC/NUL"):
        with pytest.raises(ValueError):
            guvenli_sembol(kotu, slash="/" in kotu)
    assert guvenli_sembol("CON") == "CON" and guvenli_sembol("PRN") == "PRN" and guvenli_sembol("BRK.B") == "BRK.B"


# =========================================================================== 8Y-7 — tur133 backtest
def test_135_8y7_ozet_yaz_olculemedi_ve_eksik_denetim(tmp_path):
    from research import tur133_backtest as B
    out = {"n": 1, "gun": 1, "ilk_gun": "a", "son_gun": "b", "sembol": 1, "auc": {}, "R": {}, "H": {}, "V": {},
           "kurallar": {"R3": {"hukum": "OLCULEMEDI", "deger": None, "yuzdelik": None}}}
    assert "OLCULEMEDI" in B.ozet_yaz(out)
    import hashlib
    p = np.array([0.4, 0.6], dtype=np.float32)
    np.save(tmp_path / "p_bt.npy", p)
    (tmp_path / "tahmin.json").write_text(json.dumps({"md5_p_bt": hashlib.md5(p.tobytes()).hexdigest(),
                                                       "d_denetim_tam": {}, "kalibrator": None}), encoding="utf-8")
    np.savez(tmp_path / "bt.npz", y=np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="d_denetim_tam"):
        B.backtest(tmp_path, tmp_path / "bt.npz", "yok")
    s = _oku("research/tur133_backtest.py")
    assert "if not bool(np.isfinite(p_ek).all()):" in s and 'kal_ek = ek.get("kalibrator")' in s


# =========================================================================== 8K-6 — PEAD best_gate OOS
def test_135_8k6_pead_best_gate_oos_metrigi(capsys):
    from research import train_pead_ml as T
    rng = np.random.default_rng(1)
    f_tr, f_te = rng.random(200), rng.random(200)
    tr = pd.DataFrame({"f": f_tr, "label": (f_tr > 0.5).astype(float), "pnl": np.where(f_tr > 0.5, 10.0, -10.0)})
    te = pd.DataFrame({"f": f_te, "label": (f_te <= 0.5).astype(float), "pnl": np.where(f_te > 0.5, -10.0, 10.0)})
    model = SimpleNamespace(kind="sahte", predict_proba=lambda X: np.asarray(X)[:, 0])
    r = T.evaluate(model, tr, te, features=["f"], label="t", thr=0.5)
    g, g_tr = r["best_gate"], r["best_gate_egitim"]
    assert g_tr is not None and g_tr[1] > 1.0 and g_tr[2] > 0                 # TRAIN: kârlı (seçim burada)
    assert g[0] == g_tr[0] and g[1] < 1.0 and g[2] < 0                        # RAPOR: aynı eşikte OOS zararlı


# =========================================================================== 8Y-6 / 8M-8b — veri deposu
def test_135_8y6_listedisi_kaydi_paralel_ezilmez(monkeypatch, tmp_path):
    from research import veri_deposu as vd
    df = pd.DataFrame({"close": [1.0]}, index=pd.DatetimeIndex(["2024-01-01"], tz="UTC"))
    monkeypatch.setattr(vd, "son_zaman", lambda kok, sym: None)
    monkeypatch.setattr(vd, "aylik_aylar", lambda al, sym: ["2024-01", "2024-02"])

    def yavas_zip(*a, **k):
        time.sleep(0.01)
        return df
    monkeypatch.setattr(vd, "indir_zip", yavas_zip)
    monkeypatch.setattr(vd, "_yil_yaz", lambda kok, sym, parcalar: 0)
    monkeypatch.setattr(vd, "disarida", lambda p: p)
    (tmp_path / "_listedisi_tamam.json").write_text("[]", encoding="utf-8")       # sözlük değil → çökmez
    simdi = pd.Timestamp("2026-12-05")
    hatalar: list[str] = []

    def is_(i: int) -> None:
        s = vd.kripto_sembol(f"COIN{i}USDT", None, simdi, kok=tmp_path, durum="BREAK")
        if s["hata"]:
            hatalar.append(s["hata"])
    th = [threading.Thread(target=is_, args=(i,)) for i in range(8)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    d = json.loads((tmp_path / "_listedisi_tamam.json").read_text(encoding="utf-8"))
    assert hatalar == [] and len(d) == 8                                          # eskiden 2/8


def test_135_8m8b_az_ortusmede_5e4_bolunme_yakalanir(monkeypatch, tmp_path):
    from research import veri_deposu as vd
    idx = pd.date_range("2026-11-30 15:56", periods=4, freq="min")
    eski = pd.DataFrame({"close": [100.0] * 4}, index=idx)
    yeni_idx = pd.date_range("2026-11-30 15:58", periods=5, freq="min")
    yeni = pd.DataFrame({"close": [80.0] * 5}, index=yeni_idx)                     # 2 ortak dakika, oran 1,25
    monkeypatch.setattr(vd, "son_dolu", lambda kok, sym, yillar: (2026, eski))
    monkeypatch.setattr(vd, "hisse_yeniden", lambda *a, **k: {"yeniden": True})
    r = vd.hisse_guncelle("AAPL", pd.Timestamp("2026-12-01 12:00"), kok=tmp_path, noral_dir=tmp_path,
                          cek=lambda *a, **k: yeni)
    assert r == {"yeniden": True}


# =========================================================================== 8M-9b — colab yarım değişim
def test_135_8m9b_colab_yarim_degisim_kurtarilir_ve_budanir(tmp_path):
    pytest.importorskip("torch")
    from research import tur117_colab as C

    def kayit(d: Path) -> None:
        d.mkdir()
        (d / "rng.pt").write_bytes(b"x")
        (d / "meta.json").write_text(json.dumps({"parcalar": [], "rng_bayt": 1}), encoding="utf-8")
        (d / C.TAMAM).write_text("ok", encoding="utf-8")
    kayit(tmp_path / ".eski_000000010")                                          # yeni kayıt hiç yerine geçmedi
    assert C.son_kayit(tmp_path) == tmp_path / "kayit_000000010"
    assert not (tmp_path / ".eski_000000010").exists()
    kayit(tmp_path / ".eski_000000020")
    kayit(tmp_path / "kayit_000000020")                                          # hedef sağlam → yedek yetim
    assert ".eski_000000020" in C._buda(tmp_path, sakla=5) and not (tmp_path / ".eski_000000020").exists()


# =========================================================================== 8. nesil temizliği (canlı veri)
def test_135_canli_state_gemini_sentetik_pozisyonlari_tasimaz():
    yol = KOK / "data" / "state.json"
    if not yol.exists():
        pytest.skip("canlı state yok")
    d = json.loads(yol.read_text(encoding="utf-8-sig"))
    semboller = [(p.get("symbol"), str(p.get("entry_time", ""))[:19]) for p in d["portfolio"]["open_positions"]]
    assert ("BOOM", "2026-12-05 02:02:44") not in semboller
    assert all(math.isfinite(float(p.get("entry_price") or 0)) and float(p.get("entry_price") or 0) < 1e7
               for p in d["portfolio"]["open_positions"])

