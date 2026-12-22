"""Tur-200 (17. Nesil) güvenlik, hub_server, arşiv, native DLL karantina, bildirim ve operasyon kilit testleri.

Tüm testler yalıtılmış `tmp_path` üzerinde çalışır, ağ çağrısı yapmaz ve girintiye duyarlı
çok satırlı kaynak-metin araması içermez (K1 kuralı).
"""
from __future__ import annotations

import gzip
import json
import math
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient


# --------------------------------------------------------------------------- 17Y-4: api_extra & web_dashboard
def test_17y4_api_capacity_ve_position_limits_yon_kapisi(monkeypatch):
    from nihai.signals.meta_features import FEATURE_NAMES
    from nihai.web import api_extra as ae
    from nihai.web import web_dashboard as wd

    # /api/ai/capacity desteklenmeyen n_features veya bool değerini reddeder
    assert ae.ai_capacity(n_features=500)["ok"] is False
    assert ae.ai_capacity(n_features=True)["ok"] is False
    assert ae.ai_capacity(n_features=len(FEATURE_NAMES), include_neural=False)["ok"] is True

    # /api/update-position-limits LONG/SHORT stop-hedef yön kapısı
    from contextlib import contextmanager

    def _oturum(side: str, mark: float):
        pos = SimpleNamespace(
            symbol="AAPL", asset_type="stock", side=side, expiry=None, strike=None, option_type=None,
            last_mark=mark, entry_price=mark, stop=0.0, target=0.0,
        )
        portfolio = SimpleNamespace(positions=[pos], open_positions=[pos])

        @contextmanager
        def _cm():
            yield (SimpleNamespace(), portfolio, SimpleNamespace(), False)

        return _cm

    monkeypatch.delenv("WEB_TOKEN", raising=False)
    monkeypatch.setattr(wd, "WEB_TOKEN", "")
    monkeypatch.setattr(wd, "_poz_eslesenler", lambda port, sym, *a: [p for p in port.positions if p.symbol == sym])
    monkeypatch.setattr(wd, "_yazma_oturumu", _oturum("LONG", 100.0))
    tc = TestClient(wd.app)
    r_bad = tc.post("/api/update-position-limits", json={"symbol": "AAPL", "asset_type": "stock", "stop": 105.0, "target": 120.0})
    assert r_bad.status_code == 400
    r_bad2 = tc.post("/api/update-position-limits", json={"symbol": "AAPL", "asset_type": "stock", "stop": 95.0, "target": 99.0})
    assert r_bad2.status_code == 400

    # SHORT: stop > ref, target < ref olmalı
    monkeypatch.setattr(wd, "_yazma_oturumu", _oturum("SHORT", 100.0))
    assert tc.post("/api/update-position-limits", json={"symbol": "AAPL", "asset_type": "stock", "stop": 95.0, "target": 80.0}).status_code == 400
    assert tc.post("/api/update-position-limits", json={"symbol": "AAPL", "asset_type": "stock", "stop": 105.0, "target": 110.0}).status_code == 400


# --------------------------------------------------------------------------- 17Y-5: hub_server
def test_17y5_hub_server_guvenlik_expiry_ve_502(monkeypatch):
    from nihai.data import hub_server as hs

    assert hs._sonlu(True) is None
    assert hs._sonlu(False) is None
    assert hs._sonlu(10**400) is None

    class _BadProv:
        def get_bars(self, *a, **kw):
            raise RuntimeError("upstream down")

        def get_quote(self, *a, **kw):
            raise RuntimeError("upstream down")

        def get_options(self, *a, **kw):
            raise RuntimeError("upstream down")

        def get_asset_flags(self, *a, **kw):
            raise RuntimeError("upstream down")

    monkeypatch.setattr(hs, "provider", lambda: _BadProv())
    tc = TestClient(hs.app)

    # DNS rebinding / çapraz köken reddi
    assert tc.get("/health", headers={"Host": "evil.example"}).status_code == 403
    assert tc.get("/health", headers={"Origin": "https://evil.example"}).status_code == 403
    assert tc.get("/health", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403

    # Geçersiz expiry 422, upstream hatası 502
    assert tc.get("/options", params={"symbol": "SPY", "expiry": "2026-13-45"}).status_code == 422
    assert tc.get("/bars", params={"symbol": "SPY"}).status_code == 502
    assert tc.get("/quote", params={"symbol": "SPY"}).status_code == 502
    assert tc.get("/options", params={"symbol": "SPY", "expiry": "2026-12-25"}).status_code == 502


# --------------------------------------------------------------------------- 17Y-6: option_archive
def test_17y6_option_archive_kesik_gzip_kurtarma(tmp_path: Path):
    from nihai.data import option_archive as oa

    d = date(2026, 12, 18)
    satir1 = {k: "" for k in oa.FIELDS}
    satir1.update({"asof": "2026-12-18T15:00:00", "symbol": "SPY", "strike": "500"})
    hedef = oa.write_rows([satir1], day=d, out_dir=tmp_path)
    assert hedef is not None and hedef.exists()
    # Dosya sonunu boz (kesik gzip)
    ham = hedef.read_bytes()
    hedef.write_bytes(ham[:-12] + b"\xff\xfe\xfd")
    assert oa._gzip_saglam(hedef) is False
    satir2 = dict(satir1, strike="505")
    assert oa.write_rows([satir2], day=d, out_dir=tmp_path) == hedef
    assert oa._gzip_saglam(hedef) is True
    assert hedef.with_name(hedef.name + ".bozuk").exists()
    okunan = oa.read_day(d, out_dir=tmp_path)
    assert any(r.get("strike") == "505" for r in okunan)


# --------------------------------------------------------------------------- 17Y-7: build_native karantina (yalnız tmp_path!)
def test_17y7_build_native_basarisiz_oz_sinama_karantina(monkeypatch, tmp_path: Path):
    from tools import build_native as bn

    sahte_dll = tmp_path / "sahte_kernel.dll"
    sahte_dll.write_bytes(b"FAKE")
    reloaded = {"n": 0}
    def _fake_reload():
        reloaded["n"] += 1
        if reloaded["n"] == 1:
            return {"neden": "ok", "etkin": True}
        return {"neden": "python", "etkin": False}

    monkeypatch.setattr(bn, "derle", lambda: sahte_dll)
    monkeypatch.setattr(bn, "oz_sinama", lambda: ["yapay hata"])
    monkeypatch.setattr(bn.native, "yeniden_yukle", _fake_reload)
    monkeypatch.setattr(bn.native, "_lib", None, raising=False)
    rc = bn.main([])
    assert rc == 1
    assert not sahte_dll.exists()
    assert sahte_dll.with_suffix(".dll.reddedildi").exists()
    assert reloaded["n"] == 2


# --------------------------------------------------------------------------- 17Y-9: prediction_tracker yarım satır
def test_17y9_prediction_tracker_yarim_satir_korumasi(tmp_path: Path):
    from nihai.execution import prediction_tracker as pt

    p = tmp_path / "preds.csv"
    p.write_text("a,b\n1,yarim", encoding="utf-8")
    pt._satir_sonu_garantile(p)
    assert p.read_text(encoding="utf-8").endswith("\n")
    boyut = p.stat().st_size
    pt._satir_sonu_garantile(p)
    assert p.stat().st_size == boyut


# --------------------------------------------------------------------------- 17O-5: model_promotion
def test_17o5_model_promotion_gecersiz_tip_cokmez(monkeypatch, tmp_path: Path):
    from nihai.signals import model_promotion as mp

    p = tmp_path / "meta_promotion.json"
    monkeypatch.setattr(mp, "PATH", p)
    monkeypatch.setattr(mp, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mp, "_stamp", None)
    monkeypatch.setattr(mp, "_cached", None)

    for icerik in (
        "[]",
        json.dumps({"mode": "enforce", "interval": "1h", "model_id": 123, "revision": "a" * 32,
                    "strategy": "x", "threshold": 0.5}),
        json.dumps({"mode": "enforce", "interval": "1h", "model_id": "a" * 64, "revision": "b" * 32,
                    "strategy": "x", "threshold": True}),
    ):
        p.write_text(icerik, encoding="utf-8")
        with pytest.raises(ValueError):
            mp._read()

    (tmp_path / "meta_applied_1h.json").write_text("[]", encoding="utf-8")
    st = mp.status()
    assert isinstance(st, dict)


# --------------------------------------------------------------------------- 17O-6: deadman & daily_summary
def test_17o6_deadman_ve_daily_summary_guvenli_donus():
    from nihai.notifier import daily_summary as ds
    from nihai.notifier import deadman

    assert deadman._snitch("file:///etc/passwd") is False
    assert "TEST=?" in deadman.alarm_metni({"stale": ["TEST"], "files": {"TEST": {"age_min": float("nan")}}})
    assert "TEST=?" in deadman.alarm_metni({"stale": ["TEST"], "files": {"TEST": {"age_min": True}}})

    rep = ds.build_summary({
        "today": "2026-12-20",
        "cift_kapanis": {"n": 2, "pnl": float("nan")},
        "ikinci_kapanis": {"n": 1, "pnl": True},
    })
    assert isinstance(rep, str) and "Günlük sistem özeti" in rep


# --------------------------------------------------------------------------- 17O-7: telegram_bot, chart_analyst, chart_render
def test_17o7_telegram_chart_analyst_ve_render(monkeypatch, tmp_path: Path):
    from nihai.notifier import chart_analyst as ca
    from nihai.notifier import chart_render as cr
    from nihai.notifier import telegram_bot as tb

    monkeypatch.setattr(tb, "DATA_DIR", tmp_path)
    tb._event("send", ok=False, err=float("nan"), nested=[float("inf")])
    satir = (tmp_path / "telegram_status.jsonl").read_text(encoding="utf-8").strip()
    parsed = json.loads(satir)
    assert parsed["err"] is None and parsed["nested"] == [None]

    # chart_analyst eksik low/high ve inf koruması
    df = pd.DataFrame({"close": [100.0, 102.0, 101.0] * 10})
    txt = ca.numeric_context(df, "SPY", "1h")
    assert "SPY" in txt and "nan" not in txt.lower()
    assert ca.parse_read({"trend": "yukari", "destek": [True, 10**400]}) is not None

    # chart_render first<=0 veya inf → None
    df_bad = pd.DataFrame({
        "open": [0.0] + [1.0] * 24,
        "high": [1.0] + [2.0] * 24,
        "low": [0.0] + [1.0] * 24,
        "close": [0.0] + [1.0] * 24,
    })
    assert cr.render_price_png("SPY", df=df_bad) is None


# --------------------------------------------------------------------------- 17O-8: api_3b & cost_attribution
def test_17o8_api_3b_ve_cost_attribution_bool_reddi():
    from nihai.execution import cost_attribution as ca
    from nihai.web import api_3b

    assert api_3b.sahne_glb_animasyon({"haller": [{}, {}]}, sure_sn=True) is None
    bacak = api_3b.strateji_bacaklari("iron_condor", genislik=60.0, gun=30.0, s=100.0)
    assert all(b["k"] is None or b["k"] > 0 for b in bacak)

    assert ca.implementation_shortfall(
        side="BUY", quantity=True, filled_quantity=10, multiplier=1,
        signal_price=100, decision_price=100, fill_price=101, benchmark_price=100, fees=1.0,
    ) is None
    ozet = ca.cost_summary([{"fees": True, "slippage": 1.0}])
    assert ozet["fees"] is None and ozet["measured"]["fees"] == 0
