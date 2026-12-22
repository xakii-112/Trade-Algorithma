"""Tur-199 (16. Nesil) opsiyon değerleme, 3B sahne, native C CAViaR, api_quant ve frontend JS kilit testleri.

Girintiye duyarlı çok satırlı kaynak-metin iddiası içermez (K1 kuralı). Ağ çağrısı yapmaz.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
JS = pytest.mark.skipif(not NODE, reason="node yok")


# --------------------------------------------------------------------------- 16Y-1: CRR çok küçük sigma
def test_16y1_crr_kucuk_sigma_http_500_vermez():
    from nihai.ai import opsiyon_degerleme as od
    from nihai.web import api_opsiyon as ao

    assert od.crr_binom(100.0, 100.0, 0.25, 0.04, 0.0, 1e-17, "c", False, 40) is None
    assert all(x["fiyat"] is None for x in od.crr_yakinsama(100.0, 100.0, 0.25, 0.04, 0.0, 1e-17, "c", False))
    res = ao.opsiyon_fiyatla(s=100.0, k=100.0, gun=90.0, r=0.04, q=0.0, sigma=1e-17, kind="c", binom_adim=40, mc_yol=2000)
    assert isinstance(res, dict) and "ok" in res
    if res["ok"]:
        assert all(x["fiyat"] is None for x in res["crr_yakinsama"]["avrupa"])
    # Daha büyük ama hâlâ u==d üreten bir σ (sarmalayıcı HTTP 500 üretmemeli)
    res2 = ao.opsiyon_fiyatla(s=100.0, k=100.0, gun=90.0, r=0.04, q=0.0, sigma=1e-12, kind="c", binom_adim=40, mc_yol=2000)
    assert isinstance(res2, dict) and "ok" in res2


# --------------------------------------------------------------------------- 16Y-2: Merton dinamik seri
def test_16y2_merton_yuksek_lambda_sessiz_kesilmez():
    from nihai.ai import opsiyon_degerleme as od

    # λ = 0 → BSM ile bit-denk
    assert od.merton_jump_price(100.0, 100.0, 0.5, 0.03, 0.01, 0.2, 0.0, -0.05, 0.1, "c") == (
        od.bsm_price(100.0, 100.0, 0.5, 0.03, 0.01, 0.2, "c")
    )

    for gun in (548.0, 3650.0):
        t = gun / 365.0
        bsm = od.bsm_price(100.0, 100.0, t, 0.04, 0.0, 0.25, "c")
        mj = od.merton_jump_price(100.0, 100.0, t, 0.04, 0.0, 0.25, 100.0, -0.05, 0.10, "c")
        assert bsm is not None
        assert mj is not None and math.isfinite(mj)
        assert mj >= bsm - 1e-6, (gun, mj, bsm)


# --------------------------------------------------------------------------- 16Y-3: api_opsiyon önbellek/sembol/_dagilim
def test_16y3_api_opsiyon_sembol_onbellek_ve_dagilim(monkeypatch):
    from nihai.web import api_opsiyon as ao
    from nihai.web import api_quant as aq

    # Geçersiz semboller reddedilmeli
    for kotu in ("../etc", "A" * 13, "SPY;bad", ".."):
        assert ao.opsiyon_tahmin(kotu)["ok"] is False
        assert ao.opsiyon_zincir(kotu)["ok"] is False
        assert ao.opsiyon_degerlendir(symbol=kotu, prim=5.0)["ok"] is False

    # _dagilim dev sigma / iv'de OverflowError üretmemeli
    dag = ao._dagilim(100.0, 10.0, 0.0, 10.0, 10.0, 0.0, 0.04, None)
    assert dag is not None and len(dag["x"]) > 0

    # Önbellek tavanı aşılmamalı
    n_bar = 160
    dates = pd.date_range("2025-01-01", periods=n_bar, freq="B")
    rng = np.random.default_rng(199)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, size=n_bar)))
    sahte = {
        "open": closes * 0.999,
        "high": closes * 1.005,
        "low": closes * 0.995,
        "close": closes,
        "dates": [d.strftime("%Y-%m-%d") for d in dates],
    }
    monkeypatch.setattr(ao, "_onbellek", {})
    with patch.object(aq, "_ohlc", return_value=sahte):
        for gun in range(10, 10 + ao._ONBELLEK_TAVAN + 15):
            r = ao._vol_tahminleri("SPY", float(gun))
            assert r is not None
    assert len(ao._onbellek) <= ao._ONBELLEK_TAVAN


# --------------------------------------------------------------------------- 16O-1: kısa vade parite |q| > 1
def test_16o1_kisa_vade_parite_q_buyuk_olunca_iv_dolu(monkeypatch):
    from datetime import timedelta

    from nihai.ai import opsiyon_degerleme as od
    from nihai.web import api_opsiyon as ao
    from nihai.web import api_quant as aq

    exp = (aq._bugun_et() + timedelta(days=2)).isoformat()   # ET günü (UTC günü gece 00–05 UTC arası bir gün ileride)
    s = 100.0
    # |q| ≈ 1.14 (> 1) üretmek için F/S ≈ 0.994 (2 gün vade)
    t = 2.0 / 365.0
    r = 0.04
    q_gercek = 1.25
    s_eff = s * math.exp(-q_gercek * t)
    strikes = np.array([96.0, 98.0, 100.0, 102.0, 104.0])
    c_mid = np.array([od.bsm_price(s_eff, k, t, r, 0.0, 0.25, "c") for k in strikes])
    p_mid = np.array([od.bsm_price(s_eff, k, t, r, 0.0, 0.25, "p") for k in strikes])

    calls = pd.DataFrame({
        "strike": strikes, "bid": np.maximum(c_mid - 0.05, 0.01), "ask": c_mid + 0.05,
        "lastPrice": c_mid, "openInterest": [500] * 5, "volume": [100] * 5, "impliedVolatility": [0.25] * 5,
    })
    puts = pd.DataFrame({
        "strike": strikes, "bid": np.maximum(p_mid - 0.05, 0.01), "ask": p_mid + 0.05,
        "lastPrice": p_mid, "openInterest": [500] * 5, "volume": [100] * 5, "impliedVolatility": [0.25] * 5,
    })

    class _SahteProv:
        def get_option_chain(self, symbol, expiry=None):
            return {"expiry": exp, "all_expiries": [exp], "underlying_price": s, "calls": calls, "puts": puts}

    monkeypatch.setattr(aq, "_provider", lambda: _SahteProv())
    monkeypatch.setattr(ao, "_vol_tahminleri", lambda sym, dte: {
        "tahminler": {"RV 21 gün": 0.25}, "rv21_yil": None,
        "son_tarih": "2026-12-18", "n_bar": 252, "ufuk_islem_gunu": 2, "merton": None,
    })
    monkeypatch.setattr(ao, "_olaylar", lambda sym, dte: [])
    res = ao.opsiyon_zincir("SPY", expiry=exp, r=r, bant=0.10)
    assert res["ok"] is True
    assert abs(res["q_ortuk"]) > 1.0
    dolu_iv = [row["iv"] for row in res["calls"] if row["iv"] is not None]
    dolu_adil = [row["adil"] for row in res["calls"] if row["adil"] is not None]
    assert len(dolu_iv) >= 3 and len(dolu_adil) == len(res["calls"])


# --------------------------------------------------------------------------- 16O-2: api_3b tarama tavanı + pozitif strike
def test_16o2_api_3b_tarama_tavan_ve_pozitif_strike():
    from nihai.web import api_3b as a3b

    res = a3b.tarama_kur("erken_kullanim", {"adim": 300}, "sigma", "0.1,0.2,0.3,0.4,0.5")
    assert res["ok"] is False

    for sablon in ("protective_put", "bear_put", "strangle", "short_strangle", "iron_condor", "butterfly"):
        bacaklar = a3b.strateji_bacaklari(sablon, 50.0, 30, s=10.0, k=10.0)
        for b in bacaklar:
            if b["k"] is not None:
                assert b["k"] > 0.0, (sablon, b)


# --------------------------------------------------------------------------- 16O-6: native C/Py CAViaR NM paritesi
def test_16o6_caviar_nm_xtol_ftol_ve_tasma_paritesi():
    from nihai import native

    r = np.array([0.01, -0.02, 0.005, -0.01, 0.015], dtype=np.float64)
    x0 = np.array([0.01, 0.8, 0.1], dtype=np.float64)
    x0_dev = np.array([1.75e308, 0.5, 0.1], dtype=np.float64)

    for kwargs in (
        {"x0": x0, "xtol": -1e-5},
        {"x0": x0, "ftol": float("nan")},
        {"x0": x0, "maxfev": True},
        {"x0": x0_dev},
    ):
        call_kw = {"tip": "sav", "r": r, "v0": 0.02, "alpha": 0.05, "x0": kwargs["x0"]}
        for opt in ("xtol", "ftol", "maxfev"):
            if opt in kwargs:
                call_kw[opt] = kwargs[opt]
        assert native.caviar_nm_py(**call_kw) is None
        assert native.caviar_nm(**call_kw) is None


# --------------------------------------------------------------------------- 16O-7: api_quant _geritest_girdisi tümü-NaN RV
def test_16o7_geritest_girdisi_tumu_nan_rv_cokmez():
    from nihai.data import gun_ici_rv as gr
    from nihai.web import api_quant as aq

    idx = pd.date_range("2025-01-01", periods=5, freq="B")
    seri = pd.DataFrame({
        "getiri": [0.01, -0.01, 0.005, -0.002, 0.003],
        "rv_top": [float("nan"), -1.0, float("nan"), float("inf"), float("nan")],
    }, index=idx)
    with patch.object(gr, "gunluk_seri", return_value=seri):
        g = aq._geritest_girdisi("SPY", "1d", 500, True)
    assert g["ok"] is True
    assert g["rv_ozet"]["rv_yillik_oynaklik"] is None
    assert g["rv_ozet"]["getiri_yillik_oynaklik"] is not None


# --------------------------------------------------------------------------- 16Y-10: Frontend JS davranış testleri
@JS
def test_16y10_pano_3b_yukle_video_iptal_ve_onerror(tmp_path: Path):
    js_path = ROOT / "nihai" / "web" / "pano_3b.js"
    harness = r"""
const fs = require("fs");
const vm = require("vm");
let stopCount = 0;
let cancelled = false;
let rejectedErr = null;
const ctx = {
  console,
  Math,
  Date,
  Number,
  Object,
  Array,
  Error,
  Promise,
  addEventListener: () => {},
  getComputedStyle: () => ({ position: "static" }),
  performance: { now: () => 1000 },
  setTimeout: () => 123,
  clearTimeout: () => { cancelled = true; },
  setInterval: () => 456,
  clearInterval: () => {},
  requestAnimationFrame: () => 789,
  cancelAnimationFrame: () => {},
  MediaRecorder: function (stream, opts) {
    this.state = "recording";
    this.start = () => {};
    this.stop = () => { this.state = "inactive"; if (this.onstop) this.onstop(); };
    ctx.__lastRec = this;
  },
  document: {
    createElement: () => ({
      style: {},
      setAttribute: () => {},
      appendChild: () => {},
      addEventListener: () => {},
      getContext: () => ({}),
      captureStream: () => ({ getTracks: () => [{ stop: () => { stopCount += 1; } }] }),
    }),
  },
};
ctx.MediaRecorder.isTypeSupported = () => true;
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), ctx);
const kap = { innerHTML: "", style: {}, appendChild: () => {}, querySelector: () => null, clientWidth: 400, clientHeight: 300, offsetParent: {} };
const p = new ctx.Nihai3B(kap, { kontroller: false });
p.ciz = () => {};
p.halSec = () => {};
p.sahne = { baslik: "T", haller: [{ ad: "A" }, { ad: "B" }], hal_kipi: "zaman" };
const pr = p.videoKaydet({ bekle: 200 });
pr.catch(e => { rejectedErr = e.message; });
p.yukle({ baslik: "Y", haller: [{ ad: "C" }] });
setTimeout(() => {}, 0);
Promise.resolve().then(() => {
  process.stdout.write(JSON.stringify({ stopCount, cancelled, rejectedErr, kaydediyor: p.kaydediyor() }));
});
"""
    hp = tmp_path / "h3b.js"
    hp.write_text(harness, encoding="utf-8")
    r = subprocess.run([NODE, str(hp), str(js_path)], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["stopCount"] == 1
    assert out["cancelled"] is True
    assert out["kaydediyor"] is False
    assert out["rejectedErr"] is not None


@JS
def test_16y10_ops_zincir_bos_ve_ops_sablon_pozitif(tmp_path: Path):
    html = (ROOT / "nihai" / "web" / "web_dashboard.html").read_text(encoding="utf-8")
    blok = html[html.index("[pano modülü m13-opsiyon-masasi]"):]
    blok = blok[:blok.index("</script>")]
    (tmp_path / "m.js").write_text(blok, encoding="utf-8")
    harness = r"""
const fs = require("fs");
const kaynak = fs.readFileSync(process.argv[2], "utf8");
const adimKod = kaynak.match(/function opsAdim\(s\) \{[^\n]*\}/)[0];
const govde = kaynak.slice(kaynak.indexOf("function opsSablon(ad, sessiz) {"));
const tablo = govde.slice(govde.indexOf("const tablo = {"), govde.indexOf("};", govde.indexOf("const tablo = {")) + 2);
const fn = new Function("f", "opsDeger", adimKod + "\nconst adim = opsAdim(f.s), w = Math.max(adim, Math.round((f.s * (opsDeger('ops-genislik') || 5) / 100) / adim) * adim);\nconst k0 = Math.round(f.k / adim) * adim, g = f.gun;\nconst B = (tip, yon, k, adet = 1, gun = null) => ({ tip, yon, adet, k, prim: null, iv: null, gun });\nconst S = (yon) => ({ tip: 's', yon, adet: 100, k: null, prim: null, iv: null, gun: null });\n" + tablo + "\nreturn tablo;");
const res = fn({ s: 10, k: 10, gun: 30, kind: "c", yon: "al", prem: null, bid: null, ask: null }, () => 50);
const minK = Math.min(...Object.values(res).flat().filter(b => b.k !== null).map(b => b.k));
const hasSafeEmpty = kaynak.includes("if (!pts.length && !g.svi)") && kaynak.includes("opsGrafikSil('opsc-gulumseme')");
const hasFiniteGuard = kaynak.includes("!Number.isFinite(num)");
process.stdout.write(JSON.stringify({ minK, hasSafeEmpty, hasFiniteGuard }));
"""
    hp = tmp_path / "hops.js"
    hp.write_text(harness, encoding="utf-8")
    r = subprocess.run([NODE, str(hp), str(tmp_path / "m.js")], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["minK"] > 0
    assert out["hasSafeEmpty"] is True
    assert out["hasFiniteGuard"] is True
