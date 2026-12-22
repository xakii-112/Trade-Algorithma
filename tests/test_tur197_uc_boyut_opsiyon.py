"""Tur-197 — Opsiyon Masası'nın (Tur-196) 3B hâli + hallerin dosyada animasyonu.

  1. YENİ MODELLER (parite — yeni matematik yok):
     · erken kullanım primi = `/api/opsiyon/fiyatla`'nın `erken_kullanim_primi`si (CRR n, n+1 ortalaması) her hücrede;
       sınır çizgisi gerçekten Amerikan = içsel noktasıdır; temettüsüz call yüzeyi TAM sıfır;
     · model sapması = aynı ucun `fark_bsm` değerleri (Heston · Merton · Bachelier · CRR Amerikan), λ = 0'da Merton sıfır;
     · strateji K/Z = `strateji_degerle`'nin kendi senaryo matrisleri (spot×zaman, spot×vol) ince ızgaranın alt kümesi;
       şablonlar panonun `opsSablon` tablosuyla (node) AYNI;
     · zincir bulutu = `/api/opsiyon/zincir` satırları (OTM kuralı, IV, vol farkı, SVI sapması) birden çok vadede.
  2. ANİMASYONLU GLB: geçerli glTF (parça boyları, erişimci/görünüm sınırları, STEP örnekleyici, tek-sıcak ölçek
     anahtarları, döngü), tek-hal GLB'nin yeniden düzenlemeden sonra BAYT kilidi.
  3. ÇİZİCİ: ipucu kıyası (diğer hallerin aynı hücresi), ek çizgi rengi, yeni sahne/halde eski ipucunun kapanması.
  4. PANO: animasyonlu GLB düğmesi, Opsiyon Masası kartlarından köprü + form değerlerinin aktarımı.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import nihai.web.api_3b as A
import nihai.web.api_opsiyon as ao
import nihai.web.api_quant as aq
from nihai.ai import opsiyon_degerleme as od
from nihai.web.web_dashboard import app
from tests.test_tur196_opsiyon_masasi import _Saglayici

client = TestClient(app)
KOK = Path(__file__).resolve().parents[1]
WEB = KOK / "nihai" / "web"
NODE = shutil.which("node")
JS = pytest.mark.skipif(NODE is None, reason="node kurulu değil — JS ölçülemedi")
HTML = (WEB / "web_dashboard.html").read_text(encoding="utf-8")
YENI = ("erken_kullanim", "model_sapmasi", "strateji_kz", "zincir_bulutu")


@pytest.fixture(autouse=True)
def _temiz(monkeypatch):
    import nihai.data.event_calendar as ec
    import nihai.data.iv_history as ivh
    import nihai.risk.option_strategy as ost

    A._ONBELLEK.clear()
    ao._onbellek.clear()
    monkeypatch.setattr(aq, "_provider", lambda: _Saglayici())
    monkeypatch.setattr(aq, "_asset_flags", lambda s: None)
    monkeypatch.setattr(ec, "days_to_next_earnings", lambda s: 12)
    monkeypatch.setattr(ec, "ex_dividend_context", lambda s: (None, None))

    def yasak(*a, **k):
        raise AssertionError("3B zincir bulutu yazma/seçim yolunu çağırdı")

    monkeypatch.setattr(ivh, "append_iv_today", yasak)
    monkeypatch.setattr(ost, "select_option_contract", yasak)
    yield
    A._ONBELLEK.clear()
    ao._onbellek.clear()


def _fiyatla(**k) -> dict:
    d = ao.opsiyon_fiyatla(mc_yol=2000, **k)
    assert d["ok"], d
    return {m["id"]: m for m in d["modeller"]}


# ===========================================================================
# 0) Katalog
# ===========================================================================
def test_katalog_opsiyon_modelleri():
    kat = {m["id"]: m for m in A.katalog()}
    assert len(kat) == 26 and all(m in kat for m in YENI)
    rotalar = {getattr(r, "path", None) for r in app.routes}
    for m in YENI:
        assert kat[m]["uc"].startswith("/api/opsiyon/") and kat[m]["uc"] in rotalar
    assert kat["zincir_bulutu"]["tur"] == "nokta" and kat["zincir_bulutu"]["ortak"] == ["symbol"]
    assert [s[0] for s in next(p for p in kat["strateji_kz"]["parametreler"] if p["ad"] == "sablon")["secenekler"]] \
        == [s[0] for s in A._STRATEJI_SABLON]


# ===========================================================================
# 1) Erken kullanım
# ===========================================================================
def test_erken_kullanim_2b_fiyatlama_ucuyla_ayni():
    s = A.sahne_kur("erken_kullanim", {"gmax": 120, "adim": 40})
    assert s["ok"] and A.sahne_dogrula(s) == [] and s["karsilastirilabilir"]
    for kd, hal in (("p", s["haller"][0]), ("c", s["haller"][1])):
        for i, j in ((4, 2), (12, 9), (30, 14), (16, 0)):
            m = _fiyatla(s=s["x"][i], k=100, gun=s["y"][j], r=0.04, q=0.05, sigma=0.25, kind=kd, binom_adim=40)
            assert hal["z"][j][i] == pytest.approx(m["crr_amerikan"]["ek"]["erken_kullanim_primi"], abs=6e-5), (kd, i, j)


def test_erken_kullanim_siniri_icsel_esitligi_ve_temettusuz_call():
    s = A.sahne_kur("erken_kullanim", {"gmax": 120, "adim": 40, "q": 0.0})
    put, call = s["haller"]
    assert all(v == 0.0 for r in call["z"] for v in r)                  # temettüsüz call: erken kullanım ASLA optimal değil
    sinir = put["ek_cizgiler"][0]
    assert len(sinir["x"]) == len(s["y"])
    for sx, gun in zip(sinir["x"], sinir["y"], strict=True):
        t = gun / 365.0
        am = A._crr_ort(sx, 100.0, t, 0.04, 0.0, 0.25, "p", True, 40)
        assert am == pytest.approx(100.0 - sx, abs=1e-4)              # sınırda Amerikan = içsel
        am2 = A._crr_ort(sx + 2.5, 100.0, t, 0.04, 0.0, 0.25, "p", True, 40)
        assert am2 > (100.0 - (sx + 2.5)) + 1e-4                       # bir adım sağında beklemek daha değerli
    assert sinir["x"][0] >= sinir["x"][-1]                             # sınır vade uzadıkça aşağı iner
    assert "q = 0" in " ".join(s["notlar"])
    t = A.sahne_kur("erken_kullanim", {"gmax": 120, "adim": 40, "q": 0.08})
    assert max(v for r in t["haller"][1]["z"] for v in r if v is not None) > 0.01   # q > r: call primi var
    assert t["haller"][1]["ek_cizgiler"][0]["x"][0] > 100.0                         # call sınırı K'nın üstünde


# ===========================================================================
# 2) Model sapması
# ===========================================================================
@pytest.mark.parametrize("kd", ["c", "p"])
def test_model_sapmasi_2b_fark_bsm_ile_ayni(kd):
    s = A.sahne_kur("model_sapmasi", {"kind": kd, "gmax": 200, "adim": 40})
    assert s["ok"] and A.sahne_dogrula(s) == [] and [h["ad"] for h in s["haller"]] == [
        "Heston − BSM", "Merton sıçrama − BSM", "Bachelier − BSM", "CRR Amerikan − BSM"]
    for i, j in ((2, 3), (12, 0), (21, 11)):
        m = _fiyatla(s=100, k=100 * s["x"][i], gun=s["y"][j], r=0.04, q=0.0, sigma=0.25, kind=kd, binom_adim=40)
        for hal, mid in zip(s["haller"], ("heston", "merton", "bachelier", "crr_amerikan"), strict=True):
            assert hal["z"][j][i] == pytest.approx(m[mid]["fark_bsm"], abs=6e-5), (mid, i, j)


def test_model_sapmasi_lambda_sifirda_merton_bsm():
    s = A.sahne_kur("model_sapmasi", {"merton_lam": 0.0, "gmax": 60, "adim": 30})
    merton = next(h for h in s["haller"] if h["ad"].startswith("Merton"))
    assert all(v == 0.0 for r in merton["z"] for v in r)              # λ = 0 → BSM ile bit-denk
    s = A.sahne_kur("model_sapmasi", {"heston_rho": -0.9, "gmax": 60, "adim": 30})
    h = np.array(s["haller"][0]["z"], dtype=float)
    assert h[-1, 0] > 0 > h[-1, -1]                                   # negatif ρ: düşük strike pahalı, yüksek ucuz


# ===========================================================================
# 3) Strateji
# ===========================================================================
def test_strateji_kz_senaryo_matrislerinin_ust_kumesi():
    g = {"sablon": "iron_condor", "genislik": 5, "sigma": 0.25, "r": 0.04, "q": 0.0, "gun": 30}
    s = A.sahne_kur("strateji_kz", g)
    assert s["ok"] and A.sahne_dogrula(s) == [] and s["hal_kipi"] == "zaman" and len(s["haller"]) == 5
    bacak = A.strateji_bacaklari("iron_condor", 5, 30)
    r = od.strateji_degerle(bacak, s=100, r=0.04, q=0.0, sigma=0.25, gun=30)
    assert "yuzey" not in r                                            # yuzey verilmeyince çıktı değişmez
    sen = r["senaryo"]
    spot = np.round(np.array(s["x"], dtype=float), 4)
    for gi, gun in enumerate(sen["gunler"]):
        j = s["y"].index(gun)
        for si, sok in enumerate(sen["soklar"]):
            i = int(np.flatnonzero(np.isclose(spot, round(100 * (1 + sok), 4)))[0])
            assert s["haller"][2]["z"][j][i] == pytest.approx(sen["spot_zaman"][gi][si], abs=6e-3)
    for vi, dv in enumerate(sen["vol_kaymalari"]):
        k = list(A._VOL_SOKLARI).index(dv)
        for si, sok in enumerate(sen["soklar"]):
            i = int(np.flatnonzero(np.isclose(spot, round(100 * (1 + sok), 4)))[0])
            assert s["haller"][k]["z"][0][i] == pytest.approx(sen["spot_vol"][vi][si], abs=6e-3)
    assert sorted(m["x"] for m in s["isaretler"]) == pytest.approx(sorted(r["basabas"]), abs=1e-4)
    # 2B uç (POST) ile aynı pozisyon
    govde = {"s": 100, "r": 0.04, "q": 0.0, "sigma": 0.25, "gun": 30,
             "bacaklar": [{k_: v for k_, v in b.items() if v is not None} for b in bacak]}
    d = client.post("/api/opsiyon/strateji", json=govde).json()
    assert d["ok"] and d["senaryo"]["spot_zaman"][-1] == [round(x, 2) for x in sen["spot_zaman"][-1]]


def test_strateji_degerle_yuzey_gecersiz_none():
    b = A.strateji_bacaklari("straddle", 5, 30)
    assert od.strateji_degerle(b, s=100, r=0.04, q=0.0, sigma=0.25, gun=30, yuzey=([-1.5], [0.0], [0.0])) is None
    assert od.strateji_degerle(b, s=100, r=0.04, q=0.0, sigma=0.25, gun=30, yuzey=([0.0], [math.nan], [0.0])) is None
    assert od.strateji_degerle(b, s=100, r=0.04, q=0.0, sigma=0.25, gun=30, yuzey=([], [0.0], [0.0])) is None


def test_strateji_takvim_ufku_ve_js_yuvarlama():
    s = A.sahne_kur("strateji_kz", {"sablon": "takvim", "gun": 40})
    assert s["y"][-1] == 40.0                                          # ufuk = kısa bacağın vadesi
    assert A._js_round(2.5) == 3.0 and round(2.5) == 2                 # JS Math.round ≠ Python round
    # %6,25 kanat: (100·6,25/100)/2,5 = 2,5 → JS 3 adım (7,5 $), Python round 2 adım (5 $) verirdi
    assert [b["k"] for b in A.strateji_bacaklari("iron_condor", 6.25, 30)] == [85.0, 92.5, 107.5, 115.0]


_SABLON_HARNESS = r"""
const fs = require("fs");
const kaynak = fs.readFileSync(process.argv[2], "utf8");
const adimKod = kaynak.match(/function opsAdim\(s\) \{[^\n]*\}/)[0];
const govde = kaynak.slice(kaynak.indexOf("function opsSablon(ad, sessiz) {"));
const tablo = govde.slice(govde.indexOf("const tablo = {"), govde.indexOf("};", govde.indexOf("const tablo = {")) + 2);
const out = [];
for (const [genislik, s, k] of JSON.parse(process.argv[3])) {
  const f = { s, k, gun: 30, kind: "c", yon: "al", prem: null, bid: null, ask: null };
  const opsDeger = () => genislik;
  const fn = new Function("f", "opsDeger", adimKod + "\nconst adim = opsAdim(f.s), w = Math.max(adim, Math.round((f.s * (opsDeger('ops-genislik') || 5) / 100) / adim) * adim);\nconst k0 = Math.round(f.k / adim) * adim, g = f.gun;\nconst B = (tip, yon, k, adet = 1, gun = null) => ({ tip, yon, adet, k, prim: null, iv: null, gun });\nconst S = (yon) => ({ tip: 's', yon, adet: 100, k: null, prim: null, iv: null, gun: null });\n" + tablo + "\nreturn tablo;");
  out.push(fn(f, opsDeger));
}
process.stdout.write(JSON.stringify(out));
"""


@JS
def test_strateji_sablonlari_pano_tablosuyla_ayni(tmp_path):
    """Python şablonları = panonun `opsSablon` tablosu (aynı kanat yuvarlaması, aynı bacaklar) — node ile HTML'den."""
    blok = HTML[HTML.index("[pano modülü m13-opsiyon-masasi]"):]
    (tmp_path / "m.js").write_text(blok, encoding="utf-8")
    (tmp_path / "h.js").write_text(_SABLON_HARNESS, encoding="utf-8")
    durumlar = [[5, 100.0, 100.0], [7, 100.0, 100.0], [6.25, 100.0, 100.0], [3, 42.0, 41.0], [5, 300.0, 305.0]]
    r = subprocess.run([NODE, str(tmp_path / "h.js"), str(tmp_path / "m.js"), json.dumps(durumlar)], capture_output=True,
                       text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    js = json.loads(r.stdout)
    for (genislik, s_, k_), tablo in zip(durumlar, js, strict=True):
        assert sorted(tablo) == sorted([x[0] for x in A._STRATEJI_SABLON] + ["tek"])
        for ad, _ in A._STRATEJI_SABLON:
            py = A.strateji_bacaklari(ad, genislik, 30, s=s_, k=k_)
            jb = [{a: b[a] for a in ("tip", "yon", "adet", "k", "gun")} for b in tablo[ad]]
            assert jb == py, (ad, genislik, s_)


# ===========================================================================
# 4) Zincir bulutu
# ===========================================================================
def test_zincir_bulutu_2b_zincir_satirlariyla_ayni():
    s = A.sahne_kur("zincir_bulutu", {"symbol": "SPY", "vade_sayisi": 4})
    assert s["ok"] and A.sahne_dogrula(s) == [] and s["tur"] == "nokta"
    assert [h["ad"] for h in s["haller"]][0] == "Örtük oynaklık (orta fiyattan)"
    bugun = aq._bugun_et()
    vadeler = [(bugun + datetime.timedelta(days=k)).isoformat() for k in (30, 60)]      # 3 günlük vade < 7 → dışarıda
    iv = s["haller"][0]["noktalar"]
    beklenen = []
    for e in vadeler:
        d = ao.opsiyon_zincir(symbol="SPY", expiry=e)
        F = d["forward"]
        for kd, satir in (("P", d["puts"]), ("C", d["calls"])):
            for x in satir:
                if x["iv"] is None or (x["k"] >= F if kd == "P" else x["k"] < F):
                    continue
                beklenen.append((round(math.log(x["k"] / F), 5), float(d["dte"]), round(100 * x["iv"], 4), kd))
    # TİP de karşılaştırılır: pariteyle tutarlı zincirde ITM put ile OTM call aynı strike'ta AYNI IV'yi verir → yalnız
    # (x, y, z) kümesi OTM kuralının tersine çevrilmesini görmez (mutasyon kaçmıştı)
    tip = [t_.split(" · ")[1].split(" ")[0] for t_ in iv["etiket"]]
    assert sorted(zip(iv["x"], iv["y"], iv["z"], tip, strict=True)) == sorted(beklenen)
    assert len({y for y in iv["y"]}) == 2 and all(t.split(" · ")[0] in vadeler for t in iv["etiket"])
    assert len(s["haller"][0]["ek_cizgiler"]) == 2 and s["haller"][0]["ek_cizgiler"][0]["renk"] == "#fb923c"
    ref = next(h for h in s["haller"] if h["ad"].startswith("IV − referans"))
    assert ref["renk"] == "iki_yonlu" and ref["birim"] == "puan"


def test_zincir_bulutu_veri_yoksa_fail_soft(monkeypatch):
    class _Bos:
        def get_option_chain(self, symbol, expiry=None):
            return None

        def get_bars(self, *a, **k):
            return None

    monkeypatch.setattr(aq, "_provider", lambda: _Bos())
    s = A.sahne_kur("zincir_bulutu", {"symbol": "SPY"})
    assert s["ok"] is False and s["reason"]


# ===========================================================================
# 5) Animasyonlu GLB
# ===========================================================================
def _glb_coz(veri: bytes) -> tuple[dict, bytes]:
    sihir, surum, toplam = struct.unpack("<III", veri[:12])
    assert sihir == 0x46546C67 and surum == 2 and toplam == len(veri)
    jl, jt = struct.unpack("<II", veri[12:20])
    assert jt == 0x4E4F534A and jl % 4 == 0
    g = json.loads(veri[20:20 + jl])
    bl, bt = struct.unpack("<II", veri[20 + jl:28 + jl])
    assert bt == 0x004E4942 and bl % 4 == 0 and 28 + jl + bl == len(veri)
    return g, veri[28 + jl:]


def test_glb_animasyon_gecerli_gltf_ve_tek_sicak_olcek():
    s = A.sahne_kur("strateji_kz", {})
    g, ikili = _glb_coz(A.sahne_glb_animasyon(s, 0.8))
    n = len(s["haller"])
    assert len(g["nodes"]) == n + 1 and g["scenes"][0]["nodes"] == [n] and g["nodes"][n]["children"] == list(range(n))
    assert g["nodes"][0]["scale"] == [1.0, 1.0, 1.0] and all(x["scale"] == [0.0, 0.0, 0.0] for x in g["nodes"][1:n])
    boyut = {"SCALAR": 1, "VEC3": 3}
    for e in g["accessors"]:                                          # erişimci görünümün, görünüm tamponun içinde
        bv = g["bufferViews"][e["bufferView"]]
        assert e["count"] * boyut[e["type"]] * 4 <= bv["byteLength"] and bv["byteOffset"] % 4 == 0
        assert bv["byteOffset"] + bv["byteLength"] <= g["buffers"][0]["byteLength"] <= len(ikili)
    an = g["animations"][0]
    assert len(an["channels"]) == n and {c["target"]["path"] for c in an["channels"]} == {"scale"}
    t_acc = g["accessors"][an["samplers"][0]["input"]]
    bv = g["bufferViews"][t_acc["bufferView"]]
    zaman = np.frombuffer(ikili[bv["byteOffset"]:bv["byteOffset"] + bv["byteLength"]], dtype="<f4")
    assert np.allclose(zaman, np.arange(n + 1) * 0.8) and t_acc["max"] == [pytest.approx(0.8 * n)]
    gorunur = np.zeros((n + 1, n))
    for i, smp in enumerate(an["samplers"]):
        assert smp["interpolation"] == "STEP" and smp["input"] == an["samplers"][0]["input"]
        o = g["accessors"][smp["output"]]
        bv = g["bufferViews"][o["bufferView"]]
        v = np.frombuffer(ikili[bv["byteOffset"]:bv["byteOffset"] + bv["byteLength"]], dtype="<f4").reshape(-1, 3)
        assert v.shape == (n + 1, 3) and np.all((v == 0) | (v == 1))
        gorunur[:, an["channels"][i]["target"]["node"]] = v[:, 0]
    assert np.all(gorunur.sum(axis=1) == 1)                           # her anda TAM bir hal görünür
    assert list(np.argmax(gorunur, axis=1)) == list(range(n)) + [0]    # sırayla, sonra başa döner
    assert g["extras"]["haller"] == [h["ad"] for h in s["haller"]]
    for i in range(n):                                                 # her düğüm kendi halinin ağı
        tek, _ = _glb_coz(A.sahne_glb(s, i))
        assert g["accessors"][g["meshes"][i]["primitives"][0]["attributes"]["POSITION"]]["count"] == \
            tek["accessors"][0]["count"]


def test_glb_animasyon_ret_ve_uc():
    with pytest.raises(ValueError, match="2–24"):
        o = A.sahne_kur("opsiyon_yuzeyi", {})
        A.sahne_glb_animasyon({**o, "haller": o["haller"][:1]})
    with pytest.raises(ValueError, match="0,1–10"):
        A.sahne_glb_animasyon(A.sahne_kur("opsiyon_yuzeyi", {}), 0.0)
    r = client.get("/api/3b/disa_aktar", params={"model": "opsiyon_yuzeyi", "bicim": "glb", "hal": -1})
    assert r.status_code == 200 and "_animasyon.glb" in r.headers["content-disposition"]
    g, _ = _glb_coz(r.content)
    assert len(g["animations"][0]["channels"]) == 8
    assert client.get("/api/3b/disa_aktar", params={"model": "opsiyon_yuzeyi", "bicim": "ply", "hal": -1}).status_code == 400


def test_tek_hal_glb_bayt_kilidi():
    """`_glb_ilkel` yeniden düzenlemesinden sonra tek-hal GLB Tur-194 çıktısıyla bayt bayt aynı (özet kilidi)."""
    s = A.sahne_kur("opsiyon_yuzeyi", {})
    assert hashlib.md5(A.sahne_glb(s, 0)).hexdigest() == "893c32a3002d0945e94632f10c9b30a4"
    assert hashlib.md5(A.sahne_glb(s, 1)).hexdigest() == "66a9d7f61a33de45611b42b5ae736ef4"
    k = A.sahne_kur("sabr_yuzeyi", {})
    assert hashlib.md5(A.sahne_glb(k, 0)).hexdigest() == "8858e80ca3252508c1cf17ae9968561a"


# ===========================================================================
# 6) Çizici (node)
# ===========================================================================
_HARNESS = r"""
const fs = require("fs"); const vm = require("vm");
const [jsYol, girdiYol] = process.argv.slice(2);
const kayit = { stil: [] };
function ctx2d() {
  const t = {};
  return new Proxy(t, { get(o, k) {
    if (k === "measureText") return s => ({ width: String(s).length * 6 });
    if (k in o) return o[k];
    return () => {};
  }, set(o, k, v) { if (k === "strokeStyle") kayit.stil.push(v); o[k] = v; return true; } });
}
function el() {
  return { style: {}, children: [], clientWidth: 1000, clientHeight: 620, offsetParent: {}, appendChild(c) { this.children.push(c); return c; },
    setAttribute() {}, addEventListener() {}, getContext() { return this._c || (this._c = ctx2d()); },
    getBoundingClientRect() { return { left: 0, top: 0, width: 1000, height: 620 }; }, toDataURL() { return "data:,"; },
    get offsetWidth() { return 100; }, get offsetHeight() { return 40; } };
}
const ctx = { console, Math, JSON, Number, String, Array, Object, isFinite, parseInt, Infinity, NaN, Proxy, Promise, Error,
  setInterval: () => 1, clearInterval() {}, setTimeout: () => 1, requestAnimationFrame: () => 1, cancelAnimationFrame() {},
  performance: { now: () => 0 }, getComputedStyle: () => ({ position: "relative" }), document: { createElement: el },
  devicePixelRatio: 1, addEventListener() {} };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(jsYol, "utf8"), ctx);
const N = ctx.Nihai3B, G = JSON.parse(fs.readFileSync(girdiYol, "utf8")), out = {};
const g = new N(el(), {});
// (a) kıyas satırları: ≤ 6 hal hepsi, çok halde önceki/sonraki, karşılaştırılamazda boş
out.kiyas4 = N.kiyasSatirlari(G.sapma, 1, { i: 3, j: 2 });
out.kiyasCok = N.kiyasSatirlari(G.kor, 5, { i: 1, j: 2 }).map(k => k.k);
out.kiyasYok = N.kiyasSatirlari(G.opsiyon, 0, { i: 3, j: 2 }).length;
// (b) ipucu metni: üzerine gel → diğer haller yazılır
g.yukle(G.sapma); g.ciz();
const p = g._noktalar.find(x => x.i === 3 && x.j === 2);
g._uzerinde({ clientX: p.sx, clientY: p.sy });
out.ipucu = g.ipucu.innerHTML; out.ipucuAcik = g.ipucu.style.display;
// (c) hal değişince ve yeni sahnede eski ipucu kapanır
g.halSec(2, false); out.halSonra = g.ipucu.style.display; out.vurgu = g._vurgu;
g._uzerinde({ clientX: p.sx, clientY: p.sy }); g.yukle(G.opsiyon); out.yukleSonra = g.ipucu.style.display;
// (d) ek çizginin açık rengi
kayit.stil = []; g.yukle(G.bulut); g.ciz(); out.stil = kayit.stil;
process.stdout.write(JSON.stringify(out));
"""


@JS
def test_cizici_tur197_ipucu_kiyasi_ve_kapanma(tmp_path):
    from tests.test_tur189_uc_boyut import PANEL

    sapma = A.sahne_kur("model_sapmasi", {"gmax": 60, "adim": 25})
    import nihai.web.api_quant as _aq
    from tests.test_tur189_uc_boyut import _SahteSaglayici
    eski = _aq._provider
    _aq._provider = lambda: _SahteSaglayici()
    try:
        kor = A.sahne_kur("korelasyon_zaman", {"semboller": PANEL})
    finally:
        _aq._provider = eski
    girdi = {"sapma": sapma, "kor": kor, "opsiyon": A.sahne_kur("opsiyon_yuzeyi", {}),
             "bulut": A.sahne_kur("zincir_bulutu", {"symbol": "SPY", "vade_sayisi": 2})}
    (tmp_path / "g.json").write_text(json.dumps(girdi), encoding="utf-8")
    (tmp_path / "h.js").write_text(_HARNESS, encoding="utf-8")
    r = subprocess.run([NODE, str(tmp_path / "h.js"), str(WEB / "pano_3b.js"), str(tmp_path / "g.json")],
                       capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert [k["k"] for k in o["kiyas4"]] == [0, 2, 3]
    for k in o["kiyas4"]:
        assert k["z"] == sapma["haller"][k["k"]]["z"][2][3]
    assert o["kiyasCok"] == [4, 6] and o["kiyasYok"] == 0                 # opsiyon yüzeyi karşılaştırılamaz
    assert o["ipucuAcik"] == "block" and all(h["ad"] in o["ipucu"] for h in sapma["haller"])
    assert o["halSonra"] == "none" and o["vurgu"] is None and o["yukleSonra"] == "none"
    assert o["stil"].count("#fb923c") >= 2 and "#f472b6" not in o["stil"]   # İKİ SVI çizgisi de kendi rengi (palette
    # turuncu ilk renktir; açık renk yok sayılırsa ikinci çizgi pembeye döner — mutasyon tek çizgide kaçmıştı)


# ===========================================================================
# 7) Pano
# ===========================================================================
def test_pano_tur197_animasyon_ve_opsiyon_koprusu():
    for parca in ('id="u3-glb-anim"', "onclick=\"ucBoyutIndir('glb', -1)\"",
                  '<span class="qm-3b-yer" data-uc="/api/opsiyon/fiyatla"></span>',
                  '<span class="qm-3b-yer" data-uc="/api/opsiyon/zincir"></span>',
                  '<span class="qm-3b-yer" data-uc="/api/opsiyon/strateji"></span>',
                  "if (tabId === 'tab-opsiyon' && typeof ucBoyutQuantBagla === 'function') ucBoyutQuantBagla();"):
        assert parca in HTML, parca
    blok = HTML[HTML.index("[pano modülü m12-uc-boyut]"):]
    blok = blok[: blok.index("</script>")]
    assert "document.querySelectorAll('.qm-3b-yer')" in blok and "#tab-quant .qm-3b-yer" not in blok
    assert "ucBoyutAcModel(m.id, yer.closest('#tab-opsiyon') ? 'ops' : 'qm')" in blok
    assert "async function ucBoyutAcModel(id, kaynak)" in blok and "kopya('u3-symbol', 'ops-sym');" in blok
    assert re.search(r"U3\.aktar = \{ sigma: al\('sigma'\), r: al\('r'\), q: al\('q'\), gun: al\('gun'\), "
                     r"kind: al\('kind'\), sablon: al\('sablon'\) \};", blok)
    assert "[...el.options].some(o => o.value === String(v).trim())" in blok          # listede olmayan seçim atlanır
    assert "anim.style.display = (s && s.haller.length >= 2 && s.haller.length <= 24)" in blok
    ops = HTML[HTML.index('<div id="tab-opsiyon"'):]
    for alan in ("ops-sigma", "ops-r", "ops-q", "ops-gun", "ops-kind", "ops-sym", "ops-sablon"):
        assert f'id="{alan}"' in ops, alan


def test_ingilizce_sozluk_opsiyon_modelleri():
    from tools.pano_i18n import sozluk

    soz = sozluk()
    for m in A.katalog():
        if m["id"] in YENI:
            for alan in ("baslik", "soru", "anlatim", "oku"):
                assert m[alan] in soz, (m["id"], alan)
    for t in ("GLB (animasyonlu)", "σ {0} puan", "σ şoksuz", "başabaş {0}", "Put: Amerikan − Avrupa",
              "erken kullanım sınırı", "IV − kendi SVI yüzeyi"):
        assert t in soz, t
