"""Tur-190 — 3B modellerin derinleştirilmesi.

  1. YENİ MODELLER (parite): SABR yüzeyi = `sabr_lognormal_vol`; TDA manzarasının son karesi = `/api/quant/tda`'nın son
     penceresiyle AYNI diyagram, ortak ε ızgarasında `persistence_landscape`; verim eğrisinin son günü = `/api/quant/curve`
     gözlenen getirileri ve NSS uyumu.
  2. HALLERİN DERİNLİĞİ: FARK (A − B, yalnız karşılaştırılabilir sahnede) ve parametre TARAMASI (değerler = zaman
     kipinde haller; ızgarayı değiştiren parametre reddedilir); ikisi de dışa aktarmaya AYNEN geçer.
  3. GERÇEK 3B DOSYALAR: GLB (glTF 2.0 ikili — başlık, parçalar, erişimciler, indeks sınırları, Y-yukarı) ve STL
     (KATILAŞTIRILMIŞ: her yönlü kenar tam bir kez ve tersi tam bir kez → su geçirmez, tutarlı yönlü, pozitif hacim).
  4. ÇİZİCİ (node): zemin konturu, tıkla-kesit verisi = ızgaranın satırı/sütunu, JS `farkSahnesi` = Python
     `fark_sahnesi`, kesit mini grafikleri açıkken de her kamerada tuvale sığma; pano + Quant sekmesi köprüsü bağlı.
"""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import nihai.web.api_3b as A
import nihai.web.api_quant as aq
from nihai.web.web_dashboard import app
from tests.test_tur189_uc_boyut import PANEL, _SahteSaglayici, sahte_hazine

client = TestClient(app)
KOK = Path(__file__).resolve().parents[1]
WEB = KOK / "nihai" / "web"
NODE = shutil.which("node")
JS = pytest.mark.skipif(NODE is None, reason="node kurulu değil — JS ölçülemedi")
HTML = (WEB / "web_dashboard.html").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def _temiz(monkeypatch):
    A._ONBELLEK.clear()
    monkeypatch.setattr(aq, "_provider", lambda: _SahteSaglayici())
    monkeypatch.setattr(aq, "_asset_flags", lambda s: None)
    monkeypatch.setattr("nihai.data.fred_data.treasury_curve", sahte_hazine)
    monkeypatch.setattr("nihai.data.fred_data.curve_spreads", lambda **k: None)     # 2B uç da çağırır (ağ yok)
    yield
    A._ONBELLEK.clear()


# ===========================================================================
# 1) YENİ MODELLER
# ===========================================================================
def test_sabr_yuzeyi_fonksiyonun_kendisi_ve_carpiklik_isareti():
    from nihai.ai import options_math as om

    s = A.sahne_kur("sabr_yuzeyi", {"alpha": 0.3, "beta": 1.0, "nu": 0.8, "t": 1.5})
    assert s["ok"] and s["karsilastirilabilir"] and len(s["haller"]) == len(A.SABR_RHO)
    i, j = 7, 12
    k = 100.0 * np.exp(s["x"][i])
    for hal, rho in zip(s["haller"], A.SABR_RHO, strict=True):
        beklenen = om.sabr_lognormal_vol(100.0, float(k), s["y"][j], 0.3, 1.0, rho, 0.8) * 100.0
        assert abs(hal["z"][j][i] - beklenen) < 1e-3
    z = np.array(s["haller"][0]["z"], dtype=float)                 # ρ = −0,7: sol kanat (OTM put) yüksek
    assert np.all(z[:, 5] > z[:, -6])
    z = np.array(s["haller"][-1]["z"], dtype=float)                # ρ = +0,35: sağ kanat yüksek
    assert np.all(z[:, -6] > z[:, 5])


def test_tda_manzarasi_son_kare_2b_ucun_penceresi_ortak_izgara():
    from nihai.ai import tda as td

    s = A.sahne_kur("tda_manzara", {"semboller": PANEL, "lookback": 400, "pencere": 40, "k_max": 4})
    assert s["ok"], s.get("reason")
    assert s["hal_kipi"] == "zaman" and s["z_olcek"] == "ortak" and s["karsilastirilabilir"]
    assert s["y"] == [1.0, 2.0, 3.0, 4.0] and len(s["haller"]) <= 16
    got, _ = aq._symbol_panel(PANEL, "1d", 400, min_rows=60)
    d = td.rips_persistence(got["rets"][-40:])
    m = td.persistence_landscape(d["h1"], k_max=4, grid=np.array(s["x"]))
    np.testing.assert_allclose(np.array(s["haller"][-1]["z"], dtype=float), m["landscapes"], atol=1e-7)
    # Ortak ε ızgarası: 0 → TÜM karelerdeki en büyük sonlu H1 ölümü (mutasyon: ızgara ×1,5 son kare kıyasından kaçıyordu)
    bitis = A._seyrek_indeks(got["rets"].shape[0], 16, 39)
    olum = np.concatenate([np.asarray(td.rips_persistence(got["rets"][int(b) - 39:int(b) + 1])["h1"]).reshape(-1, 2)[:, 1]
                           for b in bitis])
    assert len(s["x"]) == 61 and s["x"][0] == 0.0
    assert abs(s["x"][-1] - float(olum[np.isfinite(olum)].max())) < 1e-7
    d2 = aq.quant_tda(symbols=PANEL, interval="1d", lookback=400, window=40, k_max=4)
    assert d2["n_H1"] == int(np.asarray(d["h1"]).reshape(-1, 2).shape[0])          # 2B ucun son penceresiyle aynı
    assert s["haller"][-1]["not"].startswith(f"{d2['n_H1']} H1")


def test_verim_egrisi_son_gun_2b_ucun_egrisi():
    s = A.sahne_kur("verim_egrisi", {"gun": 300})
    assert s["ok"], s.get("reason")
    d2 = aq.quant_curve(since="2015-01-01", history=20)
    H = {h["ad"]: h for h in s["haller"]}
    son_gozlenen = [r[-1] for r in H["Gözlenen getiri"]["z"]]
    np.testing.assert_allclose(son_gozlenen, d2["getiriler"], atol=1e-3)
    np.testing.assert_allclose([r[-1] for r in H["NSS uyumu"]["z"]], d2["nss"]["fit"], atol=2e-3)
    artik = np.array(H["Artık (gözlenen − NSS)"]["z"], dtype=float)
    np.testing.assert_allclose(artik, np.array(H["Gözlenen getiri"]["z"], dtype=float)
                               - np.array(H["NSS uyumu"]["z"], dtype=float), atol=2e-3)
    assert s["eksen"]["y"]["etiketler"][0] == "1A" and s["eksen"]["y"]["etiketler"][-1] == "30Y"
    assert H["Artık (gözlenen − NSS)"]["renk"] == "iki_yonlu"


# ===========================================================================
# 2) FARK ve TARAMA
# ===========================================================================
def test_fark_hucre_hucre_ve_orijinal_araliklar_korunur():
    s = A.sahne_kur("garch_haber", {"symbol": "AAA", "lookback": 600})
    f = A.fark_sahnesi(s, 1, 0)
    assert f["ok"] and A.sahne_dogrula(f) == [] and f["fark"] == [1, 0]
    za, zb = (np.array(s["haller"][k]["z"], dtype=float) for k in (1, 0))
    np.testing.assert_allclose(np.array(f["haller"][0]["z"], dtype=float), za - zb, atol=1e-6)
    assert f["haller"][0]["renk"] == "iki_yonlu" and f["z_olcek"] == "hal"
    assert f["haller"][1]["z_aralik"] == [round(v, 6) for v in A._z_araligi(s, s["haller"][1])]   # ortak ölçek korunur
    assert A.fark_sahnesi(s, 1, 1)["ok"] is False
    assert A.fark_sahnesi(s, 0, 9)["ok"] is False


def test_fark_karsilastirilamaz_sahnede_reddedilir():
    s = A.sahne_kur("opsiyon_yuzeyi", {})
    assert not s.get("karsilastirilabilir")
    r = client.get("/api/3b/sahne", params={"model": "opsiyon_yuzeyi", "fark": "1,0"}).json()
    assert r["ok"] is False and "karşılaştırılabilir" in r["reason"]
    assert client.get("/api/3b/sahne", params={"model": "kelly_yuzeyi", "fark": "x"}).json()["ok"] is False


def test_korelasyon_iki_tarihin_farki_http():
    r = client.get("/api/3b/sahne", params={"model": "korelasyon_zaman", "semboller": PANEL, "fark": "23,0"}).json()
    assert r["ok"] and r["tur"] == "cubuk" and r["hal_kipi"] == "secim" and len(r["haller"]) == 3
    assert r["haller"][0]["ad"].count("−") == 1


def test_tarama_degerleri_zaman_kipi_halleri():
    r = client.get("/api/3b/sahne", params={"model": "opsiyon_yuzeyi", "tarama": "sigma",
                                            "degerler": "0.1,0.25,0.5", "tarama_hal": "2"}).json()
    assert r["ok"] and r["hal_kipi"] == "zaman" and r["z_olcek"] == "ortak" and r["karsilastirilabilir"]
    assert [h["ad"] for h in r["haller"]] == ["Oynaklık σ = 0.1", "Oynaklık σ = 0.25", "Oynaklık σ = 0.5"]
    assert r["tarama"]["param"] == "sigma" and r["tarama"]["hal"] == "Gamma"
    for h, v in zip(r["haller"], ("0.1", "0.25", "0.5"), strict=True):
        tek = A.sahne_kur("opsiyon_yuzeyi", {"sigma": v})
        assert h["z"] == tek["haller"][2]["z"]                    # her kare modelin o değerdeki halinin KENDİSİ
    assert A.sahne_dogrula(r) == []


@pytest.mark.parametrize("ham, parca", [
    ({"tarama": "k", "degerler": "90,100"}, "ızgarayı değiştiriyor"),
    ({"tarama": "t", "degerler": "0.2,0.5"}, "ızgarayı değiştiriyor"),
    ({"tarama": "tur", "degerler": "c,p"}, "taranabilir"),
    ({"tarama": "yok", "degerler": "1,2"}, "taranabilir"),
    ({"tarama": "sigma", "degerler": "0.2"}, "2–12"),
    ({"tarama": "sigma", "degerler": ",".join(["0.2"] * 13)}, "2–12"),
    ({"tarama": "sigma", "degerler": "0.2,99"}, "aralığında"),
    ({"tarama": "sigma", "degerler": "0.2,0.3", "tarama_hal": "40"}, "tarama_hal"),
])
def test_tarama_gecersiz_istekleri_reddeder(ham, parca):
    r = A.istek_sahnesi("opsiyon_yuzeyi", ham)
    assert r["ok"] is False and parca in r["reason"], r


def test_tarama_ve_fark_disa_aktarmaya_aynen_gecer():
    q = {"model": "almgren_chriss", "tarama": "eta", "degerler": "1e-7,1e-6,1e-5", "bicim": "obj", "hal": 2}
    r = client.get("/api/3b/disa_aktar", params=q)
    assert r.status_code == 200 and "nihai3b_almgren_chriss_tarama_hal2.obj" in r.headers["content-disposition"]
    sahne = A.istek_sahnesi("almgren_chriss", {"tarama": "eta", "degerler": "1e-7,1e-6,1e-5"})
    assert r.text == A.sahne_obj(sahne, 2)
    r = client.get("/api/3b/disa_aktar", params={"model": "kelly_yuzeyi", "fark": "3,0", "bicim": "csv"})
    assert r.status_code == 200 and "_fark" in r.headers["content-disposition"] and "b = 3 − b = 1" in r.text


# ===========================================================================
# 3) GLB ve STL
# ===========================================================================
def _glb_coz(veri: bytes) -> tuple[dict, bytes]:
    magic, surum, uzunluk = struct.unpack("<III", veri[:12])
    assert magic == 0x46546C67 and surum == 2 and uzunluk == len(veri) and uzunluk % 4 == 0
    jl, jt = struct.unpack("<II", veri[12:20])
    assert jt == 0x4E4F534A and jl % 4 == 0
    js = json.loads(veri[20:20 + jl].decode("utf-8"))
    bl, bt = struct.unpack("<II", veri[20 + jl:28 + jl])
    assert bt == 0x004E4942 and bl % 4 == 0 and 28 + jl + bl == len(veri)
    return js, veri[28 + jl:28 + jl + bl]


@pytest.mark.parametrize("mid, ham, kip", [("opsiyon_yuzeyi", {}, 4), ("korelasyon_zaman", {"semboller": PANEL}, 4),
                                           ("rejim_olasilik", {"symbol": "AAA"}, 1), ("kelly_yuzeyi", {}, 4)])
def test_glb_gecerli_gltf2(mid, ham, kip):
    s = A.sahne_kur(mid, ham)
    js, ikili = _glb_coz(A.sahne_glb(s, 0))
    assert js["asset"]["version"] == "2.0" and js["buffers"][0]["byteLength"] <= len(ikili)
    prim = js["meshes"][0]["primitives"][0]
    assert prim["mode"] == kip and js["materials"][0]["doubleSided"] is True
    pa, ca, ia = (js["accessors"][prim["attributes"]["POSITION"]], js["accessors"][prim["attributes"]["COLOR_0"]],
                  js["accessors"][prim["indices"]])
    bv = js["bufferViews"]
    pos = np.frombuffer(ikili, np.float32, pa["count"] * 3, bv[pa["bufferView"]]["byteOffset"]).reshape(-1, 3)
    col = np.frombuffer(ikili, np.float32, ca["count"] * 3, bv[ca["bufferView"]]["byteOffset"]).reshape(-1, 3)
    idx = np.frombuffer(ikili, np.uint32, ia["count"], bv[ia["bufferView"]]["byteOffset"])
    assert pa["count"] == ca["count"] and idx.max() < pa["count"]
    np.testing.assert_allclose(pos.min(axis=0), pa["min"], atol=1e-6)
    np.testing.assert_allclose(pos.max(axis=0), pa["max"], atol=1e-6)
    assert col.min() >= 0 and col.max() <= 1
    assert pos[:, 1].min() >= 0 and pos[:, 1].max() <= 0.6 + 1e-6            # glTF Y-yukarı: sahnenin z'si
    if kip == 4:
        assert ia["count"] % 3 == 0
    assert js["extras"]["sema"] == "nihai.3b/1"


def test_glb_renkleri_obj_ile_ayni_dogrusal_uzayda():
    """GLB COLOR_0 doğrusal renk ister: OBJ'nin sRGB köşe rengi sRGB→doğrusal dönüşümüyle GLB'dekine eşit olmalı
    (dönüşüm unutulursa renkler [0,1] içinde kalır ama model soluk görünür — aralık testi bunu YAKALAMAZ)."""
    s = A.sahne_kur("kelly_yuzeyi", {})
    js, ikili = _glb_coz(A.sahne_glb(s, 1))
    ca = js["accessors"][1]
    renk = np.frombuffer(ikili, np.float32, ca["count"] * 3, js["bufferViews"][1]["byteOffset"]).reshape(-1, 3)
    obj = np.array([[float(x) for x in sat.split()[4:7]] for sat in A.sahne_obj(s, 1).splitlines() if sat.startswith("v ")])
    srgb = np.round(obj * 255) / 255
    dogrusal = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    np.testing.assert_allclose(renk, dogrusal, atol=1e-5)
    assert float(np.mean(renk)) < float(np.mean(srgb))                    # doğrusal uzay koyu tarafa çeker


def _stl_coz(veri: bytes) -> np.ndarray:
    n = struct.unpack("<I", veri[80:84])[0]
    assert len(veri) == 84 + 50 * n
    k = np.frombuffer(veri[84:], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return k


def _su_gecirmez(k: np.ndarray) -> None:
    """Her yönlü kenar (a→b) tam bir kez, tersi (b→a) tam bir kez: kapalı, tutarlı yönlü ağ (manifold)."""
    yon = Counter()
    for tri in np.round(k["v"].astype(np.float64), 4):
        p = [tuple(x) for x in tri]
        for a, b in ((p[0], p[1]), (p[1], p[2]), (p[2], p[0])):
            yon[(a, b)] += 1
    assert all(c == 1 for c in yon.values()), "aynı yönlü kenar iki kez (yön tutarsız)"
    assert all(yon[(b, a)] == 1 for a, b in yon), "eşsiz kenar (delik)"


def _hacim(k: np.ndarray) -> float:
    v = k["v"].astype(np.float64)
    return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)


@pytest.mark.parametrize("mid, ham", [("opsiyon_yuzeyi", {}), ("kelly_yuzeyi", {}), ("boyut_yuzeyi", {}),
                                      ("garch_haber", {"symbol": "AAA"})])
def test_stl_yuzey_katilastirilmis_su_gecirmez(mid, ham):
    s = A.sahne_kur(mid, ham)
    veri = A.sahne_stl(s, 0)
    assert veri[:80].isascii() and veri[:13] == b"Nihai 3B STL "
    k = _stl_coz(veri)
    nx, ny = len(s["x"]), len(s["y"])
    assert k.size == 4 * (nx - 1) * (ny - 1) + 4 * ((nx - 1) + (ny - 1))      # üst + alt + 4 duvar
    _su_gecirmez(k)
    assert _hacim(k) > 0                                                    # normaller dışa bakar
    v = k["v"].reshape(-1, 3)
    assert v[:, :2].min() >= -1e-4 and v[:, :2].max() <= 100 + 1e-4 and v[:, 2].min() >= 0 and v[:, 2].max() <= 63 + 1e-4
    nrm = np.linalg.norm(k["n"], axis=1)
    np.testing.assert_allclose(nrm[nrm > 0], 1.0, atol=1e-5)
    v3 = k["v"].astype(np.float64)
    sarim = np.cross(v3[:, 1] - v3[:, 0], v3[:, 2] - v3[:, 0])
    assert np.all(np.einsum("ij,ij->i", sarim, k["n"].astype(np.float64)) > -1e-9)      # normal = sarım yönü


def test_stl_cubuk_taban_ve_kapali_kutular_cizgi_reddedilir():
    s = A.sahne_kur("korelasyon_zaman", {"semboller": PANEL})
    k = _stl_coz(A.sahne_stl(s, 0))
    n = sum(v is not None for r in s["haller"][0]["z"] for v in r)
    assert k.size == 12 * (n + 1)                                           # taban plakası + her çubuk 12 üçgen
    _su_gecirmez(k)
    assert _hacim(k) > 0
    r = client.get("/api/3b/disa_aktar", params={"model": "rejim_olasilik", "symbol": "AAA", "bicim": "stl"})
    assert r.status_code == 400 and "STL" in r.json()["reason"]


def test_stl_olculmemis_hucre_tabana_iner_ve_sayilir():
    s = json.loads(json.dumps(A.sahne_kur("kelly_yuzeyi", {})))
    s["haller"][0]["z"][3][4] = None
    s["haller"][0]["z"][10][20] = None
    veri = A.sahne_stl(s, 0)
    assert b"bos hucre 2" in veri[:80]
    k = _stl_coz(veri)
    _su_gecirmez(k)
    v = k["v"].reshape(-1, 3).astype(np.float64)
    for i, j in ((4, 3), (20, 10)):                                    # boş hücrenin üst köşesi TABAN yüksekliğinde (3 mm)
        xm = 100.0 * (s["x"][i] - min(s["x"])) / (max(s["x"]) - min(s["x"]))
        ym = 100.0 * (s["y"][j] - min(s["y"])) / (max(s["y"]) - min(s["y"]))
        ust = v[(np.abs(v[:, 0] - xm) < 1e-3) & (np.abs(v[:, 1] - ym) < 1e-3) & (v[:, 2] > 0)][:, 2]
        assert ust.size and np.allclose(ust, 3.0, atol=1e-4), ust


def test_glb_stl_http_ve_cli(tmp_path):
    r = client.get("/api/3b/disa_aktar", params={"model": "kelly_yuzeyi", "bicim": "glb", "hal": 1})
    assert r.status_code == 200 and r.headers["content-type"] == "model/gltf-binary" and r.content[:4] == b"glTF"
    r = client.get("/api/3b/disa_aktar", params={"model": "kelly_yuzeyi", "bicim": "stl"})
    assert r.status_code == 200 and r.headers["content-type"] == "model/stl"
    hedef = tmp_path / "k.stl"
    assert A.main(["--model", "kelly_yuzeyi", "--bicim", "stl", "--cikti", str(hedef)]) == 0
    _su_gecirmez(_stl_coz(hedef.read_bytes()))
    assert A.main(["--model", "kelly_yuzeyi", "--bicim", "glb"]) == 1          # ikili biçim stdout'a basılmaz
    assert A.main(["--model", "opsiyon_yuzeyi", "--bicim", "obj", "--cikti", str(tmp_path / "t.obj"),
                   "--param", "tarama=sigma", "--param", "degerler=0.2,0.4"]) == 0


# ===========================================================================
# 4) ÇİZİCİ (node) + PANO
# ===========================================================================
_HARNESS = r"""
const fs = require("fs"); const vm = require("vm");
const [jsYol, girdiYol] = process.argv.slice(2);
const kayit = { nokta: [], stroke: 0 };
function ctx2d() {
  const t = {};
  return new Proxy(t, { get(o, k) {
    if (k === "measureText") return s => ({ width: String(s).length * 6 });
    if (k === "moveTo" || k === "lineTo") return (x, y) => { kayit.nokta.push([x, y]); };
    if (k === "stroke") return () => { kayit.stroke++; };
    if (k in o) return o[k];
    return () => {};
  }, set(o, k, v) { o[k] = v; return true; } });
}
function el() {
  return { style: {}, children: [], clientWidth: 1000, clientHeight: 620, offsetParent: {}, appendChild(c) { this.children.push(c); return c; },
    setAttribute() {}, addEventListener() {}, getContext() { return this._c || (this._c = ctx2d()); },
    getBoundingClientRect() { return { left: 0, top: 0, width: 1000, height: 620 }; }, toDataURL() { return "data:,"; } };
}
const ctx = { console, Math, JSON, Number, String, Array, Object, isFinite, parseInt, Infinity, NaN, Proxy,
  setInterval: () => 1, clearInterval() {}, requestAnimationFrame: () => 1, cancelAnimationFrame() {},
  performance: { now: () => 0 }, getComputedStyle: () => ({ position: "relative" }), document: { createElement: el },
  devicePixelRatio: 1, addEventListener() {} };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(jsYol, "utf8"), ctx);
const N = ctx.Nihai3B, G = JSON.parse(fs.readFileSync(girdiYol, "utf8")), out = {};
const g = new N(el(), {});
// (a) kontur: açık/kapalı çizgi sayısı farkı
g.yukle(G.opsiyon); kayit.stroke = 0; g.kontur = false; g.ciz(); const kapali = kayit.stroke;
kayit.stroke = 0; g.kontur = true; g.ciz(); out.konturFarki = kayit.stroke - kapali;
// (b) kesit: ayar + veri + tıkla-seç
out.kesit = g.kesitAyarla(G.ki, G.kj); out.kesitVeri = g.kesitVerisi();
out.ikinciTik = g.kesitAyarla(G.ki, G.kj);
g.ciz(); const hedef = g._noktalar.find(p => p.i === 5 && p.j === 7);
g._kesitSec({ clientX: hedef.sx, clientY: hedef.sy }); out.tikla = g.kesit;
// (c) kesit + mini grafikler açıkken her kamerada sınırlar
out.sinir = {};
for (const kam of ["izometrik", "ust", "on", "yan"]) {
  kayit.nokta = []; g.kesit = { i: 3, j: 4 }; g.kamera(kam);
  const xs = kayit.nokta.map(p => p[0]), ys = kayit.nokta.map(p => p[1]);
  out.sinir[kam] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
}
// (d) fark sahnesi paritesi
out.fark = N.farkSahnesi(G.garch, 1, 0);
out.farkRed = N.farkSahnesi(G.opsiyon, 1, 0);
out.farkAyni = N.farkSahnesi(G.garch, 1, 1);
// (e) fark sahnesi çizilebilir
g.yukle(out.fark); g.ciz(); out.farkNokta = g._noktalar.length;
// (f) gizli tuvalde oynatma ilerlemez
const gizli = el(); gizli.offsetParent = null; out.gizli = new N(gizli, {})._gorunur();
// (g) DAR ekran (telefon/dar panel, 242×346): kesit + kontur açıkken her kamerada tuvale sığar, çizim büyüklüğü makul
const darKap = el(); darKap.clientWidth = 242; darKap.clientHeight = 346;
const gd = new N(darKap, {}); gd.yukle(G.opsiyon); out.dar = {};
for (const kam of ["izometrik", "ust", "on", "yan"]) {
  kayit.nokta = []; gd.kesit = { i: 3, j: 4 }; gd.kamera(kam);
  const xs = kayit.nokta.map(p => p[0]), ys = kayit.nokta.map(p => p[1]);
  out.dar[kam] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
}
gd.kesit = null; gd.kamera("izometrik");
const ux = gd._noktalar.map(p => p.sx); out.darGenislik = Math.max(...ux) - Math.min(...ux);
console.log(JSON.stringify(out));
"""


@JS
def test_cizici_kontur_kesit_fark_ve_sinirlar(tmp_path):
    ops = A.sahne_kur("opsiyon_yuzeyi", {})
    garch = A.sahne_kur("garch_haber", {"symbol": "AAA", "lookback": 600})
    girdi = tmp_path / "g.json"
    girdi.write_text(json.dumps({"opsiyon": ops, "garch": garch, "ki": 10, "kj": 20}), encoding="utf-8")
    js = tmp_path / "h.js"
    js.write_text(_HARNESS, encoding="utf-8")
    r = subprocess.run([NODE, str(js), str(WEB / "pano_3b.js"), str(girdi)], capture_output=True, text=True,
                       encoding="utf-8", timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    out = json.loads(r.stdout)
    assert out["konturFarki"] >= 9                                      # 9 eş-yükselti seviyesi zemine çizildi
    assert out["kesit"] == {"i": 10, "j": 20} and out["ikinciTik"] is None    # aynı noktaya ikinci tık kapatır
    kv = out["kesitVeri"]
    assert kv["xEkseni"] == ops["x"] and kv["xDeger"] == ops["haller"][0]["z"][20]
    assert kv["yDeger"] == [row[10] for row in ops["haller"][0]["z"]]
    assert out["tikla"] == {"i": 5, "j": 7}
    for kam, (x0, x1, y0, y1) in out["sinir"].items():
        assert x0 >= 0 and x1 <= 1000 and y0 >= 0 and y1 <= 620, (kam, out["sinir"][kam])
    py = A.fark_sahnesi(garch, 1, 0)
    jsf = out["fark"]
    assert [h["ad"] for h in jsf["haller"]] == [h["ad"] for h in py["haller"]]
    np.testing.assert_allclose(np.array(jsf["haller"][0]["z"], dtype=float), np.array(py["haller"][0]["z"], dtype=float),
                               atol=1e-6)
    for k in (1, 2):
        np.testing.assert_allclose(jsf["haller"][k]["z_aralik"], py["haller"][k]["z_aralik"], atol=1e-6)
    assert jsf["z_olcek"] == py["z_olcek"] == "hal" and jsf["fark"] == py["fark"] == [1, 0]
    assert out["farkRed"] is None and out["farkAyni"] is None and out["farkNokta"] > 0
    assert out["gizli"] is False
    # BULGU-190-1: dar tuvalde (242 px) sabit 70/80 px pay yüzeyi ~55 px genişliğe indiriyordu; şimdi ≥ 140 px, taşma yok
    for kam, (x0, x1, y0, y1) in out["dar"].items():
        assert x0 >= 0 and x1 <= 242 and y0 >= 0 and y1 <= 346, (kam, out["dar"][kam])
    assert out["darGenislik"] >= 140, out["darGenislik"]


def test_pano_derin_denetimler_ve_quant_koprusu():
    for parca in ('id="u3-fark-kutu"', 'id="u3-tarama-kutu"', 'id="u3-kontur"', "ucBoyutIndir('glb')",
                  "ucBoyutIndir('stl')", 'onclick="ucBoyutFark()"', 'onclick="ucBoyutTara()"',
                  '<span class="qm-3b-yer" data-uc="${m.endpoint}"></span>',
                  "if (typeof ucBoyutQuantBagla === 'function') ucBoyutQuantBagla();"):
        assert parca in HTML, parca
    blok = HTML[HTML.index("[pano modülü m12-uc-boyut]"):]
    blok = blok[: blok.index("</script>")]
    for fn in ("ucBoyutAktifSorgu", "ucBoyutFark", "ucBoyutFarkKapat", "ucBoyutTara", "ucBoyutTaramaOner",
               "ucBoyutQuantBagla", "ucBoyutAcModel", "ucBoyutKatalogYukle", "ucBoyutKontur"):
        assert f"function {fn}(" in blok, fn
    assert "q.set('fark', U3.fark.join(','))" in blok and "q.set('tarama', U3.tarama.param)" in blok
    assert "ucBoyutAktifSorgu();\n            q.set('bicim', bicim);" in blok        # indirme EKRANDAKİ sahneyi ister
    # köprü: /api/quant/* 2B karşılığı olan her 3B modelin ucu Quant kataloğunda var → düğmesi çıkar
    qkat = {m["endpoint"] for m in client.get("/api/quant/catalog").json()["models"]}
    for m in A.katalog():
        if m["uc"].startswith("/api/quant/"):          # Tur-194: 2B grafiği başka kartta duran model `kart`ı gösterir
            assert (m.get("kart") or m["uc"]) in qkat, (m["id"], m["uc"], m.get("kart"))


def test_ingilizce_sozluk_yeni_metinleri_kapsar():
    from tools.pano_i18n import sozluk

    S = sozluk()
    for t in ("Fark", "Farkı kapat", "Parametre taraması", "Tara", "Taramayı kapat", "Zemin konturu",
              "Tıkla = kesit (x ve y boyunca 2B eğri) · Esc = kesiti kapat", "Taranıyor…",
              "SABR Örtük Oynaklık Yüzeyi (Hagan 2002)", "Kalıcılık Manzarası Zaman İçinde (TDA)",
              "ABD Hazine Verim Eğrisi Yüzeyi (tarih × vade)", "Gözlenen getiri", "NSS uyumu"):
        assert t in S, t
