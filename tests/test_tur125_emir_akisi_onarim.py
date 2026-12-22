"""Tur-125 — Emir Akışı'nın eksik/hatalı yerleri (hepsi gerçek veride yeniden üretildi, rapor §1).

Dört soru kilitlenir:
  1. KRİPTO KAPSAMI — 2-4 saatlik pencere yalnız ısıtılan son 60 dk'yı UYARISIZ çiziyordu → kaydedici istenince GERİYE
     doldurur (kimlikler tekil/ardışık), aynı anı ikinci kez denemez, eksik kapsam uyarıyla söylenir.
  2. HİSSE KIRPILMASI — tavan bayrağı depoya yapışıyordu → yalnız İSTENEN pencere kırpılmış çekimin önüne taşıyorsa.
  3. GEX — seans dışında Yahoo zinciri bid/ask 0, IV 0,00001, OI 0 verir ve uç "Net GEX 0 $ · nötr" basıyordu →
     kotasyonsuz/IV<%1 satır ölçülmemiş, OI'si 0 vade atlanır, hiçbiri kalmazsa nedenli `ok: false`.
  4. PANO — zaman→x bar SIRASIYLA (işlemsiz dilimde baloncuk/ısı kayıyordu), görünenden önce doğan açık FVG çizilir,
     eksen etiketleri çakışmaz, geçersiz pencere/bar bileşimi geçerli bara çekilir, geçmişe kaydırılmış görünüm yeni
     barda kaymaz, "⚠" ayrı düğümde (İngilizce kipte uyarı çevrilmiyordu), yeni metinler sözlükte; elle kademe
     adımının otomatiğe dönmesi uyarıyla söylenir.
Ağ YOK: her dış çağrı enjekte edilen sahtelerle.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nihai.data import orderflow as O
from tests.test_tur103_emir_akisi import _SahteBinance

KOK = Path(__file__).resolve().parents[1]
HTML = (KOK / "nihai" / "web" / "web_dashboard.html").read_text(encoding="utf-8")
NODE = shutil.which("node")


def _bekle(r: O.CryptoRecorder, sn: float = 5.0) -> None:
    t0 = time.monotonic()
    while r.genisliyor and time.monotonic() - t0 < sn:
        time.sleep(0.01)
    assert not r.genisliyor


# --------------------------------------------------------------------------- 1. kripto kapsamı
def test_kaydedici_istenince_geriye_doldurur_tekil_ardisik_ve_bir_kez_dener(monkeypatch):
    simdi = 1_790_000_000_000
    monkeypatch.setattr(O, "_simdi_ms", lambda: simdi)
    sahte = _SahteBinance(simdi, n=6000)
    r = O.CryptoRecorder("TESTUSDT", get=sahte, isitma_dk=10)
    r._isit()
    assert r.kapsam_ms() >= simdi - 10 * 60_000 and r.denenen_ms == simdi - 10 * 60_000
    assert r.genislet(5) is False                                    # ısıtmanın kapsadığı an yeniden denenmez
    assert r.genislet(60) is True
    _bekle(r)
    t = r.islemler()[0]
    beklenen = sahte.T[sahte.T >= simdi - 60 * 60_000]
    assert t.tolist() == beklenen.tolist()                           # tekil, sıralı, eksiksiz (60 dk)
    assert np.all(np.diff(r._a) == 1) and r._a[-1] == sahte.idler[-1]  # kimlik zinciri kopuksuz
    n_istek = len(sahte.istek)
    assert r.genislet(60) is False and r.genislet(30) is False      # aynı/daha yakın an ikinci kez DENENMEZ
    assert len(sahte.istek) == n_istek


def test_genisletme_hatasi_kaydedilir_ve_bayrak_iner(monkeypatch):
    simdi = 1_790_000_000_000
    monkeypatch.setattr(O, "_simdi_ms", lambda: simdi)
    sahte = _SahteBinance(simdi, n=3000)
    r = O.CryptoRecorder("TESTUSDT", get=sahte, isitma_dk=10)
    r._isit()

    def patla(yol, prm):
        raise ConnectionError("ağ yok")
    r._get = patla
    assert r.genislet(40) is True
    _bekle(r)
    assert r.hata and "geriye doldurma" in r.hata and r.kapsam_ms() >= simdi - 10 * 60_000


class _Kayit:
    """`_kripto_akisi`ın beklediği kaydedici yüzeyi; yalnız son 10 dk'nın işlemini tutar."""

    def __init__(self, genisler=True):
        import threading
        self.hazir, self.hata, self.baslangic_ms, self.aralik_sn, self.isitma_dk = threading.Event(), None, 0, 3.0, 60
        self.hazir.set()
        self.genisliyor, self._genisler, self.cagri = False, genisler, []
        self.t = np.arange(1_790_000_000_000 - 600_000, 1_790_000_000_000, 1000, dtype=np.int64)

    def genislet(self, dakika):
        self.cagri.append(dakika)
        self.genisliyor = self._genisler
        return self._genisler

    def islemler(self):
        n = self.t.size
        return self.t, 100 + (np.arange(n) % 9) / 100, np.full(n, 0.5), np.where(np.arange(n) % 2, 1, -1).astype(np.int8)

    def goruntuler(self):
        return []


def test_kripto_penceresi_kapsamdan_uzunsa_genisletir_ve_soyler():
    k = _Kayit()
    d = O.emir_akisi("TESTUSDT", dakika=60, bar_sn=60, kaydedici_al=lambda s: k)
    assert d["ok"] and k.cagri == [60]
    assert any(u.startswith("Kaydedici şimdilik son 10 dk") and "dolduruluyor" in u for u in d["uyari"])
    assert d["kaydedici"]["kapsam"] == int(k.t[0]) and d["kaydedici"]["genisliyor"] is True
    k2 = _Kayit(genisler=False)                                      # denenmiş ama veri yok: yalan "dolduruluyor" yok
    d2 = O.emir_akisi("TESTUSDT", dakika=60, bar_sn=60, kaydedici_al=lambda s: k2)
    assert any("işlem bulunamadı" in u for u in d2["uyari"]) and not any("dolduruluyor" in u for u in d2["uyari"])
    k3 = _Kayit()
    d3 = O.emir_akisi("TESTUSDT", dakika=10, bar_sn=60, kaydedici_al=lambda s: k3)
    assert k3.cagri == [] and not any(u.startswith("Kaydedici") for u in d3["uyari"])


# --------------------------------------------------------------------------- 2. hisse kırpılması
def test_kirpilma_uyarisi_istenen_pencereye_gore(monkeypatch):
    O._HISSE_DEPO.clear()
    son = datetime(2026, 11, 24, 19, 0, tzinfo=UTC)
    bas_veri = son - timedelta(minutes=66)                           # tavan yalnız son 66 dk'yı bıraktı

    def cek(sym, bas, bit, feed, limit):
        a = max(bas, bas_veri)
        ms = np.arange(int(a.timestamp() * 1000) + 1, int(bit.timestamp() * 1000), 1000, dtype=np.int64)
        return O.Islemler(ms, 10 + (ms % 7) / 100, np.ones(ms.size), kirpildi=bas < bas_veri)

    _, k4 = O.hisse_islemleri("ZZK", "sip", son - timedelta(minutes=240), son, cek=cek)
    _, k60 = O.hisse_islemleri("ZZK", "sip", son - timedelta(minutes=60), son, cek=cek)
    _, k180 = O.hisse_islemleri("ZZK", "sip", son - timedelta(minutes=180), son, cek=cek)
    assert (k4, k60, k180) == (True, False, True)                    # eskiden (True, True, True)

    # Kırpılmamış çekim: pencerenin başında işlem olmaması (ince sembol) bir KIRPILMA değildir.
    def seyrek(sym, bas, bit, feed, limit):
        ms = np.arange(int(bas.timestamp() * 1000) + 600_000, int(bit.timestamp() * 1000), 1000, dtype=np.int64)
        return O.Islemler(ms, 10 + (ms % 7) / 100, np.ones(ms.size), kirpildi=False)
    assert O.hisse_islemleri("ZZL", "sip", son - timedelta(minutes=60), son, cek=seyrek)[1] is False

    # Artım kırpıldı (artımın başı x.t[0]): x.t[0]'dan önce başlayan pencere eksik, sonrası tam.
    son2 = son + timedelta(minutes=30)

    def artim(sym, bas, bit, feed, limit):
        a = bit - timedelta(minutes=10)
        ms = np.arange(int(a.timestamp() * 1000), int(bit.timestamp() * 1000), 1000, dtype=np.int64)
        return O.Islemler(ms, 10 + (ms % 7) / 100, np.ones(ms.size), kirpildi=True)
    _, k_once = O.hisse_islemleri("ZZK", "sip", son2 - timedelta(minutes=60), son2, cek=artim, tazelik_sn=0.0)
    _, k_sonra = O.hisse_islemleri("ZZK", "sip", son2 - timedelta(minutes=5), son2, cek=artim, tazelik_sn=0.0)
    assert (k_once, k_sonra) == (True, False)
    O._HISSE_DEPO.clear()


def test_elle_kademe_adimi_otomatige_donunce_uyarir():
    t = np.arange(0, 600_000, 1000, dtype=np.int64)
    p = 100 + (t % 50_000) / 1e4
    q = np.ones(t.size)
    s = np.where(t % 2000 == 0, 1, -1).astype(np.int8)
    assert O._paketle(t, p, q, s, 60, 0.0, 0.01, 50)["uyari"] == []
    assert O._paketle(t, p, q, s, 60, 0.05, 0.01, 50)["uyari"] == []
    u = O._paketle(t, p, q, s, 60, 0.000001, 0.01, 50)
    assert u["adim"] != 0.000001 and len(u["uyari"]) == 1 and u["uyari"][0].startswith("Elle kademe adımı 1e-06")


# --------------------------------------------------------------------------- 3. GEX
def _seans_disi(k, oi=0.0):
    """Yahoo'nun seans dışı zinciri: bid/ask 0, IV 0,00001 (ya da 1/64 artığı), OI 0."""
    return pd.DataFrame({"strike": k, "openInterest": np.full(k.size, oi), "bid": 0.0, "ask": 0.0,
                         "impliedVolatility": np.where(np.arange(k.size) % 3 == 0, 0.015625, 1e-5)})


def _seans_ici(k, iv=0.3, oi=500.0):
    return pd.DataFrame({"strike": k, "openInterest": np.full(k.size, oi), "bid": 1.0, "ask": 1.1,
                         "impliedVolatility": np.full(k.size, iv)})


def test_gex_temizle_kotasyonsuz_ve_fiziksiz_iv_olculmemis():
    k = np.arange(90.0, 111.0, 2.5)
    assert O.gex_temizle(_seans_disi(k)) == (None, k.size)           # tamamı ölçülmemiş
    karisik = _seans_ici(k)
    karisik.loc[[0, 1], ["bid", "ask"]] = 0.0                        # iki satır kotasyonsuz
    karisik.loc[2, "impliedVolatility"] = 0.004                      # bir satır fiziksiz IV
    karisik.loc[3, "bid"] = 0.0                                      # yalnız ask var → ölçülmüş
    t, n = O.gex_temizle(karisik)
    assert n == 3 and list(t["strike"]) == list(k[3:])
    d = {"strike": k, "openInterest": np.full(k.size, 5.0), "impliedVolatility": np.full(k.size, 0.4)}
    d["impliedVolatility"][0] = 0.005
    t, n = O.gex_temizle(d)                                          # kotasyon kolonu yok (Bybit/OKX): yalnız IV tabanı
    assert n == 1 and t["strike"].size == k.size - 1


def test_gex_toplu_oi_sifir_vade_atlanir_hicbiri_yoksa_none():
    k = np.arange(80.0, 121.0, 2.5)
    assert O.gex_toplu([("V1", 0.02, _seans_disi(k), _seans_disi(k)),
                        ("V2", 0.05, _seans_disi(k), _seans_disi(k))], 100.0) is None
    oisiz = _seans_ici(k, oi=0.0)
    g = O.gex_toplu([("BOS", 0.02, oisiz, oisiz), ("IYI", 0.05, _seans_ici(k), _seans_ici(k, iv=0.35))], 100.0)
    assert [(v["vade"], v.get("neden")) for v in g["vadeler"]] == [("BOS", "OI tamamen 0 (ölçülmemiş)"), ("IYI", None)]
    assert g["n_satir"] == 4 * k.size and g["n_atilan"] == 0
    tek = O.gex_toplu([("IYI", 0.05, _seans_ici(k), _seans_ici(k, iv=0.35))], 100.0)
    assert g["net"] == tek["net"] and g["strikes"] == tek["strikes"]


class _Saglayici:
    def __init__(self, zincir):
        self.zincir = zincir

    def get_option_chain(self, sym, expiry):
        if expiry is None:
            return {"underlying_price": 100.0, "all_expiries": ["E1", "E2"]}
        c, p = self.zincir(expiry)
        return {"calls": c, "puts": p, "expiry": expiry}


def test_hisse_gex_seans_disi_zincirde_nedenli_red_kismi_zincirde_uyari(monkeypatch):
    from nihai.web import api_orderflow as A
    from nihai.web import api_quant
    k = np.arange(80.0, 121.0, 2.5)
    monkeypatch.setattr(api_quant, "_expiry_years", lambda e: {"E1": 2 / 365, "E2": 9 / 365}[e])
    monkeypatch.setattr(api_quant, "_provider", lambda: _Saglayici(lambda e: (_seans_disi(k), _seans_disi(k))))
    g = A._hisse_gex("ZZK")
    assert g["ok"] is False and "kotasyon yok" in g["reason"] and "seans" in g["reason"]
    def kismi(e):                                                    # E1 seans dışı, E2 tam → tam yarısı atılır
        return (_seans_ici(k), _seans_ici(k)) if e == "E2" else (_seans_disi(k), _seans_disi(k))
    monkeypatch.setattr(api_quant, "_provider", lambda: _Saglayici(kismi))
    g = A._hisse_gex("ZZK")
    assert g["ok"] is True and g["n_atilan"] == 2 * k.size and g["n_satir"] == 4 * k.size
    assert g["uyari"] == []                                         # yarısı atıldı: eşik "yarıdan FAZLA"

    def cogu_atilan(e):                                              # E2'nin putlarından yalnız 3'ü ölçülmüş
        if e == "E2":
            return _seans_ici(k), pd.concat([_seans_ici(k[:3]), _seans_disi(k[3:])])
        return _seans_disi(k), _seans_disi(k)
    monkeypatch.setattr(api_quant, "_provider", lambda: _Saglayici(cogu_atilan))
    g = A._hisse_gex("ZZK")
    assert g["ok"] is True and len(g["uyari"]) == 1 and "kotasyonsuz" in g["uyari"][0]


# --------------------------------------------------------------------------- 4. pano
def test_pano_sabitleri_ve_ceviri_anahtarlari():
    from nihai.web import api_orderflow as A
    assert int(re.search(r"const OF_EN_COK_BAR = (\d+);", HTML).group(1)) == A.EN_COK_BAR
    soz = json.loads((KOK / "nihai" / "web" / "pano_en.json").read_text(encoding="utf-8"))
    for anahtar in ("· Bar {0} sn'ye çekildi: {1} dk için en çok {2} bar", "Güncellendi {0} · {1} sn'de bir yenilenir{2}",
                    "· {0} vade atlandı ({1})", "{0} vade ({1}){2} · atılan satır {3}{4} · kaynak {5} · {6}{7}",
                    "Kaydedici şimdilik son {0} dk'nın işlemini tutuyor; pencerenin daha eski kısmı geriye doğru "
                    "dolduruluyor (birkaç saniye)",
                    "Elle kademe adımı {0} bu aralıkta {1} kademe eder (> 1000) → otomatik adım kullanıldı",
                    "OI tamamen 0 (ölçülmemiş)", "bir tarafta ölçülmüş IV + OI + kotasyon yok"):
        assert anahtar in soz, anahtar
    assert "· {0} vade atlandı (bir tarafında IV+OI yok)" not in soz   # bayat anahtar kaldırıldı


_CIZ = r"""
const fs = require("fs"); const vm = require("vm");
const html = fs.readFileSync(process.argv[2], "utf8"); const S = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const blok = /<script>\s*\/\/ ===== \[pano modülü m11-emir-akisi\][\s\S]*?<\/script>/.exec(html)[0].replace(/<\/?script>/g, "");
let kayit = [];
const ctx = new Proxy({ fillStyle: "" }, { get(t, k) { if (k in t) return t[k];
  return (...a) => { if (k === "fillRect" || k === "fillText") kayit.push([k, t.fillStyle, ...a]); }; },
  set(t, k, v) { t[k] = v; return true; } });
const el = (ek) => Object.assign({ checked: true, value: "50", style: {}, clientWidth: 1400, clientHeight: 660, width: 0,
  height: 0, offsetWidth: 100, offsetHeight: 40, textContent: "", innerHTML: "", classList: { contains: () => true },
  getContext: () => ctx, addEventListener() {}, getBoundingClientRect: () => ({ left: 0, top: 0 }) }, ek || {});
const dom = {};
const document = { getElementById: (id) => (dom[id] = dom[id] || el()), createElement: () => el(), querySelector: () => null };
const istek = [];
async function apiCall(yol) { istek.push(yol); await Promise.resolve();
  return yol.startsWith("orderflow/gex") ? { ok: false, reason: "test" } : JSON.parse(JSON.stringify(S.veri2)); }
const sb = { document, window: {}, console, Math, JSON, Number, String, Date, Array, Object, Map, Set, isFinite,
             URLSearchParams, Promise, apiCall, setTimeout: () => 1, clearTimeout() {}, process };
sb.window = sb; sb.window.__PANO_MODULLERI = []; sb.window.devicePixelRatio = 1; sb.addEventListener = () => {};
vm.createContext(sb); vm.runInContext(blok, sb);
Object.assign(sb, { dom, istek, S, kayitAl: () => { const k = kayit; kayit = []; return k; } });
vm.runInContext(`(async () => {
  const o = {};
  document.getElementById("of-k-gex").checked = false;
  // A) hizalama: boşluklu barlarda her an kendi barının sütununa düşer, T(X(t)) = t. Tur-126: sütun = zaman dilimi
  // (bar sırası değil); bar da baloncuk da aynı doğrusal eşlemeyle konumlanır.
  OF.veri = JSON.parse(JSON.stringify(S.veri)); OF.n = null; OF.kaydir = 0; kayitAl(); ofCiz();
  const G = OF.geo;
  o.hiza = G.gor.map((b, i) => Math.floor((G.X(b.t + S.ic_ms) - G.x0) / G.bw) === G.k[i]
                               && Math.abs(G.xb(i) - (G.x0 + G.k[i] * G.bw)) < 1e-9);
  o.ters = G.gor.map((b) => Math.abs(G.T(G.X(b.t + S.ic_ms)) - (b.t + S.ic_ms)) < 1e-6);
  o.siraEsit = G.gor.map((b, i) => G.k[i] === i);
  // C) eksen etiketleri: çakışmasız
  const ax = G.W - G.AW + 5;
  const ys = kayitAl().filter((k) => k[0] === "fillText" && k[3] === ax && /^(POC|VAH|VAL|VWAP|[0-9])/.test(String(k[2])))
                      .map((k) => k[4]).sort((a, b) => a - b);
  o.etiketN = ys.length; o.etiketMinAra = Math.min(...ys.slice(1).map((y, i) => y - ys[i]));
  // C2) ekran dışı GEX seviyeleri eksenin ucunda yığılır: üstte de altta da grafikten TAŞMAZ ve çakışmaz
  document.getElementById("of-k-gex").checked = true; OF.gexSym = OF.veri.symbol;
  o.uclar = [];
  for (const [fl, cw, pw] of [[G.hi + 5, G.hi + 6, G.lo - 5], [G.lo - 6, G.hi + 6, G.lo - 5]]) {
    OF.gex = { ok: true, flip: fl, call_wall: cw, put_wall: pw, strikes: [] };
    kayitAl(); ofCiz();
    const H = OF.geo, ax2 = H.W - H.AW + 5;
    const y2 = kayitAl().filter((k) => k[0] === "fillText" && k[3] === ax2).map((k) => k[4]).sort((a, b) => a - b);
    o.uclar.push({ ust: y2[0] - (H.y0 + 8), alt: (H.y1 - 8) - y2[y2.length - 1],
                   ara: Math.min(...y2.slice(1).map((y, i) => y - y2[i])) });
  }
  document.getElementById("of-k-gex").checked = false; OF.gex = null;
  // B) görünenden önce doğan açık FVG sol kenardan çizilir
  OF.veri.yapilar = { fvg: { n: 1, n_acik: 1, acik: [{ t: OF.veri.bars[1].t, yon: 1, alt: S.fvg_alt, ust: S.fvg_ust }] },
                      supurme: null, emilim: null, pencere: 20 };
  OF.n = 3; OF.kaydir = 0; kayitAl(); ofCiz();
  o.fvg = kayitAl().filter((k) => k[0] === "fillRect" && k[1] === "rgba(34,197,94,0.13)").map((k) => k[2]);
  // E) geçmişe kaydırılmış görünüm yeni barlarda yerinde kalır
  OF.veri = JSON.parse(JSON.stringify(S.veri)); OF.n = 3; OF.kaydir = 2;
  document.getElementById("of-dk").value = "60"; document.getElementById("of-bar").value = "15";
  await ofYukle(); o.kaydir = OF.kaydir;
  // D) geçersiz pencere/bar → en küçük geçerli bar
  OF.veri = null; istek.length = 0;
  document.getElementById("of-dk").value = "240";
  dom["of-bar"] = Object.assign(document.getElementById("of-bar"), { value: "5",
    options: ["5", "10", "15", "30", "60", "120", "300", "900"].map((v) => ({ value: v })) });
  await ofYukle();
  o.istek = istek.filter((x) => x.startsWith("orderflow?"))[0]; o.barSec = dom["of-bar"].value;
  o.durum = dom["of-durum"].textContent;
  // F) uyarı işareti ayrı düğümde
  ofBilgi(Object.assign(JSON.parse(JSON.stringify(S.veri)), { uyari: ["Deneme uyarısı"] }));
  o.bilgi = dom["of-bilgi"].innerHTML;
  console.log(JSON.stringify(o));
})().catch((e) => { console.error(e && e.stack || e); process.exitCode = 3; });`, sb);
"""


def _bosluklu_veri(bar_sn=15):
    """İşlemsiz dilimli 15 sn'lik barlar (ince sembol / IEX): 0,1,2,10,11,20,21,22 numaralı dilimlerde işlem var."""
    t0 = 1_790_000_100_000 - 1_790_000_100_000 % (bar_sn * 1000)
    ts, ps = [], []
    for k in (0, 1, 2, 10, 11, 20, 21, 22):
        for j in range(5):
            ts.append(t0 + k * bar_sn * 1000 + j * 2000)
            ps.append(100.0 + ((k + j) % 4) * 0.01)
    t, p = np.array(ts, dtype=np.int64), np.array(ps)
    q, s = np.full(t.size, 10.0), O.tick_kurali(p)
    v = O._paketle(t, p, q, s, bar_sn, 0.01, 0.01, 20)
    v.update({"ok": True, "symbol": "X", "feed": "iex", "piyasa": "hisse", "kaynak": "test", "taraf_yontemi": "tick",
              "bas": int(t[0]), "son": int(t[-1]), "yenile_sn": 5, "isi": None, "isi_neden": "yok", "yapilar": None})
    v["profil"].update({"poc": 100.01, "vah": 100.02, "val": 100.01})       # son fiyat/VWAP'la üst üste binecek
    v["avwap"] = dict(v["avwap"] or {}, son=100.02, vwap=[None] * len(v["bars"]))
    return v


@pytest.mark.skipif(NODE is None, reason="node kurulu değil — JS ölçülemedi")
def test_pano_hizalama_fvg_etiket_bar_kisiti_kaydirma_ve_uyari_dugumu(tmp_path):
    v = _bosluklu_veri()
    v2 = json.loads(json.dumps(v))
    son_t = v["bars"][-1]["t"]
    for i in (1, 2):                                                 # iki yeni bar sona eklenir
        b = dict(v["bars"][-1], t=son_t + i * 15_000)
        v2["bars"].append(b)
    senaryo = {"veri": v, "veri2": v2, "ic_ms": 7_000, "fvg_alt": 100.005, "fvg_ust": 100.015}
    (tmp_path / "s.json").write_text(json.dumps(senaryo), encoding="utf-8")
    (tmp_path / "c.js").write_text(_CIZ, encoding="utf-8")
    (tmp_path / "p.html").write_text(HTML, encoding="utf-8")
    r = subprocess.run([NODE, str(tmp_path / "c.js"), str(tmp_path / "p.html"), str(tmp_path / "s.json")],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[:800]
    o = json.loads(r.stdout)
    assert all(o["hiza"]) and all(o["ters"]) and len(o["hiza"]) == 8
    assert not all(o["siraEsit"])                                    # kurgu AYIRT EDİCİ: sıra eşlemesi boşlukta kayardı
    assert o["etiketN"] >= 4 and o["etiketMinAra"] >= 16 - 1e-9
    for u in o["uclar"]:                                             # üst yığın (▲▲) ve alt yığın (▼▼) içeride kalır
        assert u["ust"] >= -1e-9 and u["alt"] >= -1e-9 and u["ara"] >= 16 - 1e-9, u
    assert o["fvg"] == [0]                                           # görünenden önce doğdu → sol kenar (x0 = 0)
    assert o["kaydir"] == 4                                          # 2 + yeni gelen 2 bar
    assert "bar=10" in o["istek"] and o["barSec"] == "10" and "Bar 10 sn'ye çekildi" in o["durum"]   # 240 dk × 5 sn = 2880
    assert "⚠ <span>Deneme uyarısı</span>" in o["bilgi"]
