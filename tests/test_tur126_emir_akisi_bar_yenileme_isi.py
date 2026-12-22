"""Tur-126 — Emir Akışı: 5 sn'lik bar, 60 sn'nin altında yenileme, daha çok bar, ısı haritası görünürlüğü.

Kullanıcı isteği: *"grafik bar görünüşü 5 sn'lik olsun, yenilenme 60 sn'den kısa olsun, grafikteki bar sayısını
artıralım ve galiba ısı haritası çalışmıyor"*. Ölçüm: ısı haritası kriptoda çalışıyordu (2 dk'da 39 sütun / 2.164 hücre);
"çalışmıyor" algısı varsayılan sembolün hisse olmasından (ücretsiz L2 yok, not yalnız bilgi satırındaydı), kripto
kaydının sekme açılınca başlamasından ve kaydedicinin 10 dk boşta durmasından geliyordu.

Kilitler:
- bar seçenekleri 5/10 sn, varsayılan 5 sn; pano tavanı = uç tavanı = 1440 bar; varsayılan pencere tavana sığar
- kapalı seansta yenileme 15 sn, ama canlı pencere yoklaması sembol başına en çok 15 sn'de bir (çağıranın saatiyle)
- yenileme süreleri: çapalı 15 · SIP 10 · IEX 5 · kripto 3 sn (hepsi 60'ın altında)
- ısı haritası sütun tavanı bar sayısını izler (240..900); kaydedici 30 dk boşta kalınca durur
- grafiğin ÜSTÜNDE ısı haritası notu: hisse → L2 yok · kripto boş → birikiyor · kayıt pencere ortasında başladı →
  kesikli çizgi + "kayıt başı" · kayıt pencereden sonra → "bu aralıkta defter kaydı yok"

Kullanıcının ikinci mesajı: *"grafikte en son 16.36 barı var"*. Kök neden: x ekseni bar SIRASIYDI (Tur-125). İşlem
seyrekleşince ya da durunca (seans öncesi, SIP'in 16 dk gecikmesi) son bar sağ kenara yapışıyor, bayat veri canlı
görünüyordu; IEX'teki tek işlem grafiğin üçte birini kaplıyordu. Kilitler:
- x ekseni ZAMAN dilimidir: sağ kenar pencerenin sonu, işlemsiz dilim boş, bar/baloncuk aynı doğrusal eşleme
- varsayılan kaynak `karma` = SIP geçmişi + son 16 dk IEX (canlı kuyruk, zamanda örtüşmez); seans kapalıysa SIP'e çapalı
- grafiğin üstünde: kuyruk sınırı (kesikli) · SIP gecikmesi · çapalı pencere · son işlemden sonraki boşluk · ölçek dışı uç
- dikey ölçek aykırı baskıya karşı sağlam (seans dışı TRF tek lotu ölçeği ezmez)
- eski (yeniden başlatılmamış) sunucu `karma`yı tanımazsa pano SIP'e düşer ve söyler
- artımlı çekim tazeliği kaynağın yenilemesinin altında (IEX 4 < 5 sn, SIP 9 < 10 sn)
"""
from __future__ import annotations

import inspect
import json
import re
import shutil
import subprocess
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from nihai.data import orderflow as O
from tests.test_tur125_emir_akisi_onarim import _bosluklu_veri

KOK = Path(__file__).resolve().parents[1]
HTML = (KOK / "nihai" / "web" / "web_dashboard.html").read_text(encoding="utf-8")
NODE = shutil.which("node")


def _secim(kimlik: str) -> str:
    return re.search(rf'<select id="{kimlik}"[^>]*>(.*?)</select>', HTML, re.S).group(1)


# ---------------------------------------------------------------------------
# bar seçenekleri + tavan
# ---------------------------------------------------------------------------
def test_bar_secenekleri_5_ve_10_sn_varsayilan_5():
    assert O.BAR_SN[:2] == (5, 10) and set(O.BAR_SN) >= {15, 30, 60, 120, 300, 900}
    s = _secim("of-bar")
    degerler = [int(v) for v in re.findall(r'<option value="(\d+)"', s)]
    assert degerler == list(O.BAR_SN)                                    # pano ↔ arka uç aynı küme
    secili = re.findall(r'<option value="(\d+)" selected', s)
    assert secili == ["5"]                                               # tek varsayılan: 5 sn


def test_bar_tavani_pano_ve_uc_ayni_varsayilan_pencere_sigar(monkeypatch):
    from nihai.web import api_orderflow as A
    assert A.EN_COK_BAR == 1440
    assert int(re.search(r"const OF_EN_COK_BAR = (\d+);", HTML).group(1)) == A.EN_COK_BAR
    dk = int(re.search(r'<option value="(\d+)" selected', _secim("of-dk")).group(1))
    assert dk * 60 // 5 <= A.EN_COK_BAR                                 # varsayılan 60 dk × 5 sn = 720 bar
    gelen = []
    monkeypatch.setattr(A.OF, "emir_akisi", lambda sym, **k: gelen.append((sym, k)) or {"ok": True})
    assert A.orderflow(symbol="AAPL", minutes=120, bar=5)["ok"]          # 1440 bar: sınırda kabul
    assert gelen[-1][1]["bar_sn"] == 5 and gelen[-1][1]["dakika"] == 120
    assert A.orderflow(symbol="AAPL", minutes=240, bar=10)["ok"]         # 1440 bar
    r = A.orderflow(symbol="AAPL", minutes=121, bar=5)                   # 1452 bar
    assert not r["ok"] and "1452 bar" in r["reason"] and len(gelen) == 2


# ---------------------------------------------------------------------------
# kapalı seans yoklaması (çağıranın saatiyle sınırlı)
# ---------------------------------------------------------------------------
def _kapali_seans():
    kapanis = [datetime(2026, 10, 2, 20, 0, tzinfo=UTC)]                # cuma son işlem
    cagrilar: list[tuple[datetime, datetime, int]] = []

    def cek(symbol, bas, son, feed, limit):
        cagrilar.append((bas, son, limit))
        if bas > kapanis[0]:
            return O._bos()
        ust = min(son, kapanis[0])
        if limit == 1:
            return O.Islemler(np.array([int(ust.timestamp() * 1000) - 1]), np.array([100.0]), np.array([10.0]))
        t = np.arange(int(bas.timestamp() * 1000), int(ust.timestamp() * 1000), 1000, dtype=np.int64)
        return O.Islemler(t, 100 + (t % 7) / 100, np.full(t.size, 10.0))

    return kapanis, cagrilar, cek


@pytest.fixture
def temiz():
    O._HISSE_DEPO.clear(); O._CAPA.clear(); O._BOS_YOKLAMA.clear()
    yield
    O._HISSE_DEPO.clear(); O._CAPA.clear(); O._BOS_YOKLAMA.clear()


def test_kapali_seans_yoklamasi_sembol_basina_15_sn_de_bir(temiz):
    assert O.BOS_YOKLAMA_SN == 15.0
    kapanis, cagrilar, cek = _kapali_seans()
    s0 = datetime(2026, 10, 3, 12, 0, tzinfo=UTC)                      # cumartesi
    ilk = O._hisse_akisi("AAA", 60, 5, "iex", 0.0, 50, s0, cek)
    assert ilk["ok"] and len(cagrilar) == 3 and ilk["yenile_sn"] == 15  # boş yoklama + çapa + çapalı pencere

    def yenile(sn):
        n0 = len(cagrilar)
        d = O._hisse_akisi("AAA", 60, 5, "iex", 0.0, 50, s0 + timedelta(seconds=sn), cek)
        assert d["ok"] and d["n_islem"] == ilk["n_islem"] and d["son"] == ilk["son"] and d["yenile_sn"] == 15
        return [c for c in cagrilar[n0:]]

    assert yenile(5) == [] and yenile(14.9) == []                       # 15 sn dolmadan Alpaca'ya gidilmez
    y = yenile(15)
    assert len(y) == 1 and y[0][0] > kapanis[0]                         # yalnız "seans açıldı mı?" yoklaması
    assert yenile(20) == []                                             # sınır son yoklamadan sayılır
    O._BOS_YOKLAMA[("AAA", "iex")] = s0 + timedelta(hours=1)            # ileride kalmış damga sınır sayılmaz
    y = yenile(21)
    assert len(y) == 1 and y[0][0] > kapanis[0]
    # çapa önbelleği düşmüşse (5 dk) damga yoklamayı engellemez: önce canlı pencere, sonra çapa
    O._CAPA.clear()
    O._BOS_YOKLAMA[("AAA", "iex")] = s0 + timedelta(seconds=30)
    y = yenile(31)
    assert y and y[0][0] > kapanis[0] and any(c[2] == 1 for c in y)
    # seans açılınca canlı veriye ve canlı hıza dönülür; damga temizlenir
    kapanis[0] = s0 + timedelta(hours=3)
    acik = O._hisse_akisi("AAA", 60, 5, "iex", 0.0, 50, s0 + timedelta(minutes=2), cek)
    assert acik["ok"] and acik["son"] > ilk["son"] and acik["uyari"] == [] and acik["yenile_sn"] == 5
    assert ("AAA", "iex") not in O._BOS_YOKLAMA


def test_yoklama_sinirlamasi_sembol_ve_kaynak_basina_ayri(temiz):
    _, cagrilar, cek = _kapali_seans()
    s0 = datetime(2026, 10, 3, 12, 0, tzinfo=UTC)
    O._hisse_akisi("AAA", 60, 5, "iex", 0.0, 50, s0, cek)
    n0 = len(cagrilar)
    d = O._hisse_akisi("AAA", 60, 5, "sip", 0.0, 50, s0 + timedelta(seconds=2), cek)   # aynı sembol, başka kaynak
    assert d["ok"] and d["yenile_sn"] == 15 and len(cagrilar) > n0


# ---------------------------------------------------------------------------
# yenileme süreleri + ısı haritası sütun tavanı + kaydedici boşta süresi
# ---------------------------------------------------------------------------
class _SahteKaydedici:
    def __init__(self, dakika_geri: int = 90):
        self.hazir = threading.Event(); self.hazir.set()
        son = 1_790_000_000_000
        self._t = np.arange(son - dakika_geri * 60_000, son, 1000, dtype=np.int64)
        self._p = 100 + (self._t % 11) / 100
        self.hata, self.isitma_dk, self.aralik_sn, self.genisliyor = None, 60, 3.0, False
        self.baslangic_ms = int(self._t[0])
        fiyat = np.round(np.arange(99.9, 100.2, 0.01), 2)
        self._g = [(int(t), fiyat, np.full(fiyat.size, 1.0), 100.04, 100.05) for t in self._t[::3]]

    def islemler(self):
        return self._t, self._p, np.full(self._t.size, 0.5), np.where(self._t % 2 == 0, 1, -1).astype(np.int8)

    def goruntuler(self):
        return self._g

    def genislet(self, dakika):
        return False


@pytest.mark.parametrize(("dakika", "bar_sn", "sutun"), [(60, 5, 720), (60, 60, 240), (240, 5, 900), (120, 10, 720)])
def test_kripto_isi_sutun_tavani_bar_sayisini_izler(monkeypatch, dakika, bar_sn, sutun):
    gelen = []
    asil = O.isi_haritasi

    def kayit(*a, **k):
        gelen.append(k["en_cok_sutun"])
        return asil(*a, **k)

    monkeypatch.setattr(O, "isi_haritasi", kayit)
    r = _SahteKaydedici(dakika_geri=dakika + 5)
    d = O._kripto_akisi("BTCUSDT", dakika, bar_sn, 0.0, 50, lambda s: r)
    assert d["ok"] and gelen == [sutun] and d["yenile_sn"] == 3
    assert d["isi"] is not None and len(d["isi"]["t"]) <= sutun


def test_yenileme_sureleri_60_sn_altinda(temiz):
    _, _, cek = _kapali_seans()
    s0 = datetime(2026, 10, 3, 12, 0, tzinfo=UTC)
    capali = O._hisse_akisi("AAA", 60, 5, "iex", 0.0, 50, s0, cek)["yenile_sn"]
    acik_saat = datetime(2026, 10, 2, 19, 30, tzinfo=UTC)               # cuma seans içi (kapanıştan önce)
    iex = O._hisse_akisi("BBB", 60, 5, "iex", 0.0, 50, acik_saat, cek)["yenile_sn"]
    sip = O._hisse_akisi("CCC", 60, 5, "sip", 0.0, 50, acik_saat, cek)["yenile_sn"]
    r = _SahteKaydedici()
    kripto = O._kripto_akisi("BTCUSDT", 60, 5, 0.0, 50, lambda s: r)["yenile_sn"]
    assert (capali, sip, iex, kripto) == (15, 10, 5, 3)
    assert max(capali, sip, iex, kripto) < 60


def test_kaydedici_30_dk_bosta_durur():
    assert inspect.signature(O.CryptoRecorder.__init__).parameters["bosta_sn"].default == 1800.0


def test_isi_notu_ceviri_anahtarlari():
    soz = json.loads((KOK / "nihai" / "web" / "pano_en.json").read_text(encoding="utf-8"))
    for anahtar in ("Isı haritası birikiyor: defter kaydı yeni başladı (3 sn'de bir görüntü)",
                    "Isı haritası yok: ABD hisselerinde ücretsiz emir defteri (L2) yok — kripto (BTCUSDT…) seçin",
                    "Bu aralıkta defter kaydı yok — kayıt başı {0}", "← defter kaydı yok", "kayıt başı {0}",
                    "5 sn", "10 sn"):
        assert anahtar in soz, anahtar


# ---------------------------------------------------------------------------
# pano: grafiğin üstündeki ısı haritası notu (node ile gerçek çizim kodu)
# ---------------------------------------------------------------------------
_NOT = r"""
const fs = require("fs"); const vm = require("vm");
const html = fs.readFileSync(process.argv[2], "utf8"); const S = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const blok = /<script>\s*\/\/ ===== \[pano modülü m11-emir-akisi\][\s\S]*?<\/script>/.exec(html)[0].replace(/<\/?script>/g, "");
let kayit = [];
const ctx = new Proxy({ fillStyle: "", textAlign: "left" }, { get(t, k) { if (k in t) return t[k];
  return (...a) => { if (k === "fillText") kayit.push(["yazi", String(a[0]), a[1], t.textAlign]);
                     if (k === "setLineDash" && a[0].length) kayit.push(["kesikli"]);
                     if (k === "moveTo") kayit.push(["git", a[0], a[1]]); }; },
  set(t, k, v) { t[k] = v; return true; } });
const el = (ek) => Object.assign({ checked: true, value: "50", style: {}, clientWidth: 1400, clientHeight: 660, width: 0,
  height: 0, offsetWidth: 100, offsetHeight: 40, textContent: "", innerHTML: "", classList: { contains: () => true },
  getContext: () => ctx, addEventListener() {}, getBoundingClientRect: () => ({ left: 0, top: 0 }) }, ek || {});
const dom = {};
const document = { getElementById: (id) => (dom[id] = dom[id] || el()), createElement: () => el(), querySelector: () => null };
const sb = { document, window: {}, console, Math, JSON, Number, String, Date, Array, Object, Map, Set, isFinite,
             URLSearchParams, Promise, apiCall: async () => ({ ok: false }), setTimeout: () => 1, clearTimeout() {}, process };
sb.window = sb; sb.window.__PANO_MODULLERI = []; sb.window.devicePixelRatio = 1; sb.addEventListener = () => {};
vm.createContext(sb); vm.runInContext(blok, sb);
Object.assign(sb, { S, kayitAl: () => { const k = kayit; kayit = []; return k; } });
vm.runInContext(`(() => {
  document.getElementById("of-k-gex").checked = false;
  const NOT = /^(Isı haritası|Bu aralıkta|← defter|kayıt başı)/;
  const ciz = (d) => { OF.veri = d; OF.n = null; OF.kaydir = 0; kayitAl(); ofCiz();
                       const k = kayitAl(); return { yazi: k.filter((x) => x[0] === "yazi" && NOT.test(x[1])),
                                                     kesikli: k.filter((x) => x[0] === "kesikli").length,
                                                     git: k.filter((x) => x[0] === "git"), G: OF.geo }; };
  const kopya = () => JSON.parse(JSON.stringify(S.veri));
  const o = {};
  o.hisse = ciz(kopya()).yazi.map((x) => x[1]);
  const G = OF.geo, tBas = G.tBas, tSon = G.tSon, x0 = G.x0, X = (t) => Math.round(G.X(t)) + 0.5;
  const kripto = (isi) => Object.assign(kopya(), { piyasa: "kripto", isi,
                                                   kaydedici: { aralik_sn: 3, basladi: 0, goruntu: 0 } });
  const isi = (t0) => ({ t: [t0, t0 + 3000], degerler: [[1, 2], [2, 1]], fiyat0: 100.0, adim: 0.01,
                          bid: [100.0, 100.0], ask: [100.02, 100.02] });
  o.birikiyor = ciz(kripto(null)).yazi.map((x) => x[1]);
  o.bosIsi = ciz(kripto({ t: [], degerler: [], fiyat0: 100, adim: 0.01, bid: [], ask: [] })).yazi.map((x) => x[1]);
  const orta = S.veri.bars[3].t;
  const r = ciz(kripto(isi(orta)));
  const yatay = ciz(kripto(isi(tBas)));                                 // aynı çizim, kayıt pencerenin başında
  o.orta = { yazi: r.yazi.map((x) => [x[1], x[2], x[3]]), x: X(orta), ekKesikli: r.kesikli - yatay.kesikli,
             cizgi: r.git.some((g) => g[1] === X(orta) && g[2] === G.y0),
             cizgiYok: yatay.git.some((g) => g[1] === X(orta) && g[2] === G.y0) };
  o.sonra = ciz(kripto(isi(tSon + 600000))).yazi.map((x) => x[1]);
  o.tamSon = ciz(kripto(isi(tSon))).yazi.map((x) => x[1]);
  o.tamBas = ciz(kripto(isi(tBas))).yazi.map((x) => x[1]);
  o.once = ciz(kripto(isi(tBas - 60000))).yazi.map((x) => x[1]);
  document.getElementById("of-k-isi").checked = false;
  o.kapali = ciz(kopya()).yazi.length;
  o.x0 = x0;
  console.log(JSON.stringify(o));
})()`, sb);
"""


@pytest.mark.skipif(NODE is None, reason="node kurulu değil — JS ölçülemedi")
def test_pano_isi_haritasi_notu_grafigin_ustunde(tmp_path):
    (tmp_path / "s.json").write_text(json.dumps({"veri": _bosluklu_veri()}), encoding="utf-8")
    (tmp_path / "c.js").write_text(_NOT, encoding="utf-8")
    (tmp_path / "p.html").write_text(HTML, encoding="utf-8")
    r = subprocess.run([NODE, str(tmp_path / "c.js"), str(tmp_path / "p.html"), str(tmp_path / "s.json")],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[:800]
    o = json.loads(r.stdout)
    assert len(o["hisse"]) == 1 and "ABD hisselerinde ücretsiz emir defteri (L2) yok" in o["hisse"][0]
    assert len(o["birikiyor"]) == 1 and o["birikiyor"][0].startswith("Isı haritası birikiyor")
    assert o["bosIsi"] == o["birikiyor"]
    # kayıt pencere ortasında başladı: kesikli çizgi + solunda "← defter kaydı yok", sağında "kayıt başı …"
    yazi = {y[0].split(" ")[0]: y for y in o["orta"]["yazi"]}
    assert o["orta"]["ekKesikli"] == 1 and o["orta"]["cizgi"] and not o["orta"]["cizgiYok"]
    assert set(yazi) == {"←", "kayıt"}
    assert yazi["←"][1] < o["orta"]["x"] < yazi["kayıt"][1] and yazi["←"][2] == "right" and yazi["kayıt"][2] == "left"
    assert len(o["sonra"]) == 1 and o["sonra"][0].startswith("Bu aralıkta defter kaydı yok — kayıt başı ")
    assert o["tamSon"] == [o["tamSon"][0]] and o["tamSon"][0].startswith("Bu aralıkta")   # sınır: tSon'da başlayan
    assert o["tamBas"] == [] and o["once"] == []                        # pencere tamamen kayıtlı: not yok
    assert o["kapali"] == 0                                             # katman kapalıyken not da yok


# ---------------------------------------------------------------------------
# karma kaynak: SIP geçmişi + IEX canlı kuyruk
# ---------------------------------------------------------------------------
def _iki_kaynak(kapanis: datetime, sip_sinir: list | None = None):
    """SIP ve IEX AYNI saniyelerde işlem verir; miktar kaynağı söyler (SIP 100, IEX 3). `sip_sinir[0]` verilirse SIP'in
    ücretsiz planda KAPALI son 15 dk'sına uzanan istek (gerçek Alpaca'da hata) testi düşürür."""
    cagrilar: list[tuple[str, datetime, datetime, int]] = []

    def cek(symbol, bas, son, feed, limit):
        if feed == "sip" and sip_sinir and sip_sinir[0] is not None and son > sip_sinir[0]:
            raise AssertionError(f"SIP son 15 dk istendi: {son} > {sip_sinir[0]}")
        cagrilar.append((feed, bas, son, limit))
        ust = min(son, kapanis)
        if bas > ust:
            return O._bos()
        if limit == 1:
            return O.Islemler(np.array([int(ust.timestamp() * 1000) - 1]), np.array([100.0]), np.array([1.0]))
        t = np.arange(-(-int(bas.timestamp() * 1000) // 1000) * 1000, int(ust.timestamp() * 1000) + 1, 1000,
                      dtype=np.int64)                                # her tam saniyede (bas dahil)
        return O.Islemler(t, 100 + (t % 7) / 100, np.full(t.size, 100.0 if feed == "sip" else 3.0))

    return cagrilar, cek


def test_karma_sip_gecmisi_iex_kuyrugu_zamanda_ortusmez(temiz):
    simdi = datetime(2026, 10, 2, 19, 0, tzinfo=UTC)                 # cuma seans içi
    cagrilar, cek = _iki_kaynak(datetime(2026, 10, 2, 20, 0, tzinfo=UTC), [simdi - O.SIP_GECIKME])
    d = O._hisse_akisi("AAA", 60, 5, "karma", 0.0, 50, simdi, cek)
    sinir = int((simdi - O.SIP_GECIKME).timestamp() * 1000)
    assert d["ok"] and d["feed"] == "karma" and d["kuyruk"] == sinir and d["yenile_sn"] == 5
    assert d["son"] == int(simdi.timestamp() * 1000) and not d["gecikmeli"] and not d["capali"]
    assert {c[0] for c in cagrilar} == {"sip", "iex"}
    for f, bas, son, _ in cagrilar:                                 # SIP sınırda biter, IEX sınırdan başlar
        assert (son <= simdi - O.SIP_GECIKME) if f == "sip" else (bas >= simdi - O.SIP_GECIKME)
    # her saniyede tek işlem: SIP (100) sınıra dek, IEX (3) sınırdan sonra → iki kez sayılan an yok
    assert d["n_islem"] == (sinir - d["bas"]) // 1000 + 1 + (d["son"] - sinir) // 1000   # sınırdaki an YALNIZ SIP'te
    once = [b for b in d["bars"] if b["t"] + 5000 <= sinir]
    sonra = [b for b in d["bars"] if b["t"] > sinir]
    assert once and sonra and all(b["v"] == 500 for b in once[1:]) and all(b["v"] == 15 for b in sonra[:-1])
    assert "IEX" in d["kaynak"] and "SIP" in d["kaynak"]


def test_karma_seans_kapaliyken_sip_e_capali_ve_yoklama_sinirli(temiz):
    simdi = datetime(2026, 10, 3, 12, 0, tzinfo=UTC)                 # cumartesi
    kapanis = datetime(2026, 10, 2, 20, 0, tzinfo=UTC)
    sinir = [simdi - O.SIP_GECIKME]
    cagrilar, cek = _iki_kaynak(kapanis, sinir)
    d = O._hisse_akisi("AAA", 60, 5, "karma", 0.0, 50, simdi, cek)
    assert d["ok"] and d["capali"] and d["kuyruk"] is None and d["yenile_sn"] == 15 and not d["gecikmeli"]
    assert abs(d["son"] - int(kapanis.timestamp() * 1000)) <= 1 and "IEX" not in d["kaynak"]
    assert any(c[0] == "sip" and c[3] == 1 for c in cagrilar)        # çapa SIP'in son işlemi
    n0 = len(cagrilar)
    sinir[0] = simdi + timedelta(seconds=5) - O.SIP_GECIKME
    d2 = O._hisse_akisi("AAA", 60, 5, "karma", 0.0, 50, simdi + timedelta(seconds=5), cek)
    assert d2["ok"] and d2["capali"] and len(cagrilar) == n0         # 15 sn dolmadan yoklama yok
    sinir[0] = simdi + timedelta(seconds=16) - O.SIP_GECIKME
    O._hisse_akisi("AAA", 60, 5, "karma", 0.0, 50, simdi + timedelta(seconds=16), cek)
    yeni = cagrilar[n0:]
    assert {c[0] for c in yeni} == {"sip", "iex"} and all(c[2] > kapanis for c in yeni)
    # yalnız SIP: çapalı pencere "gecikmeli" sayılmaz (pencere son işlemde biter); seans içinde gecikmelidir
    s = O._hisse_akisi("SSS", 60, 5, "sip", 0.0, 50, simdi, cek)
    assert s["capali"] and not s["gecikmeli"] and s["kuyruk"] is None
    acik = datetime(2026, 10, 2, 19, 0, tzinfo=UTC)
    sinir[0] = acik - O.SIP_GECIKME
    s = O._hisse_akisi("TTT", 60, 5, "sip", 0.0, 50, acik, cek)
    assert not s["capali"] and s["gecikmeli"] and s["son"] == int((acik - O.SIP_GECIKME).timestamp() * 1000)


def test_api_karma_kaynagi_kabul_eder(monkeypatch):
    from nihai.web import api_orderflow as A
    assert O.HISSE_FEED == ("karma", "sip", "iex")
    gelen = []
    monkeypatch.setattr(A.OF, "emir_akisi", lambda sym, **k: gelen.append(k["feed"]) or {"ok": True})
    assert A.orderflow(symbol="AAPL", minutes=60, bar=5, feed="KARMA")["ok"] and gelen == ["karma"]
    r = A.orderflow(symbol="AAPL", minutes=60, bar=5, feed="xyz")
    assert not r["ok"] and r["reason"] == "feed: karma | sip | iex"
    assert re.findall(r'<option value="(\w+)" selected', _secim("of-feed")) == ["karma"]


def test_artimli_cekim_tazeligi_kaynagin_yenilemesinin_altinda(temiz, monkeypatch):
    assert O.TAZELIK_SN["iex"] < 5 and O.TAZELIK_SN["sip"] < 10
    saat = [1000.0]
    monkeypatch.setattr(O.time, "monotonic", lambda: saat[0])
    cagrilar, cek = _iki_kaynak(datetime(2026, 10, 2, 20, 0, tzinfo=UTC))
    s0 = datetime(2026, 10, 2, 19, 0, tzinfo=UTC)
    for feed, erken, gec in (("iex", 3.9, 4.0), ("sip", 8.9, 9.0)):
        saat[0] += 100
        O.hisse_islemleri("BBB", feed, s0 - timedelta(minutes=30), s0, cek=cek)
        n0, t0 = len(cagrilar), saat[0]
        saat[0] = t0 + erken
        O.hisse_islemleri("BBB", feed, s0 - timedelta(minutes=30), s0 + timedelta(seconds=5), cek=cek)
        assert len(cagrilar) == n0, feed                             # tazelik dolmadı: çekim yok
        saat[0] = t0 + gec
        O.hisse_islemleri("BBB", feed, s0 - timedelta(minutes=30), s0 + timedelta(seconds=10), cek=cek)
        assert len(cagrilar) == n0 + 1 and cagrilar[-1][0] == feed   # tek artım


# ---------------------------------------------------------------------------
# pano: zaman dilimli x ekseni, "şimdi" notları, sağlam ölçek, eski sunucuya geri düşüş (node)
# ---------------------------------------------------------------------------
_ZAMAN = r"""
const fs = require("fs"); const vm = require("vm");
const html = fs.readFileSync(process.argv[2], "utf8"); const S = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const blok = /<script>\s*\/\/ ===== \[pano modülü m11-emir-akisi\][\s\S]*?<\/script>/.exec(html)[0].replace(/<\/?script>/g, "");
let kayit = [];
const ctx = new Proxy({ fillStyle: "", textAlign: "left" }, { get(t, k) { if (k in t) return t[k];
  return (...a) => { if (k === "fillText") kayit.push(["yazi", String(a[0]), a[1], a[2], t.textAlign]);
                     if (k === "moveTo") kayit.push(["git", a[0], a[1]]); }; },
  set(t, k, v) { t[k] = v; return true; } });
const el = (ek) => Object.assign({ checked: true, value: "50", style: {}, clientWidth: 1400, clientHeight: 660, width: 0,
  height: 0, offsetWidth: 100, offsetHeight: 40, textContent: "", innerHTML: "", classList: { contains: () => true },
  getContext: () => ctx, addEventListener() {}, getBoundingClientRect: () => ({ left: 0, top: 0 }) }, ek || {});
const dom = {};
const document = { getElementById: (id) => (dom[id] = dom[id] || el()), createElement: () => el(), querySelector: () => null };
const istek = [];
async function apiCall(yol) { istek.push(yol); await Promise.resolve();
  if (yol.startsWith("orderflow/gex")) return { ok: false, reason: "test" };
  if (yol.includes("feed=karma")) return { ok: false, reason: "feed: sip | iex" };
  const v = JSON.parse(JSON.stringify(S.seyrek)); v.feed = new URLSearchParams(yol.split("?")[1]).get("feed"); return v; }
const sb = { document, window: {}, console, Math, JSON, Number, String, Date, Array, Object, Map, Set, isFinite,
             URLSearchParams, Promise, apiCall, setTimeout: () => 1, clearTimeout() {}, process };
sb.window = sb; sb.window.__PANO_MODULLERI = []; sb.window.devicePixelRatio = 1; sb.addEventListener = () => {};
vm.createContext(sb); vm.runInContext(blok, sb);
Object.assign(sb, { S, dom, istek, kayitAl: () => { const k = kayit; kayit = []; return k; } });
vm.runInContext(`(async () => {
  document.getElementById("of-k-gex").checked = false;
  const ciz = (d) => { OF.veri = JSON.parse(JSON.stringify(d)); OF.n = null; OF.kaydir = 0; kayitAl(); ofCiz();
                       return { k: kayitAl(), G: OF.geo }; };
  const yazilar = (k) => k.filter((x) => x[0] === "yazi").map((x) => x[1]);
  const o = {};
  // 1) seyrek: tek bar pencerenin 6. diliminde; sağ kenar pencere sonu; bar bir dilim genişliğinde
  let r = ciz(S.seyrek), G = r.G;
  o.seyrek = { n: G.n, k0: G.k[0], bw: G.bw, xb0: G.xb(0), x0: G.x0, x1: G.x1, tSon: G.tSon, son: S.seyrek.son,
               barMs: G.barMs, yazi: yazilar(r.k) };
  const ty = G.H - G.TH / 2;
  o.saatX = r.k.filter((x) => x[0] === "yazi" && x[3] === ty).map((x) => x[2]);
  // imleç: boş dilim ve dolu dilim
  OF.fare = { x: G.x0 + (G.k[0] + 30.5) * G.bw, y: (G.y0 + G.y1) / 2 }; ofImlec(); o.ipBos = dom["of-ipucu"].innerHTML;
  OF.fare = { x: G.x0 + (G.k[0] + 0.5) * G.bw, y: (G.y0 + G.y1) / 2 }; ofImlec(); o.ipDolu = dom["of-ipucu"].innerHTML;
  // 2) karma kuyruk sınırı
  r = ciz(S.karma); G = r.G;
  const xk = Math.round(G.X(S.karma.kuyruk)) + 0.5;
  o.karma = { xk, cizgi: r.k.some((x) => x[0] === "git" && x[1] === xk && x[2] === G.y0),
              sol: r.k.filter((x) => x[0] === "yazi" && x[1].startsWith("SIP (15 dk")).map((x) => [x[2], x[4]]),
              sag: r.k.filter((x) => x[0] === "yazi" && x[1].startsWith("→ IEX canlı")).map((x) => [x[2], x[4]]),
              yazi: yazilar(r.k) };
  // 3) SIP gecikmesi ve çapalı pencere notları
  o.gecikmeli = yazilar(ciz(Object.assign({}, S.karma, { kuyruk: null, gecikmeli: true })).k);
  o.capali = yazilar(ciz(Object.assign({}, S.karma, { kuyruk: null, gecikmeli: true, capali: true })).k);
  // 4) aykırı baskı ölçeği ezmez
  r = ciz(S.aykiri); G = r.G;
  o.aykiri = { hi: G.hi, lo: G.lo, disUst: G.disUst, disAlt: G.disAlt, yazi: yazilar(r.k) };
  r = ciz(S.karma); o.normal = { disUst: r.G.disUst, disAlt: r.G.disAlt, hi: r.G.hi };
  r = ciz(S.aykiri2); o.aykiri2 = { hi: r.G.hi, disUst: r.G.disUst };
  r = ciz(S.yakin); o.yakin = { hi: r.G.hi, disUst: r.G.disUst };
  // 5) eski sunucu karma'yı tanımaz → SIP'e düşer
  OF.veri = null; istek.length = 0; document.getElementById("of-feed").value = "karma";
  document.getElementById("of-dk").value = "60"; document.getElementById("of-bar").value = "5";
  await ofYukle();
  o.geriDusus = { istek: istek.filter((x) => x.startsWith("orderflow?")), feed: document.getElementById("of-feed").value,
                  durum: dom["of-durum"].textContent };
  console.log(JSON.stringify(o));
})().catch((e) => { console.error(e && e.stack || e); process.exitCode = 3; });`, sb);
"""


def _veri(bar_t: list[int], bas: int, son: int, fiyat=lambda i: 100.0, **ek):
    bars = []
    for i, t in enumerate(bar_t):
        p = fiyat(i)
        bars.append({"t": t, "o": p, "h": p + 0.02, "l": p - 0.02, "c": p + 0.01, "v": 10, "buy": 6, "sell": 4,
                     "delta": 2, "cvd": 2 * (i + 1), "poc": p, "levels": [[p, 4, 6, 0]]})
    v = {"ok": True, "symbol": "X", "piyasa": "hisse", "feed": "sip", "bar_sn": 5, "adim": 0.01, "bas": bas, "son": son,
         "bars": bars, "n_islem": len(bars), "hacim": {}, "profil": None, "baloncuk": {"items": [], "esik": 0, "n_emir": 0},
         "avwap": None, "tpo": None, "yapilar": None, "isi": None, "isi_neden": "yok", "uyari": [], "yenile_sn": 5,
         "kaynak": "test", "taraf_yontemi": "tick", "kuyruk": None, "gecikmeli": False, "capali": False}
    v.update(ek)
    return v


@pytest.mark.skipif(NODE is None, reason="node kurulu değil — JS ölçülemedi")
def test_pano_zaman_ekseni_simdi_notlari_saglam_olcek_ve_geri_dusus(tmp_path):
    t0 = 1_790_000_000_000 - 1_790_000_000_000 % 5000
    bas, son = t0, t0 + 3600_000                                     # 60 dk, 5 sn → 721 dilim
    seyrek = _veri([t0 + 5 * 5000], bas, son, feed="iex")
    karma = _veri([t0 + i * 5000 for i in range(0, 720, 2)], bas, son, feed="karma", kuyruk=son - 16 * 60_000)
    aykiri = _veri([t0 + i * 5000 for i in range(200)], bas, t0 + 200 * 5000,
                   fiyat=lambda i: 110.0 if i == 77 else 100.0 + (i % 5) * 0.01)
    aykiri2 = _veri([b["t"] for b in aykiri["bars"]], bas, t0 + 200 * 5000,
                    fiyat=lambda i: 100.2 if i == 77 else 100.0 + (i % 5) * 0.01)     # ılımlı aykırı: 2 × aralık
    yakin = _veri([b["t"] for b in aykiri["bars"]], bas, t0 + 200 * 5000,
                  fiyat=lambda i: 100.07 if i == 77 else 100.0 + (i % 5) * 0.01)      # aralığın 0,375'i: kalır
    senaryo = {"seyrek": seyrek, "karma": karma, "aykiri": aykiri, "aykiri2": aykiri2, "yakin": yakin}
    (tmp_path / "s.json").write_text(json.dumps(senaryo), encoding="utf-8")
    (tmp_path / "c.js").write_text(_ZAMAN, encoding="utf-8")
    (tmp_path / "p.html").write_text(HTML, encoding="utf-8")
    r = subprocess.run([NODE, str(tmp_path / "c.js"), str(tmp_path / "p.html"), str(tmp_path / "s.json")],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[:800]
    o = json.loads(r.stdout)
    sy = o["seyrek"]
    # x ekseni zaman: 721 dilim, tek bar KENDİ diliminde ve bir dilim genişliğinde; sağ kenar pencere sonu
    assert sy["n"] == 721 and sy["k0"] == 5 and abs(sy["bw"] - (sy["x1"] - sy["x0"]) / 721) < 1e-9
    assert abs(sy["xb0"] - (sy["x0"] + 5 * sy["bw"])) < 1e-9 and sy["tSon"] > sy["son"] >= sy["tSon"] - sy["barMs"]
    assert any(y.startswith("Son işlem barı ") and y.endswith(" · sonrasında işlem yok") for y in sy["yazi"])
    assert len(o["saatX"]) >= 3 and min(b - a for a, b in zip(o["saatX"], o["saatX"][1:], strict=False)) >= 70 - 1e-9
    assert "bu dilimde işlem yok" in o["ipBos"] and " · A 100" in o["ipDolu"]
    # karma: kuyruk sınırı kesikli çizgi, solunda SIP, sağında IEX; son işlem güncel → boşluk notu yok
    k = o["karma"]
    assert k["cizgi"] and k["sol"] and k["sag"] and k["sol"][0][0] < k["xk"] < k["sag"][0][0]
    assert k["sol"][0][1] == "right" and k["sag"][0][1] == "left"
    assert not any(y.startswith("Son işlem barı") for y in k["yazi"])
    assert any(re.fullmatch(r"SIP 15 dk gecikmeli: grafik \d\d:\d\d:\d\d'de biter", y) for y in o["gecikmeli"])
    assert any(y.startswith("Seans kapalı: pencere son işleme çapalı (") for y in o["capali"])
    assert not any(y.startswith("SIP 15 dk gecikmeli") for y in o["capali"])
    # aykırı baskı (110 ↔ ~100) ölçeği belirlemez ve yazılır; normal veride kırpma yok
    a = o["aykiri"]
    assert a["hi"] < 101 and a["disUst"] == pytest.approx(110.02) and a["disAlt"] is None
    assert "Ölçek dışı uç baskı ▲ 110.02" in a["yazi"]
    assert o["normal"]["disUst"] is None and o["normal"]["disAlt"] is None
    assert o["aykiri2"]["disUst"] == pytest.approx(100.22) and o["aykiri2"]["hi"] < 100.15   # eşik: aralığın yarısı
    assert o["yakin"]["disUst"] is None and o["yakin"]["hi"] >= 100.09
    # eski sunucu: önce karma, red, sonra sip; seçim kutusu ve durum satırı söyler
    g = o["geriDusus"]
    assert len(g["istek"]) == 2 and "feed=karma" in g["istek"][0] and "feed=sip" in g["istek"][1]
    assert g["feed"] == "sip" and "henüz tanımıyor" in g["durum"]


# ---------------------------------------------------------------------------
# GEX: seans içinde Yahoo'nun IV çözemediği ITM satırlar (1e-05) karşı taraftan tamamlanır
# ---------------------------------------------------------------------------
def _zincir(seans: bool):
    """Spot 100; call'lar ölçülmüş (IV 0,25) — ITM call 92 hariç; ITM put'lar (K > 100) Yahoo gibi IV 1e-05. Seans dışında
    kotasyon boş."""
    k = np.arange(90.0, 111.0, 1.0)
    kot = np.full(k.size, 1.0 if seans else 0.0)
    oi = np.full(k.size, 500.0)
    calls = {"strike": k, "openInterest": oi, "impliedVolatility": np.where(k == 92, 1e-5, 0.25), "bid": kot,
             "ask": kot * 1.1}
    piv = np.where(k > 100, 1e-5, 0.27)
    puts = {"strike": k, "openInterest": oi, "impliedVolatility": piv, "bid": kot, "ask": kot * 1.1}
    return calls, puts


def test_gex_seans_icinde_olculmemis_itm_iv_karsi_taraftan():
    calls, puts = _zincir(True)
    c2, p2, n = O.gex_iv_tamamla(calls, puts)
    itm = puts["strike"] > 100
    assert n == int(itm.sum()) + 1 == 11
    assert np.allclose(p2["impliedVolatility"][itm], 0.25) and np.allclose(p2["impliedVolatility"][~itm], 0.27)
    k92 = calls["strike"] == 92
    assert np.allclose(c2["impliedVolatility"][k92], 0.27) and np.allclose(c2["impliedVolatility"][~k92], 0.25)
    assert puts["impliedVolatility"][itm].max() == 1e-5                 # girdi değişmez (kopya)
    g = O.gex_toplu([("v", 10 / 365, calls, puts)], 100.0, r=0.0, kontrat=100)
    assert g["n_atilan"] == 0 and g["n_iv_karsi"] == 11 and g["n_satir"] == 42
    pg = {s[0]: s[2] for s in g["strikes"]}
    assert all(pg[float(x)] < 0 for x in range(101, 111))              # ITM put'lar nete girer (dealer put'ta kısa)
    # karşılığı olmayan (call tarafında ölçülmemiş) satır yine atılır; kotasyonsuz satır doldurulmaz
    calls_b = dict(calls, impliedVolatility=np.where(calls["strike"] == 105, 1e-5, calls["impliedVolatility"]),
                   bid=np.where(calls["strike"] == 103, 0.0, calls["bid"]), ask=np.where(calls["strike"] == 103, 0.0, calls["ask"]))
    puts_b = dict(puts, bid=np.where(puts["strike"] == 107, 0.0, puts["bid"]),
                  ask=np.where(puts["strike"] == 107, 0.0, puts["ask"]))
    gb = O.gex_toplu([("v", 10 / 365, calls_b, puts_b)], 100.0, r=0.0, kontrat=100)
    # 105: iki taraf da ölçülmemiş (×2) · 107 put kotasyonsuz (doldurulmaz) · 103 call kotasyonsuz → put'a KAYNAK olamaz (×2)
    assert gb["n_iv_karsi"] == 8 and gb["n_atilan"] == 5                 # 7 put + call 92 (put'tan)


def test_gex_kotasyon_kolonu_yoksa_tamamlama_yok():
    calls, puts = _zincir(True)
    c = {k: v for k, v in calls.items() if k not in ("bid", "ask")}
    p = {k: v for k, v in puts.items() if k not in ("bid", "ask")}
    _, p2, n = O.gex_iv_tamamla(c, p)
    assert n == 0 and p2["impliedVolatility"].max() == 0.27 and p2["impliedVolatility"].min() == 1e-5


# ---------------------------------------------------------------------------
# artımlı çekim: geç yayımlanan IEX işlemleri sınırda kaybolmaz
# ---------------------------------------------------------------------------
def test_artim_son_3_sn_yi_yeniden_ceker_gec_yayimlanan_islem_kaybolmaz(temiz, monkeypatch):
    """Kaynak her saniyede bir işlem üretir ama işlemi damgasından 0,9 sn SONRA yayımlar (ölçülen en geç 906 ms). Eski artım
    `önceki son`dan başlıyordu → her sınırdan önceki son işlem kayboluyordu (seans içi AAPL %2,56)."""
    saat = [0.0]
    monkeypatch.setattr(O.time, "monotonic", lambda: saat[0])
    gecikme_ms = 900
    s0 = datetime(2026, 10, 2, 19, 0, tzinfo=UTC)
    simdi = [s0]

    def cek(symbol, bas, son, feed, limit):
        gorunur = min(int(son.timestamp() * 1000), int(simdi[0].timestamp() * 1000) - gecikme_ms)
        t = np.arange(int(bas.timestamp() * 1000) // 1000 * 1000 + 400, gorunur + 1, 1000, dtype=np.int64)
        t = t[t >= int(bas.timestamp() * 1000)]                       # her saniyenin 400. ms'sinde bir işlem
        return O.Islemler(t, 100 + (t % 7) / 100, np.ones(t.size))

    bas = s0 - timedelta(minutes=5)
    for i in range(40):                                              # 40 artım, 5,4 sn arayla (kesim bazen tam işlem anında)
        simdi[0] = s0 + timedelta(milliseconds=5400 * i)
        saat[0] = 10.0 * (i + 1)
        x, _ = O.hisse_islemleri("LAT", "iex", bas, simdi[0], cek=cek)
    simdi[0] += timedelta(seconds=30)                                # sonradan tam çekim: her şey yayımlandı
    son = s0 + timedelta(milliseconds=5400 * 39)
    taze = cek("LAT", bas, son, "iex", 0)
    beklenen = taze.t[taze.t <= int(son.timestamp() * 1000) - gecikme_ms]  # son çekimde henüz yayımlanmamış kuyruk hariç
    assert np.array_equal(x.t[x.t <= beklenen[-1]], beklenen)        # eksik yok
    assert np.all(np.diff(x.t) > 0)                                  # çift yok (kesit değiştirildi, birleştirilmedi)


def test_gex_seans_disinda_davranis_tur125_ile_ayni():
    calls, puts = _zincir(False)
    _, _, n = O.gex_iv_tamamla(calls, puts)
    assert n == 0
    assert O.gex_toplu([("v", 10 / 365, calls, puts)], 100.0) is None   # kotasyonsuz: ölçülmemiş (Tur-125)
    assert "IV'si karşı taraftan" in HTML and "n_iv_karsi" in HTML


# ---------------------------------------------------------------------------
# durgun tek lot baskıları bar fiyatını belirlemez
# ---------------------------------------------------------------------------
def _islem(sn: float, p: float, s: int, c: list[str]) -> dict:
    t = datetime(2026, 11, 25, 14, 38, tzinfo=UTC) + timedelta(seconds=sn)
    return {"t": t.isoformat().replace("+00:00", "Z"), "p": p, "s": s, "c": c}


def test_durgun_tek_lot_atilir_araliktaki_ve_karsilastirilamayan_korunur():
    tam = [_islem(i * 0.25, 698.70 + (i % 3) * 0.01, 100, [" "]) for i in range(40)]      # 10 sn, 698,70–698,72
    tek_ici = _islem(4.1, 698.71, 3, [" ", "I"])                                          # aralıkta: korunur
    durgun = [_islem(5.3, 703.21, 1, [" ", "I"]), _islem(7.7, 694.00, 1, [" ", "I"]),    # %0,65 dışı: atılır
              _islem(11.5, 703.21, 1, [" ", "I"])]          # kendi saniyesinde tam lot yok, ±2 sn'de var: atılır
    sinirda = _islem(6.2, 698.72 * 1.0009, 2, [" ", "I"])                                 # pay içinde (%0,09): korunur
    yalniz = _islem(60.0, 750.00, 5, [" ", "I"])                                          # ±2 sn'de tam lot yok: korunur
    x = O.alpaca_json_islemleri(tam + [tek_ici, sinirda, yalniz] + durgun)
    assert x.t.size == 40 + 3
    assert 703.21 not in x.p and 694.00 not in x.p and 750.0 in x.p and 698.71 in x.p
    assert x.q.sum() == 40 * 100 + 3 + 2 + 5
    # tam lot (I'siz) uzak baskı ATILMAZ: kural yalnız tek lota (son satış kuralı)
    y = O.alpaca_json_islemleri(tam + [_islem(5.3, 703.21, 100, [" "])])
    assert 703.21 in y.p
    # seans öncesi gibi hepsi tek lot: karşılaştırılacak tam lot yok → hiçbiri atılmaz
    z = O.alpaca_json_islemleri([_islem(i, 146.0 + (i == 3) * 9, 1, ["@", "T", "I"]) for i in range(6)])
    assert z.t.size == 6
