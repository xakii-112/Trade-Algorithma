"""test_tur129_yerel_quant.py — C çekirdekleri + VaR/ES geri testi + Hawkes (Tur-129).

Dört soru:
  1) **C çekirdeği Python'la AYNI mı?** EGARCH yolu, GARCH-M olabilirliği, Hawkes A_i özyinelemesi `np.array_equal`
     (aynı işlem sırası, FMA kapalı, aynı UCRT exp/log). Analitik gradyan sonlu farkla, C ↔ Python referansı.
     Yerel kütüphane yoksa / bayatsa / kapalıysa YÜKLENMEZ ve sonuç Python yoluyla birebir aynıdır.
  2) **Hata düzeltildi mi?** EGARCH uydurması sonlu-fark L-BFGS-B ile başlangıç noktasında takılıyordu (BULGU-129-1);
     hub SPY 1d serisinin başında 634 günlük boşluktan önce başıboş bir bar vardı (BULGU-129-2).
  3) **Doğru mu?** Kupiec/Christoffersen kapalı formları · Basel bölge sınırları (%99/250 → 5 sarı, 10 kırmızı) ·
     Z2 doğru modelde ≈ 0, ES düşükken negatif · tahminler NEDENSEL · MCS doğru modeli tutar, yanlışı eler ·
     durağan bootstrap ortalama blok uzunluğu · Hawkes mevsimsellik arındırması sahte kümelenmeyi eler.
  4) **Bağlandı mı?** Uç, önbellek, `_ohlc` boşluk kırpması, mikro paneli Hawkes bloğu, pano kanvasları/çağrıları.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

import nihai.web.api_quant as aq
from nihai import native
from nihai.ai import advanced_math as am
from nihai.ai import quant_math as qm
from nihai.ai import risk_geritest as rg

KOK = Path(__file__).resolve().parents[1]
HTML = (KOK / "nihai" / "web" / "web_dashboard.html").read_text(encoding="utf-8")
YEREL = native.durum().get("etkin", False)
yerel_gerekli = pytest.mark.skipif(not YEREL, reason="yerel çekirdek derlenmemiş (python -m tools.build_native)")


# ---------------------------------------------------------------------------
# 1) Yerel çekirdek — derleme, yükleme sözleşmesi, bit-denklik
# ---------------------------------------------------------------------------
def test_derleyici_varsa_kutuphane_guncel_ve_etkin():
    """`.c` değişip yeniden derlenmezse bu test KIRMIZI verir (sync_mainhub kapısıyla aynı disiplin)."""
    from tools import build_native
    if not list((KOK / "nihai" / "native").glob("_quant_cekirdek_*")):      # Tur-204: taze klon (hiç derlenmemiş) düşmez
        pytest.skip("yerel çekirdek hiç derlenmemiş (python -m tools.build_native)")
    if build_native.derleyici_bul() is None:
        pytest.skip("C derleyicisi yok — Python yedeği çalışır")
    d = native.durum()
    assert d["etkin"], f"yerel çekirdek etkin değil: {d} → python -m tools.build_native"
    assert d["ozet"] == native.kaynak_ozeti()
    assert Path(d["yol"]).name == f"{native.ON_EK}{native.kaynak_ozeti()}{native.UZANTI}"


def test_derleme_bayraklari_bit_denklik_sozlesmesini_korur():
    from tools import build_native
    k = build_native.komut("cc", Path("a.c"), Path("b.dll"), "abc")
    assert "-ffp-contract=off" in k and "-fno-fast-math" in k
    assert not any(x.startswith("-march") or x == "-ffast-math" or x == "-Ofast" for x in k)
    assert '-DNQ_KAYNAK_OZETI="abc"' in k


def test_kaynak_ozeti_satir_sonundan_bagimsiz(tmp_path):
    a, b = tmp_path / "a.c", tmp_path / "b.c"
    a.write_bytes(b"int x;\nint y;\n")
    b.write_bytes(b"int x;\r\nint y;\r\n")
    assert native.kaynak_ozeti(a) == native.kaynak_ozeti(b)
    b.write_bytes(b"int x;\nint z;\n")
    assert native.kaynak_ozeti(a) != native.kaynak_ozeti(b)


def test_sabitler_quant_math_ile_ayni():
    assert native.EABS_Z == qm._EABS_Z
    assert rg.PMAX == qm._GARCH_PERSIST_MAX
    assert rg.EGARCH_BETA_MAX == qm._EGARCH_BETA_MAX


@pytest.fixture
def yukleyici_sifirla(monkeypatch):
    """Yükleyici durumu süreç-geneldir: yamalar GERİ ALINDIKTAN SONRA yeniden yükle (aksi halde 'bayat'/'kapali'
    durumu sonraki testlere sızar)."""
    yield monkeypatch
    monkeypatch.undo()
    native.yeniden_yukle()


def test_bayat_ikili_yuklenmez(tmp_path, monkeypatch, yukleyici_sifirla):
    kaynak = tmp_path / "quant_cekirdek.c"
    kaynak.write_bytes(native.KAYNAK.read_bytes() + b"\n/* degisti */\n")
    (tmp_path / f"{native.ON_EK}0123456789abcdef{native.UZANTI}").write_bytes(b"eski")
    monkeypatch.setattr(native, "KAYNAK", kaynak)
    monkeypatch.setattr(native, "DIZIN", tmp_path)
    d = native.yeniden_yukle()
    assert not d["etkin"] and d["neden"] == "bayat"
    assert native.egarch_yol(np.ones(5), 0, 0, 0, 0.5, 0, 0.8) is None
    assert native.garch_m_nll(np.ones(5), 0, 0, 1, 0, 0, 1) is None
    assert native.hawkes_a(np.arange(5.0), 1.0) is None


@yerel_gerekli
def test_gomulu_ozet_uyusmazsa_yuklenmez(tmp_path, monkeypatch, yukleyici_sifirla):
    """Dosya adı yeni kaynağın özetini taşısa bile İÇİNE gömülü özet eskiyse yüklenmez (yeniden adlandırma koruması)."""
    kaynak = tmp_path / "quant_cekirdek.c"
    kaynak.write_bytes(native.KAYNAK.read_bytes() + b"\n/* degisti */\n")
    yeni_ozet = native.kaynak_ozeti(kaynak)
    shutil.copyfile(native.durum()["yol"], tmp_path / f"{native.ON_EK}{yeni_ozet}{native.UZANTI}")
    monkeypatch.setattr(native, "KAYNAK", kaynak)
    monkeypatch.setattr(native, "DIZIN", tmp_path)
    d = native.yeniden_yukle()
    assert not d["etkin"] and d["neden"] == "ozet_uyusmuyor"


def test_ortam_degiskeni_kapatir(monkeypatch, yukleyici_sifirla):
    monkeypatch.setenv("NIHAI_NATIVE", "0")
    d = native.yeniden_yukle()
    assert not d["etkin"] and d["neden"] == "kapali"
    r = np.random.default_rng(1).standard_normal(200)
    assert native.egarch_yol(r, 0, 0.1, 0, 0.9, 0, 0.8) is None
    # Python yolu yine çalışır
    assert qm._egarch_logs2_path(0.0, 0.1, -0.05, 0.9, r, 0.0).shape == (200,)
    th = np.array([0.05, 0.1, 0.85])
    out, ref = native.garch_nll_grad("garch", r, th, 1.0), native.garch_nll_grad_py("garch", r, th, 1.0)
    assert out[0] == ref[0] and np.array_equal(out[1], ref[1])     # kapalıyken Python referansının kendisi


@yerel_gerekli
@pytest.mark.parametrize("tohum", range(8))
def test_egarch_yolu_bit_denk(tohum):
    rng = np.random.default_rng(tohum)
    r = rng.standard_t(4, 700) * rng.uniform(0.2, 3.0)
    w, a, g, b = rng.uniform(-0.5, 0.5), rng.uniform(0, 0.6), rng.uniform(-0.4, 0.4), rng.uniform(-0.99, 0.99)
    lv0 = rng.uniform(-3, 3)
    c = native.egarch_yol(r, w, a, g, b, lv0, qm._EABS_Z)
    p = qm._egarch_logs2_path_py(w, a, g, b, r, lv0)
    assert np.array_equal(c, p)
    assert np.array_equal(qm._egarch_logs2_path(w, a, g, b, r, lv0), p)


@yerel_gerekli
def test_egarch_yolu_kirpma_bolgesinde_de_bit_denk():
    r = np.random.default_rng(3).standard_normal(300) * 50.0
    c = native.egarch_yol(r, 3.0, 1.9, -1.9, 0.999, 10.0, qm._EABS_Z)
    p = qm._egarch_logs2_path_py(3.0, 1.9, -1.9, 0.999, r, 10.0)
    assert np.any(p == 50.0) and np.array_equal(c, p)


def test_egarch_tasma_python_istisnasini_korur():
    """C taşma kodu dönerse Python yolu koşar → OverflowError aynen oluşur (davranış değişmedi)."""
    with pytest.raises(OverflowError):
        qm._egarch_logs2_path(0.0, 0.1, 0.0, 0.9, np.ones(3), 2000.0)


@yerel_gerekli
@pytest.mark.parametrize("tohum", range(6))
def test_garch_m_olabilirligi_bit_denk(tohum):
    rng = np.random.default_rng(100 + tohum)
    r = rng.standard_t(5, 900) * 0.01
    v0 = float(np.var(r))
    for p in (np.array([0.0005, 2.0, v0 * 0.05, 0.08, 0.9]), np.array([-0.001, 50.0, v0 * 0.2, 0.3, 0.5]),
              np.array([0.0, 0.0, v0, 0.0, 0.0])):
        assert qm._garch_m_neg_loglik(p, r, v0) == qm._garch_m_neg_loglik_py(p, r, v0)


@yerel_gerekli
def test_garch_m_ceza_yolu_ayni():
    r = np.array([1e200, -1e200, 3.0])
    p = np.array([0.0, 1.0, 1.0, 0.1, 0.8])
    assert qm._garch_m_neg_loglik(p, r, 1.0) == qm._garch_m_neg_loglik_py(p, r, 1.0) == 1e18
    assert qm._garch_m_neg_loglik(np.array([0, 0, -1.0, 0.1, 0.8]), r, 1.0) == 1e18


@yerel_gerekli
@pytest.mark.parametrize("tohum", range(6))
def test_hawkes_ozyinelemesi_bit_denk(tohum):
    rng = np.random.default_rng(200 + tohum)
    t = np.sort(rng.uniform(0, 1000, 3000))
    beta = float(rng.uniform(0.01, 20.0))
    assert np.array_equal(native.hawkes_a(t, beta), am._hawkes_a_py(t, beta))


@yerel_gerekli
def test_bos_girdide_davranis_python_ile_ayni():
    """Python referansı boş seride IndexError atıyordu; C sessizce 0 dönmesin → sarmalayıcı yedeğe düşer."""
    assert native.egarch_yol(np.array([]), 0, 0, 0, 0, 0, 0.8) is None
    assert native.garch_m_nll(np.array([]), 0, 0, 1, 0, 0, 1) is None
    with pytest.raises(IndexError):
        qm._egarch_logs2_path(0.0, 0.1, 0.0, 0.9, np.array([]), 0.0)
    with pytest.raises(IndexError):
        qm._garch_m_neg_loglik(np.array([0, 0, 1.0, 0.1, 0.8]), np.array([]), 1.0)
    assert native.hawkes_a(np.array([]), 1.0).size == 0 == am._hawkes_a_py(np.array([]), 1.0).size


def _uc_uydurma(kip: str) -> str:
    kod = ("import json,numpy as np\n"
           "from nihai.ai import quant_math as qm, advanced_math as am\n"
           "r=np.random.default_rng(7).standard_t(5,800)*0.01\n"
           "ev=np.sort(np.random.default_rng(8).uniform(0,600,700))\n"
           "o={'e':qm.egarch_fit(r),'m':qm.garch_m_fit(r),'h':am.hawkes_fit(ev,600.0)}\n"
           "print(json.dumps({k:{a:(b if isinstance(b,(int,float,bool,str)) or b is None else str(b)) "
           "for a,b in (v or {}).items()} for k,v in o.items()},sort_keys=True))\n")
    env = dict(os.environ, NIHAI_NATIVE=kip, PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, "-c", kod], cwd=KOK, env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return p.stdout.strip().splitlines()[-1]


@yerel_gerekli
def test_uctan_uca_uydurmalar_yerel_acik_kapali_birebir():
    """egarch_fit / garch_m_fit / hawkes_fit — C açık ve kapalı süreçlerde TÜM alanlar aynı."""
    assert _uc_uydurma("1") == _uc_uydurma("0")


@pytest.mark.parametrize("model,th", [("garch", [0.05, 0.08, 0.9]), ("gjr", [0.05, 0.03, 0.09, 0.88]),
                                      ("egarch", [0.01, 0.12, -0.08, 0.95])])
def test_analitik_gradyan_sonlu_farkla_ortusur(model, th):
    rng = np.random.default_rng(3)
    e = rng.standard_t(6, 800)
    e = e / e.std()
    th = np.array(th)
    _, g = native.garch_nll_grad(model, e, th, 1.0)
    fd = np.zeros_like(th)
    for j in range(th.size):
        h = 1e-6 * max(1.0, abs(th[j]))
        tp, tm = th.copy(), th.copy()
        tp[j] += h
        tm[j] -= h
        fd[j] = (native.garch_nll_grad(model, e, tp, 1.0)[0] - native.garch_nll_grad(model, e, tm, 1.0)[0]) / (2 * h)
    assert np.allclose(g, fd, rtol=1e-5, atol=1e-5)


@yerel_gerekli
@pytest.mark.parametrize("model,th", [("garch", [0.05, 0.08, 0.9]), ("gjr", [0.04, 0.0, 0.2, 0.85]),
                                      ("egarch", [-0.01, 0.07, -0.18, 0.96])])
def test_gradyan_ve_suzgec_c_python_referansiyla_ayni(model, th):
    e = np.random.default_rng(11).standard_t(5, 600)
    th = np.array(th)
    c, p = native.garch_nll_grad(model, e, th, 1.0), native.garch_nll_grad_py(model, e, th, 1.0)
    assert c[0] == pytest.approx(p[0], rel=1e-13) and np.allclose(c[1], p[1], rtol=1e-12, atol=1e-12)
    sc, sp = native.garch_suz(model, e, th, 1.0), native.garch_suz_py(model, e, th, 1.0)
    assert sc.shape == (e.size + 1,) and np.allclose(sc, sp, rtol=1e-13)


def test_suzgecin_son_degeri_bir_adim_ileri_ongoru():
    e = np.random.default_rng(5).standard_normal(50)
    s = native.garch_suz("garch", e, np.array([0.1, 0.2, 0.7]), 1.0)
    assert s[-1] == pytest.approx(0.1 + 0.2 * e[-1] ** 2 + 0.7 * s[-2], rel=1e-14)
    sj = native.garch_suz("gjr", e, np.array([0.1, 0.05, 0.3, 0.6]), 1.0)
    neg = 1.0 if e[-1] < 0 else 0.0
    assert sj[-1] == pytest.approx(0.1 + (0.05 + 0.3 * neg) * e[-1] ** 2 + 0.6 * sj[-2], rel=1e-14)


# ---------------------------------------------------------------------------
# 2) BULGU-129-1 — EGARCH başlangıçta takılıyordu
# ---------------------------------------------------------------------------
def _egarch_sim(n=500, w=-0.35, a=0.12, g=-0.15, b=0.96, tohum=5, df=5):
    rng = np.random.default_rng(tohum)
    z = rng.standard_t(df, n) / math.sqrt(df / (df - 2))
    h = w / (1 - b)
    r = np.empty(n)
    for t in range(n):
        r[t] = math.exp(0.5 * h) * z[t]
        h = w + a * (abs(z[t]) - qm._EABS_Z) + g * z[t] + b * h
    return r


def _eski_egarch(r):
    """Tur-72 yöntemi: sonlu farklı L-BFGS-B, aynı üç başlangıç."""
    rs = (r - r.mean()) / np.sqrt(r.var())
    sonuc = []
    for a0, g0, b0 in ((0.10, -0.05, 0.90), (0.15, -0.10, 0.85), (0.05, 0.00, 0.95)):
        res = minimize(qm._egarch_neg_loglik, np.array([0.0, a0, g0, b0]), args=(rs, 0.0), method="L-BFGS-B",
                       bounds=[(-5.0, 5.0), (-2.0, 2.0), (-2.0, 2.0), (-0.999, 0.999)],
                       options={"maxiter": 400, "ftol": 1e-12})
        sonuc.append(res)
    return sonuc


def test_eski_egarch_yontemi_bu_seride_baslangicta_takiliyordu():
    """Kontrol: kusurun var olduğunu kanıtla (aksi halde aşağıdaki test bilgi taşımaz)."""
    eski = _eski_egarch(_egarch_sim())
    assert all(res.nit <= 1 for res in eski)


def test_egarch_fit_gercek_optimuma_iner():
    r = _egarch_sim()
    fit = qm.egarch_fit(r)
    eski = _eski_egarch(r)
    ll_eski = -min(float(x.fun) for x in eski) - 0.5 * r.size * math.log(r.var())
    assert fit["loglik"] > ll_eski + 5.0
    assert (fit["alpha"], fit["gamma"], fit["beta"]) not in {(0.10, -0.05, 0.90), (0.15, -0.10, 0.85), (0.05, 0.0, 0.95)}
    hz = rg.hizli_uydur("egarch", (r - r.mean()) / np.sqrt(r.var()))
    assert fit["loglik"] == pytest.approx(-hz["nll"] - 0.5 * r.size * math.log(r.var()), abs=1e-5)
    assert fit["gamma"] < 0 and 0.85 < fit["beta"] < 0.999            # DGP: γ −0,15, β 0,96


def test_egarch_amaci_eski_amacla_ayni():
    """Analitik gradyanlı amaç, sonlu-fark yolunun amacıyla AYNI fonksiyondur (yalnız türev değişti)."""
    r = _egarch_sim()
    rs = (r - r.mean()) / np.sqrt(r.var())
    for x in ([0.0, 0.1, -0.05, 0.9], [-0.02, 0.07, -0.2, 0.96], [0.3, 1.5, -1.0, 0.99]):
        x = np.array(x)
        assert qm._egarch_nll_jac(x, rs)[0] == pytest.approx(qm._egarch_neg_loglik(x, rs, 0.0), rel=1e-12)


# ---------------------------------------------------------------------------
# 2b) BULGU-129-2 — seri başında uzun boşluk
# ---------------------------------------------------------------------------
def _gunluk_bosluklu():
    idx = pd.DatetimeIndex([pd.Timestamp("2018-11-01")]).append(pd.bdate_range("2020-07-27", periods=300))
    c = np.r_[240.95, np.linspace(320, 350, 300)]
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0}, index=idx)


def test_bitisik_kuyruk_uzun_bosluktan_oncesini_atar():
    df, k = aq._bitisik_kuyruk(_gunluk_bosluklu(), "1d")
    assert k == 1 and df.index[0] == pd.Timestamp("2020-07-27") and len(df) == 300
    tatil = pd.DataFrame({"close": [1.0, 2, 3]},
                         index=pd.to_datetime(["2024-12-24", "2024-12-26", "2024-12-31"]))
    assert aq._bitisik_kuyruk(tatil, "1d")[1] == 0                     # tatil/hafta sonu boşluğu kırpılmaz
    assert aq._bitisik_kuyruk(_gunluk_bosluklu(), "1h")[1] == 0        # yalnız günlük


def test_ohlc_bosluk_kirpmasini_uygular_ve_raporlar(monkeypatch):
    class P:
        def get_bars(self, sym, interval, lb):
            return _gunluk_bosluklu()
    monkeypatch.setattr(aq, "_provider", lambda: P())
    d = aq._ohlc("SPY", "1d", 2520, en_cok=2520)
    assert d["bosluk_kirpilan"] == 1 and d["dates"][0].startswith("2020-07-27")
    r = qm.log_returns(d["close"])
    assert np.max(np.abs(r)) < 0.01                                    # sahte +%28'lik "gün" yok
    assert aq._bars_raw("SPY", "1d", 400).index[0] == pd.Timestamp("2020-07-27")


# ---------------------------------------------------------------------------
# 3) Testlerin doğruluğu
# ---------------------------------------------------------------------------
def test_kupiec_kapali_form():
    n, p = 1000, 0.01
    ih = np.zeros(n, dtype=int)
    k0 = rg.kupiec_pof(ih, p)
    assert k0["x"] == 0 and k0["lr"] == pytest.approx(-2 * n * math.log(1 - p), rel=1e-12)
    ih[:25] = 1
    k = rg.kupiec_pof(ih, p)
    ph = 25 / n
    lr = -2 * ((n - 25) * math.log(1 - p) + 25 * math.log(p) - (n - 25) * math.log(1 - ph) - 25 * math.log(ph))
    assert k["lr"] == pytest.approx(lr, rel=1e-12) and k["yon"] == "dusuk_tahmin" and k["p_deger"] < 0.001
    ih2 = np.zeros(n, dtype=int)
    ih2[::100] = 1
    assert rg.kupiec_pof(ih2, p)["lr"] == pytest.approx(0.0, abs=1e-9)


def test_christoffersen_kumelenmeyi_ayirt_eder():
    n = 1000
    dagnik = np.zeros(n, dtype=int)
    dagnik[::50] = 1
    kume = np.zeros(n, dtype=int)
    kume[100:110] = 1
    kume[600:610] = 1
    d, k = rg.christoffersen(dagnik, 0.02), rg.christoffersen(kume, 0.02)
    assert d["n11"] == 0 and k["n11"] == 18
    assert k["p_ind"] < 1e-6 < d["p_ind"]
    assert k["lr_cc"] == pytest.approx(rg.kupiec_pof(kume, 0.02)["lr"] + k["lr_ind"], rel=1e-12)


def test_basel_bolge_sinirlari():
    def b(x):
        ih = np.zeros(250, dtype=int)
        ih[:x] = 1
        return rg.basel_trafik(ih, 0.01, 250)
    assert [b(x)["bolge"] for x in (0, 4, 5, 9, 10)] == ["yesil", "yesil", "sari", "sari", "kirmizi"]
    assert b(0)["sari_esik"] == 5 and b(0)["kirmizi_esik"] == 10


def test_z2_dogru_modelde_sifira_yakin_dusuk_es_de_negatif():
    rng = np.random.default_rng(42)
    n, a = 20000, 0.025
    sig = np.exp(rng.normal(-4.5, 0.3, n))
    r = sig * rng.standard_normal(n)
    var, es = rg._gauss_var_es(np.zeros(n), sig, a)
    z_dogru = rg.acerbi_szekely_z2(r, var, es, a)
    # Tur-130 (BULGU-130-4): ışık SON 250 günde (eşikler T = 250 için); sıfıra yakınlık tüm örneklemde (`z2_tum`).
    assert abs(z_dogru["z2_tum"]) < 0.15 and z_dogru["bolge"] == "yesil" and z_dogru["n"] == 250
    var2, es2 = rg._gauss_var_es(np.zeros(n), 0.7 * sig, a)
    z_dusuk = rg.acerbi_szekely_z2(r, var2, es2, a)
    assert z_dusuk["z2"] < -0.7 and z_dusuk["bolge"] in ("sari", "kirmizi")
    assert rg.acerbi_szekely_z2(r, var, es, 0.01)["bolge"] is None     # α ≠ %2,5'te eşik YOK


def _garch_sim(n, w=0.02, a=0.08, b=0.9, tohum=0):
    rng = np.random.default_rng(tohum)
    z = rng.standard_normal(n)
    s2, r = w / (1 - a - b), np.empty(n)
    for t in range(n):
        r[t] = math.sqrt(s2) * z[t]
        s2 = w + a * r[t] ** 2 + b * s2
    return r * 0.01


def test_tahminler_nedensel():
    r = _garch_sim(900, tohum=1)
    a = rg.kayan_tahmin(r, pencere=500, yeniden=50)
    t = 700
    r2 = r.copy()
    r2[t] = -abs(r[t]) * 40.0 - 0.1          # kesin büyük KAYIP (pozitif getiriyi −40 ile çarpmak kazanç üretebilir)
    b = rg.kayan_tahmin(r2, pencere=500, yeniden=50)
    i = t - 500
    for ad in rg.MODELLER:
        va, vb = a["modeller"][ad]["var"][0.01], b["modeller"][ad]["var"][0.01]
        assert np.array_equal(va[: i + 1], vb[: i + 1]), f"{ad}: t gününün tahmini r[t]'yi görüyor"
    for ad in ("hs", "ewma", "garch", "gjr", "egarch"):                # ve geleceği GERÇEKTEN etkiliyor
        assert not np.array_equal(a["modeller"][ad]["var"][0.01][i + 1:], b["modeller"][ad]["var"][0.01][i + 1:])


def test_her_modelde_es_var_dan_kucuk_degil_ve_seviyeler_sirali():
    """Yapısal: ES(α) ≥ VaR(α) ve VaR %99 ≥ VaR %97,5 ≥ VaR %95 — her model, her gün."""
    r = _garch_sim(1100, tohum=17)
    a = rg.kayan_tahmin(r, pencere=500, yeniden=50)
    for ad, d in a["modeller"].items():
        if d["es"] is None:                     # Tur-191: yalnız CAViaR ES üretmez (kuantil modeli)
            assert ad in rg.CAVIAR_MODELLER, ad
            ok = np.isfinite(d["var"][0.01])
        else:
            ok = np.isfinite(d["es"])
            assert np.all(d["es"][ok] >= d["var"][0.025][ok] - 1e-12), ad
        assert ok.sum() > 500, ad
        assert np.all(d["var"][0.01][ok] >= d["var"][0.025][ok] - 1e-12), ad
        assert np.all(d["var"][0.025][ok] >= d["var"][0.05][ok] - 1e-12), ad
        assert np.all(d["var"][0.05][ok] > 0), ad


def test_dogru_gauss_garch_modelinde_ihlal_orani_tutarli():
    r = _garch_sim(2600, tohum=7)
    s = rg.geri_test(r, pencere=500, yeniden=50, mcs_b=200)
    k = s["modeller"]["garch"]["var_99"]["kupiec"]
    assert k["p_deger"] > 0.01 and 0.003 < k["oran"] < 0.02
    assert s["modeller"]["garch"]["n_basarisiz"] == 0
    assert s["modeller"]["garch"]["n_sicak"] >= s["modeller"]["garch"]["n_uydurma"] - 2


def test_hizli_uydurma_referans_optimumu_bulur():
    for tohum in (2, 3):
        r = _garch_sim(800, tohum=tohum)
        eb = (r - r.mean()) / np.sqrt(r.var())
        for m, ref in (("garch", qm.garch11_fit), ("gjr", qm.gjr_garch_fit), ("egarch", qm.egarch_fit)):
            ll = -rg.hizli_uydur(m, eb)["nll"] - 0.5 * r.size * math.log(r.var())
            assert ll >= ref(r)["loglik"] - 1e-6, m


def test_mcs_dogru_modeli_tutar_yanlisi_eler():
    rng = np.random.default_rng(9)
    n = 1500
    s2 = np.exp(rng.normal(0, 0.6, n))
    r = np.sqrt(s2) * rng.standard_normal(n)
    L = np.column_stack([rg.kayiplar(r, s2)["qlike"], rg.kayiplar(r, s2 * 1.05)["qlike"],
                         rg.kayiplar(r, np.full(n, s2.mean()))["qlike"], rg.kayiplar(r, s2 * 4.0)["qlike"]])
    m = rg.model_guven_kumesi(L, ["dogru", "yakin", "sabit", "x4"], b=500)
    assert "dogru" in m["kume"] and "x4" not in m["kume"] and "sabit" not in m["kume"]
    assert m["p"]["dogru"] >= 0.10 and m["p"]["x4"] < 0.10
    assert m["elenme_sirasi"][0] == "x4"
    ps = [m["p"][a] for a in m["elenme_sirasi"]]
    assert ps == sorted(ps)                                            # MCS p-değeri elemede monoton


def test_mcs_ayni_kayiplar_ayirt_edilemez():
    L = np.tile(np.random.default_rng(1).standard_normal((300, 1)), (1, 3))
    m = rg.model_guven_kumesi(L, ["a", "b", "c"], b=100)
    assert m["kume"] == ["a", "b", "c"] and all(v == 1.0 for v in m["p"].values())


def test_duragan_bootstrap_blok_uzunlugu():
    idx = rg.duragan_bootstrap(5000, 40, 8.0, tohum=3)
    assert idx.shape == (40, 5000) and idx.min() >= 0 and idx.max() < 5000
    devam = np.mean(np.diff(idx, axis=1) % 5000 == 1)
    assert devam == pytest.approx(1 - 1 / 8.0, abs=0.01)
    assert np.array_equal(idx, rg.duragan_bootstrap(5000, 40, 8.0, tohum=3))


@yerel_gerekli          # saf Python yedeğiyle aynı sonuç ama 10+ dakika
def test_fhs_gauss_kuyruklu_modelden_kalin_kuyrukta_daha_iyi():
    """t(3) yeniliklerde Gauss GARCH %99'u fazla ihlal eder; FHS ampirik artık kuantiliyle düzeltir."""
    rng = np.random.default_rng(13)
    n, w, a, b = 2600, 0.02, 0.08, 0.9
    z = rng.standard_t(3, n) / math.sqrt(3.0)
    s2, r = w / (1 - a - b), np.empty(n)
    for t in range(n):
        r[t] = math.sqrt(s2) * z[t]
        s2 = w + a * r[t] ** 2 + b * s2
    s = rg.geri_test(r * 0.01, pencere=500, yeniden=50, mcs_b=100)
    g, f = s["modeller"]["garch"]["var_99"]["kupiec"], s["modeller"]["fhs"]["var_99"]["kupiec"]
    assert abs(f["oran"] - 0.01) < abs(g["oran"] - 0.01)


# ---------------------------------------------------------------------------
# 3b) Hawkes bloğu
# ---------------------------------------------------------------------------
def _gun_ici(n_gun=250, tohum=0, u_carpan=(3.0, 1, 1, 1, 1, 1, 2.0), kume=False):
    rng = np.random.default_rng(tohum)
    saat = [13, 14, 15, 16, 17, 18, 19]
    tarih, r = [], []
    for d in pd.bdate_range("2024-01-02", periods=n_gun):
        for i, h in enumerate(saat):
            tarih.append(f"{d.date()} {h:02d}:30:00")
            r.append(rng.standard_normal() * 0.002 * u_carpan[i])
    r = np.array(r)
    if kume:   # öz-uyarım: büyük şoktan sonra birkaç bar yüksek oynaklık
        for t in range(1, r.size):
            if abs(r[t - 1]) > 0.006:
                r[t:t + 3] *= 3.0
    return r, tarih


@pytest.mark.parametrize("tohum", [0, 3, 4])
def test_hawkes_saat_etkisi_kumelenmeyi_maskeliyordu(tohum):
    """Ölçülen mekanizma (SPY 1h: arındırmasız 0,00 / 162 olay ↔ arındırılmış 0,71 / 108): arındırma yoksa eşiği
    çoğunlukla HER GÜNÜN açılış barı aşar, bu olaylar günde bir ve düzenli aralıklıdır → gerçek kümelenme maskelenir.
    Kurgu: önce gerçek kümelenme, SONRA kümelenmeden bağımsız yüksek oynaklıklı açılış barı."""
    r, tarih = _gun_ici(u_carpan=(1,) * 7, kume=True, tohum=tohum)
    r = r.copy()
    r[0::7] *= 4.0
    arindirilmis = aq._hawkes_blok(r, tarih, "1h")
    ham = aq._hawkes_blok(r, tarih, "1d")                              # günlük kip = arındırma YOK
    assert arindirilmis["mevsimsellik"] == "dakika dilimi" and ham["mevsimsellik"] == "yok (günlük)"
    d_ar = arindirilmis["fit"]["dallanma"]
    d_ham = ham["fit"]["dallanma"] if ham["fit"] else 0.0
    # Tur-130 (BULGU-130-8): "arındırmasız dallanma 0,00" kısmen OPTİMİZATÖR yapaylığıydı (ölçek-kör β başlangıçlarıyla
    # L-BFGS-B α = 0'da takılıyordu); ölçekli başlangıçlarla ham seri ~0,50, arındırılmış ~0,65–0,68. Yön korunur, fark
    # Tur-129'un söylediğinden KÜÇÜK.
    assert d_ar > d_ham
    assert ham["n_olay"] > arindirilmis["n_olay"]                      # açılış barları ham olay kümesini şişirir


def test_hawkes_gercek_kumelenmeyi_bulur():
    r, tarih = _gun_ici(u_carpan=(1,) * 7, kume=True, tohum=4)
    h = aq._hawkes_blok(r, tarih, "1h")
    assert h["fit"] is not None and h["fit"]["dallanma"] > 0.3 and h["fit"]["lr_poisson"] > 5
    assert len(h["yogunluk"]) == len(h["izgara_tarih"]) == aq.HAWKES_IZGARA


def test_hawkes_az_olayda_neden_soyler():
    r, tarih = _gun_ici(n_gun=40, u_carpan=(1,) * 7)
    r = np.clip(r, -0.004, 0.004)
    h = aq._hawkes_blok(r, tarih, "1h")
    assert h["fit"] is None and "olay" in h["neden"]


# ---------------------------------------------------------------------------
# 4) Bağlantı — uç, katalog, pano
# ---------------------------------------------------------------------------
def _bar_df(n=1100, tohum=21):
    r = _garch_sim(n, tohum=tohum)
    c = 100 * np.exp(np.cumsum(r))
    idx = pd.bdate_range("2021-01-04", periods=n)
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)


def test_uc_geri_test_sozlesmesi(monkeypatch):
    from fastapi.testclient import TestClient

    from nihai.web.web_dashboard import app

    class P:
        def get_bars(self, sym, interval, lb):
            return _bar_df()
    monkeypatch.setattr(aq, "_provider", lambda: P())
    aq._geritest_onbellek.cache_clear()
    c = TestClient(app)
    d = c.get("/api/quant/var_geritest?symbol=XYZ&pencere=500&yeniden=63").json()
    assert d["ok"] and d["causal"] and d["n_oos"] == 1099 - 500 and not d["onbellekten"]
    assert {m["ad"] for m in d["modeller"]} == set(rg.MODELLER)
    for m in d["modeller"]:
        assert m["basel"]["bolge"] in ("yesil", "sari", "kirmizi")    # metin alanı düşmedi (BULGU-56-1 sınıfı)
        if m["ad"] in rg.CAVIAR_MODELLER:                             # Tur-191: kuantil modeli ES üretmez
            assert m["z2"] is None
        else:
            assert m["z2"]["bolge"] in ("yesil", "sari", "kirmizi")
        assert m["var_99"]["n"] == d["n_oos"]
    assert d["hizlandirma"]["dil"] == "C" and d["hizlandirma"]["etkin"] == YEREL
    assert len(d["seri"]["dates"]) == len(d["seri"]["getiri"]) == len(d["seri"]["var99"]["fhs"]) == 500
    assert d["mcs"]["qlike"]["kume"] and d["hesap_ms"] > 0
    d2 = c.get("/api/quant/var_geritest?symbol=XYZ&pencere=500&yeniden=63").json()
    assert d2["onbellekten"] and d2["modeller"] == d["modeller"]
    assert not c.get("/api/quant/var_geritest?pencere=100").json()["ok"]
    assert not c.get("/api/quant/var_geritest?yeniden=0").json()["ok"]


def test_uc_kisa_seride_neden_soyler(monkeypatch):
    from fastapi.testclient import TestClient

    from nihai.web.web_dashboard import app

    class P:
        def get_bars(self, sym, interval, lb):
            return _bar_df(n=600)
    monkeypatch.setattr(aq, "_provider", lambda: P())
    d = TestClient(app).get("/api/quant/var_geritest?symbol=XYZ&pencere=500").json()
    assert not d["ok"] and "Yetersiz" in d["reason"]


def test_mikro_ucu_hawkes_blogunu_tasir(monkeypatch):
    from fastapi.testclient import TestClient

    from nihai.web.web_dashboard import app

    r, tarih = _gun_ici(n_gun=120, u_carpan=(1,) * 7, kume=True, tohum=4)
    c = 100 * np.exp(np.cumsum(np.r_[0.0, r]))
    idx = pd.DatetimeIndex(["2024-01-01 12:30:00"] + tarih)
    df = pd.DataFrame({"open": c, "high": c * 1.001, "low": c * 0.999, "close": c, "volume": 1e5}, index=idx)

    class P:
        def get_bars(self, sym, interval, lb):
            return df
    monkeypatch.setattr(aq, "_provider", lambda: P())
    d = TestClient(app).get("/api/quant/micro?symbol=XYZ&interval=1h&lookback=1500").json()
    assert d["ok"] and d["hawkes"] is not None and d["hawkes"]["mevsimsellik"] == "dakika dilimi"


def test_katalog_formulleri_yeni_fonksiyonlari_aniyor():
    risk = next(m for m in aq._CATALOG if m["id"] == "risk")
    micro = next(m for m in aq._CATALOG if m["id"] == "micro")
    for f in ("kayan_tahmin", "kupiec_pof", "christoffersen", "basel_trafik", "acerbi_szekely_z2",
              "model_guven_kumesi"):
        assert f"risk_geritest.{f}" in risk["formul"] and hasattr(rg, f)
    assert {"advanced_math.hawkes_fit", "advanced_math.hawkes_intensity"} <= set(micro["formul"])


def test_pano_baglantisi():
    assert '<canvas id="qmc-risk-bt"></canvas>' in HTML and '<canvas id="qmc-mi-hawkes"></canvas>' in HTML
    assert "qmChart('qmc-risk-bt'" in HTML and "qmChart('qmc-mi-hawkes'" in HTML
    assert "quant/var_geritest?symbol=" in HTML
    import re
    risk_govde = HTML.split("function qmRenderRisk(d)")[1].split("function qmGeriTest")[0]
    # risk paneliyle birlikte tazelenir — çağrı ETKİN olmalı (yorum satırındaki `// qmGeriTest();` alt dize olarak
    # eşleşiyordu; mutasyon koşusu bunu kaçırdı)
    assert re.search(r"^\s*qmGeriTest\(\);", risk_govde, flags=re.M)
    assert "qmHawkesCiz(d.hawkes)" in HTML.split("function qmRenderMicro(d)")[1].split("function qmHawkesCiz")[0]
    for id_ in ("qm-bt-pen", "qm-bt-yen", "qm-bt-model", "qm-bt-durum", "qm-bt-tablo", "qm-bt-not"):
        assert f'id="{id_}"' in HTML
    assert "d.bosluk_kirpilan" in HTML and "hz.etkin" in HTML          # boşluk ve C durumu operatöre söylenir


def test_ingilizce_sozlukte_eksik_yok():
    from tools import pano_i18n
    eksik = [k for k in pano_i18n.eksikler() if any(s in k for s in ("Geri test", "Hawkes", "ihlal", "MCS",
                                                                     "öz-uyarım", "dışsal taban", "örneklem-dışı"))]
    assert eksik == []
