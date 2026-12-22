"""Tur-120 P15 — TABAN MARJI (dış ağacın log-odds'unun yön logitine eklenmesi): kilit testleri.

`research/tur117_colab.py`: `marj_ekle`, `adim_at(marj=)`, `tahmin(marj=)`, `veri_yukle` (n_toplam/n_son/purge/ozet_x_tam),
`ham_ozet`, `taban_marj_yukle`, `--taban-marj` ile döngü + kimlik. Hepsi küçük modelle, sabit tohumla, CPU'da koşar.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from nihai.ai import neural

pytestmark = pytest.mark.skipif(not neural.TORCH_AVAILABLE, reason="torch yok")
torch = neural.torch

from research import tur117_colab as C  # noqa: E402

CPU = torch.device("cpu")
NAMES = [f"f{i}" for i in range(6)]


def _model(tohum: int = 3):
    return C.model_kur("peta_mini_tohum", NAMES, tohum, CPU)


def _logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


# =========================================================================== 1. marj_ekle
def test_marj_ekle_none_ayni_nesne():
    """Kilitlenen: marj None ise `marj_ekle` girdiyi DOKUNMADAN (aynı nesne) döndürür → varsayılan yol bit-denk."""
    yon = torch.randn(5, 2)
    assert C.marj_ekle(yon, None) is yon


def test_marj_ekle_sigmoid_esdegeri():
    """Kilitlenen: softmax(marj_ekle(l, m))[:,1] == sigmoid(l1 − l0 + m) (float64, sıkı tolerans); marj yalnız sınıf-1
    logitine eklenir (sınıf-0 sütunu değişmez)."""
    g = torch.Generator().manual_seed(1)
    yon = torch.randn(40, 2, generator=g, dtype=torch.float64)
    m = torch.randn(40, generator=g, dtype=torch.float64) * 3
    out = C.marj_ekle(yon, m)
    assert torch.equal(out[:, 0], yon[:, 0])
    p = torch.softmax(out, -1)[:, 1]
    assert torch.allclose(p, torch.sigmoid(yon[:, 1] - yon[:, 0] + m), atol=1e-12, rtol=0)


def test_marj_ekle_dtype_ve_aygit_yone_uyar():
    """Kilitlenen: marj (float64) yön dtype'ına çevrilir — bf16 yön bf16 kalır, fp32 yön fp32; aygıt yönün aygıdı."""
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        yon = torch.randn(6, 2).to(dt)
        out = C.marj_ekle(yon, torch.randn(6, dtype=torch.float64))
        assert out.dtype == dt and out.device == yon.device and out.shape == (6, 2)


# =========================================================================== 2. tahmin
def test_tahmin_marjsiz_bit_denk_ve_marjli_fark_tam_marj():
    """Kilitlenen: `tahmin(m, X, dev)` ile `tahmin(m, X, dev, None)` bit-denk; marjla logit(p_marj) − logit(p_düz) == marj
    satır satır (1e-9; kırpma sonrası), 512'lik küme sınırları (1300 satır) aşılarak; uzunluk uyuşmazlığı ValueError."""
    model = _model()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1300, len(NAMES)))
    a = C.tahmin(model, X, CPU)
    b = C.tahmin(model, X, CPU, None)
    assert np.array_equal(a, b) and a.dtype == np.float64
    m = rng.normal(size=1300) * 0.7
    pm = C.tahmin(model, X, CPU, m)
    assert pm.shape == (1300,)
    assert np.max(np.abs((_logit(pm) - _logit(a)) - m)) < 1e-9
    with pytest.raises(ValueError):
        C.tahmin(model, X, CPU, m[:-1])


def test_tahmin_egitim_kipini_geri_yukler():
    """Kilitlenen: marjlı çağrı da modelin train/eval kipini çağrı öncesine döndürür."""
    model = _model()
    model.train()
    C.tahmin(model, np.zeros((3, len(NAMES))), CPU, np.zeros(3))
    assert model.training


# =========================================================================== 3. adim_at
def _grad_ve_kayip(marj, kwarg_var: bool):
    model = _model()
    model.train()
    g = torch.Generator().manual_seed(7)
    xb = torch.randn(32, len(NAMES), generator=g)
    yb = (torch.rand(32, generator=g) < 0.5).long()
    torch.manual_seed(123)
    kw = {"marj": marj} if kwarg_var else {}
    # yerleşim "standart" DEĞİL + opts boş: geri yayılım olur, gradyanlar silinmez, adım atılmaz
    kayip = C.adim_at(model, {}, xb, yb, "dis", False, 1.0, **kw)
    grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    return kayip, grads


def test_adim_at_marj_none_ve_sifir_marj_ayni_kayip_ve_gradyan():
    """Kilitlenen: `marj=None` (ya da kwarg verilmemesi) eski yolla AYNI kayıp ve gradyanları verir; sıfır marj tensörü de
    aynı kaybı verir (sınıf-1'e 0 eklemek çıktıyı değiştirmez); sıfırdan farklı marj kaybı değiştirir."""
    k0, g0 = _grad_ve_kayip(None, False)
    k1, g1 = _grad_ve_kayip(None, True)
    assert k0 == k1 and g0.keys() == g1.keys() and len(g0) > 0
    assert all(torch.equal(g0[k], g1[k]) for k in g0)
    kz, _ = _grad_ve_kayip(torch.zeros(32), True)
    assert kz == pytest.approx(k0, abs=1e-6)
    kn, _ = _grad_ve_kayip(torch.full((32,), 2.0), True)
    assert abs(kn - k0) > 1e-4


def test_adim_at_marjli_adim_parametre_gunceller():
    """Kilitlenen: marjlı adım `standart` yerleşimde gerçekten parametreyi günceller."""
    model = _model()
    model.train()
    opts = C.optimizatorler(model, 1e-2, 0.0, "standart", None, None, None, None, None)
    once = copy.deepcopy(model.state_dict())
    g = torch.Generator().manual_seed(2)
    xb = torch.randn(32, len(NAMES), generator=g)
    yb = (torch.rand(32, generator=g) < 0.5).long()
    C.adim_at(model, opts, xb, yb, "standart", False, 1.0, marj=torch.randn(32))
    sonra = model.state_dict()
    assert any(not torch.equal(once[k], sonra[k]) for k in once)


# =========================================================================== 4. taban_marj_yukle
N, F, PURGE = 200, 4, 5
PNAMES = [f"p{i}" for i in range(F)]


def _paket(yol: Path, n: int = N, tohum: int = 0, purge: int = PURGE) -> Path:
    rng = np.random.default_rng(tohum)
    np.savez(yol, X=rng.normal(size=(n, F)).astype(np.float32), y=(rng.random(n) < 0.5).astype(np.float32),
             names=np.array(PNAMES), purge=np.array(purge))
    return yol


def _marj_dosyasi(yol: Path, veri_yolu: Path, eklar: dict[str, Path] | None = None,
                  ozet: str | None = None) -> Path:
    ov = {"veri_ozet_x": ozet or C.ham_ozet(str(veri_yolu)),
          "veri": np.arange(len(np.load(veri_yolu)["X"]), dtype=float)}
    for ad, p in (eklar or {}).items():
        z = np.load(p)
        ov[f"ek_{ad}"] = 1000.0 + np.arange(len(z["X"]), dtype=float)
        ov[f"ek_{ad}_ozet_x"] = C.ham_ozet(str(p))
    np.savez(yol, **ov)
    return yol


def test_ham_ozet_veri_yukle_ozet_x_ile_ayni(tmp_path):
    """Kilitlenen: `ham_ozet(dosya)` == `veri_yukle(dosya)["ozet_x"]` (kırpmasız); `ozet_x_tam` kırpmada da TAM dosyanın
    özetidir, `ozet_x` ise kırpılmışın."""
    p = _paket(tmp_path / "d.npz")
    v = C.veri_yukle(str(p))
    assert v["ozet_x"] == C.ham_ozet(str(p)) == v["ozet_x_tam"]
    k = C.veri_yukle(str(p), 100)
    assert k["ozet_x_tam"] == v["ozet_x"] and k["ozet_x"] != k["ozet_x_tam"]


@pytest.mark.parametrize("n_satir", [None, 120])
def test_marj_dilimleri_veri_yukle_ile_ayni_satirlar(tmp_path, n_satir):
    """Kilitlenen: marj[i] = i iken `tr/va/te` dilimleri `veri_yukle`nin X dilimleriyle AYNI satır konumlarını kapsar
    (tr = baştan, va = n_son − n_va..n_son, te = n_son + purge..), purge satırları hiçbirinde yok; `--n-satir` kırpmasında
    özet denetimi TAM dosya özetiyle yapılır."""
    p = _paket(tmp_path / "d.npz")
    mp = _marj_dosyasi(tmp_path / "m.npz", p)
    v = C.veri_yukle(str(p), n_satir, 0.2)
    m = C.taban_marj_yukle(str(mp), v, None)
    n_tr, n_va, n_son = len(v["Xtr"]), len(v["Xva"]), v["n_son"]
    assert v["purge"] == PURGE and n_va > 0
    assert len(m["tr"]) == n_tr and len(m["va"]) == n_va and len(m["te"]) == len(v["Xte"])
    assert np.array_equal(m["tr"], np.arange(n_tr))
    assert np.array_equal(m["va"], np.arange(n_son - n_va, n_son))
    assert np.array_equal(m["te"], np.arange(n_son + PURGE, v["n_toplam"]))
    assert m["ek"] is None and len(m["ozet"]) == 16
    kapsanan = set(m["tr"]) | set(m["va"]) | set(m["te"])
    assert not (set(range(n_son, n_son + PURGE)) & kapsanan)
    # konum denetimi: marj indisi i olan satırın ham X'i, veri_yukle dilimindeki satırla aynı
    ham = np.load(p)["X"].astype(float)
    assert np.allclose(v["Xte"] * v["sd"] + v["mu"], ham[m["te"].astype(int)])
    assert np.allclose(v["Xva"] * v["sd"] + v["mu"], ham[m["va"].astype(int)])
    assert np.allclose(v["Xtr"] * v["sd"] + v["mu"], ham[m["tr"].astype(int)])


def test_marj_dogrulamasiz_va_bos(tmp_path):
    """Kilitlenen: `dogrulama=0` iken `va` dilimi boştur ve `tr` eğitim dilimiyle aynı uzunluktadır."""
    p = _paket(tmp_path / "d.npz")
    v = C.veri_yukle(str(p), None, 0.0)
    m = C.taban_marj_yukle(str(_marj_dosyasi(tmp_path / "m.npz", p)), v, None)
    assert len(m["va"]) == 0 and len(m["tr"]) == len(v["Xtr"])


def test_marj_yanlis_ozet_valueerror(tmp_path):
    """Kilitlenen: marj dosyasındaki `veri_ozet_x` verininkiyle uyuşmazsa ValueError; başka kümenin marjı da reddedilir."""
    p = _paket(tmp_path / "d.npz")
    v = C.veri_yukle(str(p), None, 0.1)
    mp = _marj_dosyasi(tmp_path / "m.npz", p, ozet="0" * 16)
    with pytest.raises(ValueError, match="başka bir veri"):
        C.taban_marj_yukle(str(mp), v, None)
    q = _paket(tmp_path / "q.npz", tohum=9)
    with pytest.raises(ValueError):
        C.taban_marj_yukle(str(_marj_dosyasi(tmp_path / "m2.npz", q)), v, None)


def test_marj_sonlu_olmayan_ve_kisa_valueerror(tmp_path):
    """Kilitlenen: NaN içeren ya da veriden KISA marj dizisi ValueError verir."""
    p = _paket(tmp_path / "d.npz")
    v = C.veri_yukle(str(p), None, 0.1)
    z = np.load(_marj_dosyasi(tmp_path / "m.npz", p))
    kotu = np.array(z["veri"])
    kotu[3] = np.nan
    np.savez(tmp_path / "nan.npz", veri=kotu, veri_ozet_x=str(z["veri_ozet_x"]))
    with pytest.raises(ValueError):
        C.taban_marj_yukle(str(tmp_path / "nan.npz"), v, None)
    np.savez(tmp_path / "kisa.npz", veri=np.array(z["veri"])[:-10], veri_ozet_x=str(z["veri_ozet_x"]))
    with pytest.raises(ValueError):
        C.taban_marj_yukle(str(tmp_path / "kisa.npz"), v, None)


def test_ek_test_anahtari_ozetle_secilir(tmp_path):
    """Kilitlenen: ek test marjı, `ek_*_ozet_x` değeri `ham_ozet(ek_yol)`a eşit olan anahtardan alınır; eşleşen yoksa
    ValueError; sonlu olmayan ek marj ValueError."""
    p = _paket(tmp_path / "d.npz")
    a = _paket(tmp_path / "a.npz", n=30, tohum=21)
    b = _paket(tmp_path / "b.npz", n=40, tohum=22)
    c = _paket(tmp_path / "c.npz", n=25, tohum=23)
    mp = _marj_dosyasi(tmp_path / "m.npz", p, {"A": a, "B": b})
    v = C.veri_yukle(str(p), None, 0.1)
    ma = C.taban_marj_yukle(str(mp), v, str(a))
    mb = C.taban_marj_yukle(str(mp), v, str(b))
    assert np.array_equal(ma["ek"], 1000.0 + np.arange(30)) and np.array_equal(mb["ek"], 1000.0 + np.arange(40))
    with pytest.raises(ValueError, match="ek testin"):
        C.taban_marj_yukle(str(mp), v, str(c))
    z = dict(np.load(mp))
    z["ek_A"] = z["ek_A"].copy()
    z["ek_A"][0] = np.inf
    np.savez(tmp_path / "bozuk.npz", **z)
    with pytest.raises(ValueError, match="sonlu"):
        C.taban_marj_yukle(str(tmp_path / "bozuk.npz"), v, str(a))


# =========================================================================== 5. uçtan uca
N_EK = 60


def _kosu_args(dizin: Path, *ek: str):
    return C.ayristirici().parse_args(
        ["--asama", "kosu", "--yapi", "peta_mini_tohum", "--veri", "sentetik", "--n-satir", "400", "--bs", "64",
         "--epok", "1", "--aygit", "cpu", "--yerlesim", "standart", "--lr", "1e-3", "--lr-lora", "4e-3",
         "--lr-vektor", "1e-3", "--lr-cikis", "1e-3", "--lr-gomme", "1e-3", "--deterministik", "1", "--gunluk", "1000",
         "--kayit-dk", "9999", "--kayit-dizini", str(dizin), *ek])


def _marj_yaz(yol: Path, ek_yol: Path, tohum: int) -> Path:
    """Sentetik görev için ÜRETİCİNİN biçiminde marj dosyası (veri = tüm küme, ek_A = ek test)."""
    tam = C.veri_yukle("sentetik")
    rng = np.random.default_rng(tohum)
    np.savez(yol, veri=rng.normal(size=tam["n_toplam"]) * 0.5, ek_A=rng.normal(size=N_EK) * 0.5,
             veri_ozet_x=tam["ozet_x"], ek_A_ozet_x=C.ham_ozet(str(ek_yol)))
    return yol


def _sifir_marj(yol: Path) -> Path:
    tam = C.veri_yukle("sentetik")
    np.savez(yol, veri=np.zeros(tam["n_toplam"]), veri_ozet_x=tam["ozet_x"])
    return yol


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    kok = tmp_path_factory.mktemp("marj_e2e")
    names = C.veri_yukle("sentetik", 400)["names"]
    rng = np.random.default_rng(11)
    ek = kok / "ek.npz"
    np.savez(ek, X=rng.normal(size=(N_EK, len(names))), y=(rng.random(N_EK) < 0.5).astype(float),
             names=np.array(names))
    m1, m2 = _marj_yaz(kok / "m1.npz", ek, 4), _marj_yaz(kok / "m2.npz", ek, 5)
    d = kok / "kayit"
    r = C.kosu(_kosu_args(d, "--taban-marj", str(m1), "--ek-test", str(ek), "--dogrulama-orani", "0.1"))
    return {"r": r, "dizin": d, "ek": ek, "m1": m1, "m2": m2}


def test_uctan_uca_marjli_kosu_dosyalar_ve_kimlik(e2e):
    """Kilitlenen: `--taban-marj` ile koşu biter, `p_te_epok01` ve `p_ek_epok01` yazılır (ek satır sayısı, değerler
    [0,1], sonlu) ve kayıt kimliğinde `taban_marj` (16 haneli özet) bulunur."""
    d = e2e["dizin"]
    pte, pek = np.load(d / "p_te_epok01.npy"), np.load(d / "p_ek_epok01.npy")
    assert len(pek) == N_EK and len(pte) > 0
    for p in (pte, pek):
        assert np.isfinite(p).all() and float(p.min()) >= 0.0 and float(p.max()) <= 1.0
    kimlik = json.loads((C.son_kayit(d) / "meta.json").read_text(encoding="utf-8"))["kimlik"]
    assert isinstance(kimlik["taban_marj"], str) and len(kimlik["taban_marj"]) == 16


def test_devam_baska_marjla_kimlik_uyusmazligi(e2e, tmp_path):
    """Kilitlenen: aynı kayıt dizininde FARKLI marj dosyasıyla devam `SystemExit("KİMLİK UYUŞMAZ")` verir ve nedeni
    (`taban_marj`) söyler."""
    d = tmp_path / "kopya"
    shutil.copytree(e2e["dizin"], d)
    with pytest.raises(SystemExit, match="KİMLİK") as h:
        C.kosu(_kosu_args(d, "--taban-marj", str(e2e["m2"]), "--ek-test", str(e2e["ek"]), "--dogrulama-orani", "0.1"))
    assert "taban_marj" in str(h.value)


def test_devam_marjsiz_kimlik_uyusmazligi(e2e, tmp_path):
    """Kilitlenen: marjlı kayıttan `--taban-marj` OLMADAN devam da `KİMLİK UYUŞMAZ` verir."""
    d = tmp_path / "kopya2"
    shutil.copytree(e2e["dizin"], d)
    with pytest.raises(SystemExit, match="KİMLİK") as h:
        C.kosu(_kosu_args(d, "--ek-test", str(e2e["ek"]), "--dogrulama-orani", "0.1"))
    assert "taban_marj" in str(h.value)


def test_devam_marjsiz_kayittan_marjla_kimlik_uyusmazligi(tmp_path):
    """Kilitlenen: ters yön — marjsız kayıttan `--taban-marj` ile devam reddedilir (kimlikte `taban_marj` yok ↔ var)."""
    d = tmp_path / "marjsiz"
    C.kosu(_kosu_args(d))
    mp = _sifir_marj(tmp_path / "m.npz")
    with pytest.raises(SystemExit, match="KİMLİK") as h:
        C.kosu(_kosu_args(d, "--taban-marj", str(mp)))
    assert "taban_marj" in str(h.value)


def test_marj_ek_test_olmadan_calisir(tmp_path):
    """Kilitlenen: `--ek-test` verilmeden `--taban-marj` çalışır (ek marj aranmaz, `p_ek*` yazılmaz)."""
    mp = _sifir_marj(tmp_path / "m.npz")
    d = tmp_path / "k"
    C.kosu(_kosu_args(d, "--taban-marj", str(mp)))
    assert (d / "p_te_epok01.npy").exists() and not list(d.glob("p_ek*"))


def test_sifir_marj_marjsiz_kosuyla_ayni_ve_belirlenimcilik(tmp_path):
    """Kilitlenen: marjsız koşu iki kez bit-denk (`--deterministik 1`); tümü-sıfır marjla koşu aynı eğitim yolunu izler
    (sıfır marj çıktıyı değiştirmez) → `p_te_epok01` yaklaşık eşit."""
    mp = _sifir_marj(tmp_path / "m0.npz")
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    C.kosu(_kosu_args(a))
    C.kosu(_kosu_args(b))
    C.kosu(_kosu_args(c, "--taban-marj", str(mp)))
    pa, pb, pc = (np.load(x / "p_te_epok01.npy") for x in (a, b, c))
    assert np.array_equal(pa, pb)
    assert np.allclose(pa, pc, atol=1e-5)


def test_ayristirici_taban_marj_bayragi():
    """Kilitlenen: `--taban-marj` tanınır, varsayılan None."""
    ap = C.ayristirici()
    assert ap.parse_args(["--asama", "kosu"]).taban_marj is None
    assert ap.parse_args(["--asama", "kosu", "--taban-marj", "x.npz"]).taban_marj == "x.npz"


def test_marj_egitimde_ve_ek_testte_gercekten_kullanilir(tmp_path):
    """Kilitlenen (mutasyon sınamasında KAÇAN iki kusur — dosyalar yazılıyor ama marj değerleri kullanılmıyordu):
    (1) eğitim adımı batch satırlarının marjını alır — etiketi tam bilen marj (+8 / −8) ile yön kaybı sıfıra iner,
    toplam eğitim kaybı aynı ayarlı marjsız koşununkinden belirgin düşüktür; (2) ek test, EK TESTİN marjıyla değerlendirilir — +25'lik ek marj P(1)'i 1'e iter."""
    from research import tur114_mega_gelistirme as T114

    tam = C.veri_yukle("sentetik")
    y_tam = np.asarray(T114.sentetik()[1], dtype=float)
    assert len(y_tam) == tam["n_toplam"]
    names = C.veri_yukle("sentetik", 400)["names"]
    rng = np.random.default_rng(12)
    ek = tmp_path / "ek.npz"
    np.savez(ek, X=rng.normal(size=(N_EK, len(names))), y=(rng.random(N_EK) < 0.5).astype(float), names=np.array(names))
    mp = tmp_path / "bilen.npz"
    np.savez(mp, veri=np.where(y_tam > 0.5, 8.0, -8.0), ek_A=np.full(N_EK, 25.0), veri_ozet_x=tam["ozet_x"],
             ek_A_ozet_x=C.ham_ozet(str(ek)))
    r = C.kosu(_kosu_args(tmp_path / "k", "--taban-marj", str(mp), "--ek-test", str(ek), "--dogrulama-orani", "0.1"))
    r0 = C.kosu(_kosu_args(tmp_path / "k0", "--ek-test", str(ek), "--dogrulama-orani", "0.1"))
    kayip, kayip0 = r["durum"]["gecmis"][-1]["egitim_kayip"], r0["durum"]["gecmis"][-1]["egitim_kayip"]
    assert kayip < kayip0 - 0.3, (kayip, kayip0)      # kayıp yardımcı terimler de taşır → marjsız koşuya göre kıyas
    pek = np.load(tmp_path / "k" / "p_ek_epok01.npy")
    assert float(pek.min()) > 0.99
