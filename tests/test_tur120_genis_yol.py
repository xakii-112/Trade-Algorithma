"""Tur-120 P13 — GENİŞ YOL (Wide & Deep kestirmesi), Colab döngüsü bağlantıları ve eşleştirilmiş kıyas: kilit testleri.

A. `nihai/ai/neural.py` `enable_wide_path` + `forward` dalı: kurulumda bit-denklik, RNG tüketmeme, idempotans, state_dict,
   etkinin doğruluğu, sıcaklıktan bağımsızlık, gradyan, iki basamak + tohumlu-2.
B. `research/tur117_colab.py`: `genis_katmanlari`, `optimizatorler(lr_genis)`, `ek_test_yukle`, `veri_yukle` mu/sd, döngü
   (epok dosyaları, kimlik), ayrıştırıcı ve yeni yapılar.
C. `research/tur120_peta.py`: `auc_sirali`, eşleştirilmiş önyükleme, KURAL-Ü/K, KAPI-13a, `kiyas`, `main --asama kiyas`.
Hepsi küçük modellerle, sabit tohumla, CPU'da koşar.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nihai.ai import neural

pytestmark = pytest.mark.skipif(not neural.TORCH_AVAILABLE, reason="torch yok")
torch = neural.torch

from research import tur117_colab as C  # noqa: E402
from research import tur120_peta as P  # noqa: E402

CPU = torch.device("cpu")
OV = dict(d_model=16, n_blocks=2, n_heads=2, expert_ffn=8, n_routed=12, top_k=3, shared_ffn=16, fusion_hidden=32)
RANK = 2
NAMES = [f"f{i}" for i in range(6)]
TIERS = [P.TIER, "quant_transformer_tera"]


def _model(tier: str, tohum: int = 3):
    m = neural._build_torch_model(tier, NAMES, tohum, **OV)
    m.eval()
    return m


def _x(b: int = 7, seed: int = 5):
    return torch.randn(b, len(NAMES), generator=torch.Generator().manual_seed(seed))


# =========================================================================== A. GENİŞ YOL (neural.py)
@pytest.mark.parametrize("tier", TIERS)
def test_kurulum_bit_denk_rng_degismez_idempotent(tier):
    """Kilitlenen: `enable_wide_path` sıfırla ilklenir → çıktı BİT-DENK (`torch.equal`), RNG durumu değişmez (tüketmez),
    ilk çağrı True / ikincisi False, parametre sayısı ikinci çağrıda değişmez. Bozulursa kayıtlı eski modellerin çıktısı
    ve tohumlu yerleşimin tekrarlanabilirliği sessizce kayar."""
    m = _model(tier)
    x = _x()
    with torch.no_grad():
        once = m(x)["direction"].clone()
    rng0 = torch.get_rng_state()
    assert m.enable_wide_path() is True
    assert torch.equal(rng0, torch.get_rng_state())
    n1 = sum(p.numel() for p in m.parameters())
    assert m.enable_wide_path() is False
    assert sum(p.numel() for p in m.parameters()) == n1
    with torch.no_grad():
        sonra = m(x)["direction"]
    assert torch.equal(once, sonra)


@pytest.mark.parametrize("tier", TIERS)
def test_state_dict_yalniz_iki_anahtar_sekil_ve_sifir(tier):
    """Kilitlenen: kurulumla state_dict'e TAM `wide_weight` ve `wide_bias` girer; şekiller (n_features, 2) ve (2,); ikisi de
    sıfır. Kayıt/yükleme (yukle: `eksik` anahtar denetimi) bu adlara dayanır."""
    m = _model(tier)
    once = set(m.state_dict())
    m.enable_wide_path()
    sd = m.state_dict()
    assert set(sd) - once == {"wide_weight", "wide_bias"} and once <= set(sd)
    assert tuple(sd["wide_weight"].shape) == (len(NAMES), 2) and tuple(sd["wide_bias"].shape) == (2,)
    assert float(sd["wide_weight"].abs().max()) == 0.0 and float(sd["wide_bias"].abs().max()) == 0.0


@pytest.mark.parametrize("tier", TIERS)
def test_etki_dogru_sutun_bias_ve_sicakliktan_bagimsiz(tier):
    """Kilitlenen: `wide_weight[j,c]=w` yön logitinin c. sütununu TAM `w·x[:,j]` kadar değiştirir, öteki sütun değişmez;
    `wide_bias` sütuna sabit ekler (`+ self.wide_bias`); kestirme sıcaklıkla ÖLÇEKLENMEZ (log_temperature değişince
    katkı aynı kalır)."""
    m = _model(tier)
    m.enable_wide_path()
    x = _x()
    j, c, w = 2, 1, 0.75
    with torch.no_grad():
        taban = m(x)["direction"].clone()
        m.wide_weight[j, c] = w
        d = m(x)["direction"] - taban
        assert torch.allclose(d[:, c], w * x[:, j], atol=1e-6)
        assert float(d[:, 1 - c].abs().max()) < 1e-6
        m.wide_weight.zero_()
        m.wide_bias[0] = 0.4
        d = m(x)["direction"] - taban
        assert torch.allclose(d[:, 0], torch.full((len(x),), 0.4), atol=1e-6)
        assert float(d[:, 1].abs().max()) < 1e-6
        # sıcaklık: aynı wide katkısı iki sıcaklıkta aynı fark
        m.wide_bias.zero_()
        m.wide_weight[j, c] = w
        farklar = []
        for logt in (0.0, 1.0):
            m.log_temperature.fill_(logt)
            m.wide_weight[j, c] = 0.0
            a = m(x)["direction"].clone()
            m.wide_weight[j, c] = w
            farklar.append(m(x)["direction"] - a)
        assert torch.allclose(farklar[0], farklar[1], atol=1e-6)
        assert torch.allclose(farklar[1][:, c], w * x[:, j], atol=1e-6)


def test_kurulmamis_model_wide_yok_ve_ayni_tohum_ayni_cikti():
    """Kilitlenen: geniş yol kurulmamışsa `wide_weight` özniteliği yoktur, state_dict'te anahtar yoktur ve aynı tohumla iki
    ayrı model aynı çıktıyı verir (forward'daki dal hiç çalışmaz → eski basamaklar bit-denk)."""
    a, b = _model(P.TIER, 4), _model(P.TIER, 4)
    assert getattr(a, "wide_weight", None) is None
    assert not any(k.startswith("wide_") for k in a.state_dict())
    x = _x()
    with torch.no_grad():
        assert torch.equal(a(x)["direction"], b(x)["direction"])


@pytest.mark.parametrize("tier", TIERS)
def test_genis_yol_gradyan_alir(tier):
    """Kilitlenen: geniş yol sıfırdayken bile gradyan alır (`wide_weight.grad` sıfır değil) — aksi hâlde optimizatör onu
    hiç açamaz."""
    m = _model(tier)
    m.enable_wide_path()
    m(_x())["direction"].sum().backward()
    assert float(m.wide_weight.grad.abs().max()) > 0.0 and float(m.wide_bias.grad.abs().max()) > 0.0


def test_tohumlu2_modelde_kurulur_ve_cikti_bit_denk():
    """Kilitlenen: tohumlu-2 yerleşiminde (uyarlayıcı "eski") de kurulur, kurulumda çıktı bit-denk kalır, parametreler
    state_dict'te görünür."""
    m = P.tohumlu2_model(P.TIER, OV, NAMES, 7, CPU, rank=RANK, uyarlayici="eski")
    m.eval()
    x = _x()
    with torch.no_grad():
        once = m(x)["direction"].clone()
    assert m.enable_wide_path() is True
    with torch.no_grad():
        assert torch.equal(once, m(x)["direction"])
    assert {"wide_weight", "wide_bias"} <= set(m.state_dict())


# =========================================================================== B. DÖNGÜ (tur117_colab.py)
def test_genis_katmanlari_ve_optimizator_lr():
    """Kilitlenen: `genis_katmanlari` kurulu değilken boş, kuruluyken tam {"wide_weight"}; `optimizatorler(lr_genis=X)`
    wide_weight'e X, 1-B `wide_bias`'a `lr_vektor` verir; `lr_genis=None` iken wide_weight gizli matris `lr`'sini alır
    (`p_lr = lr_genis` satırı)."""
    m = _model("quant_transformer_tera")
    assert C.genis_katmanlari(m) == set()
    m.enable_wide_path()
    assert C.genis_katmanlari(m) == {"wide_weight"}
    opts = C.optimizatorler(m, 1e-4, 0.0, "standart", 1e-3, 1e-3, 1e-3, 4e-3, lr_genis=1e-2)
    assert opts["wide_weight"].param_groups[0]["lr"] == 1e-2
    assert opts["wide_bias"].param_groups[0]["lr"] == 1e-3
    assert isinstance(opts["wide_bias"], torch.optim.AdamW)
    eski = C.optimizatorler(m, 1e-4, 0.0, "standart", 1e-3)
    assert eski["wide_weight"].param_groups[0]["lr"] == 1e-4
    assert eski["wide_bias"].param_groups[0]["lr"] == 1e-3


def _paket_npz(yol: Path, n: int = 200, f: int = 5, seed: int = 0, purge: int = 0, sabit_sutun: bool = False) -> list[str]:
    rng = np.random.default_rng(seed)
    X = rng.normal(3.0, 2.0, (n, f))
    if sabit_sutun:
        X[:, 1] = 7.0
    y = (rng.random(n) < 0.45).astype(float)
    names = [f"g{i}" for i in range(f)]
    np.savez(yol, X=X, y=y, names=np.array(names), purge=purge)
    return names


def test_veri_yukle_mu_sd_hamdan_hesaplananla_ayni(tmp_path):
    """Kilitlenen: `veri_yukle`'nin döndürdüğü mu/sd eğitim diliminin HAM X'inden (ilk n_tr satır) hesaplananla aynıdır
    (doğrulama dilimi 0 ve >0 için), sd'de sıfır yoktur (sabit sütun → 1)."""
    yol = tmp_path / "v.npz"
    _paket_npz(yol, sabit_sutun=True)
    z = np.load(yol)
    X = z["X"].astype(float)
    for dog, n_tr in ((0.0, 160), (0.1, 160 - 16)):
        v = C.veri_yukle(str(yol), dogrulama=dog)
        assert len(v["Xtr"]) == n_tr
        assert np.allclose(v["mu"], X[:n_tr].mean(0)) and np.allclose(v["sd"][[0, 2, 3, 4]], X[:n_tr].std(0)[[0, 2, 3, 4]])
        assert v["sd"][1] == 1.0 and bool(np.all(v["sd"] > 0))
        assert np.allclose(v["Xtr"], (X[:n_tr] - v["mu"]) / v["sd"])


def test_ek_test_yukle_egitim_istatistigiyle_olcekler_ve_reddeder(tmp_path):
    """Kilitlenen: ek test EĞİTİMİN mu/sd'siyle ölçeklenir (kendi istatistiğiyle değil — sızıntı); özellik adı sırası ya da
    adı farklıysa ve NaN varsa `ValueError` (sessiz kaymış sütun yok)."""
    mu, sd = np.array([1.0, 2.0, 3.0]), np.array([2.0, 0.5, 4.0])
    names = ["a", "b", "c"]
    X = np.arange(12, dtype=float).reshape(4, 3)
    y = np.array([0.0, 1.0, 1.0, 0.0])
    ok = tmp_path / "ok.npz"
    np.savez(ok, X=X, y=y, names=np.array(names))
    e = C.ek_test_yukle(str(ok), mu, sd, names)
    assert np.allclose(e["X"], (X - mu) / sd) and e["n"] == 4 and np.array_equal(e["y"], y)
    sirali = tmp_path / "sira.npz"
    np.savez(sirali, X=X, y=y, names=np.array(["b", "a", "c"]))
    with pytest.raises(ValueError):
        C.ek_test_yukle(str(sirali), mu, sd, names)
    farkli = tmp_path / "farkli.npz"
    np.savez(farkli, X=X, y=y, names=np.array(["a", "b", "z"]))
    with pytest.raises(ValueError):
        C.ek_test_yukle(str(farkli), mu, sd, names)
    Xn = X.copy()
    Xn[2, 1] = np.nan
    nan = tmp_path / "nan.npz"
    np.savez(nan, X=Xn, y=y, names=np.array(names))
    with pytest.raises(ValueError):
        C.ek_test_yukle(str(nan), mu, sd, names)


def test_ayristirici_yeni_bayraklar_ve_yapilar():
    """Kilitlenen: `--genis/--lr-genis/--ek-test` tanınır, varsayılanlar 0/None/None; `peta_tani_tohum_eski` ve
    `tera_tani_tohum2_eski` YAPILAR + TOHUM2_YAPILARI içinde ve uyarlayıcı kipi "eski"."""
    ap = C.ayristirici()
    a = ap.parse_args(["--asama", "kosu"])
    assert a.genis == 0 and a.lr_genis is None and a.ek_test is None
    b = ap.parse_args(["--asama", "kosu", "--genis", "1", "--lr-genis", "0.02", "--ek-test", "x.npz"])
    assert b.genis == 1 and b.lr_genis == 0.02 and b.ek_test == "x.npz"
    for y in ("peta_tani_tohum_eski", "tera_tani_tohum2_eski"):
        assert y in C.YAPILAR and y in C.TOHUM2_YAPILARI and C.uyarlayici_kipi(y) == "eski"
        assert C.TOHUM2_YAPILARI[y] == P.RANK
    assert C.YAPILAR["peta_tani_tohum_eski"] == C.YAPILAR["peta_tani_tohum"]
    assert C.uyarlayici_kipi("peta_tani_tohum") == "cikis"


def _kosu_args(dizin: Path, *ek: str):
    return C.ayristirici().parse_args(
        ["--asama", "kosu", "--yapi", "peta_mini_tohum", "--veri", "sentetik", "--n-satir", "600", "--bs", "64",
         "--epok", "1", "--aygit", "cpu", "--yerlesim", "standart", "--lr", "1e-3", "--lr-lora", "4e-3",
         "--lr-vektor", "1e-3", "--lr-cikis", "1e-3", "--lr-gomme", "1e-3", "--deterministik", "1", "--gunluk", "1000",
         "--kayit-dk", "9999", "--kayit-dizini", str(dizin), *ek])


N_EK = 80


@pytest.fixture(scope="module")
def uctan_uca(tmp_path_factory):
    """Bir kez koşar: sentetik görev, geniş yol açık, ek test + doğrulama dilimi, 1 epok."""
    kok = tmp_path_factory.mktemp("genis_e2e")
    names = C.veri_yukle("sentetik", 600)["names"]
    rng = np.random.default_rng(11)
    ek = kok / "ek.npz"
    np.savez(ek, X=rng.normal(0.0, 1.0, (N_EK, len(names))), y=(rng.random(N_EK) < 0.5).astype(float),
             names=np.array(names))
    d = kok / "kayit"
    r = C.kosu(_kosu_args(d, "--genis", "1", "--lr-genis", "0.01", "--ek-test", str(ek), "--dogrulama-orani", "0.1"))
    return {"r": r, "dizin": d, "ek": ek, "kok": kok}


def test_uctan_uca_epok_dosyalari_ve_kimlik(uctan_uca):
    """Kilitlenen: epok sonunda `p_te_epok01`, `p_ek_epok01` ve (doğrulama dilimi varsa) `p_ek_kal_epok01` yazılır;
    uzunlukları test/ek-test satır sayısıdır, değerler [0,1]; geçmişte `ek_test` (n doğru, kalibre) bulunur; kimlikte
    `genis == 1` ve `lr_genis == 0.01`; modelde geniş yol öğrendi (sıfırdan ayrıldı)."""
    d, r = uctan_uca["dizin"], uctan_uca["r"]
    pte, pek, pkal = (np.load(d / f"{a}_epok01.npy") for a in ("p_te", "p_ek", "p_ek_kal"))
    assert len(pte) == 150 and len(pek) == N_EK and len(pkal) == N_EK
    for p in (pte, pek, pkal):
        assert float(p.min()) >= 0.0 and float(p.max()) <= 1.0
    g = r["durum"]["gecmis"][-1]
    assert g["ek_test"]["n"] == N_EK and "kalibre" in g["ek_test"] and "auc" in g["ek_test"]
    kimlik = json.loads((C.son_kayit(d) / "meta.json").read_text(encoding="utf-8"))["kimlik"]
    assert kimlik["genis"] == 1 and kimlik["lr_genis"] == 0.01
    assert float(r["model"].wide_weight.detach().abs().max()) > 0.0


def test_ek_test_yoksa_ek_dosyalari_yazilmaz(tmp_path):
    """Kilitlenen: `--ek-test` verilmeyince yalnız `p_te` yazılır (`p_ek*` yok), geçmişte `ek_test` anahtarı yok, kimlikte
    `genis` anahtarı yok (eski kayıtlarla kimlik uyumu bozulmaz)."""
    d = tmp_path / "k"
    r = C.kosu(_kosu_args(d))
    assert (d / "p_te_epok01.npy").exists() and not list(d.glob("p_ek*"))
    assert "ek_test" not in r["durum"]["gecmis"][-1]
    kimlik = json.loads((C.son_kayit(d) / "meta.json").read_text(encoding="utf-8"))["kimlik"]
    assert "genis" not in kimlik and "lr_genis" not in kimlik


def test_devam_kimlik_lr_genis_uyusmazligi(uctan_uca, tmp_path):
    """Kilitlenen: aynı kayıt dizininde farklı `--lr-genis` ile devam `SystemExit("KİMLİK UYUŞMAZ")` verir (kimlikte
    `lr_genis`)."""
    d = tmp_path / "kopya"
    import shutil

    shutil.copytree(uctan_uca["dizin"], d)
    with pytest.raises(SystemExit, match="KİMLİK UYUŞMAZ") as h:
        C.kosu(_kosu_args(d, "--genis", "1", "--lr-genis", "0.02", "--ek-test", str(uctan_uca["ek"]),
                          "--dogrulama-orani", "0.1"))
    assert "lr_genis" in str(h.value)


def test_devam_kimlik_genis_kapali_uyusmazligi(uctan_uca, tmp_path):
    """Kilitlenen: kayıt geniş yolluyken geniş yolsuz devam `SystemExit("KİMLİK UYUŞMAZ")` verir ve nedeni (`genis`) söyler.
    Düzeltmeden önce `_kosu_govde` kimliği `yukle`den SONRA karşılaştırıyordu → kayıttaki `wide_weight` modelde
    olmadığı için KeyError fırlıyor, asıl neden hiç söylenmiyordu (test ajanının bulduğu kusur; ilk sürümde xfail)."""
    d = tmp_path / "kopya2"
    import shutil

    shutil.copytree(uctan_uca["dizin"], d)
    with pytest.raises(SystemExit, match="KİMLİK UYUŞMAZ") as h:
        C.kosu(_kosu_args(d, "--genis", "0", "--ek-test", str(uctan_uca["ek"]), "--dogrulama-orani", "0.1"))
    assert "genis" in str(h.value)


def test_devam_kimlik_genis_acik_uyusmazligi(tmp_path):
    """Kilitlenen: ters yön — geniş yolsuz kayıttan `--genis 1` ile devam da yükleme hatası değil `KİMLİK UYUŞMAZ` verir."""
    d = tmp_path / "genissiz"
    C.kosu(_kosu_args(d, "--genis", "0"))
    with pytest.raises(SystemExit, match="KİMLİK UYUŞMAZ") as h:
        C.kosu(_kosu_args(d, "--genis", "1", "--lr-genis", "0.01"))
    assert "genis" in str(h.value)


# =========================================================================== C. KIYAS (tur120_peta.py)
def test_sabitler_on_kayitla_ayni():
    """Kilitlenen: ön-kayıtlı sabitler (lr, eşikler, kapı, tekrar) sessizce değiştirilemez."""
    assert P.LR_GENIS == 1e-2 and P.P13_ESIK == 0.003 and P.P13_KAPI_A == 0.002 and P.P13_TEKRAR == 2000


def test_auc_sirali_sklearn_ile_esit_baglar_dahil_ve_tek_sinif_nan():
    """Kilitlenen: `auc_sirali` = sklearn `roc_auc_score` (eşit değerler/bağlar DAHİL: yuvarlanmış olasılıklar); tek sınıfta
    NaN."""
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.4).astype(float)
    p = np.clip(0.4 + 0.15 * (y - 0.4) + rng.normal(0, 0.2, 500), 0, 1)
    assert abs(P.auc_sirali(y, p) - metrics.roc_auc_score(y, p)) < 1e-12
    pr = np.round(p, 1)
    assert len(np.unique(pr)) < 15
    assert abs(P.auc_sirali(y, pr) - metrics.roc_auc_score(y, pr)) < 1e-12
    assert np.isnan(P.auc_sirali(np.ones(10), rng.random(10))) and np.isnan(P.auc_sirali(np.zeros(10), rng.random(10)))


def test_eslestirilmis_onyukleme_ozdes_ustun_belirlenimci_uyusmaz():
    """Kilitlenen: iki kol aynıysa fark 0 ve aralık [0,0]; belirgin üstün kolda alt sınır > 0; aynı tohumla belirlenimci;
    uzunluk uyuşmazlığında `ValueError`."""
    rng = np.random.default_rng(2)
    y = (rng.random(400) < 0.5).astype(float)
    iyi = y * 0.5 + rng.random(400) * 0.6
    kotu = rng.random(400)
    ozdes = P.eslestirilmis_onyukleme(y, iyi, iyi, tekrar=100)
    assert ozdes["fark"] == 0.0 and ozdes["alt"] == 0.0 and ozdes["ust"] == 0.0
    ustun = P.eslestirilmis_onyukleme(y, iyi, kotu, tekrar=200, tohum=3)
    assert ustun["fark"] > 0.1 and ustun["alt"] > 0.0 and ustun["alt"] <= ustun["ust"] and ustun["n"] == 400.0
    assert ustun == P.eslestirilmis_onyukleme(y, iyi, kotu, tekrar=200, tohum=3)
    with pytest.raises(ValueError):
        P.eslestirilmis_onyukleme(y, iyi[:-1], kotu)


def test_ust_hukmu_sinirlari():
    """Kilitlenen: KURAL-Ü sınırları — eşik ve alt>0 katı (alt=0 → ESIT), −eşik ESIT (dahil), hemen altı GERIDE,
    eşiğin hemen altı ESIT."""
    e = P.P13_ESIK
    assert P.ust_hukmu(e, 0.0001) == "DAHA_IYI"
    assert P.ust_hukmu(e, 0.0) == "ESIT"
    assert P.ust_hukmu(-e, 0.0) == "ESIT" and P.ust_hukmu(-e, -0.5) == "ESIT"
    assert P.ust_hukmu(-0.0031, 0.0) == "GERIDE"
    assert P.ust_hukmu(0.0029, 0.001) == "ESIT"


def test_kaynak_hukmu_dallari():
    """Kilitlenen: KURAL-K — |fark|<eşik GENIS_YOLDAN; ≥eşik ve alt>0 HAVUZ_KATKI; ≥eşik alt≤0 BELIRSIZ; ≤−eşik
    27B_GENIS_DAHA_IYI."""
    e = P.P13_ESIK
    assert P.kaynak_hukmu(0.001, -0.1) == "GENIS_YOLDAN" and P.kaynak_hukmu(-0.0029, 0.1) == "GENIS_YOLDAN"
    assert P.kaynak_hukmu(e, 0.0001) == "HAVUZ_KATKI"
    assert P.kaynak_hukmu(e, 0.0) == "BELIRSIZ" and P.kaynak_hukmu(0.01, -0.001) == "BELIRSIZ"
    assert P.kaynak_hukmu(-e, -0.1) == "27B_GENIS_DAHA_IYI" and P.kaynak_hukmu(-0.01, 0.0) == "27B_GENIS_DAHA_IYI"


def test_kapi_13a():
    """Kilitlenen: KAPI-13a — boş liste geçmez; ortalama tam eşikte geçer; biraz altı geçmez; ortalama tohumlar üzerinden."""
    assert P.kapi_13a([]) is False
    assert P.kapi_13a([P.P13_KAPI_A]) is True
    assert P.kapi_13a([0.00199]) is False
    assert P.kapi_13a([0.001, 0.003]) is True and P.kapi_13a([0.0, 0.003]) is False


@pytest.fixture
def kiyas_kurulum(tmp_path):
    """Küçük paket veri + ek test + iki sahte kol dizini (epok 3)."""
    veri = tmp_path / "veri.npz"
    names = _paket_npz(veri, n=300, f=4, seed=7)
    rng = np.random.default_rng(8)
    n = 60
    y = (rng.random(n) < 0.5).astype(float)
    ek = tmp_path / "ek.npz"
    np.savez(ek, X=rng.normal(3.0, 2.0, (n, 4)), y=y, names=np.array(names))
    a, b = tmp_path / "A", tmp_path / "B"
    a.mkdir()
    b.mkdir()
    pa = np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.1, n), 0.01, 0.99).astype(np.float32)
    pb = rng.random(n).astype(np.float32)
    np.save(a / "p_ek_epok03.npy", pa)
    np.save(b / "p_ek_epok03.npy", pb)
    np.save(a / "p_ek_kal_epok03.npy", np.clip(pa * 0.9 + 0.05, 0, 1).astype(np.float32))
    return {"veri": str(veri), "ek": str(ek), "a": a, "b": b, "y": y, "pa": pa.astype(float), "pb": pb.astype(float)}


def test_kiyas_kol_auc_bss_kalibre_ve_cift(kiyas_kurulum):
    """Kilitlenen: `kiyas` kol AUC'si `auc_sirali` ile aynı; BSS'nin sabit tahmini EĞİTİM taban oranı (ilk %72'lik dilim,
    `veri_yukle(dogrulama=0.1)["ytr"].mean()`); `kalibre_bss` yalnız kalibre dosyası olan kolda; çift anahtarı `A-B`."""
    k = kiyas_kurulum
    r = P.kiyas({"A": str(k["a"]), "B": str(k["b"])}, k["ek"], k["veri"], 3, [("A", "B")], tekrar=50, lr_kolu=False)
    taban = float(C.veri_yukle(k["veri"], dogrulama=0.1)["ytr"].mean())
    assert len(C.veri_yukle(k["veri"], dogrulama=0.1)["ytr"]) == 216          # 240 · 0,9
    assert r["taban_egitim"] == taban and r["n"] == 60 and r["epok"] == 3
    y = k["y"]
    sabit = float(np.mean((y - taban) ** 2))
    assert r["brier_sabit"] == pytest.approx(sabit)
    assert r["kollar"]["A"]["auc"] == pytest.approx(P.auc_sirali(y, k["pa"]))
    assert r["kollar"]["B"]["auc"] == pytest.approx(P.auc_sirali(y, k["pb"]))
    assert r["kollar"]["A"]["bss"] == pytest.approx(1.0 - float(np.mean((k["pa"] - y) ** 2)) / sabit)
    assert "kalibre_bss" in r["kollar"]["A"] and "kalibre_bss" not in r["kollar"]["B"]
    assert "LR" not in r["kollar"]
    assert set(r["ciftler"]) == {"A-B"} and r["ciftler"]["A-B"]["fark"] == pytest.approx(
        r["kollar"]["A"]["auc"] - r["kollar"]["B"]["auc"])


def test_kiyas_lr_kolu_ve_satir_uyusmazligi(kiyas_kurulum, tmp_path):
    """Kilitlenen: `lr_kolu=True` ile "LR" kolu eklenir (sklearn kuruluysa) ve çifte girebilir; kol satır sayısı testle
    uyuşmazsa `ValueError`."""
    pytest.importorskip("sklearn")
    k = kiyas_kurulum
    r = P.kiyas({"A": str(k["a"])}, k["ek"], k["veri"], 3, [("A", "LR")], tekrar=30, lr_kolu=True)
    assert "LR" in r["kollar"] and 0.0 <= r["kollar"]["LR"]["auc"] <= 1.0 and "A-LR" in r["ciftler"]
    kisa = tmp_path / "K"
    kisa.mkdir()
    np.save(kisa / "p_ek_epok03.npy", k["pa"][:-1].astype(np.float32))
    with pytest.raises(ValueError):
        P.kiyas({"K": str(kisa)}, k["ek"], k["veri"], 3, [], lr_kolu=False)


def test_main_kiyas_cikti_json(kiyas_kurulum, tmp_path):
    """Kilitlenen: `main(["--asama","kiyas",...])` tmp dizinleriyle çalışır, 0 döner ve `--cikti` dosyasına geçerli JSON
    yazar (kol, çift ve epok alanları)."""
    k = kiyas_kurulum
    cikti = tmp_path / "kiyas.json"
    rc = P.main(["--asama", "kiyas", "--kollar", f"A={k['a']},B={k['b']}", "--ciftler", "A-B", "--ek-test", k["ek"],
                 "--veri", k["veri"], "--epok", "3", "--tekrar", "30", "--cikti", str(cikti)])
    assert rc == 0
    j = json.loads(cikti.read_text(encoding="utf-8"))
    assert j["epok"] == 3 and {"A", "B"} <= set(j["kollar"]) and "A-B" in j["ciftler"]
