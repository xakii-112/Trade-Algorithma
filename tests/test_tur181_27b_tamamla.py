"""Tur-181 — 27B'nin mevcut ağırlıklarının üstüne ek düşük ranklı katman + başka dizindeki kayıttan başlama: kilit testleri.

`research/tur117_tohumlu.py` (`ek_katman_ekle`, `ek_topla`, `ek_tohumu`, `model_ek_katman`), `research/tur117_colab.py`
(`--baslangic-kayit`, `--ek-rank`, `--ek-test-2`, KAPI-0, `yukle(izinli_eksik=)`) ve `research/tur181_27b_tamamla.py`
(hüküm dalları, bütçe). Hepsi küçük tohumlu TERA ile (d=64, 4 blok, 32 uzman) CPU'da, sabit tohumla koşar — model buna
GEÇMEDİ, bu yalnız altyapı kilidi (27B koşusu Colab A100'de).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from nihai.ai import neural

pytestmark = pytest.mark.skipif(not neural.TORCH_AVAILABLE, reason="torch yok")
torch = neural.torch

from research import tur117_colab as C  # noqa: E402
from research import tur117_tohumlu as H  # noqa: E402
from research import tur181_27b_tamamla as T  # noqa: E402

CPU = torch.device("cpu")
NAMES = [f"f{i}" for i in range(6)]
N_EK = 120


def _model(tohum: int = 3):
    m = C.model_kur("tera_mini_tohum", NAMES, tohum, CPU)
    g = torch.Generator().manual_seed(tohum)
    with torch.no_grad():                                   # eğitilmiş bir kaydı taklit et: V ≠ 0
        for b in m.blocks:
            for v in b.lora_v.values():
                v.copy_(torch.randn(v.shape, generator=g) * 0.02)
    return m


def _x(n: int = 12, tohum: int = 0):
    return torch.randn(n, len(NAMES), generator=torch.Generator().manual_seed(tohum))


# =========================================================================== 1. çekirdek: ek katman
def test_ek_katman_eklenince_cikti_BIT_DENK():
    """Kilitlenen: V₂ = 0 iken ek katman eklemek modelin çıktısını HİÇ değiştirmez (torch.equal, tolerans yok) — "mevcut
    ağırlığın üstüne yazma" mevcut ağırlığı bozmadan başlar."""
    m = _model()
    m.eval()
    x = _x()
    with torch.no_grad():
        once = {k: v.clone() for k, v in m(x).items() if torch.is_tensor(v)}
    H.model_ek_katman(m, 3, 1)
    with torch.no_grad():
        sonra = m(x)
    for k, v in once.items():
        assert torch.equal(v, sonra[k]), k


def test_eklenmemis_modelin_state_dict_anahtarlari_degismedi():
    """Kilitlenen: ek katman eklenmemiş tohumlu modelde `ek_v` anahtarı YOK (eski kayıtlar — TD19 dahil — aynı anahtarlarla
    yüklenir); eklenince yeni anahtarlar TAM OLARAK `model_ek_katman`ın döndürdükleridir ve hepsi sıfırdır."""
    m = _model()
    once = set(m.state_dict())
    assert not any(".ek_v." in k for k in once)
    yeni = H.model_ek_katman(m, 2, 5)
    sd = m.state_dict()
    assert set(sd) - once == set(yeni)
    assert len(yeni) == sum(len(b.buyuk) for b in m.blocks)
    assert all(float(sd[k].abs().sum()) == 0.0 for k in yeni)
    assert not any(k.startswith("blocks.0.eu0__") for k in sd)          # U₂ kayda girmez (persistent=False)


def test_agirlik_acik_formulle_ayni():
    """Kilitlenen: V₂ ≠ 0 iken bloğun büyük matrisi W0 + U·V + U₂·V₂ (açıkça yazılan) ile 1e-6 içinde aynı."""
    m = _model()
    H.model_ek_katman(m, 3, 1)
    b = m.blocks[1]
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for v in b.ek_v[0].values():
            v.copy_(torch.randn(v.shape, generator=g) * 0.05)
    taban = b._taban(CPU)
    for ad, p in taban.named_parameters():
        k = H._anahtar(ad)
        if k not in b.lora_v:
            continue
        acik = p.detach() + getattr(b, "lu__" + k) @ b.lora_v[k] + getattr(b, "eu0__" + k) @ b.ek_v[0][k]
        assert torch.allclose(b.agirlik(ad, p.detach()), acik, atol=1e-6, rtol=0), ad


def test_ek_topla_2b_3b_ve_sifir_v():
    """Kilitlenen: `ek_topla` 2-B (addmm) ve 3-B (baddbmm) için w + U·V; V = 0 iken sonuç w ile BİT-DENK."""
    g = torch.Generator().manual_seed(1)
    for sekil_w, sekil_u, sekil_v in (((5, 7), (5, 3), (3, 7)), ((4, 5, 7), (4, 5, 3), (4, 3, 7))):
        w, u, v = (torch.randn(s, generator=g) for s in (sekil_w, sekil_u, sekil_v))
        assert torch.allclose(H.ek_topla(w, u, v), w + u @ v, atol=1e-6, rtol=0)
        assert torch.equal(H.ek_topla(w, u, torch.zeros_like(v)), w)


def test_ek_tohumu_ayrik_ve_belirlenimci():
    """Kilitlenen: ek üretecin tohumu ilk katmanınkiyle (blok ^ 0x5EED) çakışmaz, tuza göre değişir; aynı (blok, tuz) iki
    kurulumda AYNI U₂'yi verir (kayda girmeyen U₂ her makinede yeniden üretilebilir)."""
    assert H.ek_tohumu(123, 1) != (123 ^ 0x5EED)
    assert H.ek_tohumu(123, 1) != H.ek_tohumu(123, 2)
    a, b = _model(), _model()
    H.model_ek_katman(a, 3, 1)
    H.model_ek_katman(b, 3, 1)
    k = H._anahtar(a.blocks[0].buyuk[0])
    assert torch.equal(getattr(a.blocks[0], "eu0__" + k), getattr(b.blocks[0], "eu0__" + k))
    c = _model()
    H.model_ek_katman(c, 3, 2)
    assert not torch.equal(getattr(a.blocks[0], "eu0__" + k), getattr(c.blocks[0], "eu0__" + k))


def test_ek_katman_gradyan_akiyor():
    """Kilitlenen: V₂ = 0 başlasa da her ek parametreye sıfır olmayan gradyan akar (Uᵀ·∂L/∂W) → "eksik" yönler öğrenilebilir."""
    m = _model()
    yeni = H.model_ek_katman(m, 3, 1)
    m.train()
    m(_x())["direction"].sum().backward()
    for k in yeni:
        gr = m.get_parameter(k).grad
        assert gr is not None and float(gr.abs().sum()) > 0, k


def test_ek_katman_gecersiz_girdiler():
    """Kilitlenen: rank/tuz ≤ 0, aynı tuzun ikinci kez eklenmesi ve tohumlu olmayan model REDDEDİLİR."""
    m = _model()
    with pytest.raises(ValueError):
        H.model_ek_katman(m, 0, 1)
    with pytest.raises(ValueError):
        H.model_ek_katman(m, 2, 0)
    H.model_ek_katman(m, 2, 1)
    with pytest.raises(ValueError):
        H.model_ek_katman(m, 2, 1)
    yogun = C.model_kur("tera_mini", NAMES, 3, CPU)
    with pytest.raises(ValueError):
        H.model_ek_katman(yogun, 2, 1)


# =========================================================================== 2. döngü: kayıttan başlama
def _args(d: Path, ek: Path, *e: str):
    return C.ayristirici().parse_args(
        ["--asama", "kosu", "--yapi", "tera_mini_tohum", "--veri", "sentetik", "--n-satir", "360", "--bs", "64",
         "--aygit", "cpu", "--yerlesim", "standart", "--lr", "1e-3", "--lr-vektor", "1e-3", "--deterministik", "1",
         "--gunluk", "1000", "--kayit-dk", "9999", "--dogrulama-orani", "0.1", "--ek-test", str(ek),
         "--kayit-dizini", str(d), *e])


@pytest.fixture(scope="module")
def kaynak(tmp_path_factory):
    kok = tmp_path_factory.mktemp("t181")
    names = C.veri_yukle("sentetik", 360)["names"]
    rng = np.random.default_rng(11)
    for ad in ("ek", "ek2"):
        np.savez(kok / f"{ad}.npz", X=rng.normal(size=(N_EK, len(names))), y=(rng.random(N_EK) < 0.5).astype(float),
                 names=np.array(names))
    C.kosu(_args(kok / "kaynak", kok / "ek.npz", "--epok", "1"))
    return {"kok": kok, "src": C.son_kayit(kok / "kaynak"), "ek": kok / "ek.npz", "ek2": kok / "ek2.npz",
            "ref": kok / "kaynak" / "p_ek_epok01.npy"}


@pytest.fixture(scope="module")
def td(kaynak):
    d = kaynak["kok"] / "td"
    r = C.kosu(_args(d, kaynak["ek"], "--epok", "2", "--baslangic-kayit", str(kaynak["src"]), "--ek-rank", "3",
                     "--ek-test-2", str(kaynak["ek2"]), "--kapi0-ref", str(kaynak["ref"])))
    return {"dizin": d, "r": r}


def test_kaynaktan_baslayan_kosu_dosyalar_kimlik_sayac(td, kaynak):
    """Kilitlenen: kayıttan + ek katmanla başlayan koşu epok/adım sayacını DEVRALIR (epok 1 → 2), başlangıç ve epok sonu
    olasılıklarını iki ek test için yazar, kimlikte ek rank/tuz/kaynak taşır, KAPI-0 geçer ve kaydı ek parametreleri içerir."""
    d = td["dizin"]
    for ad in ("p_ek_baslangic", "p_ek_kal_baslangic", "p_ek2_baslangic", "p_ek2_kal_baslangic", "p_ek_epok02",
               "p_ek_kal_epok02", "p_ek2_epok02", "p_ek2_kal_epok02", "p_te_epok02"):
        assert (d / f"{ad}.npy").exists(), ad
    assert not (d / "p_ek_epok01.npy").exists()            # epok 1 kaynağındı, yeniden koşulmadı
    meta = json.loads((C.son_kayit(d) / "meta.json").read_text(encoding="utf-8"))
    assert meta["kimlik"]["ek_rank"] == 3 and meta["kimlik"]["ek_tuz"] == 1
    assert meta["kimlik"]["kaynak_kayit"].startswith(kaynak["src"].name + "@")
    du = meta["durum"]
    src_adim = json.loads((kaynak["src"] / "meta.json").read_text(encoding="utf-8"))["durum"]["adim"]
    assert du["epok"] == 2 and du["kaynak"]["adim"] == src_adim and du["adim"] > src_adim
    assert [g["epok"] for g in du["gecmis"]] == [1, 2]
    assert du["kaynak_baslangic"]["kapi0"]["gecti"] is True
    assert "ek_test_2" in du["gecmis"][-1] and du["gecmis"][-1]["ek_test_2"]["n"] == N_EK
    import torch as _t
    parca = _t.load(C.son_kayit(d) / "parca_0000.pt", weights_only=True)
    assert any(".ek_v.0." in k for k in parca)


def test_baslangic_tahmini_kaynagin_kendisi(td, kaynak):
    """Kilitlenen: kayıttan kurulan model (V₂ = 0) kaynağın ek test olasılıklarını yeniden üretir (float32 kaydı içinde) —
    E gibi kaynağın hiç ölçülmediği testte TD19e2 tabanı bedavaya gelir."""
    p0 = np.load(td["dizin"] / "p_ek_baslangic.npy").astype(float)
    assert np.max(np.abs(p0 - np.load(kaynak["ref"]).astype(float))) < 1e-6


def test_kontrol_kolu_kaynagi_yerinde_surdurmekle_BIT_DENK(kaynak):
    """Kilitlenen: ek katmansız (K20 türü) kol, kaynağı KENDİ dizininde sürdürmekle aynı epoğu BİT-DENK üretir → ağırlıklar,
    optimizatör durumu, RNG ve sayaç EKSİKSİZ devralınıyor (deterministik CPU)."""
    kok = kaynak["kok"]
    kopya = kok / "kaynak_kopya"
    shutil.copytree(kok / "kaynak", kopya)
    C.kosu(_args(kopya, kaynak["ek"], "--epok", "2"))
    C.kosu(_args(kok / "k", kaynak["ek"], "--epok", "2", "--baslangic-kayit", str(kaynak["src"])))
    assert np.array_equal(np.load(kopya / "p_ek_epok02.npy"), np.load(kok / "k" / "p_ek_epok02.npy"))
    assert np.array_equal(np.load(kopya / "p_te_epok02.npy"), np.load(kok / "k" / "p_te_epok02.npy"))


def test_ek_katmanli_kol_kesintili_kesintisizle_BIT_DENK(kaynak):
    """Kilitlenen: ek katmanlı kol yarıda kesilip AYNI komutla sürdürülünce (son kayıttan, ek katman yeniden kurulup) kesintisiz
    koşuyla bit-denk biter — Colab makinesi koparsa Drive kaydından devam doğru."""
    kok = kaynak["kok"]
    ortak = ("--epok", "2", "--baslangic-kayit", str(kaynak["src"]), "--ek-rank", "3")
    C.kosu(_args(kok / "tam", kaynak["ek"], *ortak))
    C.kosu(_args(kok / "kesik", kaynak["ek"], *ortak, "--adim-siniri", "2"))
    assert not (kok / "kesik" / "p_ek_epok02.npy").exists()
    C.kosu(_args(kok / "kesik", kaynak["ek"], *ortak))
    assert np.array_equal(np.load(kok / "tam" / "p_ek_epok02.npy"), np.load(kok / "kesik" / "p_ek_epok02.npy"))


def test_kapi0_gecmezse_egitim_yok_kayit_yok(kaynak):
    """Kilitlenen: KAPI-0 referansı kaynakla uyuşmazsa (başka GPU tabanı/kod kayması taklidi) koşu eğitimden ÖNCE durur,
    kayıt yazılmaz, `kapi0.json` gerekçeyi taşır."""
    kok = kaynak["kok"]
    bozuk = kok / "bozuk_ref.npy"
    np.save(bozuk, np.clip(np.load(kaynak["ref"]) + 0.01, 0, 1).astype(np.float32))
    d = kok / "k0"
    with pytest.raises(SystemExit, match="KAPI-0 GEÇMEDİ"):
        C.kosu(_args(d, kaynak["ek"], "--epok", "2", "--baslangic-kayit", str(kaynak["src"]), "--ek-rank", "3",
                     "--kapi0-ref", str(bozuk)))
    assert C.son_kayit(d) is None
    assert json.loads((d / "kapi0.json").read_text(encoding="utf-8"))["gecti"] is False


def test_kaynak_baska_tarifse_reddedilir(kaynak):
    """Kilitlenen: kaynak kayıt farklı bir tarifinse (burada lr) "devam" reddedilir — ölçülen şey sessizce değişmesin."""
    with pytest.raises(SystemExit, match="KAYNAK KİMLİĞİ UYUŞMAZ"):
        C.kosu(_args(kaynak["kok"] / "kx", kaynak["ek"], "--epok", "2", "--baslangic-kayit", str(kaynak["src"]),
                     "--lr", "2e-3"))


def test_taban_parmak_izi_farkliysa_reddedilir(kaynak):
    """Kilitlenen: kaynağın taban parmak izi bu makinenin tabanıyla uyuşmazsa (BULGU-120-4: başka GPU modeli) koşu durur."""
    kok = kaynak["kok"]
    sahte = kok / "sahte_kaynak" / kaynak["src"].name
    shutil.copytree(kaynak["src"], sahte)
    meta = json.loads((sahte / "meta.json").read_text(encoding="utf-8"))
    meta["kimlik"]["taban_parmak_izi"] = float(meta["kimlik"]["taban_parmak_izi"]) + 1.0
    (sahte / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(SystemExit, match="TABAN FARKLI"):
        C.kosu(_args(kok / "kt", kaynak["ek"], "--epok", "2", "--baslangic-kayit", str(sahte)))


def test_zincirleme_ek_katman_reddedilir(td, kaynak):
    """Kilitlenen: kaynak zaten ek katman taşıyorsa (TD20'den TD21) desteklenmeyen zincir açıkça reddedilir."""
    with pytest.raises(SystemExit, match="zincirleme"):
        C.kosu(_args(kaynak["kok"] / "kz", kaynak["ek"], "--epok", "3", "--baslangic-kayit",
                     str(C.son_kayit(td["dizin"])), "--ek-rank", "2", "--ek-tuz", "2"))


def test_ek_rank_tohumsuz_yapida_reddedilir(kaynak):
    """Kilitlenen: `--ek-rank` yalnız Tur-117b tohumlu yapılarda; başka yapıda koşu kurulmadan durur."""
    a = _args(kaynak["kok"] / "ky", kaynak["ek"], "--epok", "1", "--ek-rank", "2")
    a.yapi = "tera_mini"
    with pytest.raises(ValueError, match="tohumlu"):
        C.kosu(a)


def test_yukle_izinli_eksik_disindaki_eksik_hata(kaynak):
    """Kilitlenen: `yukle(izinli_eksik=)` yalnız verilen anahtarların eksikliğini affeder; başka eksik anahtar hata."""
    m = C.model_kur("tera_mini_tohum", C.veri_yukle("sentetik", 360)["names"], 42, CPU)
    yeni = set(H.model_ek_katman(m, 2, 1))
    with pytest.raises(RuntimeError, match="kayıt eksik"):
        C.yukle(kaynak["src"], m, None)
    C.yukle(kaynak["src"], m, None, izinli_eksik=yeni)
    with pytest.raises(RuntimeError, match="kayıt eksik"):
        C.yukle(kaynak["src"], m, None, izinli_eksik=set(sorted(yeni)[:-1]))


def test_kapi0_fonksiyonu():
    """Kilitlenen (BULGU-181-2): KAPI-0 kimliği satırların GENELİNDEN sınar — birkaç uç satır (GPU'nun belirlenimsiz
    toplaması; A100-80GB'de TD19'da 23/20.000 satır > 1e-4) geçirir; bütün satırlarda küçük kayma (ortalama > 1e-5),
    %99'luk eşiği aşan yaygın fark, düşük korelasyon (yanlış taban) ve şekil uyuşmazlığı geçirmez."""
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20_000)
    assert C.kapi0(p, p + rng.normal(0, 1e-7, len(p)), 1e-4)["gecti"] is True
    uc = p.copy()
    uc[rng.choice(len(p), 23, replace=False)] += 6e-4             # TD20'nin A100-80GB tablosu
    k = C.kapi0(uc, p, 1e-4)
    assert k["gecti"] is True and k["tol_ustu_satir"] == 23 and k["en_buyuk_fark"] > 1e-4
    assert C.kapi0(p + 2e-5, p, 1e-4)["gecti"] is False           # ortalama kayma
    yaygin = p.copy()
    yaygin[: len(p) // 20] += 2e-4                                 # %5 satırda 2e-4 → %99'luk eşik aşılır
    assert C.kapi0(yaygin, p, 1e-4)["gecti"] is False
    assert C.kapi0(rng.uniform(0.05, 0.95, len(p)), p, 1e-4)["gecti"] is False   # yanlış taban
    assert C.kapi0(p, p[:-1], 1e-4)["gecti"] is False


# =========================================================================== 3. Colab paketi
def test_paket_temiz_dizinde_kendi_basina_kosar(tmp_path):
    """Kilitlenen (BULGU-181-1): Colab paketi temiz bir dizine açılıp YALNIZ oradan içe aktarılınca kayıttan başlayan ek
    katmanlı küçük koşu (değerlendirme dahil) biter ve yüklenen her `nihai.*`/`research.*` modülü paketin içindendir —
    `neural.evaluation_metrics`in `nihai.ai.learning` bağımlılığı listeden düşerse burada kırmızı."""
    import subprocess
    import sys
    import zipfile

    zip_yol = tmp_path / "paket.zip"
    with zipfile.ZipFile(zip_yol, "w") as z:
        for f in C.PAKET_DOSYALARI:
            z.write(C.REPO / f, f)
    kok = tmp_path / "acik"
    with zipfile.ZipFile(zip_yol) as z:
        z.extractall(kok)
    betik = f"""
import sys, json
sys.path.insert(0, {str(kok)!r})
import numpy as np
from research import tur117_colab as C
from pathlib import Path
k = Path({str(tmp_path)!r})
names = C.veri_yukle("sentetik", 300)["names"]
rng = np.random.default_rng(1)
np.savez(k / "ek.npz", X=rng.normal(size=(60, len(names))), y=(rng.random(60) < 0.5).astype(float), names=np.array(names))
def a(d, *e):
    return C.ayristirici().parse_args(["--asama", "kosu", "--yapi", "tera_mini_tohum", "--veri", "sentetik", "--n-satir",
        "300", "--bs", "64", "--aygit", "cpu", "--yerlesim", "standart", "--lr", "1e-3", "--deterministik", "1",
        "--gunluk", "1000", "--kayit-dk", "9999", "--dogrulama-orani", "0.1", "--ek-test", str(k / "ek.npz"),
        "--kayit-dizini", str(d), *e])
C.kosu(a(k / "src", "--epok", "1"))
C.kosu(a(k / "td", "--epok", "2", "--baslangic-kayit", str(C.son_kayit(k / "src")), "--ek-rank", "2",
         "--kapi0-ref", str(k / "src" / "p_ek_epok01.npy")))
kok = Path({str(kok)!r}).resolve()
dis = sorted(m for m, mod in list(sys.modules.items()) if m.split(".")[0] in ("nihai", "research")
             and getattr(mod, "__file__", None) and kok not in Path(mod.__file__).resolve().parents)
print("PAKET_DISI", json.dumps(dis))
"""
    r = subprocess.run([sys.executable, "-I", "-c", betik], cwd=kok, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=600,
                       env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, r.stderr[-3000:]
    satir = [s for s in r.stdout.splitlines() if s.startswith("PAKET_DISI")][-1]
    assert json.loads(satir.split(" ", 1)[1]) == []
    assert (tmp_path / "td" / "p_ek_epok02.npy").exists()


# =========================================================================== 4. hüküm ve bütçe
def test_hukum_dallari():
    """Kilitlenen: ön-kayıtlı dallar (eşik 0,003): DAHA_IYI · BELIRSIZ · ESIT · GERIDE · OLCULEMEDI; katkı adları; güncel model."""
    assert T.hukum_dali(0.004, 0.001) == "DAHA_IYI"
    assert T.hukum_dali(0.004, -0.001) == "BELIRSIZ"
    assert T.hukum_dali(0.002, -0.01) == "ESIT"
    assert T.hukum_dali(-0.003, -0.01) == "GERIDE"
    assert T.hukum_dali(float("nan"), 0.0) == "OLCULEMEDI"
    assert T.katki_dali("DAHA_IYI") == "KATKI_VAR" and T.katki_dali("ESIT") == "KATKI_YOK"
    assert T.katki_dali("GERIDE") == "ZARAR" and T.katki_dali("BELIRSIZ") == "BELIRSIZ"
    assert T.guncel_model("DAHA_IYI", 0.01) == "TD20"
    assert T.guncel_model("ESIT", 0.0) == "TD20" and T.guncel_model("ESIT", -0.0005) == "TD19"
    assert T.guncel_model("GERIDE", -0.01) == "TD19" and T.guncel_model("BELIRSIZ", 0.004) == "TD19"


def test_hukum_eksik_kol_olculemedi_ve_tam_kiyas():
    """Kilitlenen: K20 yoksa KURAL-T181E OLCULEMEDI (eksik kol başka kıyasla doldurulmaz); tam kıyasta kurallar çiftlerden kurulur."""
    rng = np.random.default_rng(0)
    y = (rng.random(800) < 0.4).astype(float)
    iyi = np.clip(0.4 + 0.3 * (y - 0.4) + rng.normal(0, 0.1, 800), 0.01, 0.99)
    kotu = np.clip(0.4 + rng.normal(0, 0.1, 800), 0.01, 0.99)
    k = T.kume_kiyasi(y, {"TD20": iyi, "TD19e2": kotu}, [T.T181_CIFT, T.T181E_CIFT], 0.4, tekrar=200)
    h = T.hukum(k, None)
    assert h["kural_t181"]["hukum"] == "DAHA_IYI" and h["guncel_model"] == "TD20"
    assert h["kural_t181e"]["hukum"] == "OLCULEMEDI" and h["kural_t181t"]["hukum"] == "OLCULEMEDI"
    k2 = T.kume_kiyasi(y, {"TD20": iyi, "TD19e2": kotu, "K20": iyi}, [T.T181_CIFT, T.T181E_CIFT], 0.4, tekrar=200)
    h2 = T.hukum(k2, k2)
    assert h2["kural_t181e"]["hukum"] == "KATKI_YOK" and h2["kural_t181t"]["hukum"] == "TEKRARLANDI"
    with pytest.raises(ValueError):
        T.kume_kiyasi(y, {"TD20": iyi[:-1]}, [], 0.4)


def test_td20b_aday_kurali():
    """Kilitlenen (KURAL-T181B): TD20b aday TD20'nin yerine YALNIZ D'de DAHA_IYI VE E'de fark > 0 ise geçer; o zaman
    KURAL-T181 `TD20b-TD19e2` çiftinden kurulur. D'de DAHA_IYI ama E'de negatifse aday TD20 kalır; TD20b yoksa OLCULEMEDI."""
    def c(f, a, u):
        return {"fark": f, "alt": a, "ust": u}
    d = {"ciftler": {T.T181_CIFT: c(0.004, 0.001, 0.007), T.T181B_CIFT: c(0.005, 0.002, 0.008),
                     T.T181B_ANA: c(0.009, 0.006, 0.012)}}
    e_pos = {"ciftler": {T.T181_CIFT: c(0.003, 0.0005, 0.006), T.T181B_CIFT: c(0.001, -0.001, 0.003),
                         T.T181B_ANA: c(0.004, 0.001, 0.007)}}
    h = T.hukum(d, e_pos)
    assert h["aday"] == "TD20b" and h["kural_t181"]["cift"] == T.T181B_ANA and h["guncel_model"] == "TD20b"
    assert h["kural_t181t"]["cift"] == T.T181B_ANA
    e_neg = {"ciftler": {**e_pos["ciftler"], T.T181B_CIFT: c(-0.001, -0.003, 0.001)}}
    h2 = T.hukum(d, e_neg)
    assert h2["aday"] == "TD20" and h2["kural_t181"]["cift"] == T.T181_CIFT and h2["guncel_model"] == "TD20"
    d_yok = {"ciftler": {T.T181_CIFT: c(0.004, 0.001, 0.007)}}
    h3 = T.hukum(d_yok, None)
    assert h3["kural_t181b"]["hukum"] == "OLCULEMEDI" and h3["aday"] == "TD20"
    d_geride = {"ciftler": {T.T181_CIFT: c(-0.004, -0.007, -0.001)}}
    assert T.hukum(d_geride, None)["guncel_model"] == "TD19"


def test_karne_ozet_ve_kurallar(tmp_path):
    """Kilitlenen: karne kıyastaki kural hükümlerini ve kol AUC'lerini AYNEN taşır (yeniden hesaplamaz), ham olasılık
    taşımaz, geçerli JSON'dur; dört kuralın dördü de yazılır (koşulmayan OLCULEMEDI)."""
    rng = np.random.default_rng(1)
    y = (rng.random(600) < 0.4).astype(float)
    iyi = np.clip(0.4 + 0.3 * (y - 0.4) + rng.normal(0, 0.1, 600), 0.01, 0.99)
    kotu = np.clip(0.4 + rng.normal(0, 0.1, 600), 0.01, 0.99)
    k = T.kume_kiyasi(y, {"TD20": iyi, "TD19e2": kotu}, [T.T181_CIFT, T.T181E_CIFT], 0.4, tekrar=100)
    kiyas = {"D": k, "E": k, "hukum": T.hukum(k, k), "denetim": {"x": 1.0}, "md5": {"TD20_D": "ab"}}
    yol = tmp_path / "karne.json"
    karne = T.karne_yaz(kiyas, yol)
    oku = json.loads(yol.read_text(encoding="utf-8"))
    assert oku == json.loads(json.dumps(karne, default=float))
    assert oku["kurallar"]["kural_t181"] == kiyas["hukum"]["kural_t181"]["hukum"] == "DAHA_IYI"
    assert oku["kurallar"]["kural_t181e"] == "OLCULEMEDI" and oku["kurallar"]["kural_t181b"] == "OLCULEMEDI"
    assert oku["D"]["kollar"]["TD20"]["auc"] == round(k["kollar"]["TD20"]["auc"], 6)
    assert oku["guncel_model"] == "TD20" and oku["md5"] == {"TD20_D": "ab"}
    assert "p" not in json.dumps(oku["D"]["kollar"])


def test_butce_plani_esikleri():
    """Kilitlenen: ön-kayıtlı bütçe kuralı — ≥ 40 PARALEL · 20–40 ONCE_TD20 · < 20 KOSU_YOK; geçersiz girdi reddedilir."""
    assert T.butce_plani(40.0)["karar"] == "PARALEL"
    assert T.butce_plani(39.9)["karar"] == "ONCE_TD20"
    assert T.butce_plani(20.0)["karar"] == "ONCE_TD20"
    assert T.butce_plani(19.9)["karar"] == "KOSU_YOK"
    with pytest.raises(ValueError):
        T.butce_plani(float("nan"))


def test_ek_sayim_27b():
    """Kilitlenen: 27B'de rank 4 → 16: eğitilen 189.740.170 → 496.448.650 (ek 306.708.480), toplam 27.199.485.066 (meta sayım)."""
    s = T.ek_sayim()
    assert s["toplam"] == 27_199_485_066
    assert s["egitilen_once"] == 189_740_170 and s["egitilen_sonra"] == 496_448_650
    assert s["ek_param"] == 306_708_480
