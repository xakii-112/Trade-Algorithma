"""Tur-117 — TERA'yı ücretsiz Colab'da 10-12 saatlik döngülerle eğitmek: fizibilite planı + devam ettirilebilir döngü.

Üç soru: (1) PLAN dürüst mü (tam TERA hiçbir Colab GPU'suna doğrulanmış reçeteyle sığmıyor; ücretsiz T4'te en büyük
`mega`; sayım neural ile aynı), (2) DEVAM BİT-DENK mi (K2: k adım → kayıt → YENİ model/optimizatörle devam =
kesintisiz koşu; adım sınırıyla da süre bütçesiyle de, iki yerleşimde), (3) Colab'a GİDEN şey çalışıyor mu (paket
yalıtılmış süreçte içe aktarılıyor, defterdeki her bayrak argparse'ta, defter dosyası üreticiyle aynı).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from nihai.ai import neural

TORCH = pytest.mark.skipif(not neural.TORCH_AVAILABLE, reason="torch yok")
torch = neural.torch
REPO = Path(__file__).resolve().parents[1]

pytestmark = TORCH

from research import tur117_colab as T  # noqa: E402


@pytest.fixture(autouse=True)
def _cikti_karalamaya(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "OUT", tmp_path / "out")


@pytest.fixture(scope="module")
def plan_karne(tmp_path_factory):
    eski = T.OUT
    T.OUT = tmp_path_factory.mktemp("plan")
    try:
        return T.plan()
    finally:
        T.OUT = eski


# --------------------------------------------------------------------------- (1) plan
def test_k1_tam_tera_hicbir_colab_gpusuna_sigmaz(plan_karne):
    assert plan_karne["K1_hukum"] == "TAM_TERA_SIGMAZ"
    assert plan_karne["K1_ucretsiz_hukum"] == "TAM_TERA_SIGMAZ"
    t = plan_karne["tam_tera"]
    # doğrulanmış yerleşim en büyük Colab bütçesinin (G4) bile çok üstünde; yalnız bf16 ağırlıklar T4'ün 3 katı+
    assert t["yerlesim_gb"]["dogrulanmis_geri_yayilim"] > 1.5 * t["en_buyuk_colab_butce_gb"]
    assert t["yerlesim_gb"]["yalniz_bf16_agirlik_cikarim"] > 3 * t["t4_butce_gb"]
    # kayıt (devam için diske yazılan durum) ücretsiz Drive'ın 10 katından büyük
    assert t["kayit_gb"] > 10 * T.UCRETSIZ_DRIVE_GB


def test_ucretsiz_t4te_en_buyuk_yapilar(plan_karne):
    t4 = plan_karne["gpu"]["T4"]
    assert t4["amp"] is False                      # T4'te bf16 tensör çekirdeği yok
    assert t4["geri_yayilim"]["yapi"] == "mega"
    assert t4["geri_yayilim"]["bellek_gb"] <= t4["butce_gb"]
    # gradyan kırpmalı (standart) yerleşim ve 15 GB Drive'da iki kayıt → yalnız ~1 milyarlık TERA şekilli üye
    assert t4["standart"]["yapi"] == "tera_d1024_e32"
    assert t4["drive_15gb_iki_kayit"]["geri_yayilim"]["kayit_gb"] <= T.UCRETSIZ_DRIVE_GB / 2


def test_buyuk_gpu_daha_buyuk_ya_da_esit_yapi(plan_karne):
    g = sorted(plan_karne["gpu"].values(), key=lambda v: v["butce_gb"])
    for yer in T.YERLESIMLER:
        n = [(v[yer] or {}).get("toplam", 0) for v in g]
        assert n == sorted(n)


def test_sayim_neural_ile_ayni():
    s = T.sayim("tera_e256", 25)
    assert s["toplam"] == neural.theoretical_param_count("quant_transformer_tera", 25)
    # aktif = toplam − uzmanların seçilmeyen payı; neural'ın ölçtüğü aktif sayıyla aynı mertebe (±%2)
    akt = neural.active_param_count("quant_transformer_tera", 25)
    assert akt is not None and abs(s["aktif"] / akt - 1.0) < 0.02


def test_bellek_yerlesimleri_ve_bilinmeyen_yerlesim():
    s = T.sayim("tera_mini", 8)
    g, st = T.bellek(s, "geri_yayilim"), T.bellek(s, "standart")
    assert st["toplam"] >= g["toplam"]            # standart tam gradyan tamponu tutar
    assert g["kayit"] == st["kayit"]
    with pytest.raises(ValueError):
        T.bellek(s, "rastgele")


def test_amp_yalniz_sm80_ustu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (7, 5))
    assert T._amp_uygun(torch.device("cuda")) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (8, 0))
    assert T._amp_uygun(torch.device("cuda")) is True
    assert T._amp_uygun(torch.device("cpu")) is False


# --------------------------------------------------------------------------- (2) devam BİT-DENK
def _args(dizin: Path, *ek: str):
    return T.ayristirici().parse_args(
        ["--asama", "kosu", "--yapi", "tera_mini", "--veri", "sentetik", "--n-satir", "600", "--epok", "2",
         "--aygit", "cpu", "--kayit-dizini", str(dizin), "--gunluk", "1000", "--kayit-dk", "100000", *ek])


def _esit_durum(a: dict, b: dict) -> None:
    sa, sb = a["model"].state_dict(), b["model"].state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k
    assert a["opts"].keys() == b["opts"].keys()
    for ad in a["opts"]:
        da, db = T._opt_durum(a["opts"][ad]), T._opt_durum(b["opts"][ad])
        assert da.keys() == db.keys(), ad
        for k in da:
            if torch.is_tensor(da[k]):
                assert torch.equal(da[k], db[k]), (ad, k)
            else:
                assert da[k] == db[k], (ad, k)
    assert a["durum"]["gecmis"] == b["durum"]["gecmis"]
    assert a["durum"]["adim"] == b["durum"]["adim"] and a["durum"]["epok"] == b["durum"]["epok"]


@pytest.mark.parametrize("yerlesim", T.YERLESIMLER)
def test_k2_kesintili_egitim_kesintisizle_bit_denk(tmp_path, yerlesim):
    tam = T.kosu(_args(tmp_path / "tam", "--yerlesim", yerlesim))
    assert tam["ozet"]["neden"] == "bitti" and tam["durum"]["epok"] == 2
    d = tmp_path / "parcali"
    r1 = T.kosu(_args(d, "--yerlesim", yerlesim, "--adim-siniri", "5"))      # epok ortasında kes
    assert r1["ozet"]["neden"] == "adim_siniri" and r1["durum"]["adim"] == 5
    r2 = T.kosu(_args(d, "--yerlesim", yerlesim, "--adim-siniri", "6"))      # epok sınırını aşarak kes
    assert r2["ozet"]["neden"] == "adim_siniri" and r2["durum"]["epok"] == 1
    son = T.kosu(_args(d, "--yerlesim", yerlesim))
    assert son["ozet"]["neden"] == "bitti"
    _esit_durum(tam, son)
    assert len(son["durum"]["donguler"]) == 3


def test_k2_sure_butcesi_kayit_payi_birakip_durur_ve_devam_bit_denk(tmp_path):
    tam = T.kosu(_args(tmp_path / "tam"))
    an = [0.0]

    def saat() -> float:     # her okuma 300 sn ilerler → 1 saatlik bütçe birkaç adımda dolar
        an[0] += 300.0
        return an[0]

    d = tmp_path / "butce"
    r1 = T.kosu(_args(d, "--sure-saat", "1"), saat=saat)
    assert r1["ozet"]["neden"] == "sure"
    assert 0 < r1["durum"]["adim"] < tam["durum"]["adim"]
    # durduğunda bütçede kayıt + güvenlik payı kalmıştı (ilk okuma t_bas=300; son okuma durma kararı)
    gecen = an[0] - 300.0
    assert 3600.0 - gecen >= T.GUVENLIK_SN
    assert T.son_kayit(d) is not None
    son = T.kosu(_args(d, "--sure-saat", "1"))
    assert son["ozet"]["neden"] == "bitti"
    _esit_durum(tam, son)


def test_kimlik_uyusmazsa_devam_etmez(tmp_path):
    T.kosu(_args(tmp_path, "--adim-siniri", "2"))
    with pytest.raises(SystemExit, match="KİMLİK"):
        T.kosu(_args(tmp_path, "--adim-siniri", "2", "--lr", "0.001"))


def test_yarim_kayit_yok_sayilir_ve_budanir(tmp_path):
    T.kosu(_args(tmp_path, "--adim-siniri", "3"))
    gecerli = T.son_kayit(tmp_path)
    assert gecerli is not None and gecerli.name == "kayit_000000003"
    (tmp_path / ".yaziliyor_000000099").mkdir()
    (tmp_path / "kayit_000000050").mkdir()          # TAMAM işareti yok = yazımı yarım kalmış
    assert T.son_kayit(tmp_path) == gecerli
    T.kosu(_args(tmp_path, "--adim-siniri", "2", "--sakla", "2"))
    T.kosu(_args(tmp_path, "--adim-siniri", "2", "--sakla", "2"))
    tamam = sorted(p.name for p in tmp_path.glob("kayit_*") if (p / T.TAMAM).exists())
    assert tamam == ["kayit_000000005", "kayit_000000007"]
    assert not list(tmp_path.glob(".yaziliyor_*"))


def test_eksik_anahtarli_kayit_yuklenmez(tmp_path):
    r = T.kosu(_args(tmp_path, "--adim-siniri", "2"))
    yol = T.son_kayit(tmp_path)
    assert yol is not None
    meta = json.loads((yol / "meta.json").read_text(encoding="utf-8"))
    parca = yol / meta["parcalar"][0]["ad"]
    d = torch.load(parca, weights_only=True)
    d.pop(next(k for k in d if k.startswith("m|")))
    torch.save(d, parca)
    with pytest.raises(RuntimeError, match="eksik"):
        T.yukle(yol, r["model"], r["opts"])


def test_parcali_kayit_coklu_dosya(tmp_path):
    r = T.kosu(_args(tmp_path / "a", "--adim-siniri", "1"))
    m = T.kaydet(tmp_path / "b", r["model"], r["opts"], r["durum"], {"x": 1}, parca_bayt=20_000)
    assert len(m["parcalar"]) > 1
    assert sum(p["bayt"] for p in m["parcalar"]) == m["toplam_bayt"]


def test_olc_cpu_kucuk_tera():
    r = T.olc("tera_mini", 32, 8, 2, "geri_yayilim", "cpu", True)
    assert r["sigdi"] is True and r["amp"] is False and len(r["adim_sn"]) == 2
    assert set(r["dongu_basina_epok"]) == {*T.VERI_SATIR, "sentetik_6000"}


# --------------------------------------------------------------------------- (3) Colab'a giden
EGITIM_CSV = REPO / "data" / "meta_dataset_live_1m_2026-09-23b.csv"
veri_gerekli = pytest.mark.skipif(not EGITIM_CSV.is_file(), reason="eğitim verisi depoda yok (data/ izlenmez)")


@veri_gerekli
def test_paket_yalitilmis_surecte_calisir(tmp_path):
    z = tmp_path / T.PAKET_ADI
    r = T.paket(z, str(REPO / "data" / "meta_dataset_live_1m_2026-09-23b.csv"))
    assert r["satir"] == 16_198 and r["ozellik"] == T.OZELLIK_SAYISI
    acik = tmp_path / "acik"
    with zipfile.ZipFile(z) as zf:
        assert set(T.PAKET_DOSYALARI) <= set(zf.namelist())
        zf.extractall(acik)
    kod = ("import sys; sys.path.insert(0, sys.argv[1]); from research import tur117_colab as T; "
           "v = T.veri_yukle('data/colab_veri.npz'); print(len(v['names']), len(v['Xtr']) + len(v['Xte']))")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run([sys.executable, "-I", "-c", kod, str(acik)], cwd=acik, capture_output=True, text=True,
                       encoding="utf-8", timeout=300, env=env)
    assert p.returncode == 0, p.stderr[-2000:]
    n_ozellik, n_satir = map(int, p.stdout.split()[-2:])
    assert n_ozellik == T.OZELLIK_SAYISI and n_satir <= 16_198


def test_defter_bayraklari_argparsete_ve_dosya_uretecle_ayni(tmp_path):
    yol = tmp_path / "d.ipynb"
    T.defter(yol)
    nb = json.loads(yol.read_text(encoding="utf-8"))
    secenek = {s for a in T.ayristirici()._actions for s in a.option_strings}
    kod = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    bayraklar = set(re.findall(r"(--[a-z][a-z0-9-]+)", kod))
    assert bayraklar and bayraklar <= secenek, bayraklar - secenek
    assert nb["metadata"]["colab"]["gpuType"] == "T4"
    # depodaki defter üreticinin çıktısıyla bayt bayt aynı (elle düzenlenmiş/eskimiş defter kırmızı)
    assert T.DEFTER.read_bytes() == yol.read_bytes()


def test_defter_asamalari_ve_yapilari_gecerli():
    kod = "".join("".join(c) for t, c in T.DEFTER_HUCRELERI if t == "code")
    calisan = "\n".join(s for s in kod.splitlines() if s.lstrip().startswith("!"))   # Colab'da koşan satırlar
    for asama in re.findall(r"--asama (\w+)", calisan):
        assert asama in {"donanim", "olc", "tera27", "kosu"}
    yapi = re.search(r'YAPI = "(\w+)"', kod)
    assert yapi and yapi.group(1) in T.YAPILAR


# --------------------------------------------------------------------------- regresyon kapıları
def test_regresyon_epok_kaybi_kayitta_tasinir():
    kaynak = Path(T.__file__).read_text(encoding="utf-8")
    # kusurun kendi ifadesi: epok kayıpları döngü içinde sıfırdan kuruluyordu → devamda epok ortalaması kayıyordu
    assert "kayiplar: list[float] = []" not in kaynak
    assert 'durum.setdefault("epok_kayip", [])' in kaynak


def test_regresyon_ucretsiz_defter_tam_terayi_onermez():
    kod = "".join("".join(c) for _, c in T.DEFTER_HUCRELERI)
    assert 'YAPI = "tera_e256"' not in kod
    assert "SIĞMAZ" in kod


def test_regresyon_model_dogrudan_hedef_aygitta_kurulur():
    kaynak = Path(T.__file__).read_text(encoding="utf-8")
    # 2 milyarlık fp32 kopya ücretsiz Colab'ın 12,7 GB RAM'ine sığmaz → CPU'da kurup .to(cuda) YASAK
    assert "with torch.device(dev):" in kaynak
    assert ".to(dev)\n" not in kaynak


def test_veri_yukle_npz_purge_ve_olcek(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 3)) * 5 + 2
    y = (rng.random(100) < 0.5).astype(float)
    np.savez(tmp_path / "v.npz", X=X, y=y, names=np.array(["a", "b", "c"]), purge=np.array(4))
    v = T.veri_yukle(str(tmp_path / "v.npz"))
    assert len(v["Xtr"]) == 80 and len(v["Xte"]) == 16       # 100 − 80 − purge 4
    assert np.allclose(v["Xtr"].mean(0), 0, atol=1e-12)


# --------------------------------------------------------------------------- 27B'nin kendisi (kullanıcı isteği)
def test_tera_projeksiyonu_donguler_arasi_surdurulemez():
    hw = {"yazma_mb_sn": 150.0, "disk_bos_gb": 80.0, "ram_gb": {"toplam": 12.7}}
    p = T.tera_projeksiyon({"adim_sn_medyan": 2.0}, hw)
    assert p["hukum"] == "DONGULER_ARASI_SURDURULEMEZ"
    d, e = p["dogrulanmis_fp32_agirlik_bf16_momentum"], p["dogrulanmamis_bf16_agirlik_8bit_momentum"]
    assert d["durum_gb"] > 10 * T.UCRETSIZ_DRIVE_GB and e["durum_gb"] > 5 * T.UCRETSIZ_DRIVE_GB
    assert d["ram_e_sigar"] is False and d["yerel_diske_sigar"] is False
    # adım = 32 × tek blok + disk akışı; disk trafiği adım başına durumun ~2,7 katı
    assert d["hesap_sn"] == 64.0 and d["adim_basina_disk_gb"] > 2.5 * d["durum_gb"]
    assert d["adim_sn"] == pytest.approx(d["hesap_sn"] + d["disk_sn"], abs=0.11)
    assert p["blok_basina_param"] * 32 < p["param"]
    # kalıcı yer yetse bile her döngü durumu yükleyip kaydeder → döngü başına adım AZALIR
    assert d["kayit_yukle_sn"] == pytest.approx(2 * 163.2e3 / 150.0, rel=1e-3)
    assert d["kalici_yer_yeterliyse_dongu_basina_adim"] < d["dongu_basina_adim"]


def test_colab_t4_olcumu_karnede_ve_projeksiyon_yeniden_uretilir():
    """2026-11-07 Colab T4 ölçümü (ekrandan aktarıldı) ile kodun projeksiyonu aynı sayıları vermeli."""
    import json as _json

    k = _json.loads((REPO / "data" / "tur117_colab_karne.json").read_text(encoding="utf-8"))
    o = k["tera_27b"]
    assert o["donanim"]["gpu"] == "Tesla T4" and o["tam_kurulum"]["sigdi"] is False
    assert o["tek_blok"]["adim_sn_medyan"] == 2.989 and o["tek_blok"]["K3_gecti"] is True
    p = T.tera_projeksiyon(o["tek_blok"], o["donanim"])
    d = p["dogrulanmis_fp32_agirlik_bf16_momentum"]
    assert (d["adim_sn"], d["dongu_basina_adim"]) == (5307.5, 7.1)       # Colab'ın kendi çıktısıyla aynı
    assert p["dogrulanmamis_bf16_agirlik_8bit_momentum"]["adim_sn"] == 2701.6
    assert p["hukum"] == "DONGULER_ARASI_SURDURULEMEZ"


def test_cpuda_27b_kurulmaz_ram_korunur(monkeypatch):
    monkeypatch.setattr(T, "_ram_gb", lambda: {"toplam": 24.0, "bos": 10.0})
    cagrildi = []
    monkeypatch.setattr(T, "model_kur", lambda *a, **k: cagrildi.append(1))
    r = T.olc("tera_e256", 64, 25, 1, "geri_yayilim", "cpu", True)
    assert r["sigdi"] is False and r.get("kurulmadi") is True and not cagrildi


def test_tek_blok_gercek_tera_boyutunda():
    s, t = T.sayim("tera_tek_blok", 25), T.sayim("tera_e256", 25)
    assert s["boyut"] == {**t["boyut"], "n_blocks": 1}
    assert s["en_buyuk"] == t["en_buyuk"] == 256 * 2048 * 512     # gruplu uzman tensörü aynı


@veri_gerekli
def test_paket_float32_secenegi_ve_buyuk_kume_projeksiyonda(tmp_path):
    z = tmp_path / "p.zip"
    r = T.paket(z, str(REPO / "data" / "meta_dataset_live_1m_2026-09-23b.csv"), float32=True)
    assert r["float32"] is True
    with zipfile.ZipFile(z) as zf:
        zf.extract("data/colab_veri.npz", tmp_path)
    assert np.load(tmp_path / "data" / "colab_veri.npz")["X"].dtype == np.float32
    assert T.VERI_SATIR["hist_2y_1m_1_97m"] == 1_969_661
    secenek = {s for a in T.ayristirici()._actions for s in a.option_strings}
    assert "--veri-float32" in secenek
