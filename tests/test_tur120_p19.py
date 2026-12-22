"""Tur-120 P19 — kayıt Google Drive'da: bağlantı kopsa da kaybolmaz, yarım yüklenmiş kayıt devamı bozmaz.

Üç soru: (1) KAYIT SAĞLAMLIĞI — Drive dosyaları ayrı ayrı ve sırasız yükler; makine yükleme bitmeden ölürse yeni makine
`TAMAM`lı kaydı eksik/yarım dosyayla görür. Böyle kayıt atlanıp bir öncekinden sürülüyor mu, budama onu sayıp son sağlam
kaydı sildiriyor mu, devam kesintisiz koşuyla bit-denk mi? (2) KAYIT PLANI — çöp kutusu kotayı yediği için yazılan HER kayıt
kotadan düşer; aralık buna göre seçiliyor mu? (3) HÜKÜM — ön-kayıtlı kurallar doğru dallara düşüyor mu?
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from nihai.ai import neural

TORCH = pytest.mark.skipif(not neural.TORCH_AVAILABLE, reason="torch yok")
torch = neural.torch

from research import tur117_colab as T  # noqa: E402
from research import tur120_p19 as P  # noqa: E402


@pytest.fixture(autouse=True)
def _cikti_karalamaya(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "OUT", tmp_path / "out")


def _args(dizin: Path, *ek: str):
    return T.ayristirici().parse_args(
        ["--asama", "kosu", "--yapi", "tera_mini", "--veri", "sentetik", "--n-satir", "600", "--epok", "2",
         "--aygit", "cpu", "--kayit-dizini", str(dizin), "--gunluk", "1000", "--kayit-dk", "100000", *ek])


def _esit_durum(a: dict, b: dict) -> None:
    sa, sb = a["model"].state_dict(), b["model"].state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k
    assert a["durum"]["gecmis"] == b["durum"]["gecmis"]


def _tamamlar(d: Path) -> list[str]:
    return sorted(p.name for p in d.glob("kayit_*") if (p / T.TAMAM).exists())


def _parca(yol: Path) -> Path:
    meta = json.loads((yol / "meta.json").read_text(encoding="utf-8"))
    return yol / meta["parcalar"][0]["ad"]


# --------------------------------------------------------------------------- (1) kayıt sağlamlığı
@TORCH
def test_meta_dosya_boyutlarini_tasir(tmp_path):
    T.kosu(_args(tmp_path, "--adim-siniri", "2"))
    yol = T.son_kayit(tmp_path)
    assert yol is not None
    meta = json.loads((yol / "meta.json").read_text(encoding="utf-8"))
    for p in meta["parcalar"]:
        assert p["dosya_bayt"] == (yol / p["ad"]).stat().st_size > 0
    assert meta["rng_bayt"] == (yol / "rng.pt").stat().st_size > 0
    assert T.kayit_saglam(yol)


@TORCH
@pytest.mark.parametrize("bozma", ["kisalt", "parca_sil", "rng_sil", "meta_bozuk", "tamam_sil"])
def test_yarim_yuklenmis_kayit_saglam_sayilmaz(tmp_path, bozma):
    T.kosu(_args(tmp_path, "--adim-siniri", "2"))
    yol = T.son_kayit(tmp_path)
    assert yol is not None
    if bozma == "kisalt":
        f = _parca(yol)
        f.write_bytes(f.read_bytes()[:-17])
    elif bozma == "parca_sil":
        _parca(yol).unlink()
    elif bozma == "rng_sil":
        (yol / "rng.pt").unlink()
    elif bozma == "meta_bozuk":
        (yol / "meta.json").write_text("{yarım", encoding="utf-8")
    else:
        (yol / T.TAMAM).unlink()
    assert not T.kayit_saglam(yol)
    assert T.son_kayit(tmp_path) is None


@TORCH
def test_bozuk_son_kayit_atlanir_oncekinden_devam_bit_denk(tmp_path, capsys):
    """Asıl senaryo: iki ara kayıt, en yenisi Drive'a yarım yüklenmiş → devam bir öncekinden ve sonuç kesintisizle aynı."""
    tam = T.kosu(_args(tmp_path / "tam"))
    d = tmp_path / "drive"
    T.kosu(_args(d, "--adim-siniri", "2"))
    T.kosu(_args(d, "--adim-siniri", "2"))
    assert _tamamlar(d) == ["kayit_000000002", "kayit_000000004"]
    yeni = d / "kayit_000000004"
    f = _parca(yeni)
    f.write_bytes(f.read_bytes()[: len(f.read_bytes()) // 2])
    assert T.son_kayit(d) == d / "kayit_000000002"
    assert "BOZUK KAYIT atlandı" in capsys.readouterr().out
    son = T.kosu(_args(d))
    assert son["ozet"]["neden"] == "bitti"
    _esit_durum(tam, son)
    # bozuk kayıt budandı; kalanların hepsi sağlam
    assert "kayit_000000004" not in _tamamlar(d) or T.kayit_saglam(yeni)
    assert all(T.kayit_saglam(d / n) for n in _tamamlar(d))


@TORCH
def test_budama_bozugu_saymaz_son_saglami_korur(tmp_path):
    T.kosu(_args(tmp_path, "--adim-siniri", "2", "--sakla", "2"))
    T.kosu(_args(tmp_path, "--adim-siniri", "2", "--sakla", "2"))
    (tmp_path / "kayit_000000004" / "rng.pt").unlink()      # en yeni yarım yüklenmiş
    r = T.kosu(_args(tmp_path, "--adim-siniri", "1", "--sakla", "2"))   # 2'den sürer → kayıt 3
    assert r["durum"]["adim"] == 3
    # sağlam iki kayıt (2, 3) kalır; bozuk 4 silinir — bozuk sayılsaydı 2 silinip 3 ile 4 kalırdı
    assert _tamamlar(tmp_path) == ["kayit_000000002", "kayit_000000003"]


@TORCH
def test_sakla_sifir_hicbir_kaydi_silmez(tmp_path):
    for _ in range(3):
        T.kosu(_args(tmp_path, "--adim-siniri", "1", "--sakla", "0"))
    assert _tamamlar(tmp_path) == ["kayit_000000001", "kayit_000000002", "kayit_000000003"]
    # sakla 0 = HİÇBİR şey silinmez, yarım yüklenmiş kayıt dahil (inceleme için yerinde kalır)
    (tmp_path / "kayit_000000003" / "rng.pt").unlink()
    T.kosu(_args(tmp_path, "--adim-siniri", "1", "--sakla", "0"))      # 2'den sürer → yeni kayıt 3 bozuğun yerine
    (tmp_path / "kayit_000000002" / "rng.pt").unlink()
    assert T._buda(tmp_path, 0) == []
    assert "kayit_000000002" in _tamamlar(tmp_path)


@TORCH
def test_boyut_alanisiz_eski_kayit_yalniz_varlikla_denetlenir(tmp_path):
    T.kosu(_args(tmp_path, "--adim-siniri", "2"))
    yol = T.son_kayit(tmp_path)
    assert yol is not None
    meta = json.loads((yol / "meta.json").read_text(encoding="utf-8"))
    meta.pop("rng_bayt")
    for p in meta["parcalar"]:
        p.pop("dosya_bayt")
    (yol / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    f = _parca(yol)
    f.write_bytes(f.read_bytes() + b"x")                     # boyut bilinmiyor → denetlenemez
    assert T.kayit_saglam(yol)
    f.unlink()
    assert not T.kayit_saglam(yol)


# --------------------------------------------------------------------------- (2) kayıt planı
def test_plan_cop_kutusu_dahil_kotaya_sigar():
    r = P.kayit_plani(1.23, 4.5, 12.0)
    assert r["hukum"] == "SIGAR"
    assert r["kayit_sayisi"] * 1.23 <= 0.8 * 12.0 + 1e-9
    assert r["kayit_sayisi"] == math.floor(4.5 * 60 / r["kayit_dk"]) + 1
    # bir dakika daha sık kayıt kotayı aşardı (aralık gereğinden seyrek değil)
    daha_sik = math.floor(4.5 * 60 / (r["kayit_dk"] - 1)) + 1
    assert daha_sik * 1.23 > 0.8 * 12.0 or r["kayit_dk"] == P.EN_AZ_KAYIT_DK


def test_plan_bol_kotada_en_az_araliga_iner():
    r = P.kayit_plani(1.23, 4.5, 500.0)
    assert r["kayit_dk"] == P.EN_AZ_KAYIT_DK
    assert r["kayit_sayisi"] == math.floor(270 / 20) + 1


@pytest.mark.parametrize("bos", [0.0, 1.0, 2.9])
def test_plan_iki_kayit_sigmazsa_sigmaz(bos):
    r = P.kayit_plani(1.23, 4.5, bos)
    assert r["hukum"] == "SIGMAZ" and r["kayit_dk"] is None
    assert r["gereken_gb"] == pytest.approx(2 * 1.23 / 0.8, abs=0.01)


def test_plan_tam_iki_kayit_sinirda_sigar():
    r = P.kayit_plani(1.0, 2.0, 2.5)          # 0,8·2,5 = 2,0 → tam iki kayıt
    assert r["hukum"] == "SIGAR" and r["kayit_sayisi"] == 2 and r["kayit_dk"] == 61.0


@pytest.mark.parametrize("arg", [(0.0, 4.5, 10.0), (1.23, 0.0, 10.0), (1.23, 4.5, 10.0, 0.0), (1.23, 4.5, 10.0, 1.5)])
def test_plan_gecersiz_girdi(arg):
    with pytest.raises(ValueError):
        P.kayit_plani(*arg)


# --------------------------------------------------------------------------- (3) hüküm
def _cift(fark: float, alt: float, ust: float) -> dict:
    return {"fark": fark, "alt": alt, "ust": ust, "se": 0.001, "n": 20000.0, "tekrar": 2000.0}


def _kiyas(**ciftler: dict) -> dict:
    return {"n": 20000, "taban_test": 0.333, "kollar": {"TD19e1": {"auc": 0.806}, "TD19e2": {"auc": 0.809}},
            "ciftler": {k.replace("__", "-"): v for k, v in ciftler.items()}}


@pytest.mark.parametrize("fark,alt,ust,beklenen", [
    (-0.004, -0.006, -0.002, "OGRETMENI_GECTI"),
    (-0.004, -0.007, 0.001, "KAPANDI_DEGIL"),
    (0.0015, -0.0005, 0.0035, "KAPANDI"),
    (-0.0015, -0.0035, 0.0005, "KAPANDI"),
    (0.0015, 0.0002, 0.0028, "ACIK"),
    (0.0049, 0.0028, 0.0070, "ACIK"),
    (0.0025, -0.0001, 0.0051, "ACIK"),
    (float("nan"), 0.0, 0.0, "OLCULEMEDI"),
])
def test_acik_hukmu_dallari(fark, alt, ust, beklenen):
    h = P.acik_hukmu(fark, alt, ust)
    if beklenen == "KAPANDI_DEGIL":
        assert h == "ACIK"          # öğretmeni geçti diyebilmek için üst sınır da < 0 olmalı
    else:
        assert h == beklenen


def test_hukum_uc_kural_ve_bilgi_ciftleri():
    k = _kiyas(TD19e2__TD19e1=_cift(0.0035, 0.0012, 0.0058), TD19e1__TD18b=_cift(0.024, 0.021, 0.027),
               T2__TD19e2=_cift(0.0012, -0.0004, 0.0028), TD19e1__TD18=_cift(-0.0015, -0.003, 0.0001),
               TD19e2__LR=_cift(0.021, 0.019, 0.023))
    h = P.hukum(k)
    assert h["kural_p19"]["hukum"] == "DAHA_IYI"
    assert h["kural_p19r"]["hukum"] == "TEKRARLANDI" and h["kural_p19r"]["dal"] == "DAHA_IYI"
    assert h["kural_acik"]["hukum"] == "KAPANDI"
    assert set(h["af"]) == {"TD19e1-TD18", "TD19e2-LR"}
    assert h["auc"] == {"TD19e1": 0.806, "TD19e2": 0.809}


@pytest.mark.parametrize("fark,alt,dal", [(0.001, -0.001, "ESIT"), (-0.004, -0.006, "GERIDE"),
                                          (0.004, -0.0005, "BELIRSIZ")])
def test_tekrar_kurali_daha_iyi_disinda_tekrarlanmadi(fark, alt, dal):
    h = P.hukum(_kiyas(TD19e1__TD18b=_cift(fark, alt, fark + 0.003)))
    assert h["kural_p19r"]["hukum"] == f"TEKRARLANMADI_{dal}"


def test_eksik_cift_olculemedi_baska_kiyasla_doldurulmaz():
    h = P.hukum(_kiyas(TD19e1__TD18=_cift(0.01, 0.008, 0.012)))
    for kural in ("kural_p19", "kural_p19r", "kural_acik"):
        assert h[kural]["hukum"] == "OLCULEMEDI"


def test_ciftler_listesi_kiyas_bicimiyle_uyumlu():
    for c in P.CIFTLER:
        a, b = c.split("-", 1)
        assert a and b and "-" not in b
    assert len(set(P.CIFTLER)) == len(P.CIFTLER)


def test_cli_plan_ve_hukum(tmp_path, monkeypatch, capsys):
    P.main(["--asama", "plan", "--kayit-gb", "1.23", "--sure-sa", "4.5", "--bos-gb", "12"])
    assert json.loads(capsys.readouterr().out)["hukum"] == "SIGAR"
    monkeypatch.setattr(P, "HIST", tmp_path)
    kj = tmp_path / "k.json"
    kj.write_text(json.dumps(_kiyas(TD19e2__TD19e1=_cift(0.0, -0.001, 0.001))), encoding="utf-8")
    P.main(["--asama", "hukum", "--kiyas", str(kj)])
    assert json.loads((tmp_path / "p19.json").read_text(encoding="utf-8"))["kural_p19"]["hukum"] == "ESIT"
    with pytest.raises(SystemExit):
        P.main(["--asama", "plan"])
