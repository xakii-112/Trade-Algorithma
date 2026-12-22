"""Tur-133 — 27B backtest'inin kilidi (`research/tur133_backtest.py`).

Üç soru: (1) strateji motoru DOĞRU mu (ciro/maliyet, kol zinciri, plasebo günlük maruziyeti korur mu, Sharpe/düşüş,
önyükleme hükmü, EKK eşlemesi, sentetik oynaklık işaret kuralı); (2) Colab tahmin yolu YANLIŞ modelle sessizce sayı
üretebilir mi (D denetimi düşerse DURUR, parça planı 512'nin katı, kesilen koşu kalan parçadan sürer, veri kimliği
uyuşmazsa DURUR); (3) ön-kayıt kilitli mi (kural sabitleri docstring'deki değerlerle aynı)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from research import tur133_backtest as B


# --------------------------------------------------------------------------- (3) ön-kayıt kilidi
def test_on_kayit_sabitleri_docstringle_ayni() -> None:
    doc = B.__doc__ or ""
    assert "EK ÖN-KAYIT — Tur-133" in doc
    assert B.ESIK_P == 0.5 and "p ≥ 0,5" in doc
    assert B.MALIYET_BP == 2.0 and "2 bp" in doc
    assert B.ESLEME_SON == "2025-01-09" and "2025-01-09" in doc
    assert B.W_MAX == 2.0 and "min(2, k / σ̂)" in doc
    assert (B.TEKRAR, B.PLASEBO, B.TOHUM) == (2000, 1000, 0)
    assert B.KOL_A == (12, 24, 36, 48, 60) and B.KOL_B == (18, 30, 42, 54)
    assert sorted(B.KOL_A + B.KOL_B) == list(B.KARAR_BARLARI)
    for k in ("KURAL-R1", "KURAL-R2", "KURAL-R3", "KURAL-H1", "KURAL-H2", "KURAL-V1", "KURAL-V2"):
        assert k in doc


def test_blok_tahmin_partisinin_kati() -> None:
    from research import tur117_colab as C

    assert B.BLOK % C.TAHMIN_BS == 0, "parça sınırı partiyi bölerse devam eden koşu farklı parti bileşimi görür"


# --------------------------------------------------------------------------- (1) saf yardımcılar
def test_platt_colab_formuluyle_ayni() -> None:
    from research import tur117_colab as C

    p = np.array([0.01, 0.2, 0.5, 0.77, 0.999])
    kal = {"a": 0.9094649730976134, "b": -0.12153921977484816}
    assert np.allclose(B.platt(p, kal["a"], kal["b"]), C.platt_uygula(kal, p), atol=1e-15)


def test_parca_plani() -> None:
    assert B.parca_plani(0) == []
    assert B.parca_plani(5, 2) == [(0, 2), (2, 4), (4, 5)]
    plan = B.parca_plani(132_340)
    assert plan[0] == (0, B.BLOK) and plan[-1][1] == 132_340
    assert all(s % B.BLOK == 0 for s, _ in plan)
    assert sum(e - s for s, e in plan) == 132_340
    with pytest.raises(ValueError):
        B.parca_plani(10, 0)


def test_d_denetimi() -> None:
    r = np.linspace(0.1, 0.9, 50)
    assert B.d_denetimi(r + 1e-6, r)["gecti"]
    assert not B.d_denetimi(r + 2e-3, r)["gecti"]
    assert not B.d_denetimi(r[:10], r)["gecti"]
    assert not B.d_denetimi(np.full(50, np.nan), r)["gecti"]


def test_hukum_dallari() -> None:
    assert B.hukum(0.01, 0.2) == "DAHA_IYI"
    assert B.hukum(-0.2, -0.01) == "GERIDE"
    assert B.hukum(-0.1, 0.1) == "FARK_YOK"
    assert B.hukum(0.0, 0.1) == "FARK_YOK"         # alt uç tam 0 → anlamlı değil
    assert B.hukum(float("nan"), 0.1) == "OLCULEMEDI"


def test_plasebo_hukmu() -> None:
    d = np.linspace(1.0, 2.0, 1001)
    assert B.plasebo_hukmu(0.5, d)["hukum"] == "RISK_AZALTIYOR"
    assert B.plasebo_hukmu(2.5, d)["hukum"] == "RISK_ARTIRIYOR"
    assert B.plasebo_hukmu(1.5, d)["hukum"] == "ETKISIZ"


def test_sharpe_ve_dusus() -> None:
    r = np.array([0.01, -0.02, 0.03, -0.01])
    assert math.isclose(B.sharpe(r), r.mean() / r.std(ddof=1) * math.sqrt(252))
    assert math.isnan(B.sharpe(np.zeros(5)))
    # 1 → 1,1 → 0,55 → 0,605: tepe 1,1, dip 0,55 → −%50
    assert math.isclose(B.en_buyuk_dusus(np.array([0.1, -0.5, 0.1])), -0.5)
    assert B.en_buyuk_dusus(np.array([0.01, 0.02])) == 0.0


def test_onyukleme_fark_yonu_ve_hukmu() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(0.002, 0.01, 600)
    b = a - 0.0015 + rng.normal(0, 0.0005, 600)       # a her gün b'den belirgin iyi
    r = B.onyukleme_fark(a, b, "ortalama", tekrar=400)
    assert r["hukum"] == "DAHA_IYI" and r["alt"] > 0 and math.isclose(r["fark"], a.mean() - b.mean())
    r2 = B.onyukleme_fark(b, a, "sharpe", tekrar=400)
    assert r2["hukum"] == "GERIDE"
    r3 = B.onyukleme_fark(a, a.copy(), "sharpe", tekrar=200)
    assert r3["fark"] == 0.0 and r3["hukum"] == "FARK_YOK"
    with pytest.raises(ValueError):
        B.onyukleme_fark(a, b[:10], "sharpe")
    with pytest.raises(ValueError):
        B.onyukleme_fark(a, b, "medyan")


def test_eslem_kur_ekk() -> None:
    rng = np.random.default_rng(2)
    L = rng.normal(size=5000)
    h = -0.3 + 0.45 * L + rng.normal(0, 0.05, 5000)
    a, b = B.eslem_kur(L, h)
    assert abs(a + 0.3) < 0.01 and abs(b - 0.45) < 0.01


def test_hedef_agirlik_tavan_ve_gecersiz() -> None:
    w = B.hedef_agirlik(np.array([0.01, 0.002, 0.0, np.nan, 0.04]), k=0.01)
    assert np.allclose(w, [1.0, 2.0, 0.0, 0.0, 0.25])


def test_vol_pnl_isaret_kurali() -> None:
    p = np.array([0.7, 0.2, 0.5])
    lo = np.array([0.3, 0.3, -0.1])
    assert np.allclose(B.vol_pnl(p, lo), [0.3, -0.3, -0.1])    # p ≥ 0,5 al, değilse sat


def test_qlike_mukemmel_tahminde_sifir() -> None:
    rv = np.array([0.01, 0.02, 0.005])
    assert B.qlike(rv, rv) == 0.0
    assert B.qlike(rv * 2, rv) > 0 and B.qlike(rv / 2, rv) > 0


# --------------------------------------------------------------------------- (1) strateji motoru
def _mini() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gun = np.array(["2025-01-02"] * 9 + ["2025-01-03"] * 3, dtype="datetime64[D]")
    sym = np.array(["AAA"] * 9 + ["AAA", "AAA", "BBB"])
    bar = np.array([12, 18, 24, 30, 36, 42, 48, 54, 60, 12, 24, 18])
    return gun, sym, bar


def test_izgara_kol_ve_sira() -> None:
    gun, sym, bar = _mini()
    iz = B.izgara(gun, sym, bar)
    assert iz["n_gun"] == 2 and iz["n_sym"] == 2
    assert list(iz["kol"][:9]) == [0, 1, 0, 1, 0, 1, 0, 1, 0]
    assert list(iz["sira"][:9]) == [0, 0, 1, 1, 2, 2, 3, 3, 4]
    assert list(iz["aktif_sayi"]) == [1, 2]
    with pytest.raises(ValueError):
        B.izgara(gun[:1], sym[:1], np.array([66]))


def test_gunluk_getiri_ciro_ve_maliyet_elle() -> None:
    gun, sym, bar = _mini()
    iz = B.izgara(gun, sym, bar)
    R = np.full(len(bar), 0.01)
    w = np.ones(len(bar))
    s = B.gunluk_getiri(iz, R, w, maliyet_bp=10.0)
    # gün 1: tek sembol; kol A 5 saat × %1, ciro 2 (aç + kapa); kol B 4 saat × %1, ciro 2 → (0,05 + 0,04 − 4·0,001) / 2
    assert math.isclose(s["brut"][0], (0.05 + 0.04) / 2)
    assert math.isclose(s["net"][0], (0.05 + 0.04 - 4 * 0.001) / 2)
    assert math.isclose(s["ciro"][0], 2.0)
    # gün 2: AAA kol A bar 12 ve 24 (ardışık), BBB kol B bar 18; aktif 2 sembol → payda 4
    assert math.isclose(s["brut"][1], (0.02 + 0.01) / 4)
    assert math.isclose(s["net"][1], (0.02 + 0.01 - 4 * 0.001) / 4)
    # filtre ortadaki saati nakde alırsa ciro artar: 1,0,1 → |1|+|−1|+|1|+|1| = 4
    w2 = w.copy()
    w2[2] = 0.0                                      # gün 1, kol A bar 24
    s2 = B.gunluk_getiri(iz, R, w2, maliyet_bp=10.0)
    assert math.isclose(s2["brut"][0], (0.04 + 0.04) / 2)
    assert math.isclose(s2["ciro"][0], (4 + 2) / 2)


def test_eksik_saat_nakit_sayilir() -> None:
    gun = np.array(["2025-01-02"] * 2, dtype="datetime64[D]")
    sym = np.array(["AAA", "AAA"])
    bar = np.array([12, 36])                          # bar 24 satırı yok → o saat nakit, zincir iki parça
    iz = B.izgara(gun, sym, bar)
    s = B.gunluk_getiri(iz, np.array([0.01, 0.01]), np.ones(2), maliyet_bp=0.0)
    assert math.isclose(s["brut"][0], 0.02 / 2)
    assert math.isclose(s["ciro"][0], 4 / 2)


def test_gun_ici_karistir_gunluk_toplami_korur() -> None:
    rng = np.random.default_rng(3)
    gi = rng.integers(0, 20, 5000)
    x = (rng.random(5000) < 0.3).astype(float)
    y = B.gun_ici_karistir(gi, x, rng)
    assert np.array_equal(np.bincount(gi, weights=x, minlength=20), np.bincount(gi, weights=y, minlength=20))
    assert not np.array_equal(x, y)


def test_gunluk_ortalama() -> None:
    gi = np.array([0, 0, 2])
    assert np.allclose(B.gunluk_ortalama(gi, np.array([1.0, 3.0, 5.0]), 3), [2.0, 0.0, 5.0])


# --------------------------------------------------------------------------- (2) Colab tahmin yolu (sahte model)
class _SahteModel:
    taban_parmak_izi = -35.888849

    def __init__(self) -> None:
        self.genis = False

    def enable_wide_path(self) -> None:
        self.genis = True


def _sahte_tahmin(model: object, X: np.ndarray, dev: object, marj: object = None) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(X, dtype=float)[:, 0]))


def _kur(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kayma: float = 0.0) -> dict[str, str]:
    from research import tur117_colab as C
    from research import tur118_kalibre as K

    rng = np.random.default_rng(5)
    names = np.array([f"f{i}" for i in range(4)])
    Xtr = rng.normal(size=(200, 4))
    mu, sd = Xtr.mean(0), Xtr.std(0)
    Xd = rng.normal(size=(1500, 4))
    Xbt = np.vstack([Xd, rng.normal(size=(800, 4))])
    np.savez(tmp_path / "d.npz", X=Xd, y=(Xd[:, 0] > 0).astype(float), names=names)
    np.savez(tmp_path / "bt.npz", X=Xbt, y=(Xbt[:, 0] > 0).astype(float), names=names, d_bt=np.arange(1500))
    ref = _sahte_tahmin(None, (Xd - mu) / sd, None) + kayma
    np.save(tmp_path / "ref.npy", ref.astype(np.float32))
    kayit = tmp_path / "kayit_000001620"
    kayit.mkdir()
    kim = {"yapi": "tera_tohum", "tohum": 43, "veri_ozet": "v", "veri_ozet_x": "vx", "dogrulama": 0.1, "genis": 1,
           "gamma_baslangic": 0.1, "olcek_gomme_std": 0.02, "taban_parmak_izi": -35.888849}
    (kayit / "meta.json").write_text(json.dumps({"kimlik": kim, "durum": {
        "epok": 2, "adim": 1620, "kalibrator": {"a": 0.9, "b": -0.1, "epok": 2}}}), encoding="utf-8")
    model = _SahteModel()
    monkeypatch.setattr(C, "kayit_saglam", lambda yol: True)
    monkeypatch.setattr(C, "veri_yukle", lambda veri, dogrulama=0.0: {
        "ozet": "v", "ozet_x": "vx", "names": list(names), "mu": mu, "sd": sd})
    monkeypatch.setattr(K, "kayit_modeli", lambda C_, yapi, n, k, dev: model)
    monkeypatch.setattr(C, "gamma_doldur", lambda m, d: 0)
    monkeypatch.setattr(C, "olcek_gommesi_ayarla", lambda m, s: 0)
    monkeypatch.setattr(C, "yukle", lambda yol, m, o: ({}, {}))
    monkeypatch.setattr(C, "tahmin", _sahte_tahmin)
    monkeypatch.setattr(B, "BLOK", 512)
    return {"kayit": str(kayit), "veri": "x", "bt": str(tmp_path / "bt.npz"), "d_test": str(tmp_path / "d.npz"),
            "d_ref": str(tmp_path / "ref.npy"), "cikti": str(tmp_path / "out")}


def test_tahmin_kosu_parcalar_ve_devam(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a = _kur(tmp_path, monkeypatch)
    s = B.tahmin_kosu(**a)
    out = Path(a["cikti"])
    p = np.load(out / "p_bt.npy")
    assert len(p) == 2300 and len(list(out.glob("p_bt_parca_*.npy"))) == 5
    assert s["d_denetim_ilk"]["gecti"] and s["d_denetim_tam"]["gecti"]
    assert s["kalibrator"]["a"] == 0.9 and s["epok"] == 2
    assert json.loads((out / "tahmin.json").read_text(encoding="utf-8"))["md5_p_bt"] == s["md5_p_bt"]
    # kesilen koşu: bir parça silinir, yalnız o yeniden hesaplanır, sonuç aynı
    (out / "p_bt_parca_002.npy").unlink()
    cagri: list[int] = []

    def sayan(model: object, X: np.ndarray, dev: object, marj: object = None) -> np.ndarray:
        cagri.append(len(X))
        return _sahte_tahmin(model, X, dev)

    from research import tur117_colab as C

    monkeypatch.setattr(C, "tahmin", sayan)
    s2 = B.tahmin_kosu(**a)
    assert cagri == [1024, 512], "D denetimi + yalnız eksik parça"
    assert s2["md5_p_bt"] == s["md5_p_bt"]


def test_tahmin_kosu_d_denetimi_dusunce_durur(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a = _kur(tmp_path, monkeypatch, kayma=0.01)      # kayıtlı tahmin farklı → yanlış taban/kod/kayıt
    with pytest.raises(SystemExit, match="D_DENETIM_KALDI"):
        B.tahmin_kosu(**a)
    assert not (Path(a["cikti"]) / "p_bt.npy").exists()


def test_tahmin_kosu_veri_kimligi_uyusmazsa_durur(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from research import tur117_colab as C

    a = _kur(tmp_path, monkeypatch)
    monkeypatch.setattr(C, "veri_yukle", lambda veri, dogrulama=0.0: {"ozet": "BASKA", "ozet_x": "vx", "names": [],
                                                                      "mu": 0, "sd": 1})
    with pytest.raises(SystemExit, match="VERI_UYUSMAZ"):
        B.tahmin_kosu(**a)


def test_tahmin_kosu_bozuk_kayit_reddedilir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from research import tur117_colab as C

    a = _kur(tmp_path, monkeypatch)
    monkeypatch.setattr(C, "kayit_saglam", lambda yol: False)
    with pytest.raises(SystemExit, match="KAYIT_BOZUK"):
        B.tahmin_kosu(**a)


# --------------------------------------------------------------------------- uçtan uca (sahte sinyallerle)
def test_backtest_uctan_uca_sentetik(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    gunler = np.arange(np.datetime64("2024-12-02"), np.datetime64("2025-03-01"))
    gunler = gunler[np.is_busday(gunler)]
    satir = [(g, s, b) for g in gunler for s in ("AAA", "BBB", "CCC") for b in B.KARAR_BARLARI]
    gun = np.array([r[0] for r in satir], dtype="datetime64[D]")
    sym = np.array([r[1] for r in satir])
    bar = np.array([r[2] for r in satir])
    n = len(satir)
    rv12 = np.exp(rng.normal(-5, 0.3, n))
    y = (rng.random(n) < 0.33).astype(float)
    rv_il = rv12 * np.exp(np.where(y > 0, 0.2, -0.2) + rng.normal(0, 0.05, n))
    ileri = rng.normal(0, 1, n) * rv_il
    np.savez(tmp_path / "bt.npz", X=np.zeros((n, 2), np.float32), y=y, names=np.array(["a", "bar_no"]),
             sym=sym.astype("U8"), gun=gun.astype(np.int64), bar=bar, ileri=ileri, rv12=rv12, rv_ileri=rv_il,
             d_bt=np.arange(0, n, 7), ts=np.zeros(n, np.int64))
    p_ham = np.clip(0.5 * y + 0.25 + rng.normal(0, 0.1, n), 0.01, 0.99).astype(np.float32)
    np.save(tmp_path / "p_bt.npy", p_ham)
    import hashlib

    (tmp_path / "tahmin.json").write_text(json.dumps({
        "kayit": "k", "epok": 2, "adim": 1620, "kalibrator": {"a": 1.0, "b": 0.0}, "torch": "t", "gpu": "g",
        "taban_parmak_izi": 0.0, "d_denetim_ilk": {}, "d_denetim_tam": {"gecti": True},
        "md5_p_bt": hashlib.md5(p_ham.tobytes()).hexdigest()}), encoding="utf-8")

    def sahte_sinyal(z: object, p: np.ndarray, kal: dict[str, float], veri: str) -> dict[str, np.ndarray]:
        return {"AI": B.platt(p, kal["a"], kal["b"]), "LR": np.full(n, 0.33), "SEZON": np.full(n, 0.33)}

    monkeypatch.setattr(B, "sinyalleri_kur", sahte_sinyal)
    monkeypatch.setattr(B, "PLASEBO", 20)
    monkeypatch.setattr(B, "TEKRAR", 200)
    out = B.backtest(tmp_path, tmp_path / "bt.npz", "x")
    assert set(out["R"]) == {"B0", "F_AI", "F_LR", "F_SEZON"}
    assert set(out["H"]) == {"B0", "H_RV", "H_AI", "H_LR", "H_SEZON"}
    assert set(out["kurallar"]) >= {"R1", "R2", "R3", "H1", "H2", "V1", "V2"}
    # sabit 0,33 sinyali hiçbir saati nakde almaz → F_LR = B0 birebir
    assert out["R"]["F_LR"]["sharpe"] == out["R"]["B0"]["sharpe"]
    # bilgili sinyal sentetik oynaklık işleminde her zaman-kısa'yı yener
    assert out["kurallar"]["V2"]["hukum"] == "DAHA_IYI"
    assert out["auc"]["AI"]["tum"] > 0.9
    assert out["H_gun"]["esleme"] > 0 and out["H_gun"]["degerlendirme"] > 0
    assert "KURAL-V2" in B.ozet_yaz(out)
    json.dumps(out)                                  # serileşir


def test_main_tahmin_eksik_arguman_reddedilir() -> None:
    with pytest.raises(SystemExit):
        B.main(["--asama", "tahmin", "--kayit", "x"])


def test_cikti_yolu_sabitleri() -> None:
    assert B.OUT == Path.home() / "nihai_hist" / "tur133"
    assert B.KARNE.name == "tur133_backtest_karne.json"
    assert isinstance(SimpleNamespace, type)


# --------------------------------------------------------------------------- Tur-133b: PETA (ikinci AI kolu, C alt kümesi)
def test_peta_on_kaydi_ve_sabitler() -> None:
    doc = B.__doc__ or ""
    assert "EK ÖN-KAYIT — Tur-133b" in doc
    for k in ("KURAL-P1", "KURAL-P2", "KURAL-P3"):
        assert k in doc
    assert B.KALIBRATOR_D17["a"] == 0.9163860997837743 and B.KALIBRATOR_TD17["b"] == -0.21390341367082255
    assert "0,9163861" in doc and "−0,2139034" in doc


def test_satir_eslestir() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(50, 3)).astype(np.float32)
    ix = np.array([7, 3, 49, 0])
    assert np.array_equal(B.satir_eslestir(X, X[ix]), ix)
    with pytest.raises(ValueError, match="yok"):
        B.satir_eslestir(X, X[ix] + 1e-3)
    X2 = np.vstack([X, X[3:4]])                     # satır 3 iki kez
    with pytest.raises(ValueError, match="birden çok"):
        B.satir_eslestir(X2, X[[3]])
    with pytest.raises(ValueError, match="sütun"):
        B.satir_eslestir(X, X[:, :2])


def test_peta_c_kur_baska_tahmini_reddeder(tmp_path: Path) -> None:
    np.save(tmp_path / "a.npy", np.zeros(5, np.float32))
    with pytest.raises(SystemExit, match="D17 C tahmini"):
        B.peta_c_kur(tmp_path / "a.npy", tmp_path / "a.npy", tmp_path / "bt.npz", tmp_path / "out", tmp_path / "c.npz")


def test_peta_c_kur_satirlari_ve_sutunlari_hizalar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    rng = np.random.default_rng(12)
    n = 40
    X = rng.normal(size=(n, 5)).astype(np.float32)
    y = (rng.random(n) < 0.4).astype(float)
    np.savez(tmp_path / "bt.npz", X=X, y=y, names=np.array(["a", "b", "c", "d", "e"]), purge=np.array(0),
             sym=np.array(["S"] * n), gun=np.arange(n), bar=np.full(n, 12), ileri=np.zeros(n), rv12=np.ones(n),
             rv_ileri=np.ones(n), ts=np.zeros(n, np.int64), d_bt=np.arange(3))
    ix = np.array([5, 1, 30])
    np.savez(tmp_path / "c.npz", X=X[ix][:, :3], y=y[ix], names=np.array(["a", "b", "c"]))
    p1, p2 = np.array([0.1, 0.5, 0.9], np.float32), np.array([0.2, 0.4, 0.8], np.float32)
    np.save(tmp_path / "p1.npy", p1)
    np.save(tmp_path / "p2.npy", p2)
    monkeypatch.setattr(B, "MD5_D17_C", hashlib.md5(p1.tobytes()).hexdigest())
    monkeypatch.setattr(B, "MD5_TD17_C", hashlib.md5(p2.tobytes()).hexdigest())
    tj = B.peta_c_kur(tmp_path / "p1.npy", tmp_path / "p2.npy", tmp_path / "bt.npz", tmp_path / "out", tmp_path / "c.npz")
    z = np.load(tmp_path / "out" / "bt_kume_C.npz")
    assert z["X"].shape == (3, 3) and list(z["names"]) == ["a", "b", "c"]
    assert np.array_equal(z["gun"], ix) and np.array_equal(z["y"], y[ix]) and len(z["d_bt"]) == 0
    assert tj["ek_sinyal"]["ad"] == "AI2" and tj["kalibrator"] == B.KALIBRATOR_D17
    np.savez(tmp_path / "c2.npz", X=X[ix][:, :3], y=1 - y[ix], names=np.array(["a", "b", "c"]))
    with pytest.raises(SystemExit, match="etiket"):
        B.peta_c_kur(tmp_path / "p1.npy", tmp_path / "p2.npy", tmp_path / "bt.npz", tmp_path / "out2", tmp_path / "c2.npz")


def test_backtest_ikinci_ai_kolu_p_kurallari(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    rng = np.random.default_rng(13)
    gunler = np.arange(np.datetime64("2024-12-02"), np.datetime64("2025-03-01"))
    gunler = gunler[np.is_busday(gunler)]
    satir = [(g, s, b) for g in gunler for s in ("AAA", "BBB") for b in B.KARAR_BARLARI]
    n = len(satir)
    y = (rng.random(n) < 0.33).astype(float)
    rv12 = np.exp(rng.normal(-5, 0.3, n))
    rv_il = rv12 * np.exp(np.where(y > 0, 0.2, -0.2))
    np.savez(tmp_path / "bt.npz", X=np.zeros((n, 2), np.float32), y=y, names=np.array(["a", "bar_no"]),
             sym=np.array([r[1] for r in satir]).astype("U8"),
             gun=np.array([r[0] for r in satir], dtype="datetime64[D]").astype(np.int64),
             bar=np.array([r[2] for r in satir]), ileri=rng.normal(0, 1, n) * rv_il, rv12=rv12, rv_ileri=rv_il,
             d_bt=np.zeros(0, np.int64), ts=np.zeros(n, np.int64))
    p = np.clip(0.5 * y + 0.25 + rng.normal(0, 0.1, n), 0.01, 0.99).astype(np.float32)
    np.save(tmp_path / "p_bt.npy", p)
    np.save(tmp_path / "p_bt_ek.npy", p)                 # aynı tahmin → bütün P farkları 0
    md5 = hashlib.md5(p.tobytes()).hexdigest()
    kal = {"a": 1.0, "b": 0.0}
    (tmp_path / "tahmin.json").write_text(json.dumps({
        "kayit": "k", "epok": 1, "adim": 405, "kalibrator": kal, "md5_p_bt": md5,
        "ek_sinyal": {"ad": "AI2", "dosya": "p_bt_ek.npy", "kalibrator": kal, "md5": md5}}), encoding="utf-8")
    monkeypatch.setattr(B, "sinyalleri_kur", lambda z, pp, k, v: {"AI": B.platt(pp, k["a"], k["b"]),
                                                                  "LR": np.full(n, 0.3), "SEZON": np.full(n, 0.3)})
    monkeypatch.setattr(B, "PLASEBO", 10)
    monkeypatch.setattr(B, "TEKRAR", 100)
    out = B.backtest(tmp_path, tmp_path / "bt.npz", "x")
    assert {"F_AI2"} <= set(out["R"]) and {"H_AI2"} <= set(out["H"]) and "V_AI2" in out["V"]
    for k in ("P1", "P2", "P3"):
        assert out["kurallar"][k]["fark"] == 0.0 and out["kurallar"][k]["hukum"] == "FARK_YOK"
    assert out["auc"]["AI2"]["D"] is None              # D satırı yok → ölçülemedi, çökme yok
    # ek sinyal dosyası değişirse md5 denetimi durdurur
    np.save(tmp_path / "p_bt_ek.npy", p * 0.9)
    with pytest.raises(ValueError, match="ek sinyal"):
        B.backtest(tmp_path, tmp_path / "bt.npz", "x")
