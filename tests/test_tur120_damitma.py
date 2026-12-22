"""Tur-120 P16 — DAMITMA (öğretmen olasılığıyla yön kaybı): kilit testleri.

`research/tur117_colab.py`: `damitma_kaybi`, `adim_at(hedef_q=, alfa=)`, `--ogretmen` / `--damitma-alfa` doğrulaması,
kimlik, değerlendirmenin öğretmeni KULLANMAMASI ve öğretmenin eğitimde gerçekten etkili olması. Küçük modelle, CPU'da.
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

CPU = torch.device("cpu")
NAMES = [f"f{i}" for i in range(6)]
F = torch.nn.functional


# =========================================================================== 1. matematik
def _rastgele(b: int = 37, tohum: int = 0):
    g = torch.Generator().manual_seed(tohum)
    yon = torch.randn(b, 2, generator=g, dtype=torch.float64) * 2
    yb = (torch.rand(b, generator=g) < 0.5).long()
    q = torch.rand(b, generator=g, dtype=torch.float64)
    return yon, yb, q


def _ce_yumusak(yon, q):
    logp = torch.log_softmax(yon, -1)
    return -(q * logp[:, 1] + (1 - q) * logp[:, 0]).mean()


@pytest.mark.parametrize("alfa", [0.1, 0.5, 1.0])
def test_damitma_kaybi_formul(alfa):
    """Kilitlenen: damitma_kaybi == α·(CE_yumuşak − CE_sert) (float64, sıkı tolerans)."""
    yon, yb, q = _rastgele()
    beklenen = alfa * (_ce_yumusak(yon, q) - F.cross_entropy(yon, yb))
    assert torch.allclose(C.damitma_kaybi(yon, yb, q, alfa), beklenen, atol=1e-12, rtol=0)


def test_damitma_kaybi_q_etikete_esit_sifir():
    """Kilitlenen: q == y (float) iken yumuşak CE sert CE'ye eşittir → düzeltme 0."""
    yon, yb, _ = _rastgele(tohum=2)
    d = C.damitma_kaybi(yon, yb, yb.double(), 0.7)
    assert abs(float(d)) < 1e-12


def test_damitma_kaybi_alfa_sifir_sifir():
    yon, yb, q = _rastgele(tohum=3)
    assert float(C.damitma_kaybi(yon, yb, q, 0.0)) == 0.0


@pytest.mark.parametrize("alfa", [0.25, 0.8])
def test_sert_ce_arti_duzeltme_karisim_kaybi(alfa):
    """Kilitlenen: CE(y) + damitma_kaybi == (1−α)·CE(y) + α·CE(q)."""
    yon, yb, q = _rastgele(tohum=4)
    toplam = F.cross_entropy(yon, yb) + C.damitma_kaybi(yon, yb, q, alfa)
    beklenen = (1 - alfa) * F.cross_entropy(yon, yb) + alfa * _ce_yumusak(yon, q)
    assert torch.allclose(toplam, beklenen, atol=1e-12, rtol=0)


@pytest.mark.parametrize("alfa", [0.3, 1.0])
def test_duzeltilmis_kayip_gradyani_analitik(alfa):
    """Kilitlenen: d/dlogit [CE(y) + düzeltme] == (softmax − ((1−α)·onehot(y) + α·[1−q, q])) / B."""
    yon, yb, q = _rastgele(b=29, tohum=5)
    yon = yon.clone().requires_grad_(True)
    (F.cross_entropy(yon, yb) + C.damitma_kaybi(yon, yb, q, alfa)).backward()
    hedef = (1 - alfa) * F.one_hot(yb, 2).double() + alfa * torch.stack([1 - q, q], dim=-1)
    beklenen = (torch.softmax(yon.detach(), -1) - hedef) / len(yb)
    assert torch.allclose(yon.grad, beklenen, atol=1e-12, rtol=0)


# =========================================================================== 2. adim_at
def _model(tohum: int = 3):
    return C.model_kur("peta_mini_tohum", NAMES, tohum, CPU)


def _veri(b: int = 32):
    g = torch.Generator().manual_seed(7)
    xb = torch.randn(b, len(NAMES), generator=g)
    yb = (torch.rand(b, generator=g) < 0.5).long()
    q = torch.rand(b, generator=g)
    return xb, yb, q


def _adim(**kw):
    model = _model()
    model.train()
    xb, yb, _ = _veri()
    torch.manual_seed(123)
    kayip = C.adim_at(model, {}, xb, yb, "dis", False, 1.0, **kw)
    return kayip, {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}


def test_adim_at_ogretmensiz_ya_da_alfa_sifir_bit_denk():
    """Kilitlenen: hedef_q=None ya da alfa=0 → kayıp ve gradyanlar kwarg'sız çağrıyla BİT-DENK."""
    q = _veri()[2]
    k0, g0 = _adim()
    assert len(g0) > 0
    for kw in ({"hedef_q": None, "alfa": 0.5}, {"hedef_q": q, "alfa": 0.0}, {"hedef_q": None}):
        k, g = _adim(**kw)
        assert k == k0 and g.keys() == g0.keys()
        assert all(torch.equal(g[n], g0[n]) for n in g0)


def test_adim_at_ogretmenli_kayip_sert_arti_duzeltme():
    """Kilitlenen: öğretmen + α>0 → dönen kayıp = sert kayıp + damitma_kaybi (aynı model durumu, aynı RNG); gradyan değişir."""
    alfa = 0.6
    xb, yb, q = _veri()
    k0, g0 = _adim()
    k1, g1 = _adim(hedef_q=q, alfa=alfa)
    model = _model()
    model.train()
    torch.manual_seed(123)
    out = model(xb)
    duzeltme = float(C.damitma_kaybi(out["direction"], yb, q, alfa))
    assert abs(duzeltme) > 1e-4 and abs(k1 - k0) > 1e-4
    assert k1 == pytest.approx(k0 + duzeltme, abs=1e-5)
    assert any(not torch.equal(g1[n], g0[n]) for n in g0)


# =========================================================================== 3. doğrulama (ValueError)
def _kosu_args(dizin: Path, *ek: str):
    return C.ayristirici().parse_args(
        ["--asama", "kosu", "--yapi", "peta_mini_tohum", "--veri", "sentetik", "--n-satir", "400", "--bs", "64",
         "--epok", "1", "--aygit", "cpu", "--yerlesim", "standart", "--lr", "1e-3", "--lr-lora", "4e-3",
         "--lr-vektor", "1e-3", "--lr-cikis", "1e-3", "--lr-gomme", "1e-3", "--deterministik", "1", "--gunluk", "1000",
         "--kayit-dk", "9999", "--kayit-dizini", str(dizin), *ek])


def _marj_yaz(yol: Path, deger=None, tohum: int = 0) -> Path:
    """Sentetik görev için ÜRETİCİNİN biçiminde öğretmen/marj dosyası (deger None → rastgele, sayı → sabit)."""
    tam = C.veri_yukle("sentetik")
    n = tam["n_toplam"]
    veri = np.random.default_rng(tohum).normal(size=n) * 0.5 if deger is None else np.full(n, float(deger))
    np.savez(yol, veri=veri, veri_ozet_x=tam["ozet_x"])
    return yol


def test_dogrulama_ogretmen_ile_taban_marj(tmp_path):
    m = _marj_yaz(tmp_path / "m.npz")
    with pytest.raises(ValueError, match="--ogretmen.*--taban-marj"):
        C.kosu(_kosu_args(tmp_path / "k", "--ogretmen", str(m), "--taban-marj", str(m), "--damitma-alfa", "0.5"))


@pytest.mark.parametrize("alfa", ["0", "1.5", "-0.2"])
def test_dogrulama_alfa_aralik_disi(tmp_path, alfa):
    m = _marj_yaz(tmp_path / "m.npz")
    with pytest.raises(ValueError, match="--damitma-alfa"):
        C.kosu(_kosu_args(tmp_path / "k", "--ogretmen", str(m), "--damitma-alfa", alfa))


def test_dogrulama_alfa_ogretmensiz(tmp_path):
    with pytest.raises(ValueError, match="--damitma-alfa.*--ogretmen"):
        C.kosu(_kosu_args(tmp_path / "k", "--damitma-alfa", "0.5"))


# =========================================================================== 4. uçtan uca
def test_uctan_uca_kimlik_ve_devam_reddi(tmp_path):
    """Kilitlenen: öğretmenli koşu biter; kimlikte `ogretmen` (16 haneli özet) ve `damitma_alfa` var; aynı dizinde başka
    α ya da başka öğretmenle devam KİMLİK UYUŞMAZ."""
    m1, m2 = _marj_yaz(tmp_path / "m1.npz", tohum=1), _marj_yaz(tmp_path / "m2.npz", tohum=2)
    d = tmp_path / "k"
    C.kosu(_kosu_args(d, "--ogretmen", str(m1), "--damitma-alfa", "0.5"))
    pte = np.load(d / "p_te_epok01.npy")
    assert len(pte) > 0 and np.isfinite(pte).all()
    kimlik = json.loads((C.son_kayit(d) / "meta.json").read_text(encoding="utf-8"))["kimlik"]
    assert isinstance(kimlik["ogretmen"], str) and len(kimlik["ogretmen"]) == 16
    assert kimlik["damitma_alfa"] == 0.5
    with pytest.raises(SystemExit, match="KİMLİK") as h:
        C.kosu(_kosu_args(d, "--ogretmen", str(m1), "--damitma-alfa", "0.7"))
    assert "damitma_alfa" in str(h.value)
    with pytest.raises(SystemExit, match="KİMLİK") as h:
        C.kosu(_kosu_args(d, "--ogretmen", str(m2), "--damitma-alfa", "0.5"))
    assert "ogretmen" in str(h.value)


def test_degerlendirme_ogretmeni_kullanmaz(tmp_path, monkeypatch):
    """Kilitlenen: döngüdeki HER `tahmin` çağrısı marjsız (marj None) yapılır — taban marjının tersine öğretmen
    değerlendirmede logite eklenmez."""
    m = _marj_yaz(tmp_path / "m.npz", 25.0)
    cagrilar: list = []
    gercek = C.tahmin

    def kayitci(model, X, dev, marj=None):
        cagrilar.append(marj)
        return gercek(model, X, dev, marj)

    monkeypatch.setattr(C, "tahmin", kayitci)
    C.kosu(_kosu_args(tmp_path / "k", "--ogretmen", str(m), "--damitma-alfa", "0.1", "--dogrulama-orani", "0.1"))
    assert len(cagrilar) >= 3 and all(c is None for c in cagrilar)


def test_ogretmen_egitimde_gercekten_kullanilir(tmp_path):
    """Kilitlenen (mutasyon-kanıtlı): α=1 ve her satırda +8 marjlı öğretmen (q≈1) ile eğitilen modelin test diliminde
    ortalama P(1)'i, öğretmensiz AYNI koşudan açıkça yüksektir."""
    m = _marj_yaz(tmp_path / "m.npz", 8.0)
    ek = ["--epok", "4", "--lr", "3e-3", "--lr-lora", "1e-2", "--lr-vektor", "3e-3", "--lr-cikis", "3e-3",
          "--lr-gomme", "3e-3"]
    a, b = tmp_path / "duz", tmp_path / "ogr"
    C.kosu(_kosu_args(a, *ek))
    C.kosu(_kosu_args(b, *ek, "--ogretmen", str(m), "--damitma-alfa", "1.0"))
    pa = float(np.load(a / "p_te_epok04.npy").mean())
    pb = float(np.load(b / "p_te_epok04.npy").mean())
    assert pb > pa + 0.1, (pa, pb)
