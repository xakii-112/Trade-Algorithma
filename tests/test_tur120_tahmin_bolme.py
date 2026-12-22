"""Tur-120 P16: `research/tur117_colab.tahmin` bellek yetmeyen değerlendirme parçasını ikiye böler.

Neden: P16'nın TD16 kolu (TERA + geniş yol + damıtma, Tesla T4) 405 adımlık eğitimi bitirdi, ilk değerlendirme parçası
(512 satır) 2,29 GiB istedi ve `torch.OutOfMemoryError` ile düştü; kayıt değerlendirmeden SONRA yazıldığı için eğitim yitti.
Kilitlenen: (1) hatasız koşuda parça boyutları ve çıktı eski yolla AYNI (B16/D16 bu yoldan değerlendirildi), (2) bellek
hatasında satır sırası korunarak bölünür, (3) taban altında hata yükselir (sonsuz bölme yok), (4) model kipi geri yüklenir.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from research import tur117_colab as C  # noqa: E402

CPU = torch.device("cpu")


class _SahteModel(torch.nn.Module):
    """Satır başına belirlenimci logit; `sinir` satırdan büyük toplu-işte bellek hatası atar."""

    def __init__(self, sinir: int | None = None) -> None:
        super().__init__()
        self.sinir = sinir
        self.boyutlar: list[int] = []

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        n = int(x.shape[0])
        self.boyutlar.append(n)
        if self.sinir is not None and n > self.sinir:
            raise torch.OutOfMemoryError(f"sahte: {n} satır > {self.sinir}")
        s = x.sum(-1, keepdim=True)
        return {"direction": torch.cat([-0.3 * s, 0.7 * s + x[:, :1]], -1)}


def _veri(n: int = 1300, f: int = 5, tohum: int = 3) -> np.ndarray:
    return np.random.default_rng(tohum).normal(size=(n, f)).astype(np.float32)


def _referans(X: np.ndarray, marj: np.ndarray | None = None) -> np.ndarray:
    m = _SahteModel()
    with torch.no_grad():
        yon = m(torch.tensor(X, dtype=torch.float32))["direction"].double()
        if marj is not None:
            yon = C.marj_ekle(yon, torch.tensor(marj, dtype=torch.float64))
        return torch.softmax(yon, -1)[:, 1].numpy().astype(float)


def test_hatasiz_kosuda_parcalar_512_ve_cikti_ayni():
    X = _veri()
    m = _SahteModel()
    p = C.tahmin(m, X, CPU)
    assert m.boyutlar == [512, 512, 276]
    np.testing.assert_allclose(p, _referans(X), rtol=0, atol=1e-12)


def test_bellek_hatasinda_bolunur_ve_satir_sirasi_korunur(capsys):
    X = _veri()
    m = _SahteModel(sinir=100)
    p = C.tahmin(m, X, CPU)
    np.testing.assert_allclose(p, _referans(X), rtol=0, atol=1e-12)
    assert max(n for n in m.boyutlar if n <= 100) <= 100
    assert "TAHMIN_BOLUNDU" in capsys.readouterr().out


def test_bellek_hatasinda_marj_da_ayni_satirlara_eklenir():
    X = _veri()
    marj = np.linspace(-2.0, 2.0, len(X))
    p = C.tahmin(_SahteModel(sinir=70), X, CPU, marj)
    np.testing.assert_allclose(p, _referans(X, marj), rtol=0, atol=1e-12)


def test_taban_altinda_hata_yukselir():
    with pytest.raises(torch.OutOfMemoryError):
        C.tahmin(_SahteModel(sinir=C.TAHMIN_BS_ALT // 2), _veri(), CPU)


def test_bellek_hatasindan_sonra_egitim_kipi_geri_yuklenir():
    m = _SahteModel(sinir=50)
    m.train()
    C.tahmin(m, _veri(n=300), CPU)
    assert m.training
    m2 = _SahteModel(sinir=1)
    m2.train()
    with pytest.raises(torch.OutOfMemoryError):
        C.tahmin(m2, _veri(n=300), CPU)
    assert m2.training
