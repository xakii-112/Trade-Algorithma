"""Tur-120 P17: `veri_yukle` eğitim bölgesinin boyunu dosyadaki `n_egitim` anahtarından okuyabilir.

Neden: P17'nin aktarım kümesi 4 kat büyük (115.200 satır) ama iç test P14/P16 ile AYNI 7.200 satır kalmalı (kollar arası
kıyas). Eski kural (%80 eğitim) bu dosyada 24.480 satırlık bir "iç test" kurar ve aktarım satırlarının bir kısmını teste
atardı. Kilitlenen: (1) anahtarsız dosya eski kuralla BİT-DENK bölünür, (2) anahtar varsa eğitim bölgesi tam o boydur,
doğrulama dilimi onun içinden kesilir, (3) geçersiz değer durur, (4) taban marjı / öğretmen dosyası aynı sınırlarla dilimlenir.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from research import tur117_colab as C


def _yaz(yol, n: int, n_egitim: int | None = None, f: int = 4, tohum: int = 0) -> np.ndarray:
    rng = np.random.default_rng(tohum)
    X = rng.normal(size=(n, f)).astype(np.float32)
    y = (rng.random(n) < 0.35).astype(float)
    dizi: dict[str, Any] = {"X": X, "y": y, "names": np.array([f"o{i}" for i in range(f)]), "purge": np.array(0)}
    if n_egitim is not None:
        dizi["n_egitim"] = np.array(n_egitim)
    np.savez(yol, **dizi)
    return X


def test_anahtarsiz_dosya_eski_kuralla_bolunur(tmp_path):
    X = _yaz(tmp_path / "a.npz", 1000)
    v = C.veri_yukle(str(tmp_path / "a.npz"), dogrulama=0.1)
    assert (len(v["Xtr"]), len(v["Xva"]), len(v["Xte"])) == (720, 80, 200)
    assert v["n_son"] == 800
    mu = X[:720].astype(float).mean(0)
    np.testing.assert_allclose(v["mu"], mu, rtol=0, atol=1e-12)


def test_n_egitim_varsa_egitim_bolgesi_o_boy(tmp_path):
    X = _yaz(tmp_path / "b.npz", 1000, n_egitim=900)
    v = C.veri_yukle(str(tmp_path / "b.npz"), dogrulama=0.1)
    assert (len(v["Xtr"]), len(v["Xva"]), len(v["Xte"])) == (810, 90, 100)
    assert v["n_son"] == 900
    np.testing.assert_allclose(v["mu"], X[:810].astype(float).mean(0), rtol=0, atol=1e-12)
    sd = X[:810].astype(float).std(0)
    np.testing.assert_allclose(v["Xte"], (X[900:].astype(float) - v["mu"]) / sd, rtol=0, atol=1e-12)


def test_n_egitim_dogrulamasiz(tmp_path):
    _yaz(tmp_path / "c.npz", 500, n_egitim=480)
    v = C.veri_yukle(str(tmp_path / "c.npz"))
    assert (len(v["Xtr"]), len(v["Xva"]), len(v["Xte"])) == (480, 0, 20)


@pytest.mark.parametrize("n_egitim", [0, -5, 1000, 1200])
def test_gecersiz_n_egitim_durur(tmp_path, n_egitim):
    _yaz(tmp_path / "d.npz", 1000, n_egitim=n_egitim)
    with pytest.raises(ValueError):
        C.veri_yukle(str(tmp_path / "d.npz"))


def test_ogretmen_dosyasi_ayni_sinirlarla_dilimlenir(tmp_path):
    X = _yaz(tmp_path / "e.npz", 1000, n_egitim=900)
    v = C.veri_yukle(str(tmp_path / "e.npz"), dogrulama=0.1)
    veri = np.arange(1000, dtype=float)
    np.savez(tmp_path / "ogr.npz", veri=veri, veri_ozet_x=C.ham_ozet(str(tmp_path / "e.npz")))
    m = C.taban_marj_yukle(str(tmp_path / "ogr.npz"), v, None)
    np.testing.assert_array_equal(m["tr"], veri[:810])
    np.testing.assert_array_equal(m["va"], veri[810:900])
    np.testing.assert_array_equal(m["te"], veri[900:])
    assert len(X) == 1000
