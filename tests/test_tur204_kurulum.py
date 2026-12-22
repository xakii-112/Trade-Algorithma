"""Tur-204 — kurulum sözleşmesi: requirements.txt sınanmış sürümlerle sınırlıdır, sınırlar kilit dosyasıyla eştir."""
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]


def _satirlar(ad: str) -> list[str]:
    return [s.strip() for s in (KOK / ad).read_text(encoding="utf-8").splitlines()
            if s.strip() and not s.startswith("#")]


def test_requirements_kisit_dosyasini_okur():
    assert "-c constraints.txt" in _satirlar("requirements.txt")


def test_kisitlar_kilit_dosyasiyla_ayni():
    kilit = [s.split("+")[0] if s.startswith("torch==") else s
             for s in _satirlar("requirements-lock.txt") if " @ " not in s]
    kisit = _satirlar("constraints.txt")
    assert kisit == kilit
    assert all("==" in s and "+" not in s for s in kisit)      # "+cu130" PyPI'de yok → kurulum düşerdi
