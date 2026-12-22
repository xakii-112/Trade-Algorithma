"""2026-12-16: kripto ve σ_ML21 ileri defterleri gece görevine `--en-az-gun 6` ile bağlandı.

Kapı yalnız NE SIKLIKLA koşulacağını belirler; ön-kayıt kuralına, kilide ve deftere dokunmaz."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from research import ileri_kripto_yaris as K
from research import ileri_sigma_ml21 as S

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("mod", [K, S])
def test_taze_mi_kapi(mod, tmp_path):
    d = tmp_path / "defter.csv"
    assert mod.taze_mi(6, [d]) is False                 # defter yok → koş
    d.write_text("x\n", encoding="utf-8")
    assert mod.taze_mi(6, [d]) is True                  # az önce yazıldı → atla
    assert mod.taze_mi(0, [d]) is False                 # kapı kapalı → koş
    eski = time.time() - 7 * 86400
    os.utime(d, (eski, eski))
    assert mod.taze_mi(6, [d]) is False                 # 7 gün önce → koş


@pytest.mark.parametrize("mod", [K, S])
def test_en_az_gun_argumani(mod):
    assert mod._en_az_gun(["x", "guncelle"]) == 0.0
    assert mod._en_az_gun(["x", "guncelle", "--en-az-gun", "6"]) == 6.0


def test_sigma_iki_defterin_en_yenisine_bakar(tmp_path):
    a, b = tmp_path / "r.csv", tmp_path / "t.csv"
    a.write_text("x\n", encoding="utf-8")
    b.write_text("x\n", encoding="utf-8")
    eski = time.time() - 10 * 86400
    os.utime(a, (eski, eski))
    assert S.taze_mi(6, [a, b]) is True


def test_gece_gorevi_iki_defteri_kosar():
    ps = (ROOT / "forward-harness.ps1").read_text(encoding="utf-8-sig")
    assert '"research.ileri_kripto_yaris", "research.ileri_sigma_ml21"' in ps
    assert "guncelle --en-az-gun 6" in ps
