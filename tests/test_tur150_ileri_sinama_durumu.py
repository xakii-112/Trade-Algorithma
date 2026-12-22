"""Tur-150 — üç ön-kayıtlı ileri sınamanın durumu gece özetinde (BULGU-150-1).

Kripto yarışı (kilit 2026-09-25) ve σ_ML21 (kilit 2026-09-27) kilitlendikten sonra `guncelle` hiç koşulmamıştı — defter dosyaları
yok — ve quant sınaması veri revizyonu nedeniyle donuktu (Tur-149). Gece özeti üçünü tek satırda söyler.
"""
from __future__ import annotations

import json
from pathlib import Path

from nihai.notifier import daily_summary as ds


def _kur(tmp: Path, ad: str, kayit: str, defter_gunleri: list[str] | None, donuk: bool = False):
    klasor = tmp / ad
    klasor.mkdir()
    kilit = tmp / f"{ad}_kilit.json"
    kilit.write_text(json.dumps({"kayit_gunu": kayit}), encoding="utf-8")
    defter = klasor / "defter.csv"
    if defter_gunleri is not None:
        defter.write_text("tarih,kol,getiri\n" + "".join(f"{g},a,0.01\n" for g in defter_gunleri), encoding="utf-8")
    if donuk:
        (klasor / "rapor.json").write_text(json.dumps({"uretim": "2026-11-24 23:36"}), encoding="utf-8")
        (klasor / "uyusmazlik_teshisi.json").write_text(json.dumps({"zaman": "2026-12-05 23:34"}), encoding="utf-8")
    return (ad, defter, kilit, klasor)


def test_150_1_durumlar(tmp_path):
    s = (_kur(tmp_path, "quant", "2026-11-18", ["2026-11-19", "2026-11-23"], donuk=True),
         _kur(tmp_path, "kripto", "2026-09-25", None),
         _kur(tmp_path, "taze", "2026-09-01", ["2026-12-01", "2026-12-04"]),
         _kur(tmp_path, "eski", "2026-09-01", ["2026-11-01"]))
    d = {x["ad"]: x for x in ds._ileri_durum(s)}
    assert d["quant"] == {"ad": "quant", "kayit_gunu": "2026-11-18", "defter_son": "2026-11-23", "donuk": True}
    assert d["kripto"]["defter_son"] is None and d["kripto"]["donuk"] is False
    satir = ds._ileri_satiri(list(d.values()), "2026-12-06")
    assert satir.startswith("İleri sınamalar (ön-kayıt): ")
    assert "quant DONUK (veri revizyonu; defter son 2026-11-23)" in satir
    assert "kripto defter YOK (kilit 2026-09-25, 72 gün)" in satir
    assert "taze son 2026-12-04 (2 gün)" in satir and "taze son 2026-12-04 (2 gün) GÜNCELLENMİYOR" not in satir
    assert "eski son 2026-11-01 (35 gün) GÜNCELLENMİYOR" in satir


def test_150_1_kilitsiz_atlanir_ve_bos(tmp_path):
    yok = ("x", tmp_path / "yok.csv", tmp_path / "yok_kilit.json", tmp_path)
    assert ds._ileri_durum((yok,)) == []
    assert ds._ileri_satiri([], "2026-12-06") is None


def test_150_1_ozete_baglandi(tmp_path):
    s = (_kur(tmp_path, "kripto", "2026-09-25", None),)
    metin = ds.build_summary({"today": "2026-12-06", "services": {}, "ileri_sinamalar": ds._ileri_durum(s)})
    assert "İleri sınamalar (ön-kayıt): kripto defter YOK (kilit 2026-09-25, 72 gün)" in metin
    assert ds.collect(ports={})["ileri_sinamalar"] == ds._ileri_durum()


def test_150_1_gercek_yollar_kilitlere_isaret_eder():
    adlar = {a for a, _, _, _ in ds.ILERI_SINAMALAR}
    assert adlar == {"quant", "kripto", "σ_ML21"}
    for _, _, kilit, _ in ds.ILERI_SINAMALAR:
        assert kilit.name.endswith("_kilit.json") and kilit.parent.name == "research"


def test_150_1_toparlanan_defter_donuk_degil(tmp_path):
    """Teşhis eski, rapor yeni (sonradan başarılı `guncelle`) → donuk DEĞİL; satır normal tarihle yazılır."""
    s = _kur(tmp_path, "quant", "2026-11-18", ["2026-12-04"], donuk=True)
    (s[3] / "rapor.json").write_text(json.dumps({"uretim": "2026-12-06 23:36"}), encoding="utf-8")
    d = ds._ileri_durum((s,))
    assert d[0]["donuk"] is False
    assert "quant son 2026-12-04 (2 gün)" in ds._ileri_satiri(d, "2026-12-06")
