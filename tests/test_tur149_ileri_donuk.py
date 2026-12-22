"""Tur-149 — quant ileri sınamanın DONUK durumu panoda (BULGU-149-1).

`research.ileri_quant_portfoy.guncelle` yazılmış satırlar yeniden hesapla tutmadığında (kanarya kilidi geçti → kod aynı → veri
revizyonu, Tur-134) deftere yazmadan `uyusmazlik_teshisi.json` bırakıp çıkış 3 ile durur; `rapor.json` eski kalır ve pano onu
"aşama BIRIKIYOR" diye gösteriyordu. Teşhis rapordan yeniyse özet `donuk` bloğu taşır, pano kutunun başına DONUK + neden basar.
"""
from __future__ import annotations

import json
from pathlib import Path

from nihai.web.api_quant import _ileri_sinama_ozeti

HTML = Path(__file__).resolve().parents[1] / "nihai" / "web" / "web_dashboard.html"


def _yaz(kok: Path, uretim: str, teshis_zamani: str | None) -> None:
    (kok / "rapor.json").write_text(json.dumps({"uretim": uretim, "asama": "BIRIKIYOR", "ileri_gun": 3}), encoding="utf-8")
    if teshis_zamani:
        (kok / "uyusmazlik_teshisi.json").write_text(json.dumps({
            "zaman": teshis_zamani, "uyusmayan": [{"kol": "q0"}, {"kol": "q1"}, {"kol": "q0"}]}), encoding="utf-8")


def test_149_1_teshis_rapordan_yeniyse_donuk(tmp_path):
    _yaz(tmp_path, "2026-11-24 23:36", "2026-12-05 23:34")
    r = _ileri_sinama_ozeti(tmp_path)
    d = r["donuk"]
    assert d["n_uyusmayan"] == 3 and d["kollar"] == ["q0", "q1"] and d["teshis_zamani"] == "2026-12-05 23:34"
    assert d["son_rapor"] == "2026-11-24 23:36" and "VERİ REVİZYONU" in d["neden"]
    assert r["asama"] == "BIRIKIYOR"                              # rapor alanları korunur (yalnız ek blok)


def test_149_1_eski_teshis_ya_da_yok_donuk_degil(tmp_path):
    _yaz(tmp_path, "2026-12-06 23:36", "2026-12-05 23:34")       # sonradan başarılı güncelleme → teşhis eski
    assert "donuk" not in _ileri_sinama_ozeti(tmp_path)
    (tmp_path / "uyusmazlik_teshisi.json").unlink()
    assert "donuk" not in _ileri_sinama_ozeti(tmp_path)
    (tmp_path / "rapor.json").unlink()
    assert _ileri_sinama_ozeti(tmp_path) is None


def test_149_1_pano_kutusu():
    src = HTML.read_text(encoding="utf-8")
    assert "const dn = il.donuk;" in src
    assert "<b>DONUK</b> · ${escapeHtml(String(dn.neden || ''))}" in src
    assert "qmEl('qm-af-ileri').innerHTML = dnSatiri +" in src
