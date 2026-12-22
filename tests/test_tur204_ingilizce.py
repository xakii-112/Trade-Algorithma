"""Tur-204 — İngilizce arayüz: arka uç metinleri de çevrilir, rapor satırları şablonla, log/belge olduğu gibi kalır."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.test_tur108_pano_ingilizce import _SURUCU
from tools import pano_i18n

WEB = Path(__file__).resolve().parents[1] / "nihai" / "web"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node yok")


def _cevir(girdi: list[str], surucu: str = _SURUCU) -> list[str]:
    r = subprocess.run(["node", "-e", surucu, str(WEB / "pano_en.json"), str(WEB / "pano_i18n.js"), "en"],
                       input=json.dumps(girdi), capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])["cevir"]


def test_uclarin_dondurdugu_her_turkce_metin_cevrilir():
    """Yeni bir `error`/`not` metni ekleyen, İngilizcesini `pano_en.json`a da ekler."""
    metin = pano_i18n.arka_uc()
    assert len(metin) > 600
    cikti = _cevir([re.sub(r"\{\d+\}", "7", k) for k in metin])
    kalan = {yer: k for (k, yer), c in zip(metin.items(), cikti, strict=True) if pano_i18n.TR_OZEL.search(c)}
    assert not kalan, f"pano_en.json'da karşılığı yok: {kalan}"


def test_kapsama_araci_3b_ciziciyi_de_tarar():
    assert "pano_3b.js" in pano_i18n.KAYNAKLAR
    assert any(y.startswith("pano_3b.js") for v in pano_i18n.topla().values() for y in v["yer"])


def test_uc_boyut_dugmesi_ve_kisa_basliklar():
    assert _cevir(["3B: Amerikan Erken Kullanım Primi", "3B: Kelly Büyüme Yüzeyi"]) == [
        "3D: American Early-Exercise Premium", "3D: Kelly Growth Surface"]


def test_rapor_kipi_satiri_butun_cevirir_parcalamaz():
    """`pre`/`.pre-box` satırı ancak şablonun tamamı uyarsa çevrilir; uymayan düz yazı yarım çevrilmez."""
    surucu = _SURUCU.replace("girdi.map((s) => w.panoCevir(s))", "girdi.map((s) => w.panoCevir(s, s[0] === '#' ? true : 'rapor'))")
    assert surucu != _SURUCU
    r = _cevir(["Servisler: hub KAPALI · kayıtçı KAPALI", "Gölge karar raporu (son 7 gün): kayıt yok.",
                "Kasa bu hafta sakin geçti, işlem yok", "#Servisler: hub KAPALI · kayıtçı KAPALI"], surucu)
    assert r[0] == "Services: hub OFF · recorder OFF"
    assert r[1] == "Shadow decision report (last 7 days): no records."
    assert r[2] == "Kasa bu hafta sakin geçti, işlem yok" and r[3].startswith("#Servisler")


def test_olculemeyen_greek_ekranda_gorunur():
    html = (WEB / "web_dashboard.html").read_text(encoding="utf-8")
    assert html.count('id="greeks-olculemeyen"') == 1 and "greeks.olculemeyen ?" in html
    assert _cevir(["2 opsiyonun Greek'i ölçülemedi — toplamlara 0 olarak girer, gerçek maruziyet daha yüksek olabilir."])[0] \
        .startswith("The Greeks of 2 options could not be measured")


def test_yalniz_yuzdeden_olusan_metin_ingilizce_bicimde():
    assert _cevir(["%49.5", " ~%80 ", "%-1.2", "%95 GA"])[:3] == ["49.5%", " ~80% ", "-1.2%"]


def test_butun_sekmeler_cercevenin_icinde():
    """Erken kapanan bir `</div>` 10 sekmeyi `.wrapper` dışında bırakmıştı: geniş ekranda kenardan kenara yayılıyordu."""
    from html.parser import HTMLParser
    sayfa = (WEB / "web_dashboard.html").read_text(encoding="utf-8").replace(
        "<!-- LAB_PANELS -->", (WEB / "lab_dashboard.html").read_text(encoding="utf-8"))
    bos, ebeveyn = {"input", "br", "img", "meta", "link", "hr", "source", "col", "wbr"}, {}

    class P(HTMLParser):
        yigin: list = []

        def handle_starttag(self, t, a):
            if t in bos:
                return
            s = dict(a).get("class") or ""
            if "tab-content" in s.split():
                ebeveyn[dict(a)["id"]] = self.yigin[-1]
            self.yigin.append(s)

        def handle_endtag(self, t):
            if t not in bos:
                self.yigin.pop()

    P().feed(sayfa)
    assert len(ebeveyn) == 19 and set(ebeveyn.values()) == {"wrapper"}, ebeveyn
