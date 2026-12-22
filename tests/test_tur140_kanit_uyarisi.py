"""Tur-140 — quant planının kanıt tablosu hayatta-kalan yanlılığı ölçümüyle YAN YANA (BULGU-140-1).

Tur-121 karnesinin pencere Sharpe'ları bugünün izleme listesiyle geriye dönük kuruldu; Tur-138 aynı motoru 2017 S&P 500
üyeliğinden rastgele sepetlerde ölçtü (izleme listesi 100. yüzdelik). Pano yanlı kanıtı uyarısız gösteriyordu.
"""
from __future__ import annotations

import json
from pathlib import Path

from nihai.web import api_quant as A

KOK = Path(__file__).resolve().parents[1]


def test_140_1_karne_ozeti_hayatta_kalan_blogunu_tasir(monkeypatch, tmp_path):
    karne = {"pencere": ["2018-01-02", "2026-11-30"], "W": {"sharpe": 0.6629}, "W_sharpe_yuzdeligi": 100.0,
             "R": {"n": 40, "sharpe_medyan": 0.3033, "sharpe_p90": 0.5181}, "hukum": "şişiriyor",
             "pasif": {"SPY": {"sharpe": 0.7696}, "60/40": {"sharpe": 0.8048}},
             "teshis_sonradan": {"R_medyan": {"ew_al_tut": 0.643}}}
    (tmp_path / "tur138_hayatta_kalan_karnesi.json").write_text(json.dumps(karne), encoding="utf-8")
    import nihai.config as cfg
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    hk = A._hayatta_kalan_ozeti()
    assert hk is not None
    assert (hk["W_sharpe"], hk["R_sharpe_medyan"], hk["al_tut_medyan"], hk["spy_sharpe"]) == (0.663, 0.303, 0.643, 0.77)
    assert hk["W_yuzdelik"] == 100.0 and hk["R_n"] == 40


def test_140_1_karne_yoksa_uydurma_yok(monkeypatch, tmp_path):
    import nihai.config as cfg
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    assert A._hayatta_kalan_ozeti() is None


def test_140_1_trend_karnesi_blogu_icerir():
    oz = A._trend_karne_ozeti()
    assert oz is None or "hayatta_kalan" in oz


def test_140_1_pano_hucresi_ve_ceviri():
    html = (KOK / "nihai/web/web_dashboard.html").read_text(encoding="utf-8")
    blok = html[html.index("function qmRenderTrendPortfoy(d)"):html.index("const tut = (d.satirlar || []).filter")]
    assert "...((k && k.hayatta_kalan) ? [{ k: 'seçim yanlılığı', cls: 'bad'," in blok
    assert "qmFmt(k.hayatta_kalan.W_sharpe, 2) + ' ↔ ' + qmFmt(k.hayatta_kalan.R_sharpe_medyan, 2)" in blok
    sozluk = json.loads((KOK / "nihai/web/pano_en.json").read_text(encoding="utf-8"))
    assert sozluk.get("seçim yanlılığı") == "selection bias"
