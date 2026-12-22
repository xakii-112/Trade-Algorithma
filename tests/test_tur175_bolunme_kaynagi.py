"""Tur-175 — bölünme verisinin birincil kaynağı Alpaca (BULGU-175-1) + çoklu bölünme sırası (BULGU-175-2).

175-1: Tur-174 yfinance'e dayanıyordu; yfinance bölünmeyi ancak gerçekleştikten sonra listeler (1 saat önbellek) → bölünme gününün
ilk dakikalarında sağlayıcının bar tabanı değiştiği hâlde pozisyon eski tabanda kalabiliyordu. Alpaca kurumsal aksiyonları
ex-tarihle önceden yayınlanır ve bar düzeltmesini yapan sağlayıcının kendisidir; artık birincil kaynak o (tek toplu istek),
okunamazsa yfinance.

175-2: yalnız "son" bölünmeye bakılıyordu → gelecek tarihli bir duyuru geçmişte kalmış uygulanmamış bölünmeyi gizlerdi ve pozisyon
ömründeki iki bölünmenin ilki atlanırdı. Artık uygun olanların hepsi tarih sırasıyla uygulanır.
"""
from __future__ import annotations

import inspect
from datetime import date
from types import SimpleNamespace

import pytest

from nihai.risk import bolunme as B
from nihai.risk.risk_manager import VirtualPosition


def _k(sym, ex, eski, yeni):
    return SimpleNamespace(symbol=sym, ex_date=ex, old_rate=eski, new_rate=yeni)


@pytest.fixture(autouse=True)
def _temiz():
    B._TOPLU_ONBELLEK.clear()
    B._ONBELLEK.clear()
    yield
    B._TOPLU_ONBELLEK.clear()
    B._ONBELLEK.clear()


@pytest.fixture
def alpaca(monkeypatch):
    kayit = {"istek": []}

    class _Istemci:
        def get_corporate_actions(self, req):
            kayit["istek"].append(req)
            return SimpleNamespace(data={
                "forward_splits": [_k("SNDK", date(2026, 11, 20), 1.0, 8.0), _k("AAA", date(2026, 10, 15), 2.0, 6.0),
                                   _k("AAA", date(2026, 11, 20), 1.0, 2.0), _k("BAŞKA", date(2026, 11, 1), 1.0, 2.0)],
                "reverse_splits": [_k("TERS", date(2026, 11, 3), 10.0, 1.0), _k("BIR", date(2026, 11, 3), 1.0, 1.0)],
            })

    monkeypatch.setattr(B, "_alpaca_istemci", lambda: _Istemci())
    return kayit


def test_175_alpaca_oran_ve_suzme(alpaca):
    r = B.bolunmeler_toplu(["sndk", "AAA", "TERS", "BIR", "YOK"], date(2026, 12, 8))
    assert r == {"AAA": [(date(2026, 10, 15), 3.0), (date(2026, 11, 20), 2.0)], "BIR": [], "SNDK": [(date(2026, 11, 20), 8.0)],
                 "TERS": [(date(2026, 11, 3), 0.1)], "YOK": []}               # oran = new/old; 1:1 ve istenmeyen sembol yok
    req = alpaca["istek"][0]
    assert sorted(req.symbols) == ["AAA", "BIR", "SNDK", "TERS", "YOK"]
    assert {t.value for t in req.types} == {"forward_split", "reverse_split"}
    assert req.start == date(2026, 12, 8).replace(year=2025, month=11, day=3)  # 400 gün geri


def test_175_toplu_okuma_onbellekli(alpaca):
    B.bolunmeler_toplu(["SNDK", "AAA"], date(2026, 12, 8))
    B.bolunmeler_toplu(["AAA", "SNDK"], date(2026, 12, 8))
    assert len(alpaca["istek"]) == 1
    B.bolunmeler_toplu(["SNDK", "YENI"], date(2026, 12, 8))
    assert len(alpaca["istek"]) == 2 and alpaca["istek"][1].symbols == ["YENI"]  # yalnız önbellekte olmayan


def test_175_alpaca_yoksa_yfinance_yedegi(monkeypatch):
    monkeypatch.setattr(B, "_alpaca_istemci", lambda: None)
    yf = {"SNDK": (date(2026, 11, 20), 8.0), "YOK": None}

    def _son(s):
        if s == "YOK":
            B._ONBELLEK[s] = (0.0, None)                                # yfinance okudu, bölünme yok
        return yf.get(s)

    monkeypatch.setattr(B, "son_bolunme", _son)
    r = B.bolunmeler_toplu(["SNDK", "YOK", "HATA"], date(2026, 12, 8))
    assert r == {"HATA": [], "SNDK": [(date(2026, 11, 20), 8.0)], "YOK": []}
    assert "HATA" not in B._TOPLU_ONBELLEK and {"SNDK", "YOK"} <= set(B._TOPLU_ONBELLEK)   # okunamayan önbelleklenmez


def test_175_alpaca_istisnasi_yedege_duser(monkeypatch):
    class _Patlak:
        def get_corporate_actions(self, req):
            raise RuntimeError("401")

    monkeypatch.setattr(B, "_alpaca_istemci", lambda: _Patlak())
    monkeypatch.setattr(B, "son_bolunme", lambda s: (date(2026, 11, 20), 8.0))
    assert B.bolunmeler_toplu(["SNDK"], date(2026, 12, 8)) == {"SNDK": [(date(2026, 11, 20), 8.0)]}


def _pmgr(*pozlar):
    return SimpleNamespace(portfolio=SimpleNamespace(open_positions=list(pozlar)), _trackers={}, _key=lambda p: id(p))


def _poz(gun=date(2026, 10, 1), uygulanan=""):
    return VirtualPosition(symbol="AAA", asset_type="stock", side="LONG", quantity=10, entry_price=600.0, entry_time=gun,
                           stop=540.0, target=780.0, bolunme_uygulanan=uygulanan)


def test_175_iki_bolunme_sirayla_uygulanir():
    p = _poz()
    liste = [(date(2026, 11, 20), 2.0), (date(2026, 10, 15), 3.0), (date(2027, 1, 5), 2.0)]   # sırasız + gelecek
    uyg = B.acik_pozisyon_bolunmeleri(_pmgr(p), date(2026, 12, 8), getir=lambda s: liste)
    assert [u["tarih"] for u in uyg] == ["2026-10-15", "2026-11-20"]
    assert (p.quantity, p.entry_price, p.stop) == (60, pytest.approx(100.0), pytest.approx(90.0))
    assert p.bolunme_uygulanan == "2026-11-20"
    assert B.acik_pozisyon_bolunmeleri(_pmgr(p), date(2026, 12, 8), getir=lambda s: liste) == []   # tekrar yok


def test_175_yalniz_son_uygulanandan_sonrakiler():
    p = _poz(uygulanan="2026-10-15")
    p.quantity, p.entry_price = 30, 200.0                               # 3:1 zaten uygulanmış
    uyg = B.acik_pozisyon_bolunmeleri(_pmgr(p), date(2026, 12, 8),
                                      getir=lambda s: [(date(2026, 10, 15), 3.0), (date(2026, 11, 20), 2.0)])
    assert [u["tarih"] for u in uyg] == ["2026-11-20"] and (p.quantity, p.entry_price) == (60, pytest.approx(100.0))


def test_175_gelecek_duyuru_gecmis_bolunmeyi_gizlemez():
    p = _poz()
    uyg = B.acik_pozisyon_bolunmeleri(_pmgr(p), date(2026, 12, 8),
                                      getir=lambda s: [(date(2026, 11, 20), 2.0), (date(2026, 12, 15), 4.0)])
    assert [u["tarih"] for u in uyg] == ["2026-11-20"] and p.quantity == 20   # Tur-174'te "son" = 12-15 → hiçbiri


def test_175_ana_dongu_toplu_kaynagi_kullanir():
    from nihai.execution import main as M
    src = inspect.getsource(M._bolunme_kontrol)
    assert "bolunme.bolunmeler_toplu(adaylar, now_et_naive().date())" in src and "son_bolunme" not in src
