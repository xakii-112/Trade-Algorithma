"""Tur-58 — hub köprüsü: `/asset_flags` yolu.

(MainHub kopyası ve onun sürüklenme kapısı 2026-12-16'da kaldırıldı; canlı hub yalnız
`nihai.data.hub_server`.)

**`asset_flags` hub üzerinden okunamıyordu.** `DATA_PROVIDER=hub` iken zincirde bu
   metodu taşıyan hiçbir düğüm yoktu → modül yedeği her tüketici süreçte AYRI bir Alpaca
   trading istemcisi kuruyordu (hub'ın tek-upstream amacının delinmesi). Uç + istemci
   metodu eklendi; buradaki testler yolun uçtan uca çalıştığını VE ölçüm-yokluğu
   sözleşmesinin (None ≠ False) korunduğunu doğrular.
"""
from __future__ import annotations

import pytest

from nihai.data import data_provider as dp


def test_hub_server_asset_flags_ucunu_sunuyor():
    """Kanonik hub (`nihai.data.hub_server`) `/asset_flags` ucunu sunmalı."""
    from pathlib import Path
    s = (Path(__file__).resolve().parents[1] / "nihai" / "data" / "hub_server.py").read_text(encoding="utf-8")
    assert '@app.get("/asset_flags")' in s


# --------------------------------------------------------------------------
# 2) hub üzerinden asset_flags
# --------------------------------------------------------------------------
class _FakeResp:
    def __init__(self, payload):
        self._p = payload

    def json(self):
        return self._p


def _hub(monkeypatch, payload, calls=None):
    h = dp.HubProvider.__new__(dp.HubProvider)      # __init__ httpx istemcisi kurar
    h.base_url = "http://test"
    h.timeout = 1.0

    def fake_get(path, params):
        if calls is not None:
            calls.append((path, params))
        return payload
    h._get = fake_get                                # type: ignore[method-assign]
    return h


def test_hub_asset_flags_ucu_cagriliyor(monkeypatch):
    calls: list = []
    h = _hub(monkeypatch, _FakeResp({"symbol": "AAPL", "shortable": True}), calls)
    assert h.asset_flags("aapl") == {"symbol": "AAPL", "shortable": True}
    assert calls == [("/asset_flags", {"symbol": "AAPL"})]


def test_hub_asset_flags_bos_govde_none(monkeypatch):
    """Hub `{}` döndürürse cevap None'dır — boş sözlük "satılabilir DEĞİL" demek değildir."""
    assert _hub(monkeypatch, _FakeResp({}), None).asset_flags("AAPL") is None


def test_hub_asset_flags_kesici_acikken_none(monkeypatch):
    assert _hub(monkeypatch, None, None).asset_flags("AAPL") is None


def test_hub_asset_flags_bozuk_json_none(monkeypatch):
    class _Bad:
        def json(self):
            raise ValueError("bozuk")
    assert _hub(monkeypatch, _Bad(), None).asset_flags("AAPL") is None


# --------------------------------------------------------------------------
# 3) zincir gezintisi: ölçüm YOKLUĞU aramayı bitirmemeli
# --------------------------------------------------------------------------
class _Nothing:
    """Metodu var ama ölçemiyor (hub kapalı) — zincir DEVAM etmeli."""
    def asset_flags(self, symbol):
        return None


class _Knows:
    def asset_flags(self, symbol):
        return {"symbol": symbol, "shortable": False, "easy_to_borrow": False}


class _Wrap:
    def __init__(self, inner):
        self.inner = inner


class _WrapChain:
    """dış düğüm ölçemiyor, iç düğüm biliyor."""
    def __init__(self):
        self.inner = _Knows()

    def asset_flags(self, symbol):
        return None


def test_zincir_bos_cevapta_devam_eder(monkeypatch):
    """Tur-58 regresyon kilidi: bir uç EKLEMEK mevcut bir yolu kapatmamalı.

    Eski kural "metodu taşıyan İLK düğümün cevabını döndür" idi; HubProvider bu metodu
    kazanınca hub kapalıyken (None) modül-düzeyi Alpaca yedeği ERİŞİLEMEZ oluyordu."""
    monkeypatch.setattr(dp, "_FLAG_PROVIDER", None, raising=False)
    got = dp.asset_flags("AAPL", _Wrap(_Knows()))
    assert got is not None and got["symbol"] == "AAPL"

    # ölçemeyen düğüm zinciri BİTİRMEZ → içteki bilen düğüme ulaşılır
    got2 = dp.asset_flags("MSFT", _WrapChain())
    assert got2 is not None and got2["symbol"] == "MSFT"


def test_hicbiri_bilmiyorsa_none(monkeypatch):
    """Anahtarsız ortamda dürüst cevap None'dır — False (= "satılamaz") DEĞİL."""
    # Yedek sağlayıcı ENJEKTE edilir: gerçek AlpacaProvider kurmak testi ağa çıkarırdı
    # (anahtar .env'den geliyor) ve hermetiklik kuralını bozardı.
    monkeypatch.setattr(dp, "_FLAG_PROVIDER", _Nothing(), raising=False)
    assert dp.asset_flags("AAPL", _Wrap(_Nothing())) is None
