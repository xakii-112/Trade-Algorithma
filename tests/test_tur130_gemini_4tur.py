"""Tur-130 — Gemini'nin 1 Aralık "3. nesil düşmanca" denetiminin doğrulanıp düzeltilen bulguları (BULGU-130-x).

Her test, Gemini'nin minimal yeniden üretimini (ya da bağımsız bir başvuruyu) DÜZELTME SONRASI davranışa bağlar;
Gemini'nin ikinci incelemesinin bulduğu 6 hata da burada kilitli. Ağ yok; yan etkili dosyalar tmp_path altında.
"""
from __future__ import annotations

import io
import json
import math
import pickle
import tempfile
import threading
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from nihai.config import CONFIG
from nihai.risk.position_manager import PositionManager
from nihai.risk.risk_manager import PortfolioState, RiskManager, VirtualPosition
from nihai.signals.strategy import Signal, SignalAction


def _bayrak(monkeypatch, **alanlar):
    import dataclasses

    from nihai.risk import risk_manager as rmod
    yeni = dataclasses.replace(CONFIG, portfolio=dataclasses.replace(CONFIG.portfolio, **alanlar))
    monkeypatch.setattr(rmod, "CONFIG", yeni)


def _s(x: str) -> bytes:
    b = x.encode()
    return b"\x8c" + bytes([len(b)]) + b


# =========================================================================== C çekirdeği + quant
def test_130_1_garch_suz_boyut_ve_var0():
    from nihai import native
    with pytest.raises(ValueError):
        native.garch_suz("egarch", np.array([0.1, 0.2]), np.array([0.0]), 1.0)      # eskiden C 32 bayt okuyordu
    with pytest.raises(ValueError):
        native.garch_suz_py("egarch", np.array([0.1, 0.2]), np.array([0.0]), 1.0)
    assert native.garch_suz("garch", np.array([0.1]), np.array([2.0, 0.1, 0.5]), -1.0) is None
    assert native.garch_nll_grad_py("egarch", np.array([1.0]), np.array([0.0, 0.1, 0.0, 0.9]), 0.0) is None


def test_130_2_nan_gradyan_dejenere_ve_egarch_ceza_reddi():
    from scipy.optimize import minimize

    from nihai import native
    from nihai.ai import quant_math as qm
    eps = np.ones(1500) * 1.2
    th = np.array([-2.0 * (1.2 - native.EABS_Z), 2.0, 0.0, -0.95])
    assert native.garch_nll_grad("egarch", eps, th, 1.0) is None
    assert native.garch_nll_grad_py("egarch", eps, th, 1.0) is None
    res = minimize(qm._egarch_nll_jac, th, args=(eps,), jac=True, method="L-BFGS-B",
                   bounds=[(-5, 5), (-2, 2), (-2, 2), (-0.999, 0.999)])
    assert res.fun >= 1e9                                     # ceza → egarch_fit bu sonucu kabul ETMEZ


def test_130_2b_s2_alt_tasmasi_sonlu_ve_c_py_esit():
    from nihai import native
    eps2, th2 = np.array([0.0, 0.0, 0.0, 1e-100]), np.array([1e-200, 0.0, 0.5])
    c = native.garch_nll_grad("garch", eps2, th2, 1e-200)
    p = native.garch_nll_grad_py("garch", eps2, th2, 1e-200)
    assert c is not None and p is not None and np.all(np.isfinite(c[1]))
    assert c[0] == p[0] and np.array_equal(c[1], p[1])


def test_130_3_egarch_kirpma_inf_maskelemez():
    from nihai import native
    assert native.garch_suz("egarch", np.array([np.inf, 1.0, 1.0]), np.array([0.0, 1.0, 0.5, 0.5]), 1.0) is None
    assert native.garch_nll_grad("egarch", np.array([0.5, -0.3, 0.2, -0.1]),
                                 np.array([np.inf, 0.1, 0.0, 0.9]), 1.0) is None
    # Python yedeği AYRICA (DLL varken sarmalayıcı onu hiç çağırmaz; mutasyon 3 bu yüzden kaçıyordu)
    assert native.garch_suz_py("egarch", np.array([np.inf, 1.0, 1.0]), np.array([0.0, 1.0, 0.5, 0.5]), 1.0) is None
    assert native.garch_nll_grad_py("egarch", np.array([0.5, -0.3, 0.2, -0.1]),
                                    np.array([np.inf, 0.1, 0.0, 0.9]), 1.0) is None


def test_130_4_z2_son_250_gunde_ve_a_sifir():
    from nihai.ai import risk_geritest as rg
    rng = np.random.default_rng(42)
    n = 2000
    sig = np.exp(rng.normal(-4.5, 0.3, n))
    r = sig * rng.standard_normal(n)
    var, es = rg._gauss_var_es(np.zeros(n), sig, 0.025)
    z = rg.acerbi_szekely_z2(r, var, es)
    assert z["n"] == 250 and z["n_tum"] == n and z["bolge"] is not None
    kisa = rg.acerbi_szekely_z2(r[:100], var[:100], es[:100])
    assert kisa["bolge"] is None and kisa["z2"] is not None             # T<250: eşik kalibre değil
    assert rg.acerbi_szekely_z2(np.zeros(50), np.ones(50), np.ones(50), a=0.0) is None


def test_130_5_mcs_var0_dominasyon_ve_alfa_bagimsiz():
    from nihai.ai import risk_geritest as rg
    m = rg.model_guven_kumesi(np.column_stack([np.zeros(200), np.full(200, 100.0)]), ["A", "B"])
    assert m["p"] == {"B": 0.0, "A": 1.0} and m["kume"] == ["A"]
    rng = np.random.default_rng(42)
    base = rng.normal(1.0, 1.0, 500)
    L3 = np.column_stack([base, base + rng.normal(0.01, 0.4, 500), base + rng.normal(0.035, 0.4, 500)])
    p05 = rg.model_guven_kumesi(L3, ["A", "B", "C"], alfa=0.05)["p"]
    p10 = rg.model_guven_kumesi(L3, ["A", "B", "C"], alfa=0.10)["p"]
    assert p05 == p10 and max(p05.values()) == 1.0                      # HLN: p alfa'dan bağımsız, en iyi p = 1
    tumu_nan = np.column_stack([L3, np.full(500, np.nan)])
    m4 = rg.model_guven_kumesi(tumu_nan, ["A", "B", "C", "D"])
    assert m4 is not None and m4["dusen"] == ["D"]


def test_130_6_carr_madan_kucuk_alfa_gil_pelaez_basvurusu():
    from scipy import integrate

    from nihai.ai import advanced_math as am
    p = {"kappa": 1.0, "theta": 0.04, "sigma": 2.0, "rho": 0.5, "v0": 0.04}

    def gp(K):
        phi = lambda u: complex(am.heston_charfn(u, p, 100.0, 0.0, 2.0))  # noqa: E731
        lk = math.log(K)
        f2 = lambda u: (np.exp(-1j * u * lk) * phi(u) / (1j * u)).real  # noqa: E731
        f1 = lambda u: (np.exp(-1j * u * lk) * phi(u - 1j) / (1j * u * phi(-1j))).real  # noqa: E731
        P2 = 0.5 + integrate.quad(f2, 1e-10, 500, limit=2000)[0] / math.pi
        P1 = 0.5 + integrate.quad(f1, 1e-10, 500, limit=2000)[0] / math.pi
        return 100.0 * P1 - K * P2
    Ks = [50.0, 70.0, 100.0, 120.0]
    px = am.carr_madan_fft_price(100.0, Ks, 0.0, 2.0, p)
    assert px[0] >= 50.0 and px[1] >= 30.0                              # içsel değerin altında DEĞİL
    assert np.allclose(px, [gp(K) for K in Ks], atol=2e-3)
    assert am.carr_madan_fft_price(100.0, Ks, 0.0, 2.0, p, alpha=1e-6) is None   # 2³⁴ ızgara yerine None


def test_130_7_hawkes_dilimleri_borsa_saatinde():
    from nihai.web import api_quant as aq
    dates_et = [pd.Timestamp(d.year, d.month, d.day, h, 30, tz="America/New_York")
                for d in pd.bdate_range("2025-01-02", "2025-10-31") for h in range(9, 16)]
    idx = pd.DatetimeIndex(dates_et).tz_convert("UTC").tz_localize(None)
    rng = np.random.default_rng(129)
    acilis = np.array([d.hour == 9 for d in dates_et])
    kis = np.array([d.dst().total_seconds() == 0 for d in dates_et])
    r = rng.standard_normal(len(dates_et)) * np.where(acilis, 0.006, 0.002)
    olay = np.array(aq._hawkes_blok(r, [str(x)[:19] for x in idx], "1h")["olay_bar"])
    kis_orani = np.isin(olay, np.flatnonzero(kis & acilis)).mean() if olay.size else 0.0
    assert np.isin(olay, np.flatnonzero(kis & acilis)).sum() <= 3 and kis_orani < 0.2   # eskiden 11/47


def test_130_8_hawkes_eszamanli_olcek_ve_poisson_alt_siniri():
    from nihai.ai import advanced_math as am
    assert am.hawkes_fit([1.0, 1.0, 2.0, 2.0, 5.0, 10.0, 20.0, 30.0], 40.0) is None
    cl = np.concatenate([c + np.arange(6) * 10.0 for c in [100, 400, 700, 1000, 1300]])
    fit = am.hawkes_fit(cl, 1500.0)
    ll_p = cl.size * math.log(cl.size / 1500.0) - cl.size
    assert fit["branching"] > 0.5 and 2 * (fit["loglik"] - ll_p) > 26.5            # eskiden 0 / LR<0
    duz = np.linspace(10.0, 1490.0, 30)
    f2 = am.hawkes_fit(duz, 1500.0)
    assert f2["loglik"] >= duz.size * math.log(duz.size / 1500.0) - duz.size - 1e-9
    # Alt sınırın KENDİSİ: her başlangıç Poisson'dan kötü bir yerel noktaya takılırsa kapalı form döner
    from types import SimpleNamespace
    kotu = np.array([duz.size / 1500.0 * 0.1, 0.001, 1.0])
    takili = SimpleNamespace(x=kotu, fun=float(am._hawkes_neg_loglik(kotu, np.sort(duz), 1500.0)), success=True)
    orj = am.minimize
    try:
        am.minimize = lambda *a, **k: takili
        f3 = am.hawkes_fit(duz, 1500.0)
    finally:
        am.minimize = orj
    assert f3["alpha"] == 0.0 and f3["loglik"] == pytest.approx(duz.size * math.log(duz.size / 1500.0) - duz.size)


def test_130_9_parcacik_filtresi_sicramada_donmaz():
    from nihai.ai import advanced_math as am
    rng = np.random.default_rng(1)
    y = np.concatenate([rng.normal(0.0, 0.01, 20), np.full(30, 1.0)])
    fm = am.particle_filter_light(y, n_particles=500, seed=42)["filtered_mean"]
    assert fm[-1] > 0.2 and fm[-1] > fm[25] > fm[20]                     # eskiden −0,002'de donuk


def test_130_11_bitisik_kuyruk_durdurmada_gecmisi_silmez():
    from nihai.web import api_quant as aq
    d1 = pd.bdate_range("2021-01-04", periods=980)
    d2 = pd.bdate_range(d1[-1] + pd.Timedelta(days=14), periods=20)
    df = pd.DataFrame({"close": np.linspace(100, 110, 1000)}, index=d1.append(d2))
    assert aq._bitisik_kuyruk(df, "1d")[1] == 0                          # 14 günlük durdurma: geçmiş KORUNUR
    tek = pd.DatetimeIndex([pd.Timestamp("2018-11-01")]).append(pd.bdate_range("2020-07-27", periods=500))
    assert aq._bitisik_kuyruk(pd.DataFrame({"close": np.ones(501)}, index=tek), "1d")[1] == 1
    delik = pd.bdate_range("2015-01-02", periods=300).append(pd.bdate_range("2017-01-03", periods=600))
    assert aq._bitisik_kuyruk(pd.DataFrame({"close": np.ones(900)}, index=delik), "1d")[1] == 300


def test_130_12_risk_geritest_kenarlari():
    from nihai.ai import risk_geritest as rg
    assert rg.christoffersen(np.array([0, 0, 1, 0, 0]), p=1.5) is None
    assert rg.basel_trafik(np.zeros(10), 0.01, n_son=0) is None
    assert rg.basel_trafik(np.zeros(10), 1.5) is None
    q = rg.kayiplar(np.array([0.01, 0.02]), np.array([1e-320, 1e-4]))["qlike"]
    assert np.isnan(q[0]) and np.isfinite(q[1])


# =========================================================================== güvenlik
@pytest.mark.parametrize("yol,qs", [("/api/tearsheet", b"refresh=t"), ("/api/telegram/status", b"probe=y"),
                                    ("/api/predictions/accuracy", b"resolve=T"), ("/api/forward-test", b"resolve=true"),
                                    ("/api/ai/brief", b"refresh=1"), ("/api/system/watchdogs", b""),
                                    ("/api/quant/dispersion", b"fetch=Y")])
def test_130_13_get_yan_etkisi_pydantic_dogrularini_ve_yeni_uclari_yakalar(yol, qs):
    from starlette.requests import Request

    import nihai.web.web_dashboard as wd
    req = Request({"type": "http", "method": "GET", "path": yol, "query_string": qs, "headers": []})
    assert wd._get_yan_etkili(req) is True
    yanlis = Request({"type": "http", "method": "GET", "path": "/api/tearsheet", "query_string": b"refresh=f",
                      "headers": []})
    assert wd._get_yan_etkili(yanlis) is False


@pytest.mark.parametrize("mod,ad", [("sklearn.datasets._base", "os.system"), ("numpy.f2py.f2py2e", "os.system"),
                                    ("builtins", "getattr"), ("builtins", "eval"), ("os", "system"),
                                    ("sklearn.pipeline", "os.system")])
def test_130_15_kisitli_unpickler_kesin_liste(mod, ad, tmp_path):
    from nihai.ai import models as M
    X = np.random.default_rng(0).normal(size=(200, 5))
    y = (X[:, 0] > 0).astype(int)
    m = M.CapacityModel(tier="logistic", feature_names=[f"f{i}" for i in range(5)], seed=1).fit(X, y)
    m.save(tmp_path / "m")
    (tmp_path / "m.pkl").write_bytes(b"\x80\x04" + _s(mod) + _s(ad) + b"\x93" + _s("echo PWNED") + b"\x85R.")
    assert M.CapacityModel.load(tmp_path / "m") is None


def test_130_15b_dort_katman_yine_yuklenir(tmp_path):
    from nihai.ai import models as M
    X = np.random.default_rng(3).normal(size=(300, 5))
    y = (X[:, 0] > 0).astype(int)
    for tier in ("logistic", "elasticnet", "gbm_small", "mlp"):
        m = M.CapacityModel(tier=tier, feature_names=[f"f{i}" for i in range(5)], seed=1).fit(X, y)
        m.save(tmp_path / tier)
        y2 = M.CapacityModel.load(tmp_path / tier)
        assert y2 is not None and np.allclose(y2.predict_proba(X), m.predict_proba(X)), tier


def test_130_16_registry_yol_gecisi(tmp_path):
    from nihai.ai import registry
    dis = tmp_path / "dis"
    dis.mkdir()
    (dis / "card.json").write_text(json.dumps({"hash": "x"}), encoding="utf-8")
    base = tmp_path / "modeller"
    base.mkdir()
    for kotu in ("../dis", str(dis), "a/b", ".."):
        assert registry.get_card(kotu, base) is None
        assert registry.deprecate(kotu, "neden", base) is None
    assert json.loads((dis / "card.json").read_text(encoding="utf-8")) == {"hash": "x"}   # üstüne YAZILMADI
    (base / "card.json").write_text(json.dumps({"hash": "taban"}), encoding="utf-8")
    assert registry.get_card("a/..", base) is None                       # taban içinde kalsa da TEK bileşen değil


def test_130_17_strike_nan_ve_boyut_araci_nan():
    from fastapi.testclient import TestClient

    import nihai.web.web_dashboard as wd
    c = TestClient(wd.app)
    govde = ('{"symbol":"AAPL","asset_type":"option","side":"LONG","quantity":1,"price":5.0,"stop":1.0,'
             '"target":10.0,"option_type":"c","strike":NaN,"expiry":"2026-12-18"}')
    r = c.post("/api/open-position", content=govde, headers={"Content-Type": "application/json"})
    assert r.status_code in (400, 422)
    from nihai.web.api_extra import SizeRequest, tools_position_size
    assert tools_position_size(SizeRequest(entry=float("nan"), stop=95.0))["ok"] is False


def test_130_18_telegram_markdown_hatasinda_duz_metin_yedegi(monkeypatch):
    from nihai.notifier import telegram_bot as tb
    gonderilen = []

    class _Yanit:
        def __init__(self, kod, govde):
            self.status_code, self._g = kod, govde

        def json(self):
            return self._g

    class _Istemci:
        def post(self, url, json=None, data=None, files=None, timeout=None):
            gonderilen.append(json or data)
            if (json or data).get("parse_mode") == "Markdown":
                return _Yanit(400, {"ok": False, "description": "Bad Request: can't parse entities"})
            return _Yanit(200, {"ok": True})
    monkeypatch.setattr(tb, "_http", lambda: _Istemci())
    assert tb._post("Bilinmeyen komut: /foo\\_bar KAPI_GECILEMEDI") is True
    assert "parse_mode" not in gonderilen[-1] and "\\_" not in gonderilen[-1]["text"]
    assert tb.md_kac("C:\\x_y") == "C:\\x\\_y"                           # ters bölü kaçışlanmaz


def test_130_20_audit_zinciri_okuma_hatasinda_catallanmaz(tmp_path):
    from nihai import audit_chain as ac
    p = tmp_path / "z.jsonl"
    for i in range(3):
        ac.append({"i": i}, p)
    with patch("nihai.atomic_io.Path.open", side_effect=PermissionError("kilit")):
        with pytest.raises(ac._ZincirOkunamadi) as ei:
            ac.son_halka(p)
        assert isinstance(ei.value.__cause__, PermissionError)          # asıl okuma hatası yutulmadan taşınır
        assert ac.append({"x": 1}, p) is None                            # GENESIS'ten ÇATAL yok
    th = [threading.Thread(target=lambda: [ac.append({"t": 1}, p) for _ in range(15)]) for _ in range(4)]
    [t.start() for t in th]
    [t.join() for t in th]
    v = ac.verify(p)
    assert v["ok"] and v["n"] == 63


def test_130_32_ntp_gecersiz_yanit_olcum_sayilmaz():
    from nihai import audit_chain as ac
    sock = MagicMock()
    sock.recvfrom.return_value = (bytes([0xE4, 0x00]) + b"\x00" * 46, ("1.2.3.4", 123))
    with patch("socket.socket", return_value=sock):
        r = ac.clock_drift()
    assert r["measured"] is False and r["reason"] == "GECERSIZ_NTP_YANITI"


def test_130_60_tail_bos_satirlar_ve_retries0(tmp_path):
    from nihai.atomic_io import atomic_replace, tail_lines
    p = tmp_path / "t.txt"
    p.write_bytes(("\n".join(f"satir{i}" for i in range(500)) + "\n" * 20000).encode())
    assert tail_lines(p, 3) == ["satir497", "satir498", "satir499"]
    s, d = tmp_path / "s.tmp", tmp_path / "d.txt"
    s.write_text("yeni")
    d.write_text("eski")
    atomic_replace(s, d, retries=0)
    assert d.read_text() == "yeni"


def test_130_21_yazma_oturumu_kilidi_kayit_bitene_dek_tutar(monkeypatch, tmp_path):
    import nihai.web.web_dashboard as wd
    from nihai.atomic_io import tek_yazar_kilidi
    from nihai.execution.state import StateStore
    monkeypatch.setattr(wd, "DATA_DIR", tmp_path)
    monkeypatch.setattr(wd, "_CANLI", {})
    monkeypatch.setattr(wd, "StateStore", lambda: StateStore(tmp_path / "state.json"))
    with wd._yazma_oturumu() as (store, _pf, _pm, canli):
        assert canli is False and tek_yazar_kilidi(tmp_path / "main.lock") is None   # kilit TUTULUYOR
        store.save()
    k = tek_yazar_kilidi(tmp_path / "main.lock")
    assert k is not None
    k.close()


def test_130_22_flatten_fiyatlari_yeniden_yuklemede_imzayla_eslesir():
    import copy
    ps = PortfolioState(100_000., 100_000., 100_000.)
    pm = PositionManager(ps, record_logs=False)
    p = pm.open_from_signal(Signal(SignalAction.LONG, "AAA", 100., 90., 130., [], 1., 2.), {"shares": 10},
                            now=datetime(2026, 6, 1, 10, 0), asset_type="stock")
    p.last_mark = 100.0
    q = MagicMock()
    q.get_quote.return_value = MagicMock(last=150.0)
    fiyatlar = PositionManager.acil_fiyatlar(q, [p])
    ps2 = PortfolioState(100_000., 100_000., 100_000., open_positions=[copy.deepcopy(p)])   # diskten yeniden yükleme
    pm2 = PositionManager(ps2, record_logs=False)
    pm2.rehydrate_trackers()
    kapanan = pm2.flatten_all(None, datetime(2026, 6, 1, 12, 0), fiyatlar=fiyatlar)
    assert kapanan and kapanan[0].exit_price > 140.0                     # bayat last_mark (100) DEĞİL


def test_130_25_eslesme_tipi_verilince_tipsiz_pozisyonla_eslesmez():
    import nihai.web.web_dashboard as wd
    a = VirtualPosition("AAA", "option", "LONG", 1, 2.0, date(2026, 6, 1), option_type=None, strike=100.0,
                        expiry="2026-07-17")
    b = VirtualPosition("AAA", "option", "LONG", 1, 2.0, date(2026, 6, 1), option_type="c", strike=105.0,
                        expiry="2026-07-17")
    pf = PortfolioState(1e5, 1e5, 1e5, open_positions=[a, b])
    assert wd._poz_eslesenler(pf, "AAA", "option", None, None, "c") == [b]
    assert len(wd._poz_eslesenler(pf, "AAA", "option", None, None, None)) == 2   # → 409


def test_130_19_hub_nan_kotasyon_ve_lookback():
    from fastapi.testclient import TestClient

    import nihai.data.hub_server as hs
    from nihai.data.data_provider import Quote

    class Stub:
        name = "stub"

        def get_quote(self, s):
            return Quote(s, float("nan"), 100., 100., datetime(2026, 6, 1, 12, 0))

        def get_bars(self, s, iv, lb):
            return pd.DataFrame({"open": range(10), "high": range(10), "low": range(10), "close": range(10),
                                 "volume": 1}, index=pd.date_range("2026-06-01", periods=10, freq="D")).tail(lb)
    with patch.object(hs, "_provider", Stub()):
        tc = TestClient(hs.app, raise_server_exceptions=False)
        r = tc.get("/quote?symbol=AAPL")
        assert r.status_code == 200 and r.json()["bid"] is None
        assert tc.get("/bars?symbol=AAPL&interval=1d&lookback=-5").status_code == 422
        assert tc.get("/bars?symbol=AAPL&interval=1d&lookback=5").status_code == 200


# =========================================================================== AI / ML
def test_130_29_data_health_olumcul_karantina_ve_takvim():
    from nihai.ai import data_health as dh
    for seri in ([float("inf")] * 30, [float("nan")] * 30, [-10.0] * 30):
        assert dh.health_check(pd.DataFrame({"close": seri}))["quarantine"] is True
    son_bozuk = pd.DataFrame({"close": list(np.linspace(100, 110, 59)) + [float("nan")]})
    assert dh.health_check(son_bozuk)["quarantine"] is True
    idx = pd.DatetimeIndex([d for d in pd.bdate_range("2025-11-20", "2025-12-05") if d != pd.Timestamp("2025-11-27")])
    n, _ = dh._missing_bar_count(idx)                                    # Şükran Günü tatildir, eksik değil
    assert n == 0
    assert dh._missing_bar_count(idx.drop(idx[3]))[0] == 1


def test_130_29b_jump_detect_indeksleri_maskeye_cevrilir(monkeypatch):
    from nihai.ai import data_health as dh
    lr = np.random.default_rng(0).normal(0, 0.01, 40)
    monkeypatch.setattr(dh, "_lazy_jump_detect", lambda: (lambda x: np.arange(x.size)))
    assert dh._bipower_jump_flags(lr).all()                              # eskiden 0. bar False


def test_130_30_ig_tahmin_yolunu_izler_ve_conformal():
    from nihai.ai import explain
    from nihai.ai.neural import NeuralCapacity
    X = np.random.default_rng(0).normal(1000.0, 50.0, size=(80, 4))
    nc = NeuralCapacity("deep_mlp", ["f0", "f1", "f2", "f3"], seed=42).fit(
        X, (X[:, 0] > 1000).astype(int), max_epochs=5, calibrate=True)
    ig = explain.integrated_gradients(nc, X[0], steps=20)
    assert ig["input_output"] == pytest.approx(float(nc.predict_proba(X[:1])[0]), abs=1e-4)
    assert float(nc.ood_zmax(np.array([[float("inf"), 1000.0, 1000.0, 1000.0]]))[0]) == math.inf
    assert explain.conformal_interval(1.5, {"q_hat": 0.1}) is None
    assert explain.conformal_interval(float("inf"), {"q_hat": 0.1}) is None
    assert explain.conformal_interval(0.95, {"q_hat": 0.1}) == (0.85, 1.0)


def test_130_31_episode_resolver_kapanmis_bar_ve_ufuk():
    from nihai.ai import episode_resolver as er
    idx = pd.to_datetime(["2026-09-14 04:00:00+00:00", "2026-09-15 04:00:00+00:00", "2026-09-16 04:00:00+00:00"])
    df = pd.DataFrame({"close": [100.0, 120.0, 126.0]}, index=idx)
    sabah = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)                     # 10:00 ET
    assert er._forward_return(df, sabah, 1)[1].startswith("2026-09-14")  # 6 saat sonraki kapanış DEĞİL
    assert er._forward_return(df, datetime(2026, 9, 15, 21, 0, tzinfo=UTC), 1)[1].startswith("2026-09-15")
    assert er._forward_return(df, sabah, -1) is None and er._forward_return(df, sabah, 0) is None
    assert er._forward_return(df, datetime(2026, 9, 15, 14, 0), 1) is not None   # saat dilimsiz = UTC
    yarim = pd.to_datetime(["2025-11-26 05:00:00+00:00", "2025-11-28 05:00:00+00:00", "2025-12-01 05:00:00+00:00"])
    dy = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=yarim)
    ogleden_sonra = datetime(2025, 11, 28, 19, 30, tzinfo=UTC)          # 14:30 ET, yarım gün (13:00 kapanış)
    assert er._forward_return(dy, ogleden_sonra, 1)[1].startswith("2025-11-28")


def test_130_31b_olgunlasmamis_epizotlar_olgunlari_ac_birakmaz(monkeypatch):
    from nihai.ai import episode_resolver as er
    from nihai.ai import episodic
    simdi = datetime(2026, 11, 30, 18, 0, tzinfo=UTC)
    monkeypatch.setattr(er, "_utc_now", lambda: simdi)
    eps = [episodic.Episode(f"y{i}", (simdi - timedelta(hours=i)).isoformat(), "ai_decision", "AAA", {"a": 1.0})
           for i in range(400)]
    eps += [episodic.Episode("eski", (simdi - timedelta(days=20)).isoformat(), "ai_decision", "AAA", {"a": 1.0})]
    monkeypatch.setattr(episodic, "recent_episodes", lambda **k: eps)
    goren = []

    class P:
        def get_bars(self, s, iv, lookback_bars=0):
            goren.append(s)
            return pd.DataFrame({"close": np.linspace(100, 110, 60)},
                                index=pd.date_range("2026-10-01 04:00", periods=60, freq="D", tz="UTC"))
    cozulen: list[str] = []
    monkeypatch.setattr(episodic, "resolve_episode", lambda i, o: cozulen.append(i) or True)
    out = er.resolve_pending(horizon_bars=5, max_episodes=300, provider=P())
    # olgunluk 5·7/5+1 = 8 gün: i < 192 saat olgun DEĞİL (bar çekilmeden bekler) → aday = 208 + eski = 209
    assert out["aday"] == 209 and out["bekleyen"] >= 192 and out["cozulen"] >= 1
    cozulen.clear()
    out2 = er.resolve_pending(horizon_bars=5, max_episodes=50, provider=P())
    assert out2["aday"] == 50 and "eski" in cozulen                     # olgunların EN ESKİLERİ alınır


def test_130_33_kosinus_cusum_ve_birlestirme_anahtari(tmp_path, monkeypatch):
    from nihai.ai import consolidate, episodic
    from nihai.ai.econophysics import cusum_filter
    logp = np.cumsum(np.full(50, 0.01))
    # Tur-167: Tur-166 (12O-8) tam doğrusal rampada (artış std'si yalnız yuvarlama artığı) veriye göre eşiği TANIMSIZ sayıp
    # None döner; yön anlamı açık eşikle sınanır.
    assert cusum_filter(logp) is None
    assert set(cusum_filter(logp, threshold=0.02)["directions"].tolist()) == {1}         # düzey: yalnız yukarı olaylar
    import inspect

    from nihai.ai import observatory
    assert "cusum_filter(logp)" in inspect.getsource(observatory)
    eps = ([episodic.Episode(f"a{i}", "2026-11-01T00:00:00+00:00", "ai_decision", "AAPL",
                             {"f1": 10.0, "f2": 10.0, "f3": 10.0}, tags=["s", "abstain"]) for i in range(5)]
           + [episodic.Episode(f"b{i}", "2026-11-01T00:00:00+00:00", "ai_decision", "MSFT",
                               {"f1": -10.0, "f2": -10.0, "f3": -10.0}, tags=["s", "abstain"]) for i in range(5)])
    kumeler = consolidate._cluster_episodes(eps)
    anahtar = {consolidate._idempotency_key(consolidate._summarize_cluster(c, "x")) for c in kumeler}
    assert len(kumeler) == 2 and len(anahtar) == 2


def test_130_28_kirpma_epizot_grubunu_birlikte_tutar(tmp_path, monkeypatch):
    from nihai.ai import episodic
    monkeypatch.setattr(episodic, "EPISODES_FILE", tmp_path / "e.jsonl")
    monkeypatch.setattr(episodic, "MAX_BYTES", 10)
    monkeypatch.setattr(episodic, "KEEP_LINES", 3)
    simdi = datetime.now(UTC)
    # e1 ESKİ (unutma skoru düşük) ve çözümü dosyanın SONUNDA: satır satır sıralamada sınır ikisinin arasına düşer
    satirlar = [json.dumps({"id": "e1", "ts": (simdi - timedelta(days=90)).isoformat(), "kind": "k", "tags": [],
                            "features": {}, "summary": "e1", "outcome": None}),
                json.dumps({"id": "e2", "ts": simdi.isoformat(), "kind": "k", "tags": [], "features": {},
                            "summary": "e2", "outcome": None}),
                json.dumps({"id": "e3", "ts": simdi.isoformat(), "kind": "k", "tags": [], "features": {},
                            "summary": "e3", "outcome": None}),
                json.dumps({"resolution_of": "e1", "outcome": {"win": True}})]
    episodic.EPISODES_FILE.write_text("\n".join(satirlar) + "\n", encoding="utf-8")
    episodic._maybe_trim()
    kalan = [json.loads(x) for x in episodic.EPISODES_FILE.read_text(encoding="utf-8").splitlines()]
    cozum = [r for r in kalan if "resolution_of" in r]
    idler = {r.get("id") for r in kalan}
    assert all(r["resolution_of"] in idler for r in cozum)               # YETİM çözüm yok


def test_130_23_deadman_kanit_yok_saglikli_degil(monkeypatch, tmp_path):
    from nihai.notifier import deadman as dm
    monkeypatch.setattr(dm, "_market_open", lambda: True)
    # Tur-131: seans-açılış kırpması (Tur-130 BULGU-130-23) GERÇEK saati okur; seans öncesi koşuda 0 dk verip
    # bayat dosyayı gizliyordu (duvar saatine bağlı test). Açık seans varsayımıyla tutarlı: kırpma yok.
    monkeypatch.setattr(dm, "_seans_acilisindan_dk", lambda: None)
    monkeypatch.setattr(dm, "_proje_kapali", lambda *a: False)
    r = dm.check(data_dir=tmp_path, log_dir=tmp_path)
    assert r["verdict"] == "KANIT_YOK" and r["stale"] == []


def test_130_38_reasoner_saat_dilimi_ve_inf():
    from nihai.ai import reasoner
    assert reasoner._i("inf") is None
    reasoner._dikkat_lines({"history_last_run_at": "2026-11-20T12:00:00+00:00"}, None, datetime.now())


def test_130_40_text_intel():
    from nihai.ai import text_intel as ti
    assert ti.tone_score("Company reports 'strong' 'growth'")["positive"] > 0
    assert "uncertainty" in ti._parse_llm_fields("TON: pozitif\nBELİRSİZLİK: yüksek")
    z = ti.headline_density({"AAPL": 10, "MSFT": 2, "BAD": float("nan")})
    assert z["AAPL"] > 0 > z["MSFT"] and z["BAD"] == 0.0


def test_130_41_42_deflated_ve_purged():
    from research import deflated, purged_cv
    assert math.isnan(deflated.sharpe_estimator_var(3.0, 50, skew=2.0, kurt=1.5))
    assert math.isnan(deflated.expected_max_sharpe(100, -0.1, 50))
    with pytest.raises(ValueError):
        deflated.wilson_ci(12, 10)
    with pytest.raises(ValueError):
        next(purged_cv.purged_folds(100, 5, embargo=-5))


def test_130_26_gecici_kip_thread_yerel(monkeypatch):
    from nihai.ai import decision
    monkeypatch.setenv("AI_DECISION_MODE", "shadow")
    goren = {}
    with decision.gecici_kip("off"):
        goren["ana"] = decision.resolve_mode()
        t = threading.Thread(target=lambda: goren.__setitem__("diger", decision.resolve_mode()))
        t.start()
        t.join()
    assert goren == {"ana": "off", "diger": "shadow"} and decision.resolve_mode() == "shadow"


def test_130_43_golge_terfi_kume_kesim_ve_aile():
    from research import shadow_promote as sp
    assert sp._cluster({"bar_ts": "2026-11-30 21:30:00"}) == "2026-11-30"   # 16:30 ET → aynı seans günü
    assert sp._cluster({"bar_ts": "2026-12-01 01:00:00"}) == "2026-11-30"   # UTC ertesi gün, ET aynı gün
    satir = [{"bar_ts": f"2026-11-{g:02d} 15:{m:02d}:00"} for g in (2, 3, 4) for m in range(10)]
    is_, oos = sp._split_by_time(satir, 0.45)
    assert {sp._cluster(r) for r in is_}.isdisjoint({sp._cluster(r) for r in oos})
    assert sp._aile_boyu() == sum(1 if s.get("keep_if") else 12 for s in sp.SURFACES)


# =========================================================================== risk / backtest / gölge
def test_130_48_bayrak_acikken_hedge_iki_kapida_da_onaylanir(monkeypatch):
    _bayrak(monkeypatch, tavan_piyasa_degeri=True, max_net_directional_pct=0.75)
    loser = VirtualPosition("AAA", "stock", "LONG", 1000, 100.0, date(2026, 6, 1), stop=95.0, last_mark=50.0,
                            sector="TECH")
    rm = RiskManager(PortfolioState(100_000., 100_000., 100_000., open_positions=[loser]))
    monkeypatch.setattr(rm, "daily_loss_breach", lambda *a, **k: False)     # Tur-204: `.env`siz klonda günlük fren AÇIK
    rc = rm.size_stock(entry=100.0, stop=107.5, sector="FIN", symbol="BBB", side="SHORT")
    assert rc.approved, rc.reason


def test_130_48b_bayrak_kapaliyken_eski_davranis(monkeypatch):
    _bayrak(monkeypatch, tavan_piyasa_degeri=False, max_net_directional_pct=0.75)
    loser = VirtualPosition("AAA", "stock", "LONG", 1000, 100.0, date(2026, 6, 1), stop=95.0, last_mark=50.0,
                            sector="TECH")
    rm = RiskManager(PortfolioState(100_000., 100_000., 100_000., open_positions=[loser]))
    # Tur-131 (BULGU-131-H6, Gemini 4. denetim): bu test eskiden −20.000 $'lık SHORT'un (net uzunu 100k → 80k AZALTAN
    # hedge) reddedildiğini kilitliyordu — yani kusurun fotoğrafıydı. Net yön tavanı artık yalnız aşımı BÜYÜTEN
    # yönde bağlar. Bayrak kapalıyken maliyet tabanı (100k) ölçülür: aynı yönde +20.000 $ → 120k > 75k → red;
    # bayrak açıkken (piyasa değeri 50k + 20k = 70k) geçerdi.
    assert rm.portfolio_caps_breach(0.0, "FIN", new_signed_notional=20_000.0)[1].startswith("NET_DIRECTIONAL")
    assert rm.portfolio_caps_breach(0.0, "FIN", new_signed_notional=-20_000.0)[0] is False


def test_130_47_sert_dusus_durdurmasi_bayrakli(monkeypatch):
    import dataclasses

    from nihai.risk import risk_manager as rmod
    ps = PortfolioState(18_815.0, 1_000_222.0, 18_815.0)
    assert RiskManager(ps)._entry_blocked() is None                      # varsayılan KAPALI (operatör kararı)
    monkeypatch.setattr(rmod, "CONFIG", dataclasses.replace(
        CONFIG, risk=dataclasses.replace(CONFIG.risk, max_drawdown_halt=0.20)))
    assert RiskManager(ps)._entry_blocked() == "MAX_DRAWDOWN_HALT_20%"
    assert RiskManager(PortfolioState(90_000., 100_000., 90_000.))._entry_blocked() is None


def _iki_sembol():
    idx = pd.date_range("2026-01-02", periods=66, freq="B")
    a = pd.DataFrame({"open": 100., "high": 101., "low": 99., "close": 100., "volume": 1e5}, index=idx)
    a.iloc[62] = [100., 115., 99.5, 112., 1e5]
    b = pd.DataFrame({"open": 100., "high": 101., "low": 99., "close": 100., "volume": 1e5}, index=idx)
    b.iloc[63] = [100., 120., 99.5, 118., 1e5]
    return a, b


def test_130_46_portfoy_backtesti_siradan_bagimsiz(monkeypatch):
    from nihai.execution import backtest as bt
    a, b = _iki_sembol()

    def sahte(sym, s, **kw):
        if (sym == "AAA" and len(s) == 61) or (sym == "BBB" and len(s) == 62):
            return Signal(SignalAction.LONG, sym, 100., 95., 110., ["F"], 2., 2.)
        return Signal(SignalAction.WAIT, sym, 100., 0., 0., [], 0., 0.)
    import dataclasses
    monkeypatch.setattr(bt, "CONFIG", dataclasses.replace(
        CONFIG, portfolio=dataclasses.replace(CONFIG.portfolio, max_open_positions=1)))
    from nihai.risk import risk_manager as rmod
    monkeypatch.setattr(rmod, "CONFIG", bt.CONFIG)
    with patch.object(bt, "generate_signal", side_effect=sahte):
        r1 = bt.backtest_portfolio(["AAA", "BBB"], "1d", warmup_bars=60, data={"AAA": a, "BBB": b},
                                   initial_equity=100_000.)
        r2 = bt.backtest_portfolio(["BBB", "AAA"], "1d", warmup_bars=60, data={"BBB": b, "AAA": a},
                                   initial_equity=100_000.)
    assert (r1.trades_count, round(r1.final_equity, 2)) == (r2.trades_count, round(r2.final_equity, 2))

    def ayni_bar(sym, s, **kw):                                          # İKİ sembol AYNI barda, tavan 1
        if len(s) == 61:
            return Signal(SignalAction.LONG, sym, 100., 95., 110. if sym == "AAA" else 104., ["F"], 2., 2.)
        return Signal(SignalAction.WAIT, sym, 100., 0., 0., [], 0., 0.)
    with patch.object(bt, "generate_signal", side_effect=ayni_bar):
        q1 = bt.backtest_portfolio(["AAA", "BBB"], "1d", warmup_bars=60, data={"AAA": a, "BBB": b},
                                   initial_equity=100_000.)
        q2 = bt.backtest_portfolio(["BBB", "AAA"], "1d", warmup_bars=60, data={"BBB": b, "AAA": a},
                                   initial_equity=100_000.)
    assert q1.trades_count == q2.trades_count == 1 and round(q1.final_equity, 2) == round(q2.final_equity, 2)


def test_130_64_degersiz_itfa_tek_bacak_ucret_ve_negatif_fiyat():
    from nihai.risk.risk_manager import OPTION_FEES
    ps = PortfolioState(100_000., 100_000., 100_000.)
    pm = PositionManager(ps, record_logs=False)
    sig = Signal(SignalAction.LONG, "AAPL", 2., 1., 4., [], 1., 2.)
    pos = pm.open_from_signal(sig, {"contracts": 1}, now=datetime(2026, 6, 1, 10, 0), asset_type="option",
                              option_type="c", strike=200., expiry="2026-06-19")
    ce = pm.force_close(pos, 0.0, "DTE_GUARD_NO_QUOTE", datetime(2026, 6, 20, 10, 0))
    assert ce.cost_attribution["fees"] == pytest.approx(sum(OPTION_FEES.values()))
    pos2 = pm.open_from_signal(sig, {"contracts": 1}, now=datetime(2026, 6, 1, 10, 0), asset_type="option",
                               option_type="c", strike=200., expiry="2026-06-19")
    with pytest.raises(ValueError):
        pm.force_close(pos2, -5.0, "BOZUK", datetime(2026, 6, 2, 10, 0))


def test_130_64b_pdt_dolum_gunune_bakar(monkeypatch):
    import dataclasses

    from nihai.risk import position_manager as pmod
    monkeypatch.setattr(pmod, "CONFIG", dataclasses.replace(
        CONFIG, regulation=dataclasses.replace(CONFIG.regulation, pdt_enabled=True)))
    ps = PortfolioState(10_000., 10_000., 10_000.)
    pm = PositionManager(ps, record_logs=False)
    pos = pm.open_from_signal(Signal(SignalAction.LONG, "AAA", 100., 95., 110., [], 1., 2.), {"shares": 1},
                              now=datetime(2026, 6, 1, 15, 30), asset_type="stock")
    pos.dolum_gunu = "2026-06-02"                                       # karar dünün son barı, dolum bugün
    pm.force_close(pos, 96.0, "STOP", datetime(2026, 6, 2, 10, 30))
    assert ps.day_trades_count == 1


def test_130_64c_yeniden_kurulumda_kalici_ilk_stop():
    ps = PortfolioState(1e5, 1e5, 1e5)
    pos = VirtualPosition("AAA", "stock", "LONG", 10, 100.0, datetime(2026, 6, 1, 10, 0), stop=104.0, ilk_stop=95.0,
                          target=120.0, strategy="event_breakout V1")
    ps.open_positions.append(pos)
    pm = PositionManager(ps, record_logs=False)
    pm.rehydrate_trackers()
    t = next(iter(pm._trackers.values()))
    t.update_with_bar(101.0, 99.0, 100.5)
    assert t.initial_stop == 95.0                                        # o anki stop (104) DEĞİL


def test_130_49_opsiyon_zinciri_vade_gunu_ve_bt_end():
    from nihai.data.market_calendar import NYSE
    from nihai.execution.backtest import backtest_option_chain
    sess = NYSE.sessions_in_range("2025-01-02", "2025-06-01")[:72].tz_localize(None)
    df = pd.DataFrame({"open": 100., "high": 101., "low": 99., "close": 100., "volume": 1e6}, index=sess)
    chain = pd.DataFrame([{"date": d, "act_symbol": "SPY", "expiration": sess[71], "strike": 120., "call_put": "Call",
                           "bid": 4.8 if d <= sess[61] else 0.0, "ask": 5.0 if d <= sess[61] else 0.05, "vol": 0.3,
                           "delta": 0.4, "gamma": 0.02, "theta": -0.05, "vega": 0.1} for d in sess[60:]])

    def sig_fn(s, sl, **kw):
        if len(sl) == 61:
            return Signal(SignalAction.LONG, s, 100., 95., 110., ["F"], 2., 2.)
        return Signal(SignalAction.WAIT, s, 100., 0., 0., [], 0., 0.)
    with patch("nihai.execution.backtest.generate_signal", side_effect=sig_fn):
        r = backtest_option_chain("SPY", interval="1d", warmup_bars=60, df=df, chain_df=chain,
                                  initial_equity=100_000.)
    assert r.trades_count == 1 and r.option_data["settled_intrinsic"] == 1
    assert sum(r.trade_pnls) == pytest.approx(r.final_equity - 100_000.)


def test_130_50_golge_sig_o_bar_suresi_ve_yarim_gun():
    from nihai.execution import golge_kasalar as gk
    idx = pd.DatetimeIndex([pd.Timestamp("2026-06-01 13:30"), pd.Timestamp("2026-06-01 14:30")])
    df = pd.DataFrame({"open": [100, 101], "high": [102, 103], "low": [99, 100], "close": [101, 102],
                       "volume": [1000, 1000]}, index=idx)
    assert len(gk.kapali_barlar(df, simdi=datetime(2026, 6, 1, 14, 31, tzinfo=UTC))) == 1   # oluşan 1h bar girmez
    assert gk.bar_suresi(df) == pd.Timedelta(hours=1)
    with tempfile.TemporaryDirectory() as td:
        m = gk.Motor(kok=Path(td), bakiye=100_000.)
        k = m.kasalar["kontrol"]
        q = Signal(SignalAction.LONG, "AAPL", 100., 90., 120., ["Q"], 1., 2., {"strategy": "quant_trend"})
        k.bekleyen["AAPL"] = gk._Emir(q, 1.0, pd.Timestamp("2026-06-01 14:00"))
        m._bar("AAPL", pd.Timestamp("2026-06-01 14:01"), pd.Series({"open": 85., "high": 86., "low": 84., "close": 85.5}))
        assert len(k.portfoy.open_positions) == 1                       # çapalı stop ile AÇILDI


def test_130_61_var_gun_hizasi_ve_mc_nan():
    from nihai.risk.safety import compute_portfolio_var, monte_carlo_var

    class Prov:
        def get_bars(self, sym, iv, lb):
            idx = pd.date_range("2026-06-01", periods=5, freq="D", tz=("UTC" if sym == "A" else None))
            return pd.DataFrame({"close": [100, 105, 100, 105, 100]}, index=idx)
    pa = VirtualPosition("A", "stock", "LONG", 10, 100., date(2026, 6, 1))
    pb = VirtualPosition("B", "stock", "LONG", 10, 100., date(2026, 6, 1))
    assert compute_portfolio_var([pa, pb], Prov(), seed=1)["historical"]["var"]["95"] > 90.0     # eskiden 0
    v = monte_carlo_var(np.array([[0.01, 0.02], [np.nan, 0.01], [-0.01, -0.02], [0.0, 0.01]]), [1000., 1000.],
                        seed=1)
    assert v.var and all(math.isfinite(x) for x in v.var.values())


def test_130_51_tahmin_defteri_nan_pwin_brier_sonlu():
    from nihai.execution.prediction_tracker import report
    rows = [{"hit": "1", "fwd_ret_pct": "1.0", "direction": "+", "confidence": "0.6", "pwin": "0.7",
             "pwin_side": "LONG", "bar_ts": "2026-06-01T14:00:00"},
            {"hit": "0", "fwd_ret_pct": "-1.0", "direction": "+", "confidence": "0.5", "pwin": "nan",
             "pwin_side": "LONG", "bar_ts": "2026-06-01T14:01:00"},
            {"hit": "0", "fwd_ret_pct": "nan", "direction": "+", "confidence": "0.5", "pwin": "0.4",
             "pwin_side": "LONG", "bar_ts": "2026-06-01T14:02:00"}]
    rep = report(rows)
    json.dumps(rep, allow_nan=False)                                    # FastAPI JSON 500 yok


def _xlsx(satir2: str) -> bytes:
    xml = ('<?xml version="1.0" encoding="UTF-8"?>'
           '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
           '<row r="1"><c r="A1" t="inlineStr"><is><t>Name</t></is></c><c r="B1" t="inlineStr"><is><t>Ticker</t></is></c>'
           '<c r="C1" t="inlineStr"><is><t>Identifier</t></is></c><c r="D1" t="inlineStr"><is><t>Weight</t></is></c>'
           '<c r="E1" t="inlineStr"><is><t>Shares Held</t></is></c></row>' + satir2 + '</sheetData></worksheet>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("xl/worksheets/sheet1.xml", xml)
    return buf.getvalue()


def test_130_52_etf_seyrek_hucre_ve_bombalar():
    from nihai.data import etf_holdings as eh
    d = eh.parse_xlsx(_xlsx('<row r="2"><c r="A2" t="inlineStr"><is><t>Apple</t></is></c><c r="B2" t="inlineStr">'
                            '<is><t>AAPL</t></is></c><c r="D2"><v>7.5</v></c><c r="E2"><v>120000000</v></c></row>'))
    assert d.loc[0, "weight"] == pytest.approx(0.075) and d.loc[0, "shares"] == 120_000_000
    bomba = eh.parse_xlsx(_xlsx('<row r="2"><c r="A2" t="inlineStr"><is><t>X</t></is></c><c r="B2" t="inlineStr">'
                                '<is><t>XX</t></is></c><c r="D2"><v>1.0</v></c><c r="ZZZ2"><v>1</v></c></row>'))
    assert bomba is not None and len(bomba) == 1
    assert eh._sutun_indeksi("İ2") is None
    assert eh.holdings("../../x").empty


def test_130_53_54_sharadar_ve_pit_dipnot(monkeypatch):
    from nihai.data import sharadar
    from nihai.data.pit_universe import _geri_sar, _tarih
    tbl = pd.DataFrame([{"ticker": "WINR", "firstpricedate": pd.Timestamp("2015-01-01"), "lastpricedate": pd.NaT,
                         "scalemarketcap": "5 - Large", "isdelisted": "N"},
                        {"ticker": "WINR", "firstpricedate": pd.Timestamp("2015-01-01"), "lastpricedate": pd.NaT,
                         "scalemarketcap": "5 - Large", "isdelisted": "N"}])
    monkeypatch.setattr(sharadar, "tickers_table", lambda: tbl)
    assert sharadar.universe_as_of("2018-01-01") == ["WINR"]            # varsayılan süzgeçsiz + tekil
    chg = pd.DataFrame([{"date": pd.Timestamp("2024-09-23"), "added": "NVDA[3]", "removed": "ENRN[2]"}])
    assert _geri_sar(["NVDA", "AAPL"], chg, "2024-01-01") == ["AAPL", "ENRN"]
    assert _tarih("September 23, 2024[12]") == pd.Timestamp("2024-09-23")


def test_130_56_llm_olay_nan_ve_json_dizi():
    from nihai.data import llm_event as le
    assert le._clamp(float("nan")) == 0.0
    assert le.EventExtract("mna", "bullish", float("nan"), float("nan")).score == 0.0
    assert le._to_extract(le._loads_lenient('[{"event_type": "mna"}]')).event_type == "none"
    with pytest.raises(ValueError):
        le._cache_path("../../x")


def test_130_58_gex_nan_ve_kirpik_bos_artim():
    from nihai.data.orderflow import _HISSE_DEPO, Islemler, gex_flip, hisse_islemleri
    assert gex_flip([90, 95, 100, 105], [-10., 10., float("nan"), 20.], 100.) == pytest.approx(92.5)
    _HISSE_DEPO.clear()
    sayac = [0]

    def cek(s, a, b, f, lim):
        sayac[0] += 1
        if sayac[0] == 1:
            return Islemler(np.array([int(a.timestamp() * 1000) + 1000], dtype=np.int64), np.array([100.]),
                            np.array([50.]))
        return Islemler(np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0), kirpildi=True)
    ta = datetime(2026, 6, 1, 14, 0, tzinfo=UTC)
    hisse_islemleri("CLIP", "iex", ta, ta + timedelta(minutes=10), cek=cek, tazelik_sn=0.0)
    x2, k2 = hisse_islemleri("CLIP", "iex", ta, ta + timedelta(minutes=11), cek=cek, tazelik_sn=0.0)
    _HISSE_DEPO.clear()
    assert x2.t.size == 1 and k2 is True


def test_130_59_watchlist_yeniden_girisli_ve_pin(monkeypatch, tmp_path):
    import nihai.execution.watchlist as wl
    wf = tmp_path / "watchlist.json"
    wf.write_text(json.dumps({"symbols": ["AAA", "BBB"], "meta": {"AAA": {"risk_mult": float("inf")},
                                                                "BBB": {"source": "auto"}},
                              "pins": [], "blocks": []}))
    monkeypatch.setattr(wl, "WATCHLIST_FILE", wf)
    monkeypatch.setattr(wl, "_state", None)
    monkeypatch.setattr(wl, "_stamp", None)
    assert wl.risk_mult("AAA") == 1.0
    wl.add("BBB", pin=True)
    assert wl.current()[0] == "BBB" and wl.meta()["BBB"]["source"] == "manual"
    with wl._transaction(), wl._transaction():
        pass                                                            # Windows'ta eskiden Errno 36


def test_130_62_vergi_ay_sonu_kurali_ve_takvim_gunu(tmp_path):
    from nihai.tax_report import _uzun_vade, build
    assert _uzun_vade(datetime(2023, 2, 28), datetime(2024, 2, 29)) is False
    assert _uzun_vade(datetime(2023, 2, 28), datetime(2024, 3, 1)) is True
    assert _uzun_vade(datetime(2024, 2, 29), datetime(2025, 2, 28)) is False
    assert _uzun_vade(datetime(2024, 2, 29), datetime(2025, 3, 1)) is True
    assert _uzun_vade(datetime(2023, 3, 15), datetime(2024, 3, 15)) is False
    assert _uzun_vade(datetime(2023, 3, 15), datetime(2024, 3, 16)) is True
    p = tmp_path / "t.csv"
    pd.DataFrame([
        {"symbol": "AAPL", "side": "LONG", "asset_type": "stock", "entry_time": "2025-01-01T15:00:00",
         "exit_time": "2026-01-02T10:00:00", "entry_price": 100., "exit_price": 80., "quantity": 10},
        {"symbol": "AAPL", "side": "LONG", "asset_type": "stock", "entry_time": "2026-01-10T10:00:00",
         "exit_time": "2026-01-20T10:00:00", "entry_price": 82., "exit_price": 90., "quantity": 10},
    ]).to_csv(p, index=False)
    rp = build(p, "position")["rows"][0]
    assert rp["holding_days"] == 366 and rp["wash_sale_candidate"] is True


def test_130_63_66_log_retention_ve_observability(tmp_path):
    import nihai.log_retention as lr
    from nihai.observability import RateBudget
    (tmp_path / "decision_log_2026_05_01.txt").write_text("x" * 1000)
    with patch.object(lr, "LOG_DIR", tmp_path), patch("gzip.open", side_effect=PermissionError("kilit")), \
            patch("sys.argv", ["log_retention", "--days", "999", "--compress-days", "7", "--apply"]):
        lr.main()                                                       # eskiden ZeroDivisionError
    rb = RateBudget(limit_per_min=float("nan"), soft_pct=80.0)
    rb._rate = 100.0
    assert rb.throttle_sleep(60.0) == 0.0


def test_130_65_duyarlilik_arsiv_ve_halt():
    from nihai.data.market_structure import halt_or_luld_guard
    from nihai.data.option_archive import read_day, write_rows
    from nihai.data.sentiment import sentiment_signal
    assert sentiment_signal(pd.DataFrame([{"score": 0.8, "n_posts": float("nan")}], index=[date(2026, 6, 1)]),
                            date(2026, 6, 1))[0] == "WAIT"
    assert halt_or_luld_guard(pd.DataFrame({"close": [100., 100., 100., float("nan")],
                                            "volume": [100, 100, 100, 100]}))[0] is True
    with tempfile.TemporaryDirectory() as td:
        yol = write_rows([{"asof": "2026-06-01T10:00:00", "symbol": "SPY", "strike": "500", "cp": "C"}],
                         day=date(2026, 6, 1), out_dir=Path(td))
        with yol.open("ab") as fh:
            fh.write(b"\x1f\x8b\x08\x00\x00\x00\x00\x00")
        assert len(read_day("2026-06-01", out_dir=Path(td))) == 1      # tüm gün kaybolmaz
