"""Tur-109 — canlı mantığın amaca göre denetimi: kaçırılan barlar, kesinti telafisi, gölge koşucunun seans kapısı.

BULGU-109-1: canlı döngü her turda açık pozisyonların YALNIZ SON 1m barını okuyordu. Döngü periyodu 60 sn + iş
süresi (canlı ölçüm, 4.885 tur: medyan 60,39 sn, %99,8'i > 60 sn) → ara sıra bir bar hiç görülmüyor; süreç ya da
hub kapalıyken geçen barlar ise HİÇ işlenmiyordu. 9/12/15 Ekim'deki 9 quant kapanışının hepsi yeniden başlatma /
hub kesintisinden sonraki İLK turda, o anın barının açılışından "GAP_STOP" yazıldı (ASTS: stop 8 Eki'de ~56,19'da
delinmişti, defter 9 Eki 10:10'da 52,30'dan −1,39R yazdı). Artık her pozisyon kendi imlecinden (`son_bar_ts`) sonraki
barları sırayla işler; 1m penceresinin yetmediği tam günler günlük barla telafi edilir.

BULGU-109-2: gölge koşucunun (shadow_runner) seans kapısı yoktu ve görev tetiği yerel saattir → ABD yaz saatinden
çıkınca (1 Kas) her gün ilk koşu seans ÖNCESİNE, son iki seans saati pencere DIŞINA kaydı. Görev artık iki rejimi
birden kapsayan pencereyle kaydedilir ve koşucu `--yalniz-seans` ile seans dışında hiçbir şey yazmaz.
"""
from __future__ import annotations

import ast
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from nihai.execution.concurrency import PORTFOLIO_LOCK
from nihai.risk import position_manager as pm_mod
from nihai.risk.position_manager import PositionManager, SlippageModel
from nihai.risk.risk_manager import PortfolioState, VirtualPosition
from nihai.signals.strategy import Signal, SignalAction

KOK = Path(__file__).resolve().parents[1]
QUANT = "quant_trend V1"


def _utc(et_zamanlar) -> pd.DatetimeIndex:
    """ET saat dilimsiz anlar → sistem sözleşmesindeki saat dilimsiz UTC indeksi."""
    return (pd.DatetimeIndex(et_zamanlar).tz_localize("America/New_York")
            .tz_convert("UTC").tz_localize(None))


def _dakikalik(et_bas: datetime, n: int, fiyat: float, ozel: dict | None = None) -> pd.DataFrame:
    """et_bas'tan başlayan n adet 1m bar (düz fiyat, ±0,1 aralık); `ozel[i] = (o, h, l, c)` barı ezer."""
    zaman = [et_bas + timedelta(minutes=i) for i in range(n)]
    satir = [(fiyat, fiyat + 0.1, fiyat - 0.1, fiyat)] * n
    for i, ohlc in (ozel or {}).items():
        satir[i] = ohlc
    df = pd.DataFrame(satir, columns=["open", "high", "low", "close"], index=_utc(zaman))
    df["volume"] = 1e4
    return df


class _Saglayici:
    """Sağlayıcı ikizi: 1m'de `simdi` anında KAPANMIŞ barların son `lookback`'i (Madde 3), 1d'de günlük çerçeve."""

    def __init__(self, dk: pd.DataFrame, gunluk: pd.DataFrame | None = None, tavan: int | None = None):
        self.dk, self.gunluk, self.tavan, self.simdi = dk, gunluk, tavan, None
        self.istek: list[tuple[str, int]] = []

    def get_bars(self, symbol, interval, lookback_bars=200):
        self.istek.append((interval, lookback_bars))
        if interval == "1d":
            return self.gunluk if self.gunluk is not None else pd.DataFrame()
        bitis = _utc([self.simdi])[0] - timedelta(minutes=1)
        df = self.dk[self.dk.index <= bitis]
        n = lookback_bars if self.tavan is None else min(lookback_bars, self.tavan)
        return df.tail(n)


def _yonetici():
    pf = PortfolioState(equity=100_000, cash_balance=100_000, ath_equity=100_000)
    return pf, PositionManager(pf, SlippageModel(stock_slippage_pct=0.0), record_logs=False)


def _ac(m, giris: datetime, fiyat=100.0, stop=95.0, sym="AAA"):
    sig = Signal(SignalAction.LONG, sym, fiyat, stop, fiyat + 3 * (fiyat - stop))
    return m.open_from_signal(sig, {"shares": 10}, now=giris, strategy_name=QUANT)


def _tur(m, prov, simdi):
    prov.simdi = simdi
    frames = m.fetch_1m_bars(prov, now=simdi)
    with PORTFOLIO_LOCK:
        return m.update_all_with_1m_bars(prov, simdi, prefetched=frames)


# ===================================================================== BULGU-109-1: kaçırılan barlar
def test_turlar_arasinda_kalan_bar_artik_gorulur():
    """10:04 barının fitili stopu deler; döngü 10:03 ve 10:06'da uyanır → eskiden yalnız 10:05 barı görülürdü."""
    _, m = _yonetici()
    pos = _ac(m, datetime(2026, 10, 13, 10, 0, 30))
    dk = _dakikalik(datetime(2026, 10, 13, 10, 0), 12, 99.9, {4: (100.0, 100.1, 94.0, 99.8)})   # tepe 100 → stop 95
    prov = _Saglayici(dk)
    assert _tur(m, prov, datetime(2026, 10, 13, 10, 3, 5)) == []
    ev, = _tur(m, prov, datetime(2026, 10, 13, 10, 6, 10))
    assert ev.exit_trigger == "STOP" and ev.exit_price == pytest.approx(95.0)
    assert ev.exit_time == datetime(2026, 10, 13, 10, 5)          # barın kapanışı, döngünün saati değil
    assert ev.bars_held == 4                                       # 10:01..10:04 — giriş dakikası sayılmaz
    assert pos not in m.portfolio.open_positions


def test_ayni_bar_iki_turda_bir_kez_sayilir():
    """Gecikmeli yayında iki tur aynı son barı görür; eskiden `bars_held` ikinci kez artardı."""
    _, m = _yonetici()
    pos = _ac(m, datetime(2026, 10, 13, 10, 0, 30))
    prov = _Saglayici(_dakikalik(datetime(2026, 10, 13, 10, 0), 10, 100.0))
    _tur(m, prov, datetime(2026, 10, 13, 10, 3, 1))
    _tur(m, prov, datetime(2026, 10, 13, 10, 3, 40))
    t, = m._trackers.values()
    assert t.bars_held == 2 and pos.son_bar_ts == "2026-10-13T10:02:00"


def test_giris_dakikasinin_bari_islenmez():
    """10:00 barı girişten (10:00:30) ÖNCEKİ fiyatları da taşır; dibi stopun altında olsa bile çıkış üretmemeli."""
    _, m = _yonetici()
    pos = _ac(m, datetime(2026, 10, 13, 10, 0, 30))
    assert pos.son_bar_ts == "2026-10-13T10:00:00"
    prov = _Saglayici(_dakikalik(datetime(2026, 10, 13, 9, 58), 6, 100.0, {2: (100.0, 100.1, 90.0, 100.0)}))
    assert _tur(m, prov, datetime(2026, 10, 13, 10, 3, 5)) == []
    assert pos in m.portfolio.open_positions


def _eski_pozisyon(pf, stop=56.19, izleyen=8.5):
    """Tur-109 öncesi state.json'dan yüklenmiş gibi (imleç yok) ASTS benzeri quant pozisyonu."""
    pos = VirtualPosition(symbol="ASTS", asset_type="stock", side="LONG", quantity=17, entry_price=64.09,
                          entry_time=datetime(2026, 9, 29, 9, 35), stop=stop, target=89.6, strategy=QUANT,
                          izleyen_mesafe=izleyen, en_iyi_fiyat=64.69, en_kotu_fiyat=63.8, bar_sayisi=1500)
    pf.open_positions.append(pos)
    return pos


def test_kesinti_sonrasi_stop_kesinti_icindeki_barda_ve_stop_fiyatindan():
    """Süreç 8 Eki 14:00'te kapandı, 9 Eki 10:10'da açıldı. Stop 8 Eki 15:00 barında delinmişti.
    Eskiden: ilk tur 9 Eki 10:09 barının açılışından GAP_STOP (−1,39R). Şimdi: STOP, 56,19, 8 Eki 15:01."""
    pf, m = _yonetici()
    pos = _eski_pozisyon(pf)
    m.rehydrate_trackers(son_islem=datetime(2026, 10, 8, 14, 0, 20))
    assert pos.son_bar_ts == "2026-10-08T13:59:00"
    d8 = _dakikalik(datetime(2026, 10, 8, 13, 0), 180, 58.0, {120: (57.0, 57.1, 55.9, 56.5)})   # 15:00
    d9 = _dakikalik(datetime(2026, 10, 9, 9, 30), 41, 52.3)
    prov = _Saglayici(pd.concat([d8, d9]))
    ev, = _tur(m, prov, datetime(2026, 10, 9, 10, 10, 5))
    assert ev.exit_trigger == "STOP" and ev.exit_price == pytest.approx(56.19)
    assert ev.exit_time == datetime(2026, 10, 8, 15, 1)
    assert ev.realized_pnl == pytest.approx((56.19 - 64.09) * 17)


def test_geri_sarma_yok_eski_barlar_bugunku_stopla_sahte_cikis_uretmez():
    """Stop lehe kaydıktan sonra (56,19 → 60) kayıt anından ÖNCEKİ 58'lik barlar yeniden işlenseydi sahte STOP olurdu."""
    pf, m = _yonetici()
    pos = _eski_pozisyon(pf, stop=60.0)
    m.rehydrate_trackers(son_islem=datetime(2026, 10, 8, 14, 0, 20))
    eski = _dakikalik(datetime(2026, 10, 8, 13, 0), 59, 58.0)             # 13:00-13:58: dip 57,9 < 60
    yeni = _dakikalik(datetime(2026, 10, 8, 14, 0), 30, 62.0)
    prov = _Saglayici(pd.concat([eski, yeni]))
    assert _tur(m, prov, datetime(2026, 10, 8, 14, 31)) == []
    assert pos in pf.open_positions and pos.son_bar_ts == "2026-10-08T14:29:00"


def test_imleci_ve_yedegi_olmayan_eski_pozisyon_eski_yoldan_ilerler():
    pf, m = _yonetici()
    pos = _eski_pozisyon(pf)
    m.rehydrate_trackers()                                              # son_islem yok
    assert pos.son_bar_ts == ""
    prov = _Saglayici(_dakikalik(datetime(2026, 10, 8, 13, 0), 30, 58.0))
    _tur(m, prov, datetime(2026, 10, 8, 13, 20, 5))
    t, = m._trackers.values()
    assert t.bars_held == 1501 and pos.son_bar_ts == "2026-10-08T13:19:00"


def _gunluk(gun_ohlc: dict[date, tuple]) -> pd.DataFrame:
    idx = _utc([datetime.combine(g, datetime.min.time()) for g in gun_ohlc])   # ET gece yarısı (Alpaca 1d etiketi)
    df = pd.DataFrame(list(gun_ohlc.values()), columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 1e6
    return df


@pytest.mark.parametrize("acilis, beklenen", [(57.0, ("STOP", 56.19)), (55.0, ("GAP_STOP", 55.0))])
def test_uzun_kesinti_tam_gunleri_gunluk_barla_telafi_eder(acilis, beklenen):
    """1m penceresi kesintiyi kapsamıyor (tavan): 2-17 Eki tam günleri günlük barla; 6 Eki'de stop delinir."""
    pf, m = _yonetici()
    _eski_pozisyon(pf)
    m.rehydrate_trackers(son_islem=datetime(2026, 10, 1, 16, 30))
    gunler = {date(2026, 10, d): (58.0, 59.0, 57.5, 58.5) for d in (2, 5)}
    gunler[date(2026, 10, 6)] = (acilis, 58.0, 54.0, 55.5)
    gunler.update({date(2026, 10, d): (55.0, 56.0, 54.5, 55.0) for d in (7, 8, 9)})
    prov = _Saglayici(_dakikalik(datetime(2026, 10, 20, 9, 30), 40, 55.0), _gunluk(gunler), tavan=5)
    ev, = _tur(m, prov, datetime(2026, 10, 20, 10, 5, 3))
    assert (ev.exit_trigger, round(ev.exit_price, 2)) == beklenen
    assert ev.exit_time == datetime(2026, 10, 6, 15, 59)
    assert ("1d", 24) in prov.istek                                    # (20 − 1) gün + 5 pay


def test_gunluk_telafi_imlec_gununu_ve_1m_ile_kapsanan_gunu_cift_saymaz():
    """İmlecin günü (kısmen işlenmiş) ve bugünün günlük barı (henüz oluşmamış) günlükten İŞLENMEZ; ilk 1m barın
    bugünden önceki günü günlükten işlenir ve o günün 1m barları imleç sayesinde ikinci kez sayılmaz."""
    pf, m = _yonetici()
    pos = _eski_pozisyon(pf)
    m.rehydrate_trackers(son_islem=datetime(2026, 10, 1, 12, 0))
    gunler = {date(2026, 10, 1): (58.0, 59.0, 50.0, 58.0),             # imleç günü: dip stopun altında ama ÖNCE
              date(2026, 10, 2): (58.0, 59.0, 57.5, 58.5),
              date(2026, 10, 5): (58.0, 59.0, 57.5, 58.5)}
    dk = pd.concat([_dakikalik(datetime(2026, 10, 5, 15, 50), 10, 58.0),
                    _dakikalik(datetime(2026, 10, 6, 9, 30), 20, 58.2)])
    prov = _Saglayici(dk, _gunluk(gunler), tavan=25)
    assert _tur(m, prov, datetime(2026, 10, 6, 9, 50, 2)) == []
    t, = m._trackers.values()
    assert t.bars_held == 1500 + 2 + 20                                # 2 günlük (2, 5 Eki) + 6 Eki 09:30-09:49
    assert pos.son_bar_ts == "2026-10-06T09:49:00"


def test_olagan_turda_pencere_kisa_kalir_kesintide_imlece_uzar():
    _, m = _yonetici()
    _ac(m, datetime(2026, 10, 13, 10, 0, 30))
    prov = _Saglayici(_dakikalik(datetime(2026, 10, 13, 9, 0), 120, 100.0))
    _tur(m, prov, datetime(2026, 10, 13, 10, 3, 5))
    assert prov.istek[-1] == ("1m", 6)
    _tur(m, prov, datetime(2026, 10, 13, 10, 4, 5))
    assert prov.istek[-1][1] <= 5
    uzun = m.fetch_1m_bars(prov, now=datetime(2026, 11, 20, 10, 0))
    assert uzun and prov.istek[-1] == ("1m", pm_mod.BAR_TELAFI_MAX)


def test_imlec_state_json_gidis_donus_ve_onceki_kayit_et(tmp_path):
    from nihai.execution.state import StateStore
    st = StateStore(path=tmp_path / "state.json")
    pf = st.load_or_init(100_000)
    _eski_pozisyon(pf).son_bar_ts = "2026-10-08T15:44:00"
    st.save()
    ham = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    st2 = StateStore(path=tmp_path / "state.json")
    pf2 = st2.load_or_init(100_000)
    assert pf2.open_positions[0].son_bar_ts == "2026-10-08T15:44:00"
    beklenen = datetime.fromisoformat(ham["saved_at"]).astimezone(ZoneInfo("America/New_York")).replace(tzinfo=None)
    assert st2.onceki_kayit == beklenen
    ham["saved_at"] = "bozuk"
    (tmp_path / "state.json").write_text(json.dumps(ham), encoding="utf-8")
    st3 = StateStore(path=tmp_path / "state.json")
    st3.load_or_init(100_000)
    assert st3.onceki_kayit is None


def test_canli_dongu_imleci_besler():
    """Bağlandı mı: ana süreç önceki kaydın anını rehydrate'e, şimdiki ET'yi bar çekimine geçirir."""
    kaynak = (KOK / "nihai/execution/main.py").read_text(encoding="utf-8")
    assert "pmgr.rehydrate_trackers(son_islem=store.onceki_kayit)" in kaynak
    assert "pmgr.fetch_1m_bars(provider, now=now_et_naive())" in kaynak
    # Regresyon kapısı — kusurun kendi ifadesi: 1m güncellemesi tüm sembollere yalnız SON barı uyguluyordu.
    pm_kaynak = (KOK / "nihai/risk/position_manager.py").read_text(encoding="utf-8")
    assert "return self.update_all_with_bars(bars, now=now, liquidity_by_symbol=liquidity)" not in pm_kaynak
    assert "self.fetch_1m_bars(provider, [s for s in symbols if s not in frames]))" not in pm_kaynak


def test_secenek_pozisyonuna_hisse_bari_uygulanmaz():
    """Eski yol sembolün TÜM pozisyonlarına hisse barını uyguluyordu (aynı sembolde opsiyon da olsa)."""
    pf, m = _yonetici()
    _ac(m, datetime(2026, 10, 13, 10, 0, 30))
    sig = Signal(SignalAction.LONG, "AAA", 5.0, 2.5, 12.0)
    opsiyon = m.open_from_signal(sig, {"contracts": 1}, now=datetime(2026, 10, 13, 10, 0, 30),
                                 asset_type="option", option_type="c", strike=100.0, expiry="2026-12-18")
    prov = _Saglayici(_dakikalik(datetime(2026, 10, 13, 10, 0), 10, 100.0))
    _tur(m, prov, datetime(2026, 10, 13, 10, 3, 5))
    t_ops = m._trackers[m._key(opsiyon)]
    assert t_ops.bars_held == 0 and opsiyon.last_mark == pytest.approx(opsiyon.entry_price)


# ===================================================================== BULGU-109-2: gölge koşucu seans kapısı
def test_golge_kosucu_seans_disinda_hicbir_sey_yazmaz(monkeypatch, capsys):
    from nihai.ai import shadow_runner
    cagri = []
    monkeypatch.setattr(shadow_runner, "run_once", lambda **k: cagri.append(k) or {"n_ok": 0})
    monkeypatch.setattr(shadow_runner, "_seans_acik", lambda: False)
    assert shadow_runner.main(["--once", "--yalniz-seans"]) == 0
    assert cagri == [] and json.loads(capsys.readouterr().out)["atlandi"] == "SEANS_KAPALI"
    monkeypatch.setattr(shadow_runner, "_seans_acik", lambda: True)
    assert shadow_runner.main(["--once", "--yalniz-seans"]) == 0
    assert len(cagri) == 1
    monkeypatch.setattr(shadow_runner, "_seans_acik", lambda: False)
    assert shadow_runner.main(["--once"]) == 0 and len(cagri) == 2   # bayraksız elle koşu eskisi gibi


def test_dst_kapsayan_pencere_iki_rejimi_de_kapsar():
    from nihai.data import market_calendar as mc
    p = mc.dst_kapsayan_pencere(2026)
    assert p is not None
    bas = int(p["at"][:2]) * 60 + int(p["at"][3:])
    son = bas + p["duration_hours"] * 60
    for gun in (datetime(2026, 1, 14, 12), datetime(2026, 7, 15, 12)):
        w = mc.local_session_window(gun)
        acilis = int(w["open_local"][:2]) * 60 + int(w["open_local"][3:])
        assert bas <= acilis and acilis + w["duration_hours"] * 60 <= son + 1e-9
    assert 6.5 <= p["duration_hours"] <= 7.5 + 1e-9


def test_gorev_betigi_kapsayan_pencere_ve_seans_bayragi_kullanir():
    for ad in ("tur17-shadow-gorev.ps1",):
        metin = (KOK / ad).read_text(encoding="utf-8-sig")
        if "shadow_runner --once" not in metin:
            continue
        assert "--yalniz-seans" in metin, ad
        assert "--dst-kapsayan" in metin, ad
        assert "market_calendar --at 2>$null" not in metin, ad      # yalnız BUGÜNÜN penceresi (kusurun ifadesi)


def test_shadow_runner_seans_kapisi_ana_yolda():
    """Kapı `run_once`tan ÖNCE: seans dışı koşu karar/epizot defterine tek satır yazmamalı."""
    agac = ast.parse((KOK / "nihai/ai/shadow_runner.py").read_text(encoding="utf-8"))
    main = next(d for d in agac.body if isinstance(d, ast.FunctionDef) and d.name == "main")
    kaynak = ast.unparse(main)
    assert kaynak.index("_seans_acik()") < kaynak.index("run_once(")


def test_telafi_kapanisi_bugunun_gunluk_sayaclarina_yazilmaz():
    """8 Eki'de tetiklenen stop 9 Eki seansında telafi edilir: özkaynak değişir, 9 Eki'nin günlük zarar freni
    (Madde 10) ve ardışık-stop sayacı değişmez. Aynı gün kapanışı eskisi gibi sayılır."""
    pf, m = _yonetici()
    pf.last_session_date = date(2026, 10, 9)
    _eski_pozisyon(pf)
    m.rehydrate_trackers(son_islem=datetime(2026, 10, 8, 14, 0, 20))
    d8 = _dakikalik(datetime(2026, 10, 8, 13, 0), 180, 58.0, {120: (57.0, 57.1, 55.9, 56.5)})
    prov = _Saglayici(pd.concat([d8, _dakikalik(datetime(2026, 10, 9, 9, 30), 41, 52.3)]))
    esas = pf.equity
    ev, = _tur(m, prov, datetime(2026, 10, 9, 10, 10, 5))
    assert pf.equity == pytest.approx(esas + ev.realized_pnl)
    assert pf.daily_pnl == 0 and pf.consecutive_stops == 0
    _, m2 = _yonetici()
    m2.portfolio.last_session_date = date(2026, 10, 13)
    _ac(m2, datetime(2026, 10, 13, 10, 0, 30))
    dk = _dakikalik(datetime(2026, 10, 13, 10, 0), 8, 99.9, {3: (99.9, 100.0, 94.0, 99.0)})
    ev2, = _tur(m2, _Saglayici(dk), datetime(2026, 10, 13, 10, 6, 5))
    assert m2.portfolio.daily_pnl == pytest.approx(ev2.realized_pnl) and m2.portfolio.consecutive_stops == 1


def test_telafi_kapanisi_bildirimde_bar_saatiyle():
    kaynak = (KOK / "nihai/execution/main.py").read_text(encoding="utf-8")
    assert 'f" | bar {ce.exit_time:%m-%d %H:%M} ET (telafi)"' in kaynak


# ===================================================================== BULGU-109-3: eksik günlük çerçeve kilidi
def test_eksik_gunluk_cerceve_gun_boyu_kilitlenmez(monkeypatch):
    """429 sonrası hub tampondan 8 günlük çerçeve döner; eskiden günün kalanına önbelleklenip quant'ı susturuyordu."""
    import numpy as np

    import nihai.execution.main as M
    from nihai.signals import quant as Q
    saat = [1000.0]
    monkeypatch.setattr(M.time_mod, "monotonic", lambda: saat[0])
    monkeypatch.setattr(M, "now_et_naive", lambda: datetime(2026, 9, 28, 14, 0))
    monkeypatch.setattr(M, "_GUNLUK_ONBELLEK", {})
    gunler = pd.bdate_range(end="2026-09-25", periods=300)

    class P:
        n = 8
        cagri = 0

        def get_bars(self, sym, interval, lookback_bars=200):
            P.cagri += 1
            c = np.linspace(100, 130, 300)[-self.n:]
            return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0}, index=gunler[-self.n:])

    p = P()
    assert len(M._gunluk_barlar("AMZN", p)) == 8
    assert len(M._gunluk_barlar("AMZN", p)) == 8 and P.cagri == 1          # kısa süre içinde yeniden istenmez
    p.n = 300
    saat[0] += M._GUNLUK_KISA_SN + 1
    assert len(M._gunluk_barlar("AMZN", p)) == 300 and P.cagri == 2        # süre dolunca tam çerçeve gelir
    saat[0] += 10 * 3600
    assert len(M._gunluk_barlar("AMZN", p)) == 300 and P.cagri == 2        # tam çerçeve gün boyu tek çekim
    assert M._QUANT_MIN_BAR == Q.MIN_BAR


def test_bugunun_olusan_gunluk_bari_telafide_kullanilmaz():
    """Akış sağlayıcısı bugünün OLUŞAN günlük barını da döner (dibi gün içinde değişir). İlk 1m bar bugünse günlük
    telafi dünde durur; bugün 1m ile işlenir — oluşan barın dibi (40) sahte stop üretmemeli."""
    pf, m = _yonetici()
    pos = _eski_pozisyon(pf)
    m.rehydrate_trackers(son_islem=datetime(2026, 10, 1, 16, 30))
    gunler = {date(2026, 10, 2): (58.0, 59.0, 57.5, 58.5), date(2026, 10, 5): (58.0, 59.0, 57.5, 58.5),
              date(2026, 10, 20): (57.0, 57.5, 40.0, 57.0)}
    prov = _Saglayici(_dakikalik(datetime(2026, 10, 20, 9, 30), 40, 57.0), _gunluk(gunler), tavan=5)
    assert _tur(m, prov, datetime(2026, 10, 20, 10, 5, 3)) == []
    assert pos in pf.open_positions and pos.son_bar_ts == "2026-10-20T10:04:00"
