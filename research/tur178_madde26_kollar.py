"""Tur-178 — Madde 26'nın TAM mekanizması ölçülen quant kuralında: dört kol, aynı motor, motor DEĞİŞMEDEN.

Tur-177 birinci derece ölçtü (engellenen girişin slotu boşta, kapatma modellenmedi). Burada kurallar motorun içinden uygulanır:
- K0 taban (Tur-138 W sepeti, 1.845 işlem).
- K1 giriş engeli (canlı paritesi): dolum günü bilançoya 0–2 takvim günü ise `generate_signal` WAIT döner (`event_guard`'ın
  backtest karşılığı). Serbest kalan slot/sermaye başka işleme gidebilir → yol bağımlılığı dahil.
- K2 bilanço öncesi kapat (Madde 26 sıkı): açık pozisyonun sembolünde bilanço TEPKİ günü gelince, o günün barı işlenmeden ÖNCE
  pozisyon bir önceki kapanıştan kapatılır (`OLAY_ONCESI`); quant kuralı trend sürüyorsa sonraki kararda yeniden girer.
- K3 = K1 + K2.

Ölçü: Tur-138'in değerlendirme penceresi (2018-01-02 → 2026-11-30) üzerinde Sharpe, CAGR, MDD (`_olcu_egri`), işlem sayısı.

    python -m research.tur178_madde26_kollar --asama kos     # dört kol (~6 dk)
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from research.tur177_bilanco_etkisi import TAMPON_GUN, TARIH_JSON, _seans_gunu_mu, tepki_gunu

KARNE = Path(__file__).resolve().parents[1] / "data" / "tur178_madde26_kollar_karnesi.json"


def sonraki_is_gunu(g: date) -> date:
    g = g + timedelta(days=1)
    while not _seans_gunu_mu(g):
        g = g + timedelta(days=1)
    return g


def giris_engelli_mi(karar_gunu: date, bilancolar: list[date], tampon: int = TAMPON_GUN) -> bool:
    """Canlı `event_guard` paritesi: DOLUM günü (karar gününden sonraki iş günü) bilançoya 0..tampon takvim günü mü?"""
    dolum = sonraki_is_gunu(karar_gunu)
    return any(0 <= (b - dolum).days <= tampon for b in bilancolar)


def gunluk_getiriler(equity_curve: list[float], idx: list, bas: str, son: str) -> np.ndarray:
    """`_olcu_egri` ile AYNI pencere: [başlangıç] + zaman damgası başına bir nokta → değerlendirme penceresinin günlük getirisi."""
    e = np.asarray(equity_curve[1:1 + len(idx)], dtype=float)
    t = pd.DatetimeIndex(idx[:len(e)])
    e = e[(t >= bas) & (t <= son)]
    if e.size <= 1:
        return np.array([])
    payda = e[:-1]
    mask = np.isfinite(payda) & (payda > 0.0) & np.isfinite(e[1:])
    return ((e[1:] - payda) / np.where(mask, payda, 1.0))[mask]


def eslesik_fark(r_taban: np.ndarray, r_kol: np.ndarray, gecikme: int = 5) -> dict:
    """Kol − taban günlük getiri farkının ortalaması ve Newey-West (Bartlett, `gecikme`) t'si. Uzunluklar eşit olmalı."""
    if len(r_taban) != len(r_kol) or len(r_taban) < 30:
        return {"n": int(min(len(r_taban), len(r_kol))), "t_nw": None}
    d = np.asarray(r_kol, dtype=float) - np.asarray(r_taban, dtype=float)
    if not np.all(np.isfinite(d)):
        return {"n": int(d.size), "ort_gunluk": None, "yillik": None, "t_nw": None}
    n = d.size
    u = d - d.mean()
    v = float(u @ u) / n
    for lag in range(1, gecikme + 1):
        v += 2.0 * (1.0 - lag / (gecikme + 1)) * float(u[lag:] @ u[:-lag]) / n
    se = math.sqrt(v / n) if v > 0 else float("nan")
    scale = max(float(np.max(np.abs(d))), 1e-300)
    se_ok = math.isfinite(se) and se > 1e-12 * scale
    return {"n": int(n), "ort_gunluk": float(d.mean()), "yillik": float(d.mean() * 252),
            "t_nw": float(d.mean() / se) if se_ok else None}


GENIS_JSON = TARIH_JSON.with_name("bilanco_tarihleri_genis.json")
SEPET_KARNE = Path(__file__).resolve().parents[1] / "data" / "tur180_madde26_sepetler_karnesi.json"


def _tarihler() -> dict[str, list[datetime]]:
    ham = json.loads(TARIH_JSON.read_text(encoding="utf-8"))
    if GENIS_JSON.exists():
        ham.update(json.loads(GENIS_JSON.read_text(encoding="utf-8")))
    return {s: [datetime.fromisoformat(z) for z in v] for s, v in ham.items()}


def sepet_ozeti(sonuclar: dict[str, dict[str, dict]]) -> dict:
    """Tur-180: {sepet: {kol: {sharpe, cagr, mdd, fark_K0: {t_nw}}}} → kol başına sepetler arası özet: Sharpe/CAGR/MDD farkının
    (kol − K0) ortalaması, ortancası, negatif sepet sayısı, işaret testi p'si (iki yönlü, binom) ve farkların tek örneklem t'si."""
    from scipy import stats
    out: dict = {}
    for kol in ("K1", "K2", "K3"):
        fs, fc, fm, ts = [], [], [], []
        for sp in sonuclar.values():
            k0, k = sp.get("K0"), sp.get(kol)
            if not k0 or not k or k0.get("sharpe") is None or k.get("sharpe") is None:
                continue
            fs.append(k["sharpe"] - k0["sharpe"])
            fc.append(k["cagr"] - k0["cagr"])
            fm.append(k["mdd"] - k0["mdd"])
            t = (k.get("fark_K0") or {}).get("t_nw")
            if t is not None:
                ts.append(t)
        n = len(fs)
        neg = int(sum(1 for x in fs if x < 0))
        d: dict = {"n_sepet": n, "negatif_sepet": neg}
        if n:
            d.update(sharpe_fark_ort=float(np.mean(fs)), sharpe_fark_ortanca=float(np.median(fs)),
                     cagr_fark_ort=float(np.mean(fc)), mdd_fark_ort=float(np.mean(fm)),
                     isaret_p=float(stats.binomtest(neg, n, 0.5).pvalue),
                     anlamli_nw_sepet=int(sum(1 for t in ts if abs(t) >= 1.96)))
            if n >= 3:
                t_val = float(stats.ttest_1samp(fs, 0.0).statistic)
                d["sharpe_fark_t"] = t_val if math.isfinite(t_val) else None
        out[kol] = d
    return out


def kol_kos(kol: str, semboller: list[str] | None = None) -> dict:   # pragma: no cover - uzun koşu
    import os
    import warnings
    warnings.filterwarnings("ignore")
    os.environ.setdefault("NIHAI_DISABLE_FILE_LOG", "1")
    from nihai.execution import backtest as B
    from nihai.signals.strategy import Signal, SignalAction
    from research.tur138_hayatta_kalan import _olcu_egri, _sepet_verisi
    from research.tur177_bilanco_etkisi import _w_sembolleri

    tar = _tarihler()
    bil_gun = {s: sorted({z.date() for z in v}) for s, v in tar.items()}
    tepki = {s: {tepki_gunu(z) for z in v} for s, v in tar.items()}
    asil_gs, asil_pm = B.generate_signal, B.PositionManager
    sayac = {"engel": 0, "olay_kapat": 0}

    def gs(symbol, df, *a, **k):
        sig = asil_gs(symbol, df, *a, **k)
        if kol in ("K1", "K3") and sig.is_actionable() and giris_engelli_mi(df.index[-1].date(), bil_gun.get(symbol, [])):
            sayac["engel"] += 1
            return Signal(action=SignalAction.WAIT, symbol=symbol, price=sig.price, stop=sig.stop, target=sig.target,
                          reasons=["TUR178_BILANCO_GIRIS_ENGELI"])
        return sig

    class PM(asil_pm):   # type: ignore[misc, valid-type]
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._son_kapanis: dict[str, float] = {}

        def update_all_with_bars(self, bars, *, now, liquidity_by_symbol=None):
            onceden = []
            if kol in ("K2", "K3"):
                for s in bars:
                    if now.date() in tepki.get(s, set()) and s in self._son_kapanis:
                        for pos in [p for p in list(self.portfolio.open_positions) if p.symbol == s]:
                            onceden.append(self.force_close(pos, self._son_kapanis[s], "OLAY_ONCESI", now))
                            sayac["olay_kapat"] += 1
            kapanan = super().update_all_with_bars(bars, now=now, liquidity_by_symbol=liquidity_by_symbol)
            for s, (_o, _h, _l, c) in bars.items():
                self._son_kapanis[s] = float(c)
            return onceden + kapanan

    B.generate_signal, B.PositionManager = gs, PM   # type: ignore[misc, assignment]
    try:
        data = _sepet_verisi(semboller if semboller is not None else _w_sembolleri())
        r = B.backtest_portfolio(list(data), "1d", data=data, strategy_mode="quant_trend", disable_kill_switch=True,
                                 initial_equity=1_000_000.0, warmup_bars=260)
    finally:
        B.generate_signal, B.PositionManager = asil_gs, asil_pm   # type: ignore[misc]
    idx = sorted(set().union(*[set(d.index) for d in data.values()]))
    egri = [float(x) for x in r.equity_curve if x is not None]
    olcu = _olcu_egri(egri, idx)
    from research.tur138_hayatta_kalan import DEG_BAS, DEG_SON
    return {"kol": kol, "islem": r.trades_count, **olcu, **sayac, "_r": gunluk_getiriler(egri, idx, DEG_BAS, DEG_SON)}


def kos() -> dict:   # pragma: no cover
    sonuc = {k: kol_kos(k) for k in ("K0", "K1", "K2", "K3")}
    r0 = sonuc["K0"]["_r"]
    for k in ("K1", "K2", "K3"):
        sonuc[k]["fark_K0"] = eslesik_fark(r0, sonuc[k]["_r"])
    for v in sonuc.values():
        v.pop("_r")
    KARNE.write_text(json.dumps(sonuc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(sonuc, indent=1, ensure_ascii=False))
    return sonuc


def _tur138_sepetleri(n: int) -> dict[str, list[str]]:
    """Tur-138'in ilk `n` RASTGELE sepeti (R01, R02, ...) — sembol listeleriyle."""
    satirlar = (Path.home() / "nihai_hist" / "tur138" / "sonuc.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(x) for x in satirlar]
    rastgele = [(r["ad"], list(r["semboller"])) for r in rows if str(r["ad"]).startswith("R")]
    return dict(rastgele[:n])


def veri_genis(n: int = 10) -> None:   # pragma: no cover - ağ
    import yfinance as yf
    var = set(json.loads(TARIH_JSON.read_text(encoding="utf-8")))
    eski = json.loads(GENIS_JSON.read_text(encoding="utf-8")) if GENIS_JSON.exists() else {}
    gerek = sorted({s for v in _tur138_sepetleri(n).values() for s in v} - var - set(eski))
    for i, s in enumerate(gerek):
        try:
            d = yf.Ticker(s).get_earnings_dates(limit=100)
            eski[s] = sorted({pd.Timestamp(z).tz_convert("America/New_York").tz_localize(None).isoformat()
                              for z in d.index}) if d is not None else []
        except Exception as e:   # noqa: BLE001
            eski[s] = []
            print(s, "hata", type(e).__name__)
        if i % 25 == 0:
            GENIS_JSON.write_text(json.dumps(eski), encoding="utf-8")
    GENIS_JSON.write_text(json.dumps(eski), encoding="utf-8")
    print("sembol", len(eski), "boş", sum(1 for v in eski.values() if not v))


def _is(arg: tuple[str, str, list[str]]) -> tuple[str, str, dict]:   # pragma: no cover
    ad, kol, semboller = arg
    return ad, kol, kol_kos(kol, semboller)


def kos_sepetler(n: int = 10, isci: int = 6) -> dict:   # pragma: no cover - uzun koşu
    from concurrent.futures import ProcessPoolExecutor
    sepetler = _tur138_sepetleri(n)
    isler = [(ad, kol, sem) for ad, sem in sepetler.items() for kol in ("K0", "K1", "K2", "K3")]
    ham: dict[str, dict[str, dict]] = {}
    with ProcessPoolExecutor(max_workers=isci) as ex:
        for ad, kol, r in ex.map(_is, isler):
            ham.setdefault(ad, {})[kol] = r
    for sp in ham.values():
        r0 = sp["K0"]["_r"]
        for k in ("K1", "K2", "K3"):
            sp[k]["fark_K0"] = eslesik_fark(r0, sp[k]["_r"])
        for v in sp.values():
            v.pop("_r")
    sonuc = {"sepetler": ham, "ozet": sepet_ozeti(ham)}
    SEPET_KARNE.write_text(json.dumps(sonuc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(sonuc["ozet"], indent=1, ensure_ascii=False))
    return sonuc


def _cli() -> int:   # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--asama", choices=["kos", "veri_genis", "sepetler"], required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--isci", type=int, default=6)
    a = ap.parse_args()
    if a.asama == "kos":
        kos()
    elif a.asama == "veri_genis":
        veri_genis(a.n)
    else:
        kos_sepetler(a.n, a.isci)
    return 0


if __name__ == "__main__":   # pragma: no cover
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    raise SystemExit(_cli())
