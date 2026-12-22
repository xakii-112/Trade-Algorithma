"""Tur-140 — aday çıkış kuralı: İŞARET DÖNÜŞÜNDE çık (kanonik TSMOM), aynı PIT sepetlerinde (Tur-139'un devamı).

Tur-139 (ön-kayıtlı, H1 geçti): canlı motorun 3σ izleyen stopu değer yok ediyor (çıkışsız motor 40 sepetin %92,5'inde
iyileşiyor, medyan Sharpe 0,303 → 0,638) ve çıkışsız motor aynı sepetin al-tutuna eşit (0,638 ↔ 0,643). Literatürün kanonik
zaman serisi momentumu (Moskowitz-Ooi-Pedersen 2012) pozisyonu işaret pozitif kaldıkça tutar, işaret dönünce kapatır.

ÖN-KAYIT (2026-12-06, koşudan ÖNCE; sonradan eklenen her kol "TEŞHİS"):
- Veri/evren/pencere/40 sepet + W: Tur-138'in aynısı. Motor `backtest_portfolio(quant_trend, disable_kill_switch=True)`,
  giriş/boyut/tavan AYNI; tek değişken çıkış kuralı (süreç içi yama, `try/finally` + `max_tasks_per_child=1`):
    M0  canlı motor (parite ön-koşulu: Tur-138 değerleri birebir).
    M4  izleyen stop YOK; çıkış: karar barı t'nin kapanışında TSMOM skoru ≤ 0 ise t+1 AÇILIŞINDA (`ISARET_CIKIS`).
    M5  M4 + canlı izleyen stop BİRLİKTE (hangisi önce gelirse).
- Tabanlar (Tur-138/139'dan, yeniden koşulmaz): EW al-tut (aynı sepet), M1 çıkışsız.
- Hipotezler (sepet başı eşleşik ΔSharpe; 40 sepet):
    H4  M4 > M0 sepetlerin ≥ %70'inde VE medyan ΔS > 0.
    H5  M4 ≥ EW al-tut sepetlerin ≥ %50'sinde (trend zamanlaması al-tuta değer katıyor mu?).
    H6  M5 > M0 sepetlerin ≥ %60'ında VE medyan ΔS > 0 (stop korunursa işaret çıkışı yine yardım eder mi?).
- Bağlantı: hiçbir sonuç canlıya otomatik GİRMEZ (strateji değişikliği operatör kararı + yeni ön-kayıt).

python -m research.tur140_isaret_cikisi --asama kos|rapor [--isci 6]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from research import tur138_hayatta_kalan as T138

ROOT = Path(__file__).resolve().parents[1]
SONUC = Path.home() / "nihai_hist" / "tur140" / "sonuc.jsonl"
KARNE = ROOT / "data" / "tur140_isaret_cikisi_karnesi.json"
KOLLAR = ("M0", "M4", "M5")


def _onceki_skor(data: dict[str, pd.DataFrame]) -> dict[str, pd.Series]:
    """Sembol başı: tarih d → d'den ÖNCEKİ barın TSMOM skoru (karar t kapanışı, işlem t+1 açılışı). Nedensel."""
    from nihai.signals import quant as Q
    out = {}
    for s, d in data.items():
        sk = pd.Series(Q.seriler(d["close"].to_numpy(dtype=float))[0], index=d.index)
        out[s] = sk.shift(1)
    return out


def _kos(arg: tuple[str, str, list[str]]) -> dict:
    kol, ad, semboller = arg
    import os
    import warnings
    warnings.filterwarnings("ignore")
    os.environ.setdefault("NIHAI_DISABLE_FILE_LOG", "1")
    from nihai.execution import backtest as B
    from nihai.risk import position_manager as PMm
    data = T138._sepet_verisi(semboller)
    asil = PMm.PositionManager.check_exit
    try:
        if kol in ("M4", "M5"):
            onceki = _onceki_skor(data)

            def _cikis(self, t, **kw):
                p = t.pos
                if PMm.is_quant_label(p.strategy):
                    seri = onceki.get(p.symbol)
                    # Tur-157 (BULGU-157-D6, Gemini 9. nesil): `normalize()` saati 00:00'a çekiyordu → gece yarısı dışı saatli
                    # günlük endekste (05:00 UTC) `asof` BİR ÖNCEKİ günün skorunu verip çıkışı 1 gün geciktiriyordu. Bar anı
                    # olduğu gibi kullanılır. Ayrıca yön: uzunda skor ≤ 0, KISADA skor ≥ 0 çıkıştır.
                    gun = pd.Timestamp(kw["now_dt"])
                    if seri is not None:
                        v = seri.asof(gun) if len(seri) else np.nan
                        kisa = str(getattr(p, "side", "LONG")).upper() == "SHORT"
                        if v == v and ((v >= 0) if kisa else (v <= 0)):
                            return ("ISARET_CIKIS", kw["bar_open"])
                    if kol == "M4":
                        return None
                return asil(self, t, **kw)
            PMm.PositionManager.check_exit = _cikis   # type: ignore[method-assign]
        r = B.backtest_portfolio(list(data), "1d", data=data, strategy_mode="quant_trend", disable_kill_switch=True,
                                 initial_equity=1_000_000.0, warmup_bars=260)
    finally:
        PMm.PositionManager.check_exit = asil   # type: ignore[method-assign]
    idx = sorted(set().union(*[set(d.index) for d in data.values()]))
    return {"kol": kol, "ad": ad, "islem": r.trades_count,
            **T138._olcu_egri([float(x) for x in r.equity_curve if x is not None], idx)}


def kos(isci: int = 6) -> None:
    sepet = [json.loads(x) for x in T138.SONUC.read_text(encoding="utf-8").splitlines() if x.strip()]
    SONUC.parent.mkdir(parents=True, exist_ok=True)
    yapildi = set()
    if SONUC.exists():
        yapildi = {(d["kol"], d["ad"]) for d in map(json.loads, SONUC.read_text(encoding="utf-8").splitlines()) if d}
    gorev = [(k, s["ad"], s["semboller"]) for k in KOLLAR for s in sepet if (k, s["ad"]) not in yapildi]
    print(f"görev {len(gorev)}", flush=True)
    with ProcessPoolExecutor(max_workers=isci, max_tasks_per_child=1) as ex:
        for d in ex.map(_kos, gorev):
            with SONUC.open("a", encoding="utf-8") as f:
                f.write(json.dumps(d) + "\n")
            print(d["kol"], d["ad"], d["islem"], d["sharpe"], d["cagr"], d["mdd"], flush=True)


def rapor() -> dict:
    sat = [json.loads(x) for x in SONUC.read_text(encoding="utf-8").splitlines() if x.strip()]
    t = {(d["kol"], d["ad"]): d for d in sat}
    t138 = {d["ad"]: d for d in map(json.loads, T138.SONUC.read_text(encoding="utf-8").splitlines()) if d}
    tes = {d["ad"]: d for d in map(json.loads, T138.TESHIS.read_text(encoding="utf-8").splitlines()) if d}
    R = sorted({d["ad"] for d in sat if d["ad"] != "W"})
    parite = max(abs(t[("M0", a)]["sharpe"] - t138[a]["sharpe"]) for a in R + ["W"])
    ew = {a: tes[a]["ew_al_tut"]["sharpe"] for a in R + ["W"]}

    def med(k: str, alan: str) -> float:
        return round(float(np.median([t[(k, a)][alan] for a in R])), 4)
    d4 = np.array([t[("M4", a)]["sharpe"] - t[("M0", a)]["sharpe"] for a in R])
    d5 = np.array([t[("M5", a)]["sharpe"] - t[("M0", a)]["sharpe"] for a in R])
    e4 = np.array([t[("M4", a)]["sharpe"] - ew[a] for a in R])
    out = {"onkayit": "research/tur140_isaret_cikisi.py docstring (2026-12-06)", "parite_P": round(parite, 6),
           "kollar": {k: {"sharpe_medyan": med(k, "sharpe"), "cagr_medyan": med(k, "cagr"), "mdd_medyan": med(k, "mdd"),
                          "islem_medyan": float(np.median([t[(k, a)]["islem"] for a in R])),
                          "W": {x: t[(k, "W")][x] for x in ("sharpe", "cagr", "mdd")}} for k in KOLLAR},
           "ew_al_tut_medyan": round(float(np.median([ew[a] for a in R])), 4),
           "H4": {"pozitif_pay": round(float((d4 > 0).mean()), 3), "medyan_dS": round(float(np.median(d4)), 4),
                  "gecti": bool((d4 > 0).mean() >= 0.70 and np.median(d4) > 0)},
           "H5": {"pay_M4_ge_ew": round(float((e4 >= 0).mean()), 3), "medyan_M4_eksi_ew": round(float(np.median(e4)), 4),
                  "gecti": bool((e4 >= 0).mean() >= 0.50)},
           "H6": {"pozitif_pay": round(float((d5 > 0).mean()), 3), "medyan_dS": round(float(np.median(d5)), 4),
                  "gecti": bool((d5 > 0).mean() >= 0.60 and np.median(d5) > 0)}}
    KARNE.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def _cli() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--asama", choices=("kos", "rapor"), required=True)
    a.add_argument("--isci", type=int, default=6)
    ns = a.parse_args()
    kos(ns.isci) if ns.asama == "kos" else rapor()
    return 0


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    sys.exit(_cli())
