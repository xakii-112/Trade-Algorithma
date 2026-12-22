"""Tur-195 C2/C3 — quant motorunda düşüş kısıcısı (C3) ve risk tabanı (C2): ön-kayıtlı tek değişkenli kollar.

ÖN-KAYIT (koşudan ÖNCE yazıldı, 2026-12-18; sonuç görüldükten sonra eklenen her kol "TEŞHİS")
---------------------------------------------------------------------------------------------------
Risk envanteri: C3 — `_current_risk_pct` ATH'den ≥ %20 düşüşte riski BİR KEZ ×0,5 yapar; %20 ile %98 aynı çarpanı alır.
C2 — risk ve düşüş gerçekleşmiş nakitten hesaplanır; açık zarar görünmez (`RISK_TAVAN_PIYASA` kullanıcı kararıyla kapalı).
Veri/evren/pencere/sepetler/motor: Tur-138/139'un AYNISI (`~/nihai_hist/tur138`, 2017-12-29 S&P 500 üyeliğinden 40 tohumlu
30'luk sepet + W; `backtest_portfolio(quant_trend, disable_kill_switch=True)`, 1 M$, değerlendirme 2018-01-02 → 2026-11-30).
Kollar (her biri TEK değişken, süreç içi geçici yama; havuz görev başına taze işçi):
  K0   canlı motor (Tur-195 N1 dahil — bugünkü varsayılanlar)
  K0n  N1 kapalı (`max_position_notional_pct = 0`, `min_stop_distance_pct = 0`). Ön-koşul P: K0n = Tur-139 M0 BİREBİR.
       K0 − K0n = N1'in bu evrendeki etkisi (bilgi; hüküm kuralı aşağıdakiyle aynı).
  K1   kademeli kısıcı (C3): düşüş ≥ %10 → ×0,75 · ≥ %20 → ×0,50 · ≥ %30 → ×0,25 (taban aynı: gerçekleşmiş özkaynak)
  K2   kısıcısız (C3 karşı-olgu): çarpan 1,0
  K3   piyasa değeri tabanı (C2): `tavan_piyasa_degeri = True` (düşüş yarılaması, alım gücü, net/brüt tavan min(özkaynak, NLV))
Hüküm (her kol X için, 40 R sepetinde eşleşik Δ = X − K0):
  DAHA_IYI  : medyan ΔSharpe > 0 VE ΔSharpe > 0 olan sepet payı ≥ %60 VE medyan ΔMDD ≤ 0
  DAHA_KOTU : medyan ΔSharpe < 0 VE pay ≤ %40
  aksi      : FARK_YOK
Bağlantı: hiçbir sonuç canlıya otomatik GİRMEZ. K1/K3 quant motorunu değiştirir → quant ileri sınama kilidi (ön-kayıt §3)
kırılır; karar operatörün (geri al ya da sınamayı kapatıp yeni ön-kayıt).

    python -m research.tur195_c23_risk_tabani --asama kos|rapor [--isci 6]     # karne data/tur195_c23_karnesi.json
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from research import tur138_hayatta_kalan as T138

ROOT = Path(__file__).resolve().parents[1]
SONUC = Path.home() / "nihai_hist" / "tur195" / "c23_sonuc.jsonl"
KARNE = ROOT / "data" / "tur195_c23_karnesi.json"
T139 = Path.home() / "nihai_hist" / "tur139" / "sonuc.jsonl"
KOLLAR = ("K0", "K0n", "K1", "K2", "K3")
KADEMELER = ((0.30, 0.25), (0.20, 0.50), (0.10, 0.75))


def _kos(arg: tuple[str, str, list[str]]) -> dict:
    kol, ad, semboller = arg
    import math
    import os
    import warnings
    from dataclasses import replace
    warnings.filterwarnings("ignore")
    os.environ.setdefault("NIHAI_DISABLE_FILE_LOG", "1")
    from nihai.config import CONFIG
    from nihai.execution import backtest as B
    from nihai.risk import risk_manager as RMm

    asil_pf, asil_risk = CONFIG.portfolio, CONFIG.risk
    asil_crp = RMm.RiskManager._current_risk_pct
    try:
        if kol == "K0n":
            object.__setattr__(CONFIG, "portfolio", replace(asil_pf, max_position_notional_pct=0.0,
                                                            min_stop_distance_pct=0.0))
        elif kol == "K2":
            object.__setattr__(CONFIG, "risk", replace(asil_risk, drawdown_risk_multiplier=1.0))
        elif kol == "K3":
            object.__setattr__(CONFIG, "portfolio", replace(asil_pf, tavan_piyasa_degeri=True))
        elif kol == "K1":
            object.__setattr__(CONFIG, "risk", replace(asil_risk, drawdown_risk_multiplier=1.0))

            def _kademeli(self, base_pct: float) -> float:
                pct = asil_crp(self, base_pct)          # çarpan 1,0 → yalnız rejim/makro çarpanları
                eq, ath = float(self.state.equity), float(self.state.ath_equity)
                if math.isfinite(eq) and math.isfinite(ath) and ath > 0:
                    dd = (ath - eq) / ath
                    for esik, carpan in KADEMELER:
                        if dd >= esik:
                            return pct * carpan
                return pct
            RMm.RiskManager._current_risk_pct = _kademeli   # type: ignore[method-assign]
        data = T138._sepet_verisi(semboller)
        r = B.backtest_portfolio(list(data), "1d", data=data, strategy_mode="quant_trend", disable_kill_switch=True,
                                 initial_equity=1_000_000.0, warmup_bars=260)
    finally:
        RMm.RiskManager._current_risk_pct = asil_crp      # type: ignore[method-assign]
        object.__setattr__(CONFIG, "portfolio", asil_pf)
        object.__setattr__(CONFIG, "risk", asil_risk)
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
            print(d["kol"], d["ad"], d["sharpe"], d["cagr"], d["mdd"], flush=True)


def _hukum(dS: np.ndarray, dM: np.ndarray) -> dict:
    pay, mS, mM = float((dS > 0).mean()), float(np.median(dS)), float(np.median(dM))
    h = ("DAHA_IYI" if (mS > 0 and pay >= 0.60 and mM <= 0) else
         "DAHA_KOTU" if (mS < 0 and pay <= 0.40) else "FARK_YOK")
    return {"pozitif_pay": round(pay, 3), "medyan_dSharpe": round(mS, 4), "medyan_dMDD": round(mM, 4),
            "ort_dSharpe": round(float(dS.mean()), 4), "hukum": h}


def rapor() -> dict:
    sat = [json.loads(x) for x in SONUC.read_text(encoding="utf-8").splitlines() if x.strip()]
    t = {(d["kol"], d["ad"]): d for d in sat}
    m0 = {d["ad"]: d for d in map(json.loads, T139.read_text(encoding="utf-8").splitlines()) if d and d["kol"] == "M0"}
    R = sorted({d["ad"] for d in sat if d["ad"] != "W"})
    parite = max(abs(t[("K0n", a)][x] - m0[a][x]) for a in R + ["W"] for x in ("sharpe", "cagr", "mdd"))
    out: dict = {"onkayit": "research/tur195_c23_risk_tabani.py docstring (2026-12-18)",
                 "parite_P": round(parite, 6), "parite_tamam": parite < 1e-9, "kollar": {}, "hukum": {}}
    for k in KOLLAR:
        out["kollar"][k] = {x: round(float(np.median([t[(k, a)][x] for a in R])), 4) for x in ("sharpe", "cagr", "mdd")}
        out["kollar"][k]["W"] = {x: t[(k, "W")][x] for x in ("sharpe", "cagr", "mdd")}
    for k in ("K0n", "K1", "K2", "K3"):
        dS = np.array([t[(k, a)]["sharpe"] - t[("K0", a)]["sharpe"] for a in R])
        dM = np.array([t[(k, a)]["mdd"] - t[("K0", a)]["mdd"] for a in R])
        out["hukum"][f"{k}-K0"] = _hukum(dS, dM)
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
