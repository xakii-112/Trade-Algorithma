"""Tur-139 — canlı quant motorunun al-tuta karşı kaybının AYRIŞTIRILMASI (Tur-138 teşhisinin ön-kayıtlı devamı).

Tur-138 TEŞHİS (sonradan, kapısız): 2017-12-29 S&P 500 üyeliğinden 40 rastgele 30'luk sepette canlı motor, aynı sepetin eşit
ağırlıklı al-tutunun 40/40 gerisinde (medyan Sharpe 0,303 ↔ 0,643) ve düşüşü de azaltmıyor (%43,5 ↔ %40,8). Hangi kural?

ÖN-KAYIT (2026-12-06, koşudan ÖNCE; sonuç görüldükten sonra eklenen her kol "TEŞHİS"):
- Veri/evren/pencere/sepetler: Tur-138'in AYNISI (`~/nihai_hist/tur138`, aynı 40 tohumlu sepet + W). Motor
  `backtest_portfolio(quant_trend, disable_kill_switch=True)`; her kol TEK değişken değiştirir (süreç içi, geçici):
    M0  canlı motor (parite: Tur-138 sonuçlarıyla birebir aynı olmalı — ön-koşul P).
    M1  çıkış kuralı YOK: quant pozisyonunda `PositionManager.check_exit` hiç tetiklenmez (boyut, 3σ risk ve tavanlar
        AYNI; pozisyon dönem sonuna dek tutulur). Giriş zamanlaması korunur, izleyen stop kalkar. (`STOP_SIGMA` büyütmek
        boyutu da küçültürdü — tek değişken olmazdı.)
    M2  sektör tavanı YOK (`max_per_sector_positions = 99`).
    M3  2× risk (`per_trade_risk_pct_directional = 0,03`; diğer tavanlar aynı) — eksik yatırım hipotezi.
- Hipotezler (her biri sepet başına eşleşik ΔSharpe = kol − M0; 40 sepet):
    H1  M1 > M0 sepetlerin ≥ %70'inde VE medyan ΔS > 0  → "izleyen stop değer yok ediyor".
    H2  M2 > M0 sepetlerin ≥ %60'ında VE medyan ΔS > 0  → "sektör tavanı değer yok ediyor".
    H3  M3: medyan |ΔS| < 0,05 VE medyan ΔCAGR > 0     → "getiri açığı eksik yatırımdan, risk-ayarlı açık değil".
- Bağlantı: hiçbir sonuç canlıya otomatik GİRMEZ (strateji değişikliği operatör kararı + yeni ön-kayıt).

python -m research.tur139_motor_ayrisma --asama kos|rapor [--isci 6]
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
SONUC = Path.home() / "nihai_hist" / "tur139" / "sonuc.jsonl"
KARNE = ROOT / "data" / "tur139_motor_ayrisma_karnesi.json"
KOLLAR = ("M0", "M1", "M2", "M3")


def _kos(arg: tuple[str, str, list[str]]) -> dict:
    kol, ad, semboller = arg
    import os
    import warnings
    warnings.filterwarnings("ignore")
    os.environ.setdefault("NIHAI_DISABLE_FILE_LOG", "1")
    from nihai.config import CONFIG
    from nihai.execution import backtest as B

    # Tur-139 düzeltmesi (koşu içinde yakalandı): havuz işçisi YENİDEN KULLANILIR → yama geri alınmazsa sonraki görevlere
    # sızar (Tur-96 dersi). İlk koşuda M2/M3 M1'in çıkışsız yamasını taşıdı (üç kolun medyanı birebir aynı çıktı) → yamalar
    # burada geri alınır VE havuz görev başına taze işçiyle kurulur (`max_tasks_per_child=1`).
    from nihai.risk import position_manager as PMm
    asil_cikis = PMm.PositionManager.check_exit
    asil_sektor = CONFIG.portfolio.max_per_sector_positions
    asil_risk = CONFIG.risk.per_trade_risk_pct_directional
    asil_genel = CONFIG.risk.per_trade_risk_pct
    try:
        if kol == "M1":
            def _cikissiz(self, t, **kw):
                return None if PMm.is_quant_label(t.pos.strategy) else asil_cikis(self, t, **kw)
            PMm.PositionManager.check_exit = _cikissiz   # type: ignore[method-assign]
        elif kol == "M2":
            object.__setattr__(CONFIG.portfolio, "max_per_sector_positions", 99)
        elif kol == "M3":
            object.__setattr__(CONFIG.risk, "per_trade_risk_pct_directional", 0.03)
            # Tur-186 (14Y-2 / T185-1): 13Y-1 min() kırpması M3 2× kolunu 0,02 genel tavanına düşürmesin.
            object.__setattr__(CONFIG.risk, "per_trade_risk_pct", max(asil_genel, 0.03))
        data = T138._sepet_verisi(semboller)
        r = B.backtest_portfolio(list(data), "1d", data=data, strategy_mode="quant_trend", disable_kill_switch=True,
                                 initial_equity=1_000_000.0, warmup_bars=260)
    finally:
        PMm.PositionManager.check_exit = asil_cikis    # type: ignore[method-assign]
        object.__setattr__(CONFIG.portfolio, "max_per_sector_positions", asil_sektor)
        object.__setattr__(CONFIG.risk, "per_trade_risk_pct_directional", asil_risk)
        object.__setattr__(CONFIG.risk, "per_trade_risk_pct", asil_genel)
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


def rapor() -> dict:
    sat = [json.loads(x) for x in SONUC.read_text(encoding="utf-8").splitlines() if x.strip()]
    t = {(d["kol"], d["ad"]): d for d in sat}
    t138 = {d["ad"]: d for d in map(json.loads, T138.SONUC.read_text(encoding="utf-8").splitlines()) if d}
    R = sorted({d["ad"] for d in sat if d["ad"] != "W"})
    parite = max(abs(t[("M0", a)]["sharpe"] - t138[a]["sharpe"]) for a in R + ["W"])

    def fark(k: str, alan: str = "sharpe") -> np.ndarray:
        return np.array([t[(k, a)][alan] - t[("M0", a)][alan] for a in R])
    out: dict = {"onkayit": "research/tur139_motor_ayrisma.py docstring (2026-12-06)", "parite_P": round(parite, 6),
                 "parite_tamam": parite < 1e-9, "kollar": {}}
    for k in KOLLAR:
        out["kollar"][k] = {"sharpe_medyan": round(float(np.median([t[(k, a)]["sharpe"] for a in R])), 4),
                            "cagr_medyan": round(float(np.median([t[(k, a)]["cagr"] for a in R])), 4),
                            "mdd_medyan": round(float(np.median([t[(k, a)]["mdd"] for a in R])), 4),
                            "W": {x: t[(k, "W")][x] for x in ("sharpe", "cagr", "mdd")}}
    d1, d2, d3, d3c = fark("M1"), fark("M2"), fark("M3"), fark("M3", "cagr")
    out["H1"] = {"pozitif_pay": round(float((d1 > 0).mean()), 3), "medyan_dS": round(float(np.median(d1)), 4),
                 "gecti": bool((d1 > 0).mean() >= 0.70 and np.median(d1) > 0)}
    out["H2"] = {"pozitif_pay": round(float((d2 > 0).mean()), 3), "medyan_dS": round(float(np.median(d2)), 4),
                 "gecti": bool((d2 > 0).mean() >= 0.60 and np.median(d2) > 0)}
    out["H3"] = {"medyan_abs_dS": round(float(np.median(np.abs(d3))), 4), "medyan_dCAGR": round(float(np.median(d3c)), 4),
                 "gecti": bool(np.median(np.abs(d3)) < 0.05 and np.median(d3c) > 0)}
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
