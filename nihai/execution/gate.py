"""
gate.py — Backtest → Paper → Canlı yetkilendirme kapısı.

PDF Referansları:
- Madde 52 : Dağıtım kapısı (kâğıt üzerinde mükemmel ama canlıda bozuk olanı
             gerçek parayla test etmeyi engeller)

Kullanım:
    python gate.py --check logs/backtest_AAPL_1d_20260531_230452.json
    python gate.py --parity backtest.json paper.json

Mantık:
- Backtest sonucu yüksek standartları (min işlem, expectancy>0, MDD<25, MC ruin<5%)
  geçerse "BACKTEST_OK"
- Paper sonucu backtest'le karşılaştırılır (expectancy parity ±%50)
- İki kapı da geçerse "LIVE_READY" — aksi halde "BLOCKED" gerekçesiyle
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from nihai.console import ensure_utf8_stdout

# Eşikler (config'e taşınabilir)
MIN_TRADES = 30
PAPER_MIN_TRADES = 30           # Tur-203: paper tarafı da örneklem ister (3 işlemle "uyumlu" denemez)
MIN_WIN_RATE = 0.40
MIN_EXPECTANCY = 0.01           # $ / işlem (sembolden bağımsız pozitif)
MAX_DRAWDOWN_PCT = 25.0
MAX_MC_RUIN_PROB = 0.05
PARITY_TOLERANCE_PCT = 0.50      # paper expectancy backtest'in ±%50'sinde olmalı


@dataclass
class GateCheck:
    name: str
    passed: bool
    detail: str


@dataclass
class GateReport:
    label: str                  # BACKTEST | PAPER | PARITY | OVERALL
    passed: bool
    checks: list[GateCheck]
    summary: str = ""

    def to_dict(self) -> dict:
        return {
            "label": self.label, "passed": self.passed,
            "summary": self.summary,
            "checks": [asdict(c) for c in self.checks],
        }


def _sayi(d: dict, k: str) -> float | None:
    """Sonlu sayı ya da None (anahtar yok / None / bool / NaN / dönüştürülemez). `dict.get(k, 0)` anahtar None
    DEĞERLİYKEN None döndürür ve `None >= x` TypeError atar (Tur-127, BULGU-127-33)."""
    raw = d.get(k)
    if isinstance(raw, bool):
        return None
    try:
        v = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def evaluate_backtest_dict(r: dict) -> GateReport:
    """Backtest JSON sözlüğü (BacktestResult.asdict)'ten kapı değerlendirmesi.

    Fail-closed (Tur-127, BULGU-127-33): ölçülmemiş/okunamayan metrik GEÇMEZ (Tur-31: ölçüm yokluğu
    ödüllendirilmez). Monte Carlo yoksa `MC_RUIN_LOW` artık sessizce ATLANMAZ, 'ölçülmedi' diye başarısız
    yazılır — Madde 52 canlıya geçiş kapısıdır; iflas olasılığı sorulmadan PASS vermek kapının sorusunu
    atlamaktır. `max_drawdown_pct=None` eskiden TypeError ile çöküyordu."""
    checks: list[GateCheck] = []
    tc, wr, ex, mdd = (_sayi(r, k) for k in ("trades_count", "win_rate", "expectancy", "max_drawdown_pct"))
    checks.append(GateCheck(
        "MIN_TRADES",
        tc is not None and tc >= MIN_TRADES,
        f"{tc if tc is not None else 'ölçülmedi'} >= {MIN_TRADES}",
    ))
    checks.append(GateCheck(
        "MIN_WIN_RATE",
        wr is not None and MIN_WIN_RATE <= wr <= 1.0,
        (f"{wr*100:.1f}%" if wr is not None else "ölçülmedi") + f" in [{MIN_WIN_RATE*100:.0f}%, 100%]",
    ))
    checks.append(GateCheck(
        "POSITIVE_EXPECTANCY",
        ex is not None and ex >= MIN_EXPECTANCY,
        f"E={ex:+.2f}" if ex is not None else "E=ölçülmedi",
    ))
    checks.append(GateCheck(
        "MAX_DRAWDOWN",
        mdd is not None and 0.0 <= mdd <= MAX_DRAWDOWN_PCT,
        (f"MDD={mdd:.1f}%" if mdd is not None else "MDD=ölçülmedi") + f" in [0%, {MAX_DRAWDOWN_PCT}%]",
    ))
    mc = r.get("monte_carlo") or {}
    ruin = _sayi(mc, "ruin_probability") if isinstance(mc, dict) else None
    # Tur-136 (BULGU-136-Y5): permütasyon yalnız SIRA riskidir; yerine koyarak bootstrap varsa ikisinin BÜYÜĞÜ sınanır.
    ruin_b = _sayi(mc, "ruin_probability_bootstrap") if isinstance(mc, dict) else None
    if isinstance(mc, dict) and (("ruin_probability_bootstrap" in mc and ruin_b is None)
                                 or ("ruin_probability" in mc and ruin is None)
                                 # Tur-202 (BULGU-202-13): bozuk (negatif) olasılık öbürünün büyüğü alınınca gizleniyordu
                                 or any(v is not None and not 0.0 <= v <= 1.0 for v in (ruin, ruin_b))):
        ruin = None
    elif ruin_b is not None:
        ruin = ruin_b if ruin is None else max(ruin, ruin_b)
    checks.append(GateCheck(
        "MC_RUIN_LOW",
        ruin is not None and 0.0 <= ruin <= MAX_MC_RUIN_PROB,
        (f"ruin={ruin*100:.2f}%" if ruin is not None else "ruin=ölçülmedi (Monte Carlo koşulmadı)")
        + f" in [0%, {MAX_MC_RUIN_PROB*100:.0f}%]",
    ))
    all_passed = all(c.passed for c in checks)
    return GateReport(
        label="BACKTEST", passed=all_passed, checks=checks,
        summary=f"{r.get('symbol', '?')} {r.get('interval', '?')}: "
                f"{'PASS' if all_passed else 'FAIL'}",
    )


def evaluate_parity(backtest: dict, paper: dict) -> GateReport:
    """Paper sonucu backtest'le karşılaştır — expectancy ±%X tolerans.

    Tur-132 (BULGU-132-Y12, Gemini 5. denetim): Tur-127'de `evaluate_backtest_dict` `_sayi` ile fail-closed yapılırken
    bu fonksiyon atlanmıştı — `expectancy=None` `abs(None)` TypeError atıyor, HİÇ ölçüm içermeyen `({}, {})` ise
    varsayılan 0'larla `passed=True` (fail-open) dönüyordu. Ölçülmeyen metrik kapıyı GEÇEMEZ."""
    bt_e, pp_e = _sayi(backtest, "expectancy"), _sayi(paper, "expectancy")
    bt_wr, pp_wr = _sayi(backtest, "win_rate"), _sayi(paper, "win_rate")
    if None in (bt_e, pp_e, bt_wr, pp_wr):
        eksik = [ad for ad, v in (("backtest.expectancy", bt_e), ("paper.expectancy", pp_e),
                                  ("backtest.win_rate", bt_wr), ("paper.win_rate", pp_wr)) if v is None]
        checks = [GateCheck("PARITY_OLCUM", False, "ölçülmedi: " + ", ".join(eksik))]
        return GateReport(label="PARITY", passed=False, checks=checks, summary="FAIL (eksik ölçüm)")
    assert bt_e is not None and pp_e is not None and bt_wr is not None and pp_wr is not None
    if abs(bt_e) < 0.01:
        parity_ok = abs(pp_e) < 1.0
        detail = f"backtest E~0 ({bt_e:+.2f}), paper E={pp_e:+.2f}"
    else:
        ratio = (pp_e - bt_e) / abs(bt_e)
        parity_ok = abs(ratio) <= PARITY_TOLERANCE_PCT
        detail = f"backtest E={bt_e:+.2f}, paper E={pp_e:+.2f}, sapma {ratio*100:+.1f}%"
    checks = [GateCheck("EXPECTANCY_PARITY", parity_ok, detail)]
    # WR parity (sertif eşiği yumuşak)
    wr_diff = abs(pp_wr - bt_wr)
    wr_ok = (0.0 <= bt_wr <= 1.0) and (0.0 <= pp_wr <= 1.0) and (wr_diff <= 0.15)
    wr_not = "" if (0.0 <= bt_wr <= 1.0 and 0.0 <= pp_wr <= 1.0) else " (geçersiz oran aralığı [0,1])"
    checks.append(GateCheck(
        "WIN_RATE_PARITY",
        wr_ok,
        f"WR bt={bt_wr*100:.1f}% paper={pp_wr*100:.1f}% diff={wr_diff*100:.1f}pp{wr_not}",
    ))
    # Tur-203 (BULGU-203-23): paper örneklemi hiç sorulmuyordu; 1 işlemlik paper "PARITY PASS" → LIVE_READY olabiliyordu.
    pp_n = _sayi(paper, "trades_count")
    checks.append(GateCheck("PAPER_MIN_TRADES", pp_n is not None and pp_n >= PAPER_MIN_TRADES,
                            f"{pp_n if pp_n is not None else 'ölçülmedi'} >= {PAPER_MIN_TRADES}"))
    all_passed = all(c.passed for c in checks)
    return GateReport(
        label="PARITY", passed=all_passed, checks=checks,
        summary=f"{'PASS' if all_passed else 'FAIL'}",
    )


def print_report(rep: GateReport) -> None:
    print(f"\n{'='*64}")
    print(f" GATE: {rep.label} - {'PASS' if rep.passed else 'BLOCKED'}")
    print(f" {rep.summary}")
    print("=" * 64)
    for c in rep.checks:
        mark = "[OK]" if c.passed else "[X] "
        print(f"  {mark} {c.name:<25} {c.detail}")
    print()


def main():
    ap = argparse.ArgumentParser(description="Madde 52 — Backtest/Paper/Live kapısı")
    ap.add_argument("--check", help="Backtest JSON dosyasını kapıya sok")
    ap.add_argument("--parity", nargs=2, metavar=("BACKTEST", "PAPER"),
                    help="Backtest ve paper JSON'ları karşılaştır")
    args = ap.parse_args()

    if args.check:
        data = json.loads(Path(args.check).read_text(encoding="utf-8"))
        rep = evaluate_backtest_dict(data)
        print_report(rep)
        return

    if args.parity:
        bt = json.loads(Path(args.parity[0]).read_text(encoding="utf-8"))
        pp = json.loads(Path(args.parity[1]).read_text(encoding="utf-8"))
        bt_rep = evaluate_backtest_dict(bt)
        print_report(bt_rep)
        par_rep = evaluate_parity(bt, pp)
        print_report(par_rep)
        live_ready = bt_rep.passed and par_rep.passed
        print(f"{'='*64}\n  LIVE_READY: {live_ready}\n{'='*64}\n")
        return

    ap.print_help()


if __name__ == "__main__":
    ensure_utf8_stdout()   # Tur-24: yönlendirilmiş stdout'ta cp1254 çökmesini önle
    main()
