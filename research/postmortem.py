"""
postmortem.py — Haftalık/aylık post-mortem rapor üreticisi (A1).

Kaynak: data/trades.csv (signal_engine.log_trade_csv ile her kapanışta yazılır) +
data/equity_curve.csv (main.append_equity_point). İkisi de makine-okur → bu modül
trade_log.txt'yi PARSE ETMEZ (kırılganlık yok).

Üretilen: WR, profit factor, expectancy, ortalama kazanç/kayıp, toplam PnL, Sharpe
(işlem-bazlı), max drawdown (equity eğrisinden), en iyi/kötü işlem, strateji/sektör
kırılımı → Markdown. Alfa İDDİASI YOK; dürüst muhasebe (docs/EDGE_FINDINGS.md ilkesi).

Kullanım:
    python -m research.postmortem                      # tüm geçmiş, stdout + dosya
    python -m research.postmortem --period 7d          # son 7 gün
    python -m research.postmortem --period 30d --telegram   # özet Telegram'a
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from datetime import UTC, datetime, timedelta
from pathlib import Path

from nihai import zaman_sozlesmesi as zs
from nihai.config import DATA_DIR
from nihai.console import ensure_utf8_stdout
from nihai.execution.backtest import max_drawdown

TRADES_CSV = DATA_DIR / "trades.csv"
EQUITY_CSV = DATA_DIR / "equity_curve.csv"
# Tur-198 (N3): R çarpanı minik riskli işlemlerin esiriydi (canlı defter: risk_dollars en düşük 0,22 $; EG [gizli] tek başına
# ortalamayı sürüklüyordu → ham ort. −0,53R ↔ ortanca −0,18R ↔ ΣPnL/Σrisk −0,25R). Ham ortalama KALIR, yanına sağlam üçlü.
R_KIRP = 5.0          # stop-yönetimli sistemde |R| > 5 ancak minik risk ya da boşlukla oluşur (planlanan RR ~3)
KUCUK_RISK = 10.0     # $ — altında R birkaç sentlik hareketle onlarca birim yazar


def _parse_period(period: str | None) -> timedelta | None:
    """'7d' / '30d' / '12h' / 'all' → timedelta (None = sınırsız)."""
    if not period or period.lower() == "all":
        return None
    period = period.strip().lower()
    units = {"d": "days", "h": "hours", "w": "weeks"}
    unit = period[-1]
    if unit in units and period[:-1].isdigit():
        return timedelta(**{units[unit]: int(period[:-1])})
    raise ValueError(f"Geçersiz period: {period!r} (örn. 7d, 30d, 12h, all)")


def load_trades(period: str | None = None) -> list[dict]:
    """data/trades.csv'yi oku; period verilirse exit_time'a göre filtrele."""
    if not TRADES_CSV.exists():
        return []
    cutoff = None
    delta = _parse_period(period)
    if delta is not None:
        # Tur-198 (N13): `exit_time` ET'dir; yerel `datetime.now()` ile kıyas pencereyi saatlerce kaydırıyordu.
        cutoff = datetime.now(UTC) - delta
    rows: list[dict] = []
    dilim = zs.SOZLESME[("trades.csv", "exit_time")]
    with TRADES_CSV.open(encoding="utf-8-sig", newline="") as f:      # BOM'lu defterde ilk kolon okunmuyordu (Tur-202)
        for row in csv.DictReader(f):
            xt = zs.utc(row.get("exit_time", ""), dilim)
            if cutoff is not None and (xt is None or xt < cutoff):
                continue
            rows.append(row)
    return rows


def load_equity(period: str | None = None) -> list[float]:
    """data/equity_curve.csv'den equity serisi (period filtreli)."""
    if not EQUITY_CSV.exists():
        return []
    cutoff = None
    delta = _parse_period(period)
    if delta is not None:
        cutoff = datetime.now(UTC) - delta
    series: list[float] = []
    dilim = zs.SOZLESME[("equity_curve.csv", "timestamp")]
    with EQUITY_CSV.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ts = zs.utc(row.get("timestamp", ""), dilim)
            if cutoff is not None and (ts is None or ts < cutoff):
                continue
            v = _sonlu(row.get("equity"))
            if v is not None:
                series.append(v)
    return series


def _sonlu_pnl(row: dict) -> float | None:
    raw = row.get("realized_pnl")
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    try:
        v = float(raw)
    except (ValueError, TypeError):
        return None
    return v if math.isfinite(v) else None


def _f(row: dict, key: str) -> float:
    raw = row.get(key)
    if isinstance(raw, bool):
        return 0.0
    try:
        return float(raw or 0.0)
    except (ValueError, TypeError):
        return 0.0


def r_ozeti(trades: list[dict]) -> dict:
    """R çarpanının SAĞLAM özeti (Tur-198, N3). Ham ortalama uçlara (minik risk, boşluk) esirdir; ortanca, dolar ağırlıklı
    (ΣPnL / Σrisk — her işlem riskiyle ağırlıklı) ve ±`R_KIRP`'te kırpılmış ortalama birlikte okunur."""
    rs: list[float] = []
    pnl_t = risk_t = 0.0
    kucuk = 0
    for t in trades:
        r = _sonlu(t.get("r_multiple"))
        if r is None:
            continue
        rs.append(r)
        p, rd = _sonlu_pnl(t), _sonlu(t.get("risk_dollars"))
        if p is not None and rd is not None and rd > 0:
            pnl_t += p
            risk_t += rd
            kucuk += rd < KUCUK_RISK
    if not rs:
        return {"n": 0, "ortalama": 0.0, "ortanca": 0.0, "dolar_agirlikli": 0.0, "kirpilmis": 0.0, "uc": 0,
                "kucuk_risk": 0}
    return {
        "n": len(rs),
        "ortalama": statistics.mean(rs),
        "ortanca": statistics.median(rs),
        "dolar_agirlikli": (pnl_t / risk_t) if risk_t > 0 else 0.0,
        "kirpilmis": statistics.mean(max(-R_KIRP, min(R_KIRP, r)) for r in rs),
        "uc": sum(1 for r in rs if abs(r) > R_KIRP),
        "kucuk_risk": kucuk,
    }


def _sonlu(raw: object) -> float | None:
    if isinstance(raw, bool) or raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    try:
        v = float(raw)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return None
    return v if math.isfinite(v) else None


def compute_metrics(trades: list[dict], equity: list[float]) -> dict:
    """İşlem listesinden temel performans metrikleri."""
    gecerli: list[tuple[dict, float]] = []
    for t in trades:
        v = _sonlu_pnl(t)
        if v is not None:
            gecerli.append((t, v))
    pnls = [v for _, v in gecerli]
    n = len(pnls)
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    total = sum(pnls)
    pf = (gross_win / gross_loss) if gross_loss > 0 else (math.inf if gross_win > 0 else 0.0)
    expectancy = (total / n) if n else 0.0
    sharpe = 0.0
    t_stat = 0.0
    if n > 1:
        sd = statistics.pstdev(pnls)
        if sd > 0 and math.isfinite(sd):
            sharpe = statistics.mean(pnls) / sd
            t_stat = sharpe * math.sqrt(n)
    r = r_ozeti(trades)
    return {
        "n": n,
        "win_rate": (len(wins) / n * 100) if n else 0.0,
        "wins": len(wins), "losses": len(losses),
        "profit_factor": pf,
        "expectancy": expectancy,
        "total_pnl": total,
        "avg_win": (statistics.mean(wins) if wins else 0.0),
        "avg_loss": (statistics.mean(losses) if losses else 0.0),
        "avg_r": r["ortalama"],
        "r": r,
        "sharpe_trade": sharpe,
        "t_stat": t_stat,
        "max_drawdown_pct": max_drawdown(equity) if equity else 0.0,
        "best": max(gecerli, key=lambda kv: kv[1])[0] if gecerli else None,
        "worst": min(gecerli, key=lambda kv: kv[1])[0] if gecerli else None,
    }


def _breakdown(trades: list[dict], key: str) -> list[tuple[str, int, float]]:
    """key (strategy/sector) bazında (ad, işlem, toplam_pnl) — pnl'e göre azalan."""
    agg: dict[str, list[float]] = {}
    for t in trades:
        v = _sonlu_pnl(t)
        if v is None:
            continue
        agg.setdefault(t.get(key) or "—", []).append(v)
    out = [(name, len(v), sum(v)) for name, v in agg.items()]
    return sorted(out, key=lambda x: x[2], reverse=True)


def _pf_str(pf: float) -> str:
    return "∞" if pf == math.inf else f"{pf:.2f}"


def render_markdown(trades: list[dict], equity: list[float], period: str | None) -> str:
    m = compute_metrics(trades, equity)
    label = period or "tüm geçmiş"
    lines = [
        f"# Post-Mortem Raporu — {label}",
        f"_Üretim: {datetime.now():%Y-%m-%d %H:%M} · kaynak: data/trades.csv_",
        "",
        "> Alfa iddiası yok; dürüst muhasebe (docs/EDGE_FINDINGS.md).",
        "",
        "## Özet",
        "",
        "| Metrik | Değer |",
        "|---|---|",
        f"| İşlem sayısı | {m['n']} |",
        f"| Kazanma oranı (WR) | {m['win_rate']:.1f}% ({m['wins']}K/{m['losses']}Z) |",
        f"| Profit Factor | {_pf_str(m['profit_factor'])} |",
        f"| Expectancy ($/işlem) | {m['expectancy']:+.2f} |",
        f"| Ortalama R (ham — uçlara duyarlı) | {m['avg_r']:+.2f} |",
        f"| R ortancası | {m['r']['ortanca']:+.2f} |",
        f"| Dolar ağırlıklı R (ΣPnL / Σrisk) | {m['r']['dolar_agirlikli']:+.2f} |",
        f"| Kırpılmış ort. R (±{R_KIRP:g}R; uç {m['r']['uc']}, risk<{KUCUK_RISK:g}$ {m['r']['kucuk_risk']}) "
        f"| {m['r']['kirpilmis']:+.2f} |",
        f"| Toplam PnL | {m['total_pnl']:+,.2f} |",
        f"| Ort. kazanç / kayıp | {m['avg_win']:+,.2f} / {m['avg_loss']:+,.2f} |",
        f"| Sharpe (işlem-bazlı, ort/std) | {m['sharpe_trade']:.2f} |",
        f"| t-istatistiği (anlamlılık, ort/std·√n) | {m['t_stat']:.2f} |",
        f"| Max drawdown | {m['max_drawdown_pct']:.1f}% |",
        "",
    ]
    if m["best"] and m["worst"]:
        b, w = m["best"], m["worst"]
        lines += [
            "## Uç işlemler",
            "",
            f"- **En iyi:** {b.get('symbol')} {b.get('strategy')} "
            f"→ {_f(b,'realized_pnl'):+,.2f} ({b.get('exit_trigger')})",
            f"- **En kötü:** {w.get('symbol')} {w.get('strategy')} "
            f"→ {_f(w,'realized_pnl'):+,.2f} ({w.get('exit_trigger')})",
            "",
        ]
    for key, title in (("strategy", "Strateji"), ("sector", "Sektör")):
        bd = _breakdown(trades, key)
        if bd and any(name != "—" for name, _, _ in bd):
            lines += [f"## {title} kırılımı", "", f"| {title} | İşlem | Toplam PnL |", "|---|---|---|"]
            lines += [f"| {name} | {cnt} | {pnl:+,.2f} |" for name, cnt, pnl in bd]
            lines.append("")
    return "\n".join(lines)


def _telegram_summary(trades: list[dict], equity: list[float], period: str | None) -> str:
    m = compute_metrics(trades, equity)
    return (
        f"📊 Post-Mortem ({period or 'tüm geçmiş'})\n"
        f"İşlem: {m['n']} | WR: {m['win_rate']:.0f}% | PF: {_pf_str(m['profit_factor'])}\n"
        f"Expectancy: {m['expectancy']:+.2f} | Toplam: {m['total_pnl']:+,.0f}\n"
        f"Sharpe(işlem): {m['sharpe_trade']:.2f} | t-stat: {m['t_stat']:.1f} | "
        f"MaxDD: {m['max_drawdown_pct']:.1f}%"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Post-mortem rapor üreticisi (A1)")
    ap.add_argument("--period", default="all", help="7d | 30d | 12h | all (varsayılan all)")
    ap.add_argument("--out", default="", help="Markdown çıktı yolu (boş → data/postmortem_<tarih>.md)")
    ap.add_argument("--telegram", action="store_true", help="Özeti Telegram'a gönder")
    ap.add_argument("--no-file", action="store_true", help="Dosyaya yazma, sadece stdout")
    args = ap.parse_args()

    trades = load_trades(args.period)
    equity = load_equity(args.period)
    if not trades:
        print(f"[postmortem] {args.period} için kapanmış işlem yok (data/trades.csv).")
        return

    md = render_markdown(trades, equity, args.period)
    print(md)

    if not args.no_file:
        out = Path(args.out) if args.out else DATA_DIR / f"postmortem_{datetime.now():%Y%m%d}.md"
        out.write_text(md, encoding="utf-8")
        print(f"\n[postmortem] yazıldı: {out}")

    if args.telegram:
        try:
            from nihai.notifier.telegram_bot import send
            send(_telegram_summary(trades, equity, args.period))
            print("[postmortem] Telegram özeti gönderildi.")
        except Exception as e:
            print(f"[postmortem] Telegram gönderilemedi: {e}")


if __name__ == "__main__":
    ensure_utf8_stdout()   # Tur-24: yönlendirilmiş stdout'ta cp1254 çökmesini önle
    main()
