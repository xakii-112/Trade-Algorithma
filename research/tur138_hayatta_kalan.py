"""Tur-138 — geriye dönük seçim (hayatta kalan) yanlılığının ölçümü (Tur-136 denetimi K2).

SORU: canlı quant motorunun ölçülmüş kanıtı (Tur-101/121) bugünün izleme listesiyle (NBIS, ONDS, SNDK, CRWD, NVDA …) geriye
dönük kuruldu. Aynı motor, aynı pencerede, PENCERE BAŞINDAKİ S&P 500 üyeliğinden rastgele 30'luk sepetlerle koşulursa izleme
listesinin sonucu dağılımın neresinde kalır?

ÖN-KAYIT (koşudan ÖNCE yazıldı, 2026-12-06; sonuç görüldükten sonra değişmez — sonradan eklenen her kol "TEŞHİS"):
- Pencere: değerlendirme 2018-01-02 → 2026-11-30; veri 2015-06-01'den (motor 252 bar ısınır, `warmup_bars=260`).
- Evren U: `nihai.data.pit_universe.sp500_as_of("2017-12-29")` (sonradan çıkarılanlar DAHİL). Veri yfinance günlük
  (auto_adjust). Şart: 2017-12-29'dan önce ≥ 300 bar. KAPSAMA raporlanır: verisi bulunamayan çıkarılmış isimler hayatta
  kalan yanlılığını KISMEN geri getirir (yfinance birleşme/iflas sonrası tickerı tutmaz) → R kolunun sonucu ÜST SINIRDIR.
- Motor: `backtest.backtest_portfolio(..., strategy_mode="quant_trend", disable_kill_switch=True)` — canlı tavanlar,
  varsayılan risk (%1,5 / 3σ), `get_sector` (bilinmeyen → UNKNOWN), maliyet taraf başı %0,1.
- Kollar: W = canlı izleme listesi (`STREAM_SYMBOLS`'ün verisi olan üyeleri; listelenme öncesi barlar yok → isim listelendiği
  gün evrene girer, canlı listenin GELECEK bilgisi budur); R_k = U'dan tohumlu (k) rastgele 30'luk sepet, k = 1..40.
  Bilgi: SPY al-tut, 60/40 SPY/IEF (günlük yeniden dengeleme).
- Ölçü: değerlendirme penceresinde yıllık Sharpe (rf = 0), CAGR, MDD (motor özkaynak eğrisinden).
- Hüküm (betimleyici, kapı DEĞİL): W'nin Sharpe yüzdeliği R dağılımında ≥ %90 → "izleme listesi seçimi ölçülen sonucu belirgin
  şişiriyor"; ≤ %60 → "seçim yanlılığı bu ölçüde görünmüyor"; arası "belirsiz".

python -m research.tur138_hayatta_kalan --asama indir|kos|rapor|teshis [--isci 6]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VERI = Path.home() / "nihai_hist" / "tur138" / "veri"
SONUC = Path.home() / "nihai_hist" / "tur138" / "sonuc.jsonl"
KARNE = ROOT / "data" / "tur138_hayatta_kalan_karnesi.json"
UYELIK_GUNU = "2017-12-29"
BAS_VERI, DEG_BAS, DEG_SON = "2015-06-01", "2018-01-02", "2026-11-30"
N_SEPET, SEPET_BOY, MIN_BAR_ONCE = 40, 30, 300


def _izleme() -> list[str]:
    from dotenv import dotenv_values
    v = dotenv_values(ROOT / ".env").get("STREAM_SYMBOLS") or ""
    return [s.strip().upper() for s in v.split(",") if s.strip()]


def _dosya(s: str) -> Path:
    return VERI / f"{s.replace('.', '-')}.csv"


def indir() -> dict:
    """Evren + izleme listesi + SPY/IEF günlük verisi (önbellek; olanı yeniden indirmez)."""
    import yfinance as yf

    from nihai.data.pit_universe import sp500_as_of
    VERI.mkdir(parents=True, exist_ok=True)
    U = sorted({s.replace(".", "-") for s in sp500_as_of(UYELIK_GUNU)})
    (VERI.parent / "evren.json").write_text(json.dumps({"uyelik_gunu": UYELIK_GUNU, "U": U}), encoding="utf-8")
    hepsi = sorted(set(U) | set(_izleme()) | {"SPY", "IEF"})
    eksik = [s for s in hepsi if not _dosya(s).exists()]
    print(f"evren {len(U)} · toplam {len(hepsi)} · indirilecek {len(eksik)}", flush=True)
    for i in range(0, len(eksik), 40):
        parca = eksik[i:i + 40]
        try:
            df = yf.download(parca, start=BAS_VERI, end="2026-12-01", auto_adjust=True, group_by="ticker",
                             threads=False, progress=False)
        except Exception as e:  # noqa: BLE001
            print("indirme hatası", parca[:3], e, flush=True)
            continue
        for s in parca:
            try:
                d = df[s] if isinstance(df.columns, pd.MultiIndex) else df
            except KeyError:
                continue
            d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
            if len(d):
                d.to_csv(_dosya(s))
        print(f"  {min(i + 40, len(eksik))}/{len(eksik)}", flush=True)
        time.sleep(1.0)
    return kapsama()


def yukle(s: str) -> pd.DataFrame | None:
    p = _dosya(s)
    if not p.exists():
        return None
    d = pd.read_csv(p, index_col=0, parse_dates=True)
    d.index = pd.DatetimeIndex(d.index).tz_localize(None) if getattr(d.index, "tz", None) else pd.DatetimeIndex(d.index)
    d = d[(d.index >= BAS_VERI) & (d.index <= DEG_SON)]
    d = d[["open", "high", "low", "close", "volume"]].dropna()
    return d if len(d) else None


def _sepet_verisi(semboller: list[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for s in semboller:
        d = yukle(s)
        if d is not None and len(d) > 300:
            out[s] = d
    return out


def kapsama() -> dict:
    ev = json.loads((VERI.parent / "evren.json").read_text(encoding="utf-8"))
    U = ev["U"]
    uygun, verisiz, kisa = [], [], []
    for s in U:
        d = yukle(s)
        if d is None:
            verisiz.append(s)
        elif (d.index < UYELIK_GUNU).sum() < MIN_BAR_ONCE:
            kisa.append(s)
        else:
            uygun.append(s)
    return {"U": len(U), "uygun": uygun, "verisiz": verisiz, "kisa": kisa}


def _kos_sepet(arg: tuple[str, list[str]]) -> dict:
    ad, semboller = arg
    import warnings
    warnings.filterwarnings("ignore")
    os.environ.setdefault("NIHAI_DISABLE_FILE_LOG", "1")
    from nihai.execution import backtest as B
    data = _sepet_verisi(semboller)
    r = B.backtest_portfolio(list(data), "1d", data=data, strategy_mode="quant_trend", disable_kill_switch=True,
                             initial_equity=1_000_000.0, warmup_bars=260)
    eq = pd.Series(r.equity_curve[1:len(r.equity_curve) - 1] if len(r.equity_curve) > 2 else [])
    idx = sorted(set().union(*[set(d.index) for d in data.values()]))
    olcu = _olcu_egri([float(x) for x in r.equity_curve if x is not None], idx)
    return {"ad": ad, "n": len(data), "semboller": sorted(data), "islem": r.trades_count, **olcu, "_n_eq": len(eq)}


def _olcu_egri(equity_curve: list[float], idx: list) -> dict:
    """Motor eğrisi: [başlangıç] + her zaman damgası için bir nokta (+ BT_END). Değerlendirme penceresine kırpılır."""
    e = np.asarray(equity_curve[1:1 + len(idx)], dtype=float)
    t = pd.DatetimeIndex(idx[:len(e)])
    m = (t >= DEG_BAS) & (t <= DEG_SON)
    e = e[m]
    if e.size < 50:
        return {"sharpe": None, "cagr": None, "mdd": None}
    # Tur-157 (BULGU-157-O11, Gemini 9. nesil): özkaynak ≤ 0'a indiğinde `diff/e[:-1]` negatif paydayla zararları KÂR
    # gösteriyor (sahte Sharpe +0,07), negatif tabanın kesirli kuvveti CAGR = NaN veriyordu. İflas: CAGR −1, MDD 1,
    # Sharpe ölçülemez. Ayrıca yıl = ARALIK sayısı / 252 (nokta sayısı değil; 253 noktalı tam yılda CAGR %99,45 çıkıyordu).
    if not np.all(np.isfinite(e)) or float(np.min(e)) <= 0.0:
        return {"sharpe": None, "cagr": -1.0, "mdd": 1.0, "iflas": True}
    r = np.diff(e) / e[:-1]
    sd = float(r.std(ddof=1))
    mu_r = float(r.mean())
    sh = float(mu_r / sd * math.sqrt(252)) if sd > 1e-12 * max(1.0, abs(mu_r)) else 0.0
    yil = (e.size - 1) / 252
    cagr = float((e[-1] / e[0]) ** (1 / yil) - 1)
    mdd = float(np.max(1 - e / np.maximum.accumulate(e)))
    return {"sharpe": round(sh, 4), "cagr": round(cagr, 4), "mdd": round(mdd, 4)}


def kos(isci: int = 6) -> None:
    kp = kapsama()
    uygun = kp["uygun"]
    izl = [s.replace(".", "-") for s in _izleme()]
    gorevler = [("W", izl)]
    for k in range(1, N_SEPET + 1):
        gorevler.append((f"R{k:02d}", random.Random(k).sample(uygun, SEPET_BOY)))
    SONUC.parent.mkdir(parents=True, exist_ok=True)
    yapildi = set()
    if SONUC.exists():
        yapildi = {json.loads(x)["ad"] for x in SONUC.read_text(encoding="utf-8").splitlines() if x.strip()}
    kalan = [g for g in gorevler if g[0] not in yapildi]
    print(f"uygun evren {len(uygun)}/{kp['U']} · verisiz {len(kp['verisiz'])} · kısa {len(kp['kisa'])} · görev {len(kalan)}",
          flush=True)
    with ProcessPoolExecutor(max_workers=isci) as ex:
        for sonuc in ex.map(_kos_sepet, kalan):
            with SONUC.open("a", encoding="utf-8") as f:
                f.write(json.dumps(sonuc) + "\n")
            print(sonuc["ad"], sonuc["n"], sonuc["sharpe"], sonuc["cagr"], sonuc["mdd"], flush=True)


def _pasif() -> dict:
    spy, ief = yukle("SPY"), yukle("IEF")
    if spy is None or ief is None:
        return {}
    out = {}
    for ad, w in (("SPY", 1.0), ("60/40", 0.6)):
        r_s = spy["close"].pct_change()
        r = r_s if ad == "SPY" else w * r_s + (1 - w) * ief["close"].pct_change().reindex(r_s.index)
        r = r[(r.index >= DEG_BAS) & (r.index <= DEG_SON)].dropna()
        if r.empty:
            continue
        e = np.r_[1.0, (1.0 + r.to_numpy(float)).cumprod()]
        sd = float(r.std(ddof=1)) if len(r) >= 2 else 0.0
        mu_r = float(r.mean())
        sh = round(float(mu_r / sd * math.sqrt(252)), 4) if sd > 1e-12 * max(1.0, abs(mu_r)) else 0.0
        cagr = -1.0 if e[-1] <= 0.0 else round(float(e[-1] ** (252 / len(r)) - 1), 4)
        out[ad] = {"sharpe": sh,
                   "cagr": cagr,
                   "mdd": round(float(np.max(1.0 - e / np.maximum.accumulate(e))), 4)}
    return out


def rapor() -> dict:
    satir = [json.loads(x) for x in SONUC.read_text(encoding="utf-8").splitlines() if x.strip()]
    W = next(s for s in satir if s["ad"] == "W")
    r_tumu = [s for s in satir if s["ad"] != "W"]
    R = [s for s in r_tumu if s.get("sharpe") is not None]
    r_eksik = len(r_tumu) - len(R)
    rs = np.array([s["sharpe"] for s in R], dtype=float)
    if W.get("sharpe") is None or not R:
        yuzdelik: float | None = None
        hukum = "ölçülemedi"
    else:
        yuzdelik = float((rs < W["sharpe"]).mean() * 100)
        hukum = ("izleme listesi seçimi ölçülen sonucu belirgin şişiriyor" if yuzdelik >= 90
                 else "seçim yanlılığı bu ölçüde görünmüyor" if yuzdelik <= 60 else "belirsiz")
    kp = kapsama()
    r_ozet = {
        "n": len(R),
        "eksik": r_eksik,
        "sharpe_medyan": round(float(np.median(rs)), 4) if R else None,
        "sharpe_p10": round(float(np.percentile(rs, 10)), 4) if R else None,
        "sharpe_p90": round(float(np.percentile(rs, 90)), 4) if R else None,
        "cagr_medyan": round(float(np.median([s["cagr"] for s in R])), 4) if R else None,
        "mdd_medyan": round(float(np.median([s["mdd"] for s in R])), 4) if R else None,
    }
    k = {"onkayit": "research/tur138_hayatta_kalan.py docstring (2026-12-06)", "pencere": [DEG_BAS, DEG_SON],
         "evren": {"uyelik_gunu": UYELIK_GUNU, "U": kp["U"], "uygun": len(kp["uygun"]), "verisiz": len(kp["verisiz"]),
                   "kisa": len(kp["kisa"]), "verisiz_ornek": kp["verisiz"][:25]},
         "W": W, "R": r_ozet,
         "W_sharpe_yuzdeligi": round(yuzdelik, 1) if yuzdelik is not None else None,
         "hukum": hukum, "pasif": _pasif()}
    KARNE.write_text(json.dumps(k, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({x: k[x] for x in ("evren", "W", "R", "W_sharpe_yuzdeligi", "hukum", "pasif")}, indent=1,
                     ensure_ascii=False, default=str))
    return k


# ── TEŞHİS (SONRADAN, kapısız — rapor görüldükten sonra eklendi; ön-kayıtlı hükmü DEĞİŞTİRMEZ) ─────────────────
TESHIS = Path.home() / "nihai_hist" / "tur138" / "teshis.jsonl"


def _teshis_sepet(arg: tuple[str, list[str]]) -> dict:
    """Aynı sepet: (a) eşit ağırlıklı al-tut (günlük yeniden dengeleme) — zamanlamanın değeri; (b) Tur-121 hedef-ağırlık
    kurucusu EWMAC (σ hedefi %15, canlı tavanlar) — projenin kendi önerdiği alternatif."""
    ad, semboller = arg
    import warnings
    warnings.filterwarnings("ignore")
    from nihai.config import get_sector
    from nihai.signals import quant_portfoy as QP
    data = _sepet_verisi(semboller)
    C = pd.DataFrame({s: d["close"] for s, d in data.items()}).sort_index()
    r = C.pct_change()
    r = r[(r.index >= DEG_BAS) & (r.index <= DEG_SON)]
    ew = r.mean(axis=1, skipna=True).dropna()

    def _o(x: pd.Series) -> dict:
        e = (1 + x).cumprod()
        return {"sharpe": round(float(x.mean() / x.std(ddof=1) * math.sqrt(252)), 4),
                "cagr": round(float(e.iloc[-1] ** (252 / len(x)) - 1), 4),
                "mdd": round(float(np.max(1 - e / np.maximum.accumulate(e))), 4)}
    tw = QP.kos(data, QP.Ayar(skor="ewmac"), {s: get_sector(s) for s in data}, bas=DEG_BAS)["r"]
    tw = tw[(tw.index >= DEG_BAS) & (tw.index <= DEG_SON)]
    return {"ad": ad, "ew_al_tut": _o(ew), "tw_ewmac": _o(tw)}


def teshis(isci: int = 6) -> None:
    satir = [json.loads(x) for x in SONUC.read_text(encoding="utf-8").splitlines() if x.strip()]
    gorev = [(s["ad"], s["semboller"]) for s in satir]
    with ProcessPoolExecutor(max_workers=isci) as ex:
        out = list(ex.map(_teshis_sepet, gorev))
    TESHIS.write_text("\n".join(json.dumps(o) for o in out) + "\n", encoding="utf-8")
    motor = {s["ad"]: s for s in satir}
    W = next(o for o in out if o["ad"] == "W")
    R = [o for o in out if o["ad"] != "W"]
    fark = np.array([motor[o["ad"]]["sharpe"] - o["ew_al_tut"]["sharpe"] for o in R])
    tw_fark = np.array([o["tw_ewmac"]["sharpe"] - motor[o["ad"]]["sharpe"] for o in R])
    ozet = {"W": {"motor": motor["W"]["sharpe"], "ew_al_tut": W["ew_al_tut"], "tw_ewmac": W["tw_ewmac"]},
            "R_medyan": {"motor": float(np.median([motor[o["ad"]]["sharpe"] for o in R])),
                         "ew_al_tut": float(np.median([o["ew_al_tut"]["sharpe"] for o in R])),
                         "tw_ewmac": float(np.median([o["tw_ewmac"]["sharpe"] for o in R])),
                         "ew_cagr": float(np.median([o["ew_al_tut"]["cagr"] for o in R])),
                         "tw_cagr": float(np.median([o["tw_ewmac"]["cagr"] for o in R])),
                         "ew_mdd": float(np.median([o["ew_al_tut"]["mdd"] for o in R])),
                         "tw_mdd": float(np.median([o["tw_ewmac"]["mdd"] for o in R]))},
            "motor_eksi_ew_sharpe": {"medyan": round(float(np.median(fark)), 4), "pozitif_pay": round(float((fark > 0).mean()), 3)},
            "tw_eksi_motor_sharpe": {"medyan": round(float(np.median(tw_fark)), 4), "pozitif_pay": round(float((tw_fark > 0).mean()), 3)}}
    k = json.loads(KARNE.read_text(encoding="utf-8"))
    k["teshis_sonradan"] = ozet
    KARNE.write_text(json.dumps(k, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(ozet, indent=1, ensure_ascii=False))


def _cli() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--asama", choices=("indir", "kos", "rapor", "teshis"), required=True)
    a.add_argument("--isci", type=int, default=6)
    ns = a.parse_args()
    if ns.asama == "indir":
        k = indir()
        print({x: (len(v) if isinstance(v, list) else v) for x, v in k.items()})
    elif ns.asama == "kos":
        kos(ns.isci)
    elif ns.asama == "teshis":
        teshis(ns.isci)
    else:
        rapor()
    return 0


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    sys.exit(_cli())
