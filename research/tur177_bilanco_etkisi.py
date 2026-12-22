"""Tur-177 — Madde 26 bilanço kuralının ÖLÇÜLEN quant kuralı üzerindeki birinci derece etkisi.

Soru: canlı tarama bilançoya 0–2 takvim günü kalan sembole YENİ GİRİŞ yapmaz (`event_guard`), ama hiçbir backtest bu engeli
modellemez (Tur-173 açık kalemi) — canlı kural ölçülen kuraldan sapar. İkinci soru Madde 26'nın açık pozisyon yarısı: bilanço
tepkisinden GEÇEN pozisyonların sonucu ne?

Yöntem (birinci derece, motor DEĞİŞMEDEN): Tur-138'in W sepeti (canlı izleme listesi, 30 sembol, 2018-01-02 → 2026-11-30,
yfinance günlük) `backtest_portfolio(..., "quant_trend")` ile koşulur; `PositionManager` sarmalanarak her kapanış (sembol, dolum günü,
çıkış, PnL, R) yakalanır. Bilanço tarihleri yfinance `get_earnings_dates` (önbellek `~/nihai_hist/tur177`). Sınıflama:
(a) `engelli_giris` — dolum gününden bilançoya 0–2 takvim günü (canlı `event_guard` tamponu); (b) `bilancodan_gecen` — bilanço
TEPKİ günü (öğleden önce açıklandıysa aynı gün, sonra açıklandıysa ertesi iş günü) dolum gününden SONRA ve çıkış gününe kadar.
Birinci derece: engellenen girişin serbest bıraktığı slot/sermaye başka işleme gitmez (yol bağımlılığı ölçülmez).

    python -m research.tur177_bilanco_etkisi --asama veri    # bilanço tarihleri (ağ)
    python -m research.tur177_bilanco_etkisi --asama kos     # W sepeti backtest + kapanışlar
    python -m research.tur177_bilanco_etkisi --asama rapor   # sınıflama + istatistik → data/tur177_bilanco_etkisi_karnesi.json
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path.home() / "nihai_hist" / "tur177"
TARIH_JSON = KOK / "bilanco_tarihleri.json"
ISLEM_CSV = KOK / "w_islemler.csv"
KARNE = Path(__file__).resolve().parents[1] / "data" / "tur177_bilanco_etkisi_karnesi.json"
TAMPON_GUN = 2                     # event_guard(earnings_buffer_days=2)


def _seans_gunu_mu(g: date) -> bool:
    """Tur-185 (13Y-18): takvim ufku içinde NYSE seans takvimini, dışında hafta içi kuralını uygular."""
    from nihai.data.market_calendar import NYSE

    if NYSE.first_session.date() <= g <= NYSE.last_session.date():
        return bool(NYSE.is_session(pd.Timestamp(g)))
    return g.weekday() < 5


def tepki_gunu(zaman: datetime) -> date:
    """Bilanço açıklamasının fiyata yansıdığı İLK seans günü: öğleden önce (BMO) → aynı gün, sonra (AMC) → ertesi iş günü."""
    g = zaman.date()
    if zaman.hour >= 12:
        g = g + timedelta(days=1)
    while not _seans_gunu_mu(g):
        g = g + timedelta(days=1)
    return g


def siniflandir(islemler: pd.DataFrame, tarihler: dict[str, list[datetime]], tampon: int = TAMPON_GUN) -> pd.DataFrame:
    """`islemler` (symbol, dolum, cikis: date) → `engelli_giris`, `bilancodan_gecen` (bool) ve `bilanco_kapsami` (sembolün
    bilanço listesi işlemi kapsıyor mu; kapsamayan satır iki bayrakta da False ve ayrıca işaretli)."""
    out = islemler.copy()
    eng, gec, kap = [], [], []
    for r in out.itertuples(index=False):
        liste = tarihler.get(r.symbol) or []
        gunler = [z.date() for z in liste]
        tepki = [tepki_gunu(z) for z in liste]
        kapsar = bool(gunler) and min(gunler) <= r.dolum
        kap.append(kapsar)
        eng.append(kapsar and any(0 <= (g - r.dolum).days <= tampon for g in gunler))
        gec.append(kapsar and any(r.dolum < t <= r.cikis for t in tepki))
    return out.assign(engelli_giris=eng, bilancodan_gecen=gec, bilanco_kapsami=kap)


def _fark(a: pd.Series, b: pd.Series) -> dict:
    """İki grubun ortalama farkı + Welch t (gruplar ≥ 5 değilse t yok)."""
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    d: dict = {"n_a": int(len(a)), "n_b": int(len(b)),
         "ort_a": float(a.mean()) if len(a) else None, "ort_b": float(b.mean()) if len(b) else None}
    if len(a) >= 5 and len(b) >= 5:
        se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        fark = float(a.mean() - b.mean())
        d["fark"] = fark
        d["t"] = fark / se if se > 0 else None
    return d


def ozet(df: pd.DataFrame) -> dict:
    k = df[df["bilanco_kapsami"]]
    return {
        "islem": int(len(df)), "kapsamda": int(len(k)),
        "engelli_giris": int(k["engelli_giris"].sum()), "bilancodan_gecen": int(k["bilancodan_gecen"].sum()),
        "giris_R": _fark(k.loc[k["engelli_giris"], "r"], k.loc[~k["engelli_giris"], "r"]),
        "giris_pnl": _fark(k.loc[k["engelli_giris"], "pnl"], k.loc[~k["engelli_giris"], "pnl"]),
        "gecen_R": _fark(k.loc[k["bilancodan_gecen"], "r"], k.loc[~k["bilancodan_gecen"], "r"]),
        "gecen_pnl": _fark(k.loc[k["bilancodan_gecen"], "pnl"], k.loc[~k["bilancodan_gecen"], "pnl"]),
        "giris_getiri": _fark(k.loc[k["engelli_giris"], "getiri"], k.loc[~k["engelli_giris"], "getiri"]),
        "gecen_getiri": _fark(k.loc[k["bilancodan_gecen"], "getiri"], k.loc[~k["bilancodan_gecen"], "getiri"]),
        "toplam_pnl": float(df["pnl"].sum()),
        "engelli_toplam_pnl": float(k.loc[k["engelli_giris"], "pnl"].sum()),
        "gecen_toplam_pnl": float(k.loc[k["bilancodan_gecen"], "pnl"].sum()),
    }


def tepki_getirileri(islemler: pd.DataFrame, tarihler: dict[str, list[datetime]],
                     fiyat: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bilançodan GEÇEN her (işlem, tepki günü) için yön işaretli gece boşluğu (açılış/önceki kapanış) ve gün getirisi
    (kapanış/önceki kapanış), ayrıca aynı işlemin bilanço DIŞI günlerinin gün getirileri (kıyas). Kolon `tur` ∈
    {"tepki", "diger"}. Madde 26'nın "bilanço öncesi kapat" kuralının bedeli tepki günü getirisidir."""
    satirlar = []
    for r in islemler.itertuples(index=False):
        d = fiyat.get(r.symbol)
        if d is None:
            continue
        yon = 1.0 if getattr(r, "yon", "LONG") == "LONG" else -1.0
        tepkiler = {tepki_gunu(z) for z in tarihler.get(r.symbol) or []}
        gun = d[(d.index.date > r.dolum) & (d.index.date <= r.cikis)]
        if gun.empty:
            continue
        onceki = d["close"].shift(1).reindex(gun.index)
        for ts, o, c, pc in zip(gun.index, gun["open"], gun["close"], onceki, strict=True):
            if not (pc and np.isfinite(pc) and pc > 0):
                continue
            tur = "tepki" if ts.date() in tepkiler else "diger"
            satirlar.append({"symbol": r.symbol, "gun": ts.date(), "tur": tur,
                             "bosluk": yon * (o / pc - 1.0), "gun_getiri": yon * (c / pc - 1.0)})
    return pd.DataFrame(satirlar)


def tepki_ozeti(tg: pd.DataFrame) -> dict:
    if tg is None or tg.empty or "tur" not in tg.columns:
        return {}
    t, d = tg[tg["tur"] == "tepki"], tg[tg["tur"] == "diger"]
    out: dict = {"n_tepki": int(len(t)), "n_diger": int(len(d))}
    for kol in ("bosluk", "gun_getiri"):
        out[kol] = _fark(t[kol], d[kol])
        out[kol + "_std"] = {"tepki": float(t[kol].std()) if len(t) > 1 else None,
                             "diger": float(d[kol].std()) if len(d) > 1 else None}
        out[kol + "_q05"] = {"tepki": float(t[kol].quantile(0.05)) if len(t) else None,
                             "diger": float(d[kol].quantile(0.05)) if len(d) else None}
    out["tepki_gun_getiri_toplam"] = float(t["gun_getiri"].sum()) if len(t) else 0.0
    return out


def _w_sembolleri() -> list[str]:
    for satir in (Path.home() / "nihai_hist" / "tur138" / "sonuc.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(satir)
        if d.get("ad") == "W":
            return list(d["semboller"])
    raise SystemExit("Tur-138 W sepeti bulunamadı (önce research.tur138_hayatta_kalan --asama kos)")


def veri() -> None:   # pragma: no cover - ağ
    import yfinance as yf
    KOK.mkdir(parents=True, exist_ok=True)
    out: dict[str, list[str]] = {}
    for s in _w_sembolleri():
        if s in ("SPY", "QQQ"):
            out[s] = []
            continue
        try:
            d = yf.Ticker(s).get_earnings_dates(limit=100)
            out[s] = sorted({pd.Timestamp(z).tz_convert("America/New_York").tz_localize(None).isoformat()
                             for z in d.index}) if d is not None else []
        except Exception as e:   # noqa: BLE001
            print(s, "hata", e)
            out[s] = []
    TARIH_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print({s: len(v) for s, v in out.items()})


def _kayit(ce) -> dict:
    """CloseEvent → satır. R = PnL / (|giriş − ilk stop| × adet); getiri yön işaretli (ölçekten bağımsız)."""
    p = ce.pos
    stop0 = p.ilk_stop or p.stop
    risk = abs(p.entry_price - stop0) * p.quantity
    yon = 1.0 if p.side == "LONG" else -1.0
    return {"symbol": p.symbol, "dolum": (p.dolum_gunu or str(p.entry_time))[:10], "giris": str(p.entry_time)[:10],
            "cikis": str(ce.exit_time)[:10], "pnl": float(ce.realized_pnl),
            "r": float(ce.realized_pnl) / risk if risk > 0 else np.nan,
            "getiri": yon * (ce.exit_price / p.entry_price - 1.0) if p.entry_price else np.nan, "tetik": ce.exit_trigger,
            "yon": p.side}


def kos() -> None:   # pragma: no cover - uzun koşu
    import os
    import warnings
    warnings.filterwarnings("ignore")
    os.environ.setdefault("NIHAI_DISABLE_FILE_LOG", "1")
    from nihai.execution import backtest as B
    from research.tur138_hayatta_kalan import _sepet_verisi
    kayit: list[dict] = []
    Asil = B.PositionManager

    class _Yakala(Asil):   # type: ignore[misc, valid-type]
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.add_on_close(lambda ce: kayit.append(_kayit(ce)))

    B.PositionManager = _Yakala   # type: ignore[misc]
    try:
        data = _sepet_verisi(_w_sembolleri())
        r = B.backtest_portfolio(list(data), "1d", data=data, strategy_mode="quant_trend", disable_kill_switch=True,
                                 initial_equity=1_000_000.0, warmup_bars=260)
    finally:
        B.PositionManager = Asil   # type: ignore[misc]
    KOK.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(kayit).to_csv(ISLEM_CSV, index=False)
    print("işlem", r.trades_count, "yakalanan", len(kayit), "sharpe", r.sharpe_annualized)


def rapor() -> dict:   # pragma: no cover - dosya okur
    isl = pd.read_csv(ISLEM_CSV)
    for c in ("dolum", "cikis"):
        isl[c] = pd.to_datetime(isl[c]).dt.date
    tar = {s: [datetime.fromisoformat(z) for z in v] for s, v in json.loads(TARIH_JSON.read_text(encoding="utf-8")).items()}
    df = siniflandir(isl, tar)
    o = ozet(df)
    from research.tur138_hayatta_kalan import yukle
    fiyat = {s: yukle(s) for s in df["symbol"].unique()}
    fiyat = {s: d for s, d in fiyat.items() if d is not None}
    o["tepki_gunu"] = tepki_ozeti(tepki_getirileri(df[df["bilancodan_gecen"]], tar, fiyat))
    KARNE.write_text(json.dumps(o, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(o, indent=1, ensure_ascii=False))
    return o


def _cli() -> int:   # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--asama", choices=["veri", "kos", "rapor"], required=True)
    a = ap.parse_args()
    {"veri": veri, "kos": kos, "rapor": rapor}[a.asama]()
    return 0


if __name__ == "__main__":   # pragma: no cover
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    raise SystemExit(_cli())
