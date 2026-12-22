"""Tur-195 C1 — quant izleyen stopu: canlı (dakikalık) ↔ ölçülen (günlük) kural, 2016–2026 SIP 1 dk.

ÖN-KAYIT (koşudan ÖNCE yazıldı, 2026-12-18; sonuç görüldükten sonra değiştirilmez)
---------------------------------------------------------------------------------------
Soru (risk envanteri C1): canlı yol izleyen stopu 1 dk barlarla yükseltip denetliyor ve giriş gününü de denetliyor;
quant_trend'in bütün ölçümleri (Tur-97/101, ön-kayıtlı ileri sınama) günlük barla yapıldı. Tur-106 tek yılda (30 sembol)
canlı ↔ ölçülen farkını t=−1,77 buldu (eşik altı). Bu betik aynı soruyu ~11 yıl ve daha geniş evrenle yeniden sorar.

Kollar — GİRİŞ HEPSİNDE AYNI (üretim `nihai.signals.quant.seriler`): dünkü kapanışta skor > 0 → bugünün açılışında LONG,
mesafe = 3 × σ_EWMA(dün) × giriş, stop yalnız lehe ilerler (mesafe sabit), aynı gün yeniden giriş yok, çıkış yalnız stop
(gap'te açılıştan). Bar sırası `PositionManager._bar_uygula` ile aynı: tepe barın yükseğiyle güncellenir → önceki bardan
kalan stopla çıkış denetimi → (çıkış yoksa) stop = max(stop, tepe − mesafe).
  G  — günlük bar; giriş günü işlenmez (backtest konvansiyonu, ölçülen kural)
  D1 — dakikalık bar; giriş günü işlenmez (yalnız güncelleme SIKLIĞI farkı)
  D2 — dakikalık bar + giriş günü (CANLI yol)

Ölçüt: sembol başı toplam log getiri (maliyet 5 bp/taraf). Birincil karşılaştırma D2 − G; ayrıştırma D1 − G, D2 − D1.
Hüküm (birincil): sembol düzeyinde eşleştirilmiş t < −1,645 VE takvim yıllarının (havuzlanmış, çıkış yılı) ≥ 7/11'inde
fark < 0 → "CANLI_KOTU" (canlıyı günlük güncellemeye hizalama önerilir, bayrakla); t > +1,645 ve ≥ 7/11 yılda > 0 →
"CANLI_IYI"; aksi → "AYIRT_EDILEMEDI" (canlı değişmez).
Evren: canlı izleme listesi (`data/watchlist.json` ∩ sip_1m) + sip_1m'den tohumlu (195) rastgele 120 sembol. sip_1m bugünün
listesidir → hayatta kalma yanlılığı iki kolu birlikte etkiler (eşleştirilmiş kıyas); mutlak getiri yorumlanmaz.

    python -m research.tur195_c1_izleyen_stop --isci 6     # karne data/tur195_c1_karnesi.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SIP = Path.home() / "nihai_hist" / "sip_1m"
KARNE = ROOT / "data" / "tur195_c1_karnesi.json"
MALIYET = 0.0005
KOLLAR = ("G", "D1", "D2")
YILLAR = list(range(2016, 2027))


def evren(n_rastgele: int = 120, tohum: int = 195) -> list[str]:
    var = sorted({p.name.rsplit("_", 1)[0] for p in SIP.glob("*.parquet")})
    try:
        izle = json.loads((ROOT / "data" / "watchlist.json").read_text(encoding="utf-8")).get("symbols", [])
    except (OSError, ValueError):
        izle = []
    canli = [s for s in izle if s in set(var)]
    kalan = [s for s in var if s not in set(canli)]
    random.Random(tohum).shuffle(kalan)
    return canli + kalan[:n_rastgele]


def _yukle(sym: str) -> pd.DataFrame | None:
    parca = [pd.read_parquet(p, columns=["open", "high", "low", "close"]) for p in sorted(SIP.glob(f"{sym}_*.parquet"))]
    parca = [p for p in parca if len(p)]
    if not parca:
        return None
    df = pd.concat(parca).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    ok = np.isfinite(df.to_numpy()).all(axis=1) & (df.to_numpy() > 0).all(axis=1)
    return df[ok]


def _isle(o, h, l, s, hw, d):
    """Bar dizisini sırayla işler. (çıkış_idx | -1, dolum, yeni_stop, yeni_tepe)."""
    if len(o) == 0:
        return -1, math.nan, s, hw
    onceki = np.maximum.accumulate(np.concatenate(([hw], h[:-1])))
    stop = np.maximum(s, onceki - d)
    vur = np.flatnonzero(l <= stop)
    if vur.size:
        i = int(vur[0])
        return i, (float(o[i]) if o[i] <= stop[i] else float(stop[i])), float(stop[i]), float(max(onceki[i], h[i]))
    tepe = float(max(hw, h.max()))
    return -1, math.nan, float(max(s, tepe - d)), tepe


def sembol_kos(sym: str) -> dict | None:
    from nihai.signals.quant import STOP_SIGMA, seriler
    df = _yukle(sym)
    if df is None or len(df) < 1000:
        return None
    gun = df.index.normalize()
    sinir = np.flatnonzero(np.r_[True, gun[1:] != gun[:-1]])
    bitis = np.r_[sinir[1:], len(df)]
    O, H, L, C = (df[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    gO, gH, gL, gC = O[sinir], np.maximum.reduceat(H, sinir), np.minimum.reduceat(L, sinir), C[bitis - 1]
    yil = gun[sinir].year.to_numpy()
    skor, sigma = seriler(gC)
    n = len(sinir)
    sonuc = {}
    for kol in KOLLAR:
        toplam = 0.0
        yillik = {y: 0.0 for y in YILLAR}
        islem = 0
        t = 1
        while t < n - 1:
            if not (math.isfinite(skor[t - 1]) and skor[t - 1] > 0 and math.isfinite(sigma[t - 1]) and sigma[t - 1] > 0):
                t += 1
                continue
            giris = float(gO[t])
            d = STOP_SIGMA * float(sigma[t - 1]) * giris
            s, hw = giris - d, giris
            cikis_gun, dolum = -1, math.nan
            if kol == "D2":
                a, b = sinir[t] + 1, bitis[t]
                i, f, s, hw = _isle(O[a:b], H[a:b], L[a:b], s, hw, d)
                if i >= 0:
                    cikis_gun, dolum = t, f
            u = t + 1
            while cikis_gun < 0 and u < n:
                if kol == "G":
                    i, f, s, hw = _isle(gO[u:u + 1], gH[u:u + 1], gL[u:u + 1], s, hw, d)
                else:
                    a, b = sinir[u], bitis[u]
                    i, f, s, hw = _isle(O[a:b], H[a:b], L[a:b], s, hw, d)
                if i >= 0:
                    cikis_gun, dolum = u, f
                    break
                u += 1
            if cikis_gun < 0:                       # veri sonu: son kapanıştan kapat
                cikis_gun, dolum = n - 1, float(gC[-1])
            lr = math.log(dolum / giris) - 2 * MALIYET
            toplam += lr
            y = int(yil[cikis_gun])
            if y in yillik:
                yillik[y] += lr
            islem += 1
            t = cikis_gun + 1                       # aynı gün yeniden giriş yok
        sonuc[kol] = {"toplam": toplam, "yillik": yillik, "islem": islem}
    return {"sembol": sym, "gun": n, **sonuc}


def _t(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size < 3 or x.std(ddof=1) == 0:
        return math.nan
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(x.size)))


def hukum(satirlar: list[dict]) -> dict:
    out: dict[str, Any] = {}
    for a, b in (("D2", "G"), ("D1", "G"), ("D2", "D1")):
        fark = np.array([r[a]["toplam"] - r[b]["toplam"] for r in satirlar])
        yil_fark = {y: float(sum(r[a]["yillik"][y] - r[b]["yillik"][y] for r in satirlar)) for y in YILLAR}
        neg = sum(1 for v in yil_fark.values() if v < 0)
        pos = sum(1 for v in yil_fark.values() if v > 0)
        out[f"{a}-{b}"] = {"ort_fark": float(fark.mean()), "medyan_fark": float(np.median(fark)), "t": _t(fark),
                           "iyi_sembol": int((fark > 0).sum()), "n_sembol": int(fark.size),
                           "yil_fark": yil_fark, "negatif_yil": neg, "pozitif_yil": pos}
    p = out["D2-G"]
    if math.isfinite(p["t"]) and p["t"] < -1.645 and p["negatif_yil"] >= 7:
        p["hukum"] = "CANLI_KOTU"
    elif math.isfinite(p["t"]) and p["t"] > 1.645 and p["pozitif_yil"] >= 7:
        p["hukum"] = "CANLI_IYI"
    else:
        p["hukum"] = "AYIRT_EDILEMEDI"
    out["ozet"] = {k: {"islem": int(sum(r[k]["islem"] for r in satirlar)),
                       "ort_toplam_lr": float(np.mean([r[k]["toplam"] for r in satirlar]))} for k in KOLLAR}
    return out


def main() -> int:
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    ap = argparse.ArgumentParser(description="Tur-195 C1: canlı dakikalık ↔ günlük izleyen stop")
    ap.add_argument("--isci", type=int, default=6)
    ap.add_argument("--rastgele", type=int, default=120)
    a = ap.parse_args()
    semboller = evren(a.rastgele)
    with Pool(a.isci) as havuz:
        satirlar = [r for r in havuz.map(sembol_kos, semboller, chunksize=2) if r is not None]
    h = hukum(satirlar)
    KARNE.write_text(json.dumps({"on_kayit": __doc__.split("---")[0].strip()[:200], "n_istenen": len(semboller),
                                 "hukum": h, "semboller": satirlar}, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in h.items():
        if k == "ozet":
            print("ÖZET", v)
            continue
        print(f"{k}: ort {v['ort_fark']:+.4f} medyan {v['medyan_fark']:+.4f} t {v['t']:+.2f} iyi {v['iyi_sembol']}/"
              f"{v['n_sembol']} · yıl −{v['negatif_yil']}/+{v['pozitif_yil']} {v.get('hukum', '')}")
    return 0


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    raise SystemExit(main())
