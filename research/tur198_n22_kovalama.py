"""Tur-198 N22 — quant girişinde kovalama sınırı: sinyal fiyatından uzaklaşmış girişi atlamak değer katar mı?

ÖN-KAYIT (koşudan ÖNCE yazıldı, 2026-12-18; sonuç görüldükten sonra değiştirilmez)
---------------------------------------------------------------------------------------
Soru (risk envanteri N22): quant_trend yönü DÜNKÜ kapanıştan hesaplar, girişi bugünkü canlı fiyattan yapar;
`quant_capala` stop/hedefi σ-mesafesini koruyarak canlı fiyata taşıdığı için `STALE_RR` hiç tetiklenmez ve 3σ'luk stop
"fiyat stopu geçti" denetimini de pratikte bağlatmaz → kaçmış hareket için eşik yok. Canlı adayların %21'i sinyal
fiyatından 200 bps'ten uzakta. Bu betik "uzaklaşmışsa o gün girme" kuralının değerini ölçer.

Düzenek (C1'in `research/tur195_c1_izleyen_stop` evreni ve bar işleyicisi; SIP 1 dk 2016→):
  giriş: skor(t−1) > 0 ve σ(t−1) > 0 → t gününün 6. dakika barının (09:35 ET; canlı girişlerin en sık anı) kapanışı.
  sapma = giriş / kapanış(t−1) − 1. Stop mesafesi = 3 × σ(t−1) × giriş (canlı `quant_capala` ile aynı: mesafe girişe
  çapalı), stop yalnız lehe ilerler, çıkış yalnız stop (gap'te açılıştan), işleme dakikalık barla ve giriş gününün kalan
  barlarıyla (C1'in D2'si = canlı yol). Aynı gün yeniden giriş yok. Maliyet 5 bp/taraf.
Kollar:
  A  — her sinyalde gir (bugünkü canlı)
  K  — sapma > +200 bps ise o gün GİRME (uzun kovalama); ertesi gün sinyal yeni kapanışla yeniden değerlendirilir
  K2 — |sapma| > 200 bps ise o gün girme (iki yönlü)
Ölçüt: sembol başı toplam log getiri. Birincil karşılaştırma K − A; ikincil K2 − A.
Hüküm (birincil): sembol düzeyinde eşleştirilmiş t > +1,645 VE takvim yıllarının (havuzlanmış, çıkış yılı) ≥ 7/11'inde
fark > 0 → "SINIR_IYI" (kovalama sınırı önerilir; quant ön-kaydı §3 nedeniyle ancak kilitler `[]` kalırsa, bayrakla);
t < −1,645 ve ≥ 7/11 yılda < 0 → "SINIR_KOTU"; aksi → "AYIRT_EDILEMEDI" (canlı değişmez).
Betimsel: A kolunun işlemleri sapma kovalarına (≤−2 %, −2..0, 0..+2, > +2 %) göre işlem başı ortalama log getiri.
sip_1m bugünün listesidir → hayatta kalma yanlılığı kolları birlikte etkiler (eşleştirilmiş kıyas); mutlak getiri
yorumlanmaz.

    python -m research.tur198_n22_kovalama --isci 6     # karne data/tur198_n22_karnesi.json
"""
from __future__ import annotations

import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from research.tur195_c1_izleyen_stop import MALIYET, YILLAR, _isle, _t, _yukle, evren

ROOT = Path(__file__).resolve().parents[1]
KARNE = ROOT / "data" / "tur198_n22_karnesi.json"
KOLLAR = ("A", "K", "K2")
ESIK = 0.02
GIRIS_BAR = 5            # seansın 6. barı (0 tabanlı) = 09:35 ET
KOVALAR = ((-math.inf, -0.02), (-0.02, 0.0), (0.0, 0.02), (0.02, math.inf))


def atla(kol: str, sapma: float) -> bool:
    """Kolun kuralı bu sapmada girişi atlatıyor mu (SAF)."""
    if kol == "K":
        return sapma > ESIK
    if kol == "K2":
        return abs(sapma) > ESIK
    return False


def kova(sapma: float) -> int:
    for i, (a, b) in enumerate(KOVALAR):
        if a < sapma <= b:
            return i
    return len(KOVALAR) - 1


def sembol_kos(sym: str) -> dict | None:
    from nihai.signals.quant import STOP_SIGMA, seriler
    df = _yukle(sym)
    if df is None or len(df) < 1000:
        return None
    gun = df.index.normalize()
    sinir = np.flatnonzero(np.r_[True, gun[1:] != gun[:-1]])
    bitis = np.r_[sinir[1:], len(df)]
    O, H, L, C = (df[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    gC = C[bitis - 1]
    yil = gun[sinir].year.to_numpy()
    skor, sigma = seriler(gC)
    n = len(sinir)
    sonuc: dict[str, Any] = {}
    kova_lr = [[0.0, 0] for _ in KOVALAR]
    for kol in KOLLAR:
        toplam = 0.0
        yillik = {y: 0.0 for y in YILLAR}
        islem = atlanan = 0
        t = 1
        while t < n - 1:
            if not (math.isfinite(skor[t - 1]) and skor[t - 1] > 0 and math.isfinite(sigma[t - 1]) and sigma[t - 1] > 0):
                t += 1
                continue
            gi = sinir[t] + GIRIS_BAR
            if gi >= bitis[t] - 1:                  # kısa seans / eksik veri: o gün giriş yok
                t += 1
                continue
            giris = float(C[gi])
            sapma = giris / float(gC[t - 1]) - 1.0
            if atla(kol, sapma):
                atlanan += 1
                t += 1
                continue
            d = STOP_SIGMA * float(sigma[t - 1]) * giris
            s, hw = giris - d, giris
            cikis_gun, dolum = -1, math.nan
            a, b = gi + 1, bitis[t]
            i, f, s, hw = _isle(O[a:b], H[a:b], L[a:b], s, hw, d)
            if i >= 0:
                cikis_gun, dolum = t, f
            u = t + 1
            while cikis_gun < 0 and u < n:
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
            if kol == "A":
                k = kova(sapma)
                kova_lr[k][0] += lr
                kova_lr[k][1] += 1
            t = cikis_gun + 1                       # aynı gün yeniden giriş yok
        sonuc[kol] = {"toplam": toplam, "yillik": yillik, "islem": islem, "atlanan": atlanan}
    return {"sembol": sym, "gun": n, "kova": kova_lr, **sonuc}


def hukum(satirlar: list[dict]) -> dict:
    out: dict[str, Any] = {}
    for a, b in (("K", "A"), ("K2", "A")):
        fark = np.array([r[a]["toplam"] - r[b]["toplam"] for r in satirlar])
        yil_fark = {y: float(sum(r[a]["yillik"][y] - r[b]["yillik"][y] for r in satirlar)) for y in YILLAR}
        neg = sum(1 for v in yil_fark.values() if v < 0)
        pos = sum(1 for v in yil_fark.values() if v > 0)
        out[f"{a}-{b}"] = {"ort_fark": float(fark.mean()), "medyan_fark": float(np.median(fark)), "t": _t(fark),
                           "iyi_sembol": int((fark > 0).sum()), "n_sembol": int(fark.size),
                           "yil_fark": yil_fark, "negatif_yil": neg, "pozitif_yil": pos}
    p = out["K-A"]
    if math.isfinite(p["t"]) and p["t"] > 1.645 and p["pozitif_yil"] >= 7:
        p["hukum"] = "SINIR_IYI"
    elif math.isfinite(p["t"]) and p["t"] < -1.645 and p["negatif_yil"] >= 7:
        p["hukum"] = "SINIR_KOTU"
    else:
        p["hukum"] = "AYIRT_EDILEMEDI"
    kv = np.array([r["kova"] for r in satirlar], dtype=float).sum(axis=0)
    out["kovalar"] = [{"aralik": [None if not math.isfinite(a) else a, None if not math.isfinite(b) else b],
                       "islem": int(kv[i, 1]), "ort_lr": (float(kv[i, 0] / kv[i, 1]) if kv[i, 1] else None)}
                      for i, (a, b) in enumerate(KOVALAR)]
    out["ozet"] = {k: {"islem": int(sum(r[k]["islem"] for r in satirlar)),
                       "atlanan": int(sum(r[k]["atlanan"] for r in satirlar)),
                       "ort_toplam_lr": float(np.mean([r[k]["toplam"] for r in satirlar]))} for k in KOLLAR}
    return out


def main() -> int:
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    ap = argparse.ArgumentParser(description="Tur-198 N22: quant girişinde kovalama sınırı")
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
        if k in ("ozet", "kovalar"):
            print(k.upper(), v)
            continue
        print(f"{k}: ort {v['ort_fark']:+.4f} medyan {v['medyan_fark']:+.4f} t {v['t']:+.2f} iyi {v['iyi_sembol']}/"
              f"{v['n_sembol']} · yıl −{v['negatif_yil']}/+{v['pozitif_yil']} {v.get('hukum', '')}")
    return 0


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    raise SystemExit(main())
