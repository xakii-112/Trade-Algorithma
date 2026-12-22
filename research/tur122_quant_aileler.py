"""tur122_quant_aileler.py — Tur-122: quant SİNYAL AİLELERİNİN yelpazesi genişletildi; hangisi plana girer?

Hedef: "quant modellerin yelpazesini genişletelim, daha fazla quant model olsun ve yeni modelleri uygun yerlere entegre
et, boşta kalmasınlar". Aileler `nihai/signals/quant_aileler.py`de (parametreler literatürden sabit, veriye bakılarak
seçilmedi). Bu modül yeni beş aileyi Tur-121'in kurucusunda, Tur-121'in evreni/pencereleri/maliyetiyle, mevcut plan
varsayılanına (EWMAC; Tur-121 H2) karşı ön-kayıtla sınar.

ÖN-KAYIT (2026-11-18; aşağıdaki beş ailenin hiçbirinin getirisi görülmeden sabitlendi — yalnız Tur-121'in TSMOM/EWMAC
sonuçları biliniyordu)
 EVREN / PENCERE / KURUCU: Tur-121 BİREBİR — U1 ABD_izleme (uzun-yalnız, grup = sektör), pencereler A 2001-08 · B 2009-17
   · C 2018-26 (`C_SON` 2026-09-26) · Z 1990-2000; `quant_portfoy.Ayar()` (σ hedefi %15, isim 0,25 / grup 0,75 / brüt 2,0,
   bant 0,25, maliyet 0,001); tek değişken `skor`.
 TABAN: T1 = EWMAC (bugünkü plan varsayılanı). Taban dosyası Tur-121'in `k_<pen>_T1`i; ÖN-KOŞUL F: bu tur T1'i yeniden
   koşar ve Tur-121 dosyasıyla günlük getiri farkı 0 olmalı (aile modülüne taşınma bit-denk mi?) — tutmazsa HÜKÜM YOK.
 ADAYLAR (5): kirilim · birlesik · kesitsel · donus · yuksek52.
 HİPOTEZ (aday başına): H(a) = a − EWMAC. KAPI: ΔSharpe > 0 dört pencerenin EN AZ ÜÇÜNDE  VE  birleşik Stouffer z
   (pencereler zaman olarak ayrık → Σz/√k, Memmel z) beş aday üzerinde Holm'u (α = 0,05, tek yönlü) geçer.
 BAĞLANTI: geçen adaylar arasında birleşik z'si en yüksek olan planın VARSAYILAN skoru olur (`onerilen_skor`); hiçbiri
   geçmezse EWMAC kalır. Tüm aileler planda parametreyle seçilebilir kalır. Canlı EMİR yolu her durumda DEĞİŞMEZ.
 BİLGİ (kapısız): her aile ↔ canlı motor p0 (Tur-121 H1 kuralı: Sharpe > 8 sıranın medyanı ve ölçekli MDD ≤ medyan) ·
   her aile ↔ TSMOM (T0) · maliyetsiz Sharpe (maliyetin payı) · devir · ailelerin TW getiri korelasyonu (C) · ETF kolu
   (U2, B ve C; uzun-yalnız ve uzun-kısa) ve U1 ∪ U2 her aileyle.
 Çoklu test dürüstlüğü: Tur-121'in üç hipotezi ve bu turun beşi AYNI pencerelerde koşulur; Holm yalnız bu turun beşine
   uygulanır (Tur-121 hükümleri kapandı). Bir aile geçse bile bu, aynı dört pencerede bakılan sekizinci karşılaştırmadır —
   rapor bunu yazar ve ileri sınama (`research/ileri_quant_portfoy.py`) kesin sınamadır.

CLI:
  python -m research.tur122_quant_aileler --asama kurucu   # beş aday + bilgi kolları (~3 dk)
  python -m research.tur122_quant_aileler --asama rapor    # karne data/tur122_quant_aileler_karnesi.json + hüküm
"""
from __future__ import annotations

import json
import pickle
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from nihai.signals import quant_portfoy as QP
from research import coklu_piyasa as C
from research import quant_karar as QKR
from research import tur121_quant_portfoy as T121

ROOT = Path(__file__).resolve().parents[1]
SONUC_DIR = C.SONUC_DIR / "quant122"
KARNE = ROOT / "data" / "tur122_quant_aileler_karnesi.json"
TABAN = "ewmac"
ADAYLAR: tuple[str, ...] = ("kirilim", "birlesik", "kesitsel", "donus", "yuksek52")
U1_PENCERE = T121.U1_PENCERE
U2_PENCERE = T121.U2_PENCERE
GUN = T121.GUN


def _yaz(ad: str, r: dict) -> None:
    SONUC_DIR.mkdir(parents=True, exist_ok=True)
    with open(SONUC_DIR / f"k_{ad}.pkl", "wb") as f:
        pickle.dump(r, f)


def _oku(ad: str) -> dict | None:
    p = SONUC_DIR / f"k_{ad}.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def kurucu_asamasi() -> list[str]:
    satir: list[str] = []
    a = QP.Ayar()
    for pen in U1_PENCERE:
        t = time.time()
        d1 = T121.u1_verisi(pen)
        g1 = T121.u1_gruplari(d1)
        for aile in (TABAN, "tsmom") + ADAYLAR:
            _yaz(f"{pen}_U1_{aile}", T121.kol_kos(d1, g1, pen, replace(a, skor=aile)))
            _yaz(f"{pen}_U1_{aile}_mal0", T121.kol_kos(d1, g1, pen, replace(a, skor=aile, maliyet=0.0)))
        satir.append(f"U1 {pen}: {len(d1)} sembol, {round(time.time() - t, 1)} sn")
        if pen not in U2_PENCERE:
            continue
        t = time.time()
        d2, _ = T121.u2_verisi(pen)
        g2 = {s: QP.etf_gruplari()[s] for s in d2}
        db, gb = {**d1, **d2}, {**g1, **g2}
        uk_etf = tuple(sorted(set(g1.values())))
        for aile in (TABAN,) + ADAYLAR:
            _yaz(f"{pen}_U2_{aile}", T121.kol_kos(d2, g2, pen, replace(a, skor=aile)))
            _yaz(f"{pen}_U2k_{aile}", T121.kol_kos(d2, g2, pen, replace(a, skor=aile, uzun_yalniz=False)))
            _yaz(f"{pen}_B_{aile}", T121.kol_kos(db, gb, pen, replace(a, skor=aile)))
            _yaz(f"{pen}_Bk_{aile}", T121.kol_kos(db, gb, pen, replace(a, skor=aile, uzun_yalniz=False,
                                                                        uzun_yalniz_gruplar=uk_etf)))
        satir.append(f"U2/B {pen}: {len(d2)} ETF, {round(time.time() - t, 1)} sn")
    return satir


def on_kosul_f() -> dict:
    """Bu turun EWMAC (aile modülünden) ↔ Tur-121 dosyası `k_<pen>_T1`: günlük getiri farkı."""
    out: dict = {"pencere": {}}
    tamam = True
    for pen in U1_PENCERE:
        y, e = _oku(f"{pen}_U1_{TABAN}"), T121._oku(f"{pen}_T1")
        if y is None or e is None:
            out["pencere"][pen] = None
            tamam = False
            continue
        a, b = y["r"], e["r"]
        ortak = a.index.intersection(b.index)
        fark = float(np.max(np.abs(a.loc[ortak].to_numpy() - b.loc[ortak].to_numpy()))) if len(ortak) else float("nan")
        ok = len(ortak) == len(a) == len(b) and fark == 0.0
        out["pencere"][pen] = {"fark": fark, "gun": int(len(ortak)), "tamam": ok}
        tamam = tamam and ok
    out["tamam"] = tamam
    return out


def _kor_matrisi(pen: str, aileler: tuple[str, ...]) -> dict:
    seri = {a: _oku(f"{pen}_U1_{a}") for a in aileler}
    df = pd.DataFrame({a: s["r"] for a, s in seri.items() if s is not None}).dropna()
    R = df.corr().round(3)
    return {"aileler": list(R.columns), "matris": R.to_numpy().tolist(), "gun": int(len(df))}


def rapor() -> dict:
    karne: dict = {"tur": 122, "uretim": time.strftime("%Y-%m-%d %H:%M"), "taban": TABAN, "adaylar": list(ADAYLAR),
                   "ayar": QP.Ayar().__dict__, "on_kosul_f": on_kosul_f(), "aileler": {}, "hipotez": {}}
    # --- aile metrikleri (U1, dört pencere) + motor ↔ aile (bilgi)
    for aile in (TABAN, "tsmom") + ADAYLAR:
        blok: dict = {}
        for pen in U1_PENCERE:
            k, k0 = _oku(f"{pen}_U1_{aile}"), _oku(f"{pen}_U1_{aile}_mal0")
            if k is None:
                continue
            m = T121.metrik(k["r"])
            mo = T121.motor_ozeti(pen, "q0")
            girdi = {**m, "devir_yillik": round(k["devir_yillik"], 2), "brut_ort": round(k["brut_ort"], 3),
                     "aktif_ort": round(k["kurucu"]["aktif_ort"], 1),
                     "sharpe_maliyetsiz": T121.metrik(k0["r"])["sharpe"] if k0 else None}
            if mo is not None:
                mdd = T121.olcekli_mdd(k["r"], mo["vol_medyan"] / 100.0)
                girdi["motor_kurali"] = {"i": bool(m["sharpe"] is not None and m["sharpe"] > mo["sharpe_medyan"]),
                                         "ii": bool(mdd is not None and mdd <= mo["mdd_medyan"]),
                                         "mdd_olcekli": mdd, "z_vs_p0_liste":
                                             QKR.sharpe_fark(k["r"], mo["r_liste"], GUN)["z"]}
            blok[pen] = girdi
        for pen in U2_PENCERE:
            for kol in ("U2", "U2k", "B", "Bk"):
                k = _oku(f"{pen}_{kol}_{aile}")
                if k is not None:
                    blok.setdefault(f"{pen}_{kol}", {})["sharpe"] = T121.metrik(k["r"])["sharpe"]
                    blok[f"{pen}_{kol}"]["devir_yillik"] = round(k["devir_yillik"], 2)
        karne["aileler"][aile] = blok
    # --- hipotezler
    zler: dict[str, float | None] = {}
    for aile in ADAYLAR:
        h: dict = {"pencere": {}}
        z: list[float | None] = []
        for pen in U1_PENCERE:
            a, b = _oku(f"{pen}_U1_{aile}"), _oku(f"{pen}_U1_{TABAN}")
            if a is None or b is None:
                h["pencere"][pen] = None
                z.append(None)
                continue
            sf = QKR.sharpe_fark(a["r"], b["r"], GUN)
            h["pencere"][pen] = sf
            z.append(sf["z"])
        h["birlesik_z"] = T121.stouffer(z)
        h["olumlu_pencere"] = sum(1 for v in h["pencere"].values() if v and v["ds"] is not None and v["ds"] > 0)
        h["pencere_kosulu"] = h["olumlu_pencere"] >= 3
        zler[aile] = h["birlesik_z"]
        karne["hipotez"][aile] = h
    hol = T121.holm(zler)
    for aile, h in karne["hipotez"].items():
        h["holm"] = hol[aile]
        h["gecti"] = bool(h["pencere_kosulu"] and hol[aile])
    gecen = [a for a in ADAYLAR if karne["hipotez"][a]["gecti"]]
    karne["hukum"] = {a: karne["hipotez"][a]["gecti"] for a in ADAYLAR}
    karne["onerilen_skor"] = max(gecen, key=lambda a: karne["hipotez"][a]["birlesik_z"]) if gecen else TABAN
    if not karne["on_kosul_f"]["tamam"]:
        karne["hukum"] = {a: None for a in ADAYLAR}
        karne["onerilen_skor"] = TABAN
        karne["hukum_notu"] = "ön-koşul F tutmadı → HÜKÜM YOK, plan EWMAC'ta kalır"
    karne["korelasyon_C"] = _kor_matrisi("C", (TABAN, "tsmom") + ADAYLAR)
    karne["korelasyon_B"] = _kor_matrisi("B", (TABAN, "tsmom") + ADAYLAR)
    KARNE.write_text(json.dumps(karne, ensure_ascii=False, indent=1, default=T121._json), encoding="utf-8")
    return karne


def ozet_md(karne: dict) -> str:
    s = [f"# Tur-122 karne özeti ({karne['uretim']})", "", f"Ön-koşul F: {karne['on_kosul_f']}",
         f"Hüküm: {karne['hukum']} → önerilen skor **{karne['onerilen_skor']}**", ""]
    for aile in karne["adaylar"]:
        h = karne["hipotez"][aile]
        ds = {p: (None if v is None else (v["ds"], v["z"])) for p, v in h["pencere"].items()}
        s.append(f"- {aile} − ewmac: z {h['birlesik_z']} · olumlu {h['olumlu_pencere']}/4 · Holm {h['holm']} → "
                 f"{'GEÇTİ' if h['gecti'] else 'GEÇMEDİ'} · {ds}")
    s.append("")
    for aile, blok in karne["aileler"].items():
        satir = " · ".join(f"{p} S {v.get('sharpe')} (mal0 {v.get('sharpe_maliyetsiz')}, devir {v.get('devir_yillik')})"
                           for p, v in blok.items() if p in U1_PENCERE)
        u2 = " · ".join(f"{p} {v.get('sharpe')}" for p, v in blok.items() if p not in U1_PENCERE)
        s.append(f"- {aile}: {satir} || {u2}")
    s.append(f"\nKorelasyon C: {karne['korelasyon_C']}")
    return "\n".join(s)


def _cli() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Tur-122 quant sinyal aileleri (ön-kayıtlı)")
    ap.add_argument("--asama", choices=("kurucu", "rapor", "ozet"), required=True)
    a = ap.parse_args()
    if a.asama == "kurucu":
        for x in kurucu_asamasi():
            print(x, flush=True)
    elif a.asama == "rapor":
        print(ozet_md(rapor()))
    else:
        print(ozet_md(json.loads(KARNE.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    _cli()
