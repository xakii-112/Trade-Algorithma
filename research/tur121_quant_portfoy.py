"""tur121_quant_portfoy.py — Tur-121: quant çekirdeğini PORTFÖY düzeyine taşımak, sinyal ailesini ve evreni genişletmek.

Hedef: "projenin quant kısmını geliştirir, genişletir misin". Quant kısmı = `quant_trend` çekirdeği (Tur-97, 21/63/252 gün
TSMOM + EWMA σ, 3σ izleyen stop, uzun-yalnız) ve onun canlı portföyü. Kurucu `nihai/signals/quant_portfoy.py`.

TEŞHİS (koşudan önce; kod ve Tur-101 ölçümleri — bu turun hiçbir kolunun getirisine bakılmadan)
  D1 BİRİM KAYBI. Tur-101 (BULGU-101-2): aynı 30 sembol, sembol başı EW Sharpe 0,97 (2018-26) ↔ canlı tavanlı TEK portföy,
     8 rastgele tarama sırası 0,38–0,57. Kayıp 0,35–0,46 Sharpe, dört pencerenin dördünde. Kapı P'nin "plan"ı (skor sırası
     + m çarpanı) bunu kısmen geri aldı ama hiç bakılmamış Z'de MDD koşulunu 0,13 puanla kaçırdı.
  D2 MEKANİZMA ADAYI. Canlı motor her sinyali BAĞIMSIZ bir işlem olarak TAM boyutta açar (risk %1,5 / 3σ → nominal ≈ %20-50)
     ve tavan (net yön 2×, sektör 3) 23 LONG adayın 7-11'inde dolar; geri kalan sinyaller HİÇ tutulmaz. Literatürün
     kanonik trend portföyü (MOP 2012, HOP 2017) her sinyali ters-σ ağırlıkla TUTAR ve TOPLAM oynaklığı hedefler.
     Hipotez: kayıp sinyalden değil kurgudan gelir — "birkaçını tam tut" yerine "hepsini küçük tut".
  D3 SİNYAL AİLESİ. Çekirdeğin skoru ayrık ({±⅓, ±1}); sürekli trend skoru (EWMA kesişimi, Carver 2015; Baltas-Kosowski
     2020) eşik etrafında daha az sıçrar → daha az devir, aynı bilgi. Bu depoda hiç sınanmadı.
  D4 EVREN. Canlı quant evreni 30 ABD hissesi/ETF'i (17'si TECH). Trend primi literatürde en güçlü ÇOK VARLIKLI portföyde
     ölçülür (hisse endeksi + tahvil + emtia + döviz). Sistemin kendi aracısı (Alpaca) ABD'de listeli ETF'lerle bu
     sınıflara erişir; bu depoda hiç ölçülmedi.

ÖN-KAYIT (2026-11-18; aşağıdaki kolların hiçbirinin getirisi görülmeden sabitlendi)
 EVRENLER
   U1 ABD_izleme: Tur-101 Bölüm II'nin evreni ve verisi BİREBİR (`quant_kayma.evren()` ABD_izleme, `quant_cekirdek.
      izleme_verisi(pen, …)`); grup = `config.get_sector` (UNKNOWN da bir gruptur — canlı motorla aynı). Uzun-yalnız.
   U2 ÇV-ETF (`quant_portfoy.ETF_EVRENI`, 23 ETF, 5 sınıf: uluslararası hisse 6 · tahvil 7 · emtia 6 · döviz 3 ·
      gayrimenkul 1); grup = sınıf. Önbellekte olmayanlar yfinance'ten BİR KEZ indirilir; önbellekteki (Tur-96 tahvil
      ETF'leri) yeniden çekilmez (BULGU-98-6). Veri hazırlığı Tur-101'in `pencere_verisi`siyle aynı; B/C'de ayrıca
      `coklu_piyasa.kusur_nedeni` (|günlük log getiri| > 0,5 → dışla, sayılır).
   B  = U1 ∪ U2 tek portföy (U1 uzun-yalnız; U2 kolun tanımına göre).
 PENCERELER  U1: A 2001-08 · B 2009-17 · C 2018-26 · Z 1990-2000 (Tur-101 ile aynı). U2 ve B: B, C (A BİLGİ: ETF'lerin
   çoğu 2002-07'de açıldı, kapsama eksik). C'nin sonu TÜM evrenlerde `C_SON` (= ABD_izleme önbelleğinin dondurulmuş son
   günü; yeni indirilen ETF'ler oraya kesilir → hiçbir kol diğerinin görmediği günü görmez).
 KURUCU (`quant_portfoy.Ayar` varsayılanları): σ_i EWMA 0,94 · korelasyon EWMA 0,99 · ham_i = skor_i/σ_i · ex-ante portföy
   σ hedefi %15 · tavanlar isim 0,25 / grup 0,75 / brüt 2,0 (yeniden kaldıraç yok) · göreli işlem bandı 0,25 (kenara
   işlem; işaret değişimi ve hedef 0 tam işlem) · maliyet 0,001 × |Δw| · karar t kapanışı, infaz t+1 açılışı ·
   finansman maliyeti yok (motorla aynı). Enstrüman, kendi geçmişinde skor tanımlı olduğu ilk bardan (≥ 253) itibaren
   ağırlık alabilir; değerlendirme başlangıcından önce pozisyon yok.
 KOLLAR
   p0   canlı motor: Tur-101'in q0 portföyü, liste sırası + 8 rastgele sıra (tohum 1..8). Tur-101 dosyaları yeniden kullanılır;
        ÖN-KOŞUL E: C/q0/liste yeniden koşulur ve dosyayla günlük getiri farkı 0 olmalı (tutmazsa 36 koşu yeniden üretilir).
   T0   U1, hedef ağırlık, TSMOM skoru (canlı skorun aynısı).
   T1   U1, hedef ağırlık, EWMAC skoru.
   B0   B evreni, TSMOM, U2 uzun-yalnız.
   BİLGİ (kapısız): q1 8 sıra (Tur-101, sinyal çıkışlı motor) · T0 bant 0 / 0,10 · T0 maliyet 0 / 0,0005 / 0,002 · T0 σ hedefi
        %10 / %20 · T0 uzun-kısa · U2: eşit ağırlık (ters-σ değil, skor yok; aktif ETF'lere 1/N) · E0 TSMOM uzun-yalnız ·
        E0k TSMOM uzun-kısa · E1 / E1k EWMAC · B0k (U2 uzun-kısa) · B1 (EWMAC) · 60/40 SPY/IEF (günlük dengeleme) ·
        her kolun A'daki U2/B koşusu.
 HİPOTEZLER ve KAPILAR — birincil ölçü yıllık Sharpe (rf = 0); eşleşik fark z'si Memmel (2003) (`quant_karar.sharpe_fark`);
   pencereler zaman olarak AYRIK → birleşik z klasik Stouffer Σz/√k. Çoklu test: üç birleşik z'ye Holm (α = 0,05, tek yönlü).
   H1 (kurgu, D1/D2) T0 ↔ p0: her pencerede (i) Sharpe(T0) > medyan Sharpe(p0 8 sıra) VE (ii) T0'ın getirisi p0 sıralarının
      medyan oynaklığına ölçeklendiğinde MDD(T0) ≤ medyan MDD(p0 8 sıra) — DÖRT pencerenin dördünde; VE birleşik
      z(T0 − p0 liste) Holm'u geçer.
   H2 (sinyal ailesi, D3) T1 ↔ T0: ΔSharpe > 0 dört pencerenin en az üçünde VE birleşik z(T1 − T0) Holm'u geçer.
   H3 (evren, D4) B0 ↔ T0: ΔSharpe > 0 B'de VE C'de VE birleşik z(B0 − T0; B, C) Holm'u geçer.
 BAĞLANTI (canlı EMİR yolu bu tur her durumda DEĞİŞMEZ — hedef-ağırlık yürütücüsü (günlük yeniden dengeleme) motorda yok;
   onu kurmak ayrı iş ve operatör kararıdır). Hükümler salt-okunur PLAN'ın (`quant_portfoy.plan`, `/api/quant/trend_portfoy`)
   varsayılanlarını belirler: H1 geçerse plan "öneri", geçmezse "bilgi" etiketi taşır; H2 geçerse planın skoru EWMAC,
   geçmezse TSMOM; H3 geçerse ETF kolu planda varsayılan açık, geçmezse kapalı (parametreyle açılabilir).
   `edge_lab` `n_trials` ARTMAZ: bu bir işlem kenarı adayı değil, mevcut çekirdeğin portföy kurgusunun sınamasıdır.

CLI:
  python -m research.tur121_quant_portfoy --asama indir     # ETF kolu önbelleği (ağ; yalnız önbellekte OLMAYANLAR)
  python -m research.tur121_quant_portfoy --asama parite    # ön-koşul E (motor yeniden koşusu ↔ Tur-101 dosyası)
  python -m research.tur121_quant_portfoy --asama kurucu    # hedef-ağırlık kolları (~1-2 dk)
  python -m research.tur121_quant_portfoy --asama rapor     # karne data/tur121_quant_portfoy_karnesi.json + hüküm
"""
from __future__ import annotations

import json
import math
import pickle
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from nihai.signals import quant_portfoy as QP
from research import coklu_piyasa as C
from research import quant_cekirdek as QC
from research import quant_karar as QKR
from research import quant_kayma as QK

ROOT = Path(__file__).resolve().parents[1]
SONUC_DIR = C.SONUC_DIR / "quant121"
KARNE = QP.KARNE
C_SON = "2026-09-26"                            # ABD_izleme önbelleğinin dondurulmuş son günü + 1 (dışlayıcı)
U1_PENCERE = ("A", "B", "C", "Z")
U2_PENCERE = ("B", "C")
U2_BILGI_PENCERE = ("A",)
GUN = 252
HOLM_ALFA = 0.05
PERM = QC.PERM_TOHUM


# ---------------------------------------------------------------------------------------------------
# Veri
# ---------------------------------------------------------------------------------------------------
def u1_sembolleri() -> list[str]:
    return [s for pz, s in QK.evren()[0] if pz == QK.IZLEME]


def u1_verisi(pen: str) -> dict[str, pd.DataFrame]:
    return QC.izleme_verisi(pen, u1_sembolleri())


def u1_gruplari(semboller) -> dict[str, str]:
    from nihai.config import get_sector
    return {s: get_sector(s) for s in semboller}


def indir() -> dict:
    """ETF kolu: önbellekte olmayanları bir kez indir; olanlara DOKUNMA (BULGU-98-6)."""
    from research import piyasalar as P
    rapor: dict[str, dict] = {}
    for s in QP.etf_gruplari():
        var = P._dosya(s, "1d").exists()
        df = P.yukle(s, fetch=not var)
        rapor[s] = {"onbellekteydi": var, "n": int(len(df)),
                    "ilk": str(df.index[0].date()) if len(df) else None,
                    "son": str(df.index[-1].date()) if len(df) else None}
        print(s, rapor[s], flush=True)
    return rapor


def u2_verisi(pen: str) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """(veri, dışlanan{sembol: neden}). B/C'de önce `kusur_nedeni`; sonra Tur-101 `pencere_verisi` kuralı."""
    from research import piyasalar as P
    out: dict[str, pd.DataFrame] = {}
    dis: dict[str, str] = {}
    for s in QP.etf_gruplari():
        if pen in ("B", "C"):
            neden = C.kusur_nedeni("ETF", P.yukle(s))
            if neden:
                dis[s] = neden
                continue
        v = QC.pencere_verisi(s, pen)
        if v is None:
            dis[s] = "pencere kuralı (geçmiş/değerlendirme uzunluğu)"
            continue
        out[s] = v[0]
    return out, dis


def _son(pen: str) -> str | None:
    return C_SON if pen == "C" else None


# ---------------------------------------------------------------------------------------------------
# Koşular
# ---------------------------------------------------------------------------------------------------
def kol_kos(data: dict[str, pd.DataFrame], gruplar: dict[str, str], pen: str, ayar: QP.Ayar) -> dict:
    r = QP.kos(data, ayar, gruplar, bas=QC._pencere(pen)[0], son=_son(pen))
    return {"r": r["r"], "devir_yillik": r["devir_yillik"], "brut_ort": r["brut_ort"], "net_ort": r["net_ort"],
            "kurucu": r["kurucu"], "n_sembol": len(r["semboller"])}


def esit_agirlik_kos(data: dict[str, pd.DataFrame], pen: str, ayar: QP.Ayar) -> dict:
    """BİLGİ: aktif (skoru tanımlı) enstrümanlara 1/N, skor ve σ yok — aynı simülatör, aynı maliyet/bant."""
    idx, semboller, O, Cl = QP.panel_kur(data, _son(pen))
    t0 = int((idx < pd.Timestamp(QC._pencere(pen)[0])).sum())
    sk, _, _ = QP._sembol_dizileri(Cl, "tsmom")
    aktif = np.isfinite(sk) & np.isfinite(Cl)
    W = np.where(aktif, 1.0, 0.0)
    W = W / np.maximum(W.sum(axis=1, keepdims=True), 1.0)
    W[:t0] = 0.0
    sim = QP.simule(O, Cl, W, ayar, bas=t0)
    return {"r": pd.Series(sim["r"], index=idx[sim["bas"]:]), "devir_yillik": float(sim["devir"].mean() * GUN),
            "brut_ort": float(sim["brut"].mean()), "n_sembol": len(semboller)}


def altmis_kirk(pen: str, ayar: QP.Ayar) -> dict | None:
    """BİLGİ: 60/40 SPY/IEF, günlük hedefe dengeleme (bant 0)."""
    from research import piyasalar as P
    d = {}
    for s in ("SPY", "IEF"):
        v = QC.pencere_verisi(s, pen)
        if v is None or not P._dosya(s, "1d").exists():
            return None
        d[s] = v[0]
    idx, semboller, O, Cl = QP.panel_kur(d, _son(pen))
    t0 = int((idx < pd.Timestamp(QC._pencere(pen)[0])).sum())
    W = np.tile(np.array([0.6 if s == "SPY" else 0.4 for s in semboller]), (len(idx), 1))
    W[~np.isfinite(Cl)] = 0.0
    W[:t0] = 0.0
    sim = QP.simule(O, Cl, W, replace(ayar, bant=0.0), bas=t0)
    return {"r": pd.Series(sim["r"], index=idx[sim["bas"]:]), "devir_yillik": float(sim["devir"].mean() * GUN)}


def kollar_u1() -> dict[str, QP.Ayar]:
    """Ad → ayar (U1). İlk üçü kapılı kolların bileşeni; geri kalanı BİLGİ."""
    a = QP.Ayar()
    return {"T0": a, "T1": replace(a, skor="ewmac"),
            "T0_bant0": replace(a, bant=0.0), "T0_bant10": replace(a, bant=0.10),
            "T0_mal0": replace(a, maliyet=0.0), "T0_mal5": replace(a, maliyet=0.0005), "T0_mal20": replace(a, maliyet=0.002),
            "T0_sig10": replace(a, hedef_sigma=0.10), "T0_sig20": replace(a, hedef_sigma=0.20),
            "T0_uk": replace(a, uzun_yalniz=False)}


def kurucu_asamasi() -> list[str]:
    SONUC_DIR.mkdir(parents=True, exist_ok=True)
    satir: list[str] = []
    a = QP.Ayar()
    u2_dis: dict[str, dict[str, str]] = {}
    for pen in U1_PENCERE:
        t = time.time()
        d1 = u1_verisi(pen)
        g1 = u1_gruplari(d1)
        for ad, ay in kollar_u1().items():
            _yaz(f"{pen}_{ad}", kol_kos(d1, g1, pen, ay))
        satir.append(f"U1 {pen}: {len(d1)} sembol, {len(kollar_u1())} kol, {round(time.time() - t, 1)} sn")
        if pen not in U2_PENCERE + U2_BILGI_PENCERE:
            continue
        t = time.time()
        d2, dis = u2_verisi(pen)
        u2_dis[pen] = dis
        g2 = {s: QP.etf_gruplari()[s] for s in d2}
        uk_etf = replace(a, uzun_yalniz=False, uzun_yalniz_gruplar=tuple(sorted(set(g1.values()))))
        _yaz(f"{pen}_E0", kol_kos(d2, g2, pen, a))
        _yaz(f"{pen}_E0k", kol_kos(d2, g2, pen, replace(a, uzun_yalniz=False)))
        _yaz(f"{pen}_E1", kol_kos(d2, g2, pen, replace(a, skor="ewmac")))
        _yaz(f"{pen}_E1k", kol_kos(d2, g2, pen, replace(a, skor="ewmac", uzun_yalniz=False)))
        _yaz(f"{pen}_Eew", esit_agirlik_kos(d2, pen, a))
        db = {**d1, **d2}
        gb = {**g1, **g2}
        _yaz(f"{pen}_B0", kol_kos(db, gb, pen, a))
        _yaz(f"{pen}_B0k", kol_kos(db, gb, pen, uk_etf))
        _yaz(f"{pen}_B1", kol_kos(db, gb, pen, replace(a, skor="ewmac")))
        ak = altmis_kirk(pen, a)
        if ak is not None:
            _yaz(f"{pen}_6040", ak)
        satir.append(f"U2/B {pen}: {len(d2)} ETF (dışlanan {len(dis)}), {round(time.time() - t, 1)} sn")
    (SONUC_DIR / "u2_dislanan.json").write_text(json.dumps(u2_dis, ensure_ascii=False, indent=1), encoding="utf-8")
    return satir


def _yaz(ad: str, r: dict) -> None:
    with open(SONUC_DIR / f"k_{ad}.pkl", "wb") as f:
        pickle.dump(r, f)


def _oku(ad: str) -> dict | None:
    p = SONUC_DIR / f"k_{ad}.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def _motor(pen: str, kol: str, duzen: str, tohum: int) -> dict | None:
    p = QC.SONUC_DIR / f"pf_{pen}_{kol}_{duzen}_{tohum}.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def parite() -> dict:
    """ÖN-KOŞUL E: C/q0/liste motor koşusu bugünkü önbellekle yeniden → Tur-101 dosyasıyla günlük getiri farkı."""
    C._isci_hazirla()
    liste = u1_sembolleri()
    data = QC.izleme_verisi("C", liste)
    sira = [s for s in liste if s in data]
    sk = {s: QC.skor_once(d) for s, d in data.items()}
    with QC.cekirdek("q0", sk):
        yeni = QC.portfoy_kos(data, sira, bas=QC._pencere("C")[0], plan=False, kol="q0")
    eski = _motor("C", "q0", "liste", 0)
    if eski is None:
        return {"tamam": False, "neden": "Tur-101 dosyası yok"}
    a, b = yeni["r"], eski["r"]
    ortak = a.index.intersection(b.index)
    fark = float(np.max(np.abs(a.loc[ortak].to_numpy() - b.loc[ortak].to_numpy()))) if len(ortak) else float("nan")
    return {"tamam": bool(len(ortak) == len(a) == len(b) and fark == 0.0), "fark": fark, "gun": int(len(ortak)),
            "gun_yeni": int(len(a)), "gun_eski": int(len(b)), "islem_yeni": int(yeni["islem"]),
            "islem_eski": int(eski["islem"])}


# ---------------------------------------------------------------------------------------------------
# Ölçüler ve kapılar
# ---------------------------------------------------------------------------------------------------
def metrik(r: pd.Series) -> dict:
    return C.seri_metrik(r.to_numpy(float), GUN)


def olcekli_mdd(r: pd.Series, hedef_vol: float) -> float | None:
    """Günlük getiriyi gerçekleşen oynaklığı `hedef_vol` (yıllık) olacak şekilde ölçekle → MDD (%). Sharpe değişmez."""
    x = r.to_numpy(float)
    x = x[np.isfinite(x)]
    if x.size < 20 or x.std(ddof=1) == 0:
        return None
    k = hedef_vol / (x.std(ddof=1) * math.sqrt(GUN))
    # Tur-132 (BULGU-132-M7): ölçekli günde k·x ≤ −1 özkaynağı sıfırın altına itip %133,6 MDD üretiyordu; tepe de
    # başlangıç 1,0'ı içermiyordu. Özkaynak 0'da durur (iflas = %100 düşüş).
    eq = np.cumprod(np.maximum(1.0 + k * x, 0.0))
    tepe = np.maximum(np.maximum.accumulate(eq), 1.0)
    return round(float(((tepe - eq) / tepe).max()) * 100, 2)


def stouffer(zler: list[float | None]) -> float | None:
    z = [v for v in zler if v is not None and math.isfinite(v)]
    return round(sum(z) / math.sqrt(len(z)), 3) if z else None


def _p(z: float | None) -> float:
    from statistics import NormalDist
    # Tur-128 (BULGU-128-59): NaN z `sorted` geçişliliğini bozup (NaN < x hep False) z = 6'lık hipotezi bile reddettirebiliyordu;
    # ölçülemeyen z = kanıt yok (p = 1).
    if z is None or not math.isfinite(z):
        return 1.0
    return 1.0 - NormalDist().cdf(z)


def holm(zler: dict[str, float | None], alfa: float = HOLM_ALFA) -> dict[str, bool]:
    """Tek yönlü Holm-Bonferroni: p artan sırayla p_(i) ≤ α/(m−i+1); ilk başarısızlıktan sonra hepsi reddedilmez."""
    sira = sorted(zler, key=lambda k: _p(zler[k]))
    m = len(sira)
    out = {k: False for k in zler}
    for i, k in enumerate(sira):
        if _p(zler[k]) <= alfa / (m - i):
            out[k] = True
        else:
            break
    return out


def motor_ozeti(pen: str, kol: str = "q0") -> dict | None:
    perm_ham = [_motor(pen, kol, "perm", t) for t in PERM]
    perm = [p for p in perm_ham if p is not None]
    if len(perm) != len(perm_ham):
        return None
    m = [metrik(p["r"]) for p in perm]
    liste = _motor(pen, kol, "liste", 0)
    return {"sharpe": [x["sharpe"] for x in m], "mdd": [x["mdd_pct"] for x in m], "vol": [x["vol_pct"] for x in m],
            "sharpe_medyan": float(np.median([x["sharpe"] for x in m])),
            "mdd_medyan": float(np.median([x["mdd_pct"] for x in m])),
            "vol_medyan": float(np.median([x["vol_pct"] for x in m])),
            "liste": metrik(liste["r"]) if liste else None, "r_liste": liste["r"] if liste else None,
            "maruziyet": float(np.mean([p["maruziyet"] for p in perm])),
            "ort_acik": float(np.mean([p["ort_acik"] for p in perm]))}


def rapor() -> dict:
    karne: dict = {"tur": 121, "uretim": time.strftime("%Y-%m-%d %H:%M"), "c_son": C_SON,
                   "ayar": QP.Ayar().__dict__, "pencereler": {}, "hipotez": {}}
    # --- kol metrikleri
    for pen in U1_PENCERE:
        blok: dict = {"motor_q0": None, "motor_q1": None, "kollar": {}}
        for kol in ("q0", "q1"):
            mo = motor_ozeti(pen, kol)
            if mo is not None:
                blok[f"motor_{kol}"] = {k: v for k, v in mo.items() if k != "r_liste"}
        adlar = list(kollar_u1()) + (["E0", "E0k", "E1", "E1k", "Eew", "B0", "B0k", "B1", "6040"]
                                     if pen in U2_PENCERE + U2_BILGI_PENCERE else [])
        for ad in adlar:
            k = _oku(f"{pen}_{ad}")
            if k is None:
                continue
            blok["kollar"][ad] = {**metrik(k["r"]), "devir_yillik": round(k.get("devir_yillik", 0.0), 3),
                                  "brut_ort": round(k.get("brut_ort", 0.0), 3),
                                  "net_ort": None if k.get("net_ort") is None else round(k["net_ort"], 3),
                                  "n_sembol": k.get("n_sembol"),
                                  "kurucu": k.get("kurucu")}
        karne["pencereler"][pen] = blok
    # --- H1
    h1: dict = {"pencere": {}}
    z1: list[float | None] = []
    for pen in U1_PENCERE:
        mo = motor_ozeti(pen, "q0")
        t0 = _oku(f"{pen}_T0")
        if mo is None or t0 is None:
            h1["pencere"][pen] = None
            z1.append(None)
            continue
        m = metrik(t0["r"])
        mdd_olc = olcekli_mdd(t0["r"], mo["vol_medyan"] / 100.0)
        sf = QKR.sharpe_fark(t0["r"], mo["r_liste"], GUN)
        z1.append(sf["z"])
        h1["pencere"][pen] = {"sharpe_T0": m["sharpe"], "sharpe_p0_medyan": round(mo["sharpe_medyan"], 3),
                              "sharpe_p0_aralik": [min(mo["sharpe"]), max(mo["sharpe"])],
                              "mdd_T0_olcekli": mdd_olc, "mdd_p0_medyan": round(mo["mdd_medyan"], 2),
                              "vol_p0_medyan": round(mo["vol_medyan"], 2), "mdd_T0_ham": m["mdd_pct"],
                              "vol_T0": m["vol_pct"], "memmel_vs_liste": sf,
                              "i": bool(m["sharpe"] is not None and m["sharpe"] > mo["sharpe_medyan"]),
                              "ii": bool(mdd_olc is not None and mdd_olc <= mo["mdd_medyan"])}
    h1["birlesik_z"] = stouffer(z1)
    h1["pencere_kosulu"] = all(v is not None and v["i"] and v["ii"] for v in h1["pencere"].values())
    # --- H2
    h2: dict = {"pencere": {}}
    z2: list[float | None] = []
    for pen in U1_PENCERE:
        a, b = _oku(f"{pen}_T1"), _oku(f"{pen}_T0")
        if a is None or b is None:
            h2["pencere"][pen] = None
            z2.append(None)
            continue
        sf = QKR.sharpe_fark(a["r"], b["r"], GUN)
        z2.append(sf["z"])
        h2["pencere"][pen] = {**sf, "devir_T1": round(a["devir_yillik"], 2), "devir_T0": round(b["devir_yillik"], 2)}
    h2["birlesik_z"] = stouffer(z2)
    h2["pencere_kosulu"] = sum(1 for v in h2["pencere"].values() if v and v["ds"] is not None and v["ds"] > 0) >= 3
    # --- H3
    h3: dict = {"pencere": {}}
    z3: list[float | None] = []
    for pen in U2_PENCERE:
        a, b = _oku(f"{pen}_B0"), _oku(f"{pen}_T0")
        if a is None or b is None:
            h3["pencere"][pen] = None
            z3.append(None)
            continue
        sf = QKR.sharpe_fark(a["r"], b["r"], GUN)
        z3.append(sf["z"])
        h3["pencere"][pen] = sf
    h3["birlesik_z"] = stouffer(z3)
    h3["pencere_kosulu"] = all(v is not None and v["ds"] is not None and v["ds"] > 0 for v in h3["pencere"].values())
    # BİLGİ: A'da B0 − T0
    a, b = _oku("A_B0"), _oku("A_T0")
    h3["bilgi_A"] = QKR.sharpe_fark(a["r"], b["r"], GUN) if a is not None and b is not None else None
    # --- Holm + hüküm
    hol = holm({"H1": h1["birlesik_z"], "H2": h2["birlesik_z"], "H3": h3["birlesik_z"]})
    for ad, h in (("H1", h1), ("H2", h2), ("H3", h3)):
        h["holm"] = hol[ad]
        h["gecti"] = bool(h["pencere_kosulu"] and hol[ad])
        karne["hipotez"][ad] = h
    karne["hukum"] = {ad: karne["hipotez"][ad]["gecti"] for ad in ("H1", "H2", "H3")}
    karne["parite"] = json.loads((SONUC_DIR / "parite.json").read_text(encoding="utf-8")) \
        if (SONUC_DIR / "parite.json").exists() else None
    karne["u2_dislanan"] = json.loads((SONUC_DIR / "u2_dislanan.json").read_text(encoding="utf-8")) \
        if (SONUC_DIR / "u2_dislanan.json").exists() else None
    if karne["parite"] is not None and not karne["parite"].get("tamam"):
        karne["hukum"] = {"H1": None, "H2": karne["hukum"]["H2"], "H3": karne["hukum"]["H3"]}
        karne["hukum_notu"] = "ön-koşul E tutmadı → H1 hükmü YOK (motor tabanı yeniden üretilmeli)"
    karne["parmak_izi"] = C.girdi_parmak_izi(sorted(set(u1_sembolleri()) | set(QP.etf_gruplari())))
    KARNE.write_text(json.dumps(karne, ensure_ascii=False, indent=1, default=_json), encoding="utf-8")
    return karne


# ---------------------------------------------------------------------------------------------------
# TEŞHİS (SONRADAN, kapısız) — ön-kayıtlı hüküm görüldükten SONRA eklendi; karnenin `hukum`/`hipotez` alanlarına
# DOKUNMAZ, ayrı `teshis_sonradan` anahtarına yazılır. Sorular: (a) H3'ün kaybı maliyet varsayımından mı (likit ETF'te
# taraf başı %0,1 kötümser)? (b) T0'ın p0'a üstünlüğü "hepsini küçük tut" kurgusundan mı, çıkış kuralından mı (q1 =
# sinyal çıkışlı motor)? (c) Z'deki MDD kaybı nerede? (d) H1 kuralı T1'e uygulansaydı (BİLGİ; hüküm değildir).
# ---------------------------------------------------------------------------------------------------
TESHIS_MALIYET = 0.0002


def _dd_tarihi(r: pd.Series, hedef_vol: float) -> dict | None:
    x = r.to_numpy(float)
    if x.size < 20 or np.nanstd(x) == 0:
        return None
    k = hedef_vol / (np.nanstd(x, ddof=1) * math.sqrt(GUN))
    eq = np.cumprod(1.0 + k * np.nan_to_num(x))
    tepe = np.maximum.accumulate(eq)
    dd = (tepe - eq) / tepe
    j = int(np.argmax(dd))
    i = int(np.argmax(eq[: j + 1]))
    return {"mdd": round(float(dd[j]) * 100, 2), "tepe": str(r.index[i].date()), "dip": str(r.index[j].date())}


def teshis() -> dict:
    out: dict = {"not": "SONRADAN, kapısız — ön-kayıtlı hükmü DEĞİŞTİRMEZ", "maliyet": TESHIS_MALIYET}
    # (a) maliyet duyarlılığı: U1 ve B aynı düşük maliyetle
    a = replace(QP.Ayar(), maliyet=TESHIS_MALIYET)
    mal: dict = {}
    for pen in U2_PENCERE:
        d1 = u1_verisi(pen)
        g1 = u1_gruplari(d1)
        d2, _ = u2_verisi(pen)
        g2 = {s: QP.etf_gruplari()[s] for s in d2}
        db, gb = {**d1, **d2}, {**g1, **g2}
        k = {"T0": kol_kos(d1, g1, pen, a), "T1": kol_kos(d1, g1, pen, replace(a, skor="ewmac")),
             "E0": kol_kos(d2, g2, pen, a), "E1": kol_kos(d2, g2, pen, replace(a, skor="ewmac")),
             "B0": kol_kos(db, gb, pen, a), "B1": kol_kos(db, gb, pen, replace(a, skor="ewmac"))}
        mal[pen] = {ad: metrik(v["r"])["sharpe"] for ad, v in k.items()}
        mal[pen]["B0_T0"] = QKR.sharpe_fark(k["B0"]["r"], k["T0"]["r"], GUN)
        mal[pen]["B1_T1"] = QKR.sharpe_fark(k["B1"]["r"], k["T1"]["r"], GUN)
    out["a_maliyet"] = mal
    # (b) T0/T1 ↔ q1 (sinyal çıkışlı motor) — kazanç kurgudan mı çıkıştan mı?
    b: dict = {}
    for pen in U1_PENCERE:
        mq = motor_ozeti(pen, "q1")
        t0, t1 = _oku(f"{pen}_T0"), _oku(f"{pen}_T1")
        if mq is None or t0 is None or t1 is None:
            continue
        b[pen] = {"q1_medyan": round(mq["sharpe_medyan"], 3), "q1_aralik": [min(mq["sharpe"]), max(mq["sharpe"])],
                  "T0": metrik(t0["r"])["sharpe"], "T1": metrik(t1["r"])["sharpe"],
                  "T0_q1liste": QKR.sharpe_fark(t0["r"], mq["r_liste"], GUN),
                  "T1_q1liste": QKR.sharpe_fark(t1["r"], mq["r_liste"], GUN)}
    out["b_cikis_mi_kurgu_mu"] = b
    # (c) Z'de MDD anatomisi + (d) H1 kuralı T1'e
    c: dict = {}
    d: dict = {}
    for pen in U1_PENCERE:
        mo = motor_ozeti(pen, "q0")
        t0, t1 = _oku(f"{pen}_T0"), _oku(f"{pen}_T1")
        if mo is None or t0 is None or t1 is None:
            continue
        hv = mo["vol_medyan"] / 100.0
        c[pen] = {"T0": _dd_tarihi(t0["r"], hv), "p0_liste": _dd_tarihi(mo["r_liste"], hv)}
        m1 = metrik(t1["r"])
        d[pen] = {"sharpe_T1": m1["sharpe"], "i": bool(m1["sharpe"] > mo["sharpe_medyan"]),
                  "mdd_T1_olcekli": olcekli_mdd(t1["r"], hv), "mdd_p0_medyan": round(mo["mdd_medyan"], 2),
                  "ii": bool((olcekli_mdd(t1["r"], hv) or 1e9) <= mo["mdd_medyan"]),
                  "z_vs_p0_liste": QKR.sharpe_fark(t1["r"], mo["r_liste"], GUN)["z"]}
    out["c_mdd_anatomisi"] = c
    out["d_h1_kurali_T1_bilgi"] = {"pencere": d, "birlesik_z": stouffer([v["z_vs_p0_liste"] for v in d.values()])}
    karne = json.loads(KARNE.read_text(encoding="utf-8"))
    onceki = {k: karne[k] for k in ("hukum", "hipotez")}
    karne["teshis_sonradan"] = out
    assert {k: karne[k] for k in ("hukum", "hipotez")} == onceki       # ön-kayıtlı alanlar değişmez
    KARNE.write_text(json.dumps(karne, ensure_ascii=False, indent=1, default=_json), encoding="utf-8")
    return out


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def ozet_md(karne: dict) -> str:
    def f(x, nd=2):
        return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))
    s = [f"# Tur-121 karne özeti ({karne['uretim']})", "", f"Hüküm: {karne['hukum']}", ""]
    for ad in ("H1", "H2", "H3"):
        h = karne["hipotez"][ad]
        s.append(f"## {ad}: birleşik z {f(h['birlesik_z'], 3)} · pencere koşulu {h['pencere_kosulu']} · Holm {h['holm']} "
                 f"→ {'GEÇTİ' if h['gecti'] else 'GEÇMEDİ'}")
        for pen, v in h["pencere"].items():
            s.append(f"- {pen}: {v}")
    s.append("")
    for pen, b in karne["pencereler"].items():
        s.append(f"## Pencere {pen}")
        mo = b.get("motor_q0")
        if mo:
            s.append(f"- motor q0 8 sıra Sharpe {min(mo['sharpe']):.2f}…{max(mo['sharpe']):.2f} (medyan "
                     f"{mo['sharpe_medyan']:.2f}), MDD medyan {mo['mdd_medyan']:.1f}, vol medyan {mo['vol_medyan']:.1f}")
        mq = b.get("motor_q1")
        if mq:
            s.append(f"- motor q1 8 sıra Sharpe {min(mq['sharpe']):.2f}…{max(mq['sharpe']):.2f} (medyan {mq['sharpe_medyan']:.2f})")
        for ad, k in b["kollar"].items():
            s.append(f"- {ad}: S {f(k.get('sharpe'))} · CAGR {f(k.get('cagr_pct'))} · vol {f(k.get('vol_pct'))} · "
                     f"MDD {f(k.get('mdd_pct'))} · devir/yıl {f(k.get('devir_yillik'))} · brüt {f(k.get('brut_ort'))} · "
                     f"n {k.get('n_sembol')}")
    return "\n".join(s)


def _cli() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Tur-121 quant portföy kurucusu (ön-kayıtlı)")
    ap.add_argument("--asama", choices=("indir", "parite", "kurucu", "rapor", "teshis", "ozet"), required=True)
    a = ap.parse_args()
    SONUC_DIR.mkdir(parents=True, exist_ok=True)
    if a.asama == "indir":
        r = indir()
        (SONUC_DIR / "indir.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    elif a.asama == "parite":
        r = parite()
        (SONUC_DIR / "parite.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        print(r)
    elif a.asama == "kurucu":
        for x in kurucu_asamasi():
            print(x, flush=True)
    elif a.asama == "rapor":
        print(ozet_md(rapor()))
    elif a.asama == "teshis":
        print(json.dumps(teshis(), ensure_ascii=False, indent=1, default=_json))
    else:
        print(ozet_md(json.loads(KARNE.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    _cli()
