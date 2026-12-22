"""Ön-kayıtlı İLERİ sınama: canlı quant motoru ↔ sinyal çıkışlı motor ↔ hedef-ağırlık sinyal aileleri (Tur-122).

Kurallar, evren, kollar ve karar ölçütleri `docs/ONKAYIT_QUANT_PORTFOY_2026-11-18.md`de DONDURULDU (belgenin SHA-256'sı
kilitte). Bu dosya yalnız ölçer; hiçbir parametre sonuç görüldükten sonra değişmez.

    python -m research.ileri_quant_portfoy kilitle                 # BİR KEZ: veri indir, kanarya dondur, parmak izi → kilit
    python -m research.ileri_quant_portfoy guncelle [--en-az-gun 6] # kilidi doğrula → veri yenile → deftere yeni günleri EKLE
    python -m research.ileri_quant_portfoy rapor                   # yalnız defterden rapor (ağ yok)

Kilit DAVRANIŞSALDIR (kripto/σ_ML21 düzeneği): kilit günü verisinin dondurulmuş kopyası (KANARYA) üzerinde her kolun
2018-01-01 → kayıt günü getirileri BİREBİR yeniden üretilmeli. Kod, `.env` risk ayarı ya da kurucu değişirse fark çıkar ve
`guncelle` deftere YAZMAZ (farkı basar) — "aynı sistem mi ölçülüyor?" sorusu her güncellemede makineyle sorulur.
Defter yalnız sona eklenir; yazılmış satır yeniden hesaplanıp karşılaştırılır, asla üzerine yazılmaz.
Gece görevi (`forward-harness.ps1`) `guncelle --en-az-gun 6` çağırır → haftada bir gerçek iş, diğer günler anında çıkar.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KOK = ROOT / "data" / "ileri_quant_portfoy"
DEFTER = KOK / "defter.csv"
KANARYA = KOK / "kanarya"
DURUM = KOK / "son_guncelleme.json"
RAPOR = KOK / "rapor.json"
VERI = Path.home() / "nihai_hist" / "ileri_quant_portfoy" / "veri"     # haftalık tazelenen önbellek (OneDrive DIŞI)
KILIT = ROOT / "research" / "ileri_quant_portfoy_kilit.json"
ONKAYIT = ROOT / "docs" / "ONKAYIT_QUANT_PORTFOY_2026-11-18.md"

KAYIT_GUNU = pd.Timestamp("2026-11-18")      # ileri getiri = bu günden SONRAKİ kapanışlar (ilki 2026-11-19)
IZ_BAS = "2018-01-01"                       # değerlendirme (ve parmak izi) başı; motor ısınması 2008'den
H1_ARA = pd.Timestamp("2029-11-18")          # 3 yıl: yalnız ARA rapor (karar yok, erken durdurma yok)
H2_KARAR = pd.Timestamp("2032-11-18")        # 6 yıl: birincil karar
AILE_KOLLARI: tuple[str, ...] = ("tsmom", "ewmac", "kirilim", "birlesik", "kesitsel", "donus", "yuksek52")
MOTOR_KOLLARI: tuple[str, ...] = ("q0", "q1")
KOLLAR: tuple[str, ...] = MOTOR_KOLLARI + tuple(f"tw_{a}" for a in AILE_KOLLARI)
BIRINCIL: dict[str, tuple[str, str]] = {"P1": ("q1", "q0"), "P2": ("tw_ewmac", "q0")}
TOL = 1e-8
GUN = 252
GUC_Z = 0.8416                               # %80 güç
# Tur-136 (BULGU-136-Y4): ön-kayıtlı modelin sektör eşlemesi KİLİT ANINDAKİdir. Canlı eşleme düzeltildi (TSM/NBIS/ONDS
# "UNKNOWN" → "TECH"); motor kollarının sektör tavanı ve aile kollarının grup tavanı bu eşlemeyi okur, dondurulmazsa
# kanarya izi sessizce değişirdi. Ön-kayıt belgesi (§3) "canlı tavanlar kilit anındaki .env/kod ile" der.
KILIT_SEKTORLERI: dict[str, str] = {
    "AAPL": "TECH", "MSFT": "TECH", "SPY": "ETF_US_BROAD", "NVDA": "TECH", "TSLA": "DISCRETIONARY",
    "QQQ": "ETF_NASDAQ", "HPQ": "TECH", "LMT": "INDUSTRIALS", "AMD": "TECH", "IBM": "TECH", "TSM": "UNKNOWN",
    "MRVL": "TECH", "MU": "TECH", "AVGO": "TECH", "NOW": "TECH", "NBIS": "UNKNOWN", "ORCL": "TECH",
    "ONDS": "UNKNOWN", "CSCO": "TECH", "AMZN": "DISCRETIONARY", "CVX": "ENERGY", "XOM": "ENERGY",
    "GE": "INDUSTRIALS", "DELL": "TECH", "GOOGL": "TECH", "JPM": "FINANCE", "V": "FINANCE", "QCOM": "TECH",
    "CRWD": "TECH",
}


@contextmanager
def kilit_sektorleri() -> Iterator[None]:
    """`nihai.config.get_sector`ü kilit anındaki eşlemeye sabitler (yalnız bu sembollerde; çıkışta geri alır)."""
    from nihai import config as cfg
    eski = cfg._SECTOR_LOOKUP
    cfg._SECTOR_LOOKUP = {**eski, **KILIT_SEKTORLERI}
    try:
        yield
    finally:
        cfg._SECTOR_LOOKUP = eski


# ── veri ───────────────────────────────────────────────────────────────────────────────────────────
def _onbellek(kok: Path) -> None:
    """`piyasalar` önbelleğini sınamaya özel dizine yönlendir (Tur-96 önbelleği DEĞİŞMEZ) ve işçiyi o dizinden kur."""
    from research import coklu_piyasa as C
    from research import piyasalar as P
    P.CACHE_DIR = kok
    C._HAZIR["v"] = False
    C._isci_hazirla()


def indir(semboller: list[str]) -> None:
    from research import piyasalar as P
    VERI.mkdir(parents=True, exist_ok=True)
    P.CACHE_DIR = VERI
    for s in [*semboller, "^VIX"]:
        if P.indir(s).empty:
            raise SystemExit(f"{s} indirilemedi — ağ/yfinance")


def veri(semboller: list[str], kesim: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """Kesimden ÖNCEKİ (tamamlanmış) günlük barlar; Tur-96 hazırlığı (bayat bar, aralık onarımı, ölçek)."""
    from research import coklu_piyasa as C
    out = {}
    for s in semboller:
        df = C.hazirla(s)
        df = df[df.index < kesim]
        if len(df) > 0:
            out[s] = df
    return out


def evren(semboller: list[str]) -> tuple[list[str], dict[str, str]]:
    """Kilit anındaki evren: Tur-97 kuralıyla (`kusur_nedeni`) dışlananlar ayrılır."""
    from research import coklu_piyasa as C
    from research import piyasalar as P
    ok: list[str] = []
    dis: dict[str, str] = {}
    for s in semboller:
        neden = C.kusur_nedeni("ABD", P.yukle(s))
        (dis.__setitem__(s, neden) if neden else ok.append(s))
    return ok, dis


# ── kollar ─────────────────────────────────────────────────────────────────────────────────────────
def kollar(data: dict[str, pd.DataFrame], sira: list[str]) -> dict[str, pd.Series]:
    """Dokuz kolun günlük getirisi (IZ_BAS'tan). Motor: Tur-101 portföy döngüsü, liste sırası; aile: Tur-121 kurucusu."""
    from nihai.config import get_sector
    from nihai.signals import quant_portfoy as QP
    from research import quant_cekirdek as QC
    sira = [s for s in sira if s in data]
    out: dict[str, pd.Series] = {}
    sk = {s: QC.skor_once(d) for s, d in data.items()}
    with kilit_sektorleri():
        for kol in MOTOR_KOLLARI:
            with QC.cekirdek(kol, sk):
                out[kol] = QC.portfoy_kos(data, sira, bas=IZ_BAS, plan=False, kol=kol)["r"]
        gr = {s: get_sector(s) for s in sira}
    for a in AILE_KOLLARI:
        out[f"tw_{a}"] = QP.kos({s: data[s] for s in sira}, QP.Ayar(skor=a), gr, bas=IZ_BAS)["r"]
    return out


def ileri_gerceklesen(k: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Tur-131 (BULGU-131-K1, Gemini 4. denetim): motor kolları (q0/q1) `portfoy_kos`ta karar barı i'ye i+1'in getirisini
    damgalar; SON barda i+1 olmadığından getiri GERÇEKLEŞMEDEN 0,0 yazılır. Bu satır deftere girince bir sonraki
    güncellemede gerçek değerle yeniden hesaplanıp `birlestir` uyuşmazlığıyla (çıkış 3) defteri KALICI kilitliyordu
    (2026-11-23 q0/q1 = 0,0). İleri deftere yalnız gerçekleşmiş satır girer. `kollar` DEĞİŞMEZ → kanarya izi (kilit)
    bit-denk; tarih damgası sözleşmesi (q0/q1 bir gün önde) ön-kayıtta olduğu gibi korunur."""
    return {ad: (s.iloc[:-1] if ad in MOTOR_KOLLARI and len(s) else s) for ad, s in k.items()}


def gerceklesme_hizala(k: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Motor kollarının (q0/q1) DAMGASINI gerçekleşme gününe taşır: damga d → takvimde d'den SONRAKİ ilk işlem günü.
    Takvim = aile kollarının (gerçekleşme günüyle damgalı) tarihlerinin birleşimi; karşılığı olmayan son damga düşer.

    Tur-132 (BULGU-132-8, Gemini 5. denetim K8): `portfoy_kos` karar barı i'ye i+1'in getirisini damgalar, hedef-
    ağırlık kurucusu (`tw_*`) ise t'nin getirisini t'ye. P2 (`tw_ewmac` ↔ `q0`) ve MDE ham damgayla eşleşince
    `tw_ewmac[t]` ↔ `q0[t]` = t+1'in getirisi kıyaslanıyordu: kanaryada ρ 0,797 → 0,160, Memmel se 2,03× şişik
    (MDE_H2 0,729 → 1,484), z 2,742 → 1,348. Ön-kayıt "ileri getirilerde eşleşik Sharpe farkı" ve "ilki 2026-11-19"
    der — eşleşme GERÇEKLEŞME gününe göredir; bu fonksiyon ölçüm kodunu belgeye uydurur. Defter ve kanarya izi
    damga sözleşmesini korur (kilit bit-denk); hizalama yalnız KIYASTA yapılır."""
    takvim = pd.DatetimeIndex(sorted(set().union(*[set(s.index) for ad, s in k.items()
                                                   if ad not in MOTOR_KOLLARI and len(s)])))
    out: dict[str, pd.Series] = {}
    for ad, s in k.items():
        if ad not in MOTOR_KOLLARI or not len(s) or not len(takvim):
            out[ad] = s
            continue
        j = takvim.searchsorted(pd.DatetimeIndex(s.index), side="right")
        ok = j < len(takvim)
        out[ad] = pd.Series(s.to_numpy(float)[ok], index=takvim[j[ok]], name=s.name)
    return out


DUZELTME = KOK / "duzeltmeler.jsonl"


def son_bar_duzelt(uygula: bool = False) -> list[dict]:
    """Tur-131 (BULGU-131-K1): `ileri_gerceklesen` öncesi deftere yazılmış GERÇEKLEŞMEMİŞ son-bar satırlarını bulur:
    motor kolunun (q0/q1) son tarihindeki getiri TAM 0,0 iken aynı tarihte EN AZ BİR aile kolu sıfır-dışı. Varsayılan
    yalnız RAPORLAR; `uygula=True` defteri yedekler (defter.yedek-<zaman>.csv), satırları siler ve `duzeltmeler.jsonl`a
    kayıt düşer. Silinen tarih bir sonraki `guncelle`de gerçekleşmiş değeriyle yeniden yazılır. Ön-kayıt belgesine ve
    kilide DOKUNMAZ (yalnız defterin hatalı satırları; operatör onayıyla)."""
    d = defter_oku()
    if d.empty:
        return []
    bulunan: list[dict] = []
    for kol in MOTOR_KOLLARI:
        g = d[d.kol == kol]
        if g.empty:
            continue
        t = g.tarih.max()
        satir = g[g.tarih == t]
        aile = d[(d.tarih == t) & d.kol.str.startswith("tw_")]
        # Gemini ikinci incelemesi: `.all()` tek bir aile kolu o gün düz (0,0) kaldığında gerçekleşmemiş satırı
        # kaçırıyordu. Yanlış pozitif ZARARSIZDIR (silinen satır bir sonraki `guncelle`de aynı değerle geri yazılır);
        # yanlış negatif defteri kilitli bırakır → "en az bir aile kolu sıfır-dışı" yeterli kanıttır.
        if len(satir) == 1 and float(satir.getiri.iloc[0]) == 0.0 and len(aile) and (aile.getiri != 0.0).any():
            bulunan.append({"tarih": str(t.date()), "kol": kol, "getiri": 0.0})
    if uygula and bulunan:
        damga = time.strftime("%Y%m%d-%H%M%S")
        yedek = KOK / f"defter.yedek-{damga}.csv"
        yedek.write_bytes(DEFTER.read_bytes())
        sil = {(pd.Timestamp(b["tarih"]), b["kol"]) for b in bulunan}
        kalan = d[[(t, k) not in sil for t, k in zip(d.tarih, d.kol, strict=True)]]
        # Gemini ikinci incelemesi: OneDrive altındaki deftere ham `to_csv` yarım dosya bırakabilirdi → atomik.
        from nihai.atomic_io import atomic_write_text
        atomic_write_text(DEFTER, kalan.assign(tarih=kalan.tarih.dt.strftime("%Y-%m-%d")).to_csv(index=False),
                          newline="")
        with DUZELTME.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"zaman": damga, "neden": "BULGU-131-K1 gerçekleşmemiş son bar (0,0)",
                                "silinen": bulunan, "yedek": yedek.name}, ensure_ascii=False) + "\n")
    return bulunan


def parmak_izi(s: pd.Series) -> dict:
    """Tarih + 12 haneye yuvarlanmış getiri → sha256; farkın YILINI bulmak için yıllık toplamlar."""
    s = s.sort_index()
    h = hashlib.sha256(s.index.values.astype("datetime64[D]").astype(np.int64).tobytes()
                       + np.round(s.to_numpy(float), 12).tobytes()).hexdigest()
    return {"n": int(s.size), "sha": h,
            "yil": {str(y): round(float(v), 10) for y, v in s.groupby(s.index.year).sum().items()}}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def kanarya_izi(semboller: list[str]) -> dict[str, dict]:
    _onbellek(KANARYA)
    k = kollar(veri(semboller, KAYIT_GUNU), semboller)
    return {ad: parmak_izi(s) for ad, s in k.items()}


def iz_farki(beklenen: dict, olculen: dict) -> list[str]:
    sorun = []
    for ad in KOLLAR:
        b, o = beklenen.get(ad), olculen.get(ad)
        if b is None or o is None:
            sorun.append(f"{ad}: parmak izi eksik")
            continue
        if b["sha"] != o["sha"]:
            yillar = [y for y in b["yil"] if abs(b["yil"].get(y, 0.0) - o["yil"].get(y, math.nan)) > 1e-9]
            sorun.append(f"{ad}: kanarya getirileri kilitten farklı (n {b['n']}→{o['n']}; yıllar {yillar[:6]})")
    return sorun


# ── güç (MDE) ──────────────────────────────────────────────────────────────────────────────────────
def mde(k: dict[str, pd.Series]) -> dict:
    """Kanarya penceresindeki eşleşik farkın standart hatasından ileri ufuklarda ayırt edilebilen en küçük ΔSharpe:
    se_N = se_tarih · √(n_tarih / (252·N)); MDE = (z_α + z_güç) · se_N. z_α: Holm'un ilk adımı (α/2, 1,96) ve ikinci
    adımı (α, 1,645). Bu sayılar KİLİTTE durur; sonuç görüldükten sonra yeniden hesaplanmaz.

    Tur-132 (BULGU-132-8): eşleştirme gerçekleşme gününe göre (`gerceklesme_hizala`). Kilitteki `mde` 2026-11-18'de
    HİZASIZ hesaplanmıştı (P2 MDE_H2 1,484; hizalı 0,729) ve kilit DEĞİŞTİRİLMEZ — rapor ikisini de taşır."""
    from research import quant_karar as QKR
    k = gerceklesme_hizala(k)
    out: dict[str, dict | None] = {}
    for ad, (a, b) in BIRINCIL.items():
        sf = QKR.sharpe_fark(k[a], k[b], GUN)
        if sf["se"] is None:
            out[ad] = None
            continue
        r = {"se_tarih": round(sf["se"], 4), "n_tarih": sf["n"], "rho": sf.get("rho"), "ds_tarih": sf["ds"]}
        for ufuk, yil in (("H1", 3), ("H2", 6)):
            se_n = sf["se"] * math.sqrt(sf["n"] / (GUN * yil))
            r[f"mde_{ufuk}_196"] = round((1.96 + GUC_Z) * se_n, 3)
            r[f"mde_{ufuk}_1645"] = round((1.645 + GUC_Z) * se_n, 3)
        out[ad] = r
    return out


# ── defter ─────────────────────────────────────────────────────────────────────────────────────────
def defter_oku() -> pd.DataFrame:
    # Tur-132 (BULGU-132-D1): pandas'ın varsayılan ayrıştırıcısı 17 haneli getirileri tam geri döndürmüyor (27 satırın
    # 23'ü ≤ 1e-16 kayıyordu) → `son_bar_duzelt` defteri yeniden yazınca SİLİNMEYEN satırlar da değişiyordu. Tam okuma.
    return pd.read_csv(DEFTER, parse_dates=["tarih"], float_precision="round_trip") if DEFTER.exists() else (
        pd.DataFrame(columns=["tarih", "kol", "getiri"]))


def uzun(k: dict[str, pd.Series]) -> pd.DataFrame:
    parca = [pd.DataFrame({"tarih": s.index, "kol": ad, "getiri": s.to_numpy(float)}) for ad, s in k.items()]
    return pd.concat(parca, ignore_index=True)


def birlestir(Y: pd.DataFrame, defter: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """(eklenecek satırlar, uyuşmazlıklar). Yalnız kayıt gününden SONRAKİ satırlar; deftere yazılmış satır yeniden
    hesaplananla TOL içinde aynı olmalı (değilse hiçbir şey eklenmez).

    Tur-132 (BULGU-132-8): motor kolları bir gün önde damgalandığından KAYIT_GUNU damgalı motor satırı ön-kaydın
    "ilk ileri gün"üdür (2026-11-19 gerçekleşen; karar 2026-11-18 kapanışında, kilitten sonra). `> KAYIT_GUNU` onu
    sessizce siliyordu → motor kolu hep bir gün eksik başlıyordu. Bu satır, defterde daha sonraki motor satırları
    varken de (bir kez) eklenir; defter yine yalnız SONA eklenir."""
    ilk_motor = Y.kol.isin(MOTOR_KOLLARI) & (Y.tarih == KAYIT_GUNU)
    Y = Y[(Y.tarih > KAYIT_GUNU) | ilk_motor]
    sorun: list[str] = []
    if not defter.empty:
        m = defter.merge(Y, on=["tarih", "kol"], how="left", suffixes=("", "_yeni"))
        kayip = m[m.getiri_yeni.isna()]
        if len(kayip):
            sorun.append(f"{len(kayip)} yazılmış satır yeniden hesapta YOK (ör. {kayip.iloc[0].tarih.date()} {kayip.iloc[0].kol})")
        fark = (m.getiri - m.getiri_yeni).abs()
        kotu = m[fark > TOL]
        if len(kotu):
            r = kotu.iloc[0]
            sorun.append(f"{len(kotu)} yazılmış satır değişti (ör. {r.tarih.date()} {r.kol}: {r.getiri} → {r.getiri_yeni})")
        son = defter.groupby("kol").tarih.max().rename("_son").reset_index()
        Y = Y.merge(son, on="kol", how="left")
        var = set(zip(defter.tarih, defter.kol, strict=True))
        eksik_ilk = Y.kol.isin(MOTOR_KOLLARI) & (Y.tarih == KAYIT_GUNU) & ~pd.Series(
            [(t, k) in var for t, k in zip(Y.tarih, Y.kol, strict=True)], index=Y.index, dtype=bool)
        Y = Y[Y._son.isna() | (Y.tarih > Y._son) | eksik_ilk].drop(columns="_son")
    return Y.sort_values(["tarih", "kol"]).reset_index(drop=True), sorun


# ── rapor ──────────────────────────────────────────────────────────────────────────────────────────
def rapor(defter: pd.DataFrame | None = None, bugun: pd.Timestamp | None = None) -> dict:
    from research import coklu_piyasa as C
    from research import quant_karar as QKR
    from research import tur121_quant_portfoy as T121
    defter = defter_oku() if defter is None else defter
    bugun = bugun or pd.Timestamp(datetime.now(UTC).date())
    kilit = json.loads(KILIT.read_text(encoding="utf-8")) if KILIT.exists() else {}
    seri = {ad: g.set_index("tarih").getiri.sort_index() for ad, g in defter.groupby("kol")} if len(defter) else {}
    seri = gerceklesme_hizala(seri)       # Tur-132 (BULGU-132-8): motor damgası → gerçekleşme günü (tarihler de)
    kol_ozet: dict[str, dict] = {}
    for ad in KOLLAR:
        s = seri.get(ad)
        if s is None or s.empty:
            kol_ozet[ad] = {"n": 0}
            continue
        m = C.seri_metrik(s.to_numpy(float), GUN)
        kol_ozet[ad] = {"n": int(s.size), "ilk": str(s.index[0].date()), "son": str(s.index[-1].date()),
                        "toplam_pct": m.get("toplam_pct"), "sharpe": m.get("sharpe") if s.size >= 20 else None,
                        "mdd_pct": m.get("mdd_pct")}
    karsilastirma = {}
    zler: dict[str, float | None] = {}
    for p, (a, b) in BIRINCIL.items():
        if a in seri and b in seri and len(seri[a]) >= 60:
            sf = QKR.sharpe_fark(seri[a], seri[b], GUN)
            karsilastirma[p] = {"aday": a, "taban": b, **sf}
            zler[p] = sf["z"]
        else:
            karsilastirma[p] = {"aday": a, "taban": b, "z": None, "neden": "ileri gün < 60"}
            zler[p] = None
    asama = "KARAR" if bugun >= H2_KARAR else ("ARA_H1" if bugun >= H1_ARA else "BIRIKIYOR")
    karar = None
    if asama == "KARAR":
        hol = T121.holm(zler)
        karar = {p: bool(hol[p] and (karsilastirma[p].get("ds") or 0) > 0) for p in BIRINCIL}
    out = {"uretim": time.strftime("%Y-%m-%d %H:%M"), "kayit_gunu": str(KAYIT_GUNU.date()), "asama": asama,
           "h1_ara": str(H1_ARA.date()), "h2_karar": str(H2_KARAR.date()),
           "ileri_gun": int(max((v.get("n", 0) for v in kol_ozet.values()), default=0)),
           "kollar": kol_ozet, "birincil": karsilastirma, "karar": karar, "mde": kilit.get("mde"),
           "hizalama": ("Tur-132 (BULGU-132-8): motor kolları (q0/q1) gerçekleşme gününe hizalanarak eşleştirilir "
                        "(ön-kayıt §2 'ilki 2026-11-19', §4 'eşleşik fark'). Kilitteki `mde` hizasız hesaplanmıştı "
                        "(P2 MDE_H2 1,484); aynı kanaryada hizalı değer 0,729 — kilit değiştirilmedi, ikisi de "
                        "bilgidir."),
           "not": "H2'den önce KARAR YOK ve erken durdurma YOK; ara sayılar bilgidir."}
    return out


TESHIS = KOK / "uyusmazlik_teshisi.json"


def _teshis_yaz(Y: pd.DataFrame, defter: pd.DataFrame) -> None:
    """Uyuşmayan yazılmış satırları (eski ↔ yeniden hesap) ve kol türünü (motor: ayrık / aile: sürekli) kaydeder."""
    m = defter.merge(Y, on=["tarih", "kol"], how="left", suffixes=("", "_yeni"))
    m["fark"] = m.getiri_yeni - m.getiri
    kotu = m[m.fark.abs() > TOL]
    _yaz_json(TESHIS, {
        "zaman": time.strftime("%Y-%m-%d %H:%M"), "tol": TOL, "kanarya_kilidi": "GECTI",
        "yorum": "kod aynı (kanarya bit-denk); fark veri revizyonundan. Motor kolları ayrık kararlıdır, aile kolları sürekli.",
        "uyusmayan": [{"tarih": str(r.tarih.date()), "kol": r.kol, "yazilan": float(r.getiri),
                       "yeniden": (None if pd.isna(r.getiri_yeni) else float(r.getiri_yeni)),
                       "fark": (None if pd.isna(r.fark) else float(r.fark)),
                       "tur": "motor" if r.kol in MOTOR_KOLLARI else "aile"} for r in kotu.itertuples()],
        "aile_en_buyuk_fark": float(m[~m.kol.isin(MOTOR_KOLLARI)].fark.abs().max()) if len(m) else None})


def _yaz_json(p: Path, d: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


# ── komutlar ───────────────────────────────────────────────────────────────────────────────────────
def kilitle() -> None:
    if KILIT.exists():
        raise SystemExit("kilit zaten var — ön-kayıt bir kez kilitlenir")
    if not ONKAYIT.exists():
        raise SystemExit(f"ön-kayıt belgesi yok: {ONKAYIT}")
    from research import quant_kayma as QK
    liste = QK.izleme_listesi()
    indir(liste)
    _onbellek(VERI)
    semboller, dis = evren(liste)
    if KANARYA.exists():
        shutil.rmtree(KANARYA)
    KANARYA.mkdir(parents=True)
    from research import piyasalar as P
    for s in [*semboller, "^VIX"]:
        shutil.copy2(P._dosya(s, "1d"), KANARYA / P._dosya(s, "1d").name)
    _onbellek(KANARYA)
    k = kollar(veri(semboller, KAYIT_GUNU), semboller)
    kilit = {"kayit_gunu": str(KAYIT_GUNU.date()), "olusturma_utc": datetime.now(UTC).isoformat(),
             "onkayit": ONKAYIT.name, "onkayit_sha256": _sha(ONKAYIT), "semboller": semboller, "dislanan": dis,
             "kollar": list(KOLLAR), "birincil": {p: list(v) for p, v in BIRINCIL.items()},
             "kanarya_sha": {f.name: _sha(f) for f in sorted(KANARYA.glob("*.csv"))},
             "parmak_izi": {ad: parmak_izi(s) for ad, s in k.items()}, "mde": mde(k)}
    _yaz_json(KILIT, kilit)
    print(json.dumps({"semboller": len(semboller), "dislanan": dis, "mde": kilit["mde"]}, ensure_ascii=False, indent=1))


def dogrula(kilit: dict) -> list[str]:
    sorun = [] if _sha(ONKAYIT) == kilit["onkayit_sha256"] else ["ön-kayıt belgesi kilitten sonra DEĞİŞTİ"]
    for ad, sha in kilit["kanarya_sha"].items():
        p = KANARYA / ad
        if not p.exists() or _sha(p) != sha:
            sorun.append(f"kanarya dosyası kayıp/değişmiş: {ad}")
    if sorun:
        return sorun
    return iz_farki(kilit["parmak_izi"], kanarya_izi(kilit["semboller"]))


def guncelle(en_az_gun: float = 0.0) -> int:
    if not KILIT.exists():
        print("kilit yok — önce `kilitle`")
        return 1
    if en_az_gun > 0 and DURUM.exists():
        son = json.loads(DURUM.read_text(encoding="utf-8")).get("zaman", 0.0)
        if time.time() - float(son) < en_az_gun * 86400:
            print(f"ileri_quant_portfoy: son güncelleme {round((time.time() - float(son)) / 86400, 1)} gün önce — atlandı")
            return 0
    kilit = json.loads(KILIT.read_text(encoding="utf-8"))
    sorun = dogrula(kilit)
    if sorun:
        print("KİLİT DOĞRULANAMADI — deftere yazılmadı:\n  " + "\n  ".join(sorun))
        return 2
    indir(kilit["semboller"])
    _onbellek(VERI)
    bugun = pd.Timestamp(datetime.now(UTC).date())
    k = ileri_gerceklesen(kollar(veri(kilit["semboller"], bugun), kilit["semboller"]))
    yeni, sorun = birlestir(uzun(k), defter_oku())
    if sorun:
        print("YAZILMIŞ SATIRLAR TUTMADI — deftere yazılmadı:\n  " + "\n  ".join(sorun))
        # Tur-134 (teşhis, kural DEĞİŞMEDİ): kanarya kilidi az önce GEÇTİ → kod/ayar aynı. Yazılmış satırın değişmesi bu
        # durumda VERİ REVİZYONUNDAN gelir (yfinance düzeltilmiş verisi temettü/bölünmeyle geçmişi yeniden ölçekler;
        # ayrık kararlı q0/q1 bu kaymayla farklı yol izleyebilir). Ön-kayıt §3 "1e-8 içinde aynı" der ve düzeltilmiş
        # veri ister — ikisinin çelişkisi operatör kararıdır (docs/TUR134_RAPORU §defter). Satır ayrıntısı dosyaya.
        _teshis_yaz(uzun(k), defter_oku())
        print("  TEŞHİS: kanarya kilidi geçti (kod aynı) → olası VERİ REVİZYONU; ayrıntı: "
              f"{TESHIS.relative_to(ROOT)}")
        return 3
    if len(yeni):
        KOK.mkdir(parents=True, exist_ok=True)
        yeni.to_csv(DEFTER, mode="a", header=not DEFTER.exists(), index=False)
    _yaz_json(DURUM, {"zaman": time.time(), "eklenen": int(len(yeni)), "bugun": str(bugun.date())})
    r = rapor(bugun=bugun)
    _yaz_json(RAPOR, r)
    print(f"ileri_quant_portfoy: {len(yeni)} satır eklendi · ileri gün {r['ileri_gun']} · aşama {r['asama']}")
    return 0


def _cli() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Tur-122 quant ileri sınaması (ön-kayıtlı)")
    alt = ap.add_subparsers(dest="komut", required=True)
    alt.add_parser("kilitle")
    g = alt.add_parser("guncelle")
    g.add_argument("--en-az-gun", type=float, default=0.0, help="son güncellemeden bu kadar gün geçmediyse atla")
    alt.add_parser("rapor")
    dz = alt.add_parser("son-bar-duzelt", help="Tur-131: gerçekleşmemiş son-bar 0,0 satırlarını bul (--uygula ile sil)")
    dz.add_argument("--uygula", action="store_true", help="defteri yedekleyip satırları sil (operatör kararı)")
    a = ap.parse_args()
    if a.komut == "son-bar-duzelt":
        b = son_bar_duzelt(a.uygula)
        print(json.dumps({"uygulandi": bool(a.uygula and b), "satirlar": b}, ensure_ascii=False, indent=1))
        return 0
    if a.komut == "kilitle":
        kilitle()
        return 0
    if a.komut == "guncelle":
        return guncelle(a.en_az_gun)
    print(json.dumps(rapor(), ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    sys.exit(_cli())
