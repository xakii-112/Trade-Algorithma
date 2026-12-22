"""Tur-120 P18a — AĞAÇ-2: öğretmen ağacı (hgb_tur118, "oynaklık artar") yeni bilgi türleri, çok daha fazla hisse ve
kripto ile yeniden kurmak; yalnız işlemcide (ekran kartı YOK). Sonuç P18'de TERA/PETA'nın öğretmeni olur.

Neden (P17): 4 kat aktarım verisi 27B'ye +0,0051 kazandırdı, 3,85 kat parametre +0,0010. Öğrencinin tavanı öğretmendir
(C'de T0 0,7870); öğretmen eğitim döneminin yalnız 30 hissesini (493 bin satır) ve 15 fiyat/hacim bilgisini görüyor.

Veri (hepsi ~/nihai_hist; depodaki data/ OneDrive'dır, büyük dosya oraya yazılmaz):
- Hisse 1 dk SIP, normal seans: özgün 30 sembol `noral_282m/sip_rth` (A0 bit-denk yeniden kurulur), diğerleri `sip_1m`
  (canlı 520 + 1.050 ek likit sembol, `research.veri_deposu hisse`). Evren BUGÜNÜN listesidir → survivorship yanlılığı.
- Kripto 1 dk `kripto_1m` (Binance, 75 parite, 7/24; gün = UTC günü).
- Günlük dış bilgiler: VIX / VIX9D (`data/cboe_cache`), sembol örtük oynaklığı (Dolt `volatility_history`, 2019-02 →
  2026-08-26; 7 günden bayat değer KULLANILMAZ), bilanço günleri (SEC EDGAR 8-K Madde 2.02 kabul zamanı;
  `nihai.data.insider._get`), FOMC açıklama günleri (`FOMC_TARIHLERI`, federalreserve.gov, 2026-11-22'de alındı).

Satır, hedef ve bölme `research.tur118_hesap` ile AYNIDIR: 5 dk bar, her 30 dk örnek (bar_no % 6 == 0, bar_no ≥ 12),
hedef = sonraki 1 saatin gerçekleşen oynaklığı geçen 1 saatinkinden büyük mü (aynı gün). Eğitim/test sınırı özgün 30
sembollük panelin günlerinden (`tarih_bolmesi`, %80 + 5 gün arındırma) alınır ve TÜM sembollere uygulanır.

Yeni özellikler (`YENI_OZELLIKLER`, hepsi NEDENSEL — yalnız t anında bilinen):
  rv_dun        önceki seansın gün içi gerçekleşen oynaklığı (gece getirisi hariç)
  rv5g          önceki 5 seansın rv ortalaması
  gece          bugünkü açılış / önceki kapanış (log)
  rv_bugun      açılıştan t'ye kadar gün içi gerçekleşen oynaklık (gece hariç)
  rv12_dun_oran rv12 / (rv_dun / √(78/12)) — son saat, dünün tipik saatine göre
  vix_dun       VIX'in önceki gün kapanışı
  vix_vade      VIX9D / VIX, önceki gün
  iv_dun        sembolün örtük oynaklığı, önceki gün (≤ 7 gün bayat)
  iv_hv         örtük / gerçekleşen oynaklık (Dolt hv_current), önceki gün
  kazanc_gun    son bilanço tepki gününden beri geçen işlem günü (0 = bugün; 8-K 2.02 açılıştan ÖNCE kabul edildiyse o
                gün, sonra edildiyse ertesi işlem günü tepki günüdür; tavan 60; EDGAR'da hiç 2.02 yoksa NaN)
  fomc_dk       FOMC açıklama gününde 14:00 ET'ye kalan dakika (geçtiyse negatif), diğer günler NaN
Ağaç eksik değerle doğal çalışır (HistGradientBoosting); özgün 15 özellikten biri eksik satır yine düşülür.

Aşamalar: kazanc (EDGAR önbelleği) · panel (sembol başı parquet, çok süreç) · testler (D, C eşlemesi, E, K) · egit (kollar,
olasılıklar, eşleştirilmiş önyükleme, hüküm) — çıktı ~/nihai_hist/tur120/agac2/.
EK ÖN-KAYIT — P18a (2026-11-22 ~15:30 yerel; hiçbir kolun eğitimi ya da test sonucu görülmeden; yalnız 3 sembollük
duman denemesi (özellik dağılımı, NaN oranı) görüldü):
  Kollar (hepsi HistGradientBoosting, işlemci; `KOLLAR`):
    A0_118  30 hisse, özgün 15 özellik, `hgb_tur118` (BUGÜNKÜ öğretmen T0; tüm eğitim dönemi havuzu, 493 bin satır)
    A0      30 hisse, 15 özellik, `hgb_ag2` (max_iter 1000, lr 0,05, 63 yaprak, min yaprak 50, l2 1,0, erken durdurma
            %10 doğrulama, 20 tur sabır, tohum 0) — model ayarının tek başına etkisi
    A1      30 hisse, 15 + 11 yeni özellik, hgb_ag2
    A2      30 hisse + diğer hisseler (eğitim dönemi satırlarından ≈7,5 milyon, satır başına eşit olasılık, tohum
            20261125), 15 özellik, hgb_ag2
    A12     A2'nin verisi + 11 yeni özellik, hgb_ag2  ← AĞAÇ-2 ADAYI
    A3      A12 + kripto (≈2 milyon satır; yalnız SPY'nin işlem gördüğü 5 dk barlar, çünkü özgün 15'in hepsi dolu olmalı)
            + `kripto` bayrağı, hgb_ag2
  Test kümeleri: D (HÜKÜM) = özgün 30 hissenin test döneminden (2024-10 → 2026-10-05) 20.000 satır, özgün 2.000, A, B ve
    C ÇIKARILDIKTAN sonra (tohum 20261122; İLK kullanım; 15 özellikli kopyası `oynaklik_test20k_d.npz` P18 için).
    C (bilgi; kullanılmış küme): A0_118'in C AUC'si P17'nin T0_C'si (0,78697) ile |fark| < 0,0005 olmalı (denetim; float32
    girdi yüzünden bit-denklik beklenmez). E (bilgi) = diğer hisselerin test döneminden 20.000 satır (tohum 20261123).
    K (bilgi) = kripto test döneminden 20.000 satır (tohum 20261124).
  KURAL-A2 (hüküm): Δ = AUC_D(A12) − AUC_D(A0_118), eşleştirilmiş önyükleme (2.000 tekrar, tohum 0).
    Δ ≥ +0,003 VE %95 alt > 0 → DAHA_IYI: "Ağaç-2 bugünkü öğretmenden daha iyi; P18'de öğretmen olur" · |Δ| < 0,003 → ESIT
    (öğretmen T0 kalır) · Δ ≤ −0,003 → GERIDE · Δ ≥ +0,003 ama alt ≤ 0 → BELIRSIZ (hüküm kurulmaz).
  KURAL-AK (karar): A3 − A12 (D) ≥ +0,003 VE alt > 0 → kripto Ağaç-2'ye girer (öğretmen A3); aksi hâlde girmez.
  KURAL-AF (bilgi, kaynak ayrımı; D'de eşleştirilmiş): A0 − A0_118 (ayar) · A1 − A0 (yeni bilgi) · A2 − A0 (hisse sayısı)
    · A12 − A2 · A12 − A1 · A12 − A0. E ve K'da kol AUC'leri (genelleme), C'de bütün kollar.
  BEKLENTİ (dürüst): A0 − A0_118 −0,001 … +0,002; A1 − A0 +0,002 … +0,010 (en olası katkı önceki gün / gün içi oynaklık ve
    bilanço günü); A2 − A0 +0,002 … +0,008; A12 − A0_118 +0,004 … +0,015 → KURAL-A2 olası DAHA_IYI; A3 − A12 −0,002 …
    +0,002 → KATKI_YOK olası.
  YEDEK KURALLAR (sonuç görülmeden uygulanır): büyük kollardan biri bellek yetmezliğiyle düşerse A2, A12 ve A3'ün üçünde
    birden diğer hisse satırı 5 milyona, kripto 1,5 milyona iner. İndirilemeyen semboller dışarıda kalır (sayısı yazılır).
  SINIR: evren bugünün likit listesi (borsadan çıkmış hisse YOK → survivorship); Dolt örtük oynaklığı 2019-02 öncesinde ve
    2026-08-26 sonrasında yok (eksik değer); kripto yalnız ABD seansındaki satırlar; tek tohum.

P18a SONUCU (2026-11-22 18:21 yerel; `agac2.json`, günlük `agac2_egit_tam.log`, toplam 1.185 sn):
  Veri: 1.050 ek sembolün hepsi indi (1.571 sembol bilanço önbelleği, 0 hata; SEC'te CIK'i olmayan 115 → kazanc_gun NaN);
    panel 1.539 hisse / 28,5 milyon satır (2 SPAC birimi az veri); D, C, K test dosyaları yeniden kurulunca MD5'leri
    DEĞİŞMEDİ, E = 1.534 hisseden 20.000 satır (taban 0,342). Eğitim havuzu: 30 hisse 493.369 · diğer 7.497.899 · kripto
    928.396 (kriptonun TÜM eğitim satırı; 2 milyon hedefinin altında kaldı). Yedek kural gerekmedi (bellek yetti).
  C denetimi GEÇTİ: AUC_C(A0_118) 0,78727, P17 T0_C ile fark 0,00030 < 0,0005.
  Kol AUC (D · C · E · K): A0_118 0,7845 · 0,7873 · 0,7816 · 0,6958 | A0 0,7839 · 0,7854 · 0,7780 · 0,7008 |
    A1 0,8104 · 0,8113 · 0,8094 · 0,7237 | A2 0,7854 · 0,7878 · 0,7914 · 0,7216 | A12 0,8126 · 0,8113 · 0,8180 · 0,7372 |
    A3 0,8130 · 0,8114 · 0,8182 · 0,7784. Büyük kollar 1.000 turu doldurdu (erken durmadı); A12 366 sn, A3 412 sn.
  KURAL-A2: A12 − A0_118 (D) = +0,0281 [+0,0244, +0,0318] → DAHA_IYI — Ağaç-2 (A12) P18'de öğretmen olur.
  KURAL-AK: A3 − A12 (D) = +0,0004 [−0,0004, +0,0012] → KATKI_YOK — kripto Ağaç-2'ye GİRMEZ (öğretmen A12).
  KURAL-AF (D): ayar A0 − A0_118 −0,0006 [−0,0019, +0,0008] · yeni bilgi A1 − A0 +0,0265 [+0,0229, +0,0301] · hisse sayısı
    A2 − A0 +0,0015 [−0,0004, +0,0034] · A12 − A1 +0,0021 [+0,0002, +0,0041] · A12 − A2 +0,0272.
  BEKLENTİ kıyası: yeni bilgi beklenenden 2,6 kat büyük (üst sınır +0,010); hisse sayısı 30 hissenin kendi testinde beklenen
    aralığın ALTINDA (+0,0015) ama diğer hisselerde (E) +0,0134 ve kriptoda (K) +0,0208 → çok hisse GENELLEMEYİ büyütür,
    30 hissenin kendi isabetini çok az. Kripto verisi kripto testinde büyük katkı (K'da A3 − A12 +0,0412) ama hisse
    hükmünü değiştirmez.
  KALİBRASYON (bilgi, hükmün parçası değil): test dönemi taban oranı eğitimden düşük (D 0,333 ↔ eğitim 0,346/0,354) →
    A12'nin D'deki ortalama olasılığı 0,381 (A1 0,357, A0_118 0,340). Brier yine A0_118'den iyi (0,1646 ↔ 0,1723) ama
    A1'den kötü (0,1634). P18'de damıtma etiketi olarak kullanılmadan önce kesişim/sıcaklık düzeltmesi gerekir.
  BSS satırları kolun KENDİ eğitim tabanına göredir (kollar arasında birebir kıyaslanamaz); kıyas için AUC ve Brier.

Kullanım: python -m research.tur120_agac2 --asama kazanc|panel|testler|egit
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nihai.console import ensure_utf8_stdout

HIST = Path.home() / "nihai_hist"
OUT = HIST / "tur120" / "agac2"
RTH_DIR = HIST / "noral_282m" / "sip_rth"
SIP_DIR = HIST / "sip_1m"
KRIPTO_DIR = HIST / "kripto_1m"
REPO = Path(__file__).resolve().parents[1]
CBOE_DIR = REPO / "data" / "cboe_cache"
DOLT_PARQUET = REPO / "data" / "dolt_cache" / "volatility_history__master.parquet"
ET = ZoneInfo("America/New_York")

YENI_OZELLIKLER = ["rv_dun", "rv5g", "gece", "rv_bugun", "rv12_dun_oran", "vix_dun", "vix_vade", "iv_dun", "iv_hv",
                   "kazanc_gun", "fomc_dk"]
IV_BAYAT_GUN = 7
KAZANC_TAVAN = 60
ADIM, H_UFUK = 6, 12
TARIH_SON = pd.Timestamp("2026-10-06")     # özgün panelin son günü 2026-10-05 → diğer semboller de orada kesilir

# federalreserve.gov fomccalendars.htm + fomchistorical2016..2020.htm, "monetaryYYYYMMDDa.htm" basın bildirisi bağlantıları
# (2026-11-22'de alındı). Planlı toplantıların açıklaması 14:00 ET'dir; birkaç plan dışı bildiri (2019-10-11, 2020-03-03/
# 15/23/31, 2020-08-27, 2025-08-22) de listededir — saatleri farklı olabilir (gürültü, sızıntı değil).
FOMC_TARIHLERI: tuple[str, ...] = (
    "20160127", "20160316", "20160427", "20160615", "20160727", "20160921", "20161102", "20161214", "20170201", "20170315",
    "20170503", "20170614", "20170726", "20170920", "20171101", "20171213", "20180131", "20180321", "20180502", "20180613",
    "20180801", "20180926", "20181108", "20181219", "20190130", "20190320", "20190501", "20190619", "20190731", "20190918",
    "20191011", "20191030", "20191211", "20200129", "20200303", "20200315", "20200323", "20200331", "20200429", "20200610",
    "20200729", "20200827", "20200916", "20201105", "20201216", "20210127", "20210317", "20210428", "20210616", "20210728",
    "20210922", "20211103", "20211215", "20220126", "20220316", "20220504", "20220615", "20220727", "20220921", "20221102",
    "20221214", "20230201", "20230322", "20230503", "20230614", "20230726", "20230920", "20231101", "20231213", "20240131",
    "20240320", "20240501", "20240612", "20240731", "20240918", "20241107", "20241218", "20250129", "20250319", "20250507",
    "20250618", "20250730", "20250822", "20250917", "20251029", "20251210", "20260128", "20260318", "20260429", "20260617",
    "20260729", "20260916", "20261028")


# --------------------------------------------------------------------------- saf, nedensel özellik fonksiyonları
def gun_ozellikleri(b: pd.DataFrame, rv12: pd.Series) -> pd.DataFrame:
    """5 dk bar çerçevesinden (o/h/l/c/v + `gun`) bar düzeyinde rv_dun, rv5g, gece, rv_bugun, rv12_dun_oran.
    Gün içi getiriler gecenin sıçramasını İÇERMEZ (günün ilk barının getirisi = ilk bar kapanışı / açılışı)."""
    c, gun = b["c"], b["gun"]
    lr = np.log(c).diff()
    ilk = gun != gun.shift(1)
    lr_ici = lr.where(~ilk, np.log(c / b["o"]))           # günün ilk barı: kendi açılışına göre (gece hariç)
    kare = lr_ici ** 2
    gun_rv = np.sqrt(kare.groupby(gun).sum())             # gün → o günün gün içi rv'si (gün bitince bilinir)
    gun_kapanis = c.groupby(gun).last()
    gun_acilis = b["o"].groupby(gun).first()
    onceki_rv = gun_rv.shift(1)
    rv5 = gun_rv.rolling(5, min_periods=5).mean().shift(1)
    gece = np.log(gun_acilis / gun_kapanis.shift(1))
    out = pd.DataFrame(index=b.index)
    out["rv_dun"] = gun.map(onceki_rv).to_numpy()
    out["rv5g"] = gun.map(rv5).to_numpy()
    out["gece"] = gun.map(gece).to_numpy()
    out["rv_bugun"] = np.sqrt(kare.groupby(gun).cumsum()).to_numpy()
    # Tur-134 (BULGU-134-O3, Gemini 6. denetim): ölçek ABD seansının 78 beş-dakikalık barını varsayıyordu; 7/24 kriptoda
    # UTC gününde 288 bar → sabit oynaklıkta oran 1 yerine √(78/288) = 0,52. Gün başına bar sayısı veriden (medyan;
    # hissede 78 → bit-denk).
    bar_gun = float(gun.value_counts().median()) if len(gun) else 78.0
    out["rv12_dun_oran"] = (rv12 / (out["rv_dun"] / np.sqrt(bar_gun / 12) + 1e-12)).to_numpy()
    return out


def onceki_gun_degeri(gunler: Iterable[Any], seri: pd.Series, max_gun: int | None = None) -> np.ndarray:
    """Her gün için `seri`nin o günden KESİNLİKLE önceki son değeri (gün sonu verisi gün içinde bilinmez).
    `max_gun` verilirse son değer bundan daha eski (takvim günü) ise NaN."""
    g = pd.DatetimeIndex(pd.to_datetime(list(gunler))).normalize()
    s = seri.dropna().sort_index()
    s.index = pd.DatetimeIndex(s.index).normalize()
    s = s[~s.index.duplicated(keep="last")]
    out = np.full(len(g), np.nan)
    if len(s) == 0 or len(g) == 0:
        return out
    tarih = s.index.to_numpy()
    k = np.searchsorted(tarih, g.to_numpy(), side="left") - 1      # < gün olan son indeks
    ok = k >= 0
    out[ok] = s.to_numpy(float)[k[ok]]
    if max_gun is not None:
        yas = (g.to_numpy()[ok] - tarih[k[ok]]) / np.timedelta64(1, "D")
        v = out[ok]
        v[yas > max_gun] = np.nan
        out[ok] = v
    return out


def kazanc_tepki_gunleri(islem_gunleri: Iterable[Any], kabul_et: Iterable[datetime]) -> list[pd.Timestamp]:
    """Her 8-K 2.02 kabul zamanı (tz'li, ET) için tepki günü: açılışı (09:30 ET) kabulden SONRA olan ilk işlem günü."""
    gunler = sorted(pd.Timestamp(g).normalize() for g in islem_gunleri)
    acilis = [pd.Timestamp(g.year, g.month, g.day, 9, 30, tz=ET) for g in gunler]
    tepki: set[pd.Timestamp] = set()
    for a in kabul_et:
        at = pd.Timestamp(a)
        at = at.tz_localize(ET) if at.tzinfo is None else at.tz_convert(ET)
        i = int(np.searchsorted(np.array([x.value for x in acilis]), at.value, side="right"))
        if i < len(gunler):
            tepki.add(gunler[i])
    return sorted(tepki)


def kazanc_gun_serisi(islem_gunleri: Iterable[Any], tepki_gunleri: Iterable[Any],
                      tavan: int = KAZANC_TAVAN) -> pd.Series:
    """İşlem günü → son tepki gününden beri geçen İŞLEM günü (0 = bugün); ilk tepki gününden önce NaN; tavan uygulanır."""
    gunler = pd.DatetimeIndex(sorted({pd.Timestamp(g).normalize() for g in islem_gunleri}))
    tepki = {pd.Timestamp(g).normalize() for g in tepki_gunleri}
    out = np.full(len(gunler), np.nan)
    son = -1
    for i, g in enumerate(gunler):
        if g in tepki:
            son = i
        if son >= 0:
            out[i] = min(i - son, tavan)
    return pd.Series(out, index=gunler)


def fomc_dakika(ts_utc: pd.DatetimeIndex, tarihler: Iterable[str] = FOMC_TARIHLERI) -> np.ndarray:
    """tz'siz UTC damgalar → FOMC açıklama gününde (ET takvim günü) 14:00 ET'ye kalan dakika; diğer günler NaN.
    Damga = 5 dk barın AÇILIŞI; bilgi barın kapanışında kullanılır → kalan süre bar sonundan ölçülür."""
    gunset = {pd.Timestamp(t).date() for t in tarihler}
    et = pd.DatetimeIndex(ts_utc).tz_localize("UTC").tz_convert(ET) + pd.Timedelta(minutes=5)
    out = np.full(len(et), np.nan)
    gun = et.normalize()
    hedef = gun + pd.Timedelta(hours=14)
    maske = np.array([d.date() in gunset for d in gun])
    if maske.any():
        out[maske] = ((hedef[maske] - et[maske]) / pd.Timedelta(minutes=1)).to_numpy(float)
    return out


# --------------------------------------------------------------------------- dış tablolar
def vix_tablolari(kok: Path = CBOE_DIR) -> tuple[pd.Series, pd.Series]:
    def oku(ad: str) -> pd.Series:
        d = pd.read_csv(kok / f"{ad}.csv", parse_dates=["date"])
        return d.set_index("date")["close"].astype(float)

    vix, vix9 = oku("VIX"), oku("VIX9D")
    return vix, (vix9 / vix).dropna()


def iv_tablosu(semboller: Iterable[str], yol: Path = DOLT_PARQUET) -> dict[str, pd.DataFrame]:
    d = pd.read_parquet(yol, columns=["date", "act_symbol", "iv_current", "hv_current"])
    d = d[d["act_symbol"].isin(set(semboller))].copy()
    d["date"] = pd.to_datetime(d["date"])
    return {s: g.set_index("date").sort_index()[["iv_current", "hv_current"]] for s, g in d.groupby("act_symbol")}


def kazanc_kabul_zamanlari(sym: str, onbellek: Path, ag: bool = True) -> list[str] | None:
    """EDGAR'dan sembolün 8-K Madde 2.02 kabul zamanları (ISO, ET). Önbellek dosyası varsa ağ YOK. None = CIK yok/hata.
    `ag=False`: önbellek yoksa ağa ÇIKMADAN None (panel işçileri paralel koşar; SEC sınırı süreçler arası paylaşılmaz)."""
    yol = onbellek / f"{sym}.json"
    if yol.exists():
        v = json.loads(yol.read_text(encoding="utf-8"))
        return None if v.get("cik") is None else list(v["kabul"])
    if not ag:
        return None
    from nihai.data.insider import _get, ticker_to_cik

    cik = ticker_to_cik(sym)
    kayit: dict[str, Any] = {"sym": sym, "cik": cik, "kabul": [], "dosyalar": 0}
    if cik is not None:
        blok = _get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json")
        if blok is None:
            return None                                    # ağ hatası → önbelleğe YAZMA (sonraki koşu yeniden dener)
        parcalar = [((blok.get("filings") or {}).get("recent") or {})]
        for f in ((blok.get("filings") or {}).get("files") or []):
            if str(f.get("filingTo", "9999")) >= "2016-01-01":
                ek = _get(f"https://data.sec.gov/submissions/{f['name']}")
                if ek is None:
                    return None
                parcalar.append(ek)
                kayit["dosyalar"] += 1
        for rec in parcalar:
            formlar = rec.get("form", []) or []
            maddeler = rec.get("items", [""] * len(formlar)) or [""] * len(formlar)
            kabul = rec.get("acceptanceDateTime", [""] * len(formlar)) or [""] * len(formlar)
            for fo, it, ak in zip(formlar, maddeler, kabul, strict=False):
                if str(fo).startswith("8-K") and "2.02" in [p.strip() for p in str(it).split(",")] and ak:
                    t = pd.Timestamp(ak)
                    t = t.tz_localize("UTC") if t.tzinfo is None else t
                    kayit["kabul"].append(t.tz_convert(ET).isoformat())
        kayit["kabul"] = sorted(set(kayit["kabul"]))
    onbellek.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(kayit, ensure_ascii=False), encoding="utf-8")
    return None if cik is None else list(kayit["kabul"])


# --------------------------------------------------------------------------- sembol paneli
def bar_cercevesi(sym: str, grup: str) -> pd.DataFrame | None:
    """5 dk barlar. grup: 'hisse30' (özgün `sip_rth`, tur118 ile bit-denk) · 'hisse' (`sip_1m`) · 'kripto'."""
    from research import tur118_hesap as H

    if grup == "hisse30":
        return H.sembol_cercevesi(sym, RTH_DIR)
    kok = SIP_DIR if grup == "hisse" else KRIPTO_DIR
    parcalar = [pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(kok, f"{sym}_*.parquet")))]
    parcalar = [p for p in parcalar if len(p)]
    if not parcalar:
        return None
    b = H.bes_dakika(pd.concat(parcalar)[["open", "high", "low", "close", "volume"]])
    return b[b.index < TARIH_SON]


def sembol_paneli(b: pd.DataFrame, spy: pd.DataFrame | None, vix: pd.Series, vix_vade: pd.Series,
                  iv: pd.DataFrame | None, kabul: list[str] | None, kripto: bool) -> pd.DataFrame:
    """Örneklenmiş satırlar: özgün 15 özellik (tur118, aynen) + `YENI_OZELLIKLER` + y + kripto bayrağı.
    Özgün 15'ten biri ya da hedef eksik satır düşer (tur120_tavan.bolme_indisleri ile aynı süzgeç)."""
    from research import tur118_hesap as H

    f, y = H.ozellik_hedef(b, spy)
    g = gun_ozellikleri(b, f["rv12"])
    sec = ((f.bar_no % ADIM == 0) & (f.bar_no >= 12)).to_numpy()
    f, y, g = f[sec], y[sec], g[sec]
    yy = y["oynaklik_artar"]
    ok = (yy.notna() & f.notna().all(axis=1)).to_numpy()
    gunler = pd.DatetimeIndex(f.index).normalize()
    ek = g.copy()
    ek["vix_dun"] = onceki_gun_degeri(gunler, vix)
    ek["vix_vade"] = onceki_gun_degeri(gunler, vix_vade)
    if iv is not None and len(iv):
        ek["iv_dun"] = onceki_gun_degeri(gunler, iv["iv_current"], IV_BAYAT_GUN)
        oran = (iv["iv_current"] / iv["hv_current"]).replace([np.inf, -np.inf], np.nan)
        ek["iv_hv"] = onceki_gun_degeri(gunler, oran, IV_BAYAT_GUN)
    else:
        ek["iv_dun"] = np.nan
        ek["iv_hv"] = np.nan
    if kabul is None or kripto:
        ek["kazanc_gun"] = np.nan
    else:
        islem = pd.DatetimeIndex(b["gun"].unique())
        seri = kazanc_gun_serisi(islem, kazanc_tepki_gunleri(islem, [pd.Timestamp(k) for k in kabul]))
        ek["kazanc_gun"] = gunler.map(seri).to_numpy(float) if len(seri) else np.nan
    ek["fomc_dk"] = fomc_dakika(pd.DatetimeIndex(f.index))
    out = pd.concat([f, ek[YENI_OZELLIKLER]], axis=1)[ok].astype(np.float64)
    out["y"] = yy[ok].to_numpy(float)
    out["kripto"] = float(kripto)
    out.index.name = "ts"
    return out


_ISCI: dict[str, Any] = {}


def _isci_kur(semboller: list[str]) -> None:
    from research import tur118_hesap as H

    spy_b = H.sembol_cercevesi("SPY", RTH_DIR)
    _ISCI["spy"] = H.spy_ozellik(spy_b) if spy_b is not None else None
    _ISCI["vix"], _ISCI["vix_vade"] = vix_tablolari()
    _ISCI["iv"] = iv_tablosu(semboller)


def _isci_sembol(is_: tuple[str, str, str]) -> tuple[str, str, int, str]:
    sym, grup, hedef = is_
    try:
        b = bar_cercevesi(sym, grup)
        if b is None or len(b) < 1000:
            return sym, grup, 0, "az_veri"
        kripto = grup == "kripto"
        kabul = None if kripto else kazanc_kabul_zamanlari(sym, OUT / "kazanc", ag=False)
        d = sembol_paneli(b, _ISCI["spy"], _ISCI["vix"], _ISCI["vix_vade"], _ISCI["iv"].get(sym), kabul, kripto)
        d.astype(np.float32).to_parquet(hedef)
        return sym, grup, int(len(d)), "ok"
    except Exception as e:  # noqa: BLE001 — sembol başı hata kaydedilir, koşu sürer
        return sym, grup, 0, f"HATA {type(e).__name__}: {e}"


def semboller() -> dict[str, list[str]]:
    def adlar(kok: Path) -> list[str]:
        # Tur-134 (BULGU-134-O3): `split("_")[0]` BRK_B_2024 → "BRK", `_tmp_2024` → "" veriyordu; yıl son alt çizgiden
        # ayrılır (`veri_deposu._yil_sembolu` ile aynı), alt çizgiyle başlayan geçici dosyalar atlanır.
        adlar_ = {os.path.basename(p)[: -len(".parquet")].rsplit("_", 1)[0]
                  for p in glob.glob(os.path.join(kok, "*.parquet")) if not os.path.basename(p).startswith("_")}
        return sorted(a for a in adlar_ if a)

    otuz = adlar(RTH_DIR)
    return {"hisse30": otuz, "hisse": [s for s in adlar(SIP_DIR) if s not in set(otuz)], "kripto": adlar(KRIPTO_DIR)}


def panel_kur(isci: int = 6, gruplar: Iterable[str] = ("hisse30", "hisse", "kripto")) -> dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    S = semboller()
    isler = []
    for grup in gruplar:
        (OUT / "panel" / grup).mkdir(parents=True, exist_ok=True)
        for sym in S[grup]:
            hedef = OUT / "panel" / grup / f"{sym}.parquet"
            if not hedef.exists():
                isler.append((sym, grup, str(hedef)))
    eksik = [x[0] for x in isler if x[1] != "kripto" and not (OUT / "kazanc" / f"{x[0]}.json").exists()]
    if eksik:
        raise SystemExit(f"bilanço önbelleği eksik ({len(eksik)} sembol, ör. {eksik[:5]}): önce --asama kazanc")
    hepsi = sorted({s for g in S.values() for s in g})
    durum: dict[str, Any] = {"is": len(isler), "ok": 0, "satir": 0, "hata": [], "az_veri": []}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=isci, initializer=_isci_kur, initargs=(hepsi,)) as ex:
        for i, fut in enumerate(as_completed([ex.submit(_isci_sembol, x) for x in isler]), 1):
            sym, grup, n, ne = fut.result()
            if ne == "ok":
                durum["ok"] += 1
                durum["satir"] += n
            elif ne == "az_veri":
                durum["az_veri"].append(f"{grup}/{sym}")
            else:
                durum["hata"].append(f"{grup}/{sym}: {ne}")
            if i % 50 == 0 or i == len(isler):
                print(f"[panel {i}/{len(isler)}] ok {durum['ok']} satir {durum['satir']:,} hata {len(durum['hata'])} "
                      f"{time.time() - t0:.0f} sn", flush=True)
    return durum


def kazanc_onbellegi(semboller_: Iterable[str]) -> dict[str, int]:
    say = {"cik_yok": 0, "hata": 0, "ok": 0, "kabul": 0}
    for i, sym in enumerate(semboller_, 1):
        k = kazanc_kabul_zamanlari(sym, OUT / "kazanc")
        if k is None:
            say["cik_yok" if (OUT / "kazanc" / f"{sym}.json").exists() else "hata"] += 1
        else:
            say["ok"] += 1
            say["kabul"] += len(k)
        if i % 100 == 0:
            print(f"[kazanc {i}] {say}", flush=True)
    return say


# --------------------------------------------------------------------------- test kümeleri
OZGUN15: list[str] = ["r1", "r3", "r6", "r12", "r78", "rv12", "rv78", "rv_oran", "hacim_oran", "aralik", "bar_no",
                      "gun_haftasi", "acilistan", "spy_r12", "spy_rv12"]
N_TEST = 20000
TOHUM_D, TOHUM_E, TOHUM_K, TOHUM_ORNEK = 20261122, 20261123, 20261124, 20261125
N_DIGER, N_KRIPTO = 7_500_000, 2_000_000


def grup_dosyalari(grup: str) -> list[Path]:
    return sorted((OUT / "panel" / grup).glob("*.parquet"))


def panel30() -> pd.DataFrame:
    """Özgün 30 sembolün paneli, `tur118_hesap.panel` + `bolme_indisleri` süzgeciyle AYNI sıra (sembol adı sırası)."""
    parcalar = []
    for p in grup_dosyalari("hisse30"):
        d = pd.read_parquet(p)
        d["sym"] = p.stem
        parcalar.append(d)
    return pd.concat(parcalar)


def gun_maskeleri(index: pd.Index, kes: str, son: str) -> tuple[np.ndarray, np.ndarray]:
    """(eğitim, test) gün maskeleri: eğitim gün < kes; test kes+arındırma sonrası (gün > son) ve TARIH_SON öncesi."""
    g = pd.DatetimeIndex(index).normalize()
    return np.asarray(g < pd.Timestamp(kes)), np.asarray((g > pd.Timestamp(son)) & (g < TARIH_SON))


def ornek_sec(n_toplam: int, n: int, tohum: int) -> np.ndarray:
    if n_toplam <= n:
        return np.arange(n_toplam)
    return np.sort(np.random.default_rng(tohum).choice(n_toplam, n, replace=False))


def testleri_kur() -> dict[str, Any]:
    """D (taze, özgün 30 sembolün test dönemi; özgün 2.000, A, B, C ÇIKARILMIŞ), C eşlemesi, E (diğer hisselerin test
    dönemi), K (kripto test dönemi). A0'ın özgün 15 özelliği tur118 panelinin süzülmüş hâliyle BİREBİR denetlenir."""
    from research import tur118_hesap as H
    from research import tur120_tavan as T
    from research.tur120_agac_taban import satir_esle

    F, Y = H.panel()
    b = T.bolme_indisleri(F, Y)
    del F, Y
    p30 = panel30()
    Fa = b["F"].to_numpy(float)
    denetim: dict[str, Any] = {"satir_tur118": int(len(Fa)), "satir_agac2": int(len(p30))}
    assert len(p30) == len(Fa), "30 sembollük panel satır sayısı tur118 ile aynı değil"
    X15 = p30[OZGUN15].to_numpy(float)
    denetim["ozgun15_esit"] = bool(np.array_equal(X15.astype(np.float32), Fa.astype(np.float32)))
    denetim["y_esit"] = bool(np.array_equal(p30["y"].to_numpy(float), b["y"].to_numpy(float)))
    denetim["zaman_esit"] = bool(np.array_equal(p30.index.to_numpy(), b["F"].index.to_numpy()))
    assert denetim["ozgun15_esit"] and denetim["y_esit"] and denetim["zaman_esit"], denetim
    Fa32 = Fa.astype(np.float32)
    te = np.flatnonzero(b["te"])
    kullanilan = set(b["te_s"].tolist()) | set(T.taze_test(b).tolist())
    for ad in ("oynaklik_test20k_b.npz", "oynaklik_test20k_c.npz"):
        z = np.load(HIST / "tur120" / ad, allow_pickle=False)
        kullanilan |= set(satir_esle(Fa32, te, z["X"]).tolist())
    c_ix = satir_esle(Fa32, te, np.load(HIST / "tur120" / "oynaklik_test20k_c.npz", allow_pickle=False)["X"])
    kalan = np.array(sorted(set(te.tolist()) - kullanilan))
    d_ix = kalan[ornek_sec(len(kalan), N_TEST, TOHUM_D)]
    d_ix = d_ix[np.argsort(b["zt"][d_ix], kind="stable")]
    (OUT / "testler").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "testler" / "indis30.npz", D=d_ix, C=c_ix, tr=np.flatnonzero(b["tr"]), kes=b["kes"], son=b["son"])
    np.savez_compressed(HIST / "tur120" / "oynaklik_test20k_d.npz", X=Fa32[d_ix], y=b["y"].to_numpy(float)[d_ix],
                        names=np.array(OZGUN15), purge=np.array(0))
    sonuc: dict[str, Any] = {"denetim": denetim, "kes": b["kes"], "son": b["son"], "test_havuzu_30": int(len(te)),
                             "kullanilmis": int(len(kullanilan)), "D": int(len(d_ix)),
                             "D_taban": float(b["y"].to_numpy(float)[d_ix].mean()), "C": int(len(c_ix))}
    for grup, ad, tohum in (("hisse", "E", TOHUM_E), ("kripto", "K", TOHUM_K)):
        parca = []
        for p in grup_dosyalari(grup):
            d = pd.read_parquet(p)
            _, tm = gun_maskeleri(d.index, b["kes"], b["son"])
            if tm.any():
                dd = d[tm].copy()
                dd["sym"] = p.stem
                parca.append(dd)
        if not parca:
            sonuc[ad] = 0
            continue
        hepsi = pd.concat(parca)
        sec = hepsi.iloc[ornek_sec(len(hepsi), N_TEST, tohum)]
        sec.to_parquet(OUT / "testler" / f"{ad}.parquet")
        sonuc[ad] = int(len(sec))
        sonuc[f"{ad}_havuz"] = int(len(hepsi))
        sonuc[f"{ad}_taban"] = float(sec["y"].mean())
        sonuc[f"{ad}_sembol"] = int(sec["sym"].nunique())
        del hepsi, parca
    (OUT / "testler" / "testler.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    return sonuc


# --------------------------------------------------------------------------- eğitim ve hüküm
ESIK = 0.003
TEKRAR = 2000


def agac2_hukmu(fark: float, alt: float, esik: float = ESIK) -> str:
    """KURAL-A2 (A12 − A0_118, D'de, eşleştirilmiş): fark ≥ eşik VE alt > 0 → DAHA_IYI; |fark| < eşik → ESIT;
    fark ≤ −eşik → GERIDE; fark ≥ eşik ama alt ≤ 0 → BELIRSIZ; sonlu olmayan fark → OLCULEMEDI."""
    if not np.isfinite(fark):
        return "OLCULEMEDI"
    if fark >= esik:
        return "DAHA_IYI" if alt > 0 else "BELIRSIZ"
    return "ESIT" if fark > -esik else "GERIDE"


def kripto_hukmu(fark: float, alt: float, esik: float = ESIK) -> str:
    """KURAL-AK (A3 − A12, D'de): KATKI_VAR (≥ eşik, alt > 0) · KATKI_YOK (|fark| < eşik) · ZARAR (≤ −eşik) · BELIRSIZ."""
    h = agac2_hukmu(fark, alt, esik)
    return {"DAHA_IYI": "KATKI_VAR", "ESIT": "KATKI_YOK", "GERIDE": "ZARAR"}.get(h, h)


def model_fabrikasi(ad: str) -> Any:
    from sklearn.ensemble import HistGradientBoostingClassifier

    if ad == "hgb_tur118":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=True,
                                              validation_fraction=0.1, random_state=0)
    if ad == "hgb_ag2":
        return HistGradientBoostingClassifier(max_iter=1000, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=50,
                                              l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                              n_iter_no_change=20, random_state=0)
    raise ValueError(f"bilinmeyen model: {ad}")


# kol → (veri grupları, özellikler, model)
KOLLAR: dict[str, tuple[tuple[str, ...], tuple[str, ...], str]] = {
    "A0_118": (("hisse30",), tuple(OZGUN15), "hgb_tur118"),
    "A0": (("hisse30",), tuple(OZGUN15), "hgb_ag2"),
    "A1": (("hisse30",), tuple(OZGUN15 + YENI_OZELLIKLER), "hgb_ag2"),
    "A2": (("hisse30", "hisse"), tuple(OZGUN15), "hgb_ag2"),
    "A12": (("hisse30", "hisse"), tuple(OZGUN15 + YENI_OZELLIKLER), "hgb_ag2"),
    "A3": (("hisse30", "hisse", "kripto"), tuple(OZGUN15 + YENI_OZELLIKLER + ["kripto"]), "hgb_ag2"),
}
CIFTLER: tuple[str, ...] = ("A12-A0_118", "A3-A12", "A0-A0_118", "A1-A0", "A2-A0", "A12-A2", "A12-A1", "A12-A0")


def egitim_satirlari(grup: str, n_hedef: int | None, kes: str, son: str, tohum: int) -> pd.DataFrame:
    """Grubun eğitim dönemi satırları; n_hedef verilirse her satır aynı olasılıkla seçilir (≈ n_hedef satır)."""
    dosyalar = grup_dosyalari(grup)
    oran = 1.0
    if n_hedef is not None:
        toplam = 0
        for p in dosyalar:
            tr, _ = gun_maskeleri(pd.read_parquet(p, columns=["y"]).index, kes, son)
            toplam += int(tr.sum())
        oran = min(1.0, n_hedef / max(toplam, 1))
    parca = []
    for i, p in enumerate(dosyalar):
        d = pd.read_parquet(p)
        tr, _ = gun_maskeleri(d.index, kes, son)
        d = d[tr]
        if oran < 1.0:
            m = np.random.default_rng([tohum, i]).random(len(d)) < oran
            d = d[m]
        if len(d):
            d["sym_no"] = np.float32(i)
            parca.append(d)
    return pd.concat(parca) if parca else pd.DataFrame()


def egitim_matrisi(parcalar: list[pd.DataFrame], ozl: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Grupları zaman sırasıyla (eşitlikte grup ve satır sırası korunur) TEK float64 matrise yazar — ara DataFrame
    birleştirmesi ve ikinci sıralama kopyası YOK (HistGradientBoosting float64'ü kopyalamadan kullanır)."""
    ts = np.concatenate([p.index.to_numpy() for p in parcalar])
    sira = np.argsort(ts, kind="stable")
    konum = np.empty(len(ts), dtype=np.int64)
    konum[sira] = np.arange(len(ts))
    X = np.empty((len(ts), len(ozl)), dtype=np.float64)
    y = np.empty(len(ts), dtype=np.float64)
    a = 0
    for p in parcalar:
        b = a + len(p)
        X[konum[a:b]] = p[ozl].to_numpy(np.float32)
        y[konum[a:b]] = p["y"].to_numpy(np.float64)
        a = b
    return X, y


def egit_ve_olc(kollar: Iterable[str] | None = None) -> dict[str, Any]:
    from research.tur120_peta import auc_sirali, eslestirilmis_onyukleme

    t0 = time.time()
    z = np.load(OUT / "testler" / "indis30.npz", allow_pickle=False)
    kes, son = str(z["kes"]), str(z["son"])
    p30 = panel30()
    testler: dict[str, pd.DataFrame] = {"D": p30.iloc[z["D"]], "C": p30.iloc[z["C"]]}
    for ad in ("E", "K"):
        if (OUT / "testler" / f"{ad}.parquet").exists():
            testler[ad] = pd.read_parquet(OUT / "testler" / f"{ad}.parquet")
    secili = list(kollar) if kollar else list(KOLLAR)
    havuz: dict[str, pd.DataFrame] = {"hisse30": p30.iloc[z["tr"]]}
    del p30
    if any("hisse" in KOLLAR[k][0] for k in secili):
        havuz["hisse"] = egitim_satirlari("hisse", N_DIGER, kes, son, TOHUM_ORNEK)
    if any("kripto" in KOLLAR[k][0] for k in secili):
        havuz["kripto"] = egitim_satirlari("kripto", N_KRIPTO, kes, son, TOHUM_ORNEK + 1)
    (OUT / "olasilik").mkdir(parents=True, exist_ok=True)
    sonuc: dict[str, Any] = {"kes": kes, "son": son, "kollar": {}, "havuz": {k: int(len(v)) for k, v in havuz.items()}}
    olas: dict[str, dict[str, np.ndarray]] = {}
    for kol in secili:
        gruplar, ozl, model_ad = KOLLAR[kol]
        X, y = egitim_matrisi([havuz[g] for g in gruplar], list(ozl))
        ts = time.time()
        m = model_fabrikasi(model_ad).fit(X, y)
        r: dict[str, Any] = {"egitim": int(len(y)), "taban_egitim": float(y.mean()), "ozellik": len(ozl),
                             "model": model_ad, "n_iter": int(m.n_iter_), "egitim_sn": round(time.time() - ts, 1)}
        olas[kol] = {}
        for ad, td in testler.items():
            p = m.predict_proba(td[list(ozl)].to_numpy(np.float32))[:, 1]
            yt = td["y"].to_numpy(float)
            np.save(OUT / "olasilik" / f"{kol}_{ad}.npy", p.astype(np.float32))
            olas[kol][ad] = p
            bs0 = float(np.mean((yt - y.mean()) ** 2))
            bs = float(np.mean((yt - p) ** 2))
            r[ad] = {"auc": auc_sirali(yt, p), "brier": bs, "bss": 1.0 - bs / bs0, "n": int(len(yt))}
        sonuc["kollar"][kol] = r
        print(f"{kol:7s} egitim {r['egitim']:>10,} iter {r['n_iter']:4d} {r['egitim_sn']:7.1f} sn | "
              + " ".join(f"{ad} {r[ad]['auc']:.4f}" for ad in testler), flush=True)
        del X, y, m
    for ad, td in testler.items():
        yt = td["y"].to_numpy(float)
        sonuc[f"ciftler_{ad}"] = {}
        for cift in CIFTLER:
            a, bb = cift.split("-", 1)
            if a in olas and bb in olas:
                sonuc[f"ciftler_{ad}"][cift] = eslestirilmis_onyukleme(yt, olas[a][ad], olas[bb][ad], TEKRAR, 0)
    cd = sonuc.get("ciftler_D", {})
    if "A12-A0_118" in cd:
        sonuc["kural_a2"] = {**cd["A12-A0_118"], "hukum": agac2_hukmu(cd["A12-A0_118"]["fark"], cd["A12-A0_118"]["alt"])}
    if "A3-A12" in cd:
        sonuc["kural_ak"] = {**cd["A3-A12"], "hukum": kripto_hukmu(cd["A3-A12"]["fark"], cd["A3-A12"]["alt"])}
    sonuc["sure_sn"] = round(time.time() - t0, 1)
    (OUT / "agac2.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    return sonuc


GRUPLAR: dict[str, tuple[str, ...]] = {
    "G1_gun_ici": ("rv_dun", "rv5g", "gece", "rv_bugun", "rv12_dun_oran"),
    "G2_piyasa": ("vix_dun", "vix_vade", "iv_dun", "iv_hv"),
    "G3_olay": ("kazanc_gun", "fomc_dk"),
}


def ablasyon() -> dict[str, Any]:
    """BİLGİ (sonradan; A1 − A0 görüldükten SONRA eklendi, hükmü değiştirmez): 30 hissede, hgb_ag2 ile, her yeni bilgi
    grubunun tek başına (A0 + grup) ve çıkarılınca (A1 − grup) D/C AUC'si."""
    from research.tur120_peta import auc_sirali, eslestirilmis_onyukleme

    z = np.load(OUT / "testler" / "indis30.npz", allow_pickle=False)
    p30 = panel30()
    tr, D, C = p30.iloc[z["tr"]], p30.iloc[z["D"]], p30.iloc[z["C"]]
    a0 = np.load(OUT / "olasilik" / "A0_D.npy").astype(float)
    kumeler = {f"A0+{g}": OZGUN15 + list(o) for g, o in GRUPLAR.items()}
    kumeler.update({f"A1-{g}": OZGUN15 + [c for c in YENI_OZELLIKLER if c not in o] for g, o in GRUPLAR.items()})
    sonuc: dict[str, Any] = {}
    for ad, ozl in kumeler.items():
        X, y = egitim_matrisi([tr], ozl)
        m = model_fabrikasi("hgb_ag2").fit(X, y)
        pd_ = m.predict_proba(D[ozl].to_numpy(np.float32))[:, 1]
        pc = m.predict_proba(C[ozl].to_numpy(np.float32))[:, 1]
        yd = D["y"].to_numpy(float)
        sonuc[ad] = {"D": auc_sirali(yd, pd_), "C": auc_sirali(C["y"].to_numpy(float), pc), "n_iter": int(m.n_iter_),
                     "fark_A0_D": eslestirilmis_onyukleme(yd, pd_, a0, TEKRAR, 0)}
        print(ad, round(sonuc[ad]["D"], 4), round(sonuc[ad]["C"], 4), flush=True)
    (OUT / "ablasyon.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    return sonuc


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--asama", choices=["kazanc", "panel", "testler", "egit", "ablasyon"], required=True)
    ap.add_argument("--isci", type=int, default=6)
    ap.add_argument("--gruplar", default="hisse30,hisse,kripto")
    ap.add_argument("--kollar", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    r: Any
    if a.asama == "kazanc":
        S = semboller()
        r = kazanc_onbellegi(S["hisse30"] + S["hisse"])
    elif a.asama == "panel":
        r = panel_kur(a.isci, [g for g in a.gruplar.split(",") if g])
    elif a.asama == "testler":
        r = testleri_kur()
    elif a.asama == "ablasyon":
        r = ablasyon()
    else:
        r = egit_ve_olc([k for k in a.kollar.split(",") if k] or None)
    print(json.dumps(r, ensure_ascii=False, default=str)[:4000], flush=True)


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
