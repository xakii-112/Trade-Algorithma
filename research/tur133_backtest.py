"""Tur-133 — 27B'NİN (TERA tohumlu, TD19 2. epok) BACKTEST'İ: model Colab A100'de iki yıllık örneklem-dışı dönemin
BÜTÜN karar anlarında çalıştırılır, olasılıkları işlem kararına çevrilir, getiri/risk ölçülür.

Soru (kullanıcı, 2026-12-04, /goal): "projedeki 27B'lik AI'a backtest yapar mısın, AI'ı Colab'ta çalıştırabilirsin".

NE TAHMİN EDİYOR (kararın birimi): 27B'nin hedefi YÖN değil OYNAKLIK (Tur-118 HESAP-2: yön 1 sa AUC 0,498 — tahmin
edilemiyor; "oynaklık artar" 0,784). Girdi: 30 sembolün 5 dk barlarından 26 nedensel bilgi (`tur120_p18.OZL26`); karar
anı her 30 dk (bar 12, 18, …, 60 = 10:30 … 14:30 ET); hedef y = 1{gelecek 1 saatin gerçekleşen oynaklığı > geçmiş 1
saatinki} (aynı gün). Model = TD19e2 (P19: damıtılmış 27B, 26 bilgi + Ağaç-2 öğretmeni, tohum 43, A100, 2 epok; D'de AUC
0,8098 — en iyi sinir ağı). Kayıt Google Drive'da (`nihai_p19/kayit/td19/kayit_000001620`); `tera_tohum` tabanı GPU
modeline bağlı (BULGU-120-4) → çıkarım YALNIZ A100'de ve P19'un KENDİ kod paketiyle (`nihai_colab_paket_p19.zip`;
`neural.py` sonradan değişti). Bu yüzden bir yön stratejisi değil, oynaklık tahmininin İŞLEME ÇEVRİLMİŞ hâli sınanır.

AŞAMALAR
  veri     (yerel CPU) Ağaç-2 panelinden test döneminin TÜM satırları (gün > 2024-10-09, < 2026-10-06; 30 sembol;
           `testler.json` test_havuzu_30 = 132.340) → 26 bilgi (`ogrenci_girdisi`), y, ve 5 dk barlardan ileri
           getiri/oynaklık. Denetimler: y ve rv12 barlardan yeniden hesaplanınca panelle AYNI; D'nin 20.000 satırı
           kümenin alt kümesi ve 26 sütunu `oynaklik_test20k_d26.npz` ile bit-denk. Çıktı `~/nihai_hist/tur133/bt_kume.npz`.
  tahmin   (Colab A100) kayıttan model (kimlikten; taban parmak izi uyuşmazsa DURUR), önce D'nin ilk 1.024 satırında
           P19'un kayıtlı olasılıklarıyla denetim (en büyük fark > 1e-3 → DURUR), sonra kümenin tamamı 8.192'lik
           parçalarla (her parça Drive'a; makine koparsa kalan parçadan sürer). fp32 (`tur117_colab.tahmin`).
  backtest (yerel CPU) aşağıdaki ön-kayıt.

EK ÖN-KAYIT — Tur-133 (2026-12-04, yerel; 27B'nin bu kümedeki HİÇBİR tahmini görülmeden yazıldı. Görülenler: P19'un D
sonuçları (AUC 0,8098), test havuzu boyutu, kalibratör (a 0,9095, b −0,1215; doğrulama diliminden)):
  Sinyaller (her biri "gelecek 1 saatte oynaklık artar" olasılığı):
    AI    = TD19e2, kaydın kendi Platt kalibratörüyle (eğitim sırasında doğrulama diliminde öğrenildi).
    LR    = lojistik regresyon, AYNI 26 bilgi ve AYNI eğitim satırları (`tur120_peta.kiyas`taki cetvelle aynı kurulum).
    SEZON = eğitim satırlarında saat-dilimine (bar_no) göre taban oran — model yok; "günün saati" kuralı.
  Strateji R — RİSK FİLTRESİ (hisseyle yapılabilir): 30 sembolde gün içi uzun pozisyon, her karar 1 saat tutulur; iki
    kaydırmalı kol (A: bar 12/24/36/48/60, B: 18/30/42/54), her kol sermayenin yarısı; günlük getiri = o gün verisi olan
    sembollerin kol getirilerinin ortalaması. B0 = her saat uzun (w = 1). F_x = sinyal p ≥ 0,5 iken o saat NAKİT
    (w = 0), değilse uzun. Maliyet: birim ciro başına 2 bp (tek yön; giriş, değişim, kapanış); duyarlılık 0 / 5 bp.
    Getiri = basit getiri exp(ileri) − 1 (karar barının kapanışından 12 bar sonrasının kapanışına).
  Strateji H — OYNAKLIK HEDEFLEME (hisseyle yapılabilir): w = min(2, k / σ̂), σ̂ = gelecek saatin oynaklık tahmini.
    H_RV: σ̂ = rv12 (klasik: son saatin oynaklığı). H_x (x = AI, LR, SEZON): log σ̂ = log rv12 + α + β·logit(p_x), α, β
    log(rv_ileri / rv12) üzerine EKK ile EŞLEME diliminde (test döneminin ilk 3 ayı, gün ≤ 2025-01-09) kurulur; k = eşleme
    dilimindeki σ̂ medyanı. Ölçüm YALNIZ değerlendirme diliminde (gün > 2025-01-09). Kollar ve maliyet R ile aynı.
    Bilgi: QLIKE kaybı (σ̂² ↔ rv_ileri²).
  Strateji V — SENTETİK OYNAKLIK İŞLEMİ (GERÇEK ARAÇ DEĞİL; maliyetsiz üst sınır): satır başına s·log(rv_ileri / rv12),
    s = +1 (oynaklık al) p ≥ 0,5 iken, değilse −1 (sat). V_KISA = hep −1. "Kullanım hakkı fiyatı = son saatin oynaklığı"
    varsayımı piyasada yoktur (gerçek opsiyon fiyatında risk primi ve gün içi mevsimsellik vardır) → yalnız tahmin
    becerisinin para birimine benzer ölçüsü.
  Ölçütler: yıllık getiri, yıllık oynaklık, Sharpe (√252), en büyük düşüş, toplam getiri, maruziyet, ciro. Aralıklar: gün
    bloklu önyükleme (günler iadeli yeniden örneklenir, 2.000 tekrar, tohum 0), %95.
  KURALLAR (aralığın alt ucu > 0 → DAHA_IYI · üst ucu < 0 → GERIDE · değilse FARK_YOK):
    KURAL-R1  Sharpe_net(F_AI) − Sharpe_net(B0)            ("AI filtresi getiri/riski iyileştiriyor mu")
    KURAL-R2  Sharpe_net(F_AI) − Sharpe_net(F_LR)          ("27B basit modelden iyi mi")
    KURAL-R3  F_AI'nin günlük oynaklığı, AI bayraklarının HER GÜN İÇİNDE karıştırıldığı 1.000 plasebonun (aynı günlük
              maruziyet) dağılımında: < %5 → RISK_AZALTIYOR · > %95 → RISK_ARTIRIYOR · değilse ETKISIZ.
    KURAL-H1  Sharpe_net(H_AI) − Sharpe_net(H_RV)          ("AI ile oynaklık hedefleme klasikten iyi mi")
    KURAL-H2  Sharpe_net(H_AI) − Sharpe_net(H_LR)
    KURAL-V1  günlük ort. (V_AI − V_LR)
    KURAL-V2  günlük ort. (V_AI − V_KISA)
  Bilgi (kapısız): eşik duyarlılığı (0,3 / 0,4 / 0,5 / 0,6), maliyet duyarlılığı, AUC (tüm küme, D, D hariç), F_SEZON,
    H_SEZON, V_SEZON, brüt/net, kol başına sonuçlar.
  BEKLENTİ (dürüst, önsel): R1 FARK_YOK (yön tahmin edilemiyor; ~490 günde Sharpe farkının SE'si ≈ 0,6); gün içi her
    saat al-sat maliyeti B0'ı net olarak eksiye iter. R3 belirsiz: hedef GÖRELİ (gelecek saat ↔ geçen saat) → "p düşük"
    çoğunlukla oynak bir saatin ARDINDAN gelir, mutlak risk düşmeyebilir. H1 FARK_YOK (QLIKE'ta AI daha iyi olabilir).
    V1 DAHA_IYI (D'de AUC farkı +0,022; 132 bin satır), V2 DAHA_IYI.
  SINIR: 30 sembol bugünün likit listesi (hayatta kalma yanlılığı); D (kümenin %15'i) P18/P19 kol seçiminde kullanıldı →
    AUC "D hariç" de yazılır; tek model, tek tohum; işlem barın kapanışında varsayılır (5 dk barda kayma maliyetin içinde).
  EK (2026-12-04 ~14:15, hiçbir backtest sonucu görülmeden): Colab A100 dört denemede atanamadı ("GPU arka ucu boşta
    değil"; iki kez sessizce T4 verildi, hemen bırakıldı). Ara ölçüm `d_alt`: P19'un Drive'da KAYITLI D tahmini (20.000
    satır, A100, md5 2a0d6cd4…) ile AYNI kurallar D satırlarında koşulur. D satırları test döneminin TAMAMINA yayılmış
    rastgele örnektir (günde ~40) → R ve H kolları SEYREKTİR (saatlerin ~%15'i; her satır çoğunlukla ayrı bir 1 saatlik
    işlem, ciro yüksek). Hüküm tam kümede okunur; tam küme alınamazsa D sonuçları "D alt kümesinde" diye, bu sınırla yazılır.
    Ön denetim (T4, 2026-12-04): Colab'ın yeni torch'u (2.14.1+cu130) T4'te tohum 42 tabanını 9,797999 ile birebir üretti
    (14 Kasım ile aynı) → çalışma zamanı sürümü tabanı değiştirmiyor.

EK ÖN-KAYIT — Tur-133b, 104,6 MİLYARLIK PETA (2026-12-04 ~15:40; kullanıcı "100B küsürlük AI'a da backtest yap" dedi; PETA'nın bu
kümedeki HİÇBİR backtest sonucu görülmeden yazıldı. Görülenler: P17'nin C sonuçları (AUC D17 0,7806 · TD17 0,7796 · LR 0,7624),
kalibratörler, Tur-133'ün 27B D sonuçları):
  PETA ağırlıkları hiçbir yerde kayıtlı DEĞİL (P17'nin iki Colab makinesi bırakılınca silindi; tohumlu-2 tabanı aygıttan bağımsız
  olsa da öğrenen kısım kayıp) → yeniden çalıştırılamaz. Ölçülen: P17'nin Drive'da KAYITLI taze C tahmini (20.000 satır, test
  döneminin tamamına yayılmış rastgele örnek; Colab T4, 2026-11-22). Kollar AYNI tarif (P17: 15 bilgi, 4 kat aktarım verisi,
  damıtma α 0,8, geniş yol, 1 epok, bs 256, tohum 42):
    AI  = D17 PETA (104.642.038.554 parametre), kendi Platt'ı a 0,9163861 · b −0,1269734 (md5 15bdea01…)
    AI2 = TD17 27B (aynı tarif), kendi Platt'ı a 0,9145710 · b −0,2139034 (md5 f0c4ece8…)
    LR  = aynı 15 bilgi + aynı eğitim satırları (P17 kıyasının cetveli; C'de 0,7624 tutmalı) · SEZON = saat başına taban oran.
  Stratejiler, maliyet, eşik, eşleme dilimi, önyükleme ve KURAL-R1/R2/R3/H1/H2/V1/V2 Tur-133 ile BİREBİR (AI = PETA). Ek:
    KURAL-P1 Sharpe_net(F_AI) − Sharpe_net(F_AI2) · KURAL-P2 Sharpe_net(H_AI) − Sharpe_net(H_AI2) · KURAL-P3 ort(V_AI − V_AI2)
    ("100B, aynı tarifli 27B'den işlemde iyi mi"); aynı dallar.
  BEKLENTİ (dürüst): P1/P2 FARK_YOK, P3 FARK_YOK ya da çok küçük (P17: D17 − TD17 AUC +0,0010); R1/R3/H1/V1/V2 27B'nin D
    sonucuyla aynı yönde (R3 ETKISIZ, V DAHA_IYI). SINIR: C, D gibi seyrek (saatlerin ~%15'i); tek tohum; T4 tabanı.

Kullanım:
  python -m research.tur133_backtest --asama veri
  python -m research.tur133_backtest --asama tahmin --kayit <Drive>/nihai_p19/kayit/td19/kayit_000001620 \
      --veri <oynaklik_p18_26.npz> --bt <bt_kume.npz> --d-test <oynaklik_test20k_d26.npz> --d-ref <p_ek_epok02.npy> \
      --cikti <Drive>/nihai_t133            (Colab A100; P19 paketi + bu dosya)
  python -m research.tur133_backtest --asama backtest --tahmin-dizini ~/nihai_hist/tur133
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

HIST = Path.home() / "nihai_hist"
OUT = HIST / "tur133"
REPO = Path(__file__).resolve().parents[1]
KARNE = REPO / "data" / "tur133_backtest_karne.json"
P18_DIZIN = HIST / "tur120" / "p18"

KARAR_BARLARI: tuple[int, ...] = (12, 18, 24, 30, 36, 42, 48, 54, 60)
KOL_A: tuple[int, ...] = (12, 24, 36, 48, 60)
KOL_B: tuple[int, ...] = (18, 30, 42, 54)
UFUK = 12
ESIK_P = 0.5
MALIYET_BP = 2.0
DOLULUK_ESIK = 0.9           # Tur-134 (K12): zincir doluluğu bunun altındaysa net-cirolu kurallar hüküm vermez
MALIYET_DUYARLILIK: tuple[float, ...] = (0.0, 2.0, 5.0)
ESIK_DUYARLILIK: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6)
W_MAX = 2.0
ESLEME_SON = "2025-01-09"
TEKRAR = 2000
PLASEBO = 1000
TOHUM = 0
GUN_YIL = 252
BLOK = 8192                  # tahmin parçası = 16 × TAHMIN_BS (512): devam eden koşunun parti bileşimi aynı kalır
D_DENETIM_SATIR = 1024
D_DENETIM_TOL = 1e-3
TEST_HAVUZU_30 = 132_340
RV_GORELI_TOL = 1e-6         # panelin float32 saklamasının payı (float32 göreli yuvarlaması ≈6e-8)
SINYALLER: tuple[str, ...] = ("AI", "LR", "SEZON")


# --------------------------------------------------------------------------- yardımcılar (saf, test edilir)
def logit(p: np.ndarray) -> np.ndarray:
    # Tur-134 (BULGU-134-M25): kırpma [1e-6] idi, `tur117_colab._logit` [1e-12] — "aynı formül" iddiası p = 1e-9'da 535×
    # farklı olasılık veriyordu. Tek kaynakla aynı eşik.
    q = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return np.log(q / (1 - q))


def platt(p: np.ndarray, a: float, b: float) -> np.ndarray:
    """`tur117_colab.platt_uygula` ile aynı formül: σ(a·logit(p) + b)."""
    return 1.0 / (1.0 + np.exp(-(float(a) * logit(p) + float(b))))


def parca_plani(n: int, blok: int = BLOK) -> list[tuple[int, int]]:
    """[s, e) parçaları; her başlangıç `blok`un katı → koşu kesilip sürse de parti bileşimi değişmez."""
    if n < 0 or blok <= 0:
        raise ValueError(f"n ≥ 0, blok > 0 olmalı — {n!r}, {blok!r}")
    return [(s, min(s + blok, n)) for s in range(0, n, blok)]


def d_denetimi(p: np.ndarray, ref: np.ndarray, tol: float = D_DENETIM_TOL) -> dict[str, Any]:
    """Kayıttan yeniden kurulan modelin D tahmini P19'un kayıtlı tahminiyle aynı mı (yanlış taban / yanlış kod / yanlış
    kayıt sessizce anlamsız olasılık üretir; Tur-119 BULGU-119-6)."""
    p, ref = np.asarray(p, dtype=float), np.asarray(ref, dtype=float)
    if p.shape != ref.shape or not len(p):
        return {"gecti": False, "neden": f"şekil {p.shape} ↔ {ref.shape}"}
    fark = float(np.max(np.abs(p - ref)))
    return {"gecti": bool(np.isfinite(fark) and fark <= tol), "en_buyuk_fark": fark, "n": int(len(p)), "tol": tol}


def hukum(alt: float, ust: float) -> str:
    if not (math.isfinite(alt) and math.isfinite(ust)):
        return "OLCULEMEDI"
    if alt > 0:
        return "DAHA_IYI"
    if ust < 0:
        return "GERIDE"
    return "FARK_YOK"


def plasebo_hukmu(deger: float, dagilim: np.ndarray) -> dict[str, Any]:
    """Tur-134 (BULGU-134-K14, Gemini 7. denetim): `np.mean(d < deger)` bağda (eşitlik) 0 veriyor ve sonluluk
    denetlenmiyordu → hiçbir saati filtrelemeyen (B0 ile özdeş) strateji, hep-nakit strateji ve `deger = NaN` girdinin
    HEPSİ yüzdelik 0,0 ile sahte "RISK_AZALTIYOR" alıyordu. Yüzdelik ORTA-SIRA (bağlar yarı sayılır) ve yalnız sonlu
    plasebo çekimlerinden; değer ya da plasebo ölçülemiyorsa hüküm OLCULEMEDI."""
    d_ham = np.asarray(dagilim, dtype=float)
    d = d_ham[np.isfinite(d_ham)]
    if not math.isfinite(float(deger)) or len(d) == 0:
        return {"deger": float(deger), "yuzdelik": None, "plasebo_ort": float(d.mean()) if len(d) else None,
                "plasebo_p05": None, "plasebo_p95": None, "n_gecerli": int(len(d)), "hukum": "OLCULEMEDI"}
    yuzde = 0.5 * (float(np.mean(d < deger)) + float(np.mean(d <= deger)))
    h = "RISK_AZALTIYOR" if yuzde < 0.05 else ("RISK_ARTIRIYOR" if yuzde > 0.95 else "ETKISIZ")
    return {"deger": float(deger), "yuzdelik": yuzde, "plasebo_ort": float(d.mean()),
            "plasebo_p05": float(np.quantile(d, 0.05)), "plasebo_p95": float(np.quantile(d, 0.95)), "hukum": h}


def _sifir_varyans(s: np.ndarray | float, m: np.ndarray | float) -> np.ndarray | bool:
    """Standart sapma, ortalamanın büyüklüğüne göre makine-hassasiyeti mertebesindeyse SIFIR sayılır."""
    return np.asarray(s) <= 1e-12 * np.maximum(np.abs(np.asarray(m)), 1e-300)


def sharpe(r: np.ndarray) -> float:
    """Tur-134 (BULGU-134-Y28, Gemini 7. denetim): `np.std(np.full(20, 0.01))` yuvarlamayla 1,78e-18 > 0 → Sharpe
    8,9e16 (sahte "DAHA_IYI"). Göreli sıfır-varyans → NaN (ölçülemedi)."""
    r = np.asarray(r, dtype=float)
    s = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    m = float(np.mean(r)) if len(r) else 0.0
    return float(m / s * math.sqrt(GUN_YIL)) if s > 0 and not _sifir_varyans(s, m) else float("nan")


def en_buyuk_dusus(r: np.ndarray) -> float:
    """Basit günlük getirilerden servet eğrisinin en büyük tepe-dip düşüşü (negatif sayı)."""
    w = np.cumprod(1.0 + np.asarray(r, dtype=float))
    if len(w) and float(np.min(w)) <= 0.0:
        return -1.0      # Tur-134 (BULGU-134-M27): iflas sonrası negatif servet çarpımı işareti çeviriyordu (−1,5 ↔ −%100)
    tepe = np.maximum.accumulate(np.concatenate([[1.0], w]))[1:]
    return float(np.min(w / tepe - 1.0)) if len(w) else 0.0


def olcutler(r: np.ndarray) -> dict[str, float]:
    r = np.asarray(r, dtype=float)
    return {"yillik_getiri": float(np.mean(r) * GUN_YIL), "yillik_oynaklik": float(np.std(r, ddof=1) * math.sqrt(GUN_YIL)),
            "sharpe": sharpe(r), "en_buyuk_dusus": en_buyuk_dusus(r), "toplam_getiri": float(np.prod(1.0 + r) - 1.0),
            "gun": int(len(r))}


def onyukleme_fark(a: np.ndarray, b: np.ndarray, istatistik: str, tekrar: int = TEKRAR,
                   tohum: int = TOHUM) -> dict[str, Any]:
    """Gün bloklu (her gün bir blok) eşleştirilmiş önyükleme: aynı yeniden örneklenmiş günlerde iki seri.
    istatistik: 'sharpe' (yıllık Sharpe farkı) ya da 'ortalama' (günlük ortalama farkı)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or len(a) < 2:
        raise ValueError("seriler aynı uzunlukta ve ≥ 2 gün olmalı")
    rng = np.random.default_rng(tohum)
    farklar = np.empty(tekrar)
    for i0 in range(0, tekrar, 250):
        ix = rng.integers(0, len(a), size=(min(250, tekrar - i0), len(a)))
        A, B = a[ix], b[ix]
        if istatistik == "sharpe":
            with np.errstate(divide="ignore", invalid="ignore"):
                sa, sb, ma, mb = A.std(1, ddof=1), B.std(1, ddof=1), A.mean(1), B.mean(1)
                fa = np.where(_sifir_varyans(sa, ma), np.nan, ma / sa * math.sqrt(GUN_YIL))
                fb = np.where(_sifir_varyans(sb, mb), np.nan, mb / sb * math.sqrt(GUN_YIL))
            farklar[i0:i0 + len(ix)] = fa - fb
        elif istatistik == "ortalama":
            farklar[i0:i0 + len(ix)] = A.mean(1) - B.mean(1)
        else:
            raise ValueError(f"istatistik {istatistik!r}")
    nokta = (sharpe(a) - sharpe(b)) if istatistik == "sharpe" else float(a.mean() - b.mean())
    # Tur-134 (BULGU-134-Y28): `nanquantile` sıfır-varyanslı (tanımsız Sharpe) çekimleri SESSİZCE atıyordu → seyrek
    # seride çekimlerin %36'sı düşüp hayatta-kalma yanlılığıyla sahte "DAHA_IYI". Tanımsız çekim payı %1'i aşarsa
    # aralık kurulmaz (OLCULEMEDI); pay raporlanır.
    nan_pay = float(np.mean(~np.isfinite(farklar)))
    if nan_pay > 0.01 or not math.isfinite(float(nokta)):
        return {"fark": float(nokta), "alt": float("nan"), "ust": float("nan"), "se": float("nan"),
                "nan_pay": round(nan_pay, 4), "hukum": "OLCULEMEDI"}
    alt, ust = (float(x) for x in np.nanquantile(farklar, [0.025, 0.975]))
    return {"fark": float(nokta), "alt": alt, "ust": ust, "se": float(np.nanstd(farklar, ddof=1)),
            "nan_pay": round(nan_pay, 4), "hukum": hukum(alt, ust)}


# --------------------------------------------------------------------------- strateji motoru (saf, test edilir)
def izgara(gun: np.ndarray, sym: np.ndarray, bar: np.ndarray) -> dict[str, Any]:
    """Satırları (gün, sembol, kol, kol içi sıra) ızgarasına yerleştirme planı. Kod dizileri 0..n−1."""
    gun_u, gi = np.unique(gun, return_inverse=True)
    sym_u, si = np.unique(sym, return_inverse=True)
    kol = np.full(len(bar), -1)
    sira = np.full(len(bar), -1)
    for k, barlar in enumerate((KOL_A, KOL_B)):
        for j, b in enumerate(barlar):
            m = bar == b
            kol[m], sira[m] = k, j
    if (kol < 0).any():
        raise ValueError(f"karar barı dışında satır var: {sorted(set(bar[kol < 0].tolist()))[:5]}")
    # Tur-134 (BULGU-134-M27): aynı (gün, sembol, bar) iki satır `gunluk_getiri`de SESSİZCE üzerine yazılıyordu.
    anahtar = (gi.astype(np.int64) * len(sym_u) + si) * 64 + bar.astype(np.int64)
    if len(np.unique(anahtar)) != len(anahtar):
        raise ValueError("ızgarada yinelenen (gün, sembol, bar) satırı var")
    aktif = np.zeros((len(gun_u), len(sym_u)), dtype=bool)
    aktif[gi, si] = True
    return {"gi": gi, "si": si, "kol": kol, "sira": sira, "n_gun": len(gun_u), "n_sym": len(sym_u), "gunler": gun_u,
            "aktif_sayi": aktif.sum(1)}


def gunluk_getiri(iz: dict[str, Any], R: np.ndarray, w: np.ndarray, maliyet_bp: float) -> dict[str, np.ndarray]:
    """İki kaydırmalı kolun günlük portföy getirisi. Her (gün, sembol, kol) bir zincir: art arda 1'er saatlik tutuşlar;
    satırı olmayan saat w = 0 (nakit). Ciro = |w₁| + Σ|wₖ − wₖ₋₁| + |w_son| (gün içi açılır, gün sonu kapanır).
    Günlük getiri = (Σ sembol (kol A + kol B)) / (2 · o gün verisi olan sembol sayısı)."""
    net = np.zeros(iz["n_gun"])
    brut = np.zeros(iz["n_gun"])
    ciro_top = np.zeros(iz["n_gun"])
    maruz = np.zeros(iz["n_gun"])
    for k, barlar in enumerate((KOL_A, KOL_B)):
        m = iz["kol"] == k
        W = np.zeros((iz["n_gun"], iz["n_sym"], len(barlar)))
        G = np.zeros_like(W)
        W[iz["gi"][m], iz["si"][m], iz["sira"][m]] = w[m]
        G[iz["gi"][m], iz["si"][m], iz["sira"][m]] = R[m]
        b = (W * G).sum(2)
        ciro = np.abs(W[:, :, 0]) + np.abs(np.diff(W, axis=2)).sum(2) + np.abs(W[:, :, -1])
        brut += b.sum(1)
        net += (b - maliyet_bp * 1e-4 * ciro).sum(1)
        ciro_top += ciro.sum(1)
        maruz += W.sum((1, 2)) / len(barlar)
    bolen = 2.0 * np.maximum(iz["aktif_sayi"], 1)
    return {"net": net / bolen, "brut": brut / bolen, "ciro": ciro_top / bolen, "maruziyet": maruz / bolen}


def zincir_dolulugu(iz: dict[str, Any]) -> float:
    """Satırı olan (gün, sembol, kol) zincirlerinde doldurulmuş saat payı. Tam kümede ≈1; %15'lik rastgele alt kümede
    ≈0,15–0,3. Tur-134 (BULGU-134-K12): `gunluk_getiri` eksik saati nakit sayıp HER kopuk saate aç-kapa cirosu yazar;
    seyrek kümede B0 yapay aç-kapa yaptığından herhangi bir eleme (rastgele nakit dahil) ciroyu DÜŞÜRÜP net Sharpe
    farkının işaretini tersine çeviriyordu (tam küme R1_NET FARK_YOK −0,14 ↔ D alt kümesi DAHA_IYI +0,57)."""
    zincir = (iz["gi"].astype(np.int64) * iz["n_sym"] + iz["si"]) * 2 + iz["kol"]
    _, ters, say = np.unique(zincir, return_inverse=True, return_counts=True)
    uz = np.where(np.unique(zincir) % 2 == 0, len(KOL_A), len(KOL_B))
    return float(say.sum() / uz.sum()) if len(uz) else 0.0


def gun_ici_karistir(gi: np.ndarray, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """x'i HER GÜNÜN İÇİNDE karıştırır (günlük toplam/maruziyet korunur) — plasebo."""
    sira = np.lexsort((rng.random(len(gi)), gi))          # gün içinde rastgele sıra
    hedef = np.argsort(gi, kind="stable")                 # aynı günün konumları (gün sırasıyla)
    out = np.empty_like(x)
    out[hedef] = x[sira]
    return out


def eslem_kur(L: np.ndarray, hedef: np.ndarray) -> tuple[float, float]:
    """EKK: hedef = α + β·L."""
    if len(L) < 2:
        raise ValueError("eşleme dilimi boş/tek satır — α, β kurulamaz")     # Tur-134 (M27): (0, 0) dönüyordu
    A = np.column_stack([np.ones(len(L)), L])
    (a, b), *_ = np.linalg.lstsq(A, hedef, rcond=None)
    return float(a), float(b)


def hedef_agirlik(sigma: np.ndarray, k: float, w_max: float = W_MAX) -> np.ndarray:
    if not (math.isfinite(float(k)) and k > 0):
        raise ValueError(f"hedef ölçeği k sonlu-pozitif olmalı — {k!r}")    # Tur-134 (M27): NaN → tüm ağırlıklar NaN
    s = np.asarray(sigma, dtype=float)
    w = np.zeros_like(s)
    ok = np.isfinite(s) & (s > 0)
    w[ok] = np.minimum(w_max, k / s[ok])
    return w


def qlike(sigma: np.ndarray, rv: np.ndarray) -> float:
    ok = np.isfinite(sigma) & (sigma > 0) & np.isfinite(rv) & (rv > 0)
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        o = (rv[ok] / sigma[ok]) ** 2
    o = o[np.isfinite(o) & (o > 0)]          # Tur-134 (M27): 1e200/1e-200 alt-taşmada log(0) → inf
    return float(np.mean(o - np.log(o) - 1.0)) if len(o) else float("nan")


def vol_pnl(p: np.ndarray, log_oran: np.ndarray, esik: float = ESIK_P) -> np.ndarray:
    return np.where(np.asarray(p) >= esik, 1.0, -1.0) * log_oran


def gunluk_ortalama(gi: np.ndarray, x: np.ndarray, n_gun: int) -> np.ndarray:
    top = np.bincount(gi, weights=x, minlength=n_gun)
    say = np.bincount(gi, minlength=n_gun)
    return np.where(say > 0, top / np.maximum(say, 1), 0.0)


# --------------------------------------------------------------------------- veri (yerel)
def ileri_nicelikler(b: Any) -> Any:
    """5 dk barlardan karar anındaki geçmiş/gelecek nicelikler — `tur118_hesap.ozellik_hedef` ile AYNI formüller."""
    import pandas as pd

    c = b.c
    lr = np.log(c).diff()
    gun = b["gun"]
    ayni_gun = gun.shift(-UFUK) == gun
    out = pd.DataFrame(index=b.index)
    out["ileri"] = np.log(c.shift(-UFUK) / c).where(ayni_gun)
    out["rv12"] = np.sqrt((lr ** 2).rolling(UFUK).sum())
    out["rv_ileri"] = np.sqrt((lr.shift(-1) ** 2).rolling(UFUK).sum().shift(-(UFUK - 1))).where(ayni_gun)
    out["gun"] = gun
    return out


def veri_kur(cikti: Path = OUT) -> dict[str, Any]:
    import pandas as pd

    from research import tur118_hesap as H
    from research import tur120_agac2 as M
    from research import tur120_p18 as P18

    t0 = time.time()
    cikti.mkdir(parents=True, exist_ok=True)
    p30 = M.panel30()
    z = np.load(M.OUT / "testler" / "indis30.npz", allow_pickle=False)
    kes, son = str(z["kes"]), str(z["son"])
    _, te = M.gun_maskeleri(p30.index, kes, son)
    pos = np.flatnonzero(te)
    if len(pos) != TEST_HAVUZU_30:
        raise SystemExit(f"test havuzu {len(pos)} satır ↔ beklenen {TEST_HAVUZU_30}")
    T = p30.iloc[pos]
    X26 = P18.ogrenci_girdisi(T)
    y = T["y"].to_numpy(float)
    d_ix = z["D"]
    d_bt = np.searchsorted(pos, d_ix)
    if not np.array_equal(pos[np.clip(d_bt, 0, len(pos) - 1)], d_ix):
        raise SystemExit("D satırları test havuzunun alt kümesi değil")
    d26 = np.load(P18_DIZIN / "oynaklik_test20k_d26.npz", allow_pickle=False)
    if not (np.array_equal(X26[d_bt], d26["X"]) and np.array_equal(y[d_bt], d26["y"].astype(float))):
        raise SystemExit("D'nin 26 sütunu/etiketi oynaklik_test20k_d26.npz ile bit-denk değil")
    syms = T["sym"].to_numpy()
    ileri = np.full(len(T), np.nan)
    rv12 = np.full(len(T), np.nan)
    rv_il = np.full(len(T), np.nan)
    gun = np.empty(len(T), dtype="datetime64[D]")
    for s in sorted(set(syms.tolist())):
        m = syms == s
        b = H.sembol_cercevesi(s, M.RTH_DIR)
        q = ileri_nicelikler(b).reindex(T.index[m])
        if q["rv12"].isna().any():
            raise SystemExit(f"{s}: panel satırının barı bulunamadı")
        ileri[m], rv12[m], rv_il[m] = q["ileri"].to_numpy(), q["rv12"].to_numpy(), q["rv_ileri"].to_numpy()
        gun[m] = pd.DatetimeIndex(q["gun"]).to_numpy().astype("datetime64[D]")
    if not np.isfinite(ileri).all() or not np.isfinite(rv_il).all():
        raise SystemExit("ileri getiri/oynaklık eksik satır (aynı gün koşulu panelle uyuşmuyor)")
    y_yeni = (rv_il > rv12).astype(float)
    rv_panel = T["rv12"].to_numpy(float)
    # panel parquet'te float32 yuvarlanmış saklanır (ölçüldü: en büyük mutlak fark 7,2e-9) → göreli tolerans
    goreli = np.abs(rv12 - rv_panel) / np.maximum(np.abs(rv_panel), 1e-12)
    denetim = {"y_esit": bool(np.array_equal(y_yeni, y)), "rv12_en_buyuk_fark": float(np.max(np.abs(rv12 - rv_panel))),
               "rv12_en_buyuk_goreli": float(np.max(goreli)), "d_bit_denk": True}
    if not denetim["y_esit"] or denetim["rv12_en_buyuk_goreli"] > RV_GORELI_TOL:
        raise SystemExit(f"barlardan yeniden hesap panelle tutmuyor: {denetim}")
    bar = T["bar_no"].to_numpy().astype(int)
    if not set(bar.tolist()) <= set(KARAR_BARLARI):
        raise SystemExit(f"beklenmeyen karar barı: {sorted(set(bar.tolist()) - set(KARAR_BARLARI))}")
    yol = cikti / "bt_kume.npz"
    np.savez_compressed(yol, X=X26, y=y, names=np.array(P18.OZL26), purge=np.array(0), sym=syms.astype("U8"),
                        ts=T.index.to_numpy().astype("datetime64[us]").astype(np.int64), gun=gun.astype(np.int64),
                        bar=bar, ileri=ileri, rv12=rv12, rv_ileri=rv_il, d_bt=d_bt)
    sonuc = {"satir": int(len(T)), "sembol": int(len(set(syms.tolist()))), "gun": int(len(np.unique(gun))),
             "ilk_gun": str(gun.min()), "son_gun": str(gun.max()), "taban": float(y.mean()), "kes": kes, "son": son,
             "denetim": denetim, "md5": hashlib.md5(yol.read_bytes()).hexdigest(), "sure_sn": round(time.time() - t0, 1)}
    (cikti / "veri.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    return sonuc


# --------------------------------------------------------------------------- tahmin (Colab A100)
def tahmin_kosu(kayit: str, veri: str, bt: str, d_test: str, d_ref: str, cikti: str) -> dict[str, Any]:
    import torch

    from research import tur117_colab as C
    from research import tur118_kalibre as K

    t0 = time.time()
    yol = Path(kayit)
    if not C.kayit_saglam(yol):
        raise SystemExit(f"KAYIT_BOZUK {yol}")
    meta = json.loads((yol / "meta.json").read_text(encoding="utf-8"))
    kim, durum = meta["kimlik"], meta["durum"]
    v = C.veri_yukle(veri, dogrulama=float(kim.get("dogrulama", 0.0)))
    if v["ozet"] != kim["veri_ozet"] or v["ozet_x"] != kim["veri_ozet_x"]:
        raise SystemExit("VERI_UYUSMAZ: eğitim dosyası kaydın kimliğiyle aynı değil (ölçekleme yanlış olurdu)")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    print(f"ORTAM torch {torch.__version__} gpu {gpu} kayit {yol.name} epok {durum['epok']} adim {durum['adim']}",
          flush=True)
    model = K.kayit_modeli(C, kim["yapi"], v["names"], kim, dev)      # taban parmak izi uyuşmazsa DURUR
    if kim.get("genis"):
        model.enable_wide_path()
    if kim.get("gamma_baslangic") is not None:
        C.gamma_doldur(model, float(kim["gamma_baslangic"]))
    if kim.get("olcek_gomme_std") is not None:
        C.olcek_gommesi_ayarla(model, float(kim["olcek_gomme_std"]))
    C.yukle(yol, model, None)
    print(f"MODEL_HAZIR {time.time() - t0:.0f} sn parmak_izi {getattr(model, 'taban_parmak_izi', None)}", flush=True)
    dz = C.ek_test_yukle(d_test, v["mu"], v["sd"], v["names"])
    ref = np.load(d_ref).astype(float)
    n = min(D_DENETIM_SATIR, len(ref))
    den = d_denetimi(C.tahmin(model, dz["X"][:n], dev), ref[:n])
    print("D_DENETIM", json.dumps(den), flush=True)
    if not den["gecti"]:
        raise SystemExit("D_DENETIM_KALDI: kayıttan kurulan model P19'un tahminini tekrarlamıyor; backtest alınmadı")
    bz = C.ek_test_yukle(bt, v["mu"], v["sd"], v["names"])
    out = Path(cikti)
    out.mkdir(parents=True, exist_ok=True)
    plan = parca_plani(bz["n"], BLOK)
    for k, (s, e) in enumerate(plan):
        f = out / f"p_bt_parca_{k:03d}.npy"
        if f.exists():
            try:
                # Tur-134 (BULGU-134-K13, Gemini 7. denetim): yalnız uzunluk denetleniyordu → 512 NaN'lı önbellek parçası
                # kabul ediliyordu. Boyut, uzunluk VE sonluluk.
                eski = np.load(f)
                if eski.ndim == 1 and len(eski) == e - s and bool(np.isfinite(eski).all()):
                    continue
            except (ValueError, OSError):
                pass
        ts = time.time()
        p = C.tahmin(model, bz["X"][s:e], dev).astype(np.float32)
        gecici = out / f"p_bt_parca_{k:03d}.gecici.npy"
        np.save(gecici, p)
        gecici.replace(f)
        print(f"BT_PARCA {k + 1}/{len(plan)} satır {s}-{e} {time.time() - ts:.0f} sn", flush=True)
    p_bt = np.concatenate([np.load(out / f"p_bt_parca_{k:03d}.npy") for k in range(len(plan))]).astype(np.float32)
    d_bt = np.load(bt, allow_pickle=False)["d_bt"]
    den_tam = d_denetimi(p_bt[d_bt].astype(float), ref, tol=D_DENETIM_TOL)
    # Tur-134 (BULGU-134-K13): `d_denetim_tam` hesaplanıp hiç KAPILANMIYORDU (gecti=False iken p_bt.npy + NaN'lı
    # tahmin.json yazılıp T133_TAHMIN_TAMAM ve çıkış 0). Sonlu olmayan tahmin ya da tam denetimden kalış → durur, yazmaz.
    if not bool(np.isfinite(p_bt).all()):
        raise SystemExit(f"P_BT_SONLU_DEGIL: {int((~np.isfinite(p_bt)).sum())} satır — parçaları silip yeniden koşun")
    if not den_tam["gecti"]:
        raise SystemExit(f"D_DENETIM_TAM_KALDI: {json.dumps(den_tam, default=str)} — backtest girdisi yazılmadı")
    np.save(out / "p_bt.npy", p_bt)
    sonuc = {"kayit": str(yol), "epok": durum["epok"], "adim": durum["adim"], "kalibrator": durum.get("kalibrator"),
             "taban_parmak_izi": getattr(model, "taban_parmak_izi", None), "torch": torch.__version__, "gpu": gpu,
             "d_denetim_ilk": den, "d_denetim_tam": den_tam, "n": int(len(p_bt)),
             "dogrulama": float(kim.get("dogrulama", 0.0)),
             "md5_p_bt": hashlib.md5(p_bt.tobytes()).hexdigest(), "sure_sn": round(time.time() - t0, 1)}
    (out / "tahmin.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    print("TAHMIN_JSON", json.dumps(sonuc, ensure_ascii=False), flush=True)
    print("T133_TAHMIN_TAMAM", flush=True)
    return sonuc


# --------------------------------------------------------------------------- D alt kümesi (GPU'suz ara ölçüm)
KALIBRATOR_TD19E2: dict[str, float] = {"a": 0.9094649730976134, "b": -0.12153921977484816}   # kayıt meta.durum
MD5_TD19E2_D = "2a0d6cd413e09117fb05f158612baa2f"        # P19 kosu_notlari: TD19e2'nin D olasılıkları (float32)


def d_alt_kume_kur(p_d: Path, bt: Path | None = None, cikti: Path | None = None) -> dict[str, Any]:
    """P19'un Drive'da KAYITLI D tahmininden (20.000 satır, A100'de üretildi) backtest girdisi: kümenin D satırları +
    o olasılıklar. A100 atanamadığında GPU'suz ara ölçüm; tam küme gelince D satırlarında aynı sonucu vermelidir.
    Ön-kayıtlı KURALLAR tam kümede okunur; bu alt küme BİLGİdir (saatlerin ~%15'i → kollar seyrek, ciro yüksek)."""
    bt = bt or (OUT / "bt_kume.npz")
    cikti = cikti or (OUT / "p19_D")
    cikti.mkdir(parents=True, exist_ok=True)
    p = np.load(p_d).astype(np.float32)
    md5 = hashlib.md5(p.tobytes()).hexdigest()
    if md5 != MD5_TD19E2_D:
        raise SystemExit(f"D tahmini P19'un TD19e2 kaydı değil (md5 {md5})")
    z = np.load(bt, allow_pickle=False)
    d = z["d_bt"]
    if len(d) != len(p):
        raise SystemExit(f"D {len(d)} satır ↔ tahmin {len(p)}")
    alt = {k: z[k][d] for k in z.files if k not in ("d_bt", "names", "purge")}
    np.savez_compressed(cikti / "bt_kume_D.npz", **alt, names=z["names"], purge=z["purge"], d_bt=np.arange(len(d)))
    np.save(cikti / "p_bt.npy", p)
    tj = {"kayit": "P19 kayıtlı D tahmini (Drive nihai_p19/kayit/td19/p_ek_epok02.npy)", "epok": 2, "adim": 1620,
          "kalibrator": KALIBRATOR_TD19E2, "torch": None, "gpu": "A100-SXM4-40GB (P19, 2026-11-23)",
          "taban_parmak_izi": -35.888849, "d_denetim_ilk": None, "d_denetim_tam": None, "n": int(len(p)),
          "md5_p_bt": md5, "alt_kume": "D"}
    (cikti / "tahmin.json").write_text(json.dumps(tj, ensure_ascii=False, indent=1), encoding="utf-8")
    return tj


KALIBRATOR_D17: dict[str, float] = {"a": 0.9163860997837743, "b": -0.12697344203785743}     # P17 d17 döngü özeti
KALIBRATOR_TD17: dict[str, float] = {"a": 0.914570973990378, "b": -0.21390341367082255}     # P17 td17 döngü özeti
MD5_D17_C = "15bdea01fbed5bdee804f52dbc74d407"            # PETA D17'nin C olasılıkları (float32; P17 kosu notu)
MD5_TD17_C = "f0c4ece8a1e4efd3cc65120a1e7d2e0c"           # 27B TD17'nin C olasılıkları
C_TEST = HIST / "tur120" / "oynaklik_test20k_c.npz"
P17_VERI = HIST / "tur120" / "oynaklik_p17_115200.npz"


def satir_eslestir(X_bt: np.ndarray, X_alt: np.ndarray) -> np.ndarray:
    """Alt kümenin her satırının büyük kümedeki konumu, float32 BAYT eşitliğiyle (yaklaşık eşleşme yok). Büyük kümede
    yinelenen satır ya da bulunamayan satır → ValueError (yanlış satıra yanlış olasılık yazılırdı)."""
    # Tur-134 (BULGU-134-M27): IEEE-754 −0,0 ile +0,0 bayt olarak farklıdır → aynı değerli satır "yok" sayılıp ValueError;
    # `+ 0.0` işareti normalleştirir (NaN baytı değişmez). Alt kümede yinelenen satır sessizce aynı konuma eşleniyordu.
    a = np.ascontiguousarray(np.asarray(X_bt, dtype=np.float32) + np.float32(0.0))
    b = np.ascontiguousarray(np.asarray(X_alt, dtype=np.float32) + np.float32(0.0))
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"sütun sayısı {a.shape[1]} ↔ {b.shape[1]}")
    sozluk: dict[bytes, int] = {}
    for i, r in enumerate(a):
        k = r.tobytes()
        if k in sozluk:
            sozluk[k] = -1                            # yinelenen satır: eşlemede kullanılamaz
        else:
            sozluk[k] = i
    out = np.array([sozluk.get(r.tobytes(), -2) for r in b], dtype=np.int64)
    if (out == -2).any():
        raise ValueError(f"{int((out == -2).sum())} alt küme satırı büyük kümede yok")
    if (out == -1).any():
        raise ValueError(f"{int((out == -1).sum())} alt küme satırı büyük kümede birden çok kez var")
    if len(np.unique(out)) != len(out):
        raise ValueError(f"alt kümede {len(out) - len(np.unique(out))} yinelenen satır var (aynı konuma iki eşleme)")
    return out


def peta_c_kur(p_d17: Path, p_td17: Path, bt: Path | None = None, cikti: Path | None = None,
               c_test: Path | None = None) -> dict[str, Any]:
    """Tur-133b: PETA (D17) ve aynı tarifli 27B (TD17) için P17'nin KAYITLI taze C tahminlerinden backtest girdisi. C
    satırları büyük kümede bayt eşitliğiyle bulunur; model 15 bilgi gördüğü için küme ilk 15 sütunla yazılır (LR de 15
    bilgiyle kurulur)."""
    bt = bt or (OUT / "bt_kume.npz")
    cikti = cikti or (OUT / "peta_C")
    c_test = c_test or C_TEST
    cikti.mkdir(parents=True, exist_ok=True)
    p1 = np.load(p_d17).astype(np.float32)
    p2 = np.load(p_td17).astype(np.float32)
    for ad, p, md5 in (("D17", p1, MD5_D17_C), ("TD17", p2, MD5_TD17_C)):
        m = hashlib.md5(p.tobytes()).hexdigest()
        if m != md5:
            raise SystemExit(f"{ad} C tahmini P17 kaydı değil (md5 {m})")
    z = np.load(bt, allow_pickle=False)
    c = np.load(c_test, allow_pickle=False)
    adlar = [str(x) for x in c["names"]]
    if [str(x) for x in z["names"][:len(adlar)]] != adlar:
        raise SystemExit("C'nin bilgileri büyük kümenin ilk sütunlarıyla aynı değil")
    ix = satir_eslestir(z["X"][:, :len(adlar)], c["X"])
    if not np.array_equal(z["y"][ix].astype(float), c["y"].astype(float)):
        raise SystemExit("C etiketleri büyük kümeyle tutmuyor")
    if len(ix) != len(p1) or len(ix) != len(p2):
        raise SystemExit("C satır sayısı tahminlerle tutmuyor")
    alt = {k: z[k][ix] for k in z.files if k not in ("d_bt", "names", "purge", "X")}
    np.savez_compressed(cikti / "bt_kume_C.npz", X=z["X"][ix][:, :len(adlar)], names=np.array(adlar), purge=z["purge"],
                        d_bt=np.zeros(0, dtype=np.int64), **alt)
    np.save(cikti / "p_bt.npy", p1)
    np.save(cikti / "p_bt_ek.npy", p2)
    tj = {"kayit": "P17 kayıtlı C tahmini (Drive nihai_p19/olasilik/P17_D17.npy) — PETA 104,6 milyar", "epok": 1,
          "adim": 405, "kalibrator": KALIBRATOR_D17, "torch": None, "gpu": "Tesla T4 (P17, 2026-11-22)",
          "taban_parmak_izi": None, "d_denetim_ilk": None, "d_denetim_tam": None, "n": int(len(p1)),
          "md5_p_bt": MD5_D17_C, "alt_kume": "C",
          "ek_sinyal": {"ad": "AI2", "dosya": "p_bt_ek.npy", "kalibrator": KALIBRATOR_TD17, "md5": MD5_TD17_C,
                        "kayit": "P17 kayıtlı C tahmini (P17_TD17.npy) — 27B, aynı tarif"}}
    (cikti / "tahmin.json").write_text(json.dumps(tj, ensure_ascii=False, indent=1), encoding="utf-8")
    return tj


# --------------------------------------------------------------------------- backtest (yerel)
def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score

    if len(y) == 0 or len(np.unique(y)) < 2:
        return None                                  # boş/tek sınıflı küme: ölçülemedi (D alt kümesinde "D hariç")
    return float(roc_auc_score(y, p))


def sinyalleri_kur(z: Any, p_ai_ham: np.ndarray, kal: dict[str, float] | None, veri: str,
                   dogrulama: float = 0.1) -> dict[str, np.ndarray]:
    from sklearn.linear_model import LogisticRegression

    from research import tur117_colab as C

    # Tur-134 (BULGU-134-M24): doğrulama oranı 0,1'e sabitti (kaydın oranı tahmin.json'dan gelir; eski dosya → 0,1) ve
    # kalibratörü olmayan kayıtta (`kalibrator: None`) `platt` TypeError atıyordu → kalibratörsüz ham olasılık.
    v = C.veri_yukle(veri, dogrulama=float(dogrulama))
    names = [str(s) for s in z["names"]]
    if names != list(v["names"]):
        raise ValueError("backtest kümesinin özellikleri eğitimle uyuşmuyor")
    Xbt = (z["X"].astype(float) - v["mu"]) / v["sd"]
    p_lr = LogisticRegression(max_iter=3000).fit(v["Xtr"], v["ytr"]).predict_proba(Xbt)[:, 1]
    j = names.index("bar_no")
    bar_tr = np.rint(v["Xtr"][:, j] * v["sd"][j] + v["mu"][j]).astype(int)
    taban = float(np.mean(v["ytr"]))
    oran = {int(b): float(np.mean(v["ytr"][bar_tr == b])) for b in np.unique(bar_tr)}
    p_sezon = np.array([oran.get(int(b), taban) for b in z["bar"]])
    p_ai = platt(p_ai_ham, kal["a"], kal["b"]) if kal else np.asarray(p_ai_ham, dtype=float)
    return {"AI": p_ai, "LR": p_lr, "SEZON": p_sezon}


def backtest(tahmin_dizini: Path, bt: Path | None = None, veri: str | None = None) -> dict[str, Any]:
    t0 = time.time()
    bt = bt or (OUT / "bt_kume.npz")
    veri = veri or str(P18_DIZIN / "oynaklik_p18_26.npz")
    z = np.load(bt, allow_pickle=False)
    tj = json.loads((tahmin_dizini / "tahmin.json").read_text(encoding="utf-8"))
    p_ham = np.load(tahmin_dizini / "p_bt.npy").astype(float)
    y = z["y"].astype(float)
    if len(p_ham) != len(y):
        raise ValueError(f"tahmin {len(p_ham)} ↔ küme {len(y)}")
    if hashlib.md5(p_ham.astype(np.float32).tobytes()).hexdigest() != tj["md5_p_bt"]:
        raise ValueError("p_bt.npy tahmin.json'daki md5 ile tutmuyor")
    # Tur-134 (BULGU-134-K13): md5 yalnız "aynı dosya mı" sorar, "doğru dosya mı" değil — tam denetimden kalmış ya da
    # NaN taşıyan tahmin işleniyordu. (Alt-küme akışları md5'i P19 kaydına karşı doğrulandığı için `d_denetim_tam`
    # None yazar.)
    den_tam = tj.get("d_denetim_tam")
    # Tur-135 (BULGU-135-8Y7, Gemini 8. denetim): `"gecti" in den_tam` koşulu `{}` (anahtarı eksik bozuk denetim kaydı)
    # ile kapıyı SESSİZCE geçiriyordu. Sözlük varsa açık `gecti: True` taşımalı; alt-küme akışlarının `None`u değişmedi.
    # Tur-157 (BULGU-157-Y9, Gemini 9. nesil): `isinstance(dict)` şartı sözlük OLMAYAN red/bozuk değerleri (`False`,
    # `"FAIL"`, `[]`) kapıdan geçiriyordu. Yalnız `None` (alt-küme akışı) serbest; başka her şey açık `gecti: True` ister.
    if den_tam is not None and not (isinstance(den_tam, dict) and den_tam.get("gecti") is True):
        raise ValueError("tahmin.json: d_denetim_tam GEÇMEDİ ya da eksik — backtest alınmaz")
    if not bool(np.isfinite(p_ham).all()):
        raise ValueError("p_bt.npy sonlu olmayan olasılık taşıyor")
    sig = (sinyalleri_kur(z, p_ham, tj["kalibrator"], veri, float(tj["dogrulama"])) if "dogrulama" in tj
           else sinyalleri_kur(z, p_ham, tj["kalibrator"], veri))
    ek = tj.get("ek_sinyal")
    if ek:
        p_ek = np.load(tahmin_dizini / ek["dosya"]).astype(float)
        if len(p_ek) != len(y) or hashlib.md5(p_ek.astype(np.float32).tobytes()).hexdigest() != ek["md5"]:
            raise ValueError(f"{ek['dosya']} tahmin.json'daki ek sinyalle tutmuyor")
        # Tur-135 (BULGU-135-8Y7): ana sinyalin K13/M24 korumaları ek sinyalde (AI2) yoktu — `inf` olasılık `platt` ile
        # 1,0'a kırpılıp işleniyor, `kalibrator: None` TypeError atıyordu.
        if not bool(np.isfinite(p_ek).all()):
            raise ValueError(f"{ek['dosya']} sonlu olmayan olasılık taşıyor")
        kal_ek = ek.get("kalibrator")
        sig[ek["ad"]] = platt(p_ek, kal_ek["a"], kal_ek["b"]) if kal_ek else np.asarray(p_ek, dtype=float)
    SIG = tuple(sig)
    d_bt = z["d_bt"]
    d_maske = np.zeros(len(y), bool)
    d_maske[d_bt] = True
    gun = z["gun"].astype("datetime64[D]")
    bar = z["bar"].astype(int)
    sym = z["sym"]
    R = np.expm1(z["ileri"].astype(float))
    rv12, rv_il = z["rv12"].astype(float), z["rv_ileri"].astype(float)
    iz = izgara(gun, sym, bar)
    doluluk = zincir_dolulugu(iz)
    seyrek = doluluk < DOLULUK_ESIK
    out: dict[str, Any] = {"n": int(len(y)), "gun": iz["n_gun"], "sembol": iz["n_sym"], "ilk_gun": str(gun.min()),
                           "zincir_dolulugu": round(doluluk, 4), "seyrek_kume": bool(seyrek),
                           "son_gun": str(gun.max()), "taban_test": float(y.mean()), "tahmin": {
                               k: tj.get(k) for k in ("kayit", "epok", "adim", "kalibrator", "torch", "gpu",
                                                      "taban_parmak_izi", "d_denetim_ilk", "d_denetim_tam", "md5_p_bt",
                                                      "alt_kume", "ek_sinyal")}}
    out["auc"] = {x: {"tum": _auc(y, p), "D": _auc(y[d_maske], p[d_maske]), "D_haric": _auc(y[~d_maske], p[~d_maske])}
                  for x, p in sig.items()}
    out["auc"]["AI_ham_D"] = _auc(y[d_maske], p_ham[d_maske])
    out["brier"] = {x: float(np.mean((p - y) ** 2)) for x, p in sig.items()}
    out["isaret_orani"] = {x: float(np.mean(p >= ESIK_P)) for x, p in sig.items()}

    # ---- R: risk filtresi
    seri: dict[str, dict[str, np.ndarray]] = {"B0": gunluk_getiri(iz, R, np.ones(len(y)), MALIYET_BP)}
    for x in SIG:
        seri[f"F_{x}"] = gunluk_getiri(iz, R, (sig[x] < ESIK_P).astype(float), MALIYET_BP)
    out["R"] = {k: {**olcutler(s["net"]), "brut": olcutler(s["brut"]), "maruziyet": float(s["maruziyet"].mean()),
                    "ciro_gun": float(s["ciro"].mean())} for k, s in seri.items()}
    out["R_maliyet"] = {k: {str(c): olcutler(gunluk_getiri(iz, R, w, c)["net"])["sharpe"] for c in MALIYET_DUYARLILIK}
                        for k, w in [("B0", np.ones(len(y)))] + [(f"F_{x}", (sig[x] < ESIK_P).astype(float))
                                                                for x in SIG]}
    # Tur-134 (BULGU-134-M26): bu alan `out["R"]`daki zaman-ağırlıklı "maruziyet"ten FARKLI bir tanımdı (ham satır
    # oranı; 0,1368 ↔ 0,7079) ama aynı adı taşıyordu → ad ayrıldı.
    out["R_esik"] = {f"F_{x}": {str(t): {**olcutler(gunluk_getiri(iz, R, (sig[x] < t).astype(float), MALIYET_BP)["net"]),
                                         "uzun_satir_orani": float(np.mean(sig[x] < t))} for t in ESIK_DUYARLILIK}
                     for x in ("AI", "LR")}
    # saat başına gerçekleşen risk: bayrağın açık/kapalı olduğu saatlerin mutlak getirisi ve oynaklığı
    def _ort(a: np.ndarray) -> float | None:
        return float(np.mean(a)) if len(a) else None          # boş küme "ölçülemedi"dir, 0 ya da NaN değil

    out["R_saat_riski"] = {x: {"nakit_saat_ort_abs_getiri": _ort(np.abs(R[sig[x] >= ESIK_P])),
                               "uzun_saat_ort_abs_getiri": _ort(np.abs(R[sig[x] < ESIK_P])),
                               "nakit_saat_ort_rv_ileri": _ort(rv_il[sig[x] >= ESIK_P]),
                               "uzun_saat_ort_rv_ileri": _ort(rv_il[sig[x] < ESIK_P]),
                               "nakit_saat_ort_rv12": _ort(rv12[sig[x] >= ESIK_P]),
                               "uzun_saat_ort_rv12": _ort(rv12[sig[x] < ESIK_P])} for x in SIG}
    kural: dict[str, Any] = {}
    kural["R1"] = onyukleme_fark(seri["F_AI"]["net"], seri["B0"]["net"], "sharpe")
    kural["R2"] = onyukleme_fark(seri["F_AI"]["net"], seri["F_LR"]["net"], "sharpe")
    kural["R1_brut"] = onyukleme_fark(seri["F_AI"]["brut"], seri["B0"]["brut"], "sharpe")
    kural["R2_brut"] = onyukleme_fark(seri["F_AI"]["brut"], seri["F_LR"]["brut"], "sharpe")
    rng = np.random.default_rng(TOHUM)
    bayrak = (sig["AI"] < ESIK_P).astype(float)
    pl_vol, pl_sh = np.empty(PLASEBO), np.empty(PLASEBO)
    for i in range(PLASEBO):
        g = gunluk_getiri(iz, R, gun_ici_karistir(iz["gi"], bayrak, rng), MALIYET_BP)
        # Tur-134 (BULGU-134-M23): gün içi karıştırma kol içi ardışık tutuşları kırıp plasebonun CİROSUNU yapay artırır
        # (+0,244/gün) → net Sharpe plaseboya ek maliyet bindiriyordu. Sharpe bilgisi BRÜT getiriden (oynaklık hükmü
        # maliyetten etkilenmez; net ile aynı kalır).
        pl_vol[i], pl_sh[i] = np.std(g["net"], ddof=1) * math.sqrt(GUN_YIL), sharpe(g["brut"])
    kural["R3"] = plasebo_hukmu(out["R"]["F_AI"]["yillik_oynaklik"], pl_vol)
    kural["R3_sharpe_bilgi"] = {**plasebo_hukmu(out["R"]["F_AI"]["brut"]["sharpe"], pl_sh), "hukum": None,
                                "olcu": "brut"}

    # ---- H: oynaklık hedefleme
    esl = gun <= np.datetime64(ESLEME_SON)
    gecerli = (rv12 > 0) & (rv_il > 0)
    hedef_log = np.full(len(y), np.nan)
    hedef_log[gecerli] = np.log(rv_il[gecerli] / rv12[gecerli])
    sigmalar: dict[str, np.ndarray] = {"RV": np.where(rv12 > 0, rv12, np.nan)}
    eslemeler: dict[str, Any] = {}
    for x in SIG:
        L = logit(sig[x])
        m = esl & gecerli
        a, b = eslem_kur(L[m], hedef_log[m])
        # Tur-134 (BULGU-134-Y27, Gemini 7. denetim): log-uzay EKK `rv12·exp(a + bL)` KOŞULLU GEOMETRİK ortalamayı verir;
        # QLIKE'ın minimize ettiği √E[rv²|L] için √E[e^{2ε}] (Duan smearing) eksikti → rv² tahmini %26–46 aşağı çekilip
        # artık varyansı yüksek modeller (SEZON, LR) orantısız cezalanıyor, SEZON ↔ RV sıralaması tersine dönüyordu.
        # Düzeltme çarpanı YALNIZ eşleme diliminin artıklarından öğrenilir (değerlendirme dilimine sızmaz).
        artik = hedef_log[m] - (a + b * L[m])
        smear = float(np.sqrt(np.mean(np.exp(2.0 * artik)))) if len(artik) else 1.0
        eslemeler[x] = {"alfa": a, "beta": b, "n": int(m.sum()), "duan_carpan": smear}
        sigmalar[x] = np.where(rv12 > 0, rv12 * np.exp(a + b * L) * smear, np.nan)
    deg = ~esl
    gun_deg = np.unique(gun[deg])
    iz_d = izgara(gun[deg], sym[deg], bar[deg])
    hseri: dict[str, dict[str, np.ndarray]] = {"B0": gunluk_getiri(iz_d, R[deg], np.ones(int(deg.sum())), MALIYET_BP)}
    out["H_k"] = {}
    for x, s in sigmalar.items():
        k = float(np.nanmedian(s[esl & (rv12 > 0)]))
        out["H_k"][x] = k
        hseri[f"H_{x}"] = gunluk_getiri(iz_d, R[deg], hedef_agirlik(s[deg], k), MALIYET_BP)
    out["H_esleme"] = eslemeler
    out["H"] = {k: {**olcutler(s["net"]), "brut": olcutler(s["brut"]), "maruziyet": float(s["maruziyet"].mean()),
                    "ciro_gun": float(s["ciro"].mean())} for k, s in hseri.items()}
    out["H_qlike"] = {x: qlike(s[deg], rv_il[deg]) for x, s in sigmalar.items()}
    out["H_gun"] = {"esleme": int(len(np.unique(gun[esl]))), "degerlendirme": int(len(gun_deg))}
    kural["H1"] = onyukleme_fark(hseri["H_AI"]["net"], hseri["H_RV"]["net"], "sharpe")
    kural["H2"] = onyukleme_fark(hseri["H_AI"]["net"], hseri["H_LR"]["net"], "sharpe")
    kural["H1_brut"] = onyukleme_fark(hseri["H_AI"]["brut"], hseri["H_RV"]["brut"], "sharpe")
    kural["H2_brut"] = onyukleme_fark(hseri["H_AI"]["brut"], hseri["H_LR"]["brut"], "sharpe")

    # ---- V: sentetik oynaklık işlemi (gerçek araç değil)
    gi_v = iz["gi"][gecerli]
    lo = hedef_log[gecerli]
    vseri = {"V_KISA": gunluk_ortalama(gi_v, -lo, iz["n_gun"])}
    for x in SIG:
        vseri[f"V_{x}"] = gunluk_ortalama(gi_v, vol_pnl(sig[x][gecerli], lo), iz["n_gun"])
    out["V"] = {k: {"gunluk_ort": float(s.mean()), "gunluk_std": float(s.std(ddof=1)), "sharpe": sharpe(s),
                    "isabet_gun": float(np.mean(s > 0))} for k, s in vseri.items()}
    out["V_satir_isabet"] = {x: float(np.mean((sig[x][gecerli] >= ESIK_P) == (lo > 0))) for x in SIG}
    kural["V1"] = onyukleme_fark(vseri["V_AI"], vseri["V_LR"], "ortalama")
    kural["V2"] = onyukleme_fark(vseri["V_AI"], vseri["V_KISA"], "ortalama")
    if "AI2" in sig:                                   # Tur-133b: aynı tarifli ikinci model (PETA ↔ 27B)
        kural["P1"] = onyukleme_fark(seri["F_AI"]["net"], seri["F_AI2"]["net"], "sharpe")
        kural["P2"] = onyukleme_fark(hseri["H_AI"]["net"], hseri["H_AI2"]["net"], "sharpe")
        kural["P3"] = onyukleme_fark(vseri["V_AI"], vseri["V_AI2"], "ortalama")
        kural["P1_brut"] = onyukleme_fark(seri["F_AI"]["brut"], seri["F_AI2"]["brut"], "sharpe")
        kural["P2_brut"] = onyukleme_fark(hseri["H_AI"]["brut"], hseri["H_AI2"]["brut"], "sharpe")
    if seyrek:
        # Tur-134 (BULGU-134-K12): seyrek kümede ciro zincir kopukluğunun ürünüdür → net (maliyetli) Sharpe kuralları
        # hüküm VERMEZ (sayılar bilgi olarak kalır); karşılaştırma brüt eşlerinden okunur.
        for ad in ("R1", "R2", "H1", "H2", "P1", "P2"):
            if ad in kural:
                kural[ad] = {**kural[ad], "hukum": "OLCULEMEDI_SEYREK", "net_hukum_bilgi": kural[ad]["hukum"]}
    out["kurallar"] = kural
    out["egriler"] = {"gunler": [str(g) for g in iz["gunler"]],
                      **{f"R_{k}": np.cumprod(1 + s["net"]).round(6).tolist() for k, s in seri.items()},
                      "gunler_H": [str(g) for g in gun_deg],
                      **{f"H_{k}": np.cumprod(1 + s["net"]).round(6).tolist() for k, s in hseri.items()},
                      **{f"V_{k}": np.cumsum(s).round(6).tolist() for k, s in vseri.items()}}
    out["sure_sn"] = round(time.time() - t0, 1)
    return out


def ozet_yaz(out: dict[str, Any]) -> str:
    sat = [f"Tur-133 backtest — {out['n']:,} karar, {out['gun']} gün ({out['ilk_gun']} → {out['son_gun']}), "
           f"{out['sembol']} sembol"]
    def _f(v: float | None) -> str:
        return "—" if v is None else f"{v:.4f}"

    sat.append("AUC: " + " · ".join(f"{x} {_f(v['tum'])} (D {_f(v['D'])}, D hariç {_f(v['D_haric'])})"
                                     for x, v in out["auc"].items() if isinstance(v, dict)))
    for blok in ("R", "H"):
        for k, v in out[blok].items():
            sat.append(f"{blok} {k:8s} Sharpe {v['sharpe']:+.2f} yıllık {v['yillik_getiri']:+.2%} oyn "
                       f"{v['yillik_oynaklik']:.2%} düşüş {v['en_buyuk_dusus']:.2%} maruz {v['maruziyet']:.2f} "
                       f"(brüt Sharpe {v['brut']['sharpe']:+.2f})")
    for k, v in out["V"].items():
        sat.append(f"V {k:8s} günlük ort {v['gunluk_ort']:+.4f} Sharpe {v['sharpe']:+.2f} isabet-gün {v['isabet_gun']:.2f}")
    for k, v in out["kurallar"].items():
        if "fark" in v:
            sat.append(f"KURAL-{k}: {v['fark']:+.4f} [{v['alt']:+.4f}, {v['ust']:+.4f}] → {v['hukum']}")
        elif v.get("hukum"):
            # Tur-135 (BULGU-135-8Y7): K14 sonrası `plasebo_hukmu` OLCULEMEDI'de `deger`/`yuzdelik` None döner →
            # `:.4f` biçimi TypeError ile tüm özeti düşürüyordu.
            def _s(x: Any, b: str) -> str:
                return format(x, b) if isinstance(x, (int, float)) and np.isfinite(x) else "—"
            sat.append(f"KURAL-{k}: değer {_s(v.get('deger'), '.4f')}, plasebo yüzdeliği "
                       f"{_s(v.get('yuzdelik'), '.3f')} → {v['hukum']}")
    return "\n".join(sat)


def main(argv: list[str] | None = None) -> int:
    from nihai.console import ensure_utf8_stdout

    ensure_utf8_stdout()
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--asama", choices=["veri", "tahmin", "backtest", "d_alt", "peta_c"], required=True)
    ap.add_argument("--p-d17", help="peta_c: P17'nin kayıtlı PETA C tahmini (P17_D17.npy)")
    ap.add_argument("--p-td17", help="peta_c: P17'nin kayıtlı 27B C tahmini (P17_TD17.npy)")
    ap.add_argument("--p-d", help="d_alt: P19'un kayıtlı D tahmini (p_ek_epok02.npy)")
    ap.add_argument("--kayit")
    ap.add_argument("--veri")
    ap.add_argument("--bt")
    ap.add_argument("--d-test")
    ap.add_argument("--d-ref")
    ap.add_argument("--cikti")
    ap.add_argument("--tahmin-dizini", default=str(OUT))
    a = ap.parse_args(argv)
    if a.asama == "veri":
        print(json.dumps(veri_kur(Path(a.cikti) if a.cikti else OUT), ensure_ascii=False, indent=1))
    elif a.asama == "tahmin":
        eksik = [n for n in ("kayit", "veri", "bt", "d_test", "d_ref", "cikti") if not getattr(a, n)]
        if eksik:
            ap.error(f"tahmin aşaması şunları ister: {eksik}")
        tahmin_kosu(a.kayit, a.veri, a.bt, a.d_test, a.d_ref, a.cikti)
    elif a.asama == "peta_c":
        if not (a.p_d17 and a.p_td17):
            ap.error("peta_c aşaması --p-d17 ve --p-td17 ister")
        print(json.dumps(peta_c_kur(Path(a.p_d17), Path(a.p_td17), Path(a.bt) if a.bt else None,
                                    Path(a.cikti) if a.cikti else None), ensure_ascii=False, indent=1))
    elif a.asama == "d_alt":
        if not a.p_d:
            ap.error("d_alt aşaması --p-d ister")
        print(json.dumps(d_alt_kume_kur(Path(a.p_d), Path(a.bt) if a.bt else None,
                                        Path(a.cikti) if a.cikti else None), ensure_ascii=False, indent=1))
    else:
        out = backtest(Path(a.tahmin_dizini), Path(a.bt) if a.bt else None, a.veri)
        (Path(a.tahmin_dizini) / "backtest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                             encoding="utf-8")
        print(ozet_yaz(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
