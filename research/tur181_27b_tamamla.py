"""Tur-181 — 27B'NİN MEVCUT AĞIRLIKLARINI İYİLEŞTİR, EKSİK KALAN AĞIRLIKLARINI MEVCUT AĞIRLIĞIN ÜSTÜNE YAZ.

Kullanıcı hedefi (2026-12-10, /goal): "27b lik ai'a mevcut ağırlıklarını iyileştirip, mevcut ağırlığının üstüne eksik kalan
ağırlıklarını yazar mısın".

NE "EKSİK"? 27B (TERA, 27.199.485.066 parametre) Tur-117b'den beri TOHUMLU yerleşimde eğitilir: büyük matrisler W0 her adımda
tohumdan yeniden üretilir ve DONUKTUR; öğrenen yalnız W = W0 + U·V farkının V'si (rank 4, U sabit) ve küçük tensörlerdir. En
iyi kayıt TD19 (P19, A100, tohum 43, 2 epok; D'de AUC 0,8098) bu yüzden 27,2 milyarın yalnız 189.740.170'ini (%0,70)
öğrenmiştir; geri kalan 27,0 milyar "eksik" — eğitimin hiç dokunmadığı rastgele tabandır. Tam-rank eğitim sığmaz (durum
163 GB; Tur-117 K3). Sığan şey, öğrenilmiş farkı SİLMEDEN üstüne yeni öğrenilebilir yönler eklemektir.

NE YAPILDI (kod): `tur117_tohumlu.TohumBlok.ek_katman_ekle` her büyük matrise ikinci bir düşük ranklı fark ekler:
W = W0 + U·V + U₂·V₂. U₂ yeni bir CPU üretecinden (blok tohumu ⊕ tuz) gelir, U gibi sabittir ve kayda girmez; V₂ = 0 başlar
(`addmm(w, U₂, 0) = w`) → ekleme anında model TD19 ile BİT-DENK. `tur117_colab --baslangic-kayit <TD19> --ek-rank 12` TD19'un
ağırlıklarını, optimizatör durumunu, RNG'sini ve epok/adım sayacını devralır; V (mevcut ağırlıklar) ve küçük tensörler
eğitilmeye DEVAM eder (iyileştirme), V₂ (eksik yönler) sıfırdan öğrenir. Yeni kayıt TD19'un ÜSTÜNE kurulur ama TD19'un Drive
kaydı SİLİNMEZ/DEĞİŞTİRİLMEZ (geri dönüş yolu + ölçüm tabanı). Rank 4 → 16: eğitilen 189.740.170 → 496.448.650 (%1,83).

KAPI-0 (yapısal, eğitimden ÖNCE): tohumlu taban GPU modeline bağlıdır (BULGU-120-4) → TD19 yalnız A100'de doğru kurulur.
Kayıttan kurulan model (V₂ = 0) TD19'un kendi D olasılıklarını (`p_ek_epok02.npy`) en çok 1e-4 farkla üretmezse eğitim
BAŞLAMAZ (`tur117_colab.kapi0`). Bu, yanlış GPU / kod sürümü kaymasını saatlik A100 harcamadan önce yakalar.

EK ÖN-KAYIT — Tur-181 (2026-12-10 ~17:30 yerel; TD20 ve K20'nin HİÇBİR adımı koşulmadan. Görülenler: P19'un bütün sonuçları,
Tur-133 backtest'i, E kümesinde ağaçların AUC'si (T2 0,8180 · T0 0,7816 — öğretmen satırı, öğrenci değil), CPU duman testinde
küçük modelin sayıları (karar etkisi yok)):
  Kollar (Colab A100; TD19 tarifi BİREBİR: `tera_tohum`, γ 0,1, ölçek gömme 0,02, geniş yol lr 1e-2, damıtma α 0,8 + öğretmen
  `ogretmen_p18_t2_26.npz`, bs 128, lr 3,125e-5 / vektör, çıkış, gömme 1e-3, doğrulama 0,1, tohum 43, deterministik 0;
  başlangıç `nihai_p19/kayit/td19/kayit_000001620`, epok 3 = TD19'un ÜÇÜNCÜ epoğu, veri sırası (43, 2)):
    TD20  ek rank 12, tuz 1 (mevcut V + küçük tensörler eğitilmeye devam + eksik yönler V₂)     ← ANA KOL
    K20   ek rank 0 (yalnız mevcut ağırlıkların iyileştirilmesi; aynı epok)                       ← KONTROL
    TD19e2 mevcut model (kaynak; D'de `p_ek_epok02.npy`, E'de TD20'nin `p_ek2_baslangic.npy`'si = KAPI-0 ile aynı model)
  Testler: D = `oynaklik_test20k_d26.npz` (P18/P19'un D'si; 20.000 satır, 30 hisse) · E = `oynaklik_test20k_e26.npz` (TAZE: P18a
  E kümesi, 1.534 BAŞKA hisse, aynı test dönemi, 20.000 satır; bu turda P18 `ogrenci_girdisi` ile kuruldu; sinir ağı için İLK
  kullanım).
  KURAL-T181 (ana hüküm, "ağırlıklar iyileşti mi"): Δ = AUC_D(TD20) − AUC_D(TD19e2), eşleştirilmiş önyükleme (2.000, tohum 0),
    `p18_hukmu` dalları: Δ ≥ +0,003 VE %95 alt > 0 → DAHA_IYI · |Δ| < 0,003 → ESIT · Δ ≤ −0,003 → GERIDE · ≥ +0,003 ama alt ≤ 0
    → BELIRSIZ.
  KURAL-T181T (taze tekrar): aynı fark E'de, aynı dallar; DAHA_IYI → TEKRARLANDI, başka her dal → TEKRARLANMADI_<dal>.
  KURAL-T181E (eksik ağırlıkların katkısı): TD20 − K20, D'de, aynı dallar → DAHA_IYI = KATKI_VAR · ESIT = KATKI_YOK ·
    GERIDE = ZARAR · BELIRSIZ. K20 koşulamazsa OLCULEMEDI (TD20'nin artışı ek epokla ek katmanı AYIRMADAN raporlanır).
  KURAL-GÜNCEL (hangi kayıt "güncel 27B"): KURAL-T181 DAHA_IYI → TD20; ESIT ve Δ ≥ 0 → TD20 (aynı isabet, daha çok öğrenilmiş
    ağırlık); GERIDE / BELIRSIZ / ESIT ve Δ < 0 → TD19 kalır, TD20 aday olarak saklanır. TD19 her durumda Drive'da kalır.
  Bilgi (kapısız): T2 − TD20 (öğretmene açık; P19'da +0,0028) · TD20 − T0 · TD20 − LR · K20 − TD19e2 · aynı çiftler E'de · ham ve
    kalibre BSS · K20 ile TD20'nin `p_ek2_baslangic`'lerinin eşitliği (iki VM aynı TD19'u kurdu mu).
  BEKLENTİ (dürüst, koşudan önce): K20 − TD19e2 +0,000 … +0,005 (P19'da 2. epok +0,0079; üçüncü daha küçük) · TD20 − K20
    −0,002 … +0,003 (P17: 3,85 kat parametre ≈ +0,001; bu veride sınır veri, kapasite değil) · TD20 − TD19e2 +0,000 … +0,007 ·
    T2 − TD20 −0,002 … +0,004 · E'de farkların işareti D ile aynı, büyüklüğü belirsiz (başka hisseler).
  BÜTÇE: A100 ≈ 6,73 birim/sa; kol başına ≈ 2,5 sa ≈ 17 birim. Bağlanınca kalan birim okunur: ≥ 40 → iki kol iki A100'de
    paralel; 20–40 → önce TD20, K20 yalnız kalan ≥ 20 ise; < 20 → koşu başlatılmaz (kullanıcıya sorulur). İlk 30 adımın
    medyanı > 30 sn (P19 A100 8,8 sn) → kol durdurulur, rapora yazılır.
  KESİNTİ: kayıt Drive'da (`nihai_t181/kayit/<kol>`, `--kayit-dk` `tur120_p19.kayit_plani`'ndan); makine koparsa aynı hücre yeni
    A100'de son SAĞLAM kayıttan sürer (kimlik ek rank + kaynak taşır; taban parmak izi başka GPU'yu reddeder). Deterministik 0 →
    kesintili koşu kesintisizle bit-denk değildir; olursa rapora yazılır.
  EK — ÖYKÜNME (2026-12-10 ~20:00 yerel; hiçbir kol koşulmadan, A100 5 denemede atanamadıktan SONRA, kullanıcı "başka GPU
    da deneyebilirsin" dedikten sonra): PyTorch'un CUDA rastgele sayı çekirdeği ızgarasını kartın SM sayısı × (SM başına iş
    parçacığı / 256)'dan kurar (`calc_execution_policy`) — A100 108 × 8 = 864, L4 58 × 6 = 348, T4 40 × 4 = 160; BULGU-120-4'ün
    önerilen nedeni budur. `sahte_sm.c` (LD_PRELOAD) `cudaGetDeviceProperties(_v2)` sonucunda YALNIZ bu iki alanı 108 / 2048
    yapar → L4/T4 A100'ün ızgarasını kurar. Kabul İKİ kapıyla: (1) taban parmak izi TD19'unkine (−35,888849) BİREBİR eşit
    (değilse `kosu` "TABAN FARKLI" ile durur), (2) KAPI-0 (D olasılıkları 1e-4 içinde). İkisi geçerse koşu öykünmeli kartta
    sürer, kart adı rapora yazılır; hüküm kuralları DEĞİŞMEZ. Kalan fark yalnız fp32 matris çarpımı yuvarlamasıdır (A100'de
    TF32 kapalı). Geçmezse öykünme reddedilir, A100 (ya da Google Cloud) beklenir. Hız: L4 adımı A100'den yavaş → kol süresi
    ve birim maliyeti rapora yazılır; bütçe kuralı aynı.
  EK — TD20b (2026-12-10 ~20:10 yerel; TD20 A100-SXM4-80GB'de başladı, KAPI-0 ve hiçbir eğitim adımı görülmeden; kullanıcı
    "kalan boş GB'ları da eğitim için kullan" dedi): aynı A100'de TD20'nin yanında İKİ ek süreç — K20 (ön-kayıtlı kontrol) ve
    TD20b = TD20 tarifi, TEK fark ek rank 28 (eklenen 715.653.120 ağırlık; eğitilen pay %3,33). Kollar GPU'yu paylaşır → adım
    süresi büyür, sonuç değişmez (her süreç kendi RNG'si). TD20b yalnız TD20'nin bellek tepesi ölçülüp toplam (TD20 + K20 +
    TD20b tahmini + 10 GB pay) ≤ 80 GB ise başlatılır.
    KURAL-T181B (bilgi + güncel seçimi): Δb = AUC_D(TD20b) − AUC_D(TD20), aynı dallar. TD20b güncel adayı TD20'nin yerine YALNIZ
    KURAL-T181B DAHA_IYI ise VE E'de TD20b − TD20 > 0 ise geçer; o durumda KURAL-T181 ve KURAL-GÜNCEL TD20b için aynı eşiklerle
    sınanır. Başka her durumda aday TD20'dir (seçim D'de iki aday arasında → E tekrarı bu iyimserliğe karşı şarttır).
    Beklenti: Δb −0,003 … +0,003 (P17: parametre katkısı küçük).
    SIRA DEĞİŞİKLİĞİ (2026-12-10 ~20:55 yerel; TD20'nin yalnız eğitim kaybı/adım süresi görüldükten sonra, hiçbir değerlendirme
    sonucu görülmeden): TD20 A100-SXM4-40GB'ye düştü (22,4 GB kullanıyor; TD20b ~29 GB → yan yana sığmaz). TD20b, TD20 bitince
    AYNI A100'de koşulur (Colab terminalinde bekçi, TD20'nin `*_tamam` işaretini saklayarak hücrenin makineyi bırakmasını
    önler). Tarif, rank ve kurallar aynı. K20 T4'te A100 ızgarası öykünmesiyle koşuyor (BULGU-181-3).
  KAPI-0 DÜZELTMESİ — BULGU-181-2 (2026-12-10 ~20:20 yerel; SONUÇ GÖRÜLDÜKTEN SONRA — açıkça yazılır): ilk TD20 denemesi
    (A100-SXM4-80GB, 16:55 UTC) taban parmak izini GEÇTİ, KAPI-0'ı "en büyük |Δp| ≤ 1e-4" ölçütüyle GEÇEMEDİ ve tasarım gereği
    eğitimsiz durdu. Fark dağılımı (yerelde ölçüldü, `~/nihai_hist/tur181/td20_kapi0/`): D AUC 0,809754 ↔ TD19e2 0,809753,
    medyan |Δp| 0, 19.738/20.000 satır ≤ 1e-6, korelasyon 0,9999999994, 23 satır > 1e-4 (en çok 6,6e-4). Bu, GPU'nun
    belirlenimsiz toplamasının ve MoE yönlendirme sınırındaki token'ların izidir; model TD19'un kendisidir. Eşik belirlenimli
    CPU duman testine (1,5e-8) bakılarak seçilmişti — kusur ölçütte. Yeni ölçüt (`tur117_colab.kapi0`): ortalama |Δp| ≤ 1e-5
    VE %99'luk |Δp| ≤ 1e-4 VE korelasyon ≥ 0,99999 (yanlış taban hepsini birden bozar). Bu değişiklik hiçbir HÜKÜM kuralını,
    kolu ya da tarifi değiştirmez; yalnız teknik kimlik kapısıdır. Aynı denemenin E başlangıç tahmini (TD19e2'nin E'si) AUC
    0,810094 — yalnız E tabanı olarak not edildi.
  SINIR: tek tohum (43), tek epok; D P19'da TD19'un epok seçiminde DEĞİL yalnız raporda kullanıldı (seçim yok), yine de üçüncü
    kullanım → E taze tekrar olarak eklendi; E başka hisselerdir (genelleme sorusu, D ile aynı soru değil).

Kullanım:
  python -m research.tur181_27b_tamamla --asama sayim               # rank 4 → 4+ek: eğitilen parametre ve kayıt boyutu
  python -m research.tur181_27b_tamamla --asama e26                 # taze E'yi öğrenci biçimine çevir (~/nihai_hist/tur181/)
  python -m research.tur181_27b_tamamla --asama plan --bos-gb 230   # Drive kayıt aralığı
  python -m research.tur181_27b_tamamla --asama hukum --td20 <dizin> [--k20 <dizin>] --td19-d <p_ek_epok02.npy>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from nihai.console import ensure_utf8_stdout

HIST = Path.home() / "nihai_hist"
CIKTI = HIST / "tur181"
P18_DIZIN = HIST / "tur120" / "p18"
AGAC2 = HIST / "tur120" / "agac2"
KARNE = Path(__file__).resolve().parents[1] / "data" / "tur181_27b_karne.json"

TEMEL_RANK = 4
EK_RANK = 12
EK_TUZ = 1
EPOK = 3
ESIK = 0.003
TEKRAR = 2000
KAPI0_TOL = 1e-4
A100_BIRIM_SA = 6.73
KOL_SA = 2.5
E_ADI = "oynaklik_test20k_e26.npz"
D_ADI = "oynaklik_test20k_d26.npz"
VERI_ADI = "oynaklik_p18_26.npz"

T181_CIFT = "TD20-TD19e2"
T181E_CIFT = "TD20-K20"
T181B_CIFT = "TD20b-TD20"
T181B_ANA = "TD20b-TD19e2"
BILGI_CIFTLERI: tuple[str, ...] = ("K20-TD19e2", "T2-TD20", "TD20-T0", "TD20-LR", "T2-TD19e2", "T2-K20", "TD20b-K20",
                                   "T2-TD20b")


# --------------------------------------------------------------------------- sayım
def ek_sayim(ek_rank: int = EK_RANK, temel: int = TEMEL_RANK, f: int = 26) -> dict[str, Any]:
    """Ek katmanın eklediği eğitilebilir parametre ve kayıt boyutu — modeli `meta`da ŞEKİLDEN sayar (bellek ayırmaz).
    Ek katman yalnız V₂ ekler (U₂ sabit, kayda girmez) → eğitilebilir = sayım(rank = temel + ek)."""
    from research import tur117_tohumlu as H

    t0 = H.tohum_sayim(f=f, rank=temel)
    t1 = H.tohum_sayim(f=f, rank=temel + int(ek_rank))
    return {"toplam": t0["toplam"], "temel_rank": temel, "ek_rank": int(ek_rank),
            "egitilen_once": t0["egitilebilir"], "egitilen_sonra": t1["egitilebilir"],
            "ek_param": t1["egitilebilir"] - t0["egitilebilir"],
            "oran_once": round(t0["egitilebilir"] / t0["toplam"], 5), "oran_sonra": round(t1["egitilebilir"] / t1["toplam"], 5),
            "kayit_gb_once": t0["kayit_gb"], "kayit_gb_sonra": t1["kayit_gb"],
            "u_sabit_ek": t1["lora_u_sabit"] - t0["lora_u_sabit"]}


# --------------------------------------------------------------------------- taze E
def e26_kur(cikti: Path = CIKTI, agac2: Path = AGAC2) -> dict[str, Any]:
    """P18a'nın taze E kümesini (1.534 başka hisse, test dönemi) öğrencinin 26 sütunlu girdisine çevirir (`tur120_p18
    .ogrenci_girdisi`, D ile AYNI dönüşüm). Öğretmen/taban kolları için ağaçların kayıtlı E olasılıkları kopyalanır."""
    import pandas as pd

    from research import tur120_p18 as P18

    e = pd.read_parquet(agac2 / "testler" / "E.parquet")
    if "kripto" in e.columns and float(e["kripto"].abs().sum()) != 0.0:
        raise ValueError("E kümesinde kripto satırı var — hisse testi bekleniyordu")
    X = P18.ogrenci_girdisi(e)
    y = e["y"].to_numpy(float)
    if len(X) != len(y) or not set(np.unique(y)) <= {0.0, 1.0}:
        raise ValueError("E etiketleri ikili değil ya da satır sayısı uyuşmuyor")
    cikti.mkdir(parents=True, exist_ok=True)
    yol = cikti / E_ADI
    np.savez_compressed(yol, X=X, y=y, names=np.array(P18.OZL26), purge=np.array(0))
    kollar = {}
    for ad, dosya in (("T2", "A12_E.npy"), ("T0", "A0_118_E.npy")):
        p = np.load(agac2 / "olasilik" / dosya).astype(float)
        if len(p) != len(y):
            raise ValueError(f"{dosya}: {len(p)} satır ↔ E {len(y)}")
        np.save(cikti / f"{ad}_E.npy", p.astype(np.float32))
        kollar[ad] = round(_auc(y, p), 6)
    md5 = hashlib.md5(yol.read_bytes()).hexdigest()
    out = {"yol": str(yol), "n": int(len(y)), "taban": float(y.mean()), "sembol": int(e["sym"].nunique()),
           "ilk": str(e.index.min()), "son": str(e.index.max()), "md5": md5, "agac_auc": kollar}
    (cikti / "e26.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- bütçe / plan
def butce_plani(kalan_birim: float, birim_sa: float = A100_BIRIM_SA, kol_sa: float = KOL_SA) -> dict[str, Any]:
    """Ön-kayıtlı bütçe kuralı: ≥ 40 birim → iki kol paralel; 20–40 → önce TD20, K20 yalnız sonra kalan ≥ 20 ise;
    < 20 → koşu yok. Kol maliyeti = kol_sa · birim_sa (yalnız bilgi; karar eşikleri ön-kayıttaki sabit sayılardır)."""
    if not math.isfinite(kalan_birim) or kalan_birim < 0:
        raise ValueError(f"kalan birim sonlu ve ≥ 0 olmalı — {kalan_birim!r}")
    kol = round(kol_sa * birim_sa, 1)
    if kalan_birim >= 40:
        karar = "PARALEL"
    elif kalan_birim >= 20:
        karar = "ONCE_TD20"
    else:
        karar = "KOSU_YOK"
    return {"kalan": kalan_birim, "kol_birim": kol, "karar": karar}


def kayit_plani(bos_gb: float, sure_sa: float = 3.0) -> dict[str, Any]:
    """Drive kayıt aralığı (P19 kuralı, `tur120_p19.kayit_plani`) — TD20'nin kayıt boyutu ek sayımdan, K20'ninki TD19'dan."""
    from research import tur120_p19 as P19

    s = ek_sayim()
    td20_gb = round(1.2348 * s["egitilen_sonra"] / s["egitilen_once"], 2)    # TD19 kaydı 1,2348 GB / 189,7 M parametre
    return {"TD20": P19.kayit_plani(td20_gb, sure_sa, bos_gb), "K20": P19.kayit_plani(1.24, sure_sa, bos_gb),
            "td20_kayit_gb": td20_gb}


# --------------------------------------------------------------------------- hüküm
def _auc(y: np.ndarray, p: np.ndarray) -> float:
    from research.tur120_peta import auc_sirali

    return float(auc_sirali(np.asarray(y, dtype=float), np.asarray(p, dtype=float)))


def hukum_dali(fark: float, alt: float, esik: float = ESIK) -> str:
    """`tur120_p18.p18_hukmu` ile aynı dallar (KURAL-A2): DAHA_IYI · ESIT · GERIDE · BELIRSIZ · OLCULEMEDI."""
    if not np.isfinite(fark):
        return "OLCULEMEDI"
    if fark >= esik:
        return "DAHA_IYI" if (np.isfinite(alt) and alt > 0) else "BELIRSIZ"
    return "ESIT" if fark > -esik else "GERIDE"


def katki_dali(dal: str) -> str:
    """KURAL-T181E adları: DAHA_IYI → KATKI_VAR · ESIT → KATKI_YOK · GERIDE → ZARAR (öteki dallar aynen)."""
    return {"DAHA_IYI": "KATKI_VAR", "ESIT": "KATKI_YOK", "GERIDE": "ZARAR"}.get(dal, dal)


def guncel_model(dal: str, fark: float) -> str:
    """KURAL-GÜNCEL: DAHA_IYI → TD20 · ESIT ve fark ≥ 0 → TD20 · başka her durum → TD19 (TD20 aday olarak saklanır)."""
    if dal == "DAHA_IYI" or (dal == "ESIT" and np.isfinite(fark) and fark >= 0):
        return "TD20"
    return "TD19"


def _metrik(y: np.ndarray, p: np.ndarray, taban: float) -> dict[str, float]:
    bs, bs0 = float(np.mean((p - y) ** 2)), float(np.mean((taban - y) ** 2))
    return {"auc": _auc(y, p), "brier": bs, "bss": (1.0 - bs / bs0 if bs0 > 0 else float("nan")), "ort_p": float(np.mean(p))}


def kume_kiyasi(y: np.ndarray, kollar: dict[str, np.ndarray], ciftler: list[str], taban: float,
                tekrar: int = TEKRAR) -> dict[str, Any]:
    """Bir test kümesinde kolların ölçütleri + istenen çiftlerin eşleştirilmiş önyüklemesi (tohum 0). Kolu eksik çift atlanır
    (sonra kural OLCULEMEDI olur — eksik kol başka bir kıyasla doldurulmaz)."""
    from research.tur120_peta import eslestirilmis_onyukleme

    for ad, p in kollar.items():
        if len(p) != len(y):
            raise ValueError(f"{ad}: {len(p)} satır ↔ test {len(y)}")
        if not np.isfinite(p).all():
            raise ValueError(f"{ad}: sonlu olmayan olasılık")
    out: dict[str, Any] = {"n": int(len(y)), "taban_test": float(np.mean(y)), "taban_egitim": float(taban),
                           "kollar": {a: _metrik(y, p, taban) for a, p in kollar.items()}, "ciftler": {}}
    for c in ciftler:
        a, b = c.split("-", 1)
        if a in kollar and b in kollar:
            out["ciftler"][c] = eslestirilmis_onyukleme(y, kollar[a], kollar[b], tekrar)
    return out


def tdb_aday_mi(c_d: dict[str, Any], c_e: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """KURAL-T181B: TD20b güncel adayı TD20'nin yerine YALNIZ D'de TD20b − TD20 DAHA_IYI VE E'de fark > 0 ise geçer."""
    if T181B_CIFT not in c_d:
        return False, {"hukum": "OLCULEMEDI", "neden": f"{T181B_CIFT} çifti yok (TD20b koşulmadı)"}
    dal = hukum_dali(float(c_d[T181B_CIFT]["fark"]), float(c_d[T181B_CIFT]["alt"]))
    e_fark = c_e.get(T181B_CIFT, {}).get("fark")
    gecer = bool(dal == "DAHA_IYI" and e_fark is not None and np.isfinite(float(e_fark)) and float(e_fark) > 0)
    return gecer, {**c_d[T181B_CIFT], "hukum": dal, "e_fark": e_fark, "aday_degisir": gecer}


def hukum(kiyas_d: dict[str, Any], kiyas_e: dict[str, Any] | None) -> dict[str, Any]:
    """KURAL-T181B (aday), KURAL-T181 (D), KURAL-T181T (E), KURAL-T181E (TD20 − K20, D), KURAL-GÜNCEL. Çift yoksa kural
    OLCULEMEDI. Aday TD20'dir; TD20b yalnız KURAL-T181B ile (D DAHA_IYI + E'de pozitif) aday olur."""
    c = kiyas_d.get("ciftler", {})
    ce = (kiyas_e or {}).get("ciftler", {})
    out: dict[str, Any] = {}
    b_gecer, out["kural_t181b"] = tdb_aday_mi(c, ce)
    out["aday"] = "TD20b" if b_gecer else "TD20"
    ana = T181B_ANA if b_gecer else T181_CIFT
    if ana in c:
        f, al = float(c[ana]["fark"]), float(c[ana]["alt"])
        out["kural_t181"] = {**c[ana], "cift": ana, "hukum": hukum_dali(f, al)}
        g = guncel_model(out["kural_t181"]["hukum"], f)
        out["guncel_model"] = out["aday"] if g == "TD20" else "TD19"
    else:
        out["kural_t181"] = {"hukum": "OLCULEMEDI", "neden": f"{ana} çifti yok"}
        out["guncel_model"] = "TD19"
    if ana in ce:
        dal = hukum_dali(float(ce[ana]["fark"]), float(ce[ana]["alt"]))
        out["kural_t181t"] = {**ce[ana], "cift": ana, "dal": dal,
                              "hukum": "TEKRARLANDI" if dal == "DAHA_IYI" else f"TEKRARLANMADI_{dal}"}
    else:
        out["kural_t181t"] = {"hukum": "OLCULEMEDI", "neden": f"E'de {ana} çifti yok"}
    if T181E_CIFT in c:
        dal = hukum_dali(float(c[T181E_CIFT]["fark"]), float(c[T181E_CIFT]["alt"]))
        out["kural_t181e"] = {**c[T181E_CIFT], "dal": dal, "hukum": katki_dali(dal)}
    else:
        out["kural_t181e"] = {"hukum": "OLCULEMEDI", "neden": "K20 koşulmadı ya da çifti yok"}
    out["bilgi_d"] = {k: c[k] for k in (T181_CIFT, T181B_ANA, *BILGI_CIFTLERI) if k in c}
    out["bilgi_e"] = {k: ce[k] for k in (T181_CIFT, T181B_ANA, T181B_CIFT, T181E_CIFT, *BILGI_CIFTLERI) if k in ce}
    return out


def _lr_kolu(veri: Path, testler: dict[str, Path]) -> dict[str, np.ndarray]:
    """Cetvel: aynı eğitim satırlarında (doğrulama 0,1 dışarıda) lojistik regresyon, test başına olasılık."""
    from sklearn.linear_model import LogisticRegression

    from research import tur117_colab as C

    v = C.veri_yukle(str(veri), dogrulama=0.1)
    lr = LogisticRegression(max_iter=3000).fit(v["Xtr"], v["ytr"])
    out = {}
    for ad, yol in testler.items():
        z = np.load(yol, allow_pickle=False)
        out[ad] = lr.predict_proba((z["X"].astype(float) - v["mu"]) / v["sd"])[:, 1]
    return out


def kiyas_kur(td20: Path, k20: Path | None, td19_d: Path, cikti: Path = CIKTI, p18: Path = P18_DIZIN,
              tekrar: int = TEKRAR, lr: bool = True, td20b: Path | None = None) -> dict[str, Any]:
    """Kayıt dizinlerinden (Drive'dan indirilmiş `p_ek*` dosyaları) D ve E kıyasını ve hükmü kurar. TD19e2'nin E tahmini
    TD20'nin `p_ek2_baslangic.npy`'sidir (V₂ = 0 iken model TD19'un kendisi; KAPI-0 D'de bunu sınadı)."""
    zd = np.load(p18 / D_ADI, allow_pickle=False)
    ze = np.load(cikti / E_ADI, allow_pickle=False)
    yd, ye = zd["y"].astype(float), ze["y"].astype(float)
    taban = _egitim_tabani(p18 / VERI_ADI)          # BSS'nin sabit tahmini EĞİTİM taban oranı (döngüyle aynı)
    D: dict[str, np.ndarray] = {"TD19e2": np.load(td19_d).astype(float), "TD20": np.load(td20 / f"p_ek_epok{EPOK:02d}.npy"),
                                "T2": np.load(p18 / "T2_D" / "p_ek_epok01.npy"), "T0": np.load(p18 / "T0_D" / "p_ek_epok01.npy")}
    E: dict[str, np.ndarray] = {"TD19e2": np.load(td20 / "p_ek2_baslangic.npy"),
                                "TD20": np.load(td20 / f"p_ek2_epok{EPOK:02d}.npy"),
                                "T2": np.load(cikti / "T2_E.npy"), "T0": np.load(cikti / "T0_E.npy")}
    denetim: dict[str, Any] = {}
    td20_bas = td20 / "p_ek_baslangic.npy"
    if td20_bas.exists():
        denetim["kapi0_yerel_en_buyuk_fark"] = float(np.max(np.abs(np.load(td20_bas).astype(float) - D["TD19e2"])))
    if k20 is not None and (k20 / f"p_ek_epok{EPOK:02d}.npy").exists():
        D["K20"] = np.load(k20 / f"p_ek_epok{EPOK:02d}.npy")
        if (k20 / f"p_ek2_epok{EPOK:02d}.npy").exists():
            E["K20"] = np.load(k20 / f"p_ek2_epok{EPOK:02d}.npy")
        if (k20 / "p_ek2_baslangic.npy").exists():
            denetim["iki_vm_ayni_td19_E_en_buyuk_fark"] = float(np.max(np.abs(
                np.load(k20 / "p_ek2_baslangic.npy").astype(float) - E["TD19e2"].astype(float))))
    if td20b is not None and (td20b / f"p_ek_epok{EPOK:02d}.npy").exists():
        D["TD20b"] = np.load(td20b / f"p_ek_epok{EPOK:02d}.npy")
        if (td20b / f"p_ek2_epok{EPOK:02d}.npy").exists():
            E["TD20b"] = np.load(td20b / f"p_ek2_epok{EPOK:02d}.npy")
    if lr:
        p_lr = _lr_kolu(p18 / VERI_ADI, {"D": p18 / D_ADI, "E": cikti / E_ADI})
        D["LR"], E["LR"] = p_lr["D"], p_lr["E"]
    D = {k: np.asarray(v, dtype=float) for k, v in D.items()}
    E = {k: np.asarray(v, dtype=float) for k, v in E.items()}
    ciftler = [T181_CIFT, T181E_CIFT, T181B_CIFT, T181B_ANA, *BILGI_CIFTLERI]
    kd = kume_kiyasi(yd, D, ciftler, taban, tekrar)
    ke = kume_kiyasi(ye, E, ciftler, taban, tekrar)
    out = {"D": kd, "E": ke, "hukum": hukum(kd, ke), "denetim": denetim,
           "md5": {ad: hashlib.md5(np.asarray(p, dtype=np.float32).tobytes()).hexdigest()
                   for ad, p in {**{f"{k}_D": v for k, v in D.items()}, **{f"{k}_E": v for k, v in E.items()}}.items()}}
    cikti.mkdir(parents=True, exist_ok=True)
    (cikti / "kiyas_t181.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return out


def karne_yaz(kiyas: dict[str, Any], yol: Path = KARNE) -> dict[str, Any]:
    """Depoya girecek ÖZET karne (`data/tur181_27b_karne.json`): kurallar, kol başına AUC/BSS (D, E), tahmin md5'leri.
    Ham olasılıklar ve önyükleme ayrıntısı `~/nihai_hist/tur181/kiyas_t181.json`da kalır (depoya girmez)."""
    def _kume(k: dict[str, Any]) -> dict[str, Any]:
        return {"n": k["n"], "kollar": {a: {"auc": round(m["auc"], 6), "bss": round(m["bss"], 6)}
                                        for a, m in k["kollar"].items()},
                "ciftler": {c: {x: round(float(v[x]), 6) for x in ("fark", "alt", "ust") if x in v}
                            for c, v in k["ciftler"].items()}}
    h = kiyas["hukum"]
    karne = {"tur": 181, "aday": h["aday"], "guncel_model": h["guncel_model"],
             "kurallar": {ad: h[ad]["hukum"] for ad in ("kural_t181", "kural_t181t", "kural_t181e", "kural_t181b")},
             "D": _kume(kiyas["D"]), "E": _kume(kiyas["E"]), "denetim": kiyas.get("denetim", {}),
             "md5": kiyas.get("md5", {}), "esik": ESIK, "tekrar": TEKRAR}
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(karne, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    return karne


def _egitim_tabani(veri: Path) -> float:
    from research import tur117_colab as C

    return float(np.mean(C.veri_yukle(str(veri), dogrulama=0.1)["ytr"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--asama", required=True, choices=["sayim", "e26", "plan", "butce", "hukum"])
    ap.add_argument("--bos-gb", type=float, default=None)
    ap.add_argument("--kalan-birim", type=float, default=None)
    ap.add_argument("--td20", default=None)
    ap.add_argument("--k20", default=None)
    ap.add_argument("--td20b", default=None)
    ap.add_argument("--td19-d", default=None)
    ap.add_argument("--tekrar", type=int, default=TEKRAR)
    ap.add_argument("--karne", action="store_true", help="hüküm aşamasında data/tur181_27b_karne.json'u da yaz")
    a = ap.parse_args(argv)
    if a.asama == "sayim":
        r: dict[str, Any] = ek_sayim()
    elif a.asama == "e26":
        r = e26_kur()
    elif a.asama == "plan":
        if a.bos_gb is None:
            ap.error("--bos-gb gerekli (Drive boş kota, GB)")
        r = kayit_plani(a.bos_gb)
    elif a.asama == "butce":
        if a.kalan_birim is None:
            ap.error("--kalan-birim gerekli")
        r = butce_plani(a.kalan_birim)
    else:
        if not (a.td20 and a.td19_d):
            ap.error("--td20 ve --td19-d gerekli")
        kiyas = kiyas_kur(Path(a.td20), Path(a.k20) if a.k20 else None, Path(a.td19_d), tekrar=a.tekrar,
                          td20b=Path(a.td20b) if a.td20b else None)
        if a.karne:
            karne_yaz(kiyas)
        r = kiyas["hukum"]
    print(json.dumps(r, ensure_ascii=False, indent=1, default=float), flush=True)
    return 0


if __name__ == "__main__":
    ensure_utf8_stdout()
    raise SystemExit(main())
