"""Tur-120 P19 — TD18 TARİFİ A100'DE, İKİNCİ TOHUM, İKİ EPOK; KAYIT GOOGLE DRIVE'DA (bağlantı kopsa da kaybolmaz).

Neden: P18 — 27B öğrenci (26 bilgi + Ağaç-2 öğretmeni A12) D'de 0,8076, eski reçete 0,7814 (DAHA_IYI, +0,026); öğretmene
açık 0,0049 [0,0028, 0,0070]. Sınırlar: tek tohum, 1 epok, ve TD18'in ağırlıkları kayboldu (Colab VM1 iş bittikten sonra
boşta kalınca kesildi; ağırlıklar makinenin geçici diskindeydi). Kullanıcı kararı (2026-11-23): "A100 geçelim ve bağlantılar
kesilince silinme olmasın diye ona çözüm bul".

KALICILIK (bu turun altyapısı): `tur117_colab --kayit-dizini` Drive'daki bir klasördür → ara kayıtlar, epok sonu satır
olasılıkları (`p_ek_epok*.npy`) ve son kayıt Drive'a yazılır. Makine koparsa AYNI hücre yeni makinede yeniden koşulur, son
SAĞLAM kayıttan sürer. İki kusur kapatıldı: (1) Drive dosyaları ayrı ayrı ve sırasız yükler → makine yükleme bitmeden ölürse
`TAMAM`lı kayıt eksik/yarım dosyayla görünebilir; `tur117_colab.kayit_saglam` dosya boyutlarını meta'yla karşılaştırır,
`son_kayit` bozuğu atlayıp bir öncekinden sürer, `_buda` bozuğu siler ve sağlam kayıtları saymaz. (2) Silinen eski kayıtlar
Drive ÇÖP KUTUSUNA gider ve kotayı yemeye devam eder → kayıt aralığı `kayit_plani` ile boş kotaya göre seçilir. İş bitince
hücre `drive.flush_and_unmount()` (bekleyen yüklemeler biter) → bitiş işareti varsa `runtime.unassign()` (A100 boşta birim
yemez; ürünler zaten Drive'da).

EK ÖN-KAYIT — P19 (2026-11-23 ~15:50 yerel; P19'un hiçbir kolu koşulmadan. Görülenler: P18'in bütün sonuçları, Colab
hesabında 70,01 işlem birimi, T4 saatte ≈1,15 birim):
  Kol TD19 = TD18'in tarifi BİREBİR (veri `oynaklik_p18_26.npz`, öğretmen `ogretmen_p18_t2_26.npz` (A12, Platt'lı), `tera_tohum`,
    γ 0,1, ölçek gömme std 0,02, `--genis 1 --lr-genis 1e-2`, damıtma α 0,8, bs 128, lr 3,125e-5 / vektör, çıkış, gömme 1e-3,
    doğrulama 0,1, deterministik 0, test D `oynaklik_test20k_d26.npz`). DEĞİŞENLER: tohum 43 · Colab A100 · 2 epok · kayıt
    Drive'da (aralık `kayit_plani`). TD19e1 = epok 1 sonu D olasılıkları, TD19e2 = epok 2 sonu. Kanıt tavı (`kanit_tavi`) yalnız
    epok SIRASINA bağlı, toplam epoğa bağlı değil; LR çizelgesi yok → TD19e1, 1 epokluk koşuyla aynı tariftir.
  KURAL-P19 (hüküm): Δ2 = AUC_D(TD19e2) − AUC_D(TD19e1), eşleştirilmiş önyükleme (2.000 tekrar, tohum 0).
    Δ2 ≥ +0,003 VE %95 alt > 0 → DAHA_IYI ("ikinci epok işe yarıyor") · |Δ2| < 0,003 → ESIT · Δ2 ≤ −0,003 → GERIDE ·
    Δ2 ≥ +0,003 ama alt ≤ 0 → BELIRSIZ (`p18_hukmu` dalları).
  KURAL-P19R (tekrar): TD19e1 − TD18b aynı dallarla; DAHA_IYI → TEKRARLANDI ("P18 hükmü ikinci tohumda ve A100'de
    tekrarlandı"), başka her dal → TEKRARLANMADI_<dal>.
  KURAL-AÇIK: T2 − TD19e2 (öğretmene kalan açık): fark ≤ −0,003 VE üst < 0 → OGRETMENI_GECTI · |fark| < 0,002 VE %95 aralık
    0'ı içeriyor → KAPANDI · değilse ACIK.
  Bilgi: TD19e1 − TD18 (tohum + GPU oynaklığı birlikte) · TD19e2 − TD18 · TD19e2 − TD18b · TD19e2 − T0 · TD19e2 − LR.
  BEKLENTİ (dürüst): TD19e1 0,803 … 0,810 · Δ2 +0,000 … +0,006 (P12'de küçük veride 27B'nin 2. epoğu +0,0056; burada veri
    ≈10 kat ve damıtmalı → daha küçük) · T2 − TD19e2 +0,000 … +0,006.
  BÜTÇE: A100'ün saatlik birimi bağlanınca okunur; 2 epoğun öngörülen birimi (ilk 30 adımın medyanından) kalan birimin
    10 altını aşarsa koşu epok 1 bitince durdurulur → KURAL-P19 OLCULEMEDI, KURAL-P19R ölçülür.
  KESİNTİ: makine koparsa aynı hücre yeni bir A100'de yeniden koşulur ve son sağlam Drive kaydından sürer. `tera_tohum`
    tabanı GPU modeline bağlı (BULGU-120-4) → devam yalnız A100'de (kimlikteki `taban_parmak_izi` başka GPU'yu reddeder).
    Deterministik 0 → devam eden koşu kesintisizle bit-denk değildir; kesinti olursa rapora yazılır.
  SINIR: tek ek tohum; A100 tabanı T4'ünkünden farklı → TD19e1 − TD18 tohum ve GPU farkını birlikte taşır; D özgün 30 hisse.

P19 SONUCU (2026-11-23; `~/nihai_hist/tur120/p19.json`, A100, tohum 43; D 20.000 satır):
  TD19e1 0,8019 · TD19e2 0,8098 · TD18 0,8076 · TD18b 0,7814 · T2 0,8126 · T0 0,7845 · LR 0,7881.
  KURAL-P19: TD19e2 − TD19e1 = +0,0079 [+0,0062, +0,0096] → DAHA_IYI (beklenti +0,000…+0,006'nın üstünde) ·
  KURAL-P19R: TD19e1 − TD18b = +0,0205 [+0,0167, +0,0243] → TEKRARLANDI · KURAL-AÇIK: T2 − TD19e2 = +0,0028 [+0,0008, +0,0046]
  → ACIK. Bilgi: TD19e1 − TD18 −0,0057 (tohum + GPU) · TD19e2 − TD18 +0,0021 [+0,0008, +0,0034] (en iyi sinir ağı).
  Koşu 4 sa 20 dk, 12 ara kayıt Drive'a (≈6,5 sn), son kayıt `kayit_000001620` Drive'da tam; makine kendini bıraktı. İlk ara
  kayıtta Drive `TAMAM`/meta/rng'yi 1,2 GB'lık parçadan dakikalar önce yükledi (kayit_saglam'ın kapattığı kusurun canlı tanığı).

Kullanım:
  python -m research.tur120_p19 --asama plan --kayit-gb 1.23 --sure-sa 4.5 --bos-gb 12
  python -m research.tur120_p19 --asama hukum --kiyas ~/nihai_hist/tur120/p19/kiyas_p19.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from nihai.console import ensure_utf8_stdout
from research import tur120_p18 as P18

HIST = Path.home() / "nihai_hist" / "tur120"
CIKTI = HIST / "p19"
DRIVE_PAY = 0.8          # boş kotanın en çok bu kadarı kayıtlara (çöp kutusu dahil) ayrılır
EN_AZ_KAYIT_DK = 20.0    # daha sık kayıt adım süresine göre pahalı ve çöpü gereksiz doldurur
ACIK_ESIK = 0.002

P19_CIFT = "TD19e2-TD19e1"
P19R_CIFT = "TD19e1-TD18b"
ACIK_CIFT = "T2-TD19e2"
AF_CIFTLERI: tuple[str, ...] = ("TD19e1-TD18", "TD19e2-TD18", "TD19e2-TD18b", "TD19e2-T0", "TD19e2-LR")
CIFTLER: tuple[str, ...] = (P19_CIFT, P19R_CIFT, ACIK_CIFT, *AF_CIFTLERI)


def kayit_plani(kayit_gb: float, sure_sa: float, bos_gb: float, pay: float = DRIVE_PAY,
                en_az_dk: float = EN_AZ_KAYIT_DK) -> dict[str, Any]:
    """Drive'a kaç dakikada bir kayıt yazılacağı. Silinen eski kayıt Drive çöp kutusuna gider ve kotayı yemeye devam eder →
    koşu boyunca yazılan HER kayıt kotadan düşer. Yazılan kayıt sayısı n = ⌊süre / aralık⌋ + 1 (son kayıt) olmalı ve
    n · kayıt ≤ pay · boş. En az iki kayıt (bir ara + son) sığmıyorsa SIGMAZ: koşu Drive'a güvenemez."""
    if kayit_gb <= 0 or sure_sa <= 0 or not 0 < pay <= 1:
        raise ValueError(f"kayit_gb ve sure_sa > 0, pay (0, 1] olmalı — {kayit_gb!r}, {sure_sa!r}, {pay!r}")
    n_max = int(math.floor(pay * max(bos_gb, 0.0) / kayit_gb + 1e-9))
    sure_dk = sure_sa * 60.0
    if n_max < 2:
        return {"hukum": "SIGMAZ", "kayit_dk": None, "n_max": n_max, "bos_gb": bos_gb, "kayit_gb": kayit_gb,
                "gereken_gb": round(2 * kayit_gb / pay, 2)}
    # en SIK tam sayı aralık: ⌊süre/aralık⌋ ≤ n_max − 1 ⇔ aralık > süre / n_max
    aralik = max(float(en_az_dk), float(math.floor(sure_dk / n_max) + 1))
    n = int(math.floor(sure_dk / aralik + 1e-9)) + 1
    return {"hukum": "SIGAR", "kayit_dk": aralik, "kayit_sayisi": n, "drive_gb": round(n * kayit_gb, 2),
            "n_max": n_max, "en_cok_kayip_dk": aralik, "bos_gb": bos_gb, "kayit_gb": kayit_gb}


def acik_hukmu(fark: float, alt: float, ust: float, esik: float = P18.M.ESIK, kapandi: float = ACIK_ESIK) -> str:
    """KURAL-AÇIK (T2 − öğrenci): öğretmeni anlamlı geçtiyse OGRETMENI_GECTI, açık küçük ve sıfırdan ayırt edilemiyorsa
    KAPANDI, değilse ACIK. Sayı değilse OLCULEMEDI."""
    if not all(math.isfinite(x) for x in (fark, alt, ust)):
        return "OLCULEMEDI"
    if fark <= -esik and ust < 0:
        return "OGRETMENI_GECTI"
    if abs(fark) < kapandi and alt <= 0 <= ust:
        return "KAPANDI"
    return "ACIK"


def hukum(kiyas: dict[str, Any]) -> dict[str, Any]:
    """`tur120_peta --asama kiyas` çıktısından KURAL-P19, KURAL-P19R, KURAL-AÇIK ve bilgi çiftleri. Gereken çift yoksa o
    kural OLCULEMEDI (eksik kol başka bir kıyasla doldurulmaz)."""
    c = kiyas.get("ciftler", {})
    out: dict[str, Any] = {"auc": {k: v["auc"] for k, v in kiyas.get("kollar", {}).items()},
                           "af": {k: c[k] for k in AF_CIFTLERI if k in c},
                           "n": kiyas.get("n"), "taban_test": kiyas.get("taban_test")}
    if P19_CIFT in c:
        out["kural_p19"] = {**c[P19_CIFT], "hukum": P18.p18_hukmu(float(c[P19_CIFT]["fark"]), float(c[P19_CIFT]["alt"]))}
    else:
        out["kural_p19"] = {"hukum": "OLCULEMEDI", "neden": f"{P19_CIFT} çifti yok"}
    if P19R_CIFT in c:
        dal = P18.p18_hukmu(float(c[P19R_CIFT]["fark"]), float(c[P19R_CIFT]["alt"]))
        out["kural_p19r"] = {**c[P19R_CIFT], "dal": dal,
                             "hukum": "TEKRARLANDI" if dal == "DAHA_IYI" else f"TEKRARLANMADI_{dal}"}
    else:
        out["kural_p19r"] = {"hukum": "OLCULEMEDI", "neden": f"{P19R_CIFT} çifti yok"}
    if ACIK_CIFT in c:
        a = c[ACIK_CIFT]
        out["kural_acik"] = {**a, "hukum": acik_hukmu(float(a["fark"]), float(a["alt"]), float(a["ust"]))}
    else:
        out["kural_acik"] = {"hukum": "OLCULEMEDI", "neden": f"{ACIK_CIFT} çifti yok"}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--asama", choices=["plan", "hukum"], required=True)
    ap.add_argument("--kayit-gb", type=float, default=1.23)
    ap.add_argument("--sure-sa", type=float, default=4.5)
    ap.add_argument("--bos-gb", type=float, default=None)
    ap.add_argument("--kiyas", default=str(CIKTI / "kiyas_p19.json"))
    a = ap.parse_args(argv)
    if a.asama == "plan":
        if a.bos_gb is None:
            ap.error("--bos-gb gerekli (Drive'daki boş kota, GB)")
        r = kayit_plani(a.kayit_gb, a.sure_sa, a.bos_gb)
    else:
        r = hukum(json.loads(Path(a.kiyas).read_text(encoding="utf-8")))
        (HIST / "p19.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
