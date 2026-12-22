"""Tur-117 — TERA'yı (27,2 milyar) ÜCRETSİZ Google Colab'da 10-12 saatlik döngülerle eğitmek: fizibilite +
devam ettirilebilir eğitim döngüsü.

Soru (kullanıcı, 2026-11-07, /goal): "projedeki yaklaşık 27B'lik AI'ı Google Colab üzerinden eğitsek nasıl olur;
10-12 saatlik döngülerle (12 saat sınırı)". Ek: "Colab'ın ÜCRETSİZ versiyonu için dedim, şu an para veremem".

ÖN-KAYIT (2026-11-07, Colab'da HİÇBİR ölçüm yapılmadan ÖNCE yazıldı):
  K1 — bellek (`plan`): doğrulanmış reçetenin (fp32 ağırlık + `factored_momentum`; Tur-114 H1D, Tur-115 H7)
       en tutumlu yerleşimi "geri yayılım içinde optimizatör"dür (Tur-116; gradyan tamponu yok, ≈6 bayt/
       parametre). Tam TERA'nın bu yerleşimdeki eğitim durumu ücretsiz Colab'ın GPU'suna (T4, 15 GiB) — ve
       ücretli katmanların en büyüğüne (G4, 96 GiB) — sığmazsa hüküm `TAM_TERA_SIGMAZ`: "27,2 milyar Colab'da
       doğrulanmış reçeteyle eğitilemez"; araç ölçeği sığan en büyük yapılandırmaya indirir.
  K2 — devam (`kosu`): kesintili eğitim (k adım → kayıt → YENİ model/optimizatörle devam) kesintisiz eğitimle
       CPU'da BİT-DENK (ağırlık, optimizatör durumu, geçmiş) — iki yerleşimde de. Geçmezse araca "devam
       ettirilebilir" denmez.
  K3 — Colab ölçümü (`donanim`/`olc`, yalnız kullanıcı izniyle): planlayıcının tepe bellek tahmini ölçülenin
       ±%25'i içindeyse plan tablosu "ölçüme dayalı" sayılır; değilse rapora iki sayı birlikte yazılır.
  Hiçbiri KENAR iddiası değildir (ACI DERS #5): gerçek veride beceri yok (Tur-107, Tur-114 H3/H6) ve tam boyutta
  reçete henüz öğrenmedi (Tur-116 H9 ara sonucu: tam MEGA'da factored_momentum AUC 0,526, Bayes 0,839).

Kullanım (yerelde):
  python -m research.tur117_colab --asama plan [--f 25] [--bs 64]
  python -m research.tur117_colab --asama paket [--veri-csv data/meta_dataset_live_1m_2026-09-23b.csv]
  python -m research.tur117_colab --asama defter
Kullanım (Colab'da, paket açıldıktan sonra):
  python -m research.tur117_colab --asama donanim --kayit-dizini /content/drive/MyDrive/nihai_colab/kayit
  python -m research.tur117_colab --asama olc --yapi mega --bs 64 --adim 6
  python -m research.tur117_colab --asama kosu --yapi mega --veri sentetik --kayit-dizini <Drive> --sure-saat 10.5
Ara sonuçlar ~/nihai_hist/tur117/, karne data/tur117_colab_karne.json.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import inspect
import io
import json
import math
import os
import shutil
import sys
import time
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from nihai.ai import neural  # noqa: E402
from nihai.console import ensure_utf8_stdout  # noqa: E402
from research import tur117_tohumlu as H  # noqa: E402
from research import tur120_peta as P  # noqa: E402

torch = neural.torch
OUT = Path.home() / "nihai_hist" / "tur117"
KARNE = REPO / "data" / "tur117_colab_karne.json"
DEFTER = REPO / "research" / "colab_tur117_dongu.ipynb"

# --------------------------------------------------------------------------- donanım varsayımları
# Colab'ın sunduğu GPU'lar (Colab sürüm notları, 2026-11-07 tarayıcıdan okundu: G4 = RTX PRO 6000 96 GB
# 2026-03-25, H100 2026-01-20, yüksek-RAM A100 2025-10-14; T4/L4 eskiden beri). Kapasite GiB (ikili, kartın
# fiziksel belleği). KULLANILABİLİR = kapasite·0,94 − 0,6 GiB (CUDA bağlamı + ayırıcı parçalanması) — VARSAYIM;
# `donanim` aşaması Colab'da `torch.cuda.mem_get_info` ile ÖLÇÜP yerine koyar. ÜCRETSİZ katmanda yalnız T4 var.
COLAB_GPU_GIB: dict[str, float] = {"T4": 15.0, "L4": 22.5, "A100-40": 40.0, "A100-80": 80.0,
                                   "H100": 80.0, "G4": 96.0}
UCRETSIZ_GPU = "T4"
# Ücretsiz katman (Colab SSS/üçüncü taraf, ÖLÇÜLMEDİ): ~12,7 GB ana bellek, Drive 15 GB (Gmail/Fotoğraflar ile
# ortak), oturum en çok ~12 saat, ~90 dk etkileşimsiz kalınca kopma, GPU garantisi yok.
UCRETSIZ_RAM_GB = 12.7
UCRETSIZ_DRIVE_GB = 15.0
GPU_PAY = 0.94
GPU_SABIT_GIB = 0.6
GIB = 1024 ** 3

# Gerçek veri (Tur-107/114): 282M'nin eğitim CSV'si ve 10 yıllık aday kümesi.
VERI_SATIR: dict[str, int] = {"canli_csv_16k": 16_198, "aday_10yil_338k": 338_110,
                              "hist_2y_1m_1_97m": 1_969_661}   # Tur-94 seti (~/nihai_hist)
OZELLIK_SAYISI = 25          # `nihai.signals.meta_features.FEATURE_NAMES` (2026-11-07 sayıldı)

# Yapılandırmalar: (tier, kurucu geçersiz kılmaları). "tera_e256" TAM TERA'dır (27,2 milyar, f=96).
TERA_UZMAN: tuple[int, ...] = (256, 192, 160, 128, 96, 64, 32)
MINI: dict[str, Any] = dict(d_model=32, n_blocks=2, n_heads=2, expert_ffn=16, n_routed=8, top_k=2,
                            shared_ffn=32, fusion_hidden=64)


def _yapilar() -> dict[str, tuple[str, dict[str, Any]]]:
    d: dict[str, tuple[str, dict[str, Any]]] = {
        "mega": ("quant_transformer_mega", {"grouped_experts": True}),
        "giga": ("quant_transformer_giga", {"grouped_experts": True}),
    }
    for e in TERA_UZMAN:
        d[f"tera_e{e}"] = ("quant_transformer_tera", {"n_routed": e})
    # Ücretsiz T4 için TERA ŞEKİLLİ küçük üyeler (aynı sınıf/yerleşim, dar ve sığ): d=1024, 16 blok.
    for e in (64, 32):
        d[f"tera_d1024_e{e}"] = ("quant_transformer_tera",
                                 {"d_model": 1024, "n_blocks": 16, "n_heads": 8, "n_routed": e,
                                  "shared_ffn": 2048, "fusion_hidden": 2048})
    d["tera_mini"] = ("quant_transformer_tera", dict(MINI))
    # 27,2 milyarlık TERA'nın GERÇEK boyutlu TEK bloğu (d=2048, 256 uzman top-8, paylaşımlı 4096) + gövde dışı
    # katmanlar: tam model hiçbir ücretsiz belleğe sığmadığı için blok başına eğitim maliyeti bununla ölçülür.
    d["tera_tek_blok"] = ("quant_transformer_tera", {"n_blocks": 1})
    # Tur-117b: TAM 27B, büyük ağırlıklar tohumdan yeniden üretilir + düşük ranklı eğitim (`tur117_tohumlu`).
    d["tera_tohum"] = ("quant_transformer_tera", {})
    d["tera_mini_tohum"] = ("quant_transformer_tera", dict(H.MINI))
    # TERA'nın GERÇEK genişliği (d=2048, uzman 512, paylaşımlı 4096) ama 2 blok / 32 uzman: tam ölçeğin lr
    # davranışını yerel 8 GB kartta sınamak için vekil (Tur-117b T5c öncesi).
    d["tera_genis_tohum"] = ("quant_transformer_tera", {"n_blocks": 2, "n_routed": 32})
    # Tur-120: TAM 104,6 milyarlık PETA, tohumlu-2 yerleşiminde (`tur120_peta`): taban anahtarlı sayaç üretecinden,
    # yalnız yük alan uzmanlar üretilir, düşük ranklı yan yol eğitilir. `*_tohum2` = aynı yerleşimde TERA (kıyas kolu).
    d["peta_tohum"] = ("quant_transformer_peta", {})
    d["peta_mini_tohum"] = ("quant_transformer_peta", dict(P.MINI))
    d["peta_tani_tohum"] = ("quant_transformer_peta", dict(P.TANI))
    d["tera_tohum2"] = ("quant_transformer_tera", {})
    d["tera_mini_tohum2"] = ("quant_transformer_tera", dict(H.MINI))
    d["tera_tani_tohum2"] = ("quant_transformer_tera", {**P.TANI, "n_routed": 256})
    # Tur-120 P11: tohumlu-2 + Tur-117b'nin uyarlayıcı düzeni (`uyarlayici="eski"`); taban, üreteç ve gönderim aynı.
    d["peta_tohum_eski"] = ("quant_transformer_peta", {})
    d["tera_tohum2_eski"] = ("quant_transformer_tera", {})
    d["peta_mini_tohum_eski"] = ("quant_transformer_peta", dict(P.MINI))
    d["tera_mini_tohum2_eski"] = ("quant_transformer_tera", dict(H.MINI))
    # Tur-120 P13: eski kipin tanı kopyaları (dar gövde d=384, 8 blok; gerçek uzman havuzu) — yerel CPU ön-sınaması.
    d["peta_tani_tohum_eski"] = ("quant_transformer_peta", dict(P.TANI))
    d["tera_tani_tohum2_eski"] = ("quant_transformer_tera", {**P.TANI, "n_routed": 256})
    return d


YAPILAR = _yapilar()
# Tohumlu-2 yapılar (Tur-120): rank.
TOHUM2_YAPILARI: dict[str, int] = {y: P.RANK for y in ("peta_tohum", "peta_mini_tohum", "peta_tani_tohum",
                                                       "tera_tohum2", "tera_mini_tohum2", "tera_tani_tohum2",
                                                       "peta_tohum_eski", "tera_tohum2_eski", "peta_mini_tohum_eski",
                                                       "tera_mini_tohum2_eski", "peta_tani_tohum_eski",
                                                       "tera_tani_tohum2_eski")}


def uyarlayici_kipi(yapi: str) -> str:
    """Tohumlu-2 yapısının uyarlayıcı düzeni: adı `_eski` ile bitenler Tur-117b düzenini kullanır."""
    return "eski" if yapi.endswith("_eski") else "cikis"
# Planlayıcının aday kümesine GİRMEYEN ölçüm/test yapılandırmaları.
OLCUM_YAPILARI = frozenset({"tera_mini", "tera_tek_blok", "tera_tohum", "tera_mini_tohum", "tera_genis_tohum",
                            *TOHUM2_YAPILARI})
# Tohumlu (taban tohumdan + LoRA) yapılar: (rank, eşik).
TOHUM_YAPILARI: dict[str, tuple[int, int]] = {"tera_tohum": (H.RANK, H.ESIK), "tera_mini_tohum": (H.RANK, H.MINI_ESIK),
                                              "tera_genis_tohum": (H.RANK, H.ESIK)}
TERA_BLOK = 32
YERLESIMLER: tuple[str, ...] = ("geri_yayilim", "standart")
TAMAM = "TAMAM"
GUVENLIK_SN = 120.0
VARSAYILAN_YAZMA_HIZI = 40e6   # bayt/sn — Drive FUSE için temkinli varsayım; ilk kayıttan sonra ölçülür


def _yaz(ad: str, obj: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{ad}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def _oku(ad: str) -> Any:
    p = OUT / f"{ad}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _gb(b: float) -> float:
    return round(float(b) / 1e9, 2)


def yapi_tier_ov(yapi: str) -> tuple[str, dict[str, Any]]:
    return YAPILAR[yapi]


def kullanilabilir_gb(gib: float) -> float:
    """Kart kapasitesi (GiB) → eğitime kalan bellek (GB, 1e9). Varsayım; Colab'da ölçülür."""
    return (gib * GPU_PAY - GPU_SABIT_GIB) * GIB / 1e9


# --------------------------------------------------------------------------- sayım + bellek modeli
def _kurucu(tier: str, ov: dict[str, Any]) -> dict[str, Any]:
    """Sınıfın kurucu varsayılanları + geçersiz kılmalar (tek doğruluk kaynağı: `inspect.signature`)."""
    sig = inspect.signature(neural._tier_class(tier).__init__).parameters
    d = {k: v.default for k, v in sig.items() if v.default is not inspect.Parameter.empty}
    d.update(ov)
    return d


def sayim(yapi: str, f: int = OZELLIK_SAYISI) -> dict[str, Any]:
    """`meta` aygıtında kur → parametre sayıları ve optimizatör durumunun ŞEKİL bazlı bayt dökümü."""
    tier, ov = YAPILAR[yapi]
    names = [f"f{i}" for i in range(f)]
    with torch.device("meta"):
        m = neural._tier_class(tier)(names, **ov)
    toplam = matris = vektor = faktor = en_buyuk = 0
    for p in m.parameters():
        n = int(p.numel())
        toplam += n
        en_buyuk = max(en_buyuk, n)
        if p.ndim >= 2:
            matris += n
            faktor += math.prod(p.shape[:-1]) + math.prod(p.shape[:-2]) * int(p.shape[-1])
        else:
            vektor += n
    uzman = sum(int(p.numel()) for mod in m.modules() if isinstance(mod, neural._GroupedSwiGLU)
                for p in mod.parameters())
    kur = _kurucu(tier, ov)
    e, k = int(kur.get("n_routed", 1)), int(kur.get("top_k", 1))
    if uzman == 0:   # liste düzeni (gruplu değil) — uzman listesi ModuleList'te
        uzman = sum(int(p.numel()) for ad, p in m.named_parameters() if ".experts." in ad)
    aktif = toplam - int(uzman * (1.0 - k / max(e, 1)))
    return {"yapi": yapi, "tier": tier, "f": f, "toplam": toplam, "aktif": aktif, "matris": matris,
            "vektor": vektor, "faktor": faktor, "en_buyuk": en_buyuk, "uzman": uzman,
            "boyut": {a: kur.get(a) for a in ("d_model", "n_blocks", "n_heads", "expert_ffn", "n_routed",
                                              "top_k", "shared_ffn")}}


def aktivasyon_bayt(s: dict[str, Any], bs: int, amp: bool) -> float:
    """Gradyan noktalamalı eğitimin aktivasyon belleği — KABA TAHMİN (Colab'da `olc` ölçer).
    Saklanan: blok girişleri L·N·d (fp32). Bir bloğun yeniden hesaplama çalışma kümesi: dikkat (≈10·N·d +
    3·B·H·T²), yönlendirici (4·N·E), gruplu uzman tamponu (dolgu payı 2 × N·k satır × (2d + 3h)), paylaşımlı
    uzman (3·N·S); ileri + geri aynı anda → ×2. N = B·T, T = f + 4 ([CLS] + 3 [SCALE] + f)."""
    b = s["boyut"]
    d, L, H = int(b["d_model"]), int(b["n_blocks"]), int(b["n_heads"])
    E, k, h, S = int(b["n_routed"]), int(b["top_k"]), int(b["expert_ffn"]), int(b["shared_ffn"])
    T = int(s["f"]) + 4
    N = bs * T
    bayt = 2 if amp else 4
    saklanan = 4.0 * L * N * d
    blok = bayt * (10.0 * N * d + 3.0 * bs * H * T * T + 4.0 * N * E + 2.0 * N * k * (2 * d + 3 * h)
                   + 3.0 * N * S)
    return saklanan + 2.0 * blok


def bellek(s: dict[str, Any], yerlesim: str, bs: int = 64, amp: bool = False) -> dict[str, float]:
    """Eğitim belleği (GB). `geri_yayilim`: Tur-116 yerleşimi (gradyan anında tüketilir, kırpma YOK);
    `standart`: `fit` yerleşimi (tam gradyan tamponu + küresel norm kırpması 1,0)."""
    if yerlesim not in YERLESIMLER:
        raise ValueError(f"yerleşim {yerlesim!r} ({'|'.join(YERLESIMLER)})")
    agirlik = 4.0 * s["toplam"]
    momentum = 2.0 * s["matris"]
    faktor = 4.0 * s["faktor"]
    adamw = 8.0 * s["vektor"]
    # optimizatör adımının fp32 geçicileri (grad², v, u, m32) EN BÜYÜK tensör için
    gecici = 16.0 * s["en_buyuk"]
    grad = 4.0 * s["toplam"] if yerlesim == "standart" else 2 * 4.0 * s["en_buyuk"]
    akt = aktivasyon_bayt(s, bs, amp)
    parcalar = {"agirlik": agirlik, "momentum": momentum, "faktor": faktor, "adamw": adamw,
                "gecici": gecici, "grad": grad, "aktivasyon": akt}
    out = {k: _gb(v) for k, v in parcalar.items()}
    out["toplam"] = _gb(sum(parcalar.values()))
    out["kayit"] = _gb(agirlik + momentum + faktor + adamw)   # devam için diske yazılan durum
    return out


def en_buyuk_sigan(sayimlar: dict[str, dict[str, Any]], butce_gb: float, yerlesim: str, bs: int,
                   amp: bool, kayit_tavan_gb: float | None = None) -> dict[str, Any] | None:
    """Bütçeye (ve istenirse kayıt boyutu tavanına) sığan EN ÇOK parametreli yapılandırma."""
    aday = []
    for y, s in sayimlar.items():
        b = bellek(s, yerlesim, bs, amp)
        if b["toplam"] <= butce_gb and (kayit_tavan_gb is None or b["kayit"] <= kayit_tavan_gb):
            aday.append((s["toplam"], y, b))
    if not aday:
        return None
    n, y, b = max(aday)
    return {"yapi": y, "toplam": n, "aktif": sayimlar[y]["aktif"], "bellek_gb": b["toplam"],
            "kayit_gb": b["kayit"]}


def plan(f: int = OZELLIK_SAYISI, bs: int = 64) -> dict[str, Any]:
    from nihai.ai.models import recommend_tier

    sayimlar = {y: sayim(y, f) for y in YAPILAR if y not in OLCUM_YAPILARI}
    tablo = {}
    for y, s in sayimlar.items():
        tablo[y] = {"toplam": s["toplam"], "aktif": s["aktif"], "boyut": s["boyut"],
                    **{yer: bellek(s, yer, bs, amp=True) for yer in YERLESIMLER}}
    gpu = {}
    for ad, gib in COLAB_GPU_GIB.items():
        butce = kullanilabilir_gb(gib)
        amp = ad != "T4"          # T4'te bf16 tensör çekirdeği yok (sm75) → fp32 hesap
        kayit_tavan = UCRETSIZ_DRIVE_GB if ad == UCRETSIZ_GPU else None
        gpu[ad] = {"kapasite_gib": gib, "butce_gb": round(butce, 1), "amp": amp,
                   **{yer: en_buyuk_sigan(sayimlar, butce, yer, bs, amp) for yer in YERLESIMLER}}
        if kayit_tavan is not None:
            # ücretsiz Drive 15 GB: iki kayıt (biri yazılırken diğeri sağlam) → kayıt ≤ 7,5 GB
            gpu[ad]["drive_15gb_iki_kayit"] = {
                yer: en_buyuk_sigan(sayimlar, butce, yer, bs, amp, kayit_tavan / 2) for yer in YERLESIMLER}
    tam = sayimlar["tera_e256"]
    P, Pm = tam["toplam"], tam["matris"]
    akt = aktivasyon_bayt(tam, bs, True)
    tam_yerlesim = {
        "dogrulanmis_geri_yayilim": bellek(tam, "geri_yayilim", bs, True)["toplam"],
        "dogrulanmis_standart": bellek(tam, "standart", bs, True)["toplam"],
        # Aşağıdakiler DOĞRULANMAMIŞ reçetelerdir (yalnız bellek aritmetiği):
        "bf16_agirlik_bf16_momentum_ana_kopyasiz": _gb(2 * P + 2 * Pm + akt),
        "bf16_agirlik_8bit_momentum": _gb(2 * P + 1 * Pm + akt),
        "bf16_agirlik_momentumsuz": _gb(2 * P + akt),
        "yalniz_bf16_agirlik_cikarim": _gb(2 * P),
    }
    en_buyuk_gpu = max(kullanilabilir_gb(g) for g in COLAB_GPU_GIB.values())
    t4 = kullanilabilir_gb(COLAB_GPU_GIB[UCRETSIZ_GPU])
    veri = {ad: {"satir": n, "onerilen_basamak": recommend_tier(n, OZELLIK_SAYISI, allow_neural=True),
                 "tam_tera_param_satir_basina": round(P / n)} for ad, n in VERI_SATIR.items()}
    karne = {
        "tarih": "2026-11-07", "tur": 117, "f": f, "bs": bs, "tablo": tablo, "gpu": gpu,
        "tam_tera": {"toplam": P, "aktif": tam["aktif"], "matris": Pm, "yerlesim_gb": tam_yerlesim,
                     "kayit_gb": bellek(tam, "geri_yayilim", bs, True)["kayit"],
                     "t4_butce_gb": round(t4, 1), "en_buyuk_colab_butce_gb": round(en_buyuk_gpu, 1)},
        "veri": veri,
        "K1_hukum": ("TAM_TERA_SIGMAZ" if tam_yerlesim["dogrulanmis_geri_yayilim"] > en_buyuk_gpu
                     else "TAM_TERA_SIGAR"),
        "K1_ucretsiz_hukum": ("TAM_TERA_SIGMAZ" if tam_yerlesim["dogrulanmis_geri_yayilim"] > t4
                              else "TAM_TERA_SIGAR"),
    }
    _yaz("plan", karne)
    return karne


def _plan_yazdir(k: dict[str, Any]) -> None:
    print(f"K1 (tüm Colab): {k['K1_hukum']} · ücretsiz T4: {k['K1_ucretsiz_hukum']}")
    t = k["tam_tera"]
    print(f"tam TERA {t['toplam']:,} param · T4 bütçesi {t['t4_butce_gb']} GB · en büyük Colab "
          f"{t['en_buyuk_colab_butce_gb']} GB · kayıt {t['kayit_gb']} GB")
    for ad, v in t["yerlesim_gb"].items():
        print(f"   {ad:45s} {v:8.1f} GB")
    print("yapı                 toplam(milyar) aktif  geri_yayılım  standart  kayıt")
    for y, r in k["tablo"].items():
        print(f"  {y:18s} {r['toplam'] / 1e9:8.2f} {r['aktif'] / 1e9:8.2f} {r['geri_yayilim']['toplam']:10.1f}"
              f" {r['standart']['toplam']:9.1f} {r['geri_yayilim']['kayit']:7.1f}")
    for ad, g in k["gpu"].items():
        sat = {yer: (g[yer]["yapi"] if g[yer] else "-") for yer in YERLESIMLER}
        print(f"  {ad:8s} bütçe {g['butce_gb']:6.1f} GB → {sat}"
              + (f" · Drive-15GB: {[(v or {}).get('yapi') for v in g['drive_15gb_iki_kayit'].values()]}"
                 if "drive_15gb_iki_kayit" in g else ""))
    for ad, v in k["veri"].items():
        print(f"  veri {ad}: {v}")


# --------------------------------------------------------------------------- model + optimizatör
def _amp_uygun(dev: Any) -> bool:
    """bf16 autocast YALNIZ sm80+ (A100/L4/H100/G4). T4 (sm75) bf16'yı öykünür → fp32'den yavaş."""
    return bool(dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8)


def model_kur(yapi: str, names: list[str], tohum: int, dev: Any) -> Any:
    tier, ov = YAPILAR[yapi]
    # Doğrudan hedef aygıtta kur: 2 milyarlık modelin fp32 kopyası ücretsiz Colab'ın 12,7 GB RAM'ine sığmaz.
    if yapi in TOHUM_YAPILARI:
        rank, esik = TOHUM_YAPILARI[yapi]
        return H.tohumlu_model(tier, ov, names, tohum, dev, rank=rank, esik=esik)
    if yapi in TOHUM2_YAPILARI:
        return P.tohumlu2_model(tier, ov, names, tohum, dev, rank=TOHUM2_YAPILARI[yapi],
                                uyarlayici=uyarlayici_kipi(yapi))
    with torch.device(dev):
        model = neural._build_torch_model(tier, names, tohum, **ov)
    model.grad_checkpoint = True
    model.train()
    return model


def gamma_doldur(model: Any, deger: float) -> int:
    """Tüm LayerScale γ'larını `deger` ile doldurur (Tur-117b T8). Tohumlu tabanda γ 1e-4 başlarsa donuk rastgele
    blokların katkısı [CLS]'e neredeyse ulaşmaz ve çıktı örnekten örneğe değişmez; dolan tensör sayısını döndürür."""
    n = 0
    with torch.no_grad():
        for ad, p in model.named_parameters():
            if ad.endswith("gamma"):
                p.fill_(deger)
                n += 1
    return n


def cikis_katmanlari(model: Any) -> set[str]:
    """Her `*_head` modülünün SON doğrusal katmanının ağırlık adı. Bu katmanın fan_in'i (başlık gizli genişliği) model
    genişliğiyle büyümez → genişlik ölçeklemesi (lr·√(d_küçük/d_büyük)) ona uygulanmamalı (Tur-117b T7 teşhisi)."""
    adlar: set[str] = set()
    for mad, m in model.named_modules():
        if not mad.split(".")[-1].endswith("_head"):
            continue
        son = None
        for alt, mm in m.named_modules():
            if isinstance(mm, torch.nn.Linear):
                son = alt
        if son is not None:
            adlar.add(f"{mad}.{son}.weight")
    return adlar


_GOMME_KOK: tuple[str, ...] = ("cls_token", "scale_tokens", "pos_embed")
_GRUP_SAPMA: tuple[str, ...] = ("b_gate", "b_up", "b_down")


def gomme_katmanlari(model: Any) -> set[str]:
    """≥2-B olup fan_in'i model genişliğiyle BÜYÜMEYEN tensörler (Tur-119 BULGU-119-3): girdi/gömme katmanı (tokenizer'ın
    tümü, [CLS], [SCALE], konum gömmesi) ve gruplu uzman SAPMALARI ((E,h)/(E,d) — iki boyutlu ama sapma). μP (Adam) bunlara
    genişlikten bağımsız lr der; boyut sayısına bakan ayrım onları gizli matris sayıp lr'yi 1/genişlik ile küçültüyordu
    (T9'un "bilinen sapma"sı: tam TERA'da 32 kat küçük → bir döngüde girdi katmanı yerinden oynamıyordu)."""
    adlar: set[str] = set()
    for ad, p in model.named_parameters():
        if p.ndim >= 2 and (ad.startswith("tokenizer.") or ad in _GOMME_KOK
                            or ad.split(".")[-1].endswith(_GRUP_SAPMA)):
            adlar.add(ad)
    return adlar


def olcek_gommesi_ayarla(model: Any, std: float) -> int:
    """`scale_type_embed`i `std` ölçeğine çeker (Tur-119 BULGU-119-2). `nn.Embedding` varsayılanı N(0,1) ile kurulur; öteki
    bütün gömmeler 0,02'dir ve bütün özelliklerin ölçek kimliği aynıdır (öneksiz = 0) → AYNI vektör her özellik token'ına
    eklenir ve token enerjisinin %99,65'ini tek başına taşır (tam TERA genişliğinde ölçüldü; örneğe bağlı pay %0,018).
    Çarpma tohumdan gelen yönü korur, yeni rastgele sayı çekmez; ölçeklenen tensör sayısını döndürür."""
    n = 0
    with torch.no_grad():
        for ad, p in model.named_parameters():
            if ad.endswith("scale_type_embed.weight"):
                p.mul_(float(std))
                n += 1
    return n


def lora_katmanlari(model: Any) -> set[str]:
    """Tohumlu-2 yerleşiminin düşük ranklı B çarpanları (`lora_*`; Tur-120). Sabit girdi izdüşümü A'nın ölçeği 1/√fan_in
    olduğundan bir adımlarının çıktıya etkisi model genişliğinden bağımsızdır → μP ile küçültülen gizli matris lr'si
    onlara uygulanmaz. Tur-117b yerleşiminde bu ad yoktur (orada çarpanlar `lora_v.<ad>` sözlüğündedir) → boş küme."""
    return {ad for ad, p in model.named_parameters() if p.ndim >= 2 and ad.split(".")[-1].startswith("lora_")}


def genis_katmanlari(model: Any) -> set[str]:
    """Geniş yolun (Tur-120 P13, `enable_wide_path`) ağırlık matrisi. fan_in'i ÖZELLİK sayısıdır (15), model genişliği
    değil → μP ile 1/genişlik küçültülen gizli matris lr'si ona uygulanmaz; kendi sınıfı `lr_genis`. Sapma 1-B'dir ve
    öteki vektörler gibi `lr_vektor` alır. Geniş yol kurulmamışsa boş küme."""
    return {ad for ad, p in model.named_parameters() if ad == "wide_weight" and p.ndim == 2}


def optimizatorler(model: Any, lr: float, wd: float, yerlesim: str, lr_vektor: float | None = None,
                   lr_cikis: float | None = None, lr_gomme: float | None = None,
                   lr_lora: float | None = None, lr_genis: float | None = None) -> dict[str, Any]:
    """Parametre başına optimizatör: ≥2-B `_FactoredAbs` (+bf16 momentum), 1-B AdamW (çürümesiz) —
    `_HybridOptimizer(matris="factored", beta1=0,9)` ile aynı matematik, parametre başına ayrık (kayıt/
    yükleme ve geri-yayılım-içi adım için). `lr_cikis` (None = `lr`) yalnız başlık çıkış katmanlarına, `lr_gomme`
    (None = `lr`) yalnız `gomme_katmanlari`na, `lr_lora` (None = `lr`) yalnız `lora_katmanlari`na, `lr_genis`
    (None = `lr`) yalnız `genis_katmanlari`na uygulanır."""
    if yerlesim not in YERLESIMLER:
        raise ValueError(f"yerleşim {yerlesim!r}")
    cikis = cikis_katmanlari(model) if lr_cikis is not None else set()
    gomme = gomme_katmanlari(model) if lr_gomme is not None else set()
    lora = lora_katmanlari(model) if lr_lora is not None else set()
    genis = genis_katmanlari(model) if lr_genis is not None else set()
    opts: dict[str, Any] = {}
    for ad, p in model.named_parameters():
        if not p.requires_grad:
            continue
        o: Any
        if p.ndim >= 2:
            p_lr = lr
            if lr_genis is not None and ad in genis:
                p_lr = lr_genis
            elif lr_cikis is not None and ad in cikis:
                p_lr = lr_cikis
            elif lr_gomme is not None and ad in gomme:
                p_lr = lr_gomme
            elif lr_lora is not None and ad in lora:
                p_lr = lr_lora
            o = neural._FactoredAbs([p], lr=p_lr, weight_decay=wd, beta1=neural._FACTORED_BETA1)
        else:
            # 1-B tensörler (LayerScale γ, norm, sapma, sıcaklık) ölçekten bağımsızdır: genişliğe göre küçültülen matris
            # lr'si onlara uygulanırsa gövde yavaş açılır (Tur-117b T5b) → `lr_vektor` (None = `lr`).
            o = torch.optim.AdamW([p], lr=lr if lr_vektor is None else lr_vektor, weight_decay=0.0)
        opts[ad] = o
        if yerlesim == "geri_yayilim":
            def kanca(param: Any, o: Any = o) -> None:
                o.step()
                param.grad = None

            p.register_post_accumulate_grad_hook(kanca)
    return opts


def _amp_ctx(dev: Any, amp: bool) -> Any:
    if amp and _amp_uygun(dev):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def kanit_tavi(epok: int) -> float:
    """Kanıt (Dirichlet) başlığının KL cezasının tavı — `NeuralCapacity.fit` ile AYNI kural: ilk
    `_EVID_ANNEAL_EPOCHS` epokta 0 → 1. Döngü bunu vermeyince ceza 0. adımdan TAM ağırlıkla giriyordu (BULGU-119-4)."""
    return min(1.0, (int(epok) + 1) / neural._EVID_ANNEAL_EPOCHS)


def marj_ekle(yon: Any, marj: Any) -> Any:
    """Taban marjını (Tur-120 P15; dış ağacın log-odds'u) yön logitlerine ekler: iki sınıflı softmax'ta P(1) =
    σ(l1 − l0) olduğundan marj YALNIZ sınıf-1 logitine eklenir → model ağacın kalıntısını öğrenir (artırmada
    `init_score`). `marj` None ise çıktı DOKUNULMADAN döner (varsayılan yol bit-denk)."""
    if marj is None:
        return yon
    m = marj.to(device=yon.device, dtype=yon.dtype)
    return yon + torch.stack([torch.zeros_like(m), m], dim=-1)


def damitma_kaybi(yon: Any, yb: Any, q: Any, alfa: float) -> Any:
    """Damıtma düzeltmesi (Tur-120 P16): `_compute_loss`un yön terimi düz CE'dir; buna α·(CE_yumuşak − CE_sert) eklenince yön
    kaybı (1 − α)·CE(y) + α·CE(q) olur, yardımcı terimler (yük dengeleme, z-kaybı) ölçeklenmeden kalır. q = öğretmenin
    (ağacın) satır başına P(1)'i; model çıkarımda öğretmeni GÖRMEZ."""
    logp = torch.log_softmax(yon, dim=-1)
    q = q.to(device=yon.device, dtype=logp.dtype)
    ce_s = -(q * logp[:, 1] + (1.0 - q) * logp[:, 0]).mean()
    ce_h = torch.nn.functional.cross_entropy(yon, yb)
    return float(alfa) * (ce_s - ce_h)


def adim_at(model: Any, opts: dict[str, Any], xb: Any, yb: Any, yerlesim: str, amp: bool,
            evid_anneal: float = 1.0, marj: Any = None, hedef_q: Any = None, alfa: float = 0.0) -> float:
    with _amp_ctx(xb.device, amp):
        out = model(xb)
        if marj is not None:
            out = dict(out)
            out["direction"] = marj_ekle(out["direction"], marj)
        loss = neural._compute_loss(out, yb, {}, evid_anneal=evid_anneal)
        if hedef_q is not None and alfa:
            loss = loss + damitma_kaybi(out["direction"], yb, hedef_q, alfa)
    loss.backward()
    if yerlesim == "standart":
        torch.nn.utils.clip_grad_norm_(list(model.parameters()), neural._GRAD_CLIP_NORM)
        for o in opts.values():
            o.step()
        for p in model.parameters():
            p.grad = None
    return float(loss.detach())


TAHMIN_BS = 512
TAHMIN_BS_ALT = 32    # bölme tabanı: bu kadar satırda da bellek yetmiyorsa hata YÜKSELİR (sonsuz bölme yok)


def _tahmin_parca(model: Any, X: np.ndarray, marj: np.ndarray | None, s: int, e: int, dev: Any) -> np.ndarray:
    """[s, e) satırlarının P(sınıf 1)'i. Bellek yetmezse (P16 TD16: eğitim sonrası parçalanmış CUDA önbelleği, 512'lik
    değerlendirme parçası 2,29 GiB istedi) parça İKİYE bölünüp yeniden denenir. Bölme YALNIZ bellek hatasında olur →
    hatasız koşu eski yolla BİREBİR aynıdır. Gruplu uzman gönderimi toplu-işe göre yol seçtiği için bölünen parça
    tek-parça sonuçla bit-denk değil, 1e-5 içinde eşdeğerdir (`_dispatch_grouped`). Yeniden deneme `except` bloğunun
    DIŞINDA yapılır: blok içindeki istisna başarısız ileri geçişin çerçevelerini (ve tensörlerini) canlı tutar."""
    bolundu = False
    try:
        out = model(torch.tensor(X[s:e], dtype=torch.float32, device=dev))
    except torch.OutOfMemoryError:
        if e - s <= TAHMIN_BS_ALT:
            raise
        bolundu = True
    if bolundu:
        if getattr(dev, "type", None) == "cuda":
            torch.cuda.empty_cache()
        orta = s + (e - s) // 2
        print(f"  TAHMIN_BOLUNDU satır {s}-{e} → {e - s} satır bellek yetmedi, ikiye bölündü", flush=True)
        return np.concatenate([_tahmin_parca(model, X, marj, s, orta, dev),
                               _tahmin_parca(model, X, marj, orta, e, dev)])
    yon = out["direction"].double()
    if marj is not None:
        yon = marj_ekle(yon, torch.tensor(marj[s:e], dtype=torch.float64))
    return torch.softmax(yon, -1)[:, 1].cpu().numpy()


def tahmin(model: Any, X: np.ndarray, dev: Any, marj: np.ndarray | None = None) -> np.ndarray:
    """Değerlendirme kipinde P(sınıf 1) — HER ZAMAN fp32 ileri geçiş, olasılık float64'te (BULGU-119-5). Eğitim bf16
    autocast ile koşsa bile ölçüm fp32'dir: çıktı yayılımı dar bir modelde bf16 (≈3 ondalık basamak) sıralamayı ezer —
    T11'in AYNI kaydı bf16 değerlendirmeyle AUC 0,646, fp32 ile 0,718 vermişti. `marj` (P15): satır başına taban
    marjı, logite float64'te eklenir. Bellek yetmeyen parça ikiye bölünür (`_tahmin_parca`, P16)."""
    if marj is not None and len(marj) != len(X):
        raise ValueError(f"marj {len(marj)} satır ↔ X {len(X)}")
    egitimde = bool(model.training)
    model.eval()
    ps = []
    try:
        with torch.no_grad():
            for s in range(0, len(X), TAHMIN_BS):
                ps.append(_tahmin_parca(model, X, marj, s, min(s + TAHMIN_BS, len(X)), dev))
    finally:
        model.train(egitimde)
    return np.concatenate(ps).astype(float) if ps else np.zeros(0, dtype=float)


def _gamma_medyan(model: Any) -> float | None:
    """LayerScale γ'larının medyan |γ|'sı — parametre ADINDAN (tohumlu blokta γ `kucuk` sözlüğündedir, `_LayerScale`
    modülü yoktur → `neural._layerscale_stats` orada None döner ve ölçüm sessizce boş kalıyordu)."""
    v = [float(p.detach().abs().mean()) for ad, p in model.named_parameters() if ad.endswith("gamma")]
    return float(np.median(v)) if v else None


def degerlendir(model: Any, X: np.ndarray, y: np.ndarray, dev: Any, amp: bool = False,
                taban: float | None = None, p: np.ndarray | None = None) -> dict[str, Any]:
    """Test ölçütleri. `amp` yalnız eski çağıranlar için duruyor: ölçüm her zaman fp32'dir (`tahmin`). `taban` (eğitim
    taban oranı) verilirse SABİT tahminin Brier'i ve beceri skoru da yazılır — "Brier düştü" tek başına okunmasın
    (ACI DERS #9). `p` verilirse yeniden tahmin edilmez."""
    if p is None:
        p = tahmin(model, X, dev)
    met = neural.evaluation_metrics(y, p)
    p_std = float(np.std(p))
    d = {"auc": met["auc"], "brier": met["brier"], "p_std": p_std,
         "kod": "KAPALI" if p_std < neural._BODY_PSTD_MIN else "ACIK",
         "gamma_medyan": _gamma_medyan(model)}
    if taban is not None and len(y):
        sabit = float(np.mean((np.asarray(y, dtype=float) - float(taban)) ** 2))
        d["brier_sabit"] = sabit
        d["bss"] = (1.0 - float(met["brier"]) / sabit) if (sabit > 0 and met["brier"] is not None) else None
    return d


# --------------------------------------------------------------------------- kalibrasyon (Platt)
def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return np.asarray(np.log(q / (1 - q)), dtype=float)


def platt_ogren(p: np.ndarray, y: np.ndarray, yineleme: int = 100) -> dict[str, float]:
    """logit(p) üstünde iki parametreli lojistik (σ(a·logit p + b)) — sönümlü Newton, sklearn'süz (Colab paketi yalnız
    torch + numpy ister). Sıralamayı korur (a > 0 ise), ölçeği ve kaydırmayı öğrenir. Çıktı sabitse ya da tek sınıf
    varsa eğim 0, sabit = taban oranının logit'i (bilgi uydurulmaz)."""
    pp = np.asarray(p, dtype=float)
    yy = np.asarray(y, dtype=float)
    # Tur-157 + Tur-159 (10Y-9): sonluluk ve [0, 1] süzgeci _logit'ten ÖNCE; ±inf logit clip'i atlayamaz.
    _ok = np.isfinite(pp) & (pp >= 0.0) & (pp <= 1.0) & np.isfinite(yy)
    z, yy = _logit(pp[_ok]), yy[_ok]
    n = len(yy)
    taban = float(np.clip(yy.mean() if n else 0.5, 1e-6, 1 - 1e-6))
    b0 = float(np.log(taban / (1 - taban)))
    mu, sd = (float(z.mean()), float(z.std())) if n else (0.0, 0.0)
    if n < 2 or sd < 1e-12 or yy.min() == yy.max():
        return {"a": 0.0, "b": b0, "n": float(n)}
    x = (z - mu) / sd
    w = np.array([0.0, b0])
    A = np.stack([x, np.ones(n)], axis=1)
    ceza = np.diag([1e-6 * n, 0.0])                        # ayrılabilir veride eğim sonsuza kaçmasın
    for _ in range(yineleme):
        q = 1.0 / (1.0 + np.exp(-(A @ w)))
        g = A.T @ (q - yy) + ceza @ w
        hes = A.T @ (A * (q * (1 - q))[:, None]) + ceza + 1e-12 * np.eye(2)
        d = np.linalg.solve(hes, g)
        d = d * min(1.0, 4.0 / max(1e-12, float(np.abs(d).max())))      # sönüm: adım ≤ 4
        w = w - d
        if float(np.abs(d).max()) < 1e-10:
            break
    return {"a": float(w[0] / sd), "b": float(w[1] - w[0] * mu / sd), "n": float(n)}


def platt_uygula(kal: dict[str, float], p: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-(float(kal["a"]) * _logit(p) + float(kal["b"])))), dtype=float)


# --------------------------------------------------------------------------- kayıt / yükleme
def _cpu(v: Any) -> Any:
    return v.detach().to("cpu") if torch.is_tensor(v) else v


def _opt_durum(o: Any) -> dict[str, Any]:
    if isinstance(o, neural._FactoredAbs):
        (p,) = o.param_groups[0]["params"]
        st = o.state.get(p)
        return {} if st is None else {k: _cpu(v) for k, v in st.items()}
    st = o.state_dict()["state"].get(0)
    return {} if st is None else {k: _cpu(v) for k, v in st.items()}


def _opt_yukle(o: Any, d: dict[str, Any]) -> None:
    if not d:
        return
    if isinstance(o, neural._FactoredAbs):
        (p,) = o.param_groups[0]["params"]
        o.state[p] = {k: (v.to((o.momentum_device or p.device) if k == "exp_avg" else p.device)
                          if torch.is_tensor(v) else v) for k, v in d.items()}
        return
    sd = o.state_dict()
    sd["state"] = {0: d}
    o.load_state_dict(sd)


def _bayt(v: Any) -> int:
    if torch.is_tensor(v):
        return int(v.numel() * v.element_size())
    if isinstance(v, dict):
        return sum(_bayt(x) for x in v.values())
    return 64


# Kimliğe SONRADAN eklenen anahtarlar: eski kayıtlarda yoktur → yalnız kayıtta VARSA kıyaslanır (eski kayıt reddedilmez).
_KIMLIK_SONRADAN: frozenset[str] = frozenset({"veri_ozet_x"})


def kimlik_farki(kayitli: dict[str, Any], simdiki: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Kayıttaki koşu kimliği ile şimdiki komutun kimliğinin farkı (boş = aynı koşu). `veri_ozet_x` (özelliklerin özeti,
    Tur-119) eski kayıtlarda yoktur; yalnız etiketlerin özetine bakan eski kimlik, aynı etiketli FARKLI özellik kümesini
    aynı veri sayardı."""
    fark: dict[str, tuple[Any, Any]] = {}
    for k in set(kayitli) | set(simdiki):
        if k in _KIMLIK_SONRADAN and k not in kayitli:
            continue
        if kayitli.get(k) != simdiki.get(k):
            fark[k] = (kayitli.get(k), simdiki.get(k))
    return fark


def kayit_saglam(yol: Path) -> bool:
    """Kayıt YÜKLENEBİLİR mi: `TAMAM` + okunur meta + meta'nın saydığı her dosya diskte ve (yazılırken ölçüldüyse) AYNI
    boyutta. Tur-120 P19: kayıt Google Drive'a yazılır; Drive dosyaları ayrı ayrı ve sırasız yükler → makine yükleme
    bitmeden ölürse yeni makine `TAMAM`lı dizini eksik ya da yarım dosyayla görebilir. Böyle kayıt atlanır, bir öncekinden
    sürülür. Boyut alanı olmayan (P19 öncesi) kayıtta yalnız dosyaların varlığı denetlenir."""
    try:
        if not (yol / TAMAM).is_file():
            return False
        meta = json.loads((yol / "meta.json").read_text(encoding="utf-8"))
        dosyalar = [(p["ad"], p.get("dosya_bayt")) for p in meta["parcalar"]] + [("rng.pt", meta.get("rng_bayt"))]
        for ad, boy in dosyalar:
            f = yol / ad
            if not f.is_file() or (boy is not None and f.stat().st_size != int(boy)):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def son_kayit(dizin: Path) -> Path | None:
    """SAĞLAM (`kayit_saglam`) en yeni kayıt. Yazımı yarım kalmış (`.yaziliyor_*`, işaretsiz, dosyası eksik ya da
    yarım) kayıt YOK SAYILIR."""
    if not dizin.exists():
        return None
    # Tur-135 (BULGU-135-8M9, Gemini 8. denetim): `kaydet`in iki `os.replace`i (hedef → .eski, geçici → hedef) arasında
    # oturum ölürse sağlam kayıt yalnız `.eski_*` adıyla kalıyor, yükleyici onu görmüyordu (None → sıfırdan başlama).
    # Hedefi olmayan sağlam yedek yerine geri alınır.
    for e in sorted(dizin.glob(".eski_*")):
        hedef = dizin / f"kayit_{e.name[len('.eski_'):]}"
        if not (e.is_dir() and (e / TAMAM).exists() and kayit_saglam(e)):
            continue
        if hedef.exists() and kayit_saglam(hedef):
            continue
        if hedef.exists():
            # Tur-157 (BULGU-157-O12, Gemini 9. nesil): Drive'ın sırasız eşitlemesi YARIM bir `kayit_*` bırakınca
            # `not hedef.exists()` şartı sağlam yedeği kurtarmıyor, bozuk kayıt da atlanınca `son_kayit` None dönüp eğitim
            # SIFIRDAN başlıyordu. Bozuk hedef silinmez, kenara alınır (`.bozuk_*`), sağlam yedek yerine geçer.
            os.replace(hedef, dizin / f".bozuk_{hedef.name}_{int(time.time())}")
        os.replace(e, hedef)
        print(f"YARIM DEĞİŞİM onarıldı: {e.name} → {hedef.name}", flush=True)
    adaylar = sorted(p for p in dizin.glob("kayit_*") if p.is_dir() and (p / TAMAM).exists())
    for p in reversed(adaylar):
        if kayit_saglam(p):
            return p
        print(f"BOZUK KAYIT atlandı (dosyası eksik ya da yarım): {p.name}", flush=True)
    return None


def _buda(dizin: Path, sakla: int) -> list[str]:
    """En yeni `sakla` SAĞLAM kayıt kalır; daha eskiler silinir. `TAMAM`lı ama sağlam olmayan (yarım yüklenmiş) kayıt
    da silinir: sayıya girip son sağlam kaydı sildirmesin (Tur-120 P19). `sakla` ≤ 0 → hiçbir kayıt silinmez."""
    tamam = sorted(p for p in dizin.glob("kayit_*") if p.is_dir() and (p / TAMAM).exists())
    silinen = []
    if sakla > 0:
        tut = set([p for p in tamam if kayit_saglam(p)][-sakla:])
        for p in tamam:
            if p not in tut:
                shutil.rmtree(p, ignore_errors=True)
                silinen.append(p.name)
    for p in dizin.glob(".yaziliyor_*"):    # önceki oturumun yarım yazımı
        shutil.rmtree(p, ignore_errors=True)
        silinen.append(p.name)
    # Tur-135 (BULGU-135-8M9): hedefi sağlam yazılmış `.eski_*` yedekleri Drive'da yetim kalıyordu.
    for p in dizin.glob(".eski_*"):
        hedef = dizin / f"kayit_{p.name[len('.eski_'):]}"
        if hedef.exists() and kayit_saglam(hedef):
            shutil.rmtree(p, ignore_errors=True)
            silinen.append(p.name)
    return silinen


def kaydet(dizin: Path, model: Any, opts: dict[str, Any], durum: dict[str, Any], kimlik: dict[str, Any],
           parca_bayt: int = 2 * 10 ** 9, sakla: int = 2) -> dict[str, Any]:
    """Parçalı, ATOMİK kayıt: parçalar + rng + meta geçici dizine, en son `TAMAM`, sonra ad değişimi.
    Oturum yazım ortasında ölürse eski kayıt sağlam kalır (yükleyici `TAMAM`sız dizini görmez)."""
    adim = int(durum["adim"])
    hedef = dizin / f"kayit_{adim:09d}"
    gecici = dizin / f".yaziliyor_{adim:09d}"
    # Tur-134 (BULGU-134-Y30, Gemini 7. denetim): eskiden `hedef` de BURADA siliniyordu — kayıttan devam edip 0 adım
    # atan oturum aynı `adim` ile kaydedince sağlam `kayit_XXXXXXXXX` yazım BAŞLAMADAN gidiyor, yazım ortasında kesinti
    # olursa eski sağlam kayıt da kalıcı kayboluyordu (docstring'deki "eski kayıt sağlam kalır" garantisi bozuk).
    # Yalnız yarım geçici silinir; hedef, yeni kayıt TAMAMLANDIKTAN sonra yer değiştirmeyle (yedeğe çekilip) değişir.
    if gecici.exists():
        shutil.rmtree(gecici)
    gecici.mkdir(parents=True)
    t0 = time.perf_counter()
    parcalar: list[dict[str, Any]] = []
    buf: dict[str, Any] = {}
    boy = 0

    def bosalt() -> None:
        nonlocal buf, boy
        if not buf:
            return
        ad = f"parca_{len(parcalar):04d}.pt"
        torch.save(buf, gecici / ad)
        # dosya boyutu meta'ya: yeni makine Drive'dan yarım yüklenmiş parçayı tanır (`kayit_saglam`)
        parcalar.append({"ad": ad, "bayt": boy, "anahtar": len(buf), "dosya_bayt": (gecici / ad).stat().st_size})
        buf, boy = {}, 0

    def ekle(k: str, v: Any) -> None:
        nonlocal boy
        buf[k] = v
        boy += _bayt(v)
        if boy >= parca_bayt:
            bosalt()

    for k, v in model.state_dict().items():
        ekle("m|" + k, _cpu(v))
    for ad, o in opts.items():
        ekle("o|" + ad, _opt_durum(o))
    bosalt()
    rng = {"cpu": torch.get_rng_state(),
           "cuda": list(torch.cuda.get_rng_state_all()) if torch.cuda.is_available() else []}
    torch.save(rng, gecici / "rng.pt")
    toplam = sum(p["bayt"] for p in parcalar)
    yazma_sn = time.perf_counter() - t0
    meta = {"kimlik": kimlik, "durum": durum, "parcalar": parcalar, "toplam_bayt": toplam,
            "rng_bayt": (gecici / "rng.pt").stat().st_size,
            "yazma_sn": round(yazma_sn, 2), "hiz_mb_sn": round(toplam / max(yazma_sn, 1e-9) / 1e6, 1),
            "zaman": datetime.now(UTC).isoformat(timespec="seconds")}
    (gecici / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (gecici / TAMAM).write_text("ok", encoding="utf-8")
    eski = dizin / f".eski_{adim:09d}"
    if hedef.exists():
        if eski.exists():
            shutil.rmtree(eski)
        os.replace(hedef, eski)          # sağlam kayıt yeni kayıt yerine geçene dek yedekte durur
    os.replace(gecici, hedef)
    if eski.exists():
        shutil.rmtree(eski, ignore_errors=True)
    meta["silinen"] = _buda(dizin, sakla)
    return meta


def yukle(yol: Path, model: Any, opts: dict[str, Any] | None,
          izinli_eksik: set[str] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Kaydı modele (ve verilmişse optimizatörlere) yükler. `opts=None` → yalnız ağırlıklar (çıkarım/kalibrasyon).
    `izinli_eksik` (Tur-181): kayıtta BULUNMASI GEREKMEYEN anahtarlar — kayıttan SONRA eklenmiş ek katmanın parametreleri
    (sıfır başlar, optimizatör durumları taze kalır). Bunun dışındaki her eksik anahtar yine hatadır; kayıtta olup modelde
    olmayan anahtar da (başka bir yapının kaydı) adıyla durdurur."""
    meta = json.loads((yol / "meta.json").read_text(encoding="utf-8"))
    sd = model.state_dict()
    gorulen: set[str] = set()
    with torch.no_grad():
        for parca in meta["parcalar"]:
            d = torch.load(yol / parca["ad"], map_location="cpu", weights_only=True)
            for k, v in d.items():
                if k.startswith("m|"):
                    if k[2:] not in sd:
                        raise RuntimeError(f"kayıttaki {k[2:]!r} modelde yok — kayıt başka bir yapının")
                    sd[k[2:]].copy_(v)
                    gorulen.add(k[2:])
                elif k.startswith("o|") and opts is not None:
                    if k[2:] not in opts:
                        raise RuntimeError(f"kayıttaki optimizatör {k[2:]!r} modelde yok — kayıt başka bir yapının")
                    _opt_yukle(opts[k[2:]], v)
            del d
    eksik = set(sd) - gorulen - set(izinli_eksik or ())
    if eksik:
        raise RuntimeError(f"kayıt eksik: {len(eksik)} anahtar yüklenmedi (ör. {sorted(eksik)[:3]})")
    rng = torch.load(yol / "rng.pt", weights_only=True)
    return meta, rng


# --------------------------------------------------------------------------- veri
def veri_yukle(kaynak: str, n_satir: int | None = None, dogrulama: float = 0.0) -> dict[str, Any]:
    """'sentetik' (Tur-114 yerleştirilmiş-sinyalli görev, Bayes AUC 0,839) ya da `paket`in ürettiği .npz
    (kronolojik; son %20 test, aradaki `purge` satır atılır). Ölçekleme eğitim kısmının ort./std'si ile.

    `dogrulama` > 0 (Tur-119): eğitim kısmının SON `dogrulama` oranı eğitime GİRMEZ, doğrulama dilimi olur (aradaki
    `purge` satır atılır) → kalibrasyon modelin görmediği, testten ÖNCEKİ veride öğrenilir; test kümesi dokunulmadan kalır.
    0 → Tur-117 ile birebir aynı bölme."""
    if not 0.0 <= float(dogrulama) < 0.5:
        raise ValueError(f"dogrulama [0, 0.5) aralığında olmalı — {dogrulama!r}")
    if kaynak == "sentetik":
        from research import tur114_mega_gelistirme as T114

        X, y, names, _ = T114.sentetik()
        n_tr, purge = 6000, 0
    else:
        z = np.load(kaynak, allow_pickle=False)
        X, y = z["X"].astype(float), z["y"].astype(float)
        names = [str(s) for s in z["names"]]
        purge = int(z["purge"])
        # Tur-120 P17: büyük aktarım kümesinde iç test aynı kalsın diye eğitim bölgesinin boyu dosyada AÇIKÇA taşınabilir
        # (`n_egitim`); anahtar yoksa eski kural (%80) — eski dosyalar bit-denk okunur.
        n_tr = int(z["n_egitim"]) if "n_egitim" in z.files else int(len(X) * 0.8)
        if not 0 < n_tr < len(X):
            raise ValueError(f"n_egitim ({n_tr}) satır sayısıyla ({len(X)}) uyumsuz")
    ozet_tam = hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()[:16]   # kırpmadan ÖNCE (P15 marj denetimi)
    if n_satir:
        X, y = X[:n_satir], y[:n_satir]
        n_tr = min(n_tr, int(n_satir * 0.75))
    n_son = n_tr                                  # eğitim + doğrulama bölgesinin sonu (testin başı − purge)
    n_va = int(n_son * float(dogrulama))
    if n_va:
        n_tr = n_son - n_va - purge
        if n_tr < 1:
            raise ValueError("doğrulama dilimi eğitime satır bırakmıyor")
    mu, sd = X[:n_tr].mean(0), X[:n_tr].std(0)
    sd = np.where(sd > 0, sd, 1.0)
    ham_ozet = hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()[:16]
    X = (X - mu) / sd
    return {"Xtr": X[:n_tr], "ytr": y[:n_tr], "Xva": X[n_son - n_va:n_son], "yva": y[n_son - n_va:n_son],
            "Xte": X[n_son + purge:], "yte": y[n_son + purge:],
            "names": names, "kaynak": kaynak, "mu": mu, "sd": sd,
            "n_toplam": int(len(X)), "n_son": int(n_son), "purge": int(purge), "ozet_x_tam": ozet_tam,
            "ozet": hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest()[:16], "ozet_x": ham_ozet}


def ek_test_yukle(yol: str, mu: np.ndarray, sd: np.ndarray, names: list[str]) -> dict[str, Any]:
    """Ek (taze) test kümesi (Tur-120 P13): `paket` biçiminde HAM .npz (X, y, names). EĞİTİMİN ort./std'siyle ölçeklenir —
    kendi istatistiğiyle ölçeklemek test dağılımını modele sızdırırdı. Özellik adları ve sırası eğitimle birebir aynı
    olmalı; değilse durur (sırası kaymış sütun sessizce başka bir özellik olarak okunurdu)."""
    z = np.load(yol, allow_pickle=False)
    adlar = [str(s) for s in z["names"]]
    if adlar != list(names):
        raise ValueError(f"ek test özellikleri eğitimle uyuşmuyor: {adlar} ↔ {list(names)}")
    X = (z["X"].astype(float) - mu) / sd
    y = z["y"].astype(float)
    if X.ndim != 2 or len(X) != len(y) or not np.isfinite(X).all():
        raise ValueError("ek test kümesi bozuk (şekil ya da sonlu olmayan değer)")
    return {"X": X, "y": y, "n": int(len(y)), "kaynak": yol}


def ek_test_olc(model: Any, ek: dict[str, Any], dev: Any, taban: float, marj: np.ndarray | None,
                kal: dict[str, Any] | None, dizin: Path, onek: str, sonek: str) -> tuple[dict[str, Any], np.ndarray]:
    """Bir ek testi ölçer: ham olasılık `<onek>_<sonek>.npy`, kalibratör varsa kalibre olasılık `<onek>_kal_<sonek>.npy`
    olarak diske yazılır (kollar satır satır eşleştirilebilsin), ölçütler döner. Tur-120 P13'ün epok sonu bloğunun ta
    kendisidir (Tur-181'de ikinci ek test ve kaynaktan başlangıç ölçümü için tek kaynağa alındı)."""
    p = tahmin(model, ek["X"], dev, marj)
    d = degerlendir(model, ek["X"], ek["y"], dev, taban=taban, p=p)
    np.save(dizin / f"{onek}_{sonek}.npy", p.astype(np.float32))
    if kal is not None:
        p_kal = platt_uygula(kal, p)
        dk = degerlendir(model, ek["X"], ek["y"], dev, taban=taban, p=p_kal)
        d["kalibre"] = {"brier": dk["brier"], "bss": dk.get("bss"), "p_std": dk["p_std"]}
        np.save(dizin / f"{onek}_kal_{sonek}.npy", p_kal.astype(np.float32))
    d["n"] = int(len(ek["y"]))
    return d, p


KAPI0_ORT_TOL = 1e-5
KAPI0_KOR_ESIK = 0.99999
KAPI0_YUZDELIK = 99.0


def kapi0(p: np.ndarray, ref: np.ndarray, tol: float, ort_tol: float = KAPI0_ORT_TOL,
          kor_esik: float = KAPI0_KOR_ESIK) -> dict[str, Any]:
    """Tur-181 KAPI-0: kaynaktan kurulan model (ek katman V₂ = 0) kaynağın KENDİ ek test olasılıklarını yeniden üretiyor
    mu? Tohumlu taban GPU modeline bağlıdır (BULGU-120-4); yanlış tabanda V'ler anlamsızdır ve AUC yazı-turaya düşer —
    bunu eğitime saatler harcamadan önce yakalar. Satır sayısı ya da sonluluk tutmazsa GEÇMEZ.

    BULGU-181-2 (ölçüt sonuç görüldükten SONRA düzeltildi): ilk ölçüt "en büyük |Δp| ≤ tol" idi; A100-80GB'de TD19'u
    yeniden kuran model 20.000 satırın yarısından çoğunda BİREBİR, 19.738'inde 1e-6 içinde, AUC farkı 4,5e-7, korelasyon
    0,9999999994 iken 23 satırda 1e-4'ü (en çok 6,6e-4) aştı — GPU'nun belirlenimsiz toplaması (MoE dağıtma, atomik toplama)
    ve yönlendirme sınırındaki token'lar. Uç satır kimliği sınamaz; yanlış taban ise BÜTÜN satırları ~0,1 oynatır. Ölçüt:
    ortalama |Δp| ≤ `ort_tol` VE %99'luk |Δp| ≤ `tol` VE korelasyon ≥ `kor_esik`; en büyük fark yalnız raporlanır."""
    a, b = np.asarray(p, dtype=float), np.asarray(ref, dtype=float)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()) or a.size < 2:
        return {"gecti": False, "en_buyuk_fark": None, "tol": float(tol), "n": int(b.size),
                "neden": f"şekil/sonluluk/boyut uyuşmuyor ({a.shape} ↔ {b.shape})"}
    a, b = a.ravel(), b.ravel()
    d = np.abs(a - b)
    ort, q99, enb = float(d.mean()), float(np.percentile(d, KAPI0_YUZDELIK)), float(d.max())
    kor = float(np.corrcoef(a, b)[0, 1]) if (a.std() > 0 and b.std() > 0) else (1.0 if ort == 0.0 else 0.0)
    gecti = bool(ort <= float(ort_tol) and q99 <= float(tol) and kor >= float(kor_esik))
    return {"gecti": gecti, "ort_fark": ort, "q99_fark": q99, "en_buyuk_fark": enb, "korelasyon": kor,
            "tol": float(tol), "ort_tol": float(ort_tol), "kor_esik": float(kor_esik), "n": int(b.size),
            "tol_ustu_satir": int((d > float(tol)).sum())}


def kaynak_baslangic_olc(model: Any, dev: Any, taban: float, ek: dict[str, Any] | None, ek2: dict[str, Any] | None,
                         m_ek: np.ndarray | None, kal: dict[str, Any] | None, dizin: Path, kapi0_ref: str | None,
                         kapi0_tol: float) -> dict[str, Any]:
    """Kaynaktan başlanan modelin, TEK eğitim adımı atılmadan önceki ek test ölçümleri (`p_ek_baslangic.npy`,
    `p_ek2_baslangic.npy`; kaynağın kalibratörüyle `*_kal_baslangic.npy`). Ek katman sıfır başladığı için bunlar KAYNAK
    modelin tahminleridir → kaynağın hiç ölçülmediği bir testte (ör. taze E) eşleştirilmiş kıyas tabanı bedavaya gelir.
    `kapi0_ref` verilirse KAPI-0 sınanır; geçmezse `kapi0.json` yazılır ve koşu DURUR (kayıt yazılmaz)."""
    out: dict[str, Any] = {}
    p_ek = None
    if ek is not None:
        out["ek_test"], p_ek = ek_test_olc(model, ek, dev, taban, m_ek, kal, dizin, "p_ek", "baslangic")
    if ek2 is not None:
        out["ek_test_2"], _ = ek_test_olc(model, ek2, dev, taban, None, kal, dizin, "p_ek2", "baslangic")
    if kapi0_ref:
        if p_ek is None:
            raise SystemExit("KAPI-0 için --ek-test gerekli (kaynağın olasılıklarıyla aynı test)")
        k = kapi0(p_ek, np.load(kapi0_ref), kapi0_tol)
        k["ref"] = str(kapi0_ref)
        out["kapi0"] = k
        (dizin / "kapi0.json").write_text(json.dumps(k, ensure_ascii=False, indent=1), encoding="utf-8")
        print("KAPI0", json.dumps(k, ensure_ascii=False), flush=True)
        if not k["gecti"]:
            raise SystemExit(f"KAPI-0 GEÇMEDİ — kaynaktan kurulan model kaynağın tahminini üretmiyor: {k}. EĞİTİM YOK.")
    print("KAYNAK_BASLANGIC", json.dumps({a: {b: out[a].get(b) for b in ("auc", "brier", "bss")}
                                          for a in ("ek_test", "ek_test_2") if a in out}, ensure_ascii=False),
          flush=True)
    return out


# Tur-181: başka dizindeki kayıttan başlarken kimlikte FARKLI olabilecek alanlar (bu koşunun farkı + yol + model kurulmadan
# bilinmeyen parmak izi). Geri kalan her alan (lr, veri özeti, öğretmen, tohum, …) kaynakla birebir aynı olmalıdır.
_KAYNAK_SERBEST: frozenset[str] = frozenset({"ek_rank", "ek_tuz", "kaynak_kayit", "veri", "taban_parmak_izi"})


def ham_ozet(yol: str) -> str:
    """Bir `paket`/.npz'nin HAM X özeti — `veri_yukle`nin `ozet_x`iyle aynı formül (ölçeklemeden önce float64)."""
    z = np.load(yol, allow_pickle=False)
    return hashlib.sha256(np.ascontiguousarray(z["X"].astype(float)).tobytes()).hexdigest()[:16]


def taban_marj_yukle(yol: str, v: dict[str, Any], ek_yol: str | None) -> dict[str, Any]:
    """Taban marjı dosyası (Tur-120 P15, `research.tur120_agac_taban`): dış ağacın satır başına log-odds'u. Eğitim ve
    doğrulama satırları için ÖRNEKLEM-DIŞI (bloklu K-katlı, arındırmalı) marjlar, test satırları için tüm havuzla
    kurulmuş ağacın marjları. Marjlar satır SIRASINA bağlıdır → dosyadaki ham-X özeti veriyle (ve ek testle) birebir
    eşleşmeli; eşleşmezse durur (başka bir kümenin marjı sessizce başka satırlara eklenirdi)."""
    z = np.load(yol, allow_pickle=False)
    beklenen = v.get("ozet_x_tam", v["ozet_x"])        # `--n-satir` kırpması: marj dosyası TAM kümenin özetini taşır
    if str(z["veri_ozet_x"]) != beklenen:
        raise ValueError(f"taban marjı başka bir veri kümesinin: {z['veri_ozet_x']} ↔ {beklenen}")
    veri = np.asarray(z["veri"], dtype=float)[:v["n_toplam"]]
    if len(veri) != v["n_toplam"] or not np.isfinite(veri).all():
        raise ValueError("taban marjı satır sayısı/değerleri veriyle uyuşmuyor")
    n_tr, n_va, n_son, purge = len(v["Xtr"]), len(v["Xva"]), v["n_son"], v["purge"]
    m: dict[str, Any] = {"tr": veri[:n_tr], "va": veri[n_son - n_va:n_son], "te": veri[n_son + purge:], "ek": None,
                         "ozet": hashlib.sha256(np.ascontiguousarray(veri).tobytes()).hexdigest()[:16]}
    if len(m["te"]) != len(v["Xte"]):
        raise ValueError("taban marjının test dilimi testle uyuşmuyor")
    if ek_yol:
        h = ham_ozet(ek_yol)
        adlar = [k[:-len("_ozet_x")] for k in z.files if k.startswith("ek_") and k.endswith("_ozet_x")
                 and str(z[k]) == h]
        if len(adlar) != 1:
            raise ValueError(f"taban marjı dosyasında bu ek testin ({h}) marjı yok ya da birden çok")
        m["ek"] = np.asarray(z[adlar[0]], dtype=float)
        if not np.isfinite(m["ek"]).all():
            raise ValueError("ek test marjı sonlu değil")
    return m


# --------------------------------------------------------------------------- döngü
def _aygit_sec(ad: str | None) -> Any:
    if ad:
        return torch.device(ad)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def kosu(a: argparse.Namespace, saat: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """Bir Colab oturumluk döngü: varsa son kayıttan devam, `--sure-saat` dolmadan (kayıt süresi + güvenlik
    payı bırakarak) DUR ve kaydet. Aynı komut sonraki oturumda kaldığı yerden sürer — kesintisiz eğitimle
    BİT-DENK (K2; veri sırası (tohum, epok)'tan türetilir, RNG kayıtta).

    BULGU-117-5: MoE gönderiminin geri geçişi (dağıtarak toplama) çok iş parçacıklı CPU'da ve GPU'da (atomik
    toplama) toplama SIRASINA bağlıdır: küçük TERA'da (d=64, 32 uzman) aynı durum + aynı girdi → 106 gradyanın 54'ü
    son bitlerde farklı. `--deterministik 1` (varsayılan) koşu boyunca `torch.use_deterministic_algorithms` açar
    (fark 0/106) ve bitince önceki ayarı geri yükler; 0 → daha hızlı ama devam yalnız durumu birebir taşır."""
    onceki = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    if a.deterministik:
        if (a.aygit or "").startswith("cuda") or (not a.aygit and torch.cuda.is_available()):
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        return _kosu_govde(a, saat)
    finally:
        torch.use_deterministic_algorithms(onceki[0], warn_only=onceki[1])


def _kosu_govde(a: argparse.Namespace, saat: Callable[[], float]) -> dict[str, Any]:
    dev = _aygit_sec(a.aygit)
    dogrulama = float(getattr(a, "dogrulama_orani", 0.0) or 0.0)
    v = veri_yukle(a.veri, a.n_satir, dogrulama)
    Xtr, ytr = v["Xtr"], v["ytr"]
    n_tr = len(Xtr)
    taban = float(np.mean(ytr))                             # sabit tahminci = EĞİTİM taban oranı
    amp = bool(a.amp) and _amp_uygun(dev)
    kimlik = {"yapi": a.yapi, "lr": a.lr, "wd": a.wd, "yerlesim": a.yerlesim, "bs": a.bs, "tohum": a.tohum,
              "veri": v["kaynak"], "veri_ozet": v["ozet"], "n_tr": n_tr, "ozellik": len(v["names"]),
              "amp": amp, "deterministik": bool(a.deterministik), "veri_ozet_x": v["ozet_x"]}
    if a.lr_vektor is not None:
        kimlik["lr_vektor"] = a.lr_vektor
    if getattr(a, "lr_cikis", None) is not None:
        kimlik["lr_cikis"] = a.lr_cikis
    if getattr(a, "gamma_baslangic", None) is not None:
        kimlik["gamma_baslangic"] = a.gamma_baslangic
    if getattr(a, "lr_gomme", None) is not None:
        kimlik["lr_gomme"] = a.lr_gomme
    if getattr(a, "olcek_gomme_std", None) is not None:
        kimlik["olcek_gomme_std"] = a.olcek_gomme_std
    if getattr(a, "lr_lora", None) is not None:
        kimlik["lr_lora"] = a.lr_lora
    if dogrulama:
        kimlik["dogrulama"] = dogrulama
    genis = bool(getattr(a, "genis", 0))
    lr_genis = None
    if genis:
        # Geniş yol (Tur-120 P13) KAYDIN parçasıdır: açık/kapalı ve lr'si kimliğe girer → başka ayarla devam reddedilir.
        lr_genis = float(a.lr_genis) if getattr(a, "lr_genis", None) is not None else float(P.LR_GENIS)
        kimlik["genis"] = 1
        kimlik["lr_genis"] = lr_genis
    ek = ek_test_yukle(a.ek_test, v["mu"], v["sd"], v["names"]) if getattr(a, "ek_test", None) else None
    marj = None
    if getattr(a, "taban_marj", None):
        # Taban marjı (Tur-120 P15) KAYDIN parçasıdır: marj dizisinin özeti kimliğe girer → başka marjla devam reddedilir.
        marj = taban_marj_yukle(a.taban_marj, v, a.ek_test if ek is not None else None)
        if ek is not None and len(marj["ek"]) != ek["n"]:
            raise ValueError("ek test marjı ek testle aynı satır sayısında değil")
        kimlik["taban_marj"] = marj["ozet"]
    m_tr, m_va, m_te, m_ek = ((marj["tr"], marj["va"], marj["te"], marj["ek"]) if marj is not None
                              else (None, None, None, None))
    q_tr = None
    alfa = float(getattr(a, "damitma_alfa", 0.0) or 0.0)
    if getattr(a, "ogretmen", None):
        # Damıtma (Tur-120 P16): öğretmenin (ağacın) eğitim satırlarındaki ÖRNEKLEM-DIŞI olasılığı yumuşak hedef olur;
        # model çıkarımda öğretmeni görmez (taban marjının tersine). İkisi birlikte kurulmaz: hangisinin etkisi ölçüldüğü
        # belirsizleşirdi.
        if marj is not None:
            raise ValueError("--ogretmen ile --taban-marj birlikte verilemez")
        if not 0.0 < alfa <= 1.0:
            raise ValueError(f"--damitma-alfa (0, 1] aralığında olmalı — {alfa!r}")
        ogr = taban_marj_yukle(a.ogretmen, v, None)
        q_tr = 1.0 / (1.0 + np.exp(-ogr["tr"]))
        kimlik["ogretmen"] = ogr["ozet"]
        kimlik["damitma_alfa"] = alfa
    elif alfa:
        raise ValueError("--damitma-alfa yalnız --ogretmen ile anlamlıdır")
    ek2 = ek_test_yukle(a.ek_test_2, v["mu"], v["sd"], v["names"]) if getattr(a, "ek_test_2", None) else None
    if ek2 is not None and marj is not None:
        raise ValueError("--ek-test-2 ile --taban-marj birlikte verilemez (ikinci ek testin marjı yok)")
    # Tur-181: ek düşük ranklı katman ve başka dizindeki kayıttan başlama — ikisi de KAYDIN parçasıdır (kimliğe girer):
    # aynı dizinden devam eden oturum aynı ek katmanı kurup aynı kaynağı taşımalıdır.
    ek_rank = int(getattr(a, "ek_rank", 0) or 0)
    if ek_rank < 0:
        raise ValueError(f"--ek-rank negatif olamaz — {ek_rank}")
    if ek_rank:
        if a.yapi not in TOHUM_YAPILARI:
            raise ValueError(f"--ek-rank yalnız Tur-117b tohumlu yapılarda ({sorted(TOHUM_YAPILARI)}) — {a.yapi}")
        kimlik["ek_rank"] = ek_rank
        kimlik["ek_tuz"] = int(a.ek_tuz)
    kaynak_yol = Path(a.baslangic_kayit) if getattr(a, "baslangic_kayit", None) else None
    kaynak_meta: dict[str, Any] | None = None
    if kaynak_yol is not None:
        if not kayit_saglam(kaynak_yol):
            raise SystemExit(f"BAŞLANGIÇ KAYDI SAĞLAM DEĞİL (TAMAM/meta/dosya boyutu): {kaynak_yol}")
        kaynak_meta = json.loads((kaynak_yol / "meta.json").read_text(encoding="utf-8"))
        kimlik["kaynak_kayit"] = f"{kaynak_yol.name}@{kaynak_meta.get('zaman')}"
    dizin = Path(a.kayit_dizini)
    dizin.mkdir(parents=True, exist_ok=True)
    son = son_kayit(dizin)
    if son is None and kaynak_meta is not None:
        # Kaynak AYNI tarifin kaydı olmalı: farklı veri/lr/öğretmenle "devam" ölçülen şeyi sessizce değiştirirdi. Serbest
        # olanlar: ek katman ve kaynak alanları (bu koşunun farkı), veri YOLU (içerik özetleri ayrıca karşılaştırılır) ve
        # taban parmak izi (model kurulmadan bilinmez; aşağıda ayrıca sınanır).
        k_kimlik = kaynak_meta["kimlik"]
        if "ek_rank" in k_kimlik:
            raise SystemExit("zincirleme ek katman desteklenmiyor: kaynak kayıt zaten ek katman taşıyor")
        k_fark = {k: f for k, f in kimlik_farki(k_kimlik, kimlik).items() if k not in _KAYNAK_SERBEST}
        if k_fark:
            raise SystemExit(f"KAYNAK KİMLİĞİ UYUŞMAZ — {kaynak_yol} başka bir tarifin kaydı: {k_fark}")
    if son is not None:
        # Kimlik YÜKLEMEDEN ÖNCE (Tur-120 P13; test ajanı buldu): kayıt başka bir ayarın ise (ör. geniş yol açık ↔ kapalı)
        # `yukle` anahtar uyuşmazlığında KeyError/RuntimeError atar ve asıl neden hiç söylenmezdi. Taban parmak izi modeli
        # kurmadan bilinmez → bu ön denetimde atlanır, aşağıdaki tam denetim onu da sınar.
        onceki = json.loads((son / "meta.json").read_text(encoding="utf-8"))["kimlik"]
        on_fark = {k: f for k, f in kimlik_farki(onceki, kimlik).items() if k != "taban_parmak_izi"}
        if on_fark:
            raise SystemExit(f"KİMLİK UYUŞMAZ — {son} başka bir koşunun kaydı: {on_fark}. Yeni dizin verin.")
    model = model_kur(a.yapi, v["names"], a.tohum, dev)
    if genis:
        if not hasattr(model, "enable_wide_path"):
            raise ValueError(f"{a.yapi}: geniş yol yalnız transformer gövdeli basamaklarda kurulur")
        model.enable_wide_path()                      # sıfırla ilklenir: çıktı ve RNG değişmez (devamda kayıt yüklenir)
    if getattr(a, "gamma_baslangic", None) is not None:
        gamma_doldur(model, float(a.gamma_baslangic))      # devamda kayıt yükleyince üzerine yazılır
    if getattr(a, "olcek_gomme_std", None) is not None:
        olcek_gommesi_ayarla(model, float(a.olcek_gomme_std))   # aynı: devamda kayıttaki değer geçerlidir
    if getattr(model, "taban_parmak_izi", None) is not None:
        # tohumlu tabanın gerçekten AYNI üretildiğinin tanığı (farklı GPU modeli farklı CUDA RNG sayısı verebilir)
        kimlik["taban_parmak_izi"] = model.taban_parmak_izi
    ek_anahtar: set[str] = set()
    if ek_rank:
        # Optimizatörlerden ÖNCE: ek V₂'ler de eğitilir. V₂ = 0 → model kayıttaki modelle bit-denk başlar.
        ek_anahtar = set(H.model_ek_katman(model, ek_rank, int(a.ek_tuz)))
    opts = optimizatorler(model, a.lr, a.wd, a.yerlesim, a.lr_vektor, getattr(a, "lr_cikis", None),
                          getattr(a, "lr_gomme", None), getattr(a, "lr_lora", None), lr_genis)
    durum: dict[str, Any] = {"epok": 0, "konum": 0, "adim": 0, "gecmis": [], "donguler": [],
                             "egitim_sn": 0.0}
    kayit_sn = None
    if son is not None:
        meta, rng = yukle(son, model, opts)
        fark = kimlik_farki(meta["kimlik"], kimlik)
        if fark:
            raise SystemExit(f"KİMLİK UYUŞMAZ — {son} başka bir koşunun kaydı: {fark}. Yeni dizin verin.")
        durum = meta["durum"]
        kayit_sn = float(meta["yazma_sn"])
        torch.set_rng_state(rng["cpu"])
        if dev.type == "cuda" and rng["cuda"]:
            torch.cuda.set_rng_state_all(rng["cuda"])
        print(f"DEVAM: {son.name} (epok {durum['epok']}, adım {durum['adim']})", flush=True)
    elif kaynak_yol is not None and kaynak_meta is not None:
        k_iz = kaynak_meta["kimlik"].get("taban_parmak_izi")
        if k_iz is not None and k_iz != kimlik.get("taban_parmak_izi"):
            raise SystemExit(f"TABAN FARKLI — kaynak parmak izi {k_iz} ↔ bu makine {kimlik.get('taban_parmak_izi')}: "
                             "tohumlu taban başka bir GPU modelinde üretilmiş (BULGU-120-4); kaynağın GPU'sunda koşun")
        meta_k, rng = yukle(kaynak_yol, model, opts, izinli_eksik=ek_anahtar)
        durum = copy.deepcopy(meta_k["durum"])
        durum["kaynak"] = {"kayit": str(kaynak_yol), "zaman": meta_k.get("zaman"), "epok": durum["epok"],
                           "adim": durum["adim"], "ek_rank": ek_rank, "ek_tuz": int(a.ek_tuz) if ek_rank else None,
                           "ek_param": int(sum(model.get_parameter(k).numel() for k in ek_anahtar))}
        kayit_sn = float(meta_k["yazma_sn"])
        torch.set_rng_state(rng["cpu"])
        if dev.type == "cuda" and rng["cuda"]:
            torch.cuda.set_rng_state_all(rng["cuda"])
        print(f"KAYNAKTAN BAŞLANDI: {kaynak_yol} (epok {durum['epok']}, adım {durum['adim']}; ek rank {ek_rank}, "
              f"ek parametre {durum['kaynak']['ek_param']:,})", flush=True)
        durum["kaynak_baslangic"] = kaynak_baslangic_olc(model, dev, taban, ek, ek2, m_ek, durum.get("kalibrator"),
                                                         dizin, getattr(a, "kapi0_ref", None),
                                                         float(getattr(a, "kapi0_tol", 1e-4)))
    else:
        durum["baslangic"] = degerlendir(model, v["Xte"], v["yte"], dev, taban=taban,
                                         p=tahmin(model, v["Xte"], dev, m_te))
        print("başlangıç", durum["baslangic"], flush=True)
    if kayit_sn is None:
        kayit_sn = 6.0 * sum(int(p.numel()) for p in model.parameters()) / VARSAYILAN_YAZMA_HIZI
    t_bas = saat()
    butce = float(a.sure_saat) * 3600.0
    sonraki_kayit = t_bas + float(a.kayit_dk) * 60.0
    adim_sureleri: list[float] = []
    # Pay, iki süre kontrolü ARASINDAKİ tam tur süresinden kurulur (adım + veri + ara kayıt + epok sonu
    # değerlendirmesi); yalnız adımın hesap süresi turun geri kalanını görmez ve bütçe aşılabilir.
    tur_sureleri: list[float] = []
    onceki_kontrol: float | None = None
    dongu = {"baslangic_adim": durum["adim"], "aygit": str(dev), "amp": amp, "baslangic": _simdi()}
    neden = None
    bu_dongu = 0
    kayitlar = []
    while durum["epok"] < a.epok:
        perm = np.random.default_rng([a.tohum, durum["epok"]]).permutation(n_tr)
        # Epok içi kayıplar KAYITTA taşınır: döngü epok ortasında kesilirse devam eden oturumun epok
        # ortalaması yalnız kendi adımlarından kurulmasın (kesintisiz koşuyla aynı geçmiş — K2).
        kayiplar: list[float] = durum.setdefault("epok_kayip", [])
        while durum["konum"] < n_tr:
            simdi = saat()
            gecen = simdi - t_bas
            if onceki_kontrol is not None:
                tur_sureleri.append(simdi - onceki_kontrol)
            onceki_kontrol = simdi
            ort_tur = float(np.median(tur_sureleri)) if tur_sureleri else 0.0
            if butce - gecen < 1.25 * kayit_sn + 2.0 * ort_tur + GUVENLIK_SN:
                neden = "sure"
                break
            if a.adim_siniri and bu_dongu >= a.adim_siniri:
                neden = "adim_siniri"
                break
            idx = perm[durum["konum"]:durum["konum"] + a.bs]
            xb = torch.tensor(Xtr[idx], dtype=torch.float32, device=dev)
            yb = torch.tensor(ytr[idx], dtype=torch.long, device=dev)
            mb = torch.tensor(m_tr[idx], dtype=torch.float32, device=dev) if m_tr is not None else None
            qb = torch.tensor(q_tr[idx], dtype=torch.float32, device=dev) if q_tr is not None else None
            t0 = saat()
            kayiplar.append(adim_at(model, opts, xb, yb, a.yerlesim, amp, kanit_tavi(durum["epok"]), marj=mb,
                                    hedef_q=qb, alfa=alfa))
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            adim_sureleri.append(saat() - t0)
            durum["egitim_sn"] = float(durum["egitim_sn"]) + adim_sureleri[-1]
            durum["konum"] += len(idx)
            durum["adim"] += 1
            bu_dongu += 1
            if durum["adim"] % max(1, a.gunluk) == 0:
                print(f"  epok {durum['epok'] + 1} adım {durum['adim']} kayıp {np.mean(kayiplar[-a.gunluk:]):.4f}"
                      f" adım_sn {adim_sureleri[-1]:.2f} kalan_sa {(butce - (saat() - t_bas)) / 3600:.2f}",
                      flush=True)
            if saat() >= sonraki_kayit and durum["konum"] < n_tr:
                m = kaydet(dizin, model, opts, durum, kimlik, sakla=a.sakla)
                kayit_sn = float(m["yazma_sn"])
                kayitlar.append({"adim": durum["adim"], "sn": m["yazma_sn"], "mb_sn": m["hiz_mb_sn"]})
                print(f"  ARA KAYIT adım {durum['adim']}: {m['yazma_sn']} sn, {m['hiz_mb_sn']} MB/sn", flush=True)
                sonraki_kayit = saat() + float(a.kayit_dk) * 60.0
        if neden:
            break
        p_te = tahmin(model, v["Xte"], dev, m_te)
        d = degerlendir(model, v["Xte"], v["yte"], dev, taban=taban, p=p_te)
        kal = None
        if len(v["Xva"]):
            # Kalibrasyon hattın PARÇASI (Tur-119): doğrulama diliminde öğrenilir (model o satırları görmedi, test de
            # kalibratörü görmedi), testte ölçülür; kalibratör kayda girer → kaydın çıktısı olasılık olarak kullanılabilir.
            kal = platt_ogren(tahmin(model, v["Xva"], dev, m_va), v["yva"])
            dk = degerlendir(model, v["Xte"], v["yte"], dev, taban=taban, p=platt_uygula(kal, p_te))
            d["kalibre"] = {"a": kal["a"], "b": kal["b"], "n_dogrulama": int(kal["n"]), "brier": dk["brier"],
                            "bss": dk.get("bss"), "p_std": dk["p_std"]}
            durum["kalibrator"] = {"a": kal["a"], "b": kal["b"], "epok": durum["epok"] + 1}
        n_epok = durum["epok"] + 1
        np.save(dizin / f"p_te_epok{n_epok:02d}.npy", p_te.astype(np.float32))
        if ek is not None:
            # Tur-120 P13: TAZE test (eğitim döneminden sonra, özgün testle kesişmeyen satırlar). Ham ve kalibre olasılık
            # satır satır diske yazılır → kollar AYNI satırlarda eşleştirilmiş önyüklemeyle kıyaslanır (`tur120_peta kiyas`).
            d["ek_test"], _ = ek_test_olc(model, ek, dev, taban, m_ek, kal, dizin, "p_ek", f"epok{n_epok:02d}")
        if ek2 is not None:
            d["ek_test_2"], _ = ek_test_olc(model, ek2, dev, taban, None, kal, dizin, "p_ek2", f"epok{n_epok:02d}")
        d.update({"epok": n_epok, "egitim_kayip": float(np.mean(kayiplar)) if kayiplar else None})
        durum["gecmis"].append(d)
        durum["epok"] += 1
        durum["konum"] = 0
        durum["epok_kayip"] = []
        print("EPOK", d, flush=True)
    neden = neden or "bitti"
    dongu.update({"bitis_adim": durum["adim"], "adim_sayisi": bu_dongu, "neden": neden, "bitis": _simdi(),
                  "adim_sn_medyan": float(np.median(adim_sureleri)) if adim_sureleri else None,
                  "ara_kayitlar": kayitlar})
    durum["donguler"] = list(durum.get("donguler", [])) + [dongu]
    m = kaydet(dizin, model, opts, durum, kimlik, sakla=a.sakla)
    ozet = {"neden": neden, "epok": durum["epok"], "adim": durum["adim"], "kayit": str(dizin),
            "kayit_gb": _gb(m["toplam_bayt"]), "kayit_sn": m["yazma_sn"], "kayit_mb_sn": m["hiz_mb_sn"],
            "son_degerlendirme": durum["gecmis"][-1] if durum["gecmis"] else None}
    print("DONGU_OZET", json.dumps(ozet, ensure_ascii=False), flush=True)
    print("EGITIM_TAMAM" if neden == "bitti" else
          "SONRAKI_DONGU: aynı hücreyi yeni bir Colab oturumunda yeniden çalıştırın — son kayıttan sürer.",
          flush=True)
    return {"ozet": ozet, "durum": durum, "model": model, "opts": opts}


def _simdi() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- Colab: donanım + ölçüm
def _ram_gb() -> dict[str, float | None]:
    try:
        bilgi = Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
        d = {s.split(":")[0]: int(s.split()[1]) * 1024 for s in bilgi if ":" in s}
        return {"toplam": _gb(d["MemTotal"]), "bos": _gb(d["MemAvailable"])}
    except OSError:
        return {"toplam": None, "bos": None}


def _bos_ram_windows_gb() -> float | None:
    """Windows'ta kullanılabilir fiziksel bellek (GlobalMemoryStatusEx); başka platformda None."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        ms = _MS()
        ms.dwLength = ctypes.sizeof(_MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return _gb(ms.ullAvailPhys)
    except Exception:   # noqa: BLE001
        return None


def donanim(kayit_dizini: str | None, yazma_gb: float, f: int, bs: int) -> dict[str, Any]:
    r: dict[str, Any] = {"zaman": _simdi(), "ram_gb": _ram_gb(), "cpu": os.cpu_count(),
                         "torch": torch.__version__}
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        bos, top = torch.cuda.mem_get_info()
        r.update({"gpu": torch.cuda.get_device_name(0),
                  "cc": list(torch.cuda.get_device_capability(0)), "vram_toplam_gb": _gb(top),
                  "vram_bos_gb": _gb(bos), "amp_bf16": _amp_uygun(dev)})
        sayimlar = {y: sayim(y, f) for y in YAPILAR if y not in OLCUM_YAPILARI}
        butce = bos / 1e9 - GPU_SABIT_GIB * GIB / 1e9
        r["bu_makinede_en_buyuk"] = {yer: en_buyuk_sigan(sayimlar, butce, yer, bs, r["amp_bf16"])
                                     for yer in YERLESIMLER}
    else:
        r["gpu"] = None
    if kayit_dizini:
        d = Path(kayit_dizini)
        d.mkdir(parents=True, exist_ok=True)
        r["disk_bos_gb"] = _gb(shutil.disk_usage(d).free)
        if yazma_gb > 0:
            blok = np.random.default_rng(0).bytes(64 * 1024 * 1024)
            n = max(1, int(yazma_gb * 1e9 // len(blok)))
            yol = d / "_hiz_testi.bin"
            t0 = time.perf_counter()
            with open(yol, "wb") as fh:
                for _ in range(n):
                    fh.write(blok)
                fh.flush()
                os.fsync(fh.fileno())
            yaz = time.perf_counter() - t0
            t0 = time.perf_counter()
            with open(yol, "rb") as fh:
                while fh.read(64 * 1024 * 1024):
                    pass
            oku = time.perf_counter() - t0
            yol.unlink()
            r["yazma_mb_sn"] = round(n * len(blok) / yaz / 1e6, 1)
            r["okuma_mb_sn"] = round(n * len(blok) / oku / 1e6, 1)
    _yaz("donanim", r)
    print(json.dumps(r, ensure_ascii=False, indent=1), flush=True)
    return r


def olc(yapi: str, bs: int, f: int, adim: int, yerlesim: str, aygit: str | None, amp_iste: bool
        ) -> dict[str, Any]:
    """Seçilen yapılandırmayı gerçekten kur + `adim` eğitim adımı at: adım süresi, tepe VRAM (K3)."""
    dev = _aygit_sec(aygit)
    amp = bool(amp_iste) and _amp_uygun(dev)
    names = [f"f{i}" for i in range(f)]
    s = sayim(yapi, f)
    if yapi in TOHUM_YAPILARI:
        tahmin = H.tohum_bellek(yapi_tier_ov(yapi), bs, f, amp, *TOHUM_YAPILARI[yapi])
    elif yapi in TOHUM2_YAPILARI:
        tahmin = P.bellek(P.sayim(*yapi_tier_ov(yapi), f, TOHUM2_YAPILARI[yapi], uyarlayici_kipi(yapi)), bs)
    else:
        tahmin = bellek(s, yerlesim, bs, amp)
    r: dict[str, Any] = {"yapi": yapi, "aygit": str(dev), "yerlesim": yerlesim, "bs": bs, "f": f,
                         "amp": amp, "param": s["toplam"], "aktif": s["aktif"], "tahmin_gb": tahmin}
    if dev.type == "cuda":
        r["gpu"] = torch.cuda.get_device_name(dev)
        torch.cuda.reset_peak_memory_stats(dev)
    else:
        # CPU'da ayırma hatası OutOfMemoryError değildir; 27B'yi kurmaya kalkmak makineyi takas belleğine boğar.
        # Ana belleğe sığmayacağı TAHMİN edilen yapılandırma KURULMAZ (ölçüm yerine dürüst "sığmaz").
        bos = _ram_gb()["bos"] or _bos_ram_windows_gb()
        if bos is not None and tahmin["toplam"] > 0.8 * float(bos):
            r.update({"sigdi": False, "hata": f"CPU_RAM_YETMEZ (tahmin {tahmin['toplam']} GB > boş {bos} GB × 0,8)",
                      "kurulmadi": True})
            _yaz(f"olc_{yapi}_{yerlesim}_cpu", r)
            print(json.dumps(r, ensure_ascii=False, indent=1), flush=True)
            return r
    try:
        t0 = time.perf_counter()
        model = model_kur(yapi, names, 0, dev)
        r["kurulum_sn"] = round(time.perf_counter() - t0, 1)
        opts = optimizatorler(model, 1e-4, 0.0, yerlesim)
        rng = np.random.default_rng(0)
        ts = []
        for _ in range(adim):
            xb = torch.tensor(rng.standard_normal((bs, f)), dtype=torch.float32, device=dev)
            yb = torch.tensor(rng.integers(0, 2, bs), dtype=torch.long, device=dev)
            t1 = time.perf_counter()
            adim_at(model, opts, xb, yb, yerlesim, amp)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            ts.append(time.perf_counter() - t1)
            print(f"  adım {len(ts)}: {ts[-1]:.2f} sn", flush=True)
        r["adim_sn"] = [round(t, 3) for t in ts]
        med = float(np.median(ts[1:] if len(ts) > 1 else ts))
        r["adim_sn_medyan"] = round(med, 3)
        r["ornek_sn"] = round(bs / med, 1)
        if dev.type == "cuda":
            tepe = torch.cuda.max_memory_allocated(dev) / 1e9
            r["tepe_vram_gb"] = round(tepe, 2)
            r["tahmin_orani"] = round(tahmin["toplam"] / tepe, 3)
            r["K3_gecti"] = bool(abs(tahmin["toplam"] / tepe - 1.0) <= 0.25)
        # 10,5 saatlik döngüde (yükleme/kayıt payı ayrı) kaç örnek → veri kümeleri kaç epok
        ornek = r["ornek_sn"] * 10.0 * 3600
        r["dongu_basina_epok"] = {ad: round(ornek / n, 1) for ad, n in VERI_SATIR.items()}
        r["dongu_basina_epok"]["sentetik_6000"] = round(ornek / 6000, 1)
        r["sigdi"] = True
    except torch.OutOfMemoryError as e:
        r.update({"sigdi": False, "hata": str(e).splitlines()[0][:300]})
        if dev.type == "cuda":
            r["tepe_vram_gb"] = round(torch.cuda.max_memory_allocated(dev) / 1e9, 2)
    _yaz(f"olc_{yapi}_{yerlesim}_{r.get('gpu', 'cpu')}".replace(" ", "_"), r)
    print(json.dumps(r, ensure_ascii=False, indent=1), flush=True)
    return r


# 27B'nin bellek dışı (disk akışlı) eğitiminde adım başına disk trafiği, parametre başına bayt: ileri geçişte
# ağırlık OKUNUR; geri geçişte (noktalama yeniden hesabı + gradyan) ağırlık + momentum OKUNUR, güncellenmiş
# ağırlık + momentum YAZILIR. Doğrulanmış reçete fp32 ağırlık (4) + bf16 momentum (2); en tutumlu (DOĞRULANMAMIŞ)
# yerleşim bf16 ağırlık (2) + 8-bit momentum (1).
AKIS_YERLESIMLERI: dict[str, dict[str, float]] = {
    "dogrulanmis_fp32_agirlik_bf16_momentum": {"durum": 6.0, "okuma": 4.0 + 6.0, "yazma": 6.0},
    "dogrulanmamis_bf16_agirlik_8bit_momentum": {"durum": 3.0, "okuma": 2.0 + 3.0, "yazma": 3.0},
}
DONGU_SAAT = 10.5


def tera_projeksiyon(tek_blok: dict[str, Any], hw: dict[str, Any], f: int = OZELLIK_SAYISI,
                     bs: int = 64) -> dict[str, Any]:
    """TAM 27B TERA'nın ücretsiz Colab'da bir döngüsü: hesap = 32 × (ölçülen tek blok adımı; gövde dışı katmanları
    da blok sayan ÜST sınır), disk akışı = adım başına okuma+yazma / ölçülen disk hızı. Ayrıca durum yerel diske ve
    Drive'a (oturumlar arası tek kalıcı yer) sığıyor mu."""
    tam, tek = sayim("tera_e256", f), sayim("tera_tek_blok", f)
    P = tam["toplam"]
    r: dict[str, Any] = {"param": P, "blok": TERA_BLOK,
                         "blok_basina_param": round((P - tek["toplam"]) / (TERA_BLOK - 1)),
                         "tek_blok_adim_sn": tek_blok.get("adim_sn_medyan"), "dongu_saat": DONGU_SAAT, "bs": bs}
    t_blok = tek_blok.get("adim_sn_medyan")
    disk = hw.get("yazma_mb_sn")
    for ad, y in AKIS_YERLESIMLERI.items():
        durum_gb = y["durum"] * P / 1e9
        io_gb = (y["okuma"] + y["yazma"]) * P / 1e9
        s: dict[str, Any] = {"durum_gb": round(durum_gb, 1), "adim_basina_disk_gb": round(io_gb, 1),
                             "yerel_diske_sigar": (None if hw.get("disk_bos_gb") is None
                                                   else bool(durum_gb <= float(hw["disk_bos_gb"]))),
                             "ucretsiz_drivea_sigar": bool(durum_gb <= UCRETSIZ_DRIVE_GB),
                             "ram_e_sigar": (None if (hw.get("ram_gb") or {}).get("toplam") is None
                                             else bool(durum_gb <= float(hw["ram_gb"]["toplam"])))}
        if t_blok and disk:
            hesap = TERA_BLOK * float(t_blok)
            io = io_gb * 1e3 / float(disk)
            adim = hesap + io
            n = DONGU_SAAT * 3600 / adim
            # Oturumlar arası devam: her döngü durumu kalıcı yerden YÜKLER ve sonunda KAYDEDER (aynı disk hızıyla;
            # Drive FUSE genelde yerel diskten hızlı değildir). Kalıcı yer yeterince büyük olsa bile bu süre düşer.
            kayit_yukle = 2.0 * durum_gb * 1e3 / float(disk)
            n_kayitli = max(0.0, (DONGU_SAAT * 3600 - kayit_yukle) / adim)
            s.update({"hesap_sn": round(hesap, 1), "disk_sn": round(io, 1), "adim_sn": round(adim, 1),
                      "dongu_basina_adim": round(n, 1), "dongu_basina_ornek": round(n * bs),
                      "bir_epok_icin_dongu": {k: round(v / (n * bs), 2) for k, v in VERI_SATIR.items()},
                      "kayit_yukle_sn": round(kayit_yukle, 1),
                      "kalici_yer_yeterliyse_dongu_basina_adim": round(n_kayitli, 1),
                      "kalici_yer_yeterliyse_bir_epok_icin_dongu": (
                          {k: round(v / (n_kayitli * bs), 2) for k, v in VERI_SATIR.items()} if n_kayitli else None)})
        r[ad] = s
    r["hukum"] = ("DONGULER_ARASI_SURDURULEMEZ"
                  if not any(r[ad]["ucretsiz_drivea_sigar"] for ad in AKIS_YERLESIMLERI) else "SURDURULEBILIR")
    return r


def tera_27b(kayit_dizini: str | None, yazma_gb: float, bs: int, adim: int, f: int) -> dict[str, Any]:
    """Ücretsiz Colab'da TAM 27B TERA ölçümü (kullanıcı isteği: "27 milyarlık olacak, 2B değil"): (1) donanım +
    yerel disk hızı, (2) tam modeli GPU'da KURMA denemesi (sığmama kanıtı, tepe VRAM), (3) GERÇEK boyutlu tek
    blokta eğitim adımı, (4) 32 blok + disk akışı + Drive ile 10,5 saatlik döngü projeksiyonu."""
    import gc

    r: dict[str, Any] = {"donanim": donanim(kayit_dizini, yazma_gb, f, bs)}
    r["tam_kurulum"] = olc("tera_e256", bs, f, 1, "geri_yayilim", None, True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    r["tek_blok"] = olc("tera_tek_blok", bs, f, adim, "geri_yayilim", None, True)
    r["projeksiyon"] = tera_projeksiyon(r["tek_blok"], r["donanim"], f, bs)
    _yaz("tera_27b", r)
    print("TERA_27B", json.dumps(r["projeksiyon"], ensure_ascii=False, indent=1), flush=True)
    return r


# --------------------------------------------------------------------------- paket + defter
# Tur-181 (BULGU-181-1): `neural.evaluation_metrics` → `_ece_np` Tur-154'ten beri `nihai.ai.learning.kova_indeksi`'yi
# (o da `nihai.config` + loguru + python-dotenv'i) içe aktarır; liste bunları taşımıyordu → güncel kodla kurulan paket
# Colab'da İLK değerlendirmede ImportError verirdi (Tur-133 eski P19 paketini kullandığı için görünmedi). Paketin kendi
# başına koştuğu `test_tur181_27b_tamamla.test_paket_temiz_dizinde_kendi_basina_kosar` ile kilitli; Colab'da
# `pip install loguru python-dotenv` gerekir (betik kurar).
PAKET_DOSYALARI: tuple[str, ...] = (
    "nihai/__init__.py", "nihai/atomic_io.py", "nihai/console.py", "nihai/config.py", "nihai/ai/__init__.py",
    "nihai/ai/neural.py", "nihai/ai/learning.py", "research/__init__.py", "research/tur114_mega_gelistirme.py",
    "research/tur117_colab.py", "research/tur117_tohumlu.py", "research/tur118_kalibre.py",
    "research/tur120_peta.py")
PAKET_ADI = "nihai_colab_paket.zip"


def paket(cikti: Path, veri_csv: str | None, float32: bool = False) -> dict[str, Any]:
    """Colab'a yüklenecek tek zip: döngünün ihtiyaç duyduğu kod (nihai/ai/neural.py + bağımlılıkları) ve
    istenirse gerçek veri (.npz; `load_real_dataset` ile YERELDE çevrilir → Colab'da meta_features gerekmez)."""
    cikti.parent.mkdir(parents=True, exist_ok=True)
    r: dict[str, Any] = {"dosyalar": list(PAKET_DOSYALARI)}
    with zipfile.ZipFile(cikti, "w", zipfile.ZIP_DEFLATED) as z:
        for f in PAKET_DOSYALARI:
            z.write(REPO / f, f)
        if veri_csv:
            from research.train_neural import load_real_dataset

            X, y, names, purge = load_real_dataset(veri_csv)
            if float32:   # büyük küme (ör. 1,97 milyon satır): boyut yarıya iner, özellik hassasiyeti yeter
                X = X.astype(np.float32)
            buf = io.BytesIO()
            np.savez_compressed(buf, X=X, y=y, names=np.array(names), purge=np.array(int(purge or 0)))
            z.writestr("data/colab_veri.npz", buf.getvalue())
            r.update({"veri": veri_csv, "satir": int(len(X)), "ozellik": len(names), "purge": int(purge or 0),
                      "float32": bool(float32)})
    r["bayt"] = cikti.stat().st_size
    r["yol"] = str(cikti)
    print(json.dumps(r, ensure_ascii=False, indent=1), flush=True)
    return r


def _hucre(tur: str, kaynak: str) -> dict[str, Any]:
    satirlar = kaynak.strip("\n").split("\n")
    h: dict[str, Any] = {"cell_type": tur, "metadata": {},
                         "source": [s + "\n" for s in satirlar[:-1]] + satirlar[-1:]}
    if tur == "code":
        h.update({"execution_count": None, "outputs": []})
    return h


DEFTER_HUCRELERI: list[tuple[str, str]] = [
    ("markdown", """# NihaiAlgoritma — 27 milyarlık TERA, ücretsiz Colab (T4), 10–12 saatlik döngüler (Tur-117)

**Dürüst özet:** tam TERA (27,2 milyar) ücretsiz Colab'a TAM-RANK eğitimle SIĞMAZ — yalnız bf16 ağırlıkları 54 GB, T4'te
~15 GB VRAM, ~13 GB RAM, Drive 15 GB. Bu defter onu **tohumlu yerleşimle** (`tera_tohum`) eğitir: büyük ağırlıklar her
adımda bir tohumdan GPU'da yeniden üretilir (hiç saklanmaz); yalnız düşük ranklı farklar + küçük tensörler (≈190 milyon,
%0,7) eğitilir ve kaydedilir (≈1,1 GB). Her adımda 27,2 milyar parametrenin hepsi hesaba girer ama bu TAM-RANK eğitim
değildir. T4'te ölçüldü (Tur-119 ÖNCESİ): ilk adımlar ≈86–130 sn, eğitim ilerledikçe ≈200–430 sn, tepe VRAM 11,1 GB →
10,5 saatlik döngüde ≈100–200 adım (≈6–13 bin örnek). Yavaşlamanın nedeni bulundu ve düzeltildi (Tur-119 BULGU-119-1:
uzman gönderiminin dengesiz yolu geri geçişte aktif uzman başına ağırlık tensörü boyutunda bellek trafiği üretiyordu);
düzeltilmiş kodun adım süresi T4'te henüz ÖLÇÜLMEDİ — ilk iş aşağıdaki `olc` hücresini çalıştırıp ölçmektir.
Reçete Tur-117b T9'da ön-kayıtlı kapıyı geçen ayarlar (γ başlangıcı 0,1 + μP öğrenme hızı) + Tur-119'un iki girdi-hattı
düzeltmesidir (ölçek gömmesi 0,02; gömme sınıfı lr 1e-3). İkisi tanı kopyasında ön-kayıtlı kuralı geçti (AUC +0,040, 3/3
tohum); tam 27B'deki doğrulaması bu defterin ilk koşusudur — eski reçeteye dönmek için iki satırı `None` yapın.

1. Yerelde: `python -m research.tur117_colab --asama paket --veri-csv data/meta_dataset_live_1m_2026-09-23b.csv` →
   `nihai_colab_paket.zip` dosyasını Drive'da `MyDrive/nihai_colab/` klasörüne yükleyin.
2. Çalışma zamanı → Çalışma zamanı türünü değiştir → **T4 GPU**.
3. Hücreleri sırayla çalıştırın. Oturum düşerse (ya da 12 saat dolarsa) aynı hücreleri yeniden çalıştırın — son
   kayıttan sürer; kesintili eğitim kesintisizle aynı sonucu verir (deterministik kip). **Kayıt dizini Drive'da OLMALI:**
   çalışma zamanı kapanınca (ücretsiz ≤12 sa, Pro ≤24 sa) `/content` silinir — Tur-117b T10 bu yüzden kaybedildi.
4. Sekmeyi açık, bilgisayarı uyanık tutun (ücretsiz katmanda arka planda çalışma yok).
5. **Drive çöp kutusu:** eski kayıtlar silinince çöpe gider ve kotayı yer (her biri ≈1,1 GB). Birkaç döngüde bir
   Drive → Çöp kutusu → "Çöp kutusunu boşalt"."""),
    ("code", """# 1) Ayarlar — yalnız burayı düzenleyin
KOK = "/content/drive/MyDrive/nihai_colab"   # paket zip'i ve kayıtlar burada
YAPI = "tera_tohum"      # TAM 27B (tohumlu taban + düşük ranklı eğitim); küçük deneme için "tera_mini_tohum"
VERI = "data/colab_veri.npz"   # paketteki veri: varsayılan canlı CSV (16.198 satır); sentetik görev için "sentetik"
# En büyük gerçek küme (Tur-94, 1.969.661 satır): paketi yerelde şöyle kurun ve Drive'a yükleyin (~150 MB):
#   python -m research.tur117_colab --asama paket --veri-csv ~/nihai_hist/meta_dataset_hist_1m_2y_orta.csv --veri-float32 1
# T4'te 10,5 saatlik döngü ≈6–13 bin örnek görür → bu kümenin TEK epoğu ≈150–300 döngü sürer (Tur-119 öncesi ölçüm).
YERLESIM = "standart"    # kırpmalı factored_momentum (tohumlu yapıda ölçülen yerleşim)
LR = 0.00003125          # μP: 1e-3·64/2048 (Adam benzeri adımda lr ∝ 1/fan_in); T9'da kapıyı geçti (T5b'nin 1,8e-4'ü çöktü)
LR_VEKTOR = 0.001        # 1-B tensörler (γ, norm, sapma) genişlikten bağımsız
LR_CIKIS = 0.001         # başlık çıkış katmanı: fan_in'i genişlikle büyümez
GAMMA = 0.1              # LayerScale γ başlangıcı: 1e-4 ile donuk rastgele taban [CLS]'e bilgi taşımaz (T7 ölçümü)
LR_GOMME = 0.001         # girdi/gömme tensörleri + gruplu uzman sapmaları: genişlikten bağımsız (Tur-119); None = eski
OLCEK_GOMME = 0.02       # ölçek gömmesi: N(0,1) iken token enerjisinin %99,65'i tek sabit vektördü (Tur-119); None = eski
DOGRULAMA = 0.1          # eğitim kısmının son %10'u doğrulama dilimi → epok sonunda Platt kalibrasyonu (0 = kapalı)
SURE_SAAT = 10.5         # ücretsiz oturum ~12 saatte kesilir; kayıt payı bırakılır
KAYIT_DK = 180           # ara kayıt aralığı (dakika): kopmada en çok bu kadar iş kaybolur; sık kayıt Drive çöpünü doldurur
EPOK = 20
EK = " ".join(f"{b} {d}" for b, d in (("--lr-gomme", LR_GOMME), ("--olcek-gomme-std", OLCEK_GOMME)) if d is not None)
EK += f" --dogrulama-orani {DOGRULAMA}" if DOGRULAMA else ''"""),
    ("code", """from google.colab import drive

drive.mount("/content/drive")"""),
    ("code", """import os
import zipfile

zipfile.ZipFile(f"{KOK}/nihai_colab_paket.zip").extractall("/content/nihai")
os.chdir("/content/nihai")"""),
    ("code", """!nvidia-smi
!python -m research.tur117_colab --asama donanim --kayit-dizini {KOK}/kayit --yazma-gb 1"""),
    ("code", """# İsteğe bağlı ölçüm (~5 dk): bu oturumun GPU'sunda adım süresi + tepe VRAM
!python -m research.tur117_colab --asama olc --yapi {YAPI} --yerlesim {YERLESIM} --bs 64 --adim 3"""),
    ("code", """!python -m research.tur117_colab --asama kosu --yapi {YAPI} --veri {VERI} --yerlesim {YERLESIM} \
    --kayit-dizini {KOK}/kayit/{YAPI} --sure-saat {SURE_SAAT} --kayit-dk {KAYIT_DK} --epok {EPOK} --lr {LR}     --lr-vektor {LR_VEKTOR} --lr-cikis {LR_CIKIS} --gamma-baslangic {GAMMA} --deterministik 0 {EK}"""),
    ("code", """# (Bilgi) Tam-rank 27B neden sığmıyor: tam modeli kurma denemesi + gerçek boyutlu tek blok + disk akışı projeksiyonu
!python -m research.tur117_colab --asama tera27 --kayit-dizini /content/olcum --yazma-gb 2 --adim 4"""),
]


def defter(yol: Path = DEFTER) -> dict[str, Any]:
    nb = {"nbformat": 4, "nbformat_minor": 0,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}},
          "cells": [_hucre(t, k) for t, k in DEFTER_HUCRELERI]}
    yol.write_bytes((json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    print("yazıldı:", yol, flush=True)
    return nb


# --------------------------------------------------------------------------- rapor
def rapor() -> dict[str, Any]:
    karne: dict[str, Any] = {"tarih": "2026-11-07", "tur": 117, "plan": _oku("plan")}
    for ad in ("donanim", "tera_27b", "tohum_sayim", "t3", "tera_tohum_t4", "t5", "t6", "t7", "t8", "t9", "t10"):
        v = _oku(ad)
        if v:
            karne[ad] = v
    karne["olc"] = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("olc_*.json"))]
    KARNE.write_text(json.dumps(karne, ensure_ascii=False, indent=1), encoding="utf-8")
    print("karne:", KARNE, flush=True)
    return karne


def ayristirici() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--asama", required=True,
                    choices=["plan", "donanim", "olc", "tera27", "kosu", "paket", "defter", "rapor"])
    ap.add_argument("--yapi", choices=sorted(YAPILAR), default="mega")
    ap.add_argument("--yerlesim", choices=list(YERLESIMLER), default="geri_yayilim")
    ap.add_argument("--f", type=int, default=OZELLIK_SAYISI)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--adim", type=int, default=6)
    ap.add_argument("--aygit", default=None)
    ap.add_argument("--amp", type=int, choices=[0, 1], default=0,
                    help="bf16 autocast İSTEĞE bağlı (yalnız sm80+ kartlarda etkin). Varsayılan 0 = fp32: varsayılan 1 iken "
                         "T11, L4'te ön-kayıttaki 'fp32'nin aksine sessizce bf16 koşmuştu (Tur-119 BULGU-119-5)")
    ap.add_argument("--veri", default="sentetik")
    ap.add_argument("--n-satir", type=int, default=None)
    ap.add_argument("--kayit-dizini", default=None)
    ap.add_argument("--sure-saat", type=float, default=10.5)
    ap.add_argument("--kayit-dk", type=float, default=60.0)
    ap.add_argument("--sakla", type=int, default=2)
    ap.add_argument("--epok", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-vektor", type=float, default=None,
                    help="1-B tensörlerin (γ, norm, sapma) lr'si; verilmezse --lr (Tur-117b: matris lr'si genişlikle ölçeklenir)")
    ap.add_argument("--lr-cikis", type=float, default=None,
                    help="başlık çıkış katmanlarının lr'si (fan_in genişlikle büyümez); verilmezse --lr (Tur-117b T7)")
    ap.add_argument("--gamma-baslangic", type=float, default=None,
                    help="LayerScale γ başlangıç değeri (verilmezse mimarinin 1e-4'ü; Tur-117b T8)")
    ap.add_argument("--lr-gomme", type=float, default=None,
                    help="girdi/gömme tensörlerinin (tokenizer, [CLS], [SCALE], konum) ve gruplu uzman sapmalarının lr'si; "
                         "verilmezse --lr (Tur-119: μP bunlara genişlikten bağımsız lr der)")
    ap.add_argument("--olcek-gomme-std", type=float, default=None,
                    help="scale_type_embed ölçeği (verilmezse nn.Embedding'in N(0,1)'i; öteki gömmeler 0,02 — Tur-119)")
    ap.add_argument("--lr-lora", type=float, default=None,
                    help="tohumlu-2 yerleşiminin düşük ranklı B çarpanlarının lr'si (genişlikten bağımsız); verilmezse --lr "
                         "(Tur-120)")
    ap.add_argument("--genis", type=int, choices=[0, 1], default=0,
                    help="geniş yol (Wide & Deep): girdiden yön logitine doğrusal kestirme, sıfırla ilklenir (Tur-120 P13)")
    ap.add_argument("--lr-genis", type=float, default=None,
                    help="geniş yol ağırlıklarının lr'si (fan_in = özellik sayısı); verilmezse tur120_peta.LR_GENIS")
    ap.add_argument("--ek-test", default=None,
                    help="ek (taze) test .npz'si: her epok sonunda ölçülür, satır olasılıkları kayıt dizinine yazılır")
    ap.add_argument("--ek-test-2", default=None,
                    help="İKİNCİ ek test .npz'si (Tur-181): `--ek-test` gibi ölçülür, olasılıklar `p_ek2_*` adıyla yazılır")
    ap.add_argument("--baslangic-kayit", default=None,
                    help="kayıt dizininde kendi kaydı yoksa eğitime bu (başka dizindeki) SAĞLAM kayıttan başlanır: "
                         "ağırlıklar, optimizatör durumu, RNG ve epok/adım sayacı devralınır (Tur-181). Tarif aynı olmalı.")
    ap.add_argument("--ek-rank", type=int, default=0,
                    help="Tur-181: tohumlu bloklardaki her büyük matrise mevcut U·V'nin ÜSTÜNE bu rankta ek düşük ranklı "
                         "fark (V₂=0 → başlangıçta bit-denk). 0 = ek katman yok")
    ap.add_argument("--ek-tuz", type=int, default=1, help="ek katmanın sabit U₂ üretecinin tuzu (≥1; Tur-181)")
    ap.add_argument("--kapi0-ref", default=None,
                    help="Tur-181 KAPI-0: başlangıç kaydının `--ek-test` olasılıkları (ör. p_ek_epok02.npy); kayıttan "
                         "başlanan modelin ek test tahmini bundan `--kapi0-tol`'dan fazla saparsa EĞİTİM BAŞLAMAZ")
    ap.add_argument("--kapi0-tol", type=float, default=1e-4,
                    help="KAPI-0: %%99'luk mutlak olasılık farkı tavanı (ayrıca ortalama ≤ 1e-5, korelasyon ≥ 0,99999; "
                         "BULGU-181-2)")
    ap.add_argument("--taban-marj", default=None,
                    help="taban marjı .npz'si (research.tur120_agac_taban): dış ağacın log-odds'u yön logitine eklenir, "
                         "model kalıntıyı öğrenir (Tur-120 P15); satır sırası ham-X özetiyle denetlenir")
    ap.add_argument("--ogretmen", default=None,
                    help="damıtma öğretmeni (taban marjı biçiminde .npz): eğitim satırlarının örneklem-dışı ağaç olasılığı "
                         "yumuşak hedef olur, çıkarımda kullanılmaz (Tur-120 P16)")
    ap.add_argument("--damitma-alfa", type=float, default=0.0,
                    help="yön kaybı = (1 − α)·CE(y) + α·CE(öğretmen); yalnız --ogretmen ile (Tur-120 P16)")
    ap.add_argument("--dogrulama-orani", type=float, default=0.0,
                    help="eğitim kısmının son bu oranı doğrulama dilimi olur; epok sonunda Platt kalibrasyonu orada "
                         "öğrenilip testte ölçülür ve kayda yazılır (0 = kapalı; Tur-119)")
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--adim-siniri", type=int, default=0)
    ap.add_argument("--gunluk", type=int, default=10)
    ap.add_argument("--deterministik", type=int, choices=[0, 1], default=1,
                    help="koşu boyunca torch.use_deterministic_algorithms (BULGU-117-5; devamın bit-denkliği için)")
    ap.add_argument("--yazma-gb", type=float, default=1.0)
    ap.add_argument("--veri-csv", default=None)
    ap.add_argument("--veri-float32", type=int, choices=[0, 1], default=0,
                    help="pakete özellikleri float32 yaz (büyük küme: ~/nihai_hist/meta_dataset_hist_1m_2y_orta.csv)")
    ap.add_argument("--cikti", default=str(OUT / PAKET_ADI))
    return ap


def main(argv: list[str] | None = None) -> int:
    a = ayristirici().parse_args(argv)
    if not neural.TORCH_AVAILABLE:
        print("torch yok")
        return 1
    if a.asama == "plan":
        _plan_yazdir(plan(a.f, a.bs))
    elif a.asama == "donanim":
        donanim(a.kayit_dizini, a.yazma_gb, a.f, a.bs)
    elif a.asama == "olc":
        olc(a.yapi, a.bs, a.f, a.adim, a.yerlesim, a.aygit, bool(a.amp))
    elif a.asama == "tera27":
        tera_27b(a.kayit_dizini, a.yazma_gb, a.bs, a.adim, a.f)
    elif a.asama == "kosu":
        if not a.kayit_dizini:
            print("--kayit-dizini gerekli (Colab'da Drive altında bir klasör)")
            return 2
        kosu(a)
    elif a.asama == "paket":
        paket(Path(a.cikti), a.veri_csv, bool(a.veri_float32))
    elif a.asama == "defter":
        defter()
    else:
        rapor()
    return 0


if __name__ == "__main__":
    ensure_utf8_stdout()   # cp1254 konsolda Türkçe/özel karakter çökmesin
    raise SystemExit(main())
