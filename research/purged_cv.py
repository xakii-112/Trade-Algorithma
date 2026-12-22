"""
purged_cv.py — Purged + embargolu K-fold CV ile meta-labeling modelini DÜRÜST değerlendir.

Neden (López de Prado, "Advances in Financial ML", Ch.7): tek 60/40 zaman-bölmesi tek bir
OOS noktası verir → şanslı/şanssız bölmeye karşı kırılgan. K-fold CV birden çok OOS penceresi
verir, AMA finansal seride satırlar zaman-bağımlı: bir foldun eğitimi test foldunun hemen
bitişiğindeki örnekleri içerirse SIZINTI olur. Çözüm:
  - PURGE: test penceresine zaman olarak değen eğitim örneklerini at.
  - EMBARGO: test penceresinden hemen SONRAKİ küçük bir bandı da eğitimden çıkar (otokorelasyon
    sinyalin test sınırını aşmasını engeller).

Bu, train_meta.py'nin tek-bölme kapı simülasyonunu TAMAMLAR: aynı "olasılık-eşiği filtresi
expectancy/PF'yi BASE'in üstüne çıkarıyor mu?" sorusunu K bağımsız OOS penceresinde sorar.
Kenar yalnız 1-2 foldda görünüp ortalamada kayboluyorsa = dayanıklı değil (train_meta'daki
EDGE_FINDINGS standardının zaman-serisi-doğru versiyonu).

Ayrıca PERMÜTASYON ÖNEMİ: her özelliği OOS'ta karıştırıp AUC düşüşünü ölçer → model GERÇEKTEN
neye bakıyor? (Sızıntı özellikleri burada anormal yüksek çıkar — teşhis aracı.)

    python -m research.purged_cv                          # en büyük dataset, logistic+gbm
    python -m research.purged_cv --model all --folds 5 --embargo 0.01
    python -m research.purged_cv --csv data/meta_dataset_pit_sp500_event_breakout_1d_2022-01-01.csv
    python -m research.purged_cv --model logistic --cpcv 6,2   # kombinatoryal: 15 bölme, 5 OOS patikası (Tur-123)
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys

import numpy as np
import pandas as pd

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except Exception:
        pass

from nihai.config import DATA_DIR
from nihai.signals.meta_features import FEATURE_NAMES, ensure_feature_columns

# train_meta.py'deki model sınıflarını ve metrikleri YENİDEN KULLAN (tek kaynak).
from research.train_meta import (  # noqa: E402
    GBMModel,
    LogisticModel,
    XGBModel,
    _auc,
    _pf_exp,
    chrono_sort,
)


def _build_model(kind: str, X: np.ndarray, y: np.ndarray, *, l2: float):
    if kind == "logistic":
        return LogisticModel.fit(X, y, l2=l2)
    if kind == "xgb":
        return XGBModel.fit(X, y)
    return GBMModel.fit(X, y)


def purged_folds(n: int, k: int, embargo: int, *, purge: int | None = None):
    """Zaman-sıralı [0..n) indekslerini k ardışık test bloğuna böl. Her test bloğu için
    eğitim = (blok - purge) ÖNCESİ ve (blok + embargo) SONRASI. Yield: (train_idx, test_idx).

    İKİ TARAFLI temizlik (López de Prado Ch.7):
      - SAĞ EMBARGO (embargo): test'ten hemen SONRAKİ bant eğitimden çıkar (otokorelasyon
        sinyalin test sınırını geriye aşmasını engeller).
      - SOL PURGE (purge): test'ten hemen ÖNCEKİ bant da eğitimden çıkar. B2 (2026-07-09)
        DÜZELTMESİ: eskiden sol taraf 'test'ten önce → güvenli' varsayılıp TÜM `[0, lo)`
        eğitime alınıyordu. AMA finansal etiket ileriye bakar (giriş t → sonuç t+horizon):
        test bloğuna BİTİŞİK bir eğitim satırının etiket penceresi test dönemine TAŞAR →
        gelecek-bilgisi eğitime sızar, OOS-AUC şişer. Sol purge bu sızıntıyı keser (kenarı
        UYDURMAZ; yalnız sahte şişkinliği kaldırır — sonuç daha katı/dürüst).
      purge=None → simetrik (embargo kadar). Etiket horizonu biliniyorsa purge>=horizon geç."""
    # Tur-130 (BULGU-130-42): negatif embargo kıstırılmıyordu → `embargo=-5` sol/sağ eğitim aralıklarını test bloğunun
    # İÇİNE taşıyıp 10 test satırını eğitime sızdırıyordu (`ml_hygiene.cpcv_splits` aynı girdiyi reddeder).
    if int(embargo) < 0:
        raise ValueError(f"embargo ≥ 0 olmalı (verilen {embargo})")
    # Tur-165 (BULGU-165-1): n < k iken `linspace` sınırları tekrarlanıp BOŞ test katları, embargo/purge kümeyi aşınca BOŞ
    # eğitim katları sessizce üretiliyordu (n=10, k=20 → 10 boş test; n=12, k=6, embargo=10 → 6/6 boş eğitim). Boş kümede
    # model kurma/AUC aşağı akışta ya çöker ya da anlamsız kat sayılır → kurulum anında açıkça reddedilir.
    if int(k) < 1 or int(n) < int(k):
        raise ValueError(f"her katın en az bir test satırı olmalı: n={n} ≥ k={k} gerekir")
    left_purge = embargo if purge is None else max(int(purge), 0)
    bounds = np.linspace(0, n, k + 1).astype(int)
    katlar = list(_katlar(n, k, embargo, purge, left_purge, bounds))
    bos = [i for i, (tr, _) in enumerate(katlar) if tr.size == 0]
    if bos:
        raise ValueError(f"purge/embargo eğitim kümesini boşaltıyor (kat {bos}; n={n}, k={k}, embargo={embargo}, purge={purge})")
    yield from katlar


def _katlar(n: int, k: int, embargo: int, purge: int | None, left_purge: int, bounds: np.ndarray):
    """`purged_folds` gövdesi (Tur-165: doğrulama için önce hepsi kurulur)."""
    for i in range(k):
        lo, hi = bounds[i], bounds[i + 1]
        test_idx = np.arange(lo, hi)
        left = np.arange(0, max(lo - left_purge, 0))  # SOL PURGE: etiket penceresi test'e taşmasın
        # SAĞ tarafı da horizon-purge et (Tur-12): finansal etiket İLERİYE bakar → test bloğunun
        # HEMEN SONRASINDAKİ eğitim satırlarının etiket penceresi test dönemiyle ÖRTÜŞÜR (López de
        # Prado iki tarafı da horizon kadar purge eder, üstüne embargo). B2 yalnız SOL'u horizon-aware
        # yapmıştı; sağ ham embargo kalınca kümeli/çok-sembollü veride sağ AZ-purge edilip OOS-AUC'yi
        # şişirebiliyordu (kenar UYDURMAZ ama sahte-DAYANIKLI verdikt riski). max(embargo, sol-purge).
        # Tur-128 (BULGU-128-54, Gemini 3. tur): yorumun söylediği gibi purge ÜSTÜNE embargo — açık purge verildiğinde
        # sağ boşluk purge + embargo (eskiden max: purge ≥ embargo iken embargo etkisizdi). purge=None → eskisi gibi.
        right = np.arange(min(hi + (left_purge + embargo if purge is not None else embargo), n), n)
        train_idx = np.concatenate([left, right])
        yield train_idx, test_idx


def suggest_purge(df: pd.DataFrame, *, q: float = 0.95, cap_frac: float = 1 / 3) -> int | None:
    """P2-1: SOL PURGE satır sayısını dataset'in kendi `bars_held`'inden türet.

    purged_folds SATIR indeksiyle çalışır ama etiket horizonu BAR cinsindendir; çok-sembollü
    event dataset'lerinde aynı bara birden çok satır düşer. Dönüşüm satır/bar yoğunluğuyla
    yapılır ve hep FAZLA-purge yönüne yuvarlanır — sızıntı yerine biraz eğitim verisi feda
    etmek dürüst taraftır.
      - horizon = q95(bars_held): tek aykırı işlem purge'ü şişirmesin (max değil).
      - rows_per_bar (ek-bulgu #2): KÜRESEL ortalama (n/benzersiz-bar) değil, bar başına
        satır sayısının q95'i (en az küresel ortalama). Kümeli veride (satırların çoğu birkaç
        yoğun barda) ortalama YEREL yoğunluğu hafife alıp AZ-purge ederdi (anti-muhafazakâr);
        yoğun barları gören yüksek-quantile fazla-purge yönünü korur.
      - bars_held yok/boş/≤0 → None (çağıran embargo-simetrik varsayılana düşer).
      - tavan cap_frac*n: dejenere fold önlemi (gerçekçi horizonların çok üstü; tavana
        çarpan bars_held zaten şüpheli veridir, uyarıyı çağıran verir).
    """
    if "bars_held" not in df.columns or len(df) == 0:
        return None
    bh = pd.to_numeric(df["bars_held"], errors="coerce").dropna()
    # Tur-166 (12Y-10): ±inf `dropna`dan geçer; inf'li q95 `int(ceil(inf))` ile OverflowError
    # veriyordu (purge hesabı çöküyordu). Sonlu olmayan bars_held ölçüm değildir.
    bh = bh[np.isfinite(bh.to_numpy(dtype=float)) & (bh > 0)]
    if bh.empty:
        return None
    q_val = float(bh.quantile(q))
    if not math.isfinite(q_val):
        return None
    horizon = int(np.ceil(q_val))
    n = len(df)
    rows_per_bar = 1.0
    if "entry_time" in df.columns:
        vc = df["entry_time"].astype(str).value_counts()
        if len(vc) > 0:
            # q95 yoğun barları görür; küresel ortalama tabanı korunur (ikisinin büyüğü).
            rows_per_bar = max(1.0, float(vc.quantile(0.95)), n / len(vc))
    purge = int(np.ceil(horizon * rows_per_bar))
    return min(purge, max(1, int(n * cap_frac)))


def permutation_importance(model, X: np.ndarray, y: np.ndarray, *, base_auc: float,
                           seed: int = 0) -> dict[str, float]:
    """Her özellik sütununu karıştırıp OOS-AUC düşüşünü ölç. Büyük düşüş = model o özelliğe
    güveniyor. Anormal büyük düşüş + mantıksız özellik = sızıntı şüphesi."""
    rng = np.random.default_rng(seed)
    drops: dict[str, float] = {}
    for j, name in enumerate(FEATURE_NAMES):
        # D3 (Tur-10): özellik başına tam X.copy() yerine tek sütunu yerinde permüte edip
        # GERİ YÜKLE (bit-exact: rng tüketimi ve değerler aynı; predict_proba X'i değiştirmez;
        # finally → istisna yolunda bile çağıranın X'i bozulmaz).
        orig = X[:, j].copy()
        try:
            X[:, j] = rng.permutation(orig)
            drops[name] = base_auc - _auc(y, model.predict_proba(X))
        finally:
            X[:, j] = orig
    return drops


def null_auc_baseline(kind: str, X_all: np.ndarray, y_all: np.ndarray, n: int, folds: int,
                      embargo: int, *, purge: int | None = None, l2: float = 1.0,
                      reps: int = 1) -> tuple[float, float] | None:
    """Etiket-karıştırma NULL taban (KALEM 2): y'yi permüte edip AYNI purged_folds döngüsüyle
    (permütasyon-önem ve kapı simülasyonu YOK) fold OOS-AUC ortalamasını hesapla. Gerçek
    sinyal/sızıntı yoksa gözlenen AUC bu tabandan AYRIŞMAMALI (kenar-yok ile tutarlı).

    rep başına default_rng(1000+rep) ile bağımsız permütasyon; dönüş (ort, std) rep'ler
    üstünden (reps=1 → std=0 → çağıran marj=max(0.02, 2·std) kullanır). Hiç fold
    değerlenemezse (tek-sınıf) None."""
    rep_means: list[float] = []
    for rep in range(reps):
        rng = np.random.default_rng(1000 + rep)
        y_perm = rng.permutation(y_all)
        aucs: list[float] = []
        for tr_idx, te_idx in purged_folds(n, folds, embargo, purge=purge):
            ytr = y_perm[tr_idx]
            # Tur-166 (12Y-10): tek sınıflı TEST fold'unda AUC tanımsızdır (`_auc` 0,5 uydurur) —
            # null tabanı o sahte 0,5'e doğru çekiyordu (CPCV kolundaki kuralla aynı).
            if len(np.unique(ytr)) < 2 or len(np.unique(y_perm[te_idx])) < 2:
                continue
            model = _build_model(kind, X_all[tr_idx], ytr, l2=l2)
            aucs.append(_auc(y_perm[te_idx], model.predict_proba(X_all[te_idx])))
        if aucs:
            rep_means.append(float(np.mean(aucs)))
    if not rep_means:
        return None
    return float(np.mean(rep_means)), float(np.std(rep_means))


def cpcv_yollari(bolmeler: list, n_groups: int) -> list[list[tuple[int, int]]]:
    """CPCV OOS PATİKALARI (López de Prado Ch.12): her grup C(N,k)·k/N bölmede test edilir; patika j,
    her grup için o grubu test eden j-inci bölmeyi seçer. Dönüş: patika başına [(grup, bölme_no)] —
    her patika TÜM grupları TAM BİR KEZ kapsar (tek bir OOS tarihi gibi)."""
    gruba_gore: dict[int, list[int]] = {g: [] for g in range(n_groups)}
    for si, (_, _, kombo) in enumerate(bolmeler):
        for g in kombo:
            gruba_gore[g].append(si)
    n_yol = min(len(v) for v in gruba_gore.values()) if gruba_gore else 0
    return [[(g, gruba_gore[g][j]) for g in range(n_groups)] for j in range(n_yol)]


def cpcv_degerlendir(kind: str, X_all: np.ndarray, y_all: np.ndarray, pnl_all: np.ndarray, n: int,
                     n_groups: int, n_test: int, embargo: int, *, purge: int | None, l2: float,
                     thr: float, null_reps: int = 0) -> dict | None:
    """Kombinatoryal purged CV (Tur-123; `nihai.ai.ml_hygiene.cpcv_splits` — yazılmış, testli, ÇAĞRILMAYAN
    araştırma aracıydı). Klasik K-fold her bloğu BİR KEZ test eder → TEK OOS patikası; CPCV C(N,k) bölme
    ve C(N,k)·k/N patika üretir → "kapı tabanı yeniyor mu?" sorusu tek bir tarih yerine bir patika
    DAĞILIMINDA sorulur (PBO'nun girdisi). Purge/embargo `purged_folds` ile aynı sözleşmededir.

    Patika AUC'si birleştirilmiş OOS tahminlerinden; patika kapısı aynı eşikle tutulan işlemlerin
    beklentisi ↔ TABAN (tüm satırlar — her patika tüm grupları kapsadığı için taban HER patikada aynıdır)."""
    from nihai.ai.ml_hygiene import cpcv_paths, cpcv_splits

    bolmeler = cpcv_splits(n, n_groups, n_test, embargo=embargo, purge=purge)
    yol_bilgi = cpcv_paths(n_groups, n_test)
    if not bolmeler or not yol_bilgi:
        print(f"  CPCV kurulamadı (n={n}, N={n_groups}, k={n_test})")
        return None
    sinir = np.linspace(0, n, n_groups + 1).astype(int)
    tahmin: dict[tuple[int, int], np.ndarray] = {}      # (bölme, grup) → o grubun OOS olasılıkları
    bolme_auc: list[float | None] = []
    for si, (tr_idx, te_idx, kombo) in enumerate(bolmeler):
        ytr = y_all[tr_idx]
        if len(np.unique(ytr)) < 2:
            print(f"  bölme {si} {kombo}: eğitimde tek sınıf, atlandı")
            continue
        model = _build_model(kind, X_all[tr_idx], ytr, l2=l2)
        pte = model.predict_proba(X_all[te_idx])
        yte = y_all[te_idx]
        # Tur-159 (10Y-11): tek-sınıflı test bölmesine sahte AUC=0.5 yerine None yaz.
        bolme_auc.append(_auc(yte, pte) if len(np.unique(yte)) >= 2 else None)
        konum = {int(i): j for j, i in enumerate(te_idx)}
        for g in kombo:
            satir = np.arange(sinir[g], sinir[g + 1])
            tahmin[(si, g)] = pte[[konum[int(i)] for i in satir]]
    yollar = cpcv_yollari(bolmeler, n_groups)
    base_pf, base_e, _ = _pf_exp(pnl_all)
    yol_sonuc: list[dict] = []
    for j, yol in enumerate(yollar):
        if any((si, g) not in tahmin for g, si in yol):
            continue                                       # atlanan bölme bu patikayı eksik bırakır
        p = np.concatenate([tahmin[(si, g)] for g, si in yol])
        auc = _auc(y_all, p)
        kept = pnl_all[p >= thr]
        g_pf, g_e, _ = _pf_exp(kept) if len(kept) >= 5 else (0.0, 0.0, 0.0)
        yol_sonuc.append({"yol": j, "auc": float(auc), "kept": int(len(kept)), "gate_e": float(g_e),
                          "gate_pf": float(g_pf), "olculdu": bool(len(kept) >= 5)})
        print(f"  patika {j}: OOS-AUC {auc:.3f} | kapı(≥{thr}) al {len(kept):>5} E {g_e:+7.1f} PF {g_pf:4.2f}"
              f" | taban E {base_e:+7.1f} PF {base_pf:4.2f}")
    if not yol_sonuc:
        print("  CPCV: tamamlanan patika yok")
        return None
    aucs = np.array([r["auc"] for r in yol_sonuc])
    olc = [r for r in yol_sonuc if r["olculdu"]]
    kazanan = sum(1 for r in olc if r["gate_e"] > base_e)
    gecerli_auc = [float(a) for a in bolme_auc if a is not None and math.isfinite(a)]
    ort_bolme = float(np.mean(gecerli_auc)) if gecerli_auc else None
    std_bolme = float(np.std(gecerli_auc)) if gecerli_auc else None
    bolme_txt = f"{ort_bolme:.3f} ± {std_bolme:.3f}" if ort_bolme is not None else "n/a"
    print(f"\n  CPCV N={n_groups} k={n_test}: {len(bolmeler)} bölme · {len(yol_sonuc)}/{yol_bilgi['n_paths']} patika")
    print(f"  bölme OOS-AUC ort {bolme_txt} · patika AUC "
          f"{aucs.mean():.3f} (min {aucs.min():.3f} / max {aucs.max():.3f})")
    separated: bool | None = None
    if null_reps > 0 and ort_bolme is not None:
        nb = _null_auc_bolmeler(kind, X_all, y_all, bolmeler, l2=l2, reps=null_reps)
        if nb is not None:
            margin = max(0.02, 2 * nb[1])
            separated = bool(ort_bolme > nb[0] + margin)
            print(f"  NULL taban (aynı CPCV bölmeleri, {null_reps} tekrar): ort {nb[0]:.3f} ± {nb[1]:.3f} "
                  f"(marj {margin:.3f}) → {'AYRIŞIYOR' if separated else 'AYRIŞMIYOR'}")
    durable = cpcv_hukum([r["auc"] for r in yol_sonuc], [r["gate_e"] for r in olc], base_e)
    if separated is not None:
        durable = durable and separated
    print(f"  KAPI vs TABAN: kapının tabanı yendiği patika {kazanan}/{len(olc)} (ölçülen) · "
          f"→ VERDİKT: {'DAYANIKLI (patika dağılımında)' if durable else 'kenar YOK / dayanıklı değil'}")
    return {"yontem": "cpcv", "n_groups": n_groups, "n_test": n_test, "n_splits": len(bolmeler),
            "n_paths": len(yol_sonuc),
            "split_aucs": [None if a is None else float(a) for a in bolme_auc],
            "auc": float(aucs.mean()), "auc_min": float(aucs.min()), "auc_max": float(aucs.max()),
            "paths": yol_sonuc, "base_e": float(base_e), "gate_wins": kazanan,
            "null_separated": separated, "durable": durable}


def cpcv_hukum(yol_auc: list[float], kapi_e: list[float], base_e: float) -> bool:
    """CPCV dayanıklılık hükmü — klasik K-fold verdiktinin (`main`) patika karşılığı: ortalama patika AUC > 0,53 VE
    kapı, ÖLÇÜLEN patikaların en fazla birinde tabana yenilir VE kapının ortalama beklentisi hem tabanın hem 0'ın
    üstünde. `kapi_e` yalnız kapının ölçüldüğü (≥5 işlem tutan) patikalardır; boşsa hüküm kurulmaz.
    bool(): numpy karşılaştırması np.bool_ döndürür ve JSON'a yazılamaz (BULGU-123-4)."""
    if not kapi_e or not yol_auc:
        return False
    if len(kapi_e) < max(3, len(yol_auc) - 1):
        return False
    kazanan = sum(1 for g in kapi_e if g > base_e)
    return bool(float(np.mean(yol_auc)) > 0.53 and kazanan >= max(1, len(kapi_e) - 1)
                and float(np.mean(kapi_e)) > max(base_e, 0.0))


def _null_auc_bolmeler(kind: str, X_all: np.ndarray, y_all: np.ndarray, bolmeler: list, *, l2: float,
                       reps: int) -> tuple[float, float] | None:
    """`null_auc_baseline`ın CPCV karşılığı: etiket karıştırılır, AYNI bölmelerde ortalama OOS-AUC."""
    rep_means: list[float] = []
    for rep in range(reps):
        y_perm = np.random.default_rng(1000 + rep).permutation(y_all)
        aucs = []
        for tr_idx, te_idx, _ in bolmeler:
            ytr = y_perm[tr_idx]
            yte_p = y_perm[te_idx]
            if len(np.unique(ytr)) < 2 or len(np.unique(yte_p)) < 2:
                continue
            m = _build_model(kind, X_all[tr_idx], ytr, l2=l2)
            aucs.append(_auc(yte_p, m.predict_proba(X_all[te_idx])))
        if aucs:
            rep_means.append(float(np.mean(aucs)))
    if not rep_means:
        return None
    return float(np.mean(rep_means)), float(np.std(rep_means))


def _cpcv_arg(deger: str | None) -> tuple[int, int] | None:
    if not deger:
        return None
    try:
        a, b = (int(x) for x in str(deger).split(","))
    except ValueError as e:
        raise argparse.ArgumentTypeError("--cpcv N,K biçiminde olmalı (ör. 6,2)") from e
    if a < 2 or b < 1 or b >= a:
        raise argparse.ArgumentTypeError("--cpcv: N ≥ 2 ve 1 ≤ K < N olmalı")
    return a, b


def main():
    ap = argparse.ArgumentParser(description="Purged+embargolu K-fold CV ile meta-labeling doğrula")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--json", default=None, help="Doğrulama ve özellik önemini JSON'a yaz")
    ap.add_argument("--model", default="both", choices=["logistic", "gbm", "xgb", "both", "all"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--embargo", type=float, default=0.01,
                    help="test'ten sonra eğitimden çıkarılan bant (toplam satırın oranı)")
    ap.add_argument("--purge", type=int, default=None,
                    help="sol purge (satır); verilmezse bars_held'den otomatik türetilir (P2-1)")
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--thr", type=float, default=0.55, help="kapı simülasyonu olasılık eşiği")
    ap.add_argument("--null-reps", type=int, default=5,
                    help="etiket-karıştırma NULL taban tekrar sayısı (0=atla). Gözlenen AUC "
                         "bu tabandan ayrışmıyorsa kenar-yok ile tutarlı (KALEM 2)")
    ap.add_argument("--cpcv", type=_cpcv_arg, default=None, metavar="N,K",
                    help="kombinatoryal purged CV (López de Prado Ch.12): N grup, K test grubu → C(N,K) "
                         "bölme, C(N,K)·K/N OOS patikası. Verilmezse klasik K-fold (bit-denk; Tur-123)")
    args = ap.parse_args()

    csv_path = args.csv
    if not csv_path:
        cands = sorted(glob.glob(str(DATA_DIR / "meta_dataset_*.csv")), key=os.path.getsize)
        if not cands:
            print("Dataset bulunamadı. Önce research/build_meta_dataset.py çalıştır.")
            return
        csv_path = cands[-1]
    df = pd.read_csv(csv_path)
    df, missing = ensure_feature_columns(df)
    if missing:
        print(f"UYARI: eski-şema dataset, {len(missing)} özellik nötr-dolduruldu: {missing}")
    df = chrono_sort(df)   # ek-bulgu #3: string değil datetime sıralaması (karışık format)
    n = len(df)
    embargo = int(round(n * args.embargo))
    # P2-1: sol purge'ü etiket horizonundan (bars_held) otomatik türet; --purge ile ezilebilir.
    purge = args.purge if args.purge is not None else suggest_purge(df)
    purge_txt = str(purge) if purge is not None else f"simetrik({embargo})"
    print(f"Dataset: {csv_path}")
    print(f"İşlem: {n} | sembol: {df['symbol'].nunique()} | kazanma %{100*df['label'].mean():.1f} | "
          f"fold={args.folds} embargo={embargo} purge={purge_txt} satır eşik={args.thr}")

    X_all = df[FEATURE_NAMES].to_numpy(float)
    y_all = df["label"].to_numpy(float)
    pnl_all = df["pnl"].to_numpy(float)

    models = {"both": ["logistic", "gbm"], "all": ["logistic", "gbm", "xgb"]}.get(
        args.model, [args.model])
    report = {"dataset": csv_path, "rows": n, "folds": args.folds, "embargo": embargo,
              "purge": purge, "models": {}}
    if args.cpcv:
        report["cpcv"] = list(args.cpcv)

    for kind in models:
        if args.cpcv:
            nG, nT = args.cpcv
            print(f"\n{'='*68}\n  MODEL = {kind.upper()}  —  CPCV N={nG} k={nT}\n{'='*68}")
            sonuc = cpcv_degerlendir(kind, X_all, y_all, pnl_all, n, nG, nT, embargo, purge=purge,
                                     l2=args.l2, thr=args.thr, null_reps=args.null_reps)
            if sonuc is not None:
                report["models"][kind] = sonuc
            continue
        print(f"\n{'='*68}\n  MODEL = {kind.upper()}  —  {args.folds}-fold purged CV\n{'='*68}")
        fold_aucs, fold_base_e = [], []
        # (kapı E, base E) ÇİFT olarak saklanır: kapı yalnız kept>=5 foldlarda ölçülür;
        # ayrı listelerde base HER foldda birikince ge>be karşılaştırması yanlış fold
        # çiftlerini kıyaslar ya da boyut uyuşmazlığıyla çöker (BULGU-12).
        fold_gate_pairs: list[tuple[float, float]] = []
        kept_n_tot = base_n_tot = 0
        imp_accum: dict[str, list[float]] = {f: [] for f in FEATURE_NAMES}
        for fi, (tr_idx, te_idx) in enumerate(purged_folds(n, args.folds, embargo, purge=purge)):
            ytr = y_all[tr_idx]
            if len(np.unique(ytr)) < 2:
                print(f"  fold {fi}: eğitimde tek sınıf, atlandı")
                continue
            model = _build_model(kind, X_all[tr_idx], ytr, l2=args.l2)
            Xte, yte, pnlte = X_all[te_idx], y_all[te_idx], pnl_all[te_idx]
            pte = model.predict_proba(Xte)
            auc = _auc(yte, pte) if len(np.unique(yte)) >= 2 else float("nan")
            base_pf, base_e, base_wr = _pf_exp(pnlte)
            kept = pnlte[pte >= args.thr]
            g_pf, g_e, g_wr = _pf_exp(kept) if len(kept) >= 5 else (0.0, 0.0, 0.0)
            if math.isfinite(auc):
                fold_aucs.append(auc)
            fold_base_e.append(base_e)
            if len(kept) >= 5:
                fold_gate_pairs.append((g_e, base_e))
            kept_n_tot += len(kept)
            base_n_tot += len(pnlte)
            flag = "  ←" if (len(kept) >= 5 and g_e > base_e and g_pf > 1.0) else ""
            auc_txt = f"{auc:.3f}" if math.isfinite(auc) else "n/a  "
            print(f"  fold {fi}: OOS-AUC {auc_txt} | base E {base_e:+7.1f} PF {base_pf:4.2f} "
                  f"| kapı(≥{args.thr}) al {len(kept):>4} E {g_e:+7.1f} PF {g_pf:4.2f}{flag}")
            if math.isfinite(auc):
                for f, d in permutation_importance(model, Xte, yte, base_auc=auc, seed=fi).items():
                    imp_accum[f].append(d)

        if not fold_aucs:
            continue
        auc_arr = np.array(fold_aucs)
        print(f"\n  ORTALAMA OOS-AUC: {auc_arr.mean():.3f} ± {auc_arr.std():.3f}  "
              f"(min {auc_arr.min():.3f} / max {auc_arr.max():.3f})")

        # KALEM 2: etiket-karıştırma NULL taban. Gözlenen AUC bu tabandan ayrışmıyorsa
        # kenar-yok ile tutarlı; ayrışıyorsa gerçek sinyal VEYA sızıntı (perm önemine bak).
        separated: bool | None = None
        if args.null_reps > 0:
            nb = null_auc_baseline(kind, X_all, y_all, n, args.folds, embargo,
                                   purge=purge, l2=args.l2, reps=args.null_reps)
            if nb is not None:
                null_mean, null_std = nb
                margin = max(0.02, 2 * null_std)
                separated = bool(auc_arr.mean() > null_mean + margin)
                print(f"  NULL taban (etiket-karıştırma, {args.null_reps} tekrar): "
                      f"ort {null_mean:.3f} ± {null_std:.3f}  (marj {margin:.3f})")
                print("  → " + ("gözlenen AUC null tabanından AYRIŞIYOR — gerçek sinyal VEYA "
                                "sızıntı; permütasyon önemine bak" if separated else
                                "gözlenen AUC null tabanından AYRIŞMIYOR (kenar-yok ile tutarlı)"))

        if fold_gate_pairs:
            ge = np.array([g for g, _ in fold_gate_pairs])
            be = np.array([b for _, b in fold_gate_pairs])
            pos_folds = int((ge > be).sum())
            print(f"  KAPI vs BASE: kapı E ort {ge.mean():+.1f} | base E ort {be.mean():+.1f} | "
                  f"kapı kazandığı fold {pos_folds}/{len(ge)} | tutma %{100*kept_n_tot/base_n_tot:.0f}")
            durable = (auc_arr.mean() > 0.53 and ge.mean() > be.mean()
                       and len(ge) >= max(3, len(fold_aucs) - 1)
                       # Tur-203 (BULGU-203-24): payda DEĞERLENDİRİLEN fold'lar (live_retrain ile aynı kural, 132-Y22)
                       and pos_folds >= max(1, len(fold_aucs) - 1)
                       and ge.mean() > 0)
            # KALEM 2: null hesaplandıysa AYRIŞMA da şart (AUC şans eseri yüksek olabilir).
            if separated is not None:
                durable = durable and separated
            print(f"  → VERDİKT: {'DAYANIKLI kenar sinyali (yine de forward/paper ile doğrula)' if durable else 'kenar YOK / dayanıklı değil (META_GATE kapalı kalmalı)'}")
        else:
            print("  → VERDİKT: eşiği geçen yeterli işlem yok → kenar YOK")

        # En etkili 8 özellik (ortalama OOS-AUC düşüşü)
        ranked = sorted(((np.mean(v) if v else 0.0, f) for f, v in imp_accum.items()), reverse=True)
        report["models"][kind] = {
            "auc": float(auc_arr.mean()), "auc_std": float(auc_arr.std()),
            "fold_aucs": fold_aucs, "null_separated": separated,
            "gate_pairs": fold_gate_pairs, "kept": kept_n_tot, "total": base_n_tot,
            "feature_importance": [{"feature": f, "auc_drop": float(d)} for d, f in ranked],
        }
        print("  En etkili özellikler (OOS-AUC düşüşü):  " +
              "  ".join(f"{f}={d:+.3f}" for d, f in ranked[:8]))
        # KALEM 2: sızıntı bayrağı — tek özellik AUC'yi tek başına taşıyorsa look-ahead şüphesi.
        if ranked and ranked[0][0] >= 0.08:
            top_drop, top_feat = ranked[0]
            print(f"  SIZINTI ŞÜPHESİ: '{top_feat}' AUC'yi tek başına taşıyor "
                  f"(+{top_drop:.3f}) — look-ahead/etiket-koreli özellik denetle.")
    if args.json:
        import json
        from pathlib import Path

        from nihai.atomic_io import atomic_write_text
        atomic_write_text(Path(args.json), json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
