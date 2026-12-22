"""Tur-120 P18 — YENİ ÖĞRETMENLE DAMITMA: 27B (TERA tohumlu) öğrencisi Ağaç-2 öğretmeninin (A12, P18a) olasılıklarını
26 bilgiyle öğrenir. Bu modül VERİYİ kurar (öğrenci girdisi, öğretmen marjları, kıyas kolları) ve hükmü verir; eğitim
Colab T4'te `research.tur117_colab --asama kosu` ile, kıyas `research.tur120_peta --asama kiyas` ile koşar.

Neden: P17 — 3,85 kat parametre ≈ +0,001, 4 kat veri +0,005. P18a — öğretmen ağaca 11 nedensel bilgi + 1.539 hisse verilince
taze D'de 0,7845 → 0,8126 (+0,0281); kazancın çoğu yeni bilgiden (aynı 30 hissede +0,0265). Öğrenci yalnız 15 bilgiyi
görürse öğretmenin bilgisinin kaynağını göremez → kullanıcı kararı (2026-11-22): öğrenci 26 bilgiyi görür.

EK ÖN-KAYIT — P18 (2026-11-22 ~18:40 yerel; P18'in hiçbir kolu koşulmadan. Görülenler: P18a'nın bütün sonuçları ve yeni
bilgilerin eksik-değer oranları/aralıkları — eğitim havuzunda iv %44, kazanc_gun %16, fomc_dk %97 eksik, rv5g %0,2;
rv12_dun_oran q99 2,6, en büyük 2,4e10):
  Öğrenci girdisi (26 sütun, `OZL26`): özgün 15 (DEĞİŞMEZ; P17 dosyasıyla bit-denk, assert) + 11 yeni, YALNIZ sinir ağı
    için şu dönüşümlerle (`ogrenci_girdisi`; öğretmen ham değerleri eksik değeriyle görür): rv5g eksik → aynı satırın rv_dun'u ·
    rv12_dun_oran [0, 10]'a kırpılır (aşırı değerler rv_dun ≈ 0'dan) · iv_dun ve iv_hv eksik → 0 (gerçek en küçük 0,09 / 0,34;
    "yok" işareti) · kazanc_gun eksik → 60 (tavan; ETF'ler ve ilk bilançodan önceki günler) · fomc_dk eksik (FOMC günü
    değil) → 300 (gerçek aralık −60 … 205; "açıklamaya uzak"). Dönüşümden sonra sonlu olmayan değer kalırsa durur.
  Veri: P17'nin 122.400 satırı AYNI sırayla (aktarım 115.200 = eğitim 103.680 + doğrulama 11.520 · iç test 7.200), Ağaç-2
    panelinden float32 bayt eşlemesiyle (`satir_esle`); etiketler birebir. Test D = P18a'nın D'si (`indis30.npz`), 15 sütunu
    `oynaklik_test20k_d.npz` ile bit-denk; sinir ağı için İLK kullanım.
  Öğretmen T2 = A12 (`hgb_ag2`, 30 hisse eğitim havuzu + ≈7,5 milyon diğer hisse satırı, 26 bilgi ham): aktarım satırlarına
    bloklu 5 katlı OOF (havuzun zaman sırasında 5 blok, ±7 gün arındırma; pencere DİĞER hisselerin satırlarından da çıkarılır —
    aynı anın piyasa bilgisi öğretmen etiketine sızmasın), iç teste ve D'ye tüm havuzla kurulan model (= P18a'nın A12'si;
    D olasılıkları kayıtlı `A12_D.npy` ile en çok 1e-6 farklı olmalı — denetim). Platt düzeltmesi (a·m + b) aktarımın EĞİTİM
    satırlarındaki (ilk 103.680) OOF marjlarıyla kurulur ve bütün marjlara uygulanır (diğer hisselerin taban oranı farkını
    giderir; test dönemindeki zaman kaymasını gideremez).
  Kollar (Colab T4; TD17'nin reçetesi birebir: `tera_tohum`, γ 0,1, ölçek gömme std 0,02, `--genis 1 --lr-genis 1e-2`,
    damıtma α 0,8, bs 256, 1 epok, lr 3,125e-5 / vektör, çıkış, gömme 1e-3, doğrulama 0,1, tohum 42, deterministik 0):
    TD18   26 bilgi + öğretmen T2 (kalibre)                                             ← ANA KOL
    TD18b  15 bilgi + eski öğretmen (`agac_taban_p17_115200.npz`) = TD17'nin tekrarı, D'de ← TABAN
    TD18c  15 bilgi + öğretmen T2 (kalibre)                                             ← bilgi; Colab süresi kalırsa
    Ağaç kolları (CPU, kıyasa dosyadan): T0 = A0_118 (eski öğretmen) · T2 = A12 ham · LR = kıyasın cetveli.
  KURAL-P18 (hüküm): Δ = AUC_D(TD18) − AUC_D(TD18b), eşleştirilmiş önyükleme (2.000 tekrar, tohum 0).
    Δ ≥ +0,003 VE %95 alt > 0 → DAHA_IYI: "yeni öğretmen + 26 bilgi 27B'yi iyileştiriyor" · |Δ| < 0,003 → ESIT ·
    Δ ≤ −0,003 → GERIDE · Δ ≥ +0,003 ama alt ≤ 0 → BELIRSIZ (`p18_hukmu`).
  KURAL-AF (bilgi): TD18c − TD18b (öğretmen etkisi, 15 bilgiyle) · TD18 − TD18c (girdi etkisi) · T2 − TD18 (öğretmene açık) ·
    TD18 − T0 · TD18 − LR.
  BEKLENTİ (dürüst): TD18b 0,775 … 0,785 (TD17 C'de 0,7796; A0_118 D'de C'den 0,003 düşük); Δ +0,010 … +0,025;
    TD18c − TD18b −0,002 … +0,005 (öğrenci öğretmenin bilgisini göremez); T2 − TD18 +0,005 … +0,015.
  ÖLÇÜM ÖNCESİ (karar etkisi yalnız toplu iş): TD18'in yapısıyla f=26, bs 256, 3 adım `olc`; tepe VRAM > 14,5 GB ya da bellek
    hatası → ÜÇ kol da bs 128 (lr aynı). Koşuda ilk 30 adımın medyanı > 200 sn → koşu durdurulur, rapora yazılır.
  SINIR: tek tohum; D özgün 30 hisseden; öğretmen evreni bugünün likit listesi (survivorship); `tera_tohum` eski yerleşimin
    tabanı GPU modeline bağlı (BULGU-120-4) → bütün kollar T4'te.
  KOŞU NOTU: f=26/bs 256 ölçümü 13,67 GB verdi (sığdı), ama TD18 30. adımdan sonra geri yayılımda bellek hatası verdi
    (rastgele girdi gerçek verideki dengesiz uzman yükünü göstermedi) → yedek kural: üç kol da bs 128 ile baştan.

P18 SONUCU (2026-11-23; `~/nihai_hist/tur120/p18.json`, iki T4, bs 128, tohum 42; D 20.000 satır):
  TD18 0,8076 · TD18b 0,7814 · T2 (yeni öğretmen, ham) 0,8126 · T0 (eski öğretmen) 0,7845 · LR 0,7881.
  KURAL-P18: TD18 − TD18b = +0,0262 [+0,0230, +0,0295] → DAHA_IYI. Bilgi: TD18 − T0 +0,0231 (sinir ağı çıkarımda ağaç
  olmadan eski öğretmeni geçti) · TD18 − T2 −0,0049 [−0,0070, −0,0028] (öğretmene açık; P17'de 0,0074) · TD18 − LR +0,0195.
  Ham Brier TD18 0,1649 ↔ T2 0,1646. TD18'in D tahmini 512'lik parçalarda belleğe sığmadı, 62 kez ikiye bölündü (sonuç aynı).
  TD18c (15 bilgi + yeni öğretmen) 0,7753: TD18c − TD18b −0,0061 [−0,0075, −0,0046] (yeni öğretmen tek başına ZARAR;
  beklenti −0,002…+0,005) · TD18 − TD18c +0,0323 [+0,0290, +0,0357] → artış öğretmen ve 26 bilgi birlikteyken. Kıyas
  VM2'de (VM1 boşta kesildi, TD18 ağırlıkları kayboldu; D olasılıkları MD5 eşit taşındı, ortak alanlar ilk kıyasla
  bit-denk).

Kullanım: python -m research.tur120_p18 --asama veri   (CPU ≈ 35 dk; çıktı ~/nihai_hist/tur120/p18/)
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nihai.console import ensure_utf8_stdout
from research import tur120_agac2 as M
from research import tur120_agac_taban as AT

HIST = Path.home() / "nihai_hist" / "tur120"
CIKTI = HIST / "p18"
OZL26: list[str] = M.OZGUN15 + M.YENI_OZELLIKLER
RV_ORAN_TAVAN = 10.0
IV_YOK = 0.0
FOMC_YOK = 300.0
K_KAT, PURGE_GUN = AT.K_KAT, AT.PURGE_GUN
DOGRULAMA = 0.1
A12_DENETIM_TOL = 1e-6


def ogrenci_girdisi(d: pd.DataFrame) -> np.ndarray:
    """Sinir ağının 26 sütunlu girdisi (float32). Özgün 15 sütun olduğu gibi; yeni 11 sütunda ön-kayıtlı dönüşümler."""
    X = d[OZL26].to_numpy(np.float64).copy()
    j = {c: OZL26.index(c) for c in M.YENI_OZELLIKLER}
    rv5, rvd = X[:, j["rv5g"]], X[:, j["rv_dun"]]
    eksik = np.isnan(rv5)
    rv5[eksik] = rvd[eksik]
    X[:, j["rv12_dun_oran"]] = np.clip(X[:, j["rv12_dun_oran"]], 0.0, RV_ORAN_TAVAN)
    for c in ("iv_dun", "iv_hv"):
        s = X[:, j[c]]
        s[np.isnan(s)] = IV_YOK
    s = X[:, j["kazanc_gun"]]
    s[np.isnan(s)] = float(M.KAZANC_TAVAN)
    s = X[:, j["fomc_dk"]]
    s[np.isnan(s)] = FOMC_YOK
    X32 = X.astype(np.float32)
    if not np.isfinite(X32).all():
        kotu = [OZL26[i] for i in np.flatnonzero(~np.isfinite(X32).all(0))]
        raise ValueError(f"öğrenci girdisinde sonlu olmayan değer kaldı: {kotu}")
    return X32


def egitim_satiri(n_egitim: int) -> int:
    """Öğrencinin EĞİTİM satırı sayısı (`tur117_colab.veri_yukle(dogrulama=0.1)` ile aynı formül) — Platt yalnız bunlarla."""
    return n_egitim - int(n_egitim * DOGRULAMA)


def platt_fit(m: np.ndarray, y: np.ndarray, iterasyon: int = 100) -> tuple[float, float]:
    """σ(a·m + b) ile y'nin log-olabilirliğini en büyükleyen (a, b) — Newton; kesişimsiz/ölçeksiz başlangıç (1, 0)."""
    m, y = np.asarray(m, dtype=float), np.asarray(y, dtype=float)
    # Tur-135 (BULGU-135-8M9, Gemini 8. denetim): tek bir NaN/inf girdi tüm Newton adımlarını NaN yapıp (nan, nan)
    # döndürüyordu. Sonlu olmayan çift dışarıda kalır (ölçülmemiş örnek kalibrasyona girmez).
    gecerli = np.isfinite(m) & np.isfinite(y)
    m, y = m[gecerli], y[gecerli]
    w = np.array([1.0, 0.0])
    A = np.column_stack([m, np.ones_like(m)])
    # Tur-134 (BULGU-134-M27, Gemini 7. denetim): sönümsüz ve cezasız Newton ayrılabilir veride (`linspace(−20, 20)`)
    # `exp` taşması + a = 210,45 ıraksaması üretiyordu. Koruma: eğime 1e-6·n L2 cezası + cezalı log-olabilirlik üstünde
    # geri izlemeli çizgi araması (her adım amacı artırır). İlk sürümdeki "adım ≤ 4" kapağı çizgi aramasız büyük ölçekli
    # gürültülü veride (m ∈ [−50, 50]) Newton'u −380'de takıltıyordu (MLE −207,7); olağan veride sonuç değişmez.
    ceza = np.diag([1e-6 * len(y), 0.0])

    def _amac(v: np.ndarray) -> float:
        z = A @ v
        return float(np.sum(y * z - np.logaddexp(0.0, z)) - 0.5 * v @ ceza @ v)

    for _ in range(iterasyon):
        with np.errstate(over="ignore"):
            p = 1.0 / (1.0 + np.exp(-(A @ w)))
        g = A.T @ (y - p) - ceza @ w
        Hs = (A * (p * (1.0 - p))[:, None]).T @ A + ceza + 1e-9 * np.eye(2)
        adim = np.linalg.solve(Hs, g)
        f0, t = _amac(w), 1.0
        while t > 1e-12 and _amac(w + t * adim) < f0 - 1e-12 * max(1.0, abs(f0)):
            t *= 0.5
        adim = t * adim
        w = w + adim
        if np.max(np.abs(adim)) < 1e-12:
            break
    return float(w[0]), float(w[1])


def platt_uygula(m: np.ndarray, a: float, b: float) -> np.ndarray:
    return a * np.asarray(m, dtype=float) + b


def blok_pencereleri(zt_sirali: np.ndarray, k: int, purge_gun: int) -> list[tuple[np.ndarray, Any, Any]]:
    """Zamana göre sıralı havuz k ardışık bloğa bölünür; her blok için (konumlar, t0, t1): eğitim pencere DIŞI olmalı."""
    pay = np.timedelta64(int(purge_gun), "D")
    return [(b, zt_sirali[b].min() - pay, zt_sirali[b].max() + pay) for b in AT.bloklar(len(zt_sirali), k)]


def oof_coklu(zt_sirali: np.ndarray, hedef_poz: np.ndarray, k: int, purge_gun: int,
              egit_tahmin: Callable[[Any, Any, np.ndarray], np.ndarray]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Havuzun (zamana göre sıralı) k bloğu için OOF marj: `egit_tahmin(t0, t1, hedef_konumlari)` [t0, t1] penceresi
    DIŞINDAKİ satırlarla (havuz VE diğer gruplar) eğitip o bloğun hedeflerini tahmin eder. Her hedef TAM BİR marj alır."""
    hedef_poz = np.asarray(hedef_poz)
    marjin = np.full(len(hedef_poz), np.nan)
    blok_id = np.full(len(zt_sirali), -1)
    pencereler = blok_pencereleri(zt_sirali, k, purge_gun)
    for j, (b, _, _) in enumerate(pencereler):
        blok_id[b] = j
    if (hedef_poz < 0).any() or (hedef_poz >= len(zt_sirali)).any():
        raise ValueError("hedef konumu havuz dışında")
    hb = blok_id[hedef_poz]
    ayrinti = []
    for j, (b, t0, t1) in enumerate(pencereler):
        hs = np.flatnonzero(hb == j)
        ayrinti.append({"blok": j, "n_blok": int(len(b)), "n_hedef": int(len(hs)), "t0": str(t0)[:10], "t1": str(t1)[:10]})
        if len(hs):
            marjin[hs] = egit_tahmin(t0, t1, hedef_poz[hs])
    if np.isnan(marjin).any():
        raise AssertionError("OOF marjı olmayan hedef satır var")
    return marjin, ayrinti


def pencere_disi(zt: np.ndarray, t0: Any, t1: Any) -> np.ndarray:
    """[t0, t1] penceresinin DIŞINDAKİ satırlar (eğitime girebilenler)."""
    return np.asarray((zt < t0) | (zt > t1))


def oof_egit_tahmin(zt_h: np.ndarray, zt_d: np.ndarray, egit: Callable[[np.ndarray, np.ndarray], Any],
                    tahmin: Callable[[Any, np.ndarray], np.ndarray]) -> Callable[[Any, Any, np.ndarray], np.ndarray]:
    """`oof_coklu`nun çağıracağı işlev: pencere HAVUZDAN VE diğer gruptan birlikte çıkarılır, sonra eğitilip tahmin edilir."""
    def f(t0: Any, t1: Any, hedef_poz: np.ndarray) -> np.ndarray:
        return tahmin(egit(pencere_disi(zt_h, t0, t1), pencere_disi(zt_d, t0, t1)), hedef_poz)
    return f


def p18_hukmu(fark: float, alt: float, esik: float = M.ESIK) -> str:
    """KURAL-P18 (TD18 − TD18b, D'de, eşleştirilmiş): DAHA_IYI · ESIT · GERIDE · BELIRSIZ · OLCULEMEDI (KURAL-A2 ile aynı dallar)."""
    return M.agac2_hukmu(fark, alt, esik)


def _sigmoid(m: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(m, dtype=float)))


def _metrik(y: np.ndarray, p: np.ndarray, taban: float) -> dict[str, float]:
    from research.tur120_peta import auc_sirali

    bs, bs0 = float(np.mean((p - y) ** 2)), float(np.mean((taban - y) ** 2))
    return {"auc": auc_sirali(y, p), "brier": bs, "bss": 1.0 - bs / bs0, "ort_p": float(np.mean(p)), "n": int(len(y))}


def veri_kur(hist: Path = HIST, cikti: Path = CIKTI) -> dict[str, Any]:
    t_bas = time.time()
    cikti.mkdir(parents=True, exist_ok=True)
    p30 = M.panel30()
    z = np.load(M.OUT / "testler" / "indis30.npz", allow_pickle=False)
    kes, son = str(z["kes"]), str(z["son"])
    z17 = np.load(hist / "oynaklik_p17_115200.npz", allow_pickle=False)
    X17, y17, n_eg = z17["X"], z17["y"].astype(float), int(z17["n_egitim"])
    n_tr = egitim_satiri(n_eg)

    # 1) satır eşlemesi ve öğrenci girdisi
    Fa32 = p30[M.OZGUN15].to_numpy(np.float32)
    idx = AT.satir_esle(Fa32, np.arange(len(p30)), X17)
    ya = p30["y"].to_numpy(float)
    assert np.array_equal(ya[idx], y17), "P17 etiketleri Ağaç-2 panelinde tutmuyor"
    X26 = ogrenci_girdisi(p30.iloc[idx])
    assert np.array_equal(X26[:, :15], X17), "özgün 15 sütun P17 dosyasıyla bit-denk değil"
    zd = np.load(hist / "oynaklik_test20k_d.npz", allow_pickle=False)
    D = p30.iloc[z["D"]]
    D26 = ogrenci_girdisi(D)
    assert np.array_equal(D26[:, :15], zd["X"]) and np.array_equal(D["y"].to_numpy(float), zd["y"].astype(float)), \
        "D'nin 15 sütunu/etiketi oynaklik_test20k_d.npz ile tutmuyor"
    yD = zd["y"].astype(float)

    # 2) havuz konumları (A12'nin girdi SIRASI korunur: p30.iloc[tr]; bloklar zaman sırasından)
    H = z["tr"]
    ts = p30.index.to_numpy()
    sira = np.argsort(ts[H], kind="stable")
    P = H[sira]
    poz = np.full(len(p30), -1, dtype=np.int64)
    poz[P] = np.arange(len(P))
    akt, ic = idx[:n_eg], idx[n_eg:]
    assert (poz[akt] >= 0).all(), "aktarım satırı eğitim havuzunda değil"
    assert (poz[ic] < 0).all(), "iç test satırı eğitim havuzunda (sızıntı)"
    havuz = p30.iloc[H]
    zt_h = ts[H]
    diger = M.egitim_satirlari("hisse", M.N_DIGER, kes, son, M.TOHUM_ORNEK)
    zt_d = diger.index.to_numpy()
    print(f"havuz {len(havuz):,} · diğer {len(diger):,} · aktarım {len(akt):,} · iç test {len(ic):,}", flush=True)

    def egit(maske_h: np.ndarray, maske_d: np.ndarray) -> Any:
        X, y = M.egitim_matrisi([havuz[maske_h], diger[maske_d]], OZL26)
        ts0 = time.time()
        m = M.model_fabrikasi("hgb_ag2").fit(X, y)
        print(f"  model {len(y):,} satır, {m.n_iter_} tur, {time.time() - ts0:.0f} sn", flush=True)
        return m

    def tahmin(m: Any, hedef_poz: np.ndarray) -> np.ndarray:
        return np.asarray(m.decision_function(p30.iloc[P[hedef_poz]][OZL26].to_numpy(np.float32)))

    # 3) OOF + tam model
    m_akt, ayrinti = oof_coklu(ts[P], poz[akt], K_KAT, PURGE_GUN, oof_egit_tahmin(zt_h, zt_d, egit, tahmin))
    tam = egit(np.ones(len(havuz), bool), np.ones(len(diger), bool))
    m_ic = tam.decision_function(p30.iloc[ic][OZL26].to_numpy(np.float32))
    m_D = tam.decision_function(D[OZL26].to_numpy(np.float32))
    a12_kayitli = np.load(M.OUT / "olasilik" / "A12_D.npy").astype(float)
    denetim = float(np.max(np.abs(_sigmoid(m_D) - a12_kayitli)))
    assert denetim <= A12_DENETIM_TOL, f"tam model P18a'nın A12'sini tekrarlamıyor (en büyük fark {denetim:.2e})"

    # 4) Platt (aktarımın EĞİTİM satırları) ve dosyalar
    a, b = platt_fit(m_akt[:n_tr], y17[:n_tr])
    veri_kal = platt_uygula(np.concatenate([m_akt, m_ic]), a, b)
    D_kal = platt_uygula(m_D, a, b)
    names26 = np.array(OZL26)
    veri26 = cikti / "oynaklik_p18_26.npz"
    d26 = cikti / "oynaklik_test20k_d26.npz"
    np.savez_compressed(veri26, X=X26, y=y17, names=names26, purge=np.array(0), n_egitim=np.array(n_eg))
    np.savez_compressed(d26, X=D26, y=yD, names=names26, purge=np.array(0))
    ortak: dict[str, Any] = {"k": K_KAT, "purge_gun": PURGE_GUN, "model": "A12_hgb_ag2_kalibre", "platt_a": a,
                             "platt_b": b, "n_havuz": len(P), "n_diger": len(diger)}
    np.savez(cikti / "ogretmen_p18_t2_26.npz", veri=veri_kal, ek_D=D_kal, veri_ozet_x=AT.ozet_x(X26),
             ek_D_ozet_x=AT.ozet_x(D26), **ortak)
    np.savez(cikti / "ogretmen_p18_t2_15.npz", veri=veri_kal, ek_D=D_kal, veri_ozet_x=AT.ozet_x(X17),
             ek_D_ozet_x=AT.ozet_x(zd["X"]), **ortak)
    for ad, p in (("T0_D", np.load(M.OUT / "olasilik" / "A0_118_D.npy")), ("T2_D", a12_kayitli),
                  ("T2k_D", _sigmoid(D_kal))):
        (cikti / ad).mkdir(exist_ok=True)
        np.save(cikti / ad / "p_ek_epok01.npy", np.asarray(p, dtype=np.float32))

    # 5) özet
    taban = float(np.mean(y17[:n_tr]))
    eski = np.load(hist / "agac_taban_p17_115200.npz", allow_pickle=False)["veri"][:n_eg]
    sonuc: dict[str, Any] = {
        "n_egitim": n_eg, "n_tr": n_tr, "ic_test": int(len(ic)), "taban_egitim": taban, "taban_D": float(yD.mean()),
        "platt": {"a": a, "b": b}, "a12_denetim_max_fark": denetim,
        "ogretmen_aktarim_oof": {"T2_ham": _metrik(y17[:n_eg], _sigmoid(m_akt), taban),
                                 "T2_kalibre": _metrik(y17[:n_eg], _sigmoid(veri_kal[:n_eg]), taban),
                                 "T0_eski": _metrik(y17[:n_eg], _sigmoid(eski), taban)},
        "ogretmen_ic_test": {"T2_kalibre": _metrik(y17[n_eg:], _sigmoid(veri_kal[n_eg:]), taban)},
        "D": {"T2_ham": _metrik(yD, a12_kayitli, taban), "T2_kalibre": _metrik(yD, _sigmoid(D_kal), taban),
              "T0": _metrik(yD, np.load(M.OUT / "olasilik" / "A0_118_D.npy").astype(float), taban)},
        "dolgu": {"rv5g": int(np.isnan(p30.iloc[idx]["rv5g"].to_numpy()).sum()),
                  "iv": int(np.isnan(p30.iloc[idx]["iv_dun"].to_numpy()).sum()),
                  "kazanc_gun": int(np.isnan(p30.iloc[idx]["kazanc_gun"].to_numpy()).sum()),
                  "fomc_dk": int(np.isnan(p30.iloc[idx]["fomc_dk"].to_numpy()).sum()),
                  "rv12_dun_oran_kirpilan": int((p30.iloc[idx]["rv12_dun_oran"].to_numpy() > RV_ORAN_TAVAN).sum()),
                  "n": int(len(idx))},
        "ozet_x": {"veri26": AT.ozet_x(X26), "D26": AT.ozet_x(D26), "veri15": AT.ozet_x(X17), "D15": AT.ozet_x(zd["X"])},
        "kat": ayrinti, "sure_sn": round(time.time() - t_bas, 1)}
    (cikti / "veri.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    return sonuc


AF_CIFTLERI: tuple[str, ...] = ("TD18c-TD18b", "TD18-TD18c", "TD18-T2", "TD18-T0", "TD18-LR", "TD18b-T0", "TD18b-T2",
                                "TD18b-LR", "T2-T0")


def hukum(kiyas: dict[str, Any]) -> dict[str, Any]:
    """`tur120_peta --asama kiyas` çıktısından KURAL-P18 (TD18 − TD18b) ve KURAL-AF (bilgi) çiftleri. TD18 ya da TD18b
    yoksa hüküm OLCULEMEDI (eksik kol sessizce başka bir kıyasla doldurulmaz)."""
    cift = kiyas.get("ciftler", {}).get("TD18-TD18b")
    out: dict[str, Any] = {"auc": {k: v["auc"] for k, v in kiyas.get("kollar", {}).items()},
                           "af": {c: kiyas["ciftler"][c] for c in AF_CIFTLERI if c in kiyas.get("ciftler", {})},
                           "n": kiyas.get("n"), "taban_test": kiyas.get("taban_test")}
    if cift is None:
        out["kural_p18"] = {"hukum": "OLCULEMEDI", "neden": "TD18-TD18b çifti yok"}
    else:
        out["kural_p18"] = {**cift, "hukum": p18_hukmu(float(cift["fark"]), float(cift["alt"]))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--asama", choices=["veri", "hukum"], required=True)
    ap.add_argument("--kiyas", default=str(CIKTI / "kiyas_p18.json"), help="hukum: kıyas JSON'u")
    a = ap.parse_args()
    if a.asama == "veri":
        r = veri_kur()
        r.pop("kat", None)
    else:
        r = hukum(json.loads(Path(a.kiyas).read_text(encoding="utf-8")))
        (CIKTI.parent / "p18.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
