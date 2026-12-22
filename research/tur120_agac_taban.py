"""Tur-120 — AĞAÇ TABAN MARJİNİ (artık öğrenme): gradyan-artırmalı ağacın log-odds çıktısı, sinir modelin çıkış
logit'ine eklenecek taban olarak (boosting'deki `init_score` gibi).

Sızıntı güvencesi: 36.000 satırlık eğitim kümesinin (`tr`, 28.800) marjinleri ZAMAN-BLOKLU K-katlı OOF ile üretilir
(her blok için eğitimden blok ± `purge_gun` takvim günü çıkarılır; etiketler çok günlük ufuklu); test kümeleri
(`te`, A, B) tüm eğitim-dönemi havuzuyla eğitilmiş modelden gelir (testler havuzda YOK — assert).

Satır sıraları `tur120_*` betiklerinin kurduğu veri dosyalarıyla BİREBİR doğrulanır (assert; gevşetilmez).
Kullanım: python -m research.tur120_agac_taban [--cikti ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from nihai.console import ensure_utf8_stdout

K_KAT, PURGE_GUN, MODEL_AD = 5, 7, "hgb_tur118"
N_NORAL_TR = 25920          # sinir modelin eğitim satırı (`veri_yukle(dogrulama=0.1)`) — BSS sabiti bunlardan


def ozet_x(X: Any) -> str:
    """`tur117_colab.veri_yukle`nin `ozet_x`i: HAM X float64'e çevrilip ölçeklemeden ÖNCE sha256[:16]."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(X).astype(float)).tobytes()).hexdigest()[:16]


def satir_esle(Fa32: np.ndarray, adaylar: np.ndarray, hedef_X: np.ndarray) -> np.ndarray:
    """`hedef_X` satırlarının (float32 bayt eşlemesi) `Fa32[adaylar]` içindeki indisini, hedef sırasıyla döndürür.
    Eksik satır, adaylar arasında ÇOK kez geçen satır (belirsiz) ya da tekrarlı hedef satır → ValueError."""
    sozluk: dict[bytes, int] = {}
    cokluk: set[bytes] = set()
    for i in adaylar:
        k = bytes(Fa32[i])
        if k in sozluk:
            cokluk.add(k)
        sozluk[k] = int(i)
    sonuc, gorulen = [], set()
    for r in np.asarray(hedef_X, dtype=np.float32):
        k = bytes(r)
        if k not in sozluk:
            raise ValueError("hedef satır adaylarda bulunamadı")
        if k in cokluk:
            raise ValueError("hedef satır adaylarda birden çok kez geçiyor (belirsiz)")
        if k in gorulen:
            raise ValueError("hedef satır tekrarlı")
        gorulen.add(k)
        sonuc.append(sozluk[k])
    return np.asarray(sonuc, dtype=np.int64)


def bloklar(n: int, k: int) -> list[np.ndarray]:
    """0..n-1 konumlarını k ardışık bloğa böler."""
    return [np.asarray(b) for b in np.array_split(np.arange(n), k)]


def purge_egitim_maskesi(zt_havuz: np.ndarray, blok: np.ndarray, purge_gun: int) -> np.ndarray:
    """Havuz konumları için bool maske: zamanı [blok_min − purge, blok_max + purge] DIŞINDA kalanlar eğitime girer."""
    pay = np.timedelta64(int(purge_gun), "D")
    t0, t1 = zt_havuz[blok].min() - pay, zt_havuz[blok].max() + pay
    return (zt_havuz < t0) | (zt_havuz > t1)


def oof_marjin(zt_havuz: np.ndarray, hedef_poz: np.ndarray, k: int, purge_gun: int,
               egit_tahmin: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Havuz (zamana göre sıralı) k zaman-bloğuna bölünür; `hedef_poz` (havuz konumları) için OOF marjin üretir.
    `egit_tahmin(egitim_konumlari, tahmin_konumlari)` → marjin. Her hedef satır TAM BİR marjin alır."""
    marjin = np.full(len(hedef_poz), np.nan)
    blok_id = np.full(len(zt_havuz), -1)
    for j, blok in enumerate(bloklar(len(zt_havuz), k)):
        blok_id[blok] = j
    hedef_blok = blok_id[hedef_poz]
    ayrinti = []
    for j, blok in enumerate(bloklar(len(zt_havuz), k)):
        egit = np.flatnonzero(purge_egitim_maskesi(zt_havuz, blok, purge_gun))
        hs = np.flatnonzero(hedef_blok == j)
        ayrinti.append({"blok": j, "n_blok": int(len(blok)), "n_egitim": int(len(egit)), "n_hedef": int(len(hs))})
        if len(hs):
            marjin[hs] = egit_tahmin(egit, hedef_poz[hs])
    if np.isnan(marjin).any():
        raise AssertionError("OOF marjini olmayan hedef satır var")
    return marjin, ayrinti


def _metrik(y: np.ndarray, m: np.ndarray, taban: float) -> dict[str, float]:
    from research.tur120_peta import auc_sirali

    p = 1.0 / (1.0 + np.exp(-m))
    bs, bs0 = float(np.mean((p - y) ** 2)), float(np.mean((taban - y) ** 2))
    return {"auc": auc_sirali(y, p), "brier": bs, "brier_sabit": bs0, "bss": 1.0 - bs / bs0, "n": int(len(y))}


def calistir(cikti: Path) -> dict[str, Any]:
    from research import tur118_hesap as H
    from research import tur120_tavan as T

    t_basla = time.time()
    F, Y = H.panel()
    b = T.bolme_indisleri(F, Y)
    del F, Y
    Fa, ya, zt = b["F"].to_numpy(float), b["y"].to_numpy(float), b["zt"]
    Fa32 = Fa.astype(np.float32)
    a_ix = T.taze_test(b)
    zb = np.load(cikti / "oynaklik_test20k_b.npz", allow_pickle=False)
    hb = set(map(bytes, zb["X"]))
    ek = np.random.default_rng(7).choice(np.setdiff1d(np.flatnonzero(b["tr"]), b["tr_s"]), 20800, replace=False)
    tr = np.concatenate([b["tr_s"], ek])
    tr = tr[np.argsort(zt[tr], kind="stable")]
    havuz = np.setdiff1d(np.setdiff1d(np.flatnonzero(b["te"]), b["te_s"]), a_ix)
    havuz = np.array([i for i in havuz if bytes(Fa32[i]) not in hb])
    te = np.random.default_rng(4244).choice(havuz, 7200, replace=False)
    te = te[np.argsort(zt[te], kind="stable")]

    z36 = np.load(cikti / "oynaklik_36k_p14.npz", allow_pickle=False)
    za = np.load(cikti / "oynaklik_test20k.npz", allow_pickle=False)
    assert np.array_equal(np.concatenate([Fa32[tr], Fa32[te]]), z36["X"]), "36k X satır sırası tutmuyor"
    assert np.array_equal(Fa32[a_ix], za["X"]), "A X satır sırası tutmuyor"
    assert np.array_equal(np.concatenate([ya[tr], ya[te]]), z36["y"].astype(float)), "36k etiket tutmuyor"
    assert np.array_equal(ya[a_ix], za["y"].astype(float)), "A etiket tutmuyor"
    b_ix = satir_esle(Fa32, np.flatnonzero(b["te"]), zb["X"])
    assert np.array_equal(ya[b_ix], zb["y"].astype(float)), "B etiket tutmuyor"

    P = np.flatnonzero(b["tr"])
    P = P[np.argsort(zt[P], kind="stable")]
    assert np.isin(tr, P).all(), "tr indisleri havuzda değil"
    for ad, ix in (("te", te), ("A", a_ix), ("B", b_ix)):
        assert not np.isin(ix, P).any(), f"{ad} test indisleri havuzda (sızıntı)"
    del Fa32
    zt_p = zt[P]
    poz = np.full(len(Fa), -1, dtype=np.int64)
    poz[P] = np.arange(len(P))
    fabrika = T.model_fabrikalari()[MODEL_AD][1]

    def egit_tahmin(egit: np.ndarray, tah: np.ndarray) -> np.ndarray:
        m = fabrika().fit(Fa[P[egit]], ya[P[egit]])
        return m.decision_function(Fa[P[tah]])

    marjin_tr, ayrinti = oof_marjin(zt_p, poz[tr], K_KAT, PURGE_GUN, egit_tahmin)
    for a in ayrinti:
        print("  kat", a, flush=True)
    tam = fabrika().fit(Fa[P], ya[P])
    m_te, m_a, m_b = (tam.decision_function(Fa[ix]) for ix in (te, a_ix, b_ix))

    veri = np.concatenate([marjin_tr, m_te]).astype(np.float64)
    np.savez(cikti / "agac_taban_p15.npz", veri=veri, ek_A=m_a.astype(np.float64), ek_B=m_b.astype(np.float64),
             veri_ozet_x=ozet_x(z36["X"]), ek_A_ozet_x=ozet_x(za["X"]), ek_B_ozet_x=ozet_x(zb["X"]),
             k=K_KAT, purge_gun=PURGE_GUN, model=MODEL_AD, n_havuz=len(P))

    taban = float(np.mean(z36["y"].astype(float)[:N_NORAL_TR]))
    for ad, m in (("A", m_a), ("B", m_b)):
        d = cikti / "p15" / f"T0_{ad}"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "p_ek_epok01.npy", (1.0 / (1.0 + np.exp(-m))).astype(np.float32))
    sonuc = {"model": MODEL_AD, "k": K_KAT, "purge_gun": PURGE_GUN, "n_havuz": int(len(P)), "taban_p": taban,
             "A": _metrik(za["y"].astype(float), m_a, taban), "B": _metrik(zb["y"].astype(float), m_b, taban),
             "te": _metrik(ya[te], m_te, taban), "oof_tr": _metrik(ya[tr], marjin_tr, taban),
             "kat_boyutlari": ayrinti,
             "ozet_x": {"veri": ozet_x(z36["X"]), "A": ozet_x(za["X"]), "B": ozet_x(zb["X"])},
             "sure_sn": round(time.time() - t_basla, 1)}
    (cikti / "p15").mkdir(parents=True, exist_ok=True)
    (cikti / "p15" / "agac_taban.json").write_text(json.dumps(sonuc, indent=1, ensure_ascii=False), encoding="utf-8")
    return sonuc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cikti", default=str(Path.home() / "nihai_hist" / "tur120"))
    s = calistir(Path(ap.parse_args().cikti))
    s.pop("kat_boyutlari")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
