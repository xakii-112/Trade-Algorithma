"""Tur-120 — "oynaklık artar" hedefinde TAVAN ölçümü + TAZE/BÜYÜK test kümesi.

Sorular: (1) bu veride (15 nedensel özellik, `tur118_hesap.kume`) doğrusal olmayan modeller ve daha çok veri
LR'nin (AUC ~0,763) üstüne ne ekler? (2) özgün 2.000 satırlık test dört kez kullanıldı → özgün 2.000 ÇIKARILMIŞ,
test döneminden rastgele 20.000 satırlık TAZE küme (`oynaklik_test20k.npz`) kurulur.

Adımlar: 1) havuzu kur, `kume` çıktısının diskteki `oynaklik_10k.npz` ile birebir aynılığını doğrula; 2) taze test
kümesi; 3) tavan A — aynı ilk 7.200 eğitim satırı (ölçekleme bunların ort./std'si; satır 7.200–8.000 doğrulama dilimi,
"en iyi" yalnız ona göre seçilir); 4) tavan B — öğrenme eğrisi (n = 7.200 / 28.800 / 115.200 / hepsi); 5) önyükleme SE ve
eşleştirilmiş AUC farkı; 6) `~/nihai_hist/tur120/tavan.json`.

Kullanım: python -m research.tur120_tavan [--cikti ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from nihai.console import ensure_utf8_stdout

N_TR, N_TE, N_VA = 8000, 2000, 800
N_EGITIM = N_TR - N_VA          # 7.200 — büyük sinir ağlarının eğitim satırı
N_TAZE = 20000
TOHUM_KUME, TOHUM_TAZE, TOHUM_EGRI, TOHUM_BOOT = 42, 4242, 7, 20261115
N_BOOT = 1000
N_JOBS = 4


def bolme_indisleri(F: Any, Y: Any, hedef: str = "oynaklik_artar") -> dict[str, Any]:
    """`tur118_hesap.kume`nin seçim mantığını AYNEN yeniden kurar; süzülmüş dizideki konumları döndürür."""
    from research import tur118_hesap as H

    y = Y[hedef]
    ok = y.notna().to_numpy() & F.notna().all(axis=1).to_numpy()
    F2, y2 = F[ok], y[ok]
    tr, te, kes, son = H.tarih_bolmesi(F2.index)
    rng = np.random.default_rng(TOHUM_KUME)
    zt = F2.index.to_numpy()
    tr_s = rng.choice(np.flatnonzero(tr), N_TR, replace=False)
    te_s = rng.choice(np.flatnonzero(te), N_TE, replace=False)
    tr_s = tr_s[np.argsort(zt[tr_s], kind="stable")]
    te_s = te_s[np.argsort(zt[te_s], kind="stable")]
    return {"F": F2, "y": y2, "tr": tr, "te": te, "tr_s": tr_s, "te_s": te_s, "zt": zt, "kes": kes, "son": son}


def taze_test(b: dict[str, Any]) -> np.ndarray:
    kalan = np.setdiff1d(np.flatnonzero(b["te"]), b["te_s"])
    sec = np.random.default_rng(TOHUM_TAZE).choice(kalan, N_TAZE, replace=False)
    return np.asarray(sec[np.argsort(b["zt"][sec], kind="stable")])


def metrikler(yte: np.ndarray, p: np.ndarray, taban: float) -> dict[str, float]:
    from sklearn.metrics import brier_score_loss, roc_auc_score

    bs0 = float(brier_score_loss(yte, np.full(len(yte), taban)))
    bs = float(brier_score_loss(yte, p))
    return {"auc": float(roc_auc_score(yte, p)), "brier": bs, "brier_sabit": bs0, "bss": 1.0 - bs / bs0,
            "p_std": float(np.std(p))}


def model_fabrikalari() -> dict[str, tuple[str, Callable[[], Any]]]:
    """Hiperparametreler ÖNCEDEN sabit (test üzerinde seçilmez). (aile, fabrika)."""
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier

    def hgb(**kw: Any) -> Callable[[], Any]:
        return lambda: HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1,
                                                      random_state=0, **kw)

    f: dict[str, tuple[str, Callable[[], Any]]] = {
        "lr": ("dogrusal", lambda: LogisticRegression(max_iter=3000)),
        "lr_c1e6": ("dogrusal", lambda: LogisticRegression(C=1e6, max_iter=5000)),
        "hgb_tur118": ("agac", hgb(max_iter=300, learning_rate=0.05)),
        "hgb_sig_d3": ("agac", hgb(max_iter=500, learning_rate=0.03, max_depth=3)),
        "hgb_yavas_l15": ("agac", hgb(max_iter=800, learning_rate=0.02, max_leaf_nodes=15, l2_regularization=1.0)),
        "hgb_kok_d2": ("agac", hgb(max_iter=500, learning_rate=0.05, max_depth=2)),
        "rf500": ("agac", lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=10, n_jobs=N_JOBS,
                                                         random_state=0)),
        "et500": ("agac", lambda: ExtraTreesClassifier(n_estimators=500, min_samples_leaf=10, n_jobs=N_JOBS,
                                                       random_state=0)),
    }
    f["mlp_64_32_x3"] = ("sinir", lambda: MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                                         alpha=1e-3, max_iter=500, random_state=0))
    if importlib.util.find_spec("xgboost") is not None:
        def xgb() -> Any:
            from xgboost import XGBClassifier

            return XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.8,
                                 colsample_bytree=0.8, n_jobs=N_JOBS, random_state=0, verbosity=0)

        f["xgb_d3"] = ("agac", xgb)
    return f


def olasilik(ad: str, fab: Callable[[], Any], Xtr: np.ndarray, ytr: np.ndarray,
             Xler: list[np.ndarray]) -> list[np.ndarray]:
    """Modeli eğitir, her X için P(y=1) döndürür. MLP: 3 tohum ortalaması."""
    if ad.startswith("mlp"):
        out = [np.zeros(len(X)) for X in Xler]
        for tohum in (0, 1, 2):
            m = fab()
            m.set_params(random_state=tohum)
            m.fit(Xtr, ytr)
            for i, X in enumerate(Xler):
                out[i] += m.predict_proba(X)[:, 1] / 3.0
        return out
    m = fab()
    m.fit(Xtr, ytr)
    return [m.predict_proba(X)[:, 1] for X in Xler]


def olcekle(Xfit: np.ndarray, *Xler: np.ndarray) -> list[np.ndarray]:
    mu, sd = Xfit.mean(0), Xfit.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return [(X - mu) / sd for X in (Xfit, *Xler)]


def onyukleme(yte: np.ndarray, pa: np.ndarray, pb: np.ndarray | None, n: int = N_BOOT,
              tohum: int = TOHUM_BOOT) -> dict[str, Any]:
    """AUC önyükleme SE (pa) ve, pb verilirse, eşleştirilmiş fark (pa − pb) %95 aralığı."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(tohum)
    N = len(yte)
    a, d = np.empty(n), np.empty(n)
    for i in range(n):
        ix = rng.integers(0, N, N)
        ya = yte[ix]
        if ya.min() == ya.max():       # tek sınıf — pratikte olmaz
            a[i] = d[i] = np.nan
            continue
        a[i] = roc_auc_score(ya, pa[ix])
        if pb is not None:
            d[i] = a[i] - roc_auc_score(ya, pb[ix])
    r: dict[str, Any] = {"auc_boot_se": float(np.nanstd(a, ddof=1))}
    if pb is not None:
        r.update({"fark_ort": float(np.nanmean(d)), "fark_ci95": [float(np.nanpercentile(d, 2.5)),
                                                                    float(np.nanpercentile(d, 97.5))],
                  "fark_sifiri_kapsiyor": bool(np.nanpercentile(d, 2.5) <= 0.0 <= np.nanpercentile(d, 97.5))})
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--cikti", default=str(Path.home() / "nihai_hist" / "tur120"))
    ap.add_argument("--kaynak", default=str(Path.home() / "nihai_hist" / "tur118" / "oynaklik_10k.npz"))
    a = ap.parse_args()
    out = Path(a.cikti)
    out.mkdir(parents=True, exist_ok=True)
    from research import tur118_hesap as H

    t0 = time.time()
    rapor: dict[str, Any] = {}

    # ---- 1) havuz + doğrulama
    print("panel kuruluyor ...", flush=True)
    F, Y = H.panel()
    npz, _ = H.kume(F, Y)
    z = np.load(a.kaynak, allow_pickle=False)
    Xd, yd, names_d = z["X"], z["y"], [str(s) for s in z["names"]]
    ayni_x = bool(Xd.shape == npz["X"].shape and np.array_equal(Xd, npz["X"]))
    ayni_y = bool(yd.shape == npz["y"].shape and np.array_equal(yd, npz["y"]))
    ayni_n = bool(np.array_equal(np.array(names_d), npz["names"]))
    dog: dict[str, Any] = {"X_ayni": ayni_x, "y_ayni": ayni_y, "names_ayni": ayni_n,
                           "disk_sekil": list(Xd.shape), "yeniden_sekil": list(npz["X"].shape)}
    if not (ayni_x and ayni_y and ayni_n):
        if Xd.shape == npz["X"].shape:
            fark = np.abs(Xd.astype(float) - npz["X"].astype(float))
            dog.update({"farkli_satir": int((fark > 0).any(axis=1).sum()), "farkli_kolon": int((fark > 0).any(axis=0).sum()),
                        "en_buyuk_fark": float(fark.max()), "y_farkli_satir": int((yd != npz["y"]).sum())})
    rapor["adim1_dogrulama"] = dog
    print("adim1:", dog, flush=True)

    # ---- 2) taze test kümesi
    b = bolme_indisleri(F, Y)
    del F, Y
    Fa = b["F"].to_numpy(float)
    ya = b["y"].to_numpy(float)
    taze_ix = taze_test(b)
    assert len(np.intersect1d(taze_ix, b["te_s"])) == 0, "taze test özgün 2.000 ile kesişiyor"
    assert len(np.unique(taze_ix)) == N_TAZE and b["te"][taze_ix].all()
    kolonlar = list(b["F"].columns)
    assert kolonlar == names_d, "sütun sırası özgün dosyayla aynı değil"
    Xt = Fa[taze_ix].astype(np.float32)
    yt = ya[taze_ix]
    np.savez_compressed(out / "oynaklik_test20k.npz", X=Xt, y=yt, names=np.array(kolonlar), purge=np.array(0))
    idx = b["F"].index
    egitim_son = idx[b["tr_s"]].max()
    taze_ilk, taze_son = idx[taze_ix].min(), idx[taze_ix].max()
    ozgun_te_ilk, ozgun_te_son = idx[b["te_s"]].min(), idx[b["te_s"]].max()
    satir_kes = {bytes(r.tobytes()) for r in Xd[N_TR:]}
    bayt_kesisim = int(sum(bytes(r.tobytes()) in satir_kes for r in Xt))
    rapor["adim2_taze_test"] = {
        "satir": int(len(yt)), "taban_oran": float(yt.mean()), "ozgun_test_taban": float(yd[N_TR:].mean()),
        "tarih_ilk": str(taze_ilk), "tarih_son": str(taze_son),
        "ozgun_test_ilk": str(ozgun_te_ilk), "ozgun_test_son": str(ozgun_te_son),
        "egitim_bolgesi_son_damga": str(egitim_son),
        "egitim_testten_once": bool(egitim_son < taze_ilk and egitim_son < ozgun_te_ilk),
        "konum_kesisimi": 0, "satir_bayt_kesisimi_ozgun_ile": bayt_kesisim,
        "sutun_sirasi_ayni": True, "yol": str(out / "oynaklik_test20k.npz"),
        "kes": b["kes"], "test_bas": b["son"], "test_havuzu": int(b["te"].sum()),
    }
    print("adim2:", rapor["adim2_taze_test"], flush=True)

    # ---- 3) tavan A (eğitim satırları DİSKTEKİ dosyadan)
    Xe, ye = Xd[:N_EGITIM].astype(float), yd[:N_EGITIM]
    Xv, yv = Xd[N_EGITIM:N_TR].astype(float), yd[N_EGITIM:N_TR]
    Xo, yo = Xd[N_TR:].astype(float), yd[N_TR:]
    Xz = Xt.astype(float)
    Xe_s, Xv_s, Xo_s, Xz_s = olcekle(Xe, Xv, Xo, Xz)
    taban = float(ye.mean())
    tabloA: dict[str, Any] = {}
    tahmin: dict[str, dict[str, np.ndarray]] = {}
    for ad, (aile, fab) in model_fabrikalari().items():
        ts = time.time()
        pv, po, pz = olasilik(ad, fab, Xe_s, ye, [Xv_s, Xo_s, Xz_s])
        tahmin[ad] = {"ozgun": po, "taze": pz}
        tabloA[ad] = {"aile": aile, "dogrulama": metrikler(yv, pv, taban), "ozgun_2000": metrikler(yo, po, taban),
                      "taze_20000": metrikler(yt, pz, taban), "sure_sn": round(time.time() - ts, 1)}
        print(f"A {ad:14s} val {tabloA[ad]['dogrulama']['auc']:.4f} ozgun {tabloA[ad]['ozgun_2000']['auc']:.4f} "
              f"taze {tabloA[ad]['taze_20000']['auc']:.4f} bss_taze {tabloA[ad]['taze_20000']['bss']:+.4f}", flush=True)
    dogrusal = [k for k, v in tabloA.items() if v["aile"] == "dogrusal"]
    dogrusal_degil = [k for k, v in tabloA.items() if v["aile"] != "dogrusal"]
    en_iyi_lin = max(dogrusal, key=lambda k: tabloA[k]["dogrulama"]["auc"])
    en_iyi_nl = max(dogrusal_degil, key=lambda k: tabloA[k]["dogrulama"]["auc"])
    rapor["adim3_tablo_A"] = {"taban_oran_egitim7200": taban, "modeller": tabloA,
                              "secim_olcutu": "dogrulama dilimi (satir 7200-8000) AUC",
                              "en_iyi_dogrusal": en_iyi_lin, "en_iyi_dogrusal_olmayan": en_iyi_nl}

    # ---- 4) öğrenme eğrisi
    tr_idx = np.flatnonzero(b["tr"])
    perm = np.random.default_rng(TOHUM_EGRI).permutation(tr_idx)
    tabloB: dict[str, Any] = {}
    fab_all = model_fabrikalari()
    for n in (7200, 28800, 115200, len(perm)):
        sec = perm[:n]
        Xn, yn = Fa[sec], ya[sec]
        Xn_s, Xz_n = olcekle(Xn, Xz)
        r: dict[str, Any] = {"n": int(n), "taban": float(yn.mean())}
        for ad in ("lr", "hgb_tur118"):
            ts = time.time()
            (pz,) = olasilik(ad, fab_all[ad][1], Xn_s, yn, [Xz_n])
            r[ad] = {**metrikler(yt, pz, float(yn.mean())), "sure_sn": round(time.time() - ts, 1)}
        tabloB[str(n)] = r
        print(f"B n={n:7d} lr {r['lr']['auc']:.4f}/{r['lr']['bss']:+.4f}  hgb {r['hgb_tur118']['auc']:.4f}/"
              f"{r['hgb_tur118']['bss']:+.4f}", flush=True)
    rapor["adim4_tablo_B"] = {"tohum": TOHUM_EGRI, "not": "n'ler tek permutasyonun ilk n'i (iç içe); test=taze 20k",
                              "tum_egitim_donemi_satir": int(len(perm)), "satirlar": tabloB}

    # ---- 5) belirsizlik
    bel: dict[str, Any] = {"n_boot": N_BOOT, "tohum": TOHUM_BOOT, "referans_dogrusal": en_iyi_lin,
                           "en_iyi_dogrusal_olmayan": en_iyi_nl}
    for etiket, yy, anahtar in (("taze_20000", yt, "taze"), ("ozgun_2000", yo, "ozgun")):
        bel[etiket] = {
            "lr_se": onyukleme(yy, tahmin[en_iyi_lin][anahtar], None)["auc_boot_se"],
            "en_iyi_nl_se": onyukleme(yy, tahmin[en_iyi_nl][anahtar], None)["auc_boot_se"],
            "fark_nl_eksi_lr": onyukleme(yy, tahmin[en_iyi_nl][anahtar], tahmin[en_iyi_lin][anahtar]),
        }
        print("bootstrap", etiket, bel[etiket], flush=True)
    rapor["adim5_belirsizlik"] = bel

    # ---- 6) kayıt
    rapor["sure_sn"] = round(time.time() - t0, 1)
    (out / "tavan.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nOZET (taze 20k | özgün 2k)  AUC / BSS")
    for ad, v in tabloA.items():
        print(f"  {ad:14s} {v['taze_20000']['auc']:.4f} / {v['taze_20000']['bss']:+.4f} | "
              f"{v['ozgun_2000']['auc']:.4f} / {v['ozgun_2000']['bss']:+.4f}")
    print(f"yazıldı: {out / 'tavan.json'}  ({rapor['sure_sn']} sn)")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
