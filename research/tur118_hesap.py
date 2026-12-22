"""Tur-118 — "önce hesapla, sonra 27B'yi çalıştır" döngüsü: 27B'nin hangi VERİ/HEDEF üzerinde öğrenebileceğini koşudan
ÖNCE ucuz, nedensel ölçümlerle belirler; Colab'a giden .npz'yi üretir; karşılaştırma modellerini aynı kümede koşar.

Kullanıcı kararı (2026-11-09): model 27B'de kalır; her koşudan önce hesap yapılır, koşu sonucu hesapla karşılaştırılır,
döngü tekrarlanır. Karşılaştırma modelleri (doğrusal, gradyan artırma) MODELİN YERİNE geçmez — "bu veride herhangi bir
modelin bulabileceği işaret var mı?" sorusunun cetvelidir (T10: 27B gerçek veride 0,502 aldı, veri tavanı ~0,52'ydi).

HESAP-1 (2026-11-09, T10 bölmesiyle): canlı 16 bin satır — LR 0,515 / HGB 0,523 (±0,010), Brier sabitle aynı;
  2 yıllık 1,97 milyon — LR 0,520 / HGB 0,528 (±0,001), BSS %0,3. Bu 25 özellikle YÖN hedefinde hiçbir model 0,55'e varmaz.
HESAP-2 (`hedefler`, 30 sembol SIP 1 dk → 5 dk, 2016–2026, her 30 dk örnek, tarih bölmesi %80 + 5 gün purge, test
  2024-10-09 → , 132 bin test örneği, aynı 15 nedensel özellik): yön 1 sa AUC 0,498 · yön gün sonu 0,497 · OYNAKLIK ARTAR
  (gelecek 1 sa gerçekleşen oynaklık > geçmiş 1 sa) 0,784 (BSS %22) · BÜYÜK HAREKET (|1 sa getiri| > eğitim medyanı) 0,718
  (BSS %16). Yön tahmin edilemiyor; oynaklık/büyüklük güçlü biçimde tahmin edilebilir (risk/boyutlama için yararlı).
HESAP-3 (`kume`, oynaklık artar, 8.000 eğitim / 2.000 test — 27B'nin bir döngüde göreceği boyut; tohum 42): eğitim taban
  0,352, test taban 0,334, sabit Brier 0,2228; LR AUC 0,763 (BSS %18,9), HGB 0,757 (BSS %18,5); AUC SE ≈ 0,014.

ÖN-KAYIT — T11 (2026-11-09 ~22:00; HESAP-1..3 görüldükten SONRA, T11'in hiçbir koşusu görülmeden yazıldı):
  Kurulum: tam 27B `--yapi tera_tohum`, T9 reçetesi (--gamma-baslangic 0.1 --lr 3.125e-5 --lr-cikis 1e-3 --lr-vektor 1e-3,
  bs 64, tohum 42, standart, --deterministik 0), veri `oynaklik_10k.npz` (HESAP-3 kümesi; 15 özellik; kronolojik 8.000
  eğitim + 2.000 test, purge 0 — tarih ayrımı kümede yapılmış), --epok 1 (125 adım), Colab T4, --sure-saat 10.5.
  KAPI (önceki turlarla aynı): epok sonu test AUC ≥ 0,55 VE gövde ACIK (p std ≥ 1e-4). Ek ölçüt (YARAR): Brier < 0,2228
  (sabit tahmini yenmek, BSS > 0). Karşılaştırma (kapı değil): LR 0,763.
  ÖNSEL BEKLENTİ: işaret güçlü ve büyük ölçüde doğrusal → 27B kapıyı GEÇER; AUC 0,60–0,76 aralığında, LR'nin altında kalması
  olası (tek epok, 125 adım; T9'da sentetik görevde Bayes 0,839'a karşı 0,582). Yayılım T9'daki gibi açık kalmalı.
  Durdurma yalnız ıraksama (4'lü kayıp > 1,5) ya da oturum kopması.
  DONANIM NOTU (2026-11-09 ~23:00, koşudan önce): T4 art arda 5 denemede atanamadı; kullanıcı "L4 kullan" dedi → kart
  Colab L4 (24 GB). Kurulum, reçete, veri ve kapı DEĞİŞMEDİ (fp32, --deterministik 0); yalnız hız/birim tüketimi farklı.
  BAŞLANGIÇ GÖZLEMİ (koşu başladıktan sonra, hiçbir eğitim adımı/epok sonucu görülmeden): eğitimsiz 27B AUC 0,563, Brier
  0,2315, p std 9,1e-4 (ACIK) — rastgele özellikler bu hedefte zaten bilgi taşıyor ve KAPI başlangıçta sağlanıyor. Kapı
  değiştirilmez; ama ÖĞRENME KANITI olarak bilgi taşıyan ölçütler: (i) AUC'nin başlangıçtan artışı (0,563 → ?) ve (ii) YARAR
  ölçütü Brier < 0,2228 (başlangıç 0,2315 bunu sağlamıyor). Hüküm ikisiyle birlikte okunur.
  DÜZELTME (koşudan sonra): `--amp` varsayılanı 1 ve L4 (sm89) bf16'yı desteklediği için T11 eğitimi ve epok sonu
  değerlendirmesi bf16 autocast ile koştu ("fp32" notu YANLIŞTI; T4'te amp kendiliğinden kapalıdır). Reçete aynı kaldı.
  T11 SONUCU (koşudan sonra): KAPI GEÇTİ (zaten başlangıçta sağlanıyordu) · ÖĞRENME VAR: AUC 0,563 → 0,646 (bf16 değerlendirme;
  aynı kayıt fp32 tahminle 0,718) · YARAR ham olarak SAĞLANMADI: Brier 0,2236 > 0,2228 (p std 2,6e-4 — olasılıklar dar). Kayıp
  1,009 → 0,915 (adım 120), eğitim kaybı 0,955; 125 adım L4'te ~8 sa 50 dk (adım 123 → 407 sn). Önsel beklenti (kapı geçer,
  AUC 0,60–0,76, LR'nin altında) tuttu. Kalibrasyon ayrı ön-kayıtla ölçüldü → `research/tur118_kalibre.py` (HESAP-5).

Kullanım: python -m research.tur118_hesap --asama hedefler|kume [--cikti ...]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nihai.console import ensure_utf8_stdout

KOK = Path.home() / "nihai_hist" / "noral_282m" / "sip_rth"
H = 12          # hedef ufku: 12 × 5 dk = 1 saat
ADIM = 6        # her 6. bar (30 dk) örnek
OZELLIKLER = ["r1", "r3", "r6", "r12", "r78", "rv12", "rv78", "rv_oran", "hacim_oran", "aralik", "bar_no",
              "gun_haftasi", "acilistan", "spy_r12", "spy_rv12"]
HEDEFLER = ("yon_1sa", "oynaklik_artar", "buyuk_hareket", "yon_gun_sonu")


def bes_dakika(d: pd.DataFrame) -> pd.DataFrame:
    """1 dk barlar → 5 dk barlar (açılış ilk, yüksek en yüksek, düşük en düşük, kapanış son, hacim toplam)."""
    d = d.sort_index()
    d = d[~d.index.duplicated()]
    d.index = pd.to_datetime(d.index)
    g = d.groupby(d.index.floor("5min"))
    b = pd.DataFrame({"o": g["open"].first(), "h": g["high"].max(), "l": g["low"].min(), "c": g["close"].last(),
                      "v": g["volume"].sum()})
    b = b[(b.c > 0) & np.isfinite(b.c)]
    b["gun"] = b.index.normalize()
    return b


def sembol_cercevesi(sym: str, kok: Path = KOK) -> pd.DataFrame | None:
    parcalar = [pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(kok, f"{sym}_*.parquet")))]
    parcalar = [p for p in parcalar if len(p)]
    return bes_dakika(pd.concat(parcalar)) if parcalar else None


def spy_ozellik(spy_b: pd.DataFrame) -> pd.DataFrame:
    slr = np.log(spy_b.c).diff()
    return pd.DataFrame({"spy_r12": np.log(spy_b.c / spy_b.c.shift(12)),
                         "spy_rv12": np.sqrt((slr ** 2).rolling(12).sum())}, index=spy_b.index)


def ozellik_hedef(b: pd.DataFrame, spy: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """NEDENSEL özellikler (yalnız t ve öncesi) + hedefler (t sonrası, yalnız aynı gün)."""
    c = b.c
    lr = np.log(c).diff()
    f = pd.DataFrame(index=b.index)
    for k in (1, 3, 6, 12, 78):
        f[f"r{k}"] = np.log(c / c.shift(k))
    f["rv12"] = np.sqrt((lr ** 2).rolling(12).sum())
    f["rv78"] = np.sqrt((lr ** 2).rolling(78).sum())
    f["rv_oran"] = f.rv12 / (f.rv78 / np.sqrt(78 / 12) + 1e-12)
    f["hacim_oran"] = b.v / (b.v.rolling(78).mean().shift(1) + 1)
    f["aralik"] = (b.h - b.l) / c
    f["bar_no"] = b.groupby("gun").cumcount()
    f["gun_haftasi"] = b.index.dayofweek
    f["acilistan"] = np.log(c / b.groupby("gun")["o"].transform("first"))
    f = f.join(spy, how="left") if spy is not None else f.assign(spy_r12=np.nan, spy_rv12=np.nan)
    gun = b["gun"]
    ayni_gun = gun.shift(-H) == gun
    ileri = np.log(c.shift(-H) / c)
    rv_ileri = np.sqrt((lr.shift(-1) ** 2).rolling(H).sum().shift(-(H - 1)))
    son_kapanis = b.groupby("gun")["c"].transform("last")
    y = pd.DataFrame(index=b.index)
    y["yon_1sa"] = (ileri > 0).astype(float).where(ayni_gun)
    y["oynaklik_artar"] = (rv_ileri > f.rv12).astype(float).where(ayni_gun)
    y["buyuk_hareket"] = ileri.abs().where(ayni_gun)             # eşik EĞİTİM medyanıyla sonra
    y["yon_gun_sonu"] = (np.log(son_kapanis / c) > 0).astype(float).where(f.bar_no < 66)
    return f[OZELLIKLER], y


def panel(kok: Path = KOK) -> tuple[pd.DataFrame, pd.DataFrame]:
    semboller = sorted({os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(kok, "*.parquet"))})
    spy_b = sembol_cercevesi("SPY", kok)
    spy = spy_ozellik(spy_b) if spy_b is not None else None
    F, Y = [], []
    for sym in semboller:
        b = sembol_cercevesi(sym, kok)
        if b is None or len(b) < 1000:
            continue
        f, y = ozellik_hedef(b, spy)
        sec = (f.bar_no % ADIM == 0) & (f.bar_no >= 12)
        F.append(f[sec])
        Y.append(y[sec])
    return pd.concat(F), pd.concat(Y)


def tarih_bolmesi(index: pd.Index, oran: float = 0.8, purge_gun: int = 5) -> tuple[np.ndarray, np.ndarray, str, str]:
    gunler = np.array(sorted(pd.DatetimeIndex(index).normalize().unique()))
    i = int(len(gunler) * oran)
    kes, son = gunler[i], gunler[min(len(gunler) - 1, i + purge_gun)]
    g = pd.DatetimeIndex(index).normalize()
    return np.asarray(g < kes), np.asarray(g > son), str(kes)[:10], str(son)[:10]


def olc(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray) -> dict[str, Any]:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score

    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    bs0 = float(brier_score_loss(yte, np.full(len(yte), float(ytr.mean()))))
    r: dict[str, Any] = {"egitim": int(len(ytr)), "test": int(len(yte)), "test_taban": float(yte.mean()), "brier_sabit": bs0}
    for ad, m in (("lr", LogisticRegression(max_iter=3000)),
                  ("hgb", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=True,
                                                         validation_fraction=0.1, random_state=0))):
        p = m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        bs = float(brier_score_loss(yte, p))
        r[ad] = {"auc": float(roc_auc_score(yte, p)), "brier": bs, "bss": 1 - bs / bs0, "p_std": float(np.std(p))}
    npos, nneg = int(yte.sum()), int(len(yte) - yte.sum())
    r["auc_se"] = float(np.sqrt((npos + nneg + 1) / (12 * npos * nneg)))
    return r


def hedefler(F: pd.DataFrame, Y: pd.DataFrame) -> dict[str, Any]:
    tr, te, kes, son = tarih_bolmesi(F.index)
    tam = F.notna().all(axis=1).to_numpy()
    out: dict[str, Any] = {"satir": int(len(F)), "egitim_son": kes, "test_bas": son, "hedefler": {}}
    for h in HEDEFLER:
        y = Y[h].copy()
        if h == "buyuk_hareket":
            y = (y > float(np.nanmedian(y[tr]))).astype(float).where(y.notna())
        m = tam & y.notna().to_numpy()
        out["hedefler"][h] = olc(F.to_numpy(float)[m & tr], y.to_numpy(float)[m & tr],
                                 F.to_numpy(float)[m & te], y.to_numpy(float)[m & te])
    return out


def kume(F: pd.DataFrame, Y: pd.DataFrame, hedef: str = "oynaklik_artar", n_tr: int = 8000, n_te: int = 2000,
         tohum: int = 42) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """27B için kronolojik küme: önce n_tr eğitim (zaman sıralı), sonra n_te test → `veri_yukle`nin %80/%20 bölmesine
    BİREBİR denk gelir (n_tr/(n_tr+n_te) = 0,8 olmalı)."""
    if abs(n_tr / (n_tr + n_te) - 0.8) > 1e-9:
        raise ValueError("n_tr/(n_tr+n_te) 0,8 olmalı (veri_yukle %80/%20 böler)")
    y = Y[hedef]
    ok = y.notna().to_numpy() & F.notna().all(axis=1).to_numpy()
    F, y = F[ok], y[ok]
    tr, te, kes, son = tarih_bolmesi(F.index)
    rng = np.random.default_rng(tohum)
    zt = F.index.to_numpy()
    tr_s = rng.choice(np.flatnonzero(tr), n_tr, replace=False)
    te_s = rng.choice(np.flatnonzero(te), n_te, replace=False)
    tr_s = tr_s[np.argsort(zt[tr_s], kind="stable")]
    te_s = te_s[np.argsort(zt[te_s], kind="stable")]
    X = np.concatenate([F.to_numpy(float)[tr_s], F.to_numpy(float)[te_s]]).astype(np.float32)
    yv = np.concatenate([y.to_numpy(float)[tr_s], y.to_numpy(float)[te_s]])
    npz = {"X": X, "y": yv, "names": np.array(list(F.columns)), "purge": np.array(0)}
    rapor = olc(X[:n_tr].astype(float), yv[:n_tr], X[n_tr:].astype(float), yv[n_tr:])
    rapor.update({"hedef": hedef, "kes": kes, "test_bas": son, "tohum": tohum, "egitim_taban": float(yv[:n_tr].mean())})
    return npz, rapor


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--asama", choices=["hedefler", "kume"], required=True)
    ap.add_argument("--cikti", default=str(Path.home() / "nihai_hist" / "tur118"))
    a = ap.parse_args()
    out = Path(a.cikti)
    out.mkdir(parents=True, exist_ok=True)
    F, Y = panel()
    if a.asama == "hedefler":
        r = hedefler(F, Y)
        (out / "hesap2.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        npz, r = kume(F, Y)
        np.savez_compressed(out / "oynaklik_10k.npz", X=npz["X"], y=npz["y"], names=npz["names"], purge=npz["purge"])
        (out / "hesap3.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    ensure_utf8_stdout()   # cp1254 konsolda Türkçe karakter çökmesin
    main()
