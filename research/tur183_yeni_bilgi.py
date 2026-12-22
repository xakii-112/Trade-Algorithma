"""Tur-183 — 27B İÇİN YENİ BİLGİ: öğretmenin (A12) görmediği nedensel bilgiler; önce 30 hissede ÖN TARAMA (yalnız işlemci).

Neden (Tur-181 + Tur-182): 27B'nin ağırlık sayısı (TD20/TD20b), fazladan epok (K20) ve öğretmenin kapasitesi (O1/O2) D'de
eşiği geçemedi. P18a'da kazancın çoğu YENİ BİLGİDEN geldi (+0,0265). Hedef (`tur118_hesap.ozellik_hedef`): sonraki 1 saatin
gerçekleşen oynaklığı (12 × 5 dk) son 1 saatinkinden (rv12) büyük mü (aynı gün). Öğretmen son saatin oynaklığını TEK sayı
(rv12) olarak görüyor; saatin İÇİNDEKİ eğilimi (oynaklık son 15–30 dakikada mı yoğunlaştı) ve sembolün o saat dilimindeki
tipik davranışını görmüyor.

Yeni bilgiler (`YENI6`, hepsi NEDENSEL — yalnız t ve öncesinin 5 dk barlarından; t'nin barı dahil, sonrası YOK):
  rv3_oran      √(son 3 barın lr²) / (rv12 · √(3/12))      — son 15 dk, saatin ortalamasına göre (1 = düz)
  rv6_oran      √(son 6 barın lr²) / (rv12 · √(6/12))      — son 30 dk
  hacim6_oran   son 6 barın hacmi / ondan önceki 6 barın hacmi
  aralik3_oran  son 3 barın ortalama (h−l)/c'si / son 12 barınki
  mevsim_log    aynı sembolde, aynı bar_no'da, ÖNCEKİ 20 işlem gününün (bugün HARİÇ; en az 10) log(rv_ileri / rv12)
                ortalaması — gün içi mevsimsellik; geçmiş günlerin hedef penceresi o gün içinde kapanmıştır
  spy_rv6_oran  SPY'ın rv6_oran'ı (piyasa genelinde saat içi eğilim)
  Sıfıra bölme (rv12 = 0, hacim 0) → NaN (ağaç eksik değerle çalışır); sonsuz değer kalmaz.

ÖN-KAYIT — Tur-183 ÖN TARAMA (2026-12-11 ~21:50 yerel; hiçbir kol eğitilmeden, yeni bilgilerin hiçbir sonucu görülmeden):
  Veri: özgün 30 hissenin EĞİTİM satırları (`agac2/testler/indis30.npz` "tr"; P18a'nın 30 hisse havuzu, 26 bilgi panelden)
    + YENI6 (bu modül, ts ile eşlenir). D ve E'ye DOKUNULMAZ (yalnız hüküm adımında, ayrı ön-kayıtla).
  İç bölme: eğitim satırlarının GÜNLERİ sıralanır; ilk %80 gün → uydurma, son %20 gün (ilk 5 gün arındırılır) → V.
  Kollar (`hgb_ag2`, tohum 0): P0 = 26 bilgi (A1'in bilgileri) · P1 = 26 + YENI6.
  KURAL-T183 (tarama): Δ = AUC_V(P1) − AUC_V(P0), eşleştirilmiş önyükleme (2.000, tohum 0).
    Δ ≥ +0,003 VE alt > 0 → TARAMA_GECTI: tam öğretmen (1.539 hisse) + D/E hükmü ayrı ön-kayıtla kurulur ·
    aksi → TARAMA_KALDI: bu bilgilerle yeni öğretmen kurulmaz, 27B yeniden damıtılmaz.
  KURAL-T183G (bilgi): P0 + tek tek her yeni bilgi (V'de, P0'a göre fark) — kaynak ayrımı.
  BEKLENTİ (dürüst): Δ +0,001 … +0,010 (en olası katkı rv3_oran/rv6_oran: oynaklık kümelenmesi son dakikalarda en güçlü;
    mevsim_log'un çoğunu ağaç bar_no'dan zaten öğreniyor).
  SINIR: tarama 30 hissede (493 bin satır); tam öğretmen 7,5 milyon diğer hisse satırı da görür (genelleme farklı olabilir);
    V eğitim döneminin sonudur, test dönemi değil; tek tohum.

TUR-183 SONUCU (2026-12-11 21:39 yerel; `~/nihai_hist/tur183/tarama.json`, `tarama.log`, 488 sn, "normalin altı" öncelik):
  Uydurma 393.372 satır · V 98.742 satır (taban 0,334). Yeni bilgilerde eksik pay ≈ 0 (mevsim_log %0,5: ilk 10 gün).
  V AUC: P0 0,81320 · P1 0,81497 · tek tek: rv3_oran 0,81359 · rv6_oran 0,81426 · hacim6_oran 0,81398 · aralik3_oran
    0,81387 · mevsim_log 0,81412 · spy_rv6_oran 0,81325 (her kol 1.000 turda; P0'ın kendisi de tavanda).
  KURAL-T183: P1 − P0 = +0,00177 [+0,00118, +0,00234] → **TARAMA_KALDI** (gerçek ama eşiğin altında). Tam öğretmen
    KURULMADI, D/E'ye dokunulmadı, 27B yeniden damıtılmadı.
  Okuma: saat içi oynaklık/hacim eğilimi ve gün içi mevsimsellik gerçek bilgi taşıyor (tek tek +0,0004…+0,0011, birlikte
    +0,0018) ama çoğu, öğretmenin zaten gördüğü rv12/rv_oran/hacim_oran/bar_no'nun içinde; P18a'nın +0,0265'lik "yeni gün
    bilgisi" sıçramasının yanında küçük. Beklentinin (+0,001…+0,010) alt ucunda.

Kullanım: python -m research.tur183_yeni_bilgi --asama tarama [--is-parcacigi 12]   (çıktı ~/nihai_hist/tur183/)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nihai.console import ensure_utf8_stdout

HIST = Path.home() / "nihai_hist"
CIKTI = HIST / "tur183"
ESIK = 0.003
TEKRAR = 2000
MEVSIM_GUN, MEVSIM_EN_AZ = 20, 10
UFUK = 12
YENI6 = ["rv3_oran", "rv6_oran", "hacim6_oran", "aralik3_oran", "mevsim_log", "spy_rv6_oran"]


def _bol(a: pd.Series, b: pd.Series) -> pd.Series:
    """a / b; b ≤ 0 ya da sonlu olmayan sonuç → NaN."""
    r = a / b.where(b > 0)
    return r.replace([np.inf, -np.inf], np.nan)


def saat_ici(b: pd.DataFrame) -> pd.DataFrame:
    """5 dk bar çerçevesinden (o/h/l/c/v/gun) bar düzeyinde rv3_oran, rv6_oran, hacim6_oran, aralik3_oran (nedensel)."""
    lr = np.log(b["c"]).diff()
    kare = lr ** 2
    rv12 = np.sqrt(kare.rolling(12).sum())
    out = pd.DataFrame(index=b.index)
    out["rv3_oran"] = _bol(np.sqrt(kare.rolling(3).sum()), rv12 * np.sqrt(3 / 12))
    out["rv6_oran"] = _bol(np.sqrt(kare.rolling(6).sum()), rv12 * np.sqrt(6 / 12))
    v6 = b["v"].rolling(6).sum()
    out["hacim6_oran"] = _bol(v6, v6.shift(6))
    ar = (b["h"] - b["l"]) / b["c"]
    out["aralik3_oran"] = _bol(ar.rolling(3).mean(), ar.rolling(12).mean())
    return out


def mevsim(b: pd.DataFrame, gun_sayisi: int = MEVSIM_GUN, en_az: int = MEVSIM_EN_AZ) -> pd.Series:
    """Aynı bar_no'da ÖNCEKİ `gun_sayisi` işlem gününün log(rv_ileri / rv12) ortalaması (bugün hariç; en az `en_az` gün).
    rv_ileri `tur118_hesap.ozellik_hedef` ile aynı tanım: sonraki 12 barın lr²'si, yalnız aynı gün."""
    lr = np.log(b["c"]).diff()
    kare = lr ** 2
    rv12 = np.sqrt(kare.rolling(UFUK).sum())
    gun = b["gun"]
    ayni_gun = gun.shift(-UFUK) == gun
    rv_ileri = np.sqrt((lr.shift(-1) ** 2).rolling(UFUK).sum().shift(-(UFUK - 1)))
    m = np.log(_bol(rv_ileri, rv12)).where(ayni_gun)
    m = m.replace([np.inf, -np.inf], np.nan)
    bar_no = b.groupby("gun").cumcount()
    tablo = pd.DataFrame({"gun": gun.to_numpy(), "bar_no": bar_no.to_numpy(), "m": m.to_numpy()})
    tum_gunler = pd.Index(tablo["gun"].unique()).sort_values()
    genis = tablo.pivot_table(index="gun", columns="bar_no", values="m", aggfunc="first").reindex(tum_gunler)
    ort = genis.rolling(gun_sayisi, min_periods=en_az).mean().shift(1)      # bugün HARİÇ
    uzun = ort.stack(future_stack=True).rename("mevsim_log")
    anahtar = pd.MultiIndex.from_arrays([gun.to_numpy(), bar_no.to_numpy()])
    return pd.Series(uzun.reindex(anahtar).to_numpy(), index=b.index, name="mevsim_log")


def yeni_bilgiler(b: pd.DataFrame, spy_b: pd.DataFrame | None) -> pd.DataFrame:
    out = saat_ici(b)
    out["mevsim_log"] = mevsim(b)
    if spy_b is not None:
        out["spy_rv6_oran"] = saat_ici(spy_b)["rv6_oran"].reindex(b.index)
    else:
        out["spy_rv6_oran"] = np.nan
    return out[YENI6]


def t183_hukmu(fark: float, alt: float, esik: float = ESIK) -> str:
    """KURAL-T183: fark ≥ eşik VE alt > 0 → TARAMA_GECTI; aksi → TARAMA_KALDI; sonlu olmayan → OLCULEMEDI."""
    if not np.isfinite(fark):
        return "OLCULEMEDI"
    return "TARAMA_GECTI" if (fark >= esik and alt > 0) else "TARAMA_KALDI"


def ic_bolme(gunler: pd.DatetimeIndex, oran: float = 0.8, purge: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Günleri sıralar: ilk `oran` gün → uydurma maskesi; son kısmın ilk `purge` günü atılır → V maskesi."""
    tekil = np.sort(gunler.unique())
    kes = int(len(tekil) * oran)
    uy_gun, v_gun = tekil[:kes], tekil[kes + purge:]
    return np.asarray(gunler.isin(uy_gun)), np.asarray(gunler.isin(v_gun))


def tarama_verisi() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """30 hissenin EĞİTİM satırları (26 bilgi + YENI6 + y) ve iç bölme maskeleri (uydurma, V). Tur-184 de kullanır."""
    from research import tur118_hesap as H
    from research import tur120_agac2 as M

    z = np.load(M.OUT / "testler" / "indis30.npz", allow_pickle=False)
    spy_b = H.sembol_cercevesi("SPY", M.RTH_DIR)
    parca = []
    for p in M.grup_dosyalari("hisse30"):
        d = pd.read_parquet(p)
        b = H.sembol_cercevesi(p.stem, M.RTH_DIR)
        assert b is not None
        ek = yeni_bilgiler(b, spy_b)
        assert d.index.isin(ek.index).all(), p.stem
        d = d.join(ek, how="left")
        d["sym"] = p.stem
        parca.append(d)
    p30 = pd.concat(parca)
    tr = p30.iloc[z["tr"]]
    del p30, parca
    uy, v = ic_bolme(pd.DatetimeIndex(tr.index).normalize())
    return tr, uy, v


def tarama(is_parcacigi: int) -> dict[str, Any]:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    from research import tur120_agac2 as M
    from research.tur120_peta import auc_sirali, eslestirilmis_onyukleme

    t0 = time.time()
    CIKTI.mkdir(parents=True, exist_ok=True)
    tr, uy, v = tarama_verisi()
    oz0 = list(M.KOLLAR["A1"][1])
    kollar: dict[str, list[str]] = {"P0": oz0, "P1": oz0 + YENI6}
    kollar.update({f"P0+{c}": oz0 + [c] for c in YENI6})
    yv = tr["y"].to_numpy(float)[v]
    sonuc: dict[str, Any] = {"satir_uydurma": int(uy.sum()), "satir_V": int(v.sum()), "taban_V": float(yv.mean()),
                             "eksik_pay": {c: float(tr[c].isna().mean()) for c in YENI6},
                             "is_parcacigi": is_parcacigi, "kollar": {}}
    print(f"uydurma {uy.sum():,} · V {v.sum():,} · eksik {sonuc['eksik_pay']}", flush=True)
    olas: dict[str, np.ndarray] = {}
    for ad, ozl in kollar.items():
        ts = time.time()
        X = tr[ozl].to_numpy(np.float64)
        y = tr["y"].to_numpy(np.float64)
        with threadpool_limits(limits=is_parcacigi):
            m = HistGradientBoostingClassifier(**M.model_fabrikasi("hgb_ag2").get_params()).fit(X[uy], y[uy])
            olas[ad] = m.predict_proba(X[v])[:, 1]
        sonuc["kollar"][ad] = {"auc_V": auc_sirali(yv, olas[ad]), "n_iter": int(m.n_iter_),
                               "sn": round(time.time() - ts, 1)}
        print(f"{ad:18s} V {sonuc['kollar'][ad]['auc_V']:.5f} iter {m.n_iter_} {sonuc['kollar'][ad]['sn']} sn", flush=True)
        np.save(CIKTI / f"{ad.replace('+', '_')}_V.npy", olas[ad].astype(np.float32))
    for ad in kollar:
        if ad != "P0":
            sonuc["kollar"][ad]["fark_P0"] = eslestirilmis_onyukleme(yv, olas[ad], olas["P0"], TEKRAR, 0)
    c = sonuc["kollar"]["P1"]["fark_P0"]
    sonuc["kural_t183"] = {**c, "hukum": t183_hukmu(float(c["fark"]), float(c["alt"]))}
    sonuc["sure_sn"] = round(time.time() - t0, 1)
    (CIKTI / "tarama.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return sonuc


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--asama", choices=["tarama"], required=True)
    ap.add_argument("--is-parcacigi", type=int, default=min(12, os.cpu_count() or 12))
    a = ap.parse_args()
    r = tarama(a.is_parcacigi)
    print(json.dumps({k: v for k, v in r.items() if k != "kollar"}, ensure_ascii=False, default=float)[:3000], flush=True)


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
