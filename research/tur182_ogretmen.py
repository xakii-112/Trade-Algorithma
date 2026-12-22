"""Tur-182 — 27B'NİN ÖĞRETMENİ: Ağaç-2 öğretmeni (A12, P18a) eğitim bütçesine takıldı mı? Yalnız işlemcide (ekran kartı YOK).

Neden (Tur-181): 27B'nin üstüne yazılan eksik ağırlıklar (TD20 rank 12, TD20b rank 28) ve fazladan epok (K20) D'de ön-kayıtlı
0,003 eşiğini geçemedi. Öğrenci (TD20) D'de öğretmenin (T2 = A12) yalnız 0,0023 gerisinde (0,8103 ↔ 0,8126) → damıtmayla D'de
0,003'lük artış öğrencinin öğretmenini geçmesini gerektirir. P18'de gerçek artışı öğretmen getirdi (+0,026). Sıradaki
kaldıraç öğretmendir. P18a notu: "Büyük kollar 1.000 turu doldurdu (erken durmadı)" → A12 `hgb_ag2`'nin `max_iter=1000`
tavanında durdu; doğrulama kaybı hâlâ iniyordu. Bu tur yalnız ÖĞRETMENİ ölçer; öğretmen geçerse 27B'nin yeniden damıtılması
(P18 `veri` adımı yeni öğretmenle + A100 koşusu) AYRI ve ücretli bir adımdır, kullanıcı onayı ister.

Veri, satırlar, eğitim havuzu, test kümeleri ve önyükleme `research.tur120_agac2` ile BİREBİR (aynı işlevler çağrılır):
30 hisse eğitim havuzu + ≈7,5 milyon diğer hisse satırı (tohum 20261125), 26 bilgi (özgün 15 + 11 yeni), D = özgün 30 hissenin
test döneminden 20.000 satır (`indis30.npz`), E = diğer hisselerin test döneminden 20.000 satır (`E.parquet`). Taban A12'nin
olasılıkları P18a'nın kayıtlı dosyalarından okunur (`olasilik/A12_D.npy`, `A12_E.npy`); A12 yeniden eğitilmez (belirlenimli,
tohum 0; P18 denetimi aynı modelin D olasılıklarını 1e-6 içinde yeniden üretti).

ÖN-KAYIT — Tur-182 (2026-12-11 ~19:20 yerel; hiçbir kolun eğitimi ya da sonucu görülmeden):
  Kollar (HistGradientBoosting, işlemci, tohum 0; A12 ile aynı veri ve aynı 26 bilgi):
    O1  `hgb_o1` = `hgb_ag2`, TEK fark max_iter 1000 → 4000 (erken durdurma aynı: %10 doğrulama, 20 tur sabır)  ← ANA KOL
    O2  `hgb_o2` = `hgb_o1` + max_leaf_nodes 63 → 255 (8 milyon satırda ağaç başına kapasite)                  ← İKİNCİ KOL
  KURAL-O (hüküm, D, eşleştirilmiş önyükleme 2.000 tekrar, tohum 0): Δ = AUC_D(kol) − AUC_D(A12).
    Δ ≥ +0,003 VE %95 alt > 0 → DAHA_IYI · |Δ| < 0,003 → ESIT · Δ ≤ −0,003 → GERIDE · Δ ≥ +0,003 ama alt ≤ 0 → BELIRSIZ.
  KURAL-OT (tekrar, E): aynı fark E'de > 0 mı. Bir kol yeni öğretmen ADAYI olur YALNIZ KURAL-O DAHA_IYI VE E'de fark > 0 ise;
    iki kol da aday olursa D AUC'si büyük olan seçilir. Aday yoksa öğretmen A12 kalır ve 27B'nin yeniden damıtılması önerilmez.
  KURAL-OK (bilgi): O2 − O1 (D, E) — ağaç kapasitesinin tur sayısından ayrı katkısı.
  BEKLENTİ (dürüst): O1 − A12 +0,000 … +0,004 (1.000 turda lr 0,05 ile büyük kısmı öğrenilmiş); O2 − A12 +0,000 … +0,005;
    O1 erken durur (n_iter < 4000) olasılığı yüksek. KURAL-O'nun DAHA_IYI çıkması olası DEĞİL; ESIT en olası sonuç.
  SINIR: D, P18a'da A12'yi seçmek ve Tur-181'de hüküm için kullanıldı (tekrar kullanım → hafif seçim yanlılığı; E bunun için
    tekrar kümesidir); tek tohum; evren bugünün likit listesi (survivorship).
  KAYNAK SINIRI (canlı sistem açık, 23,7 GB RAM): iş parçacığı `--is-parcacigi` (vars. 12 / 16); "tüm satırlar" kolu bellek
    nedeniyle KURULMADI (≈22 milyon satır > boş bellek).

TUR-182 SONUCU (2026-12-11 21:25 yerel; `~/nihai_hist/tur182/ogretmen.json`, günlük `egit.log`, toplam 5.143 sn; süreç
  "normalin altı" öncelikte, kullanıcı oyun oynarken ~4–5 çekirdek aldı). Havuz 7.991.268 satır (P18a ile aynı), taban
  A12 D 0,81256 · E 0,81800 (P18a ile aynı).
  O1 (4.000 tur): 4.000 turun HEPSİNİ kullandı (doğrulama kaybı inmeye devam etti), 2.741 sn → D 0,81119 (−0,00136) ·
    E 0,81704 (−0,00097) → KURAL-O ESIT.
  O2 (4.000 tur + 255 yaprak): 3.339 turda erken durdu, 2.316 sn → D 0,81010 (−0,00245) · E 0,81607 (−0,00193) → ESIT.
  KURAL-OK: O2 − O1 D −0,0011 [−0,0022, +0,00004] · E −0,0010. ADAY YOK → öğretmen A12 kalır; 27B'nin yeniden damıtılması
  önerilmez (ücretli A100 adımı KOŞULMADI).
  Okuma: "1.000 turu doldurdu" bir bütçe sınırı DEĞİLDİ. Erken durdurmanın %10 doğrulaması eğitim döneminden rastgele
  seçildiği için kayıp inmeye devam ediyor, ama ek tur ve ek yaprak daha sonraki test dönemine DAHA KÖTÜ genelliyor (D ve
  E'de aynı yön, kapasite arttıkça büyüyen açık) → öğretmenin sınırı kapasite değil zaman kayması + bilgi. Beklenti (O1
  +0,000…+0,004) tutmadı: işaret negatif. Tur-181 ile birlikte: ne öğrencinin ağırlık sayısı ne öğretmenin kapasitesi
  darboğaz; kalan kaldıraç YENİ BİLGİ (P18a'da kazancın çoğu oradan geldi).

Kullanım: python -m research.tur182_ogretmen --asama egit [--kollar O1,O2] [--is-parcacigi 12]
          (çıktı ~/nihai_hist/tur182/; günlük `egit.log`)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from nihai.console import ensure_utf8_stdout

HIST = Path.home() / "nihai_hist"
CIKTI = HIST / "tur182"
ESIK = 0.003
TEKRAR = 2000
TABAN = "A12"

# kol → HistGradientBoosting ayarları (A12'nin `hgb_ag2`'sine göre YALNIZ yazılan alanlar değişir)
HGB_AG2: dict[str, Any] = {"max_iter": 1000, "learning_rate": 0.05, "max_leaf_nodes": 63, "min_samples_leaf": 50,
                           "l2_regularization": 1.0, "early_stopping": True, "validation_fraction": 0.1,
                           "n_iter_no_change": 20, "random_state": 0}
KOLLAR: dict[str, dict[str, Any]] = {
    "O1": {**HGB_AG2, "max_iter": 4000},
    "O2": {**HGB_AG2, "max_iter": 4000, "max_leaf_nodes": 255},
}


def o_hukmu(fark: float, alt: float, esik: float = ESIK) -> str:
    """KURAL-O: fark ≥ eşik VE alt > 0 → DAHA_IYI; |fark| < eşik → ESIT; fark ≤ −eşik → GERIDE; fark ≥ eşik ama alt ≤ 0 →
    BELIRSIZ; sonlu olmayan → OLCULEMEDI."""
    if not (np.isfinite(fark) and np.isfinite(alt)):
        return "OLCULEMEDI"
    if fark >= esik:
        return "DAHA_IYI" if alt > 0 else "BELIRSIZ"
    return "ESIT" if fark > -esik else "GERIDE"


def aday_sec(hukumler: dict[str, dict[str, Any]]) -> str:
    """KURAL-OT: aday = KURAL-O DAHA_IYI VE E farkı > 0 olan kollar; birden çoksa D AUC'si büyük olan; yoksa TABAN."""
    adaylar = [
        k for k, h in hukumler.items()
        if h.get("kural_o") == "DAHA_IYI"
        and (fe := h.get("fark_E")) is not None
        and not isinstance(fe, bool)
        and np.isfinite(float(fe))
        and float(fe) > 0
    ]
    if not adaylar:
        return TABAN
    return max(adaylar, key=lambda k: float(hukumler[k]["auc_D"]))


def egit(kollar: list[str], is_parcacigi: int) -> dict[str, Any]:
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    from research import tur120_agac2 as M
    from research.tur120_peta import auc_sirali, eslestirilmis_onyukleme

    t0 = time.time()
    CIKTI.mkdir(parents=True, exist_ok=True)
    z = np.load(M.OUT / "testler" / "indis30.npz", allow_pickle=False)
    kes, son = str(z["kes"]), str(z["son"])
    ozl = list(M.KOLLAR[TABAN][1])
    assert M.KOLLAR[TABAN][0] == ("hisse30", "hisse") and M.KOLLAR[TABAN][2] == "hgb_ag2"
    assert M.model_fabrikasi("hgb_ag2").get_params()["max_iter"] == HGB_AG2["max_iter"]
    p30 = M.panel30()
    testler = {"D": p30.iloc[z["D"]], "E": pd.read_parquet(M.OUT / "testler" / "E.parquet")}
    havuz = [p30.iloc[z["tr"]], M.egitim_satirlari("hisse", M.N_DIGER, kes, son, M.TOHUM_ORNEK)]
    del p30
    X, y = M.egitim_matrisi(havuz, ozl)
    del havuz
    taban = {ad: np.load(M.OUT / "olasilik" / f"{TABAN}_{ad}.npy").astype(float) for ad in testler}
    yt = {ad: td["y"].to_numpy(float) for ad, td in testler.items()}
    sonuc: dict[str, Any] = {"egitim": int(len(y)), "taban_egitim": float(y.mean()), "ozellik": len(ozl),
                             "is_parcacigi": is_parcacigi, "taban": {ad: auc_sirali(yt[ad], taban[ad]) for ad in testler},
                             "kollar": {}}
    print(f"havuz {len(y):,} satır, {len(ozl)} bilgi; A12 D {sonuc['taban']['D']:.5f} E {sonuc['taban']['E']:.5f}",
          flush=True)
    olas: dict[str, dict[str, np.ndarray]] = {}
    for kol in kollar:
        ts = time.time()
        with threadpool_limits(limits=is_parcacigi):
            m = HistGradientBoostingClassifier(**KOLLAR[kol]).fit(X, y)
            olas[kol] = {ad: m.predict_proba(td[ozl].to_numpy(np.float32))[:, 1] for ad, td in testler.items()}
        r: dict[str, Any] = {"ayar": KOLLAR[kol], "n_iter": int(m.n_iter_), "egitim_sn": round(time.time() - ts, 1)}
        for ad in testler:
            np.save(CIKTI / f"{kol}_{ad}.npy", olas[kol][ad].astype(np.float32))
            r[f"auc_{ad}"] = auc_sirali(yt[ad], olas[kol][ad])
            r[f"cift_{ad}"] = eslestirilmis_onyukleme(yt[ad], olas[kol][ad], taban[ad], TEKRAR, 0)
            r[f"fark_{ad}"] = float(r[f"cift_{ad}"]["fark"])
        r["kural_o"] = o_hukmu(r["fark_D"], float(r["cift_D"]["alt"]))
        sonuc["kollar"][kol] = r
        print(f"{kol} iter {r['n_iter']} {r['egitim_sn']} sn | D {r['auc_D']:.5f} ({r['fark_D']:+.5f}) "
              f"E {r['auc_E']:.5f} ({r['fark_E']:+.5f}) → {r['kural_o']}", flush=True)
        del m
        (CIKTI / "ogretmen.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1, default=float),
                                             encoding="utf-8")
    if "O1" in olas and "O2" in olas:
        sonuc["kural_ok"] = {ad: eslestirilmis_onyukleme(yt[ad], olas["O2"][ad], olas["O1"][ad], TEKRAR, 0)
                             for ad in testler}
    sonuc["aday"] = aday_sec(sonuc["kollar"])
    sonuc["sure_sn"] = round(time.time() - t0, 1)
    (CIKTI / "ogretmen.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return sonuc


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--asama", choices=["egit"], required=True)
    ap.add_argument("--kollar", default="O1,O2")
    ap.add_argument("--is-parcacigi", type=int, default=min(12, os.cpu_count() or 12))
    a = ap.parse_args()
    kollar = [k for k in a.kollar.split(",") if k]
    bilinmeyen = [k for k in kollar if k not in KOLLAR]
    if bilinmeyen:
        raise SystemExit(f"bilinmeyen kol: {bilinmeyen}")
    r = egit(kollar, a.is_parcacigi)
    print(json.dumps({k: v for k, v in r.items() if k != "kollar"}, ensure_ascii=False, default=float)[:3000], flush=True)


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
