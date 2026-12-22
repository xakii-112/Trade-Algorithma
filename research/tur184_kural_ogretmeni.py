"""Tur-184 — KURAL ÖĞRETMENİ: Claude'un oynaklık bilgisi, VERİYE UYDURULMADAN yazılmış bir kural olarak öğretmen olabilir mi?

Kullanıcı (2026-12-11): *"öğretmenlik ve damıtmayı sen yap, zaten bu ai'ı sen yaptın"*. Bugünkü öğretmen (A12) 8 milyon
satırdan öğrenilmiş bir ağaçtır. Bu tur, Claude'un alan bilgisini katsayıları ÖNCEDEN SABİTLENMİŞ tek bir skor (`kural_skoru`)
olarak yazar ve iki soruyu ölçer: (1) kural TEK BAŞINA öğretmen olabilir mi (27B doğrudan ondan damıtılabilir mi)?
(2) kural ağaç öğretmene BİR BİLGİ olarak verilince öğretmeni iyileştirir mi (iyileştirirse 27B yeniden damıtılabilir)?
Hedef (aynı): sonraki 1 saatin gerçekleşen oynaklığı son 1 saatinkinden büyük mü (aynı gün).

KURAL (Claude, sonuç görülmeden; oranlar [0,05, 20]'ye kırpılıp log alınır, eksik terim 0 sayılır):
  skor = 1,0 · mevsim_log                       aynı sembol/aynı saat diliminin son 20 gündeki log(rv_ileri / rv12) ortalaması
       − 0,8 · ln(rv_oran)                      ortalamaya dönüş: son saat, son 78 barın tipik saatine göre yüksekse düşer
       + 0,5 · ln(rv6_oran)                     kümelenme: oynaklık son 30 dakikada yoğunlaştıysa sürer
       + 0,3 · ln(hacim6_oran)                  hacim artıyorsa oynaklık artar
       − 0,3 · ln(rv12_dun_oran)                son saat dünün tipik saatine göre yüksekse düşer
       + 0,5 · [0 < fomc_dk ≤ 60]               FOMC açıklaması (14:00 ET) sonraki saatin içinde
       − 0,2 · [kazanc_gun = 0]                 bilanço tepki günü: sabah yüksek oynaklık gün içinde söner
  Skor bir olasılık değil, SIRALAMADIR (AUC ölçülür); 27B'ye etiket olarak verilecekse ayrıca kalibre edilir.

ÖN-KAYIT — Tur-184 (2026-12-11 ~22:15 yerel; kural yazıldı, hiçbir sonucu görülmedi):
  Veri: Tur-183 ile AYNI (`tur183_yeni_bilgi.tarama_verisi`: 30 hissenin eğitim satırları, iç bölme, V = son %20 gün).
    D ve E'ye DOKUNULMAZ.
  Kollar: K = kural skoru tek başına (eğitim YOK) · P0 = 26 bilgili ağaç (Tur-183'ün `P0_V.npy`'si) · PK = 26 bilgi + kural
    skoru (bir bilgi olarak), `hgb_ag2` · bilgi: P1K = 26 + YENI6 + skor ↔ P1 (Tur-183'ün `P1_V.npy`'si).
  KURAL-T184 (öğretmeni iyileştirir mi): Δ = AUC_V(PK) − AUC_V(P0), eşleştirilmiş önyükleme (2.000, tohum 0).
    Δ ≥ +0,003 VE alt > 0 → GECTI (tam öğretmen + D/E hükmü ayrı ön-kayıtla, sonra 27B damıtması) · aksi → KALDI.
  KURAL-T184K (kural tek başına öğretmen olabilir mi): AUC_V(K) − AUC_V(P0) > −0,003 → OLABILIR (27B doğrudan kuraldan
    damıtılabilir) · aksi → OLAMAZ (kuraldan damıtmak 27B'yi bugünkü öğretmenin altına çeker).
  BEKLENTİ (dürüst): AUC_V(K) 0,68 … 0,76 (8 milyon satırdan öğrenen ağacın çok altında) → KURAL-T184K OLAMAZ;
    PK − P0 +0,000 … +0,002 (ağaç bu bilgilerin çoğunu zaten görüyor; mevsim/rv6 katkısı Tur-183'te +0,0018) → KALDI.
  SINIR: tek tohum; V eğitim döneminin sonu; kural katsayıları uzman tahminidir, ayarlanmadı (ayarlanırsa artık kural değil
    uydurulmuş model olur — o iş ağacındır).

TUR-184 SONUCU (2026-12-11 22:05 yerel; `~/nihai_hist/tur184/kural.json`, `olc.log`, 115 sn):
  V AUC: K (kural tek başına) 0,76214 · P0 (ağaç, 26 bilgi) 0,81320 · PK (ağaç + kural) 0,81438 · P1 0,81497 · P1K 0,81533.
  KURAL-T184K: K − P0 = −0,0511 [−0,0534, −0,0488] → **OLAMAZ** (kuraldan damıtmak 27B'yi bugünkü öğretmenin çok altına
    çeker). KURAL-T184: PK − P0 = +0,0012 [+0,0006, +0,0018] → **KALDI**. Bilgi: P1K − P1 +0,0004 [−0,0002, +0,0009]
    (kuralın katkısı Tur-183'ün 6 bilgisiyle büyük ölçüde örtüşüyor).
  Okuma: uzman kuralı gerçek bilgi taşıyor (0,762; beklentinin üst ucu) ama 8 milyon satırdan öğrenen ağacın 0,05 gerisinde;
    ağaca eklenince katkısı eşiğin üçte biri. Öğretmen değiştirilmedi, 27B yeniden damıtılmadı.

Kullanım: python -m research.tur184_kural_ogretmeni --asama olc [--is-parcacigi 12]   (çıktı ~/nihai_hist/tur184/)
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
CIKTI = HIST / "tur184"
T183 = HIST / "tur183"
ESIK = 0.003
TEKRAR = 2000
KIRP = (0.05, 20.0)
# (sütun, katsayı) — log alınan oranlar
LOG_TERIMLER: tuple[tuple[str, float], ...] = (("rv_oran", -0.8), ("rv6_oran", 0.5), ("hacim6_oran", 0.3),
                                                ("rv12_dun_oran", -0.3))
MEVSIM_KATSAYI, FOMC_KATSAYI, KAZANC_KATSAYI = 1.0, 0.5, -0.2


def kural_skoru(d: pd.DataFrame) -> np.ndarray:
    """Claude'un kuralı (docstring). Eksik terim 0; sonuç her satırda sonlu."""
    mv = d["mevsim_log"].to_numpy(float)
    s = MEVSIM_KATSAYI * np.where(np.isfinite(mv), mv, 0.0)
    for sutun, k in LOG_TERIMLER:
        x = d[sutun].to_numpy(float)
        terim = np.log(np.clip(x, *KIRP))
        s = s + k * np.where(np.isfinite(terim), terim, 0.0)
    fomc = d["fomc_dk"].to_numpy(float)
    s = s + FOMC_KATSAYI * ((fomc > 0) & (fomc <= 60)).astype(float)
    s = s + KAZANC_KATSAYI * (d["kazanc_gun"].to_numpy(float) == 0).astype(float)
    return np.asarray(s, dtype=float)


def t184_hukmu(fark: float, alt: float, esik: float = ESIK) -> str:
    """KURAL-T184: fark ≥ eşik VE alt > 0 → GECTI; aksi → KALDI; sonlu olmayan → OLCULEMEDI."""
    if not np.isfinite(fark):
        return "OLCULEMEDI"
    return "GECTI" if (fark >= esik and alt > 0) else "KALDI"


def t184k_hukmu(fark: float, esik: float = ESIK) -> str:
    """KURAL-T184K: AUC(K) − AUC(P0) > −eşik → OLABILIR; aksi → OLAMAZ; sonlu olmayan → OLCULEMEDI."""
    if not np.isfinite(fark):
        return "OLCULEMEDI"
    return "OLABILIR" if fark > -esik else "OLAMAZ"


def olc(is_parcacigi: int) -> dict[str, Any]:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    from research import tur120_agac2 as M
    from research import tur183_yeni_bilgi as Y
    from research.tur120_peta import auc_sirali, eslestirilmis_onyukleme

    t0 = time.time()
    CIKTI.mkdir(parents=True, exist_ok=True)
    tr, uy, v = Y.tarama_verisi()
    tr = tr.assign(kural=kural_skoru(tr))
    yv = tr["y"].to_numpy(float)[v]
    p0 = np.load(T183 / "P0_V.npy").astype(float)
    p1 = np.load(T183 / "P1_V.npy").astype(float)
    assert len(p0) == len(yv) == len(p1), "Tur-183 V satırları ile aynı değil"
    oz0 = list(M.KOLLAR["A1"][1])
    olas: dict[str, np.ndarray] = {"K": tr["kural"].to_numpy(float)[v], "P0": p0, "P1": p1}
    sonuc: dict[str, Any] = {"satir_uydurma": int(uy.sum()), "satir_V": int(v.sum()), "kollar": {}}
    for ad, ozl in (("PK", oz0 + ["kural"]), ("P1K", oz0 + Y.YENI6 + ["kural"])):
        ts = time.time()
        X = tr[ozl].to_numpy(np.float64)
        y = tr["y"].to_numpy(np.float64)
        with threadpool_limits(limits=is_parcacigi):
            m = HistGradientBoostingClassifier(**M.model_fabrikasi("hgb_ag2").get_params()).fit(X[uy], y[uy])
            olas[ad] = m.predict_proba(X[v])[:, 1]
        sonuc["kollar"][ad] = {"n_iter": int(m.n_iter_), "sn": round(time.time() - ts, 1)}
        np.save(CIKTI / f"{ad}_V.npy", olas[ad].astype(np.float32))
    for ad, p in olas.items():
        sonuc["kollar"].setdefault(ad, {})["auc_V"] = auc_sirali(yv, p)
        print(f"{ad:4s} V {sonuc['kollar'][ad]['auc_V']:.5f}", flush=True)
    c = eslestirilmis_onyukleme(yv, olas["PK"], olas["P0"], TEKRAR, 0)
    sonuc["kural_t184"] = {**c, "hukum": t184_hukmu(float(c["fark"]), float(c["alt"]))}
    k = eslestirilmis_onyukleme(yv, olas["K"], olas["P0"], TEKRAR, 0)
    sonuc["kural_t184k"] = {**k, "hukum": t184k_hukmu(float(k["fark"]))}
    sonuc["bilgi_P1K_P1"] = eslestirilmis_onyukleme(yv, olas["P1K"], olas["P1"], TEKRAR, 0)
    sonuc["sure_sn"] = round(time.time() - t0, 1)
    (CIKTI / "kural.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return sonuc


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--asama", choices=["olc"], required=True)
    ap.add_argument("--is-parcacigi", type=int, default=min(12, os.cpu_count() or 12))
    a = ap.parse_args()
    r = olc(a.is_parcacigi)
    print(json.dumps({k: v for k, v in r.items() if k != "kollar"}, ensure_ascii=False, default=float)[:3000], flush=True)


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
