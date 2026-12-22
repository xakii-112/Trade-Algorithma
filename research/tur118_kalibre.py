"""Tur-118 HESAP-5 — eğitilmiş tam 27B kaydından olasılık tahmini al, Platt kalibrasyonu öğren, ölç (Colab'da koşar).

ÖN-KAYIT (2026-11-10 ~08:05; T11 sonucu — AUC 0,646, Brier 0,2236, p std 2,6e-4 — görüldükten SONRA, kalibrasyonun hiçbir
çıktısı görülmeden yazıldı): T11 sıralamayı öğrendi ama olasılık yayılımı dar (Brier ≈ sabit). Kalibrasyon sıralamayı
değiştirmez, olasılığı ölçekler. ANA ölçüm: test kümesinin (2.000, kronolojik) İLK yarısında Platt (logit(p) → lojistik)
öğrenilir, İKİNCİ yarısında ölçülür — ikinci yarı ne modelin ne kalibratörün gördüğü veri. BAŞARI: ikinci yarıda Brier <
sabit tahmin Brier'i (eğitim taban oranı ile), yani BSS > 0. İKİNCİL: kalibratör eğitim kümesinin son 1.600 satırında
öğrenilir (model o satırları gördü → iyimser olabilir), tüm testte ölçülür. Karşılaştırma: aynı yarı-bölmede LR cetveli.

HESAP-5 SONUCU (Colab L4, T11 kaydı `kayit_000000125`, fp32 tahmin): ANA ölçüt GEÇTİ — test ikinci yarısı ham Brier 0,2230 ↔
sabit 0,2222 (BSS −%0,4), Platt kalibre Brier **0,1910** (BSS **+%14,0**), AUC 0,726 (kalibrasyon sıralamayı değiştirmez),
kalibre p std 0,165. İkincil (eğitim son 1.600'de öğrenilmiş): tüm testte Brier 0,1946, BSS +%12,7. Ham olasılık aralığı
0,36747–0,36856 (yayılım ~0,001), 2.000 tahminde 134 eşit değer → sıralama sayısal hassasiyete duyarlı: aynı kayıt eğitim
sonunda bf16 ile AUC 0,646, burada fp32 ile 0,718 verdi. Okuma: 27B gerçek veride sıralamayı öğrendi; kalibrasyonla
olasılıkları sabit tahmini %14 yeniyor (cetvel LR %18,9). Dar çıkış yayılımı ölçümü kırılgan yapıyor — sonraki turun hedefi.

Kullanım (Colab, paket açıldıktan sonra): python -m research.tur118_kalibre --veri /content/oynaklik_10k.npz
    --kayit-dizini /content/t11
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def platt(p_ogren: np.ndarray, y_ogren: np.ndarray, p_uygula: np.ndarray) -> np.ndarray:
    """logit(p) üstünde tek değişkenli lojistik regresyon (sıralamayı korur, ölçeği ve kaydırmayı öğrenir)."""
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p_ogren).reshape(-1, 1), np.asarray(y_ogren))
    return np.asarray(m.predict_proba(_logit(p_uygula).reshape(-1, 1))[:, 1], dtype=float)


def olcutler(y: np.ndarray, p: np.ndarray, taban: float) -> dict[str, float]:
    from sklearn.metrics import brier_score_loss, roc_auc_score

    bs = float(brier_score_loss(y, p))
    bs0 = float(brier_score_loss(y, np.full(len(y), taban)))
    return {"auc": float(roc_auc_score(y, p)), "brier": bs, "brier_sabit": bs0, "bss": 1 - bs / bs0, "p_std": float(np.std(p))}


def degerlendir_kalibrasyon(p_tr_son: np.ndarray, y_tr_son: np.ndarray, p_te: np.ndarray, y_te: np.ndarray,
                            taban: float) -> dict[str, Any]:
    yari = len(p_te) // 2
    p_ana = platt(p_te[:yari], y_te[:yari], p_te[yari:])
    p_ikincil = platt(p_tr_son, y_tr_son, p_te)
    return {"ham_tum_test": olcutler(y_te, p_te, taban),
            "ana_ikinci_yari_ham": olcutler(y_te[yari:], p_te[yari:], taban),
            "ana_ikinci_yari_kalibre": olcutler(y_te[yari:], p_ana, taban),
            "ikincil_tum_test_kalibre": olcutler(y_te, p_ikincil, taban),
            "yari": yari}


def kayit_modeli(C: Any, yapi: str, names: list[str], kimlik: dict[str, Any], dev: Any) -> Any:
    """Kaydın KENDİ kimliğinden modeli kurar ve tohumlu tabanın aynı üretildiğini doğrular (Tur-119 BULGU-119-6).

    Kayıt yalnız eğitilebilir kısmı taşır; büyük ağırlıklar (W0) bu makinede tohumdan YENİDEN üretilir. Tohum kayıttan
    okunmazsa (eski sürüm 42 varsayıyordu) ya da bu aygıtın RNG'si farklı sayı üretirse (CPU ↔ CUDA, farklı torch sürümü)
    kayıt BAŞKA bir tabanın üstüne yüklenir ve tahminler hatasız, sessizce anlamsız olur — eğitim döngüsü (`kosu`) bunu
    kimlikle reddediyordu, çıkarım yolu denetlemiyordu."""
    if kimlik.get("yapi") not in (None, yapi):
        raise SystemExit(f"YAPI UYUŞMAZ — kayıt {kimlik.get('yapi')!r}, istenen {yapi!r}")
    if kimlik.get("ozellik") not in (None, len(names)):
        raise SystemExit(f"ÖZELLİK SAYISI UYUŞMAZ — kayıt {kimlik.get('ozellik')}, veri {len(names)}")
    model = C.model_kur(yapi, names, int(kimlik.get("tohum", 42)), dev)
    kayitli, uretilen = kimlik.get("taban_parmak_izi"), getattr(model, "taban_parmak_izi", None)
    if kayitli is not None and uretilen != kayitli:
        raise SystemExit(f"TABAN UYUŞMAZ — kayıt parmak izi {kayitli}, bu aygıtta üretilen {uretilen}: tohumlu taban "
                         f"aynı üretilmedi (eğitimle aynı GPU türü ve torch sürümü gerekir); tahmin alınmadı.")
    return model


def main() -> None:
    import torch

    from research import tur117_colab as C

    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--veri", required=True)
    ap.add_argument("--kayit-dizini", required=True)
    ap.add_argument("--yapi", default="tera_tohum")
    ap.add_argument("--son-egitim", type=int, default=1600)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    son = C.son_kayit(Path(a.kayit_dizini))
    if son is None:
        raise SystemExit("kayıt yok")
    kimlik = json.loads((son / "meta.json").read_text(encoding="utf-8"))["kimlik"]
    # Tur-134 (BULGU-134-Y29, Gemini 7. denetim): veri `dogrulama=0` ile yükleniyordu — `--dogrulama-orani 0.1` ile
    # eğitilmiş kayıtlarda (Tur-119/P17/P18/P19) μ/σ yanlış ölçeklenir (fark 0,079) ve `Xtr[-n:]` doğrulama diliminden
    # gelir; geniş-yollu kayıtta `enable_wide_path()` çağrılmadığı için `KeyError: 'wide_weight'`. `tur133.tahmin_kosu`
    # ile aynı yükleme sırası: kimliğin oranı, veri özeti denetimi, geniş yol, γ ve ölçek gömmesi.
    v = C.veri_yukle(a.veri, dogrulama=float(kimlik.get("dogrulama", 0.0)))
    if kimlik.get("veri_ozet") is not None and v.get("ozet") != kimlik.get("veri_ozet"):
        raise SystemExit("VERI_UYUSMAZ: eğitim dosyası kaydın kimliğiyle aynı değil (ölçekleme yanlış olurdu)")
    model = kayit_modeli(C, a.yapi, v["names"], kimlik, dev)
    if kimlik.get("genis"):
        model.enable_wide_path()
    if kimlik.get("gamma_baslangic") is not None:
        C.gamma_doldur(model, float(kimlik["gamma_baslangic"]))
    if kimlik.get("olcek_gomme_std") is not None:
        C.olcek_gommesi_ayarla(model, float(kimlik["olcek_gomme_std"]))
    C.yukle(son, model, None)

    def tahmin(X: np.ndarray) -> np.ndarray:
        return np.asarray(C.tahmin(model, X, dev), dtype=float)

    n = a.son_egitim
    p_tr_son, p_te = tahmin(v["Xtr"][-n:]), tahmin(v["Xte"])
    r = degerlendir_kalibrasyon(p_tr_son, np.asarray(v["ytr"][-n:]), p_te, np.asarray(v["yte"]), float(np.mean(v["ytr"])))
    r["kayit"] = str(son)
    print("KALIBRE", json.dumps(r, ensure_ascii=False), flush=True)
    np.savez_compressed(Path(a.kayit_dizini) / "tahminler.npz", p_te=p_te, y_te=np.asarray(v["yte"]), p_tr_son=p_tr_son)


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout

    ensure_utf8_stdout()
    main()
