"""Tur-114 — 2B'lik MEGA'nın geliştirilmesi: reçete, yönlendirme, gönderim, bellek ölçümleri.

ÖN-KAYIT (2026-11-06, koşudan ÖNCE yazıldı; sonuç görüldükten sonra eklenen her kol
"TEŞHİS (SONRADAN, kapısız)" diye ayrı adlandırılır):

Bağlam: MEGA (2,01 milyar) ve yeni GIGA (5,1 milyar) bu makinede EĞİTİLEMEZ (≥8 / ≥20 GB
yalnız ağırlık). Bu yüzden her yetenek AYNI sınıfın (`QuantTransformerGiga`) küçültülmüş
örneğinde (MINI_GIGA) eğitilerek sınanır — kod yolu birebir aynıdır, yalnız ölçek sabitleri
farklıdır. Hiçbir sonuç bir KENAR iddiası değildir (ACI DERS #5).

H1 (gövde, sentetik, `recete`): Yerleştirilmiş doğrusal-olmayan sinyalli iid sentetik veride
  (n=8000, son 2000 test) üç reçete × 3 tohum: R0 = adafactor lr=1e-3 (canlı 282M'nin
  reçetesi), R1 = hybrid (varsayılan adafactor_lr=1e-2), R2 = adamw lr=1e-3 (bellek nedeniyle
  MEGA/GIGA'da İMKÂNSIZ olan referans). KAPI: R1 3/3 tohumda gövde ACIK VE
  ort.AUC(R1) − ort.AUC(R0) ≥ 0,05 VE |ort.AUC(R1) − ort.AUC(R2)| ≤ 0,02 → hibrit, büyük
  basamakların ÖNERİLEN reçetesi olarak belgelenir. Aksi → belgelenmez, rapor ne çıktıysa.
H2 (yönlendirme, `recete`): R1 reçetesiyle router_balance "bias" ↔ "loss", 3 tohum. KAPI:
  ort. max_share(bias) ≤ ort. max_share(loss) VE ort.AUC düşüşü ≤ 0,01 → GIGA varsayılanı
  "bias" KALIR; aksi → GIGA varsayılanı "loss"a çevrilir.
H3 (gerçek veri, `gercek`): canlı 282M'nin eğitim CSV'si (data/meta_dataset_live_1m_2026-09-23b,
  16.198 satır), kartla AYNI yöntem (purged 3-fold, purge=35), MINI_GIGA, R0 ↔ R1.
  Ön-kayıtlı beklenti: R1 gövdeyi açar (≥2/3 fold ACIK) ama BECERİ YOK. BECERİ kapısı:
  fold AUC'lerinin ortalaması − 1,645·std/√3 > 0,5 (tek yönlü). Geçmezse "BECERI_YOK".
H4 (gönderim, `gonderim`): yeni sıralı gönderim eskisiyle BİT-DENK (fark 0) ve ölçülen
  her boyutta CPU süresi ≤ eski.
H5 (bellek, `bellek`): hibrit durumu MEGA/GIGA'da ÖLÇÜLÜR (her benzersiz şekil için gerçek
  optimizatör adımı × adet); noktalama MINI_GIGA'da saklanan aktivasyon baytını ≥%50
  azaltır VE gradyan farkı ≤ 1e-6.

ÖN-KAYIT DEĞİŞİKLİĞİ (2026-11-06 ~16:05, HİÇBİR SONUÇ OKUNMADAN): ilk başlatmada epok ≈25 sn
ölçüldü (18 koşu ≈2,5 sa). MINI_GIGA n_routed 32→16 (uzman/top-k 8→4), max_epochs 30→20,
patience 8→6 yapıldı; kapılar AYNI. Durdurma anında biten tek bir R0 koşusunun dosyası
okunmadan `recete_ara_IPTAL_okunmadi.json` adıyla arşivlendi.

TEŞHİS (SONRADAN, kapısız): `--asama teshis` — H1'in ilk R1 sonucu görüldükten sonra eklendi
(olasılık kalitesi: Brier/log-kayıp/ECE/eşik ötesi pay); hiçbir kapıya bağlanmaz.
TEŞHİS-2 (SONRADAN, kapısız): `--asama teshis2` — R1 tohum 13 başarısız görüldükten sonra:
R1a (hibrit, adafactor_lr=1e-3; R0'dan tek fark 1-B AdamW) + tohum 13 epok eğrisi.
İKİNCİ ÖN-KAYIT H1B (`--asama h1b`; H1 sonuçlarından SONRA, kendi koşusundan ÖNCE yazıldı):
hibrit + ısınmalı kosinüs, YENİ tohumlar 21-23, kapı H1 ile aynı biçim — bkz. `h1b`.
ÜÇÜNCÜ ÖN-KAYIT H1C/H3C (`--asama h1c [--tohum]`, `gercek_c [--fold]`; önceki tüm sonuçlardan
SONRA, kendi koşusundan ÖNCE): mutlak adımlı faktörlü optimizatör, tohumlar 31-33 — bkz. `h1c`.
DÖRDÜNCÜ ÖN-KAYIT H1D (`--asama h1d [--tohum]`): + bf16 birinci moment, tohumlar 41-43 — bkz. `h1d`.

Kullanım: python -m research.tur114_mega_gelistirme --asama gonderim|bellek|recete|teshis|teshis2|h1b|gercek|rapor
Ara sonuçlar ~/nihai_hist/tur114/, karne data/tur114_mega_karne.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from nihai.ai import neural  # noqa: E402
from nihai.console import ensure_utf8_stdout  # noqa: E402

torch = neural.torch
OUT = Path.home() / "nihai_hist" / "tur114"
KARNE = REPO / "data" / "tur114_mega_karne.json"
GERCEK_CSV = REPO / "data" / "meta_dataset_live_1m_2026-09-23b.csv"

# GIGA'nın ayırt edici özellikleri korunur: top-4, sapma dengesi (uzman/top-k = 4; GIGA 32).
MINI_GIGA: dict[str, Any] = dict(d_model=64, n_blocks=4, n_heads=4, expert_ffn=32,
                                 n_routed=16, top_k=4, shared_ffn=64)
RECETELER: dict[str, dict[str, Any]] = {
    "R0_adafactor_lr1e-3": {"optimizer_name": "adafactor", "lr": 1e-3},
    "R1_hybrid": {"optimizer_name": "hybrid", "lr": 1e-3},
    "R2_adamw": {"optimizer_name": "adamw", "lr": 1e-3},
}
ORTAK_FIT: dict[str, Any] = dict(max_epochs=20, patience=6, batch_size=256, weight_decay=1e-4)
TOHUMLAR = (11, 12, 13)
# Paralel koşularda süreç başına torch iş parçacığı (h1c/h1d/gercek_c; `--is-parcacigi`).
IS_PARCACIGI = 4


def _yaz(ad: str, obj: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{ad}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def _oku(ad: str) -> dict | None:
    p = OUT / f"{ad}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _mini_yamasi(ek: dict[str, Any] | None = None) -> None:
    """`_build_torch_model`'i GIGA için küçültülmüş sabitlerle sarar (yalnız bu süreçte)."""
    orj = getattr(neural, "_tur114_orj_build", None) or neural._build_torch_model
    neural._tur114_orj_build = orj   # type: ignore[attr-defined]
    over = {**MINI_GIGA, **(ek or {})}

    def sarili(tier, names, seed, extra_heads=None, **ov):
        if tier == "quant_transformer_giga":
            ov = {**over, **ov}
        return orj(tier, names, seed, extra_heads, **ov)

    neural._build_torch_model = sarili  # type: ignore[assignment]


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    v = neural._auc_np(np.asarray(y, float), np.asarray(p, float))
    return float(v) if v is not None else float("nan")


def _yonlendirme(nc: Any, X: np.ndarray) -> dict:
    st = neural.moe_routing_stats(nc, X[:1024])
    if not st:
        return {}
    bl = [b for b in st["blocks"] if b["usage"] is not None]
    return {"max_share_max": float(max(b["max_share"] for b in bl)),
            "max_share_ort": float(np.mean([b["max_share"] for b in bl])),
            "entropy_norm_min": float(min(b["entropy_norm"] for b in bl)),
            "collapsed_any": bool(any(b["collapsed"] for b in bl))}


# --------------------------------------------------------------------------- H4 gönderim
def _eski_gonderim(flat, top_i, top_p, experts, out):
    """Tur-32..113 gönderimi (karşılaştırma için birebir kopya)."""
    for e in range(len(experts)):
        hit = top_i == e
        if not bool(hit.any()):
            continue
        idx, kpos = hit.nonzero(as_tuple=True)
        out.index_add_(0, idx, (experts[e](flat[idx]) * top_p[idx, kpos].unsqueeze(-1)).to(out.dtype))
    return out


def gonderim(tekrar: int = 7) -> dict:
    res: list[dict] = []
    torch.set_num_threads(4)
    for ad, d, e, k, h in (("MEGA", 768, 80, 2, 640), ("GIGA", 1024, 128, 4, 512)):
        torch.manual_seed(0)
        ffn = neural._FineGrainedMoEFFN(d, h, e, k, 64, 0.0).eval()
        for n_tok in (100, 3200, 12800):
            if ad == "GIGA" and n_tok > 3200:
                continue
            x = torch.randn(n_tok, d)
            with torch.no_grad():
                probs = torch.softmax(ffn.router(x), dim=-1)
                tp, ti = torch.topk(probs, k, dim=-1)
                tp = tp / tp.sum(-1, keepdim=True)
                a = _eski_gonderim(x, ti, tp, ffn.experts, torch.zeros_like(x))
                b = neural._dispatch_sorted(x, ti, tp, ffn.experts, torch.zeros_like(x))
                fark = float((a - b).abs().max())
                ts: dict[str, list[float]] = {"eski": [], "yeni": []}
                for _ in range(tekrar):
                    for ad2, f in (("eski", _eski_gonderim), ("yeni", neural._dispatch_sorted)):
                        t0 = time.perf_counter()
                        f(x, ti, tp, ffn.experts, torch.zeros_like(x))
                        ts[ad2].append(time.perf_counter() - t0)
            r: dict[str, Any] = {"basamak": ad, "d": d, "uzman": e, "top_k": k, "token": n_tok, "fark": fark,
                 "eski_ms": 1000 * float(np.median(ts["eski"])),
                 "yeni_ms": 1000 * float(np.median(ts["yeni"]))}
            r["hizlanma"] = r["eski_ms"] / max(r["yeni_ms"], 1e-9)
            print(r, flush=True)
            res.append(r)
    ozet = {"satirlar": res, "aygit": "cpu", "torch_threads": torch.get_num_threads(),
            "bit_denk": all(r["fark"] == 0.0 for r in res),
            "hep_hizli": all(r["yeni_ms"] <= r["eski_ms"] for r in res)}
    _yaz("gonderim", ozet)
    return ozet


def gonderim_gpu(tekrar: int = 15) -> dict:
    """H4'ün GPU kolu (kullanıcı kartı boşaltınca eklendi; H4 kapısı CPU'da zaten ölçüldü —
    bu kol eşitleme kazancının BEKLENDİĞİ aygıtı ölçer). Zaman `torch.cuda.synchronize` ile;
    ileri geçiş başına eşitleme sayısı da sayılır (eski: uzman başına 1, yeni: 1)."""
    if not torch.cuda.is_available():
        return {"hata": "CUDA yok"}
    dev = torch.device("cuda")
    res: list[dict] = []
    for ad, d, e, k, h in (("MEGA", 768, 80, 2, 640), ("GIGA", 1024, 128, 4, 512)):
        torch.manual_seed(0)
        ffn = neural._FineGrainedMoEFFN(d, h, e, k, 64, 0.0).eval().to(dev)
        for n_tok in (100, 3200, 12800):
            x = torch.randn(n_tok, d, device=dev)
            with torch.no_grad():
                probs = torch.softmax(ffn.router(x), dim=-1)
                tp, ti = torch.topk(probs, k, dim=-1)
                tp = tp / tp.sum(-1, keepdim=True)
                a = _eski_gonderim(x, ti, tp, ffn.experts, torch.zeros_like(x))
                b = neural._dispatch_sorted(x, ti, tp, ffn.experts, torch.zeros_like(x))
                fark = float((a - b).abs().max())
                ts: dict[str, list[float]] = {"eski": [], "yeni": []}
                for _ in range(3):   # ısınma
                    _eski_gonderim(x, ti, tp, ffn.experts, torch.zeros_like(x))
                    neural._dispatch_sorted(x, ti, tp, ffn.experts, torch.zeros_like(x))
                for _ in range(tekrar):
                    for ad2, f in (("eski", _eski_gonderim), ("yeni", neural._dispatch_sorted)):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        f(x, ti, tp, ffn.experts, torch.zeros_like(x))
                        torch.cuda.synchronize()
                        ts[ad2].append(time.perf_counter() - t0)
            r: dict[str, Any] = {"basamak": ad, "token": n_tok, "fark_max": fark,
                                 "eski_ms": 1000 * float(np.median(ts["eski"])),
                                 "yeni_ms": 1000 * float(np.median(ts["yeni"])),
                                 "esitleme_eski": e, "esitleme_yeni": 1}
            r["hizlanma"] = r["eski_ms"] / max(r["yeni_ms"], 1e-9)
            print(r, flush=True)
            res.append(r)
    ozet = {"satirlar": res, "aygit": torch.cuda.get_device_name(0),
            "not": "CUDA index_add_ atomik toplama kullanır → fark 0 olmayabilir (sıra-bağımlı "
                   "yuvarlama); bit-denklik iddiası CPU içindir (H4)."}
    _yaz("gonderim_gpu", ozet)
    return ozet


# --------------------------------------------------------------------------- H5 bellek
def _durum_bayt_sekil(shape: tuple[int, ...], opt_ad: str) -> int:
    """Tek bir şekil için GERÇEK optimizatör adımından sonra durum baytı."""
    p = torch.nn.Parameter(torch.zeros(shape))
    p.grad = torch.full(shape, 1e-3)
    opt = neural._make_optimizer([p], opt_ad, lr=1e-3, weight_decay=0.0,
                                 adafactor_lr=(1e-2 if opt_ad == "hybrid" else None))
    opt.step()
    return neural.optimizer_state_bytes(opt)


def _basamak_durum(tier: str, f: int = 25) -> dict:
    names = [f"f{i}" for i in range(f)]
    with torch.device("meta"):
        m = neural._tier_class(tier)(names)
    sekiller: dict[tuple[int, ...], int] = {}
    n_vec = n_mat = 0
    for p in m.parameters():
        sekiller[tuple(p.shape)] = sekiller.get(tuple(p.shape), 0) + 1
        if p.ndim < 2:
            n_vec += p.numel()
        else:
            n_mat += p.numel()
    toplam = n_vec + n_mat
    bayt = {o: 0 for o in ("adamw", "adafactor", "hybrid", "factored", "factored_momentum")}
    for sh, adet in sekiller.items():
        for o in bayt:
            bayt[o] += adet * _durum_bayt_sekil(sh, o)
    return {"tier": tier, "toplam_param": toplam, "vektor_param": n_vec, "matris_param": n_mat,
            "benzersiz_sekil": len(sekiller),
            "durum_GB": {o: round(v / 1e9, 4) for o, v in bayt.items()},
            "agirlik_fp32_GB": round(4 * toplam / 1e9, 2),
            "agirlik_bf16_GB": round(2 * toplam / 1e9, 2),
            "gradyan_fp32_GB": round(4 * toplam / 1e9, 2)}


def _kayit_bayt(model, x, y, ckpt: bool) -> tuple[int, dict]:
    toplam = [0]

    def pack(t):
        toplam[0] += int(t.numel() * t.element_size())
        return t

    model.train()
    model.grad_checkpoint = ckpt
    model.zero_grad(set_to_none=True)
    torch.manual_seed(123)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = model(x)
        loss = neural._compute_loss(out, y, {})
    loss.backward()
    g = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
    model.grad_checkpoint = False
    return toplam[0], g


def bellek() -> dict:
    torch.set_num_threads(4)
    # (1) Ölçüm yöntemini MINI üzerinde tam modelin gerçek optimizatör durumuyla doğrula.
    _mini_yamasi()
    names = [f"h_{i}" for i in range(8)] + [f"d_{i}" for i in range(8)] + [f"w_{i}" for i in range(8)]
    m = neural._build_torch_model("quant_transformer_giga", names, 1)
    dogrulama = {}
    for o in ("adamw", "adafactor", "hybrid", "factored", "factored_momentum"):
        for p in m.parameters():
            p.grad = torch.full_like(p, 1e-3)
        opt = neural._make_optimizer(list(m.parameters()), o, lr=1e-3, weight_decay=0.0,
                                     adafactor_lr=(1e-2 if o == "hybrid" else None))
        opt.step()
        gercek = neural.optimizer_state_bytes(opt)
        sekiller: dict[tuple[int, ...], int] = {}
        for p in m.parameters():
            sekiller[tuple(p.shape)] = sekiller.get(tuple(p.shape), 0) + 1
        tahmin = sum(adet * _durum_bayt_sekil(sh, o) for sh, adet in sekiller.items())
        dogrulama[o] = {"tam_model": gercek, "sekil_yontemi": tahmin, "esit": gercek == tahmin}
    print("doğrulama", dogrulama, flush=True)
    # (2) Noktalama: saklanan aktivasyon baytı + gradyan eşitliği.
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.standard_normal((128, len(names))), dtype=torch.float32)
    y = torch.tensor(rng.integers(0, 2, 128))
    b0, g0 = _kayit_bayt(m, x, y, False)
    b1, g1 = _kayit_bayt(m, x, y, True)
    gfark = max(float((g0[k] - g1[k]).abs().max()) for k in g0)
    nokt = {"kayit_bayt_normal": b0, "kayit_bayt_noktali": b1,
            "azalma": 1.0 - b1 / max(b0, 1), "gradyan_fark_max": gfark,
            "ayni_param_seti": set(g0) == set(g1)}
    print("noktalama", nokt, flush=True)
    # (3) Gerçek ölçek (meta aygıtında kurulum, benzersiz şekil başına gerçek adım).
    neural._build_torch_model = neural._tur114_orj_build  # type: ignore[attr-defined]
    basamaklar = {}
    for t in ("quant_transformer_moe_xl", "quant_transformer_ultra", "quant_transformer_mega",
              "quant_transformer_giga"):
        t0 = time.perf_counter()
        basamaklar[t] = _basamak_durum(t)
        basamaklar[t]["sn"] = round(time.perf_counter() - t0, 1)
        print(basamaklar[t], flush=True)
    ozet = {"dogrulama": dogrulama, "noktalama": nokt, "basamaklar": basamaklar}
    _yaz("bellek", ozet)
    return ozet


# --------------------------------------------------------------------------- H1/H2 reçete
def sentetik(n: int = 8000, seed: int = 2026
             ) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """(X, y, adlar, gerçek_olasılık). Gerçek olasılık BAYES tavanını verir."""
    rng = np.random.default_rng(seed)
    names = [f"h_{i}" for i in range(8)] + [f"d_{i}" for i in range(8)] + [f"w_{i}" for i in range(8)]
    X = rng.standard_normal((n, len(names)))
    logit = (1.2 * X[:, 0] * X[:, 1] + 1.0 * np.sin(2.0 * X[:, 8]) + 0.8 * X[:, 16]
             - 0.6 * (X[:, 3] ** 2 - 1.0) + 0.7 * X[:, 10] * (X[:, 20] > 0))
    p_true = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n) < p_true).astype(float)
    return X, y, names, p_true


def _kos(X, y, names, n_tr, recete: dict, tohum: int, ek: dict | None = None) -> dict:
    _mini_yamasi(ek)
    nc = neural.NeuralCapacity("quant_transformer_giga", names, seed=tohum)
    t0 = time.perf_counter()
    nc.fit(X[:n_tr], y[:n_tr], **ORTAK_FIT, **recete)
    sn = time.perf_counter() - t0
    p = nc.predict_proba(X[n_tr:])
    m = nc.meta()
    return {"tohum": tohum, "auc_test": _auc(y[n_tr:], p), "govde": m["govde"],
            "epok": m["n_epochs_trained"], "sn": round(sn, 1),
            "param": m["param_count"], "yonlendirme": _yonlendirme(nc, X[n_tr:]),
            "uyari": m.get("recipe_uyarilari"), "router_balance": m["recipe"]["router_balance"],
            "brier_test": neural.evaluation_metrics(y[n_tr:], p)["brier"]}


def recete() -> dict:
    torch.set_num_threads(4)
    X, y, names, p_true = sentetik()
    n_tr = 6000
    sonuc: dict[str, Any] = _oku("recete_ara") or {}
    # Bayes tavanı (gerçek olasılık biliniyor) — "ne kadar öğrenilebilir" referansı.
    sonuc["bayes_auc_test"] = _auc(y[n_tr:], p_true[n_tr:])
    plan: list[tuple[str, dict[str, Any], dict[str, Any] | None]] = [
        (ad, rc, None) for ad, rc in RECETELER.items()]
    plan.append(("R1_hybrid_loss", RECETELER["R1_hybrid"], {"router_balance": "loss"}))
    for ad, r, ek in plan:
        for tohum in TOHUMLAR:
            if any(s["tohum"] == tohum for s in sonuc.get(ad, [])):
                continue
            s = _kos(X, y, names, n_tr, r, tohum, ek)
            print(ad, json.dumps({k: s[k] for k in ("tohum", "auc_test", "epok", "sn")}),
                  s["govde"]["kod"], f"p_std={s['govde']['p_std']:.2e}",
                  "γ_oran=", (s["govde"]["layerscale"] or {}).get("medyan_baslangic_orani"),
                  s["yonlendirme"], flush=True)
            sonuc.setdefault(ad, []).append(s)
            _yaz("recete_ara", sonuc)
    _yaz("recete", sonuc)
    return sonuc


# --------------------------------------------------------------------------- TEŞHİS (SONRADAN)
def teshis() -> dict:
    """TEŞHİS (SONRADAN, kapısız) — H1 sonuçları görüldükten SONRA eklendi: ilk R1 koşusu gövdeyi
    açtı (p std 0,13) ama AUC'yi R0'a göre yalnız +0,006 artırdı. Soru: fark sıralamada değilse
    olasılığın KENDİSİNDE mi (Brier, log-kayıp, ECE, eşik ötesi karar payı)? Tek tohum (11), aynı
    veri/yapılandırma; hiçbir kapı bağlanmaz, ön-kayıtlı hüküm DEĞİŞMEZ."""
    torch.set_num_threads(4)
    X, y, names, p_true = sentetik()
    n_tr = 6000
    yt = y[n_tr:]
    sonuc: dict[str, Any] = _oku("teshis_ara") or {}

    def _ozet(p: np.ndarray) -> dict:
        p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
        met = neural.evaluation_metrics(yt, p)
        return {"auc": met["auc"], "brier": met["brier"], "ece": met["ece"],
                "log_kayip": float(-np.mean(yt * np.log(p) + (1 - yt) * np.log(1 - p))),
                "p_std": float(np.std(p)),
                "esik_disi_pay_0.55": float(np.mean((p > 0.55) | (p < 0.45)))}

    sonuc["bayes"] = _ozet(p_true[n_tr:])
    sonuc["taban_sabit"] = _ozet(np.full(len(yt), float(np.mean(y[:n_tr]))))
    for ad, r in RECETELER.items():
        if ad in sonuc:
            continue
        _mini_yamasi()
        nc = neural.NeuralCapacity("quant_transformer_giga", names, seed=11)
        nc.fit(X[:n_tr], y[:n_tr], **ORTAK_FIT, **r)
        sonuc[ad] = _ozet(nc.predict_proba(X[n_tr:]))
        print("TESHIS", ad, sonuc[ad], flush=True)
        _yaz("teshis_ara", sonuc)
    _yaz("teshis", sonuc)
    return sonuc


def teshis2() -> dict:
    """TEŞHİS-2 (SONRADAN, kapısız) — H1 koşuları görüldükten SONRA eklendi: R1 (hibrit,
    adafactor_lr=1e-2) tohum 12'de AUC 0,754, tohum 13'te 0,439 ve gövde KAPALI (γ 32× açık
    olmasına rağmen). İki soru: (a) γ düzeltmesi TEK BAŞINA ne yapar? R1a = hibrit ama matris
    lr'si R0 ile aynı (adafactor_lr=1e-3) → R0'dan tek fark 1-B tensörlerin AdamW'ye geçmesi.
    (b) tohum 13'te ne oldu? Epok başına val kaybı ve en iyi epok. Kapı YOK."""
    torch.set_num_threads(4)
    X, y, names, _ = sentetik()
    n_tr = 6000
    sonuc: dict[str, Any] = _oku("teshis2_ara") or {}
    r1a = {"optimizer_name": "hybrid", "lr": 1e-3, "adafactor_lr": 1e-3}
    for tohum in TOHUMLAR:
        if any(s["tohum"] == tohum for s in sonuc.get("R1a_hybrid_aflr1e-3", [])):
            continue
        s = _kos(X, y, names, n_tr, r1a, tohum)
        print("TESHIS2 R1a", tohum, round(s["auc_test"], 4), s["govde"]["kod"],
              f"p_std={s['govde']['p_std']:.2e}",
              (s["govde"]["layerscale"] or {}).get("medyan_baslangic_orani"), flush=True)
        sonuc.setdefault("R1a_hybrid_aflr1e-3", []).append(s)
        _yaz("teshis2_ara", sonuc)
    if "R1_tohum13_egri" not in sonuc:
        _mini_yamasi()
        egri: list[dict] = []
        nc = neural.NeuralCapacity("quant_transformer_giga", names, seed=13)
        nc.fit(X[:n_tr], y[:n_tr], **ORTAK_FIT, **RECETELER["R1_hybrid"],
               progress=lambda e: egri.append({"epok": e["epoch"], "val": e["val_loss"],
                                               "egitim_son": e["train_loss_last_batch"]}))
        vals = [e["val"] for e in egri if e["val"] is not None]
        sonuc["R1_tohum13_egri"] = {
            "egri": egri, "en_iyi_epok": int(np.argmin(vals)) + 1 if vals else None,
            "auc_test": _auc(y[n_tr:], nc.predict_proba(X[n_tr:])), "govde": nc.meta()["govde"]}
        print("TESHIS2 egri13", sonuc["R1_tohum13_egri"]["en_iyi_epok"],
              [round(v, 4) for v in vals], flush=True)
    _yaz("teshis2", sonuc)
    return sonuc


H1B_TOHUMLAR = (21, 22, 23)
R1C: dict[str, Any] = {"optimizer_name": "hybrid", "lr": 1e-3, "scheduler": "cosine",
                       "warmup_frac": 0.05}


def h1b() -> dict:
    """İKİNCİ ÖN-KAYIT — H1B (2026-11-06 ~17:20; H1 sonuçları görüldükten SONRA, H1B koşusundan
    ÖNCE yazıldı). Gözlem: R1 (hibrit, sabit lr) tohum 12'de AdamW düzeyine çıktı (0,754),
    tohum 13'te çöktü (0,439); R1a (yalnız γ düzeltmesi) istikrarlı ama zayıf. Hipotez: çöküş
    erken adımlardaki büyük göreli Adafactor adımıdır; ısınmalı kosinüs (warmup %5) bunu
    önler. Seçim etkisini azaltmak için YENİ tohumlar (21, 22, 23), aynı veri/yapılandırma.
    KAPI (H1 ile aynı biçim, R0/R2 ortalamaları H1 koşularından): R1c 3/3 ACIK VE
    ort.AUC(R1c) − ort.AUC(R0) ≥ 0,05 VE |ort.AUC(R1c) − ort.AUC(R2)| ≤ 0,02 → "hibrit +
    ısınmalı kosinüs" büyük basamakların ÖNERİLEN reçetesi olarak belgelenir; aksi → hayır."""
    torch.set_num_threads(3)
    X, y, names, _ = sentetik()
    n_tr = 6000
    sonuc: dict[str, Any] = _oku("h1b_ara") or {}
    for tohum in H1B_TOHUMLAR:
        if any(s["tohum"] == tohum for s in sonuc.get("R1c_hybrid_cosine", [])):
            continue
        s = _kos(X, y, names, n_tr, R1C, tohum)
        print("H1B R1c", tohum, round(s["auc_test"], 4), s["govde"]["kod"],
              f"p_std={s['govde']['p_std']:.2e}", flush=True)
        sonuc.setdefault("R1c_hybrid_cosine", []).append(s)
        _yaz("h1b_ara", sonuc)
    _yaz("h1b", sonuc)
    return sonuc


H1C_TOHUMLAR = (31, 32, 33)
R4: dict[str, Any] = {"optimizer_name": "factored", "lr": 1e-3}


def h1c(tohum: int | None = None) -> dict:
    """ÜÇÜNCÜ ÖN-KAYIT — H1C (2026-11-06 ~19:00; H1/H1B/H2/H3 ve TEŞHİS sonuçlarından SONRA,
    H1C koşusundan ÖNCE yazıldı; `_FactoredAbs` o sonuçlardan SONRA yazıldı ve HİÇBİR koşuda
    denenmeden bu kayda bağlandı).

    Teşhis: R1a (göreli Adafactor, lr 1e-3) γ'yı açıp yavaş öğreniyor; R1 (lr 1e-2) hızlı ama
    kararsız. İkisinin ortak nedeni adımın RMS(θ) ile ölçeklenmesi. Hipotez: faktörlü ikinci
    moment (O(√n) durum — MEGA/GIGA'ya sığar) + MUTLAK adım (`optimizer_name="factored"`)
    AdamW'nin istikrarına yaklaşır. YENİ tohumlar (31, 32, 33), aynı veri, aynı ORTAK_FIT
    (sabit lr — R0/R2 ile aynı koşul).
    KAPI (H1 ile aynı biçim; R0/R2 ortalamaları H1 koşularından): R4 3/3 ACIK VE
    ort.AUC(R4) − ort.AUC(R0) ≥ 0,05 VE |ort.AUC(R4) − ort.AUC(R2)| ≤ 0,02 → "factored"
    MEGA/GIGA'nın ÖNERİLEN (belleğe sığan) reçetesi olarak belgelenir; aksi → hayır.
    Kapısız ek: Brier (R2 ile kıyas). H3C (`gercek_c`): aynı reçete 282M verisinde purged
    3-fold; beklenti BECERI_YOK (H3 ile aynı hüküm kapısı) — reçete sahte beceri ÜRETMEMELİ.
    YENİDEN BAŞLATMA (~19:20): ilk başlatma, birim testinin yakaladığı NaN kusuru (sıfır gradyanlı
    satır×sütunda r·c alt-taşması) nedeniyle HİÇBİR koşu bitmeden durduruldu; kod düzeltildi, kapı
    ve tohumlar DEĞİŞMEDİ."""
    torch.set_num_threads(4)
    X, y, names, _ = sentetik()
    n_tr = 6000
    for t in ([tohum] if tohum is not None else list(H1C_TOHUMLAR)):
        ad = f"h1c_{t}"
        if _oku(ad):
            continue
        s = _kos(X, y, names, n_tr, R4, t)
        print("H1C R4", t, round(s["auc_test"], 4), s["govde"]["kod"],
              f"p_std={s['govde']['p_std']:.2e}", "brier", round(s.get("brier_test", float("nan")), 4),
              flush=True)
        _yaz(ad, s)
    return {t: _oku(f"h1c_{t}") for t in H1C_TOHUMLAR}


def gercek_c(fold: int | None = None) -> dict:
    """H3C — H1C ile aynı ön-kayıt (bkz. `h1c`): factored reçetesi gerçek veride."""
    torch.set_num_threads(IS_PARCACIGI)
    from research.purged_cv import purged_folds
    from research.train_neural import load_real_dataset
    X, y, names, purge = load_real_dataset(str(GERCEK_CSV))
    n = len(y)
    embargo = max(1, int(round(n * 0.01)))
    for fi, (tr, te) in enumerate(purged_folds(n, 3, embargo, purge=purge)):
        if (fold is not None and fi != fold) or _oku(f"gercek_c_{fi}"):
            continue
        _mini_yamasi()
        nc = neural.NeuralCapacity("quant_transformer_giga", names, seed=42 + fi)
        nc.fit(X[tr], y[tr], **ORTAK_FIT, **R4)
        p = nc.predict_proba(X[te])
        s = {"fold": fi, "auc": _auc(y[te], p), "govde_test": nc.body_check(X[te]),
             "brier": neural.evaluation_metrics(y[te], p)["brier"],
             "taban_brier": float(np.mean((y[te] - np.mean(y[tr])) ** 2)),
             "epok": nc.meta()["n_epochs_trained"]}
        print("H3C R4", fi, round(s["auc"], 4), s["govde_test"]["kod"], s["govde_test"].get("neden"),
              flush=True)
        _yaz(f"gercek_c_{fi}", s)
    return {fi: _oku(f"gercek_c_{fi}") for fi in range(3)}


H1D_TOHUMLAR = (41, 42, 43)
R5: dict[str, Any] = {"optimizer_name": "factored_momentum", "lr": 1e-3}


def h1d(tohum: int | None = None) -> dict:
    """DÖRDÜNCÜ ÖN-KAYIT — H1D (2026-11-06 ~19:45; H1C sonucundan SONRA, H1D koşusundan ÖNCE yazıldı;
    `factored_momentum` H1C'den sonra yazıldı ve hiçbir koşuda denenmeden bu kayda bağlandı).

    Gözlem (H1/H1B/H1C): momentumsuz her faktörlü reçete (göreli ya da mutlak adım) bazı
    tohumlarda girdiyi yok sayan çözüme çöktü (AUC 0,439 / 0,702-KAPALI / 0,347 / 0,638);
    AdamW hiçbir tohumda çökmedi. AdamW'den kalan iki fark: birinci moment ve eleman başına
    ikinci moment. Hipotez: bf16 birinci moment (β₁=0,9; 2 bayt/parametre — AdamW'nin 8'ine
    karşı) çöküşü önler. YENİ tohumlar (41, 42, 43), aynı veri ve ORTAK_FIT.
    KAPI (öncekilerle aynı biçim): R5 3/3 ACIK VE ort.AUC(R5) − ort.AUC(R0) ≥ 0,05 VE
    |ort.AUC(R5) − ort.AUC(R2)| ≤ 0,02 → "factored_momentum" MEGA/GIGA'nın önerilen reçetesi.
    ÇOKLU DENEME: bu, aynı kapıya karşı DÖRDÜNCÜ reçetedir (H1, H1B, H1C, H1D); rapor bunu
    söyler. Kapı etki büyüklüğü + 3/3 tutarlılık istediği için çöken bir reçetenin şansla
    geçmesi zordur ama sıfır değildir."""
    torch.set_num_threads(IS_PARCACIGI)
    X, y, names, _ = sentetik()
    n_tr = 6000
    for t in ([tohum] if tohum is not None else list(H1D_TOHUMLAR)):
        ad = f"h1d_{t}"
        if _oku(ad):
            continue
        s = _kos(X, y, names, n_tr, R5, t)
        print("H1D R5", t, round(s["auc_test"], 4), s["govde"]["kod"],
              f"p_std={s['govde']['p_std']:.2e}", "brier", round(s.get("brier_test", float("nan")), 4),
              flush=True)
        _yaz(ad, s)
    return {t: _oku(f"h1d_{t}") for t in H1D_TOHUMLAR}


H6_RECETELER: dict[str, dict[str, Any]] = {
    "A_canli_kart": {"optimizer_name": "adafactor", "lr": 1e-3},
    "B_factored_momentum": {"optimizer_name": "factored_momentum", "lr": 1e-3},
}


def _auc_bootstrap_alt(y: np.ndarray, p: np.ndarray, n: int = 1000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        v = neural._auc_np(y[i], p[i])
        if v is not None:
            vals.append(v)
    return float(np.quantile(vals, 0.05)) if vals else float("nan")


def olcek(ad: str | None = None) -> dict:
    """BEŞİNCİ ÖN-KAYIT — H6, GERÇEK ÖLÇEK (2026-11-06 ~20:05; kullanıcı GPU'yu boşaltınca,
    H1D sonucu GÖRÜLMEDEN yazıldı; B reçetesi H1D'den bağımsız olarak önceden seçildi).

    Ailenin bu kartın belleğine (8 GB, ~4,8 GB boş) sığan en büyük üyesi canlı 282M basamağıdır
    (`quant_transformer_moe_xl`, TAM boyut, MINI DEĞİL). Veri: canlı modelin kendi CSV'si,
    kronolojik bölme — ilk %80 eğitim (fit içi val = onun son %15'i), 35 satır purge, son %20
    test. A = canlı kartın reçetesi (adafactor lr=1e-3, bf16 autocast), B = factored_momentum
    (lr=1e-3, bf16). İkisi de toplu iş 64, max_epochs 20, sabır 6, tohum 42.
    H6-i (mekanizma, gerçek ölçekte): A → gövde KAPALI + neden GAMMA_DONUK (canlı artefaktın
    tekrarı); B → γ medyan oranı > 2 (artık dallar açıldı). İkisi birden → "mekanizma gerçek
    ölçekte doğrulandı".
    H6-ii (beceri): test AUC'nin bootstrap %5 alt sınırı > 0,5 → BECERI_VAR; aksi BECERI_YOK.
    Beklenti (ACI DERS #5, H3): iki reçetede de BECERI_YOK."""
    if not torch.cuda.is_available():
        return {"hata": "CUDA yok"}
    from research.train_neural import load_real_dataset
    X, y, names, purge = load_real_dataset(str(GERCEK_CSV))
    n = len(y)
    n_tr = int(n * 0.8)
    te0 = n_tr + int(purge or 35)
    for rad, rec in H6_RECETELER.items():
        if (ad is not None and rad != ad) or _oku(f"olcek_{rad}"):
            continue
        nc = neural.NeuralCapacity("quant_transformer_moe_xl", names, seed=42)
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        nc.fit(X[:n_tr], y[:n_tr], max_epochs=20, patience=6, batch_size=64, device="cuda",
               amp=True, **rec)
        p = nc.predict_proba(X[te0:])
        govde = nc.body_check(X[te0:])
        s = {"recete": rec, "n_tr": n_tr, "n_te": int(n - te0), "auc": _auc(y[te0:], p),
             "auc_alt_bootstrap": _auc_bootstrap_alt(y[te0:], p),
             "brier": neural.evaluation_metrics(y[te0:], p)["brier"],
             "taban_brier": float(np.mean((y[te0:] - np.mean(y[:n_tr])) ** 2)),
             "govde_test": govde, "govde_fit": nc.meta()["govde"],
             "param": nc.param_count(), "epok": nc.meta()["n_epochs_trained"],
             "sn": round(time.perf_counter() - t0, 1),
             "vram_tepe_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
        s["hukum"] = "BECERI_VAR" if s["auc_alt_bootstrap"] > 0.5 else "BECERI_YOK"
        print("H6", rad, round(s["auc"], 4), govde["kod"], govde.get("neden"),
              (govde.get("layerscale") or {}).get("medyan_baslangic_orani"), s["epok"], s["sn"],
              s["vram_tepe_GB"], flush=True)
        _yaz(f"olcek_{rad}", s)
        del nc
        torch.cuda.empty_cache()
    return {k: _oku(f"olcek_{k}") for k in H6_RECETELER}


# --------------------------------------------------------------------------- H3 gerçek veri
def gercek() -> dict:
    torch.set_num_threads(4)
    from research.purged_cv import purged_folds
    from research.train_neural import load_real_dataset
    X, y, names, purge = load_real_dataset(str(GERCEK_CSV))
    n = len(y)
    embargo = max(1, int(round(n * 0.01)))
    sonuc: dict[str, Any] = _oku("gercek_ara") or {}
    for ad in ("R0_adafactor_lr1e-3", "R1_hybrid"):
        for fi, (tr, te) in enumerate(purged_folds(n, 3, embargo, purge=purge)):
            if any(s["fold"] == fi for s in sonuc.get(ad, [])):
                continue
            _mini_yamasi()
            nc = neural.NeuralCapacity("quant_transformer_giga", names, seed=42 + fi)
            t0 = time.perf_counter()
            nc.fit(X[tr], y[tr], **ORTAK_FIT, **RECETELER[ad])
            p = nc.predict_proba(X[te])
            s = {"fold": fi, "n_tr": int(len(tr)), "n_te": int(len(te)),
                 "auc": _auc(y[te], p), "govde_fit": nc.meta()["govde"],
                 "govde_test": nc.body_check(X[te]), "epok": nc.meta()["n_epochs_trained"],
                 "sn": round(time.perf_counter() - t0, 1)}
            print(ad, fi, round(s["auc"], 4), s["govde_test"]["kod"],
                  f"p_std={s['govde_test']['p_std']:.2e}", s["epok"], s["sn"], flush=True)
            sonuc.setdefault(ad, []).append(s)
            _yaz("gercek_ara", sonuc)
    sonuc["veri"] = {"csv": str(GERCEK_CSV.relative_to(REPO)), "n": n, "purge": purge,
                     "pos_rate": float(np.mean(y)), "kart_282m_oos_auc": 0.5031}
    _yaz("gercek", sonuc)
    return sonuc


# --------------------------------------------------------------------------- rapor
def _ort(v: list[float]) -> float:
    return float(np.mean(v)) if v else float("nan")


def rapor() -> dict:
    g, b, r, h = _oku("gonderim"), _oku("bellek"), _oku("recete"), _oku("gercek")
    ts = _oku("teshis")
    ts2 = _oku("teshis2")
    hb = _oku("h1b")
    karne: dict[str, Any] = {"tarih": "2026-11-06", "tur": 114, "mini_giga": MINI_GIGA,
                             "receteler": RECETELER, "ortak_fit": ORTAK_FIT}
    karne["parametre"] = {
        t: {"toplam_f96": neural.theoretical_param_count(t, 96),
            "aktif_f96": neural.active_param_count(t, 96)}
        for t in neural.NEURAL_TIERS}
    if r:
        bayes = r.pop("bayes_auc_test", None)
        auc = {k: [s["auc_test"] for s in v] for k, v in r.items()}
        acik = {k: sum(s["govde"]["kod"] == "ACIK" for s in v) for k, v in r.items()}
        ms = {k: [s["yonlendirme"].get("max_share_max", float("nan")) for s in v] for k, v in r.items()}
        karne["bayes_auc_test"] = bayes
        a0, a1, a2 = (_ort(auc[k]) for k in RECETELER)
        h1 = bool(acik["R1_hybrid"] == len(TOHUMLAR) and a1 - a0 >= 0.05 and abs(a1 - a2) <= 0.02)
        h2 = bool(_ort(ms["R1_hybrid"]) <= _ort(ms["R1_hybrid_loss"])
                  and _ort(auc["R1_hybrid_loss"]) - a1 <= 0.01)
        karne["H1_govde"] = {"auc_ort": {k: _ort(v) for k, v in auc.items()}, "acik_sayisi": acik,
                             "gecti": h1}
        karne["H2_yonlendirme"] = {"max_share_ort": {k: _ort(v) for k, v in ms.items()},
                                   "gecti": h2}
        if hb:
            c = [s["auc_test"] for s in hb.get("R1c_hybrid_cosine", [])]
            c_acik = sum(s["govde"]["kod"] == "ACIK" for s in hb.get("R1c_hybrid_cosine", []))
            ac = _ort(c)
            karne["H1B_hibrit_kosinus"] = {
                "auc": c, "auc_ort": ac, "acik_sayisi": c_acik, "R0_ort": a0, "R2_ort": a2,
                "gecti": bool(c_acik == len(H1B_TOHUMLAR) and ac - a0 >= 0.05
                              and abs(ac - a2) <= 0.02)}
    if h:
        res = {}
        for ad in ("R0_adafactor_lr1e-3", "R1_hybrid"):
            aucs = [s["auc"] for s in h.get(ad, [])]
            alt = (_ort(aucs) - 1.645 * float(np.std(aucs, ddof=1)) / math.sqrt(len(aucs))
                   if len(aucs) > 1 else float("nan"))
            res[ad] = {"fold_auc": aucs, "auc_ort": _ort(aucs), "alt_sinir_tek_yon": alt,
                       "acik": sum(s["govde_test"]["kod"] == "ACIK" for s in h.get(ad, [])),
                       "p_std_test": [s["govde_test"]["p_std"] for s in h.get(ad, [])],
                       "hukum": "BECERI_VAR" if alt > 0.5 else "BECERI_YOK"}
        karne["H3_gercek"] = {**res, "veri": h.get("veri")}
    c4 = [x for x in (_oku(f"h1c_{t}") for t in H1C_TOHUMLAR) if x]
    if c4 and r:
        a4 = _ort([x["auc_test"] for x in c4])
        acik4 = sum(x["govde"]["kod"] == "ACIK" for x in c4)
        karne["H1C_factored"] = {
            "auc": [x["auc_test"] for x in c4], "auc_ort": a4, "acik_sayisi": acik4,
            "brier": [x.get("brier_test") for x in c4], "R0_ort": a0, "R2_ort": a2,
            "tamam": len(c4) == len(H1C_TOHUMLAR),
            "gecti": bool(len(c4) == len(H1C_TOHUMLAR) and acik4 == len(H1C_TOHUMLAR)
                          and a4 - a0 >= 0.05 and abs(a4 - a2) <= 0.02)}
    c5 = [x for x in (_oku(f"h1d_{t}") for t in H1D_TOHUMLAR) if x]
    if c5 and r:
        a5 = _ort([x["auc_test"] for x in c5])
        acik5 = sum(x["govde"]["kod"] == "ACIK" for x in c5)
        karne["H1D_factored_momentum"] = {
            "auc": [x["auc_test"] for x in c5], "auc_ort": a5, "acik_sayisi": acik5,
            "brier": [x.get("brier_test") for x in c5], "R0_ort": a0, "R2_ort": a2,
            "tamam": len(c5) == len(H1D_TOHUMLAR), "coklu_deneme_sirasi": 4,
            "gecti": bool(len(c5) == len(H1D_TOHUMLAR) and acik5 == len(H1D_TOHUMLAR)
                          and a5 - a0 >= 0.05 and abs(a5 - a2) <= 0.02)}
    g4 = [x for x in (_oku(f"gercek_c_{fi}") for fi in range(3)) if x]
    if g4:
        aucs = [x["auc"] for x in g4]
        alt = (_ort(aucs) - 1.645 * float(np.std(aucs, ddof=1)) / math.sqrt(len(aucs))
               if len(aucs) > 1 else float("nan"))
        karne["H3C_gercek_factored"] = {
            "fold_auc": aucs, "auc_ort": _ort(aucs), "alt_sinir_tek_yon": alt,
            "govde": [(x["govde_test"]["kod"], x["govde_test"].get("neden")) for x in g4],
            "brier": [x["brier"] for x in g4], "taban_brier": [x["taban_brier"] for x in g4],
            "hukum": "BECERI_VAR" if alt > 0.5 else "BECERI_YOK"}
    if ts:
        karne["TESHIS_SONRADAN_kapisiz"] = ts
    if ts2:
        karne["TESHIS2_SONRADAN_kapisiz"] = ts2
    if g:
        karne["H4_gonderim"] = g
    h6 = {k: _oku(f"olcek_{k}") for k in H6_RECETELER}
    A, B = h6["A_canli_kart"], h6["B_factored_momentum"]
    if A is not None and B is not None:
        karne["H6_gercek_olcek_282m"] = {
            **h6,
            "mekanizma_gecti": bool(A["govde_test"]["kod"] == "KAPALI"
                                    and A["govde_test"].get("neden") == "GAMMA_DONUK"
                                    and (B["govde_test"].get("layerscale") or {}).get(
                                        "medyan_baslangic_orani", 0) > 2.0)}
    gg = _oku("gonderim_gpu")
    if gg:
        karne["H4_gonderim_gpu"] = gg
    if b:
        nk = b["noktalama"]
        karne["H5_bellek"] = {**b, "noktalama_gecti": bool(nk["azalma"] >= 0.5
                                                            and nk["gradyan_fark_max"] <= 1e-6)}
    KARNE.write_text(json.dumps(karne, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in karne.items() if k.startswith("H")}, ensure_ascii=False,
                     indent=1)[:6000])
    return karne


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--asama", required=True,
                    choices=["gonderim", "bellek", "recete", "teshis", "teshis2", "h1b",
                             "h1c", "h1d", "gercek", "gercek_c", "gonderim_gpu", "olcek",
                             "rapor"])
    ap.add_argument("--tohum", type=int, default=None, help="h1c: yalnız bu tohum (paralel koşu)")
    ap.add_argument("--fold", type=int, default=None, help="gercek_c: yalnız bu fold")
    ap.add_argument("--is-parcacigi", type=int, default=4,
                    help="h1c/h1d/gercek_c: süreç başına torch iş parçacığı (paralel koşu)")
    a = ap.parse_args(argv)
    global IS_PARCACIGI
    IS_PARCACIGI = max(1, int(a.is_parcacigi))
    if not neural.TORCH_AVAILABLE:
        print("torch yok")
        return 1
    if a.asama == "h1c":
        h1c(a.tohum)
    elif a.asama == "h1d":
        h1d(a.tohum)
    elif a.asama == "olcek":
        olcek()
    elif a.asama == "gercek_c":
        gercek_c(a.fold)
    else:
        {"gonderim": gonderim, "gonderim_gpu": gonderim_gpu, "bellek": bellek, "recete": recete, "teshis": teshis,
         "teshis2": teshis2, "h1b": h1b, "gercek": gercek, "rapor": rapor}[a.asama]()
    return 0


if __name__ == "__main__":
    ensure_utf8_stdout()   # cp1254 konsolda Türkçe/özel karakter çökmesin
    raise SystemExit(main())
