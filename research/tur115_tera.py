"""Tur-115 — en büyük model TERA (≈27 milyar): gruplu uzmanlar, GPU gönderim, bellek, reçete sınaması.

ÖN-KAYIT (2026-11-06, koşudan ÖNCE yazıldı):

Bağlam: TERA bu makinenin hiçbir belleğine sığmaz (≈109 GB float32 ağırlık). Her ölçüm ya `meta`
aygıtında (sayım/bellek), ya tek bir TERA-şekilli katmanda (gönderim hızı), ya da TERA SINIFININ
küçültülmüş örneğinde (eğitim) yapılır — kod yolu aynı (gruplu uzmanlar, top-8, `_dispatch_grouped`).
Hiçbir sonuç bir KENAR iddiası değildir (ACI DERS #5).

H7 (reçete, `egitim`): Tur-114'ün sentetik görevi (aynı veri, son 2.000 test), küçük TERA
(d=64, 4 blok, 32 gruplu uzman top-8, paylaşımlı 64), GPU, üç reçete × 3 YENİ tohum (51, 52, 53):
R0 adafactor lr=1e-3 (eski 282M reçetesi), R2 AdamW lr=1e-3 (referans), R5 factored_momentum
lr=1e-3 (Tur-114 H1D'den sonra önerilen). KAPI (Tur-114 ile aynı biçim): R5 3/3 ACIK VE
ort.AUC(R5) − ort.AUC(R0) ≥ 0,05 VE |ort.AUC(R5) − ort.AUC(R2)| ≤ 0,02 → `onerilen_recete`
TERA için factored_momentum'u KORUR; aksi → TERA öneriden çıkarılır (boş sözlük) ve rapor yazar.
H8 (gönderim, `gonderim`): GPU'da gruplu gönderim, uzman listesi + sıralı gönderimden (Tur-114)
ölçülen her boyutta HIZLI ve çıktı farkı ≤ 1e-4 (bf16 katmanda ≤ 5e-2, göreli). Kapı yalnız
hız iddiasını belgeler; geçmezse gruplu yerleşim yine varsayılan kalır (bellek/kurulum için) ama
"hızlı" denmez.

Kullanım: python -m research.tur115_tera --asama gonderim|bellek|egitim|rapor
Ara sonuçlar ~/nihai_hist/tur115/, karne data/tur115_tera_karne.json.
"""
from __future__ import annotations

import argparse
import json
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
from research import tur114_mega_gelistirme as T114  # noqa: E402

torch = neural.torch
OUT = Path.home() / "nihai_hist" / "tur115"
KARNE = REPO / "data" / "tur115_tera_karne.json"

MINI_TERA: dict[str, Any] = dict(d_model=64, n_blocks=4, n_heads=4, expert_ffn=32,
                                 n_routed=32, top_k=8, shared_ffn=64, fusion_hidden=128)
RECETELER: dict[str, dict[str, Any]] = {
    "R0_adafactor_lr1e-3": {"optimizer_name": "adafactor", "lr": 1e-3},
    "R2_adamw": {"optimizer_name": "adamw", "lr": 1e-3},
    "R5_factored_momentum": {"optimizer_name": "factored_momentum", "lr": 1e-3},
}
ORTAK_FIT: dict[str, Any] = dict(max_epochs=20, patience=6, batch_size=256, weight_decay=1e-4)
TOHUMLAR = (51, 52, 53)


def _yaz(ad: str, obj: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{ad}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def _oku(ad: str) -> Any:
    p = OUT / f"{ad}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _mini_yamasi(ek: dict[str, Any] | None = None) -> None:
    orj = getattr(neural, "_tur115_orj_build", None) or neural._build_torch_model
    neural._tur115_orj_build = orj   # type: ignore[attr-defined]
    over = {**MINI_TERA, **(ek or {})}

    def sarili(tier, names, seed, extra_heads=None, **ov):
        if tier == "quant_transformer_tera":
            ov = {**over, **ov}
        return orj(tier, names, seed, extra_heads, **ov)

    neural._build_torch_model = sarili  # type: ignore[assignment]


# --------------------------------------------------------------------------- H8 gönderim
def _zaman(f, tekrar: int) -> float:
    for _ in range(3):
        f()
    ts = []
    for _ in range(tekrar):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        f()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return 1000 * float(np.median(ts))


def gonderim(tekrar: int = 15) -> dict:
    if not torch.cuda.is_available():
        return {"hata": "CUDA yok"}
    dev = torch.device("cuda")
    res: list[dict] = []
    for ad, d, e, k, h, dt in (("GIGA_katmani", 1024, 128, 4, 512, torch.float32),
                               ("TERA_katmani_bf16", 2048, 256, 8, 512, torch.bfloat16)):
        torch.manual_seed(0)
        lst = torch.nn.ModuleList([neural._SwiGLU(d, h, 0.0) for _ in range(e)]).to(dev, dt).eval()
        grp = neural._GroupedSwiGLU(e, d, h, 0.0).to(dev, dt).eval()
        grp.from_experts(lst)
        for n_tok in (100, 3200, 12800):
            x = torch.randn(n_tok, d, device=dev, dtype=dt)
            with torch.no_grad():
                probs = torch.softmax(torch.randn(n_tok, e, device=dev), dim=-1)
                tp, ti = torch.topk(probs, k, dim=-1)
                tp = (tp / tp.sum(-1, keepdim=True)).to(dt)
                a = neural._dispatch_sorted(x, ti, tp, lst, torch.zeros_like(x))
                b = neural._dispatch_grouped(x, ti, tp, grp, torch.zeros_like(x))
                olcek = float(a.float().abs().max().clamp_min(1e-12))
                fark = float((a.float() - b.float()).abs().max()) / olcek
                t_l = _zaman(lambda x=x, ti=ti, tp=tp, m=lst: neural._dispatch_sorted(
                    x, ti, tp, m, torch.zeros_like(x)), tekrar)
                t_g = _zaman(lambda x=x, ti=ti, tp=tp, m=grp: neural._dispatch_grouped(
                    x, ti, tp, m, torch.zeros_like(x)), tekrar)
            r = {"katman": ad, "token": n_tok, "dtype": str(dt), "goreli_fark": fark,
                 "liste_ms": t_l, "gruplu_ms": t_g, "hizlanma": t_l / max(t_g, 1e-9)}
            print(r, flush=True)
            res.append(r)
        del lst, grp
        torch.cuda.empty_cache()
    ozet = {"satirlar": res, "aygit": torch.cuda.get_device_name(0),
            "hep_hizli": all(r["gruplu_ms"] < r["liste_ms"] for r in res),
            "fark_tamam": all(r["goreli_fark"] <= (5e-2 if "bf16" in r["katman"] else 1e-4)
                              for r in res)}
    ozet["gecti"] = bool(ozet["hep_hizli"] and ozet["fark_tamam"])
    _yaz("gonderim", ozet)
    return ozet


# --------------------------------------------------------------------------- bellek
def bellek() -> dict:
    torch.set_num_threads(4)
    res = {}
    for t in ("quant_transformer_giga", "quant_transformer_tera"):
        t0 = time.perf_counter()
        r = T114._basamak_durum(t)
        r["sn"] = round(time.perf_counter() - t0, 1)
        r["toplam_f96"] = neural.theoretical_param_count(t, 96)
        r["aktif_f96"] = neural.active_param_count(t, 96)
        names = [f"f{i}" for i in range(25)]
        with torch.device("meta"):
            m = neural._tier_class(t)(names)
        r["modul_sayisi"] = sum(1 for _ in m.modules())
        r["state_dict_anahtar"] = len(m.state_dict())
        print(r, flush=True)
        res[t] = r
    _yaz("bellek", res)
    return res


# --------------------------------------------------------------------------- H7 eğitim
def egitim() -> dict:
    if not torch.cuda.is_available():
        return {"hata": "CUDA yok"}
    X, y, names, p_true = T114.sentetik()
    n_tr = 6000
    sonuc: dict[str, Any] = _oku("egitim_ara") or {}
    sonuc["bayes_auc_test"] = T114._auc(y[n_tr:], p_true[n_tr:])
    _mini_yamasi()
    for ad, rec in RECETELER.items():
        for tohum in TOHUMLAR:
            if any(s["tohum"] == tohum for s in sonuc.get(ad, [])):
                continue
            nc = neural.NeuralCapacity("quant_transformer_tera", names, seed=tohum)
            t0 = time.perf_counter()
            nc.fit(X[:n_tr], y[:n_tr], device="cuda", **ORTAK_FIT, **rec)
            sn = time.perf_counter() - t0
            p = nc.predict_proba(X[n_tr:])
            m = nc.meta()
            s = {"tohum": tohum, "auc_test": T114._auc(y[n_tr:], p),
                 "brier_test": neural.evaluation_metrics(y[n_tr:], p)["brier"],
                 "govde": m["govde"], "epok": m["n_epochs_trained"], "sn": round(sn, 1),
                 "param": m["param_count"]}
            print(ad, tohum, round(s["auc_test"], 4), s["govde"]["kod"], s["govde"].get("neden"),
                  f"p_std={s['govde']['p_std']:.2e}", round(s["brier_test"], 4), s["epok"], s["sn"],
                  flush=True)
            sonuc.setdefault(ad, []).append(s)
            _yaz("egitim_ara", sonuc)
    _yaz("egitim", sonuc)
    return sonuc


def _ort(v: list[float]) -> float:
    return float(np.mean(v)) if v else float("nan")


def rapor() -> dict:
    karne: dict[str, Any] = {"tarih": "2026-11-06", "tur": 115, "mini_tera": MINI_TERA,
                             "receteler": RECETELER, "ortak_fit": ORTAK_FIT}
    karne["parametre"] = {t: {"toplam_f96": neural.theoretical_param_count(t, 96),
                              "aktif_f96": neural.active_param_count(t, 96)}
                          for t in ("quant_transformer_mega", "quant_transformer_giga",
                                    "quant_transformer_tera")}
    e = _oku("egitim")
    if e:
        auc = {k: [s["auc_test"] for s in e.get(k, [])] for k in RECETELER}
        acik = {k: sum(s["govde"]["kod"] == "ACIK" for s in e.get(k, [])) for k in RECETELER}
        a0, a2, a5 = (_ort(auc[k]) for k in RECETELER)
        karne["H7_egitim"] = {
            "bayes_auc_test": e.get("bayes_auc_test"), "auc": auc, "auc_ort":
            {k: _ort(v) for k, v in auc.items()}, "acik_sayisi": acik,
            "brier_ort": {k: _ort([s["brier_test"] for s in e.get(k, [])]) for k in RECETELER},
            "sn_ort": {k: _ort([s["sn"] for s in e.get(k, [])]) for k in RECETELER},
            "gecti": bool(acik["R5_factored_momentum"] == len(TOHUMLAR) and a5 - a0 >= 0.05
                          and abs(a5 - a2) <= 0.02)}
    for ad in ("gonderim", "bellek"):
        v = _oku(ad)
        if v:
            karne[ad] = v
    KARNE.write_text(json.dumps(karne, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in karne.items() if k.startswith("H7")}, ensure_ascii=False,
                     indent=1))
    return karne


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--asama", required=True, choices=["gonderim", "bellek", "egitim", "rapor"])
    a = ap.parse_args(argv)
    if not neural.TORCH_AVAILABLE:
        print("torch yok")
        return 1
    {"gonderim": gonderim, "bellek": bellek, "egitim": egitim, "rapor": rapor}[a.asama]()
    return 0


if __name__ == "__main__":
    ensure_utf8_stdout()   # cp1254 konsolda Türkçe/özel karakter çökmesin
    raise SystemExit(main())
