"""Tur-116 — 2B'lik MEGA'nın KENDİSİ (tam boyut, ≈2,01 milyar parametre) eski ↔ yeni reçeteyle eğitilir.

Neden: Tur-114/115'in reçete kanıtı küçültülmüş modellerdeydi. Burada `quant_transformer_mega` TAM
boyutta (d=768, 16 blok, 80 uzman top-2) kurulur ve Tur-114'ün yerleştirilmiş-sinyalli sentetik
görevinde (Bayes AUC 0,839) eğitilir. Bu makinede GPU'ya sığmaz (bf16 ağırlık + momentum > 8 GB);
CPU'da float32 ağırlık (8,05 GB) + "geri yayılım içinde optimizatör" ile koşar: her parametre
gradyanı biriktiği anda (post-accumulate-grad kancası) güncellenir ve gradyanı silinir → 2 milyarlık
gradyan tamponu HİÇ tutulmaz. Blok aktivasyonları gradyan noktalamayla (Tur-114) yeniden hesaplanır.

YÖNTEM FARKI (dürüstlük): parametre başına adım, küresel gradyan-norm kırpmasını imkânsız kılar
(tüm gradyanlar aynı anda yoktur) → bu koşuda kırpma YOK, iki reçetede de aynı koşul. B'nin bf16
momentumu VRAM'de tutulur (`momentum_device`; matematik aynı, yalnız yerleşim) — CPU RAM'i yetmez.

ÖN-KAYIT — H9 (2026-11-06, koşudan ÖNCE yazıldı):
  Tam MEGA, aynı tohum (42), aynı veri sırası, 2 epok, toplu iş 64, lr 1e-3, sabit lr:
    A = eski canlı reçete (düz Adafactor, lr=1e-3),
    B = önerilen reçete (`factored_momentum`: faktörlü 2. moment + mutlak adım + bf16 momentum;
        1-B tensörler AdamW, çürümesiz).
  KAPI: B'nin test AUC'si − A'nınki ≥ 0,05 VE B gövde ACIK VE A gövde KAPALI (GAMMA_DONUK)
  → "önerilen reçete 2B modelin KENDİSİNDE tahmin kalitesini artırıyor" hükmü yazılır; aksi → yazılmaz.
  Ek (kapısız): Brier, p std, γ oranı, adım süresi, tepe bellek. Gerçek veride beceri iddiası YOK
  (Tur-107/114 H3/H6: veride öğrenilecek sinyal yok) — bu ölçüm modelin ÖĞRENEBİLDİĞİNİ ölçer.

İKİNCİ ÖN-KAYIT — H9b (2026-11-06 ~22:30; B'nin 1. epoğu görüldükten SONRA — AUC 0,490, γ açık, çıktı sabit —
ama B'nin SONUCU ve C'nin hiçbir koşusu görülmeden yazıldı):
  Gözlem: mutlak adım her elemana aynı büyüklükte uygulanır; d=768'de ağırlık ölçeği (~1/√768) küçük
  modeldekinin (~1/√64) ~3,5'te biri → aynı lr göreli olarak çok daha büyük adım demektir ve bu kurulumda
  gradyan kırpması da yok. μP (Yang ve ark. 2022) Adam-benzeri optimizatörde gizli katman lr'sini
  genişlikle ters orantılı ölçekler: 1e-3 × 64/768 ≈ 8e-5 → C = factored_momentum, lr=1e-4 (TEK fark).
  KAPI (H9 ile aynı biçim, A aynı koşu): AUC(C) − AUC(A) ≥ 0,05 VE C ACIK → "önerilen reçete, lr
  genişliğe göre ölçeklenince 2B modelin KENDİSİNDE tahmin kalitesini artırıyor" yazılır; aksi → yazılmaz.

Kullanım: python -m research.tur116_mega_tam --asama olc|egit --recete A|B|C [--epok 2]
Sonuçlar ~/nihai_hist/tur116/, karne data/tur116_mega_tam_karne.json (`--asama rapor`).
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
OUT = Path.home() / "nihai_hist" / "tur116"
KARNE = REPO / "data" / "tur116_mega_tam_karne.json"
TIER = "quant_transformer_mega"
RECETELER = {"A": "adafactor", "B": "factored_momentum", "C": "factored_momentum"}
LR = 1e-3
# H9b (ikinci ön-kayıt): C = B ile aynı reçete, lr genişliğe göre ölçekli (μP: 1e-3 × 64/768 ≈ 8e-5 → 1e-4).
RECETE_LR = {"A": 1e-3, "B": 1e-3, "C": 1e-4}
BS = 64
TOHUM = 42
# B'nin bf16 momentumu (≈4 GB) boş VRAM'de; CPU RAM'i (≈15 GB boş) ağırlıklara kalır.
MOMENTUM_AYGIT = "cuda" if (torch is not None and torch.cuda.is_available()) else None


def _yaz(ad: str, obj: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{ad}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def _oku(ad: str) -> Any:
    p = OUT / f"{ad}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _rss_gb() -> float:
    """Süreç çalışma kümesi (Windows psapi; psutil kurulu değil)."""
    try:
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return round(pmc.WorkingSetSize / 1e9, 2)
    except Exception:   # noqa: BLE001
        return float("nan")


def _bos_gb() -> float:
    """Sistemde kullanılabilir fiziksel bellek (GlobalMemoryStatusEx)."""
    try:
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        ms = _MS()
        ms.dwLength = ctypes.sizeof(_MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return round(ms.ullAvailPhys / 1e9, 2)
    except Exception:   # noqa: BLE001
        return float("nan")


def geri_yayilimda_optimizator(model: Any, ad: str, lr: float = LR) -> dict[int, Any]:
    """Her parametreye kendi optimizatörünü bağlar; gradyan biriktiği anda adım + gradyanı sil."""
    opts: dict[int, Any] = {}
    for p in model.parameters():
        o: Any
        if ad == "adafactor":
            o = torch.optim.Adafactor([p], lr=lr, weight_decay=0.0)
        elif ad == "factored_momentum":
            o = (neural._FactoredAbs([p], lr=lr, weight_decay=0.0, beta1=neural._FACTORED_BETA1,
                                     momentum_device=MOMENTUM_AYGIT)
                 if p.ndim >= 2 else torch.optim.AdamW([p], lr=lr, weight_decay=0.0))
        else:
            raise ValueError(ad)
        opts[id(p)] = o

        def kanca(param, o=o):
            o.step()
            param.grad = None

        p.register_post_accumulate_grad_hook(kanca)
    return opts


def _veri() -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, int]:
    X, y, names, p_true = T114.sentetik()
    n_tr = 6000
    mu, sd = X[:n_tr].mean(0), X[:n_tr].std(0)
    return (X - mu) / sd, y, names, p_true, n_tr


def _degerlendir(model: Any, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    model.eval()
    ps = []
    with torch.no_grad():
        for s in range(0, len(X), 256):
            out = model(torch.tensor(X[s:s + 256], dtype=torch.float32))
            ps.append(torch.softmax(out["direction"], -1)[:, 1].numpy())
    p = np.concatenate(ps).astype(float)
    ls = neural._layerscale_stats(model) or {}
    met = neural.evaluation_metrics(y, p)
    return {"auc": met["auc"], "brier": met["brier"], "p_std": float(np.std(p)),
            "kod": "KAPALI" if float(np.std(p)) < neural._BODY_PSTD_MIN else "ACIK",
            "gamma_oran": ls.get("medyan_baslangic_orani")}


def olc(recete: str, adim: int = 3) -> dict:
    torch.set_num_threads(8)
    X, y, names, _, n_tr = _veri()
    t0 = time.perf_counter()
    model = neural._build_torch_model(TIER, names, TOHUM)
    kur = time.perf_counter() - t0
    n_param = sum(p.numel() for p in model.parameters())
    model.grad_checkpoint = True
    geri_yayilimda_optimizator(model, RECETELER[recete])
    model.train()
    ts = []
    for i in range(adim):
        xb = torch.tensor(X[i * BS:(i + 1) * BS], dtype=torch.float32)
        yb = torch.tensor(y[i * BS:(i + 1) * BS], dtype=torch.long)
        t1 = time.perf_counter()
        loss = neural._compute_loss(model(xb), yb, {})
        loss.backward()
        ts.append(time.perf_counter() - t1)
        print("adım", i, round(ts[-1], 1), "sn", "rss", _rss_gb(), "boş", _bos_gb(), flush=True)
    r = {"recete": recete, "param": n_param, "kurulum_sn": round(kur, 1), "adim_sn": ts,
         "rss_gb": _rss_gb()}
    _yaz(f"olc_{recete}", r)
    print(r, flush=True)
    return r


def egit(recete: str, epok: int) -> dict:
    torch.set_num_threads(8)
    X, y, names, p_true, n_tr = _veri()
    model = neural._build_torch_model(TIER, names, TOHUM)
    n_param = sum(p.numel() for p in model.parameters())
    model.grad_checkpoint = True
    geri_yayilimda_optimizator(model, RECETELER[recete], RECETE_LR[recete])
    gen = torch.Generator().manual_seed(TOHUM)
    gecmis = []
    t_bas = time.perf_counter()
    bas = _degerlendir(model, X[n_tr:], y[n_tr:])
    print("başlangıç", bas, flush=True)
    for e in range(epok):
        model.train()
        perm = torch.randperm(n_tr, generator=gen).numpy()
        t_e = time.perf_counter()
        kayip = []
        for s in range(0, n_tr, BS):
            idx = perm[s:s + BS]
            xb = torch.tensor(X[idx], dtype=torch.float32)
            yb = torch.tensor(y[idx], dtype=torch.long)
            loss = neural._compute_loss(model(xb), yb, {})
            loss.backward()
            kayip.append(float(loss.detach()))
            if (s // BS) % 10 == 0:
                print(f"  epok {e + 1} adım {s // BS}/{n_tr // BS} kayıp {np.mean(kayip[-10:]):.4f} "
                      f"rss {_rss_gb()} boş {_bos_gb()}", flush=True)
        d = _degerlendir(model, X[n_tr:], y[n_tr:])
        d.update({"epok": e + 1, "egitim_kayip": float(np.mean(kayip)),
                  "epok_sn": round(time.perf_counter() - t_e, 1)})
        print("EPOK", recete, d, flush=True)
        gecmis.append(d)
        _yaz(f"egit_{recete}_ara", {"gecmis": gecmis})
    r = {"recete": recete, "optimizer": RECETELER[recete], "lr": RECETE_LR[recete], "param": n_param,
         "baslangic": bas,
         "gecmis": gecmis, "son": gecmis[-1] if gecmis else None,
         "toplam_sn": round(time.perf_counter() - t_bas, 1), "rss_son_gb": _rss_gb(),
         "bayes_auc_test": T114._auc(y[n_tr:], p_true[n_tr:])}
    _yaz(f"egit_{recete}", r)
    return r


# --------------------------------------------------------------------------- H10 (GPU, uzun bütçe)
H10_EPOK = 10
H10_RECETE: dict[str, dict[str, Any]] = {
    "A2": {"ad": "eski (göreli adım, momentumsuz)", "lr": 1e-3, "relative_step": True, "beta1": None,
           "warmup_adim": 0},
    "C2": {"ad": "factored_momentum (mutlak adım, β1=0,9)", "lr": 3e-4, "relative_step": False,
           "beta1": 0.9, "warmup_adim": 94},
}


def _gpu_mega(names: list[str]) -> Any:
    """Tam MEGA doğrudan GPU'da bf16; yalnız 1-B tensörler (γ, norm, sapma, sıcaklık) float32."""
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            model = neural._build_torch_model(TIER, names, TOHUM)
    finally:
        torch.set_default_dtype(torch.float32)
    for p in model.parameters():
        if p.ndim < 2:
            p.data = p.data.float()
    model.grad_checkpoint = True
    return model


def _degerlendir_gpu(model: Any, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    model.eval()
    ps = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(X), 256):
            out = model(torch.tensor(X[s:s + 256], dtype=torch.float32, device="cuda"))
            ps.append(torch.softmax(out["direction"].float(), -1)[:, 1].cpu().numpy())
    p = np.concatenate(ps).astype(float)
    ls = neural._layerscale_stats(model) or {}
    met = neural.evaluation_metrics(y, p)
    return {"auc": met["auc"], "brier": met["brier"], "p_std": float(np.std(p)),
            "kod": "KAPALI" if float(np.std(p)) < neural._BODY_PSTD_MIN else "ACIK",
            "gamma_oran": ls.get("medyan_baslangic_orani")}


def egit_gpu(recete: str, epok: int = H10_EPOK) -> dict:
    """ÜÇÜNCÜ ÖN-KAYIT — H10 (2026-11-07 ~01:00; H9/H9b sonuçlarından SONRA, H10 koşularından ÖNCE).

    H9/H9b'nin ayrıştıramadığı soru: tam 2B MEGA'da yeni reçetenin başarısızlığı BÜTÇE mi? CPU'da
    yalnız 2 epok mümkündü (≈1 sa/reçete). GPU'da bf16 ağırlıkla (4,03 GB; olasılıksal yuvarlama,
    `_olasiliksal_bf16`) adım 2,6–4,1 sn → 10 epok mümkün. İki reçete AYNI kod yolunda (`_FactoredAbs`),
    aynı aygıt/hassasiyet/veri sırası/bütçe:
      A2 = eski canlı reçete — göreli adım (torch Adafactor ile testte eşdeğer), lr 1e-3, momentumsuz;
      C2 = factored_momentum — mutlak adım, β1=0,9 (momentum CPU'da), lr 3e-4 (H9: 1e-3 kararsız,
           H9b: 1e-4 kararlı ama yavaş → geometrik orta), ilk epok (94 adım) doğrusal ısınma.
    10 epok, toplu iş 64, tohum 42, gradyan noktalama, geri yayılım içinde optimizatör (kırpma yok).
    KAPI: AUC(C2) − AUC(A2) ≥ 0,05 VE C2 ACIK VE A2 KAPALI (γ donuk) → "önerilen reçete 2B modelin
    KENDİSİNDE tahmin kalitesini artırıyor" yazılır; aksi → yazılmaz ve öneri belgesi düzeltilir."""
    if not torch.cuda.is_available():
        return {"hata": "CUDA yok"}
    cfg = H10_RECETE[recete]
    X, y, names, p_true, n_tr = _veri()
    model = _gpu_mega(names)
    n_param = sum(p.numel() for p in model.parameters())
    sayac = {"adim": 0}
    for p in model.parameters():
        o: Any
        if p.ndim >= 2 or cfg["relative_step"]:
            o = neural._FactoredAbs([p], lr=cfg["lr"], weight_decay=0.0, beta1=cfg["beta1"],
                                    momentum_device=("cpu" if cfg["beta1"] else None),
                                    relative_step=cfg["relative_step"], seed=TOHUM)
        else:
            o = torch.optim.AdamW([p], lr=cfg["lr"], weight_decay=0.0)

        def kanca(param, o=o):
            w = cfg["warmup_adim"]
            if w:
                o.param_groups[0]["lr"] = cfg["lr"] * min(1.0, (sayac["adim"] + 1) / w)
            o.step()
            param.grad = None

        p.register_post_accumulate_grad_hook(kanca)
    gen = torch.Generator().manual_seed(TOHUM)
    gecmis = []
    t_bas = time.perf_counter()
    bas = _degerlendir_gpu(model, X[n_tr:], y[n_tr:])
    print("başlangıç", recete, bas, flush=True)
    for e in range(epok):
        model.train()
        perm = torch.randperm(n_tr, generator=gen).numpy()
        t_e = time.perf_counter()
        kayip = []
        for s in range(0, n_tr, BS):
            idx = perm[s:s + BS]
            xb = torch.tensor(X[idx], dtype=torch.float32, device="cuda")
            yb = torch.tensor(y[idx], dtype=torch.long, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb)
            loss = neural._compute_loss({k: v.float() for k, v in out.items()}, yb, {})
            loss.backward()
            sayac["adim"] += 1
            kayip.append(float(loss.detach()))
        d = _degerlendir_gpu(model, X[n_tr:], y[n_tr:])
        d.update({"epok": e + 1, "egitim_kayip": float(np.mean(kayip)),
                  "epok_sn": round(time.perf_counter() - t_e, 1),
                  "vram_tepe_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
        print("EPOK", recete, d, flush=True)
        gecmis.append(d)
        _yaz(f"gpu_{recete}_ara", {"gecmis": gecmis})
    r = {"recete": recete, "cfg": cfg, "param": n_param, "baslangic": bas, "gecmis": gecmis,
         "son": gecmis[-1] if gecmis else None, "toplam_sn": round(time.perf_counter() - t_bas, 1),
         "bayes_auc_test": T114._auc(y[n_tr:], p_true[n_tr:])}
    _yaz(f"gpu_{recete}", r)
    return r


def rapor() -> dict:
    a, b = _oku("egit_A"), _oku("egit_B")
    karne: dict[str, Any] = {"tarih": "2026-11-06", "tur": 116, "tier": TIER, "lr": LR, "bs": BS,
                             "A": a, "B": b, "olc": {k: _oku(f"olc_{k}") for k in RECETELER}}
    if a and b:
        sa, sb = a["son"], b["son"]
        karne["H9"] = {"auc_A": sa["auc"], "auc_B": sb["auc"], "fark": sb["auc"] - sa["auc"],
                       "kod_A": sa["kod"], "kod_B": sb["kod"], "gamma_A": sa["gamma_oran"],
                       "gamma_B": sb["gamma_oran"], "brier_A": sa["brier"], "brier_B": sb["brier"],
                       "gecti": bool(sb["auc"] - sa["auc"] >= 0.05 and sb["kod"] == "ACIK"
                                     and sa["kod"] == "KAPALI"
                                     and (sa["gamma_oran"] or 99) < neural._BODY_GAMMA_DONUK_ORAN)}
    g2 = {k: _oku(f"gpu_{k}") for k in H10_RECETE}
    karne["H10_gpu"] = g2
    a2, c2 = g2["A2"], g2["C2"]
    if a2 and c2:
        s2a, s2c = a2["son"], c2["son"]
        karne["H10"] = {"auc_A2": s2a["auc"], "auc_C2": s2c["auc"], "fark": s2c["auc"] - s2a["auc"],
                        "kod_A2": s2a["kod"], "kod_C2": s2c["kod"], "gamma_A2": s2a["gamma_oran"],
                        "gamma_C2": s2c["gamma_oran"], "brier_A2": s2a["brier"], "brier_C2": s2c["brier"],
                        "gecti": bool(s2c["auc"] - s2a["auc"] >= 0.05 and s2c["kod"] == "ACIK"
                                      and s2a["kod"] == "KAPALI"
                                      and (s2a["gamma_oran"] or 99) < neural._BODY_GAMMA_DONUK_ORAN)}
    cc = _oku("egit_C")
    karne["C"] = cc
    if a and cc:
        sa, sc = a["son"], cc["son"]
        karne["H9b"] = {"auc_A": sa["auc"], "auc_C": sc["auc"], "fark": sc["auc"] - sa["auc"],
                        "kod_C": sc["kod"], "gamma_C": sc["gamma_oran"], "brier_C": sc["brier"],
                        "gecti": bool(sc["auc"] - sa["auc"] >= 0.05 and sc["kod"] == "ACIK")}
    KARNE.write_text(json.dumps(karne, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: karne.get(k) for k in ("H9", "H9b", "H10")}, ensure_ascii=False, indent=1))
    return karne


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--asama", required=True, choices=["olc", "egit", "egit_gpu", "rapor"])
    ap.add_argument("--recete", choices=list(RECETELER) + list(H10_RECETE), default="A")
    ap.add_argument("--epok", type=int, default=2)
    a = ap.parse_args(argv)
    if not neural.TORCH_AVAILABLE:
        print("torch yok")
        return 1
    if a.asama == "olc":
        olc(a.recete)
    elif a.asama == "egit":
        egit(a.recete, a.epok)
    elif a.asama == "egit_gpu":
        egit_gpu(a.recete, a.epok)
    else:
        rapor()
    return 0


if __name__ == "__main__":
    ensure_utf8_stdout()   # cp1254 konsolda Türkçe/özel karakter çökmesin
    raise SystemExit(main())
