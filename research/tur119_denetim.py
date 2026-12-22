"""Tur-119 — 27B'lik (tohumlu TERA) modelin denetimi: bulunan kusurların ÖLÇÜMLERİ (düzeltmeler `nihai/ai/neural.py`,
`research/tur117_colab.py`, `research/tur118_kalibre.py` içinde; kilit `tests/test_tur119_27b_denetim.py`).

Kullanıcı isteği (2026-11-10): "27B'lik AI'a bakıp analiz et; eksik, hata, mantıksızlık ve yetersizlikleri bul, düzelt."
Model 27B'de kalır. Buradaki hiçbir ölçüm bir KENAR iddiası değildir (ACI DERS #5) ve hiçbiri tam 27B koşusu DEĞİLDİR:
yerelde tam 27B kurulamaz (163 GB durum; d=2048 tohumlu koşu 8 GB kartta makineyi kilitledi). Ölçümler üç düzeydedir:
  · `gonderim` — mekanizma: gönderimin eski dengesiz yolunun geri geçiş maliyeti (CPU, uzman sayısı gerçek, tensör küçük);
  · `token`    — TAM TERA genişliğinde (d=2048) girdi hattı: tokenizer + 0. bloğun dikkati + yönlendiricisi (uzman
                 matrisleri kurulmaz → birkaç yüz MB);
  · `kopya`    — TANI KOPYASI: tohumlu TERA sınıfı, gerçek yönlendirme boyutları (256 uzman, top-8), dar gövde (d=384).

ÖN-KAYIT — kopya deneyi (2026-11-10 08:56; A/B/C/D kollarının hiçbir TAM koşusu görülmeden yazıldı; görülen ön bilgi yalnız
6 adımlık iki süre denemesiydi: A-42'nin başlangıç değerlendirmesi, C-42'nin başlangıcı ve 6. adım sonu):
  Kurulum: tohumlu TERA sınıfı, d=384, 8 blok, 4 baş, 256 uzman top-8, uzman genişliği 32, paylaşımlı 768, rank 4, eşik
  131.072 (dikkat/uzman/paylaşımlı matrisler tohumdan + LoRA; yönlendirici tam eğitilir — tam TERA'daki ayrımın aynısı).
  Veri T11'in kümesi (`oynaklik_10k.npz`: 8.000 eğitim / 2.000 test), 1 epok = 125 adım, bs 64, γ başlangıcı 0,1, gizli
  matris lr 1e-3·64/384, lr_vektor 1e-3, lr_cikis 1e-3, CPU fp32, tohumlar 42/43/44.
  Kollar: A = olduğu gibi (ölçek gömmesi N(0,1); gömme sınıfı lr 3,125e-5 = tam TERA'daki mutlak değer) · B = A + ölçek
  gömmesi 0,02 · C = ölçek gömmesi 0,02 + gömme sınıfı lr 1e-3 · D = ölçek gömmesi N(0,1) + gömme sınıfı lr 1e-3.
  KURAL (defterin varsayılanına girme koşulu): iki düzeltme birlikte (C ↔ A) ortalama test AUC farkı ≥ +0,010 VE 3 tohumun en
  az 2'sinde AUC(C) > AUC(A) → ikisi de deftere girer. Sağlanmazsa yalnız ölçek gömmesi (B ↔ A) aynı kuralla sınanır. İkisi de
  sağlanmazsa bayraklar kodda isteğe bağlı kalır. Ek (kapısız): ham Brier beceri skoru, p std, test-yarı Platt BSS, D kolu.
  SINIR: bu bir 27B ölçümü DEĞİLDİR; tam 27B hükmü yalnız Colab koşusuyla (T12) verilir.
KOPYA SONUCU (koşudan sonra): KURAL GEÇTİ — C ↔ A: AUC 0,7100 → 0,7496 (+0,040; tohum başına +0,029/+0,056/+0,034, 3/3).
  A kolu T11'in imzasını yeniden üretti (AUC 0,710 ↔ T11 fp32 0,718; ham BSS −%0,1 ↔ −%0,4; p std 4,4e-4 ↔ 2,6e-4; Platt
  2. yarı BSS +%12,5 ↔ +%14,0) → kopya, kusurun mekanizması için temsil edici. Ham BSS: A −%0,1 · B +%13,6 · C +%13,9 ·
  D +%12,1 (kalibrasyonSUZ); p std A 4,4e-4 → C 0,217; Platt 2. yarı BSS C +%18,1 (cetvel LR +%18,9). Ölçek gömmesi tek
  başına (B) farkın çoğunu veriyor (+0,036, 3/3); gömme lr'si tek başına (D) da +0,027 (3/3) — model gömmeyi kendisi
  küçültebiliyor; ikisi birlikte B'nin üstüne +0,003 (2/3, ayırt edilemez).

Kullanım: python -m research.tur119_denetim --asama gonderim|token|kopya|rapor [--kol A --tohum 42] [--veri ...]
Ara sonuçlar ~/nihai_hist/tur119/, karne data/tur119_denetim_karne.json.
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
from research import tur117_colab as C  # noqa: E402
from research import tur117_tohumlu as H  # noqa: E402

torch = neural.torch
nn = neural.nn
OUT = Path.home() / "nihai_hist" / "tur119"
KARNE = REPO / "data" / "tur119_denetim_karne.json"
VERI = Path.home() / "nihai_hist" / "tur118" / "oynaklik_10k.npz"

KOPYA: dict[str, Any] = dict(d_model=384, n_blocks=8, n_heads=4, expert_ffn=32, n_routed=256, top_k=8, shared_ffn=768,
                             fusion_hidden=768)
KOPYA_ESIK = 131072
KOPYA_TOHUMLAR = (42, 43, 44)
TERA_GOMME_LR = 3.125e-5                    # tam TERA'da gömme sınıfının T9 reçetesinde aldığı MUTLAK lr
# kol → (ölçek gömmesi std'si | None = N(0,1), gömme sınıfı lr)
KOLLAR: dict[str, tuple[float | None, float]] = {"A": (None, TERA_GOMME_LR), "B": (0.02, TERA_GOMME_LR),
                                                 "C": (0.02, 1e-3), "D": (None, 1e-3)}
KURAL_AUC, KURAL_TOHUM = 0.010, 2

# Tam TERA'da tek gruplu uzman ağırlık tensörü (256 uzman × 2048 × 512, fp32) ve blok sayısı.
TERA_TENSOR_GB = 256 * 2048 * 512 * 4 / 1e9
TERA_BLOK = 32


def _yaz(ad: str, obj: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{ad}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def _oku(ad: str) -> Any:
    p = OUT / f"{ad}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# --------------------------------------------------------------------------- (1) gönderim maliyeti
def eski_dilimli(flat: Any, top_i: Any, top_p: Any, gx: Any, out: Any) -> Any:
    """Tur-115'in DENGESİZ yük yolu (Tur-119'da `_dispatch_grouped`dan kaldırıldı) — yalnız maliyet ölçümü için referans.
    Uzman başına `w[e]` seçer; her seçimin geri yayılımı ağırlık tensörünün TAM boyutunda sıfır tensör + toplama üretir."""
    k = int(top_i.shape[1])
    flat_e = top_i.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    counts = torch.bincount(flat_e, minlength=int(gx.n_experts)).tolist()
    tok = torch.div(order, k, rounding_mode="floor")
    kpos = order - tok * k
    ys = flat.new_empty((int(flat_e.numel()), flat.shape[-1]))
    start = 0
    for e, c in enumerate(counts):
        if c == 0:
            continue
        x = flat[tok[start:start + c]]
        g = torch.addmm(gx.b_gate[e], x, gx.w_gate[e])
        u = torch.addmm(gx.b_up[e], x, gx.w_up[e])
        ys[start:start + c] = torch.addmm(gx.b_down[e], nn.functional.silu(g) * u, gx.w_down[e])
        start += c
    out.index_add_(0, tok, ys * top_p[tok, kpos].unsqueeze(-1))
    return out


def konum_yonlendirme(n_konum: int, toplu: int, n_exp: int, k: int, gurultu: float = 0.15,
                      seed: int = 1) -> tuple[Any, Any]:
    """Tablo verisinin yönlendirmesi: desen KONUMA (özelliğe) bağlı, örnekten örneğe az oynar."""
    g = torch.Generator().manual_seed(seed)
    desen = torch.randn(n_konum, n_exp, generator=g)
    logit = desen.repeat(toplu, 1) + gurultu * torch.randn(toplu * n_konum, n_exp, generator=g)
    tp, ti = torch.topk(torch.softmax(logit, -1), k, dim=-1)
    return ti, tp / tp.sum(-1, keepdim=True)


class _Tohumlu:
    """Tohumlu yerleşimdeki gibi YAPRAK OLMAYAN ağırlıklar (W = W0 + 0·v) taşıyan gruplu uzman kabı."""

    def __init__(self, gx: Any, v: Any) -> None:
        self.n_experts = int(gx.n_experts)
        self.drop = gx.drop
        for ad in ("w_gate", "b_gate", "w_up", "b_up", "w_down", "b_down"):
            setattr(self, ad, getattr(gx, ad).detach() + v)


def gonderim(tekrar: int = 3) -> dict[str, Any]:
    satirlar = []
    for (e, d, h) in ((256, 128, 32), (256, 256, 64), (256, 512, 128)):
        torch.manual_seed(0)
        gx = neural._GroupedSwiGLU(e, d, h, 0.0)
        ti, tp = konum_yonlendirme(19, 64, e, 8)
        n = 19 * 64
        c = torch.bincount(ti.reshape(-1), minlength=e)
        x0 = torch.randn(n, d, generator=torch.Generator().manual_seed(2))
        olcum: dict[str, Any] = {}
        cikti = {}
        for ad, fn in (("eski", eski_dilimli), ("yeni", neural._dispatch_grouped)):
            ileri = geri = 0.0
            for _ in range(tekrar):
                v = torch.zeros(1, requires_grad=True)
                s = _Tohumlu(gx, v)
                x = x0.clone().requires_grad_(True)
                t0 = time.perf_counter()
                out = fn(x, ti, tp, s, torch.zeros(n, d))
                t1 = time.perf_counter()
                (out ** 2).sum().backward()
                t2 = time.perf_counter()
                ileri += t1 - t0
                geri += t2 - t1
            cikti[ad] = out.detach()
            olcum[ad] = {"ileri_ms": round(1e3 * ileri / tekrar, 1), "geri_ms": round(1e3 * geri / tekrar, 1)}
        satir = {"uzman": e, "d": d, "h": h, "tensor_mb": round(e * d * h * 4 / 1e6, 1), "atama": int(ti.numel()),
                 "en_yuklu": int(c.max()), "aktif": int((c > 0).sum()),
                 "dolgu_orani": round(e * int(c.max()) / int(ti.numel()), 2), **olcum,
                 "geri_hizlanma": round(olcum["eski"]["geri_ms"] / olcum["yeni"]["geri_ms"], 1),
                 "max_fark": float((cikti["eski"] - cikti["yeni"]).abs().max())}
        satirlar.append(satir)
        print(json.dumps(satir, ensure_ascii=False), flush=True)
    # Tam TERA'ya aritmetik taşıma (ÖLÇÜM DEĞİL): aktif uzman başına 3 ağırlık tensörü × (sıfır doldurma 1 yazma +
    # yerinde toplama 2 okuma + 1 yazma) × tensör boyutu × 32 blok.
    trafik = 3 * 4 * TERA_TENSOR_GB * TERA_BLOK
    r = {"satirlar": satirlar, "tera_tensor_gb": round(TERA_TENSOR_GB, 3),
         "tera_aktif_uzman_basina_trafik_gb": round(trafik, 1),
         "not": "T4'ün bellek bant genişliği ≈320 GB/sn → aktif uzman başına ≈1,3 sn/adım; Colab kayıtlarında adım süresi "
                "86 sn (rastgele girdi) → 430 sn (T10c, adım 128) ve L4'te hızlanmama bu trafikle tutarlı. Yeni kodun "
                "adım süresi Colab'da `olc` ile ÖLÇÜLMELİ."}
    _yaz("gonderim", r)
    return r


# --------------------------------------------------------------------------- (2) tam genişlikte girdi hattı
def token(veri: str, d: int = 2048, baslar: int = 16, uzman: int = 256, k: int = 8, toplu: int = 64,
          gamma: float = 0.1) -> dict[str, Any]:
    v = C.veri_yukle(veri)
    names = v["names"]
    f = len(names)
    x = torch.tensor(v["Xtr"][:toplu], dtype=torch.float32)
    kollar = {}
    for ad, olcek in (("oldugu_gibi", 1.0), ("olcek_gommesi_0.02", 0.02)):
        torch.manual_seed(42)
        tok = neural._PeriodicTokenizer(f, d, [neural._feature_scale_id(n) for n in names])
        cls, sc, pos = (nn.Parameter(torch.zeros(1, n, d)) for n in (1, 3, f + 4))
        for p in (cls, sc, pos):
            nn.init.normal_(p, std=0.02)
        norm1, norm2 = neural._RMSNorm(d), neural._RMSNorm(d)
        attn = nn.MultiheadAttention(d, baslar, dropout=0.0, batch_first=True)
        router = nn.Linear(d, uzman, bias=False)
        nn.init.normal_(router.weight, std=0.02)
        with torch.no_grad():
            tok.scale_type_embed.weight.mul_(olcek)
            t = tok(x)
            genel = t.mean(dim=(0, 1), keepdim=True)
            ozellik = t.mean(dim=0, keepdim=True) - genel
            ornek = t - t.mean(dim=0, keepdim=True)
            top = float((t ** 2).mean())
            tn = t / t.norm(dim=-1, keepdim=True)
            seq = torch.cat([cls.expand(toplu, -1, -1), sc.expand(toplu, -1, -1), t], dim=1) + pos
            h = norm1(seq)
            a, _ = attn(h, h, h, need_weights=False)
            seq2 = seq + gamma * a
            clsr = seq2[:, 0]
            top_i = torch.topk(torch.softmax(router(norm2(seq2).reshape(-1, d)), -1), k, dim=-1).indices
            c = torch.bincount(top_i.reshape(-1), minlength=uzman)
        m = int(top_i.numel())
        kollar[ad] = {
            "ortak_sabit_pay": float((genel.expand_as(t) ** 2).mean()) / top,
            "ozellige_bagli_pay": float((ozellik.expand_as(t) ** 2).mean()) / top,
            "ornege_bagli_pay": float((ornek ** 2).mean()) / top,
            "cos_farkli_ozellik": float((tn[:, :, None] * tn[:, None, :]).sum(-1).mean()),
            "cos_farkli_ornek": float(torch.einsum("afd,bfd->abf", tn, tn).mean()),
            "cls_ornege_bagli_pay": float(((clsr - clsr.mean(0, keepdim=True)) ** 2).mean() / (clsr ** 2).mean()),
            "en_yuklu_uzman": int(c.max()), "dengeli_yuk": round(m / uzman, 1), "aktif_uzman": int((c > 0).sum()),
            "dolgu_orani": round(uzman * int(c.max()) / m, 1),
            "dengesiz_yol": bool(uzman * int(c.max()) > neural._GROUPED_PAD_MAX * m)}
        print(ad, json.dumps(kollar[ad], ensure_ascii=False), flush=True)
    r = {"veri": Path(veri).name, "f": f, "d": d, "toplu": toplu, "uzman": uzman, "top_k": k, "gamma": gamma,
         "olcek_kimlikleri": sorted({neural._feature_scale_id(n) for n in names}), "kollar": kollar}
    _yaz("token", r)
    return r


# --------------------------------------------------------------------------- (3) tanı kopyası
def kopya(kol: str, tohum: int, veri: str, adim_siniri: int = 0, is_parcacigi: int = 4) -> dict[str, Any]:
    from research import tur118_kalibre as K

    torch.set_num_threads(is_parcacigi)
    olcek, lr_gomme = KOLLAR[kol]
    v = C.veri_yukle(veri)
    taban = float(np.mean(v["ytr"]))
    dev = torch.device("cpu")
    model = H.tohumlu_model("quant_transformer_tera", dict(KOPYA), v["names"], tohum, dev, rank=H.RANK, esik=KOPYA_ESIK)
    C.gamma_doldur(model, 0.1)
    if olcek is not None:
        C.olcek_gommesi_ayarla(model, olcek)
    opts = C.optimizatorler(model, 1e-3 * 64 / int(KOPYA["d_model"]), 0.0, "standart", 1e-3, 1e-3, lr_gomme)
    r: dict[str, Any] = {"kol": kol, "tohum": tohum, "d": KOPYA["d_model"], "blok": KOPYA["n_blocks"], "olcek": olcek,
                         "lr_gomme": lr_gomme, "egitilebilir": sum(int(p.numel()) for p in model.parameters()),
                         "baslangic": C.degerlendir(model, v["Xte"], v["yte"], dev, taban=taban)}
    perm = np.random.default_rng([tohum, 0]).permutation(len(v["Xtr"]))
    kayip, sure = [], []
    for i in range(adim_siniri or len(perm) // 64):
        idx = perm[i * 64:(i + 1) * 64]
        t0 = time.perf_counter()
        kayip.append(C.adim_at(model, opts, torch.tensor(v["Xtr"][idx], dtype=torch.float32),
                               torch.tensor(v["ytr"][idx], dtype=torch.long), "standart", False, C.kanit_tavi(0)))
        sure.append(time.perf_counter() - t0)
    p_te = C.tahmin(model, v["Xte"], dev)
    r["son"] = C.degerlendir(model, v["Xte"], v["yte"], dev, taban=taban, p=p_te)
    yari = len(p_te) // 2
    r["platt_2yari"] = K.olcutler(v["yte"][yari:], K.platt(p_te[:yari], v["yte"][:yari], p_te[yari:]), taban)
    r["kayip_ilk25"], r["kayip_son25"] = float(np.mean(kayip[:25])), float(np.mean(kayip[-25:]))
    r["adim_sn"] = float(np.mean(sure))
    if not adim_siniri:
        _yaz(f"kopya_{kol}_{tohum}", r)
    print("KOPYA", json.dumps(r, ensure_ascii=False), flush=True)
    return r


def kopya_hukmu(sonuclar: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    """Ön-kayıtlı kural: önce C ↔ A, sağlanmazsa B ↔ A. Eksik kol/tohum varsa hüküm verilmez."""
    def kiyas(a: str, b: str) -> dict[str, Any] | None:
        if any(t not in sonuclar.get(a, {}) or t not in sonuclar.get(b, {}) for t in KOPYA_TOHUMLAR):
            return None
        fark = [sonuclar[a][t]["son"]["auc"] - sonuclar[b][t]["son"]["auc"] for t in KOPYA_TOHUMLAR]
        return {"fark": [round(x, 4) for x in fark], "ortalama": round(float(np.mean(fark)), 4),
                "pozitif": int(sum(x > 0 for x in fark)),
                "gecti": bool(np.mean(fark) >= KURAL_AUC and sum(x > 0 for x in fark) >= KURAL_TOHUM)}

    ca, ba = kiyas("C", "A"), kiyas("B", "A")
    if ca is None:
        deftere: list[str] | None = None
    elif ca["gecti"]:
        deftere = ["olcek_gomme_std", "lr_gomme"]
    elif ba is not None and ba["gecti"]:
        deftere = ["olcek_gomme_std"]
    else:
        deftere = []
    return {"C_A": ca, "B_A": ba, "D_A": kiyas("D", "A"), "C_B": kiyas("C", "B"), "deftere_giren": deftere}


def rapor() -> dict[str, Any]:
    sonuclar: dict[str, dict[int, dict[str, Any]]] = {}
    for kol in KOLLAR:
        for t in KOPYA_TOHUMLAR:
            r = _oku(f"kopya_{kol}_{t}")
            if r:
                sonuclar.setdefault(kol, {})[t] = r
    ozet = {}
    for kol, rs in sonuclar.items():
        def ort(f: Any, rs: dict[int, dict[str, Any]] = rs) -> float:
            return round(float(np.mean([f(r) for r in rs.values()])), 4)

        ozet[kol] = {"n": len(rs), "auc": ort(lambda r: r["son"]["auc"]), "bss": ort(lambda r: r["son"]["bss"]),
                     "p_std": float(np.mean([r["son"]["p_std"] for r in rs.values()])),
                     "platt_2yari_bss": ort(lambda r: r["platt_2yari"]["bss"]),
                     "platt_2yari_auc": ort(lambda r: r["platt_2yari"]["auc"])}
    karne = {"tarih": "2026-11-10", "tur": 119, "gonderim": _oku("gonderim"), "token": _oku("token"),
             "kopya": {"kurulum": {**KOPYA, "esik": KOPYA_ESIK, "veri": VERI.name, "adim": 125, "bs": 64,
                                   "tohumlar": list(KOPYA_TOHUMLAR), "kollar": {k: list(v) for k, v in KOLLAR.items()}},
                       "ozet": ozet, "hukum": kopya_hukmu(sonuclar),
                       "kosular": {k: {str(t): r for t, r in rs.items()} for k, rs in sonuclar.items()},
                       "t11_referans": {"auc_fp32": 0.718, "bss_ham_2yari": -0.004, "p_std": 2.6e-4,
                                        "platt_2yari_bss": 0.140, "kaynak": "docs/TUR118_RAPORU_2026-11-09.md"}},
             "sinir": "Hiçbiri tam 27B koşusu değildir; düzeltmelerin tam ölçekteki etkisi Colab'da T12 ile ölçülür."}
    KARNE.write_text(json.dumps(karne, ensure_ascii=False, indent=1), encoding="utf-8")
    print("karne:", KARNE, json.dumps(karne["kopya"]["hukum"], ensure_ascii=False), flush=True)
    return karne


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--asama", required=True, choices=["gonderim", "token", "kopya", "rapor"])
    ap.add_argument("--veri", default=str(VERI))
    ap.add_argument("--kol", choices=sorted(KOLLAR), default="A")
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--adim-siniri", type=int, default=0)
    a = ap.parse_args(argv)
    if not neural.TORCH_AVAILABLE:
        print("torch yok")
        return 1
    if a.asama == "gonderim":
        gonderim()
    elif a.asama == "token":
        token(a.veri)
    elif a.asama == "kopya":
        kopya(a.kol, a.tohum, a.veri, a.adim_siniri)
    else:
        rapor()
    return 0


if __name__ == "__main__":
    ensure_utf8_stdout()
    raise SystemExit(main())
