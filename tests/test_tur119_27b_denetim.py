"""Tur-119 — 27B (tohumlu TERA) denetimi: bulunan kusurların sözleşmeleri ve regresyon kapıları.

BULGU-119-1 gönderimin dengesiz yolu (uzman başına `w[e]` seçimi → geri geçiş O(aktif uzman × tensör)) → katmanlı tampon
BULGU-119-2 `scale_type_embed` N(0,1) → token enerjisinin neredeyse tamamı tek sabit vektör → `--olcek-gomme-std`
BULGU-119-3 gömme/girdi tensörleri ve gruplu sapmalar gizli matris lr'si alıyordu → `--lr-gomme`
BULGU-119-4 kanıt (Dirichlet) KL cezası döngüde tavlanmıyordu → `kanit_tavi`
BULGU-119-5 değerlendirme bf16 autocast altında koşabiliyordu; `--amp` varsayılanı 1'di → ölçüm her zaman fp32, varsayılan 0
BULGU-119-6 kalibrasyon betiği tohumu 42 varsayıyor, taban parmak izini denetlemiyordu → `kayit_modeli`
BULGU-119-7 koşu kimliği yalnız etiketlerin özetine bakıyordu → `veri_ozet_x`
BULGU-119-8 tohumlu modelde γ ölçümü sessizce None'dı; Brier sabit tahminle kıyaslanmıyordu → `gamma_medyan`, `bss`
Yetenek: doğrulama dilimi + Platt kalibrasyonu hattın parçası (`--dogrulama-orani`).
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from nihai.ai import neural

pytestmark = pytest.mark.skipif(not neural.TORCH_AVAILABLE, reason="torch yok")
torch = neural.torch
nn = neural.nn

from research import tur117_colab as C  # noqa: E402
from research import tur117_tohumlu as H  # noqa: E402
from research import tur118_kalibre as K  # noqa: E402

KUCUK = dict(d_model=32, n_blocks=2, n_heads=2, expert_ffn=16, n_routed=8, top_k=2, shared_ffn=32, fusion_hidden=64)
ESIK = 512
NAMES = [f"f{i}" for i in range(6)]
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _karalama(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "OUT", tmp_path / "out")
    monkeypatch.setattr(H, "OUT", tmp_path / "out")


def _model(tohum: int = 7):
    return H.tohumlu_model("quant_transformer_tera", dict(KUCUK), NAMES, tohum, CPU, rank=2, esik=ESIK)


def _args(dizin: Path, *ek: str):
    return C.ayristirici().parse_args(
        ["--asama", "kosu", "--yapi", "tera_mini_tohum", "--veri", "sentetik", "--n-satir", "600", "--epok", "1",
         "--aygit", "cpu", "--kayit-dizini", str(dizin), "--gunluk", "1000", "--kayit-dk", "100000", *ek])


# --------------------------------------------------------------------------- BULGU-119-1 katmanlı gönderim
def _cift(n_exp: int, d: int = 10, h: int = 6, seed: int = 0):
    torch.manual_seed(seed)
    lst = nn.ModuleList([neural._SwiGLU(d, h, 0.0) for _ in range(n_exp)])
    return lst, neural._GroupedSwiGLU(n_exp, d, h, 0.0).from_experts(lst)


def _konum_yonlendirme(n_konum: int, toplu: int, n_exp: int, k: int, gurultu: float = 0.15, seed: int = 1):
    """Tablo verisindeki gibi: yönlendirme deseni KONUMA bağlı, örnekten örneğe az oynar → yük = toplu × konum sayısı."""
    g = torch.Generator().manual_seed(seed)
    desen = torch.randn(n_konum, n_exp, generator=g)
    logit = desen.repeat(toplu, 1) + gurultu * torch.randn(toplu * n_konum, n_exp, generator=g)
    tp, ti = torch.topk(torch.softmax(logit, -1), k, dim=-1)
    return ti, tp / tp.sum(-1, keepdim=True)


def _dugumler(fn) -> list[str]:
    gor, yigin, adlar = set(), [fn], []
    while yigin:
        f = yigin.pop()
        if f is None or f in gor:
            continue
        gor.add(f)
        adlar.append(type(f).__name__)
        yigin.extend(g for g, _ in f.next_functions)
    return adlar


@pytest.mark.parametrize("n_exp,k,n_konum,toplu", [(32, 4, 6, 16), (64, 8, 19, 8), (16, 2, 3, 40), (48, 8, 29, 4)])
def test_konuma_bagli_dengesiz_yukte_katmanli_gonderim_liste_ile_esdeger(n_exp, k, n_konum, toplu, monkeypatch):
    monkeypatch.setattr(neural, "_GROUPED_PAD_MAX", 1.05)          # katmanlı yolu zorla
    lst, grp = _cift(n_exp)
    ti, tp = _konum_yonlendirme(n_konum, toplu, n_exp, k)
    n = n_konum * toplu
    c = torch.bincount(ti.reshape(-1), minlength=n_exp)
    assert n_exp * int(c.max()) > neural._GROUPED_PAD_MAX * ti.numel()      # kurgu gerçekten dengesiz yola düşüyor
    x1 = torch.randn(n, 10, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    a = neural._dispatch_sorted(x1, ti, tp, lst, torch.zeros(n, 10))
    b = neural._dispatch_grouped(x2, ti, tp, grp, torch.zeros(n, 10))
    assert torch.allclose(a, b, atol=1e-5)
    (a ** 2).sum().backward()
    (b ** 2).sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5)
    for i, ex in enumerate(lst):
        if ex.gate.weight.grad is None:                                     # o uzmana token düşmedi
            assert float(grp.w_gate.grad[i].abs().sum()) == 0.0
            continue
        assert torch.allclose(ex.gate.weight.grad.t(), grp.w_gate.grad[i], atol=1e-5)
        assert torch.allclose(ex.up.weight.grad.t(), grp.w_up.grad[i], atol=1e-5)
        assert torch.allclose(ex.down.weight.grad.t(), grp.w_down.grad[i], atol=1e-5)
        assert torch.allclose(ex.down.bias.grad, grp.b_down.grad[i], atol=1e-5)


def test_regresyon_dengesiz_yolda_uzman_basina_agirlik_secimi_yok(monkeypatch):
    """Kusurun kendisi: `w[e]` seçiminin geri yayılımı uzman başına TAM boyutlu sıfır tensör üretir. Yeni yolda hesap
    grafiğinde seçim düğümü yoktur ve düğüm sayısı aktif uzman sayısıyla büyümez."""
    kaynak = inspect.getsource(neural)
    assert "_uzman(" not in kaynak
    monkeypatch.setattr(neural, "_GROUPED_PAD_MAX", 1.05)          # katmanlı yolu zorla
    sayilar = []
    for n_exp in (16, 64):
        _, grp = _cift(n_exp)
        ti, tp = _konum_yonlendirme(12, 16, n_exp, 4)
        x = torch.randn(12 * 16, 10, requires_grad=True)
        out = neural._dispatch_grouped(x, ti, tp, grp, torch.zeros(12 * 16, 10))
        adlar = _dugumler(out.grad_fn)
        assert not any(a.startswith("SelectBackward") for a in adlar)
        assert int((torch.bincount(ti.reshape(-1), minlength=n_exp) > 0).sum()) > 8      # çok sayıda aktif uzman
        sayilar.append(len(adlar))
    assert sayilar[1] <= sayilar[0] + 60          # 4 kat uzman → düğüm sayısı ≈ aynı (katman sayısı kadar oynar)


def test_katmanli_gonderimde_dolgu_sinirli_ve_ilk_katman_kopyasiz(monkeypatch):
    monkeypatch.setattr(neural, "_GROUPED_PAD_MAX", 1.05)          # katmanlı yolu zorla
    _, grp = _cift(64)
    ti, tp = _konum_yonlendirme(19, 16, 64, 8)
    m = int(ti.numel())
    x = torch.randn(19 * 16, 10)
    cagri: list[tuple[int, int, bool]] = []
    orj = neural._grup_swiglu

    def say(gx, buf, w_gate, *w):
        cagri.append((int(buf.shape[0]), int(buf.shape[1]), w_gate is gx.w_gate))
        return orj(gx, buf, w_gate, *w)

    monkeypatch.setattr(neural, "_grup_swiglu", say)
    neural._dispatch_grouped(x, ti, tp, grp, torch.zeros(19 * 16, 10))
    assert len(cagri) >= 2
    assert cagri[0][0] == 64 and cagri[0][2] is True               # ilk katman: tüm uzmanlar, ağırlığın KENDİSİ
    assert all(not kendisi for _, _, kendisi in cagri[1:])         # sonrakiler: yalnız ağır uzmanların kopyası
    uzmanlar = [e for e, _, _ in cagri[1:]]
    assert uzmanlar == sorted(uzmanlar, reverse=True)              # iç içe önekler: uzman kümesi daralır
    assert sum(e * c for e, c, _ in cagri) <= 4 * m + 64           # toplam dolgulu yuva ≤ 4·atama (+ tavan payı)


def test_dengeli_yukte_tek_tampon_tur115_formuluyle_bit_denk():
    """Dengeli yük yolu DEĞİŞMEDİ: Tur-115'in tek tampon formülü elle yazılıp bit bit karşılaştırılır."""
    _, grp = _cift(8)
    g = torch.Generator().manual_seed(5)
    tp, ti = torch.topk(torch.softmax(torch.randn(50, 8, generator=g), -1), 2, dim=-1)
    tp = tp / tp.sum(-1, keepdim=True)
    x = torch.randn(50, 10, generator=g)
    flat_e = ti.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    counts = torch.bincount(flat_e, minlength=8)
    tok = torch.div(order, 2, rounding_mode="floor")
    kpos = order - tok * 2
    e_s = flat_e[order]
    assert 8 * int(counts.max()) <= neural._GROUPED_PAD_MAX * flat_e.numel()
    pos = torch.arange(flat_e.numel()) - (torch.cumsum(counts, 0) - counts)[e_s]
    buf = x.new_zeros((8, int(counts.max()), 10))
    buf[e_s, pos] = x[tok]
    gg = torch.baddbmm(grp.b_gate.unsqueeze(1), buf, grp.w_gate)
    uu = torch.baddbmm(grp.b_up.unsqueeze(1), buf, grp.w_up)
    y = torch.baddbmm(grp.b_down.unsqueeze(1), nn.functional.silu(gg) * uu, grp.w_down)
    beklenen = torch.zeros(50, 10).index_add_(0, tok, y[e_s, pos] * tp[tok, kpos].unsqueeze(-1))
    assert torch.equal(neural._dispatch_grouped(x, ti, tp, grp, torch.zeros(50, 10)), beklenen)


def test_tohumlu_modelde_gercek_uzman_sayisiyla_egitim_adimi_dengesiz_yoldan_gecer(monkeypatch):
    """Tablo verisinde dengesiz yol istisna değil kuraldır: tohumlu modelde bir eğitim adımının gönderimleri sayılır."""
    ov = dict(d_model=32, n_blocks=2, n_heads=2, expert_ffn=8, n_routed=64, top_k=8, shared_ffn=32, fusion_hidden=64)
    m = H.tohumlu_model("quant_transformer_tera", ov, [f"f{i}" for i in range(15)], 42, CPU, rank=2, esik=4096)
    C.gamma_doldur(m, 0.1)
    oranlar: list[float] = []
    orj = neural._dispatch_grouped

    def izle(flat, top_i, top_p, gx, out):
        c = torch.bincount(top_i.reshape(-1), minlength=int(gx.n_experts))
        oranlar.append(int(gx.n_experts) * int(c.max()) / int(top_i.numel()))
        return orj(flat, top_i, top_p, gx, out)

    monkeypatch.setattr(neural, "_dispatch_grouped", izle)
    g = torch.Generator().manual_seed(0)
    xb, yb = torch.randn(64, 15, generator=g), torch.randint(0, 2, (64,), generator=g)
    kayip = C.adim_at(m, C.optimizatorler(m, 1e-3, 0.0, "standart"), xb, yb, "standart", False)
    assert np.isfinite(kayip)
    assert len(oranlar) == 4 and min(oranlar) > neural._GROUPED_PAD_MAX      # 2 blok × (ileri + yeniden hesap)


# --------------------------------------------------------------------------- BULGU-119-2 ölçek gömmesi
def _ornek_payi(model, x) -> float:
    with torch.no_grad():
        t = model.tokenizer(x)
    return float(((t - t.mean(0, keepdim=True)) ** 2).mean() / (t ** 2).mean())


def test_olcek_gommesi_token_enerjisini_yutuyor_ayar_ornege_bagli_payi_acar():
    x = torch.randn(64, len(NAMES), generator=torch.Generator().manual_seed(3))
    m = _model()
    w0 = m.tokenizer.scale_type_embed.weight.detach().clone()
    once = _ornek_payi(m, x)
    assert float(w0.std()) > 0.5 and once < 0.01          # kusur: N(0,1) gömme; örneğe bağlı enerji < %1
    diger = {ad: p.detach().clone() for ad, p in m.named_parameters() if not ad.endswith("scale_type_embed.weight")}
    assert C.olcek_gommesi_ayarla(m, 0.02) == 1
    assert torch.allclose(m.tokenizer.scale_type_embed.weight, w0 * 0.02)   # yön korunur, yeni rastgele sayı yok
    for ad, p in m.named_parameters():
        if ad in diger:
            assert torch.equal(p, diger[ad]), ad                             # başka hiçbir tensöre dokunulmaz
    assert _ornek_payi(m, x) > 20 * once


def test_olcek_gomme_std_kimlige_yalniz_verilince_girer_ve_uygulanir(tmp_path):
    r0 = C.kosu(_args(tmp_path / "a", "--adim-siniri", "1"))
    r1 = C.kosu(_args(tmp_path / "b", "--adim-siniri", "1", "--olcek-gomme-std", "0.02"))
    k0 = json.loads((C.son_kayit(tmp_path / "a") / "meta.json").read_text(encoding="utf-8"))["kimlik"]
    k1 = json.loads((C.son_kayit(tmp_path / "b") / "meta.json").read_text(encoding="utf-8"))["kimlik"]
    assert "olcek_gomme_std" not in k0 and k1["olcek_gomme_std"] == 0.02
    s0 = float(r0["model"].tokenizer.scale_type_embed.weight.std())
    s1 = float(r1["model"].tokenizer.scale_type_embed.weight.std())
    assert s0 > 0.5 and s1 < 0.05
    with pytest.raises(SystemExit, match="olcek_gomme_std"):                 # başka reçetenin kaydından devam etmez
        C.kosu(_args(tmp_path / "a", "--adim-siniri", "1", "--olcek-gomme-std", "0.02"))


# --------------------------------------------------------------------------- BULGU-119-3 gömme sınıfı lr
def test_gomme_katmanlari_girdi_tensorleri_ve_gruplu_sapmalar():
    m = _model()
    gomme = C.gomme_katmanlari(m)
    adlar = dict(m.named_parameters())
    assert {"cls_token", "scale_tokens", "pos_embed", "tokenizer.coeffs", "tokenizer.proj_weight",
            "tokenizer.scale_type_embed.weight"} <= gomme
    assert all(adlar[a].ndim >= 2 for a in gomme)                            # 1-B tensörler `lr_vektor` sınıfı
    sapma = {a for a in gomme if a.startswith("blocks.")}
    assert sapma and all(a.split(".")[-1].endswith(("b_gate", "b_up", "b_down")) for a in sapma)
    assert not gomme & C.cikis_katmanlari(m)
    # gizli matrisler (yönlendirici, LoRA V, füzyon, başlık ilk katmanı) sınıfa GİRMEZ
    assert not any("router" in a or "lora_v" in a or a.startswith(("fusion.", "direction_head.")) for a in gomme)
    yogun = neural._build_torch_model("quant_transformer_tera", NAMES, 7, **KUCUK)   # yoğun modelde de aynı sınıf
    assert any(a.endswith("ffn.experts.b_gate") for a in C.gomme_katmanlari(yogun))


def test_lr_gomme_yalniz_gomme_sinifina_uygulanir_verilmezse_eski_davranis():
    m = _model()
    gomme, cikis = C.gomme_katmanlari(m), C.cikis_katmanlari(m)
    opts = C.optimizatorler(m, 3e-5, 0.0, "standart", lr_vektor=1e-3, lr_cikis=2e-3, lr_gomme=5e-4)
    adlar = dict(m.named_parameters())
    for ad, o in opts.items():
        lr = o.param_groups[0]["lr"]
        if adlar[ad].ndim < 2:
            assert lr == 1e-3, ad
        elif ad in cikis:
            assert lr == 2e-3, ad
        elif ad in gomme:
            assert lr == 5e-4, ad
        else:
            assert lr == 3e-5, ad
    eski = C.optimizatorler(_model(), 3e-5, 0.0, "standart", lr_vektor=1e-3, lr_cikis=2e-3)
    assert all(eski[a].param_groups[0]["lr"] == 3e-5 for a in gomme)        # bayrak yok → T9 davranışı


def test_lr_gomme_kimlige_yalniz_verilince_girer(tmp_path):
    C.kosu(_args(tmp_path / "a", "--adim-siniri", "1"))
    C.kosu(_args(tmp_path / "b", "--adim-siniri", "1", "--lr-gomme", "0.001"))
    k0 = json.loads((C.son_kayit(tmp_path / "a") / "meta.json").read_text(encoding="utf-8"))["kimlik"]
    k1 = json.loads((C.son_kayit(tmp_path / "b") / "meta.json").read_text(encoding="utf-8"))["kimlik"]
    assert "lr_gomme" not in k0 and k1["lr_gomme"] == 0.001


# --------------------------------------------------------------------------- BULGU-119-4 kanıt tavı
def test_kanit_tavi_fit_ile_ayni_kural_ve_dongu_onu_geciriyor(tmp_path, monkeypatch):
    assert "evid_anneal = min(1.0, (epoch + 1) / _EVID_ANNEAL_EPOCHS)" in inspect.getsource(neural.NeuralCapacity.fit)
    for e in (0, 3, 9, 30):
        assert C.kanit_tavi(e) == min(1.0, (e + 1) / neural._EVID_ANNEAL_EPOCHS)
    gorulen: list[float] = []
    orj = neural._compute_loss

    def casus(out, y, aux, **kw):
        gorulen.append(kw.get("evid_anneal", 1.0))
        return orj(out, y, aux, **kw)

    monkeypatch.setattr(neural, "_compute_loss", casus)
    C.kosu(_args(tmp_path, "--adim-siniri", "2"))
    assert gorulen == [C.kanit_tavi(0)] * 2 and gorulen[0] < 1.0             # 0. epokta ceza TAM ağırlıkla girmez


# --------------------------------------------------------------------------- BULGU-119-5 ölçüm fp32, amp isteğe bağlı
def test_amp_varsayilani_kapali_ve_olcum_autocast_kullanmaz():
    assert C.ayristirici().parse_args(["--asama", "plan"]).amp == 0
    kaynak = inspect.getsource(C.tahmin)
    assert "_amp_ctx" not in kaynak and "torch.autocast" not in kaynak
    assert "_amp_ctx" not in inspect.getsource(C.degerlendir)


def test_tahmin_kipi_geri_yukler_ve_degerlendir_sabit_tahminle_kiyaslar():
    m = _model()
    g = torch.Generator().manual_seed(1)
    X = torch.randn(40, len(NAMES), generator=g).numpy()
    y = (torch.rand(40, generator=g) < 0.3).float().numpy()
    assert m.training
    p = C.tahmin(m, X, CPU)
    assert m.training and p.dtype == np.float64 and p.shape == (40,)
    m.eval()
    C.tahmin(m, X, CPU)
    assert not m.training                                                    # çağıranın kipi neyse o kalır
    m.train()
    d = C.degerlendir(m, X, y, CPU, taban=0.3)
    assert d["brier_sabit"] == pytest.approx(float(np.mean((y - 0.3) ** 2)))
    assert d["bss"] == pytest.approx(1.0 - d["brier"] / d["brier_sabit"])
    assert "bss" not in C.degerlendir(m, X, y, CPU)                          # taban verilmezse uydurulmaz
    d2 = C.degerlendir(m, X, y, CPU, taban=0.3, p=np.full(40, 0.3))
    assert d2["bss"] == pytest.approx(0.0) and d2["kod"] == "KAPALI"


def test_tohumlu_modelde_gamma_olcumu_bos_kalmaz():
    m = _model()
    assert neural._layerscale_stats(m) is None            # kusurun nedeni: tohumlu blokta `_LayerScale` modülü yok
    assert C._gamma_medyan(m) == pytest.approx(neural._XL_LAYERSCALE_INIT)
    C.gamma_doldur(m, 0.1)
    X = np.zeros((4, len(NAMES)))
    assert C.degerlendir(m, X, np.array([0.0, 1.0, 0.0, 1.0]), CPU)["gamma_medyan"] == pytest.approx(0.1)


# --------------------------------------------------------------------------- kalibrasyon hattın parçası
def test_platt_siralamayi_korur_dar_yayilimi_acar_ve_sklearn_ile_ayni():
    rng = np.random.default_rng(0)
    z = rng.normal(size=4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(1.5 * z - 0.6)))).astype(float)
    p = 1 / (1 + np.exp(-(0.002 * z - 0.5)))               # sıralama doğru, yayılım ~1e-3 (T11'in çıktısı gibi)
    kal = C.platt_ogren(p[:2000], y[:2000])
    q = C.platt_uygula(kal, p[2000:])
    assert kal["a"] > 0 and np.array_equal(np.argsort(p[2000:], kind="stable"), np.argsort(q, kind="stable"))
    sabit = float(np.mean((y[2000:] - y[:2000].mean()) ** 2))
    assert float(np.mean((p[2000:] - y[2000:]) ** 2)) > sabit > float(np.mean((q - y[2000:]) ** 2))
    assert float(np.std(q)) > 50 * float(np.std(p[2000:]))
    assert np.allclose(q, K.platt(p[:2000], y[:2000], p[2000:]), atol=2e-3)  # Tur-118'in sklearn'lü Platt'ı


def test_platt_bilgi_yokken_taban_orana_duser():
    sabit = C.platt_ogren(np.full(50, 0.4), np.array([0.0, 1.0] * 25))
    assert sabit["a"] == 0.0 and C.platt_uygula(sabit, np.array([0.1, 0.9])) == pytest.approx([0.5, 0.5])
    tek = C.platt_ogren(np.linspace(0.2, 0.8, 30), np.ones(30))
    assert tek["a"] == 0.0 and float(C.platt_uygula(tek, np.array([0.3]))[0]) > 0.99


def test_veri_yukle_dogrulama_dilimi_kronolojik_ve_sifirda_eski_bolme(tmp_path):
    n, purge = 1000, 5
    X = np.arange(n * 3, dtype=float).reshape(n, 3)
    y = (np.arange(n) % 2).astype(float)
    np.savez_compressed(tmp_path / "v.npz", X=X, y=y, names=np.array(["a", "b", "c"]), purge=np.array(purge))
    eski = C.veri_yukle(str(tmp_path / "v.npz"))
    assert len(eski["Xtr"]) == 800 and len(eski["Xva"]) == 0 and len(eski["Xte"]) == 200 - purge
    v = C.veri_yukle(str(tmp_path / "v.npz"), dogrulama=0.1)
    assert len(v["Xva"]) == 80 and len(v["Xtr"]) == 800 - 80 - purge and len(v["Xte"]) == 200 - purge
    mu, sd = X[:715].mean(0), X[:715].std(0)                      # ölçek YALNIZ (küçülen) eğitim kısmından
    assert np.allclose(v["Xtr"], (X[:715] - mu) / sd) and np.allclose(v["Xva"], (X[720:800] - mu) / sd)
    assert np.allclose(v["Xte"], (X[805:] - mu) / sd)             # test kümesi aynı satırlar
    assert np.array_equal(v["yva"], y[720:800])
    with pytest.raises(ValueError):
        C.veri_yukle(str(tmp_path / "v.npz"), dogrulama=0.5)


def test_kosu_dogrulama_ile_kalibrasyonu_kayda_yazar_ve_devam_bit_denk(tmp_path):
    tam = C.kosu(_args(tmp_path / "tam", "--epok", "2", "--dogrulama-orani", "0.2"))
    C.kosu(_args(tmp_path / "p", "--epok", "2", "--dogrulama-orani", "0.2", "--adim-siniri", "3"))
    son = C.kosu(_args(tmp_path / "p", "--epok", "2", "--dogrulama-orani", "0.2"))
    assert tam["durum"]["gecmis"] == son["durum"]["gecmis"]
    for k, v in tam["model"].state_dict().items():
        assert torch.equal(v, son["model"].state_dict()[k]), k
    g = tam["durum"]["gecmis"][-1]
    assert {"a", "b", "n_dogrulama", "brier", "bss", "p_std"} <= set(g["kalibre"])
    assert g["kalibre"]["n_dogrulama"] == 90                                  # 450 eğitim satırının %20'si
    assert {"brier_sabit", "bss", "gamma_medyan"} <= set(g)
    meta = json.loads((C.son_kayit(tmp_path / "tam") / "meta.json").read_text(encoding="utf-8"))
    assert meta["durum"]["kalibrator"]["epok"] == 2 and meta["kimlik"]["dogrulama"] == 0.2
    assert meta["kimlik"]["n_tr"] == 360
    with pytest.raises(SystemExit, match="dogrulama"):                       # doğrulamasız komut aynı kayıttan sürmez
        C.kosu(_args(tmp_path / "tam", "--epok", "2"))
    duz = C.kosu(_args(tmp_path / "duz", "--adim-siniri", "1"))
    assert "kalibrator" not in duz["durum"]


# --------------------------------------------------------------------------- BULGU-119-7 kimlik
def test_kimlik_ozelliklerin_ozetini_tasir_eski_kayit_reddedilmez(tmp_path):
    n = 400
    rng = np.random.default_rng(0)
    y = (rng.random(n) < 0.5).astype(float)
    for ad, X in (("a", rng.normal(size=(n, 3))), ("b", rng.normal(size=(n, 3)))):
        np.savez_compressed(tmp_path / f"{ad}.npz", X=X, y=y, names=np.array(["a", "b", "c"]), purge=np.array(0))
    va, vb = C.veri_yukle(str(tmp_path / "a.npz")), C.veri_yukle(str(tmp_path / "b.npz"))
    assert va["ozet"] == vb["ozet"] and va["ozet_x"] != vb["ozet_x"]         # aynı etiket, FARKLI özellik
    yeni = {"yapi": "x", "veri_ozet": "e", "veri_ozet_x": "x1"}
    assert C.kimlik_farki({"yapi": "x", "veri_ozet": "e"}, yeni) == {}        # Tur-119 öncesi kayıt: anahtar yok → kabul
    assert C.kimlik_farki({**yeni, "veri_ozet_x": "x2"}, yeni) == {"veri_ozet_x": ("x2", "x1")}
    assert "lr_gomme" in C.kimlik_farki({"yapi": "x", "veri_ozet": "e"}, {**yeni, "lr_gomme": 1e-3})
    assert "amp" in C.kimlik_farki({**yeni, "amp": True}, {**yeni, "amp": False})
    C.kosu(_args(tmp_path / "k", "--adim-siniri", "1"))
    assert "veri_ozet_x" in json.loads((C.son_kayit(tmp_path / "k") / "meta.json").read_text(encoding="utf-8"))["kimlik"]


# --------------------------------------------------------------------------- BULGU-119-6 çıkarım yolu
def test_kayit_modeli_tohumu_kayittan_okur_ve_taban_uyusmazsa_durur(tmp_path):
    r = C.kosu(_args(tmp_path, "--adim-siniri", "2", "--tohum", "7"))
    son = C.son_kayit(tmp_path)
    kimlik = json.loads((son / "meta.json").read_text(encoding="utf-8"))["kimlik"]
    v = C.veri_yukle("sentetik", 600)
    m = K.kayit_modeli(C, "tera_mini_tohum", v["names"], kimlik, CPU)
    C.yukle(son, m, None)                                                     # yalnız ağırlıklar (optimizatörsüz)
    assert np.array_equal(C.tahmin(m, v["Xte"], CPU), C.tahmin(r["model"], v["Xte"], CPU))
    # eski betik tohumu 42 varsayıyordu: o taban BAŞKA bir tabandır ve hata vermeden yüklenirdi
    assert C.model_kur("tera_mini_tohum", v["names"], 42, CPU).taban_parmak_izi != kimlik["taban_parmak_izi"]
    with pytest.raises(SystemExit, match="TABAN UYUŞMAZ"):
        K.kayit_modeli(C, "tera_mini_tohum", v["names"], {**kimlik, "taban_parmak_izi": kimlik["taban_parmak_izi"] + 1}, CPU)
    with pytest.raises(SystemExit, match="YAPI UYUŞMAZ"):
        K.kayit_modeli(C, "tera_mini_tohum", v["names"], {**kimlik, "yapi": "tera_tohum"}, CPU)
    with pytest.raises(SystemExit, match="ÖZELLİK"):
        K.kayit_modeli(C, "tera_mini_tohum", v["names"][:-1], kimlik, CPU)
    kaynak = Path(K.__file__).read_text(encoding="utf-8")
    assert 'v["names"], 42, dev' not in kaynak


def test_paket_kalibrasyon_betigini_tasir():
    """Tur-118 "paket açıldıktan sonra python -m research.tur118_kalibre" diyordu; betik pakette yoktu."""
    assert "research/tur118_kalibre.py" in C.PAKET_DOSYALARI
    assert all((Path(C.__file__).resolve().parents[1] / f).exists() for f in C.PAKET_DOSYALARI)


# --------------------------------------------------------------------------- defter + karne (ön-kayıtlı kopya deneyi)
from research import tur119_denetim as D  # noqa: E402

KARNE = Path(C.__file__).resolve().parents[1] / "data" / "tur119_denetim_karne.json"


def test_kopya_hukmu_on_kayitli_kurali_uygular():
    def s(auc):
        return {"son": {"auc": auc}}

    taban = {t: s(0.70) for t in D.KOPYA_TOHUMLAR}
    iyi = {t: s(0.74) for t in D.KOPYA_TOHUMLAR}
    h = D.kopya_hukmu({"A": taban, "B": taban, "C": iyi, "D": taban})
    assert h["C_A"]["gecti"] and h["deftere_giren"] == ["olcek_gomme_std", "lr_gomme"]
    h = D.kopya_hukmu({"A": taban, "B": iyi, "C": taban, "D": taban})            # yalnız ölçek gömmesi geçer
    assert not h["C_A"]["gecti"] and h["deftere_giren"] == ["olcek_gomme_std"]
    kucuk = {t: s(0.705) for t in D.KOPYA_TOHUMLAR}                               # +0,005 < +0,010
    assert D.kopya_hukmu({"A": taban, "B": kucuk, "C": kucuk, "D": taban})["deftere_giren"] == []
    tek = {42: s(0.80), 43: s(0.69), 44: s(0.69)}                                 # ortalama geçer, 3'te 1 tohum
    assert D.kopya_hukmu({"A": taban, "B": taban, "C": tek, "D": taban})["deftere_giren"] == []
    assert D.kopya_hukmu({"A": taban, "C": {42: s(0.9)}})["deftere_giren"] is None   # eksik koşu → hüküm yok


def test_karne_durust_kopya_kurali_gecti_ve_a_kolu_t11_imzasini_tasiyor():
    k = json.loads(KARNE.read_text(encoding="utf-8"))
    o, h = k["kopya"]["ozet"], k["kopya"]["hukum"]
    assert all(o[kol]["n"] == 3 for kol in "ABCD")
    assert h == D.kopya_hukmu({kol: {int(t): r for t, r in rs.items()} for kol, rs in k["kopya"]["kosular"].items()})
    assert h["C_A"]["gecti"] and h["C_A"]["pozitif"] == 3 and h["deftere_giren"] == ["olcek_gomme_std", "lr_gomme"]
    # A kolu (olduğu gibi) T11'in imzası: sıralama var, ham olasılık sabit tahminle aynı, yayılım ~1e-4
    assert 0.69 < o["A"]["auc"] < 0.73 and abs(o["A"]["bss"]) < 0.005 and o["A"]["p_std"] < 1e-3
    assert o["C"]["bss"] > 0.10 and o["C"]["p_std"] > 100 * o["A"]["p_std"]      # düzeltmeyle ham olasılık kullanılabilir
    assert o["C"]["platt_2yari_bss"] < 0.189                                      # cetvel LR'yi GEÇMEDİ — saklanmaz
    assert "tam 27B koşusu değildir" in k["sinir"]
    t = k["token"]["kollar"]
    assert k["token"]["d"] == 2048 and k["token"]["olcek_kimlikleri"] == [0]      # bütün özellikler aynı ölçek kimliği
    assert t["oldugu_gibi"]["ortak_sabit_pay"] > 0.99 and t["oldugu_gibi"]["ornege_bagli_pay"] < 5e-4
    assert t["olcek_gommesi_0.02"]["ornege_bagli_pay"] > 100 * t["oldugu_gibi"]["ornege_bagli_pay"]
    assert t["oldugu_gibi"]["dengesiz_yol"] and t["olcek_gommesi_0.02"]["dengesiz_yol"]   # iki kolda da kural
    g = k["gonderim"]["satirlar"]
    assert all(r["geri_hizlanma"] > 5 and r["max_fark"] < 1e-5 and r["dolgu_orani"] > 4 for r in g)
    assert g[-1]["eski"]["geri_ms"] / g[0]["eski"]["geri_ms"] > 8                 # eski yol tensör boyutuyla büyür


def test_on_kayit_ve_sonuc_kaynakta():
    kaynak = Path(D.__file__).read_text(encoding="utf-8")
    for parca in ("ÖN-KAYIT — kopya deneyi (2026-11-10 08:56", "hiçbir TAM koşusu görülmeden", "KOPYA SONUCU (koşudan sonra): KURAL GEÇTİ",
                  "bu bir 27B ölçümü DEĞİLDİR"):
        assert parca in kaynak, parca
    assert D.KOLLAR == {"A": (None, 3.125e-5), "B": (0.02, 3.125e-5), "C": (0.02, 1e-3), "D": (None, 1e-3)}
    assert (D.KURAL_AUC, D.KURAL_TOHUM) == (0.010, 2)


def test_defter_tur119_duzeltmelerini_tasir_ve_ayar_hucresi_calisir():
    kod = [c for t, c in C.DEFTER_HUCRELERI if t == "code"]
    ns: dict = {}
    exec(kod[0], ns)                                                               # ayar hücresi geçerli Python
    assert ns["EK"] == "--lr-gomme 0.001 --olcek-gomme-std 0.02 --dogrulama-orani 0.1"
    kosu = next(c for c in kod if "--asama kosu" in c)
    assert kosu.rstrip().endswith("{EK}") and "--amp" not in kosu                  # fp32: amp bayrağı verilmez
    a = C.ayristirici().parse_args(["--asama", "kosu", "--kayit-dizini", "x", *ns["EK"].split()])
    assert (a.lr_gomme, a.olcek_gomme_std, a.dogrulama_orani, a.amp) == (0.001, 0.02, 0.1, 0)
    ns2: dict = {}
    exec(kod[0].replace("LR_GOMME = 0.001", "LR_GOMME = None").replace("OLCEK_GOMME = 0.02", "OLCEK_GOMME = None")
         .replace("DOGRULAMA = 0.1", "DOGRULAMA = 0"), ns2)
    assert ns2["EK"] == ""                                                         # eski reçeteye dönüş yolu açık
    md = "".join(c for t, c in C.DEFTER_HUCRELERI if t == "markdown")
    assert "henüz ÖLÇÜLMEDİ" in md and "tanı kopyasında" in md                     # 27B'de doğrulanmadığı saklanmaz


# --------------------------------------------------------------------------- mutasyondan kaçanların kapıları
def _tampon_sayaci(monkeypatch) -> list[tuple[int, int]]:
    cagri: list[tuple[int, int]] = []
    orj = neural._grup_swiglu

    def say(gx, buf, *w):
        cagri.append((int(buf.shape[0]), int(buf.shape[1])))
        return orj(gx, buf, *w)

    monkeypatch.setattr(neural, "_grup_swiglu", say)
    return cagri


def test_katman_sinirlari_ve_uzman_kumeleri_tam_olarak_beklenen(monkeypatch):
    """Yükü elle kurulmuş atama: uzman 0 → 200, uzman 1..5 → 40'ar (ortalama 12,5; g = 25). Katmanlar [0,25) 32 uzman,
    [25,50) yükü 25'i aşan 6 uzman, [50,100) ve [100,200) yalnız uzman 0. Her katmana gereğinden çok uzman sokmak ya da
    katmanları ikiye katlamadan tek parçada bitirmek dolguyu büyütür — sonuç aynı kalsa da."""
    lst, grp = _cift(32)
    n = 200
    ti = torch.stack([torch.zeros(n, dtype=torch.long), 1 + torch.arange(n) // 40], 1)
    tp = torch.full((n, 2), 0.5)
    x = torch.randn(n, 10, generator=torch.Generator().manual_seed(4))
    cagri = _tampon_sayaci(monkeypatch)
    b = neural._dispatch_grouped(x, ti, tp, grp, torch.zeros(n, 10))
    assert cagri == [(32, 25), (6, 25), (1, 50), (1, 100)]
    assert sum(e * c for e, c in cagri) <= 4 * ti.numel()
    assert torch.allclose(neural._dispatch_sorted(x, ti, tp, lst, torch.zeros(n, 10)), b, atol=1e-5)


def test_dolgu_orani_esigin_altindaysa_tek_tampon(monkeypatch):
    """Dolgu oranı 3 (eşik 4): ortalamanın 2 katını aşan yük olsa da TEK tampon — eşik sessizce düşürülmesin."""
    _, grp = _cift(8)
    ti = torch.cat([torch.zeros(30, dtype=torch.long), 1 + torch.arange(50) % 7]).unsqueeze(1)
    tp = torch.ones(80, 1)
    c = torch.bincount(ti.reshape(-1), minlength=8)
    assert 2 * 80 < 8 * int(c.max()) <= neural._GROUPED_PAD_MAX * 80
    cagri = _tampon_sayaci(monkeypatch)
    neural._dispatch_grouped(torch.randn(80, 10), ti, tp, grp, torch.zeros(80, 10))
    assert cagri == [(8, 30)]


def test_tahmin_sinif_1_olasiligidir():
    m = _model()
    m.eval()
    X = torch.randn(12, len(NAMES), generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        beklenen = torch.softmax(m(X)["direction"].double(), -1)[:, 1].numpy()
    p = C.tahmin(m, X.numpy(), CPU)
    assert np.allclose(p, beklenen, atol=1e-12) and not np.allclose(p, 1.0 - beklenen, atol=1e-6)
