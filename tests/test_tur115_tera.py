"""Tur-115 — en büyük model TERA (≈27 milyar): gruplu uzmanlar, gruplu gönderim, sayım/merdiven,
öneri ve küçültülmüş TERA ile uçtan uca eğitim/kaydet/yükle.

27 milyarlık gerçek yapılandırma YALNIZ `meta` aygıtında sayılır; eğitim testleri küçük TERA ile.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from nihai.ai import models, neural

TORCH = pytest.mark.skipif(not neural.TORCH_AVAILABLE, reason="torch yok")
torch = neural.torch
REPO = Path(__file__).resolve().parents[1]
NAMES = ["h_a", "d_b", "w_c", "x", "h_e", "d_f"]
MINI = dict(d_model=16, n_blocks=2, n_heads=2, expert_ffn=8, n_routed=12, top_k=4,
            shared_ffn=16, fusion_hidden=32)


@pytest.fixture()
def mini_tera(monkeypatch):
    orj = neural._build_torch_model

    def sarili(tier, names, seed, extra_heads=None, **ov):
        if tier == "quant_transformer_tera":
            ov = {**MINI, **ov}
        return orj(tier, names, seed, extra_heads, **ov)

    monkeypatch.setattr(neural, "_build_torch_model", sarili)


def _veri(n: int = 256, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, len(NAMES)))
    y = ((X[:, 0] * X[:, 1] + 0.7 * X[:, 2]) > 0).astype(float)
    return X, y


# ---------------------------------------------------------------------------
# 1. Kapasite — TERA
# ---------------------------------------------------------------------------
@TORCH
def test_tera_param_sozlesmesi():
    p8 = neural.theoretical_param_count("quant_transformer_tera", 8)
    p96 = neural.theoretical_param_count("quant_transformer_tera", 96)
    g8 = neural.theoretical_param_count("quant_transformer_giga", 8)
    assert p8 is not None and p96 is not None and g8 is not None
    assert p8 >= 25_000_000_000 and 4.5 <= p8 / g8 <= 6.0
    assert p96 == 27_206_798_106                    # ÖLÇÜLDÜ (Tur-115 raporu §2)
    assert 0 < p96 - p8 < 20_000_000


@TORCH
def test_tera_aktif_param_ve_seyreklik():
    tot = neural.theoretical_param_count("quant_transformer_tera", 96)
    act = neural.active_param_count("quant_transformer_tera", 96)
    assert act == 2_217_921_306
    per_expert = 3 * 2048 * 512 + 2 * 512 + 2048     # gruplu yerleşimde de aynı sayı
    assert tot - act == 32 * (256 - 8) * per_expert
    assert 11.0 <= tot / act <= 14.0


@TORCH
def test_tera_varsayilanlari_ve_giga_gruplusuz():
    t = inspect.signature(neural.QuantTransformerTera.__init__).parameters
    g = inspect.signature(neural.QuantTransformerGiga.__init__).parameters
    assert t["grouped_experts"].default is True and g["grouped_experts"].default is False
    assert t["n_routed"].default == 256 and t["top_k"].default == 8
    assert t["d_model"].default == 2048 and t["n_blocks"].default == 32
    assert t["fusion_hidden"].default == 4096


@TORCH
def test_giga_semasi_tur115_ile_degismedi():
    """`fusion_hidden`/`grouped_experts` eklentileri GIGA'nın (Tur-114 son hâli) şemasını bozmaz.
    Not: Tur-114'ün ilk taban özeti (51d9fed…) GIGA varsayılanı henüz "bias" iken alınmıştı;
    H2 kararıyla "loss"a dönünce `router_bias` tamponları şemadan çıktı. Bu özet o son hâlindir
    (18.839 anahtar, `router_bias` yok); sayım kilidi ayrıca `test_giga_param_sozlesmesi`nde."""
    with torch.device("meta"):
        m = neural._build_torch_model("quant_transformer_giga", [f"f{i}" for i in range(8)], 42)
    keys = [(k, tuple(v.shape)) for k, v in m.state_dict().items()]
    assert hashlib.sha256(json.dumps(keys).encode()).hexdigest() == (
        "a2133b580fcff63a48624f52e3b5adc3460e94018698078623e0cff30de9cb13")


@TORCH
def test_gruplu_yerlesim_modul_ve_anahtar_sayisini_coker():
    with torch.device("meta"):
        t = neural._tier_class("quant_transformer_tera")([f"f{i}" for i in range(8)])
    assert sum(1 for _ in t.modules()) < 1000           # GIGA: 15.826 modül
    assert len(t.state_dict()) < 1000                     # GIGA: 18.839 anahtar


def test_recommend_tier_tera_esigi_ve_oneri():
    if not neural.TORCH_AVAILABLE:
        pytest.skip("torch yok")
    assert models.recommend_tier(350_000_000, 96, allow_neural=True) == "quant_transformer_tera"
    assert models.recommend_tier(349_999_999, 96, allow_neural=True) == "quant_transformer_giga"
    assert models.recommend_tier(350_000_000, 96) == "mlp"
    # Tur-120: PETA eklendi — TERA sondan ikinci, PETA son
    assert models.NEURAL_TIERS == neural.NEURAL_TIERS and models.NEURAL_TIERS[-2] == "quant_transformer_tera"
    assert models.NEURAL_TIERS[-1] == "quant_transformer_peta"
    assert neural.onerilen_recete("quant_transformer_tera")["optimizer_name"] == "factored_momentum"


# ---------------------------------------------------------------------------
# 2. Gruplu uzmanlar — liste sürümüyle eşdeğerlik
# ---------------------------------------------------------------------------
def _cift(n_exp: int, d: int = 10, h: int = 6, seed: int = 0):
    torch.manual_seed(seed)
    lst = torch.nn.ModuleList([neural._SwiGLU(d, h, 0.0) for _ in range(n_exp)])
    grp = neural._GroupedSwiGLU(n_exp, d, h, 0.0).from_experts(lst)
    return lst, grp


def _yonlendirme(n_tok: int, n_exp: int, k: int, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    probs = torch.softmax(torch.randn(n_tok, n_exp, generator=g), dim=-1)
    tp, ti = torch.topk(probs, k, dim=-1)
    return ti, tp / tp.sum(-1, keepdim=True)


@TORCH
@pytest.mark.parametrize("n_exp,k,n_tok", [(8, 2, 50), (16, 8, 120), (5, 1, 7), (12, 4, 1)])
def test_gruplu_gonderim_liste_ile_esdeger_cikti_ve_gradyan(n_exp, k, n_tok):
    lst, grp = _cift(n_exp)
    ti, tp = _yonlendirme(n_tok, n_exp, k)
    x1 = torch.randn(n_tok, 10, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    a = neural._dispatch_sorted(x1, ti, tp, lst, torch.zeros(n_tok, 10))
    b = neural._dispatch_grouped(x2, ti, tp, grp, torch.zeros(n_tok, 10))
    assert torch.allclose(a, b, atol=1e-5)
    (a ** 2).sum().backward()
    (b ** 2).sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5)
    for i, ex in enumerate(lst):
        if ex.gate.weight.grad is None:                   # o uzmana token düşmedi
            assert float(grp.w_gate.grad[i].abs().sum()) == 0.0
            continue
        assert torch.allclose(ex.gate.weight.grad.t(), grp.w_gate.grad[i], atol=1e-5)
        assert torch.allclose(ex.down.bias.grad, grp.b_down.grad[i], atol=1e-5)


@TORCH
def test_gruplu_dengesiz_atamada_katmanli_yol_ayni_sonuc(monkeypatch):
    """Tek uzmana yığılmada dolgu tamponu E·N·d'ye patlamasın: KATMANLI tampon — sonuç aynı. (Tur-119: eski dilimli yol
    uzman başına `w[e]` seçiyordu; geri geçişi O(aktif uzman × tensör) idi → yerini katmanlı tampon aldı.)"""
    lst, grp = _cift(32)
    n = 64
    ti = torch.stack([torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.long)], 1)
    tp = torch.full((n, 2), 0.5)
    x = torch.randn(n, 10)
    tamponlar: list[tuple[int, int]] = []
    orj = neural._grup_swiglu

    def say(gx, buf, *w):
        tamponlar.append((int(buf.shape[0]), int(buf.shape[1])))
        return orj(gx, buf, *w)

    monkeypatch.setattr(neural, "_grup_swiglu", say)
    a = neural._dispatch_sorted(x, ti, tp, lst, torch.zeros(n, 10))
    b = neural._dispatch_grouped(x, ti, tp, grp, torch.zeros(n, 10))
    assert torch.allclose(a, b, atol=1e-5)
    m = n * 2
    assert len(tamponlar) > 1 and tamponlar[0][0] == 32          # ilk katman: tüm uzmanlar
    assert all(e == 2 for e, _ in tamponlar[1:])                 # sonraki katmanlar: yalnız yüklü iki uzman
    assert sum(e * c for e, c in tamponlar) <= 4 * m             # toplam dolgulu yuva sınırı
    assert max(e * c for e, c in tamponlar) < 32 * n             # E·kapasite'lik tek tampon KURULMADI
    ti2, tp2 = _yonlendirme(n, 32, 4)                      # dengeli → tek tampon
    tamponlar.clear()
    neural._dispatch_grouped(x, ti2, tp2, grp, torch.zeros(n, 10))
    assert len(tamponlar) == 1 and tamponlar[0][0] == 32


@TORCH
def test_gruplu_ilklendirme_dagilimi_linear_ile_ayni():
    torch.manual_seed(0)
    g = neural._GroupedSwiGLU(64, 256, 128, 0.0)
    for w, fan_in in ((g.w_gate, 256), (g.w_down, 128), (g.b_up, 256)):
        bound = 1.0 / fan_in ** 0.5
        assert float(w.abs().max()) <= bound + 1e-7
        assert abs(float(w.std()) - bound / 3 ** 0.5) < 0.05 * bound   # U(−b,b) std = b/√3


@TORCH
def test_per_expert_sayimi_iki_yerlesimde_ayni():
    a = neural._FineGrainedMoEFFN(16, 8, 6, 2, 8, 0.0)
    b = neural._FineGrainedMoEFFN(16, 8, 6, 2, 8, 0.0, grouped_experts=True)
    assert neural._per_expert_numel(a) == neural._per_expert_numel(b) == 3 * 16 * 8 + 2 * 8 + 16
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())


# ---------------------------------------------------------------------------
# 3. Küçük TERA ile uçtan uca
# ---------------------------------------------------------------------------
@TORCH
def test_kucuk_tera_egitim_kayit_yukleme_ve_teshis(tmp_path, mini_tera):
    X, y = _veri(256)
    nc = neural.NeuralCapacity("quant_transformer_tera", NAMES, seed=3)
    nc.fit(X, y, max_epochs=2, batch_size=64, **neural.onerilen_recete("quant_transformer_tera"))
    m = nc.meta()
    assert m["recipe"]["optimizer"] == "factored_momentum" and m["govde"]["kod"] in ("ACIK", "KAPALI")
    assert nc.predict_evidential(X[:3]) is not None and nc.predict_vol_quantiles(X[:2]).shape == (2, 5)
    st = neural.moe_routing_stats(nc, X[:64])
    assert st is not None and st["n_experts"] == MINI["n_routed"]
    nc.save(tmp_path / "t")
    nc2 = neural.NeuralCapacity.load(tmp_path / "t")
    assert nc2 is not None
    assert any(k.endswith("experts.w_gate") for k in nc2._model.state_dict())
    assert np.array_equal(nc2.predict_proba(X[:40]), nc.predict_proba(X[:40]))


@TORCH
def test_giga_gruplu_opt_in_calisir():
    m = neural._build_torch_model("quant_transformer_giga", NAMES, 1, None, d_model=16,
                                  n_blocks=1, n_heads=2, expert_ffn=8, n_routed=8, top_k=4,
                                  shared_ffn=8, grouped_experts=True)
    out = m(torch.randn(5, len(NAMES)))
    assert out["direction"].shape == (5, 2)
    assert isinstance(m.blocks[0].ffn.experts, neural._GroupedSwiGLU)


def test_tur115_on_kayit_metni_sabit():
    s = (REPO / "research" / "tur115_tera.py").read_text(encoding="utf-8")
    for parca in ("ÖN-KAYIT", "TOHUMLAR = (51, 52, 53)", "a5 - a0 >= 0.05", "abs(a5 - a2) <= 0.02",
                  "ensure_utf8_stdout()"):
        assert parca in s, parca


@TORCH
def test_factored_momentum_aygiti_ayri_tutulabilir_ayni_sonuc():
    """Tur-116: CPU'daki dev modelin momentumu VRAM'de tutulabilir; sonuç aygıttan bağımsız."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA yok")
    sonuc = []
    for md in (None, "cuda"):
        torch.manual_seed(0)
        p = torch.nn.Parameter(torch.randn(6, 5))
        o = neural._FactoredAbs([p], lr=1e-2, beta1=0.9, momentum_device=md)
        for i in range(3):
            p.grad = torch.full((6, 5), 0.1 * (i + 1))
            o.step()
        assert o.state[p]["exp_avg"].device.type == ("cuda" if md else "cpu")
        assert p.device.type == "cpu"
        sonuc.append(p.detach().clone())
    assert torch.allclose(sonuc[0], sonuc[1], atol=1e-6)


def test_tur116_tam_mega_on_kayit_metni_sabit():
    """Tur-116: tam boyutlu 2B MEGA eğitiminin ön-kayıtlı kapısı betikte sabit (sonradan oynanmasın)."""
    s = (REPO / "research" / "tur116_mega_tam.py").read_text(encoding="utf-8")
    for parca in ("ÖN-KAYIT — H9", 'TIER = "quant_transformer_mega"', 'RECETELER = {"A": "adafactor", "B": "factored_momentum", "C": "factored_momentum"}',
                  'RECETE_LR = {"A": 1e-3, "B": 1e-3, "C": 1e-4}', "İKİNCİ ÖN-KAYIT — H9b",
                  'sc["auc"] - sa["auc"] >= 0.05 and sc["kod"] == "ACIK"',
                  'sb["auc"] - sa["auc"] >= 0.05', 'sb["kod"] == "ACIK"', 'sa["kod"] == "KAPALI"',
                  "register_post_accumulate_grad_hook", "ensure_utf8_stdout()"):
        assert parca in s, parca


@TORCH
@pytest.mark.parametrize("shape", [(7, 5), (9,), (3, 4, 6)])
def test_goreli_adim_kipi_torch_adafactor_ile_esdeger(shape):
    """Tur-116b: eski reçete ile yeni reçete AYNI kod yolunda kıyaslanabilsin diye `_FactoredAbs`
    göreli adım kipi PyTorch Adafactor'ün güncellemesini yeniden üretir."""
    torch.manual_seed(0)
    a = torch.nn.Parameter(torch.randn(*shape) * 0.05)
    b = torch.nn.Parameter(a.detach().clone())
    oa = torch.optim.Adafactor([a], lr=1e-2, weight_decay=0.0)
    ob = neural._FactoredAbs([b], lr=1e-2, relative_step=True)
    for _ in range(6):
        g = torch.randn(*shape)
        a.grad, b.grad = g.clone(), g.clone()
        oa.step()
        ob.step()
    assert torch.allclose(a.detach(), b.detach(), atol=1e-6)


@TORCH
def test_olasiliksal_bf16_yuvarlama_beklenen_degeri_korur():
    x = torch.full((200_000,), 1.0 + 1e-3)
    y = neural._olasiliksal_bf16(x, torch.Generator().manual_seed(1)).float()
    assert float(x.to(torch.bfloat16).float()[0]) == 1.0          # en-yakına yuvarlama güncellemeyi siler
    assert abs(float(y.mean()) - (1.0 + 1e-3)) < 5e-5               # olasılıksal: beklenen değer korunur
    assert set(torch.unique(y).tolist()) <= {1.0, 1.0078125}         # yalnız iki komşu bf16 değeri


@TORCH
def test_bf16_agirlikta_kucuk_guncelleme_kaybolmaz_ve_deterministik():
    sonuc = []
    for _ in range(2):
        p = torch.nn.Parameter(torch.full((64, 64), 0.5, dtype=torch.bfloat16))
        o = neural._FactoredAbs([p], lr=1e-4, seed=3)
        for _ in range(50):
            p.grad = torch.full((64, 64), 1.0, dtype=torch.bfloat16)
            o.step()
        sonuc.append(p.detach().float().clone())
    # 50 × 1e-4 = 5e-3 düşüş beklenir; en-yakına yuvarlamada her adım 0,5'te kalırdı.
    assert abs(float(sonuc[0].mean()) - (0.5 - 5e-3)) < 5e-4
    assert torch.equal(sonuc[0], sonuc[1])


def test_h10_on_kayit_metni_sabit():
    s = (REPO / "research" / "tur116_mega_tam.py").read_text(encoding="utf-8")
    for parca in ("ÜÇÜNCÜ ÖN-KAYIT — H10", "H10_EPOK = 10", '"lr": 3e-4', '"warmup_adim": 94',
                  's2c["auc"] - s2a["auc"] >= 0.05 and s2c["kod"] == "ACIK"'):
        assert parca in s, parca
