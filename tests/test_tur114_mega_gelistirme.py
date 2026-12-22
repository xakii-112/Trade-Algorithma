"""Tur-114 — 2B'lik MEGA'nın geliştirilmesi: GIGA basamağı (5,1 milyar), hibrit optimizatör,
gövde açıklık ölçümü, yardımcı-kayıpsız yük dengeleme, sıralı MoE gönderimi, gradyan
noktalama, aktif parametre sayımı ve MoE-XL'in ek başlıkları yutan kopya forward'u.

Gerçek ölçekler (2,01 / 5,1 milyar) YALNIZ `meta` aygıtında sayılır; eğitim içeren testler
GIGA sınıfının küçültülmüş örneğiyle koşar (kod yolu aynı).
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

MINI = dict(d_model=16, n_blocks=2, n_heads=2, expert_ffn=8, n_routed=8, top_k=4, shared_ffn=16)
NAMES = ["h_a", "d_b", "w_c", "x", "h_e", "d_f"]

# Tur-114 öncesi (kod değişmeden) ölçülen state_dict anahtar+şekil özetleri (f=8, meta aygıt).
TABAN_SHA = {
    "deep_mlp": "1cf7fc5f2eea02505ff766840ed0e9f0def57bf6da49458d6e1e9ec3d96bbee3",
    "quant_transformer": "45ed2043f94dd4ce77e3fde16623dfa97af337c3bd4e49f219907b23fabd34ad",
    "quant_transformer_xl": "2a03de53f7643265d8eb520f81112ee8bb5433eb04ec2a46f0446c8d629b02b9",
    "quant_transformer_moe": "3f0ba8bbe40d65ca8a109040e94239fb0ed36558fb3e84f1c58049fef8097c0a",
    "quant_transformer_moe_xl": "5262d5f8c0b2b9ea01caf9e6874040def96b900979ce632520fb63de10572781",
    "quant_transformer_ultra": "3e71ad92fb3196fddae671b0d161e2f1f3e5f08549d0e5429ac71cba1a7fb524",
    "quant_transformer_mega": "7d1c1de97a851da2fe9b92d16d6eaae6cb4f6ec723901ac2b9e29f54fa0a3c47",
}


def _src() -> str:
    return (REPO / "nihai" / "ai" / "neural.py").read_text(encoding="utf-8").replace("\r\n", "\n")


@pytest.fixture()
def mini_giga(monkeypatch):
    """`_build_torch_model`'i GIGA için küçültülmüş sabitlerle sarar (NeuralCapacity yolu)."""
    orj = neural._build_torch_model

    def sarili(tier, names, seed, extra_heads=None, **ov):
        if tier == "quant_transformer_giga":
            ov = {**MINI, **ov}
        return orj(tier, names, seed, extra_heads, **ov)

    monkeypatch.setattr(neural, "_build_torch_model", sarili)
    return sarili


@pytest.fixture()
def mini_giga_bias(monkeypatch):
    """`mini_giga` + opt-in yardımcı-kayıpsız dengeleme (H2 sonrası varsayılan değil)."""
    orj = neural._build_torch_model

    def sarili(tier, names, seed, extra_heads=None, **ov):
        if tier == "quant_transformer_giga":
            ov = {**MINI, "router_balance": "bias", **ov}
        return orj(tier, names, seed, extra_heads, **ov)

    monkeypatch.setattr(neural, "_build_torch_model", sarili)
    return sarili


def _veri(n: int = 512, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, len(NAMES)))
    y = ((X[:, 0] * X[:, 1] + 0.7 * X[:, 2] + 0.3 * rng.standard_normal(n)) > 0).astype(float)
    return X, y


# ---------------------------------------------------------------------------
# 1. Kapasite — GIGA basamağı, aktif parametre, eski basamakların bit-denkliği
# ---------------------------------------------------------------------------
@TORCH
def test_giga_param_sozlesmesi():
    """v10: GIGA ≥ 4,8 milyar, MEGA'nın 2,3–3,0 katı; taban `n_features`'tan bağımsız."""
    p8 = neural.theoretical_param_count("quant_transformer_giga", 8)
    p96 = neural.theoretical_param_count("quant_transformer_giga", 96)
    pm = neural.theoretical_param_count("quant_transformer_mega", 8)
    assert p8 is not None and p96 is not None and pm is not None
    assert p8 >= 4_800_000_000
    assert 2.3 <= p8 / pm <= 3.0
    assert p96 == 5_106_685_850          # ÖLÇÜLDÜ (Tur-114 raporu §2)
    assert 0 < p96 - p8 < 10_000_000     # fark yalnız tokenizer/konum gömmesi


@TORCH
def test_aktif_param_tur35_36_elle_hesaplarla_ayni():
    """`active_param_count` Tur-35/36 raporlarının elle hesapladığı sayıları üretmeli."""
    assert neural.active_param_count("quant_transformer_ultra", 96) == 98_482_456
    assert neural.active_param_count("quant_transformer_mega", 96) == 171_340_122
    # Yoğun basamaklarda aktif = toplam.
    for t in ("deep_mlp", "quant_transformer", "quant_transformer_xl"):
        assert neural.active_param_count(t, 12) == neural.theoretical_param_count(t, 12)


@TORCH
def test_giga_aktif_param_ve_seyreklik():
    tot = neural.theoretical_param_count("quant_transformer_giga", 96)
    act = neural.active_param_count("quant_transformer_giga", 96)
    per_expert = 3 * 1024 * 512 + 2 * 512 + 1024        # SwiGLU gate+up+down (+sapmalar)
    assert tot - act == 24 * (128 - 4) * per_expert
    assert 10.0 <= tot / act <= 14.0                     # MEGA 11,76×


def test_aktif_param_hata_sozlesmesi():
    with pytest.raises(ValueError):
        neural.active_param_count("yok_boyle", 8)
    with pytest.raises(ValueError):
        neural.active_param_count("quant_transformer_mega", 0)


@TORCH
@pytest.mark.parametrize("tier", sorted(TABAN_SHA))
def test_eski_basamaklarin_state_dict_semasi_bit_denk(tier):
    """Tur-114 eklentilerinin HİÇBİRİ eski basamağın anahtar/şekil şemasını değiştirmez
    (kayıtlı canlı artefaktlar — 282M dahil — yüklenmeye devam eder)."""
    with torch.device("meta"):
        m = neural._build_torch_model(tier, [f"f{i}" for i in range(8)], 42)
    keys = [(k, tuple(v.shape)) for k, v in m.state_dict().items()]
    assert hashlib.sha256(json.dumps(keys).encode()).hexdigest() == TABAN_SHA[tier]


def test_recommend_tier_giga_esigi():
    if not neural.TORCH_AVAILABLE:
        pytest.skip("torch yok")
    assert models.recommend_tier(66_000_000, 96, allow_neural=True) == "quant_transformer_giga"
    assert models.recommend_tier(65_999_999, 96, allow_neural=True) == "quant_transformer_mega"
    assert models.recommend_tier(66_000_000, 96) == "mlp"
    assert models.NEURAL_TIERS == neural.NEURAL_TIERS


@TORCH
def test_param_ladder_raporu_giga_satiri():
    rows = models.param_ladder_report(n_features=8, include_neural=True)
    giga = [r for r in rows if r["tier"] == "quant_transformer_giga"]
    assert len(giga) == 1 and giga[0]["param_count"] >= 4_800_000_000


# ---------------------------------------------------------------------------
# 2. Sıralı MoE gönderimi — eski döngüyle BİT-DENK
# ---------------------------------------------------------------------------
def _eski_gonderim(flat, top_i, top_p, experts, out):
    for e in range(len(experts)):
        hit = top_i == e
        if not bool(hit.any()):
            continue
        idx, kpos = hit.nonzero(as_tuple=True)
        out.index_add_(0, idx, (experts[e](flat[idx]) * top_p[idx, kpos].unsqueeze(-1)).to(out.dtype))
    return out


@TORCH
@pytest.mark.parametrize("n_exp,k,n_tok", [(8, 2, 37), (16, 4, 200), (5, 1, 9), (6, 6, 11)])
def test_sirali_gonderim_eski_ile_bit_denk(n_exp, k, n_tok):
    torch.manual_seed(n_exp * 100 + k)
    experts = torch.nn.ModuleList([neural._SwiGLU(12, 8, 0.0) for _ in range(n_exp)])
    x1 = torch.randn(n_tok, 12, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    probs = torch.softmax(torch.randn(n_tok, n_exp), dim=-1)
    tp, ti = torch.topk(probs, k, dim=-1)
    tp = tp / tp.sum(-1, keepdim=True)
    a = _eski_gonderim(x1, ti, tp, experts, torch.zeros(n_tok, 12))
    ga = torch.autograd.grad(a.sum(), [x1, *experts.parameters()], allow_unused=True)
    b = neural._dispatch_sorted(x2, ti, tp, experts, torch.zeros(n_tok, 12))
    gb = torch.autograd.grad(b.sum(), [x2, *experts.parameters()], allow_unused=True)
    assert torch.equal(a, b)
    for u, v in zip(ga, gb, strict=True):
        assert (u is None and v is None) or torch.equal(u, v)


def test_eski_gonderim_deseni_kaynakta_yok():
    """Regresyon kapısı: uzman başına maske taraması + eşitleme geri gelmesin."""
    s = _src()
    assert "hit = top_i == e" not in s
    assert "if not bool(hit.any()):" not in s


# ---------------------------------------------------------------------------
# 3. MoE-XL kopya forward'u (BULGU-114-3)
# ---------------------------------------------------------------------------
def _eski_moexl_forward(self, x):
    """Tur-34..113 `QuantTransformerMoEXL.forward` kopyası (karşılaştırma için)."""
    b = x.shape[0]
    tok = self.tokenizer(x)
    seq = torch.cat([self.cls_token.expand(b, -1, -1), self.scale_tokens.expand(b, -1, -1), tok],
                    dim=1) + self.pos_embed
    balance = torch.zeros((), dtype=seq.dtype)
    zloss = torch.zeros((), dtype=seq.dtype)
    for block in self.blocks:
        seq = block(seq)
        balance = balance + block.ffn.balance_loss
        zloss = zloss + block.ffn.z_loss
    seq = self.final_norm(seq)
    rep = seq[:, 0] + self.fusion(seq[:, 1:4].reshape(b, -1))
    n = max(1, len(self.blocks))
    return {"direction": self.direction_head(rep) / torch.exp(self.log_temperature),
            "magnitude": self.magnitude_head(rep), "vol": self.vol_head(rep),
            "regime": self.regime_head(rep), "probe1": self.probe_head1(rep),
            "probe2": self.probe_head2(rep), "moe_balance": balance / n, "moe_zloss": zloss / n}


@TORCH
def test_moexl_varsayilan_cikti_eski_forward_ile_bit_denk():
    m = neural._build_torch_model("quant_transformer_moe_xl", NAMES, 3, None, d_model=16,
                                  n_blocks=2, n_heads=2, expert_ffn=8, n_routed=6, shared_ffn=8)
    x = torch.randn(9, len(NAMES))
    m.train()
    torch.manual_seed(1)
    yeni = m(x)
    torch.manual_seed(1)
    eski = _eski_moexl_forward(m, x)
    assert set(yeni) == set(eski)
    for k in eski:
        assert torch.equal(yeni[k], eski[k]), k


@TORCH
def test_moexl_ek_basliklar_artik_ciktiya_giriyor():
    m = neural._build_torch_model("quant_transformer_moe_xl", NAMES, 3, ("vol_q", "dir_evid"),
                                  d_model=16, n_blocks=1, n_heads=2, expert_ffn=8, n_routed=4,
                                  shared_ffn=8)
    out = m(torch.randn(4, len(NAMES)))
    assert out["vol_q"].shape == (4, len(neural.VOL_QUANTILES))
    assert out["dir_evid"].shape == (4, 2) and bool((out["dir_evid"] >= 1.0).all())


def test_moexl_sinifinda_kopya_forward_yok():
    if not neural.TORCH_AVAILABLE:
        pytest.skip("torch yok")
    assert "def forward" not in inspect.getsource(neural.QuantTransformerMoEXL)


def test_blok_cift_return_kaldirildi():
    s = _src()
    satir = "            return x + self.dp2(self.ls2(self.ffn(self.norm2(x))))\n"
    assert satir + satir not in s


# ---------------------------------------------------------------------------
# 4. Yardımcı-kayıpsız yük dengeleme
# ---------------------------------------------------------------------------
@TORCH
def test_bias_kipi_tamponlari_ve_loss_kipi_bos():
    f_b = neural._FineGrainedMoEFFN(8, 4, 6, 2, 4, 0.0, router_balance="bias")
    f_l = neural._FineGrainedMoEFFN(8, 4, 6, 2, 4, 0.0)
    assert "router_bias" in f_b.state_dict() and "load_acc" not in f_b.state_dict()
    assert not any("router_bias" in k or "load_acc" in k for k in f_l.state_dict())
    with pytest.raises(ValueError):
        neural._FineGrainedMoEFFN(8, 4, 6, 2, 4, 0.0, router_balance="yok")


@TORCH
def test_bias_sayaci_yalniz_egitimde_birikir_ve_isaret_kurali():
    torch.manual_seed(0)
    f = neural._FineGrainedMoEFFN(8, 4, 6, 2, 4, 0.0, router_balance="bias")
    x = torch.randn(50, 8)
    f.eval()
    f(x)
    assert float(f.load_acc.sum()) == 0.0               # değerlendirme sapmayı kaydıramaz
    f.train()
    f(x)
    assert float(f.load_acc.sum()) == 50 * 2            # TÜM top-k seçimleri sayılır
    load = f.load_acc.clone()
    eski = f.router_bias.clone()
    assert neural.router_bias_step(f, rate=0.5) == 1
    adim = f.router_bias - eski
    assert torch.equal(adim, 0.5 * torch.sign(load.mean() - load))
    assert float(f.load_acc.abs().sum()) == 0.0          # sayaç sıfırlandı
    assert neural.router_bias_step(neural._FineGrainedMoEFFN(8, 4, 6, 2, 4, 0.0)) == 0


@TORCH
def test_bias_secimi_kaydirir_harman_agirligi_sapmasiz():
    torch.manual_seed(1)
    f = neural._FineGrainedMoEFFN(8, 4, 6, 2, 4, 0.0, router_balance="bias").eval()
    x = torch.randn(20, 8)
    with torch.no_grad():
        f.router_bias.zero_()
        f.router_bias[5] = 100.0                         # uzman 5 her token'da seçilir
        f.record_routing = True
        out = f(x)
    assert bool((f.last_top1 == 5).all())
    # Harman ağırlığı SAPMASIZ olasılıktan: elle kurulan çıktıyla aynı.
    with torch.no_grad():
        logits = f.router(x)
        probs = torch.softmax(logits, -1)
        ti = torch.topk(logits + f.router_bias, 2, -1).indices
        tp = probs.gather(1, ti)
        tp = tp / tp.sum(-1, keepdim=True)
        beklenen = neural._dispatch_sorted(x, ti, tp, f.experts, f.shared(x))
    assert torch.equal(out, beklenen)


@TORCH
def test_giga_varsayilani_on_kayitli_h2_kararina_gore_loss():
    """Ön-kayıtlı H2 kapısı geçmedi (Tur-114 §4) → GIGA varsayılanı "loss"; "bias" opt-in."""
    g = inspect.signature(neural.QuantTransformerGiga.__init__).parameters
    m = inspect.signature(neural.QuantTransformerMega.__init__).parameters
    assert g["router_balance"].default == "loss" and m["router_balance"].default == "loss"
    assert g["top_k"].default == 4 and g["n_routed"].default == 128
    varsayilan = neural._build_torch_model("quant_transformer_giga", NAMES, 1, None, **MINI)
    secimli = neural._build_torch_model("quant_transformer_giga", NAMES, 1, None,
                                        **MINI, router_balance="bias")
    assert not any("router_bias" in k for k in varsayilan.state_dict())
    assert sum("router_bias" in k for k in secimli.state_dict()) == MINI["n_blocks"]


# ---------------------------------------------------------------------------
# 5. Hibrit optimizatör + reçete uyarısı (BULGU-114-1)
# ---------------------------------------------------------------------------
@TORCH
def test_hybrid_parametre_bolumu_ve_lr_olcegi():
    m = neural._build_torch_model("quant_transformer_giga", NAMES, 1, None, **MINI)
    opt = neural._make_optimizer(list(m.parameters()), "hybrid", lr=1e-3, weight_decay=1e-4,
                                 adafactor_lr=None)
    af, aw = opt.optimizers
    assert isinstance(af, torch.optim.Adafactor) and isinstance(aw, torch.optim.AdamW)
    assert all(p.ndim >= 2 for g in af.param_groups for p in g["params"])
    assert all(p.ndim < 2 for g in aw.param_groups for p in g["params"])
    assert opt.n_matrix_params + opt.n_vector_params == sum(p.numel() for p in m.parameters())
    assert af.param_groups[0]["lr"] == pytest.approx(1e-2)
    assert af.param_groups[0]["lr_scale"] == pytest.approx(10.0)
    assert aw.param_groups[0]["weight_decay"] == 0.0     # γ/norm/sapma çürütülmez
    assert "lr_scale" not in aw.param_groups[0]


def test_zamanlayici_lr_olcegini_iki_yerde_uygular():
    """fit ve pretrain döngüleri hibritin Adafactor grubunu AYNI oranda ölçeklemeli."""
    assert _src().count('group["lr"] = lr_t * group.get("lr_scale", 1.0)') == 2


@TORCH
def test_adafactor_lr_yalniz_hybrid_ile(mini_giga):
    X, y = _veri(64)
    nc = neural.NeuralCapacity("quant_transformer_giga", NAMES, seed=1)
    with pytest.raises(ValueError, match="adafactor_lr"):
        nc.fit(X, y, max_epochs=1, optimizer_name="adafactor", adafactor_lr=1e-2)
    with pytest.raises(ValueError, match="bilinmeyen optimizer"):
        nc.fit(X, y, max_epochs=1, optimizer_name="lion")


@TORCH
def test_hybrid_gamma_acar_duz_adafactor_dondurur(mini_giga):
    """Tur-107'nin kök nedeni: düz Adafactor lr=1e-3 ile LayerScale γ başlangıçta KALIR;
    hibritte γ açılır. Ölçüm: γ medyanının başlangıca oranı."""
    X, y = _veri(512)
    oran = {}
    for opt in ("adafactor", "hybrid"):
        nc = neural.NeuralCapacity("quant_transformer_giga", NAMES, seed=2)
        nc.fit(X, y, max_epochs=3, patience=10, batch_size=64, lr=1e-3, optimizer_name=opt)
        oran[opt] = nc.meta()["govde"]["layerscale"]["medyan_baslangic_orani"]
    assert abs(oran["adafactor"] - 1.0) < 0.05
    assert oran["hybrid"] > 2.0


@TORCH
def test_recete_uyarisi_ve_alanlari(mini_giga):
    X, y = _veri(128)
    nc = neural.NeuralCapacity("quant_transformer_giga", NAMES, seed=1)
    nc.fit(X, y, max_epochs=1, optimizer_name="adafactor", lr=1e-3)
    m = nc.meta()
    assert m["recipe_uyarilari"] == ["ADAFACTOR_GORELI_ADIM_KUCUK_LR"]
    assert m["recipe"]["router_balance"] == "loss" and m["recipe"]["adafactor_lr"] is None
    nc.fit(X, y, max_epochs=1, optimizer_name="hybrid", adafactor_lr=0.02, grad_checkpoint=True)
    m = nc.meta()
    assert m["recipe_uyarilari"] == []
    assert m["recipe"]["adafactor_lr"] == pytest.approx(0.02)
    assert m["recipe"]["grad_checkpoint"] is True


@TORCH
def test_optimizer_state_bytes_hibrit_arada():
    m = neural._build_torch_model("quant_transformer_giga", NAMES, 1, None, **MINI)
    bayt = {}
    for o in ("adamw", "adafactor", "hybrid"):
        for p in m.parameters():
            p.grad = torch.full_like(p, 1e-3)
        opt = neural._make_optimizer(list(m.parameters()), o, lr=1e-3, weight_decay=0.0,
                                     adafactor_lr=None)
        opt.step()
        bayt[o] = neural.optimizer_state_bytes(opt)
    assert bayt["adafactor"] < bayt["hybrid"] < bayt["adamw"]


# ---------------------------------------------------------------------------
# 6. Gövde açıklık ölçümü (BULGU-114-2)
# ---------------------------------------------------------------------------
@TORCH
def test_body_check_gamma_sifirda_kapali_birde_acik(mini_giga):
    """Kod-çözücü YALNIZ [CLS]+[SCALE] token'larını okur; bunlar özellik bilgisini yalnız
    blokların dikkatinden alır. γ=0 → okuma girdiden bağımsız → KAPALI (282M'nin hâli)."""
    X, y = _veri(256)
    nc = neural.NeuralCapacity("quant_transformer_giga", NAMES, seed=4)
    nc.fit(X, y, max_epochs=1, optimizer_name="hybrid")
    gammas = [m.gamma for m in nc._model.modules() if type(m).__name__ == "_LayerScale"]
    with torch.no_grad():
        for g in gammas:
            g.fill_(0.0)
    kapali = nc.body_check(X)
    assert kapali["kod"] == "KAPALI" and kapali["p_std"] == 0.0
    assert kapali["neden"] == "GAMMA_DONUK"
    with torch.no_grad():
        for g in gammas:
            g.fill_(1.0)
    acik = nc.body_check(X)
    assert acik["kod"] == "ACIK" and acik["neden"] is None
    assert nc.body_check(X[:1])["kod"] == "OLCULEMEDI"
    # γ AÇIK ama dikkat çıkışı sıfır → [CLS]/[SCALE] özellik göremez → çıktı sabit:
    # "model girdiyi yok sayıyor" (sinyalsiz veride öğrenilebilen hâl; donmuş γ DEĞİL).
    with torch.no_grad():
        for m in nc._model.modules():
            if isinstance(m, torch.nn.MultiheadAttention):
                m.out_proj.weight.zero_()
                m.out_proj.bias.zero_()
    yok = nc.body_check(X)
    assert yok["kod"] == "KAPALI" and yok["neden"] == "GIRDI_YOK_SAYILIYOR"


@TORCH
def test_govde_fit_bilgisinde_ve_kayit_yukte(tmp_path, mini_giga_bias):
    X, y = _veri(200)
    nc = neural.NeuralCapacity("quant_transformer_giga", NAMES, seed=5)
    nc.fit(X, y, max_epochs=1, optimizer_name="hybrid")
    g = nc.meta()["govde"]
    assert g["kod"] in ("ACIK", "KAPALI") and g["esik"] == neural._BODY_PSTD_MIN
    nc.save(tmp_path / "m")
    nc2 = neural.NeuralCapacity.load(tmp_path / "m")
    assert nc2 is not None and nc2.meta()["govde"] == json.loads(json.dumps(g))
    # router_bias KALICI: yükleyen aynı seçimi yapar → tahmin bit-denk.
    assert nc.meta()["recipe"]["router_balance"] == "bias"
    assert any(float(b.abs().sum()) > 0 for n_, b in nc2._model.named_buffers()
               if n_.endswith("router_bias"))
    assert np.array_equal(nc2.predict_proba(X[:30]), nc.predict_proba(X[:30]))


@TORCH
def test_topluluk_body_check_tek_kapali_uye_kapali_yapar(mini_giga):
    X, y = _veri(200)
    ens = neural.NeuralEnsemble("quant_transformer_giga", NAMES, seed=7, n_members=2)
    ens.fit(X, y, max_epochs=1, optimizer_name="hybrid")
    # Mutasyon dersi (Tur-114): 1 epokta İKİ üye de kapalı kalabilir → "biri kapalı" durumu
    # sınanmamış olurdu. Üye 0 açıkça AÇILIR (γ=1), üye 1 açıkça KAPATILIR (γ=0).
    for i, deger in ((0, 1.0), (1, 0.0)):
        with torch.no_grad():
            for m in ens.members[i]._model.modules():
                if type(m).__name__ == "_LayerScale":
                    m.gamma.fill_(deger)
    res = ens.body_check(X)
    assert [u["kod"] for u in res["uyeler"]] == ["ACIK", "KAPALI"]
    assert res["kod"] == "KAPALI"
    with torch.no_grad():
        for m in ens.members[1]._model.modules():
            if type(m).__name__ == "_LayerScale":
                m.gamma.fill_(1.0)
    assert ens.body_check(X)["kod"] == "ACIK"


@TORCH
def test_canli_282m_artefakti_kapali_olcer():
    """Tur-107 bulgusu artık tek çağrıyla tekrarlanır (artefakt yoksa atlanır)."""
    base = REPO / "data" / "neural_moe_xl_live1m_2026-09-23"
    if not Path(f"{base}.pt").exists():
        pytest.skip("canlı 282M artefaktı yok")
    nc = neural.load_any(base)
    assert nc is not None
    rng = np.random.default_rng(0)
    X = nc._feat_mu + nc._feat_sigma * rng.standard_normal((64, len(nc.feature_names)))
    res = nc.body_check(X)
    assert res["kod"] == "KAPALI" and res["p_std"] < 1e-5
    assert res["layerscale"]["medyan_baslangic_orani"] < 1.0
    assert res["neden"] == "GAMMA_DONUK"


# ---------------------------------------------------------------------------
# 7. Gradyan noktalama + ön-eğitim optimizatörü + CLI
# ---------------------------------------------------------------------------
@TORCH
def test_noktalama_gradyani_degistirmez_ve_state_dict_disinda():
    m = neural._build_torch_model("quant_transformer_giga", NAMES, 1, None, **MINI)
    x = torch.randn(12, len(NAMES))
    y = torch.randint(0, 2, (12,))
    grads = []
    for ck in (False, True):
        m.train()
        m.grad_checkpoint = ck
        m.zero_grad(set_to_none=True)
        torch.manual_seed(9)
        neural._compute_loss(m(x), y, {}).backward()
        grads.append({k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    assert max(float((grads[0][k] - grads[1][k]).abs().max()) for k in grads[0]) <= 1e-6
    assert not any("grad_checkpoint" in k for k in m.state_dict())


def _saklanan_bayt(m, x) -> int:
    toplam = [0]

    def pack(t):
        toplam[0] += int(t.numel() * t.element_size())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        m(x)["direction"].sum()
    return toplam[0]


@TORCH
def test_noktalama_yalniz_egitim_kipinde_etkili():
    """Değerlendirme kipinde (ör. açıklayıcıların girdi gradyanı) yeniden hesaplama vergisi
    ödenmez; eğitim kipinde saklanan aktivasyon belirgin düşer."""
    m = neural._build_torch_model("quant_transformer_giga", NAMES, 1, None, **MINI)
    x = torch.randn(32, len(NAMES))
    m.grad_checkpoint = False
    m.eval()
    eval_duz = _saklanan_bayt(m, x)
    m.grad_checkpoint = True
    assert _saklanan_bayt(m, x) == eval_duz
    m.train()
    torch.manual_seed(0)
    egit_nokta = _saklanan_bayt(m, x)
    m.grad_checkpoint = False
    torch.manual_seed(0)
    egit_duz = _saklanan_bayt(m, x)
    assert egit_nokta < 0.75 * egit_duz      # 2 bloklu mini: ≈%50 (büyük modelde %92)


@TORCH
def test_noktalama_token_siz_basamakta_oldu_false():
    X, y = _veri(64)
    nc = neural.NeuralCapacity("deep_mlp", NAMES, seed=1)
    nc.fit(X, y, max_epochs=1, grad_checkpoint=True)
    assert nc.meta()["recipe"]["grad_checkpoint"] is False


@TORCH
def test_pretrain_optimizer_secimi(mini_giga):
    X, _ = _veri(256)
    nc = neural.NeuralCapacity("quant_transformer_giga", NAMES, seed=3)
    nc.pretrain(X, max_epochs=1, optimizer_name="hybrid")
    assert nc._pretrain_info["optimizer"] == "hybrid" and not nc.is_fitted
    # Kayıttaki AD yetmez (mutasyon dersi): seçim DAVRANIŞA yansımalı. Düz adafactor lr=1e-3
    # γ'yı dondurur, varsayılan AdamW açar.
    oran = {}
    for opt in ("adafactor", "adamw"):
        n2 = neural.NeuralCapacity("quant_transformer_giga", NAMES, seed=3)
        n2.pretrain(X, max_epochs=3, batch_size=32, lr=1e-3, optimizer_name=opt)
        oran[opt] = neural._layerscale_stats(n2._model)["medyan_baslangic_orani"]
    assert abs(oran["adafactor"] - 1.0) < 0.05 and oran["adamw"] > 2.0
    with pytest.raises(ValueError):
        neural.NeuralCapacity("quant_transformer_giga", NAMES).pretrain(X, optimizer_name="sgd")
    with pytest.raises(ValueError, match="adafactor_lr"):
        neural.NeuralCapacity("quant_transformer_giga", NAMES).pretrain(
            X, optimizer_name="adamw", adafactor_lr=1e-2)


def test_train_neural_cli_yeni_dugmeler():
    s = (REPO / "research" / "train_neural.py").read_text(encoding="utf-8")
    assert "choices=list(neural.OPTIMIZERS)" in s
    assert '"--adafactor-lr"' in s and '"--grad-checkpoint"' in s
    assert neural.OPTIMIZERS == ("adamw", "adafactor", "hybrid", "factored",
                                 "factored_momentum")


@TORCH
def test_train_neural_hybrid_uctan_uca(capsys):
    from research import train_neural
    rc = train_neural.main(["--synthetic", "300", "--tier", "deep_mlp", "--folds", "2",
                            "--max-epochs", "1", "--optimizer", "hybrid"])
    assert rc == 0
    assert "ORTALAMA OOS-AUC" in capsys.readouterr().out


def test_tur114_arastirma_betigi_on_kayitli():
    """Ön-kayıt koşudan önce yazıldı; kapılar betikte sabit (sonradan oynanmasın)."""
    s = (REPO / "research" / "tur114_mega_gelistirme.py").read_text(encoding="utf-8")
    for parca in ("ÖN-KAYIT", "a1 - a0 >= 0.05", "abs(a1 - a2) <= 0.02",
                  "_ort(auc[\"R1_hybrid_loss\"]) - a1 <= 0.01", "1.645", "BECERI_YOK",
                  "İKİNCİ ÖN-KAYIT", "H1B_TOHUMLAR = (21, 22, 23)", "ac - a0 >= 0.05",
                  "abs(ac - a2) <= 0.02", "TEŞHİS (SONRADAN, kapısız)"):
        assert parca in s, parca


# ---------------------------------------------------------------------------
# 8. Canlı gölge köprüsü — gövde kodu durum ve hükümde
# ---------------------------------------------------------------------------
class _SahteGovdeliGolge:
    card_hash = "t114"

    def __init__(self, kod: str | None):
        self._kod = kod

    def pwin(self, feats, side):   # noqa: ARG002
        return (0.4814, 0.01)

    def status(self):
        g = None if self._kod is None else {
            "kod": self._kod, "p_std": 1e-7,
            "neden": "GAMMA_DONUK" if self._kod == "KAPALI" else None}
        return {"n_ood": 0, "n_saturated": 0, "train_pos_rate": 0.4814, "govde": g}


def _feats_log(kok) -> None:
    import pandas as pd

    from nihai.signals.meta_features import FEATURE_NAMES
    df = pd.DataFrame([{k: 0.1 for k in FEATURE_NAMES} for _ in range(3)])
    df.insert(0, "symbol", "AAPL")
    df.to_csv(kok / "live_features_log.csv", index=False)


@pytest.mark.parametrize("kod,beklenen", [("KAPALI", "GÖVDE KAPALI"),
                                          ("ACIK", "KÖPRÜ CANLI"), (None, "KÖPRÜ CANLI")])
def test_selfcheck_kapali_govdeyi_kalibrasyon_saymaz(tmp_path, monkeypatch, kod, beklenen):
    """282M bugün taban oranına çok yakın sabit bir p verir; eski hüküm bunu "kalibrasyon
    tutarlı" diye okuyordu (Tur-86: doğru cümle, yanlış bilgi)."""
    from nihai.execution import neural_shadow as ns
    _feats_log(tmp_path)
    monkeypatch.setattr(ns, "get_shadow", lambda: _SahteGovdeliGolge(kod))
    monkeypatch.setattr("nihai.config.DATA_DIR", tmp_path)
    r = ns.selfcheck()
    assert r["ok"] is True and r["govde"] == kod
    assert r["verdikt"].startswith(beklenen)
    assert ("DONDURMUŞ" in r["verdikt"]) == (kod == "KAPALI")


@TORCH
def test_kopru_govde_olcumu_rng_tuketmez_ve_hata_yutar(mini_giga):
    from nihai.execution import neural_shadow as ns
    X, y = _veri(128)
    nc = neural.NeuralCapacity("quant_transformer_giga", NAMES, seed=1)
    nc.fit(X, y, max_epochs=1, optimizer_name="hybrid")
    sh = ns._NeuralShadow.__new__(ns._NeuralShadow)
    sh._mu, sh._sigma = nc._feat_mu, nc._feat_sigma
    torch.manual_seed(5)
    once = torch.rand(3)
    torch.manual_seed(5)
    g = sh._govde_olc(nc)
    assert torch.equal(torch.rand(3), once)              # MC-dropout akışı bozulmaz
    assert g is not None and g["kod"] in ("ACIK", "KAPALI") and g["esik"] == neural._BODY_PSTD_MIN
    # Ölçüm panoya `status()` ile ulaşır (mutasyon dersi: alan hiç sınanmıyordu).
    sh._model, sh.tier, sh.card_hash, sh.reason, sh._passes = None, None, None, None, 20
    sh.govde = g
    assert sh.status()["govde"] == g

    class _Bozuk:
        def body_check(self, X):
            raise RuntimeError("bozuk")

    assert sh._govde_olc(_Bozuk()) is None
    sh._mu = None
    assert sh._govde_olc(nc) is None
    assert ns._NeuralShadow.govde is None                # stub örneklerde alan var


# ---------------------------------------------------------------------------
# 9. Mutlak adımlı faktörlü optimizatör (`factored`, BULGU-114-5)
# ---------------------------------------------------------------------------
@TORCH
@pytest.mark.parametrize("olcek", [1e-4, 1e-2, 1.0])
def test_factored_adim_parametre_olceginden_bagimsiz(olcek):
    """Adafactor'de adım max(1e-3, RMS(θ)) ile ÇARPILIR (γ'yı donduran özellik); burada YOK."""
    p = torch.nn.Parameter(torch.full((5, 7), olcek))
    p.grad = torch.full((5, 7), 0.3)
    neural._FactoredAbs([p], lr=1e-3).step()
    assert float((olcek - p.detach()).mean()) == pytest.approx(1e-3, rel=1e-3)


@TORCH
def test_factored_durumu_faktorlu_ve_3b_tensorde_son_iki_eksende():
    m = torch.nn.Parameter(torch.zeros(6, 4, 9))
    m.grad = torch.randn(6, 4, 9)
    v = torch.nn.Parameter(torch.zeros(9))
    v.grad = torch.randn(9)
    o = neural._FactoredAbs([m, v], lr=1e-3)
    o.step()
    assert o.state[m]["row_var"].shape == (6, 4) and o.state[m]["col_var"].shape == (6, 9)
    assert set(o.state[m]) == {"step", "row_var", "col_var"}
    assert o.state[v]["variance"].shape == (9,)
    assert neural.optimizer_state_bytes(o) == 4 * (6 * 4 + 6 * 9 + 9)


@TORCH
def test_factored_bolumu_ve_hata_sozlesmesi(mini_giga):
    m = neural._build_torch_model("quant_transformer_giga", NAMES, 1, None, **MINI)
    opt = neural._make_optimizer(list(m.parameters()), "factored", lr=2e-3, weight_decay=1e-4,
                                 adafactor_lr=None)
    fa, aw = opt.optimizers
    assert isinstance(fa, neural._FactoredAbs) and isinstance(aw, torch.optim.AdamW)
    assert all(p.ndim >= 2 for p in fa.param_groups[0]["params"])
    assert fa.param_groups[0]["lr"] == 2e-3 and "lr_scale" not in fa.param_groups[0]
    X, y = _veri(64)
    with pytest.raises(ValueError, match="adafactor_lr"):
        neural.NeuralCapacity("quant_transformer_giga", NAMES).fit(
            X, y, max_epochs=1, optimizer_name="factored", adafactor_lr=1e-2)


@TORCH
def test_factored_gamma_acar_ve_zamanlayici_lr_yonetir(mini_giga):
    X, y = _veri(512)
    nc = neural.NeuralCapacity("quant_transformer_giga", NAMES, seed=2)
    nc.fit(X, y, max_epochs=3, patience=10, batch_size=64, lr=1e-3, optimizer_name="factored",
           scheduler="cosine")
    m = nc.meta()
    assert m["govde"]["layerscale"]["medyan_baslangic_orani"] > 2.0
    assert m["recipe"]["optimizer"] == "factored" and m["recipe"]["adafactor_lr"] is None
    assert m["recipe_uyarilari"] == []


@TORCH
def test_factored_sifir_gradyan_nan_uretmez():
    """Testte yakalanan kusur: gradyanı sıfır satır×sütunda r·c float32'de 0'a alt-taşıyordu
    → 0/0 = NaN ve tüm γ NaN oluyordu. Sıfır gradyanın adımı TAM 0 olmalı."""
    p = torch.nn.Parameter(torch.ones(4, 5))
    g = torch.zeros(4, 5)
    g[0, 0] = 0.5                                       # tek hücre dolu, gerisi sıfır
    p.grad = g
    o = neural._FactoredAbs([p], lr=1e-3)
    for _ in range(3):
        o.step()
    assert bool(torch.isfinite(p).all())
    assert float(p[1:, 1:].sub(1.0).abs().max()) == 0.0
    q = torch.nn.Parameter(torch.ones(3, 3))
    q.grad = torch.zeros(3, 3)
    neural._FactoredAbs([q], lr=1e-3).step()
    assert torch.equal(q.detach(), torch.ones(3, 3))


@TORCH
def test_factored_momentum_bf16_durum_ve_ema():
    """BULGU-114-6: birinci moment bf16 (2 bayt/parametre) ve KIRPILMIŞ güncellemenin EMA'sı."""
    p = torch.nn.Parameter(torch.zeros(4, 5))
    o = neural._FactoredAbs([p], lr=1.0, beta1=0.9)
    p.grad = torch.full((4, 5), 0.2)
    o.step()                                             # u = 1 → m = 0,1 → adım 0,1
    assert o.state[p]["exp_avg"].dtype == torch.bfloat16
    assert float(p.detach().mean()) == pytest.approx(-0.1, rel=1e-2)
    p.grad = torch.full((4, 5), -0.2)
    o.step()                                             # u = −1 → m = 0,9·0,1 − 0,1 = −0,01
    assert float(p.detach().mean()) == pytest.approx(-0.09, rel=2e-2)
    assert neural.optimizer_state_bytes(o) == 4 * (4 + 5) + 2 * 20
    with pytest.raises(ValueError):
        neural._FactoredAbs([p], lr=1e-3, beta1=1.0)
    opt = neural._make_optimizer([p], "factored_momentum", lr=1e-3, weight_decay=0.0,
                                 adafactor_lr=None)
    assert opt.optimizers[0].beta1 == neural._FACTORED_BETA1 == 0.9
    assert neural._make_optimizer([p], "factored", lr=1e-3, weight_decay=0.0,
                                  adafactor_lr=None).optimizers[0].beta1 is None


def test_onerilen_recete_buyuk_basamakta_factored_momentum():
    """Ön-kayıtlı H1D kapısını geçen reçete büyük basamaklarda önerilir; küçüklerde AdamW."""
    for t in ("quant_transformer_ultra", "quant_transformer_mega", "quant_transformer_giga",
              "quant_transformer_tera", "quant_transformer_peta"):   # Tur-120: PETA eklendi
        assert neural.onerilen_recete(t) == {"optimizer_name": "factored_momentum", "lr": 1e-3}
    for t in ("deep_mlp", "quant_transformer", "quant_transformer_moe_xl"):
        assert neural.onerilen_recete(t) == {}
    with pytest.raises(ValueError):
        neural.onerilen_recete("yok")
    assert neural.onerilen_recete("quant_transformer_mega")["optimizer_name"] in neural.OPTIMIZERS


@TORCH
def test_train_neural_buyuk_basamakta_ipucu(monkeypatch, capsys):
    from research import train_neural
    monkeypatch.setattr(train_neural, "run_cv", lambda *a, **k: (_ for _ in ()).throw(SystemExit(7)))
    with pytest.raises(SystemExit):
        train_neural.main(["--synthetic", "50", "--tier", "quant_transformer_mega", "--folds", "2"])
    assert "--optimizer factored_momentum" in capsys.readouterr().out


@TORCH
def test_factored_beta2_takvimi_ve_rms_kirpmasi():
    """β₂ₜ = 1 − t^(−0,8): ilk adım anlık tahmin (β₂=0), ikinci adım ağırlığı 2^(−0,8). Gradyan
    birden büyüyünce varyans geride kalır → |u| > 1 → RMS kırpması adımı TAM lr'ye indirir."""
    p = torch.nn.Parameter(torch.zeros(3, 4))
    o = neural._FactoredAbs([p], lr=1e-3)
    p.grad = torch.full((3, 4), 0.01)
    o.step()
    assert torch.allclose(o.state[p]["row_var"], torch.full((3,), 1e-4))
    once = p.detach().clone()
    p.grad = torch.full((3, 4), 1.0)
    o.step()
    w = 2.0 ** -0.8
    assert torch.allclose(o.state[p]["row_var"], torch.full((3,), (1 - w) * 1e-4 + w * 1.0))
    # kırpmasız adım 1/sqrt(0,574) ≈ 1,32·lr olurdu
    assert float((once - p.detach()).mean()) == pytest.approx(1e-3, rel=1e-4)
