"""Tur-120 — PETA (104,6 milyar) basamağı ve "tohumlu-2" eğitim yerleşimi: kilit testleri.

A. basamak (`nihai/ai/neural.py`: `quant_transformer_peta`, mimari varsayılanları) · B. anahtarlı sayaç üreteci (P1) ·
C. tohumlu-2 bloğunun yoğun başvuruyla eşdeğerliği, özel autograd gönderimi, parçalama, önbellek (P2) ·
D. model, sayım (P5), Colab döngüsü bağlantısı ve kesintili = kesintisiz devam (P3), lr sınıfları, hüküm/defter/dürüstlük.
Tam boy PETA hiçbir testte gerçek bellekte KURULMAZ; tam boy sayımlar `meta` aygıtından/şekilden gelir.
"""
from __future__ import annotations

import ast
import gc
import inspect
import json
import math
import textwrap
import weakref
from pathlib import Path

import pytest

from nihai.ai import neural

pytestmark = pytest.mark.skipif(not neural.TORCH_AVAILABLE, reason="torch yok")
torch = neural.torch

from nihai.ai import models  # noqa: E402
from research import tur117_colab as C  # noqa: E402
from research import tur120_peta as P  # noqa: E402

KOK = Path(P.__file__).resolve().parents[1]
CPU = torch.device("cpu")
OV = dict(d_model=16, n_blocks=2, n_heads=2, expert_ffn=8, n_routed=12, top_k=3, shared_ffn=16, fusion_hidden=32)
RANK = 2
NAMES = [f"f{i}" for i in range(6)]
NAMES24 = [f"f{i}" for i in range(24)]
M32 = 0xFFFFFFFF
TERA_F96 = 27_206_798_106
PETA_F96 = 104_642_038_554


@pytest.fixture(autouse=True)
def _karalama(tmp_path, monkeypatch):
    """`~/nihai_hist/tur117|tur120` altına hiçbir şey yazılmasın (arka planda P4 koşusu oraya yazıyor)."""
    monkeypatch.setattr(C, "OUT", tmp_path / "out117")
    monkeypatch.setattr(P, "OUT", tmp_path / "out120")


def _ayar() -> dict:
    return P.blok_ayari(P.TIER, OV)


def _blok(tohum: int = 7, blok_no: int = 0, dp: float = 0.0):
    return P.TohumBlok2(_ayar(), tohum, blok_no, dp, RANK)


def _lora_doldur(blok, seed: int = 1, olcek: float = 0.1) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for ad, p in blok.named_parameters():
            if ad.startswith("lora_"):
                p.copy_(olcek * torch.randn(p.shape, generator=g))


def _x(seed: int = 2, sekil: tuple[int, ...] = (5, 9, 16)):
    return torch.randn(*sekil, generator=torch.Generator().manual_seed(seed))


def _uzman_basina(a: dict, rank: int = RANK) -> int:
    d, h = a["d"], a["h"]
    return 2 * d * h + h * d + rank * (2 * d + h)


# =========================================================================== A. BASAMAK
def test_peta_parametre_sayimi_tera_katlari_ve_f_bagimsizligi():
    """Sınıf sözleşmesi: toplam 104.642.038.554 (≥100e9, TERA'nın 3,5–4,2 katı), aktif TERA'nın 1,00–1,05 katı."""
    peta, tera = neural.theoretical_param_count(P.TIER, 96), neural.theoretical_param_count("quant_transformer_tera", 96)
    assert peta == PETA_F96 and tera == TERA_F96
    assert peta >= 100e9 and 3.5 <= peta / tera <= 4.2
    oran = neural.active_param_count(P.TIER, 96) / neural.active_param_count("quant_transformer_tera", 96)
    assert 1.00 <= oran <= 1.05                        # yalnız yönlendirici satırları eklenir
    f8 = neural.theoretical_param_count(P.TIER, 8)
    assert abs(peta - f8) / peta < 1e-3                # kapasite gövdede, özellik sayısında değil


def test_merdiven_sonu_peta_esik_ve_recete():
    """Merdivenin son basamağı PETA (TERA sondan ikinci); iki modülün listesi aynı; eşik 1,35 milyar; reçete factored."""
    assert neural.NEURAL_TIERS[-1] == "quant_transformer_peta" and neural.NEURAL_TIERS[-2] == "quant_transformer_tera"
    assert models.NEURAL_TIERS == neural.NEURAL_TIERS
    assert models.recommend_tier(1_350_000_000, 96, allow_neural=True) == "quant_transformer_peta"
    assert models.recommend_tier(1_349_999_999, 96, allow_neural=True) == "quant_transformer_tera"
    assert neural.onerilen_recete("quant_transformer_peta")["optimizer_name"] == "factored_momentum"
    assert neural._tier_class(P.TIER) is neural.QuantTransformerPeta


def _katman_gammalari(m) -> list:
    return [mm.gamma.detach() for mm in m.modules() if isinstance(mm, neural._LayerScale)]


def test_mimari_varsayilanlari_peta_da_var_tera_da_degismedi_ve_yon_korunur():
    """PETA: ölçek gömmesi std ≈0,02 (N(0,1) değil), γ₀ tam 0,1; TERA aynı ayarla eski varsayılanda; PETA = 0,02 × TERA."""
    peta = neural._build_torch_model(P.TIER, NAMES, 1, None, **OV)
    tera = neural._build_torch_model("quant_transformer_tera", NAMES, 1, None, **OV)
    pw, tw = peta.tokenizer.scale_type_embed.weight.detach(), tera.tokenizer.scale_type_embed.weight.detach()
    assert 0.01 <= float(pw.std()) <= 0.04 and float(tw.std()) > 0.5
    gp, gt = _katman_gammalari(peta), _katman_gammalari(tera)
    assert len(gp) == len(gt) == 2 * OV["n_blocks"]
    assert all(bool(torch.all(g == 0.1)) for g in gp)
    assert all(bool(torch.all(g == neural._XL_LAYERSCALE_INIT)) for g in gt)       # eski basamak bit-denk kaldı
    assert torch.allclose(pw, 0.02 * tw)                                           # yön korunur: yeni sayı çekilmedi
    # RNG akışı TERA'nın kurucusuyla aynı sırada tüketildi: geri kalan her tensör birebir aynı
    tp = dict(tera.named_parameters())
    for ad, p in peta.named_parameters():
        if ad.endswith("scale_type_embed.weight") or ad.endswith("gamma"):
            continue
        assert torch.equal(p, tp[ad]), ad


@pytest.mark.parametrize("ayar", [{"scale_embed_std": 0.0}, {"layerscale_init": 0.0}, {"scale_embed_std": -0.02}])
def test_mimari_varsayilan_pozitif_olmali(ayar):
    """`scale_embed_std`/`layerscale_init` ≤ 0 → ValueError (sessiz kapalı gövde yok)."""
    with pytest.raises(ValueError):
        neural._build_torch_model(P.TIER, NAMES, 1, None, **OV, **ayar)


# =========================================================================== B. ÜRETEÇ (P1)
ANAHTARLAR = [P.anahtar(42, 0, P.T_UZ_KAPI, 0), (0, 0), (M32, M32), (0xDEADBEEF, 0x80000001), (0x80000000, 0x7FFFFFFF),
              (0x12345678, 0xFEDCBA98)]


@pytest.mark.parametrize("k", ANAHTARLAR)
def test_p1_tamsayi_uret_python_basvurusuyla_bit_denk(k):
    """P1: tensör yolu (int32 sarma + maskeli kaydırma) saf Python başvurusuyla her indeks için BİT-DENK."""
    v = P.tamsayi_uret(k, 4096, CPU)
    assert v.dtype == torch.int32 and v.shape == (4096,)
    assert [int(x) & M32 for x in v.tolist()] == [P.karistir_py(i, *k) for i in range(4096)]


def test_p1_parcali_yol_satir_satir_tek_akisla_ayni():
    """(c,2) anahtar tensörüyle üretilen (c,n) matrisin her satırı, o satırın anahtar çiftiyle tek üretilene eşit."""
    anh = torch.tensor([[P._i32(a) for a in k] for k in ANAHTARLAR], dtype=torch.int32)
    m = P.tamsayi_uret(anh, 1000, CPU)
    assert m.shape == (len(ANAHTARLAR), 1000)
    for i, k in enumerate(ANAHTARLAR):
        assert torch.equal(m[i], P.tamsayi_uret(k, 1000, CPU)), k
    assert torch.equal(P.uret(anh, 1000, 0.3, CPU)[2], P.uret(ANAHTARLAR[2], 1000, 0.3, CPU))


def test_p1_uret_araligi_istatistigi_ve_determinizm():
    """`uret`: değerler [−sınır, sınır) içinde, ortalama ≈0, varyans ≈ sınır²/3 (n=2¹⁸, %2), iki çağrı birebir aynı."""
    s, n = 0.02, 1 << 18
    k = P.anahtar(9, 3, P.T_UZ_ASAGI, 17)
    w = P.uret(k, n, s, CPU)
    assert w.dtype == torch.float32 and torch.equal(w, P.uret(k, n, s, CPU))
    assert float(w.min()) >= -s and float(w.max()) <= s
    wd = w.double()
    assert abs(float(wd.mean())) < 0.01 * s
    assert float(wd.var()) == pytest.approx(s * s / 3, rel=0.02)


def _ters_xorsag(y: int, s: int) -> int:
    x = y
    for _ in range(32 // s + 1):
        x = y ^ (x >> s)
    return x & M32


def _anahtar_bul(hedef: int, i: int = 0, k2: int = 0x13579BDF) -> tuple[int, int]:
    """`karistir_py(i, k1, k2) == hedef` olan k1 (karıştırıcı tersinir: xorshift + tek sayıyla çarpım)."""
    x = (_ters_xorsag(hedef, 15) * pow(P._C3, -1, 1 << 32)) & M32
    x = (_ters_xorsag(x, 16) * pow(P._C2, -1, 1 << 32)) & M32
    x = (_ters_xorsag(x ^ k2, 15) * pow(P._C1, -1, 1 << 32)) & M32
    return (x ^ i) & M32, k2


def test_p1_uret_uc_degerleri_tanigi():
    """Tanık kurulumu (aşağıdaki uç testi için): en büyük int32'yi veren anahtar; alt uç −sınır dahil (belgedeki gibi)."""
    k_ust = _anahtar_bul(0x7FFFFFFF)
    assert P.karistir_py(0, *k_ust) == 0x7FFFFFFF and int(P.tamsayi_uret(k_ust, 1, CPU)[0]) == 2 ** 31 - 1
    k_alt = _anahtar_bul(0x80000000)
    assert float(P.uret(k_alt, 1, 1.0, CPU)[0]) == -1.0


def test_p1_uret_ust_ucu_kapali_aralik_sozlesmesi():
    """`uret` KAPALI aralık verir: en büyük int32 sayacı float32'de 2³¹'e yuvarlanır → değer TAM +sınır (BULGU-120-2:
    belge yarı-açık aralık diyordu; dönüşüm kırpılmadı — tabanı değiştirirdi — belge düzeltildi)."""
    w = P.uret(_anahtar_bul(0x7FFFFFFF), 1, 1.0, CPU)
    assert float(w[0]) == 1.0
    belge = P.uret.__doc__ or ""
    assert "KAPALI aralık [−sinir, sinir]" in belge and "[−sinir, sinir)" not in belge


def _kor(u, v) -> float:
    u, v = u.double(), v.double()
    return float(((u - u.mean()) * (v - v.mean())).mean() / (u.std() * v.std()))


def test_p1_komsu_akislar_iliskisiz_ve_anahtar_yolu_ayirt_eder():
    """P1: uzman e↔e+1, blok b↔b+1, tensör t↔t+1, tohum 42↔43 akışları arası |korelasyon| < 0,01 (n=2¹⁸)."""
    n = 1 << 18
    k0 = P.anahtar(42, 0, P.T_UZ_KAPI, 0)
    komsu = [P.anahtar(42, 0, P.T_UZ_KAPI, 1), P.anahtar(42, 1, P.T_UZ_KAPI, 0), P.anahtar(42, 0, P.T_UZ_YUKARI, 0),
             P.anahtar(43, 0, P.T_UZ_KAPI, 0)]
    taban = P.uret(k0, n, 1.0, CPU)
    for k in komsu:
        assert abs(_kor(taban, P.uret(k, n, 1.0, CPU))) < 0.01, k
    assert abs(_kor(taban[:-1], taban[1:])) < 0.01                    # sayaç komşuları da ilişkisiz
    tum = [k0, *komsu, P.anahtar(42, 0, P.T_UZ_KAPI), P.anahtar(42, 0)]
    assert len(set(tum)) == len(tum)                                   # farklı yol → farklı çift
    assert P.anahtar(42, 0, P.T_UZ_KAPI, 0) == k0                      # aynı yol → aynı çift
    assert all(0 <= a <= M32 for k in tum for a in k)


def test_p1_parmak_izi_deterministik_ve_tohuma_bagli():
    """Taban tanığı `parmak_izi`: aynı (tohum, blok sayısı) → aynı sayı; tohum ya da blok sayısı değişince değişir."""
    a = P.parmak_izi(7, 2)
    assert a == P.parmak_izi(7, 2) and a != P.parmak_izi(8, 2) and a != P.parmak_izi(7, 3)


def test_p1_cuda_cpu_bit_denk():
    """P1: CUDA varsa 65.536 sayılık akış (tek + parçalı) CPU ile BİT-DENK (aygıttan bağımsız taban)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA yok")
    gpu = torch.device("cuda")
    k = P.anahtar(42, 0, P.T_UZ_KAPI, 0)
    assert torch.equal(P.uret(k, 65536, 0.02, gpu).cpu(), P.uret(k, 65536, 0.02, CPU))
    anh = torch.tensor([[P._i32(v) for v in P.anahtar(42, 0, P.T_UZ_KAPI, u)] for u in range(8)], dtype=torch.int32)
    assert torch.equal(P.uret(anh, 8192, 0.02, gpu).cpu(), P.uret(anh, 8192, 0.02, CPU))


def test_akis_kimlikleri_sozlesmesi():
    """Akış kimliklerinin sırası sözleşmedir (değişirse bütün tabanlar değişir): 0…25, hepsi farklı."""
    adlar = ["T_DIKKAT_GIR", "T_DIKKAT_CIK", "T_PAY_KAPI", "T_PAY_YUKARI", "T_PAY_ASAGI", "T_A_Q", "T_A_K", "T_A_V",
             "T_A_O", "T_A_PKAPI", "T_A_PYUKARI", "T_A_PASAGI", "T_UZ_KAPI", "T_UZ_YUKARI", "T_UZ_ASAGI", "T_UZA_KAPI",
             "T_UZA_YUKARI", "T_UZA_ASAGI", "T_I_YON", "T_I_BKAPI", "T_I_BYUKARI", "T_I_BASAGI", "T_I_PBKAPI",
             "T_I_PBYUKARI", "T_I_PBASAGI", "T_MASKE"]
    assert [getattr(P, a) for a in adlar] == list(range(26))
    assert P.T_DIKKAT_GIR == 0 and P.T_MASKE == 25
    assert P._UZMAN_AKISLARI == (("kapi", P.T_UZ_KAPI), ("yukari", P.T_UZ_YUKARI), ("asagi", P.T_UZ_ASAGI),
                                 ("akapi", P.T_UZA_KAPI), ("ayukari", P.T_UZA_YUKARI), ("aasagi", P.T_UZA_ASAGI))


# =========================================================================== C. EŞDEĞERLİK (P2)
@pytest.mark.parametrize("lora_sifir", [True, False])
def test_p2_blok_yogun_baslangicla_ayni_cikti(lora_sifir):
    """P2: tohumlu-2 bloğu, aynı tabanı açıkça kurulmuş yoğun `_TransformerBlockMoEXL` ile eval'de aynı (≤1e-5), B=0 ve B≠0."""
    blok = _blok()
    if not lora_sifir:
        _lora_doldur(blok)
    blok.eval()
    yogun = blok.yogun().eval()
    assert isinstance(yogun, neural._TransformerBlockMoEXL)
    x = _x()
    with torch.no_grad():
        a, r = blok(x), yogun(x)
    assert float((a - r).abs().max()) <= 1e-5
    if not lora_sifir:                                       # yan yol gerçekten etkili
        sifir = _blok().eval()
        with torch.no_grad():
            assert float((a - sifir(x)).abs().max()) > 1e-4


def test_p2_geri_gecis_yogun_autograd_gradyaniyla_ayni():
    """P2: geri geçiş (taban yeniden üretilerek) yoğun başvurunun autograd gradyanıyla ≤1e-5: girdi, sapmalar, yönlendirici,
    γ, norm; B gradyanı = Aᵀ·∂L/∂W (A sabit izdüşüm)."""
    blok = _blok()
    _lora_doldur(blok, seed=3)
    blok.eval()
    yogun = blok.yogun().eval()
    x1 = _x().requires_grad_(True)
    x2 = _x().requires_grad_(True)
    (blok(x1) ** 2).sum().backward()
    (yogun(x2) ** 2).sum().backward()

    def yakin(a, b, ad):
        assert a is not None and b is not None, ad
        assert float((a - b).abs().max()) <= 1e-5, (ad, float((a - b).abs().max()))

    yakin(x1.grad, x2.grad, "girdi")
    f = yogun.ffn
    for ad, ref in (("b_gate", f.experts.b_gate), ("b_up", f.experts.b_up), ("b_down", f.experts.b_down),
                    ("yon_w", f.router.weight), ("ls1_gamma", yogun.ls1.gamma), ("ls2_gamma", yogun.ls2.gamma),
                    ("norm1_w", yogun.norm1.weight), ("norm2_w", yogun.norm2.weight)):
        yakin(getattr(blok, ad).grad, ref.grad, ad)
    a = _ayar()
    e, d, h = a["E"], a["d"], a["h"]
    A = P.uret(blok.anh_akapi, d * RANK, math.sqrt(3 / d), CPU).view(e, d, RANK)
    yakin(blok.lora_kapi.grad, torch.bmm(A.transpose(1, 2), f.experts.w_gate.grad), "lora_kapi")
    A2 = P.uret(blok.anh_aasagi, h * RANK, math.sqrt(3 / h), CPU).view(e, h, RANK)
    yakin(blok.lora_asagi.grad, torch.bmm(A2.transpose(1, 2), f.experts.w_down.grad), "lora_asagi")
    assert float(blok.lora_kapi.grad.abs().max()) > 0 and float(blok.lora_asagi.grad.abs().max()) > 0


def test_p2_uzman_gonderim_float64_gradcheck():
    """`_UzmanGonderim` (ileri: taban parça parça üretilir; geri: YENİDEN üretilir) float64 `gradcheck`ten geçer."""
    a = P.blok_ayari(P.TIER, dict(d_model=8, n_blocks=1, n_heads=2, expert_ffn=4, n_routed=6, top_k=2, shared_ffn=8,
                                  fusion_hidden=16))
    blok = P.TohumBlok2(a, 5, 0, 0.0, RANK).double().eval()
    g = torch.Generator().manual_seed(2)
    n, e, k, d, h = 6, a["E"], a["k"], a["d"], a["h"]
    top_i = torch.topk(torch.rand(n, e, generator=g), k, dim=-1).indices
    plan = P.gonderim_plani(top_i, e, blok.parca_uzman, blok.parca_satir)

    def rnd(*s):
        return (0.3 * torch.randn(*s, generator=g, dtype=torch.float64)).requires_grad_(True)

    girdiler = (rnd(n, d), torch.rand(n, k, generator=g, dtype=torch.float64).requires_grad_(True), rnd(e, h), rnd(e, h),
                rnd(e, d), rnd(e, RANK, h), rnd(e, RANK, h), rnd(e, RANK, d))

    def fn(flat, top_p, bg, bu, bd, lg, lu, ld):
        return P._UzmanGonderim.apply(flat, top_p, bg, bu, bd, lg, lu, ld, plan, blok, -1, None)

    assert torch.autograd.gradcheck(fn, girdiler, eps=1e-6, atol=1e-4)


def test_p2_parcalama_sonucu_degistirmez():
    """Parça boyu (uzman ve satır tavanı) yalnız belleği belirler: eval çıktısı 1 ↔ 64 uzman, 8 ↔ 65.536 satırda ≤1e-6 aynı."""
    blok = _blok()
    _lora_doldur(blok, seed=4)
    blok.eval()
    x = _x(seed=5)
    cikti = {}
    for pu, ps in ((64, 1 << 16), (1, 1 << 16), (64, 8), (3, 40)):
        blok.parca_uzman, blok.parca_satir = pu, ps
        blok.sayac["parca"] = 0
        with torch.no_grad():
            cikti[(pu, ps)] = blok(x)
        assert blok.sayac["parca"] >= 1
    taban = cikti[(64, 1 << 16)]
    for anahtar_, v in cikti.items():
        assert float((v - taban).abs().max()) <= 1e-6, anahtar_


def test_p2_egitim_kipinde_tohumdan_determinizm_ve_geri_gecis_maskeyi_aynen_kurar():
    """Eğitim kipinde (dropout 0,2) aynı `manual_seed` → aynı çıktı ve gradyan; geri geçiş maskeyi tohumdan YENİDEN kurar:
    `_UzmanGonderim` gradyanı, aynı maskeyle doğrudan autograd'dan geçen `_gonder` ileri hesabının gradyanıyla aynı."""
    blok = _blok()
    _lora_doldur(blok, seed=6)
    blok.dp = 0.0
    blok.train()
    assert blok.a.dropout == pytest.approx(0.2)
    x = _x(seed=7)
    sonuc = []
    for _ in range(2):
        blok.train()                                          # önbelleği sıfırla: iki koşu da tam hesap
        xx = x.clone().requires_grad_(True)
        torch.manual_seed(123)
        out = blok(xx)
        out.square().sum().backward()
        sonuc.append((out.detach(), xx.grad.clone(), blok.lora_kapi.grad.clone()))
        blok.zero_grad(set_to_none=True)
    assert torch.equal(sonuc[0][0], sonuc[1][0]) and torch.equal(sonuc[0][1], sonuc[1][1])
    assert torch.equal(sonuc[0][2], sonuc[1][2])
    # maske tohumu sabitken: özel geri geçiş ↔ doğrudan autograd (aynı maske)
    g = torch.Generator().manual_seed(8)
    flat = torch.randn(30, 16, generator=g)
    top_p, top_i = torch.topk(torch.softmax(torch.randn(30, 12, generator=g), -1), 3, dim=-1)
    plan = P.gonderim_plani(top_i, 12, blok.parca_uzman, blok.parca_satir)
    ps = (blok.b_gate, blok.b_up, blok.b_down, blok.lora_kapi, blok.lora_yukari, blok.lora_asagi)
    kume = []
    for yol in ("ozel", "dogrudan"):
        f1 = flat.clone().requires_grad_(True)
        p1 = top_p.detach().clone().requires_grad_(True)
        blok.zero_grad(set_to_none=True)
        if yol == "ozel":
            y = P._UzmanGonderim.apply(f1, p1, *ps, plan, blok, 4242, None)
        else:
            y = blok._gonder(f1, p1, *ps, plan, 4242, None)[0]
        (y.square() * torch.linspace(0.5, 1.5, 16)).sum().backward()
        kume.append([y.detach(), f1.grad, p1.grad, *(t.grad.clone() for t in ps)])
    for a_, b_ in zip(kume[0], kume[1], strict=True):
        assert float((a_ - b_).abs().max()) <= 1e-5
    with torch.no_grad():                                     # maske gerçekten etkili
        maskesiz = blok._gonder(flat, top_p, *ps, plan, -1, None)[0]
    assert float((maskesiz - kume[0][0]).abs().max()) > 1e-3


def test_p2_noktalama_onbellek_ayni_gradyan_ve_taban_iki_kez_uretilir():
    """P2: noktalama + önbellek yolu noktalamasız yolla aynı kayıp ve gradyan; yeniden hesapta uzman çıktısı önbellekten
    (blok başına 1 isabet) → üretilen taban < 1,5 × noktalamasız (önbelleksiz uzman tabanı 3 kez üretilirdi)."""
    m1 = P.tohumlu2_model(P.TIER, OV, NAMES, 7, CPU, rank=RANK)
    m2 = P.tohumlu2_model(P.TIER, OV, NAMES, 7, CPU, rank=RANK)
    m2.grad_checkpoint = False
    assert m1.grad_checkpoint is True and m1.training and m2.training
    g = torch.Generator().manual_seed(3)
    xb, yb = torch.randn(8, len(NAMES), generator=g), torch.randint(0, 2, (8,), generator=g)
    kayip = []
    for m in (m1, m2):
        P.sayac_oku(m)
        torch.manual_seed(11)
        loss = neural._compute_loss(m(xb), yb, {}, evid_anneal=0.1)
        loss.backward()
        kayip.append(float(loss.detach()))
    assert kayip[0] == kayip[1]
    for (a1, p1), (a2, p2) in zip(m1.named_parameters(), m2.named_parameters(), strict=True):
        assert a1 == a2 and (p1.grad is None) == (p2.grad is None), a1
        if p1.grad is not None:
            assert float((p1.grad - p2.grad).abs().max()) <= 1e-6, a1
    s1, s2 = P.sayac_oku(m1), P.sayac_oku(m2)
    assert s1["onbellek"] == OV["n_blocks"] and s2["onbellek"] == 0
    assert s1["uretilen"] < 1.5 * s2["uretilen"]


def test_bulgu_120_1_yeniden_hesap_taban_tutmaz_yardimci_kayip_ilk_gecisin(monkeypatch):
    """BULGU-120-1: noktalamanın yeniden hesabı yardımcı kayıpları modüle yazıp yeniden hesap grafiğini (tabanlar dahil)
    canlı tutuyordu. İleri geçişten sonra da geri geçişten sonra da canlı taban tensörü 0; `ffn.balance_loss` ilk geçişinki."""
    ov4 = {**OV, "n_blocks": 4}
    m = P.tohumlu2_model(P.TIER, ov4, NAMES, 3, CPU, rank=RANK)
    izler: list = []
    orj = P.uret

    def izli(*a, **k):
        t = orj(*a, **k)
        izler.append(weakref.ref(t))
        return t

    monkeypatch.setattr(P, "uret", izli)
    g = torch.Generator().manual_seed(15)
    xb, yb = torch.randn(8, len(NAMES), generator=g), torch.randint(0, 2, (8,), generator=g)
    P.sayac_oku(m)
    izler.clear()
    torch.manual_seed(5)
    loss = neural._compute_loss(m(xb), yb, {}, evid_anneal=0.1)
    ilk = [id(b.ffn.balance_loss) for b in m.blocks]
    gc.collect()
    n_ileri = len(izler)
    assert n_ileri > 0 and sum(r() is not None for r in izler) == 0      # ileri geçiş taban saklamıyor
    loss.backward()
    del loss
    gc.collect()
    assert len(izler) > n_ileri                                          # geri geçiş tabanı yeniden üretti
    assert sum(r() is not None for r in izler) == 0                      # düzeltmeden önce blok başına 6 (=24) kalıyordu
    assert P.sayac_oku(m)["onbellek"] == ov4["n_blocks"]
    assert [id(b.ffn.balance_loss) for b in m.blocks] == ilk             # yeniden hesap üzerine yazmadı
    assert "if not self._tekrar" in inspect.getsource(P.TohumBlok2._ffn)


def test_p2_onbellek_bayat_kullanilmaz():
    """Önbellek yalnız aynı girdi + aynı parametre sürümü + aynı maske tohumunda isabet eder; parametre yerinde değişince,
    girdi değişince isabet yok; `eval()` önbelleği siler."""
    blok = _blok()
    blok.train()
    x = _x(seed=9)
    torch.manual_seed(5)
    out1 = blok(x)
    assert blok._onb is not None
    with torch.no_grad():
        blok.b_gate.add_(1.0)
    torch.manual_seed(5)
    out2 = blok(x)                                            # aynı girdi/tohum ama parametre yerinde değişti
    assert blok.sayac["onbellek"] == 0 and float((out2 - out1).abs().max()) > 1e-4
    torch.manual_seed(5)
    out3 = blok(x + 0.1)                                      # farklı girdi → isabet yok
    assert blok.sayac["onbellek"] == 0
    torch.manual_seed(6)
    blok(x + 0.1)                                             # farklı maske tohumu → isabet yok
    assert blok.sayac["onbellek"] == 0
    torch.manual_seed(5)
    blok(x + 0.1)                                             # önbelleği kuran çağrıyı tazele (tohum 5)
    torch.manual_seed(5)
    out4 = blok(x + 0.1)                                      # pozitif kontrol: aynı her şey → isabet
    assert blok.sayac["onbellek"] == 1 and torch.equal(out3, out4)
    assert blok._onb is None                                  # isabet önbelleği tüketir (üçüncü geçiş yeniden hesaplar)
    torch.manual_seed(5)
    blok(x)
    assert blok._onb is not None
    blok.eval()
    assert blok._onb is None


def test_p2_yuk_almayan_uzman_uretilmez():
    """Yalnız yük alan uzmanların tabanı üretilir: 3 farklı uzmanlı yönlendirmede aktif 3, üretilen = 3 × uzman tabanı."""
    blok = _blok()
    a = _ayar()
    secim = [2, 5, 9]
    top_i = torch.tensor([[secim[(i + j) % 3] for j in range(3)] for i in range(10)])
    top_p = torch.full((10, 3), 1 / 3)
    plan = P.gonderim_plani(top_i, a["E"], blok.parca_uzman, blok.parca_satir)
    assert plan.aktif == 3 and sorted(e for uz, _ in plan.parcalar for e in uz) == secim
    flat = _x(seed=10, sekil=(10, a["d"]))
    blok.sayac["uretilen"] = 0
    with torch.no_grad():
        blok._gonder(flat, top_p, blok.b_gate, blok.b_up, blok.b_down, blok.lora_kapi, blok.lora_yukari,
                     blok.lora_asagi, plan, -1, None)
    assert blok.sayac["uretilen"] == 3 * _uzman_basina(a)


@pytest.mark.parametrize("pu,ps", [(P.PARCA_UZMAN, P.PARCA_SATIR), (2, 40), (4, 200)])
def test_p2_gonderim_plani_sozlesmesi_dengesiz_yukte(pu, ps):
    """Plan: her atama tam bir parçada; parça içinde uzmanlar yüke göre azalan ve 2·yük ≥ kapasite; parça başına uzman ≤
    tavan; uzman × kapasite ≤ satır tavanı (tek uzmanlı parça hariç); yük almayan uzman parçaya girmez."""
    e, n, k = 12, 60, 3
    g = torch.Generator().manual_seed(11)
    ek = torch.zeros(e)
    ek[0], ek[1] = 2.0, 0.6                                   # uzman 0 her satırda, uzman 1 çoğu satırda
    top_i = torch.topk(torch.rand(n, e, generator=g) + ek, k, dim=-1).indices
    yuk = torch.bincount(top_i.reshape(-1), minlength=e).tolist()
    assert yuk[0] == n and max(yuk[2:]) < n / 2               # kurgu gerçekten dengesiz
    plan = P.gonderim_plani(top_i, e, pu, ps)
    assert plan.atama == n * k and sum(len(s) for s in plan.sec) == n * k
    assert torch.equal(torch.sort(torch.cat(plan.sec)).values, torch.arange(n * k))
    aktif = sorted((x for x in range(e) if yuk[x] > 0), key=lambda x: (-yuk[x], x))
    assert plan.aktif == len(aktif) and [x for uz, _ in plan.parcalar for x in uz] == aktif
    for no, (uz, kap) in enumerate(plan.parcalar):
        y = [yuk[x] for x in uz]
        assert kap == y[0] and y == sorted(y, reverse=True) and all(2 * v >= kap for v in y)
        assert len(uz) <= pu and (len(uz) == 1 or len(uz) * kap <= ps)
        assert plan.uz_t[no].tolist() == uz
        sec = plan.sec[no]
        assert set(plan.e_sirali[sec].tolist()) == set(uz)
        assert int(plan.pos[sec].max()) < kap and [int(plan.yerel[x]) for x in uz] == list(range(len(uz)))
    assert torch.equal(plan.tok * k + plan.kpos, torch.argsort(top_i.reshape(-1), stable=True))


def test_regresyon_taban_yalniz_uretecten_ve_geri_gecis_tabani_saklamaz():
    """Kusur kapıları: tohumlu-2 bloğunda taban için yerel RNG (randn/uniform_/normal_/Generator) yok; `_UzmanGonderim`
    yalnız sekiz girdiyi saklar (taban tensörü saklanmaz — çalışma anında hesap grafiğinden de doğrulanır)."""
    kaynak = inspect.getsource(P.TohumBlok2)
    for yasak in ("randn", "uniform_", "normal_(", "torch.Generator", "manual_seed", "torch.cuda"):
        assert yasak not in kaynak, yasak
    agac = ast.parse(textwrap.dedent(inspect.getsource(P._UzmanGonderim.forward)))
    cagri = [n for n in ast.walk(agac) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "save_for_backward"]
    assert len(cagri) == 1
    assert [a.id for a in cagri[0].args] == ["flat", "top_p", "bg", "bu", "bd", "lg", "lu", "ld"]
    blok = _blok()
    a = _ayar()
    blok.eval()
    flat = _x(seed=12, sekil=(40, a["d"])).requires_grad_(True)
    top_p, top_i = torch.topk(torch.softmax(flat.detach() @ blok.yon_w.detach().t(), -1), a["k"], dim=-1)
    out = blok._uzmanlar(flat, top_i, top_p)
    assert type(out.grad_fn).__name__.startswith("_UzmanGonderim")
    saklanan = out.grad_fn.saved_tensors
    assert len(saklanan) == 8 and max(t.numel() for t in saklanan) < a["E"] * a["d"] * a["h"]


# =========================================================================== D. MODEL + DÖNGÜ
def test_p5_sayim_tam_peta_ve_kucuk_model_tutarli():
    """P5: tam PETA (şekilden) toplam = basamak sayımı; eğitilebilir ≤ 0,70 milyar, kayıt ≤ 7,5 GB, oran < %1; TERA'da da
    aynı yerleşim sayımı basamağı verir; küçük modelin kurulan parametresi = `sayim`ın eğitilebiliri."""
    s = P.sayim(P.TIER, {}, 96)
    assert s["toplam"] == neural.theoretical_param_count(P.TIER, 96) == PETA_F96
    assert s["egitilebilir"] <= P.P5_EGITILEBILIR and s["kayit_gb"] <= P.P5_KAYIT_GB and s["egitilebilir_oran"] < 0.01
    assert P.sayim("quant_transformer_tera", {}, 96)["toplam"] == TERA_F96
    m = P.tohumlu2_model(P.TIER, OV, NAMES, 7, CPU, rank=RANK)
    assert sum(p.numel() for p in m.parameters()) == P.sayim(P.TIER, OV, len(NAMES), RANK)["egitilebilir"]


def test_tohumlu2_model_yapisi_kayit_ve_yan_yol():
    """Model: parmak izi = `parmak_izi`, yerleşim 2, noktalama açık; state_dict'te taban/anahtar yok, blok başına eleman sayısı
    = `sekiller`; aynı tohum → aynı ağırlık; B'ler 0 başlar ve değiştirilince çıktı değişir (yan yol bağlı)."""
    m = P.tohumlu2_model(P.TIER, OV, NAMES, 7, CPU, rank=RANK)
    assert m.taban_parmak_izi == P.parmak_izi(7, OV["n_blocks"]) and m.tohum_yerlesim == 2
    assert m.grad_checkpoint is True and m.tohum_rank == RANK
    assert len(m.blocks) == OV["n_blocks"] and all(isinstance(b, P.TohumBlok2) for b in m.blocks)
    sd = m.state_dict()
    assert not any("anh_" in k for k in sd)
    beklenen = sum(math.prod(s) for s in P.sekiller(_ayar(), RANK).values())
    for i in range(OV["n_blocks"]):
        assert sum(v.numel() for k, v in sd.items() if k.startswith(f"blocks.{i}.")) == beklenen
    assert [b.dp for b in m.blocks] == [0.0, _ayar()["dpm"]]
    m2 = P.tohumlu2_model(P.TIER, OV, NAMES, 7, CPU, rank=RANK)
    for (a1, p1), (a2, p2) in zip(m.named_parameters(), m2.named_parameters(), strict=True):
        assert a1 == a2 and torch.equal(p1, p2), a1
    assert P.tohumlu2_model(P.TIER, OV, NAMES, 8, CPU, rank=RANK).taban_parmak_izi != m.taban_parmak_izi
    lora = [p for a, p in m.named_parameters() if a.split(".")[-1].startswith("lora_")]
    assert lora and all(float(p.abs().max()) == 0.0 for p in lora)
    x = torch.randn(10, len(NAMES), generator=torch.Generator().manual_seed(13))
    m.eval()
    with torch.no_grad():
        once = m(x)["direction"].clone()
        for b in m.blocks:
            _lora_doldur(b, seed=14, olcek=0.5)
        sonra = m(x)["direction"]
    assert float((once - sonra).abs().max()) > 1e-6


def test_colab_baglantisi_yapilar_paket_ayristirici():
    """Colab döngüsü: `peta_tohum` PETA'dır; tohumlu-2 yapıları ölçüm kümesinde; `model_kur` TohumBlok2 kurar; paket
    modülü taşır; `--lr-lora` kabul edilir (varsayılan None)."""
    assert C.YAPILAR["peta_tohum"] == ("quant_transformer_peta", {})
    assert C.YAPILAR["peta_mini_tohum"][0] == P.TIER and C.YAPILAR["tera_tohum2"][0] == "quant_transformer_tera"
    assert set(C.TOHUM2_YAPILARI) == {"peta_tohum", "peta_mini_tohum", "peta_tani_tohum", "tera_tohum2",
                                      "tera_mini_tohum2", "tera_tani_tohum2",
                                      # P11: aynı yerleşim, Tur-117b'nin uyarlayıcı düzeni
                                      "peta_tohum_eski", "tera_tohum2_eski", "peta_mini_tohum_eski",
                                      "tera_mini_tohum2_eski", "peta_tani_tohum_eski", "tera_tani_tohum2_eski"}
    assert set(C.TOHUM2_YAPILARI) <= C.OLCUM_YAPILARI and set(C.TOHUM2_YAPILARI.values()) == {P.RANK}
    m = C.model_kur("peta_mini_tohum", NAMES24, 3, CPU)
    assert len(m.blocks) == P.MINI["n_blocks"] and all(isinstance(b, P.TohumBlok2) for b in m.blocks)
    assert m.blocks[0].a.E == P.MINI["n_routed"] and m.tohum_rank == P.RANK
    assert "research/tur120_peta.py" in C.PAKET_DOSYALARI
    assert all((KOK / f).exists() for f in C.PAKET_DOSYALARI)
    ap = C.ayristirici()
    assert ap.parse_args(["--asama", "kosu"]).lr_lora is None
    assert ap.parse_args(["--asama", "kosu", "--lr-lora", "4e-3", "--yapi", "peta_tohum"]).lr_lora == 4e-3


def test_lr_siniflari_lora_gomme_vektor_ayrik():
    """lr sınıfları: `lora_katmanlari` = adı `lora_` ile başlayan ≥2-B parametreler; gömme sınıfı uzman sapmalarını içerir,
    hiçbir `lora_*` içermez; `lr_lora` yalnız onlara; verilmezse `lr`; Tur-117b modelinde LoRA sınıfı boş."""
    m = P.tohumlu2_model(P.TIER, OV, NAMES, 7, CPU, rank=RANK)
    params = dict(m.named_parameters())
    lora = C.lora_katmanlari(m)
    assert lora == {a for a in params if a.split(".")[-1].startswith("lora_")} and len(lora) == 10 * OV["n_blocks"]
    assert all(params[a].ndim >= 2 for a in lora)
    gomme = C.gomme_katmanlari(m)
    assert {f"blocks.{i}.{s}" for i in range(OV["n_blocks"]) for s in ("b_gate", "b_up", "b_down")} <= gomme
    assert not gomme & lora and not C.cikis_katmanlari(m) & lora
    opts = C.optimizatorler(m, 1e-4, 0.0, "standart", 1e-3, 1e-3, 1e-3, 4e-3)
    lr = {a: o.param_groups[0]["lr"] for a, o in opts.items()}
    assert all(lr[a] == 4e-3 for a in lora)
    assert lr["blocks.0.yon_w"] == 1e-4 and lr["blocks.0.b_gate"] == 1e-3 and lr["blocks.1.lora_q"] == 4e-3
    assert isinstance(opts["blocks.0.ls1_gamma"], torch.optim.AdamW) and lr["blocks.0.ls1_gamma"] == 1e-3
    assert isinstance(opts["blocks.0.lora_kapi"], neural._FactoredAbs)
    eski = C.optimizatorler(m, 1e-4, 0.0, "standart", 1e-3, 1e-3, 1e-3)
    assert all(eski[a].param_groups[0]["lr"] == 1e-4 for a in lora)              # lr_lora=None → eski davranış
    assert C.lora_katmanlari(C.model_kur("tera_mini_tohum", NAMES, 3, CPU)) == set()


def _kosu_args(dizin: Path, *ek: str):
    return C.ayristirici().parse_args(
        ["--asama", "kosu", "--yapi", "peta_mini_tohum", "--veri", "sentetik", "--n-satir", "600", "--bs", "64",
         "--epok", "1", "--aygit", "cpu", "--yerlesim", "standart", "--lr", "1e-3", "--lr-lora", "4e-3",
         "--lr-vektor", "1e-3", "--lr-cikis", "1e-3", "--lr-gomme", "1e-3", "--deterministik", "1", "--gunluk", "1000",
         "--kayit-dk", "9999", "--kayit-dizini", str(dizin), *ek])


def test_p3_peta_mini_kesintili_kesintisizle_bit_denk_ve_kimlik(tmp_path):
    """P3: `peta_mini_tohum` döngüsünde 3 adımda kesilip devam eden koşu kesintisizle BİT-DENK; kayıt `lr_lora` ve taban
    parmak izini kimliğe yazar; farklı `--lr-lora` ile devam reddedilir."""
    tam = C.kosu(_kosu_args(tmp_path / "tam"))
    d = tmp_path / "parcali"
    ilk = C.kosu(_kosu_args(d, "--adim-siniri", "3"))
    assert ilk["ozet"]["neden"] == "adim_siniri" and ilk["durum"]["adim"] == 3
    son = C.kosu(_kosu_args(d))
    assert son["ozet"]["neden"] == "bitti" and son["durum"]["adim"] == tam["durum"]["adim"] >= 5
    sa, sb = tam["model"].state_dict(), son["model"].state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k
    assert tam["durum"]["gecmis"] == son["durum"]["gecmis"]
    assert any(float(p.abs().max()) > 0 for a, p in son["model"].named_parameters() if ".lora_" in a)   # B öğrendi
    kimlik = json.loads((C.son_kayit(d) / "meta.json").read_text(encoding="utf-8"))["kimlik"]
    assert kimlik["lr_lora"] == 4e-3 and kimlik["yapi"] == "peta_mini_tohum"
    assert kimlik["taban_parmak_izi"] == P.parmak_izi(42, P.MINI["n_blocks"])
    with pytest.raises(SystemExit, match="KİMLİK UYUŞMAZ") as hata:
        C.kosu(_kosu_args(d, "--lr-lora", "1e-3"))
    assert "lr_lora" in str(hata.value)


def test_ogrenme_dumani_peta_mini_ayni_toplu_is():
    """Duman: `peta_mini_tohum` aynı toplu işte 30 adımda kaybı belirgin düşürür ve B çarpanları sıfırdan ayrılır."""
    m = C.model_kur("peta_mini_tohum", NAMES24, 3, CPU)
    rc = P.recete(P.MINI["d_model"], 4e-3)
    opts = C.optimizatorler(m, rc["lr"], 0.0, "standart", rc["lr_vektor"], rc["lr_cikis"], rc["lr_gomme"],
                            rc["lr_lora"])
    g = torch.Generator().manual_seed(4)
    xb = torch.randn(16, len(NAMES24), generator=g)
    yb = (xb[:, 0] * xb[:, 1] > 0).long()
    torch.manual_seed(0)
    kayip = [C.adim_at(m, opts, xb, yb, "standart", False, C.kanit_tavi(0)) for _ in range(30)]
    assert all(math.isfinite(k) for k in kayip)
    assert sum(kayip[-5:]) / 5 < 0.9 * kayip[0]
    assert all(float(b.lora_kapi.norm()) > 0 for b in m.blocks)


def test_recete_ve_secili_lr_lora(tmp_path, monkeypatch):
    """`recete`: gizli matris lr = 1e-3·64/d, vektör/çıkış/gömme 1e-3; `lr_lora` verilen değer; verilmezse DAR modelde
    karnedeki P4 seçimi (karne yoksa ilk aday), TAM genişlikte (d ≥ 2048) P10 KURAL-D1'in sonucu — karneden bağımsız."""
    monkeypatch.setattr(P, "KARNE", tmp_path / "yok.json")
    r = P.recete(2048)
    assert r["lr"] == pytest.approx(1e-3 * 64 / 2048) and r["lr_vektor"] == r["lr_cikis"] == r["lr_gomme"] == 1e-3
    assert P.recete(384)["lr_lora"] == P.LR_LORA_ADAYLAR[0] == P.secili_lr_lora()
    assert P.recete(2048, 4e-3)["lr_lora"] == 4e-3 and P.recete(64)["lr"] == pytest.approx(1e-3)
    karne = tmp_path / "karne.json"
    karne.write_text(json.dumps({"P4": {"secim": {"lr_lora": 0.004}}}), encoding="utf-8")
    monkeypatch.setattr(P, "KARNE", karne)
    assert P.secili_lr_lora() == 0.004 and P.recete(384)["lr_lora"] == 0.004 and P.recete(64)["lr_lora"] == 0.004
    # P10 KURAL-D1: tam genişlikte reçete 1e-3'tür ve karnedeki dar-model seçimi (4e-3) onu EZEMEZ; sınır d = 2048 dahil
    assert (P.LR_LORA_TAM, P.TAM_GENISLIK) == (1e-3, 2048) and P.TAM_GENISLIK == neural._PETA_D_MODEL
    assert P.recete(2048)["lr_lora"] == 1e-3 and P.secili_lr_lora(2048) == 1e-3 and P.secili_lr_lora(4096) == 1e-3
    assert P.secili_lr_lora(2047) == 0.004 and P.recete(2048, 4e-3)["lr_lora"] == 4e-3


def _hukum(peta_auc, tera_auc, bss=(0.1, 0.1, 0.1)):
    peta = {t: {"son": {"auc": a, "bss": b}} for t, a, b in zip(P.KOPYA_TOHUMLAR, peta_auc, bss, strict=True)}
    tera = {t: {"son": {"auc": a}} for t, a in zip(P.KOPYA_TOHUMLAR, tera_auc, strict=True)}
    return P.kopya_hukmu(peta, tera)


def test_p7_kopya_hukmu_on_kayitli_kurallarin_sinirlari():
    """P7 kuralları: fark ≥ −0,010 (sınır dahil) VE 3/3 BSS > 0 → kural-1; fark ≥ +0,010 VE ≥2/3 pozitif → kural-2;
    eksik tohum → hüküm yok."""
    # (0,570 ↔ 0,560): float çıkarımı tam −0,010 veren çift (çoğu ondalık çiftte fark −0,010000000000000009 çıkar)
    h = _hukum([0.56] * 3, [0.57] * 3)
    assert h["ortalama"] == -0.01 and h["kural1_geri_kalmama"] is True and h["kural2_ustunluk"] is False
    assert _hukum([0.5599] * 3, [0.57] * 3)["kural1_geri_kalmama"] is False
    assert _hukum([0.60] * 3, [0.57] * 3, bss=(0.1, 0.0, 0.2))["kural1_geri_kalmama"] is False     # BSS ≤ 0
    assert _hukum([0.60] * 3, [0.57] * 3, bss=(0.1, None, 0.2))["kural1_geri_kalmama"] is False
    h = _hukum([0.73, 0.72, 0.695], [0.70] * 3)                                                       # +0,015, 2/3
    assert h["pozitif"] == 2 and h["kural2_ustunluk"] is True and h["kural1_geri_kalmama"] is True
    assert _hukum([0.51] * 3, [0.50] * 3)["kural2_ustunluk"] is True                                # tam +0,010
    assert _hukum([0.75, 0.699, 0.699], [0.70] * 3)["kural2_ustunluk"] is False                     # ort. geçer, 1/3
    eksik = P.kopya_hukmu({42: {"son": {"auc": 0.9, "bss": 0.2}}}, {t: {"son": {"auc": 0.5}} for t in P.KOPYA_TOHUMLAR})
    assert eksik == {"kural1_geri_kalmama": None, "kural2_ustunluk": None}
    assert (P.KURAL_GERI, P.KURAL_USTUN, P.KURAL_TOHUM, P.KOPYA_TOHUMLAR) == (-0.010, 0.010, 2, (42, 43, 44))


@pytest.mark.parametrize("kip", ["cikis", "eski"])
def test_defter_peta_receteli_ve_komutlari_gecerli(tmp_path, monkeypatch, kip):
    """Defter: geçerli JSON; yapı önerilen kipten gelir (`peta_tohum` ↔ `peta_tohum_eski`), `--asama olc` taşır; γ/ölçek gömmesi
    bayrağı YOK (mimaride); ayar hücresi çalışır ve `kosu`/`olc` komutları döngünün ayrıştırıcısından geçer. "cikis" kipte
    `--lr-lora` tam genişlik reçetesinden gelir; "eski" kipte `LR_LORA` ve `--lr-lora` HİÇ yazılmaz (çarpanlar `--lr`i alır)."""
    monkeypatch.setattr(P, "KARNE", tmp_path / "yok.json")
    monkeypatch.setattr(P, "ONERILEN_KIP", kip)
    yapi = {"cikis": "peta_tohum", "eski": "peta_tohum_eski"}[kip]
    assert P.defter_yapisi() == yapi and yapi in C.TOHUM2_YAPILARI and C.uyarlayici_kipi(yapi) == kip
    yol = tmp_path / "d.ipynb"
    P.defter(yol)
    nb = json.loads(yol.read_text(encoding="utf-8"))
    hucre = ["".join(c["source"]) for c in nb["cells"]]
    metin = "\n".join(hucre)
    for parca in ("peta_tohum", "--asama olc", "ÖLÇÜLMEDİ", "TAM-RANK", P.DEFTER_OLCUM, f"`{kip}`"):
        assert parca in metin, parca
    for yasak in ("--gamma-baslangic", "--olcek-gomme-std", "GECICI"):
        assert yasak not in metin, yasak
    assert ("--lr-lora" in metin) is (kip == "cikis") and ("LR_LORA" in metin) is (kip == "cikis")
    kod = [h for c, h in zip(nb["cells"], hucre, strict=True) if c["cell_type"] == "code"]
    ns: dict = {}
    exec(kod[0], ns)                                                       # ayar hücresi geçerli Python
    rc = P.recete(neural._PETA_D_MODEL)
    assert ns["YAPI"] == yapi and ns["LR"] == rc["lr"] and ns.get("LR_LORA") == (rc["lr_lora"] if kip == "cikis" else None)
    assert rc["lr_lora"] == P.LR_LORA_TAM                                  # defter tam genişlik reçetesini kullanır (P10)
    for asama in ("kosu", "olc"):
        satir = next(h for h in kod if f"--asama {asama}" in h).splitlines()[-1].lstrip("!").format(**ns)
        argv = satir.split("research.tur117_colab", 1)[1].split()
        a = C.ayristirici().parse_args(argv)
        assert a.yapi == yapi and a.yerlesim == "standart"
        if asama == "kosu":
            assert a.lr_lora == (rc["lr_lora"] if kip == "cikis" else None)
            assert a.lr == rc["lr"] and a.dogrulama_orani == ns["DOGRULAMA"]


def test_onerilen_kip_p11_sonucu_ve_depo_defteri_esgudumlu():
    """P11 KURAL-F2 geçti → tohumlu-2'nin önerilen kipi "eski"dir; depodaki defter üreticiyle AYNI içeriği taşır (elle
    düzenlenmiş ya da eski kipte kalmış defter kırmızı verir)."""
    assert P.ONERILEN_KIP == "eski" and P.defter_yapisi() == "peta_tohum_eski"
    nb = json.loads(P.DEFTER.read_text(encoding="utf-8"))
    metin = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert 'YAPI = "peta_tohum_eski"' in metin and "--lr-lora" not in metin and "LR_LORA" not in metin
    assert P.DEFTER_OLCUM in metin and "ÜSTÜN de DEĞİL" in P.DEFTER_OLCUM and "KALİBRE" in P.DEFTER_OLCUM


def test_defter_yapisi_gecersiz_kipi_reddeder(monkeypatch):
    """Önerilen kip yanlış yazılırsa defter sessizce ilk tasarıma DÜŞMEZ."""
    monkeypatch.setattr(P, "ONERILEN_KIP", "Eski")
    with pytest.raises(ValueError):
        P.defter_yapisi()


def test_durustluk_metinleri():
    """Dürüstlük kapıları: modül tam-rank eğitim iddia etmez ve T4 ölçümünün yapılmadığını yazar; sınıf kenar iddia etmez."""
    doc = P.__doc__ or ""
    assert "TAM-RANK eğitim DEĞİLDİR" in doc and "ÖLÇÜLMEDİ" in doc
    assert "KENAR iddiası DEĞİLDİR" in (neural.QuantTransformerPeta.__doc__ or "")


def _importlar(yol: Path) -> set[str]:
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    adlar: set[str] = set()
    for n in ast.walk(agac):
        if isinstance(n, ast.Import):
            adlar |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            adlar.add(n.module or "")
            adlar |= {f"{n.module}.{a.name}" for a in n.names}
    return adlar


def test_anayasa_import_yonu():
    """Anayasa: araştırma modülü sinyal/risk/icra katmanlarını import etmez; `nihai/` hiçbir yerden `tur120_peta` almaz."""
    adlar = _importlar(KOK / "research" / "tur120_peta.py")
    assert not any(a.startswith(("nihai.signals", "nihai.risk", "nihai.execution")) for a in adlar), adlar
    supheli = [p for p in (KOK / "nihai").rglob("*.py") if "tur120_peta" in p.read_text(encoding="utf-8")]
    for p in supheli:                                       # yalnız metinde (docstring) geçebilir, import olamaz
        assert not any("tur120_peta" in a for a in _importlar(p)), p


def test_taban_altin_degerleri_degismez():
    """Tabanın DEĞİŞMEZLİĞİ: anahtar türetimi, karıştırıcı ya da akış kimliği değişirse her kayıt BAŞKA bir tabana ait olur
    (Tur-120'nin Colab ölçümleri ve kayıtları bu tabanla alındı). Değerler 2026-11-13'te sabitlendi."""
    k = P.anahtar(42, 0, P.T_UZ_KAPI, 0)
    assert k == (3184878741, 1999413146)
    assert P.anahtar(7, 3, P.T_MASKE, 5, 2) == (3366844877, 3544840112)
    assert P.tamsayi_uret(k, 6, CPU).tolist() == [-852833257, 1668875592, -2093645451, -1415133042, -679991967,
                                                 -591708431]
    assert P.parmak_izi(42, 2) == -41.573056447 and P.parmak_izi(42, 32) == 140.849460815
    blok = _blok()                                        # eğitilen küçük tensörlerin ilk değerleri de tohumdan
    assert blok.yon_w[0, :3].tolist() == pytest.approx([0.030094552785158157, -0.025056304410099983,
                                                        0.006767643615603447], abs=1e-9)
    assert blok.b_gate[0, :2].tolist() == pytest.approx([0.07960223406553268, 0.004551882855594158], abs=1e-9)


def test_dropout_maskesi_oran_olcek_ve_bagimsizlik():
    """Uzman içi dropout maskesi sayaç üretecinden gelir: tutma oranı 1 − p, ölçek 1/(1 − p), iki maske (ara katman ↔
    çıkış) ve iki tohum birbirinden bağımsız (aynı çıkma oranı 0,8² + 0,2² = 0,68), aynı tohum aynı maskeyi verir."""
    blok = _blok()
    x0, n = torch.zeros(1), 200_000
    m1, m2, m3 = (blok._maske(t, 0, h, (n,), x0) for t, h in ((123, 1), (123, 2), (124, 1)))
    assert torch.equal(m1, blok._maske(123, 0, 1, (n,), x0))
    assert float((m1 > 0).float().mean()) == pytest.approx(0.8, abs=0.005)
    assert float(m1.max()) == pytest.approx(1.25) and float(m1.mean()) == pytest.approx(1.0, abs=0.01)
    for a, b in ((m1, m2), (m1, m3)):
        assert float(((a > 0) == (b > 0)).float().mean()) == pytest.approx(0.68, abs=0.01)
    assert float(((m1 > 0) == (blok._maske(123, 1, 1, (n,), x0) > 0)).float().mean()) == pytest.approx(0.68, abs=0.01)


def test_tepe_bellek_olcumu_psutilsiz_de_calisir(monkeypatch):
    """BULGU-120-3: `psutil` yokken ölçüm None dönüp P6 kapısını sessizce düşürüyordu; yedek yol sayı döndürmeli."""
    import builtins

    gercek = builtins.__import__

    def psutilsiz(ad, *a, **k):
        if ad == "psutil":
            raise ImportError("psutil yok")
        return gercek(ad, *a, **k)

    monkeypatch.setattr(builtins, "__import__", psutilsiz)
    v = P._tepe_bellek_gb()
    assert v is not None and 0.05 < v < 64.0


def test_onbellek_her_kosulu_tek_basina_denetler():
    """Önbellek yalnız AYNI yönlendirme VE aynı girdi ile kullanılır; koşullardan biri tek başına bozulunca isabet olmamalı
    (mutasyon sınamasında iki denetim de ayrı ayrı kaldırılabiliyordu: öteki denetim aynı testte onu örtüyordu)."""
    a = _ayar()
    blok = _blok()
    blok.train()
    g = torch.Generator().manual_seed(11)
    flat = torch.randn(40, a["d"], generator=g)
    top_i = torch.topk(torch.rand(40, a["E"], generator=g), a["k"], dim=-1).indices
    top_p = torch.full((40, a["k"]), 1.0 / a["k"])

    def cagir(f, ti):
        torch.manual_seed(3)                       # aynı maske tohumu
        with torch.no_grad():
            return blok._uzmanlar(f, ti, top_p)

    o1 = cagir(flat, top_i)
    o2 = cagir(flat, top_i)
    assert blok.sayac["onbellek"] == 1 and torch.equal(o1, o2)
    cagir(flat, top_i)                             # önbelleği yeniden doldur (isabet onu tüketmişti)
    o3 = cagir(flat * 1.01, top_i)                 # aynı yönlendirme, FARKLI girdi
    assert blok.sayac["onbellek"] == 1 and not torch.allclose(o3, o1)
    cagir(flat, top_i)
    o4 = cagir(flat, (top_i + 1) % a["E"])         # aynı girdi, FARKLI yönlendirme (satır içi tekillik korunur)
    assert blok.sayac["onbellek"] == 1 and not torch.allclose(o4, o1)


def test_p7_kural1_siniri_tam_esitlikte_gecer(monkeypatch):
    """KURAL-1 `≥`dir: ortalama fark eşiğe TAM eşitken geçer (ondalık çiftlerle tam eşitlik kurulamadığı için eşik, hesaplanan
    ortalamanın kendisine çekilir)."""
    peta = {t: {"son": {"auc": 0.56 + 0.001 * i, "bss": 0.1}} for i, t in enumerate(P.KOPYA_TOHUMLAR)}
    tera = {t: {"son": {"auc": 0.57, "bss": 0.1}} for t in P.KOPYA_TOHUMLAR}
    import numpy as np

    ort = float(np.mean([peta[t]["son"]["auc"] - tera[t]["son"]["auc"] for t in P.KOPYA_TOHUMLAR]))
    monkeypatch.setattr(P, "KURAL_GERI", ort)
    assert P.kopya_hukmu(peta, tera)["kural1_geri_kalmama"] is True
    monkeypatch.setattr(P, "KURAL_GERI", ort + 1e-12)
    assert P.kopya_hukmu(peta, tera)["kural1_geri_kalmama"] is False


# --------------------------------------------------------------------------- "eski" uyarlayıcı kipi (P11)
def _blok_eski(tohum: int = 7):
    return P.TohumBlok2(_ayar(), tohum, 0, 0.0, RANK, "eski")


def test_eski_kip_sekilleri_ve_gecersiz_kip():
    """`uyarlayici="eski"`: dikkat ve paylaşımlı uzmanda eğitilen çarpan GİRDİ tarafında (girdi, r); uzman şekilleri aynı;
    q/k/v tek uyarlayıcı (`lora_gir`); bilinmeyen kip ValueError."""
    a = _ayar()
    d, hs, r = a["d"], a["hs"], RANK
    c, e = P.sekiller(a, RANK, "cikis"), P.sekiller(a, RANK, "eski")
    assert e["lora_gir"] == (d, r) and e["lora_cik"] == (d, r)
    assert (e["lora_pkapi"], e["lora_pyukari"], e["lora_pasagi"]) == ((d, r), (d, r), (hs, r))
    assert not {"lora_q", "lora_k", "lora_v", "lora_o"} & set(e) and not {"lora_gir", "lora_cik"} & set(c)
    for ad in ("lora_kapi", "lora_yukari", "lora_asagi", "yon_w", "b_gate", "ls1_gamma", "dikkat_gir_sapma"):
        assert c[ad] == e[ad]
    assert P.UYARLAYICILAR == ("cikis", "eski")
    with pytest.raises(ValueError):
        P.sekiller(a, RANK, "yok")
    with pytest.raises(ValueError):
        P.TohumBlok2(a, 7, 0, 0.0, RANK, "yok")


def test_eski_kip_baslangicta_cikis_kipiyle_ayni_fonksiyon():
    """İki kip AYNI tabanı paylaşır ve eğitilen çarpanlar 0 başlar → adım 0'da çıktı birebir aynı (fark yalnız uyarlayıcıda)."""
    x = torch.randn(4, 9, _ayar()["d"], generator=torch.Generator().manual_seed(2))
    b1, b2 = _blok().eval(), _blok_eski().eval()
    with torch.no_grad():
        assert torch.equal(b1(x), b2(x))


def test_eski_kip_yogun_baslangicla_ayni_cikti_ve_gradyan():
    """P2'nin eski kipteki karşılığı: çarpanlar sıfırdan farklıyken açıkça kurulmuş yoğun blokla aynı çıktı ve aynı gradyan
    (girdi, sapmalar, yönlendirici, γ); eğitilen girdi-tarafı çarpanın gradyanı yoğun ağırlık gradyanından türetilir."""
    a = _ayar()
    d, hs, r = a["d"], a["hs"], RANK
    blok = _blok_eski()
    _lora_doldur(blok)
    blok.eval()
    yogun = blok.yogun().eval()
    x = torch.randn(5, 9, d, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        assert float((blok(x) - yogun(x)).abs().max()) <= 1e-5
    xa, xb = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    (blok(xa) ** 2).sum().backward()
    (yogun(xb) ** 2).sum().backward()
    assert float((xa.grad - xb.grad).abs().max()) <= 1e-5
    gx = yogun.ffn.experts
    for ad, hedef in (("b_gate", gx.b_gate), ("b_down", gx.b_down), ("yon_w", yogun.ffn.router.weight),
                      ("ls2_gamma", yogun.ls2.gamma), ("norm1_w", yogun.norm1.weight)):
        assert float((getattr(blok, ad).grad - hedef.grad).abs().max()) <= 1e-5, ad
    x0, su = torch.zeros(1), math.sqrt(3.0 / r)
    # W(çıkış, girdi) = W0 + (V_gir · U_sabit)ᵀ  →  dL/dV_gir = (dL/dW)ᵀ · U_sabitᵀ
    for lora, tid, n_cik, gw in (("lora_gir", P.T_A_Q, 3 * d, yogun.attn.in_proj_weight.grad),
                                 ("lora_cik", P.T_A_O, d, yogun.attn.out_proj.weight.grad),
                                 ("lora_pkapi", P.T_A_PKAPI, hs, yogun.ffn.shared.gate.weight.grad),
                                 ("lora_pasagi", P.T_A_PASAGI, d, yogun.ffn.shared.down.weight.grad)):
        u = blok._w(tid, (r, n_cik), su, x0)
        assert float((getattr(blok, lora).grad - gw.t() @ u.t()).abs().max()) <= 1e-5, lora
    # uzmanlarda sabit girdi izdüşümünün varyansı 1/r (Tur-117b), 1/fan_in değil
    ua = P.uret(blok.anh_akapi, d * r, su, CPU).view(a["E"], d, r)
    assert float((blok.lora_kapi.grad - torch.bmm(ua.transpose(1, 2), gx.w_gate.grad)).abs().max()) <= 1e-5


def test_eski_kip_model_sayim_colab_ve_lr_sinifi():
    """Model kurulumu + sayım tutarlı; Colab yapıları `_eski` adıyla kipi seçer; `--lr-lora` verilmezse çarpanlar gizli matris
    lr'sini alır (Tur-117b reçetesi)."""
    m = P.tohumlu2_model(P.TIER, OV, NAMES, 3, CPU, rank=RANK, uyarlayici="eski")
    assert m.tohum_uyarlayici == "eski" and all(b.uyarlayici == "eski" for b in m.blocks)
    s = P.sayim(P.TIER, OV, len(NAMES), RANK, "eski")
    assert s["uyarlayici"] == "eski" and sum(int(p.numel()) for p in m.parameters()) == s["egitilebilir"]
    assert P.sayim(P.TIER, {}, 96, P.RANK, "eski")["toplam"] == PETA_F96           # temsil edilen model aynı
    assert P.sayim(P.TIER, {}, 96, P.RANK, "eski")["egitilebilir"] <= 0.70e9
    for yapi in ("peta_tohum_eski", "tera_tohum2_eski", "peta_mini_tohum_eski", "tera_mini_tohum2_eski"):
        assert yapi in C.YAPILAR and yapi in C.TOHUM2_YAPILARI and yapi in C.OLCUM_YAPILARI
        assert C.uyarlayici_kipi(yapi) == "eski"
    assert C.uyarlayici_kipi("peta_tohum") == "cikis" and C.uyarlayici_kipi("tera_tohum2") == "cikis"
    mm = C.model_kur("peta_mini_tohum_eski", NAMES24, 3, CPU)
    assert mm.tohum_uyarlayici == "eski" and C.model_kur("peta_mini_tohum", NAMES24, 3, CPU).tohum_uyarlayici == "cikis"
    opts = C.optimizatorler(mm, 1e-4, 0.0, "standart", 1e-3, 1e-3, 1e-3)
    assert opts["blocks.0.lora_gir"].param_groups[0]["lr"] == 1e-4
    assert opts["blocks.0.lora_kapi"].param_groups[0]["lr"] == 1e-4
    assert opts["blocks.0.b_gate"].param_groups[0]["lr"] == 1e-3


def test_eski_kip_ogrenir_ve_noktalama_ayni_gradyani_verir():
    """Eski kipte de: noktalamalı = noktalamasız gradyan, geri geçişten sonra taban tutulmaz (önbellek isabeti = blok sayısı),
    ve aynı toplu işte 30 adımda kayıp düşer."""
    def grad_al(ckpt: bool):
        m = P.tohumlu2_model(P.TIER, OV, NAMES, 3, CPU, rank=RANK, uyarlayici="eski")
        m.grad_checkpoint = ckpt
        torch.manual_seed(5)
        xb, yb = torch.randn(8, len(NAMES)), torch.randint(0, 2, (8,))
        loss = neural._compute_loss(m(xb), yb, {}, evid_anneal=0.1)
        loss.backward()
        return float(loss.detach()), {ad: p.grad.clone() for ad, p in m.named_parameters() if p.grad is not None}, m

    l1, g1, m1 = grad_al(True)
    l2, g2, _ = grad_al(False)
    assert l1 == l2 and set(g1) == set(g2)
    assert max(float((g1[k] - g2[k]).abs().max()) for k in g1) <= 1e-6
    assert P.sayac_oku(m1)["onbellek"] == len(m1.blocks)
    m = C.model_kur("peta_mini_tohum_eski", NAMES24, 3, CPU)
    opts = C.optimizatorler(m, 1e-3, 0.0, "standart", 1e-3, 1e-3, 1e-3)
    g = torch.Generator().manual_seed(0)
    xb, yb = torch.randn(64, 24, generator=g), torch.randint(0, 2, (64,), generator=g)
    kayip = [C.adim_at(m, opts, xb, yb, "standart", False, 0.1) for _ in range(30)]
    assert kayip[-1] < 0.9 * kayip[0]
    assert float(m.blocks[0].lora_gir.detach().abs().sum()) > 0 and float(m.blocks[0].lora_kapi.detach().abs().sum()) > 0
