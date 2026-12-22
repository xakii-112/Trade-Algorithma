"""Tur-117b — 27B TERA'yı ücretsiz Colab'da eğitilebilir kılan yerleşim: tohumdan yeniden üretilen taban + düşük ranklı eğitim.

Ön-kayıtlı T1 (eşdeğerlik) ve T2 (kesintili = kesintisiz) burada kilitlenir; ayrıca sayım (eğitilebilir pay, kayıt boyutu),
taban determinizmi/parmak izi, kayda giren/girmeyen tensörler ve RNG yalıtımı.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from nihai.ai import neural

pytestmark = pytest.mark.skipif(not neural.TORCH_AVAILABLE, reason="torch yok")
torch = neural.torch
nn = neural.nn

from research import tur117_colab as C  # noqa: E402
from research import tur117_tohumlu as H  # noqa: E402

KUCUK = dict(d_model=32, n_blocks=2, n_heads=2, expert_ffn=16, n_routed=8, top_k=2, shared_ffn=32, fusion_hidden=64)
ESIK = 512
NAMES = [f"f{i}" for i in range(6)]
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _karalama(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "OUT", tmp_path / "out")
    monkeypatch.setattr(H, "OUT", tmp_path / "out")


def _model(tohum: int = 7, rank: int = 2):
    return H.tohumlu_model("quant_transformer_tera", dict(KUCUK), NAMES, tohum, CPU, rank=rank, esik=ESIK)


def _referans(m, tohum: int = 7):
    """Yoğun referans: aynı gövde dışı (aynı tohumla aynı kurucu) + blokları AÇIKÇA tohumdan kurulmuş, W = W0 + U·V yazılı."""
    ref = neural._build_torch_model("quant_transformer_tera", NAMES, tohum, **{**KUCUK, "n_blocks": 1})
    bloklar = []
    for b in m.blocks:
        t = b._taban(CPU)
        with torch.no_grad():
            for ad, p in t.named_parameters():
                k = H._anahtar(ad)
                p.copy_(b.kucuk[k] if k in b.kucuk else b.agirlik(ad, p.detach()))
        bloklar.append(t)
    ref.blocks = nn.ModuleList(bloklar)
    with torch.no_grad():
        for (a1, p1), (a2, p2) in zip(m.named_parameters(), ref.named_parameters(), strict=False):
            if not a1.startswith("blocks.") and a1 == a2:
                p2.copy_(p1)
    return ref


# --------------------------------------------------------------------------- T1 eşdeğerlik
def test_t1_adim0_ve_v_sifirdan_farkliyken_acik_modelle_ayni():
    m = _model()
    x = torch.randn(16, len(NAMES), generator=torch.Generator().manual_seed(3))
    m.eval()
    ref = _referans(m).eval()
    with torch.no_grad():
        assert torch.allclose(m(x)["direction"], ref(x)["direction"], atol=1e-5)
        g = torch.Generator().manual_seed(5)
        for b in m.blocks:
            for v in b.lora_v.values():
                v.copy_(torch.randn(v.shape, generator=g) * 0.05)
    ref = _referans(m).eval()
    with torch.no_grad():
        a, r = m(x)["direction"], ref(x)["direction"]
    assert torch.allclose(a, r, atol=1e-5)
    assert float((a - _referans(_model())(x)["direction"]).abs().max()) > 1e-4   # V gerçekten etkili


def test_t1_v_gradyani_ut_dl_dw():
    m = _model()
    with torch.no_grad():
        g = torch.Generator().manual_seed(9)
        for b in m.blocks:
            for v in b.lora_v.values():
                v.copy_(torch.randn(v.shape, generator=g) * 0.05)
    ref = _referans(m)
    m.eval()
    ref.eval()
    x = torch.randn(12, len(NAMES), generator=torch.Generator().manual_seed(4))
    m(x)["direction"].square().sum().backward()
    ref(x)["direction"].square().sum().backward()
    n = 0
    for b, rb in zip(m.blocks, ref.blocks, strict=True):
        rp = dict(rb.named_parameters())
        for ad in b.buyuk:
            k = H._anahtar(ad)
            u = getattr(b, "lu__" + k)
            beklenen = torch.matmul(u.transpose(-1, -2), rp[ad].grad)
            assert torch.allclose(b.lora_v[k].grad, beklenen, atol=1e-5, rtol=1e-4), ad
            n += 1
        for k, p in b.kucuk.items():   # küçük tensörler doğrudan aynı gradyanı alır
            assert torch.allclose(p.grad, rp[k.replace("__", ".")].grad, atol=1e-5, rtol=1e-4), k
    assert n >= 2 * 6          # her blokta uzman + dikkat + paylaşımlı uzman matrisleri


# --------------------------------------------------------------------------- yapı + kayıt
def test_buyuk_agirlik_saklanmaz_kayda_yalniz_egitilebilir_girer():
    m = _model()
    sd = m.state_dict()
    for i, b in enumerate(m.blocks):
        assert b.buyuk, "eşik üstü tensör yok"
        taban = dict(b._taban(CPU).named_parameters())
        # eşik üstü (≥2-B) HER tensör tohumdan üretilir, altındakiler tam eğitilir — kümeler tam olarak bunlar
        assert set(b.buyuk) == {ad for ad, p in taban.items() if p.ndim >= 2 and p.numel() >= ESIK}
        assert "ffn.experts.w_gate" in b.buyuk
        assert {H._anahtar(ad) for ad in taban} - {H._anahtar(ad) for ad in b.buyuk} == set(b.kucuk)
        for ad in b.buyuk:
            assert f"blocks.{i}.{ad}" not in sd              # W0 hiçbir yerde tutulmaz
            assert f"blocks.{i}.lu__{H._anahtar(ad)}" not in sd   # U kalıcı değil (tohumdan)
            assert f"blocks.{i}.lora_v.{H._anahtar(ad)}" in sd
    assert all(p.requires_grad for p in m.parameters())


def test_taban_deterministik_parmak_izi_tohuma_bagli():
    a, b, c = _model(7), _model(7), _model(8)
    assert a.taban_parmak_izi == b.taban_parmak_izi != c.taban_parmak_izi
    t1, t2 = a.blocks[0]._taban(CPU), b.blocks[0]._taban(CPU)
    for (_, p1), (_, p2) in zip(t1.named_parameters(), t2.named_parameters(), strict=True):
        assert torch.equal(p1, p2)


def test_taban_uretimi_surec_rng_sini_bozmaz():
    m = _model()
    torch.manual_seed(123)
    beklenen = torch.rand(5)
    torch.manual_seed(123)
    m.blocks[0]._taban(CPU)
    assert torch.equal(torch.rand(5), beklenen)


def test_tam_27b_sayimi_egitilebilir_pay_ve_kayit():
    s = H.tohum_sayim()
    assert s["toplam"] == neural.theoretical_param_count("quant_transformer_tera", 25)
    assert s["egitilebilir_oran"] < 0.01                  # %0,7: tam-rank eğitim DEĞİL
    assert s["kayit_gb"] <= C.UCRETSIZ_DRIVE_GB / 2       # ücretsiz Drive'da iki kayıt sığar
    b = H.tohum_bellek(C.YAPILAR["tera_tohum"], 64, 25, False)
    assert b["toplam"] < C.kullanilabilir_gb(C.COLAB_GPU_GIB["T4"])


# --------------------------------------------------------------------------- T2 devam BİT-DENK
def _args(dizin: Path, *ek: str):
    return C.ayristirici().parse_args(
        ["--asama", "kosu", "--yapi", "tera_mini_tohum", "--veri", "sentetik", "--n-satir", "600", "--epok", "2",
         "--aygit", "cpu", "--kayit-dizini", str(dizin), "--gunluk", "1000", "--kayit-dk", "100000", *ek])


@pytest.mark.parametrize("yerlesim", C.YERLESIMLER)
def test_t2_tohumlu_kesintili_egitim_kesintisizle_bit_denk(tmp_path, yerlesim):
    tam = C.kosu(_args(tmp_path / "tam", "--yerlesim", yerlesim))
    d = tmp_path / "parcali"
    C.kosu(_args(d, "--yerlesim", yerlesim, "--adim-siniri", "4"))
    son = C.kosu(_args(d, "--yerlesim", yerlesim))
    sa, sb = tam["model"].state_dict(), son["model"].state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k
    assert tam["durum"]["gecmis"] == son["durum"]["gecmis"]
    # eğitim gerçekten bir şey değiştirdi (V sıfırdan ayrıldı)
    assert any(float(v.abs().max()) > 0 for b in son["model"].blocks for v in b.lora_v.values())


def test_t2_farkli_taban_kaydindan_devam_etmez(tmp_path, monkeypatch):
    C.kosu(_args(tmp_path, "--adim-siniri", "2"))
    gercek = H.tohumlu_model

    def bozuk(*a, **k):
        m = gercek(*a, **k)
        m.taban_parmak_izi = m.taban_parmak_izi + 1.0      # başka GPU'da farklı üretilmiş taban
        return m

    monkeypatch.setattr(H, "tohumlu_model", bozuk)
    with pytest.raises(SystemExit, match="taban_parmak_izi"):
        C.kosu(_args(tmp_path, "--adim-siniri", "2"))


def test_paket_tohumlu_modulu_tasir():
    assert "research/tur117_tohumlu.py" in C.PAKET_DOSYALARI
    assert {"tera_tohum", "tera_mini_tohum"} <= C.OLCUM_YAPILARI    # planlayıcının aday kümesine girmez


def test_bulgu_117_5_deterministik_kip_kosu_boyunca_acilir_sonra_geri_yuklenir(tmp_path):
    assert not torch.are_deterministic_algorithms_enabled()
    gorulen = []
    orj = C._kosu_govde

    def casus(a, saat):
        gorulen.append(torch.are_deterministic_algorithms_enabled())
        return orj(a, saat)

    C._kosu_govde = casus
    try:
        C.kosu(_args(tmp_path / "a", "--adim-siniri", "1"))
        C.kosu(_args(tmp_path / "b", "--adim-siniri", "1", "--deterministik", "0"))
    finally:
        C._kosu_govde = orj
    assert gorulen == [True, False]
    assert not torch.are_deterministic_algorithms_enabled()      # süreç ayarı geri yüklendi


def test_t4_colab_olcumu_karnede_tam_27b_gecti():
    """2026-11-07 ücretsiz Colab T4: tam 27B tohumlu eğitim adımı + yeni süreçte devam bit-denk (ekrandan aktarıldı)."""
    import json as _json

    k = _json.loads((Path(C.__file__).resolve().parents[1] / "data" / "tur117_colab_karne.json").read_text(encoding="utf-8"))
    t = k["tera_tohum_t4"]
    assert t["T4_gecti"] is True and t["olc"]["param"] == 27_199_380_594 and t["olc"]["sigdi"] is True
    assert t["olc"]["tepe_vram_gb"] < C.kullanilabilir_gb(C.COLAB_GPU_GIB["T4"])
    assert t["devam"]["bit_denk_tensor"] == t["devam"]["model_tensor"] == 719
    assert t["devam"]["kayip_kesintisiz_4"] == t["devam"]["kayip_kesintili_2_2"]
    assert t["devam"]["kayit_bayt"] / 1e9 <= C.UCRETSIZ_DRIVE_GB / 2
    assert k["t3"]["kapi"]["gecti"] is True


def test_defter_varsayilani_tam_27b_tohumlu():
    kod = "".join(c for t, c in C.DEFTER_HUCRELERI if t == "code")
    assert 'YAPI = "tera_tohum"' in kod and 'YERLESIM = "standart"' in kod
    assert "TAM-RANK eğitim" in "".join(c for t, c in C.DEFTER_HUCRELERI if t == "markdown")   # dürüstlük notu


def test_her_blok_gercek_teradaki_droppath_oranini_ve_kendi_tohumunu_alir():
    ov = {**KUCUK, "n_blocks": 3}
    m = H.tohumlu_model("quant_transformer_tera", ov, NAMES, 7, CPU, rank=2, esik=ESIK)
    with torch.device("meta"):
        gercek = neural._tier_class("quant_transformer_tera")(NAMES, **ov)
    tabanlar = [b._taban(CPU) for b in m.blocks]
    assert [t.dp1.p for t in tabanlar] == [b.dp1.p for b in gercek.blocks]      # 0, 0,05, 0,1
    assert len({b.tohum for b in m.blocks}) == 3
    w = [t.ffn.experts.w_gate for t in tabanlar]
    assert not torch.equal(w[0], w[1]) and not torch.equal(w[1], w[2])          # bloklar aynı başlamaz


def test_t5_tam_olcek_ogrenme_karnede_durust():
    """T5 (lr 1e-3) ıraksadı; T5b (lr 1,8e-4) AUC'yi yükseltti ama gövde KAPALI → ön-kayıtlı kapı GEÇMEDİ."""
    import json as _json

    k = _json.loads((Path(C.__file__).resolve().parents[1] / "data" / "tur117_colab_karne.json").read_text(encoding="utf-8"))
    t = k["t5"]
    assert t["T5"]["gecti"] is False and t["T5"]["adim_kayip_ort_4lu"] == sorted(t["T5"]["adim_kayip_ort_4lu"])  # artan = ıraksama
    e = t["T5b"]["epok"]
    assert e["auc"] >= 0.55 and e["kod"] == "KAPALI" and t["T5b"]["gecti"] is False
    assert max(t["T5b"]["adim_kayip_ort_4lu"]) < min(t["T5"]["adim_kayip_ort_4lu"][1:])   # ölçeklenen lr kararlı
    kaynak = Path(H.__file__).read_text(encoding="utf-8")
    assert "T5b SONUCU (koşudan sonra): GEÇMEDİ" in kaynak       # ön-kayıt metnine sonuç yazıldı, hüküm yükseltilmedi


def test_t5c_tam_27b_lr_vektor_karnede_durust():
    """T5c (1-B tensörlere ayrı lr): yayılım açıldı ama eşiğin altında → KAPALI, kapı GEÇMEDİ; hüküm yükseltilmez."""
    kok = Path(C.__file__).resolve().parents[1]
    t = json.loads((kok / "data" / "tur117_colab_karne.json").read_text(encoding="utf-8"))["t5"]
    c, b = t["T5c"], t["T5b"]
    assert c["lr"] == b["lr"] and c["lr_vektor"] == 1e-3 and "lr_vektor" not in b     # tek fark --lr-vektor
    e = c["epok"]
    assert e["auc"] >= 0.55 and e["kod"] == "KAPALI" and c["gecti"] is False
    assert b["epok"]["p_std"] < e["p_std"] < neural._BODY_PSTD_MIN                          # açıldı ama eşiğe varmadı
    assert e["brier"] < b["epok"]["brier"]
    assert "T5c SONUCU (koşudan sonra): GEÇMEDİ" in Path(H.__file__).read_text(encoding="utf-8")
    assert "{T5C_SONUC}" not in (kok / "docs" / "TUR117_RAPORU_2026-11-07.md").read_text(encoding="utf-8")


def test_t6_iki_dongulu_tam_27b_karnede_durust():
    """T6: döngü devri çalıştı (72 → 144, yeni süreç), ama son epokta kapı GEÇMEDİ; tepe 2. epokta, hüküm son epoktan."""
    kok = Path(C.__file__).resolve().parents[1]
    k = json.loads((kok / "data" / "tur117_colab_karne.json").read_text(encoding="utf-8"))
    t, c = k["t6"], k["t5"]["T5c"]
    assert t["kurulum"]["lr"] == c["lr"] and t["kurulum"]["lr_vektor"] == c["lr_vektor"] and t["kurulum"]["epok"] == 4
    d1, d2 = t["donguler"]
    assert (d1["bitis_adim"], d1["neden"]) == (72, "adim_siniri") and (d2["baslangic_adim"], d2["bitis_adim"]) == (72, 144)
    assert d2["neden"] == "bitti" and "DEVAM: kayit_000000072" in d2["devam_satiri"]
    ep = t["epoklar"]
    assert [e["epok"] for e in ep] == [1, 2, 3, 4]
    son = ep[-1]
    assert son["auc"] < 0.55 and son["kod"] == "KAPALI" and t["gecti"] is False           # hüküm SON epoktan
    assert max(e["p_std"] for e in ep) < neural._BODY_PSTD_MIN                              # hiçbir epokta açılmadı
    assert max(ep, key=lambda e: e["auc"])["epok"] == 2                                     # tepe ara epokta: kapı onu saymaz
    assert ep[-1]["egitim_kayip"] < ep[0]["egitim_kayip"] and ep[-1]["auc"] < ep[1]["auc"]   # kayıp düşerken ayrım geriledi
    assert "T6 SONUCU (koşudan sonra): GEÇMEDİ" in Path(H.__file__).read_text(encoding="utf-8")



def test_lr_vektor_yalniz_1b_tensorlere_uygulanir():
    m = _model()
    opts = C.optimizatorler(m, 1.8e-4, 0.0, "standart", lr_vektor=1e-3)
    params = dict(m.named_parameters())
    for ad, o in opts.items():
        beklenen = 1e-3 if params[ad].ndim < 2 else 1.8e-4
        assert o.param_groups[0]["lr"] == beklenen, ad
    assert any(params[a].ndim < 2 for a in opts) and any(params[a].ndim >= 2 for a in opts)
    # verilmezse eski davranış: herkes aynı lr
    assert {o.param_groups[0]["lr"] for o in C.optimizatorler(_model(), 2e-4, 0.0, "standart").values()} == {2e-4}


def test_lr_vektor_kimlige_yalniz_verilince_girer(tmp_path):
    a = C.kosu(_args(tmp_path / "a", "--adim-siniri", "1"))
    assert "lr_vektor" not in json.loads(
        (C.son_kayit(tmp_path / "a") / "meta.json").read_text(encoding="utf-8"))["kimlik"]
    C.kosu(_args(tmp_path / "b", "--adim-siniri", "1", "--lr-vektor", "0.001"))
    assert json.loads((C.son_kayit(tmp_path / "b") / "meta.json").read_text(encoding="utf-8"))["kimlik"]["lr_vektor"] == 0.001
    with pytest.raises(SystemExit, match="KİMLİK"):
        C.kosu(_args(tmp_path / "b", "--adim-siniri", "1"))          # lr_vektor değişince devam reddedilir
    del a


def test_lr_cikis_yalniz_baslik_son_katmanina_uygulanir():
    """T7: genişlik ölçeklemesi fan_in'i büyümeyen başlık çıkış katmanına uygulanmaz; verilmezse eski davranış."""
    m = _model()
    cikis = C.cikis_katmanlari(m)
    assert cikis and all(a.split(".")[0].endswith("_head") and a.endswith(".weight") for a in cikis)
    params = dict(m.named_parameters())
    assert "direction_head.net.3.weight" in cikis and "direction_head.net.0.weight" not in cikis
    opts = C.optimizatorler(m, 1.8e-4, 0.0, "standart", lr_vektor=1e-3, lr_cikis=1e-3)
    for ad, o in opts.items():
        beklenen = 1e-3 if (ad in cikis or params[ad].ndim < 2) else 1.8e-4
        assert o.param_groups[0]["lr"] == beklenen, ad
    eski = C.optimizatorler(_model(), 1.8e-4, 0.0, "standart", lr_vektor=1e-3)
    assert all(o.param_groups[0]["lr"] == 1.8e-4 for a, o in eski.items() if a in cikis)


def test_lr_cikis_kimlige_yalniz_verilince_girer(tmp_path):
    C.kosu(_args(tmp_path / "a", "--adim-siniri", "1"))
    assert "lr_cikis" not in json.loads(
        (C.son_kayit(tmp_path / "a") / "meta.json").read_text(encoding="utf-8"))["kimlik"]
    C.kosu(_args(tmp_path / "b", "--adim-siniri", "1", "--lr-cikis", "0.001"))
    assert json.loads((C.son_kayit(tmp_path / "b") / "meta.json").read_text(encoding="utf-8"))["kimlik"]["lr_cikis"] == 0.001
    with pytest.raises(SystemExit, match="KİMLİK"):
        C.kosu(_args(tmp_path / "b", "--adim-siniri", "1"))


def test_t7_cikis_lr_teshisi_curudu_karnede_durust():
    """T7: tek fark --lr-cikis; yayılım ~değişmedi → KAPALI, GEÇMEDİ; teşhisin çürüdüğü ön-kayda yazıldı."""
    kok = Path(C.__file__).resolve().parents[1]
    k = json.loads((kok / "data" / "tur117_colab_karne.json").read_text(encoding="utf-8"))
    t7, c = k["t7"], k["t5"]["T5c"]
    assert t7["kurulum"]["lr"] == c["lr"] and t7["kurulum"]["lr_vektor"] == c["lr_vektor"]
    assert t7["kurulum"]["lr_cikis"] == 1e-3 and t7["kurulum"]["epok"] == 1                  # tek fark
    e = t7["epok"]
    assert e["auc"] >= 0.55 and e["kod"] == "KAPALI" and t7["gecti"] is False
    assert e["p_std"] < neural._BODY_PSTD_MIN and e["p_std"] / c["epok"]["p_std"] < 2.0      # 5,6× lr → <2× yayılım
    assert max(t7["adim_kayip_ort_4lu"]) < 1.5                                                # durdurma kuralı tetiklenmedi
    kaynak = Path(H.__file__).read_text(encoding="utf-8")
    assert "T7 SONUCU (koşudan sonra): GEÇMEDİ" in kaynak and "TEŞHİS ÇÜRÜDÜ" in kaynak


def test_gamma_baslangic_yalniz_gammalari_doldurur_ve_kimlige_girer(tmp_path):
    """T8: --gamma-baslangic tüm LayerScale γ'larını doldurur, başka tensöre dokunmaz; kimliğe yalnız verilince girer."""
    m = _model()
    once = {a: p.detach().clone() for a, p in m.named_parameters()}
    n = C.gamma_doldur(m, 0.1)
    gam = [a for a in once if a.endswith("gamma")]
    assert n == len(gam) > 0
    for a, p in m.named_parameters():
        if a.endswith("gamma"):
            assert torch.all(p == 0.1), a
        else:
            assert torch.equal(p, once[a]), a
    C.kosu(_args(tmp_path / "a", "--adim-siniri", "1"))
    assert "gamma_baslangic" not in json.loads(
        (C.son_kayit(tmp_path / "a") / "meta.json").read_text(encoding="utf-8"))["kimlik"]
    C.kosu(_args(tmp_path / "b", "--adim-siniri", "1", "--gamma-baslangic", "0.1"))
    assert json.loads(
        (C.son_kayit(tmp_path / "b") / "meta.json").read_text(encoding="utf-8"))["kimlik"]["gamma_baslangic"] == 0.1


def test_t8_gamma_baslangici_karnede_durust():
    """T8: γ=0,1 başlangıçta gövdeyi açtı (ölçüm), eğitim yayılımı eşiğin altına indirdi → GEÇMEDİ; AUC eşiği sağlandı."""
    kok = Path(C.__file__).resolve().parents[1]
    k = json.loads((kok / "data" / "tur117_colab_karne.json").read_text(encoding="utf-8"))
    olc = {r["gamma"]: r for r in k["t7"]["gamma_olcumu_egitimsiz"]["sonuc"]}
    assert olc[1e-4]["kod"] == "KAPALI" and olc[0.01]["kod"] == "ACIK" and olc[0.1]["kod"] == "ACIK"
    assert olc[1e-4]["p_std"] < olc[0.01]["p_std"] < olc[0.1]["p_std"]                      # yayılım γ ile büyür
    t8 = k["t8"]
    assert t8["kurulum"]["gamma_baslangic"] == 0.1 and "lr_cikis" not in t8["kurulum"]
    assert t8["baslangic"]["p_std"] == pytest.approx(olc[0.1]["p_std"], rel=1e-6)            # ölçümle aynı başlangıç
    e = t8["epok"]
    assert e["auc"] >= 0.55 and e["kod"] == "KAPALI" and t8["gecti"] is False               # kapı ikisini birden ister
    assert e["p_std"] < t8["baslangic"]["p_std"] / 10                                         # eğitim yayılımı çökertti
    assert "T8 SONUCU (koşudan sonra): GEÇMEDİ" in Path(H.__file__).read_text(encoding="utf-8")


def test_t9_mup_lr_tam_27b_kapiyi_gecti_karnede_durust():
    """T9: γ 0,1 + μP lr (1/fan_in) → AUC ≥ 0,55 VE ACIK: kapı GEÇTİ; kapısız Brier < 0,25 sağlanmadı ve öyle yazılı."""
    kok = Path(C.__file__).resolve().parents[1]
    k = json.loads((kok / "data" / "tur117_colab_karne.json").read_text(encoding="utf-8"))
    t9, t8 = k["t9"], k["t8"]
    assert t9["kurulum"]["gamma_baslangic"] == t8["kurulum"]["gamma_baslangic"] == 0.1
    assert t9["kurulum"]["lr"] == pytest.approx(1e-3 * 64 / 2048) and t9["kurulum"]["lr_cikis"] == 1e-3   # μP: 1/fan_in
    e = t9["epok"]
    assert e["auc"] >= 0.55 and e["p_std"] >= neural._BODY_PSTD_MIN and e["kod"] == "ACIK" and t9["gecti"] is True
    assert e["p_std"] > t8["epok"]["p_std"] and e["brier"] < t8["epok"]["brier"]          # T8'deki çöküş yok
    assert e["brier"] > 0.25 and "SAĞLANMADI" in t9["neden"]                               # açık kalan ölçüt saklanmaz
    assert max(t9["adim_kayip_ort_4lu"]) < 1.5
    assert "T9 SONUCU (koşudan sonra): GEÇTİ" in Path(H.__file__).read_text(encoding="utf-8")


def test_defter_t9_receteli_ve_kaydi_drivea_yazar():
    """Defter kapıyı geçen T9 reçetesini taşır; kayıt dizini Drive'da (T10: çalışma zamanı kapanınca /content silindi)."""
    kod = "".join(c for t, c in C.DEFTER_HUCRELERI if t == "code")
    for parca in ("LR = 0.00003125", "LR_CIKIS = 0.001", "LR_VEKTOR = 0.001", "GAMMA = 0.1",
                  "--gamma-baslangic {GAMMA}", "--lr-cikis {LR_CIKIS}", "--lr-vektor {LR_VEKTOR}"):
        assert parca in kod, parca
    assert 'KOK = "/content/drive/MyDrive/' in kod and "--kayit-dizini {KOK}/kayit/" in kod and "drive.mount" in kod
    k = json.loads((Path(C.__file__).resolve().parents[1] / "data" / "tur117_colab_karne.json").read_text(encoding="utf-8"))
    d1 = k["t10"]["T10c"]["dongu1"]                                                       # defterin yolu: Drive kaydı
    assert d1["neden"] == "sure" and d1["bitis_adim"] == 133 and "kayit_000000133" in d1["drive_dogrulama"]


def test_t10_gercek_veri_iki_dongu_makine_degisimi_karnede_durust():
    """T10: gerçek veride iki döngü + makine değişimi (Drive) çalıştı; kapı GEÇMEDİ (AUC ~0,50, KAPALI) ve öyle yazılı."""
    kok = Path(C.__file__).resolve().parents[1]
    t10 = json.loads((kok / "data" / "tur117_colab_karne.json").read_text(encoding="utf-8"))["t10"]
    c = t10["T10c"]
    assert c["dongu1"]["neden"] == "sure" and c["dongu1"]["bitis_adim"] == 133
    assert c["dongu2"]["devam_satiri"].startswith("DEVAM: kayit_000000133") and "YENİ" in c["dongu2"]["makine"]
    assert c["dongu2"]["bitis"]["neden"] == "bitti" and c["dongu2"]["bitis"]["adim"] == 203
    e = t10["epok"]
    assert e["auc"] < 0.55 and e["kod"] == "KAPALI" and t10["gecti"] is False
    assert e["brier"] > t10["test_taban_orani"] * (1 - t10["test_taban_orani"])           # sabit tahminden kötü
    assert e["p_std"] < c["baslangic"]["p_std"] / 10                                        # yayılım eğitimde çöktü
    assert "T10 SONUCU (koşudan sonra): GEÇMEDİ" in Path(H.__file__).read_text(encoding="utf-8")
