"""Tur-134 (B) — Gemini 6./7. nesil denetimlerinin ARAŞTIRMA hattı bulguları: Tur-133 backtest motoru, gölge terfi kapısı,
pairs, quant_ml arındırması, shadow_decision bölmesi, veri deposu, eğitim betikleri, PETA/27B Colab hattı, ileri defter
teşhisi. Ağ yok; diske yazan her şey tmp_path altında.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

KOK = Path(__file__).resolve().parents[1]


def _oku(yol: str) -> str:
    return (KOK / yol).read_bytes().decode("utf-8-sig")


# =========================================================================== Tur-133 backtest (K12–K14, Y27, Y28, M23–M27)
def test_134_k14_plasebo_bag_ve_nan():
    from research import tur133_backtest as B
    assert B.plasebo_hukmu(0.03, np.full(1000, 0.03))["hukum"] == "ETKISIZ"          # bağ → orta sıra 0,5
    assert B.plasebo_hukmu(0.0, np.zeros(1000))["hukum"] == "ETKISIZ"
    assert B.plasebo_hukmu(float("nan"), np.linspace(0.01, 0.05, 1000))["hukum"] == "OLCULEMEDI"
    assert B.plasebo_hukmu(0.001, np.r_[np.linspace(0.01, 0.05, 999), np.nan])["hukum"] == "RISK_AZALTIYOR"


def test_134_y28_sabit_seri_sharpe_ve_onyukleme_nan_cekimleri():
    from research import tur133_backtest as B
    assert math.isnan(B.sharpe(np.full(20, 0.01)))
    rng = np.random.default_rng(0)
    b = rng.normal(0.001, 0.01, 20)
    assert B.onyukleme_fark(np.full(20, 0.01), b, "sharpe", tekrar=500)["hukum"] == "OLCULEMEDI"
    a1 = np.r_[0.01, np.zeros(49)]
    d = B.onyukleme_fark(a1, rng.normal(0.001, 0.01, 50), "sharpe", tekrar=500)
    assert d["hukum"] == "OLCULEMEDI" and d["nan_pay"] > 0.01


def test_134_m25_m27_logit_dusus_izgara_hedef_qlike():
    from research import tur117_colab as C
    from research import tur133_backtest as B
    assert B.platt(np.array([1e-9]), 1.0, 0.0)[0] == pytest.approx(C.platt_uygula({"a": 1.0, "b": 0.0}, np.array([1e-9]))[0])
    assert B.en_buyuk_dusus(np.array([-1.5, -1.5])) == -1.0
    with pytest.raises(ValueError, match="yinelenen"):
        B.izgara(np.array(["2026-01-02", "2026-01-02"], dtype="datetime64[D]"), np.array(["A", "A"]),
                 np.array([12, 12]))
    with pytest.raises(ValueError):
        B.hedef_agirlik(np.array([0.1, 0.2]), float("nan"))
    with pytest.raises(ValueError):
        B.eslem_kur(np.array([]), np.array([]))
    assert math.isfinite(B.qlike(np.array([1e200, 0.1]), np.array([1e-200, 0.1])))


def test_134_k12_zincir_dolulugu_seyrek_kume():
    from research import tur133_backtest as B
    gun = np.repeat(np.array(["2026-01-02", "2026-01-05"], dtype="datetime64[D]"), 9)
    sym = np.array(["A"] * 18)
    bar = np.tile(np.array(list(B.KOL_A) + list(B.KOL_B)), 2)
    assert B.zincir_dolulugu(B.izgara(gun, sym, bar)) == pytest.approx(1.0)
    m = np.zeros(18, bool)
    m[[0, 9]] = True
    assert B.zincir_dolulugu(B.izgara(gun[m], sym[m], bar[m])) == pytest.approx(1 / 5)
    s = _oku("research/tur133_backtest.py")
    assert 'kural[ad] = {**kural[ad], "hukum": "OLCULEMEDI_SEYREK", "net_hukum_bilgi": kural[ad]["hukum"]}' in s


def test_134_y27_jensen_ve_m23_m26_kaynak_sozlesmesi():
    s = _oku("research/tur133_backtest.py")
    assert 'smear = float(np.sqrt(np.mean(np.exp(2.0 * artik))))' in s and "rv12 * np.exp(a + b * L) * smear" in s
    assert "sharpe(g[\"brut\"])" in s and '"uzun_satir_orani": float(np.mean(sig[x] < t))' in s


def test_134_k13_tahmin_kapisi_ve_backtest_reddi(tmp_path):
    from research import tur133_backtest as B
    s = _oku("research/tur133_backtest.py")
    assert 'raise SystemExit(f"D_DENETIM_TAM_KALDI' in s and "bool(np.isfinite(eski).all())" in s
    p = np.array([0.4, float("nan")], dtype=np.float32)
    np.save(tmp_path / "p_bt.npy", p)
    import hashlib
    (tmp_path / "tahmin.json").write_text(json.dumps({"md5_p_bt": hashlib.md5(p.tobytes()).hexdigest(),
                                                       "d_denetim_tam": {"gecti": False}, "kalibrator": None}),
                                          encoding="utf-8")
    np.savez(tmp_path / "bt.npz", y=np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="d_denetim_tam"):
        B.backtest(tmp_path, tmp_path / "bt.npz", "yok")


def test_134_m27_satir_eslestir_eksi_sifir_ve_yinelenen_alt():
    from research import tur133_backtest as B
    X = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    assert B.satir_eslestir(X, np.array([[-0.0, 1.0]], dtype=np.float32)).tolist() == [0]
    Xn = np.array([[-0.0, 1.0], [2.0, 3.0]], dtype=np.float32)              # büyük kümede −0,0
    assert B.satir_eslestir(Xn, np.array([[0.0, 1.0]], dtype=np.float32)).tolist() == [0]
    with pytest.raises(ValueError, match="yinelenen"):
        B.satir_eslestir(X, np.array([[2.0, 3.0], [2.0, 3.0]], dtype=np.float32))


# =========================================================================== Y26 / M28 — gölge terfi kapısı
def test_134_y26_varyans_kolonu_olasilik_sanilmaz():
    from research import shadow_promote as sp
    har = np.linspace(8e-9, 0.0716, 1000)
    assert sp._thresholds(har, olasilik=False) == sorted(sp._thresholds(har, olasilik=False))
    assert sp._thresholds(har, olasilik=False)[0] < 0.02
    assert sp._thresholds(har) != sp._OLASILIK_IZGARASI                # beyansız: ızgarayı kapsamayan veri → çeyrek
    assert sp._thresholds(np.linspace(0.3, 0.7, 50)) == sp._OLASILIK_IZGARASI
    assert sp._thresholds(np.linspace(0.0, 0.2, 50), olasilik=True) == sp._OLASILIK_IZGARASI   # beyan veriden önce
    k = {x["key"]: x for x in sp.SURFACES}
    assert k["har_rv_fc"]["olasilik"] is False and k["meta_pwin"]["olasilik"] is True
    q = np.quantile(np.array([3.676e-6, 1e-5, 2e-5, 4e-5, 9e-5]), [0.2])[0]
    assert any(abs(t - q) / q < 1e-9 for t in sp._thresholds(np.array([3.676e-6, 1e-5, 2e-5, 4e-5, 9e-5]), False))


def test_134_m28_ai_veto_ai_side_havuzu():
    from research import shadow_promote as sp
    satir = []
    for i in range(100):
        satir.append({"hit": "1", "fwd_ret_pct": str(0.1 if i % 2 else -0.1), "direction": "+", "pwin_side": "",
                      "ai_side": "LONG", "ai_veto": str(i % 2), "ts": f"2026-08-{1 + i % 28:02d}T15:00:00",
                      "bar_ts": f"2026-08-{1 + i % 28:02d}T15:00:00", "symbol": "A"})
    r = sp.run(satir, min_side=10)
    assert r["surfaces"]["ai_veto"]["n"] == 100
    assert next(x for x in sp.SURFACES if x["key"] == "ai_veto")["u"] == "ai"


# =========================================================================== pairs (K6, K7, Y1)
def test_134_k7_negatif_beta_bacagi():
    from research import pairs_test as PT
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    z = np.array([0.0, 2.5, 0.0, 0.0, 0.0])
    beta = np.full(5, -1.0)
    kw = dict(z_entry=2.0, z_exit=0.5, z_stop=3.5, cost_bps=0.0, involves_removed=False)
    _, tr1 = PT.simulate_pair(dates, np.array([100, 100, 90, 90, 90.]), np.array([100, 100, 90, 90, 90.]), z, beta, **kw)
    _, tr2 = PT.simulate_pair(dates, np.array([100, 100, 110, 110, 110.]), np.array([100, 100, 90, 90, 90.]), z, beta,
                              **kw)
    assert tr1[0]["net_ret"] == pytest.approx(0.10) and tr2[0]["net_ret"] == pytest.approx(0.0, abs=1e-12)


def test_134_k6_duzeltilmis_dosya_tercih_edilir(monkeypatch, tmp_path):
    from research import pairs_test as PT
    pd.DataFrame({"timestamp": pd.bdate_range("2021-07-28", periods=4), "close": [12.95, 12.95, 100.6, 100.6]}
                 ).to_csv(tmp_path / "GE_1d.csv", index=False)
    pd.DataFrame({"timestamp": pd.bdate_range("2021-07-28", periods=4), "close": [103.6, 103.6, 100.6, 100.6]}
                 ).to_csv(tmp_path / "GE_1d_all.csv", index=False)
    pd.DataFrame({"timestamp": pd.bdate_range("2021-07-28", periods=4), "close": [1.0, 2.0, 3.0, 4.0]}
                 ).to_csv(tmp_path / "XX_1d.csv", index=False)
    monkeypatch.setattr(PT, "_HIST_DIR", tmp_path)
    p = PT.load_panel()
    assert list(p.columns) == ["GE"] and float(p["GE"].pct_change().abs().max()) < 0.05


def test_134_y1_bos_gunler_sifirla_doldurulur():
    s = _oku("research/pairs_test.py")
    assert "daily = daily.reindex(takvim.union(daily.index)).fillna(0.0)" in s


# =========================================================================== K8 — quant_ml arındırması
def test_134_k8_bar_ufkuyla_arindirma_ve_kilitli_yedek():
    from research import quant_ml as QM
    b = pd.bdate_range("2019-10-01", "2020-02-15").difference(
        pd.to_datetime(["2019-12-24", "2019-12-25", "2019-12-26", "2019-12-31", "2020-01-01"]))
    g = np.array(["X|A"] * len(b))
    m = QM.egitim_maskesi(b, 2020, 22, g)
    sizan = [i for i in np.flatnonzero(m) if b[i + 22] >= pd.Timestamp("2020-01-01")]
    assert sizan == [] and m.sum() > 0
    eski = np.asarray(b < pd.Timestamp("2020-01-01") - pd.Timedelta(days=int(22 * 7 / 5) + 3))
    np.testing.assert_array_equal(QM.egitim_maskesi(b, 2020, 22), eski)        # σ_ML21 ön-kaydı bit-denk
    P = pd.DataFrame({"sembol": "A", "piyasa": "X"}, index=b)
    assert QM.grup_anahtari(P)[0] == "X|A"


# =========================================================================== K9 / Y9 — shadow_decision
def test_134_k9_tarihle_bolme_ve_y9_sifir_fazlalik():
    from research import shadow_decision_backtest as SDB
    dA = pd.bdate_range("2025-07-01", periods=120)
    dB = dA[-80:]
    bars = {"AAPL": pd.DataFrame({"close": np.linspace(100, 120, 120)}, index=dA),
            "NBIS": pd.DataFrame({"close": np.linspace(50, 60, 80)}, index=dB)}
    with patch.object(SDB.shadow_runner, "_resolve_watchlist", return_value=["AAPL", "NBIS"]), \
            patch.object(SDB.shadow_runner, "_fetch_bars", side_effect=lambda p, s, lookback_bars: bars[s]), \
            patch.object(SDB.shadow_runner, "_closes_from", side_effect=lambda df, s: df["close"].to_numpy(float)), \
            patch("nihai.data.data_provider.get_provider", return_value=object()):
        ctxs = SDB._collect(days=60, horizon=5, exec_lag=1, max_symbols=2, step=1)
    assert all(c["t"] is not None for c in ctxs)
    yakalanan = {}

    def _eval(c, lam, cost):
        yakalanan.setdefault("bolmeler", []).append(c)
        return {"n_yonlu": 1, "FAZLALIK_vs_hep_long": 0.0}

    with patch.object(SDB, "_collect", return_value=ctxs), patch.object(SDB, "_eval_lambda", side_effect=_eval):
        SDB.lambda_sweep(lambdas=[0.5])
    ic, oos = yakalanan["bolmeler"][0], yakalanan["bolmeler"][1]
    assert max(c["t_son"] for c in ic) < min(c["t"] for c in oos)               # gelecek sızıntısı + arındırma
    fake = {0.5: ({"n_yonlu": 10, "FAZLALIK_vs_hep_long": 0.0}, {"n_yonlu": 10, "FAZLALIK_vs_hep_long": 1.5}),
            0.1: ({"n_yonlu": 10, "FAZLALIK_vs_hep_long": -0.5}, {"n_yonlu": 10, "FAZLALIK_vs_hep_long": -0.5})}
    say: dict = {}

    def me(c, lam, cost):
        i = say.get(lam, 0)
        say[lam] = i + 1
        return fake[lam][i]

    with patch.object(SDB, "_collect", return_value=[{"symbol": "A", "i": j, "t": None, "hist": np.ones(70),
                                                      "mom": 0.1, "fwd": 0.01} for j in range(10)]), \
            patch.object(SDB, "_eval_lambda", side_effect=me):
        r = SDB.lambda_sweep(lambdas=[0.5, 0.1])
    assert r["lambda_yildiz"] == 0.5 and r["VERDIKT_KOD"] == "DOGRULANDI"


# =========================================================================== veri_deposu (K10, Y6, Y7, O7)
def test_134_k10_az_ortusmede_bolunme_yakalanir(tmp_path):
    from research import veri_deposu as VD
    kok = tmp_path / "sip"
    kok.mkdir()
    t1 = pd.DatetimeIndex(["2026-06-05 13:30", "2026-06-05 13:31", "2026-06-05 13:32"], name="timestamp").as_unit("us")
    VD.yaz(pd.DataFrame({c: 1000.0 for c in VD.SIP_KOLON}, index=t1), VD.hedef_yol(kok, "NVDA", 2026))
    t2 = pd.DatetimeIndex(["2026-06-05 13:30", "2026-06-05 13:31", "2026-06-05 13:32", "2026-06-08 13:30"],
                          name="timestamp").as_unit("us")
    yeni = pd.DataFrame({c: 100.0 for c in VD.SIP_KOLON}, index=t2)
    cagri = []
    with patch.object(VD, "hisse_yeniden", side_effect=lambda *a, **k: cagri.append(a) or {"yeniden": True}):
        VD.hisse_guncelle("NVDA", pd.Timestamp("2026-06-09"), kok=kok, noral_dir=tmp_path / "x",
                          cek=lambda s, a, z: yeni[(yeni.index >= a) & (yeni.index < z)])
    assert cagri, "10:1 bölünme sonrası tam yeniden indirme tetiklenmeliydi"


def test_134_y6_y7_o7_veri_deposu_kucukler(tmp_path):
    from research import veri_deposu as VD
    T = pd.Timestamp
    assert VD.ay_gerekli("2026-03", T("2026-03-14 23:59"), T("2026-04-01"), "BREAK") is True
    assert VD.ay_gerekli("2026-03", T("2026-03-14 23:59"), T("2026-04-01"), "BREAK", {"2026-03"}) is False
    with pytest.raises(ValueError):
        VD.hedef_yol(tmp_path, "../kacis", 2026)
    satir = {c: "1" for c in VD.KLINE_KOLON}
    satir.update(open_time="1700000000000", trades="")
    ikinci = dict(satir, open_time="1700000060000", trades="3")
    out = VD.kline_bicim(pd.DataFrame([satir, ikinci]))
    assert len(out) == 1 and int(out["trades"].iloc[0]) == 3
    s = _oku("research/veri_deposu.py")
    assert "except FileExistsError:" in s and "t.tz_convert(UTC) if t.tzinfo is not None" in s


# =========================================================================== eğitim betikleri (Y2, Y3, O5c)
def test_134_y2_etiketsiz_on_egitim_verisi_ve_kart(tmp_path):
    from nihai.signals.meta_features import FEATURE_NAMES
    from research import train_neural as TN
    p = tmp_path / "u.csv"
    pd.DataFrame(np.zeros((10, len(FEATURE_NAMES))), columns=FEATURE_NAMES).to_csv(p, index=False)
    X, ad = TN.load_unlabeled_X(str(p))
    assert X.shape == (10, len(FEATURE_NAMES)) and ad == list(FEATURE_NAMES)
    s = _oku("research/train_neural.py")
    assert '"cv_on_pretrained": False' in s and "X_pre, pre_names = load_unlabeled_X(args.pretrain_dataset)" in s
    assert "test fold'u tek sınıflı" in s


def test_134_y3_pead_tek_fold_dayanikli_vermez(capsys):
    from research import train_pead_ml as PEAD
    df = pd.DataFrame(np.zeros((100, len(PEAD.PEAD_FEATURES))), columns=PEAD.PEAD_FEATURES)
    df["entry_time"] = pd.date_range("2024-01-01", periods=100, freq="D").astype(str)
    df["label"] = np.concatenate([np.tile([0, 1], 25), np.zeros(5), np.ones(45)])
    df["pnl"] = np.where(df["label"] == 1, 100.0, -100.0)
    df["removed_since"] = 0
    df[PEAD.PEAD_FEATURES[0]] = np.arange(100, dtype=float)

    class M:
        def predict_proba(self, X):
            return np.where(X[:, 0] >= 55, 0.9, 0.1)

    with patch.object(PEAD, "_build_model", return_value=M()):
        PEAD.run_purged(df, "logistic", features=PEAD.PEAD_FEATURES, folds=2, embargo_frac=0.05, thr=0.55, l2=1.0)
    assert "DAYANIKLI (yine" not in capsys.readouterr().out


# =========================================================================== PETA / 27B Colab hattı (Y4, Y5, O4, Y29, Y30)
def test_134_y4_peta_onbellek_esit_toplamli_farkli_girdi():
    torch = pytest.importorskip("torch")
    from research import tur120_peta as PETA
    torch.manual_seed(0)
    a = {"d": 16, "bas": 2, "h": 8, "E": 4, "k": 2, "hs": 16, "dropout": 0.0, "dpm": 0.0, "n_blok": 1, "gamma": 0.1}
    blk = PETA.TohumBlok2(a, tohum=42, blok=0, dp=0.0, rank=2, uyarlayici="cikis")
    blk.train()
    f1 = torch.randn(4, 16)
    f1 = f1 - f1.mean()
    f2 = f1.clone()
    f2[0, 0] += 1.0
    f2[1, 0] -= 1.0
    top_i = torch.tensor([[0, 1], [0, 1], [2, 3], [2, 3]])
    top_p = torch.full((4, 2), 0.5)
    blk._uzmanlar(f1, top_i, top_p)
    o2 = blk._uzmanlar(f2, top_i, top_p)
    blk._onb = None
    assert blk.sayac["onbellek"] == 0 and torch.allclose(o2, blk._uzmanlar(f2, top_i, top_p))


def test_134_y5_o4_peta_eski_kip_ve_nan_hukum():
    from research import tur120_peta as PETA
    s = _oku("research/tur120_peta.py")
    assert s.count("uyarlayici=kip") >= 3
    assert PETA.ust_hukmu(float("nan"), float("nan")) == "OLCULEMEDI"
    assert PETA.ust_hukmu(0.05, float("nan")) == "BELIRSIZ"
    assert PETA.kaynak_hukmu(float("nan"), float("nan")) == "OLCULEMEDI"
    assert PETA.damitma_kaynak_hukmu(float("nan"), float("nan")) == "OLCULEMEDI"
    y = np.r_[np.zeros(49), 1.0]
    r = PETA.eslestirilmis_onyukleme(y, np.linspace(0, 1, 50), np.linspace(1, 0, 50), tekrar=200)
    assert "nan_pay" in r and (r["nan_pay"] <= 0.01 or math.isnan(r["alt"]))


def test_134_y30_colab_kaydet_saglam_kaydi_yazimdan_once_silmez(tmp_path):
    torch = pytest.importorskip("torch")
    from research import tur117_colab as C
    m = torch.nn.Linear(2, 1)
    kim, dur = {"yapi": "t"}, {"adim": 100, "epok": 0}
    C.kaydet(tmp_path, m, {}, dur, kim)
    hedef = tmp_path / "kayit_000000100"
    assert hedef.exists()

    class Bozuk(torch.nn.Linear):
        def state_dict(self, *a, **k):
            raise RuntimeError("yazım ortasında kesinti")

    with pytest.raises(RuntimeError):
        C.kaydet(tmp_path, Bozuk(2, 1), {}, dur, kim)
    assert hedef.exists() and C.kayit_saglam(hedef)


def test_134_y29_tur118_kimlige_gore_yukler():
    s = _oku("research/tur118_kalibre.py")
    assert 'v = C.veri_yukle(a.veri, dogrulama=float(kimlik.get("dogrulama", 0.0)))' in s
    assert "model.enable_wide_path()" in s


# =========================================================================== küçük araştırma bulguları (Y8, Y10, O1, O3, M27p18, O6)
def test_134_y10_olculmeyen_adaptasyon_kolu_gecmis_sayilmaz():
    from research import quant_ml_derin as QMD
    k = {"ongoru": {p: {"k3_ml21": {"gecti": False}} for p in ("oos_2011_17", "test_2018_26")},
         "karar": {p: {"k3_ewma": {"gecti": False}} for p in ("oos_2011_17", "test_2018_26")}}
    assert QMD.hukum(k)["adaptasyon_gecen"] == []


def test_134_y8_iflasta_yillik_getiri_tanimsiz():
    from research import noral_282m_backtest as N
    d = N.seri_ozet(np.array([-210.0, 0.0]))
    assert d["yillik_pct"] is None and d["iflas"] is True and d["toplam_pct"] == -100.0
    assert N._hukum({"t_gun": None, "kapi": {"t_gun": None}, "kapi_g1": {}})["hukum"] == "BECERI_YOK"


def test_134_o1_fark_t_piyasa_gun_sayisi():
    from research import quant_kayma as QK
    idx = pd.date_range("2024-01-01", periods=365)
    a, b = pd.Series(0.001, index=idx), pd.Series(0.0, index=idx)
    assert QK.fark_t(a, b, 365)["yillik_pp"] == pytest.approx(36.5) and QK.fark_t(a, b)["yillik_pp"] == 25.2


def test_134_o3_agac2_sembol_adlari_ve_kripto_olcegi(monkeypatch, tmp_path):
    from research import tur120_agac2 as A
    for ad in ("BRK_B_2024.parquet", "AAPL_2024.parquet", "_tmp_2024.parquet"):
        (tmp_path / ad).write_bytes(b"")
    monkeypatch.setattr(A, "RTH_DIR", tmp_path)
    monkeypatch.setattr(A, "SIP_DIR", tmp_path)
    monkeypatch.setattr(A, "KRIPTO_DIR", tmp_path)
    assert A.semboller()["hisse30"] == ["AAPL", "BRK_B"]
    assert "bar_gun = float(gun.value_counts().median())" in _oku("research/tur120_agac2.py")


def test_134_m27_p18_cift_platt_ayrilabilir_veride_sonlu():
    from research import tur120_p18 as P
    m = np.linspace(-20, 20, 200)
    a, b = P.platt_fit(m, (m > 0).astype(float))
    assert math.isfinite(a) and abs(a) < 100
    rng = np.random.default_rng(0)                      # büyük ölçekli gürültülü veri: (1, 0) başlangıcı doyar
    m2 = np.linspace(-50, 50, 400)
    y2 = (rng.random(400) < 1 / (1 + np.exp(-0.05 * m2))).astype(float)
    a2, b2 = P.platt_fit(m2, y2)
    assert abs(a2 - 0.0487) < 1e-3 and abs(b2 + 0.1891) < 1e-3      # BFGS ile bulunan MLE


def test_134_ileri_defter_uyusmazlik_teshisi(monkeypatch, tmp_path):
    from research import ileri_quant_portfoy as IQ
    monkeypatch.setattr(IQ, "TESHIS", tmp_path / "t.json")
    d = pd.DataFrame({"tarih": pd.to_datetime(["2026-11-19"] * 2), "kol": ["q0", "tw_ewmac"], "getiri": [-0.0222, 0.01]})
    Y = pd.DataFrame({"tarih": pd.to_datetime(["2026-11-19"] * 2), "kol": ["q0", "tw_ewmac"],
                      "getiri": [-0.0205, 0.01 + 1e-10]})
    IQ._teshis_yaz(Y, d)
    t = json.loads((tmp_path / "t.json").read_text(encoding="utf-8"))
    assert [u["kol"] for u in t["uyusmayan"]] == ["q0"] and t["uyusmayan"][0]["tur"] == "motor"
    assert t["kanarya_kilidi"] == "GECTI"
