"""Tur-111 — AI öğrenme katmanının istatistik kusurları.

BULGU-111-1: sürüklenme `page_hinkley(_rolling_mean(isabet, 50))` ile ölçülüyordu; 50'lik ortalamanın gürültüsü (σ≈0,07)
λ=0,05 eşiğinin üstünde → sürüklenme YOKKEN %100 tetik (medyan 9. gözlem). Canlı durum "drift, index=7" diyordu ve
buna bağlı `retrain_candidate` hep True, selfcheck "BOZULUYOR", azalan prior hep ikiye bölünüyordu. Artık ADWIN, birim
KARAR BARI (aynı dakikanın ~27 tahmini tek gözlem).

BULGU-111-2: Beta posterior'un %95 aralığı kümelenmiş satırları bağımsız sayıyordu (canlı tasarım etkisi 1,7-2,8) →
aralık 1,3-1,7 kat dar, karar motorunun `lo95 > 0,5` kapısı aşırı özgüvenli. Aralık artık etkin sayımla.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nihai.ai import learning as L

KOK = Path(__file__).resolve().parents[1]


def _kumeli(seed: int, n_bar: int, m: int, p, sok: float = 0.0):
    """n_bar bar × m satır; bar başına ortak şok (σ=sok). p skaler ya da bar başına dizi."""
    rng = np.random.default_rng(seed)
    pb = np.clip(np.broadcast_to(np.asarray(p, dtype=float), (n_bar,)) + rng.normal(0, sok, n_bar), 0, 1)
    x = (rng.random((n_bar, m)) < pb[:, None]).astype(int)
    hits = x.ravel().tolist()
    keys = [f"b{i:05d}" for i in range(n_bar) for _ in range(m)]
    return hits, keys


# ===================================================================== BULGU-111-1: sürüklenme
def test_eski_dedektor_bagimsiz_h0da_bile_tetiklenir_yenisi_tetiklenmez():
    rng = np.random.default_rng(7)
    hits = (rng.random(5000) < 0.47).astype(int).tolist()
    eski = L.page_hinkley(L._rolling_mean([float(h) for h in hits], L.ROLL_WINDOW))
    assert eski["drift"] is True and eski["index"] < 50          # kusurun kaydı: ilk adımlarda "drift"
    yeni = L.drift_testi(hits)
    assert yeni["drift"] is False and yeni["yontem"] == "adwin" and yeni["birim"] == "satir"


def test_kumelenmis_h0da_satir_duzeyi_yanilir_bar_duzeyi_yanilmaz():
    yanlis_satir = yanlis_bar = 0
    for seed in range(6):
        hits, keys = _kumeli(seed, n_bar=180, m=27, p=0.47, sok=0.2)
        yanlis_satir += L.drift_testi(hits)["drift"]
        b = L.drift_testi(hits, keys)
        yanlis_bar += b["drift"]
        assert b["birim"] == "bar" and b["n_sinanan"] == 180
    assert yanlis_bar == 0 and yanlis_satir >= 3


def test_bar_duzeyinde_gercek_kirilma_yakalanir():
    hits, keys = _kumeli(1, n_bar=300, m=20, p=np.r_[np.full(150, 0.7), np.full(150, 0.3)])
    d = L.drift_testi(hits, keys)
    assert d["drift"] is True and d["index"] is not None and d["index"] >= 140


def test_ogrenme_durumu_bar_anahtarini_kullanir_ve_page_hinkley_cagirmaz():
    kaynak = (KOK / "nihai/ai/learning.py").read_text(encoding="utf-8")
    assert 'state["drift"] = drift_testi_seans(hits_seq, gun_keys)' in kaynak   # Tur-113: birim seans
    assert "page_hinkley(roll)" not in kaynak                   # regresyon kapısı (kusurun ifadesi)


# ===================================================================== BULGU-111-2: tasarım etkisi
def test_tasarim_etkisi_tekil_kumede_tam_bir_tam_kumede_kume_boyu():
    hits = [1, 0, 1, 1, 0, 0, 1, 0]
    assert L.tasarim_etkisi(hits, [f"k{i}" for i in range(8)]) == pytest.approx(1.0)
    iki = [1] * 40 + [0] * 40
    assert L.tasarim_etkisi(iki, ["a"] * 40 + ["b"] * 40) == pytest.approx(40.0)
    assert L.tasarim_etkisi([1, 1, 1], ["a", "b", "c"]) == 1.0          # p=1 → tanımsız → 1


def test_tasarim_etkisi_kish_formuluna_yakin():
    hits, keys = _kumeli(5, n_bar=400, m=27, p=0.47, sok=np.sqrt(0.043 * 0.47 * 0.53))
    d = L.tasarim_etkisi(hits, keys)
    assert 1.6 < d < 2.8                                       # 1 + (27−1)·0,043 ≈ 2,1


def test_posterior_araligi_etkin_sayimla(tmp_path, monkeypatch):
    import csv
    monkeypatch.setattr(L, "PRED_LOG", tmp_path / "p.csv")
    hits, keys = _kumeli(9, n_bar=120, m=25, p=0.47, sok=0.15)
    alanlar = ["logged_at", "symbol", "interval", "bar_ts", "direction", "action", "resolved_at", "hit",
               "pwin", "pwin_side", "fwd_ret_pct"]
    with L.PRED_LOG.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        for i, (h, k) in enumerate(zip(hits, keys, strict=True)):
            dk = int(k[1:])
            ts = f"2026-07-{1 + dk // 300:02d}T{9 + (dk % 300) // 60:02d}:{dk % 60:02d}:00"
            w.writerow({"logged_at": ts, "symbol": f"S{i % 25}", "interval": "1m", "bar_ts": ts,
                        "direction": "LONG", "action": "LONG", "resolved_at": ts, "hit": str(h),
                        "pwin": "", "pwin_side": "", "fwd_ret_pct": ""})
    st = L.update_from_predictions(tail_n=10000, persist=False)
    g = st["strategies"]["GLOBAL"]
    assert g["n"] == len(hits) and g["deff"] > 1.5                # ham sayım aynen, etki kayıtlı
    _, lo, hi = L.beta_posterior(g["win"] / g["deff"], g["loss"] / g["deff"])
    assert (g["lo95"], g["hi95"]) == (round(lo, 4), round(hi, 4))
    _, lo_i, hi_i = L.beta_posterior(g["win"], g["loss"])
    assert (g["hi95"] - g["lo95"]) > 1.2 * (hi_i - lo_i)             # bağımsız varsayımdan GENİŞ
