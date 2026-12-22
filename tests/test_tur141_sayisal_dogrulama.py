"""Tur-141 — model kütüphanesinin referanslara karşı sayısal doğrulaması: beş tutarsızlığın kilidi.

BULGU-141-1 `ou_half_life` sürekli-zaman yaklaşımı (−ln2/b) → kesin AR(1) yarı-ömrü (−ln2/ln(1+b)); kardeş statarb ile eş.
BULGU-141-2 `train_neural.dsr_report` V'yi gözlenen ŜR'de değerlendiriyordu (Tur-128 BULGU-128-58'in kaçan kardeşi).
BULGU-141-3 `binom_p_value` normal yaklaşımı küçük n'de anlamlılık eşiğini çeviriyordu → kesin binom.
BULGU-141-4 `forward_harness._print_report` p/GA'yı ham n + beraberlik-dahil oranla basıyordu; hüküm etkin n kullanır.
BULGU-141-5 BOCPD `changepoint_prob[:3]` tanım gereği 1,0 → pano serisinde çizilmez.
"""
from __future__ import annotations

import math

import numpy as np
import pytest


def _ar1(phi: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


# --------------------------------------------------------------------------- BULGU-141-1
@pytest.mark.parametrize("phi", [0.5, 0.7, 0.9])
def test_141_1_ou_yari_omru_kesin_formul(phi):
    from nihai.ai.quant_math import ou_half_life
    hl = ou_half_life(_ar1(phi, 20000, 7))
    kesin = -math.log(2.0) / math.log(phi)
    surekli = math.log(2.0) / (1.0 - phi)
    assert hl == pytest.approx(kesin, rel=0.05)
    if phi <= 0.7:   # φ=0,9'da iki formülün farkı (%5) örnekleme gürültüsü mertebesinde; ayrım güçlü olan yerde sınanır
        # Eski yaklaşım (φ=0,5'te +%39) artık seçilemez: kesine olan uzaklık sürekli olandan çok daha küçük.
        assert abs(hl - kesin) < 0.5 * abs(hl - surekli)


def test_141_1_ou_yari_omru_statarb_kardesiyle_esit():
    """Aynı OLS (sabitli AR(1)) → quant_math (b = φ̂ − 1) ile statarb (b = φ̂) aynı yarı-ömrü basmalı."""
    from nihai.ai.quant_math import ou_half_life
    from nihai.ai.statarb import residual_ou_fit
    x = _ar1(0.8, 3000, 11)
    ou = residual_ou_fit(x)
    assert ou is not None
    assert ou_half_life(x) == pytest.approx(ou["half_life"], rel=1e-9)


# --------------------------------------------------------------------------- BULGU-141-2
def test_141_2_train_neural_dsr_V_h0_altinda():
    from research import deflated
    from research.train_neural import dsr_report
    rng = np.random.default_rng(3)
    z = np.abs(rng.standard_t(3, 400))
    z = z - z.mean()                                                # sıfır ortalamalı, çarpık + kalın kuyruklu
    arr = z + 0.07 * z.std()                                        # ŜR ≈ 0,07 ≈ E[max SR] (N=5) → DSR sınırda
    m = deflated.sharpe_moments(arr)
    n_trials = 5
    beklenen = deflated.dsr(m["sr"], m["n"], n_trials, 1.0 / (m["n"] - 1), m["skew"], m["kurt"])
    eski = deflated.dsr(m["sr"], m["n"], n_trials,
                        deflated.sharpe_estimator_var(m["sr"], m["n"], m["skew"], m["kurt"]), m["skew"], m["kurt"])
    out = dsr_report(list(arr), n_trials)
    assert out["dsr"] == pytest.approx(round(beklenen, 4), abs=1e-4)
    assert abs(beklenen - eski) > 1e-3                              # kurgu iki tanımı gerçekten ayırıyor


# --------------------------------------------------------------------------- BULGU-141-3
def test_141_3_binom_kesin():
    from scipy.stats import binomtest

    from research.deflated import binom_p_value
    assert binom_p_value(60, 100) == pytest.approx(binomtest(60, 100, 0.5).pvalue, rel=1e-12)
    assert binom_p_value(60, 100) > 0.05                            # normal yaklaşım 0,0455 "anlamlı" derdi
    assert binom_p_value(30, 40, 0.6) == pytest.approx(binomtest(30, 40, 0.6).pvalue, rel=1e-12)
    assert math.isnan(binom_p_value(11, 10))
    assert math.isnan(binom_p_value(5, 0))


# --------------------------------------------------------------------------- BULGU-141-4
def test_141_4_forward_ozeti_etkin_n_ve_beraberlik_haric(capsys):
    from research.forward_harness import _print_report
    ev = {"resolved": 100000, "total": 100000, "pending": 0, "symbols": 30, "days_span": 60,
          "first_logged": "a", "last_logged": "b", "hit_rate": 0.495, "hit_rate_excl_ties": 0.505,
          "tie_share": 0.01, "n_etkin_hukum": 900.0, "avg_signed_ret_pct": 0.0, "auc": {}, "brier": {}, "ece": {},
          "verdict": {"label": "NO_EDGE", "text": "x"}}
    try:
        _print_report(ev)
    except (KeyError, TypeError):
        pass                                                        # özetin geri kalanı bu testin konusu değil
    out = capsys.readouterr().out
    satir = next(s for s in out.splitlines() if "İsabet %95 CI" in s)
    assert "etkin n≈900/99,000" in satir
    assert "şanstan ayırt edilemez" in satir                        # ham n=100.000'de %49,5 "anlamlı" basılırdı
    # GA beraberlik-hariç orana (%50,5) ve etkin n'ye göre kurulur
    from research.deflated import wilson_ci
    lo, hi = wilson_ci(round(0.505 * 900), 900)
    assert f"[{lo*100:.1f}%, {hi*100:.1f}%]" in satir


# --------------------------------------------------------------------------- BULGU-141-5
def test_141_5_bocpd_baslangic_tanimsiz():
    from nihai.ai import advanced_math as am
    from nihai.web import api_quant as aq
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 300)
    ham = am.bocpd(r)["changepoint_prob"]
    assert np.all(ham[:3] == 1.0) and np.all(np.isfinite(ham))     # modül sözleşmesi: sonlu, ilk 3 yapı gereği 1
    seri = aq._bocpd_series(r)
    assert seri["changepoint_prob"][:aq.BOCPD_TANIMSIZ_BAS] == [None] * aq.BOCPD_TANIMSIZ_BAS
    assert seri["changepoint_prob"][aq.BOCPD_TANIMSIZ_BAS] is not None
    assert len(seri["changepoint_prob"]) == r.size
