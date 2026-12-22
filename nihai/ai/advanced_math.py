"""
advanced_math.py — Araştırma-düzeyi finans matematiği (AI v3 §WP-M2, Tur-16 Dalga-2). KARAR-DIŞI.

`quant_math.py`'ın ikinci dalgası: sıçrama-difüzyon, stokastik volatilite/opsiyon fiyatlama,
Amerikan opsiyon (PDE + Monte Carlo regresyon), olay-kümelenmesi (Hawkes), çevrimiçi rejim-
kırılması (BOCPD), durum-uzay filtreleri, kaba-volatilite (rough vol), yol-imzaları (path
signatures), motif/anomali taraması ve portföy/numerik altyapı (QP, adaptif integral,
log-sum-exp, FFT konvolüsyon). Saf fonksiyonlar: yan etkisiz, IO/ağ YOK; yalnız numpy/scipy
(+ okuma-amaçlı `nihai/ai/quant_math` içe aktarımı — `log_returns`) kullanılır.
`nihai/ai/lab.py` ve `nihai/ai/portfolio.py` (Dalga-2 kardeşleri) bu modülü LAZY biçimde
referanslayabilir; BURADAN hiçbir üretim sinyaline/eşiğe/META_GATE'e/execution'a bağlanmaz
(bkz. AI_V3_DERIN_BEYIN_SPEC.md "Değişmez anayasa").

Savunmacı sözleşme (`quant_math.py` ile AYNI, spec §3.8):
  - Girdi kısa/dönüştürülemez/sonlu-olmayan (NaN/Inf) İSE: dönüş tipi `X | None` olan
    fonksiyonlar None döner. Dönüş tipi None İÇERMEYEN yapısal dönüşümler (jump_detect_bipower,
    hawkes_intensity, bocpd, signature_level2/3) KENDİ tipinde zararsız bir değerle (boş dizi /
    None-alanlı dict) döner. Hiçbir girdi İSTİSNA fırlatmaz.
  - Her stokastik fonksiyon (particle_filter_light) ZORUNLU `seed` alır ve DETERMİNİSTİKTİR
    (aynı seed → bit-bit aynı çıktı; np.random.default_rng kullanılır). MLE/kalibrasyon
    fonksiyonları (merton_jump_fit, heston_calibrate, hawkes_fit, garch-tarzı) ÇOKLU-BAŞLANGIÇ
    optimizasyonu kullanır ama rastgelelik İÇERMEZ (sabit aday listesi) → deterministiktir.
  - Sayısal kararsızlık riski taşıyan fonksiyonlar (Heston/FFT, CN-PDE) yakınsamama/kısıt-
    ihlali durumunda çökme yerine None döner; hiçbir çıktı "kesin doğru fiyat" iddiasında
    bulunmaz — Almgren-Chriss tipi TCA (transaction cost analysis) raporlarına benzer biçimde
    TÜM çıktılar YALNIZ bilgi/rapor amaçlıdır, execution/sinyal/eşiğe ASLA bağlanmaz.

Kaynak/konvansiyonlar: Merton (1976) sıçrama-difüzyon MLE, Barndorff-Nielsen & Shephard (2004)
bipower varyasyon sıçrama testi, Heston (1993) stokastik volatilite + Albrecher ve ark. (2007)
"Little Heston Trap" (numerik-kararlı karakteristik fonksiyon), Carr-Madan (1999) FFT opsiyon
fiyatlama, Brennan-Schwartz (1977) Amerikan opsiyon PDE algoritması (upwind ayrıklaştırma ile
M-matris garantisi), Longstaff-Schwartz (2001) en-küçük-kareler Monte Carlo, Hawkes (1971) üstel-
çekirdek öz-uyarımlı süreç MLE'si, Adams & MacKay (2007) Bayesian Online Changepoint Detection
(Student-t öngörülü, Normal-Ters-Gamma eşlenik önsel), Baum-Welch/Hamilton (1989) rejim-değişimli
gizli Markov filtresi, bootstrap parçacık filtresi (Gordon ve ark. 1993), Gatheral-Jaisson-
Rosenbaum (2018) kaba volatilite, Chen (1957) yinelemeli imza kombinasyon kimliği (path
signatures), Yeh ve ark. (2009) STOMP/matrix-profile basitleştirmesi.
"""
from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats
from scipy.integrate import quad as _quad
from scipy.optimize import least_squares, minimize
from scipy.special import gammaln as _gammaln
from scipy.special import polygamma as _polygamma

from nihai import native as _native
from nihai.ai.quant_math import log_returns as _log_returns

# Çevrimiçi filtrelerin (bocpd, particle_filter_light) veri-ölçekli önselini kuran ısınma uzunluğu (Tur-127):
# önsel yalnız ilk bu kadar gözlemden — gelecekten değil.
_ONSEL_ISINMA = 20


# ---------------------------------------------------------------------------
# Girdi temizleme yardımcıları (modül-içi; quant_math'tan bağımsız KENDİ kopyası —
# iki modül birbirine dahili API üzerinden bağımlı olmasın diye kasıtlı tekrar).
# ---------------------------------------------------------------------------
def _as_1d(x: ArrayLike) -> np.ndarray:
    """Gevşek 1B float dönüşüm: çevrilemezse boş dizi (İSTİSNA YOK)."""
    try:
        arr = np.asarray(x, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return np.array([], dtype=float)
    return arr


def _clean_1d(x: ArrayLike, min_len: int = 1) -> np.ndarray | None:
    """Katı 1B float dönüşüm: kısa/dönüştürülemez/sonlu-olmayan (NaN/Inf) içerik → None."""
    arr = _as_1d(x)
    if arr.size < min_len:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    return arr


def _clean_2d(x: ArrayLike, min_rows: int = 2, min_cols: int = 1) -> np.ndarray | None:
    """Katı 2B float dönüşüm (satır=zaman/yol, sütun=boyut/varlık)."""
    try:
        arr = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[0] < min_rows or arr.shape[1] < min_cols:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    return arr


def _as_float(v: object) -> float | None:
    """Tek skaler değeri sonlu float'a çevirir; başarısızsa None (İSTİSNA YOK)."""
    try:
        f = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


# ===========================================================================
# Sıçrama-difüzyon
# ===========================================================================
def _merton_neg_loglik(params: np.ndarray, r: np.ndarray, k_max: int) -> float:
    """Merton sıçrama-difüzyon karışım modeli negatif log-olabilirlik (Poisson-ağırlıklı
    Gauss karışımı, log-toplam-üstel-kararlı biçimde). Kısıt-dışı/dejenere bölgede BÜYÜK
    ceza (1e10) döner (scipy.optimize.minimize'ı çökertmeden arama uzayını sınırlar)."""
    mu, sigma, lam, jump_mu, jump_sigma = params
    if sigma <= 0.0 or jump_sigma <= 0.0 or lam < 0.0:
        return 1e10
    k = np.arange(k_max + 1, dtype=float)
    lam_safe = max(lam, 1e-300)
    with np.errstate(all="ignore"):
        log_poisson = k * math.log(lam_safe) - lam_safe - _gammaln(k + 1.0)
    var_k = sigma**2 + k * jump_sigma**2
    mean_k = mu + k * jump_mu
    diff = r[:, None] - mean_k[None, :]
    with np.errstate(all="ignore"):
        log_normal = -0.5 * np.log(2.0 * np.pi * var_k)[None, :] - 0.5 * diff**2 / var_k[None, :]
        log_terms = log_poisson[None, :] + log_normal
    m = np.max(log_terms, axis=1)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(all="ignore"):
        inner = np.sum(np.exp(log_terms - m_safe[:, None]), axis=1)
    if np.any(inner <= 0.0) or not np.all(np.isfinite(inner)):
        return 1e10
    log_dens = m_safe + np.log(inner)
    if not np.all(np.isfinite(log_dens)):
        return 1e10
    nll = float(-np.sum(log_dens))
    return nll if math.isfinite(nll) else 1e10


def merton_jump_fit(returns: ArrayLike) -> dict | None:
    """Merton (1976) sıçrama-difüzyon modelinin MLE tahmini (Poisson-ağırlıklı Gauss
    karışımı: N adet sıçrama ~ Poisson(lam), her sıçrama büyüklüğü ~ N(jump_mu,jump_sigma²)).
    scipy.optimize.minimize (L-BFGS-B, sigma/jump_sigma>0 ve lam∈[0,20] kısıtlı) ile ÇOKLU-
    BAŞLANGIÇ (5 sabit aday — karışım-modeli log-olabilirlik yüzeyi çok-modlu olabildiği için
    tek başlangıç riskli) aranır; en yüksek olabilirlikli (en düşük NLL) kabul edilebilir
    sonuç seçilir. Deterministiktir (rastgelelik yok).

    λ→0 KÖPRÜSÜ: veri sıçramasız (saf Gauss) İSE, k=0 terimi (Poisson(0;lam→0)=1) modeli düz
    Normal dağılıma indirger; MLE bu durumda lam'ı 0'a yakın bir değere iter ve mu/sigma örneklem
    ortalama/std'sine yakınsar (bkz. test dosyası: normal MLE karşılaştırması).

    En az 30 gözlem ister (5-parametreli karışım modeli az veride kararsızdır); yakınsamazsa
    None (İSTİSNA YOK).

    Dönüş: {'mu','sigma','lam','jump_mu','jump_sigma','loglik'}."""
    arr = _clean_1d(returns, min_len=30)
    if arr is None:
        return None
    mu0 = float(np.mean(arr))
    sd0 = float(np.std(arr, ddof=1))
    if sd0 <= 0.0 or not math.isfinite(sd0):
        return None
    # Tur-128 (BULGU-128-38): λ ≤ 20 serbestken k ≤ 20 kesimi Poisson kütlesinin λ = 20'de %44'ünü atıyordu (yoğunluk
    # 1'e integre olmuyordu). k ≤ 45'te λ = 20 için kayıp ~1e-6.
    k_max = 45
    bounds = [(None, None), (1e-8, None), (0.0, 20.0), (None, None), (1e-8, None)]
    starts = (
        (mu0, sd0 * 0.90, 0.01, 0.0, sd0 * 1.5),
        (mu0, sd0 * 0.70, 0.05, 0.0, sd0 * 2.0),
        (mu0, sd0 * 0.50, 0.10, -sd0 * 0.5, sd0 * 2.5),
        (mu0, sd0 * 0.80, 0.02, sd0 * 0.5, sd0 * 1.2),
        (mu0, sd0 * 0.95, 0.001, 0.0, sd0 * 3.0),
    )
    best = None
    for x0 in starts:
        try:
            res = minimize(
                _merton_neg_loglik, np.array(x0), args=(arr, k_max), method="L-BFGS-B",
                bounds=bounds, options={"maxiter": 500, "ftol": 1e-12},
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if not res.success or not math.isfinite(float(res.fun)):
            continue
        mu, sigma, lam, jump_mu, jump_sigma = (float(v) for v in res.x)
        if sigma <= 0.0 or jump_sigma <= 0.0 or lam < 0.0:
            continue
        if best is None or res.fun < best.fun:
            best = res
    if best is None:
        return None
    mu, sigma, lam, jump_mu, jump_sigma = (float(v) for v in best.x)
    return {
        "mu": mu, "sigma": sigma, "lam": lam, "jump_mu": jump_mu, "jump_sigma": jump_sigma,
        "loglik": float(-best.fun),
    }


def jump_detect_bipower(returns: ArrayLike, z_thresh: float = 4.0) -> np.ndarray:
    """Barndorff-Nielsen & Shephard (2004) bipower varyasyon tabanlı sıçrama tespiti.
    Bipower varyasyon BV = (π/2) * mean(|r_i|·|r_{i-1}|) sürekli (difüzyon) varyansı SIÇRAMALARA
    KARŞI DAYANIKLI tahmin eder (bir sıçrama yalnızca komşu İKİ çarpım terimini kirletir, n
    büyüdükçe asimptotik olarak ihmal edilir). Her bar için z_t = |r_t| / sqrt(BV); z_t>z_thresh
    OLAN bar indeksleri döner (int dizi). Kısa/NaN/dejenere (BV<=0) girdi veya z_thresh<=0 →
    boş int dizi (yapısal dönüşüm — None DEĞİL, çökme yok)."""
    arr = _clean_1d(returns, min_len=3)
    zt = _as_float(z_thresh)
    if arr is None or zt is None or zt <= 0.0:
        return np.array([], dtype=int)
    abs_r = np.abs(arr)
    mu1_sq = 2.0 / math.pi
    bp_var = float(np.mean(abs_r[1:] * abs_r[:-1])) / mu1_sq
    if bp_var <= 0.0 or not math.isfinite(bp_var):
        return np.array([], dtype=int)
    sigma_bp = math.sqrt(bp_var)
    z = abs_r / sigma_bp
    idx = np.where(z > zt)[0]
    return idx.astype(int)


# ===========================================================================
# Stokastik volatilite (Heston + Carr-Madan FFT)
# ===========================================================================
_HESTON_KEYS = ("kappa", "theta", "sigma", "rho", "v0")
# `heston_calibrate` kutu sınırları (_HESTON_KEYS sırasıyla) — çağıran sınıra yapışmayı bununla sorar (Tur-123).
HESTON_ALT = (1e-3, 1e-4, 1e-3, -0.999, 1e-4)
HESTON_UST = (20.0, 4.0, 5.0, 0.999, 4.0)


def _parse_heston_params(params: object) -> tuple[float, float, float, float, float] | None:
    if not isinstance(params, dict):
        return None
    try:
        kappa, theta, sigma, rho, v0 = (float(params[k]) for k in _HESTON_KEYS)
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (kappa, theta, sigma, rho, v0)):
        return None
    if kappa <= 0.0 or theta <= 0.0 or sigma <= 0.0 or v0 < 0.0 or abs(rho) >= 1.0:
        return None
    return kappa, theta, sigma, rho, v0


def heston_charfn(u: ArrayLike, params: dict, s0: float, r: float, T: float) -> complex | np.ndarray:
    """Heston (1993) log-fiyatın karakteristik fonksiyonu, Albrecher ve ark. (2007) "Little
    Heston Trap" biçiminde (uzun-vadeli T'lerde karmaşık-log dal-kesme süreksizliğini önleyen
    NUMERİK KARARLI form; -d ve g=(...-d)/(...+d) kullanılır, naif +d/g1 formu DEĞİL).
    `params`: {'kappa','theta','sigma','rho','v0'}. Geçersiz params/s0<=0/T<=0/|rho|>=1 veya
    dönüştürülemez girdi → nan+nanj (skaler girdi için) veya nan+nanj dizisi (İSTİSNA YOK —
    bu fonksiyonun dönüş tipinde None YOKTUR, bkz. spec WP-M2 tablosu)."""
    scalar_input = np.isscalar(u) or (isinstance(u, np.ndarray) and u.ndim == 0)
    try:
        uc = np.atleast_1d(np.asarray(u, dtype=complex))
    except (TypeError, ValueError):
        uc = np.array([complex(float("nan"), float("nan"))])
        scalar_input = True
    nan_val = complex(float("nan"), float("nan"))
    parsed = _parse_heston_params(params)
    s0f = _as_float(s0)
    rf = _as_float(r)
    tf = _as_float(T)
    if parsed is None or s0f is None or s0f <= 0.0 or rf is None or tf is None or tf <= 0.0:
        out = np.full(uc.shape, nan_val, dtype=complex)
        return complex(out[0]) if scalar_input else out
    kappa, theta, sigma, rho, v0 = parsed
    i = 1j
    if sigma * sigma == 0.0 or sigma * math.sqrt(tf) < 1e-12:
        # Tur-159 (10K-5): σ² alt-taşınca (σ = 1e-200) aşağıdaki eşlenik biçim `(A − d)/σ²` = 0/0 → NaN veriyordu; κ da
        # küçükken (|d| < 1e-10 dalı, ör. κ = 1e-11) σ² alt-normal ama sıfır değilken A − d iki ~κ sayının farkı olarak
        # tüm basamaklarını yitirir. σ√T < 1e-12'de vol-of-vol katkısı O(σ) = ihmal edilebilir (Tur-157 köprü testleri
        # σ = 1e-8/1e-9 ile bu eşiğin üstünde kalır).
        # σ → 0 limitinde varyans DETERMİNİSTİKTİR: v(t) = θ + (v0 − θ)e^{−κt}; log-fiyat Gauss, CF =
        # exp(iu(ln S0 + rT) − ½(iu + u²)·∫v), ∫v = T·v̄, v̄ = θ + (v0 − θ)(1 − e^{−κT})/(κT) (κT → 0: v0 + ½κT(θ − v0)).
        # Bu, c_term + d_term·v0'ın σ → 0 limitinin kapalı hâlidir (W → −(iu+u²)/2κ, kesir → (1 − e^{−κT})/2κ).
        kt = kappa * tf
        ort_var = v0 + 0.5 * kt * (theta - v0) if abs(kt) < 1e-8 else theta + (v0 - theta) * (-math.expm1(-kt)) / kt
        with np.errstate(all="ignore"):
            result = np.exp(i * uc * (rf * tf + math.log(s0f)) - 0.5 * (i * uc + uc**2) * (ort_var * tf))
        return complex(result[0]) if scalar_input else result
    with np.errstate(all="ignore"):
        d = np.sqrt((rho * sigma * i * uc - kappa) ** 2 + sigma**2 * (i * uc + uc**2))
        # Tur-128 (BULGU-128-34, Gemini 3. tur): `1 − g` paydası (g = (A−d)/(A+d)) cebirsel olarak sadeleştirildi:
        #   (1 − g·e^{−dT})/(1 − g) = [(A+d) − (A−d)e^{−dT}] / 2d ,   D = −(iu+u²)(1 − e^{−dT}) / [(A+d) − (A−d)e^{−dT}]
        # (A = κ − ρσiu; A² − d² = −σ²(iu+u²)). Eskiden ρσ ≥ κ iken martingale noktası u = −i'de A + d = 0 → g = ∞ →
        # φ(−i) = NaN (doğrusu S₀e^{rT}). Aynı karmaşık sayı, sıfıra bölme yok.
        A = kappa - rho * sigma * i * uc
        exp_dT = np.exp(-d * tf)
        pay = (A + d) - (A - d) * exp_dT
        # d → 0 limiti (Gemini 3. tur ikinci inceleme: κ = ρσ iken u = −i'de A = d = 0 → 0/0): pay/(2d) → 1 + A·T/2,
        # (1 − e^{−dT})/pay → T/(A·T + 2). Küçük |d|'de kapalı limit kullanılır.
        kucuk = np.abs(d) < 1e-10
        d_g = np.where(kucuk, 1.0, d)
        pay_g = np.where(kucuk, 1.0, pay)
        oran = np.where(kucuk, 1.0 + A * tf / 2.0, pay_g / (2.0 * d_g))
        kesir = np.where(kucuk, tf / (A * tf + 2.0), (1.0 - exp_dT) / pay_g)
        # Tur-157 (BULGU-157-K4, Gemini 9. nesil): `(A − d)/σ²` ve `log(oran)/σ²` küçük vol-of-vol'da iki yakın sayının
        # farkını σ²'ye bölüyordu → BS köprüsü (σ → 0, v0 = θ) σ = 1e-8'de None, 1e-9'da K = 120'de −%39,8 hata.
        # Eşlenik: A − d = (A² − d²)/(A + d) = −σ²(iu + u²)/(A + d) ve oran − 1 = (A − d)(1 − e^{−dT})/(2d) → σ² tam
        # sadeleşir: W = (A − d)/σ², log(oran)/σ² = log1p(σ²Z)/σ² (Z = (oran − 1)/σ²; σ² = 0'da limit Z). Özel noktalar
        # (|d| küçük, A + d ≈ 0 — σ küçük değilken) eski biçimde kalır.
        s2 = sigma**2
        apd = A + d
        iyi = (~kucuk) & (np.abs(apd) > 1e-12 * (np.abs(A) + np.abs(d) + 1e-300))
        apd_g = np.where(iyi, apd, 1.0)
        d_i = np.where(iyi, d, 1.0)
        w_s2 = np.where(iyi, -(i * uc + uc**2) / apd_g, (A - d) / s2)
        z_s2 = w_s2 * (-np.expm1(-d_i * tf)) / (2.0 * d_i)
        if s2 > 0.0:
            s2z = s2 * z_s2
            l_iyi = np.where(np.abs(s2z) < 1e-12, z_s2 * (1.0 - 0.5 * s2z), np.log1p(s2z) / s2)
            l_s2 = np.where(iyi, l_iyi, np.log(oran) / s2)
        else:
            l_s2 = z_s2
        c_term = rf * i * uc * tf + (kappa * theta) * (w_s2 * tf - 2.0 * l_s2)
        d_term = -(i * uc + uc**2) * kesir
        result = np.exp(c_term + d_term * v0 + i * uc * math.log(s0f))
    return complex(result[0]) if scalar_input else result


def _heston_patlama_T(p: float, kappa: float, sigma: float, rho: float) -> float:
    """Heston'da p. momentin patlama zamanı T*(p) (p > 1; Andersen-Piterbarg 2007, Prop. 3.1).

    Riccati D' = ½σ²D² − A·D + ½p(p−1), D(0) = 0, A = κ − ρσp, Δ = A² − σ²p(p−1):
      Δ < 0         → T* = (2/ω)·atan2(ω, −A), ω = √(−Δ)
      Δ > 0, A < 0  → T* = ln((|A| + √Δ)/(|A| − √Δ)) / √Δ
      Δ = 0, A < 0  → T* = 2/|A|
      aksi (A ≥ 0, Δ ≥ 0) → ∞ (moment her vadede sonlu)."""
    a = kappa - rho * sigma * p
    delta = a * a - sigma * sigma * p * (p - 1.0)
    if delta < 0.0:
        w = math.sqrt(-delta)
        return 2.0 / w * math.atan2(w, -a)
    if a >= 0.0:
        return math.inf
    if delta > 0.0:
        sd = math.sqrt(delta)
        return math.log((-a + sd) / (-a - sd)) / sd
    return 2.0 / -a


_CM_ALFA_TAVAN = 10.0     # Tur-131 (BULGU-131-B6): ölçülmüş güvenli üst sınır (bkz. carr_madan_fft_price)
_CM_BANT_TOL = 5e-3       # Tur-131: arbitraj bandı ihlali (S₀ biriminde) bunu aşarsa fiyat ölçülemedi → None
# Tur-134 (BULGU-134-M3, Gemini 6. denetim): eşik 3,0 idi; α = 2,5–2,9'da derin ITM (K = 0,1–0,2·S₀) fiyatı üst
# sınıra (S₀) yapışıp hatanın %96'sı bant toleransının içinde kalıyordu ve çapraz denetim hiç koşmuyordu. α = 1,5
# (varsayılan, ölçülmüş) dışındaki HER α başvuruyla tutarlılık ister; varsayılan yol bit-denk.
_CM_ALFA_GUVENLI = 1.5    # bunun üstündeki α, α = 1,5 başvurusuyla tutarlılık ister
_CM_ALFA_UYUM = 1e-3      # Tur-132: yüksek α ↔ α = 1,5 azami fark (S₀ biriminde)


def carr_madan_fft_price(
    s0: float, strikes: ArrayLike, r: float, T: float, heston_params: dict, alpha: float = 1.5,
) -> np.ndarray | None:
    """Carr-Madan (1999) FFT ile Heston-altında Avrupa CALL fiyatları. N=4096 nokta / η=0.25
    frekans-adımı sabit ızgara üzerinde tek FFT hesaplanır, ardından istenen `strikes`'a
    log-strike üzerinden lineer enterpolasyon yapılır. Sayısal-gürültülü tekil noktalar
    (|integrand| sonlu-değil) SIFIRLANIR (bkz. kod) — TÜM ızgaranın >%5'i geçersizse None
    (kondisyon uyarısı, çökme yerine savunmacı None). Geçersiz girdi (s0/T/alpha<=0, eksik/
    geçersiz heston_params) → None.

    BS KÖPRÜSÜ: vol-of-vol (sigma)→0 VE v0=theta (sabit varyans) özel durumunda Heston fiyatı
    Black-Scholes'e yakınsar (bkz. test dosyası)."""
    s0f = _as_float(s0)
    rf = _as_float(r)
    tf = _as_float(T)
    alphaf = _as_float(alpha)
    strikes_arr = _clean_1d(strikes, min_len=1)
    # Tur-131 (BULGU-131-B6, Gemini 4. denetim): α'nın ÜST sınırı yoktu. Sönüm çarpanı exp(−α·k) ızgara ucunda
    # (|k| ≈ π/η = 12,6) FFT yuvarlama hatasını e^{12,6α} kat büyütür — ölçüldü (Heston σ→0, BS başvurusu, K ≥ 10):
    # α ≤ 10'da hata ≤ 1,8e-2 (Heston↔BS farkı mertebesi), α = 15'te 32–90, α = 20'de 2e7. α > 10 → None.
    if s0f is None or s0f <= 0.0 or tf is None or tf <= 0.0 or alphaf is None or alphaf <= 0.0 \
            or alphaf > _CM_ALFA_TAVAN:
        return None
    if rf is None or strikes_arr is None or np.any(strikes_arr <= 0.0):
        return None
    if _parse_heston_params(heston_params) is None:
        return None
    # Tur-128 (BULGU-128-35, Gemini 3. tur): (1) ÖLÇEK — log-strike ızgarası K = 1 merkezlidir; Heston'da C(S₀,K) =
    # S₀·C(1, K/S₀) olduğundan fiyat s₀ = 1'de hesaplanıp ölçeklenir (eskiden S₀ = 5e5'te 4,4× hata, S₀ = 1e-6'da 0).
    # (2) MOMENT PATLAMASI — sönüm α, E[S_T^{α+1}] < ∞ ister; φ(−(α+1)i) gerçek-pozitif-sonlu değilse karmaşık log dal
    # kesimi aşılır ve sessizce yanlış fiyat çıkar (−%48 ölçüldü). α küçültülerek geçerli ilk değer seçilir.
    olcek_s0 = s0f
    strikes_arr = strikes_arr / olcek_s0
    s0f = 1.0
    secilen = None
    hp_ayr = _parse_heston_params(heston_params)
    assert hp_ayr is not None                      # yukarıda doğrulandı (mypy daraltması)
    kp, _th, sp, rp, _v0 = hp_ayr
    for a_dene in [alphaf] + [x for x in (1.0, 0.75, 0.5, 0.25) if x < alphaf]:
        # Moment patlaması KAPALI FORMLA (Andersen-Piterbarg 2007): E[S_T^p] yalnız T < T*(p) iken sonludur. Gemini'nin
        # ikinci incelemesi: φ(−(α+1)i)'nin gerçek-pozitif olması yetmez — 2κθ/σ² çift tam sayıyken dal kesimi −2iπ ekler,
        # exp(−2iπ) = 1 kalır ve patlamış moment "geçerli" görünür.
        if tf >= _heston_patlama_T(a_dene + 1.0, kp, sp, rp):
            continue
        m = complex(heston_charfn(-(a_dene + 1.0) * 1j, heston_params, 1.0, rf, tf))
        if (math.isfinite(m.real) and math.isfinite(m.imag) and m.real > 0.0
                and abs(m.imag) <= 1e-8 * max(1.0, abs(m.real))):
            secilen = a_dene
            break
    if secilen is None:
        return None
    alphaf = secilen
    # Tur-130 (BULGU-130-6, Gemini 3. denetim): integrandın paydası u = iα'da kutup taşır (gerçel eksene uzaklık α).
    # Tur-128 α'yı 0,25'e kadar küçültürken η = 0,25 sabit kaldı (η/α = 1) → Simpson u≈0 tepesini çözemedi: σ = 2,
    # T = 2 örneğinde K = 50 call 48,98 < içsel 50 (arbitraj ihlali), K = 120'de −%32 (Gil-Pelaez başvurusu 50,27 /
    # 3,94). α < 1'de η = α/10, ızgara N·η ≥ 1024 kalacak şekilde 2'nin kuvvetine büyür (α = 0,25 → η 0,025,
    # N 65.536; başvuruya 1e-4). α ≥ 1 (varsayılan 1,5) yolu BİT-DENK.
    eta = 0.25 if alphaf >= 1.0 else 0.1 * alphaf
    n_grid = 4096
    while n_grid * eta < 1024.0:
        n_grid *= 2
        if n_grid > 262144:     # Gemini ikinci incelemesi: α = 1e-6 → 2³⁴ ızgara MemoryError; çözünürlük yetmez → None
            return None
    lam = 2.0 * math.pi / (n_grid * eta)
    b = n_grid * lam / 2.0
    u = eta * np.arange(n_grid)
    ku = -b + lam * np.arange(n_grid)
    i = 1j
    charfn_vals = heston_charfn(u - (alphaf + 1.0) * i, heston_params, s0f, rf, tf)
    denom = alphaf**2 + alphaf - u**2 + i * (2.0 * alphaf + 1.0) * u
    with np.errstate(all="ignore"):
        psi = np.exp(-rf * tf) * charfn_vals / denom
    simpson = np.ones(n_grid)
    simpson[1:-1:2] = 4.0
    simpson[2:-1:2] = 2.0
    x = np.exp(i * u * b) * psi * eta * (simpson / 3.0)
    bad = ~(np.isfinite(x.real) & np.isfinite(x.imag))
    if bad.mean() > 0.05:
        return None
    x = np.where(bad, 0.0, x)
    y = np.fft.fft(x)
    call_grid = (np.exp(-alphaf * ku) / math.pi) * y.real
    strike_grid = np.exp(ku)
    valid = np.isfinite(call_grid) & (strike_grid > 0.0)
    if int(np.sum(valid)) < 10:
        return None
    log_k_target = np.log(strikes_arr)
    log_k_grid = ku[valid]
    order = np.argsort(log_k_grid)
    prices = np.interp(log_k_target, log_k_grid[order], call_grid[valid][order])
    # Tur-131 (BULGU-131-B6): derin ITM'de (ln K/S₀ ≈ −11,5 ızgara İÇİNDE) aynı büyütme fiyatı 50,66'ya (BS 99,999),
    # ızgara dışında 0'a düşürüyordu; yalnız `max(·, 0)` uygulanıyordu. Artık MODEL-BAĞIMSIZ arbitraj bandı:
    # max(S₀ − K·e^{−rT}, 0) ≤ C ≤ S₀ (temettüsüz Avrupa call; heston_charfn temettü almaz). Derin ITM'de alt sınır
    # zaten fiyatın kendisidir (zaman değeri ≈ 0); normal strike'larda bant bağlamaz → fiyat değişmez.
    alt = np.maximum(1.0 - strikes_arr * math.exp(-rf * tf), 0.0)
    # Gemini ikinci incelemesi (itiraz KABUL): koşulsuz `clip` gerçek bir FFT bozulmasını (ör. 18 ↔ alt sınır 23,9)
    # sessizce sınıra yapıştırıp `heston_calibrate`'te sıfır-gradyanlı plato kuruyordu. Yalnız YUVARLAMA payı
    # kırpılır; bandın S₀'ın %0,5'inden fazla dışındaki fiyat ölçülemedi sayılır → None. Ölçüldü (400 rastgele Heston
    # parametresi, strike 0,4–2,5·S₀, α = 1,5): ihlal q99 4e-6·S₀, en kötü 1,2e-3·S₀ — hiçbiri eşiği aşmaz; derin
    # ITM büyütme hatası (0,49·S₀) aşar.
    with np.errstate(invalid="ignore"):
        ihlal = np.maximum(alt - prices, 0.0) + np.maximum(prices - 1.0, 0.0)
    if not np.all(np.isfinite(prices)) or float(np.max(ihlal)) > _CM_BANT_TOL:
        return None
    prices = np.clip(prices, alt, 1.0) * olcek_s0
    if not np.all(np.isfinite(prices)):
        return None
    if alphaf > _CM_ALFA_GUVENLI:
        # Tur-132 (BULGU-132-Y16, Gemini 5. denetim): Tur-131'in "α ≤ 10'da hata ≤ 1,8e-2" ölçümü K ≥ 10'du; derin ITM'de
        # (K = 10, S₀ = 100) exp(−α·k) büyütmesi α = 9'da +9,51 (+%10,5), α = 10'da +4,28 hatayı GENİŞ arbitraj bandının
        # [90,49; 100] İÇİNE düşürüp geçiriyordu (ölçüldü: K = 5'te α = 6 bile +0,28). Varsayılan α = 1,5 bu bölgede
        # doğru (400 rastgele Heston parametresinde bant ihlali q99 4e-6·S₀) → yüksek α istenince aynı strike'lar α = 1,5
        # ile de fiyatlanır; S₀'ın binde 1'inden fazla ayrışan sonuç ölçülemedi sayılır. α ≤ 3 yolu BİT-DENK.
        ref = carr_madan_fft_price(olcek_s0, strikes_arr * olcek_s0, rf, tf, heston_params, alpha=1.5)
        # Tur-134 (BULGU-134-M3): mutlak S₀·1e-3 toleransı derin ITM'de (K = 0,1·S₀) strike'ın kendisinin YARISINDAN
        # büyüktü → hatanın %96'sı geçiyordu. Strike başına tolerans K'nın yarısını aşamaz.
        tol = np.minimum(_CM_ALFA_UYUM * olcek_s0, 0.5 * strikes_arr * olcek_s0)
        if ref is None or bool(np.any(np.abs(prices - ref) > tol)):
            return None
    return prices


def heston_calibrate(
    strikes: ArrayLike, market_prices: ArrayLike, s0: float, r: float, T: float,
) -> dict | None:
    """Piyasa opsiyon fiyatlarından Heston parametrelerini kısıtlı en-küçük-kareler (scipy.
    optimize.least_squares, kutu-kısıtlı) ile kalibre eder — model fiyatı `carr_madan_fft_price`
    ile hesaplanır, hedef fonksiyon (model-piyasa) fark vektörüdür. Başlangıç: kappa=1.5,
    theta=0.04, sigma=0.3, rho=-0.5, v0=0.04 (piyasa-tipik tek başlangıç — kalibrasyon zaten
    çok-nokta gözlem/optimizasyon içerir, MLE'nin aksine tek başlangıç yeterli kabul edilir).
    En az 3 (strike,fiyat) çifti ister; boyut uyuşmazlığı/geçersiz s0,T veya yakınsamama →
    None. NOT: parametre kimliklenebilirliği (identifiability) zayıf olabilir — dönüş,
    KALİBRE EDİLMİŞ FİYATLARIN piyasaya yakınlığını garanti eder, gerçek 'doğru' Heston
    parametrelerini DEĞİL (bkz. test dosyası: fiyat-eşleşme testi, parametre-eşleşme değil).

    Dönüş: {'kappa','theta','sigma','rho','v0','cost','feller','feller_ok'}.

    FELLER KOŞULU (Tur-76, Madde 049): `2·κ·θ > ξ²` sağlanmazsa varyans süreci sıfıra
    DOKUNABİLİR ve orada yerel olarak dejenere olur (Monte Carlo ayrıklaştırması negatif
    varyans üretir, örtük vol yüzeyi kısa vadede patlar). Kalibrasyon bunu bir KISIT
    olarak DAYATMAZ — dayatmak, piyasanın gerçekten Feller-dışı fiyatladığı bir yüzeyi
    zorla içeri çekip uyum hatasını gizlerdi. Bunun yerine ÖLÇÜLÜR ve taşınır:
    `feller = 2κθ − ξ²` ve `feller_ok = feller > 0`. Bu, Tur-49'un "bir optimizatör
    çıktısını raporlamadan önce sınırda mı durdu diye SOR ve cevabı çıktıyla TAŞI"
    kuralının Heston tarafıdır."""
    strikes_arr = _clean_1d(strikes, min_len=3)
    prices_arr = _clean_1d(market_prices, min_len=3)
    s0f = _as_float(s0)
    rf = _as_float(r)
    tf = _as_float(T)
    if strikes_arr is None or prices_arr is None or strikes_arr.size != prices_arr.size:
        return None
    if s0f is None or s0f <= 0.0 or tf is None or tf <= 0.0 or rf is None or np.any(strikes_arr <= 0.0):
        return None

    def resid(x: np.ndarray) -> np.ndarray:
        kappa, theta, sigma, rho, v0 = x
        params = {"kappa": kappa, "theta": theta, "sigma": sigma, "rho": rho, "v0": v0}
        model = carr_madan_fft_price(s0f, strikes_arr, rf, tf, params)
        if model is None:
            return np.full(strikes_arr.size, 1e3)
        return model - prices_arr

    x0 = np.array([1.5, 0.04, 0.3, -0.5, 0.04])
    lb = np.array(HESTON_ALT)
    ub = np.array(HESTON_UST)
    try:
        res = least_squares(resid, x0, bounds=(lb, ub), max_nfev=300)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None
    if res.x is None or not np.all(np.isfinite(res.x)) or not math.isfinite(float(res.cost)):
        return None
    kappa, theta, sigma, rho, v0 = (float(v) for v in res.x)
    best_model = carr_madan_fft_price(
        s0f, strikes_arr, rf, tf,
        {"kappa": kappa, "theta": theta, "sigma": sigma, "rho": rho, "v0": v0},
    )
    if best_model is None or not np.all(np.isfinite(best_model)):
        return None
    feller = 2.0 * kappa * theta - sigma * sigma
    return {"kappa": kappa, "theta": theta, "sigma": sigma, "rho": rho, "v0": v0,
            "cost": float(res.cost),
            # Madde 049 (Tur-76): kısıt DAYATILMAZ, ÖLÇÜLÜR ve taşınır.
            "feller": float(feller), "feller_ok": bool(feller > 0.0)}


# ===========================================================================
# Amerikan opsiyon (PDE Crank-Nicolson + Longstaff-Schwartz LSMC)
# ===========================================================================
_CN_SST_DETERMINISTIK = 1e-4   # σ√T bunun altında deterministik limit (Tur-157)
_CN_NS_TAVAN = 1000             # merkezi fark sıklaştırmasının düğüm tavanı (Tur-157; eskiden 20.000 → ~7 sn)


def american_crank_nicolson(
    s0: float, k: float, r: float, sigma: float, T: float, n_s: int = 200, n_t: int = 200,
) -> float | None:
    """Amerikan PUT fiyatı: log-fiyat ızgarasında (sabit PDE katsayıları — sayısal kararlılık)
    Crank-Nicolson zaman-ayrıklaştırması + Brennan-Schwartz (1977) algoritmasıyla erken-
    kullanım kısıtının (V>=payoff) TEK-GEÇİŞ (iteratif PSOR YERİNE — çok daha hızlı, aynı
    LCP'nin kesin çözümü) tridiagonal çözümü. İlk-türev (drift) terimi MERKEZİ farkla
    ayrıklaştırılır; M-matris (Brennan-Schwartz'ın geçerliliği için gerekli işaret yapısı) Péclet
    koşulu |μ|·Δx ≤ σ² altında korunur, koşul bozulursa ÜSTEL-UYUMLU (Il'in) şemaya geçilir (Tur-159; eskiden upwind).
    İlk iki CN adımı dört yarım kapalı-Euler adımıyla değiştirilir (Rannacher başlangıcı, Tur-159).

    Tur-127 (BULGU-127-9) — üç düzeltme, CRR(N=5000/20000) referansına karşı ÖLÇÜLDÜ:
      1) Upwind birinci dereceydi: sayısal difüzyon μ·Δx/2 ≈ σ²/2'nin %1,6'sı → ATM put (S=K=100, r=,05,
         σ=,2, T=1) 6,1467 ↔ CRR 6,0902 (+%0,93). Merkezi farkla 8 vakada en büyük hata 0,0701 → 0,0096.
      2) Brennan-Schwartz YÖNÜ: put'un erken-kullanım bölgesi SOLDA (S→0). Doğru sıra üst köşegeni
         SAĞDAN SOLA elemek, SOLDAN SAĞA (kullanım bölgesinden) yerleştirmektir (Jaillet-Lamberton-
         Lapeyre 1990); eski sıra devam bölgesinin eleme katsayılarına kullanım bölgesinin satırlarını
         karıştırıyordu. Eski sıra 200'lük ızgarada hata İPTALİYLE daha yakın görünüyordu ama ızgara
         inceldikçe sıfırı geçip kalıcı negatif sapmada kaldı (1600: −0,0007); doğru sıra O(Δx²)
         monoton yakınsar (100/200/400/800/1600: ,027/,006/,0014/,0004/,0001).
      3) Son enterpolasyon x = ln S ekseninde doğrusal, K − eˣ ise İÇBÜKEY → düğümler ≥ payoff olsa da
         ara noktada içsel değerin ALTINA düşülüyordu (S=70: 29,9957 < 30). Sonuç max(·, K − S0) ile
         sigortalanır (S-ekseni enterpolasyonu da denendi, iç bölgede daha kötü çıktı).

    Alt sınır (S≈0): American put orada HER ZAMAN tam içsel değere (K) eşittir (Avrupa'nın
    aksine — anında kullanım her zaman mümkün); üst sınır (S→∞): V→0.

    Geçersiz girdi (s0/k/T/sigma<=0, n_s<10, n_t<5, sonlu-değil) → None. r=0 özel durumunda
    (erken-kullanım avantajı YOK — nakit tutmanın faiz kazancı olmadığından) Avrupa put'a
    YAKINSAR (bkz. test dosyası); r>0'da erken-kullanım primi nedeniyle Avrupa'dan BÜYÜK olmalı.

    NOT (bilinçli kapsam): yalnız PUT. Amerikan CALL temettüsüz ve r ≥ 0 iken erken kullanılmaz (Avrupa'ya eşittir).
    Tur-135 (BULGU-135-8M6, Gemini 8. denetim): eski not koşulsuzdu — r < 0 (ya da temettü q > 0) iken Amerikan call'un
    erken kullanım primi VARDIR (S = 150, K = 100, r = −0,05, σ = 0,2, T = 2: CRR 50,00 ↔ BS 42,07). Bu çözücü call
    fiyatlamaz; o bölge için CRR/LSM kullanılmalı."""
    s0f = _as_float(s0)
    kf = _as_float(k)
    rf = _as_float(r)
    sigf = _as_float(sigma)
    tf = _as_float(T)
    try:
        ns, nt = int(n_s), int(n_t)
    except (TypeError, ValueError):
        return None
    if s0f is None or s0f <= 0.0 or kf is None or kf <= 0.0 or tf is None or tf <= 0.0:
        return None
    if rf is None or sigf is None or sigf <= 0.0 or ns < 10 or nt < 5:
        return None
    # Tur-135 (BULGU-135-8M6): r = 0'da da erken kullanım avantajı yoktur (P_Am ≡ P_Eu); ızgara çözümü 500 noktalık taramada
    # 19 kez Avrupa alt sınırının ALTINA düşüyordu (S = 150, K = 100, σ = 0,8, T = 5: 55,0858 < 55,1171) → kesin BS.
    from nihai.ai import quant_math as _qm
    avrupa = _qm.bs_price(s0f, kf, tf, rf, sigf, "p")
    avrupa_f = float(avrupa) if avrupa is not None and math.isfinite(float(avrupa)) else None
    if rf <= 0.0:
        # Tur-134 (BULGU-134-H4q, Gemini 6. denetim): sol sınır her zaman erken kullanım varsayıyordu (v_left = K − S_min);
        # r < 0 iken vadede alınacak K'nın bugünkü değeri K·e^{−rτ} > K olduğundan Amerikan put ASLA erken kullanılmaz
        # (P_Am ≡ P_Eu) ve yanlış sınır + sürüklenmeyi kapsamayan ızgara fiyatı Avrupa alt sınırının ALTINA itiyordu
        # (CN 633,01 < BS 638,91 — arbitraj ihlali). Bu bölgede kesin çözüm Black-Scholes Avrupa put'udur.
        return avrupa_f

    x0 = math.log(s0f)
    sst = sigf * math.sqrt(tf)
    if sst < _CN_SST_DETERMINISTIK:
        # Tur-157 (BULGU-157-K3, Gemini 9. nesil): σ = 1e-200'de `sigf*sigf` 0'a taşıp ZeroDivisionError, σ = 1e-5'te 20.000
        # düğümlük ızgara tek çağrıda ~7 sn CPU tutuyordu. σ√T → 0 limitinde dayanak deterministiktir (r > 0'da yukarı
        # sürüklenir) → erken kullanım en geç bugündür: fiyat = max(içsel, Avrupa) (hata O(σ√T·S)).
        return max(max(kf - s0f, 0.0), avrupa_f if avrupa_f is not None else 0.0)
    # Tur-157 (BULGU-157-K3): Tur-135'in dar ızgarası yalnız σ√T < 0,1'de kullanılıyordu; sınırın iki yanında (r = 0,5,
    # σ = 0,099 ↔ 0,101) iki farklı ızgara +%28 sıçrama ve CRR'ye göre +%21,8 hata üretiyordu. Dar ızgara (S0 + K +
    # sürüklenme, 6σ√T payla) ve merkezi farkı koruyan sıklaştırma ARTIK HER σ√T'de: 135 vakalık CRR(3000) taramasında
    # medyan |hata| 0,0029 → 0,00064, p95 göreli %13 → %2,2 (aynı süre). Düğüm tavanı 1.000 (en kötü ~0,5 sn).
    xk = math.log(kf)
    sig2 = sigf * sigf
    if sig2 == 0.0 or not math.isfinite(sig2):
        return None
    drift = rf - 0.5 * sig2
    gamma = 2.0 * rf / sig2
    # Tur-161 (11K-1): gamma alt-taşıp 0 olursa ya da 1/gamma taşarsa log1p ZeroDivisionError vermez.
    if not (gamma > 0.0 and math.isfinite(gamma)) or not math.isfinite(1.0 / gamma):
        return max(max(kf - s0f, 0.0), avrupa_f if avrupa_f is not None else 0.0)
    # Tur-159 (10K-5): sürekli Amerikan put kullanım sınırı x* = ln(K·γ/(1+γ)); düğümlü 2×2 tam üstel-uyumlu
    # şema hem S = S₀ hem x* noktalarını tam düğüm olarak taşır → 288 vakalık taramada V_perp aşımı 0 (eskiden 10,8×).
    x_star = xk - math.log1p(1.0 / gamma)
    surukleme_payi = max(-drift, 0.0) * tf
    pay = 6.0 * sst + surukleme_payi + 1e-3
    x_lo = min(x0, xk, x_star) - pay
    x_hi = min(max(x0, xk) + pay, 700.0)        # exp(x) taşmaz (e^709 sınırı)
    if not (math.isfinite(x_lo) and math.isfinite(x_hi) and x_lo < x0 < x_hi):
        return None
    ns = int(min(max(ns, 10), _CN_NS_TAVAN))
    c_scale = min(0.25 * (x_hi - x_lo), max(2.0 / max(gamma, 1e-9), 1e-6))
    xi_lo = math.asinh((x_lo - xk) / c_scale)
    xi_hi = math.asinh((x_hi - xk) / c_scale)
    if not (math.isfinite(xi_lo) and math.isfinite(xi_hi) and xi_hi > xi_lo):
        return None
    frac = -xi_lo / (xi_hi - xi_lo)
    n_left = max(4, min(ns - 5, int(round(frac * (ns - 1)))))
    n_right = (ns - 1) - n_left
    xi = np.concatenate([
        np.linspace(xi_lo, 0.0, n_left + 1)[:-1],
        np.linspace(0.0, xi_hi, n_right + 1),
    ])
    x = xk + c_scale * np.sinh(xi)
    x[0], x[n_left], x[-1] = x_lo, xk, x_hi
    for pt in (x_star, x0):
        if x_lo < pt < x_hi:
            j = int(np.argmin(np.abs(x - pt)))
            if abs(x[j] - pt) > 1e-14:
                korunan = min(abs(x[j] - xk), abs(x[j] - x_star)) < 1e-12
                if j == 0:
                    local_h = x[1] - x[0]
                elif j == len(x) - 1:
                    local_h = x[-1] - x[-2]
                else:
                    local_h = min(x[j] - x[j - 1], x[j + 1] - x[j])
                if abs(x[j] - pt) < 0.25 * local_h:
                    # Tur-161 (11K-1): korunan düğümün çok yanına ~1e-14 aralıklı ikiz düğüm eklemek
                    # hL<<hR patlamasıyla CN salınımı ve monotonluk ihlali doğuruyordu; korunan ise np.interp kullanılır.
                    if not korunan and 0 < j < len(x) - 1:
                        x[j] = pt
                else:
                    x = np.sort(np.append(x, pt))
    ns_eff = int(x.size)
    h_dx = np.diff(x)
    if h_dx.size < 2 or not np.all(h_dx > 0.0):
        return None
    dt = tf / nt
    with np.errstate(over="ignore", under="ignore"):
        s_grid = np.exp(x)
    if not np.all(np.isfinite(s_grid)):
        return None
    payoff = np.maximum(kf - s_grid, 0.0)
    v = payoff.copy()

    # Değişken-adımlı 3-noktalı şema: hem sabit hem e^x hem e^{−γx} (sürekli Amerikan put çözümü) TAM çözen 2×2
    # üstel-uyumlu (exact-fit) katsayılar; küçük adımda standart 2. derece değişken-adımlı merkezi farka süreklidir.
    hL, hR = h_dx[:-1], h_dx[1:]
    ghL = gamma * hL
    ghR = gamma * hR
    small = np.maximum(np.maximum(hL, hR), np.maximum(ghL, ghR)) < 1e-3
    a_arr = np.empty(ns_eff - 2, dtype=float)
    c_arr = np.empty(ns_eff - 2, dtype=float)
    if np.any(small):
        hl_s, hr_s = hL[small], hR[small]
        a_arr[small] = (sig2 - drift * hr_s) / (hl_s * (hl_s + hr_s))
        c_arr[small] = (sig2 + drift * hl_s) / (hr_s * (hl_s + hr_s))
    big = ~small
    if np.any(big):
        hl_b, hr_b = hL[big], hR[big]
        ghl_b, ghr_b = ghL[big], ghR[big]
        with np.errstate(over="ignore", under="ignore"):
            p1 = -np.expm1(-hl_b)
            q1 = np.expm1(hr_b)
            e2m = np.where(ghl_b < 700.0, np.exp(-np.minimum(ghl_b, 700.0)), 0.0)
            p2 = np.where(ghl_b < 700.0, -np.expm1(-np.minimum(ghl_b, 700.0)), 1.0)
            q2 = np.where(ghr_b < 700.0, -np.expm1(-np.minimum(ghr_b, 700.0)), 1.0)
            det = q1 * p2 - p1 * e2m * q2
            if not np.all(np.isfinite(det)) or np.any(det <= 0.0):
                return None
            a_arr[big] = rf * e2m * (q1 + q2) / det
            c_arr[big] = rf * (p2 + p1 * e2m) / det
    if not (np.all(np.isfinite(a_arr)) and np.all(np.isfinite(c_arr))):
        return None
    b_arr = -(a_arr + c_arr) - rf

    m = ns_eff - 2
    if m < 1:
        return None
    v_left = float(payoff[0])   # American: S≈0 sınırında TAM içsel değer (K), τ'dan bağımsız
    v_right = 0.0
    payoff_int = payoff[1:-1]

    def _faktor(lo_: np.ndarray, diag_: np.ndarray, up_: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        # Brennan-Schwartz (put): üst köşegen SAĞDAN SOLA elenir (l_star = alt-köşegen katsayısı). Katsayılar SABİT →
        # l_star ve paydalar zaman adımından bağımsızdır, bir kez kurulur (Tur-157).
        if diag_[-1] == 0.0 or not math.isfinite(float(diag_[-1])):
            return None
        l_s = np.empty(m)
        pd_ = np.empty(m)
        l_s[-1] = lo_[-1] / diag_[-1]
        pd_[-1] = diag_[-1]
        for idx in range(m - 2, -1, -1):
            denom = diag_[idx] - up_[idx] * l_s[idx + 1]
            if denom == 0.0 or not math.isfinite(float(denom)):
                return None
            pd_[idx] = denom
            l_s[idx] = lo_[idx] / denom
        if not np.all(np.isfinite(l_s)):
            return None
        return l_s, pd_

    def _yerlestir(rhs_int: np.ndarray, up_: np.ndarray, l_s: np.ndarray, pd_: np.ndarray) -> np.ndarray | None:
        # Geri yerine koyma SAĞDAN SOLA, yerleştirme SOLDAN SAĞA (erken-kullanım bölgesinden) max(·, payoff) ile.
        d_star = np.empty(m)
        d_star[-1] = rhs_int[-1] / pd_[-1]
        for idx in range(m - 2, -1, -1):
            d_star[idx] = (rhs_int[idx] - up_[idx] * d_star[idx + 1]) / pd_[idx]
        if not np.all(np.isfinite(d_star)):
            return None
        v_int = np.empty(m)
        v_int[0] = max(d_star[0], payoff_int[0])
        for idx in range(1, m):
            v_int[idx] = max(d_star[idx] - l_s[idx] * v_int[idx - 1], payoff_int[idx])
        v_new = np.empty(ns_eff)
        v_new[0] = v_left
        v_new[-1] = v_right
        v_new[1:-1] = v_int
        return v_new

    # Crank-Nicolson katsayıları.
    lo = -0.5 * dt * a_arr
    diag = 1.0 - 0.5 * dt * b_arr
    up = -0.5 * dt * c_arr
    lo_rhs = 0.5 * dt * a_arr
    diag_rhs = 1.0 + 0.5 * dt * b_arr
    up_rhs = 0.5 * dt * c_arr
    cn = _faktor(lo, diag, up)
    # Tur-159 (10K-5): Rannacher (1984) başlangıcı — CN sert modlarda yükseltme çarpanı −1'e gider ve payoff kıvrımının
    # salınımını SÖNDÜRMEZ (büyük r·Δt'de monotonluk kırılıyordu: diag_rhs < 0). İlk iki CN adımı yerine dört yarım adım
    # TAM KAPALI Euler (M-matris → monoton, salınımsız) atılır; yakınsama derecesi ikinci kalır (Giles-Carter 2006).
    h_r = 0.5 * dt
    lo_ie = -h_r * a_arr
    up_ie = -h_r * c_arr
    ie = _faktor(lo_ie, 1.0 - h_r * b_arr, up_ie)
    if cn is None or ie is None:
        return None
    n_cn = nt - 2
    for _ in range(4):
        rhs_int = v[1:-1].copy()
        rhs_int[0] -= lo_ie[0] * v_left
        rhs_int[-1] -= up_ie[-1] * v_right
        v_yeni = _yerlestir(rhs_int, up_ie, *ie)
        if v_yeni is None:
            return None
        v = v_yeni
    for _ in range(n_cn):
        rhs_int = lo_rhs * v[:-2] + diag_rhs * v[1:-1] + up_rhs * v[2:]
        rhs_int[0] -= lo[0] * v_left
        rhs_int[-1] -= up[-1] * v_right
        v_yeni = _yerlestir(rhs_int, up, *cn)
        if v_yeni is None:
            return None
        v = v_yeni

    if not np.all(np.isfinite(v)):
        return None
    # İçbükey payoff'un doğrusal enterpolasyonu içsel değerin altına inebilir → Amerikan alt sınırı.
    price = max(float(np.interp(x0, x, v)), max(kf - s0f, 0.0))
    # Tur-157 (BULGU-157-K3): P_Am ≥ P_Eu her zaman (erken kullanım hakkı değer azaltamaz). Izgara kesme hatası küçük
    # r > 0'da fiyatı Avrupa alt sınırının ALTINA itiyordu (r = 1e-6, S = 150, σ = 0,8, T = 5: 55,0854 < 55,1167).
    if avrupa_f is not None:
        price = max(price, avrupa_f)
    return price if math.isfinite(price) and price >= 0.0 else None


# Bilinçli sapma (WP-M2 çekirdek brifi bu ismi kullanıyordu; SPEC §3.8 `american_crank_nicolson`
# diyor — iki taraf uyumlu tek isim + geriye-dönük takma ad).
american_put_crank_nicolson = american_crank_nicolson


def longstaff_schwartz_lsmc(paths: ArrayLike, k: float, r: float, dt: float) -> float | None:
    """Longstaff-Schwartz (2001) en-küçük-kareler Monte Carlo — Amerikan PUT fiyatı.
    `paths`: (n_paths, n_steps+1) simüle fiyat yolları (ör. `quant_math.mc_gbm_paths` çıktısı;
    sütun 0 = t=0). Geriye-doğru: her adımda İÇİNDE-PARA (ITM) yollarda devam-değeri, taban
    {1,x,x²} polinom regresyonuyla (López de Prado/Longstaff-Schwartz konvansiyonu — basit
    polinom, Laguerre değil) tahmin edilir; kullanım-değeri>devam-değeri İSE o an kullanılır.
    Regresyon dejenere (lstsq başarısız) olan adımda o adımda kullanım yapılmaz (güvenli
    varsayılan — devam edilir). `dt` sabit adım aralığı (iskonto: exp(-r*dt)).

    Geçersiz girdi (paths<2 satır/sütun, k/dt<=0, sonlu-değil) → None.

    BS/CN KÖPRÜSÜ: yeterli yol/adım sayısında `american_crank_nicolson` ile YAKLAŞIK
    eşleşmesi beklenir (Monte Carlo gürültüsü + ayrıklaştırma nedeniyle TAM DEĞİL — bkz. test
    dosyası tolerans notu)."""
    arr = _clean_2d(paths, min_rows=2, min_cols=2)
    kf = _as_float(k)
    rf = _as_float(r)
    dtf = _as_float(dt)
    if arr is None or kf is None or kf <= 0.0 or dtf is None or dtf <= 0.0 or rf is None:
        return None
    n_paths, n_cols = arr.shape
    n_steps = n_cols - 1
    if n_steps < 1:
        return None
    try:
        discount = math.exp(-rf * dtf)
    except OverflowError:   # Tur-159 (10K-5): r·dt ≪ −709 → istisna yerine "ölçülemedi"
        return None
    payoff = np.maximum(kf - arr, 0.0)
    cashflow = payoff[:, -1].copy()

    for t in range(n_steps - 1, 0, -1):
        cashflow = cashflow * discount
        itm = payoff[:, t] > 0.0
        n_itm = int(np.sum(itm))
        if n_itm < 3:
            continue
        # Taban x/K ile ölçeklenir (Tur-127): {1, z, z²} {1, x, x²} ile AYNI polinom uzayıdır (tahmin
        # edilen devam değeri tam aritmetikte değişmez) ama sütun ölçekleri 1/100/10⁴ yerine ~1 → koşul sayısı düşer.
        x_v = arr[itm, t] / kf
        y_v = cashflow[itm]
        design = np.column_stack([np.ones_like(x_v), x_v, x_v**2])
        try:
            coef, *_ = np.linalg.lstsq(design, y_v, rcond=None)
        except np.linalg.LinAlgError:
            continue
        continuation = design @ coef
        exercise = payoff[itm, t]
        exer_mask = exercise > continuation
        idx_itm = np.where(itm)[0]
        cashflow[idx_itm[exer_mask]] = exercise[exer_mask]

    # Tur-127 (BULGU-127-9): t=0'da da kullanım hakkı vardır — devam değeri içsel değerden küçükse
    # opsiyon HEMEN kullanılır. Eskiden bu karşılaştırma yoktu: S0=50, K=100 → 49,73 < 50 (arbitraj alt sınırı).
    price = max(float(np.mean(cashflow) * discount), float(np.mean(payoff[:, 0])))
    return price if math.isfinite(price) and price >= 0.0 else None


# ===========================================================================
# Olay kümelenmesi (Hawkes süreci)
# ===========================================================================
def _hawkes_a_py(t_sorted: np.ndarray, beta: float) -> np.ndarray:
    """Ozaki (1979) özyinelemesi A_0 = 0, A_i = exp(−β(t_i − t_{i−1}))·(1 + A_{i−1}) — saf Python
    referansı. Tur-129: üretimde `nihai.native.hawkes_a` (C) koşar ve bununla BİT-DENKTİR."""
    n = t_sorted.size
    a_rec = np.zeros(n)
    for idx in range(1, n):
        # Tur-131 (BULGU-131-B8): C'nin exp'i taşmada inf verir, math.exp OverflowError atıyordu (sırasız zaman /
        # negatif β) → yerelsiz kurulumda çökme. Aynı inf.
        try:
            ex = math.exp(-beta * (t_sorted[idx] - t_sorted[idx - 1]))
        except OverflowError:
            ex = math.inf
        # Tur-132 (BULGU-132-M5): taşma (inf) ardından alt taşma (0) gelince numpy skaleri 0·inf'te RuntimeWarning
        # basıyordu; Python float'ı aynı IEEE sonucunu (NaN — C çekirdeğiyle bit-denk) uyarısız verir.
        a_rec[idx] = ex * (1.0 + float(a_rec[idx - 1]))
    return a_rec


def _hawkes_neg_loglik(params: np.ndarray, t_sorted: np.ndarray, big_t: float) -> float:
    mu, alpha, beta = params
    if mu <= 0.0 or alpha < 0.0 or beta <= 0.0 or alpha >= beta:
        return 1e10   # alpha<beta: durağanlık (dallanma oranı<1) şartı
    if not np.all(np.isfinite(t_sorted)) or (t_sorted.size > 1 and np.any(np.diff(t_sorted) < 0.0)):
        return 1e10
    a_rec = _native.hawkes_a(t_sorted, beta)
    if a_rec is None:
        a_rec = _hawkes_a_py(t_sorted, beta)
    lam = mu + alpha * a_rec
    if np.any(lam <= 0.0) or not np.all(np.isfinite(lam)):
        return 1e10
    term1 = float(np.sum(np.log(lam)))
    term2 = mu * big_t
    with np.errstate(all="ignore"):
        term3 = (alpha / beta) * float(np.sum(1.0 - np.exp(-beta * (big_t - t_sorted))))
    nll = -(term1 - term2 - term3)
    return nll if math.isfinite(nll) else 1e10


def hawkes_fit(event_times: ArrayLike, T: float) -> dict | None:
    """Tek-boyutlu üstel-çekirdek Hawkes (1971) sürecinin MLE tahmini: λ(t) = mu + alpha *
    sum_{t_i<t} exp(-beta*(t-t_i)). Log-olabilirlik özyinelemeli A_i biçiminde hesaplanır
    (Ozaki 1979 — O(n), tam O(n²) toplam yerine). Kısıt: alpha<beta (dallanma oranı=alpha/beta
    <1, durağanlık şartı — aksi halde süreç patlar). ÇOKLU-BAŞLANGIÇ (5 aday, veri-bağımlı
    ortalama-oran ölçekli) + L-BFGS-B; en yüksek olabilirlikli kabul edilebilir sonuç seçilir.
    Deterministiktir. Olay zamanları [0,T] aralığında olmalı; en az 5 olay ister.

    Geçersiz girdi (T<=0, olay [0,T] dışı, <5 olay/NaN) → None.

    Dönüş: {'mu','alpha','beta','loglik','branching'} (branching=alpha/beta, dallanma oranı)."""
    arr = _clean_1d(event_times, min_len=5)
    tf = _as_float(T)
    if arr is None or tf is None or tf <= 0.0:
        return None
    t_sorted = np.sort(arr)
    if t_sorted[0] < 0.0 or t_sorted[-1] > tf:
        return None
    # Tur-130 (BULGU-130-8): EŞZAMANLI olay (t_i = t_{i−1}) A_i'yi β'dan BAĞIMSIZ ≥ 1 yapar (exp(0) = 1) ve
    # α = cβ, β → ∞ yönünde olabilirlik ÜSTTEN SINIRSIZDIR (ölçüldü: α 1,6e7 · β 4,1e7). Tanım kesin t_j < t_i'dir.
    if np.any(np.diff(t_sorted) <= 0.0):
        return None
    n = t_sorted.size
    mean_rate = n / tf
    # Tur-131 (BULGU-131-B14, Gemini 4. denetim): Tur-130 başlangıçları ölçekledi ama sınırlar MUTLAK kaldı (μ ≥ 1e-9,
    # β ≥ 1e-6). Unix-saniyesi/nanosaniye zamanında (ortalama oran 3e-10) alt sınırlar gerçek değerin ÜSTÜNDE kalıyor
    # ve güçlü kümelenme Poisson'a çöküyordu (dallanma 0,795 → 0). Hawkes zaman ölçeğinde eşdeğişkendir: t' = c·t
    # ⇒ μ' = μ/c, α' = α/c, β' = β/c, dallanma aynı, ll = ll' + n·ln c. Ölçek [1e-3, 1e3] dışındaysa birim ortalama
    # orana taşınıp fit edilir ve geri çevrilir; aralık içindeki her girdi BİT-DENK.
    if not (1e-3 <= mean_rate <= 1e3):
        ic = hawkes_fit(t_sorted * mean_rate, tf * mean_rate)
        if ic is None:
            return None
        c = mean_rate
        geri = {"mu": ic["mu"] * c, "alpha": ic["alpha"] * c, "beta": ic["beta"] * c,
                "loglik": ic["loglik"] + n * math.log(c), "branching": ic["branching"]}
        # Gemini ikinci incelemesi: 1e-305 ölçekli girdide geri çarpım float aralığının kıyısına (β 7,8e307) dayanıyor;
        # taşan (±inf) parametre sayı gibi döndürülmez.
        return geri if all(math.isfinite(v) for v in geri.values()) else None
    bounds = [(1e-9, None), (0.0, None), (1e-6, None)]
    # Tur-130 (BULGU-130-8): β başlangıçları ÖLÇEK-KÖRDÜ (0,5…3 sabit). Bar indeksi zamanında (T = 1.500, ortalama
    # aralık 50 bar) exp(−β·Δt) ≈ 0 → gradyan düz, L-BFGS-B α = 0'da takılıp gerçek kümelenmeyi (LR ≥ 26,5) kaçırıyordu.
    # Eski beş başlangıç KORUNUR (ölçeği ~1 olan seride sonuç aynı); yanına ortalama oranla ölçekli beşli eklenir.
    starts = (
        (mean_rate * 0.5, 0.3, 1.0), (mean_rate * 0.3, 0.5, 2.0), (mean_rate * 0.7, 0.2, 0.5),
        (mean_rate * 0.4, 0.6, 1.5), (mean_rate * 0.2, 0.1, 3.0),
    ) + tuple((mean_rate * m, c * mean_rate * k, mean_rate * k)
              for m, c, k in ((0.5, 0.5, 2.0), (0.3, 0.6, 5.0), (0.5, 0.4, 15.0), (0.4, 0.5, 50.0),
                              (0.6, 0.3, 0.5)))
    best = None
    for x0 in starts:
        try:
            res = minimize(
                _hawkes_neg_loglik, np.array(x0), args=(t_sorted, tf), method="L-BFGS-B",
                bounds=bounds, options={"maxiter": 400, "ftol": 1e-12},
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if not res.success or not math.isfinite(float(res.fun)):
            continue
        mu, alpha, beta = (float(v) for v in res.x)
        if mu <= 0.0 or alpha < 0.0 or beta <= 0.0 or alpha >= beta:
            continue
        if best is None or res.fun < best.fun:
            best = res
    # Tur-130 (BULGU-130-8): iç içe Poisson çözümü (μ = n/T, α = 0) aday DEĞİLDİ → yerel bir optimuma takılan fit
    # Poisson'dan DÜŞÜK olabilirlik verip LR'yi negatif yapabiliyordu. Kapalı formu yapısal alt sınırdır.
    ll_poisson = n * math.log(mean_rate) - n
    if best is None or float(-best.fun) < ll_poisson:
        return {"mu": mean_rate, "alpha": 0.0, "beta": 1.0, "loglik": ll_poisson, "branching": 0.0}
    mu, alpha, beta = (float(v) for v in best.x)
    return {"mu": mu, "alpha": alpha, "beta": beta, "loglik": float(-best.fun),
            "branching": alpha / beta}


def hawkes_intensity(event_times: ArrayLike, t_grid: ArrayLike, params: dict) -> np.ndarray:
    """Verilen `params` ({'mu','alpha','beta'}) ile `t_grid` noktalarında Hawkes yoğunluğu
    λ(t)=mu+alpha*sum_{t_i<t} exp(-beta*(t-t_i)). Geçersiz params/boş grid → nan-dolu (aynı
    şekilde) dizi; boş `t_grid` → boş dizi (İSTİSNA YOK, yapısal dönüşüm — None DEĞİL)."""
    grid = _as_1d(t_grid)
    if grid.size == 0:
        return np.array([], dtype=float)
    try:
        mu = float(params["mu"])
        alpha = float(params["alpha"])
        beta = float(params["beta"])
    except (KeyError, TypeError, ValueError, AttributeError):
        return np.full(grid.shape, np.nan)
    if not all(math.isfinite(v) for v in (mu, alpha, beta)) or beta <= 0.0:
        return np.full(grid.shape, np.nan)
    events = _as_1d(event_times)
    events = np.sort(events[np.isfinite(events)]) if events.size else events
    out = np.empty(grid.shape, dtype=float)
    for idx, t in enumerate(grid):
        past = events[events < t] if events.size else events
        if past.size == 0:
            out[idx] = mu
        else:
            out[idx] = mu + alpha * float(np.sum(np.exp(-beta * (t - past))))
    return out


# ===========================================================================
# Çevrimiçi rejim kırılması (BOCPD)
# ===========================================================================
def bocpd(x: ArrayLike, hazard: float = 1.0 / 250.0) -> dict:
    """Adams & MacKay (2007) Bayesian Online Changepoint Detection — Student-t öngörülü
    (Normal-Ters-Gamma eşlenik önsel), sabit tehlike (hazard) oranlı. Her `t`'de aktif
    run-length (r) hipotezleri için posterior R_t(r) çevrimiçi güncellenir; hesaplama
    maliyetini sınırlamak için run-length listesi max 300 hipotezle KIRPILIR (en uzun/en
    az-olası kuyruk atılır, kalan yeniden normalize edilir — pratik BOCPD uygulaması,
    Adams-MacKay orijinal makalesinde de önerilen bir optimizasyon).

    Önseller veri-bağımlı ölçeklenir (mu0=ısınma ortalaması, beta0=ısınma varyansı) —
    veri-bağımsız sabit önsel yerine sayısal kararlılık için. Isınma = ilk min(n, 20) gözlem:
    Tur-127 (BULGU-127-26) öncesi önsel TÜM diziden (gelecek barlar dahil) kuruluyordu → "online"
    adı altında her t'nin olasılığı geleceğin ortalama/varyansını biliyordu. Artık sızıntı yalnız
    ilk 20 barın kendi içinde (ısınma dönemi). Deterministiktir (rastgelelik yok).

    Kısa (<5 nokta)/NaN/hazard∉(0,1) girdi → tüm alanlar boş dizi (İSTİSNA YOK, yapısal
    dönüşüm — None DEĞİL).

    NOT (matematiksel köşe-durum): R_t(0) TEK BAŞINA (yalnız run-length=0 hipotezi) sabit
    tehlike oranında HER ZAMAN tam olarak `hazard`'a eşittir — bu, özyinelemenin
    (cp=hazard·S, growth toplamı=(1-hazard)·S, toplam=S) cebirsel bir SONUCUDUR, veriye
    duyarlı DEĞİLDİR (dolayısıyla tek başına yararsız bir sinyaldir). Bu yüzden
    `changepoint_prob`, PRATİKTE bilgilendirici olan toplu büyüklüğü raporlar: KISA run-length
    hipotezlerinin (r<=min(3,run_count-1)) toplam posterior kütlesi — bu, gerçek bir
    değişim-noktasından hemen sonra belirgin biçimde YÜKSELİR (bkz. test dosyası: `map_run_
    length` de aynı davranışı çok daha net gösterir — zirveye tırmanır, değişimde 1'e düşer,
    yeniden tırmanır; birincil/en güvenilir sinyal ODUR).

    Tur-141 (BULGU-141-5): t < 3'te en fazla 4 hipotez olduğundan `changepoint_prob[:3]` TANIM GEREĞİ 1,0'dır
    (veriden bağımsız); dizi sonlu kalır (sözleşme), grafik katmanı (`api_quant._bocpd_series`) bu barları çizmez.

    Dönüş: {'changepoint_prob' (kısa run-length toplu posterior kütlesi — bkz. yukarı not),
    'map_run_length' (MAP run-length tahmini; değişim noktasında keskin düşüş gösterir),
    'n'}."""
    empty = {"changepoint_prob": np.array([], dtype=float),
              "map_run_length": np.array([], dtype=int), "n": 0}
    arr = _as_1d(x)
    hz = _as_float(hazard)
    if arr.size < 5 or not np.all(np.isfinite(arr)) or hz is None or not (0.0 < hz < 1.0):
        return empty

    n = arr.size
    isinma = arr[: min(n, _ONSEL_ISINMA)]
    mu0 = float(np.mean(isinma))
    var0 = float(np.var(isinma))
    var0 = var0 if var0 > 0.0 else 1.0
    kappa0, alpha0, beta0 = 1.0, 1.0, max(var0, 1e-8)
    max_run = min(n, 300)

    mus = [mu0]
    kappas = [kappa0]
    alphas = [alpha0]
    betas = [beta0]
    r_probs = np.array([1.0])

    cp_prob = np.empty(n)
    map_run = np.empty(n, dtype=int)

    for t in range(n):
        xt = float(arr[t])
        mus_a = np.array(mus)
        kappas_a = np.array(kappas)
        alphas_a = np.array(alphas)
        betas_a = np.array(betas)
        dof = 2.0 * alphas_a
        scale = np.sqrt(betas_a * (kappas_a + 1.0) / (alphas_a * kappas_a))
        with np.errstate(all="ignore"):
            pred = stats.t.pdf(xt, df=dof, loc=mus_a, scale=scale)
        pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)

        joint = r_probs * pred
        growth = joint * (1.0 - hz)
        cp = float(np.sum(joint * hz))
        new_r = np.concatenate(([cp], growth))
        total = float(np.sum(new_r))
        new_r = new_r / total if total > 0.0 and math.isfinite(total) else np.full(
            new_r.shape, 1.0 / new_r.size)

        new_mus = [mu0]
        new_kappas = [kappa0]
        new_alphas = [alpha0]
        new_betas = [beta0]
        for i in range(len(mus)):
            k_i, a_i, b_i, m_i = kappas[i], alphas[i], betas[i], mus[i]
            k_new = k_i + 1.0
            m_new = (k_i * m_i + xt) / k_new
            a_new = a_i + 0.5
            dx_i = xt - m_i                       # `**2` DEĞİL: CPython float `**` taşmada
            b_new = b_i + (k_i * dx_i * dx_i) / (2.0 * k_new)   # OverflowError fırlatır (Tur-49)
            new_mus.append(m_new)
            new_kappas.append(k_new)
            new_alphas.append(a_new)
            new_betas.append(b_new)

        if len(new_mus) > max_run:
            # Tur-128 (BULGU-128-36, Gemini 3. tur): en uzun koşu körce ATILMAZ — durağan rejimde o, MAP hipotezidir;
            # silinince geride r = 0'da tepe yapan artık kalıyor ve t = max_run−1'de %95 sahte kırılma doğuyordu. Koşu
            # uzunluğu tavanda TOPLANIR: kütle korunur, birleşik yuvaya en çok veriyi görmüş (uzun) koşunun istatistiği.
            for lst in (new_mus, new_kappas, new_alphas, new_betas):
                lst[max_run - 1] = lst[max_run]
                del lst[max_run:]
            new_r = np.concatenate((new_r[:max_run - 1], [float(np.sum(new_r[max_run - 1:]))]))

        mus, kappas, alphas, betas = new_mus, new_kappas, new_alphas, new_betas
        r_probs = new_r
        short_cut = min(3, r_probs.size - 1)
        cp_prob[t] = float(np.sum(r_probs[: short_cut + 1]))
        map_run[t] = int(np.argmax(r_probs))

    return {"changepoint_prob": cp_prob, "map_run_length": map_run, "n": n}


# ===========================================================================
# Durum-uzay filtreleri (rejim-değişimli HMM + bootstrap parçacık filtresi)
# ===========================================================================
def kalman_regime_switching(y: ArrayLike, n_regime: int = 2) -> dict | None:
    """Basit 2-rejimli Gauss gizli-Markov filtresi (Hamilton 1989 tarzı rejim-değişimi;
    Baum-Welch ileri-geri (forward-backward) EM ile tahmin — YALNIZ n_regime=2 desteklenir,
    "basit" sözleşmesi gereği genel n-rejim genellemesi YOK). Başlangıç: medyan-bölünmüş iki
    küme ortalama/std'si; 30 sabit EM iterasyonu (yakınsama garantisi yerine sınırlı-bütçe —
    deterministik, rastgelelik yok). Sayısal kararsızlık (sıfır/negatif ölçek, ıraksak forward
    olasılığı) → None.

    En az 20 gözlem ister; n_regime!=2 veya kısa/NaN girdi → None.

    Dönüş: {'mu' (2), 'sigma' (2), 'trans' (2x2 geçiş matrisi), 'filtered_prob' (n,2 FİLTRELENMİŞ
    P(s_t | y_1..y_t) — ileri geçiş), 'smoothed_prob' (n,2 YUMUŞATILMIŞ P(s_t | y_1..y_n) — gamma),
    'labels' (n, yumuşatılmış argmax), 'loglik'}.

    Tur-127 (BULGU-127-26): 'filtered_prob' eskiden yumuşatılmış gamma'ydı (gelecek gözlemleri içerir) —
    ad nedensel bir olasılık vaat ediyordu. Dürüstlük notu: EM parametreleri (mu, sigma, trans) yine TÜM
    örneklemden kestirilir; 'filtered_prob' yalnız durum çıkarımında nedenseldir, parametrede değil."""
    arr = _clean_1d(y, min_len=20)
    try:
        n_reg = int(n_regime)
    except (TypeError, ValueError):
        return None
    if arr is None or n_reg != 2:
        return None
    n = arr.size
    median = float(np.median(arr))
    lo_mask = arr <= median
    hi_mask = ~lo_mask
    if int(np.sum(lo_mask)) < 2 or int(np.sum(hi_mask)) < 2:
        return None
    mu = np.array([float(np.mean(arr[lo_mask])), float(np.mean(arr[hi_mask]))])
    if mu[0] > mu[1]:
        mu = mu[::-1]
        lo_mask, hi_mask = hi_mask, lo_mask
    global_sd = float(np.std(arr)) or 1.0
    sd = np.array([
        float(np.std(arr[lo_mask])) or global_sd,
        float(np.std(arr[hi_mask])) or global_sd,
    ])
    sd = np.where(sd <= 0.0, global_sd, sd)
    trans = np.array([[0.95, 0.05], [0.05, 0.95]])
    pi0 = np.array([0.5, 0.5])

    gamma = None
    c = None
    for _ in range(30):
        emis = np.empty((n, 2))
        for j in range(2):
            emis[:, j] = stats.norm.pdf(arr, loc=mu[j], scale=max(float(sd[j]), 1e-8))
        emis = np.clip(emis, 1e-300, None)

        alpha_f = np.empty((n, 2))
        c = np.empty(n)
        alpha_f[0] = pi0 * emis[0]
        c[0] = float(alpha_f[0].sum())
        if c[0] <= 0.0 or not math.isfinite(c[0]):
            return None
        alpha_f[0] /= c[0]
        for t in range(1, n):
            alpha_f[t] = (alpha_f[t - 1] @ trans) * emis[t]
            c[t] = float(alpha_f[t].sum())
            if c[t] <= 0.0 or not math.isfinite(c[t]):
                return None
            alpha_f[t] /= c[t]

        beta_b = np.empty((n, 2))
        beta_b[-1] = 1.0
        for t in range(n - 2, -1, -1):
            beta_b[t] = trans @ (emis[t + 1] * beta_b[t + 1]) / c[t + 1]

        gamma = alpha_f * beta_b
        row_sum = gamma.sum(axis=1, keepdims=True)
        row_sum = np.where(row_sum > 0.0, row_sum, 1.0)
        gamma = gamma / row_sum

        xi_sum = np.zeros((2, 2))
        for t in range(n - 1):
            xi_t = np.outer(alpha_f[t], emis[t + 1] * beta_b[t + 1]) * trans / c[t + 1]
            xi_sum += xi_t
        row_tot = xi_sum.sum(axis=1, keepdims=True)
        row_tot = np.where(row_tot > 0.0, row_tot, 1.0)
        new_trans = xi_sum / row_tot

        gamma_sum = gamma.sum(axis=0)
        gamma_sum = np.where(gamma_sum > 0.0, gamma_sum, 1.0)
        new_mu = (gamma.T @ arr) / gamma_sum
        new_sd = np.empty(2)
        for j in range(2):
            new_sd[j] = math.sqrt(float(np.sum(gamma[:, j] * (arr - new_mu[j]) ** 2)) / gamma_sum[j])
        new_sd = np.where(new_sd <= 0.0, global_sd, new_sd)

        if np.max(np.abs(new_mu - mu)) < 1e-8 and np.max(np.abs(new_sd - sd)) < 1e-8:
            mu, sd, trans = new_mu, new_sd, new_trans
            break
        mu, sd, trans = new_mu, new_sd, new_trans
        pi0 = gamma[0]

    if gamma is None or c is None or not np.all(np.isfinite(c)) or np.any(c <= 0.0):
        return None
    # Son (mu, sd, trans) ile TEK tutarlı ileri-geri geçiş (Gemini 2. tur, BULGU-127-41): EM yakınsamadan biterse
    # döngünün `gamma`sı bir önceki parametrelere aitti; ayrıca `pi0 = gamma[0]` y₀'ı ve geleceği içerir — ileri
    # geçişte onu emis[0] ile yeniden çarpmak y₀'ı çift sayar ve t=0 filtresine geleceği akıtır. Başlangıç dağılımı
    # trans'ın DURAĞAN dağılımı (tanımsızsa 0,5/0,5). Aynı geçişten: filtered[-1] == smoothed[-1] (son bar kimliği).
    t01, t10 = float(trans[0, 1]), float(trans[1, 0])
    pi_s = np.array([t10, t01]) / (t01 + t10) if (t01 + t10) > 1e-12 else np.array([0.5, 0.5])
    emis_f = np.empty((n, 2))
    for j in range(2):
        emis_f[:, j] = stats.norm.pdf(arr, loc=mu[j], scale=max(float(sd[j]), 1e-8))
    emis_f = np.clip(emis_f, 1e-300, None)
    filt = np.empty((n, 2))
    c_f = np.empty(n)
    for t in range(n):
        f_t = (pi_s if t == 0 else filt[t - 1] @ trans) * emis_f[t]
        c_f[t] = float(f_t.sum())
        if c_f[t] <= 0.0 or not math.isfinite(c_f[t]):
            return None
        filt[t] = f_t / c_f[t]
    beta_f = np.empty((n, 2))
    beta_f[-1] = 1.0
    for t in range(n - 2, -1, -1):
        beta_f[t] = trans @ (emis_f[t + 1] * beta_f[t + 1]) / c_f[t + 1]
    smooth = filt * beta_f
    smooth = smooth / np.where(smooth.sum(axis=1, keepdims=True) > 0.0, smooth.sum(axis=1, keepdims=True), 1.0)
    loglik = float(np.sum(np.log(c_f)))
    labels = np.argmax(smooth, axis=1).astype(int)
    return {"mu": mu.tolist(), "sigma": sd.tolist(), "trans": trans.tolist(),
            "filtered_prob": filt, "smoothed_prob": smooth, "labels": labels, "loglik": loglik}


def particle_filter_light(y: ArrayLike, n_particles: int = 1000, seed: int = 42) -> dict | None:
    """Bootstrap parçacık filtresi (Gordon ve ark. 1993), yerel-seviye durum-uzay modeli
    (y_t = seviye_t + gözlem-gürültüsü, seviye_t = seviye_{t-1} + süreç-gürültüsü) — dinamik
    beta/Kalman-beta'nın (bkz. quant_math.kalman_beta) doğrusal-olmayan/parçacık-tabanlı
    genellemesi. Gürültü ölçekleri ISINMA diliminden (ilk min(n, 20) gözlem) kaba sezgiyle tahmin
    edilir (obs_std=0.5*std(y_ısınma), proc_std=0.5*std(diff(y_ısınma))) — tam MLE kalibrasyonu YOK
    (fonksiyon adında "light"). Tur-127: eskiden TÜM diziden (gelecek dahil) alınıyordu; bir filtre
    yalnız geçmişle beslenmeli (BULGU-127-26).
    Etkin-örneklem-büyüklüğü (ESS) < n/2 olduğunda sistematik-YERİNE multinomial yeniden-
    örnekleme (rng.choice, ağırlıklı) yapılır. `seed` ZORUNLU determinizm için (aynı seed →
    bit-bit aynı çıktı). n_particles [10,5000] aralığına KIRPILIR (savunmacı üst sınır).

    Kısa (<5 nokta)/NaN/n_particles<10 girdi → None.

    Dönüş: {'filtered_mean','filtered_std','n_particles'}."""
    arr = _clean_1d(y, min_len=5)
    if arr is None:
        return None
    try:
        n_part = int(n_particles)
        seed_i = int(seed)
    except (TypeError, ValueError):
        return None
    if n_part < 10:
        return None
    n_part = min(n_part, 5000)

    rng = np.random.default_rng(seed_i)
    n = arr.size
    isinma = arr[: min(n, _ONSEL_ISINMA)]
    diffs = np.diff(isinma)
    global_sd = float(np.std(isinma))
    obs_std = global_sd * 0.5 if global_sd > 0.0 else 1.0
    diff_sd = float(np.std(diffs)) if diffs.size else 0.0
    proc_std = diff_sd * 0.5 if diff_sd > 0.0 else max(obs_std * 0.1, 1e-6)

    particles = rng.normal(float(arr[0]), obs_std, size=n_part)
    filtered_mean = np.empty(n)
    filtered_std = np.empty(n)
    filtered_mean[0] = float(np.mean(particles))
    filtered_std[0] = float(np.std(particles))

    # Tur-128 (BULGU-128-37, Gemini 3. tur): SIR önem ağırlığı ÖZYİNELEMELİDİR: w_t ∝ w_{t−1}·p(y_t | x_t). Eskiden
    # yeniden örnekleme yapılmayan adımda önceki ağırlıklar siliniyordu (w = pdf) → yerel-seviye modelinde tam
    # Kalman'a karşı RMSE 10× kötü. Momentler yeniden örneklemeden ÖNCE (ağırlıklı) alınır.
    # Tur-130 (BULGU-130-9): güncelleme LOG uzayında + log-sum-exp. Doğrusal uzayda > ~38·obs_std'lik bir sıçramada
    # pdf tüm parçacıklarda 0'a alt taşıyor, w_sum = 0 dalı ağırlıkları DÜZGÜNE sıfırlıyordu = yeni gözlem de geçmiş
    # ağırlıklar da yok sayılıyordu (y 0 → 1 sıçramasında 30 adım boyunca −0,002'de donuk). Log uzayında gözleme en
    # yakın parçacık seçilir ve filtre sıçramaya doğru yürür.
    weights = np.full(n_part, 1.0 / n_part)
    olcek = max(obs_std, 1e-8)
    for t in range(1, n):
        particles = particles + rng.normal(0.0, proc_std, size=n_part)
        with np.errstate(divide="ignore"):
            log_w = np.log(weights) - 0.5 * ((float(arr[t]) - particles) / olcek) ** 2
        tepe = float(np.max(log_w))
        if math.isfinite(tepe):
            w = np.exp(log_w - tepe)
            weights = w / float(w.sum())
        else:
            weights = np.full(n_part, 1.0 / n_part)
        filtered_mean[t] = float(np.sum(weights * particles))
        filtered_std[t] = float(np.sqrt(np.sum(weights * (particles - filtered_mean[t]) ** 2)))
        ess = 1.0 / float(np.sum(weights**2))
        if ess < n_part / 2.0:
            idx = rng.choice(n_part, size=n_part, p=weights)
            particles = particles[idx]
            weights = np.full(n_part, 1.0 / n_part)

    if not np.all(np.isfinite(filtered_mean)) or not np.all(np.isfinite(filtered_std)):
        return None
    return {"filtered_mean": filtered_mean, "filtered_std": filtered_std, "n_particles": n_part}


# ===========================================================================
# Kaba volatilite (rough volatility)
# ===========================================================================
_RV_WINDOW = 20


def _rolling_realized_vol(closes: np.ndarray, window: int = _RV_WINDOW) -> np.ndarray | None:
    """Kapanışlardan log-getiri + `window`-barlık kayan-pencere gerçekleşen-vol serisi (ddof=1).
    Yetersiz veri → None."""
    r = _log_returns(closes)
    if r.size < window + 20:
        return None
    vols = [float(np.std(r[i - window:i], ddof=1)) for i in range(window, r.size + 1)]
    arr = np.asarray(vols, dtype=float)
    return arr if arr.size >= 40 and np.all(arr > 0.0) else None


_RV_KOVA = 5    # örtüşmeyen gerçekleşen-vol penceresi (bar)


def realized_vol_hurst(closes: ArrayLike) -> float | None:
    """Log-oynaklık sürecinin Hurst üsteli (Gatheral-Jaisson-Rosenbaum 2018 yapı fonksiyonu, q = 2), ÖLÇÜM GÜRÜLTÜSÜ
    DÜZELTMELİ.

    Tur-136 (BULGU-136-O7): eski sürüm 20 barlık ÖRTÜŞEN pencerenin std'sine (log değil) `hurst_exponent` uyguluyordu.
    Örtüşen pencerede ardışık farklar yalnız giren/çıkan getirilerden doğar ve gecikmeyle √lag ölçeklenir → SABİT
    oynaklıklı GBM'de bile H ≈ 0,48 çıkıyordu (12 tohum; gerçek kaba vol H = 0,1'de 0,57, H = 0,3'te 0,66 — ölçü H'yi
    izlemiyordu). Şimdi:
      1. `_RV_KOVA` barlık ÖRTÜŞMEYEN pencerelerde log σ̂ = ½·log(ortalama r²);
      2. m(Δ) = ort[(log σ̂_{t+Δ} − log σ̂_t)²] − 2·Var(log σ̂) — Gauss getiride Var(log σ̂) = ψ′(k/2)/4 (k = pencere
         barı; örtüşmeyen pencerelerin gürültüsü bağımsızdır ve her gecikmeye AYNI sabiti ekler, eğimi 0'a büker);
      3. H = log √m(Δ) ~ log Δ eğimi (yalnız m > 0 olan gecikmeler).
    Ölçüldü (sentetik log-vol fBM, 30 tohum): H = 0,1 → 0,15 · H = 0,3 → 0,35; SABİT oynaklıkta 30'un 26'sında None.
    Sınırlar: Gauss gürültü varsayımı kalın kuyrukta gürültüyü eksik düşer (H AŞAĞI yanlı kalır — Fukasawa ve ark.
    2019'un ölçüm-hatası eleştirisi); vol-of-vol gürültüye göre küçükse H aşağı yanlıdır. Oynaklık dinamiği gürültüden
    ayırt EDİLEMİYORSA (düzeltilmiş m'nin gecikmelerin yarısından azında pozitif olması ya da H ∉ (0, 1]) **None**:
    ölçüm yokluğu "kaba" diye raporlanmaz. En az 200 kapanış (40 pencere) ister; kısa/NaN/dejenere → None."""
    arr = _clean_1d(closes, min_len=_RV_KOVA * 40 + 1)
    if arr is None or np.any(arr <= 0.0):
        return None
    r = np.diff(np.log(arr))
    n = r.size // _RV_KOVA
    rv = (r[: n * _RV_KOVA].reshape(n, _RV_KOVA) ** 2).mean(axis=1)
    if n < 40 or not np.all(rv > 0.0):
        return None
    ls = 0.5 * np.log(rv)
    gurultu = 2.0 * float(_polygamma(1, _RV_KOVA / 2.0)) / 4.0
    ml = min(20, n // 3)
    lag_l: list[float] = []
    sf_l: list[float] = []
    for d in range(1, ml + 1):
        m = float(np.mean((ls[d:] - ls[:-d]) ** 2)) - gurultu
        if m > 0.0:
            lag_l.append(float(d))
            sf_l.append(m)
    if len(lag_l) < max(3, ml // 2):
        return None
    h = float(np.polyfit(np.log(lag_l), 0.5 * np.log(sf_l), 1)[0])
    return h if (math.isfinite(h) and 0.0 < h <= 1.0) else None


def rough_vol_forecast(closes: ArrayLike, horizon: int = 5) -> dict | None:
    """Kaba-volatilite (rough vol) tabanlı BASİT öngörü (bilinçli yaklaşıklık — tam rBergomi
    kalibrasyonu DEĞİL): log-vol serisi uzun-vadeli ortalamasına, Hurst'e bağlı bir hızla
    üstel olarak geri döner (kappa = max(0.05, 1-H) — H<0.5 [kaba/anti-kalıcı] daha hızlı
    ortalamaya-dönüş anlamına gelir, bu basit haritalama docstring'te AÇIKÇA yaklaşıklık
    olarak işaretlenir). forecast_log[h] = mean_log_vol + (last_log_vol-mean_log_vol)*
    exp(-kappa*h), h=1..horizon.

    En az 201 kapanış (Tur-136: H tahmincisi 40 örtüşmeyen pencere ister)/horizon<1/NaN/dejenere vol-serisi ya da
    oynaklık dinamiği ölçüm gürültüsünden ayırt edilemiyorsa (H None) → None.

    Dönüş: {'hurst','last_vol','forecast' (liste, uzunluk=horizon),'horizon'}."""
    arr = _clean_1d(closes, min_len=100)
    if arr is None:
        return None
    try:
        hz = int(horizon)
    except (TypeError, ValueError):
        return None
    if hz < 1:
        return None
    vol_arr = _rolling_realized_vol(arr)
    if vol_arr is None:
        return None
    # Tur-136 (BULGU-136-O7): H gürültü-düzeltmeli örtüşmeyen tahminciden; dinamik gürültüden ayırt edilemiyorsa None.
    h_val = realized_vol_hurst(arr)
    if h_val is None:
        return None
    log_vol = np.log(vol_arr)
    mean_log_vol = float(np.mean(log_vol))
    last_log_vol = float(log_vol[-1])
    kappa = max(0.05, 1.0 - h_val)
    steps = np.arange(1, hz + 1, dtype=float)
    forecast_log = mean_log_vol + (last_log_vol - mean_log_vol) * np.exp(-kappa * steps)
    forecast_vol = np.exp(forecast_log)
    if not np.all(np.isfinite(forecast_vol)):
        return None
    return {"hurst": float(h_val), "last_vol": float(vol_arr[-1]),
            "forecast": forecast_vol.tolist(), "horizon": hz}


# ===========================================================================
# Yol imzaları (path signatures) — Chen (1957) yinelemeli kombinasyon kimliği
# ===========================================================================
def _chen_combine(
    s1_a: np.ndarray, s2_a: np.ndarray, s1_b: np.ndarray, s2_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """İki ardışık yol-parçasının seviye-1/2 imzalarını Chen kimliğiyle birleştirir (a=önce
    biriken, b=yeni parça): S1=S1_a+S1_b, S2=S2_a + S1_a⊗S1_b + S2_b."""
    s1 = s1_a + s1_b
    s2 = s2_a + np.outer(s1_a, s1_b) + s2_b
    return s1, s2


def _chen_combine3(
    s1_a: np.ndarray, s2_a: np.ndarray, s3_a: np.ndarray,
    s1_b: np.ndarray, s2_b: np.ndarray, s3_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seviye-3 için Chen kimliği (seviye-1/2 `_chen_combine` ile aynı; seviye-3 ek terim
    S3 = S3_a + S2_a⊗S1_b + S1_a⊗S2_b + S3_b)."""
    s1, s2 = _chen_combine(s1_a, s2_a, s1_b, s2_b)
    s3 = (
        s3_a
        + np.einsum("ij,k->ijk", s2_a, s1_b)
        + np.einsum("i,jk->ijk", s1_a, s2_b)
        + s3_b
    )
    return s1, s2, s3


def signature_level2(path_2d: ArrayLike) -> np.ndarray:
    """Yol-imzası (path signature), seviye-2'ye kesilmiş — Chen (1957) yinelemeli kombinasyon
    kimliğiyle parça-doğrusal (piecewise-linear) yol için TAM (yaklaşıklık DEĞİL) kapalı-form
    hesaplama. `path_2d`: (n_nokta, d_boyut). Dönüş: [S1 (d) | S2.ravel() (d²)] tek boyutlu
    dizi (uzunluk d+d²). Model-bağımsız zaman-serisi özellik üretimi (neural girdisine ek —
    bkz. AI_V3_DERIN_BEYIN_PLAN §C). <2 nokta/dejenere girdi → boş dizi (İSTİSNA YOK, yapısal
    dönüşüm — None DEĞİL).

    ANALİTİK ÇAPA (test dosyasında doğrulanır): 1-boyutlu yol için S2 = 0.5*(toplam-artış)²,
    yol ARA-NOKTALARDAN BAĞIMSIZ (yalnız uç noktalara bağlı) — Chen kimliğinin bilinen sonucu."""
    arr = _clean_2d(path_2d, min_rows=2, min_cols=1)
    if arr is None:
        return np.array([], dtype=float)
    d = arr.shape[1]
    s1 = np.zeros(d)
    s2 = np.zeros((d, d))
    for k in range(1, arr.shape[0]):
        delta = arr[k] - arr[k - 1]
        d1 = delta
        d2 = 0.5 * np.outer(delta, delta)
        s1, s2 = _chen_combine(s1, s2, d1, d2)
    return np.concatenate([s1, s2.ravel()]).astype(float)


def signature_level3(path_2d: ArrayLike) -> np.ndarray:
    """`signature_level2` ile AYNI Chen-kimliği yöntemi, seviye-3'e genişletilmiş. Dönüş:
    [S1 (d) | S2.ravel() (d²) | S3.ravel() (d³)] tek boyutlu dizi (uzunluk d+d²+d³). <2 nokta/
    dejenere girdi → boş dizi (İSTİSNA YOK, yapısal dönüşüm)."""
    arr = _clean_2d(path_2d, min_rows=2, min_cols=1)
    if arr is None:
        return np.array([], dtype=float)
    d = arr.shape[1]
    s1 = np.zeros(d)
    s2 = np.zeros((d, d))
    s3 = np.zeros((d, d, d))
    for k in range(1, arr.shape[0]):
        delta = arr[k] - arr[k - 1]
        d1 = delta
        d2 = 0.5 * np.outer(delta, delta)
        d3 = np.einsum("i,j,k->ijk", delta, delta, delta) / 6.0
        s1, s2, s3 = _chen_combine3(s1, s2, s3, d1, d2, d3)
    return np.concatenate([s1, s2.ravel(), s3.ravel()]).astype(float)


# ===========================================================================
# Motif/anomali (basitleştirilmiş matrix profile / STOMP)
# ===========================================================================
def matrix_profile_light(x: ArrayLike, m: int) -> dict | None:
    """STOMP (Yeh ve ark. 2016) basitleştirmesi — O(n²) KABUL EDİLİR (n küçükken; büyük n için
    gerçek STOMP/MASS-FFT gerekir, burada YOK). Her uzunluk-`m` alt-diziyi z-normalize edip
    diğer tüm alt-dizilere Öklid uzaklığı hesaplar; kendi-eşleşme bölgesi (±m/2, "trivial match
    zone") DIŞLANIR. `profile[i]` = en-yakın (dışlama-bölgesi hariç) alt-dizinin uzaklığı.

    motif_idx: profili EN KÜÇÜK olan (i,j) çifti (en çok tekrar eden desen).
    discord_idx: profili EN BÜYÜK olan i (en anormal/tekrar-etmeyen alt-dizi).

    Kısa (<4 nokta)/m<2/m>n//2/NaN girdi → None.

    Dönüş: {'profile','profile_index','motif_idx','discord_idx'}."""
    arr = _clean_1d(x, min_len=4)
    if arr is None:
        return None
    try:
        mlen = int(m)
    except (TypeError, ValueError):
        return None
    n = arr.size
    if mlen < 2 or mlen > n // 2:
        return None
    num_sub = n - mlen + 1
    subs = np.empty((num_sub, mlen))
    for i in range(num_sub):
        seg = arr[i:i + mlen]
        mu = float(np.mean(seg))
        sd = float(np.std(seg))
        # Tur-204: 20 adet 0,1'in std'si 1,4e-17 çıkar → "sabit pencere" eşiği göreli olmalı.
        subs[i] = (seg - mu) / sd if sd > 1e-12 * abs(mu) else np.zeros(mlen)

    profile = np.full(num_sub, np.inf)
    profile_index = np.full(num_sub, -1, dtype=int)
    exclusion = max(1, mlen // 2)
    for i in range(num_sub):
        dists = np.sqrt(np.sum((subs - subs[i]) ** 2, axis=1))
        lo_ex = max(0, i - exclusion)
        hi_ex = min(num_sub, i + exclusion + 1)
        dists[lo_ex:hi_ex] = np.inf
        j = int(np.argmin(dists))
        profile[i] = float(dists[j])
        profile_index[i] = j if math.isfinite(dists[j]) else -1

    finite_mask = np.isfinite(profile)
    if not np.any(finite_mask):
        return None
    motif_i = int(np.where(finite_mask)[0][np.argmin(profile[finite_mask])])
    motif_j = int(profile_index[motif_i])
    discord_idx = int(np.where(finite_mask)[0][np.argmax(profile[finite_mask])])
    motif_idx = (motif_i, motif_j) if motif_j >= 0 else None
    return {"profile": profile, "profile_index": profile_index,
            "motif_idx": motif_idx, "discord_idx": discord_idx}


# ===========================================================================
# Numerik altyapı (QP, adaptif integral, log-sum-exp, FFT konvolüsyon)
# ===========================================================================
def qp_solve(
    p: ArrayLike, q: ArrayLike, a_eq: ArrayLike | None = None, b_eq: ArrayLike | None = None,
    lb: ArrayLike | float | None = None, ub: ArrayLike | float | None = None,
) -> np.ndarray | None:
    """min 0.5·xᵀPx + qᵀx  k.k.  A_eq·x=b_eq, lb<=x<=ub — scipy.optimize.minimize (SLSQP)
    sarmalı. P simetrik-OLMAYABİLİR girdide 0.5(P+Pᵀ) ile simetrize edilir (savunmacı — QP
    tanımı simetrik P varsayar). `lb`/`ub` skaler verilirse TÜM boyutlara yayılır (broadcast).

    Boyut uyuşmazlığı/dönüştürülemez P,q/A_eq sütun-sayısı≠n/yakınsamama → None.

    NOT: portfolio.py (WP-P, Dalga-2 kardeşi) bu fonksiyonu FONKSİYON-İÇİNDE lazy import
    edip yoksa kendi SLSQP yedeğine düşer — Dalga-2 içi bağımlılık kasıtlı gevşek (paralel
    ajan teslimini bloklamaz, bkz. AI_V3_DERIN_BEYIN_SPEC.md §3.10)."""
    p_arr = _clean_2d(p, min_rows=1, min_cols=1)
    if p_arr is None or p_arr.shape[0] != p_arr.shape[1]:
        return None
    n = p_arr.shape[0]
    q_arr = _clean_1d(q, min_len=n)
    if q_arr is None or q_arr.size != n:
        return None
    p_sym = 0.5 * (p_arr + p_arr.T)

    a_eq_arr = None
    b_eq_arr = None
    if a_eq is not None:
        try:
            a_eq_arr = np.asarray(a_eq, dtype=float)
        except (TypeError, ValueError):
            return None
        if a_eq_arr.ndim == 1:
            a_eq_arr = a_eq_arr.reshape(1, -1)
        if a_eq_arr.ndim != 2 or a_eq_arr.shape[1] != n or not np.all(np.isfinite(a_eq_arr)):
            return None
        if b_eq is None:
            return None
        b_eq_arr = _clean_1d(b_eq, min_len=a_eq_arr.shape[0])
        if b_eq_arr is None or b_eq_arr.size != a_eq_arr.shape[0]:
            return None

    def _bound_vec(v: ArrayLike | float | None, default: float) -> np.ndarray | None:
        if v is None:
            return np.full(n, default)
        try:
            va = np.asarray(v, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            return None
        if va.size == 1:
            return np.full(n, float(va[0]))
        return va if va.size == n else None

    lb_arr = _bound_vec(lb, -np.inf)
    ub_arr = _bound_vec(ub, np.inf)
    # Tur-134 (BULGU-134-M8p, Gemini 6. denetim): NaN sınır denetlenmiyordu (lb=[nan, 0] → None yerine [0, 0]); lo > ub
    # de tutarsız kutudur.
    if (lb_arr is None or ub_arr is None or np.isnan(lb_arr).any() or np.isnan(ub_arr).any()
            or (lb_arr > ub_arr).any()):
        return None
    bounds = list(zip(lb_arr.tolist(), ub_arr.tolist(), strict=True))

    def obj(xv: np.ndarray) -> float:
        return float(0.5 * xv @ p_sym @ xv + q_arr @ xv)

    def jac(xv: np.ndarray) -> np.ndarray:
        return p_sym @ xv + q_arr

    constraints = []
    if a_eq_arr is not None:
        constraints.append({"type": "eq", "fun": lambda xv: a_eq_arr @ xv - b_eq_arr,
                             "jac": lambda xv: a_eq_arr})

    finite_lb = np.where(np.isfinite(lb_arr), lb_arr, -1e6)
    finite_ub = np.where(np.isfinite(ub_arr), ub_arr, 1e6)
    x0 = np.clip(np.zeros(n), finite_lb, finite_ub)
    try:
        res = minimize(obj, x0, jac=jac, method="SLSQP", bounds=bounds, constraints=constraints,
                        options={"maxiter": 300, "ftol": 1e-14})
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None
    if not res.success or not np.all(np.isfinite(res.x)):
        return None
    return np.asarray(res.x, dtype=float)


def adaptive_quad(f: object, a: float, b: float) -> float | None:
    """Uyarlamalı sayısal integral (scipy.integrate.quad sarmalı). `f` çağrılabilir olmalı
    (keyfi kullanıcı fonksiyonu — İÇİNDE ne fırlatırsa fırlatsın YAKALANIR, İSTİSNA DIŞARI
    SIZMAZ). Geçersiz sınır (a/b sonlu-değil)/çağrılamaz `f`/yakınsamama → None."""
    af = _as_float(a)
    bf = _as_float(b)
    if af is None or bf is None or not callable(f):
        return None
    try:
        val, _err = _quad(f, af, bf)
    except Exception:
        return None
    return float(val) if math.isfinite(val) else None


def logsumexp_stable(x: ArrayLike) -> float:
    """Sayısal kararlı log-sum-exp: log(sum(exp(x))), max-çıkarma hilesiyle (taşma/düşük-akış
    korumalı). Boş girdi → -inf; NaN içeren girdi → nan; (NaN yokken) +inf içeren girdi → +inf;
    tamamı -inf (hiç sonlu değer yok, NaN da yok) → -inf (matematiksel olarak doğru: her terim
    exp(-inf)=0, log(0)=-inf). Hiçbir girdi İSTİSNA fırlatmaz."""
    arr = _as_1d(x)
    if arr.size == 0:
        return float("-inf")
    if np.any(np.isnan(arr)):
        return float("nan")
    if np.any(np.isposinf(arr)):
        return float("inf")
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return float("-inf")   # tamamı -inf (NaN/+inf yukarıda elendi)
    vals = arr[finite_mask]
    m = float(np.max(vals))
    s = float(np.sum(np.exp(vals - m)))
    if s <= 0.0:
        return float("-inf")
    result = m + math.log(s)
    return float(result) if math.isfinite(result) else result


def fft_convolve(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """FFT-tabanlı TAM (full) konvolüsyon — `np.convolve(a,b,mode='full')` ile SAYISAL OLARAK
    eşdeğer (bkz. test dosyası), büyük dizilerde O(n log n) (np.convolve'nin doğrudan O(n²)
    yerine). Boş girdi (a veya b) → boş dizi (İSTİSNA YOK, yapısal dönüşüm)."""
    arr_a = _as_1d(a)
    arr_b = _as_1d(b)
    if arr_a.size == 0 or arr_b.size == 0:
        return np.array([], dtype=float)
    n_out = arr_a.size + arr_b.size - 1
    n_fft = 1
    while n_fft < n_out:
        n_fft *= 2
    fa = np.fft.rfft(arr_a, n_fft)
    fb = np.fft.rfft(arr_b, n_fft)
    conv = np.fft.irfft(fa * fb, n_fft)[:n_out]
    return conv.astype(float)
