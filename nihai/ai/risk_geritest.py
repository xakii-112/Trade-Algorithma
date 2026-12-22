"""risk_geritest.py — VaR/ES GERİ TESTİ ve oynaklık tahmini karşılaştırması (Tur-129, KARAR-DIŞI).

SORU: risk panelindeki VaR/CVaR/EVaR sayıları TEK BİR örneklemin özetidir; hiçbiri "bu model geçmişte
söylediği sıklıkta mı yanıldı?" sorusunu sormaz. Basel/FRTB'nin risk modeli için istediği budur:
her gün YALNIZ o güne kadarki veriyle bir sonraki günün VaR/ES'ini tahmin et, sonra gerçekleşenle sına.

MODELLER (hepsi NEDENSEL — t gününün tahmini yalnız r[:t]'yi görür; testte kilitli):
  hs      tarihsel simülasyon: son W getirinin ampirik kuantili (quant_math.var_historical ile aynı
          `np.percentile` tanımı) · ES Acerbi-Tasche kesirli kuyruk (cvar_historical ile aynı)
  ewma    RiskMetrics λ=0,94, sıfır ortalama, Gauss kuantil
  garch · gjr · egarch   W günlük pencerede Gauss QMLE, her `yeniden` günde bir yeniden uydurulur;
          aradaki günlerde parametre SABİT, koşullu varyans gerçekleşen getiriyle ileri süzülür
  fhs     filtrelenmiş tarihsel simülasyon (Barone-Adesi 1999): GARCH σ_t × pencerenin standartlaştırılmış
          artıklarının ampirik kuantili — Gauss kuyruk varsayımı YOK

NEDEN C (nihai/native): 2.000 günlük seride 500 günlük pencere ve 21 günlük yeniden uydurma = model başına
72 uydurma. GARCH ailesinin olabilirliği + ANALİTİK gradyanı C'de hesaplanır (SLSQP'ye jac=True; sonlu
fark yok) ve uydurma bir öncekinden sıcak başlar. Yerel kütüphane yoksa aynı hesap Python referansıyla
koşar (sonuç aynı, süre ~10 kat).

TESTLER
  kupiec_pof      ihlal ORANI p mi? (LR ~ χ²(1))
  christoffersen  ihlaller BAĞIMSIZ mı? (LR_ind ~ χ²(1)) ve koşullu kapsama (LR_cc = POF + IND ~ χ²(2))
  basel_trafik    son 250 günün ihlal sayısının binom kümülatif olasılığı: < %95 YEŞİL, < %99,99 SARI,
                  aksi KIRMIZI (Basel 1996; %99 VaR'da 0–4 / 5–9 / ≥10)
  acerbi_szekely_z2  ES'in kendisi: Z2 = Σ r_t·I_t / (T·α·ES_t) + 1, H0'da E[Z2]=0, negatif = ES düşük.
                  Eşikler α=%2,5 için −0,70 (%95) / −1,80 (%99,99) — Acerbi & Szekely (2014) bu eşiklerin
                  dağılımdan neredeyse bağımsız olduğunu gösterdi; başka α'da eşik YOKTUR (None).

OYNAKLIK TAHMİNİ: QLIKE = ln σ̂² + r²/σ̂² ve MSE = (r² − σ̂²)² — Patton (2011): gürültülü vekilde (r²)
sıralamayı bozmayan iki kayıp. Model Confidence Set (Hansen, Lunde, Nason 2011, T_max, durağan bootstrap)
"en iyi model hangisi?" yerine "veri hangilerini AYIRT EDEMİYOR?" sorusunu yanıtlar.

TUR-191 — KALIN KUYRUK ve KUANTİL (Tur-129'un açık kalemi: Gauss modeller %99'da Kupiec'ten KALIYORDU)
  garch_t · gjr_t · egarch_t   birim varyanslı Student-t(ν) yenilik, ν pencerede θ ile BİRLİKTE uydurulur
          (θ gradyanı C'de `nq_garch_t_parca`, ν'ya bağlı lnΓ/digamma burada). VaR/ES t kuantilinden.
  caviar_sav · caviar_as   CAViaR (Engle-Manganelli 2004): VaR'ın KENDİSİ kuantil özyinelemesiyle; dağılım
          varsayımı YOK, her α ayrı uydurulur (pinball kaybı, Nelder-Mead C'de), GENİŞLEYEN pencere (kayan 500
          günde %1 kuantilini ~5 ihlal tanımlıyordu — ölçüm `kayan_tahmin` içinde). ES üretmez → ES testlerine girmez.
  dq_testi        Engle-Manganelli DQ: ihlal − α'nın kendi gecikmelerine + VaR'a regresyonu; Christoffersen'in
                  yalnız ardışık ihlale bakan testinden güçlü (ihlal ↔ VaR düzeyi ilişkisini de yakalar).
  fz0_kayip       Fissler-Ziegel FZ0 (Patton, Ziegel, Chen 2019): VaR+ES'yi BİRLİKTE puanlayan tutarlı kayıp
                  → MCS "hangi modeller kuyruğu (VaR ve ES birlikte) ayırt edilemeyecek kadar iyi tahmin ediyor?"
  tick_kayip      pinball (VaR %99 için tutarlı kayıp) → CAViaR dahil tüm modeller tek MCS'de.
  z2 `p_sim`      Z2'nin p-değeri modelin KENDİ öngörü dağılımından simülasyonla (N / t / pencereden çekiliş);
                  sabit −0,70/−1,80 eşikleri yalnız α=%2,5 ve T=250 içindir, p_sim her modele kendi H0'ını sorar.

TUR-192 — GÜN İÇİ GERÇEKLEŞEN VARYANS (Tur-191'in ölçümü: kusur yenilik ŞEKLİ değil oynaklık DİNAMİĞİ — FHS de
Student-t ile aynı yerde kaldı; günlük kapanışla kurulan ölçek oynaklık değişimini bir gün geç görür)
  har     HAR-RV (Corsi 2009): ln RV'nin gün/hafta/ay ortalamalarına EKK; kuyruk FHS.
  rgarch  Realized GARCH log-doğrusal (Hansen, Huang, Shek 2012): ln h_t = ω + β ln h_{t−1} + γ ln x_{t−1} +
          ölçüm denklemi; MLE analitik gradyanla (doğrusal özyineleme → lfilter, C gerekmedi); kuyruk FHS.
  RV `nihai.data.gun_ici_rv` (yerel SIP 1 dk → 5 dk getiri karesi + gece boşluğu²). Yalnız `rv=` verilince koşar:
  MODELLER getiriyle koşanlardır, TUM_MODELLER = MODELLER + RV_MODELLER.
  BULGU-192-1 (Tur-129'dan beri): başarısız uydurmada yedek parametre ÖNCEKİ pencerenin ölçeğindeydi → `olcek_cevir`.
  BULGU-192-2: EGARCH tersinirliği denetlenmiyordu: haber etki eğrisinin azalan kolunda (α < −|γ| ya da tek yönlü
          şok dizisi) süzgeç sarmal çöküyordu (TLT EGARCH-t 2020-03: σ² 1,9e-22, QLIKE ort. 6e20). Uydurma örneklem
          Lyapunov üssü Λ̂ < 0 değilse reddedilir; hiçbir aday tersinir değilse Λ̂ ≤ −0,001 kısıtlı kararlı QML
          (Wintenberger 2013). Gauss EGARCH'ta α ≥ 0 sınırı DENENDİ, ölçülerek bırakıldı: kaldıraç etkisini keser
          (TSLA %99 ihlal %1,89 → %4,18); EGARCH-t'de arama kutusu α ≥ 0 kalır (doğruluk aynı, 4 kat hızlı).

TUR-193 — KOŞULLU EVT (Tur-192'nin kalan kusuru: %99 ihlal %1,31–1,38; FHS 500 günlük pencerede %1 kuantilini ~5
gözlemle tanımlıyor)
  fhs_evt · har_evt · rgarch_evt   aynı ölçek (GARCH / HAR-RV / Realized GARCH), kuyruk koşullu EVT (McNeil-Frey 2000):
          her yeniden uydurmada pencerenin standartlaştırılmış KAYIPLARININ üst %10'una GPD (PWM başlangıçlı MLE);
          VaR/ES kapalı formdan (`evt_kuyruk`). Ölçek tabanla aynı → σ²'si MCS'nin QLIKE/MSE ailesine girmez.

Bu bir kenar iddiası DEĞİLDİR ve hiçbir karar yoluna bağlanmaz (ACI DERS #5).
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import xlogy

from nihai import native
from nihai.ai import quant_math as qm

PMAX = 0.999                       # quant_math._GARCH_PERSIST_MAX ile aynı (testte kilitli)
EGARCH_BETA_MAX = 0.999
EGARCH_LYAP_PAY = 1e-3             # Tur-192: kararlı QML'de Λ̂ ≤ −pay (sınırda süzgeç kıl payı tersinir kalmasın)
EWMA_LAMBDA = 0.94                 # RiskMetrics (1996) günlük
SEVIYELER = (0.01, 0.025, 0.05)    # VaR %99 · %97,5 (ES ile eş) · %95
ES_SEVIYE = 0.025                  # FRTB: ES %97,5
Z2_ESIK = {0.025: (-0.70, -1.80)}  # Acerbi & Szekely (2014) — yalnız α=%2,5
T_MODELLER = ("garch_t", "gjr_t", "egarch_t")                       # Tur-191
CAVIAR_MODELLER = ("caviar_sav", "caviar_as")                       # Tur-191
RV_TABAN = ("har", "rgarch")                                        # Tur-192: gün içi RV ölçeği
EVT_MODELLER = ("fhs_evt", "har_evt", "rgarch_evt")                 # Tur-193: aynı ölçek, GPD kuyruk
RV_MODELLER = ("har", "har_evt", "rgarch", "rgarch_evt")            # gün içi RV gerektirir (rv=)
MODELLER = (("hs", "ewma", "garch", "gjr", "egarch", "fhs", "fhs_evt") + T_MODELLER
            + CAVIAR_MODELLER)                                      # getiriyle koşanlar
TUM_MODELLER = MODELLER + RV_MODELLER
# σ² MCS'si: fhs/fhs_evt σ²'si = garch, *_evt σ²'si = tabanı (aynı kolon iki kez girmez); CAViaR σ² yok
MCS_MODELLER = ("hs", "ewma", "garch", "gjr", "egarch") + T_MODELLER + RV_TABAN
EVT_ORAN = 0.10                    # McNeil-Frey (2000): eşik = kayıpların üst %10'u (500 günde k = 50)
EVT_XI_SINIR = (-0.45, 0.95)       # ξ ≥ 1'de ES tanımsız; ξ < −0,5'te MLE düzenli değil (Smith 1985)
EVT_EN_AZ_ASIM = 20
HAR_GECIKME = (1, 5, 22)           # Corsi (2009): gün · hafta · ay
RGARCH_SINIR = [(-3.0, 3.0), (0.0, 0.999), (0.0, 1.0), (-5.0, 5.0), (0.0, 3.0), (-1.0, 1.0), (-1.0, 1.0), (-4.0, 2.0)]
RGARCH_KALICILIK_MAX = 0.999
NU_SINIR = (2.1, 100.0)            # ν < 2 varyans tanımsız; 100'de t ≈ Gauss
NU_BASLANGIC = 8.0
Z2_SIM_M = 2000                    # Z2 p_sim çekiliş sayısı
Z2_SIM_K = 250                     # Z2 trafik penceresiyle AYNI (Tur-130)
DQ_GECIKME = 4                     # Engle-Manganelli (2004) uygulaması
_N = NormalDist()

_BASLANGIC = {
    "garch": [np.array([max(1.0 - a - b, 1e-10), a, b]) for a, b in
              ((0.05, 0.90), (0.10, 0.85), (0.05, 0.80), (0.15, 0.75), (0.02, 0.95))],
    "gjr": [np.array([max(1.0 - a - 0.5 * g - b, 1e-10), a, g, b]) for a, g, b in
            ((0.03, 0.06, 0.88), (0.05, 0.10, 0.80), (0.02, 0.02, 0.94), (0.08, 0.00, 0.85),
             (0.10, 0.15, 0.70))],
    "egarch": [np.array([0.0, a, g, b]) for a, g, b in
               ((0.10, -0.05, 0.90), (0.15, -0.10, 0.85), (0.05, 0.00, 0.95))],
}


# ---------------------------------------------------------------------------
# Hızlı uydurma (C olabilirlik + analitik gradyan)
# ---------------------------------------------------------------------------
def _amac(theta: np.ndarray, model: str, eps: np.ndarray) -> tuple[float, np.ndarray]:
    if model.endswith("_t"):
        r = native.garch_t_nll_grad(model[:-2], eps, theta, 1.0)
    else:
        r = native.garch_nll_grad(model, eps, theta, 1.0)
    if r is None:
        return 1e10, np.zeros(theta.size)
    return r


def _kabul(model: str, x: np.ndarray) -> bool:
    if not np.all(np.isfinite(x)):
        return False
    if model.endswith("_t"):
        if not NU_SINIR[0] <= float(x[-1]) <= NU_SINIR[1]:
            return False
        return _kabul(model[:-2], x[:-1])
    if model == "garch":
        w, a, b = x
        return w > 0.0 and a >= 0.0 and b >= 0.0 and a + b < 1.0
    if model == "gjr":
        w, a, g, b = x
        return w > 0.0 and a >= 0.0 and b >= 0.0 and a + g >= -1e-12 and a + 0.5 * g + b < 1.0
    return abs(float(x[3])) < EGARCH_BETA_MAX - 1e-9          # + tersinirlik `hizli_uydur`da (veri gerekir; BULGU-192-2)


def egarch_lyapunov(theta: np.ndarray, eps: np.ndarray) -> float:
    """EGARCH süzgecinin örneklem Lyapunov üssü (Wintenberger 2013, tersinirlik):
        Λ̂ = ort_t log|β − ½(α|ẑ_t| + γ ẑ_t)|,   ẑ_t = ε_t / σ̂_t  (θ ile süzülmüş, birim ölçek)
    Süzgecin ln σ²'ye göre türevi β − ½(α|z| + γz)'dir; Λ̂ ≥ 0 iken süzgeç başlangıcını UNUTMAZ ve tek yönlü bir şok
    dizisinde (haber etki eğrisinin azalan kolunda) sarmal biçimde çöker/patlar. Süzülemeyen θ → +∞."""
    th = np.asarray(theta, dtype=float)
    yol = native.garch_suz("egarch", eps, th[:4], 1.0)
    if yol is None or not np.all(np.isfinite(yol)) or not float(np.min(yol)) > 0.0:
        return math.inf
    return qm.egarch_lyapunov(float(th[1]), float(th[2]), float(th[3]), eps / np.sqrt(yol[:-1]))


def _egarch_sinir(ek: list) -> list:
    """EGARCH arama kutusu. Gauss'ta α serbest (kaldıraç: α < 0, γ < 0 meşru; α ≥ 0 TSLA %99 ihlalini %1,89 →
    %4,18 yapıyordu). Student-t'de α ≥ 0: ölçüldü (6 sembol × 10 yıl) açık α doğruluk KAZANDIRMIYOR (%99 ihlal
    %1,70 ↔ %1,71, QLIKE −7,330 ↔ −7,332) ama L-BFGS-B'yi ort. 39 → 131 iterasyona çıkarıp TLT'yi 3,9 → 16,6 sn
    yapıyordu. Güvence iki türevde de tersinirlik denetimidir (`egarch_lyapunov`), kutu değil."""
    return [(-5.0, 5.0), (0.0 if ek else -2.0, 2.0), (-2.0, 2.0), (-EGARCH_BETA_MAX, EGARCH_BETA_MAX)] + ek


def _egarch_kararli(model: str, eps: np.ndarray, temel: list[np.ndarray]):
    """Kararlı QML (Wintenberger 2013): olabilirliği Λ̂(θ) ≤ −EGARCH_LYAP_PAY kısıtıyla yeniden maksimize eder; yalnız
    kısıtsız MLE tersinemez çıktığında çağrılır. Başlangıç noktaları tersinir olanlarla sınırlı."""
    ek: list[tuple[float, float | None]] = [NU_SINIR] if model.endswith("_t") else []
    en_iyi = None
    for x0 in temel:
        if not egarch_lyapunov(x0, eps) < 0.0:
            continue
        try:
            res = minimize(_amac, x0, args=(model, eps), jac=True, method="SLSQP", bounds=_egarch_sinir(ek),
                           constraints=[{"type": "ineq", "fun": lambda th: -EGARCH_LYAP_PAY - egarch_lyapunov(th, eps)}],
                           options={"maxiter": 300, "ftol": 1e-12})
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if not res.success or not math.isfinite(float(res.fun)) or float(res.fun) >= 1e9:
            continue
        if not _kabul(model, res.x) or not egarch_lyapunov(res.x, eps) < 0.0:
            continue
        if en_iyi is None or res.fun < en_iyi.fun:
            en_iyi = res
    return en_iyi


def _tek_uydur(model: str, eps: np.ndarray, x0: np.ndarray):
    taban = model[:-2] if model.endswith("_t") else model
    ek: list[tuple[float, float | None]] = [NU_SINIR] if model.endswith("_t") else []   # Student-t: ν sondadır
    sifir = [0.0] * len(ek)
    if taban == "egarch":
        return minimize(_amac, x0, args=(model, eps), jac=True, method="L-BFGS-B",
                        bounds=_egarch_sinir(ek), options={"maxiter": 400, "ftol": 1e-12})
    if taban == "garch":
        bounds = [(1e-12, None), (0.0, PMAX), (0.0, PMAX)] + ek
        cons = [{"type": "ineq", "fun": lambda x: PMAX - x[1] - x[2],
                 "jac": lambda x: np.array([0.0, -1.0, -1.0] + sifir)}]
    else:
        bounds = [(1e-12, None), (0.0, PMAX), (-PMAX, PMAX), (0.0, PMAX)] + ek
        cons = [{"type": "ineq", "fun": lambda x: PMAX - (x[1] + 0.5 * x[2] + x[3]),
                 "jac": lambda x: np.array([0.0, -1.0, -0.5, -1.0] + sifir)},
                {"type": "ineq", "fun": lambda x: x[1] + x[2],
                 "jac": lambda x: np.array([0.0, 1.0, 1.0, 0.0] + sifir)}]
    return minimize(_amac, x0, args=(model, eps), jac=True, method="SLSQP", bounds=bounds,
                    constraints=cons, options={"maxiter": 300, "ftol": 1e-12})


def hizli_uydur(model: str, eps_birim: np.ndarray, sicak: np.ndarray | None = None) -> dict | None:
    """Birim varyanslı artıklarda (eps/√var0) Gauss QMLE. `sicak` verilirse önce ondan başlanır ve
    yakınsarsa çoklu başlangıç ATLANIR (kayan pencerede komşu pencerelerin optimumu yakındır);
    yakınsamazsa `quant_math`'in sabit başlangıç listesi denenir, en düşük NLL seçilir.
    Dönüş {'theta' (birim ölçek), 'nll', 'sicak_kullanildi'} ya da None."""
    eps = np.ascontiguousarray(eps_birim, dtype=float)
    if model.endswith("_t"):       # Tur-191: Gauss başlangıçları + ν = 8
        temel = [np.append(x, NU_BASLANGIC) for x in _BASLANGIC[model[:-2]]]
    else:
        temel = _BASLANGIC[model]
    adaylar = ([np.asarray(sicak, dtype=float)] if sicak is not None else []) + temel
    egarch_mi = model.startswith("egarch")
    en_iyi = None
    for i, x0 in enumerate(adaylar):
        try:
            res = _tek_uydur(model, eps, x0)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if not res.success or not math.isfinite(float(res.fun)) or float(res.fun) >= 1e9:
            continue
        if not _kabul(model, res.x):
            continue
        if egarch_mi and not egarch_lyapunov(res.x, eps) < 0.0:
            continue                                # Tur-192 (BULGU-192-2): tersinemez süzgeç kabul edilmez
        if en_iyi is None or res.fun < en_iyi[0].fun:
            en_iyi = (res, i == 0 and sicak is not None)
        if sicak is not None and i == 0:
            break                                   # sıcak başlangıç yakınsadı
    kararli = False
    if en_iyi is None and egarch_mi:
        res_k = _egarch_kararli(model, eps, list(temel))
        if res_k is not None:
            en_iyi, kararli = (res_k, False), True
    if en_iyi is None:
        return None
    res, sicak_mi = en_iyi
    return {"theta": np.array(res.x, dtype=float), "nll": float(res.fun), "sicak_kullanildi": bool(sicak_mi),
            "kararli_qml": kararli}


# ---------------------------------------------------------------------------
# Kayan pencere tahminleri
# ---------------------------------------------------------------------------
def _gauss_var_es(mu: np.ndarray, sigma: np.ndarray, a: float) -> tuple[np.ndarray, np.ndarray]:
    q = _N.inv_cdf(a)
    return -(mu + sigma * q), -(mu - sigma * _N.pdf(q) / a)


def _ampirik_es(pencereler: np.ndarray, a: float) -> np.ndarray:
    """Satır başına Acerbi-Tasche ampirik ES (cvar_historical'ın vektör karşılığı, kırpmasız)."""
    kayip = -np.sort(pencereler, axis=1)            # en büyük kayıp başta
    w = pencereler.shape[1]
    kutle = a * w
    k = int(math.floor(kutle))
    top = kayip[:, :k].sum(axis=1)
    if k < w:
        top = top + (kutle - k) * kayip[:, k]
    return top / kutle


def _t_var_es(mu: np.ndarray, sigma: np.ndarray, nu: np.ndarray, a: float) -> tuple[np.ndarray, np.ndarray]:
    """Birim varyanslı standart t(ν) yenilikle VaR/ES (pozitif kayıp). t_a = t_ν⁻¹(a), ölçek s = √((ν−2)/ν):
    q_z = s·t_a;  E[T | T ≤ t_a] = −((ν + t_a²)/(ν − 1))·f_ν(t_a)/a  →  ES = −(μ + σ·s·E[T | T ≤ t_a])."""
    nu = np.asarray(nu, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ta = stats.t.ppf(a, nu)
        s = np.sqrt((nu - 2.0) / nu)
        kuyruk = -((nu + ta * ta) / (nu - 1.0)) * stats.t.pdf(ta, nu) / a
    return -(mu + sigma * s * ta), -(mu + sigma * s * kuyruk)


# ---------------------------------------------------------------------------
# Tur-193 — koşullu EVT (GPD kuyruk; McNeil-Frey 2000)
# ---------------------------------------------------------------------------
def gpd_pwm(y: np.ndarray) -> tuple[float, float]:
    """GPD (ξ, β) olasılık-ağırlıklı moment tahmini (Hosking-Wallis 1987); MLE'nin başlangıç noktası.
    a0 = ort(y), a1 = ort((1 − p_i)·y_(i)), p_i = (i − 0,35)/k (artan sıra) → ξ = 2 − a0/(a0 − 2a1), β = 2a0a1/(a0 − 2a1)."""
    ys = np.sort(np.asarray(y, dtype=float))
    k = ys.size
    p = (np.arange(1, k + 1) - 0.35) / k
    a0 = float(ys.mean())
    a1 = float(np.mean((1.0 - p) * ys))
    d = a0 - 2.0 * a1
    if not (d > 0.0) or not (a0 > 0.0):
        return 0.0, max(a0, 1e-6)
    return 2.0 - a0 / d, 2.0 * a0 * a1 / d


def gpd_nll(p: np.ndarray, y: np.ndarray) -> float:
    """GPD negatif log-olabilirliği, p = (ξ, ln β): k·ln β + (1 + 1/ξ)·Σ ln(1 + ξy/β); ξ → 0'da üstel limit.
    Destek dışı (1 + ξy/β ≤ 0) ya da ξ kutu dışı → 1e10."""
    xi, lb = float(p[0]), float(p[1])
    if not (EVT_XI_SINIR[0] <= xi <= EVT_XI_SINIR[1]) or not (-30.0 < lb < 30.0):
        return 1e10
    b = math.exp(lb)
    if abs(xi) < 1e-9:
        return float(y.size * lb + np.sum(y) / b)
    t = xi * y / b
    if np.any(t <= -1.0):
        return 1e10
    return float(y.size * lb + (1.0 + 1.0 / xi) * np.sum(np.log1p(t)))


def gpd_uydur(y: np.ndarray) -> tuple[float, float] | None:
    """Aşımlara (y ≥ 0) GPD MLE: Nelder-Mead, PWM başlangıcından (simülede MLE'ye ±0,01 yakın); yakınsamazsa üstel
    (ξ = 0,1) başlangıçtan. (ξ, β) ya da None."""
    yy = np.asarray(y, dtype=float)
    if yy.size < EVT_EN_AZ_ASIM or not np.all(np.isfinite(yy)) or np.any(yy < 0.0) or not (yy.max() > 0.0):
        return None
    xi0, b0 = gpd_pwm(yy)
    xi0 = min(max(xi0, EVT_XI_SINIR[0] + 0.05), EVT_XI_SINIR[1] - 0.05)
    en_iyi = None
    for x0 in (np.array([xi0, math.log(max(b0, 1e-6))]), np.array([0.1, math.log(max(float(yy.mean()), 1e-6))])):
        if gpd_nll(x0, yy) >= 1e9:
            continue
        res = minimize(gpd_nll, x0, args=(yy,), method="Nelder-Mead",
                       options={"xatol": 1e-8, "fatol": 1e-11, "maxiter": 2000})
        if not res.success or not math.isfinite(float(res.fun)) or float(res.fun) >= 1e9:
            continue
        en_iyi = res
        break
    if en_iyi is None:
        return None
    return float(en_iyi.x[0]), math.exp(float(en_iyi.x[1]))


def evt_kuyruk(z: np.ndarray, oran: float = EVT_ORAN) -> dict | None:
    """Standartlaştırılmış artıkların SOL kuyruğu için koşullu EVT (McNeil-Frey 2000). Kayıp L = −z; k = ⌊oran·n⌋;
    eşik u = (k+1). en büyük kayıp; aşımlar y = L_(i) − u (i ≤ k) → GPD(ξ, β). α < k/n için
        q_L(α) = u + (β/ξ)·((n·α/k)^(−ξ) − 1)          (ξ → 0: u − β·ln(n·α/k))
        ES_L(α) = (q_L(α) + β − ξu) / (1 − ξ)
    Dönüş z ölçeğinde (FHS ile aynı işaret: negatif kuantil): {'q': {α: −q_L}, 'es': −ES_L(%2,5), 'u', 'xi', 'beta',
    'k', 'n'}; yetersiz gözlem / uydurma yok → None."""
    L = -np.asarray(z, dtype=float)
    L = L[np.isfinite(L)]
    n = L.size
    k = int(math.floor(oran * n))
    if k < EVT_EN_AZ_ASIM or any(a * n >= k for a in SEVIYELER):
        return None
    ls = np.sort(L)[::-1]
    u = float(ls[k])
    fit = gpd_uydur(ls[:k] - u)
    if fit is None:
        return None
    xi, beta = fit

    def ql(a: float) -> float:
        r = n * a / k
        return u - beta * math.log(r) if abs(xi) < 1e-9 else u + beta / xi * (r ** (-xi) - 1.0)
    q = {a: -ql(a) for a in SEVIYELER}
    es = -(ql(ES_SEVIYE) + beta - xi * u) / (1.0 - xi)
    return {"q": q, "es": es, "u": u, "xi": xi, "beta": beta, "k": k, "n": n}


def gpd_cek(u: np.ndarray, xi: np.ndarray, beta: np.ndarray, unif: np.ndarray) -> np.ndarray:
    """GPD ters dağılım: u + (β/ξ)·((1 − U)^(−ξ) − 1) (ξ → 0: u − β·ln(1 − U)); u/ξ/β sütun başına yayınlanır."""
    kucuk = np.abs(xi) < 1e-9
    xs = np.where(kucuk, 1.0, xi)
    genel = beta / xs * ((1.0 - unif) ** (-xs) - 1.0)
    ustel = -beta * np.log1p(-unif)
    return u + np.where(kucuk, ustel, genel)


# ---------------------------------------------------------------------------
# Tur-192 — gün içi gerçekleşen varyansla beslenen modeller (HAR-RV, Realized GARCH)
# ---------------------------------------------------------------------------
def har_ozellik(lx: np.ndarray) -> np.ndarray:
    """HAR tasarım matrisi F[t] = [1, lx_{t−1}, ort(lx_{t−5..t−1}), ort(lx_{t−22..t−1})] — YALNIZ t'den önceki
    gerçekleşmiş log-RV (nedensel). Eksik RV günü (NaN) son bilinen değerle taşınır (ileri doldurma geçmişe
    bakar); yeterli geçmişi olmayan satırlar NaN."""
    s = pd.Series(np.asarray(lx, dtype=float)).ffill()
    once = s.shift(1)
    sut = [np.ones(s.size)] + [once.rolling(k, min_periods=k).mean().to_numpy() for k in HAR_GECIKME]
    return np.column_stack(sut)


def rgarch_nll_grad(theta: np.ndarray, e: np.ndarray, lx: np.ndarray, lh0: float = 0.0) -> tuple[float, np.ndarray]:
    """Realized GARCH(1,1) log-doğrusal (Hansen, Huang, Shek 2012) — Gauss yarı-olabilirlik + ANALİTİK gradyan:
        e_t = √h_t·z_t,  ln h_t = ω + β ln h_{t−1} + γ ln x_{t−1}
        ln x_t = ξ + φ ln h_t + τ1 z_t + τ2 (z_t² − 1) + u_t,  u_t ~ N(0, σ_u²),  θ = (ω, β, γ, ξ, φ, τ1, τ2, ln σ_u)
        NLL = ½Σ(ln h + z²) + ½Σ_{x gözlenen}(2 ln σ_u + u²/σ_u²)   (sabitler hariç)
    ln h özyinelemesi DOĞRUSALDIR → `lfilter` (C) ile; ∂ln h_t/∂(ω,β,γ) de aynı katsayılı doğrusal özyineleme.
    Bu yüzden C çekirdeği GEREKMEDİ. Kalıcılık β + φγ ≥ 0,999 ya da sonlu olmayan yol → (1e10, 0)."""
    from scipy.signal import lfilter

    w, b, g, xi, fi, t1, t2, ls = (float(v) for v in theta)
    n = e.size
    ceza = (1e10, np.zeros(8))
    if b + fi * g >= RGARCH_KALICILIK_MAX or n < 3:
        return ceza
    lx_ff = pd.Series(lx).ffill().to_numpy()
    if not np.isfinite(lx_ff[0]):
        return ceza
    giris = w + g * lx_ff[:-1]
    kuyruk, _ = lfilter([1.0], [1.0, -b], giris, zi=np.array([b * lh0]))
    lh = np.concatenate(([lh0], kuyruk))
    if not np.all(np.isfinite(lh)) or np.any(np.abs(lh) > 50.0):
        return ceza
    z = e * np.exp(-0.5 * lh)
    gozlenen = np.isfinite(lx)
    u = np.where(gozlenen, lx - xi - fi * lh - t1 * z - t2 * (z * z - 1.0), 0.0)
    s2u = math.exp(2.0 * ls)
    m = int(gozlenen.sum())
    nll = 0.5 * float(np.sum(lh + z * z)) + 0.5 * (2.0 * ls * m + float(np.sum(u * u)) / s2u)
    if not math.isfinite(nll):
        return ceza
    us = np.where(gozlenen, u / s2u, 0.0)
    a = 0.5 * (1.0 - z * z) + us * (-fi + 0.5 * t1 * z + t2 * z * z)     # ∂NLL/∂ln h_t
    gw = lfilter([1.0], [1.0, -b], np.concatenate(([0.0], np.ones(n - 1))))
    gb = lfilter([1.0], [1.0, -b], np.concatenate(([0.0], lh[:-1])))
    gg = lfilter([1.0], [1.0, -b], np.concatenate(([0.0], lx_ff[:-1])))
    grad = np.array([a @ gw, a @ gb, a @ gg, -us.sum(), -(us @ lh), -(us @ z), -(us @ (z * z - 1.0)),
                     float(m - np.sum(np.where(gozlenen, u * u, 0.0)) / s2u)])
    if not np.all(np.isfinite(grad)):
        return ceza
    return nll, grad


def rgarch_suz(theta: np.ndarray, lx: np.ndarray, n: int, lh0: float = 0.0) -> np.ndarray | None:
    """ln h_t, t = 0..n−1 (sabit θ ile süzgeç; ln h_t yalnız ln x_{t−1}'e kadarını görür)."""
    from scipy.signal import lfilter

    w, b, g = float(theta[0]), float(theta[1]), float(theta[2])
    lx_ff = pd.Series(np.asarray(lx, dtype=float)[:n]).ffill().to_numpy()
    if n < 1 or not np.isfinite(lx_ff[0]):
        return None
    if n == 1:
        return np.array([lh0])
    kuyruk, _ = lfilter([1.0], [1.0, -b], w + g * lx_ff[:-1], zi=np.array([b * lh0]))
    lh = np.concatenate(([lh0], kuyruk))
    return lh if np.all(np.isfinite(lh)) and np.all(np.abs(lh) <= 50.0) else None


def rgarch_uydur(e: np.ndarray, lx: np.ndarray, sicak: np.ndarray | None = None) -> dict | None:
    """Realized GARCH MLE (L-BFGS-B, analitik gradyan); birim ölçekli e ve ln x. Sıcak başlangıç yakınsarsa tek."""
    ort_lx = float(np.nanmean(lx)) if np.isfinite(lx).any() else 0.0
    temel = [np.array([-0.41 * ort_lx, 0.55, 0.41, ort_lx, 1.0, -0.07, 0.07, math.log(0.4)]),
             np.array([-0.3 * ort_lx, 0.7, 0.3, ort_lx, 1.0, 0.0, 0.05, math.log(0.5)])]
    adaylar = ([np.asarray(sicak, dtype=float)] if sicak is not None else []) + temel
    en_iyi = None
    for i, x0 in enumerate(adaylar):
        try:
            res = minimize(rgarch_nll_grad, x0, args=(e, lx), jac=True, method="L-BFGS-B", bounds=RGARCH_SINIR,
                           options={"maxiter": 500, "ftol": 1e-12})
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if not res.success or not math.isfinite(float(res.fun)) or float(res.fun) >= 1e9:
            continue
        if en_iyi is None or res.fun < en_iyi[0].fun:
            en_iyi = (res, sicak is not None and i == 0)
        if sicak is not None and i == 0:
            break
    if en_iyi is None:
        return None
    res, sm = en_iyi
    th = np.array(res.x, dtype=float)
    return {"theta": th, "nll": float(res.fun), "sicak_kullanildi": bool(sm), "kalicilik": float(th[1] + th[4] * th[2])}


def olcek_cevir(model: str, theta: np.ndarray, var_eski: float, var_yeni: float) -> np.ndarray:
    """Birim ölçekte (pencere varyansı var0 = 1) uydurulmuş parametreyi BAŞKA bir pencerenin ölçeğine çevirir
    (Tur-192, BULGU-192-1). Ham ölçekte AYNI modeli tanımlar: r → c·r iken (c² = var_eski / var_yeni)
      garch/gjr(_t):  ω' = ω·c²                         (ν, eğimler aynı)
      egarch(_t):     ω' = ω + (1 − β)·ln c²            (ln σ² toplamsal kayar)
      rgarch:         ω' = ω + (1 − β − γ)·ln c² ;  ξ' = ξ + (1 − φ)·ln c²
      caviar_*:       b0' = b0·c                        (VaR doğrusal ölçeklenir)
    NEDEN: başarısız uydurmada motor ÖNCEKİ bloğun parametresiyle süzer; çevrilmeden kullanılan EGARCH ω'sı β ≈ 0,999'da
    uzun dönem düzeyini ω/(1−β) üzerinden e⁴–e²⁰ kat kaydırıyordu (TSLA EGARCH σ² ↔ GARCH σ² oranı 2·10⁹'a kadar)."""
    th = np.array(theta, dtype=float)
    if not (var_eski > 0.0 and var_yeni > 0.0):
        return th
    c2 = var_eski / var_yeni
    lc2 = math.log(c2)
    taban = model[:-2] if model.endswith("_t") else model
    if taban in ("garch", "gjr"):
        th[0] *= c2
    elif taban == "egarch":
        th[0] += (1.0 - th[3]) * lc2
    elif taban == "rgarch":
        th[0] += (1.0 - th[1] - th[2]) * lc2
        th[3] += (1.0 - th[4]) * lc2
    elif taban.startswith("caviar"):
        th[0] *= math.sqrt(c2)
    return th


def kuantil_yeniden_sirala(var: dict[float, np.ndarray]) -> int:
    """KUANTİL KESİŞMESİ onarımı (yerinde). Her α AYRI uydurulan kuantil modelinde (CAViaR) bir günde VaR %99 < VaR
    %97,5 çıkabilir (ölçüldü: SPY'de 753 günün 109–111'i, TSLA SAV 92, TLT SAV 55). Chernozhukov, Fernández-Val,
    Galichon (2010) YENİDEN SIRALAMASI: gün başına kuantiller sıralanır → küçük α'nın VaR'ı büyük α'nınkinden küçük
    olamaz ve kestirim gerçek kuantil fonksiyonuna (Lp normunda) yaklaşır. Yalnız tüm düzeyleri sonlu günlere
    dokunulur. Dönüş: kesişen (yeniden sıralanan) gün sayısı."""
    duzey = sorted(var)                                          # artan α → VaR azalan olmalı
    yigin = np.vstack([np.asarray(var[a], dtype=float) for a in duzey])
    tam = np.all(np.isfinite(yigin), axis=0)
    kesisme = tam & np.any(np.diff(yigin, axis=0) > 0.0, axis=0)
    yigin[:, tam] = -np.sort(-yigin[:, tam], axis=0)
    for j, a in enumerate(duzey):
        var[a] = yigin[j]
    return int(kesisme.sum())


def _caviar_baslangic(tip: str, r: np.ndarray, v0: float) -> list[np.ndarray]:
    """Durağan düzey v̄ = v0 olacak biçimde b0 kurulan sabit ızgara (deterministik)."""
    ea = float(np.mean(np.abs(r)))
    ep = float(np.mean(np.maximum(r, 0.0)))
    en = float(np.mean(np.maximum(-r, 0.0)))
    if tip == "sav":
        return [np.array([v0 * (1.0 - b1) - b2 * ea, b1, b2]) for b1, b2 in ((0.9, 0.1), (0.8, 0.2), (0.95, 0.05))]
    return [np.array([v0 * (1.0 - b1) - b2 * ep - b3 * en, b1, b2, b3])
            for b1, b2, b3 in ((0.9, 0.05, 0.15), (0.8, 0.1, 0.3), (0.95, 0.02, 0.08))]


def caviar_uydur(tip: str, r_birim: np.ndarray, alpha: float, v0: float,
                 sicak: np.ndarray | None = None) -> dict | None:
    """CAViaR'ı birim-ölçekli getiride pinball kaybıyla uydur (Nelder-Mead C'de). Sıcak başlangıç varsa o ve
    ızgaranın ilki, yoksa tüm ızgara denenir; en iyisinden BİR KEZ yeniden başlatılır (Nelder-Mead'in erken
    çöküşüne karşı yaygın uygulama). CAViaR ölçek-eşdeğişkendir: r → c·r ise v → c·v, b0 → c·b0, eğimler aynı.
    Dönüş {'theta', 'f', 'sicak_kullanildi'} ya da None."""
    r = np.ascontiguousarray(r_birim, dtype=float)
    izgara = _caviar_baslangic(tip, r, float(v0))
    adaylar = ([np.asarray(sicak, dtype=float)] + izgara[:1]) if sicak is not None else izgara
    en_iyi: tuple[np.ndarray, float, bool] | None = None
    for i, x0 in enumerate(adaylar):
        res = native.caviar_nm(tip, r, float(v0), float(alpha), x0)
        if res is None or not math.isfinite(res[1]) or res[1] >= native.CAVIAR_CEZA / 10:
            continue
        if en_iyi is None or res[1] < en_iyi[1]:
            en_iyi = (res[0], res[1], sicak is not None and i == 0)
    if en_iyi is None:
        return None
    tekrar = native.caviar_nm(tip, r, float(v0), float(alpha), en_iyi[0])
    if tekrar is not None and math.isfinite(tekrar[1]) and tekrar[1] <= en_iyi[1]:
        en_iyi = (tekrar[0], tekrar[1], en_iyi[2])
    return {"theta": np.array(en_iyi[0], dtype=float), "f": float(en_iyi[1]), "sicak_kullanildi": bool(en_iyi[2])}


def kayan_tahmin(r: np.ndarray, *, pencere: int = 500, yeniden: int = 21,
                 modeller: tuple[str, ...] = TUM_MODELLER, rv: np.ndarray | None = None) -> dict | None:
    """t ∈ [pencere, n) için bir-adım-ileri σ², VaR(α) ve ES(%97,5). Dönüş:
    {'t0', 'n_oos', 'modeller': {ad: {'sigma2', 'var': {α: dizi}, 'es', 'n_uydurma', 'n_basarisiz',
    'n_sicak'}}}. Pencereden kısa seri → None.
    `rv` (Tur-192): r ile AYNI uzunlukta günlük gerçekleşen varyans (x_t, t gününün kapanışında bilinir); verilirse
    HAR-RV ve Realized GARCH da koşar. Sonlu olmayan getiri günleri iki diziden birlikte atılır."""
    x_ham = np.asarray(r, dtype=float).reshape(-1)
    sonlu = np.isfinite(x_ham)
    x = x_ham[sonlu]
    rvx: np.ndarray | None = None
    if rv is not None:
        rv_ham = np.asarray(rv, dtype=float).reshape(-1)
        if rv_ham.size != x_ham.size:
            raise ValueError("rv, r ile aynı uzunlukta olmalı")
        rvx = np.where(rv_ham[sonlu] > 0.0, rv_ham[sonlu], np.nan)        # ≤ 0 / NaN = ölçülemedi
    w = int(pencere)
    rr = max(1, int(yeniden))
    n = x.size
    if w < 100 or n < w + 30:
        return None
    n_oos = n - w
    gor = np.lib.stride_tricks.sliding_window_view(x, w)[:n_oos]   # gor[i] = x[t-w:t], t = w+i
    cikti: dict[str, dict] = {}
    k_sim = min(Z2_SIM_K, n_oos)          # Tur-191: Z2 p_sim için son k_sim günün öngörü dağılımı saklanır
    i_sim = n_oos - k_sim

    if "hs" in modeller:
        d: dict = {"var": {}, "n_uydurma": 0, "n_basarisiz": 0, "n_sicak": 0}
        for a in SEVIYELER:
            d["var"][a] = -np.percentile(gor, a * 100.0, axis=1)
        d["es"] = _ampirik_es(gor, ES_SEVIYE)
        d["sigma2"] = gor.var(axis=1)
        d["sim"] = {"tip": "ampirik", "mu": np.zeros(k_sim), "sigma": np.ones(k_sim), "pencere": gor[i_sim:]}
        cikti["hs"] = d

    if "ewma" in modeller:
        s2 = np.empty(n)
        s2[0] = float(np.mean(x[:w] ** 2))
        for t in range(1, n):
            s2[t] = EWMA_LAMBDA * s2[t - 1] + (1.0 - EWMA_LAMBDA) * x[t - 1] * x[t - 1]
        sig = np.sqrt(s2[w:])
        sifir = np.zeros(n_oos)
        d = {"var": {a: _gauss_var_es(sifir, sig, a)[0] for a in SEVIYELER},
             "es": _gauss_var_es(sifir, sig, ES_SEVIYE)[1], "sigma2": s2[w:].copy(),
             "n_uydurma": 0, "n_basarisiz": 0, "n_sicak": 0,
             "sim": {"tip": "normal", "mu": sifir[i_sim:], "sigma": sig[i_sim:]}}
        cikti["ewma"] = d

    fhs_ist = "fhs" in modeller or "fhs_evt" in modeller
    parametrik = [m for m in ("garch", "gjr", "egarch") + T_MODELLER
                  if m in modeller or (m == "garch" and fhs_ist)]
    if parametrik:
        sig2 = {m: np.full(n_oos, np.nan) for m in parametrik}
        nu_d = {m: np.full(n_oos, np.nan) for m in parametrik if m.endswith("_t")}
        mu_d = np.full(n_oos, np.nan)
        kuyruk_g = _Kuyruk(n_oos, w, k_sim, i_sim, evt="fhs_evt" in modeller)
        sayac = {m: {"n_uydurma": 0, "n_basarisiz": 0, "n_sicak": 0} for m in parametrik}
        # (θ, o pencerenin var0'ı) — θ birim ölçektedir; başka pencerede kullanılmadan ÖNCE `olcek_cevir` (BULGU-192-1)
        onceki: dict[str, tuple[np.ndarray, float] | None] = {m: None for m in parametrik}
        for s in range(w, n, rr):
            e = min(s + rr, n)
            pen = x[s - w:s]
            mu = float(pen.mean())
            var0 = float(pen.var())
            if not (var0 > 0.0) or not math.isfinite(var0):
                continue
            olcek = math.sqrt(var0)
            eps_ext = (x[s - w:e] - mu) / olcek            # W + B
            mu_d[s - w:e - w] = mu
            for m in parametrik:
                sayac[m]["n_uydurma"] += 1
                kayit = onceki[m]
                son_theta = olcek_cevir(m, kayit[0], kayit[1], var0) if kayit is not None else None
                fit = hizli_uydur(m, eps_ext[:w], son_theta)
                if fit is None:
                    sayac[m]["n_basarisiz"] += 1
                    if son_theta is None:
                        continue
                    theta = son_theta                      # son başarılı parametre, BU pencerenin ölçeğinde
                else:
                    theta = fit["theta"]
                    sayac[m]["n_sicak"] += int(fit["sicak_kullanildi"])
                    onceki[m] = (theta, var0)
                taban = m[:-2] if m.endswith("_t") else m
                yol = native.garch_suz(taban, eps_ext, theta[:native._K[taban]], 1.0)
                if yol is None:
                    continue
                sig2[m][s - w:e - w] = yol[w:w + (e - s)] * var0
                if m in nu_d:
                    nu_d[m][s - w:e - w] = float(theta[-1])
                if m == "garch" and fhs_ist:
                    kuyruk_g.blok(eps_ext / np.sqrt(yol[:-1]), s, e)   # z_j, j ∈ [0, W+B); gün t: z[t-s .. t-s+W)
        for m in parametrik:
            if m not in modeller:
                continue
            sig = np.sqrt(sig2[m])
            if m in nu_d:
                ve = {a: _t_var_es(mu_d, sig, nu_d[m], a) for a in SEVIYELER}
                cikti[m] = {"var": {a: ve[a][0] for a in SEVIYELER}, "es": ve[ES_SEVIYE][1], "sigma2": sig2[m],
                            "nu": nu_d[m], **sayac[m],
                            "sim": {"tip": "t", "mu": mu_d[i_sim:], "sigma": sig[i_sim:], "nu": nu_d[m][i_sim:]}}
            else:
                cikti[m] = {"var": {a: _gauss_var_es(mu_d, sig, a)[0] for a in SEVIYELER},
                            "es": _gauss_var_es(mu_d, sig, ES_SEVIYE)[1], "sigma2": sig2[m], **sayac[m],
                            "sim": {"tip": "normal", "mu": mu_d[i_sim:], "sigma": sig[i_sim:]}}
        if fhs_ist:
            sig = np.sqrt(sig2["garch"])
            if "fhs" in modeller:
                cikti["fhs"] = {**kuyruk_g.fhs(mu_d, sig), "sigma2": sig2["garch"], **sayac["garch"]}
            if "fhs_evt" in modeller:
                cikti["fhs_evt"] = {**kuyruk_g.evt_cikti(mu_d, sig), "sigma2": sig2["garch"], **sayac["garch"]}

    # Tur-191: CAViaR — her α ayrı, birim ölçekte, ortalamasız getiri, GENİŞLEYEN pencere (seri başından t'ye kadar;
    # yine NEDENSEL). Neden (ölçüldü, 6 sembol × 753 gün, CAViaR-AS): 500 günlük kayan pencerede %1 kuantilini ~5
    # ihlal tanımlar → ihlal %1,81, Kupiec 2/6, DQ 0/6; genişleyen pencerede %1,51 · 3/6 · 2/6, %5'te %6,11 → %5,18 ve
    # Kupiec 3/6 → 6/6. GARCH ailesi kayan W'de kalır (Tur-129 tasarımı; ölçek dinamiği uzun pencerede bayatlar).
    for ad in CAVIAR_MODELLER:
        if ad not in modeller:
            continue
        tip = ad.split("_", 1)[1]
        var_c = {a: np.full(n_oos, np.nan) for a in SEVIYELER}
        say = {"n_uydurma": 0, "n_basarisiz": 0, "n_sicak": 0}
        onceki_c: dict[float, tuple[np.ndarray, float] | None] = {a: None for a in SEVIYELER}
        for s in range(w, n, rr):
            e = min(s + rr, n)
            sd = float(x[:s].std())
            if not (sd > 0.0) or not math.isfinite(sd):
                continue
            rb = x[:e] / sd
            for a in SEVIYELER:
                say["n_uydurma"] += 1
                v0 = float(-np.percentile(rb[:s], a * 100.0))
                kayit_c = onceki_c[a]
                son_c = olcek_cevir(ad, kayit_c[0], kayit_c[1], sd * sd) if kayit_c is not None else None
                fit_c = caviar_uydur(tip, rb[:s], a, v0, son_c)
                if fit_c is None:
                    say["n_basarisiz"] += 1
                    if son_c is None:
                        continue
                    theta_c = son_c
                else:
                    theta_c = fit_c["theta"]
                    say["n_sicak"] += int(fit_c["sicak_kullanildi"])
                    onceki_c[a] = (theta_c, sd * sd)
                yol_c = native.caviar_yol(tip, rb, theta_c, v0)
                if yol_c is None:
                    continue
                var_c[a][s - w:e - w] = yol_c[s:s + (e - s)] * sd       # yol indeksi = zaman (seri başından)
        n_kes = kuantil_yeniden_sirala(var_c)
        cikti[ad] = {"var": var_c, "es": None, "pencere": "genisleyen", "n_kesisme": n_kes, **say}

    if rvx is not None:
        cikti.update(_rv_modelleri(x, rvx, w, rr, n, n_oos, k_sim, i_sim, modeller))
    return {"t0": w, "n_oos": n_oos, "gercek": x[w:].copy(), "modeller": cikti}


def _fhs_bloku(zx: np.ndarray, w: int, gun: int) -> tuple[dict[float, np.ndarray], np.ndarray, np.ndarray]:
    """Standartlaştırılmış artık dizisi zx (W + gun) → blok günleri için FHS kuantilleri ve kuyruk ortalaması.
    Gün j'nin penceresi zx[j:j+W] (yalnız o günden ÖNCESİ). Penceresinde NaN olan gün NaN kalır."""
    zg = np.lib.stride_tricks.sliding_window_view(zx, w)[:gun]
    tam = np.all(np.isfinite(zg), axis=1)
    q = {a: np.full(gun, np.nan) for a in SEVIYELER}
    es = np.full(gun, np.nan)
    if tam.any():
        for a in SEVIYELER:
            q[a][tam] = np.percentile(zg[tam], a * 100.0, axis=1)
        es[tam] = -_ampirik_es(zg[tam], ES_SEVIYE)
    return q, es, zg


class _Kuyruk:
    """Tur-193: bir ölçek modelinin blok blok standartlaştırılmış artıklarından FHS (her gün kendi kayan penceresi) ve
    istenirse koşullu EVT (blok başında pencere artıklarına GPD, blok boyunca sabit) kuantillerini toplar. GARCH-FHS,
    HAR-RV ve Realized GARCH aynı kodu paylaşır (Tur-192'de üç ayrı kopyaydı)."""

    def __init__(self, n_oos: int, w: int, k_sim: int, i_sim: int, evt: bool):
        self.w, self.i_sim, self.evt = w, i_sim, evt
        self.q = {a: np.full(n_oos, np.nan) for a in SEVIYELER}
        self.es = np.full(n_oos, np.nan)
        self.zpen = np.full((k_sim, w), np.nan)
        self.eq = {a: np.full(n_oos, np.nan) for a in SEVIYELER}
        self.ees = np.full(n_oos, np.nan)
        self.xi = np.full(n_oos, np.nan)
        self.gpd = np.full((k_sim, 3), np.nan)              # simülasyon için gün başına (u, ξ, β)
        self.n_evt_basarisiz = 0

    def blok(self, zx: np.ndarray, s: int, e: int) -> None:
        """zx: W + B standartlaştırılmış artık (blok günleri için pencere [s−W, s) + blok)."""
        w = self.w
        i0, i1 = s - w, e - w
        q, es_z, zg = _fhs_bloku(zx, w, e - s)
        for a in SEVIYELER:
            self.q[a][i0:i1] = q[a]
        self.es[i0:i1] = es_z
        for j in range(e - s):
            if i0 + j >= self.i_sim:
                self.zpen[i0 + j - self.i_sim] = zg[j]
        if not self.evt:
            return
        k = evt_kuyruk(zx[:w])                              # yalnız pencere (s'den önce) → nedensel
        if k is None:
            self.n_evt_basarisiz += 1
            return
        for a in SEVIYELER:
            self.eq[a][i0:i1] = k["q"][a]
        self.ees[i0:i1] = k["es"]
        self.xi[i0:i1] = k["xi"]
        for j in range(e - s):
            if i0 + j >= self.i_sim:
                self.gpd[i0 + j - self.i_sim] = (k["u"], k["xi"], k["beta"])

    def fhs(self, mu: np.ndarray, sig: np.ndarray) -> dict:
        i = self.i_sim
        return {"var": {a: -(mu + sig * self.q[a]) for a in SEVIYELER}, "es": -(mu + sig * self.es),
                "sim": {"tip": "ampirik", "mu": mu[i:], "sigma": sig[i:], "pencere": self.zpen}}

    def evt_cikti(self, mu: np.ndarray, sig: np.ndarray) -> dict:
        i = self.i_sim
        return {"var": {a: -(mu + sig * self.eq[a]) for a in SEVIYELER}, "es": -(mu + sig * self.ees),
                "xi": self.xi, "n_evt_basarisiz": self.n_evt_basarisiz,
                "sim": {"tip": "evt", "mu": mu[i:], "sigma": sig[i:], "pencere": self.zpen,
                        "u": self.gpd[:, 0], "xi": self.gpd[:, 1], "beta": self.gpd[:, 2]}}


def _rv_modelleri(x: np.ndarray, rvx: np.ndarray, w: int, rr: int, n: int, n_oos: int, k_sim: int, i_sim: int,
                  modeller: tuple[str, ...]) -> dict[str, dict]:
    """Tur-192: HAR-RV ve Realized GARCH — gün içi RV ile beslenen ölçek, FHS kuyruk (GARCH-FHS ile AYNI kuyruk
    işlemi → kıyas yalnız 'gün içi bilgi oynaklık dinamiğini düzeltiyor mu?' sorusunu yanıtlar).
      har     ln x_t = F_t·b + e (Corsi 2009, `har_ozellik`), pencerede EKK; σ̂²_t = exp(F_t·b + ½s²) (log-normal
              ortalama düzeltmesi). F_t yalnız t−1'e kadarki RV'yi görür.
      rgarch  `rgarch_uydur` (MLE, birim ölçek: e/sd, x/sd²); ln h_t = ω + β ln h_{t−1} + γ ln x_{t−1}."""
    cikti: dict[str, dict] = {}
    lx_tum = np.log(rvx)
    lx_ileri = pd.Series(lx_tum).ffill().to_numpy()             # son ölçülen log-RV (geçmişe bakar)
    if "har" in modeller or "har_evt" in modeller:
        F = har_ozellik(lx_tum)
        sig2 = np.full(n_oos, np.nan)
        mu_d = np.full(n_oos, np.nan)
        kuyruk = _Kuyruk(n_oos, w, k_sim, i_sim, evt="har_evt" in modeller)
        say = {"n_uydurma": 0, "n_basarisiz": 0, "n_sicak": 0}
        for s in range(w, n, rr):
            e = min(s + rr, n)
            say["n_uydurma"] += 1
            Fp, yp = F[s - w:s], lx_tum[s - w:s]
            ok = np.all(np.isfinite(Fp), axis=1) & np.isfinite(yp)
            if ok.sum() < 50:
                say["n_basarisiz"] += 1
                continue
            b, *_ = np.linalg.lstsq(Fp[ok], yp[ok], rcond=None)
            s2e = float(np.var(yp[ok] - Fp[ok] @ b))
            s2_ext = np.exp(F[s - w:e] @ b + 0.5 * s2e)              # W + B gün (pencere içi uyum + blok tahmini)
            pen = x[s - w:s]
            mu = float(pen.mean())
            kuyruk.blok((x[s - w:e] - mu) / np.sqrt(s2_ext), s, e)
            sig2[s - w:e - w] = s2_ext[w:w + (e - s)]
            mu_d[s - w:e - w] = mu
        sig = np.sqrt(sig2)
        if "har" in modeller:
            cikti["har"] = {**kuyruk.fhs(mu_d, sig), "sigma2": sig2, **say}
        if "har_evt" in modeller:
            cikti["har_evt"] = {**kuyruk.evt_cikti(mu_d, sig), "sigma2": sig2, **say}
    if "rgarch" in modeller or "rgarch_evt" in modeller:
        sig2 = np.full(n_oos, np.nan)
        mu_d = np.full(n_oos, np.nan)
        kuyruk = _Kuyruk(n_oos, w, k_sim, i_sim, evt="rgarch_evt" in modeller)
        say = {"n_uydurma": 0, "n_basarisiz": 0, "n_sicak": 0}
        kayit_r: tuple[np.ndarray, float] | None = None              # (θ, var0) — BULGU-192-1
        kalicilik = []
        for s in range(w, n, rr):
            e = min(s + rr, n)
            say["n_uydurma"] += 1
            pen = x[s - w:s]
            mu = float(pen.mean())
            v0 = float(pen.var())
            if not (v0 > 0.0) or not math.isfinite(v0):
                say["n_basarisiz"] += 1
                continue
            eb = (x[s - w:e] - mu) / math.sqrt(v0)
            lxb = lx_tum[s - w:e] - math.log(v0)
            if not math.isfinite(float(lxb[0])):
                # Pencerenin İLK günü ölçülemediyse süzgecin başlangıcı yok → blok atılıyordu (25 günlük boşluk).
                # Pencereden önceki son ölçülen RV ile başlat (nedensel: yalnız geçmiş).
                lxb[0] = lx_ileri[s - w] - math.log(v0)
            onceki = olcek_cevir("rgarch", kayit_r[0], kayit_r[1], v0) if kayit_r is not None else None
            fit = rgarch_uydur(eb[:w], lxb[:w], onceki)
            if fit is None:
                say["n_basarisiz"] += 1
                if onceki is None:
                    continue
                theta = onceki
            else:
                theta = fit["theta"]
                say["n_sicak"] += int(fit["sicak_kullanildi"])
                kayit_r = (theta, v0)
                kalicilik.append(fit["kalicilik"])
            lh = rgarch_suz(theta, lxb, e - (s - w))
            if lh is None:
                continue
            kuyruk.blok(eb / np.exp(0.5 * lh), s, e)
            sig2[s - w:e - w] = np.exp(lh[w:w + (e - s)]) * v0
            mu_d[s - w:e - w] = mu
        sig = np.sqrt(sig2)
        if "rgarch" in modeller:
            cikti["rgarch"] = {**kuyruk.fhs(mu_d, sig), "sigma2": sig2, **say,
                               "kalicilik_ort": float(np.mean(kalicilik)) if kalicilik else None}
        if "rgarch_evt" in modeller:
            cikti["rgarch_evt"] = {**kuyruk.evt_cikti(mu_d, sig), "sigma2": sig2, **say}
    return cikti


# ---------------------------------------------------------------------------
# Testler
# ---------------------------------------------------------------------------
def _ikili_ihlal(ihlal: np.ndarray) -> np.ndarray | None:
    """Tur-161 (11Y-3): sonlu tüm ihlal elemanlarının kesinlikle {0, 1} olmasını zorunlu kılar."""
    try:
        arr = np.asarray(ihlal, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    arr = arr[np.isfinite(arr)]
    if arr.size == 0 or not np.all((arr == 0.0) | (arr == 1.0)):
        return None
    return arr.astype(int)


def kupiec_pof(ihlal: np.ndarray, p: float) -> dict | None:
    """Kupiec (1995) oran testi. ihlal: 0/1 dizisi. Dönüş {'n','x','oran','beklenen','lr','p_deger'}."""
    i = _ikili_ihlal(ihlal)
    if i is None or not (0.0 < p < 1.0):
        return None
    n = int(i.size)
    x = int(i.sum())
    ph = x / n
    ll0 = xlogy(n - x, 1.0 - p) + xlogy(x, p)
    ll1 = xlogy(n - x, 1.0 - ph) + xlogy(x, ph)
    raw_lr = float(-2.0 * (ll0 - ll1))
    if not math.isfinite(raw_lr):
        return None
    lr = max(0.0, raw_lr)
    return {"n": n, "x": x, "oran": ph, "beklenen": p * n, "lr": lr,
            "p_deger": float(stats.chi2.sf(lr, 1)),
            "yon": "dusuk_tahmin" if ph > p else ("yuksek_tahmin" if ph < p else "tam")}


def christoffersen(ihlal: np.ndarray, p: float) -> dict | None:
    """Christoffersen (1998) bağımsızlık + koşullu kapsama. Geçiş sayıları n_ij (I_{t−1}=i → I_t=j)."""
    i = _ikili_ihlal(ihlal)
    if i is None or i.size < 3:
        return None
    # Tur-201 (BULGU-201-10): geçiş yalnız GERÇEKTEN ardışık günlerden sayılır; ölçülemeyen gün (NaN) süzülünce iki yanı
    # komşu sanılıp sahte kümelenme üretiyordu. NaN yoksa bit-denk.
    ham = np.asarray(ihlal, dtype=float).reshape(-1)
    a, b = ham[:-1], ham[1:]
    cift = np.isfinite(a) & np.isfinite(b)
    a, b = a[cift], b[cift]
    if a.size == 0:
        return None
    n00 = int(np.sum((a == 0) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n11 = int(np.sum((a == 1) & (b == 1)))
    p0 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    p1 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = xlogy(n00 + n10, 1.0 - pi) + xlogy(n01 + n11, pi)
    ll1 = xlogy(n00, 1.0 - p0) + xlogy(n01, p0) + xlogy(n10, 1.0 - p1) + xlogy(n11, p1)
    raw_ind = float(-2.0 * (ll0 - ll1))
    if not math.isfinite(raw_ind):
        return None
    lr_ind = max(0.0, raw_ind)
    pof = kupiec_pof(i, p)
    if pof is None:
        return None      # Tur-130 (BULGU-130-12): p ∉ (0,1) iken LR_pof sessizce 0 sayılıp p_cc uyduruluyordu
    lr_cc = pof["lr"] + lr_ind
    return {"n00": n00, "n01": n01, "n10": n10, "n11": n11, "pi01": p0, "pi11": p1,
            "lr_ind": lr_ind, "p_ind": float(stats.chi2.sf(lr_ind, 1)),
            "lr_cc": lr_cc, "p_cc": float(stats.chi2.sf(lr_cc, 2))}


def basel_trafik(ihlal: np.ndarray, p: float = 0.01, n_son: int = 250) -> dict | None:
    """Son `n_son` gözlemin ihlal sayısı → bölge. Basel tanımı binom KÜMÜLATİF olasılığıdır."""
    if int(n_son) <= 0 or not (0.0 < p < 1.0):
        return None      # Tur-130 (BULGU-130-12): i[-0:] TÜM diziyi verir; p ∉ (0,1) binom.ppf ValueError
    i_all = _ikili_ihlal(ihlal)
    if i_all is None:
        return None
    i = i_all[-int(n_son):]
    n = int(i.size)
    if n == 0:
        return None
    x = int(i.sum())
    kum = float(stats.binom.cdf(x, n, p))
    bolge = "yesil" if kum < 0.95 else ("sari" if kum < 0.9999 else "kirmizi")
    sinir_sari = int(stats.binom.ppf(0.95, n, p))
    while stats.binom.cdf(sinir_sari, n, p) < 0.95:
        sinir_sari += 1
    sinir_kirmizi = int(stats.binom.ppf(0.9999, n, p))
    while stats.binom.cdf(sinir_kirmizi, n, p) < 0.9999:
        sinir_kirmizi += 1
    return {"n": n, "x": x, "kumulatif": kum, "bolge": bolge,
            "sari_esik": sinir_sari, "kirmizi_esik": sinir_kirmizi}


def acerbi_szekely_z2(getiri: np.ndarray, var: np.ndarray, es: np.ndarray, a: float = ES_SEVIYE,
                      n_son: int = 250) -> dict | None:
    """Z2 = Σ r_t·I_t / (T·α·ES_t) + 1, I_t = 1[r_t < −VaR_t]. VaR/ES pozitif kayıp büyüklüğü.

    Tur-130 (BULGU-130-4): Acerbi-Szekely (2014) eşikleri (−0,70 / −1,80) T = 250 günlük pencere içindir; H0
    altında std(Z2) ∝ 1/√T. Eskiden TÜM örneklem-dışı seriye (varsayılan ≈ 2.020 gün) uygulanıyordu: orada gerçek
    %5 eşiği −0,24 → −0,70 ≈ −5σ ve ES'i %35 eksik tahmin eden model %77 olasılıkla YEŞİL geçiyordu; T = 50'de ters
    yönde %18,6 yanlış alarm. Trafik ışığı artık Basel ile aynı SON `n_son` (250) gözlemde; daha kısa seride
    `bolge` None (eşik o T için kalibre değil). Tüm örneklemin değeri `z2_tum` olarak bilgi amaçlı (ışıksız)."""
    if not (0.0 < a < 1.0):
        return None                  # a = 0 → sıfıra bölme (z2 = NaN)
    if int(n_son) < 1:
        return None                  # Tur-131 (BULGU-131-B13): n_son = 0 → max(1, 0) = 1 günlük sahte z2 = 1,0
    r = np.asarray(getiri, dtype=float)
    v = np.asarray(var, dtype=float)
    s = np.asarray(es, dtype=float)
    ok = np.isfinite(r) & np.isfinite(v) & np.isfinite(s) & (s > 0)
    if ok.sum() < 30:
        return None
    r, v, s = r[ok], v[ok], s[ok]
    ii = r < -v
    z2_tum = float(np.sum(r * ii / s) / (r.size * a) + 1.0)
    w = int(n_son)
    rs, ss, iis = r[-w:], s[-w:], ii[-w:]
    z2 = float(np.sum(rs * iis / ss) / (rs.size * a) + 1.0)
    esik = Z2_ESIK.get(a)
    bolge = None
    # Tur-131 (BULGU-131-B13, Gemini 4. denetim): `>= 250` denetimi n_son = 2.000'de T = 250 eşiklerini 2.000 günlük
    # pencereye uyguluyordu — Tur-130'un kendi gerekçesiyle çelişki (std(Z2) ∝ 1/√T). Işık YALNIZ kalibre T'de.
    if esik is not None and rs.size == 250:
        bolge = "yesil" if z2 > esik[0] else ("sari" if z2 > esik[1] else "kirmizi")
    return {"z2": z2, "n": int(rs.size), "n_ihlal": int(iis.sum()), "bolge": bolge,
            "esik": list(esik) if esik else None, "z2_tum": z2_tum, "n_tum": int(r.size)}


def dq_testi(getiri: np.ndarray, var: np.ndarray, a: float, gecikme: int = DQ_GECIKME) -> dict | None:
    """Engle-Manganelli (2004) Dinamik Kuantil testi. Hit_t = 1[r_t < −VaR_t] − α; H0: Hit, geçmiş Hit'lerden ve
    VaR düzeyinden BAĞIMSIZ ve ortalaması 0. X = [1, Hit_{t−1..t−L}, VaR_t];
    DQ = Hit'·X(X'X)⁻¹X'·Hit / (α(1−α)) ~ χ²(rank X). Christoffersen yalnız ardışık ihlali sorar; DQ ihlalin VaR
    DÜZEYİYLE ilişkisini de sorar (ör. yüksek VaR günlerinde fazla ihlal = ölçek yanlış). Ters çevirme yerine
    en küçük kareler (izdüşüm) → ihlalsiz/sabit sütunda da tanımlı; serbestlik derecesi X'in RANKI."""
    if not (0.0 < a < 1.0) or int(gecikme) < 1:
        return None
    r = np.asarray(getiri, dtype=float).reshape(-1)
    v = np.asarray(var, dtype=float).reshape(-1)
    if r.size != v.size:
        return None
    L = int(gecikme)
    if r.size < L + 30:
        return None
    # Tur-201 (BULGU-201-10): gecikmeler HAM zaman ekseninde kurulur, eksik günlü satırlar SONRA atılır.
    hit = np.where(np.isfinite(r) & np.isfinite(v), (r < -v).astype(float) - a, np.nan)
    sut = [np.ones(r.size - L)] + [hit[L - 1 - j: r.size - 1 - j] for j in range(L)] + [v[L:]]
    X, y = np.column_stack(sut), hit[L:]
    tam = np.isfinite(y) & np.isfinite(X).all(axis=1)
    X, y = X[tam], y[tam]
    if y.size < 30:
        return None
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    uyan = X @ beta
    dq = float(uyan @ uyan) / (a * (1.0 - a))
    df = int(np.linalg.matrix_rank(X))
    if not math.isfinite(dq) or df < 1:
        return None
    return {"dq": dq, "df": df, "p_deger": float(stats.chi2.sf(dq, df)), "n": int(y.size)}


def fz0_kayip(getiri: np.ndarray, var: np.ndarray, es: np.ndarray, a: float = ES_SEVIYE) -> np.ndarray:
    """Fissler-Ziegel FZ0 kaybı (Patton, Ziegel, Chen 2019) — (VaR, ES) çiftini BİRLİKTE puanlar; beklenen kaybı
    yalnız doğru (VaR, ES) en aza indirir. Getiri kuantili v = −VaR, e = −ES (e < 0):
      L = −(1/(α·e))·1[y ≤ v]·(v − y) + v/e + ln(−e) − 1.
    ES ≤ 0 ya da sonlu olmayan gün → NaN ("ölçülemedi")."""
    y = np.asarray(getiri, dtype=float)
    v = -np.asarray(var, dtype=float)
    e = -np.asarray(es, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        kayip = -(1.0 / (a * e)) * (y <= v) * (v - y) + v / e + np.log(-e) - 1.0
    return np.where(np.isfinite(kayip) & (e < 0.0), kayip, np.nan)


def tick_kayip(getiri: np.ndarray, var: np.ndarray, a: float) -> np.ndarray:
    """Pinball (kuantil) kaybı ρ_α(y − q), q = −VaR: VaR'ın TUTARLI kaybı → CAViaR dahil tüm modeller kıyaslanır."""
    u = np.asarray(getiri, dtype=float) + np.asarray(var, dtype=float)
    with np.errstate(invalid="ignore"):
        kayip = u * (a - (u < 0.0))
    return np.where(np.isfinite(kayip), kayip, np.nan)


def _simule_getiri(sim: dict, m: int, rng: np.random.Generator) -> np.ndarray | None:
    """Modelin son K günlük öngörü dağılımından m × K getiri çekilişi (H0 = model doğru)."""
    mu = np.asarray(sim.get("mu"), dtype=float)
    sg = np.asarray(sim.get("sigma"), dtype=float)
    k = mu.size
    if k == 0 or sg.size != k or not (np.all(np.isfinite(mu)) and np.all(np.isfinite(sg))):
        return None
    tip = sim.get("tip")
    if tip == "normal":
        z = rng.standard_normal((m, k))
    elif tip == "t":
        nu = np.asarray(sim.get("nu"), dtype=float)
        if nu.size != k or not np.all(np.isfinite(nu) & (nu > 2.0)):
            return None
        z = rng.standard_t(nu, size=(m, k)) * np.sqrt((nu - 2.0) / nu)
    elif tip == "ampirik":
        pen = np.asarray(sim.get("pencere"), dtype=float)
        if pen.ndim != 2 or pen.shape[0] != k or not np.all(np.isfinite(pen)):
            return None
        idx = rng.integers(0, pen.shape[1], size=(m, k))
        z = pen[np.arange(k)[None, :], idx]
    elif tip == "evt":
        # Tur-193: yarı-parametrik (McNeil-Frey): gövde pencereden, eşiği aşan kayıp yerine u + GPD çekilişi.
        pen = np.asarray(sim.get("pencere"), dtype=float)
        par = [np.asarray(sim.get(a), dtype=float) for a in ("u", "xi", "beta")]
        if (pen.ndim != 2 or pen.shape[0] != k or not np.all(np.isfinite(pen))
                or any(v.size != k or not np.all(np.isfinite(v)) for v in par)):
            return None
        u, xi, beta = (v[None, :] for v in par)
        idx = rng.integers(0, pen.shape[1], size=(m, k))
        kayip = -pen[np.arange(k)[None, :], idx]
        cek = gpd_cek(u, xi, beta, rng.random((m, k)))
        z = -np.where(kayip > u, cek, kayip)
    else:
        return None
    return mu[None, :] + sg[None, :] * z


def z2_simule(getiri: np.ndarray, var: np.ndarray, es: np.ndarray, sim: dict, a: float = ES_SEVIYE,
              m: int = Z2_SIM_M, tohum: int = 191) -> dict | None:
    """Z2'nin p-değeri, modelin KENDİ öngörü dağılımından simülasyonla (Acerbi-Szekely 2014'ün önerdiği yol):
    son K gün için H0 altında m getiri yolu çekilir, her yolda Z2* hesaplanır, p = (1 + #{Z2* ≤ Z2}) / (m + 1).
    Sabit eşikler yalnız α=%2,5 · T=250 içindir; p_sim her α ve her modele kendi H0'ını sorar. Deterministik."""
    k = int(np.asarray(sim.get("mu")).size) if isinstance(sim, dict) else 0
    if k < 30 or not (0.0 < a < 1.0) or int(m) < 100:
        return None
    r = np.asarray(getiri, dtype=float)[-k:]
    v = np.asarray(var, dtype=float)[-k:]
    s = np.asarray(es, dtype=float)[-k:]
    if r.size != k or not (np.all(np.isfinite(r)) and np.all(np.isfinite(v)) and np.all(np.isfinite(s) & (s > 0))):
        return None
    x = _simule_getiri(sim, int(m), np.random.default_rng(tohum))
    if x is None:
        return None
    z2 = float(np.sum(r * (r < -v) / s) / (k * a) + 1.0)
    z2s = np.sum(x * (x < -v[None, :]) / s[None, :], axis=1) / (k * a) + 1.0
    p = (1.0 + float(np.sum(z2s <= z2))) / (int(m) + 1.0)
    return {"z2": z2, "p_sim": p, "k": k, "m": int(m), "z2_sim_ort": float(np.mean(z2s)),
            "z2_sim_q05": float(np.quantile(z2s, 0.05))}


# ---------------------------------------------------------------------------
# Oynaklık tahmini kaybı + Model Confidence Set
# ---------------------------------------------------------------------------
def kayiplar(gercek: np.ndarray, sigma2: np.ndarray) -> dict[str, np.ndarray]:
    """Patton (2011) QLIKE (ln σ̂² + r²/σ̂² — r²=0'a dayanıklı biçim) ve MSE (r² − σ̂²)²."""
    r2 = np.asarray(gercek, dtype=float) ** 2
    s2 = np.asarray(sigma2, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        q = np.log(s2) + r2 / s2
        m = (r2 - s2) ** 2
    # Tur-130 (BULGU-130-12): alt-normal σ̂² (1e-320) QLIKE'ı +inf yapıyordu ve np.nanmean inf'i süzmez → ortalama
    # +inf. Sonlu olmayan kayıp "ölçülemedi"dir (NaN), sonsuz bir ceza değil.
    q = np.where(np.isfinite(q), q, np.nan)
    m = np.where(np.isfinite(m), m, np.nan)
    return {"qlike": q, "mse": m}


def duragan_bootstrap(n: int, b: int, ort_blok: float, tohum: int = 129) -> np.ndarray:
    """Politis-Romano (1994) durağan bootstrap indeksleri (b × n). Her adımda 1/ort_blok olasılıkla
    yeni rastgele başlangıç, yoksa bir önceki indeks + 1 (dairesel). Vektörel: son blok başlangıcının
    konumu `maximum.accumulate` ile bulunur."""
    rng = np.random.default_rng(tohum)
    p = 1.0 / max(1.0, float(ort_blok))
    yeni = rng.random((b, n)) < p
    yeni[:, 0] = True
    bas = rng.integers(0, n, size=(b, n))
    t = np.broadcast_to(np.arange(n), (b, n))
    son = np.maximum.accumulate(np.where(yeni, t, 0), axis=1)
    bas_son = np.take_along_axis(bas, son, axis=1)
    return (bas_son + (t - son)) % n


def model_guven_kumesi(kayip: np.ndarray, adlar: list[str], *, alfa: float = 0.10, b: int = 1000,
                       ort_blok: float | None = None, tohum: int = 129) -> dict | None:
    """Hansen-Lunde-Nason (2011) MCS, T_max istatistiği. kayip: (T × m), satır = gün.
    Her adımda d̄_i· = L̄_i − ortalama(L̄_M); t_i = d̄_i·/√var̂*(d̄_i·); T_max = max t_i; bootstrap
    p = P*(T*_max > T_max); argmax t_i elenir.

    Tur-130 (BULGU-130-5) — HLN (2011) Tanım 2'ye uyum: (1) eleme `p ≥ alfa`da DURMAZ, tek model kalana dek sürer;
    elenen modelin MCS p'si o ana kadarki testlerin MAKSİMUMUDUR, son kalan model p = 1 alır; güven kümesi
    {i : p_i ≥ alfa}. Eskiden erken `break` yüzünden en iyi model p = 1 alamıyor ve p-değerleri alfa'ya bağlı
    değişiyordu (alfa 0,05 → 0,098 · 0,10 → 0,674). (2) Bootstrap varyansı 0 olan model eskiden TÜM elemeyi
    durdurup herkese p = 1 veriyordu (her gün +100 daha kötü model dahil); artık var = 0 → d > 0 ise t = +∞
    (kesin elenir), d < 0 ise −∞, d = 0 ise 0. (3) Tamamen ölçülemeyen (hiç sonlu değeri olmayan) model sütunu
    satır süzgecinden ÖNCE düşer (eskiden tek başarısız model kalan dördünün MCS'sini de None yapıyordu).
    Dönüş {'p': {ad: p}, 'kume': [ad], 'elenme_sirasi', 'dusen', 'ort_blok'}."""
    try:
        L = np.asarray(kayip, dtype=float)
    except (TypeError, ValueError):
        return None
    if (L.ndim != 2 or L.shape[1] != len(adlar) or L.shape[1] < 2
            or isinstance(b, bool) or isinstance(alfa, bool) or isinstance(tohum, bool)):
        return None
    try:
        bi = int(b)
        af = float(alfa)
    except (TypeError, ValueError, OverflowError):
        return None
    if bi < 1 or not (math.isfinite(af) and 0.0 < af < 1.0):
        return None                 # Tur-131 (BULGU-131-B13): b = 0 / sonsuz / bool / geçersiz alfa
    # Tur-131 (BULGU-131-B13): yalnız TAMAMEN NaN sütun düşüyordu — 500 günün 470'i NaN tek model ortak örneklemi
    # 30 güne indirip TÜM MCS'yi None yapıyordu. Sonlu payı %50'nin altındaki model de "ölçülemedi" sayılıp düşer.
    kolon = np.isfinite(L).mean(axis=0) >= 0.5
    dusen = [adlar[j] for j in range(L.shape[1]) if not kolon[j]]
    if kolon.sum() < 2:
        return None
    adlar = [adlar[j] for j in range(L.shape[1]) if kolon[j]]
    L = L[:, kolon]
    ok = np.all(np.isfinite(L), axis=1)
    L = L[ok]
    t_n, m = L.shape
    if t_n < 50:
        return None
    olcek = float(np.max(np.abs(L)))
    if olcek > 0.0:
        L = L / olcek
    try:
        blok = float(ort_blok) if ort_blok else max(1.0, round(t_n ** (1.0 / 3.0)))
        idx = duragan_bootstrap(t_n, bi, blok, tohum)
    except (TypeError, ValueError, OverflowError):
        return None
    lbar = L.mean(axis=0)
    lbar_b = np.stack([L[:, j][idx].mean(axis=1) for j in range(m)], axis=1)   # b × m
    kalan = list(range(m))
    p_mcs: dict[str, float] = {}
    p_onceki = 0.0
    sira = []
    while len(kalan) > 1:
        k = np.array(kalan)
        if float(np.ptp(L[:, k], axis=1).max()) == 0.0:
            break                   # kalan modellerin kayıpları BİREBİR aynı = AYIRT EDİLEMEZ → hepsi p = 1 (aşağıda)
        d = lbar[k] - lbar[k].mean()
        d_b = lbar_b[:, k] - lbar_b[:, k].mean(axis=1, keepdims=True)
        var = np.mean((d_b - d) ** 2, axis=0)
        pozitif = np.isfinite(var) & (var > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = np.where(pozitif, d / np.sqrt(np.where(pozitif, var, 1.0)),
                          np.where(d > 0, np.inf, np.where(d < 0, -np.inf, 0.0)))
            t_max = float(tt.max())
            if not np.isfinite(t_max):
                p = 0.0             # bootstrap'ta hiç oynamayan POZİTİF fark: kesin olarak daha kötü
            elif pozitif.any():
                t_b = np.max(np.where(pozitif, (d_b - d) / np.sqrt(np.where(pozitif, var, 1.0)), -np.inf), axis=1)
                p = float(np.mean(t_b > t_max))
            else:
                p = 1.0
        p_onceki = max(p_onceki, p)
        cik = int(k[int(np.argmax(tt))])
        p_mcs[adlar[cik]] = p_onceki
        sira.append(adlar[cik])
        kalan.remove(cik)
    for j in kalan:
        p_mcs[adlar[j]] = 1.0
    return {"p": p_mcs, "kume": [ad for ad in adlar if p_mcs[ad] >= alfa], "elenme_sirasi": sira,
            "dusen": dusen, "alfa": alfa, "b": b, "ort_blok": blok, "n": t_n}


# ---------------------------------------------------------------------------
# Tek çağrı: tahmin + testler + MCS
# ---------------------------------------------------------------------------
def geri_test(r: np.ndarray, *, pencere: int = 500, yeniden: int = 21, mcs_b: int = 1000,
              rv: np.ndarray | None = None) -> dict | None:
    tah = kayan_tahmin(r, pencere=pencere, yeniden=yeniden, rv=rv)
    if tah is None:
        return None
    g = tah["gercek"]
    sonuc: dict[str, dict] = {}
    kayip_q, kayip_m, mcs_adlar = [], [], []
    kayip_fz, fz_adlar, kayip_tk, tk_adlar = [], [], [], []

    def _ort(x: np.ndarray) -> float | None:
        # Gemini ikinci incelemesi (Tur-129): tümü-NaN sütunda nanmean uyarıyla NaN döner (JSON'da 500 riski) → None.
        return float(np.nanmean(x)) if np.isfinite(x).any() else None

    for ad, d in tah["modeller"].items():
        ok = np.isfinite(d["var"][0.01])
        satir: dict = {"n": int(ok.sum()), "n_uydurma": d["n_uydurma"], "n_basarisiz": d["n_basarisiz"],
                       "n_sicak": d["n_sicak"], "n_kesisme": d.get("n_kesisme")}
        for a in (0.01, 0.05):
            oka = np.isfinite(d["var"][a])
            ih = np.where(oka, (g < -d["var"][a]).astype(float), np.nan)      # Tur-201: zaman ekseni korunur
            satir[f"var_{int(round((1 - a) * 100))}"] = {
                "kupiec": kupiec_pof(ih, a), "christoffersen": christoffersen(ih, a),
                "dq": dq_testi(g, d["var"][a], a),                          # Tur-191
                "ort_var": float(np.mean(d["var"][a][oka])) if oka.any() else None}
        ih99 = (g[ok] < -d["var"][0.01][ok]).astype(int)
        satir["basel"] = basel_trafik(ih99, 0.01, 250)
        es = d.get("es")
        if es is not None:                                         # Tur-191: CAViaR ES üretmez → ES testleri yok
            oke = np.isfinite(d["var"][ES_SEVIYE]) & np.isfinite(es)
            satir["z2"] = acerbi_szekely_z2(g[oke], d["var"][ES_SEVIYE][oke], es[oke], ES_SEVIYE)
            if satir["z2"] is not None and d.get("sim") is not None:
                zs = z2_simule(g, d["var"][ES_SEVIYE], es, d["sim"], ES_SEVIYE)
                satir["z2"]["p_sim"] = zs["p_sim"] if zs else None
                satir["z2"]["sim_q05"] = zs["z2_sim_q05"] if zs else None
            satir["ort_es"] = float(np.mean(es[oke])) if oke.any() else None
            fz = fz0_kayip(g, d["var"][ES_SEVIYE], es, ES_SEVIYE)
            satir["fz0"] = _ort(fz)
            kayip_fz.append(fz)
            fz_adlar.append(ad)
        else:
            satir["z2"] = None
            satir["ort_es"] = None
            satir["fz0"] = None
        tk = tick_kayip(g, d["var"][0.01], 0.01)
        satir["tick"] = _ort(tk)
        kayip_tk.append(tk)
        tk_adlar.append(ad)
        if "nu" in d:
            nu = np.asarray(d["nu"], dtype=float)
            satir["nu_ort"] = _ort(nu)
            satir["nu_son"] = float(nu[np.isfinite(nu)][-1]) if np.isfinite(nu).any() else None
        if d.get("kalicilik_ort") is not None:
            satir["kalicilik_ort"] = d["kalicilik_ort"]                      # Tur-192: Realized GARCH β + φγ
        if "xi" in d:                                                       # Tur-193: GPD kuyruk indeksi
            satir["xi_ort"] = _ort(np.asarray(d["xi"], dtype=float))
            satir["n_evt_basarisiz"] = int(d.get("n_evt_basarisiz", 0))
        if ad in MCS_MODELLER and d.get("sigma2") is not None:
            k = kayiplar(g, d["sigma2"])
            satir["qlike"] = _ort(k["qlike"])
            satir["mse"] = _ort(k["mse"])
            kayip_q.append(k["qlike"])
            kayip_m.append(k["mse"])
            mcs_adlar.append(ad)
        sonuc[ad] = satir
    mcs = {}
    if len(mcs_adlar) >= 2:
        mcs["qlike"] = model_guven_kumesi(np.column_stack(kayip_q), mcs_adlar, b=mcs_b)
        mcs["mse"] = model_guven_kumesi(np.column_stack(kayip_m), mcs_adlar, b=mcs_b)
    if len(fz_adlar) >= 2:                                         # Tur-191: VaR+ES birlikte (α %2,5)
        mcs["fz0"] = model_guven_kumesi(np.column_stack(kayip_fz), fz_adlar, b=mcs_b)
    if len(tk_adlar) >= 2:                                         # Tur-191: VaR %99, CAViaR dahil
        mcs["tick"] = model_guven_kumesi(np.column_stack(kayip_tk), tk_adlar, b=mcs_b)
    return {"tahmin": tah, "modeller": sonuc, "mcs": mcs, "pencere": int(pencere), "yeniden": int(yeniden)}
