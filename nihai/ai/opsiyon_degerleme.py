"""
opsiyon_degerleme.py — OPSİYON MASASI matematiği (Tur-196). KARAR-DIŞI.

Panonun "Opsiyon Masası" sekmesinin hesap katmanı. Üç iş yapar:

1. FİYATLAMA (model karşılaştırması): temettü verimli Black-Scholes-Merton (kapalı form + Greekler),
   Cox-Ross-Rubinstein binom ağacı (Avrupa + AMERİKAN, temettülü), Bachelier (normal model),
   Merton (1976) sıçrama-difüzyon serisi ve Monte Carlo (antitetik, standart hatalı). Var olan
   `quant_math.bs_price`, `options_math.implied_vol`, `advanced_math` (Heston FFT, Crank-Nicolson,
   LSMC) burada YENİDEN YAZILMAZ; web katmanı onları doğrudan çağırır.
2. DEĞERLENDİRME ("değer mi?"): piyasa primini, ÇAĞIRANIN verdiği oynaklık TAHMİNLERİYLE hesaplanan
   adil değerlere karşı koyar; başabaş, gereken hareket, risk-nötr ve fiziksel kâr olasılığı, beklenen
   K/Z ve tahminler arası UZLAŞI hükmü (pahalı / ucuz / belirsiz). Hüküm bir AL/SAT önerisi DEĞİLDİR:
   "oynaklık tahminine göre pahalı" demek "satmak kâr ettirir" demek değildir — proje bunu ölçtü
   (EDGE_FINDINGS §28: varyans risk primi pozitif ama ZAMANLANAMIYOR; §30: yüzeyden yön sinyali yok).
3. STRATEJİ (çok bacaklı): call/put/hisse bacakları, farklı vadeler (takvim yayılımı dahil), ufukta
   ve bugün değer eğrileri, başabaşlar, en çok kâr/zarar (sınırsızlık dahil), olasılıklar, net Greekler,
   spot×vol ve spot×zaman senaryo matrisleri.

ANAYASA: `nihai/ai` paketinin geri kalanı gibi KARAR-DIŞI — hiçbir sinyale/eşiğe/execution'a bağlanmaz.
Saf fonksiyonlar: IO/ağ yok. Savunmacı sözleşme (`options_math` ile aynı): geçersiz/sonlu olmayan girdi
→ None, istisna yok.

Konvansiyonlar (`options_math` / `quant_math` ile AYNI):
  - `t` yıl (takvim günü/365), `r` sürekli bileşik faiz, `q` sürekli temettü verimi.
  - vega 1,0 vol birimi başına, theta YILLIK ∂V/∂t (uzun opsiyonda negatif). Web katmanı günlüğe /365,
    vol puanına /100 böler.
  - Bachelier'de `sigma_n` FİYAT birimindedir ($/√yıl), lognormal σ değil.

Kaynaklar: Merton (1973) temettülü BS; Cox, Ross & Rubinstein (1979); Bachelier (1900); Merton (1976)
"Option pricing when underlying stock returns are discontinuous"; Boyle (1977) Monte Carlo; Hull,
"Options, Futures and Other Derivatives" (Greek formülleri).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import ndtr

from nihai.ai.quant_math import _norm_cdf, _norm_pdf, bs_price

_SQRT2PI = math.sqrt(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Girdi yardımcıları
# ---------------------------------------------------------------------------
def _f(v: object) -> float | None:
    # Tur-200 (17Y-3): `True`/`False` float(…) ile 1,0/0,0 olup fiyat/adet/σ diye geçiyordu → bool sayı değildir.
    if isinstance(v, bool):
        return None
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None


def _pozitif_tamsayi(v: object) -> int | None:
    """Pozitif tamsayı (≥ 1) ya da None. bool, kesirli (2,7), sonlu olmayan ve < 1 değerler reddedilir."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if v >= 1 else None
    x = _f(v)
    if x is None or x < 1 or x != math.floor(x):
        return None
    return int(x)


def _tur(kind: str) -> str | None:
    k = (kind or "").strip().lower()
    if k in ("c", "call"):
        return "c"
    if k in ("p", "put"):
        return "p"
    return None


def _gecerli(s: float, k: float, t: float, r: float, q: float, sigma: float) -> bool:
    if not all(math.isfinite(v) for v in (s, k, t, r, q, sigma)):
        return False
    return s > 0 and k > 0 and t > 0 and sigma > 0 and abs(r) <= 1.0 and abs(q) <= 1.0


# ---------------------------------------------------------------------------
# 1) Black-Scholes-Merton (sürekli temettü verimi q)
# ---------------------------------------------------------------------------
def bsm_price(s: float, k: float, t: float, r: float, q: float, sigma: float, kind: str = "c") -> float | None:
    """Temettü verimli Avrupa opsiyonu: C = S·e^{−qT}·N(d1) − K·e^{−rT}·N(d2).

    Standart özdeşlik: BSM(S, q) = BS(S·e^{−qT}, q=0) — `quant_math.bs_price` TEK KAYNAK olarak kullanılır
    (ikinci bir d1/d2 yazmak ıraksama riskidir). q=0'da `bs_price` ile bit-denk."""
    sf, kf, tf, rf, qf, sg = (_f(x) for x in (s, k, t, r, q, sigma))
    kd = _tur(kind)
    if None in (sf, kf, tf, rf, qf, sg) or kd is None:
        return None
    assert sf is not None and kf is not None and tf is not None and rf is not None
    assert qf is not None and sg is not None
    if not _gecerli(sf, kf, tf, rf, qf, sg):
        return None
    v = bs_price(sf * math.exp(-qf * tf), kf, tf, rf, sg, kd)
    return None if v is None else float(v)


def bsm_greeks(s: float, k: float, t: float, r: float, q: float, sigma: float, kind: str = "c") -> dict | None:
    """BSM kapalı-form Greekler → {'delta','gamma','vega','theta','rho','psi'} (Hull, Bölüm 19).

    psi = ∂V/∂q (temettü riski). q=0'da `quant_math.bs_greeks` ile aynı (psi hariç). Birimler modül
    başındaki konvansiyon: vega 1,0 vol başına, theta yıllık ∂V/∂t."""
    sf, kf, tf, rf, qf, sg = (_f(x) for x in (s, k, t, r, q, sigma))
    kd = _tur(kind)
    if None in (sf, kf, tf, rf, qf, sg) or kd is None:
        return None
    assert sf is not None and kf is not None and tf is not None and rf is not None
    assert qf is not None and sg is not None
    if not _gecerli(sf, kf, tf, rf, qf, sg):
        return None
    try:
        sqt = math.sqrt(tf)
        d1 = (math.log(sf / kf) + (rf - qf + 0.5 * sg * sg) * tf) / (sg * sqt)
        d2 = d1 - sg * sqt
        dq, dr = math.exp(-qf * tf), math.exp(-rf * tf)
        n1 = _norm_pdf(d1)
        gamma = dq * n1 / (sf * sg * sqt)
        vega = sf * dq * n1 * sqt
        ortak = -sf * dq * n1 * sg / (2.0 * sqt)
        if kd == "c":
            delta = dq * _norm_cdf(d1)
            theta = ortak - rf * kf * dr * _norm_cdf(d2) + qf * sf * dq * _norm_cdf(d1)
            rho = kf * tf * dr * _norm_cdf(d2)
            psi = -tf * sf * dq * _norm_cdf(d1)
        else:
            delta = -dq * _norm_cdf(-d1)
            theta = ortak + rf * kf * dr * _norm_cdf(-d2) - qf * sf * dq * _norm_cdf(-d1)
            rho = -kf * tf * dr * _norm_cdf(-d2)
            psi = tf * sf * dq * _norm_cdf(-d1)
    except (OverflowError, ZeroDivisionError, ValueError):
        return None
    out = {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho, "psi": psi}
    return out if all(math.isfinite(v) for v in out.values()) else None


def bsm_vec(s: np.ndarray, k: float, t: float, r: float, q: float, sigma: float, kind: str) -> np.ndarray:
    """BSM fiyatı bir SPOT DİZİSİ üzerinde (strateji eğrileri ve olasılık integrali için). t ≤ 0 → içsel
    değer (vadesi gelmiş bacak). Geçersiz σ/K → NaN dizisi."""
    sa = np.asarray(s, dtype=float)
    is_call = _tur(kind) == "c"
    # Tur-200 (17Y-3): sonlu olmayan t/r/q ya da |r|,|q| > 1 eskiden doğrudan d1/d2'ye giriyor, `math.exp(-r·t)`
    # OverflowError ile (web'de HTTP 500) ya da sessiz NaN/inf eğrisiyle dönüyordu → ölçülemez = NaN dizisi.
    tf, rf, qf = _f(t), _f(r), _f(q)
    if tf is None or rf is None or qf is None or abs(rf) > 1.0 or abs(qf) > 1.0:
        return np.full(sa.shape, np.nan)
    if tf <= 0:
        return np.maximum(sa - k, 0.0) if is_call else np.maximum(k - sa, 0.0)
    if not (k > 0 and sigma > 0 and math.isfinite(sigma)):
        return np.full(sa.shape, np.nan)
    try:
        sqt = math.sqrt(tf)
        dq, dr = math.exp(-qf * tf), math.exp(-rf * tf)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            pos = sa > 0
            ss = np.where(pos, sa, 1.0)
            d1 = (np.log(ss / k) + (rf - qf + 0.5 * sigma * sigma) * tf) / (sigma * sqt)
            d2 = d1 - sigma * sqt
            fs = ss * dq
            fk = k * dr
            if is_call:
                v = fs * ndtr(d1) - fk * ndtr(d2)
                v = np.where(pos, v, 0.0)
            else:
                v = fk * ndtr(-d2) - fs * ndtr(-d1)
                v = np.where(pos, v, fk)
    except (OverflowError, ValueError, ZeroDivisionError):
        return np.full(sa.shape, np.nan)
    return np.asarray(v, dtype=float)


def bsm_implied_vol(price: float, s: float, k: float, t: float, r: float, q: float,
                    kind: str = "c") -> float | None:
    """Primden örtük vol (BSM). `options_math.implied_vol`un Brent çözücüsü etkin spot S·e^{−qT} ile —
    q=0'da bit-denk."""
    from nihai.ai.options_math import implied_vol

    sf, tf, qf = _f(s), _f(t), _f(q)
    if sf is None or tf is None or qf is None or sf <= 0 or tf <= 0 or abs(qf) > 1.0:
        return None
    try:
        return implied_vol(float(price), sf * math.exp(-qf * tf), float(k), tf, float(r), kind)
    except (TypeError, ValueError, OverflowError):
        return None


# ---------------------------------------------------------------------------
# 2) Cox-Ross-Rubinstein binom ağacı (Avrupa / Amerikan, temettülü)
# ---------------------------------------------------------------------------
def crr_binom(s: float, k: float, t: float, r: float, q: float, sigma: float, kind: str = "c",
              american: bool = False, steps: int = 400) -> float | None:
    """CRR (1979): u = e^{σ√Δt}, d = 1/u, risk-nötr p = (e^{(r−q)Δt} − d)/(u − d). Geriye tümevarım;
    `american=True` her düğümde erken kullanımı (max(devam, içsel)) uygular.

    Yakınsama SALINIMLIDIR (çift/tek adım farkı ~O(1/n)); web katmanı n ve n+1'in ortalamasını raporlar
    (standart salınım sönümlemesi). p ∉ (0,1) (çok kaba ağaç / aşırı faiz) → None: ağaç arbitrajlıdır."""
    sf, kf, tf, rf, qf, sg = (_f(x) for x in (s, k, t, r, q, sigma))
    kd = _tur(kind)
    if None in (sf, kf, tf, rf, qf, sg) or kd is None:
        return None
    assert sf is not None and kf is not None and tf is not None and rf is not None
    assert qf is not None and sg is not None
    if not _gecerli(sf, kf, tf, rf, qf, sg):
        return None
    # Tur-200 (17Y-3): `steps=True` int(…) ile 1 adımlık ağaç oluyordu → bool adım sayısı değildir.
    if isinstance(steps, bool):
        return None
    try:
        n = int(steps)
    except (TypeError, ValueError, OverflowError):
        return None
    if not 1 <= n <= 5000:
        return None
    # Tur-200 (17Y-3): büyük σ√T'de `math.exp` OverflowError atıyor (web'de HTTP 500), `u ** n` ise inf·0 = NaN
    # düğümleri üretip geriye tümevarımda sessizce yayılıyordu → taşma ölçülemez sayılır, NaN/inf düğüm → None.
    try:
        dt = tf / n
        u = math.exp(sg * math.sqrt(dt))
        d = 1.0 / u
        # Tur-199 (16Y-1): σ√Δt ≈ 1e-17 iken u == d == 1.0 olur ve p = 0/0 → ZeroDivisionError (web'de HTTP 500).
        # Dejenere ağaç ölçülemez sayılır.
        if not (math.isfinite(u) and math.isfinite(d) and u > d):
            return None
        p = (math.exp((rf - qf) * dt) - d) / (u - d)
        if not 0.0 < p < 1.0:
            return None
        disc = math.exp(-rf * dt)
        if not math.isfinite(disc):
            return None
        j = np.arange(n + 1, dtype=float)
        sign = 1.0 if kd == "c" else -1.0
        with np.errstate(over="ignore", invalid="ignore"):
            st = sf * u ** (n - j) * d ** j               # j aşağı hareket sayısı
            v = np.maximum(sign * (st - kf), 0.0)
            if not bool(np.all(np.isfinite(v))):
                return None
            for i in range(n - 1, -1, -1):
                v = disc * (p * v[:-1] + (1.0 - p) * v[1:])
                if american:
                    ji = np.arange(i + 1, dtype=float)
                    si = sf * u ** (i - ji) * d ** ji
                    v = np.maximum(v, sign * (si - kf))
            if not bool(np.all(np.isfinite(v))):
                return None
    except (OverflowError, ZeroDivisionError, ValueError):
        return None
    out = float(v[0])
    return out if math.isfinite(out) else None


def crr_yakinsama(s: float, k: float, t: float, r: float, q: float, sigma: float, kind: str = "c",
                  american: bool = False, adimlar: tuple[int, ...] = (5, 10, 20, 40, 80, 160, 320)) -> list[dict]:
    """Adım sayısına göre CRR fiyatı (yakınsama grafiği). Ölçülemeyen adım satırı `fiyat: None` taşır."""
    return [{"adim": int(n), "fiyat": crr_binom(s, k, t, r, q, sigma, kind, american, int(n))} for n in adimlar]


# ---------------------------------------------------------------------------
# 3) Bachelier (normal model)
# ---------------------------------------------------------------------------
def bachelier_price(s: float, k: float, t: float, r: float, q: float, sigma_n: float,
                    kind: str = "c") -> float | None:
    """Bachelier: forward F = S·e^{(r−q)T} aritmetik Brown hareketi, σ_N fiyat biriminde.
    C = e^{−rT}[(F−K)·N(d) + σ_N√T·n(d)], d = (F−K)/(σ_N√T); P = e^{−rT}[(K−F)·N(−d) + σ_N√T·n(d)].
    Negatif fiyata izin verir (faiz/emtia yayılımı modeli); hisse için KARŞILAŞTIRMA amaçlıdır."""
    sf, kf, tf, rf, qf, sn = (_f(x) for x in (s, k, t, r, q, sigma_n))
    kd = _tur(kind)
    if None in (sf, kf, tf, rf, qf, sn) or kd is None:
        return None
    assert sf is not None and kf is not None and tf is not None and rf is not None
    assert qf is not None and sn is not None
    if not (sf > 0 and kf > 0 and tf > 0 and sn > 0 and abs(rf) <= 1 and abs(qf) <= 1):
        return None
    # Tur-200 (17Y-3): uzun T'de `math.exp` OverflowError, altdan taşan σ_N√T ise ZeroDivisionError atıyordu (web'de
    # HTTP 500); inf forward'la inf/inf = NaN fiyat da sessizce sızabiliyordu → ölçülemez = None.
    try:
        fwd = sf * math.exp((rf - qf) * tf)
        sd = sn * math.sqrt(tf)
        disc = math.exp(-rf * tf)
        if not (math.isfinite(fwd) and math.isfinite(sd) and sd > 0 and math.isfinite(disc)):
            return None
        d = (fwd - kf) / sd
        if not math.isfinite(d):
            return None
        if kd == "c":
            v = disc * ((fwd - kf) * _norm_cdf(d) + sd * _norm_pdf(d))
        else:
            v = disc * ((kf - fwd) * _norm_cdf(-d) + sd * _norm_pdf(d))
    except (OverflowError, ZeroDivisionError, ValueError):
        return None
    return float(v) if math.isfinite(v) else None


# ---------------------------------------------------------------------------
# 4) Merton (1976) sıçrama-difüzyon
# ---------------------------------------------------------------------------
def merton_jump_price(s: float, k: float, t: float, r: float, q: float, sigma: float, lam: float,
                      mu_j: float, sigma_j: float, kind: str = "c", n_max: int = 120) -> float | None:
    """Merton (1976) kapalı seri: lognormal sıçramalar ln(1+J) ~ N(μ_J, σ_J²), yoğunluk λ (YILLIK).

    k̄ = e^{μ_J + σ_J²/2} − 1, λ' = λ(1 + k̄). n sıçrama koşullu BSM:
      σ_n² = σ² + n·σ_J²/T,  r_n = r − λk̄ + n·ln(1+k̄)/T
      V = Σ_n e^{−λ'T}(λ'T)^n/n! · BSM(S, K, T, r_n, q, σ_n)
    Poisson kuyruğu 1e-14'ün altına inince seri kesilir. λ = 0 → BSM ile bit-denk."""
    vals = [_f(x) for x in (s, k, t, r, q, sigma, lam, mu_j, sigma_j)]
    kd = _tur(kind)
    if any(v is None for v in vals) or kd is None:
        return None
    sf, kf, tf, rf, qf, sg, lm, mj, sj = (float(v) for v in vals)  # type: ignore[arg-type]
    if not _gecerli(sf, kf, tf, rf, qf, sg) or lm < 0 or sj < 0 or lm > 100:
        return None
    if lm == 0.0:
        return bsm_price(sf, kf, tf, rf, qf, sg, kd)
    try:
        kbar = math.exp(mj + 0.5 * sj * sj) - 1.0
        lp = lm * (1.0 + kbar)
        lt = lp * tf
        # Tur-199 (16Y-2): 1 + k̄ alttan taşıp 0 olursa ln(λ'T) ve ln(1+k̄) tanımsızdır.
        if not (math.isfinite(lt) and lt > 0.0 and 1.0 + kbar > 0.0):
            return None
        # Tur-199 (16Y-2): sabit n_max = 120, λ'T büyükken (ör. λ=100, T=2 → λ'T≈200) Poisson kütlesinin ÇOĞUNU
        # kesiyor ve seri sessizce eksik fiyat döndürüyordu. Üst sınır ortalama + 12σ + 20 terime uzar; maliyet tavanı
        # 5.000 terim (aşılırsa ölçülemez → None).
        ust = max(int(n_max), int(math.ceil(lt + 12.0 * math.sqrt(max(lt, 0.0)) + 20)))
        if ust > 5000:
            return None
        toplam, kalan = 0.0, 1.0
        logw = -lt
        for n in range(ust + 1):
            if n > 0:
                logw += math.log(lt) - math.log(n)
            w = math.exp(logw)
            sn = math.sqrt(sg * sg + n * sj * sj / tf)
            rn = rf - lm * kbar + n * math.log1p(kbar) / tf
            # r_n |r| ≤ 1 sınırını aşabilir (büyük n): BS(S·e^{−qT}) özdeşliğiyle doğrudan bs_price.
            v = bs_price(sf * math.exp(-qf * tf), kf, tf, rn, sn, kd)
            if v is None:
                return None
            toplam += w * float(v)
            kalan -= w
            if n > lt and kalan < 1e-14:
                break
    except (OverflowError, ValueError, ZeroDivisionError):
        return None
    # Tur-199 (16Y-2): seri yakınsamadan bittiyse (kesilen Poisson kütlesi) fiyat eksiktir → sessiz kesme yok.
    if kalan > 1e-6:
        return None
    return toplam if math.isfinite(toplam) else None


# ---------------------------------------------------------------------------
# 5) Monte Carlo (Avrupa, antitetik)
# ---------------------------------------------------------------------------
def mc_european(s: float, k: float, t: float, r: float, q: float, sigma: float, kind: str = "c",
                n_paths: int = 200_000, seed: int = 7) -> dict | None:
    """GBM vade-sonu örneklemesi (tek adım — Avrupa ödemesi yola bağlı DEĞİL), antitetik çiftler.
    Dönüş {'fiyat','std_hata','alt95','ust95','n'}; standart hata ÇİFT ortalamalarının std'sinden
    (antitetik çiftler bağımlıdır, tek tek saymak hatayı küçük gösterirdi)."""
    sf, kf, tf, rf, qf, sg = (_f(x) for x in (s, k, t, r, q, sigma))
    kd = _tur(kind)
    if None in (sf, kf, tf, rf, qf, sg) or kd is None:
        return None
    assert sf is not None and kf is not None and tf is not None and rf is not None
    assert qf is not None and sg is not None
    if not _gecerli(sf, kf, tf, rf, qf, sg):
        return None
    # Tur-200 (17Y-3): `n_paths=True`/`seed=True` int(…) ile 1'e dönüyordu; negatif tohum `default_rng`de ValueError
    # (web'de HTTP 500) atıyordu; inf tohum OverflowError'dı → hepsi ölçülemez = None.
    if isinstance(n_paths, bool) or isinstance(seed, bool):
        return None
    try:
        n = max(1000, min(int(n_paths), 2_000_000)) // 2
        seed_i = int(seed)
    except (TypeError, ValueError, OverflowError):
        return None
    if seed_i < 0:
        return None
    # Tur-200 (17Y-3): uzun T / büyük σ'da yol değerleri inf'e taşıyor, `cift.std` NaN üretip uyarıyla birlikte inf/NaN
    # fiyat ve güven aralığı dönüyordu → sonlu olmayan sonuç ölçülemez = None.
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            z = np.random.default_rng(seed_i).standard_normal(n)
            drift = (rf - qf - 0.5 * sg * sg) * tf
            vol = sg * math.sqrt(tf)
            s1 = sf * np.exp(drift + vol * z)
            s2 = sf * np.exp(drift - vol * z)
            sign = 1.0 if kd == "c" else -1.0
            disc = math.exp(-rf * tf)
            cift = 0.5 * disc * (np.maximum(sign * (s1 - kf), 0.0) + np.maximum(sign * (s2 - kf), 0.0))
            fiyat = float(cift.mean())
            se = float(cift.std(ddof=1) / math.sqrt(n))
    except (OverflowError, ValueError, ZeroDivisionError):
        return None
    alt95, ust95 = fiyat - 1.96 * se, fiyat + 1.96 * se
    if not all(math.isfinite(x) for x in (fiyat, se, alt95, ust95)):
        return None
    return {"fiyat": fiyat, "std_hata": se, "alt95": alt95, "ust95": ust95, "n": 2 * n}


# ---------------------------------------------------------------------------
# 6) Olasılık yardımcıları
# ---------------------------------------------------------------------------
def lognormal_ust_olasilik(s: float, x: float, t: float, mu: float, q: float, sigma: float) -> float | None:
    """P(S_T > x), ln S_T ~ N(ln S + (μ − q − σ²/2)T, σ²T). μ = r → risk-nötr; μ = beklenen getiri →
    fiziksel. x ≤ 0 → 1."""
    vals = [_f(v) for v in (s, x, t, mu, q, sigma)]
    if any(v is None for v in vals):
        return None
    sf, xf, tf, mf, qf, sg = (float(v) for v in vals)  # type: ignore[arg-type]
    if not (sf > 0 and tf > 0 and sg > 0):
        return None
    if xf <= 0:
        return 1.0
    # Tur-200 (17Y-3): altdan taşan σ√T paydası ZeroDivisionError, inf/inf ise NaN olasılık üretiyordu → None.
    try:
        denom = sg * math.sqrt(tf)
        if not (math.isfinite(denom) and denom > 0):
            return None
        d = (math.log(sf / xf) + (mf - qf - 0.5 * sg * sg) * tf) / denom
    except (OverflowError, ZeroDivisionError, ValueError):
        return None
    if not math.isfinite(d):
        return None
    return float(_norm_cdf(d))


def beklenen_hareket(s: float, t: float, sigma: float) -> float | None:
    """±1σ beklenen hareket ($): S·σ·√T (lognormal'in birinci mertebe yaklaşığı; piyasa konvansiyonu)."""
    sf, tf, sg = _f(s), _f(t), _f(sigma)
    if sf is None or tf is None or sg is None or sf <= 0 or tf <= 0 or sg <= 0:
        return None
    return sf * sg * math.sqrt(tf)


# ---------------------------------------------------------------------------
# 7) "DEĞER Mİ?" — prim ↔ tahmin edilen oynaklıkla adil değer
# ---------------------------------------------------------------------------
HUKUM_PAY = 2.0 / 3.0   # tahminlerin en az 2/3'ü aynı yönü söylemezse hüküm BELİRSİZ


def degerlendir(*, s: float, k: float, t: float, r: float, q: float, kind: str, yon: str,
                prim: float | None = None, bid: float | None = None, ask: float | None = None,
                tahminler: dict[str, float] | None = None, mu: float | None = None,
                tarihsel_getiri: np.ndarray | None = None, adet: int = 1, carpan: int = 100) -> dict | None:
    """Bir kontratın primini oynaklık TAHMİNLERİNE karşı değerlendirir.

    `yon` = 'al' (alıcı) | 'sat' (satıcı). Alıcı ASK'tan öder, satıcı BID'den alır (verilmişse); yoksa
    `prim` (orta fiyat). `tahminler` = {ad: yıllık σ}. Her tahmin için adil değer BSM(σ_i); KENAR alıcı
    için adil − ödenen, satıcı için alınan − adil (pozitif = o taraf lehine). Tolerans = max(yarım makas,
    primin %1'i, 0,01 $): bu bandın içindeki fark MAKUL sayılır (makasın kendisi kadar fark gürültüdür).

    Hüküm: tahminlerin ≥ 2/3'ü 'lehine' → LEHINE, ≥ 2/3'ü 'aleyhine' → ALEYHINE, aksi BELIRSIZ. Bu bir
    KENAR iddiası DEĞİLDİR (modül başı); çağıran katman proje kanıtını hükmün yanında gösterir.

    `tarihsel_getiri`: dayanağın ufka eşit uzunluktaki TARİHSEL log getirileri (örtüşen pencereler) —
    verilirse parametresiz (bootstrap) adil değer ve kâr olasılığı da hesaplanır."""
    sf, kf, tf, rf, qf = _f(s), _f(k), _f(t), _f(r), _f(q)
    kd = _tur(kind)
    y = (yon or "").strip().lower()
    if None in (sf, kf, tf, rf, qf) or kd is None or y not in ("al", "sat"):
        return None
    assert sf is not None and kf is not None and tf is not None and rf is not None and qf is not None
    if not (sf > 0 and kf > 0 and tf > 0 and abs(rf) <= 1 and abs(qf) <= 1):
        return None
    # Tur-200 (17Y-3): `adet`/`carpan` eskiden `max(1, int(adet)) * int(carpan)` ile sessizce düzeltiliyordu —
    # `True` 1 adet, 0 ya da negatif adet 1 adet, 2,7 adet 2 adet sayılıyordu. Yalnız pozitif tamsayı (≥ 1) geçer.
    adet_i, carpan_i = _pozitif_tamsayi(adet), _pozitif_tamsayi(carpan)
    if adet_i is None or carpan_i is None:
        return None
    pb, pa, pm = _f(bid), _f(ask), _f(prim)
    if pm is None and pb is not None and pa is not None and pa >= pb > 0:
        pm = 0.5 * (pb + pa)
    if pm is None or pm <= 0:
        return None
    # Tur-200 (17Y-3): çapraz kotasyonda (bid > ask) alıcı ASK'tan, satıcı BID'den "işlem" görüyordu → kendi
    # lehine bozuk bir fiyatla sahte kenar. Çapraz kotasyonda makas yoktur ve işlem fiyatı ortadır; bid/ask yalnız
    # `pa ≥ pb > 0` iken ya da tek taraf geçerliyken işlem fiyatı olarak kullanılır.
    capraz = pb is not None and pa is not None and pb > pa
    makas = (pa - pb) if (not capraz and pa is not None and pb is not None and pa >= pb > 0) else None
    if capraz:
        islem = pm
    else:
        islem = (pa if (y == "al" and pa is not None and pa > 0) else
                 pb if (y == "sat" and pb is not None and pb > 0) else pm)
    # Tur-204 (BULGU-204-4): alış kotasyonu 0 = alıcı yok; satıcı bu kontratı satamaz. Orta fiyattan "satıldı"
    # sayılıp LEHINE deniyordu. bid bilinmiyorsa (None) eski davranış.
    alicisiz = y == "sat" and pb is not None and pb <= 0
    tol = max(0.5 * makas if makas else 0.0, 0.01 * pm, 0.01)
    iv = bsm_implied_vol(pm, sf, kf, tf, rf, qf, kd)
    iv_islem = bsm_implied_vol(islem, sf, kf, tf, rf, qf, kd)
    icsel = max(sf - kf, 0.0) if kd == "c" else max(kf - sf, 0.0)
    be = kf + islem if kd == "c" else kf - islem
    mu_f = rf if mu is None or _f(mu) is None else float(mu)
    mult = adet_i * carpan_i
    sgn = 1.0 if y == "al" else -1.0

    satirlar: list[dict[str, Any]] = []
    for ad, sg in (tahminler or {}).items():
        sgf = _f(sg)
        if sgf is None or sgf <= 0:
            continue
        adil = bsm_price(sf, kf, tf, rf, qf, sgf, kd)
        if adil is None:
            continue
        kenar = sgn * (adil - islem)
        p_itm = lognormal_ust_olasilik(sf, kf, tf, mu_f, qf, sgf)
        p_be = lognormal_ust_olasilik(sf, be, tf, mu_f, qf, sgf)
        if kd == "p":
            p_itm = None if p_itm is None else 1.0 - p_itm
            p_be = None if p_be is None else 1.0 - p_be
        p_kar = p_be if y == "al" else (None if p_be is None else 1.0 - p_be)
        durum = "lehine" if kenar > tol else "aleyhine" if kenar < -tol else "makul"
        satirlar.append({"ad": ad, "sigma": sgf, "adil": adil, "kenar": kenar, "kenar_kontrat": kenar * mult,
                         "vol_farki": (None if iv is None else iv - sgf), "p_itm": p_itm, "p_kar": p_kar,
                         "durum": durum})

    if alicisiz:
        for x in satirlar:
            x.update(kenar=None, kenar_kontrat=None, p_kar=None, durum="olculemedi")
    n = len(satirlar)
    n_leh = sum(1 for x in satirlar if x["durum"] == "lehine")
    n_aleh = sum(1 for x in satirlar if x["durum"] == "aleyhine")
    if n == 0 or alicisiz:
        hukum = "OLCULEMEDI"
    elif n_leh >= math.ceil(HUKUM_PAY * n):
        hukum = "LEHINE"
    elif n_aleh >= math.ceil(HUKUM_PAY * n):
        hukum = "ALEYHINE"
    else:
        hukum = "BELIRSIZ"
    # Kısa etiket: alıcı için ALEYHINE = "pahalı", satıcı için LEHINE = "pahalı" (prim tahmine göre yüksek).
    if hukum in ("LEHINE", "ALEYHINE"):
        pahali = (hukum == "ALEYHINE") if y == "al" else (hukum == "LEHINE")
        etiket = "PAHALI" if pahali else "UCUZ"
    else:
        etiket = "MAKUL" if hukum == "BELIRSIZ" else "OLCULEMEDI"
    adiller = [x["adil"] for x in satirlar]

    # Risk-nötr (piyasanın kendi IV'si) olasılıklar — piyasanın FİYATLADIĞI olasılık.
    rn: dict[str, float | None] = {"p_itm": None, "p_kar": None}
    if iv is not None:
        u_itm = lognormal_ust_olasilik(sf, kf, tf, rf, qf, iv)
        u_be = lognormal_ust_olasilik(sf, be, tf, rf, qf, iv)
        if u_itm is not None and u_be is not None:
            if kd == "p":
                u_itm, u_be = 1.0 - u_itm, 1.0 - u_be
            rn = {"p_itm": u_itm, "p_kar": u_be if y == "al" else 1.0 - u_be}

    tarihsel = None
    tg = None if tarihsel_getiri is None else np.asarray(tarihsel_getiri, dtype=float)
    if tg is not None:
        tg = tg[np.isfinite(tg)]
    if tg is not None and tg.size >= 30:
        st = sf * np.exp(tg)
        odeme = np.maximum(st - kf, 0.0) if kd == "c" else np.maximum(kf - st, 0.0)
        adil_t = float(math.exp(-rf * tf) * odeme.mean())
        kar = (odeme - islem) if y == "al" else (islem - odeme)
        tarihsel = {"n": int(tg.size), "adil": adil_t, "kenar": None if alicisiz else sgn * (adil_t - islem),
                    "p_kar": float(np.mean(kar > 0)), "beklenen_kz_kontrat": float(np.mean(kar)) * mult,
                    "medyan_hareket": float(np.median(np.exp(tg) - 1.0)),
                    "not": "Örtüşen pencereler (bağımsız DEĞİL); ham tarihsel getiri (drift dahil, risk-nötr değil)."}

    return {
        "yon": y, "tur": kd, "prim_orta": pm, "islem_fiyati": islem, "bid": pb, "ask": pa, "makas": makas,
        "tolerans": tol, "iv": iv, "iv_islem": iv_islem, "icsel": icsel, "zaman_degeri": pm - icsel,
        "basabas": be, "gereken_hareket": be / sf - 1.0,
        "beklenen_hareket_iv": None if iv is None else beklenen_hareket(sf, tf, iv),
        "tahminler": satirlar, "n_lehine": n_leh, "n_aleyhine": n_aleh, "hukum": hukum, "etiket": etiket,
        "adil_aralik": (min(adiller), max(adiller)) if adiller else None,
        "adil_medyan": float(np.median(adiller)) if adiller else None,
        "alicisiz": alicisiz, "risk_notr": rn, "tarihsel": tarihsel, "mu": mu_f, "carpan": mult,
    }


# ---------------------------------------------------------------------------
# 8) ÇOK BACAKLI STRATEJİ
# ---------------------------------------------------------------------------
def _bacak_temizle(b: dict, sigma: float, gun: float) -> dict | None:
    tip = str(b.get("tip", "")).strip().lower()
    if tip in ("call",):
        tip = "c"
    if tip in ("put",):
        tip = "p"
    if tip in ("hisse", "stock"):
        tip = "s"
    if tip not in ("c", "p", "s"):
        return None
    yon = str(b.get("yon", "al")).strip().lower()
    if yon not in ("al", "sat"):
        return None
    adet = _f(b.get("adet", 1))
    if adet is None or adet <= 0 or adet > 1e6:
        return None
    out: dict[str, Any] = {"tip": tip, "isaret": 1.0 if yon == "al" else -1.0, "adet": adet, "yon": yon}
    if tip == "s":
        out.update(k=None, iv=None, gun=None, prim=_f(b.get("prim")))
        return out
    kk = _f(b.get("k"))
    if kk is None or kk <= 0:
        return None
    iv = _f(b.get("iv"))
    g = _f(b.get("gun"))
    out.update(k=kk, iv=iv if (iv is not None and iv > 0) else sigma,
               gun=g if (g is not None and g > 0) else gun, prim=_f(b.get("prim")))
    return out


def strateji_degerle(bacaklar: list[dict], *, s: float, r: float, q: float, sigma: float, gun: float,
                     carpan: int = 100, mu: float | None = None, sigma_fiziksel: float | None = None,
                     n_izgara: int = 241, yuzey: tuple[Any, Any, Any] | None = None) -> dict | None:
    """Çok bacaklı opsiyon/hisse pozisyonunu UFUKTA (en erken vade) değerler.

    Bacak: {'tip': c|p|s, 'yon': al|sat, 'adet', 'k', 'prim' (yoksa BSM model fiyatı), 'iv' (yoksa σ),
    'gun' (yoksa ortak vade)}. Opsiyon bacağı `carpan` (100) ile, hisse bacağı PAY adediyle çarpılır.
    Ufukta vadesi gelen bacak içsel değerle, sonraki vadeli bacak (takvim yayılımı) kalan süresiyle ve
    KENDİ IV'siyle BSM'den değerlenir — "ufuk değeri" bu yüzden bir modeldir, takvim yayılımında kesin değil.

    Çıktı: ızgara, ufuk ve bugün K/Z eğrileri, başabaşlar, en çok kâr/zarar (ızgara + uç eğimiyle
    SINIRSIZ tespiti), risk-nötr (σ) ve fiziksel (σ_fiziksel, μ) kâr olasılığı + beklenen K/Z, net Greekler,
    spot×vol (anlık) ve spot×zaman senaryo matrisleri.

    `yuzey=(şoklar, günler, vol_kaymaları)` (Tur-197, 3B strateji yüzeyi): aynı `deger` fonksiyonuyla İNCE senaryo küpü
    → `sonuc["yuzey"][dv][gün][şok]` (spot = S·(1 + şok)). Verilmezse çıktı değişmez (anahtar eklenmez)."""
    sf, rf, qf, sg, gf = _f(s), _f(r), _f(q), _f(sigma), _f(gun)
    if None in (sf, rf, qf, sg, gf):
        return None
    assert sf is not None and rf is not None and qf is not None and sg is not None and gf is not None
    if not (sf > 0 and sg > 0 and gf > 0 and abs(rf) <= 1 and abs(qf) <= 1) or not bacaklar or len(bacaklar) > 12:
        return None
    # Tur-200 (17Y-3): `carpan=True` 1 sayılıyor, 0/negatif/NaN çarpan K/Z'yi sıfırlıyor ya da işaretini çeviriyordu;
    # `n_izgara=True` ya da sayı olmayan değer `int(…)` ile HTTP 500/sessiz 1 noktaya düşüyordu.
    if isinstance(carpan, bool) or _f(carpan) is None or float(carpan) <= 0:
        return None
    if isinstance(n_izgara, bool):
        return None
    try:
        ni = int(n_izgara)
    except (TypeError, ValueError, OverflowError):
        return None
    temiz: list[dict] = []
    for b in bacaklar:
        tb = _bacak_temizle(b if isinstance(b, dict) else {}, sg, gf)
        if tb is None:
            return None
        temiz.append(tb)
    opsiyonlar = [b for b in temiz if b["tip"] != "s"]
    ufuk_gun = min((b["gun"] for b in opsiyonlar), default=gf)
    ufuk = ufuk_gun / 365.0

    # Giriş fiyatları (verilmeyen prim → BSM model fiyatı, işaretlenir)
    model_fiyati_kullanildi = []
    for i, b in enumerate(temiz):
        if b["tip"] == "s":
            b["giris"] = b["prim"] if (b["prim"] is not None and b["prim"] > 0) else sf
            b["mult"] = 1.0
        else:
            if b["prim"] is not None and b["prim"] >= 0:
                b["giris"] = b["prim"]
            else:
                v = bsm_price(sf, b["k"], b["gun"] / 365.0, rf, qf, b["iv"], b["tip"])
                if v is None:
                    return None
                b["giris"] = v
                model_fiyati_kullanildi.append(i)
            b["mult"] = float(carpan)

    def deger(spot: np.ndarray, gecen_gun: float, dv: float = 0.0) -> np.ndarray:
        """Tüm pozisyonun K/Z'si: spot dizisi, ŞU ANDAN itibaren geçen gün, vol kayması dv (puan değil ondalık)."""
        top = np.zeros_like(spot, dtype=float)
        for b in temiz:
            if b["tip"] == "s":
                # Tur-204 (BULGU-204-3): fiyat (μ − q) ile sürüklenirken temettü K/Z'ye yazılmıyordu → 100 hisselik
                # bacakta %5 temettüyle beklenen K/Z −99 $ (doğrusu +408 $). Temettünün ufuk değeri nakittir
                # (S₀·e^{rt}(1 − e^{−qt}); spottan bağımsız → S→∞ eğimi değişmez). q = 0'da fark yok.
                gy = gecen_gun / 365.0
                v = spot + sf * math.exp(rf * gy) * (1.0 - math.exp(-qf * gy))
            else:
                kalan = max(b["gun"] - gecen_gun, 0.0) / 365.0
                v = bsm_vec(spot, b["k"], kalan, rf, qf, max(b["iv"] + dv, 1e-4), b["tip"])
            top = top + b["isaret"] * b["adet"] * b["mult"] * (v - b["giris"])
        return top

    # Izgara: spot'un ±4,5σ√ufuk bandı (en az ±%10) ve tüm strike'ların ±%10'u; strike'lar ızgaraya eklenir (ödemenin
    # kırılma noktaları). En çok kâr/zarar ızgaraya bağlı DEĞİLDİR: S→0 ucu ve S→∞ eğimi ayrıca ölçülür (aşağıda).
    ks = [b["k"] for b in opsiyonlar]
    # Tur-200 (17Y-3): büyük σ·√ufuk'ta `math.exp(yay)` OverflowError (web'de HTTP 500) ya da inf üst sınır →
    # `linspace` NaN ızgarası üretiyordu. Ölçülemez ızgara = None.
    try:
        yay = max(4.5 * sg * math.sqrt(max(ufuk, 1.0 / 365.0)), 0.10)
        lo = max(1e-6, min([sf * math.exp(-yay)] + [0.9 * k for k in ks]))
        hi = max([sf * math.exp(yay)] + [1.1 * k for k in ks])
    except (OverflowError, ValueError):
        return None
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        return None
    izgara = np.unique(np.r_[np.linspace(lo, hi, max(41, min(ni, 2001))), np.asarray(ks, float), sf])
    kz_ufuk = deger(izgara, ufuk_gun)
    kz_bugun = deger(izgara, 0.0)
    kz_yari = deger(izgara, 0.5 * ufuk_gun)

    # Başabaşlar: ufuk K/Z eğrisinin işaret değişimleri (doğrusal enterpolasyon).
    basabas = []
    for i in range(izgara.size - 1):
        a, b_ = kz_ufuk[i], kz_ufuk[i + 1]
        if np.isfinite(a) and np.isfinite(b_) and a * b_ < 0:
            basabas.append(float(izgara[i] - a * (izgara[i + 1] - izgara[i]) / (b_ - a)))
        elif a == 0 and i > 0 and kz_ufuk[i - 1] * b_ < 0:
            basabas.append(float(izgara[i]))

    # En çok kâr/zarar: ızgara + S→0 ucu + sağ uç eğimi (S→∞).
    s_sifir = deger(np.array([1e-9 * sf]), ufuk_gun)[0]
    uzak = np.array([hi * 4.0, hi * 8.0])
    kz_uzak = deger(uzak, ufuk_gun)
    egim = (kz_uzak[1] - kz_uzak[0]) / (uzak[1] - uzak[0])
    tum = np.r_[kz_ufuk, s_sifir]
    sinirsiz_kar = bool(egim > 1e-6)
    sinirsiz_zarar = bool(egim < -1e-6)
    # Tur-200 (17Y-3): `np.nanmax` tümü-NaN dizide RuntimeWarning ile NaN, inf içeren dizide inf döndürüyordu (JSON'da
    # geçersiz). Yalnız sonlu değerlerden; hiç sonlu değer yoksa ölçülemez = None.
    tum_uzak = np.r_[tum, kz_uzak]
    sonlu_tum = tum_uzak[np.isfinite(tum_uzak)]
    en_cok_kar = None if (sinirsiz_kar or sonlu_tum.size == 0) else float(sonlu_tum.max())
    en_cok_zarar = None if (sinirsiz_zarar or sonlu_tum.size == 0) else float(sonlu_tum.min())

    # Olasılık: ln S_h ~ N(ln S + (μ − q − σ²/2)h, σ²h) üzerinde 2001 noktalı Gauss-ızgara integrali.
    def olasilik(mu_: float, sig_: float) -> dict:
        # Tur-200 (17Y-3): büyük σ/μ'de `np.exp` taşması uyarı + inf spot üretiyordu; hiçbir nokta sonlu K/Z
        # vermezse olasılık 0 ve beklenen K/Z 0 diye UYDURULUYORDU → ölçülemez = None.
        with np.errstate(over="ignore", invalid="ignore"):
            z = np.linspace(-7.0, 7.0, 2001)
            w = np.exp(-0.5 * z * z)
            w = w / w.sum()
            sh = sf * np.exp((mu_ - qf - 0.5 * sig_ * sig_) * ufuk + sig_ * math.sqrt(ufuk) * z)
            kz = deger(sh, ufuk_gun)
            ok = np.isfinite(kz)
            if not np.any(ok):
                return {"p_kar": None, "beklenen_kz": None, "sigma": sig_, "mu": mu_}
            return {"p_kar": float(np.sum(w[ok] * (kz[ok] > 0))), "beklenen_kz": float(np.sum(w[ok] * kz[ok])),
                    "sigma": sig_, "mu": mu_}

    sig_rn = float(np.median([b["iv"] for b in opsiyonlar])) if opsiyonlar else sg
    rn = olasilik(rf, sig_rn)
    fiz = None
    sfz = _f(sigma_fiziksel)
    if sfz is not None and sfz > 0:
        fiz = olasilik(rf if mu is None or _f(mu) is None else float(mu), sfz)

    # Net Greekler (bugün): opsiyon başına BSM Greekleri × işaret × adet × çarpan; hisse delta = pay adedi.
    net = {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}
    for b in temiz:
        if b["tip"] == "s":
            net["delta"] += b["isaret"] * b["adet"]
            continue
        g = bsm_greeks(sf, b["k"], b["gun"] / 365.0, rf, qf, b["iv"], b["tip"])
        if g is None:
            continue
        for key in net:
            net[key] += b["isaret"] * b["adet"] * b["mult"] * g[key]
    net_gunluk = {"delta": net["delta"], "gamma": net["gamma"], "vega_1puan": net["vega"] / 100.0,
                  "theta_gun": net["theta"] / 365.0, "rho_1puan": net["rho"] / 100.0,
                  "delta_dolar": net["delta"] * sf}

    # Senaryo matrisleri
    soklar = [-0.20, -0.15, -0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10, 0.15, 0.20]
    vol_kaymalari = [-0.10, -0.05, 0.0, 0.05, 0.10]
    gunler = sorted({0.0, round(0.25 * ufuk_gun, 2), round(0.5 * ufuk_gun, 2), round(0.75 * ufuk_gun, 2), ufuk_gun})
    sp = sf * (1.0 + np.asarray(soklar))
    spot_vol = [[float(x) for x in deger(sp, 0.0, dv)] for dv in vol_kaymalari]
    spot_zaman = [[float(x) for x in deger(sp, g)] for g in gunler]

    net_prim = float(sum(-b["isaret"] * b["adet"] * b["mult"] * b["giris"] for b in temiz))
    kup = None
    if yuzey is not None:
        sok_y, gun_y, dv_y = (np.asarray(v, dtype=float).ravel() for v in yuzey)
        if not (sok_y.size and gun_y.size and dv_y.size) or not np.all(np.isfinite(np.r_[sok_y, gun_y, dv_y])):
            return None
        if sok_y.size * gun_y.size * dv_y.size > 200_000 or np.any(sok_y <= -1.0) or np.any(gun_y < 0):
            return None
        sp_y = sf * (1.0 + sok_y)
        kup = [[deger(sp_y, float(g), float(dv)) for g in gun_y] for dv in dv_y]
    out = {
        "ufuk_gun": ufuk_gun, "izgara": izgara, "kz_ufuk": kz_ufuk, "kz_bugun": kz_bugun, "kz_yari": kz_yari,
        "basabas": basabas, "en_cok_kar": en_cok_kar, "en_cok_zarar": en_cok_zarar,
        "sinirsiz_kar": sinirsiz_kar, "sinirsiz_zarar": sinirsiz_zarar,
        "net_prim": net_prim, "borc_alacak": "alacak" if net_prim > 0 else "borc" if net_prim < 0 else "sifir",
        "risk_notr": rn, "fiziksel": fiz, "greekler": net_gunluk,
        "bacaklar": [{k_: v for k_, v in b.items() if k_ not in ("mult",)} for b in temiz],
        "model_fiyati_kullanildi": model_fiyati_kullanildi,
        "senaryo": {"soklar": soklar, "vol_kaymalari": vol_kaymalari, "gunler": gunler,
                    "spot_vol": spot_vol, "spot_zaman": spot_zaman},
    }
    if kup is not None:
        out["yuzey"] = kup
    return out
