"""api_opsiyon.py — OPSİYON MASASI sekmesinin uçları (Tur-196). KARAR-DIŞI, SALT-OKUNUR.

Tek kontratı birden çok modelle fiyatlar, piyasa primini oynaklık TAHMİNLERİNE karşı değerlendirir ("değer
mi?"), gerçek zinciri satır satır tarar ve çok bacaklı stratejiyi (ödeme, olasılık, Greek, senaryo) değerler.
Hesap `nihai/ai/opsiyon_degerleme.py` + var olan `quant_math` / `options_math` / `advanced_math`
fonksiyonlarıdır; bu modül yalnız girdiyi doğrular, veriyi toplar ve grafiğe hazır JSON üretir.

ANAYASA: hiçbir uç sinyal/eşik/execution'a bağlanmaz; `option_strategy.select_option_contract`
ÇAĞRILMAZ (o IV geçmişine satır yazar). Bu modül karar, defter ve IV geçmişi dosyalarına YAZMAZ; yalnız çağırdığı
veri katmanı kendi önbelleklerini (bar, şirket olayı takvimi) doldurabilir. Uçlar FAIL-SOFT: veri yoksa
`{"ok": false, "reason": ...}`. Her "değer mi" yanıtı proje kanıtını (`KANIT`) taşır: oynaklık tahminine
göre "pahalı" bir prim, onu satmanın kâr ettireceği anlamına GELMEZ (EDGE_FINDINGS §28/§30).

Uçlar:
  GET  /api/opsiyon/fiyatla      — 9 model (BSM, CRR Avrupa/Amerikan, CN, LSMC, Heston, Merton, Bachelier,
                                   Monte Carlo) + Greekler + sınırlar + CRR yakınsaması
  GET  /api/opsiyon/tahmin       — sembolün 6 oynaklık tahmini + yıllık Merton sıçrama uyumu (prim gerekmez)
  GET  /api/opsiyon/degerlendir  — prim ↔ 6 oynaklık tahmini: adil değer, kenar, başabaş, olasılıklar, hüküm
  GET  /api/opsiyon/zincir       — sembol+vade zinciri: satır başına IV, adil değer, kenar, olasılık, likidite
  POST /api/opsiyon/strateji     — çok bacaklı pozisyon: ödeme eğrileri, başabaş, olasılık, Greek, senaryo
"""
from __future__ import annotations

import math
import re
import threading
import time
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, Field, FiniteFloat

from nihai.ai import opsiyon_degerleme as od
from nihai.web import api_quant as aq
from nihai.web.api_quant import _arr, _f, _fail, _guard

router = APIRouter()

TAKVIM = 365.0
ISLEM_YILI = 252
TAHMIN_ONBELLEK_SN = 300.0
VARSAYILAN_EN_AZ_GUN = 7      # zincir ucunun vade verilmediğinde seçtiği en kısa vade
Q_GUVENILIR_GUN = 14          # parite q'su bu günden kısa vadede temettü olarak yorumlanmaz
Q_GUVENILIR_TAVAN = 0.10      # |q| > %10 = gürültü/kirli kotasyon işareti
DERIN_ITM = 0.03              # zincir tablosunda IV'si soluk basılan içerilik eşiği
YUZEY_EN_AZ_NOKTA = 8         # SVI 5 parametre: daha az OTM noktada uyum noktaları ezberler (serbestlik ≤ 2)
YUZEY_IZGARA = 121            # gülümseme grafiğindeki SVI eğrisi + Durrleman taraması (veri aralığında)
YUZEY_AYKIRI_KAT = 2.0        # aykırı = |orta − yüzey| > max(1, KAT × zincirin tipik sapması) tolerans birimi
_onbellek: dict[tuple[str, int], tuple[float, dict]] = {}
_onbellek_kilit = threading.Lock()
# Tur-199 (16Y-3): (sembol, ufuk) anahtarı istemciden gelir → tavansız sözlük her yeni ufukla büyüyordu.
_ONBELLEK_TAVAN = 64
# Tur-199 (16Y-3): sembol veri katmanında önbellek dosya adına girer → yalnız borsa sembolü karakterleri.
_SEMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9._-]{0,11}$")


def _sembol_gecerli(sym: str) -> bool:
    return bool(_SEMBOL_RE.fullmatch(sym)) and ".." not in sym


def _onbellege_yaz(anahtar: tuple[str, int], out: dict) -> None:
    """Süresi dolanları temizleyip yazar; tavan hâlâ doluysa EN ESKİ kayıtları atar. Çağıran kilidi TUTAR."""
    now = time.monotonic()
    for a in [a for a, (ts, _) in _onbellek.items() if now - ts >= TAHMIN_ONBELLEK_SN]:
        del _onbellek[a]
    if anahtar not in _onbellek and len(_onbellek) >= _ONBELLEK_TAVAN:
        fazla = len(_onbellek) - _ONBELLEK_TAVAN + 1
        for a in sorted(_onbellek, key=lambda a: _onbellek[a][0])[:fazla]:
            del _onbellek[a]
    _onbellek[anahtar] = (now, out)


def _garch_vade_sigmalari(fit: dict, h: int) -> list[float] | None:
    """`[qm.garch11_forecast(fit, i) for i in 1..h]` ile BİT-DENK, O(h) tek geçiş (eski hâli O(h²): her ufuk
    yinelemeyi baştan koşuyordu; h = 2.520 işlem gününde ~3,2 milyon adım). İlk adım doğrulamayı da yapan
    `garch11_forecast(fit, 1)`dir; sonraki adımlar onun yinelemesinin AYNI işlem sırasıdır."""
    from nihai.ai import quant_math as qm

    s1 = _guard(qm.garch11_forecast, fit, 1)
    if s1 is None:
        return None
    try:
        omega, alpha, beta = float(fit["omega"]), float(fit["alpha"]), float(fit["beta"])
        var = omega + alpha * float(fit["last_resid2"]) + beta * float(fit["last_sigma2"])
    except (KeyError, TypeError, ValueError):
        return None
    persistence = alpha + beta
    out = [float(s1)]
    for _ in range(h - 1):
        var = omega + persistence * var
        if not math.isfinite(var) or var < 0.0:
            return None
        out.append(float(math.sqrt(var)))
    return out


KANIT = {
    "ozet": ("Bu hüküm bir AL/SAT önerisi değildir. Projenin kendi ölçümleri: opsiyon satıcısının kazandığı "
             "varyans risk primi ortalamada VAR ama zamanlanamıyor (5 kapının 3'ü FAIL, 1 gün gecikmede işaret "
             "dönüyor); IV Rank bandı bilgi taşımıyor; opsiyon yüzeyinden yön sinyali 5/5 kapıda FAIL."),
    "kaynaklar": ["docs/EDGE_FINDINGS.md §28 (VRP)", "docs/EDGE_FINDINGS.md §30 (yüzey yön sinyali)",
                  "CLAUDE.md — Madde 16 (IV Rank) bölümü"],
    "canli": "Canlı sistem opsiyon işlemez (.env OPTION_MODE=stock) ve emir göndermez.",
}


# ---------------------------------------------------------------------------
# Ortak doğrulama
# ---------------------------------------------------------------------------
def _sayilar(**kw: Any) -> dict[str, float] | str:
    """Sayısal girdileri doğrula; hata metni ya da temiz sözlük döndürür (uç bunu `_fail`e çevirir)."""
    out: dict[str, float] = {}
    for ad, v in kw.items():
        x = _f(v)
        if x is None:
            return f"{ad} sonlu bir sayı olmalı."
        out[ad] = x
    if "s" in out and not 0 < out["s"] <= 1e7:
        return "Spot (S) 0 ile 1e7 arasında olmalı."
    if "k" in out and not 0 < out["k"] <= 1e7:
        return "Strike (K) 0 ile 1e7 arasında olmalı."
    if "gun" in out and not 0 < out["gun"] <= 3650:
        return "Vade 0–3650 gün arasında olmalı."
    if "r" in out and abs(out["r"]) > 1.0:
        return "Faiz (r) −1…1 aralığında olmalı."
    if "q" in out and abs(out["q"]) > 1.0:
        return "Temettü verimi (q) −1…1 aralığında olmalı."
    if "sigma" in out and not 0 < out["sigma"] <= 10.0:
        return "Oynaklık (σ) 0 ile 10 arasında olmalı."
    return out


def _tur(kind: str) -> str:
    return "c" if str(kind or "").strip().lower().startswith("c") else "p"


def _sinirlar(s: float, k: float, t: float, r: float, q: float, kd: str) -> dict:
    """Modelden bağımsız arbitrajsız sınırlar (temettü verimiyle)."""
    fs, fk = s * math.exp(-q * t), k * math.exp(-r * t)
    if kd == "c":
        return {"alt": max(fs - fk, 0.0), "ust": fs}
    return {"alt": max(fk - fs, 0.0), "ust": fk}


def _gunluk_greek(g: dict | None, mult: float) -> dict | None:
    """Ham BSM Greekleri (yıllık theta, 1,0 vol başına vega/rho/psi) → panonun birimleri + pozisyon."""
    if not g:
        return None
    birim = {"delta": g["delta"], "gamma": g["gamma"], "vega": g["vega"] / 100.0, "theta": g["theta"] / TAKVIM,
             "rho": g["rho"] / 100.0, "psi": g["psi"] / 100.0}
    return {"birim": {k: _f(v, 6) for k, v in birim.items()},
            "pozisyon": {k: _f(v * mult, 4) for k, v in birim.items()},
            "birimler": {"vega": "1 vol puanı", "theta": "takvim günü", "rho": "faizde 1 puan",
                         "psi": "temettü veriminde 1 puan"}}


# ---------------------------------------------------------------------------
# 1) Model karşılaştırması
# ---------------------------------------------------------------------------
@router.get("/api/opsiyon/fiyatla")
def opsiyon_fiyatla(s: float = 100.0, k: float = 100.0, gun: float = 90.0, r: float = 0.04, q: float = 0.0,
                    sigma: float = 0.25, kind: str = "c", contracts: int = 1, premium: float | None = None,
                    heston_kappa: float = 1.5, heston_volvol: float = 0.5, heston_rho: float = -0.7,
                    merton_lam: float = 0.5, merton_mu: float = -0.05, merton_sigma: float = 0.10,
                    binom_adim: int = 400, mc_yol: int = 200_000) -> dict:
    """Aynı kontratı dokuz yöntemle fiyatlar. Modellerin farkı GİRDİ varsayımıdır (sabit vol / stokastik vol /
    sıçrama / normal dağılım / erken kullanım) — "doğru fiyat" piyasanınkidir, modeller onu AÇIKLAMA araçlarıdır."""
    from nihai.ai import advanced_math as am
    from nihai.ai import quant_math as qm

    g = _sayilar(s=s, k=k, gun=gun, r=r, q=q, sigma=sigma)
    if isinstance(g, str):
        return _fail(g)
    kd = _tur(kind)
    try:
        n_kontrat = int(contracts)
        adim = int(binom_adim)
        yol = int(mc_yol)
    except (TypeError, ValueError, OverflowError):
        return _fail("contracts, binom_adim ve mc_yol tam sayı olmalı.")
    if not 1 <= n_kontrat <= 100_000:
        return _fail("contracts 1–100.000 olmalı.")
    if not 10 <= adim <= 2000:
        return _fail("binom_adim 10–2000 olmalı.")
    if not 2_000 <= yol <= 1_000_000:
        return _fail("mc_yol 2.000–1.000.000 olmalı.")
    S, K, r_, q_, sg = g["s"], g["k"], g["r"], g["q"], g["sigma"]
    T = g["gun"] / TAKVIM
    mult = 100.0 * n_kontrat

    bsm = od.bsm_price(S, K, T, r_, q_, sg, kd)
    if bsm is None:
        return _fail("Bu girdilerle Black-Scholes-Merton fiyatı hesaplanamadı.")
    modeller: list[dict[str, Any]] = []

    def ekle(mid: str, ad: str, fiyat: float | None, aciklama: str, amerikan: bool = False,
             not_: str | None = None, ek: dict | None = None) -> None:
        iv = None if fiyat is None else _guard(od.bsm_implied_vol, float(fiyat), S, K, T, r_, q_, kd)
        modeller.append({"id": mid, "ad": ad, "fiyat": _f(fiyat, 4), "aciklama": aciklama, "amerikan": amerikan,
                         "fark_bsm": None if fiyat is None else _f(float(fiyat) - bsm, 4),
                         "fark_premium": (None if fiyat is None or premium is None or _f(premium) is None
                                          else _f(float(fiyat) - float(premium), 4)),
                         "iv_esdeger": _f(iv, 4), "not": not_, "ek": ek or {}})

    ekle("bsm", "Black-Scholes-Merton", bsm, "Sabit oynaklık, lognormal fiyat, sürekli temettü verimi q. Kapalı form.")

    def crr(amerikan: bool) -> float | None:
        a = _guard(od.crr_binom, S, K, T, r_, q_, sg, kd, amerikan, adim)
        b = _guard(od.crr_binom, S, K, T, r_, q_, sg, kd, amerikan, adim + 1)
        return None if a is None or b is None else 0.5 * (a + b)

    crr_av, crr_am = crr(False), crr(True)
    ekle("crr_avrupa", f"Binom ağacı (CRR, {adim} adım) — Avrupa", crr_av,
         "Ağaç BSM'ye yakınsar; fark ayrıklaştırma hatasıdır (n ve n+1 ortalaması).")
    erken = None if (crr_am is None or crr_av is None) else crr_am - crr_av
    ekle("crr_amerikan", f"Binom ağacı (CRR, {adim} adım) — Amerikan", crr_am,
         "Her düğümde erken kullanım hakkı. Temettüsüz call'da erken kullanım hiç optimal değildir → Avrupa'ya eşit.",
         amerikan=True, ek={"erken_kullanim_primi": _f(erken, 4)})

    if kd == "p" and q_ == 0.0:
        cn = _guard(am.american_crank_nicolson, S, K, r_, sg, T)
        ekle("cn_amerikan", "Crank-Nicolson PDE — Amerikan put", cn,
             "Kısmi diferansiyel denklem ızgarası + Brennan-Schwartz erken kullanım kısıtı.", amerikan=True)
        gun_islem = int(round(T * ISLEM_YILI))
        if 2 <= gun_islem <= aq.LSMC_EN_COK_ADIM:
            yollar = _guard(qm.mc_gbm_paths, s0=S, mu=r_, sigma=sg, days=gun_islem, n_paths=aq.LSMC_YOL, seed=7)
            ls = (_guard(am.longstaff_schwartz_lsmc, yollar, K, r_, 1.0 / ISLEM_YILI)
                  if yollar is not None and getattr(yollar, "ndim", 0) == 2 else None)
            ekle("lsmc", f"Longstaff-Schwartz Monte Carlo — Amerikan put ({aq.LSMC_YOL} yol)", ls,
                 "Simüle yollar + regresyonla devam değeri; erken kullanım sınırını veriden öğrenir.", amerikan=True)
        else:
            ekle("lsmc", "Longstaff-Schwartz Monte Carlo — Amerikan put", None, "—", amerikan=True,
                 not_=f"Vade {gun_islem} işlem günü: LSMC yalnız 2–{aq.LSMC_EN_COK_ADIM} gün aralığında koşar.")
    else:
        neden = ("Temettüsüz call'da Amerikan = Avrupa (erken kullanım optimal değil)." if kd == "c" and q_ == 0.0
                 else "Crank-Nicolson ve LSMC çözücüleri yalnız temettüsüz (q = 0) put içindir; binom ağacı q'yu taşır.")
        ekle("cn_amerikan", "Crank-Nicolson PDE — Amerikan", None, "—", amerikan=True, not_=neden)

    hes_not = None
    if heston_kappa > 0 and heston_volvol > 0 and abs(heston_rho) < 1:
        prm = {"kappa": float(heston_kappa), "theta": sg * sg, "sigma": float(heston_volvol),
               "rho": float(heston_rho), "v0": sg * sg}
        hc = _guard(am.carr_madan_fft_price, S * math.exp(-q_ * T), np.array([K]), r_, T, prm)
        hf = None
        if hc is not None and len(hc) and _f(hc[0]) is not None:
            c0 = float(hc[0])
            hf = c0 if kd == "c" else c0 - S * math.exp(-q_ * T) + K * math.exp(-r_ * T)   # parite
        feller = 2 * prm["kappa"] * prm["theta"] > prm["sigma"] ** 2
        ekle("heston", "Heston (stokastik oynaklık, Carr-Madan FFT)", hf,
             "v₀ = θ = σ²: ortalama varyans BSM ile aynı; fark yalnız vol-of-vol (ξ) ve korelasyondan (ρ) doğar.",
             ek={"kappa": _f(heston_kappa, 4), "xi": _f(heston_volvol, 4), "rho": _f(heston_rho, 4), "feller": feller})
    else:
        hes_not = "κ > 0, ξ > 0 ve |ρ| < 1 olmalı."
        ekle("heston", "Heston (stokastik oynaklık)", None, "—", not_=hes_not)

    mj = _guard(od.merton_jump_price, S, K, T, r_, q_, sg, merton_lam, merton_mu, merton_sigma, kd)
    ekle("merton", "Merton sıçrama-difüzyon", mj,
         "Difüzyona Poisson sıçramaları eklenir (λ yılda sıçrama, μ_J ortalama, σ_J sıçrama oynaklığı). "
         "Kuyruk kalınlaşır: OTM opsiyonlar BSM'den pahalı çıkar.",
         ek={"lam": _f(merton_lam, 4), "mu_j": _f(merton_mu, 4), "sigma_j": _f(merton_sigma, 4)})

    fwd = S * math.exp((r_ - q_) * T)
    sig_n = sg * fwd
    ba = _guard(od.bachelier_price, S, K, T, r_, q_, sig_n, kd)
    ekle("bachelier", "Bachelier (normal model)", ba,
         "Fiyat aritmetik Brown hareketi; σ_N = σ·F ile ATM'de eşleştirilmiştir. Kanatlarda lognormal "
         "modelden ayrılması dağılım varsayımının etkisidir.", ek={"sigma_n": _f(sig_n, 4)})

    mc = _guard(od.mc_european, S, K, T, r_, q_, sg, kd, yol, 7)
    ekle("monte_carlo", f"Monte Carlo (antitetik, {yol:_} yol)".replace("_", "."), None if mc is None else mc["fiyat"],
         "Rastgele vade-sonu fiyatlarının iskontolu ortalaması; %95 güven aralığı BSM'yi içermelidir.",
         ek={} if mc is None else {"std_hata": _f(mc["std_hata"], 5), "alt95": _f(mc["alt95"], 4),
                                   "ust95": _f(mc["ust95"], 4),
                                   "bsm_icinde": bool(mc["alt95"] <= bsm <= mc["ust95"])})

    icsel = max(S - K, 0.0) if kd == "c" else max(K - S, 0.0)
    diger = od.bsm_price(S, K, T, r_, q_, sg, "p" if kd == "c" else "c")
    pm = _f(premium)
    iv_prim = None if pm is None or pm <= 0 else _guard(od.bsm_implied_vol, pm, S, K, T, r_, q_, kd)
    sinir = _sinirlar(S, K, T, r_, q_, kd)
    return {
        "ok": True,
        "girdi": {"s": S, "k": K, "gun": g["gun"], "t": _f(T, 6), "r": r_, "q": q_, "sigma": sg, "kind": kd,
                  "contracts": n_kontrat, "premium": pm},
        "modeller": modeller,
        "bsm": _f(bsm, 4), "icsel": _f(icsel, 4), "zaman_degeri": _f(bsm - icsel, 4),
        "diger_taraf": {"tur": "p" if kd == "c" else "c", "fiyat": _f(diger, 4)},
        "forward": _f(fwd, 4),
        "sinirlar": {k_: _f(v, 4) for k_, v in sinir.items()},
        "premium_sinir_ici": None if pm is None else bool(sinir["alt"] - 1e-9 <= pm <= sinir["ust"] + 1e-9),
        "iv_premium": _f(iv_prim, 4),
        "greekler": _gunluk_greek(od.bsm_greeks(S, K, T, r_, q_, sg, kd), mult),
        # Tur-199 (16Y-1): dejenere σ (ör. 1e-17) CRR'de 0/0 üretebiliyordu → yakınsama da fail-soft.
        "crr_yakinsama": {
            "avrupa": [{"adim": x["adim"], "fiyat": _f(x["fiyat"], 5)} for x in
                       (_guard(od.crr_yakinsama, S, K, T, r_, q_, sg, kd, False) or [])],
            "amerikan": [{"adim": x["adim"], "fiyat": _f(x["fiyat"], 5)} for x in
                         (_guard(od.crr_yakinsama, S, K, T, r_, q_, sg, kd, True) or [])],
        },
        "carpan": mult,
    }


# ---------------------------------------------------------------------------
# 2) Oynaklık tahminleri (sembolden) — değerlendirme ve zincir ortak kullanır
# ---------------------------------------------------------------------------
def _vol_tahminleri(symbol: str, gun: float) -> dict | None:
    """Dayanağın günlük KAPANMIŞ barlarından vadeye uygun oynaklık tahminleri (yıllık):

    RV 21/63/252 gün (kapanıştan kapanışa), Yang-Zhang 21 gün (OHLC), EWMA λ=0,94, GARCH(1,1) VADE ORTALAMASI
    (h işlem günü boyunca E[σ²]'nin ortalaması — tek adım değil). Ayrıca vade uzunluğunda örtüşen tarihsel log
    getirileri (bootstrap için), IV'nin kıyaslanacağı 21 günlük RV'nin son 1 yıllık dağılımı ve Merton sıçrama
    uyumu (yıllıklandırılmış). 5 dakikalık süreç-içi önbellek (aynı sembol+ufuk tekrar hesaplanmaz)."""
    from nihai.ai import advanced_math as am
    from nihai.ai import quant_math as qm

    sym = symbol.upper().strip()
    h = max(1, int(round(gun * ISLEM_YILI / TAKVIM)))
    anahtar = (sym, h)
    with _onbellek_kilit:
        kayit = _onbellek.get(anahtar)
        if kayit and time.monotonic() - kayit[0] < TAHMIN_ONBELLEK_SN:
            return kayit[1]
    data = aq._ohlc(sym, "1d", 1500)
    if data is None or data["close"].size < 30:
        return None
    c = data["close"]
    ok = np.isfinite(c) & (c > 0)
    c = c[ok]
    if c.size < 30:
        return None
    r = np.diff(np.log(c))
    yil = math.sqrt(ISLEM_YILI)
    tah: dict[str, float] = {}
    for n in (21, 63, 252):
        if r.size >= n:
            tah[f"RV {n} gün"] = float(np.std(r[-n:], ddof=1) * yil)
    o, hi, lo = data.get("open"), data.get("high"), data.get("low")
    if o is not None and hi is not None and lo is not None and c.size >= 22 and ok.all():
        yz = _guard(qm.vol_yang_zhang, o[-22:], hi[-22:], lo[-22:], data["close"][-22:])
        if yz is not None and yz > 0:
            tah["Yang-Zhang 21 gün"] = float(yz * yil)
    ew = _guard(qm.ewma_vol, r[-500:])
    if ew is not None and ew > 0:
        tah["EWMA (λ=0,94)"] = float(ew * yil)
    garch = None
    fit = _guard(qm.garch11_fit, r[-1000:]) if r.size >= 100 else None
    if fit:
        sig = _garch_vade_sigmalari(fit, h)
        if sig is not None and all(x > 0 for x in sig):
            garch = float(math.sqrt(float(np.mean(np.square(sig)))) * yil)
            tah[f"GARCH(1,1) {h} gün ort."] = garch
    tah = {k_: v for k_, v in tah.items() if math.isfinite(v) and v > 0}
    if not tah:
        return None
    cs = np.r_[0.0, np.cumsum(r)]
    tarihsel = cs[h:] - cs[:-h] if r.size > h + 30 else None
    rv21 = None
    if r.size >= 21 + 252:
        pencere = np.lib.stride_tricks.sliding_window_view(r[-(252 + 20):], 21)
        rv21 = np.std(pencere, axis=1, ddof=1) * yil
    merton = None
    mf = _guard(am.merton_jump_fit, r[-750:]) if r.size >= 60 else None
    if mf:
        merton = {"lam": float(mf["lam"]) * ISLEM_YILI, "mu_j": float(mf["jump_mu"]),
                  "sigma_j": float(mf["jump_sigma"]), "sigma": float(mf["sigma"]) * yil}
    out = {"symbol": sym, "ufuk_islem_gunu": h, "tahminler": tah, "tarihsel_getiri": tarihsel, "rv21_yil": rv21,
           "spot_kapanis": float(c[-1]), "son_tarih": str(data["dates"][-1])[:10], "n_bar": int(c.size),
           "merton": merton, "garch": None if not fit else {"alpha": fit.get("alpha"), "beta": fit.get("beta"),
                                                            "persistence": fit.get("persistence")}}
    with _onbellek_kilit:
        _onbellege_yaz(anahtar, out)
    return out


def _olaylar(symbol: str, gun: float) -> list[dict]:
    """Vade İÇİNDEKİ bilanço ve temettü tarihleri (IV bunları fiyatlar; geçmiş oynaklık fiyatlamaz)."""
    from nihai.data.event_calendar import days_to_next_earnings, ex_dividend_context

    out: list[dict] = []
    de = _guard(days_to_next_earnings, symbol)
    if de is not None and 0 <= de <= gun:
        out.append({"tur": "bilanco", "gun": int(de),
                    "metin": (f"Vade içinde bilanço var ({int(de)} gün sonra): piyasa IV'si bilanço sıçramasını "
                              "fiyatlar, geçmiş oynaklık tahminleri fiyatlamaz — prim tahminlere göre 'pahalı' "
                              "görünmeye EĞİLİMLİDİR.")})
    ex = _guard(ex_dividend_context, symbol)
    if ex and ex[0] is not None and 0 <= ex[0] <= gun:
        tutar = f" ({ex[1]:.2f} $)" if ex[1] else ""
        out.append({"tur": "temettu", "gun": int(ex[0]),
                    "metin": (f"Vade içinde temettü kesimi var{tutar}, {int(ex[0])} gün sonra: call'da erken "
                              "kullanım riski, q = 0 varsayımı fiyatı yanlış verir (q'yu girin ya da zincirden "
                              "parite forward'ını kullanın).")})
    return out


def _iv_yuzdelik(iv: float | None, rv21: np.ndarray | None) -> float | None:
    if iv is None or rv21 is None or not len(rv21):
        return None
    return float(np.mean(rv21 <= iv) * 100.0)


def _dagilim(s: float, t: float, q: float, iv: float | None, sig_f: float | None, mu: float, r: float,
             tarihsel: np.ndarray | None) -> dict | None:
    """Vade-sonu fiyat dağılımı: risk-nötr (piyasa IV'si) ve fiziksel (tahmin σ) lognormal yoğunlukları +
    tarihsel getirilerin histogramı. Grafik içindir (yoğunluklar aynı ızgarada, $ başına)."""
    sigs = [x for x in (iv, sig_f) if x is not None and x > 0]
    if not sigs:
        return None
    smax = max(sigs)
    # Tur-199 (16Y-3): σ = 10, T = 10 yıl → e^{±126} ızgarası taşar/alttan taşar (lo = 0 → log(0)). Yayılım
    # ±20 log birimiyle sınırlı; ızgara yine dejenere ise grafik yok.
    yayilim = min(4.0 * smax * math.sqrt(t), 20.0)
    lo = s * math.exp(-yayilim)
    hi = s * math.exp(yayilim)
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        return None
    x = np.linspace(lo, hi, 161)

    def yog(mu_: float, sg: float | None) -> list[float | None] | None:
        if sg is None or sg <= 0:
            return None
        m = math.log(s) + (mu_ - q - 0.5 * sg * sg) * t
        sd = sg * math.sqrt(t)
        y = np.exp(-0.5 * ((np.log(x) - m) / sd) ** 2) / (x * sd * math.sqrt(2 * math.pi))
        return _arr(y, 8)

    hist = None
    if tarihsel is not None and len(tarihsel) >= 30:
        st = s * np.exp(np.asarray(tarihsel, dtype=float))
        kenar = np.linspace(lo, hi, 41)
        say, _ = np.histogram(st, bins=kenar)
        genis = float(kenar[1] - kenar[0])
        if genis > 0:
            hist = {"orta": _arr(0.5 * (kenar[1:] + kenar[:-1]), 4),
                    "yogunluk": _arr(say / (len(st) * genis), 8), "disarida": int(np.sum((st < lo) | (st > hi)))}
    return {"x": _arr(x, 4), "risk_notr": yog(r, iv), "fiziksel": yog(mu, sig_f), "tarihsel": hist}


@router.get("/api/opsiyon/tahmin")
def opsiyon_tahmin(symbol: str = "SPY", gun: float = 30.0) -> dict:
    """Sembolün vadeye uygun oynaklık tahminleri + yıllıklandırılmış Merton sıçrama uyumu (prim gerektirmez).
    Pano bunu "Merton'u sembolden tahmin et" ve model σ önerisi için kullanır."""
    sym = (symbol or "").upper().strip()
    gn = _f(gun)
    if not _sembol_gecerli(sym):
        return _fail("Geçerli bir sembol girin.")
    if gn is None or not 0 < gn <= 3650:
        return _fail("Vade 0–3650 gün arasında olmalı.", symbol=sym)
    d = _vol_tahminleri(sym, gn)
    if not d:
        return _fail("Bu sembol için günlük bar alınamadı ya da geçmiş çok kısa.", symbol=sym)
    tah = d["tahminler"]
    return {"ok": True, "symbol": sym, "gun": gn, "ufuk_islem_gunu": d["ufuk_islem_gunu"],
            "tahminler": {k_: _f(v, 4) for k_, v in tah.items()},
            "medyan": _f(float(np.median(list(tah.values()))), 4),
            "spot_kapanis": _f(d["spot_kapanis"], 4), "son_tarih": d["son_tarih"], "n_bar": d["n_bar"],
            "merton": None if not d["merton"] else {k_: _f(v, 5) for k_, v in d["merton"].items()}}


# ---------------------------------------------------------------------------
# 3) "Değer mi?"
# ---------------------------------------------------------------------------
@router.get("/api/opsiyon/degerlendir")
def opsiyon_degerlendir(s: float = 100.0, k: float = 100.0, gun: float = 30.0, r: float = 0.04, q: float = 0.0,
                        kind: str = "c", yon: Literal["al", "sat"] = "al", prim: float | None = None,
                        bid: float | None = None, ask: float | None = None, contracts: int = 1,
                        symbol: str | None = None, sigma_elle: float | None = None,
                        mu: float | None = None) -> dict:
    """Primi oynaklık tahminleriyle kıyaslar. Tahmin kaynağı: `symbol` (dayanağın geçmişi) ve/veya `sigma_elle`.
    Hüküm tahminlerin UZLAŞISIDIR; tek tahmine dayanmaz ve her yanıtta proje kanıtını taşır."""
    g = _sayilar(s=s, k=k, gun=gun, r=r, q=q)
    if isinstance(g, str):
        return _fail(g)
    try:
        n_kontrat = int(contracts)
    except (TypeError, ValueError, OverflowError):
        return _fail("contracts tam sayı olmalı.")
    if not 1 <= n_kontrat <= 100_000:
        return _fail("contracts 1–100.000 olmalı.")
    if all(_f(x) is None for x in (prim, bid, ask)):
        return _fail("Değerlendirme için piyasa primi (ya da alış/satış) gerekir.")
    mu_f = _f(mu)
    if mu is not None and (mu_f is None or abs(mu_f) > 1.0):
        return _fail("Beklenen getiri (μ) −1…1 aralığında olmalı.")
    if symbol and symbol.strip() and not _sembol_gecerli(symbol.upper().strip()):
        return _fail("Geçerli bir sembol girin.")
    S, K, r_, q_, gn = g["s"], g["k"], g["r"], g["q"], g["gun"]
    T = gn / TAKVIM
    kd = _tur(kind)
    tahminler: dict[str, float] = {}
    detay = None
    if symbol and symbol.strip():
        detay = _vol_tahminleri(symbol, gn)
        if detay:
            tahminler.update(detay["tahminler"])
    se = _f(sigma_elle)
    if sigma_elle is not None:
        if se is None or not 0 < se <= 10:
            return _fail("Elle oynaklık (σ) 0 ile 10 arasında olmalı.")
        tahminler["Elle girilen σ"] = se
    if not tahminler:
        return _fail("En az bir oynaklık tahmini gerekir: sembol girin (geçmişten 6 tahmin) ya da elle σ verin.",
                     symbol=(symbol or "").upper() or None)
    sonuc = od.degerlendir(s=S, k=K, t=T, r=r_, q=q_, kind=kd, yon=yon, prim=prim, bid=bid, ask=ask,
                           tahminler=tahminler, mu=mu_f,
                           tarihsel_getiri=None if not detay else detay["tarihsel_getiri"],
                           adet=n_kontrat)
    if sonuc is None:
        return _fail("Bu girdilerle değerlendirme yapılamadı (prim arbitrajsız sınırların dışında olabilir).")
    sig_ref = float(np.median([x["sigma"] for x in sonuc["tahminler"]])) if sonuc["tahminler"] else None
    olaylar = _olaylar(symbol.upper().strip(), gn) if symbol and symbol.strip() else []
    if sonuc["alicisiz"]:
        olaylar = [{"tur": "alicisiz", "metin": "Alış kotasyonu 0: bu kontratın alıcısı yok, satış fiyatı ölçülemez."},
                   *olaylar]
    sinir = _sinirlar(S, K, T, r_, q_, kd)

    def temiz(v: Any) -> Any:
        if isinstance(v, dict):
            return {kk: temiz(vv) for kk, vv in v.items()}
        if isinstance(v, (list, tuple)):
            return [temiz(x) for x in v]
        if isinstance(v, (bool, str)) or v is None:
            return v
        if isinstance(v, (int, float, np.floating, np.integer)):
            return _f(v, 6)
        return v

    return {
        "ok": True,
        "girdi": {"s": S, "k": K, "gun": gn, "r": r_, "q": q_, "kind": kd, "yon": yon, "contracts": n_kontrat,
                  "symbol": (symbol or "").upper() or None},
        "sonuc": temiz(sonuc),
        "sigma_referans": _f(sig_ref, 6),
        "iv_yuzdelik": _f(_iv_yuzdelik(sonuc["iv"], None if not detay else detay["rv21_yil"]), 2),
        "tahmin_detay": None if not detay else {
            "son_tarih": detay["son_tarih"], "n_bar": detay["n_bar"], "ufuk_islem_gunu": detay["ufuk_islem_gunu"],
            "spot_kapanis": _f(detay["spot_kapanis"], 4), "merton": temiz(detay["merton"]),
            "garch": temiz(detay["garch"])},
        "sinirlar": {k_: _f(v, 4) for k_, v in sinir.items()},
        "dagilim": _dagilim(S, T, q_, sonuc["iv"], sig_ref, sonuc["mu"], r_,
                            None if not detay else detay["tarihsel_getiri"]),
        "olaylar": olaylar,
        "kanit": KANIT,
    }


# ---------------------------------------------------------------------------
# 4) Zincir tarayıcı
# ---------------------------------------------------------------------------
def _sutun(df: Any, ad: str, n: int) -> np.ndarray:
    if df is None or ad not in getattr(df, "columns", []):
        return np.full(n, np.nan)
    try:
        return df[ad].to_numpy(dtype=float)
    except (TypeError, ValueError):
        return np.full(n, np.nan)


def _yuzey(noktalar: list[tuple[float, float, float]], F: float, T: float) -> dict | None:
    """Vadenin OTM gülümsemesine raw SVI (Gatheral) uydurur: `options_math.svi_fit`, log-moneyness F'ye göre,
    toplam varyans σ²T. Bu, piyasanın kendi yüzeyidir: oynaklık TAHMİNİ içermez. `noktalar` = (K, IV, ağırlık).

    Ağırlık FİYAT hatasını tolerans biriminde ölçer: dP ≈ vega·dσ = vega/(2σT)·dw → a = (vega/(2σT)/tol)².
    `/api/quant/smile`'ın ağırlıksız uyumu (görsel gülümseme) toplam varyansta eşit ağırlıklıdır ve yüksek σ'lu
    illikit kanatlara fiyatta orantısız söz verir; fiyat-adil değeri için ölçüldü (Tur-196, 6 sembol 13 günlük
    vade, birini-dışarıda-bırak): sapma/tolerans p90 AAPL 2,48→1,19 · SPY 4,76→1,69 · MSFT 3,26→1,74 ·
    TSLA 2,86→2,10 · NVDA 3,60→2,09 — beşinde de düştü. Dönüş: parametreler, IV cinsinden RMSE, veri aralığı ve
    bu aralıkta Durrleman kelebek kontrolü. Ekstrapolasyon YOK: aralık dışındaki strike'a yüzey IV'si verilmez
    (`_yuzey_iv`). Uyum, uydurulduğu noktalarda örneklem içidir."""
    from nihai.ai import options_math as om

    if len(noktalar) < YUZEY_EN_AZ_NOKTA or not (F > 0 and T > 0):
        return None
    K = np.array([a for a, _, _ in noktalar], dtype=float)
    iv = np.array([b for _, b, _ in noktalar], dtype=float)
    wt = np.array([c for _, _, c in noktalar], dtype=float)
    if not (bool(np.all(np.isfinite(wt))) and bool(np.all(wt >= 0)) and float(wt.max()) > 0):
        return None
    k = np.log(K / F)
    fit = _guard(om.svi_fit, k, iv * iv * T, wt / float(wt.max()), robust=True)
    if not fit:
        return None
    w = _guard(om.svi_total_variance, k, fit)
    if w is None or not bool(np.all(np.isfinite(w))) or bool(np.any(np.asarray(w) <= 0)):
        return None
    iv_hat = np.sqrt(np.asarray(w, dtype=float) / T)
    kk = np.linspace(float(k.min()), float(k.max()), YUZEY_IZGARA)
    ww = _guard(om.svi_total_variance, kk, fit)
    g = _guard(om.svi_durrleman_g, kk, fit)
    # Tur-200 (17Y-2): yalnız veri aralığındaki Durrleman ızgarası "kelebek temiz" demeye YETMEZ — kanat koşulu
    # b(1+|ρ|) ≤ 2 ve w > 0 bozukken sonlu ızgarada g ≥ 0 görünebiliyordu. `svi_no_arbitrage` aynı aralığın
    # genişletilmiş bandını tarar ve kanat/pozitiflik denetimini de yapar; ikisi birlikte istenir.
    no_arb = _guard(om.svi_no_arbitrage, fit, (float(k.min()), float(k.max())))
    min_g_grid = None if g is None else float(np.min(np.asarray(g, dtype=float)))
    no_arb_min = None if not no_arb else no_arb.get("durrleman_min")
    min_g: float | None
    if isinstance(no_arb_min, (int, float)) and not isinstance(no_arb_min, bool) and math.isfinite(no_arb_min):
        min_g = float(no_arb_min) if min_g_grid is None else min(min_g_grid, float(no_arb_min))
    else:
        min_g = min_g_grid
    kelebek_temiz = bool(no_arb and no_arb.get("butterfly_free") and min_g_grid is not None and min_g_grid >= -1e-9)
    # Tur-200 (17Y-2): eğride w ≤ 0 / sonlu olmayan noktalar 1e-12'ye kırpılıp ~0 IV gibi ÇİZİLİYORDU (sahte
    # dip); artık NaN kalır, `_arr` onları null yapar ve pano o noktayı çizmez.
    if ww is None:
        egri_iv = None
    else:
        ww_arr = np.asarray(ww, dtype=float)
        egri_iv = np.where(np.isfinite(ww_arr) & (ww_arr > 0),
                           np.sqrt(np.where(ww_arr > 0, ww_arr, 1.0) / T), np.nan)
    return {
        "svi": fit, "k_min": float(k.min()), "k_max": float(k.max()), "n": int(k.size),
        "rmse_iv": float(np.sqrt(np.mean((iv_hat - iv) ** 2))),
        "min_g": min_g, "kelebek_temiz": kelebek_temiz,
        "egri_k": F * np.exp(kk),
        "egri_iv": egri_iv,
    }


def _olcek_esik(oran: list[float]) -> tuple[float | None, float | None]:
    """Zincirin tipik sapması (sağlam ölçek, tolerans biriminde: 1,4826·medyan|e|) ve aykırı eşiği."""
    if not oran:
        return None, None
    olcek = 1.4826 * float(np.median(np.abs(np.asarray(oran, dtype=float))))
    return olcek, max(1.0, YUZEY_AYKIRI_KAT * olcek)


def _yuzey_kur(noktalar: list[tuple[float, float, float, float, float, str]], F: float, T: float, S: float,
               r: float, q: float) -> tuple[dict | None, float | None, float | None]:
    """`noktalar` = (K, IV, ağırlık, orta, tolerans, tip) — uydurulacak OTM kotasyonlar. Tek SVI uyumu + her noktanın
    (orta − yüzey)/tolerans oranından zincirin tipik sapması ve aykırı eşiği. Dönüş: (yüzey, ölçek, eşik).

    ÖLÇÜLDÜ, BENİMSENMEDİ (Tur-196): eşiği aşan kotasyonlara sıfır ağırlık verip BİR kez yeniden uydurmak (maskelemeye
    karşı klasik çare). Sentetik zincirde %25 bozulan tek kotasyonun sapmasını komşularına yaymasını önlüyordu; ama
    gerçek veride, AYNI anlık görüntüde birini-dışarıda-bırak ile, tetiklendiği iki sembolde sonucu kötüleştirdi
    (sapma/tolerans p90 AAPL 3,42→4,29, QQQ 1,95→1,99; LOO bayrak oranı AAPL %8→%17), tetiklenmediği dördünde aynıydı:
    gerçek zincirde "aykırı" görünen kotasyonların bir kısmı bozuk değil, SVI'nin taşıyamadığı yapıdır."""
    yz = _yuzey([(K, iv, a) for K, iv, a, *_ in noktalar], F, T)
    if not yz:
        return None, None, None
    oran = []
    for K, _, _, mid, tol, kd in noktalar:
        ivy = _yuzey_iv(yz, K, F, T)
        p = od.bsm_price(S, K, T, r, q, ivy, kd) if ivy else None
        if p is not None and tol > 0:
            oran.append((mid - p) / tol)
    olcek, esik = _olcek_esik(oran)
    return yz, olcek, esik


def _yuzey_iv(yz: dict | None, K: float, F: float, T: float) -> float | None:
    """Yüzeyin K'deki IV'si; uydurulan noktaların log-moneyness aralığı DIŞINDA None (ekstrapolasyon yok)."""
    from nihai.ai import options_math as om

    if not yz or not (K > 0 and F > 0 and T > 0):
        return None
    k = math.log(K / F)
    if not yz["k_min"] - 1e-9 <= k <= yz["k_max"] + 1e-9:
        return None
    w = _guard(om.svi_total_variance, [k], yz["svi"])
    if w is None:
        return None
    w0 = float(np.asarray(w, dtype=float)[0])
    return math.sqrt(w0 / T) if math.isfinite(w0) and w0 > 0 else None


@router.get("/api/opsiyon/zincir")
def opsiyon_zincir(symbol: str = "SPY", expiry: str | None = None, r: float = 0.04,
                   vol_kaynak: str = "medyan", bant: float = 0.30) -> dict:
    """Seçilen vadenin her strike'ı: alış/satış/orta, makas, OI/hacim, orta fiyattan IV (parite forward'ıyla),
    delta, REFERANS oynaklıkla adil değer, alıcı ve satıcı kenarı, başabaş, kâr olasılığı, likidite ve
    pahalı/ucuz etiketi; ayrıca vadenin kendi SVI gülümsemesinden İKİNCİ bir adil değer (`adil_yuzey`) ve orta
    fiyatın ondan sapması (`sapma_yuzey`, `durum_yuzey`). Salt-okunur: IV geçmişine ve hiçbir canlı dosyaya yazmaz."""
    from nihai.config import CONFIG
    from nihai.risk.options_analyzer import days_to_expiry

    sym = (symbol or "").upper().strip()
    if not _sembol_gecerli(sym):
        return _fail("Geçerli bir sembol girin.")
    r_ = _f(r)
    if r_ is None or abs(r_) > 1.0:
        return _fail("Faiz (r) −1…1 aralığında olmalı.", symbol=sym)
    bt = _f(bant)
    if bt is None or not 0.02 <= bt <= 1.0:
        return _fail("Strike bandı 0,02–1,0 olmalı (spot'un ± oranı).", symbol=sym)
    try:
        prov = aq._provider()
        probe = prov.get_option_chain(sym, None) or {}
        bugun = aq._bugun_et().isoformat()
        vadeler = sorted(str(e) for e in (probe.get("all_expiries") or []) if str(e) > bugun)
        if expiry and expiry not in vadeler:
            return _fail("Bu vade zincirde yok (ya da geçmiş).", symbol=sym, vadeler=vadeler[:40])
        # Varsayılan vade: en az VARSAYILAN_EN_AZ_GUN günlük ilk vade (0–6 günlük kotasyonlar gürültülüdür ve paritenin
        # örtük taşıma maliyeti T → 0'da patlar: ölçüldü AAPL 3 günlük vadede q = %30). Yoksa en yakın.
        uygun = [v for v in vadeler if days_to_expiry(v) >= VARSAYILAN_EN_AZ_GUN]
        exp = expiry or (uygun[0] if uygun else (vadeler[0] if vadeler else None))
        if not exp:
            return _fail("Sağlayıcı gelecek bir vade vermedi.", symbol=sym)
        chain = probe if str(probe.get("expiry")) == exp else (prov.get_option_chain(sym, exp) or {})
    except Exception as e:  # noqa: BLE001 — rapor katmanı
        return _fail(f"Zincir alınamadı: {type(e).__name__}: {e}"[:180], symbol=sym)
    calls, puts = chain.get("calls"), chain.get("puts")
    S = _f(chain.get("underlying_price"))
    if S is None or S <= 0 or calls is None or len(calls) < 3:
        return _fail("Zincir çok sığ ya da dayanak fiyatı yok.", symbol=sym, vadeler=vadeler[:40])
    dte = days_to_expiry(exp)
    if dte <= 0:
        return _fail("Vade bugün ya da geçmiş.", symbol=sym)
    T = dte / TAKVIM

    def yan(df: Any) -> dict:
        n = len(df) if df is not None else 0
        st = _sutun(df, "strike", n)
        bid, ask, last = _sutun(df, "bid", n), _sutun(df, "ask", n), _sutun(df, "lastPrice", n)
        mid = np.where((bid > 0) & (ask > 0) & (ask >= bid), 0.5 * (bid + ask), np.nan)
        return {"strikes": st, "bid": np.nan_to_num(bid, nan=0.0), "ask": ask, "last": last,
                "mid": np.nan_to_num(mid, nan=0.0), "oi": _sutun(df, "openInterest", n),
                "vol": _sutun(df, "volume", n), "iv_s": _sutun(df, "impliedVolatility", n)}

    c, p = yan(calls), (yan(puts) if puts is not None and len(puts) else None)
    F = aq._parite_forward(c, p, S, T, r_) if p is not None else None
    if F is not None:
        q_ = r_ - math.log(F / S) / T
        f_kay = "parite"
    else:
        F, q_, f_kay = S * math.exp(r_ * T), 0.0, "faiz"
    # Tur-199 (16O-1): çok kısa vadede parite q'su |q| > 1 çıkabilir (ölçüldü AAPL 3 günde %30; kuruşluk forward
    # gürültüsü 1 günde yüzlerce puana çıkar) ve BSM |q| ≤ 1 dışını reddeder → TÜM IV/Greek/adil sütunları boş
    # kalıyordu. Fiyat yalnız forward'a bağlıdır: S_eff = F·e^{−rT}, q = 0 aynı forward'ı verir. |q| ≤ 1'de
    # davranış birebir aynıdır; raporlanan `q_ortuk` gerçek q'dur.
    s_calc, q_calc = S, q_
    if abs(q_) > 1.0:
        s_eff = F * math.exp(-r_ * T)
        if math.isfinite(s_eff) and s_eff > 0:
            s_calc, q_calc = s_eff, 0.0

    detay = _vol_tahminleri(sym, dte)
    tahminler = {} if not detay else detay["tahminler"]
    if vol_kaynak == "medyan" or vol_kaynak not in tahminler:
        sig_ref = float(np.median(list(tahminler.values()))) if tahminler else None
        ref_ad = "Tahminlerin medyanı" if tahminler else None
    else:
        sig_ref, ref_ad = tahminler[vol_kaynak], vol_kaynak
    cfg = CONFIG.options
    min_oi, min_hacim, max_makas = cfg.min_open_interest, cfg.min_daily_volume, cfg.max_spread_pct_of_mid

    def satirlar(x: dict | None, kd: str) -> list[dict]:
        if x is None:
            return []
        out = []
        sira = np.argsort(x["strikes"])
        for i in sira:
            K = float(x["strikes"][i])
            if not (np.isfinite(K) and K > 0 and abs(K / S - 1.0) <= bt):
                continue
            bid, ask, mid = float(x["bid"][i]), _f(x["ask"][i]), float(x["mid"][i])
            iv = _guard(od.bsm_implied_vol, mid, s_calc, K, T, r_, q_calc, kd) if mid > 0 else None
            gk = od.bsm_greeks(s_calc, K, T, r_, q_calc, iv, kd) if iv else None
            adil = od.bsm_price(s_calc, K, T, r_, q_calc, sig_ref, kd) if sig_ref else None
            makas = (ask - bid) if (ask is not None and ask >= bid > 0) else None
            makas_pct = makas / mid if (makas is not None and mid > 0) else None
            tol = max(0.5 * makas if makas else 0.0, 0.01 * mid, 0.01) if mid > 0 else None
            durum = None
            if adil is not None and mid > 0 and tol is not None:
                durum = "pahali" if mid > adil + tol else "ucuz" if mid < adil - tol else "makul"
            odeme = ask if (ask is not None and ask > 0) else (mid if mid > 0 else None)
            be = None if odeme is None else (K + odeme if kd == "c" else K - odeme)
            p_kar = None
            if be is not None and sig_ref:
                u = od.lognormal_ust_olasilik(s_calc, be, T, r_, q_calc, sig_ref)
                p_kar = None if u is None else (u if kd == "c" else 1.0 - u)
            oi, hacim = _f(x["oi"][i]), _f(x["vol"][i])
            likit = bool((oi or 0) >= min_oi and (hacim or 0) >= min_hacim and makas_pct is not None
                         and makas_pct <= max_makas)
            out.append({
                "k": _f(K, 4), "bid": _f(bid, 4), "ask": _f(ask, 4), "mid": _f(mid if mid > 0 else None, 4),
                "makas_pct": _f(makas_pct, 4), "oi": None if oi is None else int(oi),
                "hacim": None if hacim is None else int(hacim), "iv": _f(iv, 4), "iv_saglayici": _f(x["iv_s"][i], 4),
                # Derin ITM (%3'ten fazla içeride): orta fiyattan IV kötü koşulludur (BULGU-123-5) — pano soluk basar.
                "derin_itm": bool(K < S * (1 - DERIN_ITM)) if kd == "c" else bool(K > S * (1 + DERIN_ITM)),
                "delta": None if not gk else _f(gk["delta"], 4),
                "theta_gun": None if not gk else _f(gk["theta"] / TAKVIM, 4),
                "vega_puan": None if not gk else _f(gk["vega"] / 100.0, 4),
                "adil": _f(adil, 4),
                "kenar_alici": None if (adil is None or ask is None or ask <= 0) else _f(adil - ask, 4),
                "kenar_satici": None if (adil is None or bid <= 0) else _f(bid - adil, 4),
                "vol_farki": None if (iv is None or sig_ref is None) else _f(iv - sig_ref, 4),
                "basabas": _f(be, 4), "gereken_hareket": None if be is None else _f(be / S - 1.0, 4),
                "p_kar_alici": _f(p_kar, 4), "likit": likit, "durum": durum,
                "_tol": tol, "_vega": None if not gk else gk["vega"],
            })
        return out

    satir_c, satir_p = satirlar(c, "c"), satirlar(p, "p")
    # Gülümseme: OTM tarafı (K < F put, K ≥ F call), orta fiyattan IV.
    gul = sorted([(x["k"], x["iv"]) for x in satir_p if x["k"] < F and x["iv"]] +
                 [(x["k"], x["iv"]) for x in satir_c if x["k"] >= F and x["iv"]])
    atm_iv = None
    if len(gul) >= 2:
        ks, ivs = np.array([a for a, _ in gul]), np.array([b for _, b in gul])
        atm_iv = float(np.interp(F, ks, ivs))
    # İkinci adil değer: piyasanın KENDİ gülümsemesi (SVI). Tahmine göre adil (`adil`) "bu oynaklık beklentisiyle
    # pahalı mı?" sorar; yüzey adili "bu kotasyon aynı vadenin diğer strike'larıyla tutarlı mı?" sorar.
    def otm(x: dict, kd: str) -> bool:
        return bool(x["iv"]) and (x["k"] < F if kd == "p" else x["k"] >= F)

    noktalar = sorted((x["k"], x["iv"], (x["_vega"] / (2.0 * x["iv"] * T) / max(x["_tol"], 1e-4)) ** 2,
                       x["mid"], x["_tol"], kd)
                      for rows, kd in ((satir_p, "p"), (satir_c, "c")) for x in rows
                      if otm(x, kd) and x["_vega"] is not None and x["_tol"] is not None)
    # Tipik sapma (sağlam ölçek, tolerans biriminde): SVI dar makaslı zincirde bile kotasyonların yarısını makas
    # dışında bırakır (SPY: ölçek ~1,5 tolerans) — bu yüzden "aykırı" eşiği tek tolerans değil, zincirin kendi
    # dağılımının YUZEY_AYKIRI_KAT katıdır. Ölçüldü (6 sembol, 13 günlük vade): satırların %0–6'sı aykırı.
    yz, olcek, esik = _yuzey_kur(noktalar, F, T, s_calc, r_, q_calc)
    for rows, kd in ((satir_c, "c"), (satir_p, "p")):
        for x in rows:
            tol = x.pop("_tol")
            x.pop("_vega")
            ivy = _yuzey_iv(yz, x["k"], F, T)
            adil_y = od.bsm_price(s_calc, x["k"], T, r_, q_calc, ivy, kd) if ivy else None
            sap = None if (adil_y is None or not x["mid"]) else x["mid"] - adil_y
            oran_t = None if (sap is None or not tol) else sap / tol      # tolerans biriminde sapma
            x.update({"iv_yuzey": _f(ivy, 4), "adil_yuzey": _f(adil_y, 4), "sapma_yuzey": _f(sap, 4),
                      "sapma_yuzey_iv": None if (ivy is None or x["iv"] is None) else _f(x["iv"] - ivy, 4),
                      "sapma_yuzey_tol": _f(oran_t, 3),
                      "durum_yuzey": None if (oran_t is None or esik is None) else
                      "ustunde" if oran_t > esik else "altinda" if oran_t < -esik else "uyumlu"})
    if yz:
        yuzey_blok: dict[str, Any] = {
            "ok": True, "model": "SVI (raw, Gatheral)", "agirlik": "fiyat / tolerans", "n": yz["n"],
            "rmse_iv": _f(yz["rmse_iv"], 5),
            "k_araligi": [_f(F * math.exp(yz["k_min"]), 4), _f(F * math.exp(yz["k_max"]), 4)],
            "kelebek_temiz": yz["kelebek_temiz"], "min_g": _f(yz["min_g"], 6),
            "basarili": bool(yz["svi"].get("success")),
            "olcek_tol": _f(olcek, 3), "aykiri_esik_tol": _f(esik, 3),
            "parametreler": {k_: _f(yz["svi"][k_], 6) for k_ in ("a", "b", "rho", "m", "sigma")}}
    else:
        yuzey_blok = {"ok": False, "n": len(noktalar),
                      "reason": f"Yüzey uydurmak için en az {YUZEY_EN_AZ_NOKTA} OTM noktası gerekir ({len(noktalar)} var)."
                      if len(noktalar) < YUZEY_EN_AZ_NOKTA else "SVI uyumu bu noktalarda yakınsamadı."}
    return {
        "ok": True, "symbol": sym, "expiry": exp, "vadeler": vadeler[:40], "dte": int(dte), "t": _f(T, 6),
        "spot": _f(S, 4), "forward": _f(F, 4), "forward_kaynak": f_kay, "q_ortuk": _f(q_, 5), "r": r_,
        # q = r − ln(F/S)/T: forward'daki kuruşluk gürültü kısa vadede büyük q üretir → temettü diye OKUNMAZ (forward yine
        # de IV çözümünde doğrudur: fiyat, forward ve IV birbiriyle tutarlıdır).
        "q_guvenilir": bool(f_kay == "parite" and dte >= Q_GUVENILIR_GUN and abs(q_) <= Q_GUVENILIR_TAVAN),
        "atm_iv": _f(atm_iv, 4), "iv_yuzdelik": _f(_iv_yuzdelik(atm_iv, None if not detay else detay["rv21_yil"]), 2),
        "tahminler": {k_: _f(v, 4) for k_, v in tahminler.items()},
        "sigma_referans": _f(sig_ref, 4), "referans_ad": ref_ad,
        "tahmin_son_tarih": None if not detay else detay["son_tarih"],
        "merton": None if not detay or not detay["merton"] else {k_: _f(v, 5) for k_, v in detay["merton"].items()},
        "likidite_esik": {"min_oi": min_oi, "min_hacim": min_hacim, "max_makas": max_makas},
        "calls": satir_c, "puts": satir_p,
        "gulumseme": {"k": [_f(a, 4) for a, _ in gul], "iv": [_f(b, 4) for _, b in gul],
                      "svi": None if not yz or yz["egri_iv"] is None else
                      {"k": _arr(yz["egri_k"], 4), "iv": _arr(yz["egri_iv"], 5)}},
        "yuzey": yuzey_blok,
        "olaylar": _olaylar(sym, dte), "kanit": KANIT,
        "not": ("IV orta fiyattan, parite forward'ıyla (temettüyü içerir) çözülür; sağlayıcı IV'si ayrı sütundadır. "
                "Kotasyonlar seans dışında bayat olabilir."),
        "not_yuzey": ("Yüzey adili, aynı vadenin OTM örtük oynaklıklarına uydurulan SVI eğrisinden gelir ve tahmin "
                      "içermez: sapma, kotasyonun piyasanın kendi gülümsemesinden ne kadar ayrıldığını gösterir. "
                      "Aykırı, sapmanın hem makası hem bu zincirdeki tipik sapmanın 2 katını aştığı kotasyondur; "
                      "çoğu zaman bayat ya da hatalı kotasyon demektir, kâr fırsatı demek değildir. Uydurulan "
                      "aralığın dışındaki strike'a yüzey değeri verilmez."),
    }


# ---------------------------------------------------------------------------
# 5) Strateji kurucu
# ---------------------------------------------------------------------------
class StratejiBacak(BaseModel):
    tip: Literal["c", "p", "s"]
    yon: Literal["al", "sat"] = "al"
    adet: FiniteFloat = Field(default=1.0, gt=0, le=1_000_000)
    k: FiniteFloat | None = Field(default=None, gt=0, le=1e7)
    prim: FiniteFloat | None = Field(default=None, ge=0, le=1e7)
    iv: FiniteFloat | None = Field(default=None, gt=0, le=10)
    gun: FiniteFloat | None = Field(default=None, gt=0, le=3650)


class StratejiIstek(BaseModel):
    s: FiniteFloat = Field(gt=0, le=1e7)
    r: FiniteFloat = Field(default=0.04, ge=-1, le=1)
    q: FiniteFloat = Field(default=0.0, ge=-1, le=1)
    sigma: FiniteFloat = Field(default=0.25, gt=0, le=10)
    gun: FiniteFloat = Field(default=30.0, gt=0, le=3650)
    carpan: int = Field(default=100, ge=1, le=10_000)
    mu: FiniteFloat | None = Field(default=None, ge=-1, le=1)
    sigma_fiziksel: FiniteFloat | None = Field(default=None, gt=0, le=10)
    bacaklar: list[StratejiBacak] = Field(min_length=1, max_length=12)


@router.post("/api/opsiyon/strateji")
def opsiyon_strateji(req: StratejiIstek) -> dict:
    """Çok bacaklı pozisyonu değerler (emir üretmez). Opsiyon bacağında `k` zorunludur."""
    for i, b in enumerate(req.bacaklar):
        if b.tip != "s" and b.k is None:
            return _fail(f"{i + 1}. bacak: opsiyon bacağında strike (k) gerekir.")
    sonuc = od.strateji_degerle([b.model_dump() for b in req.bacaklar], s=req.s, r=req.r, q=req.q, sigma=req.sigma,
                                gun=req.gun, carpan=req.carpan, mu=req.mu, sigma_fiziksel=req.sigma_fiziksel)
    if sonuc is None:
        return _fail("Strateji değerlenemedi (bacak girdilerini kontrol edin).")

    def liste(v: Any, nd: int = 4) -> list:
        return _arr(v, nd)

    sen = sonuc["senaryo"]
    return {
        "ok": True,
        "ufuk_gun": _f(sonuc["ufuk_gun"], 2),
        "izgara": liste(sonuc["izgara"]), "kz_ufuk": liste(sonuc["kz_ufuk"], 2), "kz_bugun": liste(sonuc["kz_bugun"], 2),
        "kz_yari": liste(sonuc["kz_yari"], 2),
        "basabas": [_f(x, 4) for x in sonuc["basabas"]],
        "en_cok_kar": _f(sonuc["en_cok_kar"], 2), "en_cok_zarar": _f(sonuc["en_cok_zarar"], 2),
        "sinirsiz_kar": sonuc["sinirsiz_kar"], "sinirsiz_zarar": sonuc["sinirsiz_zarar"],
        "net_prim": _f(sonuc["net_prim"], 2), "borc_alacak": sonuc["borc_alacak"],
        "risk_notr": {k_: _f(v, 5) for k_, v in sonuc["risk_notr"].items()},
        "fiziksel": None if not sonuc["fiziksel"] else {k_: _f(v, 5) for k_, v in sonuc["fiziksel"].items()},
        "greekler": {k_: _f(v, 4) for k_, v in sonuc["greekler"].items()},
        "bacaklar": [{k_: (_f(v, 4) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                      for k_, v in b.items()} for b in sonuc["bacaklar"]],
        "model_fiyati_kullanildi": sonuc["model_fiyati_kullanildi"],
        "senaryo": {"soklar": sen["soklar"], "vol_kaymalari": sen["vol_kaymalari"], "gunler": sen["gunler"],
                    "spot_vol": [liste(x, 2) for x in sen["spot_vol"]], "spot_zaman": [liste(x, 2) for x in sen["spot_zaman"]]},
    }
