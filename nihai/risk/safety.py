"""
safety.py — Bot-düzeyi devre kesici (fat-finger), kaçak sinyal freni.

PDF Referansları:
- Madde 42 : Kaçak emir freni (dakikada/saatte max emir, sembol başına max açık)
- Madde 47 : Acil manuel müdahale hook'u (flatten-all yerine "sinyalleri durdur")

Sinyal-only sistemde "emir" yerine "sinyal akışı" frenleyici.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from threading import Lock

import numpy as np
import pandas as pd
from loguru import logger

from nihai.config import CONFIG


class CircuitBreaker:
    def __init__(self):
        self._lock = Lock()
        self._signal_times: deque[datetime] = deque()
        self._tripped: bool = False
        self._trip_reason: str = ""

    @property
    def tripped(self) -> bool:
        return self._tripped

    @property
    def trip_reason(self) -> str:
        return self._trip_reason

    def trip(self, reason: str) -> None:
        with self._lock:
            self._tripped = True
            self._trip_reason = reason
            logger.error(f"[safety] DEVRE KESİCİ TRİPLE — {reason}")

    def reset(self) -> None:
        with self._lock:
            self._tripped = False
            self._trip_reason = ""
            self._signal_times.clear()
            logger.info("[safety] devre kesici sıfırlandı")

    def can_emit(self) -> tuple[bool, str]:
        """Sinyal yayılabilir mi? İKİ AYRI mekanizma vardır ve karıştırılmamalıdır:

        - **Hız sınırı (Madde 42)** GEÇİCİDİR: pencere kendi kendini temizler, koşul 60 sn
          (ya da 1 saat) içinde kendiliğinden geçer. Bu yüzden MANDALLAMAZ — yalnız o
          çağrıyı reddeder.
        - **Devre kesici (Madde 47)** KALICIDIR: yalnız `trip()` kurar, yalnız `reset()`
          temizler. Operatörün bilinçli "sinyalleri durdur" kararıdır.

        Tur-50 öncesi hız sınırı da `_tripped`'i kuruyordu; geçici bir koşul kalıcı bir
        sonuç doğuruyor ve `reset()` hiçbir yerden çağrılmadığı için süreç ömrü boyunca
        MANDALLI kalıyordu. Canlı karar loglarında ölçüldü: 6 gerçek tetiklemeye karşı
        9.194 mandallı blok (%99,93)."""
        now = datetime.now()
        with self._lock:
            if self._tripped:
                return False, f"TRIPPED: {self._trip_reason}"
            # Pencereyi temizle
            cutoff = now - timedelta(hours=1)
            while self._signal_times and self._signal_times[0] < cutoff:
                self._signal_times.popleft()

            per_min = sum(1 for t in self._signal_times if t > now - timedelta(minutes=1))
            per_hr = len(self._signal_times)

            # Mandal YOK: pencere daraldığında sinyal kendiliğinden yeniden akar.
            if per_min >= CONFIG.safety.max_signals_per_minute:
                return False, f"RATE_LIMIT_MIN_{per_min}"
            if per_hr >= CONFIG.safety.max_signals_per_hour:
                return False, f"RATE_LIMIT_HOUR_{per_hr}"
        return True, "OK"

    def record_emit(self) -> None:
        with self._lock:
            self._signal_times.append(datetime.now())


# =====================================================================================
# Portföy VaR / CVaR (A3) — risk RAPORLAMA katmanı (sinyal-only; emir/boyut KISMAZ).
#
# İki bağımsız yöntem, ikisi de açık pozisyonların DAYANAK getirilerinden beslenir:
#   1) Tarihsel simülasyon  — geçmiş günlük portföy P&L dağılımının sol kuyruğu.
#   2) Monte Carlo          — getirilerden tahmin edilen ort/kovaryans ile çok-değişkenli
#                              normal örnekleme (korelasyonu korur).
# CVaR (beklenen kuyruk kaybı / expected shortfall) her ikisi için raporlanır.
#
# DÜRÜSTLÜK NOTU (docs/EDGE_FINDINGS.md ilkesi): VaR bir KESTİRİM değil, geçmiş
# oynaklığın özetidir. Normal varsayımı kuyruğu hafife alır; opsiyonlar delta ile
# DOĞRUSAL yaklaşıkdır (gamma/vega yok). Alfa iddiası taşımaz — yalnız maruziyet ölçer.
# =====================================================================================

# Güven seviyesi → sözlük anahtarı ("95"/"99")
def _lvl_key(level: float) -> str:
    return f"{level * 100:.0f}"


@dataclass
class VaRResult:
    """Tek yöntemin VaR/CVaR çıktısı (pozitif $ = beklenen KAYIP büyüklüğü)."""
    method: str
    horizon_days: int
    n_samples: int
    var: dict[str, float] = field(default_factory=dict)   # {"95": $, "99": $}
    cvar: dict[str, float] = field(default_factory=dict)
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "horizon_days": self.horizon_days,
            "n_samples": self.n_samples,
            "var": self.var,
            "cvar": self.cvar,
            "note": self.note,
        }


def _tail_var_cvar(pnl: np.ndarray, levels: Sequence[float], scale: float
                   ) -> tuple[dict[str, float], dict[str, float]]:
    """Bir P&L örnek dizisinin sol kuyruğundan VaR ve CVaR (her ikisi de pozitif $)."""
    var: dict[str, float] = {}
    cvar: dict[str, float] = {}
    for lv in levels:
        q = float(np.percentile(pnl, (1.0 - lv) * 100.0))   # kayıp kuyruğu kuantili (≤0 beklenir)
        var[_lvl_key(lv)] = max(0.0, -q * scale)
        tail = pnl[pnl <= q]
        es = float(tail.mean()) if tail.size else q
        cvar[_lvl_key(lv)] = max(0.0, -es * scale)
    return var, cvar


def historical_var(pnl_samples: Sequence[float], *, levels: Sequence[float] = (0.95, 0.99),
                   horizon_days: int = 1) -> VaRResult:
    """Tarihsel simülasyon VaR/CVaR. pnl_samples = 1-günlük portföy P&L ($) serisi."""
    # Tur-131 (BULGU-131-H10, Gemini 4. denetim): `x == x` yalnız NaN'ı süzüyordu; tek bir ±inf örnek yüzdeliği NaN'a
    # çevirip `max(0.0, nan)` = 0 → sonsuz kayıplı seri VaR **0 $** raporluyordu. Sonlu olmayan örnek ölçülemez:
    # VaR verilmez (0 uydurulmaz), notla bildirilir.
    ham = [float(x) for x in pnl_samples if x is not None and x == x]
    a = np.asarray([x for x in ham if math.isfinite(x)], dtype=float)
    if a.size != len(ham):
        return VaRResult("historical", horizon_days, int(a.size),
                         note=f"sonlu olmayan örnek ({len(ham) - a.size}) — VaR ölçülemedi")
    if a.size < 2:
        return VaRResult("historical", horizon_days, int(a.size),
                         note="yetersiz örnek (<2)")
    scale = math.sqrt(max(1, horizon_days))
    var, cvar = _tail_var_cvar(a, levels, scale)
    if not all(math.isfinite(v) for v in (*var.values(), *cvar.values())):
        return VaRResult("historical", horizon_days, int(a.size),
                         note="ölçeklenmiş VaR taşması (sonlu değil) — VaR ölçülemedi")
    return VaRResult("historical", horizon_days, int(a.size), var, cvar)


def monte_carlo_var(returns_matrix: Sequence[Sequence[float]] | np.ndarray,
                    exposures: Sequence[float] | np.ndarray, *,
                    levels: Sequence[float] = (0.95, 0.99), horizon_days: int = 1,
                    n_sims: int = 10000, seed: int | None = None) -> VaRResult:
    """Monte Carlo VaR/CVaR. returns_matrix: (T, K) varlık-bazlı günlük getiriler;
    exposures: (K,) işaretli $ maruziyet (LONG +, SHORT −). Getirilerden ort/kovaryans
    tahmin edilip çok-değişkenli normalden n_sims senaryo çekilir."""
    R = np.asarray(returns_matrix, dtype=float)
    w = np.asarray(exposures, dtype=float)
    if R.ndim != 2 or R.shape[0] < 2 or R.shape[1] == 0 or w.size != R.shape[1]:
        return VaRResult("monte_carlo", horizon_days, 0, note="geçersiz/yetersiz girdi")
    # Tur-130 (BULGU-130-61): `np.nanmean` NaN'ı süzüyordu ama `np.cov` süzmüyordu → tek NaN (ya da close=0 kaynaklı
    # inf) `multivariate_normal`ı "SVD did not converge" ile çökertiyordu. Sonlu olmayan GÜN (satır) atılır; ufuk ≤ 0
    # da (historical_var gibi) en az 1 güne sabitlenir.
    R = R[np.all(np.isfinite(R), axis=1)]
    if R.shape[0] < 2 or not np.all(np.isfinite(w)):
        return VaRResult("monte_carlo", horizon_days, 0, note="geçersiz/yetersiz girdi (sonlu olmayan değer)")
    h = max(1, int(horizon_days))
    mu = R.mean(axis=0)
    cov = np.atleast_2d(np.cov(R, rowvar=False))
    if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(cov))):
        return VaRResult("monte_carlo", horizon_days, 0,
                         note="ort/kovaryans sonlu değil (taşma) — VaR ölçülemedi")
    rng = np.random.default_rng(seed)
    try:
        sims = rng.multivariate_normal(mu * h, cov * h, size=n_sims)
    except Exception as e:
        return VaRResult("monte_carlo", horizon_days, 0, note=f"örnekleme hatası: {type(e).__name__}")
    pnl = sims @ w                       # horizon zaten ölçeklendi → scale=1
    if not np.all(np.isfinite(pnl)):
        return VaRResult("monte_carlo", horizon_days, 0,
                         note="simülasyon P&L sonlu değil (taşma) — VaR ölçülemedi")
    var, cvar = _tail_var_cvar(pnl, levels, scale=1.0)
    if not all(math.isfinite(v) for v in (*var.values(), *cvar.values())):
        return VaRResult("monte_carlo", horizon_days, int(n_sims),
                         note="ölçeklenmiş Monte Carlo VaR taşması — VaR ölçülemedi")
    return VaRResult("monte_carlo", horizon_days, int(n_sims), var, cvar)


def _position_exposure(pos, underlying_px: float) -> float:
    """İşaretli $ maruziyet. Hisse = yön·adet·fiyat; opsiyon = yön·delta·100·adet·dayanak
    (delta-DOĞRUSAL yaklaşık, greeks yoksa |delta|=0.5 varsayılır)."""
    sign = 1.0 if str(getattr(pos, "side", "LONG")).upper() == "LONG" else -1.0
    qty = float(getattr(pos, "quantity", 0) or 0)
    if getattr(pos, "asset_type", "stock") == "option":
        # Tur-127 (BULGU-127-1 yan etkisi): kontrat deltası TÜRDEN gelir (call +, put −) ve sahiplikle (side)
        # çarpılır. Eski yedek `0.5·side` yalnız put'lar yanlışlıkla side=SHORT açıldığı için doğru çıkıyordu;
        # uzun put artık side=LONG → yedek türden kurulmasa put boğa (+) sayılırdı.
        gk = getattr(pos, "greeks", None)
        tur = -1.0 if str(getattr(pos, "option_type", "c") or "c").lower() == "p" else 1.0
        delta = float(getattr(gk, "delta", 0.0)) if gk else 0.5 * tur
        return sign * delta * 100.0 * qty * underlying_px
    return sign * qty * underlying_px


def compute_portfolio_var(positions, provider, *, interval: str = "1d", lookback: int = 120,
                          levels: Sequence[float] = (0.95, 0.99), horizon_days: int = 1,
                          n_sims: int = 10000, seed: int | None = None) -> dict:
    """Açık pozisyonlardan portföy VaR/CVaR (tarihsel + Monte Carlo).

    Her pozisyonun DAYANAK günlük getirileri provider.get_bars(symbol, interval, lookback)
    ile çekilir, ortak tarih ekseninde hizalanır; işaretli $ maruziyetle çarpılıp portföy
    P&L dağılımı kurulur. Korelasyon otomatik korunur (aynı zaman ekseni)."""
    pos_list = list(positions or [])
    base = {
        "ok": False, "horizon_days": horizon_days, "levels": [_lvl_key(x) for x in levels],
        "portfolio_value": 0.0, "n_positions": len(pos_list),
        "historical": None, "monte_carlo": None, "exposures": [], "note": "",
    }
    if not pos_list:
        base["note"] = "açık pozisyon yok"
        return base

    series: dict[str, pd.Series] = {}    # symbol → TARİHLİ günlük getiri serisi
    last_px: dict[str, float] = {}
    atlanan: list[str] = []              # Tur-131: son fiyatı sonlu olmayan dayanaklar
    gunluk = str(interval).lower() in ("1d", "d", "day", "1day")
    for pos in pos_list:
        sym = getattr(pos, "symbol", None)
        if not sym or sym in series:
            continue
        try:
            df = provider.get_bars(sym, interval, lookback)
        except Exception as e:
            logger.debug(f"[var] {sym} bar alınamadı: {e}")
            df = None
        if df is None or getattr(df, "empty", True) or len(df) < 3:
            # Tur-134 (BULGU-134-Y33, Gemini 7. denetim): barı alınamayan dayanak `atlanan`a eklenmeden düşüyordu →
            # portföyün %98'i olan pozisyon kaybolsa bile `ok=True` + tek hisselik (eksik) VaR raporlanıyordu.
            atlanan.append(sym)
            continue
        close = df["close"].astype(float)
        rets = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        # Gemini 2. tur: tarih hizası karışık indekste (tz-aware UTC ↔ saat dilimsiz, 04:00 ↔ 00:00 etiketi,
        # yinelenen gün) ya TypeError atar ya ortak gün bulamaz → GÜN anahtarına indir, yineleneni at.
        # Tur-130 (BULGU-130-61, Gemini 3. denetim): saat dilimli 00:00 UTC günlük etiket ET'ye çevrilince BİR ÖNCEKİ
        # güne kayıyordu (2026-06-02 00:00Z → 06-01) — saat dilimsiz seriyle bir gün kaymış hizalamada aynı getirili
        # iki varlığın korelasyonu +1'den −1'e döndü, portföy VaR'ı 95,24 $ yerine 0 çıktı. Gün etiketi
        # `position_manager._gun_tarihleri` ile (00:00 UTC = düz tarih; 04/05:00 UTC = ET gece yarısı).
        if isinstance(rets.index, pd.DatetimeIndex) and gunluk:
            from nihai.risk.position_manager import _gun_tarihleri
            gunler = _gun_tarihleri(rets.index) if rets.index.tz is not None else None
            ix = pd.DatetimeIndex(gunler) if gunler is not None else rets.index.normalize()
            rets = pd.Series(rets.to_numpy(), index=ix.normalize())
            rets = rets[~rets.index.duplicated(keep="last")]
        elif isinstance(rets.index, pd.DatetimeIndex):
            # Tur-131 (BULGU-131-H10): gün içi aralıkta gün normalizasyonu her günün barlarını TEK getiriye
            # indiriyordu (1h → günde 1 örnek, son barın getirisi). Gün içi seride zaman damgası korunur (UTC'ye).
            ix = rets.index.tz_convert("UTC").tz_localize(None) if rets.index.tz is not None else rets.index
            rets = pd.Series(rets.to_numpy(), index=ix)
            rets = rets[~rets.index.duplicated(keep="last")]
        son = float(close.iloc[-1])
        if not (math.isfinite(son) and son > 0):
            # Tur-131 (BULGU-131-H10): NaN son fiyat maruziyeti NaN yapıp iki VaR'ı da sessizce bozuyordu.
            atlanan.append(sym)
            continue
        if rets.size >= 2:
            series[sym] = rets
            last_px[sym] = son
        else:
            atlanan.append(sym)        # Tur-134 (BULGU-134-Y33): getirisi ölçülemeyen dayanak da sessizce düşmez

    if atlanan:
        # Bir dayanak eksikken portföy VaR'ı eksik maruziyetle EKSİK ölçülür → rapor verilmez.
        base["note"] = f"verisi/son fiyatı alınamayan dayanak: {', '.join(atlanan)} — VaR ölçülemedi"
        base["atlanan"] = atlanan
        return base
    if not series:
        base["note"] = "dayanak getiri verisi alınamadı"
        return base

    # Tur-127 (BULGU-127-37): getiriler TARİHE göre (ortak günlerin kesişimi) hizalanır. Eskiden "en kısa
    # uzunlukta son gözlemler" konumsal hizasıydı — bir sembolde tek eksik gün (halt / veri boşluğu) o
    # sembolün tüm geçmişini bir gün kaydırıp korelasyonu (ve çeşitlendirme faydasını) bozuyordu.
    symbols = list(series.keys())
    hizali = pd.concat([series[s].rename(s) for s in symbols], axis=1, join="inner").dropna()
    if len(hizali) < 2:
        base["note"] = "ortak tarihli getiri yok (dayanaklar hizalanamadı)"
        return base
    R = hizali[symbols].to_numpy(dtype=float)                      # (ortak gün, K)

    exposures = []
    pv = 0.0
    for s in symbols:
        # Aynı dayanağa birden çok pozisyon varsa maruziyetleri topla
        exp = sum(_position_exposure(p, last_px[s])
                  for p in pos_list if getattr(p, "symbol", None) == s)
        exposures.append(exp)
        pv += abs(exp)
    w = np.asarray(exposures, dtype=float)
    if not np.isfinite(w).all():
        # Tur-134 (BULGU-134-Y33): NaN opsiyon deltası `ok=True, portfolio_value=nan` döndürüp `/api/var`ı HTTP 500'e
        # düşürüyordu. Maruziyeti ölçülemeyen pozisyon varken portföy VaR'ı raporlanmaz.
        kotu = [s for s, e in zip(symbols, exposures, strict=True) if not math.isfinite(float(e))]
        base["note"] = f"maruziyeti sonlu olmayan dayanak (delta/adet): {', '.join(kotu)} — VaR ölçülemedi"
        base["atlanan"] = kotu
        return base

    portfolio_pnl = R @ w                       # (ortak gün,) günlük portföy P&L ($)
    hist = historical_var(portfolio_pnl, levels=levels, horizon_days=horizon_days)
    mc = monte_carlo_var(R, w, levels=levels, horizon_days=horizon_days,
                         n_sims=n_sims, seed=seed)

    olculdu = bool(hist.var or mc.var)
    base.update({
        "ok": olculdu,
        "portfolio_value": round(pv, 2),
        "historical": hist.as_dict(),
        "monte_carlo": mc.as_dict(),
        "exposures": [{"symbol": s, "exposure": round(float(e), 2)}
                      for s, e in zip(symbols, exposures, strict=True)],
        "note": ("delta-doğrusal yaklaşık; normal kuyruğu hafife alabilir"
                 + ("" if gunluk else f"; getiriler {interval} BAR başına (ufuk = bar sayısı)"))
                if olculdu else (hist.note or mc.note or "VaR ölçülemedi"),
    })
    return base
