"""temettu.py — açık hisse pozisyonlarında nakit temettü muhasebesi (Madde 25, Tur-201).

Mimari PDF Madde 25: temettü/ex-div "veri akışında ve POZİSYON MUHASEBESİNDE otomatik düzeltilir (adjusted close)"; ex-temettü
günündeki fiyat düşüşü kayıp diye yorumlanmaz.

BULGU-201-1: gün içi barlar yalnız BÖLÜNME düzeltmelidir (Tur-91), pozisyon muhasebesi de yalnız bölünmeyi biliyordu (Tur-174).
Ex-gününü elde geçiren LONG temettü kadar zararı yazıp nakdi hiç almıyor, SHORT borçlu olduğu temettüyü kâr yazıyor, izleyen
stop da olmayan bir düşüşe yaklaşıyordu. Araştırma/backtest günlük barı temettü dahil (toplam getiri) olduğundan canlı defter
ölçülen kuraldan sistematik kötü görünüyordu. Ölçüm (canlı defter, 2026-06..12): 12 kapanışta 959 $; quant_trend'de 91 $.

Düzeltme: ex-günden sonraki İLK bar işlenmeden önce pozisyonun fiyat alanları hisse başı temettü D kadar AŞAĞI kaydırılır.
Gerçekleşen K/Z = çıkış − (giriş − D) → LONG temettüyü alır, SHORT öder; stop/hedef/tepe mesafeleri ve risk $ değişmez.
Bar sırasında uygulandığı için (duvar saatinde değil) kesinti telafisinde ex-gününden ÖNCE stoplanan pozisyona temettü
yazılmaz. `temettu_uygulanan` (state.json) aynı temettünün iki kez uygulanmasını önler. Backtest/ön-kayıt motorları
`PositionManager.temettuler`i doldurmaz → davranışları bit-denk (günlük barları zaten temettü dahildir).

Kapsam dışı: stopaj vergisi, ödeme günü gecikmesi, hisse temettüsü, bölünen şirket (spin-off), opsiyon pozisyonları. Defterdeki
`entry_price` bölünmede olduğu gibi DÜZELTİLMİŞ tabandır; ham dolum `TEMETTU_DUZELTME` karar satırından geri kurulur.
"""
from __future__ import annotations

import math
import time
from datetime import date, timedelta

from loguru import logger

from nihai.risk import bolunme

# Kaydırılan alanlar FİYAT düzeyleridir; `izleyen_mesafe` bir mesafe olduğundan kaymaz.
_FIYAT_ALANLARI = ("entry_price", "stop", "target", "last_mark", "entry_signal_price", "entry_decision_price",
                   "en_iyi_fiyat", "en_kotu_fiyat", "ilk_stop")
_TAKIPCI_FIYAT = ("high_water", "low_water", "current_price", "initial_stop")
_ONBELLEK: dict[str, tuple[float, list[tuple[date, float]]]] = {}
_REDDEDILEN: set[tuple[str, date, float]] = set()


def _pozitif(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def temettu_uygula(pos, tracker, gun: date, tutar: float) -> dict | None:
    """Tek pozisyona hisse başı `tutar` temettüyü uygula (yerinde). Uygulanmazsa None, uygulandıysa özet."""
    if getattr(pos, "asset_type", "stock") != "stock" or not _pozitif(tutar):
        return None
    if gun.isoformat() <= (getattr(pos, "temettu_uygulanan", "") or ""):
        return None
    hedefler = [(n, ad) for n, adlar in ((pos, _FIYAT_ALANLARI), (tracker, _TAKIPCI_FIYAT)) if n is not None
                for ad in adlar if _pozitif(getattr(n, ad, None))]
    if any(getattr(n, ad) <= tutar for n, ad in hedefler):
        # Fiyat düzeyini sıfırın altına iten "temettü" bozuk veridir (ya da tasfiye dağıtımı): uydurma taban yazma.
        # Gün "uygulandı" diye İŞARETLENMEZ (sağlayıcı düzeltirse sonraki bar uygular); uyarı bir kez yazılır.
        if (pos.symbol, gun, tutar) not in _REDDEDILEN:
            _REDDEDILEN.add((pos.symbol, gun, tutar))
            logger.error(f"[temettu] {pos.symbol} {gun}: hisse başı {tutar:g} $ fiyat düzeyinden büyük — uygulanmadı")
        return None
    pos.temettu_uygulanan = gun.isoformat()
    for n, ad in hedefler:
        setattr(n, ad, float(getattr(n, ad)) - float(tutar))
    isaret = 1 if pos.side == "LONG" else -1
    return {"symbol": pos.symbol, "tarih": gun.isoformat(), "tutar": float(tutar), "adet": int(pos.quantity),
            "nakit": round(isaret * float(tutar) * abs(int(pos.quantity)), 2)}


def vadesi_gelenler(pos, tracker, bar_gunu: date, liste) -> list[dict]:
    """`bar_gunu` barı işlenmeden önce: giriş günü < ex-gün ≤ bar günü olan, uygulanmamış temettüleri sırayla uygula."""
    giris = bolunme._gun(pos.entry_time)
    if giris is None:
        return []
    return [o for gun, tutar in sorted(liste or []) if giris < gun <= bar_gunu
            for o in [temettu_uygula(pos, tracker, gun, tutar)] if o]


def gunluk_barlar_temettulu() -> bool:
    """Sağlayıcının GÜNLÜK barı temettü dahil düzeltilmiş mi (Alpaca kipi `ALPACA_HIST_ADJUSTMENT`; yfinance hep öyle)."""
    from nihai.data.alpaca_provider import _adjustment
    return _adjustment() in ("all", "dividend")


def duzeltmeyi_geri_al(df, gunler: list[date], liste, bugun: date):
    """Temettü düzeltmeli günlük OHLC'yi pozisyonun tabanına (yalnız bölünme düzeltmeli) çevir (Tur-204, BULGU-204-13).

    Geriye dönük düzeltme ex-günden önceki barları (ham − D)/ham ile çarpar. En yeni ex-günden geriye gidilir: ex'ten
    önceki son barın düzeltilmiş kapanışı x = ham − D olduğundan çarpan (x + D)/x'tir. Girdi değiştirilmez."""
    kolonlar = [k for k in ("open", "high", "low", "close") if k in df.columns]
    gecerli = [(g, t) for g, t in sorted(liste or [], reverse=True) if g <= bugun and _pozitif(t)]
    if not gecerli or "close" not in kolonlar:
        return df
    df = df.copy()
    df[kolonlar] = df[kolonlar].astype(float)
    konum = [df.columns.get_loc(k) for k in kolonlar]
    for ex, tutar in gecerli:
        once = [i for i, g in enumerate(gunler) if g < ex]
        if not once:
            continue
        x = float(df["close"].iloc[once[-1]])
        if _pozitif(x):
            df.iloc[once, konum] = df.iloc[once, konum].to_numpy() * ((x + tutar) / x)
    return df


def kurumsal_takvim(pozisyonlar, bugun: date) -> tuple[dict, dict]:
    """Önceki bir günde açılmış hisse pozisyonlarının (bölünmeler, temettüler) takvimi — AĞ: kilit dışında çağrılır.

    Bugün açılan pozisyonu hiçbir kurumsal işlem etkilemez → onlar için istek atılmaz. Okuma hatası boş takvimdir."""
    semboller = sorted({p.symbol.upper() for p in pozisyonlar if getattr(p, "asset_type", "stock") == "stock"
                        and (g := bolunme._gun(p.entry_time)) is not None and g < bugun})
    if not semboller:
        return {}, {}
    try:
        bol = bolunme.bolunmeler_toplu(semboller, bugun)
        return bol, temettuler_toplu(semboller, bugun, bol)
    except Exception as e:   # noqa: BLE001 — muhasebe takvimi işlemi durduramaz
        logger.warning(f"[temettu] kurumsal işlem takvimi okunamadı ({', '.join(semboller)}): {e}")
        return {}, {}


def _alpaca(semboller: list[str], bugun: date) -> dict[str, list[tuple[date, float]]] | None:
    """Alpaca nakit temettüleri (ilan edilen ham oran): {sembol: [(ex, $/hisse), ...]}. Ulaşılamazsa None."""
    try:
        istemci = bolunme._alpaca_istemci()
        if istemci is None:
            return None
        from alpaca.data.enums import CorporateActionsType
        from alpaca.data.requests import CorporateActionsRequest

        from nihai.data.alpaca_provider import _to_alpaca_symbol
        harita = {_to_alpaca_symbol(s): s for s in semboller}
        yanit = istemci.get_corporate_actions(CorporateActionsRequest(
            symbols=list(harita), types=[CorporateActionsType.CASH_DIVIDEND],
            start=bugun - timedelta(days=bolunme.ALPACA_GERI_GUN), end=bugun + timedelta(days=30)))
    except Exception as e:   # noqa: BLE001 — ağ/anahtar/sürüm: yedeğe düş
        logger.debug(f"[temettu] Alpaca okunamadı: {e}")
        return None
    veri = getattr(yanit, "data", yanit)
    out: dict[str, list[tuple[date, float]]] = {s: [] for s in semboller}
    for kayitlar in (veri.values() if isinstance(veri, dict) else []):
        for k in kayitlar or []:
            hedef = harita.get(str(getattr(k, "symbol", "") or "").upper())
            ex = bolunme._gun(getattr(k, "ex_date", None))
            tutar = getattr(k, "rate", None)
            if hedef and ex and isinstance(tutar, (int, float)) and _pozitif(tutar):
                out[hedef].append((ex, float(tutar)))
    return out


def _yfinance(symbol: str) -> list[tuple[date, float]] | None:
    """Yedek: yfinance temettüleri (bugünkü bölünme tabanına ZATEN düzeltilmiş). Okunamazsa None."""
    try:
        import yfinance as yf
        s = yf.Ticker(symbol).dividends
        return [(t.date(), float(v)) for t, v in s.items() if _pozitif(float(v))]
    except Exception as e:   # noqa: BLE001 — ağ/sağlayıcı hatası: ölçülemedi
        logger.debug(f"[temettu] {symbol} yfinance okunamadı: {e}")
        return None


def temettuler_toplu(semboller: list[str], bugun: date,
                     bolunmeler: dict[str, list[tuple[date, float]]] | None = None) -> dict[str, list[tuple[date, float]]]:
    """Sembollerin temettüleri, BUGÜNKÜ bölünme tabanında; aynı ex-günün olağan + özel temettüsü toplanır.

    Pozisyon bölünmeden sonra güncel tabandadır → ex-günden SONRA (en geç bugün) bölünen hissenin ham oranı bölünme
    oranına bölünür. Okunamayan sembol sözlükte YER ALMAZ (önbelleklenmez, çağıran eski bilgisini korur)."""
    simdi = time.monotonic()
    sonuc: dict[str, list[tuple[date, float]]] = {}
    eksik = []
    for s in sorted({x.upper() for x in semboller}):
        hit = _ONBELLEK.get(s)
        if hit and simdi - hit[0] < bolunme.ONBELLEK_SN:
            sonuc[s] = hit[1]
        else:
            eksik.append(s)
    if not eksik:
        return sonuc
    alp = _alpaca(eksik, bugun)
    for s in eksik:
        ham = alp.get(s, []) if alp is not None else _yfinance(s)
        if ham is None:
            continue
        gunluk: dict[date, float] = {}
        for ex, tutar in ham:
            if alp is not None:
                for gun, oran in (bolunmeler or {}).get(s, []):
                    if ex < gun <= bugun:
                        tutar /= oran
            gunluk[ex] = gunluk.get(ex, 0.0) + tutar
        sonuc[s] = sorted(gunluk.items())
        _ONBELLEK[s] = (simdi, sonuc[s])
    return sonuc
