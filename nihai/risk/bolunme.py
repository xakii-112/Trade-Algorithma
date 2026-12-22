"""bolunme.py — açık hisse pozisyonlarında hisse bölünmesi düzeltmesi (Madde 25, Tur-174; kaynak/sıra Tur-175).

Mimari PDF Madde 25: "Split, temettü/ex-div ve birleşme/spin-off'lar veri akışında ve POZİSYON MUHASEBESİNDE otomatik
düzeltilir (adjusted close) … Kritik Risk: 2'ye 1 bölünmede fiyatın yarıya inmesi stop'u tetikleyebilir."

BULGU-174-1: veri akışı düzeltilmişti (Alpaca `adjustment=all`, gün içinde `split` — Tur-91), pozisyon muhasebesi DEĞİL.
Gün içi barlar her çekimde GÜNCEL bölünme tabanına göre geriye dönük düzeltilir; bölünme gününden itibaren çekilen her bar
(imleç telafisi dahil) yeni tabandadır, açık pozisyonun giriş/stop/hedef/izleyen mesafesi ise eski tabanda kalıyordu → 2:1
bölünmede LONG pozisyonun stop'u ilk barda delinir, deftere ≈ −%50 sahte zarar yazılır (SHORT'ta hedef sahte vurulur).
Bugüne kadar defterde böyle bir kapanış yok (|getiri| > %25 olan işlem 0) — kusur gizliydi.

Düzeltme: bölünme tarihi pozisyonun giriş gününden SONRA ve bugünden önce/bugün ise fiyat alanları orana bölünür, adet
orana çarpılır (kesir aşağı yuvarlanır, nakit karşılığı modellenmez) ve uygulanan bölünme pozisyonda işaretlenir
(`bolunme_uygulanan`, state.json'da kalıcı → yeniden başlatmada iki kez uygulanmaz). Maliyet tabanı korunur
(giriş × adet değişmez), dolayısıyla gerçekleşen PnL bölünmeden bağımsızdır. Opsiyon pozisyonları kapsam dışı (OCC
sözleşme teslimatını ayrıca düzeltir).
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from datetime import date, datetime

from loguru import logger

# Bölünme oranı = yeni hisse / eski hisse (2:1 → 2,0; 1:10 ters bölünme → 0,1). yfinance `Ticker.splits` aynı tanımı kullanır.
_FIYAT_ALANLARI = ("entry_price", "stop", "target", "last_mark", "entry_signal_price", "entry_decision_price",
                   "izleyen_mesafe", "en_iyi_fiyat", "en_kotu_fiyat", "ilk_stop")
_TAKIPCI_FIYAT = ("high_water", "low_water", "current_price", "initial_stop")
_ONBELLEK: dict[str, tuple[float, tuple[date, float] | None]] = {}
ONBELLEK_SN = 3600.0


def _gun(t) -> date | None:
    if isinstance(t, datetime):
        return t.date()
    if isinstance(t, date):
        return t
    return None


def son_bolunme(symbol: str) -> tuple[date, float] | None:
    """yfinance'ten sembolün SON bölünmesi (tarih ET günü, oran). Okunamazsa None; başarılı okuma 1 saat önbelleklenir,
    hata önbelleklenmez (sonraki tur yeniden dener)."""
    sym = symbol.upper()
    hit = _ONBELLEK.get(sym)
    if hit and time.monotonic() - hit[0] < ONBELLEK_SN:
        return hit[1]
    try:
        import yfinance as yf
        s = yf.Ticker(sym).splits
    except Exception as e:   # noqa: BLE001 — ağ/sağlayıcı hatası: ölçülemedi
        _ONBELLEK.pop(sym, None)
        logger.debug(f"[bolunme] {sym} okunamadı: {e}")
        return None
    sonuc: tuple[date, float] | None = None
    if s is not None and len(s):
        idx = s.index[-1]
        try:
            gun = (idx.tz_convert("America/New_York") if getattr(idx, "tzinfo", None) else idx).date()
            oran = float(s.iloc[-1])
            if math.isfinite(oran) and oran > 0 and abs(oran - 1.0) > 1e-9:
                sonuc = (gun, oran)
        except (AttributeError, TypeError, ValueError):
            sonuc = None
    _ONBELLEK[sym] = (time.monotonic(), sonuc)
    return sonuc


def bolunme_uygula(pos, tracker, gun: date, oran: float) -> dict | None:
    """Tek pozisyona bölünmeyi uygula (yerinde). Uygulanmazsa None; uygulandıysa özet sözlüğü."""
    if getattr(pos, "asset_type", "stock") != "stock":
        return None
    if isinstance(oran, bool):
        return None
    try:
        oran = float(oran)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(oran) and oran > 0) or abs(oran - 1.0) <= 1e-9:
        return None
    if getattr(pos, "bolunme_uygulanan", "") == gun.isoformat():
        return None
    eski_adet = int(pos.quantity)
    yeni = eski_adet * oran
    yeni_adet = int(round(yeni)) if abs(yeni - round(yeni)) < 1e-6 else int(math.floor(yeni))
    if yeni_adet <= 0:
        # Tur-185 (13Y-5): ters bölünmede < 1 hisse kalırsa `quantity=0` zombi pozisyon yerine nakit-tasfiye işaretlenir
        # (entry_price ve quantity korunur ki PositionManager._close gerçek maliyet/PnL tabanıyla kapatsın).
        pos.bolunme_uygulanan = gun.isoformat()
        return {"symbol": pos.symbol, "tarih": gun.isoformat(), "oran": oran, "adet": (eski_adet, 0),
                "kesir": round(yeni, 6), "tasfiye": True}
    for ad in _FIYAT_ALANLARI:
        v = getattr(pos, ad, None)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and v:
            setattr(pos, ad, float(v) / oran)
    pos.quantity = yeni_adet
    adv_v = getattr(pos, "adv_shares", None)
    if isinstance(adv_v, (int, float)) and not isinstance(adv_v, bool) and math.isfinite(float(adv_v)) and adv_v:
        pos.adv_shares = float(adv_v) * oran
    if tracker is not None:
        for ad in _TAKIPCI_FIYAT:
            v = getattr(tracker, ad, None)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and v:
                setattr(tracker, ad, float(v) / oran)
    pos.bolunme_uygulanan = gun.isoformat()
    return {"symbol": pos.symbol, "tarih": gun.isoformat(), "oran": oran, "adet": (eski_adet, yeni_adet),
            "kesir": round(yeni - yeni_adet, 6)}


def _liste(b) -> list[tuple[date, float]]:
    """`getir` sonucunu sıralı (tarih, oran) listesine çevir: None → [], tek demet → [demet] (Tur-174 sözleşmesi)."""
    if not b:
        return []
    if isinstance(b, tuple) and len(b) == 2 and isinstance(b[0], date):
        return [b]
    return sorted(b)


def acik_pozisyon_bolunmeleri(pmgr, bugun: date, getir: Callable[[str], object] = son_bolunme) -> list[dict]:
    """Açık hisse pozisyonlarından girişinden SONRA ve en geç bugün bölünmüş, henüz düzeltilmemiş olanları düzelt.

    `getir(sembol)` tek bir (tarih, oran) ya da bunların LİSTESİNİ döndürür. Tur-175 (BULGU-175-2): yalnız "son" bölünmeye
    bakılınca, gelecek tarihli bir duyuru (Alpaca ex-tarihten önce yayınlar) geçmişte kalmış uygulanmamış bir bölünmeyi
    gizlerdi ve pozisyon ömründe iki bölünme olursa ilki atlanırdı. Artık uygun olanların HEPSİ tarih sırasıyla uygulanır
    (giriş günü < bölünme günü ≤ bugün ve son uygulanandan sonra). `getir` ağ çağrısıdır; çağıran onu kilit DIŞINDA
    çalıştırmak isterse sonuçları önceden toplayıp `getir=sozluk.get` olarak geçebilir."""
    bugun = bugun.date() if isinstance(bugun, datetime) else bugun
    uygulanan: list[dict] = []
    for pos in list(pmgr.portfolio.open_positions):
        if getattr(pos, "asset_type", "stock") != "stock":
            continue
        giris = _gun(pos.entry_time)
        if giris is None:
            continue
        son = getattr(pos, "bolunme_uygulanan", "") or ""
        tracker = pmgr._trackers.get(pmgr._key(pos)) if hasattr(pmgr, "_trackers") else None
        ham_liste = getir(pos.symbol)
        if not ham_liste and pos.symbol != pos.symbol.upper():
            ham_liste = getir(pos.symbol.upper())
        for gun_raw, oran in _liste(ham_liste):
            gun = gun_raw.date() if isinstance(gun_raw, datetime) else gun_raw
            if not (giris < gun <= bugun) or (son and gun.isoformat() <= son):
                continue
            ozet = bolunme_uygula(pos, tracker, gun, oran)
            if ozet:
                uygulanan.append(ozet)
                son = gun.isoformat()
                if ozet.get("tasfiye"):
                    if callable(getattr(pmgr, "_close", None)):
                        mark = getattr(pos, "last_mark", None)
                        px = (float(mark) if isinstance(mark, (int, float)) and not isinstance(mark, bool)
                              and math.isfinite(float(mark)) and float(mark) > 0 else float(pos.entry_price))
                        if math.isfinite(px) and px > 0:
                            pmgr._close(pos, px, "REVERSE_SPLIT_CASH_IN_LIEU",
                                        datetime.combine(gun, datetime.min.time()))
                    elif hasattr(pmgr, "portfolio") and hasattr(pmgr.portfolio, "open_positions"):
                        try:
                            pmgr.portfolio.open_positions.remove(pos)
                        except ValueError:
                            pass
                    break
    return uygulanan


# ---------------------------------------------------------------------------
# Tur-175 (BULGU-175-1): birincil kaynak Alpaca kurumsal aksiyonları
# ---------------------------------------------------------------------------
# yfinance bir bölünmeyi ancak gerçekleştikten sonra listeler ve 1 saat önbelleklenir → bölünme gününün ilk dakikalarında
# sağlayıcının bar tabanı değiştiği hâlde pozisyon eski tabanda kalabiliyordu (Tur-174 açık kalemi). Alpaca kurumsal aksiyon
# duyuruları ex-tarihle (`ex_date`) birlikte ÖNCEDEN yayınlanır ve bar düzeltmesini yapan sağlayıcının kendisidir (aynı
# kaynak → aynı an). Ölçüldü: SNDK ex_date 2026-11-20, new_rate/old_rate = 8 (yfinance ile aynı); NVDA 2024-06-10 ×10,
# AVGO 2024-07-15 ×10. Alpaca okunamazsa (anahtar yok/hata) yfinance yedeğine düşülür.
_TUM_ONBELLEK: dict[str, tuple[float, list[tuple[date, float]]]] = {}


def tum_bolunmeler(symbol: str) -> list[tuple[date, float]] | None:
    """Sembolün TÜM bölünme geçmişi (yfinance; tarih ET günü, oran). Okunamazsa None (boş liste = bölünme yok);
    başarılı okuma 1 saat önbelleklenir. Rapor yolu içindir (Tur-202, BULGU-202-20)."""
    sym = symbol.upper()
    hit = _TUM_ONBELLEK.get(sym)
    if hit and time.monotonic() - hit[0] < ONBELLEK_SN:
        return hit[1]
    try:
        import yfinance as yf
        s = yf.Ticker(sym).splits
        liste = [((t.tz_convert("America/New_York") if t.tzinfo else t).date(), float(v)) for t, v in s.items()]
    except Exception as e:   # noqa: BLE001 — ağ/sağlayıcı hatası: ölçülemedi
        logger.debug(f"[bolunme] {sym} geçmişi okunamadı: {e}")
        return None
    liste = [(g, v) for g, v in liste if math.isfinite(v) and v > 0]
    _TUM_ONBELLEK[sym] = (time.monotonic(), liste)
    return liste


ALPACA_GERI_GUN = 400
_TOPLU_ONBELLEK: dict[str, tuple[float, list[tuple[date, float]]]] = {}


def _alpaca_istemci():
    import os
    key, sec = os.getenv("ALPACA_API_KEY", ""), os.getenv("ALPACA_SECRET_KEY", "")
    if not key or not sec:
        return None
    from alpaca.data.historical.corporate_actions import CorporateActionsClient
    return CorporateActionsClient(key, sec)


def _alpaca_bolunmeleri(semboller: list[str], bugun: date) -> dict[str, list[tuple[date, float]]] | None:
    """Alpaca'dan ileri/ters bölünmeler: {sembol: [(ex_date, new_rate/old_rate), ...]}. Ulaşılamazsa None."""
    try:
        istemci = _alpaca_istemci()
        if istemci is None:
            return None
        from datetime import timedelta

        from alpaca.data.enums import CorporateActionsType
        from alpaca.data.requests import CorporateActionsRequest

        from nihai.data.alpaca_provider import _to_alpaca_symbol

        semboller_u = [str(s).upper() for s in semboller]
        alp_harita = {_to_alpaca_symbol(s): s for s in semboller_u}
        yanit = istemci.get_corporate_actions(CorporateActionsRequest(
            symbols=list(alp_harita), types=[CorporateActionsType.FORWARD_SPLIT, CorporateActionsType.REVERSE_SPLIT],
            start=bugun - timedelta(days=ALPACA_GERI_GUN), end=bugun + timedelta(days=30)))
    except Exception as e:   # noqa: BLE001 — ağ/anahtar/sürüm: yedeğe düş
        logger.debug(f"[bolunme] Alpaca kurumsal aksiyon okunamadı: {e}")
        return None
    veri = getattr(yanit, "data", yanit)
    out: dict[str, list[tuple[date, float]]] = {s: [] for s in semboller_u}
    for kayitlar in (veri.values() if isinstance(veri, dict) else []):
        for k in kayitlar or []:
            sym = str(getattr(k, "symbol", "") or "").upper()
            hedef = alp_harita.get(sym, sym if sym in out else "")
            ex_raw = getattr(k, "ex_date", None)
            ex = ex_raw.date() if isinstance(ex_raw, datetime) else ex_raw
            try:
                oran = float(getattr(k, "new_rate", "nan")) / float(getattr(k, "old_rate", "nan"))
            except (TypeError, ValueError, ZeroDivisionError):
                continue
            if hedef in out and isinstance(ex, date) and math.isfinite(oran) and oran > 0 and abs(oran - 1.0) > 1e-9:
                out[hedef].append((ex, oran))
    return {s: sorted(set(v)) for s, v in out.items()}


def bolunmeler_toplu(semboller: list[str], bugun: date) -> dict[str, list[tuple[date, float]]]:
    """Sembollerin bölünme listeleri — önce Alpaca (tek toplu istek), olmazsa sembol başına yfinance. Başarılı okuma
    1 saat önbelleklenir; okunamayan sembol [] döner ve önbelleklenmez."""
    simdi = time.monotonic()
    sonuc: dict[str, list[tuple[date, float]]] = {}
    eksik = []
    for s in sorted({x.upper() for x in semboller}):
        hit = _TOPLU_ONBELLEK.get(s)
        if hit and simdi - hit[0] < ONBELLEK_SN:
            sonuc[s] = hit[1]
        else:
            eksik.append(s)
    if eksik:
        alp = _alpaca_bolunmeleri(eksik, bugun)
        for s in eksik:
            if alp is not None:
                liste = alp.get(s, [])
            else:
                yf_son = son_bolunme(s)
                if yf_son is None and s not in _ONBELLEK:
                    sonuc[s] = []                                   # okunamadı → önbelleğe yazma
                    continue
                liste = [yf_son] if yf_son else []
            _TOPLU_ONBELLEK[s] = (simdi, liste)
            sonuc[s] = liste
    return sonuc


def bolunme_adaylari(pmgr) -> list[str]:
    """Bölünme denetimi gereken semboller (açık hisse pozisyonları)."""
    return sorted({p.symbol for p in list(pmgr.portfolio.open_positions) if getattr(p, "asset_type", "stock") == "stock"})
