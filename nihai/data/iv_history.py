"""
iv_history.py — Günlük ATM IV cache + rolling IV Rank.

PDF Referansları:
- Madde 16 : IV Rank / Percentile (gerçek hesaplama)

yfinance opsiyon tarihsel IV vermiyor. Bu modül her gün ATM call IV'sini (`estimate_atm_iv`; hedef
~DTE vadesi, ATM'ye en yakın call, Avrupa BS, q=0 — Tur-170 düzeltmesi: eskiden "straddle" yazıyordu)
data/iv_history/<SYM>.csv'ye ekler; zamanla 52w rolling oluşur.

Backfill stratejisi: Sıfırdan başlandığında ilk 30+ iş günü "LOW_CONFIDENCE" rank
döner; 100+ gün sonra "PARTIAL"; 252+ gün (~52w) sonra "OK". Polygon hesabı
varsa backfill scripti ile geriye dönük tarihsel IV serisi de doldurulabilir.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from nihai.config import DATA_DIR
from nihai.data.yol_guvenligi import guvenli_sembol

IV_HIST_DIR = DATA_DIR / "iv_history"
IV_HIST_DIR.mkdir(parents=True, exist_ok=True)

ROLLING_WINDOW_DAYS = 252      # ~52 hafta trading day
MIN_DAYS_OK = 100
MIN_DAYS_PARTIAL = 30

# Tur-170 (BULGU-170-1): satırın KAYNAĞI. Dosya iki ayrı ölçümü aynı sütunda biriktiriyordu — DoltHub
# `iv_current` (backfill, `research.backfill_iv_history`) ve canlı yfinance ATM call IV'si
# (`append_iv_today`). Aynı günde ölçüldüğü 10.828 sembol-günde oran yf/dolt ortanca 0,9954 ama p10/p90
# 0,86/1,353 (ortanca |log| 0,0732) → iki kaynağı tek 252 günlük min/max penceresine karıştırmak rank'i
# kaynak dağılımına bağlıyordu. Etiket İLERİYE dönüktür; eski (etiketsiz) satırlar "bilinmiyor" sayılır.
KAYNAK_CANLI = "yf_atm"
KAYNAK_DOLT = "dolt"
KAYNAK_BILINMIYOR = "bilinmiyor"


def _path(symbol: str) -> Path:
    # Tur-131 (BULGU-131-K5): sembol yol bileşeni olmadan önce doğrulanır (yol geçişi → ValueError).
    return IV_HIST_DIR / f"{guvenli_sembol(symbol)}.csv"


@dataclass
class IVRankResult:
    iv_rank: float            # 0-100
    confidence: str           # OK | PARTIAL | LOW_CONFIDENCE | NO_HISTORY | NO_RANGE
    sample_size: int
    # ÖLÇÜLDÜ mü, yoksa 50.0 UYDURULDU mu? Ölçüm yokluğunda dönen 50.0 gerçek bir rank'ten
    # ayırt edilemiyordu ve `strategy.signal_quality_score`'un [30,50] bandının TAM İÇİNDE
    # kalıyordu → IV geçmişi olmayan her sinyal +0.5 bonusu KOŞULSUZ aldı (ölçüm yokluğu
    # ödüllendirildi). Skorlama yoluna giren her tüketici bu bayrağı sormalı.
    # Varsayılan False = güvenli yön (bonusu hak etmeden verme).
    measured: bool = False
    # Tur-170 (BULGU-170-1): rank penceresindeki satırların kaynakları (sıralı; etiketsiz → "bilinmiyor")
    # ve karışıklık hükmü: True = en az iki BİLİNEN kaynak · False = tek bilinen kaynak, etiketsiz satır yok ·
    # None = ÖLÇÜLEMEDİ (etiketsiz satır var ve bilinen kaynak en fazla bir). Ölçüm yokluğu "karışık değil"
    # diye raporlanmaz (Tur-31/33).
    kaynaklar: tuple[str, ...] = ()
    kaynak_karisik: bool | None = None


def _kaynak_ozeti(df: pd.DataFrame) -> tuple[tuple[str, ...], bool | None]:
    """Penceredeki satırların kaynak kümesi + karışıklık hükmü (bkz. `IVRankResult.kaynak_karisik`)."""
    if df.empty:
        return (), None
    if "kaynak" in df.columns:
        k = df["kaynak"].astype("string").str.strip()
        k = k.mask(k.isna() | (k == ""), KAYNAK_BILINMIYOR)
    else:
        k = pd.Series([KAYNAK_BILINMIYOR] * len(df), index=df.index, dtype="string")
    kume = tuple(sorted({str(x) for x in k}))
    bilinen = [x for x in kume if x != KAYNAK_BILINMIYOR]
    if len(bilinen) >= 2:
        return kume, True
    if KAYNAK_BILINMIYOR in kume:
        return kume, None
    return kume, False


def _oku_veya_kenara_al(p: Path, symbol: str) -> pd.DataFrame | None:
    """Var olan IV dosyasını yazmadan önce oku.

    Tur-171 (BULGU-171-1): `pd.read_csv` boş/bozuk dosyada istisna atıyor, `main.scan_symbol` onu debug'da yutuyordu →
    sembol bir daha HİÇ satır alamıyordu (`XOM.csv` 2026-09-17 20:16'daki çift kayıtçı olayından beri 0 bayt). Artık:
    0 bayt → yeni dosya gibi (kaybedilecek veri yok) · ayrıştırılamayan ya da `date`/`iv` sütunu olmayan dosya
    `<SYM>.csv.bozuk-<zaman>` adıyla KENARA alınır (silinmez) ve uyarı loglanır · geçici G/Ç hatası (OneDrive kilidi,
    izin) KENARA ALMAZ, yükselir — sağlam bir dosya geçici bir kilit yüzünden karantinaya düşmesin."""
    if p.stat().st_size == 0:
        logger.warning(f"[ivhist] {symbol}: IV geçmişi 0 bayt → yeni dosya olarak yeniden başlıyor")
        return None
    try:
        df = pd.read_csv(p)
        if {"date", "iv"} <= set(df.columns):
            return df
        neden = f"sütunlar {list(df.columns)}"
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as e:
        neden = f"{type(e).__name__}: {e}"
    hedef = p.with_name(f"{p.name}.bozuk-{datetime.now():%Y%m%d-%H%M%S}")
    p.replace(hedef)
    logger.warning(f"[ivhist] {symbol}: okunamayan IV geçmişi kenara alındı → {hedef.name} ({neden})")
    return None


def append_iv_today(symbol: str, atm_iv: float, kaynak: str = KAYNAK_CANLI) -> None:
    """Bugünün ATM IV'sini cache'e ekle (idempotent — aynı gün üst üste yazılır).

    Tur-170: satır `kaynak` etiketiyle yazılır (varsayılan canlı yfinance ATM call IV'si). Aynı günün
    satırı ezilirken etiketi de güncellenir — değer artık o kaynaktandır."""
    try:
        _iv = float(atm_iv)
    except (TypeError, ValueError):
        return
    # Tur-131 (BULGU-131-Y8, Gemini 4. denetim): `nan <= 0` False → NaN IV CSV'ye yazılıyordu.
    # Tur-185 (13O-1): `_iv` (float) dönüşümü üstte yapılmasına rağmen ham `atm_iv` karşılaştırılıyordu (`"0.25"` str → TypeError).
    if not np.isfinite(_iv) or _iv <= 0 or _iv > 5.0:        # absürt değerleri at
        logger.debug(f"[ivhist] gecersiz IV {symbol}: {atm_iv}")
        return
    p = _path(symbol)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Tur-127 (BULGU-127-34): IV gününün anahtarı ET tarihidir (yerel TR tarihi seans sonrası bir gün ileri).
    from nihai.atomic_io import atomic_write_text, dosya_kilidi
    from nihai.data.market_calendar import now_et_naive
    today_iso = now_et_naive().date().isoformat()
    with dosya_kilidi(p):
        df_eski = _oku_veya_kenara_al(p, symbol) if p.exists() else None
        if df_eski is not None:
            df = df_eski
            if "kaynak" not in df.columns:
                df["kaynak"] = pd.Series([pd.NA] * len(df), dtype="object")   # eski satırlar etiketsiz KALIR
            if (df["date"] == today_iso).any():
                df.loc[df["date"] == today_iso, "iv"] = _iv
                df.loc[df["date"] == today_iso, "kaynak"] = kaynak
            else:
                df = pd.concat([df, pd.DataFrame([{"date": today_iso, "iv": _iv, "kaynak": kaynak}])],
                               ignore_index=True)
        else:
            df = pd.DataFrame([{"date": today_iso, "iv": _iv, "kaynak": kaynak}])
        df.sort_values("date", inplace=True)
        # Atomik: yarım yazılmış CSV, 52 haftalık IV geçmişini bir sonraki okumada sessizce kaybettirirdi.
        atomic_write_text(p, df.to_csv(index=False), newline="")


def get_iv_rank(symbol: str, current_iv: float) -> IVRankResult:
    """Persistent cache üzerinden rolling 52w IV rank hesapla."""
    p = _path(symbol)
    if not p.exists():
        return IVRankResult(50.0, "NO_HISTORY", 0)
    try:
        df = pd.read_csv(p)
    except Exception as e:
        logger.debug(f"[ivhist] CSV okuma hatasi {symbol}: {e}")
        return IVRankResult(50.0, "NO_HISTORY", 0)
    # Tur-185 (13O-1): eksik sütunlu CSV `KeyError` atmadan NO_HISTORY döner ve tarih sırasıyla kırpar.
    if not {"date", "iv"} <= set(df.columns):
        return IVRankResult(50.0, "NO_HISTORY", 0)
    # Tur-128 (BULGU-128-64, Gemini 3. tur): yalnız KARAR GÜNÜNE KADARKİ geçmiş — replay/izole koşu üretim dosyasını
    # kopyalar ve `tail(252)` geçmiş bir tarihte gelecek ayların IV uçlarını okuyordu (look-ahead). Canlıda bugün
    # dosyanın son günüdür → bit-denk. Ölçülemeyen güncel IV rank uydurmaz.
    from nihai.data.market_calendar import now_et_naive
    # Tur-203 (BULGU-203-4): "52 hafta" SATIR sayıyordu → seyrek geçmişli sembolde pencere yıllara uzanıyordu
    # (CRH 2.351 gün: rank 77 ↔ son 365 günde 99). Önce takvim, sonra satır sınırı.
    df = df[df["date"].astype(str) <= now_et_naive().date().isoformat()].sort_values("date")
    gun = pd.to_datetime(df["date"], errors="coerce")
    df = df[gun >= gun.max() - timedelta(days=365)]
    # Tur-131 (BULGU-131-Y8): NaN IV satırı geçerli gün sayılıyordu (n şişer; hepsi NaN'da rank=NaN, measured=True).
    # Tur-166 (12Y-6): sayısal dönüşüm atanmazsa tek bozuk satırda min/max sözlüksel string kıyası yapıyordu.
    df = df.assign(iv=pd.to_numeric(df["iv"], errors="coerce"))
    df = df[np.isfinite(df["iv"].to_numpy(dtype=float))].tail(ROLLING_WINDOW_DAYS)
    ks, karisik = _kaynak_ozeti(df)
    if current_iv is None or not np.isfinite(current_iv):
        return IVRankResult(50.0, "NO_CURRENT_IV", len(df), kaynaklar=ks, kaynak_karisik=karisik)

    n = len(df)
    if n < MIN_DAYS_PARTIAL:
        return IVRankResult(50.0, f"LOW_CONFIDENCE_{n}", n, kaynaklar=ks, kaynak_karisik=karisik)

    lo, hi = float(df["iv"].min()), float(df["iv"].max())
    if hi - lo < 1e-6:
        return IVRankResult(50.0, "NO_RANGE", n, kaynaklar=ks, kaynak_karisik=karisik)

    rank = float(np.clip((current_iv - lo) / (hi - lo) * 100, 0, 100))
    conf = "OK" if n >= MIN_DAYS_OK else f"PARTIAL_{n}"
    return IVRankResult(rank, conf, n, measured=True, kaynaklar=ks, kaynak_karisik=karisik)


def history_stats(symbol: str) -> dict:
    """Dahili kullanım: cache durumunu raporla."""
    p = _path(symbol)
    if not p.exists():
        return {"symbol": symbol, "days": 0, "min": None, "max": None}
    try:
        df = pd.read_csv(p)
    except Exception as e:
        logger.debug(f"[ivhist] stats CSV okuma hatasi {symbol}: {e}")
        return {"symbol": symbol, "days": 0, "min": None, "max": None}
    if "iv" not in df.columns or df.empty:
        return {"symbol": symbol, "days": 0, "min": None, "max": None,
                "first_date": df["date"].iloc[0] if ("date" in df.columns and len(df)) else None,
                "last_date": df["date"].iloc[-1] if ("date" in df.columns and len(df)) else None}
    iv = pd.to_numeric(df["iv"], errors="coerce")
    gecerli = np.isfinite(iv.to_numpy(dtype=float))
    df_v = df[gecerli]
    iv_v = iv[gecerli]
    # Tur-170: kaynak başına geçerli satır sayısı (etiketsiz → "bilinmiyor").
    if "kaynak" in df_v.columns:
        _k = df_v["kaynak"].astype("string").str.strip()
        _k = _k.mask(_k.isna() | (_k == ""), KAYNAK_BILINMIYOR)
    else:
        _k = pd.Series([KAYNAK_BILINMIYOR] * len(df_v), dtype="string")
    kaynak_sayim = {str(a): int(b) for a, b in _k.value_counts().sort_index().items()}
    return {
        "kaynaklar": kaynak_sayim,
        "symbol": symbol,
        "days": int(len(iv_v)),
        "min": float(iv_v.min()) if len(iv_v) else None,
        "max": float(iv_v.max()) if len(iv_v) else None,
        "first_date": df_v["date"].iloc[0] if ("date" in df_v.columns and len(df_v)) else None,
        "last_date": df_v["date"].iloc[-1] if ("date" in df_v.columns and len(df_v)) else None,
    }
