"""veri_deposu.py — 27B TERA eğitimi için HAM 1 dakikalık veri deposu ve artımlı güncellemesi (2026-11-08).

Yalnız VERİ toplar ve saklar; eğitime bağlamak ayrı bir iştir. Her şey `~/nihai_hist/` altına yazılır:
depodaki `data/` OneDrive'a senkronlanır → büyük veri oraya ASLA yazılmaz (`yaz` proje içini reddeder).

Kaynaklar
- Hisse — `~/nihai_hist/sip_1m/<SYM>_<YIL>.parquet`: Alpaca SIP 1 dk, YALNIZ normal seans (NYSE takvimi),
  bölünme düzeltmeli (`split`; canlı gün-içi bar ve Tur-94 setiyle aynı kip), 2016-01-01 → bugün. Evren:
  `~/nihai_hist/alpaca_1m_iex/` dosya adlarındaki 520 sembol (BUGÜNÜN listesi → survivorship). İstemci
  projenin kendisidir (`nihai.data.alpaca_history._fetch`); burada yalnız istek kısıcı (dakikada ≤N istek,
  429'da Retry-After, hesap bütçesi azalınca bekleme) ve parça mantığı var. Tur-107'nin 30 sembollük SIP
  parçaları (`noral_282m/sip_rth`, 2016-10-06 → 2026-10-05) yeniden İNDİRİLMEZ: son günü yeniden çekilir,
  kapanışlar tutuyorsa (arada bölünme yoksa) okunur ve yalnız eksik tarih aralıkları indirilir.
- Kripto — `~/nihai_hist/kripto_1m/<SYM>_<YIL>.parquet`: Binance resmi açık arşivi (data.binance.vision),
  spot 1m kline aylık zip'leri (güncellemede + günlük zip'ler), her zip `.CHECKSUM` (SHA-256) ile doğrulanır,
  kendi yeni boş klasörüne açılır ve yalnız CSV verisi olarak okunur. Evren `kripto_1m/_evren.json`a bir
  kez yazılır, sonra sabittir: çekirdek 8 coin (`ileri_kripto_yaris.COINLER`) + tüm geçmişte toplam hacimce
  ilk 50 USDT paritesi + her takvim yılının hacimce ilk 20'si. Listeden çıkmış (Binance `BREAK`) pariteler
  DAHİLDİR → survivorship azalır. Sabit paralar, fiat ve kaldıraçlı (UP/DOWN/BULL/BEAR) jetonlar dışarıda.

Sözleşme: index `timestamp` = barın AÇILIŞ dakikası, tz'siz UTC (sistem sözleşmesi); kripto 24/7'dir.
Yıl dosyası varsa doldurma onu atlar (kaldığı yerden devam); HATA (None) diske yazılmaz, boş dosya =
"o yıl veri yok" işaretidir. `guncelle` her sembolün son kayıtlı gününü yeniden çeker, yalnız daha yeni
barları ekler (çift yazmaz) ve kapanışlar tutmazsa (yeni bölünme) sembolü baştan indirir.

Komutlar (proje kökünden):
  python -m research.veri_deposu hisse      # geriye dönük doldurma (saatler sürer, kaldığı yerden devam)
  python -m research.veri_deposu kripto
  python -m research.veri_deposu guncelle   # en yeni barlar + envanter; zamanlanmış görev bunu koşar
  python -m research.veri_deposu envanter   # ~/nihai_hist/veri_envanteri.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
import zipfile
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KOK = Path.home() / "nihai_hist"
HISSE_DIR = KOK / "sip_1m"
KRIPTO_DIR = KOK / "kripto_1m"
IEX_DIR = KOK / "alpaca_1m_iex"
NORAL_DIR = KOK / "noral_282m" / "sip_rth"
META_CSV = KOK / "meta_dataset_hist_1m_2y_orta.csv"
GUNLUK_DIR = KOK / "_gunluk"
ENVANTER = KOK / "veri_envanteri.json"
PROJE = Path(__file__).resolve().parents[1]

HISSE_BAS_YIL = 2016
# Tur-107 parçalarının penceresi (`research.noral_282m_backtest.BASLANGIC/BITIS`; BITIS hariç).
NORAL_BAS = pd.Timestamp("2016-10-06")
NORAL_SON = pd.Timestamp("2026-10-06")
SIP_KOLON = ("open", "high", "low", "close", "volume", "trade_count", "vwap")
BOLUNME_ESIK = 0.01  # ortak barlarda medyan kapanış oranı 1'den bu kadar saparsa geçmiş bayattır (yeni bölünme)

VISION = "https://data.binance.vision"
S3_LISTE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BINANCE_API = "https://api.binance.com"
KLINE_KOLON = ("open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
               "trades", "taker_buy_base", "taker_buy_quote", "ignore")
KRIPTO_KOLON = ("open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base",
                "taker_buy_quote")
STABIL = frozenset("USDC BUSD TUSD PAX USDP USDS USDSB FDUSD DAI UST SUSD USD1 BFUSD XUSD RLUSD USDE PYUSD "
                   "U EURI AEUR".split())
FIAT = frozenset("EUR GBP AUD TRY BRL RUB UAH NGN ZAR BIDR IDRT JPY BKRW BVND".split())
KALDIRACLI = re.compile(r"^(.{2,}?)(UP|DOWN|BULL|BEAR)$")
EVREN_TOPLAM = 50
EVREN_YILLIK = 20

# ───────────────────────── ortak: günlük, yazma, kilit ─────────────────────────

_LOG_DOSYA: Path | None = None
_LOG_KILIT = threading.Lock()


def log(msg: str) -> None:
    satir = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    with _LOG_KILIT:
        print(satir, flush=True)
        if _LOG_DOSYA is not None:
            with open(_LOG_DOSYA, "a", encoding="utf-8") as f:
                f.write(satir + "\n")


def disarida(p: Path) -> Path:
    """Yazma hedefi proje (OneDrive) içindeyse reddeder — büyük veri yalnız ~/nihai_hist altına."""
    r = Path(p).resolve()
    if r == PROJE or PROJE in r.parents:
        raise ValueError(f"veri deposu proje içine yazmaz (OneDrive): {r}")
    return r


def yaz(df: pd.DataFrame, hedef: Path) -> None:
    hedef = disarida(hedef)
    hedef.parent.mkdir(parents=True, exist_ok=True)
    tmp = hedef.with_suffix(".tmp")
    df.to_parquet(tmp, compression="zstd")
    tmp.replace(hedef)


def birlestir(parcalar: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Parçaları birleştirir; aynı dakika iki kez gelirse SONRAKİ (daha yeni çekim) kalır."""
    ps = [p for p in parcalar if p is not None and len(p)]
    if not ps:
        return next((p for p in parcalar if p is not None), pd.DataFrame())
    df = pd.concat(ps)
    return df[~df.index.duplicated(keep="last")].sort_index()


class KilitMesgul(RuntimeError):
    pass


class Kilit:
    """Aynı kaynağa iki koşu birden yazmasın (doldurma sürerken zamanlanmış güncelleme gibi).

    Kalp atışı: tutan koşu `tazele` ile dosya zamanını yeniler; `bayat_sn` boyunca dokunulmamış kilit
    ölmüş bir koşudandır ve devralınır (Windows'ta PID yoklaması güvenilir değil; os.kill(pid, 0) süreci öldürür)."""

    def __init__(self, yol: Path, bayat_sn: float = 1800.0):
        self.yol = Path(yol)
        self.bayat_sn = bayat_sn

    def __enter__(self) -> Kilit:
        disarida(self.yol)
        self.yol.parent.mkdir(parents=True, exist_ok=True)
        if self.yol.exists():
            yas = time.time() - self.yol.stat().st_mtime
            if yas < self.bayat_sn:
                raise KilitMesgul(f"{self.yol.name} tutuluyor ({self.yol.read_text(encoding='utf-8').strip()}, "
                                  f"{yas:.0f} sn önce)")
            self.yol.unlink(missing_ok=True)
        try:
            fd = os.open(self.yol, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            # Tur-134 (BULGU-134-O7c): `exists()` ↔ `O_EXCL` arasında başka süreç kilidi alırsa ham FileExistsError
            # `main`in yalnız `KilitMesgul` yakalamasını atlatıp görevi çıkış 3 ile düşürüyordu.
            raise KilitMesgul(f"{self.yol.name} başka bir süreç tarafından az önce alındı") from None
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"pid={os.getpid()} {datetime.now():%Y-%m-%d %H:%M:%S}")
        return self

    def tazele(self) -> None:
        try:
            os.utime(self.yol)
        except OSError:
            pass

    def __exit__(self, *exc) -> None:
        self.yol.unlink(missing_ok=True)


# ───────────────────────── istek kısıcı ─────────────────────────


def _baslik(h, ad: str) -> str | None:
    for k, v in (h or {}).items():
        if k.lower() == ad.lower():
            return v
    return None


def bekleme_suresi(basliklar, deneme: int, simdi: float | None = None) -> float:
    """429/5xx sonrası bekleme: Retry-After (saniye ya da HTTP tarihi) → X-Ratelimit-Reset → üstel geri çekilme."""
    simdi = time.time() if simdi is None else simdi
    ra = _baslik(basliklar, "Retry-After")
    if ra:
        try:
            return float(min(max(float(ra), 1.0), 600.0))
        except ValueError:
            try:
                return float(min(max(parsedate_to_datetime(ra).timestamp() - simdi, 1.0), 600.0))
            except (TypeError, ValueError):
                pass
    rs = _baslik(basliklar, "X-Ratelimit-Reset")
    if rs:
        try:
            d = float(rs) - simdi
            if 0 < d <= 120:
                return d + 1.0
        except ValueError:
            pass
    return float(min(60.0, 2.0 * 2 ** deneme))


class Kisici:
    """Kayan 60 sn pencere: iş parçacıkları arasında ORTAK, dakikada en çok `dakikada` istek.

    `duraklat` (429 / bütçe azaldı) bütün iş parçacıklarını birlikte bekletir."""

    def __init__(self, dakikada: int, saat: Callable[[], float] = time.monotonic,
                 uyku: Callable[[float], None] = time.sleep):
        self.dakikada = max(1, int(dakikada))
        self.saat, self.uyku = saat, uyku
        self._z: deque[float] = deque()
        self._kilit = threading.Lock()
        self._dur_bitis = 0.0
        self.sayac = 0

    def bekle(self) -> None:
        while True:
            with self._kilit:
                t = self.saat()
                if t < self._dur_bitis:
                    sn = self._dur_bitis - t
                else:
                    while self._z and t - self._z[0] >= 60.0:
                        self._z.popleft()
                    if len(self._z) < self.dakikada:
                        self._z.append(t)
                        self.sayac += 1
                        return
                    sn = 60.0 - (t - self._z[0])
            self.uyku(max(sn, 0.01))

    def duraklat(self, sn: float) -> None:
        with self._kilit:
            self._dur_bitis = max(self._dur_bitis, self.saat() + sn)


def kisitli(orj: Callable, kisici: Kisici, deneme: int = 8, uyku: Callable[[float], None] = time.sleep,
            butce_esik: int = 10) -> Callable:
    """`session.request` sarmalayıcısı: kısıcıdan izin, 429/418/5xx'te bekleyip yeniden dener, bağlantı hatasında
    geri çekilir, `X-Ratelimit-Remaining` eşiğin altına inince (hesap bütçesi canlı hub'la ortak) sıfırlanmayı bekler."""
    import requests

    def istek(method, url, **kw):
        kw.setdefault("timeout", 60)
        r, son_hata = None, None
        for i in range(deneme):
            kisici.bekle()
            try:
                r = orj(method, url, **kw)
            except (requests.ConnectionError, requests.Timeout) as e:
                son_hata = e
                uyku(min(60.0, 2.0 * 2 ** i))
                continue
            if r.status_code in (418, 429) or r.status_code >= 500:
                sn = bekleme_suresi(r.headers, i)
                if r.status_code in (418, 429):
                    kisici.duraklat(sn)
                    log(f"[kısıcı] {r.status_code} → {sn:.0f} sn bekleniyor ({url.split('?')[0][-60:]})")
                else:
                    uyku(sn)
                continue
            kalan = _baslik(r.headers, "X-Ratelimit-Remaining")
            if kalan is not None and kalan.isdigit() and int(kalan) < butce_esik:
                kisici.duraklat(bekleme_suresi({"X-Ratelimit-Reset": _baslik(r.headers, "X-Ratelimit-Reset")}, 2))
            return r
        if r is None and son_hata is not None:
            raise son_hata
        return r

    return istek


# ───────────────────────── hisse: Alpaca SIP 1 dk ─────────────────────────

_ALPACA: dict = {}


def alpaca_kur(istek_dk: int = 150):
    """Projenin Alpaca istemcisine kısıcıyı bir kez takar (yeni istemci yok). Kısıcıyı döner."""
    os.environ["ALPACA_HIST_ADJUSTMENT"] = "split"
    from nihai.data import alpaca_history as H

    c = H._get_client()
    if c is None:
        raise SystemExit("Alpaca anahtarı/SDK yok (.env ALPACA_API_KEY/ALPACA_SECRET_KEY)")
    if "kisici" not in _ALPACA:
        k = Kisici(istek_dk)
        c._session.request = kisitli(c._session.request, k)
        _ALPACA.update(H=H, kisici=k)
    return _ALPACA["kisici"]


def bos_sip() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in SIP_KOLON},
                        index=pd.DatetimeIndex([], dtype="datetime64[us]", name="timestamp"))


def sip_bicim(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return bos_sip()
    out = pd.DataFrame({c: (df[c] if c in df.columns else np.nan) for c in SIP_KOLON}, index=df.index).astype("float64")
    out.index = pd.DatetimeIndex(out.index, name="timestamp").as_unit("us")
    return out


def seans_suz(df: pd.DataFrame, maske: Callable | None = None) -> pd.DataFrame:
    """Normal seans dışını ve yinelenen dakikaları atar (Tur-107 `indir` ile aynı süzgeç)."""
    if df is None or df.empty:
        return bos_sip()
    if maske is None:
        from nihai.data.data_provider import rth_mask

        maske = rth_mask
    df = df[maske(df.index, 1)]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return sip_bicim(df)


def sip_parca(sym: str, bas: pd.Timestamp, son: pd.Timestamp) -> pd.DataFrame | None:
    """[bas, son) aralığının SIP 1m seans barları. None = HATA (diske yazılmaz); boş df = gerçekten veri yok."""
    if "H" not in _ALPACA:
        alpaca_kur()
    H = _ALPACA["H"]
    # Tur-134 (BULGU-134-O7b): `.replace(tzinfo=UTC)` tz-farkında 09:30−05:00'ı 14:30Z'ye ÇEVİRMEK yerine 09:30Z diye
    # yeniden ETİKETLİYORDU (5 saat kayma). tz-siz zaman UTC kabul edilir (eski sözleşme), tz-farkında olan çevrilir.
    def _utc(t: pd.Timestamp):
        t = pd.Timestamp(t)
        return (t.tz_convert(UTC) if t.tzinfo is not None else t.tz_localize(UTC)).to_pydatetime()

    a = _utc(bas)
    z = H._clamp_end(_utc(son))
    if z <= a:
        return bos_sip()
    df = H._fetch(sym, "1m", a, z, "sip")
    if df is None:
        return None
    return seans_suz(df)


def hisse_evreni(iex_dir: Path = IEX_DIR) -> list[str]:
    return sorted(p.name[: -len("_1m_split_iex.csv")] for p in Path(iex_dir).glob("*_1m_split_iex.csv"))


def hedef_yol(kok: Path, sym: str, yil: int) -> Path:
    """Tur-134 (BULGU-134-Y7, Gemini 6. denetim): sembol doğrulanmıyordu — `--semboller` / S3 / API yanıtından gelen
    `../x` `kok` DIŞINA parquet yazabiliyordu (`disarida` yalnız proje içini denetler). `alpaca_history`deki
    `guvenli_sembol` koruması (BULGU-131-K5) burada da."""
    from nihai.data.yol_guvenligi import guvenli_sembol
    if guvenli_sembol(sym) != str(sym):
        raise ValueError(f"geçersiz sembol (küçük harf / yol): {sym!r}")
    return Path(kok) / f"{sym}_{int(yil)}.parquet"


def yil_penceresi(yil: int, simdi: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(year=yil, month=1, day=1), min(pd.Timestamp(year=yil + 1, month=1, day=1), simdi)


def aralik_cikar(a, z, b, s) -> list[tuple]:
    """[a, z) − [b, s): en çok iki parça."""
    out = []
    if a < min(z, b):
        out.append((a, min(z, b)))
    if max(a, s) < z:
        out.append((max(a, s), z))
    return out


def kapanis_tutar(eski: pd.DataFrame, yeni: pd.DataFrame, esik: float = BOLUNME_ESIK) -> bool | None:
    """Ortak dakikalarda medyan kapanış oranı ≈ 1 mi? Değilse araya bölünme girmiştir. Ortak bar yoksa None."""
    ortak = eski.index.intersection(yeni.index)
    if len(ortak) < 5:
        return None
    oran = float(np.nanmedian(eski.loc[ortak, "close"].to_numpy() / yeni.loc[ortak, "close"].to_numpy()))
    return bool(abs(oran - 1.0) <= esik)


def _sip_oku(p: Path) -> pd.DataFrame:
    return sip_bicim(pd.read_parquet(p))


def son_dolu(kok: Path, sym: str, yillar: Iterable[int]) -> tuple[int | None, pd.DataFrame | None]:
    for y in sorted(yillar, reverse=True):
        p = hedef_yol(kok, sym, y)
        if p.exists():
            df = _sip_oku(p)
            if len(df):
                return y, df
    return None, None


def noral_tutarli(sym: str, noral_dir: Path, cek: Callable) -> bool | None:
    """Tur-107 parçaları bugünkü düzeltmeyle aynı mı? Son günü yeniden çekip kapanışları karşılaştırır.
    None = çekim hatası (sembol bu turda atlanır)."""
    _, eski = son_dolu(noral_dir, sym, range(NORAL_BAS.year, NORAL_SON.year + 1))
    if eski is None:
        return False
    gun = eski.index.max().normalize()
    yeni = cek(sym, gun, gun + pd.Timedelta(days=1))
    if yeni is None:
        return None
    return kapanis_tutar(eski, yeni) is True


def hisse_sembol(sym: str, yillar: Iterable[int], simdi: pd.Timestamp, kok: Path = HISSE_DIR,
                 noral_dir: Path = NORAL_DIR, cek: Callable = sip_parca) -> dict:
    """Eksik yıl dosyalarını doldurur. İlk hatada durur (sonraki tur kaldığı yerden devam eder)."""
    s: dict[str, Any] = {"sym": sym, "yazilan": 0, "bar": 0, "hata": None, "noral": False}
    eksik = [y for y in yillar if not hedef_yol(kok, sym, y).exists()]
    if not eksik:
        return s
    kullan = False
    if any(hedef_yol(noral_dir, sym, y).exists() for y in eksik):
        t = noral_tutarli(sym, noral_dir, cek)
        if t is None:
            s["hata"] = "noral denetim çekimi"
            return s
        kullan = s["noral"] = t
        if not t:
            log(f"{sym}: Tur-107 parçaları bugünkü düzeltmeyle TUTMUYOR (bölünme?) → baştan indirilir")
    for y in eksik:
        a, z = yil_penceresi(y, simdi)
        if a >= z:
            continue
        parcalar, araliklar = [], [(a, z)]
        nf = hedef_yol(noral_dir, sym, y)
        if kullan and nf.exists():
            parcalar.append(_sip_oku(nf))
            araliklar = aralik_cikar(a, z, NORAL_BAS, NORAL_SON)
        for u, v in araliklar:
            df = cek(sym, u, v)
            if df is None:
                s["hata"] = f"{y} çekim"
                return s
            parcalar.append(df)
        df = sip_bicim(birlestir(parcalar))
        yaz(df, hedef_yol(kok, sym, y))
        s["yazilan"] += 1
        s["bar"] += len(df)
    return s


class Bekleyen:
    """Bölünme görülüp baştan indirilmesi süren semboller (yarıda kesilirse sonraki koşu yeniden yapar)."""

    def __init__(self, yol: Path):
        self.yol = Path(yol)
        self._kilit = threading.Lock()

    def _oku(self) -> set[str]:
        try:
            return set(json.loads(self.yol.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return set()

    def icinde(self, sym: str) -> bool:
        with self._kilit:
            return sym in self._oku()

    def _yaz(self, s: set[str]) -> None:
        disarida(self.yol)
        self.yol.parent.mkdir(parents=True, exist_ok=True)
        self.yol.write_text(json.dumps(sorted(s)), encoding="utf-8")

    def ekle(self, sym: str) -> None:
        with self._kilit:
            self._yaz(self._oku() | {sym})

    def cikar(self, sym: str) -> None:
        with self._kilit:
            self._yaz(self._oku() - {sym})


def hisse_yeniden(sym: str, simdi: pd.Timestamp, kok: Path, cek: Callable, bekleyen: Bekleyen) -> dict:
    s: dict[str, Any] = {"sym": sym, "yazilan": 0, "bar": 0, "hata": None, "yeniden": True}
    bekleyen.ekle(sym)
    for y in range(HISSE_BAS_YIL, simdi.year + 1):
        a, z = yil_penceresi(y, simdi)
        df = cek(sym, a, z)
        if df is None:
            s["hata"] = f"yeniden indirme {y}"
            return s
        yaz(df, hedef_yol(kok, sym, y))
        s["yazilan"] += 1
        s["bar"] += len(df)
    bekleyen.cikar(sym)
    return s


def hisse_guncelle(sym: str, simdi: pd.Timestamp, kok: Path = HISSE_DIR, noral_dir: Path = NORAL_DIR,
                   cek: Callable = sip_parca, bekleyen: Bekleyen | None = None) -> dict:
    """Son dolu yılın kuyruğunu (son kayıtlı günden yıl sonuna/şimdiye) YALNIZ daha yeni barlarla uzatır, sonra
    eksik yıl dosyalarını doldurur.

    Sıra önemlidir: önce doldurulursa yılbaşından sonraki ilk koşu yeni yılın dosyasını 1 Ocak'tan açar ve önceki
    yılın son günleri (ör. 30-31 Aralık) bir daha hiç eklenmez. Kuyruk çekimi yıl sınırında kesilir (bellek
    sınırlı) ve son kayıtlı günle örtüşür → bölünme denetimi bu örtüşmeden yapılır."""
    bekleyen = bekleyen or Bekleyen(Path(kok) / "_bolunme_bekleyen.json")
    if bekleyen.icinde(sym):
        return hisse_yeniden(sym, simdi, kok, cek, bekleyen)
    yillar = range(HISSE_BAS_YIL, simdi.year + 1)
    s: dict[str, Any] = {"sym": sym, "yazilan": 0, "bar": 0, "hata": None, "noral": False, "eklenen": 0}
    y_son, eski = son_dolu(kok, sym, yillar)
    if eski is not None and y_son is not None:  # son_dolu ikisini birlikte döndürür
        son_ts = eski.index.max()
        yeni = cek(sym, son_ts.normalize(), min(pd.Timestamp(year=y_son + 1, month=1, day=1), simdi))
        if yeni is None:
            s["hata"] = "güncelleme çekimi"
            return s
        tutar = kapanis_tutar(eski, yeni)
        ekle = yeni[yeni.index > son_ts]
        if tutar is None:
            # Tur-135 (BULGU-135-8M8b, Gemini 8. denetim): 1–4 ortak dakikada `kapanis_tutar` None döner ve aşağıdaki
            # bitişik-bar sınaması [0,7; 1,4] 5:4 (0,80) ya da 4:3 bölünmeyi kaçırıyordu. Az da olsa ORTAK dakika varsa
            # aynı dakikanın iki kaynaktaki kapanışı birebir aynı olmalıdır → medyan oran %5'ten fazla saparsa bölünme.
            ortak = eski.index.intersection(yeni.index)
            if len(ortak):
                with np.errstate(divide="ignore", invalid="ignore"):
                    oran_az = float(np.nanmedian(eski.loc[ortak, "close"].to_numpy(dtype=float)
                                                 / yeni.loc[ortak, "close"].to_numpy(dtype=float)))
                if not (np.isfinite(oran_az) and abs(oran_az - 1.0) <= 0.05):
                    tutar = False
                else:
                    # Tur-157 (BULGU-157-D5, Gemini 9. nesil): ortak dakikalar BİREBİR tutuyorsa bölünme YOKTUR → aşağıdaki
                    # 0-ortak-bar yedeği (bitişik bar oranı) ertesi günkü >%40 haber hareketini bölünme sanıp 10 yıllık
                    # geçmişi boşuna yeniden indiriyordu (5+ ortak barlı durumla tutarsız).
                    tutar = True
        if tutar is None and len(ekle):
            # Tur-134 (BULGU-134-K10, Gemini 6. denetim): ortak bar < 5 iken `kapanis_tutar` None döner ve `is False`
            # dalı hiç çalışmaz → araya 10:1 bölünme girse bile 1000,0 ile 100,0 barlar AYNI parquette birleşiyordu.
            # Örtüşme yetmiyorsa bitişik barların sıçraması sınanır: son kayıtlı kapanış ↔ ilk yeni kapanış oranı
            # [0,7; 1,4] dışındaysa (3:2 bölünme dahil) olası bölünme → tüm geçmiş yeniden indirilir (ihtiyatlı).
            onceki_k = float(eski["close"].iloc[-1])
            ilk_k = float(ekle["close"].iloc[0])
            if not (onceki_k > 0 and ilk_k > 0 and 0.7 <= ilk_k / onceki_k <= 1.4):
                tutar = False
        if tutar is False:
            log(f"{sym}: son gün kapanışları tutmuyor (yeni bölünme) → bütün geçmiş yeniden indirilir")
            return hisse_yeniden(sym, simdi, kok, cek, bekleyen)
        if len(ekle):
            yaz(sip_bicim(birlestir([eski, ekle])), hedef_yol(kok, sym, y_son))
            s["eklenen"] = len(ekle)
        for y in range(y_son + 1, simdi.year + 1):  # son dolu yıldan sonraki BOŞ dosya "henüz veri yok"tu → yenile
            h = hedef_yol(kok, sym, y)
            if h.exists() and not len(_sip_oku(h)):
                h.unlink()
    r = hisse_sembol(sym, yillar, simdi, kok, noral_dir, cek)
    s.update(yazilan=r["yazilan"], bar=r["bar"], hata=r["hata"], noral=r["noral"])
    if eski is not None:
        s["eklenen"] += r["bar"]  # son dolu yıldan sonra açılan yıllar da yenidir
    return s


def _havuz(is_: Callable[[str], dict], semboller: list[str], isci: int, kilit: Kilit, etiket: str,
           kisici: Kisici | None = None, tur: int = 3, tur_arasi_sn: float = 30.0) -> list[str]:
    """Sembolleri iş parçacığı havuzunda koşturur; hatalıları `tur` kez yeniden dener. Kalan hatalıları döner."""
    kalan = list(semboller)
    for t in range(tur):
        hatali: list[str] = []
        t0, n = time.time(), len(kalan)
        with ThreadPoolExecutor(max_workers=max(1, isci)) as ex:
            fut = {ex.submit(_guvenli, is_, s): s for s in kalan}
            for i, f in enumerate(as_completed(fut), 1):
                r = f.result()
                kilit.tazele()
                gecen = time.time() - t0
                kal = gecen / i * (n - i)
                ek = f", istek {kisici.sayac}" if kisici else ""
                if r.get("hata"):
                    hatali.append(r["sym"])
                if r.get("hata") or r.get("yazilan") or r.get("eklenen"):
                    log(f"[{etiket} {i}/{n}] {r['sym']}: {r.get('yazilan', 0)} dosya, {r.get('bar', 0):,} bar"
                        f"{', +' + format(r['eklenen'], ',') + ' yeni' if r.get('eklenen') else ''}"
                        f"{', Tur-107 parçaları kullanıldı' if r.get('noral') else ''}"
                        f"{', HATA: ' + r['hata'] if r.get('hata') else ''}{ek}, kalan ~{kal / 60:.0f} dk")
        if not hatali:
            return []
        log(f"[{etiket}] {len(hatali)} sembol hatalı: {' '.join(hatali[:20])}{' …' if len(hatali) > 20 else ''}")
        kalan = hatali
        if t < tur - 1:
            time.sleep(tur_arasi_sn)
    return kalan


def _guvenli(is_: Callable[[str], dict], sym: str) -> dict:
    try:
        return is_(sym)
    except Exception as e:  # tek sembolün beklenmedik hatası koşuyu düşürmesin
        return {"sym": sym, "hata": f"{type(e).__name__}: {e}"}


def simdi_utc() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None).floor("min")


def hisse_calistir(semboller: list[str], istek_dk: int, isci: int, guncelle: bool = False) -> list[str]:
    kisici = alpaca_kur(istek_dk)
    simdi = simdi_utc()
    yillar = range(HISSE_BAS_YIL, simdi.year + 1)
    bekleyen = Bekleyen(HISSE_DIR / "_bolunme_bekleyen.json")
    kip = "güncelleme" if guncelle else "doldurma"
    log(f"HİSSE {kip}: {len(semboller)} sembol, {yillar.start}–{yillar.stop - 1}, ≤{istek_dk} istek/dk, {isci} iş parçacığı")

    def is_(sym: str) -> dict:
        if guncelle:
            return hisse_guncelle(sym, simdi, HISSE_DIR, NORAL_DIR, sip_parca, bekleyen)
        return hisse_sembol(sym, yillar, simdi, HISSE_DIR, NORAL_DIR, sip_parca)

    with Kilit(HISSE_DIR / "_kilit") as kilit:
        kalan = _havuz(is_, semboller, isci, kilit, "hisse", kisici)
    log(f"HİSSE {kip.upper()} BİTTİ: {len(semboller) - len(kalan)}/{len(semboller)} sembol tamam, "
        f"{kisici.sayac} istek{'; hatalı: ' + ' '.join(kalan) if kalan else ''}")
    return kalan


# ───────────────────────── kripto: Binance açık arşivi ─────────────────────────


class Http:
    """requests.Session + kısıcı. `al`: 404 → None, diğer hata kodları → istisna."""

    def __init__(self, istek_dk: int):
        import requests

        self.s = requests.Session()
        self.s.headers["User-Agent"] = "nihai-veri-deposu/1.0"
        self.kisici = Kisici(istek_dk)
        self._istek = kisitli(self.s.request, self.kisici)

    def al(self, url: str, params: dict | None = None):
        r = self._istek("GET", url, params=params)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r


def s3_listele(al: Callable, prefix: str, ayrac: str | None = "/") -> tuple[list[str], list[str]]:
    """data.binance.vision S3 kovası listesi (sayfalı): (ortak önekler, anahtarlar)."""
    onekler, anahtarlar, marker = [], [], ""
    for _ in range(10_000):
        p = {"prefix": prefix}
        if ayrac:
            p["delimiter"] = ayrac
        if marker:
            p["marker"] = marker
        r = al(S3_LISTE, params=p)
        if r is None:
            break
        xml = r.text
        yo = re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix></CommonPrefixes>", xml)
        ya = re.findall(r"<Key>([^<]+)</Key>", xml)
        onekler += yo
        anahtarlar += ya
        if "<IsTruncated>true</IsTruncated>" not in xml or not (yo or ya):
            break
        m = re.search(r"<NextMarker>([^<]+)</NextMarker>", xml)
        marker = m.group(1) if m else max(yo[-1:] + ya[-1:])
    return onekler, anahtarlar


def usdt_adaylari(semboller: Iterable[str]) -> list[str]:
    """USDT paritesi; sabit para, fiat ve kaldıraçlı jeton (tabanı da USDT paritesi olan XUP/XDOWN…) hariç."""
    usdt = {s for s in semboller if s.endswith("USDT") and len(s) > 4}
    tabanlar = {s[:-4] for s in usdt}
    out = []
    for s in sorted(usdt):
        b = s[:-4]
        if b in STABIL or b in FIAT:
            continue
        m = KALDIRACLI.match(b)
        if m and m.group(1) in tabanlar:
            continue
        out.append(s)
    return out


def stabil_mi(aylik: pd.DataFrame) -> bool:
    """Bütün aylık kapanışları 0,9–1,1 bandındaysa (≥3 ay) sabit paradır (listede olmayanları da yakalar)."""
    c = aylik["close"].dropna() if len(aylik) else pd.Series(dtype=float)
    return bool(len(c) >= 3 and c.between(0.9, 1.1).all())


def aylik_hacim(al: Callable, sym: str) -> pd.DataFrame:
    """Binance 1M (aylık) mumları: quote_volume (USDT) + close. Listeden çıkmış paritelerde de çalışır."""
    try:
        r = al(f"{BINANCE_API}/api/v3/klines", params={"symbol": sym, "interval": "1M", "limit": 1000})
    except Exception:
        return pd.DataFrame(columns=["quote_volume", "close"])
    satir = r.json() if r is not None else []
    if not satir:
        return pd.DataFrame(columns=["quote_volume", "close"])
    return pd.DataFrame({"quote_volume": [float(x[7]) for x in satir], "close": [float(x[4]) for x in satir]},
                        index=pd.to_datetime([int(x[0]) for x in satir], unit="ms"))


def evren_sec(hacim: dict[str, pd.DataFrame], durum: dict[str, str], cekirdek: Iterable[str],
              bu_ay: pd.Timestamp, n_toplam: int = EVREN_TOPLAM, n_yillik: int = EVREN_YILLIK) -> list[dict]:
    """Saf seçim: çekirdek ∪ toplam hacimce ilk n_toplam ∪ her yılın ilk n_yillik'i (yarım ay sayılmaz)."""
    tam = {s: d[d.index < bu_ay] for s, d in hacim.items() if len(d) and not stabil_mi(d)}
    neden: dict[str, list[str]] = {}
    for s in cekirdek:
        neden.setdefault(s, []).append("çekirdek")
    toplam = pd.Series({s: d["quote_volume"].sum() for s, d in tam.items()}, dtype=float).sort_values(ascending=False)
    for i, s in enumerate(toplam.index[:n_toplam], 1):
        neden.setdefault(s, []).append(f"toplam#{i}")
    yillar = sorted({int(y) for d in tam.values() for y in d.index.year})
    for y in yillar:
        v = pd.Series({s: d.loc[d.index.year == y, "quote_volume"].sum() for s, d in tam.items()}, dtype=float)
        v = v[v > 0].sort_values(ascending=False)
        for i, s in enumerate(v.index[:n_yillik], 1):
            neden.setdefault(s, []).append(f"{y}#{i}")
    out = []
    for s, ns in neden.items():
        d = tam.get(s)
        out.append({"sembol": s, "neden": ns, "durum": durum.get(s, "YOK"),
                    "toplam_hacim_usdt": float(toplam.get(s, 0.0)),
                    "ilk_ay": str(d.index.min().date()) if d is not None and len(d) else None})
    return sorted(out, key=lambda e: -e["toplam_hacim_usdt"])


def cekirdek_coinler() -> list[str]:
    from research.ileri_kripto_yaris import COINLER

    return [c.split("-")[0] + "USDT" for c in COINLER]


def kripto_evreni(api_al: Callable, vis_al: Callable, yenile: bool = False, kok: Path = KRIPTO_DIR) -> list[dict]:
    yol = Path(kok) / "_evren.json"
    if yol.exists() and not yenile:
        return json.loads(yol.read_text(encoding="utf-8"))["semboller"]
    onekler, _ = s3_listele(vis_al, "data/spot/monthly/klines/")
    arsiv = [p.rstrip("/").rsplit("/", 1)[-1] for p in onekler]
    adaylar = usdt_adaylari(arsiv)
    ei = api_al(f"{BINANCE_API}/api/v3/exchangeInfo").json()
    durum = {x["symbol"]: x["status"] for x in ei.get("symbols", [])}
    log(f"KRİPTO evren: arşivde {len(arsiv)} spot sembol, {len(adaylar)} USDT adayı — aylık hacimler çekiliyor")
    with ThreadPoolExecutor(max_workers=4) as ex:
        hacim = dict(zip(adaylar, ex.map(lambda s: aylik_hacim(api_al, s), adaylar), strict=True))
    bos = sorted(s for s, d in hacim.items() if not len(d))
    bu_ay = simdi_utc().to_period("M").to_timestamp()
    evren = evren_sec(hacim, durum, cekirdek_coinler(), bu_ay)
    yaz_json(yol, {"uretim": datetime.now().isoformat(timespec="seconds"), "kural":
                   f"çekirdek 8 ∪ toplam hacimce ilk {EVREN_TOPLAM} ∪ her yılın ilk {EVREN_YILLIK}'si (USDT quote hacmi, "
                   "tamamlanmış aylar); sabit/fiat/kaldıraçlı hariç; listeden çıkmışlar dahil",
                   "aday": len(adaylar), "hacmi_alinamayan": bos, "semboller": evren})
    cik = [e["sembol"] for e in evren if e["durum"] != "TRADING"]
    log(f"KRİPTO evren: {len(evren)} parite ({len(cik)} listeden çıkmış: {' '.join(cik)})")
    return evren


def yaz_json(yol: Path, veri: dict) -> None:
    yol = disarida(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = yol.with_suffix(".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(yol)


def checksum_dogrula(veri: bytes, metin: str, dosya_adi: str) -> bool:
    """Binance `.CHECKSUM` biçimi: '<sha256>  <dosya adı>'."""
    p = (metin or "").split()
    if not p or not re.fullmatch(r"[0-9a-fA-F]{64}", p[0]):
        return False
    if len(p) >= 2 and p[1].lstrip("*") != dosya_adi:
        return False
    return hashlib.sha256(veri).hexdigest() == p[0].lower()


def kline_bicim(df: pd.DataFrame) -> pd.DataFrame:
    ot = pd.to_numeric(df["open_time"], errors="coerce")
    df = df[ot.notna()]
    ot = ot[ot.notna()].astype("int64").to_numpy()
    us = np.where(ot > 10**14, ot, ot * 1000)  # 2025-01-01'den itibaren spot arşivi mikro saniye yazar
    out = pd.DataFrame({c: pd.to_numeric(df[c].to_numpy(), errors="coerce") for c in KRIPTO_KOLON})
    # Tur-134 (BULGU-134-O7a): tek bozuk satırın boş `trades` hücresi `int64` dönüşümünde IntCastingNaNError ile TÜM ayın
    # yazımını düşürüyordu. Sayısal alanı okunamayan (bozuk) satır atlanır; değer uydurulmaz.
    iyi = out.notna().all(axis=1).to_numpy()
    out, us = out[iyi], us[iyi]
    out = out.astype({c: "float64" for c in KRIPTO_KOLON if c != "trades"} | {"trades": "int64"})
    out.index = pd.DatetimeIndex(pd.to_datetime(us, unit="us"), name="timestamp").as_unit("us")
    return out[~out.index.duplicated(keep="last")].sort_index()


def bos_kripto() -> pd.DataFrame:
    return kline_bicim(pd.DataFrame(columns=list(KLINE_KOLON)))


def kline_oku(csv_yolu: Path) -> pd.DataFrame:
    with open(csv_yolu, "rb") as f:
        ilk = f.read(1)
    df = pd.read_csv(csv_yolu, header=None, names=list(KLINE_KOLON), skiprows=0 if ilk.isdigit() else 1,
                     dtype=str)
    return kline_bicim(df)


def zipten_oku(zip_yolu: Path, ac_dir: Path, azami_bayt: int = 2 * 10**9) -> pd.DataFrame:
    """Tek bir düz .csv içeren zip'i BOŞ `ac_dir`e açar ve yalnız veri olarak okur (yol/boyut denetimli)."""
    if any(Path(ac_dir).iterdir()):
        raise ValueError(f"açma klasörü boş değil: {ac_dir}")
    with zipfile.ZipFile(zip_yolu) as z:
        uyeler = [i for i in z.infolist() if not i.is_dir()]
        if len(uyeler) != 1:
            raise ValueError(f"zip'te {len(uyeler)} dosya var (1 bekleniyordu)")
        u = uyeler[0]
        ad = u.filename
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+\.csv", ad) or ".." in ad or u.file_size > azami_bayt:
            raise ValueError(f"beklenmeyen zip üyesi: {ad!r} ({u.file_size} bayt)")
        hedef = Path(ac_dir) / ad
        with z.open(u) as kaynak, open(hedef, "wb") as cikti:
            shutil.copyfileobj(kaynak, cikti)
    return kline_oku(hedef)


def indir_zip(al: Callable, url: str, gecici_kok: Path) -> pd.DataFrame | None:
    """Zip + CHECKSUM indir, doğrula, kendi yeni boş klasörüne aç, oku, sil. 404 → None; doğrulanamazsa istisna."""
    ad = url.rsplit("/", 1)[-1]
    for deneme in range(2):
        r = al(url)
        if r is None:
            return None
        c = al(url + ".CHECKSUM")
        if c is None:
            raise ValueError(f"{ad}: CHECKSUM dosyası yok")
        if checksum_dogrula(r.content, c.text, ad):
            break
        if deneme:
            raise ValueError(f"{ad}: CHECKSUM uyuşmadı")
    Path(gecici_kok).mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="z_", dir=disarida(gecici_kok)))  # her arşive yeni, boş klasör
    try:
        (d / ad).write_bytes(r.content)
        ac = d / "ac"
        ac.mkdir()
        return zipten_oku(d / ad, ac)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def aylik_aylar(al: Callable, sym: str) -> list[str]:
    _, anahtar = s3_listele(al, f"data/spot/monthly/klines/{sym}/1m/", ayrac=None)
    desen = re.compile(rf"/{re.escape(sym)}-1m-(\d{{4}}-\d{{2}})\.zip$")
    return sorted({m.group(1) for k in anahtar if (m := desen.search(k))})


def _kripto_oku(p: Path) -> pd.DataFrame:
    return pd.read_parquet(p)


def son_zaman(kok: Path, sym: str) -> pd.Timestamp | None:
    son = None
    for p in Path(kok).glob(f"{sym}_*.parquet"):
        if not re.fullmatch(rf"{re.escape(sym)}_\d{{4}}\.parquet", p.name):
            continue
        idx = pd.read_parquet(p, columns=[]).index
        if len(idx) and (son is None or idx.max() > son):
            son = idx.max()
    return son


def _yil_yaz(kok: Path, sym: str, parcalar: dict[int, list[pd.DataFrame]]) -> int:
    n = 0
    for y, ps in sorted(parcalar.items()):
        if not ps:
            continue
        h = hedef_yol(kok, sym, y)
        df = birlestir(([_kripto_oku(h)] if h.exists() else []) + ps)
        yaz(df, h)
        n += sum(len(p) for p in ps)
    parcalar.clear()
    return n


def ay_gerekli(ay: str, son: pd.Timestamp | None, bu_ay: pd.Timestamp, durum: str,
               tamam: set[str] | None = None) -> bool:
    """Aylık zip indirilmeli mi? Yarım (içinde bulunulan) ay hiç; son kayıtlı dakika ayın son dakikasından
    önceyse evet — ama listeden çıkmış paritede son kayıt ayın içindeyse o ay zaten indirilmiştir (işlem orada
    bitti), her koşuda yeniden indirilmez."""
    bas = pd.Timestamp(ay + "-01")
    if bas >= bu_ay:
        return False
    if son is None:
        return True
    if bas + pd.offsets.MonthBegin(1) - pd.Timedelta(minutes=1) <= son:
        return False
    if durum != "TRADING" and bas <= son:
        # Tur-134 (BULGU-134-Y6, Gemini 6. denetim): "son kayıt ayın içindeyse o ay zaten indirilmiştir" varsayımı, son
        # kayıt GÜNLÜK güncellemeden (14 Mart) gelip parite ayın devamında (20 Mart) listeden çıktığında yanlıştı →
        # çöküş barları (15–20 Mart) hiç indirilmiyordu. Liste-dışı paritenin son kayıtlı AYI bir kez aylık arşivden
        # indirilir; `tamam` (indirilmiş liste-dışı aylar) tekrar indirmeyi önler.
        return ay not in (tamam or set())
    return True


_LISTEDISI_KILIDI = threading.Lock()


def _listedisi_oku(yol: Path) -> dict[str, list[str]]:
    """`_listedisi_tamam.json` → {sembol: [ay, …]}; yok/bozuk/sözlük değilse {} (Tur-135 8Y6: `[]` AttributeError)."""
    try:
        d = json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else {}
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def kripto_sembol(sym: str, al: Callable, simdi: pd.Timestamp, kok: Path = KRIPTO_DIR, gunluk: bool = False,
                  durum: str = "TRADING") -> dict:
    """Son kayıtlı dakikadan sonrasını aylık (+ istenirse günlük) zip'lerden ekler. İlk hatada durur:
    sonraki ay yazılmaz → boşluk kalmaz, sonraki koşu kaldığı yerden devam eder."""
    s: dict[str, Any] = {"sym": sym, "yazilan": 0, "bar": 0, "hata": None, "eklenen": 0}
    gecici = Path(kok) / "_ham"
    son = son_zaman(kok, sym)
    bu_ay = simdi.to_period("M").to_timestamp()
    tamam_yol = Path(kok) / "_listedisi_tamam.json"
    tamam_tum = _listedisi_oku(tamam_yol)
    tamam = set(tamam_tum.get(sym, []))
    aylar = [m for m in aylik_aylar(al, sym) if ay_gerekli(m, son, bu_ay, durum, tamam)]
    parcalar: dict[int, list[pd.DataFrame]] = {}
    try:
        for m in aylar:
            df = indir_zip(al, f"{VISION}/data/spot/monthly/klines/{sym}/1m/{sym}-1m-{m}.zip", gecici)
            if df is None:
                s["hata"] = f"{m} listede var ama indirilemedi (404)"
                break
            y = int(m[:4])
            if parcalar and y not in parcalar:
                s["bar"] += _yil_yaz(kok, sym, parcalar)
            parcalar.setdefault(y, []).append(df)
            s["yazilan"] += 1
            if durum != "TRADING":
                tamam.add(m)
        s["bar"] += _yil_yaz(kok, sym, parcalar)
        if durum != "TRADING" and tamam != set(tamam_tum.get(sym, [])):
            # Tur-135 (BULGU-135-8Y6, Gemini 8. denetim): `kripto_calistir` 4 iş parçacığıyla koşar; her biri dosyayı
            # başta okuyup sonda KİLİTSİZ üstüne yazıyordu → 8 liste-dışı coinden 6'sının kaydı sessizce eziliyordu.
            # Oku-birleştir-yaz kilit altında, geçici dosya + os.replace ile atomik.
            with _LISTEDISI_KILIDI:
                guncel = _listedisi_oku(tamam_yol)
                guncel[sym] = sorted(tamam)
                disarida(tamam_yol).parent.mkdir(parents=True, exist_ok=True)
                fd, gecici_ad = tempfile.mkstemp(dir=tamam_yol.parent, prefix=".listedisi_", suffix=".tmp")
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(guncel, ensure_ascii=False, indent=1))
                os.replace(gecici_ad, tamam_yol)
        if gunluk and durum == "TRADING" and not s["hata"]:
            s["eklenen"] = _kripto_gunluk(sym, al, simdi, kok, gecici)
    except Exception as e:
        s["bar"] += _yil_yaz(kok, sym, parcalar)  # hataya kadar gelen ardışık aylar korunur
        s["hata"] = f"{type(e).__name__}: {e}"
    return s


def _kripto_gunluk(sym: str, al: Callable, simdi: pd.Timestamp, kok: Path, gecici: Path) -> int:
    son = son_zaman(kok, sym)
    if son is None:
        return 0
    d, dun = (son + pd.Timedelta(minutes=1)).normalize(), simdi.normalize() - pd.Timedelta(days=1)
    parcalar: dict[int, list[pd.DataFrame]] = {}
    n = 0
    try:
        while d <= dun and n < 70:
            n += 1
            df = indir_zip(al, f"{VISION}/data/spot/daily/klines/{sym}/1m/{sym}-1m-{d:%Y-%m-%d}.zip", gecici)
            if df is None:
                if d >= dun - pd.Timedelta(days=2):
                    break  # henüz yayımlanmadı; sonraki koşu alır
                d += pd.Timedelta(days=1)
                continue  # gerçek boşluk (işlem durdurulmuş gün)
            parcalar.setdefault(d.year, []).append(df[df.index > son])
            d += pd.Timedelta(days=1)
    finally:
        eklenen = _yil_yaz(kok, sym, parcalar)
    return eklenen


def kripto_calistir(isci: int = 4, gunluk: bool = False, evren_yenile: bool = False) -> list[str]:
    vis, api = Http(600), Http(300)
    evren = kripto_evreni(api.al, vis.al, evren_yenile)
    simdi = simdi_utc()
    durum = {e["sembol"]: e["durum"] for e in evren}
    kip = "güncelleme" if gunluk else "doldurma"
    log(f"KRİPTO {kip}: {len(evren)} parite")
    with Kilit(KRIPTO_DIR / "_kilit") as kilit:
        kalan = _havuz(lambda s: kripto_sembol(s, vis.al, simdi, KRIPTO_DIR, gunluk, durum.get(s, "YOK")),
                       [e["sembol"] for e in evren], isci, kilit, "kripto", vis.kisici)
    log(f"KRİPTO {kip.upper()} BİTTİ: {len(evren) - len(kalan)}/{len(evren)} parite tamam"
        f"{'; hatalı: ' + ' '.join(kalan) if kalan else ''}")
    return kalan


# ───────────────────────── envanter ─────────────────────────


def parquet_ozet(f: Path) -> tuple[int, pd.Timestamp | None, pd.Timestamp | None]:
    """Satır sayısı + index min/max — mümkünse yalnız parquet istatistiklerinden (veri okunmadan)."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(f)
    md = pf.metadata
    if md.num_rows == 0:
        return 0, None, None
    try:
        meta = json.loads(pf.schema_arrow.metadata[b"pandas"])
        j = pf.schema_arrow.names.index(meta["index_columns"][0])
        mn = mx = None
        for i in range(md.num_row_groups):
            st = md.row_group(i).column(j).statistics
            if st is None or not st.has_min_max:
                raise ValueError("istatistik yok")
            mn = st.min if mn is None else min(mn, st.min)
            mx = st.max if mx is None else max(mx, st.max)
        return md.num_rows, pd.Timestamp(mn), pd.Timestamp(mx)
    except (KeyError, ValueError, TypeError, IndexError):
        idx = pd.read_parquet(f, columns=[]).index
        return md.num_rows, idx.min(), idx.max()


def _satir_say(f: Path) -> int:
    n = 0
    with open(f, "rb") as h:
        while b := h.read(1 << 24):
            n += b.count(b"\n")
    return n


def _ilk_son_alan(f: Path) -> tuple[str | None, str | None]:
    with open(f, "rb") as h:
        h.readline()
        ilk = h.readline().split(b",")[0].decode() or None
        h.seek(0, os.SEEK_END)
        h.seek(max(0, h.tell() - 4096))
        satirlar = [s for s in h.read().splitlines() if s.strip()]
    son = satirlar[-1].split(b",")[0].decode() if satirlar else None
    return ilk, son


def _ts(x) -> str | None:
    return None if x is None or pd.isna(x) else pd.Timestamp(x).isoformat()


def dizin_ozet(dizin: Path, sembol: Callable[[str], str], tur: str = "parquet") -> dict:
    dizin = Path(dizin)
    o: dict[str, Any] = {"yol": str(dizin), "sembol": 0, "dosya": 0, "bos_dosya": 0, "satir": 0, "bas": None, "son": None, "bayt": 0}
    if not dizin.exists():
        return o
    dolu, bas, son = set(), None, None
    desen = "*.parquet" if tur == "parquet" else "*.csv"
    for f in sorted(dizin.glob(desen)):
        if f.name.startswith("_"):
            continue
        o["dosya"] += 1
        o["bayt"] += f.stat().st_size
        if tur == "parquet":
            n, a, z = parquet_ozet(f)
        else:
            n = max(_satir_say(f) - 1, 0)
            a, z = (pd.Timestamp(x) if x else None for x in _ilk_son_alan(f)) if n else (None, None)
        o["satir"] += n
        if not n:
            o["bos_dosya"] += 1
            continue
        dolu.add(sembol(f.name))
        bas = a if bas is None or (a is not None and a < bas) else bas
        son = z if son is None or (z is not None and z > son) else son
    o.update(sembol=len(dolu), bas=_ts(bas), son=_ts(son))
    return o


def _yil_sembolu(ad: str) -> str:
    return ad.rsplit("_", 1)[0]


def envanter(kok: Path = KOK, yol: Path | None = None) -> dict:
    kok = Path(kok)
    k = {
        "sip_1m": {"aciklama": "Alpaca SIP 1 dk, normal seans, bölünme düzeltmeli; 520 sembol (bugünün listesi), 2016→",
                   **dizin_ozet(kok / "sip_1m", _yil_sembolu)},
        "kripto_1m": {"aciklama": "Binance spot 1 dk (data.binance.vision, CHECKSUM doğrulamalı), 24/7; "
                                  "listeden çıkmış pariteler dahil, 2017→",
                      **dizin_ozet(kok / "kripto_1m", _yil_sembolu)},
        "alpaca_1m_iex": {"aciklama": "Alpaca IEX 1 dk (yalnız IEX borsası, seyrek), 2 yıl — eski küme (Tur-94)",
                          **dizin_ozet(kok / "alpaca_1m_iex", lambda a: a.split("_1m_")[0], tur="csv")},
        "noral_282m_sip_rth": {"aciklama": "Tur-107 SIP 1 dk, 30 sembol, 2016-10-06→2026-10-05 — sip_1m'nin alt kümesi "
                                           "(toplam satıra katılmaz)",
                               **dizin_ozet(kok / "noral_282m" / "sip_rth", _yil_sembolu)},
    }
    meta = kok / META_CSV.name
    if meta.exists():
        m = pd.read_csv(meta, usecols=["symbol", "entry_time"])
        t = pd.to_datetime(m["entry_time"], errors="coerce")
        k["meta_dataset_hist_1m_2y_orta"] = {
            "aciklama": "etiketli aday satırları (özellik + 5 dk etiket), Tur-94 — türetilmiş, ham bar değil",
            "yol": str(meta), "sembol": int(m["symbol"].nunique()), "dosya": 1, "bos_dosya": 0, "satir": len(m),
            "bas": _ts(t.min()), "son": _ts(t.max()), "bayt": meta.stat().st_size}
    for ad, alt in (("sip_1m", "sip_1m"), ("kripto_1m", "kripto_1m")):
        if (kok / alt / "_kilit").exists():
            k[ad]["durum"] = "doldurma/güncelleme sürüyor (kilit var)"
    bekleyen = kok / "sip_1m" / "_bolunme_bekleyen.json"
    if bekleyen.exists():
        k["sip_1m"]["bolunme_bekleyen"] = json.loads(bekleyen.read_text(encoding="utf-8"))
    sonuc = {
        "uretim": datetime.now().isoformat(timespec="seconds"), "kok": str(kok), "kaynaklar": k,
        "toplam": {"ham_bar": sum(k[a]["satir"] for a in ("sip_1m", "kripto_1m", "alpaca_1m_iex")),
                   "bayt": sum(v["bayt"] for v in k.values())},
    }
    yaz_json(yol or kok / ENVANTER.name, sonuc)
    return sonuc


# ───────────────────────── komut satırı ─────────────────────────


def main(argv: list[str] | None = None) -> int:
    global _LOG_DOSYA
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    alt = ap.add_subparsers(dest="komut", required=True)
    h = alt.add_parser("hisse", help="Alpaca SIP 1 dk geriye dönük doldurma")
    h.add_argument("--semboller", default="", help="virgüllü; boş = alpaca_1m_iex evreni (520)")
    k = alt.add_parser("kripto", help="Binance arşivi geriye dönük doldurma")
    k.add_argument("--evren-yenile", action="store_true", help="_evren.json'u yeniden hesapla")
    g = alt.add_parser("guncelle", help="en yeni barları ekle (hisse + kripto) ve envanteri yenile")
    g.add_argument("--yalniz", choices=["hisse", "kripto"], default=None)
    alt.add_parser("envanter", help="~/nihai_hist/veri_envanteri.json")
    for p in (h, g):
        p.add_argument("--istek-dk", type=int, default=150, help="Alpaca istek/dk tavanı (hesap sınırı 200, hub ile ortak)")
        p.add_argument("--isci", type=int, default=2)
    k.add_argument("--isci", type=int, default=4)
    for p in (h, k, g, alt.choices["envanter"]):
        p.add_argument("--gunluk", default=None, help="günlük dosyası (varsayılan ~/nihai_hist/_gunluk/<komut>.log)")
    a = ap.parse_args(argv)
    _LOG_DOSYA = disarida(Path(a.gunluk) if a.gunluk else GUNLUK_DIR / f"{a.komut}.log")
    _LOG_DOSYA.parent.mkdir(parents=True, exist_ok=True)
    kod = 0
    try:
        if a.komut == "hisse":
            sem = [s for s in a.semboller.split(",") if s] or hisse_evreni()
            kod = 1 if hisse_calistir(sem, a.istek_dk, a.isci) else 0
        elif a.komut == "kripto":
            kod = 1 if kripto_calistir(a.isci, gunluk=False, evren_yenile=a.evren_yenile) else 0
        elif a.komut == "guncelle":
            log("GÜNCELLEME başladı")
            for kaynak in ("hisse", "kripto"):
                if a.yalniz and a.yalniz != kaynak:
                    continue
                try:
                    if kaynak == "hisse":
                        hata = hisse_calistir(hisse_evreni(), a.istek_dk, a.isci, guncelle=True)
                    else:
                        hata = kripto_calistir(4, gunluk=True)
                    kod |= 1 if hata else 0
                except KilitMesgul as e:
                    log(f"{kaynak}: başka bir koşu sürüyor, ATLANDI ({e})")
        if a.komut in ("guncelle", "envanter"):
            env = envanter()
            for ad, v in env["kaynaklar"].items():
                log(f"ENVANTER {ad}: {v['sembol']} sembol, {v['satir']:,} satır, {v['bas']} → {v['son']}, "
                    f"{v['bayt'] / 1e9:.2f} GB")
            log(f"ENVANTER toplam ham bar {env['toplam']['ham_bar']:,}, {env['toplam']['bayt'] / 1e9:.2f} GB")
    except KilitMesgul as e:
        log(f"DURDU: başka bir koşu sürüyor ({e})")
        return 2
    return kod


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout

    ensure_utf8_stdout()
    try:
        raise SystemExit(main())
    except Exception:  # zamanlanmış görev pythonw ile konsolsuz koşar → iz yalnız günlükte kalır
        import traceback

        log("BEKLENMEDİK HATA:\n" + traceback.format_exc())
        raise SystemExit(3) from None
