"""
option_archive.py — OPSİYON ZİNCİRİ ARŞİVİ: geçmişi SATIN ALAMIYORSAN BUGÜNDEN BİRİKTİR.

NEDEN (Tur-59, dış rapor A2): sistemin opsiyon veri kaynakları arasında **tarihsel akış
YOK**. DoltHub `option_chain` gerçek bid/ask + tam greek taşır ama **AÇIK POZİSYON (OI) ve
HACİM KOLONU YOKTUR** (CLAUDE.md, Tur-54) → put/call oranı, olağandışı aktivite ve $GEX
gibi AKIŞ ölçüleri o kaynaktan tarihsel olarak HESAPLANAMAZ. Alpaca OPRA + yfinance ise
OI ve hacmi verir ama **yalnız ANLIK** — dün ne olduğunu soramazsın.

`nihai/ai/option_flow.py` (Tur-57) bu ölçüleri hesaplayabiliyor; eksik olan tek şey
GEÇMİŞTİ. Tarihsel OPRA akışı ücretli ve pahalıdır; ücretsiz ve kesin olan tek yol
**bugünden itibaren günlük anlık görüntü biriktirmek**tir. Bu modül onu yapar.

NE YAPMAZ: kenar iddia etmez, karar yoluna bağlanmaz, mevcut hiçbir ölçümü değiştirmez.
Ürettiği şey bir VERİ SETİDİR; o veri setinden bir aile çıkarılacaksa `research/edge_lab`
kanıt kapısından geçmeli ve defterin `n_trials` sayacını artırmalıdır (Tur-55).

ŞEMA (günlük, gzip'li CSV — `option_chain_YYYY-MM-DD.csv.gz`):
    asof · symbol · spot · expiry · strike · cp · bid · ask · last · iv ·
    delta · gamma · theta · vega · open_interest · volume · source

- `asof` yazım anının ISO damgasıdır (UTC değil YEREL — dosya adı zaten günü taşır).
- Aynı gün birden çok kez koşulursa satırlar EKLENİR (gün içi kesitler); tüketici
  `asof`u okuyarak istediği kesiti seçer. Tekilleştirme YAPILMAZ: iki kesit arasındaki
  OI/hacim FARKI tam da ölçülmek istenen şeydir.
- Ölçülemeyen alan BOŞ kalır, 0 YAZILMAZ (Tur-31/56: ölçüm yokluğu ölçüm gibi sunulamaz —
  OI'si bilinmeyen bir kontrat "OI=0" değildir).

DİZİN: `OPTION_ARCHIVE_DIR` (varsayılan `DATA_DIR/option_archive`). Varsayılanın
OneDrive içinde olması BİLİNÇLİDİR: bu arşiv yeniden ÜRETİLEMEZ (dünün zinciri yarın
alınamaz), yani senkronlanması bir maliyet değil bir YEDEKTİR — 10 GB'lık DoltHub
önbelleğinden (yeniden indirilebilir) farkı budur. Ölçek büyürse env ile taşınır.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import os
import shutil
import sys
import uuid
import zlib
from datetime import date, datetime
from pathlib import Path

from nihai.config import DATA_DIR

FIELDS = ["asof", "symbol", "spot", "expiry", "strike", "cp", "bid", "ask", "last",
          "iv", "delta", "gamma", "theta", "vega", "open_interest", "volume", "source"]

# yfinance/Alpaca zincir kolonları → arşiv alanları (TEK kaynak).
_COLMAP = {
    "strike": "strike", "bid": "bid", "ask": "ask", "lastPrice": "last",
    "impliedVolatility": "iv", "delta": "delta", "gamma": "gamma",
    "theta": "theta", "vega": "vega", "openInterest": "open_interest",
    "volume": "volume",
}


def archive_dir() -> Path:
    d = os.getenv("OPTION_ARCHIVE_DIR")
    return Path(d) if d else (DATA_DIR / "option_archive")


def _num(v) -> str:
    """Sonlu sayı → yuvarlanmış metin; aksi halde BOŞ (uydurma 0 yok)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return ""
    if f != f or f in (float("inf"), float("-inf")):
        return ""
    return f"{f:.6g}"


def chain_rows(symbol: str, chain: dict, *, asof: str, spot: float | None = None) -> list[dict]:
    """Bir zincir sözlüğünü arşiv satırlarına çevir (SAF fonksiyon, I/O yok).

    `chain` `DataProvider.get_option_chain` çıktısıdır: `{"expiry", "calls", "puts", ...}`.
    Beklenen kolonu olmayan zincir BOŞ liste döndürür (istisna değil — fail-soft)."""
    if not chain:
        return []
    expiry = str(chain.get("expiry") or "")
    src = str(chain.get("option_source") or "yfinance")
    out: list[dict] = []
    for side, cp in (("calls", "C"), ("puts", "P")):
        df = chain.get(side)
        if df is None or getattr(df, "empty", True):
            continue
        cols = [c for c in _COLMAP if c in df.columns]
        for rec in df[cols].to_dict("records"):
            row = {"asof": asof, "symbol": symbol, "spot": _num(spot),
                   "expiry": expiry, "cp": cp, "source": src}
            row.update({_COLMAP[c]: _num(rec.get(c)) for c in cols})
            for f in FIELDS:
                row.setdefault(f, "")
            out.append(row)
    return out


# Tur-200 (17Y-6): bozuk/kesik gzip üyesinin okumada fırlatabileceği hatalar. `zlib.error` OSError DEĞİLDİR — bozuk
# deflate verisi (kesik değil, bit hatası) eskiden yakalanmadan yukarı çıkıyordu.
_GZIP_HATALARI = (EOFError, gzip.BadGzipFile, zlib.error, OSError)


def _gzip_saglam(path: Path) -> bool:
    """Mevcut gzip dosyası SONUNA KADAR açılabiliyor mu (bütün üyeler; yalnız sıkıştırma katmanı, metin çözülmez)."""
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1 << 20):
                pass
    except _GZIP_HATALARI:
        return False
    return True


def _kurtarilan_satirlar(path: Path) -> list[dict]:
    """Bozuk dosyanın bozulma noktasına kadarki TAM satırları (`read_day` ile aynı okuma; kesik kuyruk atılır)."""
    out: list[dict] = []
    try:
        with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
            for satir in csv.DictReader(f):
                out.append(satir)
    except (*_GZIP_HATALARI, UnicodeDecodeError, csv.Error):
        pass
    return out


def _atomik_yeniden_yaz(path: Path, satirlar: list[dict]) -> None:
    """Başlık + satırları aynı dizinde benzersiz geçici dosyaya tek gzip üyesi olarak yaz, fsync, `os.replace`."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp.gz")
    try:
        with open(tmp, "wb") as ham:
            with gzip.open(ham, "wt", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                w.writeheader()
                w.writerows(satirlar)
            ham.flush()
            os.fsync(ham.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_rows(rows: list[dict], *, day: date | None = None,
               out_dir: Path | None = None) -> Path | None:
    """Satırları o günün gzip'li CSV'sine EKLE. Dosya yolu (yazıldıysa) döner.

    gzip append doğrudan desteklenir (çoklu üye akışı): `gzip.open(..., "at")` yeni bir
    gzip ÜYESİ yazar ve `gzip.open(..., "rt")` üyeleri şeffafça birleştirerek okur —
    yani dosyayı yeniden yazmadan gün içi kesit eklenebilir. Başlık yalnız ilk üyeye
    yazılır (çünkü okurken tek akış görünür)."""
    if not rows:
        return None
    d = out_dir or archive_dir()
    d.mkdir(parents=True, exist_ok=True)
    # Tur-130 (BULGU-130-65): gün `date.today()` (yerel TR) idi → ABD seansı TR gece yarısını aştığında kesit ertesi
    # günün dosyasına düşüyordu; piyasa günü ET'dir. Eşzamanlı iki ekleme gzip üyelerini iç içe geçirebiliyordu →
    # süreçler arası dosya kilidi.
    if day is None:
        from nihai.data.market_calendar import now_et
        day = now_et().date()
    # Tur-134 (BULGU-134-M4, Gemini 6. denetim): `datetime` `date`in alt sınıfıdır → `isoformat()` saat taşıyordu
    # (`2026-12-04T10:30:00`; Windows dosya adında `:` geçersiz → OSError). Gün her zaman takvim günüdür.
    if isinstance(day, datetime):
        day = day.date()
    path = d / f"option_chain_{day.isoformat()}.csv.gz"
    from nihai.atomic_io import dosya_kilidi
    with dosya_kilidi(path):
        fresh = not path.exists() or path.stat().st_size == 0
        # Tur-200 (17Y-6): kesik/bozuk bir üyenin ARKASINA eklenen yeni üye okumada asla görülmüyordu (`read_day` ilk
        # bozuk üyede durur) → o günün sonraki bütün kesitleri sessizce kayboluyordu. Ekleme öncesi dosya sonuna kadar
        # doğrulanır; bozuksa sağlam satırlar + yeni satırlar tek üyeli yeni dosyaya atomik olarak yazılır. Sağlam
        # dosyada eski hızlı ekleme yolu aynen kalır.
        if not fresh and not _gzip_saglam(path):
            kurtarilan = _kurtarilan_satirlar(path)
            try:
                shutil.copy2(path, path.with_name(path.name + ".bozuk"))
            except OSError:
                pass
            _atomik_yeniden_yaz(path, kurtarilan + list(rows))
            print(f"[opt-arşiv] {path.name}: bozuk gzip onarıldı ({len(kurtarilan)} sağlam satır korundu, "
                  f"{len(rows)} yeni satır eklendi)", file=sys.stderr)
            return path
        with gzip.open(path, "at", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if fresh:
                w.writeheader()
            w.writerows(rows)
    return path


def read_day(day: date | str, out_dir: Path | None = None) -> list[dict]:
    """Bir günün arşivini oku (tüketici tarafı; yoksa boş liste)."""
    d = out_dir or archive_dir()
    # Tur-132 (BULGU-132-2, Gemini 5. denetim K2): `str` gün doğrulanmıyordu — `read_day("/../../secret")`
    # `option_chain_/../../secret.csv.gz` kurup Windows'un ".." çözümüyle `out_dir` DIŞINDAKİ dosyayı okuyordu.
    # Gün artık ISO tarihine ayrıştırılır; geçersiz metin `ValueError` (yol_guvenligi sözleşmesi).
    if isinstance(day, datetime):          # Tur-134 (M4): saat taşıyan gün sessizce [] dönüyordu
        day = day.date()
    if isinstance(day, date):
        key = day.isoformat()
    else:
        try:
            key = date.fromisoformat(str(day).strip()[:10]).isoformat()
        except ValueError:
            raise ValueError(f"geçersiz arşiv günü (ISO tarih bekleniyor): {day!r}") from None
        if str(day).strip() != key:
            raise ValueError(f"geçersiz arşiv günü (ISO tarih bekleniyor): {day!r}")
    path = d / f"option_chain_{key}.csv.gz"
    if not path.exists():
        return []
    # Tur-130 (BULGU-130-65): yarıda kesilen SON gzip üyesi (çökme/kesinti) `EOFError` ile GÜNÜN TAMAMINI okunamaz
    # yapıyordu. Önceki (tam) üyelerin satırları korunur, kesik kuyruk atılır ve bildirilir.
    out: list[dict] = []
    try:
        with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
            for satir in csv.DictReader(f):
                out.append(satir)
    except (EOFError, gzip.BadGzipFile, zlib.error, OSError) as e:   # Tur-200 (17Y-6): zlib.error OSError değildir
        print(f"[opt-arşiv] {path.name}: kesik/bozuk kuyruk atlandı ({type(e).__name__}); {len(out)} satır okundu",
              file=sys.stderr)
    return out


def seans_basladi(dt: datetime | None = None) -> bool:
    """Bugün (ET) NYSE seansı var ve açılmış mı? Değilse zincir ÖNCEKİ seansındır; bugünün dosyasına yazılırsa aynı OI/hacim
    iki güne sayılır (Tur-204, BULGU-204-15: 12:00 TR görevi açılıştan önce, tatil koşuları kapalı günde yazıyordu)."""
    from nihai.data.market_calendar import NYSE, _et
    t = _et(dt)
    try:
        gun = t.date().isoformat()
        return bool(NYSE.is_session(gun)) and t >= NYSE.session_open(gun).to_pydatetime()
    except Exception:  # noqa: BLE001 — takvim aralığı dışı: ölçülemeyen gün yazılmaz
        return False


def snapshot(symbols: list[str], *, provider=None, expiries: int = 1,
             out_dir: Path | None = None) -> dict:
    """Sembol listesi için anlık zinciri çek ve arşive ekle. Karne döndürür.

    `expiries` kaç vadenin alınacağıdır. **Varsayılan 1'dir ve bu bir maliyet kararıdır:**
    her ek vade bir sağlayıcı çağrısı demektir ve akış ölçüleri (GEX/PCR/UOA) ağırlıklı
    olarak en yakın vadede yoğunlaşır. Daha geniş yüzey isteyen çağıran sayıyı artırır."""
    if provider is None:
        from nihai.data.data_provider import get_provider
        provider = get_provider()
    # Tur-131 (BULGU-131-O8): dosya günü ET (Tur-130), satır damgası YEREL saatti → TR gece yarısından sonra satır
    # ertesi günü taşıyordu. Damga ET duvar saatidir (eski satırlar yerel saatlidir).
    from nihai.data.market_calendar import now_et_naive
    asof = now_et_naive().isoformat(timespec="seconds")
    rows: list[dict] = []
    ok, fail = 0, 0
    for sym in symbols:
        spot = None
        try:
            q = provider.get_quote(sym)
            spot = float(getattr(q, "last", 0) or 0) or None
        except Exception:
            spot = None
        exps: list[str | None] = [None]
        try:
            first = provider.get_option_chain(sym)
            alls = first.get("all_expiries") or []
            if expiries > 1 and alls:
                # Tur-130 (BULGU-130-65): ilk (en yakın vade) zincir atılıp döngüde YENİDEN çekiliyordu (fazladan istek).
                r0 = chain_rows(sym, first, asof=asof, spot=spot)
                rows.extend(r0)
                ok += 1 if r0 else 0
                fail += 0 if r0 else 1
                ilk_vade = first.get("expiry")
                exps = [e for e in alls[:expiries] if e != ilk_vade][: max(0, expiries - 1)]
            else:
                r = chain_rows(sym, first, asof=asof, spot=spot)
                rows.extend(r)
                ok += 1 if r else 0
                fail += 0 if r else 1
                continue
        except Exception as e:                                    # noqa: BLE001
            print(f"[opt-arşiv] {sym}: zincir alınamadı ({e})", file=sys.stderr)
            fail += 1
            continue
        for exp in exps:
            try:
                ch = provider.get_option_chain(sym, exp)
                r = chain_rows(sym, ch, asof=asof, spot=spot)
                rows.extend(r)
                ok += 1 if r else 0
                fail += 0 if r else 1
            except Exception as e:                                # noqa: BLE001
                print(f"[opt-arşiv] {sym} {exp}: {e}", file=sys.stderr)
                fail += 1
    path = write_rows(rows, out_dir=out_dir)
    return {"asof": asof, "symbols": len(symbols), "rows": len(rows),
            "chains_ok": ok, "chains_fail": fail,
            "path": str(path) if path else None,
            "bytes": path.stat().st_size if path else 0}


def main() -> None:
    ap = argparse.ArgumentParser(
        description="OPRA/yfinance opsiyon zincirinin GÜNLÜK anlık arşivi (OI+hacim dahil)")
    ap.add_argument("--symbols", default=os.getenv("OPTION_ARCHIVE_SYMBOLS", "SPY,QQQ"),
                    help="virgülle ayrık semboller")
    ap.add_argument("--expiries", type=int, default=1, help="kaç vade (varsayılan 1)")
    ap.add_argument("--dir", default=None, help="çıktı dizini (vars: OPTION_ARCHIVE_DIR)")
    args = ap.parse_args()
    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if not seans_basladi():
        print("[opt-arşiv] bugün seans yok ya da henüz açılmadı: zincir önceki seansın, yazılmadı")
        return
    res = snapshot(syms, expiries=args.expiries,
                   out_dir=Path(args.dir) if args.dir else None)
    print(f"[opt-arşiv] {res['rows']} satır · zincir ok/fail={res['chains_ok']}/"
          f"{res['chains_fail']} · {res['bytes'] / 1e6:.2f} MB · {res['path']}")


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout

    ensure_utf8_stdout()
    main()
