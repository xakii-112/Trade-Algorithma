"""
hub_server.py — Process-dışı veri hub'ı (market-data gateway).

Tek bir upstream sağlayıcıya (varsayılan: alpaca_stream = 1 WebSocket bağlantısı)
bağlanır, bar/quote/opsiyon verisini yerel HTTP'den sunar. Birden çok proje/varyant
(ör. ana proje + HighWR70 kopyası) `DATA_PROVIDER=hub` ile buradan okur:

    • 1 Alpaca bağlantısı (eşzamanlı-bağlantı limiti sorunu biter)
    • iki projeye ÖZDEŞ veri (adil canlı A/B)
    • ~yarı API çağrısı (hub CachingProvider ile cache'ler)

Upstream ASLA 'hub' olamaz (kendine referans) — HUB_UPSTREAM_PROVIDER ile ayarlanır,
varsayılan alpaca_stream. Hub düşerse projelerin HubProvider'ı yfinance'e düşer (çökmez).

Kullanım:
    .venv\\Scripts\\python.exe hub_server.py
    # → http://127.0.0.1:8799  (HUB_HOST/HUB_PORT ile değişir)

.env:
    HUB_HOST=127.0.0.1   HUB_PORT=8799   HUB_UPSTREAM_PROVIDER=alpaca_stream
"""
from __future__ import annotations

import math
import os
import re
import threading
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

from nihai.console import ensure_utf8_stdout

load_dotenv()

# Tur-106 (BULGU-106-3): elle blok yalnız stdout'u çeviriyordu; loguru'nun varsayılan çıkışı
# stderr'dir ve bekçi onu logs/hub_server.err.log'a yönlendirir → dosyanın satırlarının ~%26'sı
# cp1254 baytı taşıyordu ("�ekme hatas�"). Ortak yardımcı iki akışı da çevirir.
ensure_utf8_stdout()

# NOT: importlar load_dotenv()'den SONRA — config modülü import anında env okur,
# bu yüzden .env önce yüklenmeli (E402 bilinçli olarak susturuldu).
from fastapi import FastAPI, Request, Response  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from loguru import logger  # noqa: E402

from nihai.config import HUB_HOST, HUB_PORT, HUB_UPSTREAM_PROVIDER, LOG_DIR  # noqa: E402
from nihai.data import data_provider as _dp  # noqa: E402
from nihai.data.data_provider import get_provider  # noqa: E402
from nihai.data.yol_guvenligi import guvenli_sembol  # noqa: E402

# Operasyon/failover loglarını kalıcı dosyaya da yaz (konsola ek olarak). '[failover]
# secondary ... kullanildi: SYM.method' uyarıları burada birikir → hangi sembolün/
# metodun neden yedeğe düştüğü sonradan incelenebilir. Rotasyon+retention disk şişirmez.
# Konum = config.LOG_DIR (proje kökü/logs): eski os.getcwd()/logs hangi klasörden
# başlatılırsa oraya 'logs/' saçıyordu (CWD'ye bağımlı).
logger.add(LOG_DIR / "hub.log", rotation="10 MB", retention=5,
           encoding="utf-8", level="INFO", enqueue=True, backtrace=False, diagnose=False)

if HUB_UPSTREAM_PROVIDER == "hub":
    raise SystemExit("[hub] HUB_UPSTREAM_PROVIDER 'hub' olamaz (kendine referans). "
                     "alpaca_stream / alpaca / yfinance kullan.")

def _env_int(ad: str, varsayilan: int, lo: int = 1, hi: int = 100_000) -> int:
    raw = os.getenv(ad)
    if raw is None or not raw.strip():
        return varsayilan
    try:
        v = int(raw.strip())
    except ValueError:
        return varsayilan
    return max(lo, min(hi, v))


app = FastAPI(title="NihaiAlgoritma Data Hub", version="1.0")
_provider = None
_KURULUM_KILIDI = threading.Lock()
HUB_LOOKBACK_MAX = _env_int("HUB_LOOKBACK_MAX", 10000, lo=1, hi=100_000)
# Tur-131 (BULGU-131-B16): `$` satır sonunu da eşler ("1h\n" geçiyordu) ve "0m"/"0d" sıfır süreliydi →
# fullmatch + baştaki rakam 1-9.
_ARALIK = re.compile(r"[1-9]\d{0,2}(m|min|h|d|wk|mo)")
_EXPIRY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_IZINLI_HOSTLAR = frozenset({"localhost", "127.0.0.1", "::1", "[::1]", "testserver"}) | (
    frozenset({HUB_HOST.strip().lower()}) if HUB_HOST.strip() and HUB_HOST.strip() != "0.0.0.0" else frozenset()
)


def _host_adi(deger: str) -> str:
    h = (deger or "").strip().lower()
    if h.startswith("["):
        kapanis = h.find("]")
        return h[:kapanis + 1] if kapanis != -1 else h
    return h.split(":", 1)[0]


@app.middleware("http")
async def _yerel_guvenlik(request: Request, call_next):
    """Tur-200 (17Y-5): DNS rebinding ve dış web sayfası CSRF/kotatüketim koruması.
    Tarayıcı dışı istemciler (Python/PowerShell/curl) Origin/Sec-Fetch-Site göndermez."""
    hosts = request.headers.getlist("host")
    if len(hosts) > 1:
        return JSONResponse({"error": "gecersiz host"}, status_code=403)
    if hosts:
        h = _host_adi(hosts[0])
        if h not in _IZINLI_HOSTLAR:
            return JSONResponse({"error": "izin verilmeyen host"}, status_code=403)
    origin = (request.headers.get("origin") or "").strip()
    if origin:
        try:
            o_host = _host_adi(urlparse(origin).netloc)
        except ValueError:
            o_host = ""
        if o_host not in _IZINLI_HOSTLAR:
            return JSONResponse({"error": "capraz koken reddedildi"}, status_code=403)
    else:
        sfs = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if sfs in ("cross-site", "same-site"):
            return JSONResponse({"error": "capraz koken reddedildi"}, status_code=403)
    return await call_next(request)


def provider():
    """Upstream sağlayıcıyı tek sefer kur (lazy). get_provider failover+cache sarmalar;
    alpaca_stream ise WS thread'i burada (tek process'te) başlar.

    Tur-130 (BULGU-130-19): kilitsiz tembel kurulum; ASGI thread havuzundaki eşzamanlı ilk istekler BİRDEN ÇOK
    sağlayıcı (= birden çok Alpaca WebSocket) kurup tek-bağlantı sınırını kırabiliyordu → çift denetimli kilit."""
    global _provider
    if _provider is None:
        with _KURULUM_KILIDI:
            if _provider is None:
                _provider = get_provider(HUB_UPSTREAM_PROVIDER, with_failover=True, with_cache=True)
                logger.info(f"[hub] upstream hazır: {_provider.name}")
    return _provider


def _sonlu(v):
    """JSON'a girecek sayı: NaN/±inf/bool → None (Tur-130/Tur-200)."""
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


@app.get("/health")
def health():
    p = provider()
    stats = getattr(p, "source_stats", lambda: {})()
    return {"status": "ok", "upstream": HUB_UPSTREAM_PROVIDER, "provider": p.name, "source": stats,
            "pid": os.getpid(), "service_root": str(Path(__file__).resolve().parents[2])}


@app.get("/streams")
def streams():
    return {"streams": _dp.stream_status(provider()), "upstream": HUB_UPSTREAM_PROVIDER}


def _temiz_sembol(symbol: str) -> str | None:
    try:
        return guvenli_sembol(symbol, slash=True)
    except ValueError:
        return None


@app.get("/bars")
def bars(symbol: str, interval: str = "1h", lookback: int = 200):
    # Tur-130 (BULGU-130-19): doğrulama yoktu — lookback=-5 `tail(-5)` ile ilk 5 HARİÇ tüm satırları, 10.000.000
    # upstream kota/bellek tüketimini getiriyordu. Tur-186 (14Y-8): sembol yol/aygıt adı doğrulaması eklendi.
    sym = _temiz_sembol(symbol)
    if sym is None:
        return Response('{"error":"gecersiz sembol"}', status_code=400, media_type="application/json")
    if isinstance(lookback, bool) or not 1 <= int(lookback) <= HUB_LOOKBACK_MAX or not _ARALIK.fullmatch(str(interval)):
        return Response('{"error":"gecersiz parametre"}', status_code=422, media_type="application/json")
    try:
        df = provider().get_bars(sym, interval, lookback)
    except Exception as exc:  # noqa: BLE001 — Tur-200 (17Y-5): ham 500 yerine temiz 502
        logger.warning(f"[hub] /bars upstream hatası ({sym}): {type(exc).__name__}")
        return Response('{"error":"upstream hatasi"}', status_code=502, media_type="application/json")
    if df is None or df.empty:
        return Response('{"columns":[],"index":[],"data":[]}', media_type="application/json")
    return Response(df.to_json(orient="split", date_format="iso"), media_type="application/json")


@app.get("/quote")
def quote(symbol: str):
    sym = _temiz_sembol(symbol)
    if sym is None:
        return Response('{"error":"gecersiz sembol"}', status_code=400, media_type="application/json")
    try:
        q = provider().get_quote(sym)
    except Exception as exc:  # noqa: BLE001 — Tur-200 (17Y-5)
        logger.warning(f"[hub] /quote upstream hatası ({sym}): {type(exc).__name__}")
        return Response('{"error":"upstream hatasi"}', status_code=502, media_type="application/json")
    if q is None:
        return {}
    ts = q.timestamp
    return {"symbol": q.symbol, "bid": _sonlu(q.bid), "ask": _sonlu(q.ask), "last": _sonlu(q.last),
            "spread_measured": q.spread_measured,
            "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts)}


@app.get("/options")
def options(symbol: str, expiry: str | None = None):
    sym = _temiz_sembol(symbol)
    if sym is None:
        return Response('{"error":"gecersiz sembol"}', status_code=400, media_type="application/json")
    if expiry is not None and expiry != "":
        exp_s = str(expiry).strip()
        if not _EXPIRY_RE.fullmatch(exp_s):
            return Response('{"error":"gecersiz expiry"}', status_code=422, media_type="application/json")
        try:
            date.fromisoformat(exp_s)
        except ValueError:
            return Response('{"error":"gecersiz expiry"}', status_code=422, media_type="application/json")
        expiry = exp_s
    try:
        ch = provider().get_option_chain(sym, expiry)
    except Exception as exc:  # noqa: BLE001 — Tur-200 (17Y-5)
        logger.warning(f"[hub] /options upstream hatası ({sym}): {type(exc).__name__}")
        return Response('{"error":"upstream hatasi"}', status_code=502, media_type="application/json")
    if not ch:
        return {}
    out: dict = {"expiry": ch.get("expiry"), "underlying_price": _sonlu(ch.get("underlying_price")),
                 "all_expiries": ch.get("all_expiries"), "option_source": ch.get("option_source")}
    for side in ("calls", "puts"):
        d = ch.get(side)
        out[side] = (d.to_json(orient="split", date_format="iso")
                     if (d is not None and hasattr(d, "empty") and not d.empty) else "")
    return out


@app.get("/asset_flags")
def asset_flags(symbol: str):
    """`shortable` / `easy_to_borrow` / `marginable` (Madde 30 — SHORT ön koşulu).

    Tur-58: hub bu bayrakları SUNMUYORDU → `DATA_PROVIDER=hub` koşan her süreç,
    hub'ın zaten kurulu Alpaca bağlantısını kullanmak yerine KENDİ trading istemcisini
    kurmak zorunda kalıyordu (hub'ın "tek upstream" amacı tam da bunu önlemek).

    Bayrak okunamazsa `{}` döner — istemci tarafında **None**'a çevrilir. "Bilinmiyor"
    ile "satılabilir" aynı şey DEĞİLDİR (Tur-31 disiplini); bu yüzden burada asla
    varsayılan bir bayrak uydurulmaz."""
    sym = _temiz_sembol(symbol)
    if sym is None:
        return Response('{"error":"gecersiz sembol"}', status_code=400, media_type="application/json")
    try:
        flags = _dp.asset_flags(sym, provider())
    except Exception as exc:  # noqa: BLE001 — Tur-200 (17Y-5)
        logger.warning(f"[hub] /asset_flags upstream hatası ({sym}): {type(exc).__name__}")
        return Response('{"error":"upstream hatasi"}', status_code=502, media_type="application/json")
    return flags or {}


def main():
    import uvicorn
    logger.info(f"[hub] başlıyor → http://{HUB_HOST}:{HUB_PORT}  (upstream={HUB_UPSTREAM_PROVIDER})")
    provider()   # uvicorn bloke etmeden önce upstream'i (ve WS thread'ini) ayağa kaldır
    uvicorn.run(app, host=HUB_HOST, port=HUB_PORT, log_level="warning")


if __name__ == "__main__":
    main()
