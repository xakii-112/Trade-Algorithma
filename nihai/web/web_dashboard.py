import hmac
import ipaddress
import json
import math
import os
import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from loguru import logger
from pydantic import BaseModel, Field, StrictInt, field_validator

from nihai.atomic_io import atomic_write_text, tek_yazar_kilidi
from nihai.config import (
    CONFIG,
    DATA_DIR,
    DATA_PROVIDER,
    INITIAL_EQUITY,
    INTERVAL_MINUTES,
    LOG_DIR,
    OPTION_MODE,
    WEB_CORS_ORIGINS,
    WEB_HOST,
    WEB_PORT,
    WEB_TOKEN,
    get_sector,
)
from nihai.console import ensure_utf8_stdout
from nihai.data.data_provider import get_provider
from nihai.data.market_calendar import is_market_open, kapanmis_gunluk, now_et_naive
from nihai.execution.concurrency import PORTFOLIO_LOCK
from nihai.execution.state import StateStore
from nihai.risk.options_analyzer import GreekSet, PortfolioGreeks
from nihai.risk.position_manager import PositionManager, SlippageModel, sabit_hedefle_cikar
from nihai.runtime_strategy import settings as strategy_settings
from nihai.signals.strategy import Signal, SignalAction, is_quant_label


# Tur-135 (BULGU-135-8K3/8Y5/8M3, Gemini 8. denetim): Starlette'in JSON serileştiricisi `allow_nan=False` ile çalışır →
# yanıttaki TEK bir sonlu olmayan sayı (state.json'daki 1e305 × 1e4 = inf notional, defterdeki NaN stop, iki 1e308
# PnL'nin toplamı) uçlara HTTP 500 döndürüyor ve kalıcı DoS'a dönüşüyordu (/api/positions, /api/status,
# /api/predictions, /api/trades). Hızlı yol aynıdır; yalnız serileştirme hata verirse sonlu olmayan sayılar null'a
# çevrilip yeniden denenir (ölçülmemiş değer uydurulmaz). Girdi tarafı kapıları (open-position, state) ayrıca var.
def _json_sonlu(x: object) -> object:
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _json_sonlu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_sonlu(v) for v in x]
    return x


class _SonluJSONResponse(JSONResponse):
    def render(self, content: object) -> bytes:
        try:
            return super().render(content)
        except ValueError:
            return super().render(_json_sonlu(content))


# Setup FastAPI App
app = FastAPI(title="Nihai Algoritma - Premium Web Panel", default_response_class=_SonluJSONResponse)

# CORS: '*' + allow_credentials tarayıcılarca reddedilen geçersiz kombinasyondur. Panel
# yerel olduğundan origin'ler localhost'a kısıtlanır (WEB_CORS_ORIGINS ile genişletilebilir).
# Yine de '*' istenirse credentials kapatılır ki spec ihlali olmasın.
_cors_wildcard = "*" in WEB_CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=WEB_CORS_ORIGINS,
    allow_credentials=not _cors_wildcard,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Madde 44 — Web token koruması. WEB_TOKEN doluysa tüm mutasyon uçları (POST/PUT/
# DELETE/PATCH, /api/*) X-Auth-Token ister; pano JS same-origin token'ı otomatik gönderir
# (bkz. get_dashboard enjeksiyonu). WEB_TOKEN boşsa enforcement YOK → mevcut davranış
# birebir korunur (yalnızca localhost binding geçerli).
_MUTATING_METHODS = {"POST", "PUT", "DELETE", "PATCH"}

# Tur-58 (dış rapor §F) — token karşılaştırması ve KABA KUVVET freni.
#
# İki gerçek kusur vardı: (1) `!=` karşılaştırması ilk farklı baytta döner → uzaktan
# ölçülebilir bir zamanlama kanalıdır; (2) yanlış token için bir DENEME SINIRI yoktu,
# yani token uzunluğu ne olursa olsun sınırsız deneme yapılabiliyordu.
#
# **Yapılmayan ve neden:** 2FA / oturum süresi / RBAC. Bu pano `WEB_HOST` ile localhost'a
# bağlanan TEK operatörlü bir araçtır; rol yoktur, oturum yoktur, ikinci faktörü
# doğrulayacak kimlik sağlayıcısı yoktur. Onları eklemek koruma değil BAKIM YÜKÜ olurdu
# (YAGNI). Pano dış ağa açılacaksa doğru katman ters vekil (reverse proxy) + mTLS'tir,
# uygulama içi rol tablosu değil — bu karar burada yazılıdır ki bir sonraki tur yeniden
# tartışmasın.
_AUTH_FAIL_MAX = 10                 # bu kadar ardışık hatadan sonra
_AUTH_LOCK_SEC = 60.0               # bu kadar saniye kilitle (istemci IP'si başına)
_auth_fails: dict[str, tuple[int, float]] = {}      # ip → (ardışık hata, kilit bitişi)
_auth_lock = threading.Lock()


def _auth_ok(token: str, client: str) -> tuple[bool, str]:
    """(kabul, gerekçe). Sabit-zamanlı karşılaştırma + IP başına kilit.

    Tur-134 (BULGU-134-K3/Y32, Gemini 6./7. denetim): token TAŞIMAYAN istek bir tahmin denemesi değildir ama
    eskiden ardışık hata sayacını artırıyordu → token'sız GET atan Bülten sayfası (5 yenileme) ya da token'sız
    `predict-watchdog.ps1` (10 çağrı) 127.0.0.1'i 60 sn KİLİTLİYOR, geçerli token'lı acil `flatten`/`reset-killswitch`
    bile 429 alıyordu (kaba kuvvet freni operatöre karşı DoS'a dönüşüyordu). Boş token artık 401 alır ama sayılmaz;
    kaba kuvvet (boş olmayan yanlış token) aynen sayılır ve kilitlenir."""
    now = time.monotonic()
    with _auth_lock:
        fails, until = _auth_fails.get(client, (0, 0.0))
        if now < until:
            return False, "KILITLI"
        if not token:
            return False, "EKSIK"
        ok = hmac.compare_digest(token or "", WEB_TOKEN)
        if ok:
            _auth_fails.pop(client, None)
            return True, "OK"
        fails += 1
        until = now + _AUTH_LOCK_SEC if fails >= _AUTH_FAIL_MAX else 0.0
        _auth_fails[client] = (fails, until)
        return False, ("KILITLENDI" if until else "GECERSIZ")


# Tur-128 (BULGU-128-65, Gemini 3. tur): yan etkili GET uçları (diske yazar / dışarı istek atar). Token koruması
# yalnız POST/PUT/PATCH/DELETE'e bakıyordu → kimliksiz `GET /api/predictions/accuracy` (resolve varsayılan AÇIK)
# defteri yeniden yazıyor, `?refresh=1` tearsheet'i yeniden üretiyor, `?probe=true` Telegram'a istek atıyordu.
# (yol → (parametre, verilmezse varsayılan)). Parametre yan etkiyi KAPATIRSA (resolve=false) token aranmaz.
# Tur-130 (BULGU-130-13, Gemini 3. denetim): liste eksikti — `forward-test?resolve` (defteri yeniden yazar),
# `ai/brief?refresh` (LLM/dosya), `system/daily-summary?rebuild`, `quant/dispersion?fetch` (ağ) ve HER çağrıda
# powershell.exe başlatan `system/watchdogs` (parametre None = HER ZAMAN yan etkili). Pano `apiCall` token'ı her
# istekte gönderir → pano davranışı değişmez.
_GET_YAN_ETKI: dict[str, tuple[str | None, bool]] = {
    "/api/predictions/accuracy": ("resolve", True), "/api/tearsheet": ("refresh", False),
    "/api/telegram/status": ("probe", False), "/api/forward-test": ("resolve", False),
    "/api/ai/brief": ("refresh", False), "/api/system/daily-summary": ("rebuild", False),
    "/api/quant/dispersion": ("fetch", False), "/api/system/watchdogs": (None, True),
    "/api/quant/fundamentals": ("fetch", False),
    # Tur-132 (BULGU-132-Y13 + K1, Gemini 5. denetim): `quant/curve` her çağrıda 15 FRED CSV indirip diske yazıyor
    # (fetch=True) + 1.000 NSS uyumu koşuyor; `intel/symbol` events/insider önbelleğine yazıyor; üç ağır hesap ucu
    # (VaR geri testi, TDA, DCC) canlı döngüyle AYNI süreçte saniyelerce CPU tutuyor. Hepsi token arkasında
    # (parametresiz → her zaman). Pano `apiCall` token'ı her istekte gönderir → pano davranışı değişmez.
    "/api/quant/curve": (None, True), "/api/intel/symbol": (None, True),
    "/api/quant/var_geritest": (None, True), "/api/quant/tda": (None, True),
    "/api/quant/econometrics": (None, True),
    # Tur-134 (BULGU-134-Y31, Gemini 7. denetim): listede hiç olmayan dış-ağ / çok-iş-parçacıklı GET uçları —
    # `clock-drift` her çağrıda pool.ntp.org'a 3 sn bloklayıcı UDP, `orderflow/gex` 4 iş parçacığıyla 9 zincir isteği,
    # `quant/trend_portfoy` 8 iş parçacığıyla evrenin 600 günlük barlarını çekiyordu.
    "/api/system/clock-drift": (None, True), "/api/orderflow/gex": (None, True),
    "/api/quant/trend_portfoy": (None, True),
    # Tur-135 (BULGU-135-8Y2, Gemini 8. denetim): `quant/aileler` trend_portfoy'un ikizidir (8 iş parçacığı × 25 sembol
    # × 600 günlük bar dış-ağ) ama listede unutulmuştu → WEB_TOKEN açıkken bile kimliksiz tarama.
    "/api/quant/aileler": (None, True),
    # Tur-157 (BULGU-157-Y1, Gemini 9. nesil): kardeş uçlar unutulmuştu — `orderflow` (kripto sembolde 30 dk Binance yoklayan
    # arka plan kaydedicisi başlatır, hissede 8 iş parçacığıyla Alpaca kotası tüketir), `system/audit-chain` (her çağrıda
    # canlı zincirin ekleme kilidini ~194 ms tutar), `quant/smile` (7 ardışık Yahoo zinciri + 7 SVI/Dupire uyumu).
    "/api/orderflow": (None, True), "/api/system/audit-chain": (None, True), "/api/quant/smile": (None, True),
    # Tur-159 (10Y-1): kimliksiz/çapraz-köken GET ile diske yazan / dış ağ kotası tüketen / tam zincir doğrulayan uçlar.
    "/api/quant/portfolio": (None, True), "/api/options/chain": (None, True),
    "/api/quant/flow": (None, True), "/api/system/health": (None, True),
    "/api/quant/statarb": (None, True),
    # Tur-161 (11Y-7): dış ağ kotası tüketen veya ağır HMM/GARCH/BOCPD/MC CPU çalıştıran GET uçları.
    "/api/quant/vol": (None, True), "/api/quant/vol_cone": (None, True),
    "/api/quant/regime": (None, True), "/api/quant/mc": (None, True),
    "/api/var": (None, True), "/api/analyze": (None, True),
    "/api/intel/macro": (None, True), "/api/indicators/extended": (None, True),
    "/api/bars": (None, True), "/api/quote": (None, True),
    # Tur-166 (12Y-1): CPU / dış-ağ kotası tüketen kalan ağır quant GET uçları (options, risk, micro).
    "/api/quant/options": (None, True), "/api/quant/risk": (None, True),
    "/api/quant/micro": (None, True),
    # Tur-185 (13Y-3): ağır dosya taraması, dış ağ ve vergi raporu GET uçları.
    "/api/quant/drift": (None, True), "/api/hub/streams": (None, True),
    "/api/ai/learning": ("tail", False), "/api/ai/episodes/similar": (None, True),
    "/api/reports/tax-8949": (None, True), "/api/reports/tax-8949/download": (None, True),
    # Tur-199 (16K-1): 3B sahne/dışa aktarım (ağır ızgara taraması, CRR) ve Opsiyon Masası uçları (Yahoo zinciri,
    # GARCH/SVI uyumu) aynı süreçte CPU ve dış ağ kotası tüketiyordu. `/api/3b/katalog` salt-okunur → listede yok.
    "/api/3b/sahne": (None, True), "/api/3b/disa_aktar": (None, True),
    "/api/opsiyon/fiyatla": (None, True), "/api/opsiyon/tahmin": (None, True),
    "/api/opsiyon/degerlendir": (None, True), "/api/opsiyon/zincir": (None, True),
    # Tur-200 (17Y-4): `ai/capacity` her çağrıda parametre merdivenini (nöral basamaklar dahil) yeniden kurar →
    # kimliksiz/çapraz-köken GET ile aynı süreçte CPU tüketimi. Parametresiz → her zaman token arkasında.
    "/api/ai/capacity": (None, True)}
# FastAPI/Pydantic v2 bool ayrıştırıcısının YANLIŞ kümesi. Tur-130 (BULGU-130-13): eskiden yalnız
# {1,true,yes,on} DOĞRU sayılıyordu; Pydantic "t"/"y" (büyük harf dahil) değerlerini de True ayrıştırır →
# `?refresh=t` token kapısını atlayıp yan etkiyi kimliksiz koşturuyordu. Artık KAPALI-HATALI: yalnız açık
# "yanlış" yazımı yan etkisiz sayılır; geçersiz değer zaten 422'ye düşer (uç koşmaz) ama token yine istenir.
_BOOL_YANLIS = frozenset({"0", "false", "f", "no", "n", "off"})
# Tur-186 (14K-1): `?tail=0` bool değeri değildir; parametre mevcutsa her değer yan etkilidir.
_GET_VARLIK_PARAM = frozenset({"/api/ai/learning"})


def _get_yan_etkili(request: Request) -> bool:
    kural = _GET_YAN_ETKI.get(request.url.path)
    if request.method != "GET" or kural is None:
        return False
    if kural[0] is None:
        return kural[1]
    deger = request.query_params.get(kural[0])
    if deger is None:
        return kural[1]
    if request.url.path in _GET_VARLIK_PARAM:
        return True
    return deger.strip().lower() not in _BOOL_YANLIS


def _capraz_tarayici(request: Request) -> bool:
    """Tarayıcıdan gelen ÇAPRAZ-KÖKEN istek mi? `Origin` varsa aynı köken ya da WEB_CORS_ORIGINS'ten biri değilse;
    `Origin` yoksa `Sec-Fetch-Site` cross-site/same-site ise. Tarayıcı dışı istemci (PowerShell/curl) bu başlıkları
    göndermez → False (etkilenmez)."""
    origin = (request.headers.get("origin") or "").strip()
    if origin:
        izinli = {str(request.base_url).rstrip("/").lower()} | {
            o.rstrip("/").lower() for o in WEB_CORS_ORIGINS if o.strip() != "*"}
        return origin.rstrip("/").lower() not in izinli
    return (request.headers.get("sec-fetch-site") or "").strip().lower() in ("cross-site", "same-site")


def istek_yetkili(request: Request) -> bool:
    """Soğuk önbellekte yan etki (üretim/LLM/özet) koşturulsun mu? Tur-134 (BULGU-134-Y31): `tearsheet`/`ai/brief`/
    `daily-summary` parametre verilmeyince token istemiyor ama dosya yoksa/bayatsa yan etkiyi yine de koşturuyordu.

    Tur-135 (BULGU-135-8K2/8K1, Gemini 8. denetim): (1) token açıkken bu yol `_auth_ok`un kaba-kuvvet sayacını ve IP
    kilidini ATLIYORDU — 10 yanlış denemeyle kilitlenmiş IP'den doğru token anında kabul, sayılmayan sınırsız deneme
    (token kâhini). Boş olmayan token artık `_auth_ok` ile denetlenir (yanlış token sayılır, kilitli IP reddedilir);
    boş token sayılmadan reddedilir. (2) token boşken çapraz-köken `<img src=…/api/tearsheet>` soğuk önbellekte ağır
    üretimi tetikleyebiliyordu → çapraz tarayıcı isteği yetkisiz."""
    if not WEB_TOKEN:
        return not _capraz_tarayici(request)
    token = request.headers.get("X-Auth-Token", "") or ""
    if not token:
        return False
    client = request.client.host if request.client else "?"
    return _auth_ok(token, client)[0]


# Tur-134 (BULGU-134-K15, Gemini 7. denetim): ÇAPRAZ-KÖKEN İSTEK SAHTECİLİĞİ (CSRF). `api_lab`/`api_operations`
# router'ları `operator_request` (JSON + Origin) ile korunurken `web_dashboard`/`api_extra` mutasyon uçları
# korunmuyordu; canlı `.env`'de WEB_TOKEN boş olduğundan yerel tarayıcıda açık HERHANGİ bir dış sayfa ön-kontrolsüz
# (`text/plain`) bir POST ile `/api/flatten` (tüm pozisyonları kapat) ve `/api/reset-killswitch` tetikleyebiliyordu.
# Kural tüm uygulamaya, token'dan BAĞIMSIZ uygulanır: (1) `Origin` varsa aynı köken ya da WEB_CORS_ORIGINS'ten biri
# olmalı; (2) `Origin` yoksa `Sec-Fetch-Site` çapraz olamaz; (3) tarayıcıdan gelen (Origin/Sec-Fetch-* taşıyan)
# mutasyon `application/json` olmalı — basit istek (form/text/plain) ön-kontrolden kaçmanın tek yoludur. Tarayıcı
# dışı istemciler (PowerShell/curl; Origin göndermez) etkilenmez. CSRF reddi token kontrolünden ÖNCE gelir → kötü
# niyetli sayfa 401 üretip operatörü kilitleyemez.
def _csrf_red(request: Request) -> tuple[str, int] | None:
    if not request.url.path.startswith("/api/"):
        return None
    # Tur-135 (BULGU-135-8K1, Gemini 8. denetim): kural yalnız POST/PUT/PATCH/DELETE'e bakıyordu; WEB_TOKEN boşken (canlı
    # `.env`) YAN ETKİLİ GET uçları — `system/watchdogs` (powershell.exe başlatır), `predictions/accuracy` (defteri
    # yeniden yazar), `tearsheet?refresh=1`, `system/daily-summary?rebuild=1` — dış bir sayfanın `<img src>` /
    # `fetch(no-cors)` isteğiyle tetikleniyordu. Köken denetimi yan etkili GET'e de uygulanır (JSON şartı yalnız
    # mutasyonda: tarayıcı GET'i gövdesizdir).
    yan_etkili_get = _get_yan_etkili(request)
    if request.method not in _MUTATING_METHODS and not yan_etkili_get:
        return None
    if _capraz_tarayici(request):
        return "CAPRAZ_KOKEN", 403
    if yan_etkili_get:
        return None
    origin = (request.headers.get("origin") or "").strip()
    sfs = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if origin or sfs:
        ct = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
        if ct != "application/json":
            return "JSON_GEREKLI", 415
    return None


# Tur-134 (BULGU-134-K2, Gemini 6. denetim): `GET /` (ve o günkü `/bulten`) hiçbir güvenlik başlığı döndürmüyordu. Satır-içi
# betik/onclick kullanan pano 'unsafe-inline' ister; yine de `connect-src 'self'` + `img-src` kısıtı bir DOM XSS'in
# token'ı DIŞ sunucuya taşımasını, `frame-ancestors 'none'` tıklama-kaçırmayı engeller.
_CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://unpkg.com; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://cdn.jsdelivr.net; "
        "font-src 'self' data: https://fonts.gstatic.com https://cdn.jsdelivr.net; img-src 'self' data: blob:; "
        "connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'")
_CSP_YOLLAR = frozenset({"/", "/index.html"})
# Tur-135 (BULGU-135-8Y3, Gemini 8. denetim): Tur-134'ün her yanıta bastığı `X-Frame-Options: DENY` panonun KENDİ
# tear-sheet önizlemesini (`<iframe id="fw-tearsheet">`, "Panelde göster") kırıyordu ve HTML dönen `/api/tearsheet` hiç
# CSP almıyordu. quantstats çıktısı betik taşımaz (satır-içi stil + data: görseller; ölçüldü) → betiksiz sıkı
# politika; yalnız aynı köken çerçeveleyebilir.
_CSP_TEARSHEET = ("default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; font-src data:; "
                  "frame-ancestors 'self'; base-uri 'none'; form-action 'none'")


def _guvenlik_basliklari(request: Request, response: Response) -> Response:
    yol = request.scope.get("path", "")
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    if yol == "/api/tearsheet":
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        if (response.headers.get("content-type") or "").startswith("text/html"):
            response.headers.setdefault("Content-Security-Policy", _CSP_TEARSHEET)
    else:
        response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if yol in _CSP_YOLLAR:
        response.headers.setdefault("Content-Security-Policy", _CSP)
    return response


# Tur-157 (BULGU-157-Y2, Gemini 9. nesil): `Host` başlığı doğrulanmıyordu → DNS REBINDING. 127.0.0.1'e yeniden çözülen bir
# dış alan adı (`rebind.evil.test:8765`) `GET /` HTML'inden `window.__WEB_TOKEN__`ı okuyabiliyor ve `Origin` aynı alan
# adı olduğu için CSRF katmanı (`request.base_url` İSTEMCİNİN Host'undan kurulur) isteği aynı köken sayıyordu. Rebinding bir
# ALAN ADI gerektirir → IP değişmezleri, `localhost`, `WEB_HOST`, WEB_CORS_ORIGINS'in ana makineleri ve
# `WEB_ALLOWED_HOSTS` (virgüllü) kabul edilir; `testserver` = Starlette TestClient'ın sabit adı (kamuya çözülemez).
def _norm_host_girdisi(raw: str) -> str:
    """Şema, port, köşeli parantez ve sondaki noktayı temizle."""
    from urllib.parse import urlsplit
    s = raw.strip()
    if not s or s == "*":
        return ""
    if "://" in s:
        ad = urlsplit(s).hostname or ""
    elif s.startswith("["):
        k = s.find("]")
        ad = s[1:k] if k != -1 else ""
    elif s.count(":") == 1:
        ad = s.split(":", 1)[0]
    else:
        ad = s
    return ad.strip("[]").strip().lower().rstrip(".")


def _izinli_hostlar() -> set[str]:
    from urllib.parse import urlsplit
    izin = {"localhost", "testserver", _norm_host_girdisi(WEB_HOST or "")}
    izin |= {(urlsplit(o.strip()).hostname or "").lower().rstrip(".")
             for o in WEB_CORS_ORIGINS if o.strip() not in ("", "*")}
    izin |= {_norm_host_girdisi(h) for h in os.getenv("WEB_ALLOWED_HOSTS", "").split(",") if h.strip()}
    return {h for h in izin if h}


def _host_red(request: Request) -> bool:
    hosts = request.headers.getlist("host")
    if not hosts:
        return False                      # Host'suz (HTTP/1.0) yerel istemci — tarayıcı her zaman Host gönderir
    if len(hosts) > 1:
        return True                       # Çift Host başlığı belirsizdir / spoofing
    ham = hosts[0].strip()
    if not ham or any(c in ham for c in ("@", "/", "\\", " ", "\t", "\r", "\n")):
        return True
    if ham.startswith("["):
        kapan = ham.find("]")
        if kapan <= 1:
            return True
        ad_ham = ham[1:kapan]
        kalan = ham[kapan + 1:]
        if kalan:
            if not kalan.startswith(":") or not kalan[1:].isdigit() or not (1 <= int(kalan[1:]) <= 65535):
                return True
    elif ham.count(":") == 1:
        ad_ham, port_s = ham.split(":", 1)
        if not port_s.isdigit() or not (1 <= int(port_s) <= 65535):
            return True
    elif ":" in ham:
        ad_ham = ham                      # portsız ham IPv6
    else:
        ad_ham = ham
    ad = ad_ham.strip().lower().rstrip(".")
    if not ad:
        return True                       # yalnızca '.' veya '...'
    izinli = _izinli_hostlar()
    try:
        ip = ipaddress.ip_address(ad)
        if ip.is_unspecified:
            return ad in izinli and False or True
        if ad in izinli or ip.is_loopback:
            return False
        # Özel yerel LAN (RFC 1918 IPv4 / ULA fc00::/7) izinli; genel IP ve RFC 3849 doc IPv6 (2001:db8::/32) red.
        if ip.version == 4 and ip.is_private:
            return False
        if ip.version == 6 and ip.is_private and not (int(ip) >> 96 == 0x20010db8):
            return False
        return True
    except ValueError:
        pass
    return not (ad in izinli or ad.endswith(".localhost"))


@app.middleware("http")
async def _web_token_guard(request: Request, call_next):
    if _host_red(request):
        logger.warning(f"[host] {request.headers.get('host') or '?'} {request.method} {request.scope.get('path', '?')} reddedildi")
        return _guvenlik_basliklari(request, JSONResponse(
            {"success": False, "message": "Geçersiz Host başlığı (DNS rebinding koruması).", "reason": "GECERSIZ_HOST"},
            status_code=400))
    red = _csrf_red(request)
    if red is not None:
        neden, kod = red
        logger.warning(f"[csrf] {request.headers.get('origin') or '?'} {request.method} {request.url.path} "
                       f"reddedildi ({neden})")
        return _guvenlik_basliklari(request, JSONResponse(
            {"success": False, "message": "Çapraz kökenli ya da JSON olmayan tarayıcı isteği reddedildi.",
             "reason": neden}, status_code=kod))
    if (
        WEB_TOKEN
        and (request.method in _MUTATING_METHODS or _get_yan_etkili(request))
        and request.url.path.startswith("/api/")
    ):
        client = request.client.host if request.client else "?"
        ok, why = _auth_ok(request.headers.get("X-Auth-Token", ""), client)
        if not ok:
            logger.warning(f"[auth] {client} {request.url.path} reddedildi ({why})")
            return _guvenlik_basliklari(request, JSONResponse(
                {"success": False, "message": "Yetkisiz: geçersiz veya eksik X-Auth-Token.",
                 "reason": why},
                status_code=429 if why in ("KILITLI", "KILITLENDI") else 401,
            ))
    return _guvenlik_basliklari(request, await call_next(request))


@app.get("/metrics")
def metrics():
    """Prometheus/OpenTelemetry düz-metin sergisi (dış rapor §H).

    Salt-okunur ve sır İÇERMEZ (süre, RSS/CPU, çağrı sayaçları, döngü gecikmesi) →
    mutasyon kapısının dışındadır, GET uçlarıyla aynı sözleşmededir."""
    from nihai.observability import prometheus_text
    return Response(prometheus_text(), media_type="text/plain; version=0.0.4; charset=utf-8")


class ClosePositionRequest(BaseModel):
    symbol: str
    asset_type: str
    expiry: str | None = None
    strike: float | None = None
    option_type: str | None = None
    entry_time: str | None = None      # Tur-204: aynı hisse/kontrat iki kez açıksa ayırt edici alan

def get_portfolio_status():
    """Salt-okuma uçlarının portföyü. Tur-127: ana döngü aynı süreçteyse (`--serve-web`, `_CANLI`) BELLEKTEKİ
    portföy döner — eskiden her istekte diskten okunuyordu; döngü diske ~60 sn'de bir yazdığı için durum/pozisyon/
    VaR/Greek uçları o kadar bayat kalabiliyordu. Takas düşümü canlıda döngünün işidir (burada yazılmaz). Ana döngü
    yoksa eski yol: disk tek doğruluk kaynağı."""
    if _CANLI.get("store") is not None and getattr(_CANLI["store"], "portfolio", None) is not None:
        return _CANLI["store"], _CANLI["store"].portfolio
    store = StateStore()
    portfolio = store.load_or_init(INITIAL_EQUITY)
    today = now_et_naive().date()
    store.settle_matured(today)
    return store, portfolio


# Tur-106 (BULGU-106-30) — operatör eylemleri CANLI portföye uygulanır.
# `concurrency.PORTFOLIO_LOCK` panonun ana döngüyle AYNI portföyü değiştirdiğini varsayar; uçlar ise diskten ayrı bir
# kopya yükleyip ona yazıyordu. Ana döngü belleğindeki portföyü her turda (~60 sn) diske geri yazdığı için panodan
# kapatılan pozisyon geri geliyor (sonra İKİNCİ kez kapanıp deftere çift satır yazıyor), stop/hedef düzenlemesi ve
# kill-switch sıfırlaması da siliniyordu.
_CANLI: dict = {}


def _defter_kilitle_ayni_dizinde() -> bool:
    """Tur-156 (BULGU-156-1): tek başına pano kapanış defterini (trades.csv · trade_log · decision_log) YALNIZ aldığı
    `main.lock` ile AYNI veri dizinine yazıyorsa yazar. Bu modülün `DATA_DIR`'i yamalanıp (denetim betiği, ayrı süreç)
    kilit geçici dizinde alınınca `PositionManager` yine ÜRETİM defterlerine yazıyordu (2026-12-06: canlı decision_log'a
    sahte MSFT/AAPL açılışları). Dizinler ayrışırsa kayıt yapılmaz — kilidin korumadığı deftere yazılmaz."""
    from nihai.signals import signal_engine as se
    try:
        return Path(DATA_DIR).resolve() == Path(se.TRADES_CSV).parent.resolve()
    except OSError:
        return False


def canli_baglam_kaydet(store: StateStore, pmgr: PositionManager) -> None:
    """Ana süreç (`main.run_loop`, `--serve-web` ile aynı süreç) canlı durum deposunu ve pozisyon yöneticisini bildirir."""
    _CANLI.update(store=store, pmgr=pmgr)


@contextmanager
def _yazma_oturumu():
    """Operatör eyleminin uygulanacağı `(store, portfolio, pmgr, canli)`; PORTFOLIO_LOCK altında kullanılır.

    Kayıtlı canlı bağlam varsa O nesneler döner (kapanış defterini pmgr'ın kancası tutar). Yoksa pano tek başınadır:
    ana süreç başka bir süreçte koşuyorsa (`data/main.lock` tutuluyor) disk kopyasına yazmak ezileceği için eylem
    REDDEDİLİR; hiçbir ana süreç yoksa disk tek doğruluk kaynağıdır ve eski yol (yükle → değiştir → kaydet) geçerlidir.

    Tur-130 (BULGU-130-21, Gemini 3. denetim): eski `_yazma_baglami` `main.lock`'ı alıp HEMEN bırakıyordu —
    state.json okunmadan, ağdan fiyat çekilmeden ve `store.save()` bitmeden. O saniyelerde başlayan bir ana süreç
    eski durumu okuyup panonun yazdığını ezebilir (ya da tersi): pozisyon kaybı / çift kapanış. Kilit artık
    BAĞLAM BOYUNCA (kayıt dahil) tutulur ve çıkışta bırakılır."""
    if _CANLI:
        store = _CANLI["store"]
        yield store, store.portfolio, _CANLI["pmgr"], True
        return
    kilit = tek_yazar_kilidi(DATA_DIR / "main.lock")
    if kilit is None:
        raise HTTPException(status_code=409, detail=(
            "Ana süreç çalışıyor ve bu pano onun canlı portföyüne bağlı değil (ayrı süreç ya da henüz başlıyor): "
            "buradan yapılan değişiklik bir sonraki turda ezilirdi. İşlemi ana sürecin panosundan yapın."))
    try:
        import nihai.execution.state as _st_mod
        # Tur-159 (10K-3): main.lock `DATA_DIR`'de alınırken parametresiz StateStore() eski/üretim `STATE_FILE`'a
        # yazabiliyordu. Gerçek StateStore sınıfı çağrılıyorsa kilidin koruduğu DATA_DIR / "state.json" bağlanır.
        if StateStore is _st_mod.StateStore:
            store = StateStore(path=Path(DATA_DIR) / "state.json")
        else:
            store = StateStore()
        portfolio = store.load_or_init(INITIAL_EQUITY)
        pmgr = PositionManager(portfolio, SlippageModel(), record_logs=_defter_kilitle_ayni_dizinde())
        pmgr.rehydrate_trackers()
        yield store, portfolio, pmgr, False
    finally:
        kilit.close()


_ISLEM_SAGLAYICI: dict = {}


def _islem_saglayici():
    """Operatör eylemi (kapanış/flatten/manuel açılış) fiyatı için sağlayıcı. Gemini ikinci incelemesi: her istekte
    `get_provider(DATA_PROVIDER)` YENİ sağlayıcı kuruyordu (alpaca_stream'de durdurulmayan WS thread'i sızar) →
    süreç başına BİR kez kurulur; kuran fonksiyon değişirse (yama/yeniden yükleme) yeniden kurulur."""
    anahtar = (id(get_provider), DATA_PROVIDER)
    p = _ISLEM_SAGLAYICI.get(anahtar)
    if p is None:
        p = get_provider(DATA_PROVIDER)
        _ISLEM_SAGLAYICI.clear()
        _ISLEM_SAGLAYICI[anahtar] = p
    return p


def _giris_ani(t) -> str:
    """Pozisyonun giriş anı, `/api/positions`un döndürdüğü biçimde (kapat/limit istekleri bunu geri yollar)."""
    return t.isoformat() if hasattr(t, "isoformat") else str(t)


def _poz_eslesenler(portfolio, symbol: str, asset_type: str, expiry, strike, option_type, entry_time=None) -> list:
    """Operatör isteğine uyan açık pozisyonlar. Tur-130 (BULGU-130-25): eski süzgeç `option_type` verilip
    pozisyonun tipi None iken True dönüyordu (tipsiz pozisyonla yanlış eşleşme) → verilen alan EŞLEŞMELİ.
    Tur-204 (BULGU-204-7): aynı hisse iki kez açıksa vade/strike/tür ayırt etmez; `entry_time` ayırır."""
    giris = (entry_time or "").strip() or None
    tip = (option_type or "").strip().lower() or None
    return [p for p in portfolio.open_positions
            if p.symbol.upper() == symbol and p.asset_type == asset_type
            and (expiry is None or p.expiry == expiry)
            and (strike is None or p.strike == strike)
            and (tip is None or (p.option_type or "").strip().lower() == tip)
            and (giris is None or _giris_ani(p.entry_time) == giris)]


def _kurumsal_uygula(pmgr, takvim: tuple[dict, dict]) -> None:
    """Tek başına panoda kapatmadan önce bölünme + temettü (Tur-204, BULGU-204-12): takvimi ana döngü doldurmaz, eylem
    kendisi okur (kilit dışında). PORTFOLIO_LOCK altında çağrılır; canlı bağlamda takvim zaten pmgr'dadır."""
    from nihai.risk.bolunme import acik_pozisyon_bolunmeleri
    bolunmeler, temettuler = takvim
    pmgr.temettuler = {**pmgr.temettuler, **temettuler}
    if bolunmeler:
        acik_pozisyon_bolunmeleri(pmgr, now_et_naive().date(), getir=bolunmeler.get)


def _anlik_kapanis_fiyati(provider, pos) -> float | None:
    """Elle kapanış için TAZE fiyat (AĞ çağrısı — PORTFOLIO_LOCK DIŞINDA). Okunamazsa None: yedek (son işaret → giriş)
    kapanış anında kilit altında, bölünme/temettü uygulandıktan sonraki tabandan seçilir (Tur-204)."""
    return PositionManager._piyasa_fiyati(provider, pos)


_EMPTY_TRADES = {
    "stats": {"win_rate": 0, "total_pnl": 0, "total_trades": 0,
              "profit_factor": 0, "wins": 0, "losses": 0},
    "trades": [], "equity_curve": [],
}


def _duration_label(entry_iso: str, exit_iso: str) -> str:
    """'10 Gun 1 Saat 44 Dakika' — log_trade_postmortem'in insan-okur süre biçimi."""
    try:
        d = datetime.fromisoformat(exit_iso) - datetime.fromisoformat(entry_iso)
    except (ValueError, TypeError):
        return "—"
    hrs, rem = divmod(d.seconds, 3600)
    return f"{d.days} Gun {hrs} Saat {rem // 60} Dakika"


def parse_trade_log():
    """Kapanan işlem defteri — KAYNAK: data/trades.csv (makine-okur, append-only).

    ÖNCESİ logs/trade_log.txt bloklarını ayrıştırıyordu ve pano defteri BOŞTU: yazan
    (`signal_engine.log_trade_postmortem`) başlık ile alan satırları ARASINA da bir
    '='*70 ayracı koyuyor, ayrıştırıcı ise metni aynı ayraçla bölüp yalnız
    'ISLEM TAMAMLANDI RAPORU' geçen bloğu işliyordu → marker başlık bloğunda, alanlar
    BİR SONRAKİ blokta kalıyor, her kayıt sessizce düşüyordu (330 işlem → 0). Testler
    kaçırdı çünkü fixture o orta ayracı içermiyordu (gerçek yazan biçimi değildi).

    Metin yerine `log_trade_csv`'nin AYNI kapanışta yazdığı CSV okunur: ayrıştırma
    kırılgan değil, alanlar tipli, ve trade_log.txt'in aksine CSV rotasyona uğramaz
    (txt boyut eşiğinde arşive taşınır → geçmiş defterden kaybolurdu)."""
    import csv as _csv

    path = DATA_DIR / "trades.csv"
    if not path.exists():
        return dict(_EMPTY_TRADES, stats=dict(_EMPTY_TRADES["stats"]))
    try:
        def _f(v):
            # Tur-134 (BULGU-134-Y36, Gemini 7. denetim): `float("nan")` geçiyor, tek NaN `realized_pnl` tüm ucu JSON
            # serileştirmede HTTP 500'e düşürüyordu. Sonlu olmayan değer "ölçüm yok" (None) sayılır.
            try:
                x = float(v)
            except (TypeError, ValueError):
                return None
            return x if math.isfinite(x) else None

        trades, equity_curve = [], []
        total_pnl = total_gain = total_loss = 0.0
        wins = losses = basabas = 0

        # Tur-134 (BULGU-134-M30): BOM'lu defterde ilk kolon `BOM+exit_time` okunuyordu → utf-8-sig.
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in _csv.DictReader(f):
                pnl = _f(row.get("realized_pnl"))
                if pnl is None:
                    continue                       # kapanmamış/bozuk satır — sayma
                qty, side = row.get("quantity", ""), row.get("side", "")
                kind = "Option" if row.get("asset_type") == "option" else "Stock"
                label = " ".join(p for p in (side, kind, f"x {qty}") if p)
                mae, mfe = _f(row.get("mae_pct")), _f(row.get("mfe_pct"))
                nlv = _f(row.get("nlv_after"))
                entry_t = (row.get("entry_time") or "").replace("T", " ")[:19]
                exit_t = (row.get("exit_time") or "").replace("T", " ")[:19]
                trades.append({
                    "asset": f"{row.get('symbol', '')} ({label})".strip(),
                    "symbol": row.get("symbol", ""),
                    "side": side,
                    "sector": row.get("sector", ""),
                    "strategy": row.get("strategy", ""),
                    "duration": _duration_label(row.get("entry_time", ""),
                                                row.get("exit_time", "")),
                    "entry_time": entry_t,
                    "exit_time": exit_t,
                    "entry_price": _f(row.get("entry_price")),
                    "exit_price": _f(row.get("exit_price")),
                    "exit_trigger": row.get("exit_trigger", ""),
                    "mae_mfe": (f"{mae:+.1f}% / {mfe:+.1f}%"
                                if mae is not None and mfe is not None else ""),
                    "r_multiple": _f(row.get("r_multiple")),
                    "pnl": round(pnl, 2),
                    "nlv_after": f"{nlv:,.2f} USD" if nlv is not None else "",
                })
                total_pnl += pnl
                # Tur-138 (BULGU-138-2): kazanç = K/Z > 0 (backtest `profit_factor`/`win_rate` ile AYNI tanım); başabaş
                # eskiden kazanç sayılıyordu → aynı defter panoda ve backtest raporunda farklı kazanma oranı veriyordu.
                if pnl > 0:
                    wins += 1
                    total_gain += pnl
                else:
                    losses += 1                 # backtest ile AYNI tanım: K/Z ≤ 0 kayıp sayılır (Tur-138 paritesi)
                    total_loss += -pnl
                    if pnl == 0:
                        # Tur-157 (BULGU-157-O6, Gemini 9. nesil): kazanç + başabaş defterinde brüt zarar 0 iken `losses = 1`
                        # panoyu PF "∞" yerine "—" basmaya itiyordu. Sayım backtest paritesi için korunur; başabaş ayrıca
                        # sayılır ve pano ∞ kararını brüt zarara (`gross_loss`) bakarak verir.
                        basabas += 1
                if nlv is not None:
                    equity_curve.append({"time": exit_t, "equity": nlv,
                                         "asset": row.get("symbol", "")})

        total_trades = wins + losses
        # Tur-135 (BULGU-135-8M3, Gemini 8. denetim): tek tek sonlu iki 1e308 PnL'nin TOPLAMI inf → HTTP 500. Toplamlar
        # sonlu değilse ölçülemedi (None) — yanıt sınıfı da korur, burada anlamı açık yazılır.
        total_pnl = total_pnl if math.isfinite(total_pnl) else float("nan")
        win_rate = (wins / total_trades * 100) if total_trades > 0 else 0.0
        # Tur-138 (BULGU-138-1): zarar yokken PF alanına TOPLAM KÂR (dolar) yazılıyordu (iki kazançlı işlem, 5.000 $ →
        # "PF 5000,00"), hiç kâr/zarar yoksa uydurma 1,0. Brüt zarar 0 iken oran TANIMSIZDIR → None (backtest
        # `profit_factor` ile aynı sözleşme); pano bunu ∞ (yalnız kazanç) ya da — olarak basar.
        profit_factor = (total_gain / total_loss) if total_loss > 0 else float("nan")
        if not math.isfinite(profit_factor):
            profit_factor = float("nan")

        trades.reverse()                            # en yeni işlem başta
        return {
            "stats": {
                "win_rate": round(win_rate, 2),
                "total_pnl": round(total_pnl, 2) if math.isfinite(total_pnl) else None,
                "total_trades": total_trades,
                "profit_factor": round(profit_factor, 2) if math.isfinite(profit_factor) else None,
                "wins": wins,
                "losses": losses,
                "breakeven": basabas,
                "gross_loss": round(total_loss, 2) if math.isfinite(total_loss) else None,
            },
            "trades": trades[:50],
            "equity_curve": equity_curve,
        }
    except Exception as e:
        logger.error(f"Trade log parsing error: {e}")
        return dict(_EMPTY_TRADES, stats=dict(_EMPTY_TRADES["stats"]))

@app.get("/", response_class=HTMLResponse)
def get_dashboard():
    # no-store: tarayıcı panoyu önbelleğe almasın → kod değişince eski sayfa takılı
    # kalmaz (yeni sekme/sütunlar hep güncel gelir).
    nocache = {"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
               "Pragma": "no-cache", "Expires": "0"}
    html_path = Path(__file__).parent / "web_dashboard.html"
    if html_path.exists():
        html = html_path.read_text(encoding="utf-8")
        html = html.replace("<!-- LAB_PANELS -->", html_path.with_name("lab_dashboard.html").read_text(encoding="utf-8"))
        # Same-origin token enjeksiyonu: pano JS apiCall'da X-Auth-Token olarak gönderir.
        # Token yalnızca bu (same-origin) sayfaya gömülür; CORS yanıt gövdesini okumayı
        # engellediğinden çapraz-origin sayfalar token'ı okuyamaz.
        # Tur-128 (BULGU-128-65): CORS '*' iken her origin `GET /` yanıtını OKUYABİLİR → token gömülmez (pano o
        # yapılandırmada mutasyon uçlarına erişemez; bilinçli: '*' ile token birlikte anlamsızdır).
        gomulen = "" if _cors_wildcard else WEB_TOKEN
        # Tur-130: bülten ile aynı `<` kaçışı (token "</script>" içerse etiketi kapatamasın).
        gomulen_js = json.dumps(gomulen).replace("<", "\\u003c")
        token_script = f"<script>window.__WEB_TOKEN__ = {gomulen_js};</script>"
        html = html.replace("</head>", token_script + "\n</head>", 1)
        return HTMLResponse(html, headers=nocache)
    return HTMLResponse("<h1>Web Dashboard HTML dosyası bulunamadı. Lütfen "
                        "web_dashboard.html dosyasını oluşturun.</h1>", headers=nocache)


@app.get("/lab.js")
def lab_script():
    return FileResponse(Path(__file__).with_name("lab_dashboard.js"), media_type="text/javascript",
                        headers={"Cache-Control": "no-store"})

@app.get("/pano3b.js")
def pano3b_script():
    # [Tur-189] 3B Modeller sekmesinin bağımlılıksız çizicisi (aynı dosya /api/3b/disa_aktar?bicim=html'e gömülür).
    return FileResponse(Path(__file__).with_name("pano_3b.js"), media_type="text/javascript",
                        headers={"Cache-Control": "no-store"})


@app.get("/i18n.js")
def i18n_script():
    # [Tur-108] İngilizce arayüz: sözlük + motor TEK yanıtta. Betik <head>'de eşzamanlı yüklenir →
    # İngilizce kipte Türkçe metin hiç boyanmaz; Türkçe kipte motor yalnız dil düğmesini ekler.
    kok = Path(__file__).parent
    govde = ("window.__PANO_EN=" + (kok / "pano_en.json").read_text(encoding="utf-8") + ";\n"
             + (kok / "pano_i18n.js").read_text(encoding="utf-8"))
    return Response(govde, media_type="text/javascript", headers={"Cache-Control": "no-store"})


@app.get("/api/status")
def get_status():
    try:
        with PORTFOLIO_LOCK:
            store, portfolio = get_portfolio_status()
            max_pos = CONFIG.portfolio.max_open_positions
            pos_count = len(portfolio.open_positions)
            capacity_pct = (pos_count / max_pos * 100) if max_pos > 0 else 0
            market_open = is_market_open()
            
            pdt_limit = CONFIG.regulation.pdt_max_day_trades_under_threshold
            # Tur-90 (BULGU-90-4): sayım yürüyen pencereden (son N NYSE seansı, ET) okunur ve açılış
            # günü SUNUCUDA hesaplanır — JS `toISOString()` yerel gece yarısını UTC'ye çevirip bir
            # gün geri yazıyordu ("2026-09-26 açılır" = Cumartesi; kodun sıfırladığı gün Pazar'dı).
            from nihai.data.market_calendar import now_et_naive
            _pdt_bugun = now_et_naive().date()
            pdt_count = portfolio.pdt_refresh(_pdt_bugun, CONFIG.regulation.pdt_lookback_days)
            _pdt_acilis = portfolio.pdt_unlock_date(_pdt_bugun, CONFIG.regulation.pdt_lookback_days, pdt_limit)

            # BULGU-62-2 — Tur-59'un beta hedge ÖNERİSİ operatöre hiç ulaşmıyordu:
            # `beta_hedge_suggestion` docstring'i "operatöre gösterilecek bir ÖLÇÜM +
            # öneri" diyor ama depodaki tek çağıranı TESTTİ (Tur-61 BULGU-61-2 ile aynı
            # sınıf: yazılıp okunmayan yüzey). Saf bellek-içi hesap (açık pozisyon
            # döngüsü) — uç zaten PORTFOLIO_LOCK altında, ek maliyet yok.
            #
            # `suggestion=None` İKİ ayrı şeydir ve tek alana yıkılamaz (Tur-60 dersi):
            # betası ölçülmüş pozisyon YOKSA öneri üretilemez, limit içindeyse GEREKMEZ.
            # `measured`/`coverage` bu yüzden ÖNERİYLE BİRLİKTE taşınır.
            from nihai.risk.risk_manager import RiskManager
            _exp = portfolio.beta_exposure()
            beta_hedge = {
                "suggestion": RiskManager(portfolio).beta_hedge_suggestion(),
                "net_beta_dollars": _exp["net_beta_dollars"],
                "limit_dollars": portfolio.equity * CONFIG.portfolio.max_net_directional_pct,
                "measured": _exp["measured"],
                "unmeasured": _exp["unmeasured"],
                "coverage": _exp["coverage"],
            }

            # Tur-106 (BULGU-106-7): pano "Kasa Değeri (NLV)" diye GERÇEKLEŞMİŞ özkaynağı, "Nakit Rezervi"
            # diye `cash_balance`ı basıyordu — ikincisi alımda hiç düşülmez (yalnız kapanışta += K/Z), yani
            # ikisi hep AYNI sayıydı (2 Eki: 12 uzun pozisyon, [gizli] nominal, ikisi de [gizli]). NLV
            # piyasa değeridir: nakit + pozisyonların değeri = gerçekleşmiş + açık K/Z. Kurallar (PDT eşiği,
            # boyut) gerçekleşmiş özkaynakla çalışır → o da `equity` olarak ayrıca taşınır.
            acik_kz = portfolio.open_pnl
            bagli = sum(p.notional if p.side == "LONG" else -p.notional for p in portfolio.open_positions)
            return {
                "nlv": portfolio.equity + acik_kz,
                "equity": portfolio.equity,
                "open_pnl": acik_kz,
                "ath": portfolio.ath_equity,
                "cash": portfolio.cash_balance - bagli,
                "cash_committed": bagli,
                "unsettled_cash": portfolio.unsettled_cash,
                "daily_pnl": portfolio.daily_pnl,
                "consecutive_stops": portfolio.consecutive_stops,
                "consecutive_stops_limit": CONFIG.risk.consecutive_stops_cooldown,
                "pdt_enabled": CONFIG.regulation.pdt_enabled,
                "day_trades_count": pdt_count,
                "day_trades_limit": pdt_limit,
                # Tur-89: kural yalnız NLV < eşik iken bağlar ve pencere dolunca sıfırlanır; pano
                # bunlar olmadan "97 / 3 · %3233" basıyordu (kural uygulanıyor mu, ne zaman açılır?).
                "pdt_threshold": CONFIG.regulation.pdt_threshold_equity,
                "pdt_window_start": portfolio.day_trades_window_start.isoformat(),
                "pdt_lookback_days": CONFIG.regulation.pdt_lookback_days,
                "pdt_unlock_date": _pdt_acilis.isoformat() if _pdt_acilis else None,
                "beta_hedge": beta_hedge,
                "kill_switch_active": store.kill_switch_active,
                "position_count": pos_count,
                "max_open_positions": max_pos,
                "capacity_pct": round(capacity_pct, 1),
                "market_open": market_open,
                "active_strategy": strategy_settings()["strategy"],
                "option_mode": OPTION_MODE,
                "data_provider": DATA_PROVIDER,
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

@app.get("/api/positions")
def get_positions():
    try:
        with PORTFOLIO_LOCK:
            _store, portfolio = get_portfolio_status()
            return [
                {
                    "symbol": pos.symbol,
                    "asset_type": pos.asset_type,
                    "side": pos.side,
                    "quantity": pos.quantity,
                    "entry_price": pos.entry_price,
                    "state_updated_at": _store.path.stat().st_mtime if _store.path.exists() else None,
                    "entry_time": _giris_ani(pos.entry_time),
                    "stop": pos.stop,
                    # Tur-106 (BULGU-106-28): quant pozisyonu küresel bayraktan bağımsız izleyen stopla yönetilir ve
                    # sabit hedefle ÇIKMAZ → hedef nominaldir; pano bunu çıkış seviyesi gibi göstermesin.
                    "trailing_enabled": ((CONFIG.risk.enable_trailing or is_quant_label(pos.strategy))
                                         and pos.asset_type == "stock"),
                    "target": pos.target,
                    "hedef_nominal": not sabit_hedefle_cikar(pos.strategy),
                    "option_type": pos.option_type,
                    "strike": pos.strike,
                    "expiry": pos.expiry,
                    "sector": pos.sector,
                    "last_mark": pos.last_mark,
                    "unrealized_pnl": pos.unrealized_pnl,
                    "notional": pos.notional
                }
                for pos in portfolio.open_positions
            ]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

@app.get("/api/portfolio/timeline")
def portfolio_timeline():
    with PORTFOLIO_LOCK:
        canli = _CANLI.get("store")
        if canli is not None:
            # Gemini 2. tur: kardeş okuma uçları gibi canlı süreçte BELLEKTEN (disk ≤60 sn bayat).
            return {"measured": True, "saved_at": None, "kaynak": "canli_bellek",
                    **canli.cash_timeline(now_et_naive().date())}
        store = StateStore()
        if not store.path.exists():
            return {"measured": False, "reason": "Portföy durum dosyası henüz yok.",
                    "settlements": [], "quarantine": []}
        # Bozuk dosyayı yeni/boş portföy diye sunma.
        try:
            raw = json.loads(store.path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as e:
            raise HTTPException(status_code=400, detail=f"Durum dosyası okunamadı: {e}") from e
        store.unsettled_lots = raw.get("unsettled_lots", [])
        store.loss_history = raw.get("loss_history", [])
        return {"measured": True, "saved_at": raw.get("saved_at"),
                **store.cash_timeline(now_et_naive().date())}

@app.get("/api/var")
def get_var(horizon_days: int = 1, n_sims: int = 10000):
    """A3 — Portföy VaR/CVaR (tarihsel + Monte Carlo). RAPORLAMA katmanı: sinyal-only,
    pozisyon BOYUTUNU kısmaz. Açık pozisyon yoksa ok=False döner (dürüst: tahmin yok).

    var/cvar değerleri POZİTİF $ = beklenen KAYIP büyüklüğü (güven %95/%99)."""
    try:
        from nihai.risk.safety import compute_portfolio_var
        with PORTFOLIO_LOCK:
            _store, portfolio = get_portfolio_status()
            positions = list(portfolio.open_positions)
            equity = float(portfolio.equity)
        if not positions:
            return {"ok": False, "reason": "Açık pozisyon yok — VaR hesaplanamaz.",
                    "equity": equity}
        provider = _analysis_provider()
        result = compute_portfolio_var(
            positions, provider,
            horizon_days=max(1, min(int(horizon_days), 20)),
            n_sims=max(1000, min(int(n_sims), 50000)))
        result["equity"] = equity
        # VaR'ı equity yüzdesi olarak da ver (UI kartı için pratik)
        if result.get("ok") and equity > 0:
            hist = result.get("historical", {}).get("var", {})
            result["var_pct_of_equity"] = {
                k: round(v / equity * 100.0, 2) for k, v in hist.items()}
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/signals")
def get_signals():
    try:
        with PORTFOLIO_LOCK:
            store = StateStore()
            store.load_or_init(INITIAL_EQUITY)
            
            # Log dosyalarından son kararları oku ve parse et
            # Son 2 günün dosyalarını listele
            files = sorted(LOG_DIR.glob("decision_log_*.txt"), reverse=True)
            
            # Büyük dosyaları performanslı okumak için tail algoritması
            def tail_file(file_path, max_lines=1000):
                # Tur-134 (BULGU-134-M34, Gemini 7. denetim): Tur-81'de `get_logs`ta kapatılan O(B·K) `chunk + buffer`
                # + her blokta yeniden `split` döngüsü burada (üstelik PORTFOLIO_LOCK altında) duruyordu. Ortak doğrusal
                # okuyucu `atomic_io.tail_lines` (yarım ilk satırı da dışarıda bırakır).
                from nihai.atomic_io import tail_lines
                return tail_lines(file_path, max_lines) if file_path.exists() else []

            # Tur-106 (BULGU-106-32): dosyalar EN YENİDEN eskiye, her dosya kendi içinde sondan başa okunur.
            # Eskiden iki dosyanın kuyruğu [bugün…, dün…] diye birleştirilip TERSTEN geziliyordu → ilk 200 satır
            # hep DÜNÜN sonuydu (bugünün kuyruğu 1.500 satırdan kısa okunur: büyük dosyada ~1.000) ve panel seans
            # boyunca dünkü kararları gösteriyordu. Gürültü-yalnız dosyalar (hafta sonu SESSION_CLOSED) atlanabilsin
            # diye en çok 5 dosyaya bakılır.
            parsed_signals = []
            for f_path in files[:5]:
                for line in reversed(tail_file(f_path, 1000)):
                    line = line.strip()
                    if not line or "|" not in line or "ZAMAN" in line or "---" in line or line.startswith("Dosya:"):
                        continue
                    # Seans dışı gürültü filtreleme
                    if "MARKET_CLOSED" in line or "market kapalı" in line:
                        continue
                    parsed_signals.append(line)
                    if len(parsed_signals) >= 200:
                        break
                if len(parsed_signals) >= 200:
                    break
            
            # Öne çıkanlar (kabul edilen sinyal / açılış / kapanış) EN ÜSTE, en yeni önce. Tur-106 (BULGU-106-33):
            # yalnız TARİHLİ satırlar — eski biçim (yalnız saat) günler sonra da güncel görünüyordu.
            from nihai.notifier.terminal_dashboard import tarihli_satirlar
            one_cikan = [s for s in reversed(tarihli_satirlar(store.recent_signals)) if s not in parsed_signals]
            parsed_signals = one_cikan + parsed_signals
                    
            return parsed_signals[:200]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

@app.get("/api/predictions")
def get_predictions():
    """Canlı fiyat-tahmin servisinin son anlık görüntüsü (önbellekten, hesap yok).

    SİNYAL-ONLY: emir göndermez. P(win) = meta-model güveni (kesin tahmin değil)."""
    try:
        from nihai.execution.live_predict_service import get_service
        return get_service().snapshot()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


# Tur-31: TARAYICI YOKLAMASI tam-dosya resolve TETİKLEMEMELİ.
# `pt.resolve()` predictions_log'un TAMAMINI (7,8 MB / 53k satır) csv.DictReader ile
# ayrıştırır ve çözüm varsa geri yazar; maliyeti çözülecek satır sayısıyla değil TOPLAM
# satır sayısıyla ölçeklenir. Pano bunu iki uçtan saniyeler arayla çağırıyordu →
# ÖLÇÜLDÜ: /api/predictions/accuracy 219 ms, tamamına yakını burada (resolve 286 ms/çağrı,
# çözülecek satır 0 iken bile). Kapı: dosya imzası (mtime_ns, size) DEĞİŞMEDİYSE **ve**
# son koşudan bu yana TTL geçmediyse önceki sonucu döndür.
# Zaman bileşeni ŞART: bekleyen bir satır dosya hiç değişmeden, yalnız ZAMAN geçtiği için
# çözülebilir hâle gelir — saf imza-cache'i (summary()'deki gibi) burada yanlış olurdu.
# TTL en hızlı bar (1m) periyodunun altında tutulur → çözüm gecikmesi bir bardan azdır.
# Önbellek YALNIZ bu web yolundadır: `resolve()`'un kendi anlambilimi değişmez, bu yüzden
# adanmış çözücü süreç (forward_harness) ve testler etkilenmez.
_RESOLVE_TTL_SEC = 20.0
_resolve_cache: tuple[tuple[int, int] | None, float, dict | None] | None = None


def _resolve_throttled() -> dict | None:
    """`pt.resolve()` — imza+TTL kapılı. Kapı kapalıysa son sonucu döndürür."""
    global _resolve_cache
    from nihai.execution import prediction_tracker as pt
    sig = pt._file_sig()
    if _resolve_cache is not None:
        onceki_sig, kosuldu, sonuc = _resolve_cache
        if onceki_sig == sig and (time.monotonic() - kosuldu) < _RESOLVE_TTL_SEC:
            return sonuc
    res = pt.resolve(_analysis_provider())
    # İmza resolve'DAN SONRA yeniden okunur: resolve yazdıysa imza değişmiştir ve
    # eski imzayı saklamak her çağrıda cache'i ıskalatırdı.
    _resolve_cache = (pt._file_sig(), time.monotonic(), res)
    return res


@app.get("/api/predictions/accuracy")
def get_prediction_accuracy(resolve: bool = True):
    """Madde 3 — canlı tahminin GERÇEKLEŞEN isabeti (kapalı-döngü, look-ahead'siz).

    PREDICT_TRACK=true ile kaydedilen tahminleri vadeleri gelince gerçekleşenle etiketler
    (resolve) ve özetler (yön isabeti + güven-kovası kalibrasyonu + ort. getiri). DÜRÜST:
    isabeti İDDİA etmez, ÖLÇER — ~%50 ise pano 'öngörü gücü yok' der (EDGE_FINDINGS)."""
    try:
        from nihai.execution import prediction_tracker as pt
        res = None
        if resolve:
            try:
                res = _resolve_throttled()
            except Exception as e:
                res = {"error": str(e)[:80]}
        # D4b (Tur-28): tam-CSV ayrıştırması yerine imza-önbellekli paylaşılan özet.
        # Kopyala — dönen dict PAYLAŞILAN önbellektir, üstüne alan eklemek onu kirletir.
        ozet = pt.summary()
        rep = dict(ozet["report"])
        rep["verdict"] = ozet["verdict"]   # Tur-112: kart hükmü gece raporuyla AYNI kural (pt.hukum), istemcide kural YOK
        rep["resolve"] = res
        rep["tracking_enabled"] = os.getenv("PREDICT_TRACK", "").lower() in (
            "1", "true", "yes", "on")
        return rep
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/forward-test")
def get_forward_test(resolve: bool = False):
    """Forward-test (canlı kapalı-döngü doğrulama) OPERASYONEL paneli — projenin gerçek #1
    önceliği. /api/predictions/accuracy isabeti özetler; bu uç KAPSAMA + makine-okunur
    VERDİKT verir: takip açık mı, kaç tahmin birikti, hedefe (target_days) ne kadar kaldı,
    ve dürüst edge verdict'i (NO_DATA/NO_EDGE/WEAK_POSITIVE/INVERTED). İsabet İDDİA etmez,
    ÖLÇER (EDGE_FINDINGS). resolve=true ile vadesi geleni önce etiketler."""
    try:
        from nihai.execution import prediction_tracker as pt
        if resolve:
            try:
                _resolve_throttled()
            except Exception as e:
                logger.warning(f"[web] forward-test resolve atlandı: {e}")
        # D4 (Tur-10): log'u BİR KEZ oku, report+coverage paylaşsın (istek başına 2-3 tam
        # CSV okuması → 1). D4b (Tur-28): o tek okuma da dosya imzasıyla ÖNBELLEKLİ — log
        # değişmediyse ~354 ms'lik ayrıştırma tekrar edilmez, değiştiği an tazelenir.
        ozet = pt.summary()
        rep, cov = ozet["report"], ozet["coverage"]
        target_days = int(os.getenv("FORWARD_TEST_TARGET_DAYS", "14"))
        progress = (round(min(1.0, cov["days_span"] / target_days), 3)
                    if target_days > 0 else None)
        return {
            "tracking_enabled": os.getenv("PREDICT_TRACK", "").lower() in (
                "1", "true", "yes", "on"),
            "coverage": cov,
            "report": rep,
            "verdict": ozet["verdict"],
            "target_days": target_days,
            "progress_to_target": progress,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


_FALLBACK_PROVIDER = None   # tahmin servisi kapalıyken PAYLAŞILAN yedek provider


def _analysis_provider():
    """Tek-sembol analiz/grafik için paylaşılan provider. Tahmin servisi çalışıyorsa
    onun provider'ını (aynı hub/WS bağlantısı) yeniden kullan → ekstra bağlantı YOK.
    Yoksa DATA_PROVIDER'ı cache'li kur — AMA BİR KEZ.

    Tur-30: yedek dal her istekte `get_provider()` çağırıyordu; bu YENİ bir
    `CachingProvider` (boş sözlük) kuruyor, yani "cache'li" provider'ın önbelleği her
    HTTP isteğinde çöpe gidiyordu. Tahmin servisi kapalıyken (şu anki durum) /api/var,
    /api/analyze, /api/bars, /api/intel/*, /api/options/chain hepsi barları ağdan
    YENİDEN çekiyordu. ÖLÇÜLDÜ: aynı süreçte ikinci `compute_portfolio_var` çağrısı
    7 ms, aynı isteği HTTP'den tekrarlamak 2845 ms. CachingProvider zaten thread-safe
    ve paylaşılmak üzere yazılmış (docstring'i öyle diyor); TTL'ler kısa
    (bar 45 sn / quote 1,5 sn) olduğundan bayatlama riski yok."""
    try:
        from nihai.execution.live_predict_service import get_service
        p = get_service()._provider
        if p is not None:
            return p
    except Exception:
        pass
    global _FALLBACK_PROVIDER
    if _FALLBACK_PROVIDER is None:
        # Yarış hâlinde iki thread ikinci bir provider kurabilir — zararsız (ikisi de
        # geçerli, sonuncusu kalır); kilit maliyeti bu kazanca değmez.
        _FALLBACK_PROVIDER = get_provider(DATA_PROVIDER, with_cache=True)
        from nihai.observability import set_provider
        set_provider(_FALLBACK_PROVIDER)   # `/metrics` akış sağlığını buradan okur
    return _FALLBACK_PROVIDER


def _calibration_points(interval: str | None = None):
    """forecast_calibration.json — canlı-tahmin sekmesiyle AYNI kaynak → hisse-detay da
    dürüst 'Olasılık (kal.)' verir.

    Tur-28: burada BİR KEZ yükleyen yerel cache SİLİNDİ. Pano 7/24 çalışır; eğri
    `calibrate_forecast.py` ile tazelenince süreç yeniden başlayana kadar bayat kalıyordu.
    `_load_calibration` artık dosya imzasıyla kendi cache'ini tutuyor (değişmediyse tek
    `stat()`), yani istek başına çağırmak hem TAZE hem ucuz.
    Tur-83: `interval` eğrinin KENDİ aralığıyla eşleşmezse None — 1m/5 bar ufkunda kurulan
    bir olasılık, 1h detay analizinin olasılığı DEĞİLDİR (eskiden ona da uygulanıyordu)."""
    try:
        from nihai.execution.live_predict_service import _load_calibration
        return _load_calibration(interval)
    except Exception:
        return None


def _bars_for_analysis(provider, sym: str, interval: str, min_bars: int = 60):
    """Analiz için bar çek; intraday'de yetersiz bar gelirse pencereyi genişletip
    yeniden dene.

    Madde 1 düzeltmesi: ücretsiz IEX feed'i kısa dilimlerde (özellikle 5dk) dar
    `lookback` penceresinde 60 barın altına düşebiliyordu → `_start_for_lookback`
    penceresi lookback'e bağlı olduğundan, lookback'i kademeli büyütünce takvim
    penceresi de genişler ve seyrek IEX barları yine de 60'ı aşar. En iyi (en uzun)
    sonucu döndür."""
    df = provider.get_bars(sym, interval, lookback_bars=220)
    if (df is None or len(df) < min_bars) and interval in ("1m", "5m", "15m"):
        for lb in (500, 800):
            try:
                wider = provider.get_bars(sym, interval, lookback_bars=lb)
            except Exception:
                wider = None
            if wider is not None and len(wider) >= min_bars:
                return wider
            if wider is not None and (df is None or len(wider) > len(df)):
                df = wider
    return df


def _order_plan(price: float, atr_val: float, action: str,
                stop: float | None, target: float | None, hedef_nominal: bool = False) -> dict:
    """Madde 6 — SİNYAL-ONLY emir öneri seviyeleri (limit/market/stop-limit/bracket/
    çok-bacaklı opsiyon). Broker'a HİÇBİR emir göndermez; yalnızca operatörün manuel
    girebileceği seviyeleri ÖNERİR. Sinyal-only tasarım korunur (bkz. README)."""
    import math as _math
    if action not in ("LONG", "SHORT") or price <= 0:
        return {"note": "Aksiyon WAIT/yok — emir önerisi üretilmedi.", "legs": []}
    is_long = action == "LONG"
    atrv = 0.0 if (atr_val is None or _math.isnan(atr_val)) else float(atr_val)
    side = "BUY" if is_long else "SELL"
    exit_side = "SELL" if is_long else "BUY"
    # Limit giriş: küçük geri-çekilmeyi bekle (long→altta, short→üstte) = daha iyi fiyat
    limit_entry = round(price - 0.25 * atrv, 2) if is_long else round(price + 0.25 * atrv, 2)
    # Stop-limit: tetik = strateji stopu; limit, slipaj tamponuyla tetiğin ötesinde
    stop_trigger = round(float(stop), 2) if stop else None
    stop_limit = None
    if stop_trigger is not None:
        off = 0.1 * atrv
        stop_limit = round(stop_trigger - off, 2) if is_long else round(stop_trigger + off, 2)
    # Tur-106 (BULGU-106-28): hedef nominalse (quant / trailing kipi) pozisyon orada KAPANMAZ → kâr-al bacağı ve
    # hedefe dayalı uzak strike ÖNERİLMEZ; çıkış izleyen stoptur.
    tgt = round(float(target), 2) if target and not hedef_nominal else None
    # Çok-bacaklı opsiyon: yön dikey spread önerisi (debit). Strike'lar YAKLAŞIK (zincir
    # teyidi gerekir); broker emri değil, yapı önerisi.
    k_near = round(price)
    k_far = round(tgt) if tgt else round(price + (atrv if is_long else -atrv))
    opt_type = "CALL" if is_long else "PUT"
    # Tur-202 (BULGU-202-4): düşük fiyatlı hissede iki bacak AYNI strike'a yuvarlanıyordu (3,20 $, ATR 0,10 → AL 3 / SAT 3:
    # sıfır genişlikli yapı). Uzak bacak yönün tarafında olmalı; olamıyorsa yapı önerilmez.
    if (k_far <= k_near) if is_long else (k_far >= k_near):
        k_far = k_near + (1 if is_long else -1)
    multi_leg = None if min(k_near, k_far) <= 0 else {
        "structure": ("bull_call_spread" if is_long else "bear_put_spread"),
        "note": "Dikey debit spread önerisi — strike'lar yaklaşık, zincir teyidi gerekir.",
        "legs": [
            {"action": "BUY", "option_type": opt_type, "strike_approx": k_near},
            {"action": "SELL", "option_type": opt_type, "strike_approx": k_far},
        ],
    }
    return {
        "side": side,
        "hedef_nominal": bool(hedef_nominal),
        "disclaimer": "SİNYAL-ONLY: seviyeler öneridir, otomatik emir gönderilmez.",
        "market": {"type": "MARKET", "side": side, "ref_price": round(price, 2)},
        "limit": {"type": "LIMIT", "side": side, "price": limit_entry},
        "stop_market": ({"type": "STOP", "side": exit_side, "trigger": stop_trigger}
                        if stop_trigger is not None else None),
        "stop_limit": ({"type": "STOP_LIMIT", "side": exit_side,
                        "trigger": stop_trigger, "limit": stop_limit}
                       if stop_trigger is not None else None),
        "bracket": {  # OCO: giriş + kâr-al + zarar-kes (tek yapı)
            "entry": {"type": "LIMIT", "side": side, "price": limit_entry},
            "take_profit": ({"type": "LIMIT", "side": exit_side, "price": tgt}
                            if tgt is not None else None),
            "stop_loss": ({"type": "STOP", "side": exit_side, "trigger": stop_trigger}
                          if stop_trigger is not None else None),
        },
        "multi_leg_option": multi_leg,
    }


def _bars_payload(df) -> list[dict]:
    """OHLCV DataFrame → lightweight-charts uyumlu liste (time = UNIX saniye, UTC).

    D9 (Tur-10): iterrows (satır başına Series kurulumu) → toplu epoch + sütun listeleri.
    Değer/yuvarlama birebir (Python round korunur; parite: test_perf_parity_round10)."""
    import pandas as pd
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    # as_unit("ns"): asi8 birim-BAĞIMLI (pandas us/ms çözünürlüklü index üretebilir) →
    # ns'e sabitle; //1e9 pozitif zamanlarda int(ts.timestamp()) ile özdeş.
    epochs = idx.as_unit("ns").asi8 // 1_000_000_000
    o, h = df["open"].tolist(), df["high"].tolist()
    lo, c = df["low"].tolist(), df["close"].tolist()
    vol = df["volume"].tolist() if "volume" in df.columns else None
    out = []
    for i in range(len(df)):
        v = float(vol[i]) if vol is not None and vol[i] is not None else 0.0
        # Tur-134 (BULGU-134-Y36): tek NaN bar `/api/bars`ı HTTP 500'e düşürüyordu → sonlu olmayan OHLC barı atlanır,
        # sonlu olmayan hacim 0 sayılır (grafik o mumu çizmez; ölçülmemiş fiyat uydurulmaz).
        if not all(math.isfinite(float(x)) for x in (o[i], h[i], lo[i], c[i])):
            continue
        if not math.isfinite(v):
            v = 0.0
        out.append({
            "time": int(epochs[i]),
            "open": round(float(o[i]), 4),
            "high": round(float(h[i]), 4),
            "low": round(float(lo[i]), 4),
            "close": round(float(c[i]), 4),
            "volume": v if v else 0.0,
        })
    return out


def _quant_aile_ozeti(df_gunluk) -> dict | None:
    """Tur-122: `quant_aileler.canli_ozet` — günlük bar yoksa ya da geçmiş kısaysa None (ölçüm yokluğu, 0 değil)."""
    if df_gunluk is None or getattr(df_gunluk, "empty", True) or "close" not in df_gunluk:
        return None
    try:
        from nihai.signals import quant_aileler as _qa
        return _qa.canli_ozet(df_gunluk["close"].to_numpy(dtype=float))
    except Exception as e:  # noqa: BLE001 — pano kartı analizi düşüremez
        logger.debug(f"[web] quant aile özeti: {e}")
        return None


def _series_payload(s) -> list[dict]:
    """pandas Series → lightweight-charts line serisi ([{time, value}], NaN atlanır).

    D9 (Tur-10): items() yerine toplu epoch + liste; NaN/None atlama kuralı birebir."""
    import pandas as pd
    idx = pd.DatetimeIndex(s.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    epochs = idx.as_unit("ns").asi8 // 1_000_000_000  # asi8 birim-bağımlı → ns'e sabitle
    out = []
    for i, val in enumerate(s.tolist()):
        # Tur-135 (BULGU-135-8M3): yalnız NaN süzülüyordu, ±inf JSON'u (allow_nan=False) düşürüyordu.
        if val is None or (isinstance(val, float) and not math.isfinite(val)):  # NaN / ±inf
            continue
        out.append({"time": int(epochs[i]), "value": round(float(val), 4)})
    return out


def _hist_payload(s, up: str = "#22c55e", dn: str = "#ef4444") -> list[dict]:
    """pandas Series → lightweight-charts histogram serisi ([{time, value, color}]).

    Pozitif barlar yeşil, negatif barlar kırmızı (MACD histogramı momentum yönünü
    renkle gösterir). NaN değerler atlanır.

    D9 (Tur-10): items() yerine toplu epoch + liste; atlama/renk kuralı birebir."""
    import pandas as pd
    idx = pd.DatetimeIndex(s.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    epochs = idx.as_unit("ns").asi8 // 1_000_000_000  # asi8 birim-bağımlı → ns'e sabitle
    out = []
    for i, val in enumerate(s.tolist()):
        # Tur-135 (BULGU-135-8M3): yalnız NaN süzülüyordu, ±inf JSON'u (allow_nan=False) düşürüyordu.
        if val is None or (isinstance(val, float) and not math.isfinite(val)):  # NaN / ±inf
            continue
        fv = float(val)
        out.append({"time": int(epochs[i]), "value": round(fv, 4), "color": up if fv >= 0 else dn})
    return out


_BAR_DK = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60}


def _gelecek_barlar(son_ts, interval: str, n: int) -> list[int]:
    """Son bardan SONRAKİ `n` seans barının etiket zamanı (UTC epoch sn) — XNYS takvimi.

    Tur-92: tahmin/ileri-bulut noktaları gece, hafta sonu ve tatile düşmesin diye. Gün-içi
    barlar seans açılışına çapalıdır (Tur-91 ızgarası: 1h → 09:30, 10:30 … ET); günlük barın
    etiketi son barın ET saatinden türetilir (sağlayıcı ET gece yarısı etiketler). Bilinmeyen
    aralık → []."""
    import pandas as pd

    from nihai.data.market_calendar import NYSE as cal  # Tur-142: tek takvim (ufuk 1990 → bugün+4 yıl)
    if n <= 0 or (interval not in _BAR_DK and interval != "1d"):
        return []
    ts = pd.Timestamp(son_ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    et = ts.tz_convert("America/New_York")
    gun = et.tz_localize(None).floor("D")   # ET takvim günü (gece yarısı formülü DEĞİL, Tur-84)
    son_seans = cal.last_session                    # takvim sonlu (bugün + 4 yıl): aşmak istisnadır
    if gun > son_seans:
        return []
    seanslar = cal.sessions_in_range(gun, min(gun + pd.Timedelta(days=2 * n + 10), son_seans))
    out: list[int] = []
    if interval == "1d":
        saat = et.tz_localize(None) - gun          # etiketin ET gün-içi konumu
        for s in seanslar:
            t = (pd.Timestamp(s).tz_localize(None) + saat).tz_localize("America/New_York")
            if t > ts:
                out.append(int(t.timestamp()))
            if len(out) >= n:
                break
        return out
    adim = pd.Timedelta(minutes=_BAR_DK[interval])
    for s in seanslar:
        t, kapanis = cal.session_open(s), cal.session_close(s)
        while t < kapanis and len(out) < n:
            if t > ts:
                out.append(int(t.timestamp()))
            t += adim
        if len(out) >= n:
            break
    return out


def _bar_bitisi(etiket: int, interval: str) -> int:
    """Etiketi `etiket` (UTC epoch sn) olan seans barının KAPANIŞ anı: etiket + bar süresi, seans
    kapanışında kırpılır (1h'in son yarım barı 16:00 ET'de, yarım günde 13:00'te biter); 1d →
    o seansın kapanışı."""
    import pandas as pd

    from nihai.data.market_calendar import NYSE as cal  # Tur-142: tek takvim
    t = pd.Timestamp(etiket, unit="s", tz="UTC")
    gun = t.tz_convert("America/New_York").tz_localize(None).floor("D")
    kapanis = cal.session_close(gun) if cal.is_session(gun) else None
    if interval == "1d":
        return int(kapanis.timestamp()) if kapanis is not None else etiket
    son = t + pd.Timedelta(minutes=_BAR_DK.get(interval, 0))
    if kapanis is not None and son > kapanis:
        son = kapanis
    return int(son.timestamp())


def _tahmin_bandi(close, atr_pct, ufuk: int, *, min_n: int = 30) -> dict | None:
    """`ufuk` bar sonrası kapanışın ampirik ~%80 aralığı + medyanı ve AYNI kuralın yürüyen sınavı.

    Tur-92 (BULGU-92-1): Hisse Detay'ın tek tahmini defterden kalibre 1dk aralığıydı ve seçicide
    1dk yoktu → hiçbir aralıkta tahmin fiyatı basılmıyordu. Kural tahmin sekmesininkiyle aynı
    aileden: z = (C[t+h]/C[t] − 1)·100 / ATR%[t] (Tur-84 ölçeği), kuantiller o sembolün KENDİ
    barlarından, çapa son bar kapanışı (BULGU-84-4). Yön iddiası yoktur: medyan, yürüyen sınavda
    "fiyat değişmez"den (sıfır getiri) iyi değilse merkez son kapanıştır (BULGU-84-2 dersi).

    Yürüyen sınav: her t'de yalnız t'ye kadar ÇÖZÜLMÜŞ z'ler (s+h ≤ t) kullanılır → kapsama ve
    ortalama mutlak hata (bps) iddia değil ölçümdür. Veri < min_n → None ("—")."""
    import numpy as np
    c = np.asarray(close, dtype=float)
    a = np.asarray(atr_pct, dtype=float)
    h = int(ufuk)
    n = c.size
    if h < 1 or n <= h or a.size != n:
        return None
    ok = (np.isfinite(a[:-h]) & (a[:-h] > 0) & np.isfinite(c[:-h]) & (c[:-h] > 0) & np.isfinite(c[h:]))
    z = np.full(n - h, np.nan)
    z[ok] = (c[h:][ok] / c[:-h][ok] - 1.0) * 100.0 / a[:-h][ok]
    zs = z[np.isfinite(z)]
    if zs.size < min_n or not (np.isfinite(a[-1]) and a[-1] > 0 and c[-1] > 0):
        return None
    icinde, hata_med, hata_sabit = [], [], []
    for t in range(n - h):
        if not np.isfinite(z[t]):
            continue
        gecmis = z[: t - h + 1] if t - h + 1 > 0 else z[:0]
        gecmis = gecmis[np.isfinite(gecmis)]
        if gecmis.size < min_n:
            continue
        lo_t, med_t, hi_t = np.quantile(gecmis, [0.10, 0.50, 0.90])
        icinde.append(lo_t <= z[t] <= hi_t)
        hata_med.append(abs(z[t] - med_t) * a[t] * 100.0)     # % → bps
        hata_sabit.append(abs(z[t]) * a[t] * 100.0)
    q10, q50, q90 = np.quantile(zs, [0.10, 0.50, 0.90])
    son, olcek = float(c[-1]), float(a[-1]) / 100.0
    n_eval = len(icinde)
    mae_med = float(np.mean(hata_med)) if n_eval else None
    mae_sabit = float(np.mean(hata_sabit)) if n_eval else None
    medyan_iyi = bool(n_eval >= min_n and mae_med is not None and mae_sabit is not None
                      and mae_med < mae_sabit)
    return {
        "ufuk": h,
        "merkez": round(son * (1.0 + q50 * olcek) if medyan_iyi else son, 2),
        "merkez_kaynak": "medyan" if medyan_iyi else "son_kapanis",
        "medyan": round(son * (1.0 + q50 * olcek), 2),
        "alt": round(son * (1.0 + q10 * olcek), 2),
        "ust": round(son * (1.0 + q90 * olcek), 2),
        "capa": round(son, 2),
        "n": int(zs.size),
        "sinav": {"n": n_eval,
                  "kapsama": (round(100.0 * float(np.mean(icinde)), 1) if n_eval else None),
                  "mae_medyan_bps": (round(mae_med, 1) if mae_med is not None else None),
                  "mae_sabit_bps": (round(mae_sabit, 1) if mae_sabit is not None else None)},
    }


def _aralik_dogrula(interval: str) -> None:
    """Tanınmayan bar aralığı istemci hatasıdır (Tur-204: sağlayıcının KeyError'ı HTTP 500 "'1w'" oluyordu)."""
    if interval not in INTERVAL_MINUTES:
        raise HTTPException(status_code=400, detail="Geçersiz bar aralığı; izinli: " + ", ".join(INTERVAL_MINUTES))


@app.get("/api/bars")
def get_bars_endpoint(symbol: str, interval: str = "1h", lookback: int = 200):
    """Grafik için ham OHLCV barları (hub/alpaca üzerinden). Canlı mum grafiği bunu çeker.

    Eşzamanlılık notu: bu uç `def` (async DEĞİL) — Starlette bunu kendi worker
    thread-havuzunda (anyio, varsayılan 40 işçi) çalıştırır. Böylece ağ-bağımlı bar
    çekimi tek event-loop thread'ini KİLİTLEMEZ; aynı anda gelen istekler örtüşür."""
    _aralik_dogrula(interval)
    try:
        sym = symbol.upper().strip()
        lookback = max(30, min(int(lookback), 1000))
        provider = _analysis_provider()
        df = provider.get_bars(sym, interval, lookback)
        if df is None or df.empty:
            return {"symbol": sym, "interval": interval, "bars": []}
        return {"symbol": sym, "interval": interval, "bars": _bars_payload(df)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/quote")
def get_quote_endpoint(symbol: str):
    """Anlık quote (canlı fiyat çizgisi/başlık güncellemesi için hafif uç).

    `def` (async DEĞİL): ağ çağrısı thread-havuzunda koşar, event-loop'u bloklamaz."""
    try:
        provider = _analysis_provider()
        q = provider.get_quote(symbol.upper().strip())
        if q is None:
            return {}
        ts = q.timestamp
        return {"symbol": q.symbol, "bid": q.bid, "ask": q.ask, "last": q.last,
                "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/llm-events")
def get_llm_events(symbol: str):
    """LLM (8-K olay-çıkarımı) ADAY sinyalleri — SALT cache okur, AI ÇAĞIRMAZ (ucuz).
    KENAR KANITLI DEĞİL; UI 'araştırma/aday' etiketiyle göstermeli (research/llm_event_test.py)."""
    try:
        from nihai.data.llm_event import cached_events
        sym = symbol.upper().strip()
        ev = cached_events(sym)             # SALT cache — AI/EDGAR çağırmaz (sayfa açılışı güvenli)
        if ev is None or ev.empty:
            return {"symbol": sym, "events": []}
        out = []
        for d, r in ev.iterrows():
            score = round(float(r.get("score", 0.0)), 2)
            sig = "LONG" if score >= 0.4 else ("SHORT" if score <= -0.4 else "WAIT")
            out.append({
                "date": str(d),
                "event_type": str(r.get("event_type", "none")),
                "direction": str(r.get("direction", "neutral")),
                "magnitude": round(float(r.get("magnitude", 0.0)), 2),
                "confidence": round(float(r.get("confidence", 0.0)), 2),
                "score": score, "signal": sig,
                "rationale": str(r.get("rationale", "")),
            })
        out.reverse()                       # en yeni üstte
        return {"symbol": sym, "events": out}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


# Tur-195 (risk envanteri N26): uç "rate-limitli" diyordu ama sınır YOKTU — WEB_TOKEN boşken yerel her süreç tek
# çağrıda 40 dosyalamaya kadar Gemini çağrısı yaptırabiliyor, arka arkaya çağrı kotayı/anahtarı harcıyordu. İki sınır:
# sembol başına soğuma (`LLM_REFRESH_COOLDOWN_SEC`, vars. 1.800 sn) + süreç başına kayan 1 saatlik DOSYALAMA bütçesi
# (`LLM_REFRESH_SAATLIK_DOSYA`, vars. 60). Bütçe çağrıdan ÖNCE ayrılır (eşzamanlı istekler aşamaz); aşımda 429 +
# Retry-After. Önbellekten okuma (`GET /api/llm-events`) etkilenmez.
_LLM_YENILEME_KILIT = threading.Lock()
_LLM_YENILEME_SON: dict[str, float] = {}
_LLM_YENILEME_HARCAMA: list[tuple[float, int]] = []


def _env_sayi(ad: str, varsayilan: float) -> float:
    try:
        v = float(os.getenv(ad) or varsayilan)
    except ValueError:
        return varsayilan
    return v if math.isfinite(v) and v >= 0 else varsayilan


def _llm_yenileme_izni(sym: str, n: int, simdi: float | None = None) -> tuple[bool, str, float]:
    """(izin, neden, bekle_sn). İzin verilirse soğuma ve bütçe BU çağrı için ayrılmış olur."""
    # Tur-199 (16K-1): duvar saati geri alınırsa (NTP düzeltmesi / elle ayar) `t - son` negatif olur ve soğuma ya da
    # bütçe penceresi sonsuza dek kilitli kalır → tekdüze saat; negatif fark "pencere dışı" sayılır.
    t = time.monotonic() if simdi is None else simdi
    soguma = _env_sayi("LLM_REFRESH_COOLDOWN_SEC", 1800.0)
    butce = int(_env_sayi("LLM_REFRESH_SAATLIK_DOSYA", 60.0))
    with _LLM_YENILEME_KILIT:
        son = _LLM_YENILEME_SON.get(sym)
        if son is not None and 0.0 <= t - son < soguma:
            return False, f"{sym} {soguma / 60:.0f} dk içinde zaten yenilendi", soguma - (t - son)
        _LLM_YENILEME_HARCAMA[:] = [(z, k) for z, k in _LLM_YENILEME_HARCAMA if 0.0 <= t - z < 3600.0]
        harcanan = sum(k for _, k in _LLM_YENILEME_HARCAMA)
        if harcanan + n > butce:
            bekle = 3600.0 - (t - _LLM_YENILEME_HARCAMA[0][0]) if _LLM_YENILEME_HARCAMA else 3600.0
            return False, f"saatlik LLM bütçesi dolu ({harcanan}/{butce} dosyalama)", max(bekle, 1.0)
        _LLM_YENILEME_SON[sym] = t
        _LLM_YENILEME_HARCAMA.append((t, n))
        return True, "OK", 0.0


@app.post("/api/llm-events/refresh")
def refresh_llm_events(symbol: str, max_filings: int = 10):
    """Yeni 8-K'ları LLM ile çıkar — AI BURADA çalışır (kullanıcı tetikler). Tur-195: sembol başına soğuma + saatlik
    dosyalama bütçesi (aşımda 429). Ücretsiz Gemini kotası: arka arkaya basma."""
    sym = symbol.upper().strip()
    # Tur-199 (16K-1): sembol önbellek dosya adına ve soğuma sözlüğüne girer → geçersiz/yol karakterli girdi
    # izin (bütçe) ayrılmadan ÖNCE reddedilir; aksi hâlde rastgele anahtarlar sözlüğü şişirir.
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]{0,11}", sym) or ".." in sym:
        raise HTTPException(status_code=400, detail="Geçersiz sembol.")
    n = max(1, min(int(max_filings), 40))
    ok, neden, bekle = _llm_yenileme_izni(sym, n)
    if not ok:
        raise HTTPException(status_code=429, detail=neden, headers={"Retry-After": str(math.ceil(bekle))})
    try:
        from nihai.data.llm_event import llm_events
        ev = llm_events(sym, refresh=True, max_filings=n)
        return {"symbol": sym, "refreshed": 0 if ev is None or ev.empty else int(len(ev))}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/analyze")
def analyze_symbol(symbol: str, interval: str = "1h"):
    """TEK sembol derin analizi: mevcut fiyat, yön, öngörü/hedef ('olması gereken')
    fiyat, stop, RR, kalite, P(win), rejim + tüm gösterge konsensüsü.

    SİNYAL-ONLY: emir göndermez. 'Öngörü aralığı' ufuk sonundaki fiyatın kalibre ~%80 aralığı
    (yalnız kalibre edildiği aralıkta; yön iddiası yok — Tur-84),
    'hedef' stratejinin RR hedefi, P(win) meta-model güvenidir — hiçbiri garanti değil.

    Eşzamanlılık/çekirdek notu: bu uç bilinçli olarak `def` (async DEĞİL). Detay
    sekmesinin maliyeti CPU değil AĞ I/O'dur (sağlayıcıdan bar çekme); göstergeler
    ~220 bar üzerinde milisaniyeler sürer. `def` olduğundan Starlette analizi worker
    thread-havuzunda koşturur → ağ beklerken event-loop boşa çıkar, 5sn'de bir gelen
    status/positions/logs istekleri donmaz ve birden çok sembol analizi I/O'da örtüşür.
    Tek sembolü çok çekirdeğe bölmek HIZ KAZANDIRMAZ (paralelleştirilecek CPU işi yok,
    süreç açma maliyeti net kayıp olur); asıl paralellik kazancı ÇOK sembol tarayan
    screener/backtest tarafındadır."""
    try:
        import numpy as np

        from nihai.execution.live_predict_service import (
            _apply_band,
            _apply_calibration,
            _bias_and_confidence,
            _et_gunu,
            _htf_direction,
            _last_valid,
            _load_band,
            _regime_tilt,
            _seans_acilisi,
            _yon_kipi,
        )
        from nihai.signals.indicators import ichimoku, indicator_panel
        from nihai.signals.market_regime import compute_regime
        from nihai.signals.meta_gate import get_gate
        from nihai.signals.strategy import (
            SignalAction,
            _SharedIndicators,
            generate_signal,
        )

        sym = symbol.upper().strip()
        if not sym:
            raise HTTPException(status_code=400, detail="Sembol boş olamaz.")
        _aralik_dogrula(interval)

        provider = _analysis_provider()
        df = _bars_for_analysis(provider, sym, interval, min_bars=60)
        if df is None or df.empty or len(df) < 60:
            got = 0 if df is None else len(df)
            hint = (" Kısa dilimlerde (1dk/5dk) ücretsiz IEX feed'i seyrek bar üretir; "
                    "15dk veya 1s deneyin." if interval in ("1m", "5m") else "")
            return {"symbol": sym, "ok": False,
                    "error": f"{sym} {interval} için yeterli veri yok "
                             f"({got}/60 bar).{hint}"}

        close = df["close"]
        last_close = float(close.iloc[-1])

        # Canlı fiyat (quote) — yoksa son kapanış
        bid = ask = 0.0
        live_price = 0.0
        try:
            q = provider.get_quote(sym)
            if q:
                live_price = float(getattr(q, "last", 0) or 0)
                bid = float(getattr(q, "bid", 0) or 0)
                ask = float(getattr(q, "ask", 0) or 0)
        except Exception:
            pass
        price = live_price if live_price > 0 else last_close

        # Gün-içi değişim — SEANS açılışından (Tur-84, BULGU-84-3; tahmin sekmesiyle aynı kaynak).
        # Eskiden barların UTC gece yarısından sonraki ilki okunuyordu: 1m/5m/1h'de seans öncesi bir
        # IEX işlemi ya da pencerenin başı. Açılış bilinmiyorsa None ("—"), uydurma yok.
        try:
            day_open = _seans_acilisi(provider, sym, _et_gunu(df.index[-1]))
        except Exception:
            day_open = None
        chg_pct = round((price - day_open) / day_open * 100.0, 2) if day_open else None

        # Göstergeler — Tur-7 paylaşımlı önbelleği sembol başına BİR kez kurulur ve
        # AŞAĞIDAKİ generate_signal + meta kapısı + açıklama kartı da onu kullanır.
        # Tur-43 öncesi bu beş gösterge `/api/analyze` içinde DÖRT KEZ hesaplanıyordu
        # (burada, generate_signal'in attığı iç önbellekte, kapının extract_features'ında
        # ve explain'in İKİNCİ extract_features'ında). Değerler birebir aynı.
        shared = _SharedIndicators(df)
        e20 = _last_valid(shared.ema(20))
        e50 = _last_valid(shared.ema(50))
        r = _last_valid(shared.rsi14())
        a = _last_valid(shared.atr14())
        adx_v = _last_valid(shared.adx_series())

        # Üst zaman dilimi + rejim
        htf_dir = 0
        try:
            htf_dir = _htf_direction(provider.get_bars(sym, "15m", lookback_bars=80))
        except Exception:
            htf_dir = 0
        regime = None
        try:
            regime = compute_regime(provider.get_bars("SPY", "1d", lookback_bars=220)).regime
        except Exception:
            regime = None

        # Tur-83: yönün fiyat girdisi canlı tahmin sekmesiyle AYNI kural (`_yon_kipi`):
        # varsayılan KARAR BARININ KAPANIŞI. Burada kotasyon sağlık denetimi bile yoktu —
        # EMA20'nin öbür yanına geçen bir kotasyon yönü çeviriyordu ve canlı defterde o
        # çevrilen yönler %26 isabet etti (BULGU-83-1). `price` gösterim/ATR hedefi için kalır.
        yon_px = last_close if _yon_kipi() == "bar" else price
        direction, _bias, conf_base = _bias_and_confidence(
            yon_px, e20, e50, r, adx_v, htf_dir=htf_dir, regime_tilt=1.0)
        confidence = float(np.clip(conf_base * _regime_tilt(regime, direction), 0.0, 1.0))
        # DÜRÜST metrik: 'Yön Güveni' ham skordur; 'Olasılık (kal.)' canlı defterde
        # GERÇEKLEŞEN isabete kalibre edilmiş hâlidir ve girdisi YAYINLANAN güvendir (Tur-83).
        # Eğri yalnız kendi aralığında uygulanır; başka aralıkta None ("—") döner.
        prob_cal = _apply_calibration(_calibration_points(interval), confidence)

        # Tur-84 (BULGU-84-2): `price ± ATR` yön-işaretli nokta tahmini SİLİNDİ (1m defterde "fiyat
        # değişmez"den ölçülerek kötüydü). Yerine tahmin sekmesiyle AYNI kalibre aralık; kuantiller
        # yalnız KENDİ aralığında (1m / defter ufku) geçerlidir — başka aralıkta "—".
        # Çapa son BAR KAPANIŞI (tahmin sekmesiyle aynı; kotasyon çapası ölçülerek kötüydü, BULGU-84-4).
        atr_pct = (a / last_close * 100.0) if (last_close > 0 and np.isfinite(a) and a > 0) else None
        # Kalibrasyon alanı AÇIK seanstır (tahmin sekmesiyle aynı kural) → kapalı piyasada "—".
        bant = _apply_band(_load_band(interval), sym, atr_pct) if is_market_open() else None
        band_lo = round(last_close * (1.0 + bant[0] / 100.0), 2) if bant else None
        band_hi = round(last_close * (1.0 + bant[1] / 100.0), 2) if bant else None
        exp_move = round(bant[2], 2) if bant else None

        # Tur-92 (BULGU-92-1): HER aralıkta tahmin fiyatı — ufuk tahmin defteriyle aynı (5 bar),
        # ölçek ATR14% (yukarıdaki `a` ile aynı seri), çapa son bar kapanışı. Gelecek bar zamanları
        # takvimden: tahmin noktası ve ileri Ichimoku bulutu grafikte doğru saate düşsün.
        # Kuantiller UZUN pencereden (1000 bar): 8 sembolde yürüyen kapsama 220 barda %66,7–83,3
        # saçılırken 1000 barda %74,6–81,2 (ölçüldü). Grafik/sinyal penceresi DEĞİŞMEZ; uzun seri
        # aynı son bara sahip değilse (önbellek anı farkı) kısa pencereye düşülür — çapa tek.
        from nihai.execution.prediction_tracker import HORIZON_BARS
        try:
            df_t = provider.get_bars(sym, interval, lookback_bars=1000)
        except Exception:
            df_t = None
        if df_t is None or len(df_t) < len(df) or df_t.index[-1] != df.index[-1]:
            df_t, sh_t = df, shared
        else:
            sh_t = _SharedIndicators(df_t)
        c_t = df_t["close"].to_numpy(dtype=float)
        tahmin = _tahmin_bandi(c_t, sh_t.atr14().to_numpy(dtype=float) / c_t * 100.0, HORIZON_BARS)
        try:
            gelecek = _gelecek_barlar(df.index[-1], interval, max(26, HORIZON_BARS))
        except Exception as e:
            logger.debug(f"[web] {sym} gelecek bar zamanları kurulamadı: {e}")
            gelecek = []
        if tahmin is not None:
            # hedef_ts = ufuk barının ETİKETİ (grafik ekseni); tahmin o barın KAPANIŞI içindir
            # (hedef_bitis_ts: etiket + bar süresi, seans kapanışında kırpılmış; 1d → seans kapanışı).
            tahmin["hedef_ts"] = gelecek[HORIZON_BARS - 1] if len(gelecek) >= HORIZON_BARS else None
            tahmin["hedef_bitis_ts"] = (_bar_bitisi(tahmin["hedef_ts"], interval)
                                        if tahmin["hedef_ts"] is not None else None)

        # Strateji sinyali (aksiyon/stop/hedef/RR/kalite + meta)
        # Tur-106 (BULGU-106-27): canlı taramayla AYNI strateji kaynağı ve AYNI günlük barlar. quant_trend günlük
        # barla karar verir (yalnız kapanmış günler, BULGU-106-17); bu uç onları geçmediği için kart gün-içi aralıkta
        # hep QUANT_GUNLUK_BAR_GEREKLI, 1d'de ise oluşmakta olan barın kararını gösteriyordu.
        from nihai.runtime_strategy import apply as _strateji_sec
        from nihai.signals.quant import CANLI_GUNLUK_BAR
        strateji = _strateji_sec()
        df_gunluk = None
        if strateji == "quant_trend":
            try:
                df_gunluk = kapanmis_gunluk(provider.get_bars(sym, "1d", lookback_bars=CANLI_GUNLUK_BAR))
            except Exception as e:
                logger.debug(f"[web] {sym} günlük barlar okunamadı: {e}")
        sig = generate_signal(sym, df, shared=shared, strategy_mode=strateji, df_daily=df_gunluk)
        pwin = None
        meta_explain = None
        # Meta kapı quant sinyalinde kapsam dışıdır (BULGU-97-4: TA ile eğitilen model ona p_win=0,00 basar).
        if (sig.action in (SignalAction.LONG, SignalAction.SHORT)
                and not is_quant_label((sig.metadata or {}).get("strategy"))):
            try:
                gate = get_gate()
                pwin = gate.probability(df, sig, shared=shared)
                # D1: SHAP-tarzı P(win) açıklaması (Tur-43: kendi içinde artık ikinci
                # bir extract_features koşmuyor; olasılık aynı vektörden türetiliyor).
                meta_explain = gate.explain(df, sig, shared=shared)
            except Exception:
                pwin = None

        # 'Olması gereken fiyat' referansları (çoklu — tek bir sihirli sayı değil)
        ma, _, _ = shared.bb20()   # detay panelinde yalnız orta-bant gösterilir
        panel = indicator_panel(df, live_price=price)
        ich = ichimoku(df)
        overlays = {k: _series_payload(v) for k, v in ich.items()}
        # İleri bulut (Tur-92): Senkou A/B tanım gereği 26 bar İLERİ çizilir; `ichimoku()` "şimdi"
        # değerini verdiği için grafikte bulut son barda bitiyordu. Son 26 kaydırılmamış değer
        # gelecek seans barlarına yerleşir — yalnız geçmiş veriden hesaplanır (look-ahead yok).
        ileri = gelecek[:26]
        ham_a = ((ich["tenkan"] + ich["kijun"]) / 2.0).to_numpy(dtype=float)[-26:]
        ham_b = ((df["high"].rolling(52).max() + df["low"].rolling(52).min()) / 2.0).to_numpy(dtype=float)[-26:]
        overlays["span_a_ileri"] = [{"time": t, "value": round(float(v), 4)}
                                    for t, v in zip(ileri, ham_a, strict=False) if np.isfinite(v)]
        overlays["span_b_ileri"] = [{"time": t, "value": round(float(v), 4)}
                                    for t, v in zip(ileri, ham_b, strict=False) if np.isfinite(v)]

        # Quant Beyin görüşü (Tur-92) — canlı tarama yolundaki `ai_advisor` ile AYNI motor ve AYNI
        # girdiler (özellik vektörü, meta p_win, kapanışlar); taraf sinyal WAIT ise yön
        # göstergesinden. `persist=False`: pano sorgusu karar defterine/anıya yazmaz.
        quant: dict | None
        try:
            from nihai.ai import decision as _decision
            from nihai.execution import ai_advisor as _aia
            from nihai.execution.ai_advisor import resolve_mode as _ai_kip
            from nihai.signals.meta_features import extract_features
            sinyal_tarafi = sig.action in (SignalAction.LONG, SignalAction.SHORT)
            taraf = sig.action.value if sinyal_tarafi else ("LONG" if direction == "+" else "SHORT")
            raw_pwin = (sig.metadata or {}).get("meta_p_win")
            if _aia.kapsam_disi(sig, strateji):   # Tur-99: canlı köprüyle AYNI kapsam kuralı (ve AYNI strateji kaynağı)
                quant = {"kip": _ai_kip(), "taraf": taraf, "taraf_kaynagi": "sinyal" if sinyal_tarafi else "yon",
                         "action": _aia.KAPSAM_DISI, "posterior": None, "karar": _aia.KAPSAM_NEDENI,
                         "kanit": [_aia.KAPSAM_NEDENI]}
            else:
                qd = _decision.decide(
                    sym, strateji, extract_features(df, sig, shared=shared),
                    p_win=float(raw_pwin) if raw_pwin is not None else None,
                    closes=close.to_numpy(dtype=float), side_hint=taraf,
                    record_episode=False, persist=False)
                quant = {"kip": _ai_kip(), "taraf": taraf,
                         "taraf_kaynagi": "sinyal" if sinyal_tarafi else "yon",
                         "action": qd.action, "posterior": round(qd.posterior, 3),
                         "prior": round(qd.prior_mean, 3), "conviction": round(qd.conviction, 3),
                         "utility": (round(qd.utility, 5) if qd.utility is not None else None),
                         "karar": qd.evidence[-1] if qd.evidence else "",
                         "kanit": qd.evidence}
        except Exception as e:
            logger.debug(f"[web] {sym} Quant görüşü üretilemedi: {e}")
            quant = {"hata": f"{type(e).__name__}: {e}"}

        # TD Sequential rakam-overlay (her anlamlı barın üstüne/altına setup/countdown no)
        import pandas as _pd

        from nihai.signals.indicators_ext import td_sequential_series
        td_markers = []
        for m in td_sequential_series(df):
            idx = df.index[m["pos"]]
            ts = _pd.Timestamp(idx)
            epoch = int(ts.tz_localize("UTC").timestamp() if ts.tzinfo is None else ts.timestamp())
            buy = m["dir"] == "buy"
            if m["kind"] == "cd":
                color = "#22d3ee" if buy else "#fb923c"   # countdown: cyan/turuncu
            else:
                color = "#22c55e" if buy else "#ef4444"   # setup: yeşil/kırmızı
            td_markers.append({
                "time": epoch,
                "position": "belowBar" if buy else "aboveBar",
                "color": color,
                "shape": "circle",
                "text": str(m["num"]),
            })
        fair_value = {
            "strategy_target": round(float(sig.target), 2) if sig.target else None,
            "ema50": round(e50, 2) if not np.isnan(e50) else None,
            # `ma.dropna().empty` yeni bir Series+Index tahsis eder; `count()` NA-olmayanı
            # C düzeyinde sayar (Tur-43, BULGU-43-2 deseninin üçüncü kopyası).
            "bb_mid": round(float(ma.iloc[-1]), 2) if ma.count() else None,
            "pivot": panel["pivots"].get("pivot") if panel.get("pivots") else None,
            "vwap": next((row["value"] for row in panel["rows"] if row["name"].startswith("VWAP")), None),
        }

        # Alt-grafikli göstergeler: fiyat ekseniyle aynı ölçeğe sığmayan osilatörler
        # (MACD, RSI) kendi alt panelinde çizilir. Detay sekmesi bunları zaman ekseni
        # senkron alt grafikler olarak gösterir. Yeni grafikli gösterge eklemek için
        # buraya bir seri payload'ı ekleyip HTML'de drawSubcharts'a bir blok eklemek yeter.
        macd_line, macd_signal, macd_hist = shared.macd()
        subcharts = {
            "macd": {
                "title": "MACD (12, 26, 9)",
                "macd": _series_payload(macd_line),
                "signal": _series_payload(macd_signal),
                "hist": _hist_payload(macd_hist),
            },
            "rsi": {
                "title": "RSI (14)",
                "rsi": _series_payload(shared.rsi14()),   # aynı seri, tekrar-hesap yok
                "levels": [30.0, 50.0, 70.0],
            },
        }

        return {
            "symbol": sym,
            "ok": True,
            "interval": interval,
            "as_of": df.index[-1].isoformat() if hasattr(df.index[-1], "isoformat") else str(df.index[-1]),
            "source": getattr(provider, "name", None) or DATA_PROVIDER,
            "bars_count": len(df),
            "price": round(price, 2),
            "bid": round(bid, 2),
            "ask": round(ask, 2),
            "last_close": round(last_close, 2),
            "chg_pct": chg_pct,
            "direction": direction,
            "confidence": round(confidence, 2),
            "prob_cal": (round(prob_cal, 3) if prob_cal is not None else None),
            "exp_move_pct": exp_move,
            "band_lo": band_lo,
            "band_hi": band_hi,
            "tahmin": tahmin,
            "gelecek": gelecek,
            "quant": quant,
            # Tur-122: quant sinyal ailelerinin son kapanmış gündeki skorları — canlı taramanın gölge ölçüsüyle AYNI
            # fonksiyon ve AYNI günlük barlar (karar DEĞİL; quant_trend kipinde, günlük bar yoksa None).
            "quant_aileler": _quant_aile_ozeti(df_gunluk),
            "regime": regime,
            "htf_dir": htf_dir,
            "signal": {
                "action": sig.action.value,
                "stop": round(float(sig.stop), 2) if sig.stop else None,
                "target": round(float(sig.target), 2) if sig.target else None,
                "hedef_nominal": not sabit_hedefle_cikar((sig.metadata or {}).get("strategy")),
                "rr": round(float(sig.rr_ratio or 0), 2),
                "quality": round(float(sig.quality_score or 0), 2),
                "pwin": (round(pwin, 3) if pwin is not None else None),
                "reasons": sig.reasons[:6],
                "strategy": sig.metadata.get("strategy") if sig.metadata else None,
                "meta_explain": meta_explain,
            },
            "order_plan": _order_plan(price, a, sig.action.value, sig.stop, sig.target,
                                      not sabit_hedefle_cikar((sig.metadata or {}).get("strategy"))),
            "fair_value": fair_value,
            "indicators": panel,
            "overlays": overlays,
            "subcharts": subcharts,
            "td_markers": td_markers,
            "bars": _bars_payload(df),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"[web] analiz hatası: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/watchlist")
def get_watchlist_data():
    try:
        import nihai.execution.watchlist as watchlist
        with PORTFOLIO_LOCK:
            return {
                "current": watchlist.current(),
                "pins": watchlist.pins(),
                "blocks": watchlist.blocks(),
                "last_scan": watchlist.last_scan()
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

@app.get("/api/greeks")
def get_greeks():
    try:
        with PORTFOLIO_LOCK:
            _store, portfolio = get_portfolio_status()
            agg = PortfolioGreeks()
            olculemeyen = sum(1 for p in portfolio.open_positions if p.asset_type == "option" and not p.greeks)
            for p in portfolio.open_positions:
                if p.greeks:
                    agg.add_position(p.greeks, p.quantity)
                elif p.asset_type == "stock":
                    sign = 1.0 if p.side == "LONG" else -1.0
                    hisseler_greek = GreekSet(delta=sign, gamma=0.0, theta=0.0, vega=0.0, iv=0.0)
                    agg.add_position(hisseler_greek, p.quantity, multiplier=1)
                    
            caps = CONFIG.greeks
            return {
                "olculemeyen": olculemeyen,     # Tur-204: Greek'i bilinmeyen opsiyon sayısı (toplama 0 girer)
                "delta": {
                    "value": round(agg.delta, 2),
                    "limit": caps.max_net_delta,
                    "pct": round(abs(agg.delta) / caps.max_net_delta * 100, 1) if caps.max_net_delta > 0 else 0
                },
                "gamma": {
                    "value": round(agg.gamma, 4),
                    "limit": caps.max_net_gamma,
                    "pct": round(abs(agg.gamma) / caps.max_net_gamma * 100, 1) if caps.max_net_gamma > 0 else 0
                },
                "theta": {
                    "value": round(agg.theta, 2),
                    "limit": caps.max_net_theta,
                    "pct": round(abs(agg.theta) / abs(caps.max_net_theta) * 100, 1) if caps.max_net_theta != 0 else 0
                },
                "vega": {
                    "value": round(agg.vega, 2),
                    "limit": caps.max_net_vega,
                    "pct": round(abs(agg.vega) / caps.max_net_vega * 100, 1) if caps.max_net_vega > 0 else 0
                }
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

@app.get("/api/sector-clustering")
def get_sectors():
    try:
        with PORTFOLIO_LOCK:
            _store, portfolio = get_portfolio_status()
            sector_counts = {}
            for pos in portfolio.open_positions:
                sector_counts[pos.sector] = sector_counts.get(pos.sector, 0) + 1
            
            limit = CONFIG.portfolio.max_per_sector_positions
            return {
                "limit": limit,
                "distribution": sector_counts
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

@app.get("/api/trades")
def get_trades():
    try:
        return parse_trade_log()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

@app.get("/api/equity")
def get_equity(limit: int = 1000):
    # Tur-134 (BULGU-134-Y36): `limit<=0` tüm dosyayı sınırsız döküyordu → 1–100.000.
    limit = max(1, min(int(limit), 100_000))
    """Temiz bakiye eğrisi — data/equity_curve.csv (main.append_equity_point yazar).
    trade_log.txt parse'ından (parse_trade_log) daha sağlam kaynak; grafik bunu tercih
    eder, boşsa /api/trades equity_curve'üne düşer. SİNYAL-ONLY, yalnız okuma."""
    import csv as _csv
    path = DATA_DIR / "equity_curve.csv"
    if not path.exists():
        return {"points": []}
    try:
        points = []
        with path.open(encoding="utf-8-sig", newline="") as f:      # Tur-134 (M30): BOM'lu dosya
            for row in _csv.DictReader(f):
                ts = (row.get("timestamp") or "").strip()
                try:
                    eq = float(row["equity"])
                except (KeyError, ValueError, TypeError):
                    continue
                if not math.isfinite(eq):          # Tur-134 (Y36): NaN nokta HTTP 500 veriyordu
                    continue
                # renderEquityChart pt.time'ı ' ' ile böler → "YYYY-MM-DD HH:MM" formatla
                points.append({"time": ts.replace("T", " ")[:16], "equity": round(eq, 2)})
        # Tur-204 (BULGU-204-9): kırpılmış serinin zirve/düşüş/değişimi tüm geçmiş gibi okunuyordu.
        return {"points": points[-limit:], "toplam_kayit": len(points), "kirpildi": len(points) > limit}
    except Exception as e:
        logger.warning(f"[web] equity_curve.csv okunamadı: {e}")
        return {"points": []}

_TEARSHEET_HATA: dict = {"ts": 0.0}


@app.get("/api/tearsheet")
def get_tearsheet(request: Request, refresh: bool = False):
    """P0-2 — quantstats tear-sheet (HTML). nihai.web.tearsheet.build_daily_returns
    kapanan sanal işlemlerin (data/trades.csv) GERÇEKLEŞMİŞ getirisinden günlük seri
    kurar; bu GEÇMİŞ MUHASEBE raporudur, ileri kestirim değildir (SİNYAL-ONLY).

    data/tearsheet.html <6 saatlik ise onu servis eder; yoksa/eskiyse veya ?refresh=1
    verilirse önce yeniden üretir. Üretim bloklayan dosya-IO + (ilk seferde) quantstats/
    matplotlib CPU işi olduğundan /api/var deseninde `def` (async def DEĞİL). quantstats
    kurulu değilse 503 JSON döner (kurulum ipucuyla)."""
    import time

    from nihai.web import tearsheet as ts

    path = ts.TEARSHEET_HTML
    stale = True
    if path.exists():
        stale = (time.time() - path.stat().st_mtime) >= 6 * 3600

    # Gemini ikinci incelemesi: üretim HATA verip dosya oluşmazsa her kimliksiz GET yeniden (ağır) üretim deniyordu →
    # son başarısız denemeden sonra 10 dk soğuma (yalnız bayatlık tetiklemesinde; `refresh=1` her zaman dener).
    soguma = not refresh and (time.time() - _TEARSHEET_HATA["ts"]) < 600
    # Tur-134 (BULGU-134-Y31, Gemini 7. denetim): `refresh` verilmeyince token istenmiyor ama dosya yoksa/bayatsa ağır
    # üretim (quantstats + diske yazım) KİMLİKSİZ koşuyordu. Token açıkken yetkisiz istek bayat dosyayı görür, üretemez.
    if stale and not refresh and not istek_yetkili(request):
        if path.exists():
            return HTMLResponse(path.read_text(encoding="utf-8"))
        return JSONResponse({"ok": False, "reason": "YETKI_GEREKLI",
                             "message": "Tear-sheet yok; token'lı ?refresh=1 ile üretin."}, status_code=401)
    if (refresh or stale) and not soguma:
        try:
            ts.generate_tearsheet(path)
        except ImportError as e:
            _TEARSHEET_HATA["ts"] = time.time()
            return JSONResponse(
                {"ok": False, "error": f"quantstats kurulu değil: {e}",
                 "hint": "Kurulum: .venv/Scripts/python.exe -m pip install quantstats"},
                status_code=503,
            )
        except Exception as e:
            _TEARSHEET_HATA["ts"] = time.time()
            raise HTTPException(status_code=500, detail=str(e)) from e

    if not path.exists():
        raise HTTPException(status_code=500, detail="tearsheet üretilemedi (dosya bulunamadı)")
    return HTMLResponse(path.read_text(encoding="utf-8"))

@app.get("/api/logs")
def get_logs():
    try:
        path = LOG_DIR / "system.log"
        if not path.exists():
            return []
            
        # Performanslı tail okuma algoritması (bellek ve CPU dostu)
        size = path.stat().st_size
        if size < 256 * 1024:  # 256KB altı ise doğrudan oku
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
                return [line.strip() for line in lines[-100:]]
                
        # 256KB üstü büyük log dosyaları için sondan geriye hızlı oku
        #
        # Tur-81 (Codex triyajı, madde C): eski gövde her adımda `buffer = chunk + buffer`
        # ile TAMPONUN TAMAMINI kopyalıyor ve `buffer.split(b"\n")` ile TAMAMINI yeniden
        # tarıyordu → okunan kuyruk B bayt / K blok iken O(B·K) kopyalama+tarama. Parçalar
        # listede TUTULUR, yalnız YENİ parça sayılır, birleştirme SONDA bir kez yapılır
        # (Tur-35'in `tail_lines` dersinin bu dosyadaki kopyası). Durma koşulu BİREBİR
        # korunur: `split` daima `satır_sonu + 1` öğe verir, yani eski `len(lines_list)<=150`
        # ile yeni `newlines < 150` AYNI adımda durur. UTF-8 `ignore` davranışı da aynıdır.
        with path.open("rb") as f:
            f.seek(0, 2)
            pointer = f.tell()
            chunks: list[bytes] = []
            newlines = 0
            block_size = 4096
            # En az 150 satır bulana kadar geriye oku (strip olunca 100 kalması için)
            while pointer > 0 and newlines < 150:
                step = min(block_size, pointer)
                pointer -= step
                f.seek(pointer)
                chunk = f.read(step)
                chunks.append(chunk)
                newlines += chunk.count(b"\n")
            lines_list = b"".join(reversed(chunks)).split(b"\n")

            decoded_lines = [line.decode("utf-8", errors="ignore").strip() for line in lines_list]
            valid_lines = [line for line in decoded_lines if line]
            return valid_lines[-100:]
    except Exception as e:
        return [f"Log okuma hatası: {e!s}"]

@app.get("/api/config")
def get_config():
    try:
        return {
            "per_trade_risk_pct": CONFIG.risk.per_trade_risk_pct,
            "daily_max_loss_pct": CONFIG.risk.daily_max_loss_pct,
            "consecutive_stops_cooldown": CONFIG.risk.consecutive_stops_cooldown,
            "max_gross_risk_pct": CONFIG.portfolio.max_gross_risk_pct,
            "max_net_directional_pct": CONFIG.portfolio.max_net_directional_pct,
            "wash_sale_days": CONFIG.regulation.wash_sale_days,
            "settlement_days": CONFIG.regulation.settlement_days,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

@app.post("/api/close-position")
def close_position(req: ClosePositionRequest):
    symbol = req.symbol.strip().upper()
    asset_type = req.asset_type.strip().lower()
    try:
        # Boş string ve case-sensitivity normalizasyonu
        expiry = None if not req.expiry or req.expiry.strip() == "" else req.expiry.strip()
        option_type = None if not req.option_type or req.option_type.strip() == "" else req.option_type.strip().lower()
        strike = req.strike
        
        # Tur-130 (BULGU-130-25): `next(...)` eksik kontrat alanlarıyla aynı semboldeki İLK kontratı sessizce
        # kapatıyordu (Tur-128 409 kuralını yalnız limit ucuna koymuştu). (BULGU-130-22): fiyat ağdan PORTFOLIO_LOCK
        # ALTINDA çekiliyordu → yavaş sağlayıcı ana döngünün stop/çıkış denetimini bloke ediyordu. Artık: (1) kilit
        # altında hedefi bul, (2) fiyatı kilit DIŞINDA çek, (3) kilit altında AYNI pozisyonu yeniden doğrula, kapat.
        from nihai.risk.temettu import kurumsal_takvim
        with PORTFOLIO_LOCK, _yazma_oturumu() as (_st, portfolio, _pm, canli_mi):
            eslesen = _poz_eslesenler(portfolio, symbol, asset_type, expiry, strike, option_type, req.entry_time)
            if not eslesen:
                raise HTTPException(status_code=404, detail=f"{symbol} ({asset_type}) açık pozisyonu bulunamadı.")
            if len(eslesen) > 1:
                raise HTTPException(status_code=409, detail=f"{symbol} için {len(eslesen)} pozisyon eşleşti — "
                                                            "vade/strike/tür belirtin.")
            hedef = eslesen[0]
            imza = (hedef.side, hedef.expiry, hedef.strike, hedef.option_type, str(hedef.entry_time))
        # Gemini ikinci incelemesi: her istekte `get_provider` YENİ sağlayıcı (alpaca_stream'de durdurulmayan WS thread'i)
        # kuruyordu → süreç başına tek işlem sağlayıcısı.
        takvim = ({}, {}) if canli_mi else kurumsal_takvim([hedef], now_et_naive().date())
        price = _anlik_kapanis_fiyati(_islem_saglayici(), hedef)
        with PORTFOLIO_LOCK, _yazma_oturumu() as (store, portfolio, pmgr, canli):
            if not canli:
                _kurumsal_uygula(pmgr, takvim)
            eslesen = [p for p in _poz_eslesenler(portfolio, symbol, asset_type, imza[1], imza[2], imza[3])
                       if p.side == imza[0] and str(p.entry_time) == imza[4]]
            if len(eslesen) != 1:
                raise HTTPException(status_code=409, detail=f"{symbol} pozisyonu fiyat okunurken değişti; yeniden deneyin.")
            pos = eslesen[0]
            pmgr.temettuleri_isle(pos, now_et_naive())
            if price is None:
                price = PositionManager._acil_fiyat(None, pos)
            closed = pmgr.force_close(pos, price, "WEB_MANUAL_CLOSE", now_et_naive())
            if closed:
                # Kapanış sonrası state'e kaydet (callbacks thread-safe içinde tetiklenecektir, 
                # ama state kalıcılığı için save() yapmalıyız)
                if not canli:   # canlıda defteri pmgr'ın kapanış kancası tutar (main._apply_close_bookkeeping)
                    store.record_trade_pnl(closed.realized_pnl)
                    store.register_close_for_wash_sale(closed.pos.symbol, closed.realized_pnl,
                                                       closed.exit_time, closed.pos.asset_type)
                    mult = 100 if closed.pos.asset_type == "option" else 1
                    store.add_unsettled_proceeds(closed.exit_price * closed.pos.quantity * mult,
                                                 closed.exit_time.date(), closed.pos.side)
                
                if store.kill_switch_active:
                    logger.warning("[web] Kill-switch aktif oldu!")
                
                store.save()
                return {"success": True, "message": f"{symbol} pozisyonu {closed.exit_price:.2f} fiyattan kapatıldı. PnL: {closed.realized_pnl:+.2f}"}
            raise HTTPException(status_code=500, detail="Pozisyon kapatılamadı.")
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"[web] Kapatma hatası: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e

@app.post("/api/flatten")
def flatten_all_positions():
    try:
        # Tur-130 (BULGU-130-22): fiyatlar kilit DIŞINDA önceden çekilir (`pmgr.acil_fiyatlar`); kilit altında
        # yalnız kapanış muhasebesi koşar.
        from nihai.risk.temettu import kurumsal_takvim
        with PORTFOLIO_LOCK, _yazma_oturumu() as (_st, portfolio, _pm, canli_mi):
            if not portfolio.open_positions:
                return {"success": True, "message": "Kapatılacak açık pozisyon bulunmamaktadır."}
            anlik = list(portfolio.open_positions)
        takvim = ({}, {}) if canli_mi else kurumsal_takvim(anlik, now_et_naive().date())
        fiyatlar = PositionManager.acil_fiyatlar(_islem_saglayici(), anlik)
        with PORTFOLIO_LOCK, _yazma_oturumu() as (store, portfolio, pmgr, canli):
            closed_list = []
            kapanan_hook = []
            baslangic_n = len(portfolio.open_positions)
            if not canli:
                pmgr.add_on_close(kapanan_hook.append)
                _kurumsal_uygula(pmgr, takvim)
            try:
                closed_list = pmgr.flatten_all(None, now_et_naive(), reason="WEB_MANUAL_FLATTEN", fiyatlar=fiyatlar)
            finally:
                # Tur-161 (11K-4): kısmi tasfiyede bile kapanan pozisyonlar diske kaydedilir ve dirilmez.
                kaydedilecek = kapanan_hook if len(kapanan_hook) > len(closed_list) else closed_list
                for ce in ([] if canli else kaydedilecek):   # canlıda kapanış kancası tutar
                    store.record_trade_pnl(ce.realized_pnl)
                    store.register_close_for_wash_sale(ce.pos.symbol, ce.realized_pnl, ce.exit_time,
                                                      ce.pos.asset_type)
                    mult = 100 if ce.pos.asset_type == "option" else 1
                    store.add_unsettled_proceeds(ce.exit_price * ce.pos.quantity * mult, ce.exit_time.date(),
                                                ce.pos.side)
                if kaydedilecek or len(portfolio.open_positions) != baslangic_n:
                    store.save()
            return {"success": True, "message": f"{len(closed_list)} açık pozisyon başarıyla kapatıldı (Flatten All)."}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"[web] Flatten hatası: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e

@app.post("/api/reset-killswitch")
def reset_killswitch():
    try:
        with PORTFOLIO_LOCK, _yazma_oturumu() as (store, _pf, _pm, _cn):
            store.kill_switch_active = False
            store.recent_trades_pnl.clear()
            store.save()
            return {"success": True, "message": "Kill-switch ve son işlemler geçmişi başarıyla sıfırlandı."}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

class UpdateConfigRequest(BaseModel):
    # Tur-127 (BULGU-127-14): aralık doğrulaması YOKTU — `per_trade_risk_pct=5` (%500) ya da negatif tavan
    # hem .env'e hem çalışan CONFIG'e yazılıyordu. Sınırlar geniş tutuldu (bugünkü .env/varsayılanlar içeride);
    # amaç ayar dayatmak değil, birim hatasını (yüzde ↔ kesir) ve işaret hatasını kapıda durdurmak.
    per_trade_risk_pct: float = Field(gt=0.0, le=0.10)
    daily_max_loss_pct: float = Field(ge=0.0, le=0.25)          # 0 = fren kapalı (config sözleşmesi)
    consecutive_stops_cooldown: int = Field(ge=0, le=100)      # 0 = soğuma kapalı
    max_gross_risk_pct: float = Field(gt=0.0, le=5.0)
    max_net_directional_pct: float = Field(gt=0.0, le=10.0)
    wash_sale_days: int = Field(ge=0, le=61)
    settlement_days: int = Field(ge=0, le=5)

    @field_validator("*", mode="before")
    @classmethod
    def _bool_red(cls, v):
        if isinstance(v, bool):
            raise ValueError("bool değer geçersiz")
        return v

@app.post("/api/update-config")
def update_config(req: UpdateConfigRequest):
    try:
        çiftler = (
            ("PER_TRADE_RISK_PCT", str(req.per_trade_risk_pct)),
            ("DAILY_MAX_LOSS_PCT", str(req.daily_max_loss_pct)),
            ("CONSECUTIVE_STOPS_COOLDOWN", str(req.consecutive_stops_cooldown)),
            ("MAX_GROSS_RISK_PCT", str(req.max_gross_risk_pct)),
            ("MAX_NET_DIRECTIONAL_PCT", str(req.max_net_directional_pct)),
            ("WASH_SALE_DAYS", str(req.wash_sale_days)),
            ("SETTLEMENT_DAYS", str(req.settlement_days)),
        )
        # Tur-186 (14Y-4): tüm anahtarlar TEK atomik .env yazımında toplanır; yazım başarılı olmadan
        # os.environ ve bellekteki CONFIG değiştirilmez (split-brain önlenir).
        with PORTFOLIO_LOCK:
            env_path = Path(__file__).resolve().parents[2] / ".env"  # repo kökü
            kalici = env_path.exists()
            if kalici:
                lines = env_path.read_text(encoding="utf-8-sig").splitlines()
                for key, val in çiftler:
                    pat = re.compile(rf"^\s*(?:export\s+)?{re.escape(key)}\s*=")
                    eslesen = [i for i, line in enumerate(lines) if pat.match(line)]
                    if eslesen:
                        son_i = eslesen[-1]
                        lines[son_i] = f"{key}={val}"
                        for idx in reversed(eslesen[:-1]):
                            lines.pop(idx)
                    else:
                        lines.append(f"{key}={val}")
                atomic_write_text(env_path, "\n".join(lines) + "\n")

            for key, val in çiftler:
                os.environ[key] = val

            # 2. CONFIG Nesnesini Runtime'da Güncelle (frozen=True dataclass override)
            object.__setattr__(CONFIG.risk, 'per_trade_risk_pct', req.per_trade_risk_pct)
            object.__setattr__(CONFIG.risk, 'daily_max_loss_pct', req.daily_max_loss_pct)
            object.__setattr__(CONFIG.risk, 'consecutive_stops_cooldown', req.consecutive_stops_cooldown)
            
            object.__setattr__(CONFIG.portfolio, 'max_gross_risk_pct', req.max_gross_risk_pct)
            object.__setattr__(CONFIG.portfolio, 'max_net_directional_pct', req.max_net_directional_pct)
            
            object.__setattr__(CONFIG.regulation, 'wash_sale_days', req.wash_sale_days)
            object.__setattr__(CONFIG.regulation, 'settlement_days', req.settlement_days)

        logger.info(f"[web] Sistem parametreleri başarıyla güncellendi ve kaydedildi. Cooldown stop: {req.consecutive_stops_cooldown}")
        if not kalici:       # Tur-204: dosya yokken de "kalıcı olarak kaydedildi" deniyordu
            return {"success": True, "message": "Parametreler yalnız bu oturum için güncellendi: .env dosyası yok, "
                                                "yeniden başlatınca eski değerlere döner."}
        return {"success": True, "message": "Yapılandırma parametreleri başarıyla güncellendi ve kalıcı olarak kaydedildi."}
    except Exception as e:
        logger.exception(f"[web] Config update error: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e

class UpdatePositionLimitsRequest(BaseModel):
    symbol: str
    asset_type: str
    stop: float
    target: float
    expiry: str | None = None
    strike: float | None = None
    option_type: str | None = None
    entry_time: str | None = None

_SEMBOL_RE = re.compile(r"[A-Z^][A-Z0-9.^-]{0,14}")
_ADET_TAVAN = 10_000_000
# Tur-135 (BULGU-135-8K3, Gemini 8. denetim): `price=1e305` sonlu olduğu için tüm kapıları geçiyor, 10.000 adetle notional
# 1e309 = inf state.json'a yazılıp /api/positions ve /api/status'u KALICI 500'e düşürüyordu. Hisse/prim fiyatı için
# ekonomik üst sınır (BRK-A ≈ 7e5) — sınırın üstü veri girişi hatasıdır.
_FIYAT_TAVAN = 1e7
_ISO_GUN_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


class OpenManualPositionRequest(BaseModel):
    symbol: str
    asset_type: str
    side: str
    # Tur-135 (BULGU-135-8M2): JSON `true` gevşek modda 1 adet sayılıyordu → katı tamsayı (bool/str/float reddedilir).
    quantity: StrictInt
    price: float | None = None
    stop: float
    target: float
    expiry: str | None = None
    strike: float | None = None
    option_type: str | None = None

@app.post("/api/update-position-limits")
def update_position_limits(req: UpdatePositionLimitsRequest):
    symbol = req.symbol.upper()
    # Tur-157 (BULGU-157-D4, Gemini 9. nesil): open-position `asset_type`ı küçük harfe çevirirken bu uç ham geçiriyordu →
    # "STOCK" ile açık pozisyon bulunamayıp 404.
    req.asset_type = (req.asset_type or "").strip().lower()
    # Tur-128 (BULGU-128-72, Gemini 3. tur): NaN/inf/negatif stop-hedef `state.json`'a yazılıp open_pnl/NLV'yi kalıcı
    # zehirliyordu. 0 = "yok" (sistem sözleşmesi); diğerleri sonlu ve pozitif olmalı.
    for ad, v in (("stop", req.stop), ("target", req.target)):
        if v is None or not math.isfinite(float(v)) or float(v) < 0 or float(v) > _FIYAT_TAVAN:
            raise HTTPException(status_code=400, detail=f"{ad} sonlu, ≥ 0 ve ≤ {_FIYAT_TAVAN:,.0f} olmalı.")
    try:
        with PORTFOLIO_LOCK, _yazma_oturumu() as (store, portfolio, pmgr, _canli):
            
            # Parametre normalizasyonu
            expiry = None if not req.expiry or req.expiry.strip() == "" else req.expiry
            option_type = None if not req.option_type or req.option_type.strip() == "" else req.option_type.strip().lower()
            
            # Eşleşen açık pozisyonu bul (Tur-130: ortak süzgeç — tip verilmişse EŞLEŞMELİ)
            eslesen = _poz_eslesenler(portfolio, symbol, req.asset_type, expiry, req.strike, option_type,
                                      req.entry_time)
            if len(eslesen) > 1:
                # Tur-128: eksik kontrat alanlarıyla aynı semboldeki İLK kontrat sessizce güncelleniyordu.
                raise HTTPException(status_code=409, detail=f"{symbol} için {len(eslesen)} pozisyon eşleşti — "
                                                            "vade/strike/tür belirtin.")
            pos = eslesen[0] if eslesen else None

            if not pos:
                raise HTTPException(status_code=404, detail=f"{symbol} ({req.asset_type}) açık pozisyonu bulunamadı.")

            # Tur-200 (17Y-4): yön kapısı. Eskiden LONG pozisyona fiyatın ÜSTÜNDE stop (ya da altında hedef) yazılabiliyor,
            # ilk check_exit anında sahte çıkış/yanlış R-katı üretiyordu. Referans = son işaret, yoksa giriş fiyatı
            # (None/bool değil, sonlu ve > 0). Opsiyon primi daima uzun taraftır. 0 = "yok" serbest kalır.
            def _ref_aday(v) -> float | None:
                if v is None or isinstance(v, bool):
                    return None
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    return None
                return f if math.isfinite(f) and f > 0 else None

            ref = _ref_aday(pos.last_mark)
            if ref is None:
                ref = _ref_aday(pos.entry_price)
            uzun = (pos.asset_type == "option" or str(pos.side).upper() == "LONG")
            if ref is not None:
                if uzun:
                    if req.stop > 0 and req.stop >= ref:
                        raise HTTPException(status_code=400,
                                            detail="Stop referans fiyatın (last_mark/giriş) altında olmalı.")
                    if req.target > 0 and req.target <= ref:
                        raise HTTPException(status_code=400, detail="Hedef referans fiyatın üstünde olmalı.")
                else:
                    if req.stop > 0 and req.stop <= ref:
                        raise HTTPException(status_code=400, detail="SHORT stop referans fiyatın üstünde olmalı.")
                    if req.target > 0 and req.target >= ref:
                        raise HTTPException(status_code=400, detail="SHORT hedef referans fiyatın altında olmalı.")
            elif req.stop > 0 and req.target > 0:
                # Referans yoksa yalnız stop↔hedef sırası denetlenir.
                if (uzun and req.stop >= req.target) or (not uzun and req.stop <= req.target):
                    raise HTTPException(status_code=400, detail="Stop ve hedef yönle tutarsız.")

            # Stop & target güncelle
            pos.stop = req.stop
            pos.target = req.target
            
            # PositionManager'daki tracker'ı da güncellemeliyiz ki check_exit düzgün çalışsın
            
            # Tracker key bul ve stop/target güncelle
            # PMGR tracker key formatı: key = f"{p.symbol}_{p.entry_time.isoformat()}_{p.side}_{id(p)}"
            for tracker in pmgr._trackers.values():
                if tracker.pos is pos:
                    # Tur-128 (BULGU-128-72): BAŞLANGIÇ stopu (1R) korunur — elle başabaşa çekilen stop 1R'yi 0'a
                    # indirip R-katı/izleyen stop/MFE give-back hesaplarını bozuyordu. Yalnız hiç kurulmamışsa yazılır.
                    if tracker.initial_stop <= 0:
                        tracker.initial_stop = req.stop
                    break
            
            store.save()
            logger.info(f"[web] {symbol} pozisyon limitleri başarıyla güncellendi: Stop={req.stop}, Target={req.target}")
            return {"success": True, "message": f"{symbol} limitleri güncellendi (Stop: ${req.stop:.2f}, Hedef: ${req.target:.2f})"}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"[web] Limit güncelleme hatası: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e

def _manuel_opsiyon_greekleri(provider, symbol: str, option_type, strike, expiry, prim) -> GreekSet:
    """Elle açılan opsiyonun Greekleri: dayanak kotasyonu + ödenen primden çözülen IV.

    Tur-202 (BULGU-202-3): her kontrata sabit `delta ±0,5 · gamma 0 · theta 0 · vega 0 · IV 0,30` yazılıyordu → Madde 27
    theta/vega/gamma bütçesi elle açılan opsiyonu HİÇ görmüyordu (Tur-37'nin kaldırdığı uydurma sabitlerin eşi). Çözülemezse
    (kotasyon yok, prim içsel değerin altında, vade günü) eski sabit yalnız DELTA için kalır ve günlüğe yazılır."""
    from nihai.risk.options_analyzer import compute_greeks, days_to_expiry
    try:
        q = provider.get_quote(symbol)
        g = compute_greeks(option_type=option_type, S=float(q.last), K=float(strike), T=days_to_expiry(expiry) / 365.0,
                           r=CONFIG.backtest.risk_free_rate, market_price=float(prim))
        if g is not None:
            return g
    except Exception as e:  # noqa: BLE001 — Greek ölçümü elle açılışı düşürmez
        logger.debug(f"[web] {symbol} manuel opsiyon Greekleri: {e}")
    logger.warning(f"[web] {symbol} {option_type} {strike} {expiry}: Greekler ölçülemedi — yalnız delta ±0,5 varsayıldı, "
                   "theta/vega/gamma bütçesinde görünmez")
    return GreekSet(delta=0.5 if option_type == "c" else -0.5, gamma=0.0, theta=0.0, vega=0.0, iv=0.3)


@app.post("/api/open-position")
def open_manual_position(req: OpenManualPositionRequest):
    # Tur-134 (BULGU-134-K16, Gemini 7. denetim): sembol doğrulanmıyordu (`=1+1` state.json → trades.csv → Excel
    # vergi CSV'sine formül olarak taşınıyordu), `quantity=10**309` `float()` taşmasıyla HTTP 500 veriyordu ve opsiyon
    # vadesi ISO denetlenmeden (`06/19/2026`) portföye yazılıp `update_all_with_quotes`'u her turda çökertiyordu.
    symbol = (req.symbol or "").strip().upper()
    if not _SEMBOL_RE.fullmatch(symbol):
        raise HTTPException(status_code=400, detail="Geçersiz sembol (A-Z, 0-9, . ^ - ; en çok 15 karakter).")
    side = req.side.upper()
    if side not in ("LONG", "SHORT"):
        raise HTTPException(status_code=400, detail="Geçersiz yön. LONG veya SHORT olmalıdır.")
    if not (0 < req.quantity <= _ADET_TAVAN):
        raise HTTPException(status_code=400, detail=f"Adet 1–{_ADET_TAVAN:,} arası tam sayı olmalıdır.")
    if req.expiry is not None and req.expiry.strip():
        # Tur-135 (BULGU-135-8M2): `strptime` "2026-1-1"i de kabul ediyordu; ön yüz (`safePos`) sıfır-dolgusuz vadeyi
        # reddedip boşaltınca pozisyon panoda kapatılamıyordu → tam ISO biçimi.
        try:
            if not _ISO_GUN_RE.fullmatch(req.expiry.strip()):
                raise ValueError
            datetime.strptime(req.expiry.strip(), "%Y-%m-%d")
        except ValueError:
            raise HTTPException(status_code=400, detail="expiry YYYY-AA-GG (ISO) olmalı.") from None
        req.expiry = req.expiry.strip()
    # Gemini 2. tur: "OPTION" gibi büyük harf opsiyon doğrulamasını atlayıp shares=0/contracts=0 ile 500'e düşüyordu.
    req.asset_type = (req.asset_type or "").strip().lower()
    if req.asset_type not in ("stock", "option"):
        raise HTTPException(status_code=400, detail="asset_type 'stock' ya da 'option' olmalıdır.")
    # Tur-131 (BULGU-131-B1, Gemini 4. denetim): Tur-130'un sonlu-strike kapısı yalnız opsiyon dalındaydı;
    # `asset_type="stock"` + `strike=NaN` state.json'a yazılıp sonraki her /api/positions'ı 500'e düşürüyordu.
    if req.strike is not None and (not math.isfinite(float(req.strike)) or float(req.strike) < 0
                                   or float(req.strike) > _FIYAT_TAVAN):
        raise HTTPException(status_code=400, detail="strike sonlu ve ≥ 0 olmalı.")
    if req.asset_type == "stock":
        # Tur-135 (BULGU-135-8M2): hisse pozisyonuna opsiyon alanları (strike −50, vade, tür) yazılıyordu.
        req.strike, req.expiry, req.option_type = None, None, None
    if req.price is not None and (not math.isfinite(float(req.price)) or float(req.price) < 0
                                  or float(req.price) > _FIYAT_TAVAN):
        # Tur-135 (BULGU-135-8K3/8M2): negatif fiyat sessizce canlı kotasyondan açılıyor, 1e305 kabul ediliyordu.
        # Boş (null) ya da 0 = "canlı fiyatı kullan" sözleşmesi korunur.
        raise HTTPException(status_code=400, detail=f"price boş bırakılmalı ya da 0–{_FIYAT_TAVAN:,.0f} arası olmalı.")
    if req.asset_type == "option":
        # Tur-127 (BULGU-127-1): bu sistem opsiyon YAZMAZ — `side` kontrat sahipliğidir, yön `option_type`tan
        # gelir (put = ayı). Opsiyon risk/PnL/teminat modeli yalnız uzun bacağı tanır; SHORT opsiyon açmak
        # yazılmış opsiyonu uzun-prim riskiyle defterlemek olurdu.
        if side != "LONG":
            raise HTTPException(status_code=400, detail="Opsiyon yalnız ALINIR (LONG). Ayı yön için option_type='p' seçin.")
        # Tur-130 (BULGU-130-17): `not nan` False ve `nan <= 0` False → strike NaN/inf kapıyı geçip state.json'a
        # yazılıyor, sonraki her /api/positions JSON serileştirmesi 500 veriyordu (kalıcı DoS).
        if (req.option_type or "").strip().lower() not in ("c", "p") or req.strike is None \
                or not math.isfinite(float(req.strike)) or req.strike <= 0 or not (req.expiry or "").strip():
            raise HTTPException(status_code=400, detail="Opsiyon için option_type (c/p), strike ve expiry gerekli.")

    try:
        # Tur-130 (BULGU-130-22): fiyat ağdan PORTFOLIO_LOCK DIŞINDA okunur (portföye bağlı değil); eskiden yavaş
        # sağlayıcı kilidi tutup ana döngünün stop denetimini bekletiyordu. Süreç başına tek işlem sağlayıcısı.
        provider = _islem_saglayici()

        # Opsiyon normalizasyonları
        expiry = None if not req.expiry or req.expiry.strip() == "" else req.expiry
        option_type = None if not req.option_type or req.option_type.strip() == "" else req.option_type.strip().lower()

        # Fiyatı belirle. Tur-128 (BULGU-128-72): `not nan` ve `nan <= 0` ikisi de False → NaN fiyat kapıyı geçip
        # pozisyonu zehirliyordu; sonlu olmayan fiyat "verilmedi" sayılır.
        price = req.price if req.price is not None and math.isfinite(float(req.price)) else None
        if not price or price <= 0:
            if req.asset_type == "option":
                from nihai.risk.option_strategy import get_option_premium_now
                # Opsiyon premium'u ancak tüm kontrat alanları (tür/strike/vade) verilmişse
                # çekilebilir; eksikse None bırak → aşağıda 400 ile elle fiyat istenir.
                if option_type and req.strike and expiry:
                    price = get_option_premium_now(provider, symbol, option_type, req.strike, expiry)
                else:
                    price = None
            else:
                q = provider.get_quote(symbol)
                price = q.last if q and q.last > 0 else None

        manuel_greek = (_manuel_opsiyon_greekleri(provider, symbol, option_type, req.strike, expiry, price)
                        if req.asset_type == "option" else None)      # ağ çağrısı → kilit DIŞINDA

        with PORTFOLIO_LOCK, _yazma_oturumu() as (store, portfolio, pmgr, _canli):
            if not price or not math.isfinite(float(price)) or price <= 0:
                raise HTTPException(status_code=400, detail=f"{symbol} için anlık fiyat alınamadı. Lütfen giriş fiyatını elle girin.")
            if float(price) > _FIYAT_TAVAN:
                raise HTTPException(status_code=400, detail=f"{symbol} fiyatı {_FIYAT_TAVAN:,.0f} üst sınırını aşıyor.")
            for ad, v in (("stop", req.stop), ("target", req.target)):
                if v is None or not math.isfinite(float(v)) or float(v) < 0 or float(v) > _FIYAT_TAVAN:
                    raise HTTPException(status_code=400, detail=f"{ad} sonlu, ≥ 0 ve ≤ {_FIYAT_TAVAN:,.0f} olmalı.")
            # Tur-135 (BULGU-135-8M2) + Tur-186 (14Y-4): kayma SONRASI beklenen doluma göre de
            # stop/hedef yönü doğrulanır (aksi halde dolum fiyatı ilk tikte hedefi/stopu geçer).
            uzun = side == "LONG" or req.asset_type == "option"
            slip = getattr(pmgr, "slip", None) or SlippageModel()
            fill_preview = slip.apply_entry(price, side, req.asset_type)
            if req.stop and ((uzun and (req.stop >= price or req.stop >= fill_preview))
                             or (not uzun and (req.stop <= price or req.stop <= fill_preview))):
                raise HTTPException(status_code=400, detail="Stop giriş fiyatının yanlış tarafında.")
            if req.target and ((uzun and (req.target <= price or req.target <= fill_preview))
                               or (not uzun and (req.target >= price or req.target >= fill_preview))):
                raise HTTPException(status_code=400, detail="Hedef giriş fiyatının yanlış tarafında.")
                
            sig_action = SignalAction.LONG if side == "LONG" else SignalAction.SHORT
            sig = Signal(
                symbol=symbol,
                action=sig_action,
                price=price,
                stop=req.stop,
                target=req.target,
                reasons=["MANUAL_OPERATOR_ORDER"]
            )
            
            # Opsiyonda 1 kontrat = 100 dayanak; eksik çarpan R-katını 100× küçük gösteriyordu (Tur-127).
            carpan = 100.0 if req.asset_type == "option" else 1.0
            sizing = {
                "shares": req.quantity if req.asset_type == "stock" else 0,
                "contracts": req.quantity if req.asset_type == "option" else 0,
                "risk_dollars": abs(price - req.stop) * req.quantity * carpan
            }
            if not (math.isfinite(float(price) * req.quantity * carpan) and math.isfinite(sizing["risk_dollars"])):
                raise HTTPException(status_code=400, detail="Notional / risk sonlu değil (fiyat × adet taşması).")

            greeks = manuel_greek

            opened = pmgr.open_from_signal(
                signal=sig,
                sizing=sizing,
                now=now_et_naive(),
                sector=get_sector(symbol),
                asset_type=req.asset_type,
                option_type=option_type,
                strike=req.strike,
                expiry=expiry,
                greeks=greeks,
                iv=greeks.iv if greeks is not None else None,
                strategy_name="Operator Manual Order"
            )
            if isinstance(pmgr, PositionManager) and opened is None:
                raise HTTPException(status_code=400, detail=f"{symbol} pozisyonu açılamadı.")
            
            store.save()
            logger.info(f"[web] Operatör manuel işlem açtı: {symbol} {side} {req.quantity}x @ {price:.2f}")
            return {"success": True, "message": f"{symbol} ({side}) manuel pozisyonu {price:.2f} fiyattan başarıyla açıldı."}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"[web] Manuel işlem açma hatası: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e

class WatchlistAddRequest(BaseModel):
    symbol: str
    pin: bool = True

class WatchlistRemoveRequest(BaseModel):
    symbol: str
    block: bool = True

@app.post("/api/watchlist/add")
def watchlist_add(req: WatchlistAddRequest):
    symbol = req.symbol.upper().strip()
    try:
        import nihai.execution.watchlist as watchlist
        with PORTFOLIO_LOCK:
            changed = watchlist.add(symbol, pin=req.pin, source="web")
            if changed:
                return {"success": True, "message": f"{symbol} izleme listesine eklendi (Pin={req.pin})."}
            return {"success": False, "message": f"{symbol} zaten listede veya eklenemedi."}
    except Exception as e:
        logger.exception(f"[web] Watchlist ekleme hatası: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e

@app.post("/api/watchlist/remove")
def watchlist_remove(req: WatchlistRemoveRequest):
    symbol = req.symbol.upper().strip()
    try:
        import nihai.execution.watchlist as watchlist
        with PORTFOLIO_LOCK:
            changed = watchlist.remove(symbol, block=req.block)
            if changed:
                return {"success": True, "message": f"{symbol} izleme listesinden çıkarıldı (Block={req.block})."}
            return {"success": False, "message": f"{symbol} listede bulunamadı."}
    except ValueError as e:                  # Tur-135 (BULGU-135-8M1): geçersiz sembol → 400 (eskiden kabul ediliyordu)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception(f"[web] Watchlist çıkarma hatası: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e

# Tur-18 — backend'de VAR olup panoda GÖRÜNMEYEN yeteneklerin uçları (Quant Beyin,
# piyasa istihbaratı, opsiyon zinciri, araçlar, sistem sağlığı). Salt-okunur/gölge;
# sinyal/execution'a bağlanmaz. En sonda import edilir: api_extra `_analysis_provider`'ı
# çağrı anında geç-import ettiğinden döngü oluşmaz.
from nihai.web.api_extra import router as _extra_router  # noqa: E402

app.include_router(_extra_router)

# Tur-56 — QUANT MODELLERİ: quant_math/options_math/advanced_math/microstructure/
# portfolio/regime_hmm çıktılarının GRAFİĞE HAZIR yüzeyi. Yeni matematik yok; var olan
# fonksiyonların seri/ızgara çıktıları. Aynı geç-import gerekçesi (api_extra ile aynı).
from nihai.web.api_quant import router as _quant_router  # noqa: E402

app.include_router(_quant_router)

from nihai.web.api_lab import router as _lab_router  # noqa: E402
from nihai.web.api_operations import router as _operations_router  # noqa: E402

app.include_router(_lab_router)
app.include_router(_operations_router)

# Tur-103 — Emir Akışı (footprint · hacim profili · baloncuklar · kriptoda likidite ısı haritası). KARAR-DIŞI.
from nihai.web.api_orderflow import router as _orderflow_router  # noqa: E402

app.include_router(_orderflow_router)

# Tur-189 — 3B MODELLER: quant/hesaplama modellerinin 3B sahneleri + OBJ/PLY/CSV/HTML dışa aktarımı. KARAR-DIŞI; yeni
# matematik yok (her sahne bir 2B ucun ya da onun fonksiyonunun ızgara taramasıdır, parite testleri tur189'da).
from nihai.web.api_3b import router as _uc_boyut_router  # noqa: E402

app.include_router(_uc_boyut_router)

# Tur-196 — OPSİYON MASASI: tek kontratın 9 modelle fiyatı, primin oynaklık tahminlerine karşı değerlendirmesi
# ("değer mi?"), zincir tarayıcı ve çok bacaklı strateji. KARAR-DIŞI, salt-okunur (IV geçmişine bile yazmaz).
from nihai.web.api_opsiyon import router as _opsiyon_router  # noqa: E402

app.include_router(_opsiyon_router)


# Threaded starter function
def start_web_server():
    """Arka planda FastAPI sunucusunu uvicorn ile başlatır."""
    logger.info(f"[web] Web sunucusu başlatılıyor: http://{WEB_HOST}:{WEB_PORT}")
    # Canlı fiyat-tahmin servisini arka planda başlat (tek paylaşılan provider).
    try:
        from nihai.execution.live_predict_service import get_service
        get_service().start()
    except Exception as e:
        logger.warning(f"[web] tahmin servisi başlatılamadı: {e}")
    config = uvicorn.Config(app, host=WEB_HOST, port=WEB_PORT, log_level="warning")
    server = uvicorn.Server(config)
    
    # Thread daemon olarak ayarlanır, böylece main.py durduğunda web sunucusu da durur.
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    return t

if __name__ == "__main__":
    ensure_utf8_stdout()   # Tur-24: yönlendirilmiş stdout'ta cp1254 çökmesini önle
    # Tek başına test etmek için
    logger.info("Web sunucusu bağımsız olarak başlatılıyor...")
    try:
        from nihai.execution.live_predict_service import get_service
        get_service().start()
    except Exception as e:
        logger.warning(f"[web] tahmin servisi başlatılamadı: {e}")
    uvicorn.run(app, host="127.0.0.1", port=8765)
