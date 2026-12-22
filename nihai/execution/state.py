"""
state.py — Kalıcı durum (cooldown, sanal pozisyonlar, kill-switch, gün-içi sayaç).

PDF Referansları:
- Madde 19 : Karar/işlem kalıcı dosyalara
- Madde 20 : Strateji kill-switch (rolling expectancy)
- Madde 41 : Başlangıç mutabakatı (sanal portföyde bile state ↔ portfolio tutarlılık)

JSON formatında diske yazılır. main.py başlangıçta okur, doğrular, hazırsa devam eder.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from collections import deque
from dataclasses import asdict, fields, is_dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from loguru import logger

from nihai.atomic_io import atomic_replace, atomic_write_text, tmp_path
from nihai.config import (
    CONFIG,
    ENABLE_KILL_SWITCH,
    HTF_INTERVAL,
    INTERVAL_MINUTES,
    KILL_SWITCH_MIN_TRADES,
    KILL_SWITCH_RESET_EXPECTANCY,
    KILL_SWITCH_WINDOW,
    STATE_FILE,
)
from nihai.risk.risk_manager import PortfolioState, VirtualPosition

# Tur-106 (BULGU-106-2): anahtar DOSYA başına. Tur-102'den beri aynı süreç 6 gölge kasa durumunu
# sırayla yüklüyor; tek süreç-genel anahtar her yüklemede değiştiği için Tur-89'un "yalnız
# değişince" kuralı hiç tutmuyordu (1 Ekim: system.log satırlarının %31'i bu satırdı).
_LAST_LOAD_LOG: dict[str, tuple[float, int]] = {}
_OKUMA_DENEME = 6       # 0,1·2^k sn aralıklarla (~3 sn; `atomic_io` yazma tarafıyla aynı sabır)


def _sonlu_float(v, default: float) -> float:
    """Tur-185 (13K-1): JSON `null` (`save._json_temiz` NaN/inf → None) veya bozuk tipte güvenli float."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return float(default)
    fv = float(v)
    return fv if math.isfinite(fv) else float(default)


def _sonlu_float_veya_yok(v) -> float | None:
    """Tur-186 (14Y-1): alan var ama bozuk/null/NaN/inf ise `None` döndür (varsayılana aklamama için)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    fv = float(v)
    return fv if math.isfinite(fv) else None


def _tam_sayi(v, default: int) -> int:
    if isinstance(v, bool) or v is None:
        return default
    if isinstance(v, float) and not (math.isfinite(v) and v.is_integer()):
        return default
    try:
        return int(v)
    except (TypeError, ValueError, OverflowError):
        return default


def _pozitif_tam_sayi(v) -> int | None:
    """Tur-186 (14Y-1): pozisyon adedi sonlu pozitif tam sayı değilse None döner."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, float) and not (math.isfinite(v) and v.is_integer()):
        return None
    try:
        n = int(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return n if n > 0 else None


def kill_switch_adimi(pencere: deque, aktif: bool, pnl: float, *, min_islem: int | None = None,
                      sifirlama: float | None = None) -> bool:
    """Madde 20 kill-switch'inin TEK kuralı (Tur-136, BULGU-136-Y1): `pnl`i yürüyen pencereye ekler, yeni `aktif`i döndürür.

    Pencerede ≥ `min_islem` işlem varken ortalama < 0 → aktif; aktifken ortalama ≥ `sifirlama` → kilit kalkar. Canlı
    `StateStore.record_trade_pnl` ve backtest motorları AYNI fonksiyonu çağırır — backtest eskiden 30/50'yi sabit kodluyor
    ve otomatik sıfırlamayı hiç uygulamıyordu (portföy koşusunda açık pozisyonların kapanışı kilidi kaldıramıyordu).
    Sonlu olmayan PnL pencereye YAZILMAZ (Tur-132 Y3). Varsayılanlar config'ten çağrı anında okunur."""
    try:
        pnl = float(pnl)
    except (TypeError, ValueError):
        return aktif
    if not math.isfinite(pnl):
        return aktif
    pencere.append(pnl)
    esik_n = KILL_SWITCH_MIN_TRADES if min_islem is None else int(min_islem)
    if len(pencere) < esik_n:
        return aktif
    ort = sum(pencere) / len(pencere)
    if not aktif and ort < 0:
        return True
    if aktif and ort >= (KILL_SWITCH_RESET_EXPECTANCY if sifirlama is None else float(sifirlama)):
        return False
    return aktif


def _takas_gunu(satis: date, n: int) -> date:
    """T+n takas tarihi — n İŞ GÜNÜ sonra (NYSE seansları; Madde 23).

    Tur-127 (BULGU-127-31): eskiden `satis + timedelta(days=n)` = TAKVİM günü → Cuma satışı Cumartesi,
    tatil öncesi satış tatil günü "takas edilmiş" sayılıyordu (nakit hesap kuralı gerçek takastan erken açılır).
    Yaklaşıklık: takas Fed/SIFMA iş günüyle yapılır; NYSE açık ama bankaların kapalı olduğu iki gün (Columbus,
    Veterans) burada takas günü SAYILIR. Takvim okunamazsa takvim gününe düşülür (eski davranış)."""
    # Tur-132 (BULGU-132-M12, Gemini 5. denetim): `datetime` girdisi n ≤ 0 ve takvim-hatası dallarında `datetime`
    # dönüyordu → lot `'2026-05-02T14:30:00'` yazılıp metin kıyasında 1 gün FAZLA kilitli kalıyor, `cash_timeline`
    # `date.fromisoformat` ValueError ile çöküyordu. Her dal `date` döndürür.
    if isinstance(satis, datetime):
        satis = satis.date()
    if n <= 0:
        return satis
    try:
        import pandas as pd

        from nihai.data.market_calendar import NYSE
        gun = pd.Timestamp(satis).normalize()     # datetime gelirse saat bileşeni takvim sorgusunu düşürmesin
        oturum = gun if NYSE.is_session(gun) else NYSE.date_to_session(gun, direction="previous")
        return NYSE.session_offset(oturum, n).date()
    except Exception:  # noqa: BLE001 — takvim hatası defteri düşürmesin
        return satis + timedelta(days=n)


def _serialize(obj):
    if is_dataclass(obj):
        return {k: _serialize(v) for k, v in asdict(obj).items()}
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if isinstance(obj, deque):
        return list(obj)
    return obj


def _deserialize_position(d: dict) -> VirtualPosition:
    """JSON'dan yüklenen pozisyon dict'ini VirtualPosition'a çevirir.

    BUG düzeltmesi: `VirtualPosition(**pos)` tip dönüşümü yapmaz → entry_time bir
    STRING, greeks bir DICT olarak kalıyordu. Restart sonrası taşınan pozisyon
    kapanınca post-mortem `exit_time - entry_time` TypeError, Greek toplamada
    `greeks.delta` AttributeError veriyordu. Burada doğru tiplere parse edilir.
    """
    from nihai.risk.options_analyzer import GreekSet
    d = dict(d)
    et = d.get("entry_time")
    if isinstance(et, str):
        try:
            d["entry_time"] = datetime.fromisoformat(et)   # tam zaman (eski date-only da midnight olur)
        except ValueError:
            d["entry_time"] = date.fromisoformat(et)
    g = d.get("greeks")
    if isinstance(g, dict):
        try:
            d["greeks"] = GreekSet(**g)
        except TypeError:
            d["greeks"] = None
    # Bilinmeyen/fazla anahtarları ele (ileri uyumluluk)
    valid = {f.name for f in fields(VirtualPosition)}
    d = {k: v for k, v in d.items() if k in valid}
    # Tur-185 (13K-1): `save()` NaN/inf floatları `null` yazar → yeniden yüklemede `None` TypeError atmasın.
    for ad in ("entry_price", "stop", "target", "last_mark", "izleyen_mesafe", "en_iyi_fiyat", "en_kotu_fiyat",
               "ilk_stop"):
        if ad in d:
            d[ad] = _sonlu_float(d[ad], 0.0)
    # Tur-201 (BULGU-201-8): bu ikisinde `None` = ÖLÇÜLMEDİ. 0,0'a çevrilince maliyet ayrıştırması sıfırı gerçek fiyat
    # sayıp nominalin tamamını (100 × 100 $ → 10.000 $) uygulama farkı yazıyordu.
    for ad in ("entry_signal_price", "entry_decision_price"):
        if ad in d:
            d[ad] = _sonlu_float_veya_yok(d[ad])
    if "quantity" in d:
        d["quantity"] = _tam_sayi(d["quantity"], 0)
    return VirtualPosition(**d)


class StateStore:
    """Sanal portföy + rolling expectancy + cooldown'lar."""

    def __init__(self, path: Path | None = None):
        # Tur-135 (BULGU-135-8E1, Gemini 8. denetim): varsayılan `path=STATE_FILE` İMPORT anında bağlanıyordu → testin
        # `state.STATE_FILE`ı geçici dizine çevirmesi işe yaramıyor, kimliksiz yazım kapalı projenin CANLI state.json'una
        # gidiyordu (8. nesil denetimi 3 sentetik pozisyonu böyle yazdı). Yol çağrı anında modül değişkeninden çözülür.
        self.path = Path(path) if path is not None else STATE_FILE
        self.portfolio: PortfolioState | None = None
        self.recent_trades_pnl: deque[float] = deque(maxlen=KILL_SWITCH_WINDOW)  # Madde 20
        self.kill_switch_active: bool = False
        self.symbol_cooldowns: dict[str, datetime] = {}          # Madde 7
        # Madde 53 — wash-sale defteri: son kapanan zararlı işlemler {symbol, date(iso), loss}
        self.loss_history: list[dict] = []
        # Sinyal akışı kalıcılığı (restart'ta kaybolmasın)
        self.recent_signals: list[str] = []
        # Madde 23 — T+1: takas edilmemiş nakit dilimleri {settle_date(iso), amount}
        self.unsettled_lots: list[dict] = []
        # Tur-106 (BULGU-106-34) — quant taramasının GEÇİCİ izleri (state.json'a YAZILMAZ; süreç ömürlü):
        # sembol başına son değerlendirme anı (ET) ve o ET günü yazılmış muhafız satırları. `main.scan_symbol`
        # okur; bu öznitelikleri taşımayan depo (test ikizi) seyreltilmez.
        self.quant_son_tarama: dict[str, datetime] = {}
        self.quant_gun_satiri: dict = {"gun": None, "s": set()}
        # Tur-109 (BULGU-109-1): yüklenen dosyanın `saved_at`ı (YEREL yazılır, burada ET'ye çevrilir; Tur-198 N13
        # `nihai.zaman_sozlesmesi`) = önceki sürecin son işlediği an.
        # İlk `save()` onu ezmeden ÖNCE okunur; imleci olmayan eski pozisyonların kaçırılan barları buradan telafi edilir.
        self.onceki_kayit: datetime | None = None
        # Tur-201 (BULGU-201-2): son yüklemede bozuk bulunan durum dosyasının özgün kopyası ve nedeni (None = sağlam).
        self.karantina: Path | None = None
        self.karantina_neden: str = ""

    def _oku(self) -> bytes | None:
        """Durum dosyasını oku (yoksa None); geçici kilit/OneDrive hatasında kısa aralıklarla yeniden dene, sonunda YÜKSELT.

        Tur-201 (BULGU-201-2): okuma hatası bozuk içerik DEĞİLDİR. Eskiden `load_or_init`in genel `except` dalına düşüyor,
        tek bir Errno 22 portföyü (özkaynak, ATH, açık pozisyonlar) INITIAL_EQUITY'lik boş hesapla değiştiriyor ve
        sonraki `save()` gerçeğin üstüne yazıyordu."""
        for k in range(_OKUMA_DENEME):
            try:
                return self.path.read_bytes()
            except FileNotFoundError:
                return None
            except OSError as e:
                if k == _OKUMA_DENEME - 1:
                    logger.error(f"[state] durum dosyası okunamadı ({e}) — sıfırdan BAŞLATILMADI, dosyaya dokunulmadı")
                    raise
                time.sleep(0.1 * 2 ** k)
        raise AssertionError("ulaşılmaz")

    def _karantinaya_al(self, ham: bytes, neden: str) -> None:
        """Bozuk içeriğin birebir kopyası `<dosya>.bozuk-<özet>` (aynı içerik bir kez yazılır; pano sürekli yoklar)."""
        hedef = self.path.with_name(f"{self.path.name}.bozuk-{hashlib.sha256(ham).hexdigest()[:12]}")
        self.karantina, self.karantina_neden = hedef, neden
        try:
            if not hedef.exists():
                ara = tmp_path(hedef)
                ara.write_bytes(ham)
                atomic_replace(ara, hedef)
                logger.error(f"[state] {neden} → özgün dosya {hedef.name} olarak saklandı")
        except OSError as e:
            logger.error(f"[state] bozuk dosya yedeklenemedi ({e}) — kayıt durduruldu")
            raise

    # -----------------------------------------------------------------
    def load_or_init(self, initial_equity: float) -> PortfolioState:
        self.karantina, self.karantina_neden = None, ""
        ham = self._oku()
        if ham is not None:
            kusurlar: list[str] = []
            try:
                # Tur-135 (BULGU-135-8Y4): BOM'lu state.json `utf-8` ile okunamayıp `except` dalında TÜM portföyü
                # (açık pozisyonlar, loss_history, kill_switch) sıfırlıyordu → utf-8-sig (BOM'suz dosyada özdeş).
                raw = json.loads(ham.decode("utf-8-sig"))
                if not isinstance(raw, dict):
                    raise ValueError("kök nesne dict olmalı")
                p = raw.get("portfolio", {})
                if not isinstance(p, dict):
                    raise ValueError("portfolio alanı dict olmalı")
                dtw_raw = p.get("day_trades_window_start")
                dtw = date.today()
                if isinstance(dtw_raw, str) and dtw_raw:
                    try:
                        dtw = date.fromisoformat(dtw_raw)
                    except (ValueError, TypeError):
                        logger.error(f"[state] bozuk day_trades_window_start atlandı: {dtw_raw!r}")
                # Tur-186 (14Y-1 / T185-2, T185-3): alan varsa ama null/bozuksa initial_equity'ye
                # aklanmaz — fail-closed 0.0 / NaN korunur; bozuk quantity'li pozisyonlar tekil elenir.
                eq_raw = _sonlu_float_veya_yok(p.get("equity"))
                if "equity" in p and eq_raw is None:
                    logger.error("[state] bozuk/null equity alanı (fail-closed 0.0 atanıyor)")
                    kusurlar.append("equity")
                    eq_val = 0.0
                else:
                    eq_val = float(initial_equity) if eq_raw is None else eq_raw
                ath_raw = _sonlu_float_veya_yok(p.get("ath_equity"))
                if "ath_equity" in p and ath_raw is None:
                    logger.error("[state] bozuk/null ath_equity alanı (0.0 atanıyor)")
                    kusurlar.append("ath_equity (düşüş ölçümü sıfırlanır)")
                    ath_val = 0.0
                else:
                    ath_val = float(initial_equity) if ath_raw is None else ath_raw
                cash_raw = _sonlu_float_veya_yok(p.get("cash_balance"))
                if "cash_balance" in p and cash_raw is None:
                    logger.error("[state] bozuk/null cash_balance alanı (0.0 atanıyor)")
                    kusurlar.append("cash_balance")
                    cash_val = 0.0
                else:
                    cash_val = float(initial_equity) if cash_raw is None else cash_raw
                dpnl_raw = _sonlu_float_veya_yok(p.get("daily_pnl"))
                if "daily_pnl" in p and dpnl_raw is None:
                    logger.error("[state] bozuk/null daily_pnl alanı (fail-closed NaN korunuyor)")
                    dpnl_val = float("nan")
                else:
                    dpnl_val = 0.0 if dpnl_raw is None else dpnl_raw
                raw_pos = p.get("open_positions", [])
                if not isinstance(raw_pos, list):
                    logger.error("[state] open_positions liste değil (boş kabul ediliyor)")
                    kusurlar.append("open_positions")
                    raw_pos = []
                aciklar: list[VirtualPosition] = []
                for pos in raw_pos:
                    if not isinstance(pos, dict) or _pozitif_tam_sayi(pos.get("quantity")) is None:
                        logger.error(f"[state] bozuk/sıfır quantity pozisyonu atlandı: {pos!r}")
                        kusurlar.append("atlanan pozisyon")
                        continue
                    try:
                        aciklar.append(_deserialize_position(pos))
                    except (ValueError, TypeError, KeyError) as exc:
                        logger.error(f"[state] bozuk pozisyon kaydı atlandı: {exc}")
                        kusurlar.append("atlanan pozisyon")
                lsd_raw = p.get("last_session_date")
                lsd = date(1970, 1, 1)
                if isinstance(lsd_raw, str) and lsd_raw:
                    try:
                        lsd = date.fromisoformat(lsd_raw)
                    except (ValueError, TypeError):
                        logger.error(f"[state] bozuk last_session_date atlandı: {lsd_raw!r}")
                if "day_trade_dates" in p and isinstance(p["day_trade_dates"], list):
                    dtd: list[date] = []
                    for d in p["day_trade_dates"]:
                        if isinstance(d, str):
                            try:
                                dtd.append(date.fromisoformat(d))
                            except (ValueError, TypeError):
                                logger.error(f"[state] bozuk day_trade_dates öğesi atlandı: {d!r}")
                else:
                    dtd = self._day_trades_from_ledger()
                self.portfolio = PortfolioState(
                    equity=eq_val,
                    ath_equity=ath_val,
                    cash_balance=cash_val,
                    day_trades_count=_tam_sayi(p.get("day_trades_count"), 0),
                    day_trades_window_start=dtw,
                    daily_pnl=dpnl_val,
                    consecutive_stops=_tam_sayi(p.get("consecutive_stops"), 0),
                    unsettled_cash=_sonlu_float(p.get("unsettled_cash"), 0.0),
                    # Alan yoksa (eski state) geçmiş tarih → ilk recon'da günlük sayaçlar sıfırlanır
                    last_session_date=lsd,
                    open_positions=aciklar,
                    day_trade_dates=dtd,
                    # Tur-136 (BULGU-136-O1): seans başı açık K/Z; sonlu değilse 0 (eski dosyada alan yok → 0).
                    gun_basi_acik_kz=(float(p["gun_basi_acik_kz"])
                                      if isinstance(p.get("gun_basi_acik_kz"), (int, float))
                                      and not isinstance(p.get("gun_basi_acik_kz"), bool)
                                      and math.isfinite(float(p["gun_basi_acik_kz"])) else 0.0),
                )
                rtp = raw.get("recent_trades_pnl", [])
                if not isinstance(rtp, list):
                    rtp = []
                self.recent_trades_pnl = deque((float(x) for x in rtp
                                                if isinstance(x, (int, float)) and not isinstance(x, bool)
                                                and math.isfinite(float(x))),
                                               maxlen=KILL_SWITCH_WINDOW)   # Tur-132 Y3: NaN pencereyi 50 işlem susturmasın
                self.kill_switch_active = bool(raw.get("kill_switch_active", False)) if ENABLE_KILL_SWITCH else False
                lh = raw.get("loss_history", [])
                self.loss_history = lh if isinstance(lh, list) else []
                rs = raw.get("recent_signals", [])
                self.recent_signals = rs if isinstance(rs, list) else []
                ul = raw.get("unsettled_lots", [])
                self.unsettled_lots = ul if isinstance(ul, list) else []
                raw_cds = raw.get("symbol_cooldowns", {})
                if not isinstance(raw_cds, dict):
                    raise TypeError(f"bozuk symbol_cooldowns: {type(raw_cds).__name__}")
                self.symbol_cooldowns = {
                    str(k): datetime.fromisoformat(v)
                    for k, v in raw_cds.items()
                    if isinstance(v, str)
                }
                try:   # `saved_at` yerel saatle yazılır (datetime.now()); naive astimezone yerel sayar
                    self.onceki_kayit = (datetime.fromisoformat(raw["saved_at"])
                                         .astimezone(ZoneInfo("America/New_York")).replace(tzinfo=None))
                except (KeyError, TypeError, ValueError):
                    self.onceki_kayit = None
                # Tur-89: pano her yoklamada durumu diskten okur → satır yalnız DEĞİŞİNCE yazılır
                # (eskiden system.log'un 7.857 satırı buydu; konsol akışı okunamıyordu).
                key = (round(self.portfolio.equity, 2), len(self.portfolio.open_positions))
                if _LAST_LOAD_LOG.get(str(self.path)) != key:
                    _LAST_LOAD_LOG[str(self.path)] = key
                    logger.info(f"[state] yüklendi: equity={self.portfolio.equity:.2f}, "
                                f"{len(self.portfolio.open_positions)} açık pozisyon")
            except Exception as e:
                logger.error(f"[state] bozuk durum dosyası, sıfırdan başlatılıyor: {e}")
                kusurlar = [f"dosya çözülemedi ({type(e).__name__}), portföy sıfırdan başladı"]
                # Tur-132 (BULGU-132-Y3, Gemini 5. denetim): alanlar dosyadan TEK TEK örneğe yazılıyor, sonraki bir alan
                # (ör. bozuk cooldown tarihi) patlayınca yalnız portföy sıfırlanıyordu → taze $100.000 özkaynak
                # üstünde bozuk dosyanın kill_switch_active=True'su ve $12.000'lık takas lotları yaşıyordu. Sıfırdan
                # başlamak TÜM durumu sıfırlamaktır.
                self._init_fresh(initial_equity)
                self.recent_trades_pnl = deque(maxlen=KILL_SWITCH_WINDOW)
                self.kill_switch_active = False
                self.loss_history = []
                self.recent_signals = []
                self.unsettled_lots = []
                self.symbol_cooldowns = {}
                self.onceki_kayit = None
            if kusurlar:
                self._karantinaya_al(ham, "bozuk alan: " + ", ".join(dict.fromkeys(kusurlar)))
        else:
            self._init_fresh(initial_equity)
        assert self.portfolio is not None   # load/_init_fresh her dalda set eder (mypy garantisi)
        return self.portfolio

    def _day_trades_from_ledger(self) -> list[date]:
        """Tur-90 göçü: `day_trade_dates` taşımayan eski durum için day-trade günlerini defterden
        kur (giriş ve çıkış AYNI ET günü; son 14 gün yeter — pencere 5 seanstır). Defter yoksa [] →
        `pdt_refresh` eski sayacı pencere başına koyar (davranış eskisinden sıkı değil)."""
        ledger = self.path.parent / "trades.csv"
        esik = (datetime.now() - timedelta(days=14)).date().isoformat()
        out: list[date] = []
        try:
            # Tur-134 (BULGU-134-M30): BOM'lu defterde gün-içi işlemler kaçıyordu (PDT sayacı sıfırlanıyordu).
            with ledger.open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    g, c = (r.get("entry_time") or "")[:10], (r.get("exit_time") or "")[:10]
                    if g and g == c and c >= esik:
                        try:
                            out.append(date.fromisoformat(c))
                        except ValueError:
                            continue
        except (OSError, ValueError):
            return []
        return out

    def _init_fresh(self, initial_equity: float) -> None:
        self.portfolio = PortfolioState(
            equity=initial_equity, ath_equity=initial_equity, cash_balance=initial_equity,
        )

    # -----------------------------------------------------------------
    def save(self) -> None:
        if not self.portfolio:
            return
        payload = {
            "portfolio": _serialize(self.portfolio),
            "recent_trades_pnl": list(self.recent_trades_pnl),
            "kill_switch_active": self.kill_switch_active,
            "loss_history": self.loss_history,
            "recent_signals": self.recent_signals[-50:],
            "unsettled_lots": self.unsettled_lots,
            "symbol_cooldowns": {k: v.isoformat() for k, v in self.symbol_cooldowns.items()},
            "saved_at": datetime.now().isoformat(),
        }
        # Atomik + OneDrive-kilidine dayanıklı yazma (Tur-12, nihai/atomic_io): önce .tmp'ye
        # yaz, sonra yeniden-denemeli os.replace. (a) yazma sırasında çökme/SIGKILL state.json'u
        # YARIM bırakmasın → load_or_init bozuk JSON'da SIFIRDAN başlar (açık pozisyon+equity
        # kaybı); (b) OneDrive senkron kilidi ham os.replace'i PermissionError'la düşürüp ~60sn'lik
        # canlı döngüyü çökertmesin (2026-07-11 predictions_log olayının state.json karşılığı).
        def _json_temiz(v):
            if isinstance(v, float):
                return v if math.isfinite(v) else None
            if isinstance(v, dict):
                return {k: _json_temiz(val) for k, val in v.items()}
            if isinstance(v, (list, tuple)):
                return [_json_temiz(x) for x in v]
            return v
        atomic_write_text(
            self.path,
            json.dumps(_json_temiz(payload), indent=2, default=str, allow_nan=False),
        )

    # -----------------------------------------------------------------
    # Madde 20 — rolling expectancy & kill-switch
    def record_trade_pnl(self, pnl: float) -> None:
        # Tur-132 (BULGU-132-Y3, Gemini 5. denetim): tek NaN PnL `deque(maxlen=50)` ortalamasını 50 işlem boyunca NaN
        # yapıyor, `exp < 0` hep False → 20 ardışık −$1.000 zararda bile kill-switch tetiklenmiyordu.
        try:
            pnl = float(pnl)
        except (TypeError, ValueError):
            pnl = float("nan")
        if not math.isfinite(pnl):
            logger.warning(f"[state] sonlu olmayan işlem PnL'i ({pnl}) kill-switch penceresine YAZILMADI")
            return
        if not ENABLE_KILL_SWITCH:
            self.recent_trades_pnl.append(pnl)
            return
        # Tur-136 (BULGU-136-Y1): kural TEK fonksiyonda (`kill_switch_adimi`), backtest de onu çağırır.
        once = self.kill_switch_active
        self.kill_switch_active = kill_switch_adimi(self.recent_trades_pnl, once, pnl)
        if self.kill_switch_active != once:
            exp = sum(self.recent_trades_pnl) / len(self.recent_trades_pnl)
            if self.kill_switch_active:
                logger.warning(f"[state] KILL-SWITCH AKTİF — rolling expectancy {exp:.2f} < 0")
            else:
                # Otomatik reset: rolling expectancy toparladı → kilit kalkar (AI_trade deseni)
                logger.warning(f"[state] KILL-SWITCH RESET — rolling expectancy {exp:.2f} "
                               f"≥ {KILL_SWITCH_RESET_EXPECTANCY:.2f}, yeni girişler tekrar açık")

    def cooldown_active(self, symbol: str, now: datetime) -> bool:
        ts = self.symbol_cooldowns.get(symbol)
        if not ts:
            return False
        # Madde 7 — X bar cooldown. "bar" uzunluğu HTF interval'inden tek kaynak olarak gelir
        # (önceden sabit 60 sn=1 dk varsayılıyordu; 1h stratejisinde etkisizdi).
        bar_min = INTERVAL_MINUTES.get(HTF_INTERVAL, 60)
        cooldown_sec = CONFIG.strategy.reentry_cooldown_bars * bar_min * 60
        # Tur-201 (BULGU-201-9): dilimsiz damga bu motorda ET'dir (`now_et_naive`); UTC sayılınca 4-5 saat kayıyordu.
        ts_cmp = ts.astimezone(ZoneInfo("America/New_York")).replace(tzinfo=None) if (ts.tzinfo and not now.tzinfo) else ts
        now_cmp = (now.astimezone(ZoneInfo("America/New_York")).replace(tzinfo=None)
                   if (now.tzinfo is not None and ts.tzinfo is None) else now)
        return (now_cmp - ts_cmp).total_seconds() < cooldown_sec

    def set_cooldown(self, symbol: str, now: datetime) -> None:
        self.symbol_cooldowns[symbol] = now

    # -----------------------------------------------------------------
    # Madde 53 — Wash-sale izleme
    def register_close_for_wash_sale(self, symbol: str, pnl: float, when: datetime,
                                     asset_type: str = "") -> None:
        """Kapanan işlem zararlıysa wash-sale defterine ekle; eski kayıtları buda.

        `asset_type` (Tur-58, additive): kayıp HİSSEDEN mi OPSİYONDAN mı geldi. Defterin
        anahtarı zaten DAYANAK sembolüdür (opsiyon pozisyonları da `pos.symbol` ile
        yazılır) → çapraz eşleşme fiilen ZATEN oluyordu; eksik olan, gerekçenin bunu
        SÖYLEYEBİLMESİYDİ. Eski state.json kayıtlarında alan yoktur → `.get()` ile okunur.

        Tur-134 (BULGU-134-Y34, Gemini 7. denetim): `-inf < 0` True → sonsuz zarar defterleniyor, state.json'a `-Infinity`
        yazılıp `/api/status` ve `/api/portfolio/timeline` KALICI HTTP 500'e düşüyordu. Sonlu olmayan PnL yazılmaz."""
        if not math.isfinite(float(pnl)):
            logger.error(f"[wash-sale] {symbol} sonlu olmayan PnL ({pnl}) defterlenmedi")
            return
        if pnl < 0:
            rec: dict = {
                "symbol": symbol.upper(),
                "date": when.date().isoformat(),
                "loss": round(pnl, 2),
            }
            if asset_type:
                rec["asset_type"] = asset_type
            self.loss_history.append(rec)
        # 30 günden eski kayıtları temizle
        cutoff = (when.date() - timedelta(days=CONFIG.regulation.wash_sale_days)).isoformat()
        self.loss_history = [r for r in self.loss_history if r["date"] >= cutoff]

    def wash_sale_check(self, symbol: str, when: datetime,
                        asset_type: str = "") -> tuple[bool, str]:
        """Yeni giriş wash-sale tetikler mi? (aynı DAYANAKTA son 30 günde zararlı kapanış).

        **Section 1256 muafiyeti (Tur-58, Madde 29 + Madde 53).** Nakit uzlaşılı endeks
        opsiyonları (SPX/NDX/VIX/RUT/XSP) 26 U.S.C. §1256 kapsamında yıl sonunda PİYASAYA
        GÖRE DEĞERLENİR; zarar realize edilmiş sayılır ve wash-sale kuralı bu sözleşmelere
        UYGULANMAZ. Eski kod onları da işaretliyordu = YANLIŞ vergi bilgisi. `tax_1256`
        alanı `settlement_style` içinde yıllardır vardı ama yalnız metadata olarak
        taşınıyordu — okunmayan bir ölçüm (Tur-38).

        Çapraz eşleşme (§E "Substantially Identical"): hisse zararından sonra AYNI
        dayanakta opsiyon girişi (ya da tersi) ayrı bir etiketle raporlanır. Derin ITM
        call'ın hisseye "substantially identical" sayılması IRS yorumudur; sistem BLOKE
        ETMEZ, yalnız muhasebe için işaretler."""
        sym = symbol.upper()
        from nihai.risk.options_analyzer import settlement_style
        if settlement_style(sym).get("tax_1256"):
            return False, "SECTION_1256_WASH_SALE_MUAF"
        cutoff = (when.date() - timedelta(days=CONFIG.regulation.wash_sale_days)).isoformat()
        hits = [r for r in self.loss_history if r["symbol"] == sym and r["date"] >= cutoff]
        if not hits:
            return False, "CLEAR"
        total = sum(r["loss"] for r in hits)
        etiket = "WASH_SALE"
        if asset_type:
            kinds = {str(r.get("asset_type") or "") for r in hits}
            if kinds - {asset_type, ""}:
                etiket = "WASH_SALE_CAPRAZ"      # hisse ↔ opsiyon: substantially identical adayı
        return True, f"{etiket}_{sym}_son30g_zarar_{total:+.2f}_({len(hits)}_islem)"

    # -----------------------------------------------------------------
    # Madde 23 — T+1 takas izleme (nakit hesap good-faith farkındalığı)
    def cash_timeline(self, today: date) -> dict:
        """Kayıtlı takas tarihleri ve mevcut wash-sale kuralıyla aynı izleme penceresi."""
        settlements = []
        for lot in sorted(self.unsettled_lots, key=lambda x: x["settle_date"]):
            settle_date = date.fromisoformat(str(lot["settle_date"])[:10])   # Tur-132 M12: eski saatli damga
            settlements.append({**lot, "days_left": max(0, (settle_date - today).days),
                                "matured": settle_date <= today})
        quarantine = []
        for symbol in sorted({r["symbol"] for r in self.loss_history}):
            hit, reason = self.wash_sale_check(symbol, datetime.combine(today, datetime.min.time()))
            if not hit:
                continue
            cutoff = today - timedelta(days=CONFIG.regulation.wash_sale_days)
            losses = [r for r in self.loss_history if r["symbol"] == symbol and date.fromisoformat(r["date"]) >= cutoff]
            last = max(date.fromisoformat(r["date"]) for r in losses)
            # wash_sale_check kesim gününü DAHİL eder; serbest gün +1 olmalı.
            release = last + timedelta(days=CONFIG.regulation.wash_sale_days + 1)
            quarantine.append({"symbol": symbol, "last_loss_date": last.isoformat(),
                "release_date": release.isoformat(), "days_left": (release - today).days,
                "loss": round(sum(r["loss"] for r in losses), 2), "trades": len(losses), "reason": reason})
        return {"as_of": today.isoformat(), "timezone": "America/New_York", "settlements": settlements,
                "quarantine": quarantine, "wash_sale_days": CONFIG.regulation.wash_sale_days,
                "settlement_days": CONFIG.regulation.settlement_days,
                "note": "Sanal portföyün kayıtlı çözülme tarihleri. Wash-sale izlemesi uyarıdır; otomatik giriş engeli değildir."}

    def add_unsettled_proceeds(self, amount: float, sell_date: date, side: str = "LONG") -> None:
        """Satış geliri T+settlement_days'e kadar 'takas edilmemiş' sayılır.

        Tur-89 (BULGU-89-3): yalnız LONG kapanışı bir SATIŞTIR. SHORT kapanışı geri ALIMDIR ve
        hasılat üretmez; eskiden onun tutarı da ekleniyordu ("Bloke (T+1)" nakdin 120 katı)."""
        # Tur-134 (BULGU-134-Y34): `nan <= 0` False → NaN (ve +inf) hasılat takas defterine giriyor, `unsettled_cash = nan`
        # state.json'u zehirliyordu. Sonlu olmayan tutar yazılmaz.
        if not math.isfinite(float(amount)) or amount <= 0 or side != "LONG":
            if not math.isfinite(float(amount)):
                logger.error(f"[takas] sonlu olmayan hasılat ({amount}) defterlenmedi")
            return
        settle = _takas_gunu(sell_date, CONFIG.regulation.settlement_days).isoformat()
        self.unsettled_lots.append({"settle_date": settle, "amount": round(amount, 2)})
        # Tur-128 (BULGU-128-73, Gemini 3. tur): bakiye hemen güncellenir — eskiden yalnız `settle_matured` (gün başı /
        # döngü sonu) yazıyordu; aynı gün satıştan sonraki alımlarda good-faith uyarısı "CLEAR" (kör) dönüyordu.
        if self.portfolio is not None:
            self.portfolio.unsettled_cash = round(sum(lot["amount"] for lot in self.unsettled_lots), 2)

    def settle_matured(self, today: date) -> None:
        """Takası dolmuş dilimleri düşer; portfolio.unsettled_cash'i günceller."""
        today_iso = today.isoformat()
        # Tur-132 (M12): eski kayıtlardaki saatli damga ('…T14:30:00') metin kıyasında takası 1 gün geciktiriyordu.
        self.unsettled_lots = [lot for lot in self.unsettled_lots if str(lot["settle_date"])[:10] > today_iso]
        if self.portfolio is not None:
            self.portfolio.unsettled_cash = round(sum(lot["amount"] for lot in self.unsettled_lots), 2)

    def good_faith_warning(self, needed_cash: float) -> tuple[bool, str]:
        """Madde 23 — takas edilmemiş parayla alım yapılıyorsa good-faith uyarısı (bloke etmez)."""
        if self.portfolio is None:
            return False, "CLEAR"
        committed = sum(
            p.entry_price * abs(p.quantity) * (100 if p.asset_type == "option" else 1)
            for p in self.portfolio.open_positions
            if p.side == "LONG" and math.isfinite(p.entry_price)
        )
        settled = max(0.0, self.portfolio.cash_balance - committed - self.portfolio.unsettled_cash)
        if needed_cash > settled and self.portfolio.unsettled_cash > 0:
            return True, (f"GOOD_FAITH_RISK_takasedilmemis_{self.portfolio.unsettled_cash:.0f}"
                          f"_settled_{settled:.0f}")
        return False, "CLEAR"
