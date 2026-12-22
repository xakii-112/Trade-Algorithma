"""
prediction_tracker.py — Canlı forecast'in KAPALI DÖNGÜ doğrulaması (#3).

Backtest survivorship'ten muzdarip; bu modül gerçek-zamanlı, ileriye-bakmayan kanıt
üretir: her bar'da forecast'i (yön + güven + kalibre olasılık) kaydeder, `horizon`
bar sonra gerçekleşen yönü ölçer, isabet/getiri ile etiketler. Rapor → canlı
kalibrasyon eğrisi + gerçekleşen beklenti.

DÜRÜST ÇERÇEVE: bu, offline `forecast_calibration.json`'un canlı sınamasıdır. Offline
ölçüm yön tahminini ~%50 (yazı-tura) buldu; bu döngü onu canlıda DOĞRULAR ya da ÇÜRÜTÜR.
Hiçbir emir göndermez — saf tahmin-vs-gerçekleşen muhasebesi (paper-trade eşdeğeri).

Kullanım:
    # canlı kayıt: predict servisinde PREDICT_TRACK=true (otomatik record())
    python -m nihai.execution.prediction_tracker --resolve   # vadesi gelenleri gerçekleşenle etiketle
    python -m nihai.execution.prediction_tracker --report    # canlı isabet + kalibrasyon özeti
    python -m nihai.execution.prediction_tracker --resolve --report
"""
from __future__ import annotations

import csv
import math
import os
import sys
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except Exception:
        pass

from nihai.atomic_io import DosyaKilitZamanAsimi
from nihai.atomic_io import atomic_replace as _atomic_replace
from nihai.atomic_io import dosya_kilidi as _dosya_kilidi
from nihai.atomic_io import tmp_path as _tmp_path
from nihai.config import DATA_DIR, INTERVAL_MINUTES
from nihai.signals.breadth import CONTEXT_FIELDS, COUNT_FIELDS
from nihai.signals.meta_features import FEATURE_NAMES

PRED_LOG = DATA_DIR / "predictions_log.csv"
FIELDS = [
    "logged_at", "symbol", "interval", "bar_ts", "direction", "action", "confidence",
    "prob_cal", "pwin", "pwin_side", "price", "bar_close", "horizon_bars",
    "resolved_at", "fwd_price", "hit", "fwd_ret_pct", "hit_bar", "slip_bps",
    "neural_pwin", "neural_pwin_side", "neural_pwin_std",
    "dir_bar", "conf_bar",
    "mkt_health", "har_rv_fc", "spread_bps", "hmm_mode_prob", "hmm_switch", "hmm_label",
    "poc_dist_bps", "value_area_pos", "cvd_divergence",
    "ai_action", "ai_post", "ai_veto", "ai_side",
    "meta_model_id", "meta_strategy",
    "dir_live", "conf_live",
    "atr_pct",
    "cozum_kaynagi",
]
# cozum_kaynagi (Tur-198, N4) — satırı ÇÖZEN barları hangi sağlayıcının verdiği (`FailoverProvider` çerçeveye `attrs`
#   ile iliştirir: hub / yfinance / alpaca …). Gece görevi hub kapalıyken yedeğe düşüyordu (16.12: 30/30 sembol
#   yfinance) ve tahmin IEX barıyla yazılıp yedekte konsolide barla çözülse de sonradan AYRILAMIYORDU. Eski satırlarda
#   ve kaynağını bildirmeyen sağlayıcıda boş kalır ("bilinmiyor", hub sanılmaz).
# atr_pct (Tur-84) — YAYINLANAN aralığın ÖLÇEĞİ: karar barındaki ATR14, o barın KAPANIŞININ
#   (`bar_close`, aralığın çapası — kotasyon değil, BULGU-84-4) %'si.
#   Pano "Öngörü" sütununda `fiyat ± ATR`yi yön renginde gösteriyordu; yön yazı-tura olduğu için bu
#   nokta tahmini "fiyat değişmez"den ÖLÇÜLEREK kötüydü (93.464 satır: MAE 24,47 ↔ 21,29 bps,
#   gün-kümeli t=+8,7). Yerini ölçek × kalibre z-kuantilleri olan bir ARALIK aldı
#   (`live_predict_service._apply_band`); kuantilleri gece görevi BU kolondan kurar
#   (`research/calibrate_forecast.py`). Kolon olmadan aralığın doğruluğu defterden ölçülemezdi
#   (Tur-37: öngörü ↔ gerçekleşen farkı ancak loglanırsa ölçülebilir). Eski satırlarda boş kalır —
#   ve bu bir özelliktir: kolonu taşıyan her satır zaman-tabanlı ufukla çözülür (`_forward_price`).
# dir_live / conf_live (Tur-83) — yönün CANLI KOTASYON varyantı, `dir_bar`ın AYNASI:
#   Tur-83 yayınlanan yönü bar kapanışına çevirdi (`live_predict_service._yon_kipi`). O andan
#   sonra `direction == dir_bar` olur ve eski varyant hiçbir kolonda kalmazdı → kararın A/B'si
#   AYNI SATIRLARDA sürdürülemezdi (bugünkü ölçümü mümkün kılan tam da ikisinin birlikte
#   loglanmasıydı). Kolon adı İÇERİĞİ söyler, kipi değil: `dir_bar` her zaman bar-kapanışı,
#   `dir_live` her zaman canlı-kotasyon varyantıdır. Eski satırlarda boş kalır — o satırlarda
#   `direction` zaten canlı varyanttı (varsayılan kapalıydı, .env de açmıyordu).
# ai_action / ai_post / ai_veto (Tur-38B) — İÇ AI VERDİKTİ, KARAR-DIŞI KAYIT:
#   Kaynak `execution/ai_advisor.shadow_verdict`; `_neural`/`_obs` ile BİREBİR aynı
#   sözleşme (satırda '_ai' altında taşınır, record() sonrası düşürülür, web JSON'una
#   ve pano tablosuna ASLA girmez).
#   NEDEN: Tur-38 iç AI'ı canlı karar yoluna BAĞLANABİLİR yaptı (`AI_LIVE_MODE`), ama
#   "kapı açılmalı mı?" sorusu ancak kapı KAPALIYKEN biriken kayıtla yanıtlanabilir
#   (META_GATE shadow dersi). Bu kolonlar olmadan verdikt yalnız metin loguna düşüyordu
#   ve çözülen getiriyle JOIN EDİLEMİYORDU → soru ölçülemezdi.
#     ai_action : "LONG_BIAS" | "SHORT_BIAS" | "ABSTAIN" (motorun ham verdikti).
#     ai_post   : birleşik posterior 0..1 — EŞİK TARAMASI için sürekli skor
#                 (ikili veto tek bir eşiği ölçer, posterior tüm eşikleri ölçtürür).
#     ai_side   : verdiktin ait olduğu İŞLEM tarafı (LONG/SHORT). Getiriyi işaretlemek
#                 için ŞARTTIR ve `pwin_side` META_GATE kapalıyken BOŞ kalır — tarafı
#                 oradan okumaya çalışan analiz sıfır satır bulurdu (`neural_pwin_side`
#                 kolonunun var olma gerekçesiyle birebir aynı).
#     ai_veto   : 1 = `AI_LIVE_MODE=enforce` AÇIK OLSAYDI bu sinyal susardı, 0 = geçerdi.
#                 `hit`/`fwd_ret_pct` ile join → kapı simülasyonu: vetolananlar gerçekten
#                 daha mı kötüydü? Bu sütun olmadan enforce'a geçmek KANITSIZ olurdu.
#   `AI_VERDICT_LOG=off` ölçümü kapatır. Eski satırlarda boş kalır (şema göçü kayıpsız).
# mkt_health / har_rv_fc / spread_bps / hmm_* (Tur-37) — GÖLGE ÖLÇÜM, KARAR-DIŞI:
#   Kaynak `nihai/ai/observatory.bar_shadow`; `_neural`/`_dirbar` ile BİREBİR aynı sözleşme
#   (satırda '_obs' altında taşınır, record() sonrası düşürülür, web JSON'una/panoya girmez).
#   NEDEN bu kolonlar: `microstructure`, `regime_hmm` ve `data_health` yazılmış, test edilmiş
#   ve HİÇ ÇAĞRILMAMIŞ modüllerdi. Çağrılmayan modül ÖLÇÜLMEZ, ölçülmeyen modül kanıt
#   kapısına HİÇ GELEMEZ — kapının önünde sıra bile yoktu. Bu kolonlar o sırayı kurar.
#     mkt_health    : bar veri-sağlığı skoru 0..100 (Madde 34'ün BAR tarafı; kotasyon
#                     tarafını `is_quote_healthy` zaten denetliyordu, barları HİÇBİR ŞEY
#                     denetlemiyordu). Hiçbir barı REDDETMEZ — yalnız ölçer.
#     har_rv_fc     : HAR-RV (Corsi 2009) 1-adım ileri gerçekleşen-varyans ÖNGÖRÜSÜ, `rv`
#                     ile AYNI birimde (Σr²). Projede oynaklık hep ÖLÇÜLÜYOR, hiç TAHMİN
#                     EDİLMİYORDU; öngörü ↔ gerçekleşen farkı ancak loglanırsa ölçülebilir.
#     spread_bps    : Corwin-Schultz etkin makas (bps) — ACI DERS #7'nin ("kenar ilk bardaki
#                     makas sıçramasıydı") teşhis aracı. Tahminci yansız değilse BOŞ kalır
#                     (Tur-31: ölçüm YOKLUĞU bir ölçüm gibi yazılmaz).
#     hmm_mode_prob : bir sonraki barın en olası rejiminin OLASILIĞI. `hmm_label` bu kolon
#                     olmadan ASLA yazılmaz — 0,34'lük bir tepe rejim ilan etmez.
#     hmm_switch    : rejim DEĞİŞİM olasılığı (1 − P(aynı durumda kal)). `knowledge.py`'nin
#                     kendi kataloğunda "geçiş olasılığı mevcut modülde yoktur" yazan boşluk.
#     hmm_label     : durumun okunabilir adı (`classify_regime` sözlüğüyle uyumlu) — bir
#                     YORUMDUR, ölçüm değildir; hiçbir karar ada bakmaz.
#   Eski satırlarda boş kalır (şema göçü kayıpsız).
# dir_bar / conf_bar (2026-07-30, Tur-20) — GÖLGE yön hipotezi, KARAR-DIŞI:
#   Tur-19 ölçtü ki giriş `price` (canlı quote) ile çıkış `fwd_price` (bar kapanışı) FARKLI
#   kaynaklardan geliyor ve fark sistematik olarak aleyhte (+1,85 bps, t=21,2). Ölçüm,
#   aynı tahminler BAR KAPANIŞINDA girilseydi isabetin 0,4654 → 0,4937 olacağını gösterdi.
#   O ölçüm GİRİŞ FİYATINI değiştirdi, YÖNÜ sabit tuttu. "Yönü de bar kapanışından hesapla"
#   ise AYRI ve HENÜZ SINANMAMIŞ bir hipotezdir — doğrudan sinyal yoluna konamaz (ACI DERS
#   #3/#4: sınanmamış hipotez üretime girmez).
#   Bu yüzden yön/güven her barda İKİ KEZ hesaplanır: `direction`/`confidence` yürürlükteki
#   (canlı fiyat tabanlı), `dir_bar`/`conf_bar` ise bar-kapanışı tabanlı GÖLGE. Kolonlar
#   biriktikçe "hangisi daha iyi" sorusu CANLI veriyle yanıtlanabilir; ancak o zaman
#   SIGNAL_ON_BAR_CLOSE=true ile varsayılan çevrilmelidir.
#   Tur-83: ÇEVRİLDİ (43.195 satır, aynı referansta +1,92 puan, gün-kümeli t=+12,8) — ölçüm
#   `live_predict_service._yon_kipi` docstring'inde; karşı varyant artık `dir_live`dadır.
#   Eski satırlarda boş kalır (şema göçü kayıpsız).
# bar_close / hit_bar / slip_bps (2026-07-27, F1 ölçümü) — NEDEN:
#   `price` sinyal ANINDAKİ canlı fiyattır (quote.last, sağlık kontrolünden geçerse) ve YÖN
#   de o fiyattan hesaplanır; `fwd_price` ise +horizon barın KAPANIŞIDIR. Yani `hit` iki
#   farklı fiyat kaynağını karşılaştırır ve içinde iki şey birden vardır:
#     (a) yön becerisi, (b) bar kapanışı ile sinyal anı arasındaki KOVALAMA maliyeti.
#   Ölçüldü (research/horizon_sweep.py, 50k tahmin): kayma sinyal yönünde ORTALAMA pozitif
#   (t≈3-5, 6/6 sembolde) → canlı isabet 0,4664 iken aynı tahminler bar kapanışında
#   girilseydi 0,5033 olurdu (3,9 puan). Bu bir ölçüm hatası değil GERÇEK maliyettir; ama
#   ayrıştırılmadan "tahmin gücü" hakkında hiçbir şey söylenemez.
#   `hit` DEĞİŞMEDİ (geriye uyum + gerçekçi olan o); `hit_bar` saf yön becerisini, `slip_bps`
#   aradaki farkı ölçer. Eski satırlarda bu kolonlar boş kalır (şema göçü kayıpsız).
#   ⚠️ Tur-83 (BULGU-83-2): `hit_bar` YALNIZ yön bar kapanışından hesaplandığında "saf"tır.
#   Yön canlı kotasyondan geliyorsa (Tur-83 öncesi varsayılan; kotasyon bar kapanışından
#   medyan ~39 sn SONRA okunur) `hit_bar` İLERİ-BAKIŞ taşır: yön, ölçümün başladığı fiyattan
#   sonra olmuş hareketi zaten görmüştür. Tur-60'ın "uyuşmazlıkta yön DAHA DOĞRU (%60,9)"
#   okuması bu kirlenmiş ölçüydü; AYNI referansta (canlı fiyat) o dilimde canlı-yön %26,2,
#   bar-yön %73,5 isabet eder. İki yönü kıyaslarken ikisi de AYNI referanstan ölçülmelidir.
# Canlı ÖZELLİK logu — meta modelin gelecekteki eğitim verisi (survivorship-temiz,
# leak-free: özellikler karar barında, etiket horizon sonra predictions_log'dan).
# (symbol, bar_ts) anahtarı predictions_log ile birebir join sağlar.
FEATS_LOG = DATA_DIR / "live_features_log.csv"
# cand_side (Tur-59, BULGU-59-1): satırın ADAY sinyal barı olup olmadığı ("LONG"/"SHORT"/"").
# Politika değişmeden ÖNCE bu log yalnız aday barlarını taşıyordu; artık taranan HER bar
# yazılır ve `cand_side != ""` filtresi eski davranışın satır kümesini BİREBİR verir.
# FEATURE_NAMES'in DIŞINDADIR: model girdisi değişmez, yalnız tüketici ayırt edebilir.
# CONTEXT_FIELDS (Tur-59, BULGU-59-7): piyasa GENİŞLİĞİ / göreceli güç / çapraz varlık.
# FEATURE_NAMES'in DIŞINDADIR — model girdisi ve tüm mevcut ölçümler DEĞİŞMEZ; bu kolonlar
# yalnız BİRİKİR ki ileride `research/edge_lab` onları bir AİLE olarak sınayabilsin
# (kanıtsız bileşen skora eklenmez — Tur-51).
FEAT_FIELDS = ["logged_at", "symbol", "interval", "bar_ts", *FEATURE_NAMES,
               "cand_side", *CONTEXT_FIELDS]
# action    : satır anındaki sinyal aksiyonu (LONG/SHORT/WAIT) — pwin'li WAIT = kapı-engelli aday.
# pwin_side : pwin'in ait olduğu İŞLEM tarafı (LONG/SHORT). Yön-forecast'ten ('direction')
#             bağımsızdır; kapı simülasyonu getiriyi BU tarafa göre işaretler.
# neural_*  : nöral kapasite katmanının GÖLGE p_win'i (Tur-18, nihai/execution/neural_shadow).
#             pwin ile AYNI şema + MC-dropout std'si. KARAR-DIŞI: hiçbir sinyali/kapıyı
#             etkilemez, yalnız ai/learning.py'nin `sources.neural` Brier'ini besler
#             (kalibrasyonun canlı ölçümü). Model/torch yoksa kolon boş kalır.

# Forecast intervalında kaç bar ileriye bakılır (gerçekleşen yön penceresi).
HORIZON_BARS = int(os.getenv("PREDICT_TRACK_HORIZON_BARS", "5"))

# Tur-81: resolve()'un bar ÇEKME fan-out'u kaç thread'e dağılır. 1 = eski (sıralı) davranış.
# 8: canlı defterdeki 30 anahtar için ~4 dalga; hub tek süreçtir ve kendi API hız sınırı
# (200/dk) vardır — daha geniş havuz kuyruğu hub'a taşır, kazanç getirmez.
RESOLVE_FETCH_WORKERS = max(1, int(os.getenv("RESOLVE_FETCH_WORKERS", "8")))

_WRITE_LOCK = threading.Lock()
# _atomic_replace: OneDrive/AV kilidine dayanıklı yeniden-denemeli os.replace. Tur-11'de burada
# yerel tanımlıydı; Tur-12'de nihai/atomic_io'ya taşındı (state.json/watchlist de aynı kilit
# riskindeydi — TEK doğruluk kaynağı). Ad korunuyor (mevcut çağrılar + testler değişmesin).


def _is_directional(row: dict) -> bool:
    """Yönlü tahmin mi? (NODATA/ERROR ve yönsüz satırlar kaydedilmez)."""
    return (row.get("action") not in (None, "NODATA", "ERROR")
            and row.get("direction") in ("+", "-")
            and float(row.get("price") or 0) > 0
            and bool(row.get("bar_ts")))


def _col(header: list[str], name: str) -> int:
    """`name`in başlıktaki SON konumu (csv.DictReader'da tekrar eden adda sonuncu kazanır); yoksa -1."""
    for j in range(len(header) - 1, -1, -1):
        if header[j] == name:
            return j
    return -1


def _dict_row(header: list[str], row: list[str]) -> dict:
    """csv.DictReader'ın ürettiği sözlüğün BİREBİR aynısı (kısa satır → None, fazla alan → None anahtarı)."""
    d: dict = dict(zip(header, row, strict=False))
    lf, lr = len(header), len(row)
    if lf < lr:
        d[None] = row[lf:]
    elif lf > lr:
        for key in header[lr:]:
            d[key] = None
    return d


def _existing_keys() -> set[tuple[str, str]] | None:
    """Zaten kaydedilmiş (symbol, kanonik-bar_ts) anahtarları — bar başına tek kayıt (dedup).

    Denetim Tur-11: eskiden HAM `r["bar_ts"]` string'i anahtardı. Canlı sağlayıcı failover'ı
    (hub↔yfinance) aynı barı FARKLI gösterimle (naive-UTC vs tz-aware-ET) döndürebilir →
    ham eşleşme aynı barı iki kez kaydeder (isabet/AUC istatistiklerini şişirir). `_canon_ts`
    ile aynı sözleşme (`_forward_price`/`_pos_map`, C1) burada da kullanılır — TEK anahtar.

    Tur-12: okuma HATA verirse (ör. OneDrive kilidi) None döner. Kısmi/boş anahtar kümesiyle
    dedup yapmak zaten-kayıtlı barları YENİ sanıp ÇİFT kaydeder (isabet/AUC şişer) → çağıran
    None görünce o döngüde YAZMAZ (imza uyuşmadığından sonraki döngü yeniden tohumlar)."""
    if not PRED_LOG.exists():
        return set()
    keys: set[tuple[str, str]] = set()
    try:
        with PRED_LOG.open(encoding="utf-8", newline="") as f:
            # Tur-80: satır başına sözlük kurmadan iki kolon okunur (85.576 satırda 670 → 442 ms).
            # DictReader anlambilimi korunur: boş satır atlanır, kısa satırda eksik alan None,
            # başlıkta ad yoksa (veri satırı varken) KeyError → aşağıdaki None dönüşü.
            reader = csv.reader(f)
            header = next(reader, None) or []
            si, bi = _col(header, "symbol"), _col(header, "bar_ts")
            for row in reader:
                if not row:
                    continue
                if si < 0 or bi < 0:
                    raise KeyError("symbol" if si < 0 else "bar_ts")
                n = len(row)
                keys.add((row[si] if si < n else None,   # type: ignore[arg-type]
                          _canon_ts(row[bi] if bi < n else None)))
    except Exception as e:
        print(f"[tracker] _existing_keys okunamadı ({e}); bu döngüde kayıt atlanıyor "
              "(çift-kayıt guard, Tur-12)", file=sys.stderr)
        return None
    return keys


# D1 — record() her ~20s döngüde TÜM predictions_log.csv'yi yeniden okumasın (dosya
# sınırsız büyür, _WRITE_LOCK altında). Modül-cache: bir kez diskten tohumla, yazımda
# ekle. Dosya imzası (mtime_ns, size) beklenmedik değişirse (başka süreç/işlem yazdı
# VEYA _ensure_schema yeniden yazdı) diskten yeniden tohumla → dedup davranışı BİREBİR.
_SEEN_KEYS: set[tuple[str, str]] | None = None
_SEEN_SIG: tuple[int, int] | None = None


def _file_sig() -> tuple[int, int] | None:
    """PRED_LOG imzası (mtime_ns, size) — dış değişiklik tespiti. Dosya yoksa None."""
    try:
        st = PRED_LOG.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _is_fresh(path) -> bool:
    """Dosya yok VEYA 0-bayt (boş) → 'taze' say → başlık yazılmalı. Var-ama-boş CSV'ye
    başlıksız append şemayı bozardı (C5)."""
    try:
        return path.stat().st_size == 0
    except OSError:
        return True


def _satir_sonu_garantile(path: Path) -> None:
    """Dosya satır sonuyla bitmiyorsa (çökme/kesintide yarım kalmış son satır) bir `\\n` ekle.

    Tur-200 (17Y-9): yarım kalan son satırın ARKASINA yapılan ekleme, yeni satırın ilk hücresini eski satırın son
    hücresine yapıştırıyordu → iki satır birden bozuk (yanlış sütun sayısı) okunuyordu. Yarım satır yine bozuk kalır
    ama yeni satırlar sağlam başlar. Çağıran dosya kilidini tutar; boş/olmayan dosyaya dokunulmaz."""
    try:
        boyut = path.stat().st_size
    except OSError:
        return
    if boyut <= 0:
        return
    with path.open("rb") as f:
        f.seek(boyut - 1)
        son = f.read(1)
    if son not in (b"\n", b"\r"):
        with path.open("ab") as f:
            f.write(b"\n")
            f.flush()


def _ensure_schema() -> None:
    """predictions_log başlığını güncel FIELDS'e yükselt (yeni sütun, örn. pwin, eklenince).

    Eski başlıklı dosyaya append başlık↔veri kayması yaratır (13-sütun başlık altına 14
    değer). Başlık eşleşmiyorsa dosyayı atomik yeniden yaz: eksik yeni sütunlar '' olur,
    bilinmeyen eski sütunlar düşürülür. Çağıran _WRITE_LOCK tutmalı."""
    if not PRED_LOG.exists():
        return
    with PRED_LOG.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return
    if header == FIELDS:
        return
    with PRED_LOG.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    tmp = _tmp_path(PRED_LOG)
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)  # eksik FIELDS (pwin) → '' (restval); eski fazlalık → ignore
    _atomic_replace(tmp, PRED_LOG)


def _ctx_cell(name: str, v) -> str | float | int:
    """Bağlam hücresi: ölçüm yoksa BOŞ, sayım ise TAM SAYI, oran ise yuvarlanmış float."""
    if v is None:
        return ""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(f):           # Tur-161 (11O-7): NaN kadar ±Inf de ölçüm yokluğudur
        return ""
    return int(f) if name in COUNT_FIELDS else round(f, 6)


def _num_cell(v, nd: int) -> str | float:
    """Pozitif sonlu ölçü → yuvarlanmış float; yok/bozuk/≤0 → BOŞ (ölçüm yokluğu 0 yazılmaz)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return ""
    return round(f, nd) if math.isfinite(f) and f > 0 else ""


def _write_features(new_rows: list[dict], interval: str, now: str) -> int:
    """Yeni kaydedilen tahmin satırlarının '_feats' vektörünü FEATS_LOG'a ekle.

    Yalnız record()'un YENİ yazdığı satırlarla çağrılır → dedup predictions_log'dan
    miras (bar başına tek). Başlık FEATURE_NAMES değişirse atomik yükseltilir
    (_ensure_schema ile aynı desen). Çağıran _WRITE_LOCK tutmalı. Yazılan satır sayısı."""
    cand = [r for r in new_rows if isinstance(r.get("_feats"), dict)]
    if not cand:
        return 0
    if FEATS_LOG.exists():
        with FEATS_LOG.open(encoding="utf-8", newline="") as f:
            try:
                header = next(csv.reader(f))
            except StopIteration:
                header = FEAT_FIELDS
        if header != FEAT_FIELDS:
            with FEATS_LOG.open(encoding="utf-8", newline="") as f:
                old = list(csv.DictReader(f))
            tmp = _tmp_path(FEATS_LOG)
            with tmp.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FEAT_FIELDS, extrasaction="ignore")
                w.writeheader()
                w.writerows(old)   # eksik yeni özellik → '' (restval); eski fazlalık → düşer
            _atomic_replace(tmp, FEATS_LOG)
    fresh = _is_fresh(FEATS_LOG)   # C5: yok VEYA boş → başlık yaz (başlıksız append önle)
    if not fresh:
        _satir_sonu_garantile(FEATS_LOG)   # Tur-200 (17Y-9): yarım son satıra yapışık ekleme önlenir
    with FEATS_LOG.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FEAT_FIELDS, extrasaction="ignore")
        if fresh:
            w.writeheader()
        for r in cand:
            feats = r["_feats"]
            row = {"logged_at": now, "symbol": r["symbol"], "interval": interval,
                   "bar_ts": r["bar_ts"],
                   "cand_side": str(feats.get("_cand_side") or "")}
            row.update({k: round(float(v), 6) for k, v in feats.items() if k in FEATURE_NAMES})
            # Ölçülemeyen bağlam alanı BOŞ kalır (0.0 yazmak "ölçüm yokluğunu ölçüm gibi
            # sunmak" olurdu — Tur-31/33/56). `br_n` bir SAYIMDIR, 0 gerçek bir değerdir.
            ctx = feats.get("_ctx") or {}
            row.update({k: _ctx_cell(k, ctx.get(k)) for k in CONTEXT_FIELDS})
            w.writerow(row)
    return len(cand)


def _dirbar_cells(row: dict, key: str = "_dirbar") -> tuple[str, str]:
    """Satırdaki yön varyantını hücrelere çevir: (yön, güven) — `_dirbar` → dir_bar/conf_bar,
    `_dirlive` → dir_live/conf_live (Tur-83; iki varyant AYNI sözleşmeyle yazılır).

    Beklenen biçim: {'direction': '+'|'-', 'confidence': float}. Yok/bozuk → boş hücre
    (kayıt ASLA engellenmez — gölge katman tahmin satırından daha az önemlidir;
    `_neural_cells` ile aynı sözleşme). Güven bozuksa yön yine de yazılır: yön hipotezi
    güvenden bağımsız olarak karşılaştırılabilir."""
    dv = row.get(key)
    if not isinstance(dv, dict):
        return "", ""
    d = str(dv.get("direction") or "")
    if d not in ("+", "-"):
        return "", ""
    try:
        return d, str(round(float(dv["confidence"]), 4))
    except (KeyError, TypeError, ValueError):
        return d, ""


def _neural_cells(row: dict) -> tuple[str, str, str]:
    """Satırdaki '_neural' gölge çıkarımını CSV hücrelerine çevir: (pwin, side, std).

    Beklenen biçim: {'pwin': float, 'side': 'LONG'|'SHORT', 'std': float}. Yok/bozuk/
    eksik → üç boş hücre (kayıt ASLA engellenmez — gölge katman tahmin satırından
    daha az önemlidir). Taraf 'pwin_side'dan bağımsız yazılır: gölge kaynağın kendi
    tarafı hangisiyse learning.py getiriyi ONA göre işaretlemeli."""
    nv = row.get("_neural")
    if not isinstance(nv, dict):
        return "", "", ""
    side = str(nv.get("side") or "").upper()
    if side not in ("LONG", "SHORT"):
        return "", "", ""
    try:
        p = round(float(nv["pwin"]), 4)
    except (KeyError, TypeError, ValueError):
        return "", "", ""
    try:
        std = str(round(float(nv["std"]), 4))
    except (KeyError, TypeError, ValueError):
        std = ""   # std opsiyonel — p_win'siz bırakmaz
    return str(p), side, std


def _ai_cells(row: dict) -> tuple[str, str, str, str]:
    """Satırdaki '_ai' verdiktini hücrelere çevir: (ai_action, ai_post, ai_veto, ai_side).

    `_neural_cells` ile AYNI sözleşme: yok/bozuk → üç boş hücre, kayıt ASLA engellenmez.
    ÜÇÜ BİRLİKTE yazılır: `ai_veto` tek başına okunamaz (hangi verdiktten ve hangi
    posteriordan geldiği bilinmeden bir kapı simülasyonu kurulamaz — Tur-33'ün "bir ORAN,
    paydası okunmadan okunamaz" kuralının buradaki karşılığı)."""
    av = row.get("_ai")
    if not isinstance(av, dict):
        return "", "", "", ""
    action = str(av.get("action") or "").upper()
    side = str(av.get("side") or "").upper()
    if action not in ("LONG_BIAS", "SHORT_BIAS", "ABSTAIN") or side not in ("LONG", "SHORT"):
        return "", "", "", ""
    try:
        post = round(float(av["post"]), 4)
        veto = int(av["veto"])
    except (KeyError, TypeError, ValueError):
        return "", "", "", ""
    if veto not in (0, 1):
        return "", "", "", ""
    return action, str(post), str(veto), side


_OBS_NUMERIC = (("mkt_health", "health", 1), ("har_rv_fc", "har_rv_fc", 9),
                ("spread_bps", "spread_bps", 2), ("hmm_mode_prob", "hmm_mode_prob", 4),
                ("hmm_switch", "hmm_switch_prob", 4),
                # Tur-76 (Madde 069/070/105): hacim profili ve net alıcı baskısı.
                # Üçü de SEMBOLLER ARASI kıyaslanabilir olacak şekilde seçildi —
                # ham CVD hacim ölçeğindedir ve bir kapı adayı olarak kıyaslanamaz,
                # bu yüzden deftere UYUŞMAZLIK işareti (−1/0/+1) girer, seviye değil.
                ("poc_dist_bps", "poc_dist_bps", 2),
                ("value_area_pos", "value_area_pos", 0),
                ("cvd_divergence", "cvd_divergence", 0))


def _obs_cells(row: dict) -> dict[str, str]:
    """Satırdaki '_obs' gölge ölçümünü (observatory.bar_shadow) CSV hücrelerine çevir.

    `_neural_cells`/`_dirbar_cells` ile AYNI sözleşme: yok/bozuk/eksik alan → o hücre BOŞ,
    kayıt ASLA engellenmez. Her alan BAĞIMSIZ değerlendirilir — makas ölçülemediyse rejim
    olasılığı yine yazılır (gölge katman kısmi de olsa değerlidir).

    TEK bağımlılık kuralı: `hmm_label` yalnız `hmm_mode_prob` ile BİRLİKTE yazılır
    (regime_hmm sözleşmesi: "mode_prob okunmadan mode okunamaz" — paydasız bir tepe
    rejim ilan edemez)."""
    ov = row.get("_obs")
    if not isinstance(ov, dict):
        return {}
    cells: dict[str, str] = {}
    for col, key, nd in _OBS_NUMERIC:
        try:
            v = float(ov[key])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(v):
            cells[col] = str(round(v, nd))
    label = str(ov.get("hmm_label") or "")
    if label and "hmm_mode_prob" in cells:
        cells["hmm_label"] = label
    return cells


# Tur-188 (BULGU-188-5, N19): `record` defter kilidini 10 sn'de alamazsa (gece görevi / pano `resolve` 68 MB'lık
# defteri yeniden yazarken) turun 30 sembollük satırları `DosyaKilitZamanAsimi` ile düşüyor, canlı servis bunu
# yalnız DEBUG yazıyordu (14.12'de 3 kez). Artık satırlar (sığ kopya) bellekte bekler ve sonraki çağrıda — aynı
# (sembol, bar) için İLK gözlem korunarak — yazılır; kayıp yok, sayaç `kayit_kilit_durumu()`.
_BEKLEYEN: dict[tuple[str, int], dict[tuple[str, str], dict]] = {}
_BEKLEYEN_LOCK = threading.Lock()
_BEKLEYEN_TAVAN = 5000
_KILIT_ERTELEME = 0


def kayit_kilit_durumu() -> dict[str, int]:
    """Kilit yüzünden ertelenen `record` turu sayısı ve bellekte bekleyen satır sayısı (sağlık/test için)."""
    with _BEKLEYEN_LOCK:
        return {"ertelenen_tur": _KILIT_ERTELEME, "bekleyen": sum(len(v) for v in _BEKLEYEN.values())}


def record(rows: list[dict], interval: str, horizon: int = HORIZON_BARS) -> int:
    """Yönlü tahminleri predictions_log.csv'ye ekle (bar başına tek, dedup). Eklenen sayı.

    `rows` predict servisi satırları (symbol/action/direction/confidence/prob_cal/price/bar_ts).
    Thread-safe; servis döngüsünden her bar çağrılabilir, yalnız YENİ barlar yazılır.
    Defter kilidi alınamazsa satırlar bellekte bekletilir (0 döner) ve sonraki çağrıda yazılır (Tur-188)."""
    global _KILIT_ERTELEME
    sira: dict[tuple[str, str], dict] = {}
    with _BEKLEYEN_LOCK:
        sira.update(_BEKLEYEN.pop((interval, horizon), {}))
    for r in rows:
        if _is_directional(r):
            # sığ kopya: servis `record` döndükten sonra `_feats`/`_neural`… anahtarlarını satırdan SİLER
            sira.setdefault((r["symbol"], _canon_ts(r["bar_ts"])), dict(r))
    if not sira:
        return 0
    try:
        return _record_yaz(list(sira.values()), interval, horizon)
    except (DosyaKilitZamanAsimi, OSError) as e:   # Tur-203: OSError'da da (OneDrive) satır kaybolmaz; dedup yinelemeyi önler
        with _BEKLEYEN_LOCK:
            hedef = _BEKLEYEN.setdefault((interval, horizon), {})
            for k, r in sira.items():
                hedef.setdefault(k, r)
            while len(hedef) > _BEKLEYEN_TAVAN:
                hedef.pop(next(iter(hedef)))
            _KILIT_ERTELEME += 1
            n = len(hedef)
        print(f"[tracker] predictions_log yazılamadı ({type(e).__name__}) — {n} tahmin satırı bellekte bekliyor, "
              "sonraki turda yazılacak", file=sys.stderr)
        return 0


class _DefterOkunamadi(OSError):
    """Dedup anahtarları okunamadı: yazmak çift kayıt üretebilir, satırlar bekletilir (Tur-203)."""


def _record_yaz(cand: list[dict], interval: str, horizon: int) -> int:
    with _dosya_kilidi(PRED_LOG), _WRITE_LOCK:
        _ensure_schema()  # eski başlıklı dosyayı pwin'li şemaya yükselt (append kayması önle)
        global _SEEN_KEYS, _SEEN_SIG
        # D1: dedup anahtarlarını modül-cache'ten oku; dosya imzası beklenmedik değiştiyse
        # (dış yazım / _ensure_schema yeniden-yazımı / test dosya değişimi) yeniden tohumla.
        if _SEEN_KEYS is None or _SEEN_SIG is None or _file_sig() != _SEEN_SIG:
            seeded = _existing_keys()
            if seeded is None:
                # Tur-12: okuma hatası → kısmi dedup kümesiyle YAZMA (çift-kayıt guard); imza hâlâ uyuşmadığından
                # sonraki döngü yeniden tohumlar. Tur-203 (BULGU-203-17): satırlar atılmaz, `record` bekletir.
                raise _DefterOkunamadi("predictions_log dedup anahtarları okunamadı")
            _SEEN_KEYS, _SEEN_SIG = seeded, _file_sig()
        seen = _SEEN_KEYS
        assert seen is not None  # yukarıdaki blok None bırakmaz (mypy daraltması)
        new = [r for r in cand if (r["symbol"], _canon_ts(r["bar_ts"])) not in seen]
        if not new:
            return 0
        fresh_file = _is_fresh(PRED_LOG)   # C5: yok VEYA boş → başlık yaz
        if not fresh_file:
            _satir_sonu_garantile(PRED_LOG)   # Tur-200 (17Y-9): yarım son satıra yapışık ekleme önlenir
        now = datetime.now().isoformat(timespec="seconds")
        with PRED_LOG.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if fresh_file:
                w.writeheader()
            for r in new:
                pw = r.get("pwin")
                npw, nside, nstd = _neural_cells(r)
                dbar, cbar = _dirbar_cells(r)
                dlive, clive = _dirbar_cells(r, "_dirlive")
                aiact, aipost, aiveto, aiside = _ai_cells(r)
                w.writerow({
                    "logged_at": now, "symbol": r["symbol"], "interval": interval,
                    "bar_ts": r["bar_ts"], "direction": r["direction"],
                    "action": r.get("action", ""),
                    "confidence": r.get("confidence", ""), "prob_cal": r.get("prob_cal", ""),
                    "pwin": ("" if pw is None else round(float(pw), 4)),
                    "pwin_side": (r.get("pwin_side") or ""),
                    "meta_model_id": r.get("meta_model_id") or "",
                    "meta_strategy": r.get("meta_strategy") or "",
                    "price": r["price"], "bar_close": r.get("bar_close", ""),
                    "horizon_bars": horizon,
                    "resolved_at": "", "fwd_price": "", "hit": "", "fwd_ret_pct": "",
                    "hit_bar": "", "slip_bps": "",
                    "neural_pwin": npw, "neural_pwin_side": nside, "neural_pwin_std": nstd,
                    "dir_bar": dbar, "conf_bar": cbar,
                    "dir_live": dlive, "conf_live": clive,
                    "atr_pct": _num_cell(r.get("atr_pct"), 6),
                    "ai_action": aiact, "ai_post": aipost, "ai_veto": aiveto,
                    "ai_side": aiside,
                    # Gölge ölçüm (mikroyapı/rejim-HMM/veri-sağlığı) — eksik alanlar
                    # DictWriter'ın restval'ı ile boş kalır, yazılmayan kolon yoktur.
                    **_obs_cells(r),
                })
        # D1: yeni anahtarları cache'e ekle + imzayı yenile (sonraki çağrı diski okumaz).
        for r in new:
            _SEEN_KEYS.add((r["symbol"], _canon_ts(r["bar_ts"])))
        _SEEN_SIG = _file_sig()
        try:
            _write_features(new, interval, now)
        except Exception as e:
            # özellik logu opsiyonel — tahmin kaydını asla engellemesin; ama SESSİZ kaybı
            # (build_live_dataset'in eğitim satırı) görünür kıl (Tur-12).
            print(f"[tracker] _write_features hatası ({e}); {len(new)} özellik satırı bu "
                  "döngüde yazılamadı (tahmin kaydı sağlam)", file=sys.stderr)
    return len(new)


def _canon_ts(ts) -> str:
    """bar_ts'i kanonik anahtara indir: tz-aware ise UTC'ye çevirip tz düşür, naive ise
    olduğu gibi. tz-aware KAYIT (canlı hub) vs tz-naive ÇÖZÜM (stripped df) aynı barı
    eşlesin diye — ham str eşleşmesi her satırı kalıcı 'pending' bırakıyordu (C1, ACI
    DERS #5: forward-kanıt döngüsü sessizce ölür). Ayrıştırılamazsa ham str döner (eski
    satırlarla geriye-uyumlu); aynı gösterimde idempotent → hâlihazırda eşleşenleri bozmaz."""
    s = str(ts)
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return s
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt.isoformat()


def _pos_map(df) -> dict[str, int]:
    """df.index → {kanonik-ts: konum} (D5: cache'li df başına BİR kez kurulur; satır başına
    str-index listesi + lineer arama yerine O(1) sözlük araması). Yinelenen ts'te İLK konum
    tutulur (eski idx.index() ilk-eşleşme davranışıyla birebir)."""
    m: dict[str, int] = {}
    for j, t in enumerate(df.index):
        k = _canon_ts(t)
        if k not in m:
            m[k] = j
    return m


def _forward_price(df, pos_map: dict[str, int], bar_ts: str, horizon: int,
                   interval: str | None = None) -> float | None:
    """bar_ts'ten `horizon` ARALIK SÜRESİ sonraki fiyat (henüz belirlenmediyse None).

    Look-ahead yok: yalnız bar_ts'ten sonra GERÇEKLEŞMİŞ barlara bakar. Eşleşme kanonik-UTC
    anahtarla (tz-aware/naive dayanıklı, C1); pos_map cache'li df başına bir kez kurulur (D5).

    Tur-84 (BULGU-84-1): ufuk ZAMANLA ölçülür, KONUMLA değil. Eskiden `iloc[pos + horizon]`
    okunuyordu; IEX'te işlem olmayan dakika bar ÜRETMEZ, yani "5 bar" 5 dakika değildi.
    Ölçüldü (95.576 çözülmüş satır, tarihsel IEX 1m ile yeniden kurulum, bar_close paritesi
    medyan 0 bps): satırların %18,6'sında gerçek ufuk >5 dk, %2,3'ünde >10 dk; LMT'de %88,3;
    411 satırda ufuk geceyi/hafta sonunu AŞIYORDU (en uzun 3950 dk). Konum-getirilerinin
    varyansı zaman-getirilerininkinden %39 fazla (IBM'de std 2,4×). Kural: hedef an
    t0 + horizon·aralık; o anda BAŞLAYAN bar varsa onun kapanışı (düzenli ızgarada eski
    kuralla BİREBİR), yoksa hedeften önceki son barın kapanışı — ama yalnız hedeften SONRA
    bir bar oluşmuşsa (an geçmiştir; seans sonuna 5 dk'dan az kala verilen tahmin kapanış
    fiyatıyla, ertesi seansın ilk barı gelince çözülür). "1d"/bilinmeyen aralıkta seri işlem
    günü başına düzenlidir → eski konum kuralı."""
    if isinstance(horizon, bool) or horizon <= 0:
        return None
    pos = pos_map.get(_canon_ts(bar_ts))
    if pos is None:
        return None
    dk = INTERVAL_MINUTES.get(str(interval)) if interval not in (None, "1d") else None
    try:
        if dk is None:
            tgt = pos + horizon
            if tgt >= len(df):
                return None
            v = float(df["close"].iloc[tgt])
            return v if (math.isfinite(v) and v > 0) else None
        idx = df.index
        hedef = idx[pos] + timedelta(minutes=horizon * dk)
        j = int(idx.searchsorted(hedef, side="right")) - 1
        if not (idx[j] == hedef or j + 1 < len(idx)):
            return None                       # hedef an henüz geçmedi (arkasında bar yok)
        if j <= pos:
            # Tur-128 (BULGU-128-61, Gemini 3. tur): bar ile hedef arasında HİÇ bar yok (seansın son dakikası, ufku aşan
            # IEX boşluğu) → eskiden satır KENDİ kapanışıyla (0 dk ufuk) çözülüp beraberlik/ıska yazılıyordu. Ufuk içinde
            # gerçekleşmiş fiyat yok = ölçüm yok (uydurulmaz; çözümsüz kalır).
            return None
        v = float(df["close"].iloc[j])
        return v if (math.isfinite(v) and v > 0) else None
    except Exception:
        return None


BOLUNME_ESIGI = 1.25     # en küçük yaygın bölünme 5:4; kaynaklar arası kapanış farkı bunun çok altındadır


def _bolunme_tabani(df, pos_map: dict[str, int], r: dict) -> float:
    """Bugünkü bar tabanı / kayıt anındaki taban (bölünme yoksa TAM 1,0).

    Tur-201 (BULGU-201-3): sağlayıcı gün içi barları her çekimde GÜNCEL bölünme tabanına düzeltir; satırın `price` ve
    `bar_close`u ise kayıt gününün tabanındadır. Tahminle çözüm arasında bölünme olursa (kesinti sonrası derin pencere,
    gece aşan ufuk) 8:1'de +%0,1'lik hareket −%87,5 diye yazılıyordu. Aynı barın kapanışı iki tabanda da bilindiği için
    oran ölçülür; %25'ten küçük fark kaynak farkıdır, dokunulmaz (bit-denk)."""
    try:
        eski = float(r.get("bar_close") or r.get("price") or 0.0)
        yeni = float(df["close"].iloc[pos_map[_canon_ts(r["bar_ts"])]])
    except (KeyError, IndexError, TypeError, ValueError):
        return 1.0
    if not (math.isfinite(eski) and math.isfinite(yeni) and eski > 0 and yeni > 0):
        return 1.0
    oran = yeni / eski
    return oran if oran >= BOLUNME_ESIGI * 0.99 or oran <= 1.01 / BOLUNME_ESIGI else 1.0


def _cozulebilir(bar_ts, horizon: int, interval, simdi: datetime) -> bool:
    """Hedef andan (bar + ufuk) sonra bir seans dakikası geçti mi? Geçmediyse `_forward_price` None döner ve bar
    çekmek boşunadır. Tur-106 (BULGU-106-20): gözcü `resolve`u 5 dk'da bir tetikler; seans dışında bekleyen ~120
    satırın hepsi ertesi açılışı bekler → gece/hafta sonu her turda ~30 hub isteği hiçbir şey çözmüyordu.
    Ölçülemeyen satır ("1d", bozuk damga, takvim dışı) → True (eski davranış: çek)."""
    dk = INTERVAL_MINUTES.get(str(interval)) if interval not in (None, "1d") else None
    if dk is None:
        return True
    try:
        from nihai.data.market_calendar import ilk_bar_ani

        t = datetime.fromisoformat(_canon_ts(bar_ts)).replace(tzinfo=UTC)   # kanonik bar_ts = UTC
        return simdi >= ilk_bar_ani(t + timedelta(minutes=horizon * dk))
    except Exception:
        return True


# Tur-188 (BULGU-188-6): 400 barlık pencereden taşan satır için tek seferlik derin çekim (1m'de ~13 seans;
# hub üst sınırı HUB_LOOKBACK_MAX=10.000).
DERIN_GERI_BAR = 5000


def _is_aged_out(df, bar_ts) -> bool:
    """bar_ts, çekilen pencerenin (lookback_bars) EN ESKİ barından daha ESKİ mi? Öyleyse bu
    tasarımla artık ASLA çözülemez (uzun kesinti / delist) → resolve() UNRESOLVABLE işaretler.
    Çok-YENİ (horizon dolmamış) satırları YANLIŞLIKLA işaretlememek için yalnız kesin-ESKİ
    durumu döndürür (kanonik-UTC lexical karşılaştırma = kronolojik; _canon_ts ile TEK sözleşme)."""
    try:
        return _canon_ts(bar_ts) < _canon_ts(df.index[0])
    except Exception:
        return False


def cozum_kaynagi(df, provider) -> str:
    """Tur-198 (N4): çözümün bar kaynağı — çerçevenin `attrs['kaynak']`ı (failover iliştirir), yoksa sağlayıcı tek
    kaynaklıysa onun adı; failover sarmalayıcısı etiketsiz çerçeve döndürdüyse BOŞ (tahmin edilmez)."""
    k = getattr(df, "attrs", {}).get("kaynak") if df is not None else None
    if k:
        return str(k)
    ad = str(getattr(provider, "name", "") or "")
    return "" if (not ad or "failover" in ad) else ad


def resolve(provider=None) -> dict:
    """Vadesi gelen (resolved_at boş, horizon bar geçmiş) tahminleri gerçekleşenle etiketle.
    Döner: {'checked', 'resolved', 'pending', 'unresolvable'}.

    400 barlık pencereden eski satır önce derin pencereyle denenir (Tur-188), orada da yoksa terminal `UNRESOLVABLE`
    olur (Tur-12). Kalan sınır: barı artık hiç bulunmayan (delist) sembolün son tahminleri sonuçsuz kalır; sayıları
    `unresolvable` ile raporlanır, canlı eğitim setinden bu kadar satır eksiktir."""
    if not PRED_LOG.exists():
        return {"checked": 0, "resolved": 0, "pending": 0}
    if provider is None:
        from nihai.data.data_provider import get_provider
        provider = get_provider()

    # Tur-80: bu okuma pano yoklamasında (≤20 sn TTL) defterin TAMAMINI sözlüğe çeviriyordu
    # (85.576 satır / 14,2 MB → çözülecek satır 0 iken bile 739 ms). Yalnız ÇÖZÜLMEMİŞ satır
    # sözlüğe çevrilir; sözlükler DictReader'ınkiyle birebir, `checked` hâlâ tüm satır sayısıdır.
    rows: list[dict] = []
    n_rows = 0
    with _WRITE_LOCK, PRED_LOG.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None) or []
        ri = _col(header, "resolved_at")
        for row in reader:
            if not row:
                continue
            n_rows += 1
            if 0 <= ri < len(row) and row[ri]:
                continue
            rows.append(_dict_row(header, row))

    # Sembol+interval başına bir kez bar çek (tekrar ağ çağrısını önle).
    bars_cache: dict[tuple[str, str], object] = {}
    posmap_cache: dict[tuple[str, str], dict[str, int]] = {}   # D5: df başına tek pos_map
    # Çözümleri key'le topla (satır nesnesini DEĞİL). Ağ-çözümü uzun sürer; bu sırada
    # record() yeni satır ekleyebilir VEYA ayrı resolver süreci dosyayı değiştirebilir.
    # Eski snapshot'ı geri yazmak yerine, sona dosyayı YENİDEN okuyup çözümleri eşleştir
    # ve atomik yaz → boşlukta eklenen tahminler kaybolmaz, çökmede dosya bozulmaz.
    resolutions: dict[tuple[str, str, str], dict[str, str]] = {}
    pending = 0
    unresolvable = 0

    # Tur-81 (BULGU-81-1): bu döngü bekleyen satırların HER (sembol, interval) anahtarı için
    # `provider.get_bars`i SIRAYLA çağırıyordu. ÖLÇÜLDÜ (canlı defter, 2026-09-17): 30 anahtar,
    # hub yanıtı 3 ms (önbellek isabeti) ile 6,9 sn (soğuk seed) arasında → toplam ~41 sn, ve
    # `/api/predictions/accuracy` canlı süreçte 43,5 sn sürüyordu (aynı defterin izole
    # kopyasında 13,8 sn). Tur-80 bu döngünün CSV ayrıştırmasını hızlandırmıştı (0,2 sn);
    # süreyi belirleyen o değil, AĞ FAN-OUT'uydu ve izole kıyas onu hiç görmedi.
    # Çağrılar birbirinden BAĞIMSIZ ve ağ-bekleme ağırlıklıdır (GIL'i bırakırlar) → havuz.
    # Anahtar kümesi aşağıdaki döngünün fetch'e ULAŞTIĞI satırlarla BİREBİR aynı süzgeçten
    # geçer: `horizon` ayrıştırılamayan satır bugün de fetch tetiklemiyordu (BULGU-80-1 dalı),
    # bu yüzden ÇEKİLEN ANAHTAR KÜMESİ ve dönen sözlükler değişmez — yalnız sıra değişir.
    # "Ufku dolmamış satırı atla" Tur-81'de SEANS İÇİNDE ölçülüp reddedilmişti (30 sembolün 30'unun da dolmuş
    # satırı vardı → 0 tasarruf); seans DIŞINDA bekleyenlerin hepsi ertesi açılışı bekler → Tur-106 (BULGU-106-20)
    # `_cozulebilir`: henüz çözülemeyecek satır bar çektirmez (iki döngüde aynı süzgeç → anahtar kümesi eşit).
    simdi = datetime.now(UTC)
    fetch_keys: list[tuple[str, str]] = []
    _gorulen: set[tuple[str, str]] = set()
    for r in rows:
        if r.get("resolved_at"):
            continue
        try:
            h0 = int(r.get("horizon_bars") or HORIZON_BARS)
        except (TypeError, ValueError):
            continue
        if not _cozulebilir(r["bar_ts"], h0, r["interval"], simdi):
            continue
        k = (r["symbol"], r["interval"])
        if k not in _gorulen:
            _gorulen.add(k)
            fetch_keys.append(k)

    derin_denendi: set[tuple[str, str]] = set()   # Tur-188 (BULGU-188-6): anahtar başına tek derin çekim
    derin_dusen: set[tuple[str, str]] = set()     # Tur-203 (BULGU-203-16): derin çekim HATA verdi → hüküm yok

    def _cek(key: tuple[str, str]) -> tuple[tuple[str, str], Any, dict[str, int]]:
        sym0, iv0 = key
        try:
            df0 = provider.get_bars(sym0, iv0, lookback_bars=400)
        except Exception:
            df0 = None
        pmap = (_pos_map(df0) if df0 is not None and not getattr(df0, "empty", True) else {})
        return key, df0, pmap

    if len(fetch_keys) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(RESOLVE_FETCH_WORKERS, len(fetch_keys)),
                                thread_name_prefix="pt-resolve") as _havuz:
            for key, df0, pmap in _havuz.map(_cek, fetch_keys):
                bars_cache[key] = df0
                posmap_cache[key] = pmap

    for r in rows:
        if r.get("resolved_at"):
            continue
        sym, iv = r["symbol"], r["interval"]
        try:
            horizon = int(r.get("horizon_bars") or HORIZON_BARS)
        except (TypeError, ValueError):
            # BULGU-80-1: yarım yazılmış/bozuk TEK satır `int()`/`float()` istisnasıyla TÜM
            # çözümü düşürüyordu → kanıt döngüsü o satır elle onarılana kadar dururdu.
            pending += 1
            continue
        if not _cozulebilir(r["bar_ts"], horizon, iv, simdi):
            pending += 1
            continue
        key = (sym, iv)
        if key not in bars_cache:
            try:
                bars_cache[key] = provider.get_bars(sym, iv, lookback_bars=400)
            except Exception:
                bars_cache[key] = None
            df0 = bars_cache[key]
            posmap_cache[key] = (_pos_map(df0)
                                 if df0 is not None and not getattr(df0, "empty", True)
                                 else {})
        df = bars_cache[key]
        if df is None or getattr(df, "empty", True):
            pending += 1
            continue
        fwd = _forward_price(df, posmap_cache[key], r["bar_ts"], horizon, iv)
        if fwd is None and _is_aged_out(df, r["bar_ts"]) and key not in derin_denendi:
            # Tur-188 (BULGU-188-6, N25): 400 barlık pencereden eski satır ÖNCE derin pencereyle denenir. Eskiden
            # doğrudan UNRESOLVABLE oluyordu: 3.428 satırın (%1) sonucu kesinti GÜNLERİNE yığılı biçimde kalıcı
            # kayboluyordu (24.07 tek günde 1.456) — veri sağlayıcıda o barlar duruyordu. Anahtar başına tek çağrı.
            derin_denendi.add(key)
            try:
                df_derin = provider.get_bars(sym, iv, lookback_bars=DERIN_GERI_BAR)
            except Exception:
                df_derin = None
            if df_derin is not None and not getattr(df_derin, "empty", True) and len(df_derin) > int(getattr(df, "shape", (0,))[0]):
                bars_cache[key] = df = df_derin
                posmap_cache[key] = _pos_map(df_derin)
            elif df_derin is None or getattr(df_derin, "empty", True):
                derin_dusen.add(key)
            if df_derin is not None and not getattr(df_derin, "empty", True):
                fwd = _forward_price(df, posmap_cache[key], r["bar_ts"], horizon, iv)
        if fwd is None:
            # Tur-12: bar_ts, çekilen 400-bar penceresinin EN ESKİ barından daha eskiyse artık
            # ASLA çözülemez (uzun kesinti / delist) → UNRESOLVABLE terminal durumu; aksi halde
            # SONSUZA 'pending' kalıp kanıt döngüsünü sessizce aşındırır (ACI DERS #5). Çok-YENİ
            # (horizon dolmamış) satır hâlâ pending.
            # Tur-203: derin çekim ağ/hız sınırı yüzünden boş geldiyse kalıcı UNRESOLVABLE yazılmaz (sonraki koşu dener).
            if key not in derin_dusen and _is_aged_out(df, r["bar_ts"]):
                resolutions[(sym, iv, str(r["bar_ts"]))] = {
                    "resolved_at": "UNRESOLVABLE", "fwd_price": "", "hit": "", "fwd_ret_pct": "",
                }
                unresolvable += 1
            else:
                pending += 1
            continue
        try:
            price = float(r["price"])
        except (TypeError, ValueError):
            price = 0.0            # BULGU-80-1: sayı olmayan fiyat → aşağıdaki 'çözülmedi' dalı
        if not math.isfinite(price) or price <= 0:
            pending += 1   # Tur-12: bozuk/yönsüz fiyat da 'çözülmedi' say (sessiz düşme yok)
            continue
        fwd /= _bolunme_tabani(df, posmap_cache[key], r)      # Tur-201: satırın kendi bölünme tabanına
        ret_pct = (fwd - price) / price * 100.0
        signed = ret_pct if r["direction"] == "+" else -ret_pct  # yön-ayarlı getiri
        res_upd = {
            "resolved_at": datetime.now().isoformat(timespec="seconds"),
            "fwd_price": f"{fwd:.4f}", "hit": "1" if signed > 0 else "0",
            "fwd_ret_pct": f"{signed:.4f}",
            "cozum_kaynagi": cozum_kaynagi(df, provider),
        }
        # Saf yön becerisi (aynı fiyat kaynağı: bar kapanışı → bar kapanışı) + kovalama
        # maliyeti. `bar_close` yoksa (eski satır/eksik alan) sessizce atlanır.
        try:
            bc = float(r.get("bar_close") or 0.0)
        except (TypeError, ValueError):
            bc = 0.0
        if math.isfinite(bc) and bc > 0:
            sgn = 1.0 if r["direction"] == "+" else -1.0
            res_upd["hit_bar"] = "1" if (fwd - bc) * sgn > 0 else "0"
            res_upd["slip_bps"] = f"{(price / bc - 1.0) * 1e4 * sgn:.2f}"
        resolutions[(sym, iv, str(r["bar_ts"]))] = res_upd

    resolved_count = sum(1 for v in resolutions.values()
                         if v.get("resolved_at") != "UNRESOLVABLE")
    if resolutions:
        global _ROWS_HANDOFF
        with _dosya_kilidi(PRED_LOG), _WRITE_LOCK:
            tmp = _tmp_path(PRED_LOG)
            # Sona kadar dosya değişmiş olabilir → güncel halini oku, çözümleri uygula.
            yazilan = _rewrite_resolved_fast(tmp, resolutions)
            if yazilan is None:
                with PRED_LOG.open(encoding="utf-8", newline="") as f:
                    cur = list(csv.DictReader(f))
                for r in cur:
                    if r.get("resolved_at"):
                        continue
                    upd = resolutions.get((r["symbol"], r["interval"], str(r["bar_ts"])))
                    if upd:
                        r.update(upd)
                with tmp.open("w", encoding="utf-8", newline="") as f:
                    # extrasaction="ignore": FIELDS-dışı legacy kolon ValueError ile resolve'u
                    # düşürmesin (record yolundaki _ensure_schema yeniden-yazımıyla aynı sözleşme).
                    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                    w.writeheader()
                    w.writerows(cur)
            # Pano bu çağrının hemen ardından `summary()` ister ve az önce yazılan içeriği
            # baştan ayrıştırırdı; yazılan satırlar imzayla birlikte TEK SEFERLİK devredilir.
            # İmza ara dosyadan, değiştirmeden ÖNCE alınır (yeniden adlandırma mtime/boyutu korur):
            # sonradan alınsaydı araya giren başka SÜREÇ eklemesi eski satırlarla "eşleşirdi"
            # (Codex incelemesi; bağımsız doğrulandı: devir 160 satır ↔ disk 161).
            imza = None
            if yazilan is not None:
                st = tmp.stat()
                imza = (st.st_mtime_ns, st.st_size)
            _atomic_replace(tmp, PRED_LOG)
            _ROWS_HANDOFF = (imza, yazilan) if yazilan is not None else None
        return {"checked": n_rows, "resolved": resolved_count, "pending": pending,
                "unresolvable": unresolvable}
    return {"checked": n_rows, "resolved": 0, "pending": pending,
            "unresolvable": unresolvable}


_FI = {k: i for i, k in enumerate(FIELDS)}
# resolve() → summary() tek seferlik satır devri: (yazım sonrası dosya imzası, yazılan satırlar).
_ROWS_HANDOFF: tuple[tuple[int, int] | None, list[list[str]]] | None = None


def _rewrite_resolved_fast(tmp, resolutions: dict[tuple[str, str, str], dict[str, str]]
                           ) -> list[list[str]] | None:
    """`resolve()`un yeniden yazımı — başlık FIELDS ise liste tabanlı, BAYT-DENK (Tur-80).

    DictReader→DictWriter yolu her satırı sözlüğe çevirip geri serileştiriyordu (85.576 satırda
    1330 → 942 ms). Aynı çıktı: kısa satırın eksik alanı DictReader'da None'dır ve '' yazılır;
    fazla alan DictWriter'da `extrasaction="ignore"` ile düşer; eşleşme anahtarı None/"None"
    anlambilimini korur. Yazılan satırları döndürür; başlık FIELDS değilse None → çağıran eski
    (ad-eşlemeli) yola düşer."""
    with PRED_LOG.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != FIELDS:
            return None
        n = len(FIELDS)
        si, ii, bi, ri = _FI["symbol"], _FI["interval"], _FI["bar_ts"], _FI["resolved_at"]
        cur: list[list[str]] = []
        for row in reader:
            if not row:
                continue
            lr = len(row)
            upd = None
            if not (ri < lr and row[ri]):
                upd = resolutions.get((row[si] if si < lr else None,        # type: ignore[arg-type]
                                       row[ii] if ii < lr else None,
                                       row[bi] if bi < lr else "None"))
            if lr != n:
                row = row[:n] if lr > n else row + [""] * (n - lr)
            if upd:
                for k, v in upd.items():
                    j = _FI.get(k)
                    if j is not None:
                        row[j] = v
            cur.append(row)
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(cur)
    return cur


# Kapı simülasyonu örneklem kapısı: iki tarafta da (tutulan/elenen) bundan az çözülmüş
# aday varsa sonuç 'INSUFFICIENT' etiketlenir — gürültüde desen görme tuzağına karşı.
GATE_SIM_MIN_SIDE = int(os.getenv("GATE_SIM_MIN_SIDE", "30"))


def _sonlu_sayi(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _side_return(row: dict, side: str | None = None) -> float | None:
    """Çözülmüş satırın İŞLEM TARAFINA göre işaretli getirisi (%). Taraf verilmezse
    `pwin_side` okunur (eski davranış birebir).

    fwd_ret_pct YÖN-işaretlidir (direction ±); pwin ise İŞLEM tarafının (pwin_side)
    kazanma olasılığıdır ve yönle aynı olmak zorunda değildir. Önce ham getiri geri
    çözülür, sonra tarafa göre işaretlenir. pwin_side yoksa None (eski şema satırı —
    tarafı bilinemeyeceği için kapı simülasyonuna DAHİL EDİLMEZ; yaklaşıklık uydurulmaz)."""
    side = (side or row.get("pwin_side") or "").upper()
    if side not in ("LONG", "SHORT"):
        return None
    try:
        fwd = float(row["fwd_ret_pct"])
    except (TypeError, ValueError, KeyError):
        return None
    if not math.isfinite(fwd):
        return None          # Tur-130 (BULGU-130-51): tek NaN/inf getiri ortalamaları ve JSON yanıtını zehirliyordu
    raw = fwd if row.get("direction") == "+" else -fwd
    return raw if side == "LONG" else -raw


def _seans_anahtari(r: dict, i: int) -> str:
    """Satırın seansı (Tur-113 küme anahtarı): `bar_ts` tarihi (1m barlar naive UTC — ABD seansı UTC'de gece yarısını
    geçmez), yoksa `logged_at` tarihi; ikisi de yoksa satırın kendisi (tekil küme = bağımsız varsayımı)."""
    for alan in ("bar_ts", "logged_at"):
        v = str(r.get(alan) or "").strip()
        if len(v) >= 10:
            return v[:10]
    return f"#{i}"


def _son_pwin_gunu(rows: list[dict]) -> str | None:
    """Geçerli (sonlu, [0,1]) pwin taşıyan son satırın kayıt günü (YYYY-MM-DD) — yoksa None."""
    son = ""
    for r in rows:
        pw = str(r.get("pwin") or "").strip()
        if pw in ("", "None"):
            continue
        try:
            p = float(pw)
        except ValueError:
            continue
        if math.isfinite(p) and 0.0 <= p <= 1.0:
            gun = str(r.get("logged_at") or "")[:10]
            # Tur-157 (BULGU-157-Y10, Gemini 9. nesil): yalnız geçerli ISO gün (tek "None" satırı 'N' > '2' ile kazanıyordu).
            try:
                if len(gun) == 10 and datetime.fromisoformat(gun).date().isoformat() == gun:
                    son = max(son, gun)
            except ValueError:
                pass
    return son or None


def _pwin_pairs(rows: list[dict], gunler: list[str] | None = None) -> list[tuple[float, float]]:
    """Çözülmüş+pwin'li satırlardan (p, taraf-işaretli getiri %) çiftleri (gate_sim/sweep
    /pwin-kalibrasyon TEK kaynağı). `gunler` verilirse her çiftin seans anahtarı AYNI sırayla eklenir."""
    pairs: list[tuple[float, float]] = []
    for i, r in enumerate(rows):
        pw = r.get("pwin")
        if pw is None or pw in ("", "None"):
            continue
        ret = _side_return(r)
        if ret is None:
            continue
        try:
            p = float(pw)
        except (TypeError, ValueError):
            continue
        # Tur-130 (BULGU-130-51, Gemini 3. denetim): Tur-128 sonluluk süzgecini yalnız pw_buckets döngüsüne koymuştu;
        # tek `pwin="nan"` satırı buradan geçip `_calibration_verdict`te brier = NaN üretiyor, /api/predictions/accuracy
        # JSON kodlamasında HTTP 500 ile çöküyordu (sweep tabanı da onu içerirken gate_sim dışlıyordu → tutarsız).
        if not (math.isfinite(p) and 0.0 <= p <= 1.0):
            continue
        pairs.append((p, ret))
        if gunler is not None:
            gunler.append(_seans_anahtari(r, i))
    return pairs


# Eşik taramasının sabit ızgarası (aktif eşikten bağımsız "ne olurdu" sorusu).
SWEEP_THRESHOLDS = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60)


def _threshold_sweep(pairs: list[tuple[float, float]], *, min_side: int) -> list[dict]:
    """Her aday eşik için tutulan/elenen istatistiği. İki taraf da >= min_side ise
    uplift_pp yazılır; değilse None (o eşik için canlı hüküm YOK — kenar uydurma yok).
    'Aktif eşik doğru mu, kaç olmalı?' sorusunun veri-bazlı cevabını hazırlar."""
    if not pairs:
        return []
    base_avg = sum(ret for _, ret in pairs) / len(pairs)
    out = []
    for thr in SWEEP_THRESHOLDS:
        kept = [ret for p, ret in pairs if p >= thr]
        cut = [ret for p, ret in pairs if p < thr]
        ks = _bucket_stats(kept)
        uplift = (round(ks["avg_ret_pct"] - base_avg, 4)
                  if len(kept) >= min_side and len(cut) >= min_side else None)
        out.append({"thr": thr, "kept": ks, "cut": _bucket_stats(cut),
                    "uplift_pp": uplift})
    return out


GATE_SIM_MIN_KUME = 5       # seans-kümeli t için en az küme (altında hüküm yok)
GATE_SIM_ALFA = 0.05        # iki yönlü


def _kume_fark_t(tut: list[float], tut_k: list[str], ele: list[float], ele_k: list[str]
                 ) -> tuple[float | None, int]:
    """Tutulan − elenen ortalama farkının küme-sağlam (CR1, seans kümesi) t'si ve küme sayısı.

    Tur-113 (BULGU-113-3): fark = indikatör regresyonunun eğimi; sandviç varyansı küme skorlarından
    Σ_g(Σ_i (x_i − x̄)·e_i)² / Sxx² × G/(G−1). Aynı seansın adayları aynı piyasa gününü paylaşır (canlı günlük isabet
    varyansı binomun 6,7 katı) → satırı bağımsız sayan t aşırı özgüvenlidir. Varyans 0 → t None."""
    n_t, n_e = len(tut), len(ele)
    n = n_t + n_e
    if n_t == 0 or n_e == 0:
        return None, 0
    mt, me = sum(tut) / n_t, sum(ele) / n_e
    xbar = n_t / n
    skor: dict[str, float] = {}
    for v, k in zip(tut, tut_k, strict=True):
        skor[k] = skor.get(k, 0.0) + (1.0 - xbar) * (v - mt)
    for v, k in zip(ele, ele_k, strict=True):
        skor[k] = skor.get(k, 0.0) + (0.0 - xbar) * (v - me)
    g = len(skor)
    sxx = n * xbar * (1.0 - xbar)
    if g < 2 or sxx <= 0.0:
        return None, g
    var = (g / (g - 1)) * sum(s * s for s in skor.values()) / (sxx * sxx)
    return ((mt - me) / math.sqrt(var) if var > 0.0 else None), g


def _t_esigi(g: int) -> float:
    try:
        from scipy.stats import t as t_dagilimi
        return float(t_dagilimi.ppf(1.0 - GATE_SIM_ALFA / 2.0, max(g - 1, 1)))
    except Exception:  # noqa: BLE001 — scipy yoksa normal yaklaşım
        return 1.96


def _kapi_anlamliligi(out: dict, tut: list[float], tut_k: list[str], ele: list[float], ele_k: list[str]
                      ) -> tuple[bool, str] | None:
    """`out`a `t_kume`/`n_kume`/`t_esik` yazar; (anlamlı mı, metin eki) döner. Küme < GATE_SIM_MIN_KUME → None."""
    t_ist, g = _kume_fark_t(tut, tut_k, ele, ele_k)
    out["n_kume"] = g
    if g < GATE_SIM_MIN_KUME:
        return None
    esik = _t_esigi(g)
    out["t_kume"] = None if t_ist is None else round(t_ist, 3)
    out["t_esik"] = round(esik, 3)
    fark = (sum(tut) / len(tut)) - (sum(ele) / len(ele))
    anlamli = (fark != 0.0) if t_ist is None else abs(t_ist) >= esik
    ek = ("varyans 0" if t_ist is None else f"seans-kümeli t={t_ist:+.2f}, eşik ±{esik:.2f}, {g} seans")
    return anlamli, ek


def _bucket_stats(vals: list[float]) -> dict:
    n = len(vals)
    if n == 0:
        return {"n": 0, "hit_rate": None, "avg_ret_pct": None}
    wins = sum(1 for v in vals if v > 0)
    return {"n": n, "hit_rate": round(wins / n, 4),
            "avg_ret_pct": round(sum(vals) / n, 4)}


def gate_sim(rows: list[dict], threshold: float | None = None,
             *, min_side: int = GATE_SIM_MIN_SIDE,
             pairs: list[tuple[float, float]] | None = None,
             gunler: list[str] | None = None) -> dict:
    """CANLI kapı simülasyonu — ACI DERS #3: 'AUC değil, KAPI SİMÜLASYONU karar verir'.

    Çözülmüş + pwin'li satırlarda (sinyal adayları: eşiği GEÇEN LONG/SHORT + kapı-engelli
    WAIT) eşiği uygular: tutulan (p>=thr) / elenen (p<thr) / taban (hepsi) isabet & ort.
    getiri — getiri pwin TARAFINA göre işaretli. Bu, offline train_meta kapı simülasyonunun
    CANLI karşılığıdır: META_GATE açık kalmalı mı sorusunun tek dürüst canlı cevabı.

    KENAR İDDİA ETMEZ: iki tarafta da >= min_side çözülmüş aday yoksa INSUFFICIENT der.
    threshold=None → aktif eşik (META_GATE_THRESHOLD || model eşiği || 0.5)."""
    if threshold is None:
        try:
            from nihai.config import CONFIG
            thr = float(CONFIG.strategy.meta_gate_threshold or 0.0)
            if thr <= 0.0:
                from nihai.signals.meta_gate import get_gate
                thr = float(get_gate().threshold or 0.5)
            threshold = thr
        except Exception:
            threshold = 0.5

    # `pairs` D4 paylaşımıdır (`_read_log_rows` deseninin aynısı): `report()` çiftleri
    # pwin kalibrasyonu için ZATEN kuruyordu ve buraya `rows` geçince AYNI 63k satır
    # ikinci kez taranıyordu (profilin %24'ü). Verilmezse eski davranış BİREBİR.
    if pairs is None:
        gunler = []
        pairs = _pwin_pairs(rows, gunler)      # [(p, taraf-işaretli getiri %), ...]
    if gunler is None or len(gunler) != len(pairs):
        gunler = [f"#{i}" for i in range(len(pairs))]   # seans bilinmiyor → satır kümesi (bağımsız varsayımı)
    kept = [ret for p, ret in pairs if p >= threshold]
    cut = [ret for p, ret in pairs if p < threshold]
    kept_k = [g for (p, _), g in zip(pairs, gunler, strict=True) if p >= threshold]
    cut_k = [g for (p, _), g in zip(pairs, gunler, strict=True) if p < threshold]

    base = _bucket_stats(kept + cut)
    out = {"threshold": round(float(threshold), 3), "min_side": min_side,
           "n_candidates": base["n"],
           "kept": _bucket_stats(kept), "cut": _bucket_stats(cut), "base": base,
           # Eşik taraması: "aktif eşik yerine X olsaydı?" — her eşik kendi örneklem
           # kapısından geçer; geçemeyen eşiğe uplift YAZILMAZ (None = hüküm yok).
           "sweep": _threshold_sweep(pairs, min_side=min_side)}
    if len(kept) < min_side or len(cut) < min_side:
        out["label"] = "INSUFFICIENT"
        out["text"] = (f"Yetersiz canlı aday: tutulan {len(kept)} / elenen {len(cut)} "
                       f"(kapı ≥{min_side}+{min_side}). Kapı-engelli adaylar da loglandıkça "
                       "birikir; bu eşik altında kapı hakkında canlı hüküm YOK.")
        return out
    uplift = out["kept"]["avg_ret_pct"] - base["avg_ret_pct"]
    out["uplift_pp"] = round(uplift, 4)
    # Tur-113 (BULGU-113-3): hüküm yalnız farkın İŞARETİNE bakıyordu → pwin getiriden bağımsızken (H0 permütasyonu,
    # 200 koşu) 104 "AYIRIYOR" / 95 "zarar veriyor" / 1 nötr: etiket yazı-turaydı. Artık seans-kümeli t kapısı.
    anlam = _kapi_anlamliligi(out, kept, kept_k, cut, cut_k)
    if anlam is None:
        out["label"] = "INSUFFICIENT"
        out["text"] = (f"Adaylar {out['n_kume']} seansa yayılı (kapı ≥{GATE_SIM_MIN_KUME}): seans-kümeli fark testi "
                       "kurulamaz → kapı hakkında canlı hüküm YOK.")
        return out
    anlamli, ek = anlam
    if anlamli and uplift > 0 and out["kept"]["avg_ret_pct"] > out["cut"]["avg_ret_pct"]:
        out["label"] = "GATE_HELPS"
        out["text"] = (f"Tutulanlar tabandan +{uplift:.3f}pp iyi ({ek}) → kapı canlıda AYIRIYOR "
                       "(örneklemi büyütüp doğrula; offline PIT bulgusuyla birlikte oku).")
    elif anlamli and uplift < 0:
        out["label"] = "GATE_HURTS"
        # Tur-106: eski öneri "META_GATE'i kapatmayı değerlendir" idi; bu hükmün belgelenmiş cevabı `shadow`
        # kipidir — kapıyı tamamen kapatmak (`false`) bu ölçümün kendisini (pwin kanıt döngüsünü) öldürür.
        out["text"] = (f"Tutulanlar tabandan {uplift:.3f}pp KÖTÜ ({ek}) → kapı canlıda değer "
                       "katmıyor/zarar veriyor (enforce AÇILMAMALI; META_GATE=shadow kanıt döngüsünü yaşatır).")
    else:
        out["label"] = "NEUTRAL"
        out["text"] = (f"Tutulan {uplift:+.3f}pp ↔ taban: fark gürültü düzeyinde ({ek}) → kapı canlıda ayırmıyor; "
                       "enforce için gerekçe YOK (META_GATE=shadow kanıt döngüsünü yaşatır).")
    return out


def _ai_pairs(rows: list[dict], gunler: list[str] | None = None) -> list[tuple[int, float]]:
    """Çözülmüş + AI-verdiktli satırlardan (veto 0/1, taraf-işaretli getiri %) çiftleri.

    Taraf `ai_side`ten okunur (`pwin_side` DEĞİL): META_GATE kapalıyken ikincisi boştur
    ve tarafı oradan okuyan bir analiz sıfır satır bulurdu."""
    pairs: list[tuple[int, float]] = []
    for i, r in enumerate(rows):
        v: Any = r.get("ai_veto")     # CSV alanı: serbest metin; dönüşüm try ile korunur
        if v in (None, "", "None"):
            continue
        try:
            veto = int(float(v))
        except (TypeError, ValueError):
            continue
        if veto not in (0, 1):
            continue
        ret = _side_return(r, r.get("ai_side"))
        if ret is None:
            continue
        pairs.append((veto, ret))
        if gunler is not None:
            gunler.append(_seans_anahtari(r, i))
    return pairs


def ai_gate_sim(rows: list[dict], *, min_side: int = GATE_SIM_MIN_SIDE) -> dict:
    """İÇ AI KAPI SİMÜLASYONU — "AI_LIVE_MODE=enforce açılmalı mı?" sorusunun tek dürüst
    canlı cevabı (`gate_sim`'in meta-kapı için yaptığının iç AI karşılığı, ACI DERS #3).

    `ai_veto=0` (AI'ın geçireceği) ile `ai_veto=1` (susturacağı) adayların ÇÖZÜLMÜŞ
    taraf-getirilerini ve tabanı (hepsi) karşılaştırır. Kenar İDDİA ETMEZ: iki tarafta da
    >= min_side çözülmüş aday yoksa INSUFFICIENT der.

    DİKKAT — bir uyarı bu kapıya YAPIŞIKTIR: motor bugün %100 ABSTAIN veriyor, yani
    `ai_veto=0` kovası BOŞ kalır ve kapı yapısı gereği INSUFFICIENT döner. Bu bir kusur
    değil ölçümdür: seçici olmayan bir kapı ("her şeyi ele") hiçbir bilgi taşımaz ve
    "tümünü susturmak tabandan iyiydi" cümlesi bir KENAR değil, taban sinyalin kârsız
    olduğunun ifadesidir (ACI DERS #5: darboğaz baz sinyal, model değil)."""
    gunler: list[str] = []
    pairs = _ai_pairs(rows, gunler)
    kept = [ret for veto, ret in pairs if veto == 0]
    cut = [ret for veto, ret in pairs if veto == 1]
    kept_k = [g for (veto, _), g in zip(pairs, gunler, strict=True) if veto == 0]
    cut_k = [g for (veto, _), g in zip(pairs, gunler, strict=True) if veto == 1]
    base = _bucket_stats(kept + cut)
    out = {"min_side": min_side, "n_candidates": base["n"],
           "kept": _bucket_stats(kept), "cut": _bucket_stats(cut), "base": base}
    if len(kept) < min_side or len(cut) < min_side:
        out["label"] = "INSUFFICIENT"
        out["text"] = (f"Yetersiz canlı aday: AI'ın geçireceği {len(kept)} / susturacağı "
                       f"{len(cut)} (kapı ≥{min_side}+{min_side}). Motor her adaya ABSTAIN "
                       "diyorsa 'geçen' kovası hiç dolmaz — enforce hakkında canlı hüküm YOK.")
        return out
    uplift = out["kept"]["avg_ret_pct"] - base["avg_ret_pct"]
    out["uplift_pp"] = round(uplift, 4)
    anlam = _kapi_anlamliligi(out, kept, kept_k, cut, cut_k)    # Tur-113: gate_sim ile aynı seans-kümeli kapı
    if anlam is None:
        out["label"] = "INSUFFICIENT"
        out["text"] = (f"Adaylar {out['n_kume']} seansa yayılı (kapı ≥{GATE_SIM_MIN_KUME}): seans-kümeli fark testi "
                       "kurulamaz → enforce hakkında canlı hüküm YOK.")
        return out
    anlamli, ek = anlam
    if anlamli and uplift > 0 and out["kept"]["avg_ret_pct"] > out["cut"]["avg_ret_pct"]:
        out["label"] = "AI_GATE_HELPS"
        out["text"] = (f"AI'ın geçirdikleri tabandan +{uplift:.3f}pp iyi ({ek}) → iç AI canlıda "
                       "AYIRIYOR (örneklemi büyüt; zaman VE sembol bölmesinde doğrula).")
    elif anlamli and uplift < 0:
        out["label"] = "AI_GATE_HURTS"
        out["text"] = (f"AI'ın geçirdikleri tabandan {uplift:.3f}pp KÖTÜ ({ek}) → enforce değer "
                       "katmıyor/zarar veriyor; AI_LIVE_MODE=off/advise'da kalmalı.")
    else:
        out["label"] = "NEUTRAL"
        out["text"] = (f"Geçen {uplift:+.3f}pp ↔ taban: fark gürültü düzeyinde ({ek}) → iç AI canlıda ayırmıyor; "
                       "enforce için gerekçe YOK.")
    return out


def _calibration_verdict(pairs: list[tuple[float, float]], pw_buckets: dict[str, list[int]], *,
                         min_bucket_n: int = 30, min_buckets: int = 3,
                         min_total: int = 100, konu: str = "olasilik") -> dict:
    """META `pwin` eğrisinin canlı kalibrasyon HÜKMÜ — 2026-07-26 denetimi B-4.

    `konu` (Tur-47) — HÜKMÜN NEYİ YARGILADIĞI. İki ayrı soru vardır ve karıştırılamaz:
      * `"olasilik"` : yargılanan şey bir OLASILIKTIR (pwin/prob_cal). Sıralama SORULUR ve
        ayrıca Brier ile ÖLÇEK sorulur (`brier` ↔ `brier_bilgisiz` 0.25).
      * `"skor"`     : yargılanan şey bir SKORDUR (yön güveni). Yalnız SIRALAMA sorulur;
        **Brier HESAPLANMAZ.** Bir skora Brier uygulamak, onu olasılık sanmanın ta
        kendisidir — Tur-36 §5 bunu ölçtü: `confidence` uzmanının log-kaybı **1,282**,
        taban 0,694 (**1,85 katı**). Yani "yanlış kalibre olasılık" değil, farklı bir
        büyüklük. Etiketler de bu yüzden ayrıdır (`SIRALIYOR` ≠ `TUTARLI`): bir skor
        doğru sıralarken kalibre OLMAYABİLİR ve rapor bunu iddia etmemelidir.

    Neden gerekli: kalibrasyon tablosu ham kova sayılarını basıyordu ama TERSLİĞİ
    isimlendirmiyordu. Ölçülen vaka: Brier **0.2853** (bilgisiz taban 0.25'ten KÖTÜ) ve
    kovalar ters yönlü — model 0.268 derken gerçekleşen %56.1, 0.4375 derken %44.3.
    Bu "kenar yok"un ötesinde bir **ters işaret** sinyalidir ve raporda görünmeliydi.

    Ölçüt (denetim önerisi 8): kova ORTA NOKTASI ile GERÇEKLEŞEN oran arasındaki Pearson
    korelasyonu. Negatifse model olasılıkları ters sıralıyor demektir.

    Örneklem-kapılı (ACI DERS #3 ruhu): yalnız n >= `min_bucket_n` kovalar sayılır; en az
    `min_buckets` kova ve toplam `min_total` gözlem yoksa hüküm VERİLMEZ (`YETERSIZ_ORNEK`)
    — az veriden "ters kalibre" demek yeni bir uydurma olurdu.

    ⛔ Bu hüküm bir İŞLEM ÖNERİSİ DEĞİLDİR: "ters, o hâlde tersine çevir ve kâr et"
    çıkarımı ACI DERS #3/#7 ihlalidir (aleyhte kanıttan kenar türetme). Hüküm yalnız
    ölçüm hijyenini raporlar."""
    skor = konu == "skor"
    usable = [(k, v) for k, v in sorted(pw_buckets.items()) if len(v) >= min_bucket_n]
    n_total = sum(len(v) for _, v in usable)
    out: dict = {"label": "YETERSIZ_ORNEK", "n": n_total,
                 "n_kova": len(usable), "min_kova_n": min_bucket_n, "konu": konu}

    # Brier: kova eşiğinden bağımsız, TÜM pwin'li gözlemler üstünde (bilgisiz taban 0.25).
    # SKOR kipinde HİÇ hesaplanmaz (yukarıdaki `konu` notu) — alan yokluğu bilinçlidir.
    if pairs and not skor:
        ys = [1.0 if ret > 0 else 0.0 for _, ret in pairs]
        out["brier"] = round(sum((p - y) ** 2 for (p, _), y in zip(pairs, ys, strict=True))
                             / len(pairs), 4)
        base_rate = sum(ys) / len(ys)
        # "hep taban oranını söyle" kuralının Brier'i — bilgisiz 0.25'ten daha adil bir taban
        out["brier_taban_orani"] = round(base_rate * (1.0 - base_rate), 4)
        out["brier_bilgisiz"] = 0.25

    if len(usable) < min_buckets or n_total < min_total:
        out["text"] = (f"Kalibrasyon hükmü YOK: {len(usable)} kova / {n_total} gözlem "
                       f"(kapı ≥{min_buckets} kova ve ≥{min_total} gözlem). Biriktikçe ölçülür.")
        return out

    # Kova ORTA NOKTASI — anahtarın ayrıştırılması. Tur-47: eskiden `k.split("-")[0..1]`
    # doğrudan `float()`'a veriliyordu ve NEGATİF anahtarda ("-0.3--0.2" → ['','0.3','','0.2'])
    # `float('')` ile ÇÖKÜYORDU; `/api/predictions/accuracy` 500 verirdi. Bozuk bir kova
    # hükme GİRMEZ (sıralama sorusu onun için tanımsızdır) ama tüm hükmü de DÜŞÜREMEZ.
    orta = [(k, _bucket_mid(k), v) for k, v in usable]
    usable = [(k, v) for k, m, v in orta if m is not None]
    xs = [m for _, m, _ in orta if m is not None]
    if len(usable) != len(orta):           # hükme GİREN kova/gözlem sayısı raporlanır
        out["n_kova"] = len(usable)
        out["n"] = sum(len(v) for _, v in usable)
    if len(usable) < min_buckets:
        out["text"] = (f"Kalibrasyon hükmü YOK: ayrıştırılabilir {len(usable)} kova "
                       f"(kapı ≥{min_buckets}). Bozuk kova anahtarı hükme girmez.")
        return out
    ys_b = [sum(v) / len(v) for _, v in usable]
    mx, my = sum(xs) / len(xs), sum(ys_b) / len(ys_b)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys_b, strict=True))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys_b)
    corr = sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else 0.0
    out["korelasyon"] = round(corr, 3)
    # YAYILIM kapısı: Pearson ölçek-bağımsızdır — gerçekleşen oranlar 0.48/0.50/0.49/0.50
    # gibi DÜZ olsa bile ufacık tutarlı bir eğim ρ≈+0.9 verir ve "tutarlı" görünür.
    # Kalibre bir eğrinin oranları büyüklük olarak da AYRIŞMALI. (Bu kapı, kendi testinde
    # yakalandı — bir metriğin yeşil görünürken gerçeğin düz olması ACI DERS #8'in şeklidir.)
    yayilim = max(ys_b) - min(ys_b)
    out["yayilim"] = round(yayilim, 3)

    brier = out.get("brier")
    kotu_brier = isinstance(brier, float) and brier > out.get("brier_bilgisiz", 0.25)
    brier_eki = f"; Brier {brier} > bilgisiz taban 0.25." if kotu_brier else "."
    if yayilim < 0.05 and corr > -0.3:
        out["label"] = "SIRALAMIYOR" if skor else "ZAYIF"
        out["text"] = (f"{'Skor' if skor else 'Kalibrasyon'} DÜZ: gerçekleşen oranların kovalar "
                       f"arası yayılımı yalnız {yayilim:.3f} (< 0.05) — "
                       f"{'skor' if skor else 'olasılıklar'} sonucu AYIRMIYOR (ρ={corr:+.2f} "
                       f"bu ölçekte anlamsız)" + brier_eki)
    elif corr <= -0.3:
        out["label"] = "TERS_SIRALAMA" if skor else "TERS_KALIBRASYON"
        out["text"] = (
            (f"TERS SIRALAMA: kova orta noktası ↔ gerçekleşen oran korelasyonu {corr:+.2f} "
             f"(negatif) — skor YÜKSELDİKÇE isabet DÜŞÜYOR. Skoru 'yüksek = iyi' diye "
             f"gösteren her yüzey (renk, sıralama, eşik) operatörü ölçüme AYKIRI yönlendirir."
             if skor else
             f"TERS KALİBRASYON: kova orta noktası ↔ gerçekleşen oran korelasyonu {corr:+.2f} "
             f"(negatif) — model olasılıkları TERS sıralıyor" + brier_eki)
            + " Bu bir kenar DEĞİLDİR (tersine çevirme yasak, ACI DERS #3/#7);"
            + (" skorun yönü güvenilmezdir, çaresi TERSİNE ÇEVİRMEK değil İDDİA ETMEMEKTİR."
               if skor else " modelin canlı olasılık üretimi güvenilmezdir."))
    elif corr < 0.3:
        out["label"] = "SIRALAMIYOR" if skor else "ZAYIF"
        out["text"] = (f"{'Skor' if skor else 'Kalibrasyon'} ZAYIF: korelasyon {corr:+.2f} "
                       f"(|ρ| < 0.30) — {'skor' if skor else 'olasılıklar'} gerçekleşen oranı "
                       f"sıralamıyor" + brier_eki)
    elif skor:
        # ⚠️ "SIRALIYOR" ≠ "kalibre": bir skor doğru sıralarken ölçeği tamamen bozuk olabilir
        # (olasılık gibi okunamaz). Bu ayrım etikete yazılıdır ki pano onu %'ye çevirmesin.
        out["label"] = "SIRALIYOR"
        out["text"] = (f"Skor SIRALIYOR: korelasyon {corr:+.2f} — yüksek skor daha yüksek "
                       f"isabetle gidiyor. Bu bir OLASILIK olduğu anlamına GELMEZ (ölçek "
                       f"ölçülmedi); %'ye çevrilip kalibre gibi sunulamaz.")
    else:
        out["label"] = "TUTARLI"
        out["text"] = (f"Kalibrasyon tutarlı: korelasyon {corr:+.2f}"
                       + (f" AMA Brier {brier} > bilgisiz taban 0.25 (sıralama doğru, "
                          f"ölçek bozuk)." if kotu_brier else "."))
    return out


def _read_log_rows() -> list[dict]:
    """predictions_log.csv'yi BİR KEZ ham oku (D4, Tur-10): web uçları report()+coverage()
    arasında paylaşır — istek başına 2-3 tam-CSV okuması 1'e iner. Dosya yoksa [].

    Tur-80: `resolve()` az önce yazdığı satırları devrettiyse ve dosya imzası o yazımdan beri
    DEĞİŞMEDİYSE ayrıştırma yapılmaz — yazılan dosya FIELDS başlığı + tam genişlikte satırlardır,
    DictReader'ın döndüreceği sözlük `dict(zip(FIELDS, satır))`ın ta kendisidir. Devir tek seferliktir.

    Tur-198 (R19/R10): eski ayların ÇÖZÜLMÜŞ satırları `data/arsiv/predictions_log_<ay>.csv.gz`dedir (`defter_arsivi`);
    tüm geçmiş = arşiv + canlı dosya. Arşiv yoksa dönüş eskisiyle aynıdır."""
    from nihai.defter_arsivi import arsiv_ile_birlestir
    global _ROWS_HANDOFF
    devir, _ROWS_HANDOFF = _ROWS_HANDOFF, None
    if not PRED_LOG.exists():
        return []
    if devir is not None and devir[0] is not None and devir[0] == _file_sig():
        return arsiv_ile_birlestir(PRED_LOG, [dict(zip(FIELDS, r, strict=True)) for r in devir[1]])
    with PRED_LOG.open(encoding="utf-8", newline="") as f:
        return arsiv_ile_birlestir(PRED_LOG, list(csv.DictReader(f)))


# 0.0-0.1 … 0.9-1.0 — kova anahtarları ÖNCEDEN kurulur. Eskiden her satırda iki `:.1f`
# biçimlendirme + birleştirme yapılıyordu: 63k satırda 63k biçimlendirme, oysa ayrık
# anahtar YALNIZ 10 tane. (Tur-33 "aynı ağırlığı iki kez hesaplama" dersinin string hâli.)
_BUCKET_KEYS = tuple(f"{i / 10:.1f}-{i / 10 + 0.1:.1f}" for i in range(10))


def _bucket_key(x: float) -> str:
    """`x` → "0.5-0.6" biçiminde 0.1'lik kova anahtarı (kalibrasyon tabloları TEK kaynağı).

    x=1.0 → "0.9-1.0" (hayalet '1.0-1.1' kovası olmasın). NEGATİF/bozuk girdide eski
    biçimlendirme yolu KORUNUR: `_BUCKET_KEYS[-3]` sessizce "0.7-0.8" verirdi ve dejenere
    bir satır geçerli bir kovaya karışırdı (Tur-33: dejenere girdi sessiz yanlı çıktı
    üretir). Bu dal bir hız kaybı değil bir DENKLİK koşuludur."""
    i = int(x * 10)
    if i < 0:
        lo = i / 10.0
        return f"{lo:.1f}-{lo + 0.1:.1f}"
    return _BUCKET_KEYS[i if i < 9 else 9]


_BUCKET_MIDS = {k: (i / 10 + 0.05) for i, k in enumerate(_BUCKET_KEYS)}


def _bucket_mid(key: str) -> float | None:
    """Kova anahtarı → ORTA NOKTA; TANINMAYAN anahtarda **None** (`_bucket_key`'in tersi).

    Tur-47: hüküm fonksiyonu bunu `float(k.split("-")[0])` ile yapıyordu ve NEGATİF bir
    anahtarda ("-0.3--0.2" → `['', '0.3', '', '0.2']`) `float('')` ile ÇÖKÜYORDU — bozuk
    tek bir CSV satırı `/api/predictions/accuracy` ucunu 500'e düşürebilirdi. Ayrıştırma
    bir tahmin DEĞİL bir TERS FONKSİYONDUR: anahtarı KURAN tablo onu ÇÖZER de. Bu modülün
    üretmediği bir anahtarın orta noktası YOKTUR (uydurulmaz) ve o kova hükme girmez —
    dejenere bir kova için "sıralama" sorusu zaten tanımsızdır."""
    return _BUCKET_MIDS.get(key)


def report(rows: list[dict] | None = None) -> dict:
    """Çözülmüş tahminleri özetle: canlı isabet oranı + güven-kovası kalibrasyon + beklenti
    + meta-kapı canlı simülasyonu ('meta_gate' anahtarı; pwin'li aday satırlar üzerinde).

    rows: önceden okunmuş HAM log satırları (D4 — çağıran tek okuyup coverage() ile
    paylaşabilir). None → dosyadan okur (CLI/eski davranış birebir)."""
    if rows is None:
        if not PRED_LOG.exists():
            return {"resolved": 0, "msg": "henüz kayıt yok"}
        rows = _read_log_rows()
    rows = [r for r in rows if r.get("hit") in ("0", "1")]
    # Tur-130 (BULGU-130-51): getirisi sonlu olmayan (NaN/inf/boş) çözülmüş satır özet ortalamasını NaN yapıp yanıtı
    # 500'e düşürüyordu → ölçülemeyen satır özetten çıkar.
    rows = [r for r in rows if _sonlu_sayi(r.get("fwd_ret_pct")) is not None]
    if not rows:
        return {"resolved": 0, "msg": "henüz çözülmüş tahmin yok (önce --resolve)"}

    n = len(rows)
    hits = sum(int(r["hit"]) for r in rows)
    rets = [float(r["fwd_ret_pct"]) for r in rows]
    hit_rate = hits / n
    avg_ret = sum(rets) / n
    # Tur-83: BERABERLİK (fiyat ufukta hiç kıpırdamadı) `hit`te 0 yazılır — yön ne doğru ne
    # yanlıştır, ama ıska sayılır. Yazı-tura tahmincinin beklenen `hit_rate`i bu yüzden 0,5
    # değil (1 − beraberlik)/2'dir; 0,5'e kıyaslayan hüküm yazı-turayı "ters" okumaya kayar.
    # Ölçüldü: defterde %0,90 (ONDS'ta %7,9). `hit_rate` DEĞİŞMEZ (pano + tarihçe sürekliliği);
    # 0,5 boş hipotezine kıyaslanacak sayı beraberlik HARİÇ olandır.
    ties = sum(1 for v in rets if v == 0.0)

    # Güven kovaları → canlı kalibrasyon: tahmin güveni gerçek isabeti öngörüyor mu?
    buckets: dict[str, list[int]] = {}
    for r in rows:
        try:
            c = float(r.get("confidence"))     # type: ignore[arg-type]  # None → TypeError
        except (ValueError, TypeError):
            continue
        if not math.isfinite(c):
            continue      # Tur-128 (BULGU-128-62): tek NaN güven `int(nan)` ile tüm accuracy ucunu 500'lüyordu
        buckets.setdefault(_bucket_key(c), []).append(int(r["hit"]))

    # pwin kalibrasyonu: meta model 0.6 diyorsa TARAF gerçekte ~%60 mı kazanıyor?
    # (yukarıdaki 'buckets' YÖN-forecast güvenini ölçer; bu, META modelin canlı eğrisi.)
    pw_buckets: dict[str, list[int]] = {}
    pw_gun: list[str] = []
    pw_pairs = _pwin_pairs(rows, pw_gun)
    for p, ret in pw_pairs:
        if not math.isfinite(p):
            continue      # Tur-128 (BULGU-128-62)
        pw_buckets.setdefault(_bucket_key(p), []).append(1 if ret > 0 else 0)

    # Tur-136 (BULGU-136-Y3): hüküm (`hukum`) Wilson aralığını her satırı BAĞIMSIZ sayarak kuruyordu; oysa aynı seansın
    # 30 sembolü aynı piyasa gününü paylaşır ve 1m tahminlerin 5 barlık ufukları örtüşür (Tur-113: günlük isabet varyansı
    # binomun 6,7 katı). Beraberlik HARİÇ satırlarda seans-kümeli (CR1) etkin örneklem hükmün aralığına girer.
    _x = [(int(r["hit"]), _seans_anahtari(r, i)) for i, r in enumerate(rows) if float(r["fwd_ret_pct"]) != 0.0]
    n_etkin, n_seans = _etkin_n([h for h, _ in _x], [k for _, k in _x])

    return {
        "resolved": n, "hit_rate": round(hit_rate, 4),
        "tie_share": round(ties / n, 4),
        "hit_rate_excl_ties": (round(hits / (n - ties), 4) if n > ties else None),
        "n_etkin_hukum": None if n_etkin is None else round(n_etkin, 1),
        "n_seans_hukum": n_seans,
        "avg_signed_ret_pct": round(avg_ret, 4),
        "buckets": {k: {"n": len(v), "hit_rate": round(sum(v) / len(v), 3)}
                    for k, v in sorted(buckets.items())},
        "pwin_calibration": {k: {"n": len(v), "win_rate": round(sum(v) / len(v), 3)}
                             for k, v in sorted(pw_buckets.items())},
        # B-4: kalibrasyon eğrisinin HÜKMÜ (ters/zayıf/tutarlı) — tablo tersliği
        # isimlendirmiyordu, denetimde bu yüzden gözden kaçmıştı.
        "pwin_verdict": _calibration_verdict(pw_pairs, pw_buckets),
        # Tur-47: AYNI kusur KARDEŞ tabloda 10 tur boyunca AÇIK kaldı. `buckets` (yön
        # güveni → isabet) B-4'ten beri hükümsüz basılıyordu; oysa terslik `config.py`
        # yorumunda YAZILIYDI ("canlı veride confidence şu an isabetle TERS korele").
        # Bir kod YORUMU çalışma-zamanı hükmü DEĞİLDİR: operatör panoyu okur, yorumu değil.
        # `pairs=[]` bilinçli: güven bir SKORDUR, Brier'i hesaplanmaz (bkz. `konu` notu).
        "confidence_verdict": _calibration_verdict([], buckets, konu="skor"),
        "meta_gate": gate_sim(rows, pairs=pw_pairs, gunler=pw_gun),
        # Tur-144 (BULGU-144-1): meta-kapı ve P(win) hükümleri pwin'li satırlardan kurulur; pwin 2026-09-24'te kesildi
        # (quant_trend adayında tasarım gereği yazılmaz + Tur-134 K11). Pano hükmü güncelmiş gibi basıyordu → verinin
        # SON DOLU SATIR günü taşınır (Tur-143 dersi: raporun tazeliği verinin tazeliği değildir).
        "pwin_son_satir": _son_pwin_gunu(rows),
    }


def coverage(rows: list[dict] | None = None) -> dict:
    """Doğrulama harness'inin OPERASYONEL durumu (salt-okunur): log büyüyor mu, ne kadar
    veri birikti, hangi zaman aralığını kapsıyor. 'report()' İSABETİ özetler; bu fonksiyon
    KAPSAMA'yı (kaç tahmin, çözülmüş/bekleyen, gün aralığı) verir → operatör forward-test'in
    gerçekten ilerlediğini görür.

    rows: önceden okunmuş HAM log satırları (D4 — report() ile paylaşılan tek okuma).
    None → dosyadan okur (eski davranış birebir)."""
    if rows is None:
        if not PRED_LOG.exists():
            return {"tracking_file": False, "total": 0, "resolved": 0, "pending": 0,
                    "first_logged": None, "last_logged": None, "days_span": 0.0, "symbols": 0}
        rows = _read_log_rows()
    total = len(rows)
    resolved = sum(1 for r in rows if r.get("hit") in ("0", "1"))
    unresolvable = sum(1 for r in rows if r.get("resolved_at") == "UNRESOLVABLE")  # Tur-12
    logged = [r["logged_at"] for r in rows if r.get("logged_at")]
    first = min(logged) if logged else None
    last = max(logged) if logged else None
    days = 0.0
    if first and last:
        try:
            days = round(
                (datetime.fromisoformat(last) - datetime.fromisoformat(first))
                .total_seconds() / 86400.0, 2)
        except ValueError:
            days = 0.0
    symbols = len({r["symbol"] for r in rows if r.get("symbol")})
    return {"tracking_file": True, "total": total, "resolved": resolved,
            "pending": total - resolved - unresolvable, "unresolvable": unresolvable,
            "first_logged": first, "last_logged": last,
            "days_span": days, "symbols": symbols}


# D4b (Tur-28) — özet ÖNBELLEĞİ. Web uçları her istekte 6,7 MB / 53k satırı yeniden
# ayrıştırıyordu (ölçüldü: _read_log_rows 163 ms + report 142 ms + coverage 49 ms = ~354 ms,
# ve log büyüdükçe DOĞRUSAL artıyor). Anahtar = PRED_LOG imzası (mtime_ns, size): dosya
# değişmediyse aynı satırlar aynı özeti verir, değiştiyse (record/resolve yazdı) yeniden
# hesaplanır. HAM SATIRLAR SAKLANMAZ — 53k satır 70,3 MB tutuyor (ölçüldü); saklanan yalnız
# ~3 KB'lık türetilmiş özet. Aynı imza-cache deseni: _SEEN_KEYS / _load_calibration.
_SUMMARY: tuple[tuple[int, int] | None, dict[str, Any]] | None = None


def summary(*, force: bool = False) -> dict[str, Any]:
    """{'report','coverage','verdict'} — TEK okumadan, PRED_LOG imzasıyla önbellekli.

    Dosya değişmediği sürece tekrar çağırmak bedavaya yakındır (tek `stat()`); değiştiği anda
    kendiliğinden tazelenir, yani bayat özet DÖNMEZ. `force=True` önbelleği atlar.
    Not: dönen dict PAYLAŞILANDIR — çağıran üstüne alan ekleyecekse `dict(...)` ile kopyalasın."""
    global _SUMMARY, _ROWS_HANDOFF
    sig = _file_sig()
    if not force and _SUMMARY is not None and _SUMMARY[0] == sig:
        # Özet bu imzada zaten var → bekleyen satır devri gereksizdir ve BELLEKTE TUTULMAZ
        # (Codex incelemesi: araya giren bir okuyucu önbelleği doldurunca devir tüketilmiyordu).
        _ROWS_HANDOFF = None
        return _SUMMARY[1]
    rows = _read_log_rows() if PRED_LOG.exists() else None
    rep = report(rows)
    cov = coverage(rows)
    out: dict[str, Any] = {"report": rep, "coverage": cov,
                           "verdict": verdict(rep, days_span=cov.get("days_span"))}
    _SUMMARY = (sig, out)
    return out


def _wilson_ci(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Binom oran için Wilson %95 güven aralığı (k başarı / n deneme). Normal-yaklaşımdan
    küçük/orta örneklemde daha doğru; asla [0,1] dışına taşmaz. Dönüş: (alt, üst)."""
    if n <= 0:
        return 0.0, 1.0
    phat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2 * n)) / denom
    half = (z * math.sqrt(phat * (1 - phat) / n + z2 / (4 * n * n))) / denom
    return center - half, center + half


def _etkin_n(isabet: list[int], kumeler: list[str]) -> tuple[float | None, int]:
    """Küme-sağlam (CR1) etkin örneklem: n_etkin = p(1−p) / V̂, V̂ = G/(G−1) · Σ_g (Σ_{i∈g} (y_i − p))² / n².

    Tur-136 (BULGU-136-Y3): bağımsız Bernoulli varsayımında V = p(1−p)/n ve n_etkin = n'dir; aynı seansın satırları
    birlikte isabet edip birlikte ıskaladıkça V̂ büyür, n_etkin düşer. Üstten n ile kırpılır (negatif küme içi
    korelasyon satır sayısından fazla bilgi İDDİA ETTİRMEZ). < 2 küme → (None, G): kümelenme ölçülemez."""
    n = len(isabet)
    if n < 2:
        return None, len(set(kumeler))
    p = sum(isabet) / n
    sk: dict[str, float] = {}
    for y, k in zip(isabet, kumeler, strict=True):
        sk[k] = sk.get(k, 0.0) + (y - p)
    g = len(sk)
    if g < 2:
        return None, g
    if p <= 0.0 or p >= 1.0:
        return float(n), g
    v = (g / (g - 1)) * sum(x * x for x in sk.values()) / (n * n)
    if not (v > 0.0 and math.isfinite(v)):
        return float(n), g
    return min(float(n), p * (1.0 - p) / v), g


def _hukum_cekirdek(ev: dict, min_resolved: int, min_days: float, edge_pp: float) -> dict:
    """`hukum`un gövdesi (etiket + metin); sözleşme `hukum` docstring'indedir."""
    n = ev.get("resolved", 0)
    if not n or ev.get("hit_rate") is None:
        return {"label": "NO_DATA", "edge_pp": 0.0,
                "text": "Çözülmüş tahmin yok (önce --resolve / piyasa açık olmalı)."}
    if n < min_resolved or (ev.get("days_span") or 0) < min_days:
        return {"label": "INSUFFICIENT", "edge_pp": 0.0,
                "text": (f"Yetersiz forward örneklem: {n} çözülmüş / {ev.get('days_span')} gün "
                         f"(kapı ≥{min_resolved} ve ≥{min_days}g). Biriktirmeye devam; "
                         "bu eşik altında kenar İDDİA EDİLMEZ (gürültüde desen tuzağı).")}
    # Tur-83: beraberlik `hit`te ıska yazılır → yazı-tura tahmincinin beklenen isabeti 0,5
    # değil (1 − beraberlik)/2'dir. 0,5'e kıyaslanan oran da, Wilson aralığının n'i de
    # beraberlik HARİÇtir (Tur-112'den beri pano ve gece raporu AYNI fonksiyon).
    hx = ev.get("hit_rate_excl_ties")
    if hx is None and float(ev.get("tie_share") or 0.0) >= 1.0:
        # Tur-128 (BULGU-128-62): çözümlerin TAMAMI beraberlik → beraberlik-hariç isabet tanımsız; eskiden ham isabet (0)
        # 0,5'e kıyaslanıp "INVERTED (edge 50 pp)" basılıyordu.
        return {"label": "INSUFFICIENT", "edge_pp": 0.0,
                "text": "Çözümlerin tamamı beraberlik — yön isabeti ölçülemez (kenar İDDİA EDİLMEZ)."}
    hr = float(hx if hx is not None else ev["hit_rate"])
    n_hukum = (int(round(n * (1.0 - float(ev.get("tie_share") or 0.0)))) if hx is not None
               else int(n))
    edge = abs(hr - 0.5) * 100.0
    # Tur-106: rapor başlığı beraberlik DAHİL isabeti basar; hüküm oranı ayrıca adlandırılmazsa iki sayı çelişir görünür.
    hk = " beraberlik hariç" if hx is not None else ""
    # Tur-136 (BULGU-136-Y3): rapor seans-kümeli etkin örneklemi taşıyorsa aralık ONUNLA kurulur (beraberlik-hariç oranla
    # aynı satırlardan ölçülür); taşımıyorsa (eski çağıran / tek seans) eski satır sayısı — bit-denk.
    n_et = ev.get("n_etkin_hukum")
    try:
        n_et = float(n_et) if n_et is not None else None
    except (TypeError, ValueError):
        n_et = None
    if hx is not None and n_et is not None and math.isfinite(n_et) and 0.0 < n_et < n_hukum:
        lo95, hi95 = _wilson_ci(hr * n_et, n_et)        # Wilson kesirli (etkin) n'de tanımlı
        hk += f", seans-kümeli etkin n≈{n_et:,.0f}/{n_hukum:,}"
    else:
        lo95, hi95 = _wilson_ci(int(round(hr * n_hukum)), n_hukum)
    if edge < edge_pp:
        # Tur-110 (BULGU-110-2): büyük örneklemde 1-2 puanlık sapma da GA'nın dışında kalır; rapor başlığı "%50'den sapma
        # anlamlı" basarken hüküm "İsabet ~%50" diyordu (220.326 çözümde %48,7, GA [48,5-48,9]). Etiket aynı (pratik
        # eşik altı = kenar yok), metin iki gerçeği birlikte söyler.
        if hi95 < 0.5 or lo95 > 0.5:
            yon = "ALTINDA" if hr < 0.5 else "üstünde"
            return {"label": "NO_EDGE", "edge_pp": round(edge, 1),
                    "text": (f"İsabet {hr*100:.1f}%{hk}: %50'nin istatistiksel olarak {yon} (%95 GA "
                             f"[{lo95*100:.1f},{hi95*100:.1f}]) ama sapma {edge:.1f}pp < pratik eşik {edge_pp:.1f}pp "
                             "→ forward kenar YOK (ters tarafta olmak da kenar değildir — ACI DERS #3/#7).")}
        return {"label": "NO_EDGE", "edge_pp": round(edge, 1),
                "text": f"İsabet ~%50 ({hr*100:.1f}%{hk}) → forward kenar YOK (offline OOS-AUC≈0.5 doğrulanır)."}
    if hr > 0.5:
        if lo95 <= 0.5:
            return {"label": "NO_EDGE", "edge_pp": round(edge, 1),
                    "text": (f"İsabet %{hr*100:.1f}{hk} ama %95 GA [{lo95*100:.1f},{hi95*100:.1f}] "
                             "0.5'i içeriyor → kenar istatistiksel olarak doğrulanmadı (örneklemi büyüt).")}
        return {"label": "WEAK_POSITIVE", "edge_pp": round(edge, 1),
                "text": (f"İsabet %{hr*100:.1f}{hk} ({edge:.1f}pp üstün, %95 GA alt {lo95*100:.1f}>50) → "
                         "zayıf-pozitif; örneklemi büyütüp doğrula.")}
    if hi95 >= 0.5:
        return {"label": "NO_EDGE", "edge_pp": round(edge, 1),
                "text": (f"İsabet %{hr*100:.1f}{hk} ama %95 GA [{lo95*100:.1f},{hi95*100:.1f}] "
                         "0.5'i içeriyor → ters kenar doğrulanmadı.")}
    # TUR-47: bu satır *"fade/yön-çevirme test edilebilir"* diyordu — oysa o test 2026-06-25'te
    # KOŞULDU ve CEVAP VERDİ (EDGE_FINDINGS §17-D, 5.936 tahmin, kronolojik 70/30):
    # anti-kalibrasyon GERÇEK ve STABİL ama fade OOS'ta isabeti %54,6 yaparken ortalama
    # getiriyi −0,071% (NEGATİF) bırakıyor — isabet ile beklenti KOPUK. Cevabı TAŞIMAYAN bir
    # işaretçi, bir sonraki turu kapanmış bir kuyuyu yeniden kazmaya gönderir.
    return {"label": "INVERTED", "edge_pp": round(edge, 1),
            "text": (f"İsabet %{hr*100:.1f}{hk} (%95 GA üst {hi95*100:.1f}<50) → yön ölçümü ters "
                     "tarafta. ⛔ Bu bir 'tersine çevir ve kâr et' sinyali DEĞİLDİR (ACI DERS #3/#7): "
                     "fade/yön-çevirme ZATEN ÖLÇÜLDÜ ve KAPANDI (§17-D): fade "
                     "isabeti %54,6 çıkarıyor AMA ort. getiri −0,071% — isabet beklenti "
                     "değildir. Yeniden koşacaksan yeni bir SORU ile koş "
                     "(research/calibration_fade_test).")}


def hukum(ev: dict, *, min_resolved: int, min_days: float, edge_pp: float) -> dict:
    """Örneklem-kapılı dürüst verdict. Kapı altında ASLA kenar iddia etme.

    Tur-112 (BULGU-112-3): TEK KAYNAK. Eskiden `forward_harness._verdict` (örneklem + Wilson kapılı) ile bu modülün
    `verdict`i (pano/CLI; örneklem ve GA kapısı YOK, sabit 3 puan) ayrı yazılmıştı: 100 çözümde %53 isabet panoda
    "zayıf-pozitif sinyal" basıyordu (Wilson GA [0,43-0,63]), 220.326 çözümde %48,7 ise "~%50" (gece raporu: "%50'nin
    istatistiksel olarak ALTINDA"). Gece görevi kendi eşiklerini geçirir; `verdict` aynı env değişkenlerini okur.
    Dönüş ayrıca hükmün kullandığı `hit_rate`i (beraberlik hariç varsa o) ve `tie_share`i taşır.

    label: NO_DATA | INSUFFICIENT | NO_EDGE | WEAK_POSITIVE | INVERTED.

    Nokta-tahmin kenarı (|isabet-50%| ≥ edge_pp) TEK BAŞINA yetmez: kenar binom %95
    güven aralığıyla da doğrulanmalı (honest-improvement 2026-07-09). GA 0.5'i içeriyorsa
    'zayıf-pozitif'/'ters' iddiası gürültüdür → NO_EDGE. WEAK_POSITIVE yalnız GA ALT sınırı,
    INVERTED yalnız GA ÜST sınırı 0.5'i net geçtiğinde döner (çoklu-örneklem dürüstlüğü)."""
    out = _hukum_cekirdek(ev, min_resolved, min_days, edge_pp)
    hx = ev.get("hit_rate_excl_ties")
    hr = hx if hx is not None else ev.get("hit_rate")
    out["hit_rate"] = None if hr is None else round(float(hr), 4)
    out["tie_share"] = ev.get("tie_share")
    return out


def verdict(rep: dict, *, days_span: float | None = None) -> dict:
    """report() özetinden makine-okunur DÜRÜST verdict (CLI + web). Tur-112: gece raporuyla AYNI kural (`hukum`):
    örneklem kapısı (≥FORWARD_MIN_RESOLVED çözüm, ≥FORWARD_MIN_DAYS gün) + pratik eşik (FORWARD_EDGE_PP) + Wilson %95
    GA. `days_span` verilmezse `rep`teki alan okunur; ikisi de yoksa gün kapısı geçilemez (INSUFFICIENT) — bilinmeyen
    süre kapıyı AÇMAZ. İsabeti İDDİA etmez, ÖLÇER. 0,5'e kıyaslanan isabet BERABERLİK HARİÇ olandır (Tur-83)."""
    ev = dict(rep)
    if days_span is not None:
        ev["days_span"] = days_span
    return hukum(ev, min_resolved=int(os.getenv("FORWARD_MIN_RESOLVED", "500")),
                 min_days=float(os.getenv("FORWARD_MIN_DAYS", "10")),
                 edge_pp=float(os.getenv("FORWARD_EDGE_PP", "3.0")))


def _print_report(rep: dict) -> None:
    if rep.get("resolved", 0) == 0:
        print(f"[track] {rep.get('msg', 'veri yok')}")
        return
    print("=" * 60)
    print("CANLI FORECAST DOĞRULAMA (paper, ileriye-bakmasız)")
    print("=" * 60)
    print(f"Çözülmüş tahmin   : {rep['resolved']}")
    print(f"Yön isabet oranı  : {rep['hit_rate'] * 100:.1f}%   (50% = yazı-tura)")
    print(f"Ort. yön-ayarlı getiri: {rep['avg_signed_ret_pct']:+.3f}%/tahmin")
    print("-" * 60)
    print("Güven kovası → gerçek isabet (kalibrasyon):")
    for k, v in rep["buckets"].items():
        print(f"  güven {k}: n={v['n']:4}  isabet={v['hit_rate'] * 100:5.1f}%")
    gs = rep.get("meta_gate")
    if gs:
        print("-" * 60)
        print(f"META-KAPI canlı simülasyonu (eşik {gs['threshold']}, aday n={gs['n_candidates']}):")
        if gs["label"] == "INSUFFICIENT":
            print(f"  [{gs['label']}] {gs['text']}")
        else:
            for name in ("kept", "cut", "base"):
                b = gs[name]
                tag = {"kept": "tutulan (p>=thr)", "cut": "elenen (p<thr) ",
                       "base": "taban (hepsi)  "}[name]
                print(f"  {tag}: n={b['n']:4}  isabet={b['hit_rate'] * 100:5.1f}%  "
                      f"ort={b['avg_ret_pct']:+.3f}%")
            print(f"  [{gs['label']}] {gs['text']}")
        sweep = [s for s in gs.get("sweep", []) if s["uplift_pp"] is not None]
        if sweep:
            print("  Eşik taraması (örneklem-kapılı; '+' = tutulan taban üstünde):")
            for s in sweep:
                print(f"    thr={s['thr']:.2f}: tut n={s['kept']['n']:4} "
                      f"ort={s['kept']['avg_ret_pct']:+.3f}%  uplift={s['uplift_pp']:+.3f}pp")
        pc = rep.get("pwin_calibration")
        if pc:
            print("-" * 60)
            print("META P(win) kovası → gerçek taraf-kazanma (canlı model kalibrasyonu):")
            for k, v in pc.items():
                print(f"  pwin {k}: n={v['n']:4}  kazanma={v['win_rate'] * 100:5.1f}%")
            pv = rep.get("pwin_verdict") or {}
            if pv.get("text"):
                brier = pv.get("brier")
                if brier is not None:
                    print(f"  Brier={brier} (bilgisiz taban 0.25 · taban-oranı kuralı "
                          f"{pv.get('brier_taban_orani')})")
                print(f"  → {pv.get('label')}: {pv['text']}")
    print("-" * 60)
    print(f"VERDİKT: {verdict(rep)['text']}")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Canlı forecast kapalı-döngü doğrulama")
    ap.add_argument("--resolve", action="store_true", help="vadesi gelen tahminleri etiketle")
    ap.add_argument("--report", action="store_true", help="canlı isabet/kalibrasyon özeti")
    args = ap.parse_args()
    if not (args.resolve or args.report):
        ap.print_help()
        return
    if args.resolve:
        res = resolve()
        print(f"[track] resolve: {res}")
    if args.report:
        rows = _read_log_rows() if PRED_LOG.exists() else None
        rep = report(rows)
        if rep.get("resolved"):
            rep = dict(rep, days_span=coverage(rows).get("days_span"))   # Tur-112: hükmün gün kapısı
        _print_report(rep)


if __name__ == "__main__":
    main()
