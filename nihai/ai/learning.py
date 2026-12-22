"""
learning.py — ÖĞRENME döngüsü (FAZ AI v2). KARAR-DIŞI / gölge.

Çözülen canlı tahminlerden (predictions_log.csv, OKUMA-YALNIZ) sürekli öğrenir:
  - Kalibrasyon: Brier skoru + güvenilirlik kovaları (meta p_win → gerçekleşen taraf-kazanma).
  - Prior'lar: Beta-Binomial posterior (uniform prior; %95 CI) — kanıt azken 0.5'e küçülür,
    kenar iddiasını asla şişirmez.
  - Drift: yuvarlanan isabet serisinde iki-yönlü Page-Hinkley (rejim/veri kayması uyarısı).

ŞEMA GERÇEĞİ (OP-6): predictions_log'da 'strategy' kolonu YOK; kayıtlar yön (direction)
düzeyindedir. Bu yüzden prior anahtarları "GLOBAL" / "LONG" / "SHORT"tur; decision katmanı
strateji-adı eşleşmesi bulamazsa GLOBAL'e, o da yoksa nötr prior'a düşer.

Çıktı `data/ai_learning_state.json`'a ATOMİK yazılır; hiçbir üretim eşiği/sinyali değişmez.
Rapor metinleri İZLEME dilindedir — kenar kanıtı iması taşımaz (ACI DERS #3/#4).

v3 EKLERİ (Tur-16, WP-L — geriye-uyumlu, mevcut API/davranış bozulmaz):
  - `state["sources"]`: decision v3'ün hiyerarşik birleşimi için kaynak-başına Brier
    (prior/pwin/neural) — bkz. `update_from_predictions` alt-bölümü. Alan yoksa (eski
    kayıtlı state.json) okuyanlar degrade etmelidir (bu modül zorlamaz).
  - `fit_calibrator`/`apply_calibration`: Platt/izotonik kalibrasyon, YALNIZ çağıranın
    verdiği (OOS) çiftlerde fit edilir — bu modül kendi training/OOS ayrımını YAPMAZ.
  - `update_from_predictions` dönüşüne `retrain_candidate: bool` — Page-Hinkley
    tetiklendiyse True; otomatik yeniden-eğitim TETİKLEMEZ, yalnız bayrak+rapor satırı.
  - Bu modül `research/`'e import VEREMEZ (üretim→research bağımlılığı yasak); replay
    buffer/live-log join'i `research/train_neural.py`'dedir (SPEC §3.3).

A1 EKİ (Tur-25/WP-A, 2026-08-10 — geriye-uyumlu EK, `state["strategies"]` DOKUNULMADAN
kalır): ÖLÇÜLMÜŞ PROBLEM — `update_from_predictions`'ın sayımı zaman- AĞIRLIKSIZDIR: 5000
satırlık kuyrukta HAFTALAR öncesi bir kayıt DÜNKÜ kayıtla eşit ağırlıklıdır. `docs/
AI_DENETIM_RAPORU_2026-07-26.md` §E.4 bunun CANLI ZARARA yol açtığını ölçtü: karar motoru
bayat bir SHORT üstünlüğünü (geçmiş DOWN rejiminin artefaktı) prior alıp yükselen piyasada
SHORT girip kaybetti (net −%0.50, taban-göre −1.75 puan) — "ACI DERS #1'in doğrudan ampirik
doğrulaması". `page_hinkley` drift'i tespit ediyordu ama hiçbir tüketici yoktu. Bu ek:
  - `state["strategies_decayed"]`: `strategies` ile AYNI şema + `n_ham`/`half_life_days`/
    `drift_shrink_uygulandi`; üstel-unutmalı (yarılanma ömrü `DECAY_HALF_LIFE_DAYS`, env ile
    taşınır) ETKİN (float) sayımlardan üretilir. Referans zaman kuyruktaki EN SON parse
    edilebilen damgadır ("bugün" DEĞİL) → aynı log HER ZAMAN aynı posterior'u verir
    (determinizm). Drift tetiklendiyse etkin sayımlar `DRIFT_SHRINK`'e bölünür (posterior
    HER ZAMAN 0.5'e doğru genişler/güven düşer — asla tersi).
  - `state["n_unparsed"]`: zaman damgası (bar_ts→logged_at→resolved_at hiçbiri) ayrıştırıla-
    mayan satır sayısı — bu satırlar ağırlıklı istatistiğe girmez, sessizce yutulur.
  - `beta_posterior` artık REEL (float) `wins`/`losses` kabul eder (mevcut int çağrılar
    bit-denk kalır) — Beta dağılımı α,β için reel değer matematiksel olarak geçerlidir.
  - Tüketici: `decision._prior_from_state`, YALNIZ `AI_PRIOR_DECAY` env'i açıkken okur;
    kapalıyken (varsayılan) davranış BİT-DENKTİR.
"""
from __future__ import annotations

import csv
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from loguru import logger

from nihai.atomic_io import atomic_write_text, tail_lines
from nihai.config import DATA_DIR

# Modül-düzeyi yollar: testler monkeypatch'ler (reasoner/memory deseni).
LEARNING_STATE = DATA_DIR / "ai_learning_state.json"
PRED_LOG = DATA_DIR / "predictions_log.csv"          # OKUMA-YALNIZ

# Drift tespiti: ham 0/1 isabetleri bu pencerede yuvarlanan-ortalamaya çevirip PH uygula
# (ham ikili seride ±0.5'lik tek sapma lam eşiğini anlamsız kılar; ortalama seri gerekir).
ROLL_WINDOW = 50

# --- A1 (Tur-25/WP-A): zaman-ağırlıklı (üstel unutmalı) posterior sabitleri ----------------
# Yarılanma ömrü (gün): bir kaydın ağırlığı bu kadar gün sonra YARIYA iner. ~1 işlem ayı;
# rejim kalıcılığının (ACI DERS #1/#7'deki "rejim artefaktı" gözlemleri) tipik mertebesi
# budur. Sabit KEYFİDİR — bu yüzden AI_PRIOR_HALF_LIFE_DAYS env'iyle ÇAĞRI-ANINDA (import-
# anında DEĞİL; bkz. `_resolve_half_life_days`, decision.py `_resolve_utility_lambda`
# deseniyle aynı) geçersiz kılınabilir: testler/araştırma canlı koda dokunmadan farklı
# ömürleri dener.
AI_PRIOR_HALF_LIFE_DAYS_ENV = "AI_PRIOR_HALF_LIFE_DAYS"
DECAY_HALF_LIFE_DAYS: float = 30.0

# Page-Hinkley drift tetiklendiğinde ağırlıklı win/loss sayımları bu değere BÖLÜNÜR.
# İLKE: drift = geçmişin daha az bilgilendirici olduğu anlamına gelir; tepki HER ZAMAN
# DAHA AZ güven olmalı (posterior 0.5'e doğru genişler, CI açılır) — asla daha fazla
# güven/daha dar CI değil.
DRIFT_SHRINK: float = 2.0

# --- Tur-35: KAYNAK FÜZYONU (Tur-32 açık kalem #4 — iki tur ertelendi) --------------------
# Sistemin iki bağımsız olasılık kaynağı var (`pwin` meta-model, `neural` gölge ağı) ve
# `decision.py` onları Brier'den türeyen SABİT ağırlıklarla harmanlıyor. Sabit ağırlık iki
# şeyi birden varsayar: (1) kaynakların göreli kalitesi ZAMANLA değişmez, (2) kalite
# ölçümü tüm geçmişe eşit bakabilir. İkisi de rejimli bir piyasada şüphelidir.
# `online.hedge_combine` bunu VERİYE sorar: ağırlıklar her adımda o adıma KADARKİ kayıptan
# gelir (prequential — sızıntı yok) ve fixed-share rejim değişiminde ölü uzmanı diriltir.
# Ölçüm KARAR-DIŞIDIR: hiçbir ağırlık üretime bağlanmaz, yalnız rapora yazılır.
FUSION_ETA: float = 1.0
FUSION_SHARE: float = 0.02      # rejim değişiminde ağırlığın %2'si her adımda geri dağıtılır
FUSION_MIN_N: int = 200         # altında dürüstçe "YETERSİZ" (uydurma verdikt yok)
FUSION_T_THRESHOLD: float = -1.645   # Tur-24/27/28 ile AYNI eşik (tek-yönlü %5)


def _resolve_half_life_days() -> float:
    """AI_PRIOR_HALF_LIFE_DAYS env'ini ÇAĞRI ANINDA oku (decision.py `_resolve_utility_lambda`
    deseniyle aynı felsefe: import-anında DEĞİL — testler monkeypatch.setenv ile güvenle
    değiştirebilir). Boş/bozuk/NaN/≤0 → varsayılan DECAY_HALF_LIFE_DAYS (savunmacı; asla
    çökme/istisna)."""
    raw = os.environ.get(AI_PRIOR_HALF_LIFE_DAYS_ENV)
    if raw is None or not raw.strip():
        return DECAY_HALF_LIFE_DAYS
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return DECAY_HALF_LIFE_DAYS
    return v if (math.isfinite(v) and v > 0) else DECAY_HALF_LIFE_DAYS   # NaN/Inf + pozitiflik guard'ı


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """log(p/(1−p)), p [eps, 1−eps]'ye kırpılarak (0/1 uçlarında sonsuz log-odds olmaz)."""
    q = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(q / (1.0 - q))


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _f(x: object) -> float | None:
    """CSV alanı → float; boş/bozuk/bool/NaN/±inf → None (reasoner deseni).

    Tur-128 (BULGU-128-45): `v == v` yalnız NaN'ı eliyordu; ±inf "sonlu" geçip `brier_score`'u inf yapıyor,
    `reliability_bins`/ECE'yi `int(inf)` OverflowError ile çökertiyordu."""
    if isinstance(x, bool):
        return None
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return v if math.isfinite(v) else None


def _norm_dir(s: str) -> str:
    """Yön alanını kanonikleştir: canlı logda direction '+'/'-' yazılır (pwin_side ise
    LONG/SHORT). Karşılaştırma/gruplama ÖNCE bu kanonik forma çevrilir; bilinmeyen → ''."""
    u = s.strip().upper()
    if u in ("+", "LONG", "UP", "BUY"):
        return "LONG"
    if u in ("-", "SHORT", "DOWN", "SELL"):
        return "SHORT"
    return ""


# ---------------------------------------------------------------------------
# A1: zaman-ağırlıklı posterior — tz-kanonikleştirme + yaş-ağırlığı yardımcıları.
# Modül-düzeyinde (nested DEĞİL) tanımlanır ki doğrudan test edilebilsinler.
# ---------------------------------------------------------------------------
def _parse_ts_naive_utc(s: str) -> datetime | None:
    """ISO zaman damgasını naive-UTC'ye kanonikleştirir: tz-aware ise UTC'ye çevirip tzinfo
    düşürülür; tz'siz ise OLDUĞU GİBİ bırakılır (proje sözleşmesi: naive = zaten UTC — bkz.
    `nihai/execution/prediction_tracker.py:_canon_ts`, `episodic.py` OP-1 dersi). Canlı log
    `bar_ts`'i KARIŞIK biçimde gelir (bazı satırlar "-04:00" gibi bir ofsetle, bazıları
    tz'siz) — bu fonksiyondan SONRA hepsi AYNI (naive-UTC) formda olur; BULGU-16'nın
    naive-LOCAL vs naive-UTC karışıklığı burada TEKRARLANMAZ çünkü iki ayrıştırılmış
    datetime ASLA kanonikleştirilmeden karşılaştırılmaz. Boş/ayrıştırılamaz → None
    (sessiz-yutma; çağıran `n_unparsed` sayacını artırır)."""
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.strip())
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def _resolve_row_ts(bar_ts: str, logged_at: str, resolved_at: str) -> datetime | None:
    """Satırın "karar zamanı" damgası: sırayla `bar_ts` (karar barı — DOĞRU semantik) →
    `logged_at` → `resolved_at` dener; ilk ayrıştırılabilen kazanır. Hiçbiri ayrıştırılamazsa
    None (satır ağırlıklı istatistiğe GİRMEZ)."""
    for raw in (bar_ts, logged_at, resolved_at):
        dt = _parse_ts_naive_utc(raw)
        if dt is not None:
            return dt
    return None


def _age_weight(t_i: datetime, ref: datetime, half_life_days: float) -> float:
    """Üstel-unutma ağırlığı: w = 0.5 ** (yaş_gün / yarılanma_ömrü). `ref` kuyruktaki EN SON
    parse edilebilen damga OLMALIDIR (şimdiki saat DEĞİL — bkz. modül docstring'i/A1); bu
    sözleşme altında normal akışta hiçbir t_i ref'i geçemez, ama yine de savunmacı olarak
    negatif yaş (gelecek damgası) 0'a kırpılır (ağırlık ≤ 1.0 üst sınırı korunur)."""
    age_days = max(0.0, (ref - t_i).total_seconds() / 86400.0)
    return 0.5 ** (age_days / half_life_days)


# ---------------------------------------------------------------------------
# Kalibrasyon
# ---------------------------------------------------------------------------
def brier_score(pairs: list[tuple[float, int]]) -> float | None:
    """Ortalama (p - y)^2. Geçersiz (sonlu olmayan p / y∉{0,1}) çiftler atlanır; boş → None."""
    acc = 0.0
    n = 0
    for p, y in pairs:
        if isinstance(y, bool):
            continue
        pf = _f(p)
        if pf is None or not (0.0 <= pf <= 1.0) or y not in (0, 1):
            continue
        acc += (pf - float(y)) ** 2
        n += 1
    return (acc / n) if n else None


MIN_KUME = 5            # bundan az bağımsız kümede (seans) t sınaması yapılmaz


def t_esigi(kumeler: list | None, alfa: float = 0.05) -> float | None:
    """Küme-dayanıklı t'nin tek yönlü kritik değeri: Student-t(G−1); G < `MIN_KUME` → None (ÖLÇÜLEMEDİ).

    Tur-204 (BULGU-204-22): az kümede normal eşik (1,645) gevşektir — 3 seansta gerçek kritik değer 2,92'dir; tek
    seanslık pencere ise "tabanı yenmedi" diye ölçülmüş gibi yazılıyordu. Küme verilmezse 1,645."""
    if kumeler is None:
        return 1.645
    g = len(set(kumeler))
    if g < MIN_KUME:
        return None
    from scipy import stats
    return float(stats.t.ppf(1.0 - alfa, g - 1))


def paired_brier_t(a: list[tuple[float, int]], b: list[tuple[float, int]],
                   kumeler: list | None = None) -> tuple[float | None, float | None]:
    """EŞLEŞTİRİLMİŞ Brier farkı (a − b) ve t istatistiği. Negatif t = `a` daha iyi.

    NEDEN EŞLEŞTİRİLMİŞ ve NEDEN Brier: iki yarışmacı TAM AYNI örnekleri puanlar, bu yüzden
    örnek-başı fark alınabilir — bu, iki bağımsız ortalamayı kıyaslamaktan çok daha güçlüdür
    (piyasa gürültüsü ikisinde de aynıdır, farkta sadeleşir). Metrik Brier'dir çünkü Brier
    kalibrasyon + AYIRT ETME taşır; ECE YALNIZ kalibrasyonu ölçer ve sabit tahminci ECE'de
    YAPISI GEREĞİ ~0'dır (hep taban oranı söyleyen bir tahminci kusursuz kalibredir) — yani
    "tabanı ECE'de yen" demek, hiçbir bilgili modelin geçemeyeceği bir kategori hatasıdır.
    "Bilgi var mı?" sorusunun doğru metriği Brier'dir.

    ACI DERS #9'un MAKİNE hâli: bir kalibrasyon iyileşmesi raporlanmadan önce SABİT-TABAN
    tahmincisiyle kıyaslanmalıdır (Tur-25'te bu elle yapıldı ve "iyileşmenin" neredeyse
    tamamının taban orana BÜZÜLME olduğunu gösterdi). `calibration_loop` ve
    `adaptive_calibration` kapıları bunu buradan çağırır — tek doğruluk kaynağı.

    <2 geçerli çift veya sıfır varyans → (fark, None): anlamlılık İDDİA EDİLMEZ.

    Tur-131 (BULGU-131-Y3, Gemini 4. denetim): `kumeler` verilirse (örn. gün) fark önce küme içinde ortalanır ve t
    KÜME ortalamaları üstünden kurulur — eşzamanlı 30 sembolün satırları bağımsız değildir; satır-bazlı t ≈ √30 kat
    şişiyordu (BULGU-53-1'in calibrate_forecast'taki dersi). Fark (ilk dönüş) yine satır ortalamasıdır.
    `kumeler=None` → eski davranış, bit-denk.

    Tur-132 (BULGU-132-Y17, Gemini 5. denetim): fark SATIR ağırlıklı, t ise EŞİT-KÜME ağırlıklı ortalamadan
    kuruluyordu — iki farklı tahmin. Dengesiz günlerde (15 sakin gün × 1 küçük kazanç, 1 yoğun gün × 25 büyük kayıp)
    fark +0,226 (model tabandan KÖTÜ) iken t = −4,07 çıkıp kalibratör "tabanı yendi" geçiyordu. t artık AYNI satır
    ortalamasının küme-dayanıklı (Liang–Zeger, G/(G−1) düzeltmeli) standart hatasıyla kurulur → işareti farkla
    hep aynıdır."""
    # Tur-161 (11O-1): kare almadan ÖNCE [0,1] + ikili etiket denetimi p=1e200 OverflowError'ını önler.
    d: list[float] = []
    valid_flags: list[bool] = []
    pairs_ab = list(zip(a, b, strict=True))
    # Tur-200 (17Y-8): kumeler uzunluğu süzmeden önce girdi boyuyla eşleşmeli (aksi hâlde K < N
    # elemanlı yanlış hizalanmış kumeler sessizce geçiyordu).
    if kumeler is not None and len(kumeler) != len(pairs_ab):
        raise ValueError("kumeler uzunluğu çift sayısına eşit olmalı")
    for (pa, ya), (pb, yb) in pairs_ab:
        paf, pbf = _f(pa), _f(pb)
        ok = (
            paf is not None and pbf is not None
            and not isinstance(ya, bool) and not isinstance(yb, bool)
            and 0.0 <= paf <= 1.0 and 0.0 <= pbf <= 1.0
            and ya in (0, 1) and yb in (0, 1)
        )
        valid_flags.append(ok)
        if ok and paf is not None and pbf is not None:
            d.append((paf - float(ya)) ** 2 - (pbf - float(yb)) ** 2)
    if kumeler is not None:
        kumeler = [k for k, g in zip(kumeler, valid_flags, strict=True) if g]
    # Tur-134 (BULGU-134-H5, Gemini 6. denetim): sıfır-varyans denetimi `<= 0.0` idi; ikili tabanda tam temsil edilemeyen
    # SABİT farkların toplamı yuvarlama artığı bırakır (0,5↔0,3 → var ≈ 3,85e-34 > 0) ve t ≈ −1,22e16 çıkıp her
    # anlamlılık kapısını geçiyordu. Standart hata, farkların ölçeğine göre makine-hassasiyeti mertebesindeyse
    # (≤ 1e-12 · max|d|) varyans SIFIR sayılır → anlamlılık iddia edilmez.
    _tol = 1e-12 * max((abs(x) for x in d), default=0.0)
    if kumeler is not None:
        if len(kumeler) != len(d):
            raise ValueError("kumeler uzunluğu çift sayısına eşit olmalı")
        if len(d) < 2:
            return (None, None)
        n_d = len(d)
        satir_ort = sum(d) / n_d
        artik: dict[object, float] = {}
        for k, x in zip(kumeler, d, strict=True):
            artik[k] = artik.get(k, 0.0) + (x - satir_ort)
        g_n = len(artik)
        if g_n < 2:
            return (satir_ort, None)
        var_ort = (g_n / (g_n - 1)) * sum(u * u for u in artik.values()) / (n_d * n_d)
        if var_ort <= 0.0 or var_ort ** 0.5 <= _tol:
            return (satir_ort, None)
        return (satir_ort, satir_ort / (var_ort ** 0.5))
    n = len(d)
    if n < 2:
        return (None, None)
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1)
    if var <= 0.0 or var ** 0.5 <= _tol:
        return (mean, None)
    return (mean, mean / ((var / n) ** 0.5))


def expected_calibration_error(pairs: list[tuple[float, int]], n_bins: int = 10) -> float | None:
    """ECE (Naeini ve ark. 2015): `reliability_bins` kovalarında |p_mean − y_rate|'in
    örneklem-ağırlıklı ortalaması. Boş kovalar katkı vermez; hiç geçerli çift yoksa None.

    NEDEN BRIER'İN YANINDA: Brier = kalibrasyon + AYIRT ETME (refinement) karışımıdır;
    ayırt etmesi sıfır ama kusursuz kalibre bir model (hep taban oranını söyleyen) düşük
    Brier alabilir, ayırt eden ama aşırı-güvenli bir model yüksek. ECE YALNIZ kalibrasyonu
    ölçer — bu projede kritik, çünkü ölçülen OOS-AUC ~0,50 iken (ayırt etme yok) tek dürüst
    ilerleme ekseni kalibrasyondur (Tur-20 dersi: kazanç kalibrasyon hizasındaydı).

    `reliability_bins` ile AYNI kova tanımını kullanır (tek doğruluk kaynağı) — panodaki
    eğri ile tek-sayılı özet birbirini tutar."""
    # Tur-154 (BULGU-154-1): eskiden `reliability_bins`in GÖRÜNTÜ için 4 ondalığa yuvarlanmış p_mean/y_rate'i
    # okunuyordu (ECE hatası ≤ 6,6e-5); artık yuvarlanmamış kova toplamları.
    # Tur-157 (BULGU-157-O10): [0, 1] DIŞI (sonlu) olasılık bir olasılık değildir → ölçülemez (train_meta Tur-131 kuralı;
    # eskiden burada uç kovaya kırpılıp sayılıyor, üç ECE aynı girdide 0,875 ↔ NaN veriyordu). NaN/inf çift atlanır.
    if any((pf := _f(p)) is not None and not 0.0 <= pf <= 1.0 for p, _ in pairs):
        return None
    kovalar = _kova_toplamlari(pairs, n_bins)
    total_n = sum(n for _, _, n in kovalar)
    if total_n <= 0:
        return None
    return sum((n / total_n) * abs(ps / n - ys / n) for ps, ys, n in kovalar if n > 0)


def kova_indeksi(p: float, n_bins: int) -> int:
    """Eşit genişlikli kova: floor(p·n), [0, n−1]'e kırpılır (p=1 son kovaya). TEK kaynak — `forward_harness._ece` ve
    `train_meta._ece` de bunu kullanır. Tur-154 (BULGU-154-2): o ikisi `linspace` kenarlarıyla ayırıyordu; kenar
    kayan noktada 0,30000000000000004 olduğundan p = 0,3 / 0,6 ALT kovaya düşüyor, aynı adı taşıyan üç ECE sınır
    değerlerinde farklı sayı veriyordu."""
    # Tur-157 (BULGU-157-O10, Gemini 9. nesil): `n_bins ≤ 0` negatif indeks (−1) döndürüyordu; NaN `int()`ta ValueError.
    n_bins = max(1, int(n_bins))
    if not math.isfinite(p):
        raise ValueError(f"kova_indeksi: sonlu olmayan olasılık {p!r}")
    return min(n_bins - 1, max(0, int(p * n_bins)))


def _kova_toplamlari(pairs: list[tuple[float, int]], n_bins: int) -> list[tuple[float, int, int]]:
    """Kova başına yuvarlanmamış (p toplamı, y toplamı, n). Aralık/ikili dışı çiftler atlanır."""
    n_bins = max(1, int(n_bins))
    sums = [[0.0, 0, 0] for _ in range(n_bins)]
    for p, y in pairs:
        if isinstance(y, bool):
            continue
        pf = _f(p)
        if pf is None or not 0.0 <= pf <= 1.0 or y not in (0, 1):
            continue
        k = kova_indeksi(pf, n_bins)
        sums[k][0] += pf
        sums[k][1] += int(y)
        sums[k][2] += 1
    return [(float(a), int(b), int(c)) for a, b, c in sums]


def reliability_bins(pairs: list[tuple[float, int]], n_bins: int = 10) -> list[dict]:
    """Eşit-genişlik güvenilirlik kovaları: [{'lo','hi','n','p_mean','y_rate'}]. Boş kova
    n=0, p_mean/y_rate=None ile döner (kalibrasyon eğrisi çizimi için sabit ızgara)."""
    sums = _kova_toplamlari(pairs, n_bins)
    n_bins = len(sums)
    out: list[dict] = []
    for i, (ps, ys, n) in enumerate(sums):
        out.append({
            "lo": round(i / n_bins, 3), "hi": round((i + 1) / n_bins, 3), "n": n,
            "p_mean": (round(ps / n, 4) if n else None),
            "y_rate": (round(ys / n, 4) if n else None),
        })
    return out


def log_loss_score(pairs: list[tuple[float, int]]) -> float | None:
    """Ortalama log-kayıp (çapraz entropi) = −ort(y·ln p + (1−y)·ln(1−p)), p ∈ [1e-6, 1−1e-6].

    Brier'in yanında NEDEN: log-kayıp da uygun (proper) bir skordur ama HATALI KESİNLİĞİ çok
    daha sert cezalandırır (p→0 iken y=1 gelirse ceza sınırsıza gider, Brier'de en fazla 1).
    Aşırı-güvenli bir modelin Brier'i idare edilebilir görünürken log-kaybı patlar — bu
    projede pwin'in "ağır fazla-güvenli" olduğu Tur-25'te tespit edilmişti, log-kayıp bunu
    tek sayıda gösterir. Bilgisiz taban: ln2 ≈ 0,693. Boş → None."""
    acc = 0.0
    n = 0
    for p, y in pairs:
        if isinstance(p, bool) or isinstance(y, bool):
            continue
        pf = _f(p)
        if pf is None or not (0.0 <= pf <= 1.0) or y not in (0, 1):
            continue
        pc = min(max(pf, 1e-6), 1.0 - 1e-6)
        acc += -(float(y) * math.log(pc) + (1.0 - float(y)) * math.log(1.0 - pc))
        n += 1
    return (acc / n) if n else None


def brier_skill_score(pairs: list[tuple[float, int]], base_rate: float | None = None) -> float | None:
    """BSS = 1 − Brier(model)/Brier(taban) — SABİT taban-oran tahmincisine göre BECERİ.

    ACI DERS #9'un tek-sayılık özeti: BSS ≤ 0 ise model, "hep taban oranını söyle" kuralından
    daha iyi DEĞİLDİR — Brier'in ne kadar düştüğü önemsizdir. Bu proje bugüne kadar bu kıyası
    kapılarda (paired_brier_t) yapıyordu ama RAPORLANAN tek bir beceri sayısı yoktu; "Brier
    0,25'ten 0,249'a düştü" satırı okuyucuyu yanıltmaya devam ediyordu.

    `base_rate` verilmezse ÖRNEKLEMİN KENDİ taban oranı kullanılır (in-sample taban; sızıntı
    değildir çünkü sabit tahminci hiçbir şey öğrenmez ve tahminleri değiştirmez — Tur-31'in
    dsr kapısında verilen aynı gerekçe). Taban Brier'i 0 ise (tek sınıflı örneklem) → None.
    Boş → None."""
    valid = [(pf, int(y)) for p, y in pairs
             if not isinstance(y, bool) and (pf := _f(p)) is not None and 0.0 <= pf <= 1.0 and y in (0, 1)]
    if not valid:
        return None
    if base_rate is None:
        base = sum(y for _, y in valid) / len(valid)
    else:
        bf = _f(base_rate)
        if bf is None or not (0.0 <= bf <= 1.0):
            return None
        base = bf
    model_b = brier_score(valid)
    base_b = brier_score([(base, y) for _, y in valid])
    if model_b is None or base_b is None or base_b <= 0:
        return None
    return 1.0 - model_b / base_b


def murphy_decomposition(pairs: list[tuple[float, int]], n_bins: int = 10) -> dict | None:
    """Murphy (1973) Brier ayrışması: BS ≈ GÜVENİLİRLİK − ÇÖZÜNÜRLÜK + BELİRSİZLİK.

      reliability (REL) = Σ_k (n_k/N)(p̄_k − ȳ_k)²   → KALİBRASYON hatası (küçük = iyi)
      resolution  (RES) = Σ_k (n_k/N)(ȳ_k − ȳ)²     → BİLGİ (büyük = iyi)
      uncertainty (UNC) = ȳ(1−ȳ)                    → problemin kendi zorluğu (modelden bağımsız)

    Bu, projenin en çok ihtiyaç duyduğu ayrımdır: `RES ≈ 0` demek "model taban oranın ötesinde
    HİÇBİR bilgi taşımıyor" demektir ve bunu Brier tek başına SÖYLEMEZ (iyi kalibre + sıfır
    bilgili bir tahminci düşük Brier alır — Tur-25/27/28'de tam olarak bu görüldü). REL ve RES
    yan yana okunduğunda "kalibrasyon kazancı" ile "bilgi kazancı" birbirine karışamaz.

    Ayrışma KOVA bazlıdır; kimlik ancak kova-içi tahminler sabitse TAM tutar. Kalan
    (`residual` = BS − (REL − RES + UNC)) kova-içi dağılımın payıdır ve DÜRÜSTÇE raporlanır
    (sıfır varsayılmaz). Boş/aralık dışı olasılık → None."""
    if any((pf := _f(p)) is not None and not 0.0 <= pf <= 1.0 for p, _ in pairs):
        return None
    valid = [(pf, int(y)) for p, y in pairs
             if not isinstance(y, bool) and (pf := _f(p)) is not None and 0.0 <= pf <= 1.0 and y in (0, 1)]
    if not valid:
        return None
    total = len(valid)
    y_bar = sum(y for _, y in valid) / total
    rel = res = 0.0
    for ps, ys, n in _kova_toplamlari(valid, n_bins):     # Tur-154: yuvarlanmamış (RES ≈ 0 teşhisinde %3 hata)
        if n <= 0:
            continue
        w = n / total
        rel += w * (ps / n - ys / n) ** 2
        res += w * (ys / n - y_bar) ** 2
    unc = y_bar * (1.0 - y_bar)
    bs = brier_score(valid)
    return {
        "brier": bs, "reliability": rel, "resolution": res, "uncertainty": unc,
        "residual": (None if bs is None else bs - (rel - res + unc)),
        "n": total, "base_rate": y_bar,
    }


def source_fusion(p_pwin: list[float], p_neural: list[float], outcomes: list[int], *,
                  eta: float = FUSION_ETA, share: float = FUSION_SHARE,
                  extra: dict[str, list[float]] | None = None,
                  kumeler: list | None = None, gruplar: list | None = None) -> dict | None:
    """ÇEVRİMİÇİ kaynak füzyonu — Tur-32 açık kalem #4'ün kapanışı. KARAR-DIŞI.

    Üç dizi AYNI satırlara ait olmalıdır (hizalanmış üçlü) ve olay TEK'tir: *"canlı sinyalin
    YÖNÜ kazandı mı"*. Her kaynağın olasılığı bu ortak olaya çevrilmiş olarak verilmelidir
    (kaynak karşı tarafı söylüyorsa 1−p) — aksi hâlde uzmanlar farklı sorulara cevap verir
    ve birleşim anlamsızlaşır. Çeviri çağıranın işidir; bu fonksiyon hizalamayı VARSAYAR.

    `online.hedge_combine(include_base=True)` koşan taban oranını ÜÇÜNCÜ uzman yapar. Kapı
    iki katmanlıdır ve ikisi de geçilmelidir:
      1. `vs_base > 0`  — birleşimin log-kaybı sabit tabanınkinden düşük mü (yön kontrolü),
      2. `paired_brier_t(birleşim, taban) < FUSION_T_THRESHOLD` — fark GÜRÜLTÜ MÜ
         (Tur-24/27/28 ile AYNI t eşiği; tek doğruluk kaynağı `paired_brier_t`).

    `regret = loss_birleşim − loss_en_iyi_uzman` ayrıca raporlanır: pozitifse birleştirme
    en iyi TEK uzmandan geride kalmıştır — Hedge'in teorik garantisi "en iyi uzmana yakın
    kalmak"tır, "onu geçmek" DEĞİLDİR; bu satır o farkı okuyana hatırlatır.

    n < FUSION_MIN_N → `durum="YETERSIZ"` (uydurma verdikt yok). Geçersiz/uyumsuz girdi →
    None (quant_math deseni)."""
    # Tur-204: `gruplar` (karar barı) verilirse ağırlık/taban güncellemesi bar bar yapılır (aynı-bar sızıntısı yok).
    # Lazy import: `online` bu modülü değil, bu modül onu kullanır — modül düzeyinde bağlamak
    # gereksiz bir yükleme zinciri kurardı (Tur-26 "import ucuz kalmalı" disiplini).
    from nihai.ai.online import hedge_combine, running_base_rate

    if not (len(p_pwin) == len(p_neural) == len(outcomes)) or not outcomes:
        return None
    # Tur-36: K uzman. `extra` sözlüğünün SIRASI korunur (py3.7+ dict) → `experts`/
    # `loss_experts`/`final_weights` listeleri aynı indekste AYNI uzmanı gösterir.
    # Hizalama sözleşmesi genişleyen her uzman için AYNEN geçerlidir: verilen olasılık
    # "canlı sinyalin YÖNÜ kazandı mı" olayına ÇEVRİLMİŞ olmalıdır (çeviri çağıranın işi).
    cols = [np.asarray(p_pwin, dtype=float), np.asarray(p_neural, dtype=float)]
    names = ["pwin", "neural"]
    for name, vals in (extra or {}).items():
        if len(vals) != len(outcomes):
            return None      # hizasız uzman = anlamsız birleşim (sessizce kırpma YOK)
        cols.append(np.asarray(vals, dtype=float))
        names.append(str(name))
    names.append("base")     # `include_base=True` koşan taban oranını SON uzman yapar
    preds = np.column_stack(cols)
    y = np.asarray(outcomes, dtype=float)
    res = hedge_combine(preds, y, eta=eta, share=share, include_base=True, gruplar=gruplar)
    if res is None:
        return None
    base = running_base_rate(y, gruplar=gruplar)
    if base is None:
        return None
    combined = np.asarray(res["combined"], dtype=float)
    y_int = [int(v) for v in np.round(y)]
    # Tur-132 (BULGU-132-L2, Gemini 5. denetim): `adaptive_calibration`daki küme ihmali burada da vardı — eşzamanlı
    # çok sembollü satırlarda t ≈ √(sembol) şişer. `kumeler` (seans günü) verilirse t küme-dayanıklıdır.
    km = kumeler if kumeler is not None and len(kumeler) == len(y_int) else None
    diff, t_stat = paired_brier_t(
        list(zip(combined.tolist(), y_int, strict=True)),
        list(zip(np.asarray(base, dtype=float).tolist(), y_int, strict=True)), kumeler=km)
    n = int(res["n"])
    esik = t_esigi(km)
    if n < FUSION_MIN_N or esik is None:
        durum = "YETERSIZ"
    elif (res["vs_base"] or 0.0) > 0.0 and t_stat is not None and t_stat < -esik:
        durum = "TABANI_GECTI"
    else:
        durum = "TABANI_GECILEMEDI"
    loss_exp = [round(float(v), 6) for v in res["loss_experts"]]
    return {
        "n": n,
        "experts": list(names),
        "eta": float(eta), "share": float(share),
        "loss_combined": round(float(res["loss_combined"]), 6),
        "loss_experts": loss_exp,
        "best_expert": names[int(res["best_expert"])],
        "regret": round(float(res["regret"]), 6),
        "vs_base": (None if res["vs_base"] is None else round(float(res["vs_base"]), 6)),
        "final_weights": [round(float(v), 4) for v in res["final_weights"]],
        "paired_brier_t": (None if t_stat is None else round(float(t_stat), 3)),
        "t_esik": (None if esik is None else round(-esik, 3)),
        "paired_brier_diff": (None if diff is None else round(float(diff), 6)),
        "durum": durum,
    }


def _source_card(pairs: list[tuple[float, int]]) -> dict:
    """Bir olasılık kaynağının KARNESİ — üç kapı tek yerden doldurulur (pwin/neural/prior).
    Brier (kalibrasyon+ayırt etme) · ECE (yalnız kalibrasyon) · BSS (sabit tabana karşı
    beceri) · resolution (bilgi). Son ikisi Tur-32'de eklendi: ilk ikisi ne kadar iyi
    görünürse görünsün, BSS ≤ 0 ve RES ≈ 0 ise kaynak bilgi TAŞIMIYOR demektir."""
    br = brier_score(pairs)
    ece = expected_calibration_error(pairs, n_bins=10)
    bss = brier_skill_score(pairs)
    murphy = murphy_decomposition(pairs, n_bins=10)
    return {
        "brier": (round(br, 4) if br is not None else None),
        "ece": (round(ece, 4) if ece is not None else None),
        "bss": (round(bss, 4) if bss is not None else None),
        "resolution": (round(murphy["resolution"], 5) if murphy is not None else None),
        "n": len(pairs),
    }


# ---------------------------------------------------------------------------
# v3: Kalibratör fit/uygula (Platt/izotonik) — YALNIZ çağıranın verdiği (OOS) çiftlerde.
# Bu fonksiyonlar train/test ayrımı YAPMAZ; sızıntı-güvenliği çağıranın sorumluluğudur
# (spec §3.2: "YALNIZ verilen (OOS) çiftlerde fit").
# ---------------------------------------------------------------------------
def fit_calibrator(pairs: list[tuple[float, int]], method: str = "platt") -> dict | None:
    """(p_ham, y) OOS çiftlerinden kalibratör fit eder. `method`: 'platt' (lojistik
    ölçekleme) | 'isotonic' (izotonik regresyon) — sklearn (mevcut bağımlılık, yeni
    paket YOK). Bilinmeyen `method` → ValueError (API ihlali — programcı hatası).

    Geçersiz/yetersiz VERİ (boş liste, <2 geçerli çift, tek sınıf) → None (çökme yok —
    quant_math deseni). Dönüş: {'method','n','brier_once','brier_sonra', ...katsayılar}
    — 'brier_once' ham p'nin, 'brier_sonra' kalibre edilmiş p'nin AYNI (OOS) çiftlerdeki
    Brier'i (kalibrasyonun işe yarayıp yaramadığının doğrudan kanıtı)."""
    if method not in ("platt", "isotonic"):
        raise ValueError(f"bilinmeyen method: {method!r} (geçerli: 'platt'|'isotonic')")
    valid = [(pf, int(y)) for p, y in pairs
             if not isinstance(y, bool) and (pf := _f(p)) is not None and 0.0 <= pf <= 1.0 and y in (0, 1)]
    if len(valid) < 2 or len({y for _, y in valid}) < 2:
        return None
    ps = np.array([p for p, _ in valid], dtype=float)
    ys = np.array([y for _, y in valid], dtype=int)
    brier_once = brier_score(valid)
    if method == "platt":
        # Tur-128 (BULGU-128-46, Gemini 3. tur): Platt ölçeklemesi LOG-ODDS üzerinde ve düzenlileştirmesiz kurulur:
        # σ(a·logit(p) + b) ailesi kusursuz kalibre modelde a = 1, b = 0 özdeşliğini İÇERİR. Eskiden ham p üzerinde
        # varsayılan C = 1 L2 cezalı lojistik vardı: σ(a·p + b) özdeşliği temsil EDEMEZ ve dar yayılımda (p_std 0,07)
        # eğim ceza ile ~0,37×'e eziliyordu → kusursuz kalibre modelde bile OOS p_std −%64, Brier ve ECE kötüleşti.
        from sklearn.linear_model import LogisticRegression
        z = _logit(ps)
        clf = LogisticRegression(C=1e10, max_iter=1000)
        clf.fit(z.reshape(-1, 1), ys)
        calibrated = clf.predict_proba(z.reshape(-1, 1))[:, 1]
        brier_sonra = brier_score(list(zip(calibrated.tolist(), ys.tolist(), strict=True)))
        return {"method": "platt", "n": len(valid), "girdi": "logit",
                "coef": float(clf.coef_[0][0]), "intercept": float(clf.intercept_[0]),
                "brier_once": (round(brier_once, 4) if brier_once is not None else None),
                "brier_sonra": (round(brier_sonra, 4) if brier_sonra is not None else None)}
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(ps, ys)
    calibrated = iso.predict(ps)
    brier_sonra = brier_score(list(zip(calibrated.tolist(), ys.tolist(), strict=True)))
    return {"method": "isotonic", "n": len(valid),
            "x_thresholds": iso.X_thresholds_.tolist(), "y_thresholds": iso.y_thresholds_.tolist(),
            "brier_once": (round(brier_once, 4) if brier_once is not None else None),
            "brier_sonra": (round(brier_sonra, 4) if brier_sonra is not None else None)}


def apply_calibration(p: float, calib: dict | None) -> float:
    """Tek bir ham olasılığa `fit_calibrator` çıktısını uygula. `calib=None` veya
    tanınmayan/eksik şema → p AYNEN döner (geçiş-şeffaf — decision.py kalibrasyon
    yokken mevcut davranışa SAYISAL DENK degrade edebilsin diye, spec §3.2/WP-D).
    `p` sayısal değilse ValueError (API ihlali — dönüş tipi non-optional float)."""
    pf = None if isinstance(p, bool) else _f(p)
    if pf is None:
        raise ValueError("p sayısal (sonlu) olmalı")
    if not isinstance(calib, dict):
        return pf
    method = calib.get("method")
    if method == "platt":
        coef, intercept = calib.get("coef"), calib.get("intercept")
        if coef is None or intercept is None or isinstance(coef, bool) or isinstance(intercept, bool):
            return pf
        try:
            cf, ic = float(coef), float(intercept)
        except (TypeError, ValueError, OverflowError):
            return pf
        if not (math.isfinite(cf) and math.isfinite(ic)):
            return pf
        # "girdi" alanı OLMAYAN eski artefaktlar ham p ile fit edilmişti → aynen öyle uygulanır (şema uyumu).
        x = float(_logit(np.array([pf]))[0]) if calib.get("girdi") == "logit" else pf
        z = cf * x + ic
        if not math.isfinite(z):
            return pf
        with np.errstate(over="ignore"):
            out = float(1.0 / (1.0 + np.exp(-max(-60.0, min(60.0, z)))))
        return out if math.isfinite(out) else pf
    if method == "isotonic":
        xt, yt = calib.get("x_thresholds"), calib.get("y_thresholds")
        if xt is None or yt is None:
            return pf
        try:
            xta = np.asarray(xt, dtype=float)
            yta = np.asarray(yt, dtype=float)
        except (TypeError, ValueError):
            return pf
        if (xta.ndim != 1 or yta.ndim != 1 or xta.size != yta.size
                or xta.size < 1 or not (np.all(np.isfinite(xta)) and np.all(np.isfinite(yta)))
                or (xta.size > 1 and np.any(np.diff(xta) < 0.0))
                or not np.all((yta >= 0.0) & (yta <= 1.0))):
            return pf
        out = float(yta[0]) if xta.size == 1 else float(np.interp(pf, xta, yta))
        return out if math.isfinite(out) else pf
    return pf


# ---------------------------------------------------------------------------
# Beta-Binomial posterior (kanıt azken 0.5'e küçülür — dürüst prior)
# ---------------------------------------------------------------------------
def beta_posterior(wins: float, losses: float, prior_a: float = 1.0,
                   prior_b: float = 1.0) -> tuple[float, float, float]:
    """Uniform(1,1) prior'lu Beta posterior → (ortalama, lo95, hi95). `wins`/`losses` REEL
    (float) sayım kabul eder — A1'in zaman-ağırlıklı ETKİN sayımları tam sayı DEĞİLDİR; Beta
    dağılımı α,β parametreleri için reel değer matematiksel olarak geçerlidir. Negatif
    sayımlar 0'a kırpılır. Mevcut TAM SAYI çağrıları (ağırlıksız kullanım) BİT-DENK sonuç
    verir — `int`→`float` dönüşümü küçük tam sayılarda kayıpsızdır (bkz.
    test_ai_prior_decay.py::test_beta_posterior_int_cagri_bit_denk). CI
    scipy.stats.beta.ppf(0.025/0.975) iledir."""
    from scipy.stats import beta as beta_dist
    try:
        wf, lf, paf, pbf = float(wins), float(losses), float(prior_a), float(prior_b)
    except (TypeError, ValueError):
        return (0.5, 0.025, 0.975)
    if not all(math.isfinite(v) for v in (wf, lf, paf, pbf)) or paf <= 0.0 or pbf <= 0.0:
        # Tur-161 (11O-1): NaN wins max(0.0, NaN)==0 ile sessizce 0 sayılmaz; nötr prior döndürür.
        return (0.5, 0.025, 0.975)
    a = paf + max(0.0, wf)
    b = pbf + max(0.0, lf)
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(a + b)):
        return (0.5, 0.025, 0.975)
    mean = a / (a + b)
    lo = float(beta_dist.ppf(0.025, a, b))
    hi = float(beta_dist.ppf(0.975, a, b))
    return (float(mean), lo, hi)


# ---------------------------------------------------------------------------
# Drift — iki yönlü Page-Hinkley (yuvarlanan-ortalama serisi üstünde)
# ---------------------------------------------------------------------------
def page_hinkley(values: list[float], delta: float = 0.005, lam: float = 0.05) -> dict:
    """Klasik PH: m_t = Σ(x_i - x̄_i ∓ delta); |m_t - ekstremum| > lam → drift. İki yön de
    izlenir (artış ve düşüş). Dönen: {'drift': bool, 'index': int|None} (ilk tetik indeksi).
    NOT: ham 0/1 ikili seriye değil, yuvarlanan-ortalama serisine uygulanır (ROLL_WINDOW)."""
    xs = [v for v in (_f(x) for x in values) if v is not None]
    if len(xs) < 3:
        return {"drift": False, "index": None}
    mean = 0.0
    m_inc = 0.0
    min_inc = 0.0    # artış dedektörü: m_inc - min_inc > lam
    m_dec = 0.0
    min_dec = 0.0    # düşüş dedektörü: m_dec - min_dec > lam
    for i, x in enumerate(xs):
        mean += (x - mean) / (i + 1)
        m_inc += (x - mean - delta)
        m_dec += (mean - x - delta)
        if (m_inc - min_inc) > lam or (m_dec - min_dec) > lam:
            return {"drift": True, "index": i}
        min_inc = min(min_inc, m_inc)
        min_dec = min(min_dec, m_dec)
    return {"drift": False, "index": None}


DRIFT_ADWIN_SON = 5000   # ADWIN'in azami penceresi; web önizlemesi 50.000 satır isteyebilir (maliyet O(n·W))
# Tur-113 (BULGU-113-1): öğrenme penceresi SATIR değil SEANS sayısıdır. "Son 5.000 satır" günlükte 27 sembol × her
# dakika yazılırken TEK seansa büzülmüştü (14-15 Eki); günlük isabetin varyansı binomun 6,7 katı → bir günün gürültüsü
# prior oluyordu (geçmiş 45 günün 5'inde bir taraf kapı-a'yı `lo95 > 0,5` geçerdi; 10/20/40 seans penceresinde 0).
LEARNING_SEANS = 20            # env AI_LEARNING_SEANS; ≤0 → pencere yok (tüm okunan satırlar)
LEARNING_TAIL_N = 1_000_000    # okunacak ham satır ÜST SINIRI (pencere seansla kurulur)


def _resolve_seans() -> int:
    """AI_LEARNING_SEANS çağrı anında okunur (testler/harness env'le değiştirir); bozuk değer → varsayılan."""
    try:
        return int(os.getenv("AI_LEARNING_SEANS", str(LEARNING_SEANS)))
    except ValueError:
        return LEARNING_SEANS


def tasarim_etkisi(hits: list[int], anahtarlar: list[str]) -> float:
    """Kish tasarım etkisi: küme-sağlam (CR0, karar barı kümesi) oran varyansı / bağımsız varyans, ≥ 1.

    Tur-111 (BULGU-111-2): aynı dakikada ~27 sembolün isabeti aynı piyasa hareketini paylaşır (küme içi korelasyon
    0,043 → etkisi ≈2,1); Beta aralığı 5.000 satırı bağımsız sayınca ~1,45 kat DAR çıkıyor ve karar motorunun
    `lo95 > 0,5` kapısı olması gerekenden erken geçilebilirdi. Tekil kümelerde (her satır ayrı bar) tam 1."""
    n = len(hits)
    if n < 2 or len(anahtarlar) != n:
        return 1.0
    p = sum(hits) / n
    if p <= 0.0 or p >= 1.0:
        return 1.0
    grup: dict[str, list[float]] = {}
    for k, h in zip(anahtarlar, hits, strict=True):
        g = grup.setdefault(k, [0.0, 0.0])
        g[0] += h
        g[1] += 1.0
    if len(grup) < 2:
        # Tur-131 (BULGU-131-O3, Gemini 4. denetim): tüm satırlar TEK kümedeyken (aynı bar) küme-arası varyans
        # tanımsızdır; formül 0 verip deff=1 ("sıfır kümeleme", n_etkin=n) diyordu. Tek küme = tek bağımsız gözlem.
        return float(n)
    var_kume = sum((t - p * c) ** 2 for t, c in grup.values()) / (n * n)
    return max(1.0, var_kume / (p * (1.0 - p) / n))


def drift_testi(hits: list[int], anahtarlar: list[str] | None = None) -> dict:
    """Kronolojik 0/1 isabet serisinde sürüklenme — ADWIN (`online.adwin`, yanlış alarm δ ile sınırlı).

    Tur-111 (BULGU-111-1): durum eskiden `page_hinkley(_rolling_mean(hits, 50))` ile kuruluyordu. 50'lik ortalamanın
    gürültüsü (σ≈0,07, güçlü otokorelasyonlu) λ=0,05 eşiğinin ÜSTÜNDE → sürüklenme YOKKEN simülasyonların %100'ünde,
    medyan 9. gözlemde tetikleniyordu (300/300). Canlı durum 5.000 çözümde index=7 "drift" diyordu; buna bağlı
    `retrain_candidate` hep True, selfcheck "BOZULUYOR", azalan prior hep ikiye bölünüyordu. ADWIN bağımsız H0'da 0/60,
    0,47→0,40 kırılmasını 1.000 gözlemde 25/60 yakalar (dürüst güç). `page_hinkley` API olarak durur.

    BİRİM KARAR BARIDIR (`anahtarlar`): aynı dakikada ~27 sembolün tahmini aynı piyasa hareketini paylaşır (ölçülen
    küme içi korelasyon 0,043, tasarım etkisi ≈2,1). Satır düzeyinde ADWIN bu kümelenmiş H0'da da 13/40 yanlış alarm
    verir; bar ortalamasında 0/40. Canlı 743 barda bar düzeyi ADWIN değişim BULMAZ (satır düzeyi 4 nokta "bulurdu")."""
    from nihai.ai.online import adwin
    birim = "satir"
    degerler: list[float] = [float(h) for h in hits]
    if anahtarlar is not None and len(anahtarlar) == len(hits):
        toplam: dict[str, list[float]] = {}
        for k, h in zip(anahtarlar, hits, strict=True):
            t = toplam.setdefault(k, [0.0, 0.0])
            t[0] += h
            t[1] += 1.0
        degerler = [t[0] / t[1] for t in toplam.values()]      # ilk görülme sırası = kronolojik
        birim = "bar"
    seri = np.asarray(degerler[-DRIFT_ADWIN_SON:], dtype=float)
    # 0/1 isabet ve bar oranları [0,1]'dedir → a-priori aralık 1,0 (δ garantisi tam; Tur-127 öncesiyle BİT-DENK —
    # pencere aralığına bırakılsaydı bar ortalamalarında ptp < 1 olur, eşik daralıp yanlış alarm artardı).
    r = adwin(seri, value_range=1.0) if seri.size >= 2 else None
    if not r:
        return {"drift": False, "index": None, "yontem": "adwin", "birim": birim, "n_sinanan": int(seri.size)}
    noktalar = [int(c) for c in (r.get("change_points") or [])]
    return {"drift": bool(r["drift_detected"]), "index": (noktalar[-1] if noktalar else None),
            "n_drifts": int(r["n_drifts"]), "son_pencere": int(r["final_window"]), "yontem": "adwin",
            "birim": birim, "n_sinanan": int(seri.size)}


DRIFT_SEANS_ALFA = 0.01      # iki yönlü; pencereler her gece örtüştüğü için tekrarlı sınamaya karşı sıkı
DRIFT_SEANS_MIN = 5          # yarım pencere başına en az seans (altında ölçülemez)


def drift_testi_seans(hits: list[int], gunler: list[str], *, alfa: float = DRIFT_SEANS_ALFA) -> dict:
    """Çok seanslı pencerede sürüklenme: SON yarının seans ortalamaları ↔ İLK yarınınki, Welch t (Satterthwaite sd).

    Tur-113 (BULGU-113-2): pencere 20 seansa çıkınca iki yol da bozuktu. (1) Bar düzeyi ADWIN gün etkisini sürüklenme
    sanır: uzun dönem ortalaması sabit, günlük sapması 2,6 puan olan H0'da 24/40 yanlış alarm (canlı günlük isabet
    varyansı binomun 6,7 katı). (2) Seans ortalamalarında ADWIN GÜÇSÜZDÜR: Bernstein sınırının [0,1] aralığından gelen
    `2·ln(2/δ')/(3m)` terimi 10+10 seansta ≈1,07 → %100 → %0 kırılmayı bile göremez (hep "drift yok" = sabit). Birim
    seans ortalamasıdır (gün etkisi varyansın içinde); iki yarının farkı bir sürüklenme ÖLÇÜSÜDÜR, değişim noktası
    kestirimi değil. Yarım pencere başına < `DRIFT_SEANS_MIN` seans → ölçülemez (drift False, `olculemedi` True)."""
    sonuc: dict = {"drift": False, "index": None, "yontem": "seans_welch", "birim": "seans", "n_sinanan": 0}
    if isinstance(alfa, bool):
        return {**sonuc, "olculemedi": True}
    try:
        alfa_f = float(alfa)
    except (TypeError, ValueError, OverflowError):
        return {**sonuc, "olculemedi": True}
    if not (math.isfinite(alfa_f) and 0.0 < alfa_f < 1.0):
        return {**sonuc, "olculemedi": True}
    toplam: dict[str, list[float]] = {}
    for k, h in zip(gunler, hits, strict=True):
        t = toplam.setdefault(k, [0.0, 0.0])
        t[0] += h
        t[1] += 1.0
    # Tur-132 (BULGU-132-M9): "ilk görülme sırası = kronolojik" varsayımı sırasız girdide kırılıyor, iki yarı karışıp
    # farkın İŞARETİ dönüyordu (+0,5 ↔ −0,5). Anahtarlar ISO gün → sözlük sırası kronolojiktir.
    ort = [toplam[k][0] / toplam[k][1] for k in sorted(toplam)]
    g = len(ort)
    sonuc["n_sinanan"] = g
    yari = g // 2
    if yari < DRIFT_SEANS_MIN:
        return {**sonuc, "olculemedi": True}
    a = np.asarray(ort[:yari], dtype=float)
    b = np.asarray(ort[yari:], dtype=float)
    va, vb = float(a.var(ddof=1)) / a.size, float(b.var(ddof=1)) / b.size
    fark = float(b.mean() - a.mean())
    sonuc["fark"] = round(fark, 4)
    if va + vb <= 0.0:                     # iki yarı da sabit: fark varsa kesin kırılma
        sonuc.update(drift=fark != 0.0, index=yari if fark != 0.0 else None, t=None)
        return sonuc
    t_ist = fark / math.sqrt(va + vb)
    # Tur-128 (BULGU-128-47): Welch-Satterthwaite tek yarı sabitken de tanımlıdır (ν = n_diğer − 1; va + vb > 0 yukarıda
    # garanti). Eskiden o dalda n_a + n_b − 2 (≈2×) kullanılıp kritik t düşürülüyor, sahte drift alarmı çıkıyordu.
    sd = (va + vb) ** 2 / ((va * va) / (a.size - 1) + (vb * vb) / (b.size - 1))
    from scipy.stats import t as t_dagilimi
    esik = float(t_dagilimi.ppf(1.0 - alfa_f / 2.0, sd))
    kirildi = abs(t_ist) >= esik
    sonuc.update(drift=bool(kirildi), index=yari if kirildi else None, t=round(t_ist, 3), esik=round(esik, 3))
    return sonuc


def _rolling_mean(xs: list[float], window: int) -> list[float]:
    """Basit yuvarlanan ortalama (tam pencereler); len(xs) < window → []."""
    if window <= 0 or len(xs) < window:
        return []
    out: list[float] = []
    acc = sum(xs[:window])
    out.append(acc / window)
    for i in range(window, len(xs)):
        acc += xs[i] - xs[i - window]
        out.append(acc / window)
    return out


# ---------------------------------------------------------------------------
# UCUZ CSV okuyucular (reasoner._tail_lines/_read_header deseninin kopyası —
# 2M+ satırlık predictions_log ASLA tam parse edilmez)
# ---------------------------------------------------------------------------
def _read_header(path: Path) -> list[str]:
    try:
        with path.open(encoding="utf-8", newline="") as f:
            first = f.readline().strip()
    except OSError:
        return []
    return next(csv.reader([first])) if first else []


def _tail_lines(path: Path, n: int) -> list[str]:
    """`atomic_io.tail_lines`e ince sarmalayıcı (Tur-35: üç birebir kopya tek kaynağa indi).
    Ad testler/çağıranlar için korundu."""
    return tail_lines(path, n)


# ---------------------------------------------------------------------------
# Öğrenme güncellemesi
# ---------------------------------------------------------------------------
def update_from_predictions(tail_n: int = LEARNING_TAIL_N, *, persist: bool = True,
                            seans: int | None = None) -> dict:
    """predictions_log'un SON `seans` SEANSINDAKİ (en çok tail_n ham satır) ÇÖZÜLMÜŞ kayıtlardan durumu üret:
    GLOBAL/LONG/SHORT Beta posterior'ları, pwin kalibrasyonu (Brier + kovalar), yuvarlanan
    isabet serisinde drift, kaynak-başına Brier (`sources`) ve `retrain_candidate` bayrağı.
    Sonuç LEARNING_STATE'e atomik yazılır ve döndürülür. `persist=False` yalnız önizler;
    pano örneklem seçimi karar hafızasını değiştiremez. Dönüşteki `saved`, bu çağrının
    yazma sonucudur (diskteki öğrenme şemasına eklenmez).
    Dosya yok/boş/şema eksik → boş-ama-geçerli durum (çökme yok).

    A1 EKİ: yukarıdaki AĞIRLIKSIZ sayıma (`state["strategies"]`) DOKUNULMADAN, aynı satır
    kümesinden üstel-unutmalı EK bir posterior daha üretilir → `state["strategies_decayed"]`
    (bkz. modül docstring'i).

    Tur-113 (BULGU-113-1): pencere SEANS sayısıdır (`seans`; None → env `AI_LEARNING_SEANS`, varsayılan 20; ≤0 →
    pencere yok). Seans = kanonik UTC damganın tarihi (ABD seansı UTC'de gece yarısını geçmez). Tasarım etkisi
    seans ve bar kümelerinin BÜYÜĞÜDÜR (gün etkisi bar etkisini kapsar; tek seanslık yeni defterde bar düzeyi alt
    sınırdır); sürüklenme seans ortalamalarında sınanır. Zaman damgası ayrıştırılamayan satır bir seansa
    yerleştirilemez → hiçbir sayıma girmez, sayısı `state["n_unparsed"]`'dadır."""
    seans_k = _resolve_seans() if seans is None else int(seans)
    state: dict = {"updated_at": _utc_now_iso(), "tail_n": int(tail_n), "seans": seans_k, "seans_n": 0,
                   "pencere": None,
                   "strategies": {}, "strategies_decayed": {}, "n_unparsed": 0,
                   "pwin_calibration": None, "drift": None, "note": None,
                   # Kaynak-başına kalibrasyon karnesi: Brier (kalibrasyon+ayırt etme) YANINDA
                   # ECE (yalnız kalibrasyon) — bkz. expected_calibration_error docstring'i.
                   "sources": {"prior": _source_card([]),
                               "pwin": _source_card([]),
                               "neural": _source_card([])},
                   # Tur-35: hizalanmış kaynak füzyonu (KARAR-DIŞI ölçüm; bkz. source_fusion).
                   "source_fusion": None,
                   "retrain_candidate": False}
    header = _read_header(PRED_LOG)
    if not header or "resolved_at" not in header:
        state["note"] = "predictions_log yok/başlıksız — öğrenilecek çözülmüş kayıt bulunamadı"
        state["saved"] = _save(state) if persist else False
        return state
    idx = {name: header.index(name) for name in header}

    # Tur-36 optimizasyonu — ÇIKTI-DENK. Eski `cell(row, name)` kapanışı satır başına 11 kez
    # çağrılıyordu (60k satırda **664.524 çağrı**, profilin %28'i): her çağrıda bir sözlük
    # arama + sınır kontrolü + `.strip()`. Üçü de gereksizdi:
    #   · sütun indeksleri DÖNGÜ DIŞINDA sabittir → bir kez çözülür (yerel int),
    #   · satır başlık uzunluğuna BİR KEZ doldurulur (+1 fazladan boş hücre) → OLMAYAN
    #     sütunun indeksi o hücreyi gösterir; "" döner, dal YOK,
    #   · tüketicilerin ikisi de zaten kırpar (`_f` → float(" x ") aynı sonuç / ValueError;
    #     `_norm_dir` gövdesinde `.strip().upper()` var) → yalnız literal karşılaştırılan
    #     `resolved_at` kırpılır.
    n_col = len(header)
    blank = n_col                      # olmayan sütunlar bu (her zaman boş) hücreyi gösterir
    i_resolved = idx["resolved_at"]    # varlığı yukarıda kontrol edildi
    i_hit = idx.get("hit", blank)
    i_dir = idx.get("direction", blank)
    i_bar = idx.get("bar_ts", blank)
    i_log = idx.get("logged_at", blank)
    i_fwd = idx.get("fwd_ret_pct", blank)
    i_pw = idx.get("pwin", blank)
    i_side = idx.get("pwin_side", blank)
    i_npw = idx.get("neural_pwin", blank)
    i_nside = idx.get("neural_pwin_side", blank)

    # neural gölge p_win logu (Dalga-2 köprüsü) — kolonlar YOKSA sources.neural None kalır
    # (spec §3.2: "neural gölge logu yoksa None"). Mevcut pwin/pwin_side ile AYNI şema:
    # neural_pwin (float) + neural_pwin_side (LONG/SHORT/+/-).
    has_neural_cols = "neural_pwin" in idx and "neural_pwin_side" in idx

    hits_seq: list[int] = []                       # kronolojik 0/1 isabet (drift için)
    bar_keys: list[str] = []                       # her isabetin karar barı (bar kümesi)
    gun_keys: list[str] = []                       # her isabetin seansı (Tur-113: seans kümesi + drift birimi)
    dir_seq: list[str] = []                        # her isabetin yönü (tasarım etkisi yön başına)
    counts: dict[str, list[int]] = {"GLOBAL": [0, 0], "LONG": [0, 0], "SHORT": [0, 0]}
    cal_pairs: list[tuple[float, int]] = []        # (pwin, taraf-kazandı mı)
    neural_pairs: list[tuple[float, int]] = []     # (neural_pwin, taraf-kazandı mı) — varsa
    # A1: (t_i, direction, h) — zaman-ağırlıklı EK posterior için. `counts` (yukarı/aşağı)
    # bu listeden TAMAMEN bağımsız güncellenir; bit-denklik bu ayrışmadan gelir.
    timed_records: list[tuple[datetime, str, int]] = []
    # Tur-35 füzyonu: HİZALI üçlü — yalnız İKİ kaynağın da olasılık ürettiği satırlar.
    # Ortak olay "canlı sinyalin YÖNÜ kazandı mı" (= `hit`); kaynak karşı tarafı diyorsa
    # olasılığı 1−p ile çevrilir, yoksa uzmanlar farklı sorulara cevap verir.
    fus_pwin: list[float] = []
    fus_neural: list[float] = []
    fus_y: list[int] = []
    fus_gun: list[str] = []          # Tur-132 (L2): füzyon satırının seans günü (küme)
    fus_bar: list[str] = []          # Tur-204: karar barı (aynı anda sonuçlanan satırlar tek adım)
    # Tur-36: ek uzman adayları. `prob_cal` ve `confidence` zaten `direction`'a HİZALIDIR
    # (ikisi de "bu yön tutar mı" sorusunu yanıtlar) → çeviri gerekmez. None = o satırda
    # ölçüm yok; bir uzmanın TEK bir None'u varsa o uzman TAMAMEN düşer (satır kırpmak
    # diğer uzmanların örneklemini değiştirir ve karşılaştırmayı bozardı).
    fus_extra: dict[str, list[float | None]] = {"prob_cal": [], "confidence": []}
    i_extra = {k: idx.get(k, blank) for k in fus_extra}
    n_unparsed = 0
    lines = _tail_lines(PRED_LOG, tail_n)
    pad = [""] * (n_col + 1)
    # Tur-113: önce çözülmüş satırlar seanslarıyla toplanır, pencere (son `seans_k` seans) sonra uygulanır.
    adaylar: list[tuple[list[str], datetime, int]] = []
    for row in csv.reader(lines):
        # Satır TAM `n_col + 1` hücreye normalize edilir: eksikler "" ile dolar, başlıktan
        # UZUN satırın fazlası atılır (eski `cell` de onları hiç okumuyordu) ve son hücre
        # (`blank`) HER ZAMAN boştur → olmayan sütun "" verir.
        row = (row + pad)[:n_col + 1]
        resolved = row[i_resolved].strip()
        if not resolved or resolved == "UNRESOLVABLE" or resolved == "resolved_at":
            continue
        hit = _f(row[i_hit])
        if hit is None:
            continue
        ts_i = _resolve_row_ts(row[i_bar], row[i_log], resolved)
        if ts_i is None:
            n_unparsed += 1
            continue
        adaylar.append((row, ts_i, 1 if hit >= 0.5 else 0))
    tum_gunler = sorted({t.date() for _, t, _ in adaylar})
    tutulan_gunler = set(tum_gunler[-seans_k:] if seans_k > 0 else tum_gunler)
    if tutulan_gunler:
        state["seans_n"] = len(tutulan_gunler)
        state["pencere"] = [min(tutulan_gunler).isoformat(), max(tutulan_gunler).isoformat()]
    for row, ts_i, h in adaylar:
        gun = ts_i.date()
        if gun not in tutulan_gunler:
            continue
        hits_seq.append(h)
        # Tur-132 (BULGU-132-M9): ham metin aynı barı "…Z" ve "…-04:00" yazımında iki ayrı kümeye bölüp tasarım
        # etkisini 4,0 → 1,0 düşürüyordu (güven aralığı yapay dar). Bar varsa kanonik zaman damgası anahtar olur.
        bar_keys.append(ts_i.isoformat())
        gun_keys.append(gun.isoformat())
        counts["GLOBAL"][0 if h else 1] += 1
        direction = _norm_dir(row[i_dir])
        dir_seq.append(direction or "")
        if direction:
            counts[direction][0 if h else 1] += 1
        timed_records.append((ts_i, direction, h))
        fwd = _f(row[i_fwd])
        pw = _f(row[i_pw])
        side = _norm_dir(row[i_side])
        pw_dir: float | None = None      # P(canlı yön kazanır) — füzyonun ortak olayı
        npw_dir: float | None = None
        if pw is not None and fwd is not None and side and direction:
            side_ret = fwd if side == direction else -fwd
            cal_pairs.append((pw, 1 if side_ret > 0 else 0))
        if pw is not None and side and direction and 0.0 <= pw <= 1.0:
            pw_dir = pw if side == direction else 1.0 - pw
        if has_neural_cols and direction:
            npw = _f(row[i_npw])
            nside = _norm_dir(row[i_nside])
            if npw is not None and nside:
                if fwd is not None:
                    n_side_ret = fwd if nside == direction else -fwd
                    neural_pairs.append((npw, 1 if n_side_ret > 0 else 0))
                if 0.0 <= npw <= 1.0:
                    npw_dir = npw if nside == direction else 1.0 - npw
        if pw_dir is not None and npw_dir is not None:
            fus_pwin.append(pw_dir)
            fus_neural.append(npw_dir)
            fus_y.append(h)
            fus_gun.append(gun.isoformat())
            fus_bar.append(ts_i.isoformat())
            for key, col in i_extra.items():
                v = _f(row[col])
                fus_extra[key].append(v if v is not None and 0.0 <= v <= 1.0 else None)

    def _alt(k: str, seq: list) -> list:
        return [x for x, d in zip(seq, dir_seq, strict=True) if k == "GLOBAL" or d == k]

    # Tur-113: seans kümesi (gün etkisi, bar etkisini kapsar) ile bar kümesinin BÜYÜĞÜ.
    deff = {k: max(tasarim_etkisi(_alt(k, hits_seq), _alt(k, gun_keys)),
                   tasarim_etkisi(_alt(k, hits_seq), _alt(k, bar_keys)))
            for k in counts}
    n_seans_k = {k: len(set(_alt(k, gun_keys))) for k in counts}
    for key, (w, l) in counts.items():
        if w + l == 0:
            continue
        # Tur-111 (BULGU-111-2): aralık ETKİN sayımla (sayım / tasarım etkisi); ham sayımlar aynen saklanır.
        mean, lo, hi = beta_posterior(w / deff[key], l / deff[key])
        state["strategies"][key] = {"n": w + l, "win": w, "loss": l,
                                    "post_mean": round(mean, 4),
                                    "lo95": round(lo, 4), "hi95": round(hi, 4), "deff": round(deff[key], 3),
                                    "n_seans": n_seans_k[key]}
    if cal_pairs:
        br = brier_score(cal_pairs)
        ece = expected_calibration_error(cal_pairs, n_bins=10)
        state["pwin_calibration"] = {"n": len(cal_pairs),
                                     "brier": (round(br, 4) if br is not None else None),
                                     "ece": (round(ece, 4) if ece is not None else None),
                                     "bins": reliability_bins(cal_pairs, n_bins=10)}
        state["sources"]["pwin"] = _source_card(cal_pairs)
    if neural_pairs:
        state["sources"]["neural"] = _source_card(neural_pairs)
    if fus_y:
        # `if v is not None` çalışma-zamanında ETKİSİZDİR (dıştaki `all(...)` zaten
        # garanti eder); tip denetleyicisi iki yan tümce arasında daraltma yapamadığı
        # için burada duruyor — `type: ignore` yerine gerçek daraltma tercih edildi.
        kept = {k: [float(v) for v in vals if v is not None]
                for k, vals in fus_extra.items()
                if len(vals) == len(fus_y) and all(v is not None for v in vals)}
        state["source_fusion"] = source_fusion(fus_pwin, fus_neural, fus_y, extra=kept, kumeler=fus_gun,
                                               gruplar=fus_bar)
    global_s = state["strategies"].get("GLOBAL")
    if global_s is not None and hits_seq:
        # "prior" kaynağı: GLOBAL posterior-ortalamasını SABİT tahmin olarak kullansaydık
        # Brier ne olurdu — decision v3'ün Beta-prior kaynağının kalibrasyon proxy'si.
        prior_pairs = [(global_s["post_mean"], h) for h in hits_seq]
        state["sources"]["prior"] = _source_card(prior_pairs)
    # Tur-132 (BULGU-132-M9): kapı ölü bir kayan ortalamaya bağlıydı (`len(roll) >= 10` → ≥ 59 satır) → 20 seans ×
    # 2 işlem = 40 satırda %100 → %0 çöküş "drift=None" kalıyordu. Seans testi yeterliliği KENDİSİ söyler
    # (`olculemedi`); çözülmüş satır varsa her zaman çağrılır.
    if hits_seq:
        state["drift"] = drift_testi_seans(hits_seq, gun_keys)
        state["drift"]["n_resolved"] = len(hits_seq)
    state["retrain_candidate"] = bool(state["drift"] and state["drift"].get("drift"))

    # --- A1: zaman-ağırlıklı EK posterior (`state["strategies"]` yukarıda AYNEN kaldı) ---
    state["n_unparsed"] = n_unparsed
    half_life_days = _resolve_half_life_days()
    drift_shrink_uygulandi = bool(state["drift"] and state["drift"].get("drift"))
    ref_ts = max((t for t, _, _ in timed_records), default=None)
    if ref_ts is not None:
        w_counts: dict[str, list[float]] = {"GLOBAL": [0.0, 0.0], "LONG": [0.0, 0.0], "SHORT": [0.0, 0.0]}
        ham_counts: dict[str, int] = {"GLOBAL": 0, "LONG": 0, "SHORT": 0}
        for t_i, direction, h in timed_records:
            wgt = _age_weight(t_i, ref_ts, half_life_days)
            w_counts["GLOBAL"][0 if h else 1] += wgt
            ham_counts["GLOBAL"] += 1
            if direction:
                w_counts[direction][0 if h else 1] += wgt
                ham_counts[direction] += 1
        for key, (w_win, w_loss) in w_counts.items():
            n_ham = ham_counts[key]
            if n_ham == 0:
                continue
            # Drift = geçmiş daha az bilgilendirici → tepki HER ZAMAN daha AZ güven
            # (posterior 0.5'e doğru genişler). Asla tersi (bkz. DRIFT_SHRINK docstring'i).
            eff_w, eff_l = ((w_win / DRIFT_SHRINK, w_loss / DRIFT_SHRINK) if drift_shrink_uygulandi
                           else (w_win, w_loss))
            mean, lo, hi = beta_posterior(eff_w / deff.get(key, 1.0), eff_l / deff.get(key, 1.0))
            state["strategies_decayed"][key] = {
                "n": round(eff_w + eff_l, 4), "win": round(eff_w, 4), "loss": round(eff_l, 4),
                "post_mean": round(mean, 4), "lo95": round(lo, 4), "hi95": round(hi, 4),
                "n_ham": n_ham, "half_life_days": half_life_days,
                "drift_shrink_uygulandi": drift_shrink_uygulandi,
            }

    if not state["strategies"]:
        state["note"] = "çözülmüş kayıt yok — prior'lar nötr (0.5) kalır"
    state["saved"] = _save(state) if persist else False
    return state


def _save(state: dict) -> bool:
    """Durumu atomik yaz (OP-2: OneDrive kilidi). Hata → sessiz-degrade + log."""
    try:
        atomic_write_text(LEARNING_STATE, json.dumps(state, ensure_ascii=False, indent=1))
    except OSError as e:
        logger.warning(f"[ai.learning] durum yazılamadı ({LEARNING_STATE.name}): {e}")
        return False
    return True


def load_state() -> dict:
    """Kayıtlı öğrenme durumu; yok/bozuk → boş varsayılan (çökme yok)."""
    try:
        raw = json.loads(LEARNING_STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"strategies": {}, "updated_at": None}
    if not isinstance(raw, dict) or not isinstance(raw.get("strategies"), dict):
        return {"strategies": {}, "updated_at": None}
    return raw


def learning_report(state: dict | None = None) -> str:
    """Türkçe öğrenme raporu (İZLEME dili; kenar iddiası İÇERMEZ)."""
    st = state if state is not None else load_state()
    lines = ["[Öğrenme]"]
    pencere = st.get("pencere")
    if isinstance(pencere, list) and len(pencere) == 2:
        lines.append(f"  pencere: son {st.get('seans_n')} seans ({pencere[0]} → {pencere[1]}) — Tur-113: satır değil seans")
    strats = st.get("strategies") or {}
    if not strats:
        lines.append("  çözülmüş kayıt yok — prior'lar nötr (0.5, geniş CI).")
    for key in ("GLOBAL", "LONG", "SHORT"):
        s = strats.get(key)
        if not isinstance(s, dict):
            continue
        lines.append(f"  {key}: n={s.get('n')} isabet-posterior {s.get('post_mean')}"
                     f" (%95 CI {s.get('lo95')}–{s.get('hi95')})"
                     + (f" · tasarım etkisi {s.get('deff')}" if s.get("deff") is not None else ""))
    # A1: ağırlıklı posterior'lar AĞIRLIKSIZIN HEMEN YANINDA — ikisi tek bakışta
    # karşılaştırılabilsin diye (biri diğerini "doğru" ilan etmez, ikisi de izlenir).
    decayed = st.get("strategies_decayed")
    if isinstance(decayed, dict) and decayed:
        hl = next((v.get("half_life_days") for v in decayed.values() if isinstance(v, dict)), None)
        lines.append(f"  [Ağırlıklı — yarılanma ömrü {hl} gün]")
        for key in ("GLOBAL", "LONG", "SHORT"):
            s = decayed.get(key)
            if not isinstance(s, dict):
                continue
            shrink_txt = "  [drift-shrink uygulandı]" if s.get("drift_shrink_uygulandi") else ""
            lines.append(f"    {key}: n_ham={s.get('n_ham')} etkin-n={s.get('n')}"
                         f" isabet-posterior {s.get('post_mean')}"
                         f" (%95 CI {s.get('lo95')}–{s.get('hi95')}){shrink_txt}")
    cal = st.get("pwin_calibration")
    if isinstance(cal, dict) and cal.get("n"):
        lines.append(f"  pwin kalibrasyonu: n={cal['n']} Brier={cal.get('brier')}"
                     f" ECE={cal.get('ece')} (Brier 0.25=bilgisiz; ECE 0=kusursuz kalibre)")
    src = st.get("sources")
    if isinstance(src, dict):
        # Kaynakları YAN YANA göstermek şart: "hangi olasılık kaynağı daha dürüst?" sorusu
        # tek kaynağa bakarak cevaplanamaz (Brier'ler ancak birbirine göre anlam taşır).
        satir = [f"{k}(n={v.get('n')} B={v.get('brier')} E={v.get('ece')}"
                 f" BSS={v.get('bss')} RES={v.get('resolution')})"
                 for k, v in src.items() if isinstance(v, dict) and v.get("n")]
        if satir:
            lines.append("  kaynak karnesi: " + " · ".join(satir))
            lines.append("    (BSS ≤ 0 = sabit taban-orandan iyi DEĞİL · RES ≈ 0 = taban "
                         "ötesi bilgi YOK — ACI DERS #9)")
    fus = st.get("source_fusion")
    if isinstance(fus, dict) and fus.get("n"):
        w = fus.get("final_weights") or []
        w_txt = " ".join(f"{ad}={val}" for ad, val in zip(fus.get("experts") or [], w, strict=False))
        uz = "⊕".join(fus.get("experts") or [])
        lines.append(f"  çevrimiçi füzyon ({uz}): n={fus['n']}"
                     f" logkayıp={fus.get('loss_combined')} ↔ uzmanlar={fus.get('loss_experts')}"
                     f" · en iyi tek uzman={fus.get('best_expert')} · pişmanlık={fus.get('regret')}")
        lines.append(f"    tabana karşı eşleştirilmiş Brier farkı={fus.get('paired_brier_diff')}"
                     f" (t={fus.get('paired_brier_t')}, eşik {fus.get('t_esik', FUSION_T_THRESHOLD)})"
                     f" → {fus.get('durum')} · son ağırlıklar: {w_txt}")
        lines.append("    (pişmanlık > 0 = birleşim en iyi TEK uzmanın gerisinde; Hedge'in "
                     "garantisi 'yakın kalmak'tır, 'geçmek' değil)")
    dr = st.get("drift")
    if isinstance(dr, dict):
        if dr.get("drift") and dr.get("yontem") == "seans_welch":
            lines.append(f"  DRIFT UYARISI: son yarı seans ortalaması ilk yarıdan {dr.get('fark')} farklı "
                         f"(t={dr.get('t')}, eşik ±{dr.get('esik')}, {dr.get('n_sinanan')} seans).")
        elif dr.get("drift"):
            lines.append(f"  DRIFT UYARISI: isabet serisinde ADWIN değişim noktası (son: {dr.get('index')}, "
                         f"{dr.get('n_drifts')} nokta; yeni rejim penceresi {dr.get('son_pencere')}).")
        elif dr.get("olculemedi"):
            lines.append(f"  drift: ölçülemedi ({dr.get('n_sinanan')} seans; yarım pencere başına ≥{DRIFT_SEANS_MIN}).")
        else:
            lines.append("  drift: belirgin kayma yok.")
    if st.get("retrain_candidate"):
        lines.append("  RETRAIN ADAYI: drift tetiklendi — yeni aday model eğitimi "
                     "günlük döngüde yeni veri kapılarıyla değerlendirilir.")
    try:
        automatic = json.loads((DATA_DIR / "retraining" / "latest.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        automatic = {}
    except (OSError, ValueError):
        automatic = {"verdict": "OKUNAMADI"}
    if isinstance(automatic, dict) and automatic:
        lines.append(f"  Otomatik aday eğitimi: {automatic.get('verdict')} · "
                     f"n={automatic.get('rows')} · sınav #{automatic.get('sinav_no')} · "
                     f"{automatic.get('finished_at')} (canlı modele terfi değildir; "
                     "örtüşen veride tekrarlar bağımsız kanıt değildir).")
    lines.append("  Not: bu ölçümler izleme amaçlıdır; kenar kanıtı değildir.")
    return "\n".join(lines)
