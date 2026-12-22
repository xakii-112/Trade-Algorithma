"""
tearsheet.py — P0-2: quantstats ile GERÇEKLEŞMİŞ getiri tear-sheet'i (HTML).

VERİ KAYNAĞI SEÇİMİ (gerekçe)
------------------------------
Aranan şey: kapanan SANAL pozisyonların gerçekleşmiş PnL'i + kapanış zamanı.
Adaylar ve neden ELENDİLER:

  * data/predictions_log.csv (nihai/execution/prediction_tracker.py çözülmüş satırlar) —
    bu dosya YÖN tahmininin isabetini ölçer (`fwd_ret_pct` = horizon bar sonraki HAM fiyat
    hareketi) ve kapı-engelli (meta_gate ile elenmiş) WAIT adaylarını da içerir. Stop/target/
    trailing/slipaj/komisyon/pozisyon-boyutu bu getiriye YANSIMAZ (modülün kendi docstring'i
    "paper-trade eşdeğeri" bir yön-testi olduğunu söylüyor). Gerçek portföy PnL'i değil →
    performans tear-sheet'i için uygunsuz kaynak.
  * logs/trade_log.txt — insan-okur post-mortem blokları. web_dashboard.parse_trade_log()
    bunu zaten kırılgan string-split ile çözüyor; aynı kapanış olayının makine-okur ikizi
    (aşağıya bak) dururken tekrar regex/parse riski almaya gerek yok.
  * data/equity_curve.csv (main.append_equity_point) — canlı döngüde PERİYODİK poll ile
    yazılır, ardışık-aynı-değer epsilon'la dedup'lanır ve yalnız seans açıkken eklenir
    (main.py "C6" notu). Pano çizgi-grafiği ve research/postmortem.py'nin kaba max-drawdown
    hesabı için yeterli; ama işlem-başı `realized_pnl` YOK ve iki kapanış aynı poll
    aralığına denk gelirse tek satıra sıkışabilir → "kaç işlem kapandı" (min_trades kapısı)
    burada güvenilir sayılamaz.
  * data/trades.csv (SEÇİLEN) — nihai/risk/position_manager.py `_close()` HER kapanışta
    nihai/signals/signal_engine.py `log_trade_csv()` ile senkron/eşzamanlı yazar (aynı
    fonksiyon insan-okur trade_log.txt bloğunu da üretir — trades.csv onun makine-okur
    ikizidir). Şema (signal_engine.TRADES_CSV_HEADER): exit_time, symbol, asset_type, side,
    strategy, entry_time, entry_price, exit_price, quantity, risk_dollars, planned_rr,
    realized_pnl, r_multiple, mae_pct, mfe_pct, exit_trigger, sector, nlv_after. Bu dosya
    zaten research/postmortem.py'de "tek temiz kaynak" (post-mortem/dashboard/VaR analizleri)
    olarak benimsenmiş — tear-sheet aynı aileye katılıyor. Kritik olarak `nlv_after` sütunu
    KAPANIŞ ANINDAKİ portföy sermayesini taşır → "kaynakta sermaye bilgisi" burada hazır
    (aşağıdaki EQUITY TABANI bölümüne bak).

EQUITY TABANI VARSAYIMI
------------------------
`nlv_after` TÜM kapanan işlemlerde sayısal/doluysa özkaynak tabanı ve işlem DIŞI sıçramalar (durum sıfırlama, elle
düzeltme) ondan okunur; günün getirisi = o günün ΣK/Z ÷ gün başı özkaynak (Tur-202, `_gunluk_ozkaynak`). Herhangi
BİR satırda `nlv_after` eksik/bozuksa (eski şema, kısmi/bozuk yazım) TÜM seri karışık
kaynaktan süreksizlik taşımasın diye `nihai.config.INITIAL_EQUITY` (env `INITIAL_EQUITY`,
varsayılan $25000 — repo'daki TEK sabit sermaye varsayımı, web_dashboard/state.py da aynısını
kullanır) tabanından `realized_pnl` kümülatif toplamıyla YENİDEN kurulur — ya hep ya hiç.

GÜNLÜK SERİ: birden çok işlem aynı takvim gününde kapanabilir; günün K/Z'leri toplanır. "Günün son `nlv_after`ı"
KULLANILMAZ: `exit_time` BAR zamanıdır, `nlv_after` ise YAZIM anının özkaynağıdır (eşit damga, telafi satırı).
İşlem kapanmayan SEANS günleri SIFIR getiridir (gerçekleşmiş özkaynak o gün değişmez): Tur-128'den beri seri seans
ızgarasına ileri taşınır — yalnız kapanış günlerini taşıyan seri quantstats'ta √252 ile ardışık gün sanılıp oynaklığı
şişiriyordu. Tur-139 (BULGU-139-2): ızgara NYSE SEANSLARIdır (eskiden `bdate_range` ABD tatillerini de iş günü sayıp yılda
~9 sahte sıfır getirili gün ekliyordu); takvim yoksa `bdate_range`e düşülür. (Bu açıklama Tur-128'den beri tam tersini,
"işlem kapanmayan günler seride YOKTUR" diyordu.)

SİNYAL-ONLY / DÜRÜSTLÜK: bu GEÇMİŞ MUHASEBE raporudur (gerçekleşmiş PnL), ileri kestirim
DEĞİLDİR. Alfa iddiası taşımaz.
"""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd

from nihai.atomic_io import atomic_replace, atomic_write_text, tmp_path
from nihai.config import DATA_DIR, INITIAL_EQUITY

TRADES_CSV = DATA_DIR / "trades.csv"
TEARSHEET_HTML = DATA_DIR / "tearsheet.html"

# build_daily_returns/_load_closed_trades'in okuduğu/ürettiği minimum sütun kümesi.
_TRADE_COLUMNS = ("exit_time", "realized_pnl", "nlv_after")


def _normalize_trades(df: pd.DataFrame) -> pd.DataFrame:
    """exit_time/realized_pnl/nlv_after'ı sayısallaştır, geçersiz satırları at, zamana göre
    sırala. Eksik sütun (eski şema) NaN ile eklenir — KeyError yerine nazik bozulma."""
    df = df.copy()
    for col in _TRADE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    # Tur-157 (BULGU-157-D3, Gemini 9. nesil): naive (canlı süreç ET yazar) + saat dilimli (`Z`, `-05:00`) satırlar karışınca
    # toplu `to_datetime` biçim çıkarımı satırların 2/3'ünü sessizce NaT yapıyordu. Satır satır: dilimliler ET'ye çevrilip
    # dilimsizleştirilir, dilimsizler (zaten ET) aynen.
    df["exit_time"] = _zaman_et(df["exit_time"])
    df["realized_pnl"] = pd.to_numeric(df["realized_pnl"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    df["nlv_after"] = pd.to_numeric(df["nlv_after"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    df["_sira"] = np.arange(len(df))          # defter (yazım) sırası — `nlv_after` zinciri bu sıradadır
    df = df.dropna(subset=["exit_time", "realized_pnl"])
    return df.sort_values("exit_time", kind="stable").reset_index(drop=True)


def _zaman_et(seri: pd.Series) -> pd.Series:
    def tek(v: object) -> pd.Timestamp:
        try:
            t = pd.Timestamp(v)
        except (TypeError, ValueError):
            return pd.NaT
        if t is pd.NaT:
            return pd.NaT
        return t.tz_convert("America/New_York").tz_localize(None) if t.tzinfo is not None else t
    return pd.to_datetime(seri.map(tek), errors="coerce")


def _load_closed_trades(csv_path: str | Path | None = None) -> pd.DataFrame:
    """data/trades.csv'yi (veya verilen yolu) oku + temizle. Dosya yoksa boş DataFrame
    döner (exception değil — canlı akışı asla bozmayan log_trade_csv'nin okuma tarafındaki
    simetriği)."""
    path = Path(csv_path) if csv_path is not None else TRADES_CSV
    if not path.exists():
        return pd.DataFrame(columns=list(_TRADE_COLUMNS))
    # Tur-132 (BULGU-132-M20, Gemini 5. denetim): 0 baytlık defter `pd.read_csv` EmptyDataError fırlatıyordu (sözleşme:
    # dosya yoksa/boşsa boş DataFrame). BOM'lu defter (Excel) ilk kolonu "<BOM>exit_time" okumasın → utf-8-sig.
    try:
        ham = pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=list(_TRADE_COLUMNS))
    return _normalize_trades(ham)


def _seans_izgarasi(bas, son) -> pd.DatetimeIndex:
    """[bas, son] arasındaki NYSE seans günleri (normalize, tz'siz); takvim yoksa/aralık dışıysa iş günleri."""
    try:
        from nihai.data.market_calendar import NYSE
        s = NYSE.sessions_in_range(pd.Timestamp(bas).normalize(), pd.Timestamp(son).normalize())
        idx = pd.DatetimeIndex(s)
        idx = idx.tz_localize(None) if idx.tz is not None else idx
        return idx.normalize()
    except Exception:  # noqa: BLE001 — takvim aralığı dışı → eski ızgara
        return pd.bdate_range(bas, son)


def _gunluk_ozkaynak(df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """(ilk işlemden önceki özkaynak, gün → `kz` (ΣK/Z) + `diger` (işlem dışı özkaynak değişimi)).

    Tur-202 (BULGU-202-1): gün sonu işareti "o günün `exit_time`a göre SON satırının `nlv_after`ı" idi. `exit_time` bar
    zamanıdır: kesinti telafisi ve aynı barda kapanan pozisyonlar yüzünden defter zaman sıralı değildir (1.008 satırın
    550'si eşit damgalı) ve kararsız sıralama eşit damgalarda rastgele satır seçiyordu → 20 Eki 2026'da [gizli] zarar
    +%6,5 getiri görünüyordu. Zincir YAZIM sırasında kurulur: `nlv[i] − nlv[i−1] − kz[i]` işlemden gelmeyen değişimdir;
    özkaynağa eklenir, getiriye GİRMEZ."""
    if df["nlv_after"].notna().all():
        s = df.sort_values("_sira", kind="stable")
        nlv, kz = s["nlv_after"].to_numpy(dtype=float), s["realized_pnl"].to_numpy(dtype=float)
        ilk = float(nlv[0] - kz[0])
        diger = np.diff(nlv, prepend=ilk) - kz
    else:
        s, ilk = df, float(INITIAL_EQUITY)
        kz, diger = df["realized_pnl"].to_numpy(dtype=float), np.zeros(len(df))
    gun = pd.DatetimeIndex(s["exit_time"]).normalize()
    return ilk, pd.DataFrame({"kz": kz, "diger": diger}, index=gun).groupby(level=0).sum().sort_index()


def build_daily_returns(trades: pd.DataFrame | str | Path | None = None) -> pd.Series:
    """Kapanan sanal işlemlerden GÜNLÜK yüzde getiri serisi (quantstats girdisi).

    trades:
      - None (varsayılan)  → data/trades.csv okunur (üretim yolu).
      - str/Path           → o CSV okunur (aynı şema varsayılır).
      - pd.DataFrame       → doğrudan kullanılır (testler sentetik veri için böyle çağırır);
                              en az `exit_time` + `realized_pnl` sütunu gerekir, `nlv_after`
                              opsiyoneldir (yoksa/eksikse aşağıdaki varsayıma düşülür).

    Equity tabanı: modül docstring'indeki "EQUITY TABANI VARSAYIMI" bölümüne bak — kaynakta
    (nlv_after) sermaye bilgisi TAM doluysa o kullanılır, değilse INITIAL_EQUITY + kümülatif
    realized_pnl varsayımına düşülür.

    Döner: DatetimeIndex'li (gün, normalize edilmiş) pd.Series; değerler ondalık yüzde
    getiri (0.01 = %1). Kapanan işlem yoksa boş Series (dtype=float)."""
    df = _normalize_trades(trades) if isinstance(trades, pd.DataFrame) else _load_closed_trades(trades)
    if df.empty:
        return pd.Series(dtype=float, name="returns")

    ilk, gunluk = _gunluk_ozkaynak(df)
    # Tur-128 (BULGU-128-71, Gemini 3. tur): (1) işlem OLMAYAN iş günleri sıfır getiridir — seri yalnız kapanış
    # günlerini taşıyınca quantstats onu ardışık işlem günü sanıp √252 ile yıllıklandırıyordu (aylık 12 kapanışta
    # oynaklık 4,6× şişik). Özkaynak iş günü ızgarasına ileri taşınır. (2) Önceki özkaynak ≤ 0 iken yüzde getiri
    # TANIMSIZdır: −100 → −150 (−50 $) `pct_change` ile +%50 "kâr" görünüyordu → o günler düşer.
    izgara = _seans_izgarasi(gunluk.index[0], gunluk.index[-1])
    gunluk = gunluk.reindex(gunluk.index.union(izgara)).fillna(0.0)
    onceki = (ilk + gunluk.sum(axis=1).cumsum()).shift(1, fill_value=ilk)
    returns = (gunluk["kz"] / onceki.where(onceki > 0)).replace([np.inf, -np.inf], np.nan).dropna()
    returns.index.name = "date"
    returns.name = "returns"
    return returns


def _ai_appendix_html() -> str:
    """Tear-sheet'in AI KALİBRASYON EKİ (Tur-37) — KARAR-DIŞI, SALT OKUNUR.

    NEDEN BURADA: tear-sheet GERÇEKLEŞMİŞ getirinin muhasebesidir ("ne oldu"). Sistemin
    kendi TAHMİNLERİNİN kalibrasyonu ("söylediğim %60 gerçekten %60 muydu") tamamen ayrı
    bir soruydu ve yalnız `nihai/ai` artefaktlarında yaşıyordu — raporun okuyucusu ikisini
    hiçbir yerde YAN YANA göremiyordu. Getiri iyi ama kalibrasyon bozuksa (ya da tersi)
    okunması gereken şey tam olarak bu ikilidir.

    `calibration_loop` ve `adaptive_calibration` modüllerinin ikinci üretim çağırıcısıdır;
    yalnız KAYITLI artefaktı okur, hiçbir kalibratörü yeniden fit ETMEZ (rapor üretimi bir
    ölçüm koşusu tetiklemez — gece görevi `daily_summary` üzerinden yürür).

    AI katmanı yok/artefakt boş → dürüst "ölçülmedi" satırı. Hata → boş string (tear-sheet
    hiçbir koşulda düşmez)."""
    try:
        from nihai.ai.observatory import calibration_line
        line = calibration_line()
    except Exception:
        return ""
    if not line:
        return ""
    safe = html.escape(line)
    return f"""
<div style="font-family: system-ui, sans-serif; background:#0d1124; color:#94a3b8;
            padding:1rem 1.5rem; margin:1.5rem auto; max-width:900px; border-radius:8px;
            border-left:4px solid #22d3ee; font-size:0.9rem; line-height:1.6;">
<strong style="color:#f8fafc;">AI kalibrasyon eki (KARAR-DIŞI)</strong><br>
<code style="color:#22d3ee;">{safe}</code><br>
<span style="font-size:0.8rem;">Bu satır sistemin kendi olasılık tahminlerinin
KALİBRASYON HİJYENİDİR — bir kenar (alfa) iddiası DEĞİLDİR. Yukarıdaki getiri raporu
gerçekleşmiş sanal muhasebedir; bu ek, o tahminlerin ne kadar dürüst olduğunu ölçer.</span>
</div>
"""


def _with_ai_appendix(page: str) -> str:
    """Eki `</body>`'den hemen önce yerleştir; kapanış etiketi yoksa sona ekle.

    quantstats'ın ürettiği HTML'in iç yapısına DOKUNULMAZ (sürüm değişirse kırılacak bir
    seçici/regex yok) — tek varsayım `</body>`'nin varlığı, o da yoksa düz ekleme."""
    block = _ai_appendix_html()
    if not block:
        return page
    idx = page.rfind("</body>")
    return page + block if idx < 0 else page[:idx] + block + page[idx:]


def _insufficient_data_html(n_trades: int, n_days: int, min_trades: int) -> str:
    """Yetersiz veri yolu — exception yerine Türkçe açıklamalı basit HTML."""
    return f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>Nihai Algoritma — Tear-Sheet</title>
<style>
body {{ font-family: system-ui, sans-serif; background: #0d1124; color: #e2e8f0;
        padding: 2.5rem; max-width: 640px; margin: 0 auto; }}
h1 {{ color: #f8fafc; font-size: 1.4rem; }}
p {{ line-height: 1.6; color: #94a3b8; }}
.stat {{ color: #22d3ee; font-weight: 600; }}
</style>
</head>
<body>
<h1>Tear-Sheet henüz üretilemiyor</h1>
<p>İstatistiksel olarak anlamlı bir performans raporu üretmek için yeterli kapanmış sanal
işlem birikmedi.</p>
<p>Kapanan işlem: <span class="stat">{n_trades}</span> (gerekli ≥ {min_trades}) ·
Farklı gün: <span class="stat">{n_days}</span> (gerekli ≥ 2)</p>
<p>Bu sayfa, sistem yeni sinyal kapanışları biriktirdikçe otomatik olarak dolacaktır.
SİNYAL-ONLY: bu rapor gerçekleşmiş sanal işlemlerin geçmiş muhasebesidir, ileri kestirim
değildir.</p>
</body>
</html>
"""


def generate_tearsheet(output_path: str | Path, min_trades: int = 10) -> Path:
    """data/trades.csv'den quantstats HTML tear-sheet'i üretir → output_path.

    Yetersiz veri (kapanan işlem < min_trades VEYA farklı gün < 2): exception ATMAZ,
    Türkçe açıklamalı basit bir HTML üretir (_insufficient_data_html). Bu yolda quantstats'a
    HİÇ dokunulmaz.

    quantstats YALNIZ bu fonksiyon içinde, ve yalnız yeterli veri varsa lazy import edilir
    (modül yükleme anında quantstats zorunlu olmasın). matplotlib Agg backend'i quantstats'ın
    kendi pyplot importundan ÖNCE ayarlanır — nihai.notifier.chart_render.render_price_png'
    deki desen: sunucu (arka plan thread'i) içinde GUI backend'i hataya/askıya yol açabilir.

    Yazım OneDrive/AV kilidine dayanıklı: geçici dosyaya yazılır, sonra nihai.atomic_io ile
    hedefe atomik taşınır (yarım/kilitli dosya asla dışa görünmez).

    Döner: yazılan dosyanın Path'i (output_path ile aynı)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    df = _load_closed_trades()
    n_trades = len(df)
    returns = build_daily_returns(df)
    n_days = int(returns.shape[0])

    if n_trades < min_trades or n_days < 2:
        atomic_write_text(out, _with_ai_appendix(
            _insufficient_data_html(n_trades, n_days, min_trades)))
        return out

    import matplotlib
    matplotlib.use("Agg")          # quantstats'ın iç pyplot importundan ÖNCE (server-safe)
    import quantstats as qs

    tmp = tmp_path(out)   # yazana özel ara dosya (iki istek aynı anda üretirse çakışmasın)
    try:
        qs.reports.html(returns, output=str(tmp), title="Nihai Algoritma — Sanal Portföy Tear-Sheet")
        # AI kalibrasyon eki quantstats YAZDIKTAN SONRA enjekte edilir (kütüphanenin şablonuna
        # dokunmadan). Okuma/yazma hata verirse quantstats çıktısı OLDUĞU GİBİ kalır.
        try:
            tmp.write_text(_with_ai_appendix(tmp.read_text(encoding="utf-8")), encoding="utf-8")
        except OSError:
            pass
        atomic_replace(tmp, out)
    except BaseException:
        # Tur-132 (BULGU-132-M20): quantstats / atomic_replace hatasında yetim `.tmp` DATA_DIR'da kalıyordu.
        tmp.unlink(missing_ok=True)
        raise
    return out
