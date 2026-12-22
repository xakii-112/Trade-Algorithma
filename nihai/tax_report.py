"""
tax_report.py — IRS FORM 8949 DÖKÜMÜ (Tur-75, Madde 254). KARAR-DIŞI.

Kapanan sanal işlemleri (`data/trades.csv`) muhasebeciye verilebilecek Form 8949
sütun düzeninde CSV'ye döker. **Bu bir vergi TAVSİYESİ değil bir BİÇİM DÖNÜŞÜMÜDÜR**;
sistem sanal (kâğıt) işlem üretir, dolayısıyla çıktı gerçek bir beyan değil bir
ŞABLONDUR ve her satır `virtual=True` taşır.

## Üç vergi kuralı KODA yazılıdır (yanlış bilgi üretmemek için)

1. **§1233 — AÇIĞA SATIŞ HER ZAMAN KISA VADELİDİR.** Tutma süresi bir yılı aşsa bile
   short işlemin kazancı/kaybı kısa vadelidir (26 U.S.C. §1233(b)). Tutma süresine
   bakıp short'u uzun vadeli sayan bir döküm, vergiyi EKSİK hesaplatır.
2. **§1256 SÖZLEŞMELERİ FORM 8949'A GİRMEZ.** Nakit uzlaşılı endeks opsiyonları
   (SPX/NDX/VIX/RUT/XSP) Form **6781**'e girer ve 60/40 muamelesi görür. Bu döküm
   onları AYRI bir kovaya alır ve 8949 dosyasına YAZMAZ — Tur-58'in aynı kaynağı
   (`options_analyzer.settlement_style`) okunur, ikinci bir liste tanımlanmaz.
3. **UZUN VADE SINIRI "BİR YILDAN FAZLA"DIR.** Tam 365 gün KISA vadedir; sınır
   `> 365 gün`tür (IRS Pub. 544: "more than one year"). `>=` yazan bir uygulama
   sınırdaki her işlemi yanlış tarafa koyar.

## Lot yöntemi (Madde 6.2)

`position` giriş/çıkış çiftini korur; `fifo` en eski, `hifo` en yüksek birim
maliyetli açık LONG lotu seçer. HIFO, ABD'de belirli tanımlama (specific
identification, Treas. Reg. §1.1012-1(c)(3)) gerektirir: satış anında lotun
belirtilmesi ve brokerın makul sürede yazılı teyidiyle yeterli kayıt gerekir.
Broker varsayılanı genellikle FIFO'dur. Sistem sanal işlem ürettiği için bu
eşleme de yalnız bir ŞABLONDUR. Kaynak: https://www.irs.gov/publications/p550
Kontrat kimliği olmayan opsiyonlar FIFO/HIFO'da da pozisyon eşlemesinde kalır.

## Yapılmayan ve NEDEN yapılmadığı

**Wash-sale düzeltmesi (kolon f/g) HESAPLANMAZ.** `state.wash_sale_check` canlı
karar yolunda 31 günlük karantinayı UYGULAR ama zararın DOLAR TUTARINI bir sonraki
alımın maliyet tabanına TAŞIMAZ; taşımayan bir sistemin dökümüne "W" kodu yazmak,
yapılmamış bir düzeltmeyi yapılmış göstermek olurdu. Satırlar `wash_sale_candidate`
bayrağı taşır (aynı sembolde 30 gün içinde ZARARLA kapanış + yeniden giriş) →
muhasebeci nereye bakacağını bilir, sistem uydurmaz.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd
from loguru import logger

from nihai.config import DATA_DIR
from nihai.console import ensure_utf8_stdout
from nihai.data.market_calendar import ET as _ET
from nihai.risk.options_analyzer import settlement_style

TRADES_CSV = Path(DATA_DIR) / "trades.csv"
# IRS Pub. 544: "more than one year" → 365 gün KISA, 366 gün UZUN vadedir.
LONG_TERM_DAYS = 365
WASH_SALE_WINDOW_DAYS = 30

FORM_8949_COLS = [
    "description",        # (a) 100 sh. AAPL
    "date_acquired",      # (b)
    "date_sold",          # (c)
    "proceeds",           # (d)
    "cost_basis",         # (e)
    "adjustment_code",    # (f)
    "adjustment_amount",  # (g)
    "gain_loss",          # (h) = (d) − (e) + (g)
    # 8949 formunun kendisinde OLMAYAN, izlenebilirlik için taşınan alanlar:
    "part", "symbol", "side", "holding_days", "virtual", "wash_sale_candidate",
]


# Stdlib ile pandas'ın BİREBİR aynı sonucu verdiği ISO biçimi. `fromisoformat` pandas'ın REDDETTİĞİ
# hafta tarihini ("2026-W01-1"), 'X' gibi ayırıcıyı ve saniyeli ofseti KABUL eder (Codex incelemesi,
# bağımsız doğrulandı: eskiden dışlanan işlem rapora giriyordu) → onlar hızlı yola hiç girmez.
_ISO_TS = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?)?(?:Z|[+-]\d{2}:\d{2})?")


def _parse_ts(v: object) -> datetime | None:
    # Tur-80: satır başına `pd.to_datetime` biçim TAHMİNİ yapıyordu (724 işlemde 1448 çağrı ≈ 0,9 sn,
    # `build`in %60'ı). Yukarıdaki biçimde stdlib aynı değeri verir; kalan her girdi pandas yoluna düşer.
    # Tur-202 (BULGU-202-6): defterin etiketsiz damgası ET'dir; dilim ETİKETLİ damga ise UTC'ye indiriliyordu → 20:00 ET
    # sonrası kapanış ertesi güne (31 Aralık → ertesi VERGİ YILINA) kayıyor ve ikisi karışınca süre yanlış ölçülüyordu.
    if isinstance(v, str) and _ISO_TS.fullmatch(v):
        try:
            dt = datetime.fromisoformat(v)
        except ValueError:
            dt = None
        if dt is not None:
            return dt.astimezone(_ET).replace(tzinfo=None) if dt.tzinfo is not None else dt
    try:
        t = pd.to_datetime(v, errors="coerce")
    except (TypeError, ValueError):
        return None
    if t is pd.NaT or pd.isna(t):
        return None
    return (t.tz_convert(_ET) if t.tzinfo is not None else t).to_pydatetime().replace(tzinfo=None)


def _wash_adaylari(df: pd.DataFrame) -> set[int]:
    """ZARARLA kapanan bir işlemin sembolünde ±30 gün içinde YENİ giriş var mı?

    Aday demek düzeltme demek DEĞİLDİR (modül docstring'i). Yalnız muhasebecinin
    bakacağı satırları işaretler.
    """
    adaylar: set[int] = set()
    for _sym, grup in df.groupby("symbol"):
        # Tur-128 (BULGU-128-68, Gemini 3. tur): (1) pencere TAKVİM GÜNÜDÜR — `timedelta.days` negatifi aşağı yuvarlar:
        # satıştan 30 gün ÖNCE ama daha erken saatte yapılan alım (−30 g 1 sa → −31) kaçıyor, 31 gün SONRA ama daha
        # erken saatteki alım (+30 g 23 sa → 30) yanlış işaretleniyordu (lot kipindeki `.date()` ile de çelişiyordu).
        # (2) "kendisi mi?" SATIR kimliğiyle sorulur — zaman damgası eşitliği aynı anda açılan ikinci lotu atlıyordu.
        girisler = [(int(i), g) for i, g in zip(grup.index, grup["_entry"], strict=True) if not pd.isna(g)]
        # Tur-80: `iterrows` satır başına karışık tipli Series kuruyordu; sütun zip'i aynı
        # Timestamp/float değerlerini verir (gerçek + sentetik veride aday kümesi özdeş).
        for idx, pnl, cikis in zip(grup.index, grup["_pnl"], grup["_exit"], strict=True):
            if not (pnl < 0) or pd.isna(cikis):
                continue
            for j, g in girisler:
                if j == int(idx):
                    continue
                if abs((g.date() - cikis.date()).days) <= WASH_SALE_WINDOW_DAYS:
                    adaylar.add(int(idx))
                    break
    return adaylar


def _uzun_vade(giris, cikis) -> bool:
    """IRS: "bir yıldan FAZLA" tutulduysa uzun vade — tutma süresi edinimin ERTESİ günü başlar (Rev. Rul. 66-7), yani
    satış tarihi edinimin takvim yıldönümünden SONRA olmalı. 29 Şubat edinimi: yıldönümü 28 Şubat.

    Tur-128 (BULGU-128-68): eskiden `(çıkış − giriş).days > 365` — artık yılda tam yıldönümünü (366 gün, KISA) uzun,
    366 takvim günü ama daha erken saatteki satışı (.days 365, UZUN) kısa sayıyordu."""
    # Tur-130 (BULGU-130-62, Gemini 3. denetim): Rev. Rul. 66-7 — tutma süresi edinimin ERTESİ günü başlar ve "bir yıldan
    # fazla" o başlangıcın bir yıl sonrasından itibaren dolar. Ayın SON günü edinimde başlangıç bir sonraki ayın 1'idir;
    # takvim yıldönümü kuralı artık-olmayan yılın 28 Şubat ediniminde yanlıştı: başlangıç 1 Mart → uzun vade 1 Mart'ta
    # başlar, 29 Şubat satışı KISA (eskiden uzun). Genel kural: satış ≥ (edinim + 1 gün) + 1 yıl (29 Şubat → 1 Mart).
    from datetime import timedelta as _td
    g, c = giris.date(), cikis.date()
    bas = g + _td(days=1)
    try:
        esik = bas.replace(year=bas.year + 1)
    except ValueError:                 # 29 Şubat + 1 yıl yok → 1 Mart
        esik = bas.replace(year=bas.year + 1, month=3, day=1)
    return c >= esik


def _kaynak_satirlari(df: pd.DataFrame, wash: set[int]) -> list[dict]:
    """Satır sözlükleri + wash bayrağı. Tur-80: `itertuples` sözlükleri `iterrows`unkiyle tip ve
    değer olarak birebir (8× hızlı); test bu yardımcıyı iterrows referansıyla değiştirip kıyaslar."""
    kolonlar = list(df.columns)
    return [{**dict(zip(kolonlar, t, strict=True)), "_wash_candidate": int(idx) in wash}
            for idx, t in zip(df.index, df.itertuples(index=False, name=None), strict=True)]


def _lot_eslestir(df: pd.DataFrame, lot_method: str, wash: set[int]) -> tuple:
    """Olayları eşle; girdi değişmez, eksik edinimin maliyeti uydurulmaz.

    Örtüşme sayısı seçilen yöntemin açık LONG lotlarında, sembol/varlık türü
    başına ölçülür. Opsiyonlar kontrat kimliği olmadığından bu ölçüme girmez.
    `position` ölçümü kendi lotunu kapatır; eski çıktı sırası ve değerleri korunur.
    """
    kaynak = _kaynak_satirlari(df, wash)
    sonuc = []
    olaylar = []
    edinimler: dict[str, list[tuple]] = {}
    tutarsiz: list[dict] = []
    fallback = 0
    for idx, r in enumerate(kaynak):
        option = str(r.get("asset_type", "stock")).lower() == "option"
        short = str(r["side"]).strip().upper() in ("SHORT", "SELL", "-1")
        if lot_method == "position" or option or short:
            sonuc.append(r)
        if option or short:
            # Tur-186 (14Y-7): aynı semboldeki opsiyon / short edinim tarihlerini de fifo/hifo havuzuna kat.
            if not pd.isna(r["_entry"]):
                edinimler.setdefault(str(r["symbol"]), []).append((idx, r["_entry"]))
            fallback += int(option and lot_method != "position")
            continue
        if not pd.isna(r["_entry"]) and not pd.isna(r["_exit"]) and r["_exit"] < r["_entry"]:
            # Pozisyon kipi bu satırı zaten atlar (`cikis < giris`). Olay akışına sokulsaydı çıkışı
            # girişinden ÖNCE başka lotları tüketir, girişi de hiç kapanmayan HAYALET lot olup
            # sonraki satışlara maliyet verirdi. Sessizce de atlanmaz: `unmatched`e gerekçesiyle girer.
            try:
                q_ham = abs(float(r["quantity"]))
            except (TypeError, ValueError):
                q_ham = math.nan
            tutarsiz.append({"symbol": str(r["symbol"]), "time": r["_exit"].isoformat(),
                             "quantity": q_ham if math.isfinite(q_ham) else None,
                             "reason": "CIKIS_GIRISTEN_ONCE"})
            continue
        try:
            qty = abs(Decimal(str(r["quantity"])))
        except (InvalidOperation, TypeError, ValueError):
            continue
        if not qty.is_finite() or qty <= 0:
            continue
        # Her olay kendi tarihi/fiyatıyla doğrulanır: eksik çıkış edinimi silmez;
        # eksik/geç edinim de daha önceki satışa hayalî maliyet sağlayamaz.
        for oncelik, tarih_kol, fiyat_kol in ((0, "_entry", "entry_price"), (1, "_exit", "exit_price")):
            try:
                deger = float(r[fiyat_kol])
            except (TypeError, ValueError):
                continue
            if pd.isna(r[tarih_kol]) or not math.isfinite(deger) or deger < 0:
                continue
            olaylar.append((r[tarih_kol], oncelik, idx, qty, deger))
            if oncelik == 0:
                edinimler.setdefault(str(r["symbol"]), []).append((idx, r[tarih_kol]))

    acik: dict[tuple[str, str], dict[int, dict]] = {}
    overlap = 0
    unmatched = list(tutarsiz) if lot_method != "position" else []
    onceki_zaman = None
    satis_anindaki_sayilar: dict[tuple[str, str], int] = {}
    # Eşit zamanda bütün edinimler önce; kalan eşitlikte CSV sırası belirleyicidir.
    for zaman, oncelik, idx, qty, fiyat in sorted(olaylar):
        if zaman != onceki_zaman:
            satis_anindaki_sayilar.clear()
            onceki_zaman = zaman
        r = kaynak[idx]
        sym = str(r["symbol"])
        anahtar = (sym, str(r.get("asset_type", "stock")).lower())
        lotlar = acik.setdefault(anahtar, {})
        if oncelik == 0:
            lotlar[idx] = {"quantity": qty, "entry_price": fiyat, "_entry": zaman}
            continue
        # Eşzamanlı satışlar aynı edinim-sonrası fotoğrafı ölçer; sayım CSV'deki
        # satış sırasına bağlı değildir. Tüketim ise aşağıda sırayla yapılır.
        overlap += int(satis_anindaki_sayilar.setdefault(anahtar, len(lotlar)) > 1)
        if lot_method == "position":
            lotlar.pop(idx, None)
            continue
        # ponytail: satış başına açık lotlar sıralanır; binlerce eşzamanlı lotta heap kullanılabilir.
        sira = sorted(lotlar, key=lambda i: (
            -lotlar[i]["entry_price"] if lot_method == "hifo" else 0,
            lotlar[i]["_entry"], i,
        ))
        for lot_id in sira:
            lot = lotlar[lot_id]
            miktar = min(qty, lot["quantity"])
            # Tur-130 (BULGU-130-62): yalnız ÜCRET yüzünden zarara geçen satış (fiyat ≥ giriş ama net < 0) da zarardır.
            ucret_payi = (float(r.get("_fees", 0.0) or 0.0) / max(abs(float(r.get("quantity") or 0) or 1.0), 1e-12))
            aday = (fiyat - ucret_payi) < lot["entry_price"] and any(
                diger_id != lot_id
                and abs((giris.date() - zaman.date()).days) <= WASH_SALE_WINDOW_DAYS
                for diger_id, giris in edinimler.get(sym, [])
            )
            toplam = abs(float(r["quantity"])) if r.get("quantity") is not None else 0.0
            pay = float(r.get("_fees", 0.0) or 0.0) * float(miktar) / toplam if toplam > 0 else 0.0
            sonuc.append({**r, **lot, "quantity": miktar, "exit_price": fiyat,
                          "_wash_candidate": aday, "_fees": pay})
            qty -= miktar
            lot["quantity"] -= miktar
            if lot["quantity"] == 0:
                del lotlar[lot_id]
            if qty == 0:
                break
        if qty > 0:
            unmatched.append({"symbol": sym, "time": zaman.isoformat(), "quantity": float(qty)})
    return sonuc, overlap, unmatched, fallback


def build(trades_csv: Path | str | None = None, lot_method: str = "position") -> dict:
    """`trades.csv` → Form 8949 satırları + §1256 kovası + toplamlar.

    Dosya yoksa/boşsa BOŞ sonuç döner (istisna YOK) ve `reason` taşır.
    Geçersiz lot yöntemi veri hatası değil API ihlalidir → ValueError.
    """
    if lot_method not in ("position", "fifo", "hifo"):
        raise ValueError(f"Geçersiz lot_method: {lot_method!r}")
    lot_bilgisi = {"lot_method": lot_method, "n_overlap_dispositions": 0,
                   "unmatched": [], "n_option_position_fallback": 0,
                   "option_position_fallback_reason": None}
    p = Path(trades_csv) if trades_csv is not None else TRADES_CSV
    if not p.exists():
        return {**lot_bilgisi, "rows": [], "section_1256": [], "n": 0, "reason": "DOSYA_YOK"}
    try:
        df = pd.read_csv(p)
    except (OSError, ValueError, pd.errors.ParserError) as e:
        return {**lot_bilgisi, "rows": [], "section_1256": [], "n": 0,
                "reason": f"OKUNAMADI:{type(e).__name__}: {e}"}
    if df.empty:
        return {**lot_bilgisi, "rows": [], "section_1256": [], "n": 0, "reason": "BOS"}

    gerekli = {"symbol", "side", "entry_time", "exit_time", "entry_price",
               "exit_price", "quantity"}
    eksik = gerekli - set(df.columns)
    if eksik:
        return {**lot_bilgisi, "rows": [], "section_1256": [], "n": 0,
                "reason": f"KOLON_EKSIK:{sorted(eksik)}"}

    df = df.copy()
    df["_entry"] = df["entry_time"].map(_parse_ts)
    df["_exit"] = df["exit_time"].map(_parse_ts)
    has_fees = "fees" in df.columns
    if has_fees:
        _f_ser = pd.to_numeric(df["fees"], errors="coerce")
        df["_fees"] = _f_ser.replace([math.inf, -math.inf], 0.0).fillna(0.0).clip(lower=0.0)
    else:
        df["_fees"] = 0.0
    if "realized_pnl" in df.columns:
        df["_pnl"] = pd.to_numeric(df["realized_pnl"], errors="coerce").replace([math.inf, -math.inf], 0.0).fillna(0.0)
    else:
        # Tur-130 (BULGU-130-62): `realized_pnl` kolonu zorunlu değil; yokken K/Z 0 sayılıyor, `position` kipinde HİÇBİR
        # zararlı işlem wash-sale adayı olmuyordu (aynı dosyada `fifo` kipi aday buluyordu). Fiyatlardan kurulur.
        yon = df["side"].astype(str).str.strip().str.upper().isin(["SHORT", "SELL", "-1"]).map({True: -1.0, False: 1.0})
        carpan = df.get("asset_type", pd.Series("stock", index=df.index)).astype(str).str.lower().eq("option") \
            .map({True: 100.0, False: 1.0})
        df["_pnl"] = ((pd.to_numeric(df["exit_price"], errors="coerce") - pd.to_numeric(df["entry_price"], errors="coerce"))
                      * pd.to_numeric(df["quantity"], errors="coerce").abs() * carpan * yon
                      - df["_fees"]).replace([math.inf, -math.inf], 0.0).fillna(0.0)
    wash = _wash_adaylari(df)
    islemler, overlap, unmatched, fallback = _lot_eslestir(df, lot_method, wash)
    lot_bilgisi.update(n_overlap_dispositions=overlap, unmatched=unmatched,
                      n_option_position_fallback=fallback,
                      option_position_fallback_reason="KONTRAT_KIMLIGI_YOK" if fallback else None)

    satirlar: list[dict] = []
    s1256: list[dict] = []
    for r in islemler:
        giris, cikis = r["_entry"], r["_exit"]
        if pd.isna(giris) or pd.isna(cikis) or cikis < giris:
            continue
        try:
            qty = abs(float(r["quantity"]))
            ep = float(r["entry_price"])
            xp = float(r["exit_price"])
        except (TypeError, ValueError):
            continue
        if qty <= 0 or ep < 0 or xp < 0 or not all(math.isfinite(v) for v in (qty, ep, xp)):
            continue
        option = str(r.get("asset_type", "stock")).lower() == "option"
        multiplier = 100 if option else 1
        short = str(r["side"]).strip().upper() in ("SHORT", "SELL", "-1")
        # §1233: açığa satış HER ZAMAN kısa vadeli (tutma süresine BAKILMAZ).
        # Tur-130 (BULGU-130-62): saat farkından aşağı yuvarlanıyordu (01-01 15:00 → ertesi yıl 01-02 10:00 = 365 gün,
        # ama Part II/uzun) — Form 8949 tutma günü TAKVİM günüdür.
        gun = (cikis.date() - giris.date()).days
        uzun = (not short) and _uzun_vade(giris, cikis)
        # Short'ta satış ÖNCE olur: hasılat girişten, maliyet çıkıştan.
        hasilat = (ep if short else xp) * qty * multiplier
        maliyet = (xp if short else ep) * qty * multiplier
        # Tur-127 (BULGU-127-35): komisyon/ücret maliyet esasına girer (IRS: alım ücreti esası artırır, satış ücreti
        # hasılatı azaltır — net etki aynı). Eskiden hiç girmiyordu → opsiyonda Form 8949 K/Z'si trades.csv'nin
        # `realized_pnl`'inden kontrat başı ücret kadar iyimserdi. Kaynak defterin AÇIK `fees` kolonudur (gidiş-dönüş
        # toplamı, `cost_summary`); türetilmez (bozuk bir realized_pnl'den 'ücret' uydurmamak için). Yalnız satır
        # bir POZİSYONUN kendisiyken (lot bölünmemiş) uygulanır; kolon yoksa eski davranış.
        # Tur-128 (BULGU-128-68): lot kiplerinde (fifo/hifo) ücret satır başına `_lot_eslestir`'in bölüştürdüğü
        # paydır (satış pozisyonunun gidiş-dönüş ücreti × eşleşen miktar / satış miktarı) → artık o kiplerde de girer.
        if has_fees:
            ucret = float(r.get("_fees", 0.0))
            if math.isfinite(ucret) and ucret > 0.0:
                maliyet += ucret
        kayit = {
            "description": f"{qty:g} {'sh.' if str(r.get('asset_type', 'stock')).lower() == 'stock' else 'ct.'} {r['symbol']}",
            # Tur-202 (BULGU-202-14): açığa satışta edinme tarihi, kapatmak için teslim edilen hissenin ALINDIĞI gündür
            # (Form 8949 yönergesi, sütun b); açılış tarihi yazılınca >1 yıl süren short uzun vadeli görünüyordu.
            "date_acquired": (cikis if short else giris).date().isoformat(),
            "date_sold": cikis.date().isoformat(),
            "proceeds": round(hasilat, 2),
            "cost_basis": round(maliyet, 2),
            "adjustment_code": "",
            "adjustment_amount": 0.0,
            "gain_loss": round(hasilat - maliyet, 2),
            "part": "II (uzun vade)" if uzun else "I (kısa vade)",
            "symbol": str(r["symbol"]),
            "side": "SHORT" if short else "LONG",
            "holding_days": int(gun),
            "virtual": True,
            "wash_sale_candidate": r["_wash_candidate"],
        }
        if option and settlement_style(str(r["symbol"])).get("tax_1256"):
            kayit["part"] = "FORM 6781 (§1256 · 60/40) — 8949'A GİRMEZ"
            # Tur-134 (BULGU-134-Y35, Gemini 7. denetim): §1256 kontratları piyasaya göre değerlenir, wash-sale kuralı
            # UYGULANMAZ (Tur-58) — satır yine aday işaretliyordu; `ozetle` saymıyor, `/api/reports/tax-8949` sayıyordu
            # (aynı sette 0 ↔ 1). Satır düzeyinde de aday değildir.
            kayit["wash_sale_candidate"] = False
            s1256.append(kayit)
        else:
            satirlar.append(kayit)

    sonuc = {**lot_bilgisi, **ozetle(satirlar, s1256), "reason": None}
    sonuc["defter_mutabakati"] = _mutabakat(df, sonuc) if "realized_pnl" in df.columns else None
    sonuc["cift_kapanis"] = cift_kapanislar(df)   # Tur-188 (BULGU-188-7): uyarı; toplamlar değişmez
    sonuc["ikinci_kapanis"] = ikinci_kapanislar(df)   # Tur-198 (N2b): uyarı; toplamlar değişmez
    return sonuc


CIFT_KAPANIS_ANAHTARI = ("symbol", "side", "entry_time", "quantity", "exit_price")


def cift_kapanislar(df: pd.DataFrame) -> dict:
    """Tur-188 (BULGU-188-7, N2): AYNI kapanışın defterde birden çok satırı (iki kayıtçı süreç aynı pozisyonu ayrı ayrı
    kapatmış: 17.07, 27.08, 10.09, 14.09, 17.09 — kök neden Tur-106 `data/main.lock` ile kapandı). Anahtar: sembol +
    yön + giriş zamanı + adet + çıkış fiyatı (aynı girişin aynı adet ve AYNI fiyatla iki ayrı kapanışı fiilen
    imkânsız). Döner: {"n": fazla satır, "pnl": o satırların realized_pnl toplamı, "ornek": ilk 5}. SİLMEZ ve
    toplamları DEĞİŞTİRMEZ — tekilleştirme operatör kararıdır; rapor ve özet yalnız uyarır."""
    if df is None or df.empty or not set(CIFT_KAPANIS_ANAHTARI) <= set(df.columns):
        return {"n": 0, "pnl": 0.0, "ornek": []}
    anahtar = list(CIFT_KAPANIS_ANAHTARI)
    fazla = df[df.duplicated(anahtar, keep="first")]
    pnl = 0.0
    if "realized_pnl" in fazla.columns and len(fazla):
        s = pd.to_numeric(fazla["realized_pnl"], errors="coerce")
        pnl = round(float(s[s.abs() < float("inf")].sum()), 2)
    ornek = [f"{r.symbol} {str(r.entry_time)[:19]} ×{r.quantity}" for r in fazla.head(5).itertuples()]
    return {"n": int(len(fazla)), "pnl": pnl, "ornek": ornek}


IKINCI_KAPANIS_ANAHTARI = ("symbol", "side", "entry_time", "quantity")


def ikinci_kapanislar(df: pd.DataFrame) -> dict:
    """Tur-198 (N2b): AYNI girişin FARKLI zaman/fiyatla ikinci kapanışı — `cift_kapanislar`ın göremediği sınıf (orada çıkış
    fiyatı da anahtardadır). Bir pozisyon bir kez kapanır; aynı (sembol, yön, giriş zamanı, adet) için ilk kapanıştan
    SONRAKİ satırlar, pozisyonun eski bir kopyasını tutan ikinci kayıtçının kapanışıdır (17.07 sabahı, 14–16.09; kök neden
    Tur-106 `data/main.lock`). Çift kapanış satırları burada SAYILMAZ (onlar `cift_kapanislar`dadır). Döner: {"n": fazla
    satır, "grup", "pnl": sonraki kapanışların realized_pnl toplamı, "ornek"}. SİLMEZ ve toplamları DEĞİŞTİRMEZ."""
    if df is None or df.empty or not set(IKINCI_KAPANIS_ANAHTARI) <= set(df.columns) or "exit_time" not in df.columns:
        return {"n": 0, "grup": 0, "pnl": 0.0, "ornek": []}
    anahtar = list(IKINCI_KAPANIS_ANAHTARI)
    tekil = df[~df.duplicated(list(CIFT_KAPANIS_ANAHTARI), keep="first")] if set(CIFT_KAPANIS_ANAHTARI) <= set(df.columns) \
        else df
    sirali = tekil.assign(_cikis=pd.to_datetime(tekil["exit_time"], errors="coerce", format="mixed", utc=True)).sort_values(
        anahtar + ["_cikis"], kind="stable")
    fazla = sirali[sirali.duplicated(anahtar, keep="first")]
    pnl = 0.0
    if "realized_pnl" in fazla.columns and len(fazla):
        s = pd.to_numeric(fazla["realized_pnl"], errors="coerce")
        pnl = round(float(s[s.abs() < float("inf")].sum()), 2)
    ornek = [f"{r.symbol} {str(r.entry_time)[:19]} ×{r.quantity}" for r in fazla.head(5).itertuples()]
    return {"n": int(len(fazla)), "grup": int(fazla.groupby(anahtar, dropna=False).ngroups) if len(fazla) else 0, "pnl": pnl,
            "ornek": ornek}


def _mutabakat(df: pd.DataFrame, sonuc: dict) -> dict:
    """Tur-153 (BULGU-153-1): Form 8949 toplamı ↔ defterin `realized_pnl` toplamı (aynı geçerli satırlar).

    8949 satırları fiyat × adetten yeniden kurulur; defter yuvarlanmamış dolumdan yazar. 2026-12-06 öncesi `trades.csv`
    fiyatları 4 ondalıktı → satır başına 1,46 $'a varan sapma (toplam 2,99 $). Fark sessizce yutulmaz: raporda durur.
    Lot kiplerinde eşleşmeyen satış (`unmatched`) da farka girer."""
    ent = pd.to_numeric(df["entry_price"], errors="coerce")
    ext = pd.to_numeric(df["exit_price"], errors="coerce")
    q = pd.to_numeric(df["quantity"], errors="coerce").abs()
    # Tur-157 (BULGU-157-O3, Gemini 9. nesil): `build()` sonlu olmayan fiyat/adet satırını atlarken bu kıyas yalnız `.notna()`
    # bakıyordu → inf fiyatlı satır rapordan elenip mutabakata giriyor (fark −500), inf PnL farkı −inf yapıyordu. Aynı
    # geçerlilik + PnL'si sonlu satırlar; PnL'si EKSİK (boş) satır sayısı ayrıca raporlanır (sessizce 0 sayılmaz).
    kaynak_pnl = df["realized_pnl"] if "realized_pnl" in df.columns else df["_pnl"]
    _pnl_s = pd.to_numeric(kaynak_pnl, errors="coerce")
    gecerli = (df["_entry"].notna() & df["_exit"].notna() & ent.notna() & ext.notna() & (q > 0)
               & (ent >= 0) & (ext >= 0)
               & (ent.abs() < float("inf")) & (ext.abs() < float("inf")) & (q < float("inf")))
    sonlu_pnl = _pnl_s.notna() & (_pnl_s.abs() < float("inf"))
    pnl_eksik = int((gecerli & ~sonlu_pnl).sum())
    gecerli &= sonlu_pnl
    gecerli &= pd.Series([bool(c >= g) if gecerli_i else False for g, c, gecerli_i
                          in zip(df["_entry"], df["_exit"], gecerli, strict=True)], index=df.index)
    defter = round(float(_pnl_s.loc[gecerli].sum()), 2)
    rapor = round(float(sonuc.get("total", 0.0)) + float(sonuc.get("total_1256", 0.0)), 2)
    sonuc_m = {"defter_realized_pnl": defter, "rapor_toplami": rapor, "fark": round(rapor - defter, 2),
               "kapsam": "tum_defter"}
    if pnl_eksik:
        sonuc_m["pnl_eksik_satir"] = pnl_eksik
    return sonuc_m   # yıl süzgecinden bağımsız (uç süzgeçte toplamları yeniden hesaplar, bunu değil)


def ozetle(satirlar: list[dict], s1256: list[dict]) -> dict:
    """Satırlardan sayım + toplamlar. Tur-127 (BULGU-127-35): `--year` süzgeci satırları süzüp toplamları
    süzülmemiş HAM listeden bırakıyordu (ekrandaki "TOPLAM" o yılın değildi) → süzgeçten sonra yeniden çağrılır."""
    def _top(rs: list[dict], part_onek: str | None = None) -> float:
        return round(sum(x["gain_loss"] for x in rs
                         if part_onek is None or x["part"].startswith(part_onek)), 2)

    return {
        "rows": satirlar,
        "section_1256": s1256,
        "n": len(satirlar),
        "n_1256": len(s1256),
        "n_wash_candidates": sum(1 for x in satirlar if x["wash_sale_candidate"]),
        "short_term_total": _top(satirlar, "I "),
        "long_term_total": _top(satirlar, "II"),
        "total": _top(satirlar),
        "total_1256": _top(s1256),
    }


_FORMUL_ONEKI = ("=", "+", "-", "@", "\t", "\r")


def csv_guvenli(satir: dict) -> dict:
    """Tur-134 (BULGU-134-Y35, Gemini 7. denetim): elektronik tablo FORMÜL ENJEKSİYONU (OWASP CSV injection). Excel
    BOM'lu CSV'de `=`, `+`, `-`, `@`, sekme ya da CR ile başlayan METİN hücresi formül olarak yürütülür (`=1+1`,
    `=HYPERLINK(...)`). Metin hücresinin başına `'` eklenir; sayılar (negatif kazanç dahil) dokunulmaz."""
    # Tur-135 (Gemini 8. denetim notu): baştaki boşluk/satır sonundan SONRA gelen formül (`" =1+1"`, `"\n=1+1"`) de
    # bazı tablo uygulamalarında yürütülür → baştaki boşluk atılıp yeniden bakılır; `\n` de önek sayılır.
    return {k: ("'" + v if isinstance(v, str) and (v.startswith((*_FORMUL_ONEKI, "\n"))
                                                   or v.lstrip().startswith(_FORMUL_ONEKI)) else v)
            for k, v in satir.items()}


def write_csv(result: dict, out_path: Path | str) -> Path | None:
    """Form 8949 satırlarını CSV'ye yaz. §1256 satırları AYRI dosyaya (`*_6781.csv`)."""
    out = Path(out_path)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FORM_8949_COLS)
            w.writeheader()
            w.writerows(csv_guvenli(r) for r in result["rows"])
        if result.get("section_1256"):
            alt = out.with_name(out.stem + "_6781" + out.suffix)
            with open(alt, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FORM_8949_COLS)
                w.writeheader()
                w.writerows(csv_guvenli(r) for r in result["section_1256"])
    except OSError as e:
        logger.warning(f"[vergi] yazılamadı: {e}")
        return None
    return out


def _cli() -> None:                              # pragma: no cover - operatör aracı
    ensure_utf8_stdout()
    ap = argparse.ArgumentParser(description="IRS Form 8949 dökümü (sanal işlemler)")
    ap.add_argument("--trades", default=str(TRADES_CSV))
    ap.add_argument("--out", default=str(Path(DATA_DIR) / "form_8949.csv"))
    ap.add_argument("--year", type=int, default=None, help="yalnız bu yılın kapanışları")
    ap.add_argument("--lot-method", choices=("position", "fifo", "hifo"), default="position")
    a = ap.parse_args()
    r = build(a.trades, lot_method=a.lot_method)
    if r["reason"]:
        print(f"Döküm üretilemedi: {r['reason']}")
        return
    if a.year is not None:
        ek = f"{a.year}-"
        r.update(ozetle([x for x in r["rows"] if x["date_sold"].startswith(ek)],
                        [x for x in r["section_1256"] if x["date_sold"].startswith(ek)]))
    yol = write_csv(r, a.out)
    print(f"Form 8949: {r['n']} satır → {yol}")
    print(f"  Lot yöntemi        : {r['lot_method']}")
    print(f"  Örtüşen satış      : {r['n_overlap_dispositions']}")
    print(f"  Kısa vade (Part I) : {r['short_term_total']:+,.2f} $")
    print(f"  Uzun vade (Part II): {r['long_term_total']:+,.2f} $")
    print(f"  TOPLAM             : {r['total']:+,.2f} $")
    if r["section_1256"]:
        print(f"  §1256 (Form 6781)  : {len(r['section_1256'])} satır, "
              f"{r['total_1256']:+,.2f} $ — 8949'a GİRMEZ")
    if r["n_wash_candidates"]:
        print(f"  Wash-sale ADAYI    : {r['n_wash_candidates']} satır "
              f"(düzeltme HESAPLANMADI — modül docstring'ine bak)")
    m = r.get("defter_mutabakati") or {}
    if m and abs(float(m.get("fark") or 0.0)) >= 0.01:
        print(f"  Defter mutabakatı  : rapor − realized_pnl = {m['fark']:+,.2f} $ (fiyatlardan yeniden kurma; "
              "2026-12-06 öncesi satırlar 4 ondalık — Tur-153)")
    ck = r.get("cift_kapanis") or {}
    if ck.get("n"):
        print(f"  ÇİFT KAPANIŞ       : defterde aynı kapanışın {ck['n']} fazladan satırı var "
              f"({ck['pnl']:+,.2f} $ iki kez sayılmış) — bu dökümde DE iki kez; tekilleştirme operatör kararı "
              f"(ilk: {', '.join(ck['ornek'][:3])})")
    ik = r.get("ikinci_kapanis") or {}
    if ik.get("n"):
        print(f"  İKİNCİ KAPANIŞ     : {ik['grup']} girişin ilk kapanıştan sonra {ik['n']} kapanışı daha var "
              f"({ik['pnl']:+,.2f} $) — bu dökümde DAHİL; tekilleştirme operatör kararı "
              f"(ilk: {', '.join(ik['ornek'][:3])})")
    print("  UYARI: işlemler SANALDIR; bu bir beyan değil bir şablondur.")


if __name__ == "__main__":                       # pragma: no cover
    _cli()
