"""Önbellek DOSYA YOLU güvenliği — dış girdiden gelen ad bir yol bileşeni olmadan önce doğrulanır.

Tur-131 (BULGU-131-K5, Gemini 4. denetim): altı veri modülü (`insider` · `event_calendar` · `iv_history` ·
`fred_data` · `alpaca_history` · `dolt_options`) sembol/seri/tablo adını DOĞRUDAN dosya yoluna birleştiriyordu.
`/api/intel/symbol?symbol=../ai_learning_state` → `INSIDER_DIR / "../AI_LEARNING_STATE.json"`; Windows dosya sistemi
büyük/küçük harf duyarsız olduğu için bu `data/ai_learning_state.json`un (öğrenme durumu) ÜSTÜNE yazmaktır.
Tur-130 `sentiment.py`/`llm_event.py`yi kapatmıştı; aynı sınıf kardeş modüllerde açıktı (Tur-47 kuralı).

Sözleşme: geçersiz ad `ValueError` atar (sessizce "temizleyip" BAŞKA bir dosyaya yazmak, iki farklı girdiyi aynı
önbelleğe düşürürdü). `re.fullmatch` kullanılır — `^…$` + `match` sondaki "\\n"yi kabul eder.
"""

from __future__ import annotations

import re

# İlk karakter harf/rakam → "." / ".." / "-x" bir yol bileşeni olamaz. Gövde: harf · rakam · "." · "-"
# (BRK.B / BRK-B). 15 karakter: borsa sembolleri ≤ 6, mevcut önbelleklerin en uzunu 11 ("ZZZZINVALID").
_SEMBOL_RE = re.compile(r"[A-Z0-9][A-Z0-9.\-]{0,14}")
# Kripto çifti (BTC/USD) yalnız `alpaca_history`de geçerlidir; "/" orada "_"ye çevrilir. Gemini ikinci incelemesi:
# eski desen "A/../../X"i kabul edip güvenliği çağıranın `replace`ine bırakıyordu → EN FAZLA BİR "/", iki yanı
# sembol gövdesi. Windows aygıt adları (CON/PRN…) bilerek REDDEDİLMEZ: bu Windows 11'de `CON.json` normal dosya
# olarak oluşuyor (ölçüldü) ve CON/PRN gerçek borsa sembolleridir.
# Tur-135 (BULGU-135-8M8, Gemini 8. denetim; 2026-12-05 bu makinede yeniden ÖLÇÜLDÜ): CON/PRN/AUX/COM1/LPT1/CONIN$
# çıplak adla da normal dosya/dizin oluşturuyor; YALNIZ çıplak `NUL` (ve `NUL.`) veriyi sessizce yutuyor (okuma '')
# ve dizin olarak kullanılamıyor. Sondaki nokta Windows'ta silinir (`FOO.` ile `FOO` aynı dosya) → ikisi reddedilir.
_SEMBOL_SLASH_RE = re.compile(r"[A-Z0-9][A-Z0-9.\-]{0,9}(?:/[A-Z0-9][A-Z0-9.\-]{0,9})?")


def guvenli_sembol(symbol: object, *, slash: bool = False) -> str:
    """Sembolü BÜYÜK harfe çevirip doğrular; geçersizse `ValueError`.

    Geçerli her sembol için dönüş `str(symbol).upper()` ile AYNIDIR (mevcut önbellek adları değişmez)."""
    s = str(symbol).upper()
    if ".." in s or not (_SEMBOL_SLASH_RE if slash else _SEMBOL_RE).fullmatch(s):
        raise ValueError(f"geçersiz sembol (önbellek yolu): {symbol!r}")
    if any(p == "NUL" or p.endswith(".") for p in s.split("/")):
        raise ValueError(f"geçersiz sembol (Windows aygıt adı / sondaki nokta): {symbol!r}")
    return s


def guvenli_ad(deger: object, desen: re.Pattern[str], tur: str) -> str:
    """`desen` ile TAM eşleşen adı döndürür; aksi `ValueError` (`tur` mesajda görünür)."""
    s = str(deger)
    if not desen.fullmatch(s):
        raise ValueError(f"geçersiz {tur} (önbellek yolu): {deger!r}")
    return s
