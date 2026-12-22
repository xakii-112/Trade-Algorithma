"""
daily_summary.py — Günlük sistem-sağlığı ÖZETİ (FAZ AI-4). Karar VERMEZ, ÖZETLER.

Ne yapar: data/forward_eval/history.csv'nin son iki satırından verdikt + çözülen-delta,
varsa hazır gate_sim/coverage json'ları, hub/kayıtçı servis sağlığı (socket connect) ve
bugünkü canlı özellik-logu satır sayısını 5-8 satırlık Türkçe metne çevirir. Verdikt
etiketleri AYNEN alıntılanır ("NO_EDGE" vb.); kenar İDDİASI eklenmez (ACI DERS #3/#4).

Tasarım: build_summary SAF (dict → str, IO yok) · collect() tüm IO'yu toplar · main() CLI.
prediction_tracker İMPORT EDİLMEZ (execution katmanına bağımlılık yok): gate_sim/coverage
yalnız data/forward_eval/ altındaki HAZIR json'lardan okunur; yoksa "veri yok" denir.

Kullanım:
    python -m nihai.notifier.daily_summary            # stdout + data/daily_summary_last.txt
    python -m nihai.notifier.daily_summary --send     # + Telegram (token yoksa not düşer)
    python -m nihai.notifier.daily_summary --llm      # + LLM akıcılaştırma (HER hatada
                                                      #   deterministik metne düşer)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import socket
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

from loguru import logger

from nihai.atomic_io import atomic_write_text
from nihai.config import DATA_DIR

# Modül-düzeyi yollar: testler monkeypatch'ler (prediction_tracker.FEATS_LOG deseni).
HISTORY_CSV = DATA_DIR / "forward_eval" / "history.csv"
GATE_SIM_JSON = DATA_DIR / "forward_eval" / "gate_sim.json"
COVERAGE_JSON = DATA_DIR / "forward_eval" / "coverage.json"
SHADOW_PROMOTE_JSON = DATA_DIR / "forward_eval" / "shadow_promote.json"
FEATS_LOG = DATA_DIR / "live_features_log.csv"
SUMMARY_TXT = DATA_DIR / "daily_summary_last.txt"
# Tur-150 (BULGU-150-1): üç ön-kayıtlı ileri sınama — (ad, defter, kilit, rapor klasörü). Kripto ve σ_ML21 kilitlendikten
# (2026-09-25/27) sonra `guncelle` hiç koşulmamıştı (defter dosyası yok) ve bunu hiçbir yüzey söylemiyordu.
_KOK = Path(__file__).resolve().parents[2]
ILERI_SINAMALAR: tuple[tuple[str, Path, Path, Path], ...] = (
    ("quant", DATA_DIR / "ileri_quant_portfoy" / "defter.csv", _KOK / "research" / "ileri_quant_portfoy_kilit.json",
     DATA_DIR / "ileri_quant_portfoy"),
    ("kripto", DATA_DIR / "ileri_kripto_yaris" / "defter.csv", _KOK / "research" / "ileri_kripto_yaris_kilit.json",
     DATA_DIR / "ileri_kripto_yaris"),
    ("σ_ML21", DATA_DIR / "ileri_sigma_ml21" / "defter_getiri.csv", _KOK / "research" / "ileri_sigma_ml21_kilit.json",
     DATA_DIR / "ileri_sigma_ml21"),
)
ILERI_GECIKME_GUN = 8      # haftalık güncellemenin payı: defterin son günü bundan eskiyse "güncellenmiyor"

def _env_port(ad: str, varsayilan: int) -> int:
    raw = os.getenv(ad)
    if raw is None or not raw.strip():
        return varsayilan
    try:
        v = int(raw.strip())
    except ValueError:
        return varsayilan
    return v if 1 <= v <= 65535 else varsayilan


# Servis sağlığı: hub (`nihai.data.hub_server`, proje-ac/gözcü) + kayıtçı (web pano/kayıt süreci).
SERVICE_PORTS: dict[str, int] = {
    "hub": _env_port("HUB_PORT", 8799),
    "kayitci": _env_port("WEB_PORT", 8765),
}


# ---------------------------------------------------------------------------
# Küçük savunmacı çeviriciler (history.csv alanları string gelir; boş/bozuk → None)
# ---------------------------------------------------------------------------
def _f(x: object) -> float | None:
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None  # NaN/±inf → None (Tur-130, BULGU-130-55: _i("inf") OverflowError)


def _i(x: object) -> int | None:
    v = _f(x)
    return int(v) if v is not None else None


# Yan rapor bu kadar günden eskiyse özet BAYAT olduğunu söyler (B-1'in devamı: dosyanın
# VARLIĞI tazeliğini garanti etmez; üretici görev ölürse özet eski verdikti taze sanardı).
STALE_DAYS = 2


def _bayatlik(rapor: dict, today: str) -> str:
    """gate_sim/coverage json'unun yaşı için kısa ek: taze/bilinmeyen → "", bayat → " (N gün önce)"."""
    damga = str(rapor.get("generated_at") or "")[:10]
    if not damga:
        return " (yaş bilinmiyor)"
    try:
        yas = (date.fromisoformat(today) - date.fromisoformat(damga)).days
    except ValueError:
        return " (yaş bilinmiyor)"
    return f" (BAYAT: {yas} gün önce)" if yas >= STALE_DAYS else ""


def _kaynak_yasi(rapor: dict | None, today: str) -> str:
    """Tur-143 (BULGU-143-2): yan raporun İÇİNDEKİ verinin yaşı (`kaynak_son_satir`). Rapor her gece taze üretilse de
    pwin kaynağı haftalardır yazılmıyorsa sayılar o güne aittir → " (pwin kaynağı son satır G — N gün önce)"."""
    if not rapor:
        return ""
    son = str(rapor.get("kaynak_son_satir") or "")[:10]
    if not son:
        return ""
    try:
        yas = (date.fromisoformat(today) - date.fromisoformat(son)).days
    except ValueError:
        return ""
    return f" (pwin kaynağı son satır {son} — {yas} gün önce)" if yas >= STALE_DAYS else ""


def _kapsam_disi_on(data: dict) -> str:
    """Tur-198 (R6): aktif strateji quant ise pwin sayıları KAPSAM DIŞI bir dönemden (TA) kalmadır — güncel ölçüm gibi
    okunmasın. Meta kapı quant adayına p_win yazmaz (BULGU-97-4); döngü bozuk değil, bu stratejide yok."""
    s = data.get("aktif_strateji")
    if not s:
        return ""
    from nihai.config import META_KAPSAM_DISI
    return f"KAPSAM DIŞI (aktif strateji {s}; meta kapı TA adaylarına özgü, son değerler TA döneminden) · " \
        if META_KAPSAM_DISI(str(s)) else ""


def _eski_yuzeyler(yuz: dict, havuz_son: object) -> list[str]:
    """Gölge terfi yüzeylerinden son günü havuzun son gününden `STALE_DAYS`+ geride kalanlar: ["ad G", …]."""
    try:
        ref = date.fromisoformat(str(havuz_son or "")[:10])
    except ValueError:
        return []
    out: list[str] = []
    for k, s_ in sorted(yuz.items()):
        try:
            son = date.fromisoformat(str((s_ or {}).get("son_gun") or "")[:10])
        except ValueError:
            continue
        if (ref - son).days >= STALE_DAYS:
            out.append(f"{(s_ or {}).get('name') or k} {son.isoformat()}")
    return out


def _bulunma_eki(n: int) -> str:
    """'son 3 günün N…' için iyelik + bulunma eki: sıfırında, birinde, ikisinde, üçünde … (son basamağa göre)."""
    return {0: "ında", 1: "inde", 2: "sinde", 3: "ünde", 4: "ünde", 5: "inde", 6: "sında", 7: "sinde",
            8: "inde", 9: "unda"}[abs(int(n)) % 10]


# ---------------------------------------------------------------------------
# Saf çekirdek — collect() çıktısını (veya testte sahte dict'i) metne çevirir
# ---------------------------------------------------------------------------
def build_summary(data: dict) -> str:
    """Toplanmış girdilerden 5-8 satırlık Türkçe özet (SAF; IO/ağ yok).

    Sözleşme: verdikt AYNEN alıntılanır, çözülen delta (+N) gösterilir, servis durumu
    AÇIK/KAPALI yazılır, hiçbir satır kenar İDDİASI taşımaz."""
    lines: list[str] = []
    today = str(data.get("today") or datetime.now().strftime("%Y-%m-%d"))
    lines.append(f"Günlük sistem özeti — {today}")

    svc = data.get("services") or {}
    _d = "AÇIK" if svc.get("hub") else "KAPALI"
    _k = "AÇIK" if svc.get("kayitci") else "KAPALI"
    lines.append(f"Servisler: hub {_d} · kayıtçı {_k}")
    rf = data.get("risk_frenleri") or {}
    if rf.get("canli") and rf.get("kapali"):
        _toplam = rf.get("toplam", 4)
        _sonuc = ("yeni girişi durduracak fren yok" if len(rf["kapali"]) >= _toplam
                  else "bu frenler kapalı; diğer yeni-giriş frenleri açık")      # Tur-157 (BULGU-157-O1)
        lines.append(f"Risk frenleri: KAPALI {len(rf['kapali'])}/{_toplam} ({', '.join(rf['kapali'])}) — {_sonuc}")
    ileri = _ileri_satiri(data.get("ileri_sinamalar"), today)
    if ileri:
        lines.append(ileri)
    ck = data.get("cift_kapanis") or {}
    if ck.get("n"):
        lines.append(f"Defter: {ck['n']} çift kapanış satırı ({(_f(ck.get('pnl')) or 0.0):+,.0f} $ iki kez sayılmış) "
                     "— performans/vergi toplamları bunları İÇERİR; tekilleştirme operatör kararı")
    ik = data.get("ikinci_kapanis") or {}
    if ik.get("n"):                                                         # Tur-198 (N2b)
        lines.append(f"Defter: {ik['n']} ikinci kapanış (aynı giriş, sonraki saat; {(_f(ik.get('pnl')) or 0.0):+,.0f} $) "
                     "— toplamlar bunları İÇERİR; tekilleştirme operatör kararı")
    cu = data.get("config_uyarilari") or []
    if cu:
        lines.append(f"Yapılandırma uyarısı ({len(cu)}): " + " · ".join(str(w)[:90] for w in cu))

    last = data.get("history_last")
    prev = data.get("history_prev")
    if last:
        verdict = str(last.get("verdict") or "?").strip()
        resolved = _i(last.get("resolved"))
        delta = ""
        prev_res = _i(prev.get("resolved")) if prev else None
        if resolved is not None and prev_res is not None:
            delta = f" ({resolved - prev_res:+d})"
        parts = [f'Forward: verdikt "{verdict}"']
        if resolved is not None:
            parts.append(f"çözülen {resolved}{delta}")
        hit = _f(last.get("hit_rate"))
        if hit is not None:
            parts.append(f"isabet %{hit * 100:.1f}")
        ret = _f(last.get("avg_signed_ret_pct"))
        if ret is not None:
            parts.append(f"ort. işaretli getiri %{ret:.3f}")
        lines.append(" | ".join(parts))
        cal = [f"{lbl} {v:.3f}"
               for k, lbl in (("auc_pwin", "AUC(pwin)"), ("brier_pwin", "Brier"), ("ece_pwin", "ECE"))
               if (v := _f(last.get(k))) is not None]
        if cal:
            lines.append("Kalibrasyon: " + _kapsam_disi_on(data) + " · ".join(cal)
                         + _kaynak_yasi(data.get("gate_sim"), today))
    else:
        lines.append("Forward: veri yok (history.csv bulunamadı/boş).")

    gs = data.get("gate_sim")
    if gs:
        label = str(gs.get("label") or gs.get("verdict") or "?")
        up = gs.get("uplift_pp")
        tail = (f" (uplift {up:+.3f}pp)"
                if isinstance(up, int | float) and not isinstance(up, bool) and math.isfinite(up) else "")
        lines.append(f'Meta-kapı canlı sim: {_kapsam_disi_on(data)}"{label}"{tail}{_bayatlik(gs, today)}'
                     f'{_kaynak_yasi(gs, today)}')
    else:
        lines.append("Meta-kapı canlı sim: veri yok.")

    cov = data.get("coverage")
    if cov:
        tot, res, pen = _i(cov.get("total")), _i(cov.get("resolved")), _i(cov.get("pending"))
        lines.append(f"Kapsama: toplam {tot if tot is not None else '?'} · "
                     f"çözülen {res if res is not None else '?'} · "
                     f"bekleyen {pen if pen is not None else '?'}")

    sp = data.get("shadow_promote")
    if sp:
        yuz = sp.get("surfaces") or {}
        sayim: dict[str, int] = {}
        for s_ in yuz.values():
            lbl = str(s_.get("label") or "?")
            sayim[lbl] = sayim.get(lbl, 0) + 1
        terfi = [str((yuz.get(k) or {}).get("name") or k) for k in (sp.get("promote") or [])]
        ozet = " · ".join(f"{k} {v}" for k, v in sorted(sayim.items()))
        lines.append(f"Gölge terfi ({len(yuz)} yüzey): {ozet}{_bayatlik(sp, today)}")
        # TERFİ EDİLEBİLİR satırı kanıt kapısını GEÇEN yüzeyi adıyla söyler; boşsa
        # "yok" DENİR (sessizce atlanmaz — okunmayan bir kapı kapı değildir, Tur-38).
        lines.append("  → terfiye hazır: " + (", ".join(terfi) if terfi else "YOK (hepsi gölgede)"))
        # Tur-145 (BULGU-145-1): yüzeylerin bir kısmı haftalardır veri almıyor (pwin/neural/ai_* 2026-09-24); etiketleri o
        # güne aittir. Havuzun son gününden STALE_DAYS+ geride kalan yüzeyler adıyla ve son günüyle yazılır.
        eski = _eski_yuzeyler(yuz, sp.get("son_gun"))
        if eski:
            lines.append("  → eski veriden (son seans günü): " + ", ".join(eski))
    else:
        lines.append("Gölge terfi: veri yok (research.forward_harness koşmadı).")

    zs_satiri = data.get("zaman_sozlesmesi")
    if zs_satiri:
        lines.append(str(zs_satiri))

    feats = data.get("live_features_today")
    if feats is None:
        lines.append("Canlı özellik logu: dosya yok / bugünkü satır bilgisi yok.")
    else:
        gun = data.get("live_features_day")     # BULGU-106-36: sayım son SEANSA ait (yerel bugün olmayabilir)
        etiket = "bugün" if not gun or gun == today else f"son seans ({gun})"
        lines.append(f"Canlı özellik logu: {etiket} +{int(feats)} satır.")

    lines.append("Not: Bu özet karar vermez ve kenar iddiası içermez (ACI DERS #3/#4).")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# IO katmanı
# ---------------------------------------------------------------------------
def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    """127.0.0.1:port'a TCP connect denemesi — dinleyen süreç var mı? (0.5s tavan)."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _tail_history(path: Path) -> tuple[dict | None, dict | None]:
    """history.csv'nin (son, önceki) satırları; dosya yok/boş/bozuk → zarif (None, None)."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
    except (OSError, csv.Error, UnicodeError, ValueError):
        return None, None
    if not rows:
        return None, None
    last = dict(rows[-1])
    prev = dict(rows[-2]) if len(rows) >= 2 else None
    return last, prev


def _read_json(path: Path) -> dict | None:
    """Varsa hazır json raporu oku (gate_sim/coverage); yok/bozuk → None ('veri yok')."""
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _live_rows_today(path: Path, esik: str) -> int | None:
    """live_features_log.csv'de logged_at'ı `esik`ten ÖNCE OLMAYAN satır sayısı; dosya yoksa None.

    logged_at = datetime.now().isoformat(timespec='seconds') (prediction_tracker) → yerel, saat dilimsiz ISO;
    `esik` aynı biçimde (tarih ya da tarih-saat) → sözlük sırası zaman sırasıdır (`reasoner.seans_esigi`)."""
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8-sig", newline="") as fh:
            return sum(1 for r in csv.DictReader(fh)
                       if str(r.get("logged_at") or "")[:len(esik)] >= esik)
    except (OSError, csv.Error, UnicodeError, ValueError):
        return None


def _config_uyarilari() -> list[str] | None:
    """Tur-148 (BULGU-148-1): `validate_config` uyarıları — fren uyarısı hariç (ayrı satırda). Okunamazsa None."""
    try:
        from nihai.config import RISK_FRENI_ONEKI, validate_config
        return [w for w in validate_config()[1] if not w.startswith(RISK_FRENI_ONEKI)]
    except Exception:  # noqa: BLE001
        return None


def _iso_gun(deger: object) -> str | None:
    """'YYYY-MM-DD…' → 'YYYY-MM-DD' (geçerli takvim günüyse), değilse None. Tur-157 (BULGU-157-Y3): bozuk tarih metni
    sözlüksel `max` ile kazanıp (`'NOT-A-DATE' > '2026-…'`) `date.fromisoformat`ta tüm özeti düşürüyordu."""
    s = str(deger or "").strip()[:10]
    try:
        return date.fromisoformat(s).isoformat() if len(s) == 10 else None
    except ValueError:
        return None


def _ileri_durum(sinamalar=ILERI_SINAMALAR) -> list[dict]:
    """Her ön-kayıtlı ileri sınama için {ad, kayit_gunu, defter_son, donuk}. Kilidi olmayan atlanır; okunamayan alan None."""
    out: list[dict] = []
    for ad, defter, kilit, klasor in sinamalar:
        try:
            kayit = _iso_gun(json.loads(kilit.read_text(encoding="utf-8-sig")).get("kayit_gunu"))
        except (OSError, ValueError, AttributeError):
            continue
        son = None
        try:
            # Tur-157 (BULGU-157-Y3): BOM'lu defterde ilk kolon `\ufefftarih` okunup defter "YOK" sanılıyordu → utf-8-sig.
            # Tur-159 (10O-2): bozuk bayt/NUL durumunda UnicodeError/csv.Error günlük özeti çökertmez.
            with defter.open(encoding="utf-8-sig", errors="replace", newline="") as fh:
                son = max((g for r in csv.DictReader(fh) if (g := _iso_gun(r.get("tarih")))), default=None)
        except (OSError, csv.Error, UnicodeError, ValueError):
            son = None
        donuk = False
        teshis_path = klasor / "uyusmazlik_teshisi.json"
        if teshis_path.exists():
            try:
                teshis = json.loads(teshis_path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError, UnicodeError):
                teshis = None
            if isinstance(teshis, dict):
                # Tur-157 (BULGU-157-Y3): teşhis var ama hiç başarılı rapor (rapor.json) yoksa defter yine DONUK'tur.
                try:
                    rapor = json.loads((klasor / "rapor.json").read_text(encoding="utf-8-sig"))
                    donuk = str(teshis.get("zaman") or "") > str((rapor or {}).get("uretim") or "")
                except (OSError, ValueError, AttributeError, UnicodeError):
                    donuk = True
            else:
                donuk = True  # Tur-159 (10O-2): bozuk teşhis dosyası varken donukluk gizlenmez
        out.append({"ad": ad, "kayit_gunu": kayit, "defter_son": son, "donuk": donuk})
    return out


def _ileri_satiri(durumlar: list[dict] | None, today: str) -> str | None:
    """Gece özeti satırı: her sınama için durum; hepsi güncelse de yazılır (kanıt birikiyor mu sorusunun cevabı)."""
    if not durumlar:
        return None
    try:
        bugun = date.fromisoformat(today)
    except ValueError:
        return None
    parca: list[str] = []
    for d in durumlar:
        ad, son, kayit = d.get("ad"), d.get("defter_son"), d.get("kayit_gunu")
        if d.get("donuk"):
            parca.append(f"{ad} DONUK (veri revizyonu; defter son {son or '—'})")
        elif not son:
            _k = _iso_gun(kayit)
            yas = (bugun - date.fromisoformat(_k)).days if _k else None
            parca.append(f"{ad} defter YOK (kilit {kayit or '—'}" + (f", {yas} gün" if yas is not None else "") + ")")
        elif _iso_gun(son) is None:
            parca.append(f"{ad} defter tarihi okunamadı ({str(son)[:20]})")     # Tur-157 (BULGU-157-Y3): çökme yok
        else:
            yas = (bugun - date.fromisoformat(_iso_gun(son) or "")).days
            etiket = " GÜNCELLENMİYOR" if yas > ILERI_GECIKME_GUN else ""
            parca.append(f"{ad} son {son} ({yas} gün){etiket}")
    return "İleri sınamalar (ön-kayıt): " + " · ".join(parca)


def _cift_kapanis() -> dict | None:
    """Tur-188 (BULGU-188-7): defterdeki çift kapanış satırları (okunamazsa None — özet bozulmaz)."""
    try:
        import pandas as pd

        from nihai.config import DATA_DIR
        from nihai.tax_report import cift_kapanislar
        p = Path(DATA_DIR) / "trades.csv"
        if not p.exists():
            return None
        return cift_kapanislar(pd.read_csv(p))
    except Exception:  # noqa: BLE001
        return None


def _ikinci_kapanis() -> dict | None:
    """Tur-198 (N2b): aynı girişin sonraki saatteki ikinci kapanışları (okunamazsa None — özet bozulmaz)."""
    try:
        import pandas as pd

        from nihai.config import DATA_DIR
        from nihai.tax_report import ikinci_kapanislar
        p = Path(DATA_DIR) / "trades.csv"
        if not p.exists():
            return None
        return ikinci_kapanislar(pd.read_csv(p))
    except Exception:  # noqa: BLE001
        return None


def _risk_frenleri() -> dict | None:
    """Tur-147 (BULGU-147-1): `config.risk_freni_durumu` (tek kaynak) — okunamazsa None (özet bozulmaz)."""
    try:
        from nihai.config import risk_freni_durumu
        return risk_freni_durumu()
    except Exception:  # noqa: BLE001
        return None


def collect(*, ports: dict[str, int] | None = None, host: str = "127.0.0.1",
            timeout: float = 0.5) -> dict:
    """Özet girdilerini topla (tüm IO burada; build_summary saf kalır).

    ports inject edilebilir (test: dinleyen sahte soket / kapalı port). prediction_tracker
    import edilmez — gate_sim/coverage yalnız hazır json'lardan (yoksa None)."""
    last, prev = _tail_history(HISTORY_CSV)
    port_map = SERVICE_PORTS if ports is None else ports
    day = date.today().isoformat()
    try:                                           # BULGU-106-36: sayım yerel güne değil son SEANSA ait
        from nihai.ai.reasoner import seans_esigi
        esik = seans_esigi()
    except Exception:  # noqa: BLE001 — AI katmanı yüklenemezse özet yerel güne düşer
        esik = day
    return {
        "today": day,
        "history_last": last,
        "history_prev": prev,
        "gate_sim": _read_json(GATE_SIM_JSON),
        "coverage": _read_json(COVERAGE_JSON),
        "shadow_promote": _read_json(SHADOW_PROMOTE_JSON),
        "services": {name: _port_open(host, p, timeout) for name, p in port_map.items()},
        "live_features_today": _live_rows_today(FEATS_LOG, esik),
        "live_features_day": esik[:10],
        "risk_frenleri": _risk_frenleri(),
        "config_uyarilari": _config_uyarilari(),
        "ileri_sinamalar": _ileri_durum(),
        "cift_kapanis": _cift_kapanis(),
        "ikinci_kapanis": _ikinci_kapanis(),
        "aktif_strateji": _aktif_strateji(),
        "zaman_sozlesmesi": _zaman_sozlesmesi(),
    }


def _aktif_strateji() -> str | None:
    """Tur-198 (R6): özetin pwin satırlarını etiketlemek için (çalışma zamanı değişikliği `runtime_strategy`de)."""
    try:
        from nihai.runtime_strategy import settings
        return str(settings().get("strategy") or "") or None
    except Exception:  # noqa: BLE001
        try:
            from nihai.config import ACTIVE_STRATEGY
            return ACTIVE_STRATEGY
        except Exception:  # noqa: BLE001
            return None


def _zaman_sozlesmesi() -> str | None:
    """Tur-198 (N13): canlı defterlerin zaman damgası sözleşmesi tutuyor mu (tek satır). Okunamazsa None."""
    try:
        from nihai import zaman_sozlesmesi
        return zaman_sozlesmesi.ozet_satiri(zaman_sozlesmesi.denetle())
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Opsiyonel LLM akıcılaştırma (--llm) — artık nihai.ai.router üzerinden (FAZ AI):
# sağlayıcı/model seçimi + 429/kota cooldown + anthropic→gemini fallback zinciri router'da.
# HER hatada / anahtar-yoksa deterministik metin (router None döner → text).
# ---------------------------------------------------------------------------
def _llm_polish(text: str) -> str:
    """Deterministik özeti router ile akıcılaştır. Anahtar/kota/ağ/boş-yanıt dahil HER
    durumda girdi metni AYNEN döner — özet asla LLM'e bağımlı değildir. Sağlayıcı
    çözümlemesi ve kota-yönetimi nihai.ai.router'a devredilir (llm_event SDK deseni)."""
    from nihai.ai import router
    prompt = ("Aşağıdaki günlük sistem-sağlığı özetini akıcı, kısa Türkçe metne çevir. "
              "SAYILARI ve verdikt etiketlerini (örn. NO_EDGE, GATE_HURTS) AYNEN koru; "
              "yeni iddia/yorum EKLEME:\n\n" + text)
    try:
        out = router.complete("summary", prompt)
    except Exception:
        return text  # zarif degrade: LLM hiçbir koşulda özeti düşürmesin
    if not out:
        return text
    # DÜRÜSTLÜK GUARDI (reasoner._apply_llm ile aynı ilke): verdikt etiketi, çözülen sayısı,
    # isabet yüzdesi ve kapanış notu LLM çıktısında AYNEN geçmiyorsa çıktı ATILIR (sayı
    # uydurma koruması — özet asla LLM'in hayal gücüne emanet edilmez).
    import re
    toks = [t for grp in re.findall(r'"([A-Z_]+)"|çözülen (\d+)|isabet (%[\d.]+)', text)
            for t in grp if t]
    closing = text.rsplit("\n", 1)[-1]
    if closing not in out or any(tok not in out for tok in toks):
        logger.debug("[daily_summary] LLM çıktısı sayı/verdikt/kapanışı korumadı → deterministik")
        return text
    return out


# ---------------------------------------------------------------------------
# FAZ AI — reasoner "Değişim/Dikkat" bloğu (deterministik) + AI-0 kabul görünürlüğü.
# Hepsi OPSİYONEL ve KARAR-DIŞI: AI katmanı/harness başarısız olsa bile özet gövdesi ve
# "(telegram yapılandırılmamış — gönderim atlandı)" davranışı bozulmaz.
# ---------------------------------------------------------------------------
def _reasoning_block() -> str:
    """reasoner'ın deterministik Değişim/Dikkat bölümleri + bugünün digest'ini hafızaya yaz.
    router ÇAĞRILMAZ (ağ yok). Herhangi bir hata → '' (özet asla düşmez)."""
    try:
        from nihai.ai import memory, reasoner
        facts = reasoner.gather_facts()
        prev_rec = memory.last("daily_digest")
        prev = prev_rec.get("payload") if isinstance(prev_rec, dict) else None
        block = reasoner.summary_sections(facts, prev)
        try:
            memory.append("daily_digest", reasoner.digest_of(facts))
        except Exception as e:
            logger.debug(f"[daily_summary] digest yazılamadı: {e}")
        return block
    except Exception as e:
        logger.debug(f"[daily_summary] akıl yürütme bloğu atlandı: {e}")
        return ""


def _brain_block() -> str:
    """Quant Beyin bölümü (--brain, FAZ AI v2): öğrenme raporu + gölge-karar özeti
    (+ Tur-17: son öz-değerlendirme KARNESİ tek satır). KARAR-DIŞI ve fail-soft: hata → ''
    (özet asla düşmez). Durum satırı ve kapanış cümlesi TEKRAR EDİLMEZ (ikisi de
    build_summary gövdesinde zaten var).

    Karne satırı SALT-OKUNUR gelir (`selfcheck.last_card_line`): günlük özet üç sınavı
    yeniden KOŞMAZ — yalnız en son yazılmış karneyi gösterir. Karne hiç üretilmemişse
    (dosya yok) satır eklenmez; bölümün geri kalanı etkilenmez."""
    try:
        from nihai.ai import decision, learning, selfcheck
        parts = [learning.learning_report(), decision.decision_report(days=7)]
        try:
            parts.append(selfcheck.last_card_line() or "")
        except Exception as e:  # noqa: BLE001 — karne satırı bölümü düşürmesin
            logger.debug(f"[daily_summary] karne satırı atlandı: {e}")
        return "\n".join(p for p in parts if p)
    except Exception as e:
        logger.debug(f"[daily_summary] beyin bloğu atlandı: {e}")
        return ""


def _calibration_block(refresh: bool = False) -> str:
    """Kalibrasyon döngülerinin GECE GÖREVİ + rapor bloğu (Tur-37). KARAR-DIŞI.

    `nihai/ai/calibration_loop.py` (Tur-25) ve `nihai/ai/adaptive_calibration.py` (Tur-27)
    yazıldı, test edildi, artefakt üretti — ve üretimde HİÇBİR ÇAĞIRANI OLMADI. Tazeleme
    yalnız operatör elle CLI koşturunca oluyordu; koşmadığı gün artefakt bayatlıyor ve
    pano/rapor AYLAR ÖNCEKİ verdikti "şimdiki durum" gibi gösteriyordu. `adaptive_calibration`
    modül docstring'i bu kusuru zaten TARİF EDİYOR ("rejim değişince eşleme bayatlar ve kimse
    elle CLI koşana kadar öyle kalır") ama kendi tazeleyicisi yoktu. Bu blok o çağıranı kurar.

    `--calib` VERİLMEDİKÇE yeniden ölçüm YAPILMAZ, yalnız kayıtlı artefakt okunur: yeniden
    fit `predictions_log.csv` kuyruğunu tarar ve prequential döngü on binlerce fit yapar —
    günlük özetin varsayılan yolu bunu ödememelidir (Tur-35 dersi: ölçüm bütçesini OKUYAN
    da öder). Gece görevi `daily_summary --calib` ile koşar.

    KARAR-DIŞI: ne `calibrate()` çağrılır ne bir olasılık düzeltilir — yalnız ölçülür ve
    yazılır. Hata → '' (özet asla düşmez, `_brain_block` deseniyle aynı)."""
    try:
        from nihai.ai import observatory
        if refresh:
            observatory.refresh_calibration()
        from nihai.ai.adaptive_calibration import report as adaptive_report
        from nihai.ai.calibration_loop import calibration_report
        return "\n".join(p for p in (calibration_report(), adaptive_report()) if p)
    except Exception as e:
        logger.debug(f"[daily_summary] kalibrasyon bloğu atlandı: {e}")
        return ""


def _ai0_acceptance_line(path: Path | None = None, *, today: date | None = None) -> str:
    """history.csv'nin son günlerine bakıp 'AI-0 kabul: son 3 günün X'ünde forward koşusu var'
    bilgisini üret (YALNIZ bilgi — karar/kenar değil). Dosya yok/bozuk/boş → '' (özet bozulmaz)."""
    path = path or HISTORY_CSV
    today = today or date.today()
    try:
        with path.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
    except (OSError, csv.Error, UnicodeError, ValueError):
        return ""
    if not rows:
        return ""
    days_seen: set[date] = set()
    for r in rows:
        try:
            days_seen.add(datetime.fromisoformat(str(r.get("run_at") or "")).date())
        except ValueError:
            continue
    window = {today - timedelta(days=k) for k in range(3)}   # bugün + son 2 gün = son 3 gün
    hit = len(window & days_seen)
    return f"AI-0 kabul: son 3 günün {hit}'{_bulunma_eki(hit)} forward koşusu var (bilgi)."


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    """Özeti üret → stdout + DATA_DIR/daily_summary_last.txt. --send Telegram, --llm LLM."""
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:
            pass  # capsys/pipe: reconfigure yoksa da çalış
    ap = argparse.ArgumentParser(description="Günlük sistem-sağlığı özeti (karar vermez).")
    ap.add_argument("--send", action="store_true", help="özeti Telegram'a da gönder")
    ap.add_argument("--llm", action="store_true", help="metni LLM ile akıcılaştır (opsiyonel)")
    ap.add_argument("--brain", action="store_true",
                    help="Quant Beyin bölümü ekle (öğrenme + gölge kararlar; karar-dışı)")
    ap.add_argument("--calib", action="store_true",
                    help="kalibrasyon döngülerini YENİDEN ÖLÇ + raporla (gece görevi; "
                         "karar-dışı). Verilmezse yalnız kayıtlı artefakt okunur.")
    args = ap.parse_args(argv)

    text = build_summary(collect())
    # FAZ AI: Değişim/Dikkat bloğu + AI-0 kabul satırı (+ opsiyonel Beyin bölümü) kapanış
    # "Not:" satırının ÖNÜNE girer. Hepsi karar-DIŞI ve fail-soft: hata → blok atlanır.
    extras = [b for b in (_reasoning_block(), _ai0_acceptance_line(),
                          _calibration_block(refresh=args.calib)) if b]
    if args.brain:
        bb = _brain_block()
        if bb:
            extras.append(bb)
    if extras:
        lines = text.split("\n")
        lines[-1:-1] = extras
        text = "\n".join(lines)
    if args.llm:
        text = _llm_polish(text)

    print(text)
    try:
        atomic_write_text(SUMMARY_TXT, text + "\n")
    except OSError as e:
        print(f"(uyarı) özet dosyaya yazılamadı: {e}")

    if args.send:
        from nihai.notifier import telegram_bot
        if telegram_bot.is_enabled():
            # Tur-130 (BULGU-130-55): CLI hemen çıkıyor → daemon thread'li `send` HTTPS isteği bitmeden süreçle
            # ölüyordu (gece görevinin özeti hiç gitmiyordu; Tur-128 deadman'de aynısını çözmüştü). Eşzamanlı.
            # Özet bilinçli Markdown kullanmaz; etiketlerdeki alt çizgiler (NO_EDGE, GATE_HURTS) italik/ayrıştırma bozmasın.
            ok = telegram_bot.send(telegram_bot.md_kac(text), bekle=True)
            print("(Telegram'a gönderildi)" if ok else "(Telegram gönderimi BAŞARISIZ)")
        else:
            print("(telegram yapılandırılmamış — gönderim atlandı)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
