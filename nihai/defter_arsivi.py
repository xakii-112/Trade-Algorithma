"""Ekleme (JSONL) defterlerinin aylık SIKIŞTIRILMIŞ arşivi — silmez, taşır (Tur-198, R19).

`data/` altındaki AI ekleme defterleri sınırsız büyüyordu (ölçüldü 2026-12-18: `ai_decisions.jsonl` 70,6 MB, ayda ~16 MB;
`ai_portfolio_proposals.jsonl` 13,7 MB) ve `log_retention` yalnız `logs/`a bakıyordu. Bu defterlerin okuyucularının hepsi
son 7–14 günü okur (`decision_report`, `selfcheck`, `repeat_report`, pano kuyruğu) ama `decision_report` her çağrıda
dosyanın TAMAMINI ayrıştırıyordu.

Kural: canlı dosyada içinde bulunulan ay + önceki `TUT_AY - 1` ay kalır; daha eski aylar
`data/arsiv/<ad>_<YYYY-MM>.jsonl.gz`ye TAŞINIR. Hiçbir satır silinmez:
  * damgası okunamayan satır canlı dosyada kalır;
  * arşive yazım tekilleştirir (aynı satır iki kez girmez) → yarıda kesilen koşu yinelenince çift kayıt oluşmaz;
  * okuyucu (`satirlar`) arşivi ayı olan canlı satırları atlar → kesinti anında iki yerde duran satır iki kez sayılmaz.
Yazıcılarla yarış: arşivleme defterin süreçler arası kilidini (`dosya_kilidi`) tutar; `nihai.ai.decision` ekleme yaparken
aynı kilidi alır. Ana süreç açıkken gece görevi arşivlemez (`main.lock`): eski kodla koşan bir süreç kilit almadan ekler.

CSV defterleri (`predictions_log.csv`, `live_features_log.csv`) aynı kuralla ama SATIR ANAHTARIYLA (sembol, aralık, bar_ts)
taşınır (Tur-198, R19 CSV ayağı + R10): `predictions_log` her çözümde TAMAMEN yeniden yazılıyordu (ölçüldü 2026-12-19: 75 MB /
354.345 satır, çözülmemiş 170 → çağrı başına ~2,5 sn ayrıştırma + ~4,5 sn yazım, kilit altında, defterle birlikte sınırsız
büyüyen). Yalnız ÇÖZÜLMÜŞ (`resolved_at` dolu, UNRESOLVABLE dahil) satırlar taşınır — çözülmüş satır bir daha değişmez.
Canlıda `predictions_log` için 3 ay (en uzun kuyruk okuyucusu 60.000 satır ≤ iki tam ay), `live_features_log` için 4 ay
(sapma ucu varsayılan 60 + 30 gün) kalır. Tüm geçmişi okuyanlar `arsiv_ile_birlestir` / `csv_satirlari` / `csv_cerceve`
kullanır; kuyruk okuyucuları değişmez. Taşıma iki aşamalıdır: arşiv KİLİTSİZ yazılıp doğrulanır, sonra canlı dosya kilit
altında yalnız taşınan anahtarlar düşülerek yeniden yazılır (kalan satırlar bayt-eş).

    python -m nihai.defter_arsivi [--uygula]     # varsayılan kuru koşu: hangi ay kaç satır taşınacak
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import zlib
from collections import Counter
from collections.abc import Iterator
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path

from nihai.atomic_io import atomic_replace, dosya_kilidi, tek_yazar_kilidi, tmp_path

TUT_AY = 2
DEFTERLER = ("ai_decisions.jsonl", "ai_portfolio_proposals.jsonl")
# (defter, canlıda kalan ay, taşınmak için DOLU olması gereken alan | None = her satır). İkisinin yazıcısı da
# `predictions_log.csv`nin kilidini tutar (`prediction_tracker._record_yaz`); arşivleme aynı kilitle yapılır.
CSV_DEFTERLERI: tuple[tuple[str, int, str | None], ...] = (
    ("predictions_log.csv", 3, "resolved_at"),
    ("live_features_log.csv", 4, None),
)
CSV_KILIT = "predictions_log.csv"
ANAHTAR = ("symbol", "interval", "bar_ts")
DAMGA_ALANLARI = ("ts", "zaman", "created_at")


def arsiv_dizini(yol: Path) -> Path:
    return yol.parent / "arsiv"


def _gecerli_ay(ay: str) -> bool:
    """'YYYY-MM' biçimi ve geçerli ay (01–12)."""
    return (len(ay) == 7 and ay[4] == "-" and ay[:4].isdigit() and ay[5:7].isdigit()
            and 1 <= int(ay[5:7]) <= 12)


def _ay(satir: str) -> str | None:
    """Satırın 'YYYY-MM' ayı (JSON damgasından); okunamazsa None (satır yerinde kalır)."""
    try:
        obj = json.loads(satir)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    for alan in DAMGA_ALANLARI:
        v = obj.get(alan)
        if isinstance(v, str) and len(v) >= 7 and _gecerli_ay(v[:7]):
            return v[:7]
    return None


def _esik_ay(simdi: datetime, tut_ay: int) -> str:
    """Canlıda kalacak EN ESKİ ay ('YYYY-MM'): içinde bulunulan ay dahil `tut_ay` ay."""
    y, m = simdi.year, simdi.month - (max(1, int(tut_ay)) - 1)
    while m <= 0:
        y, m = y - 1, m + 12
    return f"{y:04d}-{m:02d}"


def _arsiv_yolu(yol: Path, ay: str) -> Path:
    return arsiv_dizini(yol) / f"{yol.stem}_{ay}{yol.suffix}.gz"


def arsiv_aylari(yol: Path) -> list[str]:
    on = f"{yol.stem}_"
    son = f"{yol.suffix}.gz"
    out = []
    for p in arsiv_dizini(yol).glob(f"{yol.stem}_*{yol.suffix}.gz"):
        ay = p.name[len(on):len(on) + 7]
        if _gecerli_ay(ay) and p.name == f"{on}{ay}{son}":
            out.append(ay)
    return sorted(out)


def _gz_satirlari(p: Path) -> list[str]:
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [s.rstrip("\n") for s in f if s.strip()]


def _metin(b: bytes) -> str | None:
    """Ham satırın metni (uçlardaki boşluk/CR'siz); UTF-8 değilse None → satır YERİNDE kalır (bozuk metin arşive girmez)."""
    try:
        return b.decode("utf-8").strip()
    except UnicodeDecodeError:
        return None


def arsivle(yol: Path, *, tut_ay: int = TUT_AY, simdi: datetime | None = None, uygula: bool = True) -> dict:
    """`yol`un eşikten eski aylarını arşive taşır. Döner: {ay: taşınan satır} + 'kalan'. `uygula=False` kuru koşudur.

    Üç adım, kilit yalnız KISA anlarda: (1) defterin süreçler arası kilidi altında baytlar okunur (açık dosyanın üstüne
    `os.replace` Windows'ta düşer; okuma kilitle sıralanınca yazıcı bekler, düşmez), (2) arşiv KİLİTSİZ yazılıp okunarak
    doğrulanır, (3) kilit altında dosya yeniden okunur ve yalnız taşınan satırlar düşülür — arada eklenen satırlar ve kalan
    her satır BAYT-EŞ korunur. Satırlar çoklu küme olarak eşlenir: birebir aynı iki satır ikisi de korunur.
    ÇAĞIRAN, defterin eski kodla (kilitsiz) yazılmadığından emin olmalıdır (bkz. `ana_surec_kapaliyken`)."""
    simdi = simdi or datetime.now(UTC)
    esik = _esik_ay(simdi, tut_ay)
    out: dict = {"defter": yol.name, "esik_ay": esik, "tasinan": {}, "kalan": 0}
    if not yol.exists():
        return out
    with (dosya_kilidi(yol, bekle=30.0) if uygula else nullcontext()):   # 1) kuru koşu kilit dosyası açmaz
        ham = yol.read_bytes()
    gidecek: dict[str, list[str]] = {}
    kalan_n = 0
    for b in ham.splitlines():
        s = _metin(b)
        if not s:
            kalan_n += s is None
            continue
        ay = _ay(s)
        if ay is not None and ay < esik:
            gidecek.setdefault(ay, []).append(s)
        else:
            kalan_n += 1
    out["tasinan"] = {ay: len(v) for ay, v in sorted(gidecek.items())}
    out["kalan"] = kalan_n
    if not uygula or not gidecek:
        return out
    arsiv_dizini(yol).mkdir(parents=True, exist_ok=True)
    tasinan: Counter[str] = Counter()
    for ay, yeni in sorted(gidecek.items()):            # 2) arşiv KİLİTSİZ: çoklu kümeyle birleştir, yaz, oku-doğrula
        hedef = _arsiv_yolu(yol, ay)
        birlesik = _gz_satirlari(hedef) if hedef.exists() else []
        mevcut = Counter(birlesik)
        for s in yeni:
            if mevcut[s] > 0:                            # yinelenen koşu: bu satır zaten arşivde
                mevcut[s] -= 1
            else:
                birlesik.append(s)
            tasinan[s] += 1
        ara = tmp_path(hedef)
        try:
            with gzip.open(ara, "wt", encoding="utf-8") as g:
                g.writelines(s + "\n" for s in birlesik)
            if _gz_satirlari(ara) != birlesik:               # okuyup doğrula: bozuk arşivle canlı satır silinmez
                raise OSError(f"arşiv doğrulanamadı: {hedef.name}")
            atomic_replace(ara, hedef)
        except BaseException:
            ara.unlink(missing_ok=True)
            raise
    with dosya_kilidi(yol, bekle=30.0):                  # 3) kilit altında: yalnız taşınanlar düşer, kalan BAYT-EŞ
        kalan_b: list[bytes] = []
        for b in yol.read_bytes().splitlines(keepends=True):
            s = _metin(b)
            if s and tasinan[s] > 0 and (_ay(s) or "9999-99") < esik:
                tasinan[s] -= 1
                continue
            kalan_b.append(b)
        ara = tmp_path(yol)
        try:
            ara.write_bytes(b"".join(kalan_b))
            atomic_replace(ara, yol)
        except BaseException:
            ara.unlink(missing_ok=True)
            raise
    out["kalan"] = sum(1 for b in kalan_b if b.strip())
    return out


def satirlar(yol: Path, *, arsiv: bool = True) -> Iterator[str]:
    """Defterin satırları eskiden yeniye: önce arşiv ayları, sonra canlı dosya (arşivi ayı olan canlı satır atlanır)."""
    aylar = set(arsiv_aylari(yol)) if arsiv else set()
    for ay in sorted(aylar):
        try:
            yield from _gz_satirlari(_arsiv_yolu(yol, ay))
        except (OSError, EOFError, zlib.error, UnicodeDecodeError) as e:
            _okuma_hatasi(yol, ay, e)
    if not yol.exists():
        return
    with yol.open(encoding="utf-8", errors="replace") as f:
        for s in f:
            s = s.rstrip("\n")
            if s.strip() and not (aylar and _ay(s) in aylar):
                yield s


def hepsini_arsivle(data_dir: Path, *, uygula: bool = True, tut_ay: int = TUT_AY) -> list[dict]:
    """`DEFTERLER` + `CSV_DEFTERLERI`. Ana süreç açılışta (kendi `main.lock`u altında, yazıcı iş parçacıkları başlamadan)
    çağırır. `tut_ay` JSONL defterlerinindir; CSV defterleri kendi pencerelerini taşır."""
    d = Path(data_dir)
    out = [arsivle(d / ad, tut_ay=tut_ay, uygula=uygula) for ad in DEFTERLER]
    out += [csv_arsivle(d / ad, tut_ay=ay, kosul=kosul, kilit=d / CSV_KILIT, uygula=uygula)
            for ad, ay, kosul in CSV_DEFTERLERI]
    return out


def ana_surec_kapaliyken(data_dir: Path, *, uygula: bool, tut_ay: int = TUT_AY) -> dict:
    """Gece görevinin girişi: ana süreç `main.lock`u tutuyorsa (eski kodla kilitsiz yazıyor olabilir) ATLA."""
    kilit = tek_yazar_kilidi(Path(data_dir) / "main.lock") if uygula else None
    if uygula and kilit is None:
        return {"atlandi": "ana süreç açık (data/main.lock) — arşivleme açılışta ya da proje kapalıyken yapılır"}
    try:
        return {"defterler": hepsini_arsivle(data_dir, uygula=uygula, tut_ay=tut_ay)}
    finally:
        if kilit is not None:
            kilit.close()


def ozet(sonuc: dict, uygula: bool) -> str:
    """`ana_surec_kapaliyken` sonucunun tek satırı (log_retention ve CLI basar)."""
    if "atlandi" in sonuc:
        return f"data/ defter arşivi: ATLANDI — {sonuc['atlandi']}"
    parca = []
    for d in sonuc["defterler"]:
        n = sum(d["tasinan"].values())
        parca.append(f"{d['defter']} {('→ arşiv ' if uygula else 'taşınacak ')}{n} satır" if n else f"{d['defter']} —")
    return "data/ defter arşivi (aylık .gz, silmez): " + " · ".join(parca)


# ---------------------------------------------------------------------------
# CSV defterleri (Tur-198, R19 CSV ayağı + R10)
# ---------------------------------------------------------------------------
def _csv_oku(p: Path, *, gz: bool | None = None) -> tuple[list[str], list[list[str]]]:
    """(başlık, satırlar) — .gz ya da düz. Boş dosya → ([], []). `gz` verilmezse ADDAN çıkarılır; geçici dosyada
    (`….csv.gz.<pid>.tmp`) son ek `.tmp` olduğundan çağıran AÇIKÇA verir (yoksa düz yazılıp düz doğrulanırdı)."""
    acici = gzip.open if (p.suffix == ".gz" if gz is None else gz) else open
    with acici(p, "rt", encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        baslik = next(r, None) or []
        return baslik, [row for row in r if row]


def _csv_ayristir(ham: bytes) -> tuple[list[str], list[list[str]]]:
    r = csv.reader(io.StringIO(ham.decode("utf-8-sig"), newline=""))
    baslik = next(r, None) or []
    return baslik, [row for row in r if row]


def _csv_yaz(p: Path, baslik: list[str], satirlar: list[list[str]], *, gz: bool) -> None:
    """Yazıcıların biçimiyle (csv.writer varsayılanı: QUOTE_MINIMAL, CRLF) → kalan satırlar bayt-eş."""
    acici = gzip.open if gz else open
    with acici(p, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(baslik)
        w.writerows(satirlar)


def csv_arsivle(yol: Path, *, tut_ay: int, kosul: str | None, kilit: Path | None = None,
                simdi: datetime | None = None, uygula: bool = True) -> dict:
    """CSV defterinin eşikten eski aylarını (`logged_at` ayı) arşive taşır; `kosul` alanı boş satır canlıda KALIR.

    Satırlar ANAHTARLA değil SATIRIN TAMAMIYLA (çoklu küme) eşlenir: `live_features_log`da aynı (sembol, aralık, bar_ts)
    anahtarlı ama farklı içerikli 134 satır var (iki yazıcı izi, R9) — anahtarla tekilleştirme onları kaybettirirdi."""
    simdi = simdi or datetime.now(UTC)
    esik = _esik_ay(simdi, tut_ay)
    out: dict = {"defter": yol.name, "esik_ay": esik, "tasinan": {}, "kalan": 0}
    if not yol.exists():
        return out
    with (dosya_kilidi(kilit or yol, bekle=60.0) if uygula else nullcontext()):   # 1) anlık görüntü: kilit altında
        ham = yol.read_bytes()                                                    #    yalnız bayt okuma (kısa)
    # Hızlı yol: tırnak içinde satır sonu YOKSA (her fiziksel satırda çift sayıda tırnak — ölçüldü: iki canlı defterde de
    # fiziksel satır = CSV kaydı) her kayıt tek ham satırdır → kilit altındaki son adım ayrıştırmadan BAYTLA süzülür
    # (ölçüldü: 87 MB'lık defterde kilit 7,3 sn → kısa). Koşul tutmazsa güvenli (ayrıştıran) yol.
    cekirdek = [ln[:-1] if ln.endswith(b"\r") else ln for ln in ham.split(b"\n")]
    hizli = not any(ln.count(b'"') % 2 for ln in cekirdek)
    ham_kayit: list[bytes] = []
    if hizli:
        try:
            metin = [ln.decode("utf-8-sig" if i == 0 else "utf-8") for i, ln in enumerate(cekirdek)]
        except UnicodeDecodeError:
            hizli = False
    if hizli:
        kayitlar = list(csv.reader(metin))
        if len(kayitlar) != len(cekirdek):
            hizli = False
        else:
            baslik = kayitlar[0] if kayitlar and kayitlar[0] else []
            satirlar = [r for r in kayitlar[1:] if r]
            ham_kayit = [c for c, r in zip(cekirdek[1:], kayitlar[1:], strict=True) if r]
    if not hizli:
        baslik, satirlar = _csv_ayristir(ham)
    if "logged_at" not in baslik or (kosul and kosul not in baslik):
        out["kalan"] = len(satirlar)
        return out
    n = len(baslik)
    li = baslik.index("logged_at")
    ki = baslik.index(kosul) if kosul else None

    def tasinir(r: list[str], li: int = li, ki: int | None = ki) -> bool:
        ay = r[li][:7] if li < len(r) else ""
        dolu = ki is None or (ki < len(r) and bool(r[ki]))
        return _gecerli_ay(ay) and ay < esik and dolu

    def tam(r: list[str], genislik: int = n) -> tuple[str, ...]:   # karşılaştırma için başlık genişliğine tamamlanmış satır
        return tuple(r[:genislik]) + ("",) * max(0, genislik - len(r))

    gidecek: dict[str, list[list[str]]] = {}
    tasinan_ham: Counter[bytes] = Counter()
    for i, r in enumerate(satirlar):
        if tasinir(r):
            gidecek.setdefault(r[li][:7], []).append(r)
            if hizli:
                tasinan_ham[ham_kayit[i]] += 1
    out["tasinan"] = {ay: len(v) for ay, v in sorted(gidecek.items())}
    out["kalan"] = len(satirlar) - sum(out["tasinan"].values())
    if not uygula or not gidecek:
        return out
    arsiv_dizini(yol).mkdir(parents=True, exist_ok=True)
    tasinan: Counter[tuple[str, ...]] = Counter()
    for ay, yeni in sorted(gidecek.items()):                 # 2) arşiv: çoklu kümeyle birleştir, yaz, gz olarak OKUYUP doğrula
        hedef = _arsiv_yolu(yol, ay)
        hedef_baslik = list(baslik)
        birlesik: list[list[str]] = []
        if hedef.exists():
            eb, er = _csv_oku(hedef)
            hedef_baslik = list(baslik) + [c for c in eb if c not in baslik]   # eski arşiv sütunlarını KORU
            harita = [eb.index(c) if c in eb else -1 for c in hedef_baslik]
            birlesik = [[r[j] if 0 <= j < len(r) else "" for j in harita] for r in er]
        hw = len(hedef_baslik)
        mevcut = Counter(tuple(r) for r in birlesik)
        for r in yeni:
            t_hedef = tam(r, hw)
            if mevcut[t_hedef] > 0:                          # yinelenen koşu: bu satır zaten arşivde
                mevcut[t_hedef] -= 1
            else:
                birlesik.append(list(t_hedef))
            tasinan[tam(r)] += 1
        ara = tmp_path(hedef)
        try:
            _csv_yaz(ara, hedef_baslik, birlesik, gz=True)
            kb, kr = _csv_oku(ara, gz=True)                   # gz olarak OKUNABİLMELİ (düz yazım burada patlar)
            if kb != hedef_baslik or kr != birlesik:
                raise OSError(f"arşiv doğrulanamadı: {hedef.name}")
            atomic_replace(ara, hedef)
        except BaseException:
            ara.unlink(missing_ok=True)
            raise
    if hizli:                                                # 3) kilit altında: yalnız taşınan HAM satırlar düşer
        with dosya_kilidi(kilit or yol, bekle=60.0):
            parca = yol.read_bytes().split(b"\n")
            bas2 = parca[0][:-1] if parca[0].endswith(b"\r") else parca[0]
            if bas2 != cekirdek[0]:
                out["not"] = "canlı başlık değişti — canlı dosya sonraki koşuda inceltilir"
                return out
            kalan_p = [parca[0]]
            for ln in parca[1:]:
                c = ln[:-1] if ln.endswith(b"\r") else ln
                if c and tasinan_ham[c] > 0:
                    tasinan_ham[c] -= 1
                    continue
                kalan_p.append(ln)
            ara = tmp_path(yol)
            try:
                ara.write_bytes(b"\n".join(kalan_p))
                atomic_replace(ara, yol)
            except BaseException:
                ara.unlink(missing_ok=True)
                raise
        out["kalan"] = sum(1 for ln in kalan_p[1:] if ln.strip())
        return out
    with dosya_kilidi(kilit or yol, bekle=60.0):              # 3') güvenli yol: ayrıştırarak, yalnız taşınanlar düşer
        b2, s2 = _csv_oku(yol)
        if b2 != baslik:                                     # başlık arada değişti: bu koşu canlıya dokunmaz,
            out["not"] = "canlı başlık değişti — canlı dosya sonraki koşuda inceltilir"   # okuyucu çifti eler
            return out
        kalan: list[list[str]] = []
        for r in s2:
            t = tam(r)
            if tasinan[t] > 0 and tasinir(r):
                tasinan[t] -= 1
                continue
            kalan.append(r)                                  # yazılan satır OKUNAN satırın kendisi → bayt-eş
        ara = tmp_path(yol)
        try:
            _csv_yaz(ara, b2, kalan, gz=False)
            atomic_replace(ara, yol)
        except BaseException:
            ara.unlink(missing_ok=True)
            raise
    out["kalan"] = len(kalan)
    return out


def _kanonik_hucre(v: object) -> str:
    """dtype farkı (int 1 ↔ float 1.0 ↔ NaN ↔ '') tekilleştirmede çift satır bırakmasın."""
    if v is None:
        return ""
    if isinstance(v, float):
        if v != v:                                           # NaN
            return ""
        if v.is_integer() and abs(v) < 1e15:
            return str(int(v))
    s = str(v)
    return "" if s == "nan" else s


def _ortak_anahtarli_kopyalar(arsiv: list[dict], sicak: list[dict], alanlar: list[str]) -> Counter[tuple[str, ...]]:
    """Arşivde de canlıda da BİREBİR duran satırlar (kesilen taşıma; çoklu-küme). Yalnız iki tarafta ortak
    ANAHTARLAR karşılaştırılır — olağan durumda kesişim boştur ve maliyet anahtar kümesi kadardır."""
    def ak(d: dict) -> tuple[str, ...]:
        return tuple(d.get(k) or "" for k in ANAHTAR)
    ortak = {ak(d) for d in arsiv} & {ak(d) for d in sicak}
    if not ortak:
        return Counter()
    return Counter(tuple((d.get(k) or "") for k in alanlar) for d in sicak if ak(d) in ortak)


def arsiv_ile_birlestir(yol: Path, sicak: list[dict]) -> list[dict]:
    """Canlı dosyanın sözlük satırlarının ÖNÜNE arşiv aylarını ekler (eskiden yeniye). Arşiv yoksa `sicak` AYNEN döner.
    Arşiv satırı canlının alanlarına normalize edilir; canlıda BİREBİR duran arşiv satırı (kesilen taşıma) alınmaz."""
    aylar = arsiv_aylari(yol)
    if not aylar:
        return sicak
    alanlar = list(sicak[0].keys()) if sicak else None
    once: list[dict] = []
    for ay in aylar:
        try:
            with gzip.open(_arsiv_yolu(yol, ay), "rt", encoding="utf-8-sig", newline="") as f:
                once.extend({k: (d.get(k) or "") for k in alanlar} if alanlar else d for d in csv.DictReader(f))
        except (OSError, EOFError, zlib.error, UnicodeDecodeError, csv.Error) as e:  # sessiz geçmiş kaybı OLMAZ: uyarı + sayaç
            _okuma_hatasi(yol, ay, e)
    if alanlar:
        kopya = _ortak_anahtarli_kopyalar(once, sicak, alanlar)
        if kopya:
            yeni_once: list[dict] = []
            for d in once:
                t = tuple(d[k] for k in alanlar)
                if kopya[t] > 0:
                    kopya[t] -= 1
                    continue
                yeni_once.append(d)
            once = yeni_once
    return once + sicak


def _okuma_hatasi(yol: Path, ay: str, e: BaseException) -> None:
    from nihai.observability import yutulan_hata
    yutulan_hata("defter_arsivi.okuma", e, ayrinti=f"{yol.stem}_{ay} — tüm geçmiş EKSİK okunuyor", uyar=True)


def arsiv_satir_sayisi(yol: Path) -> int:
    """Arşive taşınmış VERİ satırı sayısı (başlıklar hariç; okunamayan ay uyarıyla atlanır)."""
    n = 0
    for ay in arsiv_aylari(yol):
        try:
            with gzip.open(_arsiv_yolu(yol, ay), "rb") as g:
                n += max(0, sum(1 for s in g if s.strip()) - (1 if yol.suffix == ".csv" else 0))
        except (OSError, EOFError, zlib.error) as e:
            _okuma_hatasi(yol, ay, e)
    return n


def csv_satirlari(yol: Path) -> list[dict]:
    """Arşiv + canlı, `csv.DictReader` sözlükleri (tüm geçmişi okuyan DictReader tüketicileri için)."""
    sicak: list[dict] = []
    if yol.exists():
        with yol.open(encoding="utf-8-sig", newline="") as f:
            sicak = list(csv.DictReader(f))
    return arsiv_ile_birlestir(yol, sicak)


def csv_cerceve(yol: Path, **read_csv_kw):
    """Arşiv + canlı, pandas çerçevesi (tüm geçmişi okuyan pandas tüketicileri için). Arşiv yoksa `pd.read_csv(yol)`."""
    import pandas as pd
    aylar = arsiv_aylari(yol)
    sicak = pd.read_csv(yol, **read_csv_kw) if yol.exists() else None
    if not aylar:
        return sicak if sicak is not None else pd.DataFrame()
    kw_gz = {**read_csv_kw, "compression": "gzip"}
    parcalar = []
    for ay in aylar:
        try:
            parcalar.append(pd.read_csv(_arsiv_yolu(yol, ay), **kw_gz))
        except (OSError, EOFError, zlib.error, UnicodeDecodeError, ValueError, csv.Error) as e:
            _okuma_hatasi(yol, ay, e)
    if not parcalar:
        return sicak if sicak is not None else pd.DataFrame()
    arsiv = pd.concat(parcalar, ignore_index=True)
    if sicak is None:
        return arsiv
    anahtar = [k for k in ANAHTAR if k in sicak.columns and k in arsiv.columns]
    if anahtar:
        ak_a = arsiv[anahtar].astype(str).agg("|".join, axis=1)
        ak_s = sicak[anahtar].astype(str).agg("|".join, axis=1)
        ortak = set(ak_a) & set(ak_s)
        if ortak:                                            # kesilen taşıma: canlıda BİREBİR duran arşiv satırını at (çoklu-küme + kanonik)
            ortak_kol = [c for c in sicak.columns if c in arsiv.columns]
            tam_s: Counter[tuple[str, ...]] = Counter(
                tuple(_kanonik_hucre(v) for v in row)
                for row in sicak.loc[ak_s.isin(ortak), ortak_kol].itertuples(index=False, name=None)
            )
            mask = ak_a.isin(ortak)
            at: list[bool] = []
            for i, row in enumerate(arsiv[ortak_kol].itertuples(index=False, name=None)):
                if mask.iat[i]:
                    t = tuple(_kanonik_hucre(v) for v in row)
                    if tam_s[t] > 0:
                        tam_s[t] -= 1
                        at.append(True)
                        continue
                at.append(False)
            arsiv = arsiv[[not a for a in at]]
    return pd.concat([arsiv, sicak], ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    import argparse

    from nihai.config import DATA_DIR
    ap = argparse.ArgumentParser(description="JSONL ekleme defterlerinin aylık sıkıştırılmış arşivi (silmez)")
    ap.add_argument("--uygula", action="store_true", help="taşı (varsayılan: kuru koşu)")
    ap.add_argument("--tut-ay", type=int, default=TUT_AY)
    a = ap.parse_args(argv)
    sonuc = ana_surec_kapaliyken(DATA_DIR, uygula=a.uygula, tut_ay=a.tut_ay)
    print(ozet(sonuc, a.uygula))
    if "atlandi" in sonuc:
        return 0
    for d in sonuc["defterler"]:
        tas = ", ".join(f"{ay}:{n}" for ay, n in d["tasinan"].items()) or "—"
        print(f"{d['defter']}: eşik {d['esik_ay']} · {'taşındı' if a.uygula else 'taşınacak'} {tas} · canlıda {d['kalan']}")
    return 0


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    raise SystemExit(main())
