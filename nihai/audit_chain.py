"""
audit_chain.py — SHA-256 KARAR ZİNCİRİ ve NTP SAAT KAYMASI (Tur-75). KARAR-DIŞI.

Dış geliştirme listesinin BÖLÜM 12'sinden iki madde:

| Madde | Fonksiyon |
|---|---|
| 242 NTP / saat kayması koruyucusu | `clock_drift` |
| 244 Kriptografik değiştirilemez karar zinciri | `append` · `verify` · `merkle_root` |

ANAYASA: KARAR-DIŞI. Zincir hiçbir kararı DEĞİŞTİRMEZ; yalnız kaydı MÜHÜRLER. Saat
kayması da bir kapı değil bir ÖLÇÜMDÜR — `observability` üzerinden `/metrics`e girer.

## Zincirin ne İDDİA ETTİĞİ ve ETMEDİĞİ (abartılmıyor)

Her satır bir öncekinin SHA-256'sını taşır; ortadaki bir satırı değiştiren, ondan
sonraki TÜM özetleri de yeniden hesaplamak zorundadır. Bu, **kazara bozulmayı ve
seçici düzenlemeyi** yakalar.

**Kötü niyetli bir yazara karşı kanıt DEĞİLDİR.** Dosyaya yazma yetkisi olan biri
zinciri baştan sona yeniden üretebilir. Gerçek değiştirilemezlik dış bir çapa ister
(zaman damgası otoritesi, ayrı makinede tutulan kök, blok zinciri). `merkle_root`
tam da bunun için vardır: gün sonunda TEK bir 64 karakterlik kök dışarı taşınırsa
(Telegram mesajı, e-posta, dış depo) o günün kaydı fiilen mühürlenmiş olur.
Kök dışarı taşınmadıkça zincir yalnız BÜTÜNLÜK kontrolüdür.

Sözleşme: fail-soft. Ağ/dosya hatasında istisna FIRLATMAZ; `clock_drift` ölçemezse
`measured=False` döner (ölçüm yokluğu ölçüm gibi sunulmaz — Tur-31/33).
"""
from __future__ import annotations

import hashlib
import json
import math
import socket
import struct
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

from nihai.atomic_io import dosya_kilidi, tail_lines
from nihai.config import DATA_DIR

CHAIN_PATH = Path(DATA_DIR) / "audit_chain.jsonl"
# Zincirin ilk halkası — sabit ve belgeli (rastgele bir kök, doğrulamayı
# yeniden üretilemez kılardı).
GENESIS = "0" * 64

NTP_SERVER = "pool.ntp.org"
NTP_PORT = 123
NTP_TIMEOUT = 3.0
# 1900-01-01 (NTP dönemi) ile 1970-01-01 (Unix dönemi) arası saniye.
NTP_EPOCH_DELTA = 2_208_988_800
# Listenin önerdiği eşik: 200 ms üzerinde uyarı.
DRIFT_WARN_MS = 200.0


# ---------------------------------------------------------------------------
# Madde 244 — SHA-256 karar zinciri
# ---------------------------------------------------------------------------
def _digest(prev_hash: str, payload: str) -> str:
    """SHA-256(prev || payload). AYIRAÇ ZORUNLUDUR: onsuz ("ab","c") ile ("a","bc")
    AYNI özeti verir ve zincir çakıştırılabilir hâle gelir (uzunluk-uzatma sınıfı)."""
    return hashlib.sha256(f"{prev_hash}\x1f{payload}".encode()).hexdigest()


def _canonical(record: dict) -> str:
    """Kaydın KANONİK metni: sıralı anahtar, ayıraçsız boşluk, ASCII-kaçışsız.

    Kanoniklik olmadan aynı sözlük iki farklı JSON metnine ve dolayısıyla iki farklı
    özete gidebilir (anahtar sırası Python sürümüne/eklenme sırasına bağlıdır) →
    doğrulama SAHTE olarak başarısız olurdu.
    """
    return json.dumps(record, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))


def _sonlulastir(x):
    """Tur-134 (BULGU-134-K17, Gemini 7. denetim): `NaN`/`Infinity` geçersiz JSON'dur (RFC 8259) ve zinciri okuyan
    standart araçları kırar (`_canonical` eski halkaları bit-denk doğrulayabilmek için `allow_nan`ı açık tutar).
    YENİ halkada sonlu olmayan sayı `None` olur (ölçüm yokluğu); yapı ve diğer alanlar aynen kalır."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _sonlulastir(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_sonlulastir(v) for v in x]
    return x


class _YinelenenAnahtar(ValueError):
    """Zincir satırında aynı JSON anahtarı birden çok kez geçiyor."""


def _tekil_anahtar(ciftler: list) -> dict:
    """`json.loads` son-anahtar-kazanır kuralıyla yinelenen anahtarı SESSİZCE düşürür; doğrulamada reddedilir."""
    d: dict = {}
    for k, v in ciftler:
        if k in d:
            raise _YinelenenAnahtar(f"yinelenen JSON anahtarı: {k}")
        d[k] = v
    return d


def son_halka(path: Path | str | None = None) -> tuple[str, int]:
    """Zincirin son (hash, seq) ikilisi; dosya yok/boş/bozuksa `(GENESIS, 0)`.

    **SON SATIR okunur, dosya TARANMAZ.** İlk sürüm `append` başına dosyayı İKİ KEZ
    baştan sona geziyordu (bir kez son hash için, bir kez `seq` saymak için) → zincir
    büyüdükçe ekleme maliyeti O(n), zincirin ömrü boyunca O(n²) oluyordu. Bu, Tur-35'in
    `_tail_lines` dersinin ta kendisidir ve doğru desen zaten depoda: `atomic_io.
    tail_lines` (ölçüldü 9,7-86×). `seq` KAYDIN İÇİNDEDİR, sayılması gerekmez.
    """
    p = Path(path) if path is not None else CHAIN_PATH
    try:
        if not p.exists() or p.stat().st_size == 0:
            return GENESIS, 0
        # Tur-130 (BULGU-130-20, Gemini 3. denetim): `tail_lines` OSError'ı `[]` ile YUTUYORDU → DOLU zincir geçici
        # PermissionError (OneDrive/AV) aldığında aşağıdaki dal (GENESIS, 0) dönüp zinciri çatallıyordu — Tur-128'in
        # koruması tam da bu yoldan atlanıyordu. Hata artık yükselir; dolu dosyada boş-olmayan satır yoksa da bozuk.
        satirlar = tail_lines(p, 1, hata_firlat=True)
        if not satirlar:
            # Tur-135 (BULGU-135-8M4, Gemini 8. denetim): yalnız boşluktan oluşan dosyada `verify` ok=True, n=0 derken
            # `append` kalıcı reddediyordu (çelişki). Boşluk-yalnız dosya BOŞ zincirdir → GENESIS.
            if not p.read_bytes().strip():
                return GENESIS, 0
            raise ValueError("dolu zincir dosyasında okunabilir halka yok")
        son = json.loads(satirlar[-1])
        return str(son["hash"]), int(son["seq"]) + 1
    except (OSError, ValueError, KeyError, TypeError) as e:
        # Tur-128 (BULGU-128-67, Gemini 3. tur): DOLU bir zincirin son halkası okunamıyorsa (geçici kilit/OSError,
        # yarım satır) GENESIS'ten devam etmek zinciri KALICI olarak çatallardı (yeni seq 0, prev GENESIS → verify
        # o satırda kırık). Ekleme reddedilir; çağıran (append) None döner ve bir sonraki olayda yeniden dener.
        raise _ZincirOkunamadi(f"{type(e).__name__}: {e}") from e


class _ZincirOkunamadi(OSError):
    """Dolu zincirin son halkası okunamadı (ekleme yapılmaz)."""


# Tur-128 (BULGU-128-67): `son_halka` + yazma arası SÜREÇ İÇİ kritik bölge. 8 tarama thread'i aynı anda ekleyince ikisi
# aynı son halkayı okuyup aynı seq/prev ile yazıyor, zincir kalıcı çatallanıyordu. (Süreçler arası tek yazar: ana süreç.)
_EKLEME_KILIDI = threading.Lock()


def last_hash(path: Path | str | None = None) -> str:
    """Zincirin son halkası; dosya yok/boş ise GENESIS (okunamıyorsa da GENESIS — yalnız gösterim içindir)."""
    try:
        return son_halka(path)[0]
    except _ZincirOkunamadi:
        return GENESIS


def append(record: dict, path: Path | str | None = None) -> dict | None:
    """Kaydı zincire ekle: `{ts, seq, prev, payload, hash}` satırı yazılır.

    `ts` UTC ISO-8601'dir ve ÖZETE DAHİLDİR (zaman damgasını sonradan değiştirmek de
    zinciri kırmalıdır). Yazma APPEND-ONLY'dur ve `atomic_io` yolu BİLEREK
    kullanılmaz: atomik-değiştirme dosyanın TAMAMINI yeniden yazar, oysa bu defterin
    tüm amacı yeniden-yazılmamaktır. Ek satır tek bir `write` çağrısıyla gider.
    """
    p = Path(path) if path is not None else CHAIN_PATH
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        # Tur-130 (BULGU-130-20): süreç-içi kilit tek başına yetmiyordu (pano/gece görevi ayrı süreçte ekleyebilir);
        # dosya kilidi süreçler arası aynı (prev, seq) yarışını kapatır.
        with _EKLEME_KILIDI, dosya_kilidi(p):
            onceki, seq = son_halka(p)
            govde = {
                "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
                "seq": seq,
                "prev": onceki,
                "payload": _sonlulastir(record),
            }
            govde["hash"] = _digest(onceki, _canonical(govde))
            # Tur-134 (BULGU-134-K17): son satır `\n` ile bitmiyorsa (yarım kapanış / editör) yeni halka bir öncekinin
            # UCUNA yapışıp iki halkayı tek bozuk satıra çeviriyor, zincir kalıcı `OKUNAMADI` oluyordu. Önce satır kapatılır.
            onek = ""
            if p.exists() and p.stat().st_size > 0:
                with open(p, "rb") as fb:
                    fb.seek(-1, 2)
                    if fb.read(1) != b"\n":
                        onek = "\n"
            with open(p, "a", encoding="utf-8") as f:
                f.write(onek + _canonical(govde) + "\n")
        return govde
    except (OSError, ValueError, TypeError) as e:
        logger.warning(f"[zincir] eklenemedi: {type(e).__name__}: {e}")
        return None


def verify(path: Path | str | None = None) -> dict:
    """Zinciri baştan sona doğrula. İLK bozuk halkanın indeksi raporlanır.

    Dönen `ok=False` iken `broken_at` HANGİ satırın kırıldığını söyler — "zincir
    bozuk" demek yeterli değildir, operatörün nereye bakacağını bilmesi gerekir.
    """
    p = Path(path) if path is not None else CHAIN_PATH
    if not p.exists():
        return {"ok": True, "n": 0, "reason": "DOSYA_YOK", "broken_at": None}
    onceki = GENESIS
    n = 0
    i = 0
    try:
        with open(p, encoding="utf-8") as f:
            for i, satir in enumerate(f):
                if not satir.strip():
                    continue
                # Tur-134 (BULGU-134-K17, Gemini 7. denetim): ham satır KANONİK metne birebir eşit olmalı ve yinelenen
                # anahtar taşımamalı. Eskiden `"payload":{SAHTE},"payload":{gerçek}` enjekte edilmiş satır (ilk anahtarı
                # okuyan araçlar/grep SAHTE'yi görür) son-anahtar-kazanır kuralıyla `ok=True` geçiyordu.
                try:
                    kayit = json.loads(satir, object_pairs_hook=_tekil_anahtar)
                except _YinelenenAnahtar:
                    return {"ok": False, "n": n, "broken_at": i, "reason": "YINELENEN_ANAHTAR", "broken_seq": None}
                if not isinstance(kayit, dict):
                    raise ValueError("Zincir kaydı nesne olmalı")
                # Tur-128 (BULGU-128-67): şema ve sıra da doğrulanır — özete girmeyen fazladan üst-düzey anahtar
                # (enjeksiyon) ve bozuk/atlanmış `seq` eskiden ok=True geçiyordu.
                if set(kayit) != {"ts", "seq", "prev", "payload", "hash"}:
                    return {"ok": False, "n": n, "broken_at": i, "reason": "SEMA_UYUSMUYOR",
                            "broken_seq": kayit.get("seq")}
                # Tur-135 (BULGU-135-8M4): `False == 0`, `True == 1`, `0.0 == 0` → `"seq": false` ok=True geçiyordu.
                if type(kayit.get("seq")) is not int or kayit.get("seq") != n:
                    return {"ok": False, "n": n, "broken_at": i, "reason": "SEQ_UYUSMUYOR",
                            "broken_seq": kayit.get("seq")}
                govde = {k: kayit[k] for k in ("ts", "seq", "prev", "payload")}
                beklenen = _digest(onceki, _canonical(govde))
                if kayit.get("prev") != onceki:
                    return {"ok": False, "n": n, "broken_at": i,
                            "reason": "PREV_UYUSMUYOR", "broken_seq": kayit.get("seq")}
                if kayit.get("hash") != beklenen:
                    return {"ok": False, "n": n, "broken_at": i,
                            "reason": "HASH_UYUSMUYOR", "broken_seq": kayit.get("seq")}
                # Özet tutsa bile ham metin kanonik değilse (boşluk/sıra oynatılmış, araçlara farklı görünen satır) kırık.
                if satir.rstrip("\r\n") != _canonical(kayit):
                    return {"ok": False, "n": n, "broken_at": i, "reason": "KANONIK_DEGIL",
                            "broken_seq": kayit.get("seq")}
                onceki = str(kayit["hash"])
                n += 1
    except (OSError, ValueError, KeyError) as e:
        # Tur-135 (BULGU-135-8M4): diğer dallar `broken_at` = DOSYA satırı (0 tabanlı) verirken bu dal halka sayacını
        # veriyordu → boş satırlardan sonra yanlış satıra işaret ediyordu.
        return {"ok": False, "n": n, "broken_at": i, "reason": f"OKUNAMADI:{type(e).__name__}"}
    return {"ok": True, "n": n, "head": onceki, "broken_at": None, "reason": None}


def merkle_root(path: Path | str | None = None) -> str | None:
    """Tüm halkaların Merkle kökü — dışarı taşınacak TEK mühür.

    Tek sayıda düğüm kalan seviyede SON düğüm KENDİSİYLE eşlenir (yaygın konvansiyon).
    Bu, bilinen bir CVE sınıfının (Bitcoin CVE-2012-2459, aynı kökü veren iki farklı
    ağaç) kaynağıdır; burada zincirin sırası ZATEN `prev` ile kilitli olduğu için
    saldırı yüzeyi yoktur — yine de sözleşme yazılıdır ki bir sonraki tur bu kökü
    başka bir bağlamda yeniden kullanmasın.
    """
    p = Path(path) if path is not None else CHAIN_PATH
    try:
        if not p.exists():
            return None
        with open(p, encoding="utf-8") as f:
            yapraklar = [str(json.loads(s)["hash"]) for s in f if s.strip()]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not yapraklar:
        return None
    seviye = yapraklar
    while len(seviye) > 1:
        if len(seviye) % 2:
            seviye = [*seviye, seviye[-1]]
        seviye = [hashlib.sha256((seviye[i] + seviye[i + 1]).encode()).hexdigest()
                  for i in range(0, len(seviye), 2)]
    return seviye[0]


def seal(path: Path | str | None = None) -> dict:
    """Gün sonu mührü: doğrulama + Merkle kökü tek çağrıda (operatöre taşınacak özet).

    Tur-134 (BULGU-134-K17): iki okuma (verify → merkle_root) kilitsizdi; araya bir `append` girince mühürdeki
    `n`/`head` N. halkaya, `merkle_root` (N+1). halkaya ait oluyordu (kendi içinde çelişkili mühür). Artık iki okuma
    da `append` ile AYNI kilitler altında yapılır."""
    p = Path(path) if path is not None else CHAIN_PATH
    if not p.exists():
        # Tur-135 (BULGU-135-8M4): olmayan yolda `dosya_kilidi` dizini ve `.lock` dosyasını OLUŞTURUYORDU (salt-okunur
        # mühür çağrısının diske yan etkisi). Dosya yoksa mühürlenecek bir şey yoktur.
        return {**verify(p), "merkle_root": None}
    try:
        with _EKLEME_KILIDI, dosya_kilidi(p):
            d = verify(p)
            d["merkle_root"] = merkle_root(p) if d.get("ok") else None
    except OSError as e:
        return {"ok": False, "n": 0, "broken_at": None, "reason": f"KILIT:{type(e).__name__}", "merkle_root": None}
    return d


# ---------------------------------------------------------------------------
# Madde 242 — NTP saat kayması
# ---------------------------------------------------------------------------
def clock_drift(server: str = NTP_SERVER, timeout: float = NTP_TIMEOUT) -> dict:
    """Yerel saat ile NTP sunucusu arasındaki kayma (ms). ÖLÇÜMDÜR, kapı DEĞİLDİR.

    SNTP (RFC 4330) gecikme-düzeltmeli tahmin:

        offset = ((T2 − T1) + (T3 − T4)) / 2      ·      roundtrip = (T4 − T1) − (T3 − T2)

    Tek yönlü farkı offset saymak (yaygın kısayol) ağ gecikmesinin YARISINI saat
    kayması diye raporlar; 60 ms'lik bir turda bu 30 ms'lik hayalet kayma demektir ve
    200 ms eşiğinin altında bile ölçümü sistematik olarak kaydırır.

    Ağ yoksa/zaman aşımında `measured=False` + `reason` döner — 0,0 ms DÖNMEZ
    ("sıfır kayma" ile "ölçemedim" aynı şey değildir; Tur-31 kuralı).
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Tur-161 (11D-1): NaN/Inf/<=0/dev timeout OverflowError vermeden güvenli varsayılana düşer
        t_sec = float(timeout)
        if not (0.0 < t_sec <= 60.0):
            t_sec = float(NTP_TIMEOUT)
        s.settimeout(t_sec)
        t1 = time.time()
        # Tur-130 (BULGU-130-32): istemcinin GÖNDERME damgası (40-47) yazılır; sunucu onu ORİJİN (24-31) olarak
        # yankılar → yanıt bu isteğe ait mi denetlenir (rastgele/sahte paket kabul edilmez).
        t1_ntp = t1 + NTP_EPOCH_DELTA
        nonce = struct.pack("!II", int(t1_ntp), int((t1_ntp % 1.0) * 2 ** 32))
        paket = b"\x1b" + 39 * b"\0" + nonce
        s.sendto(paket, (server, NTP_PORT))
        veri, _ = s.recvfrom(48)
        t4 = time.time()
    except (OSError, ValueError, TypeError, OverflowError) as e:   # socket.timeout ⊂ OSError (UP041)
        return {"measured": False, "reason": f"{type(e).__name__}", "server": server,
                "offset_ms": None, "roundtrip_ms": None, "warn": False}
    finally:
        s.close()
    if len(veri) < 48:
        return {"measured": False, "reason": "KISA_PAKET", "server": server,
                "offset_ms": None, "roundtrip_ms": None, "warn": False}
    # RFC 4330 paket düzeni — OFSETLER KRİTİKTİR: 16-23 referans, 24-31 ORİJİN
    # (bizim gönderdiğimizin yankısı), **32-39 ALINMA (T2)**, 40-47 GÖNDERME (T3).
    # T2'yi 24'ten okuyan bir uygulama, gönderdiğimiz SIFIR damgayı okur ve offset'i
    # NTP dönem farkı kadar (−2.208.988.800 s) kaydırır — ölçüldü: −1,99e12 ms.
    # Tur-130 (BULGU-130-32): RFC 4330 §5 — LI = 3 (saat senkron değil), stratum 0 (Kiss-o'-Death) ya da > 15,
    # sunucu-dışı kip, sıfır gönderme damgası ya da orijin yankısı tutmayan yanıt GEÇERSİZDİR. Eskiden KoD paketi
    # measured=True, offset −4e12 ms ile sahte kayma alarmı veriyordu.
    li, kip, stratum = veri[0] >> 6, veri[0] & 0x7, veri[1]
    rx_s, rx_f, tx_s, tx_f = struct.unpack("!IIII", veri[32:48])
    # Tur-131 (BULGU-131-B4): ALINMA damgası da sıfır olamaz (t2 = −NTP_EPOCH_DELTA → −2e12 ms sahte kayma).
    if li == 3 or not (1 <= stratum <= 15) or kip not in (4, 5) or tx_s == 0 or rx_s == 0 \
            or veri[24:32] != nonce:
        return {"measured": False, "reason": "GECERSIZ_NTP_YANITI", "server": server,
                "offset_ms": None, "roundtrip_ms": None, "warn": False}
    t2 = (rx_s - NTP_EPOCH_DELTA) + rx_f / 2 ** 32
    t3 = (tx_s - NTP_EPOCH_DELTA) + tx_f / 2 ** 32
    offset = ((t2 - t1) + (t3 - t4)) / 2.0
    gidis_donus = (t4 - t1) - (t3 - t2)
    ms = offset * 1000.0
    return {
        "measured": True,
        "reason": None,
        "server": server,
        "offset_ms": ms,
        "roundtrip_ms": gidis_donus * 1000.0,
        "warn": abs(ms) > DRIFT_WARN_MS,
        "threshold_ms": DRIFT_WARN_MS,
    }


def _cli() -> None:                              # pragma: no cover - operatör aracı
    import argparse

    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    ap = argparse.ArgumentParser(description="Karar zinciri doğrulaması + saat kayması")
    ap.add_argument("--verify", action="store_true", help="zinciri doğrula")
    ap.add_argument("--seal", action="store_true", help="doğrula + Merkle kökü bas")
    ap.add_argument("--clock", action="store_true", help="NTP saat kaymasını ölç")
    a = ap.parse_args()
    if a.clock or not (a.verify or a.seal):
        d = clock_drift()
        if d["measured"]:
            print(f"Saat kayması: {d['offset_ms']:+.1f} ms "
                  f"(tur {d['roundtrip_ms']:.1f} ms) — "
                  f"{'UYARI' if d['warn'] else 'normal'}")
        else:
            print(f"Saat kayması ÖLÇÜLEMEDİ: {d['reason']}")
    if a.verify or a.seal:
        d = seal(CHAIN_PATH) if a.seal else verify(CHAIN_PATH)
        print(f"Zincir: {'SAĞLAM' if d['ok'] else 'BOZUK'} · {d['n']} halka"
              + (f" · ilk bozuk satır {d['broken_at']} ({d['reason']})"
                 if not d["ok"] else ""))
        if a.seal and d.get("merkle_root"):
            print(f"Merkle kökü: {d['merkle_root']}")


if __name__ == "__main__":                       # pragma: no cover
    _cli()


__all__ = ["CHAIN_PATH", "GENESIS", "append", "clock_drift", "last_hash",
           "merkle_root", "seal", "verify"]
