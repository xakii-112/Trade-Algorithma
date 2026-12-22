"""Modül ↔ test haritası (Tur-198, K5): bir modülün testlerini TUR NUMARASI bilmeden bul.

195 test dosyası `test_turNNN_*.py` adlıdır; bir modülün hangi turlarda sınandığını bilmeden testlerini bulmak zordu.
Dosyaları yeniden adlandırmak geçmişle (raporlar, CLAUDE.md, bellek) bağı koparırdı; bu araç bağı KODDAN kurar: test
dosyasının içe aktarmaları (`from nihai.x import …`, `import nihai.x as X`) ve `monkeypatch` yol dizgeleri
(`"nihai.x.y.fonk"`) ve kaynağı metin olarak okuyan testlerin dosya yolları (`"nihai/x/y.py"`) okunur. Tahmin yapılmaz:
yalnız metinde geçen ve gerçekten var olan modül yolları sayılır.

    python -m tools.test_haritasi nihai/execution/main.py          # bu modülü sınayan test dosyaları (isabet sayısıyla)
    python -m tools.test_haritasi nihai.defter_arsivi research.postmortem
    python -m tools.test_haritasi --test tests/test_tur198_bulgu_cozumleri.py   # tersi: test → modüller
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
_PAKETLER = ("nihai", "research", "tools")
_YOL = re.compile(r"\b((?:nihai|research|tools)(?:\.[A-Za-z_][A-Za-z0-9_]*)+)")
_DOSYA = re.compile(r"\b((?:nihai|research|tools)(?:[/\\][A-Za-z_][A-Za-z0-9_]*)+)\.py\b")   # kaynak-metin testleri (K1)
_FROM = re.compile(r"^[ \t]*from[ \t]+((?:nihai|research|tools)(?:\.\w+)*)[ \t]+import[ \t]+(\([^)]*\)|[^\n#]+)",
                   re.MULTILINE)


def _modul_mu(ad: str, kok: Path) -> bool:
    yol = kok / Path(*ad.split("."))
    return yol.with_suffix(".py").is_file() or (yol / "__init__.py").is_file()


def _en_uzun_modul(ad: str, kok: Path) -> str | None:
    """`nihai.execution.main.scan_symbol` → `nihai.execution.main` (gerçekten var olan en uzun modül öneki)."""
    parca = ad.split(".")
    for n in range(len(parca), 1, -1):
        aday = ".".join(parca[:n])
        if _modul_mu(aday, kok):
            return aday
    return None


def test_modulleri(metin: str, kok: Path = KOK) -> Counter[str]:
    """Bir test dosyası metninde geçen modüller → isabet sayısı (içe aktarma + noktalı yol dizgeleri)."""
    out: Counter[str] = Counter()
    for m in _FROM.finditer(metin):                       # from nihai.execution import main as M  → nihai.execution.main
        taban = m.group(1)
        for ad in m.group(2).strip("()").split(","):
            ad = ad.split(" as ")[0].strip()
            if ad and _modul_mu(f"{taban}.{ad}", kok):
                out[f"{taban}.{ad}"] += 1
    for m in _YOL.finditer(metin):
        mod = _en_uzun_modul(m.group(1), kok)
        if mod:
            out[mod] += 1
    for m in _DOSYA.finditer(metin):                      # "nihai/execution/main.py" (dosyayı metin olarak okuyan test)
        mod = normallestir(m.group(1), kok)
        if _modul_mu(mod, kok):
            out[mod] += 1
    return out


def normallestir(hedef: str, kok: Path = KOK) -> str:
    """`nihai/execution/main.py` | `nihai\\execution\\main.py` | `nihai.execution.main` → `nihai.execution.main`."""
    h = hedef.replace("\\", "/").removesuffix(".py").removesuffix("/__init__").strip("/")
    return h.replace("/", ".")


def harita(kok: Path = KOK) -> dict[str, Counter[str]]:
    """test dosyası adı → modül sayacı (tüm `tests/test_*.py`)."""
    return {p.name: test_modulleri(p.read_text(encoding="utf-8", errors="replace"), kok)
            for p in sorted((kok / "tests").glob("test_*.py"))}


def modulun_testleri(modul: str, kok: Path = KOK) -> list[tuple[str, int]]:
    """Modülü (alt modülleri dahil) anan test dosyaları, isabete göre azalan."""
    m = normallestir(modul, kok)
    sonuc = []
    for ad, sayac in harita(kok).items():
        n = sum(v for k, v in sayac.items() if k == m or k.startswith(m + "."))
        if n:
            sonuc.append((ad, n))
    return sorted(sonuc, key=lambda x: (-x[1], x[0]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Modül ↔ test haritası (içe aktarma + monkeypatch yolları)")
    ap.add_argument("hedef", nargs="*", help="modül yolu ya da noktalı adı")
    ap.add_argument("--test", help="tersi: bu test dosyasının andığı modüller")
    a = ap.parse_args(argv)
    if a.test:
        p = Path(a.test)
        p = p if p.is_absolute() else KOK / p
        for mod, n in test_modulleri(p.read_text(encoding="utf-8", errors="replace")).most_common():
            print(f"{n:5d}  {mod}")
        return 0
    if not a.hedef:
        ap.error("bir modül ya da --test ver")
    for h in a.hedef:
        satirlar = modulun_testleri(h)
        print(f"{normallestir(h)} — {len(satirlar)} test dosyası")
        for ad, n in satirlar:
            print(f"{n:5d}  tests/{ad}")
    return 0


if __name__ == "__main__":
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    raise SystemExit(main())
