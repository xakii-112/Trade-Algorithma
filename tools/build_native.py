"""build_native.py — `nihai/native/quant_cekirdek.c`yi paylaşılan kütüphaneye derle (Tur-129).

Kullanım:
    python -m tools.build_native            # derle + öz-sınama (C ↔ Python bit-denklik)
    python -m tools.build_native --kontrol  # derlemeden durum bas (çıkış 1 = yerel çekirdek etkin değil)

Derleyici sırası: `NIHAI_CC` → `CC` → clang → gcc → cc (PATH'te ilk bulunan). Bayraklar BİLİNÇLİ:
`-O2 -std=c11 -ffp-contract=off -fno-fast-math` — FMA kasılması ve hızlı-matematik bit-denkliği
bozar (Python referansı ayrı çarpma + toplama yapar). `-march=native` YOK: ikili başka makinede de
koşmalı ve hedef FMA destekliyse bile kasılma kapalı kalmalı. Windows'ta yalnız UCRT api-set'leri +
KERNEL32'ye bağlanır (gcc ise `-static-libgcc`).

Çıktı adı kaynağın özetini taşır (`_quant_cekirdek_<özet>.dll`): eski ikili yeni kaynakla asla
eşleşmez ve çalışan bir süreç eski DLL'i kilitlese bile yenisi yan yana yazılır. Eski ikililer
silinmeye çalışılır; kilitli olan (bir süreç yüklemiş) yerinde kalır ve kullanılmaz.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))

from nihai import native  # noqa: E402

BAYRAKLAR = ["-O2", "-std=c11", "-ffp-contract=off", "-fno-fast-math", "-shared"]


def derleyici_bul() -> str | None:
    for ad in (os.environ.get("NIHAI_CC"), os.environ.get("CC"), "clang", "gcc", "cc"):
        if ad and shutil.which(ad):
            return shutil.which(ad)
    return None


def komut(cc: str, kaynak: Path, cikti: Path, ozet: str) -> list[str]:
    k = [cc, *BAYRAKLAR, f'-DNQ_KAYNAK_OZETI="{ozet}"', "-o", str(cikti), str(kaynak)]
    if os.name != "nt":
        k[1:1] = ["-fPIC"]
        k.append("-lm")
    elif "gcc" in Path(cc).name.lower():
        k.append("-static-libgcc")
    return k


def derle(cc: str | None = None) -> Path:
    cc = cc or derleyici_bul()
    if cc is None:
        raise RuntimeError("C derleyicisi bulunamadı (clang/gcc/cc ya da NIHAI_CC). Python yedeği çalışır.")
    ozet = native.kaynak_ozeti()
    hedef = native.kutuphane_yolu(ozet)
    with tempfile.TemporaryDirectory() as td:
        gecici = Path(td) / hedef.name
        sonuc = subprocess.run(komut(cc, native.KAYNAK, gecici, ozet), capture_output=True, text=True)
        if sonuc.returncode != 0:
            raise RuntimeError(f"derleme başarısız ({cc}):\n{sonuc.stderr}")
        # Tur-130 (BULGU-130-10): eskiden hedef VARSA (yarım/0 bayt/başka bayraklı aynı adlı ikili) yeni derleme çöpe
        # atılıp yine "derlendi" basılıyordu; kopya da hedefe doğrudan yazıldığından eşzamanlı yükleyici yarım DLL
        # görebiliyordu. Artık aynı dizinde geçici ada kopyalanıp os.replace ile ATOMİK değiştirilir. Windows'ta
        # yüklü DLL'in üstüne yazılamaz (PermissionError) → o durumda yüklü (aynı özetli, öz-sınamadan geçecek) kalır.
        ara = hedef.with_name(hedef.name + f".{os.getpid()}.tmp")
        shutil.copyfile(gecici, ara)
        try:
            os.replace(ara, hedef)
        except PermissionError:
            ara.unlink(missing_ok=True)
            if not hedef.exists():
                raise
    for eski in native.DIZIN.glob(f"{native.ON_EK}*{native.UZANTI}"):
        if eski != hedef:
            try:
                eski.unlink()
            except OSError:
                pass  # bir süreç yüklemiş (Windows kilidi) — adı eşleşmediği için zaten kullanılmaz
    return hedef


def oz_sinama() -> list[str]:
    """C ↔ Python: bit-denk üç çekirdek + gradyan/süzgeç toleransı. Dönüş: hata listesi."""
    from nihai.ai import advanced_math as am
    from nihai.ai import quant_math as qm

    hatalar: list[str] = []
    rng = np.random.default_rng(129)
    r = rng.standard_t(5, 1500) * 0.4
    yerel = native.egarch_yol(r, 0.02, 0.12, -0.07, 0.95, 0.1, qm._EABS_Z)
    py = qm._egarch_logs2_path_py(0.02, 0.12, -0.07, 0.95, r, 0.1)
    if yerel is None or not np.array_equal(yerel, py):
        hatalar.append("egarch_yol bit-denk değil")
    p = np.array([0.001, 0.5, 0.05, 0.08, 0.9])
    if native.garch_m_nll(r * 0.01, 0.001, 0.5, 0.05, 0.08, 0.9, 1e-4) != qm._garch_m_neg_loglik_py(p, r * 0.01, 1e-4):
        hatalar.append("garch_m_nll bit-denk değil")
    t = np.sort(rng.uniform(0, 500, 800))
    yerel_a = native.hawkes_a(t, 1.7)
    if yerel_a is None or not np.array_equal(yerel_a, am._hawkes_a_py(t, 1.7)):
        hatalar.append("hawkes_a bit-denk değil")
    for model, th in (("garch", [0.05, 0.08, 0.9]), ("gjr", [0.05, 0.04, 0.08, 0.88]),
                      ("egarch", [0.0, 0.12, -0.07, 0.95])):
        c = native.garch_nll_grad(model, r, np.array(th), 1.0)
        p_ = native.garch_nll_grad_py(model, r, np.array(th), 1.0)
        if c is None or p_ is None or abs(c[0] - p_[0]) > 1e-9 * abs(p_[0]) \
                or not np.allclose(c[1], p_[1], rtol=1e-9, atol=1e-9):
            hatalar.append(f"garch_nll_grad[{model}] Python referansından ayrışıyor")
        # Tur-191: Student-t parçaları BİT-DENK
        ct = native.garch_t_parca(model, r, np.array(th), 1.0, native.EABS_Z, 6.0)
        pt = native.garch_t_parca_py(model, r, np.array(th), 1.0, native.EABS_Z, 6.0)
        if ct is None or pt is None or ct[0] != pt[0] or not np.array_equal(ct[1], pt[1]):
            hatalar.append(f"garch_t_parca[{model}] bit-denk değil")
    # Tur-191: CAViaR yolu + Nelder-Mead BİT-DENK
    rc = r / r.std()
    v0 = float(-np.percentile(rc, 1.0))
    for tip, x0 in (("sav", [0.1 * v0, 0.9, 0.1]), ("as", [0.1 * v0, 0.9, 0.05, 0.15])):
        yc, yp = native.caviar_yol(tip, rc, np.array(x0), v0), native.caviar_yol_py(tip, rc, np.array(x0), v0)
        if yc is None or yp is None or not np.array_equal(yc, yp):
            hatalar.append(f"caviar_yol[{tip}] bit-denk değil")
        nc = native.caviar_nm(tip, rc, v0, 0.01, np.array(x0))
        npy = native.caviar_nm_py(tip, rc, v0, 0.01, np.array(x0))
        if nc is None or npy is None or not np.array_equal(nc[0], npy[0]) or nc[1:] != npy[1:]:
            hatalar.append(f"caviar_nm[{tip}] bit-denk değil")
    return hatalar


def main(argv: list[str] | None = None) -> int:
    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kontrol", action="store_true", help="derleme yapma, durumu bas")
    a = ap.parse_args(argv)
    if a.kontrol:
        d = native.durum()
        print(d)
        return 0 if d.get("etkin") else 1
    hedef = derle()
    d = native.yeniden_yukle()
    print(f"derlendi: {hedef.name}  ({hedef.stat().st_size:,} bayt)  durum: {d['neden']}")
    if not d.get("etkin"):
        return 1
    hatalar = oz_sinama()
    for h in hatalar:
        print("HATA:", h)
    print("öz-sınama:", "GEÇTİ" if not hatalar else f"{len(hatalar)} HATA")
    if not hatalar:
        return 0
    # Tur-200 (17Y-7): öz-sınamadan KALAN ikili diskte doğru özetli adla duruyordu → sonraki her süreç (canlı ana süreç
    # dahil) onu "etkin" diye yükleyip Python referansından ayrışan sonuç üretiyordu; çıkış kodu 1 bunu durdurmuyordu.
    # Reddedilen ikili yüklenmeyen bir ada taşınır (taşınamazsa silinir) ve yükleyici Python yedeğine döner.
    # Windows'ta bu süreç DLL'i yüklü tuttuğu için önce tanıtıcı serbest bırakılır (yüklü DLL taşınamaz/silinemez).
    # Not: modüldeki önbellek özniteliği `_lib`dir (`_LIB` değil); ikisi de denenir.
    for ad in ("_lib", "_LIB"):
        lib = getattr(native, ad, None)
        if lib is None:
            continue
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(lib._handle))
            except (AttributeError, OSError):
                pass
        setattr(native, ad, None)
    red = hedef.with_suffix(hedef.suffix + ".reddedildi")
    try:
        hedef.replace(red)
        print(f"reddedildi: {hedef.name} → {red.name} (Python yedeği etkin)")
    except OSError:
        try:
            hedef.unlink(missing_ok=True)
            print(f"reddedildi: {hedef.name} silindi (Python yedeği etkin)")
        except OSError:
            print(f"UYARI: {hedef.name} taşınamadı/silinemedi — elle kaldırın")
    native.yeniden_yukle()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
