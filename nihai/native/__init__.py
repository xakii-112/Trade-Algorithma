"""Tur-129: quant çekirdeklerinin C karşılıkları (ctypes) + saf Python yedeği.

NEDEN AYRI BİR DİL: `quant_cekirdek.c`deki her döngü doğrusal OLMAYAN sıralı bir özyinelemedir
(EGARCH log-varyansı, GARCH-M olabilirliği, Hawkes A_i, GARCH ailesinin analitik gradyanı). numpy
bunları vektörleştiremez, `lfilter`a indirgenemezler; Python'da her adım yorumlayıcıdan geçer.

TASARIM KURALLARI
- **Ek bağımlılık YOK.** `ctypes` standart kütüphanededir; derleme `python -m tools.build_native`
  (clang/gcc/cc — makinede hangisi varsa). DLL yalnız UCRT api-set'lerine + KERNEL32'ye bağlıdır.
- **Python yedeği her zaman vardır** ve referans uygulamadır. Kütüphane yoksa / bayatsa /
  `NIHAI_NATIVE=0` ise her sarmalayıcı `None` döndürür ve çağıran kendi Python yolunu koşar.
- **Bayat ikili YÜKLENMEZ.** Dosya adı kaynağın SHA-256 özetini taşır (`_quant_cekirdek_<özet>.dll`):
  `.c` değişince eski ikili adıyla eşleşmez. İkili ayrıca derlenirken gömülen özeti döndürür
  (`nq_kaynak_ozeti`) ve ABI sürümünü (`nq_abi`) — ikisi de eşleşmeden yüklenmez. Özetli ad Windows'un
  "yüklü DLL'in üstüne yazılamaz" kilidini de çözer: çalışan pano eskisini tutarken yenisi yan yana derlenir.
- **Bit-denklik:** `egarch_yol`, `garch_m_nll`, `hawkes_a` Python referansıyla `np.array_equal`dir
  (tests/test_tur129_*). Hata kodu dönen bir C çağrısında sarmalayıcı `None` döndürür → Python yolu
  koşar ve Python'un kendi istisnası/cezası AYNEN oluşur.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import sys
import threading
from pathlib import Path

import numpy as np

ABI = 2          # Tur-191: Student-t GARCH parçaları + CAViaR yolu/kaybı/Nelder-Mead
DIZIN = Path(__file__).resolve().parent
KAYNAK = DIZIN / "quant_cekirdek.c"
UZANTI = ".dll" if os.name == "nt" else (".dylib" if sys.platform == "darwin" else ".so")
ON_EK = "_quant_cekirdek_"
EABS_Z = 0.7978845608028654  # sqrt(2/pi) — quant_math._EABS_Z ile AYNI (testte kilitli)

_P = ctypes.POINTER(ctypes.c_double)
_kilit = threading.Lock()
_lib: ctypes.CDLL | None = None
_durum: dict | None = None


def kaynak_ozeti(yol: Path | None = None) -> str:
    """Kaynağın satır sonundan bağımsız SHA-256 özetinin ilk 16 hanesi (CRLF → LF; OneDrive/git
    satır sonunu değiştirse de aynı kaynak aynı özeti verir)."""
    veri = (yol or KAYNAK).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(veri).hexdigest()[:16]


def kutuphane_yolu(ozet: str | None = None) -> Path:
    return DIZIN / f"{ON_EK}{ozet or kaynak_ozeti()}{UZANTI}"


def _imzala(lib: ctypes.CDLL) -> None:
    i64, i32, d = ctypes.c_int64, ctypes.c_int32, ctypes.c_double
    lib.nq_abi.restype = i32
    lib.nq_abi.argtypes = []
    lib.nq_kaynak_ozeti.restype = ctypes.c_char_p
    lib.nq_kaynak_ozeti.argtypes = []
    lib.nq_egarch_yol.restype = i32
    lib.nq_egarch_yol.argtypes = [_P, i64, d, d, d, d, d, d, _P]
    lib.nq_garch_m_nll.restype = i32
    lib.nq_garch_m_nll.argtypes = [_P, i64, d, d, d, d, d, d, _P]
    lib.nq_hawkes_a.restype = i32
    lib.nq_hawkes_a.argtypes = [_P, i64, d, _P]
    lib.nq_garch_nll_grad.restype = i32
    lib.nq_garch_nll_grad.argtypes = [i32, _P, i64, _P, d, d, _P, _P]
    lib.nq_garch_suz.restype = i32
    lib.nq_garch_suz.argtypes = [i32, _P, i64, _P, d, d, _P]
    lib.nq_garch_t_parca.restype = i32
    lib.nq_garch_t_parca.argtypes = [i32, _P, i64, _P, d, d, d, _P, _P]
    lib.nq_caviar_yol.restype = i32
    lib.nq_caviar_yol.argtypes = [i32, _P, i64, _P, d, _P]
    lib.nq_caviar_kayip.restype = i32
    lib.nq_caviar_kayip.argtypes = [i32, _P, i64, _P, d, d, _P]
    lib.nq_caviar_nm.restype = i32
    lib.nq_caviar_nm.argtypes = [i32, _P, i64, d, d, _P, i32, d, d, _P, _P, ctypes.POINTER(ctypes.c_int32)]


def _yukle() -> tuple[ctypes.CDLL | None, dict]:
    if os.environ.get("NIHAI_NATIVE", "1").strip().lower() in ("0", "false", "off", "no"):
        return None, {"etkin": False, "neden": "kapali", "aciklama": "NIHAI_NATIVE=0"}
    try:
        ozet = kaynak_ozeti()
    except OSError as e:
        return None, {"etkin": False, "neden": "kaynak_yok", "aciklama": str(e)}
    yol = kutuphane_yolu(ozet)
    temel = {"ozet": ozet, "yol": str(yol), "dil": "C"}
    if not yol.exists():
        eski = sorted(p.name for p in DIZIN.glob(f"{ON_EK}*{UZANTI}"))
        neden = "bayat" if eski else "derlenmemis"
        return None, {**temel, "etkin": False, "neden": neden,
                      "aciklama": "python -m tools.build_native ile derleyin", "eski": eski}
    try:
        lib = ctypes.CDLL(str(yol))
        _imzala(lib)
    except (OSError, AttributeError) as e:
        return None, {**temel, "etkin": False, "neden": "yuklenemedi", "aciklama": str(e)}
    abi = int(lib.nq_abi())
    gomulu = (lib.nq_kaynak_ozeti() or b"").decode("ascii", "replace")
    if abi != ABI:
        return None, {**temel, "etkin": False, "neden": "abi_uyusmuyor", "aciklama": f"{abi} != {ABI}"}
    if gomulu != ozet:
        return None, {**temel, "etkin": False, "neden": "ozet_uyusmuyor", "aciklama": f"{gomulu} != {ozet}"}
    return lib, {**temel, "etkin": True, "neden": "etkin", "aciklama": ""}


def _al() -> ctypes.CDLL | None:
    global _lib, _durum
    if _durum is None:
        with _kilit:
            if _durum is None:
                _lib, _durum = _yukle()
    return _lib


def durum() -> dict:
    """{'etkin', 'neden', 'aciklama', 'ozet', 'yol', 'dil'} — panoda ve testte okunur."""
    _al()
    return dict(_durum or {})


def yeniden_yukle() -> dict:
    """Önbelleği at ve yeniden dene (derlemeden sonra / ortam değişkeni değişince)."""
    global _lib, _durum
    with _kilit:
        _lib, _durum = None, None
    return durum()


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(_P)


def _d(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


# ---------------------------------------------------------------------------
# Bit-denk çekirdekler (None = yerel yok YA DA C hata kodu → çağıran Python yolunu koşar)
# ---------------------------------------------------------------------------
def egarch_yol(resid: np.ndarray, omega: float, alpha: float, gamma: float, beta: float,
               logvar0: float, eabs: float) -> np.ndarray | None:
    lib = _al()
    if lib is None:
        return None
    r = _d(resid)
    if r.size == 0:
        return None          # Python referansı boş girdide IndexError atar — davranış AYNI kalsın (yedeğe düş)
    out = np.empty(r.size, dtype=np.float64)
    kod = lib.nq_egarch_yol(_ptr(r), r.size, float(omega), float(alpha), float(gamma), float(beta),
                            float(logvar0), float(eabs), _ptr(out))
    return out if kod == 0 else None


def garch_m_nll(r: np.ndarray, mu: float, delta: float, omega: float, alpha: float, beta: float,
                var0: float) -> float | None:
    """0,5·ll ya da 1e18 (Python cezasıyla aynı). None = yerel yok."""
    lib = _al()
    if lib is None:
        return None
    x = _d(r)
    if x.size == 0:
        return None          # Python referansı boş girdide IndexError atar — davranış AYNI kalsın (yedeğe düş)
    out = ctypes.c_double(0.0)
    kod = lib.nq_garch_m_nll(_ptr(x), x.size, float(mu), float(delta), float(omega), float(alpha),
                             float(beta), float(var0), ctypes.byref(out))
    return float(out.value) if kod == 0 else 1e18


def hawkes_a(t_sorted: np.ndarray, beta: float) -> np.ndarray | None:
    if isinstance(beta, bool):
        return None
    try:
        bf = float(beta)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (math.isfinite(bf) and bf > 0.0):
        return None
    lib = _al()
    if lib is None:
        return None
    t = _d(t_sorted)
    a = np.zeros(t.size, dtype=np.float64)
    if t.size == 0:
        return a
    kod = lib.nq_hawkes_a(_ptr(t), t.size, bf, _ptr(a))
    return a if kod == 0 else None


# ---------------------------------------------------------------------------
# GARCH ailesi olabilirlik + analitik gradyan (kayan pencere VaR motoru)
# ---------------------------------------------------------------------------
MODEL_KODU = {"garch": 0, "gjr": 1, "egarch": 2}
_K = {"garch": 3, "gjr": 4, "egarch": 4}


def garch_nll_grad_py(model: str, eps: np.ndarray, theta: np.ndarray, var0: float,
                      eabs: float = EABS_Z) -> tuple[float, np.ndarray] | None:
    """`nq_garch_nll_grad`in saf Python referansı (aynı işlem sırası). None = dejenere."""
    # Tur-131 (BULGU-131-B8): 2B/sütun-vektör girdi C'de düz okunur (`e.size`); burada satır satır float()
    # TypeError atıyordu → ikisi de düzleştirilir.
    if isinstance(var0, bool) or isinstance(eabs, bool):
        return None
    e = [float(v) for v in np.asarray(eps, dtype=float).reshape(-1)]
    n = len(e)
    import math
    if n == 0 or not (var0 > 0.0) or not math.isfinite(var0):
        return None              # Tur-130 (BULGU-130-1): C ile aynı sözleşme (eskiden math.log(0) ValueError)
    th = [float(v) for v in np.asarray(theta, dtype=float).reshape(-1)]
    k = _K[model]
    if len(th) != k:
        raise ValueError(f"{model} için {k} parametre beklenir")
    if not all(math.isfinite(v) for v in th):
        return None              # Tur-131 (BULGU-131-B8): n = 1'de NaN theta hiç okunmadan "geçerli" sayılıyordu
    if model == "egarch" and not math.isfinite(eabs):
        return None
    g = [0.0] * 4
    gs = [0.0] * 4
    top = 0.0
    iki_pi = 2.0 * 3.141592653589793
    if model in ("garch", "gjr"):
        w, a = th[0], th[1]
        gm = th[2] if model == "gjr" else 0.0
        b = th[3] if model == "gjr" else th[2]
        s2 = var0
        for t in range(n):
            if t > 0:
                ep = e[t - 1]
                e2 = ep * ep
                neg = 1.0 if ep < 0.0 else 0.0
                s2p = s2
                s2 = w + (a + gm * neg) * e2 + b * s2p
                if model == "garch":
                    g[0] = 1.0 + b * g[0]
                    g[1] = e2 + b * g[1]
                    g[2] = s2p + b * g[2]
                else:
                    g[0] = 1.0 + b * g[0]
                    g[1] = e2 + b * g[1]
                    g[2] = neg * e2 + b * g[2]
                    g[3] = s2p + b * g[3]
            if not (s2 > 0.0) or not math.isfinite(s2):
                return None
            e2t = e[t] * e[t]
            top += math.log(iki_pi * s2) + e2t / s2
            if t > 0:
                c = 0.5 * (1.0 - e2t / s2) / s2      # Tur-130 (BULGU-130-2) + Tur-185 (13O-4): t == 0'da g == 0
                for j in range(k):
                    gs[j] += c * g[j]
    else:
        if not math.isfinite(float(eabs)):
            return None
        w, a, gm, b = th
        h = math.log(var0)
        for t in range(n):
            if t > 0:
                hp = h
                z = e[t - 1] / math.exp(0.5 * hp)
                sgn = 1.0 if z > 0.0 else (-1.0 if z < 0.0 else 0.0)
                h = w + a * (abs(z) - eabs) + gm * z + b * hp
                if not math.isfinite(z) or not math.isfinite(h):
                    return None                  # Tur-130 (BULGU-130-3): kırpmadan ÖNCE sor
                carpan = b - 0.5 * z * (a * sgn + gm)
                if h > 50.0 or h < -50.0:
                    h = 50.0 if h > 50.0 else -50.0
                    g = [0.0, 0.0, 0.0, 0.0]
                else:
                    g = [1.0 + carpan * g[0], (abs(z) - eabs) + carpan * g[1],
                         z + carpan * g[2], hp + carpan * g[3]]
            if not math.isfinite(h):
                return None
            e2t = e[t] * e[t]
            try:
                ters = math.exp(-h)
            except OverflowError:
                return None      # Tur-131 (BULGU-131-B8): C'de exp(−h) = inf → toplam sonlu değil → kod 1 (None)
            top += h + math.log(iki_pi) + e2t * ters
            if t > 0:
                c = 0.5 * (1.0 - e2t * ters)
                for j in range(4):
                    gs[j] += c * g[j]
    if not math.isfinite(top) or not all(math.isfinite(v) for v in gs[:k]):
        return None                              # Tur-130 (BULGU-130-2): NaN gradyan dejeneredir
    return 0.5 * top, np.array(gs[:k], dtype=np.float64)


def garch_suz_py(model: str, eps: np.ndarray, theta: np.ndarray, var0: float,
                 eabs: float = EABS_Z) -> np.ndarray | None:
    """`nq_garch_suz`un saf Python referansı: n+1 koşullu varyans (sonuncusu bir adım ileri)."""
    import math
    if isinstance(var0, bool) or isinstance(eabs, bool):
        return None
    e = [float(v) for v in np.asarray(eps, dtype=float).reshape(-1)]
    th = [float(v) for v in np.asarray(theta, dtype=float).reshape(-1)]
    if len(th) != _K[model]:
        raise ValueError(f"{model} için {_K[model]} parametre beklenir")
    if not (var0 > 0.0) or not math.isfinite(var0):
        return None                              # Tur-130 (BULGU-130-1): negatif varyans üretme
    if not all(math.isfinite(v) for v in th):
        return None                              # Tur-131 (BULGU-131-B8): n = 0'da NaN theta [var0] dönüyordu
    out = [var0]
    if model in ("garch", "gjr"):
        w, a = th[0], th[1]
        gm = th[2] if model == "gjr" else 0.0
        b = th[3] if model == "gjr" else th[2]
        s2 = var0
        for ep in e:
            neg = 1.0 if ep < 0.0 else 0.0
            s2 = w + (a + gm * neg) * (ep * ep) + b * s2
            if not (s2 > 0.0) or not math.isfinite(s2):
                return None
            out.append(s2)
    else:
        if not math.isfinite(float(eabs)):
            return None
        w, a, gm, b = th
        h = math.log(var0)
        for ep in e:
            z = ep / math.exp(0.5 * h)
            h = w + a * (abs(z) - eabs) + gm * z + b * h
            if not math.isfinite(z) or not math.isfinite(h):
                return None                      # Tur-130 (BULGU-130-3): kırpmadan ÖNCE
            h = 50.0 if h > 50.0 else (-50.0 if h < -50.0 else h)
            out.append(math.exp(h))
    return np.array(out, dtype=np.float64)


def garch_nll_grad(model: str, eps: np.ndarray, theta: np.ndarray, var0: float,
                   eabs: float = EABS_Z) -> tuple[float, np.ndarray] | None:
    """NLL + analitik gradyan; yerel varsa C, yoksa Python referansı. None = dejenere yol."""
    k = _K[model]
    if np.asarray(theta).size != k:
        raise ValueError(f"{model} için {k} parametre beklenir")
    if isinstance(var0, bool) or isinstance(eabs, bool) or not (var0 > 0.0) or not math.isfinite(float(var0)):
        return None
    if model == "egarch" and not math.isfinite(float(eabs)):
        return None
    lib = _al()
    if lib is None:
        return garch_nll_grad_py(model, eps, theta, var0, eabs)
    e = _d(eps)
    th = _d(theta)
    if not np.all(np.isfinite(th)):
        return None              # Tur-131 (BULGU-131-B8): Python referansıyla aynı alan denetimi
    nll = ctypes.c_double(0.0)
    grad = np.zeros(k, dtype=np.float64)
    kod = lib.nq_garch_nll_grad(MODEL_KODU[model], _ptr(e), e.size, _ptr(th), float(var0),
                                float(eabs), ctypes.byref(nll), _ptr(grad))
    return (float(nll.value), grad) if kod == 0 else None


def garch_suz(model: str, eps: np.ndarray, theta: np.ndarray, var0: float,
              eabs: float = EABS_Z) -> np.ndarray | None:
    # Tur-130 (BULGU-130-1): boyut denetimi YOKTU → 1 elemanlı theta'dan C theta[0..3] okuyordu (yığın sınır-dışı
    # okuma, sessizce uydurma dizi). Denetim yerel/yedek AYRIMINDAN ÖNCE: iki yol da aynı istisnayı atar.
    if np.asarray(theta).size != _K[model]:
        raise ValueError(f"{model} için {_K[model]} parametre beklenir")
    if isinstance(var0, bool) or isinstance(eabs, bool) or not (var0 > 0.0) or not math.isfinite(float(var0)):
        return None
    if model == "egarch" and not math.isfinite(float(eabs)):
        return None
    lib = _al()
    if lib is None:
        return garch_suz_py(model, eps, theta, var0, eabs)
    e = _d(eps)
    th = _d(theta)
    if not np.all(np.isfinite(th)):
        return None              # Tur-131 (BULGU-131-B8): Python referansıyla aynı alan denetimi
    out = np.empty(e.size + 1, dtype=np.float64)
    kod = lib.nq_garch_suz(MODEL_KODU[model], _ptr(e), e.size, _ptr(th), float(var0), float(eabs),
                           _ptr(out))
    return out if kod == 0 else None


# ---------------------------------------------------------------------------
# Tur-191 — Student-t GARCH ailesi (kalın kuyruk)
# ---------------------------------------------------------------------------
def _gecerli_sayi(v) -> float | None:
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def garch_t_parca_py(model: str, eps: np.ndarray, theta: np.ndarray, var0: float, eabs: float,
                     nu: float) -> tuple[tuple[float, float, float], np.ndarray] | None:
    """`nq_garch_t_parca`nın saf Python referansı (aynı işlem sırası; log/log1p/exp UCRT). None = dejenere."""
    e = [float(v) for v in np.asarray(eps, dtype=float).reshape(-1)]
    n = len(e)
    th = [float(v) for v in np.asarray(theta, dtype=float).reshape(-1)]
    k = _K[model]
    if len(th) != k:
        raise ValueError(f"{model} için {k} parametre beklenir")
    v0, nf, ea = _gecerli_sayi(var0), _gecerli_sayi(nu), _gecerli_sayi(eabs)
    if n == 0 or v0 is None or not v0 > 0.0 or nf is None or not nf > 2.0 or ea is None:
        return None
    if not all(math.isfinite(v) for v in th):
        return None
    nm2 = nf - 2.0
    yarim = 0.5 * (nf + 1.0)
    g = [0.0] * 4
    gs = [0.0] * 4
    s_ln = s_l1 = s_or = 0.0
    if model in ("garch", "gjr"):
        w, a = th[0], th[1]
        gm = th[2] if model == "gjr" else 0.0
        b = th[3] if model == "gjr" else th[2]
        s2 = v0
        for t in range(n):
            if t > 0:
                ep = e[t - 1]
                e2 = ep * ep
                neg = 1.0 if ep < 0.0 else 0.0
                s2p = s2
                s2 = w + (a + gm * neg) * e2 + b * s2p
                if model == "garch":
                    g[0] = 1.0 + b * g[0]
                    g[1] = e2 + b * g[1]
                    g[2] = s2p + b * g[2]
                else:
                    g[0] = 1.0 + b * g[0]
                    g[1] = e2 + b * g[1]
                    g[2] = neg * e2 + b * g[2]
                    g[3] = s2p + b * g[3]
            if not (s2 > 0.0) or not math.isfinite(s2):
                return None
            q = (e[t] * e[t]) / (nm2 * s2)
            if not math.isfinite(q):
                return None
            oran = q / (1.0 + q)
            s_ln += math.log(s2)
            s_l1 += math.log1p(q)
            s_or += oran
            if t > 0:
                c = (0.5 - yarim * oran) / s2
                for j in range(k):
                    gs[j] += c * g[j]
    else:
        w, a, gm, b = th
        h = math.log(v0)
        for t in range(n):
            if t > 0:
                hp = h
                try:
                    s = math.exp(0.5 * hp)
                except OverflowError:
                    return None
                if not (s > 0.0) or not math.isfinite(s):
                    return None
                z = e[t - 1] / s
                sgn = 1.0 if z > 0.0 else (-1.0 if z < 0.0 else 0.0)
                h = w + a * (abs(z) - ea) + gm * z + b * hp
                if not math.isfinite(z) or not math.isfinite(h):
                    return None
                carpan = b - 0.5 * z * (a * sgn + gm)
                if h > 50.0 or h < -50.0:
                    h = 50.0 if h > 50.0 else -50.0
                    g = [0.0, 0.0, 0.0, 0.0]
                else:
                    g = [1.0 + carpan * g[0], (abs(z) - ea) + carpan * g[1], z + carpan * g[2], hp + carpan * g[3]]
            try:
                ters = math.exp(-h)
            except OverflowError:
                return None
            q = (e[t] * e[t]) * ters / nm2
            if not math.isfinite(q):
                return None
            oran = q / (1.0 + q)
            s_ln += h
            s_l1 += math.log1p(q)
            s_or += oran
            if t > 0:
                c = 0.5 - yarim * oran
                for j in range(4):
                    gs[j] += c * g[j]
    if not all(math.isfinite(v) for v in (s_ln, s_l1, s_or, *gs[:k])):
        return None
    return (s_ln, s_l1, s_or), np.array(gs[:k], dtype=np.float64)


def garch_t_parca(model: str, eps: np.ndarray, theta: np.ndarray, var0: float, eabs: float,
                  nu: float) -> tuple[tuple[float, float, float], np.ndarray] | None:
    k = _K[model]
    if np.asarray(theta).size != k:
        raise ValueError(f"{model} için {k} parametre beklenir")
    v0, nf, ea = _gecerli_sayi(var0), _gecerli_sayi(nu), _gecerli_sayi(eabs)
    if v0 is None or not v0 > 0.0 or nf is None or not nf > 2.0 or ea is None:
        return None
    lib = _al()
    if lib is None:
        return garch_t_parca_py(model, eps, theta, v0, ea, nf)
    e = _d(eps).reshape(-1)
    th = _d(theta).reshape(-1)
    if e.size == 0 or not np.all(np.isfinite(th)):
        return None
    sums = np.zeros(3, dtype=np.float64)
    grad = np.zeros(k, dtype=np.float64)
    kod = lib.nq_garch_t_parca(MODEL_KODU[model], _ptr(e), e.size, _ptr(th), v0, ea, nf, _ptr(sums), _ptr(grad))
    return ((float(sums[0]), float(sums[1]), float(sums[2])), grad) if kod == 0 else None


def garch_t_nll_grad(model: str, eps: np.ndarray, theta_nu: np.ndarray, var0: float,
                     eabs: float = EABS_Z) -> tuple[float, np.ndarray] | None:
    """Student-t GARCH ailesi NLL + analitik gradyan (θ ve ν). θ parçası C'de (`nq_garch_t_parca`); ν'ya bağlı
    lnΓ / digamma terimleri burada eklenir (C99'da digamma yok):
      NLL = −n·c(ν) + ½·S_lns2 + ((ν+1)/2)·S_l1,  c(ν) = lnΓ((ν+1)/2) − lnΓ(ν/2) − ½ ln(π(ν−2))
      ∂NLL/∂ν = −n·c'(ν) + ½·S_l1 − ((ν+1)/(2(ν−2)))·S_oran."""
    from scipy.special import digamma, gammaln

    tv = np.asarray(theta_nu, dtype=float).reshape(-1)
    k = _K[model]
    if tv.size != k + 1:
        raise ValueError(f"{model}-t için {k + 1} parametre (θ + ν) beklenir")
    nu = float(tv[k])
    if not (math.isfinite(nu) and nu > 2.0):
        return None
    parca = garch_t_parca(model, eps, tv[:k], var0, eabs, nu)
    if parca is None:
        return None
    (s_ln, s_l1, s_or), g_theta = parca
    n = int(np.asarray(eps).size)
    c = float(gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu)) - 0.5 * math.log(math.pi * (nu - 2.0))
    dc = 0.5 * float(digamma(0.5 * (nu + 1.0)) - digamma(0.5 * nu)) - 0.5 / (nu - 2.0)
    nll = -n * c + 0.5 * s_ln + 0.5 * (nu + 1.0) * s_l1
    dnu = -n * dc + 0.5 * s_l1 - 0.5 * (nu + 1.0) / (nu - 2.0) * s_or
    if not (math.isfinite(nll) and math.isfinite(dnu)):
        return None
    return nll, np.append(g_theta, dnu)


# ---------------------------------------------------------------------------
# Tur-191 — CAViaR (kuantil özyinelemesi) + Nelder-Mead
# ---------------------------------------------------------------------------
CAVIAR_TIP = {"sav": 0, "as": 1}
_KC = {"sav": 3, "as": 4}
CAVIAR_CEZA = 1e10


def _caviar_ilerlet(tip: str, th: list[float], vp: float, rp: float) -> float:
    if tip == "sav":
        return th[0] + th[1] * vp + th[2] * abs(rp)
    pos = rp if rp > 0.0 else 0.0
    negm = -rp if rp < 0.0 else 0.0
    return th[0] + th[1] * vp + th[2] * pos + th[3] * negm


def caviar_yol_py(tip: str, r: np.ndarray, theta: np.ndarray, v0: float) -> np.ndarray | None:
    """`nq_caviar_yol`un saf Python referansı: v[0..n] (sonuncusu bir adım ileri VaR)."""
    x = [float(v) for v in np.asarray(r, dtype=float).reshape(-1)]
    th = [float(v) for v in np.asarray(theta, dtype=float).reshape(-1)]
    if len(th) != _KC[tip]:
        raise ValueError(f"CAViaR-{tip} için {_KC[tip]} parametre beklenir")
    vf = _gecerli_sayi(v0)
    if vf is None or not all(math.isfinite(v) for v in th):
        return None
    v = vf
    out = [v]
    for rp in x:
        if not math.isfinite(rp):
            return None
        v = _caviar_ilerlet(tip, th, v, rp)
        if not math.isfinite(v):
            return None
        out.append(v)
    return np.array(out, dtype=np.float64)


def caviar_kayip_py(tip: str, r: list[float], theta: list[float], v0: float, alpha: float) -> float:
    """`nq_caviar_kayip`ın saf Python referansı (liste girdisi; doğrulama çağıranda)."""
    if not all(math.isfinite(v) for v in theta) or not abs(theta[1]) < 1.0:
        return CAVIAR_CEZA
    v = v0
    top = 0.0
    for t in range(len(r)):
        if t > 0:
            v = _caviar_ilerlet(tip, theta, v, r[t - 1])
            if not math.isfinite(v):
                return CAVIAR_CEZA
        u = r[t] + v
        if not math.isfinite(u):
            return CAVIAR_CEZA
        top += u * (alpha - (1.0 if u < 0.0 else 0.0))
    ort = top / float(len(r))
    return ort if math.isfinite(ort) else CAVIAR_CEZA


def _nm_sirala(sim: list[list[float]], fs: list[float]) -> None:
    """C'deki kararlı eklemeli sıralamanın birebir karşılığı."""
    for i in range(1, len(fs)):
        fx, x = fs[i], sim[i][:]
        p = i - 1
        while p >= 0 and fs[p] > fx:
            fs[p + 1] = fs[p]
            sim[p + 1] = sim[p][:]
            p -= 1
        fs[p + 1] = fx
        sim[p + 1] = x


def caviar_nm_py(tip: str, r: np.ndarray, v0: float, alpha: float, x0: np.ndarray, maxfev: int = 2000,
                 xtol: float = 1e-7, ftol: float = 1e-11) -> tuple[np.ndarray, float, int] | None:
    """`nq_caviar_nm`in saf Python referansı (aynı işlem sırası → BİT-DENK; testte kilitli)."""
    k = _KC[tip]
    xs = [float(v) for v in np.asarray(r, dtype=float).reshape(-1)]
    x0l = [float(v) for v in np.asarray(x0, dtype=float).reshape(-1)]
    vf, af = _gecerli_sayi(v0), _gecerli_sayi(alpha)
    xf, ff = _gecerli_sayi(xtol), _gecerli_sayi(ftol)
    if (isinstance(maxfev, bool) or len(x0l) != k or not xs or vf is None or af is None
            or xf is None or ff is None or xf < 0.0 or ff < 0.0
            or not 0.0 < af < 1.0 or int(maxfev) < 1
            or not all(math.isfinite(v) for v in x0l) or not all(math.isfinite(v) for v in xs)):
        return None
    sim = [x0l[:]]
    for i in range(k):
        y = x0l[:]
        y[i] = (1.0 + 0.05) * x0l[i] if x0l[i] != 0.0 else 0.00025
        if not math.isfinite(y[i]):
            return None
        sim.append(y)
    fs = [caviar_kayip_py(tip, xs, s, vf, af) for s in sim]
    nfev = k + 1
    _nm_sirala(sim, fs)
    while nfev < int(maxfev):
        xmax = fmax = 0.0
        for i in range(1, k + 1):
            for j in range(k):
                d = abs(sim[i][j] - sim[0][j])
                if d > xmax:
                    xmax = d
            df = abs(fs[0] - fs[i])
            if df > fmax:
                fmax = df
        if xmax <= xtol and fmax <= ftol:
            break
        xbar = []
        for j in range(k):
            top = 0.0
            for i in range(k):
                top += sim[i][j]
            xbar.append(top / float(k))
        xr = [(1.0 + 1.0) * xbar[j] - 1.0 * sim[k][j] for j in range(k)]
        fxr = caviar_kayip_py(tip, xs, xr, vf, af)
        nfev += 1
        kucult = False
        if fxr < fs[0]:
            xe = [(1.0 + 1.0 * 2.0) * xbar[j] - 1.0 * 2.0 * sim[k][j] for j in range(k)]
            fxe = caviar_kayip_py(tip, xs, xe, vf, af)
            nfev += 1
            if fxe < fxr:
                sim[k], fs[k] = xe, fxe
            else:
                sim[k], fs[k] = xr, fxr
        elif fxr < fs[k - 1]:
            sim[k], fs[k] = xr, fxr
        elif fxr < fs[k]:
            xc = [(1.0 + 0.5 * 1.0) * xbar[j] - 0.5 * 1.0 * sim[k][j] for j in range(k)]
            fxc = caviar_kayip_py(tip, xs, xc, vf, af)
            nfev += 1
            if fxc <= fxr:
                sim[k], fs[k] = xc, fxc
            else:
                kucult = True
        else:
            xcc = [(1.0 - 0.5) * xbar[j] + 0.5 * sim[k][j] for j in range(k)]
            fxcc = caviar_kayip_py(tip, xs, xcc, vf, af)
            nfev += 1
            if fxcc < fs[k]:
                sim[k], fs[k] = xcc, fxcc
            else:
                kucult = True
        if kucult:
            for i in range(1, k + 1):
                sim[i] = [sim[0][j] + 0.5 * (sim[i][j] - sim[0][j]) for j in range(k)]
                fs[i] = caviar_kayip_py(tip, xs, sim[i], vf, af)
                nfev += 1
        _nm_sirala(sim, fs)
    if not all(math.isfinite(v) for v in sim[0]):
        return None
    return np.array(sim[0], dtype=np.float64), fs[0], nfev


def caviar_yol(tip: str, r: np.ndarray, theta: np.ndarray, v0: float) -> np.ndarray | None:
    if np.asarray(theta).size != _KC[tip]:
        raise ValueError(f"CAViaR-{tip} için {_KC[tip]} parametre beklenir")
    lib = _al()
    if lib is None:
        return caviar_yol_py(tip, r, theta, v0)
    x = _d(r).reshape(-1)
    th = _d(theta).reshape(-1)
    vf = _gecerli_sayi(v0)
    if vf is None:
        return None
    out = np.empty(x.size + 1, dtype=np.float64)
    kod = lib.nq_caviar_yol(CAVIAR_TIP[tip], _ptr(x), x.size, _ptr(th), vf, _ptr(out))
    return out if kod == 0 else None


def caviar_kayip(tip: str, r: np.ndarray, theta: np.ndarray, v0: float, alpha: float) -> float | None:
    """Ortalama pinball kaybı (|b1| ≥ 1 ya da sonlu olmayan yol → 1e10 ceza). None = girdi hatası."""
    if np.asarray(theta).size != _KC[tip]:
        raise ValueError(f"CAViaR-{tip} için {_KC[tip]} parametre beklenir")
    xs = _d(r).reshape(-1)
    vf, af = _gecerli_sayi(v0), _gecerli_sayi(alpha)
    if xs.size == 0 or vf is None or af is None or not 0.0 < af < 1.0:
        return None
    lib = _al()
    if lib is None:
        return caviar_kayip_py(tip, [float(v) for v in xs], [float(v) for v in np.asarray(theta, float).ravel()],
                               vf, af)
    th = _d(theta).reshape(-1)
    f = ctypes.c_double(0.0)
    kod = lib.nq_caviar_kayip(CAVIAR_TIP[tip], _ptr(xs), xs.size, _ptr(th), vf, af, ctypes.byref(f))
    return float(f.value) if kod == 0 else None


def caviar_nm(tip: str, r: np.ndarray, v0: float, alpha: float, x0: np.ndarray, maxfev: int = 2000,
              xtol: float = 1e-7, ftol: float = 1e-11) -> tuple[np.ndarray, float, int] | None:
    """Nelder-Mead ile pinball kaybını en aza indir: (θ, f, değerlendirme sayısı). C ↔ Python BİT-DENK."""
    if np.asarray(x0).size != _KC[tip]:
        raise ValueError(f"CAViaR-{tip} için {_KC[tip]} parametre beklenir")
    lib = _al()
    if lib is None:
        return caviar_nm_py(tip, r, v0, alpha, x0, maxfev, xtol, ftol)
    xs = _d(r).reshape(-1)
    x0a = _d(x0).reshape(-1)
    vf, af = _gecerli_sayi(v0), _gecerli_sayi(alpha)
    xf, ff = _gecerli_sayi(xtol), _gecerli_sayi(ftol)
    if (isinstance(maxfev, bool) or xs.size == 0 or vf is None or af is None
            or xf is None or ff is None or xf < 0.0 or ff < 0.0 or int(maxfev) < 1):
        return None
    xo = np.empty(_KC[tip], dtype=np.float64)
    f = ctypes.c_double(0.0)
    nfev = ctypes.c_int32(0)
    kod = lib.nq_caviar_nm(CAVIAR_TIP[tip], _ptr(xs), xs.size, vf, af, _ptr(x0a), int(maxfev), xf,
                           ff, _ptr(xo), ctypes.byref(f), ctypes.byref(nfev))
    return (xo, float(f.value), int(nfev.value)) if kod == 0 else None
