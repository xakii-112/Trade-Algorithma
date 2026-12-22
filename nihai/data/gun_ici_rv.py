"""gun_ici_rv.py — yerel SIP 1 dk deposundan GÜNLÜK getiri + gerçekleşen varyans serisi (Tur-192, KARAR-DIŞI).

NEDEN: Tur-191 geri testinde %99 VaR'daki baskın kusurun yenilik dağılımının ŞEKLİ değil oynaklık DİNAMİĞİ olduğu
ölçüldü (dağılım varsaymayan FHS de Student-t ile aynı yerde kaldı). Günlük kapanıştan kurulan modeller oynaklık
değişimini bir gün GEÇ görür; gün içi barlardan kurulan gerçekleşen varyans (RV) aynı günün oynaklığını DOĞRUDAN
ölçer (Andersen-Bollerslev 1998). HAR-RV ve Realized GARCH bu ölçümle beslenir.

KAYNAK (ağ YOK, yalnız disk): `~/nihai_hist/sip_1m/<SYM>_<YIL>.parquet` (Alpaca SIP 1 dk, YALNIZ normal seans,
bölünme düzeltmeli, 2016 → ; `research.veri_deposu` sözleşmesi) ya da yoksa Tur-107'nin
`~/nihai_hist/noral_282m/sip_rth/` kopyası (SPY dahil 30 sembol). Index barın AÇILIŞ dakikası, tz'siz UTC.
Depo yoksa / sembol yoksa → None (çağıran nedenini söyler). Bu modül depoya YAZMAZ; yalnız kendi önbelleğini
(`~/nihai_hist/_rv_gunluk/`, OneDrive DIŞI) yazar ve kaynak dosyalar değişince (ad/boyut/mtime özeti) yeniler.

GÜNLÜK SERİ (seans günü = America/New_York tarihi):
  acilis · kapanis            seansın ilk açılışı / son kapanışı
  getiri  = ln(kapanis_t / kapanis_{t−1})            (kapanıştan kapanışa; temettü düzeltmesi YOK)
  gece    = ln(acilis_t / kapanis_{t−1})             (gece boşluğu)
  rv5     = Σ (5 dk log getiri)²                     (açılıştan ilk 5 dk kovası dahil; Andersen et al. 5 dk ölçütü —
                                                       1 dk'da mikroyapı gürültüsü RV'yi şişirir: rv1 de saklanır)
  rv_top  = rv5 + gece²                              (kapanıştan kapanışa varyansın gerçekleşen vekili)
  n_bar                                               (normal gün 390; yarım gün 210)
n_bar < EN_AZ_BAR olan gün (veri boşluğu) RV'si NaN'dır — sıfır ya da küçük bir RV UYDURULMAZ.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path.home() / "nihai_hist"
KAYNAKLAR = (KOK / "sip_1m", KOK / "noral_282m" / "sip_rth")
ONBELLEK = KOK / "_rv_gunluk"
EN_AZ_BAR = 100                 # yarım gün 210 bar; < 100 = veri boşluğu
KOVA_DK = 5
SURUM = 1                       # hesap değişirse artır → önbellek geçersiz


def _dosyalar(sym: str, kaynaklar: tuple[Path, ...] = KAYNAKLAR) -> list[Path]:
    s = sym.upper().strip()
    if not s or ".." in s or not s[0].isalnum() or not s.replace(".", "").replace("-", "").isalnum():
        return []
    for d in kaynaklar:
        if d.is_dir():
            yollar = sorted(p for p in d.glob(f"{s}_*.parquet") if p.stem[len(s) + 1:].isdigit())
            if yollar:
                return yollar
    return []


def _imza(yollar: list[Path]) -> str:
    h = hashlib.sha256(f"surum={SURUM};kova={KOVA_DK};enaz={EN_AZ_BAR}".encode())
    for p in yollar:
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


def gunluk_hesapla(bar: pd.DataFrame) -> pd.DataFrame:
    """1 dk barlardan (index naive-UTC, 'open'/'close') günlük seri. Saf fonksiyon (test edilir)."""
    bos = ["acilis", "kapanis", "getiri", "gece", "rv5", "rv1", "rv_top", "n_bar"]
    if bar is None or bar.empty or not {"open", "close"} <= set(bar.columns):
        return pd.DataFrame(columns=bos)
    df = pd.DataFrame(
        {"open": pd.to_numeric(bar["open"], errors="coerce"),
         "close": pd.to_numeric(bar["close"], errors="coerce")},
        index=bar.index,
    ).sort_index()
    df = df[np.isfinite(df["open"]) & np.isfinite(df["close"]) & (df["open"] > 0) & (df["close"] > 0)]
    if df.empty:
        return pd.DataFrame(columns=bos)
    idx = pd.DatetimeIndex(df.index)
    et = (idx.tz_convert("America/New_York") if idx.tz is not None
          else idx.tz_localize("UTC").tz_convert("America/New_York"))
    gun = pd.Index(et.normalize().tz_localize(None), name="tarih")
    dk = ((et - et.normalize()).total_seconds() // 60).astype(int)
    df = df.assign(_gun=gun, _dk=np.asarray(dk))
    g = df.groupby("_gun", sort=True)
    acilis = g["open"].first()
    kapanis = g["close"].last()
    n_bar = g["close"].size()
    ilk_dk = g["_dk"].transform("min")
    df = df.assign(_kova=(df["_dk"] - ilk_dk) // KOVA_DK)
    # 5 dk kovası: kovanın son kapanışı; kova getirileri gün içinde ardışık farktır, ilk kova günün AÇILIŞINA göre.
    kova_son = df.groupby(["_gun", "_kova"], sort=True)["close"].last()
    lk = np.log(kova_son)
    onceki = lk.groupby(level=0).shift(1)
    ilk_acilis = np.log(acilis.reindex(kova_son.index.get_level_values(0)).to_numpy())
    onceki = onceki.fillna(pd.Series(ilk_acilis, index=kova_son.index))
    rv5 = ((lk - onceki) ** 2).groupby(level=0).sum()
    l1 = np.log(df["close"])
    o1 = l1.groupby(df["_gun"]).shift(1).fillna(np.log(df["open"]).groupby(df["_gun"]).transform("first"))
    rv1 = ((l1 - o1) ** 2).groupby(df["_gun"]).sum()
    out = pd.DataFrame({"acilis": acilis, "kapanis": kapanis, "rv5": rv5, "rv1": rv1, "n_bar": n_bar})
    onceki_kap = out["kapanis"].shift(1)
    out["getiri"] = np.log(out["kapanis"] / onceki_kap)
    out["gece"] = np.log(out["acilis"] / onceki_kap)
    eksik = out["n_bar"] < EN_AZ_BAR
    out.loc[eksik, ["rv5", "rv1"]] = np.nan
    out["rv_top"] = out["rv5"] + out["gece"] ** 2
    return out[["acilis", "kapanis", "getiri", "gece", "rv5", "rv1", "rv_top", "n_bar"]]


def gunluk_seri(sym: str, *, kaynaklar: tuple[Path, ...] = KAYNAKLAR, onbellek: Path | None = ONBELLEK,
                yenile: bool = False) -> pd.DataFrame | None:
    """Sembolün günlük getiri + RV serisi; depo/sembol yoksa None. Önbellek kaynak özetiyle doğrulanır."""
    yollar = _dosyalar(sym, kaynaklar)
    if not yollar:
        return None
    imza = _imza(yollar)
    hedef = None
    if onbellek is not None:
        hedef = onbellek / f"{sym.upper().strip()}_{imza}.parquet"
        if hedef.exists() and not yenile:
            try:
                return pd.read_parquet(hedef)
            except (OSError, ValueError):
                pass
    parcalar, okunamayan = [], 0
    for p in yollar:
        try:
            d = pd.read_parquet(p, columns=["open", "close"])
        except (OSError, ValueError, KeyError):
            okunamayan += 1
            continue
        if not d.empty:
            parcalar.append(d)
    if not parcalar:
        return None
    bar = pd.concat(parcalar)
    bar = bar[~bar.index.duplicated(keep="last")]
    out = gunluk_hesapla(bar)
    if out.empty:
        return None
    # Tur-203 (BULGU-203-12): bir yıl okunamadıysa (OneDrive/kilit) EKSİK seri kalıcı önbelleğe yazılmaz.
    if hedef is not None and not okunamayan:
        from nihai.atomic_io import atomic_replace, tmp_path
        gecici = tmp_path(hedef)
        try:
            hedef.parent.mkdir(parents=True, exist_ok=True)
            for eski in hedef.parent.glob(f"{sym.upper().strip()}_*.parquet"):
                if eski != hedef:
                    eski.unlink(missing_ok=True)
            out.to_parquet(gecici)
            atomic_replace(gecici, hedef)
        except OSError:
            gecici.unlink(missing_ok=True)
            pass                    # önbellek yazılamazsa hesap yine döner (yalnız tekrar hesaplanır)
        except BaseException:
            gecici.unlink(missing_ok=True)
            raise
    return out


def semboller(kaynaklar: tuple[Path, ...] = KAYNAKLAR) -> list[str]:
    """Depoda yıllık parquet'i olan semboller (birleşik, sıralı)."""
    adlar: set[str] = set()
    for d in kaynaklar:
        if d.is_dir():
            for p in d.glob("*_*.parquet"):
                ad, _, yil = p.stem.rpartition("_")
                if ad and yil.isdigit():
                    adlar.add(ad)
    return sorted(adlar)


if __name__ == "__main__":
    import sys

    from nihai.console import ensure_utf8_stdout
    ensure_utf8_stdout()
    for s in sys.argv[1:] or ["SPY"]:
        d = gunluk_seri(s)
        if d is None:
            print(s, "depoda yok")
            continue
        print(s, len(d), "gün", d.index.min().date(), "→", d.index.max().date(),
              "| ort. yıllık RV oynaklığı", round(float(np.sqrt(np.nanmean(d["rv_top"]) * 252)), 4),
              "| getiri oynaklığı", round(float(np.nanstd(d["getiri"]) * np.sqrt(252)), 4))
