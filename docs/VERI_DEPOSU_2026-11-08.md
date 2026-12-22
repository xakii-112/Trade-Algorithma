# Ham 1 dakikalık veri deposu — 2026-11-08

**Amaç:** 27,2 milyar parametreli TERA modelinin eğitimi için büyük bir HAM 1 dk veri deposu kurmak ve onu
kendi kendine güncellenir hâle getirmek. Bu iş yalnız veriyi toplar ve saklar; eğitime bağlamak ana oturumun
(Tur-117) işidir. Kenar iddiası YOK; canlı sisteme, `.env`e, modele dokunulmadı.

## 1. Kısaca

| | Hisse | Kripto |
|---|---|---|
| Kaynak | Alpaca **SIP** 1 dk (tüm borsaların konsolide akışı) | Binance resmi açık arşivi `data.binance.vision`, spot 1 dk |
| Evren | 520 ABD hissesi/ETF (`alpaca_1m_iex` listesi) | 75 USDT paritesi, **10'u listeden çıkmış** |
| Dönem | 2016-01-01 → bugün (yalnız normal seans) | 2017-08 → bugün (24/7) |
| Yer | `~/nihai_hist/sip_1m/<SYM>_<YIL>.parquet` | `~/nihai_hist/kripto_1m/<SYM>_<YIL>.parquet` |
| Beklenen boyut | ~500 milyon bar, ~14 GB | ~210 milyon bar, ~8–9 GB |

- **Durum (2026-11-08 ~14:00):** iki indirme de arka planda, oturumdan bağımsız süreç olarak koşuyor. Kripto
  ~15:00, hisse ~20:00 civarı bitmeli. Kesilirse aynı komut **kaldığı yerden devam eder** (var olan yıl dosyası
  atlanır). C: diskinde 152 GB boş yer var; toplam yeni veri ~22–23 GB.
- **Envanter:** `~/nihai_hist/veri_envanteri.json` (kaynak başına sembol, satır, tarih aralığı, bayt). İlk
  yazımı indirme sürerken yapıldı; günlük görev her koşuda yeniler.
- **Güncelleme:** tek komut, tekrar koşulunca çift yazmaz:

```bash
.venv/Scripts/python -m research.veri_deposu guncelle
```

## 2. Depo düzeni ve şema

Her dosya bir sembolün bir takvim yılıdır. Index `timestamp` = barın **açılış dakikası**, saat dilimi
bilgisi olmayan **UTC** (projenin sözleşmesi). Sıkıştırma zstd.

| Klasör | Kolonlar | Not |
|---|---|---|
| `sip_1m/` | open, high, low, close, volume, trade_count, vwap (float64) | Yalnız NYSE normal seansı (takvim `exchange_calendars XNYS`; yarım günler dahil). Bölünme düzeltmeli. **0 satırlık dosya = "o yıl veri yok"** işaretidir (ör. ABNB 2016–2019; halka arz 2020-12-10). |
| `kripto_1m/` | open, high, low, close, volume, quote_volume, trades (int64), taker_buy_base, taker_buy_quote | `quote_volume` USDT cinsinden. `_evren.json` = evren ve seçilme nedenleri. |
| `sip_1m/_bolunme_bekleyen.json` | — | Yeni bölünme görülüp baştan indirilmesi yarım kalan semboller (normalde `[]`). |
| `_gunluk/` | — | `hisse.log`, `kripto.log`, `guncelle.log`, `envanter.log` (UTF-8). |

Okuma örneği (eğitim tarafı için):

```python
import glob, pandas as pd
aapl = pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(r"C:\Users\<kullanici>\nihai_hist\sip_1m\AAPL_*.parquet")))
```

## 3. Nasıl toplandı

### Hisse (Alpaca SIP)
- Yeni istemci yazılmadı: çekim projenin kendi `nihai.data.alpaca_history._fetch` fonksiyonudur, seans süzgeci
  Tur-107'ninkiyle aynıdır (`rth_mask` + yinelenen dakika atılır). Tur-107 betiğinin `indir` aşaması da artık
  aynı ortak fonksiyonu (`research.veri_deposu.sip_parca`) çağırır.
- **İstek kısıcı:** projenin Alpaca oturumuna takılan sarmalayıcı — dakikada en çok 150 istek (hesap sınırı 200,
  canlı hub ile ortak), 429'da `Retry-After` (yoksa `X-Ratelimit-Reset`) kadar bütün iş parçacıkları birlikte
  bekler, `X-Ratelimit-Remaining` 10'un altına inerse sıfırlanmayı bekler (hub açılırsa bütçeyi ezmesin diye).
  Proje bugün KAPALIYDI (`hub_server`/`execution.main` süreci yok), yine de 150/dk ile koşuldu. Ölçülen hız
  ~146 istek/dk; sembol-yıl başına ~11–21 istek (Alpaca uzatılmış seans barlarını da sayfalar, onlar sonra atılır).
- **Tur-107'nin 30 sembolü yeniden indirilmedi:** önce Tur-107 parçasının son günü yeniden çekilip kapanışlar
  karşılaştırılır (arada bölünme olduysa tutmaz → sembol baştan indirilir). Tutuyorsa parçalar okunur, yalnız
  eksik aralıklar (2016-01-01→2016-10-05 ve 2026-10-06→bugün) indirilir. AAPL'de 11 yıl 16 istekle tamamlandı;
  birleşik `AAPL_2020` Tur-107 dosyasıyla **bit-denk**, sınır günleri (2016-10-05/06, 2026-10-05/06) tam 390 bar.
- **Hata diske yazılmaz:** çekim hatası (None) o yılı atlar; sonraki tur/koşu yeniden dener. Eski Tur-107 `indir`
  hatayı boş tablo sanıp kalıcı "veri yok" dosyası yazıyordu — o da düzeldi.

### Kripto (Binance arşivi)
- Aylık zip'ler (güncellemede ayrıca günlük zip'ler) indirilir, her biri `.CHECKSUM` dosyasındaki SHA-256 ile
  doğrulanır, **kendi yeni boş klasörüne** açılır (tek düz `.csv` üyesi, yol/boyut denetimli), yalnız CSV verisi
  olarak okunur, sonra silinir. Ham zip saklanmaz.
- Binance 2025-01-01'den itibaren zaman damgasını **mikro saniye** yazıyor; satır satır algılanıp çevrilir
  (BTC'de 2024-12-31 23:59 → 2025-01-01 00:00 kesintisiz, fiyat sürekli).
- Bir ay inmezse sonraki aylar yazılmaz (boşluk kalmaz); sonraki koşu oradan devam eder.

**Evren kuralı** (`_evren.json`, bir kez hesaplandı, sonra sabit): çekirdek 8 coin (`ileri_kripto_yaris.COINLER`:
BTC ETH XRP LTC BNB ADA DOGE SOL) ∪ tüm geçmişte toplam USDT hacmince ilk 50 ∪ her takvim yılının hacimce ilk
20'si. Hacim Binance aylık mumlarından (tamamlanmış aylar). Sabit paralar (liste + "bütün aylık kapanışlar
0,9–1,1" kuralı), fiat (EUR, GBP…) ve kaldıraçlı jetonlar (BTCUP/BTCDOWN…; JUP gibi adlar yanlışlıkla elenmez)
dışarıda. Arşivde 3.767 spot sembol, 705 USDT adayı → **75 parite**. Listeden çıkmış (Binance `BREAK`) olanlar:
MATIC, FTM, EOS, BTT, SXP, ICX, BCHABC, BCC, BCHSV, VEN. "Her yılın ilk 20'si" kuralı bunları yakalamak içindir:
toplam hacim sıralaması bugünün coinlerine kayar, yıllık sıralama o yılın gerçek büyüklerini alır.

## 4. Güncelleme ve zamanlanmış görev

`guncelle` her hisse için son kayıtlı günü yeniden çeker, yalnız daha yeni barları ekler; son gün kapanışları
tutmazsa (yeni bölünme) o sembolün bütün geçmişini baştan indirir. Kripto için yeni aylık/günlük zip'leri ekler
(listeden çıkmışlara günlük istek atmaz). Sonunda envanteri yeniler. Geriye dönük doldurma sürerken koşarsa o
kaynağı **atlar** (kilit dosyası), çakışmaz. Süre: hisse ~520 istek (~4 dk), kripto ~1–2 dk.

**Görevi kaydetmek operatörün işi** (bu oturum kaydetmedi). Proje klasöründe PowerShell'de:

```powershell
.\register-veri-deposu.ps1
```

Günde iki kez (08:30 + 13:30) koşar; `-At`/`-NoonAt` ile saat, `-Weekly` ile yalnız Cumartesi 10:00 seçilir,
`-Unregister` kaldırır. `pythonw` ile konsolsuz koşar; çıktı `~/nihai_hist/_gunluk/guncelle.log`'a gider.

## 5. Doğrulama

- `tests/test_veri_deposu.py` — **39 test**, ağ gerektirmez (Alpaca/Binance sahte yanıtlarla). Kısıcı (60 sn
  pencere, Retry-After, bütçe), devam/hata yazmama, Tur-107 parçalarının yeniden indirilmemesi, bölünme algısı ve
  yarım kalan yeniden indirme, yıl dönümü, CHECKSUM, zip yol saldırısı, ms→µs, ardışıklık, listeden çıkmış
  pariteler, evren seçimi, envanter, "proje içine yazma" yasağı.
- **Mutasyon 17/17:** kodu 17 ayrı yerden bilerek bozup testlerin kırmızıya döndüğü doğrulandı (ilk koşuda 2
  kaçak vardı → test eklendi).
- `ruff check .` temiz. Tur-107 testleri yeşil.
- Gerçek veride: güncelleme gerçek API ile silinen son 3 günü (1.170 bar) **tek istekle** geri getirdi, ikinci
  koşu 0 ekledi. Kripto tekrar koşusu 0 zip indirdi.
- Hisse kalite taraması (o ana kadar inen 319 dosya): yinelenen / seans dışı / dakikaya hizasız satır **0**; gün
  başına medyan 388 bar (tam seans 390), günlerin %6,2'si 300 barın altında (yarım günler 210 bar + erken
  yıllarda az işlem gören isimlerde boş dakikalar — SIP'te işlem olmayan dakika bar üretmez). AAPL'in 2020-08-31
  4:1 bölünmesinde düzeltilmiş fiyat sürekli (124,71 → 128,85).
- O ana kadar iki günlükte de 0 hata, 0 adet 429.
- **Testin yakaladığı gerçek hata:** ilk sürümde güncelleme yeni yıl dosyasını 1 Ocak'tan açıyordu → önceki yılın
  son günleri (ör. 30–31 Aralık) bir daha hiç eklenmezdi. Sıra düzeltildi: önce son dolu yılın kuyruğu (yıl
  sınırında kesilerek), sonra eksik yıllar; yılbaşında yazılmış boş dosya da donup kalmaz.

## 6. Bilinmesi gerekenler (sınırlar)

1. **Hisse evreni bugünün listesi → survivorship.** 2016'da var olup bugün listede olmayan şirketler yok.
   (Kripto tarafında listeden çıkmışlar alındı; hisse tarafında bu iş yapılmadı.)
2. **Yalnız normal seans.** Uzatılmış seans barları atılır (Tur-107 ile aynı sözleşme).
3. **Bölünme düzeltmeli, temettü düzeltmesiz** (`split` kipi; canlı gün-içi bar ve Tur-94 setiyle aynı).
4. **Binance ızgara kayması (ham bırakıldı):** 2017-12-04 (~14 gün) ve 2018-02-09 (~20 saat) borsa kesintilerinden
   sonra Binance'in kendi 1 dk mumları birkaç saniye kaymış (ör. `06:00:20.799`). O dönemde işlem gören
   paritelerde toplam ~66 bin satır. Eğitimde `index.floor("min")` ile hizalanabilir; geçişte sembol başına
   **1** çakışma olur (sonrakini tutun).
5. **Aynı sembol, iki varlık: `LUNAUSDT`.** 2022-05-13'e kadar eski Terra (fiyat ~100 $ → ~0), 18 günlük
   boşluktan sonra **2022-05-31'den itibaren Luna 2.0**. Eğitimde iki ayrı seri sayılmalı.
6. **Kripto 24/7, hisse seanslı** → ızgaralar farklı; ortak takvime çevirmek eğitim tarafının kararı.
7. **Mevcut veri, devir notundaki tahminlerden küçük** (envanter ölçtü): `alpaca_1m_iex` **58,6 milyon** bar
   (not ~100 milyon diyordu), Tur-107 SIP **26,9 milyon** (not ~31 milyon). Etiketli küme 1,97 milyon satır.
8. **Colab notu:** ücretsiz Drive 15 GB; deponun tamamı (~22 GB) oraya sığmaz → alt küme ya da float32 + seçili
   kolonlarla küçültme gerekir (eğitim tarafının kararı).

## 7. Koşan süreçler

| İş | PID (başlatıcı → asıl süreç) | Günlük |
|---|---|---|
| Hisse doldurma | 9172 → 4868 | `~/nihai_hist/_gunluk/hisse.log` |
| Kripto doldurma | 34212 → 18944 | `~/nihai_hist/_gunluk/kripto.log` |

`.venv\Scripts\python.exe` bir başlatıcıdır; işi yapan, onun açtığı ikinci süreçtir (~%60 çekirdek, ~0,4 GB
bellek). İlerleme: `Get-Content "$HOME\nihai_hist\_gunluk\hisse.log" -Tail 5 -Encoding utf8`. Durdurmak
gerekirse iki PID'i de `Stop-Process -Id <PID>`; yeniden başlatma aynı komutla
(`python -m research.veri_deposu hisse|kripto`), kaldığı yerden devam eder. Yarım kalan koşunun kilidi 30 dk
dokunulmazsa kendiliğinden devralınır. Bitince envanteri tazelemek için: `python -m research.veri_deposu envanter`.

## 8. Değişen / eklenen dosyalar

- `research/veri_deposu.py` — YENİ (doldurma, güncelleme, envanter, kısıcı).
- `research/noral_282m_backtest.py` — `indir` ortak çekime bağlandı; hata artık boş dosya olarak yazılmıyor.
- `tests/test_veri_deposu.py` — YENİ, 39 test.
- `register-veri-deposu.ps1` — YENİ; görev kaydı (operatör koşturur).
- `~/nihai_hist/` altında: `sip_1m/`, `kripto_1m/`, `_gunluk/`, `veri_envanteri.json`. Depodaki `data/`ya büyük
  veri yazılmadı (kod bunu reddeder).
