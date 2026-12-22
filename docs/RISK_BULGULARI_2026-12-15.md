# Nihai Algoritma — Risk ve Bulgu Envanteri (2026-12-15)

> Salt-okunur denetim. Kod, `.env` (yalnız anahtar adları/boş-dolu durumu — değerler okunmadı), `data/`
> defterleri, `logs/`, Windows zamanlanmış görevleri ve test/lint koşuları ölçüldü. Hiçbir dosya değiştirilmedi.
> Önem: **K** = kritik (sistemin amacını ya da güvenliğini bugün bozuyor) · **Y** = yüksek · **O** = orta · **D** = düşük.
> Mimari bağlam: `docs/MIMARI_2026-12-15.md`. Ekler 2–6: 2026-12-16 taramaları.

## Yönetici özeti (2026-12-16)

**Tek cümle:** Sistem mühendislik olarak sağlam ve iyi test edilmiş (7.462 test yeşil, lint temiz), ama bugün
amacını yerine getirmiyor: kanıtlanmış bir kenarı yok, hesap [gizli] erimiş, izlenmiyor ve uyarı veremiyor.

Toplam 61 bulgu (R1–R20, A1–A5, C1–C5, K1–K5, N1–N26): 4 kritik, 16 yüksek, 24 orta, 17 düşük.
Beş tema altında:

**1. Kimse bakmıyor (operasyon).**
- Uyarı kanalı yok: Telegram boş, dış ölü-adam ping'i yok (R1).
- Proje 14.12'den beri kapalı (R2). 15.12'de 7 açık pozisyondan 3'ünün (LMT, V, IBM) stopu delindi ve
  kimse uyarılmadı (N9).
- Ana süreç seans içinde iz bırakmadan ölüyor. Ardından iki kez başlatılıyor ve ölümün kaydı üzerine yazılıyor
  (N16). 2,5 ayda 50 başlatma oldu (N17).
- Gece hattı sık sık yarıda kalıyor (R4). Gölge AI koşucusu üç aydır bilgi üretmiyor (N11).

**2. Strateji para kazanmıyor (amaç).**
- Sanal hesap [gizli] → [gizli] ([gizli]). 1.021 işlemde net [gizli], [gizli] (R3).
- Tahmin motorunun isabeti her ay %50'nin altında (A1).
- Altı gölge kasanın altısı da zararda ([gizli]). Meta-kapı kontrol kasasından da kötü işlem seçiyor
  (N10).
- İç AI hiç yön vermiyor ve canlı stratejide kendini kapsam dışı ilan ediyor (A2, N12). Kodun %41'i bu
  katmanda (A3).
- Canlı `quant_trend`'in yalnız 41 işlemi var, kenar kanıtı yok (R15). İleri sınaması donuk (A4).

**3. Risk kontrolü kâğıt üstünde (boyutlama ve frenler).**
- Dört risk freninin dördü de kapalı (R3).
- Pozisyon başına nominal tavanı ya da asgari stop mesafesi yok (N1). Eski stratejilerde tek pozisyon NLV'nin
  6,6 katına çıktı. −3R'den kötü 34 işlem toplam zararın %43'ünü yaptı; tek işlemde [gizli] görüldü.
- Risk gerçekleşmiş nakitten hesaplanıyor (C2). Canlı izleyen stop ölçülen kuraldan farklı (C1). Kotasyon
  kapısı gerçek >%3 hareketleri reddediyor (R5). Quant girişinde kovalama sınırı yok (N22).
- Bugünkü quant stratejisi geniş stop kullandığı için bu kuyruk riski şu an küçük, ama kural yok.

**4. Kayıtlar güvenilir değil (veri bütünlüğü).**
- `trades.csv`'de 18 çift kapanış satırı var ([gizli] iki kez sayılmış). 20 satırda da aynı giriş iki kez
  kapanmış (N2). Performans sayıları tekilleştirmeden önce okunmamalı.
- Defterler farklı saat dilimlerinde ve dilim etiketi taşımıyor (N13). R-çarpanı istatistikleri minik-riskli
  işlemlerin esiri (N3). Maliyet sütunları boş ya da sıfır (N5).
- Test betikleri üretim günlüğüne yazıyor (N23). Sentetik bir pozisyonun izi karar günlüğünde kalmış (N24).

**5. Kırılgan altyapı (güvenlik ve sürdürülebilirlik).**
- Pano mutasyon uçları kimliksiz (R7). Tek yedek OneDrive; uzak git yok (R8). Bağımlılıklar sabitlenmemiş ve
  güvenlik taraması yok (R12, N8).
- Kod tek dev süreçte ve dev fonksiyonlarda toplanmış (R11, K3). Testlerin yarısı kaynak metnini kilitliyor
  (K1). Commit'ler dev ve seyrek (R13).

**Sağlam olanlar:**
- Testler, lint ve MainHub senkronu temiz.
- Atomik yazımlar ve süreçler arası kilitler yerinde. Pano CSRF/Host korumaları var.
- Borsa takvimi 2030'a kadar kurulu; saat senkronu çalışıyor.
- Kesinti telafisi ölçemediği aralığı uydurmuyor.
- Ön-kayıt belgeleri değişmemiş. Sır git'e ya da loglara sızmamış.

**İlk beş adım** (ayrıntı belgenin sonunda):
1. Uyarı kanalını aç: Telegram ve dış ölü-adam ping'i (R1).
2. Projeyi açmadan önce delinen 3 stopun nasıl defterleneceğine karar ver, sonra açıp izlemeye al (N9, R2).
3. Süreç ölümünü kaydet ve çift başlatmayı kapat (N16); ardından defteri tekilleştir (N2).
4. En az bir çekilme freni, pozisyon başına nominal tavanı ve asgari stop mesafesi koy (R3, N1).
5. `WEB_TOKEN` tanımla ve uzak bir yedek kur (R7, R8).

## Çözüm durumu (2026-12-19)

Kapananlar, kapatan tur ve kalan açıklar. Ayrıntı: `docs/TUR188_RAPORU_2026-12-17.md`, `docs/TUR195_RAPORU_2026-12-18.md`,
`docs/TUR198_RAPORU_2026-12-19.md`.

| Durum | Bulgular |
|---|---|
| **Kapandı (Tur-198)** | N3 (sağlam R özeti: ortanca / ΣPnL÷Σrisk / ±5R kırpılmış), N13 (`nihai/zaman_sozlesmesi`: dosya·alan → dilim, tek UTC dönüştürücü, canlı öz-denetim 6/6), N4 (`predictions_log.cozum_kaynagi`; ana süreç yeniden başlayınca), R6 (meta kapı quant'ta kapsam dışı: uyarı + özet etiketi), R14'ün karar/defter yolu (`/metrics` `nihai_yutulan_hata_toplam`), R19 (`nihai/defter_arsivi`: AI JSONL + `predictions_log` + `live_features_log` aylık .gz, silmez; parite tam), R10'un `predictions_log` ayağı (canlı pencere 3 ay: 75 → 45 MB, yeniden yazım büyümüyor), K4 (README), K5 (`tools/test_haritasi`), K2 (tıraş 16.12'den beri varsayılan `pytest` araştırmayı dışlar) |
| **Kapandı (Tur-195)** | N1 (özkaynak oranlı nominal tavanı %125 + asgari stop mesafesi %1), R1 (Telegram boşken kritik uyarı Windows bildirimine düşer), N26 (LLM yenileme ucuna soğuma + saatlik bütçe), R12 (`requirements-lock.txt`), N15 (`SESSION_CLOSED` saatte bir), R3'ün boyutlama ayağı |
| **Kapandı (Tur-188)** | R5, N16, N19, N23, N25, R20'nin kesinti ayağı; N2 görünür kılındı |
| **Kapandı (tıraş, 16.12)** | N18, N21, R10'un `alpaca_hist` ayağı (2 GB arşive), ölü betikler |
| **Doğrulandı, değişiklik gerekmedi** | N9 (telafi üç stopu stop fiyatında kapattı), N11 (ShadowRunner sağlam; `n_neural=0` OOD kapısı), R18 (uyarı Tur-136'dan beri var) |
| **Ölçüldü, canlı değişmez (Tur-198 §7)** | N22 (kovalama sınırı: K−A t=+4,88 ama yalnız 6/11 yıl, kazancın ~%73'ü 2020 → AYIRT_EDİLEMEDİ) |
| **Ölçüldü, canlı değişmez (Tur-195 §5)** | C1 (11 yıl / 640 sembol: canlı ↔ ölçülen izleyen stop t=+0,25, AYIRT EDİLEMEDİ), C2 (piyasa değeri tabanı FARK_YOK), C3 (kademeli kısıcı DAHA_KÖTÜ, kısıcısız FARK_YOK), C4 (Tur-101 H2: skor boyutu geçmedi) |
| **Kapandı (Tur-198 §12, operatör onayıyla 19.12)** | N2/R9 (18 çift kapanış satırı çıkarıldı, yedek `data/trades.csv.tur198-yedek`; `audit_chain`'e dokunulmadı), R3'ün yarım-risk ayağı (ATH [gizli] → bugünkü özkaynak [gizli]; yedek `data/state.json.tur198-yedek`), R13 (yerel commit `1bdffa5`, push yok), Tur-195..198 canlıda |
| **Kapandı (Tur-198 §13, operatör onayıyla 19.12)** | N8 (`pip-audit` .venv'e kuruldu; canlı süreçlerin kullandığı .venv'de 14 pakette 190 açık kaydı → düzeltilmiş sürümlere yükseltildi, kullanılmayan `pypdf` kaldırıldı, yeniden tarama 0; `torch` PyTorch dizininden, `tvdatafeed` git'ten — PyPI'da taranamaz) |
| **Kapandı (Tur-198 §15)** | N24 (Tur-135 Gemini denetiminin karar günlüğüne bıraktığı sahte SPY açılışı — günlük DÜZENLENMEDEN okuyucuda birebir eşleşmeyle dışlanır, huni `sentetik_dislanan` raporlar), N28 (yeni: Tur-188'den beri sıkıştırılan günlerin karar hunisi `LOG_YOK` dönüyordu — 03.12–11.12; artık `.txt.gz` okunur) |
| **Yeni bulgu, kapandı (Tur-198 §12)** | N27 (bekçi tek 1 sn TCP denemesiyle yaşayan süreci öldürüyordu — 18.12 19:35, 19.12 06:14; artık 3 ardışık deneme, ara kaçırma 'flaky' diye loglanır) |
| **Kapandı (Tur-198 §11, örtük açıklar)** | A2/N12 (iç AI köprüsü quant'ta kapsam dışı → `validate_config` uyarısı `AI_LIVE_MODE bu stratejide etkisiz`), A5 (README canlı muafiyet işareti; liste Tur-136 notunda), N7 (lab kum havuzunun web/canlı katmana bağlanması testle yasak), N20 (opsiyon OI arşivi gece görevinde, fail-soft), C5 (R5 düzeltmesinden sonra yfinance kotasyon hatası 0 — 11.12: 71, 12.12→: 0), N17 (N16'nın süreç ölümü kaydıyla ayrışır) |
| **Ölçüm / bilgi — kod sorunu değil** | A1 (tahmin motoru ~%50 isabet: ACI DERS #2/#5, pano 'öngörü gücü yok' der), N10 (gölge kasalar zararda: hiçbir mekanizma kontrolü kârlı yapmıyor), R15 (canlı strateji kanıtsız: Tur-138/139 ölçümleri) |
| **Bilinçli / kabul** | R17 (oto-tarayıcı quant'ta atlanır: quant evreni Tur-101 gereği ÖLÇÜLEN odak listesi — tarayıcı değiştirseydi sadakat bozulurdu), N6 (Dolt IV önbelleği bilinçli olarak gece dışı, IV Rank taze `iv_history`'den; meta modeli R6, izleme listesi R17 kapsar), N5 (düzenleyici ücret modeli canlı P&L ile backtest'i ve quant kilidini değiştirirdi; kayma/makas modelli, emir yok) |
| **Operatör kararı** | A3 (kapsam), A4 (quant ileri sınaması kullanıcı kararıyla donuk), R9'un `equity_curve` geçmiş sıçramaları (Haziran sıfırlamaları; yeniden yazılmaz), R16 (`FOCUSED_PROVIDER` yapılandırması; uyarı var), N14 (görüntü ayağı KAPANDI — Tur-198 §14: görev sonucu artık on altılık + anlamıyla, 0x800710E0 'zaten çalışıyor, normal'; uyandırma: kullanıcı 19.12'de KAPALI tutmayı seçti; 'oturum açılmadan çalıştır' Windows parolası ister — kullanıcı), R2/R4 (uyku, görev ayarları), R3 frenleri (`.env` — kullanıcı 19.12'de dördünü de KAPALI tutmayı seçti; gece özeti ve açılış uyarısı sürer), R7 `WEB_TOKEN` ve Telegram token'ı (kimlik bilgisi: kullanıcı kendisi girer), R8 uzak yedek (kullanıcı 19.12: şimdilik push yok), `audit_chain` sahte halkaları |
| **Kapandı (Tur-198 §8, tasarım borcu)** | K3 (`scan_symbol` 581 → 371: altı blok yardımcıda; replay varsayılan + `IMPACT_COEF=0.5` 1.636 dosya bayt-eş, farksal SSR 3.000/3.000 + opsiyon 2.000/2.000), K1 (girintiye duyarlı kaynak iddiası 0 + koruma testi; 12 metin testi davranışa/AST'ye; kablolama sözleşmeleri bilinçli), R11 (azaltıldı: torch iş parçacığı sınırı, tek ağır geri test, resolve kısıcısı, R10; tarama turu eşikli izlenir — bölme kararı metriğe bağlı) |

## Özet tablo

| # | Önem | Bulgu | Kanıt (kısa) |
|---|---|---|---|
| R1 | K | Bütün uyarı kanalları sessiz: Telegram boş, ölü-adam dış ping'i yok | `TELEGRAM_BOT_TOKEN`/`CHAT_ID` BOŞ; deadman `BAYAT` dedi, gönderim atlandı |
| R2 | K | Proje seans açıkken kapalı; 7 açık sanal pozisyon izlenmiyor | `project.stopped` 14.12 22:36; 8799/8765 DOWN; Salı seansı açık |
| R3 | K | Sanal hesap [gizli] erimiş, hiçbir fren açık değil | equity [gizli] ↔ ATH [gizli]; 4/4 risk freni kapalı |
| R4 | Y | Gece hattı iki koşudur yarıda ölüyor | görev sonucu `0xC000013A`; son `BITTI` 14.12 12:14 |
| R5 | Y | Kotasyon akıl-sağlığı kapısı gerçek >%3 gün-içi hareketi reddediyor | IBM (açık poz.) 280,73 ↔ dünkü kapanış 271,95 → yfinance'e düşüş; NBIS 1.240 ret |
| R6 | Y | Meta-kapı kanıt döngüsü kopuk (`pwin` üretilmiyor) | gece özeti: son 60.000 satırda `pwin` dolu çözülmüş satır YOK |
| R7 | Y | Pano mutasyon uçları kimliksiz (WEB_TOKEN boş) | `/api/flatten`, `/api/reset-killswitch`, `/api/update-config` yerel her süreçten çağrılabilir |
| R8 | Y | Tek yedek OneDrive; uzak git yok, durum verisi git dışında | `git remote -v` boş; `/data/` gitignore'da; GitHub kopyası 2026-10-12'den |
| R9 | O | Defter geçmişi iki-yazıcı ve kasa-sıfırlama izleri taşıyor | equity_curve'de 42 sıçrama, Haziran'da 3 kez 1M$'a sıfırlama; trades.csv'de 44 NLV tutarsızlığı |
| R10 | O | Büyük dosyalar OneDrive'da ve sık yeniden yazılıyor | `predictions_log` 68 MB her 5 dk tümden; 1,08 GB `.pt` model; 2 GB `alpaca_hist`; 3 yetim `.tmp` (145 MB) |
| R11 | O | Monolitik ana süreç | tarama + 129 uçlu pano + tahmin servisi + gölge kasalar + torch tek süreçte |
| R12 | O | Bağımlılıklar sabitlenmemiş | 29 paket `>=`, 0 `==`, kilit dosyası yok |
| R13 | O | Çalışma ağacı = gece hattı; commit'ler dev ve seyrek | gece görevi ağaçtaki betiği koşar; son commit 441 dosya / +75.630 satır |
| R14 | O | Geniş hata yutma | `nihai/` altında 514 `except Exception`, 62'si doğrudan `pass` |
| R15 | O | Canlı strateji kanıtsız ve küçük örneklemli | `quant_trend` 41 işlem; TA dönemi 980 işlemde PF [gizli]; belgelenmiş kenar yok |
| R16 | D | İki-katman tarama tek sağlayıcıya düşmüş | config uyarısı `FOCUSED_PROVIDER == BROAD_PROVIDER (hub)` |
| R17 | D | Oto-tarayıcı fiilen kapalı, watchlist donuk | `[auto-screen] tarama ATLANDI — quant_trend günlük bar ister` |
| R18 | D | Yanlış/ölü yapılandırma anahtarları | `LLM_EVENT_MODEL` Gemini kipinde okunmuyor; `TV_PASSWORD` tanımlı ama TV kullanılmıyor |
| R19 | D | Sınırsız büyüyen ekleme dosyaları | `ai_decisions.jsonl` 67 MB, `live_features_log` 79 MB, logs 173 MB |
| R20 | D | `resolve()` 400 bar sabit geriye bakış | bilinen sınır (Tur-11); >400 barlık kesintide etiket kaybı |

---

## Ayrıntılar

### R1 — K — Uyarı kanalları sessiz
- `.env`: `TELEGRAM_BOT_TOKEN` ve `TELEGRAM_CHAT_ID` **boş**. Ölü-adam için dış snitch anahtarı da yok.
- `logs/deadman.log` 15.12 19:18: `seans=AÇIK verdikt=BAYAT` (predictions_log 1.241 dk, state 1.242 dk bayat)
  → çıkış kodu 1, ama bildirim gidecek kanal yok. Gece özeti: `(telegram yapılandırılmamış — gönderim atlandı)`.
- **Etki:** Madde 36/47 (heartbeat, operatör yönetişimi) ve Tur-59 ölü-adam mekanizması **kâğıt üstünde**.
  Proje kapanması, kill-switch, pozisyon kapanışı, kesinti — hiçbiri operatöre ulaşmıyor. R2 ve R4 tam da
  bu yüzden fark edilmeden sürüyor.
- **Öneri:** Telegram'ı doldur ya da başka bir kanal (e-posta/ntfy) ekle; ölü-adamın dış ping'ini kur
  (makine kapanınca alarmı yalnız dış servis verebilir).

### R2 — K — Seans açıkken proje kapalı, açık pozisyonlar izlenmiyor
- `logs/project.stopped` 2026-12-14 22:36:49 (TR); her iki port kapalı. 15.12 Salı seansı açık
  (deadman `seans=AÇIK`).
- `state.json`'da **7 açık quant_trend pozisyonu** (GE, LMT, V, AMZN, AMD, IBM, CRWD; ~10,8 bin $ nominal).
  Stoplar (ör. IBM 267,39, AMD 391,75) süreç kapalıyken uygulanmıyor; yeniden açılışta Tur-109 telafisi barları
  geriye doğru işler, ama o arada hiçbir kanıt (`predictions_log`, gölge kasalar) birikmiyor.
- **Etki:** ileri-sınama ve gölge ölçümlerinin takvimi (Tur-60 "asıl darboğaz kanıt kapsaması") boşa akıyor.
- **Öneri:** kapanmanın kasıtlı olup olmadığını doğrula; kasıtlıysa açık pozisyon politikası belirle
  (kapatmadan bırakmak = izlenmeyen risk).

### R3 — K — Sanal hesap [gizli] erimiş ve frenler kapalı
- `state.json`: `equity = [gizli]`, `ath_equity = [gizli]` → **çekilme [gizli]**.
  `trades.csv`: 1.021 işlem, toplam **[gizli]**, kazanma %33,1, **[gizli]**; kaybın neredeyse tamamı
  Temmuz–Eylül TA dönemi (event_breakout 980 işlem, [gizli]).
- Kalan sermaye [gizli] olduğu için quant_trend pozisyonları 1–7 adet; boyutlama, tavanlar ve gölge
  karşılaştırmalar artık **1M$ için tasarlanmış bir sistemi ölü bir hesapta** ölçüyor.
- `.env`: `DAILY_MAX_LOSS_PCT=0`, `CONSECUTIVE_STOPS_COOLDOWN=0`, `ENABLE_KILL_SWITCH` yok (vars. False),
  `RISK_DD_DURDUR` yok (vars. 0) → `validate_config` her açılışta `CANLI RİSK FRENİ KAPALI (4/4)` basıyor.
- **Etki:** Bu kâğıt üstünde bir portföy olsa da sistemin raporladığı her risk/performans sayısı bu bazdan
  etkileniyor; gerçek paraya geçilse aynı ayarlarla %98 çekilmede hiçbir mekanizma durdurmazdı.
- **Öneri:** quant_trend dönemi için ayrı bir kasa ya da bilinçli bir sıfırlama + en azından `RISK_DD_DURDUR`.

### R4 — Y — Gece hattı yarıda ölüyor
- `NihaiAlgo-ForwardHarness-Daily` son sonuç `0xC000013A` (STATUS_CONTROL_C_EXIT = süreç dışarıdan sonlandı);
  `ShadowRunner-Hourly` de aynı. `forward-harness.log`: 15.12 02:10 koşusu `BITTI` yazamadı (betiğin kendisi
  uyarıyor), 19:16:57 koşusu 3 sn sonra kesildi. Son başarılı tamamlanma **14.12 12:14**.
- Bütün görevler 19:16:54'te aynı anda koşmuş → büyük olasılıkla uyku/Modern Standby'dan uyanışta kaçırılan
  tetiklerin toplu çalışması ve ardından yeniden askıya alınma (bellekte Tur-112 notu ile tutarlı).
- `pusula-forward` (ayrı proje) `0xFFFD0000` ile başarısız.
- **Etki:** tahmin çözümü, kalibrasyon, günlük özet ve ileri-sınama güncellemesi düzensizleşiyor.
- **Güncelleme 16.12:** 12:00 koşusu tamamlandı (`BITTI 12:17:13`, çıkış 0); Deadman artık rc=0. Ama 15.12'de
  hiçbir koşu tamamlanmadı ve son 8 `BITTI`'den yalnız 2'si gece (23:30) koşusuna ait → gece tetiği sistematik
  olarak yarıda kalıyor. `ShadowRunner-Hourly` 16.12 16:30'da yine `0xC000013A`.

### R5 — Y — Kotasyon akıl-sağlığı kapısı gerçek hareketi eliyor
- `alpaca_provider._remember_close` **her** `get_bars` çağrısında (aralık fark etmeksizin) referans
  kapanışı günceller; quant_trend günlük bar çektiği için referans çoğu zaman **dünkü kapanış** olur
  (oluşan bar Madde 3 gereği atılır). Kapı `|last − ref| > %3` ise kotasyonu reddeder
  (`QUOTE_SANITY_PCT`, TTL 900 sn) ve yfinance'e (≈15 dk gecikmeli) düşer.
- Kanıt (14.12): `IBM kotasyonu ELENDİ (B-4): last=280.7250 vs son bar kapanışı=271.9500 — sapma %3.23`;
  IBM **açık pozisyon**. 11–14.12 arasında NBIS 1.240, IBM 459, MRVL 252, CVX 186 ret.
- **Etki:** tam da büyük hareket günlerinde stop/izleyen stop kontrolü gecikmeli veriye kayıyor; yfinance
  ayrıca `'currentTradingPeriod'` / `'exchangeTimezoneName'` hatalarıyla (71 kez) kotasyon veremiyor.
- **Öneri:** referansı yalnız gün-içi barlardan (1m/5m) al ya da günlük referansta eşiği ATR'ye göre ölçekle.

### R6 — Y — Meta-kapı kanıt döngüsü kopuk
- Gece özeti: `pwin: ÖLÇÜLEMEDİ — KAYNAK_YOK: … son 60000 satırında 'pwin' dolu çözülmüş satır yok`.
  Kök neden belgelerde var (BULGU-102-1): quant_trend 1m barda `QUANT_GUNLUK_BAR_GEREKLI` döndüğü için tahmin
  servisi aday üretmiyor. `META_GATE=shadow` "kanıt döngüsü yaşasın" diye açık tutuluyor ama döngü ölü.
- `neural` kaynağı ölçülüyor, ama taban oranı geçmiyor (Brier 0,2497 ↔ taban 0,2502, kalibratör önerilmez).
- **Etki:** `gate_sim`, `pwin_calibration` ve gölge terfi kapısının `pwin` yüzeyi sonsuza dek `INSUFFICIENT`.

### R7 — Y — Pano mutasyon uçları kimliksiz
- `WEB_TOKEN` boş (`.env`'de anahtar yok). `web_dashboard.istek_yetkili`: token boşsa yalnız
  `_capraz_tarayici(request)` (Origin/Sec-Fetch) denetlenir.
- Sonuç: bağlama 127.0.0.1 olduğu için uzaktan erişim yok, ama makinedeki **herhangi bir süreç** (betik,
  tarayıcı-dışı istemci, dış AI ajanı) `/api/flatten`, `/api/reset-killswitch`, `/api/update-config`,
  `/api/open-position` çağırabilir. Belgeli olay: dış ajanlar canlı deftere sahte işlem yazdı (12-04/12-06).
- **Öneri:** `WEB_TOKEN` tanımla (watchdog'lar zaten okuyabiliyor, Tur-134).

### R8 — Y — Yedekleme tek noktaya bağlı
- `git remote -v` **boş** (116 commit yalnız yerel `.git`). `/data/` ve `/logs/` gitignore'da → `state.json`,
  `trades.csv`, ön-kayıt defterleri (`ileri_*`), `audit_chain` yalnız OneDrive'da.
- GitHub temiz kopyası (`xakii-112/Trade-Algorithma`) 2026-10-12'de yüklendi, sonrası yok.
- **Etki:** OneDrive senkron çakışması / yanlışlıkla silme / fidye yazılımı durumunda kod geçmişi ve
  önceden kayıtlı ileri-sınama kanıtı (2027–2032 hükümleri) birlikte kaybolabilir.

### R9 — O — Defter geçmişinde bütünlük izleri
- `equity_curve.csv` 3.762 nokta: **42 sıçrama > 20 bin $**; Haziran'da üç kez 1.000.000'a sıfırlanma
  (06-08, 06-12), Temmuz'da ±30 bin $ **ileri-geri salınım** (iki yazıcının iç içe yazdığı imza).
- `trades.csv`: ardışık satırlarda `nlv_after − önceki − realized_pnl` farkı >1.000 $ olan **44 satır**
  (16 Temmuz ağırlıklı). Tam kopya satır yok (eski çift kayıtlar temizlenmiş).
- Bugünkü kod tek-yazar kilidi (`data/main.lock`) ve atomik yazımla korunuyor; risk **tarihsel veriye dayalı
  ölçümlerin** (PF, çekilme, tearsheet) bu kirliliği taşıması.

### R10 — O — OneDrive üzerinde büyük ve sık yazılan dosyalar
- `data/` toplam **4,56 GB**: `alpaca_hist` 1,99 GB, `neural_moe_xl_live1m_2026-09-23.pt` **1,08 GB**,
  `dolt_cache` 248 MB, `edgar_cache` 213 MB. CLAUDE.md'nin kendi kuralı araştırma önbelleklerini OneDrive dışına
  koymaktır.
- `predictions_log.csv` (68 MB) watchdog'un 5 dakikalık `resolve=true` çağrısıyla **tümden yeniden yazılıyor**
  → seans boyunca saatte ~0,8 GB senkron trafiği.
- 3 yetim `predictions_log.csv.*.tmp` (39–54 MB; 09.10 ve 25.11) → atomik yazımın yarıda kaldığı anlar;
  temizlenmemiş.

### R11 — O — Monolitik ana süreç
- Tek süreçte: 2 tarama katmanı + ana döngü + uvicorn (129 uç; bazıları saniyeler süren quant hesapları) +
  `LivePredictService` + gölge kasalar + Telegram dinleyicisi + torch MC-dropout. Tur-80/81 ölçümleri:
  süreç bir çekirdeğin %45'ini kullanıyordu; tek accuracy isteği 27–49 sn sürüyordu.
- Ağır bir pano isteği ya da torch iş parçacıkları tarama ve 1m stop döngüsüyle CPU/GIL paylaşıyor.

### R12 — O — Sabitlenmemiş bağımlılıklar
- `requirements.txt`: 29 paket `>=`, hiç `==`; `uv.lock`/`poetry.lock`/constraints yok. alpaca-py 0.43.4 →
  0.45.0 güncellemesi bekliyor; `_retry = 0` gibi özel alan yamaları (BULGU-82-6) kütüphane iç yapısına bağlı.
- Yeni bir makinede `pip install -r` farklı sürümler getirir; ölçülmüş bit-denklik iddiaları yeniden üretilemez.

### R13 — O — Commit disiplini ve gece hattı
- Gece görevi çalışma ağacındaki `forward-harness.ps1` ve modülleri koşar; yarım bir düzenleme gece hattına
  sızar. Son commit `f6852a6`: **441 dosya, +75.630/−3.724 satır** (Tur-110..187 tek commit); önceki de 21 turu
  tek commit'te topluyor → gerileme ayıklama (bisect) pratikte imkânsız.
- Kod commit'te olsa da ana süreç yeniden başlatılana kadar eski kod koşuyor ("commit'te" ≠ "canlıda").

### R14 — O — Geniş hata yutma
- `nihai/` altında **514** `except Exception`, **62**'si doğrudan `pass`; `main.py`'de 20. Fail-soft bilinçli bir
  tasarım (pano/gölge çökmemeli), ama karar yolunda yutulan bir hata sessiz davranış değişikliği demek.
- **Öneri:** karar yolundaki (`scan_symbol`, `position_manager`, `risk_manager`) yutmaları sayaçla `/metrics`'e
  bağla; 62 `pass`'ı en azından `logger.debug` yap.

### R15 — O — Canlı strateji kanıtsız
- `quant_trend`: 41 kapanmış işlem, [gizli] (hesap küçük olduğu için tutar anlamsız). Belgelerdeki tüm ölçümler
  (Tur-138: izleme listesi "100. yüzdelik", motor al-tut'un 40/40 gerisinde; Tur-139: 3σ izleyen stop değer yok
  ediyor) bu stratejinin de kenar taşımadığını söylüyor. Ön-kayıtlı quant ileri sınaması kullanıcı kararıyla
  **donuk** (veri revizyonu).
- **Etki:** canlı karar mekanizması ile "kanıtlanmış" durum arasında açık bir fark var; sistem raporlamada dürüst,
  ama karar yolunda kanıtsız bir strateji koşuyor.

### R16–R20 — D
- **R16:** `FOCUSED_PROVIDER == BROAD_PROVIDER (hub)` → iki-katman mimarisinin veri-kalitesi ayrımı yok; katmanlar
  yalnız paralellik sağlıyor.
- **R17:** `auto_screener` quant_trend'de her turda atlanıyor → watchlist ve odak/geniş bölümü elle değişmedikçe donuk.
- **R18:** `LLM_EVENT_PROVIDER=gemini` iken `LLM_EVENT_MODEL=claude-haiku-*` okunmuyor (config uyarısı her açılışta);
  `.env`'de kullanılmayan `TV_PASSWORD` gibi sırlar duruyor (gereksiz sır yüzeyi).
- **R19:** `ai_decisions.jsonl` 67 MB, `live_features_log` 79 MB, `logs/` 173 MB; `log_retention` yalnız `logs/`'u
  sıkıştırıyor, `data/` altındaki ekleme defterleri büyümeye devam ediyor.
- **R20:** `prediction_tracker.resolve` 400 bar sabit geriye bakış (Tur-11'den beri bilinen sınır); 1m'de ~1 seanslık
  kesintiden sonra etiketlenmemiş satırlar çözülemeyebilir.

---

---

## Ek: Amaç uyumu, doğruluk ve kod kalitesi

| # | Önem | Alan | Bulgu |
|---|---|---|---|
| A1 | K | Amaç | Tahmin motoru 7 aydır yazı-turanın altında; pano bunu "tahmin/olasılık" olarak sunuyor |
| A2 | Y | Amaç | İç AI 9.348 kararın 9.348'inde ABSTAIN; `advise` kipi bilgi üretmiyor |
| A3 | Y | Amaç | Kapsam kayması: kodun %41'i ve emeğin çoğu karara etki etmeyen AI/dev model araştırmasında |
| A4 | Y | Amaç | Canlı stratejinin ön-kayıtlı ileri sınaması dondurulmuş |
| A5 | O | Amaç | Canlı strateji PDF'in 53 maddesinin bir kısmından muaf; "spec'e uyum" canlıda kısmi |
| C1 | Y | Doğruluk | Quant izleyen stop canlıda 1m tepelerle ilerliyor, ölçümler günlük barla yapıldı |
| C2 | Y | Doğruluk | Risk ve çekilme realize nakitten hesaplanıyor; açık pozisyon zararları görünmüyor |
| C3 | O | Doğruluk | Çekilme kısıcı tek basamak: %10 ile %98 çekilmede aynı çarpan |
| C4 | O | Doğruluk | quant_trend en zayıf uzlaşmada (+⅓, bir ufuk ters) tam riskle giriyor |
| C5 | O | Doğruluk | yfinance yedeği tam ihtiyaç anında hata veriyor; failover zinciri boş dönüyor |
| K1 | Y | Kalite | Test dosyalarının %47'si kaynak metni okuyor; davranış yerine kod biçimi kilitleniyor |
| K2 | O | Kalite | Tam test paketi 21 dk 40 sn sürüyor (yeşil); 88 skip/xfail işareti |
| K3 | O | Kalite | 582 satırlık tek karar fonksiyonu ve 4.000–10.000 satırlık dosyalar |
| K4 | O | Kalite | Belgeler eskimiş ve kopyalanmış: README yanlış, CLAUDE.md = AGENTS.md (6.548 satır) |
| K5 | O | Kalite | Testler ve yorumlar özelliğe değil tur numarasına göre örgütlenmiş |

### A1 — K — Tahmin motoru yazı-turanın altında
`predictions_log.csv`: 339.179 tahmin, 335.751 çözülmüş. Aylık isabet:

| Ay | n | İsabet | Ort. yön-getiri (%) |
|---|---:|---:|---:|
| 2026-06 | 11.872 | %47,1 | −0,028 |
| 2026-07 | 38.788 | %46,8 | −0,018 |
| 2026-08 | 22.481 | %48,1 | −0,010 |
| 2026-09 | 76.938 | %48,4 | −0,002 |
| 2026-10 | 70.247 | %48,9 | +0,002 |
| 2026-11 | 58.156 | %49,5 | +0,004 |
| 2026-12 | 57.269 | %49,7 | +0,003 |

Hiçbir ay %50'yi geçmiyor (beraberlik ıska sayılıyor; hariç tutunca ~%50). Getiri maliyet öncesi baz puanın
altında, yani makas ve komisyon düşülünce negatif. Gece özeti: `neural` kalibratörü tabanı yenemiyor,
`pwin` kaynağı yok. Bu ölçümler sistemin kendi raporlarıyla tutarlı ve dürüstçe yazılmış. **Risk** şu:
pano "Tahmin", "Olasılık (kal.)", "Tipik hareket" ve yön renkleriyle bilgi varmış gibi görünen bir yüzey
sunuyor. Operatör ya da panoyu gören biri bunu sinyal sanabilir.
**Öneri:** tahmin sekmesine "taban oranı geçmiyor" uyarısını kalıcı olarak koy; ya da yön sütununu gizle.

### A2 — Y — İç AI hep çekimser
`predictions_log`'daki `ai_action` kolonunun dolu olduğu 9.348 satırın **tamamı `ABSTAIN`**. Belgelerdeki
Tur-38 ve Tur-60 ölçümleri de aynı: posterior güven tabanı hiçbir yönde 0,5'i aşmıyor. `AI_LIVE_MODE=advise`
canlıda açık ama her sinyale aynı "çekimser" görüşünü yazıyor. `enforce` açılsa her sinyali veto ederdi.
Sonuç: karar yolundaki AI köprüsü bilgi değil gürültü (log satırı) üretiyor.

### A3 — Y — Kapsam kayması
Belgelenen amaç "sinyal-only tarayıcı ve raporlayıcı". Bugün:
- `nihai/ai` 34.054 satır (üretim kodunun **%41**'i) ve canlı karara hiçbir etkisi yok (anayasa gereği gölge).
- Araştırma 2B, 27B ve 104,6B parametreli modellere uzanıyor (Colab A100, Drive). Belgelenen sonuç:
  "damıtmasız 27B'ye EŞİT", "KATKI_YOK", "işlemde iyi değil (FARK_YOK)".
- 129 pano ucunun 27'si quant paneli, 15'i AI.

Bu yüzey bakım yükü getiriyor: test süresi (K2), tek süreç yükü (R11), denetim turları. Bütün bunlar
temel sorunun (R1–R3: uyarı yok, hesap erimiş, kenar yok) önüne geçmiş durumda.

### A4 — Y — Canlı stratejinin ileri sınaması donuk
`docs/ONKAYIT_QUANT_PORTFOY_2026-11-18.md` canlı `quant_trend`'in ön-kayıtlı ileri sınaması. Tur-134'te
veri revizyonu yüzünden çıkış 3 tetiklendi ve kullanıcı kararıyla "olduğu gibi bırakıldı": defter 11-23'ten
beri donuk. Bellekteki not da aynısını söylüyor. Sonuç: karar yolundaki tek strateji için bağımsız ileri
kanıt üreten mekanizma çalışmıyor. Diğer iki ön-kayıt (σ_ML21, kripto) canlı stratejiyle ilgili değil.

### A5 — O — Spec uyumu canlıda kısmi
README'nin kendi notu: quant_trend Madde 1 (olay girişi), 8 (RR kapısı yapısal olarak etkisiz; 3σ/3R her
zaman RR=3,0), 11 (zaman stopu), 16 (rejim kapıları), 18 (kalite skoru) ve seans sonu düzleşmeden **muaf**.
Madde 10 ve 20 frenleri de `.env`'de kapalı (R3). "53 maddelik spec'i uygular" iddiası bugünkü canlı ayarda
yaklaşık yarısı için geçerli değil.

### C1 — Y — Canlı izleyen stop ile ölçülen kural farklı
`position_manager._apply_trailing` (`position_manager.py:845`): quant pozisyonda
`yeni = high_water − izleyen_mesafe`. Mesafe girişteki **günlük** 3σ'dan gelir, ama `high_water` canlıda
**1 dakikalık barların tepesinden** güncellenir (`update_all_with_1m_bars`). Backtest ve ön-kayıtlı ölçümler
ise günlük barla yapıldı. Gün-içi tepe günlük kapanıştan yüksek olduğu için canlı stop sistematik olarak daha
sıkı ve daha erken tetiklenir. Fark ölçülmüş (t=−1,77) ama değiştirilmemiş. Açık pozisyonlarda görülüyor:
GE stopu 324,75 = 1m tepe 349,11 − 24,36.
**Sonuç:** canlı performans, backtest'in ölçtüğü kuralın performansı değil.

### C2 — Y — Risk tabanı realize nakit
`state.json`: `equity == cash_balance == [gizli]`. 7 açık pozisyonun açık K/Z'si buna dahil değil.
`RiskManager._current_risk_pct` çekilmeyi `equity` üzerinden hesaplıyor; piyasa değerini katan
`RISK_TAVAN_PIYASA` (`tavan_piyasa_degeri`) **kapalı** (kullanıcı kararı, Tur-128). Açık zarardaki bir
portföy, pozisyon kapanana kadar risk boyutlamasında ve tavanlarda görünmüyor. Örnek: AMD girişi 488,71,
son 414,64 (−%15).

### C3 — O — Çekilme kısıcı tek basamak
`_current_risk_pct`: `dd >= drawdown_throttle_threshold` ise risk **bir kez** `drawdown_risk_multiplier` ile
çarpılıyor. %15 çekilme ile çok daha derin bir çekilme aynı çarpanı alıyor; çekilme derinleştikçe kademeli kısma ya da
durdurma yok (`RISK_DD_DURDUR=0`, R3).

### C4 — O — Zayıf uzlaşmada tam risk
`detect_quant_trend`: `skor > 0` ise LONG. Skor {−1, −⅓, +⅓, +1} değerlerini alır, yani +⅓ (21/63/252
ufuklarının biri ters) yeterli. Kalite skoru kapı değil, boyut da skora bağlı değil. AMD (03.12, skor +0,33)
ve IBM (07.12, skor +0,33) bu yolla tam riskle açılmış. AMD girişi önceki günlük kapanışın (457,75) **%6,8
üstünde** (488,71) yapılmış; 3σ stop o gün σ_EWMA %6,83 ile %20,6 uzakta. Kural ön-kayıtlı olduğu için
"hata" değil, ama +⅓ ile +1'in aynı riski alması ölçülmemiş bir tasarım kararı.

### C5 — O — Failover zinciri ihtiyaç anında boş
R5'teki reddin ardından yfinance yedeğine düşülüyor, ama yfinance 11–14.12'de 71 kez `'currentTradingPeriod'` /
`'exchangeTimezoneName'` istisnası verdi (`data_provider.get_quote`). Yani büyük hareket günlerinde zincir
iki halkada da kotasyonsuz kalabiliyor. Kotasyonsuz durumda stop kontrolü bir sonraki 1m bara kalıyor.

### K1 — Y — Testlerin yarısı kaynak metni kilitliyor
350 test dosyasının **165**'i (`%47`) `read_text()`, `ast.parse` ya da `inspect.getsource` ile kaynak kodu
metin olarak okuyor (toplam 547 çağrı). Bu testler "fonksiyon X'i şu satırdan çağırıyor mu", "şu import var mı"
gibi soruları soruyor. Anayasa kuralları için bilinçli bir seçim (ör. AI importu yasağı). Ama bu kadar yaygın
olunca davranış değişmeden yapılan her yeniden düzenleme testleri kırıyor, kod biçimi değişmeden davranışı
bozan bir değişiklik ise yeşil geçebiliyor.

### K2 — O — Test paketi yavaş (ama yeşil)
Tam koşu (2026-12-15, tam çıktıyla): **7.462 geçti · 1 atlandı · 1 xfail · 0 hata, 1.300 sn (21 dk 40 sn)**;
belgelerde Tur-85'te 343 sn idi (paket ~3,8× büyüdü). En yavaş 15 testin çoğu 27B/PETA araştırma testleri
(her biri 10–43 sn) → üretim kodu için hızlı bir alt küme (ör. `-m "not arastirma"`) yok. Kaynakta 88
skip/xfail işareti var (koşuda yalnız 2'si tetiklendi). İlk denemedeki "özetsiz bitiş" çıktı kırpmamdan
kaynaklanan bir ölçüm hatasıydı, paket kusuru değil.

### K3 — O — Dev fonksiyon ve dosyalar
- `main.scan_symbol` **582 satır** (`main.py:468–1050`): guard'lar, sinyal, çapa, gölge köprü, SSR, AI, boyutlama,
  opsiyon dalı ve loglama tek fonksiyonda; içinde onlarca erken `return`.
- `web_dashboard.html` 10.322 · `neural.py` 4.338 · `api_quant.py` 4.027 · `quant_math.py` 3.872 ·
  `web_dashboard.py` 2.521 · `backtest.py` 2.063 satır.
- Etki: inceleme maliyeti, birleşme çatışmaları ve gerileme riski yüksek. Canlı karar yolunu birim düzeyinde
  test etmek zor (K1'in kaynak-metin testlerine yönelmesinin bir nedeni bu).

### K4 — O — Belgeler eskimiş ve kopyalanmış
- `CLAUDE.md` ve `AGENTS.md` **6.548 satır** ve içerikçe aynı (AGENTS = 5 satır başlık + CLAUDE[5:]). Asistan
  yönergesi olarak bir oturumun bağlamına sığmıyor. Aynı metinde sonradan çürütülen bulgular üstü çizili
  duruyor (ör. IV bandı Tur-51).
- README eskimiş:
  - Mimari diyagramda tek sağlayıcı yfinance görünüyor ve hub yok.
  - `yfinance (varsayılan)` yazıyor; canlıda `DATA_PROVIDER=hub`.
  - "Greekler `py_vollib` ile" yazıyor; artık `options_math` yolu var.
  - CLAUDE.md test dosyası sayısını "~250" diyor; gerçekte 350.
- `docs/` altında ~170 tur raporu var ve güncel durumu tek yerde özetleyen bir belge yok.

### K5 — O — Tur-odaklı örgütlenme
195 test dosyası `test_turNNN_*.py` adlı. Yorumların büyük kısmı `Tur-128 (BULGU-128-11, Gemini 3. tur): …`
biçiminde denetim tarihçesi taşıyor. Bir modülün testlerini bulmak için tur numarasını bilmek gerekiyor;
kod okuru davranışı öğrenmek için tarihçeyi okumak zorunda kalıyor.

## Olumlu doğrulamalar (risk DEĞİL)
- `ruff check .` **temiz**. `tools.sync_mainhub`: **MainHub güncel, sürüklenme yok**.
- `state.json` ve `trades.csv` yazımı atomik (`atomic_write_text` / `atomic_replace`, OneDrive kilidine
  yeniden-denemeli); `data/main.lock` ile tek ana süreç garantisi var.
- `.env` ve `.env.*` gitignore'da; sırlar git'e girmiyor. Web 127.0.0.1'e bağlı.
- `trades.csv`'de bayt-bayt aynı satır yok. *(Düzeltme 16.12: çıkış zamanı birkaç saniye farklı olan çift
  kapanışlar VAR — bkz. N2.)*
- **Test paketi YEŞİL:** 7.462 geçti, 1 atlandı, 1 xfail, 0 hata (21 dk 40 sn). Yüzlerce `RuntimeWarning`
  (overflow/invalid) uç-girdi testlerinden geliyor; bunlar bilinçli NaN/taşma korumalarının sınaması.
- Süreçler arası yazım kilitleri yerinde: `predictions_log`, `trades.csv`, `audit_chain`, `iv_history` yazımı
  `atomic_io.dosya_kilidi` altında. Pano CORS/CSRF/Host (DNS rebinding) korumaları kodda var.
- Kurulu ana paketler güncel sürümlerde (fastapi 0.136, starlette 1.2, uvicorn 0.48, requests 2.34, urllib3 2.7,
  torch 2.13). `torch.load` üretim yolunda `weights_only=True`; `meta_gate` pickle'ı doğrulamalı yükleniyor.
  Git'e sır/anahtar dosyası girmemiş; loglarda Alpaca/Telegram anahtar deseni bulunmadı.

## Ek 2: 2026-12-16 taraması — defter bütünlüğü, boyutlama, veri kaynağı

Yöntem: `trades.csv` sayısal sütunlarının uç değerleri, aynı girişe ait çoklu kapanışlar, giriş nominalinin o
anki NLV'ye oranı (yaklaşık: `nlv_after − realized_pnl`), gece görevi günlüğü, zamanlanmış görev sonuçları,
artefakt tarihleri ve güvenlik desenleri (pickle/exec/zaman aşımı/CORS/sır) tarandı. Kod değişmedi.

| # | Önem | Bulgu | Kanıt (kısa) |
|---|---|---|---|
| N1 | Y | Pozisyon başına nominal tavanı ve asgari stop mesafesi yok; boyut yalnız stop mesafesinden türüyor | Eski stratejilerde medyan giriş nominali NLV'nin %55'i, en yüksek %661; 34 işlem −3R'den kötü ve toplam [gizli] (net zararın %43'ü) |
| N2 | Y | Defterde çift kapanışlar ve aynı girişin iki kez kapanması | 18 çift kapanış satırı ([gizli] iki kez sayılmış), 5 günde; ayrıca 20 satır aynı girişi farklı saatlerde ikinci kez kapatıyor |
| N3 | O | R-çarpanı istatistikleri birkaç minik-riskli işlemin esiri | `risk_dollars` 0,22 $'a kadar iniyor, 49 işlemde <10 $; `planned_rr` 243,8'e, `r_multiple` [gizli]'e çıkıyor |
| N4 | O | Hub kapalıyken gece görevi sessizce yfinance'e geçiyor; tahmin defterinde kaynak sütunu yok | 16.12 koşusunda 30/30 `get_bars` yfinance yedeğinden; `predictions_log`'da feed/kaynak sütunu yok |
| N5 | O | Maliyet sütunları boş ya da hep sıfır | `fees` ve `opportunity_cost` dolu satırlarda hep 0; `delay_cost`/`market_impact`/`total_shortfall` 676/1.021 satırda boş |
| N6 | D | Bayat artefaktlar | `meta_model.json` 2026-06-10 (META_GATE gölgesinin modeli, quant_trend'den önce); `dolt_cache` 2026-09-01; `watchlist.json` 2026-09-26; canlı nöral gölge 2026-09-23 |
| N7 | D | `ai.lab.run_sandbox` gerçek bir kum havuzu değil | süreç-içi `exec`; `np`/`pd`/`scipy` modülleri açık (ör. `pd.read_pickle` erişilebilir); öznitelik erişimi kısıtsız |
| N8 | D | Bağımlılık güvenlik taraması yok | `pip-audit` kurulu değil; kilit dosyası yok (R12 ile birlikte) |

### N1 — Y — Boyutlamada nominal tavan ve asgari stop mesafesi yok
- `.env`'de `MAX_POSITION_NOTIONAL` yok, yani varsayılan 0 = kapalı (Tur-40). Kodda asgari stop mesafesi
  (`min_stop` vb.) kuralı bulunamadı. Adet = risk $ / (giriş − stop) olduğundan, stop girişe çok yakınsa nominal
  patlıyor. Kalan frenler marj/alım gücü ve net yönsel tavan.
- Defter kanıtı (giriş nominali / yaklaşık NLV):

  | Strateji | İşlem | Medyan stop mesafesi | Medyan nominal/NLV | En yüksek |
  |---|---|---|---|---|
  | EventBreakout V1 | 279 | %1,43 | %56 | %661 |
  | event_breakout V1 | 701 | %1,20 | %55 | %544 |
  | quant_trend V1 | 41 | %5,57 | %13 | %22 |

  38 işlemde tek pozisyonun nominali NLV'nin 2 katını aştı (Reg-T %50 marjla mümkün olmaması gereken düzey;
  NLV yaklaşık hesaplandığı için kesin sayı değil, büyüklük mertebesi).
- En kötü örnek: EG 2026-09-18, risk 241,70 $, stop mesafesi %0,04, 1.467 hisse ≈ 587 bin $ nominal; 1 dk sonra
  %6,4 aleyhte açılış → **[gizli] = [gizli]**. PKG aynı sabah [gizli].
- R'si −3'ten kötü 34 işlemin toplamı **[gizli]**: hesabın toplam [gizli] zararının %43'ü.
- **Bugünkü durum:** `quant_trend` 3σ günlük stop kullandığı için nominal %3–22 aralığında; risk bugün küçük.
  Ama koruma stratejinin geniş stop üretmesine bağlı, kuralda değil. `event_breakout` hâlâ
  `STRATEGY_MODES`'ta seçilebilir; geri dönülürse aynı kuyruk riski geri gelir.

### N2 — Y — Defterde çift kapanışlar
- Aynı (sembol, giriş zamanı, adet, çıkış fiyatı) ile **18 fazladan satır**; çıkış zamanları birkaç saniye arayla.
  İkinci kopyaların toplamı **[gizli]** (zarar iki kez sayılmış). Günler: 17.07 (2), 27.08 (3), 10.09 (9),
  14.09 (2), 17.09 (2). 17.09'daki ARE/HON Tur-80'de bilinen iki-kayıtçı olayı; diğer 4 gün belgelenmemiş.
- Ayrıca **20 satır** aynı girişi farklı saatlerde ve farklı fiyattan ikinci kez kapatıyor. 17.07 sabahı 8 sembol
  (DIS, MCO, GOOG, HBAN, PWR, TPL, WTW, HON) hepsi ikişer kez; AKAM 14.09 ve ertesi gün; TPL 15.09 [gizli] ve
  ertesi gün **[gizli]**. Ya aynı pozisyon iki süreçte ayrı ayrı yönetilmiş ya da aynı sembolde iki pozisyon
  aynı giriş damgasını taşıyor (BULGU-80-5 sınıfı). İki durumda da PF, kazanma oranı ve toplam P&L bozuk.
- Önceki bölümdeki "tam-kopya satır yok" doğru ama yanıltıcıydı: denetim bayt-eşliğine bakıyordu, çıkış zamanı
  farklı kopyaları göremiyordu.
- **Öneri:** (sembol, giriş zamanı, adet) anahtarına göre tekilleştirme raporu; silme operatör kararı.
  `audit_chain`'e dokunulmamalı.

### N3 — O — R istatistikleri minik-riskli işlemlerin esiri
- `risk_dollars` en düşük 0,22 $; 49 işlemde 10 $'ın altında. Böyle işlemlerde birkaç sentlik hareket onlarca R
  yazıyor (ABBV `planned_rr` 243,8 ve [gizli]; EG [gizli]).
- Ortalama R, R dağılımı ve R tabanlı her kanıt kapısı bu uçlardan orantısız etkileniyor. Dolar bazlı ve
  kırpılmış R ile yeniden raporlanmalı.

### N4 — O — Gece görevinde sessiz veri kaynağı değişimi
- Gece görevi hub üzerinden çalışıyor (`DATA_PROVIDER=hub`). 16.12 12:00 koşusunda hub kapalıydı:
  30 sembolün 30'unda `[failover] secondary (yfinance) kullanildi: …get_bars`.
- Tahminler IEX kotasyon/barlarıyla yazılıyor; yedek yolda çözüm yfinance'in konsolide barlarıyla yapılır.
  `predictions_log`'da hangi feed'le çözüldüğünü gösteren sütun yok, bu yüzden iki kaynak sonradan ayrılamıyor.
- Bugün zarar yok: proje 14.12'den beri kapalı olduğu için 16.12 koşusu yeni satır çözmedi (son toplu çözüm
  14.12 17–22 arası, hub açıkken canlı süreçte). Ama proje kapalıyken açık kalan tahminler yedek kaynakla çözülür.

### N5 — O — Maliyet sütunları anlamsız
- `fees` dolu her satırda 0; `opportunity_cost` da 0. `delay_cost`, `market_impact`, `total_shortfall`
  1.021 satırın 676'sında boş (14.09.2026'dan önce kapanan bütün işlemler).
- Alpaca hisse komisyonu sıfır olsa da SEC/TAF ücretleri ve kayma P&L'ye yansımıyor. Sanal sonuçlar gerçekte
  elde edilecekten biraz iyimser.

### N6 — D — Bayat artefaktlar
- `data/meta_model.json` 2026-06-10: META_GATE gölgesinin modeli, quant_trend'e geçmeden ve canlı 1m verisinden
  önce eğitilmiş. R6'daki boş `pwin` döngüsüyle birlikte bu kapının bugün bir şey ölçmediği anlamına geliyor.
- `data/dolt_cache` 2026-09-01'den beri yenilenmemiş (`volatility_history`). IV Rank `iv_history`'den beslendiği
  için (14.12'ye kadar güncel) doğrudan etkisi sınırlı.
- `watchlist.json` 2026-09-26 (R17 ile tutarlı), canlı nöral gölge modeli 2026-09-23.

### N7 — D — `ai.lab` kum havuzu
- `run_sandbox` kodu aynı süreçte `exec` ile çalıştırıyor. Yerleşikler kısıtlı ama `np`, `pd`, `scipy` modül
  nesneleri hazır geliyor ve öznitelik erişimi kısıtsız (ör. `pd.read_pickle`, `np.save` erişilebilir).
- Modül docstring'i bunun düşman koda karşı güvenlik sınırı olmadığını açıkça yazıyor ve bugün web'den
  çağrılmıyor. Risk ancak bir gün LLM çıktısı ya da pano girdisi bu fonksiyona bağlanırsa doğar; öyle bir
  bağlantı yapılmadan önce alt süreç + işletim sistemi kısıtlaması gerekir.

### N8 — D — Bağımlılık güvenlik taraması yok
- `pip-audit` (ya da eşdeğeri) kurulu değil, CI yok, kilit dosyası yok. Paketler bugün güncel; ama `>=` sabitleme
  ile bir sonraki kurulumda ne geleceği belirsiz ve bilinen açıklar düzenli kontrol edilmiyor.

## Ek 3: 2026-12-16 taraması (2) — açık pozisyonlar, gölge katmanlar, zaman ve görevler

Yöntem: `state.json`'daki 7 açık pozisyonun stopları yfinance günlük barlarıyla (14–15.12) kıyaslandı;
`ai_shadow_runner_log.jsonl` (339 koşu), `golge_kasalar/islemler.csv` (12.934 işlem), 14.12 karar günlüğü
(14.929 satır), zamanlanmış görev tanımları, `.env` ↔ `.env.example` ↔ kod, borsa takvimi tarandı. Kod değişmedi.

| # | Önem | Bulgu | Kanıt (kısa) |
|---|---|---|---|
| N9 | Y | Proje kapalıyken 7 açık pozisyondan 3'ünün stopu delindi, kimse uyarılmadı | 15.12: LMT dip 587,21 ↔ stop 587,60 · V 416,29 ↔ 421,44 · IBM 262,29 ↔ 267,39 |
| N10 | Y | Altı gölge kasanın altısı da zararda; meta-kapı kontrolden kötü işlem seçiyor | PF: kontrol [gizli] · meta_kapi **[gizli]** · noral [gizli] · golge_kopru [gizli] · olasilik_boyut [gizli] · ai_karar [gizli] |
| N11 | O | Gölge AI koşucusu 3 aydır nöral tahmin üretmiyor ve hiç yön vermedi | 339 koşuda 0 LONG / 0 SHORT; `n_neural` son kez 2026-09-23'te >0 |
| N12 | O | AI danışmanı canlı stratejide kendini kapsam dışı ilan ediyor | 14.12'de 1.516 adayın 1.516'sı `AI_ADVISE: KAPSAM_DISI_QUANT` |
| N13 | O | Defterler farklı saat dilimlerinde ve dilim etiketi yok | AMD açılışı: karar günlüğü `20:44:56` (TR) ↔ `trades.csv`/`state.json` `12:44:55` (ET) |
| N14 | D | "-SYSTEM" adlı bekçi görevleri aslında kullanıcı oturumuna bağlı | 5 görevin 5'i `<kullanici>` / `Interactive`; yalnız ForwardHarness'ta `WakeToRun` açık |
| N15 | D | Karar günlüğü gürültülü | 14.12: 646 `SESSION_CLOSED` (dakikada bir), aynı semboller her turda 1.516 kez `SECTOR_CAP` |

### N9 — Y — İzlenmeyen pozisyonlarda delinen stoplar
- Proje 14.12 22:36'dan beri kapalı (R2). 15.12 seansında günlük dipler:

  | Sembol | Adet | Stop | 15.12 dip | 15.12 kapanış |
  |---|---|---|---|---|
  | LMT | 3 | 587,60 | 587,21 | 588,22 |
  | V | 7 | 421,44 | 416,29 | 417,06 |
  | IBM | 6 | 267,39 | 262,29 | 265,64 |

  GE, AMZN, AMD, CRWD stopların üstünde kaldı.
- Telegram boş olduğu için (R1) hiçbir uyarı çıkmadı. Tutarlar küçük (adetler 3–7), ama gerçek parayla aynı
  durum stopların hiç çalışmaması demek olurdu.
- Yeniden açılışta kod bunu doğru işlemeye çalışıyor: `_telafi` (BULGU-109-1) imleçten sonraki tam günleri
  günlük barla oynatıyor. Ancak 14.12'nin imleçten (14:34 ET) sonraki kısmı ölçülemiyor ve `BAR_BOSLUGU` olarak
  yazılıyor. Kayıt stop fiyatından düşecek; gerçek piyasada kapalıyken stop dolumu olmazdı, yani defter
  izlenmeyen günleri iyimser gösterecek.

### N10 — Y — Gölge kasaların hepsi zararda
- `golge_kasalar/islemler.csv`, 28.09 → 14.12, her mekanizma için ayrı 1M $ kasa:

  | Kasa | İşlem | Toplam K/Z | Kazanma | PF | Özsermaye |
  |---|---|---|---|---|---|
  | kontrol | 3.540 | [gizli] | %22,1 | [gizli] | [gizli] |
  | noral | 2.407 | [gizli] | %21,8 | [gizli] | [gizli] |
  | olasilik_boyut | 3.538 | [gizli] | %22,1 | [gizli] | [gizli] |
  | meta_kapi | 562 | [gizli] | %15,3 | **[gizli]** | [gizli] |
  | golge_kopru | 609 | [gizli] | %23,0 | [gizli] | [gizli] |
  | ai_karar | 2.278 | [gizli] | %25,9 | [gizli] | [gizli] |

- Hiçbir mekanizma kontrolü kârlı hale getirmiyor. Kasaların çoğu daha az işlem yaptığı için daha az kaybetmiş.
  `meta_kapi` işlem başına en kötü PF'ye sahip: elediği işlemler bıraktıklarından iyi. Bu, BULGU-60-1'deki
  "pwin ters sıralıyor" ölçümünün dördüncü bağımsız teyidi.
- `ai_karar` işlem başına zarar ([gizli]) kontrolün ([gizli]) üçte biri; gerçekten ayırt edici olan tek kasa bu, ama
  [gizli].

### N11 — O — Gölge AI koşucusu ölü
- `ai_shadow_runner_log.jsonl`: 339 saatlik koşunun hepsi `abstain=30`, toplam **0 LONG / 0 SHORT**.
  Tur-60'ta (40 koşu) ölçülen durum 3,5 ay sonra değişmemiş.
- `n_neural` 2026-09-23'ten beri her koşuda 0. Üç model manifestinin özellik şeması `FEATURE_NAMES` ile birebir
  eşleşiyor, yani şema kapısı sebep değil. En yeni (mtime) aday 1,08 GB'lık 282M MoE; her saatlik koşu bunu
  sıfırdan yüklüyor. Asıl kök neden doğrulanmadı.
- Sonuç: bu görev saatte bir kaynak tüketiyor (20 dk süre sınırı, `0xC000013A` sonlanmaları) ve bilgi
  üretmiyor.

### N12 — O — AI danışmanı canlı kararda yok
- `AI_LIVE_MODE=advise`; 14.12'de her quant adayına verilen görüş aynı: `KAPSAM_DISI_QUANT` ("karar motorunun
  kanıtı 1m/5 bar yön isabeti; quant işlemi günlük trend").
- Yani `nihai/ai` (kodun %41'i, A3) canlı stratejiye bugün hiçbir girdi vermiyor. Tasarım dürüst ama
  yatırımın getirisi sıfır.

### N13 — O — Karışık saat dilimleri
- Aynı olay: AMD açılışı karar günlüğünde `2026-12-03 20:44:56` (TR yerel), `trades.csv` ve `state.json`'da
  `2026-12-03 12:44:55` (ET, naive). `son_bar_ts` de ET naive. Hiçbir damga dilim etiketi taşımıyor.
- CLAUDE.md Alpaca/hub barlarını "naive-UTC" olarak anlatıyor; defterler bunun yerine ET kullanıyor. Dosyalar
  arası birleştirme yapan her analiz (otopsi, gölge terfi, denetim) bu farkı elle bilmek zorunda. Sistemin
  geçmişindeki birkaç bulgu (BULGU-16, 79-1, 106-8, 127-3) tam bu sınıftan.

### N14 — D — Görev ayarları
- `NihaiAlgo-HubWatchdog-SYSTEM` ve `PredictWatchdog-SYSTEM` adlarına rağmen `<kullanici>` hesabıyla ve `Interactive`
  oturum türüyle çalışıyor. Yeniden başlatmadan sonra kullanıcı oturum açana kadar hiçbir bekçi çalışmaz.
- `WakeToRun` yalnız ForwardHarness'ta açık. Deadman'ın uyku sırasında çalışmaması, "makine uyudu" durumunu
  yerelden fark etmenin tek yolunu kapatıyor (R1'deki dış ping de olmadığı için).
- Bekçilerin son sonucu `0x800710E0`: `IgnoreNew` politikasıyla zaten çalışan örnek nedeniyle reddedilen yeni
  tetik. Normal, ama sağlık panosunda hata gibi görünüyor.

### N15 — D — Karar günlüğü gürültüsü
- 14.12 günlüğü 14.929 satır: 8.343 `SKIP`, 1.516 `SHADOW`, 1.516 `AI_ADVICE`, 646 `SESSION_CLOSED`.
  Aynı TECH adayları (AVGO, AAPL, PLTR…) her taramada yeniden değerlendirilip aynı `SECTOR_CAP_3_TECH`
  gerekçesiyle eleniyor.
- Anlamlı olay (`POSITION_OPEN`/`CLOSE`) satırları binlerce tekrarın arasında kayboluyor; R19'daki büyüme ile
  aynı kök.

### Bu turda risk BULUNMAYANLAR
- Borsa takvimi 2030-12'ye kadar kurulu (`TAKVIM_ILERI_YIL=4`); 2027 tatilleri doğru.
- `.env`'deki 48 anahtarın hepsi `.env.example`'da belgeli ve kodda okunuyor; ölü anahtar yok (R18'deki iki
  anahtar Gemini kipine özgü okunmama durumu).
- Kesinti telafisi (`_telafi`) kaçırılan barları sırayla işliyor; ölçülemeyen aralığı uydurmuyor, `BAR_BOSLUGU`
  olarak yazıyor.

## Ek 4: 2026-12-16 taraması (3) — süreç yaşam döngüsü, ileri defterler, birikim işleri

Yöntem: `logs/system.log` (1 Eki → 14 Ara) başlatma satırları, bekçi günlükleri, Windows Uygulama/Sistem olay
günlükleri (14.12 18:30–18:45), ön-kayıt belgelerinin git durumu, `data/ileri_*` defter tarihleri, gece görevi
betiğinin çağırdığı adımlar ve `log_retention` kuru koşusu. Kod değişmedi.

| # | Önem | Bulgu | Kanıt (kısa) |
|---|---|---|---|
| N16 | Y | Ana süreç seans içinde sessizce ölüyor; ardından 8 sn arayla iki kez başlatılıyor ve ölümün kanıtı siliniyor | 14.12: log 18:39:30'da kesiliyor; 18:41:24 ve 18:41:32'de iki tam başlatma; olay günlüğünde çökme kaydı yok |
| N17 | O | Ana süreç sık yeniden başlıyor | `system.log`'da 1 Eki–14 Ara arası 50 başlatma; 25.11'de 4, 14.12'de 4 |
| N18 | O | Kripto ve σ ileri defterleri gece görevinde değil | ikisi de son kez 06.12'de yazılmış; `forward-harness.ps1` yalnız `ileri_quant_portfoy`'u koşuyor |
| N19 | D | Tahmin kaydı kilit çekişmesinde sessizce düşüyor | 14.12'de 3 kez `track kaydı atlandı: kilit alınamadı` (DEBUG düzeyi) |
| N20 | D | Opsiyon OI arşivi hiç birikmiyor | `data/option_archive` yok; hiçbir görev `nihai.data.option_archive`'ı çağırmıyor |
| N21 | D | Log saklama/sıkıştırma hiç çalışmıyor | `logs/`'ta 0 `.gz`; kuru koşu 16 sıkıştırma + 41 silme adayı gösteriyor; hiçbir betik çağırmıyor |

### N16 — Y — Sessiz ölüm ve çift başlatma
- 14.12 (Pazartesi, seans açık): `system.log`'un son normal satırı **18:39:30** (`tier:odak tur 720 bitti`).
  Sonraki satır **18:41:24**'te yeni bir başlatma. Arada traceback, `SystemExit` ya da hata yok. Windows Uygulama
  ve Sistem olay günlüklerinde de python için çökme kaydı yok. Süreç dışarıdan sonlandırılmış ya da yerel
  (Python dışı) bir nedenle ölmüş olabilir; hangisi olduğu kayıtlı değil.
- **İki başlatma:** 18:41:24'te bir süreç açılıyor (başlatanı belli değil), 18:41:30'da predict-watchdog
  `recorder DOWN - restarting` yazıp ikincisini açıyor (PID 29572). İkisi de `data/main.lock` denetimini
  geçip `run_loop`'a giriyor (`iki-katman aktif` iki kez, 18:41:27 ve 18:41:35). Gölge kasalar yalnız bir kez
  yükleniyor, yani bu kez biri erken düşmüş; ama hangisinin, nasıl düştüğü kayıtlı değil.
- **Kanıt kaybı:** her başlatma önceki stderr'i `predict_serve.err.prev.log`'a döndürüyor. İkinci başlatma,
  3 saniyelik ilk sürecin logunu `.prev`'e yazınca, asıl ölen sürecin (07:46'dan beri çalışan) stderr'i
  silinmiş oldu. Bugün `.prev` yalnız 18:41:24–18:41:27 satırlarını taşıyor.
- **Bağlantı:** N2'deki çift kapanışlar (10.09'da 9 satır, 17.09 ARE/HON) bu sınıfın sonucu. Tur-80 bekçi
  yarışını `proje-ac.ps1` tarafında düzeltmişti; 18:41:24'teki başlatıcı başka bir yol.
- **Öneri:** her başlatmaya PID'li ayrı stderr dosyası; çıkışta (atexit + sinyal) son satır; bekçinin
  "DOWN" kararından önce `main.lock` sahibini sorması.

### N17 — O — Sık yeniden başlatma
- 1 Ekim – 14 Aralık arasında 50 başlatma. Seans içi örnekler: 25.11 14:21 / 16:41 / 18:55 / 19:27, 14.12
  06:41 / 07:46 / 18:41 (×2).
- Her başlatma 1,08 GB'lık nöral gölge modelini yeniden yüklüyor (logda `GÖVDESİ KAPALI (p std 9,98e-08)`:
  282M model her girdiye aynı olasılığı veriyor, bilinen Tur-107 durumu). HMM önbellekleri ve izleyiciler
  sıfırlanıyor; pozisyonlar kesinti telafisiyle yeniden kuruluyor.
- Hangilerinin operatör, hangilerinin çökme olduğu ayrılamıyor (N16'daki kayıt eksikliği).

### N18 — O — Kripto ve σ ileri defterleri elle güncelleniyor
- `data/ileri_kripto_yaris/defter.csv` ve `data/ileri_sigma_ml21/defter_*.csv` son kez **06.12 14:49–14:51**'de
  yazılmış. Ön-kayıtlar "haftalık" diyor; gece görevi ise yalnız `research.ileri_quant_portfoy guncelle`'yi
  çağırıyor.
- Karar tarihleri uzak (2027–2031) ve güncelleme geçmiş veriyi yeniden indiriyor, yani boşluk kalıcı veri
  kaybı değil. Ama `quant` defterinde görülen "veri revizyonu" uyuşmazlığı (bugün 16.12 12:13 teşhisi:
  kanarya bit-denk, fark veri revizyonundan) seyrek güncellenen defterlerde daha büyük birikir.

### N19 — D — Tahmin satırları sessizce düşebiliyor
- `live_predict_service` `predictions_log.csv` kilidini alamazsa kaydı **atlıyor** ve bunu yalnız DEBUG
  düzeyinde yazıyor. 14.12'de 3 kez oldu (biri 19:02:54). Kilit çekişmesi gece görevi ya da pano `resolve`
  çağrısıyla çakışınca oluşuyor.
- Kayıp küçük ama ölçülmüyor: kaç tahminin düştüğünü gösteren bir sayaç yok.

### N20 — D — Opsiyon OI arşivi
- Tur-59 `option_archive`'ı "OI/hacim tarihsel akışı ancak bugünden biriktirilerek doğar" gerekçesiyle yazdı.
  Dizin hiç oluşmamış ve modülü çağıran görev yok. Opsiyon akışı/GEX araştırması için tarihsel veri sıfır.

### N21 — D — Log saklama çalışmıyor
- `python -m nihai.log_retention` kuru koşusu: 7–30 gün bandında 16 sıkıştırma adayı (14,5 MB), 30 günü
  geçmiş 41 dosya (14,1 MB). `logs/`'ta hiç `.gz` yok. Modül yazılmış ve ölçülmüş (×15,1), ama hiçbir görev
  ya da betik çağırmıyor.
- Boyut bugün küçük (`logs/` 174 MB); R19'daki sınırsız büyüyen `data/` dosyalarını kapsamıyor.

### Bu turda risk BULUNMAYANLAR
- Üç ön-kayıt belgesi (`docs/ONKAYIT_*`) çalışma ağacında değişmemiş; her biri tek commit'te eklenmiş.
- Disk: C: 207 GB boş (%79 dolu).
- `quant` ileri defteri bugün güncellendi; kanarya kilidi `GECTI` (kod aynı, fark veri revizyonundan).
- `contaminated_archive_20260702` (8,6 MB) bilinçli ayrılmış eski defter; canlı yola karışmıyor.

## Ek 5: 2026-12-16 taraması (4) — giriş fiyatı, log temizliği

Yöntem: Kasım–Aralık karar günlüklerinde 11.908 quant aday satırının `LIVE_ANCHOR` sapması, 36 `POSITION_OPEN`
satırı, `strategy.reanchor_to_live` kodu, `system.log`'daki bütün `ERROR` satırları ve hub günlükleri. Kod değişmedi.

| # | Önem | Bulgu | Kanıt (kısa) |
|---|---|---|---|
| N22 | O | Quant'ta canlı çapa kapısı kovalamayı sınırlamıyor | adayların %21'i sinyal fiyatından >200 bps uzakta (p5 −274, p95 +267 bps); RR her satırda 3,00 |
| N23 | D | Elle koşulan betikler üretim `system.log`'una yazıyor | 13.12 (Cumartesi) 15:19–15:20: `<string>` betiğinden sahte nesnelerle `scan_symbol` → 2 ERROR traceback |
| N24 | D | Sentetik SPY pozisyonunun izi canlı karar günlüğünde kalmış | `decision_log_2026_12_04.txt`: `POSITION_OPEN SPY LONG 1x @ 2.5750 … stop 1.0000 target 5.0000 RR 0.00` |

### N22 — O — Quant girişinde kovalama sınırı yok
- `reanchor_to_live` (Tur-39) bayat fiyatla girişi engellemek için yazıldı: canlı fiyat stopu geçmişse
  `STALE_PRICE_THROUGH_STOP`, RR eşiğin altına düşmüşse `STALE_RR` ile reddeder.
- Quant'ta önce `quant_capala` çağrılıyor ve stop ile hedefi σ-mesafesini koruyarak canlı fiyata taşıyor
  (Tur-97). Sonuç: RR yapısal olarak hep 3,00 kalıyor ve `STALE_RR` hiç tetiklenemiyor. Geriye yalnız "fiyat
  stopu geçti" kontrolü kalıyor; stop 3σ (çoğu sembolde %5–20) uzakta olduğu için bu da pratikte hiç bağlamıyor.
- Ölçüm (Kasım–Aralık, 11.908 aday): sapma medyanı −5 bps, p5 −274, p95 +267; adayların **%21**'i sinyal
  fiyatından 200 bps'ten fazla uzakta. Uç örnekler: INTC −449, CSCO −317, AVGO +338, PLTR +284 bps.
- Açılan pozisyonlarda sinyal fiyatı ↔ giriş: AMZN 252,25 → 242,17 (**−%4,0**), IBM 270,63 → 278,34 (+%2,85),
  CRWD 234,63 → 239,54 (+%2,1).
- Yön skoru dünkü kapanıştan hesaplanıyor; giriş bugünkü fiyattan yapılıyor. Gün içinde %3–4'lük hareketin
  beklenen getiriyi nasıl değiştirdiği ölçülmemiş. Bu bilinçli bir tasarım; ama "kaçmış hareket" için bir eşik
  ya da en azından ölçüm yok.

### N23 — D — Üretim günlüğüne test kirliliği
- `system.log` 1 Ekim'den beri yalnız **2** `ERROR` satırı içeriyor; ikisi de 13.12 Cumartesi 15:19 ve 15:20'de,
  `File "<string>"` kaynaklı (yani `python -c`/stdin betiği). Betik `scan_symbol`'u `SimpleNamespace` ve `None`
  sahte nesneleriyle çağırmış; traceback'ler AAPL tarama hatası gibi görünüyor.
- Tur-135 (BULGU-135) içe aktarma anında veri yollarını yalıttı, ama loguru sink'i hâlâ üretim `logs/`'una
  bağlanıyor. Üretim hatası arayan biri yanlış iz bulur. Diğer yandan gerçek üretim hatası neredeyse hiç
  `ERROR` olarak görünmüyor; bu da R14'teki yaygın hata yutmayla tutarlı.
- Kim koştuğu belirlenmedi (Claude/Codex/Gemini oturum kayıtlarına bakılmadı).

### N24 — D — Sentetik pozisyon izi
- Tur-135 Gemini denetiminin canlı `state.json`'a yazdığı sentetik pozisyonlar temizlenmişti. Ama
  `logs/decision_log_2026_12_04.txt`'in 864. satırında açılış kaydı duruyor (SPY, 2,575 $, RR 0,00).
- `trades.csv` ve `audit_chain.jsonl`'da SPY izi yok, yani defterler temiz. Karar günlüğünü okuyan bir analiz
  (karar hunisi, otopsi) bu satırı gerçek açılış sayar.

### Bu turda risk BULUNMAYANLAR
- Hub günlüklerindeki uyarıların neredeyse tamamı R5'teki B-4 kotasyon reddi (NBIS, CVX, JPM, LMT); bağlantı
  ya da 405/429 hatası yok.
- Pano uçlarında `system.log`'a düşen 500 hatası yok.

## Ek 6: 2026-12-16 taraması (5) — etiket kaybı, harici LLM, doğrulanan sağlam alanlar

Yöntem: `predictions_log.csv`'nin 339.179 satırının çözüm durumu, `.env`'deki LLM anahtarlarının yalnız
dolu/boş durumu (değer okunmadı), `llm_event` çağıranları ve pano ucu, sistem saati (`w32tm`), quant skorunun
geçmiş/bölünme korumaları, opsiyon zinciri hataları. Kod değişmedi.

| # | Önem | Bulgu | Kanıt (kısa) |
|---|---|---|---|
| N25 | D | 3.428 tahmin "çözüldü" işaretli ama sonucu yok; bir daha denenmiyor | `hit` boş, `fwd_price`/`fwd_ret_pct` %100 boş; 24.07'de 1.456, 14.12'de 193 |
| N26 | D | Dolu Gemini anahtarı canlı yolda kullanılmıyor, ama kimliksiz bir uç onu harcayabilir | olay-LLM önbelleği son kez 21.09'da yazılmış; `POST /api/llm-events/refresh` sembol başına 40 dosyaya kadar Gemini çağırıyor |

### N25 — D — Kalıcı etiket kaybı
- Defterde bekleyen (çözülmemiş) satır yok, ama çözülmüş satırların 3.428'inde (%1,0) ileri fiyat ve sonuç
  boş. Bu satırlar çözülmüş sayıldığı için `resolve()` onları bir daha denemiyor; isabet hesaplarından sessizce
  düşüyorlar.
- Dağılım: Temmuz 2.285 (24.07 tek günde 1.456), Ağustos 513, Eylül 223, Kasım 38, Aralık 295 (14.12'de 193).
  Semboller arasında eşit dağılmış (JPM, ONDS, NBIS, TSM, SNDK, CSCO ~120'şer); veri kesintisi günlerine
  yığılıyor. R20'deki 400 barlık geriye bakış sınırının ölçülmüş sonucu.
- Etki küçük (%1), ama kayıp rastgele değil, kesinti günlerine bağlı. Bu günler oynak günlerse isabet hafifçe
  yanlı olur.

### N26 — D — Kullanılmayan harici LLM anahtarı
- `.env`'de `GEMINI_API_KEY` dolu, `ANTHROPIC_API_KEY` boş, `LLM_EVENT_PROVIDER=gemini`.
- `llm_event` yalnız `llm_event` stratejisinden (canlıda aktif değil) ve panodan çağrılıyor.
  `data/llm_event_cache/` 6 dosya, en yenisi **21.09.2026**: üç aydır hiçbir olay çıkarımı yapılmamış.
- `POST /api/llm-events/refresh` uçta ayrıca yetki kontrolü yapmıyor. Global CSRF katmanı tarayıcıdan gelen
  çapraz isteği reddediyor, ama `WEB_TOKEN` boş olduğu için (R7) yerel her süreç bu ucu çağırıp Gemini
  kotası/maliyeti harcatabilir. Kullanılmayan bir anahtarın tek etkisi bu yüzeyi açık tutmak.

### Bu turda doğrulanan, risk OLMAYAN alanlar
- **Sistem saati:** W32Time `Automatic`/`Running`, kaynak `pool.ntp.org`, son senkron 16.12 17:20 (Tur-76
  onarımı kalıcı).
- **Quant veri korumaları:** `detect_quant_trend` `MIN_BAR`'dan kısa geçmişte `WAIT` veriyor (yeni halka arzlar
  sahte skor almıyor); herhangi bir ufuk tanımsızsa skor NaN, kısmi skor yok. Alpaca günlük barları
  bölünme/temettü düzeltmeli isteniyor (`_adjustment()`), yfinance `auto_adjust=True`.
- **Opsiyon yolu:** `OPTION_MODE=stock`; Ekim'den beri `system.log`'da tek bir zincir hatası var (MU, olmayan
  bir vade istendi, 14.12).
- **Tahmin çözümü:** defterde bekleyen satır yok; gece görevi ve canlı süreç birikmiş satırları temizliyor.

## Önerilen öncelik sırası
1. **R1** uyarı kanalını aç (en ucuz, diğer her şeyi görünür yapar).
2. **R2/R4** projenin kapalı olma nedenini ve uyku/görev ayarlarını düzelt.
3. **R7** `WEB_TOKEN` tanımla.
4. **R8** uzak bir git yedeği + `data/` ön-kayıt defterleri için ayrı yedek.
5. **R5** kotasyon kapısının referansını düzelt (açık pozisyon stoplarını doğrudan etkiliyor).
6. **N9** projeyi açmadan önce 3 delinmiş stopun nasıl defterleneceğine karar ver (stop fiyatı ↔ ilk açılış).
7. **R3 + N1** hesap bazı, en az bir çekilme freni, pozisyon başına nominal tavanı ve asgari stop mesafesi
   hakkında karar ver.
8. **N16** sürecin neden öldüğünü kaydet (PID'li stderr, çıkış satırı) ve çift başlatmayı kapat; N2 bunun sonucu.
9. **N2** defter tekilleştirme raporu (silmeden önce operatör onayı); performans sayıları ancak sonra okunur.
10. Kalanlar: R6 kanıt döngüsü, R10 OneDrive yükü, R12 bağımlılık kilidi, R13 küçük commit'ler, N22 kovalama
    eşiği, N13 saat dilimi etiketi.
