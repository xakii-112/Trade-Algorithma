# Mimari tıraş önerileri — 2026-12-16

Salt-okunur tarama. Kod, `.env`, defter ya da görev **değiştirilmedi**. Bu belge sabah yapılan tıraşın
(MainHub, Docker, Bülten, eski `tur13/18/20` betikleri, `ib_smoke.py`, 460 MB araştırma CSV'si — bkz. `git status`)
**üstüne** kalanları listeler. Tarama sırasında başka bir oturum aynı klasörde silme yapıyordu; burada
yalnız tarama bittiğinde hâlâ duranlar var.

Yöntem: AST ile 619 modüllük import grafiği. Kökler: canlı giriş noktaları (`nihai.execution.main`,
`nihai.data.hub_server`) ve `.ps1` betiklerinin `-m` ile koşturduğu modüller. Ek olarak dosya boyutu ve
mtime taraması, `config.py`/`.env` anahtar sayımı ve zamanlanmış görev durumu.

## Uygulananlar (2026-12-16 akşam)

**Ölü veri → `C:\Users\<kullanici>\NihaiArsiv\olu_veri_2026-12-16\` (OneDrive dışı, geri alınabilir).**
- `alpaca_hist_duzeltmesiz/`: 2.483 soneksiz önbellek, 2,02 GB.
  - Varsayılan `all` düzeltmesiyle hiçbir yol bunları okumuyor.
  - `calibrate_forecast`'ın `raw` dalı `use_cache=False` + `_iex` ile çalışıyor, bu dosyalara dokunmuyor.
- `data_kok/`: koddan adı geçmeyen 26 eski karne/sweep/verdict JSON'u ve eski deep_mlp modeli; ayrıca
  `extra_universe_ranked.csv` ve `alpaca_coverage_probe.csv` (yalnız silinen betikler okuyordu).

**Ölü kod → Çöp Kutusu.** Testsiz, koddan atıf almayan ve git'te temiz duran 17 research betiği silindi:
`be_test`, `stats`, `pead_test`, `trail_test`, `wf_pullback`, `optimize_pullback`, `check_options_yf`,
`_prefetch_extra`, `_prefetch_slice`, `_build_extra_dataset`, `_build_pit_slice`, `_build_extra_slice`,
`alpaca_coverage_probe`, `build_extra_universe`, `regime_pretest`, `gap_stop_diagnose`, `comprehensive_benchmark`.
Hepsi son commit'te (`9646b75`) duruyor.

**Etkinleştirilenler.**
- `ACTIVE_STRATEGY` kod varsayılanı `event_breakout` → `quant_trend` (`config.py`). Testlerin pini
  (`conftest.py`) değişmedi.
- Kripto ve σ_ML21 ileri defterleri gece görevine bağlandı: `forward-harness.ps1`, `--en-az-gun 6`.
  - Kripto defteri 10 günlük açığı kapattı; kilit doğrulandı.
  - Test: `tests/test_ileri_defter_haftalik.py`.

**Tarama sonrası düzeltmeler (ölü sanılıp kalanlar).**
- `data_capabilities`, `research/duo.py`, `run-hub.ps1`, `stop-hub.ps1`, `nihai/execution/gate.py`:
  bunlara başka yerlerden atıf var. `gate.py` README'de Madde 52'nin CLI aracı.
- `neural_moe_xl_*.pt` canlı gölge modeli olduğu için yerinde bırakıldı.
- **ShadowRunner arızalı değil.** Elle tetiklenen koşu 44 saniyede `0x0` ile bitti.
  - `0xC000013A` özet yazmadan kesilen koşulardan geliyor (makine bekleme/uykudayken).
  - `n_neural=0` tasarım uyuşmazlığından: günlük bar özellikleri 1 dakikalık modele veriliyor; Tur-92 OOD
    kapısı (|z|>6) her seferinde reddediyor. 1 dakikalık nöral gölgeyi zaten ana süreç koşuyor.

## Bir bakışta

| Alan | Bugün | Tıraşla kazanç |
|---|---|---|
| `data/` | 4,1 GB / 5.708 dosya (OneDrive'da) | ~3,1 GB (ölü önbellek + emekli model) |
| `.venv` | 3,65 GB / 35.672 dosya, **OneDrive içinde** | OneDrive dışına taşınırsa senkron yükü biter |
| Üretim kodu `nihai/` | 143 modül / 82.510 satır; `nihai/ai` tek başına 34.054 (%41) | ~10–15 bin satır research'e / arşive |
| `research/` | 122 modül / 38.873 satır; 63'ünü hiçbir modül import etmiyor (14.784 satır) | ~23 eski betik silinir/arşivlenir |
| `tests/` | 349 dosya / 87.373 satır (**üretim kodundan fazla**); 195'i tur adlı | modül bazlı birleştirme |
| Ayar yüzeyi | kodun okuduğu 268 env anahtarı; `.env`'de 48 | ölü dallarla birlikte ~100 anahtar |
| Pano | `web_dashboard.html` 678 KB / 10.322 satır + `pano_en.json` 355 KB; 128 HTTP uç | izlenmeyen paneller |

## T1 — Ölü veri (en ucuz, en büyük kazanç)

1. **`data/alpaca_hist` eski adlı önbellekler — 2.483 dosya, ~2,0 GB.**
   - `alpaca_history._cache_path` varsayılan `ALPACA_HIST_ADJUSTMENT=all` ile `{SYM}_{tf}_all.csv` okur.
     Soneksiz `{SYM}_1h.csv`/`_1d.csv`/`_1m.csv` dosyalarını yalnız `raw` seçilirse okur.
   - 1.946 dosyanın `_all` karşılığı yok (1,94 GB; çoğu 1h, son yazım 2026-08-01). 537'sinin var (78 MB, kopya).
   - Öneri: `NihaiArsiv`'e taşı. Canlı ve gece yolu etkilenmez.
2. **`neural_moe_xl_live1m_2026-09-23.pt` — 1,13 GB** (+ iki `neural_deep_mlp_*.pt`, 1,5 MB).
   - Gölge koşucunun nöral sayacı 2026-09-23'ten beri 0. Gövde kapalı (Tur-107/114), 10 yıllık backtest'te beceri yok.
   - Dikkat: `shadow_runner` en yeni `neural_*` manifestini yükler. Model kaldırılırsa deep_mlp'ye düşer;
     bu yüzden T3-2 kararıyla birlikte yapılmalı.
3. **Kök `data/` içinde 60 günden uzun süredir dokunulmamış 55 dosya.** Bunlar karne JSON'ları
   (`coklu_piyasa`, `quant_*`, `noral_282m`), eski `meta_dataset_live_1m_*`, sweep ve öğrenme eğrisi JSON'ları
   ve `extra_universe_ranked.csv`. → `data/arsiv/` ya da NihaiArsiv.
4. **Diğer küçük kalemler.**
   - `data/duo/` 2026-06-08'den beri boş duruyor (bkz. T5).
   - `data/sentiment_history/` boş. `llm_event_cache` son yazım 2026-09-21.
   - `dolt_cache` aynı tabloyu iki biçimde tutuyor: CSV 230 MB + parquet 30 MB. Parquet hız için bilinçli bir
     yan dosya; CSV yalnız yeniden üretim kaynağı, OneDrive dışına alınabilir.

## T2 — Üretimden erişilmeyen kod

| Modül | Satır | Kim kullanıyor | Öneri |
|---|---|---|---|
| `nihai/execution/gate.py` | 202 | yalnız 7 test dosyası | sil + testleri ayıkla |
| `nihai/data/data_capabilities.py` | — | yalnız 1 test | sil |
| `nihai/data/sharadar.py` | 186 | yalnız `research.smallcap_momentum`; anahtar `.env`'de yok | research'e taşı |
| `nihai/data/tv_provider.py` | — | `data_provider` seçeneği; canlı `DATA_PROVIDER=hub` | kullanılmıyorsa sil |
| `research/` bağımsız betikler | 14.784 | hiçbir modül import etmiyor, gece zincirinde de yok | aşağıya bak |

`research/` için iki grup var:

- **Testsiz ve 2026-06/07 tarihli 23 betik (~2.500 satır).** `be_test`, `bench`, `modes_compare`,
  `optimize_pullback`, `wf_pullback`, `trail_test`, `vix_test`, `pead_test`, `stats`, `build_sector_map`,
  `insider_test`, `sentiment_test`, `ext_indicator_eval`, `calibration_fade_test`, `check_options_yf`,
  `_prefetch_extra`, `_prefetch_slice`, `_build_extra_dataset`, `_build_pit_slice`, `_build_extra_slice`,
  `llm_event_test`, `alpaca_coverage_probe`, `build_extra_universe`. Kapanmış deneyler; doğrudan silinebilir
  (git geçmişinde kalır).
- **Testli 31 betik.** Bunlar `edge_lab.build_*`, `tur11x–tur18x`, `noral_282m_backtest` ve benzerleri.
  Aile kapandıysa betik ve testi birlikte `research/arsiv/`'e taşınır. Bu testler ~2 bin satır ve pytest
  süresine katkı yapıyor.
  - İstisna: `ileri_sigma_ml21` ön-kayıtlı ileri sınamadır, **kalmalı**. Gece görevine bağlanması gerekiyor
    (risk belgesi N-maddesi).

## T3 — Canlıda kapalı ya da etkisiz dallar

1. **Strateji kataloğu.**
   - `strategy.detect` 16 kip taşıyor: `event_breakout`, `mean_reversion`, `rsi_divergence`, `macd`, `donchian`,
     `squeeze`, `trend_pullback`, `vol_breakout`, `pead`, `insider`, `sentiment`, `llm_event`, `ensemble`,
     `confluence`, `quant_trend` ve diğerleri. Canlıda yalnız `quant_trend` koşuyor.
   - Ek risk: `config.py:181` varsayılanı hâlâ **`event_breakout`**. `.env` satırı kaybolursa sistem, hesabı
     eriten stratejiye döner.
   - Öneri: varsayılanı `quant_trend` yap. Kalan kipleri `research/`'e taşı; backtest karşılaştırması için
     gerekiyorsa tek bir `legacy` modülünde topla.
2. **Gölge katmanı canlıda iş görmüyor.**
   - Altı gölge kasanın altısı da zararda (12.934 işlem).
   - ShadowRunner saatlik ve her koşu `0xC000013A` ile bitiyor; 339 koşuda 0 LONG / 0 SHORT.
   - `AI_LIVE_MODE=advise` köprüsü quant_trend için `KAPSAM_DISI_QUANT` döndürüyor; günde ~1.500 boş satır yazıyor.
   - `META_GATE=shadow` da açık.
   - Öneri: ShadowRunner görevini ve `tur17-shadow-gorev.ps1`'i kaldır. Gölge kasaları tek kontrol kasasına indir
     ya da kapat. Köprüyü `off`'a al (operatör kararı; ANAYASA'ya aykırı değil, yalnız etkisiz yükü kaldırır).
3. **Duygu (sentiment) hattı ölü.**
   - `SENTIMENT_COLLECT` varsayılanı false, Reddit anahtarları yok, `sentiment_history` boş.
   - `nihai/data/sentiment.py` + `praw` + `vaderSentiment` kaldırılabilir; iki bağımlılık eksilir.
4. **Varsayılanı kapalı çıkış/boyut düğmeleri.** `BREAKEVEN`, `TRAIL*`, `MFE_GIVEBACK*`, `PROB_SIZING*`,
   `SCREEN_HYBRID`, `SETUP_EXT_*` ve `ENSEMBLE_MODE`/`CONFLUENCE_*` eski stratejilerin ayarları. Strateji
   kataloğuyla birlikte gider.
5. **Opsiyon kolu.**
   - `OPTION_MODE=stock`; `data/option_archive` hiç oluşmamış, arşivleyen görev yok.
   - Opsiyon kodu `options_math` (1.402), `option_flow`, `option_archive`, `iv_history`, `dolt_options` ve
     `main.py`'deki `both/option` dalları. Bir kısmı pano panellerini besliyor.
   - Karar sorusu: sistem hisse-yalnız mı kalacak? Öyleyse opsiyon yürütme dalları silinir, analiz araçları
     panoda kalır.
6. **Ayar yüzeyi.** Kod 268 env anahtarı okuyor; 220'si `.env`'de yok ve varsayılanla çalışıyor. Yukarıdaki
   dallar giderse ~100 anahtar düşer ve `config.py` (1.029 satır) küçülür.

## T4 — Ağır AI / model katmanı

- **`nihai/ai` 41 modül / 34.054 satır**, üretim kodunun %41'i. ANAYASA gereği karar yoluna bağlı değil.
  ~14.000 satırlık modüle yalnız pano, araştırma ya da başka AI modülleri ulaşıyor: `portfolio` 2.032,
  `knowledge` 1.918, `microstructure` 1.095, `econophysics` 780, `ml_hygiene` 720, `explain` 655,
  `regime_hmm` 584, `statarb` 555, `lab` 541, `models` 524, `risk_geritest` 522, `agent` 501, `brain` 468,
  `online` 457, `text_intel` 441, `econometrics` 384, `drift_monitor` 375, `consolidate` 339,
  `episode_resolver` 310, `tda` 289.
  - Öneri: panoda gerçekten bakılan panelleri seç. Gerisini `research/` altına ya da ayrı bir `nihai_lab`
    paketine taşı. Canlı süreç bu modülleri yüklemezse bellek ve açılış süresi de düşer (risk belgesi N16/N17).
- **`neural.py` 4.338 satır, 10 kapasite basamağı.** Basamaklar `deep_mlp`'den `quant_transformer_peta`ya
  (104,6 milyar parametre) uzanıyor. Canlıda tek basamak kullanılıyor (moe_xl gölgesi) ve o da sonuç üretmiyor.
  `ultra/mega/giga/tera/peta` ile hibrit/faktörlü optimizatörler (`NeuralCapacity` 1.070 satır) Colab
  araştırmasına ait. → `research/neural_buyuk.py`'ye taşı; üretimde en fazla bir basamak kalsın.
- **Üretim paketinde araştırma CLI'ları var.** `nihai.ai.lab` (in-process `exec` sandbox'ı; yalnız
  `research` kullanıyor) ve `shadow_runner` (T3-2) bunlara örnek.

## T5 — Betikler ve görevler

| Betik / görev | Sorun | Öneri |
|---|---|---|
| `run-hub.ps1`, `start-hub.ps1`, `stop-hub.ps1` | hub'ı başlatmanın 4 yolu var (bu üçü + `proje-ac.ps1`/`hub-watchdog`). `run-hub` artık olmayan "HighWR70 kopyası"na atıf yapıyor | `proje-ac`/`proje-kapat` + watchdog kalsın; üçü silinsin |
| `run.ps1` | `proje-ac` ile çakışıyor (ana süreci kilitsiz/elle başlatma yolu) | ya `proje-ac` içine al ya da "yalnız geliştirme" diye etiketle |
| `run-duo.ps1` + `research.duo` + `data/duo/` | A/B koşucusu; veri 2026-06-08'den beri boş | sil |
| `tur17-shadow-gorev.ps1` | ShadowRunner'ı kaydediyor (admin ister); görev sonuç üretmiyor | T3-2 ile birlikte sil |
| `register-veri-deposu.ps1` | kaydettiği görev Görev Zamanlayıcı'da yok; `research.veri_deposu` 1.176 satır | ya kaydedilsin ya da betik arşive |
| `register-watchdog-system.ps1` | görev adı "-SYSTEM" ama kullanıcı olarak koşuyor | ad düzeltmesi (iki görev) |
| `pusula-forward` görevi | başka projeye ait; her gece `0xFFFD0000` | operatör silsin ya da yolu düzeltsin |

## T6 — Testler, belgeler, ortam

- **Testler modüle göre değil, tura göre düzenli.** 195 `test_turNNN_*` dosyası (56.415 satır), bunların
  14'ü Gemini/denetim dosyası (8.195 satır). Aynı modülün testleri onlarca dosyaya dağılmış ve tam paket
  ~22 dakika sürüyor.
  - Öneri: silinen veya taşınan modüllerin testleri onlarla birlikte gitsin. Kalanlar modül bazlı dosyalarda
    birleşsin. Mutasyon kilitleri korunmalı.
- **`docs/`**: 136 TUR raporu ve 12 `AI_*` plan/rapor var. `IMPROVEMENT_PLAN`, `MEVCUT_MODUL_GELISTIRME_DURUMU`,
  `WEB_ARAYUZ_TAMAMLAMA`, `ENTEGRASYON_RAPORU`, `GELISTIRME_RAPORU_*`, `PANO_KAPSAM_ANALIZI` eskimiş planlar.
  → `docs/arsiv/`. Üst düzeyde MIMARI, RISK, EDGE_FINDINGS, ONKAYIT_* ve son tur raporları kalsın.
- **`.venv` OneDrive içinde** (3,65 GB / 35.672 dosya). Senkron yükü ve kilitlenme riski taşıyor
  (OneDrive yazma kilidi notu). Ortam dışarı taşınırsa görevlerin python yolu da güncellenmeli
  (operatör işi).
- **`requirements.txt`**: `praw`, `vaderSentiment` (T3-3) ve `quantstats` (yalnız tearsheet) aday.
  Sürümler sabit değil (R12).

## Önerilen sıra

1. **T1-1 + T1-3**: veriyi arşive taşı. Kod değişmez, ~2 GB kazanılır.
2. **T3-1 varsayılan düzeltmesi**: `ACTIVE_STRATEGY` varsayılanını `quant_trend` yap. Tek satır, risk azaltır.
3. **T3-2 + T1-2 + T5 gölge betiği**: gölge katmanını kapatma kararı (operatör), ardından model ve görev temizliği.
4. **T2 + T5**: ölü modüller, eski betikler, mükerrer hub betikleri.
5. **T3-1/T3-3/T3-4**: strateji kataloğu, duygu hattı ve ölü düğmeler. Testleriyle birlikte.
6. **T4**: AI ve büyük nöral basamakları üretim paketinden ayır. En büyük iş; pano panel seçimi gerekiyor.
7. **T6**: testleri modül bazlı topla; docs arşivi; `.venv` taşıması.
