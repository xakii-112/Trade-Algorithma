# AGENTS.md — Nihai Algoritma proje asistanı (Codex)

Bu dosya Codex içindir ve `CLAUDE.md`den TÜRETİLİR (Tur-77): başlık dışındaki her satır CLAUDE.md ile
birebir aynıdır. Elle düzenleme; kaynağı (CLAUDE.md) güncelle ve yeniden türet. Gövdede geçen
"Claude" ve "CLAUDE.md" atıfları gerçek dosya/yol adlarıdır, değiştirilmez.

## Sistem nedir

**Sinyal-only / raporlayıcı** hisse & opsiyon sistemi. **Emir GÖNDERMEZ** — tarar, kararı puanlar,
log + bildirim üretir. Mimari kaynağı: `Nihai_Algoritma_Mimarisi_Hisse_Opsiyon_v2_2.pdf` (53 madde,
6 bölüm). README'deki "Madde Eşlemesi" tablosu hangi PDF kuralının hangi modülde olduğunu söyler.

- Python `>=3.11`. Paketler: `nihai/` (üretim; `nihai/notifier`, `nihai/web` dahil), `research/` (deney/ML), `tests/`.
- Canlı iki süreç (`proje-ac.ps1` açar, `proje-kapat.ps1` kapatır): veri hub'ı `nihai.data.hub_server` (8799, Alpaca
  akışı) + kayıtçı/pano `nihai.execution.main --serve-web` (8765; tarama, tahmin servisi, gölge kasalar).
  `run-duo.ps1` = `research.duo` A/B. (Eski `MainHub/` kopyası 2026-12-16'da kaldırıldı.)

## Komutlar

```bash
pytest                              # varsayılan paket (testpaths=tests, -q); `arastirma` işaretlileri HARİÇ
pytest -m "arastirma or not arastirma"   # TAM paket (yalnız araştırma: -m arastirma; ölçüt kök conftest.py'de)
pytest tests/test_strategy.py       # tek dosya
ruff check .                        # lint (E,F,I,B,UP; line-length 110)
ruff check --fix .                  # otomatik düzelt
pytest --cov=nihai --cov=research --cov-report=term   # kapsama görünürlüğü (P2-3; hedef/kapı değil)
python -m nihai.execution.main      # tarayıcıyı çalıştır (PowerShell: run.ps1)
python -m nihai.notifier.daily_summary   # günlük sistem-sağlığı özeti (--send Telegram, --llm akıcılaştır)
python -m tools.pano_i18n [--hepsi]         # pano İngilizce sözlüğünde (pano_en.json) eksik metinler (Tur-108)
python -m nihai.data.market_calendar [--at|--dst-kapsayan] # ABD seansının YEREL karşılığı (görev tetiği; Tur-109: yaz+kış)
python -m nihai.log_retention [--apply]     # logs/ sıkıştırma (×15,1 ölçüldü) + saklama (gece görevi --apply koşar)
#   karar günlükleri (decision_log_*) yalnız sıkıştırılır, ASLA silinmez; silme açık izin: --karar-days N (Tur-188)
python -m nihai.notifier.deadman [--send --ping]   # ÖLÜ ADAM: kanıt akışı durduysa uyar (Tur-59)
#   .\deadman.ps1 [-Send -Ping]              # ^ sarmalayıcı (loglar; Tur-61)
#   .\register-deadman.ps1 [-Minutes 15]     # ^ 15 dk'lık görev (INTERACTIVE, admin gerekmez)
python -m nihai.notifier.yerel_bildirim [--dene]   # Telegram boşken KRİTİK uyarının Windows bildirimi yedeği (Tur-195;
                                            #   YEREL_BILDIRIM=auto|on|off, seviye başına saatte bir, iz logs/yerel_bildirim.log)
python -m nihai.zaman_sozlesmesi            # defter damgalarının saat dilimi sözleşmesi (dosya·alan → ET/YEREL/UTC) + canlı
                                            #   öz-denetim: son damga ↔ son yazım (Tur-198, N13; gece özeti tek satır basar)
python -m nihai.defter_arsivi [--uygula]    # ekleme defterlerinin aylık .gz arşivi — SİLMEZ, taşır (Tur-198, R19/R10): AI JSONL son 2 ay,
                                            #   predictions_log son 3 ay (yalnız ÇÖZÜLMÜŞ satır), live_features_log son 4 ay canlıda;
                                            #   ana süreç açılışta ARKA PLANDA (kilit ≤ ~1 sn), gece görevi `log_retention --apply` ile
                                            #   yalnız proje kapalıyken
python -m tools.test_haritasi nihai/execution/main.py   # modül → onu sınayan test dosyaları (tur numarası bilmeden; Tur-198,
                                            #   K5); tersi: --test tests/test_turNNN_x.py
python -m nihai.data.option_archive --symbols SPY,QQQ  # OPRA zinciri GÜNLÜK arşivi (OI+hacim)
python -m nihai.data.market_structure --warm AAPL,MSFT # float önbelleğini doldur (turnover)
python -m nihai.data.edgar_facts AAPL --refresh  # SEC EDGAR XBRL temelleri (Tur-76, ANAHTARSIZ)
python -m nihai.data.factors --momentum      # Ken French faktör serisi (Tur-76, ANAHTARSIZ)
python -m nihai.data.macro_regime            # 13 makro göstergenin FRED önbelleğini doldur + bas
python -m nihai.data.onbellek_tazele [--en-az-gun 6] [--dolt]  # önbellek-yalnız quant panellerini tazele: CBOE/FRED
                                            #   makro/Ken French/SPY sepeti (Tur-124; gece görevi haftalık koşar)
python -m tools.build_native [--kontrol]    # quant C çekirdeğini derle + C↔Python öz-sınama (Tur-129; derlenmezse
                                            #   Python yedeği aynı sonucu verir; NIHAI_NATIVE=0 kapatır)
python -m nihai.data.gun_ici_rv SPY QQQ     # yerel SIP 1 dk → günlük getiri + gerçekleşen varyans (Tur-192; ağ yok, önbellek
                                            #   ~/nihai_hist/_rv_gunluk); risk paneli geri testi "Gün içi RV" kutusu bunu okur
python -m nihai.web.api_3b --liste          # 3B Modeller (Tur-189/190/194/197): 26 quant/hesaplama modelinin 3B sahnesi; tek model:
                                            #   --model X --bicim html|obj|ply|glb|stl|csv|json --cikti F [--param ad=deger]
                                            #   tarama: --param tarama=sigma --param degerler=0.1,0.3 · fark: --param fark=1,0
                                            #   (pano "3B Modeller" sekmesi, uçlar /api/3b/katalog|sahne|disa_aktar)
                                            #   Tur-194: --bicim stl --hal -1 = tüm kareler tek baskı plakasında (zaman kipi)
                                            #   Tur-197: --bicim glb --hal -1 = tüm haller tek dosyada oynatılan glTF animasyonu
python -m nihai.execution.replay --symbols AAPL,MSFT --from 2026-09-11 --to 2026-09-11 --out <boş dizin> [--scan-every 5] [--fetch]
#   ^ Tur-77: canlı scan_symbol hattında İZOLE tarihsel replay (alt süreç + yazma çiti; üretim data/logs'a yazmaz)
python -m nihai.tax_report --lot-method hifo  # Form 8949 dökümü: position|fifo|hifo (Tur-77)
python -m nihai.data.fda_calendar --pdufa --since 2026-06-14 --until 2026-09-13  # İLERİ PDUFA takvimi (SEC 8-K/6-K; Tur-78)
python -m nihai.ai.adaptive_calibration --eval --method venn_abers   # Venn–Abers aralık teşhisi (Tur-77)
python -m research.calibrate_forecast        # "Olasılık (kal.)" eğrisi: CANLI defter, yürüyen + taban-oran kapısı (Tur-83; gece görevi koşar)
#   ^ + ~%80 fiyat ARALIĞI (Tur-84: ölçek ATR14, çapa bar kapanışı; Tur-85: ATR^us, üs yürüyen kapıyla)
#   python -m research.calibrate_forecast --bant-barlardan   # aralık önyüklemesi: atr_pct'siz satırlar IEX'ten
python -m research.uncertainty_slice_probe    # belirsizlik ölçüleri isabeti doğru yönde sıralıyor mu (Tur-77)
python -m nihai.signals.breadth              # piyasa genişliği modülü öz-denetimi
curl localhost:8765/metrics                 # Prometheus metrikleri (uptime/RSS/çağrı-hızı/döngü)
```

ML / araştırma — repo kökünden **`-m` ile** çalıştır (paket olarak; `python research/x.py`
`ModuleNotFoundError: nihai` verir çünkü kök sys.path'te değil):

```bash
python -m research.build_meta_dataset                   # backtest'ten meta-labeling eğitim CSV'si
python -m research.train_meta --model all --split both  # logistic+gbm+xgb, time+symbol OOS (tek bölme)
python -m research.purged_cv --model both --folds 5     # purged+embargolu K-fold OOS (sağlam) + özellik önemi
python -m research.purged_cv --model logistic --cpcv 6,2  # kombinatoryal purged CV: 15 bölme, 5 OOS patikası (Tur-123;
                                                        #   --cpcv verilmezse klasik K-fold, bit-denk)
python -m research.run_pit_validation                   # point-in-time (survivorship-temiz) doğrulama
python -m research.forward_harness                      # ileri/forward değerlendirme
python -m research.build_live_dataset                   # CANLI loglardan eğitim CSV'si (survivorship-temiz)
python -m research.live_retrain                         # TEK KOMUT: canlı veri → guardrail →
                                                        #   time+symbol kapı + purged CV → verdikt
python -m research.live_retrain --promote               # yalnız DAYANIKLI verdiktte modeli kaydet
python -m research.auto_retrain                         # günlük ADAY eğitimi (gece görevi koşar; Tur-88):
                                                        #   data/retraining/<run_id>/, canlı modele TERFİ ETMEZ
python -m research.backfill_iv_history --from-existing  # IV Rank geçmişini DoltHub'dan doldur
python -m research.edge_lab                           # kenar-keşif DEFTERİ: koşulan aday
                                                        #   aileleri + sıradaki DSR n_trials
python -m research.feed_ab_test --symbols AAPL,SPY      # IEX-SIP bar A/B (Tur-59; ağ ister)
python -m research.piyasalar --indir                   # 14 piyasa grubu önbelleği + kalite (Tur-96)
python -m research.coklu_piyasa --asama 1 --isci 8     # AI'lar ↔ algoritmalar çoklu piyasa koşusu;
                                                        #   sonra --asama vol|2|3|rapor|ozet (Tur-96)
python -m research.quant_kayma --asama motor --isci 8  # quant_trend ↔ TA aynı motorda, 14 piyasa + canlı 30 sembol,
                                                        #   ÖD 2009-17 + 1 bar gecikme; sonra --asama sigma|rapor|ozet (Tur-97)
python -m research.quant_ml                            # ML ↔ quant çekirdek: trend zamanlaması + oynaklık, 2 pencere (Tur-97)
python -m research.quant_ml_motor --asama model       # ML onarımı (Tur-98): σ_ML21 + meta kapı yürüyen modeller; sonra
                                                        #   --asama motor|rapor (motor kolları + ön-kayıtlı kapı, karne)
python -m research.quant_karar --asama mde           # ML karar mekanizması (Tur-99): birleşik kapının MDE'si; sonra
                                                        #   --asama motor|rapor (VY boyut laboratuvarı + birleşik z, karne)
python -m research.ileri_sigma_ml21 guncelle       # σ_ML21 ↔ EWMA ön-kayıtlı İLERİ sınama (kilit 2026-09-27; gece görevi haftalık
                                                        #   `--en-az-gun 6`, kripto yarışıyla birlikte (2026-12-16),
                                                        #   ~150 sembol indirir); ön-kayıt docs/ONKAYIT_SIGMA_ML21_2026-09-26.md DÜZENLENMEZ
python -m research.quant_ml_derin --asama model      # ML derinleştirme (Tur-100): kayıp/doğrulama/yeni bilgi/adaptasyon;
                                                        #   sonra --asama motor|teshis|rapor (karne data/quant_ml_derin_karnesi.json)
python -m research.quant_cekirdek --asama motor --isci 8  # quant çekirdeği (Tur-101): çıkış/skor boyutu/FX, sembol başı 3 pencere;
                                                        #   sonra --asama portfoy|parite|rapor (tek portföy, canlı tavanlar, Z doğrulaması)
python -m research.tur121_quant_portfoy --asama indir   # quant hedef-ağırlık kurucusu (Tur-121): ETF kolu önbelleği; sonra --asama
                                                        #   parite|kurucu|rapor|teshis (karne data/tur121_quant_portfoy_karnesi.json)
python -m nihai.signals.quant_portfoy --evren odak --skor ewmac   # bugünkü hedef-ağırlık PLANI (salt-okunur, Tur-121)
python -m research.tur122_quant_aileler --asama kurucu   # 7 quant sinyal ailesi ↔ EWMAC (Tur-122); sonra --asama rapor
python -m research.ileri_quant_portfoy guncelle --en-az-gun 6   # quant İLERİ sınaması (kilit 2026-11-18; gece görevi
                                                        #   haftalık koşar); ön-kayıt docs/ONKAYIT_QUANT_PORTFOY_2026-11-18.md DÜZENLENMEZ
python -m research.tur120_peta --asama sayim         # PETA (104,6 milyar) + tohumlu-2 (Tur-120): sayım; sonra --asama
                                                        #   uretec|ogren|tam|kopya|defter|rapor|kiyas (karne data/tur120_peta_karne.json)
python -m research.tur120_agac_taban                 # P15 taban marjı: ağaç log-odds'u, bloklu 5 katlı OOF (~/nihai_hist/tur120)
python -m research.tur120_agac2 --asama kazanc       # Ağaç-2 öğretmen (Tur-120 P18a): EDGAR bilanço önbelleği; sonra --asama
                                                        #   panel|testler|egit|ablasyon (CPU; çıktı ~/nihai_hist/tur120/agac2/agac2.json)
python -m research.tur120_p18 --asama veri           # P18 damıtma verisi: 26 bilgili öğrenci girdisi + A12 öğretmen (OOF, Platt);
                                                        #   eğitim Colab'da, sonra --asama hukum (kıyas JSON → ~/nihai_hist/tur120/p18.json)
python -m research.tur120_p19 --asama plan --bos-gb 240   # P19: Drive'a kaç dk'da bir kayıt (çöp kutusu dahil kota);
                                                        #   sonra --asama hukum (kıyas JSON → ~/nihai_hist/tur120/p19.json)
python -m research.tur133_backtest --asama veri      # 27B (TD19e2) backtest'i (Tur-133): test döneminin 132.340 kararı; sonra
                                                        #   --asama tahmin (Colab A100, P19 paketi) | d_alt --p-d <D tahmini> | backtest
                                                        #   PETA: --asama peta_c --p-d17 <P17_D17.npy> --p-td17 <P17_TD17.npy> (Tur-133b)
python -m research.tur138_hayatta_kalan --asama indir  # K2 (Tur-138): 2017-12-29 S&P 500 üyeliği + izleme listesi yfinance günlük
                                                        #   (~/nihai_hist/tur138); sonra --asama kos|rapor|teshis (karne
                                                        #   data/tur138_hayatta_kalan_karnesi.json; 41 portföy koşusu ~6 dk/6 işçi)
python -m research.tur139_motor_ayrisma --asama kos --isci 6  # Tur-139: motor kaybı ayrıştırması (Tur-138 sepetleri; M1 çıkışsız ·
                                                        #   M2 sektörsüz · M3 2× risk); sonra --asama rapor (karne data/tur139_*)
python -m research.tur140_isaret_cikisi --asama kos --isci 6  # Tur-140: işaret dönüşü çıkışı M4/M5 (Tur-138 sepetleri); sonra
                                                        #   --asama rapor (karne data/tur140_isaret_cikisi_karnesi.json)
python -m research.tur195_c1_izleyen_stop --isci 6    # C1 (Tur-195): canlı dakikalık ↔ ölçülen günlük izleyen stop, SIP 1 dk
                                                        #   2016→, 640 sembol (~35 sn); karne data/tur195_c1_karnesi.json
python -m research.tur195_c23_risk_tabani --asama kos --isci 6  # C2/C3 (Tur-195): düşüş kısıcısı + piyasa değeri tabanı, Tur-138
                                                        #   sepetleri (205 koşu ~20 dk); sonra --asama rapor (data/tur195_c23_karnesi.json)
python -m research.tur198_n22_kovalama --isci 6       # N22 (Tur-198): quant girişinde kovalama sınırı, SIP 1 dk 2016→, 640 sembol
                                                        #   (~40 sn); karne data/tur198_n22_karnesi.json (AYIRT_EDİLEMEDİ)
python -m research.noral_282m_backtest --asama indir   # canlı gölge 282M sinir ağının 10 yıllık backtest'i + kıyası (Tur-107):
                                                        #   SIP 1m, 30 sembol (~1 sa); sonra --asama veri|tahmin|mc|kiyas|rapor
                                                        #   (mc = canlı köprünün kendi çağrısı, ~5 satır/sn; karne data/noral_282m_karne.json)

```

## Dış veri kaynakları (2026-08-13 eklendi)

Yeni bağımlılık yok, anahtar gerekmez, ikisi de ÜCRETSİZ. Rapor: `docs/VERI_KAYNAKLARI_2026-08-13.md`.

- **`nihai/data/dolt_options.py`** — DoltHub `post-no-preference/options`
  (2019-02-09→bugün, 2321 sembol, 1.898.469 satır). `volatility_history` (IV/HV +
  yıl yüksek/düşük) ve `option_chain` (GERÇEK bid/ask + tam greeks). Dolt **sürümlü**
  olduğu için `as_of="HEAD~50"` gerçek point-in-time okuma verir (doğrulandı: AAPL
  HEAD 1254 ↔ HEAD~50 1229 satır) — ACI DERS #1'e karşı yapısal koruma.
  **Üretim yolu toplu CSV'dir** (`bulk_csv`, 217 MB / 67 sn, tek istek); SQL API
  spot sorgu içindir ve hız sınırlıdır (403 görüldü). SORGU BİÇİMİ KURALI modül
  docstring'inde: PK öneki dışı `ORDER BY` 123× yavaşlatır ve çok-sembollü `IN(...)`
  zaman aşımına girer → tek sembol sor, sıralamayı istemcide yap.
- **`nihai/data/cboe_data.py`** — VIX/VIX9D/VIX3M/VIX6M/VVIX/SKEW (VIX 1990→bugün)
  + `term_structure()` rejim özellikleri (contango/backwardation, VIX yüzdelik dilimi
  GENİŞLEYEN pencereyle = look-ahead yok). Endeks düzeyi → survivorship yapısı gereği yok.
  **Canlı sinyale BAĞLANMADI ve bu bir KARARDIR**: `strategy._load_vix()` yfinance'te
  KALDI (Tur-74 ölçümü — aşağıya bak). Vade yapısı Tur-74'te `/api/quant/regime`
  (`vade_yapisi` bloğu) + pano üstünden KARAR-DIŞI rapor olarak bağlandı; uç
  `term_structure(fetch=False)` ile ÖNBELLEK-YALNIZ okur (BULGU-59-8), önbelleği
  doldurmak ayrı adımdır: `python -m nihai.data.cboe_data`. `far_slope` (VIX6M/VIX)
  Tur-74'te eklendi ve **ffill EDİLMEZ** (VIX6M düzensiz yayımlanır; ölçüldü 2026-09-06:
  VIX 09-04'e, VIX6M 08-12'ye kadar → uç `far_slope_tarih`i AYRICA taşır).
  **KAPI ÖLÇÜLDÜ ve KURULMADI (§32):** dış listenin *"backwardation swing alımlarını
  kilitlesin"* önerisi `vixts_v1` ailesiyle kanıt kapısına sokuldu (43.066 satır / 595
  sembol / 1277 gün; taban kural 20-bar kırılma, ufuk 5) → **purged_cv 0,505 · gate_time
  t=−1,39 · DSR 0,0005 · exec_lag t=−0,77 = KENAR YOK**. `signals`/`risk`/`execution`
  altında `cboe_data` importu testle YASAK.
  **A/B ÖLÇÜLDÜ (Tur-31):** 2.514 ortak günde korelasyon **0,99997**, \|fark\|<0,01 olan
  gün **%99,88**, rejim eşiklerinde (15/20/25/30) ayrışan karar **0/1/0/0**; 0,01'den
  fazla ayrışan yalnız 3 gün var (en büyüğü 2026-02-06: 20,37 ↔ 17,76). Yani göç ölçülmüş
  sonuçları geçersiz KILMAZ ve CBOE 1990'a kadar gider (yfinance yolu yalnız 2016'ya) =
  **26 yıl ek geçmiş**. Göç yine de ayrı ve bilinçli bir adımdır; bu tur YAPMADI.

**`option_chain` TOPLU CSV DİSKTE (Tur-54) — ve OneDrive DIŞINDA.** `volatility_history`
(230 MB) `data/dolt_cache/` altındadır; `option_chain` **~10 GB**tır ve oraya konulamaz:
`data/` OneDrive ile senkronlanır ve 10 GB'lık bir ARAŞTIRMA ÖNBELLEĞİ senkronlanacak bir
şey değildir (kotayı ve yükleme bandını yer). Modülün zaten `DOLT_CACHE_DIR` env değişkeni
vardır:

```bash
DOLT_CACHE_DIR='C:\Users\<kullanici>\dolt_cache' python -c "from nihai.data import dolt_options as D; D.bulk_csv('option_chain')"
```

Ölçüldü: ~3,2 MB/sn, tek istek, hız sınırı tetiklenmiyor. Dosya **birincil anahtar
sırasındadır** (2.000.000 satırda 57.178 bitişik grup, sonradan tekrar eden anahtar **0**,
tarih monoton artan) → akış hâlinde okuyan bir tüketici, parça sınırındaki son grubu bir
sonraki parçaya DEVREDEREK tam ölçüm yapabilir (`build_optskew_dataset.yuzey_serisi`).
Şema: `date · act_symbol · expiration · strike · call_put · bid · ask · vol(IV) · delta ·
gamma · theta · vega · rho`. **AÇIK POZİSYON (OI) ve HACİM KOLONU YOKTUR** → put/call
ORANI bu kaynaktan hesaplanamaz; yüzeyden çıkan yön sinyalleri (parite sapması, smirk)
hesaplanabilir.

**Madde 16 (IV Rank) ARTIK ÇALIŞIYOR.** `iv_history.py` günde 1 satır biriktirip
~252 günde rank kurmaya çalışıyordu (pratikte hep `NO_HISTORY`/50.0). Backfill ile
510/536 sembol ~1200 satıra çıktı, `get_iv_rank` `güven=OK` dönüyor. Mevcut kodun
tek satırı değişmedi — okuyucu yeniden yazılmadı, okuduğu dosya beslendi.

**~~Eşikler SINANDI (2026-08-13) ve bant TERS çıktı~~ — TUR-51'DE ÇÜRÜTÜLDÜ.**
`strategy.signal_quality_score` `30 <= iv_rank <= 50` bandına +0.5 verir ("uzun opsiyon
için ideal"). 2026-08-13'te vekil ölçüt `hv_ileri = hv_current.shift(-21)` ile ölçülmüş ve
"bant HER W'de tabandan KÖTÜ (t=−7,35), ilişki MONOTON" sonucu yazılmıştı. **Tur-51 o
sonucun VEKİLİN ARTEFAKTI olduğunu ölçtü** (§28): `hv_current` geriye-bakan 30 günlük
RV'dir (kor. 0,99504 / 603 sembol) ve dolt serisi DÜZENSİZ olduğu için `shift(-30)`
hedeflenen 42-44 takvim günü yerine ortanca **70** gün (std 34,0) ileri gidiyordu — sabit
ufuklu bir ölçüm DEĞİLDİ. AYNI satırlarda tek değişken etiketken: vekil t=−2,29 (monoton)
↔ fiyattan temiz ileri RV t=**+0,61** (monotonluk YOK); iki etiketin korelasyonu 0,7177.
Düzenli ızgarada nihai ölçüm **t=−0,17 = AYIRT EDİLEMEDİ** (n=20.910, 581 PIT sembol).
**Doğru okuma: bant hiçbir yönde bilgi taşımıyor — ne doğrudur ne terstir.** Bonusu
ÇEVİRMEK için kanıt YOKTUR (çevirme önerisi geri çekildi). **KARAR (Tur-51): varsayılan
`IV_REGIME_BONUS=off`** — kanıtsız bileşen skordan çıkarıldı (Tur-31'in "ölçüm yokluğu
ödüllendirilmez" disiplininin devamı). Bu bir kenar iddiası DEĞİL, iddiasızlıktır; ölçülen
şey hâlâ IV−RV farkıdır, **P&L değildir** (ACI DERS #3). `band` eski davranışa döndürür ve
üç kip de testte kilitlidir. Ayrıntı: `docs/EDGE_FINDINGS.md` §28 ·
`docs/TUR51_RAPORU_2026-08-27.md`.

**ÖLÇÜM YOKLUĞU ARTIK ÖDÜLLENDİRİLMİYOR (Tur-31).** Aynı ölçümün tartışmasız kusuru
kapatıldı: `get_iv_rank` üç ölçümsüz dalda da (`NO_HISTORY`/`LOW_CONFIDENCE_n`/`NO_RANGE`)
50.0 **uydurur** ve 50.0 bonus bandının TAM İÇİNDEDİR → IV geçmişi olmayan her sinyal
+0.5'i koşulsuz alıyordu (backfill öncesi bileşen sıfır bilgi taşıdı). `IVRankResult`
artık `measured: bool` taşır (varsayılan False = güvenli yön) ve `execution/main.py`
ölçümsüzü skorlamaya `None` olarak geçer. Bant tartışması bundan BAĞIMSIZDIR.

## ML hattı (meta-labeling) — mimari

- `nihai/signals/meta_features.py` — `FEATURE_NAMES` (TEK kaynak; 2026-07-03'te 19→25:
  gap_pct/range_pct/close_pos/streak/rsi_slope/hour — canlı özellik logu doğmadan genişletildi),
  `extract_features` (leak-free, yalnız karar barına kadarki veri), `neutral_default`/
  `ensure_feature_columns` (eski-şema CSV'leri nötr-doldurarak okur; NaN asla modele sızmaz),
  `TradeRecorder` (backtest giriş/çıkış → etiketli satır). Eski modeller kayıtlı `features`
  listesiyle çalışmayı sürdürür (train/serve hizası).
- `research/train_meta.py` — `LogisticModel` / `GBMModel` / `XGBModel`; `evaluate()` AUC + **kapı
  simülasyonu** + `_retention_sweep` (precision↔return). `--save` yalnız **dayanıklı kenar** varsa yazar.
- `research/purged_cv.py` — purged + embargolu **K-fold** CV (López de Prado Ch.7): tek 60/40 yerine
  K bağımsız OOS penceresi → şanslı-bölme kırılganlığını eler. Fold-başı kapı simülasyonu + ortalama
  OOS-AUC + permütasyon özellik-önemi (model neye bakıyor / sızıntı teşhisi). `train_meta`'nın model
  sınıflarını yeniden kullanır. PIT S&P500'de doğrulandı: OOS-AUC ~0.50, kapı BASE'i geçmiyor → kenar YOK.
- `nihai/signals/meta_gate.py` — üretimde modeli yükler, düşük-olasılıklı sinyalleri eler.
  `META_GATE` env değişkeni **varsayılan KAPALI** (aşağıdaki nedenle).
- **Gölge mod (2026-07):** `META_GATE=shadow` → kapı p_win'i hesaplar + `meta_shadow_gated`/
  reason yazar ama sinyali ASLA bastırmaz. Neden: canlı gate_sim GATE_HURTS diyor (enforce
  açılmamalı) AMA kanıt döngüsü (pwin logu → gate_sim/pwin_calibration) yaşamalı; kapı
  tamamen kapatılırsa bu döngü ölür. `true`=enforce (eski davranış), `false`=off.
- Modeller: `data/meta_model.json` (lojistik) / `data/meta_model.pkl` (gbm/xgb).
- Dataset'ler: `data/meta_dataset_*.csv` (en büyüğü = PIT S&P500, 11.874 işlem).
- **CANLI kanıt döngüsü (2026-07-02):** `prediction_tracker` artık sinyal adaylarının
  P(win)+tarafını da loglar — kapı-engelli WAIT dahil (`strategy.py` `meta_gated`
  metadata'sı → `live_predict_service._signal_pwin` → `action`/`pwin_side` kolonları).
  Bu olmadan META_GATE açıkken log yalnız eşik-üstünü görüyordu (seçilim yanlılığı;
  11.8k çözülmüş tahminde pwin'li satır 0'dı). `prediction_tracker.gate_sim()` =
  offline kapı simülasyonunun canlı karşılığı (tutulan/elenen/taban; örneklem-kapılı,
  iki tarafta ≥30 aday yoksa INSUFFICIENT). Raporda/`--report`/web accuracy panelinde
  `meta_gate` bölümü. "META_GATE açık kalmalı mı?" sorusunun tek dürüst canlı cevabı.
  2026-07-03: gate_sim'e örneklem-kapılı EŞİK TARAMASI (`sweep`: 0.35–0.60; kapıyı
  geçemeyen eşiğe uplift yazılmaz) + rapora `pwin_calibration` (meta P(win) kovası →
  gerçek taraf-kazanma; model 0.6 diyorsa canlıda ~%60 mı kazanıyor?) eklendi.

- **CANLI eğitim-verisi birikimi (2026-07-02B):** PREDICT_TRACK açıkken aday sinyallerin
  (giriş + kapı-engelli) karar-barı ÖZELLİK vektörü de `data/live_features_log.csv`'ye
  yazılır (`prediction_tracker._write_features`; (symbol,bar_ts) anahtarı). Çözülen
  tahminlerle join → `research/build_live_dataset.py` train_meta-uyumlu, yapısı gereği
  survivorship-temiz + leak-free eğitim CSV'si üretir (etiket = horizon-bazlı taraf-getirisi
  işareti; stop/target-yönetimli PnL DEĞİL — script docstring'ine bak). ACI DERS #5'in
  "canlı paper kanıtı" yolunun eğitim-verisi ayağı: aylar içinde PIT-dertsiz dataset birikir.

## AI katmanı ve tur geçmişi — ÖZET

**Ayrıntı nerede:** güncel mimari fotoğrafı `docs/MIMARI_2026-12-15.md`; Tur-13…Tur-187 bölümlerinin TAMAMI
(eskiden burada duran ~3.700 satır) `docs/arsiv/CLAUDE_TAM_2026-12-16.md`; her turun tam raporu
`docs/TURnnn_RAPORU_*.md`. Bir turu ararken: `grep -n "Tur-NN" docs/arsiv/CLAUDE_TAM_2026-12-16.md`.

Kalıcı sözleşmeler (ayrıntı ve ölçümler arşivde):

- **ANAYASA (Tur-38).** `nihai/ai` VARSAYILAN olarak sinyal/eşik/META_GATE/execution'a bağlanmaz; çıktılar
  rapor/hafıza/gölge kayıttır. Tek istisna `AI_LIVE_MODE` köprüsü (`execution/ai_advisor.py`; `off|advise|enforce`,
  canlı `.env`: `advise`). `enforce` yalnız SUSTURUR ve KÜÇÜLTÜR: yön üretmez/çevirmez, boyut büyütmez, çıkış yoluna
  hiç bağlanmaz; tanınmayan değer `off`a düşer. `fundamentals`/`edgar_facts`/`macro_regime`/`data.factors`/`cboe_data`
  importu `signals`/`risk`/`execution` altında testle YASAK.
- **Gölge kolonlar** (`_neural`, `_obs`, `_ai`, `_dirbar`) satırda taşınır, `record()` sonrası DÜŞÜRÜLÜR; web
  JSON'una/pano tablosuna girmez. Yazılıp okunmayan kolon ya da çağrılmayan modül bu depoda kusurdur (Tur-37/38).
- **Nöral gölge.** `shadow_runner`/`neural_shadow` DATA_DIR'daki en yeni uyumlu `neural_*` manifestini yükler;
  ŞEMA KAPISI zorunlu (`feature_names` canlı `FEATURE_NAMES` ile birebir; sentetik müfredat modeli canlıya alınmaz).
  Kapasite merdiveni `neural.NEURAL_TIERS` (deep_mlp → … → peta); kapasite artışı KENAR iddiası DEĞİLDİR (ACI #5).
  Büyük basamak deneyleri (27B TERA tohumlu, PETA) `research/tur11x_*`/`tur120_*` ve Colab'dadır.
- **Gölge terfi.** `research/shadow_promote.py` kapısı (örneklem · küme-dayanıklı t · Bonferroni · ters kalibrasyon ·
  kayma artefaktı · zaman-bölmeli OOS); terfi defteri `execution/shadow_bridge.RULES` KODDADIR, veri dosyasından okunmaz.
- **Olasılık/kalibrasyon.** Her iyileşme sabit taban-oran tahmincisine karşı eşleştirilmiş Brier t<−1,645 ile
  kanıtlanır (tek kaynak `learning.paired_brier_t`; ACI #9). Öğrenme hafızası (prior'lar) panodan bağımsız, gece
  görevinde `forward_harness --snapshot` ile yazılır (BULGU-87-1, Tur-88'de belgelendi); pano `persist=False` önizler.
- **Canlı karar yolu.** `.env` `ACTIVE_STRATEGY=quant_trend` (Tur-97); `SIGNAL_ON_BAR_CLOSE` varsayılan AÇIK (Tur-83);
  giriş canlı kotasyona çapalanır (`strategy.reanchor_to_live`, Tur-39); zaman-stopu dakika (`TIME_STOP_MINUTES`).
- **Boyut tabanları (Tur-195, N1).** `risk_manager`: pozisyon nominali ≤ özkaynak × `MAX_POSITION_NOTIONAL_PCT` (1,25) ve
  boyut stop mesafesi en az `MIN_STOP_DISTANCE_PCT` (%1) sayılarak (stop yerinde kalır, risk $ etkin mesafeyle). Kilitli
  kripto/σ sınamaları `backtest.onkayit_boyutu()` içinde bu kurallar OLMADAN koşar; quant ön-kaydında (§3) ayrı motor sürümü
  YOKTUR → yeni bir boyut/risk kuralı ancak üç kilit de `[]` kalıyorsa varsayılan açık olur (eşik buna göre seçilir).
- **Temettü ve durum dosyası (Tur-201).** Açık HİSSE pozisyonunda nakit temettü `nihai/risk/temettu.py` ile ex-günün ilk barından
  ÖNCE işlenir (fiyat düzeyleri D kadar aşağı; bölünme `bolunme.py`). `PositionManager.temettuler`i yalnız canlı döngü doldurur:
  temettü dahil günlük bar kullanan backtest/ön-kayıt motorunda doldurulursa ÇİFT sayılır. Pozisyona yeni bir fiyat alanı
  eklenirse iki modülün `_FIYAT_ALANLARI`na da girer. `StateStore` okuma hatasını bozulma SAYMAZ (yükselir, dosyaya dokunmaz);
  bozuk içerik `state.json.bozuk-*` diye saklanır. Kayıtlı fiyatı sonradan çekilen barla kıyaslayan kod bölünme tabanını eşitler
  (`prediction_tracker._bolunme_tabani`). Zaman serisi testinde eksik gün süzülüp komşu yapılmaz.
- **Ölçüm yüzeyleri (Tur-202).** `trades.csv` zaman sıralı DEĞİLDİR (`exit_time` = bar zamanı, `nlv_after` = yazım anı): "günün son
  satırı" ile özkaynak okunmaz, günün getirisi ΣK/Z ÷ gün başı özkaynaktır. Farklı hacimde işlem yapan kollar getiri farkıyla değil
  işlem gören DOLAR başına K/Z ile kıyaslanır (`golge_kasalar` `fark_kontrol_bps`); kaybeden akışta az işlem beceri gibi görünür.
  Sharpe getirileri yalnız karar barlarından gelir. `qm.log_returns` LOG getiridir: basit getiri bekleyene `expm1` ile verilir.
  Bölünme düzeltmeli fiyat ham hisse adediyle çarpılmaz. Eksik kotasyon (NaN bid) 0 değildir.
- **Bar, önbellek, kanıt kapısı, pano isteği (Tur-203).** Kapanmış barın üstüne tampon yazılmaz; başı görülmemiş kova bar sayılmaz ve
  seride boşluk da bırakılmaz. Oluşan bar ya da kısmi okunan seri kalıcı önbelleğe yazılmaz; "tazelendi" dosya yaşıyla kanıtlanır.
  `edge_lab` t'si ve etkin n'i GÜN kümelidir (aynı günün işlemleri bağımsız değil); gecikme testi seyrek olay verisinde
  `<etiket>_lag1`/`<getiri>_lag1` kolonu ister, satır kaydırma gecikme değildir. Kelly/beklenen getiri aritmetik sürüklenme ister
  (log μ + ½σ²). Panoda sembole bağlı her `await apiCall` sonrası `istekNo`/`istekSirasi` denetimi yapılır.
- **Kapanış, seans kümesi, İngilizce pano (Tur-204).** Pozisyonu kapatan HER yol (elle, toplu, telafi) önce vadesi gelen temettü ve
  bölünmeyi işler; düzeltmeli günlük bar ham pozisyonla kıyaslanmaz. Gölge kasa aynı kurala tabidir. Kısa ya da boş yanıt iyi
  önbelleğin üstüne yazılmaz. AI öğrenme/kalibrasyonunda aynı barın kayıtları birlikte güncellenir; 5 seanstan azında anlamlılık
  ilan edilmez. Uçtan dönen yeni bir Türkçe metnin İngilizcesi `pano_en.json`a eklenir (`tests/test_tur204_ingilizce.py`).
- **Damgalar, yutulan hatalar, ekleme defterleri (Tur-198).** Defterler saat dilimi etiketi TAŞIMAZ (ET işlem defterleri ·
  YEREL kayıt anları · UTC `bar_ts` · UTC etiketli AI defterleri): dosyalar arası birleştirme `nihai.zaman_sozlesmesi`
  (`SOZLESME`, `utc`, `sutun_utc`) ile yapılır, yeni defter/alan tabloya da girer. Fail-soft yolda yutulan hata
  `observability.yutulan_hata(yer, e)` ile sayılır (`/metrics` `nihai_yutulan_hata_toplam`); defter yazım hatası `uyar=True`.
  JSONL ekleme defterine yazan kod `dosya_kilidi` altında ekler (`defter_arsivi` aynı kilitle taşır). `predictions_log`a yeni
  sütun FIELDS'in SONUNA eklenir; eski kodla koşan ana süreç onu yeniden başlatılana dek düşürür (N4 `cozum_kaynagi`).
  `predictions_log`/`live_features_log`un TÜM GEÇMİŞİNİ okuyan kod `prediction_tracker._read_log_rows` ya da
  `defter_arsivi.csv_satirlari`/`csv_cerceve` kullanır: doğrudan `pd.read_csv(PRED_LOG)` yalnız canlı pencereyi (3/4 ay) görür.
  Canlı pencere arşivi okumayan kuyruk/pencere okuyucularının ihtiyacından kısa tutulamaz (testte kilitli).
- **`scan_symbol` ve tek süreç (Tur-198, K3/R11).** Canlı karar yoluna yeni mantık `scan_symbol`a satır olarak değil, aynı
  modülde birim-sınanır bir yardımcı olarak eklenir (`_quant_on_muhafiz`, `_boyut_carpani`, `_etki_yeniden_sinama`,
  `_opsiyon_bacagi`, `_ssr_fiyatlari`, `_odunc_bayragi` deseni; 581 → 371 satır). Var olan bir bloğu taşımanın kanıtı
  DETERMİNİSTİK replay'dir: aynı kodla iki koşu bayt-eş, taşımadan sonra da bayt-eş olmalı — `ACTIVE_STRATEGY=quant_trend
  python -m nihai.execution.replay --symbols <önbellekte 1 dk'sı olan 12 sembol> --from 2026-08-10 --to 2026-08-17 --out <boş
  dizin> --scan-every 5` (6 seans, 4 açılış, 1.636 dosya; etki dalı için `IMPACT_COEF=0.5` ile ayrıca). Replay'in koşmadığı
  yollar (TA kipi bu önbellekte sinyal üretmez; opsiyon dalı boş zincirle kapsam dışı) için özgün blok taşımadan ÖNCE
  dondurulup `main`in ad alanında yeni yardımcıyla rastgele senaryolarda karşılaştırılır (yan etki kaydı birebir). Tarama
  turu `OBS.record_loop(..., esik=TARAMA_GECIKME_UYARI_SN)` ile izlenir (`nihai_loop_gecikme_toplam`, `nihai_loop_max_seconds`).
- **Karar günlüğü okuma (Tur-198, N24/N28).** Karar günlükleri DÜZENLENMEZ; eski günler gece görevinde `.txt.gz` olur → okuyan
  kod `signal_engine._karar_logu_ac` ile açar (düz yoksa .gz). Dış ajanın bıraktığı belgeli sahte satır silinmez,
  `SENTETIK_SATIRLAR`a birebir eklenir (huni dışlar ve `sentetik_dislanan` raporlar).
- **Kapsam dışı kipler ve kum havuzu (Tur-198, R6/A2/N7).** quant_trend adayında meta kapı da iç AI köprüsü de kapsam
  dışıdır; `META_GATE`/`AI_LIVE_MODE` açıkken `validate_config` "bu stratejide etkisiz" uyarır (gece özeti pwin satırlarını
  "KAPSAM DIŞI" etiketler). `nihai.ai.lab.run_sandbox` aynı süreçte `exec`tir: web/execution/notifier/data/signals/risk'e
  BAĞLANMAZ (test); bağlanacaksa önce alt süreç + işletim sistemi kısıtlaması.
- **Kaynak metni testleri (Tur-198, K1).** Girintisi dahil çok satırlı Python kaynağı arayan iddia (`"if x:\n    y" in src`)
  yazılmaz — blok taşınınca davranış değişmeden düşer, mantık bozulup girinti aynı kalırsa geçer. Yapı AST ile sınanır
  (`ast.unparse(n.test) == "x"`); `test_tur198` bunu tüm pakette denetler. Kablolama sözleşmesi ("X, Y'yi çağırır") serbesttir.
- **Ön-kayıtlı ileri sınamalar — belgeleri DÜZENLENMEZ:** `docs/ONKAYIT_SIGMA_ML21_2026-09-26.md`,
  `docs/ONKAYIT_KRIPTO_YARIS_2026-09-25.md`, `docs/ONKAYIT_QUANT_PORTFOY_2026-11-18.md`.
- **Pano.** Yeni JS kodu ilgili `[pano modülü …]` bloğuna yazılır; yeni modül açılırsa başlatma bloğundaki
  `beklenen` listesine eklenir (`tests/test_tur77_pano_modul.py`). Pano metni değişince `python -m tools.pano_i18n`.
- **Yerel C çekirdeği (Tur-129/191).** `nihai/native/quant_cekirdek.c` + `ctypes`; her çekirdeğin Python referansı vardır
  (yerel yoksa aynı sonuç). Var olan bir döngünün yerine geçen çekirdek BİT-DENK olmalıdır (aynı işlem sırası,
  `-ffp-contract=off`, aynı UCRT libm, istisna/boş girdi yolları dahil). DLL adı kaynak özetini taşır; `.c` değişince
  `python -m tools.build_native` (derleyici varken bayat kütüphane testte kırmızı), yeni sembol → `ABI` artar; C mutasyonu
  koşarken kütüphane yeniden derlenir. Geri testte ayrı uydurulan kuantiller kesişebilir → `kuantil_yeniden_sirala`.
  Geri testte parametreler pencere varyansına bölünmüş BİRİM ölçektedir: başka pencerede (yedek ya da sıcak başlangıç)
  kullanılmadan önce `risk_geritest.olcek_cevir` ile çevrilir (Tur-192, BULGU-192-1).
  Aynı ölçeğe yeni kuyruk (FHS, EVT) `risk_geritest._Kuyruk` ile eklenir; σ²'si tabanınkiyle aynı olduğundan
  `MCS_MODELLER`'e (QLIKE/MSE) girmez, FZ0/pinball MCS'sine girer (Tur-193).
- **3B Modeller (Tur-189).** Yeni 3B model `nihai/web/api_3b.py`'de `_model(...)` kurucusudur ve YENİ MATEMATİK
  içermez: mevcut bir 2B ucun ya da onun fonksiyonunun ızgara taramasıdır + `test_tur189` deseninde 2B↔3B PARİTE
  testi. Çizici `pano_3b.js` bağımlılıksızdır (CSP'de `unsafe-eval` yok, CDN yok; aynı dosya çevrimdışı HTML'e
  gömülür) ve renk durakları `RENK_DURAKLARI` ile aynı kalır. Arka uçtan gelen ekran metni `pano_en.json`a ELLE girer.
  Tur-194: 2B grafiği başka kartta duran model `kart=` ile köprülenir (VaR geri testi → risk kartı); parametre
  TARAMASI yalnız x/y koordinatı VE eksen etiketleri her değerde aynı kalıyorsa geçerlidir (kayan tarih ızgarası
  kareleri yanlış adlandırırdı); geri test girdisi `api_quant._geritest_girdisi`, aile paneli `_aile_paneli` ORTAKTIR.
  Tur-197: Opsiyon Masası modelleri (`erken_kullanim`, `model_sapmasi`, `strateji_kz`, `zincir_bulutu`) 2B uçların
  parametrelemesini AYNEN kullanır (CRR n/n+1 ortalaması, Heston v₀ = θ = σ², Bachelier σ_N = σ·F); strateji şablonları
  `api_3b.strateji_bacaklari` = panonun `opsSablon` tablosu (node testi; kanat yuvarlaması JS `Math.round`).
- **Opsiyon Masası (Tur-196).** `nihai/ai/opsiyon_degerleme.py` (temettülü BSM + Greek/psi, CRR Avrupa/Amerikan, Bachelier,
  Merton sıçrama fiyatı, antitetik MC, "değer mi?" uzlaşısı, çok bacaklı strateji) + `nihai/web/api_opsiyon.py` (`/api/opsiyon/*`),
  pano modülü `m13-opsiyon-masasi`. KARAR-DIŞI: `select_option_contract` çağrılmaz (IV geçmişine yazar). Hüküm oynaklık
  TAHMİNLERİNE görelidir, kenar iddiası değildir (EDGE §28/§30); her yanıt `kanit` taşır. Parite q'su kısa vadede (<14 gün)
  temettü diye okunmaz (BULGU-196-1). Uzun pano cümlesi `+` ile birleştirilmez: çeviri anahtarı tek metin düğümüdür.
  Zincirin ikinci adil değeri vadenin SVI yüzeyidir: fiyat/tolerans ağırlıklı (`/api/quant/smile`'ın ağırlıksız uyumu fiyat
  için kötü, BULGU-196-8), uydurulan aralık dışına uzatılmaz; "aykırı" eşiği tek makas değil zincirin kendi tipik sapmasının
  2 katıdır (SVI SPY'de bile ~1,5 tolerans sapar, BULGU-196-9).
  Yeni bir `nihai/ai` modülü İKİ dizine kaydedilir: `nihai/ai/__init__._LAZY_SUBMODULES` ve `research/coklu_piyasa.MODUL_SINIFI`
  (`test_tur76_kopruler`/`test_tur96_coklu_piyasa` denetler; BULGU-196-7).
- **Arşivlenen araştırma verisi.** Kapanmış `edge_*`/`meta_dataset_*`/`pead_ml_*` CSV'leri (460 MB) 2026-12-16'da
  OneDrive dışına taşındı: `C:\Users\<kullanici>\NihaiArsiv\arastirma_veri_2026-12-16\` (canlı 1m setleri `data/`da kaldı).
  Bir aileyi yeniden koşmak için dosyayı `data/`ya geri kopyala ya da build betiğiyle yeniden üret.

## ⚠️ ACI DERSLER — bunları tekrar etme (institutional knowledge)

Bu satırlar projenin en pahalı öğrendiği şeyler. Yeni "kenar" iddiası yapmadan önce oku:

1. **Survivorship bias kenarları uydurur.** PEAD: nasdaq100'de PF 1.57 → point-in-time S&P500'de
   PF **1.05** (başabaş); "removed-since" isimlerde PF 0.80 (kayıp). Kenar büyük ölçüde artefakttı.
2. **Meta-labeling PIT'te ölçüldü: kenar YOK.** Survivorship-temiz S&P500@2022 (11.874 işlem),
   OOS-AUC **0.51–0.52** (yazı-tura), hiçbir eşik kâra çevirmedi. nasdaq100'deki PF 1.07–1.38
   survivorship artefaktıydı.
3. **AUC değil, KAPI SİMÜLASYONU karar verir.** Model "düşük olasılıkları ele" filtresi olarak
   görülmemiş işlemlerde expectancy/PF'yi BASE'in üstüne çıkarıyor mu? **Hem time hem symbol**
   bölmesinde çıkmalı = dayanıklı. Tek bölmede çıkması overfit olabilir.
4. **Bu yüzden `META_GATE` varsayılan KAPALI.** OOS-kenarlı baz sinyal yokken kapı sadece gürültü ekler.
5. **Gerçek darboğaz = veri ve OOS-kenarlı baz sinyal yokluğu**, model mimarisi değil. İleriye giden
   yol: Sharadar/CRSP PIT verisi VEYA `prediction_tracker` ile canlı paper-trading kanıtı. Yeni bir
   sınıflandırıcı eklemek bunu çözmez.
6. **PEAD kesit-ML de ölçüldü: kenar YOK (§19).** Akademik desteği olan PEAD sinyaline survivorship-
   temiz PIT S&P500'de (3228 olay) kesit-seçim ML'i (surprise+cap-tier özellikleriyle) uygulandı;
   purged 5-fold CV OOS-AUC 0.50-0.52, removed-since kapısı 0-1/5 fold pozitif = artefakt. Tek-bölme
   PF 4.40 görünüyordu ama survivorship/şans idi. Model `surprise`'a değil `vix/ret`'e bakıyordu.
7. **TÜM metrikler yeşilken bile kenar zamanlama artefaktı olabilir — exec-lag testi ZORUNLU
   (§22 · §23 · §26 — ÜÇ KEZ doğrulandı, artık VARSAYILAN ŞÜPHE).**
   Pairs/kointegrasyon (Kalman) PF 2.08 + maliyet-dayanıklı + survivorship-PARİTELİ (rem-PF≈surv-PF,
   ilk kez!) + PBO 0.004 gösterdi; uygulamaya 1 bar gecikme eklenince PF 1.03 / +1.8 bps'e çöktü.
   Kenarın ~%80-95'i sinyal-sonrası İLK bardaydı = 1-günlük reversal/bid-ask sıçraması, kointegrasyon
   dönüşü değil. Yeni aday sinyalde `--exec-lag 1` duyarlılığı kanıt kapısının parçasıdır
   (`research/pairs_test.py` deseni); DSR/PBO/survivorship bunu YAKALAMIYOR.
   Harness (`build_pead_dataset.py`+`train_pead_ml.py`) survivorship-bölmeli; PIT veri gelince tekrar koş.
   **§26 (2026-08-03, lead-lag):** aynı desen üçüncü kez — kapı simülasyonu iki bölmede de
   PASS ederken 1-bar gecikme işlem sayısını 29→3'e düşürdü. Bu turda ayrıca **YENİ okuma
   kuralı** doğdu: *kapı PASS dese bile `n_kept` okunmalı* — 29/33.212 (%0,087) seçicilik
   PASS'i geçersiz kılar (uç-kuyruk örneklemi, kenar değil).
   **Tur-24 (adayı olmayan turda) bu kuralı MAKİNEYE çevirdi:** `harness` kapı simülasyonu
   artık `max(5, %0,5·n_test)` ORANSAL tabanını ve tutulan↔elenen **Welch t>1,645**
   anlamlılığını da arar — "kapı-E > base-E" tek başına YETMEZ. Geriye dönük koşuldu:
   iki geçmiş adayın da VERDİKTİ değişmedi, yalnız istatistiksel olarak boş iki "PASS"
   kalktı (kanıt kapısı sıkılaştırması yeni sonuç ÜRETEMEZ, yanıltıcıyı eler).
   **§27 (2026-08-10, endeks rebalans — DÖRDÜNCÜ kez):** kapı simülasyonu iki bölmede de
   PASS (t=8,51 ve 11,51; %12,3 ve %8,2 seçicilikle — bu kez örneklem BÜYÜKTÜ) ama 1-bar
   gecikmede kapı fazlalığının yalnız **%27,7'si** hayatta kaldı (+0,2766 → +0,0765).

8. **Sınıf dengesizliği DSR'yi şişirir — sözde-getiri TRİVİYAL kurala göre FAZLALIK olmalı
   (2026-07-25, Tur-17).** `train_neural` DSR'yi ham isabetten (`2·hit−1`) hesaplıyordu. Taban
   oranı %50'den uzak veri setinde "hep çoğunluk sınıfını söyle" kuralı bile pozitif ortalama
   verir: PIT S&P500'de (taban %35,7) **OOS-AUC 0.500 iken DSR 1.0** çıkıyordu — kapı, elemesi
   gereken şeyi onaylıyordu. Düzeltme: `excess_pseudo_returns` (modelin isabeti − çoğunluk
   kuralının isabeti; çoğunluk YALNIZ eğitim fold'undan). Sonra: DSR **0.0**. Ders: bir kanıt
   kapısı raporun geri kalanıyla ÇELİŞİYORSA (AUC~0.50 + DSR~1.0) kapı bozuktur, sonuç değil.
   **AYNI HATA YENİ YERDE (2026-08-10, Tur-25 — BULGU-25):** `edge_lab/harness._stage_dsr`
   Sharpe'ı **sıfıra karşı** ölçer ve `_kept_pnl_from_time_gate` HAM PnL döndürür. Gerçek
   `pnl_col` veren İLK adayda (endeks rebalans) `base_E=+0,2514` (yükselen piyasa) olduğu
   için **DSR=1,0 çıktı — OOS-AUC 0,507 iken**. Ölçüldü: aynı 1,0'ı kapının ELEDİĞİ satırlar
   (SR 0,042) ve RASTGELE alt küme (0,050) de veriyor → kapı beceriyi değil piyasa
   sürüklenmesini ölçüyor. **Kapı o turda BİLEREK düzeltilmedi** (aday FAIL ettikten SONRA
   kapı değiştirmek = sonuca göre kural değiştirmek; Tur-23 kuralı → adayı OLMAYAN bir turda).
   **Tur-31'de (adayı OLMAYAN tur) KAPATILDI.** `_kept_pnl_from_time_gate` artık kapı-sonrası
   **FAZLALIK** serisini döndürür: kıyas tabanı sıfır değil "kapıyı hiç uygulama, her işlemi
   al" triviyal kuralıdır (Tur-17 deseninin aynısı). Taban AYNI TEST diliminden alınır —
   eğitim tabanı ÖNCE denendi ve ÖLÇÜLEREK elendi: rebalans setinde eğitim +0,1751 ↔ test
   +0,2514, aradaki **+0,076/işlem DÖNEM FARKI** tek başına n=27.003'te DSR=1,0 üretiyordu.
   Test tabanı sızıntı DEĞİLDİR (triviyal kural hiçbir şey öğrenmez, geleceği bilmez,
   tahminleri değiştirmez) ve zaten ikili kapının kullandığı `base_E`'nin ta kendisidir.
   **Ayırt-edicilik ÖLÇÜLDÜ** (gerçek rebalans seti, BULGU-25'in kendi teşhis üçlüsüyle):

   | seri | ESKİ (sıfıra karşı) | YENİ (tabana karşı) |
   |---|---|---|
   | kapı | DSR 1,0 PASS | DSR 1,0 PASS (SR_fazlalık +0,0478 — Welch t=8,51 ile tutarlı) |
   | kapının ELEDİĞİ | DSR 1,0 **PASS** | DSR 0,0000 **fail** |
   | RASTGELE alt küme | DSR 1,0 **PASS** | DSR 0,2649 **fail** |

   Geriye dönük koşuldu: rebalans adayının VERDİKTİ DEĞİŞMEDİ (`purged_cv` AUC 0,507 → hâlâ
   FAIL) — kanıt kapısı sıkılaştırması yeni sonuç ÜRETEMEZ, yanıltıcıyı eler. Kapı artık
   sürüklenmeyi değil SEÇİCİLİĞİ ölçüyor; rapor satırı çıkarılan tabanı ve `SR_fazlalık`'ı
   yazar. Ayrıntı: `docs/AI_TUR25_PLAN.md` §3.5.

9. **Kalibrasyon kazancı "bilgi bulundu" demek değildir — SABİT tahminciyle kıyasla
   (2026-08-10, Tur-25).** `calibration_loop` meta `pwin` için OOS'ta Brier 0,2723→0,2490 ve
   **ECE 0,1325→0,0045** ölçtü; Platt katsayısı NEGATİF çıkınca ilk okuma "ham pwin ters
   bilgi taşıyor" oldu. Kontrol koşuldu: **sabit = fit-dilimi taban oranı** (0,4646) Brier
   0,2494 / ECE 0,0090 veriyor — kalibre sürüm sabiti yalnız **0,0004 Brier** geçiyor ve
   kalibre olasılıkların std'si 0,0156 (ham 0,0686). Yani kazancın tamamına yakını **taban
   orana BÜZÜLMEDEN** geliyor, ters çevirmeden değil. Dürüst ifade: pwin ağır fazla-güvenli
   ve kullanılabilir bilgi taşımıyor (ACI DERS #2/#4'ün taze doğrulaması). **Kural: bir
   kalibrasyon iyileşmesi raporlanmadan önce sabit-taban tahmincisiyle kıyaslanmalıdır.**
   **Tur-27'de bu kural MAKİNEYE geçti:** `nihai/ai/adaptive_calibration.py` sabit tabanı
   üçüncü yarışmacı olarak kapının içine koyar (eşleştirilmiş Brier farkı, t<−1,645).
   **Tur-28'de `calibration_loop.refresh` kapısına da kondu** (ortak kaynak:
   `learning.paired_brier_t`) ve gerçek artefakt yeniden verdiktlendi: `pwin` KAYITLI →
   **KAPI_GECILEMEDI** (t=−1,42, eşiği geçemiyor). Elle kontrol artık HİÇBİR yerde gerekmiyor.
   Ders: bir kural iki kapıdan yalnız birine konursa, ikisi aynı veride ÇELİŞİK verdikt verir
   ve eski/yanlış olanı okuyan operatör aynı tuzağa düşer.

Bunların dışındaki ~170 tek satırlık ölçüm/süreç dersi (Tur-26…Tur-187) `docs/arsiv/CLAUDE_TAM_2026-12-16.md`
"ACI DERSLER" ve "Çalışma ilkeleri" bölümlerindedir. Bu numaralı listeye madde eklenirse `episodic.LESSONS`
kataloğu da güncellenmelidir (`tests/test_tur48_ders_katalogu.py` denetler; pano `/api/system/evidence-notes` dersleri buradan okur).

## Çalışma ilkeleri

- **Look-ahead yasak.** Tüm özellikler/sinyaller yalnız karar barına kadarki veriden. `df.iloc[:i+1]`
  dilimi kuraldır; son bar bazen kasıtlı atılır (Madde 3).
- **Dürüst raporla.** Backtest "kâr" gösterdiğinde survivorship/PIT'i sorgula. Olumlu sonucu
  "kenar bulundu" diye sunmadan önce her iki bölme + PIT + (mümkünse) forward kontrolü iste.
- **Mevcut disipline saygı.** Bu kod overfitting'e karşı bilinçli yazılmış; "iyileştirme" diye
  bu korumaları gevşetme.
- Türkçe yorum/çıktı konvansiyonu korunur. `l` = low (OHLC), kasıtlı (ruff E741 ignore).
- **CLI çıktısı UTF-8 olmalı (Tur-24).** Windows'ta çıktı dosyaya/pipe'a yönlendirilince
  stdout cp1254'e düşer; `→ ⚠ Δ 📈` gibi karakterler orada YOK → süreç ÇÖKER (watchdog ve
  zamanlanmış görevler tam da böyle çalıştırır, yani hata yolu üretimdedir). Her yeni
  `__main__` giriş noktası `from nihai.console import ensure_utf8_stdout` + `__main__`
  bloğunun ilk satırında çağrı yapmalı; `tests/test_console_encoding.py` bunu 74 giriş
  noktası için kilitler.
- **Testler üretim dosyalarına dokunamaz (BULGU-8/9, 2026-07-02):** kök `conftest.py`
  `NIHAI_LOG_DIR`/`NIHAI_DATA_DIR` ile logs/ ve data/'yı geçici dizine yönlendirir;
  backtest `PositionManager(record_logs=False)` ile trade_log/trades.csv/decision_log'a
  yazmaz (bu dosyalar YALNIZ canlı). Bu korumaları gevşetme.
- **Ağ guard'ı İKİ taşımayı birden kapatır (BULGU-19 + BULGU-26, Tur-26).** Socket yaması
  yalnız `socket` kullanan istemcileri (requests/urllib3/httpx) yakalar. **yfinance 1.x
  taşımasını curl_cffi'ye taşıdı** → libcurl'ü cffi ile çağırır, `socket.socket.connect`
  hiç çalışmaz. Ölçüldü: guard etkinken `curl_cffi.requests.get(yahoo)` **429 döndü**
  (istek gerçekten gitti, defterde iz yok). Artık `curl_cffi.requests.Session.request`
  (+`AsyncSession`) da yamalı. Yeni bir HTTP istemcisi eklenirse guard'a da eklenmeli —
  `tests/test_net_guard.py` iki taşımayı da kilitler. Ayrıca `strategy._load_vix()`
  (10 yıllık canlı `yf.download("^VIX")`, modül-global → sıra-bağımlı) autouse fixture
  ile testlerde etkisizdir.
- **Opsiyonel bağımlılık TÜM kapıyı düşürmemeli (Tur-26).** `research/pairs_test.py`
  statsmodels'i katı import ediyordu ve `tests/test_pairs_math.py` onu import ettiği için
  statsmodels'siz ortamda pytest TOPLAMA fazında duruyor, **2178 testin tamamı**
  koşmuyordu. Opsiyonel bağımlılıkta desen: modül-düzeyi `try/except ImportError` +
  yönergeli yer tutucu (ya da testte `pytest.importorskip`).
- **Dejenere girdi SESSİZ yanlı çıktı üretebilir (Tur-28).** Tamamen DÜZ bir pencere (halt /
  illikit isim / seans-dışı bar) iki ayrı hatayı birden tetikliyordu: `rsi()` 0/0 belirsizliğinde
  100 ("azami aşırı-alım") döndürüyordu — doğrusu nötr 50 — ve `_bias_and_confidence`'ın `>`
  karşılaştırmaları eşitliği −1.0 (tam SHORT) sayıyordu. Sonuç: SIFIR bilgili girdiye
  **conf 0,60 ile SHORT**. İki hata birbirini kısmen maskeliyordu (sahte +1.0 RSI bileşeni
  |bias|'ı küçültüyordu), bu yüzden yalnız biri düzeltilince tablo KÖTÜLEŞMİŞ görünür.
  Şimdi: eşitlik → 0.0 (bilgi yok) → mevcut nötr dalı → `_bias_and_confidence(düz seri)`
  conf **0,00**. (Ölçüm o gün `_forecast` sarmalayıcısıyla alınmıştı; o sarmalayıcı
  Tur-43'te ÖLÜ KOD olarak silindi — dersin öznesi zaten `_bias_and_confidence`'tır ve
  pano onu doğrudan çağırır, yani iddia hâlâ koddan doğrulanabilir.)
  İkisi de ölçülen veride BİT-DENK (rsi14==100: canlı 6374 satırda 0 kez; eşitlik dışı 20.000
  rastgele girdide 0 fark). Ders: bir göstergeyi/skoru dejenere girdilerle (düz, tek-bar, NaN,
  sıfır) SINA — birim testler bunu yakalamıyordu.
- **İçe aktarma yan etkisiz (Tur-188).** Modül düzeyinde üretim `logs/`a sink bağlanmaz, dosya silinmez/budanmaz;
  bunlar giriş noktasında yapılır (`main.dosya_logunu_bagla()`). Yeniden üretilemeyen canlı kayıtlar (karar günlükleri,
  `trades.csv`, `audit_chain.jsonl`, `predictions_log.csv`) otomatik silme desenine EKLENMEZ.
- **Yıkıcı git komutu yok.** `git checkout -- <dosya>`/`reset --hard` commitsiz işi yok eder (Tur-35/36 işi
  böyle kayboldu, Tur-41'de transkriptten geri kazanıldı; Tur-74: bir MUTASYON hedefli ters düzenlemeyle geri alınır).
- **Belge disiplini (2026-12-16).** Bu dosya her oturumda okunur; tur ayrıntısı `docs/TURnnn_RAPORU_*.md`'ye yazılır,
  buraya yalnız KALICI kural/komut (birkaç satır) eklenir. `AGENTS.md` kendi 5 satırlık başlığı + bu dosyanın 6.
  satırından sonrası olarak TÜRETİLİR. Eski uzun dersler: `docs/arsiv/CLAUDE_TAM_2026-12-16.md`.
