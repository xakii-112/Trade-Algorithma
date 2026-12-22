"""Tur-120 — PETA (104,6 milyar): 27B'lik TERA'nın üst sürümü + "tohumlu-2" eğitim yerleşimi.

Kullanıcı isteği (2026-11-13, /goal): "27B'lik AI'ın bir üst gelişmiş hâlini/versiyonunu yap, parametre sayısını da artır."

NE DEĞİŞTİ (TERA + Tur-117b tohumlu yerleşimi → PETA + tohumlu-2):
  1. PARAMETRE: `quant_transformer_peta` (nihai/ai/neural.py) — uzman havuzu 256 → 1024, top-8 aynı. f=96'da toplam
     104.642.038.554 (TERA'nın 3,846 katı), aktif 2.268.252.954 (1,023 katı). Genişlik ve derinlik aynı.
  2. TABAN ÜRETECİ: taban ağırlıkları CUDA'nın yerel RNG'sinden değil, ANAHTARLI SAYAÇ ÜRETECİNDEN gelir (`uret`:
     32-bit tamsayı karıştırma, yalnız tam sayı aritmetiği + tek bir float çarpımı). Aynı (tohum, blok, tensör, uzman) her
     aygıtta ve her PyTorch sürümünde AYNI sayıyı verir → kayıt CPU ↔ T4 ↔ L4 arasında taşınır, yerelde çıkarım yolu olur
     (Tur-119 §6-4: Tur-117b tabanı CUDA RNG'sine bağlıydı; CPU'da başka sayılar çıkıyordu).
  3. YAN YOL: W = W0 + U·V açıkça KURULMAZ. y = x·W0 + (x·A)·B; W0 sabit (gradyan istemez), A sabit rastgele girdi
     izdüşümü, B eğitilir (sıfırdan başlar → adım 0'da model, tabanın ta kendisidir). Yoğun W kopyası ve W boyutunda gradyan
     yok (Tur-119 §6-3).
  4. YALNIZ YÜK ALAN UZMAN ÜRETİLİR, PARÇA PARÇA: uzman gönderimi özel bir autograd işlevidir (`_UzmanGonderim`). İleri
     geçişte uzmanlar ≤ `PARCA_UZMAN`'lık parçalarda üretilir, kullanılır, bırakılır; geri geçişte taban tohumdan YENİDEN
     üretilir (saklanmaz). Bellek havuz büyüklüğünden bağımsızdır; yük almayan uzmanın tabanı hiç üretilmez. Gradyan
     noktalamasının yeniden hesabında uzman çıktısı önbellekten okunur → adım başına taban 2 kez üretilir (ileri + geri).
  5. LoRA YÖNÜ TUTARLI: Tur-117b'de sabit çarpan gruplu uzmanlarda girdi tarafında, `nn.Linear` ağırlıklarında çıkış
     tarafındaydı (tensör yerleşiminin tesadüfü, Tur-119 §6-2). Burada her tensörde girdi izdüşümü A sabit, çıkış çarpanı B
     eğitilir (LoRA-FA, Zhang ve ark. 2023; Zhu ve ark. 2024 "Asymmetry in Low-Rank Adapters": B'yi eğitmek A'yı eğitmekten
     etkilidir). Dikkatin q/k/v izdüşümleri AYRI uyarlayıcı alır (yığılmış 3d×d matris için tek rank-4 yerine 3×rank-4).
  6. A'NIN ÖLÇEĞİ 1/√fan_in: birim RMS girdi için (x·A) O(1)'dir → B'nin bir adımının çıktıya etkisi model genişliğinden
     BAĞIMSIZ. Tur-117b'de bu etki yöne göre lr·√(r·d) ya da lr·d ile büyüyordu ve doğru lr beş Colab koşusunda (T5–T9)
     arandı. Burada LoRA sınıfının lr'si (`--lr-lora`) genişlikle ölçeklenmez; küçük modelde seçilen değer taşınır (P7 sınar).
  7. Mimari varsayılanları (neural.py): ölçek gömmesi 0,02 ve LayerScale γ₀ 0,1 artık bayrak değil mimaridir.

DÜRÜSTLÜK: bu TAM-RANK eğitim DEĞİLDİR. 104,6 milyar, her ileri geçişte hesaba GİREBİLEN ağırlık sayısıdır; öğrenen kısım
düşük ranklı B çarpanları + küçük tensörlerdir (≈%0,6). Tabanın geri kalanı donuk rastgele sayıdır. Kapasite bir KENAR iddiası
değildir (ACI DERS #5); Tur-119'da 27B, aynı veride basit doğrusal cetveli (AUC 0,763) geçememişti.

ÖN-KAYIT (2026-11-13; P2–P7'nin HİÇBİR koşusu görülmeden yazıldı. Görülen ön bilgi: üreteç prototipinin Python başvurusuyla
bit-denkliği + istatistiği + CPU hızı (karalama betiği) ve `meta` aygıtındaki parametre sayımı):
  P1 — üreteç: `uret` CPU çıktısı saf Python başvurusuyla BİT-DENK; CUDA varsa CUDA çıktısı CPU ile BİT-DENK. Türetilmiş
       komşu anahtarların (uzman e ↔ e+1, blok b ↔ b+1, tensör t ↔ t+1) akışları arası |korelasyon| < 0,01 (n = 2²⁰).
  P2 — eşdeğerlik (CPU, küçük PETA): tohumlu-2 bloğu, aynı tabanı AÇIKÇA kurulmuş yoğun `_TransformerBlockMoEXL` ile
       değerlendirme kipinde aynı çıktıyı verir (|fark| ≤ 1e-5), B = 0 iken de B ≠ 0 iken de. `_UzmanGonderim`'in geri
       geçişi (taban yeniden üretilerek) yoğun başvurunun autograd gradyanıyla 1e-5 içinde aynı (girdi, kapı ağırlığı, üç
       sapma, üç B). Noktalama + önbellek yolu, noktalamasız yolla aynı gradyanı verir.
  P3 — devam: `tur117_colab.kosu` döngüsünde `peta_mini_tohum` kesintili = kesintisiz BİT-DENK (CPU).
  P4 — öğrenebilirlik (CPU, `peta_mini_tohum`: d=64, 4 blok, 128 uzman top-8, uzman 32, paylaşımlı 64; Tur-114 sentetik
       görevi, Bayes AUC 0,839; 20 epok, toplu iş 256, standart yerleşim, lr 1e-3, lr_vektor/lr_cikis/lr_gomme 1e-3):
       (a) SEÇİM: lr_lora ∈ {1e-3, 4e-3}, tohum 71–73; ortalama son-epok test AUC'si yüksek olan seçilir (eşitlikte 1e-3).
       (b) KAPI (T3 ile aynı biçim), seçilen lr_lora ile YENİ tohumlar 74–76: 3/3 tohumda test AUC ≥ 0,70 VE gövde ACIK →
       "tohumlu-2 bu görevi öğreniyor" yazılır; aksi → yazılmaz.
       Bilgi kolu (kapısız): `tera_mini_tohum2` (aynı yerleşim, 32 uzman) aynı tohumlarda; Tur-117b T3 (eski yerleşim) kaydı.
  P5 — sayım (tam PETA, şekilden): eğitilebilir ≤ 0,70 milyar VE kayıt (6 bayt/parametre) ≤ 7,5 GB (ücretsiz Drive'da iki
       kayıt). Sağlanmazsa rank ya da havuz küçültülür ve öyle yazılır.
  P6 — TAM ÖLÇEK, yerel CPU (GPU YOK — yerel 8 GB kartta büyük koşu kullanıcı onayı ister): tam 104,6 milyarlık
       `peta_tohum` kurulur, 16 satırlık bir toplu işin değerlendirme ileri geçişi biter, çıktı sonludur, sürecin tepe belleği
       ≤ 12 GB. Geçerse "tam PETA bu makinede çalışıyor (ileri geçiş)" yazılır. Ek (kapısız): süre, üretilen taban sayısı,
       blok başına aktif uzman; mümkünse TEK eğitim adımı (ileri + geri + optimizatör) ve süresi.
  P7 — GERÇEK veri, tanı kopyası (Tur-119 §4 düzeneği; CPU fp32; veri `oynaklik_10k.npz` 8.000/2.000; 1 epok = 125 adım;
       toplu iş 64; tohum 42/43/44): PETA kopyası = `peta_tani_tohum` (d=384, 8 blok, 4 baş, 1024 uzman top-8, uzman 32,
       paylaşımlı 768, rank 4, tohumlu-2), lr 1e-3·64/384, lr_vektor/lr_cikis/lr_gomme 1e-3, lr_lora = P4'te seçilen değer
       (genişliğe göre ÖLÇEKLENMEDEN). Karşılaştırma: Tur-119 C kolu (TERA kopyası, eski yerleşim; aynı tohumlar, kayıtlı).
       KURAL-1 (geri kalmama): ort. AUC(PETA) − ort. AUC(C) ≥ −0,010 VE 3/3 tohumda ham BSS > 0 → "üst sürüm gerçek veride en
       az 27B kopyası kadar öğreniyor" yazılır. KURAL-2 (üstünlük, Tur-119 kuralının aynısı): fark ≥ +0,010 VE en az 2/3
       tohumda pozitif → "daha iyi öğreniyor" yazılır. İkisi de sağlanmazsa öyle yazılır ve iyileşme iddiası yalnız
       kapasite/taşınabilirlik/bellek için kurulur. Bilgi kolu (kapısız): `tera_tani_tohum2` (aynı yerleşim, 256 uzman) —
       yerleşimin etkisini havuzun etkisinden ayırır. Cetvel LR (0,763) ayrıca yazılır.
  SINIR: hiçbiri tam 104,6 milyarlık modelin EĞİTİM koşusu değildir; T4'teki adım süresi ve tepe VRAM ÖLÇÜLMEDİ (Colab koşusu
  kullanıcı onayı ister). P6 yalnız "çalışıyor"u, P7 yalnız dar gövdeli kopyada öğrenmeyi gösterir.

EK ÖN-KAYIT — P8, Colab T4 (2026-11-13 ~13:40; kullanıcı oturum içinde Colab'ı onayladıktan SONRA, P8'in hiçbir koşusu ve
P4/P6/P7'nin hiçbir sonucu görülmeden yazıldı; görülen: P1 geçti, P2'nin duman ölçümü (fark ≤ 2e-6), P5 sayımı):
  Ölçüm: `tur117_colab --asama olc --yerlesim standart --bs 64 --adim 3`, üç yapı, aynı T4 oturumu:
    `tera_tohum`  — 27B, Tur-117b yerleşimi + Tur-119 gönderim düzeltmesi (Tur-119 §7 T12'nin 1. adımı; oradaki beklenti
                    25–40 sn/adım, eski ölçüm 86 sn);
    `tera_tohum2` — 27B, tohumlu-2;
    `peta_tohum`  — 104,6 milyar, tohumlu-2.
  KAPI: `peta_tohum` T4'e sığar (bellek hatası yok) VE 3 adım biter → "tam 104,6 milyarlık model T4'te eğitim adımı atıyor"
  yazılır; aksi → yazılmaz ve neden yazılır. Kaba bellek tahmini (10,2 GB) ölçülenin ±%25'i içindeyse "tahmin ölçüme
  uyuyor" yazılır, değilse iki sayı birlikte yazılır.
  Ek (kapısız, sayı neyse o yazılır): üç yapının adım süresi ve tepe VRAM'i; PETA adımı ↔ 27B adımı oranı. BEKLENTİ
  (koşudan önce): tohumlu-2'de 27B adımı eski yerleşimden kısa değilse yan yolun hız iddiası KURULMAZ; rastgele girdide
  yönlendirme dağınık olduğundan PETA'da aktif uzman çok olur ve taban üretimi adım süresine hâkim olabilir — PETA
  adımının 27B'ninkinden UZUN çıkması beklenir (ne kadar: bilinmiyor).
  P8 İLK ÖLÇÜM (koşudan sonra; Tesla T4, 14,56 GiB): `tera_tohum` 27,4 / 26,8 / 26,6 sn, tepe 10,42 GB (T12'nin 1. adımı:
  beklenti 25–40 sn TUTTU; eski 86 sn) · `tera_tohum2` 20,8 / 18,7 / 18,6 sn, tepe 10,29 GB · `peta_tohum` 1. adım 59,2 sn,
  2. adımda BELLEK TAŞMASI (tepe 14,73 GB; kaba tahmin 10,17) → KAPI bu hâliyle GEÇMEDİ. Neden bulundu (BULGU-120-1):
  gradyan noktalamasının yeniden hesabı modüle yardımcı kayıp tensörü yazıyor, o da yeniden hesap grafiğini blok başına
  ≈260 MB canlı tutuyordu (32 blok ≈ 8,4 GB; iki yapıda da aynı sabit fazlalık). Yerelde yeniden üretildi (geri geçişten
  sonra canlı taban tensörü 24 → 0) ve düzeltildi; ölçüm AYNI oturumda yinelendi (P8b, aşağıda).

EK ÖN-KAYIT — P9, Colab T4, TAM ÖLÇEKTE EĞİTİM (2026-11-13 ~15:20; P8'in ilk ölçümü ve BULGU-120-1 görüldükten SONRA; P9'un
hiçbir koşusu, P4'ün kapı/bilgi kolları, P6 ve P7 görülmeden yazıldı; görülen: P4(a) seçim kollarının 5/6 koşusu):
  Veri T11'in kümesi `oynaklik_10k.npz` (ilk %80 eğitim bölgesi, son 2.000 test; `--dogrulama-orani 0.1`), 1 epok, toplu iş
  64, tohum 42, standart yerleşim, fp32, `--deterministik 0`; kayıt `/content` (Drive bağlanmadı → çalışma zamanı ölürse
  koşu baştan yinelenir). Kollar, aynı T4 oturumunda sırayla:
    A `peta_tohum`  — 104,6 milyar, tohumlu-2; reçete `recete(2048)` + P4(a)'da seçilen lr_lora.
    B `tera_tohum`  — 27B, Tur-117b yerleşimi; Tur-119 §7'nin T12'si: `--lr 3.125e-5 --lr-vektor 1e-3 --lr-cikis 1e-3
                      --gamma-baslangic 0.1 --lr-gomme 1e-3 --olcek-gomme-std 0.02`.
    C `tera_tohum2` — 27B, tohumlu-2 (zaman kalırsa; A'nın reçetesi + `--gamma-baslangic 0.1 --olcek-gomme-std 0.02`).
  KAPI-1 (Tur-119 §7'nin önerdiği ölçütün aynısı): A'nın epok sonu ham test BSS > 0 VE AUC ≥ 0,70 → "tam 104,6 milyarlık
  model gerçek veride öğreniyor" yazılır; aksi → yazılmaz.
  KAPI-2 (27B'ye karşı; TEK tohum → zayıf kanıt, öyle yazılır): AUC(A) − AUC(B) ≥ −0,010 → "geri kalmıyor"; ≥ +0,010 → "tek
  tohumda daha iyi". Tanı kopyasında tohumlar arası yayılım ≈ ±0,01 olduğundan küçük fark gürültüden ayırt edilemez.
  BEKLENTİ (koşudan önce): Tur-119 kopyasına göre B ≈ 0,75; cetvel LR'yi (0,763) hiçbirinin geçmesi beklenmez. A'nın B'yi
  anlamlı geçmesi için bir neden yok (darboğaz veri, kapasite değil); geri kalmaması beklenir.

SONUÇLAR (koşulardan sonra; ayrıntı docs/TUR120_RAPORU_2026-11-13.md, karne data/tur120_peta_karne.json):
  P1 GEÇTİ · P2 GEÇTİ (testte) · P3 GEÇTİ (testte) · P4 GEÇTİ (seçim lr_lora 4e-3: 0,8171 ↔ 0,8146; kapı 0,8188/0,8114/0,8159,
  3/3 açık) · P5 GEÇTİ (eğitilebilir 625.658.650; kayıt 3,75 GB) · P6 GEÇTİ (yerel CPU, 16 satır: 72,3 sn, tepe 3,44 GB; aynı
  girdi T4'te 9,0 sn / 3,09 GB, olasılık farkı 4,4e-7) · P7 KURAL-1 GEÇTİ, KURAL-2 GEÇMEDİ (PETA kopyası 0,7507 ↔ Tur-119 C
  0,7496 ↔ 27B tohumlu-2 kopyası 0,7519) · P8 düzeltmeden sonra GEÇTİ (`peta_tohum` 55,0/49,2/50,3/53,0 sn, tepe 8,52 GB;
  `tera_tohum2` 25,2/17,3/17,7 sn, tepe 3,78 GB).
  P9 (T4, 1 epok = 113 adım, tek tohum; ilk deneme arka planda başlatıldığı için çalışma zamanı sıfırlandı, ön planda yinelendi):
    A `peta_tohum`  AUC 0,7125 · ham BSS +%6,9 · eğitim kaybı 0,932 · adım 35 → 84 sn · kayıt 4,1 GB
    B `tera_tohum`  AUC 0,7551 · ham BSS +%15,2 · eğitim kaybı 0,874 · adım 24,5 → 23,6 sn (Tur-119'un T12'si: GEÇTİ)
    C `tera_tohum2` AUC 0,7366 · ham BSS +%11,8 · eğitim kaybı 0,888 · adım 23,5 → 36,7 sn
  KAPI-1 GEÇTİ (PETA öğreniyor). KAPI-2 GEÇMEDİ: A − B = −0,043 → tam ölçekte, tek epokta, tek tohumda üst sürüm 27B'nin
  GERİSİNDE. Beklenti ("geri kalmaması beklenir") TUTMADI. Gerçek veride tohumlu-2'nin adımı eğitimle büyüdü; rastgele girdideki
  hız kazancı (P8) gerçek veride yok. Neden ölçülmedi (adaylar raporda §3.9); kopya (P7) bu farkı göstermedi.

EK ÖN-KAYIT — P10 (2026-11-14 ~10:05; P9 görüldükten SONRA, P10'un hiçbir koşusu görülmeden; aynısı raporda §3.10):
  Aday neden: lr_lora 4e-3, uzman başına atamanın bol olduğu küçük modelde seçildi (≈450 atama/uzman/adım); tam ölçekte bu sayı
  27B'de ≈38, PETA'da ≈9,5 — Adam benzeri adım az atamalı uzmanda çoğunlukla gürültü taşıyabilir. P4(a)'nın öteki adayı 1e-3.
  Kollar (P9 ile aynı veri/tohum/adım): D `peta_tohum` lr_lora 1e-3 (A ile tek fark) · E `tera_tohum2` lr_lora 1e-3 (C ile tek fark).
  KURAL-D1: AUC(D) − AUC(A) ≥ +0,020 → "PETA'nın geriliğinin bir kısmı adım büyüklüğündendi" yazılır, tam genişlik reçetesinin
  lr_lora'sı 1e-3 olur; aksi → yazılmaz, reçete değişmez. KURAL-D2: AUC(D) ≥ 0,7451 (= B − 0,010) → "ikinci denemede geri
  kalmıyor" yazılır (aynı test kümesinde İKİNCİ deneme; P9'un KAPI-2 sonucu değişmez). E bilgi kolu (kapısız).

EK ÖN-KAYIT — P11 (2026-11-14 ~11:05; kullanıcı ek Colab koşularını onayladıktan SONRA; P11'in hiçbir koşusu ve P10'un sonucu
görülmeden — P10'dan görülen yalnız D'nin ilk 32 adımının eğitim kaybı; aynısı raporda §3.11):
  Soru: P9'daki geriliğin ne kadarı UYARLAYICI DÜZENİNDEN geliyor? `uyarlayici="eski"` kipi Tur-117b'nin düzenini tohumlu-2'nin
  içinde kurar (dikkat + paylaşımlı uzmanda girdi tarafı eğitilir, sabit çarpan varyansı 1/r, q/k/v tek uyarlayıcı, çarpanlar
  gizli matris lr'sini alır); taşınabilir üreteç, yan yol, parçalı gönderim AYNI kalır. Küçük modelde iki kip adım 0'da birebir
  aynı çıktıyı verir ve eski kip yoğun başvuruyla eşdeğerdir (testte).
  Kollar (P9 ile aynı veri/adım, T4, ön planda, sırayla; reçete B'ninki: --lr 3.125e-5, vektör/çıkış/gömme 1e-3, --lr-lora YOK):
    F `tera_tohum2_eski` tohum 42 · G `peta_tohum_eski` tohum 42 · H `tera_tohum` tohum 43 (B'nin tohum tekrarı) ·
    I `tera_tohum2_eski` tohum 43.
  KURAL-F1: AUC(F) − AUC(C) ≥ +0,010 → "yeni yerleşimin 27B'deki geriliğinin (bir kısmı) uyarlayıcı düzenindendi" yazılır.
  KURAL-F2: |ort(F, I) − ort(B, H)| ≤ 0,010 → "eski uyarlayıcılarla tohumlu-2, tam ölçekte eski yerleşim kadar öğreniyor" yazılır
            ve tohumlu-2'nin önerilen kipi "eski" olur (defter `*_eski` yapısına geçer). Aksi → yazılmaz, öneri değişmez.
  KURAL-G:  AUC(G) ≥ 0,7451 (= B − 0,010) → "PETA, eski uyarlayıcılarla 27B'den geri kalmıyor" yazılır — AYNI test kümesinde
            üçüncü deneme olduğu yanına yazılır. Aksi → PETA'nın geriliği uyarlayıcıdan değil (havuz / kısa eğitim) diye yazılır.
  Bilgi (kapısız): tohum yayılımı |B − H|, adım süreleri, eğitim kayıpları.
  BEKLENTİ: uyarlayıcı açıklaması doğruysa F, C'yi geçer ve B'ye yaklaşır; G için beklenti yok (havuzun etkisi ayrı).

EK ÖN-KAYIT — P12 (2026-11-14 ~15:40; kullanıcı A100 kullanımına izin verdikten SONRA; P12'nin hiçbir koşusu görülmeden.
Görülen: P10 (D, E), P11'in F kolu, G'nin ilk 40 adımının eğitim kaybı; H ve I başlamadı; aynısı raporda §3.12):
  Soru: PETA'nın tam ölçekteki geriliği KISA EĞİTİMDEN mi (1024 uzman aynı atamayı paylaşır → uzman başına 4 kat az güncelleme)?
  T4'te 3 epok PETA ≈ 6–7 saat olduğu için ölçülememişti.
  Donanım: Colab A100, İKİNCİ not defteri, ön planda, sırayla; P11 T4'te dokunulmadan sürer. Veri/toplu iş/yerleşim P9 ile aynı;
  `--epok 3` (lr planı yok; epok permütasyonu [tohum, epok] ile tohumlanır → 1. epok tek epokluk koşuyla aynı işlemdir).
  Kollar:
    L `tera_tohum` tohum 42, 3 epok (B'nin reçetesi).
    M PETA tohum 42, 3 epok. Yapı kuralı: T4'te 1 epokta AUC(G) > AUC(D) = 0,7390 ise `peta_tohum_eski` (B'nin reçetesi,
      --lr-lora yok); aksi halde `peta_tohum` + lr_lora 1e-3. (G bu yazılırken bitmedi.)
    N (süre kalırsa; bilgi) M'nin yapısı, tohum 43, 1 epok → PETA'nın tohum yayılımı; H (27B tohum 43, T4) ile ikinci tohumda fark.
  Hüküm 3. epok SONUNDAKİ test AUC'sinden kurulur; en iyi epok SEÇİLMEZ (test kümesinde epok seçimi sızıntıdır). Epok eğrisi
  bilgi olarak yazılır.
  KURAL-M1: AUC3(M) − AUC3(L) ≥ −0,010 → "üç epokta PETA 27B'den geri kalmıyor" yazılır (AYNI test kümesinde dördüncü deneme
            olduğu yanına yazılır); ≥ +0,010 → "üç epokta, tek tohumda daha iyi". Aksi → "üç epokta da geride".
  KURAL-M2: D3 − D1 ≥ +0,010 (Dk = AUCk(M) − AUCk(L); ikisi de A100 koşularının kendi epok satırlarından) → "gerilik eğitimle
            kapanıyor"; ≤ −0,010 → "açılıyor"; arası → "değişmiyor".
  Bilgi (kapısız): A100 1. epok ↔ T4 tek epok (L ↔ B 0,7551; M ↔ D ya da G) = donanım + belirlenimsiz çekirdek farkı; adım
  süresi ve tepe VRAM (`olc`); eğitim kaybı eğrisi.
  BEKLENTİ: eğitim 7.200 satır; ek epoklarda aşırı uyum olası (PETA'da eğitilen ≈0,6 milyar parametre). L'nin AUC'sinin 2–3.
  epokta düz kalması ya da hafif düşmesi beklenir; M için kestirim yok. Cetvel LR'nin (0,763) geçilmesi beklenmez. A100 ↔ T4
  1. epok farkının ≤ 0,005 olması beklenir.
  Süre: A100 kullanıcının verdiği süre kadar kullanılır; kesilirse biten kollar raporlanır, yarım kol "yarım" yazılır ve ondan
  hüküm kurulmaz.

EK ÖN-KAYIT — P13 (2026-11-19 ~18:05; P12 ve veri-tavanı ölçümü görüldükten SONRA, P13'ün hiçbir koşusu görülmeden;
aynısı raporda §3.13):
  Soru: Üst sürüm 27B'yi GEÇEBİLİR mi? P11/P12'de PETA 27B'ye eşitti. Veri tavanı ölçümü (`research/tur120_tavan.py`,
  ~/nihai_hist/tur120/tavan.json; aynı 7.200 eğitim satırı, TAZE 20.000 satırlık test A — eğitim döneminden sonra, özgün
  2.000 ile kesişmez): lojistik regresyon AUC 0,766, en iyi ağaç 0,773–0,776; özgün 2.000'de AUC'nin standart hatası
  ≈0,011 (farkları göremez), A'da ≈0,0035. İşaretin büyük kısmı DOĞRUSAL; derin gövde onu ancak 32 donuk-tabanlı bloktan
  geçirerek, epoklar içinde öğreniyor. Tasarım: GENİŞ YOL (Wide & Deep) — girdiden yön logitine doğrusal kestirme,
  sıfırla ilklenir (çağrı anında çıktı bit-denk), lr'si `LR_GENIS` = 1e-2 (yalnız doğrulama dilimiyle seçildi).
  P13a — yerel CPU ön-sınaması (GPU'ya geçiş kapısı; tanı kopyası `peta_tani_tohum_eski`, d=384, 8 blok, gerçek 1024
  uzman): K0 geniş yolsuz · K1 geniş yollu; tohum 42 ve 43; 3 epok; reçete lr 1e-3·64/384, vektör/çıkış/gömme 1e-3.
  Ölçüt AYRIK ikinci taze küme B'de (20.000 satır; A ile, özgün 2.000 ile kesişmez) — A bu kararda HİÇ kullanılmaz.
  KAPI-13a: ort_tohum[AUC₃_B(K1) − AUC₃_B(K0)] ≥ +0,002 → P13b geniş yolla koşulur. Aksi → P13b geniş yolla KOŞULMAZ ve
  "geniş yol kopyada kazanç vermedi" yazılır.
  P13b — tam ölçek, Colab T4, tek çalışma zamanında sırayla, tohum 42, 3 epok, P9 ile aynı veri/toplu iş/yerleşim:
    B3 `tera_tohum` (27B, Tur-119 reçetesi = P9-B) · U3 `peta_tohum_eski` + geniş yol (üst sürüm, P11-G'nin reçetesi) ·
    W3 `tera_tohum` + geniş yol (bilgi kolu: kazanç havuzdan mı geniş yoldan mı).
  Hüküm 3. epok sonundaki A kümesi AUC'sinden kurulur (en iyi epok seçilmez); kollar satır satır eşleştirilir.
  KURAL-Ü (üstünlük): Δ = AUC₃_A(U3) − AUC₃_A(B3) ≥ +0,003 VE eşleştirilmiş önyükleme (2.000 tekrar) %95 alt sınırı > 0 →
            "üst sürüm 27B'den DAHA İYİ tahmin ediyor (taze 20 bin satırda, tek tohum)" yazılır. Aksi → yazılmaz;
            Δ ≥ −0,003 ise "eşit", altıysa "geride".
  KURAL-K (kaynak; bilgi): Δ_K = AUC₃_A(U3) − AUC₃_A(W3). |Δ_K| < 0,003 → "kazanç geniş yoldan, havuzdan değil"; Δ_K ≥
            +0,003 ve alt sınır > 0 → "havuz geniş yolun üstüne katkı veriyor"; Δ_K ≤ −0,003 → "27B + geniş yol daha iyi".
  Bilgi (kapısız): A'da LR (0,766) ve en iyi ağaçla kıyas; Platt sonrası BSS; 1. ve 2. epok; adım süresi; özgün 2.000.
  BEKLENTİ: K1 kopyada K0'ı 1. epokta açıkça, 3. epokta küçük farkla geçer. Tam ölçekte U3 ≈ LR ile en iyi ağaç arasında
  (0,766–0,776), B3 0,760–0,770; KURAL-Ü'nün geçmesi olası ama kesin değil. W3 ≈ U3 beklenir (kazanç geniş yoldan).
  Donanım hükmü değiştirmez (A100 kullanılırsa ön-kayıt aynıdır); kesilirse biten kollar raporlanır, yarım koldan hüküm yok.
  P13a SONUCU (2026-11-19 18:00–19:17, yerel CPU; ayrıntı ~/nihai_hist/tur120/p13a/): B kümesinde 3. epok AUC — tohum 42:
    K1 0,7641 ↔ K0 0,7593 (+0,0048, eşleştirilmiş %95 [+0,0026, +0,0071]); tohum 43: K1 0,7635 ↔ K0 0,7616 (+0,0019,
    [−0,0006, +0,0046]). Ortalama +0,0034 ≥ 0,002 → KAPI-13a GEÇTİ, P13b geniş yolla koşulur. Bilgi: B'de LR 0,7600;
    K1 iki tohumda da LR'yi geçti (+0,0041 / +0,0035, alt sınır > 0), K0 geçemedi (−0,0007 / +0,0016, aralık 0'ı kapsar).
  AÇIKLAMA (ön-kayıttan önce olan bir bakış): 2026-11-19 17:55'te döngünün duman koşusu (mini PETA, d=64, geniş yol) A
    kümesinde değerlendirildi (AUC 0,7625). Hiçbir tasarım kararı ona bakılarak verilmedi (`LR_GENIS` daha önce doğrulama
    diliminde seçilmişti); yine de A'ya bir kez bakıldığı burada yazılıdır.
EK ÖN-KAYIT — P13c (2026-11-19 ~19:25; P13a görüldükten SONRA, P13b/P13c'nin hiçbir koşusu görülmeden): kullanıcı ~10 saat
  A100 verdi → P13b A100'de koşulur (ön-kayıt gereği hüküm değişmez) ve ardından AYNI üç kol tohum 43 ile (B3t43 · U3t43 ·
  W3t43; reçete ve veri aynı). Birincil hüküm tohum 42'nin KURAL-Ü'südür. İkincil (bilgi, iki tohum):
  KURAL-Ü2: ort(Δ_t42, Δ_t43) ≥ +0,003 VE her iki tohumda Δ > 0 → "iki tohumda da daha iyi" yazılır; aksi yazılmaz.
  Tohum 43 bitmeden süre dolarsa yalnız tohum 42 raporlanır.
EK ÖN-KAYIT — P14 (2026-11-19 ~22:25; P13b'nin B3 ve U3 kolları görüldükten SONRA — A'da 3. epok U3 0,7698 ↔ B3 0,7711,
  yani KURAL-Ü "eşit" olacak; W3 ve kıyas görülmeden; P14'ün hiçbir koşusu görülmeden):
  Soru: Üst sürümün kapasitesi DAHA ÇOK VERİYLE işe yarıyor mu? Veri tavanı: A'da ağaç 7.200 → 28.800 satırla 0,767 → 0,781,
  LR 0,7645 → 0,7682 (düz). Doğrusal olmayan pay veriyle büyüyor; 1024 uzmanlı PETA'nın 256 uzmanlı TERA'ya üstünlüğü, varsa,
  orada görünmeli. Veri `oynaklik_36k_p14.npz`: özgün 8.000 eğitim satırı + aynı dönemden 20.800 (tohum 7) = 28.800
  (kronolojik; `--dogrulama-orani 0.1` → eğitim 25.920, doğrulama 2.880) + 7.200 satırlık iç test (test döneminden; A, B ve
  özgün 2.000 ile kesişmez). Değerlendirme yine A (20.000; A'nın İKİNCİ kullanımı). Reçeteler P13b ile aynı; 1 epok (405 adım);
  tohum 42; Colab A100. Kollar sırayla: B14 TERA · U14 PETA + geniş yol · W14 TERA + geniş yol (bilgi).
  KURAL-V: Δ14 = AUC_A(U14) − AUC_A(B14) ≥ +0,003 VE eşleştirilmiş %95 alt sınırı > 0 → "4 kat veriyle üst sürüm 27B'den
            DAHA İYİ tahmin ediyor (tek tohum)" yazılır; Δ14 ≥ −0,003 → "eşit"; altı → "geride".
  KURAL-V2 (bilgi): [AUC_A(U14) − AUC_A(U3)] − [AUC_A(B14) − AUC_A(B3)] ≥ +0,003 → "PETA veri artışından TERA'dan daha çok
            yararlanıyor" (eğitim süreleri farklı: 3 epok × 113 ↔ 1 epok × 405 adım; okunuş buna göre).
  BEKLENTİ: iki model de P13b'yi geçer (A'da ≈0,774–0,780); KURAL-V'nin geçmesi belirsiz.
  P13c (tohum 43) BU YÜZDEN ERTELENDİ: kalan A100 süresi P14'e ayrıldı; P13c sonra T4'te koşulabilir (ön-kaydı aynen geçerli).
  P13b SONUCU (2026-11-19 19:30–22:51, Colab A100-SXM4-40GB; ~/nihai_hist/tur120/p13b.json): A'da 3. epok AUC — B3 TERA
    0,7711 · U3 PETA + geniş yol 0,7698 · W3 TERA + geniş yol 0,7709 · LR 0,7660. KURAL-Ü: U3 − B3 = −0,0013 [−0,0036,
    +0,0011] → ESIT ("daha iyi" YAZILMAZ). KURAL-K: U3 − W3 = −0,0010 [−0,0015, −0,0006] → GENIS_YOLDAN (havuzun katkısı
    yok). Geniş yol TERA'da 1. epokta +0,0033 (alt > 0), 3. epokta fark yok; ham BSS'yi her iki modelde belirgin artırdı
    (3. epok B3 +%16,7 ↔ W3 +%19,8 ↔ U3 +%19,2), Platt BSS'yi az (+%19,9 / +%20,1 / +%19,9). Üç kol da LR'yi geçti, en iyi
    ağacın (0,773–0,776) gerisinde. P13c ertelendi; hücrenin son satırı kesmeden sonra da çalıştığı için A100 oturumu
    22:52'de kendiliğinden bırakıldı (kayıtlar silindi; sonuçlar sayfadaki çıktıdan aktarıldı).
EK ÖN-KAYIT — P15 (2026-11-20 ~01:55; P14'ün B14 ve U14 kolları görüldükten SONRA — A'da TERA 0,7737 ↔ PETA + geniş
  yol 0,7709, KURAL-V "eşit" olacak; W14 ve P14 kıyası görülmeden; P15'in hiçbir sinir ağı koşusu görülmeden; T0 ağaç
  referansının AUC'si görüldükten SONRA: A 0,7886 · B 0,7799 · iç test 0,7744):
  Soru: Üst sürüm eğitim döneminin TAMAMINI (493.369 satır; sinir ağları şimdiye dek en çok 25.920'sini gördü) ucuz bir
  yoldan — gradyan artırmalı ağacın log-odds'unu TABAN MARJI olarak — kullanınca eski 27B'yi geçiyor mu, ve sinir ağı
  ağacın ÜSTÜNE bilgi ekliyor mu? Tasarım "hibrit üst sürüm": yön logiti = ağaç marjı + model (`--taban-marj`; model
  kalıntıyı öğrenir, artırmadaki `init_score`). Ağaç `hgb_tur118` (Tur-118'den beri projenin yapılandırması; bu turda
  SEÇİLMEDİ). Sinir ağının eğitim/doğrulama satırlarına bloklu 5 katlı (zamanla bitişik bloklar, iki yanda 7 gün
  arındırma) ÖRNEKLEM-DIŞI marj, test satırlarına tüm havuzla kurulan ağacın marjı (`research/tur120_agac_taban.py`,
  Sonnet alt ajanı yazdı; `agac_taban_p15.npz` md5 24310b5c6f4773a0a2d662f6c808da39). Veri P14 ile aynı (eğitim 25.920 +
  doğrulama 2.880), 1 epok (405 adım), tohum 42, reçeteler P13b/P14 ile aynı, Colab A100. Değerlendirme TAZE B kümesi
  (20.000; tam ölçekte HİÇ kullanılmadı — yalnız P13a'nın yerel kopya kapısında). A bu turda kullanılmaz.
  Kollar (sırayla): H15 PETA + geniş yol + ağaç marjı · B15 TERA (eski 27B, Tur-119 reçetesi, marjsız) · G15 TERA + geniş
  yol + ağaç marjı (bilgi; A100 süresi yetmezse sonra T4'te) · T0 ağaç tek başına (sinir ağı yok).
  KURAL-H (hüküm): Δ = AUC_B(H15) − AUC_B(B15) ≥ +0,003 VE eşleştirilmiş %95 alt > 0 → "hibrit üst sürüm eski 27B'den
            DAHA İYİ tahmin ediyor (tek tohum)"; Δ ≥ −0,003 → "eşit"; altı → "geride".
  KURAL-HA (sinir ağının katkısı): AUC_B(H15) − AUC_B(T0) ≥ +0,003 VE alt > 0 → "sinir ağı ağacın üstüne bilgi ekliyor";
            ≥ −0,003 → "eklemiyor (eşit)"; altı → "ağacı bozuyor".
  KURAL-HK (havuzun katkısı; G15 koşulursa): |AUC_B(H15) − AUC_B(G15)| < 0,003 → "kazanç 1024 uzmanlı havuzdan değil".
  OKUMA KURALI: KURAL-H geçse bile KURAL-HA "eşit" ya da "bozuyor" ise kazancın kaynağı ağaç yoludur; "sinir ağı daha iyi
  tahmin ediyor" YAZILMAZ, "hibrit sürüm daha iyi; artışın kaynağı ağaç yolu" yazılır.
  BEKLENTİ: H15 B'de 0,776–0,786; B15 0,765–0,775; KURAL-H olası; KURAL-HA belirsiz (en olası "eşit").
  P14 SONUCU (2026-11-19 20:01–23:11 UTC, Colab A100-SXM4-80GB; ~/nihai_hist/tur120/p14.json; P15 ön-kaydından SONRA
    görüldü): A'da 1 epok AUC — B14 TERA 0,7737 · U14 PETA + geniş yol 0,7709 · W14 TERA + geniş yol 0,7718 · LR (aynı
    25.920 satır) 0,7689. KURAL-V: U14 − B14 = −0,0028 [−0,0053, −0,0005] → ESIT (eşiğin 0,0002 içinde; %95 üst sınırı
    da 0'ın altında: PETA küçük ama anlamlı farkla GERİDE). "Daha iyi" YAZILMAZ. KURAL-V2: (U14 − U3) − (B14 − B3) =
    +0,0011 − 0,0026 = −0,0016 → FARK_YOK (PETA veri artışından TERA'dan AZ yararlandı). U14 − W14 = −0,0009 [−0,0013,
    −0,0006]: aynı geniş yolu taşıyan TERA yine önde → 1024 uzmanlı havuzun katkısı yok. W14 − B14 = −0,0019 [−0,0042,
    +0,0003]: geniş yol 4 kat veride AUC'ye katkı vermedi; ham BSS'yi yine artırdı (+%18,0 → +%19,1), Platt BSS eşit
    (+%20,1 / +%20,0; PETA +%19,8). Beklenti "≈0,774–0,780" tutmadı (B14 0,7737, U14 0,7709). Üç kol da LR'yi geçti
    (+0,0020 … +0,0049); aynı eğitim döneminin TÜM havuzunu (493.369 satır) gören ağaç A'da 0,7886 (P15 T0).
  P15 SONUCU (2026-11-19 23:16 – 2026-11-20 01:57 UTC, Colab A100-SXM4-80GB; ~/nihai_hist/tur120/p15.json): B'de 1 epok
    AUC — H15 PETA + geniş yol + ağaç marjı 0,7787 · B15 TERA 0,7653 · T0 ağaç tek başına 0,7799 · LR 0,7618. KURAL-H:
    H15 − B15 = +0,0133 [+0,0104, +0,0162] → DAHA_IYI: hibrit üst sürüm eski 27B'den daha iyi tahmin ediyor (tek tohum).
    KURAL-HA: H15 − T0 = −0,0013 [−0,0027, +0,0002] → EKLEMIYOR. OKUMA KURALI uygulanır: artışın kaynağı AĞAÇ YOLU (eğitim
    döneminin tüm havuzu); "sinir ağı daha iyi tahmin ediyor" YAZILMAZ. B15 − T0 = −0,0146: eski 27B, 94 sn'lik bir ağacın
    0,015 gerisinde. Ham BSS H15 +%20,7 (Platt +%21,3) ↔ T0 +%21,3 ↔ B15 +%17,9: sinir ağı ağacın ham olasılığını hafifçe
    bozuyor, Platt geri alıyor. İç test (7.200): H15 0,7735 · T0 0,7744 · B15 0,7622 (aynı desen). Dört beklentinin dördü de
    tuttu. G15 (TERA + geniş yol + ağaç marjı) A100 süre sınırı yüzünden atlandı; T4'te koşuyor (KURAL-HK). T4'te tera_tohum
    tabanı A100'dekinden farklıdır (BULGU-120-4) ve H15'in satır olasılıkları silindi → KURAL-HK yalnız AUC farkıyla okunur.
  G15 SONUCU YOK: T4'te 2026-11-20 02:03 UTC başladı (06:37'de 225/405 adım); yerel makine 07:38'de yeniden başladı,
    Chrome ve Colab sekmesi kapandı, hücre çıktısı kaydedilemedi (not defteri kaydedilemeyen geçici defterdi). KURAL-HK
    ÖLÇÜLMEDİ.
EK ÖN-KAYIT — P16 (2026-11-20 ~14:20; P15 ve G15'in akıbeti görüldükten SONRA; P16'nın hiçbir TAM ÖLÇEK koşusu görülmeden):
  Soru: P15 hibritinde artışı ağaç getiriyordu ve çıkarımda ağaç gerekiyordu. Sinir ağının KENDİSİ, çıkarımda ağaç
  OLMADAN, eski 27B'den daha iyi tahmin edebilir mi? Yöntem DAMITMA (Hinton ve ark. 2015): yön kaybı (1 − α)·CE(y) +
  α·CE(q); q = öğretmenin (P15 ağacı, eğitim döneminin tüm havuzu) eğitim satırlarındaki ÖRNEKLEM-DIŞI olasılığı
  (`agac_taban_p15.npz`, bloklu 5 katlı OOF, 7 gün arındırma); model çıkarımda öğretmeni GÖRMEZ (`--ogretmen`,
  `--damitma-alfa`). α = 0,8 duman koşusundan ÖNCE seçildi, ayarlanmadı.
  Duman koşusu (ön-kayıttan ÖNCE görüldü, karar etkisi yalnız "mekanizma çalışıyor mu"): küçük PETA kopyası
  (`peta_mini_tohum`, CPU), aynı 25.920 satır, geniş yol açık, İÇ testte (7.200; B'ye bakılmadı) sert 0,7599 ↔ damıtma
  0,7659 (BSS +%17,8 ↔ +%19,2).
  Veri P14/P15 ile aynı, 1 epok, tohum 42, reçeteler P13b–P15 ile aynı. Donanım Colab T4 (kullanıcının izni: A100
  süresinden sonra T4); kolların HEPSİ aynı T4 çalışma zamanında (tera_tohum tabanı GPU modeline bağlı — BULGU-120-4).
  Değerlendirme TAZE B (20.000; B'nin İKİNCİ kullanımı, P15 birinci). Kollar sırayla: B16 TERA (eski 27B, Tur-119 reçetesi)
  · D16 PETA + geniş yol + damıtma (üst sürüm, sinir ağı tek başına) · TD16 TERA + geniş yol + damıtma (bilgi: aynı reçete,
  küçük model). Cetveller: T0 ağaç (öğretmenin kendisi, B 0,7799) ve LR.
  KURAL-D (hüküm): Δ = AUC_B(D16) − AUC_B(B16) ≥ +0,003 VE eşleştirilmiş %95 alt > 0 → "üst sürüm, sinir ağı olarak ve
            çıkarımda ağaç olmadan, eski 27B'den DAHA İYİ tahmin ediyor (tek tohum)"; Δ ≥ −0,003 → "eşit"; altı → "geride".
  KURAL-DK (bilgi, TD16 koşulursa): |AUC_B(D16) − AUC_B(TD16)| < 0,003 → "kazanç damıtma reçetesinden, 1024 uzmanlı
            havuzdan değil"; D16 − TD16 ≥ +0,003 VE alt > 0 → "havuz katkı veriyor".
  KURAL-DT (bilgi): AUC_B(D16) − AUC_B(T0) — öğrenci öğretmene ne kadar yaklaştı.
  OKUMA KURALI: KURAL-D geçer ve KURAL-DK "havuzdan değil" derse yazılacak cümle: "üst sürüm sinir ağı olarak 27B'den daha
  iyi; artışın kaynağı damıtma reçetesi (öğretmen tüm havuzu gören ağaç), parametre artışı değil". TD16 koşulamazsa
  kaynak AYRIŞTIRILMAMIŞ olarak yazılır.
  BEKLENTİ: B16 0,760–0,770; D16 0,768–0,780; KURAL-D olası; KURAL-DK en olası "havuzdan değil".
  P16 SONUCU (2026-11-20/21, Colab Tesla T4, tohum 42; ~/nihai_hist/tur120/p16.json): B'de 1 epok AUC — D16 PETA + geniş
    yol + damıtma 0,7707 · B16 TERA 0,7645 · TD16 TERA + geniş yol + damıtma 0,7707 · T0 ağaç 0,7799 · LR 0,7618. KURAL-D:
    D16 − B16 = +0,0062 [+0,0038, +0,0085] → DAHA_IYI: üst sürüm, sinir ağı olarak ve çıkarımda ağaç olmadan, eski 27B'den
    daha iyi tahmin ediyor (tek tohum). KURAL-DK: D16 − TD16 = −0,000003 → HAVUZDAN_DEGIL. OKUMA KURALI uygulanır: "üst sürüm
    sinir ağı olarak 27B'den daha iyi; artışın kaynağı damıtma reçetesi (öğretmen tüm havuzu gören ağaç), parametre artışı
    değil". KURAL-DT: D16 − T0 = −0,0092 [−0,0119, −0,0064] (öğrenci öğretmenin 0,009 gerisinde). Ham BSS D16 +%18,7 · TD16
    +%18,8 · B16 +%16,5 (Platt +%20,0 · +%20,0 · +%18,9). İç test (7.200): D16 0,7659 · TD16 0,7662 · B16 0,7615. Adım T4'te
    D16 114 sn ↔ TD16 21 sn; kayıt 4,1 ↔ 1,23 GB. Dört beklentinin dördü de tuttu.
    SAPMA: TD16 üç denemede koşuldu (1: ilk değerlendirme parçasında CUDA OOM; 2: Colab makinesi adım ~285'te kapandı; ikisinden
    de sonuç görülmedi); makine kaybında B16/D16'nın B satır olasılıkları da gitti → D16 − TD16 ve TD16 − B16 aralıkları
    eşleştirilmiş önyükleme yerine Hanley–McNeil + bağımsızlık varsayımıyla (muhafazakâr; `eslestirilmemis_fark`); nokta fark
    TAM, HAVUZDAN_DEGIL dalı aralıktan bağımsız. TD16 − B16 = +0,0062 [−0,0044, +0,0167] (bilgi; eşleştirilmemiş aralık 0'ı
    kapsıyor). TD16 3. denemede YENİ bir T4 çalışma zamanında koştu (aynı GPU modeli).
EK ÖN-KAYIT — P17 (2026-11-21 ~12:47 UTC; P16 sonucu görüldükten SONRA; P17'nin hiçbir koşusu ve TD16'nın C sonucu görülmeden):
  Soru (/goal denetçisi: "parametre artışının katkısı kanıtlanmadı"): P16'da damıtılmış PETA = damıtılmış 27B (25.920 satır).
  Kapasite ancak bol veride işe yarar mı? Damıtma bunu ucuzlatır: öğretmen havuzun TÜM satırlarını etiketleyebilir.
  Veri: `oynaklik_p17_115200.npz` (md5 926e1f27…; aktarım 115.200 = eğitim 103.680 + doğrulama 11.520, P14'ün 28.800 satırı
  İÇİNDE, `n_egitim` anahtarı; iç test P14/P16 ile AYNI 7.200) · öğretmen `agac_taban_p17_115200.npz` (md5 59c7965e…;
  hgb_tur118, bloklu 5 katlı OOF + 7 gün arındırma) · değerlendirme TAZE C (`oynaklik_test20k_c.npz`, md5 923db03f…; 20.000;
  A, B, iç test ve özgün 2.000 ile kesişmez; İLK kullanım). Öğretmenin C AUC'si (0,7870) ön-kayıttan ÖNCE görüldü (cetvel).
  P17a fizibilite (T4, `olc`, rastgele girdi): bs 256'da TERA 75,9 sn / 13,48 GB, PETA 98,1 sn / 12,04 GB; bs 512 ikisinde de
  OOM → bs 256.
  Reçete P16 ile aynı (geniş yol + damıtma α 0,8, lr'ler aynı, 1 epok, tohum 42, --deterministik 0, expandable_segments);
  TEK fark bs 64 → 256 (adım sayısı yine 405) ve 4 kat veri. Kollar: D17 PETA (`peta_tohum_eski`) · TD17 TERA (`tera_tohum`,
  γ₀ 0,1, ölçek gömmesi 0,02). İki kol AYNI GPU modelinde (BULGU-120-4). Cetveller: T0_C (öğretmen), LR (aynı 103.680 satır),
  TD16 (P16'nın damıtılmış 27B kaydı, 25.920 satır; C olasılıkları kayıttan, T4'te).
  KURAL-P (hüküm): Δ = AUC_C(D17) − AUC_C(TD17) ≥ +0,003 VE eşleştirilmiş %95 alt > 0 → "üst sürüm (104,6 milyar), 4 kat
            aktarım verisinde aynı reçeteli 27B'den daha iyi: parametre artışı bol veride tahmine katkı veriyor (tek tohum)";
            |Δ| < 0,003 → "4 kat aktarım verisinde de parametre katkısı yok"; ≤ −0,003 → "üst sürüm geride"; ≥ +0,003 ama
            alt ≤ 0 → BELIRSIZ (hüküm kurulmaz).
  KURAL-PV (bilgi, TD17 T4'te koşarsa): AUC_C(TD17) − AUC_C(TD16) — 4 kat verinin 27B'ye katkısı (eşleştirilmiş).
  KURAL-PT (bilgi): D17 − T0_C ve TD17 − T0_C; D17 − TD16.
  BEKLENTİ (dürüst): KURAL-P en olası "katkı yok" (havuz katkısı dört ölçümde sıfır; P14'te PETA 4 kat gerçek veriden
  TERA'dan AZ yararlandı); TD17 > TD16 (+0,002 … +0,008); D17 ve TD17 C'de 0,772–0,785.
  YEDEK KURAL (değerlendirme görülmeden uygulanır): PETA'nın gerçek veride ilk 30 adımının medyanı 170 sn'yi aşarsa (405 adım
  > 19 sa, T4'ün 24 saatlik oturumuna sığmaz) koşu durdurulur; iki kol birlikte A100'e taşınır (kullanıcı izniyle) ya da
  aktarım kümesi iki kolda birden 57.600'e (203 adım) indirilir.
EK ÖN-KAYIT — P17b (2026-11-21 ~19:30 UTC; TD17 tohum 42 sonucu görüldükten SONRA, D17'nin hiçbir değerlendirmesi görülmeden):
  TD17'yi AYNI reçeteyle tohum 43 ile tekrar (VM1, T4). Amaç: 27B'nin tohum oynaklığı = KURAL-P'deki farkı yorumlamak için
  gürültü tabanı (denetçi: "tek tohum"). KURAL-P'nin HÜKMÜ DEĞİŞMEZ (ön-kayıtlı kıyas tohum 42'dir; t43 hükmü değiştiremez).
  KURAL-PS (bilgi): AUC_C(TD17 t43) − AUC_C(TD17 t42) (eşleştirilmiş); D17 − TD17 t43 (bilgi, aktarılabilirse eşleştirilmiş).
  OKUMA KURALI: |D17 − TD17| tohum farkından (|t43 − t42|) küçükse rapora "fark 27B'nin tohum oynaklığı mertebesinde"
  cümlesi EKLENİR; KATKI_VAR hükmü ancak D17 hem t42'yi hem t43'ü +0,003 ile geçerse "iki tohuma karşı" diye nitelenir.
  P17 SONUCU (2026-11-21/22, iki Colab Tesla T4, tohum 42; `~/nihai_hist/tur120/p17.json`): KURAL-P → KATKI_YOK.
    C AUC: D17 PETA 0,7806 · TD17 TERA 0,7796 · TD17 t43 0,7801 · TD16 0,7745 · T0 0,7870 · LR 0,7624.
    D17 − TD17 = +0,0010 [+0,0004, +0,0016] (eşleştirilmiş önyükleme, 2.000 tekrar): aralık 0'ı dışlıyor ama fark
    ön-kayıtlı +0,003 eşiğinin üçte biri → "4 kat aktarım verisinde de parametre katkısı yok". Tohum 43'e karşı:
    D17 − TD17 t43 = +0,0005 [−0,0009, +0,0018] (0'ı kapsıyor). KURAL-PS: t43 − t42 = +0,0005 [−0,0009, +0,0019].
    Okuma kuralının cümlesi EKLENMEDİ (|D17 − TD17| 0,0010 > tohum farkı 0,0005); 27B'nin iki tohumunun ortalamasına
    karşı fark +0,0007. KURAL-PV: TD17 − TD16 = +0,0051 [+0,0035, +0,0066] → 4 kat aktarım verisi 27B'ye katkı veriyor.
    KURAL-PT: D17 − T0 −0,0064 [−0,0085, −0,0043] · TD17 − T0 −0,0074 [−0,0094, −0,0053] · D17 − TD16 +0,0061
    [+0,0044, +0,0077]; öğrencinin öğretmene açığı TD16'nın −0,0125'inden TD17'nin −0,0074'üne indi (≈%40).
    Ham BSS (C): D17 +%21,3 · TD17 +%20,4 · t43 +%21,2 (Platt +%21,7 · +%21,5 · +%21,5). İç test (7.200): D17 0,7712 ·
    TD17 0,7712 · t43 0,7702. Adım T4'te D17 149 sn ↔ TD17 51 sn (2,9×); kayıt 4,1 ↔ 1,23 GB. Üç beklenti de tuttu.
    Denetim: ortak kolların C AUC'si beş kıyasta birebir aynı (fark 0); TD17/TD16/TD17t43 C olasılıkları VM1'den VM2'ye
    base64 ile md5 denetimli aktarıldı → D17 − TD17 ve D17 − TD17 t43 EŞLEŞTİRİLMİŞ (P16'daki sapma tekrarlanmadı).

SONUÇLAR — P10, P11, P12 (2026-11-14; ayrıntı raporda §3.10–§3.12; sayılar ~/nihai_hist/tur120/p10|p11|p12.json):
  P10 (T4, lr_lora 1e-3): D `peta_tohum` AUC 0,7390 (A 0,7125) · E `tera_tohum2` 0,7507 (C 0,7366).
    KURAL-D1 GEÇTİ (+0,0265) → tam genişlik reçetesi lr_lora 1e-3 (`LR_LORA_TAM`). KURAL-D2 GEÇMEDİ (B'nin 0,016 gerisinde).
    Ham BSS iyileşmedi (PETA +%6,9 → +%2,3); Platt sonrası iyileşti (+%9,6 → +%14,6).
  P11 (T4, uyarlayici="eski"): F `tera_tohum2_eski` t42 0,7544 · G `peta_tohum_eski` t42 0,7558 · H `tera_tohum` t43 0,7536 ·
    I `tera_tohum2_eski` t43 0,7522.
    KURAL-F1 GEÇTİ (F − C = +0,018) · KURAL-F2 GEÇTİ (|0,7533 − 0,7544| = 0,001) → önerilen kip "eski" (`ONERILEN_KIP`) ·
    KURAL-G GEÇTİ (G − B = +0,001; aynı test kümesinde üçüncü deneme). Tohum yayılımı |B − H| = 0,0014.
  P12 (A100, 3 epok): L `tera_tohum` 0,7543 → 0,7599 → 0,7654 · M `peta_tohum_eski` 0,7567 → 0,7605 → 0,7660 · N (tohum 43,
    1 epok) 0,7534. KURAL-M1: geri kalmıyor (+0,0006), "daha iyi" DEĞİL · KURAL-M2: değişmiyor (eski kipte kapanacak gerilik
    yoktu; ilk tasarımın 3 epokluk koşusu yapılmadı). Adım A100'de 27B 4,6 sn, PETA 7 → 17 sn; tepe VRAM T4 ile aynı.
  HÜKÜM: P9'daki gerilik havuzdan değil, bu turun getirdiği UYARLAYICI DÜZENİNDEN ("cikis") ve adım büyüklüğündendi. Eski
  düzenle PETA 27B'ye EŞİT tahmin ediyor (1 epok, 3 epok, iki tohum); DAHA İYİ DEĞİL — farklar (≤ 0,002) test kümesinin
  örnekleme hatasının (≈ 0,012) çok altında. PETA'nın ham olasılıkları 27B'ninkinden kötü kalibre; Platt sonrası eşit.
  BULGU-120-4: eski yerleşimin (Tur-117b) başlangıç çıktısı aynı tohumla T4'te AUC 0,568, A100'de 0,633 → tabanı GPU modeline
  bağlı (taban CUDA'da kurulur); tohumlu-2'ninki A100'de T4 ile aynı (0,3339 ↔ 0,3340). Doğrudan denetim (T4 ↔ L4, aynı
  paket, tohum 42): eski yerleşimin `taban_parmak_izi` T4'te 9,797999, L4'te 0,61484 — AYRI taban; oysa CUDA üretecinden 4 sayı
  iki kartta aynı (fark büyük tensör doldurmada çıkıyor; hangi çağrıda olduğu ayrıştırılmadı). Tohumlu-2 üreteci CUDA'da T4 = L4 =
  CPU = 140,849460815 (testteki altın değer).

Kullanım: python -m research.tur120_peta --asama sayim|uretec|ogren|tam|kopya|defter|rapor
Colab tarafı: python -m research.tur117_colab --asama kosu --yapi peta_tohum ... (defter: research/colab_tur120_peta.ipynb)
Ara sonuçlar ~/nihai_hist/tur120/, karne data/tur120_peta_karne.json.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from nihai.ai import neural  # noqa: E402
from nihai.console import ensure_utf8_stdout  # noqa: E402

torch = neural.torch
nn = neural.nn
OUT = Path.home() / "nihai_hist" / "tur120"
KARNE = REPO / "data" / "tur120_peta_karne.json"
DEFTER = REPO / "research" / "colab_tur120_peta.ipynb"

TIER = "quant_transformer_peta"
RANK = 4
PARCA_UZMAN = 64            # bir parçada en çok uzman: tabanı AYNI ANDA bellekte duran uzman sayısının tavanı
PARCA_SATIR = 1 << 16       # bir parçada en çok dolgulu satır (uzman × kapasite)
LR_LORA_ADAYLAR: tuple[float, ...] = (1e-3, 4e-3)
# P10 KURAL-D1 (2026-11-14, T4, tam ölçek, tek tohum): PETA'da lr_lora 1e-3, P4(a)'nın dar modelde seçtiği 4e-3'e karşı AUC'yi
# +0,0265 artırdı (0,7125 → 0,7390) → ön-kayıtlı kural gereği TAM GENİŞLİKTE (d ≥ 2048) reçetenin lr_lora'sı 1e-3'tür. Dar
# kopyalarda P4(a)'nın seçimi geçerli kalır (orada uzman başına atama boldur). Kod sabitidir: karne dosyası yeniden
# üretildiğinde (ör. ~/nihai_hist yokken) reçete sessizce 4e-3'e dönmesin.
LR_LORA_TAM: float = 1e-3
TAM_GENISLIK: int = 2048
# P13 geniş yolunun lr'si (fan_in = özellik sayısı, genişlikten bağımsız). Seçim: geniş yol TEK BAŞINA, döngünün kendi
# optimizatörüyle (`_FactoredAbs`, toplu iş 64, sapma AdamW 1e-3), aday {1e-3, 3e-3, 1e-2, 3e-2, 1e-1}; ölçüt 3. epok
# DOĞRULAMA AUC'si (satır 7.200–8.000): 0,7679 · 0,7782 · 0,7813 · 0,7790 · 0,7616 → 1e-2. Test bu seçimde kullanılmadı.
LR_GENIS: float = 1e-2
SECIM_TOHUMLAR, KAPI_TOHUMLAR = (71, 72, 73), (74, 75, 76)
KOPYA_TOHUMLAR = (42, 43, 44)
# Uyarlayıcı (düşük ranklı yan yol) düzeni:
#   "cikis" — Tur-120'nin ilk tasarımı: her tensörde girdi izdüşümü A sabit (ölçek 1/√fan_in), çıkış çarpanı B eğitilir.
#   "eski"  — Tur-117b'nin düzeni, yan yol olarak: uzmanlarda girdi izdüşümü sabit (varyans 1/r), çıkış eğitilir; dikkat ve
#             paylaşımlı uzmanda GİRDİ tarafı eğitilir (d → r), çıkış tarafı sabit rastgeledir (r → çıkış, varyans 1/r); q/k/v
#             tek uyarlayıcıyı paylaşır. Eğitilen çarpanlar gizli matris lr'sini (`--lr`) alır, `--lr-lora` verilmez.
#   P9'da "cikis" tam ölçekte eski yerleşimin gerisinde kaldı; "eski" kip, farkın uyarlayıcı tasarımından gelip gelmediğini
#   taşınabilir üreteç / yan yol / parçalı gönderim AYNI kalırken sınamak için eklendi (P11).
UYARLAYICILAR: tuple[str, ...] = ("cikis", "eski")
# Tohumlu-2'nin ÖNERİLEN uyarlayıcı kipi = defterin kurduğu yapı (`defter_yapisi`). P11 KURAL-F2 (2026-11-14, T4, tam ölçek,
# tohum 42 + 43): |ort(F, I) − ort(B, H)| = |0,7533 − 0,7544| = 0,001 ≤ 0,010 → ön-kayıtlı kural gereği "eski". Aynı kipte PETA
# 27B'ye yetişti (G 0,7558 ↔ B 0,7551; "cikis" kipinde en iyi 0,7390). Kod sabitidir (bir koşunun yazdığı dosyadan OKUNMAZ).
ONERILEN_KIP: str = "eski"
# Defterin "Ölçülen" paragrafı: P8–P12'nin özeti (ayrıntı docs/TUR120_RAPORU_2026-11-13.md). Yeni koşu eklenirse ELLE güncellenir.
DEFTER_OLCUM: str = (
    "adım süresi T4'te 40 → 74 sn, A100'de 7 → 17 sn (eğitim ilerledikçe büyür); tepe VRAM 8,5 GB; kayıt 4,1 GB. Test AUC "
    "(tohum 42): 1 epokta 0,756 (27B: 0,755), 3 epokta 0,766 (27B: 0,765); tohum 43, 1 epok: 0,753 (27B: 0,754). Yani 27B'den "
    "geri kalmıyor, ÜSTÜN de DEĞİL (farklar örnekleme hatasının, ≈0,012, çok altında). Ham olasılıkları 27B'ninkinden kötü ve "
    "koşudan koşuya oynak kalibre (ham BSS +%4 … +%16); Platt sonrası eşit (+%17–19) → olasılığı KALİBRE ederek kullanın.")
KURAL_GERI, KURAL_USTUN, KURAL_TOHUM = -0.010, 0.010, 2
P5_EGITILEBILIR, P5_KAYIT_GB, P6_BELLEK_GB = 0.70e9, 7.5, 12.0

MINI: dict[str, Any] = dict(d_model=64, n_blocks=4, n_heads=4, expert_ffn=32, n_routed=128, top_k=8, shared_ffn=64,
                            fusion_hidden=128)
TANI: dict[str, Any] = dict(d_model=384, n_blocks=8, n_heads=4, expert_ffn=32, n_routed=1024, top_k=8, shared_ffn=768,
                            fusion_hidden=768)

# --------------------------------------------------------------------------- anahtarlı sayaç üreteci
_M32, _M64 = 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF
_C1, _C2, _C3 = 0x7FEB352D, 0x846CA68B, 0x9E3779B1     # tek sayılar (32-bit çarpımsal karıştırıcılar)

# Akış kimlikleri (anahtar yolunun üçüncü öğesi). Sıra SÖZLEŞMEDİR: değişirse bütün tabanlar değişir.
(T_DIKKAT_GIR, T_DIKKAT_CIK, T_PAY_KAPI, T_PAY_YUKARI, T_PAY_ASAGI, T_A_Q, T_A_K, T_A_V, T_A_O, T_A_PKAPI, T_A_PYUKARI,
 T_A_PASAGI, T_UZ_KAPI, T_UZ_YUKARI, T_UZ_ASAGI, T_UZA_KAPI, T_UZA_YUKARI, T_UZA_ASAGI, T_I_YON, T_I_BKAPI, T_I_BYUKARI,
 T_I_BASAGI, T_I_PBKAPI, T_I_PBYUKARI, T_I_PBASAGI, T_MASKE) = range(26)
_UZMAN_AKISLARI: tuple[tuple[str, int], ...] = (("kapi", T_UZ_KAPI), ("yukari", T_UZ_YUKARI), ("asagi", T_UZ_ASAGI),
                                               ("akapi", T_UZA_KAPI), ("ayukari", T_UZA_YUKARI), ("aasagi", T_UZA_ASAGI))


def _i32(v: int) -> int:
    """İşaretsiz 32-bit → torch int32'nin beklediği işaretli değer."""
    v &= _M32
    return v - (1 << 32) if v >= (1 << 31) else v


def _sm64(z: int) -> int:
    z = (z + 0x9E3779B97F4A7C15) & _M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return z ^ (z >> 31)


def anahtar(tohum: int, *yol: int) -> tuple[int, int]:
    """(tohum, yol…) → iki bağımsız 32-bit anahtar (SplitMix64 zinciri; saf Python, her platformda aynı)."""
    z = _sm64(int(tohum) & _M64)
    for v in yol:
        z = _sm64(z ^ (((int(v) + 1) * 0xD6E8FEB86659FD93) & _M64))
    return z & _M32, (z >> 32) & _M32


def karistir_py(i: int, k1: int, k2: int) -> int:
    """`_karistir`in saf Python başvurusu (işaretsiz 32-bit). Testler tensör yolunu bununla BİT-DENK sınar."""
    x = (i ^ k1) & _M32
    x = (x * _C1) & _M32
    x ^= x >> 15
    x ^= k2
    x = (x * _C2) & _M32
    x ^= x >> 16
    x = (x * _C3) & _M32
    x ^= x >> 15
    return x


def _karistir(x: Any, k2: Any) -> Any:
    """(sayaç ^ k1) tutan int32 tensörü YERİNDE karıştırır. `>>` işaretli tensörde aritmetiktir; maskeyle mantıksal
    kaydırmaya çevrilir. int32 çarpımı taşmada sarar (CPU ve CUDA'da aynı; P1 Python başvurusuyla kilitler)."""
    x.mul_(_i32(_C1))
    t = torch.bitwise_right_shift(x, 15)
    t.bitwise_and_(0x1FFFF)
    x.bitwise_xor_(t)
    x.bitwise_xor_(k2)
    x.mul_(_i32(_C2))
    torch.bitwise_right_shift(x, 16, out=t)
    t.bitwise_and_(0xFFFF)
    x.bitwise_xor_(t)
    x.mul_(_i32(_C3))
    torch.bitwise_right_shift(x, 15, out=t)
    t.bitwise_and_(0x1FFFF)
    x.bitwise_xor_(t)
    return x


def tamsayi_uret(anh: Any, n: int, dev: Any) -> Any:
    """Akış başına `n` adet int32 (düzgün, [−2³¹, 2³¹)). `anh`: (k1, k2) çifti → şekil (n,); ya da (c, 2) int32 tensörü
    (akış başına bir satır) → şekil (c, n)."""
    idx = torch.arange(int(n), dtype=torch.int32, device=dev)
    if isinstance(anh, tuple):
        return _karistir(torch.bitwise_xor(idx, _i32(anh[0])), _i32(anh[1]))
    a = anh.to(dev)
    return _karistir(torch.bitwise_xor(idx.unsqueeze(0), a[:, :1]), a[:, 1:2])


def uret(anh: Any, n: int, sinir: float, dev: Any) -> Any:
    """Düzgün dağılımlı float32, KAPALI aralık [−sinir, sinir]. Tek kayan nokta işlemi int32 → float32 dönüşümü + bir
    çarpımdır (IEEE'de tek biçimde yuvarlanır) → aygıttan bağımsız BİT-DENK. Üst uç dahildir: float32'nin 24 bitlik
    kesri en büyük 64 tamsayıyı (2³¹−64 … 2³¹−1) 2³¹'e yuvarlar → değer TAM +sinir olur (olasılık ≈1,5e-8/sayı; tam
    PETA'da ≈1.500 ağırlık). Sayısal etkisi yoktur; dönüşüm BİLEREK kırpılmadı (kırpmak tabanı değiştirirdi)."""
    w = tamsayi_uret(anh, n, dev).to(torch.float32)
    w.mul_(float(sinir) * 2.0 ** -31)
    return w


def parmak_izi(tohum: int, n_blok: int) -> float:
    """Tabanın tanığı: her bloğun 0. uzmanının kapı akışından 4.096 sayının toplamı (CPU'da, her yerde aynı)."""
    cpu = torch.device("cpu")
    return round(sum(float(uret(anahtar(tohum, b, T_UZ_KAPI, 0), 4096, 1.0, cpu).double().sum())
                     for b in range(int(n_blok))), 9)


# --------------------------------------------------------------------------- blok ayarı ve şekiller
def blok_ayari(tier: str, ov: dict[str, Any]) -> dict[str, Any]:
    """Sınıfın kurucu varsayılanları + geçersiz kılmalar → tohumlu-2 bloğunun ihtiyaç duyduğu sayılar."""
    from research.tur117_colab import _kurucu

    k = _kurucu(tier, ov)
    if str(k.get("router_balance", "loss")) != "loss":
        raise ValueError("tohumlu-2 yerleşimi yalnız router_balance='loss' destekler")
    a = {"d": int(k["d_model"]), "bas": int(k["n_heads"]), "h": int(k["expert_ffn"]), "E": int(k["n_routed"]),
         "k": int(k["top_k"]), "hs": int(k["shared_ffn"]), "dropout": float(k["dropout"]),
         "dpm": float(k["drop_path_max"]), "n_blok": int(k["n_blocks"]),
         "gamma": float(k.get("layerscale_init", neural._XL_LAYERSCALE_INIT))}
    if a["d"] % a["bas"]:
        raise ValueError("d_model, n_heads'e bölünmeli")
    return a


def sekiller(a: dict[str, Any], rank: int = RANK, uyarlayici: str = "cikis") -> dict[str, tuple[int, ...]]:
    """Bir bloğun EĞİTİLEN tensörleri (ad → şekil) — kurucu ile sayımın TEK kaynağı."""
    if uyarlayici not in UYARLAYICILAR:
        raise ValueError(f"uyarlayici {UYARLAYICILAR} olmalı — {uyarlayici!r}")
    d, h, e, hs, r = a["d"], a["h"], a["E"], a["hs"], int(rank)
    if uyarlayici == "eski":       # dikkat + paylaşımlı uzman: eğitilen çarpan GİRDİ tarafında (girdi, r)
        dikkat: dict[str, tuple[int, ...]] = {"lora_gir": (d, r), "lora_cik": (d, r)}
        pay: dict[str, tuple[int, ...]] = {"lora_pkapi": (d, r), "lora_pyukari": (d, r), "lora_pasagi": (hs, r)}
    else:
        dikkat = {"lora_q": (r, d), "lora_k": (r, d), "lora_v": (r, d), "lora_o": (r, d)}
        pay = {"lora_pkapi": (r, hs), "lora_pyukari": (r, hs), "lora_pasagi": (r, d)}
    return {
        "norm1_w": (d,), "norm2_w": (d,), "ls1_gamma": (d,), "ls2_gamma": (d,),
        "dikkat_gir_sapma": (3 * d,), "dikkat_cik_sapma": (d,),
        **dikkat,
        "pay_sapma_kapi": (hs,), "pay_sapma_yukari": (hs,), "pay_sapma_asagi": (d,),
        **pay,
        "yon_w": (e, d),
        "b_gate": (e, h), "b_up": (e, h), "b_down": (e, d),
        "lora_kapi": (e, r, h), "lora_yukari": (e, r, h), "lora_asagi": (e, r, d),
    }


def taban_sekilleri(a: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """Bir bloğun HİÇ SAKLANMAYAN (tohumdan üretilen) taban tensörleri."""
    d, h, e, hs = a["d"], a["h"], a["E"], a["hs"]
    return {"dikkat_gir": (3 * d, d), "dikkat_cik": (d, d), "pay_kapi": (hs, d), "pay_yukari": (hs, d),
            "pay_asagi": (d, hs), "uz_kapi": (e, d, h), "uz_yukari": (e, d, h), "uz_asagi": (e, h, d)}


class _Plan:
    """Bir bloğun gönderim planı: sıralı atamalar + yüke göre azalan sıralı uzman parçaları."""

    __slots__ = ("tok", "kpos", "pos", "e_sirali", "yerel", "parcalar", "uz_t", "sec", "aktif", "atama")
    tok: Any
    kpos: Any
    pos: Any
    e_sirali: Any
    yerel: Any
    parcalar: list[tuple[list[int], int]]
    uz_t: list[Any]
    sec: list[Any]
    aktif: int
    atama: int


def gonderim_plani(top_i: Any, n_uzman: int, parca_uzman: int = PARCA_UZMAN, parca_satir: int = PARCA_SATIR) -> _Plan:
    """Atamaları uzmana göre sıralar, yük alan uzmanları parçalara böler.

    Parça kuralı: uzmanlar yüke göre azalan sırada; bir parçanın kapasitesi İLK uzmanının yüküdür ve parçaya yükü
    kapasitenin yarısından az olmayan uzmanlar girer (dolgu ≤ 2× atama), en çok `parca_uzman` uzman ve `parca_satir`
    dolgulu satır. Yük almayan uzman hiçbir parçaya girmez → tabanı üretilmez."""
    p = _Plan()
    k = int(top_i.shape[1])
    dev = top_i.device
    duz = top_i.reshape(-1)
    p.atama = int(duz.numel())
    sira = torch.argsort(duz, stable=True)
    say_t = torch.bincount(duz, minlength=int(n_uzman))
    say = say_t.tolist()                                        # TEK eşitleme
    p.tok = torch.div(sira, k, rounding_mode="floor")
    p.kpos = sira - p.tok * k
    p.e_sirali = duz[sira]
    bas = torch.cumsum(say_t, 0) - say_t
    p.pos = torch.arange(p.atama, device=dev) - bas[p.e_sirali]
    aktif = sorted((e for e in range(int(n_uzman)) if say[e] > 0), key=lambda e: (-say[e], e))
    p.aktif = len(aktif)
    p.parcalar = []
    i = 0
    while i < len(aktif):
        kap = say[aktif[i]]
        j = i + 1
        while (j < len(aktif) and j - i < parca_uzman and (j - i + 1) * kap <= parca_satir
               and 2 * say[aktif[j]] >= kap):
            j += 1
        p.parcalar.append((aktif[i:j], kap))
        i = j
    parca_no = [-1] * int(n_uzman)
    yerel = [0] * int(n_uzman)
    for no, (uz, _) in enumerate(p.parcalar):
        for y, e in enumerate(uz):
            parca_no[e], yerel[e] = no, y
    p.yerel = torch.tensor(yerel, dtype=torch.long, device=dev)
    p.uz_t = [torch.tensor(uz, dtype=torch.long, device=dev) for uz, _ in p.parcalar]
    no_sirali = torch.tensor(parca_no, dtype=torch.long, device=dev)[p.e_sirali]
    sira2 = torch.argsort(no_sirali, stable=True)
    boy = [sum(say[e] for e in uz) for uz, _ in p.parcalar]
    p.sec = list(torch.split(sira2, boy)) if boy else []
    return p


if neural.TORCH_AVAILABLE:
    F = nn.functional

    class _UzmanGonderim(torch.autograd.Function):
        """Uzman gönderimi: ileri geçişte taban parça parça üretilir ve bırakılır; geri geçişte YENİDEN üretilir.

        Autograd'ın varsayılanı sabit işleneni (W0) geri geçiş için saklamaktır; o zaman bir bloğun bütün aktif
        uzmanlarının tabanı aynı anda bellekte durur (tam PETA'da 1024 × 3,15 M × 4 bayt = 12,9 GB). Bu işlev yalnız
        girdileri saklar. `onbellek` verilirse ileri hesap atlanır (gradyan noktalamasının yeniden hesabı)."""

        @staticmethod
        def forward(ctx: Any, flat: Any, top_p: Any, bg: Any, bu: Any, bd: Any, lg: Any, lu: Any, ld: Any,
                    plan: Any, blok: Any, tohum_d: int, onbellek: Any) -> Any:
            ctx.plan, ctx.blok, ctx.tohum_d = plan, blok, int(tohum_d)
            ctx.save_for_backward(flat, top_p, bg, bu, bd, lg, lu, ld)
            if onbellek is not None:
                return onbellek.clone()
            return blok._gonder(flat, top_p, bg, bu, bd, lg, lu, ld, plan, int(tohum_d), None)[0]

        @staticmethod
        def backward(ctx: Any, g_cikti: Any) -> Any:
            g = ctx.blok._gonder(*ctx.saved_tensors, ctx.plan, ctx.tohum_d, g_cikti)
            return (*g, None, None, None, None)

    class TohumBlok2(nn.Module):
        """PETA/TERA ailesinin tek bloğu, tohumlu-2 yerleşiminde. `_TransformerBlockMoEXL` ile AYNI fonksiyon ailesi
        (RMSNorm → çok başlı dikkat → LayerScale → DropPath; RMSNorm → paylaşımlı SwiGLU + yönlendirilen gruplu SwiGLU
        uzmanları → LayerScale → DropPath). Fark yerleşimdedir: büyük matrisler saklanmaz (`uret`), üstlerine yan yoldan
        (x·A)·B eklenir; küçük tensörler (norm, γ, sapmalar, yönlendirici) tam eğitilir."""

        # Yalnız ANNOTATION (değer atanmaz): parametreler `register_parameter` ile kurulur; mypy'a tiplerini söyler.
        norm1_w: Any
        norm2_w: Any
        ls1_gamma: Any
        ls2_gamma: Any
        dikkat_gir_sapma: Any
        dikkat_cik_sapma: Any
        lora_q: Any
        lora_k: Any
        lora_v: Any
        lora_o: Any
        lora_gir: Any
        lora_cik: Any
        pay_sapma_kapi: Any
        pay_sapma_yukari: Any
        pay_sapma_asagi: Any
        lora_pkapi: Any
        lora_pyukari: Any
        lora_pasagi: Any
        yon_w: Any
        b_gate: Any
        b_up: Any
        b_down: Any
        lora_kapi: Any
        lora_yukari: Any
        lora_asagi: Any

        def __init__(self, a: dict[str, Any], tohum: int, blok: int, dp: float, rank: int = RANK,
                     uyarlayici: str = "cikis") -> None:
            super().__init__()
            if uyarlayici not in UYARLAYICILAR:
                raise ValueError(f"uyarlayici {UYARLAYICILAR} olmalı — {uyarlayici!r}")
            self.uyarlayici = str(uyarlayici)
            self.a = SimpleNamespace(**a)
            self.tohum, self.blok, self.dp, self.rank = int(tohum), int(blok), float(dp), int(rank)
            self.parca_uzman, self.parca_satir = PARCA_UZMAN, PARCA_SATIR
            cpu = torch.device("cpu")
            d, h, e, hs = a["d"], a["h"], a["E"], a["hs"]
            ilk: dict[str, tuple[int, float]] = {
                "yon_w": (T_I_YON, 0.02 * math.sqrt(3.0)),             # std 0,02 (neural: normal; burada düzgün)
                "b_gate": (T_I_BKAPI, 1 / math.sqrt(d)), "b_up": (T_I_BYUKARI, 1 / math.sqrt(d)),
                "b_down": (T_I_BASAGI, 1 / math.sqrt(h)),
                "pay_sapma_kapi": (T_I_PBKAPI, 1 / math.sqrt(d)), "pay_sapma_yukari": (T_I_PBYUKARI, 1 / math.sqrt(d)),
                "pay_sapma_asagi": (T_I_PBASAGI, 1 / math.sqrt(hs))}
            for ad, sekil in sekiller(a, rank, self.uyarlayici).items():
                if ad in ilk:
                    v = uret(anahtar(self.tohum, self.blok, ilk[ad][0], 0), math.prod(sekil), ilk[ad][1], cpu).view(sekil)
                elif ad.startswith("norm"):
                    v = torch.ones(sekil)
                elif ad.endswith("gamma"):
                    v = torch.full(sekil, float(a["gamma"]))
                else:                                                   # dikkat sapmaları ve bütün B çarpanları: 0
                    v = torch.zeros(sekil)
                self.register_parameter(ad, nn.Parameter(v))
            for ad, tid in _UZMAN_AKISLARI:
                tablo = [[_i32(k) for k in anahtar(self.tohum, self.blok, tid, u)] for u in range(e)]
                self.register_buffer("anh_" + ad, torch.tensor(tablo, dtype=torch.int32), persistent=False)
            self.ffn: Any = SimpleNamespace(balance_loss=None, z_loss=None)
            self._onb: dict[str, Any] | None = None
            self._tekrar = False                   # son `_uzmanlar` çağrısı önbellekten mi karşılandı (yeniden hesap)
            self.sayac: dict[str, int] = {"uretilen": 0, "aktif": 0, "parca": 0, "cagri": 0, "onbellek": 0}

        # ---- üretim
        def _w(self, tid: int, sekil: tuple[int, ...], sinir: float, x: Any) -> Any:
            n = math.prod(sekil)
            self.sayac["uretilen"] += n
            return uret(anahtar(self.tohum, self.blok, tid, 0), n, sinir, x.device).view(sekil).to(x.dtype)

        def _wu(self, ad: str, uz_t: Any, sekil: tuple[int, ...], sinir: float, x: Any) -> Any:
            n = math.prod(sekil)
            self.sayac["uretilen"] += int(uz_t.numel()) * n
            anh = getattr(self, "anh_" + ad).index_select(0, uz_t)
            return uret(anh, n, sinir, x.device).view(int(uz_t.numel()), *sekil).to(x.dtype)

        def _maske(self, tohum_d: int, parca: int, hangi: int, sekil: tuple[int, ...], x: Any) -> Any:
            p = float(self.a.dropout)
            ham = tamsayi_uret(anahtar(tohum_d, self.blok, T_MASKE, parca, hangi), math.prod(sekil), x.device)
            return (ham >= int(p * 2 ** 32) - 2 ** 31).to(x.dtype).view(sekil) / (1.0 - p)

        def _surum(self) -> int:
            return sum(int(getattr(self, ad)._version) for ad in ("b_gate", "b_up", "b_down", "lora_kapi", "lora_yukari",
                                                                  "lora_asagi", "yon_w"))

        def train(self, mode: bool = True) -> TohumBlok2:
            self._onb = None                       # kip değişiminde bayat önbellek kalmasın
            return super().train(mode)

        # ---- katmanlar
        @staticmethod
        def _rms(x: Any, w: Any) -> Any:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w

        def _dp(self, x: Any) -> Any:
            if self.dp <= 0.0 or not self.training:
                return x
            tut = 1.0 - self.dp
            maske = torch.empty((x.shape[0],) + (1,) * (x.ndim - 1), dtype=x.dtype, device=x.device).bernoulli_(tut)
            return x * maske / tut

        def _dikkat(self, hx: Any) -> Any:
            a, r = self.a, self.rank
            b, t, d = hx.shape
            eski = self.uyarlayici == "eski"
            sa = math.sqrt(3.0 / d)                                     # A: varyans 1/d → (x·A) birim RMS girdide O(1)
            su = math.sqrt(3.0 / r)                                     # eski kip: sabit çarpanın varyansı 1/r
            qkv = F.linear(hx, self._w(T_DIKKAT_GIR, (3 * d, d), math.sqrt(6.0 / (4 * d)), hx), self.dikkat_gir_sapma)
            if eski:                                                    # girdi tarafı eğitilir; q/k/v tek uyarlayıcı
                qkv = qkv + (hx @ self.lora_gir) @ self._w(T_A_Q, (r, 3 * d), su, hx)
            q, k, v = qkv.split(d, dim=-1)
            if not eski:
                q = q + (hx @ self._w(T_A_Q, (d, r), sa, hx)) @ self.lora_q
                k = k + (hx @ self._w(T_A_K, (d, r), sa, hx)) @ self.lora_k
                v = v + (hx @ self._w(T_A_V, (d, r), sa, hx)) @ self.lora_v

            def kafa(z: Any) -> Any:
                return z.reshape(b, t, a.bas, d // a.bas).transpose(1, 2)

            o = F.scaled_dot_product_attention(kafa(q), kafa(k), kafa(v),
                                               dropout_p=a.dropout if self.training else 0.0)
            o = o.transpose(1, 2).reshape(b, t, d)
            cik = F.linear(o, self._w(T_DIKKAT_CIK, (d, d), 1 / math.sqrt(d), hx), self.dikkat_cik_sapma)
            if eski:
                return cik + (o @ self.lora_cik) @ self._w(T_A_O, (r, d), su, hx)
            return cik + (o @ self._w(T_A_O, (d, r), sa, hx)) @ self.lora_o

        def _yan(self, x: Any, tid: int, lora: str, n_gir: int, n_cik: int, s_gir: float) -> Any:
            """Paylaşımlı uzmanın yan yolu. "cikis": (x·A_sabit)·B_eğitilen; "eski": (x·V_eğitilen)·U_sabit."""
            r = self.rank
            if self.uyarlayici == "eski":
                return (x @ getattr(self, lora)) @ self._w(tid, (r, n_cik), math.sqrt(3.0 / r), x)
            return (x @ self._w(tid, (n_gir, r), s_gir, x)) @ getattr(self, lora)

        def _paylasimli(self, flat: Any) -> Any:
            a = self.a
            d, hs = a.d, a.hs
            sd, sh, sa, sah = 1 / math.sqrt(d), 1 / math.sqrt(hs), math.sqrt(3.0 / d), math.sqrt(3.0 / hs)
            g = (F.linear(flat, self._w(T_PAY_KAPI, (hs, d), sd, flat), self.pay_sapma_kapi)
                 + self._yan(flat, T_A_PKAPI, "lora_pkapi", d, hs, sa))
            u = (F.linear(flat, self._w(T_PAY_YUKARI, (hs, d), sd, flat), self.pay_sapma_yukari)
                 + self._yan(flat, T_A_PYUKARI, "lora_pyukari", d, hs, sa))
            orta = F.dropout(F.silu(g) * u, a.dropout, self.training)
            y = (F.linear(orta, self._w(T_PAY_ASAGI, (d, hs), sh, flat), self.pay_sapma_asagi)
                 + self._yan(orta, T_A_PASAGI, "lora_pasagi", hs, d, sah))
            return F.dropout(y, a.dropout, self.training)

        def _parca_ileri(self, buf: Any, bg: Any, bu: Any, bd: Any, lg: Any, lu: Any, ld: Any, uz_t: Any,
                         parca: int, tohum_d: int) -> Any:
            """Bir parçanın gruplu SwiGLU'su: `(uzman, kapasite, d)` tamponu, taban + yan yol."""
            a, r = self.a, self.rank
            d, h = a.d, a.h
            sd, sh, sa, sah = 1 / math.sqrt(d), 1 / math.sqrt(h), math.sqrt(3.0 / d), math.sqrt(3.0 / h)
            if self.uyarlayici == "eski":                               # sabit girdi izdüşümü: varyans 1/r (Tur-117b)
                sa = sah = math.sqrt(3.0 / r)
            g = torch.baddbmm(bg.unsqueeze(1), buf, self._wu("kapi", uz_t, (d, h), sd, buf))
            g = g + torch.bmm(torch.bmm(buf, self._wu("akapi", uz_t, (d, r), sa, buf)), lg)
            u = torch.baddbmm(bu.unsqueeze(1), buf, self._wu("yukari", uz_t, (d, h), sd, buf))
            u = u + torch.bmm(torch.bmm(buf, self._wu("ayukari", uz_t, (d, r), sa, buf)), lu)
            orta = F.silu(g) * u
            if tohum_d >= 0:
                orta = orta * self._maske(tohum_d, parca, 1, tuple(orta.shape), buf)
            y = torch.baddbmm(bd.unsqueeze(1), orta, self._wu("asagi", uz_t, (h, d), sh, buf))
            y = y + torch.bmm(torch.bmm(orta, self._wu("aasagi", uz_t, (h, r), sah, buf)), ld)
            if tohum_d >= 0:
                y = y * self._maske(tohum_d, parca, 2, tuple(y.shape), buf)
            return y

        def _gonder(self, flat: Any, top_p: Any, bg: Any, bu: Any, bd: Any, lg: Any, lu: Any, ld: Any, plan: Any,
                    tohum_d: int, g_cikti: Any) -> tuple[Any, ...]:
            """`g_cikti` None → ileri (uzman çıktısı (N, d)); değilse geri (sekiz girdinin gradyanı). İki yön AYNI plan,
            AYNI taban, AYNI maskeyle çalışır. Uzman hesabı her zaman fp32'dir (autocast kapalı)."""
            geri = g_cikti is not None
            with torch.autocast(flat.device.type, enabled=False):
                x = flat.float() if flat.dtype in (torch.bfloat16, torch.float16) else flat
                if geri:
                    go = g_cikti.to(x.dtype)
                    g_flat, g_p = torch.zeros_like(x), torch.zeros_like(top_p, dtype=x.dtype)
                    gs = [torch.zeros_like(t) for t in (bg, bu, bd, lg, lu, ld)]
                else:
                    out = torch.zeros_like(x)
                for no, (uz, kap) in enumerate(plan.parcalar):
                    sec, uz_t = plan.sec[no], plan.uz_t[no]
                    e_yer, p_yer = plan.yerel[plan.e_sirali[sec]], plan.pos[sec]
                    tok, kp = plan.tok[sec], plan.kpos[sec]
                    buf = x.new_zeros((len(uz), kap, x.shape[-1]))
                    buf[e_yer, p_yer] = x[tok]
                    ps = top_p[tok, kp].to(x.dtype)
                    y0, y1, y2, y3, y4, y5 = (t.index_select(0, uz_t) for t in (bg, bu, bd, lg, lu, ld))
                    if not geri:
                        ys = self._parca_ileri(buf, y0, y1, y2, y3, y4, y5, uz_t, no, tohum_d)[e_yer, p_yer]
                        out.index_add_(0, tok, ys * ps.unsqueeze(-1))
                        continue
                    with torch.enable_grad():
                        yaprak = [t.detach().requires_grad_(True) for t in (buf, y0, y1, y2, y3, y4, y5, ps)]
                        f0, f1, f2, f3, f4, f5, f6, f7 = yaprak
                        ys = self._parca_ileri(f0, f1, f2, f3, f4, f5, f6, uz_t, no, tohum_d)[e_yer, p_yer]
                        kayip = (ys * f7.unsqueeze(-1) * go[tok]).sum()
                        tur = torch.autograd.grad(kayip, yaprak)
                    g_flat.index_add_(0, tok, tur[0][e_yer, p_yer])
                    for hedef, parca_g in zip(gs, tur[1:7], strict=True):
                        hedef[uz_t] = parca_g.to(hedef.dtype)
                    g_p[tok, kp] = tur[7]
                self.sayac["parca"] += len(plan.parcalar)
            if geri:
                return (g_flat.to(flat.dtype), g_p.to(top_p.dtype), *gs)
            return (out.to(flat.dtype),)

        def _uzmanlar(self, flat: Any, top_i: Any, top_p: Any) -> Any:
            egitim = self.training
            # Maske tohumu süreç RNG'sinden çekilir (noktalama RNG durumunu koruduğu için yeniden hesapta AYNI gelir).
            tohum_d = int(torch.randint(0, 2 ** 31 - 1, (1,)).item()) if (egitim and self.a.dropout > 0) else -1
            plan = gonderim_plani(top_i, self.a.E, self.parca_uzman, self.parca_satir)
            self.sayac["cagri"] += 1
            self.sayac["aktif"] += plan.aktif
            # ÖNBELLEK: gradyan noktalaması (`use_reentrant=False`) bloğu İKİ kez çalıştırır — ilk geçiş ve geri yayılım
            # sırasında saklanmamış ara değerleri yeniden kurmak için. İkisi de gradyan AÇIK ve eğitim kipindedir; ayırt
            # eden tek şey girdinin birebir aynı olmasıdır. Eğitim kipindeki her çağrı çıktısını saklar; bir SONRAKİ çağrı
            # aynı girdi + aynı parametre sürümü + aynı maske tohumuyla gelirse taban yeniden üretilmez. Uyuşmazlıkta
            # (yeni adım, başka toplu iş, optimizatör adımı) önbellek kullanılmaz ve yenisiyle değişir.
            onb = None
            eski, self._onb = self._onb, None
            surum = 0
            if egitim:
                surum = self._surum()
                # Tur-134 (BULGU-134-Y4, Gemini 6. denetim): girdi yalnız TEK SKALER TOPLAMLA (1e-5 tolerans) ve
                # yönlendirme ağırlıkları hiç denetlenmeden eşleniyordu → aynı toplamlı FARKLI girdi (gradyan biriktirme,
                # dropout=0) önceki girdinin çıktısını alıyor, geri geçiş yeni girdiye göre hesaplanıyor ve `_tekrar`
                # yüzünden denge/z kaybı düşüyordu. Eşleşme artık girdinin ve ağırlıkların BİREBİR eşitliğiyle.
                if (eski is not None and eski["surum"] == surum and eski["tohum_d"] == tohum_d
                        and eski["sekil"] == tuple(flat.shape) and torch.equal(eski["top_i"], top_i)
                        and torch.equal(eski["flat"], flat.detach()) and torch.equal(eski["top_p"], top_p.detach())):
                    onb = eski["cikti"]
                    self.sayac["onbellek"] += 1
            self._tekrar = onb is not None
            out = _UzmanGonderim.apply(flat, top_p, self.b_gate, self.b_up, self.b_down, self.lora_kapi,
                                       self.lora_yukari, self.lora_asagi, plan, self, tohum_d, onb)
            if egitim and onb is None:
                self._onb = {"cikti": out.detach(), "top_i": top_i, "tohum_d": tohum_d, "sekil": tuple(flat.shape),
                             "flat": flat.detach(), "top_p": top_p.detach(), "surum": surum}
            return out

        def _ffn(self, x: Any) -> Any:
            a = self.a
            sekil = x.shape
            flat = x.reshape(-1, sekil[-1])
            logit = F.linear(flat, self.yon_w)
            olas = torch.softmax(logit, dim=-1)
            top_p, top_i = torch.topk(olas, a.k, dim=-1)
            top_p = top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            out = self._paylasimli(flat) + self._uzmanlar(flat, top_i, top_p)
            top1 = top_i[:, 0]
            f_e = torch.zeros(a.E, device=flat.device, dtype=olas.dtype)
            f_e.index_add_(0, top1, torch.ones_like(top1, dtype=olas.dtype))
            f_e = f_e / max(1, top1.numel())
            denge = a.E * torch.sum(f_e * olas.mean(dim=0))
            zk = torch.mean(torch.logsumexp(logit, dim=-1) ** 2)
            if not self._tekrar:
                # BULGU-120-1: yardımcı kayıplar modüle YALNIZ ilk geçişte yazılır. Gradyan noktalamasının yeniden hesabı da
                # bu satırdan geçer (aynı işlemleri yapmak ZORUNDADIR — noktalama saklanan tensör sayısını denetler); orada
                # modüle yazılan tensör yeniden hesap grafiğini (ve onun sakladığı dikkat tabanlarını + aktivasyonları) bir
                # sonraki ileri geçişe kadar canlı tutuyordu: blok başına ≈260 MB, 32 blokta 8,4 GB (T4'te ölçüldü: 27B'de
                # tepe 10,29 GB; PETA'da 2. adımda bellek taşması). Kayba giren zaten ilk geçişin tensörüdür.
                self.ffn = SimpleNamespace(balance_loss=denge, z_loss=zk)
            return out.reshape(sekil)

        def forward(self, x: Any) -> Any:
            x = x + self._dp(self._dikkat(self._rms(x, self.norm1_w)) * self.ls1_gamma)
            return x + self._dp(self._ffn(self._rms(x, self.norm2_w)) * self.ls2_gamma)

        # ---- yoğun karşılık (yalnız küçük yapılandırma; P2 eşdeğerlik başvurusu)
        @torch.no_grad()
        def yogun(self) -> Any:
            """Aynı tabanı ve yan yolu AÇIKÇA kurulmuş matrislere yazılmış `_TransformerBlockMoEXL` (CPU, fp32)."""
            a, r = self.a, self.rank
            d, h, e, hs = a.d, a.h, a.E, a.hs
            cpu = torch.device("cpu")
            x0 = torch.zeros(1)
            m = neural._TransformerBlockMoEXL(d, a.bas, h, a.dropout, e, a.k, hs, self.dp, grouped_experts=True)
            sd, sh, shs = 1 / math.sqrt(d), 1 / math.sqrt(h), 1 / math.sqrt(hs)
            sa, sah, sahs = math.sqrt(3.0 / d), math.sqrt(3.0 / h), math.sqrt(3.0 / hs)
            eski = self.uyarlayici == "eski"
            su = math.sqrt(3.0 / r)

            def p(ad: str) -> Any:
                return getattr(self, ad).detach().to(cpu)

            def dogrusal(tid: int, sekil: tuple[int, int], sinir: float, a_tid: int, a_sinir: float, lora: str) -> Any:
                w0 = self._w(tid, sekil, sinir, x0)                                   # (çıkış, girdi)
                if eski:                                    # Δ = ((girdi → r, eğitilen) · (r → çıkış, sabit))ᵀ
                    return w0 + (p(lora) @ self._w(a_tid, (r, sekil[0]), su, x0)).t()
                return w0 + (self._w(a_tid, (sekil[1], r), a_sinir, x0) @ p(lora)).t()

            gir = self._w(T_DIKKAT_GIR, (3 * d, d), math.sqrt(6.0 / (4 * d)), x0)
            if eski:
                gir += (p("lora_gir") @ self._w(T_A_Q, (r, 3 * d), su, x0)).t()
            else:
                for i, (a_tid, lora) in enumerate(((T_A_Q, "lora_q"), (T_A_K, "lora_k"), (T_A_V, "lora_v"))):
                    gir[i * d:(i + 1) * d] += (self._w(a_tid, (d, r), sa, x0) @ p(lora)).t()
            m.attn.in_proj_weight.copy_(gir)
            m.attn.in_proj_bias.copy_(p("dikkat_gir_sapma"))
            m.attn.out_proj.weight.copy_(dogrusal(T_DIKKAT_CIK, (d, d), sd, T_A_O, sa, "lora_cik" if eski else "lora_o"))
            m.attn.out_proj.bias.copy_(p("dikkat_cik_sapma"))
            m.norm1.weight.copy_(p("norm1_w"))
            m.norm2.weight.copy_(p("norm2_w"))
            m.ls1.gamma.copy_(p("ls1_gamma"))
            m.ls2.gamma.copy_(p("ls2_gamma"))
            f = m.ffn
            f.router.weight.copy_(p("yon_w"))
            f.shared.gate.weight.copy_(dogrusal(T_PAY_KAPI, (hs, d), sd, T_A_PKAPI, sa, "lora_pkapi"))
            f.shared.gate.bias.copy_(p("pay_sapma_kapi"))
            f.shared.up.weight.copy_(dogrusal(T_PAY_YUKARI, (hs, d), sd, T_A_PYUKARI, sa, "lora_pyukari"))
            f.shared.up.bias.copy_(p("pay_sapma_yukari"))
            f.shared.down.weight.copy_(dogrusal(T_PAY_ASAGI, (d, hs), shs, T_A_PASAGI, sahs, "lora_pasagi"))
            f.shared.down.bias.copy_(p("pay_sapma_asagi"))
            hepsi = torch.arange(e)
            anh = {ad: getattr(self, "anh_" + ad).to(cpu) for ad, _ in _UZMAN_AKISLARI}

            def uzman(ad: str, a_ad: str, sekil: tuple[int, int], sinir: float, a_sinir: float, lora: str) -> Any:
                w0 = uret(anh[ad].index_select(0, hepsi), math.prod(sekil), sinir, cpu).view(e, *sekil)
                ua = uret(anh[a_ad].index_select(0, hepsi), sekil[0] * r, a_sinir, cpu).view(e, sekil[0], r)
                return w0 + torch.bmm(ua, p(lora))

            gx = f.experts
            ua, uah = (su, su) if eski else (sa, sah)
            gx.w_gate.copy_(uzman("kapi", "akapi", (d, h), sd, ua, "lora_kapi"))
            gx.w_up.copy_(uzman("yukari", "ayukari", (d, h), sd, ua, "lora_yukari"))
            gx.w_down.copy_(uzman("asagi", "aasagi", (h, d), sh, uah, "lora_asagi"))
            gx.b_gate.copy_(p("b_gate"))
            gx.b_up.copy_(p("b_up"))
            gx.b_down.copy_(p("b_down"))
            return m
else:  # pragma: no cover
    TohumBlok2 = None  # type: ignore[assignment,misc]


# --------------------------------------------------------------------------- model
def tohumlu2_model(tier: str, ov: dict[str, Any], names: list[str], tohum: int, dev: Any, rank: int = RANK,
                   uyarlayici: str = "cikis") -> Any:
    """Gövde dışı katmanlar (gömme, füzyon, başlıklar) `neural`ın kurucusuyla CPU'da kurulur (her aygıtta aynı ilk
    değerler), bloklar `TohumBlok2`. Kabuk tek bloklu ve `top_k` uzmanlı kurulur: tam PETA'nın tek yoğun bloğu 13 GB'tır."""
    a = blok_ayari(tier, ov)
    kabuk = {**ov, "n_blocks": 1, "n_routed": max(2, a["k"])}
    model = neural._build_torch_model(tier, names, tohum, **kabuk)
    n = a["n_blok"]
    dps = [0.0] if n == 1 else [a["dpm"] * i / (n - 1) for i in range(n)]
    model.blocks = nn.ModuleList([TohumBlok2(a, tohum, i, dps[i], rank, uyarlayici) for i in range(n)])
    model.taban_parmak_izi = parmak_izi(tohum, n)
    model.tohum_rank, model.tohum_esik, model.tohum_yerlesim = int(rank), 0, 2
    model.tohum_uyarlayici = str(uyarlayici)
    model.grad_checkpoint = True
    model.to(dev)
    model.train()
    return model


def sayac_oku(model: Any, sifirla: bool = True) -> dict[str, Any]:
    """Blokların üretim sayaçlarının toplamı (taban sayısı, aktif uzman, parça, önbellek isabeti)."""
    top: dict[str, int] = {}
    for b in model.blocks:
        for k, v in b.sayac.items():
            top[k] = top.get(k, 0) + int(v)
            if sifirla:
                b.sayac[k] = 0
    cagri = max(1, top.get("cagri", 0))
    return {**top, "aktif_ort": round(top.get("aktif", 0) / cagri, 1)}


def recete(d_model: int, lr_lora: float | None = None) -> dict[str, float]:
    """Tohumlu-2 döngüsünün lr sınıfları. `lr`: fan_in'i genişlikle büyüyen TAM eğitilen matrisler (yönlendirici, füzyon,
    başlık girişi) — μP/Adam: 1e-3·64/d (Tur-117b T9). 1-B tensörler, gömmeler ve başlık çıkışı genişlikten bağımsızdır;
    LoRA B çarpanlarının lr'si `secili_lr_lora(d_model)`den gelir (tam genişlikte P10'un, dar modelde P4'ün sonucu)."""
    return {"lr": 1e-3 * 64 / int(d_model), "lr_vektor": 1e-3, "lr_cikis": 1e-3, "lr_gomme": 1e-3,
            "lr_lora": float(lr_lora if lr_lora is not None else secili_lr_lora(d_model))}


def secili_lr_lora(d_model: int | None = None) -> float:
    """Reçetenin lr_lora'sı. Tam genişlikte (d ≥ `TAM_GENISLIK`) P10 KURAL-D1'in sonucu `LR_LORA_TAM`; genişlik verilmezse
    ya da darsa P4(a)'da seçilen değer (karneden; seçim henüz yoksa ilk aday)."""
    if d_model is not None and int(d_model) >= TAM_GENISLIK:
        return float(LR_LORA_TAM)
    try:
        return float(json.loads(KARNE.read_text(encoding="utf-8"))["P4"]["secim"]["lr_lora"])
    except (OSError, KeyError, TypeError, ValueError):
        return float(LR_LORA_ADAYLAR[0])


# --------------------------------------------------------------------------- sayım + bellek (şekilden)
def sayim(tier: str = TIER, ov: dict[str, Any] | None = None, f: int = 25, rank: int = RANK,
          uyarlayici: str = "cikis") -> dict[str, Any]:
    """Tam modeli KURMADAN: toplam (yoğun sınıf, `meta`), eğitilebilir (şekillerden), kayıt boyutu."""
    ov = dict(ov or {})
    a = blok_ayari(tier, ov)
    names = [f"f{i}" for i in range(f)]
    with torch.device("meta"):
        yogun = neural._tier_class(tier)(names, **{**ov, "n_blocks": 1, "n_routed": max(2, a["k"])})
    govde_disi = sum(int(p.numel()) for ad, p in yogun.named_parameters() if not ad.startswith("blocks."))
    sek = sekiller(a, rank, uyarlayici)
    blok_egit = sum(math.prod(s) for s in sek.values())
    blok_lora = sum(math.prod(s) for ad, s in sek.items() if ad.startswith("lora_"))
    blok_taban = sum(math.prod(s) for s in taban_sekilleri(a).values())
    if uyarlayici == "eski":       # sabit çıkış çarpanları: dikkat (r,3d)+(r,d), paylaşımlı (r,hs)·2+(r,d); uzman A'ları aynı
        blok_a = rank * (5 * a["d"] + 2 * a["hs"] + a["E"] * (2 * a["d"] + a["h"]))
    else:
        blok_a = rank * (4 * a["d"] + 2 * a["d"] + a["hs"] + a["E"] * (2 * a["d"] + a["h"]))
    n = a["n_blok"]
    # yoğun sınıfın parametre sayısı = taban + (eğitilen − B çarpanları); B ve A yan yolun ek çarpanlarıdır
    toplam = govde_disi + n * (blok_taban + blok_egit - blok_lora)
    egit = govde_disi + n * blok_egit
    uzman_basina = 2 * a["d"] * a["h"] + a["h"] * a["d"]
    return {"tier": tier, "f": f, "rank": rank, "uyarlayici": uyarlayici, "toplam": toplam, "egitilebilir": egit,
            "egitilebilir_oran": round(egit / toplam, 5), "lora_b": n * blok_lora, "sabit_a_uretilen": n * blok_a,
            "govde_disi": govde_disi, "blok_egitilebilir": blok_egit, "blok_taban": blok_taban,
            "uzman_basina_taban": uzman_basina, "kayit_gb": round(6.0 * egit / 1e9, 2),
            "boyut": {k: a[k] for k in ("d", "bas", "h", "E", "k", "hs", "n_blok")}}


def bellek(s: dict[str, Any], bs: int = 64, parca_uzman: int = PARCA_UZMAN) -> dict[str, float]:
    """GPU belleği (GB) — KABA TAHMİN, ÖLÇÜM DEĞİL (Colab'da `olc` ölçer). Eğitilen: ağırlık + gradyan + bf16 momentum
    = 10 bayt/parametre. Parça çalışma kümesi: geri geçişte bir parçanın üç tabanı + üretim geçicileri (2 × int32).
    Uzman dışı taban (dikkat + paylaşımlı): bir blok. Önbellek: blok başına (N, d) çıktı."""
    b = s["boyut"]
    n_tok = bs * (int(s["f"]) + 4)
    parca = 4.0 * parca_uzman * s["uzman_basina_taban"] + 8.0 * parca_uzman * b["d"] * b["h"]
    diger = 4.0 * (4 * b["d"] * b["d"] + 3 * b["d"] * b["hs"]) * 2
    tampon = 4.0 * 2 * n_tok * b["k"] * (2 * b["d"] + 3 * b["h"]) * 2
    onbellek = 4.0 * b["n_blok"] * n_tok * b["d"] * 2
    parcalar = {"egitilebilir": 10.0 * s["egitilebilir"], "parca_calisma": parca, "uzman_disi_taban": diger,
                "tampon": tampon, "onbellek_ve_noktalar": onbellek}
    out = {k: round(v / 1e9, 2) for k, v in parcalar.items()}
    out["toplam"] = round(sum(parcalar.values()) / 1e9, 2)
    out["kayit"] = s["kayit_gb"]
    return out


# --------------------------------------------------------------------------- ara sonuç dosyaları
def _yaz(ad: str, obj: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{ad}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def _oku(ad: str) -> Any:
    p = OUT / f"{ad}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# --------------------------------------------------------------------------- P1 üreteç ölçümü
def uretec_olcum(n: int = 1 << 26) -> dict[str, Any]:
    cpu = torch.device("cpu")
    k = anahtar(42, 0, T_UZ_KAPI, 0)
    ornek = tamsayi_uret(k, 2048, cpu).tolist()
    py_denk = all((int(v) & _M32) == karistir_py(i, *k) for i, v in enumerate(ornek))

    def kor(u: Any, v: Any) -> float:
        u, v = u.double(), v.double()
        return float(((u - u.mean()) * (v - v.mean())).mean() / (u.std() * v.std()))

    m = 1 << 20
    taban = uret(k, m, 1.0, cpu)
    komsu = {"uzman": kor(taban, uret(anahtar(42, 0, T_UZ_KAPI, 1), m, 1.0, cpu)),
             "blok": kor(taban, uret(anahtar(42, 1, T_UZ_KAPI, 0), m, 1.0, cpu)),
             "tensor": kor(taban, uret(anahtar(42, 0, T_UZ_YUKARI, 0), m, 1.0, cpu)),
             "tohum": kor(taban, uret(anahtar(43, 0, T_UZ_KAPI, 0), m, 1.0, cpu)),
             "gecikme1": kor(taban[:-1], taban[1:])}
    t0 = time.perf_counter()
    w = uret(k, n, 0.02, cpu)
    cpu_hiz = n / (time.perf_counter() - t0)
    r: dict[str, Any] = {"py_denk": bool(py_denk), "ortalama": float(taban.double().mean()),
                         "varyans": float(taban.double().var()), "komsu_korelasyon": komsu,
                         "cpu_sayi_sn": round(cpu_hiz), "is_parcacigi": torch.get_num_threads()}
    del w
    if torch.cuda.is_available():                 # küçük tensör: yerel kartta güvenli
        gpu = torch.device("cuda")
        r["cuda_cpu_bit_denk"] = bool(torch.equal(uret(k, 1 << 16, 0.02, gpu).cpu(), uret(k, 1 << 16, 0.02, cpu)))
        anh = torch.tensor([[_i32(v) for v in anahtar(42, 0, T_UZ_KAPI, u)] for u in range(8)], dtype=torch.int32)
        r["cuda_cpu_bit_denk_parca"] = bool(torch.equal(uret(anh, 4096, 0.02, gpu).cpu(), uret(anh, 4096, 0.02, cpu)))
    r["P1_gecti"] = bool(py_denk and all(abs(v) < 0.01 for k_, v in komsu.items() if k_ != "gecikme1")
                         and r.get("cuda_cpu_bit_denk", True) and r.get("cuda_cpu_bit_denk_parca", True))
    _yaz("uretec", r)
    print(json.dumps(r, ensure_ascii=False, indent=1), flush=True)
    return r


# --------------------------------------------------------------------------- P4 öğrenebilirlik (sentetik, mini)
def _kosu(yapi: str, tohum: int, lr_lora: float | None, ad: str, epok: int = 20, veri: str = "sentetik",
          bs: int = 256, ek: list[str] | None = None) -> dict[str, Any]:
    from research import tur117_colab as C

    dizin = OUT / f"kayit_{ad}"
    if dizin.exists():
        shutil.rmtree(dizin)
    tier, ov = C.YAPILAR[yapi]
    d = int(C._kurucu(tier, ov)["d_model"])
    rc = recete(d, lr_lora if lr_lora is not None else LR_LORA_ADAYLAR[0])
    argv = ["--asama", "kosu", "--yapi", yapi, "--veri", veri, "--epok", str(epok), "--kayit-dizini", str(dizin),
            "--yerlesim", "standart", "--tohum", str(tohum), "--gunluk", "1000", "--bs", str(bs), "--aygit", "cpu",
            "--lr", str(rc["lr"]), "--lr-vektor", str(rc["lr_vektor"]), "--lr-cikis", str(rc["lr_cikis"]),
            "--lr-gomme", str(rc["lr_gomme"]), "--deterministik", "0", *(ek or [])]
    if lr_lora is not None:
        argv += ["--lr-lora", str(lr_lora)]
    t0 = time.perf_counter()
    r = C.kosu(C.ayristirici().parse_args(argv))
    gec = r["durum"]["gecmis"]
    out = {"yapi": yapi, "tohum": tohum, "lr_lora": lr_lora, "son": gec[-1], "baslangic": r["durum"].get("baslangic"),
           "en_iyi_auc": max(g["auc"] for g in gec), "sn": round(time.perf_counter() - t0, 1),
           "egitilebilir": sum(int(p.numel()) for p in r["model"].parameters() if p.requires_grad)}
    shutil.rmtree(dizin, ignore_errors=True)
    return out


def ogren(epok: int = 20, is_parcacigi: int = 4) -> dict[str, Any]:
    """P4: (a) lr_lora seçimi (tohum 71–73), (b) kapı (tohum 74–76), bilgi kolu `tera_mini_tohum2`."""
    torch.set_num_threads(is_parcacigi)
    s: dict[str, Any] = _oku("p4_ara") or {}

    def kos(anh: str, yapi: str, tohum: int, lr_lora: float | None, ek: list[str] | None = None) -> dict[str, Any]:
        if anh not in s:
            s[anh] = _kosu(yapi, tohum, lr_lora, anh, epok, ek=ek)
            print("P4", anh, json.dumps({k: s[anh][k] for k in ("son", "sn")}, ensure_ascii=False), flush=True)
            _yaz("p4_ara", s)
        return dict(s[anh])

    secim = {str(lr): [kos(f"secim_{lr}_{t}", "peta_mini_tohum", t, lr) for t in SECIM_TOHUMLAR]
             for lr in LR_LORA_ADAYLAR}
    ort = {lr: float(np.mean([r["son"]["auc"] for r in rs])) for lr, rs in secim.items()}
    secili = max(LR_LORA_ADAYLAR, key=lambda lr: (round(ort[str(lr)], 4), -lr))
    kapi = [kos(f"kapi_{t}", "peta_mini_tohum", t, secili) for t in KAPI_TOHUMLAR]
    # bilgi kolu: aynı yerleşim, TERA havuzu (32 uzman). TERA sınıfında γ ve ölçek gömmesi bayrakla verilir.
    tera = [kos(f"tera2_{t}", "tera_mini_tohum2", t, secili, ["--gamma-baslangic", "0.1", "--olcek-gomme-std", "0.02"])
            for t in KAPI_TOHUMLAR]
    r = {"secim": {"ortalama_auc": {k: round(v, 4) for k, v in ort.items()}, "lr_lora": secili,
                   "tohumlar": list(SECIM_TOHUMLAR)},
         "kapi": {"tohumlar": list(KAPI_TOHUMLAR), "auc": [round(x["son"]["auc"], 4) for x in kapi],
                  "kod": [x["son"]["kod"] for x in kapi], "bss": [x["son"].get("bss") for x in kapi],
                  "gecti": bool(all(x["son"]["auc"] >= 0.70 and x["son"]["kod"] == "ACIK" for x in kapi))},
         "bilgi_tera_mini_tohum2": {"auc": [round(x["son"]["auc"], 4) for x in tera],
                                    "kod": [x["son"]["kod"] for x in tera]},
         "kosular": s}
    _yaz("p4", r)
    print(json.dumps({k: v for k, v in r.items() if k != "kosular"}, ensure_ascii=False, indent=1), flush=True)
    return r


# --------------------------------------------------------------------------- P6 tam ölçek (yerel CPU)
def _tepe_bellek_gb() -> float | None:
    """Sürecin TEPE çalışma kümesi (GB). psutil varsa ondan; yoksa Windows'ta `GetProcessMemoryInfo`, POSIX'te
    `getrusage` (P6'nın ilk koşusunda psutil yoktu ve ölçüm sessizce None kaldı — kapı ölçülemedi; BULGU-120-3)."""
    try:
        import psutil

        mi = psutil.Process().memory_info()
        return round(float(getattr(mi, "peak_wset", mi.rss)) / 1e9, 2)
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _Sayac(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            c = _Sayac()
            c.cb = ctypes.sizeof(_Sayac)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Sayac), wintypes.DWORD]
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return round(float(c.PeakWorkingSetSize) / 1e9, 2)
        except Exception:
            return None
        return None
    try:
        import resource

        ham = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)      # Linux: KiB, macOS: bayt
        return round(ham * (1.0 if sys.platform == "darwin" else 1024.0) / 1e9, 2)
    except Exception:  # pragma: no cover
        return None


def tam(yapi: str = "peta_tohum", satir: int = 16, f: int = 25, adim: int = 0, is_parcacigi: int = 8,
        parca_uzman: int = PARCA_UZMAN, aygit: str = "cpu") -> dict[str, Any]:
    """P6: TAM modeli kur, `satir` satırlık değerlendirme ileri geçişi yap; `adim` > 0 ise o kadar eğitim adımı
    (ileri + geri + optimizatör, standart yerleşim). Varsayılan aygıt CPU'dur (yerelde GPU KULLANILMAZ); `aygit="cuda"`
    yalnız açıkça istenirse (Colab) — aynı tohum + aynı girdi ile iki aygıtın çıktısı kıyaslanabilsin diye olasılıklar
    kayda yazılır."""
    from research import tur117_colab as C

    torch.set_num_threads(is_parcacigi)
    cpu = torch.device(aygit)
    tier, ov = C.YAPILAR[yapi]
    names = [f"f{i}" for i in range(f)]
    # Tur-134 (BULGU-134-Y5, Gemini 6. denetim): `*_eski` yapıları uyarlayıcı kipi geçirilmeden varsayılan "cikis"
    # mimarisiyle (ve yanlış lr_lora grubuyla) kuruluyor, rapor yine `_eski` adını yazıyordu. Kip yapı adından.
    kip = C.uyarlayici_kipi(yapi)
    s = sayim(tier, ov, f, uyarlayici=kip)
    r: dict[str, Any] = {"yapi": yapi, "toplam": s["toplam"], "egitilebilir": s["egitilebilir"], "satir": satir, "f": f,
                         "is_parcacigi": is_parcacigi, "parca_uzman": parca_uzman, "aygit": str(cpu)}
    t0 = time.perf_counter()
    model = tohumlu2_model(tier, ov, names, 42, cpu, uyarlayici=kip)
    for b in model.blocks:
        b.parca_uzman = int(parca_uzman)
    r["kurulum_sn"] = round(time.perf_counter() - t0, 1)
    r["kurulan_egitilebilir"] = sum(int(p.numel()) for p in model.parameters())
    r["bellek_kurulum_gb"] = _tepe_bellek_gb()
    x = torch.tensor(np.random.default_rng(0).standard_normal((satir, f)), dtype=torch.float32, device=cpu)
    sayac_oku(model)
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(x)
    r["ileri_sn"] = round(time.perf_counter() - t0, 1)
    p = torch.softmax(out["direction"].double(), -1)[:, 1]
    r["ileri"] = {"sonlu": bool(torch.isfinite(out["direction"]).all()), "p_ort": float(p.mean()), "p_std": float(p.std()),
                  "p": [round(float(v), 9) for v in p.cpu()],
                  "logit": [[round(float(v), 7) for v in satir_] for satir_ in out["direction"].double().cpu()],
                  **sayac_oku(model)}
    r["bellek_ileri_gb"] = _tepe_bellek_gb()
    if cpu.type == "cuda":
        r["tepe_vram_gb"] = round(torch.cuda.max_memory_allocated(cpu) / 1e9, 2)
    r["P6_gecti"] = bool(r["ileri"]["sonlu"] and r["bellek_ileri_gb"] is not None
                         and r["bellek_ileri_gb"] <= P6_BELLEK_GB)
    _yaz(f"tam_{yapi}" + ("" if cpu.type == "cpu" else f"_{cpu.type}"), r)
    print("ILERI", json.dumps(r, ensure_ascii=False), flush=True)
    if adim > 0:
        model.train()
        rc = recete(int(s["boyut"]["d"]))
        opts = C.optimizatorler(model, rc["lr"], 0.0, "standart", rc["lr_vektor"], rc["lr_cikis"], rc["lr_gomme"],
                                rc["lr_lora"])
        y = torch.tensor(np.random.default_rng(1).integers(0, 2, satir), dtype=torch.long, device=cpu)
        adimlar = []
        for _ in range(adim):
            t0 = time.perf_counter()
            kayip = C.adim_at(model, opts, x, y, "standart", False, C.kanit_tavi(0))
            adimlar.append({"sn": round(time.perf_counter() - t0, 1), "kayip": kayip, **sayac_oku(model)})
            print("ADIM", json.dumps(adimlar[-1], ensure_ascii=False), flush=True)
        r["adimlar"] = adimlar
        r["bellek_adim_gb"] = _tepe_bellek_gb()
        _yaz(f"tam_{yapi}" + ("" if cpu.type == "cpu" else f"_{cpu.type}"), r)
    return r


# --------------------------------------------------------------------------- P7 tanı kopyası (gerçek veri)
def kopya(yapi: str, tohum: int, veri: str, lr_lora: float | None = None, adim_siniri: int = 0,
          is_parcacigi: int = 4) -> dict[str, Any]:
    """Tur-119 §4 düzeneğinin tohumlu-2 karşılığı: aynı veri, aynı adım sayısı, aynı ölçütler."""
    from research import tur117_colab as C
    from research import tur118_kalibre as K

    torch.set_num_threads(is_parcacigi)
    v = C.veri_yukle(veri)
    taban = float(np.mean(v["ytr"]))
    dev = torch.device("cpu")
    tier, ov = C.YAPILAR[yapi]
    kip = C.uyarlayici_kipi(yapi)              # Tur-134 (BULGU-134-Y5): *_eski → "eski" uyarlayıcı
    model = tohumlu2_model(tier, ov, v["names"], tohum, dev, uyarlayici=kip)
    if tier != TIER:                                   # TERA sınıfı: γ ve ölçek gömmesi mimaride değil
        C.gamma_doldur(model, 0.1)
        C.olcek_gommesi_ayarla(model, 0.02)
    d = int(C._kurucu(tier, ov)["d_model"])
    rc = recete(d, lr_lora)
    opts = C.optimizatorler(model, rc["lr"], 0.0, "standart", rc["lr_vektor"], rc["lr_cikis"], rc["lr_gomme"],
                            rc["lr_lora"])
    r: dict[str, Any] = {"yapi": yapi, "tohum": tohum, "recete": rc,
                         "egitilebilir": sum(int(p.numel()) for p in model.parameters()),
                         "toplam": sayim(tier, ov, len(v["names"]), uyarlayici=kip)["toplam"], "uyarlayici": kip,
                         "baslangic": C.degerlendir(model, v["Xte"], v["yte"], dev, taban=taban)}
    perm = np.random.default_rng([tohum, 0]).permutation(len(v["Xtr"]))
    kayip, sure = [], []
    sayac_oku(model)
    for i in range(adim_siniri or len(perm) // 64):
        idx = perm[i * 64:(i + 1) * 64]
        t0 = time.perf_counter()
        kayip.append(C.adim_at(model, opts, torch.tensor(v["Xtr"][idx], dtype=torch.float32),
                               torch.tensor(v["ytr"][idx], dtype=torch.long), "standart", False, C.kanit_tavi(0)))
        sure.append(time.perf_counter() - t0)
    r["sayac"] = sayac_oku(model)
    p_te = C.tahmin(model, v["Xte"], dev)
    r["son"] = C.degerlendir(model, v["Xte"], v["yte"], dev, taban=taban, p=p_te)
    yari = len(p_te) // 2
    r["platt_2yari"] = K.olcutler(v["yte"][yari:], K.platt(p_te[:yari], v["yte"][:yari], p_te[yari:]), taban)
    r["kayip_ilk25"], r["kayip_son25"] = float(np.mean(kayip[:25])), float(np.mean(kayip[-25:]))
    r["adim_sn"] = float(np.mean(sure))
    if not adim_siniri:
        _yaz(f"kopya_{yapi}_{tohum}", r)
    print("KOPYA", json.dumps(r, ensure_ascii=False), flush=True)
    return r


def kopya_hukmu(peta: dict[int, dict[str, Any]], tera_c: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """P7'nin ön-kayıtlı iki kuralı. Eksik tohum varsa hüküm verilmez (None)."""
    if any(t not in peta or t not in tera_c for t in KOPYA_TOHUMLAR):
        return {"kural1_geri_kalmama": None, "kural2_ustunluk": None}
    fark = [peta[t]["son"]["auc"] - tera_c[t]["son"]["auc"] for t in KOPYA_TOHUMLAR]
    bss = [peta[t]["son"].get("bss") for t in KOPYA_TOHUMLAR]
    ort = float(np.mean(fark))
    return {"fark": [round(x, 4) for x in fark], "ortalama": round(ort, 4), "pozitif": int(sum(x > 0 for x in fark)),
            "ham_bss": [None if b is None else round(float(b), 4) for b in bss],
            "kural1_geri_kalmama": bool(ort >= KURAL_GERI and all(b is not None and b > 0 for b in bss)),
            "kural2_ustunluk": bool(ort >= KURAL_USTUN and sum(x > 0 for x in fark) >= KURAL_TOHUM)}


# --------------------------------------------------------------------------- defter + rapor
def defter_yapisi() -> str:
    """Defterin kurduğu tam ölçekli yapı: önerilen kip "eski" ise `peta_tohum_eski`, değilse `peta_tohum`."""
    if ONERILEN_KIP not in UYARLAYICILAR:
        raise ValueError(f"bilinmeyen uyarlayıcı kipi: {ONERILEN_KIP!r}")
    return "peta_tohum_eski" if ONERILEN_KIP == "eski" else "peta_tohum"


def defter(yol: Path = DEFTER) -> dict[str, Any]:
    """PETA'nın Colab defteri (reçete `recete()`den; γ ve ölçek gömmesi mimaride olduğu için bayrak yok). Yapı
    `defter_yapisi()`ndan gelir. "eski" kipte düşük ranklı çarpanlar gizli matris lr'sini alır: `LR_LORA` ayarı ve
    `--lr-lora` bayrağı deftere YAZILMAZ (yazılsaydı çarpanlara başka bir lr sınıfı uygulanır, ölçülen reçete bozulurdu)."""
    from research import tur117_colab as C

    rc = recete(neural._PETA_D_MODEL)
    yapi = defter_yapisi()
    eski = yapi.endswith("_eski")
    lora_metin = ("düşük ranklı çarpanlar gizli matris lr'sini alır (ayrı LoRA lr'si yok)" if eski
                  else f"LoRA lr {rc['lr_lora']:g} (tam genişlikte P10'un sonucu)")
    lora_ayar = "" if eski else (f"LR_LORA = {rc['lr_lora']!r}   # düşük ranklı B çarpanları (tam genişlikte Tur-120 P10: "
                                 "1e-3; dar kopyada P4 seçimi)\n")
    lora_bayrak = "" if eski else "--lr-lora {LR_LORA} "
    hucreler = [
        ("markdown", f"""# NihaiAlgoritma — 104,6 milyarlık PETA, Colab T4 / A100, 10–12 saatlik döngüler (Tur-120)

**Dürüst özet:** PETA, 27 milyarlık TERA'nın üst sürümüdür (uzman havuzu 256 → 1024). TAM-RANK eğitilemez (ağırlıkları
≈418 GB). Bu defter onu **tohumlu-2 yerleşimiyle** eğitir: taban ağırlıkları anahtarlı bir sayaç üretecinden her an yeniden
kurulur (hiç saklanmaz; CPU / T4 / A100'de AYNI sayılar — ölçüldü), yalnız yük alan uzmanlar üretilir, üstlerine düşük
ranklı yan yol eklenir. Eğitilen kısım ≈%0,6'dır.

**Ölçülen (Tur-120; `oynaklik_10k`, toplu iş 64):** {DEFTER_OLCUM}
**L4'te ve Drive'a kayıtlı çok döngülü koşuda ÖLÇÜLMEDİ** — başka bir GPU'da ilk iş `olc` hücresidir.

Reçete: gizli matris lr {rc['lr']:g} (μP), {lora_metin}, vektör/çıkış/gömme lr 1e-3. Uyarlayıcı kipi: `{ONERILEN_KIP}`.

1. Yerelde: `python -m research.tur117_colab --asama paket --veri-csv <csv>` → zip'i Drive'da `MyDrive/nihai_colab/`e yükleyin.
2. Çalışma zamanı türü: **T4 GPU** (A100 ≈5 kat hızlı). Hücreleri sırayla çalıştırın; oturum düşerse aynı hücreler son
   kayıttan sürer.
3. Kayıt dizini Drive'da OLMALI (çalışma zamanı kapanınca `/content` silinir)."""),
        ("code", f"""# 1) Ayarlar
KOK = "/content/drive/MyDrive/nihai_colab"
YAPI = "{yapi}"      # TAM 104,6 milyar; küçük deneme için "{yapi.replace('peta_tohum', 'peta_mini_tohum')}"
VERI = "data/colab_veri.npz"
LR = {rc['lr']!r}        # fan_in'i genişlikle büyüyen tam eğitilen matrisler (yönlendirici, füzyon, başlık girişi)
{lora_ayar}LR_VEKTOR = {rc['lr_vektor']!r}
LR_CIKIS = {rc['lr_cikis']!r}
LR_GOMME = {rc['lr_gomme']!r}
DOGRULAMA = 0.1
SURE_SAAT = 10.5
KAYIT_DK = 180
EPOK = 20"""),
        ("code", 'from google.colab import drive\n\ndrive.mount("/content/drive")'),
        ("code", 'import os\nimport zipfile\n\nzipfile.ZipFile(f"{KOK}/nihai_colab_paket.zip").extractall("/content/nihai")\n'
                 'os.chdir("/content/nihai")'),
        ("code", "!nvidia-smi\n!python -m research.tur117_colab --asama donanim --kayit-dizini {KOK}/kayit --yazma-gb 1"),
        ("code", "# ÖNCE BUNU: bu GPU'da adım süresi + tepe VRAM (ölçülen: T4 ≈50 sn / 8,5 GB · A100 ≈9,5 sn / 8,5 GB)\n"
                 "!python -m research.tur117_colab --asama olc --yapi {YAPI} --yerlesim standart --bs 64 --adim 3"),
        ("code", "!python -m research.tur117_colab --asama kosu --yapi {YAPI} --veri {VERI} --yerlesim standart "
                 "--kayit-dizini {KOK}/kayit/{YAPI} --sure-saat {SURE_SAAT} --kayit-dk {KAYIT_DK} --epok {EPOK} "
                 "--lr {LR} " + lora_bayrak + "--lr-vektor {LR_VEKTOR} --lr-cikis {LR_CIKIS} --lr-gomme {LR_GOMME} "
                 "--dogrulama-orani {DOGRULAMA} --deterministik 0"),
    ]
    nb = {"nbformat": 4, "nbformat_minor": 0,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}},
          "cells": [C._hucre(t, k) for t, k in hucreler]}
    yol.write_bytes((json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    print("yazıldı:", yol, flush=True)
    return nb


def rapor() -> dict[str, Any]:
    from research import tur117_colab as C

    s_peta, s_tera = sayim(TIER, {}, 96), sayim("quant_transformer_tera", {}, 96)
    karne: dict[str, Any] = {
        "tarih": "2026-11-13", "tur": 120,
        "parametre": {t: {"toplam_f96": neural.theoretical_param_count(t, 96),
                          "aktif_f96": neural.active_param_count(t, 96)}
                      for t in ("quant_transformer_tera", TIER)},
        "sayim": {"peta_tohum": s_peta, "tera_tohum2": s_tera,
                  "peta_tohum_eski": sayim(TIER, {}, 96, RANK, "eski"),
                  "tera_tohum2_eski": sayim("quant_transformer_tera", {}, 96, RANK, "eski"),
                  "bellek_kaba_tahmin_gb": {"peta_tohum": bellek(sayim(TIER, {}, 25)),
                                            "tera_tohum2": bellek(sayim("quant_transformer_tera", {}, 25))},
                  "t4_butce_gb": round(C.kullanilabilir_gb(C.COLAB_GPU_GIB["T4"]), 1)},
        "P1": _oku("uretec"), "P4": _oku("p4"), "P6": _oku("tam_peta_tohum"), "P6_cuda": _oku("tam_peta_tohum_cuda"),
        "P8": _oku("p8"), "P9": _oku("p9"), "P10": _oku("p10"), "P11": _oku("p11"), "P12": _oku("p12"),
        "tavan": _oku("tavan"),
        "P13a": {"t42": _oku("p13a/kiyas_t42"), "t43": _oku("p13a/kiyas_t43")},
        "P13b": _oku("p13b"), "P14": _oku("p14"), "lr_genis": LR_GENIS,
        "P15_agac_taban": _oku("p15/agac_taban"), "P15": _oku("p15"), "P16": _oku("p16"),
        "P17": _oku("p17"),
        "recete_tam_genislik": recete(TAM_GENISLIK), "onerilen_kip": ONERILEN_KIP, "defter_yapisi": defter_yapisi(),
        "sinir": "P9–P12 aynı özgün 2.000 satırlık testte (AUC örnekleme hatası ≈0,011) ve çoğu tek tohum (tohum tekrarı: "
                 "P11'in H/I ve P12'nin N kolu, tohum 43). P13b ve P14 taze 20.000 satırlık A kümesinde (A'nın birinci "
                 "ve ikinci kullanımı), eşleştirilmiş önyüklemeyle, tek tohum (P13c tohum 43 ertelendi). P15 ve P16 taze "
                 "B kümesinde (birinci ve ikinci kullanım), tek tohum; P15'in ağaç referansı (T0) ön-kayıttan önce "
                 "görüldü. G15 (KURAL-HK) yerel makine yeniden başlayınca kayboldu. Çok döngülü (Drive'a kayıtlı) koşu "
                 "ölçülmedi. P17 taze C kümesinde (ilk kullanım), iki T4 çalışma zamanında, tohum 42 + TERA tohum 43 "
                 "(gürültü tabanı); öğretmenin C AUC'si ön-kayıttan önce görüldü. P8–P17 tam ölçek sayıları Colab "
                 "hücre çıktısından aktarıldı."}
    s_eski = karne["sayim"]["peta_tohum_eski"]
    karne["P5"] = {"egitilebilir": s_peta["egitilebilir"], "kayit_gb": s_peta["kayit_gb"],
                   "gecti": bool(s_peta["egitilebilir"] <= P5_EGITILEBILIR and s_peta["kayit_gb"] <= P5_KAYIT_GB),
                   "eski_kip": {"egitilebilir": s_eski["egitilebilir"], "kayit_gb": s_eski["kayit_gb"],
                                "gecti": bool(s_eski["egitilebilir"] <= P5_EGITILEBILIR
                                              and s_eski["kayit_gb"] <= P5_KAYIT_GB)}}
    kosular: dict[str, dict[int, dict[str, Any]]] = {}
    for yapi in ("peta_tani_tohum", "tera_tani_tohum2"):
        for t in KOPYA_TOHUMLAR:
            v = _oku(f"kopya_{yapi}_{t}")
            if v:
                kosular.setdefault(yapi, {})[t] = v
    t119 = Path.home() / "nihai_hist" / "tur119"
    tera_c = {t: json.loads((t119 / f"kopya_C_{t}.json").read_text(encoding="utf-8")) for t in KOPYA_TOHUMLAR
              if (t119 / f"kopya_C_{t}.json").exists()}

    def ozet(rs: dict[int, dict[str, Any]]) -> dict[str, Any]:
        def ort(fn: Any) -> float | None:
            v = [fn(x) for x in rs.values()]
            return round(float(np.mean(v)), 4) if v and all(z is not None for z in v) else None

        return {"n": len(rs), "auc": ort(lambda x: x["son"]["auc"]), "bss": ort(lambda x: x["son"].get("bss")),
                "p_std": ort(lambda x: x["son"]["p_std"]), "platt_2yari_bss": ort(lambda x: x["platt_2yari"]["bss"]),
                "adim_sn": ort(lambda x: x.get("adim_sn"))}

    karne["P7"] = {"ozet": {**{y: ozet(rs) for y, rs in kosular.items()}, "tur119_C": ozet(tera_c)},
                   "hukum": kopya_hukmu(kosular.get("peta_tani_tohum", {}), tera_c),
                   "bilgi_tera2_C": kopya_hukmu(kosular.get("tera_tani_tohum2", {}), tera_c),
                   "cetvel_lr_auc": 0.763,
                   "kosular": {y: {str(t): x for t, x in rs.items()} for y, rs in kosular.items()}}
    KARNE.write_text(json.dumps(karne, ensure_ascii=False, indent=1), encoding="utf-8")
    print("karne:", KARNE, json.dumps({"P5": karne["P5"], "P7": karne["P7"]["hukum"]}, ensure_ascii=False), flush=True)
    return karne


# --------------------------------------------------------------------------- P13: eşleştirilmiş kıyas (taze test)
P13_ESIK: float = 0.003          # KURAL-Ü ve KURAL-K eşiği (ön-kayıt)
P13_KAPI_A: float = 0.002        # KAPI-13a: kopyada geniş yolun ortalama kazancı (ön-kayıt)
P13_TEKRAR: int = 2000           # eşleştirilmiş önyükleme tekrarı


def auc_sirali(y: Any, p: Any) -> float:
    """Mann–Whitney AUC (eşit değerler ortalama sırayla); yalnız numpy → Colab'da da aynı sayı. Tek sınıf → NaN."""
    yy, pp = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if not np.all(np.isfinite(pp)):
        return float("nan")      # Tur-128 (BULGU-128-60): NaN tahmin `np.unique`'te sona dizilip AUC = 1,0 veriyordu
    n1 = float(yy.sum())
    n0 = float(len(yy)) - n1
    if n1 <= 0 or n0 <= 0:
        return float("nan")
    _, ters, say = np.unique(pp, return_inverse=True, return_counts=True)
    sira = (np.cumsum(say) - (say - 1) / 2.0)[ters]
    return float((sira[yy == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def eslestirilmis_onyukleme(y: Any, pa: Any, pb: Any, tekrar: int = P13_TEKRAR, tohum: int = 0) -> dict[str, float]:
    """AUC(pa) − AUC(pb) için EŞLEŞTİRİLMİŞ önyükleme: her tekrarda AYNI yeniden örneklenmiş satırlarda iki AUC. Ortak
    satır gürültüsü farktan düşer → iki ayrı aralığın örtüşmesine bakmaktan çok daha keskin. Yüzdelik %95 aralık."""
    yy, a, b = np.asarray(y, dtype=float), np.asarray(pa, dtype=float), np.asarray(pb, dtype=float)
    if not (len(yy) == len(a) == len(b)):
        raise ValueError("kollar aynı satır sayısını taşımalı (eşleştirme satır satırdır)")
    rng = np.random.default_rng(tohum)
    n = len(yy)
    fark = np.empty(int(tekrar))
    for i in range(int(tekrar)):
        ix = rng.integers(0, n, n)
        fark[i] = auc_sirali(yy[ix], a[ix]) - auc_sirali(yy[ix], b[ix])
    # Tur-134 (BULGU-134-O4): tek bir çekim tek sınıf çıkarsa AUC NaN olur ve `np.percentile` TÜM aralığı ve SE'yi NaN
    # yapıyordu (tek çekim CI'yı zehirliyordu). Tanımsız çekimler atılır; payı %1'i aşarsa aralık kurulmaz.
    gecerli = fark[np.isfinite(fark)]
    nan_pay = 1.0 - len(gecerli) / max(len(fark), 1)
    if len(gecerli) < 2 or nan_pay > 0.01:
        alt = ust = se = float("nan")
    else:
        alt, ust = (float(x) for x in np.percentile(gecerli, [2.5, 97.5]))
        se = float(np.std(gecerli, ddof=1))
    return {"fark": auc_sirali(yy, a) - auc_sirali(yy, b), "alt": alt, "ust": ust,
            "se": se, "n": float(n), "tekrar": float(tekrar), "nan_pay": round(nan_pay, 4)}


def auc_se_hanley_mcneil(auc: float, n1: float, n0: float) -> float:
    """AUC'nin standart hatası YALNIZ (AUC, pozitif sayısı, negatif sayısı)'ndan (Hanley ve McNeil 1982, üstel yaklaşım
    Q1 = A/(2−A), Q2 = 2A²/(1+A)). Satır olasılıkları SİLİNMİŞ bir kolun belirsizliği için (P16: D16'nın B olasılıkları
    Colab çalışma zamanıyla gitti). B'de satır olasılığı olan iki kolda önyükleme SE'sinden ~%11 GENİŞ ölçüldü (T0 0,00374
    ↔ 0,00335; LR 0,00384 ↔ 0,00349) → muhafazakâr. Geçersiz girdi (AUC [0,1] dışı, boş sınıf) → NaN."""
    a, p1, p0 = float(auc), float(n1), float(n0)
    if not (0.0 <= a <= 1.0) or p1 <= 0 or p0 <= 0:
        return float("nan")
    q1, q2 = a / (2.0 - a), 2.0 * a * a / (1.0 + a)
    v = (a * (1.0 - a) + (p1 - 1.0) * (q1 - a * a) + (p0 - 1.0) * (q2 - a * a)) / (p1 * p0)
    return float(np.sqrt(max(v, 0.0)))


def eslestirilmemis_fark(auc_a: float, auc_b: float, n1: float, n0: float, z: float = 1.959963984540054) -> dict[str, Any]:
    """AUC_a − AUC_b, iki kolun satır olasılıklarından EN AZ BİRİ yokken: nokta fark TAM (aynı satırlar, aynı etiketler),
    aralık eşleştirilmemiş ve BAĞIMSIZLIK varsayımıyla (se = √(se_a² + se_b²), Hanley–McNeil). Aynı satırlarda iki benzer
    modelin AUC'leri POZİTİF ilişkilidir → gerçek (eşleştirilmiş) aralık bundan DAR olur; bu aralık muhafazakârdır (B'de T0−LR:
    eşleştirilmiş se 0,00178 ↔ bu yol 0,00536). Normal yaklaşım, %95."""
    sa, sb = auc_se_hanley_mcneil(auc_a, n1, n0), auc_se_hanley_mcneil(auc_b, n1, n0)
    se = float(np.hypot(sa, sb))
    fark = float(auc_a) - float(auc_b)
    return {"fark": fark, "alt": fark - z * se, "ust": fark + z * se, "se": se, "n": float(n1) + float(n0),
            "eslestirilmemis": True, "yontem": "Hanley-McNeil, bağımsızlık varsayımı (muhafazakâr)"}


def damitma_kaynak_hukmu(fark: float, alt: float, esik: float = P13_ESIK) -> str:
    """KURAL-DK (D16 − TD16): |fark| < eşik → HAVUZDAN_DEGIL; ≥ eşik ve alt > 0 → HAVUZ_KATKI_VERIYOR; ≥ eşik ama aralık
    0'ı kapsıyor → BELIRSIZ; ≤ −eşik → HAVUZ_GERIDE (aynı reçetede küçük model daha iyi). Son iki dal ön-kayıtta adı
    konmamış köşelerdir (P13 KURAL-K'nin `kaynak_hukmu` ile aynı yapı). Tur-134 (BULGU-134-O4): sonlu olmayan fark
    → OLCULEMEDI (eskiden `(nan, nan)` HAVUZ_GERIDE)."""
    if not np.isfinite(fark):
        return "OLCULEMEDI"
    if abs(fark) < esik:
        return "HAVUZDAN_DEGIL"
    if fark >= esik:
        return "HAVUZ_KATKI_VERIYOR" if alt > 0 else "BELIRSIZ"
    return "HAVUZ_GERIDE"


def ust_hukmu(fark: float, alt: float, esik: float = P13_ESIK) -> str:
    """KURAL-Ü: fark ≥ eşik VE alt sınır > 0 → DAHA_IYI; fark ≥ −eşik → ESIT; aksi GERIDE (sınırlar dahil).

    Tur-134 (BULGU-134-O4, Gemini 6. denetim): `parametre_katki_hukmu`ndaki sonluluk koruması bu kardeşte yoktu —
    `ust_hukmu(nan, nan)` GERIDE, `(0,05, nan)` ESIT veriyordu. Sonlu olmayan fark → OLCULEMEDI; eşiği geçen farkta
    sonlu olmayan alt sınır → BELIRSIZ (aralıksız hüküm kurulmaz)."""
    if not np.isfinite(fark):
        return "OLCULEMEDI"
    if fark >= esik and not np.isfinite(alt):
        return "BELIRSIZ"
    if fark >= esik and alt > 0:
        return "DAHA_IYI"
    return "ESIT" if fark >= -esik else "GERIDE"


def parametre_katki_hukmu(fark: float, alt: float, esik: float = P13_ESIK) -> str:
    """KURAL-P (P17, D17 − TD17, C'de, eşleştirilmiş): fark ≥ eşik VE alt > 0 → KATKI_VAR; |fark| < eşik → KATKI_YOK;
    fark ≤ −eşik → GERIDE; fark ≥ eşik ama aralık 0'ı kapsıyor → BELIRSIZ (hüküm kurulmaz). `ust_hukmu`ndan farkı son
    daldır: orada "≥ eşik, alt ≤ 0" ESIT'e düşer, burada ön-kayıt onu AYRICA adlandırır (eşiği geçen ama belirsiz bir farkı
    "katkı yok" diye okumak yanlış olurdu). Sonlu olmayan fark → OLCULEMEDI (NaN karşılaştırmaları sessizce GERIDE'ye
    düşerdi); sonlu olmayan alt sınır eşiği geçen farkı BELIRSIZ bırakır (aralıksız hüküm kurulmaz)."""
    if not np.isfinite(fark):
        return "OLCULEMEDI"
    if fark >= esik:
        return "KATKI_VAR" if alt > 0 else "BELIRSIZ"
    return "KATKI_YOK" if fark > -esik else "GERIDE"


def kaynak_hukmu(fark: float, alt: float, esik: float = P13_ESIK) -> str:
    """KURAL-K (U3 − W3): |fark| < eşik → GENIS_YOLDAN; ≥ eşik ve alt > 0 → HAVUZ_KATKI; ≤ −eşik → 27B_GENIS_DAHA_IYI;
    ≥ eşik ama aralık 0'ı kapsıyor → BELIRSIZ (ön-kayıtta tanımsız kalan köşe; hüküm kurulmaz).
    Tur-134 (BULGU-134-O4): `kaynak_hukmu(nan, nan)` "27B_GENIS_DAHA_IYI" veriyordu → sonlu olmayan fark OLCULEMEDI."""
    if not np.isfinite(fark):
        return "OLCULEMEDI"
    if abs(fark) < esik:
        return "GENIS_YOLDAN"
    if fark >= esik:
        return "HAVUZ_KATKI" if alt > 0 else "BELIRSIZ"
    return "27B_GENIS_DAHA_IYI"


def kapi_13a(farklar: list[float], esik: float = P13_KAPI_A) -> bool:
    """KAPI-13a: kopyada tohumlar üzerinden ortalama AUC₃_B(K1) − AUC₃_B(K0) ≥ eşik (boş liste → geçmez)."""
    return bool(farklar) and float(np.mean(farklar)) >= esik


def kiyas(kollar: dict[str, str], ek_test: str, veri: str, epok: int, ciftler: list[tuple[str, str]],
          tekrar: int = P13_TEKRAR, lr_kolu: bool = True) -> dict[str, Any]:
    """Kolların kayıt dizinlerindeki `p_ek_epok{epok}.npy` (+ `p_ek_kal_…`) dosyalarından taze testte AUC, Brier, BSS ve
    istenen çiftler için eşleştirilmiş önyükleme. BSS'nin sabit tahmini EĞİTİM taban oranıdır (döngüyle aynı). `lr_kolu`:
    aynı eğitim satırlarında lojistik regresyon (sklearn varsa) "LR" adıyla eklenir — cetvel."""
    from research import tur117_colab as C

    z = np.load(ek_test, allow_pickle=False)
    y = z["y"].astype(float)
    v = C.veri_yukle(veri, dogrulama=0.1)
    taban = float(np.mean(v["ytr"]))
    sabit = float(np.mean((y - taban) ** 2))
    p: dict[str, Any] = {}
    out: dict[str, Any] = {"epok": int(epok), "n": int(len(y)), "taban_egitim": taban, "taban_test": float(y.mean()),
                           "brier_sabit": sabit, "kollar": {}, "ciftler": {}}
    for ad, dizin in kollar.items():
        d = Path(dizin)
        p[ad] = np.load(d / f"p_ek_epok{int(epok):02d}.npy").astype(float)
        if len(p[ad]) != len(y):
            raise ValueError(f"{ad}: {len(p[ad])} satır ↔ test {len(y)}")
        k = {"auc": auc_sirali(y, p[ad]), "brier": float(np.mean((p[ad] - y) ** 2))}
        k["bss"] = 1.0 - k["brier"] / sabit
        kal = d / f"p_ek_kal_epok{int(epok):02d}.npy"
        if kal.exists():
            pk = np.load(kal).astype(float)
            k["kalibre_bss"] = 1.0 - float(np.mean((pk - y) ** 2)) / sabit
        out["kollar"][ad] = k
    if lr_kolu:
        try:
            from sklearn.linear_model import LogisticRegression

            Xek = (z["X"].astype(float) - v["mu"]) / v["sd"]
            p["LR"] = LogisticRegression(max_iter=3000).fit(v["Xtr"], v["ytr"]).predict_proba(Xek)[:, 1]
            out["kollar"]["LR"] = {"auc": auc_sirali(y, p["LR"]), "brier": float(np.mean((p["LR"] - y) ** 2))}
            out["kollar"]["LR"]["bss"] = 1.0 - out["kollar"]["LR"]["brier"] / sabit
        except ImportError:
            out["lr_yok"] = "sklearn kurulu değil"
    for a, b in ciftler:
        if a in p and b in p:
            out["ciftler"][f"{a}-{b}"] = eslestirilmis_onyukleme(y, p[a], p[b], tekrar)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--asama", required=True,
                    choices=["sayim", "uretec", "ogren", "tam", "kopya", "defter", "rapor", "kiyas"])
    ap.add_argument("--kollar", default="", help="kiyas: AD=kayıt_dizini,AD=… (virgülle)")
    ap.add_argument("--ek-test", default=str(OUT / "oynaklik_test20k.npz"), help="kiyas: taze test .npz'si")
    ap.add_argument("--epok", type=int, default=3, help="kiyas: hangi epok sonunun olasılıkları")
    ap.add_argument("--ciftler", default="", help="kiyas: A-B,… (A − B farkı)")
    ap.add_argument("--tekrar", type=int, default=P13_TEKRAR)
    ap.add_argument("--cikti", default="", help="kiyas: sonucun yazılacağı .json (boşsa yalnız basılır)")
    ap.add_argument("--yapi", default="peta_tohum")
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--veri", default=str(Path.home() / "nihai_hist" / "tur118" / "oynaklik_10k.npz"))
    ap.add_argument("--lr-lora", type=float, default=None)
    ap.add_argument("--adim", type=int, default=0)
    ap.add_argument("--adim-siniri", type=int, default=0)
    ap.add_argument("--satir", type=int, default=16)
    ap.add_argument("--is-parcacigi", type=int, default=4)
    ap.add_argument("--parca-uzman", type=int, default=PARCA_UZMAN)
    ap.add_argument("--aygit", default="cpu", help="yalnız `tam` aşaması: varsayılan cpu; cuda yalnız açıkça istenirse (Colab)")
    a = ap.parse_args(argv)
    if not neural.TORCH_AVAILABLE:
        print("torch yok")
        return 1
    if a.asama == "sayim":
        r = {"peta_tohum": sayim(TIER, {}, 96), "tera_tohum2": sayim("quant_transformer_tera", {}, 96)}
        r["bellek_kaba_tahmin_gb"] = {"peta_tohum": bellek(sayim(TIER, {}, 25))}
        _yaz("sayim", r)
        print(json.dumps(r, ensure_ascii=False, indent=1))
    elif a.asama == "uretec":
        uretec_olcum()
    elif a.asama == "ogren":
        ogren(is_parcacigi=a.is_parcacigi)
    elif a.asama == "tam":
        tam(a.yapi, a.satir, adim=a.adim, is_parcacigi=a.is_parcacigi, parca_uzman=a.parca_uzman, aygit=a.aygit)
    elif a.asama == "kopya":
        kopya(a.yapi, a.tohum, a.veri, a.lr_lora, a.adim_siniri, a.is_parcacigi)
    elif a.asama == "defter":
        defter()
    elif a.asama == "kiyas":
        kollar = dict(s.split("=", 1) for s in a.kollar.split(",") if s)
        ciftler = [tuple(s.split("-", 1)) for s in a.ciftler.split(",") if s]
        r = kiyas(kollar, a.ek_test, a.veri, a.epok, [(x[0], x[1]) for x in ciftler], a.tekrar)
        if a.cikti:
            Path(a.cikti).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        print("KIYAS", json.dumps(r, ensure_ascii=False), flush=True)
    else:
        rapor()
    return 0


if __name__ == "__main__":
    ensure_utf8_stdout()
    raise SystemExit(main())
