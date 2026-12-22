"""Tur-117b — 27,2 milyarlık TERA'yı ÜCRETSİZ Colab T4'te eğitilebilir kılan yerleşim: tohumdan yeniden üretilen taban +
düşük ranklı (LoRA) eğitim.

Neden (Tur-117 K3, gerçek T4 ölçümü): tam eğitim durumu 163 GB — VRAM'e (15,6), RAM'e (13,6) ve ücretsiz Drive'a (15)
sığmıyor; diskten blok akışıyla adım ≈88 dk ve durum oturumdan oturuma taşınamıyor. Ama RASTGELE İLKLENDİRİLMİŞ taban
ağırlıkları bilgi taşımaz: bir tohumdan her an birebir yeniden üretilebilir. Bu yerleşimde:

  · ≥ `esik` elemanlı her ağırlık tensörü (gruplu uzman matrisleri, dikkat, paylaşımlı uzman) hiçbir yerde SAKLANMAZ:
    her blok ileri geçişinde — ve gradyan noktalamanın geri geçişteki yeniden hesabında — `neural.py`'nin KENDİ blok
    kurucusuyla, blok tohumundan GPU'da yeniden üretilir (aynı ilklendirme dağılımı), üstüne eğitilebilir düşük ranklı
    fark eklenir: W = W0(tohum) + U·V. V=0 başlar → adım 0'da model, tam 27B rastgele modelin ta kendisidir.
  · Küçük tensörler (RMSNorm, LayerScale γ, yönlendirici, sapmalar, gömmeler, füzyon, başlıklar) TAM eğitilir.
  · Kayıt/devam durumu YALNIZ eğitilebilir kısımdır (r=4'te ≈0,3 milyar parametre) → birkaç GB; disk akışı yok.
  · W0'ı üreten RNG, `fork_rng` ile süreç RNG'sinden YALITILIR → dropout/DropPath akışı ve noktalamanın RNG
    koruması bozulmaz; aynı tohum = aynı taban (parmak izi kayda yazılır, uyuşmazsa devam reddedilir — farklı GPU
    modelinde CUDA RNG'si farklı sayı üretebilir).

DÜRÜSTLÜK: bu TAM-RANK 27B eğitimi DEĞİLDİR. Her adımda 27,2 milyar parametrenin hepsi hesaba girer, ama büyük matrislerin
yalnız düşük ranklı bir alt uzayı (ve küçük tensörlerin tamamı) öğrenir — Hu ve ark. (2021) LoRA yerleşimi, önceden
eğitilmiş taban yerine tohumlanmış RASTGELE taban ile. Öğrenme gücü tam eğitimden düşük olabilir (T3 ölçer). Kapasite bir
kenar iddiası değildir (ACI DERS #5).

ÖN-KAYIT (2026-11-07, bu yerleşimle hiçbir koşu yapılmadan ÖNCE yazıldı):
  T1 — eşdeğerlik: adım 0'da tohumlu model, aynı tohumlu blokları AÇIKÇA kurulmuş yoğun modelle aynı çıktıyı verir
       (|fark| ≤ 1e-5); V ≠ 0 iken de (W = W0 + U·V açıkça yazılarak) aynı çıktı ve V'nin gradyanı Uᵀ·∂L/∂W ile 1e-5 içinde.
  T2 — devam: `tur117_colab.kosu` döngüsünde kesintili = kesintisiz BİT-DENK (CPU, küçük TERA, iki yerleşim).
  T3 — öğrenebilirlik (yerel GPU, küçük TERA d=64/4 blok/32 uzman top-8, eşik 4.096, Tur-114 sentetik görevi,
       Bayes AUC 0,839, tohumlar 61-63, 20 epok, toplu iş 256, lr 1e-3, standart yerleşim = kırpmalı factored_momentum):
       tohumlu-LoRA (r=4) 3/3 tohumda test AUC ≥ 0,70 VE gövde ACIK → "rastgele taban + LoRA bu görevi öğreniyor"
       yazılır; aksi → yazılmaz. Bilgi kolu (kapısız): aynı modelin tam eğitimi (Tur-115 H7: 0,764).
  T4 — Colab T4'te TAM 27B (kullanıcının daha önce verdiği ölçüm izniyle, ≤30 dk): ≥3 eğitim adımı biter, tepe VRAM
       kartın altında kalır, kayıt ≤ 7,5 GB (ücretsiz Drive'da iki kayıt), kayıttan YENİ süreçte devam eden koşu
       kesintisiz koşuyla aynı kaybı üretir. Geçerse "27B ücretsiz Colab'da 10-12 saatlik döngülerle (düşük ranklı)
       eğitilebilir" yazılır.

İKİNCİ ÖN-KAYIT — T5 (2026-11-07 ~15:45; T1-T4 sonuçları görüldükten SONRA, T5'in hiçbir koşusu görülmeden yazıldı):
  Soru (Stop hook): tohumlu yerleşim TAM 27B ölçeğinde de öğreniyor mu? Kurulum: Colab T4, `--yapi tera_tohum`, Tur-114
  sentetik görevi (Bayes AUC 0,839), `--n-satir 3000` → 2.250 eğitim / 750 test, 1 epok = 36 adım (toplu iş 64), tohum 42,
  lr 1e-3, standart yerleşim (kırpmalı factored_momentum), `--deterministik 0` (≈86 sn/adım → ≈1 saat).
  KAPI: epok sonu test AUC ≥ 0,55 VE gövde ACIK → "tam 27B ölçeğinde öğrenme işareti var (erken, tek epok)" yazılır;
  aksi → yazılmaz ve tam ölçekte öğrenme gösterilememiş sayılır. Referans (kapısız): küçük TERA'nın 6.000 örneklik ilk
  epoğu 0,650 / 0,566 / 0,594 (T3 günlüğü); başlangıç AUC'si de kaydedilir.
  T5 SONUCU (koşudan sonra): ERKEN DURDURULDU, GEÇMEDİ — 4/8/12. adım kayıp ortalaması 1,466 → 1,777 → 2,321 (ıraksama),
  adım 126 → 226 sn; epok bitirilmedi.

ÜÇÜNCÜ ÖN-KAYIT — T5b (2026-11-07 ~16:45; T5'in ıraksaması görüldükten SONRA, T5b'nin hiçbir koşusu görülmeden yazıldı):
  Teşhis: mutlak adımlı optimizatörde W'nin adım başına GÖRELİ değişimi ≈ lr / |W0|; |W0| ~ 1/√d. T3'ün geçen küçük
  modelinde (d=64) lr 1e-3 ≈ %0,8/adım, tam TERA'da (d=2048) aynı lr ≈ %8/adım. T3 ile AYNI göreli adım için
  lr = 1e-3 · √(64/2048) ≈ 1,8e-4 (TEK fark; diğer her şey T5 ile aynı). KAPI T5 ile aynı: epok sonu test AUC ≥ 0,55 VE
  gövde ACIK. Ek (kapısız): eğitim kaybının seyri.
  T5b SONUCU (koşudan sonra): GEÇMEDİ — epok sonu AUC 0,646 (başlangıç 0,515; ≥0,55 sağlandı) AMA gövde KAPALI
  (p std 6,3e-6 < 1e-4; Brier 0,332 > taban 0,25): sıralama bilgisi öğrenildi, olasılık çıktısı açılmadı. Kayıp kararlı
  (1,08 → 1,02, ıraksama yok); adım 121 → 196 sn (yönlendirme dengesizleşiyor).

DÖRDÜNCÜ ÖN-KAYIT — T5c (2026-11-07 ~18:10; T5b sonucu görüldükten SONRA, T5c'nin hiçbir koşusu görülmeden yazıldı):
  Teşhis: T5b'de lr ölçeklemesi TÜM parametrelere uygulandı; gerekçe (|W0| ~ 1/√d) yalnız matrisler içindir. 1-B tensörler
  (LayerScale γ — gövdenin açılmasını belirleyen —, norm, sapma, sıcaklık) ölçekten bağımsızdır; onların lr'si T3'teki
  1e-3 kalmalıydı. (a) YEREL ÖN ADIM (kapısız teşhis, `--yapi tera_genis_tohum`: TERA genişliği d=2048, 2 blok, 32 uzman;
  yerel GPU, fp32, sentetik --n-satir 3000, 1 epok, bs 64, tohum 42): A = lr 1,8e-4 (T5b düzeni), B = lr 1,8e-4 +
  --lr-vektor 1e-3. B'nin p std'si A'nınkinin ≥10 katı VE B ACIK ise (b) koşulur. (b) T5c: T5b ile AYNI kurulum (tam 27B,
  Colab T4), tek fark --lr-vektor 1e-3. KAPI T5 ile aynı: epok sonu test AUC ≥ 0,55 VE gövde ACIK.
  T5c DURUMU: KOŞULMADI. (a) yerel ön adım 18:27'de başlatıldı; saniyeler içinde makine tepkisiz kalıp düzgün
  kapanmadan yeniden başladı (Windows Kernel-Power 41, 18:27:22) — çıktı yok. Yerel 8 GB kartta d=2048 tohumlu koşu
  kullanıcı onayı olmadan yinelenmez; (b) Colab'da tam 27B T5c ayrı karar.
  T5c KARARI (2026-11-07 ~18:55, T5c'nin hiçbir koşusu görülmeden): (a) ATLANDI (yerel makine riski); (b) doğrudan koşulur —
  tam 27B, Colab T4, T5b ile birebir aynı kurulum (sentetik --n-satir 3000, 1 epok = 36 adım, bs 64, tohum 42, standart,
  --deterministik 0, --lr 1,8e-4), TEK fark --lr-vektor 1e-3. KAPI değişmedi: epok sonu test AUC ≥ 0,55 VE gövde ACIK.
  T5c SONUCU (koşudan sonra): GEÇMEDİ — epok sonu AUC 0,642 (≥0,55 sağlandı) AMA gövde KAPALI (p std 2,47e-5 < 1e-4;
  T5b'nin 6,3e-6'sının 3,9 katı); Brier 0,332 → 0,281 (taban 0,25'ten kötü). Kayıp kararlı (1,056 → 1,034), adım
  125 → 225 sn. Teşhis yönü doğru, tek epok yetmedi; sıradaki ölçüm tam 27B'de çok döngü (yeni ön-kayıt gerekir).

BEŞİNCİ ÖN-KAYIT — T6 (2026-11-07 ~21:45; T5c sonucu görüldükten SONRA, T6'nın hiçbir koşusu görülmeden yazıldı):
  Soru: tam 27B'de eğitim UZAYINCA gövde açılıyor mu, ve bu eğitim döngü sınırından geçerek sürüyor mu? Kullanıcı kararı:
  model 27B'de kalır (küçük vekil yok). Kurulum T5c ile BİREBİR (tam 27B `--yapi tera_tohum`, Colab T4, sentetik
  --n-satir 3000 → 2.250 eğitim / 750 test, bs 64, tohum 42, standart, --deterministik 0, --lr 1,8e-4, --lr-vektor 1e-3),
  TEK fark --epok 4 (144 adım ≈ bir 10–12 saatlik döngü). İKİ DÖNGÜ: döngü 1 `--adim-siniri 72` (2 epok sonra kayıt ve
  çıkış), döngü 2 aynı komut sınırsız (son kayıttan devam, 144. adıma kadar). KAPI (T5 ile aynı): SON epok (4) sonunda
  test AUC ≥ 0,55 VE gövde ACIK (p std ≥ 1e-4). Ek (kapısız): epok başına AUC/p std/Brier seyri; döngü 2 "DEVAM ... adım 72"
  basmalı. Durdurma kuralı yalnız ıraksama (4'lü kayıp ortalaması > 1,5) ya da oturum kopmasıdır; ara metrikler görülerek
  koşu kısaltılmaz/uzatılmaz, kurulum değiştirilmez.
  T6 SONUCU (koşudan sonra): GEÇMEDİ — son epok AUC 0,529 (< 0,55) VE gövde KAPALI (p std 1,31e-5). Epok seyri AUC
  0,637 · 0,641 · 0,583 · 0,529; p std 1,26e-5 · 3,42e-5 · 1,67e-5 · 1,31e-5; eğitim kaybı 1,069 → 0,987. Uzun eğitim
  gövdeyi açmadı; ayrım 2. epoktan sonra kayboldu. Döngü devri çalıştı: döngü 1 adım 72'de kayıtla çıktı, döngü 2 yeni
  süreçte "DEVAM: kayit_000000072" ile sürüp 144'te bitti. Adım süresi 138 → ~380 sn, yeni süreçte sıfırlanmadı.

ALTINCI ÖN-KAYIT — T7 (2026-11-08 ~10:40; T6 sonucu ve T6 kaydının teşhisi görüldükten SONRA, T7'nin hiçbir koşusu görülmeden):
  Teşhis (T6 son kaydı, eğitimsiz okuma): LayerScale γ 1e-4 → ort. 0,0065 (en çok 0,081) büyümüş — gövde katmanları
  öğreniyor; ama başlıkların SON katmanı (`direction_head.net.3.weight`, 2×512) norm 0,78 ≈ ilk değerinde. T5b'den beri
  genişlik ölçeklemesi (lr·√(64/2048) = 1,8e-4) TÜM matrislere uygulandı; gerekçe (|W0| ~ 1/√fan_in) yalnız fan_in'i d ile
  büyüyen matrisler içindir. Başlık çıkış katmanının fan_in'i (512) küçük TERA'da da aynıdır → T3'teki 1e-3 kalmalıydı.
  Çıktı yayılımı (p std) bu katmanın büyüklüğüyle doğrudan ölçeklenir. T7: T5c ile BİREBİR (tam 27B, Colab T4, sentetik
  --n-satir 3000, 1 epok = 36 adım, bs 64, tohum 42, standart, --deterministik 0, --lr 1,8e-4, --lr-vektor 1e-3), TEK fark
  `--lr-cikis 1e-3` (yalnız her `*_head` modülünün son doğrusal katmanının ağırlığı). KAPI T5 ile aynı: epok sonu test
  AUC ≥ 0,55 VE gövde ACIK (p std ≥ 1e-4). Durdurma yalnız ıraksama (4'lü kayıp > 1,5) ya da oturum kopması.
  T7 SONUCU (koşudan sonra): GEÇMEDİ — AUC 0,592 (≥0,55) AMA gövde KAPALI (p std 2,77e-5; T5c 2,47e-5 → yalnız 1,12×).
  Çıkış katmanı lr'si 5,6 kat artınca yayılım neredeyse değişmedi → TEŞHİS ÇÜRÜDÜ: darboğaz çıkış katmanı değil, temsilin
  örnekler arası değişkenliği (yukarı akış). Kayıp 12–16. adımda 1,23–1,30'a çıkıp 1,05'e döndü (eşik 1,5 aşılmadı).

YEDİNCİ ÖN-KAYIT — T8 (2026-11-08 ~12:35; T7 sonucu ve aşağıdaki EĞİTİMSİZ ölçüm görüldükten SONRA, T8'in hiçbir koşusu
  görülmeden yazıldı): Ölçüm (tam 27B tera_tohum, Colab T4, aynı tohum/veri, eğitim YOK, yalnız γ doldurularak): γ=1e-4
  (mimari) p std 1,99e-6 KAPALI · γ=0,01 3,44e-4 ACIK · γ=0,1 1,17e-3 ACIK (AUC 0,515/0,531/0,510 — yazı-tura). T6'da γ
  eğitimle ort. 0,0065'e çıkabilmişti → donuk rastgele blokların katkısı [CLS]'e ulaşmıyordu; darboğaz γ başlangıcı.
  T8: T5c ile BİREBİR (tam 27B, Colab T4, sentetik --n-satir 3000, 1 epok = 36 adım, bs 64, tohum 42, standart,
  --deterministik 0, --lr 1,8e-4, --lr-vektor 1e-3; --lr-cikis YOK), TEK fark `--gamma-baslangic 0.1`. KAPI aynı: epok sonu
  test AUC ≥ 0,55 VE gövde ACIK. AÇIK YAZILIR: ACIK koşulu başlangıçta yapı gereği sağlanıyor (1,17e-3); bu koşuda bilgi
  taşıyan koşul AUC ≥ 0,55 ve yayılımın eğitimden sonra da eşik üstünde KALMASIDIR. Ek (kapısız): Brier < 0,25 (taban-oranı
  yenmek). Durdurma yalnız ıraksama (4'lü kayıp > 1,5) ya da oturum kopması.
  T8 SONUCU (koşudan sonra): GEÇMEDİ — AUC 0,568 (≥0,55 SAĞLANDI) AMA p std 8,31e-5 < 1e-4 → KAPALI (eşiğin %83'ü). Yayılım
  eğitimde 1,17e-3 → 8,3e-5 (14× küçüldü), Brier 0,262 → 0,358 (sabit tahminden KÖTÜ); kayıp 1,116 → 1,048, 16. adımda 1,17.

SEKİZİNCİ ÖN-KAYIT — T9 (2026-11-08 ~14:50; T8 sonucu görüldükten SONRA, T9'un hiçbir koşusu görülmeden yazıldı):
  Teşhis: T8'de yayılım eğitimle çöktü ve Brier sabit tahmini kötüleştirdi → büyük matrislerin adımı çıktının ORTALAMASINI
  savuruyor. Mutlak (Adam benzeri) adımda her eleman ~lr oynar; fan_in n'li bir matrisin çıktısı adım başına ~lr·n kadar
  EŞYÖNLÜ değişebilir → aynı göreli değişim için lr ∝ 1/n gerekir (μP/Adam), √ değil. T3'ün d=64'teki 1e-3'ü d=2048'e
  1e-3·64/2048 = 3,125e-5 olarak taşınır (T5b'nin 1,8e-4'ü bunun 5,8 katıydı). fan_in'i genişlikle büyümeyen başlık çıkış
  katmanı 1e-3 kalır (T7'nin `--lr-cikis` gerekçesi). T9 = T8 ile BİREBİR (γ 0,1, --lr-vektor 1e-3, sentetik 3000, 1 epok =
  36 adım, bs 64, tohum 42, standart, --deterministik 0), farklar TEK İLKEDEN: `--lr 3.125e-5 --lr-cikis 1e-3`. Bilinen sapma:
  gömme tensörleri (pos/cls/scale/tokenizer) de 3,125e-5 alır (μP onlara sabit lr der). KAPI aynı: epok sonu test AUC ≥ 0,55
  VE gövde ACIK. Ek (kapısız): Brier < 0,25. Durdurma yalnız ıraksama (4'lü kayıp > 1,5) ya da oturum kopması.
  T9 SONUCU (koşudan sonra): GEÇTİ — AUC 0,582 (≥0,55) VE gövde ACIK (p std 5,62e-4 ≥ 1e-4). Yayılım eğitimde 1,17e-3 →
  5,6e-4 (T8'de 14× çökmüştü, burada 2×); kayıp 1,054 → 0,992, sıçrama yok. Ek ölçüt Brier < 0,25 SAĞLANMADI (0,278).
  Sınırlar: sentetik görev (Bayes 0,839), tek epok, tek tohum; ACIK koşulu başlangıçta yapı gereği sağlanıyordu (ön-kayıtta
  yazılı). Tam 27B'de ön-kayıtlı öğrenme kapısını geçen İLK koşu.

DOKUZUNCU ÖN-KAYIT — T10 (2026-11-08 ~17:25; T9 sonucu görüldükten SONRA, T10'un hiçbir koşusu görülmeden yazıldı):
  Soru: düzeltilmiş tam 27B reçetesi GERÇEK piyasa verisinde, kullanıcının 10–12 saatlik döngü düzeniyle işe yarar mı?
  Veri: projenin canlı 1 dk kümesi (`data/colab_veri.npz`, 16.198 satır × 25 özellik, kronolojik; ilk %80 = 12.958 eğitim,
  purge 35, son 3.205 test; test taban oranı 0,497). Kurulum = T9 reçetesi (tam 27B tera_tohum, --gamma-baslangic 0.1,
  --lr 3.125e-5, --lr-cikis 1e-3, --lr-vektor 1e-3, bs 64, tohum 42, standart, --deterministik 0), --epok 1 (202 adım),
  --sure-saat 10.5 (varsayılan), --kayit-dk 60. Döngü 1 süre bütçesiyle kayıt alıp çıkar (neden "sure"), döngü 2 aynı komutla
  devam edip epoğu bitirir. KAPI (aynı): epok sonu test AUC ≥ 0,55 VE gövde ACIK. Ek (kapısız): Brier < test taban-oran
  Brier'i (≈0,250). ÖNSEL BEKLENTİ (koşudan önce yazılır): bu veri ailesinde projenin önceki ölçümleri (deep_mlp OOS-AUC
  0,525–0,537; 282M'de beceri yok, Tur-107/114) kenar bulmadı → kapının GEÇMEMESİ beklenir; sonuç hangi yönde olursa olsun
  yazılır. Durdurma yalnız ıraksama (4'lü kayıp > 1,5) ya da oturum kopması.
  T10 DURUMU (koşudan sonra): YARIDA — OTURUM KOPMASI. Adım 16/32/48/64 kayıp 1,060/1,029/1,010/1,006 (adım 131 → 279 sn);
  ~20:57'de çalışma zamanı Colab Pro'nun 24 saatlik azami ömrüne ulaşıp kapandı, yeni makinede /content boş → kayıt (adım 62)
  silindi, kapı ölçülemedi. Yeniden koşu kayıt dizini Google Drive'da olacak şekilde (kullanıcı onayıyla) yapılmalı.
  T10b (2026-11-08 ~22:00): AYNI ön-kayıt ve kurulum, taze çalışma zamanında (21:41'de bağlandı → 24 sa ömür ~14 sa'lik koşuya
  yeter); Drive onayı beklendiği için kayıt yine /content'te — döngü 1 → döngü 2 devamı aynı makinede süreç yeniden başlatmasıdır.
  İlk koşunun adım 16–64 kayıpları görüldü; değerlendirme metriği görülmedi. Kapı ve beklenti değişmedi.
  T10c (2026-11-08 22:24): kullanıcı Drive bağlantısını onayladı → T10b 20. dakikada durduruldu (kayıt yoktu), AYNI kurulum
  kayıt dizini `MyDrive/nihai_colab/kayit/t10` (Drive) ve --kayit-dk 180 ile yeniden başlatıldı (yalnız kayıt yeri/sıklığı
  farklı; ölçülen kurulum aynı). Artık makine kapansa bile yeni makinede aynı komut son kayıttan sürer.
  T10c DÖNGÜ 1: süre bütçesiyle adım 133'te durdu ("sure"), kayıt Drive'a yazıldı ve flush ile doğrulandı (123 + 133). Kayıp
  1,058 → 0,984, adım 129 → 430 sn. DÖNGÜ 2: eski makine silindi; yeni makinede drive.mount Google onayını yeniden istedi ve
  kullanıcı yokken iki kez zaman aşımına düştü → onay bekleniyor (operasyonel bulgu: her yeni çalışma zamanında Drive onayı).
  T10 SONUCU (koşudan sonra): GEÇMEDİ — gerçek veride test AUC 0,502 (yazı-tura), p std 3,0e-5 → KAPALI (başlangıç 6,8e-4,
  eğitimde çöktü), Brier 0,260 > taban ≈0,250. Önsel beklenti (kenar yok) doğrulandı. Döngü 2 kullanıcının yazılı izniyle
  verilen Drive onayından sonra YENİ makinede "DEVAM: kayit_000000133" ile sürüp adım 203'te bitti → makineler arası devam
  tam 27B'de kanıtlandı. Kayıp 1,058 → 0,969–0,988 (eğitim kaybı 0,998); düşüş test ayrımına dönüşmedi.

DENETİM NOTU — Tur-119 (2026-11-10, T1–T11 bittikten SONRA; `research/tur119_denetim.py`, docs/TUR119_RAPORU_2026-11-10.md):
  T5–T11'in hepsi iki kusurla koştu ve yukarıdaki sonuçlar onlarla birlikte okunmalıdır. (1) Girdi hattı: `scale_type_embed`
  N(0,1) kuruluyordu ve bütün özellikler aynı ölçek kimliğini taşıdığı için token enerjisinin %99,65'i tek sabit vektördü
  (tam genişlikte ölçüldü; örneğe bağlı pay %0,018) → T7'nin "darboğaz yukarı akışta" teşhisinin ve dar çıktı yayılımının
  (p std ~1e-4) aday kök nedeni; T9'un "bilinen sapma"sı (gömme tensörlerinin 32 kat küçük lr'si) aynı hattı donduruyordu.
  (2) Hız: gönderimin dengesiz yolu geri geçişte aktif uzman başına ağırlık tensörü boyutunda bellek trafiği üretiyordu →
  adım süresinin 86 → 430 sn büyümesi ve L4'ün hızlanmaması bununla tutarlı. İkisi de düzeltildi (`--olcek-gomme-std`,
  `--lr-gomme`, katmanlı gönderim); tanı kopyasında ön-kayıtlı kural geçti, TAM 27B'de henüz ÖLÇÜLMEDİ (sıradaki koşu: T12).

Kullanım: python -m research.tur117_tohumlu --asama sayim|ogren|rapor  (Colab tarafı: tur117_colab --yapi tera_tohum)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from nihai.ai import neural  # noqa: E402
from nihai.console import ensure_utf8_stdout  # noqa: E402

torch = neural.torch
nn = neural.nn
OUT = Path.home() / "nihai_hist" / "tur117"

ESIK = 1 << 20          # ≥ 1.048.576 eleman → tohumdan üretilir + LoRA; altı tam eğitilir
RANK = 4
_BLOK_CARPAN = 1_000_003


def _anahtar(ad: str) -> str:
    return ad.replace(".", "__")


def _parmak_izi(t: Any) -> float:
    """Tensörün ilk 4.096 elemanının float64 toplamı — tabanın aynı üretildiğinin ucuz tanığı."""
    return round(float(t.detach().reshape(-1)[:4096].double().sum()), 9)


_EK_CARPAN = 1_000_003
_EK_ADIM = 7_919


def ek_tohumu(blok_tohumu: int, tuz: int) -> int:
    """Tur-181 ek katmanının U₂ üretecinin tohumu. İlk katmanın üreteci `blok_tohumu ^ 0x5EED`dir; tuz ≥ 1 olduğundan bu
    değer onunla çakışmaz (çarpım + tuz·adım, 63 bite indirgenmiş), farklı tuzlar farklı U₂ verir."""
    return int(((int(blok_tohumu) ^ 0x5EED) * _EK_CARPAN + _EK_ADIM * int(tuz)) % (2 ** 63 - 1))


def ek_topla(w: Any, u: Any, v: Any) -> Any:
    """w + U·V tek çekirdekte (`addmm`/`baddbmm`): çarpım ayrı bir W boyutlu geçici tensör üretmez (TERA'da uzman matrisi
    başına ≈1 GB). V = 0 iken sonuç w'nin TA KENDİSİDİR (β=1·w + 0) → ekleme anında model bit-denk kalır."""
    if u.ndim == 2:
        return torch.addmm(w, u, v)
    if u.ndim == 3:
        return torch.baddbmm(w, u, v)
    return w + torch.matmul(u, v)


def model_ek_katman(model: Any, rank: int, tuz: int) -> list[str]:
    """Tur-181: tohumlu modelin HER bloğuna (`TohumBlok`) aynı rank ve tuzla ek düşük ranklı katman ekler; eklenen
    parametrelerin TAM state_dict anahtarlarını (`blocks.<i>.ek_v.<j>.<ad>`) döndürür. Model tohumlu değilse durur."""
    bloklar = list(getattr(model, "blocks", []))
    if not bloklar or not all(hasattr(b, "ek_katman_ekle") for b in bloklar):
        raise ValueError("ek katman yalnız Tur-117b tohumlu modele (TohumBlok blokları) eklenir")
    anahtarlar: list[str] = []
    for i, b in enumerate(bloklar):
        anahtarlar += [f"blocks.{i}.{k}" for k in b.ek_katman_ekle(int(rank), int(tuz))]
    model.ek_katmanlar = list(getattr(model, "ek_katmanlar", [])) + [(int(rank), int(tuz))]
    return anahtarlar


if neural.TORCH_AVAILABLE:
    class TohumBlok(nn.Module):
        """Tek TERA bloğu: büyük ağırlıklar her çağrıda tohumdan üretilir, üstüne U·V; küçükler `kucuk`ta eğitilir."""

        def __init__(self, kurucu: Callable[[], Any], tohum: int, rank: int, esik: int, dev: Any) -> None:
            super().__init__()
            self._kurucu = kurucu
            self.tohum = int(tohum)
            self.rank = int(rank)
            self.esik = int(esik)
            taban = self._taban(dev)
            self.kucuk = nn.ParameterDict()
            self.lora_v = nn.ParameterDict()
            self.buyuk: list[str] = []
            izler: list[float] = []
            g = torch.Generator(device="cpu").manual_seed(self.tohum ^ 0x5EED)
            for ad, p in taban.named_parameters():
                k = _anahtar(ad)
                if p.ndim >= 2 and p.numel() >= self.esik:
                    self.buyuk.append(ad)
                    izler.append(_parmak_izi(p))
                    *on, m, n = p.shape
                    # U rastgele (std 1/√r → V'nin mutlak adımı W'yi ≈ lr kadar oynatır), V=0 → başlangıçta W = W0
                    # U SABİTTİR ve CPU üretecinden (platformdan bağımsız) her kurulumda aynı gelir → kayda GİRMEZ
                    u = torch.randn(*on, m, self.rank, generator=g) / math.sqrt(self.rank)
                    self.register_buffer("lu__" + k, u.to(dev), persistent=False)
                    self.lora_v[k] = nn.Parameter(torch.zeros(*on, self.rank, n, device=dev))
                else:
                    self.kucuk[k] = nn.Parameter(p.detach().clone())
            self.tampon_adlari = [ad for ad, _ in taban.named_buffers()]
            for ad, b in taban.named_buffers():
                self.register_buffer("tb__" + _anahtar(ad), b.detach().clone())
            self.parmak_izi = round(sum(izler), 6)
            self.ffn: Any = SimpleNamespace(balance_loss=None, z_loss=None)
            # Tur-181: mevcut U·V'nin ÜSTÜNE yazılan ek düşük ranklı katmanlar (`ek_katman_ekle`). Boş liste parametre
            # taşımaz → eklenmemiş bloğun state_dict anahtarları ve çıktısı Tur-117b ile BİREBİR aynıdır.
            self.ek_v = nn.ModuleList()
            self.ek_katmanlar: list[tuple[int, int]] = []
            del taban

        def ek_katman_ekle(self, rank: int, tuz: int) -> list[str]:
            """Tur-181 — "eksik kalan ağırlıklar": rank-r farkın öğrenemediği yönler için büyük matrislerin HER birine YENİ bir
            düşük ranklı fark ekler: W = W0 + U·V + U₂·V₂. U₂ yeni bir CPU üretecinden (blok tohumu ⊕ `tuz`) gelir ve U gibi
            SABİTTİR, kayda girmez (aynı tuzla her makinede aynı); V₂ = 0 başlar → ekleme anında blok, eklemeden önceki
            blokla BİT-DENK çıktı verir (`addmm(w, U₂, 0) = w`). Mevcut V ve küçük tensörler eğitilmeye devam eder. Eklenen
            parametrelerin `ek_v.<j>.<ad>` anahtarlarını döndürür."""
            if int(rank) <= 0 or int(tuz) <= 0:
                raise ValueError(f"ek katman rank ve tuzu pozitif olmalı — {rank!r}, {tuz!r}")
            if any(int(tuz) == t for _, t in self.ek_katmanlar):
                raise ValueError(f"tuz {tuz} bu blokta zaten kullanıldı (aynı U₂ iki kez eklenirdi)")
            j = len(self.ek_v)
            g = torch.Generator(device="cpu").manual_seed(ek_tohumu(self.tohum, int(tuz)))
            vd = nn.ParameterDict()
            for ad in self.buyuk:
                k = _anahtar(ad)
                u1 = getattr(self, "lu__" + k)
                v1 = self.lora_v[k]
                *on, m, _ = u1.shape
                n = v1.shape[-1]
                u = torch.randn(*on, m, int(rank), generator=g) / math.sqrt(int(rank))
                self.register_buffer(f"eu{j}__{k}", u.to(u1.device), persistent=False)
                vd[k] = nn.Parameter(torch.zeros(*on, int(rank), n, device=v1.device, dtype=v1.dtype))
            self.ek_v.append(vd)
            self.ek_katmanlar.append((int(rank), int(tuz)))
            return [f"ek_v.{j}.{k}" for k in vd.keys()]

        def _taban(self, dev: Any) -> Any:
            cihazlar = [dev.index if dev.index is not None else torch.cuda.current_device()] \
                if dev.type == "cuda" else []
            with torch.random.fork_rng(devices=cihazlar):
                torch.manual_seed(self.tohum)
                with torch.device(dev):
                    return self._kurucu()

        def agirlik(self, ad: str, w0: Any) -> Any:
            k = _anahtar(ad)
            w = w0 + torch.matmul(getattr(self, "lu__" + k), self.lora_v[k])
            ek_v: list[Any] = list(self.ek_v)             # ParameterDict listesi (ModuleList tipi indekslenmez)
            for j, vd in enumerate(ek_v):
                w = ek_topla(w, getattr(self, f"eu{j}__{k}"), vd[k])
            return w

        def forward(self, x: Any) -> Any:
            taban = self._taban(x.device)
            taban.train(self.training)
            params: dict[str, Any] = {}
            for ad, p in taban.named_parameters():
                k = _anahtar(ad)
                params[ad] = self.kucuk[k] if k in self.kucuk else self.agirlik(ad, p.detach())
            bufs = {ad: getattr(self, "tb__" + _anahtar(ad)) for ad in self.tampon_adlari}
            taban.to("meta")                       # W0 serbest: yalnız W = W0 + U·V yaşar
            out = torch.func.functional_call(taban, {**params, **bufs}, (x,))
            f = getattr(taban, "ffn", None)
            self.ffn = SimpleNamespace(balance_loss=getattr(f, "balance_loss", None),
                                       z_loss=getattr(f, "z_loss", None))
            return out
else:  # pragma: no cover
    TohumBlok = None  # type: ignore[assignment,misc]


def blok_kurucusu(tier: str, ov: dict[str, Any], i: int, n_blocks: int) -> Callable[[], Any]:
    """TERA'nın i. bloğunu neural.py'nin KENDİ kurucusuyla (aynı argüman, aynı DropPath oranı) kuran kapanış."""
    from research.tur117_colab import _kurucu

    k = _kurucu(tier, ov)
    dpm = float(k["drop_path_max"])
    dp = 0.0 if n_blocks == 1 else dpm * i / (n_blocks - 1)

    def kur() -> Any:
        return neural._TransformerBlockMoEXL(
            int(k["d_model"]), int(k["n_heads"]), int(k["expert_ffn"]), float(k["dropout"]), int(k["n_routed"]),
            int(k["top_k"]), int(k["shared_ffn"]), dp, router_balance=str(k["router_balance"]),
            grouped_experts=bool(k["grouped_experts"]))

    return kur


def tohumlu_model(tier: str, ov: dict[str, Any], names: list[str], tohum: int, dev: Any,
                  rank: int = RANK, esik: int = ESIK) -> Any:
    """Gövde dışı katmanlar (gömme, füzyon, başlıklar) `neural`ın kurucusuyla normal kurulur; bloklar `TohumBlok`."""
    from research.tur117_colab import _kurucu

    n_blocks = int(_kurucu(tier, ov)["n_blocks"])
    with torch.device(dev):
        model = neural._build_torch_model(tier, names, tohum, **{**ov, "n_blocks": 1})
    bloklar = [TohumBlok(blok_kurucusu(tier, ov, i, n_blocks), tohum * _BLOK_CARPAN + i + 1, rank, esik, dev)
               for i in range(n_blocks)]
    model.blocks = nn.ModuleList(bloklar)
    model.taban_parmak_izi = round(sum(b.parmak_izi for b in bloklar), 6)
    model.tohum_rank, model.tohum_esik = int(rank), int(esik)
    model.grad_checkpoint = True
    model.train()
    return model


# --------------------------------------------------------------------------- sayım (meta)
def tohum_sayim(tier: str = "quant_transformer_tera", ov: dict[str, Any] | None = None, f: int = 25,
                rank: int = RANK, esik: int = ESIK) -> dict[str, Any]:
    """Tam modeli `meta`da kurup eğitilebilir parametreyi ve kayıt boyutunu ŞEKİLDEN sayar (bellek ayırmaz)."""
    ov = dict(ov or {})
    names = [f"f{i}" for i in range(f)]
    with torch.device("meta"):
        m = neural._tier_class(tier)(names, **ov)
    toplam = egit = lora = tam = en_buyuk_blok = 0
    for ad, p in m.named_parameters():
        n = int(p.numel())
        toplam += n
        if ad.startswith("blocks.") and p.ndim >= 2 and n >= esik:
            *on, a, b = p.shape
            v = math.prod(on) * rank * b
            egit += v                       # V eğitilir; U sabit (tohumdan), kayda girmez
            lora += v + math.prod(on) * a * rank
        else:
            egit += n
            tam += n
    blok0 = sum(int(p.numel()) for ad, p in m.named_parameters() if ad.startswith("blocks.0."))
    en_buyuk_blok = blok0
    # kayıt: eğitilebilir fp32 + factored_momentum'un bf16 momentumu (2 bayt) ≈ 6·egit (U tohumdan gelir, kayda girmez)
    u_say = lora - (egit - tam)
    kayit = 6.0 * egit
    return {"toplam": toplam, "egitilebilir": egit, "tam_egitilen": tam, "lora_v": egit - tam, "lora_u_sabit": u_say,
            "egitilebilir_oran": round(egit / toplam, 5), "kayit_gb": round(kayit / 1e9, 2),
            "blok_param": en_buyuk_blok, "rank": rank, "esik": esik}


def tohum_bellek(tier_ov: tuple[str, dict[str, Any]], bs: int = 64, f: int = 25, amp: bool = False,
                 rank: int = RANK, esik: int = ESIK) -> dict[str, float]:
    """Tohumlu yerleşimin GPU belleği (GB) — KABA TAHMİN, Colab'da `olc` ölçer. Eğitilebilir kısım: ağırlık + gradyan
    (standart yerleşim) + bf16 momentum = 10 bayt/parametre; sabit U tamponları 4 bayt; bir bloğun çalışma kümesi en
    kötü 8 bayt/blok-parametre (W0 ile W aynı anda, sonra W ile ∂L/∂W); aktivasyonlar `aktivasyon_bayt`."""
    from research import tur117_colab as C

    tier, ov = tier_ov
    t = tohum_sayim(tier, ov, f, rank, esik)
    k = C._kurucu(tier, ov)
    s = {"f": f, "boyut": {a: k.get(a) for a in ("d_model", "n_blocks", "n_heads", "expert_ffn", "n_routed",
                                                 "top_k", "shared_ffn")}}
    parca = {"egitilebilir": 10.0 * t["egitilebilir"], "lora_u": 4.0 * t["lora_u_sabit"],
             "blok_calisma": 8.0 * t["blok_param"], "aktivasyon": C.aktivasyon_bayt(s, bs, amp)}
    out = {a: round(v / 1e9, 2) for a, v in parca.items()}
    out["toplam"] = round(sum(parca.values()) / 1e9, 2)
    out["kayit"] = t["kayit_gb"]
    return out


# --------------------------------------------------------------------------- T3 öğrenebilirlik
T3_TOHUMLAR = (61, 62, 63)
MINI: dict[str, Any] = dict(d_model=64, n_blocks=4, n_heads=4, expert_ffn=32, n_routed=32, top_k=8, shared_ffn=64,
                            fusion_hidden=128)
MINI_ESIK = 4096


def _yaz(ad: str, obj: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{ad}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def _oku(ad: str) -> Any:
    p = OUT / f"{ad}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def ogren(epok: int = 20, aygit: str | None = None, lr: float = 1e-3) -> dict[str, Any]:
    """T3 (ön-kayıtlı): küçük TERA, tohumlu-LoRA, sentetik görev; `tur117_colab.kosu` döngüsüyle (standart yerleşim,
    kırpmalı factored_momentum)."""
    from research import tur117_colab as C

    sonuc: dict[str, Any] = _oku("t3_ara") or {}
    for tohum in T3_TOHUMLAR:
        if str(tohum) in sonuc:
            continue
        dizin = OUT / f"t3_kayit_{tohum}"
        if dizin.exists():
            import shutil

            shutil.rmtree(dizin)
        argv = ["--asama", "kosu", "--yapi", "tera_mini_tohum", "--veri", "sentetik", "--epok", str(epok),
                "--kayit-dizini", str(dizin), "--yerlesim", "standart", "--lr", str(lr), "--tohum", str(tohum),
                "--gunluk", "1000", "--bs", "256"]
        if aygit:
            argv += ["--aygit", aygit]
        t0 = time.perf_counter()
        r = C.kosu(C.ayristirici().parse_args(argv))
        gec = r["durum"]["gecmis"]
        en_iyi = max(gec, key=lambda d: d["auc"])
        sonuc[str(tohum)] = {"son": gec[-1], "en_iyi_auc": en_iyi["auc"], "en_iyi_epok": en_iyi["epok"],
                             "sn": round(time.perf_counter() - t0, 1),
                             "egitilebilir": sum(int(p.numel()) for p in r["model"].parameters() if p.requires_grad),
                             "toplam": C.sayim("tera_mini_tohum", 24)["toplam"]}
        print("T3", tohum, sonuc[str(tohum)], flush=True)
        _yaz("t3_ara", sonuc)
    son = [sonuc[str(t)]["son"] for t in T3_TOHUMLAR]
    sonuc["kapi"] = {"auc_son": [round(s["auc"], 4) for s in son], "acik": [s["kod"] for s in son],
                     "gecti": bool(all(s["auc"] >= 0.70 and s["kod"] == "ACIK" for s in son))}
    _yaz("t3", sonuc)
    print(json.dumps(sonuc["kapi"], ensure_ascii=False), flush=True)
    return sonuc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--asama", required=True, choices=["sayim", "ogren"])
    ap.add_argument("--epok", type=int, default=20)
    ap.add_argument("--aygit", default=None)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args(argv)
    if not neural.TORCH_AVAILABLE:
        print("torch yok")
        return 1
    if a.asama == "sayim":
        r = {"tera_tohum_r4": tohum_sayim(), "tera_tohum_r8": tohum_sayim(rank=8)}
        _yaz("tohum_sayim", r)
        print(json.dumps(r, ensure_ascii=False, indent=1))
    else:
        ogren(a.epok, a.aygit, a.lr)
    return 0


if __name__ == "__main__":
    ensure_utf8_stdout()
    raise SystemExit(main())
