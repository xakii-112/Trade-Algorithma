# ÖN-KAYIT — Quant portföyü İLERİ sınaması (2026-11-18)

Bu belge kilitlendikten sonra DÜZENLENMEZ (SHA-256'sı `research/ileri_quant_portfoy_kilit.json`da). Ölçüm kodu
`research/ileri_quant_portfoy.py`; Tur-121/122 raporları gerekçeyi taşır.

## 1. Soru

Canlı quant motoru (Tur-97 `quant_trend`: 21/63/252 gün TSMOM, 3σ İZLEYEN stop, sembol başı risk boyutu, paylaşılan tavan)
ile iki alternatif tasarım, kilit gününden SONRA gerçekleşen veride aynı evrende nasıl ayrışıyor?

- **P1 — çıkış kuralı:** sinyal çıkışlı motor (`q1`: izleyen stop kapalı, başlangıç 3σ stopu sabit, skor ≤ 0 → ertesi açılışta
  çık) ↔ canlı motor (`q0`). Tur-101 dört tarihsel pencerede ve Tur-121'in teşhisi bağımsız bir kurucuyla aynı yönü gösterdi;
  hepsi SONRADAN gözlemdir → karar yalnız ileri veride.
- **P2 — kurgu + sinyal:** hedef-ağırlık portföyü EWMAC skoruyla (`tw_ewmac`, Tur-121 kurucusu, Tur-122'de plan varsayılanı) ↔
  canlı motor (`q0`).

## 2. Evren, veri, kollar

- Evren: kilit günündeki `.env` `STREAM_SYMBOLS` (ABD_izleme, 30 sembol), Tur-97 kusur kuralıyla (`kusur_nedeni`) dışlananlar
  hariç; liste kilitte donar ve sonradan DEĞİŞMEZ (canlı izleme listesi değişse bile).
- Veri: yfinance günlük, düzeltilmiş (temettü + bölünme), Tur-96 hazırlığı (bayat bar, aralık onarımı, ölçek). Sınamaya özel
  önbellek; Tur-96/121 araştırma önbelleğine dokunulmaz. Yalnız TAMAMLANMIŞ günler (güncelleme gününün barı alınmaz).
- Kollar (9): `q0`, `q1` (Tur-101 portföy döngüsü, liste sırası, canlı tavanlar) · hedef-ağırlık kurucusu yedi aileyle:
  `tw_tsmom`, `tw_ewmac`, `tw_kirilim`, `tw_birlesik`, `tw_kesitsel`, `tw_donus`, `tw_yuksek52` (Tur-121 `Ayar()`: σ hedefi
  %15, isim 0,25 / grup 0,75 / brüt 2,0, bant 0,25, maliyet 0,001, uzun-yalnız). Birincil karşılaştırmalar yalnız P1 ve P2;
  diğer yedi kol BİLGİDİR (kapısız).
- İleri getiri: kayıt gününden (2026-11-18) SONRAKİ kapanışlar (ilki 2026-11-19 — pozisyonu 2026-11-18 kapanışında, yani kilit
  anından sonra karar verilen gün).

## 3. Kilit (davranışsal) ve güncelleme

- Kilit günü verisinin dondurulmuş kopyası (KANARYA) üzerinde her kolun 2018-01-01 → kayıt günü getirileri parmak iziyle
  saklanır. Her `guncelle` önce kodu kanaryada yeniden koşar; tek bir kolun tek bir günü farklıysa (kod, `.env` risk ayarı ya
  da kurucu değişmiş) deftere HİÇBİR ŞEY yazılmaz ve fark basılır. Bu durumda karar operatörde: değişikliği geri almak ya da
  sınamayı o tarihte kapatıp YENİ bir ön-kayıtla yeniden kurmak (bu belge düzenlenmez).
- Defter yalnız sona eklenir; yazılmış her satır yeniden hesaplanır ve 1e-8 içinde aynı olmalıdır.
- Gece görevi `guncelle --en-az-gun 6` çağırır (haftada bir gerçek güncelleme).

## 4. Karar kuralı

- **H1 = 2029-11-18 (3 yıl): yalnız ARA rapor.** Karar yok, erken durdurma yok.
- **H2 = 2032-11-18 (6 yıl): birincil karar.** P1 ve P2 için ileri getirilerde eşleşik Sharpe farkının Memmel z'si; iki z'ye
  Holm (α = 0,05, tek yönlü). Holm'u geçen VE ΔSharpe > 0 olan karşılaştırma için canlıya geçiş ÖNERİLİR (P1: canlı motorda
  sinyal çıkışı; P2: hedef-ağırlık yürütücüsü). Öneri bir operatör kararıdır; bu sınama emir yolunu kendisi değiştirmez.
- Geçmeyen karşılaştırma "fark ayırt edilemedi" diye raporlanır — "eşit" ya da "kötü" diye DEĞİL.

## 5. Güç — bu sınamanın sınırı (önceden yazılır)

Ayırt edilebilir en küçük fark (MDE, %80 güç) kanarya penceresindeki (2018 → kayıt günü) eşleşik farkın standart hatasından
hesaplanır: `se_N = se_tarih · √(n_tarih / (252·N))`, `MDE = (z_α + 0,8416) · se_N`, z_α Holm'un ilk adımı için 1,96. Sayılar
kilitte (`mde`) durur. Tur-121 C penceresinde hedef-ağırlık ↔ motor farkının standart hatası ~0,45 Sharpe idi (8,7 yıl): bu,
6 yıllık ileri veride bile ancak ~1,5 Sharpe mertebesindeki farkın güvenle ayırt edilebileceği anlamına gelir; tarihsel
pencerelerde gözlenen fark 0,3–0,6'dır. Yani bu sınamanın en olası sonucu "ayırt edilemedi"dir. Değeri: (a) tarihsel üstünlüğün
ileride TERSİNE dönüp dönmediğini görmek, (b) canlı tasarım değişikliği gündeme geldiğinde örneklem-dışı kanıt biriktirmiş
olmak. Gücü artırmanın yolu evreni ya da süreyi büyütmektir; ikisi de YENİ bir ön-kayıt ister.

## 6. Bu sınama ne YAPMAZ

- Canlı karar/emir yolunu, `.env`i ya da `quant_trend` kuralını değiştirmez.
- Kollara sonradan kol eklemez/çıkarmaz; evreni güncellemez.
- Ara sonuçlara bakarak eşik, ufuk ya da maliyet değiştirmez.
