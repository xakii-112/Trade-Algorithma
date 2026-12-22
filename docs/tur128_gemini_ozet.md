# Tur-128 — Gemini 3. tur (zorlayıcı denetim) bulgularına Claude'un yanıtı

Kaynak: agy "Proje Analizi ve Puanlama" sohbeti, 27 Kasım 04:14-04:43 (31 başlık, 70+ bulgu, 50,4/100).
Her iddia kodda yeniden üretildi; aşağıda **DÜZELTİLDİ / BAYRAKLA / İTİRAZ / AÇIK** kararları. Testler:
`tests/test_tur128_gemini_3tur.py`.

## DÜZELTİLDİ (doğrulandı → kod değişti)
- 128-1 `_close` değersiz opsiyon (0 fiyat) kaymaya sokulmuyor (Tur-127 regresyonu).
- 128-2 `backtest_option_chain`: VADESİ GEÇEN kontrat içsel değerden uzlaşır (bid 0 BT_END'de ölçüm kalır — mevcut test sözleşmesi).
- 128-3 uzun opsiyon SESSION_FLAT / 90 dk TIME_STOP'tan muaf (çıkış: prim stop/hedef, DTE, pin, ex-div).
- 128-8 `ilk_stop` kalıcı alan; rehydrate başlangıç stopu ilk_stop / kalıcı mesafe; quant izleyen stop risk=0'da donmuyor.
- 128-9 `RiskManager.as_of` (backtest PDT penceresi simülasyon günü).
- 128-10 `_dakika` tz-aware → ET. `_telafi` günlük barında spread_pct None.
- 128-11 size_stock: INVALID_PRICE / STOP_WRONG_SIDE / INVALID_CONFIDENCE; opsiyon ücreti gidiş-dönüş.
  ALTIN backtest değerleri yalnız STOP_WRONG_SIDE yüzünden değişti (geri alınınca birebir eski — ölçüldü).
- 128-12 quant stop/hedef alt sınırı fiyatın %1'i (olağan σ'da bit-denk).
- 128-13 quant_portfoy "_" (bilinmeyen grup) tavanı yok; simule iflas → −1 ve dur.
- 128-14 PEAD/insider/sentiment/llm_event günlük bar kapısı.
- 128-15 compute_rr / reanchor NaN RR kapıyı geçemez.
- 128-16 td_sequential oy yalnız 9/9 setup veya 13/13 countdown.
- 128-17 DPO = Close[t−(p/2+1)] − SMA(p) (etiket "trend-arındırılmış"; TradingView merkezsiz varyant trendi arındırmıyordu).
- 128-18 vwap / ultimate: sıfır yalnız pencere toplamında tanımsız.
- 128-19 aroon eşitlikte en yeni.
- 128-20 meta_gate sd=0 → 1; strategy NaN p_win enforce'ta WAIT.
- 128-21 setup_score NaN high/sma50 nötr, tümü-NaN kapanış.
- 128-22 beta sıfır fiyat = eksik; yinelenen damga.
- 128-23 breadth: değişmeyen ne yükselen ne düşen.
- 128-24 compute_greeks σ≤0 → None; iv_rank NaN; prim ters kotasyon / NaN-or.
- 128-25 early_exercise_risk: ortası temettüyü fiyatlar → risk ⟺ ekstrinsik ≈ 0 (tol max(1¢, %5·D)); ex-gün (0) pencere dışı.
- 128-26..29 portföy: replay expm1; MC yıllıklandırma; HRP/NCO budget·raw; CDaR M_t ≥ 0 + kesirli kuyruk.
- 128-30 cvar_historical Acerbi-Tasche; evar ≥0 ve std ölçekli arama; Cornish-Fisher sd=0.
- 128-31 variance_ratio Lo-MacKinlay 13a-c (saf RW'de ortalama ≈ 0,99).
- 128-32 welch total_power = ∫S df.
- 128-33 GARCH-M kalıcılık sınırı ≤0,999, var0 ddof=0, iç içe çözüm aday → LR ≥ 0.
- 128-34 heston_charfn 1−g'siz form (φ(−i) = S₀e^{rT}).
- 128-35 Carr-Madan ölçek homojenliği + α merdiveni (moment patlaması).
- 128-36 BOCPD tavanda kütle birleştirme; 128-37 parçacık filtresi ağırlık özyinelemesi; 128-38 Merton k ≤ 45.
- 128-39..43 SVI kanat koşulu, SVI rmse Σw, smile yerel kuadratik, RND negatif kütle, varyans swap kırpım max.
- 128-44 NeuralCapacity μ/σ yalnız eğitim dilimi (fit + pretrain), zmax/pos_rate eğitim.
- 128-45..47 learning `_f` isfinite; Platt logit + düzenlileştirmesiz (eski artefakt "girdi"siz → ham p); Welch df.
- 128-48 decision NaN → kaynak atlanır / gate_c ABSTAIN / yön 0.
- 128-49 johansen lags=0 yerel yol; 128-50 FIGARCH λ toplamı; 128-51 perkolasyon k+1; 128-52 VAR dof; 128-53 MDA |ρ|;
  128-54 purge+embargo (açık purge'te); 128-55 BV M/(M−1); 128-56 TSRV (k−1)n̄/n.
- 128-57 shadow_promote: IS PROMOTE şart, terfi kuralı = IS kuralı, OOS tek yönlü %5 anlamlılık, U1 kayma kontrolü
  tarafla işaretli, gün kümesi, Student-t(G−1), Bonferroni ailesi tüm yüzeyler.
- 128-58 DSR V = H0 varyansı 1/(n−1) (harness); api_lab ≥5 sütunda denemeler-arası varyans.
- 128-59 holm NaN; 128-60 AUC NaN → NaN.
- 128-61 _forward_price j ≤ pos → çözümsüz; 128-62 NaN kova + tüm-beraberlik INSUFFICIENT.
- 128-63 chase_drift çapa öncesi fiyattan; 128-64 iv_rank karar gününe kadar + NaN güncel IV.
- 128-65 yan etkili GET'ler token ister; CORS '*' iken token gömülmez.
- 128-66 Telegram Markdown kaçışı (exit_trigger alt çizgileri kapanış uyarılarını 400'lüyordu) + deadman eşzamanlı.
- 128-67 audit_chain süreç-içi kilit, okunamaz son halkada ekleme reddi, verify şema+seq.
- 128-68 vergi: takvim yıldönümü, tarih bazlı wash penceresi + satır kimliği, FIFO/HIFO ücret payı.
- 128-69 /api/quant/mc ufuk + bootstrap basit getiri; 128-70 HAR örtüşmeyen bloklar, _har_cj nanmean.
- 128-71 tearsheet iş günü ızgarası + negatif özkaynak; 128-72 web NaN/stop doğrulama, initial_stop korunur, çoklu eşleşme 409.
- 128-73 unsettled_cash anında; 128-74 gölge kasa NaN + aware simdi; 128-75 nöral gölge inf → OOD, NaN çıktı;
  128-76 kotasyon NaN; 128-77 son kısmi saat barı (bar_bitis_utc); 128-78 alpaca_history tarih-yalnız uç;
  128-79 stream sleep(0.05); 128-80 ters kotasyon makası; 128-81 tarayıcı NaN.
- 128-82..86 emir akışı: dikiş SIP'in gerçek kapsamında; kırpık artım bitişik; plan start ≤ end; flip gerçek işaret
  değişimi (orderflow + option_flow); kripto geri doldurma başarısızlıkta yeniden denenir.
- 128-87 HMM indirgenebilir zincir; 128-88 _body_metrics sıcaklık; 128-89 TDA son pencere ölçeği; 128-90 rejim serisi start/end.

## BAYRAKLA (doğru onarım, ön-kayıt kilidi yüzünden varsayılan KAPALI → operatör kararı)
- 128-7 risk_dollars yön-duyarlı + 128-11 alım gücü min(özkaynak, NLV) ve son işaretli nominal → `RISK_TAVAN_PIYASA`.
  Açıkken `research.ileri_quant_portfoy` q0/q1 kanaryası değişiyor (ölçüldü); ön-kayıt §3: değişiklik → sınamayı kapatıp
  yeni ön-kayıt. Kapalıyken üç kilit `[]`.

## İTİRAZ (değiştirilmedi, gerekçeli)
- MoE yük dengeleme yalnız top-1: GShard'ın yayımlanmış konvansiyonu (aux loss ilk tercih ataması); ayrıca 27B/PETA
  araştırma serisinin (P18/P19) eğitim hedefi — seri ortasında değiştirmek turlar arası kıyası bozar.
- `detect_rsi_divergence` asimetrisi: Tur-95 2.640 koşu tabanıyla kilitli TA tanımı (Tur-127 kararı).
- model_promotion bozuk dosya → "shadow": gölge kip kararı ASLA değiştirmez (yalnız ölçer); güvenli yön.
- `_telafi` günlük barında SESSION_FLAT: süreç ayaktayken TA pozisyonu o gün kapanışa yakın düzleşirdi; kesinti telafisinin
  o günün kapanışında düzleştirmesi tam da bu davranışın yaklaşığıdır (yalnız bayat makas düzeltildi).
- `backtest_portfolio` aynı zaman damgasında semboller-arası sermaye/fren sızıntısı: kodda "ponytail" olarak belgeli; ön-kayıtlı
  q0/q1 motoru (`research.quant_cekirdek.portfoy_kos`) aynı sırayla kuruludur ve backtest_portfolio ile parite testi var →
  değiştirmek kilidi kırar. Açık kalem.

## AÇIK (bu turda yapılmadı)
- golge_kasalar 1h aralık varsayımları ve `sig_o`/kayma atlaması; calibration_loop/adaptive aynı-bar bölmesi;
  harness/train_meta zaman bölmesi purge'süz + ölçeksiz LR; tur120_agac2 78-bar ölçeği (P-serisi donuk); calibrate_forecast
  sabit 1,645; har_rv çok adımlı Jensen; schaff/tma/williams/kama/super_smoother (yalnız pano göstergeleri); SSR (Tur-127 açığı).
