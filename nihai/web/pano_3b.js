/* pano_3b.js — Nihai 3B çizici (Tur-189).
 *
 * Bağımlılıksız 3B görüntüleyici: WebGL ya da dış kütüphane YOK, yalnız <canvas> 2B bağlamı + perspektif izdüşüm +
 * ressam algoritması (uzaktan yakına). Neden kendi çizicimiz: panonun CSP'si `unsafe-eval` vermez (gl tabanlı hazır
 * kütüphanelerin bir kısmı çalışma anında kod derler), pano yerel çalışır (CDN düşerse grafik ölmemeli) ve aynı dosya
 * `/api/3b/disa_aktar?bicim=html` ile ÇEVRİMDIŞI tek dosyalık görüntüleyiciye gömülür.
 *
 * Okuduğu sözleşme: `nihai/web/api_3b.py` modül docstring'indeki şema `nihai.3b/1` (yuzey · cubuk · cizgi · nokta;
 * haller; ek_cizgiler; isaretler; z_olcek/z_aralik; renk). Renk durakları Python tarafıyla AYNIDIR (test karşılaştırır).
 *
 * Etkileşim: sürükle = döndür · Shift+sürükle ya da sağ tuş = kaydır · tekerlek = yakınlaştır · çift tık = sıfırla ·
 * klavye (odaktayken) ok tuşları/+/−/0. Üzerine gelince en yakın ölçüm noktası ipucunda.
 * Tur-190: TIKLA = kesit (yüzeyin o noktadan geçen x ve y kesitleri 2B eğri olarak tuvalin altında; Esc kapatır) ·
 * zemin konturu (yüzeyin 2B eş-yükselti haritası, marching squares) · `Nihai3B.farkSahnesi` (iki halin A − B'si).
 * Tur-194: dikey abartı (`dikeyOlcek`, kutu yüksekliği × 0,25–3) · çizginin açık `renk`i ve hal `lejant`ı · çizgi
 * sahnesinde nokta katmanı (VaR ihlalleri) · kategorik y ekseninde tüm satır adları · `videoKaydet` (halleri sırayla
 * oynatıp tuvali WebM olarak kaydeder; MediaRecorder + captureStream, ek kütüphane yok).
 * Tur-197: ek çizginin açık `renk`i (ör. zincir bulutunda vade başına SVI gülümsemesi) · karşılaştırılabilir sahnede
 * ipucu aynı hücrenin DİĞER hallerdeki değerini de yazar (≤ 6 halde hepsi, daha çoğunda önceki/sonraki hal).
 */
(function (kok) {
    'use strict';

    var RENK_DURAKLARI = {
        sirali: ['#440154', '#414487', '#2a788e', '#22a884', '#7ad151', '#fde725'],
        iki_yonlu: ['#1d4ed8', '#60a5fa', '#cbd5e1', '#f87171', '#b91c1c']
    };
    var EK_RENK = ['#fb923c', '#f472b6', '#facc15', '#34d399', '#a78bfa'];
    // Az sayıda çizgi (rejim şeritleri) kategorik renk alır: viridis'in koyu ucu koyu zeminde kaybolur.
    var KATEGORI = ['#38bdf8', '#fbbf24', '#a78bfa', '#34d399', '#f87171', '#f472b6'];
    var KAMERALAR = {
        izometrik: { yaw: -0.78, pitch: 0.52 },
        ust: { yaw: 0, pitch: Math.PI / 2 - 0.0005 },
        on: { yaw: 0, pitch: 0.03 },
        yan: { yaw: -Math.PI / 2, pitch: 0.03 }
    };
    var BZ0 = 0.72;          // kutunun yarı yüksekliği (x, y yarı genişliği 1); Tur-194: × dikey abartı → this._bz
    var D = 4.2;             // kamera uzaklığı (perspektif şiddeti)

    function hexRgb(h) {
        return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
    }
    var DURAK_RGB = {};
    Object.keys(RENK_DURAKLARI).forEach(function (k) { DURAK_RGB[k] = RENK_DURAKLARI[k].map(hexRgb); });

    function renk(t, olcek) {
        var d = DURAK_RGB[olcek] || DURAK_RGB.sirali;
        if (!isFinite(t)) t = 0;
        t = Math.max(0, Math.min(1, t));
        var pos = t * (d.length - 1), i = Math.min(Math.floor(pos), d.length - 2), u = pos - i;
        return [d[i][0] + (d[i + 1][0] - d[i][0]) * u, d[i][1] + (d[i + 1][1] - d[i][1]) * u,
            d[i][2] + (d[i + 1][2] - d[i][2]) * u];
    }
    function rgba(c, k, a) {
        k = k == null ? 1 : k;
        return 'rgba(' + Math.round(Math.min(255, c[0] * k)) + ',' + Math.round(Math.min(255, c[1] * k)) + ',' +
            Math.round(Math.min(255, c[2] * k)) + ',' + (a == null ? 1 : a) + ')';
    }
    function sayiBicim(v) {
        if (v == null || !isFinite(v)) return '—';
        var a = Math.abs(v);
        var nd = a >= 1000 ? 0 : a >= 100 ? 1 : a >= 1 ? 2 : a >= 0.01 ? 3 : a === 0 ? 0 : 5;
        if (a !== 0 && (a < 1e-4 || a >= 1e7)) return v.toExponential(2);
        return v.toLocaleString('tr-TR', { maximumFractionDigits: nd });
    }
    function guzelAdimlar(lo, hi, n) {
        if (!(hi > lo)) return [lo];
        var ham = (hi - lo) / Math.max(1, n), us = Math.pow(10, Math.floor(Math.log10(ham))), m = ham / us;
        var adim = (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * us, out = [];
        for (var v = Math.ceil(lo / adim) * adim; v <= hi + adim * 1e-9; v += adim) out.push(Math.abs(v) < adim * 1e-9 ? 0 : v);
        return out;
    }

    // Renk konumu (Python `_renk_konumu` ile AYNI): sıralıda aralığın içindeki yer; iki yönlüde SIFIR her zaman
    // merkezdir (gri) — asimetrik sabit aralıkta (Kelly: −0,25…0,6) sıfırın maviye kaymasını önler.
    function renkKonumu(zar, olcek) {
        var lo = zar[0], hi = zar[1], M = Math.max(Math.abs(lo), Math.abs(hi)) || 1, span = (hi - lo) || 1;
        if (olcek === 'iki_yonlu') return function (v) { return Math.max(0, Math.min(1, 0.5 + v / (2 * M))); };
        return function (v) { return Math.max(0, Math.min(1, (v - lo) / span)); };
    }

    // Python `_z_araligi` ile AYNI kural (dışa aktarılan dosyanın renkleri ekranla aynı olsun).
    function zAraligi(s, hal) {
        if (hal && hal.z_aralik) return [hal.z_aralik[0], hal.z_aralik[1]];
        if (s.z_aralik) return [s.z_aralik[0], s.z_aralik[1]];
        var kaynak = s.z_olcek === 'ortak' ? s.haller : [hal], lo = Infinity, hi = -Infinity;
        function ekle(v) { if (v != null && isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; } }
        kaynak.forEach(function (h) {
            if (h.z) h.z.forEach(function (r) { r.forEach(ekle); });
            (h.cizgiler || []).forEach(function (c) { c.z.forEach(ekle); });
            if (h.noktalar) h.noktalar.z.forEach(ekle);
        });
        if (!isFinite(lo)) return [0, 1];
        if ((hal.renk || s.renk) === 'iki_yonlu') { var m = Math.max(Math.abs(lo), Math.abs(hi)) || 1; return [-m, m]; }
        if (hi - lo < 1e-12) return [lo - 0.5, hi + 0.5];
        return [lo, hi];
    }

    function Nihai3B(kap, ayar) {
        ayar = ayar || {};
        this.kap = kap;
        if (getComputedStyle(kap).position === 'static') kap.style.position = 'relative';
        this.tuval = document.createElement('canvas');
        this.tuval.style.cssText = 'display:block;width:100%;height:100%;touch-action:none;outline:none;cursor:grab';
        this.tuval.tabIndex = 0;
        this.tuval.setAttribute('role', 'img');
        kap.appendChild(this.tuval);
        this.ipucu = document.createElement('div');
        this.ipucu.style.cssText = 'position:absolute;pointer-events:none;display:none;z-index:3;background:rgba(11,15,22,.94);' +
            'border:1px solid rgba(56,189,248,.45);border-radius:7px;padding:6px 9px;font:12px/1.45 system-ui,sans-serif;' +
            'color:#e6edf6;white-space:nowrap;box-shadow:0 4px 14px rgba(0,0,0,.4)';
        kap.appendChild(this.ipucu);
        this.ctx = this.tuval.getContext('2d');
        this.onHal = ayar.onHal || null;
        this.telKafes = ayar.telKafes !== false;
        this.kamera('izometrik', true);
        this.zoom = 1; this.panX = 0; this.panY = 0;
        this.halIdx = 0; this.sahne = null; this._gecis = null; this._oyna = null; this._don = null;
        this._noktalar = []; this._vurgu = null;
        this.kontur = ayar.kontur !== false; this.kesit = null;
        this.zAbarti = 1; this._bz = BZ0; this._kayit = null;
        this._olaylar();
        var self = this;
        if (typeof ResizeObserver === 'function') {
            this._ro = new ResizeObserver(function () { self.ciz(); });
            this._ro.observe(kap);
        } else {
            window.addEventListener('resize', function () { self.ciz(); });
        }
    }
    var P = Nihai3B.prototype;

    P.kamera = function (ad, sessiz) {
        var k = KAMERALAR[ad] || KAMERALAR.izometrik;
        this.yaw = k.yaw; this.pitch = k.pitch;
        if (!sessiz) { this.zoom = 1; this.panX = 0; this.panY = 0; this.ciz(); }
    };
    P.yukle = function (sahne) {
        if (this._kayit) this.videoIptal();
        this.durdur();
        this.sahne = sahne; this.halIdx = 0; this._gecis = null; this.kesit = null;
        this._ipucuKapat();
        this.tuval.setAttribute('aria-label', (sahne.baslik || '3B model') + ' — ' + ((sahne.haller[0] || {}).ad || ''));
        this.ciz();
    };
    P.halSec = function (i, gecisli) {
        var s = this.sahne;
        if (!s || i < 0 || i >= s.haller.length) return;
        var eski = this.halIdx;
        this.halIdx = i;
        if (eski !== i) this._ipucuKapat();
        if (gecisli !== false && eski !== i && (s.tur === 'yuzey' || s.tur === 'cubuk')) {
            this._gecis = { from: eski, to: i, t0: performance.now(), sure: s.hal_kipi === 'zaman' ? 520 : 380 };
            this._animasyon();
        } else {
            this._gecis = null;
            this.ciz();
        }
        this.tuval.setAttribute('aria-label', (s.baslik || '3B model') + ' — ' + s.haller[i].ad);
        if (this.onHal) this.onHal(i);
    };
    P.oynat = function () {
        if (this._oyna) { this.durdur(); return false; }
        var self = this, s = this.sahne;
        if (!s || s.haller.length < 2) return false;
        // Sekme gizliyken (offsetParent null) ilerleme/çizim yapılmaz — görünmeyen tuvale CPU harcanmasın.
        this._oyna = setInterval(function () {
            if (self._gorunur()) self.halSec((self.halIdx + 1) % s.haller.length, true);
        }, 1100);
        return true;
    };
    P.durdur = function () { if (this._oyna) { clearInterval(this._oyna); this._oyna = null; } };
    P.otomatikDon = function (acik) {
        var self = this;
        if (this._don) { cancelAnimationFrame(this._don); this._don = null; }
        if (!acik) return;
        var son = performance.now();
        (function adim(t) {
            if (self._gorunur()) { self.yaw += (t - son) * 0.00035; self.ciz(); }
            son = t;
            self._don = requestAnimationFrame(adim);
        })(son);
    };
    P.pngVeri = function () { return this.tuval.toDataURL('image/png'); };
    // Tur-194: dikey abartı — kutunun yüksekliği × k (0,25–3). Veri ve renk değişmez; düz yüzeyi okumak içindir.
    P.dikeyOlcek = function (k) {
        var v = Number(k);
        this.zAbarti = isFinite(v) ? Math.max(0.25, Math.min(3, v)) : 1;
        this.ciz();
        return this.zAbarti;
    };
    // Tur-194: halleri sırayla (geçişli) oynatıp tuvali WebM videoya kaydeder → Promise<Blob>. `ayar.bekle` her halde
    // duruş (ms), `ayar.don` kayıt boyunca yavaş döndürür. Kayıt sürerken ikinci çağrı reddedilir; `videoIptal` keser.
    P.videoKaydet = function (ayar) {
        ayar = ayar || {};
        var self = this, s = this.sahne;
        if (!s || s.haller.length < 2) return Promise.reject(new Error('Video için en az iki hal gerekir.'));
        if (this._kayit) return Promise.reject(new Error('Kayıt zaten sürüyor.'));
        if (typeof MediaRecorder !== 'function' || typeof this.tuval.captureStream !== 'function') {
            return Promise.reject(new Error('Bu tarayıcı tuval videosu kaydedemiyor (MediaRecorder yok).'));
        }
        var turler = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];
        var tur = turler.filter(function (t) { return MediaRecorder.isTypeSupported(t); })[0];
        if (!tur) return Promise.reject(new Error('WebM kaydı desteklenmiyor.'));
        var bekle = Math.max(200, Number(ayar.bekle) || 700), gecis = s.hal_kipi === 'zaman' ? 520 : 380;
        var akis = this.tuval.captureStream(30), parca = [];
        var kayit = new MediaRecorder(akis, { mimeType: tur, videoBitsPerSecond: 5e6 });
        this.durdur();
        this.otomatikDon(false);
        return new Promise(function (coz, reddet) {
            // captureStream yalnız BOYANAN kareyi yakalar: duruşlarda da kare aksın diye 10 Hz yeniden çizim.
            var donus = null, son = performance.now(), tik = null, zamanlayicilar = [], bitti = false;
            function zamanla(fn, ms) {
                var id = setTimeout(function () {
                    zamanlayicilar = zamanlayicilar.filter(function (x) { return x !== id; });
                    fn();
                }, ms);
                zamanlayicilar.push(id);
                return id;
            }
            function temizle() {
                if (bitti) return;
                bitti = true;
                if (donus) { cancelAnimationFrame(donus); donus = null; }
                if (tik) { clearInterval(tik); tik = null; }
                zamanlayicilar.forEach(function (id) { clearTimeout(id); });
                zamanlayicilar = [];
                try { akis.getTracks().forEach(function (t) { t.stop(); }); } catch (_) { /* yoksay */ }
            }
            kayit.ondataavailable = function (e) { if (e.data && e.data.size) parca.push(e.data); };
            kayit.onerror = function (e) {
                temizle();
                self._kayit = null;
                reddet((e && e.error) || new Error('Kayıt hatası.'));
            };
            kayit.onstop = function () {
                var iptal = self._kayit && self._kayit.iptal;
                temizle();
                self._kayit = null;
                if (iptal) { reddet(new Error('Kayıt iptal edildi.')); return; }
                coz(new Blob(parca, { type: 'video/webm' }));
            };
            self._kayit = { kayit: kayit, iptal: false, temizle: temizle };
            self.halSec(0, false);
            kayit.start(250);
            self.ciz();
            if (!ayar.don) tik = setInterval(function () { if (!self._gecis) self.ciz(); }, 100);
            if (ayar.don) {
                (function adim(t) {
                    if (bitti) return;
                    self.yaw += (t - son) * 0.00035; son = t; self.ciz();
                    donus = requestAnimationFrame(adim);
                })(son);
            }
            var i = 0;
            (function sonraki() {
                if (bitti || !self._kayit || self._kayit.iptal) { if (kayit.state !== 'inactive') kayit.stop(); return; }
                if (i >= s.haller.length - 1) { zamanla(function () { if (kayit.state !== 'inactive') kayit.stop(); }, bekle); return; }
                zamanla(function () {
                    if (bitti || !self._kayit || self._kayit.iptal) { if (kayit.state !== 'inactive') kayit.stop(); return; }
                    i += 1;
                    self.halSec(i, true);
                    zamanla(sonraki, gecis);
                }, bekle);
            })();
        });
    };
    P.videoIptal = function () {
        if (this._kayit) {
            this._kayit.iptal = true;
            if (typeof this._kayit.temizle === 'function') this._kayit.temizle();
            try { if (this._kayit.kayit.state !== 'inactive') this._kayit.kayit.stop(); } catch (_) { /* zaten durdu */ }
        }
    };
    P.kaydediyor = function () { return !!this._kayit; };
    // Kesit: ızgara noktasına (i, j) sabitlenir; aynı noktaya ikinci tık kapatır. Yalnız yüzey/çubuk sahnesinde.
    P.kesitAyarla = function (i, j) {
        var s = this.sahne;
        if (!s || !(s.tur === 'yuzey' || s.tur === 'cubuk') || i == null || j == null) { this.kesit = null; }
        else if (this.kesit && this.kesit.i === i && this.kesit.j === j) { this.kesit = null; }
        else { this.kesit = { i: Math.max(0, Math.min(s.x.length - 1, i)), j: Math.max(0, Math.min(s.y.length - 1, j)) }; }
        this.ciz();
        return this.kesit;
    };
    P._kesitSec = function (e) {
        var r = this.tuval.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, en = null, enD = 14 * 14;
        for (var k = 0; k < this._noktalar.length; k++) {
            var p = this._noktalar[k];
            if (p.i == null) continue;
            var d2 = (p.sx - mx) * (p.sx - mx) + (p.sy - my) * (p.sy - my);
            if (d2 < enD) { enD = d2; en = p; }
        }
        this.kesitAyarla(en ? en.i : null, en ? en.j : null);
    };
    // Kesit verisi: x boyunca (sabit y_j) ve y boyunca (sabit x_i) — çizimden bağımsız, test edilebilir.
    P.kesitVerisi = function () {
        var s = this.sahne, k = this.kesit;
        if (!s || !k) return null;
        var z = this._zMatris().z;
        return { i: k.i, j: k.j, xEkseni: s.x.slice(), xDeger: z[k.j].slice(),
                 yEkseni: s.y.slice(), yDeger: z.map(function (r) { return r[k.i]; }) };
    };
    P._gorunur = function () { return this.kap.offsetParent !== null; };
    // Tur-197 (BULGU-197-1): yeni sahne ya da hal yüklenince eski ipucu ve vurgu halkası tuvalde ASILI kalıyordu (eski
    // modelin/halin değerini yeni yüzeyin üstünde gösteriyordu; fare kıpırdayana kadar).
    P._ipucuKapat = function () { this.ipucu.style.display = 'none'; this._vurgu = null; };
    P._animasyon = function () {
        var self = this;
        if (this._rafGecis) return;
        (function adim() {
            self.ciz();
            if (self._gecis && performance.now() - self._gecis.t0 < self._gecis.sure) {
                self._rafGecis = requestAnimationFrame(adim);
            } else { self._gecis = null; self._rafGecis = null; self.ciz(); }
        })();
    };

    // ---------------------------------------------------------------- etkileşim
    P._olaylar = function () {
        var self = this, t = this.tuval, surukle = null, parmak = {}, kistir = null;
        function mesafe() {
            var k = Object.keys(parmak);
            return k.length < 2 ? 0 : Math.hypot(parmak[k[0]].x - parmak[k[1]].x, parmak[k[0]].y - parmak[k[1]].y);
        }
        t.addEventListener('contextmenu', function (e) { e.preventDefault(); });
        t.addEventListener('pointerdown', function (e) {
            parmak[e.pointerId] = { x: e.clientX, y: e.clientY };
            if (Object.keys(parmak).length === 2) { kistir = { d: mesafe(), zoom: self.zoom }; surukle = null; return; }
            surukle = { x: e.clientX, y: e.clientY, kaydir: e.shiftKey || e.button === 2, x0: e.clientX, y0: e.clientY };
            t.setPointerCapture(e.pointerId); t.style.cursor = 'grabbing';
            self.ipucu.style.display = 'none'; self._vurgu = null;
        });
        t.addEventListener('pointermove', function (e) {
            if (parmak[e.pointerId]) parmak[e.pointerId] = { x: e.clientX, y: e.clientY };
            if (kistir) {             // iki parmak: yakınlaştır/uzaklaştır (döndürme yok)
                var d = mesafe();
                if (d > 0 && kistir.d > 0) { self.zoom = Math.max(0.35, Math.min(5, kistir.zoom * d / kistir.d)); self.ciz(); }
                return;
            }
            if (surukle) {
                var dx = e.clientX - surukle.x, dy = e.clientY - surukle.y;
                surukle.x = e.clientX; surukle.y = e.clientY;
                if (surukle.kaydir) { self.panX += dx; self.panY += dy; } else {
                    self.yaw += dx * 0.008;
                    self.pitch = Math.max(-0.05, Math.min(Math.PI / 2 - 0.0005, self.pitch + dy * 0.008));
                }
                self.ciz();
            } else { self._uzerinde(e); }
        });
        function birak(e) {
            delete parmak[e.pointerId];
            if (kistir) { if (Object.keys(parmak).length < 2) kistir = null; surukle = null; return; }
            var tik = surukle && !surukle.kaydir && Math.abs(e.clientX - surukle.x0) + Math.abs(e.clientY - surukle.y0) < 5;
            surukle = null; t.style.cursor = 'grab';
            try { t.releasePointerCapture(e.pointerId); } catch (_) { /* yok */ }
            if (tik && e.type === 'pointerup') self._kesitSec(e);
        }
        t.addEventListener('pointerup', birak);
        t.addEventListener('pointercancel', birak);
        t.addEventListener('pointerleave', function () { if (!surukle) { self.ipucu.style.display = 'none'; self._vurgu = null; self.ciz(); } });
        t.addEventListener('wheel', function (e) {
            e.preventDefault();
            self.zoom = Math.max(0.35, Math.min(5, self.zoom * Math.exp(-e.deltaY * 0.0012)));
            self.ciz();
        }, { passive: false });
        t.addEventListener('dblclick', function () { self.kamera('izometrik'); });
        t.addEventListener('keydown', function (e) {
            var k = e.key, ok = true;
            if (k === 'ArrowLeft') self.yaw -= 0.08; else if (k === 'ArrowRight') self.yaw += 0.08;
            else if (k === 'ArrowUp') self.pitch = Math.min(Math.PI / 2 - 0.0005, self.pitch + 0.06);
            else if (k === 'ArrowDown') self.pitch = Math.max(-0.05, self.pitch - 0.06);
            else if (k === '+' || k === '=') self.zoom = Math.min(5, self.zoom * 1.15);
            else if (k === '-') self.zoom = Math.max(0.35, self.zoom / 1.15);
            else if (k === '0') { self.kamera('izometrik'); return; }
            else if (k === 'Escape' && self.kesit) { self.kesit = null; } else ok = false;
            if (ok) { e.preventDefault(); self.ciz(); }
        });
    };
    P._uzerinde = function (e) {
        var r = this.tuval.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
        var en = null, enD = 14 * 14;
        for (var i = 0; i < this._noktalar.length; i++) {
            var p = this._noktalar[i], dx = p.sx - mx, dy = p.sy - my, d2 = dx * dx + dy * dy;
            if (d2 < enD || (en && d2 === enD && p.derin < en.derin)) { enD = d2; en = p; }
        }
        this._vurgu = en;
        this.ciz();
        if (!en) { this.ipucu.style.display = 'none'; return; }
        var s = this.sahne, ex = s.eksen, hal = s.haller[this.halIdx];
        var satir = [];
        satir.push('<b>' + kacis(hal.ad) + '</b>' + (en.seri ? ' · ' + kacis(en.seri) : ''));
        satir.push(kacis(ex.x.ad) + ': ' + kacis(eksenMetni(ex.x, en.x)));
        satir.push(kacis(ex.y.ad) + ': ' + kacis(eksenMetni(ex.y, en.y)));
        satir.push(kacis(ex.z.ad) + ': <b>' + kacis(sayiBicim(en.z)) + '</b>' + (hal.birim || ex.z.birim ? ' ' + kacis(hal.birim || ex.z.birim) : ''));
        kiyasSatirlari(s, this.halIdx, en).forEach(function (k) {
            satir.push('<span style="color:#94a3b8">' + kacis(k.ad) + ': ' + kacis(sayiBicim(k.z)) + '</span>');
        });
        this.ipucu.innerHTML = satir.join('<br>');
        this.ipucu.style.display = 'block';
        var w = this.ipucu.offsetWidth, h = this.ipucu.offsetHeight;
        this.ipucu.style.left = (mx + 16 + w > r.width ? mx - w - 12 : mx + 14) + 'px';
        this.ipucu.style.top = Math.max(0, Math.min(r.height - h, my + 12)) + 'px';
    };
    // Tur-197: karşılaştırılabilir yüzey/çubuk sahnesinde aynı hücrenin diğer hallerdeki değeri (ipucu). ≤ 6 halde
    // hepsi; daha çok halde (zaman kipi: 24 tarih) yalnız önceki ve sonraki hal — ipucu ekranı kaplamasın.
    function kiyasSatirlari(s, hi, en) {
        if (!s || !s.karsilastirilabilir || en.i == null || en.j == null || s.haller.length < 2 ||
            !(s.tur === 'yuzey' || s.tur === 'cubuk')) return [];
        var sira = [];
        if (s.haller.length <= 6) { for (var k = 0; k < s.haller.length; k++) if (k !== hi) sira.push(k); }
        else { if (hi > 0) sira.push(hi - 1); if (hi < s.haller.length - 1) sira.push(hi + 1); }
        return sira.map(function (k) {
            var z = s.haller[k].z, v = z && z[en.j] ? z[en.j][en.i] : null;
            return { ad: s.haller[k].ad, z: v, k: k };
        });
    }
    function kacis(t) {
        return String(t == null ? '' : t).replace(/[&<>"']/g, function (c) {
            return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
        });
    }
    function eksenMetni(e, v) {
        if (e.etiketler && v != null && Math.abs(v - Math.round(v)) < 1e-9 && e.etiketler[Math.round(v)] != null) {
            return e.etiketler[Math.round(v)];
        }
        return sayiBicim(v) + (e.birim ? ' ' + e.birim : '');
    }

    // ---------------------------------------------------------------- veri → normalize uzay
    P._alanlar = function () {
        var s = this.sahne, xl = [], yl = [];
        function ekle(liste, v) { if (v != null && isFinite(v)) liste.push(v); }
        if (s.x) s.x.forEach(function (v) { ekle(xl, v); });
        if (s.y) s.y.forEach(function (v) { ekle(yl, v); });
        if (s.tur === 'cizgi' || s.tur === 'nokta') {
            s.haller.forEach(function (h) {
                var parca = h.cizgiler || (h.noktalar ? [h.noktalar] : []);
                parca.forEach(function (c) { c.x.forEach(function (v) { ekle(xl, v); }); c.y.forEach(function (v) { ekle(yl, v); }); });
            });
        }
        function aralik(l) {
            var lo = Math.min.apply(null, l), hi = Math.max.apply(null, l);
            if (!isFinite(lo)) return [0, 1];
            if (hi - lo < 1e-12) return [lo - 0.5, hi + 0.5];
            return [lo, hi];
        }
        var ax = aralik(xl), ay = aralik(yl);
        // Kategorik eksen (etiketli: sembol, durum, blok) yarım hücre pay alır — uç kategori kutu kenarına yapışmasın.
        var ex = s.eksen || {};
        if (s.tur === 'cubuk' || (s.tur === 'cizgi' && ex.x && ex.x.etiketler)) ax = [ax[0] - 0.5, ax[1] + 0.5];
        if (s.tur === 'cubuk' || (s.tur === 'cizgi' && ex.y && ex.y.etiketler)) ay = [ay[0] - 0.5, ay[1] + 0.5];
        return { x: ax, y: ay };
    };
    P._zMatris = function () {
        // Geçiş sırasında iki halin z'si doğrusal karışır (aynı ızgara; eksik hücre hedef değeri alır).
        var s = this.sahne, hal = s.haller[this.halIdx], z = hal.z, ar = zAraligi(s, hal);
        if (!this._gecis || !z) return { z: z, ar: ar };
        var a = s.haller[this._gecis.from], u = Math.min(1, (performance.now() - this._gecis.t0) / this._gecis.sure);
        u = u * u * (3 - 2 * u);
        var arA = zAraligi(s, a), out = [];
        for (var j = 0; j < z.length; j++) {
            var r = [];
            for (var i = 0; i < z[j].length; i++) {
                var v1 = z[j][i], v0 = a.z && a.z[j] ? a.z[j][i] : null;
                if (s.z_olcek !== 'ortak' && v0 != null && v1 != null) {
                    // farklı ölçekli hallerde karışım normalize uzayda yapılır
                    var n0 = (v0 - arA[0]) / ((arA[1] - arA[0]) || 1);
                    r.push(ar[0] + (n0 + ((v1 - ar[0]) / ((ar[1] - ar[0]) || 1) - n0) * u) * (ar[1] - ar[0]));
                } else r.push(v1 == null ? null : v0 == null ? v1 : v0 + (v1 - v0) * u);
            }
            out.push(r);
        }
        return { z: out, ar: ar };
    };

    // ---------------------------------------------------------------- çizim
    P.ciz = function () {
        var t = this.tuval, dpr = window.devicePixelRatio || 1;
        var w = Math.max(50, this.kap.clientWidth), h = Math.max(50, this.kap.clientHeight);
        if (t.width !== Math.round(w * dpr) || t.height !== Math.round(h * dpr)) {
            t.width = Math.round(w * dpr); t.height = Math.round(h * dpr);
        }
        var c = this.ctx;
        c.setTransform(dpr, 0, 0, dpr, 0, 0);
        c.clearRect(0, 0, w, h);
        this._noktalar = [];
        var s = this.sahne;
        if (!s) return;
        var BZ = this._bz = BZ0 * Math.max(0.25, Math.min(3, this.zAbarti || 1));
        var cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
        // Otomatik sığdırma: kutunun yatay izi her yaw'da yarı-köşegeni √2 olan bir kareye sığar → sınırlar yalnız
        // pitch'e bağlıdır (döndürürken görüntü "nefes almaz"); kenar payları: sol 70 (z etiketi), sağ 80 (renk çubuğu).
        // Tur-190: köşeler her yaw'da yarıçapı √2 olan dairenin üstündedir → zarf bu daireden (48 açı × üst/alt) alınır.
        // Eski sınır |x| = √2 ile en yakın derinliği AYNI anda varsayıyordu (imkânsız) ve ölçeği ~%25 küçültüyordu.
        var R2 = Math.SQRT2, mnx = Infinity, mxx = -Infinity, mny = Infinity, mxy = -Infinity;
        for (var q = 0; q < 48; q++) {
            var aci = q * Math.PI / 24, a = R2 * Math.cos(aci), b = R2 * Math.sin(aci);
            for (var zq = -1; zq <= 1; zq += 2) {
                var zz = zq * BZ, k0 = D / (D + b * cp - zz * sp), X0 = a * k0, Y0 = -(zz * cp + b * sp) * k0;
                mnx = Math.min(mnx, X0); mxx = Math.max(mxx, X0); mny = Math.min(mny, Y0); mxy = Math.max(mxy, Y0);
            }
        }
        // Dar ekran (telefon, dar panel; < 600 px): sabit 70/80 px kenar payı 242 px tuvalde yüzeyi ~55 px genişliğe
        // indiriyordu (Tur-190, ölçüldü) → paylar ve yazı boyu küçülür, renk çubuğu alta, kesit grafikleri alt alta.
        var dar = w < 600, sol = dar ? 30 : 70, sag = dar ? 12 : 80, ust = dar ? 40 : 44, alt = dar ? 62 : 52;
        this._dar = dar;
        var aw = Math.max(40, w - sol - sag), ah = Math.max(40, h - ust - alt);
        var S0 = Math.min(aw / (mxx - mnx), ah / (mxy - mny)) * 0.97, S = S0 * this.zoom;
        var ox = sol + aw / 2 - (mnx + mxx) / 2 * S + this.panX, oy = ust + ah / 2 - (mny + mxy) / 2 * S + this.panY;
        function pr(X, Y, Z) {
            var x1 = X * cy - Y * sy, y1 = X * sy + Y * cy, up = Z * cp + y1 * sp, dep = y1 * cp - Z * sp;
            var k = D / (D + dep);
            return [ox + x1 * k * S, oy - up * k * S, dep];
        }
        var al = this._alanlar(), zm = this._zMatris(), zar = zm.ar;
        var nx = function (v) { return -1 + 2 * (v - al.x[0]) / (al.x[1] - al.x[0]); };
        var ny = function (v) { return -1 + 2 * (v - al.y[0]) / (al.y[1] - al.y[0]); };
        var zspan = (zar[1] - zar[0]) || 1;
        var zt = function (v) { return Math.max(0, Math.min(1, (v - zar[0]) / zspan)); };
        var nz = function (v) { return -BZ + 2 * BZ * zt(v); };
        this._eksenler(c, pr, al, zar, w, h);
        var hal = s.haller[this.halIdx], olcek = hal.renk || s.renk || 'sirali', self = this;
        var ct = renkKonumu(zar, olcek);
        if (s.tur === 'yuzey' && this.kontur) this._kontur(c, pr, s.x.map(nx), s.y.map(ny), zm.z, zar, ct, olcek);
        var L = [0.32, -0.48, 0.82];
        function golge(a, b, d) {
            var ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = d[0] - a[0], vy = d[1] - a[1], vz = d[2] - a[2];
            var n0 = uy * vz - uz * vy, n1 = uz * vx - ux * vz, n2 = ux * vy - uy * vx, nl = Math.hypot(n0, n1, n2) || 1;
            return 0.58 + 0.42 * Math.abs((n0 * L[0] + n1 * L[1] + n2 * L[2]) / nl);
        }
        var yuzler = [];
        if (s.tur === 'yuzey') {
            var z = zm.z, X = s.x.map(nx), Y = s.y.map(ny);
            var W = [];
            for (var j = 0; j < Y.length; j++) {
                var sat = [];
                for (var i = 0; i < X.length; i++) {
                    var v = z[j][i];
                    if (v == null) { sat.push(null); continue; }
                    var dz = nz(v), q = pr(X[i], Y[j], dz);
                    sat.push({ w: [X[i], Y[j], dz], p: q, v: v });
                    this._noktalar.push({ sx: q[0], sy: q[1], derin: q[2], x: s.x[i], y: s.y[j], z: v, i: i, j: j });
                }
                W.push(sat);
            }
            for (j = 0; j < Y.length - 1; j++) {
                for (i = 0; i < X.length - 1; i++) {
                    var k4 = [W[j][i], W[j][i + 1], W[j + 1][i + 1], W[j + 1][i]].filter(Boolean);
                    if (k4.length < 3) continue;
                    var dsum = 0, vsum = 0;
                    k4.forEach(function (o) { dsum += o.p[2]; vsum += o.v; });
                    var gk = golge(k4[0].w, k4[1].w, k4[k4.length - 1].w);
                    yuzler.push({ d: dsum / k4.length, p: k4.map(function (o) { return o.p; }),
                        c: renk(ct(vsum / k4.length), olcek), g: gk });
                }
            }
        } else if (s.tur === 'cubuk') {
            var zc = zm.z, Xc = s.x.map(nx), Yc = s.y.map(ny);
            var hx = 0.8 / Math.max(1, al.x[1] - al.x[0]), hy = 0.8 / Math.max(1, al.y[1] - al.y[0]);
            var taban = nz(Math.max(zar[0], Math.min(zar[1], 0)));
            for (j = 0; j < Yc.length; j++) {
                for (i = 0; i < Xc.length; i++) {
                    var vb = zc[j][i];
                    if (vb == null) continue;
                    var ust = nz(vb), z0 = Math.min(taban, ust), z1 = Math.max(taban, ust);
                    if (z1 - z0 < 0.004) z1 = z0 + 0.004;
                    var x0 = Xc[i] - hx, x1 = Xc[i] + hx, y0 = Yc[j] - hy, y1 = Yc[j] + hy, cc = renk(ct(vb), olcek);
                    var kose = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
                    var pk = kose.map(function (k) { return pr(k[0], k[1], k[2]); });
                    [[4, 5, 6, 7, 1.0], [0, 1, 5, 4, 0.72], [1, 2, 6, 5, 0.84], [2, 3, 7, 6, 0.72], [3, 0, 4, 7, 0.84]].forEach(function (f) {
                        var pts = [pk[f[0]], pk[f[1]], pk[f[2]], pk[f[3]]];
                        yuzler.push({ d: (pts[0][2] + pts[1][2] + pts[2][2] + pts[3][2]) / 4, p: pts, c: cc, g: f[4] });
                    });
                    var tp = pr(Xc[i], Yc[j], ust);
                    this._noktalar.push({ sx: tp[0], sy: tp[1], derin: tp[2], x: s.x[i], y: s.y[j], z: vb, i: i, j: j });
                }
            }
        }
        yuzler.sort(function (a, b) { return b.d - a.d; });
        c.lineJoin = 'round';
        for (var f = 0; f < yuzler.length; f++) {
            var yz = yuzler[f], pp = yz.p;
            c.beginPath(); c.moveTo(pp[0][0], pp[0][1]);
            for (var m = 1; m < pp.length; m++) c.lineTo(pp[m][0], pp[m][1]);
            c.closePath();
            c.fillStyle = rgba(yz.c, yz.g, 1);
            c.fill();
            c.lineWidth = s.tur === 'cubuk' ? 0.7 : 0.6;
            c.strokeStyle = this.telKafes ? 'rgba(8,12,20,0.30)' : rgba(yz.c, yz.g, 1);
            c.stroke();
        }
        if (s.tur === 'cizgi' || s.tur === 'nokta') this._cizgiNokta(c, pr, nx, ny, nz, ct, hal, olcek);
        // ek çizgiler (2B grafiğin kendisi / sırtlar) ve işaretler en üstte
        var ekler = (s.ek_cizgiler || []).concat(hal.ek_cizgiler || []);
        ekler.forEach(function (e, k) { self._cizgi(c, pr, nx, ny, nz, e, e.renk || EK_RENK[k % EK_RENK.length], 2.1, e.ad); });
        (s.isaretler || []).concat(hal.isaretler || []).forEach(function (m) { self._isaret(c, pr, nx, ny, nz, m); });
        if (this.kesit && (s.tur === 'yuzey' || s.tur === 'cubuk')) this._kesitCiz(c, pr, nx, ny, nz, zm.z, w, h);
        if (this._vurgu) {
            c.beginPath(); c.arc(this._vurgu.sx, this._vurgu.sy, 5, 0, Math.PI * 2);
            c.strokeStyle = '#ffffff'; c.lineWidth = 2; c.stroke();
        }
        // Kategorik renkli çizgilerde (rejim şeritleri) renk çubuğu bir değer ölçeği DEĞİLDİR → onun yerine lejant.
        // Tur-194: tüm çizgileri açık renkli sahnede (VaR şeritleri) de renk çubuğu yoktur; hal `lejant`ı aileleri adlandırır.
        var cizgiler = hal.cizgiler || [];
        var acikRenk = s.tur === 'cizgi' && cizgiler.length > 0 && cizgiler.every(function (e) { return !!e.renk; });
        var kategorik = s.tur === 'cizgi' && cizgiler.length <= KATEGORI.length;
        if (!kategorik && !acikRenk) this._renkCubugu(c, w, h, zar, olcek);
        var lejant = ekler.map(function (e, k) { return { ad: e.ad, renk: e.renk || EK_RENK[k % EK_RENK.length] }; });
        if (hal.lejant && hal.lejant.length) {
            lejant = hal.lejant.map(function (e) { return { ad: e.ad, renk: e.renk }; }).concat(lejant);
        } else if (kategorik) {
            lejant = cizgiler.map(function (e, k) { return { ad: e.ad, renk: e.renk || KATEGORI[k % KATEGORI.length] }; })
                .concat(lejant);
        }
        this._lejant(c, lejant, w, h);
    };
    P._cizgi = function (c, pr, nx, ny, nz, e, renkStr, kalinlik, seri) {
        var parca = [], self = this;
        c.strokeStyle = renkStr; c.lineWidth = kalinlik; c.setLineDash([]);
        c.beginPath();
        var acik = false;
        for (var i = 0; i < e.x.length; i++) {
            if (e.x[i] == null || e.y[i] == null || e.z[i] == null) { acik = false; continue; }
            var q = pr(nx(e.x[i]), ny(e.y[i]), nz(e.z[i]));
            if (!acik) { c.moveTo(q[0], q[1]); acik = true; } else c.lineTo(q[0], q[1]);
            parca.push(q);
            self._noktalar.push({ sx: q[0], sy: q[1], derin: q[2] - 0.01, x: e.x[i], y: e.y[i], z: e.z[i], seri: seri });
        }
        c.stroke();
        return parca;
    };
    P._cizgiNokta = function (c, pr, nx, ny, nz, zt, hal, olcek) {
        var self = this, BZ = this._bz || BZ0;
        var cz = (hal.cizgiler || []).map(function (e, k) {
            var d = 0, say = 0;
            for (var i = 0; i < e.x.length; i++) {
                if (e.x[i] == null || e.y[i] == null || e.z[i] == null) continue;
                d += pr(nx(e.x[i]), ny(e.y[i]), nz(e.z[i]))[2]; say++;
            }
            return { e: e, d: say ? d / say : 0, k: k };
        });
        var nn = Math.max(1, cz.length - 1);
        cz.sort(function (a, b) { return b.d - a.d; });
        cz.forEach(function (o) {
            // Tur-194: açık `renk` (ör. VaR şeritlerinde model ailesi) paletten önce gelir.
            var e = o.e, col = e.renk ? hexRgb(e.renk) : cz.length <= KATEGORI.length ? hexRgb(KATEGORI[o.k % KATEGORI.length])
                : renk(0.22 + 0.78 * o.k / nn, olcek === 'iki_yonlu' ? 'sirali' : olcek);
            if (e.dolgu) {
                var ust = [], alt = [];
                for (var i = 0; i < e.x.length; i++) {
                    if (e.x[i] == null || e.y[i] == null || e.z[i] == null) continue;
                    ust.push(pr(nx(e.x[i]), ny(e.y[i]), nz(e.z[i])));
                    alt.push(pr(nx(e.x[i]), ny(e.y[i]), -BZ));
                }
                if (ust.length > 1) {
                    c.beginPath(); c.moveTo(ust[0][0], ust[0][1]);
                    for (i = 1; i < ust.length; i++) c.lineTo(ust[i][0], ust[i][1]);
                    for (i = alt.length - 1; i >= 0; i--) c.lineTo(alt[i][0], alt[i][1]);
                    c.closePath(); c.fillStyle = rgba(col, 0.9, 0.30); c.fill();
                }
            }
            self._cizgi(c, pr, nx, ny, nz, e, rgba(col, 1.1, 1), 1.6, e.ad);
        });
        // Nokta sahnesi ya da (Tur-194) çizgilerin ÜSTÜNDEKİ nokta katmanı (VaR ihlalleri): uzaktan yakına çizilir.
        if (hal.noktalar) {
            var n = hal.noktalar, liste = [], acik = n.renk ? hexRgb(n.renk) : null;
            for (var i = 0; i < n.x.length; i++) {
                if (n.x[i] == null || n.y[i] == null || n.z[i] == null) continue;
                var q = pr(nx(n.x[i]), ny(n.y[i]), nz(n.z[i]));
                liste.push({ q: q, v: n.z[i], i: i });
            }
            liste.sort(function (a, b) { return b.q[2] - a.q[2]; });
            liste.forEach(function (o) {
                c.beginPath(); c.arc(o.q[0], o.q[1], 3.4, 0, Math.PI * 2);
                c.fillStyle = rgba(acik || renk(zt(o.v), olcek)); c.fill();
                c.strokeStyle = 'rgba(8,12,20,.55)'; c.lineWidth = 0.6; c.stroke();
                self._noktalar.push({ sx: o.q[0], sy: o.q[1], derin: o.q[2] - 0.02, x: n.x[o.i], y: n.y[o.i], z: o.v,
                    seri: n.etiket ? n.etiket[o.i] : null });
            });
        }
    };
    P._isaret = function (c, pr, nx, ny, nz, m) {
        var BZ = this._bz || BZ0, X = nx(m.x), Y = ny(m.y);
        if (!(X >= -1.001 && X <= 1.001 && Y >= -1.001 && Y <= 1.001)) return;
        var alt = pr(X, Y, -BZ), ust = pr(X, Y, BZ);
        c.setLineDash([4, 4]); c.strokeStyle = 'rgba(255,255,255,.75)'; c.lineWidth = 1.2;
        c.beginPath(); c.moveTo(alt[0], alt[1]); c.lineTo(ust[0], ust[1]); c.stroke(); c.setLineDash([]);
        if (m.z != null) { var q = pr(X, Y, nz(m.z)); c.beginPath(); c.arc(q[0], q[1], 4.5, 0, Math.PI * 2); c.fillStyle = '#fff'; c.fill(); }
        c.fillStyle = '#e6edf6'; c.font = '600 11px system-ui,sans-serif'; c.textAlign = 'center';
        c.fillText(m.etiket || '', ust[0], ust[1] - 6);
    };

    // ---------------------------------------------------------------- zemin konturu (marching squares)
    // Yüzeyin zemine düşen eş-yükselti çizgileri = aynı verinin 2B kontur/ısı haritası. Seviyeler aralığın 9 iç noktası;
    // eyer hücrede (iki çapraz köşe yukarıda) iki ayrı parça çizilir — belirsizlik merkez değerle çözülmez (görsel amaçlı).
    P._kontur = function (c, pr, X, Y, z, zar, ct, olcek) {
        var BZ = this._bz || BZ0, lo = zar[0], hi = zar[1], seviyeler = [];
        for (var q = 1; q <= 9; q++) seviyeler.push(lo + (hi - lo) * q / 10);
        c.lineWidth = 1;
        function nokta(xa, ya, va, xb, yb, vb, L) {
            var u = (L - va) / ((vb - va) || 1e-12);
            return pr(xa + (xb - xa) * u, ya + (yb - ya) * u, -BZ);
        }
        for (var s = 0; s < seviyeler.length; s++) {
            var L = seviyeler[s];
            c.strokeStyle = rgba(renk(ct(L), olcek), 1.05, 0.75);
            c.beginPath();
            for (var j = 0; j < Y.length - 1; j++) {
                for (var i = 0; i < X.length - 1; i++) {
                    var a = z[j][i], b = z[j][i + 1], d = z[j + 1][i + 1], e = z[j + 1][i];
                    if (a == null || b == null || d == null || e == null) continue;
                    var kenar = [];
                    if ((a < L) !== (b < L)) kenar.push(nokta(X[i], Y[j], a, X[i + 1], Y[j], b, L));
                    if ((b < L) !== (d < L)) kenar.push(nokta(X[i + 1], Y[j], b, X[i + 1], Y[j + 1], d, L));
                    if ((d < L) !== (e < L)) kenar.push(nokta(X[i + 1], Y[j + 1], d, X[i], Y[j + 1], e, L));
                    if ((e < L) !== (a < L)) kenar.push(nokta(X[i], Y[j + 1], e, X[i], Y[j], a, L));
                    for (var k = 0; k + 1 < kenar.length; k += 2) {
                        c.moveTo(kenar[k][0], kenar[k][1]); c.lineTo(kenar[k + 1][0], kenar[k + 1][1]);
                    }
                }
            }
            c.stroke();
        }
    };

    // ---------------------------------------------------------------- kesit: yüzeyde vurgu + 2B mini grafikler
    P._kesitCiz = function (c, pr, nx, ny, nz, z, w, h) {
        var s = this.sahne, k = this.kesit, ex = s.eksen, self = this;
        function hat(pts, renkStr) {
            c.strokeStyle = renkStr; c.lineWidth = 2.6; c.beginPath();
            var acik = false;
            pts.forEach(function (p) {
                if (!p) { acik = false; return; }
                if (!acik) { c.moveTo(p[0], p[1]); acik = true; } else c.lineTo(p[0], p[1]);
            });
            c.stroke();
        }
        hat(s.x.map(function (xv, i) { return z[k.j][i] == null ? null : pr(nx(xv), ny(s.y[k.j]), nz(z[k.j][i])); }), '#22d3ee');
        hat(s.y.map(function (yv, j) { return z[j][k.i] == null ? null : pr(nx(s.x[k.i]), ny(yv), nz(z[j][k.i])); }), '#e879f9');
        var kv = this.kesitVerisi();
        var dar = this._dar, gh = dar ? 62 : 104, gw, x2, y1, y2;
        if (dar) { gw = w - 24; y2 = h - gh - 26; y1 = y2 - gh - 6; x2 = 12; }
        else { gw = Math.min(250, (w - 110) / 2); y1 = y2 = h - gh - 10; x2 = 22 + gw; }
        this._miniGrafik(c, 12, y1, gw, gh, kv.xEkseni, kv.xDeger, k.i, '#22d3ee',
            ex.x.ad + ' boyunca · ' + ex.y.ad + ' = ' + eksenMetni(ex.y, s.y[k.j]), ex.x);
        this._miniGrafik(c, x2, y2, gw, gh, kv.yEkseni, kv.yDeger, k.j, '#e879f9',
            ex.y.ad + ' boyunca · ' + ex.x.ad + ' = ' + eksenMetni(ex.x, s.x[k.i]), ex.y);
    };
    P._miniGrafik = function (c, x, y, w, h, xs, vs, secili, renkStr, baslik, eksen) {
        var gec = vs.filter(function (v) { return v != null && isFinite(v); });
        c.fillStyle = 'rgba(11,15,22,0.92)'; c.fillRect(x, y, w, h);
        c.strokeStyle = 'rgba(148,163,184,0.35)'; c.lineWidth = 1; c.strokeRect(x, y, w, h);
        c.fillStyle = '#cbd5e1'; c.font = '600 10px system-ui,sans-serif'; c.textAlign = 'left';
        c.fillText(kisalt2(baslik, Math.floor(w / 6)), x + 6, y + 13);
        if (gec.length < 2) return;
        var lo = Math.min.apply(null, gec), hi = Math.max.apply(null, gec), sp = (hi - lo) || 1;
        var x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs), spx = (x1 - x0) || 1;
        var px = function (v) { return x + 8 + (w - 16) * (v - x0) / spx; };
        var py = function (v) { return y + h - 16 - (h - 36) * (v - lo) / sp; };
        if (lo < 0 && hi > 0) {
            c.strokeStyle = 'rgba(148,163,184,0.35)'; c.setLineDash([3, 3]); c.beginPath();
            c.moveTo(x + 8, py(0)); c.lineTo(x + w - 8, py(0)); c.stroke(); c.setLineDash([]);
        }
        c.strokeStyle = renkStr; c.lineWidth = 1.8; c.beginPath();
        var acik = false;
        for (var i = 0; i < xs.length; i++) {
            if (vs[i] == null || !isFinite(vs[i])) { acik = false; continue; }
            if (!acik) { c.moveTo(px(xs[i]), py(vs[i])); acik = true; } else c.lineTo(px(xs[i]), py(vs[i]));
        }
        c.stroke();
        if (vs[secili] != null) { c.fillStyle = '#ffffff'; c.beginPath(); c.arc(px(xs[secili]), py(vs[secili]), 3.2, 0, Math.PI * 2); c.fill(); }
        c.fillStyle = '#94a3b8'; c.font = '9px system-ui,sans-serif';
        c.fillText(sayiBicim(hi), x + 6, y + 24); c.fillText(sayiBicim(lo), x + 6, y + h - 4);
        c.textAlign = 'right';
        c.fillText(eksenMetni(eksen, xs[0]) + ' … ' + eksenMetni(eksen, xs[xs.length - 1]), x + w - 6, y + h - 4);
        c.textAlign = 'left';
    };
    function kisalt2(t, n) { t = String(t); return t.length > n ? t.slice(0, n - 1) + '…' : t; }

    // ---------------------------------------------------------------- fark sahnesi (Python `fark_sahnesi` ile AYNI)
    function farkSahnesi(s, i, j) {
        if (!s || !(s.tur === 'yuzey' || s.tur === 'cubuk') || !s.karsilastirilabilir) return null;
        var A = s.haller[i], B = s.haller[j];
        if (!A || !B || i === j) return null;
        var z = A.z.map(function (r, jj) {
            return r.map(function (v, ii) { var w = B.z[jj][ii]; return v == null || w == null ? null : v - w; });
        });
        function sabit(hal) {
            var k = {}; Object.keys(hal).forEach(function (a) { k[a] = hal[a]; });
            k.z_aralik = hal.z_aralik || zAraligi(s, hal);
            return k;
        }
        var y = {}; Object.keys(s).forEach(function (a) { if (a !== 'z_aralik') y[a] = s[a]; });
        var fark = { ad: A.ad + ' − ' + B.ad, z: z, renk: 'iki_yonlu', not: 'hücre hücre A − B (aynı ızgara, aynı birim)' };
        if (A.birim != null) fark.birim = A.birim;
        y.z_olcek = 'hal'; y.hal_kipi = 'secim'; y.fark = [i, j];
        y.haller = [fark, sabit(A), sabit(B)];
        y.notlar = ['Fark hali: ' + A.ad + ' − ' + B.ad].concat(s.notlar || []);
        return y;
    }

    // ---------------------------------------------------------------- eksenler, ızgara, renk çubuğu
    P._eksenler = function (c, pr, al, zar, w, h) {
        var s = this.sahne, ex = s.eksen, BZ = this._bz || BZ0;
        // Arka duvarlar: kameradan UZAK olan X ve Y duvarları; ön kenarlar etiket taşır.
        var arkaX = pr(1, 0, 0)[2] > pr(-1, 0, 0)[2] ? 1 : -1, arkaY = pr(0, 1, 0)[2] > pr(0, -1, 0)[2] ? 1 : -1;
        var onX = -arkaX, onY = -arkaY;
        // Tur-194: çizgi sahnesinde y ekseni kategorik SATIRLARDIR (rejim durumu, VaR modeli) → tüm adlar yazılır.
        var tx = this._tikler(ex.x, al.x, s.tur), ty = this._tikler(ex.y, al.y, s.tur, s.tur === 'cizgi');
        var tz = guzelAdimlar(zar[0], zar[1], 5).filter(function (v) { return v >= zar[0] - 1e-12 && v <= zar[1] + 1e-12; });
        var nx = function (v) { return -1 + 2 * (v - al.x[0]) / (al.x[1] - al.x[0]); };
        var ny = function (v) { return -1 + 2 * (v - al.y[0]) / (al.y[1] - al.y[0]); };
        var nz = function (v) { return -BZ + 2 * BZ * (v - zar[0]) / ((zar[1] - zar[0]) || 1); };
        function cizgi(a, b, stil, kal) {
            var p = pr(a[0], a[1], a[2]), q = pr(b[0], b[1], b[2]);
            c.strokeStyle = stil; c.lineWidth = kal || 1; c.beginPath(); c.moveTo(p[0], p[1]); c.lineTo(q[0], q[1]); c.stroke();
        }
        var izg = 'rgba(148,163,184,0.13)', kenar = 'rgba(148,163,184,0.38)';
        c.setLineDash([]);
        // zemin + arka duvar ızgarası
        tx.forEach(function (t) { var X = nx(t.v); cizgi([X, -1, -BZ], [X, 1, -BZ], izg); cizgi([X, arkaY, -BZ], [X, arkaY, BZ], izg); });
        ty.forEach(function (t) { var Y = ny(t.v); cizgi([-1, Y, -BZ], [1, Y, -BZ], izg); cizgi([arkaX, Y, -BZ], [arkaX, Y, BZ], izg); });
        tz.forEach(function (v) { var Z = nz(v); cizgi([-1, arkaY, Z], [1, arkaY, Z], izg); cizgi([arkaX, -1, Z], [arkaX, 1, Z], izg); });
        // kutu kenarları (zemin çerçevesi + arka dikey kenar)
        cizgi([-1, -1, -BZ], [1, -1, -BZ], kenar); cizgi([1, -1, -BZ], [1, 1, -BZ], kenar);
        cizgi([1, 1, -BZ], [-1, 1, -BZ], kenar); cizgi([-1, 1, -BZ], [-1, -1, -BZ], kenar);
        cizgi([arkaX, arkaY, -BZ], [arkaX, arkaY, BZ], kenar);
        cizgi([-1, arkaY, BZ], [1, arkaY, BZ], kenar); cizgi([arkaX, -1, BZ], [arkaX, 1, BZ], kenar);
        // etiketler
        var dar = this._dar;
        c.fillStyle = '#94a3b8'; c.font = dar ? '9px system-ui,sans-serif' : '11px system-ui,sans-serif';
        // Etiket tuvalden taşmasın: hizaya göre genişlik kadar içeri kıstırılır (dar ekranda eksen adları kenara düşer).
        function yaz(metin, p, hiza) {
            hiza = hiza || 'center';
            var gen = c.measureText(metin).width, x = p[0];
            if (hiza === 'center') x = Math.max(gen / 2 + 2, Math.min(w - gen / 2 - 2, x));
            else if (hiza === 'left') x = Math.max(2, Math.min(w - gen - 2, x));
            else x = Math.max(gen + 2, Math.min(w - 2, x));
            c.textAlign = hiza; c.fillText(metin, x, Math.max(10, Math.min(h - 3, p[1])));
        }
        // Tur-194: işaret etiketleri kenara DİK itilir. Eskiden kutu merkezinden ışınsal itiliyordu → ön köşede x'in son ve
        // y'nin ilk etiketi aynı noktaya düşüp üst üste biniyordu ("2026-12-17" ↔ "SPY–QQQ"). Hiza itme yönündendir
        // (sağa itilen sola hizalı, sola itilen sağa hizalı); eksen adı işaret etiketlerinin ötesine yazılır.
        function dik(p0, p1, mesafe) {
            var dx = p1[0] - p0[0], dy = p1[1] - p0[1], L = Math.hypot(dx, dy) || 1, ux = dx / L, uy = dy / L;
            var hiza = ux > 0.4 ? 'left' : ux < -0.4 ? 'right' : 'center';
            return { p: [p0[0] + ux * mesafe, p0[1] + uy * mesafe + (uy > 0.4 ? 8 : uy > -0.4 ? 4 : 0)], hiza: hiza };
        }
        function etiketle(liste, kenar) {
            var en = 0, hiza = 'center';
            liste.forEach(function (t) {
                var e = dik(kenar(t.v, 1), kenar(t.v, 1.6), 9);
                yaz(t.m, e.p, e.hiza);
                en = Math.max(en, c.measureText(t.m).width); hiza = e.hiza;
            });
            return { en: en, hiza: hiza };
        }
        var bx = etiketle(tx, function (v, k) { return pr(nx(v), onY * k, -BZ); });
        var by = etiketle(ty, function (v, k) { return pr(onX * k, ny(v), -BZ); });
        // z etiketleri: ekranda en solda kalan dikey kenar
        var dikey = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(function (k) { return { k: k, p: pr(k[0], k[1], 0) }; });
        dikey.sort(function (a, b) { return a.p[0] - b.p[0]; });
        var zk = dikey[0].k;
        tz.forEach(function (v) { var p = pr(zk[0], zk[1], nz(v)); yaz(sayiBicim(v), [p[0] - 8, p[1] + 3], 'right'); });
        // eksen adları
        c.fillStyle = '#cbd5e1'; c.font = dar ? '600 10px system-ui,sans-serif' : '600 12px system-ui,sans-serif';
        function ad(e) { return e.ad + (e.birim && !e.etiketler ? ' (' + e.birim + ')' : ''); }
        var adX = dik(pr(0, onY, -BZ), pr(0, onY * 1.6, -BZ), 9 + (bx.hiza === 'center' ? 17 : bx.en + 12));
        yaz(ad(ex.x), adX.p, adX.hiza);
        var adY = dik(pr(onX, 0, -BZ), pr(onX * 1.6, 0, -BZ), 9 + (by.hiza === 'center' ? 17 : by.en + 12));
        yaz(ad(ex.y), adY.p, adY.hiza);
        var zp = pr(zk[0], zk[1], BZ);
        var hb = this.sahne.haller[this.halIdx].birim;
        var zMetin = ad(ex.z) + (hb && hb !== ex.z.birim ? ' · ' + hb : '');
        // Uzun z başlığı sol kenardan taşmasın: sağa hizalı başlangıç tuvalin dışına düşüyorsa sola hizala.
        if (zp[0] - 6 - c.measureText(zMetin).width < 4) yaz(zMetin, [4, zp[1] - 12], 'left');
        else yaz(zMetin, [zp[0] - 6, zp[1] - 12], 'right');
    };
    P._tikler = function (e, ar, tur, tam) {
        if (e.etiketler && e.etiketler.length) {
            var hedef = tam ? (this._dar ? 8 : 18) : tur === 'cubuk' ? (this._dar ? 8 : 16) : (this._dar ? 3 : 6);
            var n = e.etiketler.length, adim = Math.max(1, Math.ceil(n / hedef)), out = [];
            for (var i = 0; i < n; i += adim) out.push({ v: i, m: kisalt(e.etiketler[i]) });
            if (tur !== 'cubuk' && out[out.length - 1].v !== n - 1 && n - 1 - out[out.length - 1].v > adim / 2) {
                out.push({ v: n - 1, m: kisalt(e.etiketler[n - 1]) });
            }
            return out;
        }
        var lo = tur === 'cubuk' ? ar[0] + 0.5 : ar[0], hi = tur === 'cubuk' ? ar[1] - 0.5 : ar[1];
        return guzelAdimlar(lo, hi, this._dar ? 3 : 5).filter(function (v) { return v >= lo - 1e-9 && v <= hi + 1e-9; })
            .map(function (v) { return { v: v, m: sayiBicim(v) }; });
    };
    function kisalt(t) { t = String(t); return t.length > 12 ? t.slice(0, 11) + '…' : t; }
    P._renkCubugu = function (c, w, h, zar, olcek) {
        if (this._dar) return this._renkCubuguYatay(c, w, h, zar, olcek);
        var x = w - 46, y0 = 40, y1 = h - 50, gw = 12;
        if (y1 - y0 < 60) return;
        for (var i = 0; i <= 60; i++) {
            var t = i / 60, y = y1 - (y1 - y0) * t;
            c.fillStyle = rgba(renk(t, olcek)); c.fillRect(x, y - (y1 - y0) / 60 - 0.5, gw, (y1 - y0) / 60 + 1);
        }
        c.strokeStyle = 'rgba(148,163,184,.4)'; c.lineWidth = 1; c.strokeRect(x, y0, gw, y1 - y0);
        c.fillStyle = '#94a3b8'; c.font = '10px system-ui,sans-serif'; c.textAlign = 'right';
        var M = Math.max(Math.abs(zar[0]), Math.abs(zar[1]));
        c.fillText(sayiBicim(olcek === 'iki_yonlu' ? M : zar[1]), Math.min(w - 2, x + gw + 30), y0 - 6);
        c.fillText(sayiBicim(olcek === 'iki_yonlu' ? -M : zar[0]), Math.min(w - 2, x + gw + 30), y1 + 14);
    };
    // Dar ekran: renk çubuğu altta yatay (dikey çubuk 46 px genişlik yiyordu).
    P._renkCubuguYatay = function (c, w, h, zar, olcek) {
        var x0 = 30, x1 = w - 12, y = h - 14, gh = 7;
        if (x1 - x0 < 40) return;
        for (var i = 0; i <= 60; i++) {
            var t = i / 60, x = x0 + (x1 - x0) * t;
            c.fillStyle = rgba(renk(t, olcek)); c.fillRect(x - 0.5, y, (x1 - x0) / 60 + 1, gh);
        }
        c.strokeStyle = 'rgba(148,163,184,.4)'; c.lineWidth = 1; c.strokeRect(x0, y, x1 - x0, gh);
        var M = Math.max(Math.abs(zar[0]), Math.abs(zar[1]));
        c.fillStyle = '#94a3b8'; c.font = '9px system-ui,sans-serif';
        c.textAlign = 'left'; c.fillText(sayiBicim(olcek === 'iki_yonlu' ? -M : zar[0]), x0, y - 3);
        c.textAlign = 'right'; c.fillText(sayiBicim(olcek === 'iki_yonlu' ? M : zar[1]), x1, y - 3);
    };
    P._lejant = function (c, ekler, w, h) {
        var hal = this.sahne.haller[this.halIdx];
        c.textAlign = 'left'; c.font = '600 12px system-ui,sans-serif'; c.fillStyle = '#e6edf6';
        // Hal adı ve sayaç AYRI yazılır: İngilizce kip tuval metnini sözlükten TAM eşleşmeyle çevirir (pano_i18n).
        c.fillText(hal.ad, 12, 20);
        if (this.sahne.haller.length > 1) {
            c.fillStyle = '#94a3b8';
            c.fillText('(' + (this.halIdx + 1) + '/' + this.sahne.haller.length + ')', 18 + c.measureText(hal.ad).width, 20);
        }
        c.font = '11px system-ui,sans-serif';
        var y = 38, gor = {};
        ekler.forEach(function (e) {
            if (gor[e.ad] || y > h - 20) return;
            gor[e.ad] = true;
            c.fillStyle = e.renk; c.fillRect(12, y - 8, 14, 3);
            c.fillStyle = '#cbd5e1'; c.fillText(e.ad, 32, y - 3);
            y += 16;
        });
    };

    Nihai3B.RENK_DURAKLARI = RENK_DURAKLARI;
    Nihai3B.zAraligi = zAraligi;
    Nihai3B.renk = renk;
    Nihai3B.renkKonumu = renkKonumu;
    Nihai3B.farkSahnesi = farkSahnesi;
    Nihai3B.kiyasSatirlari = kiyasSatirlari;
    Nihai3B.sayiBicim = sayiBicim;
    kok.Nihai3B = Nihai3B;
})(typeof window !== 'undefined' ? window : this);
