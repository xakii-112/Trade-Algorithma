/*
 * nihai/native/quant_cekirdek.c — Tur-129: quant çekirdeklerinin C karşılıkları.
 *
 * NEDEN C: buradaki her döngü DOĞRUSAL OLMAYAN, SIRALI bir özyinelemedir (t adımı t-1'in
 * sonucuna doğrusal olmayan biçimde bağlıdır). numpy ile vektörleştirilemez, GARCH(1,1)/GJR'deki
 * gibi `scipy.signal.lfilter`'a da indirgenemez; Python'da her adım yorumlayıcıdan geçer.
 *
 * BİT-DENKLİK SÖZLEŞMESİ (nq_egarch_yol, nq_garch_m_nll, nq_hawkes_a): Python referansıyla AYNI
 * işlem sırası, FMA kasılması KAPALI (-ffp-contract=off, tools/build_native.py) ve aynı libm
 * (UCRT exp/log — ölçüldü: 2.000.000 örnekte math.exp/math.log ile 0 fark). Sonuç Python döngüsüyle
 * `np.array_equal`dir; tests/test_tur129_* bunu kilitler. Bu yüzden -ffast-math/-march=native YOK.
 *
 * nq_garch_nll_grad / nq_garch_suz yeni kayan-pencere VaR motoru içindir (nihai/ai/risk_geritest.py):
 * olabilirlik + ANALİTİK gradyan (sonlu fark yerine) — SLSQP'ye jac=True verilir.
 *
 * Bu dosya değişince kaynak özeti değişir; yükleyici eski DLL'i KULLANMAZ (Python yedeğine düşer)
 * ve `python -m tools.build_native` yeniden derler.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define NQ_API __declspec(dllexport)
#else
#define NQ_API __attribute__((visibility("default")))
#endif

#ifndef NQ_KAYNAK_OZETI
#define NQ_KAYNAK_OZETI "tanimsiz"
#endif

#define NQ_ABI 2   /* Tur-191: +nq_garch_t_parca, +nq_caviar_yol, +nq_caviar_kayip, +nq_caviar_nm */
#define NQ_IKI_PI (2.0 * 3.141592653589793)

NQ_API int32_t nq_abi(void) { return NQ_ABI; }

NQ_API const char *nq_kaynak_ozeti(void) { return NQ_KAYNAK_OZETI; }

/* EGARCH(1,1) log-varyans yolu — quant_math._egarch_logs2_path ile bit-denk.
 * Dönüş: 0 tamam; 1 exp taşması / 2 sıfıra bölme (Python bu durumlarda OverflowError /
 * ZeroDivisionError fırlatır — sarmalayıcı Python yoluna düşer ve aynı istisna oluşur). */
NQ_API int32_t nq_egarch_yol(const double *resid, int64_t n, double omega, double alpha,
                             double gamma, double beta, double logvar0, double eabs,
                             double *out) {
    if (n <= 0) return 0;
    if (!resid || !out) return 1;
    double prev = logvar0;
    out[0] = logvar0;
    for (int64_t t = 1; t < n; t++) {
        double e = resid[t - 1];
        double yari = 0.5 * prev;
        double s = exp(yari);
        if (isinf(s) && isfinite(yari)) return 1;
        if (s == 0.0) return 2;
        double z = e / s;
        prev = omega + alpha * (fabs(z) - eabs) + gamma * z + beta * prev;
        /* Tur-131 (BULGU-131-B8): Tur-130'un "önce sor, sonra kırp" dersi (BULGU-130-3) bu yola gelmemişti —
         * omega = inf yolu [0, 50, 50, 50]'ye kırpıyor, NLL 1e10 cezası yerine sahte sonlu 78,68 dönüyordu.
         * ±inf artık NaN olur; NaN yol boyunca yayılır ve _egarch_neg_loglik cezayı verir. */
        if (isinf(prev)) {
            prev = NAN;
        } else if (prev > 50.0) {
            prev = 50.0;
        } else if (prev < -50.0) {
            prev = -50.0;
        }
        out[t] = prev;
    }
    return 0;
}

/* GARCH-M negatif log-olabilirlik döngüsü — quant_math._garch_m_neg_loglik ile bit-denk.
 * Parametre kısıtı (omega>0 …) Python sarmalayıcıda denetlenir. Dönüş 0: *out = 0,5·ll;
 * 1: Python'un 1e18 cezası (dejenere varyans / taşan artık / sonlu olmayan toplam). */
NQ_API int32_t nq_garch_m_nll(const double *r, int64_t n, double mu, double delta, double omega,
                              double alpha, double beta, double var0, double *out) {
    if (n <= 0 || !r || !out || !(var0 > 0.0) || !isfinite(var0) || !isfinite(mu) || !isfinite(delta)
            || !isfinite(omega) || !isfinite(alpha) || !isfinite(beta)) {
        return 1;
    }
    double s2prev = var0;
    double ll = 0.0;
    for (int64_t t = 0; t < n; t++) {
        double s2t;
        if (t > 0) {
            double e = r[t - 1] - (mu + delta * s2prev);
            s2t = omega + alpha * e * e + beta * s2prev;
            if (!(s2t > 0.0) || !isfinite(s2t)) return 1;
        } else {
            s2t = var0;
        }
        double et = r[t] - (mu + delta * s2t);
        if (!isfinite(et) || fabs(et) > 1e150) return 1;
        ll += log(NQ_IKI_PI * s2t) + et * et / s2t;
        if (!isfinite(ll)) return 1;
        s2prev = s2t;
    }
    *out = 0.5 * ll;
    return 0;
}

/* Hawkes üstel çekirdek A_i özyinelemesi (Ozaki 1979) — advanced_math._hawkes_neg_loglik ile
 * bit-denk: A_0 = 0, A_i = exp(-beta·(t_i − t_{i−1}))·(1 + A_{i−1}). */
NQ_API int32_t nq_hawkes_a(const double *t, int64_t n, double beta, double *a) {
    if (n < 0 || !isfinite(beta) || beta <= 0.0) return 1;
    if (n == 0) return 0;
    if (!t || !a || !isfinite(t[0])) return 1;
    a[0] = 0.0;
    for (int64_t i = 1; i < n; i++) {
        double dt = t[i] - t[i - 1];
        if (!isfinite(dt) || dt < 0.0) return 1;
        a[i] = exp(-beta * dt) * (1.0 + a[i - 1]);
        if (!isfinite(a[i])) return 1;
    }
    return 0;
}

/* GARCH ailesi Gauss NLL + analitik gradyan (birim-varyans ölçeğinde artıklar).
 *   model 0: GARCH(1,1)  theta = (omega, alpha, beta)          s2_t = w + a e² + b s2
 *   model 1: GJR         theta = (omega, alpha, gamma, beta)   s2_t = w + (a + g·1[e<0]) e² + b s2
 *   model 2: EGARCH      theta = (omega, alpha, gamma, beta)   h_t = w + a(|z|−E) + g z + b h, h=ln s2
 * Başlangıç: s2_0 = var0 (EGARCH'ta h_0 = ln var0), türevi 0. EGARCH ±50 kırpmasında türev 0.
 * Dönüş 0 tamam; 1 dejenere (s2 ≤ 0 / sonlu değil) — sarmalayıcı 1e10 cezası verir. */
NQ_API int32_t nq_garch_nll_grad(int32_t model, const double *eps, int64_t n, const double *theta,
                                 double var0, double eabs, double *nll, double *grad) {
    if (model < 0 || model > 2) return 1;
    const int k = (model == 0) ? 3 : 4;
    double g[4] = {0.0, 0.0, 0.0, 0.0};
    double gs[4] = {0.0, 0.0, 0.0, 0.0};
    double toplam = 0.0;
    /* Tur-130 (BULGU-130-1): var0 ≤ 0 / sonlu değil → ln(var0) ve s2 yolu tanımsız; Python yedeği ValueError atıyordu. */
    if (n <= 0 || !eps || !theta || !nll || !grad || !(var0 > 0.0) || !isfinite(var0)) return 1;
    for (int j = 0; j < k; j++) {
        if (!isfinite(theta[j])) return 1;
    }
    if (model == 2 && !isfinite(eabs)) return 1;
    if (model == 0 || model == 1) {
        const double w = theta[0], a = theta[1];
        const double gm = (model == 1) ? theta[2] : 0.0;
        const double b = (model == 1) ? theta[3] : theta[2];
        double s2 = var0;
        for (int64_t t = 0; t < n; t++) {
            if (t > 0) {
                const double ep = eps[t - 1];
                const double e2 = ep * ep;
                const double neg = (ep < 0.0) ? 1.0 : 0.0;
                const double s2p = s2;
                s2 = w + (a + gm * neg) * e2 + b * s2p;
                if (model == 0) {
                    g[0] = 1.0 + b * g[0];
                    g[1] = e2 + b * g[1];
                    g[2] = s2p + b * g[2];
                } else {
                    g[0] = 1.0 + b * g[0];
                    g[1] = e2 + b * g[1];
                    g[2] = neg * e2 + b * g[2];
                    g[3] = s2p + b * g[3];
                }
            }
            if (!(s2 > 0.0) || !isfinite(s2)) return 1;
            const double e2t = eps[t] * eps[t];
            toplam += log(NQ_IKI_PI * s2) + e2t / s2;
            /* Tur-130 (BULGU-130-2): 1/s2 − e²/(s2·s2) biçimi s2 < 1,5e-154'te s2·s2 = 0 alt taşmasıyla 0/0 = NaN
             * veriyordu (NLL sonluyken). Cebirsel eşdeğeri kareyi hiç kurmaz. Tur-185 (13O-4): t == 0'da g == 0. */
            if (t > 0) {
                const double c = 0.5 * (1.0 - e2t / s2) / s2;
                for (int j = 0; j < k; j++) gs[j] += c * g[j];
            }
        }
    } else if (model == 2) {
        const double w = theta[0], a = theta[1], gm = theta[2], b = theta[3];
        double h = log(var0);
        for (int64_t t = 0; t < n; t++) {
            if (t > 0) {
                const double hp = h;
                const double s = exp(0.5 * hp);
                if (!(s > 0.0) || !isfinite(s)) return 1;
                const double z = eps[t - 1] / s;
                const double sgn = (z > 0.0) ? 1.0 : ((z < 0.0) ? -1.0 : 0.0);
                h = w + a * (fabs(z) - eabs) + gm * z + b * hp;
                /* Tur-130 (BULGU-130-3): ±inf > 50 DOĞRUDUR → kırpma ±inf'i ±50'ye çevirip aşağıdaki sonluluk
                 * denetimini ölü kod yapıyordu (eps/theta = inf sahte sonlu NLL veriyordu). Önce sor, sonra kırp. */
                if (!isfinite(z) || !isfinite(h)) return 1;
                const double carpan = b - 0.5 * z * (a * sgn + gm);
                if (h > 50.0 || h < -50.0) {
                    h = (h > 50.0) ? 50.0 : -50.0;
                    g[0] = g[1] = g[2] = g[3] = 0.0;
                } else {
                    const double g0 = 1.0 + carpan * g[0];
                    const double g1 = (fabs(z) - eabs) + carpan * g[1];
                    const double g2 = z + carpan * g[2];
                    const double g3 = hp + carpan * g[3];
                    g[0] = g0; g[1] = g1; g[2] = g2; g[3] = g3;
                }
            }
            if (!isfinite(h)) return 1;
            const double e2t = eps[t] * eps[t];
            const double ters = exp(-h);
            if (!isfinite(ters)) return 1;
            toplam += h + log(NQ_IKI_PI) + e2t * ters;
            if (t > 0) {
                const double c = 0.5 * (1.0 - e2t * ters);
                for (int j = 0; j < 4; j++) gs[j] += c * g[j];
            }
        }
    } else {
        return 1;
    }
    if (!isfinite(toplam)) return 1;
    /* Tur-130 (BULGU-130-2): NLL sonlu kalırken |çarpan| > 1 olan kutu-içi EGARCH noktasında gradyan özyinelemesi
     * üstel büyüyüp taşıyordu → (sonlu NLL, NaN gradyan) ve L-BFGS-B success=True, fun=5,6e24 raporluyordu. */
    for (int j = 0; j < k; j++) {
        if (!isfinite(gs[j])) return 1;
    }
    *nll = 0.5 * toplam;
    for (int j = 0; j < k; j++) grad[j] = gs[j];
    return 0;
}

/* Koşullu varyans süzgeci: s2_out[0..n] (n+1 değer; son değer eps[n−1]'den sonraki BİR ADIM
 * İLERİ öngörüdür). Model/theta/var0 nq_garch_nll_grad ile aynı anlam. Dönüş 0 tamam; 1 dejenere. */
NQ_API int32_t nq_garch_suz(int32_t model, const double *eps, int64_t n, const double *theta,
                            double var0, double eabs, double *s2_out) {
    /* Tur-130 (BULGU-130-1): var0 ≤ 0 kod 0 ile NEGATİF varyans dönüyordu ([-1, 1,501]). */
    if (model < 0 || model > 2) return 1;
    const int k = (model == 0) ? 3 : 4;
    if (n < 0 || !theta || !s2_out || !(var0 > 0.0) || !isfinite(var0)) return 1;
    if (n > 0 && !eps) return 1;
    for (int j = 0; j < k; j++) {
        if (!isfinite(theta[j])) return 1;
    }
    if (model == 2 && !isfinite(eabs)) return 1;
    if (model == 0 || model == 1) {
        const double w = theta[0], a = theta[1];
        const double gm = (model == 1) ? theta[2] : 0.0;
        const double b = (model == 1) ? theta[3] : theta[2];
        double s2 = var0;
        s2_out[0] = s2;
        for (int64_t t = 1; t <= n; t++) {
            const double ep = eps[t - 1];
            const double neg = (ep < 0.0) ? 1.0 : 0.0;
            s2 = w + (a + gm * neg) * (ep * ep) + b * s2;
            if (!(s2 > 0.0) || !isfinite(s2)) return 1;
            s2_out[t] = s2;
        }
        return 0;
    }
    if (model == 2) {
        const double w = theta[0], a = theta[1], gm = theta[2], b = theta[3];
        double h = log(var0);
        s2_out[0] = var0;
        for (int64_t t = 1; t <= n; t++) {
            const double s = exp(0.5 * h);
            if (!(s > 0.0) || !isfinite(s)) return 1;
            const double z = eps[t - 1] / s;
            h = w + a * (fabs(z) - eabs) + gm * z + b * h;
            if (!isfinite(z) || !isfinite(h)) return 1;     /* Tur-130 (BULGU-130-3): kırpmadan önce */
            if (h > 50.0) {
                h = 50.0;
            } else if (h < -50.0) {
                h = -50.0;
            }
            if (!isfinite(h)) return 1;
            s2_out[t] = exp(h);
        }
        return 0;
    }
    return 1;
}

/* ===========================================================================================================
 * Tur-191 — KALIN KUYRUK ve KUANTİL
 * ======================================================================================================== */

/* Student-t GARCH ailesi: olabilirliğin ν'dan bağımsız PARÇALARI + θ gradyanı (birim-varyans ölçeği).
 * Yenilik birim varyanslı standart t(ν), ν > 2:
 *   ln f(e_t) = c(ν) − ½·ln s2_t − ((ν+1)/2)·ln(1 + q_t),   q_t = e_t² / ((ν−2)·s2_t),
 *   c(ν) = lnΓ((ν+1)/2) − lnΓ(ν/2) − ½·ln(π(ν−2)).
 * c(ν) ve ν türevindeki digamma C99'da yok → sarmalayıcı (scipy.special) ekler:
 *   NLL      = −n·c(ν) + ½·S_lns2 + ((ν+1)/2)·S_l1
 *   ∂NLL/∂ν  = −n·c'(ν) + ½·S_l1 − ((ν+1) / (2(ν−2)))·S_oran
 * sums = {S_lns2 (EGARCH'ta Σh), S_l1 = Σ log1p(q), S_oran = Σ q/(1+q)}; grad[k] = ∂NLL/∂θ:
 *   ∂NLL/∂s2_t = (½ − ((ν+1)/2)·q/(1+q)) / s2_t  (EGARCH'ta ∂NLL/∂h_t = ½ − ((ν+1)/2)·q/(1+q)).
 * Yol / kırpma / başlangıç / t=0 sözleşmesi nq_garch_nll_grad ile AYNI. EGARCH'ın E|z| sabiti ω'ya katlanan bir
 * yeniden parametrelemedir (α(|z| − E) = α|z| − αE) — t yeniliğinde de en çok olabilirlik noktası değişmez.
 * Dönüş 0 tamam; 1 dejenere. */
NQ_API int32_t nq_garch_t_parca(int32_t model, const double *eps, int64_t n, const double *theta,
                                double var0, double eabs, double nu, double *sums, double *grad) {
    if (model < 0 || model > 2) return 1;
    const int k = (model == 0) ? 3 : 4;
    double g[4] = {0.0, 0.0, 0.0, 0.0};
    double gs[4] = {0.0, 0.0, 0.0, 0.0};
    double s_ln = 0.0, s_l1 = 0.0, s_or = 0.0;
    if (n <= 0 || !eps || !theta || !sums || !grad || !(var0 > 0.0) || !isfinite(var0)) return 1;
    if (!(nu > 2.0) || !isfinite(nu)) return 1;
    for (int j = 0; j < k; j++) {
        if (!isfinite(theta[j])) return 1;
    }
    if (model == 2 && !isfinite(eabs)) return 1;
    const double nm2 = nu - 2.0;
    const double yarim_nu1 = 0.5 * (nu + 1.0);
    if (model == 0 || model == 1) {
        const double w = theta[0], a = theta[1];
        const double gm = (model == 1) ? theta[2] : 0.0;
        const double b = (model == 1) ? theta[3] : theta[2];
        double s2 = var0;
        for (int64_t t = 0; t < n; t++) {
            if (t > 0) {
                const double ep = eps[t - 1];
                const double e2 = ep * ep;
                const double neg = (ep < 0.0) ? 1.0 : 0.0;
                const double s2p = s2;
                s2 = w + (a + gm * neg) * e2 + b * s2p;
                if (model == 0) {
                    g[0] = 1.0 + b * g[0];
                    g[1] = e2 + b * g[1];
                    g[2] = s2p + b * g[2];
                } else {
                    g[0] = 1.0 + b * g[0];
                    g[1] = e2 + b * g[1];
                    g[2] = neg * e2 + b * g[2];
                    g[3] = s2p + b * g[3];
                }
            }
            if (!(s2 > 0.0) || !isfinite(s2)) return 1;
            const double q = (eps[t] * eps[t]) / (nm2 * s2);
            if (!isfinite(q)) return 1;
            const double oran = q / (1.0 + q);
            s_ln += log(s2);
            s_l1 += log1p(q);
            s_or += oran;
            if (t > 0) {
                const double c = (0.5 - yarim_nu1 * oran) / s2;
                for (int j = 0; j < k; j++) gs[j] += c * g[j];
            }
        }
    } else {
        const double w = theta[0], a = theta[1], gm = theta[2], b = theta[3];
        double h = log(var0);
        for (int64_t t = 0; t < n; t++) {
            if (t > 0) {
                const double hp = h;
                const double s = exp(0.5 * hp);
                if (!(s > 0.0) || !isfinite(s)) return 1;
                const double z = eps[t - 1] / s;
                const double sgn = (z > 0.0) ? 1.0 : ((z < 0.0) ? -1.0 : 0.0);
                h = w + a * (fabs(z) - eabs) + gm * z + b * hp;
                if (!isfinite(z) || !isfinite(h)) return 1;          /* önce sor, sonra kırp (Tur-130) */
                const double carpan = b - 0.5 * z * (a * sgn + gm);
                if (h > 50.0 || h < -50.0) {
                    h = (h > 50.0) ? 50.0 : -50.0;
                    g[0] = g[1] = g[2] = g[3] = 0.0;
                } else {
                    const double g0 = 1.0 + carpan * g[0];
                    const double g1 = (fabs(z) - eabs) + carpan * g[1];
                    const double g2 = z + carpan * g[2];
                    const double g3 = hp + carpan * g[3];
                    g[0] = g0; g[1] = g1; g[2] = g2; g[3] = g3;
                }
            }
            const double ters = exp(-h);
            if (!isfinite(ters)) return 1;
            const double q = (eps[t] * eps[t]) * ters / nm2;
            if (!isfinite(q)) return 1;
            const double oran = q / (1.0 + q);
            s_ln += h;
            s_l1 += log1p(q);
            s_or += oran;
            if (t > 0) {
                const double c = 0.5 - yarim_nu1 * oran;
                for (int j = 0; j < 4; j++) gs[j] += c * g[j];
            }
        }
    }
    if (!isfinite(s_ln) || !isfinite(s_l1) || !isfinite(s_or)) return 1;
    for (int j = 0; j < k; j++) {
        if (!isfinite(gs[j])) return 1;
    }
    sums[0] = s_ln;
    sums[1] = s_l1;
    sums[2] = s_or;
    for (int j = 0; j < k; j++) grad[j] = gs[j];
    return 0;
}

/* CAViaR (Engle-Manganelli 2004) — VaR'ı DAĞILIM VARSAYMADAN, kuantilin kendi özyinelemesiyle modeller.
 *   tip 0 SAV : v_t = b0 + b1·v_{t−1} + b2·|r_{t−1}|
 *   tip 1 AS  : v_t = b0 + b1·v_{t−1} + b2·max(r_{t−1}, 0) + b3·max(−r_{t−1}, 0)
 * v POZİTİF VaR büyüklüğüdür (kuantil q_t = −v_t); v_0 çağırandan gelir (pencerenin ampirik kuantili).
 * v_out[0..n]: n+1 değer, sonuncusu r_{n−1}'den sonraki BİR ADIM İLERİ VaR. Dönüş 0 / 1 dejenere. */
static int nq_caviar_ilerlet(int32_t tip, const double *th, double vp, double rp, double *v) {
    if (tip == 0) {
        *v = th[0] + th[1] * vp + th[2] * fabs(rp);
    } else {
        const double pos = (rp > 0.0) ? rp : 0.0;
        const double negm = (rp < 0.0) ? -rp : 0.0;
        *v = th[0] + th[1] * vp + th[2] * pos + th[3] * negm;
    }
    return isfinite(*v) ? 0 : 1;
}

NQ_API int32_t nq_caviar_yol(int32_t tip, const double *r, int64_t n, const double *theta, double v0,
                             double *v_out) {
    if ((tip != 0 && tip != 1) || n < 0 || !theta || !v_out || !isfinite(v0)) return 1;
    if (n > 0 && !r) return 1;
    const int k = (tip == 0) ? 3 : 4;
    for (int j = 0; j < k; j++) {
        if (!isfinite(theta[j])) return 1;
    }
    double v = v0;
    v_out[0] = v;
    for (int64_t t = 1; t <= n; t++) {
        if (!isfinite(r[t - 1])) return 1;
        if (nq_caviar_ilerlet(tip, theta, v, r[t - 1], &v) != 0) return 1;
        v_out[t] = v;
    }
    return 0;
}

/* Ortalama pinball kaybı (1/n)·Σ ρ_α(r_t + v_t), ρ_α(u) = u·(α − 1[u < 0]). |b1| ≥ 1 (durağan değil) ya da
 * sonlu olmayan yol → CEZA 1e10 (Nelder-Mead'i yasak bölgeden iter; kod yine 0). Girdi hatası → kod 1. */
#define NQ_CAVIAR_CEZA 1e10
NQ_API int32_t nq_caviar_kayip(int32_t tip, const double *r, int64_t n, const double *theta, double v0,
                               double alpha, double *f) {
    if ((tip != 0 && tip != 1) || n <= 0 || !r || !theta || !f || !isfinite(v0)) return 1;
    if (!(alpha > 0.0 && alpha < 1.0)) return 1;
    const int k = (tip == 0) ? 3 : 4;
    for (int j = 0; j < k; j++) {
        if (!isfinite(theta[j])) { *f = NQ_CAVIAR_CEZA; return 0; }
    }
    if (!(fabs(theta[1]) < 1.0)) { *f = NQ_CAVIAR_CEZA; return 0; }
    double v = v0;
    double top = 0.0;
    for (int64_t t = 0; t < n; t++) {
        if (t > 0) {
            if (nq_caviar_ilerlet(tip, theta, v, r[t - 1], &v) != 0) { *f = NQ_CAVIAR_CEZA; return 0; }
        }
        const double u = r[t] + v;
        if (!isfinite(u)) { *f = NQ_CAVIAR_CEZA; return 0; }
        top += u * (alpha - ((u < 0.0) ? 1.0 : 0.0));
    }
    const double ort = top / (double)n;
    *f = isfinite(ort) ? ort : NQ_CAVIAR_CEZA;
    return 0;
}

/* Nelder-Mead (scipy `_minimize_neldermead` uyarlamasız sürümü: ρ=1, χ=2, ψ=½, σ=½; ilk simpleks %5 / 0,00025).
 * Sıralama KARARLI eklemeli sıralamadır (eşit f'de önceki sıra korunur) — Python referansı aynısını yapar ve
 * ikisi BİT-DENKTİR (yalnız + − × ÷, karşılaştırma ve fabs; libm yok). Durma: maxfev ya da
 * max|x_i − x_0| ≤ xtol VE max|f_i − f_0| ≤ ftol. k ≤ 4. Dönüş 0 tamam, 1 girdi hatası. */
#define NQ_NM_K 4
static void nq_nm_sirala(double sim[NQ_NM_K + 1][NQ_NM_K], double *fs, int m, int k) {
    for (int i = 1; i < m; i++) {
        double fx = fs[i];
        double x[NQ_NM_K];
        for (int j = 0; j < k; j++) x[j] = sim[i][j];
        int p = i - 1;
        while (p >= 0 && fs[p] > fx) {
            fs[p + 1] = fs[p];
            for (int j = 0; j < k; j++) sim[p + 1][j] = sim[p][j];
            p--;
        }
        fs[p + 1] = fx;
        for (int j = 0; j < k; j++) sim[p + 1][j] = x[j];
    }
}

NQ_API int32_t nq_caviar_nm(int32_t tip, const double *r, int64_t n, double v0, double alpha,
                            const double *x0, int32_t maxfev, double xtol, double ftol,
                            double *x_out, double *f_out, int32_t *nfev_out) {
    if ((tip != 0 && tip != 1) || n <= 0 || !r || !x0 || !x_out || !f_out || !nfev_out) return 1;
    if (!isfinite(v0) || !(alpha > 0.0 && alpha < 1.0) || maxfev < 1) return 1;
    if (!isfinite(xtol) || !isfinite(ftol) || xtol < 0.0 || ftol < 0.0) return 1;
    const int k = (tip == 0) ? 3 : 4;
    for (int j = 0; j < k; j++) {
        if (!isfinite(x0[j])) return 1;
    }
    for (int64_t t = 0; t < n; t++) {
        if (!isfinite(r[t])) return 1;
    }
    double sim[NQ_NM_K + 1][NQ_NM_K];
    double fs[NQ_NM_K + 1];
    int nfev = 0;
    for (int j = 0; j < k; j++) sim[0][j] = x0[j];
    for (int i = 0; i < k; i++) {
        for (int j = 0; j < k; j++) sim[i + 1][j] = x0[j];
        sim[i + 1][i] = (x0[i] != 0.0) ? (1.0 + 0.05) * x0[i] : 0.00025;
        if (!isfinite(sim[i + 1][i])) return 1;
    }
    for (int i = 0; i <= k; i++) {
        nq_caviar_kayip(tip, r, n, sim[i], v0, alpha, &fs[i]);
        nfev++;
    }
    nq_nm_sirala(sim, fs, k + 1, k);
    while (nfev < maxfev) {
        double xmax = 0.0, fmax = 0.0;
        for (int i = 1; i <= k; i++) {
            for (int j = 0; j < k; j++) {
                const double d = fabs(sim[i][j] - sim[0][j]);
                if (d > xmax) xmax = d;
            }
            const double df = fabs(fs[0] - fs[i]);
            if (df > fmax) fmax = df;
        }
        if (xmax <= xtol && fmax <= ftol) break;
        double xbar[NQ_NM_K], xr[NQ_NM_K], xe[NQ_NM_K], xc[NQ_NM_K];
        for (int j = 0; j < k; j++) {
            double top = 0.0;
            for (int i = 0; i < k; i++) top += sim[i][j];
            xbar[j] = top / (double)k;
        }
        for (int j = 0; j < k; j++) xr[j] = (1.0 + 1.0) * xbar[j] - 1.0 * sim[k][j];
        double fxr;
        nq_caviar_kayip(tip, r, n, xr, v0, alpha, &fxr);
        nfev++;
        int kucult = 0;
        if (fxr < fs[0]) {
            for (int j = 0; j < k; j++) xe[j] = (1.0 + 1.0 * 2.0) * xbar[j] - 1.0 * 2.0 * sim[k][j];
            double fxe;
            nq_caviar_kayip(tip, r, n, xe, v0, alpha, &fxe);
            nfev++;
            if (fxe < fxr) {
                for (int j = 0; j < k; j++) sim[k][j] = xe[j];
                fs[k] = fxe;
            } else {
                for (int j = 0; j < k; j++) sim[k][j] = xr[j];
                fs[k] = fxr;
            }
        } else if (fxr < fs[k - 1]) {
            for (int j = 0; j < k; j++) sim[k][j] = xr[j];
            fs[k] = fxr;
        } else if (fxr < fs[k]) {
            for (int j = 0; j < k; j++) xc[j] = (1.0 + 0.5 * 1.0) * xbar[j] - 0.5 * 1.0 * sim[k][j];
            double fxc;
            nq_caviar_kayip(tip, r, n, xc, v0, alpha, &fxc);
            nfev++;
            if (fxc <= fxr) {
                for (int j = 0; j < k; j++) sim[k][j] = xc[j];
                fs[k] = fxc;
            } else {
                kucult = 1;
            }
        } else {
            for (int j = 0; j < k; j++) xc[j] = (1.0 - 0.5) * xbar[j] + 0.5 * sim[k][j];
            double fxcc;
            nq_caviar_kayip(tip, r, n, xc, v0, alpha, &fxcc);
            nfev++;
            if (fxcc < fs[k]) {
                for (int j = 0; j < k; j++) sim[k][j] = xc[j];
                fs[k] = fxcc;
            } else {
                kucult = 1;
            }
        }
        if (kucult) {
            for (int i = 1; i <= k; i++) {
                for (int j = 0; j < k; j++) sim[i][j] = sim[0][j] + 0.5 * (sim[i][j] - sim[0][j]);
                nq_caviar_kayip(tip, r, n, sim[i], v0, alpha, &fs[i]);
                nfev++;
            }
        }
        nq_nm_sirala(sim, fs, k + 1, k);
    }
    for (int j = 0; j < k; j++) {
        if (!isfinite(sim[0][j])) return 1;
        x_out[j] = sim[0][j];
    }
    *f_out = fs[0];
    *nfev_out = nfev;
    return 0;
}
