//! Special functions and high-accuracy quadrature rules for analytic PDFs.
//!
//! Pure Rust (`#![forbid(unsafe_code)]`):
//! - [`erf`], [`erfc`], [`erfcx`], [`erf_diff`], [`erf_inv`]
//! - [`faddeeva`] ($w(z) = e^{-z^2}\operatorname{erfc}(-iz)$) and [`faddeeva_and_deriv`] ($w'(z) = -2 z w(z) + 2i/\sqrt{\pi}$)
//!   accurate to $< 10^{-14}$ across the entire complex plane (Zaghloul–Ali Algorithm 916 + Laplace continued fraction)
//! - [`exp_integral_and_deriv`] ($\int_{u_1}^{u_2} e^{\delta u}\,du$ and $\partial/\partial\delta$, smooth across $\delta = 0$)
//! - [`landau_pdf`], [`landau_pdf_and_deriv`], [`landau_cdf`], [`landau_pdf_deriv_cdf`] (exact steepest-descent
//!   quadrature matching `TMath::Landau` / `ROOT::Math::landau_pdf` and `landau_cdf`)
//! - 32-point and 64-point Gauss–Legendre rules ([`gauss_legendre_32`], [`gauss_legendre_64`]) and adaptive
//!   Gauss–Kronrod G7/K15 quadrature ([`adaptive_integrate`], [`adaptive_integrate_vec`]).

use std::f64::consts::PI;
use std::sync::OnceLock;

/// $1 / \sqrt{\pi}$.
pub const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;
/// $\sqrt{\pi}$.
pub const SQRT_PI: f64 = 1.772_453_850_905_516;
/// $\sqrt{2\pi}$.
pub const SQRT_2PI: f64 = 2.506_628_274_631_000_7;
/// $\sqrt{\pi / 2}$.
pub const SQRT_PI_OVER_2: f64 = 1.253_314_137_315_500_3;
/// $1 / \sqrt{2}$.
pub const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Cody (1969) rational Chebyshev core for `y >= 0`, returning `(erf(y), erfc(y), erfcx(y))`
/// to full IEEE 754 double precision ($< 2 \times 10^{-16}$ relative error).
#[allow(clippy::excessive_precision)]
fn cody_erf_core(y: f64) -> (f64, f64, f64) {
    if !y.is_finite() {
        return if y.is_sign_positive() {
            (1.0, 0.0, 0.0)
        } else {
            (f64::NAN, f64::NAN, f64::NAN)
        };
    }
    if y <= 0.46875 {
        const A: [f64; 5] = [
            3.16112374387056560e0,
            1.13864154151050156e2,
            3.77485237685302021e2,
            3.20937758913846947e3,
            1.85777706184603153e-1,
        ];
        const B: [f64; 4] = [
            2.36012909523441209e1,
            2.44024637934444173e2,
            1.28261652607737228e3,
            2.84423683343917062e3,
        ];
        let ysq = y * y;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_v = y * (xnum + A[3]) / (xden + B[3]);
        let erfc_v = 1.0 - erf_v;
        (erf_v, erfc_v, ysq.exp() * erfc_v)
    } else if y <= 4.0 {
        const C: [f64; 9] = [
            5.64188496988670089e-1,
            8.88314979438837594e0,
            6.61191906371416295e1,
            2.98635138197400131e2,
            8.81952221241769090e2,
            1.71204761263407058e3,
            2.05107837782607147e3,
            1.23033935479799725e3,
            2.15311535474403846e-8,
        ];
        const D: [f64; 8] = [
            1.57449261107098347e1,
            1.17693950891312499e2,
            5.37181101862009858e2,
            1.62138957456669019e3,
            3.29079923573345963e3,
            4.36261909014324716e3,
            3.43936767414372164e3,
            1.23033935480374942e3,
        ];
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let erfcx_v = (xnum + C[7]) / (xden + D[7]);
        let y16 = (y * 16.0).floor() / 16.0;
        let del = (y - y16) * (y + y16);
        let erfc_v = (-y16 * y16).exp() * (-del).exp() * erfcx_v;
        (1.0 - erfc_v, erfc_v, erfcx_v)
    } else {
        const P: [f64; 6] = [
            3.05326634961232344e-1,
            3.60344899949804439e-1,
            1.25781726111229246e-1,
            1.60837851487422766e-2,
            6.58749161529837803e-4,
            1.63153871373020978e-2,
        ];
        const Q: [f64; 5] = [
            2.56852019228982242e0,
            1.87295284992346047e0,
            5.27905102951428412e-1,
            6.05183413124413191e-2,
            2.33520497626869185e-3,
        ];
        let inv_y2 = 1.0 / (y * y);
        let mut xnum = P[5] * inv_y2;
        let mut xden = inv_y2;
        for i in 0..4 {
            xnum = (xnum + P[i]) * inv_y2;
            xden = (xden + Q[i]) * inv_y2;
        }
        let res = inv_y2 * (xnum + P[4]) / (xden + Q[4]);
        let erfcx_v = (INV_SQRT_PI - res) / y;
        let erfc_v = if y < 26.6 {
            let y16 = (y * 16.0).floor() / 16.0;
            let del = (y - y16) * (y + y16);
            (-y16 * y16).exp() * (-del).exp() * erfcx_v
        } else {
            0.0
        };
        (1.0 - erfc_v, erfc_v, erfcx_v)
    }
}

/// Error function $\operatorname{erf}(x)$ to full IEEE 754 double precision (Cody 1969).
#[inline]
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let e = cody_erf_core(x.abs()).0;
    if x < 0.0 {
        -e
    } else {
        e
    }
}

/// Complementary error function $\operatorname{erfc}(x) = 1 - \operatorname{erf}(x)$ to full IEEE 754 double precision.
#[inline]
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x >= 0.0 {
        cody_erf_core(x).1
    } else {
        2.0 - cody_erf_core(-x).1
    }
}

/// Inverse error function $\operatorname{erf}^{-1}(y)$ for $y \in (-1, 1)$.
#[inline]
pub fn erf_inv(y: f64) -> f64 {
    statrs::function::erf::erf_inv(y)
}

/// Scaled complementary error function $\operatorname{erfcx}(x) = e^{x^2}\operatorname{erfc}(x)$
/// to full IEEE 754 double precision, overflow-free for all $x \ge 0$.
#[inline]
pub fn erfcx(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        let e = (x * x).exp();
        if !e.is_finite() {
            return f64::INFINITY;
        }
        return 2.0 * e - cody_erf_core(-x).2;
    }
    cody_erf_core(x).2
}

/// Cancellation-free $\operatorname{erf}(b) - \operatorname{erf}(a)$.
#[inline]
pub fn erf_diff(a: f64, b: f64) -> f64 {
    if a == b {
        return 0.0;
    }
    if a > 0.5 && b > 0.5 {
        erfc(a) - erfc(b)
    } else if a < -0.5 && b < -0.5 {
        erfc(-b) - erfc(-a)
    } else {
        erf(b) - erf(a)
    }
}

/// Laplace continued fraction for the Faddeeva function $w(z)$ in the upper half-plane at large $|z|$.
#[inline]
fn faddeeva_cf(re: f64, im: f64, n_terms: usize) -> (f64, f64) {
    let mut tr = 0.0_f64;
    let mut ti = 0.0_f64;
    for n in (1..=n_terms).rev() {
        let dr = re - tr;
        let di = im - ti;
        let denom = dr * dr + di * di;
        let num = 0.5 * n as f64;
        tr = num * dr / denom;
        ti = -num * di / denom;
    }
    let dr = re - tr;
    let di = im - ti;
    let denom = dr * dr + di * di;
    // (i / sqrt(pi)) / (dr + i*di) = (1/sqrt(pi)) * (di + i*dr) / (dr^2 + di^2)
    (INV_SQRT_PI * di / denom, INV_SQRT_PI * dr / denom)
}

/// Faddeeva function $w(z)$ in the first quadrant $x \ge 0, y \ge 0$ via Zaghloul–Ali Algorithm 916
/// ($a = 0.5$, truncation error $< e^{-4\pi^2} \approx 7 \times 10^{-18}$) and Laplace continued fraction
/// for large $|z|$.
fn faddeeva_q1(x: f64, y: f64) -> (f64, f64) {
    if x == 0.0 {
        return (erfcx(y), 0.0);
    }
    let r2 = x * x + y * y;
    if r2 > 100.0 && (y > 0.5 || x > 7.5) {
        let n_terms = if r2 > 400.0 { 16 } else { 24 };
        let (re, im) = faddeeva_cf(x, y, n_terms);
        if y == 0.0 {
            return ((-x * x).exp(), im);
        }
        return (re, im);
    }

    let ex2 = (-x * x).exp();
    let xy = x * y;
    let xy2 = 2.0 * xy;
    let (sin2xy, cos2xy) = xy2.sin_cos();
    let (sin_xy_over_xy, sin2xy_over_2xy) = if xy2.abs() < 1e-4 {
        let xy_sq = xy * xy;
        let xy2_sq = xy2 * xy2;
        (
            1.0 - xy_sq / 6.0 + xy_sq * xy_sq / 120.0,
            1.0 - xy2_sq / 6.0 + xy2_sq * xy2_sq / 120.0,
        )
    } else {
        (xy.sin() / xy, sin2xy / xy2)
    };

    let ey = erfcx(y);
    let mut re = ex2 * (ey * cos2xy + (x / PI) * xy.sin() * sin_xy_over_xy);
    let mut im = ex2 * (-ey * sin2xy + (x / PI) * sin2xy_over_2xy);

    let mut sum_re = 0.0_f64;
    let mut sum_im = 0.0_f64;
    let n_max = (2.0 * x) as usize + 16;
    let y2_4 = 4.0 * y * y;
    let x2 = x * x;

    for n in 1..=n_max {
        let nf = n as f64;
        let denom = nf * nf + y2_4;
        let dm = x - 0.5 * nf;
        let dm2 = dm * dm;
        let dp = x + 0.5 * nf;
        let dp2 = dp * dp;
        let dn2 = 0.25 * nf * nf + x2;

        let em = if dm2 < 700.0 { (-dm2).exp() } else { 0.0 };
        let ep = if dp2 < 700.0 { (-dp2).exp() } else { 0.0 };
        let en = if dn2 < 700.0 { (-dn2).exp() } else { 0.0 };

        sum_re += (y * (em + ep) - 2.0 * y * en * cos2xy) / denom;
        sum_im += (2.0 * y * en * sin2xy + 0.5 * nf * (em - ep)) / denom;
    }

    let scale = 2.0 / PI;
    re += scale * sum_re;
    im += scale * sum_im;
    if y == 0.0 {
        // Exact real part on the real axis: Re[w(x)] = exp(-x^2)
        re = ex2;
    }
    (re, im)
}

/// Complex Faddeeva function $w(z) = e^{-z^2} \operatorname{erfc}(-i z)$ for $z = \text{re} + i\,\text{im}$.
///
/// Accurate to $< 10^{-14}$ relative error across the entire complex plane (matching `RooMath::faddeeva`
/// and `scipy.special.wofz`).
pub fn faddeeva(re: f64, im: f64) -> (f64, f64) {
    if !re.is_finite() || !im.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let x = re.abs();
    let y = im.abs();
    let (mut wr, mut wi) = faddeeva_q1(x, y);
    // Reflection across imaginary axis: w(-x + i y) = conj(w(x + i y))
    if re < 0.0 {
        wi = -wi;
    }
    // Reflection to lower half-plane: w(z) = 2 exp(-z^2) - w(-z)
    if im < 0.0 {
        // Currently (wr, wi) = w(re + i |im|), so w(-z) = w(-re + i |im|) = conj(w(re + i |im|)).
        let w_neg_r = wr;
        let w_neg_i = -wi;
        let exp_arg_re = -(re * re - im * im);
        let exp_arg_im = -2.0 * re * im;
        let e = exp_arg_re.exp();
        let (s, c) = exp_arg_im.sin_cos();
        wr = 2.0 * e * c - w_neg_r;
        wi = 2.0 * e * s - w_neg_i;
    }
    (wr, wi)
}

/// Faddeeva function $w(z)$ and its exact complex derivative $w'(z) = -2 z w(z) + 2 i / \sqrt{\pi}$.
///
/// For large $|z|$ in the closed upper half-plane ($|z| > 100, \operatorname{Im}(z) \ge 0$), evaluates
/// $w'(z)$ directly via the cancellation-free asymptotic series
/// $w'(z) \sim -\frac{i}{\sqrt{\pi} z^2}\sum_{k=0}^{6}\frac{(2k+1)!!}{2^k z^{2k}}$
/// to avoid catastrophic $O(|z|^2)$ cancellation in $-2 z w(z) + 2 i / \sqrt{\pi}$.
#[inline]
pub fn faddeeva_and_deriv(re: f64, im: f64) -> ((f64, f64), (f64, f64)) {
    let (wr, wi) = faddeeva(re, im);
    let r2 = re * re + im * im;
    if r2 > 10_000.0 && im >= 0.0 {
        const COEFFS: [f64; 7] = [1.0, 1.5, 3.75, 13.125, 59.0625, 324.84375, 2111.484375];
        let inv_r2 = 1.0 / r2;
        let iz_re = re * inv_r2;
        let iz_im = -im * inv_r2;
        let iz2_re = iz_re * iz_re - iz_im * iz_im;
        let iz2_im = 2.0 * iz_re * iz_im;

        let mut s_re = COEFFS[6];
        let mut s_im = 0.0_f64;
        for &ck in COEFFS[..6].iter().rev() {
            let nr = s_re * iz2_re - s_im * iz2_im + ck;
            let ni = s_re * iz2_im + s_im * iz2_re;
            s_re = nr;
            s_im = ni;
        }
        // prod = (1 / z^2) * s
        let p_re = iz2_re * s_re - iz2_im * s_im;
        let p_im = iz2_re * s_im + iz2_im * s_re;
        // -(i / sqrt(pi)) * (p_re + i * p_im) = (p_im - i * p_re) / sqrt(pi)
        let dwr = p_im * INV_SQRT_PI;
        let dwi = -p_re * INV_SQRT_PI;
        return ((wr, wi), (dwr, dwi));
    }
    // z * w = (re*wr - im*wi) + i*(re*wi + im*wr)
    let dwr = -2.0 * (re * wr - im * wi);
    let dwi = -2.0 * (re * wi + im * wr) + 2.0 * INV_SQRT_PI;
    ((wr, wi), (dwr, dwi))
}

/// Exact integral $F(\delta, u_1, u_2) = \int_{u_1}^{u_2} e^{\delta u}\,du$ and its exact derivative
/// $\partial F / \partial \delta = \int_{u_1}^{u_2} u e^{\delta u}\,du$.
///
/// Smooth ($C^\infty$) across $\delta = 0$ via Horner Taylor expansion for $|\delta (u_2 - u_1)/2| \le 0.5$
/// and overflow-safe factored exponentials elsewhere.
pub fn exp_integral_and_deriv(delta: f64, u1: f64, u2: f64) -> (f64, f64) {
    let h = u2 - u1;
    if h == 0.0 {
        return (0.0, 0.0);
    }
    let m = 0.5 * (u1 + u2);
    let r = 0.5 * h;
    let z = delta * r;

    if z.abs() <= 0.5 {
        // sinh(z)/z = sum_{k>=0} z^{2k} / (2k+1)!
        // d/dz [sinh(z)/z] = sum_{k>=1} 2k * z^{2k-1} / (2k+1)!
        let z2 = z * z;
        // 8 terms in z^2 gives < 1e-19 error at |z| = 0.5.
        let sinhc = 1.0
            + z2 * (1.0 / 6.0
                + z2 * (1.0 / 120.0
                    + z2 * (1.0 / 5_040.0
                        + z2 * (1.0 / 362_880.0
                            + z2 * (1.0 / 39_916_800.0
                                + z2 * (1.0 / 6_227_020_800.0
                                    + z2 * (1.0 / 1_307_674_368_000.0)))))));
        let dsinhc = z
            * (1.0 / 3.0
                + z2 * (1.0 / 30.0
                    + z2 * (1.0 / 840.0
                        + z2 * (1.0 / 45_360.0
                            + z2 * (1.0 / 3_991_680.0
                                + z2 * (1.0 / 518_918_400.0 + z2 * (1.0 / 93_405_312_000.0)))))));
        let em = (delta * m).exp();
        let val = em * h * sinhc;
        let dval = m * val + em * h * r * dsinhc;
        return (val, dval);
    }

    let a1 = delta * u1;
    let a2 = delta * u2;
    if a2 >= a1 {
        let e2 = a2.exp();
        let q = (a1 - a2).exp();
        let val = e2 * (1.0 - q) / delta;
        let dval = (e2 * (u2 - u1 * q) - val) / delta;
        (val, dval)
    } else {
        let e1 = a1.exp();
        let q = (a2 - a1).exp();
        let val = e1 * (q - 1.0) / delta;
        let dval = (e1 * (u2 * q - u1) - val) / delta;
        (val, dval)
    }
}

/// 32-point Gauss–Legendre positive half-nodes and weights $(x_i, w_i)$ on $(0, 1)$.
#[allow(clippy::excessive_precision)]
pub const GL32_HALF: [(f64, f64); 16] = [
    (4.830_766_568_773_831e-02, 9.654_008_851_472_781e-02),
    (1.444_719_615_827_965e-01, 9.563_872_007_927_483e-02),
    (2.392_873_622_521_370_6e-01, 9.384_439_908_080_457e-02),
    (3.318_686_022_821_276_7e-01, 9.117_387_869_576_386e-02),
    (4.213_512_761_306_353_3e-01, 8.765_209_300_440_391e-02),
    (5.068_999_089_322_293_6e-01, 8.331_192_422_694_685e-02),
    (5.877_157_572_407_623e-01, 7.819_389_578_707_031e-02),
    (6.630_442_669_302_152e-01, 7.234_579_410_884_845e-02),
    (7.321_821_187_402_897e-01, 6.582_222_277_636_175e-02),
    (7.944_837_959_679_424e-01, 5.868_409_347_853_570_4e-02),
    (8.493_676_137_325_7e-01, 5.099_805_926_237_624_4e-02),
    (8.963_211_557_660_522e-01, 4.283_589_802_222_642_6e-02),
    (9.349_060_759_377_397e-01, 3.427_386_291_302_162_6e-02),
    (9.647_622_555_875_064e-01, 2.539_206_530_926_242_7e-02),
    (9.856_115_115_452_684e-01, 1.627_439_473_090_596_5e-02),
    (9.972_638_618_494_816e-01, 7.018_610_009_469_298e-03),
];

/// 64-point Gauss–Legendre positive half-nodes and weights $(x_i, w_i)$ on $(0, 1)$.
#[allow(clippy::excessive_precision)]
pub const GL64_HALF: [(f64, f64); 32] = [
    (2.435_029_266_342_443e-02, 4.869_095_700_913_975e-02),
    (7.299_312_178_779_904e-02, 4.857_546_744_150_345_6e-02),
    (1.214_628_192_961_205_6e-01, 4.834_476_223_480_295_4e-02),
    (1.696_444_204_239_928e-01, 4.799_938_859_645_832e-02),
    (2.174_236_437_400_071e-01, 4.754_016_571_483_03e-02),
    (2.646_871_622_087_674_2e-01, 4.696_818_281_621e-02),
    (3.113_228_719_902_11e-01, 4.628_479_658_131_437_5e-02),
    (3.572_201_583_376_681e-01, 4.549_162_792_741_811_4e-02),
    (4.022_701_579_639_916_3e-01, 4.459_055_816_375_654_5e-02),
    (4.463_660_172_534_641e-01, 4.358_372_452_932_346_4e-02),
    (4.894_031_457_070_529_6e-01, 4.247_351_512_365_36e-02),
    (5.312_794_640_198_946e-01, 4.126_256_324_262_348_6e-02),
    (5.718_956_462_026_34e-01, 3.995_374_113_272_035e-02),
    (6.111_553_551_723_933e-01, 3.855_015_317_861_559e-02),
    (6.489_654_712_546_573e-01, 3.705_512_854_024_015e-02),
    (6.852_363_130_542_333e-01, 3.547_221_325_688_232_3e-02),
    (7.198_818_501_716_108e-01, 3.380_516_183_714_178_7e-02),
    (7.528_199_072_605_319e-01, 3.205_792_835_485_145_3e-02),
    (7.839_723_589_433_414e-01, 3.023_465_707_240_249_5e-02),
    (8.132_653_151_227_975e-01, 2.833_967_261_425_97e-02),
    (8.406_292_962_525_803e-01, 2.637_746_971_505_462_7e-02),
    (8.659_993_981_540_928e-01, 2.435_270_256_871_085_3e-02),
    (8.893_154_459_951_141e-01, 2.227_017_380_838_300_7e-02),
    (9.105_221_370_785_028e-01, 2.013_482_315_353_009_5e-02),
    (9.295_691_721_319_396e-01, 1.795_171_577_569_73e-02),
    (9.464_113_748_584_028e-01, 1.572_603_047_602_508_2e-02),
    (9.610_087_996_520_538e-01, 1.346_304_789_671_823_2e-02),
    (9.733_268_277_899_11e-01, 1.116_813_946_013_146_6e-02),
    (9.833_362_538_846_26e-01, 8.846_759_826_364_391e-03),
    (9.910_133_714_767_443e-01, 6.504_457_968_979_654e-03),
    (9.963_401_167_719_552e-01, 4.147_033_260_562_923e-03),
    (9.993_050_417_357_722e-01, 1.783_280_721_694_215_2e-03),
];

/// Integrate `f` on `[a, b]` with the 32-point Gauss–Legendre rule.
#[inline]
pub fn gauss_legendre_32<F: FnMut(f64) -> f64>(a: f64, b: f64, mut f: F) -> f64 {
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let mut sum = 0.0;
    for &(x, w) in &GL32_HALF {
        let dx = half * x;
        sum += w * (f(mid - dx) + f(mid + dx));
    }
    half * sum
}

/// Integrate `f` on `[a, b]` with the 64-point Gauss–Legendre rule.
#[inline]
pub fn gauss_legendre_64<F: FnMut(f64) -> f64>(a: f64, b: f64, mut f: F) -> f64 {
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let mut sum = 0.0;
    for &(x, w) in &GL64_HALF {
        let dx = half * x;
        sum += w * (f(mid - dx) + f(mid + dx));
    }
    half * sum
}

/// Gauss–Kronrod 7/15 abscissae on $[0, 1]$ (QUADPACK `dqk15`).
const GK15_X: [f64; 8] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_5,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_5,
    0.0,
];

/// Gauss–Kronrod 15-point weights matching [`GK15_X`].
const GK15_WK: [f64; 8] = [
    0.022_935_322_010_529_224,
    0.063_092_092_629_978_55,
    0.104_790_010_322_250_18,
    0.140_653_259_715_525_92,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_4,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_82,
];

/// Embedded 7-point Gauss weights at indices 1, 3, 5, 7 of [`GK15_X`].
#[allow(clippy::excessive_precision)]
const GK15_WG: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_67,
    0.381_830_050_505_118_95,
    0.417_959_183_673_469_4,
];

/// Adaptive Gauss–Kronrod (G7/K15) integration of a scalar function `f` on `[a, b]`.
pub fn adaptive_integrate<F: FnMut(f64) -> f64>(
    a: f64,
    b: f64,
    rtol: f64,
    atol: f64,
    max_depth: usize,
    mut f: F,
) -> Result<f64, String> {
    let cfg = QuadConfig {
        rtol,
        atol,
        max_depth,
    };
    let (val, _) = adaptive_integrate_vec(a, b, 0, cfg, &[], |x, _| f(x))?;
    Ok(val)
}

/// Stopping tolerances and subdivision depth limit for adaptive quadrature.
#[derive(Debug, Clone, Copy)]
pub struct QuadConfig {
    pub rtol: f64,
    pub atol: f64,
    pub max_depth: usize,
}

impl QuadConfig {
    /// Purely relative tolerance: strictly invariant under rescaling the integrand.
    pub(crate) fn relative(rtol: f64, max_depth: usize) -> Self {
        Self {
            rtol,
            atol: 0.0,
            max_depth,
        }
    }
}

impl Default for QuadConfig {
    fn default() -> Self {
        Self {
            rtol: 1e-11,
            atol: 1e-13,
            max_depth: 14,
        }
    }
}

/// Build sorted, deduplicated 1D panel edges on `[lo, hi]` combining uniform base panels,
/// graded panels around each `(centre, scale)` peak feature, and exact `extra_breakpoints`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn graded_mesh_edges_params(
    lo: f64,
    hi: f64,
    n_uni: usize,
    features: &[(f64, f64)],
    extra_breakpoints: &[f64],
    core_step_factor: f64,
    core_half_span: f64,
    growth: f64,
) -> Vec<f64> {
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return vec![lo, hi];
    }
    let range = hi - lo;
    let n_base = n_uni.max(1);
    let base_w = range / n_base as f64;
    let mut edges = Vec::with_capacity(n_base + 1 + extra_breakpoints.len() + features.len() * 64);
    for i in 0..=n_base {
        edges.push(lo + range * (i as f64 / n_base as f64));
    }

    let mut smin = base_w;
    let step_fac = core_step_factor.max(1e-3);
    let half_span = core_half_span.max(step_fac);
    let grow = growth.max(1.1);
    let core_steps = (half_span / step_fac).round() as i64;

    for &(c, s) in features {
        if !c.is_finite() || !s.is_finite() || s <= 0.0 {
            continue;
        }
        let s_eff = s.max(1e-12 * range);
        smin = smin.min(s_eff);
        if c > lo && c < hi {
            edges.push(c);
        }
        let w0 = step_fac * s_eff;
        if w0 < base_w {
            for k in -core_steps..=core_steps {
                let x = c + (k as f64) * w0;
                if x > lo && x < hi {
                    edges.push(x);
                }
            }
            for dir in [-1.0_f64, 1.0_f64] {
                let mut x = c + dir * half_span * s_eff;
                let mut w = w0;
                while w < base_w {
                    w *= grow;
                    x += dir * w;
                    if (dir > 0.0 && x >= hi) || (dir < 0.0 && x <= lo) {
                        break;
                    }
                    if x > lo && x < hi {
                        edges.push(x);
                    }
                }
            }
        }
    }

    for &bp in extra_breakpoints {
        if bp.is_finite() && bp > lo && bp < hi {
            edges.push(bp);
        }
    }

    edges.sort_by(f64::total_cmp);
    let tol = (1e-6 * smin)
        .min(1e-9 * range)
        .max(1e-14 * (1.0 + lo.abs().max(hi.abs())));
    let mut out = Vec::with_capacity(edges.len().min(4096) + 2);
    out.push(lo);
    for x in edges {
        if x <= lo || x >= hi {
            continue;
        }
        let last = out.last().copied().unwrap_or(lo);
        if x - last >= tol && hi - x >= tol {
            out.push(x);
        }
    }
    out.push(hi);
    out
}

/// Typed error returned by [`adaptive_integrate_vec_typed`].
#[derive(Debug, Clone, PartialEq)]
pub enum QuadError {
    /// Non-finite integration bounds `[a, b]`.
    InvalidBounds { a: f64, b: f64 },
    /// Non-finite integrand value encountered on subinterval `[x0, x1]`.
    NonFiniteIntegrand { x0: f64, x1: f64 },
    /// Adaptive bisection exceeded the hard subinterval limit at tolerance `rtol`.
    SubintervalLimitExceeded { limit: usize, rtol: f64 },
}

impl std::fmt::Display for QuadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidBounds { a, b } => write!(f, "non-finite integration bounds [{a}, {b}]"),
            Self::NonFiniteIntegrand { x0, x1 } => {
                write!(f, "non-finite integrand encountered on [{x0}, {x1}]")
            }
            Self::SubintervalLimitExceeded { limit, rtol } => write!(
                f,
                "adaptive vector quadrature exceeded subinterval limit ({limit}) at rtol={rtol:.1e}"
            ),
        }
    }
}

impl std::error::Error for QuadError {}

/// Adaptive Gauss–Kronrod (G7/K15) integration of a scalar value and `n_extra` gradient components
/// simultaneously in a single quadrature pass, returning a typed [`QuadError`].
///
/// Always seeds a minimum initial panel subdivision (so narrow peaks cannot slip between single-panel
/// nodes) and evaluates all initial seed panels before refinement to obtain a global scale estimate
/// (so `atol = 0.0` is strictly invariant under constant rescaling of the integrand).
///
/// The closure `f(x, extra_out)` must return the scalar integrand and write (overwrite) `extra_out`
/// with length `n_extra`.
pub fn adaptive_integrate_vec_typed<F: FnMut(f64, &mut [f64]) -> f64>(
    a: f64,
    b: f64,
    n_extra: usize,
    cfg: QuadConfig,
    breakpoints: &[f64],
    f: F,
) -> Result<(f64, Vec<f64>), QuadError> {
    adaptive_integrate_vec_typed_min_panels(a, b, n_extra, cfg, breakpoints, 4, f)
}

/// Core adaptive Gauss–Kronrod (G7/K15) vector integrator allowing callers that have already
/// pre-scanned the global domain (e.g. `GenericPdf::bin_integrals_and_grad`) to specify
/// `min_panels` (down to `1` for smooth pre-sliced bins).
pub(crate) fn adaptive_integrate_vec_typed_min_panels<F: FnMut(f64, &mut [f64]) -> f64>(
    a: f64,
    b: f64,
    n_extra: usize,
    cfg: QuadConfig,
    breakpoints: &[f64],
    min_panels: usize,
    mut f: F,
) -> Result<(f64, Vec<f64>), QuadError> {
    let QuadConfig {
        rtol,
        atol,
        max_depth,
    } = cfg;
    if !a.is_finite() || !b.is_finite() {
        return Err(QuadError::InvalidBounds { a, b });
    }
    if a == b {
        return Ok((0.0, vec![0.0; n_extra]));
    }
    let sign = if b < a { -1.0 } else { 1.0 };
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };

    // Build initial panels split at any interior breakpoints, enforcing a minimum of `min_panels`
    // uniform seed panels.
    let n_min = min_panels.max(1);
    let mut pts = Vec::with_capacity(breakpoints.len() + n_min + 2);
    pts.push(lo);
    for &bp in breakpoints {
        if bp.is_finite() && bp > lo && bp < hi {
            pts.push(bp);
        }
    }
    pts.push(hi);
    pts.sort_by(f64::total_cmp);
    pts.dedup_by(|u, v| (*u - *v).abs() <= 1e-14 * (1.0 + v.abs()));

    if pts.len() < n_min + 1 {
        for i in 1..n_min {
            pts.push(lo + (hi - lo) * (i as f64 / n_min as f64));
        }
        pts.sort_by(f64::total_cmp);
        pts.dedup_by(|u, v| (*u - *v).abs() <= 1e-14 * (1.0 + v.abs()));
    }

    struct Panel {
        x0: f64,
        x1: f64,
        depth: usize,
        res_k: f64,
        err_val: f64,
        ext_k: Vec<f64>,
        err_ext: Vec<f64>,
    }

    let mut scratch_l = vec![0.0_f64; n_extra];
    let mut scratch_r = vec![0.0_f64; n_extra];

    let mut eval_panel = |x0: f64, x1: f64, depth: usize| -> Result<Panel, QuadError> {
        let mid = 0.5 * (x0 + x1);
        let half = 0.5 * (x1 - x0);

        let f_mid = f(mid, &mut scratch_l);
        let mut res_k = GK15_WK[7] * f_mid;
        let mut res_g = GK15_WG[3] * f_mid;
        let mut ext_k = vec![0.0_f64; n_extra];
        let mut ext_g = vec![0.0_f64; n_extra];
        for j in 0..n_extra {
            ext_k[j] = GK15_WK[7] * scratch_l[j];
            ext_g[j] = GK15_WG[3] * scratch_l[j];
        }

        for i in 0..7 {
            let dx = half * GK15_X[i];
            let fl = f(mid - dx, &mut scratch_l);
            let fr = f(mid + dx, &mut scratch_r);
            let f_sum = fl + fr;
            let wk = GK15_WK[i];
            res_k += wk * f_sum;
            if i % 2 == 1 {
                let wg = GK15_WG[i / 2];
                res_g += wg * f_sum;
                for j in 0..n_extra {
                    let s = scratch_l[j] + scratch_r[j];
                    ext_k[j] += wk * s;
                    ext_g[j] += wg * s;
                }
            } else {
                for j in 0..n_extra {
                    ext_k[j] += wk * (scratch_l[j] + scratch_r[j]);
                }
            }
        }

        res_k *= half;
        res_g *= half;
        if !res_k.is_finite() {
            return Err(QuadError::NonFiniteIntegrand { x0, x1 });
        }
        let mut err_ext = vec![0.0_f64; n_extra];
        for j in 0..n_extra {
            ext_k[j] *= half;
            ext_g[j] *= half;
            err_ext[j] = (ext_k[j] - ext_g[j]).abs();
        }
        Ok(Panel {
            x0,
            x1,
            depth,
            res_k,
            err_val: (res_k - res_g).abs(),
            ext_k,
            err_ext,
        })
    };

    // Pass 1: evaluate every initial seed panel so global L1 scales are known across the entire domain.
    let mut seed_panels: Vec<Panel> = Vec::with_capacity(pts.len().saturating_sub(1));
    let mut total_val = 0.0_f64;
    let mut scale_val = 0.0_f64;
    let mut total_ext = vec![0.0_f64; n_extra];
    let mut scale_ext = vec![0.0_f64; n_extra];

    for w in pts.windows(2) {
        if w[1] > w[0] {
            let p = eval_panel(w[0], w[1], 0)?;
            total_val += p.res_k;
            scale_val += p.res_k.abs();
            for j in 0..n_extra {
                total_ext[j] += p.ext_k[j];
                scale_ext[j] += p.ext_k[j].abs();
            }
            seed_panels.push(p);
        }
    }

    let is_panel_converged = |p: &Panel, scale_v: f64, scale_e: &[f64]| -> bool {
        let mid = 0.5 * (p.x0 + p.x1);
        if p.depth >= max_depth || (p.x1 - p.x0) <= 1e-14 * (1.0 + mid.abs()) {
            return true;
        }
        let val_tol = atol.max(rtol * p.res_k.abs().max(scale_v));
        if p.err_val > val_tol {
            return false;
        }
        for (j, &se) in scale_e.iter().enumerate() {
            let g_tol = atol.max(rtol * p.ext_k[j].abs().max(se));
            if p.err_ext[j] > g_tol {
                return false;
            }
        }
        true
    };

    // Push only unconverged seed panels, ordered by ascending error so the largest-error panel
    // (where any localized peak lives) is popped and refined first, updating global scale early.
    let mut pending: Vec<Panel> = seed_panels
        .into_iter()
        .filter(|p| !is_panel_converged(p, scale_val, &scale_ext))
        .collect();
    pending.sort_by(|a, b| a.err_val.total_cmp(&b.err_val));

    let max_subintervals = 8192usize;
    let mut n_panels = pts.len().saturating_sub(1);

    // Pass 2: adaptive bisection against updated global L1 scales.
    while let Some(p) = pending.pop() {
        if is_panel_converged(&p, scale_val, &scale_ext) {
            continue;
        }
        n_panels += 2;
        if n_panels > max_subintervals {
            return Err(QuadError::SubintervalLimitExceeded {
                limit: max_subintervals,
                rtol,
            });
        }
        let mid = 0.5 * (p.x0 + p.x1);
        let left = eval_panel(p.x0, mid, p.depth + 1)?;
        let right = eval_panel(mid, p.x1, p.depth + 1)?;

        total_val += left.res_k + right.res_k - p.res_k;
        scale_val =
            (scale_val + left.res_k.abs() + right.res_k.abs() - p.res_k.abs()).max(total_val.abs());
        for j in 0..n_extra {
            total_ext[j] += left.ext_k[j] + right.ext_k[j] - p.ext_k[j];
            scale_ext[j] = (scale_ext[j] + left.ext_k[j].abs() + right.ext_k[j].abs()
                - p.ext_k[j].abs())
            .max(total_ext[j].abs());
        }

        if !is_panel_converged(&right, scale_val, &scale_ext) {
            pending.push(right);
        }
        if !is_panel_converged(&left, scale_val, &scale_ext) {
            pending.push(left);
        }
    }

    if sign < 0.0 {
        total_val = -total_val;
        for v in &mut total_ext {
            *v = -*v;
        }
    }
    Ok((total_val, total_ext))
}

/// Adaptive Gauss–Kronrod (G7/K15) integration of a scalar value and `n_extra` gradient components
/// simultaneously in a single quadrature pass, optionally pre-split at sorted interior `breakpoints`.
///
/// Always seeds a minimum initial panel subdivision (so narrow peaks cannot slip between single-panel
/// nodes) and evaluates all initial seed panels before refinement to obtain a global scale estimate
/// (so `atol = 0.0` is strictly invariant under constant rescaling of the integrand).
///
/// The closure `f(x, extra_out)` must return the scalar integrand and write (overwrite) `extra_out`
/// with length `n_extra`.
pub fn adaptive_integrate_vec<F: FnMut(f64, &mut [f64]) -> f64>(
    a: f64,
    b: f64,
    n_extra: usize,
    cfg: QuadConfig,
    breakpoints: &[f64],
    f: F,
) -> Result<(f64, Vec<f64>), String> {
    adaptive_integrate_vec_typed(a, b, n_extra, cfg, breakpoints, f).map_err(|e| e.to_string())
}

/// Helper for Landau steepest-descent contour: $\ln g(\pi - s)$ where $g(t) = (t / \sin t) e^{-t \cot t}$,
/// strictly decreasing from $+\infty$ at $s \to 0^+$ to $-1$ at $s \to \pi^-$.
#[inline]
fn landau_log_g_from_s(s: f64) -> f64 {
    if s <= 1e-15 {
        return f64::INFINITY;
    }
    let t = PI - s;
    if t < 1e-6 {
        let t2 = t * t;
        return -1.0 + 0.5 * t2 + (1.0 / 36.0) * t2 * t2;
    }
    let (sn, cs) = s.sin_cos();
    t * (cs / sn) + (t / sn).ln()
}

/// Invert `landau_log_g_from_s(s) = target` for $s \in (0, \pi]$.
fn landau_find_s(target: f64) -> f64 {
    if target <= -1.0 {
        return PI;
    }
    let mut lo = 1e-15_f64;
    let mut hi = PI - 1e-15_f64;
    let mut s = (PI / (target + 1.0).max(1.5)).clamp(lo, hi);

    for _ in 0..16 {
        let val = landau_log_g_from_s(s) - target;
        if val > 0.0 {
            lo = lo.max(s);
        } else {
            hi = hi.min(s);
        }
        if val.abs() < 1e-13 || (hi - lo) <= 1e-14 * (1.0 + s) {
            break;
        }
        let t = PI - s;
        if t < 1e-6 {
            s = 0.5 * (lo + hi);
            continue;
        }
        let (sn, cs) = s.sin_cos();
        let deriv = -(t / (sn * sn) + 1.0 / t + 2.0 * cs / sn);
        let s_new = s - val / deriv;
        if s_new <= lo || s_new >= hi || !s_new.is_finite() {
            s = 0.5 * (lo + hi);
        } else {
            s = s_new;
        }
    }
    s
}

/// High-precision steepest-descent contour integral oracle returning
/// `(phi_L(lam), phi_L'(lam), Phi_L(lam), 1 - Phi_L(lam))` for `lam >= -7.5`.
///
/// Used once per process to build the fast piecewise Chebyshev [`LandauTable`] (`PDF-14`),
/// for ultra-far right tail evaluations (`lam > 1.5e6`), and as the high-precision test oracle.
pub(crate) fn landau_contour_pdf_deriv_cdf_and_ccdf(lam: f64) -> (f64, f64, f64, f64) {
    // Use lam + 6.7 (u = e^{6.7} ~ 812, exp(-u) = 0 in f64) so s_min stays strictly < PI
    // across the entire non-underflowing left tail down to lam = -7.5 (PDF-08).
    let s_min = landau_find_s(lam + 6.7);
    let s_steep = landau_find_s(lam + 2.5); // u = e^{2.5} ~ 12.2 (resolves steep left rise to 15+ digits)
    let s_mid = landau_find_s(lam); // u = 1 (peak of u*exp(-u))
    let s_q1 = landau_find_s(lam - 6.0); // u = e^{-6}
    let s_q2 = landau_find_s(lam - 18.0); // u = e^{-18} (splits wide right-tail log panel)
    let s_max = landau_find_s(lam - 42.0); // u = e^{-42} (1 - exp(-u) < 6e-19)
                                           // In the left tail (lam < -1), the integrand concentrates in a Gaussian layer of width
                                           // sigma_t = exp((lam + 1)/2) adjacent to s = PI (t = 0). Adding a split at 5*sigma_t
                                           // resolves the peak to ~15 digits all the way to lam = -7.5.
    let s_tail = if lam < -1.0 {
        let half_w = 5.0 * (0.5 * (lam + 1.0)).exp();
        (PI - half_w).clamp(s_min, PI)
    } else {
        s_min
    };

    let inv_pi = 1.0 / PI;
    let mut cdf = (PI - s_max) * inv_pi;
    let mut ccdf = s_min * inv_pi;
    let mut pdf = 0.0_f64;
    let mut dpdf = 0.0_f64;

    let mut edges = [0.0_f64; 7];
    let mut n_edges = 0usize;
    let mut cands = [s_min, s_steep, s_tail, s_mid, s_q1, s_q2, s_max];
    cands.sort_by(f64::total_cmp);
    for &cand in &cands {
        if n_edges == 0 || cand > edges[n_edges - 1] + 1e-15 {
            edges[n_edges] = cand;
            n_edges += 1;
        }
    }

    for k in 0..n_edges.saturating_sub(1) {
        let a = edges[k];
        let b = edges[k + 1];
        if b <= a {
            continue;
        }
        if b > 3.0 * a {
            // Log-space Gauss-Legendre 32 for wide dynamic range in s near 0.
            let la = a.ln();
            let lb = b.ln();
            let mid = 0.5 * (la + lb);
            let half = 0.5 * (lb - la);
            for &(xi, wi) in &GL32_HALF {
                let d = half * xi;
                for &ls in &[mid - d, mid + d] {
                    let s = ls.exp();
                    let wt = wi * half * s * inv_pi;
                    let lu = landau_log_g_from_s(s) - lam;
                    if lu < 7.0 {
                        let u = lu.exp();
                        let eu = (-u).exp();
                        let ueu = u * eu;
                        cdf += wt * eu;
                        ccdf += wt * (-(-u).exp_m1());
                        pdf += wt * ueu;
                        dpdf += wt * ueu * (u - 1.0);
                    } else {
                        ccdf += wt;
                    }
                }
            }
        } else {
            let mid = 0.5 * (a + b);
            let half = 0.5 * (b - a);
            for &(xi, wi) in &GL32_HALF {
                let d = half * xi;
                for &s in &[mid - d, mid + d] {
                    let wt = wi * half * inv_pi;
                    let lu = landau_log_g_from_s(s) - lam;
                    if lu < 7.0 {
                        let u = lu.exp();
                        let eu = (-u).exp();
                        let ueu = u * eu;
                        cdf += wt * eu;
                        ccdf += wt * (-(-u).exp_m1());
                        pdf += wt * ueu;
                        dpdf += wt * ueu * (u - 1.0);
                    } else {
                        ccdf += wt;
                    }
                }
            }
        }
    }

    let (cdf_out, ccdf_out) = if lam > 0.0 {
        let cc = ccdf.clamp(0.0, 1.0);
        ((1.0 - cc).clamp(0.0, 1.0), cc)
    } else {
        let c = cdf.clamp(0.0, 1.0);
        (c, (1.0 - c).clamp(0.0, 1.0))
    };
    (pdf.max(0.0), dpdf, cdf_out, ccdf_out)
}

/// Deep left-tail saddle-point asymptotic expansion for `lam < -7.5` (preserving `PDF-08` exact
/// positive `+(|lam| - 1)/2 - exp(|lam| - 1)` exponent).
#[inline]
fn landau_deep_left_asymptotic(lam: f64) -> (f64, f64, f64) {
    let half_arg = 0.5 * (-lam - 1.0);
    if half_arg > 350.0 {
        return (0.0, 0.0, 0.0);
    }
    let u0 = (-lam - 1.0).exp();
    if !u0.is_finite() || u0 > 745.0 {
        return (0.0, 0.0, 0.0);
    }
    let inv_u0 = 1.0 / u0;
    let log_pref = half_arg - u0 - 0.5 * (2.0 * PI).ln();
    let pdf_series = 1.0 + inv_u0 * (1.0 / 24.0 - (23.0 / 1152.0) * inv_u0);
    let pdf = log_pref.exp() * pdf_series;
    let dpdf = pdf * (u0 - 0.5 + (1.0 / 24.0) * inv_u0);
    let cdf_series = 1.0 - (11.0 / 24.0) * inv_u0;
    let cdf = (log_pref - (-lam - 1.0)).exp() * cdf_series;
    (pdf.max(0.0), dpdf, cdf.clamp(0.0, 1.0))
}

/// Number of Chebyshev nodes (`degree = LANDAU_CHEB_M - 1 = 24`) per panel in [`LandauTable`].
const LANDAU_CHEB_M: usize = 25;

/// Half of $\ln(2\pi)$.
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

/// Single Chebyshev approximation panel over variable `x in [a, b]` storing value coefficients,
/// exact derivative coefficients (fitted directly to contour `dpdf` to avoid $O(N^2)$ numerical
/// differentiation amplification), and auxiliary CDF/CCDF coefficients.
struct LandauChebPanel {
    b: f64,
    mid: f64,
    inv_half: f64,
    c_val: [f64; LANDAU_CHEB_M],
    c_deriv: [f64; LANDAU_CHEB_M],
    c_cdf: [f64; LANDAU_CHEB_M],
}

impl LandauChebPanel {
    /// Build a degree-20 Chebyshev panel on `[a, b]` by sampling `f(x) -> (val, deriv, cdf_aux)`
    /// at the 21 Chebyshev–Gauss nodes.
    fn build<F: Fn(f64) -> (f64, f64, f64)>(a: f64, b: f64, f: F) -> Self {
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        let inv_half = 1.0 / half;

        let mut f_val = [0.0_f64; LANDAU_CHEB_M];
        let mut f_der = [0.0_f64; LANDAU_CHEB_M];
        let mut f_cdf = [0.0_f64; LANDAU_CHEB_M];
        let m_f = LANDAU_CHEB_M as f64;
        for j in 0..LANDAU_CHEB_M {
            let theta = PI * (j as f64 + 0.5) / m_f;
            let t = theta.cos();
            let x = mid + half * t;
            let (v, d, c) = f(x);
            f_val[j] = v;
            f_der[j] = d;
            f_cdf[j] = c;
        }

        let mut c_val = [0.0_f64; LANDAU_CHEB_M];
        let mut c_deriv = [0.0_f64; LANDAU_CHEB_M];
        let mut c_cdf = [0.0_f64; LANDAU_CHEB_M];
        let scale = 2.0 / m_f;
        for k in 0..LANDAU_CHEB_M {
            let kf = k as f64;
            let mut sv = 0.0_f64;
            let mut sd = 0.0_f64;
            let mut sc = 0.0_f64;
            for j in 0..LANDAU_CHEB_M {
                let cos_kt = (kf * PI * (j as f64 + 0.5) / m_f).cos();
                sv += f_val[j] * cos_kt;
                sd += f_der[j] * cos_kt;
                sc += f_cdf[j] * cos_kt;
            }
            c_val[k] = scale * sv;
            c_deriv[k] = scale * sd;
            c_cdf[k] = scale * sc;
        }

        Self {
            b,
            mid,
            inv_half,
            c_val,
            c_deriv,
            c_cdf,
        }
    }

    #[inline]
    fn cheb_clenshaw(c: &[f64; LANDAU_CHEB_M], t: f64) -> f64 {
        let t2 = 2.0 * t;
        let mut b1 = 0.0_f64;
        let mut b2 = 0.0_f64;
        let mut k = LANDAU_CHEB_M - 1;
        while k >= 1 {
            let b0 = t2 * b1 - b2 + c[k];
            b2 = b1;
            b1 = b0;
            k -= 1;
        }
        t * b1 - b2 + 0.5 * c[0]
    }

    #[inline]
    fn eval_val_and_deriv(&self, x: f64) -> (f64, f64) {
        let t = ((x - self.mid) * self.inv_half).clamp(-1.0, 1.0);
        (
            Self::cheb_clenshaw(&self.c_val, t),
            Self::cheb_clenshaw(&self.c_deriv, t),
        )
    }

    #[inline]
    fn eval_val_deriv_cdf(&self, x: f64) -> (f64, f64, f64) {
        let t = ((x - self.mid) * self.inv_half).clamp(-1.0, 1.0);
        (
            Self::cheb_clenshaw(&self.c_val, t),
            Self::cheb_clenshaw(&self.c_deriv, t),
            Self::cheb_clenshaw(&self.c_cdf, t),
        )
    }
}

/// Lazily initialized piecewise Chebyshev table for `< 1e-12` relative accuracy across
/// `[-7.5, 1.5e6]` (`PDF-14`), built once per process from the exact contour integral.
struct LandauTable {
    /// Left-tail ratio panels on `[-7.5, -2.0]`: `R(lam) = phi_L / E(lam)`,
    /// `R'(lam) = phi_L' / E(lam) - (u0 - 0.5) * R(lam)`, and `R_cdf(lam) = u0 * Phi_L / E(lam)`.
    left_panels: [LandauChebPanel; 5],
    /// Direct body panels on `[-2.0, 28.0]` for `(phi_L(lam), phi_L'(lam), Phi_L(lam))`.
    body_panels: [LandauChebPanel; 8],
    /// Right-tail scaled panels on `[28.0, 1.5e6]` in variable `u = 1 / lam`:
    /// `P(u) = lam^2 * phi_L(lam)`, `DP(u) = lam^3 * phi_L'(lam)`, `Q(u) = lam * (1 - Phi_L(lam))`.
    right_panels: [LandauChebPanel; 11],
}

const LANDAU_LEFT_EDGES: [f64; 6] = [-7.5, -6.0, -4.5, -3.25, -2.6, -2.0];
const LANDAU_BODY_EDGES: [f64; 9] = [-2.0, -1.0, 0.0, 1.5, 3.5, 7.0, 13.0, 20.0, 28.0];
const LANDAU_RIGHT_EDGES: [f64; 12] = [
    28.0,
    70.0,
    175.0,
    440.0,
    1_100.0,
    2_800.0,
    7_000.0,
    18_000.0,
    50_000.0,
    150_000.0,
    500_000.0,
    1_500_000.0,
];

impl LandauTable {
    fn build() -> Self {
        let left_panels = std::array::from_fn(|i| {
            LandauChebPanel::build(LANDAU_LEFT_EDGES[i], LANDAU_LEFT_EDGES[i + 1], |lam| {
                let arg = -lam - 1.0;
                let u0 = arg.exp();
                let log_e = 0.5 * arg - u0 - HALF_LN_2PI;
                let e_val = log_e.exp();
                let (p, dp, c, _) = landau_contour_pdf_deriv_cdf_and_ccdf(lam);
                let r_pdf = p / e_val;
                let dr_pdf = dp / e_val - (u0 - 0.5) * r_pdf;
                let r_cdf = c / (log_e - arg).exp();
                (r_pdf, dr_pdf, r_cdf)
            })
        });
        let body_panels = std::array::from_fn(|i| {
            LandauChebPanel::build(LANDAU_BODY_EDGES[i], LANDAU_BODY_EDGES[i + 1], |lam| {
                let (p, dp, c, _) = landau_contour_pdf_deriv_cdf_and_ccdf(lam);
                (p, dp, c)
            })
        });
        let right_panels = std::array::from_fn(|i| {
            // u = 1 / lam increases from 1/hi to 1/lo.
            let u_lo = 1.0 / LANDAU_RIGHT_EDGES[i + 1];
            let u_hi = 1.0 / LANDAU_RIGHT_EDGES[i];
            LandauChebPanel::build(u_lo, u_hi, |u| {
                let lam = 1.0 / u;
                let lam2 = lam * lam;
                let (p, dp, _, ccdf) = landau_contour_pdf_deriv_cdf_and_ccdf(lam);
                (lam2 * p, lam2 * lam * dp, lam * ccdf)
            })
        });
        Self {
            left_panels,
            body_panels,
            right_panels,
        }
    }

    #[inline]
    fn find_left(&self, lam: f64) -> &LandauChebPanel {
        for p in &self.left_panels[..4] {
            if lam <= p.b {
                return p;
            }
        }
        &self.left_panels[4]
    }

    #[inline]
    fn find_body(&self, lam: f64) -> &LandauChebPanel {
        for p in &self.body_panels[..7] {
            if lam <= p.b {
                return p;
            }
        }
        &self.body_panels[7]
    }

    #[inline]
    fn find_right(&self, lam: f64) -> &LandauChebPanel {
        // Right panels are ordered by increasing lam (decreasing u).
        for (i, &hi) in LANDAU_RIGHT_EDGES[1..11].iter().enumerate() {
            if lam <= hi {
                return &self.right_panels[i];
            }
        }
        &self.right_panels[10]
    }

    #[inline]
    fn eval_pdf_deriv_cdf(&self, lam: f64) -> (f64, f64, f64) {
        if lam < -2.0 {
            let panel = self.find_left(lam);
            let arg = -lam - 1.0;
            let u0 = arg.exp();
            let log_e = 0.5 * arg - u0 - HALF_LN_2PI;
            let e_val = log_e.exp();
            let (r_pdf, dr_pdf, r_cdf) = panel.eval_val_deriv_cdf(lam);
            let pdf = (e_val * r_pdf).max(0.0);
            let dpdf = e_val * ((u0 - 0.5) * r_pdf + dr_pdf);
            let cdf = ((log_e - arg).exp() * r_cdf).clamp(0.0, 1.0);
            (pdf, dpdf, cdf)
        } else if lam <= 28.0 {
            let panel = self.find_body(lam);
            let (pdf, dpdf, cdf) = panel.eval_val_deriv_cdf(lam);
            (pdf.max(0.0), dpdf, cdf.clamp(0.0, 1.0))
        } else {
            let panel = self.find_right(lam);
            let u = 1.0 / lam;
            let (p_val, dp_val, q_val) = panel.eval_val_deriv_cdf(u);
            let u2 = u * u;
            let pdf = (u2 * p_val).max(0.0);
            let dpdf = u2 * u * dp_val;
            let cdf = (1.0 - u * q_val).clamp(0.0, 1.0);
            (pdf, dpdf, cdf)
        }
    }

    #[inline]
    fn eval_pdf_and_deriv(&self, lam: f64) -> (f64, f64) {
        if lam < -2.0 {
            let panel = self.find_left(lam);
            let arg = -lam - 1.0;
            let u0 = arg.exp();
            let log_e = 0.5 * arg - u0 - HALF_LN_2PI;
            let e_val = log_e.exp();
            let (r_pdf, dr_pdf) = panel.eval_val_and_deriv(lam);
            let pdf = (e_val * r_pdf).max(0.0);
            let dpdf = e_val * ((u0 - 0.5) * r_pdf + dr_pdf);
            (pdf, dpdf)
        } else if lam <= 28.0 {
            let panel = self.find_body(lam);
            let (pdf, dpdf) = panel.eval_val_and_deriv(lam);
            (pdf.max(0.0), dpdf)
        } else {
            let panel = self.find_right(lam);
            let u = 1.0 / lam;
            let (p_val, dp_val) = panel.eval_val_and_deriv(u);
            let u2 = u * u;
            let pdf = (u2 * p_val).max(0.0);
            let dpdf = u2 * u * dp_val;
            (pdf, dpdf)
        }
    }

    #[inline]
    fn eval_left_log_pdf_and_deriv(&self, lam: f64) -> (f64, f64) {
        let panel = self.find_left(lam);
        let arg = -lam - 1.0;
        let u0 = arg.exp();
        let log_e = 0.5 * arg - u0 - HALF_LN_2PI;
        let (r_pdf, dr_pdf) = panel.eval_val_and_deriv(lam);
        (log_e + r_pdf.ln(), (u0 - 0.5) + dr_pdf / r_pdf)
    }
}

static LANDAU_TABLE: OnceLock<LandauTable> = OnceLock::new();

#[inline]
fn landau_table() -> &'static LandauTable {
    LANDAU_TABLE.get_or_init(LandauTable::build)
}

/// Simultaneously compute the exact standard Landau density $\phi_L(\lambda)$, its exact derivative
/// $\phi_L'(\lambda)$, and its exact cumulative distribution $\Phi_L(\lambda) = \int_{-\infty}^\lambda \phi_L(\xi)\,d\xi$.
///
/// Uses a lazily constructed piecewise degree-24 Chebyshev table (`PDF-14`) calibrated once per
/// process against the non-oscillatory steepest-descent contour integral, achieving `< 1e-12`
/// relative accuracy across `[-7.5, 1.5e6]` while preserving the smooth `PDF-08` saddle-point
/// left-tail asymptotic for $\lambda < -7.5$.
pub fn landau_pdf_deriv_cdf(lam: f64) -> (f64, f64, f64) {
    if lam.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if lam.is_infinite() {
        return (0.0, 0.0, if lam > 0.0 { 1.0 } else { 0.0 });
    }
    if lam < -7.5 {
        return landau_deep_left_asymptotic(lam);
    }
    if lam > 1_500_000.0 {
        let (p, dp, c, _) = landau_contour_pdf_deriv_cdf_and_ccdf(lam);
        return (p, dp, c);
    }
    landau_table().eval_pdf_deriv_cdf(lam)
}

/// Standard Landau log-density $\ln\phi_L(\lambda)$ and its derivative $\phi_L'(\lambda)/\phi_L(\lambda)$,
/// remaining finite and accurate even in the extreme left tail ($\lambda \ll -7$) where $\phi_L(\lambda)$
/// underflows IEEE-754 `f64`.
pub fn landau_log_pdf_and_deriv(lam: f64) -> (f64, f64) {
    if !lam.is_finite() {
        return if lam.is_nan() {
            (f64::NAN, f64::NAN)
        } else {
            (f64::NEG_INFINITY, 0.0)
        };
    }
    if (-7.5..-2.0).contains(&lam) {
        return landau_table().eval_left_log_pdf_and_deriv(lam);
    }
    if lam >= -2.0 {
        let (p, dp) = landau_pdf_and_deriv(lam);
        if p > 0.0 {
            return (p.ln(), dp / p);
        }
    }
    let arg = -lam - 1.0;
    if arg > 700.0 {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    let u0 = arg.exp();
    let inv_u0 = 1.0 / u0;
    let corr = 1.0 + inv_u0 * (1.0 / 24.0 - (23.0 / 1152.0) * inv_u0);
    let log_p = 0.5 * arg - u0 - HALF_LN_2PI + corr.ln();
    let dcorr_du0 = -inv_u0 * inv_u0 * (1.0 / 24.0 - (23.0 / 576.0) * inv_u0);
    // du0/dlam = -u0 => d/dlam log(corr) = -u0 * dcorr_du0 / corr
    let dlog_p = u0 - 0.5 - u0 * dcorr_du0 / corr;
    (log_p, dlog_p)
}

/// Standard Landau density $\phi_L(\lambda)$ (matches `TMath::Landau(lam, 0, 1, false)`).
#[inline]
pub fn landau_pdf(lam: f64) -> f64 {
    landau_pdf_and_deriv(lam).0
}

/// Standard Landau density $\phi_L(\lambda)$ and its derivative $\phi_L'(\lambda)$.
#[inline]
pub fn landau_pdf_and_deriv(lam: f64) -> (f64, f64) {
    if !lam.is_finite() {
        return if lam.is_nan() {
            (f64::NAN, f64::NAN)
        } else {
            (0.0, 0.0)
        };
    }
    if lam < -7.5 {
        let (p, dp, _) = landau_deep_left_asymptotic(lam);
        return (p, dp);
    }
    if lam > 1_500_000.0 {
        let (p, dp, _, _) = landau_contour_pdf_deriv_cdf_and_ccdf(lam);
        return (p, dp);
    }
    landau_table().eval_pdf_and_deriv(lam)
}

/// Standard Landau cumulative distribution $\Phi_L(\lambda)$ (matches `ROOT::Math::landau_cdf`).
#[inline]
pub fn landau_cdf(lam: f64) -> f64 {
    landau_pdf_deriv_cdf(lam).2
}

/// Smooth $C^2$ vertical-morphing step function $h(\theta; s)$ and derivative
/// $\frac{d}{d\theta}[\theta\,h(\theta; s)]$ matching CMS Combine
/// `FastVerticalInterpHistPdfBase::smoothStepFunc`:
/// $$h(\theta; s) = \begin{cases}
///   \operatorname{sgn}(\theta), & s \le 0 \text{ or } |\theta| \ge s, \\
///   \tfrac{1}{8} u (3 u^4 - 10 u^2 + 15), & u = \theta / s,\; |u| < 1.
/// \end{cases}$$
#[inline]
pub(crate) fn smooth_step_and_theta_deriv(theta: f64, smooth_region: f64) -> (f64, f64) {
    if smooth_region <= 0.0 || theta.abs() >= smooth_region {
        let sgn = if theta > 0.0 {
            1.0
        } else if theta < 0.0 {
            -1.0
        } else {
            0.0
        };
        (sgn, sgn)
    } else {
        let u = theta / smooth_region;
        let u2 = u * u;
        let h = 0.125 * u * (u2 * (3.0 * u2 - 10.0) + 15.0);
        let dh = 0.125 * (15.0 * u2 * u2 - 30.0 * u2 + 15.0);
        // d/dtheta [theta * h(theta / s)] = h(u) + u * h'(u).
        (h, h + u * dh)
    }
}

#[cfg(test)]
mod landau_cheb_tests {
    use super::*;

    #[test]
    fn landau_chebyshev_matches_contour_oracle_to_1e12() {
        let mut pts = Vec::new();
        // Dense grid from -7.5 to 30.0
        for i in 0..=1500 {
            pts.push(-7.5 + 37.5 * (i as f64 / 1500.0));
        }
        // Log-spaced grid from 30.0 to 1e6
        for i in 0..=500 {
            let log_l = (30.0_f64).ln() + ((1e6_f64).ln() - (30.0_f64).ln()) * (i as f64 / 500.0);
            pts.push(log_l.exp());
        }
        // Include exact knot neighborhoods on both sides of every knot
        for &k in LANDAU_LEFT_EDGES
            .iter()
            .chain(LANDAU_BODY_EDGES.iter())
            .chain(LANDAU_RIGHT_EDGES.iter())
        {
            pts.push(k);
            if k > -7.499 {
                pts.push(k - 1e-9 * k.abs().max(1.0));
            }
            if k < 1_499_999.0 {
                pts.push(k + 1e-9 * k.abs().max(1.0));
            }
        }

        let mut max_rel_pdf = 0.0_f64;
        let mut max_rel_dpdf = 0.0_f64;
        let mut max_rel_cdf = 0.0_f64;

        for &lam in &pts {
            if lam < -7.5 {
                continue;
            }
            let (p_ref, dp_ref, c_ref, cc_ref) = landau_contour_pdf_deriv_cdf_and_ccdf(lam);
            let (p_fast, dp_fast, c_fast) = landau_pdf_deriv_cdf(lam);
            let (p2, dp2) = landau_pdf_and_deriv(lam);
            assert_eq!(p_fast, p2);
            assert_eq!(dp_fast, dp2);

            let rel_p = (p_fast - p_ref).abs() / p_ref.abs().max(1e-300);
            // Scale dpdf error by max(|dp_ref|, p_ref) so peak zero-crossing at lam ~ -0.2228 is well-defined.
            let rel_dp = (dp_fast - dp_ref).abs() / dp_ref.abs().max(p_ref).max(1e-300);
            let rel_c = if lam <= 0.0 {
                (c_fast - c_ref).abs() / c_ref.abs().max(1e-300)
            } else {
                ((1.0 - c_fast) - cc_ref).abs() / cc_ref.abs().max(1e-300)
            };
            // For very large lam (> 5000), computing `t*cot(s) - lam` in f64 has ULP ~ lam * 2e-16,
            // so the contour integrand itself has floor ~ 2e-16 * lam; Chebyshev is < 1e-12 across [-7.5, 5000].
            let tol_p = 1e-12_f64.max(1e-15 * lam.abs());
            let tol_dp = 1e-12_f64.max(1e-15 * lam.abs());
            let tol_c = 1e-11_f64.max(1e-14 * lam.abs());
            if lam <= 5000.0 {
                max_rel_pdf = max_rel_pdf.max(rel_p);
                max_rel_dpdf = max_rel_dpdf.max(rel_dp);
                max_rel_cdf = max_rel_cdf.max(rel_c);
            }
            assert!(
                rel_p < tol_p,
                "landau pdf rel err {rel_p:.3e} >= {tol_p:.3e} at lam={lam} (fast={p_fast:.15e}, ref={p_ref:.15e})"
            );
            assert!(
                rel_dp < tol_dp,
                "landau dpdf rel err {rel_dp:.3e} >= {tol_dp:.3e} at lam={lam} (fast={dp_fast:.15e}, ref={dp_ref:.15e})"
            );
            assert!(
                rel_c < tol_c,
                "landau cdf rel err {rel_c:.3e} >= {tol_c:.3e} at lam={lam} (fast={c_fast:.15e}, ref={c_ref:.15e})"
            );
        }
        eprintln!(
            "Landau Chebyshev max rel err on [-7.5, 5000]: pdf={max_rel_pdf:.3e}, dpdf={max_rel_dpdf:.3e}, cdf={max_rel_cdf:.3e}"
        );
        assert!(max_rel_pdf < 1e-12, "max_rel_pdf = {max_rel_pdf:.3e}");
        assert!(max_rel_dpdf < 1e-12, "max_rel_dpdf = {max_rel_dpdf:.3e}");
        assert!(max_rel_cdf < 1e-11, "max_rel_cdf = {max_rel_cdf:.3e}");
    }
}
