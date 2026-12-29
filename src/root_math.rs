//! ROOT's Poisson errors of a histogram bin (`TH1::kPoisson`), as Combine's data graphs take them
//! (`utils::makeDataGraph`: `GetBinErrorLow` and `GetBinErrorUp`). ROOT computes them with the Cephes library's
//! inverse incomplete gamma function (`ROOT::Math::Cephes::igami`, Cephes 2.8 by S. L. Moshier); the functions below
//! are that algorithm, step for step. Where the compiler of an arm64 ROOT fuses a multiply and an add into one
//! instruction (clang contracts `a * b + c` there), these do the same with `mul_add`: so on macOS the errors are those
//! of ROOT built for arm64 to the last bit. `exp` and `log` are the system's, as they are ROOT's: on Linux they move
//! the last bit of some errors (1.841021644577239 for 1.8410216445772387), and a ROOT built for x86-64 without fused
//! multiply-adds can differ in the last bits too.
//!
//! The functions ported here (`lgam`, `igam`, `igamc`, `igami`, `ndtri`, `polevl`, `p1evl`) were read in ROOT's copy
//! of them, `math/mathcore/src/SpecFuncCephes.cxx` and `SpecFuncCephesInv.cxx`, which names their source: "gamma and
//! related functions from Cephes library, see <http://www.netlib.org/cephes>. Copyright 1985, 1987, 2000 by Stephen L.
//! Moshier" (the functions' own notices there say 1984 to 2000).

// the constants as Cephes writes them, to be read against its source
#![allow(clippy::excessive_precision)]

const MACHEP: f64 = 1.11022302462515654042363166809e-16;
const MAXLOG: f64 = 709.782712893383973096206318587;
const MAXLGM: f64 = 2.556348e305;
const BIG: f64 = 4.503599627370496e15;
const BIGINV: f64 = 2.22044604925031308085e-16;
const LS2PI: f64 = 0.91893853320467274178; // log(sqrt(2 pi))

/// a[0] x^N + a[1] x^(N-1) + ... + a[N], N = a.len() - 1.
fn polevl(x: f64, a: &[f64]) -> f64 {
    a[1..].iter().fold(a[0], |p, &c| p.mul_add(x, c))
}

/// x^N + a[0] x^(N-1) + ... + a[N-1], N = a.len().
fn p1evl(x: f64, a: &[f64]) -> f64 {
    a[1..].iter().fold(x + a[0], |p, &c| p.mul_add(x, c))
}

/// The logarithm of the gamma function, for x > 0 (the arguments used here).
fn lgam(x: f64) -> f64 {
    const A: [f64; 5] = [
        8.11614167470508450300E-4,
        -5.95061904284301438324E-4,
        7.93650340457716943945E-4,
        -2.77777777730099687205E-3,
        8.33333333333331927722E-2,
    ];
    const B: [f64; 6] = [
        -1.37825152569120859100E3,
        -3.88016315134637840924E4,
        -3.31612992738871184744E5,
        -1.16237097492762307383E6,
        -1.72173700820839662146E6,
        -8.53555664245765465627E5,
    ];
    const C: [f64; 6] = [
        -3.51815701436523470549E2,
        -1.70642106651881159223E4,
        -2.20528590553854454839E5,
        -1.13933444367982507207E6,
        -2.53252307177582951285E6,
        -2.01889141433532773231E6,
    ];
    if x.is_nan() {
        return f64::NAN;
    }
    if x >= f64::INFINITY {
        return f64::INFINITY;
    }
    if x < 13.0 {
        let (mut z, mut p, mut u) = (1.0, 0.0, x);
        while u >= 3.0 {
            p -= 1.0;
            u = x + p;
            z *= u;
        }
        while u < 2.0 {
            if u == 0.0 {
                return f64::INFINITY;
            }
            z /= u;
            p += 1.0;
            u = x + p;
        }
        let z = z.abs();
        if u == 2.0 {
            return z.ln();
        }
        p -= 2.0;
        let x = x + p;
        let p = x * polevl(x, &B) / p1evl(x, &C);
        return z.ln() + p;
    }
    if x > MAXLGM {
        return f64::INFINITY;
    }
    let mut q = (x - 0.5).mul_add(x.ln(), -x) + LS2PI;
    if x > 1.0e8 {
        return q;
    }
    let p = 1.0 / (x * x);
    if x >= 1000.0 {
        q += 7.9365079365079365079365e-4f64
            .mul_add(p, -2.7777777777777777777778e-3)
            .mul_add(p, 0.0833333333333333333333)
            / x;
    } else {
        q += polevl(p, &A) / x;
    }
    q
}

/// The regularised lower incomplete gamma function P(a, x).
fn igam(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if a <= 0.0 {
        return 1.0;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return 1.0;
    }
    if a.is_infinite() {
        return 0.0;
    }
    if x > 1.0 && x > a {
        return 1.0 - igamc(a, x);
    }
    let ax = a.mul_add(x.ln(), -x) - lgam(a);
    if !ax.is_finite() {
        return if ax.is_nan() { f64::NAN } else { 0.0 };
    }
    if ax < -MAXLOG {
        return 0.0;
    }
    let ax = ax.exp();
    let (mut r, mut c, mut ans) = (a, 1.0, 1.0);
    for _ in 0..10_000 {
        r += 1.0;
        c *= x / r;
        ans += c;
        if !ans.is_finite() || !c.is_finite() {
            return f64::NAN;
        }
        if c / ans <= MACHEP {
            break;
        }
    }
    ans * ax / a
}

/// The regularised upper incomplete gamma function Q(a, x) = 1 - P(a, x).
fn igamc(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if a <= 0.0 {
        return 0.0;
    }
    if x <= 0.0 {
        return 1.0;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if a.is_infinite() {
        return 1.0;
    }
    if x < 1.0 || x < a {
        return 1.0 - igam(a, x);
    }
    let ax = a.mul_add(x.ln(), -x) - lgam(a);
    if !ax.is_finite() {
        return if ax.is_nan() { f64::NAN } else { 0.0 };
    }
    if ax < -MAXLOG {
        return 0.0;
    }
    let ax = ax.exp();
    // continued fraction
    let mut y = 1.0 - a;
    let mut z = x + y + 1.0;
    let mut c = 0.0;
    let (mut pkm2, mut qkm2, mut pkm1, mut qkm1) = (1.0, x, x + 1.0, z * x);
    let mut ans = pkm1 / qkm1;
    for _ in 0..10_000 {
        c += 1.0;
        y += 1.0;
        z += 2.0;
        let yc = y * c;
        let pk = pkm1.mul_add(z, -(pkm2 * yc));
        let qk = qkm1.mul_add(z, -(qkm2 * yc));
        let t = if qk != 0.0 {
            let r = pk / qk;
            let t = ((ans - r) / r).abs();
            ans = r;
            t
        } else {
            1.0
        };
        pkm2 = pkm1;
        pkm1 = pk;
        qkm2 = qkm1;
        qkm1 = qk;
        if pk.abs() > BIG {
            pkm2 *= BIGINV;
            pkm1 *= BIGINV;
            qkm2 *= BIGINV;
            qkm1 *= BIGINV;
        }
        if !t.is_finite() {
            return f64::NAN;
        }
        if t <= MACHEP {
            break;
        }
    }
    ans * ax
}

/// The inverse of the standard normal distribution function.
fn ndtri(y0: f64) -> f64 {
    const S2PI: f64 = 2.50662827463100050242E0;
    const P0: [f64; 5] = [
        -5.99633501014107895267E1,
        9.80010754185999661536E1,
        -5.66762857469070293439E1,
        1.39312609387279679503E1,
        -1.23916583867381258016E0,
    ];
    const Q0: [f64; 8] = [
        1.95448858338141759834E0,
        4.67627912898881538453E0,
        8.63602421390890590575E1,
        -2.25462687854119370527E2,
        2.00260212380060660359E2,
        -8.20372256168333339912E1,
        1.59056225126211695515E1,
        -1.18331621121330003142E0,
    ];
    const P1: [f64; 9] = [
        4.05544892305962419923E0,
        3.15251094599893866154E1,
        5.71628192246421288162E1,
        4.40805073893200834700E1,
        1.46849561928858024014E1,
        2.18663306850790267539E0,
        -1.40256079171354495875E-1,
        -3.50424626827848203418E-2,
        -8.57456785154685413611E-4,
    ];
    const Q1: [f64; 8] = [
        1.57799883256466749731E1,
        4.53907635128879210584E1,
        4.13172038254672030440E1,
        1.50425385692907503408E1,
        2.50464946208309415979E0,
        -1.42182922854787788574E-1,
        -3.80806407691578277194E-2,
        -9.33259480895457427372E-4,
    ];
    const P2: [f64; 9] = [
        3.23774891776946035970E0,
        6.91522889068984211695E0,
        3.93881025292474443415E0,
        1.33303460815807542389E0,
        2.01485389549179081538E-1,
        1.23716634817820021358E-2,
        3.01581553508235416007E-4,
        2.65806974686737550832E-6,
        6.23974539184983293730E-9,
    ];
    const Q2: [f64; 8] = [
        6.02427039364742014255E0,
        3.67983563856160859403E0,
        1.37702099489081330271E0,
        2.16236993594496635890E-1,
        1.34204006088543189037E-2,
        3.28014464682127739104E-4,
        2.89247864745380683936E-6,
        6.79019408009981274425E-9,
    ];
    const EXP_M2: f64 = 0.13533528323661269189; // exp(-2)
    if y0 <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if y0 >= 1.0 {
        return f64::INFINITY;
    }
    let (mut y, mut negate) = (y0, true);
    if y > 1.0 - EXP_M2 {
        y = 1.0 - y;
        negate = false;
    }
    if y > EXP_M2 {
        let y = y - 0.5;
        let y2 = y * y;
        let x = y.mul_add(y2 * polevl(y2, &P0) / p1evl(y2, &Q0), y);
        return x * S2PI;
    }
    let x = (-2.0 * y.ln()).sqrt();
    let x0 = x - x.ln() / x;
    let z = 1.0 / x;
    let x1 = if x < 8.0 {
        z * polevl(z, &P1) / p1evl(z, &Q1)
    } else {
        z * polevl(z, &P2) / p1evl(z, &Q2)
    };
    let x = x0 - x1;
    if negate {
        -x
    } else {
        x
    }
}

/// The x for which Q(a, x) = y0 (Cephes `igami`: Newton steps from the Wilson-Hilferty approximation, then interval
/// halving if they do not converge).
fn igami(a: f64, y0: f64) -> f64 {
    if !a.is_finite() || !y0.is_finite() {
        return f64::NAN;
    }
    if a <= 0.0 || y0 >= 1.0 {
        return 0.0;
    }
    if y0 <= 0.0 {
        return f64::INFINITY;
    }
    let (mut x0, mut yl, mut x1, mut yh) = (f64::MAX, 0.0, 0.0, 1.0);
    let dithresh = 5.0 * MACHEP;
    let mut d = 1.0 / (9.0 * a);
    let mut y = (-ndtri(y0)).mul_add(d.sqrt(), 1.0 - d);
    let mut x = a * y * y * y;
    let mut lgm = lgam(a);
    for _ in 0..10 {
        if x > x0 || x < x1 {
            break;
        }
        y = igamc(a, x);
        if y < yl || y > yh {
            break;
        }
        if y < y0 {
            x0 = x;
            yl = y;
        } else {
            x1 = x;
            yh = y;
        }
        // the derivative of the function at this point
        d = (a - 1.0).mul_add(x.ln(), -x) - lgm;
        if d < -MAXLOG {
            break;
        }
        d = -d.exp();
        d = (y - y0) / d;
        if (d / x).abs() < MACHEP {
            return x;
        }
        x -= d;
    }
    // interval halving: the Newton steps left the bracket, or did not converge in ten steps
    d = 0.0625;
    if x0 == f64::MAX {
        if x <= 0.0 {
            x = 1.0;
        }
        for _ in 0..1024 {
            x *= 1.0 + d;
            if !x.is_finite() {
                return f64::NAN;
            }
            y = igamc(a, x);
            if !y.is_finite() {
                return f64::NAN;
            }
            if y < y0 {
                x0 = x;
                yl = y;
                break;
            }
            d += d;
        }
        if x0 == f64::MAX {
            return f64::NAN;
        }
    }
    d = 0.5;
    let mut dir = 0;
    for _ in 0..400 {
        x = d.mul_add(x0 - x1, x1);
        y = igamc(a, x);
        lgm = (x0 - x1) / (x1 + x0);
        if lgm.abs() < dithresh {
            break;
        }
        lgm = (y - y0) / y0;
        if lgm.abs() < dithresh {
            break;
        }
        if x <= 0.0 {
            break;
        }
        if y >= y0 {
            x1 = x;
            yh = y;
            if dir < 0 {
                dir = 0;
                d = 0.5;
            } else if dir > 1 {
                d = 0.5f64.mul_add(d, 0.5);
            } else {
                d = (y0 - yl) / (yh - yl);
            }
            dir += 1;
        } else {
            x0 = x;
            yl = y;
            if dir > 0 {
                dir = 0;
                d = 0.5;
            } else if dir < -1 {
                d *= 0.5;
            } else {
                d = (y0 - yl) / (yh - yl);
            }
            dir -= 1;
        }
    }
    x
}

/// `ROOT::Math::normal_cdf_c(7)`, the probability beyond 7 standard deviations: 1.279812543885835e-12.
const BEYOND_7_SIGMA: f64 = f64::from_bits(0x3d76_83c3_6759_a444);

/// The range Combine gives the Poisson parameter of a process with `n` unweighted MC events in a bin (autoMCStats
/// below its threshold): 7 standard deviations each way, as `CMSHistErrorPropagator` computes them,
/// `0.5 chisquared_quantile(p, 2n)` and `0.5 chisquared_quantile(1 - p, 2n + 2)` with p = `normal_cdf_c(7)`, where
/// ROOT's `chisquared_quantile(z, r)` is `2 igami(r / 2, 1 - z)`.
pub fn poisson_parameter_range(n: f64) -> (f64, f64) {
    if !n.is_finite() || n < 0.0 {
        return (0.0, f64::INFINITY); // no count: no range (the quantile below does not end on one)
    }
    let p = BEYOND_7_SIGMA;
    (igami(n, 1.0 - p), igami(n + 1.0, 1.0 - (1.0 - p)))
}

/// `TMath::Poisson(x, mu)`: the Poisson probability, continued to an x that is not a whole number; 0 below 0.
fn tmath_poisson(x: f64, mu: f64) -> f64 {
    if x < 0.0 {
        0.0
    } else if x == 0.0 {
        (-mu).exp()
    } else {
        (x * mu.ln() - lgam(x + 1.0) - mu).exp()
    }
}

/// The range Combine gives the global observable of a Poisson constraint whose count is `n`: down from n and up from
/// n + 2, in steps of 1 and 2 (of sqrt(n) above 10), until the Poisson probability at mean n + 1 is `p` or less;
/// written into the workspace with six decimals. p is 1e-12 for a gmN line (`ModelTools.py`) and `normal_cdf_c(7)`
/// for a process's MC statistics (`ShapeTools.py`): [`GMN_TAIL`] and [`MC_STAT_TAIL`].
pub fn poisson_observable_range(n: f64, p: f64) -> (f64, f64) {
    let (down, up) = if n > 10.0 {
        (n.sqrt(), n.sqrt())
    } else {
        (1.0, 2.0)
    };
    let likely = |x: f64| tmath_poisson(x, n + 1.0) > p;
    (
        six_decimals(walk_while(likely, n, |x| x - down)),
        six_decimals(walk_while(likely, n + 2.0, |x| x + up)),
    )
}

/// The first of `x`, `step(x)`, `step(step(x))`, ... that is not `likely` or not positive, or where rounding ends the
/// walk: far beyond 2^53 a step of sqrt(x) no longer changes x, and the smallest denormal times 0.8 is itself.
fn walk_while(likely: impl Fn(f64) -> bool, mut x: f64, step: impl Fn(f64) -> f64) -> f64 {
    while x > 0.0 && likely(x) {
        let next = step(x);
        if next == x {
            break;
        }
        x = next;
    }
    x
}

/// `v` as it reads in a workspace written with six decimals.
fn six_decimals(v: f64) -> f64 {
    format!("{v:.6}").parse().unwrap_or(v)
}

/// The tail probability that ends the range of a gmN line's observable.
pub const GMN_TAIL: f64 = 1e-12;
/// The tail probability that ends the range of the observable of a process's Poisson MC statistics.
pub const MC_STAT_TAIL: f64 = BEYOND_7_SIGMA;

/// The range Combine gives a gmN parameter (`ModelTools.py`): from N + 1 down by factors of 0.8 and up by factors of
/// 1.2, until the Poisson probability of N is 1e-12 or less, written into the workspace with six decimals. From 0
/// for N = 0.
pub fn gamma_parameter_range(n: f64) -> (f64, f64) {
    let likely = |mu: f64| tmath_poisson(n, mu) > 1e-12;
    let lowest = if n > 0.0 { n + 1.0 } else { 0.0 };
    (
        six_decimals(walk_while(likely, lowest, |mu| mu * 0.8)),
        six_decimals(walk_while(likely, n + 1.0, |mu| mu * 1.2)),
    )
}

/// `TH1::GetBinErrorLow` and `TH1::GetBinErrorUp` of every bin of a histogram with `contents`, `Sumw2(false)` and
/// `SetBinErrorOption(TH1::kPoisson)`, asked bin by bin, low then up, as `makeDataGraph` does. With n the integer
/// part of a content c: low = c - (the alpha/2 quantile of a gamma of shape n), 0 for n = 0; up = (the 1 - alpha/2
/// quantile of a gamma of shape n + 1) - c; alpha = 1 - 0.682689492. A content of -1 or less (n < 0) makes ROOT
/// switch the histogram to normal errors, sqrt(|c|), for that bin and every later one.
pub fn poisson_errors(contents: &[f64]) -> Vec<(f64, f64)> {
    let alpha = 1.0 - 0.682689492;
    let mut normal = false;
    contents
        .iter()
        .map(|&c| {
            if !c.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            let n = c.trunc();
            if n < 0.0 {
                normal = true;
            }
            if normal {
                let e = c.abs().sqrt();
                return (e, e);
            }
            let low = if n == 0.0 {
                0.0
            } else {
                c - igami(n, 1.0 - alpha / 2.0)
            };
            let up = igami(n + 1.0, alpha / 2.0) - c;
            (low, up)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_invert_the_gamma_distribution() {
        for &a in &[1.0, 2.0, 5.0, 17.0, 54.0, 300.0] {
            for &q in &[0.158655254, 0.841344746, 0.5, 1e-6] {
                let x = igami(a, q);
                assert!((igamc(a, x) - q).abs() < 1e-12 * q.max(1e-3), "a {a} q {q}");
            }
        }
    }

    /// Equal to the bit where the reference values were taken (macOS on arm64); elsewhere the system's `exp` and
    /// `log` can move the last bits: within 1e-13.
    fn same(got: (f64, f64), root: (f64, f64)) -> bool {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            return got == root;
        }
        let near = |a: f64, b: f64| (a - b).abs() <= 1e-13 * b.abs().max(1.0);
        near(got.0, root.0) && near(got.1, root.1)
    }

    /// ROOT 6.34.10 and 6.38.04 on macOS arm64 (`TH1F` with `SetBinErrorOption(TH1::kPoisson)`, `GetBinErrorLow`,
    /// `GetBinErrorUp`), printed with `repr`: there these are the bits, and the tolerance is 0.
    #[test]
    fn poisson_errors_are_roots() {
        let root = [
            (0.0, 0.0, 1.8410216445772387),
            (1.0, 0.8272462208950817, 2.2995265585528952),
            (2.0, 1.291814559984522, 2.6378596227967472),
            (54.0, 7.325640359979317, 8.393849924338511),
            (14.600000381469727, 4.296500699430478, 4.230380372941198), // an Asimov count, rounded to float
            (0.5, 0.0, 1.3410216445772387),
        ];
        let got = poisson_errors(&root.map(|r| r.0));
        for (r, e) in root.iter().zip(&got) {
            assert!(same(*e, (r.1, r.2)), "{}: {e:?}", r.0);
        }
        // a negative count switches the histogram to normal errors, sqrt(|c|), from that bin on
        let got = poisson_errors(&[3.0, -1.0, 4.0, 0.0]);
        assert!(
            same(got[0], (1.632704685821775, 2.918185832145859)),
            "{:?}",
            got[0]
        );
        assert_eq!(got[1..], [(1.0, 1.0), (2.0, 2.0), (0.0, 0.0)]);
    }
}
