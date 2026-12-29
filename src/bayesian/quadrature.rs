//! Integrals of `e^f` for functions known by their logarithm `f`, whose own values would overflow or vanish.

/// The nodes of the 15-point Gauss–Kronrod rule that are not negative, their weights, and their weights in the 7-point
/// Gauss rule on every second node (QUADPACK `dqk15`).
#[allow(clippy::excessive_precision)]
const GAUSS_KRONROD: [(f64, f64, f64); 8] = [
    (0.0, 0.209_482_141_084_727_83, 0.417_959_183_673_469_4),
    (0.207_784_955_007_898_47, 0.204_432_940_075_298_89, 0.0),
    (
        0.405_845_151_377_397_17,
        0.190_350_578_064_785_41,
        0.381_830_050_505_118_94,
    ),
    (0.586_087_235_467_691_13, 0.169_004_726_639_267_90, 0.0),
    (
        0.741_531_185_599_394_44,
        0.140_653_259_715_525_92,
        0.279_705_391_489_276_67,
    ),
    (0.864_864_423_359_769_07, 0.104_790_010_322_250_18, 0.0),
    (
        0.949_107_912_342_758_52,
        0.063_092_092_629_978_55,
        0.129_484_966_168_869_7,
    ),
    (0.991_455_371_120_812_64, 0.022_935_322_010_529_225, 0.0),
];

/// The nodes `z` of the 11-point Gauss–Hermite rule for integrals of `e^(-z^2/2) f(z)`, and the logarithms of their
/// weights (which add up to `sqrt(2 pi)`).
#[allow(clippy::excessive_precision)]
pub(super) const GAUSS_HERMITE: [(f64, f64); 11] = [
    (-5.188_001_224_374_870_5, -13.104_599_182_847_348),
    (-3.936_166_607_129_977, -7.620_132_593_086_359),
    (-2.865_123_160_643_645, -4.083_686_146_378_727),
    (-1.876_035_020_154_846, -1.797_061_997_111_462_3),
    (-0.928_868_997_381_064, -0.498_886_537_608_200_7),
    (0.0, -0.076_914_021_505_668_37),
    (0.928_868_997_381_064, -0.498_886_537_608_200_7),
    (1.876_035_020_154_846, -1.797_061_997_111_462_3),
    (2.865_123_160_643_645, -4.083_686_146_378_727),
    (3.936_166_607_129_977, -7.620_132_593_086_359),
    (5.188_001_224_374_870_5, -13.104_599_182_847_348),
];

/// `ln(sum of e^x)`; minus infinity for no values and where the largest one is not finite.
pub(super) fn ln_sum_exp(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let largest = values.clone().fold(f64::NEG_INFINITY, f64::max);
    if !largest.is_finite() {
        return f64::NEG_INFINITY;
    }
    largest + values.map(|x| (x - largest).exp()).sum::<f64>().ln()
}

/// The 15 nodes on `[a, b]`, each with its weights in the Kronrod and in the Gauss rule.
pub(super) fn nodes(a: f64, b: f64) -> impl Iterator<Item = (f64, f64, f64)> {
    let (middle, half) = (0.5 * (a + b), 0.5 * (b - a));
    GAUSS_KRONROD
        .into_iter()
        .flat_map(move |(x, kronrod, gauss)| {
            let sides: &[f64] = if x == 0.0 { &[1.0] } else { &[1.0, -1.0] };
            let node = move |side: &f64| (middle + side * half * x, half * kronrod, half * gauss);
            sides.iter().map(node)
        })
}

/// The integral of `e^f` over a part of the range, and the estimate of its error, by one application of the rule.
struct Panel {
    a: f64,
    b: f64,
    ln_integral: f64,
    ln_error: f64,
}

impl Panel {
    fn new(f: &mut dyn FnMut(f64) -> f64, a: f64, b: f64) -> Self {
        let values: Vec<(f64, f64, f64)> = nodes(a, b)
            .map(|(x, kronrod, gauss)| (f(x), kronrod, gauss))
            .collect();
        let largest = values
            .iter()
            .fold(f64::NEG_INFINITY, |largest, v| largest.max(v.0));
        let (mut kronrod_sum, mut gauss_sum) = (0.0, 0.0);
        for (value, kronrod, gauss) in values {
            if value.is_finite() {
                let relative = (value - largest).exp();
                kronrod_sum += kronrod * relative;
                gauss_sum += gauss * relative;
            }
        }
        let ln_of = |sum: f64| {
            if largest.is_finite() && sum > 0.0 {
                largest + sum.ln()
            } else {
                f64::NEG_INFINITY
            }
        };
        Panel {
            a,
            b,
            ln_integral: ln_of(kronrod_sum),
            ln_error: ln_of((kronrod_sum - gauss_sum).abs()),
        }
    }
}

/// `ln` of the integral of `e^f` over a range by the 15-point Gauss–Kronrod rule. The panels, at first between the
/// points of `splits`, are halved where the error is the largest until its sum is below `tolerance` relative to the
/// integral, or there are `max_panels`.
pub(super) fn ln_integral(
    f: &mut dyn FnMut(f64) -> f64,
    (a, b): (f64, f64),
    splits: &[f64],
    tolerance: f64,
    max_panels: usize,
) -> f64 {
    if !(a.is_finite() && b.is_finite() && a < b) {
        return f64::NEG_INFINITY;
    }
    let length = b - a;
    let mut edges = vec![a, b];
    let margin = 1e-14 * length;
    edges.extend(splits.iter().filter(|&&s| s > a + margin && s < b - margin));
    edges.sort_by(f64::total_cmp);
    edges.dedup_by(|x, y| (*x - *y).abs() <= 1e-14 * length.max(1.0));
    let panels = edges.windows(2).map(|edge| Panel::new(f, edge[0], edge[1]));
    let mut panels: Vec<Panel> = panels.collect();

    let ln_tolerance = tolerance.max(1e-13).ln();
    while panels.len() < max_panels {
        let integral = ln_sum_exp(panels.iter().map(|panel| panel.ln_integral));
        let error = ln_sum_exp(panels.iter().map(|panel| panel.ln_error));
        if !integral.is_finite() || !error.is_finite() || error <= integral + ln_tolerance {
            break;
        }
        let by_error = |x: &&Panel, y: &&Panel| x.ln_error.total_cmp(&y.ln_error);
        let Some(worst) = panels.iter().max_by(by_error) else {
            break;
        };
        let Panel { a, b, .. } = *worst;
        if b - a <= 1e-13 * length.max(1.0) {
            break;
        }
        let middle = 0.5 * (a + b);
        panels.retain(|panel| panel.a != a);
        panels.push(Panel::new(f, a, middle));
        panels.push(Panel::new(f, middle, b));
    }
    ln_sum_exp(panels.iter().map(|panel| panel.ln_integral))
}
