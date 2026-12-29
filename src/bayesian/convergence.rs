//! How well Markov chains have mixed: split-R-hat and effective sample sizes (Vehtari et al. 2021, `TOY-22`).

use crate::likelihood::norm_ppf;

/// The longest lag of the autocorrelations.
const MAX_LAG: usize = 500;

pub(super) fn mean_and_std(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    if xs.len() < 2 {
        return (mean, if xs.is_empty() { f64::NAN } else { 0.0 });
    }
    let variance = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, variance.sqrt())
}

/// All draws in ascending order.
pub(super) fn pooled(chains: &[Vec<f64>]) -> Vec<f64> {
    let mut pooled = chains.concat();
    pooled.sort_by(f64::total_cmp);
    pooled
}

/// The quantile of sorted values, interpolated between them.
pub(super) fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    let Some(last) = sorted.len().checked_sub(1) else {
        return f64::NAN;
    };
    let position = p.clamp(0.0, 1.0) * last as f64;
    let (lo, hi) = (position.floor() as usize, position.ceil() as usize);
    let above = position - lo as f64;
    sorted[lo] * (1.0 - above) + sorted[hi] * above
}

/// Both halves of every chain, all as long as those of the shortest one; nothing for halves of less than 2 draws.
fn halves(chains: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let half = chains.iter().map(|chain| chain.len() / 2).min();
    let half = half.filter(|&half| half >= 2);
    let Some(half) = half else {
        return Vec::new();
    };
    let halves = chains
        .iter()
        .flat_map(|chain| chain.chunks_exact(half).take(2));
    halves.map(<[f64]>::to_vec).collect()
}

/// Split-R-hat and the effective sample size of chains of equal length, with the autocorrelations summed up to where
/// they vanish in noise (Geyer's initial monotone sequence). NaN and 0 where the chains do not vary.
fn rhat_and_ess(chains: &[Vec<f64>]) -> (f64, f64) {
    let (m, n) = (chains.len(), chains.first().map_or(0, Vec::len));
    if m < 2 || n < 2 {
        return (f64::NAN, 0.0);
    }
    let (n_chains, n_draws) = (m as f64, n as f64);
    let moments: Vec<(f64, f64)> = chains
        .iter()
        .map(|chain| {
            if chain.iter().all(|&x| x == chain[0]) {
                return (chain[0], 0.0);
            }
            let mean = chain.iter().sum::<f64>() / n_draws;
            let squares = chain.iter().map(|x| (x - mean).powi(2));
            (mean, squares.sum::<f64>() / (n_draws - 1.0))
        })
        .collect();
    let mean = moments.iter().map(|chain| chain.0).sum::<f64>() / n_chains;
    let within = moments.iter().map(|chain| chain.1).sum::<f64>() / n_chains;
    let squares = moments.iter().map(|chain| (chain.0 - mean).powi(2));
    let between = squares.sum::<f64>() / (n_chains - 1.0);
    let scale = mean.abs().max(1.0);
    if within <= 1e-24 * scale * scale || !within.is_finite() {
        return (f64::NAN, 0.0);
    }
    let variance = (n_draws - 1.0) / n_draws * within + between;

    let autocorrelation = |lag: usize| {
        if lag == 0 {
            return 1.0;
        }
        let of_chain = |(chain, (mean, _)): (&Vec<f64>, &(f64, f64))| {
            let pairs = chain.iter().zip(&chain[lag..]);
            pairs.map(|(x, y)| (x - mean) * (y - mean)).sum::<f64>() / n_draws
        };
        let covariance = chains.iter().zip(&moments).map(of_chain).sum::<f64>() / n_chains;
        1.0 - (within - covariance) / variance
    };
    let mut last_pair = f64::INFINITY;
    let mut sum = 0.0;
    for lag in (0..(n - 1).min(MAX_LAG)).step_by(2) {
        let pair = autocorrelation(lag) + autocorrelation(lag + 1);
        if pair <= 0.0 {
            break;
        }
        last_pair = pair.min(last_pair);
        sum += last_pair;
    }
    let time = (2.0 * sum - 1.0).max(0.5);
    ((variance / within).sqrt(), n_chains * n_draws / time)
}

/// The draws replaced by the normal quantiles of their ranks among all, equal ones by those of their mean rank.
fn rank_normalized(chains: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let sorted = pooled(chains);
    let score = |x: &f64| {
        let below = sorted.partition_point(|other| other < x);
        let not_above = sorted.partition_point(|other| other <= x);
        let rank = 0.5 * ((below + 1) as f64 + not_above as f64);
        let p = (rank - 0.375) / (sorted.len() as f64 + 0.25);
        norm_ppf(p.clamp(1e-12, 1.0 - 1e-12))
    };
    let chains = chains.iter();
    chains
        .map(|chain| chain.iter().map(score).collect())
        .collect()
}

/// Compute rank-normalized folded split-$\hat R = \max(\hat R_{\mathrm{bulk}}, \hat R_{\mathrm{folded}})$
/// and bulk Effective Sample Size ($\mathrm{ESS}_{\mathrm{bulk}}$) via Vehtari et al. (2021) (`TOY-22`).
pub fn split_rhat_and_ess(chains: &[Vec<f64>]) -> (f64, f64) {
    let split = halves(chains);
    let is_constant = split.iter().flatten().all(|&x| x == split[0][0]);
    if is_constant {
        return (f64::NAN, 0.0);
    }
    let (bulk, ess) = rhat_and_ess(&rank_normalized(&split));
    // The distances from the median tell whether the chains are equally wide.
    let median = quantile_sorted(&pooled(&split), 0.5);
    let folded: Vec<Vec<f64>> = split
        .iter()
        .map(|chain| chain.iter().map(|x| (x - median).abs()).collect())
        .collect();
    let (folded, _) = rhat_and_ess(&rank_normalized(&folded));
    let rhat = if bulk.is_finite() && folded.is_finite() {
        bulk.max(folded)
    } else if bulk.is_finite() {
        bulk
    } else {
        f64::NAN
    };
    (rhat, ess)
}

/// Effective Sample Size of the binary tail indicator $\mathbf{1}(x \le \hat q_p)$ at quantile `p`
/// (Vehtari et al. 2021 Section 4.3; `TOY-22`).
pub fn quantile_ess(chains: &[Vec<f64>], p: f64) -> f64 {
    let mut split = halves(chains);
    let quantile = quantile_sorted(&pooled(&split), p);
    for x in split.iter_mut().flatten() {
        *x = if *x <= quantile { 1.0 } else { 0.0 };
    }
    let (_, ess) = rhat_and_ess(&split);
    if ess.is_finite() {
        ess
    } else {
        0.0
    }
}

/// Tail Effective Sample Size $\mathrm{ESS}_{\mathrm{tail}} = \min(\mathrm{ESS}_{q05}, \mathrm{ESS}_{q95})$
/// (Vehtari et al. 2021; `TOY-22`).
pub fn tail_ess(chains: &[Vec<f64>]) -> f64 {
    let (low, high) = (quantile_ess(chains, 0.05), quantile_ess(chains, 0.95));
    if low > 0.0 && high > 0.0 {
        low.min(high)
    } else {
        low.max(high)
    }
}
