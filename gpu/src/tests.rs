//! The devices against each other, on a small likelihood that has everything a [`FlatModel`] can have.

use crate::driver::DeviceFitter;
use crate::host_build::{self, HostBackend};
use crate::packed::{interleaved, Layout, HISTORY, LANES, TOYS_PER_GROUP};
use crate::plan::{bin_flag, template_flag, NO_TEMPLATE};
use crate::{
    open, DeviceKind, EnsembleFitter, Evaluations, FitBatch, FitBatchEnd, FitEnd, FitSetting,
    FlatMetric, FlatModel, GpuError, NextFit, Probe, ToyData, KERNEL_SOURCE,
};

const PARAMETERS: usize = 6;
/// The signal strength.
const POI: usize = 0;
/// The parameter that all fits hold.
const HELD: usize = 5;
const NOMINAL: [f64; PARAMETERS] = [1.0, 0.0, 0.0, 1.0, 50.0, 0.7];

/// Two channels with six and three bins. The parameters are a signal strength, a nuisance parameter with an lnN and a
/// shape effect, one with a shape effect and an asymmetric constraint, a free normalisation, one with a Poisson
/// constraint, and one that is held.
fn model() -> FlatModel {
    use bin_flag::{HAS_SHIFT, IS_MASKED, SHIFT_IS_FROZEN};
    let six = |scale: f64| [0.05, 0.1, 0.2, 0.3, 0.2, 0.15].map(|x| x * scale);
    let morph = |scale: f64| [-0.02, -0.01, 0.0, 0.01, 0.03, 0.02].map(|x| x * scale);
    FlatModel {
        parameters: PARAMETERS,
        drive_parameter: vec![1, 2, 1, 5],
        drive_scale: vec![1.0, 1.0, 0.5, 1.0],
        drive_region: vec![0.5, 1.0, 1.0, 0.5],
        // the last group is the first of the second block of four
        group_term_start: vec![0, 1, 2, 2, 2, 4],
        term_drive: vec![0, 0, 0, 3],
        term_linear: vec![0.1, 0.05, -0.03, 0.2],
        term_smooth: vec![0.02, 0.0, 0.01, 0.0],
        group_factor_start: vec![0, 1, 2, 3, 3, 3],
        factor_parameter: vec![0, 3, 4],
        channel_bin_start: vec![0, 6, 9],
        channel_strip_start: vec![0, 3, 6],
        strip_group: vec![0, 1, 2, 0, 4, 3],
        strip_template: vec![0, 1, NO_TEMPLATE, NO_TEMPLATE, 2, NO_TEMPLATE],
        strip_cell_start: vec![0, 6, 12, 18, 21, 24],
        cell_yield: [
            vec![40.0; 6],
            vec![1.0; 6],
            vec![0.3, 0.2, 0.2, 0.1, 0.1, 0.1],
            vec![3.0, 8.0, 2.0],
            vec![60.0; 3],
            vec![5.0, 0.0, 0.4],
        ]
        .concat(),
        cell_variance: [
            vec![0.5; 6],
            vec![4.0, 3.0, 9.0, 12.0, 6.0, 2.0],
            vec![0.001; 6],
            vec![0.1; 3],
            vec![2.0; 3],
            vec![1.0, 0.0, 0.2],
        ]
        .concat(),
        template_flags: vec![
            template_flag::IS_DENSITY,
            0,
            template_flag::IS_DENSITY | template_flag::IS_LOG,
        ],
        template_base_start: vec![0, 6, 12, 15],
        template_base: [six(1.0).to_vec(), six(500.0).to_vec(), vec![0.5, 0.3, 0.2]].concat(),
        template_morph_start: vec![0, 1, 3, 4],
        morph_drive: vec![1, 1, 2, 2],
        morph_effect_start: vec![0, 6, 12, 18, 21],
        morph_linear: [
            morph(1.0).to_vec(),
            morph(-300.0).to_vec(),
            morph(200.0).to_vec(),
            vec![0.1, -0.05, 0.02],
        ]
        .concat(),
        morph_smooth: [
            morph(0.2).to_vec(),
            morph(20.0).to_vec(),
            vec![0.0; 6],
            vec![0.01, 0.0, 0.03],
        ]
        .concat(),
        bin_flags: vec![
            HAS_SHIFT,
            HAS_SHIFT,
            HAS_SHIFT,
            HAS_SHIFT,
            0,
            HAS_SHIFT | IS_MASKED,
            0,
            HAS_SHIFT | SHIFT_IS_FROZEN,
            HAS_SHIFT,
        ],
        shift_lower: vec![
            -4.0,
            -4.0,
            -4.0,
            f64::NEG_INFINITY,
            -4.0,
            -4.0,
            -4.0,
            -4.0,
            -0.1,
        ],
        shift_upper: vec![4.0, 4.0, 4.0, f64::INFINITY, 4.0, 4.0, 4.0, 4.0, 0.1],
        shift_frozen: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0],
        gaussian_parameter: vec![1, 2],
        gaussian_weight_down: vec![1.0, 1.5],
        gaussian_weight_up: vec![1.0, 0.8],
        poisson_parameter: vec![4],
    }
}

/// Reproducible numbers between -1 and 1.
fn noise(seed: u32) -> f64 {
    let mixed = seed.wrapping_mul(2_654_435_761) ^ 0x9E37_79B9;
    f64::from(mixed.wrapping_mul(mixed | 1) >> 8) / f64::from(1 << 23) - 1.0
}

/// Counts around the nominal yields, with an empty bin in every third toy.
fn data(toys: usize) -> ToyData {
    let nominal = [42.0, 64.0, 118.0, 167.0, 113.0, 86.0, 40.0, 26.0, 14.5];
    let mut data = ToyData {
        toys,
        ..ToyData::default()
    };
    for toy in 0..toys as u32 {
        for (bin, &expected) in (0..).zip(&nominal) {
            let count = f64::round(expected + 1.5 * f64::sqrt(expected) * noise(100 * toy + bin));
            let is_empty = toy % 3 == 0 && bin == 8;
            data.observed.push(if is_empty { 0.0 } else { count });
            data.shift_observed.push(noise(100 * toy + 20 + bin));
        }
        let pulls = [0.0, noise(100 * toy + 40), noise(100 * toy + 41), 0.0];
        data.global_observed.extend(pulls);
        data.global_observed
            .extend([f64::round(50.0 + 7.0 * noise(100 * toy + 42)), 0.0]);
    }
    data
}

/// A point per toy, away from the kinks of the interpolations and of the constraints.
fn points(toys: usize) -> Vec<f64> {
    let widths = [0.8, 1.2, 0.9, 0.3, 9.0, 0.0];
    let point = |toy: usize| {
        (0..PARAMETERS).map(move |k| NOMINAL[k] + widths[k] * noise((1000 * toy + 7 * k) as u32))
    };
    (0..toys).flat_map(point).collect()
}

/// The inverse of the curvature, as far as the diagonal goes.
fn metric() -> FlatMetric {
    let variances = [0.03, 0.6, 0.5, 0.004, 40.0];
    let mut metric = FlatMetric {
        pois: vec![POI as u32],
        inverse_poi_free: vec![0.0; PARAMETERS * PARAMETERS],
        inverse_poi_held: vec![0.0; PARAMETERS * PARAMETERS],
    };
    for (k, variance) in variances.into_iter().enumerate() {
        metric.inverse_poi_free[k * (PARAMETERS + 1)] = variance;
        if k != POI {
            metric.inverse_poi_held[k * (PARAMETERS + 1)] = variance;
        }
    }
    metric
}

const BEST_FIT: usize = 0;
const HELD_AT_2: usize = 1;

/// The best fit of every toy from the nominal point, and one with a signal strength of 2 from where that ended; toys
/// whose number is a multiple of 5 only get the first.
fn fit_twice(fitter: &dyn EnsembleFitter, toys: usize) -> FitBatchEnd {
    let metric = metric();
    let lower = [0.0, -7.0, -7.0, 0.0, 0.0, NOMINAL[HELD]];
    let upper = [10.0, 7.0, 7.0, 5.0, 200.0, NOMINAL[HELD]];
    let hold_poi = |mut range: [f64; PARAMETERS]| {
        range[POI] = 2.0;
        range
    };
    let (held_lower, held_upper) = (hold_poi(lower), hold_poi(upper));
    let next_fit = |toy: usize, ends: &[FitEnd]| match ends {
        [] => Some(NextFit {
            setting: BEST_FIT,
            start: NOMINAL.to_vec(),
        }),
        [best] if !toy.is_multiple_of(5) => Some(NextFit {
            setting: HELD_AT_2,
            start: hold_poi(best.point.clone().try_into().unwrap()).to_vec(),
        }),
        _ => None,
    };
    let batch = FitBatch {
        data: &data(toys),
        settings: &[
            FitSetting {
                lower: &lower,
                upper: &upper,
                metric: &metric,
            },
            FitSetting {
                lower: &held_lower,
                upper: &held_upper,
                metric: &metric,
            },
        ],
        next_fit: &next_fit,
        tolerance: 1e-8,
        max_evaluations: 200,
    };
    fitter.fit(&batch).unwrap()
}

fn host_fitter() -> Option<DeviceFitter<HostBackend<f64>>> {
    host_build::fitter(&model())
}

fn host_fitter_f32() -> Option<DeviceFitter<HostBackend<f32>>> {
    host_build::fitter_f32(&model())
}

fn empty_probe() -> Probe<'static> {
    static EMPTY: ToyData = ToyData {
        toys: 0,
        observed: Vec::new(),
        shift_observed: Vec::new(),
        global_observed: Vec::new(),
    };
    Probe {
        data: &EMPTY,
        points: &[],
        deviance: &[],
        gradient: &[],
        deviance_tolerance: &[],
        gradient_tolerance: &[],
    }
}

/// The CUDA GPU of this machine, if it has one.
fn cuda_fitter() -> Option<Box<dyn EnsembleFitter>> {
    if DeviceKind::native_gpu() != DeviceKind::Cuda {
        return None;
    }
    match open(DeviceKind::Cuda) {
        Ok(cuda) => {
            eprintln!(
                "testing CUDA: {} ({}-bit)",
                cuda.info().name,
                cuda.info().precision_bits
            );
            Some(cuda.prepare(&model(), &empty_probe()).unwrap())
        }
        Err(GpuError::Unavailable(why)) => {
            eprintln!("without CUDA: {why}");
            None
        }
        Err(other) => panic!("CUDA failed to prepare test model: {other}"),
    }
}

/// Every device available on this machine (`Reference`, plus `Metal` on macOS or `Cuda` on Linux/Windows).
fn available_fitters() -> Vec<Box<dyn EnsembleFitter>> {
    let reference = open(DeviceKind::Reference).unwrap();
    let probe = empty_probe();
    let mut fitters = vec![reference.prepare(&model(), &probe).unwrap()];
    if DeviceKind::native_gpu() == DeviceKind::Metal {
        match open(DeviceKind::Metal) {
            Ok(metal) => {
                eprintln!("testing Metal: {}", metal.info().name);
                fitters.push(metal.prepare(&model(), &probe).unwrap());
            }
            Err(GpuError::Unavailable(why)) => eprintln!("without Metal: {why}"),
            Err(other) => panic!("Metal failed to prepare test model: {other}"),
        }
    }
    if let Some(cuda) = cuda_fitter() {
        fitters.push(cuda);
    }
    fitters
}

// ---- the kernel's source and the host ----

/// The names of the fields that `struct Layout` has in the kernel.
fn fields_in_kernel() -> Vec<&'static str> {
    let (_, from_layout) = KERNEL_SOURCE.split_once("struct Layout {").unwrap();
    let (layout, _) = from_layout.split_once("};").unwrap();
    let field = |line: &'static str| line.trim().strip_prefix("uint ")?.strip_suffix(';');
    layout.lines().filter_map(field).collect()
}

#[test]
fn the_layout_has_the_same_fields_in_the_kernel() {
    assert_eq!(fields_in_kernel(), Layout::FIELDS);
}

/// What follows `name` and `separator` in the kernel, up to the end of the number.
fn constant_in_kernel(name: &str, separator: &str) -> u32 {
    let (_, after) = KERNEL_SOURCE
        .split_once(&format!("{name}{separator}"))
        .unwrap();
    let end = after.find(|c: char| !c.is_ascii_alphanumeric()).unwrap();
    let number = &after[..end];
    match number.strip_prefix("0x") {
        Some(digits) => u32::from_str_radix(digits.trim_end_matches('u'), 16).unwrap(),
        None => number.parse().unwrap(),
    }
}

#[test]
fn the_constants_have_the_same_values_in_the_kernel() {
    assert_eq!(
        constant_in_kernel("#define TOYS_PER_GROUP", " "),
        TOYS_PER_GROUP as u32
    );
    assert_eq!(constant_in_kernel("#define LANES", " "), LANES as u32);
    assert_eq!(constant_in_kernel("#define HISTORY", " "), HISTORY as u32);
    assert_eq!(constant_in_kernel("#define NO_TEMPLATE", " "), NO_TEMPLATE);
    assert_eq!(
        constant_in_kernel("BIN_IS_MASKED", " = "),
        bin_flag::IS_MASKED
    );
    assert_eq!(
        constant_in_kernel("BIN_HAS_SHIFT", " = "),
        bin_flag::HAS_SHIFT
    );
    assert_eq!(
        constant_in_kernel("BIN_SHIFT_IS_FROZEN", " = "),
        bin_flag::SHIFT_IS_FROZEN
    );
    assert_eq!(
        constant_in_kernel("TEMPLATE_IS_LOG", " = "),
        template_flag::IS_LOG
    );
    assert_eq!(
        constant_in_kernel("TEMPLATE_IS_DENSITY", " = "),
        template_flag::IS_DENSITY
    );
    assert_eq!(
        constant_in_kernel("FIT_STARTS", " = "),
        crate::driver::FIT_STARTS
    );
    assert_eq!(
        constant_in_kernel("FIT_CONVERGED", " = "),
        crate::driver::FIT_CONVERGED
    );
    assert_eq!(
        constant_in_kernel("FIT_STALLED", " = "),
        crate::driver::FIT_STALLED
    );
    assert_eq!(
        constant_in_kernel("FIT_FAILED", " = "),
        crate::driver::FIT_FAILED
    );
}

#[test]
fn no_two_numbers_of_a_batch_share_a_place() {
    let per_toy = 12;
    let mut places: Vec<usize> = (0..64)
        .flat_map(|toy| (0..per_toy as usize).map(move |item| interleaved(toy, item, per_toy)))
        .collect();
    places.sort_unstable();
    assert_eq!(places, (0..64 * per_toy as usize).collect::<Vec<_>>());
}

// ---- the checks on what goes to a device ----

fn refusal(change: impl FnOnce(&mut FlatModel)) -> String {
    let mut changed = model();
    change(&mut changed);
    match changed.validate() {
        Err(GpuError::InvalidPlan(why)) => why,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_model_with_a_wrong_index_or_length_is_refused() {
    model().validate().unwrap();
    assert!(refusal(|m| m.drive_parameter[1] = PARAMETERS as u32).contains("drive_parameter"));
    assert!(refusal(|m| m.drive_scale[0] = f64::NAN).contains("drive_scale"));
    assert!(refusal(|m| m.drive_region.truncate(1)).contains("drive_region"));
    assert!(refusal(|m| m.group_term_start[1] = 3).contains("group_term_start"));
    assert!(refusal(|m| m.term_drive[0] = 99).contains("term_drive"));
    assert!(refusal(|m| m.factor_parameter[0] = 6).contains("factor_parameter"));
    assert!(refusal(|m| m.channel_bin_start[2] = 10).contains("channel_bin_start"));
    assert!(refusal(|m| m.strip_group[0] = 5).contains("strip_group"));
    assert!(refusal(|m| m.strip_template[0] = 3).contains("strip_template"));
    assert!(refusal(|m| m.strip_template[0] = 2).contains("bins"));
    assert!(refusal(|m| m.strip_cell_start[5] = 25).contains("strip_cell_start"));
    assert!(refusal(|m| m.strip_cell_start[5] = u32::MAX).contains("strip_cell_start"));
    assert!(refusal(|m| m.cell_variance[3] = -1.0).contains("cell_variance"));
    assert!(refusal(|m| m.template_base[3] = f64::INFINITY).contains("template_base"));
    assert!(refusal(|m| m.template_morph_start[1] = 5).contains("template_morph_start"));
    assert!(refusal(|m| m.morph_drive[0] = 4).contains("morph_drive"));
    assert!(refusal(|m| m.morph_effect_start[1] = 5).contains("morph_effect_start"));
    assert!(refusal(|m| m.morph_smooth.clear()).contains("morph_smooth"));
    assert!(refusal(|m| m.shift_lower[0] = 5.0).contains("shift_lower"));
    assert!(refusal(|m| m.shift_frozen[7] = f64::NAN).contains("shift_frozen"));
    assert!(refusal(|m| m.gaussian_parameter[0] = 77).contains("gaussian_parameter"));
    assert!(refusal(|m| m.gaussian_weight_up.clear()).contains("gaussian_weight_up"));
    assert!(refusal(|m| m.poisson_parameter[0] = 6).contains("poisson_parameter"));
}

#[test]
fn data_that_do_not_belong_to_the_model_are_refused() {
    let refusal = |change: fn(&mut ToyData)| {
        let mut changed = data(3);
        change(&mut changed);
        changed.validate(&model()).unwrap_err().to_string()
    };
    data(3).validate(&model()).unwrap();
    assert!(refusal(|d| d.toys = 4).contains("observed"));
    assert!(refusal(|d| d.observed[2] = -1.0).contains("negative"));
    assert!(refusal(|d| d.shift_observed[0] = f64::NAN).contains("shift_observed"));
    assert!(refusal(|d| d.global_observed.truncate(5)).contains("global_observed"));
}

#[test]
fn a_batch_with_a_wrong_setting_or_start_is_refused() {
    let metric = metric();
    let (lower, upper) = ([0.0; PARAMETERS], [9.0; PARAMETERS]);
    let good = FitSetting {
        lower: &lower,
        upper: &upper,
        metric: &metric,
    };
    let fits = |setting: usize,
                start: Vec<f64>,
                settings: &[FitSetting],
                tolerance: f64,
                max_evaluations: u32| {
        let next_fit = |_: usize, ends: &[FitEnd]| {
            ends.is_empty().then(|| NextFit {
                setting,
                start: start.clone(),
            })
        };
        let batch = FitBatch {
            data: &data(2),
            settings,
            next_fit: &next_fit,
            tolerance,
            max_evaluations,
        };
        let results = available_fitters()
            .into_iter()
            .map(|fitter| fitter.fit(&batch));
        let errors: Vec<Option<GpuError>> = results.map(Result::err).collect();
        assert!(
            errors.windows(2).all(|pair| pair[0] == pair[1]),
            "{errors:?}"
        );
        errors[0].as_ref().map(|error| error.to_string())
    };
    let start = NOMINAL.to_vec();
    assert_eq!(fits(0, start.clone(), &[good], 1e-6, 50), None);
    assert!(fits(1, start.clone(), &[good], 1e-6, 50)
        .unwrap()
        .contains("setting"));
    assert!(fits(0, vec![1.0; 5], &[good], 1e-6, 50)
        .unwrap()
        .contains("start"));
    assert!(fits(0, vec![f64::NAN; 6], &[good], 1e-6, 50)
        .unwrap()
        .contains("start"));
    assert!(fits(0, start.clone(), &[], 1e-6, 50)
        .unwrap()
        .contains("settings"));
    assert!(fits(0, start.clone(), &[good], 0.0, 50)
        .unwrap()
        .contains("tolerance"));
    assert!(fits(0, start.clone(), &[good], 1e-6, 0)
        .unwrap()
        .contains("max_evaluations"));
    let reversed = FitSetting {
        lower: &upper,
        upper: &lower,
        metric: &metric,
    };
    assert!(fits(0, start, &[reversed], 1e-6, 50)
        .unwrap()
        .contains("range"));
}

// ---- the devices ----

#[test]
fn the_gradient_is_the_derivative_of_the_likelihood() {
    let mut double_fitters: Vec<Box<dyn EnsembleFitter>> = Vec::new();
    if let Some(host) = host_fitter() {
        double_fitters.push(Box::new(host));
    }
    if let Some(cuda) = cuda_fitter() {
        if cuda.info().precision_bits == 64 {
            double_fitters.push(cuda);
        }
    }
    for fitter in double_fitters {
        let toys = 45;
        let (data, points) = (data(toys), points(toys));
        let at = fitter.evaluate(&data, &points).unwrap();
        for (k, nominal) in NOMINAL.into_iter().enumerate() {
            let step = 1e-5 * f64::max(nominal, 1.0);
            let moved = |by: f64| {
                let mut moved = points.clone();
                moved
                    .iter_mut()
                    .skip(k)
                    .step_by(PARAMETERS)
                    .for_each(|x| *x += by);
                fitter.evaluate(&data, &moved).unwrap().deviance
            };
            let (up, down) = (moved(step), moved(-step));
            for toy in 0..toys {
                let derivative = (up[toy] - down[toy]) / (2.0 * step);
                let slope = at.gradient[toy * PARAMETERS + k];
                let error = (derivative - slope).abs();
                assert!(
                    error <= 1e-5 * (1.0 + slope.abs()),
                    "{}, toy {toy}, parameter {k}: {derivative} and {slope}",
                    fitter.info().name
                );
            }
        }
    }
}

/// The largest difference of two likelihoods, relative to 1 or their size.
fn difference(a: &Evaluations, b: &Evaluations) -> f64 {
    let pairs = a
        .deviance
        .iter()
        .zip(&b.deviance)
        .chain(a.gradient.iter().zip(&b.gradient));
    pairs
        .map(|(a, b)| (a - b).abs() / (1.0 + a.abs()))
        .fold(0.0, f64::max)
}

#[test]
fn all_devices_compute_the_same_likelihood() {
    let toys = 100;
    let (data, points) = (data(toys), points(toys));
    let evaluated: Vec<Evaluations> = available_fitters()
        .iter()
        .map(|fitter| fitter.evaluate(&data, &points).unwrap())
        .collect();
    for found in &evaluated {
        assert!(difference(&evaluated[0], found) < 2e-5);
    }
    if let Some(host) = host_fitter() {
        let double = host.evaluate(&data, &points).unwrap();
        assert!(difference(&double, &evaluated[0]) < 2e-5);
    }
    if let Some(host_f32) = host_fitter_f32() {
        let single = host_f32.evaluate(&data, &points).unwrap();
        assert!(difference(&single, &evaluated[0]) < 2e-5);
    }
}

#[test]
fn all_devices_find_the_same_minima() {
    let toys = 100;
    let sigmas = metric().inverse_poi_free;
    let mut found: Vec<FitBatchEnd> = available_fitters()
        .iter()
        .map(|fitter| fit_twice(fitter.as_ref(), toys))
        .collect();
    found.extend(host_fitter().map(|host| fit_twice(&host, toys)));
    found.extend(host_fitter_f32().map(|host| fit_twice(&host, toys)));
    for (toy, expected) in found[0].toys.iter().enumerate() {
        assert_eq!(expected.len(), if toy % 5 == 0 { 1 } else { 2 });
        for fits in found.iter().map(|end| &end.toys[toy]) {
            assert_eq!(fits.len(), expected.len());
            for (fit, expected) in fits.iter().zip(expected) {
                assert!(fit.converged && fit.evaluations >= fit.iterations);
                for k in 0..PARAMETERS {
                    let tolerance = 2e-3 * sigmas[k * (PARAMETERS + 1)].sqrt();
                    let distance = (fit.point[k] - expected.point[k]).abs();
                    assert!(
                        distance <= tolerance,
                        "toy {toy}, parameter {k}: {fit:?} and {expected:?}"
                    );
                }
            }
        }
        if let Some(held) = expected.get(HELD_AT_2) {
            assert_eq!(held.point[POI], 2.0);
        }
    }
}

#[test]
fn a_fit_that_runs_out_of_evaluations_says_so() {
    let metric = metric();
    let (lower, upper) = (
        [0.0, -7.0, -7.0, 0.0, 0.0, 0.7],
        [10.0, 7.0, 7.0, 5.0, 200.0, 0.7],
    );
    let settings = [FitSetting {
        lower: &lower,
        upper: &upper,
        metric: &metric,
    }];
    let next_fit = |_: usize, ends: &[FitEnd]| {
        ends.is_empty().then(|| NextFit {
            setting: 0,
            start: NOMINAL.to_vec(),
        })
    };
    for fitter in available_fitters() {
        let batch = FitBatch {
            data: &data(7),
            settings: &settings,
            next_fit: &next_fit,
            tolerance: 1e-9,
            max_evaluations: 3,
        };
        for fits in fitter.fit(&batch).unwrap().toys {
            assert_eq!(
                (fits.len(), fits[0].converged, fits[0].evaluations),
                (1, false, 3)
            );
        }
    }
}

#[test]
fn a_device_that_computes_another_likelihood_is_refused() {
    let (data, points) = (data(1), points(1));
    let device = open(DeviceKind::Reference).unwrap();
    let expected = available_fitters()[0].evaluate(&data, &points).unwrap();
    let probe = |deviance: f64, slope: f64| {
        let gradient: Vec<f64> = expected.gradient.iter().map(|g| g + slope).collect();
        let probe = Probe {
            data: &data,
            points: &points,
            deviance: &[expected.deviance[0] + deviance],
            gradient: &gradient,
            deviance_tolerance: &[1e-3],
            gradient_tolerance: &[1e-3; PARAMETERS],
        };
        device.prepare(&model(), &probe).err()
    };
    assert_eq!(probe(0.0, 0.0), None);
    assert!(matches!(probe(0.01, 0.0), Some(GpuError::SelfTest(_))));
    assert!(matches!(probe(0.0, 0.01), Some(GpuError::SelfTest(_))));
    assert!(matches!(probe(f64::NAN, 0.0), Some(GpuError::SelfTest(_))));
}

#[test]
fn a_device_of_another_system_is_unavailable() {
    let foreign = match DeviceKind::native_gpu() {
        DeviceKind::Metal => DeviceKind::Cuda,
        _ => DeviceKind::Metal,
    };
    assert!(matches!(
        open(foreign).err(),
        Some(GpuError::Unavailable(_))
    ));
}

#[test]
fn extreme_yield_ratios_and_exponentials_stay_accurate_and_finite() {
    // Regression test for C3 (mu >> n poisson_deviance cancellation/NaN), H1 (exponential finite overflow/underflow),
    // M1 (non-finite start reports converged == false), M2 (+Inf deviance preserved without NaN), and M9 (1e-9 floor tie-break).
    let mut fitters = available_fitters();
    if let Some(host_f32) = host_fitter_f32() {
        fitters.push(Box::new(host_f32));
    }
    let host = host_fitter();

    // 1. mu >> n (r = 250_000 => mu ~ 1e7 vs n ~ 40), yield/variance overflow (+Inf, not NaN, using exponent 720 > ln(DBL_MAX)),
    //    and zero expected yield with positive observed counts (+Inf, not NaN).
    let mut extreme_points = Vec::new();
    extreme_points.extend([250_000.0, 0.0, 0.0, 1.0, 50.0, 0.7]);
    extreme_points.extend([1.0, 0.0, 0.0, 1.0, 50.0, 3600.0]); // 0.2 * 3600 = 720 > ln(DBL_MAX) => +INFINITY on both f32 and f64!
    extreme_points.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.7]); // zero expected yield with n > 0 => +INFINITY (not NaN!)
    let three_toys = data(3);

    for fitter in &mut fitters {
        let eval = fitter.evaluate(&three_toys, &extreme_points).unwrap();
        assert!(
            eval.deviance[0].is_finite() && eval.deviance[0] > 1e6,
            "mu >> n deviance should be finite, got {}",
            eval.deviance[0]
        );
        assert_eq!(
            eval.deviance[1],
            f64::INFINITY,
            "cell yield overflow must yield +Inf, not NaN"
        );
        assert_eq!(
            eval.deviance[2],
            f64::INFINITY,
            "zero expected yield with n > 0 must yield +Inf, not NaN"
        );

        // Non-finite start point (`r = 0` -> `NLL = +Inf`) must report `converged == false` (`FIT_FAILED`), not `true`.
        let metric = metric();
        let lower = [0.0, -7.0, -7.0, 0.0, 0.0, NOMINAL[HELD]];
        let upper = [10.0, 7.0, 7.0, 5.0, 200.0, NOMINAL[HELD]];
        let settings = [FitSetting {
            lower: &lower,
            upper: &upper,
            metric: &metric,
        }];
        let bad_start = [0.0, 0.0, 0.0, 0.0, 0.0, NOMINAL[HELD]];
        let next_fit = |_: usize, ends: &[FitEnd]| {
            ends.is_empty().then(|| NextFit {
                setting: 0,
                start: bad_start.to_vec(),
            })
        };
        let end = fitter
            .fit(&FitBatch {
                data: &data(1),
                settings: &settings,
                next_fit: &next_fit,
                tolerance: 1e-8,
                max_evaluations: 20,
            })
            .unwrap();
        assert!(
            !end.toys[0][0].converged,
            "fit starting at +Inf NLL must report converged = false"
        );
    }

    if let Some(host) = &host {
        let double_eval = host.evaluate(&three_toys, &extreme_points).unwrap();
        let single_eval = fitters[0].evaluate(&three_toys, &extreme_points).unwrap();
        let rel_err = (double_eval.deviance[0] - single_eval.deviance[0]).abs()
            / double_eval.deviance[0].abs();
        assert!(
            rel_err < 1e-5,
            "mu >> n relative error too large: {rel_err:e}"
        );
        assert_eq!(double_eval.deviance[2], f64::INFINITY);
    }

    // 2. Direct top-binade `exp(88.5f)` (`k = 128, rest < 0`, `exp(88.5) = 2.72e38 < FLT_MAX`) with tiny cell_yield = 1e-4:
    let mut small_yield_model = model();
    for y in &mut small_yield_model.cell_yield {
        *y *= 1e-4;
    }
    small_yield_model.cell_variance.fill(0.0);
    let empty = ToyData::default();
    let no_probe = Probe {
        data: &empty,
        points: &[],
        deviance: &[],
        gradient: &[],
        deviance_tolerance: &[],
        gradient_tolerance: &[],
    };
    let top_binade_point = [1.0, 0.0, 0.0, 1.0, 50.0, 442.5];
    let one_toy = data(1);
    let ref_dev = open(DeviceKind::Reference)
        .unwrap()
        .prepare(&small_yield_model, &no_probe)
        .unwrap()
        .evaluate(&one_toy, &top_binade_point)
        .unwrap();
    assert!(
        ref_dev.deviance[0].is_finite() && ref_dev.deviance[0] > 1e34,
        "top-binade exp(88.5f) should stay finite, got {}",
        ref_dev.deviance[0]
    );
    if let Some(host_f32) = host_build::fitter_f32(&small_yield_model) {
        let host_dev = host_f32.evaluate(&one_toy, &top_binade_point).unwrap();
        assert!(
            host_dev.deviance[0].is_finite() && host_dev.deviance[0] > 1e34,
            "host f32 top-binade exp(88.5f) should stay finite, got {}",
            host_dev.deviance[0]
        );
    }
    if let Ok(metal) = open(DeviceKind::Metal) {
        let metal_dev = metal
            .prepare(&small_yield_model, &no_probe)
            .unwrap()
            .evaluate(&one_toy, &top_binade_point)
            .unwrap();
        assert!(
            metal_dev.deviance[0].is_finite() && metal_dev.deviance[0] > 1e34,
            "Metal top-binade exp(88.5f) should stay finite, got {}",
            metal_dev.deviance[0]
        );
    }
    if let Ok(cuda) = open(DeviceKind::Cuda) {
        let cuda_dev = cuda
            .prepare(&small_yield_model, &no_probe)
            .unwrap()
            .evaluate(&one_toy, &top_binade_point)
            .unwrap();
        assert!(
            cuda_dev.deviance[0].is_finite() && cuda_dev.deviance[0] > 1e34,
            "CUDA top-binade exp(88.5f) should stay finite, got {}",
            cuda_dev.deviance[0]
        );
    }
}

#[test]
fn setting_index_truncation_and_zero_toy_batches_are_handled_safely() {
    // Regression test for M3 (`1usize << 32` setting index truncation) and M4/M5 (empty 0-toy evaluation/fit).
    let metric = metric();
    let (lower, upper) = ([0.0; PARAMETERS], [9.0; PARAMETERS]);
    let settings = [FitSetting {
        lower: &lower,
        upper: &upper,
        metric: &metric,
    }];
    let truncated_setting = 1usize << 32;
    let next_fit = |_: usize, ends: &[FitEnd]| {
        ends.is_empty().then(|| NextFit {
            setting: truncated_setting,
            start: NOMINAL.to_vec(),
        })
    };
    for fitter in available_fitters() {
        let err = fitter
            .fit(&FitBatch {
                data: &data(1),
                settings: &settings,
                next_fit: &next_fit,
                tolerance: 1e-6,
                max_evaluations: 10,
            })
            .unwrap_err();
        assert!(matches!(err, GpuError::InvalidPlan(_)), "{err:?}");

        let empty = ToyData::default();
        let empty_eval = fitter.evaluate(&empty, &[]).unwrap();
        assert!(empty_eval.deviance.is_empty() && empty_eval.gradient.is_empty());
    }
}
