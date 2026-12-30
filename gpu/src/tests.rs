//! The devices against each other, on a small likelihood that has everything a [`FlatModel`] can have.

use crate::packed::{interleaved, whole_groups, Layout, HISTORY, LANES, TOYS_PER_GROUP};
use crate::plan::{bin_flag, template_flag, NO_TEMPLATE};
use crate::{
    driver, host_build, open, reference, DeviceKind, EnsembleFitter, Evaluations, FitBatch,
    FitBatchEnd, FitEnd, FitSetting, FlatMetric, FlatModel, GpuError, NextFit, Probe, ToyData,
    KERNEL_SOURCE,
};

const PARAMETERS: usize = 6;
/// The signal strength.
const POI: usize = 0;
/// The parameter that all fits hold.
const HELD: usize = 5;
const NOMINAL: [f64; PARAMETERS] = [1.0, 0.0, 0.0, 1.0, 50.0, 0.7];
const LOWER: [f64; PARAMETERS] = [0.0, -7.0, -7.0, 0.0, 0.0, NOMINAL[HELD]];
const UPPER: [f64; PARAMETERS] = [10.0, 7.0, 7.0, 5.0, 200.0, NOMINAL[HELD]];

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
    let hold_poi = |mut range: [f64; PARAMETERS]| {
        range[POI] = 2.0;
        range
    };
    let (held_lower, held_upper) = (hold_poi(LOWER), hold_poi(UPPER));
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
                lower: &LOWER,
                upper: &UPPER,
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

/// One fit of every toy from `start`.
fn fit_once(
    fitter: &dyn EnsembleFitter,
    toys: usize,
    start: [f64; PARAMETERS],
    max_evaluations: u32,
) -> FitBatchEnd {
    let next_fit = |_: usize, ends: &[FitEnd]| {
        ends.is_empty().then(|| NextFit {
            setting: 0,
            start: start.to_vec(),
        })
    };
    let batch = FitBatch {
        data: &data(toys),
        settings: &[FitSetting {
            lower: &LOWER,
            upper: &UPPER,
            metric: &metric(),
        }],
        next_fit: &next_fit,
        tolerance: 1e-9,
        max_evaluations,
    };
    fitter.fit(&batch).unwrap()
}

/// Every way to fit `model` on this machine: the reference implementation, the GPU if there is one, and the CUDA
/// kernels in both precisions if there is a C++ compiler.
fn fitters_of(model: &FlatModel) -> Vec<Box<dyn EnsembleFitter>> {
    let nothing = ToyData::default();
    let probe = Probe {
        data: &nothing,
        points: &[],
        deviance: &[],
        gradient: &[],
        deviance_tolerance: &[],
        gradient_tolerance: &[],
    };
    let reference = open(DeviceKind::Reference).unwrap();
    let mut fitters = vec![reference.prepare(model, &probe).unwrap()];
    match open(DeviceKind::native_gpu()) {
        Ok(gpu) => {
            let info = gpu.info();
            eprintln!("testing {} in {} bits", info.name, info.precision_bits);
            fitters.push(gpu.prepare(model, &probe).unwrap());
        }
        Err(GpuError::Unavailable(why)) => eprintln!("without a GPU: {why}"),
        Err(other) => panic!("{other}"),
    }
    if let Some(single) = host_build::fitter::<f32>(model) {
        fitters.push(Box::new(single));
    }
    if let Some(double) = host_build::fitter::<f64>(model) {
        fitters.push(Box::new(double));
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
    for (name, value) in [
        ("TOYS_PER_GROUP", TOYS_PER_GROUP as u32),
        ("LANES", LANES as u32),
        ("HISTORY", HISTORY as u32),
        ("NO_TEMPLATE", NO_TEMPLATE),
        // the first of the two values, that in single precision
        ("EXPONENTIAL_TERMS", reference::EXPONENTIAL_TERMS),
        ("DEVIANCE_TERMS", reference::DEVIANCE_TERMS),
    ] {
        let define = format!("#define {name}");
        assert_eq!(constant_in_kernel(&define, " "), value, "{name}");
    }
    for (name, value) in [
        ("BIN_IS_MASKED", bin_flag::IS_MASKED),
        ("BIN_HAS_SHIFT", bin_flag::HAS_SHIFT),
        ("BIN_SHIFT_IS_FROZEN", bin_flag::SHIFT_IS_FROZEN),
        ("TEMPLATE_IS_LOG", template_flag::IS_LOG),
        ("TEMPLATE_IS_DENSITY", template_flag::IS_DENSITY),
        ("FIT_STARTS", driver::FIT_STARTS),
        ("FIT_CONVERGED", driver::FIT_CONVERGED),
        ("FIT_STALLED", driver::FIT_STALLED),
        ("FIT_FAILED", driver::FIT_FAILED),
    ] {
        assert_eq!(constant_in_kernel(name, " = "), value, "{name}");
    }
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

#[test]
fn a_device_gets_whole_groups_of_toys() {
    assert_eq!([0, 31, 32, 100].map(whole_groups), [1, 1, 32, 96]);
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
        let results = fitters_of(&model())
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
    // the index of a setting has 32 bits on a device
    assert!(fits(1 << 32, start.clone(), &[good], 1e-6, 50)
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
    let mut fitters = fitters_of(&model());
    // differences of likelihoods need double precision
    fitters.retain(|fitter| fitter.info().precision_bits == 64);
    for fitter in fitters {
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
    let evaluated: Vec<Evaluations> = fitters_of(&model())
        .iter()
        .map(|fitter| fitter.evaluate(&data, &points).unwrap())
        .collect();
    for found in &evaluated {
        assert!(difference(&evaluated[0], found) < 2e-5);
    }
}

#[test]
fn all_devices_find_the_same_minima() {
    let toys = 100;
    let sigmas = metric().inverse_poi_free;
    let found: Vec<FitBatchEnd> = fitters_of(&model())
        .iter()
        .map(|fitter| fit_twice(fitter.as_ref(), toys))
        .collect();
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
    for fitter in fitters_of(&model()) {
        for fits in fit_once(fitter.as_ref(), 7, NOMINAL, 3).toys {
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
    let expected = fitters_of(&model())[0].evaluate(&data, &points).unwrap();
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
fn a_batch_without_toys_has_no_results() {
    for fitter in fitters_of(&model()) {
        let evaluated = fitter.evaluate(&ToyData::default(), &[]).unwrap();
        assert_eq!(evaluated, Evaluations::default());
        assert!(fit_once(fitter.as_ref(), 0, NOMINAL, 50).toys.is_empty());
    }
}

// ---- where numbers get large ----

/// Where the exponent of group 4 is 720: its factor is infinite in both precisions.
const OVERFLOW: [f64; PARAMETERS] = [1.0, 0.0, 0.0, 1.0, 50.0, 3600.0];

#[test]
fn the_likelihood_is_exact_for_a_yield_far_above_the_count() {
    // 1e7 expected and 40 observed: 1 - n / mu is 1 to rounding
    let point = [250_000.0, 0.0, 0.0, 1.0, 50.0, 0.7];
    let deviance: Vec<f64> = fitters_of(&model())
        .iter()
        .map(|fitter| fitter.evaluate(&data(1), &point).unwrap().deviance[0])
        .collect();
    // the last one has double precision if there is a C++ compiler
    let expected = deviance[deviance.len() - 1];
    assert!(expected > 1e6);
    for found in deviance {
        assert!((found / expected - 1.0).abs() < 1e-5, "{found}, {expected}");
    }
}

#[test]
fn the_likelihood_is_infinite_where_the_data_are_impossible() {
    let without_yields = [0.0, 0.0, 0.0, 0.0, 0.0, 0.7];
    for fitter in fitters_of(&model()) {
        for point in [without_yields, OVERFLOW] {
            let found = fitter.evaluate(&data(1), &point).unwrap();
            assert_eq!(found.deviance, [f64::INFINITY], "{point:?}");
        }
        // and no fit that starts there claims to have found a minimum
        let end = fit_once(fitter.as_ref(), 1, without_yields, 20);
        assert!(!end.toys[0][0].converged);
    }
}

#[test]
fn an_empty_cell_with_an_infinite_factor_has_no_likelihood() {
    use bin_flag::{HAS_SHIFT, IS_MASKED};
    // only the first bin of the second channel is in the likelihood, and its cell in group 4 is empty
    for flags in [0, HAS_SHIFT] {
        let mut model = model();
        model.cell_yield[21] = 0.0;
        model.bin_flags[6..].copy_from_slice(&[flags, IS_MASKED, IS_MASKED]);
        for fitter in fitters_of(&model) {
            let found = fitter.evaluate(&data(1), &OVERFLOW).unwrap();
            assert_eq!(found.deviance, [f64::INFINITY]);
        }
    }
}

#[test]
fn a_masked_channel_may_overflow() {
    let mut model = model();
    for flags in &mut model.bin_flags[6..] {
        *flags |= bin_flag::IS_MASKED;
    }
    for fitter in fitters_of(&model) {
        let expected = fitter.evaluate(&data(1), &NOMINAL).unwrap();
        assert!(expected.deviance[0].is_finite());
        // parameter 5 only changes that channel
        assert_eq!(fitter.evaluate(&data(1), &OVERFLOW).unwrap(), expected);
    }
}

#[test]
fn a_factor_just_below_the_largest_number_is_finite() {
    let mut model = model();
    // so small that the yields do not overflow either
    model.cell_yield.iter_mut().for_each(|cell| *cell *= 1e-4);
    model.cell_variance.fill(0.0);
    for fitter in fitters_of(&model) {
        // a factor of exp(88.5) = 2.7e38 or exp(709.5) = 1.4e308, both more than half the largest number
        let (exponent, least) = match fitter.info().precision_bits {
            32 => (88.5, 1e34),
            _ => (709.5, 1e304),
        };
        let mut point = NOMINAL;
        point[HELD] = exponent / 0.2;
        let deviance = fitter.evaluate(&data(1), &point).unwrap().deviance[0];
        assert!(deviance.is_finite() && deviance > least, "{deviance}");
    }
}
