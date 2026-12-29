//! Wave 6B (`v2.0.0-rc2`) Public API, SemVer Freeze, Error Typing, Panic-Freedom & CoW Tests.
//!
//! Covers:
//! - `REV-07`: SemVer public surface freeze, `#[doc(hidden)]` on internal modules and escape
//!   hatches, and `#[non_exhaustive]` on stable enums and growing structs.
//! - `REV-08` & `REV-41`: Typed `EngineResult` kernel APIs, removal of `From<String>` /
//!   `From<&str>` and public `CombineError::classify`, and zero substring misclassification by
//!   user-chosen parameter names (`rs_error_classify`).
//! - `REV-42`: Deletion of `impl DerefMut for Model`, private `Model::structure`, zero
//!   `hep_root`/`regex` dependency leaks in `pub` items, and O(1) `Arc` structure sharing
//!   (`rs_cow_clone`).
//! - `REV-55`: Zero panics across adversarial datacards in `stats::Profile::new`,
//!   `stats::asimov_background`, `Model::index`, `Model::with_value`, and
//!   `Model::try_with_poi_bounds` (`rs_legacy_panics`).
//! - `REV-10`: `api::signal_grid` `autoMCStats` (`include_signal && threshold > 0`) refusal.
//! - `REV-43`: Python packaging metadata, `__all__`, and `.pyi` stub parity checks.

use std::collections::BTreeSet;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

use hep_combine::api::{self, BinnedModel, HybridConfig, SignalGridOptions, SignalPointSpec};
use hep_combine::error::{CombineError, EngineError, EngineResult};
use hep_combine::likelihood::{AsymptoticValidityOptions, ProfileCache};
use hep_combine::stats::{asimov_background, asimov_fitted, Profile};
use hep_combine::{Datacard, Model};

// ============================================================================
// 1. Ported `rs_error_classify.rs` (`REV-08`, `REV-41`)
// ============================================================================

fn card_dup(name: &str) -> String {
    format!(
        "imax 1\njmax 1\nkmax *\n---\nbin a\nobservation 12\n---\nbin a a\nprocess s b\nprocess 0 1\nrate 4 9\n---\n\
         {name} lnN 1.05 1.05\n{name} rateParam a b 1.0 [0,5]\n"
    )
}

fn card_formula_arg(name: &str) -> String {
    format!(
        "imax 1\njmax 1\nkmax *\n---\nbin a\nobservation 12\n---\nbin a a\nprocess s b\nprocess 0 1\nrate 4 9\n---\n\
         lumi lnN 1.05 1.05\nscale rateParam a b (1+@0) {name}\n"
    )
}

fn kind_of(text: &str) -> String {
    match BinnedModel::from_text("card.txt", text) {
        Ok(_) => "ok".into(),
        Err(e) => e.kind().to_string(),
    }
}

#[test]
fn rev41_same_error_yields_identical_schema_kind_regardless_of_identifier() {
    let mut dup_kinds = Vec::new();
    for name in ["lumi", "unsupported", "nan", "rooworkspace"] {
        let k = kind_of(&card_dup(name));
        assert_eq!(
            k, "schema",
            "duplicate nuisance '{name}' must yield CombineError::Schema, got '{k}'"
        );
        dup_kinds.push(k);
    }

    let mut arg_kinds = Vec::new();
    for name in ["jes", "unsupported", "nan", "rooworkspace"] {
        let k = kind_of(&card_formula_arg(name));
        assert_eq!(
            k, "schema",
            "unknown formula arg '{name}' must yield CombineError::Schema, got '{k}'"
        );
        arg_kinds.push(k);
    }

    let distinct_dup: BTreeSet<_> = dup_kinds.into_iter().collect();
    let distinct_arg: BTreeSet<_> = arg_kinds.into_iter().collect();
    assert_eq!(distinct_dup.len(), 1);
    assert_eq!(distinct_arg.len(), 1);

    let m = BinnedModel::from_text(
        "c.txt",
        "imax 1\njmax 1\nkmax *\n---\nbin a\nobservation 12\n---\nbin a a\nprocess s b\nprocess 0 1\nrate 4 9\n---\nlumi lnN 1.05 1.05\ncr gmN 40 - 0.225\n",
    )
    .expect("valid gmN card");

    // HybridNew inverted search range -> CombineError::Schema (Python ValueError)
    let e_hyb = api::hybrid_limits(
        &m,
        &HybridConfig::default()
            .with_toys_per_point(5)
            .with_r_min(9.0)
            .with_r_max(1.0),
    )
    .expect_err("r_min > r_max must fail");
    assert!(
        matches!(e_hyb, CombineError::Schema(_)),
        "invalid range must be Schema, got {e_hyb:?}"
    );

    // AsymptoticValidity NaN CL -> CombineError::Schema (Python ValueError)
    let av_opts = AsymptoticValidityOptions::default().with_cl(f64::NAN);
    let e_av = api::assess_asymptotic_validity(&m, &av_opts).expect_err("cl=NaN must fail");
    assert!(
        matches!(e_av, CombineError::Schema(_)),
        "cl=NaN must be Schema, got {e_av:?}"
    );

    // pyhf export with gmN -> CombineError::Unsupported (Python NotImplementedError)
    let e_pyhf = api::export_pyhf(&m).expect_err("gmN pyhf export must refuse");
    assert!(
        matches!(e_pyhf, CombineError::Unsupported(_)),
        "gmN pyhf refusal must be Unsupported, got {e_pyhf:?}"
    );

    // fit_poi_gradient with adversarial unknown POI name -> CombineError::UnknownName (Python ValueError)
    for bad_poi in ["unsupported", "nan", "rooworkspace"] {
        let e_grad = api::fit_poi_gradient(&m, Some(bad_poi)).expect_err("unknown POI must fail");
        assert!(
            matches!(e_grad, CombineError::UnknownName { .. }),
            "unknown POI '{bad_poi}' must be UnknownName, got {e_grad:?}"
        );
    }
}

#[test]
fn rev08_kernel_root_apis_return_typed_engine_result() {
    // Compile-time & runtime verification that crate-root / kernel APIs return EngineResult<T>.
    let missing: EngineResult<(Datacard, Model)> =
        hep_combine::load("/nonexistent/path/card.txt", "120", &hep_combine::quiet);
    assert!(matches!(missing, Err(EngineError::Io { .. })));

    let card = hep_combine::datacard::parse(
        "c.txt",
        "imax 1\njmax 1\nkmax *\n---\nbin a\nobservation 12\n---\nbin a a\nprocess s b\nprocess 0 1\nrate 4 9\n---\nlumi lnN 1.05 1.05\n",
    )
    .expect("parse card");
    let model: EngineResult<Model> = Model::new(&card, None);
    let model = model.expect("build model");

    let fit_err: EngineResult<hep_combine::FitResult> = hep_combine::fit(
        &model,
        &[("unsupported".into(), 1.0)],
        None,
        &hep_combine::quiet,
    );
    assert!(matches!(fit_err, Err(EngineError::InvalidArgument { .. })));

    let minima_res: EngineResult<Vec<hep_combine::Minimum>> =
        hep_combine::find_minima(&model, &[], 2, 7, 1.0, &hep_combine::quiet);
    assert!(minima_res.is_ok());

    let asimov_bg: EngineResult<Model> = asimov_background(&model, false, &hep_combine::quiet);
    assert!(asimov_bg.is_ok());

    let asimov_fit: EngineResult<(Model, hep_combine::FitResult)> = asimov_fitted(&model, 1.0);
    assert!(asimov_fit.is_ok());

    let cache: EngineResult<ProfileCache<'_, Model>> = ProfileCache::new(&model);
    assert!(cache.is_ok());
}

// ============================================================================
// 2. Ported `rs_legacy_panics.rs` (`REV-55`)
// ============================================================================

fn adversarial_card(obs: &str, rates: &str, extra: &str) -> String {
    format!(
        "imax 2\njmax 1\nkmax *\n---\nbin a b\nobservation {obs}\n---\nbin a a b b\nprocess s bk s bk\nprocess 0 1 0 1\nrate {rates}\n---\nlumi lnN 1.05 1.05 1.05 1.05\n{extra}"
    )
}

fn assert_no_panic_on_card(tag: &str, text: &str) {
    let Ok(bm) = BinnedModel::from_text("card.txt", text) else {
        return;
    };
    let model = bm.inner();

    let r_prof = catch_unwind(AssertUnwindSafe(|| {
        if let Ok(mut p) = Profile::new(model) {
            let _ = p.q(1.0);
        }
    }));
    assert!(
        r_prof.is_ok(),
        "stats::Profile::new panicked on adversarial card '{tag}'"
    );

    let r_asimov = catch_unwind(AssertUnwindSafe(|| {
        let _ = asimov_background(model, false, &hep_combine::quiet);
    }));
    assert!(
        r_asimov.is_ok(),
        "stats::asimov_background panicked on adversarial card '{tag}'"
    );
}

#[test]
fn rev55_adversarial_cards_never_panic_in_stats_or_model_apis() {
    let cases = [
        ("baseline", adversarial_card("10 20", "3 9 2 18", "")),
        (
            "signal-only bin with data",
            adversarial_card("10 20", "3 0 2 18", ""),
        ),
        (
            "all background zero",
            adversarial_card("10 20", "3 0 2 0", ""),
        ),
        ("all rates zero", adversarial_card("10 20", "0 0 0 0", "")),
        (
            "negative background",
            adversarial_card("10 20", "3 -9 2 18", ""),
        ),
        (
            "huge rate",
            adversarial_card("10 20", "3 1e308 2 1e308", ""),
        ),
        ("huge data", adversarial_card("1e300 20", "3 9 2 18", "")),
        (
            "lnN kappa 0",
            adversarial_card("10 20", "3 9 2 18", "k lnN - 0 - 0\n"),
        ),
        (
            "lnN kappa 1e300",
            adversarial_card("10 20", "3 9 2 18", "k lnN - 1e300 - 1e300\n"),
        ),
        (
            "rateParam fixed 0 on bkg",
            adversarial_card(
                "10 20",
                "3 9 2 18",
                "z rateParam * bk 0\nnuisance edit freeze z\n",
            ),
        ),
        (
            "rateParam [0,0] on bkg",
            adversarial_card("10 20", "3 9 2 18", "z rateParam * bk 0 [0,0]\n"),
        ),
        (
            "rateParam formula -> 0",
            adversarial_card("10 20", "3 9 2 18", "z rateParam * bk (@0-@0) lumi\n"),
        ),
        (
            "rateParam formula 1/0",
            adversarial_card("10 20", "3 9 2 18", "z rateParam * bk (1/(@0-@0)) lumi\n"),
        ),
        (
            "rateParam formula log(-1)",
            adversarial_card("10 20", "3 9 2 18", "z rateParam * bk log(-1+0*@0) lumi\n"),
        ),
    ];
    for (tag, text) in &cases {
        assert_no_panic_on_card(tag, text);
    }

    // Fallible Model methods return None / Err instead of panicking.
    let bm = BinnedModel::from_text("card.txt", &cases[0].1).expect("baseline card");
    let model = bm.inner();

    assert_eq!(model.index("nope"), None);
    assert!(model.index("r").is_some());

    let p = model.initial.clone();
    assert!(matches!(
        model.with_value(&p, "nope", 1.0),
        Err(EngineError::InvalidArgument { .. })
    ));
    assert!(matches!(
        model.with_value(&p, "r", 2.0),
        Ok(ref q) if (q[model.index("r").unwrap()] - 2.0).abs() < 1e-12
    ));

    assert!(matches!(
        model.try_with_poi_bounds(5.0, 1.0),
        Err(EngineError::InvalidArgument { .. })
    ));
    assert!(matches!(
        model.try_with_poi_bounds(f64::NAN, 1.0),
        Err(EngineError::InvalidArgument { .. })
    ));
}

// ============================================================================
// 3. Ported `rs_cow_clone.rs` (`REV-42`)
// ============================================================================

#[test]
fn rev42_model_clone_and_derived_helpers_preserve_o1_arc_structure_sharing() {
    let card_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/scale_500bin/card.txt");
    let (_, m) = hep_combine::load(
        card_path.to_str().expect("utf-8 path"),
        "120",
        &hep_combine::quiet,
    )
    .expect("load 500-bin scale card");

    // Plain clone is O(1) Arc refcount increment.
    let c = m.clone();
    assert!(m.shares_structure(&c));
    assert!(std::ptr::eq(m.structure(), c.structure()));

    // Derived-model helpers used by toys / limits / scans preserve Arc sharing.
    let d = m.with_data(Some(m.n_obs.clone()), None, None);
    let b = m.try_with_poi_bounds(0.0, 5.0).expect("valid bounds");
    let a = asimov_background(&m, true, &hep_combine::quiet).expect("asimov background");
    let (asimov, _) = asimov_fitted(&m, 1.0).expect("asimov fitted");

    assert!(m.shares_structure(&d), "with_data must share structure");
    assert!(
        m.shares_structure(&b),
        "try_with_poi_bounds must share structure"
    );
    assert!(
        m.shares_structure(&a),
        "asimov_background must share structure"
    );
    assert!(
        m.shares_structure(&asimov),
        "asimov_fitted must share structure"
    );

    // Explicit `structure_mut()` detaches cleanly without affecting the original model.
    let mut detached = m.clone();
    assert!(m.shares_structure(&detached));
    let orig_rate0 = m.rate[0];
    detached.structure_mut().rate[0] = orig_rate0 * 1.25;
    assert!(!m.shares_structure(&detached));
    assert!(!std::ptr::eq(m.structure(), detached.structure()));
    assert_eq!(m.rate[0], orig_rate0);
}

// ============================================================================
// 4. `REV-10`: `api::signal_grid` `autoMCStats` Guard
// ============================================================================

#[test]
fn rev10_api_signal_grid_refuses_include_signal_with_positive_threshold() {
    let mcstats_card = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/mcstats.txt");
    let (mut card, model) = hep_combine::load(
        mcstats_card.to_str().expect("utf-8 path"),
        "120",
        &hep_combine::quiet,
    )
    .expect("load mcstats card");

    // Simulate `autoMCStats 10 1` (`include_signal = true`, `threshold = 10 > 0`) on the card.
    assert!(!card.auto_mc_stats.is_empty());
    card.auto_mc_stats[0].threshold = 10.0;
    card.auto_mc_stats[0].include_signal = true;

    let bm = BinnedModel::from_parts(card, model, Some("mcstats_incsig.txt".into()), None, "120");
    let n_sig = bm.inner().is_signal.iter().filter(|&&b| b).count();
    let pt = SignalPointSpec::from_rates("m300", vec![2.0; n_sig]);
    let err = api::signal_grid(&bm, &[pt], &SignalGridOptions::default().with_blind(true))
        .expect_err("autoMCStats with include_signal=true and threshold>0 must be refused");
    assert!(
        matches!(err, CombineError::Unsupported(_)),
        "expected CombineError::Unsupported for autoMCStats include-signal=1 + threshold>0, got {err:?}"
    );
}

// ============================================================================
// 5. Static SemVer Public Surface Guard (`REV-07`, `REV-08`, `REV-41`, `REV-42`, `REV-43`, `REV-55`)
// ============================================================================

fn read_repo_file(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("failed to read {rel}: {e}"))
}

fn has_attr_before_decl(src: &str, attr: &str, decl_prefix: &str) -> bool {
    let lines: Vec<&str> = src.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        if line.trim_start().starts_with(decl_prefix) {
            // Walk up contiguous attributes / doc comments above declaration.
            let mut j = i;
            while j > 0 {
                j -= 1;
                let t = lines[j].trim();
                if t.contains(attr) {
                    return true;
                }
                if !(t.is_empty() || t.starts_with("///") || t.starts_with("#[")) {
                    break;
                }
            }
            return false;
        }
    }
    panic!("declaration `{decl_prefix}` not found");
}

#[test]
fn rev07_semver_public_surface_and_non_exhaustive_guard() {
    let lib_rs = read_repo_file("src/lib.rs");
    assert!(
        lib_rs.contains("v2.0.0 SemVer Stability Policy"),
        "src/lib.rs must document v2.0.0 SemVer Stability Policy"
    );

    // Every `pub mod` in src/lib.rs other than `api` and `error` must be `#[doc(hidden)]`.
    let lib_lines: Vec<&str> = lib_rs.lines().collect();
    let mut hidden_mod_count = 0usize;
    for (i, line) in lib_lines.iter().enumerate() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("pub mod ") {
            let mod_name = rest.trim_end_matches(';').trim();
            if mod_name == "api" || mod_name == "error" {
                continue;
            }
            let prev_has_hidden = (1..=3)
                .filter_map(|d| i.checked_sub(d))
                .any(|j| lib_lines[j].trim().contains("#[doc(hidden)]"));
            assert!(
                prev_has_hidden,
                "src/lib.rs: internal `pub mod {mod_name}` must be marked `#[doc(hidden)]`"
            );
            hidden_mod_count += 1;
        }
    }
    assert!(
        hidden_mod_count >= 45,
        "expected >= 45 #[doc(hidden)] internal modules, found {hidden_mod_count}"
    );

    // Zero `-> Result<..., String>` on `pub fn` in stable public entry files (`lib.rs`, `api.rs`, `error.rs`).
    for rel in ["src/lib.rs", "src/api.rs", "src/error.rs"] {
        let src = read_repo_file(rel);
        let non_test = src.split("#[cfg(test)]").next().unwrap_or(&src);
        let mut in_pub_fn_sig = false;
        for (idx, line) in non_test.lines().enumerate() {
            let t = line.trim();
            if t.starts_with("pub fn ") || t.starts_with("pub async fn ") {
                in_pub_fn_sig = true;
            }
            if in_pub_fn_sig {
                assert!(
                    !t.contains("Result<") || !t.contains(", String>"),
                    "{rel}:{}: stable pub fn must not return Result<_, String>: {t}",
                    idx + 1
                );
                if t.contains('{') || t.ends_with(';') {
                    in_pub_fn_sig = false;
                }
            }
        }
    }

    // `src/error.rs`: no `From<String>` / `From<&str>` for CombineError, classify is not `pub fn`.
    let error_rs = read_repo_file("src/error.rs");
    assert!(has_attr_before_decl(
        &error_rs,
        "#[non_exhaustive]",
        "pub enum EngineError"
    ));
    assert!(has_attr_before_decl(
        &error_rs,
        "#[non_exhaustive]",
        "pub enum CombineError"
    ));
    assert!(
        !error_rs.contains("impl From<String> for CombineError"),
        "impl From<String> for CombineError must remain deleted"
    );
    assert!(
        !error_rs.contains("impl From<&str> for CombineError"),
        "impl From<&str> for CombineError must remain deleted"
    );
    assert!(
        !error_rs.contains("pub fn classify("),
        "CombineError::classify must be pub(crate), not pub fn"
    );

    // `src/model.rs`: no `impl DerefMut for Model`, no `pub structure:`, no `pub fn with_poi_bounds`.
    let model_rs = read_repo_file("src/model.rs");
    assert!(
        !model_rs.contains("impl DerefMut for Model"),
        "impl DerefMut for Model must remain deleted"
    );
    assert!(
        !model_rs.contains("pub structure:"),
        "Model::structure must not be pub"
    );
    assert!(
        !model_rs.contains("pub fn with_poi_bounds("),
        "panicking Model::with_poi_bounds must remain deleted"
    );

    // `src/api.rs`: all 6 facade enums are `#[non_exhaustive]` and 4 escape hatches are `#[doc(hidden)]`.
    let api_rs = read_repo_file("src/api.rs");
    for decl in [
        "pub enum ModelRef<'a>",
        "pub enum ApiLimitRule",
        "pub enum ApiEnvelopeStrategy",
        "pub enum ApiGofAlgorithm",
        "pub enum ApiToyMode",
        "pub enum ApiTestStat",
    ] {
        assert!(
            has_attr_before_decl(&api_rs, "#[non_exhaustive]", decl),
            "src/api.rs: `{decl}` must be #[non_exhaustive]"
        );
    }
    for escape in [
        "pub fn inner(&self) -> &Model",
        "pub fn card(&self) -> &Datacard",
        "pub fn compiled(&self) -> &CompiledWorkspace",
        "pub fn graph(&self) -> &RooWorkspaceGraph",
    ] {
        assert!(
            has_attr_before_decl(&api_rs, "#[doc(hidden)]", escape),
            "src/api.rs: facade escape hatch `{escape}` must be #[doc(hidden)]"
        );
    }

    // Core & Wave-4/5 growing types must carry `#[non_exhaustive]`.
    let required_non_exhaustive: &[(&str, &str)] = &[
        ("src/signal_grid.rs", "pub enum SignalRates"),
        ("src/signal_grid.rs", "pub struct SignalPointSpec"),
        ("src/signal_grid.rs", "pub struct SignalGridOptions"),
        ("src/signal_grid.rs", "pub struct SignalGridPointResult"),
        ("src/signal_grid.rs", "pub struct SignalGridResult"),
        ("src/likelihood.rs", "pub enum AsymptoticRegime"),
        ("src/likelihood.rs", "pub struct AsymptoticValidityOptions"),
        ("src/likelihood.rs", "pub struct AsymptoticValidityScore"),
        ("src/likelihood.rs", "pub struct ToyCalibrationCheck"),
        (
            "src/differentiable.rs",
            "pub struct ExpectedSignificanceSensitivity",
        ),
        ("src/differentiable.rs", "pub struct FitSensitivity"),
        ("src/fit.rs", "pub struct FitResult"),
        ("src/fit.rs", "pub struct Minimum"),
        ("src/toys/hybrid_new.rs", "pub struct HypoTestPoint"),
        ("src/toys/hybrid_new.rs", "pub struct HybridNewOptions"),
        (
            "src/toys/hybrid_new.rs",
            "pub struct ImportanceSamplingConfig",
        ),
        ("src/multidim.rs", "pub struct MultiDimOptions"),
        ("src/multidim.rs", "pub struct TangentScanStats"),
        ("src/stats.rs", "pub struct LimitsOptions"),
        ("src/stats.rs", "pub struct SignificanceOptions"),
        ("src/discrete.rs", "pub enum ModelAveragingMethod"),
        ("src/discrete.rs", "pub enum ParameterPrior"),
        ("src/discrete.rs", "pub struct BiasStudyConfig"),
        ("src/discrete.rs", "pub struct BiasCellSummary"),
        ("src/discrete.rs", "pub struct BiasStudyResult"),
        ("src/discrete.rs", "pub enum BiasVerdict"),
        ("src/impacts.rs", "pub struct Impact"),
        ("src/impacts.rs", "pub struct Impacts"),
        ("src/impacts.rs", "pub enum ImpactApprox"),
        ("src/krylov.rs", "pub struct SchurComplement"),
    ];
    for (rel, decl) in required_non_exhaustive {
        let src = read_repo_file(rel);
        assert!(
            has_attr_before_decl(&src, "#[non_exhaustive]", decl),
            "{rel}: `{decl}` must be #[non_exhaustive]"
        );
    }

    // Zero `hep_root::` or `regex::` in `pub fn` signatures across `src/`.
    fn visit_rs(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    visit_rs(&p, out);
                } else if p.extension().is_some_and(|e| e == "rs") {
                    out.push(p);
                }
            }
        }
    }
    let mut rs_files = Vec::new();
    visit_rs(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut rs_files,
    );
    for path in rs_files {
        let src = std::fs::read_to_string(&path).expect("read src file");
        let non_test = src.split("#[cfg(test)]").next().unwrap_or(&src);
        let mut in_pub_fn = false;
        for (idx, line) in non_test.lines().enumerate() {
            let t = line.trim();
            if t.starts_with("pub fn ") {
                in_pub_fn = true;
            }
            if in_pub_fn {
                assert!(
                    !t.contains("hep_root::") && !t.contains("regex::"),
                    "{}:{}: dependency leak in pub fn signature: {t}",
                    path.display(),
                    idx + 1
                );
                if t.contains('{') || t.ends_with(';') {
                    in_pub_fn = false;
                }
            }
        }
    }

    // Python bindings packaging, `__all__`, and `.pyi` stub parity (`REV-43`).
    let pyproject = read_repo_file("bindings/python/pyproject.toml");
    assert!(
        pyproject.contains("Development Status :: 5 - Production/Stable"),
        "pyproject.toml must use Development Status :: 5 - Production/Stable"
    );
    let init_py = read_repo_file("bindings/python/python/hep_combine/__init__.py");
    let all_section = init_py
        .split("__all__")
        .nth(1)
        .expect("__all__ present in __init__.py");
    for alias in ["\"PyModel\"", "\"PyFitResult\"", "\"PyWorkspace\""] {
        assert!(
            !all_section.contains(alias),
            "redundant alias {alias} must be excluded from __all__"
        );
    }
    let init_pyi = read_repo_file("bindings/python/python/hep_combine/__init__.pyi");
    for stub_decl in [
        "def signal_grid(",
        "def expected_significance_gradient(",
        "def fit_poi_gradient(",
        "def asymptotic_validity(",
        "def load(cls, path: str, *, mass: str = \"120\")",
        "def significance(\n        self,\n        *,\n        expected: bool = False,",
    ] {
        assert!(
            init_pyi.contains(stub_decl),
            "bindings/python/python/hep_combine/__init__.pyi missing `{stub_decl}`"
        );
    }
}
