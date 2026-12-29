//! Physics models, shapes, transfer factors and simplified likelihoods.

use hep_combine::datacard;
use hep_combine::model::Model;
use hep_combine::physics_model::{apply_physics_model, PhysicsModelSpec, PhysicsModelSummary};

/// A counting card with one bin, a background and these signal processes at rate 1.
fn counting_model(signals: &[&str]) -> Model {
    let n = signals.len();
    let ids: Vec<String> = (0..n).map(|i| format!("-{i}")).collect();
    let text = format!(
        "imax 1\njmax {n}\nkmax 0\nbin ch\nobservation 10\nbin{}\nprocess {} bkg\nprocess {} 1\nrate{} 5\n",
        " ch".repeat(n + 1),
        signals.join(" "),
        ids.join(" "),
        " 1".repeat(n),
    );
    let card = datacard::parse("card.txt", &text).unwrap();
    Model::new(&card, None).unwrap()
}

fn apply(model: &mut Model, name: &str, options: &[&str]) -> Result<PhysicsModelSummary, String> {
    let options = options.iter().map(|o| o.to_string()).collect();
    apply_physics_model(model, &PhysicsModelSpec::new(name, options))
}

/// The error of a physics model that must refuse its options; the model keeps finite parameters.
fn refused(signals: &[&str], name: &str, options: &[&str]) -> String {
    let mut model = counting_model(signals);
    let error = apply(&mut model, name, options).expect_err(name);
    assert!(
        model.initial.iter().all(|v| v.is_finite()),
        "{name}: {error}"
    );
    error
}

#[test]
fn physics_model_options_refuse_nan() {
    for (signal, name, option) in [
        ("ggH_hgg", "cVcF", "higgsMassRange=nan,130"),
        ("ggH_hgg", "cVcF", "mass=nan"),
        ("ggH_hgg", "rVrF", "RVRange=0,nan"),
        (
            "ggH_hgg",
            "floatingHiggsMass",
            "signalStrengthMode=fixed,nan",
        ),
        ("ggH_hgg", "multiSignalModel", "map=.*/ggH.*:x[nan,0,1]"),
        ("ggHH_box", "HHModel", "fix=kl=NaN"),
        ("ggHH_a", "HHModel", "ggF_samples=ggHH_a:0,nan"),
        ("sig", "interferenceModel", "samples=.*a:nan,.*b:1,.*c:5"),
    ] {
        let error = refused(&[signal], name, &[option]);
        assert!(
            error.to_lowercase().contains("nan"),
            "{name} {option}: {error}"
        );
    }
}

#[test]
fn hh_samples_at_huge_couplings_are_refused() {
    let signals = ["ggHH_a", "ggHH_b", "ggHH_c"];
    for kl in ["inf", "1e90", "1e200"] {
        let samples = format!("ggF_samples=ggHH_a:0,1;ggHH_b:1,1;ggHH_c:{kl},1");
        let error = refused(&signals, "HHModel", &[&samples]);
        assert!(error.contains("infinite or too large"), "{error}");
    }
}
