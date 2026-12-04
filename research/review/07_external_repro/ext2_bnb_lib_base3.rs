fn build_3cat_3pdf_model() -> DiscreteModel {
    let mut rng = Rng::new(20260707);
    let (lo, hi) = (105.0_f64, 160.0_f64);

    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 1.0, (-3.0, 8.0)).unwrap();
    let lumi_idx = base.add_param("lumi", 0.0, (-5.0, 5.0)).unwrap();
    base.add_gaussian_constraint(lumi_idx, 0.0, 1.0).unwrap();

    let mut slots = Vec::new();
    // Category 0: pure exponential truth (Exp wins!)
    // Category 1: curved two-exp mixture (Bern2 or Pow wins!)
    // Category 2: pure power-law truth x^-5 (Pow wins!)
    for cat in 0..3 {
        let mut ev = Vec::with_capacity(260);
        // Signal events
        for _ in 0..25 {
            loop {
                let v = rng.normal(125.0, 1.8);
                if (lo..=hi).contains(&v) {
                    ev.push(v);
                    break;
                }
            }
        }
        // Distinct category background distributions
        match cat {
            0 => {
                let lam = -0.032_f64;
                let (ea, eb) = ((lam * lo).exp(), (lam * hi).exp());
                for _ in 0..235 {
                    let u = rng.uniform();
                    ev.push((ea + u * (eb - ea)).ln() / lam);
                }
            }
            1 => {
                // Strong upward-curving turn-on near 105 -> Bernstein(2) shines cleanly!
                let mut cnt = 0usize;
                while cnt < 235 {
                    let x = lo + rng.uniform() * (hi - lo);
                    let t = (x - lo) / (hi - lo);
                    // Peak in the middle (non-monotonic!) so Exp and PowerLaw fit poorly while Bern2 fits exactly!
                    let g = 0.2 * (1.0 - t).powi(2) + 2.0 * 2.0 * t * (1.0 - t) + 0.1 * t * t;
                    if rng.uniform() * 1.3 <= g {
                        ev.push(x);
                        cnt += 1;
                    }
                }
            }
            _ => {
                // Pure power law x^-5.5
                let a = -5.5_f64;
                let (pa, pb) = (lo.powf(a + 1.0), hi.powf(a + 1.0));
                for _ in 0..235 {
                    let u = rng.uniform();
                    ev.push((pa + u * (pb - pa)).powf(1.0 / (a + 1.0)));
                }
            }
        }

        let nbkg_idx = base
            .add_param(format!("nbkg_c{cat}"), 235.0, (1.0, 2000.0))
            .unwrap();
        let lam_idx = base
            .add_param(format!("lam_c{cat}"), -0.03, (-0.5, 0.2))
            .unwrap();
        let c0_idx = base.add_constant_param(format!("c0_c{cat}"), 1.0).unwrap();
        let c1_idx = base
            .add_param(format!("c1_c{cat}"), 0.8, (0.001, 20.0))
            .unwrap();
        let c2_idx = base
            .add_param(format!("c2_c{cat}"), 0.3, (0.001, 20.0))
            .unwrap();
        let alpha_idx = base
            .add_param(format!("alpha_c{cat}"), -4.0, (-15.0, 5.0))
            .unwrap();

        let sig_pdf = Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(125.0),
            sigma: ParamRef::Const(1.8),
        });
        let bkg_exp = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(lam_idx),
        });
        let bkg_bern2 = Pdf::Bernstein(Bernstein {
            obs_idx: 0,
            x_min: lo,
            x_max: hi,
            coeffs: vec![
                ParamRef::Param(c0_idx),
                ParamRef::Param(c1_idx),
                ParamRef::Param(c2_idx),
            ],
            squared_coeffs: false,
        });
        let bkg_pow = Pdf::PowerLaw(PowerLaw {
            obs_idx: 0,
            alpha: ParamRef::Param(alpha_idx),
        });

        let sig_yield =
            ParamRef::from_expr_str("22.0 * @0 * exp(0.025 * @1)", vec![r_idx, lumi_idx]).unwrap();
        let ds = UnbinnedDataset::from_1d(format!("mgg_c{cat}"), ev).unwrap();

        base.add_channel(ParametricChannel::Unbinned {
            name: format!("cat{cat}"),
            observables: vec![format!("mgg_c{cat}")],
            domain: vec![(lo, hi)],
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: sig_pdf,
                    yield_ref: sig_yield,
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: bkg_exp.clone(),
                    yield_ref: ParamRef::Param(nbkg_idx),
                    is_signal: false,
                },
            ],
            data: ds,
            masked: false,
            extended: true,
        })
        .unwrap();

        slots.push(DiscreteSlot::new(
            format!("pdfindex_c{cat}"),
            cat,
            1,
            vec![
                DiscreteCandidate::new("exp", bkg_exp),
                DiscreteCandidate::new("bern2", bkg_bern2),
                DiscreteCandidate::new("pow", bkg_pow),
            ],
        ));
    }

    DiscreteModel::new(base, slots).unwrap()
}
