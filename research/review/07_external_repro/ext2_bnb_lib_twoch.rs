//! Reviewer b3bnb: TwoCh scenario builder copied from ext_b3a_audit.rs:893-1141 (made pub).
#![allow(dead_code)]
use combine_fit::discrete::{DiscreteCandidate, DiscreteModel, DiscreteSlot};
use combine_fit::parametric::{BinnedParametricData, ParamComponent, ParametricChannel, ParametricModel};
use combine_fit::pdfs::{Bernstein, Exponential, Gaussian, ParamRef, Pdf, PowerLaw};
#[derive(Clone, Debug)]
pub struct TwoCh {
    pub lo: f64,
    pub hi: f64,
    pub nbins: usize,
    pub mh_float: bool,
    pub mh_init: f64,
    pub mh_lo: f64,
    pub mh_hi: f64,
    pub r_init: f64,
    pub r_lo: f64,
    pub r_hi: f64,
    pub lam0: f64,
    pub alp0: f64,
    // category A: background truth = fa * exp + (1 - fa) * powerlaw, total na events
    pub na: f64,
    pub fa: f64,
    pub sa: f64,
    pub siga: f64,
    pub a_bumps: Vec<(f64, f64)>,
    // category B
    pub nb: f64,
    pub fb: f64,
    pub sb: f64,
    pub sigb: f64,
    pub b_bumps: Vec<(f64, f64)>,
    pub b_cands: usize,
    /// "none", "lnn", or "gmnN" (e.g. gmn0, gmn1, gmn2, gmn10): embedded counting channel
    pub count: String,
    /// number of independent gmN/lnN nuisances in the counting channel
    pub n_nuis: usize,
    /// number of A-type categories (A0, A1, ...), category i uses mixture fraction fa + i * dfa
    pub n_a: usize,
    pub dfa: f64,
    /// mask the embedded counting channel in the base model
    pub mask_cnt: bool,
    /// bnb track: optional Gaussian constraint width on MH (centre mh_con_mean)
    pub mh_con: f64,
    /// bnb track: if > 0, category B candidates are [Bernstein(order b_bern) (default), exp]
    pub b_bern: usize,
    pub mh_con_mean: f64,
}

impl Default for TwoCh {
    fn default() -> Self {
        Self {
            lo: 100.0,
            hi: 180.0,
            nbins: 80,
            mh_float: false,
            mh_init: 125.0,
            mh_lo: 110.0,
            mh_hi: 150.0,
            r_init: 1.0,
            r_lo: -50.0,
            r_hi: 50.0,
            lam0: -0.03,
            alp0: -4.083,
            na: 20000.0,
            fa: 0.5,
            sa: 50.0,
            siga: 2.0,
            a_bumps: Vec::new(),
            nb: 20000.0,
            fb: 1.0,
            sb: 200.0,
            sigb: 2.0,
            b_bumps: Vec::new(),
            b_cands: 2,
            count: "none".into(),
            n_nuis: 1,
            n_a: 1,
            dfa: 0.0,
            mask_cnt: false,
            mh_con: 0.0,
            b_bern: 0,
            mh_con_mean: 125.0,
        }
    }
}

pub fn parse_bumps(v: &str) -> Vec<(f64, f64)> {
    // "m1:y1,m2:y2"
    v.split(',')
        .filter(|t| !t.is_empty())
        .map(|t| {
            let mut it = t.split(':');
            let m: f64 = it.next().unwrap().parse().unwrap();
            let y: f64 = it.next().unwrap().parse().unwrap();
            (m, y)
        })
        .collect()
}

impl TwoCh {
    pub fn apply(&mut self, kv: &str) {
        let Some((k, v)) = kv.split_once('=') else {
            panic!("expected key=value, got '{kv}'");
        };
        let f = || v.parse::<f64>().unwrap_or_else(|_| panic!("bad number for {k}: {v}"));
        match k {
            "lo" => self.lo = f(),
            "hi" => self.hi = f(),
            "nbins" => self.nbins = v.parse().unwrap(),
            "mh_float" => self.mh_float = v == "1" || v == "true",
            "mh_init" => self.mh_init = f(),
            "mh_lo" => self.mh_lo = f(),
            "mh_hi" => self.mh_hi = f(),
            "r_init" => self.r_init = f(),
            "r_lo" => self.r_lo = f(),
            "r_hi" => self.r_hi = f(),
            "lam0" => self.lam0 = f(),
            "alp0" => self.alp0 = f(),
            "na" => self.na = f(),
            "fa" => self.fa = f(),
            "sa" => self.sa = f(),
            "siga" => self.siga = f(),
            "a_bumps" => self.a_bumps = parse_bumps(v),
            "nb" => self.nb = f(),
            "fb" => self.fb = f(),
            "sb" => self.sb = f(),
            "sigb" => self.sigb = f(),
            "b_bumps" => self.b_bumps = parse_bumps(v),
            "b_cands" => self.b_cands = v.parse().unwrap(),
            "count" => self.count = v.to_string(),
            "n_nuis" => self.n_nuis = v.parse().unwrap(),
            "n_a" => self.n_a = v.parse().unwrap(),
            "dfa" => self.dfa = f(),
            "mask_cnt" => self.mask_cnt = v == "1" || v == "true",
            "mh_con" => self.mh_con = f(),
            "b_bern" => self.b_bern = v.parse().unwrap(),
            "mh_con_mean" => self.mh_con_mean = f(),
            other => panic!("unknown key '{other}'"),
        }
    }

    pub fn edges(&self) -> Vec<f64> {
        (0..=self.nbins)
            .map(|i| self.lo + (self.hi - self.lo) * (i as f64) / (self.nbins as f64))
            .collect()
    }

    /// Asimov-style expected counts: n_bkg * [f * exp + (1 - f) * pow] + sum of Gaussian bumps.
    pub fn counts(&self, n_bkg: f64, f_exp: f64, sigma: f64, bumps: &[(f64, f64)]) -> Vec<f64> {
        let edges = self.edges();
        let e = Pdf::Exponential(Exponential { obs_idx: 0, lambda: ParamRef::Const(self.lam0) });
        let p = Pdf::PowerLaw(PowerLaw { obs_idx: 0, alpha: ParamRef::Const(self.alp0) });
        let (pe, _) = e.bin_integrals_and_grad(&edges, &[]).unwrap();
        let (pp, _) = p.bin_integrals_and_grad(&edges, &[]).unwrap();
        let mut c: Vec<f64> = (0..self.nbins)
            .map(|b| n_bkg * (f_exp * pe[b] + (1.0 - f_exp) * pp[b]))
            .collect();
        for &(m, y) in bumps {
            let g = Pdf::Gaussian(Gaussian { obs_idx: 0, mean: ParamRef::Const(m), sigma: ParamRef::Const(sigma) });
            let (pg, _) = g.bin_integrals_and_grad(&edges, &[]).unwrap();
            for b in 0..self.nbins {
                c[b] += y * pg[b];
            }
        }
        c
    }

    pub fn build(&self) -> DiscreteModel {
        let edges = self.edges();
        let mut base = ParametricModel::new();
        let r_idx = base.add_poi("r", self.r_init, (self.r_lo, self.r_hi)).unwrap();
        let mean_ref = if self.mh_float {
            let mh = base.add_param("MH", self.mh_init, (self.mh_lo, self.mh_hi)).unwrap();
            if self.mh_con > 0.0 {
                base.add_gaussian_constraint(mh, self.mh_con_mean, self.mh_con).unwrap();
            }
            ParamRef::Param(mh)
        } else {
            ParamRef::Const(self.mh_init)
        };
        let mut slots = Vec::new();
        let mut cats: Vec<(String, f64, f64, f64, f64, &Vec<(f64, f64)>, usize)> = Vec::new();
        for i in 0..self.n_a.max(1) {
            let tag = if self.n_a <= 1 { "A".to_string() } else { format!("A{i}") };
            cats.push((tag, self.na, self.fa + (i as f64) * self.dfa, self.sa, self.siga, &self.a_bumps, 2usize));
        }
        cats.push(("B".to_string(), self.nb, self.fb, self.sb, self.sigb, &self.b_bumps, self.b_cands));
        for (ci, (tag, n, f_exp, s, sigma, bumps, n_cands)) in cats.into_iter().enumerate() {
            let counts = self.counts(n, f_exp, sigma, bumps);
            let nb_idx = base.add_param(format!("nbkg_{tag}"), n, (1.0, 20.0 * n)).unwrap();
            let lam_idx = base.add_param(format!("lam_{tag}"), self.lam0, (-0.5, -1e-4)).unwrap();
            let alp_idx = base.add_param(format!("alp_{tag}"), self.alp0, (-30.0, -0.05)).unwrap();
            let sig_pdf = Pdf::Gaussian(Gaussian { obs_idx: 0, mean: mean_ref.clone(), sigma: ParamRef::Const(sigma) });
            let exp_pdf = Pdf::Exponential(Exponential { obs_idx: 0, lambda: ParamRef::Param(lam_idx) });
            let pow_pdf = Pdf::PowerLaw(PowerLaw { obs_idx: 0, alpha: ParamRef::Param(alp_idx) });
            let sig_yield = ParamRef::from_expr_str(&format!("{s} * @0"), vec![r_idx]).unwrap();
            let data = BinnedParametricData::new(format!("m_{tag}"), edges.clone(), counts).unwrap();
            base.add_channel(ParametricChannel::BinnedParametric {
                name: format!("cat{tag}"),
                observable: format!("m_{tag}"),
                bin_edges: edges.clone(),
                components: vec![
                    ParamComponent { name: "sig".into(), pdf: sig_pdf, yield_ref: sig_yield, is_signal: true },
                    ParamComponent { name: "bkg".into(), pdf: exp_pdf.clone(), yield_ref: ParamRef::Param(nb_idx), is_signal: false },
                ],
                data,
                masked: false,
            })
            .unwrap();
            let mut cands = vec![DiscreteCandidate::new("exp", exp_pdf.clone())];
            if n_cands >= 2 {
                cands.push(DiscreteCandidate::new("pow", pow_pdf));
            }
            if tag == "B" && self.b_bern > 0 {
                let c0 = base.add_constant_param("bb0", 1.0).unwrap();
                let mut coeffs = vec![ParamRef::Param(c0)];
                for j in 1..=self.b_bern {
                    let ci = base.add_param(format!("bb{j}"), 1.0, (0.0, 50.0)).unwrap();
                    coeffs.push(ParamRef::Param(ci));
                }
                let bern = Pdf::Bernstein(Bernstein { obs_idx: 0, x_min: self.lo, x_max: self.hi, coeffs, squared_coeffs: false });
                cands = vec![DiscreteCandidate::new(format!("bern{}", self.b_bern), bern), DiscreteCandidate::new("exp", exp_pdf)];
            }
            if let Some(ParametricChannel::BinnedParametric { components, .. }) = base.channels.get_mut(ci) {
                components[1].pdf = cands[0].pdf.clone();
            }
            slots.push(DiscreteSlot::new(format!("pdfindex_{tag}"), ci, 1, cands));
        }

        if self.count != "none" {
            // Counting channel embedded exactly as workspace/compile.rs:4380-4390 does for hybrid
            // datacards: datacard::parse -> Model::new -> ParametricModel::add_binned_template.
            let n = self.n_nuis.max(1);
            let mut bins = String::new();
            let mut procs = String::new();
            let mut pids = String::new();
            let mut rates = String::new();
            let mut nuis = String::new();
            let gm: Option<u32> = self.count.strip_prefix("gmn").map(|t| t.parse().unwrap());
            let alpha = 0.6_f64;
            for j in 0..n {
                bins += " cnt";
                procs += &format!(" fake{j}");
                pids += &format!(" {}", j + 2);
                let rate = match gm {
                    Some(k) => alpha * k as f64,
                    None => alpha,
                };
                rates += &format!(" {rate}");
            }
            for j in 0..n {
                let mut cols = String::from(" - -");
                for i in 0..n {
                    if i == j {
                        cols += &match gm {
                            Some(_) => format!(" {alpha}"),
                            None => " 1.5".to_string(),
                        };
                    } else {
                        cols += " -";
                    }
                }
                nuis += &match gm {
                    Some(k) => format!("fake_stat{j} gmN {k}{cols}\n"),
                    None => format!("fake_stat{j} lnN{cols}\n"),
                };
            }
            let card_text = format!(
                "imax 1\njmax {}\nkmax {}\nbin cnt\nobservation 4\nbin cnt cnt{bins}\nprocess sig zz{procs}\nprocess 0 1{pids}\nrate 0.5 3.0{rates}\n{nuis}",
                n + 1,
                n
            );
            let card = combine_fit::datacard::parse("ext_b3a_cnt.txt", &card_text).unwrap();
            let cnt_model = combine_fit::model::Model::new(&card, None).unwrap();
            base.add_binned_template("cnt", cnt_model).unwrap();
            if self.mask_cnt {
                assert!(base.set_channel_masked("cnt", true));
            }
        }
        DiscreteModel::new(base, slots).unwrap()
    }
}
