//! The [`ParametricModel`] as a [`ProfileableLikelihood`].

use super::{append_fixed, Likelihood, ProfileFit, ProfileableLikelihood};
use crate::error::{EngineError, EngineResult};
use crate::parametric::{
    fit_parametric_with, generate_asimov_parametric, generate_asimov_parametric_at,
    ParametricFitOptions, ParametricModel,
};

impl Likelihood for ParametricModel {
    fn param_names(&self) -> &[String] {
        &self.names
    }

    fn param_bounds(&self) -> &[(f64, f64)] {
        &self.bounds
    }

    fn param_initial(&self) -> &[f64] {
        &self.initial
    }

    fn primary_poi_index(&self) -> usize {
        self.pois.first().copied().unwrap_or(0)
    }

    fn primary_poi_name(&self) -> &str {
        ParametricModel::primary_poi_name(self).unwrap_or("")
    }

    fn poi_indices(&self) -> Vec<usize> {
        self.pois.clone()
    }

    fn nll(&self, params: &[f64]) -> f64 {
        ParametricModel::nll(self, params)
    }

    fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        ParametricModel::nll_and_grad(self, params)
    }

    fn validate_likelihood_typed(&self) -> EngineResult<()> {
        self.validate()
            .and_then(|()| ParametricModel::primary_poi_name(self).map(|_| ()))
            .map_err(|e| EngineError::invalid_argument("parametric", e))
    }
}

impl ProfileableLikelihood for ParametricModel {
    fn fit_free(
        &self,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        fit_profile(self, extra_fixed, start, true)
    }

    fn fit_fixed_poi(
        &self,
        poi_name: &str,
        r: f64,
        extra_fixed: &[(String, f64)],
        start: Option<&[f64]>,
    ) -> Result<ProfileFit, String> {
        let fixed = append_fixed(extra_fixed, poi_name, r);
        fit_profile(self, &fixed, start, false)
    }

    fn with_poi_bounds(&self, lower: f64, upper: f64) -> Result<Self, String> {
        let mut model = self.clone();
        let poi = model.primary_poi()?;
        model.bounds[poi] = (lower, upper);
        Ok(model)
    }

    fn generate_asimov_at(
        &self,
        mu0: f64,
        prefit: bool,
        log: &dyn Fn(&str),
    ) -> Result<Self, String> {
        if prefit {
            let nominal = self.nominal(mu0);
            for warning in self.asimov_binning_warnings(&nominal) {
                log(&warning);
            }
            return generate_asimov_parametric_at(self, &nominal);
        }
        let poi_name = ParametricModel::primary_poi_name(self)?.to_string();
        generate_asimov_parametric(self, &[(poi_name, mu0)], log)
    }

    fn widen_upper_bound_for_limits(&self) -> bool {
        true
    }
}

fn fit_profile(
    model: &ParametricModel,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    compute_covariance: bool,
) -> Result<ProfileFit, String> {
    let options = ParametricFitOptions {
        compute_covariance,
        ..ParametricFitOptions::default()
    };
    let result = fit_parametric_with(model, fixed, start, &options, &crate::quiet)?;
    Ok(ProfileFit::from_fit(result))
}
