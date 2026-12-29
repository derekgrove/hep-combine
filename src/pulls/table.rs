//! The table of all nuisances' pulls (`diffNuisances.py`), as text, Markdown, LaTeX and JSON.

use serde_json::{json, Map, Value};

use super::{prior_of, FitPulls, ParameterPrior, PullConvention, PullDef, PullValue};
use crate::diagnostics::Diagnostics;
use crate::fit::FitResult;
use crate::impacts::Impacts;
use crate::model::Model;
use crate::pyfmt::g;

/// Sort key for [`PullTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PullSort {
    /// Largest `|pull|` first (under the table's active `PullDef`).
    AbsPull,
    /// Tightest constraint (smallest $\hat\sigma/\sigma_0$) first.
    Constraint,
    /// Largest `|approx_impact|` on the POI first.
    Impact,
    /// Alphabetical by parameter name.
    Name,
}

impl PullSort {
    /// Parse a sort key (`abs_pull`, `constraint`, `impact`, `name`, or Combine's `correlation`).
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "abs_pull" | "abspull" | "pull" => Ok(PullSort::AbsPull),
            "constraint" | "sigma" => Ok(PullSort::Constraint),
            "impact" | "correlation" => Ok(PullSort::Impact),
            "name" => Ok(PullSort::Name),
            other => Err(format!(
                "unknown pull sort key '{other}' (expected abs_pull, constraint, impact, or name)"
            )),
        }
    }

    /// Canonical identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            PullSort::AbsPull => "abs_pull",
            PullSort::Constraint => "constraint",
            PullSort::Impact => "impact",
            PullSort::Name => "name",
        }
    }
}

/// Pull diagnostics for one nuisance parameter across background-only and/or signal-plus-background fits.
#[derive(Debug, Clone, PartialEq)]
pub struct PullRow {
    /// Parameter name.
    pub name: String,
    /// Pre-fit value and uncertainty metadata.
    pub prior: ParameterPrior,
    /// Pulls in the background-only fit (if present).
    pub fit_b: Option<FitPulls>,
    /// Pulls in the signal-plus-background fit (if present).
    pub fit_s: Option<FitPulls>,
}

impl PullRow {
    /// Primary fit entry used for sorting and single-fit summaries (`fit_s` if available, else `fit_b`).
    pub fn primary(&self) -> Option<&FitPulls> {
        self.fit_s.as_ref().or(self.fit_b.as_ref())
    }
}

/// Complete pull comparison table (`diffNuisances.py` equivalent) with sorting and text/Markdown/LaTeX/JSON export.
#[derive(Debug, Clone, PartialEq)]
pub struct PullTable {
    /// Name of the POI used for linear correlation impacts.
    pub poi: String,
    /// Best-fit POI value (when available from `fit_s` or the single fit).
    pub poi_value: Option<f64>,
    /// Best-fit POI uncertainty $\hat\sigma_\mu$ (when available).
    pub poi_error: Option<f64>,
    /// Active pull definition for formatting and `PullSort::AbsPull`.
    pub pull_def: PullDef,
    /// Formula convention (`Exact` default vs opt-in `CombineBugCompat`, `INF-04`).
    pub convention: PullConvention,
    /// Rows, one per non-POI floating parameter.
    pub rows: Vec<PullRow>,
}

/// The best-fit value of the POI in a fit, its error, and its position among the free parameters.
struct FittedPoi {
    value: f64,
    error: f64,
    index: usize,
}

impl FittedPoi {
    fn new(fit: &FitResult, poi: &str) -> Option<Self> {
        let index = fit.names.iter().position(|name| name == poi)?;
        let variance = fit.covariance[(index, index)];
        let error = if variance.is_finite() && variance > 0.0 {
            variance.sqrt()
        } else {
            fit.errors[index]
        };
        Some(FittedPoi {
            value: fit.values[index],
            error,
            index,
        })
    }
}

impl PullTable {
    /// Build a `PullTable` from a full [`Diagnostics`] run (both `fit_b` and `fit_s`, if present)
    /// using [`PullConvention::Exact`]. When `diag.nuisance_profiles_b` / `diag.nuisance_profiles_s`
    /// are populated, uses their exact asymmetric 68% CL profile-likelihood errors automatically.
    pub fn from_diagnostics(model: &Model, diag: &Diagnostics, pull_def: PullDef) -> Self {
        Self::from_diagnostics_with_convention(model, diag, pull_def, PullConvention::Exact)
    }

    /// Like [`Self::from_diagnostics`], with an explicit [`PullConvention`] (`INF-04`).
    pub fn from_diagnostics_with_convention(
        model: &Model,
        diag: &Diagnostics,
        pull_def: PullDef,
        convention: PullConvention,
    ) -> Self {
        let background = &diag.fit_b.result;
        let signal = diag.fit_s.as_ref().map(|stage| &stage.result);
        let poi = signal.and_then(|fit| FittedPoi::new(fit, &model.poi));
        let mut rows = Vec::new();
        for (k, name) in model.names.iter().enumerate() {
            let prior = prior_of(model, k);
            let pulls = |fit: &FitResult, poi: Option<&FittedPoi>, profile: Option<(f64, f64)>| {
                let i = fit.names.iter().position(|n| n == name)?;
                Some(pulls_in_fit(fit, i, profile, prior, poi, convention))
            };
            let profile = diag.nuisance_profile_b(name);
            let fit_b = pulls(
                background,
                None,
                profile.map(|p| (p.profile_err_lo, p.profile_err_hi)),
            );
            let profile = diag.nuisance_profile_s(name);
            let profile = profile.map(|p| (p.profile_err_lo, p.profile_err_hi));
            let fit_s = signal.and_then(|fit| pulls(fit, poi.as_ref(), profile));
            if name != &model.poi && (fit_b.is_some() || fit_s.is_some()) {
                rows.push(PullRow {
                    name: name.clone(),
                    prior,
                    fit_b,
                    fit_s,
                });
            }
        }
        PullTable {
            poi: model.poi.clone(),
            poi_value: poi.as_ref().map(|poi| poi.value),
            poi_error: poi.as_ref().map(|poi| poi.error),
            pull_def,
            convention,
            rows,
        }
    }

    /// Build a `PullTable` from a single [`FitResult`] (stored in `fit_s` when the POI floats, or `fit_b` when fixed)
    /// using [`PullConvention::Exact`].
    pub fn from_fit(
        model: &Model,
        fit: &FitResult,
        pull_def: PullDef,
        poi_name: Option<&str>,
    ) -> Self {
        Self::from_fit_with_convention(model, fit, pull_def, poi_name, PullConvention::Exact)
    }

    /// Like [`Self::from_fit`], with an explicit [`PullConvention`] (`INF-04`).
    pub fn from_fit_with_convention(
        model: &Model,
        fit: &FitResult,
        pull_def: PullDef,
        poi_name: Option<&str>,
        convention: PullConvention,
    ) -> Self {
        let poi_name = poi_name.unwrap_or(&model.poi);
        let poi = FittedPoi::new(fit, poi_name);
        let mut rows = Vec::new();
        for (i, name) in fit.names.iter().enumerate() {
            let Some(k) = model.index(name).filter(|_| name != poi_name) else {
                continue;
            };
            let prior = prior_of(model, k);
            let pulls = pulls_in_fit(fit, i, None, prior, poi.as_ref(), convention);
            rows.push(PullRow {
                name: name.clone(),
                prior,
                fit_b: poi.is_none().then_some(pulls),
                fit_s: poi.is_some().then_some(pulls),
            });
        }
        PullTable {
            poi: poi_name.to_string(),
            poi_value: poi.as_ref().map(|poi| poi.value),
            poi_error: poi.as_ref().map(|poi| poi.error),
            pull_def,
            convention,
            rows,
        }
    }

    /// Build a `PullTable` from profile-likelihood [`Impacts`], using each parameter's asymmetric 68% CL intervals
    /// and [`PullConvention::Exact`].
    pub fn from_impacts(imp: &Impacts, pull_def: PullDef) -> Self {
        Self::from_impacts_with_convention(imp, pull_def, PullConvention::Exact)
    }

    /// Like [`Self::from_impacts`], with an explicit [`PullConvention`] (`INF-04`).
    pub fn from_impacts_with_convention(
        imp: &Impacts,
        pull_def: PullDef,
        convention: PullConvention,
    ) -> Self {
        let [r_lo, r_hat, r_hi] = imp.poi_fit;
        let poi_error = 0.5 * ((r_hi - r_hat).abs() + (r_hat - r_lo).abs());
        let mut rows = Vec::new();
        for param in &imp.params {
            let [prefit_lo, prefit, prefit_hi] = param.prefit;
            let [fit_lo, value, fit_hi] = param.fit;
            let width = |edge: f64| if param.constrained { edge } else { 0.0 };
            let prior = ParameterPrior {
                value: prefit,
                sigma_lo: width((prefit - prefit_lo).abs()),
                sigma_hi: width((prefit_hi - prefit).abs()),
                constrained: param.constrained,
                kind: param.prior_kind,
            };
            let (down, up) = (param.r[0] - r_hat, param.r[2] - r_hat);
            let impact = if up.abs() >= down.abs() { up } else { -down };
            let rho = (poi_error > 0.0).then(|| (impact / poi_error).clamp(-1.0, 1.0));
            let mut pulls = FitPulls::compute_with_convention(
                value,
                (value - fit_lo).abs(),
                (fit_hi - value).abs(),
                prior,
                rho,
                Some(poi_error),
                convention,
            );
            // Preserve the exact signed profile-likelihood impact magnitude from Impacts under Exact;
            // under CombineBugCompat, `compute_with_convention` already applies the extra sigma_theta factor.
            if convention == PullConvention::Exact {
                pulls.approx_impact = Some(impact);
            }
            rows.push(PullRow {
                name: param.name.clone(),
                prior,
                fit_b: None,
                fit_s: Some(pulls),
            });
        }
        PullTable {
            poi: imp.poi.clone(),
            poi_value: Some(r_hat),
            poi_error: Some(poi_error),
            pull_def,
            convention,
            rows,
        }
    }

    /// Sort rows in place by `sort` (ties broken alphabetically by parameter name).
    pub fn sort_by(&mut self, sort: PullSort) {
        let def = self.pull_def;
        let key = |row: &PullRow| -> Option<f64> {
            let pulls = row.primary()?;
            match sort {
                PullSort::Name => None,
                PullSort::AbsPull => pulls.pull(def).value().map(|pull| -pull.abs()),
                PullSort::Constraint => pulls.constraint,
                PullSort::Impact => pulls.approx_impact.map(|impact| -impact.abs()),
            }
        };
        self.rows.sort_by(|a, b| {
            let order = match (key(a), key(b)) {
                (Some(a), Some(b)) => a.total_cmp(&b),
                (a, b) => b.is_some().cmp(&a.is_some()),
            };
            order.then_with(|| a.name.cmp(&b.name))
        });
    }

    /// Return a sorted copy of this table.
    pub fn sorted(&self, sort: PullSort) -> Self {
        let mut copy = self.clone();
        copy.sort_by(sort);
        copy
    }

    /// The first `top` rows and the columns for them, after those of the parameter itself.
    fn shown(&self, top: Option<usize>) -> (&[PullRow], Vec<Column>) {
        let n = self.rows.len();
        let rows = &self.rows[..top.unwrap_or(n).min(n)];
        let mut columns = Vec::new();
        for stage in [Stage::Background, Stage::Signal] {
            if rows.iter().all(|row| stage.pulls(row).is_none()) {
                continue;
            }
            let mut quantities = vec![Quantity::Pull, Quantity::Constraint];
            if self.pull_def == PullDef::CompatAsym {
                quantities.extend([Quantity::DataValue, Quantity::DataError]);
            }
            if stage == Stage::Signal {
                quantities.extend([Quantity::Correlation, Quantity::Impact]);
            }
            columns.extend(quantities.into_iter().map(|of| Column { stage, of }));
        }
        (rows, columns)
    }

    /// Plain-text formatted table (`diffNuisances.py` style).
    ///
    /// When `pull_def == PullDef::CompatAsym`, includes the deconvolved unconstrained data-only
    /// estimate columns `(theta_D, sigma_D)` alongside the compatibility pull so the table exposes
    /// the extra diagnostic information beyond `diffPullAsym` (`INF-04`).
    pub fn format_text(&self, top: Option<usize>) -> String {
        let (rows, columns) = self.shown(top);
        let name_width = rows.iter().map(|r| r.name.len()).max().unwrap_or(0).max(9);
        let line = |name: &str, cell: &dyn Fn(&Column) -> String| {
            let mut line = format!("{name:<name_width$}");
            for column in &columns {
                let width = match column.of {
                    Quantity::Pull => 16,
                    Quantity::Constraint => 10,
                    Quantity::DataValue | Quantity::DataError => 12,
                    Quantity::Correlation => 9,
                    Quantity::Impact => 11,
                };
                let gap = match column.of {
                    Quantity::Pull => "  ",
                    _ => " ",
                };
                line += &format!("{gap}{:>width$}", cell(column));
            }
            line
        };
        let header = line("parameter", &|column| {
            let stage = match column.stage {
                Stage::Background => "b-only",
                Stage::Signal => "s+b",
            };
            match column.of {
                Quantity::Pull => format!("{stage} pull"),
                Quantity::Constraint => format!("{stage} s/s0"),
                Quantity::DataValue => format!("{stage} th_D"),
                Quantity::DataError => format!("{stage} sig_D"),
                Quantity::Correlation => format!("rho({})", self.poi),
                Quantity::Impact => format!("d{} (lin)", self.poi),
            }
        });
        let rule = "-".repeat(header.len());
        let mut lines = vec![
            format!("Pull definition: {}", self.pull_def.as_str()),
            header,
            rule,
        ];
        lines.extend(rows.iter().map(|row| {
            line(&row.name, &|column| {
                column.cell(row, self.pull_def).text("-")
            })
        }));
        lines.join("\n")
    }

    /// GitHub-flavored Markdown table.
    pub fn format_markdown(&self, top: Option<usize>) -> String {
        let (rows, columns) = self.shown(top);
        let line = |first: [&str; 2], cell: &dyn Fn(&Column) -> String| {
            let mut cells: Vec<String> = first.map(String::from).into();
            cells.extend(columns.iter().map(cell));
            format!("| {} |", cells.join(" | "))
        };
        let header = line(["Parameter", "Prior"], &|column| {
            let stage = column.stage.title();
            match column.of {
                Quantity::Pull => format!("{stage} ({})", self.pull_def.as_str()),
                Quantity::Constraint => format!("{stage} σ/σ₀"),
                Quantity::DataValue => format!("{stage} θ_D"),
                Quantity::DataError => format!("{stage} σ_D"),
                Quantity::Correlation => format!("ρ(θ, {})", self.poi),
                Quantity::Impact => format!("Δ{} (linear)", self.poi),
            }
        });
        let mut lines = vec![header, line(["---", "---"], &|_| "---:".to_string())];
        lines.extend(rows.iter().map(|row| {
            let name = format!("`{}`", row.name);
            line([&name, row.prior.kind.as_str()], &|column| {
                column.cell(row, self.pull_def).text("-")
            })
        }));
        lines.join("\n")
    }

    /// Publication-ready LaTeX `tabular` environment (escaping special TeX characters in parameter names).
    pub fn format_latex(&self, top: Option<usize>) -> String {
        let (rows, columns) = self.shown(top);
        let line = |first: &str, cell: &dyn Fn(&Column) -> String| {
            let mut cells = vec![first.to_string()];
            cells.extend(columns.iter().map(cell));
            format!(r"{} \\", cells.join(" & "))
        };
        let poi = latex_escape(&self.poi);
        let header = line("Parameter", &|column| {
            let stage = column.stage.title();
            match column.of {
                Quantity::Pull => format!("{stage} ({})", self.pull_def.as_str()),
                Quantity::Constraint => format!(r"{stage} $\hat{{\sigma}}/\sigma_0$"),
                Quantity::DataValue => format!(r"{stage} $\hat{{\theta}}_D$"),
                Quantity::DataError => format!(r"{stage} $\sigma_D$"),
                Quantity::Correlation => format!(r"$\rho(\theta, {poi})$"),
                Quantity::Impact => format!(r"$\Delta \hat{{{poi}}}$"),
            }
        });
        let mut lines = vec![
            format!(r"\begin{{tabular}}{{l{}}}", "r".repeat(columns.len())),
            r"\hline".to_string(),
            header,
            r"\hline".to_string(),
        ];
        lines.extend(rows.iter().map(|row| {
            line(
                &latex_escape(&row.name),
                &|column| match column.cell(row, self.pull_def) {
                    Cell::Number(number) => format!("${number}$"),
                    Cell::Status(status) => latex_escape(&status),
                    Cell::Missing => "--".to_string(),
                },
            )
        }));
        lines.extend([r"\hline".to_string(), r"\end{tabular}".to_string()]);
        lines.join("\n")
    }

    /// Structured JSON export containing all four pull definitions, deconvolved data-only estimates, constraints,
    /// correlations, and exact linear impacts.
    pub fn to_json(&self) -> Value {
        let row = |row: &PullRow| {
            let mut object = Map::new();
            object.insert("name".into(), json!(row.name));
            let prior = json!({
                "value": row.prior.value,
                "sigma_lo": row.prior.sigma_lo,
                "sigma_hi": row.prior.sigma_hi,
                "constrained": row.prior.constrained,
                "kind": row.prior.kind.as_str(),
            });
            object.insert("prior".into(), prior);
            for (key, pulls) in [("fit_b", row.fit_b), ("fit_s", row.fit_s)] {
                if let Some(pulls) = pulls {
                    object.insert(key.into(), pulls.to_json());
                }
            }
            Value::Object(object)
        };
        json!({
            "poi": self.poi,
            "poi_value": self.poi_value,
            "poi_error": self.poi_error,
            "pull_def": self.pull_def.as_str(),
            "convention": self.convention.as_str(),
            "rows": self.rows.iter().map(row).collect::<Vec<Value>>(),
        })
    }
}

/// The pulls of free parameter `i` of a fit, with its errors from the profile likelihood if there are any.
fn pulls_in_fit(
    fit: &FitResult,
    i: usize,
    profile: Option<(f64, f64)>,
    prior: ParameterPrior,
    poi: Option<&FittedPoi>,
    convention: PullConvention,
) -> FitPulls {
    let (err_lo, err_hi) = profile.unwrap_or((fit.errors[i], fit.errors[i]));
    FitPulls::compute_with_convention(
        fit.values[i],
        err_lo,
        err_hi,
        prior,
        poi.and_then(|poi| correlation_between(fit, i, poi.index)),
        poi.map(|poi| poi.error),
        convention,
    )
}

fn correlation_between(fit: &FitResult, i: usize, j: usize) -> Option<f64> {
    let (var_i, var_j) = (fit.covariance[(i, i)], fit.covariance[(j, j)]);
    let covariance = fit.covariance[(i, j)];
    let is_defined = [var_i, var_j, covariance].iter().all(|v| v.is_finite());
    (is_defined && var_i > 0.0 && var_j > 0.0)
        .then(|| (covariance / (var_i * var_j).sqrt()).clamp(-1.0, 1.0))
}

#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Background,
    Signal,
}

impl Stage {
    fn pulls(self, row: &PullRow) -> Option<&FitPulls> {
        match self {
            Stage::Background => row.fit_b.as_ref(),
            Stage::Signal => row.fit_s.as_ref(),
        }
    }

    fn title(self) -> &'static str {
        match self {
            Stage::Background => "B-only",
            Stage::Signal => "S+B",
        }
    }
}

/// What a column shows of a fit.
#[derive(Clone, Copy)]
enum Quantity {
    Pull,
    Constraint,
    /// The estimate from the data alone (`CompatDetails`), and its error.
    DataValue,
    DataError,
    Correlation,
    Impact,
}

struct Column {
    stage: Stage,
    of: Quantity,
}

enum Cell {
    Number(String),
    /// Why there is no number.
    Status(String),
    Missing,
}

impl Column {
    fn cell(&self, row: &PullRow, def: PullDef) -> Cell {
        let Some(pulls) = self.stage.pulls(row) else {
            return Cell::Missing;
        };
        let number = match self.of {
            Quantity::Pull => {
                let pull = pulls.pull(def);
                return match pull {
                    PullValue::Defined(_) => Cell::Number(pull.format_short()),
                    _ => Cell::Status(pull.format_short()),
                };
            }
            Quantity::Constraint => pulls.constraint.map(|v| g(v, 3)),
            Quantity::DataValue => {
                let value = pulls.compat.data_only_value.filter(|v| v.is_finite());
                value.map(|v| format!("{v:+.3}"))
            }
            Quantity::DataError => {
                let error = pulls.compat.data_only_err.filter(|v| v.is_finite());
                error.map(|v| g(v, 3))
            }
            Quantity::Correlation => pulls.rho_poi.map(|v| format!("{v:+.3}")),
            Quantity::Impact => pulls.approx_impact.map(|v| format!("{v:+.4}")),
        };
        number.map_or(Cell::Missing, Cell::Number)
    }
}

impl Cell {
    fn text(self, missing: &str) -> String {
        match self {
            Cell::Number(text) | Cell::Status(text) => text,
            Cell::Missing => missing.to_string(),
        }
    }
}

fn latex_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '_' | '%' | '&' | '#' | '$' => out.extend(['\\', c]),
            '~' => out.push_str(r"\textasciitilde{}"),
            '^' => out.push_str(r"\textasciicircum{}"),
            _ => out.push(c),
        }
    }
    out
}
