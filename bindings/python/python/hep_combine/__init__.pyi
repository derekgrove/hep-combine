from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

__version__: str

class FitResult:
    @property
    def nll(self) -> float: ...
    @property
    def edm(self) -> float | None: ...
    @property
    def converged(self) -> bool: ...
    @property
    def message(self) -> str: ...
    @property
    def seconds(self) -> float: ...
    @property
    def names(self) -> list[str]: ...
    @property
    def values(self) -> list[float]: ...
    @property
    def errors(self) -> list[float | None]: ...
    @property
    def at_bound(self) -> list[str]: ...
    @property
    def warnings(self) -> list[str]: ...
    @property
    def covariance(self) -> list[list[float]] | None: ...
    @property
    def hessian_method(self) -> str: ...
    @property
    def kink_sites(self) -> list[dict[str, Any]]: ...
    @property
    def provenance(self) -> dict[str, Any]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def table(self, *, top: int | None = None) -> str: ...
    def covariance_html(self, *, title: str = "Post-Fit Covariance") -> str: ...
    def __repr__(self) -> str: ...

class Model:
    @classmethod
    def load(cls, path: str, *, mass: str = "120") -> Model: ...
    @classmethod
    def from_text(cls, text: str, *, name: str = "card.txt") -> Model: ...
    @classmethod
    def load_hs3(cls, path: str) -> Model: ...
    @classmethod
    def from_hs3_json(cls, json_str: str) -> Model: ...
    def fit(
        self,
        *,
        fixed: Mapping[str, float] | None = None,
        r_min: float | None = None,
        r_max: float | None = None,
        starts: int = 0,
        seed: int = 1,
        include_covariance: bool = True,
    ) -> FitResult: ...
    def limits(
        self,
        *,
        cl: float = 0.95,
        qtilde: bool = True,
        rule: str = "CLs",
        blind: bool = False,
        expected_only: bool = False,
        observed_only: bool = False,
        signal_for_expected: float = 0.0,
        r_min: float | None = None,
    ) -> dict[str, Any]: ...
    def significance(
        self,
        *,
        expected: bool = False,
        expect_signal: float = 1.0,
        uncapped: bool = False,
        null_signal: float = 0.0,
        r_min: float | None = None,
    ) -> dict[str, Any]: ...
    def diagnostics(
        self,
        *,
        toys: int = 0,
        seed: int = 1,
        skip_sb: bool = False,
        robust_hesse: bool = False,
        do95: bool = False,
        init_from_bonly: bool = False,
        r_min: float | None = None,
    ) -> dict[str, Any]: ...
    def impacts(
        self,
        *,
        poi: str | None = None,
        r_min: float = 0.0,
        nuisances: Sequence[str] | None = None,
        expect_signal: float | None = None,
    ) -> dict[str, Any]: ...
    def signal_grid(
        self,
        points: Sequence[Mapping[str, Any]] | Mapping[str, Any] | str,
        *,
        compute_limits: bool = True,
        compute_significance: bool = True,
        blind: bool = False,
        r_min: float | None = None,
        r_max: float | None = None,
        cl: float = 0.95,
        qtilde: bool = True,
        rule: str = "CLs",
        expect_signal: float = 1.0,
        uncapped: bool = False,
        parallel: bool = True,
    ) -> dict[str, Any]: ...
    def profile_scan(
        self,
        *,
        poi: str | None = None,
        points: int = 25,
        r_min: float | None = None,
        r_max: float | None = None,
        align_edges: bool = True,
        fast_scan: bool = False,
    ) -> dict[str, Any]: ...
    def goodness_of_fit(
        self,
        *,
        algorithm: str = "saturated",
        toys: int = 100,
        seed: int = 1,
        toy_mode: str = "frequentist",
        fixed_r: float | None = None,
        mass: float = 120.0,
    ) -> dict[str, Any]: ...
    def hybrid_limits(
        self,
        *,
        test_stat: str = "lhc",
        toy_mode: str = "frequentist",
        rule: str = "CLs",
        cl: float = 0.95,
        toys_per_point: int = 200,
        seed: int = 123456,
        r_abs_acc: float = 0.0,
        r_rel_acc: float = 0.05,
        cls_acc: float = 0.005,
        expected_quantiles: Sequence[float] | None = None,
        r_min: float = 0.0,
        r_max: float = 20.0,
        max_iters: int = 30,
    ) -> dict[str, Any]: ...
    def export_pyhf(self) -> str: ...
    def export_hs3(
        self,
        *,
        name: str = "model",
        profile: str = "portable_exact",
    ) -> str: ...
    def export_hs3_with_warnings(
        self,
        *,
        name: str = "model",
        profile: str = "portable_exact",
    ) -> tuple[str, list[str]]: ...
    def kink_report(
        self,
        params: Mapping[str, float] | Sequence[float] | None = None,
        *,
        tol: float = 1e-5,
    ) -> list[dict[str, Any]]: ...
    def multidim_singles(
        self,
        *,
        pois: Sequence[str] | None = None,
        do_95: bool = False,
        float_other_pois: bool = False,
    ) -> dict[str, Any]: ...
    def summary(self) -> str: ...
    @property
    def names(self) -> list[str]: ...
    @property
    def pois(self) -> list[str]: ...
    @property
    def bins(self) -> list[str]: ...
    @property
    def sha256(self) -> str | None: ...
    @property
    def shape_files(self) -> list[dict[str, str]]: ...
    def datacard_html(self, *, title: str = "Datacard Inspector") -> str: ...
    def to_csv(self) -> str: ...
    def to_records_json(self) -> str: ...
    def prune(
        self,
        *,
        min_lnn_effect: float = 0.005,
        drop_empty_systematics: bool = True,
        drop_zero_rate_backgrounds: bool = False,
        min_rate: float = 0.0,
    ) -> tuple[Model, str]: ...
    def expected_significance_gradient(
        self,
        *,
        expect_signal: float = 1.0,
    ) -> dict[str, Any]: ...
    def fit_poi_gradient(
        self,
        *,
        poi_name: str | None = None,
    ) -> dict[str, Any]: ...
    def asymptotic_validity(
        self,
        *,
        toy_check_count: int | None = None,
        always_run_toy_check: bool = False,
        seed: int = 42,
    ) -> dict[str, Any]: ...
    def __repr__(self) -> str: ...

class Workspace:
    @classmethod
    def load_binned_hs3(path: str) -> Model: ...

def load_binned_hs3_json(json_str: str) -> Model: ...

def load_workspace(
        cls,
        path: str,
        *,
        ws_name: str | None = None,
        pdf_name: str | None = None,
        data_name: str | None = None,
        pois: Sequence[str] | None = None,
        mass: float | None = None,
        apply_snapshot: str | None = None,
        strict: bool = False,
    ) -> Workspace: ...
    @classmethod
    def from_toml(
        cls,
        text: str,
        *,
        pdf_name: str | None = None,
        data_name: str | None = None,
        pois: Sequence[str] | None = None,
        mass: float | None = None,
        apply_snapshot: str | None = None,
        strict: bool = False,
    ) -> Workspace: ...
    @property
    def name(self) -> str: ...
    @property
    def sha256(self) -> str | None: ...
    @property
    def names(self) -> list[str]: ...
    @property
    def pois(self) -> list[str]: ...
    @property
    def has_multipdf(self) -> bool: ...
    @property
    def n_discrete_slots(self) -> int: ...
    @property
    def warnings(self) -> list[str]: ...
    def summarize(self) -> str: ...
    def export_hs3_json(self, *, profile: str | None = None) -> str: ...
    def fit(
        self,
        *,
        fixed: Mapping[str, float] | None = None,
        r_min: float | None = None,
        r_max: float | None = None,
        include_covariance: bool = True,
    ) -> FitResult: ...
    def parametric_fit(
        self,
        *,
        fixed: Mapping[str, float] | None = None,
        pdf_name: str | None = None,
        data_name: str | None = None,
        pois: Sequence[str] | None = None,
        mass: float | None = None,
        apply_snapshot: str | None = None,
        r_min: float | None = None,
        r_max: float | None = None,
        include_covariance: bool = True,
    ) -> FitResult: ...
    def limits(
        self,
        *,
        cl: float = 0.95,
        qtilde: bool = True,
        rule: str = "CLs",
        blind: bool = False,
        expected_only: bool = False,
        observed_only: bool = False,
        signal_for_expected: float = 0.0,
        r_min: float | None = None,
    ) -> dict[str, Any]: ...
    def significance(
        self,
        *,
        expected: bool = False,
        expect_signal: float = 1.0,
        uncapped: bool = False,
        null_signal: float = 0.0,
        r_min: float | None = None,
    ) -> dict[str, Any]: ...
    def profile_scan(
        self,
        *,
        poi: str | None = None,
        points: int = 25,
        r_min: float | None = None,
        r_max: float | None = None,
        align_edges: bool = True,
        fast_scan: bool = False,
    ) -> dict[str, Any]: ...
    def envelope_scan(
        self,
        *,
        poi: str | None = None,
        points: Sequence[float] | None = None,
        n_points: int = 21,
        min_val: float | None = None,
        max_val: float | None = None,
        fixed: Mapping[str, float] | None = None,
        strategy: str = "auto",
        pdf_name: str | None = None,
        data_name: str | None = None,
        mass: float | None = None,
        apply_snapshot: str | None = None,
    ) -> dict[str, Any]: ...
    def bias_study(
        self,
        *,
        n_toys: int = 50,
        injected_signals: Sequence[float] | None = None,
        fit_fixed_combos: bool = True,
        seed: int = 42,
        pull_threshold: float = 0.14,
        strategy: str = "auto",
        poi: str | None = None,
        pdf_name: str | None = None,
        data_name: str | None = None,
        mass: float | None = None,
        apply_snapshot: str | None = None,
    ) -> dict[str, Any]: ...
    def __repr__(self) -> str: ...

PyModel = Model
PyFitResult = FitResult
PyWorkspace = Workspace

def load_binned_hs3(path: str) -> Model: ...

def load_binned_hs3_json(json_str: str) -> Model: ...

def load_workspace(
    path: str,
    *,
    ws_name: str | None = None,
    pdf_name: str | None = None,
    data_name: str | None = None,
    pois: Sequence[str] | None = None,
    mass: float | None = None,
    apply_snapshot: str | None = None,
    strict: bool = False,
) -> Workspace: ...

def api_fit(
    path: str,
    *,
    mass: str = "120",
    fixed: Mapping[str, float] | None = None,
    r_min: float | None = None,
    r_max: float | None = None,
    starts: int = 0,
    seed: int = 1,
    include_covariance: bool = True,
) -> dict[str, Any]: ...

def api_limits(
    path: str,
    *,
    mass: str = "120",
    cl: float = 0.95,
    qtilde: bool = True,
    rule: str = "CLs",
    blind: bool = False,
    expected_only: bool = False,
    observed_only: bool = False,
    signal_for_expected: float = 0.0,
    r_min: float | None = None,
) -> dict[str, Any]: ...

def api_significance(
    path: str,
    *,
    mass: str = "120",
    expected: bool = False,
    expect_signal: float = 1.0,
    uncapped: bool = False,
    null_signal: float = 0.0,
    r_min: float | None = None,
) -> dict[str, Any]: ...

def signal_grid(
    card_path: str,
    points_json_or_list: Sequence[Mapping[str, Any]] | Mapping[str, Any] | str,
    *,
    mass: str = "120",
    compute_limits: bool = True,
    compute_significance: bool = True,
    blind: bool = False,
    r_min: float | None = None,
    r_max: float | None = None,
    cl: float = 0.95,
    qtilde: bool = True,
    rule: str = "CLs",
    expect_signal: float = 1.0,
    uncapped: bool = False,
    parallel: bool = True,
) -> dict[str, Any]: ...

def expected_significance_gradient(
    card_path: str,
    *,
    expect_signal: float = 1.0,
    mass: str = "120",
) -> dict[str, Any]: ...

def asymptotic_validity(
    card_path: str,
    *,
    toy_check_count: int | None = None,
    always_run_toy_check: bool = False,
    seed: int = 42,
    mass: str = "120",
) -> dict[str, Any]: ...

def provenance_sha256(path: str) -> str: ...

def auto_rebin(
    edges: Sequence[float],
    counts: Sequence[float],
    sumw2: Sequence[float],
    *,
    min_yield: float = 0.0,
    max_rel_err: float = 0.3,
    min_bins: int = 1,
    direction: str = "high_to_low",
) -> dict[str, Any]: ...

def apply_rebin_map(
    edges: Sequence[float],
    counts: Sequence[float],
    sumw2: Sequence[float],
    merge_map: Sequence[int],
) -> dict[str, Any]: ...

__all__: list[str]
