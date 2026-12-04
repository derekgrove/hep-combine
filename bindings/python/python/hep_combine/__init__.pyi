from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

__version__: str

class FitResult:
    @property
    def nll(self) -> float: ...
    @property
    def edm(self) -> float: ...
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
    def errors(self) -> list[float]: ...
    @property
    def at_bound(self) -> list[str]: ...
    @property
    def warnings(self) -> list[str]: ...
    @property
    def covariance(self) -> list[list[float]]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def table(self, top: int | None = None) -> str: ...
    def covariance_html(self, title: str = "Post-Fit Covariance") -> str: ...
    def __repr__(self) -> str: ...

class Model:
    @classmethod
    def load(cls, path: str, mass: str = "120") -> Model: ...
    @classmethod
    def from_text(cls, text: str, name: str = "card.txt") -> Model: ...
    def fit(self, fixed: Mapping[str, float] | None = None) -> FitResult: ...
    def limits(
        self,
        cl: float = 0.95,
        qtilde: bool = True,
        rule: str = "CLs",
        blind: bool = False,
    ) -> dict[str, Any]: ...
    def significance(
        self,
        uncapped: bool = False,
        expected: bool = False,
        expect_signal: float = 1.0,
        signal_for_significance: float = 0.0,
    ) -> dict[str, Any]: ...
    def impacts(
        self,
        poi: str | None = None,
        r_min: float = 0.0,
        nuisances: Sequence[str] | None = None,
        expect_signal: float | None = None,
    ) -> dict[str, Any]: ...
    def profile_scan(
        self,
        poi: str | None = None,
        points: int = 25,
        r_min: float | None = None,
        r_max: float | None = None,
        align_edges: bool = True,
        fast_scan: bool = False,
    ) -> dict[str, Any]: ...
    def multidim_singles(
        self,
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
    def datacard_html(self, title: str = "Datacard Inspector") -> str: ...
    def to_csv(self) -> str: ...
    def to_records_json(self) -> str: ...
    def prune(
        self,
        min_lnn_effect: float = 0.005,
        drop_empty_systematics: bool = True,
        drop_zero_rate_backgrounds: bool = False,
        min_rate: float = 0.0,
    ) -> tuple[Model, str]: ...
    def __repr__(self) -> str: ...

class Workspace:
    @classmethod
    def load_workspace(cls, path: str, ws_name: str | None = None) -> Workspace: ...
    def summarize(self) -> str: ...
    def export_hs3_json(self) -> str: ...
    def parametric_fit(
        self,
        fixed: Mapping[str, float] | None = None,
        pdf_name: str | None = None,
        data_name: str | None = None,
        pois: Sequence[str] | None = None,
        mass: float | None = None,
    ) -> FitResult: ...
    def envelope_scan(
        self,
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
    ) -> dict[str, Any]: ...
    def bias_study(
        self,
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
    ) -> dict[str, Any]: ...
    def __repr__(self) -> str: ...

PyModel = Model
PyFitResult = FitResult
PyWorkspace = Workspace

def load_workspace(path: str, ws_name: str | None = None) -> Workspace: ...

def api_fit(
    path: str,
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
    mass: str = "120",
    expected: bool = False,
    expect_signal: float = 1.0,
    uncapped: bool = False,
    null_signal: float = 0.0,
    r_min: float | None = None,
) -> dict[str, Any]: ...

def provenance_sha256(path: str) -> str: ...

def auto_rebin(
    edges: Sequence[float],
    counts: Sequence[float],
    sumw2: Sequence[float],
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
