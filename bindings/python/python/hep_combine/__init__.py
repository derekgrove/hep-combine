"""Pure-Rust CMS Combine statistical analysis and combination engine for Python.

Wraps the Rust ``hep-combine`` engine via PyO3 (``abi3``) with zero ROOT, CMSSW, or third-party
Python runtime dependencies. Every compute-heavy method releases the Python GIL so Rayon thread
pools run unblocked, and structured Rust errors map cleanly to native Python exceptions
(``OSError``, ``ValueError``, ``NotImplementedError``, ``RuntimeError``).
"""

from __future__ import annotations

from ._hep_combine import (
    FitResult,
    Model,
    PyFitResult,
    PyModel,
    PyWorkspace,
    Workspace,
    __version__,
    api_fit,
    api_limits,
    api_significance,
    apply_rebin_map,
    asymptotic_validity,
    auto_rebin,
    expected_significance_gradient,
    load_binned_hs3,
    load_binned_hs3_json,
    load_workspace,
    provenance_sha256,
    signal_grid,
)

__all__ = [
    "FitResult",
    "Model",
    "Workspace",
    "__version__",
    "api_fit",
    "api_limits",
    "api_significance",
    "apply_rebin_map",
    "asymptotic_validity",
    "auto_rebin",
    "expected_significance_gradient",
    "load_binned_hs3",
    "load_binned_hs3_json",
    "load_workspace",
    "provenance_sha256",
    "signal_grid",
]
