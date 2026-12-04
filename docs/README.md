# `hep-combine` Documentation

Welcome to the documentation hub for **`hep-combine`** — a pure safe Rust (`#![forbid(unsafe_code)]`) statistical analysis and combination engine implementing the CMS Combine likelihood, statistical methods, parametric/`RooMultiPdf` workspaces, and ROOT output formats with zero ROOT or CMSSW installation.

> **Unofficial Implementation (R&D Use Only):** `hep-combine` is an independent, unofficial implementation of CMS Combine and is not affiliated with or endorsed by the CMS Collaboration. Results are not certified for direct publication: use `hep-combine` for ultra-fast R&D, iteration, and datacard debugging, then run finalized datacards through official [CMS Combine](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/) for final published numbers. See [Validation, Benchmarks & Security](VALIDATION_AND_BENCHMARKS.md) for measured agreement against CMS Combine `v10.3.1`. If you observe any unexpected behavior or discrepancy relative to official Combine, please report it to the developer by opening an issue on [GitLab](https://gitlab.cern.ch/dgrove/hep-combine/-/issues) or [GitHub](https://github.com/derekgrove/hep-combine/issues).

## Documentation Index

| Guide | Audience & Contents |
|---|---|
| [Examples & Cookbook](EXAMPLES.md) | Copy-pasteable end-to-end recipes: counting datacard workflow, drop-in `combine` scripts, parametric & `RooMultiPdf` discrete profiling, Krylov/HS3/`pyhf`/Simplified Likelihoods, Rust `hep_combine::api`, and Python bindings |
| [Synthetic Benchmark Datacards](../examples/README.md) | Two self-contained, 100% synthetic shape datacards (`quick_demo` 40-bin parity card & `scale_500bin` 500-bin performance card) with side-by-side Combine comparison commands |
| [CLI Reference](CLI_REFERENCE.md) | All 40 native `hep-combine` subcommands, global options, `groups.toml`, `--provenance`, plus the complete drop-in `combine` CLI compatibility specification (Boost `program_options` rules, `--X-rtd`, parameter ranges, datasets, ROOT output schema, and known differences) |
| [Statistical Methods & Architecture](STATISTICAL_METHODS.md) | Likelihood formulation, datacard parsing rules, `autoMCStats` Barlow–Beeston-lite & `GammaBbLite`, limits, significance, `MultiDimFit`, unfolding, ABCD, `HybridNew`/Feldman–Cousins/LEE, GoF, Bayesian/HMC, `ChannelCompatibilityCheck`, `RooWorkspace` & `RooMultiPdf`, Krylov/RABBIT impacts, HS3/`pyhf`, Simplified Likelihoods, and physics models |
| [Migrating from CMS Combine](MIGRATION_FROM_COMBINE.md) | Side-by-side command and flag mapping from CMS Combine / `CombineHarvester`, the centralized `--quirks strict\|safe\|list` registry, provenance stamping, and performance tips |
| [Validation, Benchmarks & Security](VALIDATION_AND_BENCHMARKS.md) | Three-layer `hep-combine validate` (`ValidateDatacards.py` parity on 684 cards), exhaustive numerical parity checks against CMS Combine `v10.3.1` / `v11.1.0`, performance benchmarks, and binary ROOT / interchange security boundaries |

## Recommended Reading Paths

- **New to `hep-combine`?** Start with [Examples & Cookbook](EXAMPLES.md#1-counting-datacard-end-to-end-workflow) to run your first fit, limit, impacts, and diagnostic plots in minutes.
- **Migrating existing CMS Combine scripts?** Read [Migrating from CMS Combine](MIGRATION_FROM_COMBINE.md) first, then consult [CLI Reference — Drop-in `combine` Compatibility](CLI_REFERENCE.md#2-drop-in-combine-cli-compatibility) for Boost flag parsing and ROOT output details.
- **Validating cards or comparing numbers with Combine?** See [Validation, Benchmarks & Security](VALIDATION_AND_BENCHMARKS.md) for the exact `ValidateDatacards.py` comparison and Combine numerical parity table.
- **Embedding `hep-combine` in Rust or Python?** Jump to [Examples & Cookbook — Rust API](EXAMPLES.md#5-rust-library-api) and [Examples & Cookbook — Python Bindings](EXAMPLES.md#6-python-bindings-and-reference), or read [`bindings/python/README.md`](../bindings/python/README.md).

## Compatibility & Build Notes

- **Target parity:** CMS Combine `v10.3.1` / `v11.1.0` (plus `CombineHarvester` `ValidateDatacards.py`).
- **Minimum Supported Rust Version (MSRV):** Rust `1.91`.
- **Feature flags:** `plots` is enabled by default (vector PDF/SVG and PNG rendering via bundled Bitstream Vera Sans font); install or build with `--no-default-features` for a leaner headless build.
- **Historical crate names:** Published as `cardfit` through `0.3.0`, `combine-fit` through `0.3.2`, and `hep-combine` thereafter.

---

[Back to main README](../README.md)
