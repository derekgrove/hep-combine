//! Where the fits of toy ensembles run: on the CPU, or in batches on a GPU (`--backend`).
//!
//! The type exists in all builds, so that options and command lines are the same with and without the `gpu` feature.
//! A build without it refuses any backend but the CPU ([`Backend::check_available`]): it never falls back in silence.

use std::fmt;
use std::str::FromStr;
use std::sync::{Arc, Mutex, PoisonError};

use serde::{Deserialize, Serialize};

/// Where the fits of toys run (`--backend cpu|gpu|metal|cuda|reference`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    /// The double-precision fits on the processor's cores: the default, and what all others are checked against.
    #[default]
    Cpu,
    /// The GPU of this machine: Metal on macOS, CUDA on Linux and Windows.
    Gpu,
    /// An Apple GPU.
    Metal,
    /// An NVIDIA GPU.
    Cuda,
    /// The GPU's algorithm on the processor, for tests on machines without a GPU.
    Reference,
}

impl Backend {
    /// The name on the command line and in JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            Backend::Cpu => "cpu",
            Backend::Gpu => "gpu",
            Backend::Metal => "metal",
            Backend::Cuda => "cuda",
            Backend::Reference => "reference",
        }
    }

    pub fn is_cpu(&self) -> bool {
        *self == Backend::Cpu
    }

    /// An error if this build cannot use the backend at all. Whether the machine has the device is found out when it
    /// is opened.
    pub fn check_available(self) -> Result<(), String> {
        if self.is_cpu() || cfg!(feature = "gpu") {
            return Ok(());
        }
        Err(format!(
            "backend '{self}' needs a hep-combine built with GPU support: `cargo build --release --features gpu` \
             (this build has only the backend 'cpu')"
        ))
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Backend {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "cpu" => Ok(Backend::Cpu),
            "gpu" => Ok(Backend::Gpu),
            "metal" => Ok(Backend::Metal),
            "cuda" => Ok(Backend::Cuda),
            "reference" => Ok(Backend::Reference),
            _ => Err(format!(
                "unknown backend '{name}': expected one of cpu, gpu, metal, cuda, reference"
            )),
        }
    }
}

/// What became of the toys whose fits ran in batches on a device.
///
/// Every toy ends in exactly one of `certified_direct`, `polished`, `contested_fallback` and `failed_fallback`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EnsembleStats {
    pub total_toys: usize,
    /// The device's end points of all fits of the toy are minima of the double-precision likelihood.
    pub certified_direct: usize,
    /// They are after a few double-precision steps.
    pub polished: usize,
    /// The test statistic is so close to the observed one that the CPU decided on which side it is.
    pub contested_fallback: usize,
    /// The CPU fitted the toy, because the device's end points could not be made minima.
    pub failed_fallback: usize,
    /// Evaluations of the likelihood with its gradient on the device.
    pub gpu_evals: u64,
    /// The same in double precision, to check and to polish; without those of the CPU's own fits.
    pub cpu_evals: u64,
    /// How long the device computed, in milliseconds: the sum over the batches, of which two can run at the same time.
    pub gpu_ms: f64,
    /// How long the checks took, with the CPU's own fits, in milliseconds: the sum over the batches, too.
    pub certify_ms: f64,
}

impl EnsembleStats {
    /// The fraction of the toys whose test statistic comes from the device's end points.
    pub fn certified_fraction(&self) -> f64 {
        if self.total_toys == 0 {
            return 1.0;
        }
        (self.certified_direct + self.polished) as f64 / self.total_toys as f64
    }

    /// Add those of other toys.
    pub fn add(&mut self, other: &EnsembleStats) {
        self.total_toys += other.total_toys;
        self.certified_direct += other.certified_direct;
        self.polished += other.polished;
        self.contested_fallback += other.contested_fallback;
        self.failed_fallback += other.failed_fallback;
        self.gpu_evals += other.gpu_evals;
        self.cpu_evals += other.cpu_evals;
        self.gpu_ms += other.gpu_ms;
        self.certify_ms += other.certify_ms;
    }
}

impl fmt::Display for EnsembleStats {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "{} toys: {} certified, {} polished, {} contested and {} failed (fitted on the CPU); device {:.0} ms, \
             checks {:.0} ms",
            self.total_toys,
            self.certified_direct,
            self.polished,
            self.contested_fallback,
            self.failed_fallback,
            self.gpu_ms,
            self.certify_ms
        )
    }
}

/// Collects the [`EnsembleStats`] of a calculation: keep a clone of the one given to its options.
///
/// It says nothing about what is calculated, so any two are equal.
#[derive(Debug, Clone, Default)]
pub struct EnsembleMonitor {
    stats: Arc<Mutex<EnsembleStats>>,
}

impl EnsembleMonitor {
    /// The sums so far.
    pub fn stats(&self) -> EnsembleStats {
        *self.stats.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn record(&self, stats: &EnsembleStats) {
        let mut sums = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        sums.add(stats);
    }
}

impl PartialEq for EnsembleMonitor {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_parsed_and_printed() {
        for backend in [
            Backend::Cpu,
            Backend::Gpu,
            Backend::Metal,
            Backend::Cuda,
            Backend::Reference,
        ] {
            assert_eq!(backend.as_str().parse(), Ok(backend));
            assert_eq!(backend.as_str().to_uppercase().parse(), Ok(backend));
            let json = serde_json::to_string(&backend).unwrap();
            assert_eq!(json, format!("\"{backend}\""));
        }
        assert!("auto".parse::<Backend>().unwrap_err().contains("auto"));
    }

    #[test]
    fn the_default_is_the_cpu_and_always_available() {
        assert_eq!(Backend::default(), Backend::Cpu);
        assert_eq!(Backend::Cpu.check_available(), Ok(()));
        let gpu = Backend::Gpu.check_available();
        assert_eq!(gpu.is_ok(), cfg!(feature = "gpu"));
        if let Err(message) = gpu {
            assert!(message.contains("--features gpu"), "{message}");
        }
    }
}
