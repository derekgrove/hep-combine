//! Batched profile fits of toy datasets on a GPU, for `hep-combine`.
//!
//! A toy ensemble is thousands of fits of the same likelihood to different data. This crate does them all at once, one
//! thread per toy: on an Apple GPU through Metal, on an NVIDIA GPU through CUDA, or, for tests and for machines
//! without either, in plain Rust ([`DeviceKind::Reference`]).
//!
//! It knows nothing about datacards. It gets a likelihood as arrays ([`FlatModel`]) and returns where the fits ended
//! ([`FitBatchEnd`]). It never returns a test statistic: a device's single-precision end point is only a very good
//! guess, which `hep-combine` checks, and if needed improves, with its own double-precision likelihood.
//!
//! ```no_run
//! # fn example(model: hep_combine_gpu::FlatModel, probe: hep_combine_gpu::Probe,
//! #            batch: hep_combine_gpu::FitBatch) -> Result<(), hep_combine_gpu::GpuError> {
//! let device = hep_combine_gpu::open(hep_combine_gpu::DeviceKind::Metal)?;
//! let fitter = device.prepare(&model, &probe)?;
//! let end = fitter.fit(&batch)?;
//! # Ok(()) }
//! ```
//!
//! `unsafe` is confined to the two modules that talk to a driver, `metal::ffi` and `cuda::ffi`.

#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod cuda;
mod driver;
#[cfg(test)]
mod host_build;
#[cfg(target_os = "macos")]
mod metal;
mod packed;
pub mod plan;
mod reference;
#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::Arc;

pub use plan::{
    ChooseFit, Evaluations, FitBatch, FitBatchEnd, FitEnd, FitSetting, FlatMetric, FlatModel,
    NextFit, ToyData,
};

/// The kernels, for Metal, CUDA and C++ compilers.
pub(crate) const KERNEL_SOURCE: &str = include_str!("../kernels/nll.h");

/// Where fits can run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    /// An Apple GPU, in single precision (macOS).
    Metal,
    /// An NVIDIA GPU, in double precision on full-rate FP64 devices or compensated single precision on
    /// FP64-throttled devices (Linux and Windows).
    Cuda,
    /// The same algorithm in safe Rust on the processor, in single precision.
    Reference,
}

impl DeviceKind {
    /// The GPU interface of this operating system.
    pub fn native_gpu() -> Self {
        if cfg!(target_os = "macos") {
            Self::Metal
        } else {
            Self::Cuda
        }
    }
}

impl fmt::Display for DeviceKind {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Self::Metal => "Metal",
            Self::Cuda => "CUDA",
            Self::Reference => "reference",
        })
    }
}

/// What a device is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub kind: DeviceKind,
    /// Its name, as the driver gives it.
    pub name: String,
    /// The size of its floating-point numbers: 32 or 64.
    pub precision_bits: u32,
}

/// Why a device cannot do what was asked.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GpuError {
    /// There is no such device here, or its driver is missing.
    Unavailable(String),
    /// The kernels do not compile.
    Compilation(String),
    /// The arrays of the host contradict each other.
    InvalidPlan(String),
    /// The device does not compute the likelihood that the host computes.
    SelfTest(String),
    /// The device failed while it was computing.
    Execution(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Unavailable(why) => write!(f, "no usable GPU: {why}"),
            Self::Compilation(why) => write!(f, "the GPU kernels do not compile: {why}"),
            Self::InvalidPlan(why) => write!(f, "invalid input for the GPU: {why}"),
            Self::SelfTest(why) => write!(f, "the GPU failed its self-test: {why}"),
            Self::Execution(why) => write!(f, "the GPU failed: {why}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// A device that can fit toys.
pub trait Device: Send + Sync {
    fn info(&self) -> &DeviceInfo;

    /// Check `model`, put it on the device, and compare the device's likelihood with the host's at the points of
    /// `probe`. A device that disagrees is refused.
    fn prepare(
        &self,
        model: &FlatModel,
        probe: &Probe,
    ) -> Result<Box<dyn EnsembleFitter>, GpuError>;
}

/// The fits of one model on a device.
pub trait EnsembleFitter: Send + Sync {
    /// The device it runs on.
    fn info(&self) -> &DeviceInfo;

    /// The likelihood of every toy of `data` and its gradient at that toy's row of `points`.
    fn evaluate(&self, data: &ToyData, points: &[f64]) -> Result<Evaluations, GpuError>;

    /// Fit every toy of `batch`.
    fn fit(&self, batch: &FitBatch) -> Result<FitBatchEnd, GpuError>;
}

/// Points at which the host knows the likelihood, to test a device with.
#[derive(Debug, Clone, Copy)]
pub struct Probe<'a> {
    pub data: &'a ToyData,
    /// One for each toy of `data`.
    pub points: &'a [f64],
    /// What the host computes there, as [`Evaluations`] has it.
    pub deviance: &'a [f64],
    pub gradient: &'a [f64],
    /// By how much the device may differ: per toy, and per parameter.
    pub deviance_tolerance: &'a [f64],
    pub gradient_tolerance: &'a [f64],
}

impl Probe<'_> {
    /// Compare `fitter` with the host.
    pub(crate) fn check(&self, fitter: &dyn EnsembleFitter) -> Result<(), GpuError> {
        let found = fitter.evaluate(self.data, self.points)?;
        let parameters = self.gradient_tolerance.len();
        let toys = self.data.toys;
        let has_all_values = self.deviance.len() == toys
            && self.deviance_tolerance.len() == toys
            && self.gradient.len() == toys * parameters
            && found.gradient.len() == toys * parameters;
        if !has_all_values {
            return Err(GpuError::InvalidPlan(
                "the probe misses expected values".to_owned(),
            ));
        }
        let agrees =
            |found: f64, expected: f64, tolerance: f64| (found - expected).abs() <= tolerance;
        for toy in 0..toys {
            let (value, expected) = (found.deviance[toy], self.deviance[toy]);
            if !agrees(value, expected, self.deviance_tolerance[toy]) {
                return Err(GpuError::SelfTest(format!(
                    "its likelihood at test point {toy} is {value}, not {expected}"
                )));
            }
            for (k, &tolerance) in self.gradient_tolerance.iter().enumerate() {
                let (value, expected) = (
                    found.gradient[toy * parameters + k],
                    self.gradient[toy * parameters + k],
                );
                if !agrees(value, expected, tolerance) {
                    return Err(GpuError::SelfTest(format!(
                        "its slope in parameter {k} at test point {toy} is {value}, not {expected}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Open a device. The devices of a process are opened once and then shared.
pub fn open(kind: DeviceKind) -> Result<Arc<dyn Device>, GpuError> {
    match kind {
        DeviceKind::Metal => open_metal(),
        DeviceKind::Cuda => open_cuda(),
        DeviceKind::Reference => Ok(Arc::new(reference::ReferenceDevice::new())),
    }
}

#[cfg(target_os = "macos")]
fn open_metal() -> Result<Arc<dyn Device>, GpuError> {
    metal::open()
}

#[cfg(not(target_os = "macos"))]
fn open_metal() -> Result<Arc<dyn Device>, GpuError> {
    Err(GpuError::Unavailable("Metal needs macOS".to_owned()))
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn open_cuda() -> Result<Arc<dyn Device>, GpuError> {
    cuda::open()
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn open_cuda() -> Result<Arc<dyn Device>, GpuError> {
    Err(GpuError::Unavailable(
        "CUDA needs Linux or Windows".to_owned(),
    ))
}
