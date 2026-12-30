//! NVIDIA GPUs, through CUDA.
//!
//! Nothing of CUDA is needed to build this. The driver and NVRTC, its run-time compiler, are loaded on the first use;
//! without one of them there is no device, and the error says which is missing.

mod ffi;

use std::fmt::Display;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, ValidAsZeroBits,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileError, CompileOptions, Ptx};

use crate::driver::{Backend, BatchArrays, DeviceFitter, Dispatch, Kernel};
use crate::packed::{interleaved_length, PackedModel, Real, TOYS_PER_GROUP};
use crate::{
    Device, DeviceInfo, DeviceKind, EnsembleFitter, FlatModel, GpuError, Probe, KERNEL_SOURCE,
};
use ffi::{Arrays, DispatchArgument};

/// The part of the GPU's free memory that the arrays of a batch may take.
const MEMORY_FRACTION: usize = 4;
/// More toys at once than this keep no more of the GPU busy.
const MOST_TOYS: usize = 1 << 16;
/// Highest FP32-to-FP64 throughput ratio treated as a full-rate FP64 GPU (`V100`, `A100`, `H100`, `B200` report `2`;
/// `Tesla T4`, `L4`, `A10`, and GeForce GPUs throttle FP64 to `32` or `64`).
const MAX_FULL_RATE_FP64_RATIO: i32 = 4;

/// The GPU with the compiled kernels. They do not depend on the model, so one compilation serves the process.
struct CudaDevice {
    info: DeviceInfo,
    context: Arc<CudaContext>,
    evaluate: CudaFunction,
    fit: CudaFunction,
}

/// The first GPU (see `CUDA_VISIBLE_DEVICES`), opened and compiled for on the first call.
pub(crate) fn open() -> Result<Arc<dyn Device>, GpuError> {
    static DEVICE: OnceLock<Result<Arc<CudaDevice>, GpuError>> = OnceLock::new();
    let device = DEVICE.get_or_init(|| CudaDevice::open().map(Arc::new));
    Ok(Arc::clone(device.as_ref().map_err(GpuError::clone)?) as Arc<dyn Device>)
}

fn unavailable(why: impl Display) -> GpuError {
    GpuError::Unavailable(why.to_string())
}

fn failed(why: impl Display) -> GpuError {
    GpuError::Execution(why.to_string())
}

/// Compile the kernels for `context`'s compute capability (falling back to NVRTC's default virtual architecture
/// if a brand-new GPU is newer than the installed NVRTC library).
fn compile(context: &CudaContext, single_precision: bool) -> Result<Ptx, GpuError> {
    let base_options = |arch_flag: Option<String>| {
        let mut extra = vec!["--std=c++14".to_owned()];
        if single_precision {
            extra.push("-DCUDA_SINGLE_PRECISION=1".to_owned());
        }
        if let Some(flag) = arch_flag {
            extra.push(flag);
        }
        CompileOptions {
            name: Some("nll.h".to_owned()),
            // the kernels rely on the order of their operations, on infinities and on NaN
            fmad: Some(false),
            prec_div: Some(true),
            prec_sqrt: Some(true),
            ftz: Some(false),
            options: extra,
            ..CompileOptions::default()
        }
    };
    let arch_flag = context
        .compute_capability()
        .ok()
        .filter(|&(major, minor)| major > 0 && minor >= 0)
        .map(|(major, minor)| format!("--gpu-architecture=compute_{major}{minor}"));
    let result = match arch_flag {
        Some(flag) => compile_ptx_with_opts(KERNEL_SOURCE, base_options(Some(flag)))
            .or_else(|_| compile_ptx_with_opts(KERNEL_SOURCE, base_options(None))),
        None => compile_ptx_with_opts(KERNEL_SOURCE, base_options(None)),
    };
    result.map_err(|error| match error {
        CompileError::CompileError { log, .. } => {
            GpuError::Compilation(log.to_string_lossy().into_owned())
        }
        other => GpuError::Compilation(other.to_string()),
    })
}

impl CudaDevice {
    fn open() -> Result<Self, GpuError> {
        if !ffi::has_driver() {
            return Err(unavailable(
                "the CUDA driver library (libcuda) is not installed",
            ));
        }
        if !ffi::has_compiler() {
            return Err(unavailable(
                "the CUDA run-time compiler (libnvrtc) is not installed; it is a part of the CUDA toolkit",
            ));
        }
        let context = CudaContext::new(0).map_err(unavailable)?;
        let fp32_to_fp64_ratio = context
            .attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO,
            )
            .unwrap_or(2);
        let single_precision = fp32_to_fp64_ratio > MAX_FULL_RATE_FP64_RATIO;
        let precision_bits = if single_precision { 32 } else { 64 };
        let module = context
            .load_module(compile(&context, single_precision)?)
            .map_err(|error| GpuError::Compilation(error.to_string()))?;
        let kernel = |name| {
            module
                .load_function(name)
                .map_err(|error| GpuError::Compilation(error.to_string()))
        };
        Ok(Self {
            info: DeviceInfo {
                kind: DeviceKind::Cuda,
                name: context.name().map_err(unavailable)?,
                precision_bits,
            },
            evaluate: kernel("evaluate_toys")?,
            fit: kernel("fit_toys")?,
            context,
        })
    }
}

impl Device for CudaDevice {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn prepare(
        &self,
        model: &FlatModel,
        probe: &Probe,
    ) -> Result<Box<dyn EnsembleFitter>, GpuError> {
        let packed = PackedModel::new(model)?;
        if self.info.precision_bits == 32 {
            let fitter = DeviceFitter::new(self.info.clone(), model, packed, |packed| {
                CudaBackend::<f32>::new(self, packed)
            })?;
            probe.check(&fitter)?;
            Ok(Box::new(fitter))
        } else {
            let fitter = DeviceFitter::new(self.info.clone(), model, packed, |packed| {
                CudaBackend::<f64>::new(self, packed)
            })?;
            probe.check(&fitter)?;
            Ok(Box::new(fitter))
        }
    }
}

/// A model in the GPU's memory, and the arrays of a batch, which are used again by the next one.
struct CudaBackend<R> {
    stream: Arc<CudaStream>,
    evaluate: CudaFunction,
    fit: CudaFunction,
    arrays: Arrays<R>,
    /// The host's copies of what the host and the toys exchange, equal to the GPU's after every dispatch.
    counters: Vec<u32>,
    exchange: Vec<R>,
    /// Reused host conversion buffer for settings and per-toy data uploads.
    converted: Vec<R>,
}

impl<R> CudaBackend<R>
where
    R: Real + DeviceRepr + ValidAsZeroBits,
{
    fn new(device: &CudaDevice, packed: &PackedModel) -> Result<Self, GpuError> {
        let stream = device.context.new_stream().map_err(failed)?;
        let model_reals: Vec<R> = packed.reals.iter().map(|&x| R::from_f64(x)).collect();
        let arrays = Arrays {
            layout: stream.clone_htod(&packed.layout.words()).map_err(failed)?,
            model_reals: new_array(&stream, &model_reals)?,
            model_indices: new_array(&stream, &packed.indices)?,
            settings: new_array(&stream, &[])?,
            data: new_array(&stream, &[])?,
            memory: new_array(&stream, &[])?,
            counters: new_array(&stream, &[])?,
            exchange: new_array(&stream, &[])?,
            active_toys: new_array(&stream, &[])?,
        };
        Ok(Self {
            stream,
            evaluate: device.evaluate.clone(),
            fit: device.fit.clone(),
            arrays,
            counters: Vec::new(),
            exchange: Vec::new(),
            converted: Vec::new(),
        })
    }
}

/// An array on the GPU that starts with `values`. CUDA has no empty arrays.
fn new_array<T>(stream: &Arc<CudaStream>, values: &[T]) -> Result<CudaSlice<T>, GpuError>
where
    T: DeviceRepr + ValidAsZeroBits,
{
    let mut array = stream.alloc_zeros(values.len().max(1)).map_err(failed)?;
    stream.memcpy_htod(values, &mut array).map_err(failed)?;
    Ok(array)
}

/// Copy `values` to the start of `array`, or to a new one if it is too short.
fn copy_to<T>(
    stream: &Arc<CudaStream>,
    values: &[T],
    array: &mut CudaSlice<T>,
) -> Result<(), GpuError>
where
    T: DeviceRepr + ValidAsZeroBits,
{
    if array.len() < values.len() {
        *array = new_array(stream, values)?;
        return Ok(());
    }
    stream.memcpy_htod(values, array).map_err(failed)
}

/// Copy the start of `array` to `values`.
fn copy_back<T>(
    stream: &Arc<CudaStream>,
    array: &CudaSlice<T>,
    values: &mut [T],
) -> Result<(), GpuError>
where
    T: DeviceRepr,
{
    stream
        .memcpy_dtoh(&array.slice(..values.len()), values)
        .map_err(failed)
}

impl<R> Backend for CudaBackend<R>
where
    R: Real + DeviceRepr + ValidAsZeroBits,
{
    type Real = R;

    fn most_toys(&self, model: &PackedModel) -> usize {
        let layout = &model.layout;
        let reals = [
            layout.data_per_toy,
            layout.memory_per_toy,
            layout.exchange_per_toy,
        ];
        let bytes_of_reals: usize = reals.iter().map(|&n| n as usize * size_of::<R>()).sum();
        let bytes_per_toy =
            (bytes_of_reals + layout.counters_per_toy as usize * size_of::<u32>()).max(1);
        let free = self
            .stream
            .context()
            .mem_get_info()
            .map_or(0, |(free, _)| free);
        let raw = (free / MEMORY_FRACTION / bytes_per_toy).clamp(1, MOST_TOYS);
        if raw >= TOYS_PER_GROUP {
            (raw / TOYS_PER_GROUP) * TOYS_PER_GROUP
        } else {
            1
        }
    }

    fn upload(&mut self, model: &PackedModel, batch: &BatchArrays) -> Result<(), GpuError> {
        let layout = &model.layout;
        let length = |per_toy| interleaved_length(batch.toys(), per_toy);
        let data_len = length(layout.data_per_toy)?;
        let memory_len = length(layout.memory_per_toy)?;
        let counters_len = length(layout.counters_per_toy)?;
        let exchange_len = length(layout.exchange_per_toy)?;

        self.converted.clear();
        self.converted.resize(data_len, R::default());
        batch.write_data(layout, &mut self.converted);
        copy_to(&self.stream, &self.converted, &mut self.arrays.data)?;

        self.converted.clear();
        self.converted
            .extend(batch.settings.iter().map(|&x| R::from_f64(x)));
        copy_to(&self.stream, &self.converted, &mut self.arrays.settings)?;

        if self.arrays.memory.len() < memory_len {
            let memory = self.stream.alloc_zeros(memory_len);
            self.arrays.memory = memory.map_err(failed)?;
        }
        self.counters.clear();
        self.counters.resize(counters_len, 0);
        self.exchange.clear();
        self.exchange.resize(exchange_len, R::default());
        Ok(())
    }

    fn exchange(&mut self) -> (&mut [u32], &mut [R]) {
        (&mut self.counters, &mut self.exchange)
    }

    fn run(&mut self, kernel: Kernel, active: &[u32], dispatch: Dispatch) -> Result<f64, GpuError> {
        copy_to(&self.stream, &self.counters, &mut self.arrays.counters)?;
        copy_to(&self.stream, &self.exchange, &mut self.arrays.exchange)?;
        copy_to(&self.stream, active, &mut self.arrays.active_toys)?;
        let kernel = match kernel {
            Kernel::Evaluate => &self.evaluate,
            Kernel::Fit => &self.fit,
        };
        let dispatch = DispatchArgument {
            passes: dispatch.passes,
            most_evaluations: dispatch.most_evaluations,
            tolerance: R::from_f64(dispatch.tolerance),
        };
        self.stream.synchronize().map_err(failed)?;
        let start = Instant::now();
        ffi::run(
            &self.stream,
            kernel,
            dispatch,
            &mut self.arrays,
            active.len() as u32,
        )
        .map_err(failed)?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        copy_back(&self.stream, &self.arrays.counters, &mut self.counters)?;
        copy_back(&self.stream, &self.arrays.exchange, &mut self.exchange)?;
        // `memcpy_dtoh` queues async copies onto `stream`; wait before host reads `counters`/`exchange`.
        self.stream.synchronize().map_err(failed)?;
        Ok(ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernels_compile_or_the_error_says_what_is_missing() {
        match CudaDevice::open() {
            Ok(device) => {
                assert!(!device.info.name.is_empty());
                assert!(matches!(device.info.precision_bits, 32 | 64));
                let double_ptx = compile(&device.context, false).unwrap().to_src();
                assert!(double_ptx.contains(".f64"));
                let single_ptx = compile(&device.context, true).unwrap().to_src();
                assert!(
                    !single_ptx.contains(".f64"),
                    "single-precision CUDA PTX must not contain FP64 instructions"
                );
            }
            Err(GpuError::Unavailable(why)) => assert!(!why.is_empty()),
            Err(other) => panic!("{other}"),
        }
    }
}
