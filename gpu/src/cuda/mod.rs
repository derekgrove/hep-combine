//! NVIDIA GPUs, through CUDA.
//!
//! Nothing of CUDA is needed to build this. The driver and NVRTC, its run-time compiler, are loaded on the first use;
//! without one of them there is no device, and the error says which is missing.

mod ffi;

use std::fmt::Display;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, ValidAsZeroBits,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileError, CompileOptions, Ptx};

use crate::driver::{Backend, BatchArrays, DeviceFitter, Dispatch, Kernel};
use crate::packed::{converted, interleaved_length, whole_groups, PackedModel, Real};
use crate::{
    Device, DeviceInfo, DeviceKind, EnsembleFitter, FlatModel, GpuError, Probe, KERNEL_SOURCE,
};
use ffi::{Arrays, DispatchArgument};

/// The part of the GPU's free memory that the arrays of a batch may take.
const MEMORY_FRACTION: usize = 4;
/// More toys at once than this keep no more of the GPU busy.
const MOST_TOYS: usize = 1 << 16;
/// A GPU computes in double precision if single precision is at most this many times as fast. The ratio is 2 for the
/// GPUs that are made for doubles (V100, A100, H100, B200), and 32 or 64 for the others (T4, L4, A10, GeForce).
const MOST_RATIO_FOR_DOUBLES: i32 = 4;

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

fn uncompiled(why: impl Display) -> GpuError {
    GpuError::Compilation(why.to_string())
}

fn failed(why: impl Display) -> GpuError {
    GpuError::Execution(why.to_string())
}

/// The precision that suits the GPU: 64 bits, or 32 if it is slow with those.
fn precision_bits(context: &CudaContext) -> u32 {
    let ratio = context
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO);
    match ratio {
        Ok(ratio) if ratio > MOST_RATIO_FOR_DOUBLES => 32,
        _ => 64,
    }
}

/// Compile the kernels for the GPU, or for NVRTC's default if the GPU is newer than NVRTC. That runs on it as well.
fn compile(context: &CudaContext, precision_bits: u32) -> Result<Ptx, GpuError> {
    let compile_for = |architecture: Option<String>| {
        let mut options = vec!["--std=c++14".to_owned()];
        options.extend(architecture);
        if precision_bits == 32 {
            options.push("-DCUDA_SINGLE_PRECISION=1".to_owned());
        }
        let options = CompileOptions {
            name: Some("nll.h".to_owned()),
            // the kernels rely on the order of their operations, on infinities and on NaN
            fmad: Some(false),
            prec_div: Some(true),
            prec_sqrt: Some(true),
            ftz: Some(false),
            options,
            ..CompileOptions::default()
        };
        compile_ptx_with_opts(KERNEL_SOURCE, options)
    };
    let capability = context.compute_capability().ok();
    let architecture =
        capability.map(|(major, minor)| format!("--gpu-architecture=compute_{major}{minor}"));
    compile_for(architecture)
        .or_else(|_| compile_for(None))
        .map_err(|error| match error {
            CompileError::CompileError { log, .. } => uncompiled(log.to_string_lossy()),
            other => uncompiled(other),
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
        let info = DeviceInfo {
            kind: DeviceKind::Cuda,
            name: context.name().map_err(unavailable)?,
            precision_bits: precision_bits(&context),
        };
        let module = context
            .load_module(compile(&context, info.precision_bits)?)
            .map_err(uncompiled)?;
        let kernel = |name| module.load_function(name).map_err(uncompiled);
        Ok(Self {
            info,
            evaluate: kernel("evaluate_toys")?,
            fit: kernel("fit_toys")?,
            context,
        })
    }

    fn prepare_in<R: CudaReal>(
        &self,
        model: &FlatModel,
        probe: &Probe,
    ) -> Result<Box<dyn EnsembleFitter>, GpuError> {
        let packed = PackedModel::new(model)?;
        let fitter = DeviceFitter::new(self.info.clone(), model, packed, |packed| {
            CudaBackend::<R>::new(self, packed)
        })?;
        probe.check(&fitter)?;
        Ok(Box::new(fitter))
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
        match self.info.precision_bits {
            32 => self.prepare_in::<f32>(model, probe),
            _ => self.prepare_in::<f64>(model, probe),
        }
    }
}

/// `real` in `kernels/nll.h`.
trait CudaReal: Real + DeviceRepr + ValidAsZeroBits {}
impl CudaReal for f32 {}
impl CudaReal for f64 {}

/// A model in the GPU's memory, and the arrays of a batch, which are used again by the next one.
struct CudaBackend<R> {
    stream: Arc<CudaStream>,
    evaluate: CudaFunction,
    fit: CudaFunction,
    arrays: Arrays<R>,
    /// The host's copies of what the host and the toys exchange, equal to the GPU's after every dispatch.
    counters: Vec<u32>,
    exchange: Vec<R>,
    /// The data and the settings of a batch on their way to the GPU.
    outgoing: Vec<R>,
}

impl<R: CudaReal> CudaBackend<R> {
    fn new(device: &CudaDevice, packed: &PackedModel) -> Result<Self, GpuError> {
        let stream = device.context.new_stream().map_err(failed)?;
        let model_reals: Vec<R> = converted(&packed.reals).collect();
        let arrays = Arrays {
            layout: new_array(&stream, &packed.layout.words())?,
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
            outgoing: Vec::new(),
        })
    }
}

/// An array on the GPU that starts with `values`. CUDA has no empty arrays.
fn new_array<T>(stream: &Arc<CudaStream>, values: &[T]) -> Result<CudaSlice<T>, GpuError>
where
    T: DeviceRepr + ValidAsZeroBits,
{
    let mut array = stream.alloc_zeros(values.len().max(1)).map_err(failed)?;
    copy_to(stream, values, &mut array)?;
    Ok(array)
}

/// Copy `values` to the start of `array`, which is replaced if it is too short. A copy goes on after the call that
/// starts it, so this waits: then `values` may change.
fn copy_to<T>(
    stream: &Arc<CudaStream>,
    values: &[T],
    array: &mut CudaSlice<T>,
) -> Result<(), GpuError>
where
    T: DeviceRepr + ValidAsZeroBits,
{
    if array.len() < values.len() {
        *array = stream.alloc_zeros(values.len()).map_err(failed)?;
    }
    stream.memcpy_htod(values, array).map_err(failed)?;
    stream.synchronize().map_err(failed)
}

/// Copy the start of `array` to `values`, and wait until they are there.
fn copy_back<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    array: &CudaSlice<T>,
    values: &mut [T],
) -> Result<(), GpuError> {
    stream
        .memcpy_dtoh(&array.slice(..values.len()), values)
        .map_err(failed)?;
    stream.synchronize().map_err(failed)
}

impl<R: CudaReal> Backend for CudaBackend<R> {
    type Real = R;

    fn most_toys(&self, model: &PackedModel) -> usize {
        let layout = &model.layout;
        let reals = [
            layout.data_per_toy,
            layout.memory_per_toy,
            layout.exchange_per_toy,
        ];
        let reals: usize = reals.iter().map(|&count| count as usize).sum();
        let counters = layout.counters_per_toy as usize;
        let bytes_per_toy = reals * size_of::<R>() + counters * size_of::<u32>();
        let memory = self.stream.context().mem_get_info();
        let free = memory.map_or(0, |(free, _)| free);
        whole_groups((free / MEMORY_FRACTION / bytes_per_toy).min(MOST_TOYS))
    }

    fn upload(&mut self, model: &PackedModel, batch: &BatchArrays) -> Result<(), GpuError> {
        let layout = &model.layout;
        let length = |per_toy| interleaved_length(batch.toys(), per_toy);

        self.outgoing.clear();
        self.outgoing.extend(converted::<R>(batch.settings));
        copy_to(&self.stream, &self.outgoing, &mut self.arrays.settings)?;

        self.outgoing.clear();
        self.outgoing
            .resize(length(layout.data_per_toy)?, R::default());
        batch.write_data(layout, &mut self.outgoing);
        copy_to(&self.stream, &self.outgoing, &mut self.arrays.data)?;

        let memory = length(layout.memory_per_toy)?;
        if self.arrays.memory.len() < memory {
            self.arrays.memory = self.stream.alloc_zeros(memory).map_err(failed)?;
        }
        self.counters.clear();
        self.counters.resize(length(layout.counters_per_toy)?, 0);
        self.exchange.clear();
        self.exchange
            .resize(length(layout.exchange_per_toy)?, R::default());
        Ok(())
    }

    fn exchange(&mut self) -> (&mut [u32], &mut [R]) {
        (&mut self.counters, &mut self.exchange)
    }

    fn run(&mut self, kernel: Kernel, active: &[u32], dispatch: Dispatch) -> Result<f64, GpuError> {
        let (stream, arrays) = (&self.stream, &mut self.arrays);
        copy_to(stream, &self.counters, &mut arrays.counters)?;
        copy_to(stream, &self.exchange, &mut arrays.exchange)?;
        copy_to(stream, active, &mut arrays.active_toys)?;
        let kernel = match kernel {
            Kernel::Evaluate => &self.evaluate,
            Kernel::Fit => &self.fit,
        };
        let dispatch = DispatchArgument {
            passes: dispatch.passes,
            most_evaluations: dispatch.most_evaluations,
            tolerance: R::from_f64(dispatch.tolerance),
        };
        let start = Instant::now();
        ffi::run(stream, kernel, dispatch, arrays, active.len() as u32).map_err(failed)?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        copy_back(stream, &arrays.counters, &mut self.counters)?;
        copy_back(stream, &arrays.exchange, &mut self.exchange)?;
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
                let has_doubles = |bits| {
                    let ptx = compile(&device.context, bits).unwrap();
                    ptx.to_src().contains(".f64")
                };
                assert!(has_doubles(64));
                // where doubles are slow, one that slipped in would cost more than all the rest
                assert!(!has_doubles(32));
            }
            Err(GpuError::Unavailable(why)) => assert!(!why.is_empty()),
            Err(other) => panic!("{other}"),
        }
    }
}
