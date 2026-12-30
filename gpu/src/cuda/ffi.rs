//! What cannot be done with CUDA through the safe interface of `cudarc`: looking for the libraries, and starting a
//! kernel.
//!
//! A kernel started here stays inside its arrays, because `plan` has checked every index that it uses.

#![allow(unsafe_code)]

use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, DeviceRepr, DriverError, LaunchConfig, PushKernelArg,
};

/// Threads per block. They share nothing, so this only has to be a multiple of the 32 that run in lockstep.
const THREADS_PER_BLOCK: u32 = 128;

/// Whether the driver (`libcuda`) and the run-time compiler (`libnvrtc`) are there. `cudarc` panics if it needs a
/// library that is missing, so this has to be asked first.
pub(super) fn has_driver() -> bool {
    // SAFETY: this loads the library, which runs its initialization. NVIDIA's libraries are made to be loaded this
    // way, at any time and from any thread.
    unsafe { cudarc::driver::sys::is_culib_present() }
}

pub(super) fn has_compiler() -> bool {
    // SAFETY: as in `has_driver`.
    unsafe { cudarc::nvrtc::sys::is_culib_present() }
}

/// `Dispatch` in `kernels/nll.h`, where `real` is `f32` or `f64`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct DispatchArgument<R> {
    pub passes: u32,
    pub most_evaluations: u32,
    pub tolerance: R,
}

// SAFETY: `R` is `f32` or `f64` (`DeviceRepr`), the kernel's `Dispatch` structure has the same fields in the same
// order with zero padding, and `repr(C)` lays them out identically to C++.
unsafe impl<R: DeviceRepr> DeviceRepr for DispatchArgument<R> {}

/// The arrays of a kernel, in the order of `KERNEL_ARGUMENTS`.
pub(super) struct Arrays<R> {
    pub layout: CudaSlice<u32>,
    pub model_reals: CudaSlice<R>,
    pub model_indices: CudaSlice<u32>,
    pub settings: CudaSlice<R>,
    pub data: CudaSlice<R>,
    pub memory: CudaSlice<R>,
    pub counters: CudaSlice<u32>,
    pub exchange: CudaSlice<R>,
    pub active_toys: CudaSlice<u32>,
}

/// Run `threads` threads of a kernel of `kernels/nll.h` and wait for them.
pub(super) fn run<R: DeviceRepr>(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    dispatch: DispatchArgument<R>,
    arrays: &mut Arrays<R>,
    threads: u32,
) -> Result<(), DriverError> {
    if threads == 0 {
        return Ok(());
    }
    let config = LaunchConfig {
        grid_dim: (threads.div_ceil(THREADS_PER_BLOCK), 1, 1),
        block_dim: (THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launch = stream.launch_builder(kernel);
    launch
        .arg(&arrays.layout)
        .arg(&dispatch)
        .arg(&arrays.model_reals)
        .arg(&arrays.model_indices)
        .arg(&arrays.settings)
        .arg(&arrays.data)
        .arg(&mut arrays.memory)
        .arg(&mut arrays.counters)
        .arg(&mut arrays.exchange)
        .arg(&arrays.active_toys)
        .arg(&threads);
    // SAFETY: the arguments have the types and the order of `KERNEL_ARGUMENTS`, and the kernels write only to the
    // three arrays that are borrowed mutably. All indices were checked by `plan`, and `threads` is at most the length
    // of `active_toys`. The arrays stay borrowed until `synchronize` has waited for the kernel.
    unsafe { launch.launch(config) }?;
    stream.synchronize()
}
