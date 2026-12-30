//! The calls to Metal, behind types that can only be used correctly.
//!
//! Two rules make the arrays safe to share with the GPU. The CPU sees an array only as a slice borrowed from its
//! [`SharedArray`], and [`Queue::run`] keeps all arrays it is given borrowed until the GPU is done. And what a kernel
//! reads and writes stays inside the arrays, because `plan` has checked every index the kernel uses.

#![allow(unsafe_code)]

use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::NonNull;

use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLMathFloatingPointFunctions,
    MTLMathMode, MTLResourceOptions, MTLSize,
};

use crate::GpuError;

// `MTLCreateSystemDefaultDevice` needs CoreGraphics to be linked, or a command-line program gets no device.
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}

/// Numbers with any bit pattern allowed and no padding: what may be shared with the GPU.
pub(super) trait Number: Copy + 'static {}
impl Number for f32 {}
impl Number for u32 {}

/// An array in memory that the CPU and the GPU share.
pub(super) struct SharedArray<T> {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Elements in use; the buffer may be longer.
    length: usize,
    elements: PhantomData<T>,
}

// SAFETY: a Metal buffer may be used and released from any thread. Its memory is only reachable through borrows of the
// array, which follow Rust's rules on any thread.
unsafe impl<T: Number + Send> Send for SharedArray<T> {}

impl<T: Number> SharedArray<T> {
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: the buffer is in shared storage, so `contents` is its memory, page-aligned, and at least `length`
        // elements long (`Queue::array`). Metal clears new buffers, and any bits are a valid `T`. The exclusive borrow
        // of the array makes this the only slice of the buffer, which no one else has a handle of, and the GPU does
        // not use it during the borrow: `Queue::run` returns only when the GPU is done.
        unsafe {
            std::slice::from_raw_parts_mut(self.buffer.contents().as_ptr().cast(), self.length)
        }
    }

    /// The array as the argument of a kernel.
    pub fn argument(&self) -> Argument<'_> {
        Argument::Array(&self.buffer)
    }
}

/// An argument of a kernel.
pub(super) enum Argument<'a> {
    /// A small constant structure of 32-bit fields.
    Words(&'a [u32]),
    Array(&'a ProtocolObject<dyn MTLBuffer>),
}

/// A compiled kernel.
#[derive(Clone)]
pub(super) struct Pipeline {
    state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

/// The default GPU with a queue of work for it.
#[derive(Clone)]
pub(super) struct Queue {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

fn description(error: &NSError) -> String {
    error.localizedDescription().to_string()
}

impl Queue {
    pub fn of_default_device() -> Result<Self, GpuError> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| GpuError::Unavailable("Metal finds no device".to_owned()))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| GpuError::Unavailable("Metal gives no command queue".to_owned()))?;
        Ok(Self { device, queue })
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// The memory the GPU can use without slowing down, in bytes.
    pub fn recommended_memory(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    /// The largest array, in bytes.
    pub fn largest_array(&self) -> u64 {
        self.device.maxBufferLength() as u64
    }

    /// Compile a source file in the safe math mode: the kernels rely on the order of their operations, on infinities
    /// and on NaN.
    pub fn compile(
        &self,
        source: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, GpuError> {
        let options = MTLCompileOptions::new();
        options.setMathMode(MTLMathMode::Safe);
        options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        self.device
            .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
            .map_err(|error| GpuError::Compilation(description(&error)))
    }

    pub fn pipeline(
        &self,
        library: &ProtocolObject<dyn MTLLibrary>,
        kernel: &str,
    ) -> Result<Pipeline, GpuError> {
        let function = library
            .newFunctionWithName(&NSString::from_str(kernel))
            .ok_or_else(|| GpuError::Compilation(format!("there is no kernel {kernel}")))?;
        let state = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|error| GpuError::Compilation(description(&error)))?;
        Ok(Pipeline { state })
    }

    /// A new array of zeros.
    pub fn array<T: Number>(&self, length: usize) -> Result<SharedArray<T>, GpuError> {
        // Metal has no empty buffers
        let bytes = length.max(1).checked_mul(size_of::<T>());
        let buffer = bytes.and_then(|bytes| {
            self.device
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
        });
        let buffer =
            buffer.ok_or_else(|| GpuError::Execution(format!("no memory for {length} numbers")))?;
        Ok(SharedArray {
            buffer,
            length,
            elements: PhantomData,
        })
    }

    /// Give an array another length. Its content is lost if it has to grow.
    pub fn resize<T: Number>(
        &self,
        array: &mut SharedArray<T>,
        length: usize,
    ) -> Result<(), GpuError> {
        let bytes = length
            .checked_mul(size_of::<T>())
            .ok_or_else(|| GpuError::Execution(format!("no memory for {length} numbers")))?;
        if bytes > array.buffer.length() {
            *array = self.array(length)?;
        }
        array.length = length;
        Ok(())
    }

    /// Run `threads` threads of a kernel and wait for them. Returns how long the GPU took, in milliseconds.
    pub fn run(
        &self,
        pipeline: &Pipeline,
        arguments: &[Argument],
        threads: usize,
    ) -> Result<f64, GpuError> {
        const MAX_INLINE_BYTES: usize = 4096;
        if threads == 0 {
            return Ok(0.0);
        }
        autoreleasepool(|_| {
            let commands = self
                .queue
                .commandBuffer()
                .ok_or_else(|| GpuError::Execution("Metal gives no command buffer".to_owned()))?;
            let encoder = commands
                .computeCommandEncoder()
                .ok_or_else(|| GpuError::Execution("Metal gives no command encoder".to_owned()))?;
            encoder.setComputePipelineState(&pipeline.state);
            for (index, argument) in arguments.iter().enumerate() {
                match argument {
                    Argument::Words(words) => {
                        let byte_len = size_of_val(*words);
                        if byte_len == 0 || byte_len > MAX_INLINE_BYTES {
                            return Err(GpuError::Execution(format!(
                                "inline argument {index} has {byte_len} bytes (Metal allows 1..={MAX_INLINE_BYTES})"
                            )));
                        }
                        // SAFETY: the pointer and the length are those of a live non-empty slice <= 4096 bytes,
                        // which Metal copies during the call; `index` is one of the few argument slots of the kernels.
                        unsafe {
                            let bytes: NonNull<c_void> = NonNull::from(*words).cast();
                            encoder.setBytes_length_atIndex(bytes, byte_len, index);
                        }
                    }
                    // SAFETY: the offset 0 is inside any buffer, and `index` is one of the few argument slots. The
                    // buffer outlives its use, as `arguments` stays borrowed until the GPU is done, and has the type
                    // that the kernel declares: the caller lists the arguments in the order of `KERNEL_ARGUMENTS`.
                    Argument::Array(buffer) => unsafe {
                        encoder.setBuffer_offset_atIndex(Some(*buffer), 0, index);
                    },
                }
            }
            let grid = |width| MTLSize {
                width,
                height: 1,
                depth: 1,
            };
            // one SIMD group each: a threadgroup runs on one core, and the kernels share nothing within it
            let max_group = pipeline
                .state
                .threadExecutionWidth()
                .min(pipeline.state.maxTotalThreadsPerThreadgroup())
                .max(1);
            let group = max_group.min(threads);
            encoder.dispatchThreads_threadsPerThreadgroup(grid(threads), grid(group));
            encoder.endEncoding();
            commands.commit();
            commands.waitUntilCompleted();
            if commands.status() != MTLCommandBufferStatus::Completed {
                let reason = commands.error().map(|error| description(&error));
                return Err(GpuError::Execution(
                    reason.unwrap_or_else(|| "the commands were not completed".to_owned()),
                ));
            }
            Ok((commands.GPUEndTime() - commands.GPUStartTime()) * 1e3)
        })
    }
}
