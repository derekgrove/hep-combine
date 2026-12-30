//! Apple GPUs, through Metal.

mod ffi;

use std::sync::{Arc, OnceLock};

use crate::driver::{Backend, BatchArrays, DeviceFitter, Dispatch, Kernel};
use crate::packed::{interleaved_length, PackedModel, Real, TOYS_PER_GROUP};
use crate::{
    Device, DeviceInfo, DeviceKind, EnsembleFitter, FlatModel, GpuError, Probe, KERNEL_SOURCE,
};
use ffi::{Argument, Pipeline, Queue, SharedArray};

/// The part of the GPU's recommended memory that the arrays of a batch may take.
const MEMORY_FRACTION: u64 = 4;
/// More toys at once than this keep no more of the GPU busy.
const MOST_TOYS: usize = 1 << 15;

/// The GPU with the compiled kernels. They do not depend on the model, so one compilation serves the process.
struct MetalDevice {
    info: DeviceInfo,
    queue: Queue,
    evaluate: Pipeline,
    fit: Pipeline,
}

/// The default GPU, opened and compiled for on the first call.
pub(crate) fn open() -> Result<Arc<dyn Device>, GpuError> {
    static DEVICE: OnceLock<Result<Arc<MetalDevice>, GpuError>> = OnceLock::new();
    let device = DEVICE.get_or_init(|| MetalDevice::open().map(Arc::new));
    Ok(Arc::clone(device.as_ref().map_err(GpuError::clone)?) as Arc<dyn Device>)
}

impl MetalDevice {
    fn open() -> Result<Self, GpuError> {
        let queue = Queue::of_default_device()?;
        let library = queue.compile(KERNEL_SOURCE)?;
        Ok(Self {
            info: DeviceInfo {
                kind: DeviceKind::Metal,
                name: queue.device_name(),
                precision_bits: 32,
            },
            evaluate: queue.pipeline(&library, "evaluate_toys")?,
            fit: queue.pipeline(&library, "fit_toys")?,
            queue,
        })
    }
}

impl Device for MetalDevice {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn prepare(
        &self,
        model: &FlatModel,
        probe: &Probe,
    ) -> Result<Box<dyn EnsembleFitter>, GpuError> {
        let packed = PackedModel::new(model)?;
        let fitter = DeviceFitter::new(self.info.clone(), model, packed, |packed| {
            MetalBackend::new(self, packed)
        })?;
        probe.check(&fitter)?;
        Ok(Box::new(fitter))
    }
}

/// A model in the GPU's memory, and the arrays of a batch, which are used again by the next one.
struct MetalBackend {
    queue: Queue,
    evaluate: Pipeline,
    fit: Pipeline,
    layout: Vec<u32>,
    model_reals: SharedArray<f32>,
    model_indices: SharedArray<u32>,
    settings: SharedArray<f32>,
    data: SharedArray<f32>,
    memory: SharedArray<f32>,
    counters: SharedArray<u32>,
    exchange: SharedArray<f32>,
    active_toys: SharedArray<u32>,
}

impl MetalBackend {
    fn new(device: &MetalDevice, packed: &PackedModel) -> Result<Self, GpuError> {
        let queue = device.queue.clone();
        let mut model_reals = queue.array(packed.reals.len())?;
        copy_converted(&packed.reals, model_reals.as_mut_slice());
        let mut model_indices = queue.array(packed.indices.len())?;
        model_indices
            .as_mut_slice()
            .copy_from_slice(&packed.indices);
        Ok(Self {
            evaluate: device.evaluate.clone(),
            fit: device.fit.clone(),
            layout: packed.layout.words(),
            model_reals,
            model_indices,
            settings: queue.array(0)?,
            data: queue.array(0)?,
            memory: queue.array(0)?,
            counters: queue.array(0)?,
            exchange: queue.array(0)?,
            active_toys: queue.array(0)?,
            queue,
        })
    }
}

fn copy_converted(values: &[f64], out: &mut [f32]) {
    for (out, &value) in out.iter_mut().zip(values) {
        *out = f32::from_f64(value);
    }
}

impl Backend for MetalBackend {
    type Real = f32;

    fn most_toys(&self, model: &PackedModel) -> usize {
        let layout = &model.layout;
        let numbers = [
            layout.data_per_toy,
            layout.memory_per_toy,
            layout.counters_per_toy,
            layout.exchange_per_toy,
        ];
        let bytes_per_toy: u64 = numbers
            .iter()
            .map(|&n| u64::from(n) * size_of::<f32>() as u64)
            .sum();
        let largest_per_toy: u64 = numbers
            .iter()
            .map(|&n| u64::from(n) * size_of::<f32>() as u64)
            .max()
            .unwrap_or(1)
            .max(1);
        let in_total = self.queue.recommended_memory() / MEMORY_FRACTION / bytes_per_toy.max(1);
        let in_one_array = self.queue.largest_array() / largest_per_toy;
        let raw = in_total.min(in_one_array).clamp(1, MOST_TOYS as u64) as usize;
        // Interleaved buffers round up to multiples of TOYS_PER_GROUP; round down so upload stays within budget.
        if raw >= TOYS_PER_GROUP {
            (raw / TOYS_PER_GROUP) * TOYS_PER_GROUP
        } else {
            1
        }
    }

    fn upload(&mut self, model: &PackedModel, batch: &BatchArrays) -> Result<(), GpuError> {
        let layout = &model.layout;
        let length = |per_toy| interleaved_length(batch.toys(), per_toy);
        self.queue
            .resize(&mut self.settings, batch.settings.len())?;
        self.queue
            .resize(&mut self.data, length(layout.data_per_toy)?)?;
        self.queue
            .resize(&mut self.memory, length(layout.memory_per_toy)?)?;
        self.queue
            .resize(&mut self.counters, length(layout.counters_per_toy)?)?;
        self.queue
            .resize(&mut self.exchange, length(layout.exchange_per_toy)?)?;
        self.queue.resize(&mut self.active_toys, batch.toys())?;

        copy_converted(batch.settings, self.settings.as_mut_slice());
        batch.write_data(layout, self.data.as_mut_slice());
        self.counters.as_mut_slice().fill(0);
        Ok(())
    }

    fn exchange(&mut self) -> (&mut [u32], &mut [f32]) {
        (self.counters.as_mut_slice(), self.exchange.as_mut_slice())
    }

    fn run(&mut self, kernel: Kernel, active: &[u32], dispatch: Dispatch) -> Result<f64, GpuError> {
        self.active_toys.as_mut_slice()[..active.len()].copy_from_slice(active);
        let pipeline = match kernel {
            Kernel::Evaluate => &self.evaluate,
            Kernel::Fit => &self.fit,
        };
        // `Dispatch` in `kernels/nll.h`
        let tolerance = f32::from_f64(dispatch.tolerance).to_bits();
        let dispatch = [dispatch.passes, dispatch.most_evaluations, tolerance];
        // in the order of `KERNEL_ARGUMENTS`
        let arguments = [
            Argument::Words(&self.layout),
            Argument::Words(&dispatch),
            self.model_reals.argument(),
            self.model_indices.argument(),
            self.settings.argument(),
            self.data.argument(),
            self.memory.argument(),
            self.counters.argument(),
            self.exchange.argument(),
            self.active_toys.argument(),
        ];
        self.queue.run(pipeline, &arguments, active.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernels_compile_in_safe_math_mode() {
        match MetalDevice::open() {
            Ok(device) => assert!(!device.info.name.is_empty()),
            Err(GpuError::Unavailable(why)) => assert!(!why.is_empty()),
            Err(other) => panic!("{other}"),
        }
    }
}
