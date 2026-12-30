//! What a device does with a batch of fits, whatever the device: split it into parts that fit in its memory, continue
//! the fits until they are done, and start the next fit of a toy where the last one ended.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::packed::{interleaved, write_rows, Layout, PackedModel, Real};
use crate::plan::{
    validate_points, Evaluations, FitBatch, FitBatchEnd, FitEnd, FlatModel, NextFit, ToyData,
};
use crate::{DeviceInfo, EnsembleFitter, GpuError};

/// Evaluations of the likelihood per dispatch. Between dispatches the host starts the next fits of the toys that are
/// done: more evaluations per dispatch leave threads idle whose toys are done, fewer cost more round trips.
const PASSES_PER_DISPATCH: u32 = 4;

/// Batches that a device works on at once. While the host looks at the results of one, the device computes the other.
const STREAMS: usize = 2;

/// The states of a fit (`FitStatus` in `kernels/nll.h`). Those from `FIT_CONVERGED` on are ends.
pub(crate) const FIT_STARTS: u32 = 0;
pub(crate) const FIT_CONVERGED: u32 = 2;
pub(crate) const FIT_STALLED: u32 = 3;
pub(crate) const FIT_FAILED: u32 = 4;

/// The two entry points of `kernels/nll.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kernel {
    /// `evaluate_toys`
    Evaluate,
    /// `fit_toys`
    Fit,
}

/// `Dispatch` in `kernels/nll.h`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Dispatch {
    pub passes: u32,
    pub most_evaluations: u32,
    pub tolerance: f64,
}

/// What a device needs to know of a batch before its first dispatch.
pub(crate) struct BatchArrays<'a> {
    data: &'a ToyData,
    /// The toys in `data`.
    range: Range<usize>,
    /// [`PackedModel::pack_settings`], or nothing for an evaluation.
    pub settings: &'a [f64],
}

impl BatchArrays<'_> {
    pub fn toys(&self) -> usize {
        self.range.len()
    }

    /// Write the data of the toys into an interleaved array.
    pub fn write_data<R: Real>(&self, layout: &Layout, array: &mut [R]) {
        for (at, rows) in [
            (layout.observed_at, &self.data.observed),
            (layout.shift_observed_at, &self.data.shift_observed),
            (layout.global_observed_at, &self.data.global_observed),
        ] {
            let items = rows.len() / self.data.toys;
            let rows = &rows[self.range.start * items..self.range.end * items];
            write_rows(rows, self.toys(), at, layout.data_per_toy, array);
        }
    }
}

/// A device with a model on it.
pub(crate) trait Backend: Send {
    type Real: Real;

    /// The most toys to give it at once.
    fn most_toys(&self, model: &PackedModel) -> usize;

    /// Put a batch in the device's memory, with all counters 0.
    fn upload(&mut self, model: &PackedModel, batch: &BatchArrays) -> Result<(), GpuError>;

    /// The interleaved counters of the toys and the numbers that the host and the toys exchange. The device sees in
    /// the next dispatch what the host writes here.
    fn exchange(&mut self) -> (&mut [u32], &mut [Self::Real]);

    /// Run `kernel` for the listed toys and wait for it. Returns how long the device computed, in milliseconds.
    fn run(&mut self, kernel: Kernel, active: &[u32], dispatch: Dispatch) -> Result<f64, GpuError>;
}

/// What the host and the toys of a batch tell each other between two dispatches.
struct Mailbox<'a, R> {
    layout: &'a Layout,
    counters: &'a mut [u32],
    exchange: &'a mut [R],
}

impl<'a, R: Real> Mailbox<'a, R> {
    fn of<B: Backend<Real = R>>(backend: &'a mut B, layout: &'a Layout) -> Self {
        let (counters, exchange) = backend.exchange();
        Self {
            layout,
            counters,
            exchange,
        }
    }

    fn counter(&mut self, toy: usize, at: u32) -> &mut u32 {
        &mut self.counters[interleaved(toy, at as usize, self.layout.counters_per_toy)]
    }

    /// `count` numbers of a toy, from number `at` on.
    fn numbers(&self, toy: usize, at: u32, count: u32) -> Vec<f64> {
        (at..at + count)
            .map(|item| {
                self.exchange[interleaved(toy, item as usize, self.layout.exchange_per_toy)]
                    .to_f64()
            })
            .collect()
    }

    /// Have the next dispatch start at `point`.
    fn start(&mut self, toy: usize, setting: usize, point: &[f64]) {
        for (at, &value) in (self.layout.host_point_at as usize..).zip(point) {
            self.exchange[interleaved(toy, at, self.layout.exchange_per_toy)] = R::from_f64(value);
        }
        *self.counter(toy, self.layout.setting_at) = setting as u32;
        *self.counter(toy, self.layout.status_at) = FIT_STARTS;
    }

    /// The end of the fit of a toy, or `None` if it goes on.
    fn end_of_fit(&mut self, toy: usize, batch: &FitBatch) -> Option<FitEnd> {
        let layout = self.layout;
        let counts = (
            *self.counter(toy, layout.evaluations_at),
            *self.counter(toy, layout.iterations_at),
        );
        let status = *self.counter(toy, layout.status_at);
        if status == FIT_CONVERGED || status == FIT_STALLED {
            let setting_idx = *self.counter(toy, layout.setting_at) as usize;
            let setting = &batch.settings[setting_idx];
            let accepted = self.numbers(toy, layout.host_point_at, layout.parameters);
            let last_step = self.numbers(toy, layout.host_step_at, layout.parameters);
            return Some(FitEnd::new(setting, &accepted, &last_step, counts));
        }
        if status >= FIT_FAILED || counts.0 >= batch.max_evaluations {
            let current = self.numbers(toy, layout.host_point_at, layout.parameters);
            return Some(FitEnd::unconverged(current, counts));
        }
        None
    }
}

/// The fits of one model on one device.
pub(crate) struct DeviceFitter<B> {
    info: DeviceInfo,
    model: FlatModel,
    packed: PackedModel,
    /// One for each batch at a time. More threads than that take turns.
    streams: Vec<Mutex<B>>,
    /// Batches so far, to spread the waiting threads.
    batches: AtomicUsize,
}

impl<B: Backend> DeviceFitter<B> {
    /// `new_backend` puts the model on the device, for one stream.
    pub fn new(
        info: DeviceInfo,
        model: &FlatModel,
        packed: PackedModel,
        new_backend: impl Fn(&PackedModel) -> Result<B, GpuError>,
    ) -> Result<Self, GpuError> {
        let streams = (0..STREAMS).map(|_| new_backend(&packed).map(Mutex::new));
        Ok(Self {
            info,
            model: model.clone(),
            streams: streams.collect::<Result<_, _>>()?,
            packed,
            batches: AtomicUsize::new(0),
        })
    }

    /// A stream that no other thread uses, waiting for one if necessary.
    fn stream(&self) -> MutexGuard<'_, B> {
        let batch = self.batches.fetch_add(1, Ordering::Relaxed);
        let in_turn = &self.streams[batch % self.streams.len()];
        let idle = self
            .streams
            .iter()
            .find_map(|stream| stream.try_lock().ok());
        // a panic of another thread cannot leave half a batch behind: every batch is uploaded anew
        idle.unwrap_or_else(|| in_turn.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Do `work(stream, toys)` for consecutive parts of `toys` toys that the device can hold.
    fn for_each_part(
        &self,
        toys: usize,
        mut work: impl FnMut(&mut B, Range<usize>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let mut backend = self.stream();
        let most_toys = backend.most_toys(&self.packed).max(1);
        for first in (0..toys).step_by(most_toys) {
            work(&mut backend, first..toys.min(first + most_toys))?;
        }
        Ok(())
    }

    /// The next fit of a toy whose fits so far ended at `ends`, checked.
    fn next_fit(
        &self,
        batch: &FitBatch,
        toy: usize,
        ends: &[FitEnd],
    ) -> Result<Option<NextFit>, GpuError> {
        let next = (batch.next_fit)(toy, ends);
        if let Some(fit) = &next {
            fit.validate(batch.settings.len(), self.model.parameters)?;
        }
        Ok(next)
    }

    /// Do the fits of the part `toys` of `batch` and append their ends to `end`.
    fn fit_part(
        &self,
        backend: &mut B,
        batch: &FitBatch,
        settings: &[f64],
        toys: Range<usize>,
        end: &mut FitBatchEnd,
    ) -> Result<(), GpuError> {
        let arrays = BatchArrays {
            data: batch.data,
            range: toys.clone(),
            settings,
        };
        backend.upload(&self.packed, &arrays)?;
        let mut ends: Vec<Vec<FitEnd>> = vec![Vec::new(); toys.len()];
        let mut active = Vec::with_capacity(toys.len());
        let mut mailbox = Mailbox::of(backend, &self.packed.layout);
        for toy in 0..toys.len() {
            if let Some(fit) = self.next_fit(batch, toys.start + toy, &[])? {
                mailbox.start(toy, fit.setting, &fit.start);
                active.push(toy as u32);
            }
        }

        let dispatch = Dispatch {
            passes: PASSES_PER_DISPATCH,
            most_evaluations: batch.max_evaluations,
            tolerance: batch.tolerance,
        };
        while !active.is_empty() {
            end.device_ms += backend.run(Kernel::Fit, &active, dispatch)?;
            let mut mailbox = Mailbox::of(backend, &self.packed.layout);
            let mut still_active = Vec::with_capacity(active.len());
            for toy in active {
                let slot = toy as usize;
                if let Some(fit_end) = mailbox.end_of_fit(slot, batch) {
                    ends[slot].push(fit_end);
                    let Some(fit) = self.next_fit(batch, toys.start + slot, &ends[slot])? else {
                        continue;
                    };
                    mailbox.start(slot, fit.setting, &fit.start);
                }
                still_active.push(toy);
            }
            active = still_active;
        }
        end.toys.extend(ends);
        Ok(())
    }
}

impl<B: Backend> EnsembleFitter for DeviceFitter<B> {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn evaluate(&self, data: &ToyData, points: &[f64]) -> Result<Evaluations, GpuError> {
        data.validate(&self.model)?;
        validate_points(points, data.toys, &self.model)?;
        let layout = &self.packed.layout;
        let parameters = self.model.parameters;
        let mut result = Evaluations::default();
        self.for_each_part(data.toys, |backend, toys| {
            let arrays = BatchArrays {
                data,
                range: toys.clone(),
                settings: &[],
            };
            backend.upload(&self.packed, &arrays)?;
            let mut mailbox = Mailbox::of(backend, layout);
            for toy in 0..toys.len() {
                let first = (toys.start + toy) * parameters;
                mailbox.start(toy, 0, &points[first..first + parameters]);
            }
            let all: Vec<u32> = (0..toys.len() as u32).collect();
            let dispatch = Dispatch {
                passes: 1,
                most_evaluations: 1,
                tolerance: 0.0,
            };
            backend.run(Kernel::Evaluate, &all, dispatch)?;
            let mailbox = Mailbox::of(backend, layout);
            for toy in 0..toys.len() {
                result
                    .deviance
                    .extend(mailbox.numbers(toy, layout.host_nll_at, 1));
                // `evaluate_toys` writes the gradient vector into `host_step_at`.
                result.gradient.extend(mailbox.numbers(
                    toy,
                    layout.host_step_at,
                    layout.parameters,
                ));
            }
            Ok(())
        })?;
        Ok(result)
    }

    fn fit(&self, batch: &FitBatch) -> Result<FitBatchEnd, GpuError> {
        batch.validate(&self.model)?;
        let settings = self.packed.pack_settings(batch.settings)?;
        let mut end = FitBatchEnd::default();
        self.for_each_part(batch.data.toys, |backend, toys| {
            self.fit_part(backend, batch, &settings, toys, &mut end)
        })?;
        Ok(end)
    }
}
