//! The CUDA kernels without a GPU: compiled by the C++ compiler of the host, in both precisions, and run thread by
//! thread.
//!
//! This is as far as CUDA can be tested on a machine without an NVIDIA GPU. It covers the kernels with their CUDA entry
//! points and the order of their arguments, that single precision has no doubles, and the driver with a backend that
//! copies its results. It does not cover NVRTC and the driver library.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;

use crate::driver::{Backend, BatchArrays, DeviceFitter, Dispatch, Kernel};
use crate::packed::{converted, interleaved_length, PackedModel, Real};
use crate::{DeviceInfo, DeviceKind, FlatModel, GpuError, KERNEL_SOURCE};

/// The program that runs the kernels in 32 or 64 bits, or `None` if there is no C++ compiler here.
fn program(precision_bits: u32) -> Option<&'static Path> {
    static SINGLE: OnceLock<Option<PathBuf>> = OnceLock::new();
    static DOUBLE: OnceLock<Option<PathBuf>> = OnceLock::new();
    let compiled = if precision_bits == 32 {
        &SINGLE
    } else {
        &DOUBLE
    };
    compiled.get_or_init(|| compile(precision_bits)).as_deref()
}

fn compile(precision_bits: u32) -> Option<PathBuf> {
    let name = format!("host_build_{}_f{precision_bits}", std::process::id());
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../target")
        .join(name);
    std::fs::create_dir_all(&directory).unwrap();
    let source = directory.join("host_build.cpp");
    std::fs::write(&source, include_str!("host_build.cpp")).unwrap();
    std::fs::write(directory.join("nll.h"), KERNEL_SOURCE).unwrap();
    let program = directory.join("host_build");
    let mut command = Command::new("c++");
    command.args(["-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror"]);
    command.arg("-Wno-unused-parameter");
    command.arg("-ffp-contract=off"); // as for NVRTC
    if precision_bits == 32 {
        command.args(["-DCUDA_SINGLE_PRECISION=1", "-Wdouble-promotion"]);
    }
    let output = command.arg("-o").arg(&program).arg(&source).output();
    let Ok(output) = output else {
        eprintln!("skipped: there is no C++ compiler 'c++' here");
        return None;
    };
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    Some(program)
}

/// A device that starts the program for every dispatch.
pub(crate) struct HostBackend<R> {
    program: &'static Path,
    packed: PackedModel,
    settings: Vec<R>,
    data: Vec<R>,
    memory: Vec<R>,
    counters: Vec<u32>,
    exchange: Vec<R>,
}

/// The fits of `model` with the host's build of the CUDA kernels in the precision of `R`, or `None` without a C++
/// compiler.
pub(crate) fn fitter<R: Real>(model: &FlatModel) -> Option<DeviceFitter<HostBackend<R>>> {
    let precision_bits = 8 * size_of::<R>() as u32;
    let program = program(precision_bits)?;
    let info = DeviceInfo {
        kind: DeviceKind::Cuda,
        name: format!("host build in {precision_bits} bits"),
        precision_bits,
    };
    let new_backend = |packed: &PackedModel| {
        Ok(HostBackend {
            program,
            packed: packed.clone(),
            settings: Vec::new(),
            data: Vec::new(),
            memory: Vec::new(),
            counters: Vec::new(),
            exchange: Vec::new(),
        })
    };
    let packed = PackedModel::new(model).unwrap();
    Some(DeviceFitter::new(info, model, packed, new_backend).unwrap())
}

/// The arguments of a kernel as the program reads them.
#[derive(Default)]
struct Input {
    bytes: Vec<u8>,
}

impl Input {
    fn words(&mut self, values: &[u32]) {
        self.bytes.extend((values.len() as u64).to_ne_bytes());
        self.bytes
            .extend(values.iter().flat_map(|value| value.to_ne_bytes()));
    }

    fn reals<R: Real>(&mut self, values: &[R]) {
        self.bytes.extend((values.len() as u64).to_ne_bytes());
        self.bytes
            .extend(values.iter().flat_map(|value| value.to_f64().to_ne_bytes()));
    }
}

/// Fill `values` from the start of `bytes`, and return the rest.
fn take_words<'a>(bytes: &'a [u8], values: &mut [u32]) -> &'a [u8] {
    let (taken, rest) = bytes.split_at(size_of_val(values));
    for (value, bytes) in values.iter_mut().zip(taken.chunks_exact(size_of::<u32>())) {
        *value = u32::from_ne_bytes(bytes.try_into().unwrap());
    }
    rest
}

fn take_reals<'a, R: Real>(bytes: &'a [u8], values: &mut [R]) -> &'a [u8] {
    let (taken, rest) = bytes.split_at(values.len() * size_of::<f64>());
    for (value, bytes) in values.iter_mut().zip(taken.chunks_exact(size_of::<f64>())) {
        *value = R::from_f64(f64::from_ne_bytes(bytes.try_into().unwrap()));
    }
    rest
}

impl<R: Real> Backend for HostBackend<R> {
    type Real = R;

    /// Few, and not whole groups, so that the tests have batches with several parts.
    fn most_toys(&self, _model: &PackedModel) -> usize {
        40
    }

    fn upload(&mut self, model: &PackedModel, batch: &BatchArrays) -> Result<(), GpuError> {
        let layout = &model.layout;
        let length = |per_toy| interleaved_length(batch.toys(), per_toy);
        self.settings = converted(batch.settings).collect();
        self.data = vec![R::default(); length(layout.data_per_toy)?];
        batch.write_data(layout, &mut self.data);
        self.memory = vec![R::default(); length(layout.memory_per_toy)?];
        self.counters = vec![0; length(layout.counters_per_toy)?];
        self.exchange = vec![R::default(); length(layout.exchange_per_toy)?];
        Ok(())
    }

    fn exchange(&mut self) -> (&mut [u32], &mut [R]) {
        (&mut self.counters, &mut self.exchange)
    }

    fn run(&mut self, kernel: Kernel, active: &[u32], dispatch: Dispatch) -> Result<f64, GpuError> {
        static RUNS: AtomicU32 = AtomicU32::new(0);
        let run = RUNS.fetch_add(1, Ordering::Relaxed);
        let input_file = self.program.with_file_name(format!("input-{run}"));
        let output_file = self.program.with_file_name(format!("output-{run}"));

        let mut input = Input::default();
        input.words(&self.packed.layout.words());
        input.words(&[dispatch.passes, dispatch.most_evaluations]);
        input.reals(&[dispatch.tolerance]);
        input.reals(&self.packed.reals);
        input.words(&self.packed.indices);
        input.reals(&self.settings);
        input.reals(&self.data);
        input.reals(&self.memory);
        input.words(&self.counters);
        input.reals(&self.exchange);
        input.words(active);
        std::fs::write(&input_file, input.bytes).unwrap();

        let kernel = match kernel {
            Kernel::Evaluate => "evaluate_toys",
            Kernel::Fit => "fit_toys",
        };
        let status = Command::new(self.program)
            .arg(kernel)
            .args([&input_file, &output_file])
            .status()
            .unwrap();
        assert!(status.success(), "{status}");

        let output = std::fs::read(&output_file).unwrap();
        let rest = take_reals(&output, &mut self.memory);
        let rest = take_words(rest, &mut self.counters);
        let rest = take_reals(rest, &mut self.exchange);
        assert!(rest.is_empty());
        std::fs::remove_file(input_file).unwrap();
        std::fs::remove_file(output_file).unwrap();
        Ok(0.0)
    }
}
