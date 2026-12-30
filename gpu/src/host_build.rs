//! The CUDA kernels without a GPU: compiled by the C++ compiler of the host and run thread by thread.
//!
//! This is as far as the double-precision kernels can be tested on a machine without an NVIDIA GPU. It covers the
//! source with its CUDA entry points and argument order, and the driver with a backend that copies its results. It
//! does not cover NVRTC and the driver library.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};

use crate::driver::{Backend, BatchArrays, DeviceFitter, Dispatch, Kernel};
use crate::packed::{interleaved_length, PackedModel};
use crate::{DeviceInfo, DeviceKind, FlatModel, GpuError, KERNEL_SOURCE};

/// The compiled program, or `None` if there is no C++ compiler here.
fn program() -> Option<Arc<PathBuf>> {
    static PROGRAM: OnceLock<Option<Arc<PathBuf>>> = OnceLock::new();
    PROGRAM.get_or_init(|| compile().map(Arc::new)).clone()
}

fn compile() -> Option<PathBuf> {
    // Store the host C++ test harness under the workspace's gitignored `target/` directory.
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("target")
        .join(format!("host_build_{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let source = directory.join("host_build.cpp");
    std::fs::write(&source, include_str!("host_build.cpp")).unwrap();
    std::fs::write(directory.join("nll.h"), KERNEL_SOURCE).unwrap();
    let program = directory.join("host_build");
    // no contraction, as for NVRTC; one kernel does not use all of the arguments they have in common
    let options = [
        "-std=c++14",
        "-O2",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-Werror",
    ];
    let output = Command::new("c++")
        .args(options)
        .arg("-o")
        .arg(&program)
        .arg(&source)
        .output();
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

/// A device that runs the program for every dispatch.
pub(crate) struct HostBackend {
    program: Arc<PathBuf>,
    packed: PackedModel,
    settings: Vec<f64>,
    data: Vec<f64>,
    memory: Vec<f64>,
    counters: Vec<u32>,
    exchange: Vec<f64>,
}

/// The fits of `model` with the host's build of the CUDA kernels, or `None` if there is no C++ compiler.
pub(crate) fn fitter(model: &FlatModel) -> Option<DeviceFitter<HostBackend>> {
    let program = program()?;
    let info = DeviceInfo {
        kind: DeviceKind::Cuda,
        name: "host build".to_owned(),
        precision_bits: 64,
    };
    let new_backend = |packed: &PackedModel| {
        Ok(HostBackend {
            program: Arc::clone(&program),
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

    fn reals(&mut self, values: &[f64]) {
        self.bytes.extend((values.len() as u64).to_ne_bytes());
        self.bytes
            .extend(values.iter().flat_map(|value| value.to_ne_bytes()));
    }
}

/// Fill `values` from the start of `bytes`, and return the rest.
fn take_words<'a>(bytes: &'a [u8], values: &mut [u32]) -> &'a [u8] {
    let (taken, rest) = bytes.split_at(size_of_val(values));
    for (value, bytes) in values.iter_mut().zip(taken.chunks_exact(4)) {
        *value = u32::from_ne_bytes(bytes.try_into().unwrap());
    }
    rest
}

fn take_reals<'a>(bytes: &'a [u8], values: &mut [f64]) -> &'a [u8] {
    let (taken, rest) = bytes.split_at(size_of_val(values));
    for (value, bytes) in values.iter_mut().zip(taken.chunks_exact(8)) {
        *value = f64::from_ne_bytes(bytes.try_into().unwrap());
    }
    rest
}

impl Backend for HostBackend {
    type Real = f64;

    /// Few, so that the tests have batches with several parts.
    fn most_toys(&self, _model: &PackedModel) -> usize {
        40
    }

    fn upload(&mut self, model: &PackedModel, batch: &BatchArrays) -> Result<(), GpuError> {
        let layout = &model.layout;
        let length = |per_toy| interleaved_length(batch.toys(), per_toy);
        self.settings = batch.settings.to_vec();
        self.data = vec![0.0; length(layout.data_per_toy)?];
        batch.write_data(layout, &mut self.data);
        self.memory = vec![0.0; length(layout.memory_per_toy)?];
        self.counters = vec![0; length(layout.counters_per_toy)?];
        self.exchange = vec![0.0; length(layout.exchange_per_toy)?];
        Ok(())
    }

    fn exchange(&mut self) -> (&mut [u32], &mut [f64]) {
        (&mut self.counters, &mut self.exchange)
    }

    fn run(&mut self, kernel: Kernel, active: &[u32], dispatch: Dispatch) -> Result<f64, GpuError> {
        static RUNS: AtomicU32 = AtomicU32::new(0);
        let run = RUNS.fetch_add(1, Ordering::Relaxed);
        let file = |name: &str| -> PathBuf {
            let directory: &Path = self.program.parent().unwrap();
            directory.join(format!("{name}-{run}"))
        };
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
        std::fs::write(file("input"), input.bytes).unwrap();
        let kernel = match kernel {
            Kernel::Evaluate => "evaluate_toys",
            Kernel::Fit => "fit_toys",
        };
        let mut command = Command::new(self.program.as_path());
        let status = command
            .arg(kernel)
            .arg(file("input"))
            .arg(file("output"))
            .status()
            .unwrap();
        assert!(status.success(), "{status}");
        let output = std::fs::read(file("output")).unwrap();
        let rest = take_reals(&output, &mut self.memory);
        let rest = take_words(rest, &mut self.counters);
        let rest = take_reals(rest, &mut self.exchange);
        assert!(rest.is_empty());
        std::fs::remove_file(file("input")).unwrap();
        std::fs::remove_file(file("output")).unwrap();
        Ok(0.0)
    }
}
