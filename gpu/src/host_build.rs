//! The CUDA kernels without a GPU: compiled by the C++ compiler of the host in both `double` and
//! `-DCUDA_SINGLE_PRECISION=1` (`float`) modes and run thread by thread.
//!
//! This is as far as the CUDA C++ kernels can be tested on a machine without an NVIDIA GPU. It covers the source with
//! its CUDA entry points, argument order, and absence of double promotion in single-precision mode, plus the driver
//! with a backend that copies its results. It does not cover NVRTC and the driver library.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};

use crate::driver::{Backend, BatchArrays, DeviceFitter, Dispatch, Kernel};
use crate::packed::{interleaved_length, PackedModel, Real};
use crate::{DeviceInfo, DeviceKind, FlatModel, GpuError, KERNEL_SOURCE};

pub(crate) trait HostReal: Real {
    const BYTE_LEN: usize;
    fn push_bytes(self, out: &mut Vec<u8>);
    fn from_bytes(bytes: &[u8]) -> Self;
}

impl HostReal for f64 {
    const BYTE_LEN: usize = 8;

    fn push_bytes(self, out: &mut Vec<u8>) {
        out.extend(self.to_ne_bytes());
    }

    fn from_bytes(bytes: &[u8]) -> Self {
        f64::from_ne_bytes(bytes.try_into().unwrap())
    }
}

impl HostReal for f32 {
    const BYTE_LEN: usize = 4;

    fn push_bytes(self, out: &mut Vec<u8>) {
        out.extend(self.to_ne_bytes());
    }

    fn from_bytes(bytes: &[u8]) -> Self {
        f32::from_ne_bytes(bytes.try_into().unwrap())
    }
}

/// The compiled double-precision program, or `None` if there is no C++ compiler here.
fn program_f64() -> Option<Arc<PathBuf>> {
    static PROGRAM: OnceLock<Option<Arc<PathBuf>>> = OnceLock::new();
    PROGRAM.get_or_init(|| compile(false).map(Arc::new)).clone()
}

/// The compiled single-precision (`-DCUDA_SINGLE_PRECISION=1`) program, or `None` if there is no C++ compiler here.
fn program_f32() -> Option<Arc<PathBuf>> {
    static PROGRAM: OnceLock<Option<Arc<PathBuf>>> = OnceLock::new();
    PROGRAM.get_or_init(|| compile(true).map(Arc::new)).clone()
}

fn compile(single_precision: bool) -> Option<PathBuf> {
    // Store the host C++ test harness under the workspace's gitignored `target/` directory.
    let suffix = if single_precision { "f32" } else { "f64" };
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("target")
        .join(format!("host_build_{}_{suffix}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let source = directory.join("host_build.cpp");
    std::fs::write(&source, include_str!("host_build.cpp")).unwrap();
    std::fs::write(directory.join("nll.h"), KERNEL_SOURCE).unwrap();
    let program = directory.join("host_build");
    // no contraction, as for NVRTC; `-Wdouble-promotion` ensures single-precision builds never promote to `double`
    let mut cmd = Command::new("c++");
    cmd.args([
        "-std=c++14",
        "-O2",
        "-ffp-contract=off",
        "-Wdouble-promotion",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-Werror",
    ]);
    if single_precision {
        cmd.arg("-DCUDA_SINGLE_PRECISION=1");
    }
    let output = cmd.arg("-o").arg(&program).arg(&source).output();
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

/// A device that runs the host-compiled program for every dispatch.
pub(crate) struct HostBackend<R> {
    program: Arc<PathBuf>,
    packed: PackedModel,
    model_reals: Vec<R>,
    settings: Vec<R>,
    data: Vec<R>,
    memory: Vec<R>,
    counters: Vec<u32>,
    exchange: Vec<R>,
}

/// The fits of `model` with the host's double-precision build of the CUDA kernels, or `None` without a C++ compiler.
pub(crate) fn fitter(model: &FlatModel) -> Option<DeviceFitter<HostBackend<f64>>> {
    fitter_with(model, program_f64()?, "host build (f64)", 64)
}

/// The fits of `model` with the host's single-precision (`-DCUDA_SINGLE_PRECISION=1`) build of the CUDA kernels.
pub(crate) fn fitter_f32(model: &FlatModel) -> Option<DeviceFitter<HostBackend<f32>>> {
    fitter_with(model, program_f32()?, "host build (f32)", 32)
}

fn fitter_with<R: HostReal>(
    model: &FlatModel,
    program: Arc<PathBuf>,
    name: &str,
    precision_bits: u32,
) -> Option<DeviceFitter<HostBackend<R>>> {
    let info = DeviceInfo {
        kind: DeviceKind::Cuda,
        name: name.to_owned(),
        precision_bits,
    };
    let new_backend = |packed: &PackedModel| {
        Ok(HostBackend {
            program: Arc::clone(&program),
            model_reals: packed.reals.iter().map(|&x| R::from_f64(x)).collect(),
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

    fn reals<R: HostReal>(&mut self, values: &[R]) {
        self.bytes.extend((values.len() as u64).to_ne_bytes());
        for &value in values {
            value.push_bytes(&mut self.bytes);
        }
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

fn take_reals<'a, R: HostReal>(bytes: &'a [u8], values: &mut [R]) -> &'a [u8] {
    let (taken, rest) = bytes.split_at(values.len() * R::BYTE_LEN);
    for (value, bytes) in values.iter_mut().zip(taken.chunks_exact(R::BYTE_LEN)) {
        *value = R::from_bytes(bytes);
    }
    rest
}

impl<R: HostReal> Backend for HostBackend<R> {
    type Real = R;

    /// Few, so that the tests have batches with several parts.
    fn most_toys(&self, _model: &PackedModel) -> usize {
        40
    }

    fn upload(&mut self, model: &PackedModel, batch: &BatchArrays) -> Result<(), GpuError> {
        let layout = &model.layout;
        let length = |per_toy| interleaved_length(batch.toys(), per_toy);
        self.settings = batch.settings.iter().map(|&x| R::from_f64(x)).collect();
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
        let file = |name: &str| -> PathBuf {
            let directory: &Path = self.program.parent().unwrap();
            directory.join(format!("{name}-{run}"))
        };
        let mut input = Input::default();
        input.words(&self.packed.layout.words());
        input.words(&[dispatch.passes, dispatch.most_evaluations]);
        input.reals(&[R::from_f64(dispatch.tolerance)]);
        input.reals(&self.model_reals);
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
