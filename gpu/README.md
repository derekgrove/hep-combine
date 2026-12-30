# hep-combine-gpu

The GPU part of [hep-combine](https://gitlab.cern.ch/dgrove/hep-combine): profile fits of thousands of toy datasets at
once, through Metal on macOS and CUDA on Linux and Windows. It is an implementation detail of `hep-combine --features
gpu`; its interface may change with any release.

- `kernels/nll.h`: the likelihood, its gradient and the minimizer, one source for all devices.
- `src/reference.rs`: the same algorithm in safe Rust, which devices are compared with.
- `src/plan.rs`: the arrays that go in and come out, and the checks on them.
- `src/driver.rs`: how a batch is split and continued until all fits are done.
- `src/metal`, `src/cuda`: the devices. Only their `ffi.rs` has `unsafe` code.

`cargo test` in this directory compares the reference, the GPU of the machine if it has one, and the CUDA kernels, which
a C++ compiler turns into a program for the CPU. The tests of `hep-combine --features gpu` compare them with its own
fits. The CUDA driver code has not run on an NVIDIA GPU yet.
