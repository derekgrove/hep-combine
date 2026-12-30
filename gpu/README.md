# hep-combine-gpu

The GPU part of [hep-combine](https://gitlab.cern.ch/dgrove/hep-combine): profile fits of thousands of toy datasets at
once, through Metal on macOS and CUDA on Linux and Windows. It is an implementation detail of `hep-combine --features
gpu`; its interface may change with any release.

- `kernels/nll.h`: the likelihood, its gradient and the minimizer, one source for all devices.
- `src/reference.rs`: the same algorithm in safe Rust, which devices are compared with.
- `src/plan.rs`: the arrays that go in and come out, and the checks on them.
- `src/driver.rs`: how a batch is split and continued until all fits are done.
- `src/metal`, `src/cuda`: the devices. Only their `ffi.rs` has `unsafe` code.

## Precision

| Device | Numbers |
|---|---|
| Apple GPUs | 32 bits: they have no others |
| NVIDIA GPUs with fast doubles (V100, A100, H100, B200) | 64 bits |
| other NVIDIA GPUs (Tesla T4, L4, A10, GeForce RTX) | 32 bits: their doubles are 32 or 64 times as slow |
| the reference | 32 bits |

CUDA decides by the ratio of the two speeds that the driver reports: up to 4 it takes doubles. In 32 bits the yields of a
bin are summed as pairs of numbers and the likelihood is a deviance without cancellations, so the end points are as good
a guess in both. What counts is computed by `hep-combine` in double precision.

## Tests

`cargo test` in this directory compares the reference, the GPU of the machine if it has one, and the CUDA kernels in both
precisions, which a C++ compiler turns into programs for the CPU. The tests of `hep-combine --features gpu` compare them
with its own fits. Both have been run on an Apple M5 (Metal 4) and on an NVIDIA Tesla T4 (CUDA, 32 bits); the times are in
[the benchmarks](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/VALIDATION_AND_BENCHMARKS.md#fits-of-toys-on-a-gpu).
