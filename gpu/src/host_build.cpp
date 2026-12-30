// The CUDA kernels of `kernels/nll.h` on the host, one thread after the other: see `host_build.rs`.
//
//   host_build <kernel> <input file> <output file>
//
// The input file has the arguments of the kernel in their order, every array after its length. The output file gets
// the three arrays that a kernel writes to. The files have all real numbers in double precision, whatever `real` is.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// What NVRTC provides, and what `nll.h` asks for in a host build.
#define HOST_BUILD 1
#define __device__
#define __global__
using std::copysign;
using std::exp;
using std::fabs;
using std::fma;
using std::isfinite;
using std::ldexp;
using std::log;
using std::rint;
using std::sqrt;
struct ThreadPosition {
    unsigned int x;
};
static ThreadPosition blockIdx = {0};
static ThreadPosition blockDim = {1};
static ThreadPosition threadIdx = {0};

/// Stop where a GPU could not load four numbers at once.
static void require_alignment(const void* address, std::size_t alignment) {
    if (reinterpret_cast<std::uintptr_t>(address) % alignment != 0) {
        std::fprintf(stderr, "a load or store of four numbers is not aligned to %zu bytes\n", alignment);
        std::abort();
    }
}

#include "nll.h"

template <typename T>
static std::vector<T> read_array(std::FILE* file) {
    std::uint64_t length = 0;
    if (std::fread(&length, sizeof length, 1, file) != 1) {
        std::exit(2);
    }
    std::vector<T> values(length);
    if (std::fread(values.data(), sizeof(T), length, file) != length) {
        std::exit(2);
    }
    return values;
}

static std::vector<real> read_reals(std::FILE* file) {
    std::vector<double> values = read_array<double>(file);
    return std::vector<real>(values.begin(), values.end());
}

template <typename T>
static void write_array(std::FILE* file, const std::vector<T>& values) {
    if (std::fwrite(values.data(), sizeof(T), values.size(), file) != values.size()) {
        std::exit(3);
    }
}

static void write_reals(std::FILE* file, const std::vector<real>& values) {
    write_array(file, std::vector<double>(values.begin(), values.end()));
}

int main(int count, char** arguments) {
    if (count != 4) {
        return 1;
    }
    std::FILE* input = std::fopen(arguments[2], "rb");
    if (input == nullptr) {
        return 2;
    }
    std::vector<uint> layout_words = read_array<uint>(input);
    std::vector<uint> evaluations = read_array<uint>(input);
    std::vector<real> tolerance = read_reals(input);
    std::vector<real> model = read_reals(input);
    std::vector<uint> index = read_array<uint>(input);
    std::vector<real> settings = read_reals(input);
    std::vector<real> data = read_reals(input);
    std::vector<real> memory = read_reals(input);
    std::vector<uint> counters = read_array<uint>(input);
    std::vector<real> exchange = read_reals(input);
    std::vector<uint> active_toys = read_array<uint>(input);
    std::fclose(input);

    Layout layout;
    if (layout_words.size() * sizeof(uint) != sizeof layout) {
        return 4;
    }
    std::memcpy(&layout, layout_words.data(), sizeof layout);
    const Dispatch dispatch = {evaluations[0], evaluations[1], tolerance[0]};
    auto kernel = std::strcmp(arguments[1], "fit_toys") == 0 ? fit_toys : evaluate_toys;
    uint threads = uint(active_toys.size());
    // a GPU also starts threads that fill the last block, which must do nothing
    for (blockIdx.x = 0; blockIdx.x < threads + 3; ++blockIdx.x) {
        kernel(&layout, dispatch, model.data(), index.data(), settings.data(), data.data(), memory.data(),
               counters.data(), exchange.data(), active_toys.data(), threads);
    }

    std::FILE* output = std::fopen(arguments[3], "wb");
    if (output == nullptr) {
        return 3;
    }
    write_reals(output, memory);
    write_array(output, counters);
    write_reals(output, exchange);
    return std::fclose(output);
}
