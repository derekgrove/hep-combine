// The profile fit of one toy dataset: a binned likelihood with its gradient, and the L-BFGS minimizer around it.
//
// One thread fits one toy. All threads run the same model, so everything that describes the model is read by every
// thread at the same address. What belongs to a toy is stored interleaved with 31 others, the threads that a GPU runs
// in lockstep, and four numbers at a time: first numbers 0 to 3 of each of these toys, then 4 to 7 of each, and so on.
// So 32 threads read neighbouring numbers, and a loop over bins or parameters reads four of them at once. For this,
// every array starts at a multiple of four and is padded with zeros to a multiple of four.
//
// The same source is compiled by
//   - Metal on macOS, in single precision (Apple GPUs have no doubles),
//   - CUDA (NVRTC) on Linux and Windows, in double precision, or in single precision (`CUDA_SINGLE_PRECISION`) for GPUs
//     that are slow with doubles,
//   - a C++14 compiler, for the tests, in both precisions: `src/host_build.cpp` defines what CUDA has and C++ lacks,
//     and `HOST_BUILD`.
// `src/reference.rs` is the same algorithm in safe Rust, in single precision.
//
// Single precision is enough because no large numbers are subtracted after they have been rounded:
//   - a yield is summed as a pair of numbers (`two_sum`) and the observed count is taken from that pair, so that the
//     residual mu - n has the precision of the cells, not that of the sum;
//   - a normalisation factor is exp(E) = 1 + expm1(E), kept as a pair;
//   - the Poisson term is the deviance n * (u - log(1 + u)) with u = (mu - n) / n, which is 0 at mu = n;
//   - the fit follows slopes. Values of the likelihood only reject steps that are clearly wrong.
// This needs a compiler that does not reorder floating-point operations: the Metal library is built in its safe math
// mode. The likelihood values quoted for a toy never come from here: the host recomputes them in double precision.

// ---------------------------------------------------------------------------------------------------------------------
// Compilers
// ---------------------------------------------------------------------------------------------------------------------

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

typedef ulong offset_t;
#define FUNCTION static inline
#define SHARED const device  // read-only, one copy for all toys
#define SETTINGS constant    // the same, for a small structure
#define PER_TOY device       // written by the toy it belongs to
#define LOCAL thread

#else

typedef unsigned int uint;
typedef unsigned long long offset_t;
#define FUNCTION __device__ static inline
#define SHARED const
#define SETTINGS const
#define PER_TOY
#define LOCAL

#endif

// ---------------------------------------------------------------------------------------------------------------------
// Precision
//
// exp(x) is infinite for x above `MAX_EXPONENT_ARG` and 0 below `MIN_EXPONENT_ARG`. The series have as many terms as
// matter: the first one left out of exp(x) - 1, with |x| <= log(2) / 2, is below 0.347^10 / 10! = 7e-12 in single and
// 0.347^18 / 18! = 9e-25 in double precision, and that of u - log(1 + u), with |u| < 0.05, below 0.05^9 / 9 = 2e-13 and
// 0.05^14 / 14 = 4e-20. Below `SMALL_EDM`, rounding errors may keep a fit from getting closer to the minimum.
// ---------------------------------------------------------------------------------------------------------------------

#if defined(__METAL_VERSION__) || defined(CUDA_SINGLE_PRECISION)

typedef float real;
#define REAL_EPSILON 1.1920929e-7f
#define MAX_EXPONENT_ARG 88.72283f
#define MIN_EXPONENT_ARG (-104.0f)
#define EXPONENTIAL_TERMS 9
#define DEVIANCE_TERMS 8
#define SMALL_EDM 1e-6f

#else

typedef double real;
#define REAL_EPSILON 2.220446049250313e-16
#define MAX_EXPONENT_ARG 709.782712893384
#define MIN_EXPONENT_ARG (-745.1332191019412)
#define EXPONENTIAL_TERMS 17
#define DEVIANCE_TERMS 13
#define SMALL_EDM 1e-12

#endif

#if defined(INFINITY)
#define REAL_INFINITY real(INFINITY)
#else  // NVRTC has no <math.h>
#define REAL_INFINITY real(__int_as_float(0x7f800000))
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Constants shared with the host (`src/plan.rs` and `src/packed.rs`)
// ---------------------------------------------------------------------------------------------------------------------

/// Toys that are interleaved: the threads that a GPU runs in lockstep.
#define TOYS_PER_GROUP 32
/// Numbers of a toy, or of the model, that are read at once.
#define LANES 4
/// Steps the minimizer remembers.
#define HISTORY 5
/// `strip_template` of cells whose shape is constant.
#define NO_TEMPLATE 0xffffffffu
/// Combine's floor of a morphed template bin.
#define SMALLEST_SHAPE real(1e-9)

enum BinFlag {
    BIN_IS_MASKED = 1,         // its data are not in the likelihood
    BIN_HAS_SHIFT = 2,         // it has a Barlow-Beeston-lite parameter
    BIN_SHIFT_IS_FROZEN = 4    // which is held at `shift_frozen`
};

enum TemplateFlag {
    TEMPLATE_IS_LOG = 1,       // morph the logarithm of the bins (shapeN)
    TEMPLATE_IS_DENSITY = 2    // divide by the sum of the bins
};

enum FitStatus {
    FIT_STARTS = 0,            // the host has put a new start at `host_point`
    FIT_RUNS = 1,              // the trial point is the start, or a step from the last accepted point
    FIT_CONVERGED = 2,         // the estimated distance to the minimum is below the tolerance
    FIT_STALLED = 3,           // rounding errors keep the fit from getting closer near a minimum
    FIT_FAILED = 4             // no likelihood at the start, or no way down from the accepted point
};

/// Where every array starts: `*_at` counts elements of the buffer the array is in. The host fills it in (`Layout` in
/// `src/packed.rs` has the same fields in the same order, which a test checks).
struct Layout {
    // sizes
    uint parameters;
    uint drives;
    uint groups;
    uint channels;
    uint gaussian_constraints;
    uint poisson_constraints;
    // numbers per toy, and per setting, in the buffers
    uint data_per_toy;
    uint memory_per_toy;
    uint counters_per_toy;
    uint exchange_per_toy;
    uint numbers_per_setting;
    // index arrays of the model
    uint drive_parameter_at;
    uint term_start_at;
    uint term_drive_at;
    uint group_factor_start_at;
    uint factor_parameter_at;
    uint channel_bin_start_at;
    uint channel_strip_start_at;
    uint channel_cell_start_at;
    uint strip_group_at;
    uint strip_template_at;
    uint template_flags_at;
    uint template_base_start_at;
    uint template_morph_start_at;
    uint template_effect_start_at;
    uint morph_drive_at;
    uint bin_flags_at;
    uint gaussian_parameter_at;
    uint poisson_parameter_at;
    // real arrays of the model
    uint drive_scale_at;
    uint drive_region_at;
    uint term_linear_at;
    uint term_smooth_at;
    uint cell_yield_at;
    uint cell_variance_at;
    uint template_base_at;
    uint effects_at;
    uint shift_lower_at;
    uint shift_upper_at;
    uint shift_frozen_at;
    uint gaussian_weight_down_at;
    uint gaussian_weight_up_at;
    // a setting of the fit
    uint lower_at;
    uint upper_at;
    uint is_poi_at;
    uint metric_poi_free_at;
    uint metric_poi_held_at;
    // the data of a toy
    uint observed_at;
    uint shift_observed_at;
    uint global_observed_at;
    // the working memory of a toy: the minimizer
    uint point_at;
    uint gradient_at;
    uint trial_at;
    uint trial_gradient_at;
    uint direction_at;
    uint residual_at;
    uint is_free_at;
    uint steps_at;
    uint changes_at;
    uint inverse_curvature_at;
    uint projection_at;
    uint nll_at;
    uint slope_at;
    uint step_at;
    uint distance_at;
    // the working memory of a toy: the likelihood
    uint drive_value_at;
    uint drive_smooth_at;
    uint drive_smooth_slope_at;
    uint drive_adjoint_at;
    uint group_high_at;
    uint group_low_at;
    uint group_exponential_at;
    uint group_adjoint_at;
    uint strip_high_at;
    uint strip_low_at;
    uint strip_inverse_total_at;
    uint shape_at;
    uint bin_slope_at;
    uint bin_error_slope_at;
    // the counters of a toy
    uint status_at;
    uint setting_at;
    uint evaluations_at;
    uint iterations_at;
    uint remembered_at;
    uint newest_at;
    uint shrinks_at;
    uint stalls_at;
    // what the host and a toy exchange: a point, and the step left to take there (`fit_toys`) or the likelihood and its
    // gradient, in the place of the step (`evaluate_toys`)
    uint host_point_at;
    uint host_step_at;
    uint host_nll_at;
};

// ---------------------------------------------------------------------------------------------------------------------
// Four numbers at a time
// ---------------------------------------------------------------------------------------------------------------------

#if defined(__METAL_VERSION__)

typedef float4 real4;
FUNCTION real4 all4(real x) { return real4(x); }
FUNCTION real4 load4(const device real* from) { return *(const device real4*)from; }
FUNCTION void store4(device real* to, real4 values) { *(device real4*)to = values; }

#else

/// Aligned, so that a GPU loads and stores all four numbers with one instruction, or two if they are doubles.
struct alignas(16) real4 {
    real lane[LANES];
    __device__ real& operator[](uint i) { return lane[i]; }
    __device__ real operator[](uint i) const { return lane[i]; }
};
FUNCTION real4 make4(real a, real b, real c, real d) {
    real4 v = {{a, b, c, d}};
    return v;
}
FUNCTION real4 all4(real x) { return make4(x, x, x, x); }

#if defined(HOST_BUILD)
// Number by number, as C++ wants it, but only from where a GPU could load all four.
FUNCTION real4 load4(const real* from) {
    require_alignment(from, alignof(real4));
    return make4(from[0], from[1], from[2], from[3]);
}
FUNCTION void store4(real* to, real4 values) {
    require_alignment(to, alignof(real4));
    for (uint i = 0; i < LANES; ++i) {
        to[i] = values[i];
    }
}
#else
FUNCTION real4 load4(const real* from) { return *(const real4*)from; }
FUNCTION void store4(real* to, real4 values) { *(real4*)to = values; }
#endif

FUNCTION real4 operator+(real4 a, real4 b) { return make4(a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]); }
FUNCTION real4 operator-(real4 a, real4 b) { return make4(a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]); }
FUNCTION real4 operator*(real4 a, real4 b) { return make4(a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]); }
FUNCTION real4 fma(real4 a, real4 b, real4 c) {
    return make4(fma(a[0], b[0], c[0]), fma(a[1], b[1], c[1]), fma(a[2], b[2], c[2]), fma(a[3], b[3], c[3]));
}

#endif

/// sum + a0 b0 + a1 b1 + a2 b2 + a3 b3.
FUNCTION real add_products(real sum, real4 a, real4 b) {
    return fma(a[3], b[3], fma(a[2], b[2], fma(a[1], b[1], fma(a[0], b[0], sum))));
}

// ---------------------------------------------------------------------------------------------------------------------
// A toy
// ---------------------------------------------------------------------------------------------------------------------

/// One toy: the model, and the first of the toy's interleaved numbers in every buffer.
struct Toy {
    SETTINGS Layout* layout;
    SHARED real* model;
    SHARED uint* index;
    SHARED real* setting;
    SHARED real* data;
    PER_TOY real* memory;
    PER_TOY uint* counters;
    PER_TOY real* exchange;
};

/// Where the numbers of toy `toy` start in a buffer with `per_toy` numbers of each, a multiple of four. A buffer may
/// have more than 2^32 numbers, unlike those of one toy.
FUNCTION offset_t first_number(uint toy, uint per_toy) {
    return offset_t(toy / TOYS_PER_GROUP) * offset_t(TOYS_PER_GROUP) * offset_t(per_toy) +
           offset_t(toy % TOYS_PER_GROUP) * offset_t(LANES);
}

/// Where number `item` of a toy is, from the toy's first one.
FUNCTION offset_t interleaved(uint item) {
    return offset_t(item / LANES) * offset_t(LANES * TOYS_PER_GROUP) + offset_t(item % LANES);
}

FUNCTION real data_of(LOCAL const Toy& t, uint item) { return t.data[interleaved(item)]; }
FUNCTION PER_TOY real& memory_of(LOCAL const Toy& t, uint item) { return t.memory[interleaved(item)]; }
FUNCTION PER_TOY uint& counter_of(LOCAL const Toy& t, uint item) { return t.counters[interleaved(item)]; }
FUNCTION PER_TOY real& exchange_of(LOCAL const Toy& t, uint item) { return t.exchange[interleaved(item)]; }

/// Four consecutive numbers of a toy's memory, from a multiple of four on.
FUNCTION real4 load_memory(LOCAL const Toy& t, uint item) {
    return load4(t.memory + offset_t(item) * offset_t(TOYS_PER_GROUP));
}
FUNCTION void store_memory(LOCAL const Toy& t, uint item, real4 values) {
    store4(t.memory + offset_t(item) * offset_t(TOYS_PER_GROUP), values);
}

// ---------------------------------------------------------------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------------------------------------------------------------

/// The unevaluated sum high + low, with |low| much smaller than |high|: twice the precision of `Number`, which is
/// `real` or `real4`.
template <typename Number>
struct PairOf {
    Number high;
    Number low;
};
typedef PairOf<real> Pair;
typedef PairOf<real4> Pair4;

FUNCTION real larger(real a, real b) { return a > b ? a : b; }
FUNCTION real clamped(real x, real lower, real upper) { return x < lower ? lower : (x > upper ? upper : x); }

/// Knuth's error-free sum: high + low = a + b exactly.
template <typename Number>
FUNCTION PairOf<Number> two_sum(Number a, Number b) {
    PairOf<Number> sum;
    sum.high = a + b;
    Number b_part = sum.high - a;
    sum.low = (a - (sum.high - b_part)) + (b - b_part);
    return sum;
}

/// a + b, for a running sum. A sum that is infinite stays so, where `two_sum` would subtract infinities.
FUNCTION Pair add(Pair a, real b) {
    if (!isfinite(a.high) || !isfinite(b)) {
        Pair non_finite = {a.high + b, real(0)};
        return non_finite;
    }
    Pair sum = two_sum(a.high, b);
    sum.low = sum.low + a.low;
    return sum;
}

/// The same for four sums, without the care for infinities: the low part of an infinite sum has no meaning.
FUNCTION Pair4 add4(Pair4 a, real4 b) {
    Pair4 sum = two_sum(a.high, b);
    sum.low = sum.low + a.low;
    return sum;
}

/// a * b.
FUNCTION Pair multiply(Pair a, real b) {
    Pair product;
    product.high = a.high * b;
    if (!isfinite(product.high)) {
        product.low = real(0);
        return product;
    }
    product.low = fma(a.high, b, -product.high) + a.low * b;
    return product;
}

/// a / b.
FUNCTION Pair divide(Pair a, Pair b) {
    Pair quotient;
    quotient.high = a.high / b.high;
    if (!isfinite(quotient.high)) {
        quotient.low = real(0);
        return quotient;
    }
    real remainder = fma(-quotient.high, b.high, a.high) + (a.low - quotient.high * b.low);
    quotient.low = remainder / b.high;
    return quotient;
}

/// exp(x) as 2^k (1 + expm1(rest)): the library's exponential is wrong by up to 4 units in the last place, which would
/// scale all cells that share the factor in the same direction.
FUNCTION Pair exponential(real x) {
    if (!(x == x)) {
        Pair nan_pair = {x, x};
        return nan_pair;
    }
    if (x > MAX_EXPONENT_ARG) {
        Pair inf_pair = {REAL_INFINITY, real(0)};
        return inf_pair;
    }
    if (x < MIN_EXPONENT_ARG) {
        Pair zero_pair = {real(0), real(0)};
        return zero_pair;
    }
    const real log2_high = real(0.693145751953125);  // few bits, so that power * log2_high is exact
    const real log2_low = real(1.42860682030941723212e-6);
    real power = rint(x / (log2_high + log2_low));
    real rest = (x - power * log2_high) - power * log2_low;
    real series = real(1);
    for (int term = EXPONENTIAL_TERMS; term > 1; --term) {
        series = fma(rest * series, real(1) / real(term), real(1));
    }
    // 2^k in two factors: just below the largest number, 2^k itself is infinite while 2^k (1 + expm1(rest)) is not
    int k = int(power);
    real first_scale = ldexp(real(1), k / 2);
    real second_scale = ldexp(real(1), k - k / 2);
    Pair unscaled = two_sum(real(1), rest * series);
    Pair scaled = {unscaled.high * first_scale * second_scale, unscaled.low * first_scale * second_scale};
    if (!isfinite(scaled.high)) {
        scaled.low = real(0);
    }
    return scaled;
}

// ---------------------------------------------------------------------------------------------------------------------
// Yields
// ---------------------------------------------------------------------------------------------------------------------

/// The interpolation of every systematic effect. A drive is a nuisance parameter with the scale and the smooth region
/// of an interpolation: x = scale * theta, and an effect is linear * x + smooth * w(x), with
///   w(x) = x h(x / region), h(t) = (3 t^5 - 10 t^3 + 15 t) / 8   inside the region,
///   w(x) = |x|                                                    outside of it.
FUNCTION void compute_drives(LOCAL const Toy& t, uint point_at) {
    SETTINGS Layout& at = *t.layout;
    for (uint drive = 0; drive < at.drives; ++drive) {
        real theta = memory_of(t, point_at + t.index[at.drive_parameter_at + drive]);
        real x = t.model[at.drive_scale_at + drive] * theta;
        real region = t.model[at.drive_region_at + drive];
        real smooth = fabs(x);
        real smooth_slope = copysign(real(1), x);
        if (fabs(x) < region) {
            real u = x / region;
            real u2 = u * u;
            real h = u * (real(15) + u2 * (real(3) * u2 - real(10))) / real(8);
            real u_times_h_slope = u * real(1.875) * (real(1) - u2) * (real(1) - u2);
            smooth = x * h;
            smooth_slope = h + u_times_h_slope;
        }
        memory_of(t, at.drive_value_at + drive) = x;
        memory_of(t, at.drive_smooth_at + drive) = smooth;
        memory_of(t, at.drive_smooth_slope_at + drive) = smooth_slope;
        memory_of(t, at.drive_adjoint_at + drive) = real(0);
    }
}

/// The normalisation factor of every group of cells: exp(sum of its lnN effects) times its free factors (rateParams
/// and the signal strength). Four groups are summed at once: a term is a drive with its effects on each of them.
FUNCTION void compute_group_factors(LOCAL const Toy& t, uint point_at) {
    SETTINGS Layout& at = *t.layout;
    for (uint first = 0; first < at.groups; first += LANES) {
        real4 exponent = all4(real(0));
        uint end_term = t.index[at.term_start_at + first / LANES + 1];
        for (uint term = t.index[at.term_start_at + first / LANES]; term < end_term; ++term) {
            uint drive = t.index[at.term_drive_at + term];
            real4 value = all4(memory_of(t, at.drive_value_at + drive));
            real4 smooth = all4(memory_of(t, at.drive_smooth_at + drive));
            exponent = fma(value, load4(t.model + at.term_linear_at + term * LANES), exponent);
            exponent = fma(smooth, load4(t.model + at.term_smooth_at + term * LANES), exponent);
        }
        for (uint lane = 0; lane < LANES && first + lane < at.groups; ++lane) {
            uint group = first + lane;
            Pair factor = exponential(exponent[lane]);
            memory_of(t, at.group_exponential_at + group) = factor.high;
            uint end_factor = t.index[at.group_factor_start_at + group + 1];
            for (uint f = t.index[at.group_factor_start_at + group]; f < end_factor; ++f) {
                factor = multiply(factor, memory_of(t, point_at + t.index[at.factor_parameter_at + f]));
            }
            memory_of(t, at.group_high_at + group) = factor.high;
            memory_of(t, at.group_low_at + group) = factor.low;
        }
        store_memory(t, at.group_adjoint_at + first, all4(real(0)));
    }
}

/// The bins and strips of a channel. A strip is a cell in every bin; its cells share a normalisation factor and a
/// template. Arrays over the bins have `stride` numbers, `bins` rounded up to a multiple of four.
struct Channel {
    uint first_bin;
    uint bins;
    uint stride;
    uint first_strip;
    uint strips;
    uint first_cell;
};

FUNCTION Channel channel_at(LOCAL const Toy& t, uint i) {
    SETTINGS Layout& at = *t.layout;
    Channel channel;
    channel.first_bin = t.index[at.channel_bin_start_at + i];
    channel.bins = t.index[at.channel_bin_start_at + i + 1] - channel.first_bin;
    channel.stride = (channel.bins + LANES - 1) / LANES * LANES;
    channel.first_strip = t.index[at.channel_strip_start_at + i];
    channel.strips = t.index[at.channel_strip_start_at + i + 1] - channel.first_strip;
    channel.first_cell = t.index[at.channel_cell_start_at + i];
    return channel;
}

/// A template of a strip and its morphs. The effects of a morph are `stride` linear ones and then as many smooth ones.
struct Template {
    bool is_log;
    bool is_density;
    uint base_at;
    uint effects_at;
    uint first_morph;
    uint morphs;
};

FUNCTION Template template_at(LOCAL const Toy& t, uint i) {
    SETTINGS Layout& at = *t.layout;
    uint flags = t.index[at.template_flags_at + i];
    Template found;
    found.is_log = (flags & TEMPLATE_IS_LOG) != 0;
    found.is_density = (flags & TEMPLATE_IS_DENSITY) != 0;
    found.base_at = at.template_base_at + t.index[at.template_base_start_at + i];
    found.effects_at = at.effects_at + t.index[at.template_effect_start_at + i];
    found.first_morph = t.index[at.template_morph_start_at + i];
    found.morphs = t.index[at.template_morph_start_at + i + 1] - found.first_morph;
    return found;
}

/// The bin of a template with nominal value `base`, moved by `shift`. Below the floor of linear morphing it is
/// `-SMALLEST_SHAPE`: the size is that of the bin, and the sign says that it does not move with the shift. A bin exactly
/// at the floor does, as in the likelihood of the host.
FUNCTION real morphed(LOCAL const Template& shape, real base, real shift) {
    if (shape.is_log) {
        return base > real(0) ? base * exp(shift) : real(0);
    }
    real moved = base + shift;
    return moved < SMALLEST_SHAPE ? -SMALLEST_SHAPE : moved;
}

/// The bins of a morphed template, before they are normalised, in `shape_at` (see `morphed`). Returns their sum.
FUNCTION Pair compute_template(LOCAL const Toy& t, LOCAL const Channel& channel, LOCAL const Template& shape,
                               uint shape_at) {
    SETTINGS Layout& at = *t.layout;
    Pair total = {real(0), real(0)};
    for (uint first = 0; first < channel.bins; first += LANES) {
        real4 shift = all4(real(0));
        for (uint morph = 0; morph < shape.morphs; ++morph) {
            uint drive = t.index[at.morph_drive_at + shape.first_morph + morph];
            SHARED real* effects = t.model + shape.effects_at + 2 * morph * channel.stride + first;
            shift = fma(all4(memory_of(t, at.drive_value_at + drive)), load4(effects), shift);
            shift = fma(all4(memory_of(t, at.drive_smooth_at + drive)), load4(effects + channel.stride), shift);
        }
        real4 base = load4(t.model + shape.base_at + first);
        real4 bins = all4(real(0));
        for (uint lane = 0; lane < LANES; ++lane) {
            if (first + lane < channel.bins) {
                bins[lane] = morphed(shape, base[lane], shift[lane]);
                total = add(total, fabs(real(bins[lane])));
            }
        }
        store_memory(t, shape_at + first, bins);
    }
    return total;
}

// ---------------------------------------------------------------------------------------------------------------------
// Bins
// ---------------------------------------------------------------------------------------------------------------------

/// The likelihood of a bin at the best value of its Barlow-Beeston-lite parameter, and its slopes in the summed yield
/// of the cells and in their combined MC error.
struct BinTerm {
    real nll;
    real slope;
    real error_slope;
};

/// n (u - log(1 + u)) for n = `observed` > 0 and mu > 0, with u = (mu - n) / n. The sum 1 + u = mu / n is only exact
/// enough for mu > n, so the caller also gives its inverse n / mu.
FUNCTION real poisson_deviance(real observed, real u, real inverse_ratio) {
    if (u >= real(0.05)) {
        return observed * (u - log(real(1) + u));
    }
    if (u <= real(-0.05)) {
        return observed * (u + log(inverse_ratio));
    }
    real series = real(0);
    for (int power = DEVIANCE_TERMS; power >= 2; --power) {
        series = fma(-u, series, real(1) / real(power));
    }
    return observed * u * u * series;
}

/// The Poisson term of a bin whose expected yield exceeds the observed count by `excess`.
FUNCTION BinTerm data_term(real excess, real observed) {
    BinTerm term = {real(0), real(0), real(0)};
    real expected = observed + excess;
    if (observed == real(0)) {
        // a sum below zero counts as zero, where nothing changes with the yield
        if (expected >= real(0)) {
            term.nll = expected;
            term.slope = real(1);
        }
    } else if (expected > real(0)) {
        term.nll = poisson_deviance(observed, excess / observed, observed / expected);
        term.slope = excess / expected;
    } else {
        term.nll = REAL_INFINITY;
    }
    return term;
}

/// The likelihood of a bin with summed cell yield V (`yield`) and MC variance T^2 (`variance`). It is infinite where
/// these are no numbers.
///
/// Its parameter x shifts the expected yield to mu = V + T x and is constrained by (x - g)^2 / 2. At the minimum in x,
/// x = g - T s, where s = 1 - n / mu is the slope of the likelihood in V. With m = V + T g, the yield at x = g, this is
///   T^2 s^2 - (m + T^2) s + (m - n) = 0,
/// whose smaller root is the solution. Written for s instead of x, the only difference of large numbers is m - n,
/// which `yield` has the precision for. With the square root R = sqrt((m - T^2)^2 + 4 T^2 n) of the discriminant,
///   s = 2 (m - n) / (m + T^2 + R)   and   n / mu = 1 - s = (R - (m - T^2) + 2 n) / (m + T^2 + R),
/// where 1 - s itself would lose everything if mu is much larger than n.
FUNCTION BinTerm profile_bin(LOCAL const Toy& t, uint bin, Pair yield, real variance) {
    SETTINGS Layout& at = *t.layout;
    uint flags = t.index[at.bin_flags_at + bin];
    real observed = data_of(t, at.observed_at + bin);
    bool is_masked = (flags & BIN_IS_MASKED) != 0;
    bool has_shift = (flags & BIN_HAS_SHIFT) != 0;
    if (!is_masked && !(isfinite(yield.high) && (isfinite(variance) || !has_shift))) {
        BinTerm overflow = {REAL_INFINITY, real(1), real(0)};
        return overflow;
    }
    if (!has_shift) {
        if (is_masked) {
            BinTerm none = {real(0), real(0), real(0)};
            return none;
        }
        Pair excess = add(yield, -observed);
        return data_term(excess.high + excess.low, observed);
    }

    real centre = data_of(t, at.shift_observed_at + bin);
    real lower = t.model[at.shift_lower_at + bin];
    real upper = t.model[at.shift_upper_at + bin];
    bool is_frozen = (flags & BIN_SHIFT_IS_FROZEN) != 0;
    real error = sqrt(variance);
    real shift = is_frozen ? t.model[at.shift_frozen_at + bin] : clamped(centre, lower, upper);

    if (!is_masked && !is_frozen && error > real(0)) {
        Pair excess = add(add(yield, error * centre), -observed);
        real difference = excess.high + excess.low;  // m - n
        real unshifted = observed + difference;      // m
        real m_plus_t2 = unshifted + variance;
        real m_minus_t2 = unshifted - variance;
        real root = sqrt(m_minus_t2 * m_minus_t2 + real(4) * variance * observed);
        real slope = real(0);
        real inverse_ratio = real(1);  // n / mu
        if (m_plus_t2 < real(0)) {
            slope = (m_plus_t2 - root) / (real(2) * variance);
            inverse_ratio = real(1) - slope;
        } else if (m_plus_t2 + root != real(0)) {
            real root_minus_m = m_minus_t2 > real(0) ? real(4) * variance * observed / (root + m_minus_t2)
                                                     : root - m_minus_t2;
            slope = real(2) * difference / (m_plus_t2 + root);
            inverse_ratio = (root_minus_m + real(2) * observed) / (m_plus_t2 + root);
        }
        real free_shift = centre - error * slope;
        if (free_shift >= lower && free_shift <= upper) {
            BinTerm term;
            term.nll = observed == real(0) ? larger(unshifted - variance * slope, real(0))
                                           : poisson_deviance(observed, slope / inverse_ratio, inverse_ratio);
            term.nll += real(0.5) * variance * slope * slope;
            term.slope = slope;
            term.error_slope = slope * free_shift / error;
            return term;
        }
        shift = clamped(free_shift, lower, upper);
    }

    BinTerm term = {real(0), real(0), real(0)};
    if (!is_masked) {
        Pair excess = add(add(yield, error * shift), -observed);
        term = data_term(excess.high + excess.low, observed);
        term.error_slope = error > real(0) ? term.slope * shift / error : real(0);
    }
    term.nll += real(0.5) * (shift - centre) * (shift - centre);
    return term;
}

// ---------------------------------------------------------------------------------------------------------------------
// The likelihood and its gradient
// ---------------------------------------------------------------------------------------------------------------------

/// The templates of a channel, and what the cells of every strip are multiplied by.
FUNCTION void compute_strips(LOCAL const Toy& t, LOCAL const Channel& channel) {
    SETTINGS Layout& at = *t.layout;
    for (uint strip = 0; strip < channel.strips; ++strip) {
        uint group = t.index[at.strip_group_at + channel.first_strip + strip];
        uint template_index = t.index[at.strip_template_at + channel.first_strip + strip];
        Pair factor = {memory_of(t, at.group_high_at + group), memory_of(t, at.group_low_at + group)};
        real inverse_total = real(1);
        if (template_index != NO_TEMPLATE) {
            Template shape = template_at(t, template_index);
            Pair total = compute_template(t, channel, shape, at.shape_at + strip * channel.stride);
            if (shape.is_density) {
                factor = divide(factor, total);
                inverse_total = real(1) / total.high;
            }
        }
        memory_of(t, at.strip_high_at + strip) = factor.high;
        memory_of(t, at.strip_low_at + strip) = factor.low;
        memory_of(t, at.strip_inverse_total_at + strip) = inverse_total;
    }
}

/// The yields of four cells of a strip, from bin `first` on, for a factor of 1.
FUNCTION real4 cell_yields(LOCAL const Toy& t, LOCAL const Channel& channel, uint strip, uint first) {
    SETTINGS Layout& at = *t.layout;
    uint position = strip * channel.stride + first;
    real4 yields = load4(t.model + at.cell_yield_at + channel.first_cell + position);
    if (t.index[at.strip_template_at + channel.first_strip + strip] == NO_TEMPLATE) {
        return yields;
    }
    real4 shapes = load_memory(t, at.shape_at + position);
    for (uint lane = 0; lane < LANES; ++lane) {
        shapes[lane] = fabs(shapes[lane]);
    }
    return yields * shapes;
}

/// Sum the cells of every bin of a channel and add the bins to `nll`. Leaves the slopes of the bins in memory.
FUNCTION Pair compute_bins(LOCAL const Toy& t, LOCAL const Channel& channel, Pair nll) {
    SETTINGS Layout& at = *t.layout;
    for (uint first = 0; first < channel.bins; first += LANES) {
        Pair4 yield = {all4(real(0)), all4(real(0))};
        real4 variance = all4(real(0));
        for (uint strip = 0; strip < channel.strips; ++strip) {
            real4 cells = cell_yields(t, channel, strip, first);
            real4 high = all4(memory_of(t, at.strip_high_at + strip));
            real4 low = all4(memory_of(t, at.strip_low_at + strip));
            yield = add4(yield, fma(cells, high, cells * low));
            real factor = memory_of(t, at.group_high_at + t.index[at.strip_group_at + channel.first_strip + strip]);
            real squared_factor = factor * factor;
            uint cell = channel.first_cell + strip * channel.stride + first;
            real4 variances = load4(t.model + at.cell_variance_at + cell);
            if (isfinite(squared_factor)) {
                variance = fma(variances, all4(squared_factor), variance);
                continue;
            }
            for (uint lane = 0; lane < LANES; ++lane) {
                // a cell without an MC error has none for any factor, but 0 times infinity is no number
                if (variances[lane] > real(0)) {
                    variance[lane] = REAL_INFINITY;
                }
            }
        }
        real4 slopes = all4(real(0));
        real4 error_slopes = all4(real(0));
        for (uint lane = 0; lane < LANES; ++lane) {
            if (first + lane < channel.bins) {
                Pair of_bin = {yield.high[lane], yield.low[lane]};
                BinTerm term = profile_bin(t, channel.first_bin + first + lane, of_bin, variance[lane]);
                nll = add(nll, term.nll);
                slopes[lane] = term.slope;
                error_slopes[lane] = term.error_slope;
            }
        }
        store_memory(t, at.bin_slope_at + first, slopes);
        store_memory(t, at.bin_error_slope_at + first, error_slopes);
    }
    return nll;
}

/// The chain rule from the bins of a template to the drives of its morphs, four morphs at a time. `pull` is the slope
/// of the likelihood in the logarithm of the template's normalisation, which a density does not have.
FUNCTION void pull_back_template(LOCAL const Toy& t, LOCAL const Channel& channel, uint strip,
                                 LOCAL const Template& shape, real pull) {
    SETTINGS Layout& at = *t.layout;
    real4 factor = all4(memory_of(t, at.strip_high_at + strip));
    real4 mean_slope =
        all4(shape.is_density ? pull * memory_of(t, at.strip_inverse_total_at + strip) : real(0));
    for (uint first_morph = 0; first_morph < shape.morphs; first_morph += LANES) {
        real4 linear = all4(real(0));
        real4 smooth = all4(real(0));
        for (uint first = 0; first < channel.bins; first += LANES) {
            uint position = strip * channel.stride + first;
            real4 yields = load4(t.model + at.cell_yield_at + channel.first_cell + position);
            real4 slope = load_memory(t, at.bin_slope_at + first) * yields * factor - mean_slope;
            real4 bins = load_memory(t, at.shape_at + position);
            for (uint lane = 0; lane < LANES; ++lane) {
                // times d(bin) / d(shift), which is 0 for a linear bin at the floor (`morphed`)
                slope[lane] *= shape.is_log ? bins[lane] : (bins[lane] > real(0) ? real(1) : real(0));
            }
            for (uint lane = 0; lane < LANES; ++lane) {
                uint morph = first_morph + lane;
                if (morph < shape.morphs) {
                    SHARED real* effects = t.model + shape.effects_at + 2 * morph * channel.stride + first;
                    linear[lane] = add_products(linear[lane], slope, load4(effects));
                    smooth[lane] = add_products(smooth[lane], slope, load4(effects + channel.stride));
                }
            }
        }
        for (uint lane = 0; lane < LANES && first_morph + lane < shape.morphs; ++lane) {
            uint drive = t.index[at.morph_drive_at + shape.first_morph + first_morph + lane];
            real smooth_slope = memory_of(t, at.drive_smooth_slope_at + drive);
            memory_of(t, at.drive_adjoint_at + drive) += linear[lane] + smooth_slope * smooth[lane];
        }
    }
}

/// Whether the likelihood changes with the yields of a channel. It does not if the channel is masked.
FUNCTION bool has_slopes(LOCAL const Toy& t, LOCAL const Channel& channel) {
    for (uint first = 0; first < channel.bins; first += LANES) {
        real4 slopes = load_memory(t, t.layout->bin_slope_at + first);
        for (uint lane = 0; lane < LANES; ++lane) {
            if (slopes[lane] != real(0)) {
                return true;
            }
        }
    }
    return false;
}

/// The chain rule from the bins of a channel to the normalisation factors of its strips and to their templates.
FUNCTION void pull_back_strips(LOCAL const Toy& t, LOCAL const Channel& channel) {
    SETTINGS Layout& at = *t.layout;
    if (!has_slopes(t, channel)) {
        return;  // the factors of a masked channel may be infinite, and 0 times infinity is no number
    }
    for (uint strip = 0; strip < channel.strips; ++strip) {
        real yield_adjoint = real(0);
        real variance_adjoint = real(0);
        for (uint first = 0; first < channel.bins; first += LANES) {
            uint cell = channel.first_cell + strip * channel.stride + first;
            real4 yields = cell_yields(t, channel, strip, first);
            real4 variances = load4(t.model + at.cell_variance_at + cell);
            yield_adjoint = add_products(yield_adjoint, load_memory(t, at.bin_slope_at + first), yields);
            variance_adjoint = add_products(variance_adjoint, load_memory(t, at.bin_error_slope_at + first), variances);
        }
        uint group = t.index[at.strip_group_at + channel.first_strip + strip];
        memory_of(t, at.group_adjoint_at + group) += yield_adjoint * memory_of(t, at.strip_inverse_total_at + strip) +
                                                    variance_adjoint * memory_of(t, at.group_high_at + group);
        uint template_index = t.index[at.strip_template_at + channel.first_strip + strip];
        if (template_index != NO_TEMPLATE) {
            Template shape = template_at(t, template_index);
            pull_back_template(t, channel, strip, shape, yield_adjoint * memory_of(t, at.strip_high_at + strip));
        }
    }
}

/// The chain rule from the normalisation factors and the drives to the parameters.
FUNCTION void pull_back_parameters(LOCAL const Toy& t, uint point_at, uint gradient_at) {
    SETTINGS Layout& at = *t.layout;
    for (uint first = 0; first < at.groups; first += LANES) {
        real4 adjoint = load_memory(t, at.group_adjoint_at + first);
        real4 factor = load_memory(t, at.group_high_at + first);
        real4 log_adjoint = all4(real(0));
        for (uint lane = 0; lane < LANES; ++lane) {
            // (see `pull_back_strips`)
            if (adjoint[lane] != real(0)) {
                log_adjoint[lane] = adjoint[lane] * factor[lane];
            }
        }
        uint end_term = t.index[at.term_start_at + first / LANES + 1];
        for (uint term = t.index[at.term_start_at + first / LANES]; term < end_term; ++term) {
            uint drive = t.index[at.term_drive_at + term];
            real linear = add_products(real(0), log_adjoint, load4(t.model + at.term_linear_at + term * LANES));
            real smooth = add_products(real(0), log_adjoint, load4(t.model + at.term_smooth_at + term * LANES));
            memory_of(t, at.drive_adjoint_at + drive) +=
                linear + memory_of(t, at.drive_smooth_slope_at + drive) * smooth;
        }
    }
    for (uint group = 0; group < at.groups; ++group) {
        // the slope in a factor is the product of the others, which also holds where a factor is 0
        real group_adjoint = memory_of(t, at.group_adjoint_at + group);
        if (group_adjoint == real(0)) {
            continue;
        }
        uint first_factor = t.index[at.group_factor_start_at + group];
        uint end_factor = t.index[at.group_factor_start_at + group + 1];
        for (uint f = first_factor; f < end_factor; ++f) {
            real others = group_adjoint * memory_of(t, at.group_exponential_at + group);
            for (uint other = first_factor; other < end_factor; ++other) {
                if (other != f) {
                    others *= memory_of(t, point_at + t.index[at.factor_parameter_at + other]);
                }
            }
            memory_of(t, gradient_at + t.index[at.factor_parameter_at + f]) += others;
        }
    }
    for (uint drive = 0; drive < at.drives; ++drive) {
        memory_of(t, gradient_at + t.index[at.drive_parameter_at + drive]) +=
            t.model[at.drive_scale_at + drive] * memory_of(t, at.drive_adjoint_at + drive);
    }
}

/// Add the constraints of the nuisance parameters to `nll` and to the gradient.
FUNCTION Pair add_constraints(LOCAL const Toy& t, uint point_at, uint gradient_at, Pair nll) {
    SETTINGS Layout& at = *t.layout;
    for (uint c = 0; c < at.gaussian_constraints; ++c) {
        uint parameter = t.index[at.gaussian_parameter_at + c];
        real pull = memory_of(t, point_at + parameter) - data_of(t, at.global_observed_at + parameter);
        real weight = t.model[(pull >= real(0) ? at.gaussian_weight_up_at : at.gaussian_weight_down_at) + c];
        nll = add(nll, real(0.5) * pull * pull * weight);
        memory_of(t, gradient_at + parameter) += pull * weight;
    }
    for (uint c = 0; c < at.poisson_constraints; ++c) {
        uint parameter = t.index[at.poisson_parameter_at + c];
        real observed = data_of(t, at.global_observed_at + parameter);
        real expected = memory_of(t, point_at + parameter);
        BinTerm term = data_term(expected - observed, observed);
        if (observed == real(0)) {
            // unlike a bin's yield, the parameter itself may go below zero
            term.nll = expected;
            term.slope = real(1);
        }
        nll = add(nll, term.nll);
        memory_of(t, gradient_at + parameter) += term.slope;
    }
    return nll;
}

/// The likelihood at the point stored at `point_at`, as a deviance (0 for a perfect description of the data), and its
/// gradient, stored at `gradient_at`.
FUNCTION real evaluate(LOCAL const Toy& t, uint point_at, uint gradient_at) {
    SETTINGS Layout& at = *t.layout;
    for (uint first = 0; first < at.parameters; first += LANES) {
        store_memory(t, gradient_at + first, all4(real(0)));
    }
    compute_drives(t, point_at);
    compute_group_factors(t, point_at);
    Pair nll = {real(0), real(0)};
    for (uint i = 0; i < at.channels; ++i) {
        Channel channel = channel_at(t, i);
        compute_strips(t, channel);
        nll = compute_bins(t, channel, nll);
        pull_back_strips(t, channel);
    }
    pull_back_parameters(t, point_at, gradient_at);
    nll = add_constraints(t, point_at, gradient_at, nll);
    return nll.high + nll.low;
}

// ---------------------------------------------------------------------------------------------------------------------
// The minimizer: L-BFGS with ranges, started from the curvature of the model
//
// The padding of the arrays over the parameters is a parameter with the empty range [0, 0]: it is never free.
// ---------------------------------------------------------------------------------------------------------------------

/// The sum over the parameters of a * b.
FUNCTION real inner_product(LOCAL const Toy& t, uint a_at, uint b_at) {
    real sum = real(0);
    for (uint first = 0; first < t.layout->parameters; first += LANES) {
        sum = add_products(sum, load_memory(t, a_at + first), load_memory(t, b_at + first));
    }
    return sum;
}

/// target += scale * other, over the parameters.
FUNCTION void add_scaled(LOCAL const Toy& t, uint target_at, real scale, uint other_at) {
    for (uint first = 0; first < t.layout->parameters; first += LANES) {
        real4 sum = fma(all4(scale), load_memory(t, other_at + first), load_memory(t, target_at + first));
        store_memory(t, target_at + first, sum);
    }
}

/// Find the parameters that may move: not those that are fixed, or at an end of their range with the likelihood falling
/// outwards. A new set makes the remembered steps useless, so they are forgotten. True if no parameter of interest
/// may move.
FUNCTION bool update_free_parameters(LOCAL const Toy& t) {
    SETTINGS Layout& at = *t.layout;
    bool all_pois_held = true;
    for (uint first = 0; first < at.parameters; first += LANES) {
        real4 lower = load4(t.setting + at.lower_at + first);
        real4 upper = load4(t.setting + at.upper_at + first);
        real4 is_poi = load4(t.setting + at.is_poi_at + first);
        real4 value = load_memory(t, at.point_at + first);
        real4 slope = load_memory(t, at.gradient_at + first);
        real4 was_free = load_memory(t, at.is_free_at + first);
        real4 is_free = all4(real(0));
        for (uint lane = 0; lane < LANES; ++lane) {
            bool is_held = lower[lane] >= upper[lane] || (value[lane] <= lower[lane] && slope[lane] >= real(0)) ||
                           (value[lane] >= upper[lane] && slope[lane] <= real(0));
            is_free[lane] = is_held ? real(0) : real(1);
            if (is_free[lane] != was_free[lane]) {
                counter_of(t, at.remembered_at) = 0;
            }
            if (!is_held && is_poi[lane] != real(0)) {
                all_pois_held = false;
            }
        }
        store_memory(t, at.is_free_at + first, is_free);
    }
    return all_pois_held;
}

/// The values of the free parameters, and 0 for the held ones: not a product, as a held one may have an infinite slope.
FUNCTION real4 mask_free(real4 values, real4 is_free) {
    real4 out = all4(real(0));
    for (uint lane = 0; lane < LANES; ++lane) {
        if (is_free[lane] != real(0)) {
            out[lane] = values[lane];
        }
    }
    return out;
}

/// The step to the estimated minimum, -H^-1 g, in `direction_at`: the two-loop recursion of L-BFGS, which corrects the
/// inverse curvature of the model (`metric_at`) by the remembered steps. Returns the slope of the likelihood along it.
FUNCTION real compute_direction(LOCAL const Toy& t, uint metric_at) {
    SETTINGS Layout& at = *t.layout;
    uint remembered = counter_of(t, at.remembered_at);
    uint newest = counter_of(t, at.newest_at);
    uint stride = (at.parameters + LANES - 1) / LANES * LANES;
    for (uint first = 0; first < at.parameters; first += LANES) {
        real4 of_free = mask_free(load_memory(t, at.gradient_at + first), load_memory(t, at.is_free_at + first));
        store_memory(t, at.residual_at + first, of_free);
    }
    for (uint age = 0; age < remembered; ++age) {
        uint slot = (newest + HISTORY - age) % HISTORY;
        real projection = memory_of(t, at.inverse_curvature_at + slot) *
                          inner_product(t, at.steps_at + slot * stride, at.residual_at);
        memory_of(t, at.projection_at + slot) = projection;
        add_scaled(t, at.residual_at, -projection, at.changes_at + slot * stride);
    }
    for (uint row = 0; row < at.parameters; ++row) {
        if (memory_of(t, at.is_free_at + row) == real(0)) {
            memory_of(t, at.direction_at + row) = real(0);
            continue;
        }
        real sum = real(0);
        for (uint first = 0; first < at.parameters; first += LANES) {
            real4 metric = load4(t.setting + metric_at + row * stride + first);
            sum = add_products(sum, metric, load_memory(t, at.residual_at + first));
        }
        memory_of(t, at.direction_at + row) = sum;
    }
    for (uint age = remembered; age > 0; --age) {
        uint slot = (newest + HISTORY - (age - 1)) % HISTORY;
        real correction = memory_of(t, at.projection_at + slot) -
                          memory_of(t, at.inverse_curvature_at + slot) *
                              inner_product(t, at.changes_at + slot * stride, at.direction_at);
        add_scaled(t, at.direction_at, correction, at.steps_at + slot * stride);
    }
    real slope = real(0);
    for (uint first = 0; first < at.parameters; first += LANES) {
        real4 is_free = load_memory(t, at.is_free_at + first);
        real4 direction = mask_free(all4(real(0)) - load_memory(t, at.direction_at + first), is_free);
        store_memory(t, at.direction_at + first, direction);
        slope = add_products(slope, direction, mask_free(load_memory(t, at.gradient_at + first), is_free));
    }
    return slope;
}

/// Put the next trial point at point + step * direction, kept in the ranges.
FUNCTION void move_trial(LOCAL const Toy& t, real step) {
    SETTINGS Layout& at = *t.layout;
    for (uint first = 0; first < at.parameters; first += LANES) {
        real4 lower = load4(t.setting + at.lower_at + first);
        real4 upper = load4(t.setting + at.upper_at + first);
        real4 trial = load_memory(t, at.point_at + first) + all4(step) * load_memory(t, at.direction_at + first);
        for (uint lane = 0; lane < LANES; ++lane) {
            trial[lane] = clamped(trial[lane], lower[lane], upper[lane]);
        }
        store_memory(t, at.trial_at + first, trial);
    }
}

/// The slope of the likelihood at the trial point along the direction, over the parameters that are inside their
/// ranges.
FUNCTION real slope_at_trial(LOCAL const Toy& t) {
    SETTINGS Layout& at = *t.layout;
    real slope = real(0);
    for (uint first = 0; first < at.parameters; first += LANES) {
        real4 lower = load4(t.setting + at.lower_at + first);
        real4 upper = load4(t.setting + at.upper_at + first);
        real4 trial = load_memory(t, at.trial_at + first);
        real4 direction = load_memory(t, at.direction_at + first);
        real4 gradient = load_memory(t, at.trial_gradient_at + first);
        for (uint lane = 0; lane < LANES; ++lane) {
            if (trial[lane] > lower[lane] && trial[lane] < upper[lane]) {
                slope = fma(direction[lane], gradient[lane], slope);
            }
        }
    }
    return slope;
}

/// Remember the step from the last accepted point to the trial point and how it changed the gradient. A step along
/// which the slope rises by less than 1% of what the metric predicts is noise or crosses a kink: it is not used.
FUNCTION void remember_step(LOCAL const Toy& t) {
    SETTINGS Layout& at = *t.layout;
    uint stride = (at.parameters + LANES - 1) / LANES * LANES;
    uint slot = counter_of(t, at.remembered_at) == 0 ? 0 : (counter_of(t, at.newest_at) + 1) % HISTORY;
    real curvature = real(0);
    for (uint first = 0; first < at.parameters; first += LANES) {
        real4 is_free = load_memory(t, at.is_free_at + first);
        real4 step = mask_free(load_memory(t, at.trial_at + first) - load_memory(t, at.point_at + first), is_free);
        real4 change =
            mask_free(load_memory(t, at.trial_gradient_at + first) - load_memory(t, at.gradient_at + first), is_free);
        store_memory(t, at.steps_at + slot * stride + first, step);
        store_memory(t, at.changes_at + slot * stride + first, change);
        curvature = add_products(curvature, step, change);
    }
    real length = memory_of(t, at.step_at);
    if (curvature > real(0.01) * length * length * fabs(memory_of(t, at.slope_at))) {
        memory_of(t, at.inverse_curvature_at + slot) = real(1) / curvature;
        counter_of(t, at.newest_at) = slot;
        uint remembered = counter_of(t, at.remembered_at);
        counter_of(t, at.remembered_at) = remembered < HISTORY ? remembered + 1 : HISTORY;
    }
}

/// Make the trial point the accepted one.
FUNCTION void accept_trial(LOCAL const Toy& t, real trial_nll) {
    SETTINGS Layout& at = *t.layout;
    for (uint first = 0; first < at.parameters; first += LANES) {
        store_memory(t, at.point_at + first, load_memory(t, at.trial_at + first));
        store_memory(t, at.gradient_at + first, load_memory(t, at.trial_gradient_at + first));
    }
    memory_of(t, at.nll_at) = trial_nll;
    counter_of(t, at.shrinks_at) = 0;
}

/// Take a new start from the host.
FUNCTION void begin_fit(LOCAL const Toy& t) {
    SETTINGS Layout& at = *t.layout;
    for (uint first = 0; first < at.parameters; first += LANES) {
        store_memory(t, at.trial_at + first,
                     load4(t.exchange + offset_t(at.host_point_at + first) * offset_t(TOYS_PER_GROUP)));
        // a fit that ran into infinities may have left them in the padding
        store_memory(t, at.direction_at + first, all4(real(0)));
        store_memory(t, at.is_free_at + first, all4(real(0)));
    }
    memory_of(t, at.distance_at) = REAL_INFINITY;
    counter_of(t, at.evaluations_at) = 0;
    counter_of(t, at.iterations_at) = 0;
    counter_of(t, at.remembered_at) = 0;
    counter_of(t, at.stalls_at) = 0;
    counter_of(t, at.status_at) = FIT_RUNS;
}

/// Give the accepted point to the host, with the step that is left to take. Without one the fit ends at that point.
FUNCTION void end_fit(LOCAL const Toy& t, FitStatus status, bool has_last_step) {
    SETTINGS Layout& at = *t.layout;
    counter_of(t, at.status_at) = status;
    for (uint parameter = 0; parameter < at.parameters; ++parameter) {
        real step = has_last_step ? memory_of(t, at.direction_at + parameter) : real(0);
        exchange_of(t, at.host_point_at + parameter) = memory_of(t, at.point_at + parameter);
        exchange_of(t, at.host_step_at + parameter) = step;
    }
}

/// Choose the next trial point from the accepted one, or end the fit.
///
/// Half the slope along the full step is the estimated vertical distance to the minimum (EDM). Below `tolerance` the
/// fit is done, but for that last step, which gets much closer for free. The host takes it, in double precision: a
/// point in single precision is too coarse for parameters that the data determine well. Rounding errors in the gradient
/// put a floor under the distance: a fit is at that floor if its distance is small and several steps do not halve the
/// smallest one so far. A single step may well raise it, where the curvature differs from that of the metric.
FUNCTION void begin_step(LOCAL const Toy& t, real tolerance) {
    SETTINGS Layout& at = *t.layout;
    bool all_pois_held = update_free_parameters(t);
    uint metric_at = all_pois_held ? at.metric_poi_held_at : at.metric_poi_free_at;
    real slope = compute_direction(t, metric_at);
    if (!(slope < real(0)) && counter_of(t, at.remembered_at) > 0) {
        counter_of(t, at.remembered_at) = 0;
        slope = compute_direction(t, metric_at);
    }
    if (!(slope <= real(0))) {
        end_fit(t, FIT_FAILED, false);
        return;
    }
    real edm = real(-0.5) * slope;
    if (edm <= tolerance) {
        end_fit(t, FIT_CONVERGED, true);
        return;
    }
    const uint most_stalls = 6;
    if (edm > SMALL_EDM || edm < real(0.5) * memory_of(t, at.distance_at)) {
        counter_of(t, at.stalls_at) = 0;
        memory_of(t, at.distance_at) = edm;
    } else {
        counter_of(t, at.stalls_at) += 1;
    }
    if (counter_of(t, at.stalls_at) > most_stalls) {
        end_fit(t, FIT_STALLED, true);
        return;
    }
    memory_of(t, at.slope_at) = slope;
    memory_of(t, at.step_at) = real(1);
    move_trial(t, real(1));
    counter_of(t, at.iterations_at) += 1;
}

/// Go back from a trial point that is too far: to where the slope would be 0 if it changed linearly, within limits.
FUNCTION void shorten_step(LOCAL const Toy& t, real slope_at_end) {
    SETTINGS Layout& at = *t.layout;
    const uint most_shrinks = 20;
    counter_of(t, at.shrinks_at) += 1;
    if (counter_of(t, at.shrinks_at) > most_shrinks) {
        end_fit(t, FIT_FAILED, false);
        return;
    }
    real slope = memory_of(t, at.slope_at);
    real fraction = real(0.1);
    if (isfinite(slope_at_end) && slope_at_end > slope) {
        fraction = clamped(slope / (slope - slope_at_end), real(0.1), real(0.5));
    }
    memory_of(t, at.step_at) *= fraction;
    move_trial(t, memory_of(t, at.step_at));
}

/// Use the likelihood and the gradient at the trial point: accept it and choose the next one, or go back.
FUNCTION void advance(LOCAL const Toy& t, real trial_nll, real tolerance) {
    SETTINGS Layout& at = *t.layout;
    if (counter_of(t, at.evaluations_at) == 1) {
        // the start
        accept_trial(t, trial_nll);
        if (isfinite(trial_nll)) {
            begin_step(t, tolerance);
        } else {
            end_fit(t, FIT_FAILED, false);
        }
        return;
    }
    real slope = slope_at_trial(t);
    real nll = memory_of(t, at.nll_at);
    // The rounding errors of hundreds of bins add up to as much as 1000 units in the last place. Near the minimum the
    // likelihood changes by less, and it is the slope that has to fall.
    real rounding = real(1000) * REAL_EPSILON * (real(1) + fabs(nll));
    bool is_lower = isfinite(trial_nll) && isfinite(slope) && trial_nll <= nll + rounding;
    bool is_too_far = slope > real(0.9) * fabs(memory_of(t, at.slope_at));
    if (is_lower && !is_too_far) {
        remember_step(t);
        accept_trial(t, trial_nll);
        begin_step(t, tolerance);
    } else {
        shorten_step(t, slope);
    }
}

/// What one dispatch does.
struct Dispatch {
    uint passes;            // evaluations of the likelihood per toy
    uint most_evaluations;  // of a fit
    real tolerance;
};

/// Start or continue the fit of a toy. All toys evaluate the likelihood in lockstep; what they then do with it is
/// little work.
FUNCTION void continue_fit(LOCAL const Toy& t, SETTINGS Dispatch& dispatch) {
    SETTINGS Layout& at = *t.layout;
    if (counter_of(t, at.status_at) == FIT_STARTS) {
        begin_fit(t);
    }
    for (uint pass = 0; pass < dispatch.passes; ++pass) {
        if (counter_of(t, at.status_at) != FIT_RUNS ||
            counter_of(t, at.evaluations_at) >= dispatch.most_evaluations) {
            return;
        }
        real trial_nll = evaluate(t, at.trial_at, at.trial_gradient_at);
        counter_of(t, at.evaluations_at) += 1;
        advance(t, trial_nll, dispatch.tolerance);
    }
}

/// The likelihood at the host's point, for tests of a device: its value at `host_nll` and its gradient at `host_step`.
FUNCTION void evaluate_for_host(LOCAL const Toy& t) {
    SETTINGS Layout& at = *t.layout;
    begin_fit(t);
    exchange_of(t, at.host_nll_at) = evaluate(t, at.trial_at, at.trial_gradient_at);
    for (uint parameter = 0; parameter < at.parameters; ++parameter) {
        exchange_of(t, at.host_step_at + parameter) = memory_of(t, at.trial_gradient_at + parameter);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------------------------------------------------

/// The buffers of a batch.
struct Buffers {
    SHARED real* model;
    SHARED uint* index;
    SHARED real* settings;
    SHARED real* data;
    PER_TOY real* memory;
    PER_TOY uint* counters;
    PER_TOY real* exchange;
};

/// Toy number `toy` of a batch.
FUNCTION Toy toy_in(SETTINGS Layout* layout, LOCAL const Buffers& buffers, uint toy) {
    PER_TOY uint* counters = buffers.counters + first_number(toy, layout->counters_per_toy);
    uint setting = counters[interleaved(layout->setting_at)];
    Toy t = {layout,
             buffers.model,
             buffers.index,
             buffers.settings + offset_t(setting) * offset_t(layout->numbers_per_setting),
             buffers.data + first_number(toy, layout->data_per_toy),
             buffers.memory + first_number(toy, layout->memory_per_toy),
             counters,
             buffers.exchange + first_number(toy, layout->exchange_per_toy)};
    return t;
}

#if defined(__METAL_VERSION__)

/// The arguments of both kernels, in the order of `MetalBackend::run` in `src/metal/mod.rs`.
#define KERNEL_ARGUMENTS                                                                                    \
    constant Layout &layout [[buffer(0)]], constant Dispatch &dispatch [[buffer(1)]],                       \
        SHARED real *model [[buffer(2)]], SHARED uint *index [[buffer(3)]],                                 \
        SHARED real *settings [[buffer(4)]], SHARED real *data [[buffer(5)]],                               \
        PER_TOY real *memory [[buffer(6)]], PER_TOY uint *counters [[buffer(7)]],                           \
        PER_TOY real *exchange [[buffer(8)]], SHARED uint *active_toys [[buffer(9)]],                       \
        uint thread_index [[thread_position_in_grid]]

/// Evaluate the likelihood of the listed toys.
kernel void evaluate_toys(KERNEL_ARGUMENTS) {
    Buffers buffers = {model, index, settings, data, memory, counters, exchange};
    evaluate_for_host(toy_in(&layout, buffers, active_toys[thread_index]));
}

/// Start or continue the fits of the listed toys.
kernel void fit_toys(KERNEL_ARGUMENTS) {
    Buffers buffers = {model, index, settings, data, memory, counters, exchange};
    continue_fit(toy_in(&layout, buffers, active_toys[thread_index]), dispatch);
}

#else

/// The arguments of both kernels, in the order of `run` in `src/cuda/ffi.rs`.
#define KERNEL_ARGUMENTS                                                                                      \
    const Layout *layout, const Dispatch dispatch, SHARED real *model, SHARED uint *index,                    \
        SHARED real *settings, SHARED real *data, PER_TOY real *memory, PER_TOY uint *counters,               \
        PER_TOY real *exchange, SHARED uint *active_toys, uint threads

extern "C" __global__ void evaluate_toys(KERNEL_ARGUMENTS) {
    uint thread_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_index < threads) {
        Buffers buffers = {model, index, settings, data, memory, counters, exchange};
        evaluate_for_host(toy_in(layout, buffers, active_toys[thread_index]));
    }
}

extern "C" __global__ void fit_toys(KERNEL_ARGUMENTS) {
    uint thread_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_index < threads) {
        Buffers buffers = {model, index, settings, data, memory, counters, exchange};
        continue_fit(toy_in(layout, buffers, active_toys[thread_index]), dispatch);
    }
}

#endif
