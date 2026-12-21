// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

constexpr int kHidden = 2304;
constexpr int kWave = 64;

__device__ __forceinline__ uint16_t bf16_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ float bf16_float(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t silu(uint16_t input, float limit) {
    const float gate = bf16_float(input);
    const float clamped = gate > limit ? bf16_float(bf16_bits(limit)) : gate;
    constexpr float kLog2E = 1.44269504088896340736f;
    return bf16_bits(clamped / (1.0f + __builtin_amdgcn_exp2f(-clamped * kLog2E)));
}

__global__ void build_silu_table(uint16_t* table, float limit) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    table[index] = silu(static_cast<uint16_t>(index), limit);
    return;
}

struct alignas(8) Bf16Vector { uint16_t values[4]; };
struct alignas(4) Int8Vector { int8_t values[4]; };

__global__ void swiglu_d2304(const uint16_t* __restrict__ input,
                           const int32_t* __restrict__ valid_rows,
                           int8_t* __restrict__ output, float* __restrict__ scales,
                           const uint16_t* __restrict__ table, int capacity,
                           float limit) {
    constexpr int kVectorSize = 4;
    constexpr int kTile = kWave * kVectorSize;
    constexpr int kTiles = kHidden / kTile;
    const int lane = threadIdx.x % kWave;
    const int rows_per_block = blockDim.x / kWave;
    const int row_start = blockIdx.x * rows_per_block + threadIdx.x / kWave;
    const int row_stride = gridDim.x * rows_per_block;
    const int rows = min(*valid_rows, capacity);
    const float rounded_limit = bf16_float(bf16_bits(limit));

    for (int row = row_start; row < rows; row += row_stride) {
        const int64_t offset = static_cast<int64_t>(row) * kHidden;
        uint16_t activated[kTiles][kVectorSize];
        float maximum = 0.0f;
        #pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
            const int col = tile * kTile + lane * kVectorSize;
            const auto gate = *reinterpret_cast<const Bf16Vector*>(input + 2 * offset + col);
            const auto up = *reinterpret_cast<const Bf16Vector*>(input + 2 * offset + kHidden + col);
            #pragma unroll
            for (int i = 0; i < kVectorSize; ++i) {
                const float gate_activation = bf16_float(table[gate.values[i]]);
                const float up_value = bf16_float(up.values[i]);
                const float clamped_up = up_value < -limit ? -rounded_limit :
                                         up_value > limit ? rounded_limit : up_value;
                const uint16_t value = bf16_bits(gate_activation * clamped_up);
                activated[tile][i] = value;
                maximum = fmaxf(maximum, fabsf(bf16_float(value)));
            }
        }
        #pragma unroll
        for (int delta = kWave / 2; delta > 0; delta /= 2) {
            maximum = fmaxf(maximum, __shfl_xor(maximum, delta, kWave));
        }
        maximum = fmaxf(maximum, 1.0e-10f);
        if (lane == 0) scales[row] = maximum / 127.0f;
        float inverse = 0.0f;
        if (lane == 0) inverse = 127.0f / maximum;
        inverse = __shfl(inverse, 0, kWave);

        #pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
            const int col = tile * kTile + lane * kVectorSize;
            Int8Vector quantized;
            #pragma unroll
            for (int i = 0; i < kVectorSize; ++i) {
                const float q = nearbyintf(bf16_float(activated[tile][i]) * inverse);
                const float saturated = q < -128.0f ? -128.0f : q > 127.0f ? 127.0f : q;
                quantized.values[i] = static_cast<int8_t>(saturated);
            }
            *reinterpret_cast<Int8Vector*>(output + offset + col) = quantized;
        }
    }
    return;
}

} // namespace

extern "C" int sglang_prefill_swiglu_build_table(uint16_t* table, float limit,
                                                hipStream_t stream) {
    build_silu_table<<<256, 256, 0, stream>>>(table, limit);
    return hipGetLastError();
}

extern "C" int sglang_prefill_swiglu_d2304(const uint16_t* input,
                                         const int32_t* valid_rows, int8_t* output,
                                         float* scales, const uint16_t* table,
                                         int capacity, float limit, hipStream_t stream) {
    if (capacity <= 0) return hipErrorInvalidValue;
    constexpr int kThreads = 256;
    constexpr int kRowsPerBlock = kThreads / kWave;
    constexpr int kMaxBlocks = 5120;
    const int row_blocks = (capacity + kRowsPerBlock - 1) / kRowsPerBlock;
    const int blocks = row_blocks < kMaxBlocks ? row_blocks : kMaxBlocks;
    swiglu_d2304<<<blocks, kThreads, 0, stream>>>(input, valid_rows, output, scales, table, capacity, limit);
    return hipGetLastError();
}
