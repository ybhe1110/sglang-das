#include <cstdint>
#include <hip/hip_runtime.h>

__global__ void prefill_peer_epoch(const uintptr_t* peers, uint32_t* local,
                                   int rank, int ranks) {
    const int peer = threadIdx.x;
    const uint32_t epoch = local[ranks] + 1;
    __syncthreads();
    if (peer < ranks) {
        auto* remote = reinterpret_cast<uint32_t*>(peers[peer]);
        __hip_atomic_store(remote + rank, epoch, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        uint32_t observed;
        do {
            observed = __hip_atomic_load(local + peer, __ATOMIC_ACQUIRE,
                                         __HIP_MEMORY_SCOPE_SYSTEM);
        } while (static_cast<int32_t>(observed - epoch) < 0);
    }
    __syncthreads();
    if (peer == 0) {
        local[ranks] = epoch;
    }
}

extern "C" int sglang_prefill_peer_epoch(const uintptr_t* peers, uint32_t* local,
                                        int rank, int ranks, hipStream_t stream) {
    hipLaunchKernelGGL(prefill_peer_epoch, dim3(1), dim3(64), 0, stream,
                       peers, local, rank, ranks);
    return static_cast<int>(hipGetLastError());
}
