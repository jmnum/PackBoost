// Deep-depth (max_depth 9..10) histogram kernels.
//
// The D <= 8 kernels keep a whole high-depth histogram in shared
// memory: (2^D - 8) * 2 * 32 int32, i.e. 63.5 KiB at D=8 but
// 129 KiB at D=9 and 260 KiB at D=10 -- beyond the per-block
// shared-memory opt-in of a T4 (64 KiB) and of most other GPUs.
// These separate kernels therefore never allocate shared memory
// proportional to the node count:
//   * h / h_des keep the 7 low-depth nodes in registers (as the
//     D <= 8 kernels do) and accumulate depths >= 3 directly in
//     global memory with int64 atomics;
//   * h0 / h0_des aggregate each warp by __match_any_sync on the
//     node (and era) before one atomic per distinct node per tile.
// Packed leaf codes are uint64 here: the Murky packing needs
// D*(D-1)/2 bits (36 at D=9, 45 at D=10), so uint32 would truncate.
// Dispatch happens in the existing launchers only for D > 8; the
// D <= 8 code paths are untouched.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kWarpsPerBlock = 8;

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

// Blocks (per featset/fold) and tiles-per-warp for a grid-stride
// style launch targeting ~64 warps per SM in total, as the
// D <= 8 launchers do, without launching more warps than tiles.
void grid_stride(int groups, int tiles, int& blocks, int& stride) {
    const int sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    int warps = ceil_div(64 * sm, groups);
    if (warps > tiles) warps = tiles;
    if (warps < 1) warps = 1;
    blocks = ceil_div(warps, kWarpsPerBlock);
    stride = ceil_div(tiles, blocks * kWarpsPerBlock);
    if (stride < 1) stride = 1;
}

__device__ __forceinline__ void atomic_add_i64(int64_t* addr, int64_t val) {
    if (val != 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(addr),
                  static_cast<unsigned long long>(val));
    }
}

void check_deep(int max_depth, const char* what) {
    TORCH_CHECK(max_depth == 9 || max_depth == 10,
                what, " deep kernel supports max_depth 9..10, got ", max_depth);
}

void check_launch(const char* what) {
    const auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, what, " launch failed: ",
                cudaGetErrorString(err));
}

// ---------------------------------------------------------------- h
__global__ void _h_deep(
    const uint32_t* __restrict__ XS,   // [K1, cols_32M]
    const int16_t* __restrict__ Y,     // [N]
    const uint64_t* __restrict__ LF,   // [K1, N] packed leaf codes
    int64_t* __restrict__ H,           // [K1, nodes, 2, 32]
    int cols_32M, int N, int max_depth, int stride, int nodes)
{
    const int feat_set = blockIdx.x;
    const int gwarp = kWarpsPerBlock * blockIdx.y + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;

    // Low-depth (nodes 0..6) register accumulators, as in _h_sm.
    int64_t hf0 = 0, hw0 = 0;
    int64_t hf10 = 0, hf11 = 0, hw10 = 0, hw11 = 0;
    int64_t hf20 = 0, hf21 = 0, hf22 = 0, hf23 = 0;
    int64_t hw20 = 0, hw21 = 0, hw22 = 0, hw23 = 0;

    const unsigned mask = __activemask();
    for (int j = 0; j < stride; ++j) {
        const int base = 32 * (stride * gwarp + j);
        if (base >= cols_32M) continue;
        const int jj = base + lane;

        int32_t y_lane = 0;
        uint64_t l_lane = 0;
        if (jj < N) {
            y_lane = Y[jj];
            l_lane = LF[(size_t)feat_set * N + jj];
        }
        uint32_t xfd = (jj < cols_32M)
            ? XS[(size_t)feat_set * cols_32M + jj] : 0u;
        const int rem = N - base;
        const uint32_t valid = (rem >= 32) ? 0xFFFFFFFFu
            : (rem > 0 ? ((1u << rem) - 1u) : 0u);
        xfd &= valid;

        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const int v = (int)(xfd & 1u);
            xfd >>= 1;
            const int32_t yk = __shfl_sync(mask, y_lane, k);
            uint64_t lk = __shfl_sync(mask, l_lane, k);
            const int64_t add = (int64_t)v * (int64_t)yk;

            hf0 += add; hw0 += v;
            const unsigned tk1 = (unsigned)(lk & 1u); lk >>= 1;
            if (tk1 == 0u) { hf10 += add; hw10 += v; }
            else           { hf11 += add; hw11 += v; }
            const unsigned tk2 = (unsigned)(lk & 3u); lk >>= 2;
            if      (tk2 == 0u) { hf20 += add; hw20 += v; }
            else if (tk2 == 1u) { hf21 += add; hw21 += v; }
            else if (tk2 == 2u) { hf22 += add; hw22 += v; }
            else                { hf23 += add; hw23 += v; }

            if (v) {
                for (int d = 3; d < max_depth; ++d) {
                    const unsigned to = (1u << d) - 1u;
                    const int node = (int)to + (int)(lk & to);
                    lk >>= d;
                    int64_t* cell = H + (((size_t)feat_set * nodes + node) * 2) * 32 + lane;
                    atomic_add_i64(cell, yk);
                    atomic_add_i64(cell + 32, 1);
                }
            }
        }
    }

    const int64_t fsum[7] = {hf0, hf10, hf11, hf20, hf21, hf22, hf23};
    const int64_t csum[7] = {hw0, hw10, hw11, hw20, hw21, hw22, hw23};
    for (int node = 0; node < 7; ++node) {
        int64_t* cell = H + (((size_t)feat_set * nodes + node) * 2) * 32 + lane;
        atomic_add_i64(cell, fsum[node]);
        atomic_add_i64(cell + 32, csum[node]);
    }
}

// ------------------------------------------------------------ h_des
__global__ void _h_des_deep(
    const uint32_t* __restrict__ XS,   // [K1, cols_32M]
    const int16_t* __restrict__ Y,     // [N]
    const uint64_t* __restrict__ LF,   // [K1, N]
    const int32_t* __restrict__ era_ends,
    int64_t* __restrict__ H,           // [K1, E, nodes, 2, 32]
    int cols_32M, int N, int E, int max_depth, int stride, int nodes)
{
    const int feat_set = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int gwarp = kWarpsPerBlock * blockIdx.y + warp;
    const int lane = threadIdx.x & 31;

    // Per-warp era segment state (the D <= 8 kernel has one warp
    // per block; here each warp owns its slice, no __syncthreads).
    __shared__ int s_era_k[kWarpsPerBlock][32];
    __shared__ int s_seg_start[kWarpsPerBlock][33];
    __shared__ int s_seg_end[kWarpsPerBlock][33];
    __shared__ int s_seg_era[kWarpsPerBlock][33];
    __shared__ int s_nsegs[kWarpsPerBlock];

    const unsigned mask = __activemask();
    for (int j = 0; j < stride; ++j) {
        const int base = 32 * (stride * gwarp + j);
        if (base >= cols_32M) break;
        const int jj = base + lane;

        int32_t y_lane = 0;
        uint64_t l_lane = 0;
        if (jj < N) {
            y_lane = Y[jj];
            l_lane = LF[(size_t)feat_set * N + jj];
        }
        uint32_t xfd = (jj < cols_32M)
            ? XS[(size_t)feat_set * cols_32M + jj] : 0u;
        const int rem = N - base;
        const uint32_t valid = (rem >= 32) ? 0xFFFFFFFFu
            : (rem > 0 ? ((1u << rem) - 1u) : 0u);
        xfd &= valid;
        const int k_valid = rem >= 32 ? 32 : (rem > 0 ? rem : 0);

        if (lane == 0) {
            int e = 0;
            while (e < E && era_ends[e] <= base) ++e;
            for (int k = 0; k < k_valid; ++k) {
                while (e < E && era_ends[e] <= base + k) ++e;
                s_era_k[warp][k] = e;
            }
            int s = 0;
            if (k_valid > 0) {
                int cur = s_era_k[warp][0];
                int k0 = 0;
                for (int k = 1; k < k_valid; ++k) {
                    const int ek = s_era_k[warp][k];
                    if (ek != cur) {
                        s_seg_start[warp][s] = k0;
                        s_seg_end[warp][s] = k;
                        s_seg_era[warp][s] = cur;
                        ++s; cur = ek; k0 = k;
                    }
                }
                s_seg_start[warp][s] = k0;
                s_seg_end[warp][s] = k_valid;
                s_seg_era[warp][s] = cur;
                ++s;
            }
            s_nsegs[warp] = s;
        }
        __syncwarp();

        for (int seg = 0; seg < s_nsegs[warp]; ++seg) {
            const int era = s_seg_era[warp][seg];
            const int k0 = s_seg_start[warp][seg];
            const int k1 = s_seg_end[warp][seg];
            int64_t fsum[7] = {0, 0, 0, 0, 0, 0, 0};
            int64_t csum[7] = {0, 0, 0, 0, 0, 0, 0};

            uint32_t bits = xfd >> k0;
            for (int k = k0; k < k1; ++k) {
                const int v = (int)(bits & 1u);
                bits >>= 1;
                const int32_t yk = __shfl_sync(mask, y_lane, k);
                uint64_t lk = __shfl_sync(mask, l_lane, k);
                if (!v) continue;
                fsum[0] += yk; csum[0] += 1;
                const unsigned tk1 = (unsigned)(lk & 1u); lk >>= 1;
                fsum[1 + tk1] += yk; csum[1 + tk1] += 1;
                const unsigned tk2 = (unsigned)(lk & 3u); lk >>= 2;
                fsum[3 + tk2] += yk; csum[3 + tk2] += 1;
                for (int d = 3; d < max_depth; ++d) {
                    const unsigned to = (1u << d) - 1u;
                    const int node = (int)to + (int)(lk & to);
                    lk >>= d;
                    int64_t* cell = H + (((((size_t)feat_set * E + era) * nodes
                                             + node) * 2) * 32) + lane;
                    atomic_add_i64(cell, yk);
                    atomic_add_i64(cell + 32, 1);
                }
            }
            for (int node = 0; node < 7; ++node) {
                int64_t* cell = H + (((((size_t)feat_set * E + era) * nodes
                                         + node) * 2) * 32) + lane;
                atomic_add_i64(cell, fsum[node]);
                atomic_add_i64(cell + 32, csum[node]);
            }
        }
        __syncwarp();  // segment state reuse next tile
    }
}

// --------------------------------------------------------------- h0
// Warp-aggregated: one atomic pair per distinct node per tile.
__device__ __forceinline__ void flush_matched(
    unsigned peers, int lane, int g, int64_t* sum_addr, int64_t* cnt_addr)
{
    // Every lane in the peer group must reach the shuffles: an
    // early return by non-leader lanes before __shfl_sync with a
    // full mask deadlocks the warp (h0 hang, D=9, T4). Shuffle
    // with the peer mask itself -- all peer lanes execute this
    // same loop the same number of times -- and let only the
    // leader write.
    const unsigned mask = peers;
    int64_t sum = 0;
    while (peers) {
        const int src = __ffs((int)peers) - 1;
        peers &= peers - 1;
        sum += __shfl_sync(mask, g, src);
    }
    if (lane != __ffs((int)mask) - 1) return;
    atomic_add_i64(sum_addr, sum);
    atomic_add_i64(cnt_addr, (int64_t)__popc(mask));
}

__global__ void _h0_deep(
    const int16_t* __restrict__ G,     // [N]
    const uint64_t* __restrict__ LE,   // [nfolds, N]
    int64_t* __restrict__ H0,          // [nfolds, 2^D, 2]
    int N, int max_depth, int stride, int nodes)
{
    const int fold = blockIdx.x;
    const int gwarp = kWarpsPerBlock * blockIdx.y + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const unsigned mask = 0xFFFFFFFFu;

    for (int j = 0; j < stride; ++j) {
        const int jj = 32 * (stride * gwarp + j) + lane;
        const bool valid = jj < N;
        uint64_t lk = valid ? LE[(size_t)fold * N + jj] : 0;
        const int g = valid ? (int)G[jj] : 0;
        for (int d = 0; d < max_depth; ++d) {
            const int to = (1 << d) - 1;
            const int node = valid
                ? to + (d == 0 ? 0 : (int)(lk & (uint64_t)to)) : -1;
            if (d > 0) lk >>= d;
            const unsigned peers = __match_any_sync(mask, node);
            if (node >= 0) {
                int64_t* cell = H0 + ((size_t)fold * nodes + node) * 2;
                flush_matched(peers, lane, g, cell, cell + 1);
            }
        }
    }
}

__global__ void _h0_des_deep(
    const int16_t* __restrict__ G,     // [N]
    const uint64_t* __restrict__ LE,   // [nfolds, N]
    const int32_t* __restrict__ era_ends,
    int64_t* __restrict__ H0,          // [nfolds, 2^D, E, 2]
    int N, int E, int max_depth, int stride, int nodes)
{
    const int fold = blockIdx.x;
    const int gwarp = kWarpsPerBlock * blockIdx.y + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const unsigned mask = 0xFFFFFFFFu;

    for (int j = 0; j < stride; ++j) {
        const int jj = 32 * (stride * gwarp + j) + lane;
        const bool valid = jj < N;
        uint64_t lk = valid ? LE[(size_t)fold * N + jj] : 0;
        const int g = valid ? (int)G[jj] : 0;
        int era = -1;
        if (valid) {  // first era with era_ends[era] > jj
            int lo = 0, hi = E - 1;
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (era_ends[mid] <= jj) lo = mid + 1; else hi = mid;
            }
            era = lo;
        }
        for (int d = 0; d < max_depth; ++d) {
            const int to = (1 << d) - 1;
            const int node = valid
                ? to + (d == 0 ? 0 : (int)(lk & (uint64_t)to)) : -1;
            if (d > 0) lk >>= d;
            // nodes <= 1023 < 1024, so (era, node) packs in one int
            // (era < 2^21 for any realistic era count).
            const int key = valid ? (era << 10) | node : -1;
            const unsigned peers = __match_any_sync(mask, key);
            if (valid) {
                int64_t* cell = H0 + (((size_t)fold * nodes + node) * E + era) * 2;
                flush_matched(peers, lane, g, cell, cell + 1);
            }
        }
    }
}

}  // namespace

torch::Tensor h_sm_deep(torch::Tensor XS, torch::Tensor Y,
                        torch::Tensor LF, int max_depth) {
    check_deep(max_depth, "h_sm");
    TORCH_CHECK(XS.is_cuda() && Y.is_cuda() && LF.is_cuda(),
                "XS, Y, LF must be CUDA tensors");
    TORCH_CHECK(Y.scalar_type() == torch::kInt16, "Y must be int16");
    TORCH_CHECK(XS.scalar_type() == torch::kUInt32 ||
                XS.scalar_type() == torch::kInt32, "XS must be uint32/int32");
    TORCH_CHECK(LF.scalar_type() == torch::kUInt64,
                "LF must be uint64 for max_depth > 8 (packed codes exceed 32 bits)");
    const int K1 = (int)XS.size(0);
    const int cols = (int)XS.size(1);
    const int N = (int)Y.size(0);
    const int nodes = (1 << max_depth) - 1;
    auto H = torch::zeros({K1, nodes, 2, 32},
                          XS.options().dtype(torch::kLong)
                              .memory_format(c10::MemoryFormat::Contiguous));
    int blocks, stride;
    grid_stride(K1, ceil_div(cols, 32), blocks, stride);
    auto stream = at::cuda::getCurrentCUDAStream();
    _h_deep<<<dim3(K1, blocks), kWarpsPerBlock * 32, 0, stream.stream()>>>(
        reinterpret_cast<const uint32_t*>(XS.data_ptr()),
        Y.data_ptr<int16_t>(),
        reinterpret_cast<const uint64_t*>(LF.data_ptr()),
        H.data_ptr<int64_t>(), cols, N, max_depth, stride, nodes);
    check_launch("h_sm_deep");
    return H;
}

torch::Tensor h_des_deep(torch::Tensor XS, torch::Tensor Y,
                         torch::Tensor LF, torch::Tensor era_ends,
                         int max_depth) {
    check_deep(max_depth, "h_des");
    TORCH_CHECK(XS.is_cuda() && Y.is_cuda() && LF.is_cuda(),
                "XS, Y, LF must be CUDA tensors");
    TORCH_CHECK(Y.scalar_type() == torch::kInt16, "Y must be int16");
    TORCH_CHECK(XS.scalar_type() == torch::kUInt32 ||
                XS.scalar_type() == torch::kInt32, "XS must be uint32/int32");
    TORCH_CHECK(LF.scalar_type() == torch::kUInt64,
                "LF must be uint64 for max_depth > 8 (packed codes exceed 32 bits)");
    const int K1 = (int)XS.size(0);
    const int cols = (int)XS.size(1);
    const int N = (int)Y.size(0);
    auto era_i32 = era_ends.to(XS.device(), torch::kInt32, false, true).contiguous();
    TORCH_CHECK(era_i32.dim() == 1 && era_i32.size(0) >= 1,
                "era_ends must be a non-empty 1-D tensor");
    const int E = (int)era_i32.size(0);
    int last = 0;
    cudaMemcpy(&last, era_i32.data_ptr<int32_t>() + (E - 1),
               sizeof(int32_t), cudaMemcpyDeviceToHost);
    TORCH_CHECK(last == N, "era_ends[-1] must equal N");
    const int nodes = (1 << max_depth) - 1;
    auto H = torch::zeros({K1, E, nodes, 2, 32},
                          XS.options().dtype(torch::kLong)
                              .memory_format(c10::MemoryFormat::Contiguous));
    int blocks, stride;
    grid_stride(K1, ceil_div(cols, 32), blocks, stride);
    auto stream = at::cuda::getCurrentCUDAStream();
    _h_des_deep<<<dim3(K1, blocks), kWarpsPerBlock * 32, 0, stream.stream()>>>(
        reinterpret_cast<const uint32_t*>(XS.data_ptr()),
        Y.data_ptr<int16_t>(),
        reinterpret_cast<const uint64_t*>(LF.data_ptr()),
        era_i32.data_ptr<int32_t>(),
        H.data_ptr<int64_t>(), cols, N, E, max_depth, stride, nodes);
    check_launch("h_des_deep");
    return H;
}

torch::Tensor h0_deep(torch::Tensor G, torch::Tensor LE, int max_depth) {
    check_deep(max_depth, "h0");
    TORCH_CHECK(G.is_cuda() && LE.is_cuda(), "G and LE must be CUDA tensors");
    TORCH_CHECK(G.scalar_type() == torch::kInt16, "G must be int16");
    TORCH_CHECK(LE.scalar_type() == torch::kUInt64,
                "LE must be uint64 for max_depth > 8 (packed codes exceed 32 bits)");
    const int nfolds = (int)LE.size(0);
    const int N = (int)LE.size(1);
    TORCH_CHECK(G.size(0) == N, "LE.size(1) must equal G.size(0)");
    const int nodes = 1 << max_depth;
    auto H0 = torch::zeros({nfolds, nodes, 2},
                           LE.options().dtype(torch::kLong)
                               .memory_format(c10::MemoryFormat::Contiguous));
    int blocks, stride;
    grid_stride(nfolds, ceil_div(N, 32), blocks, stride);
    auto stream = at::cuda::getCurrentCUDAStream();
    _h0_deep<<<dim3(nfolds, blocks), kWarpsPerBlock * 32, 0, stream.stream()>>>(
        G.data_ptr<int16_t>(),
        reinterpret_cast<const uint64_t*>(LE.data_ptr()),
        H0.data_ptr<int64_t>(), N, max_depth, stride, nodes);
    check_launch("h0_deep");
    return H0;
}

torch::Tensor h0_des_deep(torch::Tensor G, torch::Tensor LE,
                          torch::Tensor era_ends, int max_depth) {
    check_deep(max_depth, "h0_des");
    TORCH_CHECK(G.is_cuda() && LE.is_cuda() && era_ends.is_cuda(),
                "G, LE, era_ends must be CUDA tensors");
    TORCH_CHECK(G.scalar_type() == torch::kInt16, "G must be int16");
    TORCH_CHECK(era_ends.scalar_type() == torch::kInt32,
                "era_ends must be int32 on device");
    TORCH_CHECK(LE.scalar_type() == torch::kUInt64,
                "LE must be uint64 for max_depth > 8 (packed codes exceed 32 bits)");
    const int nfolds = (int)LE.size(0);
    const int N = (int)LE.size(1);
    const int E = (int)era_ends.size(0);
    TORCH_CHECK(G.size(0) == N, "LE.size(1) must equal G.size(0)");
    TORCH_CHECK(E >= 1 && E < (1 << 21), "era count out of supported range");
    auto ee_host = era_ends.to(torch::kCPU);
    TORCH_CHECK(ee_host.data_ptr<int32_t>()[E - 1] == N,
                "era_ends last value must equal N");
    const int nodes = 1 << max_depth;
    auto H0 = torch::zeros({nfolds, nodes, E, 2},
                           LE.options().dtype(torch::kLong)
                               .memory_format(c10::MemoryFormat::Contiguous));
    int blocks, stride;
    grid_stride(nfolds, ceil_div(N, 32), blocks, stride);
    auto stream = at::cuda::getCurrentCUDAStream();
    _h0_des_deep<<<dim3(nfolds, blocks), kWarpsPerBlock * 32, 0, stream.stream()>>>(
        G.data_ptr<int16_t>(),
        reinterpret_cast<const uint64_t*>(LE.data_ptr()),
        era_ends.data_ptr<int32_t>(),
        H0.data_ptr<int64_t>(), N, E, max_depth, stride, nodes);
    check_launch("h0_des_deep");
    return H0;
}
