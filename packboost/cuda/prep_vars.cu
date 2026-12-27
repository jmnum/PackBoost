#include <cuda_runtime.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <tuple>

__device__ __forceinline__ int16_t sat_i16_by_mbits(int x){
    const int lo = -((1<<15)); // grad_mbits = 15
    const int hi =  ((1<<15) - 1);
    x = (x < lo) ? lo : x;
    x = (x > hi) ? hi : x;
    return static_cast<int16_t>(x);
  }
  
// LeafT is uint8 for max_depth <= 8 (leaf codes < 256) and uint16
// for max_depth 9..10 (leaf codes up to 511).  The uint8
// instantiations are the original kernel, unchanged.
template <typename LeafT, typename T>
__global__ void _prep_vars(
      const LeafT* __restrict__ L,     // [K, Dm, N], N-contiguous
      T* __restrict__ LE,              // [K, N]
      const int32_t* __restrict__ Y,   // [N] (Q30)
      const int32_t* __restrict__ P,   // [N] (Q30)
      int16_t* __restrict__ G,         // [N]
      int nfolds,                      // K
      int max_depth,                   // D = 3..10
      int N,
      int stride)                      // tiles per block
  {
    const int ti = blockIdx.x;
    const int wi = threadIdx.x;  
  
    for (int i = 0; i < stride; ++i) {
      const int j = 32 * (stride * ti + i) + wi;
      if (j >= N) break;
  
      for (int k = 0; k < nfolds; ++k) {
        uint64_t v = 0u;
        
        #pragma unroll
        for (int d = 1; d < max_depth; ++d) {
          unsigned bit = (unsigned)(L[((size_t)k * (size_t)(max_depth - 1) + (size_t)(d - 1)) * (size_t)N + (size_t)j]);
          bit &= ((1u << d) - 1u);
          v |= ((uint64_t)bit) << ((d*(d-1))/2);
        }
  
        LE[(long long)k * (long long)N + j] = (T)v;
      }
  
      int32_t g32 = (int32_t)((long long)(((long long)Y[j] - (long long)P[j])) >> 20); //32 - qgrad_mbits
      G[j] = sat_i16_by_mbits(g32);
    }
}
  
std::tuple<torch::Tensor, torch::Tensor>
prep_vars(torch::Tensor L,  // [K, Dm, N], uint8 (D<=8) or uint16 (D>8)
            torch::Tensor Y,  // [N], int32 (Q30)
            torch::Tensor P)  // [N], int32 (Q30)
{
  
    const int64_t K   = L.size(0);
    const int64_t Dm  = L.size(1);            // max_depth - 1
    const int64_t N64 = L.size(2);
    
    const int  nfolds     = static_cast<int>(K);
    const int  max_depth  = static_cast<int>(Dm + 1);
    const int  N          = static_cast<int>(N64);
  
    static constexpr int lanes   = 32;
    static constexpr int strides = 512;
    const dim3 block(lanes, 1, 1);
    const dim3 grid (strides, 1, 1);
  
    int stride = (N + lanes * strides - 1) / (lanes * strides);
    if (stride < 1) stride = 1;
  
    // Pick output dtype for LE from max_depth (store as signed types; bit pattern preserved)
    c10::ScalarType le_dtype;
    if      (max_depth > 8) le_dtype = torch::kUInt64; // stores packed 64-bit
    else if (max_depth > 6) le_dtype = torch::kUInt32; // stores packed 32-bit
    else                    le_dtype = torch::kUInt16; // stores packed 16-bit
  
    auto opts_base = L.options().device(L.device()).memory_format(c10::MemoryFormat::Contiguous);
    auto LE = torch::empty({K, N64}, opts_base.dtype(le_dtype));
    auto G  = torch::empty({N64},     opts_base.dtype(torch::kInt16));
  
    // Grab stream
    auto stream = at::cuda::getCurrentCUDAStream();
  
    // Launch with matching unsigned pointer types: leaf codes are
    // uint8 for max_depth <= 8 and uint16 for max_depth 9..10.
    const int32_t* Yp = Y.data_ptr<int32_t>();
    const int32_t* Pp = P.data_ptr<int32_t>();
    int16_t*       Gp = G.data_ptr<int16_t>();

    if (max_depth > 8) {
      // Dispatch on the leaf dtype, not the depth: historical
      // callers pass uint8 L even at Dm=10 (codes truncated to
      // 8 bits, fields masked per depth in the kernel), while
      // depth 9..10 training passes uint16.
      auto* LEp = LE.data_ptr<uint64_t>();
      if (L.scalar_type() == torch::kUInt16) {
        const uint16_t* Lp = L.data_ptr<uint16_t>();
        _prep_vars<uint16_t, uint64_t><<<grid, block, 0, stream.stream()>>>(Lp, LEp, Yp, Pp, Gp, nfolds, max_depth, N, stride);
      } else {
        TORCH_CHECK(L.scalar_type() == torch::kByte,
                    "L must be uint8 or uint16");
        const uint8_t* Lp = L.data_ptr<uint8_t>();
        _prep_vars<uint8_t, uint64_t><<<grid, block, 0, stream.stream()>>>(Lp, LEp, Yp, Pp, Gp, nfolds, max_depth, N, stride);
      }
    } else if (max_depth > 6) {
      TORCH_CHECK(L.scalar_type() == torch::kByte,
                  "L must be uint8 for max_depth <= 8");
      const uint8_t* Lp = L.data_ptr<uint8_t>();
      auto* LEp = LE.data_ptr<uint32_t>();
      _prep_vars<uint8_t, uint32_t><<<grid, block, 0, stream.stream()>>>(Lp, LEp, Yp, Pp, Gp, nfolds, max_depth, N, stride);
    } else {
      TORCH_CHECK(L.scalar_type() == torch::kByte,
                  "L must be uint8 for max_depth <= 8");
      const uint8_t* Lp = L.data_ptr<uint8_t>();
      auto* LEp = LE.data_ptr<uint16_t>();
      _prep_vars<uint8_t, uint16_t><<<grid, block, 0, stream.stream()>>>(Lp, LEp, Yp, Pp, Gp, nfolds, max_depth, N, stride);
    }
  
    const auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "prep_vars kernel launch failed: ",
                cudaGetErrorString(err));
    return {LE, G};
}
