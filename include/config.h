// Project-wide constants and the host/device qualifier.
#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define CPA_HD __host__ __device__ inline
#else
#define CPA_HD inline
#endif

namespace cpa {

constexpr int kHeadDim = 128;     // dimensions per attention head
constexpr int kPageTokens = 16;   // tokens per KV page
constexpr int kDefaultHeads = 32;
constexpr int kRunElems = kPageTokens * kHeadDim;  // one head's 16 tokens of K or V
constexpr float kScoreScale = 0.08838834764831845f;  // 1 / sqrt(kHeadDim)

// FP16 values are stored as raw bits in shared code so host and device agree on the type.
using half_bits = std::uint16_t;

enum Tensor : int { kK = 0, kV = 1, kQ = 2 };

CPA_HD int pages_for(int tokens) { return (tokens + kPageTokens - 1) / kPageTokens; }
// Elements in one page: [K|V][head][16 tokens][128 dims].
CPA_HD std::size_t page_elems(int heads) { return std::size_t(2) * heads * kRunElems; }
CPA_HD std::size_t page_bytes(int heads) { return page_elems(heads) * sizeof(half_bits); }

}  // namespace cpa
