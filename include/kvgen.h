// Deterministic synthetic Q/K/V values.
//
// A value depends only on (seed, tensor, request, token, head, dim). It never depends on
// the page or slot it is stored in, so an evicted request can be regenerated bit for bit
// anywhere, on the host or the device. Values are small integers over a power of two:
//   Q, K = n / 128,  |n| <= 256    V = n / 1024, |n| <= 1024
// so they are exact in FP16, and a 128-term Q.K dot product is exact in FP32 in any
// summation order (the scaled integer sum is at most 2^23).
#pragma once
#include "config.h"

namespace cpa {

CPA_HD std::uint64_t mix64(std::uint64_t x) {  // splitmix64 finalizer
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27; x *= 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// Key shared by the 128 dims of one (tensor, request, token, head) row.
CPA_HD std::uint64_t row_key(std::uint64_t seed, int tensor, int req, int tok, int head) {
  std::uint64_t k = mix64(seed + 0x9e3779b97f4a7c15ull * std::uint64_t(tensor + 1));
  k = mix64(k ^ (std::uint64_t(std::uint32_t(req)) << 32 | std::uint32_t(tok)));
  return mix64(k + 0x9e3779b97f4a7c15ull * std::uint64_t(head + 1));
}

// FP16 bits of n * 2^-shift. Exact for |n| <= 1024 and 0 <= shift <= 10.
CPA_HD half_bits half_from_scaled(int n, int shift) {
  if (n == 0) return 0;
  const std::uint32_t sign = n < 0 ? 0x8000u : 0u;
  const std::uint32_t a = std::uint32_t(n < 0 ? -n : n);
  int msb = 0;
  for (std::uint32_t t = a >> 1; t; t >>= 1) ++msb;
  const std::uint32_t mant = (a << (10 - msb)) & 0x3ffu;
  const std::uint32_t expo = std::uint32_t(msb - shift + 15);
  return half_bits(sign | expo << 10 | mant);
}

CPA_HD int value_shift(int tensor) { return tensor == kV ? 10 : 7; }
CPA_HD int value_range(int tensor) { return tensor == kV ? 1024 : 256; }

// Integer numerator for one dim. Four consecutive dims share one 64-bit hash.
CPA_HD int value_int(std::uint64_t key, int tensor, int dim) {
  const std::uint64_t h = mix64(key + 0x9e3779b97f4a7c15ull * std::uint64_t(dim / 4 + 1));
  const std::uint32_t lane = std::uint32_t(h >> (16 * (dim % 4))) & 0xffffu;
  const int r = value_range(tensor);
  return int((lane * std::uint32_t(2 * r + 1)) >> 16) - r;
}

CPA_HD half_bits value_bits(std::uint64_t key, int tensor, int dim) {
  return half_from_scaled(value_int(key, tensor, dim), value_shift(tensor));
}

// Fill one 128-dim row.
CPA_HD void fill_row(half_bits* dst, std::uint64_t seed, int tensor, int req, int tok, int head) {
  const std::uint64_t key = row_key(seed, tensor, req, tok, head);
  for (int d = 0; d < kHeadDim; ++d) dst[d] = value_bits(key, tensor, d);
}

}  // namespace cpa
