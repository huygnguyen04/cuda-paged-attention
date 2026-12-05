// Contiguous and paged KV layouts behind one accessor.
//
// Both views answer the same question: where do the 16 tokens of page `page` start, for
// one slot, K or V, and head? Kernels loop over 16-token runs and call run_ptr() once per
// run, so the attention math is identical and only the address computation differs.
// The same structs hold host pointers on the CPU and device pointers on the GPU.
#pragma once
#include "config.h"

namespace cpa {

// Each slot owns one buffer [K|V][head][capacity tokens][128].
struct ContigView {
  half_bits* base;
  const std::uint64_t* slot_off;  // first element of each slot's buffer
  const int* slot_cap;            // capacity in tokens, a multiple of kPageTokens
  int heads;
  CPA_HD half_bits* run_ptr(int slot, int kv, int head, int page) const {
    const std::size_t cap = std::size_t(slot_cap[slot]);
    return base + slot_off[slot] + (std::size_t(kv) * heads + head) * cap * kHeadDim +
           std::size_t(page) * kRunElems;
  }
};

// All slots share one pool of pages [K|V][head][16 tokens][128].
struct PagedView {
  half_bits* pool;
  const int* table;      // physical page ids of all slots, concatenated
  const int* table_off;  // where each slot's entries start in `table`
  int heads;
  CPA_HD half_bits* run_ptr(int slot, int kv, int head, int page) const {
    const std::size_t phys = std::size_t(table[table_off[slot] + page]);
    return pool + phys * page_elems(heads) + (std::size_t(kv) * heads + head) * kRunElems;
  }
};

// Functions templated on a View are defined in .cpp/.cu files and explicitly instantiated
// for ContigView and PagedView. No other View is supported.

// A run of tokens whose K and V must be written into a slot.
struct GenRange {
  int slot;
  int key;        // data key: Request::id, never an index into the trace
  int first_tok;
  int count;
};

}  // namespace cpa
