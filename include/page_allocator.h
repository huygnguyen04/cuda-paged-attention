// Fixed pool of KV pages with a CPU-side free list. Holds page ids only, no KV data.
#pragma once
#include <cstdint>
#include <vector>

namespace cpa {

enum class Placement {
  Ordered,   // always hand out the lowest-numbered free pages
  Shuffled,  // free list starts in a seeded random order and is reused LIFO (fragmented)
};

class PageAllocator {
 public:
  PageAllocator(int num_pages, Placement placement, std::uint64_t seed = 1);

  // Append n pages to `out`. All or nothing: returns false and changes nothing if fewer
  // than n pages are free.
  bool alloc(int n, std::vector<int>& out);
  // Return every page in `pages` to the pool and clear it. Throws std::logic_error on a
  // double free or an out-of-range id.
  void free_all(std::vector<int>& pages);

  int num_pages() const { return num_pages_; }
  int num_free() const;
  int num_used() const { return num_pages_ - num_free(); }
  bool is_used(int page) const { return used_[page] != 0; }

 private:
  int num_pages_;
  Placement placement_;
  std::vector<int> free_;   // min-heap when Ordered, stack when Shuffled
  std::vector<char> used_;
};

}  // namespace cpa
