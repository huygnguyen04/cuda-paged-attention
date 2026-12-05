#include "page_allocator.h"

#include <algorithm>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>

#include "kvgen.h"  // mix64, so the shuffle is the same with every standard library

namespace cpa {

PageAllocator::PageAllocator(int num_pages, Placement placement, std::uint64_t seed)
    : num_pages_(num_pages), placement_(placement) {
  if (num_pages <= 0) throw std::invalid_argument("PageAllocator: the pool needs at least one page");
  used_.assign(num_pages, 0);
  free_.resize(num_pages);
  std::iota(free_.begin(), free_.end(), 0);  // ascending order is already a valid min-heap
  if (placement == Placement::Shuffled) {
    // Fisher-Yates. The last element is handed out first.
    for (int i = num_pages - 1; i > 0; --i) {
      const std::uint64_t r = mix64(seed ^ mix64(std::uint64_t(i)));
      std::swap(free_[i], free_[std::size_t(r % std::uint64_t(i + 1))]);
    }
  }
}

bool PageAllocator::alloc(int n, std::vector<int>& out) {
  if (n < 0) throw std::invalid_argument("PageAllocator::alloc: negative page count");
  if (n > num_free()) return false;
  for (int i = 0; i < n; ++i) {
    if (placement_ == Placement::Ordered) std::pop_heap(free_.begin(), free_.end(), std::greater<int>());
    const int page = free_.back();
    free_.pop_back();
    used_[page] = 1;
    out.push_back(page);
  }
  return true;
}

void PageAllocator::free_all(std::vector<int>& pages) {
  for (int page : pages) {
    if (page < 0 || page >= num_pages_)
      throw std::logic_error("PageAllocator::free_all: page " + std::to_string(page) + " is out of range");
    if (!used_[page])
      throw std::logic_error("PageAllocator::free_all: double free of page " + std::to_string(page));
    used_[page] = 0;
    free_.push_back(page);
    if (placement_ == Placement::Ordered) std::push_heap(free_.begin(), free_.end(), std::greater<int>());
  }
  pages.clear();
}

int PageAllocator::num_free() const { return int(free_.size()); }

}  // namespace cpa
