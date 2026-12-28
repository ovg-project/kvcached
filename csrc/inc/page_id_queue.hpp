// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <list>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace kvcached {

// FIFO order serves ordinary allocations. A stable iterator per idle ID lets
// exact claims remove an arbitrary page without scanning or shifting the queue.
class PageIdQueue {
  using List = std::list<int64_t>;
  List ids_;
  std::unordered_map<int64_t, List::iterator> positions_;

public:
  using iterator = List::const_iterator;
  PageIdQueue() = default;
  PageIdQueue(const PageIdQueue &) = delete;
  PageIdQueue &operator=(const PageIdQueue &) = delete;
  iterator begin() const { return ids_.begin(); }
  iterator end() const { return ids_.end(); }
  size_t size() const { return ids_.size(); }
  bool empty() const { return ids_.empty(); }
  int64_t front() const { return ids_.front(); }
  int64_t back() const { return ids_.back(); }
  iterator find(int64_t id) const {
    const auto it = positions_.find(id);
    return it == positions_.end() ? ids_.end() : iterator(it->second);
  }
  iterator insert(iterator before, int64_t id) {
    auto entry = positions_.try_emplace(id);
    if (!entry.second)
      throw std::logic_error("Duplicate idle page ID");
    try {
      return entry.first->second = ids_.insert(before, id);
    } catch (...) {
      positions_.erase(entry.first);
      throw;
    }
  }
  template <typename Input>
  void insert(iterator before, Input first, Input last) {
    if (first == last)
      return;
    const auto added = insert(before, *first);
    try {
      while (++first != last)
        insert(before, *first);
    } catch (...) {
      erase(added, before);
      throw;
    }
  }
  void push_front(int64_t id) { insert(begin(), id); }
  void push_back(int64_t id) { insert(end(), id); }
  iterator erase(iterator it) {
    positions_.erase(*it);
    return ids_.erase(it);
  }
  void erase(iterator first, iterator last) {
    while (first != last)
      first = erase(first);
  }
  void pop_front() { erase(begin()); }
  void pop_back() { erase(std::prev(end())); }
  void clear() {
    positions_.clear();
    ids_.clear();
  }
  void sort() { ids_.sort(); }

  // Preserve both queue positions when a reclaimed ID uses a free active slot.
  void exchange(iterator here, PageIdQueue &other, iterator there) {
    auto own = positions_.extract(*here);
    auto theirs = other.positions_.extract(*there);
    std::swap(*own.mapped(), *theirs.mapped());
    own.key() = *own.mapped();
    theirs.key() = *theirs.mapped();
    positions_.insert(std::move(own));
    other.positions_.insert(std::move(theirs));
  }
};

} // namespace kvcached
