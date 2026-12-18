// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#include "cross_page.hpp"
#include "exact_blocks.hpp"
#include "page_id_queue.hpp"
#include <cassert>
#include <iostream>

// Enumerate small fragmented paths independently of the planner. Exercise
// every budget, both ends of a cut, and the exact fallback after a greedy miss.
static void check_page_selection() {
  using kvcached::cross_page::plan;
  // The encoded score needs an extra bit, including for a final join.
  constexpr int64_t narrow = std::numeric_limits<int32_t>::max() / 2;
  for (int64_t total :
       {narrow, narrow + 1, std::numeric_limits<int64_t>::max()}) {
    const std::vector<int64_t> large{total - 2, 1, 0};
    for (bool quote : {false, true}) {
      const auto [ids, score, row] =
          plan(large, {0, 1, 0}, {0, 1, 2}, 2, 0, quote);
      assert(score == total);
    }
  }
  const std::vector<int64_t> gains{5, 4, 4, 5, 5, 5};
  const std::vector<size_t> order{0, 1, 2, 3, 4, 5};
  for (unsigned edges = 0; edges < 32; ++edges) {
    std::vector<uint8_t> joins(gains.size());
    for (size_t i = 1; i < joins.size(); ++i)
      joins[i] = (edges >> (i - 1)) & 1;
    auto score = [&](unsigned mask) {
      int64_t result = 0;
      for (size_t i = 0; i < gains.size(); ++i)
        if (mask & (1u << i))
          result += gains[i] + (joins[i] && (mask & (1u << (i - 1))));
      return result;
    };
    std::vector<int64_t> expected(gains.size() + 1);
    for (unsigned mask = 0; mask < (1u << gains.size()); ++mask) {
      auto &best = expected[__builtin_popcount(mask)];
      best = std::max(best, score(mask));
    }
    for (size_t k = 0; k < expected.size(); ++k) {
      const auto [empty, capacity, row] = plan(gains, joins, order, k, 0, true);
      assert(empty.empty() && capacity == expected[k]);
      for (size_t j = 0; j < row.size(); ++j)
        assert(static_cast<int64_t>(row[j]) == expected[j]);
      for (auto need : {int64_t{0}, expected[k]}) {
        const auto [ids, blocks, counts] =
            plan(gains, joins, order, k, need, false);
        assert(ids.size() == k && blocks == expected[k]);
        unsigned mask = 0;
        for (auto id : ids)
          mask |= 1u << id;
        assert(score(mask) == expected[k]);
      }
      assert(std::get<0>(plan(gains, joins, order, k, expected[k] + 1, false))
                 .empty());
    }
  }
}

// Compare the bounded reserve search with every possible allocation.
static void check_reserve_selection() {
  using namespace kvcached::cross_page;
  const Candidates pool{{1, 1, 0, 2, 0, 1, 1, 0},
                        {0, 1, 1, 0, 1, 0, 0, 1},
                        {3, 6, 4, 7, 1, 5, 2, 0}};
  Mask idle(8);
  for (size_t i = 0; i < 4; ++i)
    idle[pool.order[i]] = true;
  for (size_t size : {3, 4}) {
    for (int64_t need = 1; need <= 9; ++need) {
      const auto subset = pool.mixed(idle, size, 1, 2, need);
      size_t minimum = 3;
      unsigned chosen = 0;
      for (auto i : subset)
        chosen |= 1u << i;
      bool witnessed = false;
      for (unsigned mask = 0; mask < 256; ++mask) {
        if (size_t(__builtin_popcount(mask)) != size)
          continue;
        int64_t blocks = 0;
        unsigned reserves = 0;
        for (size_t i = 0; i < 8; ++i) {
          if (!(mask & (1u << i)))
            continue;
          if (idle[i])
            reserves |= 1u << i;
          blocks += pool.gain[i] + (pool.join[i] && (mask & (1u << (i - 1))));
        }
        size_t fresh = size - __builtin_popcount(reserves);
        if (fresh < 1 || fresh > 2 || blocks < need)
          continue;
        minimum = std::min(minimum, fresh);
        witnessed |= reserves == chosen;
      }
      if (minimum == 3)
        assert(subset.empty());
      else
        assert(witnessed && size - subset.size() == minimum);
    }
  }
}

int main() {
  check_page_selection();
  check_reserve_selection();
  using kvcached::claim_exact_blocks;
  std::vector<int64_t> free{1, 4, 7, 8};
  const auto before = free;
  assert(!claim_exact_blocks(free, {4, 5}));
  assert(free == before);
  for (const std::vector<int64_t> &bad : {std::vector<int64_t>{4, 4}, {-1}}) {
    bool rejected = false;
    try {
      claim_exact_blocks(free, bad);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    assert(rejected && free == before);
  }
  assert(claim_exact_blocks(free, {8, 4}));
  assert((free == std::vector<int64_t>{1, 7}));
  assert(claim_exact_blocks(free, {}));
  assert(claim_exact_blocks(free, {7, 1}));
  assert(free.empty());
  // One unrelated reserve, one free driver bundle: map the requested ID,
  // leaving no driver bytes for a sibling. If the driver is already full,
  // native trims the unrelated reserve first. A matching ID is free to use.
  const auto quote = kvcached::quote_exact_pages({2, 7}, {2}, {}, {7, 8}, 20);
  assert(quote && std::get<0>(*quote) == 20 &&
         std::get<1>(*quote) == std::vector<int64_t>({8}) &&
         std::get<2>(*quote) == 0);
  const auto local = kvcached::quote_exact_pages({2, 7}, {}, {2}, {7, 8}, 20);
  assert(local && std::get<2>(*local) == 1 &&
         std::get<1>(*local) == std::vector<int64_t>({8}));
  assert(!kvcached::quote_exact_pages({9}, {2}, {}, {7}, 20));
  std::deque<int64_t> reserved{5, 9, 10};
  assert(kvcached::extract_reserved_pages(reserved, {9, 17}) ==
         std::vector<int64_t>({9}));
  assert(reserved == std::deque<int64_t>({5, 10}));
  kvcached::PageIdQueue idle, reclaimed;
  for (int64_t id = 0; id < 24000; ++id)
    idle.push_back(id);
  for (int64_t id = 23999; id >= 20000; --id)
    idle.erase(idle.find(id));
  assert(idle.size() == 20000 && idle.front() == 0 && idle.back() == 19999);
  reclaimed.push_back(23999);
  idle.exchange(idle.begin(), reclaimed, reclaimed.begin());
  assert(idle.find(0) == idle.end() && idle.front() == 23999);
  assert(reclaimed.find(23999) == reclaimed.end() && reclaimed.front() == 0);
  idle.erase(idle.find(23999));
  idle.push_front(23999);
  idle.sort();
  assert(*idle.find(23999) == idle.back() && idle.front() == 1);
  const std::vector<int64_t> invalid_batch{24001, 24002, 1};
  bool duplicate = false;
  try {
    idle.insert(idle.end(), invalid_batch.begin(), invalid_batch.end());
  } catch (const std::logic_error &) {
    duplicate = true;
  }
  assert(duplicate && idle.size() == 20000 && idle.find(24001) == idle.end());
  std::cout << "exact block selection contracts passed\n";
}
