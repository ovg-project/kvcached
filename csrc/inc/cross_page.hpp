// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace kvcached {
namespace cross_page {

// Candidates are in address order. gain includes crossings to held pages.
// join[i] is one extra block if candidates i-1 and i are both taken.
struct Path {
  const std::vector<int64_t> &gain;
  const std::vector<uint8_t> &join;
  int64_t total;

  std::vector<uint64_t> scores(size_t lo, size_t hi, size_t k, bool reverse,
                               bool neighbor, size_t minimum = 0) const {
    // Leave one bit for the tie breaker. A narrow row halves the traffic
    // in the inner loop, including when reconstructing a placement.
    if (total <= std::numeric_limits<int32_t>::max() / 2) {
      auto row = solve<int32_t>(lo, hi, k, reverse, neighbor, minimum);
      return {row.begin(), row.end()};
    }
    return solve<uint64_t>(lo, hi, k, reverse, neighbor, minimum);
  }

  // Encode (blocks, took last page) with the tie breaker in the low bit.
  // A suboptimal predecessor trails by at least one block, so even a join
  // can only bring it level. Keep just one rolling row of scores.
  template <typename Score>
#if defined(__GNUC__) && !defined(__clang__) && defined(__OPTIMIZE__)
  // GCC 11 at -O2 leaves this budget loop scalar in the Python extension.
  __attribute__((optimize("tree-vectorize")))
#endif
  std::vector<Score>
  solve(size_t lo, size_t hi, size_t k, bool reverse, bool neighbor,
        size_t minimum) const {
    std::vector<Score> best(std::min(k, hi - lo) + 1);
    best[0] = neighbor;
    for (size_t offset = 0; offset < hi - lo; ++offset) {
      const size_t i = reverse ? hi - 1 - offset : lo + offset;
      const auto edge = reverse ? i + 1 : i;
      const Score linked = edge < join.size() && join[edge];
      const size_t remaining = hi - lo - offset - 1;
      const auto first = minimum > remaining ? minimum - remaining : 1;
      const Score gain_here = static_cast<Score>(gain[i]) * 2 + 1;
      for (size_t j = std::min(k, offset + 1); j >= first; --j) {
        const auto previous = best[j - 1];
        const auto take =
            (previous & ~Score{1}) + gain_here + 2 * (previous & linked);
        best[j] = std::max(take, best[j] & ~Score{1});
      }
      best[0] = 0;
    }
    return best;
  }

  // Recover an exact placement without storing a pages x budget table.
  // Split the path and count the crossing block at the cut just once.
  int64_t recover(size_t lo, size_t hi, size_t k, bool left, bool right,
                  std::vector<bool> &selected, int64_t need = 0) const {
    if (!k)
      return 0;
    if (hi - lo == k) {
      std::fill(selected.begin() + lo, selected.begin() + hi, true);
      int64_t blocks = 0;
      for (size_t i = lo; i < hi; ++i)
        blocks += gain[i] + ((i > lo || left) && join[i]);
      return blocks + (right && hi < join.size() && join[hi]);
    }
    const auto mid = lo + (hi - lo) / 2;
    size_t split = 0;
    bool bridge = false;
    int64_t best = -1;
    {
      const auto a = scores(lo, mid, k, false, left, k - std::min(k, hi - mid));
      const auto b = scores(mid, hi, k, true, right, k - std::min(k, mid - lo));
      for (size_t j = k - (b.size() - 1); j < a.size(); ++j) {
        const bool both = join[mid] & a[j] & b[k - j];
        const int64_t total = (a[j] >> 1) + (b[k - j] >> 1) + both;
        if (total >= best) {
          best = total;
          split = j;
          bridge = both;
        }
      }
    }
    // A failed feasibility probe needs only the score at the first cut.
    if (best < need)
      return best;
    if (bridge)
      selected[mid - 1] = selected[mid] = true;
    recover(lo, mid - bridge, split - bridge, left, bridge, selected);
    recover(mid + bridge, hi, k - split - bridge, bridge, right, selected);
    return best;
  }
};

// Return indices in native order, so equally useful idle reserves come first.
// Return (chosen indices, block count, reusable exact capacity prefix).
inline std::tuple<std::vector<size_t>, int64_t, std::vector<uint64_t>>
plan(const std::vector<int64_t> &gain, const std::vector<uint8_t> &join,
     const std::vector<size_t> &order, size_t budget, int64_t need,
     bool count_only) {
  const size_t n = gain.size();
  if (n != join.size() || n != order.size() || budget > n || need < 0)
    throw std::invalid_argument("invalid cross-page dimensions");
  std::vector<size_t> rank(n, n);
  int64_t total = 0;
  for (size_t i = 0; i < n; ++i) {
    if (order[i] >= n || rank[order[i]] != n || join[i] > 1 ||
        (!i && join[i]) || gain[i] < 0 ||
        gain[i] > std::numeric_limits<int64_t>::max() - total - join[i])
      throw std::invalid_argument("invalid cross-page candidate");
    rank[order[i]] = i;
    total += gain[i] + join[i];
  }
  const Path path{gain, join, total};
  std::vector<size_t> ids;
  if (count_only) {
    // Keep the rolling row for nearby quotes. Near a full pool, prune
    // unreachable counts instead of filling in the entire prefix.
    const size_t minimum = budget > n - n / 4 ? budget : 0;
    auto row = path.scores(0, n, budget, false, false, minimum);
    const auto blocks = static_cast<int64_t>(row.back() >> 1);
    if (minimum)
      return {ids, blocks, {}};
    for (auto &s : row)
      s >>= 1;
    return {ids, blocks, std::move(row)};
  }
  int64_t score = 0;
  std::vector<bool> selected(n);
  if (need) {
    // Bitmap + marginal gain. Only the two neighbors can change priority.
    std::vector<int64_t> value = gain;
    std::priority_queue<std::pair<int64_t, size_t>> queue;
    auto push = [&](size_t i) { queue.emplace(value[i], n - rank[i]); };
    for (size_t i = 0; i < n; ++i)
      push(i);
    for (size_t used = 0; used < budget && score < need;) {
      const auto i = order[n - queue.top().second];
      queue.pop();
      if (selected[i])
        continue;
      selected[i] = true;
      score += value[i];
      ++used;
      if (join[i] && !selected[i - 1]) {
        ++value[i - 1];
        push(i - 1);
      }
      if (i + 1 < n && join[i + 1] && !selected[i + 1]) {
        ++value[i + 1];
        push(i + 1);
      }
    }
  }
  if (!need || score < need) {
    std::fill(selected.begin(), selected.end(), false);
    score = path.recover(0, n, budget, false, false, selected, need);
    if (score < need)
      return {ids, score, {}};
  }
  for (auto i : order)
    if (selected[i])
      ids.push_back(i);
  return {std::move(ids), score, {}};
}
} // namespace cross_page
} // namespace kvcached
