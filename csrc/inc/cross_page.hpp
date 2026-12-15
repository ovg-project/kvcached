// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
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

using IDs = std::vector<size_t>;
using Mask = std::vector<bool>;
struct Placement {
  IDs ids;
  int64_t blocks = 0;
};

// Address order defines the edges. The allocator's order defines tie breaks
// and puts idle reserves first. Neither order changes during a search.
struct Candidates {
  std::vector<int64_t> gain;
  std::vector<uint8_t> join;
  IDs order;

  int64_t added(size_t i, const Mask &chosen) const {
    return gain[i] + (join[i] && chosen[i - 1]) +
           (i + 1 < gain.size() && join[i + 1] && chosen[i + 1]);
  }

  Placement prefix(size_t k, int64_t need) const {
    Mask chosen(gain.size());
    Placement result;
    for (auto i : order) {
      if (result.ids.size() == k || (need && result.blocks >= need))
        break;
      result.blocks += added(i, chosen);
      chosen[i] = true;
      result.ids.push_back(i);
    }
    return result;
  }

  // Solve on a subset with some pages already mapped. An edge to a fixed
  // page becomes a gain. Gaps must never create an edge between survivors.
  Candidates project(const Mask &include, const Mask &fixed,
                     IDs &parent) const {
    Candidates sub;
    IDs index(gain.size());
    for (size_t i = 0; i < gain.size(); ++i) {
      if (!include[i])
        continue;
      index[i] = parent.size();
      parent.push_back(i);
      sub.gain.push_back(added(i, fixed));
      sub.join.push_back(join[i] && include[i - 1]);
    }
    for (auto i : order)
      if (include[i])
        sub.order.push_back(index[i]);
    return sub;
  }

  Path path() const {
    return {gain, join,
            std::accumulate(gain.begin(), gain.end(), int64_t{0}) +
                std::count(join.begin(), join.end(), uint8_t{1})};
  }

  Placement select(size_t budget, int64_t need, bool minimize) const {
    auto head = prefix(budget, need);
    const size_t n = gain.size();
    if (!budget || (budget == n && (!need || head.blocks < need)))
      return head;
    if (need && !minimize && head.blocks >= need)
      return head;
    const auto graph = path();
    if (minimize && need) {
      // The native prefix bounds the search. One row gives the exact
      // smallest feasible budget, with no repeated probes across bindings.
      const bool fits = head.blocks >= need;
      const size_t hi = fits ? head.ids.size() - 1 : budget;
      const uint64_t per_page =
          uint64_t(*std::max_element(gain.begin(), gain.end())) + 1;
      const size_t lo = 1 + (need - 1) / per_page;
      if (lo <= hi) {
        auto row = graph.scores(0, n, hi, false, false, lo);
        if (static_cast<int64_t>(row.back() >> 1) >= need) {
          budget = std::lower_bound(row.begin() + lo, row.end(),
                                    uint64_t(need) << 1) -
                   row.begin();
        } else if (fits) {
          return head;
        } else {
          return {{}, static_cast<int64_t>(row.back() >> 1)};
        }
      } else if (fits) {
        return head;
      }
    }
    IDs rank(n);
    for (size_t i = 0; i < n; ++i)
      rank[order[i]] = i;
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
      score = graph.recover(0, n, budget, false, false, selected, need);
      if (score < need)
        return {{}, score};
    }
    IDs ids;
    for (auto i : order)
      if (selected[i])
        ids.push_back(i);
    return {std::move(ids), score};
  }

  // With a fixed grant, minimize fresh mappings. Only connected components
  // containing a reserve need two counters. All other components share a
  // single fresh-page capacity row. The trace records the selected reserves.
  IDs mixed(const Mask &idle, size_t size, size_t low, size_t high,
            int64_t need) const {
    const size_t n = gain.size();
    IDs local;
    Mask ordinary(n, true);
    for (size_t i = 0; i < n;) {
      size_t end = i + 1;
      while (end < n && join[end])
        ++end;
      if (std::find(idle.begin() + i, idle.begin() + end, true) !=
          idle.begin() + end)
        for (size_t j = i; j < end; ++j) {
          local.push_back(j);
          ordinary[j] = false;
        }
      i = end;
    }
    const auto width = std::min(high, local.size()) + 1;
    const auto rows = size - low + 1;
    // Optional optimization only. Never turn a feasible grant into a miss.
    if (local.empty() || rows > 65536 / local.size() / width)
      return {};
    const auto states = width * rows;
    struct Cell {
      int64_t blocks = -1;
      bool last = false;
    };
    std::vector<Cell> dp(states);
    dp[0].blocks = 0;
    Mask trace(states * local.size());
    for (size_t t = 0; t < local.size(); ++t) {
      const auto i = local[t];
      const auto step = idle[i] ? width : 1;
      for (size_t j = states; j-- > 0;) {
        auto &cell = dp[j];
        cell.last = false;
        if (j < step || (!idle[i] && j % width == 0))
          continue;
        const auto prev = dp[j - step];
        if (prev.blocks < 0)
          continue;
        const auto value = prev.blocks + gain[i] + (prev.last && join[i]);
        if (value >= cell.blocks) {
          cell = {value, true};
          trace[t * states + j] = true;
        }
      }
    }
    IDs parent;
    const auto bulk = project(ordinary, Mask(n), parent);
    auto cap = bulk.path().scores(0, parent.size(), high, false, false,
                                  low > local.size() ? low - local.size() : 0);
    for (size_t f = low; f <= high; ++f) {
      const size_t r = size - f;
      for (size_t extra = 0; extra < width && extra <= f; ++extra) {
        size_t j = r * width + extra;
        if (dp[j].blocks < 0 || f - extra >= cap.size() ||
            dp[j].blocks + static_cast<int64_t>(cap[f - extra] >> 1) < need)
          continue;
        IDs subset;
        for (size_t t = local.size(); t-- > 0;) {
          if (!trace[t * states + j])
            continue;
          if (idle[local[t]])
            subset.push_back(local[t]);
          j -= idle[local[t]] ? width : 1;
        }
        return subset;
      }
    }
    return {};
  }

  // Include the fixed pages and find the remaining IDs among eligible pages.
  Placement complete(const IDs &fixed, const Mask &eligible, size_t budget,
                     int64_t need, bool minimize) const {
    Mask active(gain.size());
    Placement result;
    for (auto i : fixed) {
      result.blocks += added(i, active);
      active[i] = true;
      result.ids.push_back(i);
    }
    if (result.blocks >= need)
      return result;
    IDs parent;
    auto sub = project(eligible, active, parent);
    auto rest = sub.select(std::min(budget, parent.size()),
                           need - result.blocks, minimize);
    result.blocks += rest.blocks;
    for (auto i : rest.ids)
      result.ids.push_back(parent[i]);
    return result;
  }

  Placement prefer_reserves(Placement best, size_t reserved, size_t budget,
                            int64_t need) const {
    const auto n = gain.size(), size = best.ids.size();
    IDs reserves(order.begin(), order.begin() + reserved);
    Mask fresh(n, true);
    for (auto i : reserves)
      fresh[i] = false;
    size_t paid = std::count_if(best.ids.begin(), best.ids.end(),
                                [&](size_t i) { return fresh[i]; });
    if (paid <= 1 || size - paid == reserved)
      return best;

    // Granting all idle pages for free bounds the best possible saving.
    auto all = complete(reserves, fresh, paid - 1, need, true);
    if (all.blocks < need)
      return best;
    const size_t minimum = std::max(all.ids.size(), size) - reserved;
    if (minimum >= paid)
      return best;
    Mask feasible(n);
    for (auto i : all.ids)
      feasible[i] = true;
    auto preferred = complete({}, feasible, size, need, false);
    if (preferred.blocks >= need)
      return preferred;

    // For small queues, visit at most 16 subsets in native preference order.
    // Larger searches use the bounded two-counter DP above.
    size_t attempts = 0;
    for (size_t f = minimum; f < paid; ++f) {
      const size_t r = size - f;
      if (reserved > 16 && r < reserved) {
        attempts = 17;
        break;
      }
      size_t ways = 1;
      for (size_t i = 1; i <= std::min(r, reserved - r); ++i)
        ways = ways * (reserved - i + 1) / i;
      attempts += ways;
      if (attempts > 16)
        break;
    }
    if (attempts <= 16) {
      for (size_t f = minimum; f < paid; ++f) {
        std::vector<uint8_t> take(reserved);
        std::fill_n(take.begin(), size - f, 1);
        do {
          IDs subset;
          for (size_t j = 0; j < reserved; ++j)
            if (take[j])
              subset.push_back(order[j]);
          auto trial = complete(subset, fresh, f, need, false);
          if (trial.blocks >= need)
            return trial;
        } while (std::prev_permutation(take.begin(), take.end()));
      }
    } else {
      Mask idle = fresh;
      idle.flip();
      auto subset = mixed(idle, size, minimum, paid - 1, need);
      if (!subset.empty()) {
        Mask chosen(n);
        for (auto i : subset)
          chosen[i] = true;
        subset.clear();
        for (auto i : reserves)
          if (chosen[i])
            subset.push_back(i);
        auto trial = complete(subset, fresh, size - subset.size(), need, false);
        if (trial.blocks >= need)
          return trial;
      }
    }
    // If a same-size solution would require trimming, retain the feasible
    // all-reserve plan within the actual physical grant.
    if (paid > budget - reserved && all.ids.size() <= budget)
      return complete({}, feasible, all.ids.size(), need, true);
    return best;
  }
};

// Return indices in native order, so equally useful idle reserves come first.
// Return (chosen indices, block count, reusable exact capacity prefix).
inline std::tuple<std::vector<size_t>, int64_t, std::vector<uint64_t>>
plan(std::vector<int64_t> gain, std::vector<uint8_t> join, IDs order,
     size_t budget, int64_t need, bool count_only, size_t reserved = 0) {
  const size_t n = gain.size();
  if (n != join.size() || n != order.size() || reserved > budget ||
      budget > n || need < 0)
    throw std::invalid_argument("invalid cross-page dimensions");
  Mask seen(n);
  int64_t total = 0;
  for (size_t i = 0; i < n; ++i) {
    if (order[i] >= n || seen[order[i]] || join[i] > 1 || (!i && join[i]) ||
        gain[i] < 0 ||
        gain[i] > std::numeric_limits<int64_t>::max() - total - join[i])
      throw std::invalid_argument("invalid cross-page candidate");
    seen[order[i]] = true;
    total += gain[i] + join[i];
  }

  std::vector<size_t> ids;
  if (count_only) {
    const Path path{gain, join, total};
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
  const Candidates pool{std::move(gain), std::move(join), std::move(order)};
  if (need && reserved) {
    auto idle = pool.prefix(reserved, need);
    if (idle.blocks >= need)
      return {std::move(idle.ids), idle.blocks, {}};
  }
  auto result = pool.select(budget, need, true);
  if (result.blocks < need)
    return {ids, result.blocks, {}};
  if (need && reserved)
    result = pool.prefer_reserves(std::move(result), reserved, budget, need);
  return {std::move(result.ids), result.blocks, {}};
}
} // namespace cross_page
} // namespace kvcached
