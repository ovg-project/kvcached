// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0
// Exercise the production planner from CPU pytest without a CUDA extension.
#include "cross_page.hpp"
#include <iostream>

int main() {
  size_t n, budget, reserved;
  int64_t need;
  bool count_only;
  while (std::cin >> n >> budget >> need >> count_only >> reserved) {
    std::vector<int64_t> gains(n);
    std::vector<uint8_t> joins(n);
    std::vector<size_t> order(n);
    for (auto &g : gains)
      std::cin >> g;
    for (auto &j : joins) {
      int edge;
      std::cin >> edge;
      j = edge;
    }
    for (auto &i : order)
      std::cin >> i;
    const auto [ids, score, capacities] = kvcached::cross_page::plan(
        gains, joins, order, budget, need, count_only, reserved);
    std::cout << score << ' ' << capacities.size();
    for (auto count : capacities)
      std::cout << ' ' << count;
    for (auto i : ids)
      std::cout << ' ' << i;
    std::cout << std::endl;
  }
}
