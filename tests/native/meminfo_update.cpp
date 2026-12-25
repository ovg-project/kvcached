// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0
// Drive MemInfoTracker::update_memory_usage from stdin. No CUDA allocation is
// made; compiling the header only needs the installed toolkit.
#include "mem_info_tracker.hpp"
#include <cstdint>
#include <iostream>
void now_to_string(char *buf, int length) { snprintf(buf, length, "test"); }
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  kvcached::MemInfoTracker tracker(4096, 0, argv[1]);
  std::cout << "ready" << std::endl;
  int64_t used = 0, prealloc = 0;
  while (std::cin >> used >> prealloc) {
    tracker.update_memory_usage(used, prealloc);
    std::cout << "updated" << std::endl;
  }
  return 0;
}
