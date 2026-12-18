// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0
// Control clients must refuse a ledger that belongs to another user before
// taking any lock on it, unless they share its group. Linked with --wrap for
// geteuid, getegid and getgroups, so that this process can pose as another
// user: one outside the file's group, or a member of it.
#include "gpu_budget.hpp"

#include <cassert>
#include <cstdio>
#include <fcntl.h>
#include <stdexcept>
#include <unistd.h>

using namespace kvcached;

// A different uid and primary group; in_file_group adds the file's group
// (this process's real gid) as the only supplementary group.
static bool other_user = false;
static bool in_file_group = false;

extern "C" {
uid_t __real_geteuid();
gid_t __real_getegid();
int __real_getgroups(int size, gid_t list[]);
uid_t __wrap_geteuid() { return __real_geteuid() + (other_user ? 1 : 0); }
gid_t __wrap_getegid() { return __real_getegid() + (other_user ? 1 : 0); }
int __wrap_getgroups(int size, gid_t list[]) {
  if (!other_user)
    return __real_getgroups(size, list);
  if (!in_file_group)
    return 0;
  if (size > 0)
    list[0] = __real_getegid();
  return 1;
}
}

static bool refused(const std::string &path, bool observe) {
  try {
    GpuBudget::open_control(path, observe);
    return false;
  } catch (const std::runtime_error &) {
    return true;
  }
}

static void hold(int fd, short type, off_t start) {
  struct flock lock{};
  lock.l_type = type;
  lock.l_whence = SEEK_SET;
  lock.l_start = start;
  lock.l_len = 1;
  assert(fcntl(fd, F_OFD_SETLK, &lock) == 0);
}

int main() {
  if (__real_geteuid() == 0) {
    std::puts("control owner check skipped as root");
    return 0;
  }
  char directory[] = "/tmp/kvcached-control-owner-XXXXXX";
  assert(mkdtemp(directory));
  const auto path = std::string(directory) + "/ledger";
  {
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto slot = budget->register_pool("owner", 0);
    budget->configure_control_pool(slot, 120, 12, true, 1);
    budget->ready_control_pool(slot);

    // The same user can attach for queries and for observation.
    assert(GpuBudget::open_control(path)->query_control("owner").generation);
    assert(GpuBudget::open_control(path, true)
               ->observe_control("owner")
               .generation);

    // A ledger of another user, in a group this user is not in, is refused.
    other_user = true;
    assert(refused(path, false) && refused(path, true));
    // A member of the ledger's group may attach (ledgers are created 0660).
    in_file_group = true;
    assert(GpuBudget::open_control(path)->query_control("owner").generation);
    assert(!refused(path, true));
    in_file_group = false;
    other_user = false;
    assert(GpuBudget::open_control(path)->query_control("owner").generation);
  }
  unlink(path.c_str());

  // So is a file of another user whose locks are held: without waiting.
  const auto other = std::string(directory) + "/other";
  int held = open(other.c_str(), O_RDWR | O_CREAT, 0666);
  assert(held >= 0);
  hold(held, F_RDLCK, 2);
  hold(held, F_WRLCK, 0);
  other_user = true;
  alarm(10);
  assert(refused(other, false) && refused(other, true));
  alarm(0);
  other_user = false;
  close(held);
  unlink(other.c_str());
  rmdir(directory);
  std::puts("control owner check passed");
  return 0;
}
