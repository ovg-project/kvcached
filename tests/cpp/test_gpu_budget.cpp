// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0
#include "gpu_budget.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <csignal>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

using namespace kvcached;
constexpr uint64_t page = 2 * 1024 * 1024;

static void rejected(const std::function<void()> &action) {
  bool failed = false;
  try {
    action();
  } catch (const std::runtime_error &) {
    failed = true;
  }
  assert(failed);
}
static void child_ok(pid_t child) {
  int status = 0;
  assert(waitpid(child, &status, 0) == child);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}
static void signal_pipe(int fd) {
  char value = 1;
  assert(write(fd, &value, 1) == 1);
}
static void await_pipe(int fd) {
  char value;
  assert(read(fd, &value, 1) == 1);
}

// Exercise the same ordering as the static allocator registry: cleanup runs
// after main-thread TLS destruction, without an explicit shutdown call.
struct ExitBudgetCleanup {
  std::shared_ptr<GpuBudget> budget;
  std::unique_ptr<BudgetReceipt> receipt;
  size_t slot = 0;
  std::string path;
  std::string directory;
  ~ExitBudgetCleanup() {
    if (!budget)
      return;
    {
      BudgetMutation mutation(budget);
      receipt->release();
      mutation.finish();
      assert(budget->snapshot(slot).charged_bytes == 0);
    }
    receipt.reset();
    budget.reset();
    unlink(path.c_str());
    std::filesystem::remove_all(directory);
  }
};
static ExitBudgetCleanup exit_cleanup;

// Hold the observation lease until a different process has attached and
// queried the same live ledger. Neither control mode needs to reset it.
static void check_control_during_observation(const std::string &path) {
  static int start[2];
  static pid_t client;
  assert(pipe(start) == 0);
  client = fork();
  assert(client >= 0);
  if (!client) {
    alarm(5);
    await_pipe(start[0]);
    auto reader = GpuBudget::open_control(path, true);
    const auto observed = reader->observe_control("observed");
    auto engine = GpuBudget::open_control(path);
    const auto queried = engine->query_control("observed");
    assert(observed.generation && observed.generation == queried.generation);
    _exit(0);
  }
  GpuBudget::observation_test_hook = [](int) {
    signal_pipe(start[1]);
    child_ok(client);
  };
  const auto state = observe_gpu_budget(path);
  GpuBudget::observation_test_hook = nullptr;
  assert(!state.incomplete && state.pools.size() == 1);
  close(start[0]);
  close(start[1]);
}

static void check_observation(const std::string &path) {
  unlink(path.c_str());
  rejected([&] { observe_gpu_budget(path); });
  assert(access(path.c_str(), F_OK) != 0); // reader never creates a ledger
  rejected(
      [&] { observe_gpu_budget(std::filesystem::path(path).parent_path()); });
  unsigned samples = 0;
  auto budget = GpuBudget::connect(path, [&] {
    ++samples;
    return 8 * page;
  });
  auto slot = budget->register_pool("observed", 7);
  check_control_during_observation(path);
  // dup keeps the same open file description alive, just as fork does.
  // A new connection must be able to take the layout lease on either exit.
  static int inherited;
  static bool fail;
  for (bool inject : {false, true}) {
    inherited = -1;
    fail = inject;
    GpuBudget::observation_test_hook = [](int fd) {
      inherited = dup(fd);
      assert(inherited >= 0);
      assert(fcntl(fd, F_GETFL) & O_NONBLOCK);
      if (fail)
        throw std::runtime_error("injected observation failure");
    };
    if (fail)
      rejected([&] { observe_gpu_budget(path); });
    else
      assert(!observe_gpu_budget(path).incomplete);
    GpuBudget::observation_test_hook = nullptr;
    int probe = open(path.c_str(), O_RDWR | O_CLOEXEC);
    assert(probe >= 0 && inherited >= 0);
    struct flock lock{};
    lock.l_type = F_WRLCK;
    lock.l_whence = SEEK_SET;
    lock.l_start = 2;
    lock.l_len = 1;
    assert(fcntl(probe, F_OFD_SETLK, &lock) == 0);
    close(probe);
    close(inherited);
  }
  auto grant = budget->grant(slot, page);
  budget->set_instance_limit(slot, 4 * page, 9);
  const auto before = budget->snapshot(slot);
  int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  assert(fd >= 0 && flock(fd, LOCK_EX) == 0);
  // A separate process holds the ledger lock across open, mapping and reads.
  // If observation accidentally takes it, the bounded child dies, not hangs CI.
  auto child = fork();
  assert(child >= 0);
  if (!child) {
    alarm(5);
    const auto state = observe_gpu_budget(path);
    assert(!state.incomplete && state.pools.size() == 1);
    assert(state.budget_bytes == 8 * page);
    assert(state.last_sample_ns != 0);
    const auto &pool = state.pools.front();
    assert(pool.instance == "observed" && pool.group == 7);
    assert(pool.charged_bytes == page && pool.limit_bytes == 4 * page);
    assert(pool.has_revision && pool.revision == 9);
    _exit(0);
  }
  child_ok(child);
  assert(flock(fd, LOCK_UN) == 0);
  close(fd);
  const auto pending = observe_gpu_budget(path);
  assert(!pending.incomplete && pending.pools.size() == 1);
  const auto first = pending.pools.front().generation;
  assert(pending.pools.front().resident_bytes == 0);
  const auto after = budget->snapshot(slot);
  assert(after.sync_acquisitions == before.sync_acquisitions + 1);
  assert(samples == 1);
  auto receipt = grant->take(page);
  BudgetReceipt::set_resident({receipt.get()}, true);
  const auto resident = observe_gpu_budget(path);
  assert(resident.pools.at(0).resident_bytes == page);
  assert(resident.pools.at(0).charged_bytes == page);
  BudgetReceipt::set_resident({receipt.get()}, false);
  receipt->release();
  receipt.reset(); // Drop the allocator reference before testing slot reuse.
  grant.reset();
  auto next = budget->register_pool("observed", 8);
  auto other = budget->register_pool("other", 7);
  auto another = budget->grant(other, 2 * page);
  const auto all = observe_gpu_budget(path);
  assert(!all.incomplete && all.pools.size() == 3 && next != slot);
  assert(all.pools.at(0).charged_bytes == 0);
  assert(all.pools.at(1).group == 8 && all.pools.at(1).generation == first);
  assert(all.pools.at(1).revision == 9 &&
         all.pools.at(1).limit_bytes == 4 * page);
  assert(all.pools.at(2).instance == "other" && !all.pools.at(2).has_revision);
  assert(all.pools.at(2).charged_bytes == 2 * page);
  another.reset();
  auto keeper = GpuBudget::connect(path, [] { return 0; });
  budget.reset();
  assert(observe_gpu_budget(path).pools.empty());
  auto replacement = GpuBudget::connect(path, [] { return 0; });
  auto replacement_slot = replacement->register_pool("replacement", -3);
  assert(replacement_slot == slot);
  auto reused = observe_gpu_budget(path).pools.front();
  assert(reused.generation != first && reused.instance == "replacement");
  assert(reused.group == -3 && !reused.has_revision);
  assert(reused.charged_bytes == 0 && reused.limit_bytes == UINT64_MAX);
  replacement.reset();
  // Exercise slot reuse concurrent with atomic payload reads. These are
  // constructed race regressions, not a serving reproduction.
  std::atomic<bool> finished{false};
  std::thread writer([&] {
    for (unsigned i = 0; i < 500; ++i) {
      auto owner = GpuBudget::connect(path, [] { return 0; });
      const bool alternate = i % 2;
      auto index = owner->register_pool(alternate ? "aaaaaaaa" : "bbbbbbbb",
                                        alternate ? 1 : 2);
      auto held = owner->grant(index, page);
      owner->set_instance_limit(index, 2 * page, i);
    }
    finished = true;
  });
  do {
    try {
      for (const auto &pool : observe_gpu_budget(path).pools) {
        assert((pool.instance == "aaaaaaaa" && pool.group == 1) ||
               (pool.instance == "bbbbbbbb" && pool.group == 2));
        assert(pool.charged_bytes <= page);
      }
    } catch (const std::runtime_error &error) {
      // connect() temporarily owns the initialization lease. Only this
      // documented nonblocking-open failure is allowed by the race test.
      assert(std::string(error.what())
                 .find("KV budget observation initializing:") == 0);
    }
  } while (!finished);
  writer.join();
  keeper.reset();
  rejected([&] { observe_gpu_budget(path); }); // no epoch resurrection
  rejected([&] { GpuBudget::open_control(path, true); });
  rejected([&] { GpuBudget::open_control(path); });
  auto fresh = GpuBudget::connect(path, [] { return 3 * page; });
  assert(observe_gpu_budget(path).budget_bytes == 3 * page);
  fresh.reset();
  unlink(path.c_str());
  std::cout
      << "PASS observation: no flock/sample, reuse, concurrent lifecycle\n";
}

static void check_interrupted_initialization(const std::string &path) {
  for (bool crash : {false, true}) {
    {
      auto previous = GpuBudget::connect(path, [] { return 8 * page; });
      auto grant =
          previous->grant(previous->register_pool("old-epoch", 0), 2 * page);
      auto abandoned = grant->take(2 * page);
      grant->finish();
    }
    int sampling[2], finish[2], ready[2];
    assert(pipe(sampling) == 0 && pipe(finish) == 0 && pipe(ready) == 0);
    const auto initializer = fork();
    assert(initializer >= 0);
    if (!initializer) {
      rejected([&] {
        GpuBudget::connect(path, [&]() -> uint64_t {
          signal_pipe(sampling[1]);
          await_pipe(finish[0]);
          if (crash)
            _exit(0);
          throw std::runtime_error("interrupted initial sample");
        });
      });
      _exit(0);
    }
    await_pipe(sampling[0]);
    rejected([&] { observe_gpu_budget(path); });
    rejected([&] { GpuBudget::open_control(path, true); });
    pid_t waiters[2];
    for (int i = 0; i < 2; ++i) {
      waiters[i] = fork();
      assert(waiters[i] >= 0);
      if (!waiters[i]) {
        signal_pipe(ready[1]);
        auto fresh = GpuBudget::connect(path, [] { return page; });
        const auto state =
            fresh->snapshot(fresh->register_pool("new-epoch", 0));
        assert(state.budget_bytes == page && state.charged_bytes == 0);
        _exit(0);
      }
    }
    await_pipe(ready[0]);
    await_pipe(ready[0]);
    // Let both connectors enter the kernel wait while the sampler is held.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    signal_pipe(finish[1]);
    child_ok(initializer);
    child_ok(waiters[0]);
    child_ok(waiters[1]);
    for (int fd :
         {sampling[0], sampling[1], finish[0], finish[1], ready[0], ready[1]})
      close(fd);
  }
  std::cout << "PASS epoch initialization: failed and crashed samplers cannot "
               "publish stale state\n";
}

static void check_calibration_progress(const std::string &path) {
  auto budget = GpuBudget::connect(path, [] { return 3 * page; });
  auto contender = GpuBudget::connect(path, [] { return 0; });
  const auto slot = contender->register_pool("calibration-contender", 0);
  bool sampled = false;
  assert(budget->recalibrate([&] {
    // Neither recursive nor concurrent grants/refunds wait on the sampler.
    contender->grant(slot, page)->finish();
    std::thread worker([&] {
      auto grant = contender->grant(slot, page);
      auto receipt = grant->take(page);
      grant->finish();
      receipt->release();
    });
    worker.join();
    assert(!contender->recalibrate([&] {
      sampled = true;
      return page;
    }));
    assert(!sampled);
    assert(contender->snapshot(slot).charged_bytes == 0);
    return 2 * page;
  }));
  // The competing sample did not run, so it cannot publish out of order.
  assert(contender->recalibrate([] { return page; }));
  assert(contender->snapshot(slot).budget_bytes == page);
  std::cout << "PASS calibration: only samplers exclude each other\n";
}

static void check_bounded_refunds(const std::string &path) {
  auto budget = GpuBudget::connect(path, [] { return 512 * page; });
  const auto a = budget->register_pool("refund-batch", 0);
  const auto b = budget->register_pool("refund-batch", 1);
  std::vector<std::unique_ptr<BudgetReceipt>> receipts;
  const uint64_t total = 96 * page;
  for (auto slot : {a, b}) {
    auto grant = budget->grant(slot, total / 2);
    for (int i = 0; i < 48; ++i)
      receipts.push_back(grant->take(page));
    grant->finish();
  }
  BudgetMutation outer(budget);
  uint64_t released = 0;
  for (auto &receipt : receipts) {
    BudgetMutation nested(budget);
    receipt->release();
    released += page;
    nested.finish();
    const auto charged = budget->snapshot(a).charged_bytes;
    assert(charged >= total - released);
    assert(charged - (total - released) < kBudgetRefundBatchBytes);
  }
  assert(budget->snapshot(a).charged_bytes != total);
  outer.finish();
  assert(budget->snapshot(a).charged_bytes == 0);
  auto large = budget->grant(a, 2 * kBudgetRefundBatchBytes);
  auto handle = large->take(2 * kBudgetRefundBatchBytes);
  large->finish();
  BudgetMutation batch(budget);
  handle->release(); // an indivisible handle can exceed the batch threshold
  assert(budget->snapshot(a).charged_bytes == 0);
  batch.finish();
  std::cout
      << "PASS refunds: bounded bytes across nested scopes and large handles\n";
}

static void check_refund_failure(const std::string &path) {
  auto budget = GpuBudget::connect(path, [] { return 512 * page; });
  const auto slot = budget->register_pool("failed-refund", 0);
  auto grant = budget->grant(slot, kBudgetRefundBatchBytes + page);
  auto first = grant->take(page);
  auto incoming = grant->take(kBudgetRefundBatchBytes);
  grant->finish();
  BudgetMutation batch(budget);
  first->release();
  budget->set_accounting_test_hook([](int stage) {
    if (stage == 50)
      throw std::runtime_error("injected refund publication failure");
  });
  rejected([&] { incoming->release(); });
  rejected([&] { batch.finish(); });
  assert(budget->snapshot(slot).charged_bytes ==
         kBudgetRefundBatchBytes + page);
  // A failure cannot freeze sampling or silently discard the queued refund.
  assert(budget->recalibrate([] { return 2 * page; }));
  budget->set_accounting_test_hook(nullptr);
  BudgetMutation retry(budget);
  assert(budget->snapshot(slot).charged_bytes == kBudgetRefundBatchBytes);
  incoming->release();
  first->release();
  retry.finish();
  assert(budget->snapshot(slot).charged_bytes == 0);
  std::cout << "PASS refund failure: retained backlog and incoming receipt "
               "retry once\n";
}

static void check_capacity_recovery(const std::string &path) {
  {
    auto budget = GpuBudget::connect(path, [] { return 10 * page; });
    const auto slot = budget->register_pool("live-recovery", 0);
    auto grant = budget->grant(slot, 2 * page);
    auto resident = grant->take(2 * page);
    BudgetReceipt::set_resident({resident.get()}, true);
    grant->finish();
    assert(budget->recalibrate([] { return page; }));
    assert(budget->snapshot(slot).budget_bytes == 3 * page);
    rejected([&] { budget->grant(slot, 2 * page); });
    assert(budget->recalibrate([] { return 6 * page; }));
    assert(budget->snapshot(slot).budget_bytes == 8 * page);
    auto recovered = budget->grant(slot, 6 * page);
    rejected([&] { budget->grant(slot, 1); });
    recovered->finish();
    resident->release();
    assert(budget->snapshot(slot).charged_bytes == 0);
    assert(budget->recalibrate([] { return 0; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    const auto recovered_query = budget->snapshot(slot, [] { return page; });
    assert(recovered_query.budget_bytes == page);
  }
  // An idle owner can die before or during the sample, after a complete grant.
  // Its stale charge is retained on BOTH sides of budget-used; it must not
  // restrict future use of genuinely free memory or create extra credit.
  for (bool die_during_sample : {false, true}) {
    auto keeper = GpuBudget::connect(path, [] { return 3 * page; });
    const auto slot = keeper->register_pool("survivor", 0);
    int ready[2], finish[2];
    assert(pipe(ready) == 0 && pipe(finish) == 0);
    const auto child = fork();
    assert(child >= 0);
    if (!child) {
      auto owner = GpuBudget::connect(path, [] { return 0; });
      auto grant = owner->grant(owner->register_pool("dead-idle", 0), 2 * page);
      auto abandoned = grant->take(2 * page);
      grant->finish();
      signal_pipe(ready[1]);
      await_pipe(finish[0]);
      _exit(0);
    }
    await_pipe(ready[0]);
    if (!die_during_sample) {
      signal_pipe(finish[1]);
      child_ok(child);
    }
    assert(keeper->recalibrate([&] {
      if (die_during_sample) {
        signal_pipe(finish[1]);
        child_ok(child);
      }
      // The driver observes all 3 physical pages free after owner exit.
      return 3 * page;
    }));
    const auto state = keeper->snapshot(slot);
    assert(state.charged_bytes == 2 * page);
    assert(state.budget_bytes == (die_during_sample ? 3 : 5) * page);
    if (die_during_sample) {
      rejected([&] { keeper->grant(slot, 2 * page); });
      assert(keeper->recalibrate([] { return 3 * page; }));
    }
    auto full_free = keeper->grant(slot, 3 * page);
    rejected([&] { keeper->grant(slot, 1); });
    full_free->finish();
    assert(keeper->snapshot(slot).charged_bytes == 2 * page);
    // The dead owner cannot spend credit; a live pending grant still can.
    assert(keeper->recalibrate([] { return 2 * page; }));
    auto pending = keeper->grant(slot, 2 * page);
    assert(keeper->recalibrate([] { return 3 * page; }));
    assert(keeper->snapshot(slot).budget_bytes == 5 * page);
    rejected([&] { keeper->grant(slot, 2 * page); });
    keeper->grant(slot, page)->finish();
    pending->finish();
    for (int fd : {ready[0], ready[1], finish[0], finish[1]})
      close(fd);
  }
  std::cout << "PASS capacity recovery: temporary pressure, dead idle owners, "
               "death during sampling and exact remaining-credit bound\n";
}

static void check_owner_retirement(const std::string &path) {
  for (bool deficit : {false, true}) {
    auto keeper = GpuBudget::connect(path, [] { return 6 * page; });
    const auto slot = keeper->register_pool("survivor", 0);
    int ready[2], finish[2];
    assert(pipe(ready) == 0 && pipe(finish) == 0);
    const auto child = fork();
    assert(child >= 0);
    if (!child) {
      auto owner = GpuBudget::connect(path, [] { return 0; });
      const auto owned = owner->register_pool("restart", 0);
      owner->set_instance_limit(owned, 2 * page, 11);
      auto grant = owner->grant(owned, 2 * page);
      auto abandoned = grant->take(2 * page);
      grant->finish();
      signal_pipe(ready[1]);
      await_pipe(finish[0]);
      _exit(0);
    }
    await_pipe(ready[0]);
    // Registration must not retire an idle but still live owner.
    keeper->register_pool("observer", 1);
    assert(keeper->snapshot(slot).charged_bytes == 2 * page);
    if (deficit)
      assert(keeper->recalibrate([] { return -static_cast<int64_t>(page); }));
    const auto before = keeper->snapshot(slot);
    signal_pipe(finish[1]);
    child_ok(child);
    const auto restarted = keeper->register_pool("restart", 0);
    const auto after = keeper->snapshot(restarted);
    assert(after.charged_bytes == 0 && after.instance_charged_bytes == 0);
    assert(after.budget_bytes == (deficit ? 0 : 4 * page));
    const auto available = [](const BudgetSnapshot &s) {
      return s.budget_bytes > s.charged_bytes ? s.budget_bytes - s.charged_bytes
                                              : 0;
    };
    assert(available(before) == available(after));
    assert(after.sync_dead_owner_recoveries >= 1);
    // The last dead owner no longer pins the old instance revision.
    assert(keeper->set_instance_limit(restarted, 6 * page, 1) == "applied");
    assert(keeper->recalibrate([] { return 6 * page; }));
    keeper->grant(restarted, 6 * page)->finish();
    for (int fd : {ready[0], ready[1], finish[0], finish[1]})
      close(fd);
  }
  {
    auto budget = GpuBudget::connect(path, [] { return 8 * page; });
    const auto slot = budget->register_pool("deferred-refund", 0);
    auto grant = budget->grant(slot, 4 * page);
    auto receipt = grant->take(4 * page);
    grant->finish();
    BudgetReceipt::set_resident({receipt.get()}, true);
    BudgetMutation mutation(budget);
    BudgetReceipt::set_resident({receipt.get()}, false);
    receipt->release(); // physical free precedes the deferred ledger refund
    assert(budget->snapshot(slot).charged_bytes == 4 * page);
    assert(budget->recalibrate([] { return 8 * page; }));
    assert(budget->snapshot(slot).budget_bytes == 8 * page);
    mutation.finish();
    assert(budget->recalibrate([] { return 8 * page; }));
    assert(budget->snapshot(slot).budget_bytes == 8 * page);
  }
  std::cout << "PASS owner retirement: live lease, dead idle owner, deficit, "
               "deferred refund\n";
}

static void check_retirement_crash(const std::string &path) {
  for (int stage : {60, 61, 62}) {
    auto keeper = GpuBudget::connect(path, [] { return 6 * page; });
    const auto slot = keeper->register_pool("retirement-survivor", 0);
    auto child = fork();
    assert(child >= 0);
    if (!child) {
      auto owner = GpuBudget::connect(path, [] { return 0; });
      auto grant =
          owner->grant(owner->register_pool("dead-retirement", 0), 2 * page);
      auto abandoned = grant->take(2 * page);
      grant->finish();
      _exit(0);
    }
    child_ok(child);
    child = fork();
    assert(child >= 0);
    if (!child) {
      auto reaper = GpuBudget::connect(path, [] { return 0; });
      static int crash_stage;
      crash_stage = stage;
      reaper->set_accounting_test_hook([](int current) {
        if (crash_stage == current)
          _exit(0);
      });
      reaper->register_pool("interrupted-retirement", 0);
      _exit(2);
    }
    child_ok(child);
    const auto after = keeper->snapshot(slot);
    assert(after.budget_bytes == 4 * page);
    assert(after.charged_bytes <= 2 * page);
    assert(after.budget_bytes - after.charged_bytes <= 4 * page);
    keeper->register_pool("later-registration", 0);
    rejected([&] { keeper->grant(slot, 5 * page); });
    assert(keeper->recalibrate([] { return 6 * page; }));
    assert(keeper->snapshot(slot).charged_bytes == 0);
    keeper->grant(slot, 6 * page)->finish();
  }
  std::cout << "PASS retirement crash: all publication stages retain "
               "conservative credit\n";
}

static void check_startup_grants(const std::string &path) {
  constexpr uint64_t mib = 1024 * 1024;
  auto worker = GpuBudget::connect(path, [] { return 4096 * mib; });
  auto peer = GpuBudget::connect(path, [] { return 0; });
  const auto a = worker->register_pool("startup", 0);
  const auto b = peer->register_pool("neighbor", 0);
  BudgetSnapshot state;
  auto room = [&] { return state.budget_bytes - state.charged_bytes; };
  assert(worker->recalibrate([] { return 64 * mib; }, a, &state));
  const auto no_sample = []() -> int64_t {
    throw std::logic_error("unexpected sampling");
  };
  worker->allocate_zero_page(a, 16 * mib, no_sample, [&] {
    assert(!peer->recalibrate([] { return 64 * mib; }));
    rejected([&] { peer->grant(b, 49 * mib); });
    assert(peer->snapshot(b).charged_bytes == 0);
  });
  assert(peer->snapshot(b).budget_bytes == 48 * mib);
  try {
    worker->allocate_zero_page(a, 8 * mib, no_sample, [] {
      throw std::logic_error("driver allocation failed");
    });
    assert(false);
  } catch (const std::logic_error &) {
    assert(peer->snapshot(b).budget_bytes == 48 * mib);
  }
  assert(worker->recalibrate([] { return 2 * mib; }, a, &state));
  worker->allocate_zero_page(a, 4 * mib, [] { return 32 * mib; }, [] {});
  assert(peer->snapshot(b).budget_bytes == 28 * mib);
  // A peer completes a grant during each of the first two samples. The
  // zero page still fits once the driver's reading stabilizes.
  auto grant = peer->grant(b, 28 * mib);
  auto left = grant->take(14 * mib);
  auto right = grant->take(14 * mib);
  unsigned reads = 0, allocations = 0;
  worker->allocate_zero_page(
      a, 4 * mib,
      [&] {
        if (++reads <= 2)
          BudgetReceipt::set_resident({reads == 1 ? left.get() : right.get()},
                                      true);
        return 4 * mib;
      },
      [&] { ++allocations; });
  assert(reads == 3 && allocations == 1);
  assert(peer->snapshot(b).budget_bytes == 28 * mib);
  grant->finish();
  // Persistent churn cannot publish a partial sample or report a shortfall.
  reads = 0;
  try {
    worker->allocate_zero_page(
        a, 4 * mib,
        [&] {
          ++reads;
          BudgetReceipt::set_resident({left.get()}, false);
          BudgetReceipt::set_resident({left.get()}, true);
          return 4 * mib;
        },
        [&] { ++allocations; });
    assert(false);
  } catch (const std::runtime_error &e) {
    assert(std::string(e.what()).find("Timed out") == 0);
    assert(reads > 2 && allocations == 1);
    assert(peer->snapshot(b).budget_bytes == 28 * mib);
  }
  reads = 0;
  try {
    worker->allocate_zero_page(
        a, 4 * mib,
        [&] {
          ++reads;
          return 0;
        },
        [&] { ++allocations; });
    assert(false);
  } catch (const std::runtime_error &e) {
    assert(std::string(e.what()).find("capacity_exhausted:") == 0);
    assert(reads == 1 && allocations == 1);
  }
  left->release();
  right->release();
  const auto departed = fork();
  assert(departed >= 0);
  if (!departed) {
    auto owner = GpuBudget::connect(path, [] { return 0; });
    auto grant =
        owner->grant(owner->register_pool("zero-page-peer", 0), 3 * mib);
    auto receipt = grant->take(3 * mib);
    BudgetReceipt::set_resident({receipt.get()}, true);
    grant->finish();
    _exit(0);
  }
  child_ok(departed);
  try {
    worker->allocate_zero_page(a, 4 * mib, no_sample, [&] {
      peer->register_pool("retiring-peer", 0);
      throw std::logic_error("driver allocation failed");
    });
    assert(false);
  } catch (const std::logic_error &) {
    assert(peer->snapshot(b).budget_bytes == 25 * mib);
  }
  assert(worker->recalibrate([] { return 4096 * mib; }, a, &state));
  auto resident = peer->grant(b, 2032 * mib);
  auto pages = resident->take(2032 * mib);
  BudgetReceipt::set_resident({pages.get()}, true);
  resident->finish();
  assert(worker->recalibrate([] { return 2048 * mib; }, a, &state));
  assert(room() == 2048 * mib);
  pages->release();

  auto mixed = peer->grant(b, 64 * mib);
  auto mapped = mixed->take(16 * mib);
  BudgetReceipt::set_resident({mapped.get()}, true);
  assert(worker->recalibrate(
      [&] {
        peer->snapshot(
            b); // read-only polling cannot invalidate the observation
        return 64 * mib;
      },
      a, &state));
  assert(room() == 16 * mib && state.unreflected_bytes == 48 * mib);
  rejected([&] { peer->grant(b, 32 * mib); });
  assert(worker->recalibrate([] { return 2048 * mib; }, a, &state));
  assert(room() == 2000 * mib);
  mixed->finish(); // unused credits never needed a CUDA allocation
  std::unique_ptr<BudgetReceipt> raced;
  unsigned samples = 0;
  assert(worker->recalibrate(
      [&] {
        if (++samples > 1)
          return 16 * mib;
        mapped->release();
        auto fresh = peer->grant(b, 16 * mib);
        raced = fresh->take(16 * mib);
        BudgetReceipt::set_resident({raced.get()}, true);
        fresh->finish();
        return 32 * mib;
      },
      a, &state));
  assert(room() ==
         16 * mib); // same charge before/after, new pages during sample
  raced->release();
  assert(samples == 2);
  assert(worker->recalibrate([] { return 2048 * mib; }));
  auto in_flight = peer->grant(b, 64 * mib);
  auto becoming_resident = in_flight->take(64 * mib);
  samples = 0;
  assert(worker->recalibrate(
      [&] {
        if (!samples++) {
          BudgetReceipt::set_resident({becoming_resident.get()}, true);
          in_flight->finish();
        }
        return 80 * mib;
      },
      a, &state));
  assert(samples == 2 && room() == 80 * mib);
  becoming_resident->release();

  assert(worker->recalibrate([] { return 208 * mib; }));
  auto overlapping = peer->grant(b, 128 * mib);
  auto first_page = overlapping->take(64 * mib);
  auto second_page = overlapping->take(64 * mib);
  const auto before = peer->snapshot(b).budget_bytes;
  samples = 0;
  assert(!worker->recalibrate(
      [&] {
        BudgetReceipt::set_resident(
            {samples == 0 ? first_page.get() : second_page.get()}, true);
        return ++samples == 1 ? 208 * mib : 80 * mib;
      },
      a, &state));
  assert(samples == 2 && peer->snapshot(b).budget_bytes == before);
  overlapping->finish();
  assert(worker->recalibrate([] { return 80 * mib; }, a, &state));
  assert(room() == 80 * mib);
  first_page->release();
  second_page->release();
  // Aliases of the same ledger share both charges and residency.
  const auto alias = path + "-alias";
  std::filesystem::create_hard_link(path, alias);
  auto linked = GpuBudget::connect(alias, [] { return 0; });
  auto pending = linked->grant(linked->register_pool("linked", 0), 48 * mib);
  assert(worker->recalibrate([] { return 64 * mib; }, a, &state));
  assert(room() == 16 * mib && state.unreflected_bytes == 48 * mib);
  auto physical = pending->take(48 * mib);
  BudgetReceipt::set_resident({physical.get()}, true);
  pending->finish();
  assert(worker->recalibrate([] { return 64 * mib; }, a, &state));
  assert(room() == 64 * mib && state.unreflected_bytes == 0);
  physical->release();
  const auto child = fork();
  assert(child >= 0);
  if (!child) {
    auto dying = GpuBudget::connect(path, [] { return 0; });
    auto abandoned = dying->grant(dying->register_pool("dying", 0), 16 * mib);
    _exit(0);
  }
  child_ok(child);
  assert(worker->recalibrate([] { return 80 * mib; }, a, &state));
  assert(state.charged_bytes == 16 * mib && room() == 80 * mib);
}

static void check_observation_retry(const std::string &path) {
  const auto ledger = path + ".observe-retry";
  {
    auto budget = GpuBudget::connect(ledger, [] { return 1000; });
    const auto slot = budget->register_pool("observe-retry", 0);
    budget->configure_control_pool(slot, 120, 12, true, 1);
    budget->ready_control_pool(slot);
    auto observer = GpuBudget::open_control(ledger, true);
    static int writer_ready[2], writer_resume[2], observer_seen[2],
        observer_resume[2];
    assert(pipe(writer_ready) == 0 && pipe(writer_resume) == 0 &&
           pipe(observer_seen) == 0 && pipe(observer_resume) == 0);
    static std::atomic<bool> seen{false};
    seen = false;
    budget->set_accounting_test_hook([](int stage) {
      if (stage == 80) {
        signal_pipe(writer_ready[1]);
        await_pipe(writer_resume[0]);
      }
    });
    observer->set_accounting_test_hook([](int stage) {
      if (stage == 81 && !seen.exchange(true)) {
        signal_pipe(observer_seen[1]);
        await_pipe(observer_resume[0]);
      }
    });
    std::thread writer([&] { budget->query_control("observe-retry"); });
    await_pipe(writer_ready[0]);
    InstanceControl observed;
    std::thread reader(
        [&] { observed = observer->observe_control("observe-retry"); });
    await_pipe(observer_seen[0]);
    signal_pipe(writer_resume[1]);
    writer.join();
    signal_pipe(observer_resume[1]);
    reader.join();
    budget->set_accounting_test_hook(nullptr);
    observer->set_accounting_test_hook(nullptr);
    for (int fd : {writer_ready[0], writer_ready[1], writer_resume[0],
                   writer_resume[1], observer_seen[0], observer_seen[1],
                   observer_resume[0], observer_resume[1]})
      close(fd);
    std::cout << "OBSERVE_LIVE_WRITER_STATUS=" << observed.status << std::endl;
    assert(observed.status != "unavailable");
    assert(observer->observe_control("missing").status == "unavailable");
  }
  unlink(ledger.c_str());

  auto keeper = GpuBudget::connect(ledger, [] { return 8 * page; });
  const auto slot = keeper->register_pool("observe-dead-writer", 0);
  keeper->configure_control_pool(slot, 120, 12, true, 1);
  keeper->ready_control_pool(slot);
  auto observer = GpuBudget::open_control(ledger, true);
  auto child = fork();
  assert(child >= 0);
  if (!child) {
    auto owner = GpuBudget::connect(ledger, [] { return 0; });
    auto grant =
        owner->grant(owner->register_pool("dead-observer-owner", 0), 2 * page);
    auto abandoned = grant->take(2 * page);
    grant->finish();
    _exit(0);
  }
  child_ok(child);
  child = fork();
  assert(child >= 0);
  if (!child) {
    auto reaper = GpuBudget::connect(ledger, [] { return 0; });
    reaper->set_accounting_test_hook([](int stage) {
      if (stage == 60)
        _exit(0);
    });
    reaper->register_pool("interrupted-observer-write", 0);
    _exit(2);
  }
  child_ok(child);
  const auto started = std::chrono::steady_clock::now();
  const auto busy = observe_gpu_budget(ledger);
  assert(busy.incomplete && busy.pools.empty() && busy.budget_bytes == 0);
  assert(observer->observe_control("observe-dead-writer").status ==
         "unavailable");
  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - started)
                                .count();
  std::cout << "OBSERVE_DEAD_WRITER_MS=" << elapsed_ms << "\n";
  assert(elapsed_ms < 100);
  const auto recovered = keeper->query_control("observe-dead-writer");
  assert(recovered.registered_participants == 1);
  observer.reset();
  keeper.reset();
  unlink(ledger.c_str());
  std::cout << "PASS observation retry: live writer, missing instance, "
               "dead writer\n";
}

int main() {
  const char *temp = std::getenv("TMPDIR");
  std::string dir =
      std::string(temp ? temp : "/tmp") + "/kvcached-budget-test-XXXXXX";
  assert(mkdtemp(dir.data()));
  const std::string path = dir + "/budget";
  check_observation_retry(path);
  check_startup_grants(path);
  {
    auto budget = GpuBudget::connect(path, [] { return 6 * page; });
    auto same_gpu = GpuBudget::connect(path, []() -> uint64_t {
      throw std::runtime_error("resampled live epoch");
    });
    const auto a = budget->register_pool("instance-a", 0);
    const auto b = same_gpu->register_pool("instance-a", 1000);
    const auto c = same_gpu->register_pool("instance-b", 0);
    assert(budget->set_instance_limit(a, 4 * page, 7) == "applied");
    assert(same_gpu->set_instance_limit(b, 5 * page, 6) == "stale");
    assert(same_gpu->set_instance_limit(b, 5 * page, 7) == "conflict");
    auto first = budget->grant(a, 3 * page);
    auto receipt = first->take(2 * page);
    first->finish(); // unused credit returned exactly once
    first->finish();
    auto second = same_gpu->grant(b, 2 * page);
    auto other = second->take(2 * page);
    second->finish();
    assert(budget->snapshot(a).instance_charged_bytes == 4 * page);
    rejected([&] { same_gpu->grant(b, page); });
    auto unrelated = same_gpu->grant(c, 2 * page);
    rejected([&] { budget->grant(a, page); });
    BudgetReceipt::set_resident({receipt.get()}, true);
    BudgetReceipt::set_resident({other.get()}, true);
    assert(budget->recalibrate([] { return 0; }));
    unrelated->finish();
    assert(budget->set_instance_limit(a, page, 8) == "applied");
    rejected([&] { same_gpu->grant(b, page); });
    {
      BudgetMutation outer(budget);
      BudgetMutation nested(budget);
      receipt->release();
      receipt->release();
      nested.finish();
      assert(budget->snapshot(a).charged_bytes == 4 * page);
      outer.finish();
    }
    other->release();
    assert(budget->snapshot(a).charged_bytes == 0);
    assert(budget->set_instance_limit(a, 6 * page, 9) == "applied");
    assert(budget->recalibrate([&] {
      // Sampling does not hold the data lock or exclude grants.
      assert(same_gpu->snapshot(c).charged_bytes == 0);
      same_gpu->grant(c, page)->finish();
      return 5 * page;
    }));
    assert(budget->snapshot(a).budget_bytes == 5 * page);
    rejected([&] {
      budget->recalibrate([]() -> uint64_t {
        throw std::runtime_error("driver sample failed");
      });
    });
    auto recovered = same_gpu->grant(c, page);
    recovered->finish();
    // A local refund scope no longer rejects an otherwise valid sample.
    assert(budget->recalibrate([&] {
      BudgetMutation mutation(same_gpu);
      return 5 * page;
    }));
    assert(budget->snapshot(a).budget_bytes == 5 * page);
    const auto child = fork();
    assert(child >= 0);
    if (!child) {
      rejected([&] { budget->snapshot(a); });
      auto own = GpuBudget::connect(path, [] { return 0; });
      own->recalibrate([]() -> uint64_t { _exit(0); });
      _exit(2);
    }
    child_ok(child);
    auto after_crash = budget->grant(a, page);
    after_crash->finish(); // dead calibrator's kernel lease was released
    unsigned samples = 0;
    auto sampler = [&] {
      ++samples;
      return 4 * page;
    };
    budget->grant(a, page, nullptr, sampler)->finish();
    assert(samples == 0); // no query in the recent-sample fast path
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    budget->grant(a, page, nullptr, sampler)->finish();
    budget->grant(a, page, nullptr, sampler)->finish();
    assert(samples == 1 && budget->snapshot(a).budget_bytes == 4 * page);
    auto resident = budget->grant(a, 2 * page);
    auto physical = resident->take(2 * page);
    BudgetReceipt::set_resident({physical.get()}, true);
    assert(budget->recalibrate([] { return page; }));
    resident->finish();
    assert(budget->recalibrate([] { return page; }));
    assert(budget->snapshot(a).budget_bytes == 3 * page);
    rejected([&] { budget->grant(a, 2 * page); });
    physical->release();
    assert(budget->snapshot(a).charged_bytes == 0);
  }
  {
    auto keeper = GpuBudget::connect(path, [] { return 3 * page; });
    const auto slot = keeper->register_pool("keeper", 0);
    assert(keeper->set_instance_limit(slot, 2 * page, 17) == "applied");
    // Keep the epoch alive while more than one full instance table turns over.
    // A pool shared with the keeper must retain its cap and revision.
    for (unsigned i = 0; i < 300; ++i) {
      auto participant = GpuBudget::connect(path, [] { return 0; });
      const auto shared = participant->register_pool("keeper", 1000);
      const auto temporary =
          participant->register_pool("churn-" + std::to_string(i), 0);
      participant->grant(temporary, page)->finish();
      assert(participant->snapshot(shared).instance_limit_bytes == 2 * page);
      assert(participant->set_instance_limit(shared, page, 16) == "stale");
    }
    assert(keeper->snapshot(slot).charged_bytes == 0);
    assert(keeper->set_instance_limit(slot, 3 * page, 18) == "applied");
    int ready[2], start[2], held[2], finish[2];
    assert(pipe(ready) == 0 && pipe(start) == 0 && pipe(held) == 0 &&
           pipe(finish) == 0);
    pid_t children[2];
    for (int i = 0; i < 2; ++i) {
      children[i] = fork();
      assert(children[i] >= 0);
      if (!children[i]) {
        auto participant = GpuBudget::connect(path, [] { return 0; });
        const auto owner =
            participant->register_pool("worker-" + std::to_string(i), 0);
        signal_pipe(ready[1]);
        await_pipe(start[0]);
        std::unique_ptr<BudgetGrant> grant;
        try {
          grant = participant->grant(owner, 2 * page);
        } catch (const std::runtime_error &) {
        }
        signal_pipe(held[1]);
        await_pipe(finish[0]);
        if (grant)
          grant->finish();
        _exit(0);
      }
    }
    await_pipe(ready[0]);
    await_pipe(ready[0]);
    signal_pipe(start[1]);
    signal_pipe(start[1]);
    await_pipe(held[0]);
    await_pipe(held[0]);
    assert(keeper->snapshot(slot).charged_bytes == 2 * page);
    signal_pipe(finish[1]);
    signal_pipe(finish[1]);
    child_ok(children[0]);
    child_ok(children[1]);
    assert(keeper->snapshot(slot).charged_bytes == 0);
    for (int fd : {ready[0], ready[1], start[0], start[1], held[0], held[1],
                   finish[0], finish[1]})
      close(fd);
    auto child = fork();
    assert(child >= 0);
    if (!child) {
      auto owner = GpuBudget::connect(path, [] { return 0; });
#ifdef KVCACHED_BUDGET_TESTING
      // Die after publishing the charge, while the accounting lock is held.
      // Both synchronization implementations must recover exclusion without
      // guessing that the dead worker's physical resources have been released.
      owner->set_grant_test_hook([] { _exit(0); });
#endif
      auto grant = owner->grant(owner->register_pool("crashed", 0), 2 * page);
      (void)grant->take(
          page); // losing an owner is not a confirmed physical free
      _exit(0);
    }
    child_ok(child);
    assert(keeper->snapshot(slot).charged_bytes == 2 * page);
    keeper->grant(slot, page)->finish(); // recovered exclusion remains usable
    rejected([&] { keeper->grant(slot, 2 * page); });
    assert(keeper->recalibrate([] { return 3 * page; }));
  }
  {
    // Only a new epoch, after all participant leases close, discards old
    // credit.
    auto fresh = GpuBudget::connect(path, [] { return 3 * page; });
    auto slot = fresh->register_pool("new-epoch", 0);
    assert(fresh->snapshot(slot).charged_bytes == 0);
    assert(fresh->snapshot(slot).budget_bytes == 3 * page);
    auto grant = fresh->grant(slot, 2 * page);
    auto held = grant->take(page), pending = grant->take(page);
    grant->finish();
    BudgetReceipt::set_resident({held.get()}, true);
    const auto renamed = path + ".old";
    assert(rename(path.c_str(), renamed.c_str()) == 0);
    auto replacement = GpuBudget::connect(path, [] { return 0; });
    const auto replaced = [](auto op) {
      try {
        op();
        assert(false);
      } catch (const std::runtime_error &error) {
        assert(std::string(error.what()) == "KV budget segment was replaced");
      }
    };
    replaced([&] { fresh->grant(slot, page); });
    replaced([&] { BudgetReceipt::set_resident({pending.get()}, true); });
    std::vector<BudgetReceipt *> rollback{held.get(), pending.get()};
    rejected([&] {
      BudgetReceipt::release_batch(rollback, [&](size_t, bool &) {
        throw std::runtime_error("unmap before physical release");
      });
    });
    assert(held->resident() && !pending->resident());
    pending->release();
    auto newslot = replacement->register_pool("replacement", 0);
    BudgetReceipt::set_resident({held.get()}, false);
    BudgetMutation release(fresh);
    held->release();
    release.finish();
    assert(replacement->snapshot(newslot).charged_bytes == 0);
    unlink(renamed.c_str());
  }
  {
    auto budget = GpuBudget::connect(path, [] { return 4 * page; });
    auto slot = budget->register_pool("headroom-deficit", 0);
    auto grant = budget->grant(slot, 2 * page);
    auto first = grant->take(page);
    auto second = grant->take(page);
    BudgetReceipt::set_resident({first.get(), second.get()}, true);
    grant->finish();
    assert(budget->recalibrate([] { return -static_cast<int64_t>(page); }));
    assert(budget->snapshot(slot).budget_bytes == page);
    first->release();
    rejected([&] { budget->grant(slot, page); });
    second->release();
    budget->grant(slot, page)->finish();
    assert(budget->recalibrate([] { return INT64_MIN; }));
    assert(budget->snapshot(slot).budget_bytes == 0);
  }
  {
    auto budget = GpuBudget::connect(path, [] { return -1; });
    auto slot = budget->register_pool("initial-deficit", 0);
    assert(budget->snapshot(slot).budget_bytes == 0);
  }
  std::cout
      << "PASS calibration: headroom deficit survives release and retry\n";
  {
    auto budget = GpuBudget::connect(path, [] { return 10; });
    const auto low = budget->register_pool("low", 0);
    const auto high = budget->register_pool("high", 1, InstancePolicy{0, 1, 1});
    auto pending = budget->grant(high, 4);
    auto receipt = pending->take(4);
    pending->finish();
    rejected([&] { budget->grant(low, 4, nullptr, [] { return 8; }, true); });
    rejected([&] {
      budget->grant(
          low, 4, nullptr, [] { return GpuBudget::Headroom{10, 8}; }, true);
    });
    assert(budget->recalibrate([] { return 10; }));
    assert(budget->snapshot(low).budget_bytes == 10);
    rejected([&] { budget->grant(low, 6); });
    // Materializing during the sample cannot mint an extra four credits.
    assert(budget->recalibrate([&] {
      BudgetReceipt::set_resident({receipt.get()}, true);
      return 10;
    }));
    assert(budget->snapshot(low).budget_bytes == 10);
    budget->grant(low, 3, nullptr, [] { return 4; }, true)->finish();
    BudgetReceipt::set_resident({receipt.get()}, false);
    // Set the low estimate before the next periodic calibration.
    assert(budget->recalibrate([] { return 6; }));
    try {
      budget->grant(
          low, 3, nullptr,
          [&] {
            BudgetReceipt::set_resident({receipt.get()}, true);
            return 6;
          },
          true);
      assert(false);
    } catch (const std::runtime_error &e) {
      assert(std::string(e.what()).find(
                 "capacity_exhausted: live GPU headroom") == 0);
    }
    assert(budget->snapshot(low).budget_bytes == 6);
    assert(budget->recalibrate([] { return 6; }, true));
    budget->grant(low, 3, nullptr, [] { return 6; }, true)->finish();
    // Replacement between snapshot and publication is not continuous residency.
    assert(budget->recalibrate([&] {
      BudgetReceipt::set_resident({receipt.get()}, false);
      BudgetReceipt::set_resident({receipt.get()}, true);
      return 6;
    }));
    assert(budget->snapshot(low).budget_bytes == 6);
    receipt->release();
  }
  {
    // A live previous layout must keep its inode and every byte intact.
    // Only the exclusive first connection may initialize a new epoch.
    const auto legacy = path + ".old-layout";
    const int fd = open(legacy.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    assert(fd >= 0 && write(fd, "old", 3) == 3);
    struct flock active{};
    active.l_type = F_RDLCK;
    active.l_whence = SEEK_SET;
    active.l_len = 1;
    assert(fcntl(fd, F_OFD_SETLK, &active) == 0);
    rejected([&] { GpuBudget::connect(legacy, [] { return 10; }); });
    char bytes[3];
    assert(pread(fd, bytes, 3, 0) == 3 && std::string(bytes, 3) == "old");
    close(fd);
    auto upgraded = GpuBudget::connect(legacy, [] { return 10; });
    assert(upgraded->snapshot(upgraded->register_pool("new-layout", 0))
               .budget_bytes == 10);
    upgraded.reset();
    unlink(legacy.c_str());
  }
  for (bool fresh : {false, true}) {
    // Pause the lease holder just after or just before the driver read.
    // Both publish after contention, but only a new read satisfies the waiter.
    auto budget = GpuBudget::connect(path, [] { return 10; });
    auto slot = budget->register_pool("waiting", 0);
    static int ready[2], resume[2];
    assert(pipe(ready) == 0 && pipe(resume) == 0);
    auto pid = fork();
    assert(pid >= 0);
    if (!pid) {
      auto peer = GpuBudget::connect(path, [] { return 0; });
      static const int pause_at = fresh ? 71 : 72;
      peer->set_accounting_test_hook([](int stage) {
        if (stage == pause_at) {
          signal_pipe(ready[1]);
          await_pipe(resume[0]);
        }
      });
      assert(peer->recalibrate([] { return 6; }));
      _exit(0);
    }
    await_pipe(ready[0]);
    static std::atomic<bool> contended{false};
    contended = false;
    budget->set_accounting_test_hook([](int stage) {
      if (stage == 70)
        contended = true;
    });
    unsigned waiter_samples = 0;
    std::thread waiter([&] {
      assert(budget->recalibrate(
          [&] {
            ++waiter_samples;
            return 19;
          },
          true));
    });
    while (!contended)
      std::this_thread::yield();
    // Waiting on the lease must not hold the data lock.
    budget->grant(slot, 1)->finish();
    signal_pipe(resume[1]);
    waiter.join();
    child_ok(pid);
    assert(waiter_samples == (fresh ? 0u : 1u));
    assert(budget->snapshot(slot).budget_bytes == (fresh ? 6u : 19u));
    for (int fd : {ready[0], ready[1], resume[0], resume[1]})
      close(fd);
  }
  {
    auto budget = GpuBudget::connect(path, [] { return 20; });
    auto slot = budget->register_pool("bounded-sample-count", 0);
    std::this_thread::sleep_for(std::chrono::seconds(1));
    unsigned calls = 0;
    auto grant = budget->grant(
        slot, 3, nullptr,
        [&] {
          ++calls;
          return 9;
        },
        true);
    assert(calls == 1 && budget->snapshot(slot).budget_bytes == 9);
    grant->finish();
  }
  {
    auto b = GpuBudget::connect(path, [] { return 10; });
    auto slot = b->register_pool("release-failure", 0);
    auto grant = b->grant(slot, 4);
    auto done = grant->take(1), failing = grant->take(1),
         untouched = grant->take(1), pending = grant->take(1);
    grant->finish();
    BudgetReceipt::set_resident({done.get(), failing.get(), untouched.get()},
                                true);
    std::vector<BudgetReceipt *> batch{done.get(), failing.get(),
                                       untouched.get(), pending.get()};
    rejected([&] {
      BudgetReceipt::release_batch(batch, [&](size_t i, bool &release_started) {
        release_started = true;
        if (i == 1)
          throw std::runtime_error("injected physical release failure");
        assert(i == 0);
        done->release();
        done.reset();
      });
    });
    assert(!failing->resident() && untouched->resident() &&
           !pending->resident());
    assert(b->recalibrate([] { return 4; }));
    assert(b->snapshot(slot).budget_bytes == 5);
    failing->release();
    untouched->release();
    pending->release();
  }
  {
    constexpr auto chunk = kBudgetRefundBatchBytes;
    auto b =
        GpuBudget::connect(path, [] { return 3 * kBudgetRefundBatchBytes; });
    auto slot = b->register_pool("chunked-release", 0);
    auto grant = b->grant(slot, 3 * chunk);
    auto a = grant->take(chunk), middle = grant->take(chunk),
         last = grant->take(chunk);
    grant->finish();
    std::vector<BudgetReceipt *> all{a.get(), middle.get(), last.get()};
    BudgetReceipt::set_resident(all, true);
    BudgetReceipt::release_batch(all, [&](size_t i, bool &started) {
      for (size_t j = i + 1; j < all.size(); ++j)
        assert(all[j]->resident());
      assert(!all[i]->resident());
      started = true;
      all[i]->release();
    });
  }
  for (bool reuse : {false, true}) {
    for (bool bounded : {false, true}) {
      auto b = GpuBudget::connect(path, [] { return 10; });
      const auto local = b->register_pool("sampler", 0);
      int ready[2], finish[2];
      assert(pipe(ready) == 0 && pipe(finish) == 0);
      auto pid = fork();
      assert(pid >= 0);
      if (!pid) {
        auto peer = GpuBudget::connect(path, [] { return 0; });
        auto peer_slot = peer->register_pool("dying", 0);
        assert(peer_slot == 1);
        auto grant = peer->grant(peer_slot, 2);
        auto receipt = grant->take(2);
        grant->finish();
        signal_pipe(ready[1]);
        await_pipe(finish[0]);
        BudgetReceipt::set_resident({receipt.get()}, true);
        _exit(0);
      }
      await_pipe(ready[0]);
      auto read = [&] {
        const int64_t observed = 3;
        signal_pipe(finish[1]);
        child_ok(pid);
        const auto registered =
            b->register_pool(reuse ? "new owner" : "sampler", 0);
        assert(registered == (reuse ? 1 : local));
        assert(b->snapshot(local).charged_bytes == 0);
        return observed;
      };
      if (bounded) {
        rejected([&] { b->grant(local, 2, nullptr, read, true); });
      } else {
        assert(b->recalibrate(read));
        assert(b->snapshot(local).budget_bytes == 1);
        rejected([&] { b->grant(local, 2); });
      }
      assert(b->recalibrate([] { return 3; }));
      b->grant(local, 3)->finish();
      for (int fd : {ready[0], ready[1], finish[0], finish[1]})
        close(fd);
    }
  }
  check_observation(path);
  check_interrupted_initialization(path);
  check_capacity_recovery(path);
  check_owner_retirement(path);
  check_retirement_crash(path);
  check_calibration_progress(path);
  check_bounded_refunds(path);
  check_refund_failure(path);
  // A real static owner keeps its ledger alive through process teardown.
  exit_cleanup.path = dir + "/exit-budget";
  exit_cleanup.directory = dir;
  exit_cleanup.budget =
      GpuBudget::connect(exit_cleanup.path, [] { return page; });
  exit_cleanup.slot = exit_cleanup.budget->register_pool("static-owner", 0);
  auto exit_grant = exit_cleanup.budget->grant(exit_cleanup.slot, page);
  exit_cleanup.receipt = exit_grant->take(page);
  exit_grant->finish();
  unlink(path.c_str());
  std::cout << "PASS shared budget: limits, batches, processes, refunds, "
               "calibration, crash, epoch, inode\n";
}
