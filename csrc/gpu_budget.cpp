// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0
#include "gpu_budget.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace kvcached {
namespace {
constexpr uint64_t kMagic = 0x4b56425544473134ULL;
constexpr uint64_t kSampleIntervalNs = 1000000000ULL;
constexpr size_t kInstances = 128;
constexpr size_t kPools = 1024;
constexpr size_t kName = 192;
constexpr off_t kPoolLeaseStart = 3;
static_assert(__atomic_always_lock_free(sizeof(uint64_t), nullptr),
              "shared budget needs lock-free aligned 64-bit publication");
uint64_t add(uint64_t a, uint64_t b) {
  if (b > UINT64_MAX - a)
    throw std::overflow_error("KV budget byte overflow");
  return a + b;
}
uint64_t saturating_add(uint64_t a, uint64_t b) {
  return b > UINT64_MAX - a ? UINT64_MAX : a + b;
}
uint64_t sampled_capacity(uint64_t charged, int64_t free_after_margin) {
  if (free_after_margin >= 0)
    return add(charged, static_cast<uint64_t>(free_after_margin));
  // Preserve the deficit until it is combined with resident charges. Handle
  // INT64_MIN without signed negation overflow.
  const auto deficit = static_cast<uint64_t>(-(free_after_margin + 1)) + 1;
  return charged > deficit ? charged - deficit : 0;
}
std::runtime_error system_error(const char *operation) {
  return std::runtime_error(std::string(operation) + ": " +
                            std::strerror(errno));
}
int lease(int fd, short type, bool wait, off_t start = 0) {
#ifdef F_OFD_SETLK
  struct flock lock{};
  lock.l_type = type;
  lock.l_whence = SEEK_SET;
  lock.l_start = start;
  lock.l_len = 1;
  int result;
  do {
    result = fcntl(fd, wait ? F_OFD_SETLKW : F_OFD_SETLK, &lock);
  } while (result < 0 && errno == EINTR);
  return result;
#else
  (void)fd;
  (void)type;
  (void)wait;
  (void)start;
  errno = ENOTSUP;
  return -1;
#endif
}
// Call with the layout lease held. Probe without taking byte 0: a control
// attachment must not make an otherwise idle ledger look live to another.
bool has_live_epoch(int fd) {
  struct flock usage{};
  usage.l_type = F_WRLCK;
  usage.l_whence = SEEK_SET;
  usage.l_len = 1;
  if (fcntl(fd, F_OFD_GETLK, &usage) < 0)
    throw system_error("inspect KV budget epoch");
  return usage.l_type == F_RDLCK;
}
// Serialize only samplers from sample start through publication. Grants,
// refunds and owner retirement never inspect or wait on this lease. Process
// death releases it, so a crashed sampler cannot leave a persistent gate.
struct CalibrationLease {
  int fd;
  explicit CalibrationLease(const std::string &path)
      : fd(open(path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW)) {
    if (fd < 0)
      throw system_error("open calibration lease");
  }
  ~CalibrationLease() { close(fd); }
};
uint64_t monotonic_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}
uint64_t env_bytes(const char *name) {
  const char *value = std::getenv(name);
  if (value == nullptr || *value == '\0')
    return 0;
  char *end = nullptr;
  errno = 0;
  const double number = std::strtod(value, &end);
  std::string suffix(end);
  std::transform(suffix.begin(), suffix.end(), suffix.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  double scale = 0;
  if (suffix.empty() || suffix == "b")
    scale = 1;
  else if (suffix == "k" || suffix == "kb")
    scale = 1024.0;
  else if (suffix == "m" || suffix == "mb")
    scale = 1024.0 * 1024;
  else if (suffix == "g" || suffix == "gb")
    scale = 1024.0 * 1024 * 1024;
  const double bytes = number * scale;
  // 2^64 is exact as a double, and nothing at or above it fits.
  if (errno != 0 || end == value || scale == 0 || !std::isfinite(bytes) ||
      bytes < 0 || bytes >= 18446744073709551616.0)
    throw std::invalid_argument(std::string(name) +
                                " must be a byte count such as 512M or 2G");
  return static_cast<uint64_t>(bytes);
}
} // namespace

InstancePolicy startup_policy_from_env() {
  InstancePolicy policy;
  policy.min_bytes = env_bytes("KVCACHED_MIN");
  policy.headroom_bytes = env_bytes("KVCACHED_HEADROOM");
  const char *priority = std::getenv("KVCACHED_PRIORITY");
  if (priority != nullptr && *priority != '\0') {
    char *end = nullptr;
    errno = 0;
    const long long parsed = std::strtoll(priority, &end, 10);
    if (errno != 0 || end == priority || *end != '\0')
      throw std::invalid_argument("KVCACHED_PRIORITY must be an integer");
    policy.priority = parsed;
  }
  return policy;
}

// Every observational load is atomic, including strings and reused slots.
// Writer serialization still provides authoritative admission/control ordering.
template <typename T> struct Observed {
  T value{};
  Observed() = default;
  Observed(const Observed &other) : value(static_cast<T>(other)) {}
  operator T() const { return __atomic_load_n(&value, __ATOMIC_SEQ_CST); }
  Observed &operator=(T next) {
    __atomic_store_n(&value, next, __ATOMIC_SEQ_CST);
    return *this;
  }
  Observed &operator=(const Observed &other) {
    return *this = static_cast<T>(other);
  }
};
void publish(Observed<uint64_t> &target, uint64_t value) { target = value; }

struct GpuBudget::Shared {
  Observed<uint64_t> magic;
  Observed<uint64_t> sequence;
  Observed<uint64_t> budget;
  // Waiters need a read that started after their request. Periodic sampling
  // is throttled from publication, even when the driver or the lock is slow.
  Observed<uint64_t> last_sample_started_ns;
  Observed<uint64_t> last_sample_ns;
  Observed<uint64_t> retired_bytes;
  Observed<uint64_t> next_generation;
  struct Instance {
    Observed<char> name[kName];
    std::string name_string() const {
      std::string result;
      for (const auto &c : name) {
        const char value = c;
        if (!value)
          break;
        result += value;
      }
      return result;
    }
    Observed<uint64_t> limit;
    Observed<uint64_t> revision;
    Observed<uint64_t> has_revision;
    Observed<int64_t> retention_tokens;
    Observed<uint64_t> retention_revision;
    Observed<uint64_t> limit_revision;
    Observed<uint64_t> has_limit_revision;
    Observed<uint64_t> valid;
    Observed<uint64_t> participants;
    Observed<uint64_t> generation;
    Observed<uint64_t> expected_participants;
    Observed<uint64_t> min;
    Observed<int64_t> priority;
    Observed<uint64_t> headroom;
    Observed<uint64_t> allow_running_reclaim;
    Observed<uint64_t> demand;
    Observed<uint64_t> empty;
    Observed<uint64_t> cache;
    Observed<uint64_t> releasing;
  } instances[kInstances];
  struct Pool {
    Observed<uint64_t> owner;
    Observed<uint64_t> instance;
    Observed<int64_t> group;
    alignas(8) Observed<uint64_t> charged;
    Observed<uint64_t> resident;
    Observed<uint64_t> withdrawals;
    Observed<uint64_t> capacity;
    Observed<uint64_t> page_bundle;
    Observed<uint64_t> minimum;
    Observed<uint64_t> ready;
    Observed<uint64_t> can_shrink;
    Observed<uint64_t> target;
    Observed<uint64_t> acknowledged_revision;
    Observed<uint64_t> acknowledged;
    Observed<uint64_t> failed_revision;
    Observed<uint64_t> failed;
    Observed<uint64_t> tiers_valid;
    Observed<uint64_t> empty;
    Observed<uint64_t> cache;
    Observed<uint64_t> releasing;
  } pools[kPools];
};

struct GpuBudget::Locked {
  GpuBudget &budget;
  std::unique_lock<std::mutex> local;
  bool publishing = false;
  enum class Inode { named, held };
  explicit Locked(GpuBudget &value, Inode inode = Inode::named)
      : budget(value), local(value.mutex_) {
    value.check_owner();
    const auto started = monotonic_ns();
    ++value.sync_acquisitions_;
    int result;
    do {
      result = flock(value.fd_, LOCK_EX | LOCK_NB);
    } while (result < 0 && errno == EINTR);
    if (result < 0 && (errno == EWOULDBLOCK || errno == EAGAIN)) {
      ++value.sync_contentions_;
      const auto waiting = monotonic_ns();
      do {
        result = flock(value.fd_, LOCK_EX);
      } while (result < 0 && errno == EINTR);
      value.sync_wait_ns_ += monotonic_ns() - waiting;
    }
    value.sync_acquire_ns_ += monotonic_ns() - started;
    if (result < 0)
      throw system_error("lock KV budget");
    struct stat held{}, current{};
    if (inode == Inode::named &&
        (fstat(value.fd_, &held) < 0 ||
         lstat(value.path_.c_str(), &current) < 0 ||
         held.st_dev != current.st_dev || held.st_ino != current.st_ino ||
         !S_ISREG(current.st_mode))) {
      flock(value.fd_, LOCK_UN);
      throw std::runtime_error("KV budget segment was replaced");
    }
    if (value.shared_ && value.shared_->magic == kMagic) {
      // A subsequent writer also recovers an odd sequence left by a dead
      // writer.
      value.shared_->sequence = (value.shared_->sequence + 1) | 1;
      publishing = true;
#ifdef KVCACHED_BUDGET_TESTING
      value.accounting_test_hook(80);
#endif
    }
  }
  ~Locked() {
    if (publishing)
      budget.shared_->sequence = budget.shared_->sequence + 1;
    flock(budget.fd_, LOCK_UN);
  }
};

std::shared_ptr<GpuBudget> GpuBudget::connect(const std::string &path,
                                              const Sampler &sampler) {
  return std::shared_ptr<GpuBudget>(new GpuBudget(path, sampler));
}

std::shared_ptr<GpuBudget> GpuBudget::open_control(const std::string &path,
                                                   bool observe) {
  return std::shared_ptr<GpuBudget>(new GpuBudget(path, observe));
}

GpuBudget::GpuBudget(const std::string &path, bool observe)
    : path_(path), pid_(getpid()) {
  fd_ = open(path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
  if (fd_ < 0)
    throw system_error("open live KV control");
  try {
    // Exclude initialization, but allow concurrent control and inventory reads.
    if (lease(fd_, F_RDLCK, !observe, 2) < 0)
      throw system_error("lock KV control attachment");
    if (!has_live_epoch(fd_))
      throw std::runtime_error("KV control instance is not running");
    if (lease(fd_, F_RDLCK, true) < 0)
      throw system_error("retain live KV control");
    {
      // The initialization lease stabilizes the layout. Observation must not
      // queue behind the accounting flock, even during attachment/teardown.
      std::unique_ptr<Locked> lock;
      if (!observe)
        lock = std::make_unique<Locked>(*this);
      struct stat info{};
      if (fstat(fd_, &info) < 0 ||
          info.st_size != static_cast<off_t>(sizeof(Shared)))
        throw std::runtime_error("incompatible live KV control layout");
      void *address = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE,
                           MAP_SHARED, fd_, 0);
      if (address == MAP_FAILED)
        throw system_error("map live KV control");
      shared_ = static_cast<Shared *>(address);
      if (shared_->magic != kMagic)
        throw std::runtime_error("incompatible live KV control protocol");
    }
    if (lease(fd_, F_UNLCK, false, 2) < 0)
      throw system_error("unlock KV control attachment");
  } catch (...) {
    if (shared_)
      munmap(shared_, sizeof(Shared));
    close(fd_);
    throw;
  }
}

GpuBudget::GpuBudget(const std::string &path, const Sampler &sampler)
    : path_(path), pid_(getpid()) {
  static std::atomic<uint64_t> next_owner{1};
  owner_ = (static_cast<uint64_t>(pid_) << 32) ^
           static_cast<uint64_t>(
               std::chrono::steady_clock::now().time_since_epoch().count()) ^
           next_owner.fetch_add(1);
  if (owner_ == 0)
    owner_ = 1;
  fd_ = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0660);
  if (fd_ < 0)
    throw system_error("open KV budget");
  try {
    // Serialize connection setup separately from accounting. If an initializer
    // dies, its successor must retry exclusive epoch ownership before taking a
    // read lease; queued readers must not accept the previous epoch's header.
    if (lease(fd_, F_WRLCK, true, 2) < 0)
      throw system_error("lock KV budget initialization");
    // The first live connection starts a new accounting epoch. Sampling free
    // memory includes any old untracked allocations, so they are not credited.
    // Keep the usage lease exclusive during this one-time initialization, but
    // release the data flock before asking the GPU driver for a sample.
    bool first = lease(fd_, F_WRLCK, false) == 0;
    if (!first) {
      if (errno != EAGAIN && errno != EACCES)
        throw system_error("retain KV budget");
      if (lease(fd_, F_RDLCK, true) < 0)
        throw system_error("retain KV budget");
    }
    {
      Locked lock(*this);
      struct stat info{};
      if (fstat(fd_, &info) < 0)
        throw system_error("stat KV budget");
      if (first) {
        if (ftruncate(fd_, sizeof(Shared)) < 0)
          throw system_error("size KV budget");
      } else if (info.st_size != static_cast<off_t>(sizeof(Shared))) {
        throw std::runtime_error("incompatible live KV budget layout");
      }
      void *address = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE,
                           MAP_SHARED, fd_, 0);
      if (address == MAP_FAILED)
        throw system_error("map KV budget");
      shared_ = static_cast<Shared *>(address);
      if (first)
        publish(shared_->magic, 0);
    }
    if (first) {
      const auto sample_started = monotonic_ns();
      const auto initial_budget = sampled_capacity(0, sampler().effective);
      Locked lock(*this);
      *shared_ = Shared{};
      shared_->budget = initial_budget;
      shared_->last_sample_started_ns = sample_started;
      shared_->last_sample_ns = monotonic_ns();
      shared_->next_generation = shared_->last_sample_ns;
      publish(shared_->magic, kMagic);
      if (lease(fd_, F_RDLCK, false) < 0)
        throw system_error("retain initialized KV budget");
    } else {
      Locked lock(*this);
      if (shared_->magic != kMagic)
        throw std::runtime_error("incompatible KV budget protocol");
    }
    if (lease(fd_, F_UNLCK, false, 2) < 0)
      throw system_error("unlock KV budget initialization");
  } catch (...) {
    if (shared_)
      munmap(shared_, sizeof(Shared));
    close(fd_);
    throw;
  }
}

GpuBudget::~GpuBudget() {
  if (getpid() == pid_ && shared_ && !slots_.empty()) {
    try {
      Locked lock(*this);
      for (auto slot : slots_) {
        auto &pool = shared_->pools[slot];
        // Unknown resources remain charged while any other participant lives.
        if (pool.owner == owner_ && pool.charged == 0) {
          invalidate_pool_reclaimable_locked(pool.instance);
          publish(pool.owner, 0);
        }
        if (pool.owner == 0 &&
            lease(fd_, F_UNLCK, false, kPoolLeaseStart + slot) < 0)
          throw system_error("release KV budget pool owner");
      }
      reclaim_instances_locked();
    } catch (const std::exception &error) {
      std::cerr << "KV budget teardown: " << error.what() << '\n';
    }
  }
  if (shared_)
    munmap(shared_, sizeof(Shared));
  if (fd_ >= 0)
    close(fd_);
}

void GpuBudget::check_owner() const {
  if (getpid() != pid_)
    throw std::runtime_error("reconnect KV budget after fork");
}

void GpuBudget::reclaim_instances_locked() {
  bool referenced[kInstances]{};
  for (const auto &pool : shared_->pools) {
    // Retain limits for live participants and for resources whose release has
    // not been confirmed, including resources left behind by a dead owner.
    if (pool.owner != 0 || pool.charged != 0) {
      if (pool.instance >= kInstances)
        throw std::runtime_error("invalid KV budget instance reference");
      referenced[pool.instance] = true;
    }
  }
  for (size_t i = 0; i < kInstances; ++i) {
    if (!referenced[i])
      publish(shared_->instances[i].valid, 0);
  }
}

// Retiring an owner is not a CUDA refund. Reduce the budget by the same
// charge before removing accounting, so spendable GPU credit cannot increase.
// A later sample can recover capacity actually observed free. Every shared
// change stays under the same short accounting lock.
void GpuBudget::retire_dead_pools() {
  Locked lock(*this);
  for (size_t i = 0; i < kPools; ++i) {
    auto &pool = shared_->pools[i];
    if (!pool.owner || pool.owner == owner_)
      continue;
    struct flock owner_lock{};
    owner_lock.l_type = F_WRLCK;
    owner_lock.l_whence = SEEK_SET;
    owner_lock.l_start = kPoolLeaseStart + i;
    owner_lock.l_len = 1;
    if (fcntl(fd_, F_OFD_GETLK, &owner_lock) < 0)
      throw system_error("inspect KV budget pool owner");
    if (owner_lock.l_type != F_UNLCK)
      continue;
    const auto charged = pool.charged;
    const auto budget = shared_->budget;
    publish(shared_->retired_bytes, add(shared_->retired_bytes, charged));
    publish(shared_->budget, budget > charged ? budget - charged : 0);
    accounting_test_hook(60);
    publish(pool.resident, 0);
    publish(pool.charged, 0);
    accounting_test_hook(61);
    invalidate_pool_reclaimable_locked(pool.instance);
    publish(pool.owner, 0);
    accounting_test_hook(62);
    ++sync_dead_owner_recoveries_;
  }
  reclaim_instances_locked();
}

size_t GpuBudget::register_pool(const std::string &instance, int64_t group,
                                const InstancePolicy &startup) {
  if (instance.empty() || instance.size() >= kName ||
      instance.find('\0') != std::string::npos)
    throw std::invalid_argument(
        "KV budget instance name must contain 1..191 bytes");
  retire_dead_pools();
  Locked lock(*this);
  // Also recover an instance published before pool registration was
  // interrupted.
  reclaim_instances_locked();
  size_t instance_index = kInstances;
  for (size_t i = 0; i < kInstances; ++i) {
    if (shared_->instances[i].valid &&
        instance == shared_->instances[i].name_string()) {
      instance_index = i;
      break;
    }
  }
  if (instance_index == kInstances) {
    for (size_t i = 0; i < kInstances; ++i) {
      auto &entry = shared_->instances[i];
      if (!entry.valid) {
        entry = Shared::Instance{};
        for (size_t n = 0; n < instance.size(); ++n)
          entry.name[n] = instance[n];
        entry.limit = UINT64_MAX;
        entry.retention_tokens = -1;
        entry.min = startup.min_bytes;
        entry.priority = startup.priority;
        entry.headroom = startup.headroom_bytes;
        entry.allow_running_reclaim = 1;
        entry.generation = add(shared_->next_generation, 1);
        shared_->next_generation = entry.generation;
        publish(entry.valid, 1);
        instance_index = i;
        break;
      }
    }
  }
  if (instance_index == kInstances)
    throw std::runtime_error("KV budget instance table is full");
  for (auto slot : slots_) {
    const auto &entry = shared_->pools[slot];
    if (entry.instance == instance_index && entry.group == group)
      return slot;
  }
  if (shared_->instances[instance_index].participants)
    throw std::runtime_error(
        "dynamic KV pool registration after control is unsupported");
  for (size_t i = 0; i < kPools; ++i) {
    auto &entry = shared_->pools[i];
    if (entry.owner == 0 && entry.charged == 0) {
      slots_.push_back(i); // allocate before publishing ownership
      if (lease(fd_, F_WRLCK, false, kPoolLeaseStart + i) < 0) {
        slots_.pop_back();
        throw system_error("retain KV budget pool owner");
      }
      entry = Shared::Pool{};
      entry.instance = instance_index;
      entry.group = group;
      invalidate_pool_reclaimable_locked(instance_index);
      publish(entry.owner, owner_);
      return i;
    }
  }
  throw std::runtime_error("KV budget pool table is full");
}

BudgetSnapshot GpuBudget::snapshot_locked(size_t slot) const {
  if (slot >= kPools || shared_->pools[slot].owner != owner_)
    throw std::runtime_error("invalid KV budget owner");
  BudgetSnapshot result;
  const auto instance = shared_->pools[slot].instance;
  result.budget_bytes = shared_->budget;
  result.instance_limit_bytes = shared_->instances[instance].limit;
  result.watermark_bytes = watermark_locked(instance, shared_);
  result.sync_acquisitions = sync_acquisitions_;
  result.sync_contentions = sync_contentions_;
  result.sync_acquire_ns = sync_acquire_ns_;
  result.sync_wait_ns = sync_wait_ns_;
  result.sync_dead_owner_recoveries = sync_dead_owner_recoveries_;
  for (const auto &entry : shared_->pools) {
    result.charged_bytes = add(result.charged_bytes, entry.charged);
    if (entry.instance == instance && entry.owner != 0)
      result.instance_charged_bytes =
          add(result.instance_charged_bytes, entry.charged);
  }
  return result;
}

// Liveness only, as control queries check it: a crashed instance's pools
// keep their entries, and nothing here refunds or retires them. Cleanup is
// the orchestrator's.
bool GpuBudget::pool_alive(size_t slot, const Shared *data) const {
  const auto &pool = data->pools[slot];
  if (!pool.owner)
    return false;
  if (pool.owner == owner_)
    return true;
  struct flock owner_lock{};
  owner_lock.l_type = F_WRLCK;
  owner_lock.l_whence = SEEK_SET;
  owner_lock.l_start = kPoolLeaseStart + slot;
  owner_lock.l_len = 1;
  if (fcntl(fd_, F_OFD_GETLK, &owner_lock) < 0)
    throw system_error("inspect KV budget pool owner");
  return owner_lock.l_type != F_UNLCK;
}

// The part of an instance's demand its max and live pools can still map.
// What it could not take anyway keeps nothing from other instances.
uint64_t GpuBudget::allowed_demand(size_t instance, uint64_t charged,
                                   const Shared *data) const {
  const auto &entry = data->instances[instance];
  uint64_t pool_room = 0;
  for (size_t slot = 0; slot < kPools; ++slot) {
    const auto &pool = data->pools[slot];
    if (!pool.owner || pool.instance != instance || !pool_alive(slot, data))
      continue;
    // Observe leases without refunding or retiring dead siblings. Unknown
    // geometry is unbounded; configured zero capacity is an actual bound.
    const uint64_t capacity = !pool.page_bundle    ? UINT64_MAX
                              : entry.participants ? pool.target
                                                   : pool.capacity;
    // Published targets are page-rounded. A pool still shrinking above its
    // target cannot grow, but must not consume another pool's usable room.
    pool_room = saturating_add(
        pool_room, capacity > pool.charged ? capacity - pool.charged : 0);
  }
  const uint64_t limit = entry.limit;
  return std::min<uint64_t>(
      entry.demand, std::min(pool_room, limit > charged ? limit - charged : 0));
}

// headroom + shortfall of #585, where the shortfall is the demand that the
// headroom does not cover. An instance none of whose pools is alive is not
// read; only instances that would count are checked.
uint64_t GpuBudget::watermark_locked(size_t instance,
                                     const Shared *data) const {
  const int64_t priority = data->instances[instance].priority;
  bool counted[kInstances]{};
  for (size_t i = 0; i < kInstances; ++i) {
    const auto &entry = data->instances[i];
    counted[i] = i != instance && entry.valid && entry.priority > priority &&
                 std::max<uint64_t>(entry.headroom, entry.demand) > 0;
  }
  bool live[kInstances]{};
  uint64_t charged[kInstances]{};
  for (size_t slot = 0; slot < kPools; ++slot) {
    const auto &pool = data->pools[slot];
    const uint64_t owner = pool.instance;
    if (owner >= kInstances || !counted[owner] || !pool.owner)
      continue;
    charged[owner] = add(charged[owner], pool.charged);
    if (!live[owner] && pool_alive(slot, data))
      live[owner] = true;
  }
  uint64_t total = 0;
  for (size_t i = 0; i < kInstances; ++i)
    if (live[i])
      total = saturating_add(
          total, std::max<uint64_t>(data->instances[i].headroom,
                                    allowed_demand(i, charged[i], data)));
  return total;
}

uint64_t ReclaimPlan::total() const {
  return saturating_add(saturating_add(empty_bytes, cache_bytes),
                        running_bytes);
}

// #585 section 4. From the highest priority down, each requester's need,
// max(headroom, demand) as in its watermark, that free memory (plus what is
// already being released) cannot cover is taken tier by tier: lower priorities'
// empty pages, then their prefix cache, then the requester's own cache, then
// lower priorities' running requests. Within a tier the lowest priority goes
// first, then the largest excess over min(min, max). A pool that cannot shrink
// keeps its own charge and never blocks the instance's shrinkable pools, and
// none is taken below its floor.
ReclaimPlan GpuBudget::reclaim_locked(size_t instance,
                                      const Shared *data) const {
  uint64_t charged[kInstances]{};
  uint64_t fixed_charged[kInstances]{};
  uint64_t release_unit[kInstances];
  std::fill(std::begin(release_unit), std::end(release_unit), UINT64_MAX);
  bool unknown_geometry[kInstances]{};
  bool detailed[kInstances];
  std::fill(std::begin(detailed), std::end(detailed), true);
  std::vector<size_t> live_pools[kInstances];
  bool live[kInstances]{};
  bool has_shrinkable[kInstances]{};
  uint64_t total = 0;
  for (size_t slot = 0; slot < kPools; ++slot) {
    const auto &pool = data->pools[slot];
    total = add(total, pool.charged);
    if (!pool.owner || pool.instance >= kInstances)
      continue;
    // A crashed instance neither asks nor gives (see watermark_locked).
    const bool alive = pool_alive(slot, data);
    if (alive) {
      live[pool.instance] = true;
      live_pools[pool.instance].push_back(slot);
      detailed[pool.instance] =
          detailed[pool.instance] && pool.tiers_valid && pool.page_bundle;
    }
    if (alive && pool.can_shrink) {
      has_shrinkable[pool.instance] = true;
      if (!pool.page_bundle)
        unknown_geometry[pool.instance] = true;
      else if (pool.charged > pool.minimum &&
               pool.charged - pool.minimum >= pool.page_bundle)
        release_unit[pool.instance] =
            std::min<uint64_t>(release_unit[pool.instance], pool.page_bundle);
    }
    charged[pool.instance] = add(charged[pool.instance], pool.charged);
    if (!pool.can_shrink)
      fixed_charged[pool.instance] =
          add(fixed_charged[pool.instance], pool.charged);
  }
  // Preserve registration/slot order, matching coupled pool execution. A
  // smallest-page-first reorder can strand a larger page behind the floor.
  enum Tier { kEmpty, kCache, kRunning, kTiers };
  uint64_t left[kTiers][kInstances]{};
  uint64_t pool_left[kTiers][kPools]{};
  uint64_t pool_assigned[kTiers][kPools]{};
  uint64_t excess[kInstances]{};
  uint64_t releasing = 0;
  std::vector<size_t> requesters;
  auto need = [&](size_t i) {
    return std::max<uint64_t>(data->instances[i].headroom,
                              allowed_demand(i, charged[i], data));
  };
  for (size_t i = 0; i < kInstances; ++i) {
    const auto &entry = data->instances[i];
    if (!live[i] || !entry.valid)
      continue;
    // Released pages stay charged until refunded; they are already given.
    uint64_t shrinkable_held = 0;
    uint64_t in_flight = std::min<uint64_t>(entry.releasing, charged[i]);
    if (detailed[i]) {
      in_flight = 0;
      for (const auto slot : live_pools[i]) {
        const auto &pool = data->pools[slot];
        const uint64_t refund =
            std::min<uint64_t>(pool.releasing, pool.charged);
        in_flight = add(in_flight, refund);
        if (!pool.can_shrink)
          continue;
        const uint64_t pool_held = pool.charged - refund;
        shrinkable_held = add(shrinkable_held, pool_held);
        uint64_t remaining =
            pool_held > pool.minimum ? pool_held - pool.minimum : 0;
        const uint64_t unit = pool.page_bundle;
        for (const Tier tier : {kEmpty, kCache, kRunning}) {
          const uint64_t offered = tier == kEmpty   ? uint64_t(pool.empty)
                                   : tier == kCache ? uint64_t(pool.cache)
                                                    : remaining;
          const uint64_t whole = std::min(offered, remaining) / unit * unit;
          pool_left[tier][slot] = whole;
          left[tier][i] = add(left[tier][i], whole);
          remaining -= whole;
        }
      }
    }
    const uint64_t held = charged[i] - in_flight;
    releasing = add(releasing, charged[i] - held);
    if (!detailed[i]) {
      shrinkable_held =
          has_shrinkable[i] && held > fixed_charged[i] ? held - fixed_charged[i]
                                                       : 0;
      left[kEmpty][i] = std::min<uint64_t>(entry.empty, shrinkable_held);
      left[kCache][i] =
          std::min<uint64_t>(entry.cache, shrinkable_held - left[kEmpty][i]);
      left[kRunning][i] = shrinkable_held - left[kEmpty][i] - left[kCache][i];
    }
    const uint64_t floor = std::min<uint64_t>(entry.min, entry.limit);
    if (has_shrinkable[i] && held > floor)
      excess[i] = std::min(held - floor, shrinkable_held);
    if (need(i))
      requesters.push_back(i);
  }
  auto priority = [&](size_t i) -> int64_t {
    return data->instances[i].priority;
  };
  std::stable_sort(
      requesters.begin(), requesters.end(),
      [&](size_t a, size_t b) { return priority(a) > priority(b); });
  ReclaimPlan assigned[kInstances];
  for (size_t i = 0; i < kInstances; ++i)
    assigned[i].limit_bytes = excess[i];
  auto give = [&](size_t victim, Tier tier, uint64_t bytes) {
    auto &plan = assigned[victim];
    (tier == kEmpty   ? plan.empty_bytes
     : tier == kCache ? plan.cache_bytes
                      : plan.running_bytes) += bytes;
  };
  auto pool_room = [&](size_t slot, Tier tier, uint64_t allowance) {
    const uint64_t unit = data->pools[slot].page_bundle;
    const uint64_t tail = pool_assigned[tier][slot] % unit;
    // More byte asks may share the page already planned for this tier. Only
    // newly needed whole pages consume the instance's remaining floor room.
    const uint64_t slack = tail ? unit - tail : 0;
    return std::min(pool_left[tier][slot],
                    saturating_add(slack, allowance / unit * unit));
  };
  for (const auto requester : requesters) {
    const auto watermark = watermark_locked(requester, data);
    const uint64_t budget = data->budget;
    const auto usable = budget > watermark ? budget - watermark : 0;
    const auto after_refunds = total - std::min(total, releasing);
    const auto available = usable > after_refunds ? usable - after_refunds : 0;
    const auto wanted = need(requester);
    uint64_t deficit = wanted > available ? wanted - available : 0;
    for (int step = 0; step < 4 && deficit; ++step) {
      if (step == 2) {
        // The requester's own cache: it evicts that itself when short.
        const auto take = std::min(deficit, left[kCache][requester]);
        left[kCache][requester] -= take;
        if (detailed[requester]) {
          uint64_t remaining = take;
          for (const auto slot : live_pools[requester]) {
            const auto used = std::min(remaining, pool_left[kCache][slot]);
            pool_left[kCache][slot] -= used;
            remaining -= used;
          }
        }
        deficit -= take;
        continue;
      }
      const Tier tier = step == 0 ? kEmpty : step == 1 ? kCache : kRunning;
      std::vector<size_t> victims;
      for (size_t i = 0; i < kInstances; ++i) {
        if (tier == kRunning && !data->instances[i].allow_running_reclaim)
          continue;
        if (detailed[i]) {
          if (left[tier][i] && priority(i) < priority(requester) &&
              std::any_of(live_pools[i].begin(), live_pools[i].end(),
                          [&](size_t slot) {
                            return pool_room(slot, tier, excess[i]) != 0;
                          }))
            victims.push_back(i);
          continue;
        }
        // Skip only snapshots where no live pool can release even one page.
        // Use the original limit: later asks can share an already asked page.
        if (excess[i] && left[tier][i] && priority(i) < priority(requester) &&
            (unknown_geometry[i] || release_unit[i] <= assigned[i].limit_bytes))
          victims.push_back(i);
      }
      std::stable_sort(victims.begin(), victims.end(), [&](size_t a, size_t b) {
        return priority(a) != priority(b) ? priority(a) < priority(b)
                                          : excess[a] > excess[b];
      });
      for (const auto victim : victims) {
        if (!deficit)
          break;
        if (detailed[victim]) {
          for (const auto slot : live_pools[victim]) {
            const auto take =
                std::min(deficit, pool_room(slot, tier, excess[victim]));
            if (!take)
              continue;
            const uint64_t unit = data->pools[slot].page_bundle;
            const uint64_t tail = pool_assigned[tier][slot] % unit;
            const uint64_t slack = tail ? unit - tail : 0;
            const uint64_t fresh = take > slack ? take - slack : 0;
            if (fresh)
              excess[victim] -= ((fresh - 1) / unit + 1) * unit;
            pool_assigned[tier][slot] += take;
            pool_left[tier][slot] -= take;
            left[tier][victim] -= take;
            give(victim, tier, take);
            deficit -= take;
          }
          continue;
        }
        const auto take =
            std::min({excess[victim], left[tier][victim], deficit});
        excess[victim] -= take;
        left[tier][victim] -= take;
        give(victim, tier, take);
        deficit -= take;
      }
    }
  }
  return assigned[instance];
}

ReclaimPlan GpuBudget::reclaim_plan(size_t slot) {
  Locked lock(*this);
  (void)snapshot_locked(slot);
  return reclaim_locked(shared_->pools[slot].instance, shared_);
}

void GpuBudget::invalidate_pool_reclaimable_locked(size_t instance) {
  for (auto &pool : shared_->pools)
    if (pool.instance == instance)
      pool.tiers_valid = 0;
}

bool GpuBudget::post_reclaimable(const std::string &instance,
                                 uint64_t generation, uint64_t empty,
                                 uint64_t cache, uint64_t releasing) {
  Locked lock(*this);
  for (auto &entry : shared_->instances) {
    if (entry.valid && entry.generation == generation &&
        instance == entry.name_string()) {
      const auto index = static_cast<size_t>(&entry - shared_->instances);
      invalidate_pool_reclaimable_locked(index);
      publish(entry.empty, empty);
      publish(entry.cache, cache);
      publish(entry.releasing, releasing);
      return true;
    }
  }
  return false;
}

void GpuBudget::set_reclaimable(size_t slot, uint64_t empty, uint64_t cache,
                                uint64_t releasing) {
  Locked lock(*this);
  (void)snapshot_locked(slot);
  auto &entry = shared_->instances[shared_->pools[slot].instance];
  invalidate_pool_reclaimable_locked(shared_->pools[slot].instance);
  publish(entry.empty, empty);
  publish(entry.cache, cache);
  publish(entry.releasing, releasing);
}

bool GpuBudget::post_pool_reclaimable(
    const std::string &instance, uint64_t generation,
    const std::vector<PoolReclaimable> &pools) {
  Locked lock(*this);
  size_t index = kInstances;
  for (size_t i = 0; i < kInstances; ++i) {
    const auto &entry = shared_->instances[i];
    if (entry.valid && entry.generation == generation &&
        entry.name_string() == instance) {
      index = i;
      break;
    }
  }
  if (index == kInstances || pools.empty())
    return false;
  bool included[kPools]{};
  uint64_t empty = 0, cache = 0, releasing = 0;
  for (const auto &levels : pools) {
    if (levels.slot >= kPools || included[levels.slot] || !levels.owner)
      return false;
    const auto &pool = shared_->pools[levels.slot];
    if (pool.owner != levels.owner || pool.instance != index ||
        !pool.page_bundle || !pool_alive(levels.slot, shared_))
      return false;
    // Overflow, like an invalid identity, must fail before any publication.
    if (levels.empty_bytes > UINT64_MAX - empty ||
        levels.cache_bytes > UINT64_MAX - cache ||
        levels.releasing_bytes > UINT64_MAX - releasing)
      return false;
    empty += levels.empty_bytes;
    cache += levels.cache_bytes;
    releasing += levels.releasing_bytes;
    included[levels.slot] = true;
  }
  for (size_t slot = 0; slot < kPools; ++slot) {
    const auto &pool = shared_->pools[slot];
    if (pool.owner && pool.instance == index && pool_alive(slot, shared_) &&
        !included[slot])
      return false;
  }
  invalidate_pool_reclaimable_locked(index);
  for (const auto &levels : pools) {
    auto &pool = shared_->pools[levels.slot];
    pool.empty = levels.empty_bytes;
    pool.cache = levels.cache_bytes;
    pool.releasing = levels.releasing_bytes;
    pool.tiers_valid = 1;
  }
  auto &entry = shared_->instances[index];
  entry.empty = empty;
  entry.cache = cache;
  entry.releasing = releasing;
  return true;
}

bool GpuBudget::post_demand(const std::string &instance, uint64_t generation,
                            uint64_t bytes) {
  Locked lock(*this);
  for (auto &entry : shared_->instances) {
    if (entry.valid && entry.generation == generation &&
        instance == entry.name_string()) {
      if (entry.demand != bytes)
        publish(entry.demand, bytes);
      return true;
    }
  }
  return false;
}

void GpuBudget::set_demand(size_t slot, uint64_t bytes) {
  Locked lock(*this);
  (void)snapshot_locked(slot);
  auto &entry = shared_->instances[shared_->pools[slot].instance];
  if (entry.demand != bytes)
    publish(entry.demand, bytes);
}

BudgetSnapshot GpuBudget::snapshot(size_t slot, const Sampler &sampler) {
  bool sample_due = false;
  if (sampler) {
    Locked lock(*this);
    sample_due = monotonic_ns() - shared_->last_sample_ns >= kSampleIntervalNs;
  }
  // Admission queries also refresh an exhausted budget: waiting for another
  // grant would otherwise prevent a scheduler from observing recovered memory.
  if (sample_due)
    recalibrate(sampler);
  Locked lock(*this);
  return snapshot_locked(slot);
}

void GpuBudget::accounting_test_hook(int stage) {
#ifdef KVCACHED_BUDGET_TESTING
  if (accounting_test_hook_)
    accounting_test_hook_(stage);
#else
  (void)stage;
#endif
}

std::unique_ptr<BudgetGrant> GpuBudget::grant(size_t slot, uint64_t bytes,
                                              BudgetSnapshot *observed,
                                              const Sampler &sampler,
                                              bool bounded) {
  auto result = std::make_unique<BudgetGrant>(shared_from_this(), slot, 0);
  PhysicalSample sample;
  bool attempted_sample = false;
  if (bounded) {
    if (!sampler)
      throw std::invalid_argument(
          "bounded KV admission requires a driver sampler");
    bool due;
    {
      Locked lock(*this);
      due = monotonic_ns() - shared_->last_sample_ns >= kSampleIntervalNs;
      if (!due)
        sample = begin_sample_locked();
    }
    attempted_sample = true;
    if (!due || !calibrate(sampler, false, sample)) {
      if (due) {
        Locked lock(*this);
        sample = begin_sample_locked();
      }
      sample.room = sampler();
    }
  }
  for (;;) {
    {
      Locked lock(*this);
      const bool sample_due =
          sampler && !attempted_sample &&
          monotonic_ns() - shared_->last_sample_ns >= kSampleIntervalNs;
      if (!sample_due) {
        const auto state = snapshot_locked(slot);
        if (observed)
          *observed = state;
        // Free memory under the watermark is kept for higher priorities.
        const auto usable = state.budget_bytes > state.watermark_bytes
                                ? state.budget_bytes - state.watermark_bytes
                                : 0;
        // A caller's live sample is a ceiling on this grant only. It never
        // increases shared capacity or refunds an outstanding peer grant.
        if (bounded) {
          if (state.instance_charged_bytes > state.instance_limit_bytes ||
              bytes > state.instance_limit_bytes - state.instance_charged_bytes)
            throw std::runtime_error(
                "capacity_exhausted: instance KV limit would be exceeded");
          const auto raw = std::min(sample.room.effective, sample.room.driver);
          const auto cap = sampled_budget_locked(sample, raw);
          if (cap < state.charged_bytes ||
              cap - state.charged_bytes < state.watermark_bytes ||
              bytes > cap - state.charged_bytes - state.watermark_bytes) {
            throw std::runtime_error(
                "capacity_exhausted: live GPU headroom would be crossed");
          }
        }
        if (state.charged_bytes > usable ||
            bytes > usable - state.charged_bytes ||
            state.instance_charged_bytes > state.instance_limit_bytes ||
            bytes > state.instance_limit_bytes - state.instance_charged_bytes)
          throw std::runtime_error(
              "capacity_exhausted: shared KV budget would be exceeded"
              " (requested=" +
              std::to_string(bytes) +
              ", budget=" + std::to_string(state.budget_bytes) +
              ", charged=" + std::to_string(state.charged_bytes) +
              ", watermark=" + std::to_string(state.watermark_bytes) + ")");
        publish(shared_->pools[slot].charged,
                add(shared_->pools[slot].charged, bytes));
#ifdef KVCACHED_BUDGET_TESTING
        if (grant_test_hook_)
          grant_test_hook_();
#endif
        result->unused_ = bytes;
        result->active_ = true;
        return result;
      }
    }
    attempted_sample = true;
    // A concurrent sampler may win. Admission still proceeds against the last
    // published budget instead of waiting for that sampler.
    recalibrate(sampler);
  }
}

std::string GpuBudget::set_instance_limit(size_t slot, uint64_t bytes,
                                          uint64_t revision) {
  Locked lock(*this);
  (void)snapshot_locked(slot);
  auto &entry = shared_->instances[shared_->pools[slot].instance];
  // The legacy grant-only entry point remains usable until engine registration
  // supplies geometry. Once unified control is active it cannot bypass target
  // publication or acknowledgement invalidation.
  bool configured = entry.participants != 0;
  for (const auto &pool : shared_->pools)
    configured |= pool.owner &&
                  pool.instance == shared_->pools[slot].instance &&
                  pool.page_bundle;
  if (configured)
    return publish_control_locked(shared_->pools[slot].instance,
                                  ControlUpdate{bytes, {}, {}, {}}, revision)
        .status;
  if (entry.has_revision && revision < entry.revision)
    return "stale";
  if (entry.has_revision && revision == entry.revision)
    return entry.limit == bytes ? "applied" : "conflict";
  publish(entry.limit, bytes);
  entry.revision = revision;
  entry.has_revision = 1;
  entry.limit_revision = revision;
  entry.has_limit_revision = 1;
  return "applied";
}

void GpuBudget::configure_control_pool(size_t slot, uint64_t capacity,
                                       uint64_t page_bundle, bool can_shrink,
                                       uint64_t expected_participants,
                                       uint64_t minimum_pages) {
  if (!page_bundle || capacity % page_bundle ||
      minimum_pages > capacity / page_bundle)
    throw std::invalid_argument(
        "KV control capacity must contain whole page bundles");
  Locked lock(*this);
  (void)snapshot_locked(slot);
  auto &pool = shared_->pools[slot];
  if (pool.ready || shared_->instances[pool.instance].participants)
    throw std::runtime_error("KV control geometry is already frozen");
  auto &instance = shared_->instances[pool.instance];
  if (instance.expected_participants &&
      instance.expected_participants != expected_participants)
    throw std::runtime_error("inconsistent KV control participant topology");
  instance.expected_participants = expected_participants;
  pool.capacity = capacity;
  pool.page_bundle = page_bundle;
  pool.minimum = minimum_pages * page_bundle;
  pool.can_shrink = can_shrink;
}

void GpuBudget::ready_control_pool(size_t slot) {
  Locked lock(*this);
  (void)snapshot_locked(slot);
  auto &pool = shared_->pools[slot];
  if (!pool.page_bundle)
    throw std::runtime_error("KV control pool has no geometry");
  pool.ready = 1;
}

InstanceControl GpuBudget::control_state_locked(size_t instance, size_t slot,
                                                const Shared *snapshot) const {
  const auto *data = snapshot ? snapshot : shared_;
  const auto &entry = data->instances[instance];
  InstanceControl state;
  state.published = entry.has_limit_revision;
  state.generation = entry.generation;
  state.revision = entry.revision;
  state.retention_tokens = entry.retention_tokens;
  state.retention_revision = entry.retention_revision;
  state.limit_revision = entry.limit_revision;
  state.requested_bytes = entry.limit;
  state.participants = entry.participants;
  state.expected_participants = entry.expected_participants;
  state.min_bytes = entry.min;
  state.priority = entry.priority;
  state.headroom_bytes = entry.headroom;
  state.allow_running_reclaim = entry.allow_running_reclaim != 0;
  state.watermark_bytes = watermark_locked(instance, data);
  const auto plan = reclaim_locked(instance, data);
  state.reclaim_bytes = plan.total();
  state.reclaim_limit_bytes = plan.limit_bytes;
  state.reclaim_empty_bytes = plan.empty_bytes;
  state.reclaim_cache_bytes = plan.cache_bytes;
  state.reclaim_running_bytes = plan.running_bytes;
  state.empty_bytes = entry.empty;
  state.cache_bytes = entry.cache;
  state.releasing_bytes = entry.releasing;
  uint64_t total = 0;
  for (const auto &pool : data->pools)
    total = add(total, pool.charged);
  const uint64_t budget = data->budget;
  const auto usable =
      budget > state.watermark_bytes ? budget - state.watermark_bytes : 0;
  state.status = state.published ? "pending" : "unpublished";
  bool has_shrinkable = false, cannot_shrink = false;
  bool fixed_below_capacity = false, fixed_below_charged = false;
  uint64_t live = 0;
  for (size_t i = 0; i < kPools; ++i) {
    const auto &pool = data->pools[i];
    if (!pool.owner || pool.instance != instance)
      continue;
    state.charged_bytes = add(state.charged_bytes, pool.charged);
    state.effective_bytes = add(state.effective_bytes,
                                state.published ? pool.target : pool.capacity);
    // Check liveness only: a control query never refunds or repairs a worker.
    struct flock owner_lock{};
    owner_lock.l_type = F_WRLCK;
    owner_lock.l_whence = SEEK_SET;
    owner_lock.l_start = kPoolLeaseStart + i;
    owner_lock.l_len = 1;
    if (pool.owner != owner_) {
      if (fcntl(fd_, F_OFD_GETLK, &owner_lock) < 0)
        throw system_error("inspect KV control participant");
      if (owner_lock.l_type == F_UNLCK)
        continue;
    }
    ++live;
    if (i == slot) {
      state.pool_slot = i;
      state.pool_owner = pool.owner;
      state.pool_target_bytes = pool.target;
      state.pool_capacity_bytes = pool.capacity;
      state.page_bundle_bytes = pool.page_bundle;
      state.minimum_bytes = pool.minimum;
      state.can_shrink = pool.can_shrink;
      state.ready = pool.ready;
    }
    if (pool.failed && pool.failed_revision == entry.limit_revision) {
      ++state.failed;
      state.failure_reason = "quarantined_pages_prevent_resize";
    }
    has_shrinkable |= pool.can_shrink;
    cannot_shrink |= !pool.can_shrink;
    fixed_below_capacity |= !pool.can_shrink && pool.target < pool.capacity;
    fixed_below_charged |= !pool.can_shrink && pool.target < pool.charged;
    if (pool.acknowledged &&
        pool.acknowledged_revision == entry.limit_revision &&
        pool.charged <= pool.target)
      ++state.completed;
  }
  if (state.published) {
    const bool unsupported =
        has_shrinkable ? fixed_below_charged : fixed_below_capacity;
    if (live != entry.participants)
      state.status = "unavailable";
    else if (state.failed)
      state.status = "failed";
    else if (unsupported ||
             (cannot_shrink && state.effective_bytes > entry.limit))
      state.status = "unsupported";
    else if (state.completed == entry.participants &&
             state.charged_bytes <= entry.limit)
      state.status = "converged";
  }
  const auto demand = allowed_demand(instance, state.charged_bytes, data);
  state.shortfall_bytes = demand > entry.headroom ? demand - entry.headroom : 0;
  state.available_bytes = std::min<uint64_t>(
      usable > total ? usable - total : 0,
      entry.limit > state.charged_bytes ? entry.limit - state.charged_bytes
                                        : 0);
  state.registered_participants = live;
  state.convergence = state.status;
  return state;
}

InstanceControl
GpuBudget::publish_control_locked(size_t instance, const ControlUpdate &update,
                                  std::optional<uint64_t> revision) {
  if (update.retention_tokens &&
      (*update.retention_tokens < -1 || revision == 0))
    throw std::invalid_argument("retention tokens must be -1 or non-negative, "
                                "with a positive revision");
  auto &entry = shared_->instances[instance];
  auto rejected = [&](const char *status) {
    auto state = control_state_locked(instance);
    state.status = status;
    return state;
  };
  const uint64_t bytes = update.limit_bytes.value_or(entry.limit);
  if (revision && entry.has_revision) {
    if (*revision < entry.revision)
      return rejected("stale");
    if (*revision == entry.revision) {
      // A retry of this revision must carry the values it published.
      if ((update.limit_bytes &&
           (!entry.has_limit_revision || entry.limit_revision != *revision)) ||
          entry.limit != bytes ||
          (update.min_bytes && *update.min_bytes != entry.min) ||
          (update.priority && *update.priority != entry.priority) ||
          (update.headroom_bytes && *update.headroom_bytes != entry.headroom) ||
          (update.allow_running_reclaim.has_value() &&
           *update.allow_running_reclaim !=
               (entry.allow_running_reclaim != 0)) ||
          (update.retention_tokens &&
           (entry.retention_revision != *revision ||
            *update.retention_tokens != entry.retention_tokens)))
        return rejected("conflict");
      if (entry.participants)
        return rejected("idempotent");
    }
  }
  if (!revision && entry.has_revision && entry.revision == UINT64_MAX)
    return rejected("revision_exhausted");
  uint64_t capacity = 0, participants = 0;
  for (const auto &pool : shared_->pools) {
    if (!pool.owner || pool.instance != instance)
      continue;
    if (!pool.ready || !pool.page_bundle)
      return rejected("not_ready");
    capacity = add(capacity, pool.capacity);
    ++participants;
  }
  if (!participants || !capacity ||
      (entry.participants && participants != entry.participants))
    return rejected("unavailable");
  // Only max gives the engines something to execute. Policy writes preserve
  // the executing revision, including reports arriving after this write.
  const bool retarget = update.limit_bytes || !entry.participants;
  // Proportional startup-capacity shares, independently rounded DOWN to each
  // pool's physical page bundle. The remainder stays unassigned. No pool can
  // independently consume the whole instance cap. Null-page floors constrain
  // physical targets only; the exact instance cap still gates native grants.
  const auto bounded = std::min(bytes, capacity);
  if (retarget) {
    bool has_shrinkable = false, has_fixed = false;
    uint64_t shrinkable_capacity = 0, shrinkable_min_sum = 0;
    uint64_t fixed_floor_sum = 0, fixed_sum = 0;
    uint64_t desired[kPools]{};
    uint64_t fixed_floor[kPools]{};
    for (size_t i = 0; i < kPools; ++i) {
      const auto &pool = shared_->pools[i];
      if (!pool.owner || pool.instance != instance)
        continue;
      const auto share = static_cast<uint64_t>(
          static_cast<unsigned __int128>(bounded) * pool.capacity / capacity);
      desired[i] = std::max(uint64_t(pool.minimum),
                            share / pool.page_bundle * pool.page_bundle);
      if (pool.can_shrink) {
        has_shrinkable = true;
        shrinkable_capacity = add(shrinkable_capacity, pool.capacity);
        shrinkable_min_sum = add(shrinkable_min_sum, pool.minimum);
      } else {
        has_fixed = true;
        const uint64_t charged_bundles =
            pool.charged ? (pool.charged - 1) / pool.page_bundle + 1 : 0;
        const uint64_t cap_bundles = pool.capacity / pool.page_bundle;
        fixed_floor[i] =
            std::max(uint64_t(pool.minimum),
                     std::min(charged_bundles, cap_bundles) * pool.page_bundle);
        fixed_floor_sum = add(fixed_floor_sum, fixed_floor[i]);
        fixed_sum = add(fixed_sum, std::max(desired[i], fixed_floor[i]));
      }
    }
    // Keep non-shrinkable pools at or above their current charge when the
    // remaining limit still fits the shrinkable pools and their minimums.
    if (has_shrinkable && has_fixed && fixed_floor_sum <= bounded &&
        shrinkable_min_sum <= bounded - fixed_floor_sum) {
      const bool clamp_fixed = fixed_sum > bounded - shrinkable_min_sum;
      uint64_t used_fixed = 0;
      for (size_t i = 0; i < kPools; ++i) {
        const auto &pool = shared_->pools[i];
        if (!pool.owner || pool.instance != instance || pool.can_shrink)
          continue;
        desired[i] = clamp_fixed ? fixed_floor[i]
                                 : std::max(desired[i], fixed_floor[i]);
        used_fixed = add(used_fixed, desired[i]);
      }
      const uint64_t remaining = bounded - used_fixed;
      for (size_t i = 0; i < kPools; ++i) {
        const auto &pool = shared_->pools[i];
        if (!pool.owner || pool.instance != instance || !pool.can_shrink)
          continue;
        const auto share =
            shrinkable_capacity
                ? static_cast<uint64_t>(
                      static_cast<unsigned __int128>(remaining) *
                      pool.capacity / shrinkable_capacity)
                : 0;
        desired[i] = std::min(
            uint64_t(pool.capacity),
            std::max(uint64_t(pool.minimum),
                     share / pool.page_bundle * pool.page_bundle));
      }
    }
    for (size_t i = 0; i < kPools; ++i) {
      auto &pool = shared_->pools[i];
      if (!pool.owner || pool.instance != instance)
        continue;
      pool.target = desired[i];
      pool.acknowledged = 0;
      pool.failed = 0;
    }
  }
  publish(entry.limit, bytes);
  if (update.min_bytes)
    publish(entry.min, *update.min_bytes);
  if (update.priority)
    entry.priority = *update.priority;
  if (update.headroom_bytes)
    publish(entry.headroom, *update.headroom_bytes);
  if (update.allow_running_reclaim.has_value())
    publish(entry.allow_running_reclaim, *update.allow_running_reclaim);
  entry.revision =
      revision.value_or(entry.has_revision ? entry.revision + 1 : 1);
  entry.has_revision = 1;
  entry.participants = participants;
  if (update.retention_tokens) {
    entry.retention_tokens = *update.retention_tokens;
    entry.retention_revision = entry.revision;
  }
  if (update.limit_bytes) {
    entry.limit_revision = entry.revision;
    entry.has_limit_revision = 1;
  }
  auto state = control_state_locked(instance);
  state.status = "accepted";
  return state;
}

InstanceControl GpuBudget::publish_control(const std::string &instance,
                                           uint64_t bytes, uint64_t generation,
                                           std::optional<uint64_t> revision) {
  return publish_control(instance, ControlUpdate{bytes, {}, {}, {}}, generation,
                         revision);
}

InstanceControl GpuBudget::publish_control(const std::string &instance,
                                           const ControlUpdate &update,
                                           uint64_t generation,
                                           std::optional<uint64_t> revision) {
  retire_dead_pools();
  Locked lock(*this);
  for (size_t i = 0; i < kInstances; ++i) {
    if (shared_->instances[i].valid &&
        instance == shared_->instances[i].name_string()) {
      if (shared_->instances[i].generation != generation) {
        auto state = control_state_locked(i);
        state.status = "instance_changed";
        return state;
      }
      return publish_control_locked(i, update, revision);
    }
  }
  InstanceControl state;
  state.status = "unavailable";
  return state;
}

InstanceControl GpuBudget::query_control(const std::string &instance,
                                         size_t slot) {
  Locked lock(*this);
  for (size_t i = 0; i < kInstances; ++i) {
    if (shared_->instances[i].valid &&
        instance == shared_->instances[i].name_string())
      return control_state_locked(i, slot);
  }
  InstanceControl state;
  state.status = "unavailable";
  return state;
}

// Use the same publication boundary for per-instance and whole-device reads.
// A writer can recycle a pool or change a limit while its words are copied.
template <class Data, class Hook, class Read>
static bool read_published(const Data &shared, Hook on_read, Read read) {
  constexpr uint64_t retry_ns = 1000000;
  uint64_t deadline = 0;
  while (true) {
    const uint64_t before = shared.sequence;
    on_read();
    if (!(before & 1)) {
      auto snapshot = std::make_unique<Data>(shared);
      if (shared.sequence == before) {
        read(*snapshot);
        if (shared.sequence == before)
          return true;
      }
    }
    // A dead writer can stay odd; a descheduled first attempt still gets the
    // full retry budget.
    const auto now = monotonic_ns();
    if (!deadline)
      deadline = now + retry_ns;
    else if (now >= deadline)
      return false;
    std::this_thread::yield();
  }
}

InstanceControl GpuBudget::observe_control(const std::string &instance) {
  check_owner();
  InstanceControl unavailable;
  unavailable.status = unavailable.convergence = "unavailable";
  auto result = unavailable;
  const bool stable = read_published(
      *shared_, [this] { accounting_test_hook(81); },
      [&](const Shared &snapshot) {
        result = unavailable;
        for (size_t i = 0; i < kInstances; ++i) {
          if (snapshot.instances[i].valid &&
              instance == snapshot.instances[i].name_string()) {
            result = control_state_locked(i, SIZE_MAX, &snapshot);
            break;
          }
        }
      });
  struct stat held{}, current{};
  if (!stable || fstat(fd_, &held) < 0 || lstat(path_.c_str(), &current) < 0 ||
      held.st_dev != current.st_dev || held.st_ino != current.st_ino ||
      !S_ISREG(current.st_mode))
    return unavailable;
  return result;
}

BudgetObservation observe_gpu_budget(const std::string &path) {
  using Shared = GpuBudget::Shared;
  struct Mapping {
    int fd = -1;
    bool leased = false;
    const Shared *data = nullptr;
    ~Mapping() {
      if (data)
        munmap(const_cast<Shared *>(data), sizeof(Shared));
      // A fork-only child may retain the open file description after close.
      if (leased)
        lease(fd, F_UNLCK, false, 2);
      if (fd >= 0)
        close(fd);
    }
  } mapping;
  mapping.fd =
      open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
  if (mapping.fd < 0)
    throw system_error("open KV budget observation");
  struct stat opened{};
  if (fstat(mapping.fd, &opened) < 0 || !S_ISREG(opened.st_mode))
    throw std::runtime_error("expected a regular KV budget file");
  // Pin the layout against reset/truncation, but never acquire an epoch
  // lease ourselves. Concurrent observers must not keep a dead epoch alive.
  if (lease(mapping.fd, F_RDLCK, false, 2) < 0)
    throw system_error("KV budget observation initializing");
  mapping.leased = true;
#ifdef KVCACHED_BUDGET_TESTING
  if (GpuBudget::observation_test_hook)
    GpuBudget::observation_test_hook(mapping.fd);
#endif
  auto validate = [&] {
    if (!has_live_epoch(mapping.fd))
      throw std::runtime_error("KV budget observation has no live epoch");
    struct stat held{}, current{};
    if (fstat(mapping.fd, &held) < 0 || lstat(path.c_str(), &current) < 0 ||
        !S_ISREG(held.st_mode) || !S_ISREG(current.st_mode) ||
        held.st_dev != current.st_dev || held.st_ino != current.st_ino ||
        held.st_size != static_cast<off_t>(sizeof(Shared)))
      throw std::runtime_error(
          "unavailable or incompatible KV budget observation");
  };
  validate();
  void *address =
      mmap(nullptr, sizeof(Shared), PROT_READ, MAP_SHARED, mapping.fd, 0);
  if (address == MAP_FAILED)
    throw system_error("map KV budget observation");
  mapping.data = static_cast<const Shared *>(address);
  const auto &shared = *mapping.data;
  if (shared.magic != kMagic)
    throw std::runtime_error("incompatible KV budget observation protocol");

  BudgetObservation result;
  const bool stable = read_published(
      shared, [] {},
      [&](const Shared &snapshot) {
        result.pools.clear();
        result.budget_bytes = snapshot.budget;
        result.last_sample_ns = snapshot.last_sample_ns;
        for (const auto &pool : snapshot.pools) {
          if (!pool.owner)
            continue;
          const size_t slot = pool.instance;
          if (slot >= kInstances || !snapshot.instances[slot].valid)
            throw std::runtime_error("invalid KV budget instance reference");
          const auto &instance = snapshot.instances[slot];
          result.pools.push_back({instance.generation, instance.name_string(),
                                  pool.group, pool.charged, pool.resident,
                                  instance.limit, instance.revision,
                                  instance.has_revision != 0});
        }
      });
  validate();
  if (!stable) {
    result = {};
    result.incomplete = true;
  }
  return result;
}

InstanceControl GpuBudget::control_state(size_t slot) {
  Locked lock(*this);
  (void)snapshot_locked(slot);
  return control_state_locked(shared_->pools[slot].instance, slot);
}

bool GpuBudget::set_control_can_shrink(size_t slot, bool can_shrink) {
  Locked lock(*this);
  (void)snapshot_locked(slot);
  auto &pool = shared_->pools[slot];
  if (!pool.ready)
    return false;
  pool.can_shrink = can_shrink;
  return true;
}

bool GpuBudget::acknowledge_control(size_t slot, uint64_t revision) {
  Locked lock(*this);
  (void)snapshot_locked(slot);
  auto &pool = shared_->pools[slot];
  const auto &entry = shared_->instances[pool.instance];
  if (!entry.has_limit_revision || revision != entry.limit_revision)
    return false;
  pool.acknowledged_revision = revision;
  pool.acknowledged = 1;
  return true;
}

bool GpuBudget::fail_control(const std::string &instance, size_t slot,
                             uint64_t owner, uint64_t generation,
                             uint64_t revision) {
  Locked lock(*this);
  if (slot >= kPools || !owner)
    return false;
  auto &pool = shared_->pools[slot];
  if (pool.owner != owner)
    return false;
  const auto &entry = shared_->instances[pool.instance];
  if (!entry.valid || instance != entry.name_string() ||
      entry.generation != generation || !entry.has_limit_revision ||
      entry.limit_revision != revision)
    return false;
  pool.failed_revision = revision;
  pool.failed = 1;
  pool.acknowledged = 0;
  return true;
}

GpuBudget::PhysicalSample GpuBudget::begin_sample_locked() const {
  PhysicalSample result;
  result.retired = shared_->retired_bytes;
  for (size_t i = 0; i < kPools; ++i) {
    const auto &p = shared_->pools[i];
    if (p.charged)
      result.before.push_back(
          {i, p.owner, p.resident, p.withdrawals, pool_alive(i, shared_)});
  }
  return result;
}

uint64_t GpuBudget::sampled_budget_locked(const PhysicalSample &sample,
                                          int64_t room,
                                          StartupSample *startup) const {
  const auto &before = sample.before;
  // Only credit physical handles known resident throughout the driver sample.
  // A replacement in the same pool cannot restore a withdrawn certificate.
  uint64_t credit = 0, dead = 0;
  auto old = before.begin();
  for (size_t i = 0; i < kPools; ++i) {
    const auto &p = shared_->pools[i];
    while (old != before.end() && old->slot < i)
      ++old;
    if (!p.charged)
      continue;
    const bool same =
        old != before.end() && old->slot == i && p.owner == old->owner;
    if (!pool_alive(i, shared_)) {
      // A dying owner may have allocated after the driver read. Only a
      // subsequent sample can neutralize its retained charge.
      if (same && !old->alive)
        dead = add(dead, p.charged);

    } else {
      uint64_t continuous = 0;
      if (same && old->alive) {
        const auto removed = p.withdrawals - old->withdrawals;
        if (old->bytes > removed)
          continuous = old->bytes - removed;
      }
      credit = add(credit, continuous);
      if (startup) {
        startup->unreflected =
            add(startup->unreflected, p.charged - continuous);
        startup->materialized |= p.resident > continuous;
      }
    }
  }
  // A retired charge can disappear (and its slot can be reused) after the
  // driver read. Preserve its full debit for this reading's entire lifetime.
  const auto retired = shared_->retired_bytes - sample.retired;
  const auto capacity = add(sampled_capacity(credit, room), dead);
  return capacity > retired ? capacity - retired : 0;
}

bool GpuBudget::recalibrate(const Sampler &sampler, bool wait) {
  PhysicalSample sample;
  return calibrate(sampler, wait, sample);
}

void GpuBudget::allocate_zero_page(size_t slot, uint64_t bytes,
                                   const Sampler &sampler,
                                   const std::function<void()> &allocate) {
  CalibrationLease calibration(path_);
  auto reserve = [&] {
    Locked lock(*this);
    struct stat held{}, selected{};
    if (fstat(fd_, &held) < 0 || fstat(calibration.fd, &selected) < 0 ||
        held.st_dev != selected.st_dev || held.st_ino != selected.st_ino)
      throw std::runtime_error("KV budget calibration segment was replaced");
    const auto state = snapshot_locked(slot);
    const auto previous = state.budget_bytes;
    if (state.charged_bytes > previous ||
        bytes > previous - state.charged_bytes ||
        state.watermark_bytes > previous - state.charged_bytes - bytes)
      return false;
    publish(shared_->budget, previous - bytes);
    return true;
  };
  for (unsigned attempt = 0;; ++attempt) {
    if (lease(calibration.fd, F_WRLCK, true, 1) < 0)
      throw system_error("lock zero-page calibration lease");
    if (reserve())
      break;
    BudgetSnapshot refreshed;
    PhysicalSample sample;
    if (recalibrate_with_lease(calibration.fd, sampler, sample, slot,
                               &refreshed)) {
      if (reserve())
        break;
      throw std::runtime_error(
          "capacity_exhausted: no headroom for KV zero page");
    }
    // Both samples raced with new physical handles. Let other samplers
    // progress during backoff, then check their published budget first.
    if (attempt == 7)
      throw std::runtime_error(
          "Timed out waiting for a stable GPU budget for KV zero page");
    if (lease(calibration.fd, F_UNLCK, false, 1) < 0)
      throw system_error("unlock zero-page calibration lease");
    std::this_thread::sleep_for(std::chrono::milliseconds(1u << attempt));
  }
  try {
    allocate();
  } catch (...) {
    Locked lock(*this);
    publish(shared_->budget, add(shared_->budget, bytes));
    throw;
  }
}

bool GpuBudget::recalibrate(const Sampler &sampler, size_t slot,
                            BudgetSnapshot *startup) {
  PhysicalSample sample;
  return calibrate(sampler, false, sample, slot, startup);
}

bool GpuBudget::calibrate(const Sampler &sampler, bool wait,
                          PhysicalSample &sample, size_t slot,
                          BudgetSnapshot *startup) {
  CalibrationLease calibration(path_);
  const auto started = monotonic_ns();
  if (lease(calibration.fd, F_WRLCK, false, 1) < 0) {
    if (errno != EAGAIN && errno != EACCES)
      throw system_error("lock calibration lease");
    if (!wait)
      return false;
    accounting_test_hook(70);
    if (lease(calibration.fd, F_WRLCK, true, 1) < 0)
      throw system_error("wait for calibration lease");
  }
  return recalibrate_with_lease(calibration.fd, sampler, sample, slot, startup,
                                wait ? started : 0);
}

bool GpuBudget::recalibrate_with_lease(int calibration_fd,
                                       const Sampler &sampler,
                                       PhysicalSample &sample, size_t slot,
                                       BudgetSnapshot *startup,
                                       uint64_t started) {
  for (unsigned attempt = 0;; ++attempt) {
    {
      Locked lock(*this);
      struct stat held{}, selected{};
      if (fstat(fd_, &held) < 0 || fstat(calibration_fd, &selected) < 0 ||
          held.st_dev != selected.st_dev || held.st_ino != selected.st_ino)
        throw std::runtime_error("KV budget calibration segment was replaced");
      if (started && shared_->last_sample_started_ns > started)
        return true;
      sample = begin_sample_locked();
    }
    accounting_test_hook(71);
    const auto sample_started = monotonic_ns();
    sample.room = sampler();
    accounting_test_hook(72);
    Locked lock(*this);
    StartupSample status;
    const auto capacity = sampled_budget_locked(sample, sample.room.effective,
                                                startup ? &status : nullptr);
    // Startup sizes its pool from this snapshot. If new handles may already
    // be included in the driver read, retry once before publishing anything.
    if (status.materialized) {
      if (!attempt)
        continue;
      return false;
    }
    publish(shared_->budget, capacity);
    shared_->last_sample_ns = monotonic_ns();
    shared_->last_sample_started_ns = sample_started;
    if (startup) {
      *startup = snapshot_locked(slot);
      startup->unreflected_bytes = status.unreflected;
    }
    return true;
  }
}

void GpuBudget::change_resident(size_t slot, uint64_t bytes, bool resident,
                                bool restoring) {
  // A new allocation must belong to the current named epoch. Cleanup and
  // restoration of earlier certificates operate on the originally held inode.
  Locked lock(*this, resident && !restoring ? Locked::Inode::named
                                            : Locked::Inode::held);
  auto &p = shared_->pools[slot];
  if (p.owner != owner_ || p.resident > p.charged ||
      (resident ? bytes > p.charged - p.resident : bytes > p.resident))
    throw std::runtime_error(
        "state_inconsistency: invalid KV residency transition");
  if (resident)
    publish(p.resident, p.resident + bytes);
  else {
    publish(p.withdrawals, add(p.withdrawals, bytes));
    publish(p.resident, p.resident - bytes);
  }
}

void GpuBudget::begin_mutation() {
  check_owner();
  std::lock_guard<std::mutex> mutation_lock(mutation_mutex_);
  auto &local = mutations_[std::this_thread::get_id()];
  if (local.depth == 0)
    flush_refunds(local); // retry a previous scope's failed completion
  ++local.depth;
}

void GpuBudget::return_locked(size_t slot, uint64_t bytes) {
  if (slot >= kPools || shared_->pools[slot].owner != owner_ ||
      bytes > shared_->pools[slot].charged)
    throw std::runtime_error("state_inconsistency: invalid KV budget refund");
  publish(shared_->pools[slot].charged, shared_->pools[slot].charged - bytes);
}

void GpuBudget::flush_refunds(LocalMutation &local) {
  if (!local.bytes)
    return;
  Locked lock(*this, Locked::Inode::held);
  accounting_test_hook(50);
  // Validate everything before publishing. A failed lock or validation keeps
  // the queued receipts owned here and retryable, with no partial refund.
  for (const auto &[slot, bytes] : local.refunds) {
    if (slot >= kPools || shared_->pools[slot].owner != owner_ ||
        bytes > shared_->pools[slot].charged)
      throw std::runtime_error("state_inconsistency: invalid KV budget refund");
  }
  for (const auto &[slot, bytes] : local.refunds)
    return_locked(slot, bytes);
  local.refunds.clear();
  local.bytes = 0;
}

void GpuBudget::refund(size_t slot, uint64_t bytes) {
  if (!bytes)
    return;
  check_owner();
  {
    std::lock_guard<std::mutex> mutation_lock(mutation_mutex_);
    const auto found = mutations_.find(std::this_thread::get_id());
    if (found != mutations_.end()) {
      auto &local = found->second;
      if (!local.depth || bytes >= kBudgetRefundBatchBytes - local.bytes)
        flush_refunds(local);
      if (local.depth && bytes < kBudgetRefundBatchBytes) {
        auto &total = local.refunds[slot];
        total = add(total, bytes);
        local.bytes += bytes;
        return;
      }
      // Larger handles refund immediately. If flushing previous receipts
      // failed, the incoming receipt was not enqueued and still owns its bytes.
      if (!local.depth)
        mutations_.erase(found);
    }
  }
  Locked lock(*this, Locked::Inode::held);
  return_locked(slot, bytes);
}

void GpuBudget::end_mutation() {
  check_owner();
  std::lock_guard<std::mutex> mutation_lock(mutation_mutex_);
  auto found = mutations_.find(std::this_thread::get_id());
  if (found == mutations_.end() || !found->second.depth)
    throw std::runtime_error("unbalanced KV budget mutation");
  if (--found->second.depth != 0)
    return;
  // Close the scope even when flushing fails. Keep its pending bytes for the
  // next scope/refund rather than leaving a permanently nested outer scope.
  flush_refunds(found->second);
  mutations_.erase(found);
}

BudgetReceipt::BudgetReceipt(std::shared_ptr<GpuBudget> budget, size_t slot,
                             uint64_t bytes)
    : budget_(std::move(budget)), slot_(slot), bytes_(bytes) {}
void BudgetReceipt::set_resident(const std::vector<BudgetReceipt *> &receipts,
                                 bool resident) {
  update_residency(receipts, resident, false);
}

void BudgetReceipt::update_residency(
    const std::vector<BudgetReceipt *> &receipts, bool resident,
    bool restoring) {
  BudgetReceipt *first = nullptr;
  uint64_t bytes = 0;
  for (auto *r : receipts) {
    if (!r || r->resident_ == resident)
      continue;
    if (first && (r->slot_ != first->slot_ || r->budget_ != first->budget_))
      throw std::logic_error("mixed KV budget receipt batch");
    first = r;
    bytes = add(bytes, r->bytes_);
  }
  if (!first)
    return;
  first->budget_->change_resident(first->slot_, bytes, resident, restoring);
  for (auto *r : receipts)
    if (r)
      r->resident_ = resident;
}

void BudgetReceipt::release() {
  if (resident_)
    set_resident({this}, false);
  if (bytes_) {
    budget_->refund(slot_, bytes_);
    bytes_ = 0;
  }
}
BudgetGrant::BudgetGrant(std::shared_ptr<GpuBudget> budget, size_t slot,
                         uint64_t bytes)
    : budget_(std::move(budget)), slot_(slot), unused_(bytes),
      active_(bytes != 0) {}
BudgetGrant::~BudgetGrant() {
  try {
    finish();
  } catch (const std::exception &error) {
    std::cerr << "KV grant cleanup remains charged: " << error.what() << '\n';
  }
}
std::unique_ptr<BudgetReceipt> BudgetGrant::take(uint64_t bytes) {
  if (!active_ || bytes > unused_)
    throw std::runtime_error("invalid KV grant consumption");
  auto result = std::make_unique<BudgetReceipt>(budget_, slot_, bytes);
  unused_ -= bytes;
  return result;
}
void BudgetGrant::finish() {
  if (!active_)
    return;
  if (unused_)
    budget_->refund(slot_, unused_);
  unused_ = 0;
  active_ = false;
}
BudgetMutation::BudgetMutation(std::shared_ptr<GpuBudget> budget)
    : budget_(std::move(budget)) {
  if (budget_)
    budget_->begin_mutation();
}
BudgetMutation::~BudgetMutation() {
  try {
    finish();
  } catch (const std::exception &error) {
    std::cerr << "KV mutation cleanup remains charged: " << error.what()
              << '\n';
  }
}
void BudgetMutation::finish() {
  if (!active_)
    return;
  active_ = false;
  if (budget_)
    budget_->end_mutation();
}
} // namespace kvcached
