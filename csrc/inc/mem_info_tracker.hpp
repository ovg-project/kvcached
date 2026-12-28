// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <signal.h>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#include "control_segment.hpp"
#include "gpu_utils.hpp"

namespace kvcached {

static constexpr const char *SHM_DIR = "/dev/shm";

// Memory info struct stored in shared memory, compatible with Python
// MemInfoStruct. Layout: [total_size(int64), used_size(int64),
// prealloc_size(int64)]
struct MemInfoStruct {
  int64_t total_size;
  int64_t used_size;
  int64_t prealloc_size;

  static constexpr int N_FIELDS = 3;
  static constexpr size_t SHM_SIZE = sizeof(int64_t) * N_FIELDS;

  MemInfoStruct() : total_size(0), used_size(0), prealloc_size(0) {}
  MemInfoStruct(int64_t total, int64_t used, int64_t prealloc)
      : total_size(total), used_size(used), prealloc_size(prealloc) {}
};

// RAII class for file-lock + mmap operations on /dev/shm files
class RwLockedShm {
public:
  enum LockType { RLOCK = LOCK_SH, WLOCK = LOCK_EX };

  RwLockedShm(const std::string &file_path, size_t size, LockType lock_type,
              bool retain_usage = false)
      : file_path_(get_ipc_path(file_path)), size_(size), lock_type_(lock_type),
        fd_(-1), mapped_(nullptr), retain_usage_(retain_usage) {}

  ~RwLockedShm() { close(); }

  // Open and lock the shared memory file, returns whether successful
  bool open() {
    // Usage is acquired before the short data flock. A concurrent delete can
    // unlink an fd opened before its exclusive lock; recheck the path before
    // sizing or writing. Only initialization pays for the lifetime protocol.
    for (int attempt = 0; attempt < 4; ++attempt) {
      int flags = O_RDWR | O_CLOEXEC;
      if (lock_type_ == WLOCK)
        flags |= O_CREAT;
      if (retain_usage_)
        flags |= O_NOFOLLOW;
      fd_ = ::open(file_path_.c_str(), flags, 0666);
      if (fd_ < 0)
        return false;
      if (retain_usage_ && !control_segment::retain(fd_)) {
        const int error = errno;
        ::close(fd_);
        fd_ = -1;
        errno = error;
        // Contention with a requested deletion is recoverable at startup;
        // never run as an unlocked participant after any other failure.
        if (error == EAGAIN || error == EACCES)
          continue;
        return false;
      }
      if (flock(fd_, lock_type_) < 0) {
        close();
        return false;
      }
      if (retain_usage_ &&
          !control_segment::is_current(fd_, file_path_.c_str())) {
        close();
        errno = ESTALE;
        continue;
      }
      struct stat st{};
      if (fstat(fd_, &st) < 0 ||
          (static_cast<size_t>(st.st_size) < size_ &&
           (lock_type_ != WLOCK || ftruncate(fd_, size_) < 0))) {
        close();
        return false;
      }
      break;
    }
    if (fd_ < 0)
      return false;

    // mmap
    int prot = (lock_type_ == WLOCK) ? (PROT_READ | PROT_WRITE) : PROT_READ;
    mapped_ = mmap(nullptr, size_, prot, MAP_SHARED, fd_, 0);
    if (mapped_ == MAP_FAILED) {
      mapped_ = nullptr;
      flock(fd_, LOCK_UN);
      ::close(fd_);
      fd_ = -1;
      return false;
    }

    return true;
  }

  void close() {
    if (mapped_ != nullptr) {
      munmap(mapped_, size_);
      mapped_ = nullptr;
    }
    if (fd_ >= 0) {
      flock(fd_, LOCK_UN);
      ::close(fd_);
      fd_ = -1;
    }
  }

  void *data() { return mapped_; }
  const void *data() const { return mapped_; }

  const std::string &path() const { return file_path_; }
  int duplicate_fd() const { return ::fcntl(fd_, F_DUPFD_CLOEXEC, 0); }

  // Read MemInfoStruct from mmap buffer
  MemInfoStruct read_mem_info() const {
    MemInfoStruct info;
    if (mapped_) {
      const int64_t *arr = static_cast<const int64_t *>(mapped_);
      info.total_size = arr[0];
      info.used_size = arr[1];
      info.prealloc_size = arr[2];
    }
    return info;
  }

  // Write MemInfoStruct to mmap buffer
  void write_mem_info(const MemInfoStruct &info) {
    if (mapped_) {
      int64_t *arr = static_cast<int64_t *>(mapped_);
      arr[0] = info.total_size;
      arr[1] = info.used_size;
      arr[2] = info.prealloc_size;
    }
  }

  static std::string get_ipc_path(const std::string &name) {
    if (name.empty())
      return "";
    if (name[0] == '/')
      return name;
    return std::string(SHM_DIR) + "/" + name;
  }

private:
  std::string file_path_;
  size_t size_;
  LockType lock_type_;
  int fd_;
  void *mapped_;
  bool retain_usage_;
};

// MemInfoTracker: tracks memory usage info via POSIX shared memory
class MemInfoTracker {
public:
  explicit MemInfoTracker(int64_t total_mem_size, int64_t group_id = 0,
                          const std::string &ipc_name = "")
      : ipc_name_(ipc_name), total_mem_size_(total_mem_size) {
    if (ipc_name_.empty()) {
      std::string base = obtain_default_ipc_name();
      // Non-zero group_id gets a "_g<id>" suffix so multiple pools
      // in one process don't share a segment.
      if (group_id != 0) {
        base += "_g" + std::to_string(group_id);
      }
      ipc_name_ = base;
    }
    usage_path_ = RwLockedShm::get_ipc_path(ipc_name_);
    init_kv_cache_limit(total_mem_size_);
    LOGGER(INFO,
           "MemInfoTracker initialized: ipc_name=%s, total_mem_size=%ld, "
           "group_id=%ld",
           ipc_name_.c_str(), total_mem_size_, group_id);
  }

  ~MemInfoTracker() { release_segment(); }

  MemInfoTracker(const MemInfoTracker &) = delete;
  MemInfoTracker &operator=(const MemInfoTracker &) = delete;

  // The allocator calls this under its page lock. Never sleep or wait for
  // another process here. A successful foreground write supersedes any retry.
  void update_memory_usage(int64_t used_size, int64_t prealloc_size) {
    if (getpid() != owner_pid_)
      return;
    std::lock_guard<std::mutex> guard(usage_mutex_);
    if (stopping_ || retained_fd_ < 0)
      return;
    usage_[0] = used_size;
    usage_[1] = prealloc_size;
    pending_ = !try_publish();
    if (!pending_)
      return;

    // Start one sleeper only on contention. All retries use the latest pair.
    if (!retry_) {
      try {
        retry_ = std::make_unique<Retry>();
        retry_->worker = std::thread(&MemInfoTracker::retry_usage, this);
      } catch (const std::exception &e) {
        retry_.reset();
        LOGGER(ERROR, "Cannot start MemInfo retry: %s", e.what());
        return;
      }
    }
    retry_->wake.notify_one();
  }

  // Check if resize is needed, returns new mem_size (per layer), or -1 if not
  // needed
  int64_t check_and_get_resize_target(int64_t current_mem_size,
                                      int64_t num_layers,
                                      int64_t num_kv_buffers = 2) {
    RwLockedShm shm(ipc_name_, MemInfoStruct::SHM_SIZE, RwLockedShm::RLOCK);
    if (!shm.open()) {
      return -1;
    }
    MemInfoStruct info = shm.read_mem_info();
    int64_t new_mem_size = info.total_size / num_layers / num_kv_buffers;
    if (new_mem_size != current_mem_size) {
      return new_mem_size;
    }
    return -1;
  }

  const std::string &get_ipc_name() const { return ipc_name_; }

  // Stop local users before releasing. Never unlock explicitly: dup/fork
  // share the open file description, so F_UNLCK would drop a child's lease.
  // The kernel releases usage only after its last reference is closed. Stale
  // files are intentionally left for an explicit, locked kvctl delete.
  bool release_segment() {
    if (getpid() != owner_pid_) {
      // The parent's worker and synchronization objects do not survive fork.
      // Only close this child's copy of the inherited usage descriptor.
      (void)retry_.release();
    } else {
      std::lock_guard<std::mutex> release(release_mutex_);
      {
        std::lock_guard<std::mutex> guard(usage_mutex_);
        stopping_ = true;
      }
      if (retry_) {
        retry_->wake.notify_one();
        retry_->worker.join();
        retry_.reset();
      }
    }
    const int fd = retained_fd_.exchange(-1);
    if (fd >= 0)
      ::close(fd);
    return true;
  }

private:
  struct Retry {
    std::condition_variable wake;
    std::thread worker;
  };

  // Open a short-lived file description for each data lock. The retained
  // lifetime descriptor can be inherited across fork and outlive this writer.
  // Never update a same-name replacement or overwrite the controller's limit.
  // Return false only for transient contention.
  bool try_publish() {
    const int fd = ::open(usage_path_.c_str(),
                          O_WRONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
      if (errno == EINTR)
        return false;
      LOGGER(ERROR, "Cannot open MemInfo %s: %s", ipc_name_.c_str(),
             std::strerror(errno));
      return true;
    }
    struct stat owner{}, target{};
    if (fstat(retained_fd_, &owner) < 0 || fstat(fd, &target) < 0 ||
        target.st_dev != owner.st_dev || target.st_ino != owner.st_ino) {
      ::close(fd);
      LOGGER(ERROR, "MemInfo segment changed: %s", ipc_name_.c_str());
      return true;
    }
    if (flock(fd, LOCK_EX | LOCK_NB) < 0) {
      const int error = errno;
      ::close(fd);
      if (error == EWOULDBLOCK || error == EINTR)
        return false;
      LOGGER(ERROR, "Cannot lock MemInfo %s: %s", ipc_name_.c_str(),
             std::strerror(error));
      return true;
    }
    ssize_t written;
    do {
      written = pwrite(fd, usage_, sizeof(usage_), sizeof(int64_t));
    } while (written < 0 && errno == EINTR);
    while (flock(fd, LOCK_UN) < 0 && errno == EINTR) {
    }
    ::close(fd);
    if (written != static_cast<ssize_t>(sizeof(usage_)))
      LOGGER(ERROR, "Cannot update MemInfo %s", ipc_name_.c_str());
    return true;
  }

  void retry_usage() {
    std::unique_lock<std::mutex> lock(usage_mutex_);
    for (;;) {
      retry_->wake.wait(lock, [this] { return stopping_ || pending_; });
      if (stopping_) {
        if (pending_)
          try_publish(); // One last nonblocking attempt before close.
        return;
      }
      if (try_publish()) {
        pending_ = false;
      } else {
        // Only the background writer backs off. Release interrupts the wait.
        retry_->wake.wait_for(lock, std::chrono::milliseconds(10),
                              [this] { return stopping_; });
      }
    }
  }

  const pid_t owner_pid_ = getpid();
  std::string usage_path_;
  std::mutex release_mutex_;
  std::mutex usage_mutex_;
  std::unique_ptr<Retry> retry_;
  int64_t usage_[2]{};
  bool pending_ = false;
  bool stopping_ = false;

  void init_kv_cache_limit(int64_t kv_cache_limit) {
    RwLockedShm shm(ipc_name_, MemInfoStruct::SHM_SIZE, RwLockedShm::WLOCK,
                    true);
    if (!shm.open()) {
      throw std::runtime_error("Cannot retain control segment " + ipc_name_ +
                               ": " + std::strerror(errno));
    }
    const int fd = shm.duplicate_fd();
    if (fd < 0)
      throw std::runtime_error("Cannot duplicate control segment " + ipc_name_);
    // Reset a stale same-name segment in place. Independently running engines
    // must use distinct names. A protocol upgrade requires all old participants
    // in this segment to stop first; an advisory lock cannot exclude old code.
    shm.write_mem_info(MemInfoStruct(kv_cache_limit, 0, 0));
    if (!control_segment::publish(fd)) {
      const int error = errno;
      ::close(fd);
      throw std::runtime_error("Cannot mark control segment " + ipc_name_ +
                               ": " + std::strerror(error));
    }
    retained_fd_ = fd;
  }

  // Get default IPC name (consistent with Python version logic)
  static std::string obtain_default_ipc_name() {
    // Prefer environment variable
    const char *env_name = std::getenv("KVCACHED_IPC_NAME");
    if (env_name && env_name[0] != '\0') {
      return std::string(env_name);
    }

    // Construct name using pgid
    pid_t pgid = getpgrp();
    char buf[256];
    snprintf(buf, sizeof(buf), "kvcached_engine_%d", static_cast<int>(pgid));
    return std::string(buf);
  }

  std::string ipc_name_;
  int64_t total_mem_size_;
  std::atomic<int> retained_fd_{-1};
};

} // namespace kvcached
