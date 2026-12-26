// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "constants.hpp"
#include "mem_info_tracker.hpp"
#include "page.hpp"
#include "page_id_queue.hpp"

namespace kvcached {

// Callback function types for multi-process support
using BroadcastMapCallback =
    std::function<void(int64_t, const std::vector<offset_t> &)>;
using BroadcastUnmapCallback =
    std::function<void(int64_t, const std::vector<offset_t> &)>;

struct PageState {
  int64_t total_pages;
  int64_t free_pages;
  int64_t inuse_pages;
  int64_t reserved_pages;
};

struct TransactionState {
  std::vector<page_id_t> quarantined_page_ids;
  std::string last_error;
  bool failed;
  int64_t retained_bytes_upper_bound;
};

// Independent InternalPage class
class InternalPage {
public:
  page_id_t page_id;
  int64_t page_size;
  int64_t start_block;
  int64_t end_block;
  int64_t num_kv_blocks;
  std::vector<int64_t> free_list;

  InternalPage(page_id_t id, int64_t size);
  // max_block_id is an exclusive ID bound; -1 keeps every backing block.
  void init(int64_t block_mem_size, int64_t max_block_id = -1);
  std::vector<int64_t> alloc(int64_t num_blocks = 1);
  bool alloc_exact(const std::vector<int64_t> &block_ids);
  void free(int64_t block_id);
  void free_batch(const std::vector<int64_t> &block_ids);
  bool empty() const;
  bool full() const;
  int64_t num_free_blocks() const;
  std::vector<int64_t> get_free_blocks() const;

  static std::pair<int64_t, int64_t>
  get_block_range(page_id_t page_id, int64_t page_size, int64_t block_mem_size);
  static int64_t get_num_blocks(int64_t page_size, int64_t block_mem_size);
};

class PageAllocator {
public:
  PageAllocator(int64_t num_layers, int64_t mem_size_per_layer,
                int64_t page_size, int64_t world_size = 1, int64_t pp_rank = 0,
                bool async_sched = false, bool contiguous_layout = true,
                bool enable_page_prealloc = true, int64_t num_kv_buffers = 2,
                int64_t group_id = 0, const std::string &ipc_name = "");

  ~PageAllocator();

  // Page allocation and deallocation
  std::shared_ptr<InternalPage> alloc_page();
  // Claim resident pages first and map the missing pages as one transaction.
  std::vector<std::shared_ptr<InternalPage>> alloc_pages(int64_t num_pages);
  // Nonblocking: nullptr if this particular page is not currently free.
  std::shared_ptr<InternalPage> try_alloc_page_at(page_id_t page_id);
  void free_page(page_id_t page_id);
  void free_pages(const std::vector<page_id_t> &page_ids);
  // Internal receipt: number of leading input pages placed in the reserve.
  // Captured under lock_; later preallocation cannot alter this result.
  int64_t free_pages_with_receipt(const std::vector<page_id_t> &page_ids);

  // Memory management
  bool resize(int64_t new_mem_size);
  // Unmap up to max_pages reserved pages (all of them when negative) and
  // return how many were unmapped.
  int64_t trim(int64_t max_pages = -1);
  int64_t trim_selected(const std::vector<page_id_t> &eligible);
  std::optional<std::tuple<uint64_t, std::vector<page_id_t>, size_t>>
  exact_recovery_quote(const std::vector<page_id_t> &pages) const;

  // Status queries
  int64_t get_num_free_pages() const;
  std::vector<page_id_t>
  allocatable_page_ids(int64_t limit = -1,
                       const std::vector<page_id_t> &neighbors = {}) const;
  std::pair<std::vector<page_id_t>, size_t>
  allocatable_page_snapshot(int64_t limit = -1,
                            const std::vector<page_id_t> &neighbors = {}) const;
  void trigger_preallocation();
  // Capacity of reserved pages, then the next new_page_limit free pages in
  // alloc_page() order, clipped to max_block_id when nonnegative. This is a
  // snapshot, not a physical-memory grant.
  int64_t get_allocatable_block_capacity(int64_t block_mem_size,
                                         int64_t new_page_limit,
                                         int64_t max_block_id = -1) const;
  // Approximate. Reads num_total_pages_ and num_free_pages_ as two separate
  // relaxed loads, so a concurrent resize() can land between them; expansion
  // bumps num_free_pages_ before num_total_pages_, which can make this return
  // a negative. Use get_page_state() when the value has to be consistent.
  int64_t get_num_inuse_pages() const;
  int64_t get_num_total_pages() const;
  int64_t get_num_reserved_pages() const;
  PageState get_page_state() const;
  TransactionState get_transaction_state() const;
  int64_t get_avail_physical_pages() const;
  int64_t get_avail_physical_bytes() const;

  // Poll the shared-memory MemInfoStruct to see if an external controller
  // (e.g. `kvctl limit`) has written a new total_size. Returns the new
  // per-layer mem_size if it differs from current_mem_size, otherwise -1.
  int64_t check_and_get_resize_target(int64_t current_mem_size) const;

  // Fast atomic read of the resize target (updated by background watcher
  // thread). Returns new per-layer mem_size if changed, otherwise -1.
  int64_t get_resize_target() const;

  // Utility functions
  page_id_t get_page_id(int64_t block_id, int64_t block_mem_size) const;

  // New method for efficient index grouping
  std::unordered_map<page_id_t, std::vector<int64_t>>
  group_indices_by_page(const std::vector<int64_t> &indices,
                        int64_t block_mem_size) const;

  // Page list management
  void reset_free_page_order();

  // Thread management
  void start_prealloc_thread();
  void stop_prealloc_thread();
  // Call only after stopping users of the shared segment.
  bool release_shared_segment() { return mem_info_tracker_->release_segment(); }

  // Callback function setters for multi-process support
  void set_broadcast_map_callback(BroadcastMapCallback callback);
  void set_broadcast_unmap_callback(BroadcastUnmapCallback callback);
  // Whether map/unmap must be broadcast to worker processes over IPC. Python
  // pushes the decision once at init. A pushed value instead of a pulled
  // callback keeps every allocator thread (the prealloc worker in particular)
  // out of Python: calling back into Python needs the GIL, and a thread that
  // blocks inside this class while some other thread holds the GIL forever is
  // exactly the deadlock of issue #371.
  void set_use_worker_ipc(bool use_worker_ipc);

private:
  // Preallocation thread worker
  void prealloc_worker();

  // Resize watcher thread worker
  void resize_watcher();

  // Internal methods
  std::shared_ptr<InternalPage> alloc_page_impl(page_id_t requested_id);
  void map_pages(const std::vector<page_id_t> &page_ids);
  void map_with_reserve_slots(std::unique_lock<std::mutex> &lock,
                              const std::vector<page_id_t> &ids, int64_t slots);
  void unmap_pages(const std::vector<page_id_t> &page_ids);
  int64_t get_num_inuse_pages_unlocked() const;
  int64_t trim_impl(int64_t max_pages, const std::vector<page_id_t> *eligible);
  PageState get_page_state_unlocked() const;
  void update_memory_usage_unlocked();
  void start_prealloc_thread_internal();
  void stop_prealloc_thread_internal();
  bool should_use_worker_ipc() const;
  void throw_if_failed() const;
  void quarantine_pages_unlocked(const std::vector<page_id_t> &page_ids,
                                 const std::string &reason);
  void fail_pool(const std::string &reason);

  // Configuration
  int64_t num_layers_;
  // Last controller quota, read and updated only by the resize watcher.
  int64_t last_observed_mem_size_;
  int64_t page_size_;
  int64_t world_size_;
  int64_t pp_rank_;
  int64_t num_kv_buffers_;
  int64_t group_id_;
  bool async_sched_;
  bool contiguous_layout_;
  bool enable_page_prealloc_;
  double gpu_utilization_;

  // Memory tracking
  std::atomic<int64_t> num_free_pages_;
  std::atomic<int64_t> num_total_pages_;
  // Startup page count. Page IDs at or above it lie outside the KV tensors.
  const int64_t max_num_pages_;

  // Page lists
  PageIdQueue free_page_list_;
  PageIdQueue reserved_page_list_;
  // Slots held for rollback or preallocation while map_pages drops lock_.
  int64_t pending_reserve_slots_ = 0;
  PageIdQueue reclaimed_page_list_;
  // Membership in the union of the three lists, including reclaimed IDs.
  std::vector<bool> allocatable_;
  // Set only for page IDs handed to callers, cleared when release takes
  // ownership.
  std::vector<bool> leased_;
  std::vector<page_id_t> quarantined_page_ids_;
  std::string transaction_error_;
  std::atomic<bool> transaction_failed_{false};

  // Preallocation settings
  int64_t min_reserved_pages_;
  int64_t max_reserved_pages_;

  // Thread management
  mutable std::mutex lock_;
  // Serializes this pool's IPC transactions, not allocation across instances.
  // Never acquire while holding lock_; Python callbacks may acquire the GIL.
  std::mutex transaction_lock_;
  std::condition_variable cond_;
  std::atomic<bool> prealloc_running_;
  std::atomic<bool> prealloc_needed_;
  // Serializes start/stop of the background threads. Before the blocking
  // bindings released the GIL, concurrent start and stop callers were
  // accidentally serialized by the GIL itself; they no longer are, so the
  // thread handles need their own lock. Held across join(): the workers
  // never take this lock, so no cycle.
  std::mutex thread_ctl_lock_;
  std::unique_ptr<std::thread> prealloc_thread_;

  // Resize watcher thread
  std::atomic<int64_t> resize_target_{-1};
  std::atomic<bool> resize_watcher_running_{false};
  std::unique_ptr<std::thread> resize_watcher_thread_;

  // Memory info tracker
  int64_t total_memory_size_;
  std::unique_ptr<MemInfoTracker> mem_info_tracker_;

  // Callback functions for multi-process support
  BroadcastMapCallback broadcast_map_callback_;
  BroadcastUnmapCallback broadcast_unmap_callback_;
  std::atomic<bool> use_worker_ipc_{false};
};

} // namespace kvcached
