// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "constants.hpp"
#include "ftensor.hpp"
#include "gpu_budget.hpp"
#include "page.hpp"
#include "torch_utils.hpp"

namespace kvcached {

// Physical PCI identity, with the same namespace as allocator accounting.
// No allocator registration, CUDA sampling or device initialization.
BudgetObservation observe_physical_budget(const std::string &physical_device);

struct PhysicalGrowthOperationStats {
  uint64_t ticket_wait_us = 0;
  uint64_t admission_us = 0;
  uint64_t reserve_us = 0;
  uint64_t map_us = 0;
  uint64_t offsets_count = 0;
  uint64_t targets_count = 0;
  uint64_t capacity_checks = 0;
  uint64_t capacity_rejections = 0;
  uint64_t required_bytes = 0;
  uint64_t free_bytes = 0;
  uint64_t total_bytes = 0;
  uint64_t headroom_bytes = 0;
  uint64_t usable_bytes = 0;
  uint64_t shortfall_bytes = 0;
};

class KVCACHED_HIDDEN FTensorAllocator {
public:
  FTensorAllocator(const torch::stable::Device &device, bool contiguous_layout);
  ~FTensorAllocator();

  // KV cache interfaces.
  std::vector<torch::stable::Tensor>
  create_kv_tensors(size_t size, torch::headeronly::ScalarType dtype,
                    const std::string &dev_str, int64_t num_layers,
                    int64_t num_kv_buffers = 2, bool unified_pool = false,
                    size_t page_size = 0, bool per_layer = false);
  bool kv_tensors_created();
  size_t kv_mapping_page_size();
  bool map_to_kv_tensors(const std::vector<offset_t> &offsets);
  std::pair<bool, std::vector<offset_t>>
  map_to_kv_tensors_with_result(const std::vector<offset_t> &offsets,
                                bool bounded = false);
  std::pair<bool, PhysicalGrowthOperationStats>
  prepare_map_to_kv_tensors(const std::string &transaction_id,
                            const std::vector<offset_t> &offsets);
  std::pair<bool, PhysicalGrowthOperationStats>
  commit_prepared_map(const std::string &transaction_id);
  bool abort_prepared_map(const std::string &transaction_id);
  bool has_prepared_map(const std::string &transaction_id) const;
  bool unmap_from_kv_tensors(const std::vector<offset_t> &offsets);
  bool prepare_unmap_from_kv_tensors(const std::vector<offset_t> &offsets,
                                     const std::string &transaction_id);
  bool commit_unmap_from_kv_tensors(const std::string &transaction_id);
  bool abort_unmap_from_kv_tensors(const std::string &transaction_id);

  // Global status interfaces.
  // init() creates the default allocator (group_id=0).
  // global_allocator(group_id) returns the allocator for the given group,
  // lazily creating one if it doesn't exist yet.
  static void init(const std::string &dev_str, size_t page_size = 0,
                   bool contiguous_layout = false,
                   const std::string &instance_name = "");
  // All groups share the explicit device resolved by init(). Reading it must
  // not lazily create a group allocator on the querying thread. Returns -1
  // when there is no initialized GPU backend (standalone IPC allocators).
  static int device_index();
  // Queries must not create a missing group or change the calling device.
  static FTensorAllocator *find_allocator(int64_t group_id);
  static void shutdown();
  static FTensorAllocator *global_allocator(int64_t group_id = 0);
  BudgetSnapshot physical_budget_state();
  std::optional<BudgetSnapshot> startup_physical_budget_state();
  int64_t available_physical_bytes();
  // Post the instance's demand on this GPU (see GpuBudget::set_demand).
  void set_kv_demand(uint64_t bytes);
  // Post what the instance can release on this GPU, by tier, and read what
  // it should release now for higher priorities' headroom and demand (#585
  // reclaim).
  void set_kv_reclaimable(uint64_t empty, uint64_t cache, uint64_t releasing);
  ReclaimPlan kv_reclaim();
  std::string set_instance_budget_limit(uint64_t bytes, uint64_t revision);
  bool recalibrate_physical_budget(bool wait = false);
  InstanceControl configure_instance_control(bool can_shrink,
                                             uint64_t expected_participants,
                                             uint64_t startup_pages,
                                             uint64_t minimum_pages = 0,
                                             bool fixed_capacity = false);
  InstanceControl instance_control_state();
  bool acknowledge_instance_control(uint64_t revision);
  bool set_instance_control_can_shrink(bool can_shrink);
  std::string instance_control_path();
  static std::string instance_control_name() { return g_instance_name_; }

private:
  struct ReservedMapping {
    FTensor *ftensor;
    offset_t offset;
    std::unique_ptr<Page> page;
    bool attached = false;
    bool damaged = false;
  };

  struct PreparedMapTransaction {
    std::vector<offset_t> offsets;
    std::vector<ReservedMapping> mappings;
    bool ready = false;
  };

  struct RetainedMapping {
    FTensor *ftensor;
    offset_t offset;
    std::unique_ptr<Page> page;
  };

  struct PendingUnmapTransaction {
    std::string id;
    std::vector<RetainedMapping> retained;
    bool commit_started = false;
  };

  enum class UnmapTransactionOutcome { COMMITTED, ABORTED };

  std::vector<std::pair<FTensor *, offset_t>>
  mapping_targets_(const std::vector<offset_t> &offsets);
  void
  reserve_targets_(const std::vector<std::pair<FTensor *, offset_t>> &targets,
                   std::vector<ReservedMapping> &reserved,
                   PhysicalGrowthOperationStats *stats,
                   bool adopt_existing_mappings = false, bool bounded = false);
  bool map_reserved_targets_(std::vector<ReservedMapping> &reserved,
                             PhysicalGrowthOperationStats *stats);
  void release_reserved_locked_(std::vector<ReservedMapping> &reserved);

  // Raw FTensor interfaces. Must call with lock.
  static std::string get_anon_tensor_name_();
  std::vector<torch::stable::Tensor>
  create_kv_tensors_per_layer_(std::string_view prefix, size_t size,
                               torch::headeronly::ScalarType dtype,
                               size_t page_size, int64_t num_layers);
  std::vector<torch::stable::Tensor>
  create_kv_tensors_contiguous_(size_t size,
                                torch::headeronly::ScalarType dtype,
                                const std::string &dev_str, int64_t num_layers,
                                size_t compound_page_size);
  torch::stable::Tensor create_ftensor_(size_t size,
                                        torch::headeronly::ScalarType dtype,
                                        size_t page_size,
                                        std::string name = "");
  std::vector<RetainedMapping>
  unmap_retain_locked_(const std::vector<offset_t> &offsets);
  void restore_retained_locked_(std::vector<RetainedMapping> &retained,
                                const std::string &original_error);
  void release_retained_locked_(std::vector<RetainedMapping> &retained);
  void remember_unmap_outcome_locked_(const std::string &transaction_id,
                                      UnmapTransactionOutcome outcome);
  void reject_if_unmap_pending_locked_(const char *operation) const;
  void
  reject_if_map_overlaps_locked_(const std::vector<offset_t> &offsets) const;

  // GPU VMM util functions.
  [[nodiscard]] gpu_vmm::PoolDeviceGuard bind_pool_device_() const {
    return gpu_vmm::PoolDeviceGuard(is_accelerator_device(dev_) ? dev_.index()
                                                                : -1);
  }
  void init_gpu_();

  // Multiton: one allocator per group_id.
  struct Registry {
    std::unordered_map<int64_t, std::unique_ptr<FTensorAllocator>> groups;
    void clear();
    ~Registry() noexcept;
  };
  static Registry g_registry_;
  static std::mutex g_allocator_mutex_;
  // Device and layout from init(), used to create new group allocators.
  static torch::stable::Device g_device_;
  static bool g_contiguous_layout_;
  static std::string g_instance_name_;

  torch::stable::Device dev_;
  size_t page_size_;

  int64_t num_layers_;
  int64_t num_kv_buffers_; // 2 for separate K/V, 1 for a combined buffer.
  bool contiguous_layout_;
  bool unified_pool_;
  int64_t group_id_ = 0;
  std::shared_ptr<GpuBudget> budget_;
  size_t budget_slot_ = 0;
  void ensure_budget_locked_();
  GpuBudget::Headroom sample_budget_capacity_();
  size_t kv_tensor_size_per_layer_;
  size_t physical_bytes_per_offset_ = 0;
  std::unordered_map<std::string, PreparedMapTransaction>
      prepared_map_transactions_;

  std::vector<ReservedMapping> failed_map_cleanup_;
  mutable std::mutex mtx_;
  // For per-layer layout: one tensor per layer
  std::unordered_map<std::string, std::unique_ptr<FTensor>> ftensors_;
  // For contiguous layout: single tensor containing all layers
  std::unique_ptr<FTensor> contiguous_kv_tensor_;
  std::shared_ptr<Page> zero_page_;
  torch::headeronly::ScalarType kv_dtype_{};
  std::optional<PendingUnmapTransaction> pending_unmap_;
  std::vector<RetainedMapping> failed_unmap_retained_;
  std::unordered_map<std::string, UnmapTransactionOutcome>
      finalized_unmap_transactions_;
  std::deque<std::string> finalized_unmap_order_;
};

} // namespace kvcached
