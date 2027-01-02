// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// pybind11 ships inside torch and trips the TORCH_STABLE_ONLY guard that the
// target macro implies, though it is header-only and torch-ABI-independent.
// See pytorch/pytorch#174372, meta-pytorch/torchcodec#1260.
// TODO: drop torch>=2.13, workaround is no longer needed.
#pragma push_macro("TORCH_STABLE_ONLY")
#pragma push_macro("TORCH_TARGET_VERSION")
#undef TORCH_STABLE_ONLY
#undef TORCH_TARGET_VERSION
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#pragma pop_macro("TORCH_TARGET_VERSION")
#pragma pop_macro("TORCH_STABLE_ONLY")

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>

#include "allocator.hpp"
#include "constants.hpp"
#include "cross_page.hpp"
#include "gpu_vmm.hpp"
#include "page_allocator.hpp"
#include "torch_utils.hpp"
#include "transaction_error.hpp"

namespace py = pybind11;

namespace kvcached {

// ---------------------------------------------------------------------------
// KV tensor ops -- the only bindings that touch the tensor type. Registered via
// STABLE_TORCH_LIBRARY and reached as torch.ops.kvcached.* (see vmm_ops.py).
// size_t values cross the boundary as int64_t. The dispatcher runs these
// GIL-free, so no explicit release is needed (issue #371).
// ---------------------------------------------------------------------------

void init_kvcached(std::string dev_str, int64_t page_size,
                   bool contiguous_layout, std::string instance_name) {
  // Check the page size before converting to size_t or clearing the pool.
  if (page_size < 0 || page_size % (2 * 1024 * 1024))
    throw std::invalid_argument(
        "KV page size must be zero or a positive multiple of 2 MiB");
  FTensorAllocator::init(dev_str, static_cast<size_t>(page_size),
                         contiguous_layout, instance_name);
}

void shutdown_kvcached() { FTensorAllocator::shutdown(); }

std::vector<torch::stable::Tensor>
create_kv_tensors(int64_t size, int64_t dtype_size, std::string dev_str,
                  int64_t num_layers, int64_t num_kv_buffers, int64_t group_id,
                  bool unified_pool, int64_t page_size, bool per_layer) {
  if (size <= 0)
    throw std::invalid_argument("KV tensor size must be positive");
  if (page_size < 0) {
    throw std::invalid_argument("KV page size must not be negative");
  }
  auto allocator = FTensorAllocator::global_allocator(group_id);
  auto dtype_ = torch_dtype_from_size(static_cast<size_t>(dtype_size));
  return allocator->create_kv_tensors(
      static_cast<size_t>(size), dtype_, dev_str, num_layers, num_kv_buffers,
      unified_pool, static_cast<size_t>(page_size), per_layer);
}

bool kv_tensors_created(int64_t group_id) {
  auto allocator = FTensorAllocator::global_allocator(group_id);
  return allocator->kv_tensors_created();
}

bool map_to_kv_tensors(std::vector<int64_t> offsets, int64_t group_id) {
  auto allocator = FTensorAllocator::global_allocator(group_id);
  return allocator->map_to_kv_tensors(offsets);
}

bool unmap_from_kv_tensors(std::vector<int64_t> offsets, int64_t group_id) {
  auto allocator = FTensorAllocator::global_allocator(group_id);
  return allocator->unmap_from_kv_tensors(offsets);
}

// ---------------------------------------------------------------------------
// Transactional map/unmap ops. These are torch-free (int[]/str/bool args, and a
// (bool, int[]) return), so they stay on pybind11 rather than the stable
// dispatcher, and release the GIL while they block in the allocator.
// ---------------------------------------------------------------------------

std::pair<bool, std::vector<offset_t>>
map_to_kv_tensors_with_result(const std::vector<offset_t> &offsets,
                              int64_t group_id = 0, bool bounded = false) {
  py::gil_scoped_release release;
  auto allocator = FTensorAllocator::global_allocator(group_id);
  return allocator->map_to_kv_tensors_with_result(offsets, bounded);
}

size_t kv_mapping_page_size(int64_t group_id = 0) {
  py::gil_scoped_release release;
  auto allocator = FTensorAllocator::global_allocator(group_id);
  return allocator->kv_mapping_page_size();
}

std::string current_device_pci_bus_id() {
  py::gil_scoped_release release;
  char pci_bus_id[64] = {};
  const int device_index = gpu_vmm::current_device();
  const auto status = gpu_vmm::device_get_pci_bus_id(
      pci_bus_id, static_cast<int>(sizeof(pci_bus_id)), device_index);
  if (!gpu_vmm::is_success(status)) {
    throw std::runtime_error(std::string("failed to resolve physical GPU: ") +
                             gpu_vmm::error_string(status));
  }
  return std::string(pci_bus_id);
}

namespace {

py::dict physical_growth_result(bool success,
                                const PhysicalGrowthOperationStats &stats,
                                bool include_reservation_timing) {
  py::dict result;
  result["success"] = success;
  if (include_reservation_timing) {
    result["ticket_wait_us"] = stats.ticket_wait_us;
    result["admission_us"] = stats.admission_us;
    result["reserve_us"] = stats.reserve_us;
  }
  result["map_us"] = stats.map_us;
  result["offsets_count"] = stats.offsets_count;
  result["targets_count"] = stats.targets_count;
  result["capacity_checks"] = stats.capacity_checks;
  result["capacity_rejections"] = stats.capacity_rejections;
  result["required_bytes"] = stats.required_bytes;
  result["free_bytes"] = stats.free_bytes;
  result["total_bytes"] = stats.total_bytes;
  result["headroom_bytes"] = stats.headroom_bytes;
  result["usable_bytes"] = stats.usable_bytes;
  result["shortfall_bytes"] = stats.shortfall_bytes;
  return result;
}

} // namespace

py::dict prepare_map_to_kv_tensors(const std::string &transaction_id,
                                   const std::vector<offset_t> &offsets,
                                   int64_t group_id = 0) {
  py::gil_scoped_release release;
  auto allocator = FTensorAllocator::global_allocator(group_id);
  auto [success, stats] =
      allocator->prepare_map_to_kv_tensors(transaction_id, offsets);
  py::gil_scoped_acquire acquire;
  return physical_growth_result(success, stats, true);
}

py::dict commit_prepared_map(const std::string &transaction_id,
                             int64_t group_id = 0) {
  py::gil_scoped_release release;
  auto [success, stats] =
      FTensorAllocator::global_allocator(group_id)->commit_prepared_map(
          transaction_id);
  py::gil_scoped_acquire acquire;
  return physical_growth_result(success, stats, false);
}

bool abort_prepared_map(const std::string &transaction_id,
                        int64_t group_id = 0) {
  py::gil_scoped_release release;
  return FTensorAllocator::global_allocator(group_id)->abort_prepared_map(
      transaction_id);
}

static py::dict budget_dict(const BudgetSnapshot &state) {
  py::dict result;
  result["budget_bytes"] = state.budget_bytes;
  result["charged_bytes"] = state.charged_bytes;
  result["instance_charged_bytes"] = state.instance_charged_bytes;
  result["instance_limit_bytes"] = state.instance_limit_bytes;
  result["sync_acquisitions"] = state.sync_acquisitions;
  result["sync_contentions"] = state.sync_contentions;
  result["sync_acquire_ns"] = state.sync_acquire_ns;
  result["sync_wait_ns"] = state.sync_wait_ns;
  result["sync_dead_owner_recoveries"] = state.sync_dead_owner_recoveries;
  result["watermark_bytes"] = state.watermark_bytes;
  return result;
}

py::dict physical_budget_state(int64_t group_id = 0) {
  BudgetSnapshot state;
  {
    py::gil_scoped_release release;
    state =
        FTensorAllocator::global_allocator(group_id)->physical_budget_state();
  }
  return budget_dict(state);
}

py::object startup_physical_budget_state(int64_t group_id = 0) {
  std::optional<BudgetSnapshot> state;
  {
    py::gil_scoped_release release;
    state = FTensorAllocator::global_allocator(group_id)
                ->startup_physical_budget_state();
  }
  if (state) {
    auto result = budget_dict(*state);
    result["unreflected_bytes"] = state->unreflected_bytes;
    return result;
  }
  return py::none();
}

void set_kv_demand(uint64_t bytes, int64_t group_id = 0) {
  py::gil_scoped_release release;
  FTensorAllocator::global_allocator(group_id)->set_kv_demand(bytes);
}

void set_kv_reclaimable(uint64_t empty, uint64_t cache, uint64_t releasing,
                        int64_t group_id = 0) {
  py::gil_scoped_release release;
  FTensorAllocator::global_allocator(group_id)->set_kv_reclaimable(empty, cache,
                                                                   releasing);
}

py::dict kv_reclaim(int64_t group_id = 0) {
  ReclaimPlan plan;
  {
    py::gil_scoped_release release;
    plan = FTensorAllocator::global_allocator(group_id)->kv_reclaim();
  }
  py::dict result;
  result["limit_bytes"] = plan.limit_bytes;
  result["empty_bytes"] = plan.empty_bytes;
  result["cache_bytes"] = plan.cache_bytes;
  result["running_bytes"] = plan.running_bytes;
  return result;
}

std::string set_instance_budget_limit(uint64_t bytes, uint64_t revision,
                                      int64_t group_id = 0) {
  py::gil_scoped_release release;
  return FTensorAllocator::global_allocator(group_id)
      ->set_instance_budget_limit(bytes, revision);
}

bool recalibrate_physical_budget(int64_t group_id = 0, bool wait = false) {
  py::gil_scoped_release release;
  return FTensorAllocator::global_allocator(group_id)
      ->recalibrate_physical_budget(wait);
}

bool has_prepared_map(const std::string &transaction_id, int64_t group_id = 0) {
  py::gil_scoped_release release;
  return FTensorAllocator::global_allocator(group_id)->has_prepared_map(
      transaction_id);
}

bool prepare_unmap_from_kv_tensors(const std::vector<offset_t> &offsets,
                                   const std::string &transaction_id,
                                   int64_t group_id = 0) {
  py::gil_scoped_release release;
  auto allocator = FTensorAllocator::global_allocator(group_id);
  return allocator->prepare_unmap_from_kv_tensors(offsets, transaction_id);
}

bool commit_unmap_from_kv_tensors(const std::string &transaction_id,
                                  int64_t group_id = 0) {
  py::gil_scoped_release release;
  auto allocator = FTensorAllocator::global_allocator(group_id);
  return allocator->commit_unmap_from_kv_tensors(transaction_id);
}

bool abort_unmap_from_kv_tensors(const std::string &transaction_id,
                                 int64_t group_id = 0) {
  py::gil_scoped_release release;
  auto allocator = FTensorAllocator::global_allocator(group_id);
  return allocator->abort_unmap_from_kv_tensors(transaction_id);
}

// ---------------------------------------------------------------------------
// PageAllocator / InternalPage bindings -- no torch types, so they stay on
// pybind11.
// ---------------------------------------------------------------------------
std::shared_ptr<PageAllocator> create_page_allocator(
    int64_t num_layers, int64_t mem_size_per_layer, int64_t page_size,
    int64_t world_size = 1, int64_t pp_rank = 0, bool async_sched = false,
    bool contiguous_layout = true, bool enable_page_prealloc = true,
    int64_t num_kv_buffers = 2, int64_t group_id = 0,
    const std::string &ipc_name = "") {

  return std::make_shared<PageAllocator>(
      num_layers, mem_size_per_layer, page_size, world_size, pp_rank,
      async_sched, contiguous_layout, enable_page_prealloc, num_kv_buffers,
      group_id, ipc_name);
}

// PageAllocator method bindings
void page_allocator_start_prealloc_thread(
    std::shared_ptr<PageAllocator> allocator) {
  allocator->start_prealloc_thread();
}

void page_allocator_stop_prealloc_thread(
    std::shared_ptr<PageAllocator> allocator) {
  allocator->stop_prealloc_thread();
}

std::shared_ptr<InternalPage>
page_allocator_alloc_page(std::shared_ptr<PageAllocator> allocator) {
  return allocator->alloc_page();
}

void page_allocator_free_page(std::shared_ptr<PageAllocator> allocator,
                              page_id_t page_id) {
  allocator->free_page(page_id);
}

void page_allocator_free_pages(std::shared_ptr<PageAllocator> allocator,
                               const std::vector<page_id_t> &page_ids) {
  allocator->free_pages(page_ids);
}

int64_t
page_allocator_free_pages_with_receipt(std::shared_ptr<PageAllocator> allocator,
                                       const std::vector<page_id_t> &page_ids) {
  return allocator->free_pages_with_receipt(page_ids);
}

bool page_allocator_resize(std::shared_ptr<PageAllocator> allocator,
                           int64_t new_mem_size) {
  return allocator->resize(new_mem_size);
}

int64_t page_allocator_trim(std::shared_ptr<PageAllocator> allocator,
                            int64_t max_pages) {
  return allocator->trim(max_pages);
}

void page_allocator_reset_free_page_order(
    std::shared_ptr<PageAllocator> allocator) {
  allocator->reset_free_page_order();
}

int64_t
page_allocator_get_num_free_pages(std::shared_ptr<PageAllocator> allocator) {
  return allocator->get_num_free_pages();
}

int64_t
page_allocator_get_num_inuse_pages(std::shared_ptr<PageAllocator> allocator) {
  return allocator->get_num_inuse_pages();
}

int64_t
page_allocator_get_num_total_pages(std::shared_ptr<PageAllocator> allocator) {
  return allocator->get_num_total_pages();
}

int64_t page_allocator_get_num_reserved_pages(
    std::shared_ptr<PageAllocator> allocator) {
  return allocator->get_num_reserved_pages();
}

py::dict
page_allocator_get_page_state(std::shared_ptr<PageAllocator> allocator) {
  PageState state;
  {
    py::gil_scoped_release release;
    state = allocator->get_page_state();
  }
  py::dict result;
  result["total_pages"] = state.total_pages;
  result["free_pages"] = state.free_pages;
  result["inuse_pages"] = state.inuse_pages;
  result["reserved_pages"] = state.reserved_pages;
  return result;
}

int64_t page_allocator_get_avail_physical_pages(
    std::shared_ptr<PageAllocator> allocator) {
  return allocator->get_avail_physical_pages();
}

int64_t page_allocator_check_and_get_resize_target(
    std::shared_ptr<PageAllocator> allocator, int64_t current_mem_size) {
  return allocator->check_and_get_resize_target(current_mem_size);
}

int64_t
page_allocator_get_resize_target(std::shared_ptr<PageAllocator> allocator) {
  return allocator->get_resize_target();
}

void page_allocator_set_broadcast_map_callback(
    std::shared_ptr<PageAllocator> allocator, BroadcastMapCallback callback) {
  allocator->set_broadcast_map_callback(
      [callback = std::move(callback)](int64_t size,
                                       const std::vector<offset_t> &offsets) {
        try {
          callback(size, offsets);
        } catch (py::error_already_set &error) {
          py::gil_scoped_acquire acquire;
          auto errors = py::module_::import("kvcached.errors");
          if (error.matches(errors.attr("StateConsistencyError").ptr())) {
            throw StateConsistencyError(error.what());
          }
          if (error.matches(errors.attr("MapQuarantinedError").ptr())) {
            throw MapQuarantinedError(error.what());
          }
          throw;
        }
      });
}

void page_allocator_set_broadcast_unmap_callback(
    std::shared_ptr<PageAllocator> allocator, BroadcastUnmapCallback callback) {
  allocator->set_broadcast_unmap_callback(callback);
}

void page_allocator_set_use_worker_ipc(std::shared_ptr<PageAllocator> allocator,
                                       bool use_worker_ipc) {
  allocator->set_use_worker_ipc(use_worker_ipc);
}

page_id_t page_allocator_get_page_id(std::shared_ptr<PageAllocator> allocator,
                                     int64_t block_id, int64_t block_mem_size) {
  return allocator->get_page_id(block_id, block_mem_size);
}

// New function for grouping indices by page
std::unordered_map<page_id_t, std::vector<int64_t>>
page_allocator_group_indices_by_page(std::shared_ptr<PageAllocator> allocator,
                                     const std::vector<int64_t> &indices,
                                     int64_t block_mem_size) {
  return allocator->group_indices_by_page(indices, block_mem_size);
}

py::dict control_dict(const InstanceControl &state) {
  py::dict result;
  result["status"] = state.status;
  result["convergence"] = state.convergence;
  result["failed"] = state.failed;
  result["failure_reason"] = state.failure_reason;
  result["generation"] = state.generation;
  result["revision"] = state.revision;
  result["retention_tokens"] = state.retention_tokens;
  result["retention_revision"] = state.retention_revision;
  result["limit_revision"] = state.limit_revision;
  result["limit_bytes"] = state.requested_bytes;
  result["effective_limit_bytes"] = state.effective_bytes;
  result["charged_bytes"] = state.charged_bytes;
  result["pool_slot"] = state.pool_slot;
  result["pool_owner"] = state.pool_owner;
  result["pool_target_bytes"] = state.pool_target_bytes;
  result["pool_capacity_bytes"] = state.pool_capacity_bytes;
  result["page_bundle_bytes"] = state.page_bundle_bytes;
  result["minimum_bytes"] = state.minimum_bytes;
  result["can_shrink"] = state.can_shrink;
  result["fixed_capacity"] = state.fixed_capacity;
  result["ready"] = state.ready;
  result["registered_participants"] = state.registered_participants;
  result["expected_participants"] = state.expected_participants;
  result["participants"] = state.participants;
  result["completed"] = state.completed;
  result["published"] = state.published;
  result["min_bytes"] = state.min_bytes;
  result["priority"] = state.priority;
  result["headroom_bytes"] = state.headroom_bytes;
  result["allow_running_reclaim"] = state.allow_running_reclaim;
  result["shortfall_bytes"] = state.shortfall_bytes;
  result["watermark_bytes"] = state.watermark_bytes;
  result["empty_bytes"] = state.empty_bytes;
  result["cache_bytes"] = state.cache_bytes;
  result["releasing_bytes"] = state.releasing_bytes;
  result["reclaim_bytes"] = state.reclaim_bytes;
  result["reclaim_limit_bytes"] = state.reclaim_limit_bytes;
  result["reclaim_empty_bytes"] = state.reclaim_empty_bytes;
  result["reclaim_cache_bytes"] = state.reclaim_cache_bytes;
  result["reclaim_running_bytes"] = state.reclaim_running_bytes;
  result["available_bytes"] = state.available_bytes;
  return result;
}

py::dict local_instance_control(int64_t group_id, std::optional<bool> configure,
                                uint64_t expected_participants,
                                uint64_t startup_pages, bool reserve_null,
                                uint64_t minimum_pages, bool fixed_capacity) {
  InstanceControl state;
  std::string path, name;
  {
    py::gil_scoped_release release;
    auto allocator = FTensorAllocator::global_allocator(group_id);
    state = configure ? allocator->configure_instance_control(
                            *configure, expected_participants, startup_pages,
                            std::max<uint64_t>(reserve_null, minimum_pages),
                            fixed_capacity)
                      : allocator->instance_control_state();
    path = allocator->instance_control_path();
    name = FTensorAllocator::instance_control_name();
  }
  auto result = control_dict(state);
  result["gpu"] = path;
  result["instance"] = name;
  result["group_id"] = group_id;
  return result;
}

py::dict query_instance_control(const std::string &path,
                                const std::string &name, size_t slot) {
  InstanceControl state;
  {
    py::gil_scoped_release release;
    state = GpuBudget::open_control(path)->query_control(name, slot);
  }
  return control_dict(state);
}

py::dict observe_instance_control(const std::string &path,
                                  const std::string &name) {
  InstanceControl state;
  {
    py::gil_scoped_release release;
    state = GpuBudget::open_control(path, true)->observe_control(name);
  }
  return control_dict(state);
}

bool publish_instance_demand(const std::string &path, const std::string &name,
                             uint64_t generation, uint64_t bytes) {
  py::gil_scoped_release release;
  return GpuBudget::open_control(path)->post_demand(name, generation, bytes);
}

bool publish_instance_reclaimable(const std::string &path,
                                  const std::string &name, uint64_t generation,
                                  uint64_t empty, uint64_t cache,
                                  uint64_t releasing) {
  py::gil_scoped_release release;
  return GpuBudget::open_control(path)->post_reclaimable(
      name, generation, empty, cache, releasing);
}

bool publish_pool_reclaimable(
    const std::string &path, const std::string &name, uint64_t generation,
    const std::vector<
        std::tuple<size_t, uint64_t, uint64_t, uint64_t, uint64_t>> &levels) {
  std::vector<PoolReclaimable> pools;
  pools.reserve(levels.size());
  for (const auto &level : levels)
    pools.push_back({std::get<0>(level), std::get<1>(level), std::get<2>(level),
                     std::get<3>(level), std::get<4>(level)});
  py::gil_scoped_release release;
  return GpuBudget::open_control(path)->post_pool_reclaimable(name, generation,
                                                              pools);
}

py::dict publish_instance_control(const std::string &path,
                                  const std::string &name, uint64_t bytes,
                                  uint64_t generation,
                                  std::optional<uint64_t> revision) {
  InstanceControl state;
  {
    py::gil_scoped_release release;
    state = GpuBudget::open_control(path)->publish_control(
        name, bytes, generation, revision);
  }
  return control_dict(state);
}

py::dict publish_instance_controls(const std::string &path,
                                   const std::string &name, uint64_t generation,
                                   std::optional<uint64_t> revision,
                                   std::optional<uint64_t> limit_bytes,
                                   std::optional<uint64_t> min_bytes,
                                   std::optional<int64_t> priority,
                                   std::optional<uint64_t> headroom_bytes,
                                   std::optional<int64_t> retention_tokens,
                                   std::optional<bool> allow_running_reclaim) {
  InstanceControl state;
  {
    py::gil_scoped_release release;
    state = GpuBudget::open_control(path)->publish_control(
        name,
        ControlUpdate{limit_bytes, min_bytes, priority, headroom_bytes,
                      retention_tokens, allow_running_reclaim},
        generation, revision);
  }
  return control_dict(state);
}

bool fail_instance_control(const std::string &path, const std::string &name,
                           size_t slot, uint64_t owner, uint64_t generation,
                           uint64_t revision) {
  py::gil_scoped_release release;
  return GpuBudget::open_control(path)->fail_control(name, slot, owner,
                                                     generation, revision);
}

bool acknowledge_instance_control(int64_t group_id, uint64_t revision) {
  py::gil_scoped_release release;
  return FTensorAllocator::global_allocator(group_id)
      ->acknowledge_instance_control(revision);
}

bool set_instance_control_can_shrink(int64_t group_id, bool can_shrink) {
  py::gil_scoped_release release;
  return FTensorAllocator::global_allocator(group_id)
      ->set_instance_control_can_shrink(can_shrink);
}

} // namespace kvcached

// Register the KV tensor ops in the "kvcached" dispatcher namespace.
STABLE_TORCH_LIBRARY(kvcached, m) {
  m.def("init_kvcached(str dev_str, int page_size=0, bool "
        "contiguous_layout=True, str instance_name='') -> ()");
  m.def("shutdown_kvcached() -> ()");
  m.def(
      "create_kv_tensors(int size, int dtype_size, str dev_str, int "
      "num_layers, int num_kv_buffers=2, int group_id=0, bool "
      "unified_pool=False, int page_size=0, bool per_layer=False) -> Tensor[]");
  m.def("kv_tensors_created(int group_id=0) -> bool");
  m.def("map_to_kv_tensors(int[] offsets, int group_id=0) -> bool");
  m.def("unmap_from_kv_tensors(int[] offsets, int group_id=0) -> bool");
}

STABLE_TORCH_LIBRARY_IMPL(kvcached, CompositeExplicitAutograd, m) {
  m.impl("init_kvcached", TORCH_BOX(&kvcached::init_kvcached));
  m.impl("shutdown_kvcached", TORCH_BOX(&kvcached::shutdown_kvcached));
  m.impl("create_kv_tensors", TORCH_BOX(&kvcached::create_kv_tensors));
  m.impl("kv_tensors_created", TORCH_BOX(&kvcached::kv_tensors_created));
  m.impl("map_to_kv_tensors", TORCH_BOX(&kvcached::map_to_kv_tensors));
  m.impl("unmap_from_kv_tensors", TORCH_BOX(&kvcached::unmap_from_kv_tensors));
}

// Hosts the torch-free PageAllocator / InternalPage classes; the KV tensor ops
// are registered via the dispatcher above.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "kvcached VMM plugin";
  m.def("plan_cross_page", &kvcached::cross_page::plan, py::arg("gain"),
        py::arg("join"), py::arg("order"), py::arg("budget"), py::arg("need"),
        py::arg("count_only"), py::arg("reserved") = 0,
        py::call_guard<py::gil_scoped_release>());
  auto errors = py::module_::import("kvcached.errors");
  py::register_exception<kvcached::MapQuarantinedError>(
      m, "MapQuarantinedError", errors.attr("MapQuarantinedError").ptr());
  py::register_exception<kvcached::StateConsistencyError>(
      m, "StateConsistencyError", errors.attr("StateConsistencyError").ptr());
  py::register_exception<kvcached::QuarantinedResizeError>(
      m, "QuarantinedResizeError", errors.attr("QuarantinedResizeError").ptr());

  m.def("local_instance_control", &kvcached::local_instance_control,
        py::arg("group_id") = 0, py::arg("configure") = py::none(),
        py::arg("expected_participants") = 0, py::arg("startup_pages") = 0,
        py::arg("reserve_null") = false, py::arg("minimum_pages") = 0,
        py::arg("fixed_capacity") = false);
  m.def("query_instance_control", &kvcached::query_instance_control,
        py::arg("path"), py::arg("instance"), py::arg("slot") = SIZE_MAX);
  m.def("observe_instance_control", &kvcached::observe_instance_control,
        py::arg("path"), py::arg("instance"));
  m.def("publish_instance_demand", &kvcached::publish_instance_demand,
        py::arg("path"), py::arg("instance"), py::arg("generation"),
        py::arg("bytes"));
  m.def("publish_instance_reclaimable", &kvcached::publish_instance_reclaimable,
        py::arg("path"), py::arg("instance"), py::arg("generation"),
        py::arg("empty"), py::arg("cache"), py::arg("releasing"));
  m.def("publish_instance_control", &kvcached::publish_instance_control,
        py::arg("path"), py::arg("instance"), py::arg("bytes"),
        py::arg("generation"), py::arg("revision") = py::none());
  m.def("publish_instance_controls", &kvcached::publish_instance_controls,
        py::arg("path"), py::arg("instance"), py::arg("generation"),
        py::arg("revision") = py::none(), py::arg("limit_bytes") = py::none(),
        py::arg("min_bytes") = py::none(), py::arg("priority") = py::none(),
        py::arg("headroom_bytes") = py::none(),
        py::arg("retention_tokens") = py::none(),
        py::arg("allow_running_reclaim") = py::none());
  m.def("fail_instance_control", &kvcached::fail_instance_control,
        py::arg("path"), py::arg("instance"), py::arg("slot"), py::arg("owner"),
        py::arg("generation"), py::arg("revision"));
  m.def("acknowledge_instance_control", &kvcached::acknowledge_instance_control,
        py::arg("group_id"), py::arg("revision"));
  m.def("set_instance_control_can_shrink",
        &kvcached::set_instance_control_can_shrink, py::arg("group_id"),
        py::arg("can_shrink"));
  // Torch-free transactional ops (the six core ops are on the stable
  // dispatcher; see STABLE_TORCH_LIBRARY above).
  m.def("map_to_kv_tensors_with_result",
        &kvcached::map_to_kv_tensors_with_result,
        "map_to_kv_tensors_with_result", py::arg("offsets"),
        py::arg("group_id") = 0, py::kw_only(), py::arg("bounded") = false);
  m.def(
      "observe_physical_budget",
      [](const std::string &physical_device) {
        kvcached::BudgetObservation state;
        {
          py::gil_scoped_release release;
          state = kvcached::observe_physical_budget(physical_device);
        }
        py::dict result;
        result["budget_bytes"] = state.budget_bytes;
        result["last_sample_ns"] = state.last_sample_ns;
        result["incomplete"] = state.incomplete;
        py::list pools;
        for (const auto &pool : state.pools) {
          py::dict entry;
          entry["generation"] = pool.generation;
          entry["instance"] = pool.instance;
          entry["group"] = pool.group;
          entry["charged_bytes"] = pool.charged_bytes;
          entry["resident_bytes"] = pool.resident_bytes;
          entry["limit_bytes"] = pool.limit_bytes;
          entry["revision"] = pool.revision;
          entry["has_revision"] = pool.has_revision;
          pools.append(entry);
        }
        result["pools"] = pools;
        return result;
      },
      py::arg("physical_device"),
      "Read a per-GPU ledger snapshot by PCI bus ID without sampling. "
      "An incomplete result contains no usable values. Missing, initializing "
      "or incompatible ledgers raise RuntimeError. For observation only.");
  m.def("physical_budget_state", &kvcached::physical_budget_state,
        py::arg("group_id") = 0);
  m.def("startup_physical_budget_state",
        &kvcached::startup_physical_budget_state, py::arg("group_id") = 0);
  m.def("kv_mapping_page_size", &kvcached::kv_mapping_page_size,
        py::arg("group_id") = 0);
  m.def("set_instance_budget_limit", &kvcached::set_instance_budget_limit,
        py::arg("bytes"), py::arg("revision"), py::arg("group_id") = 0);
  m.def("recalibrate_physical_budget", &kvcached::recalibrate_physical_budget,
        py::arg("group_id") = 0, py::arg("wait") = false);
  m.def("set_kv_demand", &kvcached::set_kv_demand, py::arg("bytes"),
        py::arg("group_id") = 0);
  m.def("set_kv_reclaimable", &kvcached::set_kv_reclaimable, py::arg("empty"),
        py::arg("cache"), py::arg("releasing"), py::arg("group_id") = 0);
  m.def("kv_reclaim", &kvcached::kv_reclaim, py::arg("group_id") = 0);
  m.def("_publish_pool_reclaimable", &kvcached::publish_pool_reclaimable,
        py::arg("path"), py::arg("name"), py::arg("generation"),
        py::arg("levels"));
  m.def("prepare_map_to_kv_tensors", &kvcached::prepare_map_to_kv_tensors,
        "prepare_map_to_kv_tensors", py::arg("transaction_id"),
        py::arg("offsets"), py::arg("group_id") = 0);
  m.def("commit_prepared_map", &kvcached::commit_prepared_map,
        "commit_prepared_map", py::arg("transaction_id"),
        py::arg("group_id") = 0);
  m.def("abort_prepared_map", &kvcached::abort_prepared_map,
        "abort_prepared_map", py::arg("transaction_id"),
        py::arg("group_id") = 0);
  m.def("has_prepared_map", &kvcached::has_prepared_map, "has_prepared_map",
        py::arg("transaction_id"), py::arg("group_id") = 0);
  m.def("current_device_pci_bus_id", &kvcached::current_device_pci_bus_id,
        "current_device_pci_bus_id");
  m.def("prepare_unmap_from_kv_tensors",
        &kvcached::prepare_unmap_from_kv_tensors,
        "prepare_unmap_from_kv_tensors", py::arg("offsets"),
        py::arg("transaction_id"), py::arg("group_id") = 0);
  m.def("commit_unmap_from_kv_tensors", &kvcached::commit_unmap_from_kv_tensors,
        "commit_unmap_from_kv_tensors", py::arg("transaction_id"),
        py::arg("group_id") = 0);
  m.def("abort_unmap_from_kv_tensors", &kvcached::abort_unmap_from_kv_tensors,
        "abort_unmap_from_kv_tensors", py::arg("transaction_id"),
        py::arg("group_id") = 0);

  // The stable-ABI target the extension was built for.
  m.attr("TORCH_TARGET_VERSION") =
      py::int_(static_cast<uint64_t>(TORCH_TARGET_VERSION));

  // PageAllocator bindings
  py::class_<kvcached::PageAllocator, std::shared_ptr<kvcached::PageAllocator>>(
      m, "PageAllocator")
      .def(py::init(&kvcached::create_page_allocator), py::arg("num_layers"),
           py::arg("mem_size_per_layer"), py::arg("page_size"),
           py::arg("world_size") = 1, py::arg("pp_rank") = 0,
           py::arg("async_sched") = false, py::arg("contiguous_layout") = true,
           py::arg("enable_page_prealloc") = true,
           py::arg("num_kv_buffers") = 2, py::arg("group_id") = 0,
           py::arg("ipc_name") = "")
      .def("get_transaction_state",
           [](const kvcached::PageAllocator &allocator) {
             auto state = [&allocator] {
               py::gil_scoped_release release;
               return allocator.get_transaction_state();
             }();
             py::dict result;
             result["state"] =
                 state.failed
                     ? "FAILED"
                     : (state.quarantined_page_ids.empty() ? "HEALTHY"
                                                           : "DEGRADED");
             result["quarantined_page_ids"] = state.quarantined_page_ids;
             result["quarantined_pages"] = state.quarantined_page_ids.size();
             result["retained_bytes_upper_bound"] =
                 state.retained_bytes_upper_bound;
             result["last_error"] = state.last_error;
             return result;
           })
      .def("start_prealloc_thread",
           &kvcached::page_allocator_start_prealloc_thread)
      .def("release_shared_segment",
           &kvcached::PageAllocator::release_shared_segment,
           py::call_guard<py::gil_scoped_release>())
      // The bindings below can block inside the allocator (alloc_page waits on
      // a condition variable for the prealloc worker; free/resize/trim unmap
      // pages; stop joins the worker). They must not hold the GIL while
      // blocked: the prealloc worker needs the GIL to run the Python broadcast
      // callback, and a caller parked in here with the GIL held deadlocks the
      // whole process (issue #371).
      .def("stop_prealloc_thread",
           &kvcached::page_allocator_stop_prealloc_thread,
           py::call_guard<py::gil_scoped_release>())
      .def("alloc_page", &kvcached::page_allocator_alloc_page,
           py::call_guard<py::gil_scoped_release>())
      .def("alloc_pages", &kvcached::PageAllocator::alloc_pages,
           py::arg("num_pages"), py::call_guard<py::gil_scoped_release>())
      .def("try_alloc_page_at", &kvcached::PageAllocator::try_alloc_page_at,
           py::call_guard<py::gil_scoped_release>())
      .def("free_page", &kvcached::page_allocator_free_page,
           py::call_guard<py::gil_scoped_release>())
      .def("free_pages", &kvcached::page_allocator_free_pages,
           py::call_guard<py::gil_scoped_release>())
      .def("_free_pages_with_receipt",
           &kvcached::page_allocator_free_pages_with_receipt,
           py::call_guard<py::gil_scoped_release>())
      .def("resize", &kvcached::page_allocator_resize,
           py::call_guard<py::gil_scoped_release>())
      .def("trim", &kvcached::page_allocator_trim, py::arg("max_pages") = -1,
           py::call_guard<py::gil_scoped_release>())
      .def("reset_free_page_order",
           &kvcached::page_allocator_reset_free_page_order)
      .def("get_num_free_pages", &kvcached::page_allocator_get_num_free_pages)
      .def("allocatable_page_ids",
           &kvcached::PageAllocator::allocatable_page_ids,
           py::arg("limit") = -1,
           py::arg("neighbors") = std::vector<kvcached::page_id_t>{})
      .def("allocatable_page_snapshot",
           &kvcached::PageAllocator::allocatable_page_snapshot,
           py::arg("limit") = -1,
           py::arg("neighbors") = std::vector<kvcached::page_id_t>{},
           py::call_guard<py::gil_scoped_release>())
      .def("request_preallocation",
           &kvcached::PageAllocator::trigger_preallocation)
      .def("get_allocatable_block_capacity",
           &kvcached::PageAllocator::get_allocatable_block_capacity,
           py::arg("block_mem_size"), py::arg("new_page_limit"),
           py::arg("max_block_id") = -1)
      .def("get_num_inuse_pages", &kvcached::page_allocator_get_num_inuse_pages)
      .def("get_num_total_pages", &kvcached::page_allocator_get_num_total_pages)
      .def("get_num_reserved_pages",
           &kvcached::page_allocator_get_num_reserved_pages)
      .def("get_page_state", &kvcached::page_allocator_get_page_state)
      .def("get_avail_physical_pages",
           &kvcached::page_allocator_get_avail_physical_pages)
      .def("get_avail_physical_bytes",
           &kvcached::PageAllocator::get_avail_physical_bytes)
      .def("exact_recovery_quote",
           &kvcached::PageAllocator::exact_recovery_quote)
      .def("trim_selected", &kvcached::PageAllocator::trim_selected,
           py::call_guard<py::gil_scoped_release>())
      .def("check_and_get_resize_target",
           &kvcached::page_allocator_check_and_get_resize_target)
      .def("get_resize_target", &kvcached::page_allocator_get_resize_target)
      .def("get_page_id", &kvcached::page_allocator_get_page_id)
      .def("group_indices_by_page",
           &kvcached::page_allocator_group_indices_by_page)
      .def("set_broadcast_map_callback",
           &kvcached::page_allocator_set_broadcast_map_callback)
      .def("set_broadcast_unmap_callback",
           &kvcached::page_allocator_set_broadcast_unmap_callback)
      .def("set_use_worker_ipc", &kvcached::page_allocator_set_use_worker_ipc);

  // InternalPage bindings (now as independent class)
  py::class_<kvcached::InternalPage, std::shared_ptr<kvcached::InternalPage>>(
      m, "InternalPage")
      .def(py::init<kvcached::page_id_t, int64_t>(), py::arg("page_id"),
           py::arg("page_size"))
      .def_readonly("page_id", &kvcached::InternalPage::page_id)
      .def_readonly("page_size", &kvcached::InternalPage::page_size)
      .def("init", &kvcached::InternalPage::init, py::arg("block_mem_size"),
           py::arg("max_block_id") = -1)
      .def("alloc", &kvcached::InternalPage::alloc)
      .def("alloc_exact", &kvcached::InternalPage::alloc_exact)
      .def("free", &kvcached::InternalPage::free)
      .def("free_batch", &kvcached::InternalPage::free_batch)
      .def("empty", &kvcached::InternalPage::empty)
      .def("full", &kvcached::InternalPage::full)
      .def("num_free_blocks", &kvcached::InternalPage::num_free_blocks)
      .def("get_free_blocks", &kvcached::InternalPage::get_free_blocks)
      .def_static("get_block_range", &kvcached::InternalPage::get_block_range)
      .def_static("get_num_blocks", &kvcached::InternalPage::get_num_blocks);
}
