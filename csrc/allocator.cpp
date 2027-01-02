// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#include "math_utils.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include "allocator.hpp"
#include "constants.hpp"
#include "ftensor.hpp"
#include "gpu_utils.hpp"
#include "page.hpp"
#include "transaction_error.hpp"

namespace kvcached {
namespace {

int resolve_device_index(const torch::stable::Device &device) {
  return device.index() >= 0 ? device.index() : gpu_vmm::current_device();
}

double gpu_utilization_limit() {
  constexpr double kDefaultUtilization = 0.95;
  const char *value = std::getenv("KVCACHED_GPU_UTILIZATION");
  if (value == nullptr || *value == '\0') {
    return kDefaultUtilization;
  }

  char *end = nullptr;
  errno = 0;
  const double parsed = std::strtod(value, &end);
  if (errno != 0 || end == value || *end != '\0' || !std::isfinite(parsed) ||
      parsed <= 0.0 || parsed > 1.0) {
    throw std::runtime_error(
        "KVCACHED_GPU_UTILIZATION must be in the range (0, 1]");
  }
  return parsed;
}

std::string physical_growth_lock_dir() {
  const char *configured_dir = std::getenv("KVCACHED_PHYSICAL_GROWTH_LOCK_DIR");
  std::string lock_dir = configured_dir != nullptr && *configured_dir != '\0'
                             ? configured_dir
                             : "/dev/shm";
  while (lock_dir.size() > 1 && lock_dir.back() == '/') {
    lock_dir.pop_back();
  }
  return lock_dir;
}

std::string sanitize_physical_device(std::string key) {
  if (key.empty()) {
    throw std::invalid_argument("physical GPU identifier must not be empty");
  }
  for (char &value : key) {
    if (!std::isalnum(static_cast<unsigned char>(value))) {
      value = '_';
    }
  }
  return key;
}

std::string physical_gpu_lock_path(const std::string &physical_device) {
  return physical_growth_lock_dir() + "/kvcached-physical-growth-" +
         sanitize_physical_device(physical_device) + ".lock";
}

std::string physical_gpu_identifier(int dev_idx) {
  char pci_bus_id[64] = {};
  const auto status = gpu_vmm::device_get_pci_bus_id(
      pci_bus_id, static_cast<int>(sizeof(pci_bus_id)), dev_idx);
  if (!gpu_vmm::is_success(status)) {
    throw std::runtime_error(std::string("failed to resolve physical GPU: ") +
                             gpu_vmm::error_string(status));
  }
  return std::string(pci_bus_id);
}

std::string physical_gpu_lock_path(int dev_idx) {
  return physical_gpu_lock_path(physical_gpu_identifier(dev_idx));
}

class ScopedDeviceGuard {
public:
  explicit ScopedDeviceGuard(int dev_idx)
      : previous_device_(gpu_vmm::current_device()),
        changed_(previous_device_ != dev_idx) {
    if (changed_) {
      const auto status = gpu_vmm::set_device(dev_idx);
      if (!gpu_vmm::is_success(status)) {
        throw std::runtime_error(
            std::string("failed to select physical GPU: ") +
            gpu_vmm::error_string(status));
      }
    }
  }

  ScopedDeviceGuard(const ScopedDeviceGuard &) = delete;
  ScopedDeviceGuard &operator=(const ScopedDeviceGuard &) = delete;

  ~ScopedDeviceGuard() noexcept {
    if (changed_) {
      // Continuing on an unknown device would corrupt subsequent GPU work.
      CHECK_GPU(gpu_vmm::set_device(previous_device_));
    }
  }

private:
  int previous_device_;
  bool changed_;
};

void validate_physical_capacity(int dev_idx, size_t required_bytes,
                                PhysicalGrowthOperationStats *stats,
                                size_t *driver_free = nullptr) {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  {
#if defined(KVCACHED_USE_ASCEND)
    const gpu_vmm::PoolDeviceGuard device_guard(dev_idx);
#else
    const ScopedDeviceGuard device_guard(dev_idx);
#endif
    const auto status =
        device_mem_info(dev_idx, &free_bytes, &total_bytes, driver_free);
    if (!gpu_vmm::is_success(status)) {
      throw std::runtime_error(std::string("GPU memory query failed: ") +
                               gpu_vmm::error_string(status));
    }
  }
  const size_t headroom = static_cast<size_t>(static_cast<double>(total_bytes) *
                                              (1.0 - gpu_utilization_limit()));
  const size_t usable_bytes = free_bytes > headroom ? free_bytes - headroom : 0;
  if (stats != nullptr) {
    stats->capacity_checks = 1;
    stats->required_bytes = static_cast<uint64_t>(required_bytes);
    stats->free_bytes = static_cast<uint64_t>(free_bytes);
    stats->total_bytes = static_cast<uint64_t>(total_bytes);
    stats->headroom_bytes = static_cast<uint64_t>(headroom);
    stats->usable_bytes = static_cast<uint64_t>(usable_bytes);
  }
  if (required_bytes > usable_bytes) {
    const size_t shortfall = required_bytes - usable_bytes;
    if (stats != nullptr) {
      stats->capacity_rejections = 1;
      stats->shortfall_bytes = static_cast<uint64_t>(shortfall);
    }
    throw std::runtime_error(
        "capacity_exhausted: physical GPU headroom would be crossed");
  }
}

size_t checked_transaction_bytes(size_t bytes_per_offset, size_t offset_count) {
  if (offset_count != 0 &&
      bytes_per_offset > std::numeric_limits<size_t>::max() / offset_count) {
    throw std::overflow_error("KV mapping transaction size overflow");
  }
  return bytes_per_offset * offset_count;
}

} // namespace

BudgetObservation observe_physical_budget(const std::string &physical_device) {
  return observe_gpu_budget(physical_gpu_lock_path(physical_device) +
                            ".budget-v2");
}

// Global configurable page size
size_t kPageSize = 2 * 1024 * 1024; // Default 2MB

FTensorAllocator::Registry FTensorAllocator::g_registry_;
std::mutex FTensorAllocator::g_allocator_mutex_;
torch::stable::Device FTensorAllocator::g_device_(torch::headeronly::kCPU);
bool FTensorAllocator::g_contiguous_layout_ = false;
std::string FTensorAllocator::g_instance_name_;

static inline std::shared_ptr<Page>
make_shared_page(const torch::stable::Device &dev, page_id_t page_id,
                 size_t page_size = 0) {
  auto resolve_device_index = [](const torch::stable::Device &device) -> int {
    if (device.index() >= 0) {
      return device.index();
    }
    return gpu_vmm::current_device();
  };

  // Use the accelerator selected when building this extension.
  if (is_accelerator_device(dev)) {
    return std::make_shared<GPUPage>(page_id, resolve_device_index(dev),
                                     page_size);
  } else if (dev.is_cpu()) {
    return std::make_shared<CPUPage>(page_id, page_size);
  }
  ASSERT(false, "Unsupported device type.");
  return nullptr;
}

static inline size_t get_v_base_offset(const torch::stable::Tensor &tensor,
                                       size_t page_size) {
  size_t num_eles = tensor.numel() * tensor.element_size();
  ASSERT(num_eles % (2 * page_size) == 0,
         "Invalid tensor size: %zu, must be a multiple of 2 * page size %zu",
         num_eles, 2 * page_size);
  return num_eles / 2;
}

FTensorAllocator::FTensorAllocator(const torch::stable::Device &device,
                                   bool contiguous_layout)
    : dev_(device), page_size_(kPageSize), num_layers_(0), num_kv_buffers_(2),
      contiguous_layout_(contiguous_layout), unified_pool_(false),
      kv_tensor_size_per_layer_(0), physical_bytes_per_offset_(0) {
  if (is_accelerator_device(dev_)) {
    init_gpu_();
  }
}

void FTensorAllocator::Registry::clear() {
  if (groups.empty())
    return;
  // All groups share one device. If binding it fails, leave every group
  // intact so the caller can retry shutdown or reinitialization.
  const auto device = groups.begin()->second->bind_pool_device_();
  groups.clear();
}

FTensorAllocator::Registry::~Registry() noexcept {
  try {
    clear();
  } catch (const std::exception &error) {
    // At static teardown the runtime may already be gone. Do not unmap on
    // an unknown device or refund live handles. Leave them to process exit.
    std::fprintf(stderr, "kvcached: skipping final pool cleanup: %s\n",
                 error.what());
    for (auto &entry : groups)
      entry.second.release();
  }
}

FTensorAllocator::~FTensorAllocator() {
  std::lock_guard<std::mutex> lock(mtx_);
  std::optional<BudgetMutation> mutation;
  try {
    mutation.emplace(budget_);
  } catch (const std::exception &error) {
    // Accounting failure must not prevent native teardown. Page release keeps
    // its receipt charged when the ledger cannot be safely updated.
    LOGGER(ERROR, "KV teardown accounting unavailable: %s", error.what());
  }
  prepared_map_transactions_.clear();
  failed_map_cleanup_.clear();
  pending_unmap_.reset();
  finalized_unmap_transactions_.clear();
  finalized_unmap_order_.clear();
  // A failed restore can leave a mapped page owned outside its FTensor.
  // Return those owners before whole-tensor teardown confirms unmapping, so
  // their receipts are refunded only after both unmap and release succeed.
  for (auto &mapping : failed_unmap_retained_) {
    if (mapping.page)
      mapping.ftensor->failed_pages_.push_back(std::move(mapping.page));
  }
  failed_unmap_retained_.clear();
  ftensors_.clear();
  contiguous_kv_tensor_.reset();
  zero_page_.reset();
  failed_unmap_retained_.clear();
}

void FTensorAllocator::init(const std::string &dev_str, size_t page_size,
                            bool contiguous_layout,
                            const std::string &instance_name) {
  std::lock_guard<std::mutex> lock(g_allocator_mutex_);
  if (!g_registry_.groups.empty()) {
    LOGGER(ERROR, "FTensorAllocator has been initialized. Re-initializing...");
    g_registry_.clear();
  }

  // Set global page size if provided (0 means use default)
  if (page_size > 0) {
    // Validate that page_size is a multiple of 2MB
    size_t base_size = 2 * 1024 * 1024; // 2MB
    if (page_size % base_size != 0) {
      LOGGER(
          ERROR,
          "Invalid page size: %zu, must be a multiple of 2MB (2097152 bytes)",
          page_size);
      abort();
    }
    kPageSize = page_size;
  }

  torch::stable::Device device(dev_str);
  if (is_accelerator_device(device) && device.index() < 0) {
    device = torch::stable::Device(dev_str + ":" +
                                   std::to_string(gpu_vmm::current_device()));
  }
  g_device_ = device;
  g_contiguous_layout_ = contiguous_layout;
  const char *explicit_name = std::getenv("KVCACHED_IPC_NAME");
  g_instance_name_ = !instance_name.empty() ? instance_name
                     : explicit_name && *explicit_name
                         ? std::string(explicit_name)
                         : "kvcached_native_" + std::to_string(getpid());
  g_registry_.groups[0] =
      std::make_unique<FTensorAllocator>(device, contiguous_layout);
}

int FTensorAllocator::device_index() {
  std::lock_guard<std::mutex> lock(g_allocator_mutex_);
  return g_registry_.groups.empty() || !is_accelerator_device(g_device_)
             ? -1
             : g_device_.index();
}

FTensorAllocator *FTensorAllocator::find_allocator(int64_t group_id) {
  std::lock_guard<std::mutex> lock(g_allocator_mutex_);
  const auto &groups = g_registry_.groups;
  auto it = groups.find(group_id);
  return it == groups.end() ? nullptr : it->second.get();
}

FTensorAllocator *FTensorAllocator::global_allocator(int64_t group_id) {
  std::lock_guard<std::mutex> lock(g_allocator_mutex_);
  auto &groups = g_registry_.groups;
  auto it = groups.find(group_id);
  if (it == groups.end()) {
    // Lazily create a new allocator for this group,
    // using the device/layout from init().
#if defined(KVCACHED_USE_ASCEND)
    const gpu_vmm::PoolDeviceGuard device(
        is_accelerator_device(g_device_) ? g_device_.index() : -1);
#endif
    assert(!groups.empty() && "FTensorAllocator::init() must be called first");
    groups[group_id] =
        std::make_unique<FTensorAllocator>(g_device_, g_contiguous_layout_);
    groups[group_id]->group_id_ = group_id;
    return groups[group_id].get();
  }
  return it->second.get();
}

void FTensorAllocator::shutdown() {
  std::lock_guard<std::mutex> lock(g_allocator_mutex_);
  g_registry_.clear();
}

std::vector<torch::stable::Tensor> FTensorAllocator::create_kv_tensors(
    size_t size, torch::headeronly::ScalarType dtype,
    const std::string &dev_str, int64_t num_layers, int64_t num_kv_buffers,
    bool unified_pool, size_t page_size, bool per_layer) {
  std::lock_guard<std::mutex> lock(mtx_);

  const torch::stable::Device requested(dev_str);
  if (requested.type() != dev_.type() ||
      (requested.index() >= 0 && requested.index() != dev_.index())) {
    throw std::invalid_argument("KV tensor device does not match the pool");
  }
  if (!num_layers_ && zero_page_)
    throw StateConsistencyError(
        "KV initialization rollback failed; shut down the pool");
  const auto device = bind_pool_device_();

  const auto resolved_page_size = page_size == 0 ? page_size_ : page_size;
  if (resolved_page_size == 0 || resolved_page_size % (2 * 1024 * 1024) != 0) {
    throw std::invalid_argument(
        "KV page size must be a positive multiple of 2 MiB");
  }
  if (num_layers_ > 0 && resolved_page_size != page_size_) {
    throw std::logic_error(
        "Cannot change page size after KV tensors are created");
  }
  // Dense per-layer kernels cannot address the default token-interleaved
  // compound layout. Only this group's first reservation chooses its layout.
  const bool contiguous = g_contiguous_layout_ && !per_layer;
  if (num_layers_ > 0 && contiguous_layout_ != contiguous) {
    throw std::logic_error("Cannot change the layout of an allocated KV group");
  }
  if (num_layers <= 0 || num_kv_buffers <= 0 || !size) {
    throw std::invalid_argument(
        "size, num_layers and num_kv_buffers must be positive");
  }
  // A failed reservation must not change the defaults for the next attempt.
  size_t aligned_size = size;
  if (size % resolved_page_size != 0) {
    const auto padding = resolved_page_size - size % resolved_page_size;
    if (size > std::numeric_limits<size_t>::max() - padding)
      throw std::overflow_error("KV tensor alignment overflow");
    aligned_size += padding;
    LOGGER(WARNING, "Size %zu is not aligned to page size %zu, aligning to %zu",
           size, resolved_page_size, aligned_size);
  }
  // A repeat of the same reservation must not replace a live tensor or
  // deduct a second zero page from the physical budget.
  if (num_layers_) {
    if (num_layers != num_layers_ || num_kv_buffers != num_kv_buffers_ ||
        unified_pool != unified_pool_ ||
        aligned_size != kv_tensor_size_per_layer_ || kv_dtype_ != dtype)
      throw std::logic_error("Cannot change an allocated KV group's geometry");
    if (contiguous_layout_)
      return {contiguous_kv_tensor_->get_tensor()};
    return create_kv_tensors_per_layer_(kv_prefix, aligned_size, dtype,
                                        page_size_, num_layers);
  }
  const auto bytes_per_offset = checked_transaction_bytes(
      checked_transaction_bytes(resolved_page_size,
                                static_cast<size_t>(num_layers)),
      static_cast<size_t>(num_kv_buffers));

  const size_t zero_bytes = contiguous ? bytes_per_offset : resolved_page_size;
  auto allocate = [&] {
    zero_page_ = make_shared_page(dev_, ZERO_PAGE_ID, zero_bytes);
  };
  ensure_budget_locked_();
  if (budget_)
    budget_->allocate_zero_page(
        budget_slot_, zero_bytes, [this] { return sample_budget_capacity_(); },
        allocate);
  else
    allocate();

  // The calibration lease covers the budget reservation and zero-page
  // allocation. Mapping that handle at multiple addresses needs no lease.
  std::vector<torch::stable::Tensor> tensors;
  try {
    if (contiguous)
      tensors = create_kv_tensors_contiguous_(aligned_size, dtype, dev_str,
                                              num_layers, zero_bytes);
    else
      tensors = create_kv_tensors_per_layer_(kv_prefix, aligned_size, dtype,
                                             resolved_page_size, num_layers);
  } catch (...) {
    // Do not destroy the only record of a live reservation on a rollback
    // failure. Leave the group unpublished and retain it until shutdown.
    bool clean =
        !contiguous_kv_tensor_ || contiguous_kv_tensor_->release_virtual_mem_();
    for (auto &entry : ftensors_) {
      if (entry.second && !entry.second->release_virtual_mem_())
        clean = false;
    }
    if (!clean)
      std::throw_with_nested(
          StateConsistencyError("state_inconsistency: KV initialization "
                                "rollback failed; shut down the pool"));
    ftensors_.clear();
    contiguous_kv_tensor_.reset();
    zero_page_->release();
    zero_page_.reset();
    // A peer may have sampled the budget since allocation. Re-sample after
    // clean rollback instead of crediting a stale reservation twice.
    if (budget_) {
      try {
        budget_->recalibrate([this] { return sample_budget_capacity_(); },
                             /*wait=*/true);
      } catch (const std::exception &error) {
        LOGGER(WARNING, "KV budget refresh after rollback failed: %s",
               error.what());
      }
    }
    throw;
  }
  // num_layers_ is the readiness flag checked by the scheduler and map path.
  page_size_ = resolved_page_size;
  contiguous_layout_ = contiguous;
  physical_bytes_per_offset_ = bytes_per_offset;
  kv_tensor_size_per_layer_ = aligned_size;
  num_kv_buffers_ = num_kv_buffers;
  unified_pool_ = unified_pool;
  kv_dtype_ = dtype;
  num_layers_ = num_layers;
  return tensors;
}

GpuBudget::Headroom FTensorAllocator::sample_budget_capacity_() {
  PhysicalGrowthOperationStats stats;
  size_t driver_free = 0;
  validate_physical_capacity(resolve_device_index(dev_), 0, &stats,
                             &driver_free);
  const auto margin = stats.headroom_bytes;
  auto after_margin = [margin](uint64_t free) {
    const bool deficit = margin > free;
    const auto difference = deficit ? margin - free : free - margin;
    if (difference > static_cast<uint64_t>(INT64_MAX))
      throw std::overflow_error(
          "GPU capacity sample exceeds signed byte range");
    return deficit ? -static_cast<int64_t>(difference)
                   : static_cast<int64_t>(difference);
  };
  return {after_margin(stats.free_bytes), after_margin(driver_free)};
}

void FTensorAllocator::ensure_budget_locked_() {
  if (budget_ || !is_accelerator_device(dev_))
    return;
  auto budget = GpuBudget::connect(
      physical_gpu_lock_path(resolve_device_index(dev_)) + ".budget-v2",
      [this] { return sample_budget_capacity_(); });
  const auto slot = budget->register_pool(g_instance_name_, group_id_,
                                          startup_policy_from_env());
  budget_slot_ = slot;
  budget_ = std::move(budget);
}

BudgetSnapshot FTensorAllocator::physical_budget_state() {
  std::lock_guard<std::mutex> lock(mtx_);
  ensure_budget_locked_();
  return budget_ ? budget_->snapshot(budget_slot_) : BudgetSnapshot{};
}

std::optional<BudgetSnapshot>
FTensorAllocator::startup_physical_budget_state() {
  std::lock_guard<std::mutex> lock(mtx_);
  ensure_budget_locked_();
  BudgetSnapshot state;
  if (budget_ &&
      budget_->recalibrate([this] { return sample_budget_capacity_(); },
                           budget_slot_, &state))
    return state;
  return std::nullopt;
}

int64_t FTensorAllocator::available_physical_bytes() {
  std::lock_guard<std::mutex> lock(mtx_);
  ensure_budget_locked_();
  if (!budget_)
    return INT64_MAX;
  const auto state = budget_->snapshot(
      budget_slot_, [this] { return sample_budget_capacity_(); });
  // The same bound as grants: free memory above the watermark.
  const auto usable = state.budget_bytes > state.watermark_bytes
                          ? state.budget_bytes - state.watermark_bytes
                          : 0;
  return std::min(signed_headroom(usable, state.charged_bytes),
                  signed_headroom(state.instance_limit_bytes,
                                  state.instance_charged_bytes));
}

void FTensorAllocator::set_kv_demand(uint64_t bytes) {
  std::lock_guard<std::mutex> lock(mtx_);
  ensure_budget_locked_();
  if (budget_)
    budget_->set_demand(budget_slot_, bytes);
}

void FTensorAllocator::set_kv_reclaimable(uint64_t empty, uint64_t cache,
                                          uint64_t releasing) {
  std::lock_guard<std::mutex> lock(mtx_);
  ensure_budget_locked_();
  if (budget_)
    budget_->set_reclaimable(budget_slot_, empty, cache, releasing);
}

ReclaimPlan FTensorAllocator::kv_reclaim() {
  std::lock_guard<std::mutex> lock(mtx_);
  ensure_budget_locked_();
  return budget_ ? budget_->reclaim_plan(budget_slot_) : ReclaimPlan{};
}

std::string FTensorAllocator::set_instance_budget_limit(uint64_t bytes,
                                                        uint64_t revision) {
  std::lock_guard<std::mutex> lock(mtx_);
  ensure_budget_locked_();
  if (!budget_)
    throw std::runtime_error("physical budget requires a GPU allocator");
  return budget_->set_instance_limit(budget_slot_, bytes, revision);
}

InstanceControl FTensorAllocator::configure_instance_control(
    bool can_shrink, uint64_t expected_participants, uint64_t startup_pages,
    uint64_t minimum_pages, bool fixed_capacity) {
  std::lock_guard<std::mutex> lock(mtx_);
  if (num_layers_ <= 0 || physical_bytes_per_offset_ == 0)
    throw std::runtime_error(
        "KV tensors must be initialized before runtime control");
  ensure_budget_locked_();
  if (!budget_)
    throw std::runtime_error("instance control requires a GPU allocator");
  if (num_kv_buffers_ <= 0 ||
      startup_pages > kv_tensor_size_per_layer_ / num_kv_buffers_ / page_size_)
    throw std::runtime_error("startup pages exceed native KV tensor capacity");
  const auto state = budget_->control_state(budget_slot_);
  if (!state.ready) {
    budget_->configure_control_pool(
        budget_slot_,
        checked_transaction_bytes(startup_pages, physical_bytes_per_offset_),
        physical_bytes_per_offset_, can_shrink, expected_participants,
        minimum_pages);
    budget_->ready_control_pool(budget_slot_, fixed_capacity);
  } else if (state.can_shrink != can_shrink ||
             state.fixed_capacity != fixed_capacity ||
             state.minimum_bytes !=
                 checked_transaction_bytes(minimum_pages,
                                           physical_bytes_per_offset_) ||
             state.pool_capacity_bytes !=
                 checked_transaction_bytes(startup_pages,
                                           physical_bytes_per_offset_) ||
             state.expected_participants != expected_participants) {
    throw std::runtime_error("KV control capabilities are already frozen");
  }
  return budget_->control_state(budget_slot_);
}

InstanceControl FTensorAllocator::instance_control_state() {
  std::lock_guard<std::mutex> lock(mtx_);
  if (!budget_)
    throw std::runtime_error("KV instance control is not initialized");
  return budget_->control_state(budget_slot_);
}

bool FTensorAllocator::acknowledge_instance_control(uint64_t revision) {
  std::lock_guard<std::mutex> lock(mtx_);
  if (!budget_)
    return false;
  return budget_->acknowledge_control(budget_slot_, revision);
}

bool FTensorAllocator::set_instance_control_can_shrink(bool can_shrink) {
  std::lock_guard<std::mutex> lock(mtx_);
  if (!budget_)
    return false;
  return budget_->set_control_can_shrink(budget_slot_, can_shrink);
}

std::string FTensorAllocator::instance_control_path() {
  return physical_gpu_lock_path(resolve_device_index(dev_)) + ".budget-v2";
}

bool FTensorAllocator::recalibrate_physical_budget(bool wait) {
  std::lock_guard<std::mutex> lock(mtx_);
  ensure_budget_locked_();
  return budget_ && budget_->recalibrate(
                        [this] { return sample_budget_capacity_(); }, wait);
}

bool FTensorAllocator::kv_tensors_created() {
  std::lock_guard<std::mutex> lock(mtx_);
  return num_layers_ > 0;
}

size_t FTensorAllocator::kv_mapping_page_size() {
  std::lock_guard<std::mutex> lock(mtx_);
  if (num_layers_ <= 0 || physical_bytes_per_offset_ == 0)
    throw std::runtime_error("KV tensors must be initialized before mapping");
  return contiguous_layout_ ? physical_bytes_per_offset_ : page_size_;
}

bool FTensorAllocator::map_to_kv_tensors(const std::vector<offset_t> &offsets) {
  return map_to_kv_tensors_with_result(offsets).first;
}

std::pair<bool, std::vector<offset_t>>
FTensorAllocator::map_to_kv_tensors_with_result(
    const std::vector<offset_t> &offsets, bool bounded) {
  std::unique_lock<std::mutex> lock(mtx_);
  const auto device = bind_pool_device_();
  if (num_layers_ == 0) {
    LOGGER(ERROR, "try to map to KV tensors when KV tensors are not created");
    return {false, {}};
  }
  reject_if_unmap_pending_locked_("map KV tensors");
  reject_if_map_overlaps_locked_(offsets);

  std::vector<offset_t> newly_mapped_offsets;
  std::vector<std::pair<FTensor *, offset_t>> targets;
  std::unordered_set<offset_t> seen;
  for (auto offset : offsets) {
    if (!seen.insert(offset).second)
      continue;
    auto group = mapping_targets_({offset});
    size_t existing = 0;
    for (const auto &[tensor, target] : group)
      existing += tensor->is_mapped(target) ? 1 : 0;
    if (existing == group.size())
      continue;
    if (existing != 0)
      throw StateConsistencyError(
          "state_inconsistency: logical KV offset is only partially mapped: " +
          std::to_string(offset));
    newly_mapped_offsets.push_back(offset);
    targets.insert(targets.end(), group.begin(), group.end());
  }

  std::vector<ReservedMapping> reserved;
  try {
    reserve_targets_(targets, reserved, nullptr, false, bounded);
    map_reserved_targets_(reserved, nullptr);
  } catch (const std::exception &error) {
    const bool damaged = dynamic_cast<const StateConsistencyError *>(&error);
    try {
      release_reserved_locked_(reserved);
    } catch (const std::exception &cleanup) {
      for (auto &mapping : reserved) {
        if (mapping.page || mapping.attached || mapping.damaged)
          failed_map_cleanup_.push_back(std::move(mapping));
      }
      throw MapQuarantinedError(
          std::string("state_inconsistency: KV map failed: ") + error.what() +
          "; rollback failed: " + cleanup.what());
    }
    if (damaged)
      throw MapQuarantinedError(error.what());
    if (bounded && dynamic_cast<const PhysicalPageOutOfMemory *>(&error))
      throw std::runtime_error(std::string("capacity_exhausted: ") +
                               error.what());
    throw;
  }
  return {true, std::move(newly_mapped_offsets)};
}

std::vector<std::pair<FTensor *, offset_t>>
FTensorAllocator::mapping_targets_(const std::vector<offset_t> &offsets) {
  std::vector<std::pair<FTensor *, offset_t>> targets;

  if (contiguous_layout_) {
    // In contiguous layout, use the single contiguous tensor for mapping
    // Each offset maps a block that contains all layers
    auto ftensor = contiguous_kv_tensor_.get();
    auto tensor = ftensor->get_tensor();

    for (auto offset : offsets) {
      // Map K and V regions for this block (covers all layers)
      targets.emplace_back(ftensor, offset);
    }
  } else if (unified_pool_ || num_kv_buffers_ == 1) {
    // Single-buffer pool: K and V share a single block-interleaved FTensor per
    // layer. Each page id maps exactly one VMM page at pid * page_size.
    for (int64_t i = 0; i < num_layers_; i++) {
      auto kv_name = std::string(kv_prefix) + std::to_string(i);
      auto ftensor = ftensors_[kv_name].get();
      for (auto offset : offsets) {
        targets.emplace_back(ftensor, offset);
      }
    }
  } else {
    // Original per-layer mapping
    for (int64_t i = 0; i < num_layers_; i++) {
      auto kv_name = std::string(kv_prefix) + std::to_string(i);
      auto ftensor = ftensors_[kv_name].get();
      /**
       * NOTE: we assume the K tensor and the V tensor are stacked at the 1st
       * dim. This is used for calculating the offset of the V tensor.
       * FIXME: (YIFAN) we may support other KV cache layouts later.
       */
      auto tensor = ftensor->get_tensor();
      auto v_base_offset = get_v_base_offset(tensor, page_size_);
      for (auto offset : offsets) {
        auto koffset = offset;
        auto voffset = offset + v_base_offset;
        targets.emplace_back(ftensor, koffset);
        targets.emplace_back(ftensor, voffset);
      }
    }
  }
  return targets;
}

void FTensorAllocator::reserve_targets_(
    const std::vector<std::pair<FTensor *, offset_t>> &targets,
    std::vector<ReservedMapping> &reserved, PhysicalGrowthOperationStats *stats,
    bool adopt_existing_mappings, bool bounded) {
  reserved.reserve(targets.size());
  if (stats != nullptr) {
    stats->targets_count = static_cast<uint64_t>(targets.size());
  }

  std::chrono::steady_clock::time_point reserve_started;
  bool reserve_started_set = false;
  const auto admission_started = std::chrono::steady_clock::now();
  bool admission_finished = false;
  try {
    // Charge the complete batch once. CUDA allocation and mapping never hold
    // the process-shared accounting lock.
    std::unique_ptr<BudgetGrant> grant;
    size_t required_bytes = 0;
    for (const auto &[ftensor, offset] : targets) {
      if (adopt_existing_mappings && ftensor->is_mapped(offset)) {
        continue;
      }
      if (required_bytes >
          std::numeric_limits<size_t>::max() - ftensor->page_size_) {
        throw std::overflow_error("KV mapping transaction size overflow");
      }
      required_bytes += ftensor->page_size_;
    }
    if (is_accelerator_device(dev_) && required_bytes != 0) {
      ensure_budget_locked_();
      BudgetSnapshot state;
      auto record_admission = [&] {
        if (!stats)
          return;
        stats->required_bytes = required_bytes;
        stats->capacity_checks = 1;
        const auto usable = state.budget_bytes > state.watermark_bytes
                                ? state.budget_bytes - state.watermark_bytes
                                : 0;
        const auto gpu_available =
            usable > state.charged_bytes ? usable - state.charged_bytes : 0;
        const auto instance_available =
            state.instance_limit_bytes > state.instance_charged_bytes
                ? state.instance_limit_bytes - state.instance_charged_bytes
                : 0;
        stats->usable_bytes = std::min(gpu_available, instance_available);
      };
      try {
        grant = budget_->grant(
            budget_slot_, required_bytes, &state,
            [this] { return sample_budget_capacity_(); }, bounded);
      } catch (const std::runtime_error &error) {
        record_admission();
        if (std::string(error.what()).find("capacity_exhausted:") == 0 &&
            stats) {
          stats->capacity_rejections = 1;
          stats->shortfall_bytes = required_bytes > stats->usable_bytes
                                       ? required_bytes - stats->usable_bytes
                                       : 0;
        }
        throw;
      }
      record_admission();
    }
    if (stats != nullptr) {
      stats->admission_us = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - admission_started)
              .count());
    }
    admission_finished = true;
    reserve_started = std::chrono::steady_clock::now();
    reserve_started_set = true;
    for (const auto &[ftensor, offset] : targets) {
      if (adopt_existing_mappings && ftensor->is_mapped(offset)) {
        reserved.push_back(ReservedMapping{ftensor, offset, nullptr});
      } else {
        auto receipt = grant ? grant->take(ftensor->page_size_) : nullptr;
        std::unique_ptr<Page> page;
        try {
          page = ftensor->reserve_page(offset);
        } catch (...) {
          if (receipt)
            receipt->release();
          throw;
        }
        if (receipt)
          page->attach_budget(std::move(receipt));
        reserved.push_back(ReservedMapping{ftensor, offset, std::move(page)});
      }
    }
    if (grant) {
      std::vector<BudgetReceipt *> receipts;
      receipts.reserve(reserved.size());
      for (const auto &mapping : reserved)
        if (mapping.page)
          receipts.push_back(mapping.page->receipt());
      BudgetReceipt::set_resident(receipts, true);
      grant->finish();
    }
  } catch (const std::exception &error) {
    if (stats != nullptr && !admission_finished) {
      stats->admission_us = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - admission_started)
              .count());
    }
    if (stats != nullptr && reserve_started_set) {
      stats->reserve_us = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - reserve_started)
              .count());
    }
    throw;
  }
  if (stats != nullptr && reserve_started_set) {
    stats->reserve_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - reserve_started)
            .count());
  }
}

bool FTensorAllocator::map_reserved_targets_(
    std::vector<ReservedMapping> &reserved,
    PhysicalGrowthOperationStats *stats) {
  const auto map_started = std::chrono::steady_clock::now();
  try {
    for (auto &mapping : reserved) {
      if (mapping.page == nullptr) {
        if (!mapping.ftensor->is_mapped(mapping.offset)) {
          throw std::runtime_error("Adopted KV page is no longer mapped");
        }
        continue;
      }
      try {
        if (!mapping.ftensor->map_reserved(mapping.offset, mapping.page))
          throw std::runtime_error("Reserved KV page map returned false");
        mapping.attached = true;
      } catch (const StateConsistencyError &) {
        // FTensor retains the uncertain resource. Do not erase this transaction
        // or pretend that abort can safely make its credit available again.
        mapping.damaged = true;
        throw;
      }
    }
  } catch (const std::exception &error) {
    if (stats != nullptr) {
      stats->map_us = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - map_started)
              .count());
    }
    // The caller rolls back only this transaction's newly attached pages.
    // Preserve the native quarantine/state-consistency exception contract.
    throw;
  }
  if (stats != nullptr) {
    stats->map_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - map_started)
            .count());
  }
  return true;
}

std::pair<bool, PhysicalGrowthOperationStats>
FTensorAllocator::prepare_map_to_kv_tensors(
    const std::string &transaction_id, const std::vector<offset_t> &offsets) {
  std::unique_lock<std::mutex> lock(mtx_);
  const auto device = bind_pool_device_();
  PhysicalGrowthOperationStats stats;
  std::vector<offset_t> unique_offsets;
  std::unordered_set<offset_t> seen;
  for (auto offset : offsets) {
    if (seen.insert(offset).second) {
      unique_offsets.push_back(offset);
    }
  }
  stats.offsets_count = static_cast<uint64_t>(unique_offsets.size());
  if (transaction_id.empty() || num_layers_ == 0 || offsets.empty()) {
    return {false, stats};
  }
  reject_if_unmap_pending_locked_("prepare KV map");
  const auto existing = prepared_map_transactions_.find(transaction_id);
  if (existing != prepared_map_transactions_.end()) {
    if (!existing->second.ready) {
      throw StateConsistencyError("prepared map cleanup pending: " +
                                  transaction_id);
    }
    return {existing->second.offsets == unique_offsets, stats};
  }
  reject_if_map_overlaps_locked_(unique_offsets);

  // Own handles before reserving them, so even a failed cleanup has a stable
  // transaction owner. Only a fully reserved transaction may be committed.
  auto [entry, inserted] = prepared_map_transactions_.emplace(
      transaction_id, PreparedMapTransaction{unique_offsets, {}});
  (void)inserted;
  try {
    auto targets = mapping_targets_(unique_offsets);
    reserve_targets_(targets, entry->second.mappings, &stats, true);
    entry->second.ready = true;
    return {true, stats};
  } catch (const std::exception &error) {
    release_reserved_locked_(entry->second.mappings);
    prepared_map_transactions_.erase(entry);
    if (dynamic_cast<const StateConsistencyError *>(&error)) {
      throw;
    }
    if (stats.capacity_rejections == 0) {
      LOGGER(ERROR, "Failed to prepare physical KV pages: %s", error.what());
    }
    return {false, stats};
  }
}

std::pair<bool, PhysicalGrowthOperationStats>
FTensorAllocator::commit_prepared_map(const std::string &transaction_id) {
  std::unique_lock<std::mutex> lock(mtx_);
  const auto device = bind_pool_device_();
  PhysicalGrowthOperationStats stats;
  const auto found = prepared_map_transactions_.find(transaction_id);
  if (found == prepared_map_transactions_.end()) {
    return {false, stats};
  }
  if (!found->second.ready) {
    throw StateConsistencyError("prepared map cleanup pending: " +
                                transaction_id);
  }
  stats.offsets_count = static_cast<uint64_t>(found->second.offsets.size());
  stats.targets_count = static_cast<uint64_t>(found->second.mappings.size());
  found->second.ready = false;
  try {
    const bool success = map_reserved_targets_(found->second.mappings, &stats);
    prepared_map_transactions_.erase(found);
    return {success, stats};
  } catch (...) {
    // Undo newly attached pages as well as unused handles. Adopted pages are
    // never marked attached, so rollback preserves their previous ownership.
    // A cleanup failure retains the transaction for a later abort retry.
    release_reserved_locked_(found->second.mappings);
    prepared_map_transactions_.erase(found);
    throw;
  }
}

bool FTensorAllocator::abort_prepared_map(const std::string &transaction_id) {
  std::unique_lock<std::mutex> lock(mtx_);
  const auto device = bind_pool_device_();
  const auto found = prepared_map_transactions_.find(transaction_id);
  if (found == prepared_map_transactions_.end()) {
    return false;
  }
  found->second.ready = false;
  release_reserved_locked_(found->second.mappings);
  prepared_map_transactions_.erase(found);
  return true;
}

void FTensorAllocator::release_reserved_locked_(
    std::vector<ReservedMapping> &reserved) {
  BudgetMutation mutation(budget_);
  std::vector<BudgetReceipt *> receipts;
  receipts.reserve(reserved.size());
  for (const auto &mapping : reserved) {
    BudgetReceipt *receipt = nullptr;
    if (!mapping.damaged) {
      if (mapping.page)
        receipt = mapping.page->receipt();
      else if (mapping.attached) {
        const auto &pages = mapping.ftensor->mapping_;
        auto i = pages.find(mapping.offset / mapping.ftensor->page_size_);
        if (i != pages.end())
          receipt = i->second->receipt();
      }
    }
    receipts.push_back(receipt);
  }
  bool damaged = false;
  BudgetReceipt::release_batch(receipts, [&](size_t i, bool &release_started) {
    auto &mapping = reserved[i];
    if (mapping.damaged) {
      damaged = true;
      return;
    }
    if (mapping.attached) {
      if (!mapping.ftensor->unmap_retain_(mapping.offset, mapping.page))
        throw StateConsistencyError(
            "prepared map rollback lost an attached page");
      mapping.attached = false;
    }
    if (mapping.page) {
      release_started = true;
      mapping.page->release();
      mapping.page.reset();
    }
  });
  mutation.finish();
  if (damaged)
    throw StateConsistencyError("prepared map cleanup pending: uncertain VMM "
                                "mapping requires allocator teardown");
}

bool FTensorAllocator::has_prepared_map(
    const std::string &transaction_id) const {
  std::unique_lock<std::mutex> lock(mtx_);
  return prepared_map_transactions_.find(transaction_id) !=
         prepared_map_transactions_.end();
}

bool FTensorAllocator::unmap_from_kv_tensors(
    const std::vector<offset_t> &offsets) {
  std::unique_lock<std::mutex> lock(mtx_);
  const auto device = bind_pool_device_();
  if (num_layers_ == 0) {
    LOGGER(ERROR,
           "try to unmap from KV tensors when KV tensors are not created");
    return false;
  }
  reject_if_map_overlaps_locked_(offsets);

  reject_if_unmap_pending_locked_("unmap KV tensors");
  auto retained = unmap_retain_locked_(offsets);
  try {
    release_retained_locked_(retained);
  } catch (...) {
    for (auto &mapping : retained) {
      if (mapping.page) {
        failed_unmap_retained_.push_back(std::move(mapping));
      }
    }
    throw;
  }
  return true;
}

bool FTensorAllocator::prepare_unmap_from_kv_tensors(
    const std::vector<offset_t> &offsets, const std::string &transaction_id) {
  std::unique_lock<std::mutex> lock(mtx_);
  const auto device = bind_pool_device_();
  if (transaction_id.empty()) {
    throw std::invalid_argument("unmap transaction id must not be empty");
  }
  if (num_layers_ == 0) {
    LOGGER(ERROR, "try to prepare unmap when KV tensors are not created");
    return false;
  }
  reject_if_map_overlaps_locked_(offsets);
  if (pending_unmap_) {
    if (pending_unmap_->id == transaction_id) {
      return true;
    }
    throw std::runtime_error(
        "state_inconsistency: another unmap transaction is pending: " +
        pending_unmap_->id);
  }
  auto finalized = finalized_unmap_transactions_.find(transaction_id);
  if (finalized != finalized_unmap_transactions_.end()) {
    if (finalized->second == UnmapTransactionOutcome::COMMITTED) {
      return true;
    }
    throw std::runtime_error("unmap transaction was already aborted: " +
                             transaction_id);
  }

  pending_unmap_.emplace(
      PendingUnmapTransaction{transaction_id, unmap_retain_locked_(offsets)});
  return true;
}

bool FTensorAllocator::commit_unmap_from_kv_tensors(
    const std::string &transaction_id) {
  std::unique_lock<std::mutex> lock(mtx_);
  const auto device = bind_pool_device_();
  if (transaction_id.empty()) {
    throw std::invalid_argument("unmap transaction id must not be empty");
  }
  if (pending_unmap_ && pending_unmap_->id == transaction_id) {
    pending_unmap_->commit_started = true;
    release_retained_locked_(pending_unmap_->retained);
    remember_unmap_outcome_locked_(transaction_id,
                                   UnmapTransactionOutcome::COMMITTED);
    pending_unmap_.reset();
    return true;
  }
  if (pending_unmap_) {
    throw std::runtime_error("state_inconsistency: commit does not match "
                             "pending unmap transaction " +
                             pending_unmap_->id);
  }
  auto finalized = finalized_unmap_transactions_.find(transaction_id);
  if (finalized != finalized_unmap_transactions_.end() &&
      finalized->second == UnmapTransactionOutcome::COMMITTED) {
    return true;
  }
  if (finalized != finalized_unmap_transactions_.end()) {
    throw std::runtime_error("cannot commit an aborted unmap transaction: " +
                             transaction_id);
  }
  throw std::runtime_error("unknown unmap transaction: " + transaction_id);
}

bool FTensorAllocator::abort_unmap_from_kv_tensors(
    const std::string &transaction_id) {
  std::unique_lock<std::mutex> lock(mtx_);
  const auto device = bind_pool_device_();
  if (transaction_id.empty()) {
    throw std::invalid_argument("unmap transaction id must not be empty");
  }
  if (pending_unmap_ && pending_unmap_->id == transaction_id) {
    if (pending_unmap_->commit_started) {
      throw StateConsistencyError(
          "cannot abort an unmap after physical release started: " +
          transaction_id);
    }
    restore_retained_locked_(pending_unmap_->retained,
                             "distributed unmap aborted");
    pending_unmap_.reset();
    remember_unmap_outcome_locked_(transaction_id,
                                   UnmapTransactionOutcome::ABORTED);
    return true;
  }
  if (pending_unmap_) {
    throw std::runtime_error(
        "state_inconsistency: abort does not match pending unmap transaction " +
        pending_unmap_->id);
  }
  auto finalized = finalized_unmap_transactions_.find(transaction_id);
  if (finalized != finalized_unmap_transactions_.end()) {
    if (finalized->second == UnmapTransactionOutcome::ABORTED) {
      return true;
    }
    throw std::runtime_error("cannot abort a committed unmap transaction: " +
                             transaction_id);
  }

  remember_unmap_outcome_locked_(transaction_id,
                                 UnmapTransactionOutcome::ABORTED);
  return true;
}

std::vector<FTensorAllocator::RetainedMapping>
FTensorAllocator::unmap_retain_locked_(const std::vector<offset_t> &offsets) {
  std::vector<RetainedMapping> retained;
  try {
    for (auto logical_offset : offsets) {
      const auto targets = mapping_targets_({logical_offset});
      size_t existing = 0;
      for (const auto &[ftensor, offset] : targets) {
        existing += ftensor->is_mapped_(offset) ? 1 : 0;
      }
      if (existing == 0) {
        continue;
      }
      if (existing != targets.size()) {
        throw StateConsistencyError("state_inconsistency: logical KV offset is "
                                    "only partially mapped: " +
                                    std::to_string(logical_offset));
      }
      for (const auto &[ftensor, offset] : targets) {
        std::unique_ptr<Page> page;
        if (!ftensor->unmap_retain_(offset, page) || !page) {
          throw std::runtime_error("physical page unmap returned no page");
        }
        retained.push_back({ftensor, offset, std::move(page)});
      }
    }
  } catch (const std::exception &error) {
    restore_retained_locked_(retained, error.what());
    throw;
  }
  return retained;
}

void FTensorAllocator::restore_retained_locked_(
    std::vector<RetainedMapping> &retained, const std::string &original_error) {
  std::vector<std::string> rollback_errors;
  for (auto it = retained.rbegin(); it != retained.rend(); ++it) {
    if (!it->page) {
      continue;
    }
    try {
      if (!it->ftensor->restore_mapping_(it->offset, it->page)) {
        rollback_errors.emplace_back("offset " + std::to_string(it->offset) +
                                     " returned false");
      }
    } catch (const std::exception &rollback_error) {
      rollback_errors.emplace_back("offset " + std::to_string(it->offset) +
                                   ": " + rollback_error.what());
    }
  }
  if (!rollback_errors.empty()) {
    std::string message =
        "state_inconsistency: KV unmap failed: " + original_error +
        "; rollback failed: ";
    for (size_t i = 0; i < rollback_errors.size(); ++i) {
      if (i != 0) {
        message += "; ";
      }
      message += rollback_errors[i];
    }
    // Keep original handles alive when restoration cannot be confirmed.
    for (auto &mapping : retained) {
      if (mapping.page) {
        failed_unmap_retained_.push_back(std::move(mapping));
      }
    }
    throw StateConsistencyError(message);
  }
}

void FTensorAllocator::release_retained_locked_(
    std::vector<RetainedMapping> &retained) {
  BudgetMutation mutation(budget_);
  std::vector<BudgetReceipt *> receipts;
  receipts.reserve(retained.size());
  for (const auto &mapping : retained)
    receipts.push_back(mapping.page ? mapping.page->receipt() : nullptr);
  BudgetReceipt::release_batch(receipts, [&](size_t i, bool &release_started) {
    auto &mapping = retained[i];
    if (mapping.page) {
      // Keep failed handles owned, including across an idempotent commit retry.
      release_started = true;
      mapping.page->release();
      mapping.page.reset();
    }
  });
  mutation.finish();
}

void FTensorAllocator::remember_unmap_outcome_locked_(
    const std::string &transaction_id, UnmapTransactionOutcome outcome) {
  constexpr size_t max_finalized_transactions = 64;
  auto [it, inserted] =
      finalized_unmap_transactions_.insert_or_assign(transaction_id, outcome);
  (void)it;
  if (inserted) {
    finalized_unmap_order_.push_back(transaction_id);
  }
  while (finalized_unmap_order_.size() > max_finalized_transactions) {
    finalized_unmap_transactions_.erase(finalized_unmap_order_.front());
    finalized_unmap_order_.pop_front();
  }
}

void FTensorAllocator::reject_if_unmap_pending_locked_(
    const char *operation) const {
  if (pending_unmap_) {
    throw std::runtime_error(
        std::string("cannot ") + operation +
        " while unmap transaction is pending: " + pending_unmap_->id);
  }
}

void FTensorAllocator::reject_if_map_overlaps_locked_(
    const std::vector<offset_t> &offsets) const {
  for (const auto &[id, transaction] : prepared_map_transactions_) {
    for (auto offset : offsets) {
      if (std::find(transaction.offsets.begin(), transaction.offsets.end(),
                    offset) != transaction.offsets.end()) {
        throw std::runtime_error(
            "cannot modify a KV offset with a prepared map: " + id);
      }
    }
  }
}

std::string FTensorAllocator::get_anon_tensor_name_() {
  static constexpr std::string_view prefix = "anon_tensor_";
  static std::atomic<int> counter(0);
  return std::string(prefix) + std::to_string(counter++);
}

std::vector<torch::stable::Tensor>
FTensorAllocator::create_kv_tensors_per_layer_(
    std::string_view prefix, size_t size, torch::headeronly::ScalarType dtype,
    size_t page_size, int64_t num_layers) {
  std::vector<torch::stable::Tensor> ftensors;
  for (int64_t i = 0; i < num_layers; i++) {
    auto name = std::string(prefix) + std::to_string(i);
    auto tensor = create_ftensor_(size, dtype, page_size, name);
    ftensors.push_back(tensor);
  }
  return ftensors;
}

std::vector<torch::stable::Tensor>
FTensorAllocator::create_kv_tensors_contiguous_(
    size_t size, torch::headeronly::ScalarType dtype,
    const std::string &dev_str, int64_t num_layers, size_t compound_page_size) {
  // In contiguous layout, Python passes per-layer size, and we multiply by
  // num_layers to get total size
  size_t total_kv_size = checked_transaction_bytes(size, num_layers);

  // Create the single contiguous KV tensor (contains K and V for all layers)
  auto contiguous_name = std::string(kv_prefix) + "contiguous";
  contiguous_kv_tensor_ =
      std::make_unique<FTensor>(contiguous_name, total_kv_size, dtype, dev_,
                                zero_page_, compound_page_size);
  contiguous_kv_tensor_->initialize_();

  // Get the contiguous tensor
  auto contiguous_tensor = contiguous_kv_tensor_->get_tensor();
  return {contiguous_tensor};
}

/** this function is not thread-safe */
torch::stable::Tensor
FTensorAllocator::create_ftensor_(size_t size,
                                  torch::headeronly::ScalarType dtype,
                                  size_t page_size, std::string name) {
  if (name.empty())
    name = get_anon_tensor_name_();

  if (ftensors_.find(name) != ftensors_.end()) {
    auto tensor = ftensors_[name].get()->get_tensor();
    assert(static_cast<size_t>(tensor.numel()) * tensor.element_size() == size);
    assert(tensor.device() == dev_);
    return tensor;
  }

  // Create a new FTensor
  ftensors_[name] =
      std::make_unique<FTensor>(name, size, dtype, dev_, zero_page_, page_size);
  ftensors_[name]->initialize_();
  return ftensors_[name]->get_tensor();
}

void FTensorAllocator::init_gpu_() {
  CHECK_GPU(gpu_vmm::initialize_runtime());

  int dev_idx = dev_.index() >= 0 ? dev_.index() : gpu_vmm::current_device();
  CHECK_GPU(gpu_vmm::set_device(dev_idx));

  int supports_vmm = 0;
  CHECK_GPU(gpu_vmm::get_vmm_support(&supports_vmm, dev_idx));
  ASSERT(supports_vmm != 0,
         "VMM is not supported on %s device %d. kvcached requires GPU VMM "
         "support.",
         gpu_vmm::backend_name(), dev_idx);

  auto prop = gpu_vmm::make_pinned_device_allocation_prop(dev_idx);
  size_t chunk_sz = 0;
  CHECK_GPU(gpu_vmm::get_allocation_granularity(&chunk_sz, &prop));
  ASSERT(kPageSize % chunk_sz == 0,
         "Invalid page size: %lu must be a multiple of %s granularity %lu\n",
         kPageSize, gpu_vmm::backend_name(), chunk_sz);
}

} // namespace kvcached
