// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <exception>
#include <fcntl.h>
#include <sys/mman.h>
#include <vector>

#include <stdexcept>
#include <string>

#include <torch/csrc/stable/ops.h>

#include "constants.hpp"
#include "ftensor.hpp"
#include "gpu_utils.hpp"
#include "page.hpp"
#include "torch_utils.hpp"
#include "transaction_error.hpp"

namespace kvcached {

#if defined(KVCACHED_USE_ASCEND)
AtenTensorHandle ascend_from_blob(void *data, int64_t count, int dtype,
                                  int device_index);
#endif

namespace {

template <typename Status>
void throw_on_gpu_error(Status status, const char *operation) {
  if (!gpu_vmm::is_success(status)) {
    throw std::runtime_error(std::string(operation) + " failed in " +
                             gpu_vmm::backend_name() + ": " +
                             gpu_vmm::error_string(status));
  }
}

[[noreturn]] void throw_rollback_error(const char *operation,
                                       const std::string &original_error,
                                       const std::string &rollback_error) {
  throw StateConsistencyError(std::string("state_inconsistency: ") + operation +
                              " failed: " + original_error +
                              "; rollback failed: " + rollback_error);
}

} // namespace

static std::atomic<size_t> g_vaddr_allocated_offset = 0;

static inline int resolve_device_index(const torch::stable::Device &dev) {
  if (dev.index() >= 0) {
    return dev.index();
  }
  return gpu_vmm::current_device();
}

static inline generic_ptr_t alloc_virtual_mem(const torch::stable::Device &dev,
                                              size_t size) {
  size_t alignment_2mb = 2 * 1024 * 1024;
  ASSERT(size % alignment_2mb == 0,
         "alloc size not aligned."); // Ensure alignment.

  generic_ptr_t vaddr;
  size_t offset = g_vaddr_allocated_offset.fetch_add(size);
  if (is_accelerator_device(dev)) {
    CHECK_GPU(gpu_vmm::address_reserve(
        reinterpret_cast<void **>(&vaddr), size, alignment_2mb,
        reinterpret_cast<void *>(kStartAddr + offset)));
  } else if (dev.is_cpu()) {
    vaddr = mmap(reinterpret_cast<void *>(kStartAddr + offset), size,
                 PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (vaddr == MAP_FAILED)
      throw std::runtime_error("mmap failed");
  } else {
    throw std::invalid_argument("Unsupported KV tensor device");
  }
  return vaddr;
}

static inline std::unique_ptr<Page>
make_unique_page(const torch::stable::Device &dev, page_id_t page_id,
                 size_t page_size = 0) {
  if (is_accelerator_device(dev)) {
    return std::make_unique<GPUPage>(page_id, resolve_device_index(dev),
                                     page_size);
  } else if (dev.is_cpu()) {
    return std::make_unique<CPUPage>(page_id, page_size);
  }
  ASSERT(false, "Unsupported device type.");
  return nullptr;
}

FTensor::FTensor(const std::string &name, size_t size,
                 torch::headeronly::ScalarType dtype, torch::stable::Device dev,
                 std::shared_ptr<Page> zero_page, size_t page_size)
    : name_(name), vaddr_(nullptr), size_(size),
      page_size_(page_size > 0 ? page_size : kPageSize), dtype_(dtype),
      dev_(dev), zero_page_(zero_page) {
  if (!zero_page_ || !size_ || !page_size_ || size_ % page_size_ != 0)
    throw std::invalid_argument("Invalid KV tensor reservation or zero page");
  vaddr_ = alloc_virtual_mem(dev_, size_);
}

// The allocator owns the reservation before the first map. This lets it
// retry a failed rollback at shutdown, including a partially built layer.
void FTensor::initialize_() {
  for (; mapped_bytes_ < size_; mapped_bytes_ += page_size_) {
    try {
      if (!map_(zero_page_.get(), mapped_bytes_))
        throw std::runtime_error("initial zero page map returned false");
    } catch (const StateConsistencyError &) {
      // GPUPage::map could not undo its own mapping after access failed.
      mapped_bytes_ += page_size_;
      throw;
    }
  }

  const auto num_elems = static_cast<int64_t>(size_ / element_size(dtype_));
#if defined(KVCACHED_USE_ASCEND)
  if (is_accelerator_device(dev_)) {
    tensor_ = torch::stable::Tensor(
        ascend_from_blob(vaddr_, num_elems, static_cast<int>(dtype_),
                         resolve_device_index(dev_)));
    return;
  }
#endif
  std::vector<int64_t> sizes = {num_elems};
  std::vector<int64_t> strides = {1};
  tensor_ = torch::stable::from_blob(vaddr_, sizes, strides, dev_, dtype_);
}

bool FTensor::release_virtual_mem_(bool teardown) noexcept {
  if (!vaddr_)
    return true;
  if (dev_.is_cpu()) {
    if (munmap(vaddr_, size_) == 0) {
      vaddr_ = nullptr;
      return true;
    }
    LOGGER(ERROR, "munmap during FTensor cleanup failed");
    return false;
  }

  bool unmapped = true;
#if defined(KVCACHED_USE_ASCEND)
  // aclrtUnmapMem removes a single mapping. Retire the prefix backwards
  // so interrupted initialization cleanup can resume at exactly this page.
  for (; mapped_bytes_; mapped_bytes_ -= page_size_) {
    const size_t offset = mapped_bytes_ - page_size_;
    auto status =
        gpu_vmm::mem_unmap(static_cast<char *>(vaddr_) + offset, page_size_);
    if (!gpu_vmm::is_success(status)) {
      LOGGER(ERROR, "mem_unmap during FTensor cleanup at %zu failed: %s",
             offset, gpu_vmm::error_string(status));
      if (!teardown)
        return false;
      unmapped = false;
      continue;
    }
    auto entry = mapping_.find(offset / page_size_);
    if (entry != mapping_.end())
      entry->second->record_unmap();
  }
#else
  if (mapped_bytes_ != 0) {
    auto status = gpu_vmm::mem_unmap(vaddr_, mapped_bytes_);
    if (gpu_vmm::is_success(status)) {
      mapped_bytes_ = 0;
      for (auto &entry : mapping_)
        entry.second->record_unmap();
    } else {
      LOGGER(ERROR, "mem_unmap during FTensor cleanup failed: %s",
             gpu_vmm::error_string(status));
      if (!teardown)
        return false;
      unmapped = false;
    }
  }
#endif
  // Failed transaction pages may no longer have an entry in mapping_.
  if (unmapped) {
    for (auto &page : failed_pages_)
      page->record_unmap();
  }
  auto status = gpu_vmm::address_free(vaddr_, size_);
  if (!gpu_vmm::is_success(status)) {
    LOGGER(ERROR, "address_free during FTensor cleanup failed: %s",
           gpu_vmm::error_string(status));
    return false;
  }
  vaddr_ = nullptr;
  return unmapped;
}

FTensor::~FTensor() {
  release_virtual_mem_(/*teardown=*/true);
  if (is_accelerator_device(dev_)) {
    try {
      std::vector<Page *> pages;
      for (const auto &entry : mapping_)
        pages.push_back(entry.second.get());
      for (const auto &page : failed_pages_)
        pages.push_back(page.get());
      std::vector<BudgetReceipt *> receipts;
      receipts.reserve(pages.size());
      for (auto *page : pages)
        receipts.push_back(page->receipt());
      BudgetReceipt::release_batch(receipts, [&](size_t i, bool &started) {
        started = true;
        pages[i]->release();
      });
    } catch (const std::exception &error) {
      // Remaining page destructors retry individually.
      LOGGER(ERROR, "KV teardown release batch failed: %s", error.what());
    }
  }
  mapping_.clear(); // Free physical page handles after their mappings are gone.
  zero_page_.reset();
}

bool FTensor::map(offset_t offset) {
  validate_offset_(offset);
  assert(offset % page_size_ == 0); // Ensure alignment.

  page_id_t page_id = offset / page_size_;
  if (is_mapped_(offset)) {
    LOGGER(ERROR, "Page %ld is already mapped.", page_id);
    return false;
  }

  auto vaddr = reinterpret_cast<generic_ptr_t>(
      reinterpret_cast<uintptr_t>(vaddr_) + offset);
  if (is_accelerator_device(dev_)) {
    throw_on_gpu_error(gpu_vmm::mem_unmap(vaddr, page_size_),
                       "zero page unmap");
  }

  bool physical_page_mapped = false;
  std::unique_ptr<Page> page;
  try {
    page = make_unique_page(dev_, page_id, page_size_);
    if (!page->map(vaddr)) {
      throw std::runtime_error("physical page map returned false");
    }
    physical_page_mapped = true;
    mapping_.emplace(page_id, std::move(page));
  } catch (const std::exception &error) {
    std::string original_error = error.what();
    if (dynamic_cast<const StateConsistencyError *>(&error)) {
      if (page) {
        failed_pages_.push_back(std::move(page));
      }
      throw;
    }
    if (physical_page_mapped && is_accelerator_device(dev_)) {
      auto status = gpu_vmm::mem_unmap(vaddr, page_size_);
      if (!gpu_vmm::is_success(status)) {
        if (page) {
          failed_pages_.push_back(std::move(page));
        }
        throw_rollback_error("physical page map", original_error,
                             gpu_vmm::error_string(status));
      }
      page->record_unmap();
    }
    try {
      if (!map_(zero_page_.get(), offset)) {
        throw std::runtime_error("zero page map returned false");
      }
      if (page) {
        page->release();
      }
    } catch (const std::exception &rollback_error) {
      if (page) {
        failed_pages_.push_back(std::move(page));
      }
      throw_rollback_error("physical page map", original_error,
                           rollback_error.what());
    }
    throw std::runtime_error("physical page map failed: " + original_error);
  }
  return true;
}

bool FTensor::is_mapped(offset_t offset) const { return is_mapped_(offset); }

std::unique_ptr<Page> FTensor::reserve_page(offset_t offset) const {
  validate_offset_(offset);
  assert(offset % page_size_ == 0);
  if (is_mapped_(offset)) {
    throw std::runtime_error("page is already mapped");
  }
  return make_unique_page(dev_, offset / page_size_, page_size_);
}

bool FTensor::map_reserved(offset_t offset, std::unique_ptr<Page> &page) {
  validate_offset_(offset);
  assert(offset % page_size_ == 0);
  const page_id_t page_id = offset / page_size_;
  if (!page) {
    throw std::invalid_argument("reserved page must not be null");
  }
  if (is_mapped_(offset)) {
    LOGGER(ERROR, "Page %ld is already mapped.", page_id);
    return false;
  }

  auto vaddr = reinterpret_cast<generic_ptr_t>(
      reinterpret_cast<uintptr_t>(vaddr_) + offset);
  if (is_accelerator_device(dev_)) {
    throw_on_gpu_error(gpu_vmm::mem_unmap(vaddr, page_size_),
                       "zero page unmap");
  }

  bool physical_page_mapped = false;
  try {
    if (!page->map(vaddr)) {
      throw std::runtime_error("physical page map returned false");
    }
    physical_page_mapped = true;
    mapping_.emplace(page_id, std::move(page));
  } catch (const std::exception &error) {
    const std::string original_error = error.what();
    if (dynamic_cast<const StateConsistencyError *>(&error)) {
      if (page) {
        failed_pages_.push_back(std::move(page));
      }
      throw;
    }
    if (physical_page_mapped && is_accelerator_device(dev_)) {
      const auto status = gpu_vmm::mem_unmap(vaddr, page_size_);
      if (!gpu_vmm::is_success(status)) {
        if (page) {
          failed_pages_.push_back(std::move(page));
        }
        throw_rollback_error("reserved physical page map", original_error,
                             gpu_vmm::error_string(status));
      }
      page->record_unmap();
    }
    try {
      if (!map_(zero_page_.get(), offset)) {
        throw std::runtime_error("zero page map returned false");
      }
      if (page) {
        page->release();
      }
    } catch (const std::exception &rollback_error) {
      if (page) {
        failed_pages_.push_back(std::move(page));
      }
      throw_rollback_error("reserved physical page map", original_error,
                           rollback_error.what());
    }
    if (dynamic_cast<const PhysicalPageOutOfMemory *>(&error))
      throw;
    throw std::runtime_error("reserved physical page map failed: " +
                             original_error);
  }
  return true;
}

bool FTensor::unmap(offset_t offset) {
  std::unique_ptr<Page> retained_page;
  if (!unmap_retain_(offset, retained_page)) {
    return false;
  }
  try {
    retained_page->release();
  } catch (...) {
    failed_pages_.push_back(std::move(retained_page));
    throw;
  }
  return true;
}

bool FTensor::is_mapped_(offset_t offset) const {
  validate_offset_(offset);
  assert(offset % page_size_ == 0); // Ensure alignment.
  return mapping_.find(offset / page_size_) != mapping_.end();
}

bool FTensor::unmap_retain_(offset_t offset,
                            std::unique_ptr<Page> &retained_page) {
  validate_offset_(offset);
  assert(offset % page_size_ == 0); // Ensure alignment.
  retained_page.reset();

  page_id_t page_id = offset / page_size_;
  auto mapping = mapping_.find(page_id);
  if (mapping == mapping_.end()) {
    LOGGER(ERROR, "Page %ld is not mapped.", page_id);
    return false;
  }

  auto vaddr = reinterpret_cast<generic_ptr_t>(
      reinterpret_cast<uintptr_t>(vaddr_) + offset);
  if (is_accelerator_device(dev_)) {
    throw_on_gpu_error(gpu_vmm::mem_unmap(vaddr, page_size_),
                       "physical page unmap");
    mapping->second->record_unmap();
  }

  try {
    if (!map_(zero_page_.get(), offset)) {
      throw std::runtime_error("zero page map returned false");
    }
  } catch (const std::exception &error) {
    std::string original_error = error.what();
    try {
      if (!mapping->second->map(vaddr)) {
        throw std::runtime_error("physical page restore returned false");
      }
    } catch (const std::exception &rollback_error) {
      throw_rollback_error("physical page unmap", original_error,
                           rollback_error.what());
    }
    throw std::runtime_error("physical page unmap failed: " + original_error);
  }

  retained_page = std::move(mapping->second);
  mapping_.erase(mapping);
  return true;
}

bool FTensor::restore_mapping_(offset_t offset,
                               std::unique_ptr<Page> &retained_page) {
  validate_offset_(offset);
  assert(offset % page_size_ == 0); // Ensure alignment.
  if (!retained_page) {
    return true;
  }

  page_id_t page_id = offset / page_size_;
  if (mapping_.find(page_id) != mapping_.end()) {
    throw std::runtime_error(
        "state_inconsistency: cannot restore an already-mapped page");
  }

  auto vaddr = reinterpret_cast<generic_ptr_t>(
      reinterpret_cast<uintptr_t>(vaddr_) + offset);
  if (is_accelerator_device(dev_)) {
    throw_on_gpu_error(gpu_vmm::mem_unmap(vaddr, page_size_),
                       "rollback zero page unmap");
  }

  bool physical_page_mapped = false;
  try {
    if (!retained_page->map(vaddr)) {
      throw std::runtime_error("physical page restore returned false");
    }
    physical_page_mapped = true;
    mapping_.emplace(page_id, std::move(retained_page));
  } catch (const std::exception &error) {
    std::string original_error = error.what();
    if (physical_page_mapped && is_accelerator_device(dev_)) {
      auto status = gpu_vmm::mem_unmap(vaddr, page_size_);
      if (!gpu_vmm::is_success(status)) {
        throw_rollback_error("physical page restore", original_error,
                             gpu_vmm::error_string(status));
      }
      retained_page->record_unmap();
    }
    try {
      if (!map_(zero_page_.get(), offset)) {
        throw std::runtime_error("zero page restore returned false");
      }
    } catch (const std::exception &rollback_error) {
      throw_rollback_error("physical page restore", original_error,
                           rollback_error.what());
    }
    throw std::runtime_error("physical page restore failed: " + original_error);
  }
  return true;
}

bool FTensor::map_(Page *page, offset_t offset, bool set_access) {
  validate_offset_(offset);
  assert(offset % page_size_ == 0); // Ensure alignment.
  assert(page);
  auto vaddr =
      reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(vaddr_) + offset);
  return page->map(vaddr, set_access);
}

void FTensor::validate_offset_(offset_t offset) const {
  if (offset < 0 || static_cast<size_t>(offset) >= size_ ||
      page_size_ > size_ - static_cast<size_t>(offset)) {
    throw std::runtime_error(
        "KV tensor page offset is outside the reserved virtual address range");
  }
  if (static_cast<size_t>(offset) % page_size_ != 0) {
    throw std::runtime_error("KV tensor page offset is not page aligned");
  }
}

bool FTensor::set_access_(generic_ptr_t addr, size_t size) {
  if (!is_accelerator_device(dev_)) {
    return true;
  }
  auto access_desc =
      gpu_vmm::make_device_rw_access_desc(resolve_device_index(dev_));
  CHECK_GPU(gpu_vmm::set_access(addr, size, &access_desc, 1));
  return true;
}

} // namespace kvcached
