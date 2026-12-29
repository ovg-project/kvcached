// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <acl/acl.h>
#include <acl/error_codes/rt_error_codes.h>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace kvcached {
namespace gpu_vmm {

using status_t = aclError;
using allocation_handle_t = aclrtDrvMemHandle;
using allocation_prop_t = aclrtPhysicalMemProp;
using access_desc_t = aclrtMemAccessDesc;

inline const char *backend_name() { return "Ascend"; }
inline bool is_success(status_t status) { return status == ACL_SUCCESS; }
inline bool is_out_of_memory(status_t status) {
  // Only the runtime's explicit OOM is retryable. Invalid handles, addresses,
  // contexts and generic driver failures must propagate as errors.
  return status == ACL_ERROR_RT_MEMORY_ALLOCATION;
}

inline const char *error_string(status_t status) {
  // aclGetRecentErrMsg() is thread-local but may describe an older operation.
  // Always preserve the actual returned status instead.
  thread_local char message[64];
  std::snprintf(message, sizeof(message), "AscendCL error %d", status);
  return message;
}

inline void check(status_t status, const char *operation, const char *file,
                  unsigned line) {
  if (!is_success(status)) {
    throw std::runtime_error(std::string(file) + ':' + std::to_string(line) +
                             " " + operation +
                             " failed: " + error_string(status));
  }
}

inline status_t initialize_runtime() {
  const auto status = aclInit(nullptr);
  // torch_npu usually owns runtime initialization and finalization.
  return status == ACL_ERROR_REPEAT_INITIALIZE ? ACL_SUCCESS : status;
}

inline status_t set_device(int device) {
  // Lazy allocator construction can run in an explicit context on this NPU.
  int32_t current = -1;
  const auto status = aclrtGetDevice(&current);
  if (status == ACL_SUCCESS && current == device)
    return ACL_SUCCESS;
  if (status != ACL_SUCCESS && status != ACL_ERROR_RT_CONTEXT_NULL)
    return status;
  return aclrtSetDevice(device);
}
inline int current_device() {
  int32_t device = -1;
  check(aclrtGetDevice(&device), "aclrtGetDevice", __FILE__, __LINE__);
  return device;
}

// Mapping, access validation and rollback must happen on the same device.
// Bind once per pool operation, never once per page. Preserve explicit caller
// contexts and avoid re-selecting an already current default context.
class PoolDeviceGuard {
public:
  explicit PoolDeviceGuard(int target) {
    if (target < 0)
      return;
    auto status = aclrtGetDevice(&previous_);
    if (status == ACL_ERROR_RT_CONTEXT_NULL) {
      previous_ = -1;
    } else {
      check(status, "aclrtGetDevice", __FILE__, __LINE__);
      if (previous_ == target)
        return;
      status = aclrtGetCurrentContext(&context_);
      if (status != ACL_ERROR_RT_CONTEXT_NULL)
        check(status, "aclrtGetCurrentContext", __FILE__, __LINE__);
    }
    check(aclrtSetDevice(target), "aclrtSetDevice", __FILE__, __LINE__);
    restore_ = previous_ >= 0;
  }
  PoolDeviceGuard(const PoolDeviceGuard &) = delete;
  PoolDeviceGuard &operator=(const PoolDeviceGuard &) = delete;
  ~PoolDeviceGuard() noexcept {
    if (!restore_)
      return;
    const auto status =
        context_ ? aclrtSetCurrentContext(context_) : aclrtSetDevice(previous_);
    if (!is_success(status)) {
      std::fprintf(stderr, "Cannot restore caller's Ascend context: %d\n",
                   status);
      std::terminate();
    }
  }

private:
  int32_t previous_ = -1;
  aclrtContext context_ = nullptr;
  bool restore_ = false;
};

// Include the physical ID so two Ascend 950DT devices remain distinct
// even if they report the same UUID. Process-visible indices can change
// with ASCEND_RT_VISIBLE_DEVICES.
inline status_t device_get_pci_bus_id(char *identifier, int length,
                                      int device) {
  aclrtUuid uuid{};
  constexpr size_t prefix_length = 7 + 2 * sizeof(uuid.bytes);
  if (!identifier || length <= static_cast<int>(prefix_length))
    return ACL_ERROR_INVALID_PARAM;
  const auto status = aclrtDeviceGetUuid(device, &uuid);
  if (!is_success(status))
    return status;
  int32_t physical_device = -1;
  const auto physical_status =
      aclrtGetPhyDevIdByUserDevId(device, &physical_device);
  if (!is_success(physical_status))
    return physical_status;
  if (physical_device < 0)
    return ACL_ERROR_INVALID_PARAM;
  std::snprintf(identifier, length, "ascend-");
  for (size_t i = 0; i < sizeof(uuid.bytes); ++i)
    std::snprintf(identifier + 7 + 2 * i, length - 7 - 2 * i, "%02x",
                  static_cast<unsigned char>(uuid.bytes[i]));
  const auto suffix_length =
      std::snprintf(identifier + prefix_length, length - prefix_length, "-p%d",
                    physical_device);
  if (suffix_length < 0 ||
      static_cast<size_t>(suffix_length) >= length - prefix_length)
    return ACL_ERROR_INVALID_PARAM;
  return ACL_SUCCESS;
}

inline status_t mem_get_info(size_t *free_bytes, size_t *total_bytes) {
  return aclrtGetMemInfo(ACL_HBM_MEM, free_bytes, total_bytes);
}
inline status_t device_is_integrated(int *integrated, int /*device*/) {
  *integrated = 0;
  return ACL_SUCCESS;
}
inline status_t device_synchronize() { return aclrtSynchronizeDevice(); }

inline allocation_prop_t make_pinned_device_allocation_prop(int device) {
  allocation_prop_t prop{};
  prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
  prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
  prop.memAttr = ACL_HBM_MEM_HUGE;
  prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  return prop;
}
inline access_desc_t make_device_rw_access_desc(int device) {
  access_desc_t desc{};
  desc.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
  desc.location.id = device;
  desc.flags = ACL_RT_MEM_ACCESS_FLAGS_READWRITE;
  return desc;
}
inline status_t get_allocation_granularity(size_t *granularity,
                                           const allocation_prop_t *prop) {
  auto copy = *prop;
  return aclrtMemGetAllocationGranularity(
      &copy, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, granularity);
}
inline status_t get_vmm_support(int *supported, int device) {
  auto prop = make_pinned_device_allocation_prop(device);
  size_t granularity = 0;
  const auto status = get_allocation_granularity(&granularity, &prop);
  *supported = is_success(status) && granularity != 0;
  return status;
}
inline status_t mem_create(allocation_handle_t *handle, size_t size,
                           const allocation_prop_t *prop) {
  return aclrtMallocPhysical(handle, size, prop, 0);
}
inline status_t mem_release(allocation_handle_t handle) {
  return aclrtFreePhysical(handle);
}
inline status_t address_reserve(void **ptr, size_t size, size_t alignment,
                                void * /*preferred_addr*/ = nullptr) {
  // Let the runtime choose the address and alignment. The CUDA address
  // hint is unnecessary because workers coordinate offsets.
  auto prop = make_pinned_device_allocation_prop(current_device());
  size_t granularity = 0;
  const auto status = get_allocation_granularity(&granularity, &prop);
  if (!is_success(status))
    return status;
  if (alignment != 0 && granularity % alignment != 0)
    return ACL_ERROR_INVALID_PARAM;
  return aclrtReserveMemAddress(ptr, size, 0, nullptr, 0);
}
inline status_t address_free(void *ptr, size_t /*size*/) {
  return aclrtReleaseMemAddress(ptr);
}
inline status_t mem_map(void *ptr, size_t size, size_t offset,
                        allocation_handle_t handle) {
  return aclrtMapMem(ptr, size, offset, handle, 0);
}
// aclrtUnmapMem removes the whole mapping at ptr. Callers must pass the
// original mapping boundary, not an arbitrary CUDA-style subrange.
inline status_t mem_unmap(void *ptr, size_t /*size*/) {
  return aclrtUnmapMem(ptr);
}
inline status_t set_access(void * /*ptr*/, size_t /*size*/,
                           const access_desc_t *desc, size_t count) {
  // Check that the request is for local read/write access. We rely on
  // the local mapping and do not configure peer access.
  int32_t current = -1;
  const auto status = aclrtGetDevice(&current);
  if (!is_success(status))
    return status; // GPUPage::map owns rollback after mem_map succeeds.
  if (current < 0 || !desc || count != 1 ||
      desc[0].location.type != ACL_MEM_LOCATION_TYPE_DEVICE ||
      desc[0].location.id != static_cast<uint32_t>(current) ||
      desc[0].flags != ACL_RT_MEM_ACCESS_FLAGS_READWRITE)
    return ACL_ERROR_INVALID_PARAM;
  return ACL_SUCCESS;
}

} // namespace gpu_vmm
} // namespace kvcached
