// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

// Test-only preload library. Inject the configured failures on the calling
// thread and forward all other calls to the real driver.
#include <acl/acl.h>
#include <acl/error_codes/rt_error_codes.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

namespace {
struct Fault {
  int alloc_at, map_at, unmap_at, release_at;
  aclError status;
  int hits, attempts, unmaps, releases, allocations, frees;
  size_t sampled_free;
};
thread_local Fault fault{};
thread_local bool fail_device_query = false;

template <typename Fn> Fn original(const char *name) {
  // torch_npu can load libascendcl locally, outside RTLD_NEXT's scope.
  static void *driver = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
  auto *symbol = driver ? dlsym(driver, name) : nullptr;
  if (!symbol) {
    std::fprintf(stderr, "Cannot resolve AscendCL test symbol %s\n", name);
    std::abort();
  }
  return reinterpret_cast<Fn>(symbol);
}
} // namespace

extern "C" int kvcached_ascend_arm(int alloc_at, int map_at, int oom) {
  fault = {};
  fault.alloc_at = alloc_at;
  fault.map_at = map_at;
  fault.status = oom ? ACL_ERROR_RT_MEMORY_ALLOCATION : ACL_ERROR_INVALID_PARAM;
  return fault.status;
}
extern "C" int kvcached_ascend_hits() { return fault.hits; }
extern "C" void kvcached_ascend_fail_device(int enabled) {
  fail_device_query = enabled != 0;
}
extern "C" void kvcached_ascend_fail_release(int at) { fault.release_at = at; }
extern "C" void kvcached_ascend_fail_unmap(int at) { fault.unmap_at = at; }
extern "C" int kvcached_ascend_attempts() { return fault.attempts; }
extern "C" int kvcached_ascend_unmaps() { return fault.unmaps; }
extern "C" int kvcached_ascend_releases() { return fault.releases; }
extern "C" int kvcached_ascend_allocations() { return fault.allocations; }
extern "C" int kvcached_ascend_frees() { return fault.frees; }
extern "C" size_t kvcached_ascend_sampled_free() { return fault.sampled_free; }

extern "C" aclError aclrtGetDevice(int32_t *device) {
  // Leave unrelated torch_npu calls alone, including interpreter shutdown.
  Dl_info owner{};
  if (fail_device_query && dladdr(__builtin_return_address(0), &owner) &&
      owner.dli_fname && std::strstr(owner.dli_fname, "kvcached/_C")) {
    ++fault.hits;
    return ACL_ERROR_INVALID_PARAM;
  }
  static auto fn = original<decltype(&aclrtGetDevice)>("aclrtGetDevice");
  return fn(device);
}

extern "C" aclError aclrtGetMemInfo(aclrtMemAttr attr, size_t *available,
                                    size_t *total) {
  static auto fn = original<decltype(&aclrtGetMemInfo)>("aclrtGetMemInfo");
  const auto status = fn(attr, available, total);
  if (status == ACL_SUCCESS && attr == ACL_HBM_MEM)
    fault.sampled_free = *available;
  return status;
}

extern "C" aclError aclrtMallocPhysical(aclrtDrvMemHandle *handle, size_t size,
                                        const aclrtPhysicalMemProp *prop,
                                        uint64_t flags) {
  if (fault.alloc_at > 0 && --fault.alloc_at == 0) {
    ++fault.hits;
    return fault.status;
  }
  static auto fn =
      original<decltype(&aclrtMallocPhysical)>("aclrtMallocPhysical");
  const auto status = fn(handle, size, prop, flags);
  if (status == ACL_SUCCESS)
    ++fault.allocations;
  return status;
}

extern "C" aclError aclrtMapMem(void *ptr, size_t size, size_t offset,
                                aclrtDrvMemHandle handle, uint64_t flags) {
  if (fault.map_at > 0 && --fault.map_at == 0) {
    ++fault.hits;
    return fault.status;
  }
  static auto fn = original<decltype(&aclrtMapMem)>("aclrtMapMem");
  return fn(ptr, size, offset, handle, flags);
}

extern "C" aclError aclrtFreePhysical(aclrtDrvMemHandle handle) {
  if (fault.release_at > 0 && --fault.release_at == 0) {
    ++fault.hits;
    return ACL_ERROR_INVALID_PARAM;
  }
  static auto fn = original<decltype(&aclrtFreePhysical)>("aclrtFreePhysical");
  const auto status = fn(handle);
  if (status == ACL_SUCCESS)
    ++fault.frees;
  return status;
}

extern "C" aclError aclrtUnmapMem(void *ptr) {
  ++fault.attempts;
  if (fault.unmap_at > 0 && --fault.unmap_at == 0) {
    ++fault.hits;
    return ACL_ERROR_INVALID_PARAM;
  }
  static auto fn = original<decltype(&aclrtUnmapMem)>("aclrtUnmapMem");
  const auto status = fn(ptr);
  if (status == ACL_SUCCESS)
    ++fault.unmaps;
  return status;
}

extern "C" aclError aclrtReleaseMemAddress(void *ptr) {
  static auto fn =
      original<decltype(&aclrtReleaseMemAddress)>("aclrtReleaseMemAddress");
  const auto status = fn(ptr);
  if (status == ACL_SUCCESS)
    ++fault.releases;
  return status;
}
