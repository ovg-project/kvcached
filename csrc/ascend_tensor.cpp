// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#if defined(KVCACHED_USE_ASCEND)
// The generic stable from_blob does not initialize NPUStorageImpl/StorageDesc.
// Keep the dependency on matching PyTorch and torch_npu versions in this TU.
#ifdef TORCH_STABLE_ONLY
#undef TORCH_STABLE_ONLY
#endif
#ifdef TORCH_TARGET_VERSION
#undef TORCH_TARGET_VERSION
#endif

#include <utility>

#include <ATen/ATen.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch_npu/csrc/aten/common/from_blob.h>

namespace kvcached {

AtenTensorHandle ascend_from_blob(void *data, int64_t count, int dtype,
                                  int device_index) {
  const auto device = c10::Device(c10::DeviceType::PrivateUse1,
                                  static_cast<c10::DeviceIndex>(device_index));
  auto options = at::TensorOptions()
                     .dtype(static_cast<at::ScalarType>(dtype))
                     .device(device);
  auto tensor = at_npu::native::from_blob(data, {count}, {1}, int64_t{0},
                                          options, device);
  // Follow the AOTI C shim's ownership convention. The stable wrapper deletes
  // the Tensor object, while FTensor continues to own its external storage.
  return reinterpret_cast<AtenTensorHandle>(new at::Tensor(std::move(tensor)));
}

} // namespace kvcached
#endif
