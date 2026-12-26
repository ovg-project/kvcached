// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "constants.hpp"
#include "page.hpp"
#include "torch_utils.hpp"

namespace kvcached {

/* NOTE: FTensorAllocator is thread-safe but FTensor is not. */
class KVCACHED_HIDDEN FTensor {
public:
  FTensor(const std::string &name, size_t size,
          torch::headeronly::ScalarType dtype, torch::stable::Device dev,
          std::shared_ptr<Page> zero_page, size_t page_size = 0);
  ~FTensor();
  bool map(offset_t offset);
  bool is_mapped(offset_t offset) const;
  std::unique_ptr<Page> reserve_page(offset_t offset) const;
  bool map_reserved(offset_t offset, std::unique_ptr<Page> &page);
  bool unmap(offset_t offset);

  inline torch::stable::Tensor get_tensor() noexcept { return tensor_; }

private:
  friend class FTensorAllocator;

  bool is_mapped_(offset_t offset) const;
  bool unmap_retain_(offset_t offset, std::unique_ptr<Page> &retained_page);
  bool restore_mapping_(offset_t offset, std::unique_ptr<Page> &retained_page);
  bool map_(Page *page, offset_t offset, bool set_access = true);
  void validate_offset_(offset_t offset) const;
  bool set_access_(generic_ptr_t addr, size_t size);
  void initialize_();
  bool release_virtual_mem_(bool teardown = false) noexcept;

  std::string name_;
  generic_ptr_t vaddr_;
  size_t size_;
  size_t mapped_bytes_ = 0;
  size_t page_size_;
  torch::headeronly::ScalarType dtype_;
  torch::stable::Device dev_;
  std::shared_ptr<Page> zero_page_;

  torch::stable::Tensor tensor_;
  std::unordered_map<page_id_t, std::unique_ptr<Page>> mapping_;
  std::vector<std::unique_ptr<Page>> failed_pages_;
};

} // namespace kvcached
