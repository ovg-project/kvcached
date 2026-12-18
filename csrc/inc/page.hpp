// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <stdexcept>

#include "constants.hpp"
#include "gpu_budget.hpp"
#include "gpu_vmm.hpp"

namespace kvcached {

class Page {
public:
  virtual ~Page() = default;
  virtual bool map(void *vaddr, bool set_access = true) = 0;
  virtual void release() {}
  virtual void record_unmap() {}
  virtual BudgetReceipt *receipt() const { return nullptr; }
  virtual void attach_budget(std::unique_ptr<BudgetReceipt>) {
    throw std::logic_error("budget receipts require a GPU page");
  }
  // unmap() is left for the caller to implement.
};

class GPUPage : public Page {
public:
  GPUPage(page_id_t page_id, int dev_idx, size_t page_size = 0);
  ~GPUPage();
  void release() override;
  void record_unmap() override;
  BudgetReceipt *receipt() const override { return budget_receipt_.get(); }
  void attach_budget(std::unique_ptr<BudgetReceipt> receipt) override;

  bool map(void *vaddr, bool set_access = true);

private:
  page_id_t page_id_;
  int dev_idx_;
  size_t page_size_;
  gpu_vmm::allocation_handle_t handle_;
  bool released_ = false;
  size_t mappings_ = 0;
  std::unique_ptr<BudgetReceipt> budget_receipt_;
};

class CPUPage : public Page {
public:
  CPUPage(page_id_t page_id, size_t page_size = 0);
  ~CPUPage();

  bool map(void *vaddr, bool set_access = true);

private:
  page_id_t page_id_;
  size_t page_size_;
  generic_ptr_t mapped_addr_;
};

} // namespace kvcached
