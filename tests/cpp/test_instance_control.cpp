// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0
#include "gpu_budget.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <fcntl.h>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <sys/file.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace kvcached;

void test_running_reclaim_policy(const std::string &directory) {
  const auto ledger = directory + "/running-reclaim";
  auto budget = GpuBudget::connect(ledger, [] { return 64; });
  const auto low = budget->register_pool("low", 0);
  const auto low_sibling = budget->register_pool("low", 1);
  const auto mid = budget->register_pool("mid", 0, InstancePolicy{0, 1, 0});
  const auto high = budget->register_pool("high", 0, InstancePolicy{0, 2, 0});
  for (const auto slot : {low, low_sibling, mid, high}) {
    budget->configure_control_pool(slot, slot == high ? 64 : 32, 4, true,
                                   slot == low || slot == low_sibling ? 2 : 1);
    budget->ready_control_pool(slot);
  }
  std::vector<std::unique_ptr<BudgetReceipt>> held;
  for (const auto slot : {low, low_sibling, mid}) {
    auto grant = budget->grant(slot, 16);
    held.push_back(grant->take(16));
    grant->finish();
  }

  auto writer = GpuBudget::open_control(ledger);
  const auto initial = writer->query_control("low");
  const auto generation = initial.generation;
  assert(initial.allow_running_reclaim);
  const auto limit = writer->publish_control("low", 64, generation);
  assert(limit.status == "accepted");
  budget->set_demand(high, 48);

  ControlUpdate enable, disable;
  enable.allow_running_reclaim = true;
  disable.allow_running_reclaim = false;
  for (bool detailed : {false, true}) {
    if (detailed) {
      assert(writer->post_pool_reclaimable(
          "low", generation,
          {{low, budget->control_state(low).pool_owner, 4, 4, 0},
           {low_sibling, budget->control_state(low_sibling).pool_owner, 0, 4,
            0}}));
    } else {
      budget->set_reclaimable(low, 4, 8, 0);
    }
    // With 16 bytes free, high needs 32 back. Low can supply 12 idle bytes.
    assert(budget->reclaim_plan(low).running_bytes == 20);
    assert(budget->reclaim_plan(mid).running_bytes == 0);

    const auto protected_state =
        writer->publish_control("low", disable, generation);
    assert(protected_state.status == "accepted");
    assert(!protected_state.allow_running_reclaim);
    assert(!writer->observe_control("low").allow_running_reclaim);
    assert(!budget->control_state(low_sibling).allow_running_reclaim);
    assert(protected_state.limit_revision == limit.revision);
    assert(budget->control_state(low).pool_target_bytes == 32);
    const auto low_plan = budget->reclaim_plan(low);
    assert(low_plan.empty_bytes == 4 && low_plan.cache_bytes == 8);
    assert(low_plan.running_bytes == 0);
    assert(budget->reclaim_plan(mid).running_bytes == 16);

    const auto revision = protected_state.revision;
    assert(
        writer->publish_control("low", disable, generation, revision).status ==
        "idempotent");
    assert(
        writer->publish_control("low", enable, generation, revision).status ==
        "conflict");
    assert(writer->publish_control("low", enable, generation + 1).status ==
           "instance_changed");
    assert(writer->publish_control("low", enable, generation).status ==
           "accepted");
    assert(
        writer->publish_control("low", disable, generation, revision).status ==
        "stale");
    assert(writer->query_control("low").allow_running_reclaim);
  }
  assert(budget->acknowledge_control(low, limit.revision));
  assert(budget->acknowledge_control(low_sibling, limit.revision));
  assert(writer->query_control("low").convergence == "converged");
  held.clear();
  writer.reset();
  budget.reset();
  unlink(ledger.c_str());
}


void test_mixed_shrinkable_pools(const std::string &directory) {
  {
    // Reclaim plan (non-detailed, matching SGLang speculative decoding):
    // target pool can shrink, draft pool cannot. Only target bytes are offered.
    const auto ledger = directory + "/mixed-reclaim";
    auto budget = GpuBudget::connect(ledger, [] { return 2538; });
    auto target = budget->register_pool("low", 0, InstancePolicy{0, 0, 0});
    auto draft = budget->register_pool("low", 1);
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 10, 0});
    budget->configure_control_pool(target, 4000, 4, true, 2);
    budget->configure_control_pool(draft, 1000, 4, false, 2);
    budget->configure_control_pool(high, 2000, 4, true, 1);
    for (auto slot : {target, draft, high})
      budget->ready_control_pool(slot);
    auto gt = budget->grant(target, 1760);
    auto rt = gt->take(1760);
    gt->finish();
    auto gd = budget->grant(draft, 704);
    auto rd = gd->take(704);
    gd->finish();
    budget->set_reclaimable(target, 0, 1344, 0);
    budget->set_demand(high, 448);
    auto plan = budget->reclaim_plan(target);
    assert(plan.total() == 374 && plan.cache_bytes == 374);
    assert(plan.empty_bytes == 0 && plan.running_bytes == 0);
    assert(plan.limit_bytes == 1760);
    // Even under running reclaim pressure, draft pool bytes stay protected.
    budget->set_reclaimable(target, 0, 100, 0);
    budget->set_demand(high, 2500);
    plan = budget->reclaim_plan(target);
    assert(plan.cache_bytes == 100 && plan.running_bytes == 1660);
    assert(plan.limit_bytes == 1760);
    // Instance floor still caps reclaim across total held bytes.
    auto writer = GpuBudget::open_control(ledger);
    const auto gen = writer->query_control("low").generation;
    ControlUpdate floor;
    floor.min_bytes = 1200;
    assert(writer->publish_control("low", floor, gen).status == "accepted");
    plan = budget->reclaim_plan(target);
    assert(plan.limit_bytes == 1264 && plan.cache_bytes == 100 &&
           plan.running_bytes == 1164);
    floor.min_bytes = 400;
    assert(writer->publish_control("low", floor, gen).status == "accepted");
    plan = budget->reclaim_plan(target);
    assert(plan.limit_bytes == 1760 && plan.total() == 1760);
    // Requester with mixed pools only counts its shrinkable pool's cache.
    budget->set_demand(high, 0);
    floor.min_bytes = 0;
    floor.priority = 10;
    assert(writer->publish_control("low", floor, gen).status == "accepted");
    auto other = budget->register_pool("other", 0, InstancePolicy{0, 0, 0});
    budget->configure_control_pool(other, 2000, 4, true, 1);
    budget->ready_control_pool(other);
    auto go = budget->grant(other, 74);
    auto ro = go->take(74);
    go->finish();
    budget->set_reclaimable(other, 0, 0, 0);
    budget->set_reclaimable(target, 0, 2000, 0);
    budget->set_demand(target, 1760);
    assert(budget->reclaim_plan(other).running_bytes == 0);
    // Draft cannot contribute its 704 bytes to target's own cache step, so
    // only target's 1760 bytes cover the 1800 deficit, leaving 40 from other.
    budget->set_demand(target, 1800);
    assert(budget->reclaim_plan(other).running_bytes == 40);
    ro.reset();
    rt.reset();
    rd.reset();
    writer.reset();
    budget.reset();
    unlink(ledger.c_str());
  }
  {
    // Detailed per-pool reclaim skips non-shrinkable pools even if they post
    // nonzero reclaimable counts.
    const auto ledger = directory + "/mixed-detailed";
    auto budget = GpuBudget::connect(ledger, [] { return 1000; });
    auto target = budget->register_pool("low", 0, InstancePolicy{0, 0, 0});
    auto draft = budget->register_pool("low", 1);
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 2, 0});
    budget->configure_control_pool(target, 400, 4, true, 2);
    budget->configure_control_pool(draft, 800, 4, false, 2);
    budget->configure_control_pool(high, 800, 4, true, 1);
    for (auto slot : {target, draft, high})
      budget->ready_control_pool(slot);
    auto gt = budget->grant(target, 200);
    auto rt = gt->take(200);
    gt->finish();
    auto gd = budget->grant(draft, 704);
    auto rd = gd->take(704);
    gd->finish();
    const auto gen = budget->query_control("low").generation;
    assert(budget->post_pool_reclaimable(
        "low", gen,
        {{target, budget->control_state(target).pool_owner, 0, 100, 0},
         {draft, budget->control_state(draft).pool_owner, 40, 80, 0}}));
    budget->set_demand(high, 600);
    const auto plan = budget->reclaim_plan(target);
    assert(plan.empty_bytes == 0 && plan.cache_bytes == 100 &&
           plan.running_bytes == 100 && plan.limit_bytes == 200);
    rt.reset();
    rd.reset();
    budget.reset();
    unlink(ledger.c_str());
  }
  {
    // Dead shrinkable pool + live non-shrinkable pool must not reclaim.
    const auto ledger = directory + "/mixed-dead-shrinkable";
    auto budget = GpuBudget::connect(ledger, [] { return 1000; });
    auto draft = budget->register_pool("low", 1, InstancePolicy{0, 0, 0});
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 2, 0});
    budget->configure_control_pool(draft, 800, 4, false, 2);
    budget->configure_control_pool(high, 800, 4, true, 1);
    budget->ready_control_pool(draft);
    budget->ready_control_pool(high);
    auto gd = budget->grant(draft, 704);
    auto rd = gd->take(704);
    gd->finish();
    const pid_t child = fork();
    assert(child >= 0);
    if (child == 0) {
      auto other = GpuBudget::connect(ledger, [] { return 1000; });
      auto target = other->register_pool("low", 0);
      other->configure_control_pool(target, 400, 4, true, 2);
      other->ready_control_pool(target);
      auto gt = other->grant(target, 200);
      auto rt = gt->take(200);
      gt->finish();
      _exit(0);
    }
    int status = 0;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) &&
           WEXITSTATUS(status) == 0);
    budget->set_demand(high, 600);
    assert(budget->reclaim_plan(draft).total() == 0);
    rd.reset();
    budget.reset();
    unlink(ledger.c_str());
  }
  {
    // Mixed instance limit: reachable limits keep non-shrinkable pools at or
    // above their charge and converge; unreachable limits report unsupported.
    const auto ledger = directory + "/mixed-limit";
    auto budget = GpuBudget::connect(ledger, [] { return 4000; });
    auto target = budget->register_pool("spec", 0);
    auto draft = budget->register_pool("spec", 1);
    budget->configure_control_pool(target, 2000, 4, true, 2);
    budget->configure_control_pool(draft, 1000, 4, false, 2);
    budget->ready_control_pool(target);
    budget->ready_control_pool(draft);
    auto gt = budget->grant(target, 1760);
    auto rt = gt->take(1760);
    gt->finish();
    auto gd = budget->grant(draft, 704);
    auto rd = gd->take(704);
    gd->finish();
    auto writer = GpuBudget::open_control(ledger);
    const auto gen = writer->query_control("spec").generation;

    // 70% of 2464 = 1724: draft stays at 704, target takes 1020.
    auto pub = writer->publish_control("spec", 1724, gen);
    assert(pub.status == "accepted");
    assert(budget->control_state(draft).pool_target_bytes == 704);
    assert(budget->control_state(target).pool_target_bytes == 1020);
    auto st = writer->query_control("spec");
    assert(st.status == "pending" && st.effective_bytes == 1724);
    assert(budget->acknowledge_control(draft, pub.revision));
    assert(budget->acknowledge_control(target, pub.revision));
    assert(writer->query_control("spec").status == "pending");
    rt->release();
    auto gt2 = budget->grant(target, 1020);
    rt = gt2->take(1020);
    gt2->finish();
    assert(writer->query_control("spec").status == "converged");

    // Temporarily holding the shrinkable pool turns the whole instance
    // unsupported until released.
    assert(budget->set_control_can_shrink(target, false));
    assert(writer->query_control("spec").status == "unsupported");
    assert(budget->set_control_can_shrink(target, true));
    assert(writer->query_control("spec").status == "converged");

    // Raising limit above charge preserves draft headroom proportionally.
    auto grown = writer->publish_control("spec", 2500, gen);
    assert(budget->control_state(draft).pool_target_bytes == 832);
    assert(budget->control_state(target).pool_target_bytes == 1668);
    assert(budget->acknowledge_control(draft, grown.revision));
    assert(budget->acknowledge_control(target, grown.revision));
    assert(writer->query_control("spec").status == "converged");

    // Limit below draft charge is unreachable -> unsupported.
    auto too_low = writer->publish_control("spec", 500, gen);
    assert(writer->query_control("spec").status == "unsupported");
    rt.reset();
    assert(writer->query_control("spec").status == "unsupported");

    // Raising back to full capacity restores both pools and converges.
    auto full = writer->publish_control("spec", 3000, gen);
    assert(budget->control_state(draft).pool_target_bytes == 1000);
    assert(budget->control_state(target).pool_target_bytes == 2000);
    assert(budget->acknowledge_control(draft, full.revision));
    assert(budget->acknowledge_control(target, full.revision));
    assert(writer->query_control("spec").status == "converged");
    (void)too_low;
    rd.reset();
    writer.reset();
    budget.reset();
    unlink(ledger.c_str());
  }
  {
    // Idle draft pool, shrinkable minimum exceeding remainder, clamp_fixed,
    // and zero-capacity shrinkable pool.
    const auto ledger = directory + "/mixed-edge-limits";
    auto budget = GpuBudget::connect(ledger, [] { return 2000; });
    auto target = budget->register_pool("edge", 0);
    auto d1 = budget->register_pool("edge", 1);
    auto d2 = budget->register_pool("edge", 2);
    budget->configure_control_pool(target, 100, 4, true, 3, 5); // min = 20
    budget->configure_control_pool(d1, 100, 4, false, 3);
    budget->configure_control_pool(d2, 100, 4, false, 3);
    for (auto slot : {target, d1, d2})
      budget->ready_control_pool(slot);
    auto gt = budget->grant(target, 100);
    auto rt = gt->take(100);
    gt->finish();
    auto gd2 = budget->grant(d2, 100);
    auto rd2 = gd2->take(100);
    gd2->finish();
    auto writer = GpuBudget::open_control(ledger);
    const auto gen = writer->query_control("edge").generation;
    // Fits d2 (100) but not d2 + target.min (120) -> unsupported.
    writer->publish_control("edge", 116, gen);
    assert(writer->query_control("edge").status == "unsupported");
    // clamp_fixed: proportional d1=48, d2=100 leaves only 2 < target.min=20,
    // so d1 clamps back to its floor 0 and target gets 48.
    auto clamped = writer->publish_control("edge", 148, gen);
    assert(budget->control_state(d1).pool_target_bytes == 0);
    assert(budget->control_state(d2).pool_target_bytes == 100);
    assert(budget->control_state(target).pool_target_bytes == 48);
    assert(writer->query_control("edge").status == "pending");
    assert(budget->acknowledge_control(d1, clamped.revision));
    assert(budget->acknowledge_control(d2, clamped.revision));
    assert(budget->acknowledge_control(target, clamped.revision));
    rt->release();
    auto gt2 = budget->grant(target, 48);
    rt = gt2->take(48);
    gt2->finish();
    assert(writer->query_control("edge").status == "converged");
    rt.reset();
    rd2.reset();

    // Zero-capacity shrinkable pool must not divide by zero.
    auto zt = budget->register_pool("zero", 0);
    auto zd = budget->register_pool("zero", 1);
    budget->configure_control_pool(zt, 0, 4, true, 2);
    budget->configure_control_pool(zd, 100, 4, false, 2);
    budget->ready_control_pool(zt);
    budget->ready_control_pool(zd);
    const auto zgen = writer->query_control("zero").generation;
    auto zpub = writer->publish_control("zero", 40, zgen);
    assert(budget->control_state(zt).pool_target_bytes == 0);
    assert(budget->control_state(zd).pool_target_bytes == 40);
    assert(budget->acknowledge_control(zt, zpub.revision));
    assert(budget->acknowledge_control(zd, zpub.revision));
    assert(writer->query_control("zero").status == "converged");
    writer.reset();
    budget.reset();
    unlink(ledger.c_str());
  }
}

void test_pool_reclaim(const std::string &directory) {
  {
    const auto ledger = directory + "/pool-registration-order";
    auto budget = GpuBudget::connect(ledger, [] { return 40; });
    auto full = budget->register_pool("low", 0, InstancePolicy{4, 0, 0});
    auto swa = budget->register_pool("low", 1);
    auto spare = budget->register_pool("spare", 0, InstancePolicy{0, 1, 0});
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 2, 0});
    budget->configure_control_pool(full, 16, 16, true);
    budget->configure_control_pool(swa, 8, 4, true);
    budget->configure_control_pool(spare, 16, 1, true);
    std::vector<std::unique_ptr<BudgetReceipt>> held;
    for (auto pair :
         {std::pair{full, 16u}, std::pair{swa, 8u}, std::pair{spare, 16u}}) {
      auto grant = budget->grant(pair.first, pair.second);
      held.push_back(grant->take(pair.second));
      grant->finish();
    }
    const auto state = budget->control_state(full);
    assert(budget->post_pool_reclaimable(
        "low", state.generation,
        {{full, state.pool_owner, 16, 0, 0},
         {swa, budget->control_state(swa).pool_owner, 8, 0, 0}}));
    budget->set_reclaimable(spare, 16, 0, 0);
    budget->set_demand(high, 20);
    // Keep the engine's full/SWA order: 16 + 4 fits. Taking both small
    // pages first would leave only 12 bytes and strand the large page.
    assert(budget->reclaim_plan(full).limit_bytes == 20);
    assert(budget->reclaim_plan(full).empty_bytes == 20);
    assert(budget->reclaim_plan(spare).total() == 0);
    held.clear();
    budget.reset();
    unlink(ledger.c_str());
  }
  {
    const auto ledger = directory + "/pool-owner-reuse";
    auto budget = GpuBudget::connect(ledger, [] { return 32; });
    auto full = budget->register_pool("low", 0, InstancePolicy{15, 0, 0});
    auto other = GpuBudget::connect(ledger, [] { return 32; });
    auto small = other->register_pool("low", 1);
    auto spare = budget->register_pool("spare", 0, InstancePolicy{0, 1, 0});
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 2, 0});
    budget->configure_control_pool(full, 16, 16, true);
    other->configure_control_pool(small, 4, 4, true);
    budget->configure_control_pool(spare, 12, 4, true);
    auto grant = budget->grant(full, 16);
    auto held = grant->take(16);
    grant->finish();
    auto second = budget->grant(spare, 12);
    auto spare_held = second->take(12);
    second->finish();
    const auto state = budget->control_state(full);
    const auto old_owner = other->control_state(small).pool_owner;
    assert(budget->post_pool_reclaimable(
        "low", state.generation,
        {{full, state.pool_owner, 16, 0, 0}, {small, old_owner, 0, 0, 0}}));
    other.reset();
    other = GpuBudget::connect(ledger, [] { return 32; });
    const auto replacement = other->register_pool("low", 1);
    assert(replacement == small);
    other->configure_control_pool(replacement, 4, 4, true);
    auto third = other->grant(replacement, 4);
    auto small_held = third->take(4);
    third->finish();
    budget->set_reclaimable(spare, 12, 0, 0);
    budget->set_demand(high, 1);
    // Registration retires the old detail. An old owner cannot republish it.
    assert(budget->reclaim_plan(full).empty_bytes == 1);
    assert(!budget->post_pool_reclaimable(
        "low", state.generation,
        {{full, state.pool_owner, 16, 0, 0}, {small, old_owner, 0, 0, 0}}));
    assert(budget->reclaim_plan(full).empty_bytes == 1);
    assert(budget->post_pool_reclaimable(
        "low", state.generation,
        {{full, state.pool_owner, 16, 0, 0},
         {replacement, other->control_state(replacement).pool_owner, 0, 0,
          0}}));
    assert(budget->reclaim_plan(full).total() == 0);
    assert(budget->reclaim_plan(spare).empty_bytes == 1);
    held.reset();
    spare_held.reset();
    small_held.reset();
    other.reset();
    budget.reset();
    unlink(ledger.c_str());
  }
  {
    const auto ledger = directory + "/pool-tiers";
    auto budget = GpuBudget::connect(ledger, [] { return 48; });
    auto full = budget->register_pool("low", 0, InstancePolicy{28, 0, 0});
    auto swa = budget->register_pool("low", 1);
    auto spare = budget->register_pool("spare", 0, InstancePolicy{0, 1, 0});
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 2, 0});
    budget->configure_control_pool(full, 16, 16, true);
    budget->configure_control_pool(swa, 16, 4, true);
    budget->configure_control_pool(spare, 16, 4, true);
    std::vector<std::unique_ptr<BudgetReceipt>> held;
    for (auto slot : {full, swa, spare}) {
      auto grant = budget->grant(slot, 16);
      held.push_back(grant->take(16));
      grant->finish();
    }
    const auto generation = budget->control_state(full).generation;
    const auto full_owner = budget->control_state(full).pool_owner;
    const auto swa_owner = budget->control_state(swa).pool_owner;
    const std::vector<PoolReclaimable> a{{full, full_owner, 16, 0, 0},
                                         {swa, swa_owner, 0, 0, 0}};
    const std::vector<PoolReclaimable> b{{full, full_owner, 0, 0, 0},
                                         {swa, swa_owner, 16, 0, 0}};
    budget->set_reclaimable(spare, 16, 0, 0);
    budget->set_demand(high, 4);
    assert(budget->post_pool_reclaimable("low", generation, a));
    for (int round = 0; round < 3; ++round) {
      // The only empty page is too large. Another instance can release.
      assert(budget->reclaim_plan(full).total() == 0);
      assert(budget->reclaim_plan(spare).empty_bytes == 4);
      assert(budget->reclaim_plan(full).limit_bytes == 4);
    }
    assert(budget->post_pool_reclaimable("low", generation, b));
    // Identical aggregate counters, but this empty tier really can release.
    assert(budget->query_control("low").empty_bytes == 16);
    assert(budget->reclaim_plan(full).empty_bytes == 4);
    assert(budget->reclaim_plan(spare).total() == 0);
    auto invalid = a;
    invalid[1].owner ^= 1;
    assert(!budget->post_pool_reclaimable("low", generation, invalid));
    assert(!budget->post_pool_reclaimable("low", generation + 1, a));
    assert(!budget->post_pool_reclaimable("low", generation, {a[0]}));
    assert(!budget->post_pool_reclaimable("low", generation, {a[0], a[0]}));
    invalid = a;
    invalid[0].empty_bytes = UINT64_MAX;
    invalid[1].empty_bytes = 1;
    assert(!budget->post_pool_reclaimable("low", generation, invalid));
    // A late invalid entry must not publish even the valid first entry.
    assert(budget->query_control("low").empty_bytes == 16);
    assert(budget->reclaim_plan(full).empty_bytes == 4);
    assert(budget->reclaim_plan(spare).total() == 0);
    assert(budget->post_pool_reclaimable("low", generation, a));
    budget->set_reclaimable(full, 16, 0, 0);
    // Legacy writers keep aggregate semantics and invalidate old pool detail.
    assert(budget->reclaim_plan(full).empty_bytes == 4);
    assert(budget->post_pool_reclaimable("low", generation, a));
    assert(budget->post_reclaimable("low", generation, 16, 0, 0));
    assert(budget->reclaim_plan(full).empty_bytes == 4);
    assert(budget->post_pool_reclaimable("low", generation, a));
    assert(budget->reclaim_plan(full).total() == 0);
    held.clear();
    budget.reset();
    unlink(ledger.c_str());
  }
  {
    const auto ledger = directory + "/pool-tier-floor";
    auto budget = GpuBudget::connect(ledger, [] { return 48; });
    auto low = budget->register_pool("low", 0, InstancePolicy{15, 0, 0});
    auto spare = budget->register_pool("spare", 0, InstancePolicy{0, 1, 0});
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 2, 0});
    budget->configure_control_pool(low, 32, 16, true);
    budget->configure_control_pool(spare, 16, 1, true);
    auto grant = budget->grant(low, 32);
    auto held = grant->take(32);
    grant->finish();
    auto other = budget->grant(spare, 16);
    auto spare_held = other->take(16);
    other->finish();
    const auto state = budget->control_state(low);
    assert(budget->post_pool_reclaimable("low", state.generation,
                                         {{low, state.pool_owner, 16, 16, 0}}));
    budget->set_reclaimable(spare, 0, 16, 0);
    budget->set_demand(high, 17);
    const auto plan = budget->reclaim_plan(low);
    // Empty and cache are different pages: the same 17-byte floor room
    // cannot pay for a 16-byte page from each tier.
    assert(plan.limit_bytes == 17 && plan.empty_bytes == 16 &&
           plan.cache_bytes == 0);
    assert(budget->reclaim_plan(spare).cache_bytes == 1);
    held.reset();
    spare_held.reset();
    budget.reset();
    unlink(ledger.c_str());
  }
  {
    const auto ledger = directory + "/pool-shared-page";
    auto budget = GpuBudget::connect(ledger, [] { return 32; });
    auto large = budget->register_pool("low", 0, InstancePolicy{6, 0, 0});
    auto small = budget->register_pool("low", 1);
    auto spare = budget->register_pool("spare", 0, InstancePolicy{0, 1, 0});
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 2, 0});
    auto highest = budget->register_pool("highest", 0, InstancePolicy{0, 3, 0});
    budget->configure_control_pool(large, 10, 10, true);
    budget->configure_control_pool(small, 6, 6, true);
    budget->configure_control_pool(spare, 16, 1, true);
    std::vector<std::unique_ptr<BudgetReceipt>> held;
    for (auto pair :
         {std::pair{large, 10u}, std::pair{small, 6u}, std::pair{spare, 16u}}) {
      auto grant = budget->grant(pair.first, pair.second);
      held.push_back(grant->take(pair.second));
      grant->finish();
    }
    const auto state = budget->control_state(large);
    assert(budget->post_pool_reclaimable(
        "low", state.generation,
        {{large, state.pool_owner, 10, 0, 0},
         {small, budget->control_state(small).pool_owner, 0, 0, 0}}));
    budget->set_reclaimable(spare, 16, 0, 0);
    budget->set_demand(high, 6);
    budget->set_demand(highest, 4);
    // Both asks fit the same actual 10-byte empty page. The sibling's
    // 6-byte unit must not round that page's capacity down to six.
    assert(budget->reclaim_plan(large).empty_bytes == 10);
    assert(budget->reclaim_plan(spare).total() == 0);
    held.clear();
    budget.reset();
    unlink(ledger.c_str());
  }
}

int main(int argc, char **argv) {
  char directory[] = "/tmp/kvcached-control-XXXXXX";
  assert(mkdtemp(directory));
  test_running_reclaim_policy(directory);
  if (argc == 2 && std::string(argv[1]) == "--pool-reclaim") {
    test_pool_reclaim(directory);
    std::filesystem::remove_all(directory);
    return 0;
  }
  const auto path = std::string(directory) + "/ledger";
  {
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto slot = budget->register_pool("retention", 0);
    const auto generation = budget->query_control("retention").generation;
    budget->configure_control_pool(slot, 120, 12, false, 1);
    budget->ready_control_pool(slot);
    const auto memory = budget->publish_control("retention", 240, generation);
    assert(budget->acknowledge_control(slot, memory.revision));
    ControlUpdate retention;
    retention.retention_tokens = 0;
    const auto child = fork();
    assert(child >= 0);
    if (child == 0) {
      const auto state = GpuBudget::open_control(path)->publish_control(
          "retention", retention, generation);
      assert(state.status == "accepted" && state.retention_tokens == 0 &&
             state.retention_revision == state.revision);
      _exit(0);
    }
    int status = 0;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) &&
           WEXITSTATUS(status) == 0);
    auto state = budget->control_state(slot);
    assert(state.retention_tokens == 0 &&
           state.retention_revision == memory.revision + 1 &&
           state.limit_revision == memory.limit_revision &&
           state.requested_bytes == 240 && state.pool_target_bytes == 120 &&
           state.status == "converged");
    const auto policy = budget->publish_control(
        "retention", ControlUpdate{std::nullopt, 12, 7, 24}, generation);
    assert(policy.retention_revision == state.retention_revision);
    retention.retention_tokens = -1;
    state = budget->publish_control("retention", retention, generation);
    assert(state.retention_tokens == -1 &&
           state.retention_revision == state.revision &&
           state.limit_revision == memory.limit_revision &&
           state.requested_bytes == 240 && state.min_bytes == 12 &&
           state.priority == 7 && state.headroom_bytes == 24 &&
           state.status == "accepted" && state.convergence == "converged");
    retention.retention_tokens = -2;
    bool invalid = false;
    try {
      budget->publish_control("retention", retention, generation);
    } catch (const std::invalid_argument &) {
      invalid = true;
    }
    assert(invalid);
  }
  {
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto a = budget->register_pool("model", 0);
    auto b = budget->register_pool("model", 1);
    assert(budget
               ->publish_control("model", 100,
                                 budget->query_control("model").generation)
               .status == "not_ready");
    budget->configure_control_pool(a, 120, 12, true);
    budget->configure_control_pool(b, 240, 24, true);
    budget->ready_control_pool(a);
    budget->ready_control_pool(b);
    auto writer = GpuBudget::open_control(path);
    assert(!writer->query_control("model").published);
    assert(writer->query_control("model").effective_bytes == 360);
    auto first = writer->publish_control(
        "model", 180, budget->query_control("model").generation);
    assert(first.status == "accepted" && first.revision == 1);
    assert(first.effective_bytes == 180 && first.completed == 0);
    assert(budget->control_state(a).pool_target_bytes == 60);
    assert(budget->control_state(b).pool_target_bytes == 120);
    assert(writer
               ->publish_control("model", 180,
                                 budget->query_control("model").generation, 1)
               .status == "idempotent");
    assert(writer
               ->publish_control("model", 181,
                                 budget->query_control("model").generation, 1)
               .status == "conflict");
    assert(writer
               ->publish_control("model", 180,
                                 budget->query_control("model").generation, 0)
               .status == "stale");
    assert(budget->acknowledge_control(a, 1));
    assert(budget->control_state(a).status == "pending");
    assert(budget->acknowledge_control(b, 1));
    assert(budget->control_state(a).status == "converged");
    auto second = writer->publish_control(
        "model", 180, budget->query_control("model").generation);
    assert(second.revision == 2 && second.completed == 0);
    assert(!budget->acknowledge_control(a, 1));
    assert(budget->control_state(a).status == "pending");
    auto rounded = writer->publish_control(
        "model", 179, budget->query_control("model").generation);
    assert(rounded.effective_bytes == 144);
    std::set<uint64_t> revisions;
    std::mutex mutex;
    std::vector<std::thread> writers;
    for (int i = 0; i != 8; ++i) {
      writers.emplace_back([&] {
        auto client = GpuBudget::open_control(path);
        for (int n = 0; n != 40; ++n) {
          auto result = client->publish_control(
              "model", 180, budget->query_control("model").generation);
          assert(result.status == "accepted");
          std::lock_guard<std::mutex> guard(mutex);
          assert(revisions.insert(result.revision).second);
        }
      });
    }
    for (auto &thread : writers)
      thread.join();
    assert(revisions.size() == 320);
    assert(*revisions.begin() == 4 && *revisions.rbegin() == 323);
  }
  {
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto slot = budget->register_pool("model", 0);
    budget->configure_control_pool(slot, 120, 12, false);
    budget->ready_control_pool(slot);
    assert(!budget->control_state(slot).published);
    auto grant = budget->grant(slot, 48);
    auto receipt = grant->take(48);
    grant->finish();
    assert(budget
               ->publish_control("model", 0,
                                 budget->query_control("model").generation)
               .revision == 1);
    assert(budget->control_state(slot).status == "unsupported");
    assert(budget->acknowledge_control(slot, 1));
    assert(budget->control_state(slot).status == "unsupported");
    bool blocked = false;
    try {
      budget->grant(slot, 12);
    } catch (const std::runtime_error &) {
      blocked = true;
    }
    assert(blocked);
    receipt->release();
    assert(budget->control_state(slot).status == "unsupported");
    auto restored = budget->publish_control(
        "model", 120, budget->query_control("model").generation);
    assert(restored.convergence == "pending");
    assert(budget->acknowledge_control(slot, restored.revision));
    assert(budget->control_state(slot).status == "converged");
  }
  {
    // An engine that can no longer evict clears can_shrink: the lower max
    // then reports unsupported and caps growth, until the engine sets it.
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto slot = budget->register_pool("held", 0);
    assert(!budget->set_control_can_shrink(slot, false)); // not ready yet
    budget->configure_control_pool(slot, 120, 12, true);
    budget->ready_control_pool(slot);
    auto grant = budget->grant(slot, 48);
    auto receipt = grant->take(48);
    grant->finish();
    auto lowered = budget->publish_control(
        "held", 24, budget->query_control("held").generation);
    assert(budget->control_state(slot).status == "pending");
    assert(budget->set_control_can_shrink(slot, false));
    assert(!budget->control_state(slot).can_shrink);
    assert(budget->control_state(slot).status == "unsupported");
    bool blocked = false;
    try {
      budget->grant(slot, 12);
    } catch (const std::runtime_error &) {
      blocked = true;
    }
    assert(blocked);
    assert(budget->set_control_can_shrink(slot, true));
    assert(budget->control_state(slot).status == "pending");
    receipt->release();
    assert(budget->acknowledge_control(slot, lowered.revision));
    assert(budget->control_state(slot).status == "converged");
  }
  {
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto slot = budget->register_pool("migration", 0);
    assert(budget->set_instance_limit(slot, 120, 7) == "applied");
    budget->configure_control_pool(slot, 240, 12, true);
    budget->ready_control_pool(slot);
    assert(budget
               ->publish_control("migration", 120,
                                 budget->query_control("migration").generation,
                                 7)
               .status == "accepted");
    assert(budget->control_state(slot).pool_target_bytes == 120);
    assert(budget->set_instance_limit(slot, 60, 8) == "accepted");
    assert(budget->control_state(slot).pool_target_bytes == 60);
    auto exhausted = budget->publish_control(
        "migration", 120, budget->query_control("migration").generation,
        UINT64_MAX);
    assert(exhausted.status == "accepted");
    assert(budget
               ->publish_control("migration", 120,
                                 budget->query_control("migration").generation)
               .status == "revision_exhausted");
  }
  {
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto slot = budget->register_pool("membership", 0);
    budget->configure_control_pool(slot, 120, 12, true);
    budget->ready_control_pool(slot);
    auto sibling = GpuBudget::connect(path, [] { return 0; });
    auto peer = sibling->register_pool("membership", 1);
    sibling->configure_control_pool(peer, 120, 12, true);
    sibling->ready_control_pool(peer);
    assert(budget
               ->publish_control("membership", 120,
                                 budget->query_control("membership").generation)
               .status == "accepted");
    assert(budget->acknowledge_control(slot, 1));
    assert(sibling->acknowledge_control(peer, 1));
    assert(budget->control_state(slot).status == "converged");
    sibling.reset();
    assert(budget->control_state(slot).status == "unavailable");
    assert(budget
               ->publish_control("membership", 240,
                                 budget->query_control("membership").generation)
               .status == "unavailable");
    bool rejected = false;
    try {
      budget->register_pool("membership", 2);
    } catch (const std::runtime_error &) {
      rejected = true;
    }
    assert(rejected);
  }
  {
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto slot = budget->register_pool("crash", 0);
    budget->configure_control_pool(slot, 120, 12, true);
    budget->ready_control_pool(slot);
    int ready[2], go[2];
    assert(pipe(ready) == 0 && pipe(go) == 0);
    auto child = fork();
    assert(child >= 0);
    if (child == 0) {
      close(ready[0]);
      close(go[1]);
      auto peer = GpuBudget::connect(path, [] { return 0; });
      auto other = peer->register_pool("crash", 1);
      peer->configure_control_pool(other, 120, 12, true);
      peer->ready_control_pool(other);
      auto grant = peer->grant(other, 48);
      auto receipt = grant->take(48);
      grant->finish();
      char signal = 'r';
      assert(write(ready[1], &signal, 1) == 1);
      assert(read(go[0], &signal, 1) == 1);
      assert(peer->acknowledge_control(other, 1));
      _exit(0); // No destructor: liveness must prevent false convergence.
    }
    close(ready[1]);
    close(go[0]);
    char signal;
    assert(read(ready[0], &signal, 1) == 1);
    auto revision = budget->publish_control(
        "crash", 120, budget->query_control("crash").generation);
    assert(revision.status == "accepted");
    assert(budget->acknowledge_control(slot, 1));
    assert(write(go[1], &signal, 1) == 1);
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) &&
           WEXITSTATUS(status) == 0);
    auto state = budget->query_control("crash");
    assert(state.status == "unavailable" && state.completed == 1);
    assert(state.charged_bytes == 48); // Query must not refund dead ranks.
    close(ready[0]);
    close(go[1]);
  }
  {
    auto old = GpuBudget::connect(path, [] { return 1000; });
    auto slot = old->register_pool("restart", 0);
    old->configure_control_pool(slot, 120, 12, true);
    old->ready_control_pool(slot);
    auto writer = GpuBudget::open_control(path);
    const auto generation = old->query_control("restart").generation;
    ControlUpdate disable;
    disable.allow_running_reclaim = false;
    assert(!writer->publish_control("restart", disable, generation)
                .allow_running_reclaim);
    auto before = writer->publish_control("restart", 60, generation);
    old.reset();
    auto replacement = GpuBudget::connect(path, [] { return 1000; });
    slot = replacement->register_pool("restart", 0);
    replacement->configure_control_pool(slot, 120, 12, true);
    replacement->ready_control_pool(slot);
    auto after = replacement->control_state(slot);
    assert(after.generation != before.generation && !after.published);
    assert(after.allow_running_reclaim);
    assert(
        writer
            ->publish_control("restart", 60, before.generation, before.revision)
            .status == "instance_changed");
  }
  {
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto slot = budget->register_pool("failure", 0);
    budget->configure_control_pool(slot, 120, 12, true);
    budget->ready_control_pool(slot);
    auto participant = budget->control_state(slot);
    auto writer = GpuBudget::open_control(path);
    auto first = writer->publish_control("failure", 60, participant.generation);
    assert(!writer->fail_control("failure", slot, participant.pool_owner + 1,
                                 first.generation, first.revision));
    assert(!writer->fail_control("failure", slot, participant.pool_owner,
                                 first.generation + 1, first.revision));
    assert(!writer->fail_control("other", slot, participant.pool_owner,
                                 first.generation, first.revision));
    assert(writer->fail_control("failure", slot, participant.pool_owner,
                                first.generation, first.revision));
    auto failed = writer->query_control("failure");
    assert(failed.status == "failed" && failed.failed == 1);
    assert(failed.failure_reason == "quarantined_pages_prevent_resize");
    assert(failed.requested_bytes == 60 && failed.effective_bytes == 60);
    assert(budget->snapshot(slot).instance_limit_bytes == 60);
    assert(budget->acknowledge_control(slot, first.revision));
    assert(writer->query_control("failure").status == "failed");
    assert(
        writer->publish_control("failure", 60, first.generation, first.revision)
            .convergence == "failed");
    auto next = writer->publish_control("failure", 120, first.generation);
    assert(next.convergence == "pending" && next.failed == 0);
    assert(next.failure_reason.empty());
    assert(!writer->fail_control("failure", slot, participant.pool_owner,
                                 first.generation, first.revision));
    assert(budget->acknowledge_control(slot, next.revision));
    assert(writer->query_control("failure").status == "converged");
  }
  {
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto slot = budget->register_pool("permanent-state-pages", 0);
    budget->configure_control_pool(slot, 120, 12, true, 1, 2);
    budget->ready_control_pool(slot);
    assert(budget->control_state(slot).minimum_bytes == 24);
  }
  {
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto a = budget->register_pool("floors", 0);
    auto b = budget->register_pool("floors", 1);
    auto c = budget->register_pool("floors", 2);
    budget->configure_control_pool(a, 120, 12, true, 3, true);
    budget->configure_control_pool(b, 240, 24, true, 3, true);
    budget->configure_control_pool(c, 120, 12, true, 3, false);
    for (auto slot : {a, b, c})
      budget->ready_control_pool(slot);
    auto grant_a = budget->grant(a, 24);
    auto receipt_a = grant_a->take(24);
    grant_a->finish();
    auto grant_b = budget->grant(b, 24);
    auto receipt_b = grant_b->take(24);
    grant_b->finish();
    const auto generation = budget->query_control("floors").generation;
    for (auto limit : {0ULL, 1ULL, 36ULL}) {
      auto state = budget->publish_control("floors", limit, generation);
      assert(state.requested_bytes == limit);
      assert(budget->control_state(a).pool_target_bytes == 12);
      assert(budget->control_state(b).pool_target_bytes == 24);
      assert(budget->control_state(c).pool_target_bytes == 0);
      for (auto slot : {a, b, c})
        assert(budget->acknowledge_control(slot, state.revision));
      assert(budget->query_control("floors").status == "pending");
      bool blocked = false;
      try {
        budget->grant(c, 12);
      } catch (const std::runtime_error &) {
        blocked = true;
      }
      assert(blocked);
    }
    // Removing excess charge allows convergence at the physical floor.
    receipt_a->release();
    assert(budget->query_control("floors").status == "converged");
    auto zero = budget->publish_control("floors", 0, generation);
    for (auto slot : {a, b, c})
      budget->acknowledge_control(slot, zero.revision);
    assert(budget->query_control("floors").status == "pending");
    receipt_b->release();
    assert(budget->query_control("floors").status == "converged");
  }
  {
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto slot = budget->register_pool("observe", 0);
    budget->configure_control_pool(slot, 120, 12, true, 1);
    budget->ready_control_pool(slot);
    auto published = budget->publish_control(
        "observe", 60, budget->query_control("observe").generation);
    int held = open(path.c_str(), O_RDWR);
    assert(held >= 0 && flock(held, LOCK_EX) == 0);
    // Attachment, query, and destruction must all finish while flock is held.
    alarm(10);
    {
      auto reader = GpuBudget::open_control(path, true);
      auto state = reader->observe_control("observe");
      assert(state.generation == published.generation &&
             state.revision == published.revision);
      assert(state.status == "pending");
    }
    std::atomic<bool> started{false}, finished{false};
    std::thread writer([&] {
      started = true;
      assert(budget->acknowledge_control(slot, published.revision));
      finished = true;
    });
    while (!started)
      std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    assert(!finished);
    flock(held, LOCK_UN);
    close(held);
    writer.join();
    assert(finished);
    auto observer = GpuBudget::open_control(path, true);
    assert(observer->observe_control("observe").status == "converged");
    budget.reset();
    auto replacement = GpuBudget::connect(path, [] { return 1000; });
    slot = replacement->register_pool("observe", 0);
    replacement->configure_control_pool(slot, 120, 12, true, 1);
    replacement->ready_control_pool(slot);
    auto state = observer->observe_control("observe");
    assert(state.generation != published.generation && !state.published);
    alarm(0);
  }
  {
    // The controls share max's revision: a retry of a revision must carry the
    // values it published, and an older revision is stale. A publication
    // without max sets the pool targets only as the instance's first one.
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto a = budget->register_pool("policy", 0);
    auto b = budget->register_pool("policy", 1);
    budget->configure_control_pool(a, 120, 12, true);
    budget->configure_control_pool(b, 120, 12, true);
    budget->ready_control_pool(a);
    budget->ready_control_pool(b);
    auto writer = GpuBudget::open_control(path);
    const auto generation = writer->query_control("policy").generation;

    ControlUpdate priority;
    priority.priority = 5;
    auto first = writer->publish_control("policy", priority, generation);
    assert(first.status == "accepted" && first.revision == 1);
    assert(!first.published && first.convergence == "unpublished");
    assert(first.requested_bytes == UINT64_MAX && first.effective_bytes == 240);
    // A policy revision cannot stand in for a max that was never published.
    auto unpublished = writer->publish_control("policy", UINT64_MAX, generation,
                                               first.revision);
    assert(unpublished.status == "conflict" && !unpublished.published);

    auto limit = writer->publish_control("policy", 120, generation);
    assert(limit.revision == 2 && limit.priority == 5);
    assert(budget->control_state(a).pool_target_bytes == 60);
    assert(budget->acknowledge_control(a, 2) &&
           budget->acknowledge_control(b, 2));
    assert(writer->query_control("policy").status == "converged");

    ControlUpdate floor;
    floor.min_bytes = 480;
    floor.headroom_bytes = 0;
    auto third = writer->publish_control("policy", floor, generation);
    assert(third.status == "accepted" && third.revision == 3);
    assert(third.limit_revision == limit.revision);
    assert(third.min_bytes == 480 && third.requested_bytes == 120);
    assert(budget->control_state(a).pool_target_bytes == 60);
    assert(third.convergence == "converged" && third.completed == 2);
    assert(writer->publish_control("policy", floor, generation, 3).status ==
           "idempotent");
    ControlUpdate subset;
    subset.headroom_bytes = 0;
    assert(writer->publish_control("policy", subset, generation, 3).status ==
           "idempotent");
    ControlUpdate changed = floor;
    changed.min_bytes = 0;
    assert(writer->publish_control("policy", changed, generation, 3).status ==
           "conflict");
    assert(writer->publish_control("policy", 60, generation, 3).status ==
           "conflict");
    ControlUpdate stale;
    stale.priority = 1;
    assert(writer->publish_control("policy", stale, generation, 2).status ==
           "stale");
    assert(writer->query_control("policy").priority == 5);
  }
  {
    // A publication without max keeps a failed resize failed.
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto slot = budget->register_pool("carry-failure", 0);
    budget->configure_control_pool(slot, 120, 12, true);
    budget->ready_control_pool(slot);
    auto writer = GpuBudget::open_control(path);
    const auto participant = budget->control_state(slot);
    const auto generation = participant.generation;
    auto shrink = writer->publish_control("carry-failure", 60, generation);
    assert(writer->fail_control("carry-failure", slot, participant.pool_owner,
                                generation, shrink.revision));
    ControlUpdate priority;
    priority.priority = 1;
    auto failed =
        writer->publish_control("carry-failure", priority, generation);
    assert(failed.revision == shrink.revision + 1);
    assert(failed.convergence == "failed" && failed.failed == 1);
    assert(failed.failure_reason == "quarantined_pages_prevent_resize");
    assert(budget->control_state(slot).pool_target_bytes == 60);
    // Publishing max again lets the engine retry.
    auto retried = writer->publish_control("carry-failure", 60, generation);
    assert(retried.convergence == "pending" && retried.failed == 0);
  }
  {
    // A deferred shrink stays pending until its release, and an engine that
    // acknowledges after a policy publication still reports the original max.
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto slot = budget->register_pool("carry-shrink", 0);
    budget->configure_control_pool(slot, 120, 12, true);
    budget->ready_control_pool(slot);
    auto grant = budget->grant(slot, 96);
    auto receipt = grant->take(96);
    grant->finish();
    auto writer = GpuBudget::open_control(path);
    const auto generation = budget->control_state(slot).generation;
    auto shrink = writer->publish_control("carry-shrink", 60, generation);
    assert(budget->acknowledge_control(slot, shrink.revision));
    assert(writer->query_control("carry-shrink").status == "pending");
    ControlUpdate headroom;
    headroom.headroom_bytes = 24;
    auto later = writer->publish_control("carry-shrink", headroom, generation);
    assert(later.convergence == "pending" && later.completed == 0);
    receipt->release();
    assert(writer->query_control("carry-shrink").status == "converged");
    auto grow = writer->publish_control("carry-shrink", 120, generation);
    ControlUpdate priority;
    priority.priority = 2;
    auto next = writer->publish_control("carry-shrink", priority, generation);
    assert(next.revision == grow.revision + 1 && next.convergence == "pending");
    assert(!budget->acknowledge_control(slot, next.revision));
    assert(budget->acknowledge_control(slot, grow.revision));
    assert(writer->query_control("carry-shrink").status == "converged");
    assert(budget->control_state(slot).pool_target_bytes == 120);
  }
  {
    // Reports race with policy writes in either order. Only a newer max may
    // invalidate them, even when that max has the same numeric target.
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto slot = budget->register_pool("report-race", 0);
    budget->configure_control_pool(slot, 120, 12, true);
    budget->ready_control_pool(slot);
    auto writer = GpuBudget::open_control(path);
    const auto source = budget->control_state(slot);
    ControlUpdate policy;
    policy.priority = 4;
    for (bool fail : {false, true}) {
      for (bool policy_first : {false, true}) {
        auto request =
            writer->publish_control("report-race", 60, source.generation);
        auto report = [&] {
          return fail ? writer->fail_control(
                            "report-race", slot, source.pool_owner,
                            source.generation, request.limit_revision)
                      : budget->acknowledge_control(slot,
                                                    request.limit_revision);
        };
        if (policy_first)
          writer->publish_control("report-race", policy, source.generation);
        assert(report());
        if (!policy_first)
          writer->publish_control("report-race", policy, source.generation);
        auto state = writer->observe_control("report-race");
        assert(state.limit_revision == request.revision);
        assert(state.revision == request.revision + 1);
        assert(state.convergence == (fail ? "failed" : "converged"));
        // Losing an explicit-revision race to a policy writer must not report
        // that this same-value max retry was already executed.
        auto conflict = writer->publish_control(
            "report-race", 60, source.generation, state.revision);
        assert(conflict.status == "conflict");
        assert(conflict.limit_revision == request.limit_revision);
        assert(conflict.convergence == state.convergence);
        auto retry =
            writer->publish_control("report-race", 60, source.generation);
        assert(retry.limit_revision == retry.revision &&
               retry.convergence == "pending");
        assert(!report());
        writer->publish_control("report-race", policy, source.generation);
        assert(!report());
        assert(writer->query_control("report-race").convergence == "pending");
      }
    }
  }
  {
    // Zero is a valid max revision, not an unpublished sentinel.
    auto budget = GpuBudget::connect(path, [] { return 1000; });
    auto slot = budget->register_pool("zero-revision", 0);
    budget->configure_control_pool(slot, 120, 12, true);
    budget->ready_control_pool(slot);
    auto state = budget->control_state(slot);
    auto first =
        budget->publish_control("zero-revision", 60, state.generation, 0);
    assert(first.published && first.limit_revision == 0);
    ControlUpdate policy;
    policy.min_bytes = 24;
    budget->publish_control("zero-revision", policy, state.generation);
    assert(budget->acknowledge_control(slot, 0));
    assert(budget->control_state(slot).convergence == "converged");
  }
  {
    // Watermarks (#585 section 3) on a 100-byte GPU: low holds 80 and high
    // (priority 1, headroom 4) holds 12, so 8 are free.
    const auto ledger = std::string(directory) + "/watermarks";
    auto budget = GpuBudget::connect(ledger, [] { return 100; });
    auto low = budget->register_pool("low", 0);
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 1, 4});
    auto peer = budget->register_pool("peer", 0, InstancePolicy{0, 1, 0});
    std::vector<std::unique_ptr<BudgetReceipt>> held;
    auto hold = [&](size_t slot, uint64_t bytes) {
      auto grant = budget->grant(slot, bytes);
      held.push_back(grant->take(bytes));
      grant->finish();
    };
    hold(low, 80);
    hold(high, 12);
    auto fits = [&](size_t slot, uint64_t bytes) {
      try {
        budget->grant(slot, bytes)->finish();
        return true;
      } catch (const std::runtime_error &) {
        return false;
      }
    };
    // Without demand, high's headroom alone is kept from low.
    assert(budget->snapshot(low).watermark_bytes == 4);
    assert(fits(low, 4) && !fits(low, 5));
    // A demand of 10 counts 6 beyond the headroom, so the watermark is 10 and
    // low cannot take any of the 8 free bytes. High and its equal-priority
    // peer still can.
    // What each instance can still be granted, as a scheduler that drives
    // workers reads it.
    assert(budget->query_control("low").available_bytes == 4);
    assert(budget->query_control("high").available_bytes == 8);
    budget->set_demand(high, 10);
    assert(budget->query_control("high").shortfall_bytes == 6);
    assert(budget->query_control("low").available_bytes == 0);
    // Such a scheduler posts the demand by instance name and generation.
    auto writer = GpuBudget::open_control(ledger);
    const auto generation = budget->query_control("high").generation;
    assert(writer->post_demand("high", generation, 12));
    assert(budget->snapshot(low).watermark_bytes == 12);
    assert(!writer->post_demand("high", generation + 1, 0));
    assert(writer->post_demand("high", generation, 10));
    writer.reset();
    assert(budget->snapshot(low).watermark_bytes == 10);
    assert(!fits(low, 1));
    assert(budget->snapshot(high).watermark_bytes == 0 && fits(high, 8));
    assert(budget->snapshot(peer).watermark_bytes == 0 && fits(peer, 8));
    // Each attempt overwrites the level, and 0 clears it.
    budget->set_demand(high, 2);
    assert(budget->query_control("high").shortfall_bytes == 0);
    assert(budget->snapshot(low).watermark_bytes == 4 && fits(low, 4));
    // Demand that high's own max cannot take keeps nothing from low: with a
    // max of 14 and 12 held, only 2 of 10 count, which the headroom covers.
    budget->set_demand(high, 10);
    assert(budget->set_instance_limit(high, 14, 1) == "applied");
    assert(budget->snapshot(low).watermark_bytes == 4);
    assert(budget->query_control("high").shortfall_bytes == 0);
    assert(budget->set_instance_limit(high, UINT64_MAX, 2) == "applied");
    assert(budget->snapshot(low).watermark_bytes == 10);
    budget->set_demand(high, 0);
    assert(budget->query_control("low").watermark_bytes == 4);
    // A crashed instance's controls stop counting at once, and its entry is
    // left for the orchestrator to clean up.
    int ready[2], release[2];
    assert(pipe(ready) == 0 && pipe(release) == 0);
    const pid_t child = fork();
    if (child == 0) {
      auto other = GpuBudget::connect(ledger, [] { return 100; });
      other->register_pool("crashed", 0, InstancePolicy{0, 5, 3});
      char byte = 1;
      if (write(ready[1], &byte, 1) != 1 || read(release[0], &byte, 1) != 1)
        _exit(1);
      _exit(0); // no destructor: the pool entry stays behind
    }
    char byte = 0;
    assert(read(ready[0], &byte, 1) == 1);
    assert(budget->snapshot(low).watermark_bytes == 7);
    assert(write(release[1], &byte, 1) == 1);
    int status = 0;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) &&
           WEXITSTATUS(status) == 0);
    assert(budget->snapshot(low).watermark_bytes == 4);
    assert(budget->snapshot(high).watermark_bytes == 0);
    assert(budget->query_control("crashed").priority == 5);
    for (int fd : {ready[0], ready[1], release[0], release[1]})
      close(fd);
    held.clear();
    budget.reset();
    unlink(ledger.c_str());
  }
  {
    // On-demand reclaim (#585 section 4) on a 100-byte GPU with 8 free.
    const auto ledger = std::string(directory) + "/reclaim";
    auto budget = GpuBudget::connect(ledger, [] { return 100; });
    auto bottom = budget->register_pool("bottom", 0, InstancePolicy{0, -1, 0});
    auto floor = budget->register_pool("floor", 0, InstancePolicy{35, 0, 0});
    auto spare = budget->register_pool("spare", 0, InstancePolicy{0, 0, 0});
    auto fixed = budget->register_pool("fixed", 0, InstancePolicy{0, 0, 0});
    auto top = budget->register_pool("top", 0, InstancePolicy{0, 2, 0});
    for (auto slot : {bottom, floor, spare, top})
      budget->configure_control_pool(slot, 100, 1, true);
    budget->configure_control_pool(fixed, 100, 1, false);
    std::vector<std::unique_ptr<BudgetReceipt>> held;
    auto hold = [&](size_t slot, uint64_t bytes) {
      auto grant = budget->grant(slot, bytes);
      held.push_back(grant->take(bytes));
      grant->finish();
    };
    hold(bottom, 10);
    hold(floor, 30);
    hold(spare, 20);
    hold(fixed, 20);
    hold(top, 12);
    auto reclaim = [&](size_t slot) {
      return budget->reclaim_plan(slot).total();
    };
    // Nobody posted empty pages or cache, so everything is running requests.
    // Top needs 20 and can use 8. The lowest priority gives all 10 it holds,
    // then the largest excess at the next priority gives the other 2.
    budget->set_demand(top, 20);
    assert(reclaim(bottom) == 10 && reclaim(spare) == 2 && reclaim(floor) == 0);
    assert(reclaim(fixed) == 0 && reclaim(top) == 0);
    assert(budget->query_control("spare").reclaim_bytes == 2);
    // A requester held back by its own max asks for nothing: capped may not
    // grow at all, so its demand of 30 changes no one's share.
    auto capped = budget->register_pool("capped", 0, InstancePolicy{0, 3, 0});
    assert(budget->set_instance_limit(capped, 0, 1) == "applied");
    budget->set_demand(capped, 30);
    assert(reclaim(bottom) == 10 && reclaim(spare) == 2 && reclaim(top) == 0);
    budget->set_demand(capped, 0);
    // Floor holds 30, under its min of 35, so it gives nothing, and the
    // instance that cannot shrink is never a victim.
    budget->set_demand(top, 60);
    assert(reclaim(bottom) == 10 && reclaim(spare) == 20);
    assert(reclaim(floor) == 0 && reclaim(fixed) == 0);
    // Nothing is stored: once the demand fits, nobody is asked to release.
    budget->set_demand(top, 8);
    assert(reclaim(bottom) == 0 && reclaim(spare) == 0);
    held.clear();
    budget.reset();
    unlink(ledger.c_str());
  }
  {
    // Tiered reclaim on a 100-byte GPU with 10 free. low (priority 0) holds
    // 40: 5 empty, 10 cache, 25 running. mid (1) holds 30: 3 empty, 20
    // cache, 7 running. high (2) holds 20, 6 of it its own cache.
    const auto ledger = std::string(directory) + "/tiers";
    auto budget = GpuBudget::connect(ledger, [] { return 100; });
    auto low = budget->register_pool("low", 0, InstancePolicy{0, 0, 0});
    auto mid = budget->register_pool("mid", 0, InstancePolicy{0, 1, 0});
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 2, 0});
    for (auto slot : {low, mid, high}) {
      budget->configure_control_pool(slot, 100, 1, true);
      budget->ready_control_pool(slot);
    }
    std::vector<std::unique_ptr<BudgetReceipt>> held;
    auto hold = [&](size_t slot, uint64_t bytes) {
      auto grant = budget->grant(slot, bytes);
      held.push_back(grant->take(bytes));
      grant->finish();
    };
    hold(low, 40);
    hold(mid, 30);
    hold(high, 20);
    budget->set_reclaimable(low, 5, 10, 0);
    budget->set_reclaimable(mid, 3, 20, 0);
    budget->set_reclaimable(high, 0, 6, 0);
    auto plan = [&](size_t slot) {
      const auto value = budget->reclaim_plan(slot);
      return std::vector<uint64_t>{value.empty_bytes, value.cache_bytes,
                                   value.running_bytes};
    };
    using Tiers = std::vector<uint64_t>;
    // 5 short: the lowest priority's empty pages cover it.
    budget->set_demand(high, 15);
    assert(plan(low) == (Tiers{5, 0, 0}) && plan(mid) == (Tiers{0, 0, 0}));
    // 20 short: every empty page goes before any cache, lowest priority
    // first within each tier.
    budget->set_demand(high, 30);
    assert(plan(low) == (Tiers{5, 10, 0}) && plan(mid) == (Tiers{3, 2, 0}));
    assert(plan(high) == (Tiers{0, 0, 0}));
    // 50 short: after all lower empty pages and cache (38), high's own cache
    // (6) goes before any running request is preempted (6 more).
    budget->set_demand(high, 60);
    assert(plan(low) == (Tiers{5, 10, 6}) && plan(mid) == (Tiers{3, 20, 0}));
    const auto state = budget->query_control("low");
    assert(state.reclaim_bytes == 21 && state.reclaim_running_bytes == 6);
    assert(state.empty_bytes == 5 && state.cache_bytes == 10);
    // A floor caps everything an instance gives: with a min of 25, mid gives
    // 5 of its 30 and low makes up the rest by preemption.
    auto writer = GpuBudget::open_control(ledger);
    const auto mid_generation = writer->query_control("mid").generation;
    ControlUpdate floor;
    floor.min_bytes = 25;
    assert(writer->publish_control("mid", floor, mid_generation).status ==
           "accepted");
    assert(plan(mid) == (Tiers{3, 2, 0}) && plan(low) == (Tiers{5, 10, 24}));
    assert(budget->reclaim_plan(mid).limit_bytes == 5);
    assert(budget->query_control("mid").reclaim_limit_bytes == 5);
    floor.min_bytes = 0;
    assert(writer->publish_control("mid", floor, mid_generation).status ==
           "accepted");
    // Pages low already released count as freed: with 4 of them, 15 needs
    // only 1 more, from low's empty pages. A scheduler that drives workers
    // posts these levels by instance name and generation.
    const auto generation = writer->query_control("low").generation;
    assert(writer->post_reclaimable("low", generation, 5, 10, 4));
    assert(!writer->post_reclaimable("low", generation + 1, 0, 0, 0));
    writer.reset();
    budget->set_demand(high, 15);
    assert(plan(low) == (Tiers{1, 0, 0}));
    budget->set_reclaimable(low, 5, 10, 0);
    // Two requesters: high is served first, from low's empty pages; mid's
    // demand of 10 then fits nowhere but low's cache.
    budget->set_demand(mid, 10);
    assert(plan(low) == (Tiers{5, 10, 0}) && plan(mid) == (Tiers{0, 0, 0}));
    // Nothing is stored: once the demands fit, nobody releases anything.
    budget->set_demand(high, 0);
    budget->set_demand(mid, 0);
    assert(plan(low) == (Tiers{0, 0, 0}) && plan(mid) == (Tiers{0, 0, 0}));
    held.clear();
    budget.reset();
    unlink(ledger.c_str());
  }
  {
    // Headroom asks for memory like a demand, on a 100-byte GPU with 20 free.
    // low (priority 0) holds 60: 5 empty, 10 cache, 45 running. high (1) is
    // idle, with demand 0, and holds 20, 4 of it its own cache.
    const auto ledger = std::string(directory) + "/headroom";
    auto budget = GpuBudget::connect(ledger, [] { return 100; });
    auto low = budget->register_pool("low", 0, InstancePolicy{0, 0, 0});
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 1, 0});
    for (auto slot : {low, high}) {
      budget->configure_control_pool(slot, 100, 1, true);
      budget->ready_control_pool(slot);
    }
    std::vector<std::unique_ptr<BudgetReceipt>> held;
    auto hold = [&](size_t slot, uint64_t bytes) {
      auto grant = budget->grant(slot, bytes);
      held.push_back(grant->take(bytes));
      grant->finish();
    };
    hold(low, 60);
    hold(high, 20);
    budget->set_reclaimable(low, 5, 10, 0);
    budget->set_reclaimable(high, 0, 4, 0);
    auto plan = [&](size_t slot) {
      const auto value = budget->reclaim_plan(slot);
      return std::vector<uint64_t>{value.empty_bytes, value.cache_bytes,
                                   value.running_bytes};
    };
    using Tiers = std::vector<uint64_t>;
    auto writer = GpuBudget::open_control(ledger);
    const auto generation = writer->query_control("high").generation;
    auto set_headroom = [&](uint64_t bytes) {
      ControlUpdate update;
      update.headroom_bytes = bytes;
      assert(writer->publish_control("high", update, generation).status ==
             "accepted");
    };
    // Free memory covers a headroom of 20, so nobody is asked.
    set_headroom(20);
    assert(plan(low) == (Tiers{0, 0, 0}));
    // 5 short: low's empty pages cover it.
    set_headroom(25);
    assert(plan(low) == (Tiers{5, 0, 0}) && plan(high) == (Tiers{0, 0, 0}));
    // 20 short: low's empty pages and cache go first, then high's own cache
    // (4) spares low's running requests that much, so 1 is preempted.
    set_headroom(40);
    assert(plan(low) == (Tiers{5, 10, 1}) && plan(high) == (Tiers{0, 0, 0}));
    assert(writer->query_control("low").reclaim_bytes == 16);
    // The need is max(headroom, demand), as in the watermark, not the sum.
    set_headroom(25);
    budget->set_demand(high, 30);
    assert(plan(low) == (Tiers{5, 5, 0}));
    budget->set_demand(high, 0);
    // Equal priorities ask nothing of each other.
    ControlUpdate equal;
    equal.priority = 0;
    assert(writer->publish_control("high", equal, generation).status ==
           "accepted");
    assert(plan(low) == (Tiers{0, 0, 0}));
    writer.reset();
    held.clear();
    budget.reset();
    unlink(ledger.c_str());
  }
  {
    // An unlimited runtime max must not reserve beyond virtual pool capacity.
    const auto ledger = std::string(directory) + "/demand-capacity";
    auto budget = GpuBudget::connect(ledger, [] { return 40; });
    auto low = budget->register_pool("low", 0);
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 1, 0});
    budget->configure_control_pool(high, 20, 2, true);
    auto grant = budget->grant(high, 20);
    auto held = grant->take(20);
    grant->finish();
    budget->set_demand(high, 10);
    assert(budget->snapshot(low).watermark_bytes == 0);
    assert(budget->query_control("high").shortfall_bytes == 0);
    budget->grant(low, 15)->finish();
    // All pools of the instance contribute, not just the posting pool.
    auto sibling = budget->register_pool("high", 1);
    budget->configure_control_pool(sibling, 6, 2, true);
    assert(budget->snapshot(low).watermark_bytes == 6);
    assert(budget->query_control("high").shortfall_bytes == 6);
    budget->ready_control_pool(high);
    budget->ready_control_pool(sibling);
    assert(budget->set_instance_limit(high, 24, 1) == "accepted");
    assert(budget->snapshot(low).watermark_bytes == 4);
    assert(budget->set_instance_limit(high, UINT64_MAX, 2) == "accepted");
    assert(budget->snapshot(low).watermark_bytes == 6);
    // A configured zero pool differs from unknown/unconfigured geometry.
    auto empty = budget->register_pool("empty", 0, InstancePolicy{0, 1, 0});
    budget->configure_control_pool(empty, 0, 2, true, 0, false);
    budget->set_demand(empty, 100);
    assert(budget->query_control("empty").shortfall_bytes == 0);
    assert(budget->snapshot(low).watermark_bytes == 6);
    held->release();
    held.reset();
    assert(budget->snapshot(low).watermark_bytes == 10);
    budget->set_demand(high, 100);
    assert(budget->set_instance_limit(high, 24, 3) == "accepted");
    // Proportional page-rounded targets are 18 + 4, not the raw limit 24.
    assert(budget->snapshot(low).watermark_bytes == 22);
    assert(budget->query_control("high").shortfall_bytes == 22);
    budget.reset();
    unlink(ledger.c_str());
  }
  for (uint64_t dead_charge : {0u, 6u}) {
    const auto ledger = std::string(directory) + "/dead-demand-capacity";
    auto budget = GpuBudget::connect(ledger, [] { return 100; });
    auto low = budget->register_pool("low", 0);
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 1, 0});
    budget->configure_control_pool(high, 20, 2, true);
    auto grant = budget->grant(high, 20);
    auto held = grant->take(20);
    grant->finish();
    const pid_t child = fork();
    assert(child >= 0);
    if (child == 0) {
      auto other = GpuBudget::connect(ledger, [] { return 100; });
      auto sibling = other->register_pool("high", 1);
      other->configure_control_pool(sibling, 20, 2, true);
      auto child_grant = other->grant(sibling, dead_charge);
      auto child_held = child_grant->take(dead_charge);
      child_grant->finish();
      _exit(0); // Preserve the pool entry and charge; release only its lease.
    }
    int status = 0;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) &&
           WEXITSTATUS(status) == 0);
    budget->set_demand(high, 100);
    assert(budget->snapshot(low).watermark_bytes == 0);
    assert(budget->query_control("high").shortfall_bytes == 0);
    assert(budget->query_control("high").charged_bytes == 20 + dead_charge);
    held->release();
    // Dead charges remain accounted for, but do not reduce the 20 bytes
    // that the live pool can map again after its confirmed release.
    assert(budget->snapshot(low).watermark_bytes == 20);
    assert(budget->query_control("high").charged_bytes == dead_charge);
    held.reset();
    budget.reset();
    unlink(ledger.c_str());
  }
  {
    // One in-flight refund cannot cover two distinct priority reservations.
    const auto ledger = std::string(directory) + "/releasing-watermarks";
    auto budget = GpuBudget::connect(ledger, [] { return 100; });
    auto low = budget->register_pool("low", 0);
    budget->configure_control_pool(low, 100, 1, true);
    auto grant = budget->grant(low, 100);
    auto held = grant->take(100);
    grant->finish();
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 2, 0});
    auto mid = budget->register_pool("mid", 0, InstancePolicy{0, 1, 0});
    budget->configure_control_pool(high, 100, 1, true);
    budget->configure_control_pool(mid, 100, 1, true);
    budget->set_demand(high, 20);
    budget->set_demand(mid, 20);
    budget->set_reclaimable(low, 0, 0, 20);
    assert(budget->snapshot(mid).watermark_bytes == 20);
    assert(budget->reclaim_plan(low).running_bytes == 20);
    budget->set_reclaimable(low, 0, 0, 40);
    assert(budget->reclaim_plan(low).total() == 0);
    held.reset();
    budget.reset();
    unlink(ledger.c_str());
  }
  for (int tier = 0; tier < 3; ++tier) {
    for (uint64_t minimum : {15u, 0u}) {
      const auto ledger = std::string(directory) + "/subpage-floor";
      auto budget = GpuBudget::connect(ledger, [] { return 32; });
      auto low = budget->register_pool("low", 0, InstancePolicy{minimum, 0, 0});
      auto mid = budget->register_pool("mid", 0, InstancePolicy{0, 1, 0});
      auto high = budget->register_pool("high", 0, InstancePolicy{0, 2, 0});
      for (auto slot : {low, mid, high})
        budget->configure_control_pool(slot, 64, 16, true);
      auto first = budget->grant(low, 16);
      auto low_held = first->take(16);
      first->finish();
      auto second = budget->grant(mid, 16);
      auto mid_held = second->take(16);
      second->finish();
      for (auto slot : {low, mid})
        budget->set_reclaimable(slot, tier == 0 ? 16 : 0, tier == 1 ? 16 : 0,
                                0);
      budget->set_demand(high, 1);
      for (int round = 0; round < 3; ++round) {
        // A byte ask must pass the victim that cannot release a whole page.
        assert(budget->reclaim_plan(low).total() == (minimum ? 0 : 1));
        assert(budget->reclaim_plan(mid).total() == (minimum ? 1 : 0));
        assert(budget->reclaim_plan(low).limit_bytes == (minimum ? 1 : 16));
      }
      low_held.reset();
      mid_held.reset();
      budget.reset();
      unlink(ledger.c_str());
    }
  }
  {
    const auto ledger = std::string(directory) + "/live-release-unit";
    auto budget = GpuBudget::connect(ledger, [] { return 64; });
    auto large = budget->register_pool("low", 0, InstancePolicy{15, 0, 0});
    auto small = budget->register_pool("low", 1);
    auto mid = budget->register_pool("mid", 0, InstancePolicy{0, 1, 0});
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 2, 0});
    budget->configure_control_pool(large, 32, 16, true);
    budget->configure_control_pool(small, 16, 1, true, 0, true);
    budget->configure_control_pool(mid, 48, 1, true);
    auto first = budget->grant(large, 16);
    auto held = first->take(16);
    first->finish();
    auto second = budget->grant(mid, 47);
    auto mid_held = second->take(47);
    second->finish();
    budget->set_reclaimable(large, 16, 0, 0);
    budget->set_reclaimable(mid, 47, 0, 0);
    budget->set_demand(high, 2);
    // Empty small pools cannot make a sub-page remainder executable.
    assert(budget->reclaim_plan(large).total() == 0);
    assert(budget->reclaim_plan(mid).total() == 1);
    budget->set_demand(high, 0);
    auto third = budget->grant(small, 1);
    auto null_held = third->take(1);
    third->finish();
    budget->set_demand(high, 2);
    // Its only page is the native null reservation, still not releasable.
    assert(budget->reclaim_plan(large).total() == 0);
    assert(budget->reclaim_plan(mid).total() == 2);
    mid_held->release();
    auto fourth = budget->grant(small, 1);
    auto small_held = fourth->take(1);
    fourth->finish();
    budget->set_demand(high, 64);
    // A real small page must remain eligible alongside a larger sibling.
    assert(budget->reclaim_plan(large).total() > 0);
    held.reset();
    null_held.reset();
    small_held.reset();
    mid_held.reset();
    budget.reset();
    unlink(ledger.c_str());
  }
  {
    const auto ledger = std::string(directory) + "/shared-page-asks";
    auto budget = GpuBudget::connect(ledger, [] { return 32; });
    auto low = budget->register_pool("low", 0);
    auto spare = budget->register_pool("spare", 0, InstancePolicy{0, 1, 0});
    auto high = budget->register_pool("high", 0, InstancePolicy{0, 2, 0});
    auto highest = budget->register_pool("highest", 0, InstancePolicy{0, 3, 0});
    budget->configure_control_pool(low, 16, 16, true);
    budget->configure_control_pool(spare, 16, 16, true);
    auto first = budget->grant(low, 16);
    auto low_held = first->take(16);
    first->finish();
    auto second = budget->grant(spare, 16);
    auto spare_held = second->take(16);
    second->finish();
    budget->set_reclaimable(low, 16, 0, 0);
    budget->set_reclaimable(spare, 16, 0, 0);
    budget->set_demand(high, 1);
    budget->set_demand(highest, 1);
    // Both byte asks fit in the same page; do not also reclaim from spare.
    assert(budget->reclaim_plan(low).empty_bytes == 2);
    assert(budget->reclaim_plan(spare).total() == 0);
    low_held.reset();
    spare_held.reset();
    budget.reset();
    unlink(ledger.c_str());
  }
  test_pool_reclaim(directory);
  test_mixed_shrinkable_pools(directory);
  unlink(path.c_str());
  std::filesystem::remove_all(directory);
}
