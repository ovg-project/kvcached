# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import sys
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

import kvcached
from kvcached.integration.vllm import model_runner_v2 as adapter


def patched_worker(warmup):
    class Worker:
        def get_supported_kv_cache_layouts(self):
            return ["LBNHC"]

    module = SimpleNamespace(Worker=Worker, warmup_kernels=warmup)
    assert adapter.KVLayoutV2Patch().apply(module)
    return module


@dataclass
class RingConfig:
    kv_cache_groups: list
    num_blocks: int


@pytest.fixture
def warmup_rank(monkeypatch):
    runner = SimpleNamespace(device=0, decode_query_len=1, is_pooling_model=False,
                             vllm_config=SimpleNamespace(num_scheduled_spec_tokens=0),
                             scheduler_config=SimpleNamespace(max_num_seqs=4),
                             kv_cache_config=RingConfig([SimpleNamespace(manager_config=object())], 100))
    monkeypatch.setattr(adapter, "enable_kvcached", lambda: True)
    monkeypatch.setattr(adapter, "has_request_local_ring", lambda _: True)
    monkeypatch.setattr(adapter, "cache_geometry", lambda _: SimpleNamespace(page_bytes=6, physical_page_size=10, num_pools=3))
    events = Mock()
    events.agree.side_effect = lambda local: local
    events.ops.kv_mapping_page_size.return_value = 30
    monkeypatch.setattr(torch.cuda, "mem_get_info", Mock(side_effect=AssertionError("native owns both headroom reads")))
    events.ops.unmap_from_kv_tensors.return_value = True
    counter = Mock(return_value=1)
    sizing = SimpleNamespace(_WarmupBlockIds=object, _warmup_block_counter=lambda _: counter,
                             _cap_num_warmup_reqs=lambda _, requests, length: requests)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.warmup", sizing)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", SimpleNamespace(_min_across_ranks=events.agree))
    monkeypatch.setattr(kvcached, "vmm_ops", events.ops, raising=False)
    monkeypatch.setattr(torch.cuda, "synchronize", events.sync)
    return runner, events, counter


def test_warmup_prepares_all_ranks_before_native_forward(warmup_rank):
    runner, events, counter = warmup_rank
    config = runner.kv_cache_config
    events.ops.map_to_kv_tensors_with_result.return_value = True, [30, 60]  # zero was already owned
    events.agree.side_effect = lambda local: min(local, 3)

    def warmup(model_runner, worker_execute_model, worker_sample_tokens):
        assert model_runner.kv_cache_config.num_blocks == 3
        worker_execute_model("prefill")
        worker_execute_model("decode")
        raise RuntimeError("decode failed")

    with pytest.raises(RuntimeError, match="decode failed"):
        patched_worker(warmup).warmup_kernels(runner, events.execute, None)
    counter.assert_called_once_with(5, config.kv_cache_groups[0])
    assert runner.kv_cache_config is config
    assert events.mock_calls == [
        call.ops.kv_mapping_page_size(group_id=0), call.sync(0),
        call.ops.map_to_kv_tensors_with_result([0, 30, 60], 0, bounded=True), call.agree(5),
        call.ops.unmap_from_kv_tensors([60], 0), call.agree(1),
        call.execute("prefill"), call.execute("decode"),
        call.sync(0), call.ops.unmap_from_kv_tensors([30], 0),
    ]


@pytest.mark.parametrize('reason', ['capacity_exhausted: GPU watermark',
                                    'capacity_exhausted: physical page allocation failed in CUDA: out of memory',
                                    'capacity_exhausted: physical page allocation failed in HIP: out of memory'])
def test_denied_grant_retries_before_any_forward(warmup_rank, reason):
    runner, events, _ = warmup_rank
    config = runner.kv_cache_config
    events.ops.map_to_kv_tensors_with_result.side_effect = [
        RuntimeError(reason), (True, [])]

    def warmup(model_runner, execute, sample):
        assert model_runner.kv_cache_config.num_blocks == 1
        return execute("one request")

    result = patched_worker(warmup).warmup_kernels(runner, events.execute, None)
    assert result is events.execute.return_value
    assert runner.kv_cache_config is config
    assert events.mock_calls == [
        call.ops.kv_mapping_page_size(group_id=0), call.sync(0),
        call.ops.map_to_kv_tensors_with_result([0, 30, 60], 0, bounded=True),

        call.ops.map_to_kv_tensors_with_result([0], 0, bounded=True), call.agree(1), call.agree(1),
        call.execute("one request"),
    ]


@pytest.mark.parametrize("local_error", [None, "mapping state inconsistent", "capacity_exhausted: no page fits",
    "physical page allocation failed in CUDA: invalid argument",
    "state_inconsistency: physical page allocation failed in CUDA: out of memory; rollback failed: release"])
def test_terminal_grant_failure_aborts_every_rank_before_forward(warmup_rank, local_error):
    runner, events, _ = warmup_rank
    native = Mock()
    events.agree.side_effect = lambda _: 0
    if local_error:
        events.ops.map_to_kv_tensors_with_result.side_effect = RuntimeError(local_error)
    else:
        events.ops.map_to_kv_tensors_with_result.return_value = True, [30]
    with pytest.raises(RuntimeError, match=local_error or "Another rank"):
        patched_worker(native).warmup_kernels(runner, None, None)
    native.assert_not_called()
    events.agree.assert_called_once_with(0 if local_error else 5)
    if local_error:
        expected_calls = 2 if local_error.startswith("capacity_exhausted:") else 1
        assert events.ops.map_to_kv_tensors_with_result.call_count == expected_calls
        events.ops.unmap_from_kv_tensors.assert_not_called()
    else:
        events.ops.unmap_from_kv_tensors.assert_called_once_with([30], 0)


@pytest.mark.parametrize("groups", [[], [SimpleNamespace()], [SimpleNamespace(manager_config=object())]])
def test_non_ring_warmup_forwards_native_arguments(monkeypatch, groups):
    runner = SimpleNamespace(kv_cache_config=SimpleNamespace(kv_cache_groups=groups))
    monkeypatch.setattr(adapter, "enable_kvcached", lambda: True)
    monkeypatch.setattr(adapter, "has_request_local_ring", lambda _: False)
    native = Mock()
    execute, sample = Mock(), Mock()
    result = patched_worker(native).warmup_kernels(
        model_runner=runner, worker_execute_model=execute, worker_sample_tokens=sample)
    assert result is native.return_value
    native.assert_called_once_with(runner, execute, sample)

@pytest.mark.parametrize(("redirect", "expected"), [(False, 3), (True, 1)])
def test_rc0_consecutive_ids_require_reachable_extent(warmup_rank, redirect, expected):
    runner, events, _ = warmup_rank
    del sys.modules["vllm.v1.worker.gpu.warmup"]._WarmupBlockIds
    runner.block_tables = SimpleNamespace(redirect_writes_to_null_block=redirect)
    events.ops.map_to_kv_tensors_with_result.side_effect = lambda offsets, group, **kwargs: (True, offsets[1:])
    events.agree.side_effect = lambda local: min(local, 3)
    native = Mock(side_effect=lambda runner, *_: runner.kv_cache_config.num_blocks)
    assert patched_worker(native).warmup_kernels(runner, None, None) == expected
    if redirect:
        events.ops.map_to_kv_tensors_with_result.assert_called_once_with([0], 0, bounded=True)
        events.ops.unmap_from_kv_tensors.assert_not_called()


def test_rc0_rejects_even_one_request_when_only_sentinel_fits(warmup_rank):
    runner, events, _ = warmup_rank
    del sys.modules["vllm.v1.worker.gpu.warmup"]._WarmupBlockIds
    events.ops.map_to_kv_tensors_with_result.side_effect = RuntimeError("capacity_exhausted: no grant")
    native = Mock()
    with pytest.raises(RuntimeError, match="capacity_exhausted"):
        patched_worker(native).warmup_kernels(runner, None, None)
    assert events.ops.map_to_kv_tensors_with_result.call_args_list == [call([0, 30, 60], 0, bounded=True),
                                                                    call([0, 30], 0, bounded=True)]
    native.assert_not_called()


def test_owned_extent_uses_bounded_grant(warmup_rank):
    runner, events, _ = warmup_rank
    events.ops.map_to_kv_tensors_with_result.return_value = True, []
    native = Mock()
    patched_worker(native).warmup_kernels(runner, None, None)
    native.assert_called_once()
    events.ops.map_to_kv_tensors_with_result.assert_called_once_with([0, 30, 60], 0, bounded=True)
    events.ops.unmap_from_kv_tensors.assert_not_called()


@pytest.mark.parametrize("local_failure", [False, True])
def test_surplus_release_failure_stops_every_rank(warmup_rank, local_failure):
    runner, events, _ = warmup_rank
    config = runner.kv_cache_config
    events.ops.map_to_kv_tensors_with_result.return_value = True, [30, 60]
    events.agree.side_effect = [3, 0]
    if local_failure:
        events.ops.unmap_from_kv_tensors.side_effect = [RuntimeError("release failed"), True]
    native = Mock()
    with pytest.raises(RuntimeError, match="release failed" if local_failure else "Another rank"):
        patched_worker(native).warmup_kernels(runner, None, None)
    native.assert_not_called()
    assert runner.kv_cache_config is config
    assert events.ops.unmap_from_kv_tensors.call_args_list == [
        call([60], 0), call([30, 60] if local_failure else [30], 0)]


@pytest.mark.parametrize("forward_fails", [False, True])
def test_no_collective_after_forward_or_cleanup_failure(warmup_rank, forward_fails):
    runner, events, _ = warmup_rank
    config = runner.kv_cache_config
    events.ops.map_to_kv_tensors_with_result.return_value = True, [30]
    events.agree.side_effect = [5, 1]
    native = Mock(side_effect=RuntimeError("forward failed") if forward_fails else None)
    if not forward_fails:
        events.ops.unmap_from_kv_tensors.side_effect = RuntimeError("final release failed")
    with pytest.raises(RuntimeError, match="forward failed" if forward_fails else "final release failed"):
        patched_worker(native).warmup_kernels(runner, None, None)
    native.assert_called_once()
    assert runner.kv_cache_config is config
    assert events.agree.call_args_list == [call(5), call(1)]


@pytest.mark.parametrize("refreshed", [False, True])
@pytest.mark.parametrize("first", ["shared KV budget", "live GPU headroom"])
def test_minimum_denial_retries_only_after_refresh(warmup_rank, refreshed, first):
    runner, events, _ = warmup_rank
    runner.kv_cache_config.num_blocks = 1
    events.ops.recalibrate_physical_budget.return_value = refreshed
    events.ops.map_to_kv_tensors_with_result.side_effect = [
        RuntimeError(f"capacity_exhausted: {first} would be exceeded"),
        RuntimeError("capacity_exhausted: live GPU headroom would be crossed"),
    ]
    with pytest.raises(RuntimeError, match="live GPU headroom" if refreshed else first):
        patched_worker(events.execute).warmup_kernels(runner, None, None)
    events.ops.recalibrate_physical_budget.assert_called_once_with(group_id=0, wait=True)
    calls = [call([0], 0, bounded=True)]
    if refreshed:
        calls.append(call([0], 0, bounded=True))
    assert events.ops.map_to_kv_tensors_with_result.call_args_list == calls
    events.execute.assert_not_called()


@pytest.mark.parametrize("reason", [
    "capacity_exhausted: instance limit",
    "capacity_exhausted: physical page allocation failed in CUDA: out of memory",
    "state_inconsistency: map rollback failed",
])
def test_hard_minimum_failure_does_not_refresh(warmup_rank, reason):
    runner, events, _ = warmup_rank
    runner.kv_cache_config.num_blocks = 1
    events.ops.map_to_kv_tensors_with_result.side_effect = RuntimeError(reason)
    with pytest.raises(RuntimeError, match=reason):
        patched_worker(events.execute).warmup_kernels(runner, None, None)
    events.ops.map_to_kv_tensors_with_result.assert_called_once_with([0], 0, bounded=True)
    events.ops.recalibrate_physical_budget.assert_not_called()
    events.execute.assert_not_called()
