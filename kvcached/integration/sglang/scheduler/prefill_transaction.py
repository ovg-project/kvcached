# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Rollback unpublished native prefill pages, rows and admission pins.

An existing prefix tail is borrowed, so out_cache_loc is not a rollback list.
The backing adapter journals the native allocator's newly selected page IDs.
"""

from contextlib import ExitStack, contextmanager
from functools import wraps
from threading import get_ident

from .rank_plan import request_slot


class PrefillAllocationMiss(RuntimeError):
    """An allocator explicitly returned None before forward."""


class PrefillPrepareDeferred(RuntimeError):
    """Every rank returned its unpublished allocations; restore admission."""


_MISSING = object()


def _snapshot(obj, names):
    return {name: getattr(obj, name, _MISSING) for name in names}


def _restore(obj, values):
    for name, value in values.items():
        if value is _MISSING:
            if hasattr(obj, name):
                delattr(obj, name)
        else:
            setattr(obj, name, value)


class _QsaPrefillPages:
    def __init__(self, batch, index):
        self.requests = batch.reqs
        self.index = index
        self.journal = []
        self.session_handoffs = []

    @contextmanager
    def recording(self):
        from kvcached.integration.sglang.patches import (
            KVCachePoolExhausted,
            _sglang_batch_allocation_zone,
        )

        with _sglang_batch_allocation_zone(requests=self.requests, session_handoffs=self.session_handoffs) as self.journal:
            try:
                yield
            except KVCachePoolExhausted as exc:
                raise PrefillAllocationMiss(str(exc)) from exc

    def rollback(self):
        from kvcached.integration.sglang.patches import _sglang_return_journaled_blocks

        # Preparation writes the request table on the scheduler stream and
        # can zero new index tiles on the forward stream before the vote.
        self.index.fence_unpublished_writes()
        # Freeing these full page IDs also releases their compressed-index tiles.
        _sglang_return_journaled_blocks(self.journal)


class PrefillAllocationTransaction:
    @classmethod
    def create(cls, batch):
        allocator = getattr(batch, "token_to_kv_pool_allocator", None)
        pool = getattr(batch, "req_to_token_pool", None)
        begin = getattr(allocator, "_kvcached_prepare_transaction", None)
        if pool is None or getattr(pool, "_aux_cache", None) is not None:
            return None
        if begin is not None:
            if hasattr(pool, "mamba_allocator"):
                return None
            return cls(batch, begin())
        get_cache = getattr(allocator, "get_kvcache", None)
        index = getattr(get_cache(), "_kvcached_qsa_index", None) if get_cache else None
        if index is None:
            return None
        from kvcached.integration.sglang.patches import _prefill_entry_state

        return cls(batch, _QsaPrefillPages(batch, index), [_prefill_entry_state(r) for r in batch.reqs])

    def __init__(self, batch, pages, qsa_held=None):
        self.batch, self.pages, self.qsa_held = batch, pages, qsa_held
        self.stack = ExitStack()
        self.owner = get_ident()
        self.requests = [
            (
                req,
                request_slot(req),
                _snapshot(
                    req,
                    (
                        "extend_batch_idx",
                        "cached_tokens",
                        "cached_tokens_device",
                        "cached_tokens_host",
                        "cached_tokens_storage",
                        "already_computed",
                        "is_retracted",
                        "_cache_breakdown_computed",
                        "kv",
                    ),
                ),
                _snapshot(
                    req.kv,
                    (
                        "req_pool_idx",
                        "kv_allocated_len",
                        "kv_committed_len",
                        "mamba_last_track_seqlen",
                        "mamba_last_track_idx",
                        "mamba_next_track_idx",
                    ),
                ),
            )
            for req in batch.reqs
        ]

    def __enter__(self):
        try:
            self.stack.enter_context(self.pages if self.qsa_held is None else self.pages.recording())
            for obj, name in (
                (self.batch.token_to_kv_pool_allocator, "alloc_extend"),
                (self.batch.req_to_token_pool, "alloc"),
            ):
                original = getattr(obj, name)
                previous = _snapshot(obj, (name,)) if name in vars(obj) else {name: _MISSING}

                @wraps(original)
                def checked(*args, _original=original, _name=name, **kwargs):
                    result = _original(*args, **kwargs)
                    if result is None and get_ident() == self.owner:
                        raise PrefillAllocationMiss(f"{_name} returned None")
                    return result

                setattr(obj, name, checked)
                self.stack.callback(_restore, obj, previous)
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def commit(self):
        if self.qsa_held is not None:
            for handoff in self.pages.session_handoffs:
                handoff()

    def rollback(self):
        self.pages.rollback()
        pool = self.batch.req_to_token_pool
        if self.qsa_held is not None:
            from kvcached.integration.sglang.patches import _release_prefill_allocations

            _release_prefill_allocations(pool, self.qsa_held)
        for req, old_slot, req_state, kv_state in self.requests:
            if self.qsa_held is None and old_slot is None and request_slot(req) is not None:
                pool.free(req)
            _restore(req, req_state)
            _restore(req.kv, kv_state)
        # Eviction and cache loading are real. Keep their state; only entries
        # beyond the restored committed cursor are discarded and overwritten.


class PrefillScheduleSnapshot:
    """Restore queue/chunk membership and release only this pass's pins."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.waiting = list(scheduler.waiting_queue)
        self.chunk = scheduler.chunked_req
        reqs = self.waiting + ([self.chunk] if self.chunk is not None else [])
        self.requests = [
            (
                req,
                _snapshot(
                    req,
                    (
                        "extend_range",
                        "extend_end",
                        "prefix_len",
                        "inflight_middle_chunks",
                        "lock_receipt",
                        "lock",
                        "swa_uuid_for_lock",
                        "skip_lock_node_ids",
                    ),
                ),
            )
            for req in reqs
        ]
        self.cow_state = [
            (req.kv, _snapshot(req.kv, ("mamba_cow_src_index", "mamba_needs_clear")))
            for req in reqs if hasattr(getattr(req, "kv", None), "mamba_cow_src_index")
        ]
        self.admitted = []

    def record_admission(self, req):
        if hasattr(req, "lock"):
            self.admitted.append((req.last_node, req.lock, True))
        else:
            self.admitted.append((req.last_node, req.lock_receipt, False))

    def rollback(self, running_batch):
        for node, receipt, bound_lock in reversed(self.admitted):
            if bound_lock:
                self.scheduler.tree_cache.unlock(receipt)
            elif receipt is None:
                self.scheduler.tree_cache.dec_lock_ref(node)
            else:
                self.scheduler.tree_cache.dec_lock_ref(node, receipt)
        indexed = hasattr(self.scheduler, "chunked_reqs")
        if indexed:
            from sglang.srt.managers.scheduler_components.request_list import move

            # In 1.0 admission moves live requests between lists. The retirer
            # clears ownership after sending an abort, which rollback cannot undo.
            waiting = self.scheduler.waiting_queue
            live = [req for req in self.waiting if req.owner_list is not None]
            move([req for req in live if req.owner_list is not waiting], waiting)
            waiting.reorder(live)
            chunks = self.scheduler.chunked_reqs
            if (
                self.chunk is not None
                and self.chunk.owner_list is not None
                and self.chunk.owner_list is not chunks
            ):
                move([self.chunk], chunks)
        else:
            self.scheduler.waiting_queue = self.waiting
            self.scheduler.chunked_req = self.chunk
        for req, state in self.requests:
            if indexed and req.owner_list is None:
                continue
            _restore(req, state)
        for kv, state in self.cow_state:
            _restore(kv, state)
        running_batch.batch_is_full = False
