# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Coordinate QSA radix checkpoint reservation and reclamation."""

from contextvars import ContextVar
from functools import wraps
from weakref import finalize

_checkpoint: ContextVar = ContextVar("kvcached_qsa_checkpoint", default=None)


def reclaim_for_retry(batch, local_miss, runtime):
    """After all ranks rolled back, reclaim only a jointly fundable retry."""
    shortfall, evictable, error = 0, 0, None
    try:
        state = getattr(batch.token_to_kv_pool_allocator, "state", None)
        # INT8 checkpoints cannot pay for requests in the working-state pool.
        if state is not None and getattr(state, "ckpt_pool", None) is None:
            cache, table = batch.tree_cache, batch.req_to_token_pool
            if table.holds_state_slots and cache.supports_mamba() and not cache.request_mamba_only:
                needed = sum(state.pending_request_slots(table, req) for req in batch.reqs)
                shortfall = max(0, needed - state.slots.schedulable_available_size())
                rows = sum(getattr(req.kv, "req_pool_idx", None) is None for req in batch.reqs)
                # A row miss or a failed take despite sufficient space cannot
                # be solved by discarding cached state.
                if rows <= table.available_size() and (shortfall or not local_miss):
                    if getattr(cache, "has_pinned_device_slots", False):
                        evictable = cache.mamba_evictable_size(include_pinned=False)
                    else:
                        evictable = cache.mamba_evictable_size()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    offers = runtime.exchange("qsa.reclaim_capacity", (shortfall, evictable), error=error)
    count = max(need for need, _ in offers)
    if not count or count > min(available for _, available in offers):
        return False

    # Use an explicit, common count. evict_for_alloc would independently
    # subtract each rank's free slots and leave different prefixes behind.
    freed = 0
    try:
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams

        freed = batch.tree_cache.evict(EvictParams(mamba_num=count)).mamba_num_evicted
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return runtime.agree("qsa.reclaim_result", freed, error=error) >= count


class CheckpointSlots:
    def __init__(self, req, storage, sub_pool):
        self.storage = storage
        self.sub_pool = sub_pool
        self.slots = {}
        # Aborts and session handoffs may bypass the radix checkpoint callback.
        self.cleanup = finalize(req, self.release)
        # finalize.atexit has a setter despite its empty __slots__ in typeshed.
        self.cleanup.atexit = False  # type: ignore[misc]

    def release(self):
        if "state" in self.slots:
            self.storage.free_state_slots(self.sub_pool, self.slots.pop("state"))
        if "quantized" in self.slots:
            self.storage.free_checkpoints(self.sub_pool, self.slots.pop("quantized"))

    def reserve(self, name):
        if name not in self.slots:
            slot = (self.storage.take_state_slots(self.sub_pool, 1) if name == "state"
                    else self.storage.take_checkpoint_slot(self.sub_pool))
            if slot is None:
                return False
            self.slots[name] = slot
        return True


def reserve_checkpoints(batch, exchange):
    """Peers may disagree on capacity. Keep only grants every stage acquired."""
    reqs = batch.reqs
    offers: list[tuple[str, ...] | None] = []
    error = None
    evictable = 0
    try:
        cache = getattr(batch, "tree_cache", None)
        components = getattr(cache, "components", {})
        mamba = next((v for k, v in components.items() if k.name == "MAMBA"), None)
        if mamba is not None:
            patch_checkpoint_component(type(mamba))
        session = getattr(cache, "session", None)
        session_tree = getattr(session, "checkpoints_into_tree", None)
        if session_tree is not None:
            _patch_session(type(session))
        for req in reqs:
            if (cache is None or mamba is None or cache.disable or getattr(req, "skip_radix_cache_insert", False)
                    or (session_tree is not None and not session_tree(req))):
                offers.append(None)
                continue
            wanted = []
            if batch.forward_mode.is_extend() and mamba.checkpoint_takes_state_slot(req):
                wanted.append("state")
            if mamba.quantizes_checkpoints:
                # The native result processor cannot finish a middle chunk.
                # Its optional checkpoint uses the same branching/grid policy
                # as the radix tree. Never recycle a cached state for a chunk
                # which the tree will decline to insert.
                middle = req is getattr(batch, "chunked_req", None)
                if middle:
                    end = min(len(req.full_untruncated_fill_ids), req.extend_end)
                    tracked = req.kv.mamba_last_track_seqlen if cache.enable_mamba_extra_buffer else end
                    if tracked is None or mamba._defers_checkpoint(req, end, tracked):
                        offers.append(None)
                        continue
                wanted.append("quantized")
            if not wanted:
                offers.append(None)
                continue
            grant = getattr(req, "_kvcached_checkpoint", None)
            if grant is None:
                grant = CheckpointSlots(req, *mamba._state())
                req._kvcached_checkpoint = grant
            if "state" in wanted and not grant.reserve("state"):
                offers.append(())
            elif "quantized" in wanted and not grant.reserve("quantized"):
                offers.append((*wanted, "retry"))
            else:
                offers.append(tuple(wanted))
        if cache is not None and any(offer and "quantized" in offer for offer in offers):
            evictable = cache.mamba_evictable_size()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    try:
        ballots = exchange("qsa.checkpoint_slots", (offers, evictable), error=error)
        peers = [row for row, _ in ballots]
        retry = []
        for i, statuses in enumerate(zip(*peers)):
            ready = next((s[:-1] for s in statuses if s and s[-1] == "retry"), None)
            if ready and all(s in (ready, (*ready, "retry")) for s in statuses):
                retry.append(i)
        retry = retry[:min(count for _, count in ballots)]
        if retry:
            try:
                assert cache is not None
                from sglang.srt.mem_cache.base_prefix_cache import EvictParams

                # The native INT8 pool has its own LRU. Every stage evicts the
                # same count, including stages which already hold a local slot.
                cache.evict(EvictParams(mamba_num=len(retry)))
                for i in retry:
                    status = offers[i]
                    if status and status[-1] == "retry":
                        offers[i] = status[:-1] if reqs[i]._kvcached_checkpoint.reserve("quantized") else ()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            peers = exchange("qsa.checkpoint_retry", offers, error=error)
    except BaseException:
        for req in reqs:
            _release(req)
        raise
    for i, req in enumerate(reqs):
        # Per-request decisions survive staggered PP result callbacks. No result
        # handler waits for a peer or evicts a local prefix to obtain a slot.
        offer = offers[i]
        if any(peer[i] != offer for peer in peers) or offer == () or (offer and "retry" in offer):
            _release(req)


def _release(req):
    grant = getattr(req, "_kvcached_checkpoint", None)
    if grant is not None:
        grant.cleanup()
        req._kvcached_checkpoint = None


def _patch_session(session):
    handoff = getattr(session, "try_cache_finished_req", None)
    if handoff is None or getattr(handoff, "_kvcached_releases_grant", False):
        return

    @wraps(handoff)
    def finish(self, req):
        taken = handoff(self, req)
        if taken:
            _release(req)
        return taken

    setattr(finish, "_kvcached_releases_grant", True)
    session.try_cache_finished_req = finish


def patch_checkpoint_component(component):
    if getattr(component, "_kvcached_checkpoint_slots", False) or not all(
            hasattr(component, name) for name in ("prepare_for_caching_req", "_try_alloc_mamba_slot",
                                                  "_alloc_int8_ckpt_slot", "checkpoint_takes_state_slot")):
        return
    prepare = component.prepare_for_caching_req
    take_state = component._try_alloc_mamba_slot
    take_quantized = component._alloc_int8_ckpt_slot

    @wraps(prepare)
    def checkpoint(self, req, insert_params, token_ids_len, is_finished):
        if getattr(getattr(self.cache, "token_to_kv_pool_allocator", None), "_pipeline_index", None) is None:
            return prepare(self, req, insert_params, token_ids_len, is_finished)
        grant = getattr(req, "_kvcached_checkpoint", None)
        slots = grant.slots if grant is not None else {}
        token = _checkpoint.set((self, slots, insert_params))
        try:
            if self.quantizes_checkpoints and "quantized" not in slots:
                insert_params.mamba_checkpoint_deferred = not is_finished
                return 0
            return prepare(self, req, insert_params, token_ids_len, is_finished)
        finally:
            _checkpoint.reset(token)
            _release(req)

    @wraps(take_state)
    def state(self, req=None):
        active = _checkpoint.get()
        if active is not None and active[0] is self:
            slot = active[1].pop("state", None)
            if slot is None:
                active[2].mamba_checkpoint_deferred = True
            return slot
        return take_state(self, req)

    @wraps(take_quantized)
    def quantized(self):
        active = _checkpoint.get()
        if active is not None and active[0] is self:
            return active[1].pop("quantized")
        return take_quantized(self)

    cleanup = getattr(component, "cleanup_after_caching_req", None)
    if cleanup is not None:
        @wraps(cleanup)
        def cleanup_req(self, req, is_finished, *args, **kwargs):
            if is_finished:
                _release(req)
            return cleanup(self, req, is_finished, *args, **kwargs)

        component.cleanup_after_caching_req = cleanup_req

    component.prepare_for_caching_req = checkpoint
    component._try_alloc_mamba_slot = state
    component._alloc_int8_ckpt_slot = quantized
    component._kvcached_checkpoint_slots = True
