# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Reserve optional radix checkpoints at the common batch-selection point."""

from contextvars import ContextVar
from functools import wraps
from weakref import finalize

_checkpoint: ContextVar = ContextVar("kvcached_qsa_checkpoint", default=None)


class CheckpointSlots:
    def __init__(self, req, storage, sub_pool):
        self.storage = storage
        self.sub_pool = sub_pool
        self.slots = {}
        # Aborts and session handoffs may bypass the radix checkpoint callback.
        self.cleanup = finalize(req, self.release)
        self.cleanup.atexit = False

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
    try:
        cache = getattr(batch, "tree_cache", None)
        components = getattr(cache, "components", {})
        mamba = next((v for k, v in components.items() if k.name == "MAMBA"), None)
        if mamba is not None:
            patch_checkpoint_component(type(mamba))
        for req in reqs:
            if cache is None or mamba is None or cache.disable or getattr(req, "skip_radix_cache_insert", False):
                offers.append(None)
                continue
            wanted = []
            if batch.forward_mode.is_extend() and mamba.checkpoint_takes_state_slot(req):
                wanted.append("state")
            if mamba.quantizes_checkpoints:
                wanted.append("quantized")
            if not wanted:
                offers.append(None)
                continue
            grant = getattr(req, "_kvcached_checkpoint", None)
            if grant is None:
                grant = CheckpointSlots(req, *mamba._state())
                req._kvcached_checkpoint = grant
            offers.append(tuple(wanted) if all(grant.reserve(k) for k in wanted) else ())
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    try:
        peers = exchange("qsa.checkpoint_slots", offers, error=error)
    except BaseException:
        for req in reqs:
            _release(req)
        raise
    for i, req in enumerate(reqs):
        # Per-request decisions survive staggered PP result callbacks. No result
        # handler waits for a peer or evicts a local prefix to obtain a slot.
        if any(peer[i] != offers[i] for peer in peers) or offers[i] == ():
            _release(req)


def _release(req):
    grant = getattr(req, "_kvcached_checkpoint", None)
    if grant is not None:
        grant.cleanup()
        req._kvcached_checkpoint = None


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
