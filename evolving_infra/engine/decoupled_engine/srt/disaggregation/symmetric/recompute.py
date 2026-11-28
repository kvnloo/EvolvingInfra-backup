# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Agree a retracted PEAR decode request's local EXTEND before committing it."""

from decoupled_engine.srt.mem_cache.base_prefix_cache import EvictParams


class RecomputeAdmission:
    def __init__(self, scheduler, req, continuing):
        self.scheduler = scheduler
        self.consensus = scheduler.import_queue.consensus
        self.req = req
        self.continuing = continuing
        self.prefix_cap = None
        self.require_cold = False
        self.voted = False
        self.complete = False
        kv = req.kv
        self.original_slot = kv.mamba_pool_idx
        self.original_cow = kv.mamba_cow_src_index
        self.original_clear = kv.mamba_needs_clear
        self.original_protected_len = kv.cache_protected_len

    def release_unadmitted_state(self):
        if self.continuing:
            return  # The previous chunk still owns its pages, lock and state.
        kv = self.req.kv
        if self.original_slot is None and kv.holds_mamba:
            self.scheduler.req_to_token_pool.mamba_allocator.free(
                kv.mamba_pool_idx.unsqueeze(0)
            )
        kv.mamba_pool_idx = self.original_slot
        kv.mamba_cow_src_index = self.original_cow
        kv.mamba_needs_clear = self.original_clear
        kv.cache_protected_len = self.original_protected_len

    def _bounds(self, fields):
        vals = self.consensus.agree([*fields, *(-v for v in fields)])
        n = len(fields)
        return vals[:n], [-v for v in vals[n:]]

    @classmethod
    def begin(cls, scheduler):
        pending = scheduler._symmetric_recompute_pending
        # Finish a chunk that already owns a row, including an ordinary prefill
        # that was running when the D-leg retracted. Never start a second chunk.
        continuing = scheduler.chunked_req is not None
        if continuing:
            req = scheduler.chunked_req
        else:
            # Rotate rejected rows so a long input cannot starve a shorter
            # retraction whose resources are already available on every rank.
            last = getattr(scheduler, "_sym_last_recompute", "")
            rid = min((r for r in pending if r > last), default=min(pending))
            req = pending[rid]
            scheduler._sym_last_recompute = rid
        vote = cls(scheduler, req, continuing)
        rid = req.rid.encode()
        present = continuing or req in scheduler.waiting_queue
        low, high = vote._bounds(
            [
                len(rid),
                int(continuing),
                int(present),
                int(getattr(req, "_sym_recompute_cold", False)),
                len(req.origin_input_ids),
                len(req.output_ids),
            ]
        )
        if low != high:
            raise RuntimeError(
                f"TP ranks disagree on the retracted request or chunk: {req.rid}"
            )
        # Each 3-byte piece fits the signed int32 MIN reduction. All ranks just
        # agreed the length, so this checks the entire ID at the same width.
        words = [int.from_bytes(rid[i : i + 3], "big") for i in range(0, len(rid), 3)]
        low, high = vote._bounds(words)
        if low != high:
            raise RuntimeError(
                f"TP ranks selected different local recompute requests: {req.rid}"
            )
        if not present:
            del pending[req.rid]  # The broadcast abort already released the request.
            return None
        if not continuing:
            vote.prefix_cap = vote._common_device_checkpoint()
        return vote

    def _common_device_checkpoint(self):
        if getattr(self.req, "_sym_recompute_cold", False):
            return 0
        cap = None
        # Re-match a shorter real checkpoint, including GDN and image span
        # boundaries. Slicing a longer rank's attention KV loses its GDN state.
        for _ in range(3):
            self.req.init_next_round_input(
                self.scheduler.tree_cache, cow_mamba=False, prefix_cap=cap
            )
            (lo,), (hi,) = self._bounds([self.req.prefix_len])
            if lo == hi or not lo:
                return lo
            cap = lo
        return 0

    def prepare_input(self):
        req = self.req
        req.init_next_round_input(
            self.scheduler.tree_cache, cow_mamba=False, prefix_cap=self.prefix_cap
        )
        if req.prefix_len != self.prefix_cap or req.needs_host_load_back():
            # Host-only checkpoints or a changed device match cannot submit a
            # rank-local H2D. All ranks retry the unchanged input from the root.
            self.require_cold = True
            return False
        return True

    def _has_physical_capacity(self, extend):
        # One request is admitted in this pass. Make the normal paged FULL
        # reserve and the exact working/tracking slots real on every rank before
        # the batch builder or HybridReqToTokenPool.alloc can submit work.
        scheduler = self.scheduler
        kv_allocator = scheduler.token_to_kv_pool_allocator
        page_size = kv_allocator.page_size
        pool = scheduler.req_to_token_pool
        states = pool.mamba_allocator
        req = self.req
        needed_tokens = ((extend + page_size - 1) // page_size + 1) * page_size
        needed_states = int(not req.kv.holds_mamba)
        if req.kv.mamba_ping_pong_track_buffer is None:
            needed_states += pool.mamba_initial_tracking_slots
        token_deficit = max(0, needed_tokens - kv_allocator.available_size())
        state_deficit = max(0, needed_states - states.schedulable_available_size())
        neg_tokens, neg_states = self.consensus.agree([-token_deficit, -state_deficit])
        if neg_tokens or neg_states:
            scheduler.tree_cache.evict_for_alloc(
                EvictParams(num_tokens=-neg_tokens, mamba_num=-neg_states)
            )
            free_tokens, state_ready = self.consensus.agree(
                [
                    min(needed_tokens, kv_allocator.available_size()),
                    int(states.schedulable_available_size() >= needed_states),
                ]
            )
            if state_ready and free_tokens < needed_tokens:
                # Reclaim may free fewer pages than the logical budget offered.
                # Re-run normal checkpoint/image alignment at the largest chunk
                # every rank can actually allocate with its one-page reserve.
                smaller_chunk = (free_tokens // page_size - 1) * page_size
                if 0 < smaller_chunk < extend:
                    req._sym_recompute_chunk_limit = smaller_chunk
            return bool(state_ready and free_tokens >= needed_tokens)
        return True

    def decide(self, prefix=-1, extend=-1, partial=False):
        """Match one proposal from every rank, including every local early exit."""
        assert not self.voted
        self.voted = True
        lo, hi = self._bounds([prefix, extend, int(partial), int(self.require_cold)])
        if hi[3] or (lo[0] >= 0 and lo[0] != hi[0]):
            if self.continuing and lo[0] >= 0 and lo[0] != hi[0]:
                raise RuntimeError(
                    f"Divergent committed TP chunk boundaries for {self.req.rid}: {lo[0]}..{hi[0]}"
                )
            self.req._sym_recompute_cold = True
        if lo[1] > 0 and lo[1] != hi[1]:
            self.req._sym_recompute_chunk_limit = lo[1]
        if hi[3] or lo[0] < 0 or lo[1] <= 0 or lo[:3] != hi[:3]:
            return False
        if not self._has_physical_capacity(extend):
            return False
        if prefix and not self.continuing:
            # The adder is holding this checkpoint's lock. Only now, with actual
            # free working/tracking slots on every rank, create the private GDN
            # state for this request. It remains reversible until this last vote.
            self.req.init_next_round_input(
                self.scheduler.tree_cache, cow_mamba=True, prefix_cap=prefix
            )
            usable = (
                self.req.prefix_len == prefix
                and not self.req.needs_host_load_back()
                and self.req.kv.holds_mamba
                and self.req.kv.mamba_cow_src_index is not None
            )
            if not self.consensus.agree([int(usable)])[0]:
                self.req._sym_recompute_cold = True
                return False
        self.complete = not partial
        self.req._sym_recompute_chunk_limit = None
        return True
