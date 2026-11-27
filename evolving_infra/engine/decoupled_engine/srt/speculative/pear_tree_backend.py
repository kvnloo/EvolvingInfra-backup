# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""GDN layers of a DFlash2 tree verify (``SGLANG_PEAR_TREE``), driven by ``GDNAttnBackend``.

Every mode runs the time-major tree conv: it stores each node's conv input and the tree's
parents, and the commit rebuilds a conv state from the inputs along the accepted path.
The recurrent state depends on ``SGLANG_PEAR_TREE_GDN``:

* ``snapshot``: the stock Triton tree kernel stores every node's state in
  ``intermediate_ssm``; the commit copies the leaf's state, and a 256 boundary's state is the
  state of the path node at the boundary depth.
* ``a``: kernel A (conv -> prep -> state) verifies the tree without per-node states and
  stores each node's commit inputs; the commit replays the accepted path from the live
  state. A boundary state is replayed up to the boundary into the track slot first.
* ``b``: kernel B applies the previous step's accepted path to the live state, writes it
  back, then verifies the new tree; the commit only records the accepted path (a pending
  commit per mamba slot). A boundary state is the live state (which this step's verify
  already brought up to the previous commit) plus this step's path up to the boundary. An
  extend writes a fresh state, so its slots start with no pending commit; so does a slot
  this engine did not extend or verify for its current request (``SlotOwners``).
"""
from __future__ import annotations

import hashlib
from typing import Optional, Sequence

import torch


class SlotOwners:
    """Which request last wrote each mamba slot on this engine, as a 63-bit hash of its rid
    on the GPU: a decode step finds the slots whose owner changed without a host sync."""

    def __init__(self, num_slots: int, device):
        # One entry past the slots: padding rows write there, so no step needs a host sync.
        self.num_slots = int(num_slots)
        self.owner = torch.full((self.num_slots + 1,), -1, dtype=torch.int64, device=device)

    @staticmethod
    def rid_hash(rid) -> int:
        digest = hashlib.blake2b(str(rid).encode(), digest_size=8).digest()
        return int.from_bytes(digest, "little") & ((1 << 63) - 1)

    def claim(self, slots: torch.Tensor, reqs: Sequence, *, extended: bool) -> torch.Tensor:
        """Record the requests as the owners of their slots; returns the [bs] bool mask of the
        slots whose pending state must be dropped: all of them after an extend, else those
        whose owner changed. Negative slots (padding) are never reported."""
        ids = []
        for req in reqs:
            h = getattr(req, "_pear_owner_hash", None)
            if h is None:
                h = self.rid_hash(req.rid)
                req._pear_owner_hash = h
            ids.append(h)
        new = torch.tensor(ids, dtype=torch.int64, pin_memory=slots.is_cuda).to(
            slots.device, non_blocking=True
        )
        slots = slots.to(torch.int64)
        valid = slots >= 0
        idx = torch.where(valid, slots, torch.full_like(slots, self.num_slots))
        changed = valid & (self.owner[idx] != new) if not extended else valid
        self.owner.index_copy_(0, idx, new)
        return changed


class GDNTreeState:
    """Scratch, kernel dispatch and commit of the GDN tree verify of one GDN backend."""

    def __init__(self, backend, cfg, n_nodes: int):
        from decoupled_engine.srt.speculative import pear_tree_gdn as tg

        self.backend = backend
        self.mode = cfg.gdn
        self.n_nodes = int(n_nodes)
        pool = backend.req_to_token_pool.mamba_pool
        cache = pool.mamba_cache
        temporal = cache.temporal
        L, slots, HV, V, K = temporal.shape
        conv = cache.conv[0]
        dim = int(conv.shape[-2])
        H = (dim - HV * V) // (2 * K)
        assert 2 * H * K + HV * V == dim, (dim, H, HV, K, V)
        self.shape = dict(L=L, slots=slots, H=H, HV=HV, K=K, V=V, dim=dim)
        rows = int(backend.verify_intermediate_state_indices.shape[0])
        self.scratch = tg.TreeGDNScratch(
            num_layers=L,
            rows=rows,
            n_nodes=self.n_nodes,
            num_k_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            conv_dim=dim,
            conv_dtype=conv.dtype,
            device=temporal.device,
            commit_inputs=self.mode == "a",
        )
        self.pending = None
        self.owners = None
        # SGLANG_PEAR_GDN_PACKED_ROWS: kernel B's tree verify reads and writes packed rows.
        from decoupled_engine.srt.environ import envs

        self.packed_rows = self.mode == "b" and bool(envs.SGLANG_PEAR_GDN_PACKED_ROWS.get())
        if self.mode == "b":
            from decoupled_engine.srt.speculative import pear_tree_gdn_b as tb

            if not tb.supported(self.n_nodes, H, HV, K, V):
                raise ValueError(
                    f"SGLANG_PEAR_TREE_GDN=b needs sm_90, K == V == 128 and at most 16 "
                    f"nodes; got N={self.n_nodes}, K={K}, V={V}."
                )
            tb.ensure_built()
            self.pending = tb.PendingCommits(
                num_slots=slots,
                num_layers=L,
                n_nodes=self.n_nodes,
                num_k_heads=H,
                num_v_heads=HV,
                head_k_dim=K,
                head_v_dim=V,
                device=temporal.device,
                temporal=temporal,
            )
            pool.register_slot_state(self.pending)
            self.owners = SlotOwners(slots, temporal.device)
        if self.mode == "snapshot":
            assert cache.intermediate_ssm is not None
        # Layer id -> index of the layer's state in the pool.
        self.layer_index = dict(backend.req_to_token_pool.mamba_map)
        self.first_layer = min(self.layer_index)

    # -- verify ------------------------------------------------------------------------
    def verify(self, *, layer, forward_batch, mixed_qkv, a, b, metadata, layer_cache):
        """The core attention output [1, T, HV, V] of one GDN layer's tree verify. Packed
        rows (a batch-wide verify budget) are scattered into the dense [bs * N] layout for
        the tree kernels and gathered back; a kept node never has a pruned ancestor."""
        p2d = getattr(forward_batch.spec_info, "tree_pack_p2d", None)
        if p2d is None:
            return self._verify_dense(
                layer=layer, mixed_qkv=mixed_qkv, a=a, b=b, metadata=metadata,
                layer_cache=layer_cache,
            )
        d2p = getattr(forward_batch.spec_info, "tree_pack_d2p", None)
        if self.packed_rows and d2p is not None:
            return self._verify_packed_b(
                layer=layer, mixed_qkv=mixed_qkv, a=a, b=b, metadata=metadata,
                layer_cache=layer_cache, d2p=d2p, packed_ends=forward_batch.spec_info.tree_pack_qo,
                bs=int(forward_batch.batch_size),
            )
        rows = mixed_qkv.shape[0]
        dense = int(forward_batch.batch_size) * self.n_nodes
        idx = torch.where(p2d >= 0, p2d, torch.full_like(p2d, dense))

        def to_dense(x):
            out = x.new_zeros((dense + 1,) + tuple(x.shape[1:]))
            out.index_copy_(0, idx, x)
            return out[:dense]

        o = self._verify_dense(
            layer=layer, mixed_qkv=to_dense(mixed_qkv), a=to_dense(a), b=to_dense(b),
            metadata=metadata, layer_cache=layer_cache,
        )
        o = o.view(dense, o.shape[-2], o.shape[-1])
        return o.index_select(0, p2d.clamp(min=0)).view(1, rows, o.shape[-2], o.shape[-1])

    def _verify_packed_b(self, *, layer, mixed_qkv, a, b, metadata, layer_cache, d2p, packed_ends, bs):
        """Kernel B's tree verify on packed rows (SGLANG_PEAR_GDN_PACKED_ROWS): the tree conv
        reads each node's packed row through ``d2p`` and writes the dense conv output, kernel B
        reads the packed gate inputs through ``d2p`` and writes the packed output rows. A pruned
        node reads zeros, so every value is bitwise the one of the scatter / gather path."""
        from decoupled_engine.srt.speculative import pear_tree_gdn as tg
        from decoupled_engine.srt.speculative import pear_tree_gdn_b as tb

        N = self.n_nodes
        T = bs * N
        rows = mixed_qkv.shape[0]
        d2p = d2p[:T]
        li = self.layer_index[layer.layer_id]
        first = layer.layer_id == self.first_layer
        cache_indices = metadata.mamba_cache_indices[:bs]
        mixed = tg.tree_conv_verify(
            mixed_qkv,
            layer_cache.conv[0],
            layer.conv_weights,
            layer.bias,
            layer.activation,
            conv_state_indices=cache_indices,
            xin=self.scratch.xin[li],
            xin_rows=self.backend.verify_intermediate_state_indices[:bs],
            next_token=metadata.retrieve_next_token,
            next_sibling=metadata.retrieve_next_sibling,
            parents=metadata.retrieve_parent_token,
            parents_given=not first,
            n_nodes=N,
            in_map=d2p,
        )
        H, HV, K, V = layer.num_k_heads, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim
        query, key, value = torch.split(mixed, [H * K, H * K, HV * V], dim=-1)
        if first:
            self._anc = tb.ancestor_bits(
                parents=metadata.retrieve_parent_token[:bs], n_nodes=N
            )
        o = tb.gdn_tree_verify_b(
            q=query.view(T, H, K),
            k=key.view(T, H, K),
            v=value.view(T, HV, V),
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            anc=self._anc,
            ssm_states=layer_cache.temporal,
            cache_indices=cache_indices,
            pending=self.pending,
            layer_idx=li,
            out_rows=d2p,
            out_tokens=rows,
            in_rows=d2p, packed_ends=packed_ends,
        )
        return o.view(1, rows, HV, V)

    def _verify_dense(self, *, layer, mixed_qkv, a, b, metadata, layer_cache):
        from decoupled_engine.srt.speculative import pear_tree_gdn as tg

        N = self.n_nodes
        T = mixed_qkv.shape[0]
        bs = T // N
        li = self.layer_index[layer.layer_id]
        first = layer.layer_id == self.first_layer
        cache_indices = metadata.mamba_cache_indices[:bs]
        rows = self.backend.verify_intermediate_state_indices[:bs]
        conv_state = layer_cache.conv[0]
        if self.mode == "a":
            o = tg.gdn_tree_verify_a(
                x=mixed_qkv,
                a=a,
                b=b,
                conv_weight=layer.conv_weights,
                conv_bias=layer.bias,
                conv_state=conv_state,
                ssm_states=layer_cache.temporal,
                cache_indices=cache_indices,
                rows=rows,
                next_token=metadata.retrieve_next_token,
                next_sibling=metadata.retrieve_next_sibling,
                parents=metadata.retrieve_parent_token,
                scratch=self.scratch,
                layer_idx=li,
                first_layer=first,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                activation=layer.activation,
            )
            return o.view(1, T, o.shape[-2], o.shape[-1])
        x = mixed_qkv.view(bs, N, -1).transpose(1, 2)
        conv_out = tg.tree_conv_verify(
            x,
            conv_state,
            layer.conv_weights,
            layer.bias,
            layer.activation,
            conv_state_indices=cache_indices,
            xin=self.scratch.xin[li],
            xin_rows=rows,
            next_token=metadata.retrieve_next_token,
            next_sibling=metadata.retrieve_next_sibling,
            parents=metadata.retrieve_parent_token,
            parents_given=not first,
        )
        mixed = conv_out.transpose(1, 2).reshape(T, -1)
        H, HV, K, V = layer.num_k_heads, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim
        query, key, value = torch.split(mixed, [H * K, H * K, HV * V], dim=-1)
        query = query.view(1, T, H, K)
        key = key.view(1, T, H, K)
        value = value.view(1, T, HV, V)
        if self.mode == "snapshot":
            return self.backend.kernel_dispatcher.target_verify(
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                q=query,
                k=key,
                v=value,
                a=a,
                b=b,
                ssm_states=layer_cache.temporal,
                cache_indices=metadata.mamba_cache_indices,
                query_start_loc=metadata.query_start_loc,
                intermediate_states_buffer=layer_cache.intermediate_ssm,
                intermediate_state_indices=rows,
                cache_steps=N,
                retrieve_parent_token=metadata.retrieve_parent_token,
            )
        from decoupled_engine.srt.speculative import pear_tree_gdn_b as tb

        if first:
            self._anc = tb.ancestor_bits(
                parents=metadata.retrieve_parent_token[:bs], n_nodes=N
            )
        o = tb.gdn_tree_verify_b(
            q=query[0],
            k=key[0],
            v=value[0],
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            anc=self._anc,
            ssm_states=layer_cache.temporal,
            cache_indices=cache_indices,
            pending=self.pending,
            layer_idx=li,
        )
        return o.view(1, T, HV, V)

    # -- commit ------------------------------------------------------------------------
    def commit(
        self,
        *,
        mamba_caches,
        state_indices: torch.Tensor,
        leaf: torch.Tensor,
        path: torch.Tensor,
        accept_len: torch.Tensor,
        track_indices: Optional[torch.Tensor],
        track_depth: Optional[torch.Tensor],
        track_steps: Optional[torch.Tensor],
    ) -> None:
        """Commit the accepted path of every request; a request crossing a track boundary
        first gets the boundary's state in its track slot (from the pre-commit state)."""
        from decoupled_engine.srt.speculative import pear_tree_gdn as tg

        bs = path.shape[0]
        rows = self.backend.verify_intermediate_state_indices[:bs]
        conv = mamba_caches.conv[0]
        temporal = mamba_caches.temporal
        state_indices = state_indices[:bs]
        if track_indices is not None:
            assert track_depth is not None
            depth = track_depth[:bs]
            dst = torch.where(
                depth >= 0,
                track_indices[:bs].to(state_indices.dtype),
                torch.full_like(state_indices, -1),
            )
            depth = depth.clamp(min=0)
            tg.tree_conv_commit(
                conv, self.scratch.xin, src_slots=state_indices, dst_slots=dst,
                rows=rows, path=path, depth=depth,
            )
            if self.mode == "snapshot":
                from decoupled_engine.kernels.ops.mamba.mamba_state_scatter_triton import (
                    fused_mamba_state_scatter_with_mask,
                )

                fused_mamba_state_scatter_with_mask(
                    temporal, mamba_caches.intermediate_ssm, track_indices[:bs],
                    track_steps[:bs],
                )
            elif self.mode == "a":
                tg.gdn_tree_commit(
                    temporal=temporal, src_slots=state_indices, dst_slots=dst, rows=rows,
                    path=path, depth=depth, scratch=self.scratch,
                )
            else:
                from decoupled_engine.srt.speculative import pear_tree_gdn_b as tb

                tb.prefix_commit(
                    self.pending, temporal=temporal, src_slots=state_indices,
                    dst_slots=dst, path=path, depth=depth,
                )
        tg.tree_conv_commit(
            conv, self.scratch.xin, src_slots=state_indices, dst_slots=state_indices,
            rows=rows, path=path, depth=accept_len,
        )
        if self.mode == "snapshot":
            from decoupled_engine.kernels.ops.mamba.mamba_state_scatter_triton import (
                fused_mamba_state_scatter_with_mask,
            )

            fused_mamba_state_scatter_with_mask(
                temporal, mamba_caches.intermediate_ssm, state_indices, leaf
            )
        elif self.mode == "a":
            tg.gdn_tree_commit(
                temporal=temporal, src_slots=state_indices, dst_slots=state_indices,
                rows=rows, path=path, depth=accept_len, scratch=self.scratch,
            )
        else:
            from decoupled_engine.srt.speculative import pear_tree_gdn_b as tb

            tb.mark(self.pending, slots=state_indices, path=path, accept_len=accept_len)

    # -- kernel B slot ownership --------------------------------------------------------
    def claim_slots(self, reqs, req_pool_indices: torch.Tensor, *, extended: bool) -> None:
        if self.pending is None:
            return
        from decoupled_engine.srt.speculative import pear_tree_gdn_b as tb

        lin = self.backend
        slots = lin._translate_mamba_indices(
            lin.req_to_token_pool.get_mamba_indices(req_pool_indices[: len(reqs)])
        )
        drop = self.owners.claim(slots, reqs, extended=extended)
        tb.reset(self.pending, slots=torch.where(drop, slots, torch.full_like(slots, -1)))
