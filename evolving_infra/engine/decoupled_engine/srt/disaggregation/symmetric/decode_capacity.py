# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel decode capacity decisions for the symmetric PEAR paged pool."""

import logging

from decoupled_engine.srt.mem_cache.allocation_sizing import (
    get_alloc_reserve_per_decode,
)
from decoupled_engine.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from decoupled_engine.srt.mem_cache.base_prefix_cache import EvictParams


logger = logging.getLogger(__name__)


class PagedDecodeCapacity:
    def __init__(self, tree, allocator, consensus):
        self.tree = tree
        self.allocator = allocator
        self.consensus = consensus

    @classmethod
    def attach(cls, tree, allocator, algorithm, consensus):
        # The stock allocator only needs FULL KV pages for the next step.
        # Other allocators can reserve SWA, byte classes or additional pools.
        if (
            consensus.enabled
            and type(allocator) is PagedTokenToKVPoolAllocator
            and algorithm.is_dflash()
            and getattr(getattr(tree, "tree_core", None), "pear_gdn", False)
        ):
            tree.symmetric_decode_capacity = cls(tree, allocator, consensus)
            logger.info(
                "Enabled TP-agreed PEAR decode retraction (page_size=%d)",
                allocator.page_size,
            )

    def fits_in_committed_pages(self, requests):
        # Committed lengths describe the verified, common TP sequence. Its last
        # allocated page is live on every rank. If the entire DFlash reserve
        # fits in that page on every row, no rank can require another page.
        # A local zero alone is insufficient: a peer may lack that reserve.
        reserve = get_alloc_reserve_per_decode()
        page = self.allocator.page_size
        return all((-req.kv.kv_committed_len) % page >= reserve for req in requests)

    def reclaim_and_check(self, num_tokens):
        # Reclaim the same requested shortfall on every cache, including a
        # rank which already has enough space. A rank-local eviction can split
        # the trees again or enter a cache collective alone.
        deficit = max(0, num_tokens - self.allocator.available_size())
        shortfall = -self.consensus.agree([-deficit])[0]
        if not shortfall:
            return True
        if not self.tree.supports_prefix_sharing():
            return False
        self.tree.evict_for_alloc(EvictParams(num_tokens=shortfall))
        return bool(
            self.consensus.agree([int(self.allocator.available_size() >= num_tokens)])[
                0
            ]
        )
