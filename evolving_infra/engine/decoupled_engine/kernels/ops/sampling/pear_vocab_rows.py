# SPDX-License-Identifier: Apache-2.0
"""Put received vocabulary shards in token-ID order directly in tempered FP32 logits."""
import torch
import triton
import triton.language as tl


@triton.jit
def _scale_vocab_shards(
    received, temperatures, output,
    OWNED_ROWS: tl.constexpr, SHARD: tl.constexpr, VOCAB: tl.constexpr, BLOCK: tl.constexpr,
):
    block = tl.program_id(0)
    row = tl.program_id(1)
    token_ids = block * BLOCK + tl.arange(0, BLOCK)
    mask = token_ids < VOCAB
    # NCCL orders the receive buffer by source rank, then by row, then local token ID.
    offsets = (token_ids // SHARD * OWNED_ROWS + row) * SHARD + token_ids % SHARD
    value = tl.load(received + offsets, mask=mask, other=0).to(tl.float32)
    temperature = tl.load(temperatures + row).to(tl.float32)
    tl.store(output + row * VOCAB + token_ids, tl.div_rn(value, temperature), mask=mask)


def scaled_owner_rows(received, temperatures, rows_per_rank, valid_rows, world_size):
    width = received.shape[-1]
    vocab = width * world_size
    output = torch.empty((valid_rows, vocab), device=received.device, dtype=torch.float32)
    if valid_rows:
        _scale_vocab_shards[(triton.cdiv(vocab, 512), valid_rows)](
            received, temperatures, output, OWNED_ROWS=rows_per_rank, SHARD=width,
            VOCAB=vocab, BLOCK=512, num_warps=4,
        )
    return output
