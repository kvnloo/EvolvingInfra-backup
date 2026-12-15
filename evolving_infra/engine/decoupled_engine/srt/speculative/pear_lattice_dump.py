# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""DFlash2 lattice recorder (``SGLANG_PEAR_LATTICE_DUMP=<dir>``), off by default.

Rank 0 appends one JSON line per request per decode step to ``<dir>/lattice_<pid>.jsonl``, in
the format of ``skills/optimize-speculative-decoding/scripts/exact_replay.py``:

    {"id": rid, "pos": output tokens committed before the step's drafts, "anchor": the step's
     root token, "seq": committed KV length, "plen": prompt length,
     "cands": [[K token ids] per slot], "logp": [[K unary scores] per slot],
     "pair": [[K scores of slot 0 given the anchor], [[K x K] slot 1 given slot 0], ...]}

The drafts of slot s predict ``output_ids[pos + s]``; ``output_ids[pos - 1]`` is the anchor.
``SGLANG_PEAR_LATTICE_DUMP_EVERY=k`` keeps every k-th step of each request (default 1). It reads
the lattice back to the host every step, so it is for recording runs only.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import torch

from decoupled_engine.srt.environ import envs


_ACTIVE: Optional["LatticeDump"] = None


def record_finished(req) -> None:
    """A finished request's output ids (``outputs_<pid>.jsonl``), the tokens its lattices
    are replayed against; no-op unless this rank records lattices."""
    if _ACTIVE is not None:
        _ACTIVE.record_output(req)


class LatticeDump:
    @staticmethod
    def enabled() -> bool:
        return bool(envs.SGLANG_PEAR_LATTICE_DUMP.get().strip())

    @classmethod
    def create(cls, device) -> Optional["LatticeDump"]:
        global _ACTIVE
        if not cls.enabled():
            return None
        from decoupled_engine.srt.runtime_context import get_parallel

        if get_parallel().tp_rank != 0:
            return None
        _ACTIVE = cls(envs.SGLANG_PEAR_LATTICE_DUMP.get().strip())
        return _ACTIVE

    def __init__(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(directory, f"lattice_{os.getpid()}.jsonl")
        self.every = max(1, int(envs.SGLANG_PEAR_LATTICE_DUMP_EVERY.get()))
        self._f = open(self.path, "a", buffering=1 << 20)
        self._out = open(
            os.path.join(directory, f"outputs_{os.getpid()}.jsonl"), "a", buffering=1 << 16
        )
        self._steps: dict = {}

    def record_output(self, req) -> None:
        self._steps.pop(req.rid, None)
        self._out.write(
            json.dumps({"rid": req.rid, "output_ids": list(req.output_ids)}, separators=(",", ":"))
            + "\n"
        )
        self._out.flush()

    def record(self, *, batch, lattice: Optional[dict], bs: int, prefix_lens, anchors):
        if lattice is None or bs == 0:
            return
        keep = []
        for i, req in enumerate(batch.reqs[:bs]):
            n = self._steps.get(req.rid, 0)
            self._steps[req.rid] = n + 1
            if n % self.every == 0:
                keep.append(i)
        if not keep:
            return
        idx = torch.tensor(keep, dtype=torch.int64, device=anchors.device)
        cands = lattice["cands"][:bs].index_select(0, idx).cpu()
        unary = lattice["unary"][:bs].index_select(0, idx).float().cpu()
        scores = lattice["scores"][:bs].index_select(0, idx).float().cpu()
        seq = prefix_lens.index_select(0, idx).cpu().tolist()
        anc = anchors.index_select(0, idx).cpu().tolist()
        for j, i in enumerate(keep):
            req = batch.reqs[i]
            plen = len(req.origin_input_ids)
            pair = [[round(x, 3) for x in scores[j, 0, 0].tolist()]]
            for s in range(1, scores.shape[1]):
                pair.append([[round(x, 3) for x in row] for row in scores[j, s].tolist()])
            rec = {
                "id": req.rid,
                "pos": int(seq[j]) - plen + 1,
                "anchor": int(anc[j]),
                "seq": int(seq[j]),
                "plen": plen,
                "cands": cands[j].tolist(),
                "logp": [[round(x, 3) for x in row] for row in unary[j].tolist()],
                "pair": pair,
            }
            self._f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self._f.flush()
