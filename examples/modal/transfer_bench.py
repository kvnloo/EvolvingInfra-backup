# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""GPU-to-GPU READ bandwidth through the engine's Mooncake wrapper (one role per process).

  python3 transfer_bench.py owner  --gpu 0 --devices D --info OWNER.json [--mib 1024]
  python3 transfer_bench.py reader --gpu 4 --devices D --info OWNER.json [--block-kib 256] [--iters 20]

The owner registers a GPU buffer and writes its session id and address to OWNER.json, then waits
until OWNER.json.done appears. The reader registers its own GPU buffer, READs the owner's buffer in
blocks of --block-kib (one batch per iteration, as the symmetric importer issues page READs), checks
the bytes and prints one JSON line with the bandwidth. MOONCAKE_PROTOCOL selects the transport
(rdma, efa, tcp); --devices is passed as the engine's ib_device.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import sys
import time


def engine(gpu: int, devices: str):
    from decoupled_engine.srt.distributed.device_communicators.mooncake_transfer_engine import (
        MooncakeTransferEngine,
    )
    host = os.environ.get("SGLANG_HOST_IP") or socket.gethostbyname(socket.gethostname())
    return MooncakeTransferEngine(hostname=host, gpu_id=gpu, ib_device=devices or None)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=["owner", "reader"])
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--devices", default="")
    p.add_argument("--info", required=True)
    p.add_argument("--mib", type=int, default=1024)
    p.add_argument("--block-kib", type=int, default=256)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--timeout", type=float, default=600)
    a = p.parse_args()
    import torch
    torch.cuda.set_device(a.gpu)
    nbytes = a.mib << 20
    buf = torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{a.gpu}")
    t0 = time.time()
    te = engine(a.gpu, a.devices)
    init_s = time.time() - t0
    rc = te.batch_register([buf.data_ptr()], [nbytes])
    if rc != 0:
        raise SystemExit(f"register failed rc={rc}")
    info = Path(a.info)
    if a.role == "owner":
        buf.copy_(torch.arange(nbytes, dtype=torch.int64, device=buf.device).remainder_(251).to(torch.uint8))
        torch.cuda.synchronize()
        tmp = info.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(session=te.session_id, ptr=buf.data_ptr(), nbytes=nbytes,
                                       devices=te.ib_device, init_s=round(init_s, 2))))
        tmp.rename(info)
        done = Path(str(info) + ".done")
        deadline = time.time() + a.timeout
        while not done.exists() and time.time() < deadline:
            time.sleep(0.5)
        os._exit(0)  # the transfer engine's teardown can hang; nothing is left to clean up
    deadline = time.time() + a.timeout
    while not info.exists() and time.time() < deadline:
        time.sleep(0.5)
    owner = json.loads(info.read_text())
    block = a.block_kib << 10
    n = min(nbytes, owner["nbytes"]) // block
    local = [buf.data_ptr() + i * block for i in range(n)]
    remote = [owner["ptr"] + i * block for i in range(n)]
    lengths = [block] * n
    rates, rcs = [], []
    for _ in range(a.iters):
        t = time.time()
        rcs.append(int(te.batch_transfer_sync_read(owner["session"], local, remote, lengths)))
        rates.append(n * block / (time.time() - t) / 1e9)
    torch.cuda.synchronize()
    want = torch.arange(n * block, dtype=torch.int64, device=buf.device).remainder_(251).to(torch.uint8)
    ok = bool(torch.equal(buf[: n * block], want))
    Path(str(info) + ".done").write_text("1")
    print(json.dumps(dict(protocol=os.environ.get("MOONCAKE_PROTOCOL", "rdma"), reader_gpu=a.gpu,
                          reader_devices=te.ib_device, owner=owner, block_kib=a.block_kib, blocks=n,
                          rc=sorted(set(rcs)), bytes_equal=ok, gbps_median=round(sorted(rates)[len(rates) // 2], 2),
                          gbps_max=round(max(rates), 2), reader_init_s=round(init_s, 2))))
    sys.stdout.flush()
    # Exit while the transfer engine is still alive: its teardown (the EFA transport's) can hang.
    os._exit(0 if ok and set(rcs) == {0} else 1)


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)  # the transfer engine's teardown can hang
