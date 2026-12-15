# Runtime image

`docker/Dockerfile` builds one image with every component from this repository's source:
DecoupledEngine, the Rust router, the frontend / indexer / planner, and the Trie replay client.

```bash
docker build -f docker/Dockerfile -t evolving-infra .    # from the repository root
```

The same file builds on x86_64 (H200 and B300; `examples/modal/app.py` runs it on Modal H200
nodes) and on aarch64 (GB300). On clusters without a Docker daemon, build it as an enroot or
Singularity image from the same steps.

## Prebuilt image

`docker.io/weili0234/evolving-infra:v0.1.0` is one tag for both architectures
(index `sha256:240574d2e705ef36de82db900d37cae791f0bbb5aeb42a6908cbe066dff5c531`); `docker pull`
picks the one of the host. A tag can be moved and a digest cannot, so a deployment that must
run the same image every time pins the digest of its architecture:

| Architecture | Image | Source |
|---|---|---|
| x86_64 (H200, B300) | `docker.io/weili0234/evolving-infra@sha256:01c268f6f9177a026b98d1725e8a15137d890101faa6c5a97255ac0e640683e5` | `855fa5b` |
| aarch64 (GB300) | `docker.io/weili0234/evolving-infra@sha256:05c429814429c7ae1aec8e07371f43bf23e70a8d1cea4e911df52493e4cf481d` | `855fa5b` |

`docker/build_and_push.sh` builds and pushes one architecture from a committed revision
(`git archive`, so local files never enter the image) and prints the digest; build each
architecture on a host of that architecture. To publish both under one tag:

```bash
docker buildx imagetools create -t docker.io/weili0234/evolving-infra:<tag> \
  docker.io/weili0234/evolving-infra:<sha12>-amd64 docker.io/weili0234/evolving-infra:<sha12>-arm64
```

## Without the image

Install the same pieces on a host that has what the [base image](#base-image) provides (CUDA 13,
PyTorch, the kernels, NCCL / RDMA user space), plus `protoc` (`apt-get install protobuf-compiler`)
and `rustup` for the router. These are the steps of
`docker/Dockerfile`, run from the repository root:

```bash
# Engine, into the Python that `python3` runs. Where upstream SGLang is installed (as in the base
# image), remove it first: pip uninstall -y sglang sgl-router sglang-router
PIP_CONSTRAINT= pip install -e evolving_infra/engine
pip install mooncake-transfer-engine-cuda13==0.3.13.post1  # KV transfer; the base image's wheel and version
pip install --no-deps "flashinfer-cubin==$(pip show flashinfer_python | awk '/^Version/{print $2}')" \
  --index-url https://flashinfer.ai/whl                  # FlashInfer's prebuilt kernels
# Where flashinfer-jit-cache is installed, its version must match FlashInfer's
pip show flashinfer-jit-cache >/dev/null 2>&1 && pip install --no-deps \
  "flashinfer-jit-cache==$(pip show flashinfer_python | awk '/^Version/{print $2}')" --index-url https://flashinfer.ai/whl/cu130

# Router; rustup takes the Rust version from rust-toolchain.toml
(cd evolving_infra/router/core && cargo build --release --locked --bin sgl-router)
install -m 0755 evolving_infra/router/core/target/release/sgl-router /usr/local/bin/   # or any directory on PATH

# Launcher, frontend, KV directory and planner, in a venv of their own (Python >= 3.11)
python3 -m venv .venv && .venv/bin/pip install -e ".[frontend,indexer,planner]"

# Replay client, in another venv: Trie pins transformers 4.57.6
python3 -m venv .venv-trie && .venv-trie/bin/pip install -e benchmarks/trie 'openai==2.30.0' 'httpx==0.28.1' tiktoken pillow -e ".[client]"
```

Start the stack with `.venv/bin/evolving-infra` and leave the venv inactive: the launcher runs the
frontend, KV directory and planner with its own interpreter and the engines with `python3`. Set
the variables the image sets ([Environment](#environment)) first:

```bash
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false \
  SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=3600
```

The image also rebuilds Mooncake with a patch that only gVisor needs ([Mooncake patch](#mooncake-patch)).

## Base image

The image starts from `docker.io/lmsysorg/sglang:v0.5.23-cu130`, the SGLang release the engine is based
on. That base already has the hard parts at matching versions: CUDA 13 and its toolkit, PyTorch,
`sglang-kernel`, FlashInfer, DeepGEMM, TileLang, the Mooncake wheel
(`mooncake-transfer-engine-cuda13==0.3.13.post1`), NCCL / RDMA user space and a Rust toolchain.
Override the base with `--build-arg BASE_IMAGE=...`.

## Layers

| Step | What it does | Why |
|---|---|---|
| apt | RDMA tools, protoc, Mooncake build dependencies | router build (protobuf) and the Mooncake rebuild |
| engine dependencies | removes the base's `sglang` / `sgl-router`, then `pip install -e` of `evolving_infra/engine/pyproject.toml` over a stub package | pip keeps every dependency the base already satisfies and adds only what the engine's pins need beyond it |
| FlashInfer | `flashinfer-cubin` (and `flashinfer-jit-cache` when present) at the resolved FlashInfer version | prebuilt kernels instead of JIT on first use |
| Mooncake | rebuilds Mooncake `v0.3.13` with `patches/mooncake-rdma-polling-only.patch` and, with `MOONCAKE_USE_EFA=ON` (the default), the AWS EFA transport, and swaps its `engine.so` into the wheel | see below |
| rdma-core 59 | with `MOONCAKE_USE_EFA=ON`, `libmlx5` of rdma-core `v59.0` in `/opt/rdma-core-pabi59/lib` | see [AWS EFA](#aws-efa) |
| router | `cargo build --release --locked --bin sgl-router` in `evolving_infra/router/core`, installed as `/usr/local/bin/sgl-router` | toolchain from `evolving_infra/router/core/rust-toolchain.toml`, dependencies from its `Cargo.lock` |
| engine | the engine's code over the stub, `pip install --no-deps -e evolving_infra/engine/` | the steps above depend only on the dependency pins, the Mooncake patch and the router's source, so a change to the engine's code rebuilds from here |
| `/opt/indexer-venv` | `ai-dynamo==1.4.0`, then the root package with `[frontend,indexer,planner]` and `fastapi<0.142` | the indexer supervisor starts the pinned `python -m dynamo.indexer` from this venv; FastAPI 0.142 enables OpenTelemetry export at startup and the frontend exits |
| `/opt/trie-venv` | `benchmarks/trie`, `openai==2.30.0`, `httpx==0.28.1`, `tiktoken`, `pillow`, and the root package (router client SDK) | Trie pins `transformers==4.57.6`, which must not meet the engine's; the client SDK serves `benchmarks/replay` |

The engine runs from the system Python; the frontend, indexer supervisor and planner from
`/opt/indexer-venv/bin/python`; the replay from `/opt/trie-venv/bin/python`.

## Mooncake patch

The patch adds `MC_RDMA_POLLING_ONLY=1`: completion queues are busy-polled, no completion
channels are created, and a failed epoll registration of the device's async fd is a warning
instead of an error. Sandboxes such as gVisor (Modal) hand back unusable completion-channel fds and
refuse epoll on RDMA device fds. Without the variable the patched engine behaves like upstream.
The rebuilt engine has no Mooncake store, so the wheel's `mooncake.store` import is disabled.

## AWS EFA

AWS GPU nodes (H100 p5, Modal's H100 clusters) expose EFA devices (`rdmap<bus>s0`, four per H100)
instead of InfiniBand or RoCE NICs. Mooncake's RDMA transport cannot use them; its EFA transport
(libfabric SRD) can. The image builds Mooncake with `-DUSE_EFA=ON` against the distro
`libfabric-dev` (headers and the link-time `libfabric.so.1`); on an EFA host the AWS installation in
`/opt/amazon/efa/lib` provides the runtime libfabric when it comes first on `LD_LIBRARY_PATH`, as on
Modal. Select the transport with `MOONCAKE_PROTOCOL=efa` and pass the EFA devices of each GPU,
comma-separated, in the GPU-to-devices JSON of `--disaggregation-ib-device` and
`--mooncake-ib-device` (and the `ib_device` of the `peer_kv` storage backend);
`examples/modal/node.py` `nic_map` builds that map by PCI locality. `--build-arg
MOONCAKE_USE_EFA=OFF` builds the RDMA-only engine.

`patches/mooncake-efa-eagain-limit.patch` bounds the EFA transport's retry of a post that libfabric
refuses with `FI_EAGAIN`: after 30 s without an accepted post to a peer, the remaining slices fail
and the peer handle is dropped, so the next transfer to that peer redoes the handshake. Upstream
retries without a limit, and a peer whose libfabric handshake packet was lost to a replaced address
entry is refused forever.

`patches/mooncake-efa-peer-records.patch` keeps every peer address in libfabric's address vector
until the engine exits. libfabric keeps one record per address with its handshake state, and a peer
sends its handshake once per record: upstream removes and re-inserts the address when a connection
is re-established, and the new record then waits for a handshake that never comes. The patch also
releases the endpoint lock during the handshake RPC: upstream holds it, so two engines that connect
to each other at the same time each block the other's listener until the 60 s RPC timeout.

## Environment

The image sets only the values every deployment needs (`SGLANG_DISAGGREGATION_*_TIMEOUT=3600`,
`SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false`, `MOONCAKE_PROTOCOL=rdma`, and
`DECOUPLED_ENGINE_DIR` for Trie's engine-file lookups). On gVisor also set
`MC_RDMA_POLLING_ONLY=1` and `WITH_NVIDIA_PEERMEM=0`.

The engine keeps SGLang's `SGLANG_*` environment variables and `sglang:` Prometheus metric names
so the router, planner and replay checks read the upstream names.
