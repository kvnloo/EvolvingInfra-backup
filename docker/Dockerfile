# syntax=docker/dockerfile:1.7
# evolving-infra runtime image, built from this repository's source.
# Build from the repository root:  docker build -f docker/Dockerfile -t evolving-infra .
# Why this base and what each layer does: docker/README.md.

ARG BASE_IMAGE=docker.io/lmsysorg/sglang:v0.5.23-cu130
FROM ${BASE_IMAGE}

ARG MOONCAKE_VERSION=v0.3.13
# ON adds Mooncake's AWS EFA transport (libfabric SRD, MOONCAKE_PROTOCOL=efa) beside RDMA.
ARG MOONCAKE_USE_EFA=ON
ARG DYNAMO_VERSION=1.4.0
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Runtime tools for RDMA and the router's protobuf build.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      protobuf-compiler rdma-core ibverbs-utils perftest iproute2 pciutils \
      cmake ninja-build git curl ca-certificates pkg-config patchelf \
      libibverbs-dev libgoogle-glog-dev libgflags-dev libjsoncpp-dev libunwind-dev libnuma-dev \
      libboost-all-dev libssl-dev libyaml-cpp-dev libcurl4-openssl-dev liburing-dev libzstd-dev \
      libasio-dev libxxhash-dev libmsgpack-dev \
 && rm -rf /var/lib/apt/lists/*

# The layers up to the router build depend only on the engine's dependency pins, the Mooncake patch and
# the router's source, so a change to the engine's code or to the Python services rebuilds only the
# layers after them.

# ---------------------------------------------------------------- engine dependencies
# Replace the base image's SGLang and router with DecoupledEngine's dependencies. pip keeps every
# dependency the base already satisfies and adds only what the engine's pins require beyond it. The
# package itself is a stub here; its code is copied after the heavy layers below.
# The base image's working directory is /sgl-workspace/sglang, which this step deletes; build from
# /opt/evolving-infra so pip never runs in a removed directory.
COPY evolving_infra/engine/pyproject.toml /opt/evolving-infra/evolving_infra/engine/pyproject.toml
WORKDIR /opt/evolving-infra
RUN pip uninstall -y sglang sgl-router sglang-router 2>/dev/null || true \
 && rm -rf /sgl-workspace/sglang \
 && cd /opt/evolving-infra/evolving_infra/engine \
 && mkdir -p decoupled_engine && touch README.md decoupled_engine/__init__.py \
 && PIP_CONSTRAINT= pip install -e /opt/evolving-infra/evolving_infra/engine \
 && pip list 2>/dev/null | grep -i -E '^(sglang-kernel|flashinfer-python|mooncake-transfer-engine|torch) '

# FlashInfer's prebuilt kernels at the exact version the engine resolved.
RUN FI=$(pip show flashinfer_python | awk '/^Version/{print $2}') \
 && pip install --no-deps "flashinfer-cubin==${FI}" --index-url https://flashinfer.ai/whl \
 && (! pip show flashinfer-jit-cache >/dev/null 2>&1 \
     || pip install --no-deps "flashinfer-jit-cache==${FI}" --index-url https://flashinfer.ai/whl/cu130)

# Mooncake transfer engine rebuilt with the polling-only RDMA patch (opt-in via MC_RDMA_POLLING_ONLY=1),
# the read fence (a failed synchronous batch returns -2 only once none of its transfers is still
# moving data, so the reader may reuse its pages; a batch that still moves data when it returns -1
# is kept, never freed, for the reader to poll and free once its transfers ended), the EFA post
# limit (a post that libfabric refuses with FI_EAGAIN for 30 s fails, and the peer handle is
# dropped so that the next transfer redoes the handshake), the EFA peer records (no peer address
# is removed from libfabric's address vector, and a handshake does not hold the endpoint lock
# across its RPC) and, with MOONCAKE_USE_EFA=ON, the AWS EFA transport. The EFA transport links libfabric.so.1: the
# distro libfabric-dev provides the headers and the link-time library; on an EFA host the AWS
# installation (/opt/amazon/efa/lib, first on LD_LIBRARY_PATH) is loaded instead. Its engine.so
# replaces the pip wheel's; the wheel's store module is disabled because the rebuilt engine is built
# without the store.
COPY docker/patches/mooncake-rdma-polling-only.patch /opt/mooncake/rdma-polling-only.patch
COPY docker/patches/mooncake-sync-read-fence.patch /opt/mooncake/sync-read-fence.patch
COPY docker/patches/mooncake-efa-eagain-limit.patch /opt/mooncake/efa-eagain-limit.patch
COPY docker/patches/mooncake-efa-peer-records.patch /opt/mooncake/efa-peer-records.patch
RUN if [ "${MOONCAKE_USE_EFA}" = ON ]; then \
      apt-get update && apt-get install -y --no-install-recommends libfabric-dev \
      && rm -rf /var/lib/apt/lists/*; \
    fi \
 && git clone --depth 1 --branch "${MOONCAKE_VERSION}" https://github.com/kvcache-ai/Mooncake /opt/mooncake/src \
 && cd /opt/mooncake/src \
 && git submodule update --init --depth 1 extern/pybind11 \
 && git apply /opt/mooncake/rdma-polling-only.patch \
 && git apply /opt/mooncake/sync-read-fence.patch \
 && git apply /opt/mooncake/efa-eagain-limit.patch \
 && git apply /opt/mooncake/efa-peer-records.patch \
 && mkdir build && cd build \
 && cmake -G Ninja .. -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DWITH_STORE=OFF \
      -DWITH_P2P_STORE=OFF -DWITH_EP=OFF -DWITH_STORE_RUST=OFF -DUSE_ETCD=OFF -DUSE_HTTP=OFF \
      -DUSE_EFA="${MOONCAKE_USE_EFA}" \
      -DBUILD_UNIT_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARK=OFF \
      -DPython3_EXECUTABLE="$(which python3)" \
      -DCMAKE_EXE_LINKER_FLAGS=-L/usr/local/cuda/lib64/stubs \
      -DCMAKE_SHARED_LINKER_FLAGS=-L/usr/local/cuda/lib64/stubs \
 && ninja engine \
 && MC=$(python3 -c 'import os, importlib.util as u; print(os.path.dirname(u.find_spec("mooncake").origin))') \
 && cp "$MC/engine.so" "$MC/engine.so.pip" \
 && cp "$(find /opt/mooncake/src/build -name 'engine*.so' | head -1)" "$MC/engine.so" \
 && sed -i 's/^    from mooncake.store import BufferPool$/    raise ImportError("mooncake.store disabled for the patched engine")/' "$MC/buffer_pool.py" \
 && grep -q 'disabled for the patched engine' "$MC/buffer_pool.py" \
 && ! (ldd "$MC/engine.so" | grep 'not found' | grep -v libcuda.so.1) \
 && { [ "${MOONCAKE_USE_EFA}" != ON ] || ldd "$MC/engine.so" | grep -q 'libfabric.so.1'; } \
 && cd / \
 && rm -rf /opt/mooncake/src/build

# On AWS EFA nodes run by Modal, the node's libibverbs (and libefa, libfabric) replace the image's and
# come from rdma-core with private ABI 59 (releases 59 to 62). Mooncake's CUDA build links libmlx5,
# whose distro build (rdma-core 50, private ABI 34) then fails to load. The libmlx5 of rdma-core 59
# goes to /opt/rdma-core-pabi59/lib, for LD_LIBRARY_PATH on such nodes only (examples/modal/pear_node.py).
ARG RDMA_CORE_PABI59_VERSION=59.0
RUN if [ "${MOONCAKE_USE_EFA}" = ON ]; then \
      apt-get update && apt-get install -y --no-install-recommends libnl-3-dev libnl-route-3-dev libudev-dev \
      && rm -rf /var/lib/apt/lists/* \
      && git clone --depth 1 --branch "v${RDMA_CORE_PABI59_VERSION}" https://github.com/linux-rdma/rdma-core /tmp/rdma-core \
      && cmake -S /tmp/rdma-core -B /tmp/rdma-core/build -G Ninja -DNO_PYVERBS=1 -DNO_MAN_PAGES=1 \
      && ninja -C /tmp/rdma-core/build \
      && mkdir -p /opt/rdma-core-pabi59/lib \
      && cp -a /tmp/rdma-core/build/lib/libmlx5.so* /opt/rdma-core-pabi59/lib/ \
      && grep -q IBVERBS_PRIVATE_59 /opt/rdma-core-pabi59/lib/libmlx5.so.1 \
      && rm -rf /tmp/rdma-core; \
    fi

# ---------------------------------------------------------------- router
# The toolchain comes from evolving_infra/router/core/rust-toolchain.toml; dependencies from its Cargo.lock.
COPY evolving_infra/router/core /opt/evolving-infra/evolving_infra/router/core
RUN if ! command -v rustup >/dev/null && [ ! -x /root/.cargo/bin/rustup ]; then \
      curl --proto '=https' --tlsv1.2 --retry 3 -sSf https://sh.rustup.rs \
        | sh -s -- -y --profile minimal --default-toolchain none; \
    fi \
 && export PATH=/root/.cargo/bin:$PATH \
 && cd /opt/evolving-infra/evolving_infra/router/core \
 && rustup show active-toolchain \
 && cargo build --release --locked --bin sgl-router \
 && install -D -m 0755 target/release/sgl-router /usr/local/bin/sgl-router \
 && rm -rf target /root/.cargo/registry /root/.cargo/git \
 && sgl-router --version

# ---------------------------------------------------------------- engine
# The engine's code over the stub; the editable install already points here.
COPY evolving_infra/engine /opt/evolving-infra/evolving_infra/engine
RUN PIP_CONSTRAINT= pip install --no-deps -e /opt/evolving-infra/evolving_infra/engine \
 && python3 -c 'import decoupled_engine.srt.server_args' \
 && pip list 2>/dev/null | grep -i -E '^(decoupled-engine|sglang-kernel|flashinfer-python|mooncake-transfer-engine|torch) '

# ---------------------------------------------------------------- frontend, indexer, planner
# Their own venv with the pinned Dynamo indexer (python -m dynamo.indexer). fastapi < 0.142: 0.142
# turns on OpenTelemetry export at startup and the frontend exits.
COPY pyproject.toml README.md LICENSE NOTICE /opt/evolving-infra/
COPY evolving_infra/router/frontend /opt/evolving-infra/evolving_infra/router/frontend
COPY evolving_infra/router/indexer /opt/evolving-infra/evolving_infra/router/indexer
COPY evolving_infra/router/client /opt/evolving-infra/evolving_infra/router/client
COPY evolving_infra/router/gateway /opt/evolving-infra/evolving_infra/router/gateway
COPY evolving_infra/planner /opt/evolving-infra/evolving_infra/planner
COPY evolving_infra/launch /opt/evolving-infra/evolving_infra/launch
COPY examples /opt/evolving-infra/examples
RUN python3 -m venv /opt/indexer-venv \
 && /opt/indexer-venv/bin/pip install -q "ai-dynamo==${DYNAMO_VERSION}" msgpack pyzmq \
 && /opt/indexer-venv/bin/pip install -q "/opt/evolving-infra[frontend,indexer,planner]" 'fastapi<0.142' \
 && /opt/indexer-venv/bin/python -c 'import dynamo.llm, evolving_infra.router.frontend, evolving_infra.router.indexer, evolving_infra.router.gateway, evolving_infra.planner, evolving_infra.launch' \
 && ln -s /opt/indexer-venv/bin/evolving-infra /usr/local/bin/evolving-infra

# ---------------------------------------------------------------- replay client
# Trie pins transformers 4.57.6, so it gets a venv of its own; the router client SDK beside it serves
# the prepared-path adapter in benchmarks/replay.
COPY benchmarks /opt/evolving-infra/benchmarks
RUN python3 -m venv /opt/trie-venv \
 && /opt/trie-venv/bin/pip install -q /opt/evolving-infra/benchmarks/trie 'openai==2.30.0' 'httpx==0.28.1' tiktoken pillow \
 && /opt/trie-venv/bin/pip install -q "/opt/evolving-infra[client]" \
 && /opt/trie-venv/bin/python -c 'import trie.cli, evolving_infra.router.client'

ENV PYTHONUNBUFFERED=1 \
    SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false \
    SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600 \
    SGLANG_DISAGGREGATION_WAITING_TIMEOUT=3600 \
    MOONCAKE_PROTOCOL=rdma \
    DECOUPLED_ENGINE_DIR=/opt/evolving-infra/evolving_infra/engine/decoupled_engine

WORKDIR /opt/evolving-infra
