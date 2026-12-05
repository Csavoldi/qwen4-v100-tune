ARG CUDA_VERSION=12.9.1
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake curl git libcurl4-openssl-dev libssl-dev \
    libzstd-dev ninja-build zlib1g-dev && rm -rf /var/lib/apt/lists/*

WORKDIR /llama.cpp
RUN git init && \
    git fetch --depth=1 https://github.com/ggml-org/llama.cpp.git 59b716523f1ba73be12a9f0f51eb4c072b7fa523 && \
    git checkout --detach FETCH_HEAD && \
    curl -fsSL https://github.com/ggml-org/llama.cpp/commit/c57ff65f950d89a03d9f30aa3807ef6e964c81c1.patch -o /tmp/qwen4-dflash2.patch && \
    git apply --include=src/models/qwen4exp.cpp /tmp/qwen4-dflash2.patch && \
    grep -q capture_attn_mix src/models/qwen4exp.cpp

ARG BUILD_JOBS=8
RUN cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_GRAPHS=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_TESTS=OFF \
    && cmake --build build --target llama-server --parallel "$BUILD_JOBS"

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl libcurl4t64 libgomp1 libssl3t64 libstdc++6 libzstd1 zlib1g \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /llama.cpp/build/bin/ /opt/llama/bin/
COPY --from=build /llama.cpp/LICENSE /opt/llama/LICENSE
ENV LD_LIBRARY_PATH=/opt/llama/bin:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
ENTRYPOINT ["/opt/llama/bin/llama-server"]
