# Qwen4 Q8 on two V100s

This is the production configuration for Qwen4-35B-A3B Q8_0 on two Tesla V100 PCIe cards with 32 GiB each. It runs one 131,072-token slot with FP16 KV, a Q8_0 DFlash2 draft, and CUDA peer access.

The final setting uses a target microbatch of 896 and a draft microbatch of 512. Splitting those settings took GPU 1 from 348 MiB free in the previous tune to roughly 550 MiB free. In the three-run comparison, one code request plus one prose request took 5.4% less time. Code decode on its own fell from 140.8 to 131.2 tokens/s. See [the measurements](benchmarks/README.md).

## Run it

You need Docker Compose with GPU support, the NVIDIA Container Toolkit, two visible V100 32 GiB cards, and at least 61 GB of free disk space for the weights, plus room for the image. Run the image build on the GPU host so the native CPU build matches that machine.

~~~sh
bash download-models.sh
docker compose build
docker compose up -d --wait --wait-timeout 360
curl -fsS http://127.0.0.1:8185/health
curl -fsS http://127.0.0.1:8185/v1/models
~~~

The health endpoint returns HTTP 503 while the model loads. On the benchmark host, loading took about two minutes. Use `http://127.0.0.1:8185/v1` as the OpenAI-compatible base URL and `qwen4-35b-a3b` as the model ID. In Dockge, use this checkout as the stack directory.

Compose defaults to a loopback bind. If your client runs on another machine, set `QWEN_BIND_ADDRESS` in a local `.env` file to the server interface you want to expose. The service has no API key configured. `QWEN_PORT` overrides port 8185 and `QWEN_MODEL_DIR` points to an existing directory containing both Qwen shards and the draft. With a custom model directory, pass the same path to `bash download-models.sh /path/to/models`.

## Settings that mattered

| Setting | Value |
| --- | --- |
| Qwen target | Unsloth Qwen4-35B-A3B Q8_0, both GGUF shards |
| Draft | RadixArk Qwen4 DFlash2, dzannotti Q8_0 GGUF conversion |
| Context and slots | 131,072 tokens, one slot |
| Target batch / microbatch | 4,096 / 896 |
| Draft microbatch / depth / cutoff | 512 / 7 / 0.35 |
| CUDA layer split | 0.21 / 0.79 |
| Embedding placement | Token and per-layer embeddings on CUDA0 |
| KV cache | FP16 for keys and values, using the pinned build defaults |
| Peer access | `GGML_CUDA_P2P=1` |

The CUDA split leaves room on GPU 0 for the large per-layer embedding table. On the measured build, a 1,024-token microbatch ran out of memory during prefill at 128K. At the exact context limit, one prose request returned 122 of 128 requested tokens. Eight spare tokens let that prompt return all 128.

## Build and model sources

The image pins llama.cpp to `59b7165` and applies the Qwen4 attention-input capture change from `c57ff65`. The patch lets the draft read the hidden states it expects. The Dockerfile uses CUDA 12.9.1 and targets Volta SM70. The measurements came from the same source revisions in a Debian runtime with CUDA 12.8 libraries mounted from the host. Expect to recheck throughput and memory use if you build the standalone image. [llama.cpp base commit](https://github.com/ggml-org/llama.cpp/commit/59b716523f1ba73be12a9f0f51eb4c072b7fa523) · [Qwen4 DFlash2 patch](https://github.com/ggml-org/llama.cpp/pull/33695)

The download script pins the GGUF revisions and checks each file against its published SHA-256. Each model comes from its own repository and follows its upstream terms. [Target GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/Q8_0) · [Draft GGUF](https://huggingface.co/dzannotti/Qwen4-35B-A3B-DFlash2-GGUF/tree/cfeef2476d79442f79b58afd85beabdc940724e8) · [Original RadixArk drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
