# Benchmarks

Two Tesla V100 PCIe 32 GiB cards ran one Qwen4-35B-A3B Q8_0 slot at 131,072 tokens with FP16 KV and P2P enabled. CUDA copied a 16 MiB buffer directly between cards at 10.1 GB/s in either direction. The same transfer through pinned host memory ran at about 6.1 GB/s.

## Choosing the microbatch

Each row is the median of three runs. The cold code prompt had 3,109 tokens and the cold prose prompt had 2,541. Both requested 256 output tokens. The final choice minimized the combined time for one request of each kind. The 512 / 896 setting led 512 / 768 by 0.5% on that measure.

| Draft / target microbatch | Prose prefill / decode | Code prefill / decode | Combined time | GPU 1 free |
| --- | ---: | ---: | ---: | ---: |
| Auto / 768 | 2,353 / 47.8 tok/s | 2,393 / 140.8 tok/s | 9.57 s | 348 MiB |
| 512 / 768 | 2,278 / 53.5 tok/s | 2,401 / 135.5 tok/s | 9.10 s | 624 MiB |
| **512 / 896** | **2,456 / 53.9 tok/s** | **2,435 / 131.2 tok/s** | **9.05 s** | **552 MiB** |

At a target microbatch of 512, raising the draft cutoff from 0.35 to 0.50 moved median prose decode from 50.5 to 51.3 tok/s and code decode from 132.1 to 122.8 tok/s. At 0.60, the rates were 49.8 and 106.9 tok/s. The final tune uses 0.35.

## At the context limit

Each row is one cold run with 128 output tokens. Prefill took about 84 seconds in both cases.

| Workload | Prompt tokens | Prefill | Decode | Draft acceptance |
| --- | ---: | ---: | ---: | ---: |
| Code | 130,944 | 1,560 tok/s | 95.4 tok/s | 69% |
| Prose | 130,936 | 1,560 tok/s | 53.9 tok/s | 46% |

The code run used the full budget and set the server's truncation flag while returning all 128 tokens. An earlier prose run at the exact limit returned 122. At 98,000 uncached prompt tokens, a separate retrieval test recovered three markers placed at 5%, 50%, and 90% of the prompt. It ran at 1,895 tok/s prefill and 64.0 tok/s decode. Two generated Python functions also passed nine small unit cases.

## Waiting for the first token

These synthetic conversations used the production OpenAI-compatible endpoint over the LAN. Each row is the median of three cold/warm pairs. Warm prefill processed only the new suffix.

| Workload | First token, cold / warm | Warm cache hits / new tokens | Prefill, cold / warm | Decode, cold / warm |
| --- | ---: | ---: | ---: | ---: |
| Code | 4.44 / 0.35 s | 11,247 / 36 | 2,691 / 107 tok/s | 99.8 / 120.9 tok/s |
| Prose | 4.89 / 0.37 s | 12,586 / 33 | 2,727 / 92 tok/s | 53.9 / 56.8 tok/s |

The p95 gap between visible streaming chunks was 45–49 ms. When two cold requests arrived at once, code began streaming at 4.80 seconds and prose at 10.95 seconds. Both finished in 13.84 seconds, or 18.5 output tokens/s over the whole run including prefill and queueing.

## Reproduce the throughput runs

The scripts use Python's standard library and call the same API as the original benchmarks.

~~~sh
python3 benchmarks/short.py http://127.0.0.1:8185 /tmp/qwen-short.json
python3 benchmarks/full_context.py http://127.0.0.1:8185 /tmp/qwen-128k.json
~~~

The full-context script defaults to eight spare tokens. Set `--spare-tokens 0` to probe the exact boundary. It records the server's truncation flag and the actual output length. A run with eight spare slots can still take roughly 85 seconds per request and occupies the one server slot until it finishes.
