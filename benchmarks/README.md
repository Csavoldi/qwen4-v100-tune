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

## Three-slot batch mode

These trials used three slots, Q8_0 keys and values in the target KV cache, Flash Attention, a logical batch of 4096, and 512-token microbatches for the target and draft. The Q8_0 weights, 0.21 / 0.79 GPU split, and DFlash2 depth 7 stayed in place. The [three-slot recipe](../README.md#three-slot-batch-mode) lists the Compose changes.

Three 64K slots passed a short concurrent test with 3,100 prompt tokens and 128 output tokens per slot. Three 80K slots passed a near-full test with 81,784 prompt tokens and 128 output tokens per slot.

| Workload | 64K slots, short prefill / decode | 80K slots, near-full prefill / decode |
| --- | ---: | ---: |
| Code | 746 / 37.6 tok/s | 1,625 / 2.1 tok/s |
| Prose | 666 / 43.1 tok/s | 1,485 / 2.7 tok/s |
| Recall | 1,095 / 30.9 tok/s | 1,640 / 31.5 tok/s |

The near-full run took 146 seconds in total. Code finished before the last prompt finished prefilling. The 2.1 and 2.7 tok/s rates include time spent waiting for prefill work in other slots. At 88K per slot the server ran out of GPU memory during concurrent prefill. At 96K it ran out during startup.

### Decode after all three prompts are cached

Each slot started with a 79,872-token prompt. On the second request, each reused 79,868 tokens, processed four prompt tokens, and returned 512 output tokens. All three began streaming about 2.6 seconds after submission.

| Workload | Initial prefill | Decode while all three streams emitted tokens |
| --- | ---: | ---: |
| Code | 1,601 tok/s | 62.8 tok/s |
| Prose | 840 tok/s | 24.3 tok/s |
| Recall | 1,688 tok/s | 17.7 tok/s |

Over the 8.14-second shared decode window, the server emitted **104.8 tok/s combined**. The recall answer was correct, and GPU 1 had 102 MiB free afterward. This was one run with three synthetic prompts.

## Reproduce the throughput runs

The scripts use Python's standard library and call the same API as the original benchmarks.

~~~sh
python3 benchmarks/short.py http://127.0.0.1:8185 /tmp/qwen-short.json
python3 benchmarks/full_context.py http://127.0.0.1:8185 /tmp/qwen-128k.json
~~~

The full-context script defaults to eight spare tokens. Set `--spare-tokens 0` to probe the exact boundary. It records the server's truncation flag and the actual output length. A run with eight spare slots can still take roughly 85 seconds per request and occupies the one server slot until it finishes.
