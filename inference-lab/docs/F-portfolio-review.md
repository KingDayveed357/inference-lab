# F. Senior Engineering Review of the Portfolio Proposal

> Reviewer stance: a senior inference engineer reading a junior engineer's 16-week proposal.
> The proposal under review is [C. Portfolio](C-portfolio.md) and v1 of [B. Roadmap](B-roadmap.md).
> I wrote v1 myself; this review treats it as someone else's work. Verdict and required changes are at the end.

---

## 0. Summary verdict

**Direction: sound. As written: not credible enough.** An experienced reviewer would find three problems within ten minutes:

1. **The engine doesn't own its model.** `tinyinfer` v1 treats the Hugging Face model as a black box. Its "paged KV cache"
   could therefore only *account* for memory, while HF still stored KV contiguously per sequence. A reviewer would ask
   "show me where your block table is used inside attention", and there would be no answer. **This is the most important flaw.**
2. **CPU-only evidence for GPU-shaped claims.** Batching, paging and scheduling results measured on a 4-core laptop CPU
   with a 135M model are dominated by Python overhead and the CPU's weak compute. Several conclusions won't transfer to GPUs
   unless they're re-validated there.
3. **Benchmarks without calibration.** A homemade load generator that has never been checked against a known server or an
   established tool produces numbers nobody should trust, including you.

Everything below expands on these and on smaller issues. The required changes are folded into
[B. Roadmap v2](B-roadmap.md).

---

## 1. `tinyinfer`: the inference engine

### 1.1 Architectural weaknesses and unrealistic assumptions

| # | Problem in v1 | Why it matters | Fix (now in roadmap v2) |
|---|---|---|---|
| T1 | HF model used as a black box `model(ids).logits` for the whole term | You can't implement real paged KV, ragged batching, chunked prefill or prefix-block reuse without controlling attention and the KV layout. Week 7 v1 would have been a **simulation presented as an implementation**, which is the fastest way to lose credibility. | **New Week 3: "Own the model".** Implement a Llama-architecture forward pass in plain PyTorch, loading HF `safetensors` weights, with *your* KV cache tensors. HF stays only as the correctness reference. |
| T2 | GPT-2 as the workhorse model | GPT-2 has learned positional embeddings, full multi-head attention, no RoPE, no GQA and no SwiGLU. Modern serving decisions (KV size, GQA, RoPE positions in paged caches) don't show up on it. | Workhorse becomes **SmolLM2-135M** (Llama architecture with GQA: 9 query heads, 3 KV heads). Qwen2.5-0.5B is the scale-up model. GPT-2 stays only for the first exploration demo. |
| T3 | Week 5 success criterion: "batched outputs == individual outputs" | Floating-point addition isn't associative. Different batch shapes pick different kernel reduction orders, so logits differ in the last bits and greedy outputs *can diverge* after many tokens. The criterion is wrong and would teach a false belief. | Criterion becomes **logit closeness (max abs diff below a stated tolerance) + top-1 agreement ≥ 99% over N positions**, plus an explicit note on batch invariance (see Thinking Machines, *Defeating Nondeterminism in LLM Inference*, 2025). |
| T4 | Static batching with left-padding on HF, then "re-pad per step" for continuous batching | Padding wastes compute in proportion to length variance, and re-padding every step costs O(batch × seq) copies. That isn't how continuous batching works. | With your own model: **ragged/packed batches** (concatenate sequences, track per-sequence offsets, attention per sequence or with a block-diagonal mask). Padding-based static batching remains only as the Week 6 baseline. |
| T5 | Prefill and decode treated as separate phases with no interference model | In real engines a long prefill entering the batch stalls every running decode (ITL spikes). That's *the* scheduling problem behind chunked prefill and disaggregation (book §5.5). | Add **chunked prefill** to the continuous-batching weeks, with an ITL-spike experiment before and after. |
| T6 | No request cancellation | When clients disconnect mid-stream, naive servers keep generating. In production that can waste a large share of GPU time under load. Reviewers ask about it. | Cancellation propagates from HTTP disconnect → scheduler → frees KV blocks. Tested, and measured under a workload with abandoned requests. |
| T7 | Per-request sampling parameters ignored in batching | Real batches mix temperature, top-p, max_tokens and stop sequences per request. A sampler that only takes one `SamplingParams` per batch is a toy. | **Batched sampler** with per-row params (vectorized temperature/top-k/top-p), stop sequences and max-context handling. |
| T8 | Quantization v1: hand-written int8 that dequantizes in Python | It'll be slower than fp32, which is educational, but "my quantization is slower" without a working fast path reads as a failed project. | Keep the hand-written reference (for understanding), **and** compare it with a real fast path: PyTorch/torchao int8 kernels on CPU and llama.cpp GGUF. Add **KV cache quantization** (int8 KV) as the step that matters most for capacity. |
| T9 | Speculative decoding: greedy-only | Greedy-only spec decoding skips the actual algorithm (rejection sampling preserves the target distribution). Also, on CPU a 135M draft for a 360M target has a cost ratio of only ~2.7×, so speedups will be small or negative, which is a fine result if explained. | Greedy first (exactness test), then **rejection-sampling verification** with a statistical test that output distributions match. Choose draft/target pairs by measured cost ratio. |
| T10 | Tiny models on CPU make **Python overhead** a large fraction of step time | Your "batching speedup" could partly be "amortizing Python overhead", a real but different effect from amortizing weight reads. Confusing the two is a classic junior mistake. | Every runtime week reports a **step-time breakdown** (model compute vs scheduler/sampler/Python overhead) using `py-spy`/`torch.profiler`. GPU weeks re-run the key experiments. |

### 1.2 Educational vs production-grade

Be explicit in the README about which is which. Reviewers respect a clear scope; they punish implied claims.

| Component | Your implementation is… | A production version additionally has… |
|---|---|---|
| Model forward | Educational: PyTorch eager, SDPA attention, single device | Fused kernels (FlashAttention/FlashInfer), CUDA graphs, tensor parallelism, many architectures |
| Paged KV | **Real but slow**: block table → gather into contiguous K/V → SDPA | Attention kernels that read directly from paged blocks without the gather copy |
| Scheduler | Production-*shaped*: same state machine, same policies | Async CPU/GPU overlap, multi-step scheduling, separate engine process |
| Prefix cache | Production-shaped: hash-chained blocks + refcount + LRU | Radix tree (SGLang), cache-aware routing across replicas, tiered storage (CPU/SSD) |
| Server | Production-shaped: OpenAI-compatible SSE, cancellation, backpressure | API server in a separate process from the engine loop, auth, multi-model |
| Gateway | Educational in Python; overhead measured | Envoy/nginx or a Go/Rust proxy, or Kubernetes Gateway API Inference Extension |

### 1.3 Not ambitious enough in v1
- **No "make it fast" work.** v1 only builds features; it never profiles a hot path and optimizes it. Add a GPU
  optimization sprint: CUDA graphs and/or `torch.compile` for the decode step, a launch-overhead measurement, a fused
  sampler, and a target set as a numeric speedup.
- **No failure engineering.** Nothing tests what happens when a replica dies mid-stream, memory runs out, or a client stalls.
- **No GPU validation of runtime claims.** Fixed by Week 11 v2, which re-runs the Weeks 6–9 experiments on a T4.

### 1.4 Missing concepts (now added)
Chunked prefill · prefill/decode interference · preemption policy (recompute vs swap) · request cancellation ·
per-request batched sampling · stop sequences · chat templates · KV cache quantization · batch invariance and numerical
determinism · goodput under SLO · CUDA graphs and kernel launch overhead · rejection-sampling speculative decoding.

### 1.5 Comparison with established engines

| Capability | tinyinfer (v2 target) | vLLM | SGLang | llama.cpp | TensorRT-LLM |
|---|---|---|---|---|---|
| Language / core | Python + PyTorch | Python + CUDA/Triton kernels | Python + CUDA/Triton kernels | C/C++ (ggml) | C++/CUDA + Python APIs |
| Primary target | Learning; CPU + one GPU | High-throughput GPU serving | GPU serving; agentic/multi-turn, structured output | CPU, Apple Silicon, consumer GPUs, edge | Peak performance on NVIDIA GPUs |
| Continuous batching | Yes | Yes | Yes | Yes (parallel server slots) | Yes ("in-flight batching") |
| Paged KV | Yes (gather-based, slow) | Yes (PagedAttention, introduced this idea) | Yes | Its own KV-cache design (check current docs) | Yes |
| Prefix caching | Hash-chained blocks | Automatic, hash-based blocks | **RadixAttention** (radix tree) | Prompt cache per slot | KV reuse |
| Chunked prefill | Yes | Yes | Yes | Batched prompt processing | Yes |
| Quantization | int8 reference + KV int8 | Many formats (AWQ, GPTQ, FP8, …) | Many formats | **GGUF k-quants** (its signature strength) | FP8/FP4/INT4/INT8 |
| Speculative decoding | Draft–target + n-gram | Several methods | Several methods incl. EAGLE | Draft model, n-gram | Several methods |
| CUDA graphs / kernels | One optimization sprint | Yes | Yes | Backend-specific | Compiled/optimized engines |
| Parallelism | None (design note only) | TP/PP/EP | TP/PP/EP/DP | Layer split across devices | TP/PP/EP |

(Engine features change fast. Before publishing any comparison, check each project's current docs and pin the versions you tested.)

**The question you will be asked:** "How is this different from [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)
or the dozens of other mini-vLLMs?" Answer honestly: **it isn't novel, and it doesn't need to be.** Its value is
(a) built from first principles with tests proving correctness against a reference, (b) every design decision backed by
a measurement, (c) the studies explaining the gap to production engines component by component.
Read nano-vllm *after* you've built your scheduler (Week 8), not before, and write up the differences.

---

## 2. `inferbench`: benchmarking and load testing

### 2.1 Weaknesses and unrealistic assumptions

| # | Problem | Why it matters | Fix |
|---|---|---|---|
| B1 | **Never calibrated** | A benchmark tool is a measuring instrument. Uncalibrated instruments give confident wrong numbers. | Build a **mock streaming server** that emits tokens with a known TTFT/ITL schedule. inferbench must recover them within tolerance. |
| B2 | The client could be the bottleneck | A single Python asyncio process parsing SSE at high request rates saturates one core and inflates latency, so you'd be measuring your client. | Report client CPU utilization. Find the max req/s at which calibration still holds and refuse to run above it (or shard across processes). |
| B3 | Coordinated omission | Closed-loop load and "send next after previous finishes" hide queueing delays (Gil Tene's term). v1 named open vs closed loop but had no acceptance check. | Open-loop schedule fixed in advance; latency measured from the *scheduled* send time, not the actual send. Test: an artificially stalled server must show the stall in P99. |
| B4 | SSE chunks treated as tokens | Servers may batch several tokens per chunk, or send empty or role chunks. ITL from chunks is wrong. | Count tokens by re-tokenizing the output, or use the server's `usage` field. Report both chunk ITL and token ITL. |
| B5 | Synthetic uniform lengths | Real input/output lengths are heavy-tailed. Uniform workloads flatter static batching and hide head-of-line blocking. | Workload profiles from real conversation-length distributions (e.g. public chat datasets), plus a shared-prefix profile and a long-context profile. Each profile is versioned. |
| B6 | No statistics | "Engine A is 7% faster" from one run on a throttling laptop is noise. | Repeated runs, bootstrap confidence intervals, a coefficient-of-variation gate. Differences inside the CI are reported as "no significant difference". |
| B7 | Missing **goodput** | Peak throughput is meaningless if half the requests miss the SLO. Goodput = requests/s that meet all SLOs (from the DistServe paper). | Goodput becomes the headline metric of every load test. |

### 2.2 Educational vs production
Established tools already do this: `vllm bench serve`, NVIDIA's GenAI-Perf, guidellm, plus generic tools like k6 and Locust.
**Building a small one is justified only as a learning exercise if you cross-validate it** against at least one of them
on the same server (Week 12). A reviewer won't ask "why didn't you use vllm bench?" if you show agreement within tolerance.

---

## 3. `studies/`: engine, quantization, GPU and speculative studies

### 3.1 Weaknesses
- **Unfair comparisons ("benchmark crimes").** Different engines with default settings use different precisions, max
  lengths, batch limits, sampling defaults and EOS handling. Every comparison must fix: identical weights and precision
  (or an explicit precision axis), a fixed output length (ignore EOS), the same tokenizer count, the same workload file,
  warm caches documented, and versions plus full configs committed.
- **Quality not held constant.** Speed comparisons across quantization levels are meaningless without quality numbers on the same rows.
  Perplexity alone is weak. Add **KL divergence / top-1 agreement vs the fp16 reference** and a small task eval via
  EleutherAI's lm-evaluation-harness.
- **Hardware caveat on T4.** T4 is Turing (2018): no bf16 tensor cores, and FlashAttention-2 kernels need Ampere or newer.
  Results describe *T4 behaviour*. Say so, and don't generalize to H100s; reason about them with the book's §2.4 roofline method instead.
- **Laptop noise.** Thermal throttling makes CPU studies drift over long runs. Interleave configurations (A B A B…)
  instead of running all of A and then all of B.

### 3.2 Not ambitious enough
Studies stated conclusions but never tested a **prediction**. Every study now starts with a back-of-envelope model
(bandwidth ceiling, KV capacity, acceptance-rate speedup formula) and reports measured-vs-predicted. That's what separates
engineering from benchmarking.

---

## 4. `inference-platform`: production-style serving

### 4.1 Weaknesses and unrealistic assumptions

| # | Problem | Fix |
|---|---|---|
| P1 | Docker Compose on a laptop described as "production-style" | Call it a **local reproduction of production patterns**. Add one stretch milestone on local Kubernetes (kind/k3d) with queue-depth-based autoscaling (KEDA or a custom-metrics HPA), which is the real industry pattern. |
| P2 | Python gateway in the hot path, overhead never measured | Measure added P50/P99 latency vs direct-to-replica. Acceptance: < 2 ms P50 overhead at target load, or a documented reason. |
| P3 | Retries for streaming requests not thought through | You can't transparently retry a stream after tokens were sent. Define the policy: retry only before the first byte, otherwise fail fast with a clear error. |
| P4 | No failure testing | Chaos tests: kill a replica mid-stream, slow a replica, fill KV memory, drop the client. Each needs expected behaviour written down first. |
| P5 | No fairness or multi-tenancy | Add priority classes and per-tenant token-based rate limits (tokens, not requests: a 10k-token request isn't equal to a 10-token one). |
| P6 | Cache-aware routing without load awareness | Pure prefix affinity creates hot spots. Real systems balance cache hit rate against load (see the book §5.3.3, llm-d and the Kubernetes Gateway API Inference Extension). Policy must combine both, with an experiment showing the trade-off. |
| P7 | Autoscaling only simulated | Keep the simulator (it's the right tool for cold-start reasoning), but **validate the simulator** against a real scale-up event on compose or kind. |

### 4.2 Missing concepts
Graceful drain · readiness vs liveness · model versioning and canary rollout · load shedding vs queueing · token-based rate
limiting · end-to-end request IDs/tracing · SLO-based alerting · security basics (auth, not logging raw prompts by default).

---

## 5. Build it yourself vs use an existing library

**Rule of thumb:** implement it yourself when *the mechanism is the lesson*. Use a library when the component is
commodity plumbing, or when writing it would teach you about something other than inference.

| Implement yourself | Use an existing library / tool | Don't build (out of scope) |
|---|---|---|
| Generation loop, batched sampler (per-request params, stop sequences) | Tokenizer: HF `tokenizers` / `transformers` | Your own tokenizer |
| Llama-architecture forward pass (RMSNorm, RoPE, GQA attention, SwiGLU) | Weight loading: `safetensors`; matmul/BLAS: PyTorch | Custom CUDA kernels (Triton is an optional post-W16 track) |
| KV cache tensors, block manager, paged gather, preemption | Attention math primitive: `torch.nn.functional.scaled_dot_product_attention` | FlashAttention-style kernels |
| Scheduler: continuous batching, chunked prefill, admission, cancellation | HTTP server: FastAPI + uvicorn; HTTP client: httpx/aiohttp | Your own HTTP/SSE server |
| Prefix cache (hash-chained blocks, refcount, LRU) | Metrics export: `prometheus-client`; Prometheus + Grafana | Your own metrics database |
| Int8 weight quantization (reference) and int8 KV quantization | Fast quantized inference: llama.cpp (GGUF), torchao | Your own GGUF / AWQ / GPTQ implementation |
| Speculative decoding (draft–target, n-gram, rejection sampling) | Evaluation: lm-evaluation-harness, HF `datasets` | Your own eval benchmarks |
| Load generator core, percentile/bootstrap statistics, mock server | Cross-check: `vllm bench serve` or guidellm | – |
| Gateway routing policies, admission control, token rate limiter | Containers: Docker/Compose; optional kind + KEDA | Your own orchestrator |
| Autoscaling simulator, cost model | Production engines for comparison: vLLM, llama.cpp | Multi-GPU parallelism (design note only) |

---

## 6. Required changes before Week 1

1. Insert **Week 3: Own the model** (Llama-architecture forward pass). Everything downstream builds on it.
2. Switch the workhorse model to **SmolLM2-135M**. Qwen2.5-0.5B is the scale-up model.
3. Replace exact-equality batching tests with **tolerance + top-1 agreement** criteria.
4. Add **calibration** (mock server) and **cross-validation** (vllm bench / guidellm) to inferbench.
5. Make **goodput under SLO** the headline load-test metric.
6. Add chunked prefill, cancellation, batched sampling, KV quantization, rejection-sampling speculation, and a GPU optimization sprint.
7. Re-run key CPU experiments on GPU (Week 11).
8. Add failure testing, token-based rate limiting and measured gateway overhead to the platform.
9. Every week ends with an **engineering review gate** ([G. Weekly Review](G-weekly-review.md)). Code that works isn't enough to pass.

**Cost of these changes:** roughly one extra week of work. It's absorbed by merging containerization into the gateway
week and splitting the old "everything production" weeks differently. The two buffer weeks stay. If the scope still
proves too large, the first cut is the Kubernetes stretch goal, then the platform chaos tests. Never cut the correctness tests.
