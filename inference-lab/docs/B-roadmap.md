# B. The Learning Roadmap, v2 (16 weeks + 2 buffer weeks)

> v2 incorporates the changes required by the [engineering review](F-portfolio-review.md). The biggest one:
> **Week 3 now builds our own model forward pass**, so paging, ragged batching and prefix caching are real implementations, not simulations.

**Design principle:** one central system, `tinyinfer`, grows every week. Each week starts with a *problem you can observe in
last week's code* and ends with a measured improvement, or a measured explanation of why there isn't one.

```
Phase 1  FOUNDATIONS          W1–W5    one request → our own model → a served, load-tested API
Phase 2  RUNTIME OPTIMIZATION W6–W10   batching, scheduling, paged KV, prefix caching, quantization
         ── buffer A + Phase 1–2 design review ──
Phase 3  HARDWARE & ENGINES   W11–W13  GPU port, engine shoot-out, optimization sprint, speculation
         ── buffer B + Phase 3 design review ──
Phase 4  PRODUCTION SYSTEMS   W14–W16  containers + gateway, observability + failure, capstone
```

**Pace:** 8–12 h/week. Weeks 3, 7 and 8 are the most likely to stretch. Moving on late is fine; moving on with gaps is not.

**Every week ends with a review gate** ([G. Weekly Review](G-weekly-review.md)). The next week starts only when
(1) every **must** acceptance criterion passes with evidence in the repo, and (2) you pass the oral review.
Code that runs isn't enough.

**How to read acceptance criteria.** *Must* = gate-blocking. *Target* = a numeric goal. Missing a target is acceptable
only with a profiler-backed explanation in your notes. Every number must come from a committed results file.

Legend: 🧱 foundational · 🔧 practical engineering · 🚀 advanced optimization.
Book references use the book's own section numbers.

**Models:** workhorse `SmolLM2-135M(-Instruct)` (Llama architecture, GQA); scale-up `SmolLM2-360M`, `Qwen2.5-0.5B-Instruct`;
`gpt2` only for the first exploration demo.

---

## Phase 1: Foundations

### Week 1: Anatomy of generation 🧱
*Full plan: [E-week-01.md](E-week-01.md).*
- **Concepts:** tokens; forward pass → logits; sampling (greedy, temperature, top-k, top-p); the autoregressive loop; prefill vs decode; TTFT, ITL, E2E, tokens/s; percentiles; warm-up and measurement noise.
- **Why:** every later optimization edits this loop, and every claim is checked with this measurement code.
- **Prerequisites:** Python, basic NumPy.
- **Build:** `tinyinfer` v0.1 (naive loop around `model(ids, use_cache=False)`, own sampler, incremental detokenizer, per-token timing) and `inferbench` v0.1 (single-request trials → JSON with environment capture).
- **Stack:** Python 3.12, PyTorch CPU, `transformers`, pytest, uv, matplotlib.
- **Experiments:** TTFT vs prompt length; ITL vs position (naive); model size vs tok/s and memory; threads; fp32 vs bf16.
- **Acceptance criteria:**
  - *Must:* greedy output == HF `generate(do_sample=False)` token-for-token on 5 prompts × 64 tokens.
  - *Must:* sampler statistical test: 20k samples, chi-square goodness-of-fit vs softmax probabilities, p > 0.01.
  - *Must:* detokenizer property test: 1,000 random token sequences (incl. emoji, accents), concatenated pieces == `decode(ids)`.
  - *Must:* every result JSON contains environment info and raw per-trial data.
  - *Target:* predicted fp32 weight memory within 15% of measured RSS growth (explain the remainder).
  - *Target:* median TTFT coefficient of variation < 5% across 10 trials (or a documented noise source).
- **Review focus:** the loop's cost model; why the mean is misleading; what a "trial" is.
- **Reading:** Preface, Ch. 0, §1.4, §2.1, §2.2–2.2.2.

### Week 2: The KV cache and the memory wall 🧱
- **Concepts:** Q/K/V intuition; why past K/V can be cached; KV size formula with GQA; compute- vs memory-bound; ops:byte ratio, arithmetic intensity, roofline; bandwidth ÷ model bytes as a decode ceiling.
- **Why:** the KV cache turns O(n²) generation into O(n), and memory-boundness underlies batching, quantization and speculation.
- **Prerequisites:** Week 1; matmul shapes.
- **Build:** KV-cache path using HF `past_key_values` that you hold, pass and measure; `tools/memory_calc.py` (weights + KV for any HF config); `tools/bandwidth.py` (measured memory bandwidth).
- **Experiments:** naive vs cached ITL curves; formula vs measured KV bytes; predicted decode ceiling vs measured tok/s; matmul batch sweep as a mini roofline.
- **Acceptance criteria:**
  - *Must:* cached greedy output == naive greedy output, 5 prompts × 256 tokens.
  - *Must:* KV formula == bytes of the actual cache tensors (exact), for SmolLM2-135M and Qwen2.5-0.5B.
  - *Must:* written derivation of the 1-request decode ceiling for your laptop, and measured tok/s as a percentage of it.
  - *Target:* cached ITL at position 500 ≤ 1.5× ITL at position 10 (naive ratio reported for contrast).
- **Review focus:** why decode is memory-bound; what GQA does to KV size and why; whether you can explain the gap to the ceiling.
- **Reading:** §2.2.1–2.2.4, §2.4–2.4.2, §2.5.

### Week 3: Own the model (new in v2) 🧱🚀 (may take 1.5 weeks)
- **Concepts:** Llama architecture: embedding, RMSNorm, rotary position embeddings (RoPE), grouped-query attention, SwiGLU MLP, tied embeddings; `safetensors` weight loading; preallocated KV cache tensors; positions as explicit inputs.
- **Why:** to implement paging, ragged batching, chunked prefill and prefix reuse, you must control attention and the KV layout. HF becomes your *test oracle*, not your runtime.
- **Prerequisites:** Weeks 1–2; tensor broadcasting.
- **Build:** `tinyinfer/model/llama.py` (~300–400 lines): loads SmolLM2/Qwen2.5 weights from safetensors; `forward(token_ids, positions, kv_cache, ...)`; attention via `torch.nn.functional.scaled_dot_product_attention`. Plus a `KVCache` class with preallocated `[layers, 2, max_tokens, kv_heads, head_dim]` storage.
- **Experiments:** your forward vs HF eager: speed for prefill and decode; memory footprint; where the time goes (`torch.profiler` on CPU).
- **Acceptance criteria:**
  - *Must:* per-module unit tests vs HF (RMSNorm, RoPE, attention, MLP), max abs diff < 1e-5 in fp32.
  - *Must:* full-model logits vs HF, max abs diff < 1e-4 (fp32), all positions, 5 prompts, both model families.
  - *Must:* greedy 256 tokens identical to HF on 5 prompts.
  - *Must:* no HF modeling code imported in `tinyinfer/model/` (tokenizer and config parsing allowed).
  - *Target:* decode speed within 1.3× of HF eager at batch 1.
- **Review focus:** RoPE mechanics and why positions must be explicit; GQA head mapping; why you preallocate the cache.
- **Reading:** §2.2.1–2.2.3 (re-read with code in hand), §4.2.1–4.2.2.

### Week 4: Model-serving API 🔧
- **Concepts:** serving lifecycle (load once, warm-up, liveness vs readiness); SSE streaming; OpenAI-compatible schema and chat templates; event-loop blocking; client-disconnect handling; cold start.
- **Why:** a model isn't a product until it's a service, and the two classic first bugs are a blocked event loop and generating for clients who've already left.
- **Build:** `tinyinfer.server` with `/v1/completions` and `/v1/chat/completions` (streaming + non-streaming), `/health`, `/ready`; engine on a dedicated worker thread fed by a queue; cancellation on disconnect. A deliberately broken `async def` + sync-call version is kept as an experiment.
- **Stack:** FastAPI, uvicorn, Pydantic, httpx, `openai` Python client (for compatibility tests).
- **Experiments:** cold-start breakdown; second-user latency under the broken vs fixed design; streaming vs non-streaming perceived latency.
- **Acceptance criteria:**
  - *Must:* the official `openai` Python client works against your server, streaming and non-streaming (integration test).
  - *Must:* with two concurrent clients, client 2's TTFT < client 1's E2E (proves no event-loop blocking). The test fails on the broken version.
  - *Must:* client disconnect stops generation within 1 decode step (test asserts the token count).
  - *Must:* cold-start breakdown (import / weight load / warm-up) in notes.
  - *Target:* server overhead (client TTFT − engine TTFT) P50 < 5 ms on localhost.
- **Review focus:** what exactly blocks in the broken version; threads vs processes given the GIL (does PyTorch release it?).
- **Reading:** §7.5 (7.5.1–7.5.3), §7.2.2, §1.4.2.

### Week 5: Load testing, calibration, queueing and goodput 🔧
- **Concepts:** open vs closed loop; coordinated omission; offered load vs throughput; Little's Law; the latency "hockey stick"; goodput under SLO; bounded queues, backpressure, 429s; chunks vs tokens in SSE.
- **Why:** this is where you learn to benchmark honestly, and to distrust a load tester until it's calibrated.
- **Build:** `inferbench` v0.2 (open-loop scheduler with seeded Poisson arrivals, latency measured from scheduled send time, token-accurate ITL, versioned workload profiles from realistic length distributions, bootstrap CIs, JSON + Markdown reports); `inferbench/mock_server.py` emitting tokens on a known schedule; bounded queue + 429 in the server.
- **Stack:** asyncio, httpx, numpy, pandas, matplotlib.
- **Experiments:** calibration sweep; throughput/P99/goodput vs offered load (find the knee); closed vs open loop on the same server; queue limit vs tail latency vs rejection rate.
- **Acceptance criteria:**
  - *Must:* against the mock server, recovered TTFT and ITL within ±1 ms (or ±2%) at P50 and P99. The max rate at which this holds is reported, and the tool warns above it.
  - *Must:* coordinated-omission test: an injected 2 s server stall appears in open-loop P99 (and you show it's hidden in closed loop).
  - *Must:* a fixed seed + workload file reproduces the identical request schedule.
  - *Must:* goodput reported for a stated SLO in every load-test report.
  - *Target:* Little's Law check: measured mean in-system requests within 10% of λ × W.
- **Review focus:** why closed-loop benchmarks lie; what goodput tells you that throughput doesn't; your client's own limits.
- **Reading:** §4.5, §1.4.1, §7.2.1, §7.2.3.

---

## Phase 2: Runtime optimization

### Week 6: Batched sampling and static batching 🚀
- **Concepts:** amortizing weight reads; padding and masks vs packed (ragged) sequences; per-request sampling params in a batch; stop sequences; batch invariance and floating-point non-associativity; head-of-line blocking.
- **Build:** vectorized `BatchSampler` (per-row temperature/top-k/top-p/seed, stop sequences); static batching worker (collect up to `max_batch` or `max_wait_ms`), padded baseline + packed version on your own model.
- **Experiments:** throughput vs batch size 1–32; latency cost of `max_wait_ms`; padding waste vs length variance; step-time breakdown (model vs Python overhead).
- **Acceptance criteria:**
  - *Must:* batched vs unbatched logits max abs diff < 1e-3 (fp32) and top-1 agreement ≥ 99% over 5,000 positions. Notes explain why exact equality is the wrong test.
  - *Must:* batched-sampler test: a mixed batch of greedy and sampled rows, each row matches its single-request behaviour given the same seed.
  - *Must:* padding waste (% of computed tokens that are padding) measured for 2 workload profiles.
  - *Target:* ≥ 2× tokens/s at batch 8 vs batch 1 on CPU, or a profile explaining the shortfall.
- **Review focus:** what is actually being amortized on *this* CPU (weights vs Python overhead); why short requests suffer.
- **Reading:** Ch. 0 (batching), §2.4, §7.2.1.

### Weeks 7–8: Continuous batching, paged KV and chunked prefill 🚀 (two weeks, two gates)
- **Concepts:** iteration-level scheduling; sequence states (waiting → running → preempted → finished); admission by KV capacity; paged blocks and block tables (OS virtual-memory analogy); fragmentation; preemption (recompute vs swap); chunked prefill and prefill/decode interference; fairness and starvation.
- **Build, Week 7 (gate 7):** `scheduler.py` engine step loop (admit → prefill → batched decode → emit → retire), contiguous per-sequence KV slots, asyncio bridge to the server, cancellation through the scheduler. Unit-tested with a deterministic fake model.
- **Build, Week 8 (gate 8):** `kv/block_manager.py` (fixed budget, block tables, allocate-on-demand, refcounts); paged attention by gathering blocks → SDPA; preemption by recompute; chunked prefill with a per-step token budget.
- **Experiments:** static vs continuous on a heavy-tailed open-loop workload (goodput, P99 E2E, TTFT); max concurrent sequences under fixed memory (max-length reservation vs paged); block-size sweep; ITL spikes when a long prompt arrives, with and without chunked prefill.
- **Acceptance criteria, Week 7:**
  - *Must:* scheduler state-machine tests with a fake model, ≥ 95% branch coverage of `scheduler.py`.
  - *Must:* end-to-end output of the continuous engine matches single-request output within the Week 6 tolerance.
  - *Must:* starvation test: under sustained load, max queue wait is bounded (bound stated and asserted).
  - *Target:* goodput improvement vs static batching with a non-overlapping 95% CI.
- **Acceptance criteria, Week 8:**
  - *Must:* block-manager property test: 10,000 random allocate/append/free/fork operations with invariants (no leak, no double free, refcounts ≥ 0, free + used == total).
  - *Must:* paged attention output vs contiguous attention, max abs diff < 1e-5.
  - *Must:* recompute-preemption test: preempted sequences produce the same greedy output as non-preempted ones.
  - *Target:* ≥ 1.5× max concurrent sequences vs max-length reservation in the same KV budget.
  - *Target:* chunked prefill reduces P99 ITL during long-prompt arrivals by ≥ 30%, with the TTFT cost reported.
- **Review focus:** why paging helps capacity and not speed; the cost of your gather; chunk-size trade-offs; compare your design with nano-vllm *after* gate 8.
- **Reading:** Ch. 0, §4.3–4.3.2, §5.3–5.3.2, §3.1.2, §5.5.1 (interference motivation). External: Kwon et al., 2023 (vLLM/PagedAttention).

### Week 9: Prefix caching (and cancellation under load) 🚀
- **Concepts:** exact-match response cache (and why it rarely hits); hash-chained block prefix cache; refcounts + LRU eviction of unreferenced blocks; radix trees (SGLang) as an alternative; cancellation as a capacity feature.
- **Build:** server-level response cache (greedy-only, in-memory LRU) as a baseline; prefix cache in the block manager; hit-rate and saved-prefill-token metrics; an abandoned-request workload profile.
- **Experiments:** TTFT with/without prefix caching on a 500-token shared system prompt; hit rate vs cache budget; multi-turn chat simulation; 30% abandoned requests, with and without cancellation.
- **Acceptance criteria:**
  - *Must:* invariant test: a block referenced by a running sequence is never evicted (property test).
  - *Must:* outputs with the prefix cache on == outputs with it off (greedy, within tolerance).
  - *Must:* written prediction of the TTFT reduction *before* measuring, then measured vs predicted.
  - *Target:* ≥ 50% P50 TTFT reduction on the shared-prefix workload; no regression beyond the CI on a no-sharing workload.
  - *Target:* with cancellation, wasted decode tokens per abandoned request ≤ 1 step.
- **Review focus:** hash chains vs radix trees; eviction policy under memory pressure; what multi-replica routing does to hit rate (preview of Week 14).
- **Reading:** §5.3.1–5.3.4.

### Week 10: Quantization (weights and KV cache) 🚀
- **Concepts:** fp32/fp16/bf16/int8/int4/fp8 formats; scale and zero-point; per-tensor/per-channel/group-wise; weight-only vs weight+activation; why speed needs kernels; KV quantization for capacity; quality measurement (perplexity, KL divergence and top-1 agreement vs reference, task eval).
- **Build:** a reference int8 per-channel weight quantizer (understanding); a fast int8 path through torchao/PyTorch CPU kernels; int8 KV cache in your block manager; GGUF Q8_0/Q4_K_M in llama.cpp benchmarked with *your* inferbench; a quality-eval harness (WikiText-2 perplexity, KL vs fp32, a small lm-evaluation-harness task).
- **Experiments:** memory, tok/s and quality for each variant; measured decode speed vs the Week 2 bandwidth ceiling; KV-int8 capacity gain vs quality.
- **Acceptance criteria:**
  - *Must:* quantize/dequantize unit tests (round-trip error bounds per scheme).
  - *Must:* every speed number in the report sits next to a quality number from the same model variant.
  - *Must:* int8 KV doubles max concurrent sequences in the same budget (measured), with the quality delta reported.
  - *Must:* explain with profiler evidence why your reference int8 is slower than fp32 and llama.cpp Q4 is faster.
- **Review focus:** where quantization error comes from; why weight-only helps decode but not prefill; when you'd refuse to ship a quantized model.
- **Reading:** §5.1 (5.1.1–5.1.3), §4.2.2, §4.2.3, §3.5.1.

### Buffer A + Phase 1–2 design review
Catch up, clean up, re-run benchmarks interleaved. Then a **design review** (see G): you present `tinyinfer`'s architecture
for 15 minutes and defend it against 45 minutes of questions, as in a real internal design review.

---

## Phase 3: Hardware and production engines (Kaggle/Colab T4)

### Week 11: GPU port and re-validation 🧱🚀
- **Concepts:** SMs, tensor cores, HBM/GDDR, caches; asynchronous CUDA execution and correct timing; VRAM budget = weights + KV + activations + overhead; OOM; kernel launch overhead; profiling.
- **Build:** device support in `tinyinfer` (fp16 on T4); CUDA-event timing in benchmarks; VRAM capacity predictor; notebook runner that clones the repo and runs scripted experiments.
- **Experiments:** CPU vs T4 for prefill and decode separately; measured vs nominal T4 bandwidth; batch scaling (where does decode stop being memory-bound?); **re-run the Weeks 6, 8 and 9 headline experiments**.
- **Acceptance criteria:**
  - *Must:* full test suite passes on GPU (fp16 tolerances stated and justified).
  - *Must:* a table of every Phase 2 conclusion marked **holds / changes / reverses** on GPU, with an explanation for each.
  - *Must:* profiler trace of one decode step with the top-5 kernels named and explained.
  - *Target:* VRAM predictor within 10% of the empirically found max batch × context before OOM.
- **Review focus:** why naive GPU timing lies; which CPU conclusions didn't transfer and why.
- **Reading:** Ch. 3 (§3.1–3.3), §4.1, §4.5.3.

### Week 12: Engine shoot-out and optimization sprint 🔧🚀
- **Concepts:** what production engines add (paged attention kernels, CUDA graphs, fused kernels, optimized samplers, process separation); fair benchmarking; launch overhead and CUDA graphs.
- **Build:** a shoot-out of `tinyinfer` vs vLLM vs llama.cpp on one T4 with one workload; inferbench cross-validation against `vllm bench serve` (or guidellm); an optimization sprint with CUDA graphs and/or `torch.compile` for tinyinfer's decode step.
- **Acceptance criteria:**
  - *Must:* fairness checklist committed (same weights/precision, fixed output length, same workload file, versions + full configs).
  - *Must:* inferbench vs the reference tool agree within 5% on throughput and P50 TTFT against the same vLLM server.
  - *Must:* gap-analysis table: each component of tinyinfer vs vLLM, with its measured or estimated contribution to the gap.
  - *Target:* ≥ 1.3× decode speedup at batch 1 from the optimization sprint, with a before/after profile.
- **Review focus:** defending your comparison's fairness; what CUDA graphs remove; which vLLM knobs map to which of your components.
- **Reading:** §4.2–4.4, §4.5.1–4.5.2, §4.1.3.

### Week 13: Speculative decoding 🚀
- **Concepts:** spare compute in memory-bound decode; draft–target; acceptance rate; rejection sampling preserves the target distribution; n-gram/prompt-lookup speculation; when speculation hurts (high batch, low acceptance, poor cost ratio).
- **Build:** draft–target speculation (greedy, then rejection sampling) and n-gram speculation in `tinyinfer`; an expected-speedup model from acceptance rate and cost ratio.
- **Acceptance criteria:**
  - *Must:* greedy speculative output == non-speculative greedy output, 100%.
  - *Must:* distribution test: speculative vs plain sampling token histograms on fixed prompts are statistically indistinguishable (stated test, p > 0.01).
  - *Must:* measured speedup vs predicted speedup within 20%, or an explanation.
  - *Must:* demonstrate one regime where speculation is slower, and explain it.
- **Review focus:** derive the acceptance-rule math; why speculation and large batches conflict.
- **Reading:** §5.2 (all). Design note (no implementation): §5.4 parallelism and §5.5 disaggregation applied to your system.

### Buffer B + Phase 3 design review

---

## Phase 4: Production systems

### Week 14: Containers, gateway and routing 🔧🚀
- **Concepts:** images, weight-loading strategies vs cold start, dependency pinning, graceful drain; replicas; round-robin vs least-outstanding vs cache-aware + load-aware routing; streaming retry policy; admission control and token-based rate limits; priority classes.
- **Build:** multi-stage Dockerfile with graceful SIGTERM drain; compose with 3 replicas; `gateway/` (async proxy, pluggable routing, admission, per-tenant token rate limits, streaming pass-through, retry-before-first-byte only).
- **Acceptance criteria:**
  - *Must:* fresh clone → `docker compose up` → health-checked stack, documented in ≤ 3 commands.
  - *Must:* graceful drain: 0 dropped streams across 20 rolling restarts under load.
  - *Must:* gateway overhead measured: P50 added latency < 2 ms at target load (or a documented reason).
  - *Must:* retry-policy tests (retry before first byte; never after).
  - *Target:* cache+load-aware routing beats round-robin on prefix hit rate and goodput (CIs non-overlapping) without the hot-spot failure shown by pure affinity.
- **Review focus:** why pure cache affinity fails; why requests are the wrong unit for rate limiting.
- **Reading:** §7.1, §7.2 (7.2.1–7.2.5), §5.3.3.

### Week 15: Observability, autoscaling and failure engineering 🔧
- **Concepts:** RED + inference metrics (TTFT/ITL histograms, queue depth, running/waiting seqs, KV utilization, prefix hit rate); SLOs, error budgets, alerting; autoscaling on queue depth/concurrency; cold-start lag; chaos testing; cost per 1M tokens.
- **Build:** Prometheus metrics in engine + gateway; Grafana dashboards provisioned from the repo; alert rules; autoscaling simulator *validated* against a real compose scale-up; chaos scripts (kill replica mid-stream, slow replica, KV exhaustion, stalled client); `tools/cost_model.py`. Stretch: kind + KEDA autoscaling.
- **Acceptance criteria:**
  - *Must:* blind fault drill: I inject 3 faults you don't know about. You identify each from dashboards alone within 10 minutes.
  - *Must:* each chaos test has its expected behaviour written *before* it runs, then the actual result.
  - *Must:* simulator-predicted time-to-recover within 20% of the measured real scale-up.
  - *Must:* cost per 1M tokens at SLO for CPU-tinyinfer and T4-vLLM, computed from your measurements.
- **Review focus:** which metric you'd page on and why; why CPU% is a bad autoscaling signal for inference.
- **Reading:** §7.3, §7.4 (7.4.1–7.4.3).

### Week 16: Capstone (capacity plan and performance report) 🔧🚀
- **Build:** a realistic scenario (e.g. "support assistant: 30 req/s peak, 2k-token shared system prompt, P99 TTFT < 1 s"). Characterize the workload, choose settings from evidence, deploy, load test, do a zero-downtime rollout under load, and estimate cost.
- **Acceptance criteria:**
  - *Must:* every claim in `CAPSTONE.md` links to a committed results file.
  - *Must:* reproducibility: a fresh clone reproduces the headline numbers within their CIs (I'll review the reproduction).
  - *Must:* a "limitations and what I'd do with real GPUs" section.
  - *Must:* final review passed (G: capstone panel).
- **Reading:** §1.1–1.2, §7.4.1–7.4.2, Appendix B.

---

## After Week 16 (optional tracks)
- **Modalities** (Ch. 6): embedding-model serving (no decode phase, so a different batching regime) and Whisper ASR (chunking).
- **Kernels:** a fused kernel in Triton vs PyTorch eager (§4.1.3).
- **Parallelism and disaggregation** (§5.4–5.5): rent 2 GPUs for a few hours once experiments are scripted.
