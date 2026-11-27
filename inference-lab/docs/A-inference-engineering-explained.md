# A. Inference Engineering Explained

> A first-principles introduction for a web/backend developer who knows Python and some classic ML.
> Book references are to *Inference Engineering* by Philip Kiely (Baseten Books, 2026), by chapter/section number.

---

## 1. What inference engineering is

A generative model's life has two phases (book, **Ch. 0**):

- **Training**: learning the weights from data. You do it once (or occasionally), and it's expensive.
- **Inference**: *using* those weights to answer requests in production, every second, forever.

**Inference engineering** is the discipline of making that second phase **fast, cheap, reliable and scalable**.
The book splits it into three layers, which is the most useful mental model to start with:

| Layer | Question it answers | Examples |
|---|---|---|
| **Runtime** | How fast can *one* model run on *one* machine/GPU? | KV cache, batching, quantization, attention kernels, speculative decoding |
| **Infrastructure** | How do we serve *many* users across *many* machines? | autoscaling, load balancing, queueing, cold starts, multi-region |
| **Tooling** | How do engineers work with all this productively? | deployment workflows, benchmarking, observability, config |

**Analogy: a restaurant kitchen.** The *model weights* are the recipe book. Training is writing the recipes.
Inference engineering is running the kitchen during dinner rush: how fast one chef cooks a dish (runtime),
how many chefs and stations you need and how orders are routed to them (infrastructure), and the tickets,
timers and dashboards that keep it all running (tooling). A great recipe doesn't help if the kitchen can't serve 500 covers.

### Why classic ML inference was "easy" and generative inference isn't

Your Random Forest or GRU models: one input → one forward pass → one output. Small, CPU-friendly, milliseconds.

An LLM is different in three ways that create the whole field:

1. **It's huge.** A 7B-parameter model in 16-bit precision is ~14 GB of weights, which have to sit in fast memory.
2. **It's autoregressive.** It produces output *one token at a time*, and each token requires another pass through the model.
   A 500-token answer is 500 sequential forward passes.
3. **It's stateful within a request.** Each new token depends on all previous tokens, so the server holds per-request
   memory (the **KV cache**) that grows as the answer grows.

Those three facts are the source of almost every problem in this curriculum.

---

## 2. What happens when a model receives a request

Here is the life of a single chat request, end to end. Every box is something you will build or measure.

```
 Client (browser/app)
   │  HTTP POST /v1/completions  {"prompt": "...", "max_tokens": 200, "stream": true}
   ▼
 ┌──────────────────────── INFRASTRUCTURE LAYER ────────────────────────┐
 │ Load balancer / gateway  → auth, rate limits, pick a replica          │
 │ Request queue            → wait if all replicas are busy (queue time) │
 └───────────────────────────────────┬──────────────────────────────────┘
                                     ▼
 ┌────────────────────────── RUNTIME LAYER (one replica) ───────────────┐
 │ 1. Tokenize      "Hello world" → [15496, 995]          (CPU, fast)    │
 │ 2. Scheduler     decides which requests run together in the next step │
 │ 3. PREFILL       run ALL prompt tokens through the model in parallel  │
 │                  → builds the KV cache, produces token #1             │  ← TTFT ends here
 │ 4. DECODE loop   one forward pass per new token, reusing the KV cache │
 │                  sample → append → repeat until EOS or max_tokens     │  ← inter-token latency
 │ 5. Detokenize    token ids → text, streamed back chunk by chunk       │
 └───────────────────────────────────┬──────────────────────────────────┘
                                     ▼
 Client renders tokens as they arrive (Server-Sent Events / streaming)
```

### Step by step, in plain terms

1. **Tokenization.** Models don't read characters. They read *tokens* (sub-word pieces). `"inference"` might be one token,
   `"Kiely"` might be two. The tokenizer turns text into a list of integers.
2. **Forward pass.** The token ids go through an embedding table (id → vector), then through N **transformer blocks**
   (attention + MLP layers, which are mostly big matrix multiplications), and out comes a vector of **logits**: one score
   for every token in the vocabulary (~50k–150k of them).
3. **Sampling.** Turn logits into probabilities (softmax), then pick one: the most likely (*greedy*), or randomly with
   *temperature* / *top-k* / *top-p* controls.
4. **Repeat.** Append the new token and run again. That's the **autoregressive loop**.

The book calls the two phases **prefill** and **decode** (**§2.2, §2.4.2**):

| | Prefill | Decode |
|---|---|---|
| What | Process the whole prompt at once | Generate one token at a time |
| Parallelism | High: all prompt tokens at once (matrix × matrix) | Low: one token per request (matrix × vector) |
| Bottleneck | **Compute-bound** | **Memory-bandwidth-bound** |
| User-visible metric | **TTFT** (time to first token) | **ITL** / tokens per second |

You don't need to fully understand "compute-bound vs memory-bound" yet. Section 4 explains it, and Week 2 makes you *measure* it.

### Demo 1: look inside one forward pass (Week 1 will build on this)

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained("gpt2")              # 124M params, runs fine on a laptop CPU
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

ids = tok("The capital of France is", return_tensors="pt").input_ids
print(ids)                       # tensor([[ 464, 3139,  286, 4881,  318]]): 5 tokens

with torch.no_grad():            # inference only: don't track gradients (saves memory + time)
    logits = model(ids).logits   # shape [batch=1, seq_len=5, vocab=50257]

probs = torch.softmax(logits[0, -1], dim=-1)   # only the LAST position predicts the next token
top = torch.topk(probs, 5)
for p, i in zip(top.values, top.indices):
    print(f"{tok.decode(i)!r:>12}  {p:.3f}")
```

What to notice:
- `logits` has a score for **every position**, but only the last one matters for "what comes next".
  (The others are wasted work at generation time, a first hint at why caching matters.)
- `torch.no_grad()` is your first inference optimization: training needs gradients, inference doesn't.
- Nothing here generates text yet. Generation is *your loop around this call*, and Week 1 is about writing that loop yourself.

---

## 3. How inference engineering differs from neighbouring roles

| | **ML research** | **ML engineering** | **Backend engineering** | **Inference engineering** |
|---|---|---|---|---|
| Core question | Can we make a *better* model? | Can we train, evaluate and ship the right model for this product? | Can we build reliable services and APIs? | Can we run *this* model faster, cheaper and more reliably at scale? |
| Works on | Architectures, training methods, papers | Data pipelines, training, fine-tuning, evaluation | APIs, databases, queues, deployments | Runtimes, GPUs, memory, batching, schedulers, serving infra |
| Success metric | Benchmark quality | Model quality on the product task | Uptime, latency, correctness | Latency percentiles, throughput, $/million tokens, GPU utilization, at fixed quality |
| Treats the model as | The thing being invented | The thing being trained | A black-box dependency | A **workload** with known compute and memory behaviour |

**Your advantage:** inference engineering is roughly *backend engineering + systems performance + enough model internals to
know where the time goes*. You already have the first part: HTTP, async, queues, databases, deployment. A large part of
this field is backend problems (queueing, load balancing, caching, backpressure, cold starts) where the "server" happens
to be a GPU running a giant matrix-multiplication pipeline.

What's new to you: model internals (just enough), hardware (memory bandwidth, GPU memory), and performance methodology.

---

## 4. The core concepts: problem first, then solution

Everything below connects to one root fact, so let's start there.

### 4.1 The root fact: moving data is slower than doing math

A processor (CPU or GPU) has two resources (book **§2.4**):
- **Compute**: how many arithmetic operations per second (FLOPS).
- **Memory bandwidth**: how many bytes per second it can move from memory to the compute units.

To generate **one** token, the model must read **all of its weights** from memory. For a 1B-parameter model in 16-bit,
that's 2 GB read *per token*. But for a single request it only does about 2 FLOPs per weight. So the processor spends most
of its time **waiting for data**, not computing. That's what **memory-bound** means.

**Analogy:** a chef who can chop incredibly fast, but every ingredient arrives on a slow conveyor belt. Buying a faster knife
(more compute) doesn't help. You need a faster belt (bandwidth), fewer ingredients (smaller weights → *quantization*),
or to cook many dishes from each delivery (*batching*).

**Back-of-envelope ceiling** (you'll validate this in Week 2):

```
max single-request decode speed ≈ memory bandwidth ÷ bytes of weights
```

```python
# Demo 2: decode-speed ceilings. Pure arithmetic, no model needed.
def max_tokens_per_sec(params_billion, bytes_per_param, bandwidth_gb_s):
    weight_gb = params_billion * bytes_per_param
    return bandwidth_gb_s / weight_gb

for name, bw in [("Laptop DDR4 (~30 GB/s)", 30), ("Free T4 GPU (~320 GB/s)", 320), ("H100 (~3350 GB/s)", 3350)]:
    print(f"{name:26s}  7B fp16: {max_tokens_per_sec(7, 2, bw):6.1f} tok/s   "
          f"7B int4: {max_tokens_per_sec(7, 0.5, bw):6.1f} tok/s")
```

This one formula explains why quantization and batching dominate the field.
(The H100 bandwidth figure, 3.35 TB/s, is the one the book uses in §2.4.1. Laptop and T4 figures are rough nominal values.)

### 4.2 GPU computing

- **Problem:** neural networks are mostly enormous matrix multiplications, and CPUs have a handful of cores and modest bandwidth.
- **Mechanism:** GPUs have thousands of simple cores and very high-bandwidth memory (HBM) placed right next to them.
  They're built for "the same math on lots of data at once."
- **Trade-off:** expensive and scarce, and the model *plus* its working memory must fit in GPU memory (VRAM).
  VRAM capacity is often the binding constraint, not speed.
- **Book:** **Ch. 3 (Hardware)**, **§4.1 (CUDA)**.
- **For you:** we start on CPU (your laptop) because every principle carries over. We move to free cloud GPUs in Week 11
  once you know what to measure.

### 4.3 Memory management and the KV cache

- **Problem:** in the naive loop, generating token #500 re-processes all 499 previous tokens. Total work grows
  quadratically with output length.
- **Mechanism:** attention computes a *Key* and *Value* vector for every token at every layer. Those never change for past
  tokens, so you **cache** them (the **KV cache**). Each decode step then processes only the one new token.
- **Trade-off:** the KV cache costs memory, *per request*, growing with every token:
  ```
  KV bytes per token = 2 (K and V) × layers × kv_heads × head_dim × bytes_per_value
  GPT-2 small, fp32:  2 × 12 × 12 × 64 × 4 = 73,728 bytes ≈ 72 KB per token
  → one 1,000-token conversation ≈ 72 MB, and 100 concurrent conversations ≈ 7 GB
  ```
  So the KV cache, not the weights, often decides **how many users fit on one GPU**. Managing that memory without
  fragmentation is what *PagedAttention* (vLLM) solved, and you'll build a simplified version.
- **Book:** **§2.2.3 (Attention)**, **§2.5**, **§5.3**, **§4.3.1 (vLLM)**.

### 4.4 Batching

- **Problem:** decode is memory-bound. You load 2 GB of weights to do a tiny bit of math for *one* user, and the compute sits idle.
- **Mechanism:** process many requests in the same forward pass. The weights are read **once** and used for every request
  in the batch. Book §2.4: batching "makes LLM decode less memory bound because processing a batch of requests uses more
  compute for the same amount of memory traffic."
- **Analogy:** a bus vs. taxis. The road (bandwidth) is the same, but one trip moves 40 people.
- **Trade-offs:**
  - *Static batching* waits to collect a batch, and short requests get stuck waiting for long ones (head-of-line blocking).
  - *Continuous batching* (book Ch. 0: "weaving them together on a token-by-token basis") lets requests join and leave
    the batch at every step. It's much better, but needs a scheduler and careful memory management.
  - Bigger batches mean higher **throughput** but slower per-user speed. That's the central latency–throughput trade-off.
- **Book:** **Ch. 0**, **§2.4**, **§7.2.1 (Concurrency and Batch Sizing)**.

**Demo 3, which you can run on your laptop today with only NumPy.** A matrix × vector is the "one request decode step";
a matrix × matrix is the "batch of requests" step:

```python
import time
import numpy as np

W = np.random.rand(4096, 4096).astype(np.float32)  # 64 MB of "model weights"

def step_time(batch: int, iters: int = 30) -> float:
    x = np.random.rand(4096, batch).astype(np.float32)  # one column per request
    W @ x                                               # warm-up (never time the first run)
    t0 = time.perf_counter()
    for _ in range(iters):
        W @ x
    return (time.perf_counter() - t0) / iters

for b in [1, 4, 16, 64, 256]:
    s = step_time(b)
    print(f"batch={b:4d}  {s*1e3:7.2f} ms/step   {s*1e3/b:7.3f} ms per request")
```

Expect the time per step to grow much slower than the batch size, so the time *per request* collapses.
That gap is free throughput. (Not yet run on your laptop. It's the first thing you'll run once the Week 1 environment is set up. Record your numbers in `notes/week01.md`.)

### 4.5 Caching

Two very different things share the name. Keep them separate in your head:

| | Response caching | Prefix (KV) caching |
|---|---|---|
| Problem | Identical requests recomputed | Many requests share a long common beginning (system prompt, RAG docs, chat history) |
| Mechanism | Hash request → store response (Redis-style) | Reuse the *KV cache* of the shared prefix and skip its prefill |
| Hit rate | Low for chat (prompts rarely identical; sampling is random) | High for agents/chat (same system prompt every request) |
| Improves | Everything, on a hit | **TTFT** and compute |
| Layer | Gateway (backend-style) | Runtime (engine internals) |
| Book | – | **§5.3.1–5.3.3** (incl. cache-aware routing) |

### 4.6 Quantization

- **Problem:** weights are big. Bigger weights mean more bytes per token (slower decode) and more VRAM (fewer users, or the model doesn't fit at all).
- **Mechanism:** store numbers in fewer bits: 32-bit float → 16-bit → 8-bit integer → 4-bit. Scale factors map the small
  integers back to approximate real values.
- **Trade-off:** fewer bits means smaller and faster, but possibly lower quality. You must **measure** quality loss
  (book **§5.1.3**), not assume it. Speed-ups also need hardware/kernels that actually compute in the low precision;
  otherwise you only save memory.
- **Book:** **§5.1 (Quantization)**, **§4.2.2 (Model File Formats)**.

### 4.7 Latency, throughput, and the metrics that describe them

Book **§1.4**:
- **TTFT**: time until the user sees the first token (prefill + queueing + network).
- **ITL (inter-token latency)**: time between tokens. 10 ms ITL = 100 tok/s per user.
- **E2E latency**: total time for the whole response (what matters for agents and tool calls, which don't stream).
- **Perceived TPS** (per user, a latency metric) vs **Total TPS** (whole service, a throughput metric).
- **Requests/sec**: throughput at the request level.
- **Percentiles (P50/P90/P99)**: LLM latency is right-skewed, so averages lie. "1 in 100 requests takes 8 s" ruins trust even if the mean is 1 s (**§1.4.1**).
- **End-to-end vs inference-only**: measured at the client (includes network and queue) vs on the server (**§1.4.2**).

**The trade-off in one sentence:** throughput is how many customers you serve per hour, latency is how long each one waits,
and pushing utilization toward 100% makes queues (and P99) explode. You'll see this curve yourself in Week 5.

### 4.8 Model serving and scalability

- **Model serving**: wrapping the runtime in a network service (API, streaming, health checks, model loading lifecycle).
  Your FastAPI experience maps directly, with one twist: the model call is a long, CPU/GPU-heavy, *blocking* operation,
  and it will block an `async` event loop if you're not careful (Week 4).
- **Scalability**: one replica eventually isn't enough. Then you need replicas, a router, queueing, admission control,
  autoscaling, and you face **cold starts** (loading GBs of weights takes seconds to minutes). Book **§7.2**.

### 4.9 How it all connects

```
                ┌────────── the root constraint ──────────┐
                │  decode is MEMORY-BANDWIDTH bound and    │
                │  memory CAPACITY is limited              │
                └────────────────────┬─────────────────────┘
        ┌──────────────┬─────────────┼───────────────┬────────────────┐
        ▼              ▼             ▼               ▼                ▼
   Quantization    Batching     KV cache        Prefix caching   Speculative decoding
   fewer bytes     reuse each   avoid recompute  skip repeated    more tokens per
   per weight      weight read  of past tokens   prefills         weight read
        │              │             │               │                │
        │              └─────┬───────┘               │                │
        │                    ▼                       │                │
        │        KV memory management (paging) ◄─────┘                │
        │        decides how big batches can get                      │
        └──────────────┬──────────────────────────────────────────────┘
                       ▼
              Scheduler: which requests run each step?  ◄── queue / admission control
                       ▼
              Serving API (streaming)  →  replicas  →  router/load balancer  →  autoscaling
                       ▼
              Measured by: TTFT, ITL, E2E, P50/P99, tokens/s, req/s, memory, GPU utilization, $/1M tokens
```

---

## 5. Why it matters more every year

- **Inference is a recurring cost; training is closer to a one-off.** Every user, every request, every day costs GPU-seconds.
  Book Preface: inference is "the most valuable category in the AI industry."
- **Open models made it everyone's problem.** The book's Preface notes 2M+ open models on Hugging Face. Companies now run
  their own models instead of only calling APIs, so somebody has to serve them well.
- **Token volume is exploding.** Reasoning models and agents generate many more tokens per task, and agents make chains
  of calls where latency compounds.
- **Latency is product quality.** A voice assistant with 2 s TTFT feels broken; a coding agent with slow tool calls feels useless.
- **GPUs are scarce and expensive.** A 2× efficiency gain can halve a GPU bill measured in millions.

## 6. What inference engineers actually do

Typical work at companies serving models:

- Pick and configure the serving engine (vLLM, SGLang, TensorRT-LLM, llama.cpp) for a model and workload.
- Benchmark: build load tests that mimic real traffic, then find and explain the bottleneck.
- Tune: batch sizes, max concurrency, quantization, KV cache budgets, speculative decoding, parallelism.
- Capacity planning and cost modelling: "how many GPUs for 50 req/s at P99 TTFT < 500 ms?" (book **§7.4.2**).
- Build the serving platform: containers, autoscaling, routing, queueing, cold-start reduction (**Ch. 7**).
- Observability: dashboards for TTFT/ITL percentiles, queue depth, KV cache utilization, GPU utilization (**§7.4.3**).
- Reliability: zero-downtime deploys, failover, multi-region capacity (**§7.3, §7.4.1**).
- At the deep end: write or select GPU kernels (**§4.1**), implement new research techniques.

## 7. Skills map

| Foundational (Weeks 1–5) | Practical engineering (Weeks 4–16) | Advanced optimization (Weeks 6–13+) |
|---|---|---|
| Tokens, logits, sampling, autoregressive loop | FastAPI streaming servers, async vs threads vs processes | Continuous batching schedulers |
| Prefill vs decode, KV cache | Load testing (open vs closed loop), percentiles | Paged KV cache memory management |
| Memory vs compute bottlenecks, roofline intuition | Profiling (py-spy, torch.profiler) | Prefix caching, cache-aware routing |
| Weight & KV memory arithmetic | Docker, docker compose, reproducible environments | Quantization (int8/int4, GGUF), quality evaluation |
| Latency/throughput metrics, Little's Law | Prometheus/Grafana observability | Speculative decoding |
| PyTorch tensors at an inference level | Benchmark design & reporting | GPU memory and kernel-level intuition, parallelism, disaggregation (conceptual) |

**Tools, introduced only when the problem demands them:** PyTorch + Hugging Face Transformers (Week 1), FastAPI/uvicorn (4),
httpx/asyncio load generator (5), llama.cpp + GGUF and torchao (10), free cloud GPU + torch.profiler (11),
vLLM (12), Docker (14), Prometheus/Grafana (15).
