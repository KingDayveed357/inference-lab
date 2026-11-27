# C. The Project Portfolio (v2, after the engineering review)

Four projects in **one repository** (`inference-lab`), because they depend on each other.
v2 changes come from [F. Portfolio Review](F-portfolio-review.md); the reasons are given there.

```
                 ┌──────────────────────────────────────────────────────┐
                 │ 4. inference-platform  (W4, W14–W16)                  │
                 │   Docker · gateway (cache+load-aware routing,         │
                 │   admission, token rate limits) · observability ·     │
                 │   chaos tests · validated autoscaling sim · capstone  │
                 └───────────────┬──────────────────────────────────────┘
                                 │ routes to N replicas of
                 ┌───────────────▼──────────────────────────────────────┐
                 │ 1. tinyinfer  (W1–W13)                                │
                 │   own Llama-arch model → KV cache → server with       │
                 │   cancellation → batched sampler → continuous         │
                 │   batching → paged KV + chunked prefill → prefix      │
                 │   cache → int8 weights/KV → GPU + CUDA graphs →       │
                 │   speculative decoding                                │
                 └───────────────▲──────────────────────────────────────┘
                                 │ measured by
                 ┌───────────────┴──────────────────────────────────────┐
                 │ 2. inferbench  (W1, W5, cross-validated in W12)       │
                 │   calibrated open-loop load generator · goodput ·     │
                 │   token-accurate TTFT/ITL · bootstrap CIs             │
                 └───────────────┬──────────────────────────────────────┘
                                 │ produces evidence for
                 ┌───────────────▼──────────────────────────────────────┐
                 │ 3. studies/  (W10–W13)                                │
                 │   quantization (speed × quality) · CPU→GPU            │
                 │   re-validation · fair engine shoot-out + gap         │
                 │   analysis · speculative decoding predicted vs real   │
                 └──────────────────────────────────────────────────────┘
```

## 1. `tinyinfer`: an educational LLM inference engine with real internals
- **What it is:** a readable engine (~3k lines) with **its own Llama-architecture forward pass**, checked against
  Hugging Face as a test oracle. Around it: a batched sampler, continuous-batching scheduler, paged KV with chunked
  prefill and preemption, a prefix cache, int8 weight and KV quantization, a CUDA-graph decode path, speculative decoding,
  and an OpenAI-compatible streaming server with cancellation.
- **What it demonstrates:** you understand vLLM-class engines from the inside, with correctness proven by tests.
- **Stated scope (put this in the README):** educational, single device, PyTorch eager plus SDPA. Paged attention gathers
  blocks rather than using custom kernels. It isn't novel; nano-vllm and others exist. Its value is the measured,
  tested, documented path from first principles.

## 2. `inferbench`: a calibrated load-testing toolkit
- **What it is:** an open-loop, coordinated-omission-safe load generator for any OpenAI-compatible endpoint, with
  versioned realistic workloads, token-accurate streaming metrics, goodput under SLO, bootstrap confidence intervals,
  and a mock server for calibration.
- **What it demonstrates:** measurement discipline. It's **calibrated** against a mock server with known timing and
  **cross-validated** against an established tool (`vllm bench serve` or guidellm) within 5%.

## 3. `studies/`: evidence-driven engineering reports
- **What it is:** four reports, each structured as *prediction → controlled experiment → measured vs predicted → explanation*:
  quantization speed × quality; Phase 2 conclusions re-validated on GPU; a fair engine shoot-out with component-level gap
  analysis; speculative decoding under different cost ratios and batch sizes.
- **What it demonstrates:** the day-to-day job of an inference engineer, with a fairness checklist a skeptical reviewer can audit.

## 4. `inference-platform`: production patterns, reproduced locally
- **What it is:** containerized replicas with graceful drain, a gateway (cache- and load-aware routing, admission control,
  per-tenant token rate limits, safe streaming retries), Prometheus/Grafana, chaos tests, an autoscaling simulator
  validated against a real scale-up, a cost model, and the capstone capacity plan. Stretch: kind + KEDA.
- **What it demonstrates:** the infrastructure layer, honestly labelled as a local reproduction of production patterns
  and not as production itself.

**How to present it:** top-level README with an architecture diagram, an explicit "educational vs production" scope
table, "results at a glance" with links to raw data, and the studies. Recruiters skim; engineers read the studies and run the tests.
