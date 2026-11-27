# E. Week 1: Anatomy of Generation

> **Goal:** build the generation loop yourself, instrument every token, and produce your first honest benchmark.
> By Friday you should be able to *see* prefill and decode as two different things, and have found a performance
> problem that next week's KV cache will fix.

## 1. Concepts to study (in this order)

| # | Concept | What to understand | Book |
|---|---|---|---|
| 1 | Training vs inference; runtime/infra/tooling layers | Where this week sits (runtime, single request) | Ch. 0 |
| 2 | Tokens & tokenizers | Text ↔ integer ids; why token count ≠ word count; special tokens (EOS) | Glossary (App. A) as needed |
| 3 | Neural networks as matmuls | Linear layer = `x @ W + b`; parameters = weights | §2.1, §2.1.1, §2.1.2 |
| 4 | LLM forward pass | ids → embeddings → N transformer blocks → logits `[batch, seq, vocab]` | §2.2, §2.2.1, §2.2.2 |
| 5 | Sampling | softmax, greedy, temperature, top-k, top-p; seeds and reproducibility | – (covered here) |
| 6 | Autoregressive loop; prefill vs decode | Why output is sequential; what each phase computes | §2.2, §2.4.2 (first look) |
| 7 | Metrics | TTFT, ITL, E2E, perceived vs total TPS, percentiles, end-to-end vs inference-only | §1.4, §1.4.1, §1.4.2 |

**Sampling in five lines** (you'll implement this properly):
- `probs = softmax(logits / temperature)`: temperature < 1 sharpens, > 1 flattens; temperature → 0 means greedy (argmax).
- **top-k**: keep only the k highest logits, set the rest to −∞.
- **top-p (nucleus)**: sort by probability and keep the smallest set whose cumulative probability ≥ p.
- Then draw one token with `torch.multinomial(probs, 1, generator=g)`. A seeded `torch.Generator` makes it reproducible.

## 2. Project specification: `tinyinfer` v0.1 + `inferbench` v0.1

### Model
Workhorse: `HuggingFaceTB/SmolLM2-135M` (Llama architecture with grouped-query attention, the same family you'll
re-implement in Week 3). `gpt2` appears only in the M1 exploration demo and as one point in E3.

### Rules
- You may use a Hugging Face model **only** as `model(input_ids, use_cache=False).logits`.
  No `model.generate()` (except in tests, as the reference to compare against), and no KV cache this week. The naive loop is the point.
- All timing uses `time.perf_counter()` (monotonic, high resolution), never `time.time()`.

### Public interface (`src/tinyinfer/types.py`)

```python
from dataclasses import dataclass, field

@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 64
    temperature: float = 1.0        # 0.0 means greedy
    top_k: int | None = None
    top_p: float | None = None
    seed: int | None = None
    stop_at_eos: bool = True

@dataclass(frozen=True)
class TokenEvent:
    index: int          # 0 = first generated token
    token_id: int
    text: str           # the *new* text this token adds (see incremental detokenization)
    t: float            # perf_counter() when the token became available

@dataclass
class GenerationResult:
    prompt_tokens: int
    token_ids: list[int]
    text: str
    t_start: float
    token_times: list[float] = field(default_factory=list)

    # implement these properties yourself:
    #   ttft  -> seconds from t_start to first token
    #   itls  -> list of gaps between consecutive tokens
    #   e2e   -> t_start to last token
    #   decode_tps -> tokens after the first / time after the first
```

### Engine (`src/tinyinfer/engine.py`)

```python
class Engine:
    def __init__(self, model_name: str, dtype: torch.dtype = torch.float32, num_threads: int | None = None): ...
    def stream(self, prompt: str, params: SamplingParams) -> Iterator[TokenEvent]: ...
    def generate(self, prompt: str, params: SamplingParams) -> GenerationResult: ...  # consumes stream()
```

The heart of `stream()` is this naive loop. Read it carefully; it's your starting point, not the finished code:

```python
@torch.inference_mode()                              # like no_grad, but stricter and slightly faster
def stream(self, prompt, params):
    ids = self.tokenizer(prompt, return_tensors="pt").input_ids     # [1, prompt_len]
    gen = make_generator(params.seed)
    for i in range(params.max_new_tokens):
        logits = self.model(ids, use_cache=False).logits[:, -1, :]  # [1, vocab]: last position only
        next_id = sample(logits, params, gen)                       # [1]
        ids = torch.cat([ids, next_id.view(1, 1)], dim=1)           # sequence grows by one
        yield TokenEvent(index=i, token_id=int(next_id), text=..., t=time.perf_counter())
        if params.stop_at_eos and int(next_id) == self.tokenizer.eos_token_id:
            break
```

Walk-through questions to answer in your notes (we'll discuss them together):
1. In iteration `i`, how many tokens does the model process? What does that imply for the total work of generating `n` tokens?
2. Iteration 0 is special. Which phase is it? Which metric does it determine?
3. Why do we slice `[:, -1, :]`? What is computed and then thrown away?
4. Why is `ids` re-created by `torch.cat` each step, and what does that cost?

### Your implementation challenges this week
1. **`sampling.py`**: `sample(logits, params, generator)` with temperature, top-k, top-p and greedy. Pure function, fully unit tested.
2. **Incremental detokenization (`detokenize.py`)**: decoding each token separately breaks words and multi-byte
   characters (try an emoji or `"naïve"`). Implement a detokenizer that emits only the *new* text each step, such that
   the concatenation of all emitted pieces exactly equals `tokenizer.decode(all_ids)`.
3. **Instrumentation**: `GenerationResult` metrics, and `inferbench/metrics.py` with percentile summaries (P50/P90/P99, mean, std).
4. **Environment capture (`inferbench/env.py`)**: CPU model, cores, RAM, OS, Python/torch/transformers versions,
   thread count, model name, dtype, git commit hash, timestamp. This is attached to every result file.
5. **CLI**: `python -m tinyinfer.cli "Once upon a time" --model gpt2 --max-new-tokens 50 --temperature 0.8 --seed 1`
   streams text to the terminal and prints a metrics summary at the end.

## 3. Repository structure (end of Week 1)

```
inference-lab/
├── README.md                    # project overview, how to run, results-at-a-glance
├── pyproject.toml               # uv-managed; torch from the CPU index
├── .gitignore                   # .venv, __pycache__, HF cache, *.pt, large files
├── docs/                        # these planning docs (A–E)
├── notes/
│   ├── week01.md                # hypotheses, results, explanations, open questions
│   └── review-log.md            # review scores, gaps, remediation status (see doc G)
├── src/
│   ├── tinyinfer/
│   │   ├── __init__.py
│   │   ├── types.py
│   │   ├── sampling.py
│   │   ├── detokenize.py
│   │   ├── engine.py
│   │   └── cli.py
│   └── inferbench/
│       ├── __init__.py
│       ├── env.py
│       ├── metrics.py
│       └── single_request.py    # run N trials of a config → results JSON
├── experiments/
│   └── week01/
│       ├── e1_ttft_vs_prompt_len.py
│       ├── e2_itl_vs_position.py
│       ├── e3_model_size.py
│       ├── e4_threads.py
│       ├── e5_dtype.py
│       └── plot.py
├── results/
│   └── week01/                  # JSON (committed) + PNG plots
└── tests/
    ├── test_sampling.py
    ├── test_detokenize.py
    ├── test_metrics.py
    └── test_engine_matches_hf.py   # marked @pytest.mark.slow (downloads gpt2)
```

`pyproject.toml` essentials (we'll write the full file together in M0):

```toml
[project]
name = "inference-lab"
requires-python = ">=3.12,<3.13"
dependencies = ["torch", "transformers", "numpy", "pandas", "matplotlib", "psutil"]

[tool.uv.sources]
torch = { index = "pytorch-cpu" }

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[dependency-groups]
dev = ["pytest", "ruff"]

[tool.pytest.ini_options]
markers = ["slow: downloads models / runs real inference"]
```

## 4. Implementation milestones (≈6 sessions of 1.5–2 h)

| Milestone | Work | Done when | Suggested commit |
|---|---|---|---|
| **M0: Setup** | WSL2 + uv + Python 3.12; repo, `pyproject.toml`, ruff, pytest; GitHub repo | `uv run pytest` passes a trivial test; `uv run python -c "import torch; print(torch.__version__)"` works | `chore: project scaffold with uv, ruff, pytest` |
| **M1: Explore** | Run Demo 1 from doc A in a REPL. Inspect tokenizer output, logits shape, `model.config` (layers, heads, hidden size, vocab), parameter count via `sum(p.numel() for p in model.parameters())` | Notes explain every dimension of `logits` and the param-count → memory arithmetic | `docs: week01 exploration notes` |
| **M2: Sampler** | `types.py`, `sampling.py`, tests | Tests below pass; you can explain top-p on paper | `feat(tinyinfer): sampling with temperature, top-k, top-p` |
| **M3: Naive engine** | `engine.py` `stream()`/`generate()`; greedy-equivalence test vs `model.generate` | Token-for-token match for 3 prompts × 20 tokens | `feat(tinyinfer): naive autoregressive generation loop` |
| **M4: Instrument + CLI** | `detokenize.py`, `GenerationResult` metrics, `inferbench/metrics.py`, `env.py`, CLI streaming | CLI streams text and prints TTFT / ITL P50/P99 / tok/s | `feat: per-token timing, incremental detokenization, CLI` |
| **M5: Benchmarks** | `single_request.py` (warm-up + N trials → JSON with env), experiments E1–E2 | JSON results + plots for E1, E2 | `bench: TTFT vs prompt length, ITL vs position` |
| **M6: Studies & write-up** | E3–E5, `plot.py`, `notes/week01.md`, README update | Notes answer every question below | `docs: week01 results and analysis` |

### Tests you must write
- `test_sampling.py`
  - temperature 0 → always argmax; `top_k=1` → argmax regardless of temperature
  - top-k leaves exactly k tokens with non-zero probability
  - top-p keeps the smallest set with cumulative probability ≥ p (construct logits where you know the answer)
  - same seed → identical samples; different seeds → (almost surely) different
  - statistical test: 20k samples from known logits, chi-square goodness-of-fit vs the softmax probabilities, p > 0.01
- `test_detokenize.py`: property test over 1,000 random token sequences (plus hand-picked emoji, accented chars,
  leading spaces). Concatenated pieces == `tokenizer.decode(ids)`.
- `test_metrics.py`: synthetic timestamps → exact TTFT/ITL/E2E/percentiles
- `test_engine_matches_hf.py` (slow): greedy output == `model.generate(do_sample=False)` token for token, 5 prompts × 64 tokens

## 5. Experiments

**Protocol for every experiment:** write your **prediction** in `notes/week01.md` *before* running. Then do
3 warm-up runs + 10 measured trials, save raw per-trial data (not just averages) to `results/week01/<exp>.json` with env
info, and plot medians with P10–P90 error bars. Use greedy decoding (temperature 0) so runs are comparable.

| ID | Question | Setup | What you should discover (verify, don't trust me) |
|---|---|---|---|
| **E1** | How does TTFT scale with prompt length? | SmolLM2-135M, prompt lengths 16/64/128/256/512/1024/2048 tokens, `max_new_tokens=1` | TTFT grows with prompt length: prefill processes every prompt token. Is it linear? Where does it bend? |
| **E2** | Is every decode step equally expensive? | SmolLM2-135M, short prompt, generate 512 tokens, plot `ITL[i]` vs `i` | In the naive loop ITL *grows* with position, because each step re-processes the whole sequence. **This is Week 2's problem.** Estimate total cost of n tokens from your curve. |
| **E3** | How does model size affect speed and memory? | `gpt2`, SmolLM2-135M, SmolLM2-360M, Qwen2.5-0.5B; fixed 64-token prompt, 64 new tokens | Predict weight memory = params × 4 bytes (fp32), then compare with measured process RSS (`psutil`). Is tok/s roughly inversely proportional to parameter count? |
| **E4** | Do more CPU threads help? | `torch.set_num_threads(1, 2, 4, 8)` on SmolLM2-360M | Gains flatten around your 4 *physical* cores: hyperthreads share the same math units and memory bandwidth. |
| **E5** | Is lower precision faster on this CPU? | fp32 vs bf16 on SmolLM2-360M | Memory halves, but your CPU has no native bf16 math, so it may well be *slower*. First lesson: **fewer bytes only helps if the hardware and kernels can use them** (it comes back in Week 9). |

## 6. Acceptance criteria (gate 1)

*Must* (each needs evidence: a test name or results file):
- [ ] Greedy output == HF `generate(do_sample=False)` token-for-token, 5 prompts × 64 tokens
- [ ] Sampler chi-square test passes (20k samples, p > 0.01); all other sampler tests pass
- [ ] Detokenizer property test passes over 1,000 random sequences
- [ ] Every results JSON contains environment info and raw per-trial data
- [ ] `notes/week01.md` has a written prediction *before* each of E1–E5, and the result after it

*Targets* (a miss needs a written, evidence-backed explanation):
- [ ] Predicted fp32 weight memory within 15% of measured RSS growth
- [ ] Median TTFT coefficient of variation < 5% across 10 trials

## 7. Engineering review (end of week)

Run as described in [G. Weekly Review](G-weekly-review.md): evidence audit → code review → oral defense → verdict.
Prepare to be challenged on these, *with your own numbers*:
1. Draw the request → tokens → forward pass → logits → sample → loop diagram from memory, and mark where TTFT ends.
2. Why does TTFT depend on prompt length, while ITL (in a proper engine) mostly doesn't?
3. Derive the total token-positions processed by your naive loop for *n* new tokens from a *p*-token prompt.
4. Predict the fp32 weight memory of a 1.5B model. How close was your E3 prediction, and where did the extra go?
5. Why is a single run worthless? Why report P99 and not just the mean? Defend your trial count.
6. What would change in your measurements if the model ran behind an HTTP server? (Preview of Week 4.)

You don't start Week 2 until gate 1 passes.

## 8. Reading for this week
- **Book:** Preface; Ch. 0 (Inference); §1.4 Measuring Latency and Throughput (1.4.1, 1.4.2); §2.1 Neural Networks (2.1.1, 2.1.2); §2.2 LLM Inference Mechanics (2.2.1, 2.2.2). Skim §2.2.3 Attention as a preview of Week 2.
- **Supplementary (free):** Jay Alammar's *The Illustrated GPT-2*; the Hugging Face docs page on generation strategies
  (for the sampling definitions); Andrej Karpathy's *Let's build GPT* video if you want to see the model internals from scratch (optional, long).

## 9. Next session

We start with **M0** together: environment setup, the `pyproject.toml`, and your first commit. Then M1, where you run
Demo 1 and we go through what every tensor shape means.
