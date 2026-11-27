# G. Weekly Engineering Review Protocol

> Every week ends with a review in which I act as a demanding technical interviewer and senior reviewer.
> **Working code is the entry ticket, not the pass.** You pass when you can explain, predict, defend and debug what you built.

---

## 1. What you submit (before the review starts)

A short message containing:
1. **The commit hash or diff** for the week (I read the actual code, not a description of it).
2. **The acceptance-criteria checklist** from [B. Roadmap](B-roadmap.md), each item marked with evidence:
   a test name, a results file path, or a plot. "Done" without evidence counts as not done.
3. **`notes/weekNN.md`** containing your predictions (written *before* experiments), results, explanations and open questions.
4. **One thing you're unsure about.** I'll start there.

## 2. How the review runs

| Stage | What happens | Time |
|---|---|---|
| **1. Evidence audit** | I check every *must* criterion against the repo: run the tests, open the result files, check that numbers in the notes match the JSON. | – |
| **2. Code review** | I review the code like a pull request: correctness bugs, hidden assumptions, measurement errors, test gaps, naming and structure. Findings are labelled **blocking** or **non-blocking**. | – |
| **3. Oral defense** | 8–12 questions, one at a time. I follow up on every answer, often with "why?" or "what if…?" until we reach the edge of your understanding. Reaching that edge is the goal, not a failure. | 30–60 min |
| **4. Verdict** | Pass / Pass with remediation / Not yet, with a written gap list. | – |

### Question types (every review mixes all six)
- **Explain:** "Walk me through what happens in memory when sequence 3 gets preempted."
- **Predict:** "Before you run it: what happens to P99 TTFT if I halve the KV budget?" *(Answered before measuring. Being wrong is fine; not reasoning is not.)*
- **Defend:** "Why a hash chain and not a radix tree? Convince me."
- **Debug:** "Throughput went up but goodput went down after your change. Where do you look first?"
- **Transfer:** "Which part of this breaks on an H100 with a 70B model?"
- **Connect:** "Which vLLM configuration flag corresponds to the thing you just built?"

### Rules of the review
1. **Answer from understanding first.** Look things up only when I say so. "I don't know, but here's how I'd find out"
   is a strong answer. Confident guessing is a weak one, and I'll probe it.
2. **Numbers must come from your results files.** "About 2× faster" without a file is treated as unmeasured.
3. **I'll challenge correct decisions too.** Defending a good choice under pressure is part of the skill. Don't change your
   answer just because I pushed back; change it only if my argument is better.
4. **Every claim gets an "under what conditions?"** A result without its conditions (hardware, model, batch, workload) isn't a result.
5. **You may challenge me.** If you think a question or criterion is wrong, argue it. If you're right, the criterion changes.

## 3. Grading

Each oral answer is scored on a 4-point rubric:

| Score | Meaning |
|---|---|
| **4 Expert** | Correct, explains the mechanism, states trade-offs and conditions unprompted, connects it to production systems |
| **3 Solid** | Correct mechanism and trade-offs after one follow-up |
| **2 Shallow** | Correct "what", weak "why". Relies on vocabulary rather than mechanism, or can't handle the follow-up |
| **1 Gap** | Incorrect, or can't reason about it |

### Gate rules
- **Pass:** all *must* criteria have evidence, no open **blocking** code-review findings, average oral score ≥ 3.0, and **no 1s**.
- **Pass with remediation:** as above but with one or two 2s. You start next week and submit the remediation (usually a
  short written explanation or a small experiment) within that week. A second miss on the same topic blocks the next gate.
- **Not yet:** any missing *must*, an unresolved blocking finding, any score of 1, or an average below 3.0.
  You get a gap list, fix it, and we re-review only the gaps.
- **Major milestones** (gates 5, 8, 10, 13 and 16) have no "pass with remediation". They're pass or not yet.

The gap log lives in `notes/review-log.md`: date, week, scores, gaps, remediation status. Recurring gaps get revisited
in later reviews, without warning.

## 4. Phase design reviews (after Weeks 10, 13 and 16)

Modelled on an internal design review or a senior interview loop:
1. **You present** (15 min): architecture diagram, key decisions, evidence, limitations.
2. **Deep dive** (20 min): I pick one component and go to the bottom of it, down to the tensor shapes and data structures.
3. **System design** (20 min): a new scenario you haven't prepared, e.g. "serve a 7B model to 1,000 concurrent chat users
   on 4 GPUs at P99 TTFT < 800 ms: size it, pick an engine, defend the batching and caching config."
4. **Postmortem** (5 min): I describe a production incident; you diagnose it from symptoms.

---

## 5. Question bank (starting points; the real questions come from your actual code)

### Week 1: Anatomy of generation
- Generating *n* tokens from a *p*-token prompt in your naive loop: how many token-positions are processed in total? Show the derivation.
- Your TTFT has a large P99 outlier. List three possible causes on a laptop, and how you'd tell them apart.
- Why does top-p need a sort, and what does that cost per step for a 49k vocabulary? Is it significant here?
- Why is `torch.inference_mode()` faster than `no_grad()`, and when can't you use it?
- Your fp32 weight-memory prediction was off by 30%. Where did the rest of the memory go?
- Why might decoding each token independently produce wrong text? Give a concrete example from your tests.
- Defend your trial count. How would you know if 10 trials are enough?

### Week 2: KV cache and the memory wall
- Derive the KV cache size per token for Qwen2.5-0.5B. What would it be without GQA?
- Your measured tok/s is 40% of the bandwidth ceiling. Account for the missing 60%.
- Why is prefill compute-bound and decode memory-bound, in terms of matrix shapes?
- At what batch size would decode on *your* laptop become compute-bound? Estimate it, then tell me what you'd measure to verify.
- Why does caching K and V work but caching Q doesn't?

### Week 3: Own the model
- Explain RoPE: why rotate, why it encodes *relative* position, and why positions must be passed explicitly once batches are ragged.
- With 9 query heads and 3 KV heads, show me the exact index mapping in your code.
- Your logits match HF to 1e-4 but greedy outputs diverge at token 200. Is your model wrong? How do you decide?
- Why preallocate the KV cache instead of `torch.cat`-ing? Quantify the difference with your own numbers.
- What did the profiler say is your most expensive op in decode? Was that what you predicted?

### Week 4: Serving API
- Walk me through exactly why the `async def` + sync model call serializes requests, at the level of the event loop.
- Does PyTorch release the GIL during a forward pass? What does your answer imply for threads vs processes?
- A client disconnects. Trace the signal path from the TCP socket to your generation loop.
- What belongs in `/ready` that doesn't belong in `/health`, and what goes wrong in Kubernetes if you mix them up?
- What's the per-token overhead of SSE framing? Could it ever matter?

### Week 5: Load testing and queueing
- Define coordinated omission and show me the line in your code that prevents it.
- Use Little's Law to predict your queue length at 80% utilization. Now predict P99. Why is P99 harder to predict?
- Why does your closed-loop benchmark report better latency than open loop at the same throughput?
- Your mock-server calibration fails above 200 req/s. What does that tell you, and what do you do about it?
- Pick an SLO for a chat product and justify it. What's your server's goodput at that SLO?

### Week 6: Batching
- On this CPU, what fraction of your batching gain comes from amortizing weight reads vs amortizing Python overhead? Show me the evidence.
- Why is "batched == unbatched" the wrong test? What exactly causes the difference?
- Packed vs padded: what does packing cost you in implementation complexity, and when isn't it worth it?
- How does your sampler handle a batch where one row is greedy and another has top-p 0.9 with a seed?

### Weeks 7–8: Continuous batching and paged KV
- Draw your sequence state machine. Which transition is the hardest to get right, and how is it tested?
- Paging improves capacity, not speed. Explain why, and explain what your gather-based implementation costs compared with vLLM's kernels.
- What block size did you choose? Defend it with your sweep, and tell me what changes on a GPU.
- Recompute vs swap preemption: when is each better? Which hardware characteristics decide it?
- Chunked prefill improved P99 ITL but hurt TTFT. Who should decide that trade-off, and with which knob?
- Now that you've read nano-vllm: name two design choices where theirs is better than yours, and one where you'd defend yours.

### Week 9: Prefix caching
- Why must block hashes be *chained* (include the parent hash)? Construct a failure case without chaining.
- Under memory pressure, your LRU evicts a system-prompt block that every request needs. How would you prevent that, and what's the cost?
- What happens to prefix hit rate when you go from 1 replica to 4 behind round-robin? Estimate it.
- Is the response cache worth keeping? Defend keeping it or removing it with your data.

### Week 10: Quantization
- Where does quantization error come from in per-channel int8? Why are outliers the enemy, and what does group-wise quantization do about them?
- Why does weight-only quantization help decode more than prefill?
- Perplexity barely moved, but KL divergence is large. Which do you trust for a chat product, and why?
- A product manager wants Q4 to "cut costs in half". What do you measure before agreeing?

### Week 11: GPU
- Why does `time.perf_counter()` around a CUDA call lie? Show me your correct timing code.
- Which Phase 2 conclusion reversed on the T4, and why?
- Predict max batch × context before OOM for Qwen2.5-0.5B fp16 on a 16 GB T4. Show the budget line by line.

### Week 12: Engine shoot-out
- Convince me your comparison is fair. I'll name a confounder; tell me how you controlled for it.
- What exactly do CUDA graphs remove, and why does the benefit shrink as batch size grows?
- Rank the components behind the tinyinfer–vLLM gap by size, with evidence.

### Week 13: Speculative decoding
- Derive the acceptance rule and prove (informally) that it preserves the target distribution.
- Your draft is 3× cheaper and acceptance is 0.6 with k=4. Predict the speedup. Did measurement agree?
- Why does speculation help less, or hurt, at high batch sizes? Answer in roofline terms.

### Week 14: Gateway and routing
- Why can't you retry a stream after the first byte? What should the client see instead?
- Show me the hot-spot failure of pure prefix-affinity routing, and how your policy avoids it.
- Why are requests the wrong unit for rate limiting an LLM API?
- How much latency does your Python gateway add at P99, and at what load does it become the bottleneck?

### Week 15: Observability and failure
- You get paged: P99 TTFT doubled, throughput is unchanged, queue depth is flat. What are your top three hypotheses?
- Why is CPU/GPU utilization a bad autoscaling signal for LLM serving? What do you scale on instead?
- Your simulator said recovery takes 45 s; reality took 90 s. Where's the modelling error?

### Week 16: Capstone panel
- A full phase design review on your capstone, plus "what would you change with 8 H100s and 3 months?"
