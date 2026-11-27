# D. Development Environment

## Your machine (checked on 2026-11-26)

| Component | Value | What it means for this curriculum |
|---|---|---|
| CPU | Intel Core i5-8250U, 4 cores / 8 threads, 15 W laptop chip | Fine for models up to ~0.5–1.5B params. Has AVX2 but no AVX-512 or native bf16, so expect bf16 to be *slower* than fp32 here (you'll test that in Week 1). Thermal throttling adds noise, so benchmarking discipline matters. |
| RAM | 16 GB | Comfortable for ≤0.5B models in fp32 (~2 GB) plus tooling; ~1.5B in fp32 (~6 GB) is possible. |
| GPU | Intel UHD 620 (integrated) | No CUDA. All GPU work (Weeks 11–13) uses free cloud notebooks. |
| Python | 3.15 is your default | **Too new for PyTorch wheels.** Use Python **3.12** for this project (set up below). |
| WSL | **not installed** (corrected 2026-11-27; only the Windows stub is present) | Not needed until Week 14 (Docker). Install it any time before then. |

This is a perfectly good learning machine. Every core principle (memory-bound decode, batching, KV cache, scheduling,
caching, quantization, queueing) shows up clearly on a CPU, and CPU numbers are slow enough that effects are easy to see.

## Setup now (Weeks 1–13): native Windows + uv + VS Code

Everything in Weeks 1–13 runs natively on Windows: PyTorch CPU, transformers, FastAPI, llama.cpp's Windows builds.
vLLM runs on the cloud GPU notebooks anyway. The repo lives at `C:\Users\DELL\Documents\inference-lab`.

1. **uv**: `winget install --id=astral-sh.uv -e`, then reopen the terminal.
2. **Python 3.12 for this project**: `uv python install 3.12`. The `.python-version` file pins it; your global 3.15 is untouched.
3. **Dependencies**: `uv sync` (creates `.venv` and installs from `pyproject.toml` + `uv.lock`).
4. **Check**: `uv run pytest` and `uv run python -c "import torch; print(torch.__version__)"`.

A correction to the earlier version of this doc: moving to WSL later is *not* a painful migration. `uv.lock` pins
every dependency, so it's `git clone` + `uv sync` inside WSL.

## Later (before Week 14): WSL2 (Ubuntu)

Docker Desktop needs the WSL2 backend, and Linux matches production servers. Installing it needs admin rights and a reboot,
so you'll do this step yourself.

1. **WSL2 + Ubuntu.** In an admin PowerShell: `wsl --install -d Ubuntu-24.04`, then reboot.
2. **Give WSL enough memory.** Create `C:\Users\DELL\.wslconfig` with:
   ```ini
   [wsl2]
   memory=12GB
   processors=8
   ```
   Then run `wsl --shutdown` and reopen. WSL's default is 50% of RAM, which is too tight once you load two models side by side.
3. **Keep code inside the Linux filesystem** (`~/code/inference-lab`), not `/mnt/c/...`. Cross-filesystem I/O is
   much slower, and model loading will suffer.
4. **uv** (fast Python and environment manager) inside Ubuntu:
   `curl -LsSf https://astral.sh/uv/install.sh | sh`, then `uv python install 3.12`.
5. **VS Code + the "WSL" extension.** Open the project with `code .` from the Ubuntu shell.
6. **Git** (`sudo apt install git`) and a GitHub repo named `inference-lab`.

## Python tooling and libraries (added when needed, not all at once)

| When | Packages | Why |
|---|---|---|
| Week 1 | `torch` (CPU build), `transformers`, `numpy`, `matplotlib`, `pandas`, `psutil` | forward pass, measurement, plots, memory readings |
| Week 1 | dev: `pytest`, `ruff`, `pre-commit` (optional: `mypy`) | tests, lint/format |
| Week 4 | `fastapi`, `uvicorn`, `pydantic`, `httpx`, `pytest-asyncio` | serving + async tests |
| Week 5 | `py-spy` | sampling profiler to see where Python time goes |
| Week 10 | `datasets`, `torchao`, `lm-eval`, llama.cpp (prebuilt binary) | perplexity eval, GGUF quantized inference |
| Week 11–13 | Kaggle/Colab notebooks, `vllm` (cloud only) | GPU experiments |
| Week 14+ | Docker Desktop (WSL2 backend), `prometheus-client`, Prometheus, Grafana | deployment + observability |
| Week 15 | `simpy` (optional) | autoscaling simulation |

**PyTorch CPU build:** install from PyTorch's CPU index (`https://download.pytorch.org/whl/cpu`). The default Linux
wheel bundles CUDA libraries you can't use and is several GB larger. The Week 1 plan shows how to configure this in `pyproject.toml`.

## Models we'll use (all small, open, CPU-friendly)

| Model | Params | ~fp32 size | Used for |
|---|---|---|---|
| `gpt2` | 124M | ~0.5 GB | Week 1 exploration demo only (outdated architecture) |
| `HuggingFaceTB/SmolLM2-135M(-Instruct)` | 135M | ~0.5 GB | **Workhorse:** Llama architecture with GQA (the one you re-implement in Week 3), speculative-decoding draft |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | 360M | ~1.4 GB | scaling experiments, speculative target |
| `Qwen/Qwen2.5-0.5B-Instruct` | ~0.5B | ~2 GB | realistic chat model; quantization and engine comparisons |

Disk budget: ~15 GB for models (HF cache), environments and llama.cpp builds.

## Free and cheap GPU options (from Week 11)

Quotas and offers change often, so check each provider's current terms before relying on them.

- **Kaggle Notebooks**: free NVIDIA T4/P100 GPUs with a weekly hour quota. The most predictable free option. *Recommended primary.*
- **Google Colab (free tier)**: T4 when available, but sessions can be interrupted. Good for quick checks.
- **Paid bursts (only if needed):** hourly GPU rentals such as RunPod, Vast.ai or Lambda, or serverless platforms like Modal.
  Script experiments *before* renting, so you're paying for benchmarks, not debugging. The curriculum is designed to need
  roughly **$0–20 total**, mostly optional.

Workflow rule: **code lives in the Git repo; notebooks only clone the repo and run scripts.** That keeps GPU experiments reproducible.

## Benchmarking hygiene on a laptop

Your CPU throttles under sustained load, so:
- Plug in the charger and set Windows power mode to **Best performance**.
- Close the browser and other heavy apps during benchmark runs.
- Always do warm-up runs, repeat each measurement (≥10 trials), and report median **and** spread.
- Record the environment with every result (CPU, threads, torch version, model, dtype, date).
  Week 1's `inferbench.env` module does this automatically.
