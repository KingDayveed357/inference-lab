# inference-lab

Learning inference engineering by building it: an educational LLM inference engine with its own model implementation
(`tinyinfer`), a calibrated load-testing toolkit (`inferbench`), evidence-driven studies, and a local reproduction
of production serving patterns.

Companion reading: *Inference Engineering* by Philip Kiely (Baseten Books, 2026).

## Planning docs
| Doc | Contents |
|---|---|
| [A. Inference Engineering Explained](docs/A-inference-engineering-explained.md) | The field from first principles |
| [B. Roadmap v2](docs/B-roadmap.md) | 16 weeks + 2 buffers, with measurable acceptance criteria per week |
| [C. Portfolio v2](docs/C-portfolio.md) | The 4 connected projects, and their honest scope |
| [D. Dev Environment](docs/D-dev-environment.md) | CPU-only Windows laptop setup (WSL2 + uv + Python 3.12), models, free GPUs |
| [E. Week 1](docs/E-week-01.md) | Detailed spec, milestones, tests, experiments, gate 1 |
| [F. Portfolio Review](docs/F-portfolio-review.md) | Senior-engineer critique of v1, engine comparison, build-vs-use decisions |
| [G. Weekly Review](docs/G-weekly-review.md) | Review protocol, grading rubric, gate rules, question bank |

## Setup
Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`, and exact dependency versions in `uv.lock`.

```powershell
uv sync                 # create .venv and install locked dependencies
uv run pytest           # fast tests (slow, model-downloading tests: uv run pytest -m slow)
uv run ruff check .     # lint
uv run ruff format .    # format
```

## Status
- [ ] Gate 1: Anatomy of generation
