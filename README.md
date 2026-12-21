# CDA Agent: Autonomous Chip Design RL Agent

CDA Agent is a research prototype that combines a conversational chip-design assistant with a reinforcement-learning optimizer for power, performance, and area (PPA). The RL loop observes a 12-dimensional design state, chooses among 17 placement and optimization actions, and learns from a PPA reward. When Yosys, DREAMPlace, or a GPU are unavailable, the same APIs run against a deterministic surrogate environment so training, tests, and benchmarks stay reproducible.

The repository also contains the earlier six-agent RTL pipeline (spec-to-Verilog, lint, constraints, EDA scripts). That flow is documented in [`SYSTEM_ARCHITECTURE.md`](SYSTEM_ARCHITECTURE.md) and [`docs/history/`](docs/history/).

## What it does

- Initializes a chip-design session from YAML config, with optional offline mode and a global RNG seed.
- Runs DQN policy inference over the chip-design action space.
- Steps a Gymnasium-compatible environment and scores each action with a PPA reward.
- Trains from the CLI with repository-relative paths and YAML configuration.
- Ships a pytest suite, a seeded benchmark, and GitHub Actions CI.

## Architecture

```mermaid
flowchart TD
    CLI["CLI / Python API<br/>agent.py · train_rl_agent.py"] --> Agent["CDAAgent"]
    Agent --> Config["utils.load_config<br/>seed + logging"]
    Agent --> WM["World model<br/>DesignState · TechLibrary"]
    Agent --> Sim{"EDA backend"}
    Sim -->|tools installed| Real["Yosys · DREAMPlace · OpenSTA"]
    Sim -->|--offline or CI| Mock["MockSimulationEngine"]
    Agent --> RL["RL optimizer"]
    RL --> Env["ChipDesignEnv"]
    Mock --> Surr["Surrogate PPA dynamics"]
    Real --> Env
    Surr --> Env
    Env --> Reward["RewardCalculator"]
    RL --> DQN["DQN RLAgent"]
    DQN --> Env
    Train["train_rl_agent.py"] --> DQN
    Bench["scripts/benchmark_agent.py"] --> DQN
```

| Layer | Role |
| --- | --- |
| `agent.py` | Session orchestrator, offline chat stub, RL optimization loop |
| `core/rl_optimizer/` | Environment, 17-action space, PPA reward, DQN, optional PPO |
| `core/simulation_engine/` | Real EDA wrappers plus mock engines for CI |
| `core/world_model/` | Design metrics and the RL observation vector |
| `utils/` | Config loading, logging, path resolution, deterministic seeding |
| `training/` | Corpus preparation and specialist fine-tuning scripts |

## Install

Python 3.10+ is required. CPU PyTorch is enough for the offline RL path.

```bash
git clone https://github.com/Whynotus777/cda-agent-2.git
cd cda-agent-2
python3 -m venv venv && source venv/bin/activate
pip install -e ".[dev]"
```

Optional extras: `pip install -e ".[rl]"` for Stable-Baselines3 PPO, `.[rag]` for retrieval, `.[viz]` for plots.

Real EDA runs additionally need Yosys, and optionally OpenSTA, Verilator, and DREAMPlace:

```bash
sudo apt-get install yosys opensta verilator iverilog
```

## Quickstart

Verified commands for the offline RL path:

```bash
# Unit and smoke tests
python -m pytest

# Seeded benchmark: episode reward, convergence, latency
python scripts/benchmark_agent.py --seed 42 --episodes 30 --eval-episodes 8

# Short offline training run
python train_rl_agent.py --offline --algorithm dqn --episodes 10 --seed 42

# Offline agent RL optimization
python agent.py --offline --seed 42 --rl-optimize --episodes 3
```

## RL Studio UI

The Studio is a judge-ready web console over the same offline surrogate environment and seeded benchmark.

```bash
# API (port 8787)
pip install -e ".[dev,studio]"
python -m cda_studio.server

# UI (port 5173, proxies /api to the Studio server)
cd apps/studio
npm install
npm run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). Use **Run Optimization** to launch a real deterministic RL sweep with a chosen seed, episode count, and area/power/delay weights.

If the API is not running, the UI falls back to the verified seed-42 benchmark telemetry so the reward curve, Pareto frontier, and pass trace remain inspectable.

Studio checks:

```bash
python -m pytest tests/test_studio_api.py
cd apps/studio && npm test && npm run build
```

After `npm run build`, `python -m cda_studio.server` also serves the static UI at [http://127.0.0.1:8787](http://127.0.0.1:8787).

From Python:

```python
from agent import CDAAgent

agent = CDAAgent(offline=True, seed=42)
summary = agent.run_rl_optimization({"episodes": 3})
print(summary["mean_reward"], summary["metrics"]["scores"])
```

Interactive chat still expects Ollama. Start it separately, then run `python agent.py` without `--offline`.

## Benchmark

Measured on CPU with the offline surrogate, seed `42`, 30 training episodes, 8 greedy evaluation episodes, 24 max steps:

| Metric | Value |
| --- | --- |
| Untrained greedy mean episode reward | 21.863 |
| Trained greedy mean episode reward | 50.530 |
| Reward lift | 28.667 |
| Convergence | episode 5 (moving-average window 5) |
| Final training moving average | 40.041 |
| Greedy inference latency | ~0.12 ms |
| DQN train-step latency | ~1.86 ms |

Reward and convergence numbers are deterministic for this seed. Latency varies slightly by machine. Re-run `python scripts/benchmark_agent.py --seed 42 --episodes 30 --eval-episodes 8` to reproduce the reward figures.

These numbers measure the surrogate PPA environment used for CI and local RL development. They are not silicon power, performance, or area results.

## Tests

```bash
python -m pytest
```

The suite covers agent initialization, policy inference, environment and reward invariants, a DQN training smoke test, utilities, and CLI entrypoints. Integration tests that need Yosys are skipped automatically when the tool is missing.

Last local run: **33 passed, 8 skipped**.

## Configuration

Edit [`configs/default_config.yaml`](configs/default_config.yaml). Paths are repository-relative. `rl_agent.device: auto` selects CUDA when it is available and CPU otherwise.

```yaml
rl_agent:
  device: "auto"
  seed: 42
training:
  seed: 42
  offline: false
  checkpoint_dir: "data/checkpoints/"
```

## Layout

| Path | What |
| --- | --- |
| `agent.py` | Main agent and CLI |
| `train_rl_agent.py` | DQN/PPO training CLI |
| `core/rl_optimizer/` | Environment, reward, DQN, PPO |
| `core/simulation_engine/` | EDA wrappers and mock backend |
| `scripts/benchmark_agent.py` | Reproducible RL benchmark |
| `cda_studio/` | Studio FastAPI wrapping the offline RL benchmark |
| `apps/studio/` | Vite + React RL Studio UI |
| `tests/` | Pytest suite |
| `docs/PRODUCT_PAGE.md` | Product overview |
| `docs/API_REFERENCE.md` | Public Python and CLI API |
| `core/rtl_agents/` | Six-agent RTL pipeline |

## Documentation

- [`GETTING_STARTED.md`](GETTING_STARTED.md) — original environment notes
- [`QUICKSTART.md`](QUICKSTART.md) — short start guide
- [`docs/PRODUCT_PAGE.md`](docs/PRODUCT_PAGE.md) — product page
- [`docs/API_REFERENCE.md`](docs/API_REFERENCE.md) — API reference
- RL Studio: `GET /api/health`, `GET /api/benchmarks/default`, `POST /api/run`
- [`SYSTEM_ARCHITECTURE.md`](SYSTEM_ARCHITECTURE.md) — RTL pipeline architecture

## License

MIT
