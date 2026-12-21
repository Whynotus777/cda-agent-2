# CDA Agent Product Page

## Product

**CDA Agent** is an autonomous chip-design assistant with a reinforcement-learning optimizer for PPA (power, performance, area). A designer can start an offline session, inspect design metrics, and train or evaluate a policy that chooses among 17 physical-design actions.

The product is a research prototype. The offline benchmark scores a deterministic surrogate of the design flow. Silicon PPA, tapeout readiness, and full-chip place-and-route are outside the current measured scope.

## Who it is for

- CAD / RL researchers who need a seeded chip-design environment that runs on CPU
- Developers integrating a DQN policy into a larger EDA flow
- Contributors who want tests and CI that do not depend on a specific lab machine

## Core capabilities

1. **Session agent** — `CDAAgent` loads YAML config, seeds RNGs, and can run without Ollama (`offline=True`).
2. **Gymnasium environment** — `ChipDesignEnv` exposes reset/step, a 12-D observation, and 17 discrete actions.
3. **PPA reward** — timing, power, area, and routing terms with constraint bonuses and violation penalties.
4. **DQN policy** — epsilon-greedy inference, replay, target network, checkpoint save/load.
5. **Optional PPO** — Stable-Baselines3 wrapper, installed with `pip install -e ".[rl]"`.
6. **Surrogate backend** — mock EDA engines plus deterministic metric updates for CI and laptops.
7. **RTL heritage** — the six-agent spec-to-Verilog pipeline remains in `core/rtl_agents/`.

## How a session works

```mermaid
sequenceDiagram
    participant User
    participant Agent as CDAAgent
    participant Env as ChipDesignEnv
    participant Policy as DQN RLAgent
    User->>Agent: offline session, seed=42
    Agent->>Env: reset()
    loop each step
        Policy->>Env: select_action(state)
        Env->>Env: apply action / surrogate PPA update
        Env-->>Policy: next_state, reward, done
        Policy->>Policy: replay + train_step
    end
    Agent-->>User: episode reward and design metrics
```

## Measured RL benchmark

Command:

```bash
python scripts/benchmark_agent.py --seed 42 --episodes 30 --eval-episodes 8
```

| Metric | Result |
| --- | --- |
| Untrained greedy mean reward | 21.863 |
| Trained greedy mean reward | 50.530 |
| Reward lift | +28.667 |
| Convergence episode | 5 |
| Training moving-average improvement | +58.523 |
| Inference latency | ~0.12 ms |
| Train-step latency | ~1.86 ms |

The reward figures reproduced exactly on a second run with the same seed. Latency is hardware-dependent.

## Quality gates

- `pip install -e ".[dev]"` installs the package and test extras.
- `python -m pytest` — 33 passed, 8 skipped when Yosys is absent.
- `.github/workflows/ci.yml` runs pytest on Python 3.10 and 3.12 and executes the benchmark script.

## Limits

- Offline metrics come from the surrogate model, not from a placed-and-routed netlist.
- Real DREAMPlace / OpenSTA / TritonRoute flows still need those tools installed and configured.
- Conversational mode needs a local Ollama server.
- Model weights for the Mixtral RTL generator are not stored in this repository.

## Getting started

See the verified commands in [`README.md`](../README.md) and the symbol-level reference in [`API_REFERENCE.md`](API_REFERENCE.md).
