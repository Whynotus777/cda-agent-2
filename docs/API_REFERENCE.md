# API Reference

Public Python and CLI surfaces for the CDA RL agent. Import the package from the repository root after `pip install -e ".[dev]"`.

## CLI

### `python agent.py`

| Flag | Default | Description |
| --- | --- | --- |
| `--config PATH` | `configs/default_config.yaml` | YAML configuration |
| `--offline` | off | Disable Ollama and real EDA tools |
| `--seed INT` | config / unset | Global RNG seed |
| `--rl-optimize` | off | Run RL optimization instead of chat |
| `--episodes INT` | config | Override episode count for `--rl-optimize` |
| `--log-level` | config | `DEBUG`, `INFO`, `WARNING`, or `ERROR` |

### `python train_rl_agent.py`

| Flag | Default | Description |
| --- | --- | --- |
| `--algorithm {dqn,ppo}` | `dqn` | Trainer |
| `--offline` | auto | Force the surrogate environment |
| `--online` | off | Require real EDA tools |
| `--design {simple_counter,alu}` | `simple_counter` | Built-in RTL fixture |
| `--episodes INT` | `40` | DQN episodes |
| `--timesteps INT` | `10000` | PPO timesteps |
| `--max-steps INT` | `32` | Horizon per episode |
| `--seed INT` | `42` | RNG seed |
| `--save-path PATH` | `models/dqn_chip_design.pt` | Checkpoint path |
| `--work-dir PATH` | temp dir | Generated RTL / netlists |

### `python scripts/benchmark_agent.py`

| Flag | Default | Description |
| --- | --- | --- |
| `--seed INT` | `42` | RNG seed |
| `--episodes INT` | `30` | Training episodes |
| `--eval-episodes INT` | `8` | Greedy evaluation episodes |
| `--max-steps INT` | `24` | Horizon per episode |
| `--output PATH` | unset | Optional JSON report |

The report includes untrained and trained mean episode reward, reward lift, convergence episode, and mean inference / train-step latency.

### Studio HTTP API

Start with `python -m cda_studio.server` (port `8787`).

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness and default benchmark metadata |
| `GET` | `/api/benchmarks/default` | Verified seed-42 telemetry, PPA metrics, Pareto points, and pass trace |
| `POST` | `/api/run` | Deterministic RL sweep. Body: `seed`, `episodes`, `eval_episodes`, `max_steps`, `weights.{area,power,delay}` |

`POST /api/run` returns the episode reward curve, untrained vs trained comparison, Pareto frontier, and synthesis pass trace from the offline surrogate environment.

### `python -m pytest`

Collects `tests/test_*.py`. EDA integration tests skip when Yosys is not on `PATH`.

## `agent.CDAAgent`

```python
CDAAgent(config_path=None, offline=False, seed=None)
```

| Method | Returns | Notes |
| --- | --- | --- |
| `chat(user_message)` | `str` | Offline mode returns a stub reply |
| `run_rl_optimization(params=None)` | `dict` | Keys: `status`, `episodes`, `mean_reward`, `last_reward`, `episode_rewards`, `metrics` |
| `get_design_summary()` | `dict` | Current metrics or `{"status": "No design loaded"}` |
| `save_design(output_path)` | `None` | Writes `DesignState.export_state()` JSON |
| `load_design(design_path)` | `None` | Restores project metadata and metrics |

`params` for `run_rl_optimization` may include `episodes` and `goals` (`performance`, `power`, `area` weights).

## Environment

### `core.rl_optimizer.factory.make_offline_env`

```python
make_offline_env(project_name="offline_design", design_goals=None, max_steps=32, seed=42) -> ChipDesignEnv
```

Builds a mock-backed environment with seeded surrogate metrics.

### `core.rl_optimizer.environment.ChipDesignEnv`

Gymnasium API:

- `reset(seed=None, options=None) -> (obs, info)`
- `step(action) -> (obs, reward, terminated, truncated, info)`

Observation: `float32` vector of length 12  
`[wns, setup_violations, hold_violations, power_total/1000, dynamic_power/1000, utilization, area/1e6, wirelength/1000, drc_violations, timing_score, power_score, area_score]`

`info` on step includes `action`, `step`, `metrics`, and `action_result`.

Helpers: `get_state_dim()`, `get_action_dim()`, `get_episode_summary()`, `get_best_design()`, `render()`.

Invalid actions raise `ValueError`.

## Actions

`core.rl_optimizer.actions.Action` enumerates 17 discrete actions, indices `0..16`. `Action.NO_OP` is `16`.

`ActionSpace.get_action_count()` returns `17`. `ActionSpace.get_action_name(i)` returns the enum name.

## Reward

```python
RewardCalculator(design_goals: dict)
RewardCalculator.calculate_reward(current_metrics, action_result) -> float
```

Empty or zero-sum `design_goals` fall back to a balanced weighting. An `action_result` with `success is False` returns `-1.0`.

## DQN agent

```python
RLAgent(
    state_dim, action_dim,
    learning_rate=1e-4, gamma=0.99,
    epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=1000,
    device=None, seed=None, replay_buffer_size=10000,
)
```

| Method | Description |
| --- | --- |
| `select_action(state, explore=True)` | Epsilon-greedy action index |
| `store_transition(...)` | Append to replay |
| `train_step(batch_size=64)` | One DQN update, or `None` if the buffer is small |
| `update_target_network()` | Copy online weights to the target net |
| `save_checkpoint(path)` / `load_checkpoint(path)` | Torch checkpoint I/O |
| `get_training_stats()` | Steps, epsilon, buffer size, recent loss |

`device="auto"` or a missing CUDA device resolves to CPU.

## PPO agent

`core.rl_optimizer.ppo_agent.PPOAgent` requires the `rl` extra. Constructor raises `ImportError` if Stable-Baselines3 is missing.

## Utilities

| Symbol | Description |
| --- | --- |
| `utils.load_config(path=None)` | Load YAML, merge defaults, expand env vars |
| `utils.save_config(config, path)` | Write YAML |
| `utils.setup_logging(config=None)` | Configure root logger |
| `utils.set_global_seed(seed)` | Seed Python, NumPy, and PyTorch |
| `utils.resolve_path(path)` | Resolve relative paths against the repo root |
| `utils.repo_root()` | Repository root `Path` |

## Design state

`core.world_model.design_state.DesignState(project_name)` tracks stage and PPA metrics.

- `update_metrics(dict)`
- `get_metrics_summary()`
- `get_state_vector()` — 12 floats, `0.0` WNS is preserved
- `export_state()`
- `is_signoff_ready()`

## Configuration keys

See `configs/default_config.yaml`.

- `rl_agent.device`, `rl_agent.seed`, `rl_agent.action_dim`
- `training.offline`, `training.seed`, `training.checkpoint_dir`, `training.max_episodes`
- `design_goals.performance|power|area`
- `tools.*` binary names or paths
