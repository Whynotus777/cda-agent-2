# Quick Start

## Offline RL path (no GPU, Yosys, or Ollama)

```bash
python3 -m venv venv && source venv/bin/activate
pip install -e ".[dev]"
python -m pytest
python scripts/benchmark_agent.py --seed 42 --episodes 30 --eval-episodes 8
python agent.py --offline --seed 42 --rl-optimize --episodes 3
```

## Train a DQN policy

```bash
python train_rl_agent.py --offline --algorithm dqn --episodes 20 --seed 42
```

## Conversational agent

Requires a running Ollama server and a pulled model named in `configs/default_config.yaml`.

```bash
python agent.py --config configs/default_config.yaml
```

## Next reading

- [`README.md`](README.md) — product overview, architecture, benchmark table
- [`docs/API_REFERENCE.md`](docs/API_REFERENCE.md) — CLI and Python API
- [`GETTING_STARTED.md`](GETTING_STARTED.md) — original environment notes
