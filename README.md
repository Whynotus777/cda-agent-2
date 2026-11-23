# CDA Agent: multi-agent RTL design from a plain-language spec

A six-agent pipeline that takes a natural-language hardware spec and produces Verilog, lint fixes, timing constraints and EDA scripts, checking its own output with open-source EDA tools. The spec-to-RTL agent runs on a fine-tuned Mixtral-8x7B model.

This is a research prototype. It handles small blocks (counters, FIFOs, SPI masters, simple FSMs), not full chips.

## Pipeline

```
Spec → A1 Spec-to-RTL → A2 Boilerplate → A5 Style review → A4 Lint & CDC → A3 Constraints → A6 EDA commands → RTL + SDC + scripts
```

| Agent | Job |
| --- | --- |
| A1 Spec-to-RTL | Natural language to Verilog, using the fine-tuned model |
| A2 Boilerplate | Templates for FSMs, FIFOs (including async with Gray-code CDC), AXI4-Lite and counters |
| A3 Constraints | SDC timing constraints, including multi-clock designs, checked with OpenSTA |
| A4 Lint & CDC | Parses Verilator and Yosys logs and proposes fixes |
| A5 Style review | Naming, security and best-practice rules |
| A6 EDA commands | Yosys synthesis, OpenSTA timing and Verilator lint scripts |

A testbench generator (`scripts/a7_testbench_generator.py`) writes simulation testbenches, and failed simulations (iverilog) send the design back for lint fixes or regeneration.

## Results

- **30 of 36 validation tests passed** across the six agents. Per-agent results are in [`docs/history/FINAL_COMPLETION_SUMMARY.md`](docs/history/FINAL_COMPLETION_SUMMARY.md).
- **Training data is verified by simulation.** Of 1,200 generated RTL examples, the 844 that passed iverilog simulation were kept ([`docs/history/V3_VS_V4_COMPARISON.md`](docs/history/V3_VS_V4_COMPARISON.md)).
- **Model:** Mixtral-8x7B-Instruct with a LoRA adapter, trained on 827 examples with 92 held out for validation, final training loss 0.055 ([`docs/history/A1_V4_BATTLE_TEST_SUMMARY.md`](docs/history/A1_V4_BATTLE_TEST_SUMMARY.md)).

## Known limits

- **Model weights are not in this repository.** The base model (about 94 GB) downloads on first use, and the adapter must be trained with the scripts in `training/` and `scripts/`.
- **FSM generation is the weakest area.** Template testbenches passed FSMs with subtle bugs; the later notes in `docs/history/` (V5 onward) cover the fix in progress.
- **Physical design is wired but not benchmarked.** Wrappers exist for DREAMPlace (GPU placement) and TritonRoute, with a reinforcement-learning environment for placement tuning. There is no measured power, performance or area result yet.

## Install

Requires Python 3.12+, plus Yosys, OpenSTA and Verilator. A CUDA GPU with about 25 GB of memory is needed to run Mixtral in 4-bit.

```bash
sudo apt-get install yosys opensta verilator iverilog
git clone https://github.com/Whynotus777/cda-agent-2.git
cd cda-agent-2
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
./launch_react_api.sh            # FastAPI backend at http://localhost:8000 (docs at /docs)
python3 launch_rtl_system.py     # full six-agent pipeline
./launch_mixtral_chat.sh         # chat with the fine-tuned model
```

From Python:

```python
from pathlib import Path
from api.pipeline import PipelineOrchestrator
from api.models import DesignSpec

orchestrator = PipelineOrchestrator(Path.cwd())
spec = DesignSpec(
    module_name="counter",
    description="8-bit up counter with enable and synchronous reset",
    data_width=8,
    clock_freq=100.0,
)
result = orchestrator.run_pipeline(spec)
print(result.status, result.final_rtl)
```

## Layout

| Path | What |
| --- | --- |
| `core/rtl_agents/` | The six agents |
| `core/simulation_engine/` | Wrappers for Yosys, OpenSTA, DREAMPlace, TritonRoute and power analysis |
| `core/rl_optimizer/` | Reinforcement-learning environment and agents for placement tuning |
| `core/verification/`, `core/validation/` | Testbench generation and validation |
| `core/rag/` | Retrieval over chip-design papers and tool documentation |
| `api/` | FastAPI backend and pipeline orchestrator |
| `training/`, `scripts/` | Dataset generation, verification and fine-tuning |
| `docs/` | Architecture notes; `docs/history/` holds dated working notes |

The web interface lives in [ai-chip-design-ui](https://github.com/Whynotus777/ai-chip-design-ui). See also [`GETTING_STARTED.md`](GETTING_STARTED.md) and [`SYSTEM_ARCHITECTURE.md`](SYSTEM_ARCHITECTURE.md).

## Built on

[Yosys](https://yosyshq.net/yosys/), [OpenSTA](https://github.com/The-OpenROAD-Project/OpenSTA), [Verilator](https://www.veripool.org/verilator/), [DREAMPlace](https://github.com/limbo018/DREAMPlace) and [OpenROAD](https://theopenroadproject.org/).

## License

MIT
