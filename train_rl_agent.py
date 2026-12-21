#!/usr/bin/env python3
"""
Train RL Agent for Chip Design Optimization

Trains a DQN (default) or PPO agent to optimize PPA metrics. Offline mode
uses a deterministic surrogate environment so training works without Yosys,
DREAMPlace, or a GPU.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.rl_optimizer.environment import ChipDesignEnv
from core.rl_optimizer.factory import make_offline_env
from core.rl_optimizer.rl_agent import RLAgent
from core.world_model.design_state import DesignState, DesignStage
from utils.paths import ensure_dir, resolve_path
from utils.seed import set_global_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


TEST_DESIGNS = {
    "simple_counter": """
module simple_counter (
    input wire clk,
    input wire reset,
    output reg [3:0] count
);
    always @(posedge clk or posedge reset) begin
        if (reset)
            count <= 4'b0000;
        else
            count <= count + 1;
    end
endmodule
""",
    "alu": """
module alu (
    input wire [7:0] a,
    input wire [7:0] b,
    input wire [1:0] op,
    output reg [7:0] result
);
    always @(*) begin
        case (op)
            2'b00: result = a + b;
            2'b01: result = a - b;
            2'b10: result = a & b;
            2'b11: result = a | b;
        endcase
    end
endmodule
""",
}


def create_test_design(design_name: str = "simple_counter", work_dir: Optional[Path] = None) -> Path:
    """Write a test RTL file into ``work_dir`` (defaults to a temp directory)."""
    if design_name not in TEST_DESIGNS:
        raise ValueError(f"Unknown design: {design_name}")

    directory = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="cda_rl_"))
    ensure_dir(directory)
    rtl_file = directory / f"{design_name}_train.v"
    rtl_file.write_text(TEST_DESIGNS[design_name], encoding="utf-8")
    logger.info("Created test RTL: %s", rtl_file)
    return rtl_file


def yosys_available() -> bool:
    import shutil

    return shutil.which("yosys") is not None


def setup_environment(
    rtl_file: Path,
    top_module: str,
    work_dir: Path,
    offline: bool,
    seed: Optional[int],
    max_steps: int,
) -> ChipDesignEnv:
    """Create a real or surrogate ChipDesignEnv."""
    if offline:
        logger.info("Using offline surrogate environment")
        return make_offline_env(
            project_name=f"rl_train_{top_module}",
            max_steps=max_steps,
            seed=seed,
        )

    from core.simulation_engine import SimulationEngine
    from core.world_model import WorldModel

    logger.info("Setting up environment with real EDA tools...")
    simulation_engine = SimulationEngine(allow_missing_tools=False)
    world_model = WorldModel()
    design_state = DesignState(project_name=f"rl_train_{top_module}")
    design_state.rtl_files = [str(rtl_file)]
    design_state.top_module = top_module
    design_state.process_node = "7nm"
    design_state.clock_period = 10.0

    output_netlist = work_dir / f"{top_module}_synth.v"
    synth_result = simulation_engine.synthesis.synthesize(
        rtl_files=[str(rtl_file)],
        top_module=top_module,
        output_netlist=str(output_netlist),
        optimization_goal="balanced",
    )
    if not synth_result or synth_result.get("cell_count", 0) <= 0:
        raise RuntimeError(f"Synthesis failed: {synth_result}")

    design_state.netlist_file = str(output_netlist)
    design_state.update_stage(DesignStage.SYNTHESIZED)

    env = ChipDesignEnv(
        design_state=design_state,
        simulation_engine=simulation_engine,
        world_model=world_model,
        design_goals={"performance": 1.0, "power": 0.5, "area": 0.7},
        max_steps=max_steps,
        seed=seed,
    )
    logger.info("Environment setup complete")
    return env


def train_dqn(
    env: ChipDesignEnv,
    episodes: int,
    seed: Optional[int],
    checkpoint_dir: Path,
    save_path: Path,
) -> Dict:
    """Train the in-tree DQN agent and return summary statistics."""
    state_dim = env.get_state_dim()
    action_dim = env.get_action_dim()
    agent = RLAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        learning_rate=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=max(50, episodes * 4),
        device="cpu",
        seed=seed,
    )

    episode_rewards = []
    for episode in range(episodes):
        reset_out = env.reset(seed=None if seed is None else seed + episode)
        state = reset_out[0] if isinstance(reset_out, tuple) else reset_out
        total = 0.0
        done = False
        steps = 0
        while not done:
            action = agent.select_action(state, explore=True)
            next_state, reward, terminated, truncated, _info = env.step(action)
            done = bool(terminated or truncated)
            agent.store_transition(state, action, reward, next_state, done)
            agent.train_step(batch_size=32)
            total += float(reward)
            state = next_state
            steps += 1
        if episode % 10 == 0:
            agent.update_target_network()
        episode_rewards.append(total)
        logger.info("Episode %s/%s reward=%.3f steps=%s", episode + 1, episodes, total, steps)

    ensure_dir(checkpoint_dir)
    agent.save_checkpoint(str(save_path))
    return {
        "algorithm": "dqn",
        "episodes": episodes,
        "mean_reward": float(sum(episode_rewards) / len(episode_rewards)),
        "last_reward": float(episode_rewards[-1]),
        "best_reward": float(max(episode_rewards)),
        "episode_rewards": episode_rewards,
        "checkpoint": str(save_path),
        "train_stats": agent.get_training_stats(),
    }


def train_ppo(
    env: ChipDesignEnv,
    total_timesteps: int,
    checkpoint_dir: Path,
    tensorboard_log: Path,
    eval_freq: int,
    save_path: Path,
) -> Dict:
    """Train a Stable-Baselines3 PPO agent."""
    from core.rl_optimizer.ppo_agent import PPOAgent

    agent = PPOAgent(
        env=env,
        learning_rate=3e-4,
        n_steps=128,
        batch_size=32,
        n_epochs=10,
        gamma=0.99,
        tensorboard_log=str(tensorboard_log),
        verbose=1,
        device="cpu",
    )
    agent.learn(
        total_timesteps=total_timesteps,
        checkpoint_dir=str(checkpoint_dir),
        checkpoint_freq=max(1000, total_timesteps // 10),
        eval_freq=eval_freq,
    )
    ensure_dir(save_path.parent)
    agent.save(str(save_path))
    eval_stats = agent.evaluate(n_episodes=5, render=False)
    stats = agent.get_training_stats()
    stats.update({f"eval_{k}": float(v) for k, v in eval_stats.items()})
    stats["algorithm"] = "ppo"
    stats["checkpoint"] = str(save_path)
    return stats


def train(
    design_name: str = "simple_counter",
    total_timesteps: int = 10000,
    episodes: int = 40,
    checkpoint_dir: str = "data/checkpoints",
    tensorboard_log: str = "tensorboard_logs",
    eval_freq: int = 1000,
    save_path: str = "models/dqn_chip_design.pt",
    seed: int = 42,
    offline: Optional[bool] = None,
    algorithm: str = "dqn",
    max_steps: int = 32,
    work_dir: Optional[str] = None,
) -> Dict:
    """Train the RL agent and return a metrics dictionary."""
    set_global_seed(seed)
    if offline is None:
        offline = not yosys_available()
        if offline:
            logger.warning("Yosys not found; falling back to --offline surrogate training")

    work_path = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="cda_train_"))
    ensure_dir(work_path)
    ckpt_dir = resolve_path(checkpoint_dir)
    tb_dir = resolve_path(tensorboard_log)
    model_path = resolve_path(save_path)
    ensure_dir(ckpt_dir)
    ensure_dir(tb_dir)
    ensure_dir(model_path.parent)

    print("=" * 70)
    print("TRAINING RL AGENT FOR CHIP DESIGN OPTIMIZATION")
    print("=" * 70)
    print(f"algorithm={algorithm} offline={offline} seed={seed}")

    rtl_file = create_test_design(design_name, work_dir=work_path)
    env = setup_environment(
        rtl_file=rtl_file,
        top_module=design_name,
        work_dir=work_path,
        offline=bool(offline),
        seed=seed,
        max_steps=max_steps,
    )

    try:
        if algorithm == "ppo":
            stats = train_ppo(
                env=env,
                total_timesteps=total_timesteps,
                checkpoint_dir=ckpt_dir,
                tensorboard_log=tb_dir,
                eval_freq=eval_freq,
                save_path=model_path if model_path.suffix == ".zip" else model_path.with_suffix(".zip"),
            )
        elif algorithm == "dqn":
            stats = train_dqn(
                env=env,
                episodes=episodes,
                seed=seed,
                checkpoint_dir=ckpt_dir,
                save_path=model_path if model_path.suffix == ".pt" else model_path.with_suffix(".pt"),
            )
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
        raise

    print("\nTraining Statistics:")
    printable = {k: v for k, v in stats.items() if k != "episode_rewards"}
    print(json.dumps(printable, indent=2, default=str))
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train RL agent for chip design optimization")
    parser.add_argument("--design", type=str, default="simple_counter", choices=sorted(TEST_DESIGNS))
    parser.add_argument("--algorithm", type=str, default="dqn", choices=["dqn", "ppo"])
    parser.add_argument("--timesteps", type=int, default=10000, help="PPO timesteps")
    parser.add_argument("--episodes", type=int, default=40, help="DQN training episodes")
    parser.add_argument("--max-steps", type=int, default=32, help="Max steps per episode")
    parser.add_argument("--checkpoint-dir", type=str, default="data/checkpoints")
    parser.add_argument("--tensorboard-log", type=str, default="tensorboard_logs")
    parser.add_argument("--save-path", type=str, default="models/dqn_chip_design.pt")
    parser.add_argument("--eval-freq", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline", action="store_true", help="Force surrogate environment")
    parser.add_argument("--online", action="store_true", help="Require real EDA tools")
    parser.add_argument("--work-dir", type=str, default=None, help="Directory for generated RTL/netlists")
    return parser


def main(argv: Optional[list] = None):
    args = build_arg_parser().parse_args(argv)
    offline: Optional[bool]
    if args.online:
        offline = False
    elif args.offline:
        offline = True
    else:
        offline = None

    train(
        design_name=args.design,
        total_timesteps=args.timesteps,
        episodes=args.episodes,
        checkpoint_dir=args.checkpoint_dir,
        tensorboard_log=args.tensorboard_log,
        eval_freq=args.eval_freq,
        save_path=args.save_path,
        seed=args.seed,
        offline=offline,
        algorithm=args.algorithm,
        max_steps=args.max_steps,
        work_dir=args.work_dir,
    )


if __name__ == "__main__":
    main()
