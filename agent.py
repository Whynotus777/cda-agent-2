"""
CDA Agent - Main Orchestrator

The central agent that coordinates all modules:
- Conversational interface
- World model
- Simulation engine
- RL optimizer
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Optional

from core.world_model import TechLibrary, DesignParser, RuleEngine, DesignState, WorldModel
from core.rl_optimizer import RLAgent, ChipDesignEnv, ActionSpace
from core.rl_optimizer.factory import make_offline_env
from core.simulation_engine import SimulationEngine
from core.simulation_engine.mock import MockSimulationEngine
from utils import load_config, setup_logging, set_global_seed, resolve_path, ensure_dir

logger = logging.getLogger(__name__)


class CDAAgent:
    """
    Main CDA (Chip Design Automation) Agent.

    Integrates all components to provide an interactive, AI-powered
    chip design assistant.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        offline: bool = False,
        seed: Optional[int] = None,
    ):
        """
        Initialize CDA Agent.

        Args:
            config_path: Path to configuration file
            offline: If True, skip Ollama and real EDA tools and use the
                surrogate RL environment. Also enabled by ``training.offline``.
            seed: Optional RNG seed for deterministic runs
        """
        self.config = load_config(config_path)
        logging_cfg = dict(self.config.get("logging", {}))
        setup_logging(logging_cfg)

        training_cfg = self.config.get("training", {})
        self.offline = bool(offline or training_cfg.get("offline", False))
        self.seed = seed if seed is not None else training_cfg.get("seed")
        set_global_seed(self.seed)

        logger.info("=" * 60)
        logger.info("Initializing CDA Agent (offline=%s, seed=%s)", self.offline, self.seed)
        logger.info("=" * 60)

        self.world_model = WorldModel(
            process_node=self.config.get("technology", {}).get("default_process_node", "7nm")
        )
        self._init_conversational_layer()
        self._init_world_model()
        self._init_simulation_engine()
        self.rl_agent = None
        self.rl_env: Optional[ChipDesignEnv] = None
        self.current_design: Optional[DesignState] = None

        logger.info("CDA Agent initialization complete")

    def _init_conversational_layer(self):
        """Initialize conversational interface, or a stub when offline."""
        logger.info("Initializing conversational layer...")
        self.llm_interface = None
        self.intent_parser = None
        self.conversation_manager = None

        if self.offline:
            logger.info("Offline mode: conversational LLM is disabled")
            return

        from core.conversational import LLMInterface, IntentParser, ConversationManager

        llm_config = self.config.get("llm", {})
        self.llm_interface = LLMInterface(
            model_name=llm_config.get("model_name", "llama3:8b"),
            ollama_host=llm_config.get("ollama_host", "http://localhost:11434"),
            temperature=llm_config.get("temperature", 0.7),
            max_tokens=llm_config.get("max_tokens", 2048),
        )
        self.intent_parser = IntentParser(self.llm_interface)
        self.conversation_manager = ConversationManager(
            self.llm_interface,
            self.intent_parser,
        )
        logger.info("Conversational layer initialized")

    def _init_world_model(self):
        """Initialize world model components"""
        logger.info("Initializing world model...")
        tech_config = self.config.get("technology", {})
        process_node = tech_config.get("default_process_node", "7nm")

        self.tech_library = TechLibrary(process_node=process_node)
        self.design_parser = DesignParser()
        self.rule_engine = RuleEngine(process_node=process_node)
        logger.info("World model initialized")

    def _init_simulation_engine(self):
        """Initialize simulation and analysis engines"""
        logger.info("Initializing simulation engine...")
        tools_config = self.config.get("tools", {})

        if self.offline:
            mock = MockSimulationEngine()
            self.synthesis_engine = mock.synthesis
            self.placement_engine = mock.placement
            self.routing_engine = mock.routing
            self.timing_analyzer = mock.timing
            self.power_analyzer = mock.power
            self.simulation_engine = mock
            logger.info("Simulation engine initialized in offline/mock mode")
            return

        unified = SimulationEngine(allow_missing_tools=True)
        # Honour configured tool paths when the real engines are constructed.
        if tools_config.get("dreamplace_path"):
            unified.placement.dreamplace_path = tools_config.get("dreamplace_path")
        if tools_config.get("tritonroute_binary"):
            unified.routing.tritonroute_binary = tools_config.get("tritonroute_binary")
        if tools_config.get("opensta_binary"):
            unified.timing.opensta_binary = tools_config.get("opensta_binary")
        if tools_config.get("yosys_binary"):
            unified.synthesis.yosys_binary = tools_config.get("yosys_binary")

        self.synthesis_engine = unified.synthesis
        self.placement_engine = unified.placement
        self.routing_engine = unified.routing
        self.timing_analyzer = unified.timing
        self.power_analyzer = unified.power
        self.simulation_engine = unified
        logger.info("Simulation engine initialized")

    def chat(self, user_message: str) -> str:
        """
        Process user message and return response.

        Args:
            user_message: User's natural language input

        Returns:
            Agent's response
        """
        if not user_message or not str(user_message).strip():
            return "Please enter a command or question."

        logger.info("User: %s", user_message)

        if self.offline or self.conversation_manager is None:
            response_text = (
                "Offline mode is active. RL optimization and design-state APIs "
                "are available; connect Ollama and disable --offline for chat."
            )
            logger.info("Agent: %s", response_text)
            return response_text

        result = self.conversation_manager.process_message(user_message)
        response_text = result["response"]
        actions = result.get("actions") or []
        if actions:
            self._execute_backend_actions(actions)

        logger.info("Agent: %s", response_text)
        return response_text

    def _execute_backend_actions(self, actions: list):
        """Execute backend actions (synthesis, placement, etc.)"""
        for action in actions:
            module = action.get("module")
            function = action.get("function")
            params = action.get("params", {})
            logger.info("Executing: %s.%s", module, function)
            try:
                if module == "world_model":
                    self._execute_world_model_action(function, params)
                elif module == "simulation_engine":
                    self._execute_simulation_action(function, params)
                elif module == "rl_optimizer":
                    self._execute_rl_action(function, params)
            except Exception as exc:
                logger.error("Action execution failed: %s", exc)

    def _execute_world_model_action(self, function: str, params: Dict):
        """Execute world model actions"""
        if function == "initialize_project":
            project_name = params.get("project_name", "new_design")
            self.current_design = DesignState(project_name)
            self.current_design.process_node = params.get("process_node", "7nm")
        elif function == "load_design":
            file_path = params.get("file_path")
            if not file_path:
                raise ValueError("load_design requires file_path")
            self.design_parser.parse_verilog(file_path)

    def _execute_simulation_action(self, function: str, params: Dict):
        """Execute simulation engine actions"""
        if self.current_design is None:
            logger.error("No design loaded for simulation action %s", function)
            return
        logger.info("Simulation action %s requested with params %s", function, params)

    def _execute_rl_action(self, function: str, params: Dict):
        """Execute RL optimizer actions"""
        if function == "optimize_design":
            self.run_rl_optimization(params)

    def _ensure_rl_agent(self) -> RLAgent:
        if self.rl_agent is not None:
            return self.rl_agent

        rl_config = self.config.get("rl_agent", {})
        state_dim = rl_config.get("state_dim", 12)
        action_dim = rl_config.get("action_dim", ActionSpace.get_action_count())
        self.rl_agent = RLAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            learning_rate=rl_config.get("learning_rate", 1e-4),
            gamma=rl_config.get("gamma", 0.99),
            epsilon_start=rl_config.get("epsilon_start", 1.0),
            epsilon_end=rl_config.get("epsilon_end", 0.01),
            epsilon_decay=rl_config.get("epsilon_decay", 1000),
            device=rl_config.get("device", "auto"),
            seed=self.seed,
            replay_buffer_size=rl_config.get("replay_buffer_size", 10000),
        )
        return self.rl_agent

    def _build_env(self, design_goals: Dict) -> ChipDesignEnv:
        training_cfg = self.config.get("training", {})
        max_steps = training_cfg.get("max_steps_per_episode", 50)
        if self.offline:
            env = make_offline_env(
                project_name=self.current_design.project_name if self.current_design else "offline_design",
                design_goals=design_goals,
                max_steps=max_steps,
                seed=self.seed,
            )
            if self.current_design is not None:
                env.design_state.project_name = self.current_design.project_name
            self.current_design = env.design_state
            return env

        return ChipDesignEnv(
            design_state=self.current_design,
            simulation_engine=self.simulation_engine,
            world_model=self.world_model,
            design_goals=design_goals,
            max_steps=max_steps,
            seed=self.seed,
        )

    def run_rl_optimization(self, params: Optional[Dict] = None) -> Dict:
        """
        Run RL-based design optimization.

        Args:
            params: Optimization parameters

        Returns:
            Summary of episode rewards and final metrics.
        """
        params = params or {}
        if not self.current_design and not self.offline:
            logger.error("No design loaded for optimization")
            return {"status": "error", "reason": "No design loaded"}

        if self.current_design is None:
            self.current_design = DesignState("offline_design")

        logger.info("Starting RL-based optimization")
        design_goals = params.get("goals", self.config.get("design_goals", {}))

        try:
            agent = self._ensure_rl_agent()
        except Exception as exc:
            logger.error("RL initialization failed: %s", exc)
            return {"status": "error", "reason": str(exc)}

        self.rl_env = self._build_env(design_goals)

        training_config = self.config.get("training", {})
        max_episodes = int(params.get("episodes", training_config.get("max_episodes", 100)))
        max_steps = int(training_config.get("max_steps_per_episode", 50))
        checkpoint_dir = resolve_path(training_config.get("checkpoint_dir", "data/checkpoints/"))
        ensure_dir(checkpoint_dir)

        episode_rewards = []
        for episode in range(max_episodes):
            reset_out = self.rl_env.reset(seed=None if self.seed is None else self.seed + episode)
            state = reset_out[0] if isinstance(reset_out, tuple) else reset_out
            episode_reward = 0.0
            steps_taken = 0

            for step in range(max_steps):
                action = agent.select_action(state)
                step_out = self.rl_env.step(action)
                if len(step_out) == 5:
                    next_state, reward, terminated, truncated, info = step_out
                    done = bool(terminated or truncated)
                else:
                    next_state, reward, done, info = step_out

                agent.store_transition(state, action, reward, next_state, done)
                agent.train_step(batch_size=min(64, max(8, len(agent.replay_buffer))))

                episode_reward += float(reward)
                state = next_state
                steps_taken = step + 1
                if done:
                    break

            if episode % training_config.get("target_network_update_freq", 10) == 0:
                agent.update_target_network()

            if episode % training_config.get("save_checkpoint_every", 10) == 0:
                checkpoint_path = checkpoint_dir / f"agent_episode_{episode}.pt"
                agent.save_checkpoint(str(checkpoint_path))

            episode_rewards.append(episode_reward)
            logger.info(
                "Episode %s/%s: Reward=%.2f, Steps=%s",
                episode,
                max_episodes,
                episode_reward,
                steps_taken,
            )

        summary = {
            "status": "ok",
            "episodes": max_episodes,
            "mean_reward": float(sum(episode_rewards) / len(episode_rewards)) if episode_rewards else 0.0,
            "last_reward": float(episode_rewards[-1]) if episode_rewards else 0.0,
            "episode_rewards": episode_rewards,
            "metrics": self.current_design.get_metrics_summary() if self.current_design else {},
        }
        logger.info("RL optimization complete: mean_reward=%.3f", summary["mean_reward"])
        return summary

    def get_design_summary(self) -> Dict:
        """Get summary of current design"""
        if not self.current_design:
            return {"status": "No design loaded"}
        return self.current_design.get_metrics_summary()

    def save_design(self, output_path: str):
        """Save current design state."""
        if not self.current_design:
            logger.error("No design to save")
            return
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.current_design.export_state(), handle, indent=2)
        logger.info("Design saved to %s", output_path)

    def load_design(self, design_path: str):
        """Load design state from file."""
        path = Path(design_path)
        if not path.exists():
            raise FileNotFoundError(f"Design file not found: {design_path}")

        with open(path, "r", encoding="utf-8") as handle:
            design_data = json.load(handle)

        project_name = design_data.get("project_name", "loaded_design")
        self.current_design = DesignState(project_name)
        self.current_design.process_node = design_data.get("process_node")
        self.current_design.top_module = design_data.get("top_module")
        metrics = design_data.get("metrics") or {}
        mapped = {}
        if "timing" in metrics:
            mapped["timing"] = {
                "wns": metrics["timing"].get("wns"),
                "tns": metrics["timing"].get("tns"),
                "setup_violations": metrics["timing"].get("violations", 0),
            }
        if "power" in metrics:
            mapped["power"] = {
                "total_power": metrics["power"].get("total"),
                "dynamic_power": metrics["power"].get("dynamic"),
                "static_power": metrics["power"].get("static"),
            }
        if "area" in metrics:
            mapped["area"] = {
                "total_area": metrics["area"].get("total"),
                "utilization": metrics["area"].get("utilization"),
            }
        if "routing" in metrics:
            mapped["routing"] = {
                "total_wirelength": metrics["routing"].get("wirelength"),
                "drc_violations": metrics["routing"].get("drc_violations", 0),
            }
        if mapped:
            self.current_design.update_metrics(mapped)
        logger.info("Design loaded from %s", design_path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CDA Agent - autonomous chip design assistant")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--offline", action="store_true", help="Run without Ollama or EDA tools")
    parser.add_argument("--seed", type=int, default=None, help="RNG seed for deterministic runs")
    parser.add_argument(
        "--rl-optimize",
        action="store_true",
        help="Run a short RL optimization instead of the interactive chat loop",
    )
    parser.add_argument("--episodes", type=int, default=None, help="Override RL episode count")
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        help="Override logging level (DEBUG, INFO, WARNING, ERROR)",
    )
    return parser


def main(argv: Optional[list] = None):
    """Main entry point for interactive mode or offline RL."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    agent = CDAAgent(config_path=args.config, offline=args.offline, seed=args.seed)
    if args.log_level:
        logging.getLogger().setLevel(args.log_level.upper())

    if args.rl_optimize:
        params = {}
        if args.episodes is not None:
            params["episodes"] = args.episodes
        if agent.current_design is None:
            agent.current_design = DesignState("cli_design")
        summary = agent.run_rl_optimization(params)
        print(json.dumps({k: v for k, v in summary.items() if k != "episode_rewards"}, indent=2))
        return summary

    print("\n" + "=" * 60)
    print("CDA Agent - AI Chip Design Assistant")
    print("=" * 60)
    print("\nType your commands or questions. Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit", "bye"]:
                print("Goodbye!")
                break
            response = agent.chat(user_input)
            print(f"\nAgent: {response}\n")
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except EOFError:
            print("\nGoodbye!")
            break
        except Exception as exc:
            logger.error("Error: %s", exc, exc_info=True)
            print(f"\nError: {exc}\n")
    return None


if __name__ == "__main__":
    main()
