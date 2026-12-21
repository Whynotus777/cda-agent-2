"""
Chip Design Environment

Defines the RL environment for chip design optimization.
Implements standard gym-like interface.
"""

import copy
from typing import Dict, Tuple, Optional
import logging

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover - exercised only without gymnasium
    gym = None
    spaces = None

logger = logging.getLogger(__name__)


_EnvBase = gym.Env if gym is not None else object


class ChipDesignEnv(_EnvBase):
    """
    RL Environment for chip design optimization.

    State: Current design metrics (timing, power, area, routing)
    Actions: Design transformations (adjust density, swap cells, re-run tools)
    Rewards: Improvement in PPA (Power, Performance, Area) metrics
    """

    def __init__(
        self,
        design_state,
        simulation_engine,
        world_model,
        design_goals: Dict[str, float],
        max_steps: int = 50,
        seed: Optional[int] = None,
    ):
        """
        Initialize chip design environment.

        Args:
            design_state: Current design state object
            simulation_engine: Simulation engine with all EDA tools
            world_model: World model with tech libraries and rules
            design_goals: Target goals (e.g., {'power': 0.8, 'performance': 1.0})
        """
        if gym is not None:
            super().__init__()

        self.design_state = design_state
        self.simulation_engine = simulation_engine
        self.world_model = world_model
        self.design_goals = design_goals or {}
        self.use_surrogate = bool(getattr(simulation_engine, "is_mock", False))

        # Environment configuration
        self.max_steps = int(max_steps)  # Maximum optimization iterations
        self.current_step = 0
        self._seed = seed
        self._rng = np.random.default_rng(seed)

        # Snapshot so reset() restores a reproducible starting design.
        self._initial_metrics = copy.deepcopy(design_state.metrics)
        self._initial_stage = design_state.stage
        self._initial_netlist = design_state.netlist_file
        self._initial_def = design_state.def_file

        # Track history
        self.history = []

        # Define action and observation space for Gym compatibility
        from .actions import ActionSpace
        self.num_actions = ActionSpace.get_action_count()
        state_dim = len(design_state.get_state_vector())
        if spaces is not None:
            self.action_space = spaces.Discrete(self.num_actions)
            # Observation space: normalized design metrics
            # [wns, setup_viol, hold_viol, power_total, power_dyn, util,
            #  area, wirelength, drc, timing_score, power_score, area_score]
            self.observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(state_dim,),
                dtype=np.float32
            )
        else:
            self.action_space = None
            self.observation_space = None

        logger.info(
            "Initialized ChipDesignEnv with %s actions and state_dim=%s (surrogate=%s)",
            self.num_actions,
            state_dim,
            self.use_surrogate,
        )

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset environment to initial state.

        Args:
            seed: Random seed for reproducibility
            options: Additional options

        Returns:
            (initial_state, info)
        """
        if gym is not None:
            super().reset(seed=seed)
        if seed is not None:
            self._seed = seed
            self._rng = np.random.default_rng(seed)

        self.current_step = 0
        self.history = []
        self.design_state.metrics = copy.deepcopy(self._initial_metrics)
        self.design_state.stage = self._initial_stage
        self.design_state.netlist_file = self._initial_netlist
        self.design_state.def_file = self._initial_def

        # Get initial state vector
        state = self.design_state.get_state_vector()

        info = {
            'initial_metrics': self.design_state.get_metrics_summary()
        }

        logger.debug("Environment reset")
        return np.array(state, dtype=np.float32), info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Take action in the environment.

        Args:
            action: Action index to execute

        Returns:
            (next_state, reward, terminated, truncated, info)
        """
        self.current_step += 1

        action = int(action)
        if action < 0 or action >= self.num_actions:
            raise ValueError(f"Action {action} is outside [0, {self.num_actions})")

        metrics_before = self.design_state.get_metrics_summary()

        # Execute action
        action_result = self._execute_action(action)

        if self.use_surrogate:
            from .surrogate import apply_surrogate_action
            apply_surrogate_action(self.design_state, action, rng=self._rng)
            action_result = dict(action_result or {})
            action_result["success"] = True
            metrics_after = self.design_state.get_metrics_summary()
            action_result["metrics_delta"] = _metrics_delta(metrics_before, metrics_after)

        # Get new state
        next_state = self.design_state.get_state_vector()

        # Calculate reward
        reward = self._calculate_reward(action_result)

        # Check termination conditions
        terminated, truncated = self._check_termination()

        # Additional info
        info = {
            'action': action,
            'step': self.current_step,
            'metrics': self.design_state.get_metrics_summary(),
            'action_result': action_result
        }

        # Record history
        self.history.append({
            'step': self.current_step,
            'action': action,
            'reward': reward,
            'state': list(next_state),
            'metrics': info['metrics'].copy()
        })

        return np.array(next_state, dtype=np.float32), reward, terminated, truncated, info

    def _execute_action(self, action: int) -> Dict:
        """
        Execute the specified action.

        Args:
            action: Action index

        Returns:
            Dictionary with action results
        """
        from .actions import ActionSpace

        action_space = ActionSpace(
            simulation_engine=self.simulation_engine,
            design_state=self.design_state,
            world_model=self.world_model
        )

        # Map action index to actual action
        result = action_space.execute_action(action)

        return result

    def _calculate_reward(self, action_result: Dict) -> float:
        """
        Calculate reward based on action outcome.

        Args:
            action_result: Results from action execution

        Returns:
            Reward value (higher is better)
        """
        from .reward import RewardCalculator

        reward_calc = RewardCalculator(design_goals=self.design_goals)

        reward = reward_calc.calculate_reward(
            current_metrics=self.design_state.get_metrics_summary(),
            action_result=action_result
        )

        return reward

    def _check_termination(self) -> Tuple[bool, bool]:
        """
        Check if episode should terminate.

        Returns:
            (terminated, truncated) where:
            - terminated: episode ended naturally (goal reached or failure)
            - truncated: episode ended due to time limit
        """
        terminated = False
        truncated = False

        # Truncated if max steps reached
        if self.current_step >= self.max_steps:
            truncated = True
            return terminated, truncated

        # Terminated if design meets all goals
        if self.design_state.is_signoff_ready():
            logger.info("Design is signoff ready - episode complete")
            terminated = True
            return terminated, truncated

        # Terminated if no improvement for many steps
        if len(self.history) >= 10:
            recent_rewards = [h['reward'] for h in self.history[-10:]]
            if all(r <= 0 for r in recent_rewards):
                logger.info("No improvement in last 10 steps - episode complete")
                terminated = True
                return terminated, truncated

        return terminated, truncated

    def get_state_dim(self) -> int:
        """Get dimension of state vector"""
        return len(self.design_state.get_state_vector())

    def get_action_dim(self) -> int:
        """Get number of possible actions"""
        from .actions import ActionSpace
        return ActionSpace.get_action_count()

    def render(self):
        """
        Render current state (for debugging/visualization).

        Prints current metrics and progress.
        """
        metrics = self.design_state.get_metrics_summary()

        print(f"\n=== Step {self.current_step}/{self.max_steps} ===")
        print(f"Stage: {metrics['stage']}")

        wns = metrics['timing'].get('wns')
        if wns is not None:
            print(f"Timing WNS: {wns:.3f} ns")
        else:
            print(f"Timing WNS: N/A")

        power = metrics['power'].get('total')
        if power is not None:
            print(f"Power: {power:.2f} mW")
        else:
            print(f"Power: N/A")

        util = metrics['area'].get('utilization')
        if util is not None:
            print(f"Area Util: {util:.2%}")
        else:
            print(f"Area Util: N/A")

        score = metrics['scores'].get('overall')
        if score is not None:
            print(f"Overall Score: {score:.3f}")
        else:
            print(f"Overall Score: N/A")

        print()

    def get_episode_summary(self) -> Dict:
        """
        Get summary of current episode.

        Returns:
            Dictionary with episode statistics
        """
        if not self.history:
            return {}

        rewards = [h['reward'] for h in self.history]
        scores = [
            h['metrics']['scores']['overall']
            for h in self.history
            if h['metrics']['scores']['overall'] is not None
        ]

        return {
            'total_steps': self.current_step,
            'total_reward': sum(rewards),
            'avg_reward': np.mean(rewards),
            'max_reward': max(rewards),
            'final_score': scores[-1] if scores else 0.0,
            'max_score': max(scores) if scores else 0.0,
            'improvement': scores[-1] - scores[0] if len(scores) >= 2 else 0.0
        }

    def get_best_design(self) -> Dict:
        """
        Get the design state with the best overall score.

        Returns:
            Best design metrics and state
        """
        if not self.history:
            return {}

        best_step = max(
            self.history,
            key=lambda h: h['metrics']['scores']['overall'] or float('-inf')
        )

        return {
            'step': best_step['step'],
            'action': best_step['action'],
            'metrics': best_step['metrics'],
            'state': best_step['state']
        }


class MultiObjectiveEnv(ChipDesignEnv):
    """
    Extension of ChipDesignEnv for multi-objective optimization.

    Handles Pareto-optimal solutions for PPA trade-offs.

    TODO: Implement multi-objective RL algorithms
    """

    def __init__(self, *args, **kwargs):
        """Initialize multi-objective environment"""
        super().__init__(*args, **kwargs)
        self.pareto_front = []

    def step(self, action: int) -> Tuple[np.ndarray, np.ndarray, bool, Dict]:
        """
        Step with multi-dimensional reward.

        Returns:
            (next_state, reward_vector, done, info)
        """
        state, scalar_reward, terminated, truncated, info = super().step(action)

        # Decompose reward into components
        reward_vector = self._get_reward_vector()

        # Update Pareto front
        self._update_pareto_front(reward_vector, state)

        info = dict(info)
        info["scalar_reward"] = scalar_reward
        return state, reward_vector, terminated, truncated, info

    def _get_reward_vector(self) -> np.ndarray:
        """Get reward as vector [timing, power, area]"""
        metrics = self.design_state.metrics

        return np.array([
            metrics.timing_score or 0.0,
            metrics.power_score or 0.0,
            metrics.area_score or 0.0
        ], dtype=np.float32)

    def _update_pareto_front(self, reward: np.ndarray, state: np.ndarray):
        """Update Pareto-optimal solutions"""
        # Check if this solution is dominated by any existing solution
        is_dominated = False

        for existing_reward, _ in self.pareto_front:
            if np.all(existing_reward >= reward) and np.any(existing_reward > reward):
                is_dominated = True
                break

        if not is_dominated:
            # Remove solutions dominated by this one
            self.pareto_front = [
                (r, s) for r, s in self.pareto_front
                if not (np.all(reward >= r) and np.any(reward > r))
            ]

            # Add this solution
            self.pareto_front.append((reward.copy(), np.array(state, copy=True)))


def _metrics_delta(before: Dict, after: Dict) -> Dict:
    """Compute numeric metric deltas, preserving true zeros."""
    delta = {}
    if before["timing"]["wns"] is not None and after["timing"]["wns"] is not None:
        delta["wns_delta"] = after["timing"]["wns"] - before["timing"]["wns"]
    if before["power"]["total"] is not None and after["power"]["total"] is not None:
        delta["power_delta"] = after["power"]["total"] - before["power"]["total"]
    if before["area"]["utilization"] is not None and after["area"]["utilization"] is not None:
        delta["util_delta"] = after["area"]["utilization"] - before["area"]["utilization"]
    if before["scores"]["overall"] is not None and after["scores"]["overall"] is not None:
        delta["score_delta"] = after["scores"]["overall"] - before["scores"]["overall"]
    return delta
